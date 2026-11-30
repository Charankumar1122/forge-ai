"""Tool registry. The generator may attach ONLY the tools a brief actually needs.

Each tool is `fn(input: str, ctx: dict) -> str` with a single free-text input so a small model can call it
reliably through a grammar-constrained {"tool": ..., "input": ...} object.
"""
from __future__ import annotations

import ast
import datetime as _dt
import operator
import re
from dataclasses import dataclass
from typing import Callable

from .retrieval import tokenize


@dataclass
class Tool:
    name: str
    description: str          # what the factory shows the LLM when deciding to attach it
    use_when: str             # attach criteria
    avoid_when: str           # explicit anti-criteria
    trigger_words: list[str]  # deterministic evidence: brief/requirements must mention one of these
    needs_csv: bool
    fn: Callable[[str, dict], str]


# ---------------------------------------------------------------- calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos,
        ast.FloorDiv: operator.floordiv}
_FUNCS = {"min": min, "max": max, "round": round, "abs": abs}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        l, r = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(r) > 12:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](l, r)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("unsupported expression")


def calculator(expr: str, ctx: dict) -> str:
    e = expr.strip().rstrip("=?").replace("×", "*")
    e = re.sub(r"(?<=\d),(?=\d{3})", "", e)                 # 1,200 -> 1200
    e = re.sub(r"(?<=\d)\s*[xX]\s*(?=[\d(])", "*", e)       # 12 x 4 -> 12*4
    e = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", e).replace("^", "**")
    try:
        v = _eval(ast.parse(e, mode="eval"))
        return f"{expr.strip()} = {round(v, 6):g}" if isinstance(v, float) else f"{expr.strip()} = {v}"
    except Exception as ex:
        return f"calculator error: {ex}. Provide a plain arithmetic expression such as (12*4.5)+10."


# ----------------------------------------------------------------- csv lookup
def csv_lookup(query: str, ctx: dict) -> str:
    """Fuzzy row lookup over the agent's CSV documents. Accepts 'column=value' pairs or free text."""
    docs = [d for d in ctx.get("docs", []) if d.kind == "csv"]
    if not docs:
        return "csv_lookup error: this agent has no CSV table."
    pairs = re.findall(r"(\w[\w ]*?)\s*[=:]\s*([^,;|]+)", query)
    qt = set(tokenize(query))
    best: list[tuple[float, str, dict]] = []
    for d in docs:
        for row in d.rows:
            score = 0.0
            for c, v in pairs:
                for col in row:
                    if col.lower().replace("_", " ") == c.strip().lower().replace("_", " ") and v.strip().lower() in str(row[col]).lower():
                        score += 5
            rt = set(tokenize(" ".join(str(x) for x in row.values())))
            score += len(qt & rt) / (len(qt) or 1) * 3
            if score > 0:
                best.append((score, d.name, row))
    best.sort(key=lambda x: -x[0])
    if not best:
        return "csv_lookup: no matching rows."
    return "\n".join(f"[{n}] " + " | ".join(f"{k}: {v}" for k, v in r.items()) for _, n, r in best[:3])


# --------------------------------------------------------------- current date
def current_date(_: str, ctx: dict) -> str:
    now = ctx.get("now") or _dt.datetime.now()
    return f"Today is {now:%A, %d %B %Y} (ISO {now:%Y-%m-%d})."


# -------------------------------------------------------------------- weather
def weather(place: str, ctx: dict) -> str:
    """Keyless public API: open-meteo (geocoding + current weather)."""
    import requests
    try:
        g = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": place.strip(), "count": 1}, timeout=10).json()
        if not g.get("results"):
            return f"weather: could not find a place called '{place}'."
        r = g["results"][0]
        w = requests.get("https://api.open-meteo.com/v1/forecast",
                         params={"latitude": r["latitude"], "longitude": r["longitude"], "current_weather": "true"},
                         timeout=10).json()["current_weather"]
        return (f"Weather now in {r['name']}, {r.get('country', '')}: {w['temperature']} C, "
                f"wind {w['windspeed']} km/h (open-meteo).")
    except Exception as ex:  # network flake must never crash an agent
        return f"weather error: {type(ex).__name__}"


REGISTRY: dict[str, Tool] = {t.name: t for t in [
    Tool("csv_lookup", "Exact row lookup in a CSV table (catalogue, price list, roster).",
         "The brief asks about specific records, part numbers, prices, stock, lead times or other table rows.",
         "The documents are prose only; the brief is about policies or explanations.",
         ["catalogue", "catalog", "price", "part", "stock", "inventory", "sku", "lookup", "table", "csv", "lead time", "supplier"],
         True, csv_lookup),
    Tool("calculator", "Exact arithmetic (totals, percentages, date/quantity maths).",
         "The brief expects totals, costs, quantities, percentages, conversions or other numeric computation.",
         "Questions are purely descriptive and never need numbers combined.",
         ["calculate", "compute", "total", "cost", "estimate", "quote", "sum", "percentage", "budget", "how much", "quantity", "order value"],
         False, calculator),
    Tool("weather", "Current weather for a named place via the keyless open-meteo API.",
         "The brief explicitly needs live weather, sea state or forecast conditions.",
         "Any brief where weather is not mentioned. Never attach it to HR, finance or policy agents.",
         ["weather", "forecast", "rain", "wind", "temperature", "storm", "sea state", "climate conditions"],
         False, weather),
    Tool("current_date", "Today's date and weekday.",
         "The brief needs relative dates: deadlines, notice periods counted from today, 'how many days until'.",
         "Static reference answers that do not depend on today's date.",
         ["today", "deadline", "due date", "notice period", "days until", "how many days", "current date", "expires", "expiry", "upcoming", "next week"],
         False, current_date),
]}


def run_tool(name: str, inp: str, ctx: dict) -> str:
    if name not in REGISTRY:
        return f"unknown tool {name}"
    return REGISTRY[name].fn(inp, ctx)
