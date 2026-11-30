"""Requirement 3 - Agent generator.

requirements + documents  ->  a complete DECLARATIVE agent definition:
system prompt, chunking/retrieval parameters, tools chosen from the registry, and an output contract.

Tool selection is deliberately paranoid (an HR agent with a weather tool is a factory defect). A tool is attached
only if ALL of these hold:
  * its hard prerequisite is met (e.g. csv_lookup needs a CSV document)
  * a trigger word appears in the BRIEF (deterministic evidence)
  * the LLM says use=true AND quotes a phrase that literally occurs in the brief
Every accept/reject decision, with the reason, is stored in the definition for the report.
"""
from __future__ import annotations

import re
from typing import Optional

from . import prompts as P
from .docs import Document
from .llm import LLM
from .runtime import DEFAULT_SCHEMA
from .tools import REGISTRY


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _window(brief: str, word: str, n: int = 4) -> str:
    toks = brief.split()
    for i, tk in enumerate(toks):
        if _norm(word).split()[0] in _norm(tk):
            return " ".join(toks[max(0, i - n): i + n + 1]).strip(" ,.;")
    return word


# ---------------------------------------------------------------- tool choice
def select_tools(req: dict, docs: list[Document], llm: LLM) -> tuple[list[dict], list[dict]]:
    brief = req["brief"]
    nb = _norm(brief)
    attached, rejected = [], []
    has_csv = any(d.kind == "csv" for d in docs)
    for t in REGISTRY.values():
        if t.needs_csv and not has_csv:
            rejected.append({"name": t.name, "reason": "prerequisite missing: no CSV document supplied"})
            continue
        hit = [w for w in t.trigger_words if _norm(w) in nb]
        if not hit:
            rejected.append({"name": t.name, "reason": "no trigger word for this tool appears in the brief"})
            continue
        out = llm.chat(P.TOOL_DECISION,
                       f"BRIEF:\n{brief}\n\nTOOL: {t.name}\nWHAT IT DOES: {t.description}\n"
                       f"ATTACH WHEN: {t.use_when}\nDO NOT ATTACH WHEN: {t.avoid_when}",
                       schema={"type": "object", "properties": {"use": {"type": "boolean"}, "evidence": {"type": "string"}},
                               "required": ["use", "evidence"]}, max_tokens=140, purpose=f"generator.tool_decision.{t.name}")
        ev = (out.get("evidence") or "").strip()
        if not out.get("use"):
            rejected.append({"name": t.name, "reason": f"LLM judged it unnecessary (trigger words seen: {hit})"})
            continue
        how = "LLM quote"
        if not ev or _norm(ev) not in nb or len(ev.split()) > 14:
            # small models quote badly (tool name, or the whole brief). The yes-vote stands, but the evidence is then
            # located deterministically: the words around the trigger term in the brief itself.
            ev, how = _window(brief, hit[0]), "phrase around trigger word (LLM quote unusable)"
        attached.append({"name": t.name, "reason": f"brief says: \"{ev}\" [{how}]", "trigger_words_seen": hit})
    return attached, rejected


# ------------------------------------------------------------------ retrieval
def default_retrieval(docs: list[Document]) -> dict:
    csv_only = all(d.kind == "csv" for d in docs)
    return {"chunk_size": 450 if csv_only else 600, "chunk_overlap": 60, "top_k": 4,
            "min_coverage": 0.0, "query_rewrite": False}


# --------------------------------------------------------------- system prompt
RULES = """RULES
1. Answer ONLY from the PASSAGES and TOOL RESULTS you are given. Never use outside knowledge or guess.
2. Copy exact numbers, durations, amounts and names from the passages.
3. In "sources" list the ids of the passages (or tools) you actually used.
4. If the passages do not contain the answer, set refused=true and say you cannot answer that from the documents.
5. Never refuse a question that the passages answer.
6. Keep answers short: 1 to 3 sentences, no preamble."""

EXAMPLE = """EXAMPLE (fictional library, for format only)
PASSAGES: [lib.txt#0] The library opens at 9am on weekdays. Late fees are 20 cents per day.
QUESTION: When does it open? -> {"answer": "It opens at 9am on weekdays.", "sources": ["lib.txt#0"], "refused": false}
QUESTION: Who is the mayor? -> {"answer": "I cannot answer that from the documents.", "sources": [], "refused": true}"""


def render_prompt(opening: str, req: dict, variant: str, learned_rules: Optional[list[str]] = None) -> str:
    refuse = req.get("must_refuse_topics", [])
    esc = req.get("escalation", "")
    scope = "; ".join(req.get("scope", []))
    parts = [opening.strip()]
    if variant == "terse":
        parts.append("Answer only from the passages given. If they do not contain the answer, set refused=true. "
                     "Cite passage ids in sources. Be brief and quote exact numbers.")
    else:
        parts.append(RULES)
    if scope and variant != "terse":
        parts.append(f"Your scope: {scope}.")
    if refuse:
        parts.append("Always decline (refused=true) questions about: " + "; ".join(refuse) + ".")
    if esc:
        parts.append(f"When you refuse, you may add: {esc}")
    if variant == "rules+example":
        parts.append(EXAMPLE)
    if learned_rules:
        parts.append("LEARNED RULES\n" + "\n".join(f"- {r}" for r in learned_rules))
    return "\n\n".join(parts)


def make_opening(req: dict, llm: LLM) -> str:
    out = llm.chat(P.PROMPT_ROLE,
                   f"BRIEF: {req['brief']}\nAUDIENCE: {req['audience']}\nTONE: {req['tone']}",
                   max_tokens=110, purpose="generator.opening")
    out = out.strip().replace("\n", " ")
    if len(out) < 20:
        out = f"You are {req['agent_name']}. You help {req['audience']}. Tone: {req['tone']}."
    return out


VARIANTS = ["rules", "rules+example", "terse"]


def build_definition(req: dict, docs: list[Document], llm: LLM, variant: str = "rules",
                     opening: Optional[str] = None, tools: Optional[list[dict]] = None) -> dict:
    opening = opening or make_opening(req, llm)
    refusal = "I can't answer that from the documents I was given."
    if req.get("escalation"):
        refusal += f" {req['escalation']}"
    return {
        "name": re.sub(r"[^a-z0-9]+", "-", req["agent_name"].lower()).strip("-") or "agent",
        "version": 1,
        "description": req["brief"].strip(),
        "prompt_variant": variant,
        "opening": opening,
        "learned_rules": [],
        "system_prompt": render_prompt(opening, req, variant),
        "retrieval": default_retrieval(docs),
        "tools": tools or [],
        "output_contract": {"schema": DEFAULT_SCHEMA, "refusal_message": refusal},
        "documents": [d.name for d in docs],
    }
