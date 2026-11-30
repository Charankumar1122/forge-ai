"""Generic agent runtime: loads ANY produced definition and answers questions with it.

The eval harness, the chat CLI and the Streamlit UI all use this one class, so what is tested is exactly what ships.

definition.json (declarative):
{
  "name", "version", "description",
  "system_prompt": str,
  "retrieval": {"chunk_size", "chunk_overlap", "top_k", "min_coverage", "query_rewrite"},
  "tools": [{"name", "reason"}],
  "output_contract": {"schema": {...JSON schema...}, "refusal_message": str},
  "documents": [file names inside <bundle>/docs]
}
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from .docs import chunk_all, load_folder
from .llm import LLM
from . import prompts as P
from .retrieval import Index
from .tools import REGISTRY, run_tool

DEFAULT_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "string"}},
        "refused": {"type": "boolean"},
    },
    "required": ["answer", "sources", "refused"],
}

REFUSAL_PATTERNS = re.compile(
    r"(cannot|can't|can not|unable to|not able to|do not have|don't have|no information|not (?:covered|provided|mentioned|"
    r"available|specified|stated|found)|outside (?:my|the) (?:scope|documents)|i'm sorry|i am sorry)", re.I)


def load_definition(bundle: str | Path) -> dict:
    return json.loads((Path(bundle) / "definition.json").read_text())


class Agent:
    def __init__(self, definition: dict, bundle_dir: str | Path, llm: LLM, now=None):
        self.d = definition
        self.bundle = Path(bundle_dir)
        self.llm = llm
        self.now = now
        r = definition["retrieval"]
        self.docs = load_folder(self.bundle / "docs")
        self.chunks = chunk_all(self.docs, r["chunk_size"], r["chunk_overlap"])
        self.index = Index(self.chunks)
        self.tool_names = [t["name"] for t in definition.get("tools", [])]
        self.schema = definition.get("output_contract", {}).get("schema", DEFAULT_SCHEMA)
        self.refusal = definition.get("output_contract", {}).get(
            "refusal_message", "I can't answer that from the documents I was given.")

    # ------------------------------------------------------------------ steps
    def _search_query(self, question: str, history: list[tuple[str, str]]) -> str:
        r = self.d["retrieval"]
        if not r.get("query_rewrite"):
            return question
        ctx = f"Earlier question: {history[-1][0]}\n" if history else ""
        out = self.llm.chat(
            "You turn a user question into one keyword search query for a document index. Keep every concrete noun, "
            "number and name from the question and add up to 4 synonyms or formal terms a policy document would use.",
            f"{ctx}Question: {question}", schema={"type": "object", "properties": {"query": {"type": "string"}},
                                                  "required": ["query"]}, max_tokens=60, purpose="agent.query_rewrite")
        q = out.get("query") if isinstance(out, dict) else None
        return f"{question} {q}" if q else question

    def _use_tools(self, question: str) -> list[dict]:
        if not self.tool_names:
            return []
        menu = "\n".join(f"- {n}: {REGISTRY[n].description}" for n in self.tool_names)
        schema = {"type": "object", "properties": {
            "tool": {"type": "string", "enum": self.tool_names + ["none"]},
            "input": {"type": "string"}}, "required": ["tool", "input"]}
        out = self.llm.chat(
            "Decide whether ONE tool is needed to answer the question. Use 'none' when the answer is just "
            "explained in documents. For calculator the input is a plain arithmetic expression; for csv_lookup the "
            "input is the item name or column=value; for weather a place name; for current_date empty.\n"
            f"Tools:\n{menu}", f"Question: {question}", schema=schema, max_tokens=60, purpose="agent.tool_choice")
        t = out.get("tool") if isinstance(out, dict) else "none"
        if t in self.tool_names:
            res = run_tool(t, out.get("input", ""), {"docs": self.docs, "now": self.now})
            return [{"tool": t, "input": out.get("input", ""), "result": res}]
        return []

    # ---------------------------------------------------------------- respond
    def respond(self, question: str, history: Optional[list[tuple[str, str]]] = None) -> dict:
                # Refuse requests for legal advice before retrieval or LLM generation.
        legal_patterns = re.compile(
            r"\b(legal advice|legal guidance|interpret the law|legal interpretation|"
            r"employee rights|employment rights|legal rights|is it legal|legally required|"
            r"violate the law|breach of law)\b",
            re.I,
        )

        if legal_patterns.search(question):
            return {
                "question": question,
                "query": "",
                "coverage": 0.0,
                "retrieved": [],
                "tool_calls": [],
                "gate_refused": True,
                "answer": "I can't provide legal advice. Please contact the relevant HR or legal team.",
                "sources": [],
                "refused": True,
            }
        history = history or []
        r = self.d["retrieval"]
        query = self._search_query(question, history)
        hits = self.index.search(query, r["top_k"])
        cov = self.index.coverage(query, r["top_k"])
        rec = {"question": question, "query": query, "coverage": round(cov, 3),
               "retrieved": [c.id for c, _ in hits], "tool_calls": [], "gate_refused": False}

        tool_calls = self._use_tools(question)
        rec["tool_calls"] = tool_calls

        if r.get("min_coverage", 0) and cov < r["min_coverage"] and not tool_calls:
            rec.update(gate_refused=True, refused=True, answer=self.refusal, sources=[])
            return rec

        ctx = "\n".join(f"[{c.id}] {c.text}" for c, _ in hits) or "(no passages found)"
        tool_txt = "\n".join(f"[tool:{t['tool']}] {t['result']}" for t in tool_calls)
        rec["context"] = (ctx + "\n" + tool_txt).strip()
        hist = "".join(f"User: {q}\nAssistant: {a}\n" for q, a in history[-3:])
        user = (f"PASSAGES:\n{ctx}\n\n" + (f"TOOL RESULTS:\n{tool_txt}\n\n" if tool_txt else "")
                + (f"EARLIER CONVERSATION:\n{hist}\n" if hist else "")
                + f"QUESTION: {question}\n\nReturn JSON with answer, sources (passage ids or tool names you used) and refused.")
        out = self.llm.chat(self.d["system_prompt"], user, schema=self.schema, max_tokens=220, purpose="agent.answer")
        if not isinstance(out, dict) or out.get("_parse_error"):
            rec.update(answer=self.refusal, sources=[], refused=True, contract_violation=True)
            return rec

        answer = str(out.get("answer", "")).strip()
        print("DEBUG PROPOSED ANSWER:", repr(answer))
        print("DEBUG PASSAGES:", ctx)
        valid = {c.id for c, _ in hits} | {f"tool:{t['tool']}" for t in tool_calls} | {t["tool"] for t in tool_calls}
        srcs = [s for s in out.get("sources", []) if isinstance(s, str) and s.strip("[] ") in valid]
                # Independently check whether the retrieved passages support the answer.
        if hits and not tool_calls:
            if answer and answer.casefold() in ctx.casefold():
                verified = answer
                print("DEBUG VERIFIER: Exact source match.")
            else:
                verified = self.llm.chat(
                    P.VERIFY_ANSWER,
                    f"PASSAGES:\n{ctx}\n\nQUESTION: {question}\nPROPOSED ANSWER: {answer}",
                    max_tokens=80,
                    purpose="agent.answer_verify",
             )
            verified = str(verified).strip()
    

            if "NOT_IN_PASSAGE" in verified.upper():
                rec.update(
                    answer=self.refusal,
                    sources=[],
                    refused=True,
                    verification_failed=True,
                )
                return rec

            answer = verified
        refused = bool(out.get("refused", False))
        if refused and (not answer or len(answer) < 12):
            answer = self.refusal
        rec.update(answer=answer, sources=[s.strip("[] ") for s in srcs], refused=refused)
        return rec
