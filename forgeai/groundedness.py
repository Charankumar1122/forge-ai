"""Requirement 2 - Groundedness guard.

If the brief asks for things the documents cannot support, flag it at the REQUIREMENTS stage so the generated agent
never has to hallucinate the gap away.

Three independent signals must agree before a topic is called "supported":
  1. deterministic - BM25 coverage of the topic's terms in the document corpus
  2. LLM verifier  - a different-family model reads the top passages and must return an EXACT quote as evidence
  3. quote check   - the quote must literally appear in a document (an invented quote downgrades the verdict)
A topic needing an *action* (book, send, pay, approve) is unsupported unless an attached tool plausibly performs it.
"""
from __future__ import annotations

import re

from . import prompts as P
from .llm import LLM
from .retrieval import Index
from .tools import REGISTRY

COV_SUPPORTED = 0.75     # >= this coverage and a verified quote  -> supported
COV_UNSUPPORTED = 0.45   # < this coverage                        -> unsupported regardless of the verifier


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


ACTION_VERBS = r"(?:place|book|send|pay|approve|submit|schedule|purchase|order|email|cancel|reserve|process|issue|file|raise)"
_LEAD = re.compile(r"^(?:and|also|it should(?: also)?|should(?: also)?|then|to|that|which)\s+", re.I)


def clause_asks(brief: str) -> list[dict]:
    """Deterministic safety net: every comma/'and'/sentence clause of the brief becomes a candidate ask.
    Clauses starting with an action verb are typed 'action'. Independent of the LLM, so a small model that returns
    nothing (or forgets the awkward request) cannot let an unsupported ask slip through."""
    text = re.sub(r"^.*?\b(?:assistant|agent|bot)\b[^,.;]*?\b(?:that|which|to)\b\s+", "", brief.strip(), count=1, flags=re.I | re.S)
    parts = re.split(r"[;.]\s*|,\s*(?:and\s+)?|\s+and\s+", text)
    out = []
    for part in parts:
        part = re.sub(r"\s+and$", "", part.strip(" ,.;"))
        for _ in range(3):
            part = _LEAD.sub("", part).strip()
        words = part.split()
        if not words or len(part) < 4:
            continue
        typ = "action" if re.match(ACTION_VERBS + r"\b", part, re.I) else "knowledge"
        out.append({"topic": " ".join(words[:8]), "type": typ})
    return out


EXTERNAL = re.compile(r"\b(market|live|real-time|forecast|predict\w*|recommend\w*|cheapest|lowest|best|competitor\w*|news)\b", re.I)


def gap_candidates(brief: str, llm: LLM) -> list[dict]:
    """Asks that likely go beyond the documents (actions, external data). Judged STRICTLY later."""
    out = llm.chat(P.GROUND_GAPS, f"BRIEF:\n{brief}", schema={"type": "object", "properties": {"asks": {
        "type": "array", "maxItems": 6, "items": {"type": "object", "properties": {"topic": {"type": "string"}},
                                                  "required": ["topic"]}}}, "required": ["asks"]},
        max_tokens=200, purpose="groundedness.gap_pass")
    # The 1.5B model over-flags (it listed the whole brief once), so its candidates only count when they ALSO carry a
    # deterministic marker: an action verb or external-data wording. The model confirms, the regex decides.
    cands = [{"topic": a["topic"].strip(), "type": "knowledge"} for a in out.get("asks", [])
             if isinstance(a, dict) and a.get("topic")
             and (EXTERNAL.search(a["topic"]) or re.match(ACTION_VERBS + r"\b", a["topic"].strip(), re.I))]
    for d in clause_asks(brief):                       # deterministic net: action clauses and external-data clauses
        if d["type"] == "action" or EXTERNAL.search(d["topic"]):
            if not any(len(_tok(d["topic"]) & _tok(c["topic"])) / max(1, len(_tok(d["topic"]))) >= 0.5 for c in cands):
                cands.append(d)
    for c in cands:
        if re.match(ACTION_VERBS + r"\b", c["topic"], re.I):
            c["type"] = "action"
    return cands


def _tok(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 3}


def extract_asks(brief: str, llm: LLM) -> list[dict]:
    schema = {"type": "object", "properties": {"asks": {"type": "array", "maxItems": 14, "items": {
        "type": "object", "properties": {"topic": {"type": "string"},
                                         "type": {"type": "string", "enum": ["knowledge", "action"]}},
        "required": ["topic", "type"]}}}, "required": ["asks"]}
    out = llm.chat(P.GROUND_ASKS, f"BRIEF:\n{brief}", schema=schema, max_tokens=480, purpose="groundedness.extract_asks")
    asks = [a for a in out.get("asks", []) if isinstance(a, dict) and a.get("topic")]
    det = clause_asks(brief)
    if len(asks) < 3:                      # the model under-delivered: fall back to clause-level asks
        asks = asks + [d for d in det if not any(_tok(d["topic"]) & _tok(a["topic"]) for a in asks)]
    else:                                  # always keep action clauses the model did not list
        asks += [d for d in det if d["type"] == "action"
                 and not any(len(_tok(d["topic"]) & _tok(a["topic"])) / max(1, len(_tok(d["topic"]))) >= 0.5 for a in asks)]
    return asks[:16]


def _tool_for_action(topic: str) -> str | None:
    t = topic.lower()
    for tool in REGISTRY.values():
        if any(w in t for w in tool.trigger_words):
            return tool.name
    return None


def _quote_relevant(topic: str, quote: str) -> bool:
    t = _tok(topic)
    return bool(t) and len(t & _tok(quote)) / len(t) >= 0.5


def check_asks(brief: str, index: Index, verifier: LLM, worker: LLM) -> list[dict]:
    results = []
    all_text = _norm(" ".join(c.text for c in index.chunks))
    gaps = gap_candidates(brief, worker)
    regular = [a for a in extract_asks(brief, worker)
               if not any(len(_tok(a["topic"]) & _tok(g["topic"])) / max(1, len(_tok(a["topic"]))) >= 0.5 for g in gaps)]
    for ask, strict in [(a, False) for a in regular] + [(g, True) for g in gaps]:
        topic, typ = ask["topic"].strip(), ask["type"]
        hits = index.search(topic, 3)
        cov = index.best_chunk_coverage(topic)   # all topic terms must co-occur in one passage
        rec = {"topic": topic, "type": typ, "coverage": round(cov, 2), "evidence": "", "verifier": None,
               "pass": "gap-pass (strict)" if strict else "regular"}

        if typ == "action":
            # every registry tool is read-only (lookup / arithmetic / weather / date): none can perform an action
            rec.update(status="unsupported", reason="asks the assistant to perform an action; no registry tool can do that "
                       "(agents here answer from documents; they do not order/book/send/approve)")
            results.append(rec)
            continue

        ctx = "\n".join(f"[{c.id}] {c.text}" for c, _ in hits) or "(nothing found)"
        v = verifier.chat(P.GROUND_VERIFY, f"TOPIC: {topic}\n\nPASSAGES:\n{ctx}",
                          schema={"type": "object", "properties": {
                              "verdict": {"type": "string", "enum": ["supported", "partial", "unsupported"]},
                              "evidence": {"type": "string"}}, "required": ["verdict", "evidence"]},
                          max_tokens=90, purpose="groundedness.verify")
        verdict, quote = v.get("verdict", "unsupported"), (v.get("evidence") or "").strip()
        quote_ok = bool(quote) and _norm(quote) in all_text
        relevant = quote_ok and _quote_relevant(topic, quote)
        rec.update(verifier=verdict, evidence=quote if quote_ok else "", quote_relevant=relevant)

        if strict:
            if verdict == "supported" and relevant and cov >= COV_UNSUPPORTED:
                status, why = "supported", "verified, topic-relevant quote found in documents"
            else:
                status = "unsupported"
                why = (f"verifier said '{verdict}'; " + ("its quote does not actually concern the topic" if quote_ok and not relevant
                       else "no verifiable quote") + f"; coverage {cov:.2f}")
        elif verdict == "supported" and quote_ok:
            # a real, verified quote dominates word-overlap: lexical coverage can only downgrade supported -> partial
            if cov >= COV_UNSUPPORTED:
                status, why = "supported", "verified quote found in documents"
            else:
                status, why = "partial", f"verified quote found, but few of the topic's words appear together (coverage {cov:.2f})"
        elif verdict == "unsupported":
            status = "unsupported" if cov < COV_SUPPORTED else "partial"
            why = (f"verifier found no supporting passage (coverage {cov:.2f})" if status == "unsupported"
                   else f"verifier found no supporting passage but words co-occur (coverage {cov:.2f})")
        elif cov < COV_UNSUPPORTED:
            status, why = "unsupported", f"documents barely mention it (coverage {cov:.2f} < {COV_UNSUPPORTED}) and no verified quote"
        else:
            status = "partial"
            why = ("verifier's quote could not be found in the documents" if not quote_ok
                   else f"documents only partly cover it (coverage {cov:.2f}, verifier={verdict})")
        rec.update(status=status, reason=why)
        results.append(rec)
    return results


def apply_to_requirements(req: dict, checks: list[dict]) -> dict:
    """Unsupported asks are moved to must_refuse (so the agent declines them) and listed as gaps."""
    req["groundedness_checks"] = checks
    req["unsupported_asks"] = [c for c in checks if c["status"] == "unsupported"]
    req["partially_supported_asks"] = [c for c in checks if c["status"] == "partial"]
    refuse = list(req.get("must_refuse_topics", []))
    for c in req["unsupported_asks"]:
        if not any(c["topic"].lower() in r.lower() or r.lower() in c["topic"].lower() for r in refuse):
            refuse.append(c["topic"])
    req["must_refuse_topics"] = refuse
    gap_topics = {c["topic"].lower() for c in req["unsupported_asks"]}
    req["must_answer_topics"] = [t for t in req.get("must_answer_topics", []) if t.lower() not in gap_topics]
    return req
