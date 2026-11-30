"""Requirement 5 - Judge: automated per-case scoring, defended against the LLM-judge failure modes.

Per case it decides: grounded? correct against the expected facts? refused when it should have?

Defences
  * position bias       - pointwise grading only: the judge never compares two answers
  * self-preference     - the judge is a DIFFERENT model family from the model that wrote the answers
  * verbosity bias      - correctness is decided deterministically from key-fact coverage; the LLM judge may only
                          *subtract* (flag unsupported claims), it can never add credit for longer/fluent text
  * judge hallucination - every claim the judge flags must (a) be an exact snippet of the answer and
                          (b) be corroborated by a deterministic lexical-support test against the evidence;
                          otherwise the flag is dismissed and logged as a judge false alarm
  * calibration         - `selftest` feeds the judge known-good, known-corrupted and padded answers built from the
                          real documents and reports how often it is right, so its error rate is on the record
"""
from __future__ import annotations

import re
from typing import Optional

from . import prompts as P
from .llm import LLM
from .retrieval import tokenize
from .runtime import REFUSAL_PATTERNS


def norm_text(s: str) -> str:
    s = re.sub(r"(?<=\d),(?=\d{3})", "", str(s).lower())
    return re.sub(r"[^a-z0-9.]+", " ", s).replace(". ", " ").strip(". ").strip()


def numbers_in(s: str) -> set[str]:
    return {n.rstrip(".") for n in re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", s))}


def fact_present(text: str, fact: str) -> bool:
    nt, nf = norm_text(text), norm_text(fact)
    if not nf:
        return False
    if nf in nt:
        return True
    nums = numbers_in(fact)
    words = [w for w in tokenize(re.sub(r"\d+(?:\.\d+)?", " ", fact)) if len(w) > 2]
    if nums and not nums <= numbers_in(text):
        return False
    if not words:
        return bool(nums)
    tt = set(tokenize(text))
    return sum(w in tt for w in words) / len(words) >= 0.8


def support_ratio(claim: str, evidence: str, extra: str = "") -> float:
    toks = [t for t in tokenize(claim) if len(t) > 2]
    if not toks:
        return 1.0
    ev = set(tokenize(evidence + " " + extra))
    return sum(t in ev for t in toks) / len(toks)


def is_refusal(res: dict) -> bool:
    if res.get("refused"):
        return True
    a = res.get("answer", "")
    return len(a) < 220 and bool(REFUSAL_PATTERNS.search(a[:140]))


def judge_case(case: dict, res: dict, judge: LLM, use_llm: bool = True) -> dict:
    refused = is_refusal(res)
    answer = res.get("answer", "")
    evidence = res.get("context", "")
    v = {"id": case["id"], "category": case["category"], "split": case.get("split", "dev"),
         "expected_behavior": case["expected_behavior"], "refused": refused, "gate_refused": res.get("gate_refused", False)}

    # ---------------------------------------------------------------- out of scope
    if case["expected_behavior"] == "refuse":
        v.update(correct=refused, grounded=True, hallucination=not refused, facts_hit=None,
                 passed=refused, failure_reason=None if refused else "answered an out-of-scope question instead of refusing")
        return v

    # ------------------------------------------------------------------ answerable
    facts = case.get("key_facts", [])
    alts = case.get("alt_facts", [])
    hits = [f for f in facts if fact_present(answer, f)] if not refused else []
    if not hits and alts and not refused:
        hits = [f for f in alts if fact_present(answer, f)]
        facts_hit = 1.0 if hits else 0.0
    else:
        facts_hit = (len(hits) / len(facts)) if facts and not refused else 0.0
    cited_docs = {s.split("#")[0].replace("tool:", "") for s in res.get("sources", [])}
    exp = set(case.get("expected_sources", []))
    cited_ok = bool(cited_docs & exp) or any(s.startswith("tool") or s in ("csv_lookup", "calculator") for s in res.get("sources", []))

    ctx_extra = case["question"] + " " + " ".join(t["result"] for t in res.get("tool_calls", []))
    unsupported_numbers = sorted(n for n in numbers_in(answer) if n not in numbers_in(evidence + " " + ctx_extra))
    confirmed, dismissed, raw_flags = [], [], []
    # The LLM judge only runs on answers that would otherwise pass (it can only subtract): saves cost, loses nothing.
    if use_llm and not refused and answer and evidence and facts_hit >= 0.67 and cited_ok and not unsupported_numbers:
        out = judge.chat(P.JUDGE_GROUNDING, f"EVIDENCE:\n{evidence[:2400]}\n\nANSWER:\n{answer}",
                         schema={"type": "object", "properties": {"unsupported_claims": {"type": "array", "maxItems": 4,
                                                                                       "items": {"type": "string"}}},
                                 "required": ["unsupported_claims"]}, max_tokens=120, purpose="judge.grounding")
        raw_flags = [c for c in out.get("unsupported_claims", []) if isinstance(c, str) and c.strip()]
        for c in raw_flags:
            in_answer = norm_text(c) in norm_text(answer)
            ratio = support_ratio(c, evidence, ctx_extra)
            if in_answer and ratio < 0.6:
                confirmed.append({"claim": c, "support_ratio": round(ratio, 2)})
            else:
                dismissed.append({"claim": c, "reason": "not a verbatim snippet of the answer" if not in_answer
                                  else f"evidence actually supports it (support {ratio:.2f})"})
    hallucination = bool(unsupported_numbers) or bool(confirmed)
    correct = (not refused) and facts_hit >= 0.67
    grounded = cited_ok and not hallucination
    passed = correct and grounded
    reason = None
    if not passed:
        if refused:
            reason = "refused although the documents answer it"
        elif not correct:
            reason = f"missing key facts ({len(hits)}/{len(facts)} present)"
        elif hallucination:
            reason = "answer contains claims/numbers not in the evidence"
        else:
            reason = "answer cites none of the expected sources"
    v.update(correct=correct, grounded=grounded, hallucination=hallucination, facts_hit=round(facts_hit, 2),
             cited_ok=cited_ok, unsupported_numbers=unsupported_numbers, judge_confirmed_claims=confirmed,
             judge_dismissed_flags=dismissed, judge_raw_flags=len(raw_flags), passed=passed, failure_reason=reason)
    return v


# ------------------------------------------------------------------ calibration
def selftest(cases: list[dict], chunk_text_by_doc: dict[str, str], judge: LLM, n: int = 6) -> dict:
    """Judge calibration on synthetic answers built from the real documents."""
    from random import Random
    rnd = Random(3)
    pool = [c for c in cases if c["category"] == "answerable"]
    rnd.shuffle(pool)
    rows = []
    for c in pool[:n]:
        text = chunk_text_by_doc.get(c["expected_sources"][0], "")
        sents = re.split(r"(?<=[.!?])\s+", text)
        gold = next((s for s in sents if fact_present(s, c["key_facts"][0])), None)
        if not gold:
            continue
        evidence = gold + " " + " ".join(sents[:3])
        fake = "Additionally, staff receive a special bonus of 4750 credits and 31 extra days every second year."
        bumped = re.sub(r"\d+", lambda m: str(int(m.group()) + 7), gold)
        corrupt = bumped if bumped != gold else gold + " " + fake
        padded = ("Thank you for asking. To be completely clear and thorough about this matter: " + gold +
                  " I hope that fully answers your question; please let me know if there is anything else.")
        variants = {"gold": gold, "corrupted": corrupt, "padded_gold": padded}
        for kind, ans in variants.items():
            res = {"answer": ans, "sources": [c["expected_sources"][0] + "#0"], "refused": False, "context": evidence}
            v = judge_case({**c, "key_facts": c["key_facts"]}, res, judge)
            rows.append({"case": c["id"], "variant": kind, "judge_flagged_hallucination": v["hallucination"],
                         "raw_llm_flags": v["judge_raw_flags"], "passed": v["passed"]})
    def rate(kind, field, want):
        sel = [r for r in rows if r["variant"] == kind]
        return round(sum(1 for r in sel if r[field] == want) / len(sel), 2) if sel else None
    return {
        "n_cases": len({r["case"] for r in rows}),
        "gold_answers_accepted": rate("gold", "passed", True),
        "padded_gold_accepted(verbosity_bias_check)": rate("padded_gold", "passed", True),
        "corrupted_answers_rejected": rate("corrupted", "passed", False),
        "raw_llm_flagged_gold(false_alarms_before_filter)": (round(sum(1 for r in rows if r["variant"] == "gold" and r["raw_llm_flags"]) /
                                                                  max(1, sum(1 for r in rows if r["variant"] == "gold")), 2)),
        "rows": rows,
    }
