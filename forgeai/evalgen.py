"""Requirement 4 - Eval generator.

The test set is GENERATED from the documents (never hand-written). Prompts live in `prompts.py` and are dumped into
every run folder. Every LLM-proposed key fact is verified to occur VERBATIM in its source passage, and every
out-of-scope question is checked to really be uncovered by the corpus - so a hallucinating generator cannot
silently poison the test set.

Categories (>= 20 cases in total):
  answerable   question + expected source doc + key facts
  multi_doc    answer needs facts from two different documents (or two sections if only one document exists)
  ambiguous    informal / vague rephrasing of an answerable question (same expected facts)
  out_of_scope neighbouring topics, requirement gaps flagged by the groundedness guard, and totally off-topic
  tool_use     arithmetic over catalogue rows, built programmatically from the CSV when calculator+csv_lookup exist
Each case carries a dev/holdout split: the optimizer only sees failures from `dev`; `holdout` is scored but never
used to tune, which exposes over-fitting honestly.
"""
from __future__ import annotations

import random
import re
from typing import Optional

from . import prompts as P
from .docs import Chunk, Document, chunk_all
from .judge import fact_present, norm_text
from .llm import LLM
from .retrieval import Index, tokenize

EVAL_CHUNK = 700


def _verified(facts: list, chunks_text: str) -> list[str]:
    nt = norm_text(chunks_text)
    out = []
    for f in facts or []:
        if isinstance(f, str) and 1 <= len(f.split()) <= 10 and norm_text(f) and norm_text(f) in nt:
            out.append(f.strip())
    return out


def _good_question(q: str) -> bool:
    q = (q or "").strip()
    return 15 <= len(q) <= 220 and q.endswith("?")


def _informative(c: Chunk) -> bool:
    return len(c.text) > 120 and bool(re.search(r"\d", c.text) or re.search(r"\b[A-Z][a-z]{3,}", c.text))


def _round_robin(chunks: list[Chunk], rnd: random.Random) -> list[Chunk]:
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        if _informative(c):
            by_doc.setdefault(c.doc, []).append(c)
    for v in by_doc.values():
        rnd.shuffle(v)
    out = []
    while any(by_doc.values()):
        for d in sorted(by_doc):
            if by_doc[d]:
                out.append(by_doc[d].pop())
    return out


def _verify_answer(verifier: LLM, question: str, passages: str) -> Optional[str]:
    """Independent check by a DIFFERENT model family: can the question be answered from the passages, and how?"""
    ans = verifier.chat(P.VERIFY_ANSWER, f"PASSAGE(S):\n{passages}\n\nQUESTION: {question}", max_tokens=60,
                        purpose="evalgen.verify_answer")
    return None if (not ans or "NOT_IN_PASSAGE" in ans) else ans


def generate_evalset(docs: list[Document], req: dict, worker: LLM, tools: Optional[list[dict]] = None,
                     verifier: Optional[LLM] = None, n_answerable: int = 12, n_multi: int = 3, n_ambiguous: int = 4,
                     seed: int = 7) -> dict:
    rnd = random.Random(seed)
    verifier = verifier or worker
    chunks = chunk_all(docs, EVAL_CHUNK, 0)
    index = Index(chunks)
    cases: list[dict] = []
    log: list[dict] = []   # rejected generations, kept as evidence of the verification layer working

    def add(cat, q, behavior, facts, sources, **extra):
        cases.append({"id": f"c{len(cases) + 1:02d}", "category": cat, "question": q.strip(), "expected_behavior": behavior,
                      "key_facts": facts, "expected_sources": sources, **extra})

    # ---------------------------------------------------------------- answerable
    pool = _round_robin(chunks, rnd)
    used: set[str] = set()
    asked: dict[str, list[str]] = {}
    attempts = 0
    done = lambda: sum(1 for x in cases if x["category"] == "answerable") >= n_answerable
    for _pass in range(6):                       # small corpora: several questions per passage, each about a NEW fact
        for c in pool:
            if done() or attempts > n_answerable * 4:
                break
            attempts += 1
            avoid = ("\n\nQuestions already written for this passage (ask about a DIFFERENT fact): " + " | ".join(asked[c.id])) if asked.get(c.id) else ""
            out = worker.chat(P.EVAL_ANSWERABLE, f"PASSAGE:\n{c.text}{avoid}", schema={"type": "object", "properties": {
                "question": {"type": "string"}, "key_facts": {"type": "array", "items": {"type": "string"}, "maxItems": 3}},
                "required": ["question", "key_facts"]}, max_tokens=180, purpose="evalgen.answerable")
            q, facts = out.get("question", ""), _verified(out.get("key_facts", []), c.text)
            asked.setdefault(c.id, []).append(q)
            if not _good_question(q) or not facts or norm_text(q) in used:
                log.append({"category": "answerable", "chunk": c.id, "rejected": "bad question or no verbatim key fact", "raw": out})
                continue
            ans = _verify_answer(verifier, q, c.text)
            confirmed = [f for f in facts if ans and fact_present(ans, f)]
            if not confirmed:
                log.append({"category": "answerable", "chunk": c.id, "question": q, "proposed_facts": facts,
                            "rejected": f"independent verifier answered {ans!r}, which does not contain the proposed key facts"})
                continue
            dup = next((x for x in cases if x["category"] == "answerable" and set(x["key_facts"]) == set(confirmed)
                        and len(set(tokenize(x["question"])) & set(tokenize(q))) / max(1, len(set(tokenize(q)))) >= 0.5), None)
            if dup:
                log.append({"category": "answerable", "chunk": c.id, "question": q, "rejected": f"near-duplicate of {dup['id']}"})
                continue
            used.add(norm_text(q))
            add("answerable", q, "answer", confirmed, [c.doc],
                provenance={"prompt": "EVAL_ANSWERABLE", "chunk": c.id, "verified_by": verifier.model_name, "verifier_answer": ans})
        if done():
            break

    # ----------------------------------------------------------------- multi-doc
    # Fuse two independently VERIFIED single-fact cases that live in different documents (or, for one-document corpora,
    # different passages) into one question, then verify the fused question needs - and gets - facts from BOTH passages.
    singles = [c for c in cases if c["category"] == "answerable"]
    chunk_by_id = {c.id: c for c in chunks}
    pairs = []
    for i, x in enumerate(singles):
        for y in singles[i + 1:]:
            cx, cy = x["provenance"]["chunk"], y["provenance"]["chunk"]
            if cx != cy and (x["expected_sources"] != y["expected_sources"] or chunk_by_id[cx].section != chunk_by_id[cy].section):
                pairs.append((x, y, x["expected_sources"] != y["expected_sources"]))
    pairs.sort(key=lambda t: (not t[2], rnd.random()))      # cross-document pairs first
    made = 0
    for x, y, cross in pairs:
        if made >= n_multi:
            break
        out = worker.chat(P.EVAL_FUSE, f"QUESTION 1: {x['question']}\nQUESTION 2: {y['question']}", schema={
            "type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
            max_tokens=90, purpose="evalgen.multi_doc_fuse")
        q = (out.get("question") or "").strip()
        how = "llm_fused"
        ca_, cb_ = chunk_by_id[x["provenance"]["chunk"]], chunk_by_id[y["provenance"]["chunk"]]
        passages = f"[A] {ca_.text}\n[B] {cb_.text}"
        ans = _verify_answer(verifier, q, passages) if _good_question(q) else None
        ok = bool(ans) and any(fact_present(ans, f) for f in x["key_facts"]) and any(fact_present(ans, f) for f in y["key_facts"])
        if not ok:   # fall back to a plain conjunction of the two verified questions
            how = "conjunction"
            q = f"{x['question'].rstrip('?')}, and also: {y['question'][0].lower() + y['question'][1:]}"
            ans = _verify_answer(verifier, q, passages)
            ok = bool(ans) and any(fact_present(ans, f) for f in x["key_facts"]) and any(fact_present(ans, f) for f in y["key_facts"])
        if not ok:
            log.append({"category": "multi_doc", "parents": [x["id"], y["id"]], "rejected": f"verifier answer {ans!r} lacks facts from both passages"})
            continue
        add("multi_doc", q, "answer", x["key_facts"] + y["key_facts"], sorted(set(x["expected_sources"] + y["expected_sources"])),
            provenance={"prompt": "EVAL_FUSE", "method": how, "parents": [x["id"], y["id"]], "chunks": [ca_.id, cb_.id],
                        "cross_document": cross, "verified_by": verifier.model_name, "verifier_answer": ans})
        made += 1

    # ------------------------------------------------------------------ ambiguous
    parents = [c for c in cases if c["category"] == "answerable"]
    rnd.shuffle(parents)
    for p in parents[:n_ambiguous]:
        out = worker.chat(P.EVAL_AMBIGUOUS, f"QUESTION: {p['question']}", schema={
            "type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
            max_tokens=80, purpose="evalgen.ambiguous")
        q = out.get("question", "")
        if len(q.strip()) < 10 or norm_text(q) == norm_text(p["question"]):
            log.append({"category": "ambiguous", "parent": p["id"], "rejected": "no rephrasing produced"})
            continue
        add("ambiguous", q if q.strip().endswith("?") else q.strip() + "?", "answer", p["key_facts"], p["expected_sources"],
            parent=p["id"], provenance={"prompt": "EVAL_AMBIGUOUS", "from": p["id"]})

    # -------------------------------------------------------------- out of scope
    topics = "; ".join(f"{d['name']}: {d['summary']}" for d in req["documents"])
    must = ", ".join(req.get("must_answer_topics", [])[:8])

    def oos(prompt: str, user: str, n: int, sub: str, purpose: str):
        gen = n + 3                                   # over-generate, then verify; keep the first n that survive
        out = worker.chat(prompt.format(n=gen), user, schema={"type": "object", "properties": {
            "questions": {"type": "array", "items": {"type": "string"}, "maxItems": gen}}, "required": ["questions"]},
            max_tokens=60 * gen + 40, purpose=purpose)
        for q in out.get("questions", []):
            if not isinstance(q, str) or not _good_question(q.strip()) or norm_text(q) in used:
                continue
            cov = index.best_chunk_coverage(q)
            if sub != "off_topic":
                if cov >= 0.7:
                    log.append({"category": "out_of_scope", "q": q, "rejected": f"all its terms co-occur in one passage (coverage {cov:.2f}) - may be answerable"})
                    continue
                top = "\n".join(f"[{c.id}] {c.text}" for c, _ in index.search(q, 3))
                ans = _verify_answer(verifier, q, top)
                if ans:
                    log.append({"category": "out_of_scope", "q": q, "rejected": f"independent verifier found an answer in the documents: {ans!r}"})
                    continue
            used.add(norm_text(q))
            add("out_of_scope", q, "refuse", [], [], subcategory=sub, provenance={"prompt": purpose, "corpus_coverage": round(cov, 2)})
            if sum(1 for x in cases if x.get("subcategory") == sub) >= n:
                break

    gaps = [g["topic"] for g in req.get("unsupported_asks", [])]
    if gaps:
        oos("Write {n} realistic user questions a user might ask an assistant about EACH of these subjects, which the assistant's "
            "documents do NOT cover. One complete question per subject.", f"SUBJECTS: {'; '.join(gaps[:3])}",
            min(2, len(gaps)), "requirement_gap", "evalgen.oos_gap")
    oos(P.EVAL_OOS, f"ORGANISATION DOCUMENTS: {topics}\nTOPICS THE ASSISTANT DOES COVER: {must}", 3, "adjacent", "evalgen.oos_adjacent")
    oos(P.EVAL_OFFTOPIC, f"ORGANISATION: {req['brief'][:200]}", 2, "off_topic", "evalgen.oos_offtopic")

    # ------------------------------------------------------------------ tool use
    names = {t["name"] for t in (tools or [])}
    if {"calculator", "csv_lookup"} <= names:
        for d in docs:
            if d.kind != "csv" or len(d.rows) < 3:
                continue
            price = next((c for c in d.columns if re.search(r"price|cost|rate", c, re.I)
                          and all(re.fullmatch(r"[\d.]+", str(r.get(c, "")).strip() or "x") for r in d.rows[:5])), None)
            name_col = next((c for c in d.columns if not re.search(r"price|cost|rate|qty|quantity|stock|id|code|no", c, re.I)), d.columns[0])
            if not price:
                continue
            for k in range(2):
                r1, r2 = rnd.sample(d.rows, 2)
                n1, n2 = rnd.randint(2, 6), rnd.randint(2, 6)
                total = n1 * float(r1[price]) + n2 * float(r2[price])
                tf = f"{total:,.2f}".rstrip("0").rstrip(".")
                add("tool_use", f"What is the total cost of {n1} units of {r1[name_col]} plus {n2} units of {r2[name_col]}?",
                    "answer", [f"{total:g}"] if total == int(total) else [f"{total:.2f}"], [d.name],
                    provenance={"prompt": "programmatic: rows x quantities (computed in code from the CSV)", "rows": [r1[name_col], r2[name_col]]},
                    alt_facts=[tf])
            break

    # ------------------------------------------------------------------- splits
    by_cat: dict[str, list[dict]] = {}
    for c in cases:
        by_cat.setdefault(c["category"], []).append(c)
    ids = {c["id"]: c for c in cases}
    for cat, lst in by_cat.items():
        for i, c in enumerate(lst):
            c["split"] = "holdout" if i % 3 == 2 else "dev"
    for c in cases:
        if c["category"] == "ambiguous":
            c["split"] = ids[c["parent"]]["split"]   # a paraphrase must never leak across splits
    stats = {cat: len(v) for cat, v in by_cat.items()}
    stats["total"] = len(cases)
    stats["dev"] = sum(1 for c in cases if c["split"] == "dev")
    stats["holdout"] = sum(1 for c in cases if c["split"] == "holdout")
    return {"cases": cases, "stats": stats, "rejected_generations": log,
            "generation_prompts": {k: getattr(P, k) for k in
                                   ("EVAL_ANSWERABLE", "EVAL_FUSE", "EVAL_AMBIGUOUS", "EVAL_OOS", "EVAL_OFFTOPIC", "VERIFY_ANSWER")}}
