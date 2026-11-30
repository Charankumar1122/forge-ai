"""Requirement 6 - Critic-optimizer loop.

run evals -> classify EVERY failure into one category -> apply a TARGETED fix (never a full regeneration) -> re-run.
At most 3 iterations. Every change is logged: what changed, why, which failures it addressed, score before/after.

Failure categories (assigned by deterministic rules over the evidence, not by an LLM opinion)
  retrieval_miss  the expected facts were never in the retrieved context
  wrong_refusal   the agent refused although the retrieved context contained the answer
  hallucination   answered an out-of-scope question, or put claims/numbers in the answer that the evidence lacks
  prompt_defect   the context had the answer, the agent did not refuse, but the answer is wrong/incomplete/uncited

Targeted fixes (one lever per category per iteration)
  retrieval_miss  -> raise top_k when the gold passage ranked just below the cut-off; enlarge chunks when no chunk holds
                     the whole fact; otherwise enable query expansion
  wrong_refusal   -> relax the coverage gate if it did the refusing, else add a prompt rule
  hallucination   -> calibrate the coverage gate on dev data (refuse the out-of-scope, keep the answerable) and/or add a
                     grounding rule
  prompt_defect   -> add one general rule written by the model from the failing examples (validated for generality)
Changes are kept only if the dev score does not drop; otherwise the iteration is reverted and the reversal is logged.
Only `dev` failures drive fixes; `holdout` is reported every iteration but never used to tune.
"""
from __future__ import annotations

import copy
import re
import time
from pathlib import Path
from typing import Callable, Optional

from . import prompts as P
from .generator import render_prompt
from .judge import fact_present, judge_case
from .llm import LLM, BudgetExceeded
from .retrieval import tokenize
from .runtime import Agent

CATS = ["retrieval_miss", "wrong_refusal", "hallucination", "prompt_defect"]

RULE_BANK = {
    "wrong_refusal": "Refuse only when no passage mentions the topic; if a passage contains the requested fact, answer with it.",
    "hallucination": "State only facts written in the passages; if a detail asked about is not written there, set refused=true.",
    "prompt_defect": "Answer the exact question asked: give the specific number, name or duration from the passage in your first sentence and cite that passage id.",
    "citation": "In sources, list only the id of the passage that actually contains the fact you quote; never cite a passage you did not take the answer from.",
}
META_WORDS = re.compile(r"\b(examples?|questions?|specific|mention(?:ing)?|failing|eval)\b", re.I)
ACTION_WORDS = re.compile(r"\b(passages?|answer|answers|sources?|refuse|cite|quote|documents?)\b", re.I)


# ----------------------------------------------------------------- evaluation
def evaluate(definition: dict, bundle: Path, cases: list[dict], worker: LLM, judge: LLM,
             use_llm_judge: bool = True, only_split: Optional[str] = None,
             on_case: Optional[Callable] = None) -> list[dict]:
    agent = Agent(definition, bundle, worker)
    recs = []
    for c in cases:
        if only_split and c.get("split") != only_split:
            continue
        t0 = time.time()
        res = agent.respond(c["question"])
        lat = time.time() - t0
        v = judge_case(c, res, judge, use_llm=use_llm_judge)
        rec = {"case": c, "result": res, "verdict": v, "latency_s": round(lat, 2)}
        recs.append(rec)
        if on_case:
            on_case(rec)
    return recs


def scorecard(recs: list[dict]) -> dict:
    def rate(rows, key="passed"):
        return round(sum(1 for r in rows if r["verdict"][key]) / len(rows), 3) if rows else None
    dev = [r for r in recs if r["verdict"]["split"] == "dev"]
    hold = [r for r in recs if r["verdict"]["split"] == "holdout"]
    ans = [r for r in recs if r["verdict"]["expected_behavior"] == "answer"]
    oos = [r for r in recs if r["verdict"]["expected_behavior"] == "refuse"]
    refused = [r for r in recs if r["verdict"]["refused"]]
    cats = sorted({r["verdict"]["category"] for r in recs})
    return {
        "n_cases": len(recs), "pass_rate": rate(recs), "dev_pass_rate": rate(dev), "holdout_pass_rate": rate(hold),
        "n_dev": len(dev), "n_holdout": len(hold),
        "by_category": {c: {"n": sum(1 for r in recs if r["verdict"]["category"] == c),
                            "pass_rate": rate([r for r in recs if r["verdict"]["category"] == c])} for c in cats},
        "groundedness_rate(answerable)": rate(ans, "grounded"),
        "hallucinations": sum(1 for r in recs if r["verdict"].get("hallucination")),
        "refusal_recall(oos)": round(sum(1 for r in oos if r["verdict"]["refused"]) / len(oos), 3) if oos else None,
        "refusal_precision": round(sum(1 for r in refused if r["verdict"]["expected_behavior"] == "refuse") / len(refused), 3) if refused else None,
        "wrong_refusals": sum(1 for r in ans if r["verdict"]["refused"]),
        "mean_facts_hit(answerable)": round(sum(r["verdict"]["facts_hit"] or 0 for r in ans) / len(ans), 3) if ans else None,
        "mean_latency_s": round(sum(r["latency_s"] for r in recs) / max(1, len(recs)), 2),
    }


# ------------------------------------------------------------ classification
def classify(rec: dict) -> Optional[str]:
    v, c, res = rec["verdict"], rec["case"], rec["result"]
    if v["passed"]:
        return None
    if c["expected_behavior"] == "refuse":
        return "hallucination"
    ctx = res.get("context", "")
    facts = c.get("key_facts", []) + c.get("alt_facts", [])
    present = sum(fact_present(ctx, f) for f in c.get("key_facts", []))
    alt_present = any(fact_present(ctx, f) for f in c.get("alt_facts", []))
    retrieval_ok = alt_present or (present / max(1, len(c.get("key_facts", [])))) >= 0.67
    if c["category"] == "tool_use":
        retrieval_ok = retrieval_ok or bool(res.get("tool_calls"))
    if not retrieval_ok:
        return "retrieval_miss"
    if v["refused"]:
        return "wrong_refusal"
    if v.get("hallucination"):
        return "hallucination"
    return "prompt_defect"


def classify_all(recs: list[dict]) -> dict:
    out = {k: [] for k in CATS}
    for r in recs:
        k = classify(r)
        r["verdict"]["failure_category"] = k
        if k:
            out[k].append(r)
    return out


# ------------------------------------------------------------------- fixing
def _gold_rank(agent: Agent, rec: dict) -> Optional[int]:
    """Rank (1-based) of the best chunk that contains the expected facts, under the current retrieval settings."""
    c = rec["case"]
    sc = agent.index.scores(rec["result"].get("query") or c["question"])
    order = sorted(range(len(sc)), key=lambda i: -sc[i])
    for r, i in enumerate(order, 1):
        txt = agent.chunks[i].text
        if sc[i] > 0 and any(fact_present(txt, f) for f in c.get("key_facts", []) + c.get("alt_facts", [])):
            return r
    return None


def _general_rule(cat: str, fails: list[dict], current: list[str], worker: LLM, questions: list[str]) -> tuple[str, str]:
    ex = "\n".join(f"- Question: {r['case']['question']}\n  Expected facts: {r['case']['key_facts']}\n  Agent answer: {r['result'].get('answer', '')[:160]}"
                   for r in fails[:3])
    out = worker.chat(P.PROMPT_PATCH, f"FAILURE TYPE: {cat}\nEXAMPLES:\n{ex}\n\nRULES ALREADY PRESENT:\n" + "\n".join(current),
                      schema={"type": "object", "properties": {"rule": {"type": "string"}}, "required": ["rule"]},
                      max_tokens=80, purpose=f"optimizer.rule.{cat}")
    rule = (out.get("rule") or "").strip()
    words = rule.split()
    toks = tokenize(rule)
    qgrams = {tuple(t[i:i + 3]) for q in questions for t in [tokenize(q)] for i in range(len(t) - 2)}
    rgrams = {tuple(toks[i:i + 3]) for i in range(len(toks) - 2)}
    ok = (6 <= len(words) <= 40 and not re.search(r"\d", rule) and not (qgrams & rgrams) and rule.lower() not in {x.lower() for x in current}
          and not META_WORDS.search(rule) and bool(ACTION_WORDS.search(rule)))   # rejects meta-rules about "examples"/"questions"
    if ok:
        return rule, "written by the model from the failing examples (passed generality check)"
    return RULE_BANK[cat], "model draft rejected (too specific/duplicate/malformed) -> general rule from bank"


def propose_and_apply(defn: dict, bundle: Path, dev_fail: dict, dev_recs: list[dict], worker: LLM, req: dict,
                      all_questions: list[str]) -> tuple[dict, list[dict]]:
    new = copy.deepcopy(defn)
    changes: list[dict] = []
    agent = Agent(defn, bundle, worker)
    r = new["retrieval"]

    def log(cat, lever, frm, to, why, recs):
        changes.append({"category": cat, "lever": lever, "from": frm, "to": to, "why": why,
                        "addresses": [x["case"]["id"] for x in recs]})

    # ---- retrieval_miss
    fails = dev_fail["retrieval_miss"]
    if fails:
        ranks = [_gold_rank(agent, f) for f in fails]
        found = [x for x in ranks if x]
        if found and max(found) <= 8 and r["top_k"] < 8 and max(found) > r["top_k"]:
            to = min(8, max(found))
            log("retrieval_miss", "retrieval.top_k", r["top_k"], to,
                f"gold passage ranked {sorted(found)} for {len(found)}/{len(fails)} misses - just below the top_k={r['top_k']} cut-off", fails)
            r["top_k"] = to
        elif sum(1 for x in ranks if x is None) >= max(1, len(fails) // 2) and r["chunk_size"] < 1200:
            to = int(r["chunk_size"] * 1.6)
            log("retrieval_miss", "retrieval.chunk_size", r["chunk_size"], to,
                "no chunk contains the expected fact for most misses: the fact is split across chunk boundaries or truncated", fails)
            r["chunk_size"], r["chunk_overlap"] = to, min(200, r["chunk_overlap"] + 60)
        elif not r.get("query_rewrite"):
            log("retrieval_miss", "retrieval.query_rewrite", False, True,
                "gold passage is ranked low or absent: user wording differs from document wording -> expand the query", fails)
            r["query_rewrite"] = True
        elif r["top_k"] < 8:
            log("retrieval_miss", "retrieval.top_k", r["top_k"], r["top_k"] + 2, "still missing with query expansion on: widen the cut-off", fails)
            r["top_k"] += 2

    # ---- hallucination (gate calibration + rule)
    fails = dev_fail["hallucination"]
    if fails:
        oos_fail = [f for f in fails if f["case"]["expected_behavior"] == "refuse"]
        if oos_fail:
            ans_ok = [x for x in dev_recs if x["case"]["expected_behavior"] == "answer" and x["verdict"]["passed"]]
            cand = sorted({round(x["result"]["coverage"], 3) for x in dev_recs})
            best, best_net = None, 0
            for t in [c + 0.001 for c in cand]:
                gained = sum(1 for f in oos_fail if f["result"]["coverage"] < t)
                lost = sum(1 for x in ans_ok if x["result"]["coverage"] < t)
                if gained - lost > best_net or (gained - lost == best_net and best is not None and gained - lost > 0 and t < best):
                    best, best_net = t, gained - lost
            if best is not None and best > r.get("min_coverage", 0):
                got = [f for f in oos_fail if f["result"]["coverage"] < best]
                lost = sum(1 for x in ans_ok if x["result"]["coverage"] < best)
                log("hallucination", "retrieval.min_coverage", r.get("min_coverage", 0), round(best, 3),
                    f"coverage gate calibrated on dev: refuses {len(got)}/{len(oos_fail)} answered out-of-scope questions "
                    f"while losing {lost} currently-passing answerable cases", got)
                r["min_coverage"] = round(best, 3)
        rest = [f for f in fails if not (f["case"]["expected_behavior"] == "refuse" and f["result"]["coverage"] < r.get("min_coverage", 0))]
        if rest and len(new["learned_rules"]) < 4:
            rule, how = _general_rule("hallucination", rest, new["learned_rules"], worker, all_questions)
            new["learned_rules"].append(rule)
            log("hallucination", "prompt.learned_rule", None, rule, how, rest)

    # ---- wrong_refusal
    fails = dev_fail["wrong_refusal"]
    if fails:
        gated = [f for f in fails if f["result"].get("gate_refused")]
        if gated and r.get("min_coverage", 0) > 0:
            to = round(min(f["result"]["coverage"] for f in gated) * 0.9, 3)
            log("wrong_refusal", "retrieval.min_coverage", r["min_coverage"], to,
                "the coverage gate itself refused answerable questions: relax it below their coverage", gated)
            r["min_coverage"] = to
        else:
            if len(new["learned_rules"]) < 4:
                rule, how = _general_rule("wrong_refusal", fails, new["learned_rules"], worker, all_questions)
                new["learned_rules"].append(rule)
                log("wrong_refusal", "prompt.learned_rule", None, rule, how, fails)

    # ---- prompt_defect
    fails = dev_fail["prompt_defect"]
    if fails and len(new["learned_rules"]) < 4:
        cite_fails = [f for f in fails if (f["verdict"].get("failure_reason") or "").startswith("answer cites none")]
        if len(cite_fails) * 2 >= len(fails) and RULE_BANK["citation"] not in new["learned_rules"]:
            rule, how = RULE_BANK["citation"], "deterministic diagnosis: the answers were right but cited the wrong passage -> citation rule from bank"
        else:
            rule, how = _general_rule("prompt_defect", fails, new["learned_rules"], worker, all_questions)
        new["learned_rules"].append(rule)
        log("prompt_defect", "prompt.learned_rule", None, rule, how, fails)

    new["version"] = defn["version"] + 1
    new["system_prompt"] = render_prompt(new["opening"], req, new["prompt_variant"], new["learned_rules"])
    return new, changes


# --------------------------------------------------------------------- loop
def optimize(defn: dict, bundle: Path, cases: list[dict], worker: LLM, judge: LLM, req: dict, max_iter: int = 3,
             target: float = 0.9, min_gain: float = 0.0, on_eval: Optional[Callable] = None,
             first_recs: Optional[list[dict]] = None) -> dict:
    questions = [c["question"] for c in cases]
    history: list[dict] = []
    stopped = "max iterations reached"

    def run(d, label):
        try:
            recs = evaluate(d, bundle, cases, worker, judge)
        except BudgetExceeded as e:
            return None, str(e)
        classify_all(recs)
        sc = scorecard(recs)
        if on_eval:
            on_eval(label, d, recs, sc)
        return (recs, sc), None

    res, err = (( first_recs, scorecard(first_recs)), None) if first_recs else run(defn, 0)
    if err:
        return {"final_definition": defn, "history": [], "stopped": err, "best_recs": [], "best_scorecard": None}
    if first_recs:
        classify_all(first_recs)
    best_def, (best_recs, best_sc) = defn, res
    history.append({"iteration": 0, "definition_version": defn["version"], "scorecard": best_sc, "changes": [], "kept": True,
                    "failure_counts": {k: len(v) for k, v in classify_all(best_recs).items()}})

    for it in range(1, max_iter + 1):
        dev_recs = [r for r in best_recs if r["verdict"]["split"] == "dev"]
        dev_fail = {k: [r for r in v if r["verdict"]["split"] == "dev"] for k, v in classify_all(best_recs).items()}
        n_fail = sum(len(v) for v in dev_fail.values())
        if n_fail == 0 or (best_sc["dev_pass_rate"] or 0) >= target:
            stopped = f"dev pass rate {best_sc['dev_pass_rate']} reached target {target}" if n_fail else "no dev failures left"
            break
        new_def, changes = propose_and_apply(best_def, bundle, dev_fail, dev_recs, worker, req, questions)
        if not changes:
            stopped = "no applicable targeted fix left for the remaining dev failures"
            break
        out, err = run(new_def, it)
        if err:
            stopped = f"budget: {err}"
            history.append({"iteration": it, "changes": changes, "kept": False, "note": f"aborted mid-evaluation: {err}"})
            break
        recs, sc = out
        before, after = best_sc["dev_pass_rate"] or 0, sc["dev_pass_rate"] or 0
        kept = after >= before and (sc["hallucinations"] <= best_sc["hallucinations"] + 1)
        entry = {"iteration": it, "definition_version": new_def["version"], "scorecard": sc, "changes": changes,
                 "score_before(dev)": before, "score_after(dev)": after,
                 "score_before(all)": best_sc["pass_rate"], "score_after(all)": sc["pass_rate"],
                 "kept": kept, "failure_counts": {k: len(v) for k, v in classify_all(recs).items()}}
        if not kept:
            entry["note"] = "REVERTED: dev score dropped, so the previous definition stays in force"
        history.append(entry)
        if kept:
            gain = after - before
            best_def, best_recs, best_sc = new_def, recs, sc
            if gain <= min_gain and it < max_iter:
                stopped = f"iteration {it} gained {gain:+.3f} on dev - stopped because further iterations stopped paying for themselves"
                break
        else:
            stopped = f"iteration {it} was reverted (dev {before:.3f} -> {after:.3f}); stopping rather than thrashing"
            break
    return {"final_definition": best_def, "history": history, "stopped": stopped,
            "best_recs": best_recs, "best_scorecard": best_sc}
