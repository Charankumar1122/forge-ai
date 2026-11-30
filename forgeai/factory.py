"""The factory: brief + document folder in -> tested agent + honest quality report out, unattended.

Pipeline (each stage's artifacts are written to the run folder as soon as they exist):
  intake -> groundedness guard -> [human checkpoint] -> tool selection -> agent generation -> eval generation
  -> judge calibration -> [prompt tournament] -> critic/optimizer loop (<=3 iterations) -> report
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Optional

from . import prompts as P
from .docs import chunk_all, load_folder
from .evalgen import generate_evalset
from .generator import VARIANTS, build_definition, make_opening, select_tools
from .groundedness import apply_to_requirements, check_asks
from .intake import InteractiveRequester, NoRequester, SimulatedRequester, render_requirements_md, run_intake
from .judge import fact_present, selftest
from .llm import Budget, BudgetExceeded, Trace, make_llms
from .optimizer import classify_all, evaluate, optimize, scorecard
from .report import render_report
from .retrieval import Index


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def _slim(rec: dict) -> dict:
    return {"case": rec["case"], "result": rec["result"], "verdict": rec["verdict"], "latency_s": rec["latency_s"]}


def human_checkpoint(out: Path, req: dict, mode: str, log) -> tuple[dict, dict]:
    """Stretch: the requester approves or edits the requirements document before generation proceeds."""
    info = {"mode": mode, "edited": False}
    if mode == "off":
        return req, info
    if mode == "auto":
        log("checkpoint: requirements auto-approved (non-interactive run)")
        return req, info
    path = out / "requirements.json"
    print(f"\n=== HUMAN CHECKPOINT ===\nRead {out / 'requirements.md'}.\nTo edit, change {path} (e.g. scope, must_refuse_topics) and save.")
    ans = input("Press Enter to approve, or type 'e' after editing the file: ").strip().lower()
    if ans.startswith("e"):
        new = json.loads(path.read_text())
        info["edited"] = new != req
        req = new
        (out / "requirements.md").write_text(render_requirements_md(req))
        log("checkpoint: requirements edited by the requester and reloaded")
    return req, info


def build(brief: str, docs_dir: str, out_dir: str, requester: str = "none", requester_profile: Optional[str] = None,
          worker_spec: Optional[str] = None, judge_spec: Optional[str] = None, max_iter: int = 3, target: float = 0.9,
          tournament: bool = True, checkpoint: str = "auto", max_tokens: Optional[int] = None,
          max_seconds: Optional[float] = None, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    budget = Budget(max_tokens=max_tokens, max_seconds=max_seconds)
    trace = Trace(out / "llm_calls.jsonl")
    worker, judge = make_llms(budget, trace, worker_spec, judge_spec)
    _dump(out / "generation_prompts.json", {k: v for k, v in vars(P).items() if k.isupper()})
    t_start = time.time()

    def stage(name):
        trace.set_stage(name)
        log(f"[{time.time() - t_start:6.0f}s] == {name}")

    docs = load_folder(docs_dir)
    if not docs:
        raise SystemExit(f"no readable documents in {docs_dir}")
    log(f"documents: {[d.name for d in docs]}")

    # 1. intake ------------------------------------------------------------
    stage("intake")
    req_obj = (InteractiveRequester() if requester == "interactive" else
               SimulatedRequester(Path(requester_profile).read_text(), worker) if requester == "simulated" else NoRequester())
    req = run_intake(brief, docs, worker, req_obj)

    # 2. groundedness guard -------------------------------------------------
    stage("groundedness")
    idx = Index(chunk_all(docs, 600, 80))
    req = apply_to_requirements(req, check_asks(brief, idx, judge, worker))
    _dump(out / "requirements.json", req)
    (out / "requirements.md").write_text(render_requirements_md(req))
    for g in req["unsupported_asks"]:
        log(f"   GAP flagged: {g['topic']} -> {g['reason']}")
    req, ck = human_checkpoint(out, req, checkpoint, log)

    # 3. tools + agent generation ------------------------------------------------
    stage("generator")
    attached, rejected = select_tools(req, docs, worker)
    opening = make_opening(req, worker)
    defs = {v: build_definition(req, docs, worker, v, opening, attached) for v in VARIANTS}
    bundle = out / "agent"
    (bundle / "docs").mkdir(parents=True, exist_ok=True)
    for d in docs:
        shutil.copy(d.path, bundle / "docs" / d.name)
    _dump(out / "candidates" / "definitions.json", defs)
    log(f"   tools attached: {[t['name'] for t in attached]}  rejected: {[t['name'] for t in rejected]}")

    # 4. eval generation + judge calibration ----------------------------------------
    stage("evalgen")
    es = generate_evalset(docs, req, worker, attached, verifier=judge)
    cases = es["cases"]
    _dump(out / "eval_set.json", es)
    log(f"   eval set: {es['stats']}")
    stage("judge_calibration")
    jc = selftest(cases, {d.name: d.text for d in docs}, judge)
    _dump(out / "judge_calibration.json", jc)

    run: dict = {"requirements": req, "models": {"worker": worker.model_name, "judge": judge.model_name},
                 "tools_attached": attached, "tools_rejected": rejected, "eval_stats": es["stats"],
                 "n_rejected_generations": len(es["rejected_generations"]), "judge_calibration": jc,
                 "checkpoint": ck, "tournament": None, "unfixed_reason": {}}

    chosen = defs["rules"]
    try:
        # 5. prompt tournament --------------------------------------------------
        if tournament:
            stage("tournament")
            rows = []
            for v in VARIANTS:
                recs = evaluate(defs[v], bundle, cases, worker, judge, use_llm_judge=False, only_split="dev")
                sc = scorecard(recs)
                rows.append({"variant": v, "dev_pass_rate": sc["pass_rate"], "hallucinations": sc["hallucinations"],
                             "wrong_refusals": sc["wrong_refusals"], "mean_latency_s": sc["mean_latency_s"]})
                log(f"   variant {v}: dev pass {sc['pass_rate']}")
            win = max(rows, key=lambda r: (r["dev_pass_rate"], -r["hallucinations"], -r["wrong_refusals"], -VARIANTS.index(r["variant"])))
            run["tournament"] = {"rows": rows, "winner": win["variant"]}
            chosen = defs[win["variant"]]
            _dump(out / "tournament.json", run["tournament"])

        # 6. critic-optimizer loop ------------------------------------------------
        stage("optimize")

        def on_eval(label, d, recs, sc):
            it = out / "iterations" / f"iter_{label}"
            _dump(it / "definition.json", d)
            _dump(it / "results.json", [_slim(r) for r in recs])
            _dump(it / "scorecard.json", sc)
            log(f"   iteration {label}: overall {sc['pass_rate']} dev {sc['dev_pass_rate']} holdout {sc['holdout_pass_rate']} "
                f"halluc {sc['hallucinations']} wrong-refusals {sc['wrong_refusals']}")

        opt = optimize(chosen, bundle, cases, worker, judge, req, max_iter=max_iter, target=target, on_eval=on_eval)
    except BudgetExceeded as e:
        log(f"BUDGET: {e}")
        opt = {"final_definition": chosen, "history": [], "stopped": str(e),
               "best_recs": [], "best_scorecard": None}

    final_def, hist, recs = opt["final_definition"], opt["history"], opt["best_recs"]
    classify_all(recs)
    _dump(bundle / "definition.json", final_def)
    _dump(out / "iteration_log.json", hist)
    _dump(out / "scorecards.json", [{"iteration": h["iteration"], "kept": h["kept"], **({"scorecard": h["scorecard"]} if h.get("scorecard") else {})} for h in hist])
    _dump(out / "final_results.json", [_slim(r) for r in recs])

    run.update(history=hist, final_scorecard=opt["best_scorecard"], final_definition=final_def, final_recs=recs,
               stopped=opt["stopped"], budget=budget.snapshot())
    for r in recs:
        if not r["verdict"]["passed"]:
            cid = r["case"]["id"]
            tried = [(h["iteration"], c["lever"]) for h in hist for c in h.get("changes", []) if cid in c["addresses"] and h.get("kept")]
            run["unfixed_reason"][cid] = (
                f"a targeted fix was tried (iteration {tried[-1][0]}, `{tried[-1][1]}`) and the case still fails - the small model did not "
                f"follow it; loop then stopped: {opt['stopped']}" if tried else
                f"no fix targeted it before the loop stopped: {opt['stopped']}")
    run["caveats"] = caveats(run)
    if opt["best_scorecard"]:
        (out / "report.md").write_text(render_report(run))
    _dump(out / "run_summary.json", {k: run[k] for k in ("models", "tools_attached", "tools_rejected", "eval_stats", "checkpoint",
                                                         "tournament", "stopped", "budget", "final_scorecard")})
    log(f"done. report: {out / 'report.md'}")
    return run


def caveats(run: dict) -> list[str]:
    c = [
        "The eval set is small (a few dozen cases), so every rate has a wide confidence interval; differences of one or two cases are noise.",
        "The eval questions are written by the same small model family that powers the agent; they skew toward extractive, single-sentence "
        "facts because each key fact must appear verbatim in the source. Hard reasoning questions are under-represented.",
        "The out-of-scope questions are checked against the corpus by lexical coverage, not by a human; a question could be partly answerable.",
        "The coverage gate is calibrated on ~16 dev cases; its threshold may not transfer to real user phrasing. The hold-out split guards against "
        "hiding this but is itself tiny.",
        "Retrieval is BM25 only (no embeddings), so paraphrases with no shared vocabulary can still be missed.",
        "The judge is a 3B model; see the calibration table for its measured error rates. Correctness itself is decided deterministically from key facts.",
    ]
    if run["requirements"].get("interview_mode") == "simulated":
        c.append("The requester's interview answers were produced by a simulated requester answering only from a notes file written by the "
                 "project author - not by a real stakeholder.")
    if run["requirements"].get("interview_mode") == "unattended":
        c.append("No requester was available: every clarifying question went unanswered and the defaults chosen are listed under assumptions.")
    if any(t["name"] == "weather" for t in run["tools_attached"]):
        c.append("The weather tool calls a live public API that is not exercised by the offline eval set.")
    return c


# -------------------------------------------------------------- regression mode
def regress(run_dir: str, new_docs_dir: str, out_dir: Optional[str] = None, log=print) -> dict:
    """Stretch: documents changed -> regenerate the agent, re-run the OLD eval set, report what broke."""
    run_dir_p = Path(run_dir)
    out = Path(out_dir or f"{run_dir}_regression")
    out.mkdir(parents=True, exist_ok=True)
    budget = Budget()
    trace = Trace(out / "llm_calls.jsonl")
    worker, judge = make_llms(budget, trace)
    req = json.loads((run_dir_p / "requirements.json").read_text())
    old_def = json.loads((run_dir_p / "agent" / "definition.json").read_text())
    cases = json.loads((run_dir_p / "eval_set.json").read_text())["cases"]
    old_recs = {r["case"]["id"]: r for r in json.loads((run_dir_p / "final_results.json").read_text())}
    docs = load_folder(new_docs_dir)

    trace.set_stage("regress.regenerate")
    attached, rejected = select_tools(req, docs, worker)
    new_def = build_definition(req, docs, worker, old_def["prompt_variant"], old_def["opening"], attached)
    new_def["learned_rules"] = old_def["learned_rules"]
    from .generator import render_prompt
    new_def["system_prompt"] = render_prompt(new_def["opening"], req, new_def["prompt_variant"], new_def["learned_rules"])
    new_def["retrieval"] = {**new_def["retrieval"], **{k: old_def["retrieval"][k] for k in ("top_k", "min_coverage", "query_rewrite")}}
    bundle = out / "agent"
    (bundle / "docs").mkdir(parents=True, exist_ok=True)
    for d in docs:
        shutil.copy(d.path, bundle / "docs" / d.name)
    _dump(bundle / "definition.json", new_def)

    trace.set_stage("regress.evaluate")
    recs = evaluate(new_def, bundle, cases, worker, judge)
    classify_all(recs)
    all_text = " ".join(d.text for d in docs)
    broke, fixed, stale = [], [], []
    for r in recs:
        cid = r["case"]["id"]
        before = old_recs.get(cid, {}).get("verdict", {}).get("passed")
        after = r["verdict"]["passed"]
        facts_gone = r["case"]["expected_behavior"] == "answer" and not any(fact_present(all_text, f) for f in r["case"]["key_facts"] + r["case"].get("alt_facts", []))
        row = {"id": cid, "question": r["case"]["question"], "category": r["case"]["category"],
               "failure_category": r["verdict"].get("failure_category"), "reason": r["verdict"]["failure_reason"],
               "answer": r["result"]["answer"][:240]}
        if before and not after:
            (stale if facts_gone else broke).append({**row, "diagnosis": ("expected fact no longer exists in the new documents - the eval expectation is stale, "
                                                                        "not necessarily a bug") if facts_gone else "REGRESSION: fact still in documents but the agent now fails"})
        elif after and before is False:
            fixed.append(row)
    summary = {"old_pass_rate": sum(1 for r in old_recs.values() if r["verdict"]["passed"]) / max(1, len(old_recs)),
               "new_pass_rate": scorecard(recs)["pass_rate"], "regressions": broke, "stale_expectations": stale, "newly_passing": fixed}
    _dump(out / "regression_report.json", summary)
    md = [f"# Regression report\n", f"Old eval set ({len(cases)} cases) re-run against the agent regenerated from changed documents.\n",
          f"- Pass rate before: **{summary['old_pass_rate']:.0%}** -> after: **{summary['new_pass_rate']:.0%}**\n",
          f"## Regressions ({len(broke)})"]
    md += [f"- **{b['id']}** {b['question']}  \n  {b['diagnosis']} ({b['failure_category']}: {b['reason']}) - agent said: {b['answer']!r}" for b in broke] or ["- none"]
    md += [f"\n## Stale expectations ({len(stale)})"] + [f"- **{b['id']}** {b['question']}  \n  {b['diagnosis']}" for b in stale] or ["- none"]
    md += [f"\n## Newly passing ({len(fixed)})"] + [f"- **{b['id']}** {b['question']}" for b in fixed] or ["- none"]
    (out / "regression_report.md").write_text("\n".join(md) + "\n")
    log(f"regression report: {out / 'regression_report.md'}")
    return summary
