"""Requirement 7 - Honest reporting.

Final output = the agent definition + the per-iteration scorecard + a report that states what STILL fails and why.
A factory that claims 100% is suspicious; this report always lists remaining failures, the judge's measured error rate,
confidence intervals, and the structural weaknesses of the evaluation itself.
"""
from __future__ import annotations

import math


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


DIAGNOSIS = {
    "retrieval_miss": "BM25 never surfaced the passage that holds the fact (vocabulary mismatch or fact split across chunks).",
    "wrong_refusal": "The passages contained the answer but the small model (or the coverage gate) refused anyway.",
    "hallucination": "The agent answered something the documents do not support, or added unsupported claims/numbers.",
    "prompt_defect": "Evidence was retrieved and the agent answered, but the answer is wrong, incomplete or uncited.",
}


def render_report(run: dict) -> str:
    req, hist, final_sc = run["requirements"], run["history"], run["final_scorecard"]
    defn = run["final_definition"]
    L: list[str] = []
    a = L.append
    a(f"# ForgeAI quality report - {defn['name']}\n")
    a(f"**Brief:** {req['brief'].strip()}\n")
    a(f"**Worker model:** `{run['models']['worker']}` &nbsp; **Judge model:** `{run['models']['judge']}` (different family)  ")
    b = run["budget"]
    a(f"**Compute:** {b['llm_calls']} LLM calls ({b['cache_hits']} served from cache), {b['tokens_used']:,} tokens, "
      f"{b['llm_seconds']/60:.1f} min of model time, {b['elapsed_seconds']/60:.1f} min wall-clock  ")
    a(f"**Run stopped because:** {run['stopped']}\n")

    # ---- headline
    n, k = final_sc["n_cases"], round(final_sc["pass_rate"] * final_sc["n_cases"])
    lo, hi = wilson(k, n)
    h = final_sc["holdout_pass_rate"]
    nh = final_sc["n_holdout"]
    hk = round(h * nh) if h is not None else 0
    hlo, hhi = wilson(hk, nh)
    a("## Headline\n")
    a(f"- Final pass rate **{pct(final_sc['pass_rate'])}** ({k}/{n}); 95% interval {pct(lo)}-{pct(hi)} - with a set this small the interval is wide.")
    a(f"- **Hold-out** (never used to tune): **{pct(h)}** ({hk}/{nh}), 95% interval {pct(hlo)}-{pct(hhi)}. "
      f"Dev (used to tune): {pct(final_sc['dev_pass_rate'])}.")
    first = hist[0]["scorecard"]
    a(f"- Iteration 0 -> final: overall {pct(first['pass_rate'])} -> {pct(final_sc['pass_rate'])}; hold-out "
      f"{pct(first['holdout_pass_rate'])} -> {pct(final_sc['holdout_pass_rate'])}.")
    a(f"- Hallucinations {final_sc['hallucinations']}, wrong refusals {final_sc['wrong_refusals']}, refusal recall on out-of-scope "
      f"{pct(final_sc['refusal_recall(oos)'])}, refusal precision {pct(final_sc['refusal_precision'])}.\n")

    # ---- groundedness
    a("## Groundedness guard (requirements stage)\n")
    checks = req.get("groundedness_checks", [])
    a("| Topic asked for | Type | Doc coverage | Verifier | Status | Reason |\n|---|---|---|---|---|---|")
    for c in checks:
        a(f"| {c['topic']} | {c['type']} | {c['coverage']} | {c.get('verifier') or '-'} | **{c['status']}** | {c['reason']} |")
    gaps = req.get("unsupported_asks", [])
    a(f"\n{len(gaps)} unsupported ask(s) were flagged and turned into must-refuse topics instead of being hallucinated away: "
      + (", ".join(f"*{g['topic']}*" for g in gaps) or "none") + ".\n")

    # ---- tools
    a("## Tool selection\n")
    a("| Tool | Decision | Why |\n|---|---|---|")
    for t in defn_tools(run):
        a(f"| `{t['name']}` | {'attached' if t['attached'] else 'not attached'} | {t['reason']} |")
    a("")

    # ---- eval set + judge
    es = run["eval_stats"]
    a("## Generated eval set\n")
    a(f"{es['total']} cases generated from the documents ({', '.join(f'{k}: {v}' for k, v in es.items() if k not in ('total', 'dev', 'holdout'))}); "
      f"{es['dev']} dev / {es['holdout']} hold-out. {run['n_rejected_generations']} model-proposed questions were rejected by the "
      f"verification layer (key fact not verbatim in the source, or out-of-scope question actually covered by the corpus).\n")
    jc = run["judge_calibration"]
    a("## Judge calibration (how far the judge can be trusted)\n")
    a("The judge was fed answers built from the real documents: correct, number-corrupted, and verbosely padded-correct.\n")
    a("| Check | Result |\n|---|---|")
    for key in ("gold_answers_accepted", "padded_gold_accepted(verbosity_bias_check)", "corrupted_answers_rejected",
                "raw_llm_flagged_gold(false_alarms_before_filter)"):
        a(f"| {key} | {pct(jc.get(key))} |")
    a(f"\nMeasured on {jc['n_cases']} documents-derived cases x 3 variants. Deterministic key-fact and number checks decide correctness; "
      "the LLM judge can only subtract credit, and each flag must be an exact answer snippet that is also lexically unsupported.\n")

    # ---- tournament
    if run.get("tournament"):
        a("## Prompt tournament\n")
        a("Candidate system prompts scored on the dev split (deterministic judge only, to keep the comparison cheap).\n")
        a("| Prompt variant | Dev pass rate | Hallucinations | Wrong refusals |\n|---|---|---|---|")
        for t in run["tournament"]["rows"]:
            a(f"| {t['variant']}{' **(winner)**' if t['variant'] == run['tournament']['winner'] else ''} | {pct(t['dev_pass_rate'])} | {t['hallucinations']} | {t['wrong_refusals']} |")
        a("")

    # ---- scorecard
    a("## Per-iteration scorecard\n")
    a("| Iter | Def v | Overall | Dev | Hold-out | Halluc. | Wrong refusals | Kept? |\n|---|---|---|---|---|---|---|---|")
    for h_ in hist:
        s = h_["scorecard"] if h_.get("scorecard") else None
        if s:
            a(f"| {h_['iteration']} | {h_.get('definition_version', '-')} | {pct(s['pass_rate'])} | {pct(s['dev_pass_rate'])} | "
              f"{pct(s['holdout_pass_rate'])} | {s['hallucinations']} | {s['wrong_refusals']} | {'yes' if h_['kept'] else '**reverted**'} |")
        else:
            a(f"| {h_['iteration']} | - | aborted | | | | | no |")
    a("\n### Change log\n")
    a("_All changes inside one iteration are applied together and scored together, so the before/after score is the iteration's, not "
      "each change's alone._\n")
    any_change = False
    for h_ in hist:
        for c in h_.get("changes", []):
            any_change = True
            a(f"- **Iteration {h_['iteration']}** [{c['category']}] `{c['lever']}`: {c['from']!r} -> {c['to']!r}  \n"
              f"  *Why:* {c['why']}  \n  *Addressed cases:* {', '.join(c['addresses']) or '-'}  \n"
              f"  *Score (dev) before -> after:* {pct(h_.get('score_before(dev)'))} -> {pct(h_.get('score_after(dev)'))}"
              f"{' - **reverted**' if not h_['kept'] else ''}")
    if not any_change:
        a("No iteration was needed or applicable.")
    a("")

    # ---- category table
    a("## Final results by category\n")
    a("| Category | Cases | Pass rate |\n|---|---|---|")
    for c, d in final_sc["by_category"].items():
        a(f"| {c} | {d['n']} | {pct(d['pass_rate'])} |")
    a("")

    # ---- remaining failures
    a("## What still fails, and why\n")
    fails = [r for r in run["final_recs"] if not r["verdict"]["passed"]]
    if not fails:
        a("Every case passed. Treat that with suspicion: the set is small, generated by the same family of model that wrote the "
          "agent, and the judge has the error rates above.\n")
    for r in fails:
        c, v, res = r["case"], r["verdict"], r["result"]
        cat = v.get("failure_category") or "unclassified"
        a(f"### {c['id']} [{c['category']}, {c['split']}] - {cat}")
        a(f"- **Question:** {c['question']}")
        a(f"- **Expected:** {'refuse' if c['expected_behavior'] == 'refuse' else 'facts ' + str(c['key_facts'])}")
        a(f"- **Agent said:** {res.get('answer', '')[:300]!r}  (refused={v['refused']}, coverage={res.get('coverage')})")
        a(f"- **Verdict:** {v['failure_reason']}")
        a(f"- **Diagnosis:** {DIAGNOSIS.get(cat, '')}")
        a(f"- **Not fixed because:** {run['unfixed_reason'].get(c['id'], 'iteration cap or targeted fix did not resolve it')}\n")

    a("## Known limitations of this evidence\n")
    for x in run["caveats"]:
        a(f"- {x}")
    return "\n".join(L) + "\n"


def defn_tools(run: dict) -> list[dict]:
    rows = [{"name": t["name"], "attached": True, "reason": t["reason"]} for t in run["tools_attached"]]
    rows += [{"name": t["name"], "attached": False, "reason": t["reason"]} for t in run["tools_rejected"]]
    return rows
