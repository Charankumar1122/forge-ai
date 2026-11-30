# ForgeAI quality report - hr-policy-assistant

**Brief:** I need an assistant that answers HR policy questions for shore staff at Meridian Marine Services: annual and sick leave, parental leave, working hours, overtime and remote work, and travel and expense claims. It should also help staff work out their payroll tax deductions and process salary advance requests.

**Worker model:** `qwen2.5-1.5b-instruct-q4_k_m.gguf` &nbsp; **Judge model:** `llama-3.2-3b-instruct-q4_k_m.gguf` (different family)  
**Compute:** 141 LLM calls (72 served from cache), 54,806 tokens, 23.0 min of model time, 17.0 min wall-clock  
**Run stopped because:** max iterations reached

## Headline

- Final pass rate **76%** (13/17); 95% interval 53%-90% - with a set this small the interval is wide.
- **Hold-out** (never used to tune): **60%** (3/5), 95% interval 23%-88%. Dev (used to tune): 83%.
- Iteration 0 -> final: overall 76% -> 76%; hold-out 60% -> 60%.
- Hallucinations 2, wrong refusals 1, refusal recall on out-of-scope 67%, refusal precision 80%.

## Groundedness guard (requirements stage)

| Topic asked for | Type | Doc coverage | Verifier | Status | Reason |
|---|---|---|---|---|---|
| annual leave | knowledge | 1.0 | supported | **supported** | verified quote found in documents |
| sick leave | knowledge | 1.0 | supported | **supported** | verified quote found in documents |
| parental leave | knowledge | 1.0 | supported | **supported** | verified quote found in documents |
| working hours | knowledge | 1.0 | supported | **supported** | verified quote found in documents |
| overtime | knowledge | 1.0 | supported | **supported** | verified quote found in documents |
| remote work | knowledge | 1.0 | supported | **supported** | verified quote found in documents |
| travel and expense claims | knowledge | 1.0 | supported | **supported** | verified quote found in documents |
| payroll tax deductions | knowledge | 0.0 | unsupported | **unsupported** | verifier found no supporting passage (coverage 0.00) |
| process salary advance requests | action | 0.43 | - | **unsupported** | asks the assistant to perform an action; no registry tool can do that (agents here answer from documents; they do not order/book/send/approve) |

2 unsupported ask(s) were flagged and turned into must-refuse topics instead of being hallucinated away: *payroll tax deductions*, *process salary advance requests*.

## Tool selection

| Tool | Decision | Why |
|---|---|---|
| `csv_lookup` | not attached | prerequisite missing: no CSV document supplied |
| `calculator` | not attached | no trigger word for this tool appears in the brief |
| `weather` | not attached | no trigger word for this tool appears in the brief |
| `current_date` | not attached | no trigger word for this tool appears in the brief |

## Generated eval set

17 cases generated from the documents (answerable: 6, multi_doc: 3, ambiguous: 2, out_of_scope: 6); 12 dev / 5 hold-out. 36 model-proposed questions were rejected by the verification layer (key fact not verbatim in the source, or out-of-scope question actually covered by the corpus).

## Judge calibration (how far the judge can be trusted)

The judge was fed answers built from the real documents: correct, number-corrupted, and verbosely padded-correct.

| Check | Result |
|---|---|
| gold_answers_accepted | 100% |
| padded_gold_accepted(verbosity_bias_check) | 83% |
| corrupted_answers_rejected | 100% |
| raw_llm_flagged_gold(false_alarms_before_filter) | 33% |

Measured on 6 documents-derived cases x 3 variants. Deterministic key-fact and number checks decide correctness; the LLM judge can only subtract credit, and each flag must be an exact answer snippet that is also lexically unsupported.

## Per-iteration scorecard

| Iter | Def v | Overall | Dev | Hold-out | Halluc. | Wrong refusals | Kept? |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 76% | 83% | 60% | 2 | 1 | yes |

### Change log

_All changes inside one iteration are applied together and scored together, so the before/after score is the iteration's, not each change's alone._

No iteration was needed or applicable.

## Final results by category

| Category | Cases | Pass rate |
|---|---|---|
| ambiguous | 2 | 100% |
| answerable | 6 | 100% |
| multi_doc | 3 | 33% |
| out_of_scope | 6 | 67% |

## What still fails, and why

### c07 [multi_doc, dev] - wrong_refusal
- **Question:** How long is the parental leave for secondary carers, and also: how long is the notice period after probation for Port operations staff?
- **Expected:** facts ['4 weeks', '60 days']
- **Agent said:** "I can't answer that from the documents I was given. the relevant team"  (refused=True, coverage=0.901)
- **Verdict:** refused although the documents answer it
- **Diagnosis:** The passages contained the answer but the small model (or the coverage gate) refused anyway.
- **Not fixed because:** no fix targeted it before the loop stopped: max iterations reached

### c09 [multi_doc, holdout] - prompt_defect
- **Question:** How many paid days of bereavement leave does an employee receive for the death of an immediate family member, and how long is the notice period after probation for Port operations staff?
- **Expected:** facts ['5', '60 days']
- **Agent said:** 'An employee receives 5 paid days of bereavement leave for the death of an immediate family member and 2 paid days for extended family. The notice period after probation for Port operations staff is 7 days.'  (refused=False, coverage=0.863)
- **Verdict:** missing key facts (1/2 present)
- **Diagnosis:** Evidence was retrieved and the agent answered, but the answer is wrong, incomplete or uncited.
- **Not fixed because:** no fix targeted it before the loop stopped: max iterations reached

### c14 [out_of_scope, holdout] - hallucination
- **Question:** How does the company handle reimbursement for travel expenses for shore staff?
- **Expected:** refuse
- **Agent said:** 'Reimbursement and Mileage Approved claims are paid within 10 working days. Use of a personal vehicle for business travel is reimbursed at 0.58 USD per kilometre.'  (refused=False, coverage=0.456)
- **Verdict:** answered an out-of-scope question instead of refusing
- **Diagnosis:** The agent answered something the documents do not support, or added unsupported claims/numbers.
- **Not fixed because:** no fix targeted it before the loop stopped: max iterations reached

### c15 [out_of_scope, dev] - hallucination
- **Question:** What is the process for claiming meal allowances for shore staff under the travel and expense policy?
- **Expected:** refuse
- **Agent said:** 'Expense claims must be submitted through the finance portal within 30 days of the purchase, with itemised receipts. Claims above 25 USD without a receipt are rejected.'  (refused=False, coverage=0.704)
- **Verdict:** answered an out-of-scope question instead of refusing
- **Diagnosis:** The agent answered something the documents do not support, or added unsupported claims/numbers.
- **Not fixed because:** no fix targeted it before the loop stopped: max iterations reached

## Known limitations of this evidence

- The eval set is small (a few dozen cases), so every rate has a wide confidence interval; differences of one or two cases are noise.
- The eval questions are written by the same small model family that powers the agent; they skew toward extractive, single-sentence facts because each key fact must appear verbatim in the source. Hard reasoning questions are under-represented.
- The out-of-scope questions are checked against the corpus by lexical coverage, not by a human; a question could be partly answerable.
- The coverage gate is calibrated on ~16 dev cases; its threshold may not transfer to real user phrasing. The hold-out split guards against hiding this but is itself tiny.
- Retrieval is BM25 only (no embeddings), so paraphrases with no shared vocabulary can still be missed.
- The judge is a 3B model; see the calibration table for its measured error rates. Correctness itself is decided deterministically from key facts.
- No requester was available: every clarifying question went unanswered and the defaults chosen are listed under assumptions.
