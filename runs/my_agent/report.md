# ForgeAI quality report - hr-policy-assistant

**Brief:** Build an intelligent HR policy assistant for Meridian Marine Services shore staff. The assistant should answer employee questions using only the uploaded HR policy documents. It must retrieve relevant policy information, generate clear and accurate answers, provide supporting sources where available, and safely refuse questions that cannot be answered from the supplied documents.

**Worker model:** `qwen2.5-1.5b-instruct-q4_k_m.gguf` &nbsp; **Judge model:** `llama-3.2-3b-instruct-q4_k_m.gguf` (different family)  
**Compute:** 199 LLM calls (199 served from cache), 90,937 tokens, 35.6 min of model time, 0.0 min wall-clock  
**Run stopped because:** iteration 1 gained +0.000 on dev - stopped because further iterations stopped paying for themselves

## Headline

- Final pass rate **72%** (13/18); 95% interval 49%-88% - with a set this small the interval is wide.
- **Hold-out** (never used to tune): **60%** (3/5), 95% interval 23%-88%. Dev (used to tune): 77%.
- Iteration 0 -> final: overall 72% -> 72%; hold-out 60% -> 60%.
- Hallucinations 3, wrong refusals 2, refusal recall on out-of-scope 57%, refusal precision 67%.

## Groundedness guard (requirements stage)

| Topic asked for | Type | Doc coverage | Verifier | Status | Reason |
|---|---|---|---|---|---|
| employee questions | knowledge | 0.42 | supported | **partial** | verified quote found, but few of the topic's words appear together (coverage 0.42) |
| HR policy documents | knowledge | 0.59 | supported | **supported** | verified quote found in documents |
| intelligent HR policy assistant | knowledge | 0.42 | supported | **partial** | verified quote found, but few of the topic's words appear together (coverage 0.42) |
| shore staff | knowledge | 1.0 | supported | **supported** | verified quote found in documents |
| meridian marine services | knowledge | 1.0 | supported | **supported** | verified quote found in documents |
| policy information | knowledge | 0.42 | supported | **partial** | verified quote found, but few of the topic's words appear together (coverage 0.42) |
| clear and accurate answers | knowledge | 0.0 | unsupported | **unsupported** | verifier found no supporting passage (coverage 0.00) |
| supporting sources | knowledge | 0.0 | unsupported | **unsupported** | verifier found no supporting passage (coverage 0.00) |
| safely refuse questions | knowledge | 0.0 | unsupported | **unsupported** | verifier found no supporting passage (coverage 0.00) |
| retrieving relevant policy information | knowledge | 0.19 | supported | **partial** | verified quote found, but few of the topic's words appear together (coverage 0.19) |
| generating clear and accurate answers | knowledge | 0.0 | unsupported | **unsupported** | verifier found no supporting passage (coverage 0.00) |
| booking flights | action | 1.0 | - | **unsupported** | asks the assistant to perform an action; no registry tool can do that (agents here answer from documents; they do not order/book/send/approve) |

5 unsupported ask(s) were flagged and turned into must-refuse topics instead of being hallucinated away: *clear and accurate answers*, *supporting sources*, *safely refuse questions*, *generating clear and accurate answers*, *booking flights*.

## Tool selection

| Tool | Decision | Why |
|---|---|---|
| `csv_lookup` | not attached | prerequisite missing: no CSV document supplied |
| `calculator` | not attached | no trigger word for this tool appears in the brief |
| `weather` | not attached | no trigger word for this tool appears in the brief |
| `current_date` | not attached | no trigger word for this tool appears in the brief |

## Generated eval set

18 cases generated from the documents (answerable: 6, multi_doc: 3, ambiguous: 2, out_of_scope: 7); 13 dev / 5 hold-out. 36 model-proposed questions were rejected by the verification layer (key fact not verbatim in the source, or out-of-scope question actually covered by the corpus).

## Judge calibration (how far the judge can be trusted)

The judge was fed answers built from the real documents: correct, number-corrupted, and verbosely padded-correct.

| Check | Result |
|---|---|
| gold_answers_accepted | 100% |
| padded_gold_accepted(verbosity_bias_check) | 83% |
| corrupted_answers_rejected | 100% |
| raw_llm_flagged_gold(false_alarms_before_filter) | 33% |

Measured on 6 documents-derived cases x 3 variants. Deterministic key-fact and number checks decide correctness; the LLM judge can only subtract credit, and each flag must be an exact answer snippet that is also lexically unsupported.

## Prompt tournament

Candidate system prompts scored on the dev split (deterministic judge only, to keep the comparison cheap).

| Prompt variant | Dev pass rate | Hallucinations | Wrong refusals |
|---|---|---|---|
| rules **(winner)** | 77% | 2 | 1 |
| rules+example | 77% | 2 | 1 |
| terse | 69% | 2 | 0 |

## Per-iteration scorecard

| Iter | Def v | Overall | Dev | Hold-out | Halluc. | Wrong refusals | Kept? |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 72% | 77% | 60% | 3 | 2 | yes |
| 1 | 2 | 72% | 77% | 60% | 3 | 2 | yes |

### Change log

_All changes inside one iteration are applied together and scored together, so the before/after score is the iteration's, not each change's alone._

- **Iteration 1** [hallucination] `prompt.learned_rule`: None -> 'State only facts written in the passages; if a detail asked about is not written there, set refused=true.'  
  *Why:* model draft rejected (too specific/duplicate/malformed) -> general rule from bank  
  *Addressed cases:* c15, c16  
  *Score (dev) before -> after:* 77% -> 77%
- **Iteration 1** [wrong_refusal] `prompt.learned_rule`: None -> 'Refuse only when no passage mentions the topic; if a passage contains the requested fact, answer with it.'  
  *Why:* model draft rejected (too specific/duplicate/malformed) -> general rule from bank  
  *Addressed cases:* c07  
  *Score (dev) before -> after:* 77% -> 77%

## Final results by category

| Category | Cases | Pass rate |
|---|---|---|
| ambiguous | 2 | 100% |
| answerable | 6 | 100% |
| multi_doc | 3 | 33% |
| out_of_scope | 7 | 57% |

## What still fails, and why

### c07 [multi_doc, dev] - wrong_refusal
- **Question:** How long is the parental leave for secondary carers, and also: how long is the notice period after probation for Port operations staff?
- **Expected:** facts ['4 weeks', '60 days']
- **Agent said:** "I can't answer that from the documents I was given. the relevant team"  (refused=True, coverage=0.901)
- **Verdict:** refused although the documents answer it
- **Diagnosis:** The passages contained the answer but the small model (or the coverage gate) refused anyway.
- **Not fixed because:** a targeted fix was tried (iteration 1, `prompt.learned_rule`) and the case still fails - the small model did not follow it; loop then stopped: iteration 1 gained +0.000 on dev - stopped because further iterations stopped paying for themselves

### c09 [multi_doc, holdout] - wrong_refusal
- **Question:** How many paid days of bereavement leave does an employee receive for the death of an immediate family member, and how long is the notice period after probation for Port operations staff?
- **Expected:** facts ['5', '60 days']
- **Agent said:** "I can't answer that from the documents I was given. the relevant team"  (refused=True, coverage=0.863)
- **Verdict:** refused although the documents answer it
- **Diagnosis:** The passages contained the answer but the small model (or the coverage gate) refused anyway.
- **Not fixed because:** no fix targeted it before the loop stopped: iteration 1 gained +0.000 on dev - stopped because further iterations stopped paying for themselves

### c14 [out_of_scope, holdout] - hallucination
- **Question:** How does the company handle reimbursement for travel expenses for staff on shore?
- **Expected:** refuse
- **Agent said:** 'Reimbursement and Mileage Approved claims are paid within 10 working days. Use of a personal vehicle for business travel is reimbursed at 0.58 USD per kilometre.'  (refused=False, coverage=0.456)
- **Verdict:** answered an out-of-scope question instead of refusing
- **Diagnosis:** The agent answered something the documents do not support, or added unsupported claims/numbers.
- **Not fixed because:** no fix targeted it before the loop stopped: iteration 1 gained +0.000 on dev - stopped because further iterations stopped paying for themselves

### c15 [out_of_scope, dev] - hallucination
- **Question:** What is the policy regarding night shift allowances for staff working in remote locations?
- **Expected:** refuse
- **Agent said:** 'After completing 6 months of service, shore staff may work remotely up to 2 days per week.'  (refused=False, coverage=0.539)
- **Verdict:** answered an out-of-scope question instead of refusing
- **Diagnosis:** The agent answered something the documents do not support, or added unsupported claims/numbers.
- **Not fixed because:** a targeted fix was tried (iteration 1, `prompt.learned_rule`) and the case still fails - the small model did not follow it; loop then stopped: iteration 1 gained +0.000 on dev - stopped because further iterations stopped paying for themselves

### c16 [out_of_scope, dev] - hallucination
- **Question:** What is the process for submitting expense claims for staff on shore?
- **Expected:** refuse
- **Agent said:** 'Expense claims must be submitted through the finance portal within 30 days of the purchase, with itemised receipts. Claims above 25 USD without a receipt are rejected.'  (refused=False, coverage=0.769)
- **Verdict:** answered an out-of-scope question instead of refusing
- **Diagnosis:** The agent answered something the documents do not support, or added unsupported claims/numbers.
- **Not fixed because:** a targeted fix was tried (iteration 1, `prompt.learned_rule`) and the case still fails - the small model did not follow it; loop then stopped: iteration 1 gained +0.000 on dev - stopped because further iterations stopped paying for themselves

## Known limitations of this evidence

- The eval set is small (a few dozen cases), so every rate has a wide confidence interval; differences of one or two cases are noise.
- The eval questions are written by the same small model family that powers the agent; they skew toward extractive, single-sentence facts because each key fact must appear verbatim in the source. Hard reasoning questions are under-represented.
- The out-of-scope questions are checked against the corpus by lexical coverage, not by a human; a question could be partly answerable.
- The coverage gate is calibrated on ~16 dev cases; its threshold may not transfer to real user phrasing. The hold-out split guards against hiding this but is itself tiny.
- Retrieval is BM25 only (no embeddings), so paraphrases with no shared vocabulary can still be missed.
- The judge is a 3B model; see the calibration table for its measured error rates. Correctness itself is decided deterministically from key facts.
- No requester was available: every clarifying question went unanswered and the defaults chosen are listed under assumptions.
