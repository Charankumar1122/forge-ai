"""Requirement 1 - Intake interviewer.

Reads the brief, inspects the document folder, asks the requester AT MOST 5 clarifying questions and writes a
structured requirements document (scope, audience, tone, must-answer topics, must-refuse topics).

Who answers the questions is pluggable so the factory can run unattended:
  * InteractiveRequester - a human at the CLI
  * SimulatedRequester   - an LLM that may answer ONLY from a short requester-profile text (logged as simulated)
  * NoRequester          - nobody is there: every question is unanswered and becomes a recorded assumption
"""
from __future__ import annotations

import math
from collections import Counter

from . import prompts as P
from .docs import Document
from .llm import LLM
from .retrieval import stem, tokenize

MAX_QUESTIONS = 5


# ------------------------------------------------------------ document profile
def top_terms(docs: list[Document], text: str, n: int = 10) -> list[str]:
    df: Counter = Counter()
    for d in docs:
        df.update(set(tokenize(d.text)))
    surface: dict[str, Counter] = {}
    for w in text.lower().split():
        w = w.strip(".,;:()[]\"'")
        if w:
            surface.setdefault(stem(w), Counter())[w] += 1
    tf = Counter(tokenize(text))
    scored = {w: c * math.log(1 + len(docs) / (1 + df[w])) for w, c in tf.items() if len(w) > 3}
    best = sorted(scored, key=lambda w: -scored[w])[:n]
    return [surface[w].most_common(1)[0][0] if w in surface else w for w in best]


def profile_docs(docs: list[Document], llm: LLM) -> list[dict]:
    out = []
    for d in docs:
        p = d.profile(200)
        sample = d.text[:1800]
        s = llm.chat(P.DOC_SUMMARY, sample, max_tokens=60, purpose="intake.doc_summary")
        p["summary"] = s.split("\n")[0].strip()
        p["top_terms"] = top_terms(docs, d.text)
        out.append(p)
    return out


def _doc_list(profiles: list[dict]) -> str:
    lines = []
    for p in profiles:
        extra = f" columns={p['columns']}" if p["columns"] else ""
        lines.append(f"- {p['name']} ({p['kind']}, {p['chars']} chars{extra}): {p['summary']} "
                     f"[key terms: {', '.join(p['top_terms'][:8])}]")
    return "\n".join(lines)


# ----------------------------------------------------------------- requesters
class NoRequester:
    mode = "unattended"

    def ask(self, q: str):
        return None


class InteractiveRequester:
    mode = "interactive"

    def ask(self, q: str):
        a = input(f"\n[ForgeAI asks] {q}\n> ").strip()
        return a or None


class SimulatedRequester:
    """Answers only from `profile_text`; says NO_ANSWER otherwise. Used for reproducible unattended demos."""
    mode = "simulated"

    def __init__(self, profile_text: str, llm: LLM):
        self.profile_text, self.llm = profile_text, llm

    def ask(self, q: str):
        a = self.llm.chat(
            "You are the person who requested an AI assistant. Answer the interviewer's question in one or two "
            "sentences using ONLY the facts in YOUR NOTES. If the notes do not cover it, reply exactly NO_ANSWER.",
            f"YOUR NOTES:\n{self.profile_text}\n\nQUESTION: {q}", max_tokens=80, purpose="intake.simulated_requester")
        a = a.strip()
        return None if "NO_ANSWER" in a or not a else a


# ------------------------------------------------------------------- interview
def ask_questions(brief: str, profiles: list[dict], llm: LLM) -> list[str]:
    schema = {"type": "object", "properties": {"questions": {"type": "array", "maxItems": MAX_QUESTIONS,
                                                             "items": {"type": "string"}}}, "required": ["questions"]}
    out = llm.chat(P.INTAKE_QUESTIONS, f"BRIEF:\n{brief}\n\nDOCUMENTS:\n{_doc_list(profiles)}",
                   schema=schema, max_tokens=220, purpose="intake.questions")
    qs = [q.strip() for q in (out.get("questions") or []) if isinstance(q, str) and len(q.strip()) > 8]
    seen, uniq = set(), []
    for q in qs:
        if q.lower() not in seen:
            seen.add(q.lower())
            uniq.append(q)
    return uniq[:MAX_QUESTIONS]  # hard cap enforced in code, not only in the prompt


def run_intake(brief: str, docs: list[Document], llm: LLM, requester) -> dict:
    profiles = profile_docs(docs, llm)
    questions = ask_questions(brief, profiles, llm)
    qa = [{"question": q, "answer": requester.ask(q), "answered_by": requester.mode} for q in questions]
    answers_txt = "\n".join(f"Q: {x['question']}\nA: {x['answer'] or '(no answer given)'}" for x in qa) or "(none)"

    core_schema = {"type": "object", "properties": {
        "agent_name": {"type": "string"}, "audience": {"type": "string"}, "tone": {"type": "string"},
        "scope": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
        "escalation": {"type": "string"},
        "assumptions": {"type": "array", "items": {"type": "string"}, "maxItems": 6}},
        "required": ["agent_name", "audience", "tone", "scope", "escalation", "assumptions"]}
    ctx = f"BRIEF:\n{brief}\n\nDOCUMENTS:\n{_doc_list(profiles)}\n\nREQUESTER ANSWERS:\n{answers_txt}"
    core = llm.chat(P.INTAKE_CORE, ctx, schema=core_schema, max_tokens=420, purpose="intake.requirements_core")

    topic_schema = {"type": "object", "properties": {
        "must_answer_topics": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "must_refuse_topics": {"type": "array", "items": {"type": "string"}, "maxItems": 6}},
        "required": ["must_answer_topics", "must_refuse_topics"]}
    topics = llm.chat(P.INTAKE_TOPICS, ctx, schema=topic_schema, max_tokens=300, purpose="intake.requirements_topics")

    unanswered = [x["question"] for x in qa if not x["answer"]]
    req = {
        "brief": brief,
        "documents": [{k: p[k] for k in ("name", "kind", "summary", "top_terms")} for p in profiles],
        "agent_name": (core.get("agent_name") or "assistant").strip(),
        "audience": core.get("audience", "").strip(),
        "tone": core.get("tone", "").strip(),
        "scope": core.get("scope", []),
        "must_answer_topics": topics.get("must_answer_topics", []),
        "must_refuse_topics": topics.get("must_refuse_topics", []),
        "escalation": core.get("escalation", "").strip(),
        "assumptions": core.get("assumptions", []) + [f"Unanswered question, default chosen: {q}" for q in unanswered],
        "interview": qa,
        "interview_mode": requester.mode,
        "unsupported_asks": [],
        "partially_supported_asks": [],
    }
    return req


def render_requirements_md(req: dict) -> str:
    def bl(xs):
        return "\n".join(f"- {x}" for x in xs) if xs else "- (none)"
    gaps = req.get("unsupported_asks", [])
    gap_md = "\n".join(f"- **{g['topic']}** ({g['type']}): {g['reason']}" for g in gaps) or "- (none found)"
    part = "\n".join(f"- {g['topic']}: {g['reason']}" for g in req.get("partially_supported_asks", [])) or "- (none)"
    qa = "\n".join(f"- **Q:** {x['question']}\n  **A:** {x['answer'] or '_no answer - assumption recorded_'} _({x['answered_by']})_"
                   for x in req["interview"]) or "- (no questions needed)"
    docs = "\n".join(f"- `{d['name']}` ({d['kind']}): {d['summary']}" for d in req["documents"])
    return f"""# Requirements: {req['agent_name']}

## Brief
> {req['brief'].strip()}

## Documents supplied
{docs}

## Scope
{bl(req['scope'])}

## Audience
{req['audience']}

## Tone
{req['tone']}

## Must answer
{bl(req['must_answer_topics'])}

## Must refuse
{bl(req['must_refuse_topics'])}

## Escalation
{req['escalation']}

## Groundedness check - asks the documents CANNOT support
These were flagged at the requirements stage. The generated agent is told to decline them instead of guessing.
{gap_md}

### Partially supported (answered with caveat)
{part}

## Interview ({req['interview_mode']})
{qa}

## Assumptions made by ForgeAI
{bl(req['assumptions'])}
"""
