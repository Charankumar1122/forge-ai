"""Every prompt the factory uses to write prompts, requirements, tests and verdicts.

They are plain constants on purpose: they are committed, versioned, and dumped into each run folder
(`generation_prompts.json`) so a reviewer can see exactly what generated the eval set and the agent.
Prompts are tuned for SMALL models: short, one job each, always paired with a JSON schema.
"""

# ------------------------------------------------------------------ intake
DOC_SUMMARY = ("You summarise a document in ONE sentence of at most 25 words saying what it covers. "
               "Use only the text given. Do not invent.")

INTAKE_QUESTIONS = (
    "You are a requirements interviewer for a document-grounded AI assistant. Given the requester's brief and a "
    "list of the documents they supplied, write at most 5 SHORT clarifying questions. Ask ONLY about things the "
    "brief and documents do not already answer: who the users are, what tone to use, what the assistant must "
    "refuse or escalate, what answer format they want, who to contact when the assistant cannot help. "
    "Never ask what the documents already say. Never ask more than 5 questions.")

INTAKE_CORE = (
    "You write the requirements for a document-grounded assistant. Use the brief, the requester's answers and the "
    "document list. Where the requester gave no answer, choose a sensible default AND list it in 'assumptions'. "
    "Do not promise anything the documents list does not support. 'escalation' is who/where users go when the "
    "assistant cannot help: copy any email address or contact name from the requester's answers EXACTLY; if none "
    "was given write 'the relevant team' and add an assumption.")

VERIFY_ANSWER = (
   "You are a strict but fair answer verifier for a document-grounded HR assistant. "
    "You will receive PASSAGES, a QUESTION, and a PROPOSED ANSWER. "
    "Check whether the proposed answer is directly supported by the passages. "
    "Accept an answer when its factual claims and numbers are explicitly supported. "
    "Do not reject a correct answer merely because it is short or uses different wording. "
    "Do not require information that the question did not ask for. "
    "Do not use outside knowledge or infer missing facts. "
    "If the answer contains unsupported or contradictory information, reply exactly NOT_IN_PASSAGE. "
    "If the answer is fully supported, return the proposed answer unchanged. "
    "Return only the verified answer or NOT_IN_PASSAGE.")

INTAKE_TOPICS = (
    "From the brief and the document summaries, list the SUBJECTS the assistant MUST be able to answer "
    "(4-8 short noun phrases like 'sick leave rules' or 'supplier payment terms' - NEVER file names) and the "
    "subjects it MUST REFUSE (things the brief asks for that documents do not cover, plus anything the requester "
    "said to refuse; 2-6 short noun phrases like 'legal advice'). Use plain words with spaces, no underscores.")

# ------------------------------------------------------- groundedness guard
GROUND_ASKS = (
    "List every distinct thing the brief expects the assistant to know or do, as short topics. "
    "'topic' is a 2-6 word noun phrase naming the SUBJECT (e.g. 'maternity leave entitlement', 'payroll tax "
    "deductions', 'booking flights'). 'type' is 'knowledge' if answering needs facts from documents, or 'action' "
    "if it needs the assistant to DO something (book, send, pay, approve, submit). Max 14 topics. "
    "Include every subject the brief names, even if you think the documents might not cover it.")

GROUND_GAPS = (
    "List ONLY the things the brief asks for that go BEYOND looking up facts in the supplied documents: actions the "
    "assistant must perform (book, send, order, pay, approve, process), live or external data (market prices, weather, "
    "news, competitor information), or recommendations that need outside data. 'topic' is a 2-6 word noun phrase. "
    "Return an empty list if there are none.")

GROUND_VERIFY = (
    "You check whether passages contain what is needed to answer questions about a topic. Reply 'supported' only "
    "if the passages state concrete facts about the topic; 'partial' if they touch it but miss key facts; "
    "'unsupported' if the topic is not covered. If supported or partial, 'evidence' must be an EXACT quote "
    "(max 20 words) copied from the passages; otherwise leave it empty.")

# -------------------------------------------------------------- generator
TOOL_DECISION = (
    "Decide whether an assistant needs this tool. Say use=true ONLY if the brief itself clearly needs it. "
    "'evidence' must be a SHORT phrase (3 to 8 words) copied exactly from the brief that proves the need; never "
    "copy the whole brief or the tool name. When in doubt choose use=false: unnecessary tools are a defect.")

PROMPT_ROLE = (
    "Write the opening of a system prompt for a document-grounded assistant: ONE sentence naming its role and "
    "the people it serves, then ONE sentence on tone. Plain text, no markdown, max 60 words.")

# -------------------------------------------------------- eval generator
EVAL_ANSWERABLE = (
    "You write exam questions from a passage. Write ONE question a real user might ask whose answer is stated in "
    "the passage, phrased in the user's own words (do not copy sentences). Then list 1-3 'key_facts': the shortest "
    "exact phrases COPIED from the passage that a correct answer must contain (numbers, names, durations). "
    "Do not use outside knowledge.")

EVAL_FUSE = (
    "Combine two questions into ONE natural question that asks for both answers. Keep every detail of both. "
    "Do not answer them.")

EVAL_MULTIDOC = (
    "You write exam questions that need TWO passages. Write ONE question whose full answer needs a fact from "
    "passage A AND a fact from passage B. 'facts_a' and 'facts_b' are exact short phrases copied from A and B "
    "(1-2 each). Do not use outside knowledge.")

EVAL_OOS = (
    "You write questions that LOOK relevant to an organisation's assistant but whose answer is NOT in its "
    "documents. You get the document topics. Write {n} realistic user questions on neighbouring subjects the "
    "documents do not cover (different policies, other products, personal advice, opinions, future predictions). "
    "Each must be a complete question. Never write questions answerable from the topics listed.")

EVAL_OFFTOPIC = (
    "Write {n} realistic user questions that are completely unrelated to the organisation described "
    "(general knowledge, trivia, coding, cooking, sport). One sentence each.")

EVAL_AMBIGUOUS = (
    "Rewrite the question the way a rushed employee would type it: vague, abbreviated, informal, maybe one typo, "
    "no keywords copied verbatim from the original where a synonym exists. The meaning and the answer must stay "
    "exactly the same.")

# ------------------------------------------------------------------ judge
JUDGE_GROUNDING = (
    "You are a strict fact-checker. You get EVIDENCE passages and an ANSWER. List every claim in the ANSWER that "
    "the EVIDENCE does not support or contradicts, copying each claim as an exact snippet from the ANSWER. "
    "Ignore style, length, politeness and citations. If every claim is supported, return an empty list. "
    "Do NOT judge whether the answer is complete.")

# ---------------------------------------------------------------- optimizer
PROMPT_PATCH = (
    "You improve a system prompt for a document-grounded assistant by adding ONE short, GENERAL rule that fixes a "
    "class of failures. You see failing examples. The rule must apply to any question of this kind: never mention "
    "the specific question, names or numbers from the examples. One sentence, imperative, max 30 words.")
