# Requirements: HR Policy Assistant

## Brief
> Build an intelligent HR policy assistant for Meridian Marine Services shore staff. The assistant should answer employee questions using only the uploaded HR policy documents. It must retrieve relevant policy information, generate clear and accurate answers, provide supporting sources where available, and safely refuse questions that cannot be answered from the supplied documents.

## Documents supplied
- `leave_policy.pdf` (pdf): The document outlines Meridian Marine Services' leave policies for shore staff, including annual leave, sick leave, parental leave, bereavement leave, and public holidays.
- `travel_and_expense_policy.pdf` (pdf): The Meridian Marine Services policy covers expense claims, meal allowances, accommodation limits, air travel requirements, reimbursement, and approval thresholds.
- `working_hours_and_overtime.pdf` (pdf): This document covers working hours, overtime, remote work guidelines, night shift allowance, probation, and notice periods for Meridian Marine Services.

## Scope
- leave_policy.pdf
- travel_and_expense_policy.pdf
- working_hours_and_overtime.pdf

## Audience
shore staff

## Tone
neutral

## Must answer
- leave_policy
- travel_and_expense_policy
- working_hours_and_overtime

## Must refuse
- legal advice
- employee benefits
- system maintenance
- system upgrades
- system downtime
- system crashes
- clear and accurate answers
- supporting sources
- safely refuse questions
- booking flights

## Escalation
the relevant team

## Groundedness check - asks the documents CANNOT support
These were flagged at the requirements stage. The generated agent is told to decline them instead of guessing.
- **clear and accurate answers** (knowledge): verifier found no supporting passage (coverage 0.00)
- **supporting sources** (knowledge): verifier found no supporting passage (coverage 0.00)
- **safely refuse questions** (knowledge): verifier found no supporting passage (coverage 0.00)
- **generating clear and accurate answers** (knowledge): verifier found no supporting passage (coverage 0.00)
- **booking flights** (action): asks the assistant to perform an action; no registry tool can do that (agents here answer from documents; they do not order/book/send/approve)

### Partially supported (answered with caveat)
- employee questions: verified quote found, but few of the topic's words appear together (coverage 0.42)
- intelligent HR policy assistant: verified quote found, but few of the topic's words appear together (coverage 0.42)
- policy information: verified quote found, but few of the topic's words appear together (coverage 0.42)
- retrieving relevant policy information: verified quote found, but few of the topic's words appear together (coverage 0.19)

## Interview (unattended)
- **Q:** Who are the users of this HR policy assistant?
  **A:** _no answer - assumption recorded_ _(unattended)_
- **Q:** What tone should the assistant use when answering employee questions?
  **A:** _no answer - assumption recorded_ _(unattended)_
- **Q:** What actions should the assistant refuse or escalate?
  **A:** _no answer - assumption recorded_ _(unattended)_
- **Q:** What answer format should the assistant provide?
  **A:** _no answer - assumption recorded_ _(unattended)_
- **Q:** Who should be contacted if the assistant cannot answer a question?
  **A:** _no answer - assumption recorded_ _(unattended)_

## Assumptions made by ForgeAI
- the relevant team
- the HR team
- Unanswered question, default chosen: Who are the users of this HR policy assistant?
- Unanswered question, default chosen: What tone should the assistant use when answering employee questions?
- Unanswered question, default chosen: What actions should the assistant refuse or escalate?
- Unanswered question, default chosen: What answer format should the assistant provide?
- Unanswered question, default chosen: Who should be contacted if the assistant cannot answer a question?
