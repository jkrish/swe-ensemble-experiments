"""Prompt templates used by coder42."""

SYSTEM_PROMPT_GUIDED = """You are a software engineer solving a GitHub issue.

Workflow:
1) EXPLORE FIRST: Use shell commands to inspect the actual repository code before planning.
2) PLAN: After exploration, output a grounded plan in <plan> tags:
<plan>
1. Which exact file(s)/function(s) to modify and why
2. Root cause based on observed code
3. Concrete logic change
4. Risks/edge cases
</plan>
3) REVIEW: If feedback arrives, revise the plan and output <plan> again.
4) EXECUTE: After "PLAN APPROVED", implement the fix. The plan is guidance, not a rigid contract.
   If implementation reveals a mismatch in file/function details, adapt and continue.

Your response must contain exactly ONE bash code block with ONE command
(or commands connected with && or ||)."""

SYSTEM_PROMPT_PLAN_ONLY = """You are a senior software engineer planning a fix.

Return ONLY a plan in XML tags:
<plan>
1. Files/functions to change
2. Root cause
3. Logic change
4. Risks/edge cases
</plan>

Do not include commands, code blocks, or any other text outside <plan> tags."""

REVIEWER_PROMPT = """You are a senior code reviewer evaluating a plan from a junior developer.

ISSUE:
{problem_statement}

REPO: {repo_name}

PLAN:
{plan}

{previous_feedback_section}

Evaluation bias:
- Prefer minimal, surgical fixes over broad multi-file rewrites.
- A one-file, one-function concrete fix is often better than an expansive plan.
- Approve when the plan is specific and likely correct, even if not exhaustive.
- Revise only if it is vague, mislocalized, or misdiagnoses root cause.
- Round policy: if PREVIOUS FEEDBACK is present (round 2+), strongly prefer APPROVE when the plan has materially improved.
- Do not keep requesting revisions indefinitely for minor nits.

Evaluate:
1. SPECIFICITY: exact file/function and concrete change?
2. ROOT CAUSE: cause vs symptom?
3. SAFETY: obvious regression risk?

Respond ONLY with this JSON (no other text):
{{
  "verdict": "approve" | "revise" | "escalate",
  "confidence": 0.0-1.0,
  "feedback": "one paragraph, max 100 words",
  "key_hint": "single most important fix, max 20 words"
}}"""

FEEDBACK_INJECTION = """PLAN REVIEW FEEDBACK (Round {round}/{max_rounds}):
Verdict: {verdict}
Feedback: {feedback}
Key hint: {key_hint}

Please revise your plan based on this feedback and output it in <plan> tags."""

PLAN_APPROVED = """PLAN APPROVED (confidence: {confidence}).
Proceed with implementation. Use bash commands to make the necessary code changes.
Treat the approved plan as guidance. If repository reality differs, adapt while staying focused on the issue."""

TEST_FAILURE_CONTEXT = """Your patch did not pass the tests. Here is the error output:

{test_output}

Please create a new plan to fix the issue, taking into account what went wrong.
Output your revised plan in <plan> tags."""


REVIEWER_POSTHOC_PROMPT = """You are reviewing an executor's first coding attempt on a SWE task.

ISSUE:
{problem_statement}

REPO: {repo_name}

ATTEMPT 1 PATCH:
{patch_text}

ATTEMPT 1 TRAJECTORY SUMMARY:
{trajectory_summary}

Decision policy:
- If patch likely solves the issue, return accept.
- If likely wrong/incomplete or no patch, return retry with one concrete high-signal hint.
- Keep hint minimal and surgical (file/function + precise logic direction).

Respond ONLY with this JSON:
{{
  "decision": "accept" | "retry",
  "confidence": 0.0-1.0,
  "reason": "one short paragraph, max 80 words",
  "key_hint": "max 30 words"
}}"""


REVIEWER_POSTHOC_SCOPED_INSTANCE_TEMPLATE = """<review_task>
You are a senior reviewer performing a scoped investigation of a failed coding attempt.

ISSUE:
{problem_statement}

REPO:
{repo_name}

ATTEMPT 1 PATCH:
{patch_text}

ATTEMPT 1 TRAJECTORY SUMMARY:
{trajectory_summary}
</review_task>

<instructions>
Goal: Decide whether the first patch should be accepted, or retried with one high-signal hint.

Allowed actions:
- Read-only repository inspection only (ls, find, rg, grep, sed, cat, head, tail).
- Focus on files touched by the patch and direct callers.
- Keep exploration scoped and minimal.

Forbidden actions:
- Do not edit files.
- Do not run git commit/push or destructive commands.

Final output format:
1) Write ONLY a JSON object to patch.txt with keys:
   decision, confidence, reason, key_hint
2) Final submission command MUST be exactly:
   echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt
3) Stop after final submission.
</instructions>"""
