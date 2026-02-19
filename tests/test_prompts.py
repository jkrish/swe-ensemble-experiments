from coder42.prompts import FEEDBACK_INJECTION, PLAN_APPROVED, REVIEWER_PROMPT, SYSTEM_PROMPT_GUIDED


def test_system_prompt_contains_plan_tags_instruction() -> None:
    assert "<plan>" in SYSTEM_PROMPT_GUIDED
    assert "PLAN APPROVED" in SYSTEM_PROMPT_GUIDED


def test_reviewer_prompt_has_required_keys() -> None:
    assert '"verdict"' in REVIEWER_PROMPT
    assert '"confidence"' in REVIEWER_PROMPT
    assert '"feedback"' in REVIEWER_PROMPT
    assert '"key_hint"' in REVIEWER_PROMPT


def test_feedback_and_approval_templates_format() -> None:
    msg = FEEDBACK_INJECTION.format(round=1, max_rounds=3, verdict="revise", feedback="x", key_hint="y")
    assert "Round 1/3" in msg
    assert "Verdict: revise" in msg

    approved = PLAN_APPROVED.format(confidence=0.8)
    assert "0.8" in approved
