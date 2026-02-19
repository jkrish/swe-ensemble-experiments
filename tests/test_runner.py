import re

from coder42.runner import (
    _build_guided_instance_template,
    _build_standard_instance_template,
    _extract_patch_from_traj,
    _extract_usage_from_traj,
    _guard_posthoc_decision,
    _task_filter_regex,
)


def test_task_filter_regex_escapes_ids() -> None:
    regex = _task_filter_regex(["django__django-11099", "repo.name-1"]) 
    assert regex.startswith("^(")
    assert regex.endswith(")$")
    assert "repo\\.name" in regex


def test_standard_instance_template_uses_double_brace_task_placeholder() -> None:
    template = _build_standard_instance_template()
    assert "{{task}}" in template
    assert re.search(r"(?<!\{)\{task\}(?!\})", template) is None


def test_standard_instance_template_includes_retry_hint() -> None:
    hint = "<retry_hint>\nFocus on astropy/modeling/separable.py\n</retry_hint>\n\n"
    template = _build_standard_instance_template(hint_block=hint)
    assert hint in template
    assert "Do not run pip install, setup.py, or build commands." in template


def test_guided_instance_template_uses_double_brace_task_placeholder() -> None:
    template = _build_guided_instance_template()
    assert "{{task}}" in template
    assert re.search(r"(?<!\{)\{task\}(?!\})", template) is None
    assert "Do not run pip install, setup.py, or build commands." in template


def test_extract_usage_from_traj_uses_embedded_cost() -> None:
    traj = {
        "messages": [
            {
                "extra": {
                    "usage": {"prompt_tokens": 100, "completion_tokens": 25, "cost": 0.0123},
                    "nested": {"usage": {"input_tokens": 10, "output_tokens": 5, "cost": 0.001}},
                }
            }
        ]
    }
    in_tok, out_tok, cost = _extract_usage_from_traj(traj, model_spec=None)
    assert in_tok == 110
    assert out_tok == 30
    assert abs(cost - 0.0133) < 1e-12


def test_extract_usage_from_traj_falls_back_to_model_pricing() -> None:
    class _Spec:
        input_cost_per_1m = 2.0
        output_cost_per_1m = 8.0

    traj = {
        "messages": [
            {"extra": {"usage": {"prompt_tokens": 2000, "completion_tokens": 500}}},
        ]
    }
    in_tok, out_tok, cost = _extract_usage_from_traj(traj, model_spec=_Spec())
    assert in_tok == 2000
    assert out_tok == 500
    # (2000/1e6)*2 + (500/1e6)*8 = 0.008
    assert abs(cost - 0.008) < 1e-12


def test_extract_patch_from_traj_uses_exit_message_diff_when_submission_missing() -> None:
    traj = {
        "info": {"exit_status": "LimitsExceeded", "submission": ""},
        "messages": [
            {"role": "assistant", "content": "working..."},
            {"role": "exit", "content": "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,1 @@\n-x\n+y\n"},
        ],
    }
    patch = _extract_patch_from_traj(traj)
    assert patch.startswith("diff --git a/a.py b/a.py")
    assert "\n+y\n" in patch


def test_guard_posthoc_decision_keeps_attempt1_when_reviewer_output_invalid() -> None:
    decision, reason = _guard_posthoc_decision(
        decision="retry",
        reason="Invalid reviewer JSON; defaulting to retry.",
        patch_text="diff --git a/a.py b/a.py\n...",
        reviewer_exit_status="LimitsExceeded",
    )
    assert decision == "accept"
    assert "keeping attempt-1 patch" in reason.lower()
