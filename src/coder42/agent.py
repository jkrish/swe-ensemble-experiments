"""Agent variants with robust submission recovery and guided review."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from coder42.prompts import FEEDBACK_INJECTION, PLAN_APPROVED
from coder42.reviewer import ReviewerModel

from minisweagent.agents.default import DefaultAgent


def _recover_submission_from_git_diff(agent: DefaultAgent) -> str:
    """Recover a patch from repo state even if model forgot final submit command."""
    try:
        out = agent.env.execute("git -c core.fileMode=false diff")
    except Exception:
        return ""
    if int(out.get("returncode", 1) or 1) != 0:
        return ""
    patch = str(out.get("output", "") or "")
    return patch if patch.strip() else ""


class RobustDefaultAgent(DefaultAgent):
    """DefaultAgent that always attempts to recover a patch from git diff at exit."""

    def run(self, task: str = "", **kwargs) -> dict:  # type: ignore[override]
        info = super().run(task, **kwargs)
        submission = str(info.get("submission", "") or "")
        if submission.strip():
            return info

        recovered = _recover_submission_from_git_diff(self)
        if not recovered.strip():
            return info

        # Persist recovered submission in final exit payload + trajectory.
        if self.messages and isinstance(self.messages[-1], dict):
            extra = self.messages[-1].setdefault("extra", {})
            if isinstance(extra, dict):
                extra["submission"] = recovered
        info["submission"] = recovered
        self.save(self.config.output_path)
        return info


class GuidedAgent(RobustDefaultAgent):
    """DefaultAgent with inline plan-review feedback injections."""

    def __init__(self, model: Any, environment: Any, **kwargs: Any):
        self.reviewer_enabled = bool(kwargs.pop("reviewer_enabled", False))
        self.reviewer_model_name = str(kwargs.pop("reviewer_model_name", "") or "")
        self.reviewer_provider = str(kwargs.pop("reviewer_provider", "openrouter") or "openrouter")
        self.reviewer_api_base = kwargs.pop("reviewer_api_base", None)
        self.reviewer_max_tokens = int(kwargs.pop("reviewer_max_tokens", 1024) or 1024)
        self.reviewer_input_cost_per_1m = float(kwargs.pop("reviewer_input_cost_per_1m", 0.0) or 0.0)
        self.reviewer_output_cost_per_1m = float(kwargs.pop("reviewer_output_cost_per_1m", 0.0) or 0.0)
        self.reviewer_repo_name = str(kwargs.pop("reviewer_repo_name", "unknown") or "unknown")
        self.approval_confidence = float(kwargs.pop("approval_confidence", 0.8) or 0.8)
        self.max_inner_loops = max(1, int(kwargs.pop("max_inner_loops", 3) or 3))
        self.review_log_path = kwargs.pop("review_log_path", None)
        super().__init__(model, environment, **kwargs)

        self.plan_approved = False
        self.inner_loop_count = 0
        self.last_feedback: str | None = None
        self.has_explored = False
        self.review_log_path = Path(self.review_log_path) if self.review_log_path else None
        self.reviewer = self._build_reviewer()

    def _build_reviewer(self) -> ReviewerModel | None:
        if not self.reviewer_enabled or not self.reviewer_model_name:
            return None
        return ReviewerModel(
            model_name=self.reviewer_model_name,
            api_config={
                "provider": self.reviewer_provider,
                "api_base": self.reviewer_api_base,
                "max_tokens": self.reviewer_max_tokens,
            },
            input_cost_per_1m=self.reviewer_input_cost_per_1m,
            output_cost_per_1m=self.reviewer_output_cost_per_1m,
        )

    def step(self) -> list[dict]:
        message = self.query()
        content = str(message.get("content", ""))
        plan = self.extract_plan(content)

        if plan and not self.plan_approved:
            if not self.has_explored:
                self.add_messages(
                    self.model.format_message(
                        role="user",
                        content=(
                            "Do repository exploration first (e.g., find/grep/cat relevant files), then provide "
                            "a grounded <plan> based on observed code."
                        ),
                    )
                )
                return []
            return self._handle_plan(plan, raw_text=content)

        observations = self.execute_actions(message)
        if message.get("extra", {}).get("actions"):
            self.has_explored = True
        return observations

    def _handle_plan(self, plan: str, *, raw_text: str) -> list[dict]:
        if self.reviewer is None:
            self.plan_approved = True
            self._inject_user(PLAN_APPROVED.format(confidence=1.0))
            return []

        self.inner_loop_count += 1
        problem_statement = str(self.extra_template_vars.get("task", ""))
        review = asyncio.run(
            self.reviewer.review(
                problem_statement=problem_statement,
                repo_name=self.reviewer_repo_name,
                plan=plan,
                previous_feedback=self.last_feedback,
            )
        )
        self._log_review(
            {
                "round": self.inner_loop_count,
                "executor_raw": raw_text,
                "plan": plan,
                "reviewer_verdict": review.verdict,
                "reviewer_confidence": review.confidence,
                "reviewer_feedback": review.feedback,
                "reviewer_key_hint": review.key_hint,
                "reviewer_raw": review.raw_response,
                "reviewer_input_tokens": review.input_tokens,
                "reviewer_output_tokens": review.output_tokens,
                "reviewer_cost_usd": review.cost_usd,
            }
        )

        if review.verdict == "approve" or review.confidence >= self.approval_confidence:
            self.plan_approved = True
            self._inject_user(PLAN_APPROVED.format(confidence=round(review.confidence, 3)))
            return []

        self.last_feedback = review.feedback
        if self.inner_loop_count >= self.max_inner_loops:
            self.plan_approved = True
            self._inject_user(
                "PLAN REVIEW LIMIT REACHED. Proceed with implementation using your latest plan as guidance; "
                "adapt to repository reality if needed."
            )
            return []

        self._inject_user(
            FEEDBACK_INJECTION.format(
                round=self.inner_loop_count,
                max_rounds=self.max_inner_loops,
                verdict=review.verdict,
                feedback=review.feedback,
                key_hint=review.key_hint,
            )
        )
        return []

    def _inject_user(self, content: str) -> None:
        self.add_messages(self.model.format_message(role="user", content=content))

    def _log_review(self, row: dict[str, Any]) -> None:
        if not self.review_log_path:
            return
        self.review_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.review_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    @staticmethod
    def extract_plan(text: str) -> str | None:
        match = re.search(r"<plan>(.*?)</plan>", text, flags=re.DOTALL | re.IGNORECASE)
        if not match:
            return None
        return match.group(1).strip() or None
