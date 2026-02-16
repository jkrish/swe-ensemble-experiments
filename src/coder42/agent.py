"""Guided agent that intercepts <plan> tags and injects reviewer feedback."""

from __future__ import annotations

import re
from typing import Any

from coder42.prompts import FEEDBACK_INJECTION, PLAN_APPROVED, TEST_FAILURE_CONTEXT
from coder42.reviewer import ReviewerModel
from coder42.tracker import TaskTracker

try:
    from minisweagent.agents.default import DefaultAgent
except Exception:  # pragma: no cover
    class DefaultAgent:  # type: ignore[override]
        """Fallback for local testing when mini-swe-agent isn't installed."""

        def __init__(self, model: Any = None, environment: Any = None, **kwargs: Any):
            self.model = model
            self.environment = environment
            self.messages = kwargs.get("messages", [])

        def step(self) -> list[dict]:
            return self.messages


class GuidedAgent(DefaultAgent):
    """Agent that adds a guidance loop before execution."""

    def __init__(
        self,
        model: Any,
        environment: Any,
        reviewer: ReviewerModel | None = None,
        tracker: TaskTracker | None = None,
        loop_config: Any | None = None,
        escalation_model: Any | None = None,
        problem_statement: str = "",
        repo_name: str = "",
        **kwargs: Any,
    ):
        super().__init__(model, environment, **kwargs)
        self.reviewer = reviewer
        self.tracker = tracker or TaskTracker()
        self.loop_config = loop_config
        self.escalation_model = escalation_model
        self.problem_statement = problem_statement
        self.repo_name = repo_name

        self.plan_approved = False
        self.inner_loop_count = 0
        self.outer_loop_count = 0
        self.last_feedback: str | None = None

    async def step(self) -> list[dict]:  # type: ignore[override]
        messages = super().step()
        if not messages:
            return messages

        last_content = str(messages[-1].get("content", ""))
        plan = self.extract_plan(last_content)
        if not plan or not self.reviewer or self.plan_approved:
            return messages

        review = await self.reviewer.review(
            problem_statement=self.problem_statement,
            repo_name=self.repo_name,
            plan=plan,
            previous_feedback=self.last_feedback,
        )
        self.inner_loop_count += 1
        self.tracker.log_review(
            verdict=review.verdict,
            confidence=review.confidence,
            in_tokens=review.input_tokens,
            out_tokens=review.output_tokens,
            cost_usd=review.cost_usd,
        )

        approval_confidence = getattr(self.loop_config, "approval_confidence", 0.6)
        max_inner_loops = getattr(self.loop_config, "max_inner_loops", 3)
        escalation_confidence = getattr(self.loop_config, "escalation_confidence", 0.3)

        should_approve = review.verdict == "approve" or review.confidence >= approval_confidence
        should_escalate = (
            review.verdict == "escalate"
            or review.confidence < escalation_confidence
            or self.inner_loop_count >= max_inner_loops
        )

        if should_approve:
            self.plan_approved = True
            self.inject_message("user", PLAN_APPROVED.format(confidence=round(review.confidence, 3)))
            return messages

        if should_escalate:
            self.escalate()
            return messages

        self.last_feedback = review.feedback
        self.inject_message(
            "user",
            FEEDBACK_INJECTION.format(
                round=self.inner_loop_count,
                max_rounds=max_inner_loops,
                verdict=review.verdict,
                feedback=review.feedback,
                key_hint=review.key_hint,
            ),
        )
        return messages

    def inject_message(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})

    @staticmethod
    def extract_plan(text: str) -> str | None:
        match = re.search(r"<plan>(.*?)</plan>", text, re.DOTALL | re.IGNORECASE)
        if not match:
            return None
        plan = match.group(1).strip()
        return plan or None

    def inject_test_failure(self, test_output: str) -> None:
        self.inject_message("user", TEST_FAILURE_CONTEXT.format(test_output=test_output))
        self.plan_approved = False
        self.inner_loop_count = 0

    def escalate(self) -> None:
        if self.escalation_model is None:
            return
        self.model = self.escalation_model
        self.plan_approved = False
        self.inner_loop_count = 0
        self.tracker.log_escalation(str(self.escalation_model), cost_usd=0.0)
        self.inject_message(
            "user",
            "Escalation activated. Re-plan carefully and output your plan in <plan> tags.",
        )
