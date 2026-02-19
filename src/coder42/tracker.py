"""Task-level metrics collection and JSONL persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
import time


@dataclass(slots=True)
class TaskMetrics:
    instance_id: str
    experiment_config: str
    executor_model: str
    reviewer_model: str | None
    inner_loops: int = 0
    outer_loops: int = 0
    escalated: bool = False
    escalation_model: str | None = None
    resolved: bool = False
    executor_input_tokens: int = 0
    executor_output_tokens: int = 0
    executor_cost_usd: float = 0.0
    reviewer_input_tokens: int = 0
    reviewer_output_tokens: int = 0
    reviewer_cost_usd: float = 0.0
    escalation_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    wall_time_seconds: float = 0.0
    reviewer_verdicts: list[str] = field(default_factory=list)
    reviewer_confidences: list[float] = field(default_factory=list)
    plan_texts: list[str] = field(default_factory=list)
    reviewer_feedbacks: list[str] = field(default_factory=list)
    test_results: list[bool] = field(default_factory=list)
    difficulty: str = "unknown"
    repo: str = "unknown"
    failure_class: str | None = None
    skipped: bool = False


class TaskTracker:
    """Collect and persist task metrics in-memory and as JSONL."""

    def __init__(self, output_jsonl: str | Path | None = None):
        self.output_jsonl = Path(output_jsonl) if output_jsonl else None
        self._current: TaskMetrics | None = None
        self._start_ts: float | None = None

    def start_task(
        self,
        instance_id: str,
        experiment_config: str,
        executor_model: str,
        reviewer_model: str | None,
        difficulty: str = "unknown",
        repo: str = "unknown",
    ) -> None:
        self._start_ts = time.perf_counter()
        self._current = TaskMetrics(
            instance_id=instance_id,
            experiment_config=experiment_config,
            executor_model=executor_model,
            reviewer_model=reviewer_model,
            difficulty=difficulty,
            repo=repo,
        )

    def log_review(self, verdict: str, confidence: float, in_tokens: int, out_tokens: int, cost_usd: float) -> None:
        if not self._current:
            return
        self._current.inner_loops += 1
        self._current.reviewer_verdicts.append(verdict)
        self._current.reviewer_confidences.append(confidence)
        self._current.reviewer_input_tokens += in_tokens
        self._current.reviewer_output_tokens += out_tokens
        self._current.reviewer_cost_usd += cost_usd

    def log_plan_and_feedback(self, plan: str, feedback: str) -> None:
        if not self._current:
            return
        self._current.plan_texts.append(plan)
        self._current.reviewer_feedbacks.append(feedback)

    def log_executor_tokens(self, in_tokens: int, out_tokens: int, cost_usd: float) -> None:
        if not self._current:
            return
        self._current.executor_input_tokens += in_tokens
        self._current.executor_output_tokens += out_tokens
        self._current.executor_cost_usd += cost_usd

    def log_outer_loop(self, passed: bool) -> None:
        if not self._current:
            return
        self._current.outer_loops += 1
        self._current.test_results.append(bool(passed))

    def log_escalation(self, escalation_model: str, cost_usd: float = 0.0) -> None:
        if not self._current:
            return
        self._current.escalated = True
        self._current.escalation_model = escalation_model
        self._current.escalation_cost_usd += cost_usd

    def log_failure_class(self, failure_class: str | None) -> None:
        if not self._current:
            return
        self._current.failure_class = failure_class

    def finish_task(self, resolved: bool) -> TaskMetrics:
        if not self._current:
            raise RuntimeError("finish_task called before start_task")
        elapsed = 0.0
        if self._start_ts is not None:
            elapsed = time.perf_counter() - self._start_ts
        self._current.wall_time_seconds = elapsed
        self._current.resolved = bool(resolved)
        self._current.total_cost_usd = (
            self._current.executor_cost_usd
            + self._current.reviewer_cost_usd
            + self._current.escalation_cost_usd
        )
        metrics = self._current
        self._current = None
        self._start_ts = None
        if self.output_jsonl:
            self.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with self.output_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(metrics), ensure_ascii=True) + "\n")
        return metrics
