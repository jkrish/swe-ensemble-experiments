from pathlib import Path

from coder42.tracker import TaskTracker


def test_tracker_lifecycle(tmp_path: Path) -> None:
    out = tmp_path / "metrics.jsonl"
    tracker = TaskTracker(out)
    tracker.start_task(
        instance_id="django__django-1",
        experiment_config="slm_haiku",
        executor_model="ollama/qwen3:4b-16k",
        reviewer_model="claude-haiku-4-5-20251001",
        difficulty="easy",
        repo="django/django",
    )
    tracker.log_review("revise", 0.4, in_tokens=100, out_tokens=20, cost_usd=0.001)
    tracker.log_outer_loop(True)
    metrics = tracker.finish_task(resolved=True)

    assert metrics.instance_id == "django__django-1"
    assert metrics.inner_loops == 1
    assert metrics.outer_loops == 1
    assert metrics.total_cost_usd == metrics.reviewer_cost_usd
    assert out.exists()
    assert out.read_text(encoding="utf-8").strip()
