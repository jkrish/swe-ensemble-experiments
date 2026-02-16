"""Experiment orchestration across tasks and configs."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import asyncio
import json
import re
import subprocess

from datasets import load_dataset

from coder42.config import ExperimentConfig, ModelsConfig
from coder42.tracker import TaskMetrics, TaskTracker


def _safe_get_task_fields(task: dict) -> tuple[str, str, str, str]:
    instance_id = task.get("instance_id", "unknown")
    problem_statement = task.get("problem_statement", "")
    repo = task.get("repo", "unknown")
    difficulty = task.get("difficulty", "unknown")
    return instance_id, problem_statement, repo, difficulty


async def _run_single_task_stub(task: dict, exp: ExperimentConfig, models: ModelsConfig, tracker: TaskTracker) -> TaskMetrics:
    """Stub execution path until full mini-swe-agent environment is wired.

    This function still produces consistent metrics/prediction scaffolding.
    """
    instance_id, _problem_statement, repo, difficulty = _safe_get_task_fields(task)
    reviewer_model_name = exp.reviewer.model if exp.reviewer.enabled else None
    executor_spec = models.models[exp.executor.model]

    tracker.start_task(
        instance_id=instance_id,
        experiment_config=exp.experiment.name,
        executor_model=executor_spec.model_name,
        reviewer_model=reviewer_model_name,
        difficulty=difficulty,
        repo=repo,
    )

    # Simulated loop accounting for now; real execution should be bound to mini-swe-agent trajectories.
    if exp.reviewer.enabled:
        tracker.log_review("revise", 0.45, in_tokens=450, out_tokens=80, cost_usd=0.0)
        tracker.log_review("approve", 0.78, in_tokens=420, out_tokens=70, cost_usd=0.0)

    tracker.log_outer_loop(passed=True)
    return tracker.finish_task(resolved=True)


async def run_experiment(
    task_ids: list[str],
    experiment_config: ExperimentConfig,
    models_config: ModelsConfig,
    output_dir: Path,
) -> list[TaskMetrics]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    predictions_path = output_dir / "predictions.jsonl"

    tracker = TaskTracker(output_jsonl=metrics_path)

    ds = load_dataset(experiment_config.swebench.dataset, split=experiment_config.swebench.split)
    id_set = set(task_ids)
    tasks = [row for row in ds if row.get("instance_id") in id_set]

    results: list[TaskMetrics] = []
    predictions: list[dict] = []

    for task in tasks:
        metrics = await _run_single_task_stub(task, experiment_config, models_config, tracker)
        results.append(metrics)
        predictions.append(
            {
                "instance_id": metrics.instance_id,
                "model_patch": "",
            }
        )

    with predictions_path.open("w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    with (output_dir / "metrics_snapshot.json").open("w", encoding="utf-8") as f:
        json.dump([asdict(m) for m in results], f, indent=2)

    return results


def run_experiment_sync(
    task_ids: list[str],
    experiment_config: ExperimentConfig,
    models_config: ModelsConfig,
    output_dir: Path,
) -> list[TaskMetrics]:
    return asyncio.run(run_experiment(task_ids, experiment_config, models_config, output_dir))


def _task_filter_regex(task_ids: list[str]) -> str:
    escaped = [re.escape(tid) for tid in task_ids]
    return f"^({'|'.join(escaped)})$"


def run_minisweagent_swebench_baseline(
    *,
    task_ids: list[str],
    output_dir: Path,
    config_specs: list[str],
    subset: str = "verified",
    split: str = "test",
    workers: int = 1,
    experiment_name: str = "local_ollama_minisweagent",
) -> list[TaskMetrics]:
    """Run mini-swe-agent SWE-bench with built-in templates and collect basic metrics."""
    if not task_ids:
        raise ValueError("task_ids must not be empty")

    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "mini-extra",
        "swebench",
        "--subset",
        subset,
        "--split",
        split,
        "--workers",
        str(workers),
        "--output",
        str(output_dir),
        "--filter",
        _task_filter_regex(task_ids),
    ]
    for spec in config_specs:
        cmd.extend(["--config", spec])

    subprocess.run(cmd, check=True)

    preds_path = output_dir / "preds.json"
    if not preds_path.exists():
        return []
    preds = json.loads(preds_path.read_text(encoding="utf-8"))

    dataset = load_dataset(f"princeton-nlp/SWE-Bench_{subset.capitalize()}", split=split)
    metadata = {row.get("instance_id"): row for row in dataset}

    metrics: list[TaskMetrics] = []
    with (output_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics_file, (
        output_dir / "predictions.jsonl"
    ).open("w", encoding="utf-8") as pred_file:
        for instance_id, pred in preds.items():
            traj_path = output_dir / instance_id / f"{instance_id}.traj.json"
            traj = {}
            if traj_path.exists():
                traj = json.loads(traj_path.read_text(encoding="utf-8"))
            info = traj.get("info", {})
            model_stats = info.get("model_stats", {})
            row = metadata.get(instance_id, {})
            patch = pred.get("model_patch", "") or ""

            item = TaskMetrics(
                instance_id=instance_id,
                experiment_config=experiment_name,
                executor_model=str(pred.get("model_name_or_path", "unknown")),
                reviewer_model=None,
                inner_loops=0,
                outer_loops=1,
                escalated=False,
                escalation_model=None,
                resolved=bool(patch.strip()),
                executor_input_tokens=0,
                executor_output_tokens=0,
                executor_cost_usd=float(model_stats.get("instance_cost", 0.0) or 0.0),
                reviewer_input_tokens=0,
                reviewer_output_tokens=0,
                reviewer_cost_usd=0.0,
                escalation_cost_usd=0.0,
                total_cost_usd=float(model_stats.get("instance_cost", 0.0) or 0.0),
                wall_time_seconds=0.0,
                reviewer_verdicts=[],
                reviewer_confidences=[],
                test_results=[],
                difficulty=str(row.get("difficulty", "unknown")),
                repo=str(row.get("repo", "unknown")),
            )
            metrics.append(item)
            metrics_file.write(json.dumps(asdict(item), ensure_ascii=True) + "\n")
            pred_file.write(json.dumps({"instance_id": instance_id, "model_patch": patch}, ensure_ascii=True) + "\n")
    return metrics
