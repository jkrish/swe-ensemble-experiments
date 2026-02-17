"""Experiment orchestration across tasks and configs."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import asyncio
import json
import re
import subprocess
import yaml

from datasets import load_dataset
from litellm import completion

from coder42.config import ExperimentConfig, ModelsConfig
from coder42.prompts import SYSTEM_PROMPT_PLAN_ONLY
from coder42.reviewer import ReviewerModel
from coder42.tracker import TaskMetrics, TaskTracker


def _safe_get_task_fields(task: dict) -> tuple[str, str, str, str]:
    instance_id = task.get("instance_id", "unknown")
    problem_statement = task.get("problem_statement", "")
    repo = task.get("repo", "unknown")
    difficulty = task.get("difficulty", "unknown")
    return instance_id, problem_statement, repo, difficulty


async def _run_single_task_stub(
    task: dict, exp: ExperimentConfig, models: ModelsConfig, tracker: TaskTracker, output_dir: Path
) -> tuple[TaskMetrics, str]:
    """Standard-prompt execution path through the same wrapper/executor handoff."""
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

    patch = _execute_standard_prompt(
        instance_id=instance_id,
        executor_model_name=executor_spec.model_name,
        executor_api_base=executor_spec.api_base,
        output_dir=output_dir,
    )
    resolved = bool(patch.strip())
    tracker.log_outer_loop(passed=resolved)
    return tracker.finish_task(resolved=resolved), patch


def _extract_plan(text: str) -> str | None:
    match = re.search(r"<plan>(.*?)</plan>", text, flags=re.DOTALL | re.IGNORECASE)
    if not match:
        return None
    return match.group(1).strip() or None


def _executor_plan_prompt(problem_statement: str, previous_feedback: str | None = None) -> list[dict]:
    user = (
        "Issue to solve:\n"
        f"{problem_statement}\n\n"
        "Output ONLY a plan in <plan>...</plan> tags. Do not include commands."
    )
    if previous_feedback:
        user += f"\n\nReviewer feedback from previous round:\n{previous_feedback}\nRevise the plan."
    return [
        {"role": "system", "content": SYSTEM_PROMPT_PLAN_ONLY},
        {"role": "user", "content": user},
    ]


def _invoke_executor_plan(model_name: str, api_base: str | None, problem_statement: str, previous_feedback: str | None) -> tuple[str, int, int]:
    kwargs = {
        "model": model_name,
        "messages": _executor_plan_prompt(problem_statement, previous_feedback),
        "max_tokens": 1200,
        "extra_body": {"think": False},
    }
    if api_base:
        kwargs["api_base"] = api_base
    resp = completion(**kwargs)
    text = resp["choices"][0]["message"]["content"] or ""
    usage = resp.get("usage", {})
    return text, int(usage.get("prompt_tokens", 0) or 0), int(usage.get("completion_tokens", 0) or 0)


async def _run_single_task_guided_probe(
    task: dict,
    exp: ExperimentConfig,
    models: ModelsConfig,
    tracker: TaskTracker,
    output_dir: Path,
) -> tuple[TaskMetrics, str]:
    instance_id, problem_statement, repo, difficulty = _safe_get_task_fields(task)
    reviewer_model_name = exp.reviewer.model if exp.reviewer.enabled else None
    executor_spec = models.models[exp.executor.model]
    reviewer_spec = models.models[exp.reviewer.model] if exp.reviewer.enabled and exp.reviewer.model else None

    tracker.start_task(
        instance_id=instance_id,
        experiment_config=exp.experiment.name,
        executor_model=executor_spec.model_name,
        reviewer_model=reviewer_model_name,
        difficulty=difficulty,
        repo=repo,
    )

    reviewer = None
    if reviewer_spec:
        reviewer = ReviewerModel(
            model_name=reviewer_spec.model_name,
            api_config={
                "provider": reviewer_spec.provider,
                "api_base": reviewer_spec.api_base,
                "max_tokens": reviewer_spec.max_tokens,
            },
            input_cost_per_1m=reviewer_spec.input_cost_per_1m,
            output_cost_per_1m=reviewer_spec.output_cost_per_1m,
        )

    approval_conf = exp.loop.approval_confidence
    max_inner = max(1, exp.loop.max_inner_loops or 1)
    previous_feedback: str | None = None
    approved = False
    approved_plan = ""
    last_plan = ""
    round_logs: list[dict] = []

    for i in range(1, max_inner + 1):
        raw_plan_response, in_tok, out_tok = _invoke_executor_plan(
            model_name=executor_spec.model_name,
            api_base=executor_spec.api_base,
            problem_statement=problem_statement,
            previous_feedback=previous_feedback,
        )
        tracker.log_executor_tokens(in_tok, out_tok, cost_usd=0.0)
        plan = _extract_plan(raw_plan_response) or raw_plan_response.strip()
        last_plan = plan

        verdict = "revise"
        confidence = 0.0
        feedback = "No reviewer configured."
        key_hint = ""
        raw_review = ""
        r_in = 0
        r_out = 0
        r_cost = 0.0

        if reviewer:
            review = await reviewer.review(
                problem_statement=problem_statement,
                repo_name=repo,
                plan=plan,
                previous_feedback=previous_feedback,
            )
            verdict = review.verdict
            confidence = review.confidence
            feedback = review.feedback
            key_hint = review.key_hint
            raw_review = review.raw_response
            r_in = review.input_tokens
            r_out = review.output_tokens
            r_cost = review.cost_usd
            tracker.log_review(verdict, confidence, r_in, r_out, r_cost)
        else:
            verdict = "approve"
            confidence = 1.0
            feedback = "No reviewer configured; executing approved plan directly."

        tracker.log_plan_and_feedback(plan, feedback)
        round_logs.append(
            {
                "instance_id": instance_id,
                "round": i,
                "executor_raw": raw_plan_response,
                "plan": plan,
                "reviewer_verdict": verdict,
                "reviewer_confidence": confidence,
                "reviewer_feedback": feedback,
                "reviewer_key_hint": key_hint,
                "reviewer_raw": raw_review,
                "executor_prompt_tokens": in_tok,
                "executor_completion_tokens": out_tok,
                "reviewer_input_tokens": r_in,
                "reviewer_output_tokens": r_out,
            }
        )

        # In guided-review mode, only explicit approval ends review early.
        # Otherwise iterate up to max_inner rounds and execute the latest plan.
        if verdict == "approve":
            approved = True
            approved_plan = plan
            break
        previous_feedback = feedback

    patch = ""
    if not approved and last_plan:
        approved_plan = last_plan
    if approved_plan:
        patch = _execute_with_approved_plan(
            instance_id=instance_id,
            approved_plan=approved_plan,
            executor_model_name=executor_spec.model_name,
            executor_api_base=executor_spec.api_base,
            output_dir=output_dir,
        )

    resolved = bool(patch.strip())
    tracker.log_outer_loop(passed=resolved)
    metrics = tracker.finish_task(resolved=resolved)

    log_path = output_dir / "plan_review_logs.jsonl"
    with log_path.open("a", encoding="utf-8") as f:
        for row in round_logs:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    return metrics, patch


def _execute_with_approved_plan(
    *,
    instance_id: str,
    approved_plan: str,
    executor_model_name: str,
    executor_api_base: str | None,
    output_dir: Path,
) -> str:
    exec_dir = output_dir / "execution_runs" / instance_id
    exec_dir.mkdir(parents=True, exist_ok=True)

    instance_template = (
        "<pr_description>\n"
        "Consider the following PR description:\n"
        "{{task}}\n"
        "</pr_description>\n\n"
        "<approved_plan>\n"
        f"{approved_plan}\n"
        "</approved_plan>\n\n"
        "<instructions>\n"
        "You must follow the approved plan above while using shell commands to implement and verify the fix.\n"
        "Hard requirements:\n"
        "1) Every response must include exactly one command block.\n"
        "2) Do NOT run status-only commands like echo \"done\".\n"
        "3) After edits, run: git diff > patch.txt\n"
        "4) Final submission command MUST be exactly:\n"
        "   echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt\n"
        "5) Once you run the final submission command, stop.\n"
        "</instructions>"
    )
    override_cfg = {
        "model": {
            "model_name": executor_model_name,
            "model_class": "litellm_textbased",
            "cost_tracking": "ignore_errors",
            "model_kwargs": {
                "temperature": 0.0,
                "drop_params": True,
            },
        },
        "agent": {"instance_template": instance_template, "step_limit": 30, "cost_limit": 0.0},
        "environment": {"environment_class": "docker"},
    }
    if executor_api_base:
        override_cfg["model"]["model_kwargs"]["api_base"] = executor_api_base

    override_path = exec_dir / "approved_plan_override.yaml"
    override_path.write_text(yaml.safe_dump(override_cfg, sort_keys=False), encoding="utf-8")

    cmd = [
        "mini-extra",
        "swebench",
        "--subset",
        "verified",
        "--split",
        "test",
        "--workers",
        "1",
        "--output",
        str(exec_dir),
        "--filter",
        _task_filter_regex([instance_id]),
        "--config",
        "swebench_backticks.yaml",
        "--config",
        str(override_path),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=600)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return ""

    preds_path = exec_dir / "preds.json"
    if not preds_path.exists():
        return ""
    preds = json.loads(preds_path.read_text(encoding="utf-8"))
    row = preds.get(instance_id, {})
    return row.get("model_patch", "") or ""


def _execute_standard_prompt(
    *,
    instance_id: str,
    executor_model_name: str,
    executor_api_base: str | None,
    output_dir: Path,
) -> str:
    exec_dir = output_dir / "execution_runs" / instance_id
    exec_dir.mkdir(parents=True, exist_ok=True)

    instance_template = (
        "<pr_description>\n"
        "Consider the following PR description:\n"
        "{{task}}\n"
        "</pr_description>\n\n"
        "<instructions>\n"
        "Use shell commands to investigate, implement, and verify the fix.\n"
        "Hard requirements:\n"
        "1) Every response must include exactly one command block.\n"
        "2) Do NOT run status-only commands like echo \"done\".\n"
        "3) After edits, run: git diff > patch.txt\n"
        "4) Final submission command MUST be exactly:\n"
        "   echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt\n"
        "5) Once you run the final submission command, stop.\n"
        "</instructions>"
    )
    override_cfg = {
        "model": {
            "model_name": executor_model_name,
            "model_class": "litellm_textbased",
            "cost_tracking": "ignore_errors",
            "model_kwargs": {"temperature": 0.0, "drop_params": True},
        },
        "agent": {"instance_template": instance_template, "step_limit": 30, "cost_limit": 0.0},
        "environment": {"environment_class": "docker"},
    }
    if executor_api_base:
        override_cfg["model"]["model_kwargs"]["api_base"] = executor_api_base

    override_path = exec_dir / "standard_prompt_override.yaml"
    override_path.write_text(yaml.safe_dump(override_cfg, sort_keys=False), encoding="utf-8")

    cmd = [
        "mini-extra",
        "swebench",
        "--subset",
        "verified",
        "--split",
        "test",
        "--workers",
        "1",
        "--output",
        str(exec_dir),
        "--filter",
        _task_filter_regex([instance_id]),
        "--config",
        "swebench_backticks.yaml",
        "--config",
        str(override_path),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=600)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return ""

    preds_path = exec_dir / "preds.json"
    if not preds_path.exists():
        return ""
    preds = json.loads(preds_path.read_text(encoding="utf-8"))
    row = preds.get(instance_id, {})
    return row.get("model_patch", "") or ""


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
        if experiment_config.experiment.prompt_profile == "guided":
            metrics, patch = await _run_single_task_guided_probe(task, experiment_config, models_config, tracker, output_dir)
        else:
            metrics, patch = await _run_single_task_stub(task, experiment_config, models_config, tracker, output_dir)
        results.append(metrics)
        predictions.append(
            {
                "instance_id": metrics.instance_id,
                "model_patch": patch,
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
