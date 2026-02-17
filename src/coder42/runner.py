"""Experiment orchestration across tasks and configs."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import asyncio
import json
import os
import re
import subprocess
import time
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


def _write_task_runtime_event(exec_dir: Path, event: dict) -> None:
    log_path = exec_dir / "task_runtime.log"
    payload = dict(event)
    payload["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=True) + "\n")


def _sanitize_diff_path(raw: str, is_new: bool) -> str:
    path = raw.strip()
    if "\t" in path:
        path = path.split("\t", 1)[0].strip()
    if path.startswith("/testbed/"):
        path = path[len("/testbed/") :]
    if path.startswith("a/") or path.startswith("b/"):
        return path
    prefix = "b/" if is_new else "a/"
    return f"{prefix}{path}"


def _rewrite_hunk_header(header: str, old_count: int, new_count: int) -> str:
    m = re.match(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)$", header)
    if not m:
        return header
    old_start, new_start, trailing = m.group(1), m.group(2), m.group(3)
    return f"@@ -{old_start},{old_count} +{new_start},{new_count} @@{trailing}"


def _normalize_patch_text(patch: str) -> str:
    if not patch.strip():
        return patch

    lines = patch.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    i = 0
    current_old = ""
    current_new = ""

    while i < len(lines):
        line = lines[i]

        if line.startswith("diff --git "):
            out.append(line)
            i += 1
            continue

        if line.startswith("--- "):
            old_raw = line[4:]
            if i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
                new_raw = lines[i + 1][4:]
                current_old = _sanitize_diff_path(old_raw, is_new=False)
                current_new = _sanitize_diff_path(new_raw, is_new=True)
                if not out or not out[-1].startswith("diff --git "):
                    out.append(f"diff --git {current_old} {current_new}")
                out.append(f"--- {current_old}")
                out.append(f"+++ {current_new}")
                i += 2
                continue
            out.append(f"--- {_sanitize_diff_path(old_raw, is_new=False)}")
            i += 1
            continue

        if line.startswith("+++ "):
            current_new = _sanitize_diff_path(line[4:], is_new=True)
            out.append(f"+++ {current_new}")
            i += 1
            continue

        if line.startswith("@@ "):
            hunk_header = line
            hunk_body: list[str] = []
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if nxt.startswith("@@ ") or nxt.startswith("diff --git ") or nxt.startswith("--- "):
                    break
                # Repair model outputs that forget the leading unified-diff prefix.
                if nxt and nxt[0] not in (" ", "+", "-", "\\"):
                    nxt = " " + nxt
                hunk_body.append(nxt)
                i += 1

            old_count = sum(1 for b in hunk_body if b.startswith(" ") or b.startswith("-"))
            new_count = sum(1 for b in hunk_body if b.startswith(" ") or b.startswith("+"))
            out.append(_rewrite_hunk_header(hunk_header, old_count, new_count))
            out.extend(hunk_body)
            continue

        out.append(line)
        i += 1

    normalized = "\n".join(out).rstrip("\n") + "\n"
    return normalized


def _classify_subprocess_failure(
    *,
    timed_out: bool,
    returncode: int | None,
    stdout: str,
    stderr: str,
    exit_status: str | None,
    has_preds: bool,
) -> str | None:
    if exit_status == "LimitsExceeded":
        return "limits_exceeded"
    if timed_out:
        return "timeout"
    if returncode == 0 and has_preds:
        return None
    text = f"{stdout}\n{stderr}".lower()
    if "failed to authenticate request" in text or "unauthorized" in text or "api key" in text:
        return "auth_error"
    if "openrouterexception" in text:
        return "provider_error"
    if returncode not in (None, 0):
        return "subprocess_error"
    if not has_preds:
        return "missing_preds"
    return None


def _read_exit_status(exec_dir: Path) -> str | None:
    for path in sorted(exec_dir.glob("exit_statuses_*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            statuses = data.get("instances_by_exit_status", {})
            if statuses:
                return next(iter(statuses.keys()))
        except Exception:
            continue
    return None


def _run_miniswebench_task(
    *,
    cmd: list[str],
    exec_dir: Path,
    timeout_seconds: int,
) -> tuple[bool, str | None]:
    started = time.perf_counter()
    timed_out = False
    returncode: int | None = None
    stdout = ""
    stderr = ""
    try:
        child_env = os.environ.copy()
        child_env.setdefault("HF_DATASETS_OFFLINE", "1")
        child_env.setdefault("HF_HUB_OFFLINE", "1")
        result = subprocess.run(
            cmd,
            check=False,
            timeout=timeout_seconds,
            capture_output=True,
            text=True,
            env=child_env,
        )
        returncode = result.returncode
        stdout = result.stdout or ""
        stderr = result.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""

    elapsed = time.perf_counter() - started
    exit_status = _read_exit_status(exec_dir)
    has_preds = (exec_dir / "preds.json").exists()
    failure_class = _classify_subprocess_failure(
        timed_out=timed_out,
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        exit_status=exit_status,
        has_preds=has_preds,
    )
    _write_task_runtime_event(
        exec_dir,
        {
            "event": "executor_run",
            "cmd": cmd,
            "elapsed_seconds": round(elapsed, 3),
            "timeout_seconds": timeout_seconds,
            "timed_out": timed_out,
            "returncode": returncode,
            "exit_status": exit_status,
            "has_preds": has_preds,
            "failure_class": failure_class,
            "stderr_tail": stderr[-1000:],
            "stdout_tail": stdout[-1000:],
        },
    )
    ok = not timed_out and returncode == 0 and has_preds
    return ok, failure_class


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

    patch, failure_class = _execute_standard_prompt(
        instance_id=instance_id,
        executor_model_name=executor_spec.model_name,
        executor_api_base=executor_spec.api_base,
        output_dir=output_dir,
        step_limit=exp.runtime.step_limit,
        task_timeout_seconds=exp.runtime.task_timeout_seconds,
    )
    resolved = bool(patch.strip())
    tracker.log_outer_loop(passed=resolved)
    tracker.log_failure_class(failure_class)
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


def _invoke_executor_plan(
    model_name: str,
    api_base: str | None,
    problem_statement: str,
    previous_feedback: str | None,
    model_timeout_seconds: int,
    model_max_retries: int,
    retry_backoff_seconds: int,
) -> tuple[str, int, int]:
    kwargs = {
        "model": model_name,
        "messages": _executor_plan_prompt(problem_statement, previous_feedback),
        "max_tokens": 1200,
        "extra_body": {"think": False},
        "timeout": model_timeout_seconds,
    }
    if api_base:
        kwargs["api_base"] = api_base

    last_error: Exception | None = None
    for attempt in range(model_max_retries + 1):
        try:
            resp = completion(**kwargs)
            text = resp["choices"][0]["message"]["content"] or ""
            usage = resp.get("usage", {})
            return text, int(usage.get("prompt_tokens", 0) or 0), int(usage.get("completion_tokens", 0) or 0)
        except Exception as exc:  # pragma: no cover - external provider error path
            last_error = exc
            if attempt >= model_max_retries:
                break
            sleep_seconds = retry_backoff_seconds * (2**attempt)
            time.sleep(sleep_seconds)
    raise RuntimeError(f"Executor plan call failed after retries: {last_error}")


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
    planning_failed = False

    for i in range(1, max_inner + 1):
        try:
            raw_plan_response, in_tok, out_tok = _invoke_executor_plan(
                model_name=executor_spec.model_name,
                api_base=executor_spec.api_base,
                problem_statement=problem_statement,
                previous_feedback=previous_feedback,
                model_timeout_seconds=exp.runtime.model_timeout_seconds,
                model_max_retries=exp.runtime.model_max_retries,
                retry_backoff_seconds=exp.runtime.retry_backoff_seconds,
            )
        except Exception as exc:  # pragma: no cover - provider failure path
            planning_failed = True
            round_logs.append(
                {
                    "instance_id": instance_id,
                    "round": i,
                    "planner_error": str(exc),
                }
            )
            break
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
    failure_class: str | None = "planner_error" if planning_failed else None
    if not approved and last_plan:
        approved_plan = last_plan
    if approved_plan:
        patch, failure_class = _execute_with_approved_plan(
            instance_id=instance_id,
            approved_plan=approved_plan,
            executor_model_name=executor_spec.model_name,
            executor_api_base=executor_spec.api_base,
            output_dir=output_dir,
            step_limit=exp.runtime.step_limit,
            task_timeout_seconds=exp.runtime.task_timeout_seconds,
        )

    resolved = bool(patch.strip())
    tracker.log_outer_loop(passed=resolved)
    tracker.log_failure_class(failure_class)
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
    step_limit: int,
    task_timeout_seconds: int,
) -> tuple[str, str | None]:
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
        "agent": {"instance_template": instance_template, "step_limit": step_limit, "cost_limit": 0.0},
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
    ok, failure_class = _run_miniswebench_task(cmd=cmd, exec_dir=exec_dir, timeout_seconds=task_timeout_seconds)
    if not ok:
        return "", failure_class

    preds_path = exec_dir / "preds.json"
    if not preds_path.exists():
        return "", "missing_preds"
    preds = json.loads(preds_path.read_text(encoding="utf-8"))
    row = preds.get(instance_id, {})
    patch = _normalize_patch_text(row.get("model_patch", "") or "")
    return patch, failure_class


def _execute_standard_prompt(
    *,
    instance_id: str,
    executor_model_name: str,
    executor_api_base: str | None,
    output_dir: Path,
    step_limit: int,
    task_timeout_seconds: int,
) -> tuple[str, str | None]:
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
        "agent": {"instance_template": instance_template, "step_limit": step_limit, "cost_limit": 0.0},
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
    ok, failure_class = _run_miniswebench_task(cmd=cmd, exec_dir=exec_dir, timeout_seconds=task_timeout_seconds)
    if not ok:
        return "", failure_class

    preds_path = exec_dir / "preds.json"
    if not preds_path.exists():
        return "", "missing_preds"
    preds = json.loads(preds_path.read_text(encoding="utf-8"))
    row = preds.get(instance_id, {})
    patch = _normalize_patch_text(row.get("model_patch", "") or "")
    return patch, failure_class


def _load_existing_predictions(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            instance_id = str(row.get("instance_id", ""))
            if instance_id:
                out[instance_id] = str(row.get("model_patch", "") or "")
    return out


def _load_existing_metrics(path: Path) -> dict[str, TaskMetrics]:
    if not path.exists():
        return {}
    out: dict[str, TaskMetrics] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            try:
                out[str(row["instance_id"])] = TaskMetrics(
                    instance_id=str(row["instance_id"]),
                    experiment_config=str(row.get("experiment_config", "")),
                    executor_model=str(row.get("executor_model", "")),
                    reviewer_model=row.get("reviewer_model"),
                    inner_loops=int(row.get("inner_loops", 0)),
                    outer_loops=int(row.get("outer_loops", 0)),
                    escalated=bool(row.get("escalated", False)),
                    escalation_model=row.get("escalation_model"),
                    resolved=bool(row.get("resolved", False)),
                    executor_input_tokens=int(row.get("executor_input_tokens", 0)),
                    executor_output_tokens=int(row.get("executor_output_tokens", 0)),
                    executor_cost_usd=float(row.get("executor_cost_usd", 0.0)),
                    reviewer_input_tokens=int(row.get("reviewer_input_tokens", 0)),
                    reviewer_output_tokens=int(row.get("reviewer_output_tokens", 0)),
                    reviewer_cost_usd=float(row.get("reviewer_cost_usd", 0.0)),
                    escalation_cost_usd=float(row.get("escalation_cost_usd", 0.0)),
                    total_cost_usd=float(row.get("total_cost_usd", 0.0)),
                    wall_time_seconds=float(row.get("wall_time_seconds", 0.0)),
                    reviewer_verdicts=list(row.get("reviewer_verdicts", [])),
                    reviewer_confidences=list(row.get("reviewer_confidences", [])),
                    plan_texts=list(row.get("plan_texts", [])),
                    reviewer_feedbacks=list(row.get("reviewer_feedbacks", [])),
                    test_results=list(row.get("test_results", [])),
                    difficulty=str(row.get("difficulty", "unknown")),
                    repo=str(row.get("repo", "unknown")),
                    failure_class=row.get("failure_class"),
                    skipped=bool(row.get("skipped", False)),
                )
            except Exception:
                continue
    return out


def _require_provider_keys(exp: ExperimentConfig, models: ModelsConfig) -> None:
    required: list[tuple[str, str]] = []
    executor_spec = models.models[exp.executor.model]
    if executor_spec.provider == "openrouter":
        required.append(("OPENROUTER_API_KEY", executor_spec.model_name))
    if executor_spec.provider == "anthropic":
        required.append(("ANTHROPIC_API_KEY", executor_spec.model_name))

    if exp.reviewer.enabled and exp.reviewer.model:
        reviewer_spec = models.models[exp.reviewer.model]
        if reviewer_spec.provider == "openrouter":
            required.append(("OPENROUTER_API_KEY", reviewer_spec.model_name))
        if reviewer_spec.provider == "anthropic":
            required.append(("ANTHROPIC_API_KEY", reviewer_spec.model_name))

    missing = [(env_key, model_name) for env_key, model_name in required if not os.getenv(env_key)]
    if missing:
        details = ", ".join(f"{env_key} (for {model_name})" for env_key, model_name in missing)
        raise RuntimeError(f"Missing required API key environment variables: {details}")


async def run_experiment(
    task_ids: list[str],
    experiment_config: ExperimentConfig,
    models_config: ModelsConfig,
    output_dir: Path,
    resume: bool = True,
) -> list[TaskMetrics]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    predictions_path = output_dir / "predictions.jsonl"

    _require_provider_keys(experiment_config, models_config)

    existing_metrics = _load_existing_metrics(metrics_path) if resume else {}
    existing_predictions = _load_existing_predictions(predictions_path) if resume else {}

    # Pre-warm SWE-bench dataset once so per-task subprocesses can run in HF offline mode.
    ds = load_dataset(experiment_config.swebench.dataset, split=experiment_config.swebench.split)
    id_set = set(task_ids)
    tasks = [row for row in ds if row.get("instance_id") in id_set]

    results: list[TaskMetrics] = []
    predictions: dict[str, str] = dict(existing_predictions)

    pending_tasks: list[dict] = []
    for task in tasks:
        instance_id, _problem_statement, _repo, _difficulty = _safe_get_task_fields(task)
        if resume and instance_id in existing_metrics:
            metrics = existing_metrics[instance_id]
            metrics.skipped = True
            patch = predictions.get(instance_id, "")
            results.append(metrics)
            predictions[instance_id] = patch
            continue
        pending_tasks.append(task)

    def _run_task_blocking(task: dict) -> tuple[TaskMetrics, str]:
        local_tracker = TaskTracker(output_jsonl=None)
        instance_id, _problem_statement, repo, difficulty = _safe_get_task_fields(task)
        try:
            if experiment_config.experiment.prompt_profile == "guided":
                return asyncio.run(
                    _run_single_task_guided_probe(task, experiment_config, models_config, local_tracker, output_dir)
                )
            return asyncio.run(_run_single_task_stub(task, experiment_config, models_config, local_tracker, output_dir))
        except Exception as exc:  # pragma: no cover - safeguard path
            reviewer_model_name = experiment_config.reviewer.model if experiment_config.reviewer.enabled else None
            executor_spec = models_config.models[experiment_config.executor.model]
            local_tracker.start_task(
                instance_id=instance_id,
                experiment_config=experiment_config.experiment.name,
                executor_model=executor_spec.model_name,
                reviewer_model=reviewer_model_name,
                difficulty=difficulty,
                repo=repo,
            )
            local_tracker.log_failure_class("runner_error")
            local_tracker.log_outer_loop(passed=False)
            metrics = local_tracker.finish_task(resolved=False)
            exec_dir = output_dir / "execution_runs" / instance_id
            exec_dir.mkdir(parents=True, exist_ok=True)
            _write_task_runtime_event(
                exec_dir,
                {"event": "runner_exception", "error": str(exc), "failure_class": "runner_error"},
            )
            return metrics, ""

    workers = max(1, int(experiment_config.runtime.task_workers))
    sem = asyncio.Semaphore(workers)

    async def _run_with_limit(task: dict) -> tuple[TaskMetrics, str]:
        async with sem:
            return await asyncio.to_thread(_run_task_blocking, task)

    if pending_tasks:
        coro_tasks = [_run_with_limit(task) for task in pending_tasks]
        for fut in asyncio.as_completed(coro_tasks):
            metrics, patch = await fut
            results.append(metrics)
            predictions[metrics.instance_id] = patch

    with metrics_path.open("w", encoding="utf-8") as f:
        for m in results:
            f.write(json.dumps(asdict(m), ensure_ascii=True) + "\n")

    with predictions_path.open("w", encoding="utf-8") as f:
        for task in tasks:
            instance_id, _problem_statement, _repo, _difficulty = _safe_get_task_fields(task)
            f.write(json.dumps({"instance_id": instance_id, "model_patch": predictions.get(instance_id, "")}, ensure_ascii=True) + "\n")

    with (output_dir / "metrics_snapshot.json").open("w", encoding="utf-8") as f:
        json.dump([asdict(m) for m in results], f, indent=2)

    return results


def run_experiment_sync(
    task_ids: list[str],
    experiment_config: ExperimentConfig,
    models_config: ModelsConfig,
    output_dir: Path,
    resume: bool = True,
) -> list[TaskMetrics]:
    return asyncio.run(run_experiment(task_ids, experiment_config, models_config, output_dir, resume=resume))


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
    # Pre-warm dataset once and run baseline workers from cache to avoid HF lock contention.
    load_dataset(f"princeton-nlp/SWE-Bench_{subset.capitalize()}", split=split)

    child_env = os.environ.copy()
    child_env.setdefault("HF_DATASETS_OFFLINE", "1")
    child_env.setdefault("HF_HUB_OFFLINE", "1")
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

    subprocess.run(cmd, check=True, env=child_env)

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
