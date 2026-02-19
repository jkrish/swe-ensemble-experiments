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
from typing import Any
import yaml

from datasets import load_dataset
from litellm import completion

from coder42.config import ExperimentConfig, ModelsConfig
from coder42.prompts import (
    REVIEWER_POSTHOC_PROMPT,
    REVIEWER_POSTHOC_SCOPED_INSTANCE_TEMPLATE,
    SYSTEM_PROMPT_GUIDED,
)
from coder42.tracker import TaskMetrics, TaskTracker


def _safe_get_task_fields(task: dict) -> tuple[str, str, str, str]:
    instance_id = task.get("instance_id", "unknown")
    problem_statement = task.get("problem_statement", "")
    repo = task.get("repo", "unknown")
    difficulty = task.get("difficulty", "unknown")
    return instance_id, problem_statement, repo, difficulty


def _build_standard_instance_template(*, hint_block: str = "") -> str:
    return (
        "<pr_description>\n"
        "Consider the following PR description:\n"
        "{{task}}\n"
        "</pr_description>\n\n"
        f"{hint_block}"
        "<instructions>\n"
        "Use shell commands to investigate, implement, and verify the fix.\n"
        "The repository is already installed with all dependencies.\n"
        "Do not run pip install, setup.py, or build commands.\n"
        "Edit source files directly and submit your patch.\n"
        "Hard requirements:\n"
        "1) Every response must include exactly one command block.\n"
        "2) Do NOT run status-only commands like echo \"done\".\n"
        "3) After edits, run: git diff > patch.txt\n"
        "4) Final submission command MUST be exactly:\n"
        "   echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt\n"
        "5) Once you run the final submission command, stop.\n"
        "</instructions>"
    )


def _build_guided_instance_template() -> str:
    return (
        "<pr_description>\n"
        "Consider the following PR description:\n"
        "{{task}}\n"
        "</pr_description>\n\n"
        "<instructions>\n"
        "First explore the repository with shell commands, then produce <plan> tags for review.\n"
        "After PLAN APPROVED, implement and verify the fix. The approved plan is guidance, not a strict lock.\n"
        "The repository is already installed with all dependencies.\n"
        "Do not run pip install, setup.py, or build commands.\n"
        "Edit source files directly and submit your patch.\n"
        "Hard requirements:\n"
        "1) Every response must include exactly one command block.\n"
        "2) Do NOT run status-only commands like echo \"done\".\n"
        "3) After edits, run: git diff > patch.txt\n"
        "4) Final submission command MUST be exactly:\n"
        "   echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt\n"
        "5) Once you run the final submission command, stop.\n"
        "</instructions>"
    )


def _write_task_runtime_event(exec_dir: Path, event: dict) -> None:
    log_path = exec_dir / "task_runtime.log"
    payload = dict(event)
    payload["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=True) + "\n")


def _collect_git_diff_from_env(env: Any, exec_root: Path, phase: str) -> str:
    """Best-effort fallback when model does not submit explicitly."""
    try:
        out = env.execute({"command": "cd /testbed && git diff"})
    except Exception as exc:
        _write_task_runtime_event(
            exec_root,
            {"event": "executor_collect_diff_error", "phase": phase, "error": str(exc)},
        )
        return ""
    diff = _normalize_patch_text(str(out.get("output", "") or ""))
    _write_task_runtime_event(
        exec_root,
        {
            "event": "executor_collect_diff",
            "phase": phase,
            "returncode": int(out.get("returncode", -1) or -1),
            "patch_len": len(diff),
        },
    )
    return diff


def _estimate_cost_from_tokens(input_tokens: int, output_tokens: int, model_spec: Any | None) -> float:
    if not model_spec:
        return 0.0
    in_price = float(getattr(model_spec, "input_cost_per_1m", 0.0) or 0.0)
    out_price = float(getattr(model_spec, "output_cost_per_1m", 0.0) or 0.0)
    return (input_tokens / 1_000_000.0) * in_price + (output_tokens / 1_000_000.0) * out_price


def _iter_usage_dicts(obj: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            usage = cur.get("usage")
            if isinstance(usage, dict):
                out.append(usage)
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return out


def _extract_usage_from_traj(traj: dict[str, Any], model_spec: Any | None = None) -> tuple[int, int, float]:
    input_tokens = 0
    output_tokens = 0
    cost_usd = 0.0
    for msg in traj.get("messages", []):
        extra = msg.get("extra", {})
        for usage in _iter_usage_dicts(extra):
            input_tokens += int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
            output_tokens += int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
            cost_usd += float(usage.get("cost", 0.0) or 0.0)
    if cost_usd <= 0.0:
        cost_usd = _estimate_cost_from_tokens(input_tokens, output_tokens, model_spec)
    return input_tokens, output_tokens, cost_usd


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


def _coerce_message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "") or ""))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(content, dict):
        return str(content.get("text", "") or "")
    return str(content)


def _extract_patch_from_traj(traj: dict[str, Any]) -> str:
    info = traj.get("info", {})
    patch = _normalize_patch_text(str(info.get("submission", "") or ""))
    if patch.strip():
        return patch

    messages = traj.get("messages", [])
    for msg in reversed(messages):
        role = str(msg.get("role", "") or "")
        content = _coerce_message_text(msg.get("content"))
        if role == "exit" and "diff --git " in content:
            return _normalize_patch_text(content)

    for msg in reversed(messages):
        content = _coerce_message_text(msg.get("content"))
        idx = content.find("diff --git ")
        if idx >= 0:
            return _normalize_patch_text(content[idx:])
    return ""


def _instance_image_ref(instance_id: str) -> str:
    org, slug = instance_id.split("__", 1)
    return f"docker.io/swebench/sweb.eval.x86_64.{org}_1776_{slug}:latest"


def _ensure_instance_image_pulled(instance_id: str, timeout_seconds: int = 1800) -> None:
    image = _instance_image_ref(instance_id)
    inspect = subprocess.run(
        ["docker", "image", "inspect", image],
        check=False,
        capture_output=True,
        text=True,
    )
    if inspect.returncode == 0:
        return
    subprocess.run(
        ["docker", "pull", image],
        check=False,
        timeout=timeout_seconds,
        capture_output=True,
        text=True,
    )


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

    patch, failure_class, traj_path = _execute_standard_prompt_once(
        instance_id=instance_id,
        executor_model_name=executor_spec.model_name,
        executor_api_base=executor_spec.api_base,
        output_dir=output_dir,
        step_limit=exp.runtime.step_limit,
        task_timeout_seconds=exp.runtime.task_timeout_seconds,
        hint_text=None,
        run_suffix="",
    )
    if traj_path and traj_path.exists():
        try:
            traj_data = json.loads(traj_path.read_text(encoding="utf-8"))
            ex_in, ex_out, ex_cost = _extract_usage_from_traj(traj_data, executor_spec)
            tracker.log_executor_tokens(ex_in, ex_out, ex_cost)
        except Exception:
            pass
    resolved = bool(patch.strip())
    tracker.log_outer_loop(passed=resolved)
    tracker.log_failure_class(failure_class)
    return tracker.finish_task(resolved=resolved), patch


def _load_plan_review_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _run_miniswebench_single_instance(
    *,
    instance_id: str,
    exec_dir: Path,
    override_path: Path,
    timeout_seconds: int,
    agent_class: str | None = None,
) -> tuple[Path | None, str | None]:
    traj_dir = exec_dir / instance_id
    traj_dir.mkdir(parents=True, exist_ok=True)
    traj_path = traj_dir / f"{instance_id}.traj.json"
    # Warm image with a longer timeout to avoid mini-swe-agent container-start timeouts.
    _ensure_instance_image_pulled(instance_id)
    cmd = [
        "mini-extra",
        "swebench-single",
        "--subset",
        "verified",
        "--split",
        "test",
        "--instance",
        instance_id,
        "--output",
        str(traj_path),
        "--config",
        "swebench_backticks.yaml",
        "--config",
        str(override_path),
        "--exit-immediately",
        "--yolo",
    ]
    if agent_class:
        cmd.extend(["--agent-class", agent_class])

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
    _write_task_runtime_event(
        exec_dir,
        {
            "event": "executor_run_single",
            "cmd": cmd,
            "elapsed_seconds": round(elapsed, 3),
            "timeout_seconds": timeout_seconds,
            "timed_out": timed_out,
            "returncode": returncode,
            "has_traj": traj_path.exists(),
            "stderr_tail": stderr[-1000:],
            "stdout_tail": stdout[-1000:],
        },
    )
    if timed_out:
        return None, "timeout"
    if returncode != 0:
        low = f"{stdout}\n{stderr}".lower()
        if "unknown agent type" in low:
            return None, "agent_config_error"
        if "unauthorized" in low or "api key" in low:
            return None, "auth_error"
        return None, "subprocess_error"
    if not traj_path.exists():
        return None, "missing_traj"
    return traj_path, None


def _extract_last_commands_from_traj(traj: dict, limit: int = 6) -> list[str]:
    cmds: list[str] = []
    pattern = re.compile(r"```mswea_bash_command\n(.*?)\n```", flags=re.DOTALL)
    for m in traj.get("messages", []):
        if m.get("role") != "assistant":
            continue
        content = str(m.get("content", ""))
        mm = pattern.search(content)
        if not mm:
            continue
        cmd = mm.group(1).strip().replace("\n", " && ")
        if cmd:
            cmds.append(cmd)
    return cmds[-limit:]


def _summarize_attempt_trajectory(traj: dict) -> str:
    messages = traj.get("messages", [])
    format_errors = sum(
        1 for m in messages if m.get("role") == "user" and "Format error:" in str(m.get("content", ""))
    )
    plans = sum(1 for m in messages if m.get("role") == "assistant" and "<plan>" in str(m.get("content", "")))
    exit_status = str(traj.get("info", {}).get("exit_status", ""))
    last_cmds = _extract_last_commands_from_traj(traj)
    return (
        f"exit_status={exit_status}; format_errors={format_errors}; plans={plans}; "
        f"last_commands={last_cmds}"
    )


def _parse_posthoc_review_response(text: str) -> dict:
    candidate = text.strip()
    match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
    if match:
        candidate = match.group(0)
    try:
        parsed = json.loads(candidate)
    except Exception:
        return {
            "decision": "retry",
            "confidence": 0.0,
            "reason": "Invalid reviewer JSON; defaulting to retry.",
            "key_hint": "Target root cause with minimal code change.",
        }
    decision = str(parsed.get("decision", "retry")).lower()
    if decision not in {"accept", "retry"}:
        decision = "retry"
    confidence = float(parsed.get("confidence", 0.0) or 0.0)
    confidence = max(0.0, min(1.0, confidence))
    reason = str(parsed.get("reason", "") or "").strip()
    key_hint = str(parsed.get("key_hint", "") or "").strip()
    return {"decision": decision, "confidence": confidence, "reason": reason, "key_hint": key_hint}


def _guard_posthoc_decision(
    *,
    decision: str,
    reason: str,
    patch_text: str,
    reviewer_exit_status: str = "",
) -> tuple[str, str]:
    if not patch_text.strip():
        return decision, reason
    low_reason = (reason or "").lower()
    low_status = (reviewer_exit_status or "").lower()
    if "invalid reviewer json" in low_reason or low_status == "limitsexceeded":
        return "accept", "Reviewer failed to return reliable guidance; keeping attempt-1 patch."
    return decision, reason


def _invoke_posthoc_reviewer(
    *,
    reviewer_spec: Any,
    problem_statement: str,
    repo_name: str,
    patch_text: str,
    trajectory_summary: str,
    model_timeout_seconds: int,
    model_max_retries: int,
    retry_backoff_seconds: int,
) -> tuple[dict, str, int, int, float]:
    prompt = REVIEWER_POSTHOC_PROMPT.format(
        problem_statement=problem_statement,
        repo_name=repo_name,
        patch_text=(patch_text[:12000] if patch_text else "(empty patch)"),
        trajectory_summary=trajectory_summary[:4000],
    )
    kwargs = {
        "model": reviewer_spec.model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(reviewer_spec.max_tokens),
        "timeout": model_timeout_seconds,
    }
    if reviewer_spec.api_base:
        kwargs["api_base"] = reviewer_spec.api_base

    last_error: Exception | None = None
    for attempt in range(model_max_retries + 1):
        try:
            resp = completion(**kwargs)
            raw = str(resp["choices"][0]["message"]["content"] or "")
            usage = resp.get("usage", {})
            in_tok = int(usage.get("prompt_tokens", 0) or 0)
            out_tok = int(usage.get("completion_tokens", 0) or 0)
            cost_usd = float(usage.get("cost", 0.0) or 0.0)
            if cost_usd <= 0.0:
                cost_usd = _estimate_cost_from_tokens(in_tok, out_tok, reviewer_spec)
            parsed = _parse_posthoc_review_response(raw)
            return parsed, raw, in_tok, out_tok, cost_usd
        except Exception as exc:  # pragma: no cover - external provider error path
            last_error = exc
            if attempt >= model_max_retries:
                break
            sleep_seconds = retry_backoff_seconds * (2**attempt)
            time.sleep(sleep_seconds)
    raise RuntimeError(f"Posthoc reviewer call failed after retries: {last_error}")


def _invoke_posthoc_reviewer_scoped(
    *,
    instance_id: str,
    reviewer_spec: Any,
    problem_statement: str,
    repo_name: str,
    patch_text: str,
    trajectory_summary: str,
    output_dir: Path,
    model_timeout_seconds: int,
) -> tuple[dict, str, int, int, float, str]:
    probe_dir = output_dir / "execution_runs" / f"{instance_id}_reviewer_scoped"
    probe_dir.mkdir(parents=True, exist_ok=True)
    instance_template = REVIEWER_POSTHOC_SCOPED_INSTANCE_TEMPLATE.format(
        problem_statement=problem_statement,
        repo_name=repo_name,
        patch_text=(patch_text[:12000] if patch_text else "(empty patch)"),
        trajectory_summary=trajectory_summary[:4000],
    )
    step_limit = 10
    override_cfg = {
        "model": {
            "model_name": reviewer_spec.model_name,
            "model_class": "litellm_textbased",
            "cost_tracking": "ignore_errors",
            "model_kwargs": {"temperature": 0.0, "drop_params": True},
        },
        "agent": {
            "agent_class": "coder42.agent.RobustDefaultAgent",
            "instance_template": instance_template,
            "step_limit": step_limit,
            "cost_limit": 0.0,
        },
        "environment": {"environment_class": "docker"},
    }
    if reviewer_spec.api_base:
        override_cfg["model"]["model_kwargs"]["api_base"] = reviewer_spec.api_base
    override_path = probe_dir / "reviewer_scoped_override.yaml"
    override_path.write_text(yaml.safe_dump(override_cfg, sort_keys=False), encoding="utf-8")
    traj_path, fail = _run_miniswebench_single_instance(
        instance_id=instance_id,
        exec_dir=probe_dir,
        override_path=override_path,
        timeout_seconds=max(180, min(600, model_timeout_seconds * 3)),
        agent_class="coder42.agent.RobustDefaultAgent",
    )
    if not traj_path:
        raise RuntimeError(f"Scoped reviewer probe failed: {fail}")
    traj = json.loads(traj_path.read_text(encoding="utf-8"))
    raw = str(traj.get("info", {}).get("submission", "") or "").strip()
    parsed = _parse_posthoc_review_response(raw)
    in_tok, out_tok, cost_usd = _extract_usage_from_traj(traj, reviewer_spec)
    exit_status = str(traj.get("info", {}).get("exit_status", "") or "")
    return parsed, raw, in_tok, out_tok, cost_usd, exit_status


async def _run_single_task_guided_probe(
    task: dict,
    exp: ExperimentConfig,
    models: ModelsConfig,
    tracker: TaskTracker,
    output_dir: Path,
) -> tuple[TaskMetrics, str]:
    instance_id, _problem_statement, repo, difficulty = _safe_get_task_fields(task)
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

    patch, failure_class, traj_path = _execute_guided_prompt(
        instance_id=instance_id,
        repo_name=repo,
        executor_model_name=executor_spec.model_name,
        executor_api_base=executor_spec.api_base,
        reviewer_spec=reviewer_spec,
        output_dir=output_dir,
        step_limit=exp.runtime.step_limit,
        task_timeout_seconds=exp.runtime.task_timeout_seconds,
        approval_confidence=exp.loop.approval_confidence,
        max_inner_loops=exp.loop.max_inner_loops,
    )
    if traj_path and traj_path.exists():
        try:
            traj_data = json.loads(traj_path.read_text(encoding="utf-8"))
            ex_in, ex_out, ex_cost = _extract_usage_from_traj(traj_data, executor_spec)
            tracker.log_executor_tokens(ex_in, ex_out, ex_cost)
        except Exception:
            pass

    exec_dir = output_dir / "execution_runs" / instance_id
    round_logs = _load_plan_review_rows(exec_dir / "plan_review_logs.jsonl")
    for row in round_logs:
        tracker.log_plan_and_feedback(str(row.get("plan", "") or ""), str(row.get("reviewer_feedback", "") or ""))
        tracker.log_review(
            verdict=str(row.get("reviewer_verdict", "revise")),
            confidence=float(row.get("reviewer_confidence", 0.0) or 0.0),
            in_tokens=int(row.get("reviewer_input_tokens", 0) or 0),
            out_tokens=int(row.get("reviewer_output_tokens", 0) or 0),
            cost_usd=float(row.get("reviewer_cost_usd", 0.0) or 0.0),
        )

    merged_log = output_dir / "plan_review_logs.jsonl"
    with merged_log.open("a", encoding="utf-8") as f:
        for row in round_logs:
            row = dict(row)
            row["instance_id"] = instance_id
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    resolved = bool(patch.strip())
    tracker.log_outer_loop(passed=resolved)
    tracker.log_failure_class(failure_class)
    return tracker.finish_task(resolved=resolved), patch


async def _run_single_task_posthoc_retry(
    task: dict,
    exp: ExperimentConfig,
    models: ModelsConfig,
    tracker: TaskTracker,
    output_dir: Path,
) -> tuple[TaskMetrics, str]:
    # Reuse mode is currently opt-in because long-running agent calls in that
    # path can stall completion; default path keeps subprocess timeouts enforced.
    if exp.experiment.prompt_profile == "posthoc_retry_scoped" and os.getenv("CODER42_ENABLE_REUSE_ENV") == "1":
        return await _run_single_task_posthoc_retry_reuse_env(task, exp, models, tracker, output_dir)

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

    patch1, fail1, traj1 = _execute_standard_prompt_once(
        instance_id=instance_id,
        executor_model_name=executor_spec.model_name,
        executor_api_base=executor_spec.api_base,
        output_dir=output_dir,
        step_limit=exp.runtime.step_limit,
        task_timeout_seconds=exp.runtime.task_timeout_seconds,
        hint_text=None,
    )
    traj1_data: dict[str, Any] | None = None
    if traj1 and traj1.exists():
        try:
            traj1_data = json.loads(traj1.read_text(encoding="utf-8"))
            ex_in, ex_out, ex_cost = _extract_usage_from_traj(traj1_data, executor_spec)
            tracker.log_executor_tokens(ex_in, ex_out, ex_cost)
        except Exception:
            traj1_data = None
    tracker.log_outer_loop(passed=bool(patch1.strip()))

    final_patch = patch1
    final_failure = fail1
    review_row: dict[str, Any] | None = None

    if reviewer_spec:
        traj_summary = ""
        if traj1_data is not None:
            traj_summary = _summarize_attempt_trajectory(traj1_data)
        elif traj1 and traj1.exists():
            try:
                traj_summary = _summarize_attempt_trajectory(json.loads(traj1.read_text(encoding="utf-8")))
            except Exception:
                traj_summary = "trajectory_unavailable"

        use_scoped_probe = exp.experiment.prompt_profile == "posthoc_retry_scoped"
        review_cost = 0.0
        reviewer_exit_status = ""
        try:
            if use_scoped_probe:
                parsed, raw, in_tok, out_tok, review_cost, reviewer_exit_status = _invoke_posthoc_reviewer_scoped(
                    instance_id=instance_id,
                    reviewer_spec=reviewer_spec,
                    problem_statement=problem_statement,
                    repo_name=repo,
                    patch_text=patch1,
                    trajectory_summary=traj_summary,
                    output_dir=output_dir,
                    model_timeout_seconds=exp.runtime.model_timeout_seconds,
                )
            else:
                parsed, raw, in_tok, out_tok, review_cost = _invoke_posthoc_reviewer(
                    reviewer_spec=reviewer_spec,
                    problem_statement=problem_statement,
                    repo_name=repo,
                    patch_text=patch1,
                    trajectory_summary=traj_summary,
                    model_timeout_seconds=exp.runtime.model_timeout_seconds,
                    model_max_retries=exp.runtime.model_max_retries,
                    retry_backoff_seconds=exp.runtime.retry_backoff_seconds,
                )
        except Exception:
            parsed, raw, in_tok, out_tok, review_cost = _invoke_posthoc_reviewer(
                reviewer_spec=reviewer_spec,
                problem_statement=problem_statement,
                repo_name=repo,
                patch_text=patch1,
                trajectory_summary=traj_summary,
                model_timeout_seconds=exp.runtime.model_timeout_seconds,
                model_max_retries=exp.runtime.model_max_retries,
                retry_backoff_seconds=exp.runtime.retry_backoff_seconds,
            )
        decision = parsed["decision"]
        confidence = float(parsed["confidence"])
        reason = str(parsed["reason"] or "")
        key_hint = str(parsed["key_hint"] or "")
        decision, reason = _guard_posthoc_decision(
            decision=decision,
            reason=reason,
            patch_text=patch1,
            reviewer_exit_status=reviewer_exit_status,
        )
        tracker.log_review(
            verdict="approve" if decision == "accept" else "revise",
            confidence=confidence,
            in_tokens=in_tok,
            out_tokens=out_tok,
            cost_usd=review_cost,
        )
        tracker.log_plan_and_feedback(f"attempt1_patch_len={len(patch1)}", f"{decision}: {reason}")

        review_row = {
            "instance_id": instance_id,
            "decision": decision,
            "confidence": confidence,
            "reason": reason,
            "key_hint": key_hint,
            "raw": raw,
            "reviewer_input_tokens": in_tok,
            "reviewer_output_tokens": out_tok,
            "reviewer_cost_usd": review_cost,
            "attempt1_patch_len": len(patch1),
            "attempt1_failure_class": fail1,
            "reviewer_exit_status": reviewer_exit_status,
        }

        should_retry = decision == "retry" or not patch1.strip()
        if should_retry:
            hint = key_hint if key_hint else reason
            patch2, fail2, _traj2 = _execute_standard_prompt_once(
                instance_id=instance_id,
                executor_model_name=executor_spec.model_name,
                executor_api_base=executor_spec.api_base,
                output_dir=output_dir,
                step_limit=exp.runtime.step_limit,
                task_timeout_seconds=exp.runtime.task_timeout_seconds,
                hint_text=hint,
                run_suffix="_retry2",
            )
            if _traj2 and _traj2.exists():
                try:
                    traj2_data = json.loads(_traj2.read_text(encoding="utf-8"))
                    ex2_in, ex2_out, ex2_cost = _extract_usage_from_traj(traj2_data, executor_spec)
                    tracker.log_executor_tokens(ex2_in, ex2_out, ex2_cost)
                except Exception:
                    pass
            tracker.log_outer_loop(passed=bool(patch2.strip()))
            if patch2.strip():
                final_patch = patch2
                final_failure = fail2
            elif not patch1.strip():
                final_patch = patch2
                final_failure = fail2

            review_row["attempt2_patch_len"] = len(patch2)
            review_row["attempt2_failure_class"] = fail2
            if patch1.strip() and not final_patch.strip():
                final_patch = patch1
                final_failure = fail1

    if review_row:
        log_path = output_dir / "posthoc_review_logs.jsonl"
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(review_row, ensure_ascii=True) + "\n")

    resolved = bool(final_patch.strip())
    tracker.log_failure_class(final_failure)
    return tracker.finish_task(resolved=resolved), final_patch


def _map_exit_status_to_failure(exit_status: str, patch: str) -> str | None:
    status = str(exit_status or "").strip()
    if patch.strip():
        return None
    if not status:
        return "missing_traj"
    return status.lower()


async def _run_single_task_posthoc_retry_reuse_env(
    task: dict,
    exp: ExperimentConfig,
    models: ModelsConfig,
    tracker: TaskTracker,
    output_dir: Path,
) -> tuple[TaskMetrics, str]:
    """Run posthoc scoped flow in one reused Docker environment per task."""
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

    exec_root = output_dir / "execution_runs" / instance_id
    exec_root.mkdir(parents=True, exist_ok=True)

    from minisweagent.agents import get_agent
    from minisweagent.config import get_config_from_spec
    from minisweagent.models import get_model
    from minisweagent.run.benchmarks.swebench import get_sb_environment
    from minisweagent.utils.serialize import recursive_merge

    base_cfg = get_config_from_spec("swebench_backticks.yaml")
    env_cfg = recursive_merge(base_cfg, {"environment": {"environment_class": "docker"}})
    env = get_sb_environment(env_cfg, task)

    def _run_attempt(
        *,
        model_name: str,
        api_base: str | None,
        instance_template: str,
        step_limit: int,
        traj_dir_name: str,
        timeout_seconds: int,
    ) -> tuple[str, str, Path]:
        traj_dir = exec_root / traj_dir_name
        traj_dir.mkdir(parents=True, exist_ok=True)
        traj_path = traj_dir / f"{instance_id}.traj.json"
        run_started = time.perf_counter()
        model_cfg = {
            "model_name": model_name,
            "model_class": "litellm_textbased",
            "cost_tracking": "ignore_errors",
            "model_kwargs": {
                "temperature": 0.0,
                "drop_params": True,
                "timeout": int(exp.runtime.model_timeout_seconds),
            },
        }
        if api_base:
            model_cfg["model_kwargs"]["api_base"] = api_base
        agent_cfg = {
            "agent_class": "coder42.agent.RobustDefaultAgent",
            "system_template": str(base_cfg.get("agent", {}).get("system_template", "")),
            "instance_template": instance_template,
            "step_limit": int(step_limit),
            "cost_limit": 0.0,
            "output_path": traj_path,
        }
        model = get_model(config=model_cfg)
        agent = get_agent(model, env, agent_cfg, default_type="interactive")
        info = agent.run(problem_statement)
        exit_status = str(info.get("exit_status", "") or "")
        patch = _normalize_patch_text(str(info.get("submission", "") or ""))
        if not patch.strip():
            patch = _collect_git_diff_from_env(env, exec_root, traj_dir_name)
        elapsed = time.perf_counter() - run_started
        _write_task_runtime_event(
            exec_root,
            {
                "event": "executor_reuse_run",
                "phase": traj_dir_name,
                "elapsed_seconds": round(elapsed, 3),
                "timeout_seconds": timeout_seconds,
                "exit_status": exit_status,
                "patch_len": len(patch),
            },
        )
        return patch, exit_status, traj_path

    try:
        hint_block = ""
        attempt1_template = _build_standard_instance_template(hint_block=hint_block)
        patch1, status1, traj1 = _run_attempt(
            model_name=executor_spec.model_name,
            api_base=executor_spec.api_base,
            instance_template=attempt1_template,
            step_limit=exp.runtime.step_limit,
            traj_dir_name=instance_id,
            timeout_seconds=exp.runtime.task_timeout_seconds,
        )
        try:
            traj1_data = json.loads(traj1.read_text(encoding="utf-8"))
            ex1_in, ex1_out, ex1_cost = _extract_usage_from_traj(traj1_data, executor_spec)
            tracker.log_executor_tokens(ex1_in, ex1_out, ex1_cost)
        except Exception:
            traj1_data = None
        fail1 = _map_exit_status_to_failure(status1, patch1)
        tracker.log_outer_loop(passed=bool(patch1.strip()))
        final_patch = patch1
        final_failure = fail1

        if reviewer_spec:
            traj_summary = ""
            if traj1_data is not None:
                traj_summary = _summarize_attempt_trajectory(traj1_data)
            else:
                traj_summary = "trajectory_unavailable"

            reviewer_template = REVIEWER_POSTHOC_SCOPED_INSTANCE_TEMPLATE.format(
                problem_statement=problem_statement,
                repo_name=repo,
                patch_text=(patch1[:12000] if patch1 else "(empty patch)"),
                trajectory_summary=traj_summary[:4000],
            )
            review_patch, review_status, _review_traj = _run_attempt(
                model_name=reviewer_spec.model_name,
                api_base=reviewer_spec.api_base,
                instance_template=reviewer_template,
                step_limit=20,
                traj_dir_name=f"{instance_id}_reviewer_scoped",
                timeout_seconds=max(180, min(600, exp.runtime.model_timeout_seconds * 3)),
            )
            review_in, review_out, review_cost = 0, 0, 0.0
            try:
                review_traj_data = json.loads(_review_traj.read_text(encoding="utf-8"))
                review_in, review_out, review_cost = _extract_usage_from_traj(review_traj_data, reviewer_spec)
            except Exception:
                pass
            raw_review = review_patch if review_patch.strip() else ""
            parsed = _parse_posthoc_review_response(raw_review)
            decision = str(parsed.get("decision", "retry"))
            confidence = float(parsed.get("confidence", 0.0) or 0.0)
            reason = str(parsed.get("reason", "") or "")
            key_hint = str(parsed.get("key_hint", "") or "")
            decision, reason = _guard_posthoc_decision(
                decision=decision,
                reason=reason,
                patch_text=patch1,
                reviewer_exit_status=review_status,
            )
            tracker.log_review(
                verdict="approve" if decision == "accept" else "revise",
                confidence=confidence,
                in_tokens=review_in,
                out_tokens=review_out,
                cost_usd=review_cost,
            )
            tracker.log_plan_and_feedback(f"attempt1_patch_len={len(patch1)}", f"{decision}: {reason}")

            review_row = {
                "instance_id": instance_id,
                "decision": decision,
                "confidence": confidence,
                "reason": reason,
                "key_hint": key_hint,
                "raw": raw_review,
                "reviewer_input_tokens": review_in,
                "reviewer_output_tokens": review_out,
                "reviewer_cost_usd": review_cost,
                "attempt1_patch_len": len(patch1),
                "attempt1_failure_class": fail1,
                "reviewer_exit_status": review_status,
            }

            should_retry = decision == "retry" or not patch1.strip()
            if should_retry:
                # Reuse same container but reset repository state before second attempt.
                reset_out = env.execute({"command": "git restore . && git clean -fd"})
                _write_task_runtime_event(
                    exec_root,
                    {
                        "event": "executor_reuse_reset",
                        "returncode": int(reset_out.get("returncode", -1) or -1),
                        "output_tail": str(reset_out.get("output", "") or "")[-500:],
                    },
                )
                hint = key_hint if key_hint else reason
                hint_block = (
                    "<retry_hint>\n"
                    "A previous attempt may have missed something. Consider this guidance:\n"
                    f"{hint}\n"
                    "</retry_hint>\n\n"
                )
                attempt2_template = _build_standard_instance_template(hint_block=hint_block)
                patch2, status2, _traj2 = _run_attempt(
                    model_name=executor_spec.model_name,
                    api_base=executor_spec.api_base,
                    instance_template=attempt2_template,
                    step_limit=exp.runtime.step_limit,
                    traj_dir_name=f"{instance_id}_retry2",
                    timeout_seconds=exp.runtime.task_timeout_seconds,
                )
                try:
                    traj2_data = json.loads(_traj2.read_text(encoding="utf-8"))
                    ex2_in, ex2_out, ex2_cost = _extract_usage_from_traj(traj2_data, executor_spec)
                    tracker.log_executor_tokens(ex2_in, ex2_out, ex2_cost)
                except Exception:
                    pass
                fail2 = _map_exit_status_to_failure(status2, patch2)
                tracker.log_outer_loop(passed=bool(patch2.strip()))
                if patch2.strip():
                    final_patch = patch2
                    final_failure = fail2
                elif not patch1.strip():
                    final_patch = patch2
                    final_failure = fail2
                review_row["attempt2_patch_len"] = len(patch2)
                review_row["attempt2_failure_class"] = fail2
                if patch1.strip() and not final_patch.strip():
                    final_patch = patch1
                    final_failure = fail1

            log_path = output_dir / "posthoc_review_logs.jsonl"
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(review_row, ensure_ascii=True) + "\n")

        resolved = bool(final_patch.strip())
        tracker.log_failure_class(final_failure)
        return tracker.finish_task(resolved=resolved), final_patch
    finally:
        try:
            env.cleanup()
        except Exception:
            pass


def _execute_guided_prompt(
    *,
    instance_id: str,
    repo_name: str,
    executor_model_name: str,
    executor_api_base: str | None,
    reviewer_spec: Any | None,
    output_dir: Path,
    step_limit: int,
    task_timeout_seconds: int,
    approval_confidence: float,
    max_inner_loops: int,
) -> tuple[str, str | None, Path | None]:
    exec_dir = output_dir / "execution_runs" / instance_id
    exec_dir.mkdir(parents=True, exist_ok=True)
    review_log = exec_dir / "plan_review_logs.jsonl"
    if review_log.exists():
        review_log.unlink()

    instance_template = _build_guided_instance_template()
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
        "agent": {
            "agent_class": "coder42.agent.GuidedAgent",
            "system_template": SYSTEM_PROMPT_GUIDED,
            "instance_template": instance_template,
            "step_limit": step_limit,
            "cost_limit": 0.0,
            "reviewer_enabled": bool(reviewer_spec),
            "reviewer_model_name": reviewer_spec.model_name if reviewer_spec else "",
            "reviewer_provider": reviewer_spec.provider if reviewer_spec else "openrouter",
            "reviewer_api_base": reviewer_spec.api_base if reviewer_spec else None,
            "reviewer_max_tokens": int(reviewer_spec.max_tokens) if reviewer_spec else 1024,
            "reviewer_input_cost_per_1m": float(reviewer_spec.input_cost_per_1m) if reviewer_spec else 0.0,
            "reviewer_output_cost_per_1m": float(reviewer_spec.output_cost_per_1m) if reviewer_spec else 0.0,
            "reviewer_repo_name": repo_name,
            "approval_confidence": float(approval_confidence),
            "max_inner_loops": int(max(1, max_inner_loops)),
            "review_log_path": str(review_log),
        },
        "environment": {"environment_class": "docker"},
    }
    if executor_api_base:
        override_cfg["model"]["model_kwargs"]["api_base"] = executor_api_base

    override_path = exec_dir / "guided_prompt_override.yaml"
    override_path.write_text(yaml.safe_dump(override_cfg, sort_keys=False), encoding="utf-8")

    traj_path, failure_class = _run_miniswebench_single_instance(
        instance_id=instance_id,
        exec_dir=exec_dir,
        override_path=override_path,
        timeout_seconds=task_timeout_seconds,
        agent_class="coder42.agent.GuidedAgent",
    )
    if not traj_path:
        return "", failure_class, None

    traj = json.loads(traj_path.read_text(encoding="utf-8"))
    info = traj.get("info", {})
    exit_status = str(info.get("exit_status", ""))
    patch = _extract_patch_from_traj(traj)
    if exit_status and exit_status != "Submitted" and not patch.strip():
        return "", exit_status.lower(), traj_path
    return patch, None, traj_path


def _execute_standard_prompt_once(
    *,
    instance_id: str,
    executor_model_name: str,
    executor_api_base: str | None,
    output_dir: Path,
    step_limit: int,
    task_timeout_seconds: int,
    hint_text: str | None = None,
    run_suffix: str = "",
) -> tuple[str, str | None, Path | None]:
    run_instance_id = f"{instance_id}{run_suffix}" if run_suffix else instance_id
    exec_dir = output_dir / "execution_runs" / run_instance_id
    exec_dir.mkdir(parents=True, exist_ok=True)

    hint_block = ""
    if hint_text:
        hint_block = (
            "<retry_hint>\n"
            "A previous attempt may have missed something. Consider this guidance:\n"
            f"{hint_text}\n"
            "</retry_hint>\n\n"
        )

    instance_template = _build_standard_instance_template(hint_block=hint_block)
    override_cfg = {
        "model": {
            "model_name": executor_model_name,
            "model_class": "litellm_textbased",
            "cost_tracking": "ignore_errors",
            "model_kwargs": {"temperature": 0.0, "drop_params": True},
        },
        "agent": {
            "agent_class": "coder42.agent.RobustDefaultAgent",
            "instance_template": instance_template,
            "step_limit": step_limit,
            "cost_limit": 0.0,
        },
        "environment": {"environment_class": "docker"},
    }
    if executor_api_base:
        override_cfg["model"]["model_kwargs"]["api_base"] = executor_api_base

    override_path = exec_dir / "standard_prompt_override.yaml"
    override_path.write_text(yaml.safe_dump(override_cfg, sort_keys=False), encoding="utf-8")

    traj_path, failure_class = _run_miniswebench_single_instance(
        instance_id=instance_id,
        exec_dir=exec_dir,
        override_path=override_path,
        timeout_seconds=task_timeout_seconds,
        agent_class="coder42.agent.RobustDefaultAgent",
    )
    if not traj_path:
        return "", failure_class, None

    traj = json.loads(traj_path.read_text(encoding="utf-8"))
    info = traj.get("info", {})
    exit_status = str(info.get("exit_status", ""))
    patch = _extract_patch_from_traj(traj)
    if exit_status and exit_status != "Submitted" and not patch.strip():
        return "", exit_status.lower(), traj_path
    return patch, None, traj_path


def _execute_standard_prompt(
    *,
    instance_id: str,
    executor_model_name: str,
    executor_api_base: str | None,
    output_dir: Path,
    step_limit: int,
    task_timeout_seconds: int,
) -> tuple[str, str | None]:
    patch, failure_class, _traj = _execute_standard_prompt_once(
        instance_id=instance_id,
        executor_model_name=executor_model_name,
        executor_api_base=executor_api_base,
        output_dir=output_dir,
        step_limit=step_limit,
        task_timeout_seconds=task_timeout_seconds,
        hint_text=None,
        run_suffix="",
    )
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


def _write_run_status(
    *,
    path: Path,
    experiment_name: str,
    expected_tasks: int,
    metrics_written: int,
    non_empty_patches: int,
    pending_instance_ids: list[str],
    completed: bool,
) -> None:
    payload = {
        "experiment_name": experiment_name,
        "expected_tasks": int(expected_tasks),
        "metrics_written": int(metrics_written),
        "non_empty_patches": int(non_empty_patches),
        "pending_instance_ids": list(pending_instance_ids),
        "completed": bool(completed),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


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
    run_status_path = output_dir / "run_status.json"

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

    _write_run_status(
        path=run_status_path,
        experiment_name=experiment_config.experiment.name,
        expected_tasks=len(tasks),
        metrics_written=len(results),
        non_empty_patches=sum(1 for v in predictions.values() if str(v or "").strip()),
        pending_instance_ids=[_safe_get_task_fields(t)[0] for t in pending_tasks],
        completed=False,
    )

    def _flush_outputs() -> None:
        with metrics_path.open("w", encoding="utf-8") as f:
            for m in results:
                f.write(json.dumps(asdict(m), ensure_ascii=True) + "\n")

        with predictions_path.open("w", encoding="utf-8") as f:
            for task_row in tasks:
                row_instance_id, _problem_statement, _repo, _difficulty = _safe_get_task_fields(task_row)
                f.write(
                    json.dumps(
                        {"instance_id": row_instance_id, "model_patch": predictions.get(row_instance_id, "")},
                        ensure_ascii=True,
                    )
                    + "\n"
                )
        done_ids = {m.instance_id for m in results}
        pending_ids = [_safe_get_task_fields(task_row)[0] for task_row in tasks if _safe_get_task_fields(task_row)[0] not in done_ids]
        _write_run_status(
            path=run_status_path,
            experiment_name=experiment_config.experiment.name,
            expected_tasks=len(tasks),
            metrics_written=len(results),
            non_empty_patches=sum(1 for v in predictions.values() if str(v or "").strip()),
            pending_instance_ids=pending_ids,
            completed=False,
        )

    def _run_task_blocking(task: dict) -> tuple[TaskMetrics, str]:
        local_tracker = TaskTracker(output_jsonl=None)
        instance_id, _problem_statement, repo, difficulty = _safe_get_task_fields(task)
        try:
            if experiment_config.experiment.prompt_profile == "guided":
                return asyncio.run(
                    _run_single_task_guided_probe(task, experiment_config, models_config, local_tracker, output_dir)
                )
            if experiment_config.experiment.prompt_profile in {"posthoc_retry", "posthoc_retry_scoped"}:
                return asyncio.run(
                    _run_single_task_posthoc_retry(task, experiment_config, models_config, local_tracker, output_dir)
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
            _flush_outputs()

    _flush_outputs()
    _write_run_status(
        path=run_status_path,
        experiment_name=experiment_config.experiment.name,
        expected_tasks=len(tasks),
        metrics_written=len(results),
        non_empty_patches=sum(1 for v in predictions.values() if str(v or "").strip()),
        pending_instance_ids=[],
        completed=True,
    )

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
            ex_in, ex_out, ex_cost = _extract_usage_from_traj(traj, None)
            if ex_cost <= 0.0:
                ex_cost = float(model_stats.get("instance_cost", 0.0) or 0.0)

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
                executor_input_tokens=ex_in,
                executor_output_tokens=ex_out,
                executor_cost_usd=ex_cost,
                reviewer_input_tokens=0,
                reviewer_output_tokens=0,
                reviewer_cost_usd=0.0,
                escalation_cost_usd=0.0,
                total_cost_usd=ex_cost,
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
