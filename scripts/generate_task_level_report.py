"""Generate task-level runtime and cost reports from experiment outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _safe_float(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return 0.0


def _safe_int(v: Any) -> int:
    try:
        return int(v)
    except Exception:
        return 0


def _discover_metric_files(run_root: Path) -> list[tuple[str, Path]]:
    metric_files: list[tuple[str, Path]] = []
    for p in sorted(run_root.glob("*/metrics.jsonl")):
        config_name = p.parent.name
        metric_files.append((config_name, p))
    return metric_files


def _build_task_rows(run_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for config_name, metrics_path in _discover_metric_files(run_root):
        for m in _load_jsonl(metrics_path):
            rows.append(
                {
                    "config": config_name,
                    "instance_id": m.get("instance_id", ""),
                    "repo": m.get("repo", ""),
                    "resolved": bool(m.get("resolved", False)),
                    "failure_class": m.get("failure_class"),
                    "wall_time_seconds": _safe_float(m.get("wall_time_seconds")),
                    "executor_model": m.get("executor_model", ""),
                    "executor_input_tokens": _safe_int(m.get("executor_input_tokens")),
                    "executor_output_tokens": _safe_int(m.get("executor_output_tokens")),
                    "executor_cost_usd": _safe_float(m.get("executor_cost_usd")),
                    "reviewer_model": m.get("reviewer_model", ""),
                    "reviewer_input_tokens": _safe_int(m.get("reviewer_input_tokens")),
                    "reviewer_output_tokens": _safe_int(m.get("reviewer_output_tokens")),
                    "reviewer_cost_usd": _safe_float(m.get("reviewer_cost_usd")),
                    "total_cost_usd": _safe_float(m.get("total_cost_usd")),
                }
            )
    return rows


def _write_csv(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output_csv.write_text("", encoding="utf-8")
        return
    fieldnames = [
        "config",
        "instance_id",
        "repo",
        "resolved",
        "failure_class",
        "wall_time_seconds",
        "executor_model",
        "executor_input_tokens",
        "executor_output_tokens",
        "executor_cost_usd",
        "reviewer_model",
        "reviewer_input_tokens",
        "reviewer_output_tokens",
        "reviewer_cost_usd",
        "total_cost_usd",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _group_rollup(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for r in rows:
        cfg = str(r.get("config", ""))
        bucket = grouped.setdefault(
            cfg,
            {
                "config": cfg,
                "tasks": 0,
                "resolved": 0,
                "avg_wall_time_seconds": 0.0,
                "avg_executor_cost_usd": 0.0,
                "avg_reviewer_cost_usd": 0.0,
                "avg_total_cost_usd": 0.0,
                "executor_input_tokens_total": 0,
                "executor_output_tokens_total": 0,
                "reviewer_input_tokens_total": 0,
                "reviewer_output_tokens_total": 0,
            },
        )
        bucket["tasks"] += 1
        bucket["resolved"] += 1 if r.get("resolved") else 0
        bucket["avg_wall_time_seconds"] += _safe_float(r.get("wall_time_seconds"))
        bucket["avg_executor_cost_usd"] += _safe_float(r.get("executor_cost_usd"))
        bucket["avg_reviewer_cost_usd"] += _safe_float(r.get("reviewer_cost_usd"))
        bucket["avg_total_cost_usd"] += _safe_float(r.get("total_cost_usd"))
        bucket["executor_input_tokens_total"] += _safe_int(r.get("executor_input_tokens"))
        bucket["executor_output_tokens_total"] += _safe_int(r.get("executor_output_tokens"))
        bucket["reviewer_input_tokens_total"] += _safe_int(r.get("reviewer_input_tokens"))
        bucket["reviewer_output_tokens_total"] += _safe_int(r.get("reviewer_output_tokens"))

    out = []
    for cfg, b in sorted(grouped.items()):
        n = max(1, int(b["tasks"]))
        out.append(
            {
                "config": cfg,
                "tasks": b["tasks"],
                "resolved": b["resolved"],
                "resolved_rate_pct": round((b["resolved"] / n) * 100.0, 2),
                "avg_wall_time_seconds": round(b["avg_wall_time_seconds"] / n, 3),
                "avg_executor_cost_usd": round(b["avg_executor_cost_usd"] / n, 6),
                "avg_reviewer_cost_usd": round(b["avg_reviewer_cost_usd"] / n, 6),
                "avg_total_cost_usd": round(b["avg_total_cost_usd"] / n, 6),
                "executor_input_tokens_total": b["executor_input_tokens_total"],
                "executor_output_tokens_total": b["executor_output_tokens_total"],
                "reviewer_input_tokens_total": b["reviewer_input_tokens_total"],
                "reviewer_output_tokens_total": b["reviewer_output_tokens_total"],
            }
        )
    return out


def _write_rollup_csv(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "config",
        "tasks",
        "resolved",
        "resolved_rate_pct",
        "avg_wall_time_seconds",
        "avg_executor_cost_usd",
        "avg_reviewer_cost_usd",
        "avg_total_cost_usd",
        "executor_input_tokens_total",
        "executor_output_tokens_total",
        "reviewer_input_tokens_total",
        "reviewer_output_tokens_total",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_markdown(rollup_rows: list[dict[str, Any]], output_md: Path) -> None:
    lines = ["# Task-Level Report", "", "## Config Rollup", ""]
    if not rollup_rows:
        lines.append("No metrics rows found.")
    else:
        header = (
            "| config | tasks | resolved | resolved % | avg sec/task | avg exec $ | "
            "avg review $ | avg total $ |"
        )
        sep = "|---|---:|---:|---:|---:|---:|---:|---:|"
        lines.extend([header, sep])
        for r in rollup_rows:
            lines.append(
                "| {config} | {tasks} | {resolved} | {resolved_rate_pct:.2f} | "
                "{avg_wall_time_seconds:.3f} | {avg_executor_cost_usd:.6f} | "
                "{avg_reviewer_cost_usd:.6f} | {avg_total_cost_usd:.6f} |".format(**r)
            )

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate task-level cost/time report")
    parser.add_argument("--run-root", required=True, help="Experiment root containing per-config run dirs")
    parser.add_argument("--out", default=None, help="Output directory (defaults to run root)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    out_dir = Path(args.out) if args.out else run_root

    task_rows = _build_task_rows(run_root)
    rollup_rows = _group_rollup(task_rows)

    _write_csv(task_rows, out_dir / "task_report.csv")
    _write_rollup_csv(rollup_rows, out_dir / "config_rollup.csv")
    _write_markdown(rollup_rows, out_dir / "task_report.md")

    print(f"Wrote {len(task_rows)} task rows to {out_dir / 'task_report.csv'}")


if __name__ == "__main__":
    main()
