"""Reporting utilities for swe-ensemble-experiments."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd

from coder42.tracker import TaskMetrics


def metrics_to_dataframe(metrics: list[TaskMetrics]) -> pd.DataFrame:
    rows = [asdict(m) for m in metrics]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def generate_summary_csv(metrics: list[TaskMetrics], output_path: Path) -> pd.DataFrame:
    df = metrics_to_dataframe(metrics)
    if df.empty:
        summary = pd.DataFrame(
            columns=[
                "config",
                "resolved",
                "total",
                "pct_resolved",
                "avg_cost",
                "median_cost",
                "avg_inner_loops",
                "escalation_rate",
                "avg_wall_time",
            ]
        )
    else:
        grouped = df.groupby("experiment_config", dropna=False)
        summary = grouped.agg(
            resolved=("resolved", "sum"),
            total=("instance_id", "count"),
            avg_cost=("total_cost_usd", "mean"),
            median_cost=("total_cost_usd", "median"),
            avg_inner_loops=("inner_loops", "mean"),
            escalation_rate=("escalated", "mean"),
            avg_wall_time=("wall_time_seconds", "mean"),
        ).reset_index()
        summary["pct_resolved"] = (summary["resolved"] / summary["total"] * 100.0).round(2)
        summary = summary.rename(columns={"experiment_config": "config"})
        summary = summary[
            [
                "config",
                "resolved",
                "total",
                "pct_resolved",
                "avg_cost",
                "median_cost",
                "avg_inner_loops",
                "escalation_rate",
                "avg_wall_time",
            ]
        ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)
    return summary


def generate_pareto_chart(summary_df: pd.DataFrame, output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))

    if not summary_df.empty:
        ax.scatter(summary_df["avg_cost"], summary_df["pct_resolved"], s=70)
        for _, row in summary_df.iterrows():
            ax.annotate(row["config"], (row["avg_cost"], row["pct_resolved"]), xytext=(5, 5), textcoords="offset points")

    ax.set_xlabel("Average cost per task ($)")
    ax.set_ylabel("% Resolved")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def generate_results_markdown(summary_df: pd.DataFrame, output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [f"# {title}", "", "## Summary", ""]
    if summary_df.empty:
        lines.append("No rows available.")
    else:
        lines.append(summary_df.to_markdown(index=False))

    output_path.write_text("\n".join(lines), encoding="utf-8")


def load_metrics_jsonl(path: Path) -> list[TaskMetrics]:
    metrics: list[TaskMetrics] = []
    if not path.exists():
        return metrics
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            metrics.append(TaskMetrics(**data))
    return metrics
