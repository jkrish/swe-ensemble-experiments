"""Run swe-ensemble-experiments experiments from config."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from coder42.config import load_experiment_config, load_models_config, load_phase_config
from coder42.report import generate_pareto_chart, generate_results_markdown, generate_summary_csv
from coder42.runner import run_experiment_sync


console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run swe-ensemble-experiments experiment")
    parser.add_argument("--config", required=True, help="Path to phase config YAML")
    parser.add_argument("--models", default="configs/models.yaml", help="Path to models YAML")
    parser.add_argument("--output", default="results/run", help="Output directory")
    parser.add_argument("--single-experiment", default=None, help="Optional path to a specific experiment config")
    parser.add_argument("--task-workers", type=int, default=None, help="Override task-level parallel workers")
    parser.add_argument("--no-resume", action="store_true", help="Disable resume/skip and rerun all tasks")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    phase_cfg = load_phase_config(args.config)
    models_cfg = load_models_config(args.models)

    task_ids = list(phase_cfg.get("task_ids", []))
    if not task_ids:
        raise ValueError("phase config has no task_ids")

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    exp_paths: list[str]
    if args.single_experiment:
        exp_paths = [args.single_experiment]
    else:
        exp_paths = list(phase_cfg.get("configs_to_run", []))

    all_metrics = []

    for exp_path in exp_paths:
        full_exp_path = Path(exp_path)
        if not full_exp_path.exists():
            full_exp_path = Path("configs") / exp_path
        exp_cfg = load_experiment_config(full_exp_path)
        if args.task_workers is not None:
            exp_cfg.runtime.task_workers = max(1, int(args.task_workers))

        run_dir = output_root / exp_cfg.experiment.name
        console.print(f"[bold]Running {exp_cfg.experiment.name}[/bold] -> {run_dir}")
        metrics = run_experiment_sync(task_ids, exp_cfg, models_cfg, run_dir, resume=not args.no_resume)
        all_metrics.extend(metrics)

    summary_df = generate_summary_csv(all_metrics, output_root / "summary.csv")
    generate_pareto_chart(
        summary_df,
        output_root / "pareto.png",
        title="swe-ensemble-experiments Phase: Cost vs Quality on SWE-bench Verified",
    )
    generate_results_markdown(summary_df, output_root / "RESULTS.md", "swe-ensemble-experiments Results")

    console.print(f"[green]Done.[/green] Summary: {output_root / 'summary.csv'}")


if __name__ == "__main__":
    main()
