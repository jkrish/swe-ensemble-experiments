"""Run A-baseline with mini-swe-agent built-in prompt and parallel workers."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from coder42.config import load_phase_config
from coder42.report import generate_pareto_chart, generate_results_markdown, generate_summary_csv
from coder42.runner import run_minisweagent_swebench_baseline


console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run A-baseline with mini-swe-agent prompt")
    parser.add_argument("--phase-config", required=True, help="Path to phase config YAML with task_ids")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--workers", type=int, default=10, help="mini-swe-agent task workers")
    parser.add_argument(
        "--config-spec",
        action="append",
        default=None,
        help="mini-swe-agent config spec(s). Can be passed multiple times.",
    )
    parser.add_argument("--subset", default="verified", help="SWE-bench subset (default: verified)")
    parser.add_argument("--split", default="test", help="Dataset split (default: test)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    phase_cfg = load_phase_config(args.phase_config)
    task_ids = list(phase_cfg.get("task_ids", []))
    if not task_ids:
        raise ValueError("phase config has no task_ids")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    config_specs = args.config_spec or [
        "swebench_backticks.yaml",
        "configs/baselines/openrouter_qwen3coder_plus_executor.yaml",
    ]
    console.print(
        f"[bold]Running A-baseline[/bold] on {len(task_ids)} tasks with workers={args.workers} -> {output_dir}"
    )
    console.print(f"Config specs: {config_specs}")

    metrics = run_minisweagent_swebench_baseline(
        task_ids=task_ids,
        output_dir=output_dir,
        config_specs=config_specs,
        subset=args.subset,
        split=args.split,
        workers=args.workers,
        experiment_name="openrouter_qwen3coder_plus_a_baseline",
    )

    summary_df = generate_summary_csv(metrics, output_dir / "summary.csv")
    generate_pareto_chart(
        summary_df,
        output_dir / "pareto.png",
        title="A-baseline: Cost vs Quality on SWE-bench Verified",
    )
    generate_results_markdown(summary_df, output_dir / "RESULTS.md", "A-baseline Results")
    console.print(f"[green]Done.[/green] Summary: {output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()

