"""Generate report artifacts from completed run outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from coder42.report import generate_pareto_chart, generate_results_markdown, generate_summary_csv, load_metrics_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate swe-ensemble-experiments report")
    parser.add_argument("--input", required=True, help="Run root containing per-config directories")
    parser.add_argument("--output", required=True, help="Markdown output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_root = Path(args.input)
    output_md = Path(args.output)

    all_metrics = []
    for metrics_file in run_root.glob("*/metrics.jsonl"):
        all_metrics.extend(load_metrics_jsonl(metrics_file))

    summary = generate_summary_csv(all_metrics, run_root / "summary.csv")
    generate_pareto_chart(
        summary,
        run_root / "pareto.png",
        "swe-ensemble-experiments Phase: Cost vs Quality on SWE-bench Verified",
    )
    generate_results_markdown(summary, output_md, "swe-ensemble-experiments Results")


if __name__ == "__main__":
    main()
