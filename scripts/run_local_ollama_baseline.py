"""Run one or more SWE-bench tasks with mini-swe-agent prompts and local Ollama."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from coder42.runner import run_minisweagent_swebench_baseline


console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local Ollama baseline via mini-swe-agent")
    parser.add_argument("--task-id", action="append", required=True, help="SWE-bench instance id (repeatable)")
    parser.add_argument("--output", default="results/local_ollama_baseline", help="Output directory")
    parser.add_argument("--subset", default="verified", help="SWE-bench subset")
    parser.add_argument("--split", default="test", help="SWE-bench split")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--config",
        action="append",
        default=["swebench.yaml", "configs/baselines/local_ollama_minisweagent.yaml"],
        help="mini-swe-agent config spec(s), repeatable",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    console.print(f"Running local Ollama baseline for {len(args.task_id)} task(s) -> {output_dir}")
    metrics = run_minisweagent_swebench_baseline(
        task_ids=args.task_id,
        output_dir=output_dir,
        config_specs=args.config,
        subset=args.subset,
        split=args.split,
        workers=args.workers,
    )
    console.print(f"Completed {len(metrics)} tasks. Wrote {output_dir / 'predictions.jsonl'}")


if __name__ == "__main__":
    main()
