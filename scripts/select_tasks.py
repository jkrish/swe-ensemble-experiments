"""Validate or select SWE-bench task IDs for phase configs."""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate task ids in phase config")
    parser.add_argument("--config", required=True, help="Path to phase config")
    parser.add_argument("--dataset", default="SWE-bench/SWE-bench_Verified")
    parser.add_argument("--split", default="test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    task_ids = list(cfg.get("task_ids", []))

    ds = load_dataset(args.dataset, split=args.split)
    available = {row.get("instance_id") for row in ds}

    valid = [tid for tid in task_ids if tid in available]
    invalid = [tid for tid in task_ids if tid not in available]

    print(f"valid={len(valid)} invalid={len(invalid)}")
    if invalid:
        print("Invalid IDs:")
        for tid in invalid:
            print(f"- {tid}")


if __name__ == "__main__":
    main()
