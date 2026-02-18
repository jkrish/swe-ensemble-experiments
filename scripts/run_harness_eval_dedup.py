"""Run SWE-bench harness eval with cross-config patch deduplication.

For identical patches on the same instance across configs, evaluate once and reuse result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PredRow:
    instance_id: str
    model_patch: str
    model_name_or_path: str


def _load_phase_task_ids(path: Path) -> list[str]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    ids = [str(x) for x in data.get("task_ids", [])]
    if not ids:
        raise ValueError(f"No task_ids in {path}")
    return ids


def _load_predictions(cfg_dir: Path, task_ids: list[str]) -> dict[str, PredRow]:
    pred_path = cfg_dir / "predictions.jsonl"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing predictions file: {pred_path}")

    model_name = cfg_dir.name
    metrics_path = cfg_dir / "metrics.jsonl"
    if metrics_path.exists():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    model_name = str(json.loads(line).get("executor_model") or model_name)
                except Exception:
                    pass
                break

    out: dict[str, PredRow] = {}
    for line in pred_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        iid = str(row.get("instance_id", ""))
        if iid:
            out[iid] = PredRow(
                instance_id=iid,
                model_patch=str(row.get("model_patch", "") or ""),
                model_name_or_path=model_name,
            )

    for iid in task_ids:
        out.setdefault(iid, PredRow(instance_id=iid, model_patch="", model_name_or_path=model_name))
    return out


def _patch_key(instance_id: str, patch: str) -> str:
    h = hashlib.sha256(patch.encode("utf-8")).hexdigest()
    return f"{instance_id}:{h}"


def _write_subset_preds(path: Path, rows: list[PredRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(
                json.dumps(
                    {
                        "instance_id": r.instance_id,
                        "model_patch": r.model_patch,
                        "model_name_or_path": r.model_name_or_path,
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )


def _find_report_for_run_id(run_id: str, search_dir: Path) -> Path:
    matches = sorted(search_dir.glob(f"*{run_id}.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"Could not find harness report for run_id={run_id}")
    return matches[0]


def _run_harness(
    *,
    preds_path: Path,
    instance_ids: list[str],
    run_id: str,
    timeout: int,
    workers: int,
    report_dir: Path,
) -> Path | None:
    cmd = [
        "uv",
        "run",
        "--with",
        "swebench",
        "python",
        "-m",
        "swebench.harness.run_evaluation",
        "-d",
        "SWE-bench/SWE-bench_Verified",
        "-s",
        "test",
        "-p",
        str(preds_path),
        "-i",
        *instance_ids,
        "--max_workers",
        str(workers),
        "-t",
        str(timeout),
        "--cache_level",
        "env",
        "--clean",
        "false",
        "-id",
        run_id,
        "--report_dir",
        str(report_dir),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=timeout + 120)
    except subprocess.TimeoutExpired:
        return None
    except subprocess.CalledProcessError:
        return None
    # Harness writes summary JSON in cwd; move/copy into report_dir.
    try:
        cwd_report = _find_report_for_run_id(run_id, Path.cwd())
    except FileNotFoundError:
        return None
    dst = report_dir / "raw" / cwd_report.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(cwd_report.read_text(encoding="utf-8"), encoding="utf-8")
    return dst


def _parse_eval_report(path: Path) -> tuple[set[str], set[str], set[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    resolved = set(data.get("resolved_ids", []))
    unresolved = set(data.get("unresolved_ids", []))
    completed = set(data.get("completed_ids", []))
    # Some harness versions omit unresolved_ids; infer from completed - resolved.
    if not unresolved and completed:
        unresolved = completed - resolved
    submitted = set(data.get("submitted_ids", []))
    return resolved, unresolved, submitted


def main() -> None:
    ap = argparse.ArgumentParser(description="Deduplicated SWE-bench harness eval across configs")
    ap.add_argument("--run-root", required=True, help="Run root containing per-config dirs")
    ap.add_argument("--phase-config", required=True, help="Phase config with task_ids")
    ap.add_argument("--configs", nargs="*", default=None, help="Config dir names under run root")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()

    run_root = Path(args.run_root)
    task_ids = _load_phase_task_ids(Path(args.phase_config))
    report_dir = run_root / "harness_eval_dedup"
    report_dir.mkdir(parents=True, exist_ok=True)

    cfgs = args.configs
    if not cfgs:
        cfgs = [p.name for p in sorted(run_root.iterdir()) if p.is_dir() and (p / "predictions.jsonl").exists()]

    cache: dict[str, bool] = {}  # patch_key -> resolved
    per_cfg: dict[str, dict[str, Any]] = {}

    for cfg in cfgs:
        cfg_dir = run_root / cfg
        preds = _load_predictions(cfg_dir, task_ids)
        to_eval_rows: list[PredRow] = []
        to_eval_ids: list[str] = []

        # Track mapping for this config's non-empty patches.
        patch_keys: dict[str, str] = {}
        empty_ids: list[str] = []
        for iid in task_ids:
            row = preds[iid]
            patch = row.model_patch.strip()
            if not patch:
                empty_ids.append(iid)
                continue
            key = _patch_key(iid, patch)
            patch_keys[iid] = key
            if key not in cache:
                to_eval_rows.append(row)
                to_eval_ids.append(iid)

        resolved_ids: set[str] = set()
        unresolved_ids: set[str] = set()

        if to_eval_rows:
            print(f"\n=== Eval {cfg}: {len(to_eval_rows)} unique submissions ===")
            for row in to_eval_rows:
                iid = row.instance_id
                key = patch_keys[iid]
                subset_path = report_dir / "subsets" / f"{cfg}__{iid}.jsonl"
                _write_subset_preds(subset_path, [row])
                run_id = f"{cfg}_{iid}_dedup_{time.strftime('%Y%m%d_%H%M%S')}"
                report_path = _run_harness(
                    preds_path=subset_path,
                    instance_ids=[iid],
                    run_id=run_id,
                    timeout=args.timeout,
                    workers=1,
                    report_dir=report_dir,
                )
                if report_path is None:
                    cache[key] = False
                    continue
                r_ok, r_bad, _submitted = _parse_eval_report(report_path)
                if iid in r_ok:
                    cache[key] = True
                elif iid in r_bad:
                    cache[key] = False
                else:
                    cache[key] = False

        for iid, key in patch_keys.items():
            if cache.get(key, False):
                resolved_ids.add(iid)
            else:
                unresolved_ids.add(iid)

        submitted_count = len(patch_keys)
        completed_count = len(resolved_ids) + len(unresolved_ids)
        per_cfg[cfg] = {
            "total_instances": len(task_ids),
            "submitted_instances": submitted_count,
            "completed_instances": completed_count,
            "resolved_instances": len(resolved_ids),
            "unresolved_instances": len(unresolved_ids),
            "empty_patch_instances": len(empty_ids),
            "resolved_ids": sorted(resolved_ids),
            "unresolved_ids": sorted(unresolved_ids),
            "empty_patch_ids": sorted(empty_ids),
        }

    out_json = report_dir / "dedup_eval_summary.json"
    out_json.write_text(json.dumps(per_cfg, indent=2), encoding="utf-8")

    lines = ["# Dedup Harness Eval Summary", ""]
    lines.append("| config | submitted | resolved | accuracy | empty |")
    lines.append("|---|---:|---:|---:|---:|")
    for cfg, s in per_cfg.items():
        acc = (s["resolved_instances"] / s["total_instances"]) * 100.0 if s["total_instances"] else 0.0
        lines.append(
            f"| {cfg} | {s['submitted_instances']} | {s['resolved_instances']} | {acc:.2f}% | {s['empty_patch_instances']} |"
        )
    (report_dir / "dedup_eval_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
