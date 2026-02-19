#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <phase_config> <output_root> [models_config] [task_workers]"
  exit 1
fi

PHASE_CONFIG="$1"
OUTPUT_ROOT="$2"
MODELS_CONFIG="${3:-configs/models.yaml}"
TASK_WORKERS="${4:-10}"

A_CFG="configs/baselines/openrouter_minimax_m25_pure_slm.yaml"
D_CFG="configs/baselines/openrouter_minimax_m25_haiku_posthoc_retry_scoped.yaml"

mkdir -p "${OUTPUT_ROOT}"

echo "Starting A in parallel..."
uv run python scripts/run_experiment.py \
  --config "${PHASE_CONFIG}" \
  --models "${MODELS_CONFIG}" \
  --task-workers "${TASK_WORKERS}" \
  --single-experiment "${A_CFG}" \
  --output "${OUTPUT_ROOT}/A" &
PID_A=$!

echo "Starting D in parallel..."
uv run python scripts/run_experiment.py \
  --config "${PHASE_CONFIG}" \
  --models "${MODELS_CONFIG}" \
  --task-workers "${TASK_WORKERS}" \
  --single-experiment "${D_CFG}" \
  --output "${OUTPUT_ROOT}/D" &
PID_D=$!

FAIL=0
wait "${PID_A}" || FAIL=1
wait "${PID_D}" || FAIL=1

if [[ "${FAIL}" -ne 0 ]]; then
  echo "One or both parallel experiments failed."
  exit 1
fi

echo "Parallel A/D runs completed."
echo "A summary: ${OUTPUT_ROOT}/A/summary.csv"
echo "D summary: ${OUTPUT_ROOT}/D/summary.csv"
