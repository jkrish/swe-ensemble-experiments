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

A_CFG="configs/baselines/openrouter_qwen3coder_plus_pure_slm.yaml"
C_CFG="configs/baselines/openrouter_qwen3coder_plus_haiku_review.yaml"

mkdir -p "${OUTPUT_ROOT}"

echo "Starting A in parallel..."
uv run python scripts/run_experiment.py \
  --config "${PHASE_CONFIG}" \
  --models "${MODELS_CONFIG}" \
  --task-workers "${TASK_WORKERS}" \
  --single-experiment "${A_CFG}" \
  --output "${OUTPUT_ROOT}/A" &
PID_A=$!

echo "Starting C in parallel..."
uv run python scripts/run_experiment.py \
  --config "${PHASE_CONFIG}" \
  --models "${MODELS_CONFIG}" \
  --task-workers "${TASK_WORKERS}" \
  --single-experiment "${C_CFG}" \
  --output "${OUTPUT_ROOT}/C" &
PID_C=$!

FAIL=0
wait "${PID_A}" || FAIL=1
wait "${PID_C}" || FAIL=1

if [[ "${FAIL}" -ne 0 ]]; then
  echo "One or both parallel experiments failed."
  exit 1
fi

echo "Parallel A/C runs completed."
echo "A summary: ${OUTPUT_ROOT}/A/summary.csv"
echo "C summary: ${OUTPUT_ROOT}/C/summary.csv"
