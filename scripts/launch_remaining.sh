#!/usr/bin/env bash
# Relaunch runs after SVD fp64 fix in procrustes_residual.
# Covers: all 4 PROC (copy crashed + rest not yet run) + all 4 MSE.
set -euo pipefail

cd "$(dirname "$0")/.."
LOG_DIR=logs/agent-4/stdout-logs
mkdir -p "$LOG_DIR"

PY=${PY:-~/gemma4/bin/python}
# Order: PROC (faster) then MSE. Skip already-complete.
RUNS=(
  Distill_copy_DS-PROC_s42
  Distill_assoc_recall_DS-PROC_s42
  Distill_addition_DS-PROC_s42
  Distill_ca_r90_DS-PROC_s42
  Distill_copy_DS-MSE_s42
  Distill_assoc_recall_DS-MSE_s42
  Distill_addition_DS-MSE_s42
  Distill_ca_r90_DS-MSE_s42
)

for tag in "${RUNS[@]}"; do
  cfg="configs/${tag}.yaml"
  log="$LOG_DIR/${tag}.log"
  echo "=== $(date -u +%FT%TZ)  RUN $tag ==="
  "$PY" -m src.distill_trainer --config "$cfg" --device cuda 2>&1 | tee -a "$log"
  echo "=== $(date -u +%FT%TZ)  DONE $tag ==="
done

echo "=== $(date -u +%FT%TZ)  ALL RUNS COMPLETE ==="
