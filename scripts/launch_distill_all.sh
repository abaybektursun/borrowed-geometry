#!/usr/bin/env bash
# Launch all 16 distill runs sequentially on one GPU.
# Order: BS (fast) → DS-CKA → DS-PROC → DS-MSE (slowest due to 256→5376 proj).
set -euo pipefail

cd "$(dirname "$0")/.."
LOG_DIR=logs/agent-4/stdout-logs
mkdir -p "$LOG_DIR"

PY=${PY:-~/gemma4/bin/python}
TASKS=(copy assoc_recall addition ca_r90)
CONDS=(BS DS-CKA DS-PROC DS-MSE)

for cond in "${CONDS[@]}"; do
  for task in "${TASKS[@]}"; do
    cfg="configs/Distill_${task}_${cond}_s42.yaml"
    tag="Distill_${task}_${cond}_s42"
    log="$LOG_DIR/${tag}.log"
    echo "=== $(date -u +%FT%TZ)  RUN $tag ==="
    "$PY" -m src.distill_trainer --config "$cfg" --device cuda 2>&1 | tee -a "$log"
    echo "=== $(date -u +%FT%TZ)  DONE $tag ==="
  done
done

echo "=== $(date -u +%FT%TZ)  ALL 16 RUNS COMPLETE ==="
