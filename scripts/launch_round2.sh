#!/usr/bin/env bash
# Round 2 — phase-2 multi-hint, seed 1337 replication, lambda-0 ablation.
# Idempotent: skips runs whose metrics.json has last eval_step == 49999.
set -euo pipefail

cd "$(dirname "$0")/.."
LOG_DIR=logs/agent-4/stdout-logs
mkdir -p "$LOG_DIR"
PY=${PY:-~/gemma4/bin/python}

# Priority order: diagnostics first (multi-hint to explain AR failure),
# then seed replication, then ablation.
RUNS=(
  # Multi-hint: student all layers ↔ teacher [L24,L26,L28,L29]
  Distill_copy_DS-CKA_MH_s42
  Distill_assoc_recall_DS-CKA_MH_s42
  Distill_copy_DS-PROC_MH_s42
  Distill_assoc_recall_DS-PROC_MH_s42
  # Seed replication on copy (clearest positive)
  Distill_copy_DS-CKA_s1337
  Distill_copy_DS-PROC_s1337
  # AR with lambda_aux_finetune=0 — test if aux is the blocker
  Distill_assoc_recall_DS-CKA_LAM0_s42
)

is_complete() {
  local mjson="results/$1/42/metrics.json"
  local mjson_alt="results/$1/1337/metrics.json"
  [ -f "$mjson" ] && python3 -c "
import json
d = json.load(open('$mjson'))
e = d['eval']
exit(0 if e and e[-1]['step'] >= 49999 else 1)
" 2>/dev/null && return 0
  [ -f "$mjson_alt" ] && python3 -c "
import json
d = json.load(open('$mjson_alt'))
e = d['eval']
exit(0 if e and e[-1]['step'] >= 49999 else 1)
" 2>/dev/null && return 0
  return 1
}

for tag in "${RUNS[@]}"; do
  cfg="configs/${tag}.yaml"
  log="$LOG_DIR/${tag}.log"
  if is_complete "$tag"; then
    echo "=== $(date -u +%FT%TZ)  SKIP $tag (already complete) ==="
    continue
  fi
  echo "=== $(date -u +%FT%TZ)  RUN $tag ==="
  "$PY" -m src.distill_trainer --config "$cfg" --device cuda 2>&1 | tee -a "$log"
  echo "=== $(date -u +%FT%TZ)  DONE $tag ==="
done

echo "=== $(date -u +%FT%TZ)  ROUND 2 COMPLETE ==="
