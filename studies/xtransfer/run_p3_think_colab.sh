#!/usr/bin/env bash
# Probe 3-THINK on one warm Colab session (`./infra/colab/cb session up xwsp_think --min-vram 20 --idle-min 25`).
# Run on the VM from the repository root:
#   bash studies/xtransfer/run_p3_think_colab.sh <out-dir>         start the four steps under infra/remote_worker.py
#   bash studies/xtransfer/run_p3_think_colab.sh <out-dir> arms    (step 3) one process per donor, side by side
set -euo pipefail
OUT="${1:?output directory}"
MODE="${2:-launch}"
P="python3 -m studies.xtransfer.probe3_xwsp_think"

if [ "$MODE" = arms ]; then
  pids=()
  for d in gemma3_4b_it llama31_8b_it self; do
    $P --out-dir "$OUT" --stage arms --donor "$d" > "$OUT/arms_$d.log" 2>&1 &
    pids+=($!)
  done
  rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  exit $rc
fi

mkdir -p "$OUT"
nohup python3 infra/remote_worker.py --state-dir "$OUT" --log-file "$OUT/job.log" --env HF_XET_HIGH_PERFORMANCE=1 \
  --step-name dryrun  --cmd "$P --out-dir $OUT/dryrun --dryrun-synthetic" \
  --step-name capture --cmd "$P --out-dir $OUT --stage capture" \
  --step-name arms    --cmd "bash studies/xtransfer/run_p3_think_colab.sh $OUT arms" \
  --step-name merge   --cmd "$P --out-dir $OUT --stage merge" \
  > "$OUT/worker.out" 2>&1 < /dev/null &
echo "worker pid $!"
