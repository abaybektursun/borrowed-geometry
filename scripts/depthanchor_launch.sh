#!/usr/bin/env bash
# Launch a DEPTHANCHOR session with the parameters the PREFLIGHT measured, not with parameters typed
# from memory: `--cuda-graph` comes from the latency stage's `chosen_cuda_graph` — which is false since
# A17 (the graph is bit-identical and 1.85x faster, and measuring it left the next graph-enabled call
# raising an illegal memory access, so no session runs on it) — and `--per-cell-frames` from its
# `per_cell_frames_per_suite` (5, or 2 if an injected call is slower than 0.6 s on the path that runs).
#
#   bash scripts/depthanchor_launch.sh gates 1
#   bash scripts/depthanchor_launch.sh contrast 1
#   bash scripts/depthanchor_launch.sh loop libero_spatial 1
#   bash scripts/depthanchor_launch.sh figures 1
set -euo pipefail
CMD="${1:?usage: depthanchor_launch.sh gates|contrast|loop|figures …}"
PREFLIGHT="${PREFLIGHT_PREFIX:-results/depthanchor/preflight/14}"
B=pg-lineage-769063704696
MODEL=models--allenai--MolmoAct2-Think-LIBERO
DEPTH=models--allenai--MolmoAct-7B-D-0812
TYPES="g6e.2xlarge,g6e.4xlarge,g6e.8xlarge,g6e.12xlarge,g6e.16xlarge"

# The budget is measured too: `pg` self-terminates at it, so a session launched under its projected
# cost loses frames. 1.6x the projection, floored at 180 min and capped at 600.
read -r GRAPH PERCELL READY READY_LOOP GATEMIN CONTRASTMIN < <(aws s3 cp "s3://$B/$PREFLIGHT/out/metrics.json" - \
  --profile fuelos --region us-east-1 2>/dev/null | ./.pgvenv/bin/python -c "
import json,sys
d=json.load(sys.stdin)
lat=(d.get('stages') or {}).get('latency') or {}
v=d.get('verdict') or {}
def budget(hours, fallback):
    # no projection banked (a preflight that predates it) -> the constant this script used before
    if not hours:
        return fallback
    return int(min(600, max(180, round(1.6 * 60 * float(hours)))))
print('on' if lat.get('chosen_cuda_graph') else 'off',
      lat.get('per_cell_frames_per_suite') or 5,
      'ready' if v.get('ready_for_gates') else 'NOT_READY',
      'ready' if v.get('ready_for_loop') else 'NOT_READY',
      budget(lat.get('projected_gate_hours'), 300),
      budget(lat.get('projected_contrast_hours'), 480))")
echo "preflight $PREFLIGHT: cuda_graph=$GRAPH per_cell_frames=$PERCELL offline=$READY loop=$READY_LOOP"
echo "budgets from the measured seconds per call: gates=${GATEMIN}min contrast=${CONTRASTMIN}min"
if [ "$READY" != "ready" ]; then
  echo "the preflight verdict is not ready_for_gates; refusing to launch a science session" >&2
  exit 3
fi
if [ "$CMD" = "loop" ] && [ "$READY_LOOP" != "ready" ]; then
  echo "the preflight's closed-loop known number did not pass; refusing to launch the loop session" >&2
  exit 4
fi

case "$CMD" in
  gates)
    N="${2:?run number}"
    ./infra/aws_pg/pg run infra.aws_pg.jobs.depthanchor_gates --type "$TYPES" --weights "$MODEL" \
      --s3-prefix "results/depthanchor/gates/$N" --budget-min "$GATEMIN" --detach \
      --args " --cuda-graph $GRAPH" ;;
  contrast)
    N="${2:?run number}"
    ./infra/aws_pg/pg run infra.aws_pg.jobs.depthanchor_contrast --type "$TYPES" --weights "$MODEL" \
      --s3-prefix "results/depthanchor/contrast/$N" --budget-min "$CONTRASTMIN" --detach \
      --args " --cuda-graph $GRAPH --per-cell-frames $PERCELL --preflight-prefix $PREFLIGHT" ;;
  loop)
    SUITE="${2:?suite}"; N="${3:-1}"
    SHORT="${SUITE#libero_}"
    BUDGET=300; [ "$SUITE" = "libero_10" ] && BUDGET=420
    ./infra/aws_pg/pg run infra.aws_pg.jobs.depthanchor_loop --type "$TYPES" --weights "$MODEL" \
      --s3-prefix "results/depthanchor/loop/$SHORT/$N" --budget-min "$BUDGET" --detach \
      --args " --suite $SUITE --cuda-graph $GRAPH --film --preflight-prefix $PREFLIGHT" ;;
  figures)
    N="${2:?run number}"
    # The figures job loads only the depth REFERENCES — the VQ-VAE decoder and Depth-Anything-V2, a few
    # hundred megabytes — never the 22 GB checkpoint, so it does not need an L40S. Smaller cards are also
    # far easier to get: every g6e size was refused for capacity across all AZs at 12:17-12:24Z.
    FIGTYPES="g5.xlarge,g6.xlarge,g5.2xlarge,g6.2xlarge,g6e.2xlarge,g4dn.xlarge"
    LOOPS="${LOOP_PREFIXES:-results/depthanchor/loop/spatial/1,results/depthanchor/loop/object/1,results/depthanchor/loop/goal/2,results/depthanchor/loop/10/2}"
    ./infra/aws_pg/pg run infra.aws_pg.jobs.depthanchor_figures --type "$FIGTYPES" --weights "$DEPTH" \
      --s3-prefix "results/depthanchor/figures/$N" --budget-min 90 --detach \
      --args " --preflight-prefix $PREFLIGHT --loop-prefixes $LOOPS" ;;
  *) echo "unknown session $CMD" >&2; exit 2 ;;
esac
