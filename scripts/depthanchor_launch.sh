#!/usr/bin/env bash
# Launch a DEPTHANCHOR session with the parameters the PREFLIGHT measured, not with parameters typed
# from memory: `--cuda-graph` comes from the latency stage's `chosen_cuda_graph` (which is only true when
# the graph was both faster and numerically identical to the eager loop), and `--per-cell-frames` from
# its `per_cell_frames_per_suite` (5, or 2 if injection is slower than 0.6 s).
#
#   bash scripts/depthanchor_launch.sh gates 1
#   bash scripts/depthanchor_launch.sh contrast 1
#   bash scripts/depthanchor_launch.sh loop libero_spatial 1
#   bash scripts/depthanchor_launch.sh figures 1
set -euo pipefail
CMD="${1:?usage: depthanchor_launch.sh gates|contrast|loop|figures …}"
PREFLIGHT="${PREFLIGHT_PREFIX:-results/depthanchor/preflight/10}"
B=pg-lineage-769063704696
MODEL=models--allenai--MolmoAct2-Think-LIBERO
DEPTH=models--allenai--MolmoAct-7B-D-0812
TYPES="g6e.2xlarge,g6e.4xlarge"

read -r GRAPH PERCELL READY READY_LOOP < <(aws s3 cp "s3://$B/$PREFLIGHT/out/metrics.json" - \
  --profile fuelos --region us-east-1 2>/dev/null | ./.pgvenv/bin/python -c "
import json,sys
d=json.load(sys.stdin)
lat=(d.get('stages') or {}).get('latency') or {}
v=d.get('verdict') or {}
print('on' if lat.get('chosen_cuda_graph') else 'off',
      lat.get('per_cell_frames_per_suite') or 5,
      'ready' if v.get('ready_for_gates') else 'NOT_READY',
      'ready' if v.get('ready_for_loop') else 'NOT_READY')")
echo "preflight $PREFLIGHT: cuda_graph=$GRAPH per_cell_frames=$PERCELL offline=$READY loop=$READY_LOOP"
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
      --s3-prefix "results/depthanchor/gates/$N" --budget-min 300 --detach \
      --args " --cuda-graph $GRAPH" ;;
  contrast)
    N="${2:?run number}"
    ./infra/aws_pg/pg run infra.aws_pg.jobs.depthanchor_contrast --type "$TYPES" --weights "$MODEL" \
      --s3-prefix "results/depthanchor/contrast/$N" --budget-min 480 --detach \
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
    LOOPS="results/depthanchor/loop/spatial/1,results/depthanchor/loop/object/1,results/depthanchor/loop/goal/1,results/depthanchor/loop/10/1"
    ./infra/aws_pg/pg run infra.aws_pg.jobs.depthanchor_figures --type "$TYPES" --weights "$DEPTH" \
      --s3-prefix "results/depthanchor/figures/$N" --budget-min 90 --detach \
      --args " --preflight-prefix $PREFLIGHT --loop-prefixes $LOOPS" ;;
  *) echo "unknown session $CMD" >&2; exit 2 ;;
esac
