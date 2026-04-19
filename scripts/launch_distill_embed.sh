#!/usr/bin/env bash
# Launch all 5 Distill-Embed conditions sequentially on the GH200.
# Each run: ~150k steps, checkpoints at 50/100/125/150k.
# Wall: ~8h per run with contrastive + Gemma teacher pass; total ~40h.

set -euo pipefail
cd "$(dirname "$0")/.."
source ~/gemma4/bin/activate

mkdir -p logs/agent-embed

run() {
    local cfg="$1"
    local tag
    tag=$(basename "${cfg%.yaml}")
    echo "=== $(date -Is) START $tag ==="
    PYTHONUNBUFFERED=1 python -m src.embed_trainer --config "$cfg" \
        > "logs/agent-embed/${tag}.log" 2>&1
    echo "=== $(date -Is) DONE  $tag ==="
}

# Run order: smallest / fastest first (BS) to surface bugs, then DS-*,
# then the s1337 replication + A7 last.
run configs/DistillEmbed_BS_s42.yaml
run configs/DistillEmbed_DS-PROC-MH_s42.yaml
run configs/DistillEmbed_DS-MSE-MH_s42.yaml
run configs/DistillEmbed_A7-Gemma_s42.yaml
run configs/DistillEmbed_DS-PROC-MH_s1337.yaml

echo "=== all 5 runs complete ==="
