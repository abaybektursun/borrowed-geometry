#!/usr/bin/env bash
# Run MTEB-small on each saved checkpoint for all 5 conditions,
# then full MTEB-en on the winner only.
#
# Assumes training has completed and checkpoints saved at
# results/DistillEmbed_*/<seed>/{student,teacher}_step{50000,100000,125000,150000}.pt

set -euo pipefail
cd "$(dirname "$0")/.."
source ~/gemma4/bin/activate

mkdir -p logs/agent-embed/evals

eval_ckpt() {
    local mode="$1"     # student or teacher
    local cfg="$2"
    local tag
    tag=$(basename "${cfg%.yaml}")
    local seed_dir
    seed_dir=$(python -c "import yaml; c=yaml.safe_load(open('$cfg')); print(c['out_dir'])")

    for step in 100000 125000 150000; do
        local ckpt="${seed_dir}/${mode}_step${step}.pt"
        local out="${seed_dir}/mteb_small_${mode}_step${step}.json"
        if [[ ! -f "$ckpt" ]]; then
            echo "  skip $ckpt (missing)"
            continue
        fi
        if [[ -f "$out" ]]; then
            echo "  skip $ckpt (already have $out)"
            continue
        fi
        echo "=== $(date -Is) EVAL $tag $mode step=$step ==="
        PYTHONUNBUFFERED=1 python scripts/run_mteb_eval.py \
            --mode "$mode" \
            --ckpt "$ckpt" \
            --config "$cfg" \
            --suite mteb-small \
            --out "$out" \
            > "logs/agent-embed/evals/${tag}_${mode}_step${step}.log" 2>&1 || echo "  FAILED"
    done
}

# Student evals for BS / DS-*
eval_ckpt student configs/DistillEmbed_BS_s42.yaml
eval_ckpt student configs/DistillEmbed_DS-PROC-MH_s42.yaml
eval_ckpt student configs/DistillEmbed_DS-MSE-MH_s42.yaml
eval_ckpt student configs/DistillEmbed_DS-PROC-MH_s1337.yaml

# Teacher evals for A7
eval_ckpt teacher configs/DistillEmbed_A7-Gemma_s42.yaml

echo "=== all MTEB-small evals complete ==="
