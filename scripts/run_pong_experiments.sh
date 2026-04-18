#!/usr/bin/env bash
# Run all 5 Pong BC experiments sequentially on H100.
# Usage: bash scripts/run_pong_experiments.sh
set -euo pipefail

source ~/gemma4/bin/activate
cd ~/ntm/pong_repo

echo "=== Step 1: Collect Pong data ==="
if [ ! -f data/pong_data.pt ]; then
    pip install gymnasium ale-py 2>&1 | tail -3
    python scripts/collect_pong_data.py --output data/pong_data.pt --episodes 2000
else
    echo "data/pong_data.pt already exists, skipping collection"
fi

echo ""
echo "=== Step 2: Run experiments ==="

CONFIGS=(
    "configs/POL_A0_pong_s42.yaml"
    "configs/POL_MT_pong_s42.yaml"
    "configs/POL_A7_pong_s42.yaml"
    "configs/POL_A5_pong_s42.yaml"
    "configs/POL_MTAP_pong_s42.yaml"
)

for cfg in "${CONFIGS[@]}"; do
    name=$(basename "$cfg" .yaml)
    echo ""
    echo "--- Starting $name ---"
    echo "$(date): $name"

    python -m src.train --config "$cfg" --device cuda 2>&1 | tee "logs/${name}.log"

    echo "$(date): $name DONE"
done

echo ""
echo "=== Step 3: Rollout evaluations ==="

for cfg in "${CONFIGS[@]}"; do
    name=$(basename "$cfg" .yaml)
    ablation=$(python3 -c "import yaml; print(yaml.safe_load(open('$cfg'))['ablation'])")
    ckpt="results/${ablation}/42/checkpoint.pt"

    if [ -f "$ckpt" ]; then
        echo "--- Rollout $name ---"
        python scripts/eval_pong_rollout.py \
            --config "$cfg" \
            --checkpoint "$ckpt" \
            --episodes 100 \
            --device cuda 2>&1 | tee "logs/${name}_rollout.log"
    else
        echo "SKIP rollout $name — no checkpoint at $ckpt"
    fi
done

echo ""
echo "=== ALL DONE ==="
echo "$(date)"
