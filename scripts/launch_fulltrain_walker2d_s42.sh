#!/bin/bash
# FullTrainDT walker2d s42: smoke then full. Runs after GemmaDT s1337 done.
# Expected: smoke ~15min, full ~42h.
set -e

source /opt/dlami/nvme/ntm/venv/bin/activate
cd /opt/dlami/nvme/ntm/repo
export PYTHONPATH=$PWD:$PYTHONPATH
export PYTHONUNBUFFERED=1
mkdir -p logs/fulltrain

SMOKE_CFG=/tmp/FullTrainDT_smoke.yaml
cat > $SMOKE_CFG <<YAML
ablation: FullTrainDT_walker2d_smoke
seed: 42
env:
  name: walker2d
  dataset: walker2d-medium-v2
  action_dim: 6
context_length: 20
target_return: 5000
num_eval_episodes: 3
data_dir: data/d4rl
backbone:
  type: fulltrain_dt
  start: 24
  end: 29
  model_dir: /opt/dlami/nvme/models/gemma-4-31B
stats_matcher:
  path: data/gemma_stats.pt
out_dir: /tmp/FullTrainDT_smoke_out
train:
  batch_size: 64
  total_iterations: 200
  eval_every: 199
  log_every: 20
  lr: 0.0001
  weight_decay: 0.0001
  warmup_iterations: 10000
  grad_clip: 0.25
  optimizer: adamw8bit
  gradient_checkpointing: true
  save_iter_ckpts: false
YAML

echo "=== FullTrainDT smoke  $(date) ==="
python -u -m src.train_d4rl --config $SMOKE_CFG --device cuda 2>&1 | tee logs/fulltrain/smoke.log
rm -rf /tmp/FullTrainDT_smoke_out
echo "=== smoke done  $(date) ==="

echo ""
echo "=== FullTrainDT walker2d s42 full  $(date) ==="
python -u -m src.train_d4rl \
    --config configs/FullTrainDT_walker2d_medium_s42.yaml \
    --device cuda \
    > logs/fulltrain/walker2d_s42.log 2>&1
echo "=== FullTrainDT walker2d s42 DONE  $(date) ==="
