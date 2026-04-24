#!/bin/bash
# s1337 replication on AWS L40S (g6e.2xlarge, 46GB VRAM).
# Sequential: walker2d -> hopper -> halfcheetah. Walker first (highest-priority
# replication target). Sequential beats 2-parallel on L40S (2.4 vs 2.25 iter/s
# aggregate — no cross-process GPU contention) and is simpler to reason about.
set -e

source /opt/dlami/nvme/ntm/venv/bin/activate
cd /opt/dlami/nvme/ntm/repo
export PYTHONPATH=$PWD:$PYTHONPATH
export PYTHONUNBUFFERED=1

mkdir -p logs/s1337

echo "=== L40S s1337 sequential batch  $(date) ==="

for env in walker2d hopper halfcheetah; do
    cfg=configs/GemmaDT_${env}_medium_s1337.yaml
    log=logs/s1337/${env}_s1337.log
    echo "--- starting $env  $(date) ---"
    python -u -m src.train_d4rl --config $cfg --device cuda > $log 2>&1
    echo "--- $env done  $(date)  exit=$? ---"
done

echo "=== ALL s1337 DONE  $(date) ==="
