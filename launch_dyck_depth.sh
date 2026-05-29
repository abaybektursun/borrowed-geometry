#!/bin/bash
# Batch 1: 6L and 12L runs (4 parallel)
# Run from ~/ntm/repo/ with venv activated
set -e

mkdir -p logs/agent-2/stdout-logs

echo "=== Launching Dyck-2 depth scaling batch 1: 6L + 12L ==="

nohup python3 -m src.train --config configs/Dyck_A7_6L_s42.yaml --device cuda \
  > logs/agent-2/stdout-logs/Dyck_A7_6L_s42.log 2>&1 &
echo "PID $! — Dyck_A7_6L s42"

nohup python3 -m src.train --config configs/Dyck_A7_6L_s1337.yaml --device cuda \
  > logs/agent-2/stdout-logs/Dyck_A7_6L_s1337.log 2>&1 &
echo "PID $! — Dyck_A7_6L s1337"

nohup python3 -m src.train --config configs/Dyck_A7_12L_s42.yaml --device cuda \
  > logs/agent-2/stdout-logs/Dyck_A7_12L_s42.log 2>&1 &
echo "PID $! — Dyck_A7_12L s42"

nohup python3 -m src.train --config configs/Dyck_A7_12L_s1337.yaml --device cuda \
  > logs/agent-2/stdout-logs/Dyck_A7_12L_s1337.log 2>&1 &
echo "PID $! — Dyck_A7_12L s1337"

echo "=== Batch 1 launched. Monitor with: nvidia-smi ==="
