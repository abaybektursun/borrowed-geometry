#!/bin/bash
# Batch 2: 18L runs (2 parallel)
set -e

mkdir -p logs/agent-2/stdout-logs

echo "=== Launching Dyck-2 depth scaling batch 2: 18L ==="

nohup python3 -m src.train --config configs/Dyck_A7_18L_s42.yaml --device cuda \
  > logs/agent-2/stdout-logs/Dyck_A7_18L_s42.log 2>&1 &
echo "PID $! — Dyck_A7_18L s42"

nohup python3 -m src.train --config configs/Dyck_A7_18L_s1337.yaml --device cuda \
  > logs/agent-2/stdout-logs/Dyck_A7_18L_s1337.log 2>&1 &
echo "PID $! — Dyck_A7_18L s1337"

echo "=== Batch 2 launched ==="
