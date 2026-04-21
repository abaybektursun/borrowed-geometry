#!/bin/bash
# Launch all 6 D4RL runs in 2 batches of 3 parallel processes.
# Each run uses ~17GB; 3 parallel = ~51GB on 81GB H100.
set -e

source ~/gemma4/bin/activate
cd ~/ntm/d4rl
export PYTHONPATH=$PWD:$PYTHONPATH

mkdir -p logs

echo "=========================================="
echo "BATCH 1: s42 (3 envs parallel)  $(date)"
echo "=========================================="

# Stagger launches by 60s to avoid parallel Gemma load OOM
python3 -m src.train_d4rl --config configs/GemmaDT_halfcheetah_medium_s42.yaml --device cuda \
    2>&1 | tee logs/GemmaDT_halfcheetah_s42.log &
PID1=$!
sleep 60

python3 -m src.train_d4rl --config configs/GemmaDT_hopper_medium_s42.yaml --device cuda \
    2>&1 | tee logs/GemmaDT_hopper_s42.log &
PID2=$!
sleep 60

python3 -m src.train_d4rl --config configs/GemmaDT_walker2d_medium_s42.yaml --device cuda \
    2>&1 | tee logs/GemmaDT_walker2d_s42.log &
PID3=$!

echo "Waiting for batch 1 (PIDs: $PID1 $PID2 $PID3)..."
wait $PID1 $PID2 $PID3
echo "BATCH 1 COMPLETE  $(date)"

echo ""
echo "=========================================="
echo "BATCH 2: s1337 (3 envs parallel)  $(date)"
echo "=========================================="

# Stagger launches by 60s
python3 -m src.train_d4rl --config configs/GemmaDT_halfcheetah_medium_s1337.yaml --device cuda \
    2>&1 | tee logs/GemmaDT_halfcheetah_s1337.log &
PID4=$!
sleep 60

python3 -m src.train_d4rl --config configs/GemmaDT_hopper_medium_s1337.yaml --device cuda \
    2>&1 | tee logs/GemmaDT_hopper_s1337.log &
PID5=$!
sleep 60

python3 -m src.train_d4rl --config configs/GemmaDT_walker2d_medium_s1337.yaml --device cuda \
    2>&1 | tee logs/GemmaDT_walker2d_s1337.log &
PID6=$!

echo "Waiting for batch 2 (PIDs: $PID4 $PID5 $PID6)..."
wait $PID4 $PID5 $PID6
echo "BATCH 2 COMPLETE  $(date)"

echo ""
echo "ALL 6 D4RL RUNS COMPLETE  $(date)"
