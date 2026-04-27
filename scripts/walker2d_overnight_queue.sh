#!/bin/bash
# Walker2d-stack overnight queue script.
#
# Watches Round 1 tmux sessions (gagt, gdtextra). When BOTH finish, launches
# Round 2 (GAGT target_advantage sweep at 500 and 2500) in fresh tmux sessions.
#
# Run as: tmux new-session -d -s queue 'bash /opt/dlami/nvme/ntm/repo/scripts/walker2d_overnight_queue.sh'
#
# Output: /opt/dlami/nvme/ntm/repo/logs/walker2d-stack/queue.log
set -u

LOG=/opt/dlami/nvme/ntm/repo/logs/walker2d-stack/queue.log
REPO=/opt/dlami/nvme/ntm/repo
VENV=/opt/dlami/nvme/ntm/venv

echo "=== queue start $(date -u +%FT%TZ) ===" >> "$LOG"

while tmux has-session -t gagt 2>/dev/null || tmux has-session -t gdtextra 2>/dev/null; do
    sleep 60
done

echo "=== Round 1 done $(date -u +%FT%TZ) — launching Round 2 ===" >> "$LOG"

# Activate venv and set PYTHONPATH then launch each run in its own tmux session.
tmux new-session -d -s gagt2 "source $VENV/bin/activate; export PYTHONPATH=$REPO; export PYTHONUNBUFFERED=1; cd $REPO; python -u -m src.train_d4rl --config configs/GAGT_walker2d_medium_targadv500_s42.yaml --device cuda > logs/walker2d-stack/gagt_targadv500.log 2>&1; echo DONE >> logs/walker2d-stack/gagt_targadv500.log"

sleep 5

tmux new-session -d -s gagt3 "source $VENV/bin/activate; export PYTHONPATH=$REPO; export PYTHONUNBUFFERED=1; cd $REPO; python -u -m src.train_d4rl --config configs/GAGT_walker2d_medium_targadv2500_s42.yaml --device cuda > logs/walker2d-stack/gagt_targadv2500.log 2>&1; echo DONE >> logs/walker2d-stack/gagt_targadv2500.log"

echo "=== Round 2 launched $(date -u +%FT%TZ) ===" >> "$LOG"
tmux ls >> "$LOG" 2>&1
