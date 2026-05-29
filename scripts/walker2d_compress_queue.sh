#!/bin/bash
# Walker2d-compress E0 layer-drop queue.
#
# Sequential — runs each variant in its own tmux session, waits for it to exit,
# launches the next. Order: E0_3L_named (load-bearing) -> 5L -> 2L_named ->
# 1L_27 -> 1L_26 -> 1L_24.
#
# Run on L40S as: tmux new-session -d -s queue 'bash /opt/dlami/nvme/ntm/repo/scripts/walker2d_compress_queue.sh'
#
# Output: /opt/dlami/nvme/ntm/repo/logs/walker2d-compress/queue.log
set -u

REPO=/opt/dlami/nvme/ntm/repo
VENV=/opt/dlami/nvme/ntm/venv
LOGDIR=$REPO/logs/walker2d-compress
LOG=$LOGDIR/queue.log

mkdir -p "$LOGDIR"
echo "=== queue start $(date -u +%FT%TZ) ===" >> "$LOG"

# session_name : config_path : log_filename
ORDER=(
    "e0_3l:configs/E0_3L_named_walker2d_medium_s42.yaml:E0_3L_named.log"
    "e0_5l:configs/E0_5L_walker2d_medium_s42.yaml:E0_5L.log"
    "e0_2l:configs/E0_2L_named_walker2d_medium_s42.yaml:E0_2L_named.log"
    "e0_1l27:configs/E0_1L_27_walker2d_medium_s42.yaml:E0_1L_27.log"
    "e0_1l26:configs/E0_1L_26_walker2d_medium_s42.yaml:E0_1L_26.log"
    "e0_1l24:configs/E0_1L_24_walker2d_medium_s42.yaml:E0_1L_24.log"
)

for entry in "${ORDER[@]}"; do
    IFS=":" read -r session config logname <<< "$entry"
    echo "=== launch $session ($config) $(date -u +%FT%TZ) ===" >> "$LOG"

    tmux new-session -d -s "$session" "source $VENV/bin/activate; export PYTHONPATH=$REPO; export PYTHONUNBUFFERED=1; cd $REPO; python -u -m src.train_d4rl --config $config --device cuda > $LOGDIR/$logname 2>&1; echo DONE >> $LOGDIR/$logname"

    while tmux has-session -t "$session" 2>/dev/null; do
        sleep 60
    done

    echo "=== $session done $(date -u +%FT%TZ) ===" >> "$LOG"
done

echo "=== queue complete $(date -u +%FT%TZ) ===" >> "$LOG"
