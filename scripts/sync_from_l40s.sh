#!/bin/bash
# Pull runs/ artifacts from L40S to local, regenerate inventory, show disk.
# Usage: bash scripts/sync_from_l40s.sh [host]   (default ubuntu@54.210.7.55)
set -e

HOST="${1:-ubuntu@54.210.7.55}"
REMOTE_DIR="/opt/dlami/nvme/ntm/repo/runs/"
LOCAL_DIR="$(dirname "$0")/../runs/"
REPO_DIR="$(dirname "$0")/.."

mkdir -p "$LOCAL_DIR"

echo "=== remote disk ($HOST) ==="
ssh "$HOST" "df -h /opt/dlami/nvme / | grep -vE 'tmpfs|udev'"
echo ""

echo "=== remote runs/ sizes ==="
ssh "$HOST" "du -sh /opt/dlami/nvme/ntm/repo/runs/* 2>/dev/null | sort -h"
echo ""

echo "=== trainer state ==="
ssh "$HOST" "for f in /opt/dlami/nvme/ntm/repo/logs/s1337/*.log; do echo \"[\$(basename \$f)]\"; tail -1 \$f 2>/dev/null; done"
echo ""

echo "=== rsync runs/ -> local ==="
rsync -azL --stats "$HOST:$REMOTE_DIR" "$LOCAL_DIR" 2>&1 | tail -15
echo ""

echo "=== regenerating inventory ==="
cd "$REPO_DIR"
python3 scripts/aggregate_d4rl_results.py > docs/D4RL_INVENTORY.md
echo "wrote docs/D4RL_INVENTORY.md"

echo ""
echo "=== local runs summary ==="
du -sh "$LOCAL_DIR"/* 2>/dev/null
