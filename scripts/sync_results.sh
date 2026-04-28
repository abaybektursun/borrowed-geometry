#!/bin/bash
# Pull walker2d-compress run artifacts from both compute environments.
#
# Modal: compress-results volume -> runs/runs/<name>/  (note: nested due to volume get behaviour)
# L40S:  /opt/dlami/nvme/ntm/repo/runs/<name>/        -> runs/<name>/
#
# After running, point compute_walker_baselines.py at runs/runs/ for Modal artifacts
# (or move them to runs/ — see end of script).

set -eu
REPO="/Users/abaybektursun/projects/borrowed-geometry-compress"
cd "$REPO"

echo "=== sync Modal volume -> $REPO/runs/ ==="
mkdir -p runs
modal volume get compress-results /runs runs/ --force

# Flatten the Modal nested layout (runs/runs/<name>/ -> runs/<name>/).
# cp -R overwrites existing files so subsequent syncs pick up newer
# metrics.json for runs that were still active at last sync.
if [ -d runs/runs ]; then
    for d in runs/runs/*/; do
        name=$(basename "$d")
        mkdir -p "runs/$name"
        cp -R "$d". "runs/$name/"
    done
    rm -rf runs/runs
fi

echo "=== sync L40S /opt/dlami/nvme/ntm/repo/runs/ -> $REPO/runs/ ==="
# Use --include / --exclude to keep each remote dir as its own subdir locally.
# Trailing slash WITHOUT glob = treat parent as src; glob src + trailing slash on
# src copies CONTENTS into dst — wrong shape — so we list dirs explicitly.
ssh ubuntu@54.210.7.55 'ls -d /opt/dlami/nvme/ntm/repo/runs/E0_*_walker2d_s42 /opt/dlami/nvme/ntm/repo/runs/GemmaDTFast_walker2d_s* 2>/dev/null' | while read remote_dir; do
    name=$(basename "$remote_dir")
    rsync -az --exclude='checkpoints/iter_*.pt' \
        ubuntu@54.210.7.55:"$remote_dir/" \
        "runs/$name/" 2>/dev/null || echo "(skip $name)"
done

echo "=== run inventory ==="
ls -d runs/E0_* runs/GemmaDTFast_* 2>/dev/null | sort

echo "=== regenerating docs/WALKER_BASELINES.md ==="
PY="$(command -v python3 || command -v python)"
"$PY" scripts/compute_walker_baselines.py > docs/WALKER_BASELINES.md
echo "wrote docs/WALKER_BASELINES.md"
