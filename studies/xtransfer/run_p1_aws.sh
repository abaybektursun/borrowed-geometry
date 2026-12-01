#!/usr/bin/env bash
# Probe 1 on one pg instance. takehome_pilot.py runs this as run.sh from the synced code folder with PILOT_OUT (the
# directory run_job.sh streams to S3) and PILOT_PY (the AMI interpreter) set.
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PILOT_PY" probe1_plato_compile_soul.py --out-dir "$PILOT_OUT"
