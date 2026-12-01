#!/usr/bin/env bash
# Supplement to Probe 2 run 1 (probe2_supp_twin_diag.py) on one AWS pg g6e.2xlarge. Uploaded as run.sh to
# s3://pg-lineage-769063704696/code/xtransfer_p2_supp/ next to the three .py files; launched with
# infra.aws_pg.jobs.takehome_pilot and --s3-prefix results/xtransfer/probe2_supp_run1.
set -euo pipefail
: "${PILOT_OUT:?}" "${PILOT_PY:?}"
"$PILOT_PY" probe2_supp_twin_diag.py --dryrun-synthetic --synthetic-kind hf --out-dir "$PILOT_OUT/supp_dryrun_hf" > "$PILOT_OUT/supp_dryrun_hf.log" 2>&1
echo "dry run complete"
"$PILOT_PY" probe2_supp_twin_diag.py --out-dir "$PILOT_OUT/probe2_supp"
