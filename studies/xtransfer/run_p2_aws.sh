#!/usr/bin/env bash
# Probe 2 on one AWS pg instance (g6e.2xlarge, 1x L40S 48 GB). Uploaded as run.sh next to
# probe2_twin_and_cortex.py and lib_xtransfer.py; infra.aws_pg.jobs.takehome_pilot syncs that folder and
# runs this file in it with PILOT_OUT (the instance's output directory, streamed to S3) and PILOT_PY.
#
#   aws s3 cp studies/xtransfer/run_p2_aws.sh           s3://pg-lineage-769063704696/code/xtransfer_p2/run.sh
#   aws s3 cp studies/xtransfer/probe2_twin_and_cortex.py s3://pg-lineage-769063704696/code/xtransfer_p2/
#   aws s3 cp studies/xtransfer/lib_xtransfer.py         s3://pg-lineage-769063704696/code/xtransfer_p2/
#   ./infra/aws_pg/pg run infra.aws_pg.jobs.takehome_pilot \
#       --args " --code-s3 s3://pg-lineage-769063704696/code/xtransfer_p2/" \
#       --weights models--Qwen--Qwen3-4B,models--Qwen--Qwen3-4B-Base,models--Qwen--Qwen3-4B-Instruct-2507,models--google--gemma-3-4b-it,models--google--gemma-3-4b-pt \
#       --type g6e.2xlarge --s3-prefix results/xtransfer/probe2_run1 --detach --json
set -euo pipefail
: "${PILOT_OUT:?}" "${PILOT_PY:?}"

"$PILOT_PY" -c "import torch, transformers, datasets; print('torch', torch.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__, torch.cuda.get_device_name(0))"

# The whole pipeline on tiny random CPU models first (plain layer stack, then transformers Qwen3/Gemma3
# decoders), so a code or library-version error stops the job before any 4B weights load.
"$PILOT_PY" probe2_twin_and_cortex.py --dryrun-synthetic --out-dir "$PILOT_OUT/probe2_dryrun_lib" > "$PILOT_OUT/dryrun_lib.log" 2>&1
"$PILOT_PY" probe2_twin_and_cortex.py --dryrun-synthetic --synthetic-kind hf --out-dir "$PILOT_OUT/probe2_dryrun_hf" > "$PILOT_OUT/dryrun_hf.log" 2>&1
echo "dry runs complete"

"$PILOT_PY" probe2_twin_and_cortex.py --out-dir "$PILOT_OUT/probe2"
