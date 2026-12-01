#!/usr/bin/env bash
# Probe 8 on one AWS pg instance (g6e.2xlarge, 1x L40S 48 GB). Uploaded as run.sh next to
# probe8_hybrid_unembed_bridge.py, probe7_unembed_bridge_7b8b.py and probe5_llama_qwen_7b8b.py (imported for their
# helpers) and lib_xtransfer.py; infra.aws_pg.jobs.takehome_pilot syncs that folder and runs this file in it with
# PILOT_OUT (the instance's output directory, streamed to S3) and PILOT_PY. The five models are not read from the S3
# weight cache: they download from the Hub over Xet (takehome_pilot has already called hf_online_setup()).
#
#   aws s3 cp studies/xtransfer/run_p8_aws.sh                    s3://pg-lineage-769063704696/code/xtransfer_p8/run.sh
#   aws s3 cp studies/xtransfer/probe8_hybrid_unembed_bridge.py  s3://pg-lineage-769063704696/code/xtransfer_p8/
#   aws s3 cp studies/xtransfer/probe7_unembed_bridge_7b8b.py    s3://pg-lineage-769063704696/code/xtransfer_p8/
#   aws s3 cp studies/xtransfer/probe5_llama_qwen_7b8b.py        s3://pg-lineage-769063704696/code/xtransfer_p8/
#   aws s3 cp studies/xtransfer/lib_xtransfer.py                 s3://pg-lineage-769063704696/code/xtransfer_p8/
#   ./infra/aws_pg/pg run infra.aws_pg.jobs.takehome_pilot \
#       --args " --code-s3 s3://pg-lineage-769063704696/code/xtransfer_p8/" \
#       --no-weights --type g6e.2xlarge --budget-min 420 --s3-prefix results/xtransfer/probe8_run1 --detach --json
set -euo pipefail
: "${PILOT_OUT:?}" "${PILOT_PY:?}"
export HF_XET_HIGH_PERFORMANCE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=true
unset HF_HUB_DISABLE_XET

"$PILOT_PY" -m pip install -q -U brotli
"$PILOT_PY" -c "import torch, transformers, tokenizers, datasets, huggingface_hub, hf_xet, brotli; print('torch', torch.__version__, 'transformers', transformers.__version__, 'tokenizers', tokenizers.__version__, 'datasets', datasets.__version__, 'huggingface_hub', huggingface_hub.__version__, 'brotli', brotli.__version__, torch.cuda.get_device_name(0))"

# The whole pipeline on tiny random CPU models of the three transformers classes first, so a code or
# library-version error stops the job before any weights download.
"$PILOT_PY" probe8_hybrid_unembed_bridge.py --dryrun-synthetic --out-dir "$PILOT_OUT/probe8_dryrun" > "$PILOT_OUT/dryrun.log" 2>&1
echo "dry run complete"

"$PILOT_PY" - <<'PY'
import time
from huggingface_hub import snapshot_download
for repo in ("unsloth/gemma-3-4b-pt", "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-4B-Base", "NousResearch/Meta-Llama-3.1-8B",
             "unsloth/gemma-3-4b-it"):
    t = time.time()
    path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"], max_workers=4)
    print(f"downloaded {repo} in {time.time() - t:.0f}s -> {path}", flush=True)
PY
df -h /opt/hf-cache | tail -1

"$PILOT_PY" probe8_hybrid_unembed_bridge.py --out-dir "$PILOT_OUT/probe8"
