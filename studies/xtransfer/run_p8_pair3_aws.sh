#!/usr/bin/env bash
# Probe 8, pair 3 alone (the five-model soup into Llama-3.1-8B) at proxy batch 3, on one AWS pg instance. Attempt 1
# (run_p8_aws.sh, results/xtransfer/probe8_run1) finished pairs 1 and 2 and ran out of device memory in pair 3 while
# make_donor held fp32 copies of the Gemma rows on the device. Uploaded as run.sh with the same four python files.
#
#   ./infra/aws_pg/pg run infra.aws_pg.jobs.takehome_pilot \
#       --args " --code-s3 s3://pg-lineage-769063704696/code/xtransfer_p8_run2/" \
#       --no-weights --type g6e.2xlarge --budget-min 360 --s3-prefix results/xtransfer/probe8_run2 --detach --json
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

"$PILOT_PY" probe8_hybrid_unembed_bridge.py --out-dir "$PILOT_OUT/probe8" --pairs pair3_soup_qwen3_gemma3_to_llama31_8b --soup-bs 3
