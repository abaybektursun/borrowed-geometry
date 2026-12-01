#!/usr/bin/env bash
# Probe 9A on one AWS pg instance (g6e.2xlarge, 1x L40S 48 GB). Uploaded as run.sh next to
# probe9a_referee_shootout.py, probe8_hybrid_unembed_bridge.py, probe7_unembed_bridge_7b8b.py and
# probe5_llama_qwen_7b8b.py (imported for their helpers) and lib_xtransfer.py; infra.aws_pg.jobs.takehome_pilot syncs
# that folder and runs this file in it with PILOT_OUT (the instance's output directory, streamed to S3) and PILOT_PY.
# The four models are not read from the S3 weight cache: they download from the Hub over Xet (takehome_pilot has
# already called hf_online_setup()).
#
#   for f in probe9a_referee_shootout.py probe8_hybrid_unembed_bridge.py probe7_unembed_bridge_7b8b.py \
#            probe5_llama_qwen_7b8b.py lib_xtransfer.py; do
#     aws s3 cp studies/xtransfer/$f s3://pg-lineage-769063704696/code/xtransfer_p9a_shootout/ --profile fuelos --region us-east-1; done
#   aws s3 cp studies/xtransfer/run_p9a_aws.sh s3://pg-lineage-769063704696/code/xtransfer_p9a_shootout/run.sh --profile fuelos --region us-east-1
#   ./infra/aws_pg/pg run infra.aws_pg.jobs.takehome_pilot \
#       --args " --code-s3 s3://pg-lineage-769063704696/code/xtransfer_p9a_shootout/" \
#       --no-weights --type g6e.2xlarge --budget-min 360 --s3-prefix results/xtransfer/probe9a_shootout --detach --json
set -euo pipefail
: "${PILOT_OUT:?}" "${PILOT_PY:?}"
export HF_XET_HIGH_PERFORMANCE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=true
unset HF_HUB_DISABLE_XET

"$PILOT_PY" -m pip install -q -U brotli
"$PILOT_PY" -c "import torch, transformers, tokenizers, datasets, huggingface_hub, hf_xet, brotli; print('torch', torch.__version__, 'transformers', transformers.__version__, 'tokenizers', tokenizers.__version__, 'datasets', datasets.__version__, 'huggingface_hub', huggingface_hub.__version__, 'brotli', brotli.__version__, torch.cuda.get_device_name(0))"

# The whole pipeline on tiny random CPU models first, then the real data with no model (the overlap check and the
# HumanEval grader on all 164 canonical solutions), so a code, library-version or data error stops the job before any
# weights download.
"$PILOT_PY" probe9a_referee_shootout.py --dryrun-synthetic --out-dir "$PILOT_OUT/probe9a_dryrun" > "$PILOT_OUT/dryrun.log" 2>&1
echo "dry run complete"
"$PILOT_PY" probe9a_referee_shootout.py --preflight --out-dir "$PILOT_OUT/probe9a"
echo "preflight complete"

"$PILOT_PY" - <<'PY'
import time
from huggingface_hub import snapshot_download
for repo in ("NousResearch/Meta-Llama-3.1-8B", "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-4B-Base", "NousResearch/Meta-Llama-3.1-8B-Instruct"):
    t = time.time()
    path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"], max_workers=4)
    print(f"downloaded {repo} in {time.time() - t:.0f}s -> {path}", flush=True)
PY
df -h /opt/hf-cache | tail -1

"$PILOT_PY" probe9a_referee_shootout.py --out-dir "$PILOT_OUT/probe9a"
