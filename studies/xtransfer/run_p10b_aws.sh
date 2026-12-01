#!/usr/bin/env bash
# Probe 10B on one AWS pg instance (g6e.2xlarge, 1x L40S 48 GB). Uploaded as run.sh next to
# probe10b_basefree_subtraction_matrix.py, probe8_hybrid_unembed_bridge.py, probe7_unembed_bridge_7b8b.py,
# probe5_llama_qwen_7b8b.py (imported for their helpers) and lib_xtransfer.py; infra.aws_pg.jobs.takehome_pilot syncs
# that folder and runs this file in it with PILOT_OUT (the instance's output directory, streamed to S3) and PILOT_PY.
# The eleven models are not read from the S3 weight cache: they download from the Hub over Xet (takehome_pilot has
# already called hf_online_setup()).
#
#   for f in probe10b_basefree_subtraction_matrix.py probe8_hybrid_unembed_bridge.py probe7_unembed_bridge_7b8b.py \
#            probe5_llama_qwen_7b8b.py lib_xtransfer.py; do
#     aws s3 cp studies/xtransfer/$f s3://pg-lineage-769063704696/code/xtransfer_p10b_subtraction_run4/ --profile fuelos --region us-east-1; done
#   aws s3 cp studies/xtransfer/run_p10b_aws.sh s3://pg-lineage-769063704696/code/xtransfer_p10b_subtraction_run4/run.sh --profile fuelos --region us-east-1
#   ./infra/aws_pg/pg run infra.aws_pg.jobs.takehome_pilot \
#       --args " --code-s3 s3://pg-lineage-769063704696/code/xtransfer_p10b_subtraction_run4/" \
#       --no-weights --type g6e.2xlarge --budget-min 300 --s3-prefix results/xtransfer/probe10b_subtraction_run4 --detach --json
set -euo pipefail
: "${PILOT_OUT:?}" "${PILOT_PY:?}"
export HF_XET_HIGH_PERFORMANCE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=true
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1      # every line reaches the log when it is printed; a fatal signal prints the stack
unset HF_HUB_DISABLE_XET

"$PILOT_PY" -m pip install -q -U brotli
"$PILOT_PY" -c "import torch, transformers, tokenizers, datasets, huggingface_hub, hf_xet, brotli; print('torch', torch.__version__, 'transformers', transformers.__version__, 'tokenizers', tokenizers.__version__, 'datasets', datasets.__version__, 'huggingface_hub', huggingface_hub.__version__, 'brotli', brotli.__version__, torch.cuda.get_device_name(0))"

# The whole pipeline on tiny random CPU models first, then the eleven real tokenizers with no weights (chat prompts,
# stop tokens, shared-token counts; it fails if a donor pair tokenizes differently or the checkpoints of one family
# read different plain-prompt ids), so a code or library-version error stops the job before any weights download.
"$PILOT_PY" probe10b_basefree_subtraction_matrix.py --dryrun-synthetic --out-dir "$PILOT_OUT/probe10b_dryrun" > "$PILOT_OUT/dryrun.log" 2>&1 \
    || { echo "dry run FAILED"; tail -60 "$PILOT_OUT/dryrun.log"; exit 1; }
echo "dry run complete"
mkdir -p "$PILOT_OUT/probe10b"
"$PILOT_PY" probe10b_basefree_subtraction_matrix.py --check-tokens --out-dir "$PILOT_OUT/probe10b" > "$PILOT_OUT/probe10b/probe10b_tokens.json"
echo "token check complete"

"$PILOT_PY" - <<'PY'
import time
from huggingface_hub import snapshot_download
import probe10b_basefree_subtraction_matrix as P
for repo in P.all_models():
    t = time.time()
    path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"], max_workers=4)
    print(f"downloaded {repo} in {time.time() - t:.0f}s -> {path}", flush=True)
PY
df -h /opt/hf-cache | tail -1

# One process: part 1 (the unmodified models, every pair on a few items with the KV caches filled to their limit, every
# pair in full; probe10b_summary.json is rewritten after every arm and every pair), then part 2. Its output goes to
# the job log and to probe10b/run.log, which is streamed to S3 with the results. If it fails, the exit code, the end
# of that log (the traceback), the host memory and the kernel's out-of-memory lines are printed and the job fails.
free -g | sed -n 1,2p
set +e
"$PILOT_PY" probe10b_basefree_subtraction_matrix.py --out-dir "$PILOT_OUT/probe10b" 2>&1 | tee "$PILOT_OUT/probe10b/run.log"
rc=${PIPESTATUS[0]}
set -e
if [ "$rc" -ne 0 ]; then
    echo "probe10b FAILED with exit code $rc; the end of its log:"
    tail -60 "$PILOT_OUT/probe10b/run.log"
    free -g | sed -n 1,2p
    dmesg -T 2>/dev/null | grep -i -E "out of memory|oom-kill|killed process" | tail -5 || true
    exit "$rc"
fi
echo "probe10b complete"
