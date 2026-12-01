#!/usr/bin/env bash
# Probe 10A on one AWS pg instance (g6e.2xlarge, 1x L40S 48 GB). Uploaded as run.sh next to
# probe10a_spectral_law.py, probe9a_referee_shootout.py, probe8_hybrid_unembed_bridge.py, probe7_unembed_bridge_7b8b.py,
# probe5_llama_qwen_7b8b.py (imported for their helpers) and lib_xtransfer.py; infra.aws_pg.jobs.takehome_pilot syncs
# that folder and runs this file in it with PILOT_OUT (the instance's output directory, streamed to S3) and PILOT_PY.
# The seven models are not read from the S3 weight cache: they download from the Hub over Xet (takehome_pilot has
# already called hf_online_setup()).
#
#   for f in probe10a_spectral_law.py probe9a_referee_shootout.py probe8_hybrid_unembed_bridge.py \
#            probe7_unembed_bridge_7b8b.py probe5_llama_qwen_7b8b.py lib_xtransfer.py; do
#     aws s3 cp studies/xtransfer/$f s3://pg-lineage-769063704696/code/xtransfer_p10a_spectral_run3/ --profile fuelos --region us-east-1; done
#   aws s3 cp studies/xtransfer/run_p10a_aws.sh s3://pg-lineage-769063704696/code/xtransfer_p10a_spectral_run3/run.sh --profile fuelos --region us-east-1
#   ./infra/aws_pg/pg run infra.aws_pg.jobs.takehome_pilot \
#       --args " --code-s3 s3://pg-lineage-769063704696/code/xtransfer_p10a_spectral_run3/" \
#       --no-weights --type g6e.2xlarge --budget-min 300 --s3-prefix results/xtransfer/probe10a_spectral_run3 --detach --json
set -euo pipefail
: "${PILOT_OUT:?}" "${PILOT_PY:?}"
export HF_XET_HIGH_PERFORMANCE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=true
unset HF_HUB_DISABLE_XET

"$PILOT_PY" -m pip install -q -U brotli
"$PILOT_PY" -c "import torch, transformers, tokenizers, datasets, huggingface_hub, hf_xet, brotli; print('torch', torch.__version__, 'transformers', transformers.__version__, 'tokenizers', tokenizers.__version__, 'datasets', datasets.__version__, 'huggingface_hub', huggingface_hub.__version__, 'brotli', brotli.__version__, torch.cuda.get_device_name(0))"

# The whole pipeline on tiny random CPU models first, then the real data with no model (the HumanEval grader on all 164
# canonical solutions) and the three pairs' token maps from the tokenizers alone, so a code, library-version or data
# error stops the job before any weights download.
"$PILOT_PY" probe10a_spectral_law.py --dryrun-synthetic --out-dir "$PILOT_OUT/probe10a_dryrun" > "$PILOT_OUT/dryrun.log" 2>&1
echo "dry run complete"
"$PILOT_PY" probe10a_spectral_law.py --preflight --out-dir "$PILOT_OUT/probe10a"
echo "preflight complete"
"$PILOT_PY" probe10a_spectral_law.py --check-tokens --out-dir "$PILOT_OUT/probe10a" | tee "$PILOT_OUT/probe10a/probe10a_tokens.json"

"$PILOT_PY" - <<'PY'
import time
from huggingface_hub import snapshot_download
import probe10a_spectral_law as P
for repo in dict.fromkeys(m for p in P.PAIRS.values() for m in (p["target"], p["spec"], p["base"])):
    t = time.time()
    path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"], max_workers=4)
    print(f"downloaded {repo} in {time.time() - t:.0f}s -> {path}", flush=True)
PY
df -h /opt/hf-cache | tail -1

# The real models on 14 items with 16 new tokens: every pair, arm and instrument once, so an error in the last pair
# stops the job now and not after the first two pairs have run. Pair A's prose gate (perplexity and KL of the ridge
# readouts on prose, computed before any arm decodes) stops the job here if it fails.
"$PILOT_PY" probe10a_spectral_law.py --smoke --out-dir "$PILOT_OUT/probe10a_smoke" > "$PILOT_OUT/smoke.log" 2>&1 \
    || { echo "smoke run FAILED"; tail -40 "$PILOT_OUT/smoke.log"; exit 1; }
echo "smoke run complete"
grep "prose gate" "$PILOT_OUT/smoke.log"
tail -3 "$PILOT_OUT/smoke.log"

"$PILOT_PY" probe10a_spectral_law.py --out-dir "$PILOT_OUT/probe10a"
