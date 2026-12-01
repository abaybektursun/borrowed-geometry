#!/usr/bin/env bash
# Probe 9B on one AWS pg instance (g6e.2xlarge, 1x L40S 48 GB). Uploaded as run.sh next to
# probe9b_failure_predictor_10pairs.py, probe8_hybrid_unembed_bridge.py, probe7_unembed_bridge_7b8b.py,
# probe5_llama_qwen_7b8b.py (imported for their helpers) and lib_xtransfer.py; infra.aws_pg.jobs.takehome_pilot syncs
# that folder and runs this file in it with PILOT_OUT (the instance's output directory, streamed to S3), PILOT_PY and
# PG_S3_PREFIX. The nine models are not read from the S3 weight cache: they download from the Hub over Xet
# (takehome_pilot has already called hf_online_setup()).
#
#   for f in probe9b_failure_predictor_10pairs.py probe8_hybrid_unembed_bridge.py probe7_unembed_bridge_7b8b.py \
#            probe5_llama_qwen_7b8b.py lib_xtransfer.py; do
#     aws s3 cp studies/xtransfer/$f s3://pg-lineage-769063704696/code/xtransfer_p9b_10pairs/ --profile fuelos --region us-east-1; done
#   aws s3 cp studies/xtransfer/run_p9b_aws.sh s3://pg-lineage-769063704696/code/xtransfer_p9b_10pairs/run.sh --profile fuelos --region us-east-1
#   ./infra/aws_pg/pg run infra.aws_pg.jobs.takehome_pilot \
#       --args " --code-s3 s3://pg-lineage-769063704696/code/xtransfer_p9b_10pairs/" \
#       --no-weights --type g6e.2xlarge --budget-min 300 --s3-prefix results/xtransfer/probe9b_10pairs --detach --json
set -euo pipefail
: "${PILOT_OUT:?}" "${PILOT_PY:?}" "${PG_S3_PREFIX:?}"
export HF_XET_HIGH_PERFORMANCE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=true
unset HF_HUB_DISABLE_XET
PREREG="s3://pg-lineage-769063704696/$PG_S3_PREFIX/prereg"

"$PILOT_PY" -m pip install -q -U brotli
"$PILOT_PY" -c "import torch, transformers, tokenizers, datasets, huggingface_hub, hf_xet, brotli, scipy; assert hasattr(transformers, 'Olmo2ForCausalLM'); print('torch', torch.__version__, 'transformers', transformers.__version__, 'tokenizers', tokenizers.__version__, 'datasets', datasets.__version__, 'huggingface_hub', huggingface_hub.__version__, 'brotli', brotli.__version__, 'scipy', scipy.__version__, torch.cuda.get_device_name(0))"

# The three phases on tiny random CPU models of the five transformers classes first, then the correlation code against
# scipy, so a code or library-version error stops the job before any weights download.
"$PILOT_PY" probe9b_failure_predictor_10pairs.py --dryrun-synthetic --out-dir "$PILOT_OUT/probe9b_dryrun" > "$PILOT_OUT/dryrun.log" 2>&1
echo "dry run complete"
"$PILOT_PY" - <<'PY'
import numpy as np
from scipy import stats
import probe9b_failure_predictor_10pairs as P
rng = np.random.default_rng(0)
for n in (10, 10, 10, 6):
    x, y = rng.normal(size=n), rng.normal(size=n).round(1)
    y[1] = y[0]
    c, pr, sr = P.corr(x, y), stats.pearsonr(x, y), stats.spearmanr(x, y)
    assert abs(c["pearson_r"] - pr.statistic) < 1e-9 and abs(c["pearson_p"] - pr.pvalue) < 1e-6, (c, pr)
    assert abs(c["spearman_rho"] - sr.statistic) < 1e-9 and abs(c["spearman_p"] - sr.pvalue) < 1e-6, (c, sr)
print("corr matches scipy.stats.pearsonr and scipy.stats.spearmanr")
PY

"$PILOT_PY" - <<'PY'
import time
from huggingface_hub import snapshot_download
import probe9b_failure_predictor_10pairs as P
for repo in sorted({m for p in P.PAIRS for m in P.models_of(p)}):
    t = time.time()
    path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"], max_workers=4)
    print(f"downloaded {repo} in {time.time() - t:.0f}s -> {path}", flush=True)
PY
df -h /opt/hf-cache | tail -1

"$PILOT_PY" probe9b_failure_predictor_10pairs.py --out-dir "$PILOT_OUT/probe9b" --prereg-s3 "$PREREG/"

# The copy of the phase-1 file that S3 received before phase 2 against the file phase 3 scored.
echo "sha256 of the S3 copy:   $(aws s3 cp "$PREREG/phase1_preregistered_predictions.json" - --region us-east-1 | sha256sum | cut -d' ' -f1)"
echo "sha256 recorded locally: $(cut -d' ' -f1 "$PILOT_OUT/probe9b/phase1_preregistered_predictions.sha256")"
# (The object's LastModified is read from the laptop: the instance role has no s3:ListBucketVersions.)
