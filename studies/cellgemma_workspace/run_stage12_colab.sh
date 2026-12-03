#!/usr/bin/env bash
# Stage-1 & Stage-2 launcher for Colab Ultra (`./infra/colab/cb session up cw_s12 --min-vram 80 --idle-min 25`).
#
# Run on the remote Colab VM from the repository root:
#   bash studies/cellgemma_workspace/run_stage12_colab.sh results/cellgemma_workspace/s12_v1 [stage1|stage2|all]
#
# Execution order:
#   1. Verify/install transformers >= 5.18 (required by google/cellgemma-e4b Gemma4ForCausalLM)
#      plus anndata/scipy/safetensors/huggingface_hub for Parse_10K_PBMC_cytokines.h5ad & dong_2023.h5ad.
#   2. Gate 2.5 live-container preflight (`infra/preflight_gpu.py --min-vram-gb 70`) benchmarking
#      40.6 MB `tokenizer.json` and running CUDA bfloat16 synthetic mini-Gemma4 dryrun(s)
#      BEFORE downloading/loading 15.46 GB weights.
#   3. Run live Stage-1 Forced-J++ lens fit and/or Stage-2 CovariancePooledJDecode + Mode A/B
#      with `--resume` inside `infra/remote_worker.py` keepalive wrapper.
set -euo pipefail

OUT="${1:?Usage: bash studies/cellgemma_workspace/run_stage12_colab.sh <out-dir> [stage1|stage2|all]}"
MODE="${2:-all}"

case "$MODE" in
  stage1|stage2|all)
    ;;
  *)
    echo "ERROR: Invalid mode '$MODE'. Expected one of: stage1, stage2, all." >&2
    echo "Usage: bash studies/cellgemma_workspace/run_stage12_colab.sh <out-dir> [stage1|stage2|all]" >&2
    exit 2
    ;;
esac

STAGE1_DIR="${OUT}/stage1"
STAGE2_DIR="${OUT}/stage2"
mkdir -p "$OUT" "$STAGE1_DIR" "$STAGE2_DIR"

OUT_Q=$(printf '%q' "$OUT")
STAGE1_Q=$(printf '%q' "$STAGE1_DIR")
STAGE2_Q=$(printf '%q' "$STAGE2_DIR")

TF_DEPS_CMD='python3 -c "import transformers, anndata, safetensors, huggingface_hub, scipy; from packaging.version import Version; assert Version(transformers.__version__) >= Version(\"5.18.0.dev0\"), transformers.__version__; print(\"deps OK: transformers=\", transformers.__version__, \"anndata=\", anndata.__version__)" || pip install -q --upgrade "git+https://github.com/huggingface/transformers.git" huggingface_hub safetensors anndata scipy'

STAGE1_DRY_CMD="python3 -m studies.cellgemma_workspace.run_stage1_forced_jlens --dryrun-synthetic --device cuda --dtype bfloat16 --out-dir ${STAGE1_Q}/dryrun_cuda_bf16"
STAGE1_LIVE_CMD="python3 -m studies.cellgemma_workspace.run_stage1_forced_jlens --model-id google/cellgemma-e4b --device cuda --dtype bfloat16 --resume --out-dir ${STAGE1_Q}"

STAGE2_DRY_CMD="python3 -m studies.cellgemma_workspace.run_stage2_jdecode_bio --dryrun-synthetic --device cuda --dtype bfloat16 --stage1-dir ${STAGE1_Q}/dryrun_cuda_bf16 --out-dir ${STAGE2_Q}/dryrun_cuda_bf16"
STAGE2_LIVE_CMD="python3 -m studies.cellgemma_workspace.run_stage2_jdecode_bio --model-id google/cellgemma-e4b --device cuda --dtype bfloat16 --stage1-dir ${STAGE1_Q} --resume --out-dir ${STAGE2_Q}"

PREFLIGHT_DRY_CMD="$STAGE1_DRY_CMD"
if [[ "$MODE" == "stage2" ]]; then
  PREFLIGHT_DRY_CMD="$STAGE2_DRY_CMD"
fi
PREFLIGHT_DRY_Q=$(printf '%q' "$PREFLIGHT_DRY_CMD")
PREFLIGHT_CMD="python3 infra/preflight_gpu.py --min-vram-gb 70 --min-disk-gb 50 --min-torch 2.6.0 --fix-torchvision --bench-hf-url https://huggingface.co/google/cellgemma-e4b/resolve/main/tokenizer.json --min-mbps 50 --dryrun-cmd ${PREFLIGHT_DRY_Q} --report ${OUT_Q}/preflight_report.json"

WORKER_ARGS=(
  --state-dir "$OUT"
  --log-file "$OUT/job.log"
  --env HF_XET_HIGH_PERFORMANCE=1
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  --step-name transformers_and_deps_check --cmd "$TF_DEPS_CMD"
  --step-name gate25_preflight            --cmd "$PREFLIGHT_CMD"
)

if [[ "$MODE" == "all" ]]; then
  WORKER_ARGS+=(
    --step-name stage2_dryrun_cuda_bf16 --cmd "$STAGE2_DRY_CMD"
    --step-name stage1_live_cellgemma   --cmd "$STAGE1_LIVE_CMD"
    --step-name stage2_live_cellgemma   --cmd "$STAGE2_LIVE_CMD"
  )
elif [[ "$MODE" == "stage1" ]]; then
  WORKER_ARGS+=(
    --step-name stage1_live_cellgemma   --cmd "$STAGE1_LIVE_CMD"
  )
else
  WORKER_ARGS+=(
    --step-name stage2_live_cellgemma   --cmd "$STAGE2_LIVE_CMD"
  )
fi

nohup python3 infra/remote_worker.py "${WORKER_ARGS[@]}" > "${OUT}/worker.out" 2>&1 < /dev/null &
echo "CW1 Stage-1/2 worker pid=$! mode=${MODE} state_dir=${OUT_Q}"
