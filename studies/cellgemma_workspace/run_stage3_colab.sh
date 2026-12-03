#!/usr/bin/env bash
# Stage-3 Mechanistic Reliance Shaping (J-MRS) launcher for Colab Ultra
# (`./infra/colab/cb session up cw_s3 --min-vram 80 --idle-min 25`).
#
# Run on the remote Colab VM from the repository root:
#   bash studies/cellgemma_workspace/run_stage3_colab.sh results/cellgemma_workspace/stage3_v1 [stage0_summary.json]
#
# Execution order:
#   1. Verify/install transformers >= 5.18 (required by google/cellgemma-e4b Gemma4ForCausalLM).
#   2. Gate 2.5 CUDA bfloat16 synthetic dryrun of Stage-3 J-MRS (4 arms + L1..L4-PLE audit)
#      BEFORE downloading/training on 15.46 GB weights.
#   3. Live Stage-3 J-MRS LoRA shaping (r=16, alpha=32, FP32MasterAdamW, SDPA MATH,
#      gradient_checkpointing use_reentrant=False, L1..L4 + L4-PLE circumvention audit)
#      with automatic nuisance-target selection from Stage-0 G3.3 (`auto`).
#   4. Render 300-DPI publication figures into `$OUT/figures/`.
set -euo pipefail

OUT="${1:?Usage: bash studies/cellgemma_workspace/run_stage3_colab.sh <out-dir> [stage0-summary.json]}"
STAGE0_SUMMARY="${2:-results/cellgemma_workspace/stage0_v1/stage0_summary.json}"
mkdir -p "$OUT"
OUT_Q=$(printf '%q' "$OUT")

STAGE0_FLAG=""
if [ -f "$STAGE0_SUMMARY" ]; then
  STAGE0_Q=$(printf '%q' "$STAGE0_SUMMARY")
  STAGE0_FLAG="--stage0-summary ${STAGE0_Q}"
fi

TF_BOOTSTRAP_CMD='python3 -c "import transformers; from packaging.version import Version; assert Version(transformers.__version__) >= Version(\"5.18.0.dev0\"), transformers.__version__; print(\"transformers OK:\", transformers.__version__)" || pip install -q --upgrade "git+https://github.com/huggingface/transformers.git" huggingface_hub safetensors'
DRYRUN_CMD="python3 -m studies.cellgemma_workspace.run_stage3_jmrs_shaping --dryrun-synthetic --device cuda --dtype bfloat16 --nuisance-target auto --steps 3 --batch-size 8 --out-dir ${OUT_Q}/dryrun_cuda_bf16"
STAGE3_CMD="python3 -m studies.cellgemma_workspace.run_stage3_jmrs_shaping --model-id google/cellgemma-e4b --device cuda --dtype bfloat16 --nuisance-target auto ${STAGE0_FLAG} --lora-rank 16 --lora-alpha 32 --target-layers default --steps 24 --batch-size 8 --lr 2e-4 --resume --out-dir ${OUT_Q}"
PLOT_CMD="python3 -m studies.cellgemma_workspace.plot_cw_figures --results-root results/cellgemma_workspace --stage3-summary ${OUT_Q}/stage3_summary.json --out-dir ${OUT_Q}/figures"

nohup python3 infra/remote_worker.py \
  --state-dir "$OUT" \
  --log-file "$OUT/job.log" \
  --env HF_XET_HIGH_PERFORMANCE=1 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --step-name transformers_check      --cmd "$TF_BOOTSTRAP_CMD" \
  --step-name stage3_dryrun_cuda_bf16 --cmd "$DRYRUN_CMD" \
  --step-name stage3_jmrs_cellgemma   --cmd "$STAGE3_CMD" \
  --step-name render_figures          --cmd "$PLOT_CMD" \
  > "$OUT/worker.out" 2>&1 < /dev/null &

echo "CW1 Stage-3 worker pid=$! state_dir=$OUT"
