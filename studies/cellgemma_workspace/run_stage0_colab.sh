#!/usr/bin/env bash
# Stage-0 Killer Diagnostic launcher for Colab Ultra (`./infra/colab/cb session up cw_s0 --min-vram 80 --idle-min 25`).
#
# Run on the remote Colab VM from the repository root:
#   bash studies/cellgemma_workspace/run_stage0_colab.sh results/cellgemma_workspace/stage0_v1
#
# Execution order:
#   1. Verify/install transformers >= 5.18 (required by google/cellgemma-e4b Gemma4ForCausalLM).
#   2. Gate 2.5 live-container preflight (`infra/preflight_gpu.py`) benchmarking 40.6 MB tokenizer.json
#      and running CUDA bfloat16 synthetic mini-Gemma4 parity BEFORE downloading 15.46 GB weights.
#   3. Live Stage-0 killer diagnostic on `google/cellgemma-e4b` (A100 80GB / G4 96GB) with fp32 Euler anchor.
#   4. Render zero-KeyError report to `$OUT/report.txt`.
set -euo pipefail

OUT="${1:?Usage: bash studies/cellgemma_workspace/run_stage0_colab.sh <out-dir>}"
mkdir -p "$OUT"
OUT_Q=$(printf '%q' "$OUT")

TF_BOOTSTRAP_CMD='python3 -c "import transformers; from packaging.version import Version; assert Version(transformers.__version__) >= Version(\"5.18.0.dev0\"), transformers.__version__; print(\"transformers OK:\", transformers.__version__)" || pip install -q --upgrade "git+https://github.com/huggingface/transformers.git" huggingface_hub safetensors'
DRYRUN_CMD="python3 -m studies.cellgemma_workspace.run_stage0_diagnostic --dryrun-synthetic --device cuda --dtype bfloat16 --out-dir ${OUT_Q}/dryrun_cuda_bf16"
PREFLIGHT_CMD="python3 infra/preflight_gpu.py --min-vram-gb 70 --min-disk-gb 50 --min-torch 2.6.0 --fix-torchvision --bench-hf-url https://huggingface.co/google/cellgemma-e4b/resolve/main/tokenizer.json --min-mbps 50 --dryrun-cmd \"${DRYRUN_CMD}\" --report ${OUT_Q}/preflight_report.json"
STAGE0_CMD="python3 -m studies.cellgemma_workspace.run_stage0_diagnostic --model-id google/cellgemma-e4b --device cuda --dtype bfloat16 --n-drugs 16 --n-ar-eval 4 --fp32-euler-anchor --resume --out-dir ${OUT_Q}"
REPORT_CMD="python3 -m studies.cellgemma_workspace.report_cw ${OUT_Q}/stage0_summary.json > ${OUT_Q}/report.txt"

nohup python3 infra/remote_worker.py \
  --state-dir "$OUT" \
  --log-file "$OUT/job.log" \
  --env HF_XET_HIGH_PERFORMANCE=1 \
  --step-name transformers_check --cmd "$TF_BOOTSTRAP_CMD" \
  --step-name gate25_preflight   --cmd "$PREFLIGHT_CMD" \
  --step-name stage0_cellgemma   --cmd "$STAGE0_CMD" \
  --step-name render_report      --cmd "$REPORT_CMD" \
  > "$OUT/worker.out" 2>&1 < /dev/null &

echo "CW1 Stage-0 worker pid=$! state_dir=$OUT"
