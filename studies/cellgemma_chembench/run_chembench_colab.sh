#!/usr/bin/env bash
# End-to-end CellGemma Chemistry Benchmark (CB1) launcher for Colab Ultra (`./infra/colab/cb`).
#
# Run on the remote Colab VM from the repository root:
#   bash studies/cellgemma_chembench/run_chembench_colab.sh results/cellgemma_chembench/run_v1
#
# Steps:
#   1. Verify/install transformers >= 5.18 + rdkit, pyarrow, scikit-learn, scipy, anndata, safetensors.
#   2. Gate-2.5 live-container GPU preflight (`infra/preflight_gpu.py --min-vram-gb 70`) running
#      the CUDA bfloat16 synthetic mini-Gemma4 dryrun BEFORE downloading 15.46 GB weights.
#   3. Run live CB1 benchmark across all 5 hypotheses (`H_CB1`..`H_CB5`) with `--fp32-euler-anchor --resume`.
set -euo pipefail

OUT="${1:?Usage: bash studies/cellgemma_chembench/run_chembench_colab.sh <out-dir>}"
mkdir -p "$OUT"
OUT_Q=$(printf '%q' "$OUT")

DEPS_CMD='python3 -c "import transformers, rdkit, pyarrow, sklearn, scipy, anndata, safetensors, huggingface_hub, pytest; from packaging.version import Version; assert Version(transformers.__version__) >= Version(\"5.18.0.dev0\"), transformers.__version__; print(\"CB1 deps OK: transformers=\", transformers.__version__, \"rdkit=\", rdkit.__version__)" || pip install -q --upgrade "git+https://github.com/huggingface/transformers.git" rdkit pyarrow scikit-learn scipy anndata safetensors huggingface_hub pytest'

RDKIT_TEST_CMD="python3 -m pytest -v studies/cellgemma_chembench/tests/test_chembench_gate2.py"

DRY_CMD="python3 -m studies.cellgemma_chembench.run_chembench_colab --dryrun-synthetic --device cuda --dtype bfloat16 --out-dir ${OUT_Q}/dryrun_cuda_bf16"
DRY_Q=$(printf '%q' "$DRY_CMD")

PREFLIGHT_CMD="python3 infra/preflight_gpu.py --min-vram-gb 70 --min-disk-gb 45 --min-torch 2.6.0 --fix-torchvision --bench-hf-url https://huggingface.co/google/cellgemma-e4b/resolve/main/tokenizer.json --min-mbps 40 --dryrun-cmd ${DRY_Q} --report ${OUT_Q}/preflight_report.json"

LIVE_CMD="python3 -m studies.cellgemma_chembench.run_chembench_colab --model-id google/cellgemma-e4b --device cuda --dtype bfloat16 --fp32-euler-anchor --n-ar-compounds 24 --n-name-vs-smiles 48 --n-relp-compounds 20 --resume --cache-dir /tmp/cb1_data_cache --out-dir ${OUT_Q}"

nohup python3 infra/remote_worker.py \
  --state-dir "$OUT" \
  --log-file "$OUT/job.log" \
  --env HF_XET_HIGH_PERFORMANCE=1 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --step-name cb1_deps_check       --cmd "$DEPS_CMD" \
  --step-name cb1_gate2_rdkit_test --cmd "$RDKIT_TEST_CMD" \
  --step-name cb1_gate25_preflight --cmd "$PREFLIGHT_CMD" \
  --step-name cb1_live_benchmark   --cmd "$LIVE_CMD" \
  > "${OUT}/worker.out" 2>&1 < /dev/null &

echo "CB1 worker pid=$! state_dir=${OUT_Q}"
