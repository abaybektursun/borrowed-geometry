#!/usr/bin/env bash
# The GPU smoke test (SPEC §13.3, the sample check every round runs first): bytegraft_gpu_smoke on one L40S, retrying while the shared
# G quota is full. Every helper of the editor's library, every scorer, and every read of round 1's stage A, stage B and round 2, once,
# at tiny size, each a named test; out/metrics.json holds each test's status, seconds, inputs and, for a failed one, its traceback. The
# job exits 1 when any test failed. Nothing it writes is a result.
#
#   BG_LOG=<log file> bash studies/bytegraft/scripts/launch_gpu_smoke.sh <attempt> <item-set folder, an S3 prefix ending in /> [tests]
#
# [tests], a comma list with no spaces, runs those tests and every test they need (--tests); the rest read "not selected".
# tool.term_effect and tool.term_reads read a stored low-rank commit: BG_LOWRANK_COMMIT, an S3 prefix ending in /, default the job's
# (m1m_lora_lr1e-4_1's commit 1).
#
# It passes what round 1 passes (scripts/launch_round1.sh): the four weight caches, `--twin` (look2's stored decode rows) and
# `--planted` (look2's metrics.json). What only the smoke test sets: one patch size (--rungs 100000), --guards picks, fits of 5 steps
# and 5,000 tokens (F′'s dense fit then takes about 4 steps); the item-set folder is cut inside the job (the module docstring).
# Results land at results/bytegraft/gpu_smoke/<attempt>/out/. No budget: the instance lives on the renewal.
set -u
: "${BG_LOG:?set BG_LOG to a log file path}"
cd "$(git rev-parse --show-toplevel)"
ATTEMPT=${1:?attempt}; BANK=${2:?the item-set folder, an S3 prefix ending in /}; TESTS=${3:-}
case "$BANK" in s3://*/) ;; *) echo "the item-set folder is an S3 prefix ending in /, not $BANK"; exit 2;; esac
R=s3://pg-lineage-769063704696/results/bytegraft
BG_TYPES=${BG_TYPES:-g6e.4xlarge,g6e.2xlarge}   # instance types in preference order (pg run --type); 4xlarge first for its 128 GB host (2026-11-09)
TWIN=$R/look2/1/twin/out/
PLANTED=$R/look2/1/twin/out/metrics.json
W=models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--dolma2-tokenizer,models--allenai--OLMo-2-0425-1B
ARGS=" --out /work/out --season 1 --bank-s3 $BANK --twin $TWIN --planted $PLANTED --rungs 100000 --guards picks --fit-steps 5 --fit-tokens 5000"
if [ -n "$TESTS" ]; then ARGS="$ARGS --tests $TESTS"; fi
if [ -n "${BG_LOWRANK_COMMIT:-}" ]; then ARGS="$ARGS --lowrank-commit $BG_LOWRANK_COMMIT"; fi
bash infra/aws_pg/bg_launch.sh 180 120 infra.aws_pg.jobs.bytegraft_gpu_smoke --args "$ARGS" --type "$BG_TYPES" \
  --weights $W --s3-prefix results/bytegraft/gpu_smoke/$ATTEMPT
