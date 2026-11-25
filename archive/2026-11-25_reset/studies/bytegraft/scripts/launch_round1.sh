#!/usr/bin/env bash
# Round 1 (SPEC v2.6 §8), stage A or stage B: bytegraft_round1 on one L40S, retrying while the shared G quota is full.
#
#   BG_LOG=<log file> bash studies/bytegraft/scripts/launch_round1.sh <attempt> A|B <item-set folder, an S3 prefix>
#
# The item-set folder is required and named on every launch (stage A review C7): the season's folder built with the real seed, for
# example s3://pg-lineage-769063704696/results/bytegraft/bank/season_1/; the smoke folder only for a rehearsal.
#
# Stage A: references and the empty patch, the deciding-row check against look2's stored decode rows, the opening reads A1, A17, A18,
# A2, A3, A4, A5, A6, A13, O1, O2, then the eight items of §8 (swaps, α lines, the scalar, row and gains references, the forced parse,
# the Keep curve, the layer map with A16, the slice reads, the O reads, the neuron map). Stage B: Reset and masked fit around S50, F′,
# gains-only at the caps, and pre-registration 2 (freeze2.json). Each stage's `decode` reads run in the job and 1 to 3 workers, chosen
# from free GPU and host memory at the start of its reads and recorded under `readers` in stage_a.json and stage_b.json (SPEC §16, C48).
#
# What must exist first:
#   - the item-set folder $BANK (the third argument): dev, probe, guard_proxy, D_c, D_o, the word lists, published.jsonl, manifest.json, and scorer/ with
#     check_r1.jsonl, guards.json, rand_round.jsonl, execute_round.jsonl, lambada_round.jsonl and revisions.json (the job copies each);
#   - look2's stored decode rows at $TWIN (twin_S_decode.parquet, twin_F_decode.parquet), which stage A's deciding-row check reads;
#   - look2's metrics.json at $PLANTED: stage A's gate-row read (A6) takes R1's planted neurons from its key R1_defect.300.neurons;
#   - the four weight caches in $W (S, F, the dolma2 tokenizer Bolmo reads, and O, which the O reads of item 11 load);
#   - for stage B, stage A's results table at $BOARD (rounds/R1/stage_a.json), written there by a finished stage A of the same attempt.
#
# Results land at results/bytegraft/round1/<attempt>/<stage>/out/, the results table at $BOARD. No budget: the instance lives on
# the renewal.
set -u
: "${BG_LOG:?set BG_LOG to a log file path}"
cd "$(git rev-parse --show-toplevel)"
ATTEMPT=${1:?attempt}; STAGE=${2:?stage A or B}; BANK=${3:?the item-set folder, an S3 prefix ending in /}
case "$STAGE" in A|B) ;; *) echo "stage is A or B, not $STAGE"; exit 2;; esac
case "$BANK" in s3://*/) ;; *) echo "the item-set folder is an S3 prefix ending in /, not $BANK"; exit 2;; esac
R=s3://pg-lineage-769063704696/results/bytegraft
BG_TYPES=${BG_TYPES:-g6e.4xlarge,g6e.2xlarge}   # instance types in preference order (pg run --type); 4xlarge first for its 128 GB host (2026-11-09)
TWIN=$R/look2/1/twin/out/
PLANTED=$R/look2/1/twin/out/metrics.json
BOARD=$R/round1/$ATTEMPT/board/
W=models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--dolma2-tokenizer,models--allenai--OLMo-2-0425-1B
ARGS=" --stage $STAGE --out /work/out --season 1 --bank-s3 $BANK --board-s3 $BOARD --twin $TWIN --planted $PLANTED"
bash infra/aws_pg/bg_launch.sh 180 120 infra.aws_pg.jobs.bytegraft_round1 --args "$ARGS" --type "$BG_TYPES" \
  --weights $W --s3-prefix results/bytegraft/round1/$ATTEMPT/$STAGE
