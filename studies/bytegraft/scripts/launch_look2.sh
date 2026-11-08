#!/usr/bin/env bash
# The preliminary measurements, part 2 (SPEC v2.5 §8 L4 to L8, the agreement check G-TWIN, R1's defect), on one L40S, retrying while the shared G quota is full.
#
#   BG_LOG=<log file> bash studies/bytegraft/scripts/launch_look2.sh <attempt> twin
#   BG_LOG=<log file> bash studies/bytegraft/scripts/launch_look2.sh <attempt> fits [decode|tf] [next]
#
# Results land at results/bytegraft/look2/<attempt>/<part>/out/. The fits part scores by decode unless told otherwise: the teacher-forced
# scorer is cancelled for this set of rounds, and decode_tf refuses "same". These defaults are the job's own (--scorer decode,
# --bit-at next). No budget: the instance lives on the renewal.
set -u
: "${BG_LOG:?set BG_LOG to a log file path}"
cd "$(git rev-parse --show-toplevel)"
ATTEMPT=$1; PART=$2; SCORER=${3:-decode}; BIT=${4:-next}
B=s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/
W=models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer
ARGS=" --out /work/out --part $PART --bank-s3 $B --scorer $SCORER --bit-at $BIT"
bash infra/aws_pg/bg_launch.sh 180 120 infra.aws_pg.jobs.bytegraft_look2 --args "$ARGS" --type g6e.2xlarge,g6e.4xlarge \
  --weights $W --s3-prefix results/bytegraft/look2/$ATTEMPT/$PART
