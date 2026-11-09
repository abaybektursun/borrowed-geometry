#!/usr/bin/env bash
# Rehearsal of the round jobs on real models and the miniature item-set folder `bank/mini_7` (8 items per task, throwaway seed).
# Never used for a claim. Each step resumes from the results table at results/bytegraft/smoke/rehearsal_1/board/, where
# rounds/R1/published_reads.json and forced_reads.json are already saved, about 3 GPU-hours a resumed stage A does not repeat.
#
#   bash studies/bytegraft/scripts/rehearse.sh <log dir> r1a_5 r1b_1 r2_1
#
# Step names map to jobs by prefix: r1a* stage A, r1b* stage B, r2* round 2. A step stops the script on a non-zero STATUS.
# No budget: the instance lives on the renewal (run_job.sh), since the two kills of a healthy stage A on 2026-11-07.
#
# What it passes, so stage A runs the code paths of the real round 1 (scripts/launch_round1.sh):
#   - the four weight caches of launch_round1.sh in $W: S, F, the dolma2 tokenizer Bolmo reads, and O, which the O reads of stage A
#     item 11 load;
#   - to bytegraft_round1 (r1a*, r1b*), as launch_round1.sh does: `--twin`, look2's stored decode rows of S and F on the 1,200
#     published items, against which stage A's deciding-row check compares `_decide`; and `--planted`, look2's metrics.json, from
#     which A6 (the read that zeroes the gate_proj rows of R1's planted neurons) takes the 300 neurons under R1_defect.300.neurons.
#     bytegraft_round2 accepts neither argument. The miniature folder's published.jsonl is the file look2 read from bank/smoke_7
#     (same S3 ETag on 2026-11-08), so the 1,200 are the same items.
# What only the rehearsal changes: the miniature item-set folder, the results table above, --rungs 100000,1000000 in place of the
# full list of patch sizes, --guards picks, and fits cut to --fit-steps 30 and --fit-tokens 100000.
set -u
cd "$(git rev-parse --show-toplevel)"
LOGS=$1; shift
mkdir -p "$LOGS"
B=s3://pg-lineage-769063704696/results/bytegraft
W=models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--dolma2-tokenizer,models--allenai--OLMo-2-0425-1B
TWIN=$B/look2/1/twin/out/
PLANTED=$B/look2/1/twin/out/metrics.json
COMMON="--out /work/out --season 1 --bank-s3 $B/bank/mini_7/season_1/ --board-s3 $B/smoke/rehearsal_1/board/ --rungs 100000,1000000 --guards picks --fit-steps 30 --fit-tokens 100000"
for name in "$@"; do
  case $name in
    r1a*) module=bytegraft_round1; extra="--stage A --twin $TWIN --planted $PLANTED" ;;
    r1b*) module=bytegraft_round1; extra="--stage B --twin $TWIN --planted $PLANTED" ;;
    r2*)  module=bytegraft_round2; extra="" ;;
    *) echo "unknown step $name"; exit 2 ;;
  esac
  P=results/bytegraft/smoke/rehearsal_1/$name
  BG_LOG=$LOGS/launch_$name.txt bash infra/aws_pg/bg_launch.sh 180 120 infra.aws_pg.jobs.$module \
    --type g6e.2xlarge,g6e.4xlarge --weights $W --s3-prefix $P --args " $extra $COMMON" 2>&1 | tail -1 | cut -c1-110
  grep -q '"instance_id"' "$LOGS/launch_$name.txt" || { echo "$name did not launch in 6 h; stopping"; exit 1; }
  until aws s3 ls s3://pg-lineage-769063704696/$P/STATUS --profile fuelos --region us-east-1 >/dev/null 2>&1; do sleep 30; done
  X=$(aws s3 cp s3://pg-lineage-769063704696/$P/STATUS - --profile fuelos --region us-east-1)
  echo "$name $X"
  aws s3 cp s3://pg-lineage-769063704696/$P/job.log - --profile fuelos --region us-east-1 2>/dev/null | tr '\r' '\n' \
    | grep -v -E '^Completed|^download:|^upload:|^Generating|examples/s|Loading checkpoint' | tail -14 | cut -c1-220
  [ "$X" = "exit=0" ] || exit 1
done
