#!/usr/bin/env bash
# Rehearsal of the round jobs on real models and the miniature bank `bank/mini_7` (8 items per task, throwaway seed).
# Never used for a claim. Each step resumes from the board at results/bytegraft/smoke/rehearsal_1/board/.
#
#   bash studies/bytegraft/scripts/rehearse.sh <log dir> r1a_5 r1b_1 r2_1
#
# Step names map to jobs by prefix: r1a* stage A, r1b* stage B, r2* round 2. A step stops the script on a non-zero STATUS.
# --budget-min is still required by `pg` until the renewal lease lands (HANDOFF.md, step 1). Stage A was killed at 7 h and
# again at 200 min while healthy, so give it room or build the lease first.
set -u
cd "$(git rev-parse --show-toplevel)"
LOGS=$1; shift
mkdir -p "$LOGS"
B=s3://pg-lineage-769063704696/results/bytegraft
W=models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--dolma2-tokenizer
COMMON="--out /work/out --season 1 --bank-s3 $B/bank/mini_7/season_1/ --board-s3 $B/smoke/rehearsal_1/board/ --rungs 100000,1000000 --guards picks --fit-steps 30 --fit-tokens 100000"
for name in "$@"; do
  case $name in
    r1a*) module=bytegraft_round1; extra="--stage A"; budget=600 ;;
    r1b*) module=bytegraft_round1; extra="--stage B"; budget=600 ;;
    r2*)  module=bytegraft_round2; extra=""; budget=900 ;;
    *) echo "unknown step $name"; exit 2 ;;
  esac
  P=results/bytegraft/smoke/rehearsal_1/$name
  BG_LOG=$LOGS/launch_$name.txt bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.$module --budget-min $budget \
    --type g6e.2xlarge,g6e.4xlarge --weights $W --s3-prefix $P --args " $extra $COMMON" 2>&1 | tail -1 | cut -c1-110
  until aws s3 ls s3://pg-lineage-769063704696/$P/STATUS --profile fuelos --region us-east-1 >/dev/null 2>&1; do sleep 30; done
  X=$(aws s3 cp s3://pg-lineage-769063704696/$P/STATUS - --profile fuelos --region us-east-1)
  echo "$name $X"
  aws s3 cp s3://pg-lineage-769063704696/$P/job.log - --profile fuelos --region us-east-1 2>/dev/null | tr '\r' '\n' \
    | grep -v -E '^Completed|^download:|^upload:|^Generating|examples/s|Loading checkpoint' | tail -14 | cut -c1-220
  [ "$X" = "exit=0" ] || exit 1
done
