#!/usr/bin/env bash
# Rehearsal of the round jobs on real models and a miniature item-set folder (8 items per task, throwaway seed). Never used for a claim.
# It runs on a fresh results table, as the real round 1 will: rehearsal_1's table predates C43 to C53 (no strict columns, no margins,
# none of C49's rows). The three places, overridable from the environment, each relative to $B:
#   BOARD  results-table root, default smoke/rehearsal_2/board/
#   STEPS  step prefix, default smoke/rehearsal_2 (a step's output goes to $STEPS/<name>)
#   BANK   item-set folder, default bank/mini_8/season_1/: mini_7's files with smoke_8's whole d_o.jsonl (20,000 rows), probe.jsonl and
#          revisions.json, so stage A reads every row of the shard pre-registration 1 names (2026-11-09: bank/mini_7 kept the first
#          2,000 rows of d_o.jsonl and hid the row-517 read fault of smoke 8's file).
# The table is seeded with rounds/R1/published_reads.json and forced_reads.json from smoke/rehearsal_1/board/, the reads of 2026-11-06
# (about 3 GPU-hours a resumed stage A does not repeat; `Job.once` takes a file already there). Their code has not changed since in
# what it computes (git log, 2026-11-09): `published_reads` is unchanged since 130adbf5f, `forced_read`'s one later change (86b461bd6)
# is docstring words; of what they call, `totals` gains columns for teacher-forced rows only, `run_decode` gains parameters whose
# defaults keep the old call, decode reads may run in worker processes with the same scorer per item, and the suite-pin change of
# c34838eaf does not reach CUTE, a single task. mini_8 keeps mini_7's dev.jsonl and published.jsonl, the items those reads ran on.
#
#   bash studies/bytegraft/scripts/rehearse.sh <log dir> r1a_1 r1b_1 r2_1
#
# Step names map to jobs by prefix: r1a* stage A, r1b* stage B, r2* round 2. A step stops the script on a non-zero STATUS.
# No budget: the instance lives on the renewal (run_job.sh), since the two kills of a healthy stage A on 2026-11-07.
#
# What it passes, so stage A runs the code paths of the real round 1 (scripts/launch_round1.sh):
#   - the four weight caches of launch_round1.sh in $W: S, F, the dolma2 tokenizer Bolmo reads, and O, which the O reads of stage A
#     item 11 load;
#   - to bytegraft_round1 (r1a*, r1b*), as launch_round1.sh does: `--twin`, look2's stored decode rows of S and F on the 1,200
#     published items, against which stage A's look2 comparison is recorded; and `--planted`, look2's metrics.json, from which A6 (the
#     read that zeroes the gate_proj rows of R1's planted neurons) takes the 300 neurons under R1_defect.300.neurons.
#     bytegraft_round2 accepts neither argument; it runs its default arms, the kept set of the round 2 cut of 2026-11-09 (JOURNAL.md),
#     as the real round 2 will. The miniature folder's published.jsonl is the file look2 read from bank/smoke_7
#     (same S3 ETag on 2026-11-08), so the 1,200 are the same items.
# What only the rehearsal changes: the miniature item-set folder, the results table above, --rungs 100000,1000000 in place of the
# full list of patch sizes, --guards picks, fits cut to --fit-steps 30 and --fit-tokens 100000, and stage A's copy map cut to
# --copy-candidates 20 per list (2026-11-09: 300 candidates took 57 minutes in r1a_2; A18 stays at full size).
set -u
cd "$(git rev-parse --show-toplevel)"
LOGS=$1; shift
mkdir -p "$LOGS"
B=s3://pg-lineage-769063704696/results/bytegraft
BG_TYPES=${BG_TYPES:-g6e.4xlarge,g6e.2xlarge}   # instance types in preference order (pg run --type); 4xlarge first for its 128 GB host (2026-11-09)
BOARD=${BOARD:-smoke/rehearsal_2/board/}
STEPS=${STEPS:-smoke/rehearsal_2}
BANK=${BANK:-bank/mini_8/season_1/}
W=models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--dolma2-tokenizer,models--allenai--OLMo-2-0425-1B
TWIN=$B/look2/1/twin/out/
PLANTED=$B/look2/1/twin/out/metrics.json
COMMON="--out /work/out --season 1 --bank-s3 $B/$BANK --board-s3 $B/$BOARD --rungs 100000,1000000 --guards picks --fit-steps 30 --fit-tokens 100000"
for name in "$@"; do
  case $name in
    r1a*) module=bytegraft_round1; extra="--stage A --twin $TWIN --planted $PLANTED --copy-candidates 20" ;;
    r1b*) module=bytegraft_round1; extra="--stage B --twin $TWIN --planted $PLANTED" ;;
    r2*)  module=bytegraft_round2; extra="" ;;
    *) echo "unknown step $name"; exit 2 ;;
  esac
  P=results/bytegraft/$STEPS/$name
  BG_LOG=$LOGS/launch_$name.txt bash infra/aws_pg/bg_launch.sh 180 120 infra.aws_pg.jobs.$module \
    --type "$BG_TYPES" --weights $W --s3-prefix $P --args " $extra $COMMON" 2>&1 | tail -1 | cut -c1-110
  grep -q '"instance_id"' "$LOGS/launch_$name.txt" || { echo "$name did not launch in 6 h; stopping"; exit 1; }
  until aws s3 ls s3://pg-lineage-769063704696/$P/STATUS --profile fuelos --region us-east-1 >/dev/null 2>&1; do sleep 30; done
  X=$(aws s3 cp s3://pg-lineage-769063704696/$P/STATUS - --profile fuelos --region us-east-1)
  echo "$name $X"
  aws s3 cp s3://pg-lineage-769063704696/$P/job.log - --profile fuelos --region us-east-1 2>/dev/null | tr '\r' '\n' \
    | grep -v -E '^Completed|^download:|^upload:|^Generating|examples/s|Loading checkpoint' | tail -14 | cut -c1-220
  [ "$X" = "exit=0" ] || exit 1
done
