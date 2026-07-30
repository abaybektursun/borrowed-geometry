#!/usr/bin/env bash
# Autonomous final closeout: wait for all work to drain, then aggregate → render → figures → gate.
#
# This exists so the program finishes without a human in the loop. It waits on two conditions that are
# both necessary — an empty queue means nothing is left to LAUNCH, and no live pg instances means
# nothing is left RUNNING. Either alone is insufficient: the queue empties the moment the last job is
# launched, hours before it finishes.
#
# It then runs the aggregation with EVERY shard discovered (the launcher globs the prefix namespace, so
# the u3c re-measurements and the census fix are picked up without being named here), renders the MAP,
# regenerates the figures, and runs the completeness gate. The gate's non-zero exit is preserved in the
# log rather than swallowed: `pending > 0` at the end is a fact about the program, not a script error.
#
#   nohup ./infra/aws_pg/plenum_finish.sh /tmp/q2.txt > /tmp/finish.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
Q="${1:?usage: plenum_finish.sh <queue-file>}"
L=/tmp/plenum_finish.log
SUF="plenum_agg_final"

say () { echo "$(date -u +%H:%M:%S) $*" | tee -a "$L"; }

say "waiting for the queue to drain and all instances to exit"
for i in $(seq 1 2000); do
  left=$(grep -cvE '^\s*(#|$)' "$Q" 2>/dev/null || echo 1)
  # Scoped to pg jobs by tag. Counting EVERY instance in the account would let one unrelated box
  # block the closeout forever, which would silently defeat the whole point of this script.
  live=$(aws ec2 describe-instances --profile fuelos --region us-east-1 \
           --filters "Name=instance-state-name,Values=pending,running" "Name=tag:Name,Values=pg-*" \
           --query 'length(Reservations[].Instances[])' --output text 2>/dev/null || echo 1)
  [ "$left" = "0" ] && [ "$live" = "0" ] && { say "drained (queue 0, instances 0)"; break; }
  sleep 120
done

left=$(grep -cvE '^\s*(#|$)' "$Q" 2>/dev/null || echo 1)
if [ "$left" != "0" ]; then
  say "queue still has $left job(s) after the wait window — NOT aggregating a partial run"
  exit 1
fi

say "final aggregation (all shards discovered)"
BUDGET=600 ./infra/aws_pg/plenum_agg_launch.sh "$SUF" full >> "$L" 2>&1 || { say "launch failed"; exit 1; }

say "waiting for $SUF"
for i in $(seq 1 400); do
  st=$(aws s3 cp "s3://pg-lineage-769063704696/results/$SUF/STATUS" - --profile fuelos 2>/dev/null || true)
  [ -n "$st" ] && { say "$SUF STATUS=$st"; break; }
  sleep 120
done

st=$(aws s3 cp "s3://pg-lineage-769063704696/results/$SUF/STATUS" - --profile fuelos 2>/dev/null || echo missing)
if [ "$st" != "exit=0" ]; then say "aggregation did not exit clean ($st) — refusing to render"; exit 1; fi

say "render + figures + completeness gate"
./infra/aws_pg/plenum_post_agg.sh "$SUF" >> "$L" 2>&1
gate=$?
say "post_agg exit=$gate (non-zero = pending > 0, which is a fact about the run)"

say "committing artifacts"
git add studies/lineage/MAP.md studies/lineage/paligemma1-pi0/research/plenum/figs 2>/dev/null
git commit -q -m "PLENUM: final MAP + figures from $SUF

Autonomous closeout: queue drained, all instances exited, full aggregation over every discovered
shard (including the census fix for the 10 false vision verdicts and the clean u3c re-measurements),
MAP re-rendered, figures regenerated, completeness gate run." 2>&1 | tee -a "$L"
say "done"
