#!/usr/bin/env bash
# MERCATOR fleet watch — liveness AND progress, with both clocks in UTC.
#
# `pg reconcile` answers "is the instance up", which is the right question for the never-miss rule
# and the wrong one for "is this job doing anything". This prints what the registry does not: how
# old the log is, how big it is, and what it last said. It does NOT answer "is this hung" — see
# below, nothing available from outside the instance does.
#
# THE TIMESTAMP MUST COME FROM THE API, NOT FROM `aws s3 ls`. `aws s3 ls` renders LOCAL time; on a
# CDT machine that is UTC-5, and comparing it against `date -u` manufactures a five-hour gap out of
# a twelve-second-old file. I did exactly that and killed a healthy census 11/16 through its base
# (journal M-D97). `s3api head-object --query LastModified` returns UTC, and this script computes
# the age rather than leaving two timestamps side by side for a human to subtract.
#
# AND THE AGE IS STILL NOT A PROGRESS SIGNAL. `run_job.sh` re-uploads the log every 30 seconds
# whether or not it changed, so mtime is fresh for a hung job and for a working one alike. SIZE is
# the closer signal — and it legitimately plateaus for 35 minutes at a time while a 16384-wide
# eigendecomposition runs with nothing to print. Measured: b1_up and b1d5 both held byte-identical
# logs across 90 seconds while healthy.
#
# The conclusion to carry: from outside the instance you CANNOT reliably separate "computing" from
# "hung". The budget and the EventBridge reaper exist for exactly that, and they are the mechanism
# that should end a job. This script is for LOOKING. It deliberately recommends no action.
set -uo pipefail
cd "$(dirname "$0")/.."

BUCKET="pg-lineage-769063704696"
STALE="${STALE:-900}"          # seconds without a log write before a job is worth LOOKING at
NOW=$(date -u +%s)

printf "%-24s %8s %10s  %s\n" "PREFIX" "LOG_AGE" "LOG_SIZE" "LAST PROGRESS LINE"
for P in $(./infra/aws_pg/pg reconcile 2>/dev/null | awk '/RUNNING|LAUNCHING/ {print $3}' | sed 's|results/||'); do
    T=$(aws s3api head-object --bucket "$BUCKET" --key "results/$P/job.log" \
            --query LastModified --output text --profile fuelos --region us-east-1 2>/dev/null)
    if [ -z "$T" ]; then
        printf "%-24s %8s %10s  %s\n" "$P" "-" "-" "(no job.log yet: booting)"
        continue
    fi
    # BSD date on darwin; the API returns ISO-8601 with a +00:00 offset.
    EPOCH=$(date -u -j -f "%Y-%m-%dT%H:%M:%S" "${T%+*}" +%s 2>/dev/null)
    AGE=$(( NOW - EPOCH ))
    LINE=$(aws s3 cp "s3://$BUCKET/results/$P/job.log" - --profile fuelos --region us-east-1 2>/dev/null \
           | grep -aE '^\[' | grep -avE 'Completed|it/s\]' | tail -1 | cut -c1-88)
    SZ=$(aws s3api head-object --bucket "$BUCKET" --key "results/$P/job.log" \
             --query ContentLength --output text --profile fuelos --region us-east-1 2>/dev/null)
    FLAG=""
    [ "$AGE" -gt "$STALE" ] && FLAG="  <-- ${AGE}s since a log WRITE (not proof of a hang; the"
    FLAG="$FLAG${FLAG:+ reaper ends jobs, not you)}"
    printf "%-24s %7ss %9sB  %s%s\n" "$P" "$AGE" "$SZ" "$LINE" "$FLAG"
done
