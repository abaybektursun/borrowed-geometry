#!/usr/bin/env bash
# MERCATOR fleet watch — liveness AND progress, with both clocks in UTC.
#
# `pg reconcile` answers "is the instance up", which is the right question for the never-miss rule
# and the wrong one for "is this job doing anything". Nothing in the registry distinguishes a job
# that is working from a job that is hung, and the only signal that does is how long ago its log
# was last written.
#
# THE TIMESTAMP MUST COME FROM THE API, NOT FROM `aws s3 ls`. `aws s3 ls` renders LOCAL time; on a
# CDT machine that is UTC-5, and comparing it against `date -u` manufactures a five-hour gap out of
# a twelve-second-old file. I did exactly that and killed a healthy census 11/16 through its base
# (journal M-D97). `s3api head-object --query LastModified` returns UTC, and this script computes
# the age rather than leaving two timestamps side by side for a human to subtract.
set -uo pipefail
cd "$(dirname "$0")/.."

BUCKET="pg-lineage-769063704696"
STALE="${STALE:-900}"          # seconds without a log write before a job is worth LOOKING at
NOW=$(date -u +%s)

printf "%-24s %8s  %s\n" "PREFIX" "LOG_AGE" "LAST PROGRESS LINE"
for P in $(./infra/aws_pg/pg reconcile 2>/dev/null | awk '/RUNNING|LAUNCHING/ {print $3}' | sed 's|results/||'); do
    T=$(aws s3api head-object --bucket "$BUCKET" --key "results/$P/job.log" \
            --query LastModified --output text --profile fuelos --region us-east-1 2>/dev/null)
    if [ -z "$T" ]; then
        printf "%-24s %8s  %s\n" "$P" "-" "(no job.log yet: booting)"
        continue
    fi
    # BSD date on darwin; the API returns ISO-8601 with a +00:00 offset.
    EPOCH=$(date -u -j -f "%Y-%m-%dT%H:%M:%S" "${T%+*}" +%s 2>/dev/null)
    AGE=$(( NOW - EPOCH ))
    LINE=$(aws s3 cp "s3://$BUCKET/results/$P/job.log" - --profile fuelos --region us-east-1 2>/dev/null \
           | grep -aE '^\[' | grep -avE 'Completed|it/s\]' | tail -1 | cut -c1-88)
    FLAG=""
    [ "$AGE" -gt "$STALE" ] && FLAG="  <-- ${AGE}s since a log write; LOOK, do not kill"
    printf "%-24s %7ss  %s%s\n" "$P" "$AGE" "$LINE" "$FLAG"
done
