#!/usr/bin/env bash
# One line per in-flight MERCATOR prefix: STATUS, log size, last progress line — plus, for a
# re-census, which bases have actually COMPLETED.
#
# WHY A SCRIPT AND NOT AN INLINE ONE-LINER. The inline version exited 1 on a healthy fleet because
# `recensus_partial.json` does not exist until the first base RETURNS, so `aws s3 cp` wrote nothing
# and `json.load` raised on empty stdin. A monitor that reports failure when a job is merely young
# trains you to ignore it — and this session has already destroyed one healthy job on a bad
# monitoring inference (M-D97). Absence of a not-yet-written file is reported as "(none yet)".
#
# LOG SIZE, NOT MTIME. `run_job.sh` re-uploads job.log every 30 s whether or not it changed, so
# mtime is fresh for a hung job and a working one alike. Size is closer, and it still legitimately
# plateaus for tens of minutes during a download or an eigendecomposition.
#
# LIVENESS IS NOW MEASURED, NOT INFERRED. This script used to say that nothing available from
# outside could separate "computing" from "hung". That was true of the LOG, and it was the wrong
# conclusion to draw: the answer was to add a sensor, not to accept the blindness. `pg liveness`
# reads /proc counters (CPU, network, disk) that `run_job.sh` now heartbeats every 30 s, so a
# frozen log next to advancing counters reads as DOWNLOADING or COMPUTING instead of as a stall.
# Jobs launched before the heartbeat existed report UNKNOWN, which is the honest answer for them.
set -uo pipefail
cd "$(dirname "$0")/.."

BUCKET="pg-lineage-769063704696"
AWS=(aws --profile fuelos --region us-east-1)
PREFIXES=("$@")
if [ ${#PREFIXES[@]} -eq 0 ]; then
    mapfile -t PREFIXES < <(./infra/aws_pg/pg reconcile 2>/dev/null |
                            awk '/RUNNING|LAUNCHING/ {print $3}' | sed 's|results/||')
fi

for P in "${PREFIXES[@]}"; do
    STATUS=$("${AWS[@]}" s3 cp "s3://$BUCKET/results/$P/STATUS" - 2>/dev/null | tr -d '\n')
    SIZE=$("${AWS[@]}" s3api head-object --bucket "$BUCKET" --key "results/$P/job.log" \
               --query ContentLength --output text 2>/dev/null)
    LINE=$("${AWS[@]}" s3 cp "s3://$BUCKET/results/$P/job.log" - 2>/dev/null |
           grep -aE '^\[' | grep -avE 'Completed|it/s\]' | tail -1 | cut -c1-70)
    LIVE=""
    if [ -z "$STATUS" ]; then
        LIVE=$(./infra/aws_pg/pg liveness "results/$P" 2>/dev/null |
               python3 -c 'import json,sys
try: print(json.load(sys.stdin)["state"])
except Exception: print("?")' 2>/dev/null)
    fi
    printf "%-22s %-12s %-12s %9sB  %s\n" "$P" "${STATUS:-running}" "${LIVE:--}" "${SIZE:--}" "$LINE"

    PARTIAL=$("${AWS[@]}" s3 cp "s3://$BUCKET/results/$P/out/recensus_partial.json" - 2>/dev/null)
    if [ -n "$PARTIAL" ]; then
        printf '%s' "$PARTIAL" | python3 -c '
import json, sys
for base, rec in json.load(sys.stdin).items():
    n = rec.get("n_cells_banked")
    state = "cells=%s" % n if n else rec.get("outcome", "?")
    print("    %-34s %s" % (base, state))
'
    elif "${AWS[@]}" s3 ls "s3://$BUCKET/results/$P/out/banks/" >/dev/null 2>&1; then
        # banks are streaming but no base has RETURNED yet: files on S3 are not a completed census
        printf "    (no completed base yet — banks may be streaming, which is not completion)\n"
    fi
done
