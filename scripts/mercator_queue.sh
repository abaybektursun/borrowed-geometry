#!/usr/bin/env bash
# MERCATOR launch queue — one driver instead of N competing retry loops.
#
# The G quota is 32 vCPU and a g6e.2xlarge takes 8, so at most four MERCATOR GPU jobs run at once.
# Racing several independent retry loops at that ceiling means they mostly fail on
# InsufficientInstanceCapacity/VcpuLimitExceeded and the one that wins is arbitrary. This drives the
# queue IN ORDER: it launches the head of the list, and only moves on when that launch succeeds.
#
# It is a LAUNCH driver, not a result handler. Per the aws-pg never-miss rule, sequencing of ARMS
# lives server-side in `pipeline.py` and completion handling lives in `pg reconcile` + the launchd
# heartbeat; nothing here decides what happens after a job finishes.
#
# Usage:  scripts/mercator_queue.sh queue.tsv
#   queue.tsv rows:  <s3-name>\t<module>\t<budget-min>\t<args...>[\t<instance-type>]
#   The instance type is optional and defaults to g6e.2xlarge; a CPU-only or memory-hungry job
#   names its own (r7i.4xlarge is the 128 GB box the wide row-Grams need).
set -uo pipefail
cd "$(dirname "$0")/.."

QUEUE="${1:?usage: mercator_queue.sh queue.tsv}"
MAX_TRIES="${MAX_TRIES:-60}"
SLEEP="${SLEEP:-60}"

# A PASS, NOT A ONE-SHOT READ. `while read < file` stops at the EOF it saw when it started, so a
# row appended while the driver is working is never seen — the driver simply exits "done" with the
# new row untouched. That cost two launches (mercator_recensus4 and mercator_a5i) before it was
# obvious, because the symptom is a prefix with no job.log and a driver log that says it finished.
# The outer loop re-reads the file after every pass and stops only when a whole pass launches
# nothing new, so appending to the queue is safe at any time.
# An empty pass is not the end either. M-D80 fixed appends made WHILE the driver was working; a row
# appended after it had gone quiet still stranded (mercator_a5j). The driver now tolerates
# IDLE_MAX consecutive empty passes, sleeping between them, so a queue can be appended to at any
# time and is picked up within one sleep interval. It still terminates rather than polling forever.
IDLE_MAX="${IDLE_MAX:-20}"
PASS=0
IDLE=0
while :; do
  PASS=$((PASS + 1))
  LAUNCHED=0
  while IFS=$'\t' read -r NAME MODULE BUDGET ARGS ITYPE; do
    ITYPE="${ITYPE:-g6e.2xlarge}"
    [ -z "${NAME:-}" ] && continue
    case "$NAME" in \#*) continue ;; esac
    # Already launched, in flight, or finished? The launcher refuses all three anyway; skipping
    # here keeps the log readable and avoids burning a try on a certain refusal.
    #
    # `job.log` matters as much as STATUS: a job that is merely SLOW has no STATUS, so a driver
    # that checked only for STATUS would relaunch it and put a second instance in its prefix. That
    # happened — two instances on results/mercator_wpb2, 0.60h and 0.02h in.
    # CLAIM covers the window before STATUS or job.log exists: `pg run` boots for tens of
    # seconds and run_job.sh writes no job.log for minutes after, so two launches inside that
    # gap both passed every check. results/mercator_recensus6 got two instances 37 seconds
    # apart that way (M-D98).
    for MARK in STATUS job.log CLAIM; do
        if aws s3 ls "s3://pg-lineage-769063704696/results/$NAME/$MARK" \
               --profile fuelos --region us-east-1 >/dev/null 2>&1; then
            echo "[queue] SKIP $NAME (already has a $MARK)"
            continue 2
        fi
    done
    echo "[queue] launching $NAME ($MODULE) on $ITYPE"
    ok=0
    for i in $(seq 1 "$MAX_TRIES"); do
        # shellcheck disable=SC2086
        if MERCATOR_DETACH=1 ./scripts/mercator_launch.sh "$MODULE" "$NAME" "$ITYPE" "$BUDGET" $ARGS \
               >"/tmp/mercator_queue_$NAME.log" 2>&1; then
            echo "[queue] OK $NAME on attempt $i"
            ok=1
            LAUNCHED=$((LAUNCHED + 1))
            break
        fi
        # A REFUSAL IS NOT A CAPACITY PROBLEM. The retry loop exists for InsufficientInstanceCapacity
        # and quota contention, which clear on their own. The launcher's REFUSALS -- a used prefix,
        # a dirty tree, a forbidden instance type -- never clear, and retrying one burns the whole
        # budget: the GPU lane sat idle re-attempting a prefix that already held a STATUS, 250 tries
        # at 90s apart, while one instance ran (M-D91). Stop on a refusal and move to the next row.
        if grep -q "REFUSED" "/tmp/mercator_queue_$NAME.log" 2>/dev/null; then
            echo "[queue] REFUSED $NAME (permanent, not retried): $(grep -m1 REFUSED "/tmp/mercator_queue_$NAME.log")"
            break
        fi
        sleep "$SLEEP"
    done
    [ "$ok" = 1 ] || echo "[queue] GAVE UP $NAME after $MAX_TRIES tries: $(tail -1 "/tmp/mercator_queue_$NAME.log")"
  done < "$QUEUE"
  if [ "$LAUNCHED" = 0 ]; then
      IDLE=$((IDLE + 1))
      [ "$IDLE" -ge "$IDLE_MAX" ] && break
      sleep "$SLEEP"
  else
      IDLE=0
      echo "[queue] pass $PASS launched $LAUNCHED; re-reading $QUEUE for appended rows"
  fi
done
echo "[queue] done after $PASS pass(es), $IDLE idle"
