#!/usr/bin/env bash
# LACUNA launch queue — fires the next job as soon as the G-quota frees a slot.
#
# The G/VT on-demand quota is 32 vCPU total, so at g6e.2xlarge (8 vCPU) at most four LACUNA GPU
# jobs run at once. `pg run` never waits on a dry pool (it fails loud instantly), so the queue is
# a retry loop rather than a scheduler: try the head of the list, and on VcpuLimitExceeded /
# InsufficientInstanceCapacity sleep and try again. Each line is
#   <s3-prefix>|<module>|<args>|<budget-min>|<type-list>
# Already-launched prefixes (a STATUS or a job.log in S3) are skipped, so the queue is resumable.
set -uo pipefail
cd "$(dirname "$0")/.."
QUEUE="${1:?usage: lacuna_queue.sh <queue-file>}"
B=s3://pg-lineage-769063704696

while IFS='|' read -r prefix module args budget types; do
  [ -z "${prefix// }" ] && continue
  case "$prefix" in \#*) continue;; esac
  if aws s3 ls "$B/results/$prefix/job.log" --profile fuelos --region us-east-1 >/dev/null 2>&1; then
    echo "SKIP $prefix (already launched)"; continue
  fi
  for try in $(seq 1 60); do
    out=$(./infra/aws_pg/pg run "$module" --type "$types" --no-weights \
            --args="$args" --s3-prefix "results/$prefix" --budget-min "$budget" \
            --detach --json 2>&1 | tail -1)
    case "$out" in
      *instance_id*) echo "LAUNCHED $prefix :: $out"; break;;
      *) echo "WAIT $prefix (try $try): $(echo "$out" | tail -c 120)"; sleep 90;;
    esac
  done
done < "$QUEUE"
echo "QUEUE DONE"
