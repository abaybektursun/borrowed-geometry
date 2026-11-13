#!/usr/bin/env bash
# Wait for one run's STATUS object on S3 (run_job.sh writes `exit=<code>` there when the job ends) and print it.
# Usage: bash infra/aws_pg/bg_wait.sh <s3-prefix> [minutes, default 120]
# Exits 0 once STATUS exists (its content is printed; the job's own exit code is inside it), 1 when the minutes run out first, 2 when
# S3 answers anything other than "not found". It reads the object, never a log, and matches no process.
set -euo pipefail
prefix=${1:?usage: bg_wait.sh <s3-prefix> [minutes]}
minutes=${2:-120}
bucket=pg-lineage-769063704696
key="${prefix%/}/STATUS"
end=$(( $(date +%s) + minutes * 60 ))
while true; do
  if err=$(aws s3api head-object --bucket "$bucket" --key "$key" --profile fuelos --region us-east-1 2>&1 >/dev/null); then
    break
  fi
  case "$err" in
    *"Not Found"*|*"404"*) ;;
    *) echo "bg_wait.sh: s3://$bucket/$key: $err"; exit 2 ;;
  esac
  if [ "$(date +%s)" -ge "$end" ]; then echo "bg_wait.sh: no STATUS at s3://$bucket/$key after $minutes minutes"; exit 1; fi
  /bin/sleep 30
done
echo "s3://$bucket/$key:"
aws s3 cp "s3://$bucket/$key" - --profile fuelos --region us-east-1
