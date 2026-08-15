#!/usr/bin/env bash
# In-instance job runner. Invoked by per-launch user-data AFTER the repo tarball is
# fetched+extracted to /opt/pg/repo. Runs exactly ONE job fail-loud, streams the log and
# output to S3 every 30s (near-continuous durability + live `pg logs`), then on ANY exit
# uploads the tail and shuts down.
#
# Teardown model: `shutdown -h now` + InstanceInitiatedShutdownBehavior=terminate is the
# FAST PATH (clean jobs die in seconds). The per-instance EventBridge schedule armed by the
# launcher is the OS-INDEPENDENT backstop that kills a wedged box regardless of this script.
# The `|| true` on the teardown uploads is deliberate: a failed final upload must never block
# shutdown (idle burn is worse); per-artifact syncs during the run are the real R3 guarantee.
set -euo pipefail
# -e: fail-fast on any step (weight sync, env exports, etc.); the EXIT trap below still runs.
# `|| true` is intentionally retained on teardown uploads so a failed final upload never blocks
# `shutdown -h now` (idle burn is worse).
JOB_MODULE="$1"; JOB_ARGS="$2"; S3PREFIX="$3"; BUDGET="${4:-43200}"; WEIGHTS_S3="${5:-}"
B=pg-lineage-769063704696
S3="s3://$B/$S3PREFIX"
OUT=/work/out; mkdir -p "$OUT"
LOG=/var/log/pg-job.log
: > "$LOG"
# route ALL output to the streamed log so weight-sync + everything is visible via `pg logs`.
exec > >(tee -a "$LOG") 2>&1

( while true; do
    aws s3 cp "$LOG" "$S3/job.log" --region us-east-1 >/dev/null 2>&1
    aws s3 sync "$OUT" "$S3/out/" --region us-east-1 >/dev/null 2>&1
    sleep 30
  done ) &
STREAMER=$!

finish() {
  code=$?
  kill "$STREAMER" 2>/dev/null || true
  aws s3 cp "$LOG" "$S3/job.log" --region us-east-1 || true
  aws s3 sync "$OUT" "$S3/out/" --region us-east-1 || true
  printf 'exit=%s\n' "$code" > /tmp/STATUS && aws s3 cp /tmp/STATUS "$S3/STATUS" --region us-east-1 || true
  shutdown -h now
}
trap finish EXIT

# sync weights from S3 to local disk — sequential, network-speed, no EBS lazy-load. GPU jobs
# pass a weights URI; CPU-only jobs (e.g. finalize) pass empty to skip.
mkdir -p /opt/hf-cache/hf
if [ -n "$WEIGHTS_S3" ]; then
  echo "syncing weights from $WEIGHTS_S3 ..."
  time aws s3 sync "$WEIGHTS_S3" /opt/hf-cache/hf/ --region us-east-1
fi

# PG_S3_PREFIX lets a long job push `out/` to S3 as it goes. Without it the only upload is the
# EXIT trap, so a job killed by the EventBridge reaper (which terminates the instance outright,
# trap or no trap) loses every row it produced. A job that runs for hours per cell has to be able
# to be crash-safe, and it cannot be without knowing where to write.
export HF_HOME=/opt/hf-cache/hf HF_HUB_CACHE=/opt/hf-cache/hf/hub HF_HUB_OFFLINE=1 \
       PYTHONUNBUFFERED=1 PYTHONPATH=/opt/pg/repo TORCHINDUCTOR_CACHE_DIR=/work/jit \
       PG_S3_PREFIX="$S3PREFIX"
cd /opt/pg/repo
# fail-loud: no try/except around the science; a crash exits non-zero and the trap tears down.
timeout --signal=KILL "${BUDGET}s" /opt/pg/venv/bin/python -m "$JOB_MODULE" $JOB_ARGS --out "$OUT"
