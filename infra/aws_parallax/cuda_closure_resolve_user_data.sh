#!/usr/bin/env bash
set -Eeuo pipefail

REGION=us-east-1
BUCKET=pg-lineage-769063704696
RUN_ID=cuda-closure-resolve-v1-20260717T005500Z
IMAGE='769063704696.dkr.ecr.us-east-1.amazonaws.com/parallax/runtime-minimal@sha256:04373f00e4c7f751a7b0729fa879194f01a990fe9debe34e13f10ca9afd26bdd'
PREFIX="parallax/cloud-builder/${RUN_ID}"
LOG=/var/log/parallax-cuda-closure-resolve.log
STATUS=/tmp/parallax-status.json
RELEASE=/tmp/parallax-release.json
OUT=/tmp/parallax-closure

IMDS_TOKEN="$(curl -fsS -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 21600' http://169.254.169.254/latest/api/token)"
INSTANCE_ID="$(curl -fsS -H "X-aws-ec2-metadata-token: ${IMDS_TOKEN}" http://169.254.169.254/latest/meta-data/instance-id)"

exec > >(tee -a "$LOG") 2>&1

stream() {
  while true; do
    aws s3 cp "$LOG" "s3://${BUCKET}/${PREFIX}/job.log" --region "$REGION" >/dev/null 2>&1 || true
    sleep 5
  done
}
stream &
STREAM_PID=$!

finish() {
  rc=$?
  trap - EXIT
  kill "$STREAM_PID" 2>/dev/null || true
  jq -n --arg run_id "$RUN_ID" --arg instance_id "$INSTANCE_ID" --arg image "$IMAGE" \
    --argjson exit_code "$rc" --arg finished_utc "$(date -u +%FT%TZ)" \
    '{schema_version:1,run_id:$run_id,instance_id:$instance_id,image:$image,exit_code:$exit_code,finished_utc:$finished_utc}' \
    > "$STATUS" 2>/dev/null || printf '{"run_id":"%s","instance_id":"%s","exit_code":%s}\n' "$RUN_ID" "$INSTANCE_ID" "$rc" > "$STATUS"
  aws s3 cp "$LOG" "s3://${BUCKET}/${PREFIX}/job.log" --region "$REGION" || true
  aws s3 cp "$STATUS" "s3://${BUCKET}/${PREFIX}/STATUS.json" --region "$REGION" || true
  sync
  shutdown -h now || true
  exit "$rc"
}
trap finish EXIT

shutdown -h +30
echo "WAITING_FOR_EXTERNAL_REAPER_RELEASE run_id=${RUN_ID} instance_id=${INSTANCE_ID}"
released=false
for _ in $(seq 1 90); do
  if aws s3 cp "s3://${BUCKET}/${PREFIX}/RELEASE.json" "$RELEASE" --region "$REGION" >/dev/null 2>&1; then
    if grep -Fq "\"instance_id\":\"${INSTANCE_ID}\"" "$RELEASE" && grep -Fq '"reaper_armed":true' "$RELEASE"; then
      released=true
      break
    fi
  fi
  sleep 2
done
test "$released" = true
echo "PAYLOAD_RELEASED"

dnf install -y docker jq
systemctl enable --now docker
mkdir -p "$OUT/wheels"

aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin 769063704696.dkr.ecr.us-east-1.amazonaws.com
timeout --signal=KILL 600 docker pull "$IMAGE"

docker run --rm --platform linux/amd64 --entrypoint python3 -v "$OUT:/out" "$IMAGE" -c \
  "import importlib.metadata,json,pathlib; pathlib.Path('/out/torch-requires.json').write_text(json.dumps({'torch_version':importlib.metadata.version('torch'),'requires':importlib.metadata.requires('torch')},indent=2,sort_keys=True)+'\\n')"

timeout --signal=KILL 1200 docker run --rm --platform linux/amd64 --entrypoint python3 \
  -v "$OUT:/out" "$IMAGE" -m pip download --only-binary=:all: --dest /out/wheels torch==2.13.0 \
  2>&1 | tee "$OUT/pip-download.log"

find "$OUT/wheels" -maxdepth 1 -type f -printf '%f\t%s\n' | sort > "$OUT/wheel-sizes.tsv"
find "$OUT/wheels" -maxdepth 1 -type f -print0 | sort -z | xargs -0 sha256sum > "$OUT/wheel-sha256sums.txt"
jq -n --arg run_id "$RUN_ID" --arg image "$IMAGE" \
  --arg created_utc "$(date -u +%FT%TZ)" \
  --argjson wheel_count "$(find "$OUT/wheels" -maxdepth 1 -type f | wc -l)" \
  --argjson total_bytes "$(find "$OUT/wheels" -maxdepth 1 -type f -printf '%s\n' | awk '{s+=$1} END {print s+0}')" \
  '{schema_version:1,status:"GREEN_RESOLVED",run_id:$run_id,image:$image,created_utc:$created_utc,wheel_count:$wheel_count,total_wheel_bytes:$total_bytes,gpu:false,model_reads:0,data_reads:0}' \
  > "$OUT/resolution-summary.json"

for artifact in torch-requires.json pip-download.log wheel-sizes.tsv wheel-sha256sums.txt resolution-summary.json; do
  aws s3 cp "$OUT/$artifact" "s3://${BUCKET}/${PREFIX}/${artifact}" --region "$REGION"
done
sha256sum "$OUT"/torch-requires.json "$OUT"/pip-download.log "$OUT"/wheel-sizes.tsv \
  "$OUT"/wheel-sha256sums.txt "$OUT"/resolution-summary.json > "$OUT/SHA256SUMS"
aws s3 cp "$OUT/SHA256SUMS" "s3://${BUCKET}/${PREFIX}/SHA256SUMS" --region "$REGION"
rm -rf "$OUT/wheels"
echo "RESULTS_DURABLE run_id=${RUN_ID}"
