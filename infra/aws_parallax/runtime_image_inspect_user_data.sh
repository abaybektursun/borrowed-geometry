#!/usr/bin/env bash
set -Eeuo pipefail

REGION=us-east-1
BUCKET=pg-lineage-769063704696
RUN_ID=__RUN_ID__
IMDS_TOKEN="$(curl -fsS -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 21600' http://169.254.169.254/latest/api/token)"
INSTANCE_ID="$(curl -fsS -H "X-aws-ec2-metadata-token: ${IMDS_TOKEN}" http://169.254.169.254/latest/meta-data/instance-id)"
PREFIX="parallax/cloud-builder/${RUN_ID}"
LOG=/var/log/parallax-runtime-inspect.log
STATUS=/tmp/parallax-status.json
RELEASE=/tmp/parallax-release.json
IMAGE='vastai/base-image@sha256:a264d0c242bebbdaa6f50b34fb81c7e06cb21d8487a202f27cce22794a2e68e4'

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
  jq -n --arg run_id "$RUN_ID" --arg instance_id "$INSTANCE_ID" --argjson exit_code "$rc" \
    --arg finished_utc "$(date -u +%FT%TZ)" \
    '{schema_version:1,run_id:$run_id,instance_id:$instance_id,exit_code:$exit_code,finished_utc:$finished_utc}' \
    > "$STATUS" 2>/dev/null || printf '{"run_id":"%s","instance_id":"%s","exit_code":%s}\n' "$RUN_ID" "$INSTANCE_ID" "$rc" > "$STATUS"
  aws s3 cp "$LOG" "s3://${BUCKET}/${PREFIX}/job.log" --region "$REGION" || true
  aws s3 cp "$STATUS" "s3://${BUCKET}/${PREFIX}/STATUS.json" --region "$REGION" || true
  sync
  shutdown -h now || true
  exit "$rc"
}
trap finish EXIT

# OS-local backstop starts before release. The independent EventBridge reaper is required too.
shutdown -h +25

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

timeout --signal=KILL 900 bash -c '
  set -Eeuo pipefail
  image="$1"
  docker pull --platform linux/amd64 "$image"
  docker image inspect "$image" > /tmp/image-inspect.json
  docker run --rm --platform linux/amd64 --entrypoint /bin/bash "$image" -lc '\''
    set -u
    echo "PROBE_UTC=$(date -u +%FT%TZ)"
    echo "ARCH=$(uname -m)"
    for command_name in bash python3 python pip3 pip rsync ssh sha256sum git curl wget; do
      if command -v "$command_name" >/dev/null 2>&1; then
        echo "COMMAND_${command_name}=PRESENT:$(command -v "$command_name")"
      else
        echo "COMMAND_${command_name}=ABSENT"
      fi
    done
    python3 --version 2>&1 || true
    python3 -c "import importlib.util,json; names=['\''torch'\'','\''transformers'\'','\''peft'\'','\''PIL'\'','\''yaml'\'','\''safetensors'\'','\''numpy'\'']; print(json.dumps({n:(importlib.util.find_spec(n) is not None) for n in names},sort_keys=True))" 2>&1 || true
    python3 -c "import json; mods=['\''torch'\'','\''transformers'\'','\''peft'\'','\''PIL'\'','\''yaml'\'','\''safetensors'\'','\''numpy'\'']; out={}; exec('"'"'for n in mods:\n try:\n  m=__import__(n); out[n]=getattr(m,\"__version__\",\"present\")\n except Exception as e:\n  out[n]=\"ABSENT:\"+type(e).__name__'"'"'); print(json.dumps(out,sort_keys=True))" 2>&1 || true
    du -sh /opt /usr/local/lib/python* /venv 2>/dev/null || true
  '\'' > /tmp/runtime-probe.txt
' _ "$IMAGE"

aws s3 cp /tmp/image-inspect.json "s3://${BUCKET}/${PREFIX}/image-inspect.json" --region "$REGION"
aws s3 cp /tmp/runtime-probe.txt "s3://${BUCKET}/${PREFIX}/runtime-probe.txt" --region "$REGION"
sha256sum /tmp/image-inspect.json /tmp/runtime-probe.txt > /tmp/SHA256SUMS
aws s3 cp /tmp/SHA256SUMS "s3://${BUCKET}/${PREFIX}/SHA256SUMS" --region "$REGION"
echo "RESULTS_DURABLE"
