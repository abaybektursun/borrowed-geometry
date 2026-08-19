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

install -m 0755 /dev/stdin /tmp/runtime_probe.sh <<'PROBE'
#!/usr/bin/env bash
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
python3 - <<'PY' 2>&1 || true
import importlib.util
import json

names = ["torch", "transformers", "peft", "PIL", "yaml", "safetensors", "numpy"]
present = {name: importlib.util.find_spec(name) is not None for name in names}
versions = {}
for name in names:
    try:
        module = __import__(name)
        versions[name] = getattr(module, "__version__", "present")
    except Exception as error:
        versions[name] = f"ABSENT:{type(error).__name__}"
print(json.dumps({"present": present, "versions": versions}, sort_keys=True))
PY
du -sh /opt /usr/local/lib/python* /venv 2>/dev/null || true
PROBE

timeout --signal=KILL 900 bash -c '
  set -Eeuo pipefail
  image="$1"
  docker pull --platform linux/amd64 "$image"
  docker image inspect "$image" > /tmp/image-inspect.json
  docker run --rm --platform linux/amd64 \
    -v /tmp/runtime_probe.sh:/tmp/runtime_probe.sh:ro \
    --entrypoint /bin/bash "$image" /tmp/runtime_probe.sh > /tmp/runtime-probe.txt
' _ "$IMAGE"

aws s3 cp /tmp/image-inspect.json "s3://${BUCKET}/${PREFIX}/image-inspect.json" --region "$REGION"
aws s3 cp /tmp/runtime-probe.txt "s3://${BUCKET}/${PREFIX}/runtime-probe.txt" --region "$REGION"
sha256sum /tmp/image-inspect.json /tmp/runtime-probe.txt > /tmp/SHA256SUMS
aws s3 cp /tmp/SHA256SUMS "s3://${BUCKET}/${PREFIX}/SHA256SUMS" --region "$REGION"
echo "RESULTS_DURABLE"
