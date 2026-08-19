#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

REGION=us-east-1
BUCKET=pg-lineage-769063704696
RUN_ID=__RUN_ID__
SPEC_SHA256=__SPEC_SHA256__
PROBE_SHA256=__PROBE_SHA256__
PREFIX="parallax/cloud-builder/${RUN_ID}"
LOG=/var/log/parallax-pi0-endpoint-artifact.log
STATUS=/tmp/parallax-pi0-artifact-status.json
RELEASE=/tmp/parallax-pi0-artifact-release.json
SPEC=/tmp/parallax-pi0-artifact-spec.json
PROBE=/tmp/parallax-pi0-artifact-probe.py
RESULT=/tmp/parallax-pi0-artifact-result.json
CHECKSUMS=/tmp/parallax-pi0-artifact-checksums.json
export AWS_RETRY_MODE=standard AWS_MAX_ATTEMPTS=2 AWS_CLI_CONNECT_TIMEOUT=10 AWS_CLI_READ_TIMEOUT=30

IMDS_TOKEN="$(curl -fsS -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 21600' http://169.254.169.254/latest/api/token)"
INSTANCE_ID="$(curl -fsS -H "X-aws-ec2-metadata-token: ${IMDS_TOKEN}" http://169.254.169.254/latest/meta-data/instance-id)"
exec > >(tee -a "$LOG") 2>&1

stream_log() {
  while true; do
    aws s3 cp "$LOG" "s3://${BUCKET}/${PREFIX}/job.log" --region "$REGION" --sse AES256 >/dev/null 2>&1 || true
    sleep 5
  done
}
stream_log &
STREAM_PID=$!

put_exact() {
  local file=$1 key=$2
  local hex checksum
  hex="$(sha256sum "$file" | cut -d' ' -f1)"
  checksum="$(python3 -c 'import base64,sys; print(base64.b64encode(bytes.fromhex(sys.argv[1])).decode())' "$hex")"
  aws s3api put-object --bucket "$BUCKET" --key "$key" --body "$file" \
    --checksum-algorithm SHA256 --checksum-sha256 "$checksum" --server-side-encryption AES256 \
    --metadata "sha256=${hex},run-id=${RUN_ID}" --region "$REGION" >/dev/null
}

put_required() {
  local file=$1 key=$2
  for _ in 1 2 3; do
    if put_exact "$file" "$key"; then
      return 0
    fi
    sleep 1
  done
  return 1
}

write_status() {
  local exit_code=$1 state=$2
  python3 - "$STATUS" "$RESULT" "$RUN_ID" "$INSTANCE_ID" "$exit_code" "$state" <<'PY'
import json,os,sys
from datetime import datetime,timezone
path,result_path,run_id,instance_id,exit_code,state=sys.argv[1:]
green=int(exit_code)==0 and os.path.isfile(result_path)
network={}
if green:
    with open(result_path,encoding="utf-8") as source:
        network=json.load(source).get("network",{})
packet={"schema_version":1,"run_id":run_id,"instance_id":instance_id,
        "exit_code":int(exit_code),"status":state,
        "finished_utc":datetime.now(timezone.utc).isoformat(),
        "body_count_accounting_complete":green,
        "python_distribution_wheel_bodies_read":network.get("python_distribution_wheel_bodies_read"),
        "small_control_JSON_bodies_read":network.get("small_control_JSON_bodies_read"),
        "small_control_safetensors_bodies_read":network.get("small_control_safetensors_bodies_read"),
        "model_weight_or_checkpoint_bodies_read":network.get("model_weight_or_checkpoint_bodies_read"),
        "GPU_operations":0,"automatic_retry":False}
with open(path,"w",encoding="utf-8") as output:
    json.dump(packet,output,sort_keys=True)
    output.write("\n")
PY
}

finish() {
  rc=$?
  trap - EXIT
  kill "$STREAM_PID" 2>/dev/null || true
  if [[ "$rc" -eq 0 && -s "$RESULT" && -s "$CHECKSUMS" ]]; then
    put_required "$RESULT" "${PREFIX}/result.json" || rc=90
    put_required "$CHECKSUMS" "${PREFIX}/checksums.json" || rc=91
  fi
  if [[ "$rc" -eq 0 ]]; then
    write_status 0 GREEN_P1B_ARTIFACT_INSPECTION_COMPLETE
  else
    write_status "$rc" RED_P1B_ARTIFACT_INSPECTION_EXIT
  fi
  aws s3 cp "$LOG" "s3://${BUCKET}/${PREFIX}/job.log" --region "$REGION" --sse AES256 || true
  put_required "$STATUS" "${PREFIX}/STATUS.json" || true
  sync
  shutdown -h now || true
  exit "$rc"
}
trap finish EXIT

# The local OS shutdown and independent external reaper bound paid lifetime.
shutdown -h +8
echo "WAITING_FOR_EXTERNAL_REAPER_RELEASE run_id=${RUN_ID} instance_id=${INSTANCE_ID}"
released=false
for _ in $(seq 1 120); do
  if aws s3api get-object --bucket "$BUCKET" --key "${PREFIX}/RELEASE.json" "$RELEASE" --region "$REGION" >/dev/null 2>&1; then
    if python3 - "$RELEASE" "$RUN_ID" "$INSTANCE_ID" <<'PY'
import json,sys
d=json.load(open(sys.argv[1],encoding="utf-8"))
assert d == {"automatic_retry":False,"instance_id":sys.argv[3],"reaper_armed":True,
             "reaper_deadline_utc":d["reaper_deadline_utc"],"run_id":sys.argv[2],"schema_version":1}
PY
    then
      released=true
      break
    fi
  fi
  sleep 2
done
test "$released" = true
echo "PAYLOAD_RELEASED"

aws s3api get-object --bucket "$BUCKET" --key "${PREFIX}/input/spec.json" "$SPEC" --region "$REGION" >/dev/null
aws s3api get-object --bucket "$BUCKET" --key "${PREFIX}/input/probe.py" "$PROBE" --region "$REGION" >/dev/null
test "$(sha256sum "$SPEC" | cut -d' ' -f1)" = "$SPEC_SHA256"
test "$(sha256sum "$PROBE" | cut -d' ' -f1)" = "$PROBE_SHA256"

python3 "$PROBE" --spec "$SPEC" --output "$RESULT"
python3 - "$CHECKSUMS" "$RESULT" "$SPEC" "$PROBE" <<'PY'
import hashlib,json,sys
out,result,spec,probe=sys.argv[1:]
def row(path):
    data=open(path,"rb").read()
    return {"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}
with open(out,"w",encoding="utf-8") as f:
    json.dump({"schema_version":1,"result":row(result),"spec":row(spec),"probe":row(probe)},f,sort_keys=True)
    f.write("\n")
PY

echo "RESULT_READY bytes=$(stat -c %s "$RESULT") requests=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["network"]["request_count"])' "$RESULT")"
