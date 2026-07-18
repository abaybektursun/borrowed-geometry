#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

REGION=us-east-1
BUCKET=pg-lineage-769063704696
RUN_ID=__RUN_ID__
PARAMETER=__SSM_PARAMETER__
REVISION=96eeb174da13ca1a2b247e4d0867436296c36420
PREFIX="parallax/cloud-builder/${RUN_ID}"
LOG=/var/log/parallax-pg2-model-stage.log
STATUS=/tmp/parallax-pg2-stage-status.json
RELEASE=/tmp/parallax-pg2-stage-release.json
WORK=/mnt/pg2-stage
AUTH=/run/parallax-hf.curl
ROWS=/tmp/parallax-pg2-stage-rows.jsonl
export AWS_RETRY_MODE=standard AWS_MAX_ATTEMPTS=1 AWS_CLI_CONNECT_TIMEOUT=20 AWS_CLI_READ_TIMEOUT=900

IMDS_TOKEN="$(curl -fsS -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 21600' http://169.254.169.254/latest/api/token)"
INSTANCE_ID="$(curl -fsS -H "X-aws-ec2-metadata-token: ${IMDS_TOKEN}" http://169.254.169.254/latest/meta-data/instance-id)"
exec > >(tee -a "$LOG") 2>&1

stream() {
  while true; do
    aws s3 cp "$LOG" "s3://${BUCKET}/${PREFIX}/job.log" --region "$REGION" --sse AES256 >/dev/null 2>&1 || true
    sleep 10
  done
}
stream &
STREAM_PID=$!

finish() {
  rc=$?
  trap - EXIT
  rm -f "$AUTH"
  kill "$STREAM_PID" 2>/dev/null || true
  if [[ ! -s "$STATUS" ]]; then
    jq -n --arg run_id "$RUN_ID" --arg instance_id "$INSTANCE_ID" \
      --argjson exit_code "$rc" --arg finished_utc "$(date -u +%FT%TZ)" \
      '{schema_version:1,run_id:$run_id,instance_id:$instance_id,exit_code:$exit_code,finished_utc:$finished_utc,status:"RED_STAGE_EXIT"}' \
      > "$STATUS" 2>/dev/null || printf '{"run_id":"%s","instance_id":"%s","exit_code":%s}\n' "$RUN_ID" "$INSTANCE_ID" "$rc" > "$STATUS"
  fi
  aws s3 cp "$LOG" "s3://${BUCKET}/${PREFIX}/job.log" --region "$REGION" --sse AES256 || true
  aws s3 cp "$STATUS" "s3://${BUCKET}/${PREFIX}/STATUS.json" --region "$REGION" --sse AES256 || true
  sync
  shutdown -h now || true
  exit "$rc"
}
trap finish EXIT

# Independent EventBridge termination is required before this payload can leave its inert wait.
shutdown -h +35
echo "WAITING_FOR_EXTERNAL_REAPER_RELEASE run_id=${RUN_ID} instance_id=${INSTANCE_ID}"
released=false
for _ in $(seq 1 120); do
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

dnf install -y jq >/dev/null
mkdir -p "$WORK"
HF_TOKEN="$(aws ssm get-parameter --name "$PARAMETER" --with-decryption --query Parameter.Value --output text --region "$REGION")"
test -n "$HF_TOKEN"
printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" > "$AUTH"
unset HF_TOKEN

stage_one() {
  local path=$1 expected_bytes=$2 expected_sha=$3
  local file="${WORK}/${path}"
  local key="${PREFIX}/files/${path}"
  local url="https://huggingface.co/google/paligemma2-3b-pt-224/resolve/${REVISION}/${path}"
  echo "DOWNLOAD_BEGIN path=${path} expected_bytes=${expected_bytes}"
  curl --config "$AUTH" --fail --location --silent --show-error --output "$file" "$url"
  test "$(stat -c %s "$file")" = "$expected_bytes"
  test "$(sha256sum "$file" | cut -d' ' -f1)" = "$expected_sha"
  checksum_b64="$(printf '%s' "$expected_sha" | python3 -c 'import base64,sys; print(base64.b64encode(bytes.fromhex(sys.stdin.read().strip())).decode())')"
  put="$(aws s3api put-object --bucket "$BUCKET" --key "$key" --body "$file" \
    --checksum-algorithm SHA256 --checksum-sha256 "$checksum_b64" --server-side-encryption AES256 \
    --metadata "sha256=${expected_sha},source-revision=${REVISION}" --region "$REGION")"
  version_id="$(jq -r '.VersionId // empty' <<<"$put")"
  returned_checksum="$(jq -r '.ChecksumSHA256 // empty' <<<"$put")"
  test -n "$version_id"
  test "$returned_checksum" = "$checksum_b64"
  head="$(aws s3api head-object --bucket "$BUCKET" --key "$key" --version-id "$version_id" \
    --checksum-mode ENABLED --region "$REGION")"
  test "$(jq -r '.ContentLength' <<<"$head")" = "$expected_bytes"
  test "$(jq -r '.ChecksumSHA256' <<<"$head")" = "$checksum_b64"
  test "$(jq -r '.ServerSideEncryption' <<<"$head")" = "AES256"
  test "$(jq -r '.Metadata.sha256' <<<"$head")" = "$expected_sha"
  jq -nc --arg path "$path" --arg key "$key" --arg version_id "$version_id" \
    --arg sha256 "$expected_sha" --arg checksum_sha256 "$checksum_b64" --argjson bytes "$expected_bytes" \
    '{path:$path,key:$key,version_id:$version_id,bytes:$bytes,sha256:$sha256,checksum_sha256_base64:$checksum_sha256,server_side_encryption:"AES256"}' \
    >> "$ROWS"
  rm -f "$file"
  echo "UPLOAD_DURABLE path=${path} bytes=${expected_bytes} version_id=${version_id}"
}

stage_one config.json 1332 843da874e6cd12c4ce34772a1b6459b25c804eb0300651b9a0ec13a08224c640
stage_one generation_config.json 173 017091192354d800548a1a1f40205149844b954acae91d9b346c7bec053bb8e3
stage_one model-00001-of-00002.safetensors 4993319560 34721034c2fae19889e1a459959b854cddb57cd89cade3eff9599a5ea43938dd
stage_one model-00002-of-00002.safetensors 1071263816 02bf50514615eeb6689fde65408734d61d0905876820e77031b908f3de0bfae5
stage_one model.safetensors.index.json 75145 21240476ed13b7618776b3acaabb62e1b01eb57f3183ce1ffafea867bec9f70e
stage_one preprocessor_config.json 424 08c1db591aa93e3b53b391f4ed5337bfec8fa88ac8c1bf0a94c42b0ed0b76d24
stage_one special_tokens_map.json 733 c87885c12d55c60133110a234291db5ac952e99e83d9735099d304cb4d45914d
stage_one tokenizer.json 34600820 172fab587d68c56b63eb3620057c62dfd15e503079ff7fce584692e3fd5bf4da
stage_one tokenizer_config.json 242593 5a4d5042efb7f465976b1c7257dc3b080e8c1a5e5afabe43a0ff7d31e45025ad

rm -f "$AUTH"
jq -s --arg run_id "$RUN_ID" --arg instance_id "$INSTANCE_ID" --arg revision "$REVISION" \
  '{schema_version:1,status:"GREEN_PG2_MODEL_STAGED_TO_S3",run_id:$run_id,instance_id:$instance_id,repo:"google/paligemma2-3b-pt-224",revision:$revision,files:.,file_count:length,total_bytes:(map(.bytes)|add),model_loads:0,gpu_work:0,laptop_model_bytes:0,automatic_retry:false}' \
  "$ROWS" > /tmp/model-stage-receipt.json
aws s3 cp /tmp/model-stage-receipt.json "s3://${BUCKET}/${PREFIX}/model-stage-receipt.json" \
  --region "$REGION" --sse AES256
jq -n --arg run_id "$RUN_ID" --arg instance_id "$INSTANCE_ID" --arg finished_utc "$(date -u +%FT%TZ)" \
  '{schema_version:1,status:"GREEN_PG2_MODEL_STAGED_TO_S3",run_id:$run_id,instance_id:$instance_id,exit_code:0,finished_utc:$finished_utc,model_loads:0,gpu_work:0,laptop_model_bytes:0}' \
  > "$STATUS"
echo "RESULTS_DURABLE file_count=9 total_bytes=6099504596"
