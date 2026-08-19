#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

REGION=us-east-1
BUCKET=pg-lineage-769063704696
RUN_ID=__RUN_ID__
PREFIX="parallax/cloud-builder/${RUN_ID}"
LOG=/var/log/parallax-pi0-model-stage.log
STATUS=/tmp/parallax-pi0-model-stage-status.json
RELEASE=/tmp/parallax-pi0-model-stage-release.json
WORK=/mnt/pi0-model-stage
ROWS=/tmp/parallax-pi0-model-stage-rows.jsonl
export AWS_RETRY_MODE=standard AWS_MAX_ATTEMPTS=1 AWS_CLI_CONNECT_TIMEOUT=20 AWS_CLI_READ_TIMEOUT=900

IMDS_TOKEN="$(curl -fsS -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 21600' http://169.254.169.254/latest/api/token)"
INSTANCE_ID="$(curl -fsS -H "X-aws-ec2-metadata-token: ${IMDS_TOKEN}" http://169.254.169.254/latest/meta-data/instance-id)"
exec > >(tee -a "$LOG") 2>&1

stream_log() {
  while true; do
    aws s3 cp "$LOG" "s3://${BUCKET}/${PREFIX}/job.log" --region "$REGION" --sse AES256 >/dev/null 2>&1 || true
    sleep 15
  done
}
stream_log &
STREAM_PID=$!

write_red_status() {
  local rc=$1
  python3 - "$RUN_ID" "$INSTANCE_ID" "$rc" "$(date -u +%FT%TZ)" > "$STATUS" <<'PY'
import json, sys
json.dump({"schema_version": 1, "run_id": sys.argv[1], "instance_id": sys.argv[2],
           "exit_code": int(sys.argv[3]), "finished_utc": sys.argv[4],
           "status": "RED_PI0_MODEL_STAGE_EXIT"}, sys.stdout, separators=(",", ":"))
PY
}

finish() {
  rc=$?
  trap - EXIT
  kill "$STREAM_PID" 2>/dev/null || true
  if [[ ! -s "$STATUS" ]]; then
    write_red_status "$rc" || printf '{"run_id":"%s","instance_id":"%s","exit_code":%s}\n' "$RUN_ID" "$INSTANCE_ID" "$rc" > "$STATUS"
  fi
  aws s3 cp "$LOG" "s3://${BUCKET}/${PREFIX}/job.log" --region "$REGION" --sse AES256 || true
  aws s3 cp "$STATUS" "s3://${BUCKET}/${PREFIX}/STATUS.json" --region "$REGION" --sse AES256 || true
  sync
  shutdown -h now || true
  exit "$rc"
}
trap finish EXIT

# The paid payload remains inert until the controller has armed an independent reaper.
shutdown -h +90
echo "WAITING_FOR_EXTERNAL_REAPER_RELEASE run_id=${RUN_ID} instance_id=${INSTANCE_ID}"
released=false
for _ in $(seq 1 150); do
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

mkdir -p "$WORK"
test "$(df --output=avail -B1 "$WORK" | tail -1 | tr -d ' ')" -gt 18000000000

stage_one() {
  local source_id=$1 repo=$2 revision=$3 path=$4 expected_bytes=$5 integrity_kind=$6 expected_integrity=$7
  local source_dir="${WORK}/${source_id}"
  local file="${source_dir}/${path}"
  local key="${PREFIX}/files/${source_id}/${path}"
  local url="https://huggingface.co/${repo}/resolve/${revision}/${path}"
  mkdir -p "$(dirname "$file")"
  echo "DOWNLOAD_BEGIN source_id=${source_id} path=${path} expected_bytes=${expected_bytes}"
  curl --fail --location --silent --show-error --proto '=https' --proto-redir '=https' \
    --max-redirs 5 --connect-timeout 20 --max-time 3600 --speed-limit 8388608 --speed-time 180 \
    --retry 0 --output "$file" "$url"
  test "$(stat -c %s "$file")" = "$expected_bytes"
  local observed_sha observed_integrity
  observed_sha="$(sha256sum "$file" | cut -d' ' -f1)"
  case "$integrity_kind" in
    sha256|lfs_sha256)
      observed_integrity="$observed_sha"
      ;;
    git_blob_sha1)
      observed_integrity="$( { printf 'blob %s\0' "$expected_bytes"; cat "$file"; } | sha1sum | cut -d' ' -f1)"
      ;;
    *)
      echo "UNSUPPORTED_INTEGRITY_KIND ${integrity_kind}" >&2
      return 1
      ;;
  esac
  test "$observed_integrity" = "$expected_integrity"
  local checksum_b64 version_id returned_checksum checksum_type head_json
  checksum_b64="$(printf '%s' "$observed_sha" | python3 -c 'import base64,sys; print(base64.b64encode(bytes.fromhex(sys.stdin.read().strip())).decode())')"
  # High-level cp automatically uses multipart upload above S3's 5 GB PutObject ceiling.
  aws s3 cp "$file" "s3://${BUCKET}/${key}" --only-show-errors --checksum-algorithm SHA256 \
    --sse AES256 \
    --metadata "sha256=${observed_sha},source-revision=${revision},source-integrity-kind=${integrity_kind},source-integrity=${expected_integrity}" \
    --region "$REGION"
  head_json="$(aws s3api head-object --bucket "$BUCKET" --key "$key" \
    --checksum-mode ENABLED --region "$REGION")"
  version_id="$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("VersionId", ""))' <<<"$head_json")"
  returned_checksum="$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("ChecksumSHA256", ""))' <<<"$head_json")"
  checksum_type="$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("ChecksumType", ""))' <<<"$head_json")"
  test -n "$version_id"
  test -n "$returned_checksum"
  test "$returned_checksum" != "None"
  head_json="$(aws s3api head-object --bucket "$BUCKET" --key "$key" --version-id "$version_id" \
    --checksum-mode ENABLED --region "$REGION")"
  test "$(python3 -c 'import json,sys; print(json.load(sys.stdin)["ContentLength"])' <<<"$head_json")" = "$expected_bytes"
  test "$(python3 -c 'import json,sys; print(json.load(sys.stdin)["ChecksumSHA256"])' <<<"$head_json")" = "$returned_checksum"
  test "$(python3 -c 'import json,sys; print(json.load(sys.stdin)["ServerSideEncryption"])' <<<"$head_json")" = "AES256"
  test "$(python3 -c 'import json,sys; print(json.load(sys.stdin)["Metadata"]["sha256"])' <<<"$head_json")" = "$observed_sha"

  # Prove recoverability from the exact immutable S3 version, not from local scratch.
  rm -f "$file"
  aws s3api get-object --bucket "$BUCKET" --key "$key" --version-id "$version_id" \
    --checksum-mode ENABLED --region "$REGION" "$file" >/tmp/parallax-pi0-readback-response.json
  test "$(stat -c %s "$file")" = "$expected_bytes"
  test "$(sha256sum "$file" | cut -d' ' -f1)" = "$observed_sha"
  rm -f "$file"

  python3 - "$source_id" "$repo" "$revision" "$path" "$key" "$version_id" "$expected_bytes" \
    "$integrity_kind" "$expected_integrity" "$observed_sha" "$checksum_b64" "$returned_checksum" "$checksum_type" >> "$ROWS" <<'PY'
import json, sys
json.dump({"source_id": sys.argv[1], "repo": sys.argv[2], "revision": sys.argv[3],
           "path": sys.argv[4], "key": sys.argv[5], "version_id": sys.argv[6],
           "bytes": int(sys.argv[7]), "integrity_kind": sys.argv[8],
           "source_integrity": sys.argv[9], "sha256": sys.argv[10],
           "full_sha256_base64": sys.argv[11], "s3_checksum_sha256": sys.argv[12],
           "s3_checksum_type": sys.argv[13], "server_side_encryption": "AES256",
           "exact_version_full_body_readback": True, "readback_sha256": sys.argv[10]},
          sys.stdout, separators=(",", ":"))
sys.stdout.write("\n")
PY
  echo "UPLOAD_AND_EXACT_VERSION_READBACK_DURABLE source_id=${source_id} path=${path} bytes=${expected_bytes} version_id=${version_id}"
}

stage_one pi0_base lerobot/pi0_base 25c379b52ba2ff8788cab921758a3cc3fe3f77f2 config.json 1895 sha256 700c59d206885faff307d63272558fb9ad9a6b9feecdae55626ed9e3f594feb9
stage_one pi0_base lerobot/pi0_base 25c379b52ba2ff8788cab921758a3cc3fe3f77f2 model.safetensors 14005618584 sha256 8229fd9a7c3c2aafc1e223567b61b5fe3e25eef873bb4233928dbee4bd836303
stage_one pi0_base lerobot/pi0_base 25c379b52ba2ff8788cab921758a3cc3fe3f77f2 policy_postprocessor.json 565 sha256 b9dd462a5ad3c5add0329460e88c80f76153b2306820e6fae1e7d5fc5fe11474
stage_one pi0_base lerobot/pi0_base 25c379b52ba2ff8788cab921758a3cc3fe3f77f2 policy_preprocessor.json 1218 sha256 7bae7494caaf887fbcf5e09052d72bed5ef09272eb296202708298802a02a2c5
stage_one robot_positive_control lerobot/pi0_libero_finetuned_v044 45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f .gitattributes 1519 git_blob_sha1 a6344aac8c09253b3b630fb776ae94478aa0275b
stage_one robot_positive_control lerobot/pi0_libero_finetuned_v044 45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f README.md 4033 git_blob_sha1 9d63d00e1f8c321e007d5d02f2efb18fd389a2a6
stage_one robot_positive_control lerobot/pi0_libero_finetuned_v044 45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f config.json 2191 git_blob_sha1 1e98aa6aed8ad06583d5c1cec3f31cf6d01c6845
stage_one robot_positive_control lerobot/pi0_libero_finetuned_v044 45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f model.safetensors 7011548640 lfs_sha256 31633cfa2131c058ac1a00fddec9f5731ca17842af46d802cc75fea0f725a386
stage_one robot_positive_control lerobot/pi0_libero_finetuned_v044 45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f policy_postprocessor.json 660 git_blob_sha1 0ec8146a07f9b92bc5a3c02e2d6b7d49ba6d26e8
stage_one robot_positive_control lerobot/pi0_libero_finetuned_v044 45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f policy_postprocessor_step_0_unnormalizer_processor.safetensors 7668 lfs_sha256 a002c0df7f79c5b169c5a899ad151d4ea1bed246c7d82bd93ed1556558d517a9
stage_one robot_positive_control lerobot/pi0_libero_finetuned_v044 45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f policy_preprocessor.json 1881 git_blob_sha1 84bc897d7a2c6775b21fdd77ecfa951524e53eb7
stage_one robot_positive_control lerobot/pi0_libero_finetuned_v044 45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f policy_preprocessor_step_5_normalizer_processor.safetensors 7668 lfs_sha256 a002c0df7f79c5b169c5a899ad151d4ea1bed246c7d82bd93ed1556558d517a9
stage_one robot_positive_control lerobot/pi0_libero_finetuned_v044 45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f train_config.json 5629 git_blob_sha1 51f369a6e2cac5c2a92c7694bd35d69b57441074

python3 - "$RUN_ID" "$INSTANCE_ID" "$ROWS" > /tmp/pi0-model-stage-worker-receipt.json <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[3], encoding="utf-8")]
json.dump({"schema_version": 1, "status": "GREEN_PI0_P2_MODELS_STAGED_TO_DURABLE_S3",
           "run_id": sys.argv[1], "instance_id": sys.argv[2], "files": rows,
           "file_count": len(rows), "total_bytes": sum(row["bytes"] for row in rows),
           "source_body_bytes": sum(row["bytes"] for row in rows),
           "s3_exact_version_readback_bytes": sum(row["bytes"] for row in rows),
           "scratch_peak_model_bytes": max(row["bytes"] for row in rows),
           "model_loads": 0, "simulator_starts": 0, "gpu_work": 0,
           "laptop_model_bytes": 0, "automatic_retry": False},
          sys.stdout, separators=(",", ":"))
PY
aws s3 cp /tmp/pi0-model-stage-worker-receipt.json "s3://${BUCKET}/${PREFIX}/model-stage-receipt.json" \
  --region "$REGION" --sse AES256
python3 - "$RUN_ID" "$INSTANCE_ID" "$(date -u +%FT%TZ)" > "$STATUS" <<'PY'
import json, sys
json.dump({"schema_version": 1, "status": "GREEN_PI0_P2_MODELS_STAGED_TO_DURABLE_S3",
           "run_id": sys.argv[1], "instance_id": sys.argv[2], "exit_code": 0,
           "finished_utc": sys.argv[3], "model_loads": 0, "simulator_starts": 0,
           "gpu_work": 0, "laptop_model_bytes": 0}, sys.stdout, separators=(",", ":"))
PY
echo "RESULTS_DURABLE file_count=13 total_bytes=21017202151 exact_version_readback_bytes=21017202151"
