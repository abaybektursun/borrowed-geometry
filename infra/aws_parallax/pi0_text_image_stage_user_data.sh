#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

REGION=us-east-1
BUCKET=pg-lineage-769063704696
RUN_ID=__RUN_ID__
PREFIX="parallax/cloud-builder/${RUN_ID}"
LOG=/var/log/parallax-pi0-text-image-stage.log
STATUS=/tmp/parallax-pi0-text-image-stage-status.json
RELEASE=/tmp/parallax-pi0-text-image-stage-release.json
WORK=/tmp/parallax-pi0-text-image-stage
DEPENDENCIES=/tmp/parallax-pi0-text-image-dependencies.jsonl
GENERATED=/tmp/parallax-pi0-text-image-generated.jsonl
IMAGES=/tmp/parallax-pi0-text-image-images.jsonl
ROWS_B64=__ROWS_B64__
export AWS_RETRY_MODE=standard AWS_MAX_ATTEMPTS=1 AWS_CLI_CONNECT_TIMEOUT=20 AWS_CLI_READ_TIMEOUT=180

IMDS_TOKEN="$(curl -fsS -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 21600' http://169.254.169.254/latest/api/token)"
INSTANCE_ID="$(curl -fsS -H "X-aws-ec2-metadata-token: ${IMDS_TOKEN}" http://169.254.169.254/latest/meta-data/instance-id)"
exec > >(tee -a "$LOG") 2>&1

stream_log() {
  while true; do
    aws s3 cp "$LOG" "s3://${BUCKET}/${PREFIX}/job.log" --region "$REGION" --sse AES256 >/dev/null 2>&1 || true
    sleep 10
  done
}
stream_log &
STREAM_PID=$!

write_red_status() {
  local rc=$1
  python3 - "$RUN_ID" "$INSTANCE_ID" "$rc" "$(date -u +%FT%TZ)" > "$STATUS" <<'PY'
import json, sys
json.dump({"schema_version":1,"run_id":sys.argv[1],"instance_id":sys.argv[2],
           "exit_code":int(sys.argv[3]),"finished_utc":sys.argv[4],
           "status":"RED_PI0_TEXT_IMAGE_STAGE_EXIT"},sys.stdout,separators=(",",":"))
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

shutdown -h +15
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

mkdir -p "$WORK/dependencies" "$WORK/images" "$WORK/python"
printf '%s' "$ROWS_B64" | base64 -d > "$WORK/selected.json"
timeout 180 dnf install -y python3.12 python3.12-pip
test "$(python3.12 -c 'import sys;print(f"{sys.version_info.major}.{sys.version_info.minor}")')" = "3.12"

stage_dependency() {
  local dependency_id=$1 url=$2 path=$3 expected_bytes=$4 integrity_kind=$5 expected_integrity=$6
  local file="$WORK/dependencies/$path"
  local key="${PREFIX}/dependencies/${dependency_id}/${path}"
  curl --fail --silent --show-error --proto '=https' --max-redirs 0 --connect-timeout 20 \
    --max-time 300 --speed-limit 65536 --speed-time 60 --retry 0 --output "$file" "$url"
  test "$(stat -c %s "$file")" = "$expected_bytes"
  local observed_sha observed_integrity checksum_b64 put_json version_id head_json
  observed_sha="$(sha256sum "$file" | cut -d' ' -f1)"
  case "$integrity_kind" in
    md5) observed_integrity="$(md5sum "$file" | cut -d' ' -f1)" ;;
    sha256) observed_integrity="$observed_sha" ;;
    *) return 1 ;;
  esac
  test "$observed_integrity" = "$expected_integrity"
  checksum_b64="$(printf '%s' "$observed_sha" | python3 -c 'import base64,sys;print(base64.b64encode(bytes.fromhex(sys.stdin.read().strip())).decode())')"
  put_json="$(aws s3api put-object --bucket "$BUCKET" --key "$key" --body "$file" \
    --checksum-algorithm SHA256 --checksum-sha256 "$checksum_b64" --server-side-encryption AES256 \
    --metadata "sha256=${observed_sha},integrity-kind=${integrity_kind},source-integrity=${expected_integrity}" \
    --region "$REGION")"
  version_id="$(python3 -c 'import json,sys;print(json.load(sys.stdin)["VersionId"])' <<<"$put_json")"
  test -n "$version_id"
  head_json="$(aws s3api head-object --bucket "$BUCKET" --key "$key" --version-id "$version_id" \
    --checksum-mode ENABLED --region "$REGION")"
  test "$(python3 -c 'import json,sys;print(json.load(sys.stdin)["ContentLength"])' <<<"$head_json")" = "$expected_bytes"
  test "$(python3 -c 'import json,sys;print(json.load(sys.stdin)["ChecksumSHA256"])' <<<"$head_json")" = "$checksum_b64"
  test "$(python3 -c 'import json,sys;print(json.load(sys.stdin)["ServerSideEncryption"])' <<<"$head_json")" = "AES256"
  rm -f "$file"
  aws s3api get-object --bucket "$BUCKET" --key "$key" --version-id "$version_id" \
    --checksum-mode ENABLED --region "$REGION" "$file" >/dev/null
  test "$(stat -c %s "$file")" = "$expected_bytes"
  test "$(sha256sum "$file" | cut -d' ' -f1)" = "$observed_sha"
  python3 - "$dependency_id" "$url" "$path" "$key" "$version_id" "$expected_bytes" \
    "$integrity_kind" "$expected_integrity" "$observed_sha" "$checksum_b64" >> "$DEPENDENCIES" <<'PY'
import json,sys
json.dump({"dependency_id":sys.argv[1],"url":sys.argv[2],"path":sys.argv[3],"key":sys.argv[4],
           "version_id":sys.argv[5],"bytes":int(sys.argv[6]),"integrity_kind":sys.argv[7],
           "source_integrity":sys.argv[8],"sha256":sys.argv[9],"checksum_sha256_base64":sys.argv[10],
           "server_side_encryption":"AES256","exact_version_full_body_readback":True,
           "readback_sha256":sys.argv[9]},sys.stdout,separators=(",",":"));sys.stdout.write("\n")
PY
  echo "DURABLE dependency=${dependency_id} version=${version_id}"
}

stage_dependency pillow_12_1_1_cp312_linux_x86_64 \
  https://files.pythonhosted.org/packages/ff/79/6df7b2ee763d619cda2fb4fea498e5f79d984dae304d45a8999b80d6cf5c/pillow-12.1.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl \
  pillow-12.1.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl 7041540 sha256 \
  7aac39bcf8d4770d089588a2e1dd111cbaa42df5a94be3114222057d68336bd0
stage_dependency fashion_train_images_idx_gz \
  https://fashion-mnist.s3.eu-central-1.amazonaws.com/train-images-idx3-ubyte.gz \
  train-images-idx3-ubyte.gz 26421880 md5 8d4fb7e6c68d591d4c3dfef9ec88bf0d
stage_dependency fashion_train_labels_idx_gz \
  https://fashion-mnist.s3.eu-central-1.amazonaws.com/train-labels-idx1-ubyte.gz \
  train-labels-idx1-ubyte.gz 29515 md5 25c81989df183df01b3e8a0aad5dffbe

python3.12 -m pip install --disable-pip-version-check --no-index --no-deps \
  --target "$WORK/python" "$WORK/dependencies/pillow-12.1.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
PYTHONPATH="$WORK/python" python3.12 - "$WORK/selected.json" \
  "$WORK/dependencies/train-images-idx3-ubyte.gz" "$WORK/dependencies/train-labels-idx1-ubyte.gz" \
  "$WORK/images" > "$GENERATED" <<'PY'
import gzip,hashlib,json,struct,sys
from pathlib import Path
from PIL import Image, __version__ as pillow_version

selected=json.load(open(sys.argv[1],encoding="utf-8")); images=Path(sys.argv[2]); labels=Path(sys.argv[3]); out=Path(sys.argv[4])
assert pillow_version=="12.1.1" and len(selected)==10
selected_indices=[int(row[2]) for row in selected]; assert len(set(selected_indices))==10
prefix_items=max(selected_indices)+1
with gzip.open(images,"rb") as f:
    magic,count,rows,cols=struct.unpack(">IIII",f.read(16)); raw_images=f.read(prefix_items*28*28)
with gzip.open(labels,"rb") as f:
    label_magic,label_count=struct.unpack(">II",f.read(8)); raw_labels=f.read(prefix_items)
assert (magic,count,rows,cols)==(2051,60000,28,28) and (label_magic,label_count)==(2049,60000)
assert len(raw_images)==prefix_items*28*28 and len(raw_labels)==prefix_items
names=["t_shirt","trouser","pullover","dress","coat","sandal","shirt","sneaker","bag","ankle_boot"]
prompt="Identify the clothing category. Answer with one label: "+", ".join(names)+"."
for row in selected:
    assert isinstance(row,list) and len(row)==3
    frozen_item_id,frozen_target,index=row; index=int(index)
    target=names[raw_labels[index]]; assert target==frozen_target
    source_identity={"repo":"zalando-datasets/fashion_mnist","revision":"531be5e2ccc9dba0c201ad3ae567a4f3d16ecdd2","source_split":"train","source_index":index}
    semantic={"task_id":"vr_b_fashion_category","split":"discovery_eval","source_identity":source_identity,
              "prompt":prompt,"target":target,"candidates":names,"extra":{}}
    item_id=hashlib.sha256(json.dumps(semantic,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    assert item_id==frozen_item_id
    raw=raw_images[index*784:(index+1)*784]; assert len(raw)==784
    image=Image.frombytes("L",(28,28),raw).convert("RGB").resize((224,224),Image.Resampling.BICUBIC)
    path=out/f"{item_id}.png"; image.save(path,format="PNG",optimize=True)
    packet={"item_id":item_id,"target":target,"source_index":index,"path":str(path),"bytes":path.stat().st_size,
            "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"raw_28x28_sha256":hashlib.sha256(raw).hexdigest(),
            "decoded_RGB_sha256":hashlib.sha256(image.tobytes()).hexdigest(),"pillow_version":pillow_version}
    print(json.dumps(packet,separators=(",",":")))
PY
test "$(wc -l < "$GENERATED")" = "10"

stage_image() {
  local item_id=$1 target=$2 source_index=$3 file=$4 expected_bytes=$5 observed_sha=$6 raw_sha=$7 decoded_sha=$8
  local key="${PREFIX}/images/${item_id}.png" checksum_b64 put_json version_id head_json
  test "$(stat -c %s "$file")" = "$expected_bytes"
  test "$(sha256sum "$file" | cut -d' ' -f1)" = "$observed_sha"
  checksum_b64="$(printf '%s' "$observed_sha" | python3 -c 'import base64,sys;print(base64.b64encode(bytes.fromhex(sys.stdin.read().strip())).decode())')"
  put_json="$(aws s3api put-object --bucket "$BUCKET" --key "$key" --body "$file" \
    --checksum-algorithm SHA256 --checksum-sha256 "$checksum_b64" --server-side-encryption AES256 \
    --metadata "sha256=${observed_sha},item-id=${item_id},source-index=${source_index},decoded-rgb-sha256=${decoded_sha}" \
    --region "$REGION")"
  version_id="$(python3 -c 'import json,sys;print(json.load(sys.stdin)["VersionId"])' <<<"$put_json")"
  test -n "$version_id"
  head_json="$(aws s3api head-object --bucket "$BUCKET" --key "$key" --version-id "$version_id" \
    --checksum-mode ENABLED --region "$REGION")"
  test "$(python3 -c 'import json,sys;print(json.load(sys.stdin)["ContentLength"])' <<<"$head_json")" = "$expected_bytes"
  test "$(python3 -c 'import json,sys;print(json.load(sys.stdin)["ChecksumSHA256"])' <<<"$head_json")" = "$checksum_b64"
  test "$(python3 -c 'import json,sys;print(json.load(sys.stdin)["ServerSideEncryption"])' <<<"$head_json")" = "AES256"
  rm -f "$file"
  aws s3api get-object --bucket "$BUCKET" --key "$key" --version-id "$version_id" \
    --checksum-mode ENABLED --region "$REGION" "$file" >/dev/null
  test "$(stat -c %s "$file")" = "$expected_bytes"
  test "$(sha256sum "$file" | cut -d' ' -f1)" = "$observed_sha"
  test "$(PYTHONPATH="$WORK/python" python3.12 -c 'import hashlib,sys;from PIL import Image;im=Image.open(sys.argv[1]).convert("RGB");print(hashlib.sha256(im.tobytes()).hexdigest())' "$file")" = "$decoded_sha"
  rm -f "$file"
  python3 - "$item_id" "$target" "$source_index" "$key" "$version_id" "$expected_bytes" "$observed_sha" \
    "$raw_sha" "$decoded_sha" "$checksum_b64" >> "$IMAGES" <<'PY'
import json,sys
json.dump({"item_id":sys.argv[1],"target":sys.argv[2],"source_index":int(sys.argv[3]),"key":sys.argv[4],
           "version_id":sys.argv[5],"bytes":int(sys.argv[6]),"sha256":sys.argv[7],"raw_28x28_sha256":sys.argv[8],
           "decoded_RGB_sha256":sys.argv[9],"checksum_sha256_base64":sys.argv[10],
           "pillow_version":"12.1.1","server_side_encryption":"AES256",
           "exact_version_full_body_readback":True,"readback_sha256":sys.argv[7],
           "readback_decoded_RGB_sha256":sys.argv[9]},sys.stdout,separators=(",",":"));sys.stdout.write("\n")
PY
  echo "DURABLE image=${item_id} version=${version_id}"
}

while IFS=$'\t' read -r item_id target source_index file bytes sha raw_sha decoded_sha; do
  stage_image "$item_id" "$target" "$source_index" "$file" "$bytes" "$sha" "$raw_sha" "$decoded_sha"
done < <(python3 - "$GENERATED" <<'PY'
import json,sys
for line in open(sys.argv[1],encoding="utf-8"):
    r=json.loads(line);print("\t".join(str(r[k]) for k in ("item_id","target","source_index","path","bytes","sha256","raw_28x28_sha256","decoded_RGB_sha256")))
PY
)
test "$(wc -l < "$IMAGES")" = "10"
rm -rf "$WORK"

python3 - "$RUN_ID" "$INSTANCE_ID" "$DEPENDENCIES" "$IMAGES" > /tmp/pi0-text-image-stage-worker-receipt.json <<'PY'
import json,sys
deps=[json.loads(x) for x in open(sys.argv[3],encoding="utf-8")]; images=[json.loads(x) for x in open(sys.argv[4],encoding="utf-8")]
json.dump({"schema_version":1,"status":"GREEN_PI0_P2_TEXT_IMAGES_STAGED_TO_DURABLE_S3",
           "run_id":sys.argv[1],"instance_id":sys.argv[2],"dependencies":deps,"images":images,
           "dependency_count":len(deps),"dependency_bytes":sum(x["bytes"] for x in deps),
           "dependency_exact_version_readback_bytes":sum(x["bytes"] for x in deps),
           "image_count":len(images),"image_bytes":sum(x["bytes"] for x in images),
           "image_exact_version_readback_bytes":sum(x["bytes"] for x in images),
           "confirmation_items_read":0,"model_body_bytes":0,"model_loads":0,"simulator_starts":0,
           "gpu_work":0,"laptop_dependency_or_image_bytes":0,"automatic_retry":False},
          sys.stdout,separators=(",",":"))
PY
aws s3 cp /tmp/pi0-text-image-stage-worker-receipt.json "s3://${BUCKET}/${PREFIX}/image-stage-receipt.json" \
  --region "$REGION" --sse AES256
python3 - "$RUN_ID" "$INSTANCE_ID" "$(date -u +%FT%TZ)" > "$STATUS" <<'PY'
import json,sys
json.dump({"schema_version":1,"status":"GREEN_PI0_P2_TEXT_IMAGES_STAGED_TO_DURABLE_S3",
           "run_id":sys.argv[1],"instance_id":sys.argv[2],"exit_code":0,"finished_utc":sys.argv[3],
           "dependency_count":3,"image_count":10,"confirmation_items_read":0,"model_loads":0,
           "simulator_starts":0,"gpu_work":0,"laptop_dependency_or_image_bytes":0},
          sys.stdout,separators=(",",":"))
PY
echo "RESULTS_DURABLE dependencies=3 images=10"
