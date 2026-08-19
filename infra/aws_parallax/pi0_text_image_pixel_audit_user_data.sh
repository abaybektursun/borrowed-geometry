#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

REGION=us-east-1
BUCKET=pg-lineage-769063704696
RUN_ID=__RUN_ID__
PREFIX="parallax/cloud-builder/${RUN_ID}"
SOURCE_PREFIX=parallax/cloud-builder/parallax-pi0-p2-text-image-s3-stage-v1
LOG=/var/log/parallax-pi0-text-image-pixel-audit.log
STATUS=/tmp/parallax-pi0-text-image-pixel-audit-status.json
RELEASE=/tmp/parallax-pi0-text-image-pixel-audit-release.json
WORK=/tmp/parallax-pi0-text-image-pixel-audit
CONTROL_B64=__CONTROL_B64__
export AWS_RETRY_MODE=standard AWS_MAX_ATTEMPTS=1 AWS_CLI_CONNECT_TIMEOUT=20 AWS_CLI_READ_TIMEOUT=180

TOKEN="$(curl -fsS -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 21600' http://169.254.169.254/latest/api/token)"
INSTANCE_ID="$(curl -fsS -H "X-aws-ec2-metadata-token: ${TOKEN}" http://169.254.169.254/latest/meta-data/instance-id)"
exec > >(tee -a "$LOG") 2>&1

stream_log() {
  while true; do
    aws s3 cp "$LOG" "s3://${BUCKET}/${PREFIX}/job.log" --region "$REGION" --sse AES256 >/dev/null 2>&1 || true
    sleep 10
  done
}
stream_log &
STREAM_PID=$!

red_status() {
  python3 - "$RUN_ID" "$INSTANCE_ID" "$1" "$(date -u +%FT%TZ)" > "$STATUS" <<'PY'
import json,sys
json.dump({"schema_version":1,"run_id":sys.argv[1],"instance_id":sys.argv[2],
           "exit_code":int(sys.argv[3]),"finished_utc":sys.argv[4],
           "status":"RED_PI0_TEXT_IMAGE_PIXEL_AUDIT_EXIT"},sys.stdout,separators=(",",":"))
PY
}

finish() {
  rc=$?
  trap - EXIT
  kill "$STREAM_PID" 2>/dev/null || true
  test -s "$STATUS" || red_status "$rc" || true
  aws s3 cp "$LOG" "s3://${BUCKET}/${PREFIX}/job.log" --region "$REGION" --sse AES256 || true
  aws s3 cp "$STATUS" "s3://${BUCKET}/${PREFIX}/STATUS.json" --region "$REGION" --sse AES256 || true
  sync
  shutdown -h now || true
  exit "$rc"
}
trap finish EXIT

shutdown -h +10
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
printf '%s' "$CONTROL_B64" | base64 -d | gzip -d > "$WORK/control.json"
timeout 180 dnf install -y python3.12 python3.12-pip
test "$(python3.12 -c 'import sys;print(f"{sys.version_info.major}.{sys.version_info.minor}")')" = "3.12"

fetch_exact() {
  local identity=$1 key=$2 version=$3 bytes=$4 sha=$5 path=$6
  local checksum head
  checksum="$(printf '%s' "$sha" | python3 -c 'import base64,sys;print(base64.b64encode(bytes.fromhex(sys.stdin.read().strip())).decode())')"
  head="$(aws s3api head-object --bucket "$BUCKET" --key "$key" --version-id "$version" \
    --checksum-mode ENABLED --region "$REGION")"
  test "$(python3 -c 'import json,sys;print(json.load(sys.stdin)["ContentLength"])' <<<"$head")" = "$bytes"
  test "$(python3 -c 'import json,sys;print(json.load(sys.stdin)["ChecksumSHA256"])' <<<"$head")" = "$checksum"
  test "$(python3 -c 'import json,sys;print(json.load(sys.stdin)["ServerSideEncryption"])' <<<"$head")" = "AES256"
  aws s3api get-object --bucket "$BUCKET" --key "$key" --version-id "$version" \
    --checksum-mode ENABLED --region "$REGION" "$path" >/dev/null
  test "$(stat -c %s "$path")" = "$bytes"
  test "$(sha256sum "$path" | cut -d' ' -f1)" = "$sha"
  echo "INPUT_EXACT identity=${identity} version=${version} bytes=${bytes}"
}

while IFS=$'\t' read -r identity version bytes sha path; do
  key="${SOURCE_PREFIX}/dependencies/${identity}/${path}"
  fetch_exact "$identity" "$key" "$version" "$bytes" "$sha" "$WORK/dependencies/$path"
done < <(python3 - "$WORK/control.json" <<'PY'
import json,sys
c=json.load(open(sys.argv[1],encoding="utf-8"))
for r in c["d"]: print("\t".join(map(str,(r["n"],r["v"],r["b"],r["s"],r["p"]))))
PY
)

while IFS=$'\t' read -r item_id target index version bytes sha first_raw first_decoded; do
  key="${SOURCE_PREFIX}/images/${item_id}.png"
  fetch_exact "$item_id" "$key" "$version" "$bytes" "$sha" "$WORK/images/${item_id}.png"
done < <(python3 - "$WORK/control.json" <<'PY'
import json,sys
c=json.load(open(sys.argv[1],encoding="utf-8"))
for r in c["i"]: print("\t".join(map(str,(r["j"],r["t"],r["x"],r["v"],r["b"],r["s"],r["r"],r["q"]))))
PY
)

python3.12 -m pip install --disable-pip-version-check --no-index --no-deps --target "$WORK/python" \
  "$WORK/dependencies/pillow-12.1.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"

PYTHONPATH="$WORK/python" python3.12 - "$WORK/control.json" "$WORK" > "$WORK/pixel-audit-receipt.json" <<'PY'
import gzip,hashlib,json,struct,sys
from pathlib import Path
from PIL import Image,__version__ as pillow_version

control=json.load(open(sys.argv[1],encoding="utf-8")); root=Path(sys.argv[2])
assert pillow_version=="12.1.1" and len(control["d"])==3 and len(control["i"])==10
deps={r["n"]:root/"dependencies"/r["p"] for r in control["d"]}
selected_indices=[int(r["x"]) for r in control["i"]]; assert len(set(selected_indices))==10
prefix=max(selected_indices)+1
with gzip.open(deps["fashion_train_images_idx_gz"],"rb") as f:
    magic,count,rows,cols=struct.unpack(">IIII",f.read(16)); raw_images=f.read(prefix*784)
with gzip.open(deps["fashion_train_labels_idx_gz"],"rb") as f:
    lmagic,lcount=struct.unpack(">II",f.read(8)); raw_labels=f.read(prefix)
assert (magic,count,rows,cols)==(2051,60000,28,28) and (lmagic,lcount)==(2049,60000)
assert len(raw_images)==prefix*784 and len(raw_labels)==prefix
names=["t_shirt","trouser","pullover","dress","coat","sandal","shirt","sneaker","bag","ankle_boot"]
prompt="Identify the clothing category. Answer with one label: "+", ".join(names)+"."
results=[]
for r in control["i"]:
    item_id,target,index,version,nbytes,png_sha,first_raw,first_decoded=(r[k] for k in ("j","t","x","v","b","s","r","q")); index=int(index)
    key="parallax/cloud-builder/parallax-pi0-p2-text-image-s3-stage-v1/images/"+item_id+".png"
    assert names[raw_labels[index]]==target
    source={"repo":"zalando-datasets/fashion_mnist","revision":"531be5e2ccc9dba0c201ad3ae567a4f3d16ecdd2","source_split":"train","source_index":index}
    semantic={"task_id":"vr_b_fashion_category","split":"discovery_eval","source_identity":source,
              "prompt":prompt,"target":target,"candidates":names,"extra":{}}
    recomputed=hashlib.sha256(json.dumps(semantic,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    assert recomputed==item_id
    raw=raw_images[index*784:(index+1)*784]; raw_sha=hashlib.sha256(raw).hexdigest()
    reconstructed=Image.frombytes("L",(28,28),raw).convert("RGB").resize((224,224),Image.Resampling.BICUBIC)
    reconstructed_sha=hashlib.sha256(reconstructed.tobytes()).hexdigest()
    candidate_path=root/"images"/(item_id+".png")
    assert candidate_path.stat().st_size==int(nbytes) and hashlib.sha256(candidate_path.read_bytes()).hexdigest()==png_sha
    with Image.open(candidate_path) as im:
        assert im.size==(224,224)
        candidate=im.convert("RGB"); candidate_sha=hashlib.sha256(candidate.tobytes()).hexdigest()
    assert raw_sha==first_raw and reconstructed_sha==candidate_sha==first_decoded
    results.append({"item_id":item_id,"target":target,"source_index":index,"key":key,"version_id":version,
                    "PNG_bytes":int(nbytes),"PNG_sha256":png_sha,"semantic_item_ID_exact":True,
                    "raw_28x28_SHA256":raw_sha,"raw_matches_first_worker":True,
                    "reconstructed_decoded_RGB_SHA256":reconstructed_sha,
                    "candidate_decoded_RGB_SHA256":candidate_sha,
                    "first_worker_decoded_RGB_SHA256":first_decoded,
                    "reconstructed_candidate_first_worker_decoded_RGB_exact":True})
json.dump({"schema_version":1,"status":"GREEN_LINUX_RUNTIME_PACKAGE_PIXEL_EXACT","run_id":control["run_id"],
           "pillow_version":pillow_version,"exact_input_versions_read":13,"exact_input_body_bytes":33621125,
           "semantic_item_IDs_exact":10,"raw_28x28_hashes_exact":10,"decoded_RGB_hashes_exact":10,
           "items":results,"new_or_rewritten_image_objects":0,
           "public_network_dataset_wheel_or_candidate_body_requests":0,
           "Fashion_MNIST_test_or_confirmation_source_reads":0,"confirmation_items_read":0,
           "model_body_bytes":0,"model_loads":0,"simulator_starts":0,"gpu_work":0,
           "laptop_body_bytes":0,"automatic_retry":False},sys.stdout,separators=(",",":"))
PY

RESULT="$WORK/pixel-audit-receipt.json"
RESULT_BYTES="$(stat -c %s "$RESULT")"
RESULT_SHA="$(sha256sum "$RESULT" | cut -d' ' -f1)"
RESULT_CHECKSUM="$(printf '%s' "$RESULT_SHA" | python3 -c 'import base64,sys;print(base64.b64encode(bytes.fromhex(sys.stdin.read().strip())).decode())')"
PUT="$(aws s3api put-object --bucket "$BUCKET" --key "${PREFIX}/pixel-audit-receipt.json" --body "$RESULT" \
  --checksum-algorithm SHA256 --checksum-sha256 "$RESULT_CHECKSUM" --server-side-encryption AES256 \
  --metadata "sha256=${RESULT_SHA},run-id=${RUN_ID}" --region "$REGION")"
RESULT_VERSION="$(python3 -c 'import json,sys;print(json.load(sys.stdin)["VersionId"])' <<<"$PUT")"
test -n "$RESULT_VERSION"
RESULT_RECOVERY="$WORK/pixel-audit-receipt-recovery.json"
rm -f "$RESULT_RECOVERY"
aws s3api get-object --bucket "$BUCKET" --key "${PREFIX}/pixel-audit-receipt.json" \
  --version-id "$RESULT_VERSION" --checksum-mode ENABLED --region "$REGION" "$RESULT_RECOVERY" >/dev/null
test "$(stat -c %s "$RESULT_RECOVERY")" = "$RESULT_BYTES"
test "$(sha256sum "$RESULT_RECOVERY" | cut -d' ' -f1)" = "$RESULT_SHA"
python3 - "$RESULT_RECOVERY" <<'PY'
import json,sys
r=json.load(open(sys.argv[1],encoding="utf-8"))
assert r["status"]=="GREEN_LINUX_RUNTIME_PACKAGE_PIXEL_EXACT"
assert r["exact_input_versions_read"]==13 and r["decoded_RGB_hashes_exact"]==10
PY

rm -rf "$WORK"
python3 - "$RUN_ID" "$INSTANCE_ID" "$RESULT_VERSION" "$RESULT_BYTES" "$RESULT_SHA" "$(date -u +%FT%TZ)" > "$STATUS" <<'PY'
import json,sys
json.dump({"schema_version":1,"status":"GREEN_LINUX_RUNTIME_PACKAGE_PIXEL_EXACT",
           "run_id":sys.argv[1],"instance_id":sys.argv[2],"exit_code":0,
           "result_key":"parallax/cloud-builder/"+sys.argv[1]+"/pixel-audit-receipt.json",
           "result_version_id":sys.argv[3],"result_bytes":int(sys.argv[4]),"result_sha256":sys.argv[5],
           "finished_utc":sys.argv[6],"exact_input_versions_read":13,"exact_input_body_bytes":33621125,
           "result_exact_version_readback":True,
           "new_or_rewritten_image_objects":0,"confirmation_items_read":0,"model_loads":0,
           "simulator_starts":0,"gpu_work":0,"laptop_body_bytes":0},sys.stdout,separators=(",",":"))
PY
echo "PIXEL_AUDIT_DURABLE result_version=${RESULT_VERSION} inputs=13 items=10"
