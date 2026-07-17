#!/usr/bin/env bash
set -Eeuo pipefail

REGION=us-east-1
BUCKET=pg-lineage-769063704696
RUN_ID=__RUN_ID__
IMAGE='769063704696.dkr.ecr.us-east-1.amazonaws.com/parallax/runtime-minimal@sha256:e30143429c80fe75b1bc5aa2fc4e3c076c93a98aca6bad12605c9e32b2e08de0'
PREFIX="parallax/cloud-builder/${RUN_ID}"
LOG=/var/log/parallax-full-science-resolve.log
STATUS=/tmp/parallax-status.json
RELEASE=/tmp/parallax-release.json
OUT=/tmp/parallax-full-science-resolve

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

shutdown -h +35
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
mkdir -p "$OUT"
cat > "$OUT/requirements.lock" <<'LOCK'
torch==2.13.0
torchvision==0.28.0
transformers==5.5.4
accelerate==1.14.0
safetensors==0.8.0
huggingface-hub==1.23.0
datasets==5.0.0
scikit-learn==1.9.0
scipy==1.18.0
einops==0.8.2
peft==0.19.1
numpy==2.5.1
pillow==12.3.0
pyyaml==6.0.3
matplotlib==3.10.8
zarr==3.2.1
pyarrow==25.0.0
LOCK
printf '%s  %s\n' '04f40dd87d925df19a1d2e8797e2c52147a714d620768f64a6d4ec80aa627e9b' 'requirements.lock' > "$OUT/requirements-lock.sha256"

aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin 769063704696.dkr.ecr.us-east-1.amazonaws.com
timeout --signal=KILL 600 docker pull "$IMAGE"
docker create --name parallax-full-science-rehearsal \
  -v "$OUT:/out" --entrypoint /bin/bash "$IMAGE" -lc '
set -Eeuo pipefail
python3 -m pip install --no-cache-dir --report /out/pip-install-report.json -r /out/requirements.lock 2>&1 | tee /out/pip-install.log
python3 -m pip check | tee /out/pip-check.txt
python3 -m pip freeze --all | sort > /out/pip-freeze.txt
MPLBACKEND=Agg python3 - <<"PY"
import importlib.metadata
import json
import pathlib
import numpy
import PIL
import torch
import torchvision
import transformers
import accelerate
import datasets
import sklearn
import scipy
import matplotlib
import zarr
import pyarrow
import peft
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

x = torch.tensor([3.0], requires_grad=True)
(x.square()).sum().backward()
assert x.grad is not None and x.grad.item() == 6.0
assert torch.version.cuda == "13.0"
assert torch.cuda.is_available() is False
expected = {
    "torch": "2.13.0", "torchvision": "0.28.0", "transformers": "5.5.4",
    "accelerate": "1.14.0", "datasets": "5.0.0", "scikit-learn": "1.9.0",
    "scipy": "1.18.0", "numpy": "2.5.1", "pillow": "12.3.0",
    "matplotlib": "3.10.8", "zarr": "3.2.1", "pyarrow": "25.0.0",
    "peft": "0.19.1",
}
observed = {name: importlib.metadata.version(name) for name in expected}
assert observed == expected, (observed, expected)
payload = {
    "schema_version": 1,
    "status": "GREEN_FULL_SCIENCE_CPU_REHEARSAL",
    "versions": observed,
    "torch_cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "autograd_gradient": x.grad.item(),
    "paligemma_class": PaliGemmaForConditionalGeneration.__name__,
    "auto_processor_class": AutoProcessor.__name__,
}
pathlib.Path("/out/cpu-smoke.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, sort_keys=True))
PY
'
docker start -a parallax-full-science-rehearsal | tee "$OUT/container.log"

docker inspect --size parallax-full-science-rehearsal > "$OUT/container-inspect.json"
jq '{schema_version:1,status:"GREEN_RESOLVED_AND_REHEARSED",install_count:(.install|length),installs:[.install[]|{name:.metadata.name,version:.metadata.version,requested}]}' \
  "$OUT/pip-install-report.json" > "$OUT/resolution-summary.json"

for artifact in requirements.lock requirements-lock.sha256 pip-install-report.json pip-install.log pip-check.txt pip-freeze.txt cpu-smoke.json container.log container-inspect.json resolution-summary.json; do
  aws s3 cp "$OUT/$artifact" "s3://${BUCKET}/${PREFIX}/${artifact}" --region "$REGION"
done
sha256sum "$OUT"/requirements.lock "$OUT"/requirements-lock.sha256 "$OUT"/pip-install-report.json \
  "$OUT"/pip-install.log "$OUT"/pip-check.txt "$OUT"/pip-freeze.txt "$OUT"/cpu-smoke.json "$OUT"/container.log \
  "$OUT"/container-inspect.json "$OUT"/resolution-summary.json > "$OUT/SHA256SUMS"
aws s3 cp "$OUT/SHA256SUMS" "s3://${BUCKET}/${PREFIX}/SHA256SUMS" --region "$REGION"
docker rm parallax-full-science-rehearsal >/dev/null
echo "RESULTS_DURABLE run_id=${RUN_ID}"
