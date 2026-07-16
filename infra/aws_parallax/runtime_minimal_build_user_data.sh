#!/usr/bin/env bash
set -Eeuo pipefail

REGION=us-east-1
ACCOUNT=769063704696
BUCKET=pg-lineage-769063704696
RUN_ID=__RUN_ID__
TAG=__IMAGE_TAG__
REPOSITORY="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/parallax/runtime-minimal"
IMAGE="${REPOSITORY}:${TAG}"
BASE='vastai/base-image@sha256:a264d0c242bebbdaa6f50b34fb81c7e06cb21d8487a202f27cce22794a2e68e4'
IMDS_TOKEN="$(curl -fsS -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 21600' http://169.254.169.254/latest/api/token)"
INSTANCE_ID="$(curl -fsS -H "X-aws-ec2-metadata-token: ${IMDS_TOKEN}" http://169.254.169.254/latest/meta-data/instance-id)"
PREFIX="parallax/cloud-builder/${RUN_ID}"
LOG=/var/log/parallax-runtime-minimal-build.log
STATUS=/tmp/parallax-status.json
RELEASE=/tmp/parallax-release.json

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

shutdown -h +45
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

mkdir -p /tmp/parallax-build
cat > /tmp/parallax-build/Dockerfile <<'DOCKERFILE'
FROM vastai/base-image@sha256:a264d0c242bebbdaa6f50b34fb81c7e06cb21d8487a202f27cce22794a2e68e4
LABEL org.opencontainers.image.title="parallax-minimal-runtime"
LABEL org.opencontainers.image.base.digest="sha256:a264d0c242bebbdaa6f50b34fb81c7e06cb21d8487a202f27cce22794a2e68e4"
RUN python3 -m pip install --no-cache-dir --no-deps \
      torch==2.13.0 \
      transformers==5.5.4 \
      accelerate==1.14.0 \
      safetensors==0.8.0 \
      huggingface-hub==1.23.0 \
      peft==0.19.1 \
      einops==0.8.2 \
      'tokenizers>=0.22.0,<=0.23.0' \
      'regex>=2025.10.22'
RUN python3 - <<'PY'
import json
import torch
import transformers
import peft
import safetensors
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
from peft import LoraConfig, TaskType
from safetensors.torch import load_file, save_file

x = torch.tensor([1.0, 2.0], requires_grad=True)
(x.square().sum()).backward()
assert x.grad is not None
print(json.dumps({
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "transformers": transformers.__version__,
    "peft": peft.__version__,
    "safetensors": safetensors.__version__,
    "cpu_autograd": True,
    "paligemma_class_import": PaliGemmaForConditionalGeneration.__name__,
    "auto_processor_import": AutoProcessor.__name__,
    "lora_config_import": LoraConfig.__name__,
    "task_type_import": TaskType.__name__,
}, sort_keys=True))
PY
RUN mkdir -p /opt/parallax-runtime-metadata && \
    python3 -m pip list --format=freeze > /opt/parallax-runtime-metadata/pip-freeze.txt && \
    (python3 -m pip check > /opt/parallax-runtime-metadata/pip-check.txt 2>&1 || true)
DOCKERFILE

timeout --signal=KILL 2100 docker build --platform linux/amd64 --pull \
  --label "org.opencontainers.image.revision=${RUN_ID}" -t "$IMAGE" /tmp/parallax-build

docker image inspect "$IMAGE" > /tmp/image-inspect.json
docker run --rm --platform linux/amd64 --entrypoint /bin/bash "$IMAGE" -lc \
  'python3 -c "import torch,transformers,peft,safetensors; from transformers import AutoProcessor,PaliGemmaForConditionalGeneration; print(torch.__version__,torch.version.cuda,transformers.__version__,peft.__version__,safetensors.__version__)"' \
  > /tmp/cpu-smoke.txt
docker run --rm --platform linux/amd64 --entrypoint /bin/cat "$IMAGE" \
  /opt/parallax-runtime-metadata/pip-freeze.txt > /tmp/pip-freeze.txt
docker run --rm --platform linux/amd64 --entrypoint /bin/cat "$IMAGE" \
  /opt/parallax-runtime-metadata/pip-check.txt > /tmp/pip-check.txt

aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com"
docker push "$IMAGE" | tee /tmp/push.log

for artifact in image-inspect.json cpu-smoke.txt pip-freeze.txt pip-check.txt push.log; do
  aws s3 cp "/tmp/${artifact}" "s3://${BUCKET}/${PREFIX}/${artifact}" --region "$REGION"
done
sha256sum /tmp/image-inspect.json /tmp/cpu-smoke.txt /tmp/pip-freeze.txt /tmp/pip-check.txt /tmp/push.log > /tmp/SHA256SUMS
aws s3 cp /tmp/SHA256SUMS "s3://${BUCKET}/${PREFIX}/SHA256SUMS" --region "$REGION"
echo "RESULTS_DURABLE image=${IMAGE}"

