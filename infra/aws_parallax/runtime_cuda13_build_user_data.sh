#!/usr/bin/env bash
set -Eeuo pipefail

REGION=us-east-1
ACCOUNT=769063704696
BUCKET=pg-lineage-769063704696
RUN_ID=__RUN_ID__
TAG=__IMAGE_TAG__
REPOSITORY="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/parallax/runtime-minimal"
IMAGE="${REPOSITORY}:${TAG}"
BASE='769063704696.dkr.ecr.us-east-1.amazonaws.com/parallax/runtime-minimal@sha256:04373f00e4c7f751a7b0729fa879194f01a990fe9debe34e13f10ca9afd26bdd'
PREFIX="parallax/cloud-builder/${RUN_ID}"
LOG=/var/log/parallax-runtime-cuda13-build.log
STATUS=/tmp/parallax-status.json
RELEASE=/tmp/parallax-release.json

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
FROM 769063704696.dkr.ecr.us-east-1.amazonaws.com/parallax/runtime-minimal@sha256:04373f00e4c7f751a7b0729fa879194f01a990fe9debe34e13f10ca9afd26bdd
LABEL org.opencontainers.image.title="parallax-cuda13-runtime"
LABEL org.opencontainers.image.base.digest="sha256:04373f00e4c7f751a7b0729fa879194f01a990fe9debe34e13f10ca9afd26bdd"

# One bounded package per layer avoids another multi-gigabyte monolithic layer.
RUN python3 -m pip install --no-cache-dir --no-deps cuda-pathfinder==1.5.6
RUN python3 -m pip install --no-cache-dir --no-deps cuda-bindings==13.3.1
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-cublas==13.1.1.3
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-cuda-cupti==13.0.85
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-cuda-nvrtc==13.0.88
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-cuda-runtime==13.0.96
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-cudnn-cu13==9.20.0.48
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-cufft==12.0.0.61
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-cufile==1.15.1.6
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-curand==10.4.0.35
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-cusolver==12.0.4.66
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-cusparse==12.6.3.3
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-cusparselt-cu13==0.8.1
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-nccl-cu13==2.29.7
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-nvjitlink==13.3.33
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-nvshmem-cu13==3.4.5
RUN python3 -m pip install --no-cache-dir --no-deps nvidia-nvtx==13.0.85
RUN python3 -m pip install --no-cache-dir --no-deps triton==3.7.1
RUN python3 -m pip install --no-cache-dir --no-deps cuda-toolkit==13.0.3.0

RUN mkdir -p /opt/parallax-runtime-metadata && \
    python3 -m pip check | tee /opt/parallax-runtime-metadata/pip-check.txt && \
    python3 -m pip list --format=freeze > /opt/parallax-runtime-metadata/pip-freeze.txt
COPY cpu_smoke.py /tmp/cpu_smoke.py
RUN python3 /tmp/cpu_smoke.py > /opt/parallax-runtime-metadata/cpu-smoke.json && rm /tmp/cpu_smoke.py
DOCKERFILE

cat > /tmp/parallax-build/cpu_smoke.py <<'PY'
import json
import torch
import transformers
import peft
from transformers import PaliGemmaForConditionalGeneration

x = torch.tensor([2.0], requires_grad=True)
(x * x).sum().backward()
assert x.grad is not None and x.grad.item() == 4.0
assert torch.version.cuda == "13.0", torch.version.cuda
assert torch.cuda.is_available() is False
print(json.dumps({
    "status": "GREEN_CPU_IMPORT_AND_AUTOGRAD",
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "transformers": transformers.__version__,
    "peft": peft.__version__,
    "paligemma_class": PaliGemmaForConditionalGeneration.__name__,
    "autograd_gradient": x.grad.item(),
}, sort_keys=True))
PY

aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com"
timeout --signal=KILL 2400 docker build --platform linux/amd64 \
  --label "org.opencontainers.image.revision=${RUN_ID}" -t "$IMAGE" /tmp/parallax-build

docker image inspect "$IMAGE" > /tmp/image-inspect.json
docker history --no-trunc --format '{{json .}}' "$IMAGE" > /tmp/image-history.jsonl
docker run --rm --platform linux/amd64 --entrypoint /bin/cat "$IMAGE" \
  /opt/parallax-runtime-metadata/cpu-smoke.json > /tmp/cpu-smoke.json
docker run --rm --platform linux/amd64 --entrypoint /bin/cat "$IMAGE" \
  /opt/parallax-runtime-metadata/pip-freeze.txt > /tmp/pip-freeze.txt
docker run --rm --platform linux/amd64 --entrypoint /bin/cat "$IMAGE" \
  /opt/parallax-runtime-metadata/pip-check.txt > /tmp/pip-check.txt

docker push "$IMAGE" | tee /tmp/push.log
for artifact in image-inspect.json image-history.jsonl cpu-smoke.json pip-freeze.txt pip-check.txt push.log; do
  aws s3 cp "/tmp/${artifact}" "s3://${BUCKET}/${PREFIX}/${artifact}" --region "$REGION"
done
sha256sum /tmp/image-inspect.json /tmp/image-history.jsonl /tmp/cpu-smoke.json \
  /tmp/pip-freeze.txt /tmp/pip-check.txt /tmp/push.log > /tmp/SHA256SUMS
aws s3 cp /tmp/SHA256SUMS "s3://${BUCKET}/${PREFIX}/SHA256SUMS" --region "$REGION"
echo "RESULTS_DURABLE image=${IMAGE}"
