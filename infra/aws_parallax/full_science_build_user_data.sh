#!/usr/bin/env bash
set -Eeuo pipefail

REGION=us-east-1
ACCOUNT=769063704696
BUCKET=pg-lineage-769063704696
RUN_ID=__RUN_ID__
TAG=__IMAGE_TAG__
SOURCE_COMMIT=ea8c94aa04e2723be8bd5d22abb2b1979e0f58be
SOURCE_PREFIX="parallax/source/${SOURCE_COMMIT}"
REPOSITORY="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/parallax/runtime-minimal"
IMAGE="${REPOSITORY}:${TAG}"
BASE="${REPOSITORY}@sha256:e30143429c80fe75b1bc5aa2fc4e3c076c93a98aca6bad12605c9e32b2e08de0"
PREFIX="parallax/cloud-builder/${RUN_ID}"
LOG=/var/log/parallax-full-science-build.log
STATUS=/tmp/parallax-status.json
RELEASE=/tmp/parallax-release.json
BUILD=/tmp/parallax-build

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
mkdir -p "$BUILD/source"
aws s3 cp "s3://${BUCKET}/${PREFIX}/source-keys.txt" "$BUILD/source-keys.txt" --region "$REGION"
test "$(wc -l < "$BUILD/source-keys.txt")" -eq 271
aws s3 cp "s3://${BUCKET}/${PREFIX}/source/" "$BUILD/source/" --recursive --region "$REGION"
sed "s#^${SOURCE_PREFIX}/##" "$BUILD/source-keys.txt" | LC_ALL=C sort > "$BUILD/expected-source-paths.txt"
find "$BUILD/source" -type f -printf '%P\n' | LC_ALL=C sort > "$BUILD/observed-source-paths.txt"
cmp "$BUILD/expected-source-paths.txt" "$BUILD/observed-source-paths.txt"
cd "$BUILD/source"
find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$BUILD/source-sha256sums.txt"
test "$(find . -type f | wc -l)" -eq 271
test "$(du -sb . | cut -f1)" -lt 2000000
cp "$BUILD/source-sha256sums.txt" .source-sha256sums.txt
printf '%s\n' "$SOURCE_COMMIT" > .source-commit

cat > Dockerfile <<DOCKERFILE
FROM ${BASE}
LABEL org.opencontainers.image.title="parallax-full-science-runtime"
LABEL org.opencontainers.image.base.digest="sha256:e30143429c80fe75b1bc5aa2fc4e3c076c93a98aca6bad12605c9e32b2e08de0"
LABEL org.opencontainers.image.revision="${SOURCE_COMMIT}"
WORKDIR /opt/parallax
COPY infra/vast/parallax/requirements.lock /opt/parallax/infra/vast/parallax/requirements.lock
RUN python3 -m pip install --no-cache-dir -r /opt/parallax/infra/vast/parallax/requirements.lock && python3 -m pip check
COPY infra /opt/parallax/infra
COPY pyproject.toml /opt/parallax/pyproject.toml
COPY studies/lineage/cross-lineage/config /opt/parallax/studies/lineage/cross-lineage/config
COPY .source-sha256sums.txt /opt/parallax/source-sha256sums.txt
COPY .source-commit /opt/parallax/source-commit
ENV PYTHONPATH=/opt/parallax PYTHONUNBUFFERED=1 HF_HOME=/workspace/cache/huggingface TRANSFORMERS_CACHE=/workspace/cache/huggingface PARALLAX_ROOT=/workspace/parallax MPLBACKEND=Agg
RUN mkdir -p /opt/parallax-image-metadata && \
    python3 -m pip check | tee /opt/parallax-image-metadata/pip-check.txt && \
    python3 -m pip freeze --all | sort > /opt/parallax-image-metadata/pip-freeze.txt && \
    python3 -m infra.vast.parallax.cli dag-status --matrix /opt/parallax/studies/lineage/cross-lineage/config/parallax_matrix.yaml --state /tmp/parallax-dag.json > /opt/parallax-image-metadata/dag-status.json && \
    python3 -m infra.vast.parallax.image_smoke --lock /opt/parallax/infra/vast/parallax/requirements.lock --output /opt/parallax-image-metadata/image-smoke-cpu.json
DOCKERFILE

aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com"
timeout --signal=KILL 2400 docker build --platform linux/amd64 -t "$IMAGE" .
docker image inspect "$IMAGE" > /tmp/image-inspect.json
docker history --no-trunc --format '{{json .}}' "$IMAGE" > /tmp/image-history.jsonl
for artifact in image-smoke-cpu.json pip-check.txt pip-freeze.txt dag-status.json; do
  docker run --rm --platform linux/amd64 --entrypoint /bin/cat "$IMAGE" "/opt/parallax-image-metadata/${artifact}" > "/tmp/${artifact}"
done
cp "$BUILD/source-sha256sums.txt" /tmp/source-sha256sums.txt
cp "$BUILD/source-keys.txt" /tmp/source-keys.txt
printf '%s\n' "$SOURCE_COMMIT" > /tmp/source-commit.txt

docker push "$IMAGE" | tee /tmp/push.log
for artifact in image-inspect.json image-history.jsonl image-smoke-cpu.json pip-check.txt pip-freeze.txt dag-status.json source-sha256sums.txt source-keys.txt source-commit.txt push.log; do
  aws s3 cp "/tmp/${artifact}" "s3://${BUCKET}/${PREFIX}/${artifact}" --region "$REGION"
done
sha256sum /tmp/image-inspect.json /tmp/image-history.jsonl /tmp/image-smoke-cpu.json /tmp/pip-check.txt \
  /tmp/pip-freeze.txt /tmp/dag-status.json /tmp/source-sha256sums.txt /tmp/source-keys.txt /tmp/source-commit.txt /tmp/push.log > /tmp/SHA256SUMS
aws s3 cp /tmp/SHA256SUMS "s3://${BUCKET}/${PREFIX}/SHA256SUMS" --region "$REGION"
echo "RESULTS_DURABLE image=${IMAGE} source_commit=${SOURCE_COMMIT}"
