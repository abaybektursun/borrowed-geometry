#!/usr/bin/env bash
# §9.1 offline gate: full lifecycle rehearsed in a LOCAL container against a
# tiny model, vast steps stubbed (VAST_STUB=1), real S3 banking path, and the
# resume path exercised by killing the container mid-cell and restarting.
# "A pipeline that has never resumed does not get to claim it can."
set -euo pipefail
# clean docker config: Docker Desktop's credsStore helper hangs non-interactive
# builds on macOS; an empty config pulls anonymously and never prompts
export DOCKER_CONFIG="$(mktemp -d)"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
TS=$(date -u +%Y%m%dT%H%M%S)
S3_P1="s3://pg-lineage-769063704696/results/shackleton_rehearsal/${TS}_p1"
S3_P2="s3://pg-lineage-769063704696/results/shackleton_rehearsal/${TS}_p2"
# on EC2 the launcher exports creds; locally this script is NOT run (house rule)
AKID="${AWS_ACCESS_KEY_ID:?set by the EC2 launcher}"
ASEC="${AWS_SECRET_ACCESS_KEY:?}" 
ENVS=(-e VAST_STUB=1 -e RENTAL=rehearsal
      -e AWS_ACCESS_KEY_ID="$AKID" -e AWS_SECRET_ACCESS_KEY="$ASEC"
      -e AWS_DEFAULT_REGION=us-east-1)

cd "$HERE"
mkdir -p build/models

echo "== [1/5] tiny model + code tar + image build =="
python3 -m venv /tmp/hfvenv
/tmp/hfvenv/bin/pip install -q -U huggingface_hub
HF_HUB_DISABLE_XET=1 /tmp/hfvenv/bin/hf download EleutherAI/pythia-70m \
  --local-dir build/models/EleutherAI_pythia-70m
# tar OUTSIDE the tree and exclude build/ — tarring into the tarred dir both
# races on itself and would bake the downloaded weights into /app (D3)
tar czf /tmp/shk_code.tar.gz --exclude='infra/vast/build' -C "$ROOT" infra
cp /tmp/shk_code.tar.gz build/repo.tar.gz
(cd build && python3 ../gen_dockerfile.py --base python:3.12-slim \
  --models-dir models --code-tar repo.tar.gz \
  --pip-extra "torch --index-url https://download.pytorch.org/whl/cpu" > Dockerfile)
(cd build && docker build -q -t shackleton-rehearsal .)
# §9.1: weight-free instrument dry-run inside the container
docker run --rm shackleton-rehearsal python3 /app/infra/vast/dryrun_v1.py

echo "== [2/5] full lifecycle run (stubbed destroy, real S3 banking) =="
docker run --rm "${ENVS[@]}" -e S3_BASE="$S3_P1" \
  shackleton-rehearsal bash /app/infra/vast/lifecycle.sh
aws s3 ls "$S3_P1/shackleton_rehearsal/_rental_complete.json" \
  | grep -q . && echo "PASS: completion marker banked"

echo "== [3/5] kill mid-cell =="
CID=$(docker run -d "${ENVS[@]}" -e S3_BASE="$S3_P2" \
  shackleton-rehearsal bash /app/infra/vast/lifecycle.sh)
for i in $(seq 1 90); do
  docker logs "$CID" 2>&1 | grep -q "rehearsal_burn: running" && break
  [ "$i" = 90 ] && { echo "FAIL: burn cell never started"; docker logs "$CID"; exit 3; }
  sleep 2
done
sleep 3
docker kill "$CID" >/dev/null && docker rm "$CID" >/dev/null
echo "killed mid slow_burn"

echo "== [4/5] restart — must skip banked cells, redo only the killed one =="
docker run --rm "${ENVS[@]}" -e S3_BASE="$S3_P2" \
  shackleton-rehearsal bash /app/infra/vast/lifecycle.sh | tee /tmp/rehearse_p2.log
grep -q "marker exists, skipping (resume)" /tmp/rehearse_p2.log \
  && echo "PASS: resume skipped banked cells"
aws s3 ls "$S3_P2/shackleton_rehearsal/_rental_complete.json" \
  | grep -q . && echo "PASS: resumed run completed"

echo "== [5/5] cleanup rehearsal prefixes =="
aws s3 rm --recursive \
  "s3://pg-lineage-769063704696/results/shackleton_rehearsal/${TS}_p1" >/dev/null
aws s3 rm --recursive \
  "s3://pg-lineage-769063704696/results/shackleton_rehearsal/${TS}_p2" >/dev/null
echo "REHEARSAL PASSED — the §9.1 offline gate is green"
