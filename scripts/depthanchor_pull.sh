#!/usr/bin/env bash
# Pull one DEPTHANCHOR job's banked artifacts into the study tree so they are committed beside the prose
# that cites them. Large arrays stay in S3 and are cited by URI: `frames.npz` (15 MB of images),
# `films.npz` (rollout frames), `dmon.log`, and `records.json` when it is over 8 MB.
#
#   bash scripts/depthanchor_pull.sh results/depthanchor/preflight/7 preflight/7
set -euo pipefail
P="fuelos"; R="us-east-1"; B=pg-lineage-769063704696
PREFIX="${1:?usage: depthanchor_pull.sh <s3 prefix under the bucket> <local subdir under results/>}"
SUBDIR="${2:?}"
DEST="studies/depthanchor/results/${SUBDIR}/out"
mkdir -p "$DEST"
aws s3 sync "s3://$B/$PREFIX/out/" "$DEST" \
  --exclude 'frames.npz' --exclude 'films.npz' --exclude 'dmon.log' \
  --exclude 'pack/frames.npz' \
  --profile "$P" --region "$R"
# STATUS and the heartbeat live beside out/, and both are evidence about the run itself
aws s3 cp "s3://$B/$PREFIX/STATUS" "studies/depthanchor/results/${SUBDIR}/STATUS" \
  --profile "$P" --region "$R" || true
for f in "$DEST"/records.json "$DEST"/merged_records.json; do
  if [ -f "$f" ] && [ "$(wc -c < "$f")" -gt 8000000 ]; then
    echo "$f is $(wc -c < "$f") bytes; leaving it in S3 only (cited by URI)" > "$f.TOO_LARGE"
    rm -f "$f"
  fi
done
echo "pulled $PREFIX -> $DEST"
du -sh "$DEST"
