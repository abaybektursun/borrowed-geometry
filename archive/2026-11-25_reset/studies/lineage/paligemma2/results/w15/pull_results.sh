#!/usr/bin/env bash
# Pull W15 Stage-0 result JSONs from S3 into this dir (flat naming, mirroring ../w14/),
# ready to `git add` + commit. Idempotent; skips runs that have not landed yet.
# Reads via the fuelos profile (pg-lineage account; the laptop default creds are a different
# account). Run from anywhere.
set -euo pipefail

BUCKET="s3://pg-lineage-769063704696/results"
PROFILE="--profile fuelos"
DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# (S3 run prefix) -> (local-flat-basename) for out/metrics.json + out/controls.json + out/split_audit.json
declare -a RUNS=(
  "w15_preflight:preflight"
  "w15_install_pt:install_pt"
  "w15_install_mix:install_mix"
  "w15_retention_pt:retention_pt"
  "w15_retention_mix:retention_mix"
)

pull_one() {  # $1=s3 key under out/, $2=local path
  if aws s3 ls "$1" $PROFILE >/dev/null 2>&1; then
    aws s3 cp "$1" "$2" $PROFILE >/dev/null
    echo "  pulled $(basename "$2")"
  fi
}

for r in "${RUNS[@]}"; do
  prefix="${r%%:*}"; flat="${r##*:}"
  echo "[$prefix]"
  if [ "$flat" = "preflight" ]; then
    pull_one "$BUCKET/$prefix/out/preflight.json"   "$DEST/preflight.json"
    pull_one "$BUCKET/$prefix/out/split_audit.json" "$DEST/preflight_split_audit.json"
  else
    pull_one "$BUCKET/$prefix/out/metrics.json"     "$DEST/${flat}_metrics.json"
    pull_one "$BUCKET/$prefix/out/controls.json"    "$DEST/${flat}_controls.json"
    pull_one "$BUCKET/$prefix/out/split_audit.json" "$DEST/${flat}_split_audit.json"
  fi
done

echo "Done. Review, then: git add studies/lineage/paligemma2/results/w15/*.json"
