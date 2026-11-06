#!/usr/bin/env bash
# Launch one BYTEGRAFT job, retrying while the G quota or capacity is short (SPEC §13.1). `pg run` raises at once
# on no capacity, and other sessions share the 32-vCPU quota. Full launcher output goes to $BG_LOG.
# Usage: BG_LOG=path bash infra/aws_pg/bg_launch.sh <tries> <gap_s> <pg run arguments...>
tries=$1; gap=$2; shift 2
for i in $(seq 1 "$tries"); do
  ./infra/aws_pg/pg run "$@" --json --detach > "$BG_LOG" 2>&1
  if grep -q '"instance_id"' "$BG_LOG"; then tail -1 "$BG_LOG"; exit 0; fi
  echo "try $i: $(tail -1 "$BG_LOG" | cut -c1-140)"
  sleep "$gap"
done
echo "no launch after $tries tries"; exit 1
