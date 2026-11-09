#!/usr/bin/env bash
# Launch one BYTEGRAFT job, retrying while the G quota or capacity is short (SPEC §13.1). `pg run` raises at once
# on no capacity, and other sessions share the 32-vCPU quota. Full launcher output goes to $BG_LOG.
# Usage: BG_LOG=path bash infra/aws_pg/bg_launch.sh <tries> <gap_s> <pg run arguments...>
# The pg run arguments must hold `--s3-prefix <prefix>`; without it the script stops before launching.
tries=$1; gap=$2; shift 2
prefix=
args=("$@")
for ((k = 0; k < ${#args[@]}; k++)); do
  if [ "${args[k]}" = "--s3-prefix" ]; then prefix=${args[k + 1]:-}; fi
done
if [ -z "$prefix" ]; then echo "bg_launch.sh: no --s3-prefix <prefix> among the pg run arguments; nothing launched"; exit 2; fi
for i in $(seq 1 "$tries"); do
  ./infra/aws_pg/pg run "$@" --json --detach > "$BG_LOG" 2>&1
  if grep -q '"instance_id"' "$BG_LOG"; then
    # A bytegraft job leaves the active registry at launch (2026-11-09, infra/aws_pg/operations/2026-11-09_reconcile_agent_and_bytegraft.md).
    # The laptop's launchd agent com.pglineage.reconcile starts a headless `claude -p` for every registered job that reaches a terminal
    # state; it syncs the job's whole out/ to the laptop and then acks it. For a bytegraft job that breaks three standing rules: the laptop
    # is a control plane and does not download a round job's output (tens of GB), no more than two agents run on the laptop at once, and
    # no agent runs on an unnamed model. The session's operations agent watches the job through its STATUS and metrics.json instead.
    ./infra/aws_pg/pg ack "$prefix" >> "$BG_LOG" 2>&1 || { echo "launched, but pg ack $prefix failed (see $BG_LOG): ack it by hand now"; exit 3; }
    grep '"instance_id"' "$BG_LOG" | tail -1
    exit 0
  fi
  echo "try $i: $(tail -1 "$BG_LOG" | cut -c1-140)"
  sleep "$gap"
done
echo "no launch after $tries tries"; exit 1
