#!/usr/bin/env bash
# Launch one BYTEGRAFT job, retrying while the G quota or capacity is short (SPEC §13.1). `pg run` raises at once
# on no capacity, and other sessions share the 32-vCPU quota. Full launcher output goes to $BG_LOG.
# Usage: BG_LOG=path bash infra/aws_pg/bg_launch.sh <tries> <gap_s> <pg run arguments...>
# The pg run arguments must hold `--s3-prefix <prefix>`; without it the script stops before launching.
# BG_DRY=1 runs every check, writes the pg run arguments to $BG_LOG with a line naming no instance, and launches nothing
# (the harness dry run's launch_args).
tries=$1; gap=$2; shift 2
prefix=
job_args=
args=("$@")
# Every BYTEGRAFT job enters the study's baked venv here, in one place: pg run starts infra.aws_pg.jobs.bytegraft_entry, which enters
# the venv and runs the job's module, put first in --args, as __main__ (chain_1 ran in the AMI's Python and exited 1, 2026-11-11).
# bytegraft_bake builds that venv, so it runs as itself.
module=${args[0]:-}
case "$module" in
  infra.aws_pg.jobs.bytegraft_bake) ;;
  infra.aws_pg.jobs.bytegraft_*)
    args[0]=infra.aws_pg.jobs.bytegraft_entry
    found=
    for ((k = 1; k < ${#args[@]}; k++)); do
      if [ "${args[k]}" = "--args" ]; then args[k + 1]="$module ${args[k + 1]:-}"; found=1; break; fi
    done
    [ -n "$found" ] || args+=(--args "$module")
    set -- "${args[@]}"
    ;;
  *) echo "bg_launch.sh: '$module' is not a BYTEGRAFT job module (infra.aws_pg.jobs.bytegraft_*); nothing launched"; exit 2 ;;
esac
for ((k = 0; k < ${#args[@]}; k++)); do
  if [ "${args[k]}" = "--s3-prefix" ]; then prefix=${args[k + 1]:-}; fi
  if [ "${args[k]}" = "--args" ]; then job_args=${args[k + 1]:-}; fi
done
if [ -z "$prefix" ]; then echo "bg_launch.sh: no --s3-prefix <prefix> among the pg run arguments; nothing launched"; exit 2; fi
# The instance gets only what pg.py ships (config.SHIPPED). A job argument naming another repo file finds nothing there:
# results/bytegraft/explore/matched_1m_2 died on --beat studies/... (2026-11-09). Such a file goes to S3 first.
PYTHONPATH=. python3 - "$job_args" <<'PY' || exit 4
import pathlib, shlex, sys
from infra.aws_pg.config import SHIPPED
bad = [t for t in shlex.split(sys.argv[1]) if not t.startswith(("s3://", "/")) and pathlib.Path(t).exists()
       and not any(t == s or t.startswith(s + "/") for s in SHIPPED)]
if bad:
    sys.exit(f"bg_launch.sh: {bad} name repo files the instance does not get (pg.py ships {SHIPPED}); put them on S3 first; nothing launched")
PY
if [ "${BG_DRY:-}" = 1 ]; then
  printf '%s\n' "$@" > "$BG_LOG"
  echo '{"instance_id": null, "dry_run": "BG_DRY=1, nothing launched"}' | tee -a "$BG_LOG"
  exit 0
fi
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
