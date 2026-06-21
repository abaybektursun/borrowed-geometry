#!/usr/bin/env bash
# Run a Modal entrypoint with CLEAN output + an unmistakable terminal status.
#
#   scripts/run_modal.sh infra.modal_destroy::preflight
#   scripts/run_modal.sh infra.modal_destroy::full  /tmp/destroy_full.log
#
# Why: `modal run` floods stdout with "WARNING: Logs may not be continuous",
# which buried a SIGSEGV once. This strips that noise, tees a clean log, and
# ALWAYS ends with a single PASS/FAIL line carrying modal's real exit code — so
# a crash (even a Python-less segfault) is visible at a glance, not silence.
set -uo pipefail

ENTRY="${1:?usage: run_modal.sh <module::fn> [logfile]}"
LOG="${2:-/tmp/modal_$(echo "$ENTRY" | tr ':/.' '___').log}"
GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

echo "[run_modal] $ENTRY  (git=$GIT_SHA)  -> $LOG"
GIT_SHA="$GIT_SHA" modal run -m "$ENTRY" 2>&1 \
  | grep --line-buffered -vE 'Logs may not be continuous' \
  | tee "$LOG"
code=${PIPESTATUS[0]}

echo "============================================================"
if [ "$code" -eq 0 ]; then
  echo "[run_modal] PASS  $ENTRY  exit=0"
else
  echo "[run_modal] FAIL  $ENTRY  exit=$code  — last real lines:"
  grep -vE 'Logs may not be continuous|\.npz:|UserWarning|gym.logger' "$LOG" \
    | grep -vE '^\s*$' | tail -12
fi
echo "============================================================"
exit "$code"
