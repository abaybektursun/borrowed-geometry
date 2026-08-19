#!/usr/bin/env bash
# Pre-launch lint for the PLENUM modules. Run this BEFORE every pg launch.
#
# Written because a slice-based edit deleted the line `cotrain = (a.unit == "U3c")` while removing the
# lerobot-train branch, and both the U3 and U1 jobs died on `NameError: name 'cotrain' is not defined`
# after their 15GB weight downloads. `py_compile` passes on a NameError, and the hand-rolled AST scan
# in plenum_offline only checks undefined CALLS, not undefined NAMES.
#
# pyflakes catches undefined names properly. It is not on the pg AMI, so this runs on the control
# plane, where it costs a second and saves a job cycle.
set -eu
cd "$(dirname "$0")/.."
FILES="infra/aws_pg/jobs/plenum_*.py infra/pg/plenum_*.py scripts/plenum_map_render.py"

echo "[lint] py_compile"
python3 -m py_compile $FILES

PF=""
for c in pyflakes /Library/Frameworks/Python.framework/Versions/3.13/bin/pyflakes; do
  command -v "$c" >/dev/null 2>&1 && { PF="$c"; break; }
done
if [ -z "$PF" ]; then
  echo "[lint] FAIL: pyflakes not found — the undefined-name check is the whole point of this script" >&2
  exit 1
fi

echo "[lint] pyflakes (undefined names / unused locals)"
# Only the classes that break a run. Unused imports are noise here.
if $PF $FILES 2>&1 | grep -E "undefined name|local variable .* referenced before assignment"; then
  echo "[lint] FAIL: undefined name(s) above would crash a job after its weight download" >&2
  exit 1
fi
echo "[lint] OK"
