#!/usr/bin/env bash
# ONE command that ends a session correctly (v0.8 §A3).
#
# Regenerates ledger-derived artifacts and writes HANDOFF.md, in that order, because
# copernicus_check.sh refuses the next session's first launch unless HANDOFF.md is NEWER than the
# completion report. Ordering IS the mechanism: you cannot leave a stale handoff behind.
#
#   bash scripts/copernicus_session_end.sh <session-number> "<exact next action>"
set -euo pipefail
cd "$(dirname "$0")/.."
SESSION="${1:?session number required}"
NEXT="${2:?exact next action required}"
R=studies/lineage/paligemma1-pi0/research

python3 scripts/copernicus_report.py >/dev/null
python3 scripts/copernicus_rederive.py --all > "$R/copernicus_rederivation.json" 2>&1 || {
    echo "[session-end] RE-DERIVATION DISAGREES — fix before ending the session" >&2; exit 1; }

RUNNING=$(./infra/aws_pg/pg ps 2>/dev/null | grep -c copernicus || true)
{
  echo "# COPERNICUS HANDOFF — end of session $SESSION"
  echo
  echo "Written by \`scripts/copernicus_session_end.sh\` at $(date -u +%Y-%m-%dT%H:%M:%SZ)."
  echo "Commit: $(git rev-parse HEAD) on $(git rev-parse --abbrev-ref HEAD)."
  echo
  echo "## Roster headline"
  echo '```'
  python3 scripts/copernicus_report.py | head -1
  echo '```'
  echo
  echo "## EXACT NEXT ACTION"
  echo
  echo "$NEXT"
  echo
  echo "## Open jobs"
  echo '```'
  ./infra/aws_pg/pg ps 2>/dev/null | tail -n +1
  echo '```'
  echo "(in-flight COPERNICUS instances: $RUNNING)"
  echo
  echo "## Resume steps"
  echo
  echo '1. `cd ../ntm-frozen-gemma-copernicus` and confirm `.pgvenv` symlink resolves.'
  echo '2. Read `2026-08-17_copernicus_amendment_v08.md`, then the journal tail, ledger, report.'
  echo '3. `bash scripts/copernicus_check.sh` must pass before any launch.'
  echo '4. Continue at the EXACT NEXT ACTION above; stop only at arm boundaries.'
  echo
  echo "## Ledger snapshot"
  echo '```'
  cat "$R/copernicus_arms.tsv"
  echo '```'
  echo
  echo "## Open defects / notes"
  echo
  echo "See the journal tail for anything recorded since the last handoff."
} > "$R/HANDOFF.md"
touch "$R/HANDOFF.md"
echo "[session-end] wrote $R/HANDOFF.md"
# READ the headline; regenerating the report here would make it newer than HANDOFF.md and trip
# the very freshness gate this script exists to satisfy.
python3 -c "import json;print(json.load(open('$R/copernicus_completion_report.json'))['headline'])"
