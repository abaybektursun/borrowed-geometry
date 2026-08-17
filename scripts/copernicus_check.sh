#!/usr/bin/env bash
# COPERNICUS pre-launch gate. Runs on the control plane before every `pg run`.
#
# Adapted from scripts/mercator_check.sh (§14.2 reuse ledger). py_compile does not see a missing
# import inside a function body, and three seconds here is cheaper than a burned launch — §0.1
# scores the executor on bugs, not on scientific outcome.
#
# COPERNICUS's addition: the §14.2 DRY-RUN GATE is part of the pre-launch check, not a thing that
# was run once by hand. No arm reaches a GPU unless every planted-effect/null test still passes at
# the sha being shipped.
set -euo pipefail
cd "$(dirname "$0")/.."

MODS=$(ls infra/pg/copernicus_*.py infra/aws_pg/jobs/copernicus_*.py scripts/copernicus_stamp.py \
          2>/dev/null | grep -v provenance || true)
if [ -z "$MODS" ]; then echo "[check] no copernicus modules found" >&2; exit 1; fi

python3 -m py_compile $MODS
echo "[check] py_compile ok ($(echo "$MODS" | wc -w | tr -d ' ') modules)"

VENV=.pgvenv/bin/python
if [ -x "$VENV" ] && "$VENV" -c "import pyflakes" 2>/dev/null; then
  OUT=$("$VENV" -m pyflakes $MODS | grep -v "imported but unused" || true)
  if [ -n "$OUT" ]; then echo "[check] PYFLAKES FAIL:"; echo "$OUT"; exit 1; fi
  echo "[check] pyflakes ok"
else
  echo "[check] pyflakes unavailable — skipped" >&2
fi

python3 -m pytest tests/test_copernicus_core.py tests/test_copernicus_a1.py \
                  tests/test_copernicus_a2.py -q
echo "[check] §14.2 dry-run gate ok"
