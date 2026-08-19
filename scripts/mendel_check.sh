#!/usr/bin/env bash
# MENDEL pre-launch gate. Runs on the control plane before every `pg run`.
#
# Adapted from scripts/copernicus_check.sh (§13 reuse ledger: schemas copied from COPERNICUS).
# py_compile does not see a missing import inside a function body, and three seconds here is
# cheaper than a burned launch — this program is scored on bugs, not on scientific outcome.
#
# Three things must hold before any arm reaches an instance:
#   1. every mendel module compiles and is pyflakes-clean
#      (this used to filter out "imported but unused", which hid five real dead imports —
#       including one created by a refactor the same afternoon. The filter is gone.)
#   2. the §9 dry-run gate passes at the sha being shipped
#   3. the §9 handoff contract holds (a completion report without a NEWER HANDOFF.md is stale)
set -euo pipefail
cd "$(dirname "$0")/.."

MODS=$(ls infra/pg/mendel_*.py infra/aws_pg/jobs/mendel_*.py scripts/mendel_*.py 2>/dev/null \
         | grep -v provenance || true)
if [ -z "$MODS" ]; then echo "[check] no mendel modules found" >&2; exit 1; fi

python3 -m py_compile $MODS
echo "[check] py_compile ok ($(echo "$MODS" | wc -w | tr -d ' ') modules)"

VENV=.pgvenv/bin/python
if [ -x "$VENV" ] && "$VENV" -c "import pyflakes" 2>/dev/null; then
  OUT=$("$VENV" -m pyflakes $MODS || true)
  if [ -n "$OUT" ]; then echo "[check] PYFLAKES FAIL:"; echo "$OUT"; exit 1; fi
  echo "[check] pyflakes ok"
elif python3 -c "import pyflakes" 2>/dev/null; then
  OUT=$(python3 -m pyflakes $MODS || true)
  if [ -n "$OUT" ]; then echo "[check] PYFLAKES FAIL:"; echo "$OUT"; exit 1; fi
  echo "[check] pyflakes ok"
else
  echo "[check] pyflakes unavailable — skipped" >&2
fi

# §9 HANDOFF CONTRACT. A session that ends without writing HANDOFF.md leaves the next executor to
# reconstruct state from a transcript. The next session's FIRST launch is refused unless
# HANDOFF.md exists and is NEWER than the completion report.
R=studies/lineage/paligemma1-pi0/research
if [ -f "$R/mendel_completion_report.json" ]; then
  if [ ! -f "$R/MENDEL_HANDOFF.md" ]; then
    echo "[check] REFUSED: a completion report exists but MENDEL_HANDOFF.md does not." >&2
    exit 1
  fi
  # Freshness is judged by COMMIT time when both files are committed, and only by mtime when one
  # is not. Filesystem mtimes do not survive `git clone` or `git worktree add` -- a fresh checkout
  # writes the two files in arbitrary order, and this check refused on a one-second gap that meant
  # nothing. Both written in the SAME commit is the normal case (mendel_session_end.sh writes them
  # together) and must pass, so the refusal is on strictly-older, not on not-newer.
  RT=$(git log -1 --format=%ct -- "$R/mendel_completion_report.json" 2>/dev/null || true)
  HT=$(git log -1 --format=%ct -- "$R/MENDEL_HANDOFF.md" 2>/dev/null || true)
  if [ -n "$RT" ] && [ -n "$HT" ] && git diff --quiet HEAD -- "$R/MENDEL_HANDOFF.md" \
       "$R/mendel_completion_report.json" 2>/dev/null; then
    if [ "$HT" -lt "$RT" ]; then
      echo "[check] REFUSED: MENDEL_HANDOFF.md was committed before the completion report — stale." >&2
      exit 1
    fi
    echo "[check] handoff contract ok (git time)"
  else
    # one of them is uncommitted -- this is mid-session, where mtime IS the meaningful signal
    if [ "$R/mendel_completion_report.json" -nt "$R/MENDEL_HANDOFF.md" ]; then
      echo "[check] REFUSED: MENDEL_HANDOFF.md is older than the completion report — it is stale." >&2
      exit 1
    fi
    echo "[check] handoff contract ok (mtime)"
  fi

# 1b. the provenance stamp must be CURRENT. `infra/pg/mendel_provenance.json` is gitignored but
# still SHIPS -- package_code() tars the working tree -- and mendel_core stamps every atlas row
# from it. A stale stamp therefore mislabels a whole run's provenance while `git status` stays
# clean, which is exactly how it went unnoticed until MN-13's launch. Re-stamp, then verify.
python3 scripts/mendel_stamp.py >/dev/null
STAMPED=$(python3 -c "import json,pathlib; print(json.loads(pathlib.Path('infra/pg/mendel_provenance.json').read_text())['commit_sha'])")
HEAD_SHA=$(git rev-parse HEAD)
if [ "$STAMPED" != "$HEAD_SHA" ]; then
  echo "[check] STAMP STALE: provenance says ${STAMPED:0:8}, HEAD is ${HEAD_SHA:0:8}"; exit 1
fi
echo "[check] provenance stamp current (${HEAD_SHA:0:8})"
fi

# The freeze record and the arm ledger are part of the shipped state: an arm that is not in the
# roster cannot be reported against the 23-row contract.
test -f "$R/2026-08-19_mendel_freeze.md" || { echo "[check] freeze record missing" >&2; exit 1; }
test -f "$R/mendel_arms.tsv" || { echo "[check] arm ledger missing" >&2; exit 1; }
ROWS=$(grep -vc '^#' "$R/mendel_arms.tsv")
if [ "$ROWS" -ne 23 ]; then
  echo "[check] REFUSED: arm ledger has $ROWS rows, the charter counts 23." >&2; exit 1
fi
echo "[check] roster ok (23 rows)"

python3 -m pytest tests/test_mendel_*.py -q
echo "[check] §9 dry-run gate ok"
