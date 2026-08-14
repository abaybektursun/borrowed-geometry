#!/usr/bin/env bash
# MERCATOR pre-launch gate. Runs on the control plane before every `pg run`.
#
# Same rationale as scripts/darwin_check.sh, which this is adapted from (§11 reuse ledger):
# py_compile does not see a missing import inside a function body, and a broken step manifest is
# only discovered after the instance boots. Three seconds here is cheaper than a burned launch, and
# §0.1 scores the executor on bugs, not on scientific outcome.
#
# MERCATOR adds two gates DARWIN did not have, both of which enforce §5/§10 mechanically:
#   * the coverage table must BUILD (every queue item disposed of);
#   * the wave-budget audit must run (the oversubscription is recorded, never silent).
set -euo pipefail
cd "$(dirname "$0")/.."

MODS=$(ls infra/pg/mercator_*.py infra/aws_pg/jobs/mercator_*.py \
          infra/pg/tests/test_mercator_*.py scripts/mercator_stamp.py 2>/dev/null \
          | grep -v provenance || true)
if [ -z "$MODS" ]; then echo "[check] no mercator modules found — nothing to check" >&2; exit 1; fi

python3 -m py_compile $MODS
echo "[check] py_compile ok ($(echo "$MODS" | wc -w | tr -d ' ') modules)"

VENV=.pgvenv/bin/python
if [ -x "$VENV" ] && "$VENV" -c "import pyflakes" 2>/dev/null; then
  OUT=$("$VENV" -m pyflakes $MODS | grep -v "imported but unused" || true)
  if [ -n "$OUT" ]; then echo "[check] PYFLAKES FAIL:"; echo "$OUT"; exit 1; fi
  echo "[check] pyflakes ok"
else
  echo "[check] pyflakes unavailable — skipped (install it in .pgvenv to re-enable)" >&2
fi

# EVERY mercator test file, DISCOVERED rather than listed — the list form is how a gate quietly
# narrows as files are added (DARWIN's own note).
NTEST=0
for T in infra/pg/tests/test_mercator_*.py; do
  [ -e "$T" ] || continue
  PYTHONPATH=. "$VENV" "$T" >/dev/null
  NTEST=$((NTEST + 1))
done
echo "[check] mercator unit tests ok ($NTEST files)"

# The reused substrates. If HUMBOLDT's or DARWIN's tests break, MERCATOR's banks, projector,
# atlas schema and graduation calculus are not the objects the spec says they are (§11).
PYTHONPATH=. "$VENV" infra/pg/tests/test_humboldt_core.py >/dev/null
PYTHONPATH=. "$VENV" infra/pg/tests/test_darwin_core.py >/dev/null
echo "[check] humboldt + darwin substrate tests ok"

# §11 reuse ledger: the 8-test CEQ dry-run suite, re-run 8/8. It lives under studies/ and `pg run`
# tars only infra/, so it CANNOT run on an instance — it runs here, before every launch, which is
# strictly stronger than the spec's "once pre-freeze". M-6 and M-7 both build on these primitives.
CEQ=studies/lineage/paligemma1-pi0/research/2026-08-12_darwin_ideation_record/09_ceq_dryruns/ceq_dryrun.py
if [ ! -f "$CEQ" ]; then echo "[check] CEQ dry-run suite missing at $CEQ" >&2; exit 1; fi
NCEQ=$(PYTHONPATH=. "$VENV" "$CEQ" | grep -c '^\[PASS\]')
if [ "$NCEQ" != "8" ]; then echo "[check] CEQ DRY-RUN FAIL: $NCEQ/8 passed"; exit 1; fi
echo "[check] ceq dry-run suite 8/8"

# §5 + §10 — the contracts that only fail loud if something evaluates them.
PYTHONPATH=. "$VENV" - <<'EOF'
from infra.pg import mercator_program as P
t = P.totals()
assert t["n_uncovered"] == 0, f"UNCOVERED QUEUE ITEMS: {P.uncovered()}"
P.coverage_table()
audit = P.wave_cap_audit()
over = [r for r in audit if r["oversubscribed_by_l40s_h"] > 0]
print(f"[check] coverage: {t['n_arms']} arms / {t['n_queue_items']} queue items / 0 uncovered")
print(f"[check] budget: {len(over)} wave(s) with per-arm caps over the wave cap "
      f"{[(r['wave'], r['oversubscribed_by_l40s_h']) for r in over]} — bound at launch by WaveBudget")
EOF

# Every job module must IMPORT and build its parser. `python3 -m <mod> --help` exercises the
# top-level imports and the whole argparse block — the two things py_compile and pyflakes both pass
# over, and the two that fail after the instance has already booted.
NJOB=0
for J in infra/aws_pg/jobs/mercator_*.py; do
  [ -e "$J" ] || continue
  MOD=$(echo "${J%.py}" | tr '/' '.')
  if ! PYTHONPATH=. "$VENV" -m "$MOD" --help >/dev/null 2>&1; then
    echo "[check] JOB MODULE FAILS TO LOAD: $MOD"
    PYTHONPATH=. "$VENV" -m "$MOD" --help 2>&1 | tail -15
    exit 1
  fi
  NJOB=$((NJOB + 1))
done
echo "[check] job modules import + build their parsers ok ($NJOB)"

# PROVENANCE MUST MATCH HEAD. `pg run` tars only infra/, so the instance has no .git and every
# atlas row takes its commit sha from the stamped file. Launching with `pg run` directly instead of
# scripts/mercator_launch.sh leaves that file stale, and the rows then claim a commit that does not
# contain the code that produced them (DARWIN journal D41). Checking it here makes the mistake
# impossible to repeat, because the gate runs before every launch.
"$VENV" - <<'EOF'
import json, pathlib, subprocess
f = pathlib.Path("infra/pg/mercator_provenance.json")
assert f.exists(), "no mercator provenance stamp — run scripts/mercator_stamp.py"
d = json.loads(f.read_text())
assert d.get("program") == "mercator", f"stamp names program {d.get('program')!r}"
head = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True,
                      text=True).stdout.strip()
assert d.get("commit_sha") == head, (
    f"provenance stamp is STALE: stamped {d.get('commit_sha')[:8]} but HEAD is {head[:8]}. "
    f"Run scripts/mercator_stamp.py (or launch via scripts/mercator_launch.sh, which does it) — "
    f"otherwise every atlas row this launch writes will name the wrong commit.")
print(f"[check] provenance stamp matches HEAD ({head[:8]})")
EOF

# every step manifest must parse and name a module that exists
"$VENV" - <<'EOF'
import json, pathlib
n = 0
for f in sorted(pathlib.Path("infra/aws_pg").glob("mercator_steps_*.json")):
    steps = json.loads(f.read_text())
    assert isinstance(steps, list) and steps, f
    for s in steps:
        assert {"name", "module"} <= set(s), (f, s)
        mod = pathlib.Path(s["module"].replace(".", "/") + ".py")
        assert mod.exists(), f"{f}: {s['module']} -> missing {mod}"
    print(f"[check] {f.name}: {len(steps)} steps ok")
    n += 1
if n == 0:
    print("[check] no mercator step manifests yet")
EOF
