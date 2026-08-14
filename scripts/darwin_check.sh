#!/usr/bin/env bash
# DARWIN pre-launch gate. Runs on the control plane before every `pg run`.
#
# Same rationale as scripts/humboldt_check.sh: py_compile does not see a missing import inside a
# function body, and a broken step manifest is only discovered after the instance boots. Three
# seconds here is cheaper than a burned launch, and §0.1 scores the executor on bugs, not on
# scientific outcome.
set -euo pipefail
cd "$(dirname "$0")/.."

MODS=$(ls infra/pg/darwin_*.py infra/aws_pg/jobs/darwin_*.py infra/pg/tests/test_darwin_*.py \
          scripts/darwin_stamp.py 2>/dev/null | grep -v provenance || true)
if [ -z "$MODS" ]; then echo "[check] no darwin modules found — nothing to check" >&2; exit 1; fi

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

# EVERY darwin test file, discovered rather than listed: the list form silently stopped covering
# test_darwin_{figures,ceq,w0_job}.py as they were added, which is how a gate quietly narrows.
NTEST=0
for T in infra/pg/tests/test_darwin_*.py; do
  [ -e "$T" ] || continue
  PYTHONPATH=. python3 "$T" >/dev/null
  NTEST=$((NTEST + 1))
done
echo "[check] darwin unit tests ok ($NTEST files)"

# HUMBOLDT's substrate is REUSED verbatim (§13) — if its tests break, DARWIN's banks and
# projector are not the objects the spec says they are.
PYTHONPATH=. python3 infra/pg/tests/test_humboldt_core.py >/dev/null
echo "[check] humboldt substrate tests ok"

# Every job module must IMPORT and build its parser. `python3 -m <mod> --help` exercises the
# top-level imports and the whole argparse block — the two things py_compile and pyflakes both
# pass over, and the two that fail after the instance has already booted.
NJOB=0
for J in infra/aws_pg/jobs/darwin_*.py; do
  [ -e "$J" ] || continue
  MOD=$(echo "${J%.py}" | tr '/' '.')
  if ! PYTHONPATH=. python3 -m "$MOD" --help >/dev/null 2>&1; then
    echo "[check] JOB MODULE FAILS TO LOAD: $MOD"
    PYTHONPATH=. python3 -m "$MOD" --help 2>&1 | tail -15
    exit 1
  fi
  NJOB=$((NJOB + 1))
done
echo "[check] job modules import + build their parsers ok ($NJOB)"

# PROVENANCE MUST MATCH HEAD. `pg run` tars only infra/, so the instance has no .git and every
# atlas row takes its commit sha from the stamped file. Launching with `pg run` directly instead of
# scripts/darwin_launch.sh leaves that file stale, and the rows then claim a commit that does not
# contain the code that produced them — which is exactly what happened to the twelve arms run on
# 2026-08-14 (journal D41). Checking it here makes the mistake impossible to repeat, because the
# gate runs before every launch.
python3 - <<'EOF'
import json, pathlib, subprocess
f = pathlib.Path("infra/pg/darwin_provenance.json")
assert f.exists(), "no darwin provenance stamp — run scripts/darwin_stamp.py"
d = json.loads(f.read_text())
head = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True,
                      text=True).stdout.strip()
assert d.get("commit_sha") == head, (
    f"provenance stamp is STALE: stamped {d.get('commit_sha')[:8]} but HEAD is {head[:8]}. "
    f"Run scripts/darwin_stamp.py (or launch via scripts/darwin_launch.sh, which does it) — "
    f"otherwise every atlas row this launch writes will name the wrong commit.")
print(f"[check] provenance stamp matches HEAD ({head[:8]})")
EOF

# every step manifest must parse and name a module that exists
python3 - <<'EOF'
import json, pathlib
n = 0
for f in sorted(pathlib.Path("infra/aws_pg").glob("darwin_steps_*.json")):
    steps = json.loads(f.read_text())
    assert isinstance(steps, list) and steps, f
    for s in steps:
        assert {"name", "module"} <= set(s), (f, s)
        mod = pathlib.Path(s["module"].replace(".", "/") + ".py")
        assert mod.exists(), f"{f}: {s['module']} -> missing {mod}"
    print(f"[check] {f.name}: {len(steps)} steps ok")
    n += 1
if n == 0:
    print("[check] no darwin step manifests yet")
EOF
