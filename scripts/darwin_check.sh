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
