#!/usr/bin/env bash
# HUMBOLDT pre-launch gate. Runs on the control plane before every `pg run`.
#
# Two launches were burned by defects this catches in three seconds: a missing `import torch`
# inside a function body (py_compile does not see it, pyflakes does) and a `require(name, ok, **ev)`
# collision. The launcher now refuses to ship code that fails here.
set -euo pipefail
cd "$(dirname "$0")/.."

MODS="infra/pg/humboldt_core.py infra/pg/humboldt_weights.py infra/pg/humboldt_smoke.py
      infra/pg/humboldt_act.py infra/aws_pg/jobs/humboldt_a1.py infra/aws_pg/jobs/humboldt_a2.py
      infra/aws_pg/jobs/humboldt_a3.py infra/aws_pg/jobs/humboldt_a4.py
      infra/aws_pg/jobs/humboldt_a5.py infra/aws_pg/jobs/humboldt_b1.py
      infra/aws_pg/jobs/humboldt_b2.py infra/aws_pg/jobs/humboldt_b3.py
      infra/aws_pg/jobs/humboldt_b4.py infra/aws_pg/jobs/humboldt_figures.py
      infra/aws_pg/jobs/humboldt_offline_gate.py infra/aws_pg/jobs/humboldt_corpus_probe.py
      infra/pg/tests/test_humboldt_core.py infra/pg/tests/test_humboldt_figures.py
      scripts/humboldt_verify.py scripts/humboldt_synth_atlas.py"

python3 -m py_compile $MODS
echo "[check] py_compile ok"

VENV=.pgvenv/bin/python
if [ -x "$VENV" ] && "$VENV" -c "import pyflakes" 2>/dev/null; then
  # undefined names / unused locals are the failure class that burned two launches.
  OUT=$("$VENV" -m pyflakes $MODS | grep -v "imported but unused" || true)
  if [ -n "$OUT" ]; then echo "[check] PYFLAKES FAIL:"; echo "$OUT"; exit 1; fi
  echo "[check] pyflakes ok"
else
  echo "[check] pyflakes unavailable — skipped (install it in .pgvenv to re-enable)" >&2
fi

PYTHONPATH=. python3 infra/pg/tests/test_humboldt_core.py >/dev/null
echo "[check] core unit tests ok"
if python3 -c "import pandas, matplotlib, pyarrow" 2>/dev/null; then
  PYTHONPATH=. python3 infra/pg/tests/test_humboldt_figures.py >/dev/null
  echo "[check] figures assembly test ok"
  # the validity self-audit must pass on a schema-faithful synthetic atlas, or it cannot be
  # trusted to audit the real one.
  T=$(mktemp -d)
  PYTHONPATH=. python3 scripts/humboldt_synth_atlas.py "$T/arms" >/dev/null
  PYTHONPATH=. python3 scripts/humboldt_verify.py --src "$T/arms" >/dev/null
  echo "[check] validity self-audit ok"
  rm -rf "$T"
else
  echo "[check] pandas/matplotlib absent locally — figures test skipped" >&2
fi

# every step manifest must parse and name a module that exists
python3 - <<'EOF'
import json, pathlib
for f in sorted(pathlib.Path("infra/aws_pg").glob("humboldt_steps_*.json")):
    steps = json.loads(f.read_text())
    assert isinstance(steps, list) and steps, f
    for s in steps:
        assert {"name", "module"} <= set(s), (f, s)
        mod = pathlib.Path(s["module"].replace(".", "/") + ".py")
        assert mod.exists(), f"{f}: {s['module']} -> missing {mod}"
    print(f"[check] {f.name}: {len(steps)} steps ok")
EOF
