"""Build the schema-faithful SYNTHETIC atlas used by the pre-launch gate.

Same emitters as `infra/pg/tests/test_humboldt_figures.py`, exposed as a script so
`scripts/humboldt_check.sh` can hand the validity self-audit a directory to audit. If the audit
cannot pass on a synthetic atlas built to the frozen schema, it cannot be trusted on the real one.

Usage: PYTHONPATH=. python3 scripts/humboldt_synth_atlas.py <dest-dir>
"""
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "humboldt_figures_test", ROOT / "infra/pg/tests/test_humboldt_figures.py")
_tf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tf)


def main():
    assert len(sys.argv) == 2, "usage: humboldt_synth_atlas.py <dest-dir>"
    dest = pathlib.Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    _tf._build(dest)
    print(f"synthetic atlas built at {dest}")


if __name__ == "__main__":
    main()
