"""Weight-free dry run of the control forward: the screen job's dry run (tiny random Olmo 3), a fabricated run 1 from that bank (s = 1, run 1's E
= this bank's E_repeat, E line 0), the verdict (must exit 0), and two broken inputs: run 1's E taken from the shuffled pass (known_E must miss:
exit 3) and a bank without screen.npz (exit 5).
    uv run --offline --no-project --with "transformers>=5.5" --with torch --with tokenizers --with numpy \
        python studies/mechanics/scripts/next0_control_forward/dryrun.py --out <dir>
"""
import argparse
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from infra.aws_pg.jobs import neurons_job as NJ  # noqa: E402
from infra.aws_pg.jobs import neurons_screen as SCR  # noqa: E402


def fabricate(bank: pathlib.Path, d: pathlib.Path, kind: str):
    z = np.load(bank / "screen.npz")
    d.mkdir(parents=True, exist_ok=True)
    E = z[f"{kind}__D"] - z["A__D"]
    np.savez(d / "signatures.npz", s=np.ones_like(E), valid=np.ones(E.shape, bool), E=E)
    (d / "families.json").write_text(json.dumps({"lines": {"E": 0.0}}))


def verdict(bank, run1, out) -> int:
    r = subprocess.run([sys.executable, "-I", str(HERE / "verdict.py"), "--bank", str(bank), "--run1", str(run1), "--out", str(out)],
                       capture_output=True, text=True)
    print(r.stdout.strip())
    return r.returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = pathlib.Path(ap.parse_args().out)
    assert NJ.dry(SCR, out / "screen") == 0, "the screen job's dry run is not green"
    bank = out / "screen" / "job"
    fabricate(bank, out / "run1", "repeat")
    fabricate(bank, out / "run1_shuffled", "shuffled")
    shutil.copytree(bank, out / "bank_incomplete", dirs_exist_ok=True)
    (out / "bank_incomplete" / "screen.npz").unlink()
    got = [verdict(bank, out / "run1", out / "verdict"), verdict(bank, out / "run1_shuffled", out / "verdict_shuffled"),
           verdict(out / "bank_incomplete", out / "run1", out / "verdict_incomplete")]
    assert got == [0, 3, 5], got
    print(f"NEXT0_DRYRUN_OK: exits {got} (green; run 1's E from the shuffled pass misses known_E; an incomplete bank stops)")
