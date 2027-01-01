from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_exp19d_real_zoo_dry_run(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    out_dir = tmp_path / "exp19d_dry"
    cmd = [
        sys.executable,
        "-m", "studies.borrowed_geometry.run_exp19d_aws",
        "--out", str(out_dir),
        "--dry",
    ]
    proc = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["experiment"] == "exp19d_real_hf_zoo_audit"
    assert summary["n_models"] == 1
    assert "margin_chi" in summary["records"][0]
