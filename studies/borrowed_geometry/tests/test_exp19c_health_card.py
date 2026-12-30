"""Gate-2 end-to-end tests for Exp 19C (Circuit Health Card Calibration)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_exp19c_health_card_calibration_dry_run(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    cmd = [
        sys.executable,
        "-m", "studies.borrowed_geometry.run_exp19c_aws",
        "--out", str(tmp_path / "exp19c_dry"),
        "--dry",
    ]
    proc = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    summ_p = tmp_path / "exp19c_dry" / "summary.json"
    assert summ_p.exists()
    d = json.loads(summ_p.read_text())
    assert d["n_checkpoints_total"] == 4
    assert d["n_perturbed_checkpoints"] == 3
