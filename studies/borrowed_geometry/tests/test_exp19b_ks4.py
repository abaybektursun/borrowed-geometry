"""Gate-2 unit tests for Constructed-4L v3 and Exp 19B (KS-4 Universality Closure)."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from studies.borrowed_geometry.lib.constructed_4l_v3 import (
    build_constructed_4l_v3_operator,
    build_rowshuffle_constructed_4l_v3_operator,
)
from studies.borrowed_geometry.lib.tasks import InContextLinearRegressionTask


def test_constructed_4l_v3_invariants_and_l23_gain() -> None:
    op = build_constructed_4l_v3_operator(compute_dtype=torch.bfloat16)
    assert op.mlp_param_count() == 0
    assert op.state_dict_mb() < 2.1
    assert op.n_layers == 4

    # Verify analytical L0..3 beats L0..1 on 2nd-half C1a by >= 0.05 MSE (0 SGD!)
    op_f32 = build_constructed_4l_v3_operator(compute_dtype=torch.float32)
    U = op_f32._slot_basis.float()
    task = InContextLinearRegressionTask(d=8, noise_std=0.1)
    b_tr = task.sample(96, 64, seed=19401)
    b_te = task.sample(96, 64, seed=19402)

    def _enc(b):
        x = b.inputs
        h = torch.zeros(x.shape[0], x.shape[1], 256)
        h = h + (x[:, :, :8] / math.sqrt(8.0)) @ U[:, :8].T
        h = h + (x[:, :, 8:9] * 0.5) @ U[:, 32:33].T
        h = h + 4.0 * U[:, 64].view(1, 1, 256)
        return h

    with torch.no_grad():
        h_half_tr = op_f32.sub_slice(0, 1)(_enc(b_tr))
        h_full_tr = op_f32(_enc(b_tr))
        h_half_te = op_f32.sub_slice(0, 1)(_enc(b_te))
        h_full_te = op_f32(_enc(b_te))

    m_tr = b_tr.mask.bool().clone()
    m_te = b_te.mask.bool().clone()
    m_tr[:, :65] = False
    m_te[:, :65] = False
    y_tr, y_te = b_tr.targets[m_tr].numpy(), b_te.targets[m_te].numpy()

    def _ridge_mse(Htr, Hte):
        w = np.linalg.solve(Htr.T @ Htr + 1e-4 * np.eye(256), Htr.T @ y_tr)
        return float(np.mean((Hte @ w - y_te) ** 2))

    mse_half = _ridge_mse(h_half_tr[m_tr].numpy(), h_half_te[m_te].numpy())
    mse_full = _ridge_mse(h_full_tr[m_tr].numpy(), h_full_te[m_te].numpy())
    assert mse_full < mse_half - 0.05, f"Expected L0..3 ({mse_full:.4f}) to beat L0..1 ({mse_half:.4f}) by >=0.05"

    # RowShuffle null destroys structure cleanly
    rs = build_rowshuffle_constructed_4l_v3_operator(compute_dtype=torch.float32)
    with torch.no_grad():
        h_rs_tr = rs(_enc(b_tr))
        h_rs_te = rs(_enc(b_te))
    mse_rs = _ridge_mse(h_rs_tr[m_tr].numpy(), h_rs_te[m_te].numpy())
    assert mse_rs > 0.70, f"RowShuffle should collapse to chance, got {mse_rs:.4f}"


def test_exp19b_ks4_all_parts_dry_run_end_to_end(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    cmd = [
        sys.executable,
        "-m", "studies.borrowed_geometry.run_exp19b_aws",
        "--out", str(tmp_path / "ks4_dry"),
        "--parts", "a,b,c,d",
        "--dry",
    ]
    proc = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    for fn in (
        "ks4a_constructed_v3.json",
        "ks4b_progen2_receiver_nulls.json",
        "ks4c_disjoint_init.json",
        "ks4d_shared_encoder_xtask.json",
        "summary.json",
    ):
        assert (tmp_path / "ks4_dry" / fn).exists(), f"Missing {fn}"
