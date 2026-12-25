"""Unit & end-to-end smoke tests for Experiment 16B (Pythia Scaling Law)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXModel

from studies.borrowed_geometry.experiments.exp16b_pythia_scaling import main as exp16b_main
from studies.borrowed_geometry.lib.backbones import _ZeroMLP
from studies.borrowed_geometry.lib.exp16b_pythia_scaling import (
    PYTHIA_DEFAULT_STEPS,
    PYTHIA_SCALES,
    PYTHIA_SCALE_ORDER,
    PYTHIA_TASKS,
    atomic_write_json,
    fit_chinchilla_power_law,
    fit_pythia_scaling_laws,
    load_pythia_attn_slice,
    make_row_shuffle_slice,
    pythia_step_to_int,
    pythia_step_to_tokens,
)


# ---------------------------------------------------------------------------
# 1. Verified PYTHIA_SCALES Table Spec
# ---------------------------------------------------------------------------

def test_pythia_scales_spec() -> None:
    expected_order = ("70m", "160m", "410m", "1b", "2.8b", "6.9b", "12b")
    assert PYTHIA_SCALE_ORDER == expected_order
    assert set(PYTHIA_SCALES.keys()) == set(expected_order)

    expected = {
        "70m": (70.4e6, 18.9e6, 6, 512, (1, 4), (1, 4), True),
        "160m": (162e6, 85.1e6, 12, 768, (3, 8), (4, 7), True),
        "410m": (405e6, 302e6, 24, 1024, (6, 17), (10, 13), True),
        "1b": (1.01e9, 805e6, 16, 2048, (4, 11), (6, 9), True),
        "2.8b": (2.78e9, 2.52e9, 32, 2560, (8, 23), (14, 17), False),
        "6.9b": (6.86e9, 6.44e9, 32, 4096, (8, 23), (14, 17), False),
        "12b": (11.8e9, 11.3e9, 36, 5120, (9, 26), (16, 19), False),
    }

    for sc, (n_tot, n_ne, L, H, mid50, mid4, use_st) in expected.items():
        spec = PYTHIA_SCALES[sc]
        assert spec["repo_id"] == f"EleutherAI/pythia-{sc}-deduped"
        assert math.isclose(spec["N_total"], n_tot, rel_tol=1e-6)
        assert math.isclose(spec["N_non_emb"], n_ne, rel_tol=1e-6)
        assert spec["L"] == L
        assert spec["H"] == H
        assert tuple(spec["mid50"]) == mid50
        assert tuple(spec["mid4"]) == mid4
        assert spec["use_safetensors"] is use_st
        # mid4 must be an exact 4-layer sub-interval inside mid50
        assert mid50[0] <= mid4[0] <= mid4[1] <= mid50[1]
        assert mid4[1] - mid4[0] + 1 == 4
        # mid50 must have even layer count for clean 50/50 Procrustes split
        assert (mid50[1] - mid50[0] + 1) % 2 == 0

    # Explicitly assert critical safetensors=False guard on 2.8b, 6.9b, 12b
    for sc in ("2.8b", "6.9b", "12b"):
        assert PYTHIA_SCALES[sc]["use_safetensors"] is False
    for sc in ("70m", "160m", "410m", "1b"):
        assert PYTHIA_SCALES[sc]["use_safetensors"] is True


# ---------------------------------------------------------------------------
# 2. Synthetic GPTNeoX zero_mlp=True + mid50/mid4 .sub_slice() Parity
# ---------------------------------------------------------------------------

def test_gptneox_zero_mlp_and_mid50_mid4_sub_slice_parity() -> None:
    torch.manual_seed(1601)
    cfg = GPTNeoXConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=12,  # matches 160m: mid50=(3, 8), mid4=(4, 7)
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        rotary_pct=0.25,
        use_parallel_residual=True,
    )
    tiny_neox = GPTNeoXModel(cfg).eval()

    mid50_slice, mid4_slice = load_pythia_attn_slice(
        "160m",
        "step143000",
        compute_dtype=torch.float32,
        device="cpu",
        hf_model=tiny_neox,
    )

    assert mid50_slice.zero_mlp is True
    assert mid4_slice.zero_mlp is True
    assert mid50_slice.layer_indices == [3, 4, 5, 6, 7, 8]
    assert mid4_slice.layer_indices == [4, 5, 6, 7]

    # Every layer's MLP must be physically replaced by _ZeroMLP with 0 params
    for lyr in mid50_slice.layers:
        assert isinstance(lyr.mlp, _ZeroMLP)
        assert sum(p.numel() for p in lyr.mlp.parameters()) == 0

    # Zero-copy view: mid4_slice shares the exact underlying layer modules & rotary_emb
    for local_i in range(4):
        assert mid4_slice.layers[local_i] is mid50_slice.layers[local_i + 1]
    assert mid4_slice.rotary_emb is mid50_slice.rotary_emb

    # Forward numerical parity: mid4_slice(x) == manual sub_slice(1, 4)(x)
    x = torch.randn(2, 10, 32)
    with torch.no_grad():
        y_mid50 = mid50_slice(x)
        y_mid4 = mid4_slice(x)
        y_sub_manual = mid50_slice.sub_slice(1, 4)(x)
    assert y_mid50.shape == (2, 10, 32)
    assert y_mid4.shape == (2, 10, 32)
    assert torch.allclose(y_mid4, y_sub_manual, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(y_mid50, y_mid4, atol=1e-4)

    # RowShuffle preserves exact Frobenius norms while changing activations
    rs_mid50, rs_mid4 = make_row_shuffle_slice(mid50_slice, shuffle_seed=99, mid4_local_bounds=(1, 4))
    assert rs_mid50.mode == "row_shuffle"
    assert rs_mid4 is not None and rs_mid4.mode == "row_shuffle"
    assert rs_mid4.layers[0] is rs_mid50.layers[1]
    for p_orig, p_rs in zip(mid50_slice.parameters(), rs_mid50.parameters()):
        assert torch.allclose(p_orig.norm(), p_rs.norm(), atol=1e-5, rtol=1e-5)
    with torch.no_grad():
        y_rs = rs_mid50(x)
    assert not torch.allclose(y_mid50, y_rs, atol=1e-3)


# ---------------------------------------------------------------------------
# 3. Fp64 Chinchilla Power-Law Fitter Exact Recovery (alpha=0.35, beta=0.28)
# ---------------------------------------------------------------------------

def test_fit_chinchilla_power_law_exact_recovery(tmp_path: Path) -> None:
    true_A = 0.04
    true_alpha = 0.35
    true_beta = 0.28
    # Choose B and C_tok so both N^(-alpha) and D^(-beta) terms are O(0.1..1.0) across Pythia scales/steps
    n_ref = 302e6
    d_ref = pythia_step_to_tokens("step16000")
    true_B = 0.25 * (n_ref ** true_alpha)
    true_C = 0.30 * (d_ref ** true_beta)

    nonzero_steps = [s for s in PYTHIA_DEFAULT_STEPS if pythia_step_to_int(s) > 0]
    N_vals, D_vals, mse_vals = [], [], []
    ckpts_dir = tmp_path / "ckpts"
    ckpts_dir.mkdir(parents=True, exist_ok=True)

    for sc in PYTHIA_SCALE_ORDER:
        spec = PYTHIA_SCALES[sc]
        N_ne = float(spec["N_non_emb"])
        N_tot = float(spec["N_total"])
        for st in PYTHIA_DEFAULT_STEPS:
            D = pythia_step_to_tokens(st)
            if D > 0:
                mse = true_A + true_B * (N_ne ** (-true_alpha)) + true_C * (D ** (-true_beta))
                N_vals.append(N_ne)
                D_vals.append(D)
                mse_vals.append(mse)
            else:
                mse = 1.25  # step0 untrained baseline (must be excluded from D>0 power-law fit)

            ckpt_payload = {
                "scale": sc,
                "step": st,
                "step_int": pythia_step_to_int(st),
                "tokens_seen": D,
                "N_non_emb": N_ne,
                "N_total": N_tot,
                "variants": {
                    "mid50": {tk: {"mse_ood": mse} for tk in PYTHIA_TASKS},
                    "mid4": {tk: {"mse_ood": mse * 1.05} for tk in PYTHIA_TASKS},
                },
            }
            atomic_write_json(ckpts_dir / f"{sc}_{st}.json", ckpt_payload)

    # Direct low-level fit
    direct = fit_chinchilla_power_law(N_vals, D_vals, mse_vals)
    assert direct["status"] == "ok"
    assert abs(direct["alpha"] - true_alpha) < 1e-3, f"got alpha={direct['alpha']}"
    assert abs(direct["beta"] - true_beta) < 1e-3, f"got beta={direct['beta']}"
    assert abs(direct["A"] - true_A) < 1e-3, f"got A={direct['A']}"
    assert direct["r2_log"] > 0.99999
    assert direct["iso_compute_slope"] > 0.0

    # Directory-level fit_pythia_scaling_laws across checkpoint JSONs
    fit_out_path = tmp_path / "scaling_fits.json"
    summary = fit_pythia_scaling_laws(tmp_path, out_path=fit_out_path)
    assert fit_out_path.is_file()
    assert summary["n_checkpoints_loaded"] == len(PYTHIA_SCALE_ORDER) * len(PYTHIA_DEFAULT_STEPS)

    c1a_ne = summary["fits"]["mid50"]["c1a"]["N_non_emb"]
    c1a_tot = summary["fits"]["mid50"]["c1a"]["N_total"]
    assert c1a_ne["status"] == "ok"
    assert c1a_tot["status"] == "ok"
    assert abs(c1a_ne["alpha"] - true_alpha) < 1e-3
    assert abs(c1a_ne["beta"] - true_beta) < 1e-3
    assert c1a_ne["r2_log"] > 0.99999
    assert c1a_tot["r2_log"] > 0.99
    assert len(summary["fits"]["mid50"]["c1a"]["step0_baselines"]) == len(PYTHIA_SCALE_ORDER)


# ---------------------------------------------------------------------------
# 4. End-to-End CLI --dry + --resume Across All 3 Phases
# ---------------------------------------------------------------------------

def test_exp16b_cli_dry_and_resume_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp16b_dry"
    base_args = [
        "--dry",
        "--scales",
        "70m,410m",
        "--steps",
        "step0,step1000,step143000",
        "--phases",
        "trajectory,procrustes,fit",
        "--procrustes-traj-scales",
        "410m",
        "--procrustes-anchors",
        "feynman_v2,qwen3_30b",
        "--out-dir",
        str(out_dir),
        "--device",
        "cpu",
        "--dtype",
        "float32",
        "--no-evict",
    ]

    # First run: executes all 3 phases from scratch
    rc1 = exp16b_main(base_args)
    assert rc1 == 0

    ckpts_dir = out_dir / "ckpts"
    expected_ckpts = [
        "70m_step0.json",
        "70m_step1000.json",
        "70m_step143000.json",
        "410m_step0.json",
        "410m_step1000.json",
        "410m_step143000.json",
    ]
    mtimes_before: dict[str, float] = {}
    for fname in expected_ckpts:
        p = ckpts_dir / fname
        assert p.is_file(), f"Missing atomic checkpoint JSON {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert "mid50" in data["variants"]
        assert "mid4" in data["variants"]
        for tk in PYTHIA_TASKS:
            assert tk in data["variants"]["mid50"]
            assert tk in data["variants"]["mid4"]
            assert math.isfinite(data["variants"]["mid50"][tk]["mse_ood"])
        if fname.endswith("step143000.json"):
            assert "mid50_row_shuffle" in data["variants"]
        else:
            assert "mid50_row_shuffle" not in data["variants"]
        mtimes_before[fname] = p.stat().st_mtime

    # Procrustes matrix output
    proc_matrix_path = out_dir / "procrustes" / "procrustes_matrix.json"
    assert proc_matrix_path.is_file()
    proc_data = json.loads(proc_matrix_path.read_text(encoding="utf-8"))
    assert "pythia_70m_step143000_vs_feynman_v2" in proc_data["pairs"]
    assert "pythia_70m_step143000_vs_qwen3_30b" in proc_data["pairs"]
    assert "pythia_410m_step1000_vs_feynman_v2" in proc_data["pairs"]
    assert "pythia_410m_step143000_vs_qwen3_30b" in proc_data["pairs"]

    pair_mtimes_before = {
        p.name: p.stat().st_mtime
        for p in (out_dir / "procrustes").glob("pythia_*.json")
    }
    assert len(pair_mtimes_before) > 0

    # Fit output
    fit_path = out_dir / "scaling_fits.json"
    assert fit_path.is_file()
    fit_data = json.loads(fit_path.read_text(encoding="utf-8"))
    assert fit_data["n_checkpoints_loaded"] == 6

    # Second run with --resume: skips all checkpoints & procrustes pairs cleanly
    rc2 = exp16b_main([*base_args, "--resume"])
    assert rc2 == 0
    for fname, mt in mtimes_before.items():
        assert (ckpts_dir / fname).stat().st_mtime == mt
    for pname, mt in pair_mtimes_before.items():
        assert ((out_dir / "procrustes") / pname).stat().st_mtime == mt
