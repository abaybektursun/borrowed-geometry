"""Unit & end-to-end smoke tests for Experiment 12 (Platonic Operators)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch
import torch.nn as nn

from studies.borrowed_geometry.experiments.exp12_platonic_operators import main as exp12_main
from studies.borrowed_geometry.lib.backbones import RoPETransformer, ScalarRMSMatcher
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig, TinyCompilerLM
from studies.borrowed_geometry.lib.exp11_compiler import make_full_compiler_slice
from studies.borrowed_geometry.lib.exp12_platonic_ops import (
    FeynmanPlatonicOperator,
    build_feynman_platonic_operator,
    build_row_shuffle_feynman_operator,
    compute_chen_path_signature,
    compute_head_isotropy_metrics,
    evaluate_beta_sweep,
    evaluate_taylor_replacement,
    stitch_path_signature_to_slice,
)
from studies.borrowed_geometry.lib.tasks import InContextLinearRegressionTask, TaskBatch
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, TrainConfig, train_transfer


# ---------------------------------------------------------------------------
# 1. Chen Path Signature: Exactness & Strict Causality
# ---------------------------------------------------------------------------

def test_chen_path_signature_exact_recurrence_and_causality() -> None:
    torch.manual_seed(0)
    B, T, D = 2, 12, 4
    x = torch.randn(B, T, D, dtype=torch.float32)

    sig, comps = compute_chen_path_signature(x, level=3, include_delay=True, return_components=True)
    assert sig.dtype == torch.float32
    assert sig.shape == (B, T, 3 * D + D + D * D + D * D * D)
    assert torch.isfinite(sig).all()

    # Exact naive reference loop in fp64
    xd = x.double()
    dx = torch.zeros_like(xd)
    dx[:, 1:] = xd[:, 1:] - xd[:, :-1]
    s1_ref = torch.zeros((B, T, D), dtype=torch.float64)
    s2_ref = torch.zeros((B, T, D, D), dtype=torch.float64)
    s3_ref = torch.zeros((B, T, D, D, D), dtype=torch.float64)
    for t in range(T):
        if t == 0:
            continue
        s1_ref[:, t] = s1_ref[:, t - 1] + dx[:, t]
        s2_ref[:, t] = s2_ref[:, t - 1] + torch.einsum("bi,bj->bij", s1_ref[:, t - 1], dx[:, t])
        s3_ref[:, t] = s3_ref[:, t - 1] + torch.einsum("bij,bk->bijk", s2_ref[:, t - 1], dx[:, t])

    t_idx = torch.arange(T, dtype=torch.float64)
    norm_s2 = t_idx.clamp_min(1.0).view(1, T, 1)
    norm_s3 = (t_idx * (t_idx - 1.0) / 2.0).clamp_min(1.0).view(1, T, 1)

    assert torch.allclose(comps["S1"], s1_ref.float(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(comps["S2"], (s2_ref.reshape(B, T, D * D) / norm_s2).float(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(comps["S3"], (s3_ref.reshape(B, T, D * D * D) / norm_s3).float(), atol=1e-4, rtol=1e-4)

    # Strict causality: perturbing x[:, t+1:, :] produces EXACT 0.0 diff at <= t
    for t_cut in (0, 3, 7, T - 2):
        x_pert = x.clone()
        x_pert[:, t_cut + 1 :, :] = x_pert[:, t_cut + 1 :, :] + 10.0 * torch.randn_like(x_pert[:, t_cut + 1 :, :])
        sig_pert = compute_chen_path_signature(x_pert, level=3, include_delay=True)
        diff = (sig[:, : t_cut + 1, :] - sig_pert[:, : t_cut + 1, :]).abs().max().item()
        assert diff == 0.0, f"Causality violation at t_cut={t_cut}: max diff={diff}"


def test_chen_path_signature_high_dim_projection_causal() -> None:
    torch.manual_seed(1)
    B, T, D = 2, 10, 14
    x = torch.randn(B, T, D, dtype=torch.float32)
    sig = compute_chen_path_signature(x, level=3, include_delay=True, max_level3_dim=8)
    # 3*14 (delay) + 14 (L1) + 14^2 (L2) + 8^3 (L3) = 42 + 14 + 196 + 512 = 764 <= 1024
    assert sig.shape == (B, T, 764)
    assert sig.shape[-1] <= 1024

    x_pert = x.clone()
    x_pert[:, 5:, :] += 5.0
    sig_pert = compute_chen_path_signature(x_pert, level=3, include_delay=True, max_level3_dim=8)
    assert (sig[:, :5, :] - sig_pert[:, :5, :]).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 2. Head Isotropy Metrics (Exact Identity vs Random + Fused QKV Support)
# ---------------------------------------------------------------------------

class _FusedQKVBlock(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)


class _DummyFusedModel(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.layers = nn.ModuleList([_FusedQKVBlock(d, n_heads)])


def test_compute_head_isotropy_exact_identity_vs_random() -> None:
    d, n_heads = 32, 4
    head_dim = d // n_heads

    # Exact identity model (separate projections)
    id_model = RoPETransformer(hidden_dim=d, num_layers=1, n_heads=n_heads, intermediate_dim=64, init_seed=0)
    with torch.no_grad():
        blk = id_model.layers[0]
        eye = torch.eye(d)
        blk.q_proj.weight.copy_(eye)
        blk.k_proj.weight.copy_(eye)
        blk.v_proj.weight.copy_(eye)
        blk.o_proj.weight.copy_(eye)

    iso_id = compute_head_isotropy_metrics(id_model)
    for h_rec in iso_id["heads"][0]:
        assert math.isclose(h_rec["qk"]["identity_alignment"], 1.0, abs_tol=1e-12)
        assert math.isclose(h_rec["ov"]["identity_alignment"], 1.0, abs_tol=1e-12)
        assert math.isclose(h_rec["qk"]["sv_cv"], 0.0, abs_tol=1e-12)
        assert math.isclose(h_rec["ov"]["sv_cv"], 0.0, abs_tol=1e-12)
        assert math.isclose(h_rec["qk"]["erank"], float(head_dim), rel_tol=1e-12)
        assert math.isclose(h_rec["ov"]["erank"], float(head_dim), rel_tol=1e-12)

    # Random model should have low identity alignment and nonzero sv_cv
    rand_model = RoPETransformer(hidden_dim=d, num_layers=2, n_heads=n_heads, intermediate_dim=64, init_seed=7)
    iso_rand = compute_head_isotropy_metrics(rand_model)
    assert abs(iso_rand["summary"]["mean_qk_identity_alignment"]) < 0.35
    assert abs(iso_rand["summary"]["mean_ov_identity_alignment"]) < 0.35
    assert iso_rand["summary"]["mean_qk_sv_cv"] > 0.1

    # Fused QKV support (exact identity check)
    fused = _DummyFusedModel(d, n_heads)
    with torch.no_grad():
        eye = torch.eye(d)
        fused.layers[0].qkv.weight.copy_(torch.cat([eye, eye, eye], dim=0))
        fused.layers[0].o_proj.weight.copy_(eye)
    iso_fused = compute_head_isotropy_metrics(fused)
    assert math.isclose(iso_fused["summary"]["mean_qk_identity_alignment"], 1.0, abs_tol=1e-12)
    assert math.isclose(iso_fused["summary"]["mean_ov_identity_alignment"], 1.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 3. Beta Sweep & Taylor Replacement (Clean Restoration & Finite Outputs)
# ---------------------------------------------------------------------------

def _make_tiny_compiler_and_transfer() -> tuple[TinyCompilerLM, LinearTransferModel, InContextLinearRegressionTask]:
    cfg = CompilerConfig(
        n_layers=2, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64, vocab_size=64, max_seq_len=32
    )
    lm = TinyCompilerLM(cfg, init_seed=11)
    sl = make_full_compiler_slice(lm, row_shuffle=False, compute_dtype=torch.float32, causal_override=True)
    task = InContextLinearRegressionTask(d=4, noise_std=0.1)
    tm = LinearTransferModel(
        backbone=sl,
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        stats_matcher=ScalarRMSMatcher(init_rms=1.0),
        init_seed=42,
        loss_kind="mse",
        pre_readout_rmsnorm=True,
    )
    return lm, tm, task


def test_beta_sweep_restores_weights_and_hooks_cleanly() -> None:
    lm, tm, task = _make_tiny_compiler_and_transfer()
    batch = task.sample(batch_size=4, length=8, seed=99)

    tm.eval()
    with torch.no_grad():
        ref_loss, _ = tm(batch)
        ref_out = ref_loss.clone()
    w_before = {k: v.clone() for k, v in tm.state_dict().items()}

    res = evaluate_beta_sweep(
        tm,
        heads=[(0, 1), (1, 2)],
        task=task,
        betas=(0.05, 1.0, 10.0),
        eval_length=8,
        n_eval_batches=2,
        eval_batch_size=4,
        device="cpu",
    )
    assert set(res["by_beta"].keys()) == {"0.05", "1", "10"}
    for entry in res["by_beta"].values():
        assert math.isfinite(entry["error"])

    # Verify zero leftover forward hooks and bit-for-bit identical output & weights
    for layer in tm.backbone.layers:
        assert len(layer.q_proj._forward_hooks) == 0
    for k, v in tm.state_dict().items():
        assert torch.equal(v, w_before[k])
    with torch.no_grad():
        after_loss, _ = tm(batch)
    assert torch.equal(ref_out, after_loss)

    # Also verify discrete 1A beta sweep on TinyCompilerLM
    res_1a = evaluate_beta_sweep(
        lm,
        heads=[(0, 1), (1, 2)],
        task="1a",
        betas=(0.1, 1.0, 10.0),
        eval_length=24,
        n_eval_batches=2,
        eval_batch_size=4,
        device="cpu",
    )
    assert res_1a["task"] == "1a_assoc_recall"
    for layer in lm.layers:
        assert len(layer.q_proj._forward_hooks) == 0
    for entry in res_1a["by_beta"].values():
        assert 0.0 <= entry["assoc_query_acc"] <= 1.0


def test_taylor_replacement_finite_and_non_mutating() -> None:
    _, tm, task = _make_tiny_compiler_and_transfer()
    batch = task.sample(batch_size=4, length=8, seed=101)
    tm.eval()
    with torch.no_grad():
        ref_loss, _ = tm(batch)
        ref_out = ref_loss.clone()

    res = evaluate_taylor_replacement(
        tm,
        heads=[(1, 0), (1, 3)],
        task=task,
        degree=2,
        beta=1.0,
        eval_length=8,
        n_eval_batches=2,
        eval_batch_size=4,
        device="cpu",
    )
    for k in (
        "full_softmax_err",
        "taylor_err",
        "taylor_err_positive",
        "taylor_err_raw",
        "pred_r2_vs_softmax",
        "pred_cosine_vs_softmax",
    ):
        assert math.isfinite(res[k]), f"Non-finite {k}: {res[k]}"

    with torch.no_grad():
        after_loss, _ = tm(batch)
    assert torch.equal(ref_out, after_loss)


# ---------------------------------------------------------------------------
# 4. Path-Signature Stitching (12B)
# ---------------------------------------------------------------------------

def test_stitch_path_signature_to_slice_controls() -> None:
    _, tm, task = _make_tiny_compiler_and_transfer()
    res = stitch_path_signature_to_slice(
        tm,
        task=task,
        split_layer=1,
        cal_length=8,
        test_length=12,
        n_cal=8,
        n_test=8,
        batch_size=4,
        device="cpu",
        level=3,
        include_delay=True,
    )
    for key in (
        "stitched",
        "direct_linear_readout_from_sig",
        "raw_input_to_second_half",
        "episode_shuffled",
    ):
        assert key in res
        assert math.isfinite(res[key]["metric"])
        assert math.isfinite(res[key]["val_hidden_r2"])


# ---------------------------------------------------------------------------
# 5. Feynman Analytical Platonic Operator (12C)
# ---------------------------------------------------------------------------

def test_feynman_operator_size_zero_mlp_subslice_and_beats_row_shuffle() -> None:
    # Full default spec (< 5 MB in fp32, ~2 MB in bf16, 0 MLP params)
    full_op = build_feynman_platonic_operator(
        d_model=256, n_layers=4, n_heads=8, head_dim=32, zero_mlp=True, seed=42
    )
    assert isinstance(full_op, FeynmanPlatonicOperator)
    assert full_op.mlp_param_count() == 0
    assert full_op.state_dict_mb() < 5.0
    assert all(not p.requires_grad for p in full_op.parameters())

    full_op_bf16 = build_feynman_platonic_operator(
        d_model=256, n_layers=4, n_heads=8, head_dim=32, zero_mlp=True, seed=42, compute_dtype=torch.bfloat16
    )
    assert full_op_bf16.state_dict_mb() < 2.1
    assert all(p.dtype == torch.bfloat16 for p in full_op_bf16.parameters())

    # Sub-slice exact parity
    x = torch.randn(2, 10, 256)
    with torch.no_grad():
        y_full = full_op(x)
        first = full_op.sub_slice(0, 1)
        second = full_op.sub_slice(2, 3)
        y_split = second(first(x))
    assert torch.allclose(y_full, y_split, atol=1e-5, rtol=1e-5)

    # Tiny synthetic check: Feynman operator beats RowShuffle null on LinearRegressionTask (C1a)
    op = build_feynman_platonic_operator(
        d_model=64, n_layers=3, n_heads=8, head_dim=8, zero_mlp=True, seed=42
    )
    shuf = build_row_shuffle_feynman_operator(op, seed=43)

    task = InContextLinearRegressionTask(d=4, noise_std=0.1)
    errs: dict[str, float] = {}
    for name, bb in (("feynman", op), ("row_shuffle", shuf)):
        m = LinearTransferModel(
            backbone=bb,
            input_dim=task.input_dim,
            output_dim=task.output_dim,
            stats_matcher=ScalarRMSMatcher(init_rms=1.0),
            init_seed=42,
            loss_kind="mse",
            pre_readout_rmsnorm=True,
        )
        cfg = TrainConfig(
            total_steps=120,
            batch_size=16,
            lr=3e-3,
            warmup_steps=10,
            train_min_len=6,
            train_max_len=10,
            eval_lengths=(12,),
            eval_every=120,
            eval_samples_per_length=64,
            eval_batch_size=16,
            log_every=120,
            loss_kind="mse",
            seed=123,
        )
        out = train_transfer(m, task, cfg, device="cpu", verbose=False)
        errs[name] = float(out["final_eval"]["12"])

    assert math.isfinite(errs["feynman"]) and math.isfinite(errs["row_shuffle"])
    assert errs["feynman"] < errs["row_shuffle"], (
        f"Expected Feynman ({errs['feynman']:.4f}) < RowShuffle ({errs['row_shuffle']:.4f})"
    )


# ---------------------------------------------------------------------------
# 6. End-to-End --dry Smoke Test of exp12_platonic_operators.py
# ---------------------------------------------------------------------------

def test_exp12_runner_dry_end_to_end(tmp_path: Path) -> None:
    rc = exp12_main(
        [
            "--out-dir",
            str(tmp_path),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--phases",
            "12a",
            "12b",
            "12c",
            "--dry",
        ]
    )
    assert rc == 0

    summary_path = tmp_path / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["completed_phases"] == ["12a", "12b", "12c"]

    for rel in (
        "phase12a/isotropy_trajectory.json",
        "phase12a/beta_sweep.json",
        "phase12a/taylor_replacement.json",
        "phase12b/path_sig_stitch_qwen3_30b.json",
        "phase12b/path_sig_stitch_qwen25_7b.json",
        "phase12c/feynman_transfer.json",
        "phase12c/feynman_robotics.json",
        "phase12c/feynman_stitch.json",
    ):
        p = tmp_path / rel
        assert p.is_file(), f"Missing expected artifact: {rel}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
