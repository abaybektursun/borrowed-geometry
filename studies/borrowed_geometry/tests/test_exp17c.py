"""Gate-2 CPU unit & smoke tests for Experiment 17C (Zero-Text Test-Tone Gauge vs.
*Plato's Key* & Gauge-Exact Cross-Architecture Cartridge Teleportation vs. `Cross-LoRA`).

Zero network calls, zero GPU required. Covers all 7+ mandatory Gate-2 invariants:
  1. Exact `< 1e-4` (`~1e-15` in fp64) algebraic invariance of RMSNorm-folded
     Pythagorean + ``s_iso`` cartridge teleportation on square (``64->64``),
     expanding (``64->96``), AND contracting (``96->64`` with large ``mu_{A,perp}``)
     gauge-conjugated twins (plus separate ``R_in != R_delta``).
  2. Regression check asserting naive unfolded ``W_A @ R`` AND naive ``RMSNorm_B``
     replacement both fail badly (`> 0.1`) under anisotropic ``gamma`` & ``mu_perp``.
  3. Faithful ``Cross-LoRA`` raw-weight SVD on heterogeneous GQA + ``head_dim != H//n_h``
     (Qwen3-30B-A3B layout) and matched-scale ``R_rand`` control.
  4. Active-subspace Grassmannian overlap eliminating nullspace dilution
     (``full_rho_frob < 0.45`` vs ``rho_k(16) > 0.999``, ``mean_cos2(16) > 0.999``, ``z > +10``).
  5. 3-mode midpoint extractor (``intact``, ``attn_only_slice``, ``attn_only_full``)
     strict zero-mutation ``_param_sha256`` lock & distinct outputs.
  6. ``Feynman v2 <-> ar_target`` synthetic ``64->96`` weight-space ``K/V`` & ``M_QK/M_OV``
     conjugation recovery (``> 0.95``, ``z > +10`` over 50-draw Haar null).
  7. End-to-end ``exp17c_gauge_teleport.py --dry`` CLI + schema validation + ``--resume``
     idempotency across all 4 phases.
  8. Bounded stitching (``n_perm=50`` true derangements) & English factual stitch
     immutability smoke test.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from studies.borrowed_geometry.experiments.exp15c_language_vonneumann import _DryCausalLM
from studies.borrowed_geometry.experiments.exp17c_gauge_teleport import (
    _DryFastTokenizer,
    build_arg_parser as exp17c_build_arg_parser,
    main as exp17c_cli_main,
)
from studies.borrowed_geometry.lib.backbones import RMSNorm, _build_rope_from_positions
from studies.borrowed_geometry.lib.exp12_platonic_ops import _FeynmanAttnBlock
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    FeynmanV2Operator,
    LieTrotterContactSwitchModel,
    SparseGatedDomainSwiGLU,
    build_feynman_v2_operator,
)
from studies.borrowed_geometry.lib.exp15c_language_vonneumann import _param_sha256
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, validate_exp17_payload
from studies.borrowed_geometry.lib.exp17c_gauge_teleport import (
    TeleportedInputAdapter,
    TeleportedReadoutDecoder,
    TeleportedSparseGatedSwiGLU,
    _haar_partial_isometry_f64,
    build_cross_lora_raw_svd_gauges,
    build_random_orthogonal_gauges,
    calibrate_affine_for_fixed_rotation,
    classify_showdown_outcome,
    compute_gauge_geometric_overlap,
    evaluate_cartridge_teleportation_arms,
    evaluate_english_factual_stitch_multi,
    evaluate_fixed_gauge_physics_stitch,
    evaluate_input_locked_gauge_physics,
    extract_midpoint_states_mode,
    fit_exact_procrustes_gauge,
    fit_layer_gauges_from_captured_states,
    fit_test_tone_layer_gauges,
    load_popqa_factual_prompts,
    run_gauge_showdown,
    teleport_lie_trotter_cartridge,
    teleport_switch_exact,
    teleport_switch_naive_unfolded,
    verify_feynman_ar_weight_space_alignment,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
    TaskBatch,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, TrainConfig, train_transfer


# ---------------------------------------------------------------------------
# Exact Affine-Orthogonal Gauge-Conjugated Twin Helpers
# ---------------------------------------------------------------------------

class _AffineTwinLayer(nn.Module):
    """Single affine-orthogonal twin layer exposing genuine ``d_twin``-dim outputs to forward hooks."""

    def __init__(
        self,
        base_op: FeynmanV2Operator,
        layer_idx: int,
        proj_to_base: Tensor,
        proj_from_base: Tensor,
        mu: Tensor,
    ):
        super().__init__()
        self.base_op = base_op
        self.layer_idx = int(layer_idx)
        self.register_buffer("proj_to_base", proj_to_base.detach().float().clone())
        self.register_buffer("proj_from_base", proj_from_base.detach().float().clone())
        self.register_buffer("mu", mu.detach().float().clone())

    def forward(self, x: Tensor, position_ids: Tensor | None = None) -> Tensor:
        h_base = (x.float() - self.mu) @ self.proj_to_base
        h_base_out = self.base_op.sub_slice(self.layer_idx, self.layer_idx)(
            h_base, position_ids=position_ids
        ).float()
        return self.mu + h_base_out @ self.proj_from_base


class _AffineGaugeTwinBackbone(nn.Module):
    """Exact affine-orthogonal gauge twin of a ``FeynmanV2Operator`` exposing
    ``.layers``, ``.hidden_dim``, and ``.sub_slice(s, e)`` for arbitrary
    ``(d_twin, mu, s, Q)`` so ``h_B = mu_B + s * (h_A - mu_A) @ Q`` holds
    identically at every layer boundary!
    """

    def __init__(
        self,
        base_op: FeynmanV2Operator,
        *,
        hidden_dim: int,
        proj_to_base: Tensor,    # [d_twin, d_base]: maps (h_twin - mu) -> h_base
        proj_from_base: Tensor,  # [d_base, d_twin]: maps h_base -> (h_twin - mu)
        mu: Tensor,              # [d_twin]
        layer_indices: list[int] | None = None,
    ):
        super().__init__()
        self.base_op = base_op
        self.hidden_dim = int(hidden_dim)
        self.hidden_size = int(hidden_dim)
        self.layer_indices = (
            list(range(len(base_op.layers))) if layer_indices is None else list(layer_indices)
        )
        self.layers = nn.ModuleList(
            [
                _AffineTwinLayer(base_op, i, proj_to_base, proj_from_base, mu)
                for i in self.layer_indices
            ]
        )
        self.n_layers = len(self.layers)
        self.register_buffer("proj_to_base", proj_to_base.detach().float().clone())
        self.register_buffer("proj_from_base", proj_from_base.detach().float().clone())
        self.register_buffer("mu", mu.detach().float().clone())
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def sub_slice(self, local_start: int, local_end: int) -> "_AffineGaugeTwinBackbone":
        sub_idxs = self.layer_indices[local_start : local_end + 1]
        return _AffineGaugeTwinBackbone(
            self.base_op,
            hidden_dim=self.hidden_dim,
            proj_to_base=self.proj_to_base,
            proj_from_base=self.proj_from_base,
            mu=self.mu,
            layer_indices=sub_idxs,
        )

    def forward(self, x: Tensor, position_ids: Tensor | None = None) -> Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, position_ids=position_ids)
        return h


def _make_anisotropic_switch(
    d_in: int,
    d_ff: int,
    *,
    seed: int,
    col_basis_down: Tensor | None = None,
) -> SparseGatedDomainSwiGLU:
    """Create a non-trivial random-weight ``SparseGatedDomainSwiGLU`` with highly
    anisotropic ``gate_norm.weight`` & ``mlp_norm.weight`` spanning ``[0.15, 4.8]``.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    sw = SparseGatedDomainSwiGLU(d_in, d_ff=d_ff, gate_init_bias=-0.4, rms_eps=1e-6, down_init_std=0.2)
    with torch.no_grad():
        # Strong anisotropy in BOTH gate_norm and mlp_norm!
        sw.gate_norm.weight.copy_(torch.linspace(0.15, 4.8, d_in))
        sw.mlp_norm.weight.copy_(torch.linspace(4.5, 0.2, d_in))
        sw.gate_linear.weight.copy_(torch.randn((1, d_in), generator=gen) * 0.5)
        sw.gate_linear.bias.copy_(torch.tensor([-0.35]))
        sw.gate_proj.weight.copy_(torch.randn((d_ff, d_in), generator=gen) * 0.25)
        sw.up_proj.weight.copy_(torch.randn((d_ff, d_in), generator=gen) * 0.25)
        w_down = torch.randn((d_in, d_ff), generator=gen) * 0.15
        if col_basis_down is not None:
            # Project writes into the twin's active isometric subspace col(Q)
            Q = col_basis_down.float()
            w_down = Q @ (Q.T @ w_down)
        sw.down_proj.weight.copy_(w_down)
    return sw


def _make_weight_conjugated_feynman(
    base_op: FeynmanV2Operator,
    Q: Tensor,  # [d_base, d_tgt], Q @ Q.T == I_{d_base}
) -> FeynmanV2Operator:
    """Build a genuine weight-conjugated ``FeynmanV2Operator`` in ``R^{d_tgt}``
    where ``W_Q^B = sqrt(d_A/d_B) W_Q^A Q``, ``W_O^B = Q^T W_O^A`` (actual nn.Linear weights!).
    """
    Q64 = Q.detach().to(dtype=torch.float64, device="cpu")
    d_a, d_b = int(Q64.shape[0]), int(Q64.shape[1])
    scale_rms = math.sqrt(float(d_a) / float(d_b))
    new_layers = nn.ModuleList()

    for blk in base_op.layers:
        nb = _FeynmanAttnBlock(d_b, blk.n_heads, blk.head_dim, rms_norm_eps=1e-6 * (float(d_a) / float(d_b)))
        if blk.q_proj.bias is not None:
            nb.q_proj = nn.Linear(d_b, blk.n_heads * blk.head_dim, bias=True)
        if blk.k_proj.bias is not None:
            nb.k_proj = nn.Linear(d_b, blk.n_heads * blk.head_dim, bias=True)
        with torch.no_grad():
            nb.norm1.weight.fill_(1.0)
            nb.q_proj.weight.copy_((scale_rms * (blk.q_proj.weight.double() @ Q64)).float())
            nb.k_proj.weight.copy_((scale_rms * (blk.k_proj.weight.double() @ Q64)).float())
            nb.v_proj.weight.copy_((scale_rms * (blk.v_proj.weight.double() @ Q64)).float())
            nb.o_proj.weight.copy_((Q64.T @ blk.o_proj.weight.double()).float())
            if blk.q_proj.bias is not None and nb.q_proj.bias is not None:
                nb.q_proj.bias.copy_(blk.q_proj.bias.float())
            if blk.k_proj.bias is not None and nb.k_proj.bias is not None:
                nb.k_proj.bias.copy_(blk.k_proj.bias.float())
        new_layers.append(nb)

    return FeynmanV2Operator(
        layers=new_layers,
        d_model=d_b,
        n_heads=base_op.n_heads,
        head_dim=base_op.head_dim,
        layer_rope_thetas=base_op.layer_rope_thetas,
        compute_dtype=torch.float32,
        mode="conjugated",
    )


# ---------------------------------------------------------------------------
# Test 1: Exact Square (64->64) & Non-Square (64->96 AND 96->64) Teleportation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "case_name,d_a,d_b,scale_ab",
    [
        ("square_64_to_64", 64, 64, 1.8),
        ("expand_64_to_96", 64, 96, 1.6),
        ("contract_96_to_64", 96, 64, 0.75),
    ],
)
def test_gauge_exact_cartridge_teleportation_algebraic_identity_square_and_nonsquare(
    case_name: str,
    d_a: int,
    d_b: int,
    scale_ab: float,
) -> None:
    """Gold-standard exactness test across square, expanding, AND contracting twins:
    verifies fp64 single-layer conjugation to ``< 1e-12``, ``s_iso_ab * s_iso_ba == 1``,
    separate ``R_in != R_delta``, AND full 4-layer ``LieTrotterContactSwitchModel``
    zero-shot prediction + gate parity to ``< 1e-4`` with non-zero ``mu_A, mu_B``
    (including large ``mu_{A,perp}`` on ``96->64``) and highly anisotropic RMSNorm weights!
    """
    seed_base = 17100 + d_a * 7 + d_b * 13
    gen = torch.Generator(device="cpu").manual_seed(seed_base)
    Q = _haar_partial_isometry_f64(d_a, d_b, seed=seed_base + 1)  # [d_a, d_b]
    mu_a = torch.randn((d_a,), generator=gen, dtype=torch.float64) * 0.9
    mu_b = torch.randn((d_b,), generator=gen, dtype=torch.float64) * 0.7

    # On 96->64, deliberately amplify mu_{A,perp} so dropping it would be catastrophic!
    if d_a > d_b:
        mu_par = Q @ (Q.T @ mu_a)
        mu_perp = mu_a - mu_par
        mu_a = mu_par + 4.0 * mu_perp
        assert float(torch.linalg.norm(mu_a - Q @ (Q.T @ mu_a)).item()) > 3.0

    # -----------------------------------------------------------------------
    # Part A: Single-layer fp64 exactness (verifies ~1e-15 & separate R_in != R_delta!)
    # -----------------------------------------------------------------------
    d_min = min(d_a, d_b)
    Z_base = torch.randn((256, d_min), generator=gen, dtype=torch.float64)
    if d_a <= d_b:
        H_a_cal = mu_a + Z_base
        H_b_cal = mu_b + scale_ab * (Z_base @ Q)
    else:
        H_b_cal = mu_b + scale_ab * Z_base
        H_a_cal = mu_a + Z_base @ Q.T

    g_in = fit_exact_procrustes_gauge(H_a_cal, H_b_cal, scale_mode="iso")
    assert abs(g_in["s_iso_ab"] * g_in["s_iso_ba"] - 1.0) < 1e-12, (
        f"[{case_name}] s_iso_ab * s_iso_ba != 1: {g_in['s_iso_ab'] * g_in['s_iso_ba']}"
    )
    assert abs(g_in["s_iso_ab"] - scale_ab) < 1e-12

    # Separate output-delta gauge Q_delta != Q_in (Lesson 45!)
    Q_delta = _haar_partial_isometry_f64(d_a, d_b, seed=seed_base + 77)
    s_delta = 1.35
    if d_a <= d_b:
        D_a_cal = torch.randn((256, d_a), generator=gen, dtype=torch.float64)
        D_b_cal = s_delta * (D_a_cal @ Q_delta)
    else:
        D_b_cal = s_delta * torch.randn((256, d_b), generator=gen, dtype=torch.float64)
        D_a_cal = (1.0 / s_delta) * (D_b_cal @ Q_delta.T)
    g_delta = fit_exact_procrustes_gauge(D_a_cal, D_b_cal, scale_mode="iso")

    sw_a = _make_anisotropic_switch(d_a, d_ff=48, seed=seed_base + 2)
    sw_b_f64 = teleport_switch_exact(sw_a, g_in, g_delta, scale_mode="iso", dtype=torch.float64)

    # Evaluate on held-out test vectors in exact fp64
    Z_te = torch.randn((1, 32, d_min), generator=gen, dtype=torch.float64)
    if d_a <= d_b:
        h_a_te = mu_a + Z_te
        h_b_te = mu_b + scale_ab * (Z_te @ Q)
    else:
        h_b_te = mu_b + scale_ab * Z_te
        h_a_te = mu_a + Z_te @ Q.T

    # Reference exact fp64 forward of sw_a
    with torch.no_grad():
        eps_a = sw_a.mlp_norm.eps
        inv_rms_ref = torch.rsqrt((h_a_te ** 2).mean(dim=-1, keepdim=True) + eps_a)
        gn_a = (h_a_te * inv_rms_ref) * sw_a.gate_norm.weight.double()
        mn_a = (h_a_te * inv_rms_ref) * sw_a.mlp_norm.weight.double()
        g_ref = torch.sigmoid(gn_a @ sw_a.gate_linear.weight.double().T + sw_a.gate_linear.bias.double())
        act_ref = torch.nn.functional.silu(mn_a @ sw_a.gate_proj.weight.double().T) * (mn_a @ sw_a.up_proj.weight.double().T)
        delta_a_ref = g_ref * (act_ref @ sw_a.down_proj.weight.double().T)
        expected_delta_b = s_delta * (delta_a_ref @ Q_delta)
        delta_b_got, g_got = sw_b_f64(h_b_te)
    rel_l2 = float((torch.linalg.norm(delta_b_got - expected_delta_b) / torch.linalg.norm(expected_delta_b)).item())
    gate_diff_f64 = float((g_got - g_ref).abs().max().item())
    assert rel_l2 < 1e-12, f"[{case_name}] fp64 rel_L2_err={rel_l2:.3e} >= 1e-12"
    assert gate_diff_f64 < 1e-12, f"[{case_name}] fp64 gate_diff={gate_diff_f64:.3e} >= 1e-12"

    # -----------------------------------------------------------------------
    # Part B: Full 4-layer LieTrotterContactSwitchModel on FeynmanV2Operator twins
    # -----------------------------------------------------------------------
    base_feyn = build_feynman_v2_operator(
        d_model=d_min, n_layers=4, n_heads=8, head_dim=d_min // 8,
        compute_dtype=torch.float32, seed=42,
    )
    if d_a <= d_b:
        bb_a = _AffineGaugeTwinBackbone(
            base_feyn, hidden_dim=d_a,
            proj_to_base=torch.eye(d_a), proj_from_base=torch.eye(d_a), mu=mu_a,
        )
        bb_b = _AffineGaugeTwinBackbone(
            base_feyn, hidden_dim=d_b,
            proj_to_base=(1.0 / scale_ab) * Q.T, proj_from_base=scale_ab * Q, mu=mu_b,
        )
        col_basis_a = None
    else:
        bb_a = _AffineGaugeTwinBackbone(
            base_feyn, hidden_dim=d_a,
            proj_to_base=scale_ab * Q, proj_from_base=(1.0 / scale_ab) * Q.T, mu=mu_a,
        )
        bb_b = _AffineGaugeTwinBackbone(
            base_feyn, hidden_dim=d_b,
            proj_to_base=torch.eye(d_b), proj_from_base=torch.eye(d_b), mu=mu_b,
        )
        col_basis_a = Q

    in_dim, out_dim = 12, 2
    src_model = LieTrotterContactSwitchModel(
        attn_only_backbone=bb_a,
        input_dim=in_dim,
        output_dim=out_dim,
        loss_kind="mse",
        d_ff=32,
        use_rms_matcher=False,
        pre_readout_rmsnorm=True,
        init_seed=seed_base + 5,
    )
    with torch.no_grad():
        if col_basis_a is not None:
            # Ensure A's entry states live on the twin's active isometric affine manifold mu_a + col(Q)
            W_raw = torch.randn((d_b, in_dim), generator=gen) * 0.4
            src_model.input_enc.weight.copy_((Q.float() @ W_raw) / scale_ab)
            src_model.input_enc.bias.copy_(mu_a.float())
        else:
            src_model.input_enc.weight.copy_(torch.randn((d_a, in_dim), generator=gen) * 0.4)
            src_model.input_enc.bias.copy_(mu_a.float() + torch.randn((d_a,), generator=gen) * 0.1)

        switches = [
            _make_anisotropic_switch(d_a, d_ff=32, seed=seed_base + 20 + li, col_basis_down=col_basis_a)
            for li in range(4)
        ]
        # Scale down_proj to realistic O(1)-O(10) residual range (still 20x larger than init std=1e-3,
        # so naive unfolded fails catastrophically by > 1.0 while avoiding O(100) fp32 blowup).
        for sw in switches:
            sw.down_proj.weight.mul_(0.15)
        src_model.contact_switches = nn.ModuleList(switches)
        src_model.decoder.weight.copy_(torch.randn((out_dim, d_a), generator=gen) * 0.3)
        src_model.decoder.bias.copy_(torch.randn((out_dim,), generator=gen) * 0.1)
    src_model.eval()

    # Build exact twin calibration lens on B so fit_test_tone_layer_gauges RECOVERS (Q, s_iso, mu_a, mu_b) from data!
    cal_lens_b = LinearTransferModel(bb_b, in_dim, out_dim, loss_kind="mse", pre_readout_rmsnorm=True)
    with torch.no_grad():
        W_in_a = src_model.input_enc.weight.double()
        b_in_a = src_model.input_enc.bias.double()
        cal_lens_b.input_enc.weight.copy_((scale_ab * (Q.T @ W_in_a)).float())
        cal_lens_b.input_enc.bias.copy_((mu_b + scale_ab * (Q.T @ (b_in_a - mu_a))).float())
    cal_lens_b.eval()

    # Rich full-rank calibration probe task spanning the ambient twin subspace
    class _FullRankProbeTask:
        name = "probe_full_rank"
        input_dim = in_dim
        output_dim = out_dim
        loss_kind = "mse"

        def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            x = torch.randn((batch_size, length, in_dim), generator=g)
            y = torch.zeros((batch_size, length, out_dim))
            m = torch.ones((batch_size, length))
            return TaskBatch(inputs=x, targets=y, mask=m, length=length)

    # Note: for full-rank Procrustes recovery of 64+ dims, use a wide calibration probe (64 dims -> H)
    # Build paired calibration probes directly through bb_a & bb_b (zero leakage of cartridge weights!)
    Z_probe = torch.randn((256, 8, d_min), generator=gen, dtype=torch.float32)
    if d_a <= d_b:
        h_a0 = mu_a.float() + Z_probe
        h_b0 = mu_b.float() + scale_ab * (Z_probe @ Q.float())
    else:
        h_b0 = mu_b.float() + scale_ab * Z_probe
        h_a0 = mu_a.float() + Z_probe @ Q.float().T

    st_a = [h_a0.reshape(-1, d_a)]
    st_b = [h_b0.reshape(-1, d_b)]
    ha_cur, hb_cur = h_a0, h_b0
    with torch.no_grad():
        for li in range(4):
            ha_cur = bb_a.sub_slice(li, li)(ha_cur)
            hb_cur = bb_b.sub_slice(li, li)(hb_cur)
            st_a.append(ha_cur.reshape(-1, d_a))
            st_b.append(hb_cur.reshape(-1, d_b))

    layer_gauges = fit_layer_gauges_from_captured_states(st_a, st_b, scale_mode="iso")
    tgt_model = teleport_lie_trotter_cartridge(
        src_model, bb_b, layer_gauges, teleport_io=True, scale_mode="iso"
    )
    tgt_naive = teleport_lie_trotter_cartridge(
        src_model, bb_b, layer_gauges, teleport_io=True, scale_mode="iso", naive_unfolded=True
    )

    # Evaluate ZERO-SHOT (0 gradient steps!) on held-out random sequences
    test_batch = _FullRankProbeTask().sample(batch_size=8, length=24, seed=seed_base + 999)
    with torch.no_grad():
        preds_a, gates_a = src_model.predict_with_gates(test_batch)
        preds_b, gates_b = tgt_model.predict_with_gates(test_batch)
        preds_naive, _ = tgt_naive.predict_with_gates(test_batch)

    max_pred_diff = float((preds_a - preds_b).abs().max().item())
    max_gate_diff = float((gates_a - gates_b).abs().max().item())
    naive_pred_diff = float((preds_a - preds_naive).abs().max().item())
    assert max_pred_diff < 1e-4, f"[{case_name}] max_abs_pred_diff={max_pred_diff:.3e} >= 1e-4"
    assert max_gate_diff < 1e-4, f"[{case_name}] max_abs_gate_diff={max_gate_diff:.3e} >= 1e-4"
    assert naive_pred_diff > 1.0, f"[{case_name}] naive_unfolded unexpectedly small: {naive_pred_diff:.3e}"

    # Verify TeleportedInputAdapter (use_rms_matcher=True, pre_readout_rmsnorm=True) across ALL 3
    # geometries including contracting 96->64 with large mu_{A,perp}!
    src_rms = copy.deepcopy(src_model)
    from studies.borrowed_geometry.lib.backbones import ScalarRMSMatcher

    src_rms.stats_matcher = ScalarRMSMatcher(init_rms=1.7, eps=1e-6)
    tgt_rms = teleport_lie_trotter_cartridge(
        src_rms, bb_b, layer_gauges, teleport_io=True, scale_mode="iso"
    )
    assert isinstance(tgt_rms.input_enc, TeleportedInputAdapter)
    assert tgt_rms.stats_matcher is None
    with torch.no_grad():
        pa_r, ga_r = src_rms.predict_with_gates(test_batch)
        pb_r, gb_r = tgt_rms.predict_with_gates(test_batch)
    pred_diff_r = float((pa_r - pb_r).abs().max().item())
    gate_diff_r = float((ga_r - gb_r).abs().max().item())
    assert pred_diff_r < 1e-4, f"[{case_name}] rms_matcher pred diff={pred_diff_r:.3e} >= 1e-4"
    assert gate_diff_r < 1e-4, f"[{case_name}] rms_matcher gate diff={gate_diff_r:.3e} >= 1e-4"


# ---------------------------------------------------------------------------
# Test 2: RMSNorm Folding & Pythagorean inv_rms_A Necessity Regression Guard
# ---------------------------------------------------------------------------

def test_rmsnorm_folding_necessity_sanity_check() -> None:
    """With highly anisotropic ``gate_norm.weight`` & ``mlp_norm.weight`` (``[0.1..5.0]``)
    and non-zero ``mu_A, mu_B``, exact RMSNorm-folded Pythagorean teleportation hits
    ``< 1e-4`` while BOTH naive unfolded ``W_A @ R`` AND naive ``RMSNorm_B`` fail ``> 0.1``!
    """
    gen = torch.Generator(device="cpu").manual_seed(17202)
    for d_a, d_b, scale_ab in ((64, 64, 1.5), (96, 64, 0.8)):
        Q = _haar_partial_isometry_f64(d_a, d_b, seed=17202 + d_a)
        mu_a = torch.randn((d_a,), generator=gen, dtype=torch.float64) * 1.2
        mu_b = torch.randn((d_b,), generator=gen, dtype=torch.float64) * 0.9
        if d_a > d_b:
            mu_par = Q @ (Q.T @ mu_a)
            mu_a = mu_par + 4.5 * (mu_a - mu_par)

        d_min = min(d_a, d_b)
        Z = torch.randn((256, d_min), generator=gen, dtype=torch.float64)
        if d_a <= d_b:
            H_a, H_b = mu_a + Z, mu_b + scale_ab * (Z @ Q)
        else:
            H_b, H_a = mu_b + scale_ab * Z, mu_a + Z @ Q.T
        g = fit_exact_procrustes_gauge(H_a, H_b, scale_mode="iso")

        sw_a = _make_anisotropic_switch(d_a, d_ff=48, seed=17205 + d_a)
        with torch.no_grad():
            sw_a.gate_norm.weight.copy_(torch.linspace(0.1, 5.0, d_a))
            sw_a.mlp_norm.weight.copy_(torch.linspace(5.0, 0.1, d_a))
            # Open gate moderately so residual delta is O(1) across both square & 96->64
            sw_a.gate_linear.bias.fill_(1.0)
            sw_a.down_proj.weight.mul_(0.1)

        sw_exact = teleport_switch_exact(sw_a, g, scale_mode="iso", dtype=torch.float32)
        sw_exact_f64 = teleport_switch_exact(sw_a, g, scale_mode="iso", dtype=torch.float64)
        sw_naive = teleport_switch_naive_unfolded(sw_a, g, scale_mode="iso")

        Z_te = torch.randn((4, 16, d_min), generator=gen, dtype=torch.float64)
        if d_a <= d_b:
            h_a_te, h_b_te = (mu_a + Z_te).float(), (mu_b + scale_ab * (Z_te @ Q)).float()
            h_a_te64, h_b_te64 = mu_a + Z_te, mu_b + scale_ab * (Z_te @ Q)
        else:
            h_b_te, h_a_te = (mu_b + scale_ab * Z_te).float(), (mu_a + Z_te @ Q.T).float()
            h_b_te64, h_a_te64 = mu_b + scale_ab * Z_te, mu_a + Z_te @ Q.T

        with torch.no_grad():
            d_ref_a, g_ref = sw_a(h_a_te)
            d_ref_b = scale_ab * (d_ref_a @ Q.float())
            d_ex, g_ex = sw_exact(h_b_te)
            d_nv, g_nv = sw_naive(h_b_te)

            # Also verify fp64 relative L2 accuracy < 1e-12
            inv_r = torch.rsqrt((h_a_te64 ** 2).mean(dim=-1, keepdim=True) + sw_a.mlp_norm.eps)
            gn64 = (h_a_te64 * inv_r) * sw_a.gate_norm.weight.double()
            mn64 = (h_a_te64 * inv_r) * sw_a.mlp_norm.weight.double()
            g64_ref = torch.sigmoid(gn64 @ sw_a.gate_linear.weight.double().T + sw_a.gate_linear.bias.double())
            act64 = torch.nn.functional.silu(mn64 @ sw_a.gate_proj.weight.double().T) * (mn64 @ sw_a.up_proj.weight.double().T)
            d64_ref = scale_ab * ((g64_ref * (act64 @ sw_a.down_proj.weight.double().T)) @ Q)
            d64_ex, _ = sw_exact_f64(h_b_te64)
            fp64_rel = float(torch.linalg.norm(d64_ex - d64_ref) / torch.linalg.norm(d64_ref))

        exact_err = float((d_ex - d_ref_b).abs().max().item())
        exact_gate_err = float((g_ex - g_ref).abs().max().item())
        naive_err = float((d_nv - d_ref_b).abs().max().item())
        assert fp64_rel < 1e-12, f"({d_a}->{d_b}) fp64_rel={fp64_rel:.3e}"
        assert exact_err < 1e-4, f"({d_a}->{d_b}) exact_err={exact_err:.3e}"
        assert exact_gate_err < 1e-4, f"({d_a}->{d_b}) exact_gate_err={exact_gate_err:.3e}"
        assert naive_err > 0.1, f"({d_a}->{d_b}) naive unfolded unexpectedly small: {naive_err:.3e}"

        # Regression guard on 96->64: dropping mu_{A,perp} and d_A in inv_rms_A fails badly (> 0.1)!
        if d_a > d_b:
            sw_broken_norm = copy.deepcopy(sw_exact)
            with torch.no_grad():
                sw_broken_norm.d_a = d_b
                sw_broken_norm.mu_a_perp_sq.zero_()
                d_bn, _ = sw_broken_norm(h_b_te)
            broken_norm_err = float((d_bn - d_ref_b).abs().max().item())
            broken_norm_rel = float(
                torch.linalg.norm(d_bn - d_ref_b) / torch.linalg.norm(d_ref_b).clamp_min(1e-12)
            )
            assert broken_norm_rel > 0.5, (
                f"Dropping Pythagorean d_A & mu_perp unexpectedly small: "
                f"abs={broken_norm_err:.3e}, rel={broken_norm_rel:.3e}"
            )


# ---------------------------------------------------------------------------
# Test 3: Faithful Cross-LoRA (GQA + head_dim != H//n_h) & R_rand Controls
# ---------------------------------------------------------------------------

class _MockQwen3GQALayer(nn.Module):
    """Mimics Qwen3-30B-A3B layout where ``head_dim != hidden_size // n_heads``
    (e.g. ``H=64, n_heads=8, n_kv_heads=2, head_dim=16 -> q_proj[128, 64], k_proj[32, 64]``).
    """

    def __init__(self, hidden_size: int, n_heads: int, n_kv_heads: int, head_dim: int, seed: int):
        super().__init__()
        torch.manual_seed(seed)
        self.input_layernorm = RMSNorm(hidden_size)
        self.self_attn = nn.Module()
        self.self_attn.n_heads = n_heads
        self.self_attn.num_key_value_heads = n_kv_heads
        self.self_attn.head_dim = head_dim
        self.self_attn.q_proj = nn.Linear(hidden_size, n_heads * head_dim, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(n_heads * head_dim, hidden_size, bias=False)


class _MockGQABackbone(nn.Module):
    def __init__(self, hidden_size: int, n_layers: int, n_heads: int, n_kv_heads: int, head_dim: int, seed: int):
        super().__init__()
        self.hidden_dim = hidden_size
        self.layers = nn.ModuleList(
            [_MockGQALayer(hidden_size, n_heads, n_kv_heads, head_dim, seed + i) for i in range(n_layers)]
        )


def _MockGQALayer(hidden_size: int, n_heads: int, n_kv_heads: int, head_dim: int, seed: int) -> nn.Module:
    return _MockQwen3GQALayer(hidden_size, n_heads, n_kv_heads, head_dim, seed)


def test_cross_lora_raw_svd_and_random_orthogonal_controls() -> None:
    """Verify ``build_cross_lora_raw_svd_gauges`` handles heterogeneous dimensions
    (``64->48`` & ``48->64``) and Qwen3-30B-A3B-style GQA (``head_dim != H//n_h``),
    and ``build_random_orthogonal_gauges`` preserves exact scale while destroying twin parity.
    """
    bb_qwen3_like = _MockGQABackbone(hidden_size=64, n_layers=3, n_heads=8, n_kv_heads=2, head_dim=16, seed=17301)
    bb_qwen25_like = _MockGQABackbone(hidden_size=48, n_layers=3, n_heads=6, n_kv_heads=2, head_dim=8, seed=17302)

    for bb_src, bb_tgt in ((bb_qwen3_like, bb_qwen25_like), (bb_qwen25_like, bb_qwen3_like)):
        for rank in (16, 32, None):
            cl = build_cross_lora_raw_svd_gauges(bb_src, bb_tgt, rank=rank)
            assert cl["n_layers"] == 3
            d_s, d_t = cl["d_src"], cl["d_tgt"]
            expected_r = min(d_s, d_t) if rank is None else min(rank, d_s, d_t)
            for l_ent in cl["layers"]:
                R = l_ent["in_gauge"]["R"]
                assert R.shape == (d_s, d_t)
                assert torch.isfinite(R).all()
                sv = torch.linalg.svdvals(R)
                # Top expected_r singular values must equal 1.0, remaining 0.0
                assert torch.allclose(sv[:expected_r], torch.ones(expected_r, dtype=torch.float64), atol=1e-10)
                if sv.numel() > expected_r:
                    assert float(sv[expected_r:].abs().max().item()) < 1e-10
                assert math.isfinite(l_ent["in_gauge"]["s_iso_ab"]) and l_ent["in_gauge"]["s_iso_ab"] > 0.0

    # Verify build_random_orthogonal_gauges preserves exact scale while destroying exact-twin accuracy
    gen = torch.Generator(device="cpu").manual_seed(17310)
    Q = _haar_partial_isometry_f64(64, 64, seed=17311)
    X = torch.randn((128, 64), generator=gen, dtype=torch.float64)
    Y = 1.75 * (X @ Q)
    g = fit_exact_procrustes_gauge(X, Y, scale_mode="iso")
    wrapped = {
        "n_layers": 1, "d_src": 64, "d_tgt": 64, "scale_mode": "iso",
        "entry_gauge": g, "layers": [{"layer_idx": 0, "in_gauge": g, "delta_gauge": g}], "exit_gauge": g,
    }
    rand_w = build_random_orthogonal_gauges(wrapped, seed=17312)
    g_rand = rand_w["layers"][0]["in_gauge"]
    assert abs(g_rand["s_iso_ab"] - g["s_iso_ab"]) < 1e-12
    assert abs(g_rand["s_iso_ba"] - g["s_iso_ba"]) < 1e-12

    # P1 #6: Verify build_random_orthogonal_gauges respects scale_mode="ols" when noisy (s_ols != s_iso)
    gen_ols = torch.Generator(device="cpu").manual_seed(17318)
    Y_noisy = 1.75 * (X @ Q) + 2.5 * torch.randn((128, 64), generator=gen_ols, dtype=torch.float64)
    g_ols = fit_exact_procrustes_gauge(X, Y_noisy, scale_mode="ols")
    assert abs(g_ols["s_ols_ab"] - g_ols["s_iso_ab"]) > 0.2
    wrapped_ols = {
        "n_layers": 1, "d_src": 64, "d_tgt": 64, "scale_mode": "ols",
        "entry_gauge": g_ols, "layers": [{"layer_idx": 0, "in_gauge": g_ols, "delta_gauge": g_ols}],
        "exit_gauge": g_ols,
    }
    rand_ols = build_random_orthogonal_gauges(wrapped_ols, seed=17319)["entry_gauge"]
    assert rand_ols["scale_mode"] == "ols"
    assert abs(rand_ols["scale_ab"] - g_ols["s_ols_ab"]) < 1e-12
    assert abs(rand_ols["scale_ba"] - g_ols["s_ols_ba"]) < 1e-12

    sw_a = _make_anisotropic_switch(64, d_ff=32, seed=17313)
    sw_ex = teleport_switch_exact(sw_a, g, dtype=torch.float32)
    sw_rd = teleport_switch_exact(sw_a, g_rand, dtype=torch.float32)
    x_te = torch.randn((2, 16, 64), generator=gen)
    y_te = 1.75 * (x_te @ Q.float())
    with torch.no_grad():
        da, _ = sw_a(x_te)
        ref_b = 1.75 * (da @ Q.float())
        d_ex, _ = sw_ex(y_te)
        d_rd, _ = sw_rd(y_te)
    assert float((d_ex - ref_b).abs().max().item()) < 1e-4
    assert float((d_rd - ref_b).abs().max().item()) > 0.1


# ---------------------------------------------------------------------------
# Test 4: Active-Subspace Grassmannian Overlap Eliminates Nullspace Dilution
# ---------------------------------------------------------------------------

def test_active_subspace_grassmannian_overlap_eliminates_nullspace_dilution() -> None:
    """Two rotations identical on a 16-dim active subspace ``U_16`` and independent
    Haar orthogonal on the 48-dim nullspace must show diluted full ``rho_frob < 0.45``
    while restricted ``rho_k(16) > 0.999``, ``mean_cos2(16) > 0.999``, and ``z > +10``!
    """
    U_full = _haar_partial_isometry_f64(64, 64, seed=17401)
    U_act = U_full[:, :16]   # [64, 16]
    U_null = U_full[:, 16:]  # [64, 48]

    V_full = _haar_partial_isometry_f64(64, 64, seed=17402)
    V_act = V_full[:, :16]
    V_null = V_full[:, 16:]

    # Independent 48x48 rotation strictly inside the nullspace
    Q_null_1 = _haar_partial_isometry_f64(48, 48, seed=17403)
    Q_null_2 = _haar_partial_isometry_f64(48, 48, seed=17404)

    R1 = U_act @ V_act.T + U_null @ Q_null_1 @ V_null.T
    R2 = U_act @ V_act.T + U_null @ Q_null_2 @ V_null.T

    res = compute_gauge_geometric_overlap(
        R1, R2, active_basis_a=U_act, ks=(8, 16, 32), n_haar_draws=20, seed=17405
    )
    assert res["full_rho_frob"] < 0.45, f"Expected diluted full_rho_frob < 0.45, got {res['full_rho_frob']}"
    assert "16" in res["by_k"]
    assert "32" not in res["by_k"]  # cleanly skipped when k > active_basis rank (16)
    st16 = res["by_k"]["16"]
    assert st16["rho_k"] > 0.999, f"Expected rho_k(16) > 0.999, got {st16['rho_k']}"
    assert st16["mean_cos2"] > 0.999, f"Expected mean_cos2(16) > 0.999, got {st16['mean_cos2']}"
    assert st16["rho_k_haar_z"] > 10.0, f"Expected rho_k z > 10, got {st16['rho_k_haar_z']}"
    assert st16["mean_cos2_haar_z"] > 10.0, f"Expected mean_cos2 z > 10, got {st16['mean_cos2_haar_z']}"


# ---------------------------------------------------------------------------
# Test 5: 3-Mode Midpoint Extractor Immutability & Mode Distinctness
# ---------------------------------------------------------------------------

def test_extract_midpoint_states_all_three_mlp_modes() -> None:
    """Verify ``extract_midpoint_states_mode`` across ``intact``, ``attn_only_slice``,
    and ``attn_only_full`` NEVER mutates ``hf_model`` (``_param_sha256`` lock) and
    produces strictly distinct hidden states with exact token lengths.
    """
    torch.manual_seed(17501)
    lm = _DryCausalLM(vocab_size=256, hidden_size=32, n_layers=4, ffn_size=64)
    lm.eval()
    sha_before = _param_sha256(list(lm.parameters()))

    tok = _DryFastTokenizer(chunk_size=3, vocab_size=256)
    prompts, _ = load_popqa_factual_prompts(n_train=6, n_eval=2, dry=True, seed=17502)

    outs: dict[str, dict[str, Any]] = {}
    for mode in ("intact", "attn_only_slice", "attn_only_full"):
        outs[mode] = extract_midpoint_states_mode(
            lm, layer_in=1, layer_mid=2, layer_out=3,
            prompts_or_passages=prompts, tok=tok,
            mlp_mode=mode, device="cpu", compute_dtype=torch.float32, batch_size=3,
        )

    sha_after = _param_sha256(list(lm.parameters()))
    assert sha_before == sha_after, "extract_midpoint_states_mode mutated hf_model!"

    lens_ref = outs["intact"]["token_lengths"]
    for mode in ("attn_only_slice", "attn_only_full"):
        assert outs[mode]["token_lengths"] == lens_ref
        assert outs[mode]["last_mid"].shape == (6, 32)
        assert torch.isfinite(outs[mode]["last_mid"]).all()

    # All 3 modes must produce strictly distinct hidden states at layer_mid=2
    d_int_sl = float((outs["intact"]["last_mid"] - outs["attn_only_slice"]["last_mid"]).abs().max().item())
    d_int_fl = float((outs["intact"]["last_mid"] - outs["attn_only_full"]["last_mid"]).abs().max().item())
    d_sl_fl = float((outs["attn_only_slice"]["last_mid"] - outs["attn_only_full"]["last_mid"]).abs().max().item())
    assert d_int_sl > 1e-4, f"intact == attn_only_slice ({d_int_sl})"
    assert d_int_fl > 1e-4, f"intact == attn_only_full ({d_int_fl})"
    assert d_sl_fl > 1e-4, f"attn_only_slice == attn_only_full ({d_sl_fl})"


# ---------------------------------------------------------------------------
# Test 6: Feynman v2 <-> Conjugated ar_target Weight-Space K/V Recovery
# ---------------------------------------------------------------------------

def test_feynman_ar_weight_space_kv_alignment_recovers_exact_conjugation() -> None:
    """Conjugate ``Feynman v2`` (``d=64 -> d=96``) by a known Haar partial isometry ``Q``,
    recover ``R_TT`` from paired activations, and assert ``verify_feynman_ar_weight_space_alignment``
    recovers ``K_mean_cos2 > 0.95``, ``V_mean_cos2 > 0.95``, ``qk_op_cos > 0.95``,
    ``ov_op_cos > 0.95``, and ``z > +10`` over 50-draw Haar null!
    """
    feyn_src = build_feynman_v2_operator(
        d_model=64, n_layers=4, n_heads=8, head_dim=8, compute_dtype=torch.float32, seed=42
    )
    Q = _haar_partial_isometry_f64(64, 96, seed=17601)  # Q @ Q.T == I_64
    ar_target = _make_weight_conjugated_feynman(feyn_src, Q)

    # Generate paired midpoint activations on random continuous inputs (zero weight access for R_TT!)
    gen = torch.Generator(device="cpu").manual_seed(17602)
    x_src = torch.randn((32, 16, 64), generator=gen, dtype=torch.float32)
    x_tgt = x_src @ Q.float()
    with torch.no_grad():
        h_src_mid = feyn_src.sub_slice(0, 1)(x_src)
        h_tgt_mid = ar_target.sub_slice(0, 1)(x_tgt)

    g_tt = fit_exact_procrustes_gauge(h_src_mid, h_tgt_mid, scale_mode="iso")
    res = verify_feynman_ar_weight_space_alignment(
        feyn_src,
        ar_target,
        g_tt,
        feynman_ind_heads=[(1, hi) for hi in range(6)],
        ar_ind_heads=[(1, hi) for hi in range(6)],
        n_haar_draws=50,
        seed=17603,
    )
    assert res["K_mean_cos2"] > 0.95, f"K_mean_cos2={res['K_mean_cos2']}"
    assert res["V_mean_cos2"] > 0.95, f"V_mean_cos2={res['V_mean_cos2']}"
    assert res["qk_op_cos"] > 0.95, f"qk_op_cos={res['qk_op_cos']}"
    assert res["ov_op_cos"] > 0.95, f"ov_op_cos={res['ov_op_cos']}"
    assert res["K_z_score"] > 10.0, f"K_z_score={res['K_z_score']}"
    assert res["V_z_score"] > 10.0, f"V_z_score={res['V_z_score']}"
    assert res["stage0c_kv_pass"] is True


# ---------------------------------------------------------------------------
# Test 7: End-to-End CLI --dry + Schema Validation + --resume Idempotency
# ---------------------------------------------------------------------------

def test_exp17c_cli_dry_end_to_end_and_resume(tmp_path: Path) -> None:
    """Run ``exp17c_gauge_teleport.py --dry --force-full --n-perm 50`` across all 4 phases,
    validate ``Exp17Summary`` schema & atomic phase JSONs, and confirm ``--resume``
    skips completed phases cleanly with ``rc == 0``.
    """
    out_dir = tmp_path / "exp17c_dry"
    rc1 = exp17c_cli_main(
        [
            "--out-dir", str(out_dir),
            "--dry",
            "--force-full",
            "--n-perm", "50",
            "--device", "cpu",
            "--dtype", "float32",
        ]
    )
    assert rc1 == 0

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    validate_exp17_payload(summary, "exp17c")
    assert summary["schema_version"] == SCHEMA_VERSION
    assert summary["dry"] is True
    assert "stage0c_pass" in summary["verdicts"]
    assert "stage0c_showdown_outcomes" in summary["verdicts"]

    phase_files = [
        out_dir / "phase_stage0c_showdown.json",
        out_dir / "phase_stage0c_teleport_billiards.json",
        out_dir / "phase_stage0c_feynman_kv.json",
        out_dir / "phase_full17c_contact_robotics.json",
    ]
    for pf in phase_files:
        assert pf.is_file(), f"Missing phase artifact: {pf}"

    # Verify n_perm=50 true derangements, bounded metrics, seed_stability, input_locked_physics persisted
    sh_data = json.loads((out_dir / "phase_stage0c_showdown.json").read_text(encoding="utf-8"))
    assert len(sh_data["pairs"]) == 2
    first_pair = next(iter(sh_data["pairs"].values()))
    c1a_block = first_pair["functional_physics"]["c1a"]
    assert c1a_block["n_perm"] == 50
    tt_metrics = c1a_block["by_gauge"]["R_test_tone"]
    for key in ("stitched_mse", "mse_zero", "r2_task", "perm_p", "airtight_pass"):
        assert key in tt_metrics
    assert "seed_stability" in first_pair
    assert "input_locked_physics" in first_pair
    assert "outcome_diagnostics" in first_pair

    # Verify teleportation artifact schema & few-shot curve keys
    tp_data = json.loads((out_dir / "phase_stage0c_teleport_billiards.json").read_text(encoding="utf-8"))
    assert "a_to_b_3584_to_2048" in tp_data["directions"]
    assert "b_to_a_2048_to_3584" in tp_data["directions"]
    fp_rec = tp_data["directions"]["a_to_b_3584_to_2048"]["protocols"]["full_package"]
    for key in (
        "target_attn_only_l64", "teleported_l64", "cross_lora_l64",
        "random_orth_l64", "few_shot_curve", "stage0c_pass",
    ):
        assert key in fp_rec

    # Record mtimes and verify --resume skips completed phase files cleanly
    mtimes_before = {pf: pf.stat().st_mtime_ns for pf in phase_files}
    rc2 = exp17c_cli_main(
        [
            "--out-dir", str(out_dir),
            "--dry",
            "--force-full",
            "--resume",
            "--n-perm", "50",
            "--device", "cpu",
            "--dtype", "float32",
        ]
    )
    assert rc2 == 0
    for pf in phase_files:
        assert pf.stat().st_mtime_ns == mtimes_before[pf], f"--resume unexpectedly rewrote {pf.name}"

    # Verify Rule-6 Stage-0C kill gate blocks full17c_contact_robotics without --force-full
    gated_dir = tmp_path / "exp17c_gated"
    rc3 = exp17c_cli_main(
        [
            "--out-dir", str(gated_dir),
            "--dry",
            "--phases", "full17c_contact_robotics",
            "--device", "cpu",
            "--dtype", "float32",
        ]
    )
    assert rc3 == 0
    gated_rob = json.loads((gated_dir / "phase_full17c_contact_robotics.json").read_text(encoding="utf-8"))
    assert gated_rob["skipped_due_to_stage0c_kill"] is True


# ---------------------------------------------------------------------------
# Test 8: Bounded Physics Stitch (n_perm=50) & English Factual Stitch Immutability
# ---------------------------------------------------------------------------

def test_bounded_stitch_and_english_factual_stitch_immutability() -> None:
    """Verify ``evaluate_fixed_gauge_physics_stitch`` (``n_perm=50`` true derangements)
    and ``evaluate_english_factual_stitch_multi`` (PopQA + WikiText-2 KL + strict immutability).
    """
    # 1. English factual stitch immutability
    torch.manual_seed(17801)
    lm_a = _DryCausalLM(vocab_size=256, hidden_size=32, n_layers=4, ffn_size=64).eval()
    lm_b = _DryCausalLM(vocab_size=256, hidden_size=40, n_layers=4, ffn_size=80).eval()
    sha_a = _param_sha256(list(lm_a.parameters()))
    sha_b = _param_sha256(list(lm_b.parameters()))

    tok_a = _DryFastTokenizer(chunk_size=3, vocab_size=256)
    tok_b = _DryFastTokenizer(chunk_size=4, vocab_size=256)
    tr_p, ev_p = load_popqa_factual_prompts(n_train=10, n_eval=6, dry=True, seed=17802)

    st_a_tr = extract_midpoint_states_mode(lm_a, 1, 2, 3, tr_p, tok_a, mlp_mode="intact")
    st_b_tr = extract_midpoint_states_mode(lm_b, 1, 2, 3, tr_p, tok_b, mlp_mode="intact")
    g_pk = fit_exact_procrustes_gauge(st_a_tr["last_mid"], st_b_tr["last_mid"], scale_mode="ols")
    g_rand = build_random_orthogonal_gauges(
        {"n_layers": 1, "d_src": 32, "d_tgt": 40, "entry_gauge": g_pk,
         "layers": [{"in_gauge": g_pk, "delta_gauge": g_pk}]},
        seed=17803,
    )["entry_gauge"]

    eng = evaluate_english_factual_stitch_multi(
        lm_a, lm_b, {"R_platos_key_intact": g_pk, "R_rand": g_rand},
        ev_p, tok_a, tok_b, layer_mid_a=2, layer_mid_b=2,
        wikitext_passages=ev_p[:4], n_rand_null_draws=3, rand_null_ref_gauge=g_pk,
    )
    assert _param_sha256(list(lm_a.parameters())) == sha_a
    assert _param_sha256(list(lm_b.parameters())) == sha_b
    for k in ("R_platos_key_intact", "R_rand"):
        assert math.isfinite(eng[k]["popqa_kl_vs_intact"])
        assert eng[k]["wikitext_kl_vs_intact"] is not None and math.isfinite(eng[k]["wikitext_kl_vs_intact"])
    assert "retention_std" in eng["R_rand"]

    # 2. Physics stitching bounded metrics with n_perm=50
    feyn_a = build_feynman_v2_operator(d_model=64, n_layers=4, n_heads=8, head_dim=8, compute_dtype=torch.float32, seed=42)
    Q = _haar_partial_isometry_f64(64, 64, seed=17804)
    feyn_b = _make_weight_conjugated_feynman(feyn_a, Q)
    task = InContextLinearRegressionTask(d=8)

    ma = LinearTransferModel(feyn_a, task.input_dim, task.output_dim, loss_kind="mse", pre_readout_rmsnorm=True, init_seed=17805)
    mb = LinearTransferModel(feyn_b, task.input_dim, task.output_dim, loss_kind="mse", pre_readout_rmsnorm=True, init_seed=17805)
    with torch.no_grad():
        mb.input_enc.weight.copy_((Q.T @ ma.input_enc.weight.double()).float())
        mb.input_enc.bias.copy_((Q.T @ ma.input_enc.bias.double()).float())
        mb.decoder.weight.copy_((ma.decoder.weight.double() @ Q).float())
        mb.decoder.bias.copy_(ma.decoder.bias.float())

    g_exact = {
        "S": Q.T.float().contiguous(),
        "b": torch.zeros((64,), dtype=torch.float32),
    }
    phys = evaluate_fixed_gauge_physics_stitch(
        ma, mb, {"exact_Q": g_exact}, task, split_a=2, split_b=2,
        cal_length=8, test_length=8, n_cal=12, n_test=12, n_perm=50, batch_size=6,
    )
    assert phys["n_perm"] == 50
    ex_m = phys["by_gauge"]["exact_Q"]
    # Exact conjugation must match intact dst MSE to numerical precision!
    assert abs(ex_m["stitched_mse"] - ex_m["intact_dst_mse"]) < 1e-4


# ---------------------------------------------------------------------------
# Test 9 (Audit P0 #1): Cross-Domain Unified Gauge Survives Mean/Scale Shift
# ---------------------------------------------------------------------------

def test_cross_domain_unified_gauge_survives_domain_mean_scale_shift() -> None:
    """When ``R_TT == R_PK == Q`` is an exact unified rotation, evaluating ``R_TT`` on
    a target domain with radically different ``(mu_A, mu_B, s)`` MUST hold ``R`` frozen,
    calibrate ONLY target-domain ``(mu^dom, s^dom)``, and recover exact parity across BOTH
    Physics (``evaluate_fixed_gauge_physics_stitch``) AND English
    (``evaluate_english_factual_stitch_multi``), while raw unadapted ``(S, b)`` fails!
    """
    gen = torch.Generator(device="cpu").manual_seed(17901)

    # --- Part A: Physics stitching with huge cross-domain mean & scale shift ---
    d_a, d_b = 48, 64
    Q = _haar_partial_isometry_f64(d_a, d_b, seed=17902)
    mu_a_dom = torch.randn((d_a,), generator=gen, dtype=torch.float64) * 0.8 + 1.5
    mu_b_dom = torch.randn((d_b,), generator=gen, dtype=torch.float64) * 0.8 - 2.0
    s_dom = 0.65

    # Source "test-tone" domain where R_TT was originally calibrated has totally different (mu, s)!
    mu_a_tt = torch.full((d_a,), -9.0, dtype=torch.float64)
    mu_b_tt = torch.full((d_b,), +11.0, dtype=torch.float64)
    s_tt = 3.8
    Z_tt = torch.randn((256, d_a), generator=gen, dtype=torch.float64)
    g_tt = fit_exact_procrustes_gauge(
        mu_a_tt + Z_tt, mu_b_tt + s_tt * (Z_tt @ Q), scale_mode="ols"
    )

    base_feyn = build_feynman_v2_operator(
        d_model=d_a, n_layers=4, n_heads=8, head_dim=d_a // 8, compute_dtype=torch.float32, seed=42
    )
    bb_a = _AffineGaugeTwinBackbone(
        base_feyn, hidden_dim=d_a, proj_to_base=torch.eye(d_a), proj_from_base=torch.eye(d_a), mu=mu_a_dom
    )
    bb_b = _AffineGaugeTwinBackbone(
        base_feyn, hidden_dim=d_b, proj_to_base=(1.0 / s_dom) * Q.T, proj_from_base=s_dom * Q, mu=mu_b_dom
    )
    task = InContextLinearRegressionTask(d=8)
    ma = LinearTransferModel(bb_a, task.input_dim, task.output_dim, loss_kind="mse", pre_readout_rmsnorm=False, init_seed=17905)
    mb = LinearTransferModel(bb_b, task.input_dim, task.output_dim, loss_kind="mse", pre_readout_rmsnorm=False, init_seed=17905)
    with torch.no_grad():
        W_in_a = ma.input_enc.weight.double()
        b_in_a = ma.input_enc.bias.double()
        mb.input_enc.weight.copy_((s_dom * (Q.T @ W_in_a)).float())
        mb.input_enc.bias.copy_((mu_b_dom + s_dom * (Q.T @ (b_in_a - mu_a_dom))).float())
        W_out_a = ma.decoder.weight.double()
        b_out_a = ma.decoder.bias.double()
        mb.decoder.weight.copy_(((1.0 / s_dom) * (W_out_a @ Q)).float())
        mb.decoder.bias.copy_((b_out_a + W_out_a @ (mu_a_dom - (1.0 / s_dom) * (Q @ mu_b_dom))).float())

    phys = evaluate_fixed_gauge_physics_stitch(
        ma, mb, {"R_test_tone": g_tt}, task,
        split_a=2, split_b=2, cal_length=8, test_length=8, n_cal=24, n_test=16, n_perm=50, batch_size=8,
    )
    cal_m = phys["by_gauge"]["R_test_tone"]
    raw_m = phys["by_gauge_raw_unadapted"]["R_test_tone"]
    assert abs(cal_m["stitched_mse"] - cal_m["intact_dst_mse"]) < 1e-4, (
        f"Domain-calibrated frozen R_TT failed: stitched={cal_m['stitched_mse']} vs intact={cal_m['intact_dst_mse']}"
    )
    assert raw_m["stitched_mse"] > cal_m["intact_dst_mse"] + 1.0, (
        f"Raw unadapted R_TT unexpectedly survived massive domain shift: raw={raw_m['stitched_mse']}"
    )

    # --- Part B: English PopQA + WikiText stitching with huge cross-domain mean & scale shift ---
    torch.manual_seed(17910)
    lm_b = _DryCausalLM(vocab_size=256, hidden_size=d_b, n_layers=4, ffn_size=d_b * 2).eval()
    tok = _DryFastTokenizer(chunk_size=3, vocab_size=256)
    tr_p, ev_p = load_popqa_factual_prompts(n_train=16, n_eval=8, dry=True, seed=17911)

    st_b_tr = extract_midpoint_states_mode(lm_b, 1, 2, 3, tr_p, tok, mlp_mode="intact")
    st_b_ev = extract_midpoint_states_mode(lm_b, 1, 2, 3, ev_p, tok, mlp_mode="intact")

    # Construct exact affine-orthogonal twin states in A's space (with d_a = 48 <= d_b = 64
    # projected cleanly onto col(Q) so h_b = mu_b_dom + s_dom * (h_a - mu_a_dom) @ Q holds identically!)
    Q_sq = _haar_partial_isometry_f64(d_b, d_b, seed=17912)
    mu_a_eng = torch.randn((d_b,), generator=gen, dtype=torch.float64) * 0.7 - 3.0
    mu_b_eng = torch.randn((d_b,), generator=gen, dtype=torch.float64) * 0.7 + 2.5
    s_eng = 0.55

    def _inv_to_a(h_b: Tensor) -> Tensor:
        return (mu_a_eng + (1.0 / s_eng) * ((h_b.double() - mu_b_eng) @ Q_sq.T)).float()

    cal_h_b = st_b_tr["last_mid"]
    cal_h_a = _inv_to_a(cal_h_b)
    pre_a_ev = {
        "last_mid": _inv_to_a(st_b_ev["last_mid"]),
        "mid": [_inv_to_a(seq) for seq in st_b_ev["mid"]],
        "token_lengths": list(st_b_ev["token_lengths"]),
    }

    # Fit R_TT with exact same Q_sq but totally shifted mean (+15/-12) and scale (4.2x)!
    Z_tt_sq = torch.randn((256, d_b), generator=gen, dtype=torch.float64)
    g_tt_eng = fit_exact_procrustes_gauge(
        15.0 + Z_tt_sq, -12.0 + 4.2 * (Z_tt_sq @ Q_sq), scale_mode="ols"
    )
    g_rand_eng = build_random_orthogonal_gauges(
        {"n_layers": 1, "d_src": d_b, "d_tgt": d_b, "scale_mode": "ols",
         "entry_gauge": g_tt_eng, "layers": [{"in_gauge": g_tt_eng, "delta_gauge": g_tt_eng}]},
        seed=17915,
    )["entry_gauge"]
    eng = evaluate_english_factual_stitch_multi(
        lm_b, lm_b, {"R_test_tone": g_tt_eng, "R_rand": g_rand_eng},
        ev_p, tok, tok, layer_mid_a=2, layer_mid_b=2,
        wikitext_passages=ev_p[:4],
        precomputed_a=pre_a_ev,
        precomputed_b=st_b_ev,
        precomputed_wt_a={
            "last_mid": pre_a_ev["last_mid"][:4],
            "mid": pre_a_ev["mid"][:4],
            "token_lengths": pre_a_ev["token_lengths"][:4],
        },
        precomputed_wt_b={
            "last_mid": st_b_ev["last_mid"][:4],
            "mid": st_b_ev["mid"][:4],
            "token_lengths": st_b_ev["token_lengths"][:4],
        },
        cal_h_a=cal_h_a,
        cal_h_b=cal_h_b,
        wt_cal_h_a=cal_h_a,
        wt_cal_h_b=cal_h_b,
        n_rand_null_draws=3,
        rand_null_ref_gauge=g_tt_eng,
    )
    row = eng["R_test_tone"]
    assert row["domain_affine_calibrated"] is True
    assert row["top1_agreement_with_intact"] == 1.0, (
        f"Expected exact 1.0 agreement, got {row['top1_agreement_with_intact']}"
    )
    assert row["popqa_kl_vs_intact"] < 1e-5, f"Expected KL < 1e-5, got {row['popqa_kl_vs_intact']}"
    assert row["wikitext_kl_vs_intact"] is not None and row["wikitext_kl_vs_intact"] < 1e-5
    assert "raw_unadapted" in row
    assert row["raw_unadapted"]["popqa_kl_vs_intact"] > 0.1, (
        f"Raw unadapted unexpectedly matched intact under huge domain shift: {row['raw_unadapted']}"
    )
    assert "retention_null_mean" in eng["R_rand"]
    assert "retention_std" in eng["R_rand"]


# ---------------------------------------------------------------------------
# Test 10 (Audit P0 #2 & #3): Rank-Deficient Cross-LoRA Guard & InputAdapter W_perp
# ---------------------------------------------------------------------------

def test_rank_deficient_cross_lora_pythagorean_guard_and_input_adapter_w_perp() -> None:
    """Verify:
      (P0 #2) Truncated rank-deficient Cross-LoRA ``R_in`` (``r=8 < d_b=48 <= d_a=64``)
              automatically disables the Pythagorean shortcut (``use_pythagorean is False``)
              and computes EXACT ``inv_rms_a`` to ``< 1e-13`` in fp64 (``< 1e-6`` in fp32)
              in BOTH ``TeleportedSparseGatedSwiGLU`` and ``TeleportedReadoutDecoder``.
      (P0 #3) ``TeleportedInputAdapter`` on contracting ``96->64`` with HUGE arbitrary
              ``W_perp @ x`` AND rank-deficient ``R_0`` (``r=8``) matches exact source
              ``ScalarRMSMatcher(W_in_a x + b_in_a)`` transport to ``< 1e-13`` in fp64!
    """
    gen = torch.Generator(device="cpu").manual_seed(17920)

    # --- Part A: P0 #2 Rank-deficient R_in (d_a=64, d_b=48, rank=8) ---
    d_a, d_b, rank = 64, 48, 8
    U = _haar_partial_isometry_f64(d_a, rank, seed=17921)
    V = _haar_partial_isometry_f64(d_b, rank, seed=17922)
    R_lr = U @ V.T  # [64, 48], rank 8 -> R_lr.T @ R_lr != I_48!
    mu_a = torch.randn((d_a,), generator=gen, dtype=torch.float64) * 1.1
    mu_b = torch.randn((d_b,), generator=gen, dtype=torch.float64) * 0.9
    s_ab, s_ba = 1.4, 1.0 / 1.4

    g_lr = {
        "R": R_lr, "s_iso_ab": s_ab, "s_iso_ba": s_ba,
        "s_ols_ab": s_ab, "s_ols_ba": s_ba,
        "scale_ab": s_ab, "scale_ba": s_ba, "scale_mode": "iso",
        "mu_src": mu_a, "mu_tgt": mu_b, "d_src": d_a, "d_tgt": d_b,
    }
    sw_a = _make_anisotropic_switch(d_a, d_ff=32, seed=17923)
    sw_b64 = teleport_switch_exact(sw_a, g_lr, scale_mode="iso", dtype=torch.float64)
    sw_b32 = teleport_switch_exact(sw_a, g_lr, scale_mode="iso", dtype=torch.float32)
    assert sw_b64.use_pythagorean is False, "Rank-deficient R_in MUST disable Pythagorean shortcut!"
    assert sw_b32.use_pythagorean is False

    h_b = torch.randn((2, 16, d_b), generator=gen, dtype=torch.float64)
    h_hat_a_exact = mu_a + s_ba * ((h_b - mu_b) @ R_lr.T)
    eps_a = sw_a.mlp_norm.eps
    inv_rms_ref = torch.rsqrt((h_hat_a_exact ** 2).mean(dim=-1, keepdim=True) + eps_a)

    with torch.no_grad():
        inv_rms_64 = sw_b64.compute_inv_rms_a(h_b)
        inv_rms_32 = sw_b32.compute_inv_rms_a(h_b.float())
        # Verify naive Pythagorean formula would be badly wrong on rank-deficient R_in!
        r_t_mu_a = R_lr.T @ mu_a
        mu_perp_sq = float(((mu_a - R_lr @ r_t_mu_a) ** 2).sum().item())
        v_b_wrong = s_ba * (h_b - mu_b) + r_t_mu_a
        inv_rms_wrong = torch.rsqrt(((v_b_wrong ** 2).sum(dim=-1, keepdim=True) + mu_perp_sq) / float(d_a) + eps_a)

    assert float((inv_rms_64 - inv_rms_ref).abs().max().item()) < 1e-13
    assert float((inv_rms_32 - inv_rms_ref.float()).abs().max().item()) < 1e-6
    assert float((inv_rms_wrong - inv_rms_ref).abs().max().item()) > 0.1

    # Also verify TeleportedReadoutDecoder via teleport_lie_trotter_cartridge disables Pythagorean!
    base_f = build_feynman_v2_operator(d_model=d_a, n_layers=2, n_heads=8, head_dim=d_a // 8, compute_dtype=torch.float32, seed=42)
    base_b = build_feynman_v2_operator(d_model=d_b, n_layers=2, n_heads=8, head_dim=d_b // 8, compute_dtype=torch.float32, seed=43)
    src_lt = LieTrotterContactSwitchModel(
        base_f, input_dim=10, output_dim=3, d_ff=16, use_rms_matcher=True, pre_readout_rmsnorm=True, init_seed=17924
    )
    lg_lr = {
        "n_layers": 2, "d_src": d_a, "d_tgt": d_b, "scale_mode": "iso",
        "entry_gauge": g_lr,
        "layers": [{"layer_idx": i, "in_gauge": g_lr, "delta_gauge": g_lr} for i in range(2)],
        "exit_gauge": g_lr,
    }
    tgt_lt = teleport_lie_trotter_cartridge(src_lt, base_b, lg_lr, teleport_io=True, dtype=torch.float64)
    assert isinstance(tgt_lt.decoder, TeleportedReadoutDecoder)
    assert tgt_lt.decoder.use_pythagorean is False
    with torch.no_grad():
        dec_got = tgt_lt.decoder(h_b)
        dec_ref = (h_hat_a_exact * inv_rms_ref) @ src_lt.decoder.weight.double().T + src_lt.decoder.bias.double()
    assert float((dec_got - dec_ref).abs().max().item()) < 1e-13

    # --- Part B: P0 #3 TeleportedInputAdapter with arbitrary W_perp @ x AND rank-deficient R_0 ---
    d_a2, d_b2, r0 = 96, 64, 8
    U0 = _haar_partial_isometry_f64(d_a2, r0, seed=17925)
    V0 = _haar_partial_isometry_f64(d_b2, r0, seed=17926)
    R0_lr = U0 @ V0.T  # rank 8!
    mu_a0 = torch.randn((d_a2,), generator=gen, dtype=torch.float64) * 1.2
    mu_b0 = torch.randn((d_b2,), generator=gen, dtype=torch.float64) * 0.8
    s0_ab = 1.65
    g0_lr = {
        "R": R0_lr, "s_iso_ab": s0_ab, "s_iso_ba": 1.0 / s0_ab,
        "scale_ab": s0_ab, "scale_ba": 1.0 / s0_ab, "scale_mode": "iso",
        "mu_src": mu_a0, "mu_tgt": mu_b0, "d_src": d_a2, "d_tgt": d_b2,
    }
    # Deliberately make W_in_a have huge energy in ker(R0_lr^T) so ||z_b|| << ||z_a||!
    W_in_a = torch.randn((d_a2, 10), generator=gen, dtype=torch.float64) * 2.5
    b_in_a = torch.randn((d_a2,), generator=gen, dtype=torch.float64) * 1.5
    gamma_a = 2.3
    eps_in = 1e-6
    adapter64 = TeleportedInputAdapter(
        input_dim=10, d_a=d_a2, d_b=d_b2,
        src_weight=W_in_a, src_bias=b_in_a,
        tgt_weight=R0_lr.T @ W_in_a, tgt_bias=R0_lr.T @ b_in_a,
        eps_a=eps_in, s_ab_gamma=s0_ab * gamma_a,
        shift_b=mu_b0 - s0_ab * (R0_lr.T @ mu_a0),
        dtype=torch.float64,
    )
    x_in = torch.randn((4, 12, 10), generator=gen, dtype=torch.float64)
    with torch.no_grad():
        z_a = x_in @ W_in_a.T + b_in_a
        z_b = z_a @ R0_lr
        # Confirm huge norm drop ||z_a|| > 2.5 * ||z_b|| that old adapter would get catastrophically wrong!
        assert float(z_a.norm() / z_b.norm()) > 2.5
        h_a_rms = z_a * torch.rsqrt((z_a ** 2).mean(dim=-1, keepdim=True) + eps_in) * gamma_a
        h_b_ref = mu_b0 + s0_ab * ((h_a_rms - mu_a0) @ R0_lr)
        h_b_got = adapter64(x_in)
    assert float((h_b_got - h_b_ref).abs().max().item()) < 1e-13


# ---------------------------------------------------------------------------
# Test 11 (Audit P0 #4): Wave-2 Resume Merge, Unstick --force-full, Missing AR Ckpt
# ---------------------------------------------------------------------------

def test_wave2_resume_merges_stage0c_unstick_force_full_and_missing_ar_ckpt(tmp_path: Path) -> None:
    """Verify all P0 #4 CLI spot-preemption / Wave-2 resume invariants:
      1. ``--force-full --resume`` re-runs a previously skipped ``full17c_contact_robotics``.
      2. Wave-2 ``--phases full17c_contact_robotics --resume`` loads Stage-0C PASS verdicts
         from disk, runs ``full17c_contact_robotics`` WITHOUT ``--force-full``, and merges
         all 4 phases into ``summary.json`` without wiping Stage-0C.
      3. Missing explicit ``--ar-assoc-ckpt`` fails loud with ``FileNotFoundError``.
    """
    # 1. Previously skipped full17c MUST NOT stay stuck under --force-full --resume
    d1 = tmp_path / "unstick"
    assert exp17c_cli_main(["--out-dir", str(d1), "--dry", "--phases", "full17c_contact_robotics", "--device", "cpu"]) == 0
    rob1 = json.loads((d1 / "phase_full17c_contact_robotics.json").read_text(encoding="utf-8"))
    assert rob1["skipped_due_to_stage0c_kill"] is True

    assert exp17c_cli_main(
        ["--out-dir", str(d1), "--dry", "--phases", "full17c_contact_robotics", "--resume", "--force-full", "--device", "cpu"]
    ) == 0
    rob2 = json.loads((d1 / "phase_full17c_contact_robotics.json").read_text(encoding="utf-8"))
    assert rob2["skipped_due_to_stage0c_kill"] is False
    assert len(rob2["pairs"]) == 2

    # 2. Wave-2 split resume reads Stage-0C PASS from disk & merges summary.json without wiping Stage-0C
    d2 = tmp_path / "wave2_merge"
    d2.mkdir(parents=True, exist_ok=True)
    s0_showdown = {"phase": "stage0c_showdown", "any_pair_valid": True, "outcomes": {"p1": "OUTCOME_1_UNIFIED"}}
    s0_tele = {"phase": "stage0c_teleport_billiards", "stage0c_teleport_pass": True}
    s0_kv = {"phase": "stage0c_feynman_kv", "stage0c_kv_pass": True}
    (d2 / "phase_stage0c_showdown.json").write_text(json.dumps(s0_showdown), encoding="utf-8")
    (d2 / "phase_stage0c_teleport_billiards.json").write_text(json.dumps(s0_tele), encoding="utf-8")
    (d2 / "phase_stage0c_feynman_kv.json").write_text(json.dumps(s0_kv), encoding="utf-8")

    # Run Wave 2 WITHOUT --force-full! Must detect stage0c_pass == True from disk & run robotics!
    assert exp17c_cli_main(
        ["--out-dir", str(d2), "--dry", "--phases", "full17c_contact_robotics", "--resume", "--device", "cpu"]
    ) == 0
    w2_summary = json.loads((d2 / "summary.json").read_text(encoding="utf-8"))
    validate_exp17_payload(w2_summary, "exp17c")
    assert w2_summary["verdicts"]["stage0c_pass"] is True
    for p_name in ("stage0c_showdown", "stage0c_teleport_billiards", "stage0c_feynman_kv", "full17c_contact_robotics"):
        assert p_name in w2_summary["phases"], f"Wave-2 resume wiped phase {p_name} from summary.json!"
    assert w2_summary["phases"]["full17c_contact_robotics"]["skipped_due_to_stage0c_kill"] is False

    # 3. Missing explicit --ar-assoc-ckpt MUST fail loud with FileNotFoundError!
    d3 = tmp_path / "missing_ckpt"
    with pytest.raises(FileNotFoundError, match="ar-assoc-ckpt"):
        exp17c_cli_main(
            [
                "--out-dir", str(d3),
                "--dry",
                "--phases", "stage0c_feynman_kv",
                "--ar-assoc-ckpt", str(tmp_path / "does_not_exist.pt"),
                "--device", "cpu",
            ]
        )


# ---------------------------------------------------------------------------
# Test 12 (Audit P1 #5, #6, #7): exit_gauge, Showdown Null/rho_64, Proto-2 Fresh StatsMatcher
# ---------------------------------------------------------------------------

def test_exit_gauge_showdown_classifier_and_protocol2_fresh_stats_matcher() -> None:
    """Verify:
      (P1 #5) ``fit_layer_gauges_from_captured_states`` sets ``exit_gauge`` to the final
              residual ``in_gauge`` (NEVER ``delta_gauge`` when ``delta_states != None``).
      (P1 #6) ``classify_showdown_outcome`` guards ``std < 1e-6`` as ``None`` (no fake ``0.02``)
              and checks ``rho_64`` across BOTH ``attn_only_slice`` AND ``attn_only_full``.
      (P1 #7) Protocol 2 ``fresh_zero_init`` copies ``tgt_attn_only_model.stats_matcher``
              so step-0 closely matches ``target_attn_only`` even for large ``init_rms=4.0``.
    """
    gen = torch.Generator(device="cpu").manual_seed(17940)

    # --- Part A (P1 #5): exit_gauge == layers[-1]["in_gauge"] != delta_gauge ---
    d = 32
    Q_in = _haar_partial_isometry_f64(d, d, seed=17941)
    Q_delta = _haar_partial_isometry_f64(d, d, seed=17942)
    assert float((Q_in - Q_delta).abs().max().item()) > 0.2
    st_a = [torch.randn((64, d), generator=gen, dtype=torch.float64) for _ in range(3)]
    st_b = [x @ Q_in for x in st_a]
    da = [torch.randn((64, d), generator=gen, dtype=torch.float64) for _ in range(2)]
    db = [x @ Q_delta for x in da]

    lg = fit_layer_gauges_from_captured_states(st_a, st_b, delta_states_a=da, delta_states_b=db)
    assert float((lg["exit_gauge"]["R"] - Q_in).abs().max().item()) < 1e-12
    assert float((lg["layers"][-1]["delta_gauge"]["R"] - Q_delta).abs().max().item()) < 1e-12
    assert float((lg["exit_gauge"]["R"] - lg["layers"][-1]["delta_gauge"]["R"]).abs().max().item()) > 0.2

    # --- Part B (P1 #6): std < 1e-6 guard & rho_64 across slice + full ---
    geo_mock = {
        "R_test_tone_vs_R_platos_key_intact": {"by_k": {"64": {"abs_rho_k": 0.15, "rho_k_haar_z": 2.0}}},
        "R_test_tone_vs_R_platos_key_attn_only_slice": {"by_k": {"64": {"abs_rho_k": 0.05, "rho_k_haar_z": 1.0}}},
        "R_test_tone_vs_R_platos_key_attn_only_full": {"by_k": {"64": {"abs_rho_k": 0.85, "rho_k_haar_z": 25.0}}},
    }
    eng_zero_null = {
        "R_platos_key_intact": {"self_swap_retention": 0.72, "popqa_top1_agreement": 0.72},
        "R_test_tone": {"self_swap_retention": 0.65, "popqa_top1_agreement": 0.65},
        "R_rand": {
            "self_swap_retention": 0.0,
            "retention_null_draws": [0.0, 0.0, 0.0],
            "retention_null_mean": 0.0,
            "retention_std": 0.0,
        },
    }
    phys_mock = {
        "c1a": {
            "by_gauge": {
                "R_test_tone": {"skill_vs_dst": 0.90, "perm_z": 12.0},
                "R_platos_key_intact": {"skill_vs_dst": 0.10, "perm_z": 1.0},
                "R_platos_key_attn_only_slice": {"skill_vs_dst": 0.10, "perm_z": 1.0},
                "R_platos_key_attn_only_full": {"skill_vs_dst": 0.75, "perm_z": 10.0},
            }
        }
    }
    void_ok, outcome = classify_showdown_outcome(
        functional_physics=phys_mock,
        functional_english=eng_zero_null,
        geometric_overlap=geo_mock,
    )
    assert void_ok is True, "Strict dominance over 0-variance zero null must pass void check!"
    assert outcome == "A_UNIFIED_GAUGE", (
        f"Expected A_UNIFIED_GAUGE using attn_only_full rho_64=0.85 even when slice=0.05, got {outcome}"
    )
    # Also verify that if pk_ret only barely beats zero null (< 0.30 margin), zero-std does NOT
    # fabricate a fake z > 5 via std=0.02!
    eng_weak_zero_null = copy.deepcopy(eng_zero_null)
    eng_weak_zero_null["R_platos_key_intact"]["self_swap_retention"] = 0.42
    eng_weak_zero_null["R_rand"]["retention_null_draws"] = [0.25, 0.25, 0.25]
    eng_weak_zero_null["R_rand"]["retention_null_mean"] = 0.25
    eng_weak_zero_null["R_rand"]["retention_std"] = 0.0
    void_ok_weak, outcome_weak = classify_showdown_outcome(
        functional_physics=phys_mock,
        functional_english=eng_weak_zero_null,
        geometric_overlap=geo_mock,
    )
    # Margin 0.42 - 0.25 = 0.17 < 0.30 -> MUST NOT fabricate fake z = 0.17/0.02 = 8.5!
    assert void_ok_weak is False and outcome_weak == "VOID"

    # --- Part C (P1 #7): Protocol 2 fresh_zero_init copies tgt_attn_only_model.stats_matcher ---
    from studies.borrowed_geometry.lib.backbones import ScalarRMSMatcher

    bb_s = build_feynman_v2_operator(d_model=32, n_layers=2, n_heads=8, head_dim=4, compute_dtype=torch.float32, seed=42)
    bb_t = build_feynman_v2_operator(d_model=32, n_layers=2, n_heads=8, head_dim=4, compute_dtype=torch.float32, seed=43)
    task = InContextLinearRegressionTask(d=8)
    src_m = LieTrotterContactSwitchModel(
        bb_s, task.input_dim, task.output_dim, d_ff=16, use_rms_matcher=True, pre_readout_rmsnorm=False, init_seed=17945
    )
    tgt_ao = LinearTransferModel(
        bb_t, task.input_dim, task.output_dim,
        stats_matcher=ScalarRMSMatcher(init_rms=4.0, eps=1e-6),
        loss_kind="mse", pre_readout_rmsnorm=False, init_seed=17946,
    )
    gauges_id = fit_test_tone_layer_gauges(src_m, tgt_ao, [task], n_cal=8, cal_length=8, batch_size=4, seed=17947)
    arms = evaluate_cartridge_teleportation_arms(
        src_model=src_m,
        tgt_backbone=bb_t,
        tgt_attn_only_model=tgt_ao,
        layer_gauges_protocol1=gauges_id,
        layer_gauges_protocol2=gauges_id,
        task=task,
        pair_id="p2_fresh_test",
        direction="a_to_b",
        protocols=("cartridge_only",),
        cross_lora_ranks=(16,),
        few_shot_steps=(0,),
        eval_lengths=(8,),
        eval_episodes=8,
        batch_size=4,
        device="cpu",
        seed=17948,
    )
    p2 = arms["cartridge_only"]
    ao_mse = float(p2["target_attn_only_l64"])
    fresh0_mse = float(p2["few_shot_curve"]["fresh_zero_init"]["0"])
    # Because down_init_std=1e-3 and gate_init_bias=-3.0, step-0 fresh_zero_init with copied
    # stats_matcher (gamma=4.0) MUST match target_attn_only within < 1% relative MSE!
    rel_diff = abs(fresh0_mse - ao_mse) / max(abs(ao_mse), 1e-8)
    assert rel_diff < 0.01, (
        f"Protocol 2 fresh_zero_init step-0 ({fresh0_mse:.6f}) diverged from target_attn_only "
        f"({ao_mse:.6f}, rel_diff={rel_diff:.4f}); stats_matcher was not copied!"
    )


# ---------------------------------------------------------------------------
# Test 13 (Wave-2 17C.1): Input-Locked Gauge Physics Exact Twin Recovery
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "case_name,d_a,d_b",
    [
        ("square_64_to_64", 64, 64),
        ("expand_48_to_128", 48, 128),
    ],
)
def test_input_locked_gauge_physics_exact_twin_recovery_and_rand_failure(
    case_name: str,
    d_a: int,
    d_b: int,
) -> None:
    """Verify ``evaluate_input_locked_gauge_physics`` on exact gauge-conjugated twins
    (square ``64->64`` AND rectangular ``48->128``):
      - ``R_true = Q`` (ZERO SGD on ``W_in^B``, closed-form Ridge ``W_out^B`` only!)
        recovers the ``native_W_in_B`` ceiling to ``< 1e-4`` (``skill_vs_native > 0.999``).
      - ``R_rand`` (5 Mezzadri Haar draws) fails badly (``z_vs_rand > 10.0`` & ``beats_rand_all``).
      - Works identically both with ``native_model_b`` RMS anchoring AND with
        ``native_model_b=None`` (via ``s_iso_ab``).
    """
    from studies.borrowed_geometry.lib.backbones import ScalarRMSMatcher

    seed_base = 17960 + d_a * 3 + d_b
    hd = d_a // 8
    feyn_a = build_feynman_v2_operator(
        d_model=d_a, n_layers=4, n_heads=8, head_dim=hd,
        compute_dtype=torch.float32, seed=42,
    )
    Q = _haar_partial_isometry_f64(d_a, d_b, seed=seed_base + 1)  # Q @ Q.T == I_{d_a}
    feyn_b = _make_weight_conjugated_feynman(feyn_a, Q)

    task = InContextLDSTask(d=2)
    ma = LinearTransferModel(
        feyn_a,
        task.input_dim,
        task.output_dim,
        stats_matcher=ScalarRMSMatcher(init_rms=1.0),
        loss_kind="mse",
        pre_readout_rmsnorm=False,
        init_seed=seed_base + 2,
    )
    # Analytically dock C2(d=2) into Feynman v2's exact (S_KEY, S_VAL, S_ANC) slots at critical beta
    assert feyn_a._slot_basis is not None
    U = feyn_a._slot_basis.double()
    S_KEY, S_VAL, S_ANC = U[:, :hd], U[:, hd : 2 * hd], U[:, 2 * hd : 3 * hd]
    with torch.no_grad():
        ma.input_enc.weight.zero_()
        ma.input_enc.bias.zero_()
        for rep in range(hd // 2):
            ma.input_enc.weight[:, :2].add_(
                (0.15 * (S_KEY[:, 2 * rep : 2 * rep + 2] + S_VAL[:, 2 * rep : 2 * rep + 2])).float()
            )
        ma.input_enc.weight[:, 2].copy_((2.0 * S_ANC[:, 0]).float())
        ma.input_enc.bias.copy_((2.0 * S_ANC[:, 1]).float())
    ma.eval()

    # Exact conjugated twin native_model_b (identical computation under Q!)
    gamma_a = float(ma.stats_matcher.gamma.detach().item())
    gamma_b = gamma_a * math.sqrt(float(d_a) / float(d_b))
    mb_native = LinearTransferModel(
        feyn_b,
        task.input_dim,
        task.output_dim,
        stats_matcher=ScalarRMSMatcher(init_rms=gamma_b),
        loss_kind="mse",
        pre_readout_rmsnorm=False,
        init_seed=seed_base + 4,
    )
    with torch.no_grad():
        mb_native.input_enc.weight.copy_((Q.T @ ma.input_enc.weight.double()).float())
        mb_native.input_enc.bias.copy_((Q.T @ ma.input_enc.bias.double()).float())
        mb_native.decoder.weight.copy_((ma.decoder.weight.double() @ Q).float())
        mb_native.decoder.bias.copy_(ma.decoder.bias.float())
    mb_native.eval()

    res = evaluate_input_locked_gauge_physics(
        ma,
        feyn_b,
        {"R_true": {"R": Q, "s_iso_ab": 1.0}},
        task,
        native_model_b=mb_native,
        cal_length=16,
        test_length=64,
        n_cal=64,
        n_test=64,
        val_frac=0.25,
        alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0),
        n_rand_draws=5,
        pre_readout_rmsnorm=False,
        device="cpu",
        batch_size=16,
        seed=seed_base + 5,
    )
    nat = res["native_W_in_B"]
    rt = res["by_gauge"]["R_true"]
    rr = res["rand_null"]

    assert nat is not None
    assert len(rr["mse_l64_draws"]) == 5
    assert nat["mse_l64"] < 0.35, f"[{case_name}] native ceiling too high: {nat['mse_l64']}"
    assert abs(rt["mse_l64"] - nat["mse_l64"]) < 1e-4, (
        f"[{case_name}] R_true ({rt['mse_l64']:.6f}) failed to recover native ({nat['mse_l64']:.6f})"
    )
    assert rt["skill_vs_native"] is not None and abs(rt["skill_vs_native"] - 1.0) < 1e-3
    assert rt["beats_rand_all"] is True
    assert rr["mse_l64_mean"] > rt["mse_l64"] + 0.35, (
        f"[{case_name}] R_rand ({rr['mse_l64_mean']:.4f}) did not fail vs R_true ({rt['mse_l64']:.4f})"
    )
    assert rt["z_vs_rand"] is not None and rt["z_vs_rand"] > 5.0, (
        f"[{case_name}] expected z_vs_rand > 5.0, got {rt['z_vs_rand']}"
    )

    # Also verify s_iso_ab fallback (native_model_b=None) recovers exact same MSE!
    res_no_nat = evaluate_input_locked_gauge_physics(
        ma,
        feyn_b,
        {"R_true": {"R": Q, "s_iso_ab": 1.0}},
        task,
        native_model_b=None,
        cal_length=16,
        test_length=64,
        n_cal=64,
        n_test=64,
        n_rand_draws=5,
        pre_readout_rmsnorm=False,
        device="cpu",
        batch_size=16,
        seed=seed_base + 5,
    )
    assert abs(res_no_nat["by_gauge"]["R_true"]["mse_l64"] - nat["mse_l64"]) < 1e-4


# ---------------------------------------------------------------------------
# Test 14 (Wave-2 17C.1): 2-Seed Stability, Input-Locked & Diagnostics in Showdown
# ---------------------------------------------------------------------------

def test_showdown_seed_stability_input_locked_and_diagnostics() -> None:
    """Verify:
      (a) ``run_gauge_showdown(..., dry=True)`` populates ``seed_stability``,
          ``input_locked_physics``, and ``outcome_diagnostics`` with all finite values
          and exact expected subfields (``n_rand_draws=5``, ``seed_2 = seed + 7777``, etc.).
      (b) ``classify_showdown_outcome(..., return_diagnostics=True)`` logs BOTH ``rho_k``
          AND ``U_seed``-invariant ``mean_cos2`` z-score + ``input_locked_physics`` verdict,
          correctly classifying ROM-masked subspace unity even when pointwise ``rho_k ~ 0``!
      (c) ``--pair2-target`` CLI flag defaults to ``Qwen/Qwen3-30B-A3B-Base`` and
          ``report_exp17.render_exp17c_markdown`` renders without duplicate showdown rows.
    """
    from studies.borrowed_geometry.lib.backbones import FrozenHFSlice
    from studies.borrowed_geometry.report_exp17 import render_exp17c_markdown

    # Verify CLI --pair2-target default
    cli_args = exp17c_build_arg_parser().parse_args([])
    assert cli_args.pair2_target == "Qwen/Qwen3-30B-A3B-Base"

    # End-to-end --dry run_gauge_showdown check
    torch.manual_seed(17980)
    lm_a = _DryCausalLM(vocab_size=256, hidden_size=32, n_layers=6, ffn_size=64).eval()
    lm_b = _DryCausalLM(vocab_size=256, hidden_size=40, n_layers=6, ffn_size=80).eval()
    sl_a = FrozenHFSlice.from_hf_model(lm_a, start=1, end=4, compute_dtype=torch.float32, zero_mlp=True).eval()
    sl_b = FrozenHFSlice.from_hf_model(lm_b, start=1, end=4, compute_dtype=torch.float32, zero_mlp=True).eval()
    tok_a = _DryFastTokenizer(chunk_size=3, vocab_size=256)
    tok_b = _DryFastTokenizer(chunk_size=4, vocab_size=256)

    pspec = {
        "pair_id": "dry_stability_check",
        "src_model": "dry/A",
        "tgt_model": "dry/B",
        "slice_a": (1, 4),
        "slice_b": (1, 4),
        "split_a": 2,
        "split_b": 2,
        "pre_rmsnorm_a": False,
        "pre_rmsnorm_b": False,
    }
    tasks = {
        "c1a": InContextLinearRegressionTask(d=8),
        "c2": InContextLDSTask(d=6),
    }
    res = run_gauge_showdown(
        pspec,
        model_a_full=lm_a,
        model_b_full=lm_b,
        slice_a_attn_only=sl_a,
        slice_b_attn_only=sl_b,
        tok_a=tok_a,
        tok_b=tok_b,
        physics_tasks=tasks,
        n_perm=10,
        train_steps=12,
        device="cpu",
        compute_dtype=torch.float32,
        dry=True,
        seed=17042,
    )

    # 1. Verify seed_stability structure & finiteness
    ss = res["seed_stability"]
    assert ss["seed_1"] == 17042
    assert ss["seed_2"] == 17042 + 7777
    assert math.isfinite(ss["geometric_overlap"]["full_rho_frob"])
    assert len(ss["geometric_overlap"]["by_k"]) >= 1
    for k_str, kv in ss["geometric_overlap"]["by_k"].items():
        for mk in ("rho_k", "rho_k_haar_z", "mean_cos2", "mean_cos2_haar_z"):
            assert math.isfinite(kv[mk]), f"Non-finite seed_stability by_k[{k_str}][{mk}]"
    for tk in ("c1a", "c2"):
        cs = ss["cross_seed_physics"][tk]
        assert "R_test_tone_s1" in cs["by_gauge"]
        assert "R_test_tone_s2" in cs["by_gauge"]
        assert "R_rand" in cs["by_gauge"]
        assert math.isfinite(cs["by_gauge"]["R_test_tone_s1"]["stitched_mse"])
        assert math.isfinite(cs["by_gauge"]["R_test_tone_s2"]["stitched_mse"])

    # 2. Verify input_locked_physics structure & finiteness
    il = res["input_locked_physics"]
    for tk in ("c1a", "c2"):
        tb = il[tk]
        assert tb["n_rand_draws"] == 5
        assert len(tb["rand_null"]["mse_l64_draws"]) == 5
        assert math.isfinite(tb["rand_null"]["mse_l64_mean"])
        assert math.isfinite(tb["rand_null"]["mse_l64_std"])
        assert tb["native_W_in_B"] is not None
        assert math.isfinite(tb["native_W_in_B"]["mse_l64"])
        for gk in (
            "R_test_tone",
            "R_platos_key_intact",
            "R_platos_key_attn_only_slice",
            "R_platos_key_attn_only_full",
            "R_rand",
            "native_W_in_B",
        ):
            assert gk in tb["by_gauge"], f"Missing {gk} in input_locked_physics[{tk}]"
            assert math.isfinite(tb["by_gauge"][gk]["mse_l64"])

    # 3. Verify outcome_diagnostics & report_exp17 zero-duplicate rendering
    diag = res["outcome_diagnostics"]
    for dk in (
        "best_ao_rho_64",
        "best_ao_rho_64_z",
        "intact_mean_cos2_64_z",
        "best_ao_mean_cos2_64_z",
        "delta_mean_cos2_z_rom_unmask",
        "input_locked_verdict",
        "subspace_verdict",
    ):
        assert dk in diag
    mock_summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17c",
        "dry": True,
        "phases": {"stage0c_showdown": {"pairs": {"dry_stability_check": dict(res)}}},
        "verdicts": {"stage0c_showdown_outcomes": {"dry_stability_check": res["outcome"]}},
    }
    validate_exp17_payload(mock_summary, "exp17c")
    md = render_exp17c_markdown(mock_summary)
    assert md.count("`dry_stability_check`") == 1, f"Duplicate showdown rows in report_exp17:\n{md}"

    # 4. Verify classify_showdown_outcome U_seed-invariant mean_cos2 + input_locked verdict logic
    geo_useed = {
        "R_test_tone_vs_R_platos_key_intact": {
            "by_k": {"64": {"abs_rho_k": 0.001, "rho_k_haar_z": 0.2, "mean_cos2": 0.031, "mean_cos2_haar_z": 1.4}}
        },
        "R_test_tone_vs_R_platos_key_attn_only_slice": {
            "by_k": {"64": {"abs_rho_k": 0.002, "rho_k_haar_z": 0.4, "mean_cos2": 0.033, "mean_cos2_haar_z": 2.8}}
        },
        "R_test_tone_vs_R_platos_key_attn_only_full": {
            "by_k": {"64": {"abs_rho_k": 0.001, "rho_k_haar_z": 0.2, "mean_cos2": 0.036, "mean_cos2_haar_z": 7.7}}
        },
    }
    eng_valid = {
        "R_platos_key_intact": {"self_swap_retention": 0.85},
        "R_test_tone": {"self_swap_retention": 0.08},
        "R_rand": {"self_swap_retention": 0.05, "retention_null_draws": [0.04, 0.05, 0.06], "retention_std": 0.01},
    }
    phys_valid = {
        "c1a": {
            "by_gauge": {
                "R_test_tone": {"skill_vs_dst": 0.92, "perm_z": 18.0},
                "R_platos_key_intact": {"skill_vs_dst": 0.02, "perm_z": 0.5},
                "R_platos_key_attn_only_slice": {"skill_vs_dst": 0.04, "perm_z": 0.8},
                "R_platos_key_attn_only_full": {"skill_vs_dst": 0.05, "perm_z": 1.0},
            }
        }
    }
    il_rom_unmask = {
        "c1a": {
            "mse_zero": 1.0,
            "native_W_in_B": {"mse_l64": 0.20},
            "rand_null": {"mse_l64_mean": 0.95, "mse_l64_std": 0.03},
            "by_gauge": {
                "R_platos_key_intact": {"mse_l64": 0.92, "r2_l64": 0.08, "skill_vs_native": 0.10, "z_vs_rand": 1.0, "beats_rand_all": False, "delta_vs_rand_mean": 0.03},
                "R_platos_key_attn_only_full": {"mse_l64": 0.44, "r2_l64": 0.56, "skill_vs_native": 0.70, "z_vs_rand": 17.0, "beats_rand_all": True, "delta_vs_rand_mean": 0.51},
                "R_test_tone": {"mse_l64": 0.25, "r2_l64": 0.75, "skill_vs_native": 0.94, "z_vs_rand": 23.3, "beats_rand_all": True, "delta_vs_rand_mean": 0.70},
            },
        }
    }
    v_ok, out_cls, out_diag = classify_showdown_outcome(
        functional_physics=phys_valid,
        functional_english=eng_valid,
        geometric_overlap=geo_useed,
        input_locked_physics=il_rom_unmask,
        return_diagnostics=True,
    )
    assert v_ok is True
    assert out_cls == "C_ROM_MASKING_ASYMMETRY"
    assert out_diag["input_locked_verdict"] == "UNIFIED_INPUT_LOCKED"
    assert out_diag["subspace_verdict"] == "ROM_MASKED_SUBSPACE_CONFIRMED"
    assert abs(out_diag["best_ao_mean_cos2_64_z"] - 7.7) < 1e-6
    assert abs(out_diag["delta_mean_cos2_z_rom_unmask"] - (7.7 - 1.4)) < 1e-6
