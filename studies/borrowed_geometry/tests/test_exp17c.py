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
    _haar_partial_isometry_f64,
    build_cross_lora_raw_svd_gauges,
    build_random_orthogonal_gauges,
    compute_gauge_geometric_overlap,
    evaluate_english_factual_stitch_multi,
    evaluate_fixed_gauge_physics_stitch,
    extract_midpoint_states_mode,
    fit_exact_procrustes_gauge,
    fit_test_tone_layer_gauges,
    load_popqa_factual_prompts,
    teleport_lie_trotter_cartridge,
    teleport_switch_exact,
    teleport_switch_naive_unfolded,
    verify_feynman_ar_weight_space_alignment,
)
from studies.borrowed_geometry.lib.tasks import InContextLinearRegressionTask, TaskBatch
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


# ---------------------------------------------------------------------------
# Exact Affine-Orthogonal Gauge-Conjugated Twin Helpers
# ---------------------------------------------------------------------------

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
        self.layers = nn.ModuleList([base_op.layers[i] for i in self.layer_indices])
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
        h_base = (x.float() - self.mu) @ self.proj_to_base
        sub_base = self.base_op.sub_slice(self.layer_indices[0], self.layer_indices[-1])
        h_base_out = sub_base(h_base, position_ids=position_ids).float()
        return self.mu + h_base_out @ self.proj_from_base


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

        src_model.contact_switches = nn.ModuleList(
            [
                _make_anisotropic_switch(d_a, d_ff=32, seed=seed_base + 20 + li, col_basis_down=col_basis_a)
                for li in range(4)
            ]
        )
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

    from studies.borrowed_geometry.lib.exp17c_gauge_teleport import fit_layer_gauges_from_captured_states

    layer_gauges = fit_layer_gauges_from_captured_states(st_a, st_b, scale_mode="iso")
    tgt_model = teleport_lie_trotter_cartridge(
        src_model, bb_b, layer_gauges, teleport_io=True, scale_mode="iso"
    )

    # Evaluate ZERO-SHOT (0 gradient steps!) on held-out random sequences
    test_batch = _FullRankProbeTask().sample(batch_size=8, length=24, seed=seed_base + 999)
    with torch.no_grad():
        preds_a, gates_a = src_model.predict_with_gates(test_batch)
        preds_b, gates_b = tgt_model.predict_with_gates(test_batch)

    max_pred_diff = float((preds_a - preds_b).abs().max().item())
    max_gate_diff = float((gates_a - gates_b).abs().max().item())
    assert max_pred_diff < 1e-4, f"[{case_name}] max_abs_pred_diff={max_pred_diff:.3e} >= 1e-4"
    assert max_gate_diff < 1e-4, f"[{case_name}] max_abs_gate_diff={max_gate_diff:.3e} >= 1e-4"

    # Also verify TeleportedInputAdapter (use_rms_matcher=True, pre_readout_rmsnorm=True) for d_a <= d_b
    if d_a <= d_b:
        src_rms = copy.deepcopy(src_model)
        from studies.borrowed_geometry.lib.backbones import ScalarRMSMatcher

        src_rms.stats_matcher = ScalarRMSMatcher(init_rms=1.0, eps=1e-6)
        tgt_rms = teleport_lie_trotter_cartridge(
            src_rms, bb_b, layer_gauges, teleport_io=True, scale_mode="iso"
        )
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

    # Verify n_perm=50 true derangements & bounded metrics persisted in showdown
    sh_data = json.loads((out_dir / "phase_stage0c_showdown.json").read_text(encoding="utf-8"))
    assert len(sh_data["pairs"]) == 2
    first_pair = next(iter(sh_data["pairs"].values()))
    c1a_block = first_pair["functional_physics"]["c1a"]
    assert c1a_block["n_perm"] == 50
    tt_metrics = c1a_block["by_gauge"]["R_test_tone"]
    for key in ("stitched_mse", "mse_zero", "r2_task", "perm_p", "airtight_pass"):
        assert key in tt_metrics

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
