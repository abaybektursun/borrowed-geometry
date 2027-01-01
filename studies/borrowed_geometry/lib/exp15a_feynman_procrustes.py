"""Experiment 15A: Feynman v2 Closed-Form Synthesis, Plato's Key Orthogonal
Procrustes Isometry, & Lie-Trotter Sparse Contact Switch.

Three core mechanisms:
  1. **Feynman v2 Analytical Platonic Operator (`build_feynman_v2_operator`):**
     `< 2.1 MB` in bf16, `0` SGD, `0` pretraining, `0` MLPs. Fixes all 3
     algebraic bugs diagnosed in Exp 12C:
       - Crisp Dirac Lag-1 Shift (`L0`) using a dedicated high-frequency
         positional band (`rope_theta_pos = 16.0`, `strength = 20.0`) on a
         non-competing `anchor_slot` so `P_prev(t, t-1) > 0.98` across `L=64`.
       - Strictly Orthogonal Read/Write Slot Algebra partitioning `d_model=256`
         into 8 disjoint 32-dim slots (`0: key`, `1: val`, `2: anchor`,
         `3: lag1_key`, `4: ema`, `5: fock_l1`, `6: fock_l2`, `7: fock_l3`)
         with ZERO slot overwriting across layers.
       - Near-identity RoPE (`rope_theta_content = 1e6`) on `L1..L3` so
         Schur-isotropic induction/Fock dot products do not decay across `L=64`,
         plus literal 2-step in-context gradient descent in `L2` (`V` reads
         `val_slot - fock_l1_slot`) and 2nd-order residual / bilinear bank in `L3`.
  2. **Plato's Key (`arXiv:2612.33762`) Orthogonal Procrustes + Uniform Scale
     Gauge & Gröger et al. (`2602.14486`) Permutation Null-Calibration:**
     `fit_platos_key_procrustes_gauge` solves the exact 3-step closed-form fp64
     Procrustes + uniform scalar gauge, and `evaluate_procrustes_vs_ridge_stitch`
     benchmarks bidirectional Ridge vs. Procrustes stitching with `n_perm`
     episode-permutation null-calibration draws (mean ± std, z-score).
  3. **Lie-Trotter Sparse-Gated Contact Switch (`LieTrotterContactSwitchModel`):**
     Attaches per-layer sparse-gated Domain SwiGLU switches
     `h = h_attn + gate(h_attn) * swiglu(h_attn)` (`gate_bias_init = -3.0`,
     L1 gate sparsity penalty `lambda_gate * gate.mean()`) onto a strictly
     frozen `Attn-Only` crystal (`0` attention gradients), plus
     `measure_contact_gate_selectivity` for wall-impact / stick-slip Dirac
     spike selectivity.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbones import (
    RMSNorm,
    ScalarRMSMatcher,
    _ZeroMLP,
    _apply_rope,
    _build_rope_from_positions,
)
from .exp12_platonic_ops import _FeynmanAttnBlock, _rope_rotation_matrix
from .geometry import (
    _batch_task_error,
    _check_finite,
    _compute_stitch_summary_metrics,
    _decode_from_backbone_exit,
    _is_deep_soft_reg,
    _model_readout_from_captured,
    _run_model_capture_layer_steps,
    _run_second_half_and_readout,
    _split_backbone_halves,
    fit_closed_form_ridge_stitch,
)
from .tasks import TaskBatch, derive_seed
from .transfer import _compute_loss_and_metric, _rms_norm_paramfree

__all__ = [
    "FEYNMAN_V2_SLOTS",
    "FeynmanV2Operator",
    "LieTrotterContactSwitchModel",
    "SparseGatedDomainSwiGLU",
    "build_feynman_v2_operator",
    "build_row_shuffle_feynman_v2",
    "evaluate_procrustes_vs_ridge_stitch",
    "fit_platos_key_procrustes_gauge",
    "measure_contact_gate_selectivity",
    "verify_feynman_v2_lag1_sharpness",
]


# ---------------------------------------------------------------------------
# Part 1: Feynman v2 Closed-Form Synthesis (< 2.1 MB in bf16, 0 SGD, 0 MLPs)
# ---------------------------------------------------------------------------

FEYNMAN_V2_SLOTS: dict[str, int] = {
    "key_slot": 0,
    "val_slot": 1,
    "anchor_slot": 2,
    "lag1_key_slot": 3,
    "ema_slot": 4,
    "fock_l1_slot": 5,
    "fock_l2_slot": 6,
    "fock_l3_slot": 7,
}


class FeynmanV2Operator(nn.Module):
    """Zero-pretraining, zero-MLP Feynman v2 analytical Platonic Operator.

    Supports per-layer ``rope_theta`` (``16.0`` on L0 for crisp Dirac lag-1
    shift; ``1e6`` on L1..L3 for translation-invariant content matching across
    long contexts) and strictly orthogonal read/write slot algebra.
    Matches the ``FrozenHFSlice`` / ``FeynmanPlatonicOperator`` interface.
    """

    def __init__(
        self,
        layers: nn.ModuleList,
        d_model: int,
        n_heads: int,
        head_dim: int,
        layer_rope_thetas: Sequence[float],
        compute_dtype: torch.dtype = torch.bfloat16,
        mode: str = "analytical",
        slot_basis: Tensor | None = None,
        layer_write_slots: tuple[tuple[int, ...], ...] | None = None,
    ):
        super().__init__()
        if len(layer_rope_thetas) != len(layers):
            raise ValueError(
                f"layer_rope_thetas length ({len(layer_rope_thetas)}) != n_layers ({len(layers)})"
            )
        self.layers = layers.to(dtype=compute_dtype)
        self.hidden_dim = int(d_model)
        self.hidden_size = int(d_model)
        self.n_layers = len(layers)
        self.num_layers = self.n_layers
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.layer_rope_thetas: tuple[float, ...] = tuple(float(t) for t in layer_rope_thetas)
        self.rope_theta = float(self.layer_rope_thetas[0]) if self.layer_rope_thetas else 1e6
        self.compute_dtype = compute_dtype
        self.bidirectional = False
        self.mode = str(mode)
        self.layer_write_slots = layer_write_slots
        # Keep slot_basis as a non-persistent attribute (does NOT inflate state_dict_mb!)
        self._slot_basis: Tensor | None = (
            slot_basis.detach().cpu().clone() if slot_basis is not None else None
        )

        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> "FeynmanV2Operator":
        return super().train(False)

    def total_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def mlp_param_count(self) -> int:
        return sum(p.numel() for layer in self.layers for p in layer.mlp.parameters())

    def state_dict_mb(self) -> float:
        total_bytes = sum(t.numel() * t.element_size() for t in self.state_dict().values())
        return float(total_bytes / (1024.0 * 1024.0))

    def sub_slice(self, local_start: int, local_end: int) -> "FeynmanV2Operator":
        """Zero-copy inclusive slice ``[local_start, local_end]`` preserving per-layer ``rope_theta``."""
        n = len(self.layers)
        if not (0 <= local_start <= local_end < n):
            raise ValueError(f"Invalid sub_slice [{local_start}, {local_end}] for {n} layers")
        sub_layers = nn.ModuleList([self.layers[i] for i in range(local_start, local_end + 1)])
        sub_thetas = self.layer_rope_thetas[local_start : local_end + 1]
        sub_writes = (
            self.layer_write_slots[local_start : local_end + 1]
            if self.layer_write_slots is not None
            else None
        )
        return FeynmanV2Operator(
            layers=sub_layers,
            d_model=self.hidden_dim,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            layer_rope_thetas=sub_thetas,
            compute_dtype=self.compute_dtype,
            mode=self.mode,
            slot_basis=self._slot_basis,
            layer_write_slots=sub_writes,
        )

    def forward(self, x: Tensor, position_ids: Tensor | None = None) -> Tensor:
        B, T, H = x.shape
        if H != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {H}")
        h = x.to(dtype=self.compute_dtype)
        device = h.device
        if position_ids is None:
            position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        else:
            position_ids = position_ids.to(device=device)

        rope_cache: dict[float, tuple[Tensor, Tensor]] = {}
        for layer, theta in zip(self.layers, self.layer_rope_thetas):
            if theta not in rope_cache:
                rope_cache[theta] = _build_rope_from_positions(position_ids, self.head_dim, theta)
            cos, sin = rope_cache[theta]
            h = layer(h, cos, sin, attn_mask=None, is_causal=True)
        return h.float()


def build_feynman_v2_operator(
    d_model: int = 256,
    n_layers: int = 4,
    n_heads: int = 8,
    head_dim: int = 32,
    compute_dtype: torch.dtype = torch.bfloat16,
    *,
    rope_theta_pos: float = 16.0,
    rope_theta_content: float = 1e6,
    lag1_strength: float = 20.0,
    seed: int = 42,
) -> FeynmanV2Operator:
    """Construct the Feynman v2 analytical Platonic Operator (`< 2.1 MB` in bf16, `0` SGD, `0` MLPs).

    Slot Partition (`n_heads = 8`, disjoint orthogonal `head_dim`-dim subspaces):
      - `slot 0`: `key_slot` (read-only input x_t)
      - `slot 1`: `val_slot` (read-only input y_t)
      - `slot 2`: `anchor_slot` (read-only positional anchor)
      - `slot 3`: `lag1_key_slot` (written ONLY by L0 crisp Dirac lag-1 shift from slot 0)
      - `slot 4`: `ema_slot` (written ONLY by L0 multi-scale causal EMA from slots 0 & 1)
      - `slot 5`: `fock_l1_slot` (written ONLY by L1 Schur-isotropic induction/Fock bank)
      - `slot 6`: `fock_l2_slot` (written ONLY by L2 compositional residual `slot1 - slot5` bank)
      - `slot 7`: `fock_l3_slot` (written ONLY by L3 2nd-order residual / bilinear bank)
    """
    if n_layers < 2:
        raise ValueError(f"n_layers must be >= 2, got {n_layers}")
    if n_heads != 8:
        raise ValueError(f"Feynman v2 requires n_heads == 8 for the 8-slot algebra, got {n_heads}")
    if n_heads * head_dim != d_model:
        raise ValueError(f"n_heads * head_dim ({n_heads * head_dim}) != d_model ({d_model})")
    if head_dim % 2 != 0 or head_dim < 4:
        raise ValueError(f"head_dim must be even and >= 4 for RoPE, got {head_dim}")

    # Deterministic orthonormal frame U in O(d_model) partitioning R^{d_model} into 8 orthogonal slots
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    raw_mat = torch.randn((d_model, d_model), generator=gen, dtype=torch.float64)
    U, _ = torch.linalg.qr(raw_mat)  # [d_model, d_model]
    slots = [U[:, s * head_dim : (s + 1) * head_dim] for s in range(n_heads)]

    S_KEY = slots[0]      # read-only
    S_VAL = slots[1]      # read-only
    S_ANC = slots[2]      # read-only
    S_LAG1 = slots[3]     # written ONLY by L0
    S_EMA = slots[4]      # written ONLY by L0
    S_L1 = slots[5]       # written ONLY by L1
    S_L2 = slots[6]       # written ONLY by L2
    S_L3 = slots[7]       # written ONLY by L3

    # Frequency-concentrated positional weighting for L0 Dirac lag-1 shift:
    # Weighting RoPE pairs by inv_freq^1.5 concentrates QK energy on high-frequency
    # modes (omega_0 = 1.0) while preserving low-frequency anti-aliasing modes
    # (period > 64), reducing max_{Delta != 0} cos(omega * Delta) from 0.90 to 0.72
    # so P_prev(t, t-1) > 0.99 across L=64 even under per-token RMSNorm fluctuations!
    half = head_dim // 2
    inv_freq_pos = 1.0 / (
        float(rope_theta_pos) ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / float(head_dim))
    )
    pair_weights = inv_freq_pos.pow(1.5)
    pair_weights = pair_weights / pair_weights.mean().clamp_min(1e-12)
    sqrt_w = torch.sqrt(pair_weights)
    P_pos = torch.diag(torch.cat([sqrt_w, sqrt_w], dim=0))

    # Low/mid frequency projector for smooth multi-scale causal EMA heads
    n_pos_pairs = max(2, half // 2)
    ema_idx = list(range(n_pos_pairs, half)) + list(range(half + n_pos_pairs, head_dim))
    if not ema_idx:
        ema_idx = list(range(head_dim))
    P_ema = torch.zeros((head_dim, head_dim), dtype=torch.float64)
    for i in ema_idx:
        P_ema[i, i] = 1.0

    layers = nn.ModuleList([_FeynmanAttnBlock(d_model, n_heads, head_dim) for _ in range(n_layers)])
    # Give L0.q_proj and L0.k_proj bias terms (+2*d_model params = +1 KB in bf16) so L0's
    # positional heads (H0, H2, H3) are 100% input-invariant regardless of input_enc/RMSNorm.
    layers[0].q_proj = nn.Linear(d_model, d_model, bias=True)
    layers[0].k_proj = nn.Linear(d_model, d_model, bias=True)
    layer_thetas = [float(rope_theta_pos)] + [float(rope_theta_content)] * (n_layers - 1)
    write_slots_list: list[tuple[int, ...]] = []

    gammas_6 = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
    ones_hd = torch.ones((head_dim,), dtype=torch.float64)

    with torch.no_grad():
        # ===================================================================
        # Layer 0: Input-Invariant Crisp Dirac Lag-1 Shift (H0 -> slot 3)
        #          + Multi-Scale Causal EMA (H1..H3 -> slot 4)
        # ===================================================================
        blk0 = layers[0]
        Wq0 = torch.zeros((d_model, d_model), dtype=torch.float64)
        Wk0 = torch.zeros((d_model, d_model), dtype=torch.float64)
        bq0 = torch.zeros((d_model,), dtype=torch.float64)
        bk0 = torch.zeros((d_model,), dtype=torch.float64)
        Wv0 = torch.zeros((d_model, d_model), dtype=torch.float64)
        Wo0 = torch.zeros((d_model, d_model), dtype=torch.float64)

        # H0: Input-invariant Crisp Dirac Lag-1 Shift via q_proj/k_proj bias;
        # V reads key_slot (slot 0), O writes lag1_key_slot (slot 3) isometrically.
        r0, r1 = 0, head_dim
        R_neg1 = _rope_rotation_matrix(-1.0, head_dim, rope_theta_pos)
        s_lag1 = math.sqrt(float(lag1_strength))
        bq0[r0:r1] = s_lag1 * (R_neg1 @ P_pos @ ones_hd)
        bk0[r0:r1] = s_lag1 * (P_pos @ ones_hd)
        Wv0[r0:r1, :] = S_KEY.T
        Wo0[:, r0:r1] = S_LAG1  # unit-scale isometric transport: slot 0(t-1) -> slot 3(t)

        # H1: Uniform causal mean of val_slot -> ema_slot (strength = 0)
        r0, r1 = 1 * head_dim, 2 * head_dim
        Wv0[r0:r1, :] = S_VAL.T
        Wo0[:, r0:r1] = (1.0 / 3.0) * S_EMA

        # H2: Input-invariant short-range causal EMA of key_slot -> ema_slot (delta=1, strength=2.5)
        r0, r1 = 2 * head_dim, 3 * head_dim
        R_ema1 = _rope_rotation_matrix(-1.0, head_dim, rope_theta_pos)
        s_ema1 = math.sqrt(2.5)
        bq0[r0:r1] = s_ema1 * (R_ema1 @ P_ema @ ones_hd)
        bk0[r0:r1] = s_ema1 * (P_ema @ ones_hd)
        Wv0[r0:r1, :] = S_KEY.T
        Wo0[:, r0:r1] = (1.0 / 3.0) * S_EMA

        # H3: Input-invariant medium-range causal EMA of val_slot -> ema_slot (delta=2, strength=1.5)
        r0, r1 = 3 * head_dim, 4 * head_dim
        R_ema2 = _rope_rotation_matrix(-2.0, head_dim, rope_theta_pos)
        s_ema2 = math.sqrt(1.5)
        bq0[r0:r1] = s_ema2 * (R_ema2 @ P_ema @ ones_hd)
        bk0[r0:r1] = s_ema2 * (P_ema @ ones_hd)
        Wv0[r0:r1, :] = S_VAL.T
        Wo0[:, r0:r1] = (1.0 / 3.0) * S_EMA

        # H4..H7 in L0 remain strictly zero (zero cross-slot pollution!)
        blk0.q_proj.weight.copy_(Wq0.to(dtype=compute_dtype))
        blk0.k_proj.weight.copy_(Wk0.to(dtype=compute_dtype))
        blk0.q_proj.bias.copy_(bq0.to(dtype=compute_dtype))
        blk0.k_proj.bias.copy_(bk0.to(dtype=compute_dtype))
        blk0.v_proj.weight.copy_(Wv0.to(dtype=compute_dtype))
        blk0.o_proj.weight.copy_(Wo0.to(dtype=compute_dtype))
        blk0.norm1.weight.fill_(1.0)
        write_slots_list.append((3, 4))

        # ===================================================================
        # Layer 1: Schur-Isotropic Induction / Fock Bank -> ONLY slot 5 (fock_l1_slot)
        #   H0..H5: Induction (Q=slot0, K=slot3 [lag1_key], V=slot1 [val]), gamma in {0.5..16}
        #   H6..H7: Self-Fock kernel (Q=slot0, K=slot0, V=slot1 [val]), gamma in {1.0, 4.0}
        #   Normalized c_h sum to 1.0 so slot 5 ~= y_hat^(1) on the same scale as slot 1!
        # ===================================================================
        blk1 = layers[1]
        Wq1 = torch.zeros((d_model, d_model), dtype=torch.float64)
        Wk1 = torch.zeros((d_model, d_model), dtype=torch.float64)
        Wv1 = torch.zeros((d_model, d_model), dtype=torch.float64)
        Wo1 = torch.zeros((d_model, d_model), dtype=torch.float64)

        for hi, gamma_h in enumerate(gammas_6):
            r0, r1 = hi * head_dim, (hi + 1) * head_dim
            s_qk = math.sqrt(gamma_h)
            Wq1[r0:r1, :] = s_qk * S_KEY.T
            Wk1[r0:r1, :] = s_qk * S_LAG1.T
            Wv1[r0:r1, :] = S_VAL.T
            Wo1[:, r0:r1] = (0.75 / 6.0) * S_L1

        for off, gamma_h in enumerate((1.0, 4.0)):
            hi = 6 + off
            r0, r1 = hi * head_dim, (hi + 1) * head_dim
            s_qk = math.sqrt(gamma_h)
            Wq1[r0:r1, :] = s_qk * S_KEY.T
            Wk1[r0:r1, :] = s_qk * S_KEY.T
            Wv1[r0:r1, :] = S_VAL.T
            Wo1[:, r0:r1] = (0.25 / 2.0) * S_L1

        blk1.q_proj.weight.copy_(Wq1.to(dtype=compute_dtype))
        blk1.k_proj.weight.copy_(Wk1.to(dtype=compute_dtype))
        blk1.v_proj.weight.copy_(Wv1.to(dtype=compute_dtype))
        blk1.o_proj.weight.copy_(Wo1.to(dtype=compute_dtype))
        blk1.norm1.weight.fill_(1.0)
        write_slots_list.append((5,))

        # ===================================================================
        # Layer 2: Compositional Residual / Gram-Correction Bank -> ONLY slot 6 (fock_l2_slot)
        #   Literal 2-step in-context gradient descent: V reads (slot 1 - slot 5) = y_s - y_hat_s^(1)
        # ===================================================================
        if n_layers >= 3:
            blk2 = layers[2]
            Wq2 = torch.zeros((d_model, d_model), dtype=torch.float64)
            Wk2 = torch.zeros((d_model, d_model), dtype=torch.float64)
            Wv2 = torch.zeros((d_model, d_model), dtype=torch.float64)
            Wo2 = torch.zeros((d_model, d_model), dtype=torch.float64)
            V_res1 = (S_VAL - S_L1).T  # [head_dim, d_model]

            for hi, gamma_h in enumerate(gammas_6):
                r0, r1 = hi * head_dim, (hi + 1) * head_dim
                s_qk = math.sqrt(gamma_h)
                Wq2[r0:r1, :] = s_qk * S_KEY.T
                Wk2[r0:r1, :] = s_qk * S_LAG1.T
                Wv2[r0:r1, :] = V_res1
                Wo2[:, r0:r1] = (0.75 / 6.0) * S_L2

            for off, gamma_h in enumerate((1.0, 4.0)):
                hi = 6 + off
                r0, r1 = hi * head_dim, (hi + 1) * head_dim
                s_qk = math.sqrt(gamma_h)
                Wq2[r0:r1, :] = s_qk * S_KEY.T
                Wk2[r0:r1, :] = s_qk * S_KEY.T
                Wv2[r0:r1, :] = V_res1
                Wo2[:, r0:r1] = (0.25 / 2.0) * S_L2

            blk2.q_proj.weight.copy_(Wq2.to(dtype=compute_dtype))
            blk2.k_proj.weight.copy_(Wk2.to(dtype=compute_dtype))
            blk2.v_proj.weight.copy_(Wv2.to(dtype=compute_dtype))
            blk2.o_proj.weight.copy_(Wo2.to(dtype=compute_dtype))
            blk2.norm1.weight.fill_(1.0)
            write_slots_list.append((6,))

        # ===================================================================
        # Layer 3+: 2nd-Order Residual / Bilinear Interaction Bank -> ONLY slot 7 (fock_l3_slot)
        #   H0..H3: 3rd-step residual correction (V = slot1 - slot5 - slot6)
        #   H4..H7: Context-modulated bilinear interaction (Q = slot0+slot4, K = slot3+slot4, V = slot5+slot6)
        # ===================================================================
        for li in range(3, n_layers):
            blk = layers[li]
            Wq = torch.zeros((d_model, d_model), dtype=torch.float64)
            Wk = torch.zeros((d_model, d_model), dtype=torch.float64)
            Wv = torch.zeros((d_model, d_model), dtype=torch.float64)
            Wo = torch.zeros((d_model, d_model), dtype=torch.float64)
            V_res2 = (S_VAL - S_L1 - S_L2).T
            inv_sqrt2 = 1.0 / math.sqrt(2.0)
            Q_bilin = inv_sqrt2 * (S_KEY + S_EMA).T
            K_bilin = inv_sqrt2 * (S_LAG1 + S_EMA).T
            V_bilin = inv_sqrt2 * (S_L1 + S_L2).T

            for hi, gamma_h in enumerate((1.0, 2.0, 4.0, 8.0)):
                r0, r1 = hi * head_dim, (hi + 1) * head_dim
                s_qk = math.sqrt(gamma_h)
                Wq[r0:r1, :] = s_qk * S_KEY.T
                Wk[r0:r1, :] = s_qk * S_LAG1.T
                Wv[r0:r1, :] = V_res2
                Wo[:, r0:r1] = (0.5 / 4.0) * S_L3

            for off, gamma_h in enumerate((0.5, 1.0, 2.0, 4.0)):
                hi = 4 + off
                r0, r1 = hi * head_dim, (hi + 1) * head_dim
                s_qk = math.sqrt(gamma_h)
                Wq[r0:r1, :] = s_qk * Q_bilin
                Wk[r0:r1, :] = s_qk * K_bilin
                Wv[r0:r1, :] = V_bilin
                Wo[:, r0:r1] = (0.5 / 4.0) * S_L3

            blk.q_proj.weight.copy_(Wq.to(dtype=compute_dtype))
            blk.k_proj.weight.copy_(Wk.to(dtype=compute_dtype))
            blk.v_proj.weight.copy_(Wv.to(dtype=compute_dtype))
            blk.o_proj.weight.copy_(Wo.to(dtype=compute_dtype))
            blk.norm1.weight.fill_(1.0)
            write_slots_list.append((7,))

    layers.to(dtype=compute_dtype)
    return FeynmanV2Operator(
        layers=layers,
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
        layer_rope_thetas=layer_thetas,
        compute_dtype=compute_dtype,
        mode="analytical",
        slot_basis=U.to(dtype=torch.float32),
        layer_write_slots=tuple(write_slots_list),
    )


@torch.no_grad()
def verify_feynman_v2_lag1_sharpness(
    op: FeynmanV2Operator,
    seq_len: int = 64,
    batch_size: int = 8,
    seed: int = 15001,
) -> dict[str, Any]:
    """Verify crisp Dirac lag-1 shift sharpness `P_prev(t, t-1)` of `L0.H0` across `seq_len`.

    Constructs a synthetic input batch whose `anchor_slot` carries a constant
    unit-RMS positional anchor while `key_slot` and `val_slot` carry i.i.d.
    orthogonal Gaussian noise (so lag-1 accuracy is purely positional).
    Returns `mean_p_prev`, `min_p_prev`, `max_p_prev`, and `seq_len`.
    """
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    if op._slot_basis is None:
        raise ValueError("op._slot_basis is required for verify_feynman_v2_lag1_sharpness")

    device = next(op.parameters()).device
    d_model = op.hidden_dim
    hd = op.head_dim
    U = op._slot_basis.to(device=device, dtype=torch.float32)  # [d_model, d_model]
    S_key = U[:, 0:hd]
    S_val = U[:, hd : 2 * hd]
    S_anc = U[:, 2 * hd : 3 * hd]

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Independent random keys/vals + constant unit-RMS anchor vector in slot 2
    z_key = torch.randn((batch_size, seq_len, hd), generator=gen).to(device)
    z_val = torch.randn((batch_size, seq_len, hd), generator=gen).to(device)
    z_anc_vec = torch.ones((1, 1, hd), device=device, dtype=torch.float32)
    z_anc = z_anc_vec.expand(batch_size, seq_len, hd)

    # Combine slots so total RMS ~= 1 and anchor_slot has full unit-RMS energy
    x = (z_key @ S_key.T + z_val @ S_val.T + math.sqrt(2.0) * (z_anc @ S_anc.T))
    x = x.to(dtype=op.compute_dtype)

    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
    cos, sin = _build_rope_from_positions(pos_ids, hd, op.layer_rope_thetas[0])
    _, attn_w = op.layers[0](x, cos, sin, attn_mask=None, is_causal=True, return_attn_weights=True)
    # attn_w: [B, n_heads, T, T]; head 0 is the crisp Dirac lag-1 shift head
    w_h0 = attn_w[:, 0, :, :].float()  # [B, T, T]
    t_idx = torch.arange(1, seq_len, device=device)
    p_prev = w_h0[:, t_idx, t_idx - 1]  # [B, seq_len - 1]

    mean_p = float(p_prev.mean().item())
    min_p = float(p_prev.min().item())
    max_p = float(p_prev.max().item())
    return {
        "mean_p_prev": mean_p,
        "min_p_prev": min_p,
        "max_p_prev": max_p,
        "head_idx": 0,
        "seq_len": int(seq_len),
    }


def build_row_shuffle_feynman_v2(
    op: FeynmanV2Operator,
    seed: int = 43,
) -> FeynmanV2Operator:
    """Exact matched row-shuffled null control for ``FeynmanV2Operator``."""
    cloned = copy.deepcopy(op)
    cloned.mode = "row_shuffle"
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    shuffled = 0
    with torch.no_grad():
        for layer in cloned.layers:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(layer, attr)
                w = mod.weight.data
                perm = torch.randperm(w.shape[0], generator=gen, device="cpu").to(w.device)
                w.copy_(w.index_select(0, perm))
                if mod.bias is not None:
                    b = mod.bias.data
                    b.copy_(b.index_select(0, perm))
                shuffled += 1
    if shuffled == 0:
        raise RuntimeError("build_row_shuffle_feynman_v2 shuffled 0 matrices")
    for p in cloned.parameters():
        p.requires_grad_(False)
    cloned.eval()
    return cloned


# ---------------------------------------------------------------------------
# Part 2: Plato's Key (arXiv:2612.33762) Orthogonal Procrustes + Uniform Scale
#         & Gröger et al. (2602.14486) Permutation Null-Calibration
# ---------------------------------------------------------------------------

def fit_platos_key_procrustes_gauge(
    H_src: Tensor,
    H_tgt: Tensor,
) -> dict[str, Any]:
    """Exact 3-step Plato's Key closed-form Orthogonal Procrustes + uniform scale gauge in fp64.

    1. Center both: ``X = H_src - mu_src``, ``Y = H_tgt - mu_tgt``.
    2. Solve Orthogonal Procrustes ``R = U @ V^T`` via SVD of ``X^T @ Y``
       (algebraically identical to zero-padding the smaller dimension to
       ``max(D_src, D_tgt)`` and taking the ``[D_src, D_tgt]`` active block).
    3. Uniform scalar ``s = tr(R^T X^T Y) / ||X||_F^2``.

    Returns ``S`` (``[D_tgt, D_src]``, fp32) and ``b`` (``[D_tgt]``, fp32) for
    ``F.linear(h_src, S, b)``, plus exact fp64 ``R``, ``scale``, ``mu_src``,
    ``mu_tgt``, and training ``fit_r2`` / ``fit_mse``.
    """
    if H_src.ndim == 3 and H_tgt.ndim == 3:
        if H_src.shape[:2] != H_tgt.shape[:2]:
            raise ValueError(
                f"Mismatched [N, T] shapes: {tuple(H_src.shape[:2])} vs {tuple(H_tgt.shape[:2])}"
            )
        X_in = H_src.reshape(-1, H_src.shape[-1])
        Y_in = H_tgt.reshape(-1, H_tgt.shape[-1])
    elif H_src.ndim == 2 and H_tgt.ndim == 2:
        if H_src.shape[0] != H_tgt.shape[0]:
            raise ValueError(f"Mismatched row counts: {H_src.shape[0]} vs {H_tgt.shape[0]}")
        X_in = H_src
        Y_in = H_tgt
    else:
        raise ValueError(
            f"Expected matching 2D or 3D tensors, got {tuple(H_src.shape)} and {tuple(H_tgt.shape)}"
        )

    if X_in.shape[0] < 2:
        raise ValueError(f"Need at least 2 samples for Procrustes gauge, got {X_in.shape[0]}")

    Xd = X_in.detach().to(dtype=torch.float64)
    Yd = Y_in.detach().to(dtype=torch.float64)
    _check_finite(Xd, "H_src")
    _check_finite(Yd, "H_tgt")

    # Step 1: Center both representations
    mu_src = Xd.mean(dim=0)  # [D_src]
    mu_tgt = Yd.mean(dim=0)  # [D_tgt]
    Xc = Xd - mu_src
    Yc = Yd - mu_tgt

    x_fro_sq = float((Xc * Xc).sum().item())
    if not math.isfinite(x_fro_sq) or x_fro_sq <= 0.0:
        raise ValueError(f"Degenerate zero-variance source matrix in Procrustes: ||X||_F^2={x_fro_sq}")

    # Step 2: Orthogonal Procrustes via SVD of Xc^T @ Yc (exact zero-padded active block)
    M = Xc.T @ Yc  # [D_src, D_tgt]
    # On consumer/Ada GPUs (1/64 fp64 throughput), multi-core CPU LAPACK fp64 SVD is ~3-5x faster for d >= 2048
    # with identical fp64 precision (~1e-15).
    if M.device.type == "cuda" and min(int(M.shape[0]), int(M.shape[1])) >= 2048:
        U_c, sigmas_c, Vh_c = torch.linalg.svd(M.cpu(), full_matrices=False)
        U = U_c.to(device=M.device)
        sigmas = sigmas_c.to(device=M.device)
        Vh = Vh_c.to(device=M.device)
    else:
        U, sigmas, Vh = torch.linalg.svd(M, full_matrices=False)  # U:[D_src, r], Vh:[r, D_tgt]
    R = U @ Vh  # [D_src, D_tgt], partial isometry (exact O(D) when D_src == D_tgt)

    # Step 3: Exact closed-form uniform scalar minimizing ||Yc - s * (Xc @ R)||_F^2
    # for all (D_src, D_tgt): s = tr(R^T Xc^T Yc) / ||Xc @ R||_F^2.
    # (Equals ||Xc||_F^2 when D_src <= D_tgt, and avoids shrinkage when D_src > D_tgt.)
    xr_fro_sq = float(((Xc @ R) ** 2).sum().item())
    if not math.isfinite(xr_fro_sq) or xr_fro_sq <= 0.0:
        raise ValueError(f"Degenerate projected source norm in Procrustes: ||Xc @ R||_F^2={xr_fro_sq}")
    trace_val = float(sigmas.sum().item())
    scale = float(trace_val / xr_fro_sq)
    if not math.isfinite(scale):
        raise ValueError(f"Non-finite Procrustes uniform scale: {scale}")

    # Affine map: Y_hat = mu_tgt + s * (H_src - mu_src) @ R = H_src @ (s * R) + (mu_tgt - s * mu_src @ R)
    W = scale * R                               # [D_src, D_tgt]
    b_d = mu_tgt - mu_src @ W                   # [D_tgt]

    Y_hat = Xd @ W + b_d
    sse = float(((Yd - Y_hat) ** 2).sum().item())
    sst = float((Yc * Yc).sum().item())
    fit_mse = float(sse / max(Yd.numel(), 1))
    fit_r2 = float(1.0 - sse / sst) if sst > 0.0 else 0.0

    return {
        "S": W.T.to(dtype=torch.float32).contiguous(),      # [D_tgt, D_src]
        "b": b_d.to(dtype=torch.float32).contiguous(),      # [D_tgt]
        "R": R.detach().cpu(),                              # [D_src, D_tgt] fp64
        "scale": scale,
        "mu_src": mu_src.detach().cpu(),
        "mu_tgt": mu_tgt.detach().cpu(),
        "fit_r2": fit_r2,
        "fit_mse": fit_mse,
        "d_src": int(Xd.shape[1]),
        "d_tgt": int(Yd.shape[1]),
    }


def _sample_derangement_perms(n_eps: int, n_perm: int, seed: int) -> list[Tensor]:
    """Generate ``n_perm`` deterministic non-identity episode permutations."""
    if n_eps < 2:
        raise ValueError(f"Need n_eps >= 2 for permutation null calibration, got {n_eps}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    perms: list[Tensor] = []
    ident = torch.arange(n_eps, dtype=torch.long)
    for pi in range(n_perm):
        perm = torch.randperm(n_eps, generator=gen)
        if perm.equal(ident):
            perm = torch.roll(ident, shifts=(pi % (n_eps - 1)) + 1)
        perms.append(perm)
    return perms


@torch.no_grad()
def evaluate_procrustes_vs_ridge_stitch(
    model_a: nn.Module,
    model_b: nn.Module,
    task: Any,
    split_a: int,
    split_b: int,
    cal_length: int = 16,
    test_length: int = 64,
    n_cal: int = 256,
    n_test: int = 256,
    n_perm: int = 10,
    device: torch.device | str = "cuda",
    *,
    batch_size: int = 32,
    trivial_metric: float = 1.0,
    val_frac: float = 0.2,
    alphas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3),
    perm_seed: int = 15042,
) -> dict[str, Any]:
    """Bidirectional Ridge vs. Plato's Key Orthogonal Procrustes stitching with
    Gröger et al. (ICML 2026) ``n_perm`` episode-permutation null calibration.

    Calibrates both closed-form Ridge and Plato's Key Orthogonal Procrustes +
    uniform scale maps on ``n_cal`` episodes at ``cal_length`` (ZERO task labels
    or gradients) and evaluates on disjoint ``n_test`` episodes at ``test_length``
    in both directions (``a_to_b`` and ``b_to_a``), plus ``n_perm`` random
    episode-permutation null maps per method per direction.
    """
    if n_cal < 2 or n_test < 1 or batch_size < 1 or n_perm < 1:
        raise ValueError(
            f"Invalid parameters: n_cal={n_cal}, n_test={n_test}, batch_size={batch_size}, n_perm={n_perm}"
        )

    dev = torch.device(device)
    loss_kind = str(getattr(task, "loss_kind", getattr(model_a, "loss_kind", "mse")))
    task_id = task.name if hasattr(task, "name") else type(task).__name__

    _, second_a = _split_backbone_halves(model_a.backbone, split_a)
    _, second_b = _split_backbone_halves(model_b.backbone, split_b)
    n_layers_a = len(model_a.backbone.layers)
    n_layers_b = len(model_b.backbone.layers)
    steps_a = {0, split_a, n_layers_a}
    if _is_deep_soft_reg(model_a):
        steps_a |= {int(i) + 1 for i in model_a.tap_local_indices}
    steps_b = {0, split_b, n_layers_b}
    if _is_deep_soft_reg(model_b):
        steps_b |= {int(i) + 1 for i in model_b.tap_local_indices}

    was_train_a = model_a.training
    was_train_b = model_b.training
    model_a.eval()
    model_b.eval()

    try:
        # 1. Collect calibration hidden states on identical episodes
        cal_a_entry, cal_a_mid, cal_a_ro = [], [], []
        cal_b_entry, cal_b_mid, cal_b_ro = [], [], []
        T_cal: int | None = None

        n_cal_batches = max(1, math.ceil(n_cal / batch_size))
        for bi in range(n_cal_batches):
            cur_bs = min(batch_size, n_cal - bi * batch_size)
            if cur_bs <= 0:
                break
            seed = derive_seed(f"exp15a_stitch::{task_id}::cal::{cal_length}::{bi}")
            batch = task.sample(batch_size=cur_bs, length=cal_length, seed=seed)
            T_cal = int(batch.inputs.shape[1])
            batch_dev = TaskBatch(
                inputs=batch.inputs.to(dev),
                targets=batch.targets.to(dev),
                mask=batch.mask.to(dev),
                length=batch.length,
            )
            cap_a = _run_model_capture_layer_steps(model_a, batch_dev, steps_a)
            cap_b = _run_model_capture_layer_steps(model_b, batch_dev, steps_b)
            cal_a_entry.append(cap_a[0].cpu())
            cal_a_mid.append(cap_a[split_a].cpu())
            cal_a_ro.append(_model_readout_from_captured(model_a, cap_a, n_layers_a, T_cal).cpu())
            cal_b_entry.append(cap_b[0].cpu())
            cal_b_mid.append(cap_b[split_b].cpu())
            cal_b_ro.append(_model_readout_from_captured(model_b, cap_b, n_layers_b, T_cal).cpu())

        assert T_cal is not None
        Za_entry = torch.cat(cal_a_entry, dim=0)
        Za_mid = torch.cat(cal_a_mid, dim=0)
        Za_ro = torch.cat(cal_a_ro, dim=0)
        Zb_entry = torch.cat(cal_b_entry, dim=0)
        Zb_mid = torch.cat(cal_b_mid, dim=0)
        Zb_ro = torch.cat(cal_b_ro, dim=0)

        P_a = int(Za_entry.shape[1]) - T_cal
        P_b = int(Zb_entry.shape[1]) - T_cal
        same_prefix = (P_a == 0 and P_b == 0)
        prefix_a_mid = Za_mid[:1, :P_a, :].to(dev) if P_a > 0 else None
        prefix_b_mid = Zb_mid[:1, :P_b, :].to(dev) if P_b > 0 else None

        perms = _sample_derangement_perms(int(Za_mid.shape[0]), n_perm, seed=perm_seed)

        def _fit_all_for_direction(
            Z_src_ent: Tensor,
            Z_src_mid: Tensor,
            Z_dst_mid: Tensor,
            Z_dst_ro: Tensor,
        ) -> dict[str, Any]:
            src_mid = Z_src_mid if same_prefix else Z_src_mid[:, -T_cal:, :]
            src_ent = Z_src_ent if same_prefix else Z_src_ent[:, -T_cal:, :]
            dst_mid = Z_dst_mid if same_prefix else Z_dst_mid[:, -T_cal:, :]
            src_mid_data = Z_src_mid[:, -T_cal:, :]

            def _fit_ridge(s_t: Tensor, d_t: Tensor) -> dict[str, Any]:
                out = fit_closed_form_ridge_stitch(
                    s_t.to(dev), d_t.to(dev), val_frac=val_frac, alphas=alphas
                )
                return {
                    "S": out["S"].to(dev),
                    "b": out["b"].to(dev),
                    "best_alpha": float(out["best_alpha"]),
                    "val_hidden_r2": float(out["val_hidden_r2"]),
                    "val_hidden_mse": float(out["val_hidden_mse"]),
                }

            def _fit_proc(s_t: Tensor, d_t: Tensor) -> dict[str, Any]:
                out = fit_platos_key_procrustes_gauge(s_t.to(dev), d_t.to(dev))
                return {
                    "S": out["S"].to(dev),
                    "b": out["b"].to(dev),
                    "scale": float(out["scale"]),
                    "fit_r2": float(out["fit_r2"]),
                    "fit_mse": float(out["fit_mse"]),
                }

            ridge_dict: dict[str, Any] = {
                "stitched": _fit_ridge(src_mid, dst_mid),
                "bypass_first_half": _fit_ridge(src_ent, dst_mid),
                "bypass_second_half": _fit_ridge(src_mid_data, Z_dst_ro),
                "perms": [_fit_ridge(src_mid.index_select(0, p), dst_mid) for p in perms],
            }
            proc_dict: dict[str, Any] = {
                "stitched": _fit_proc(src_mid, dst_mid),
                "bypass_first_half": _fit_proc(src_ent, dst_mid),
                "bypass_second_half": _fit_proc(src_mid_data, Z_dst_ro),
                "perms": [_fit_proc(src_mid.index_select(0, p), dst_mid) for p in perms],
            }
            return {"ridge": ridge_dict, "procrustes": proc_dict}

        fits_ab = _fit_all_for_direction(Za_entry, Za_mid, Zb_mid, Zb_ro)
        fits_ba = _fit_all_for_direction(Zb_entry, Zb_mid, Za_mid, Za_ro)

        # 2. Evaluate on disjoint test episodes
        def _apply_second(
            h_src: Tensor,
            S_mat: Tensor,
            b_vec: Tensor,
            dst_second: nn.Module,
            dst_model: nn.Module,
            split_dst: int,
            dst_pfx: Tensor | None,
            T_data: int,
        ) -> Tensor:
            if same_prefix:
                h_mapped = F.linear(h_src.float(), S_mat, b_vec)
            else:
                h_data = F.linear(h_src[:, -T_data:, :].float(), S_mat, b_vec)
                if dst_pfx is not None:
                    h_mapped = torch.cat([dst_pfx.expand(h_data.shape[0], -1, -1), h_data], dim=1)
                else:
                    h_mapped = h_data
            h_ro = _run_second_half_and_readout(dst_second, dst_model, split_dst, h_mapped, T_data)
            return _decode_from_backbone_exit(dst_model, h_ro)

        def _init_acc() -> dict[str, Any]:
            return {
                "stitched": 0.0,
                "bypass_first_half": 0.0,
                "bypass_second_half": 0.0,
                "perms": [0.0 for _ in range(n_perm)],
            }

        acc_intact_a = 0.0
        acc_intact_b = 0.0
        acc = {
            "a_to_b": {"ridge": _init_acc(), "procrustes": _init_acc()},
            "b_to_a": {"ridge": _init_acc(), "procrustes": _init_acc()},
        }
        total_test = 0

        n_test_batches = max(1, math.ceil(n_test / batch_size))
        for bi in range(n_test_batches):
            cur_bs = min(batch_size, n_test - bi * batch_size)
            if cur_bs <= 0:
                break
            seed = derive_seed(f"exp15a_stitch::{task_id}::test::{test_length}::{bi}")
            batch = task.sample(batch_size=cur_bs, length=test_length, seed=seed)
            T_te = int(batch.inputs.shape[1])
            batch_dev = TaskBatch(
                inputs=batch.inputs.to(dev),
                targets=batch.targets.to(dev),
                mask=batch.mask.to(dev),
                length=batch.length,
            )

            cap_a = _run_model_capture_layer_steps(model_a, batch_dev, steps_a)
            cap_b = _run_model_capture_layer_steps(model_b, batch_dev, steps_b)

            preds_a = _decode_from_backbone_exit(
                model_a, _model_readout_from_captured(model_a, cap_a, n_layers_a, T_te)
            )
            preds_b = _decode_from_backbone_exit(
                model_b, _model_readout_from_captured(model_b, cap_b, n_layers_b, T_te)
            )
            acc_intact_a += _batch_task_error(preds_a, batch, loss_kind, task)[0]
            acc_intact_b += _batch_task_error(preds_b, batch, loss_kind, task)[0]

            for dir_key, cap_src, split_src, dst_sec, dst_mod, split_dst, dst_pfx, dir_fits in (
                ("a_to_b", cap_a, split_a, second_b, model_b, split_b, prefix_b_mid, fits_ab),
                ("b_to_a", cap_b, split_b, second_a, model_a, split_a, prefix_a_mid, fits_ba),
            ):
                for m_name in ("ridge", "procrustes"):
                    mf = dir_fits[m_name]
                    ma = acc[dir_key][m_name]

                    p_st = _apply_second(
                        cap_src[split_src], mf["stitched"]["S"], mf["stitched"]["b"],
                        dst_sec, dst_mod, split_dst, dst_pfx, T_te,
                    )
                    p_b1 = _apply_second(
                        cap_src[0], mf["bypass_first_half"]["S"], mf["bypass_first_half"]["b"],
                        dst_sec, dst_mod, split_dst, dst_pfx, T_te,
                    )
                    p_b2 = _decode_from_backbone_exit(
                        dst_mod,
                        F.linear(
                            cap_src[split_src][:, -T_te:, :].float(),
                            mf["bypass_second_half"]["S"],
                            mf["bypass_second_half"]["b"],
                        ),
                    )
                    ma["stitched"] += _batch_task_error(p_st, batch, loss_kind, task)[0]
                    ma["bypass_first_half"] += _batch_task_error(p_b1, batch, loss_kind, task)[0]
                    ma["bypass_second_half"] += _batch_task_error(p_b2, batch, loss_kind, task)[0]

                    for pi, pf in enumerate(mf["perms"]):
                        p_pm = _apply_second(
                            cap_src[split_src], pf["S"], pf["b"],
                            dst_sec, dst_mod, split_dst, dst_pfx, T_te,
                        )
                        ma["perms"][pi] += _batch_task_error(p_pm, batch, loss_kind, task)[0]

            total_test += cur_bs

        denom = float(max(total_test, 1))
        intact_a = acc_intact_a / denom
        intact_b = acc_intact_b / denom

        def _summarize_method(ma: dict[str, Any], mf: dict[str, Any], intact_dst: float) -> dict[str, Any]:
            st_m = ma["stitched"] / denom
            b1_m = ma["bypass_first_half"] / denom
            b2_m = ma["bypass_second_half"] / denom
            perm_ms = [v / denom for v in ma["perms"]]

            st_sum = _compute_stitch_summary_metrics(st_m, intact_dst, intact_a, intact_b, trivial_metric)
            b1_sum = _compute_stitch_summary_metrics(b1_m, intact_dst, intact_a, intact_b, trivial_metric)
            b2_sum = _compute_stitch_summary_metrics(b2_m, intact_dst, intact_a, intact_b, trivial_metric)
            perm_skills = [
                _compute_stitch_summary_metrics(pm, intact_dst, intact_a, intact_b, trivial_metric)["normalized_skill"]
                for pm in perm_ms
            ]

            perm_mean = float(sum(perm_ms) / len(perm_ms))
            perm_var = float(sum((x - perm_mean) ** 2 for x in perm_ms) / max(len(perm_ms) - 1, 1))
            perm_std = math.sqrt(max(perm_var, 0.0))
            # Positive z-score means stitched error is strictly lower (better) than permutation null
            z_score = float((perm_mean - st_m) / max(perm_std, 1e-9))

            sk_mean = float(sum(perm_skills) / len(perm_skills))
            sk_var = float(sum((x - sk_mean) ** 2 for x in perm_skills) / max(len(perm_skills) - 1, 1))
            sk_std = math.sqrt(max(sk_var, 0.0))
            sk_z = float((st_sum["normalized_skill"] - sk_mean) / max(sk_std, 1e-9))

            fit_meta: dict[str, float] = {}
            if "best_alpha" in mf["stitched"]:
                fit_meta["best_alpha"] = float(mf["stitched"]["best_alpha"])
                fit_meta["val_hidden_r2"] = float(mf["stitched"]["val_hidden_r2"])
                fit_meta["val_hidden_mse"] = float(mf["stitched"]["val_hidden_mse"])
            if "scale" in mf["stitched"]:
                fit_meta["scale"] = float(mf["stitched"]["scale"])
                fit_meta["fit_r2"] = float(mf["stitched"]["fit_r2"])
                fit_meta["fit_mse"] = float(mf["stitched"]["fit_mse"])

            return {
                "stitched": st_sum,
                "bypass_first_half": b1_sum,
                "bypass_second_half": b2_sum,
                "permutation_null": {
                    "n_perm": int(n_perm),
                    "metrics": perm_ms,
                    "mean": perm_mean,
                    "std": perm_std,
                    "z_score": z_score,
                    "skill_mean": sk_mean,
                    "skill_std": sk_std,
                    "skill_z_score": sk_z,
                },
                "fit": fit_meta,
            }

        def _summarize_dir(dir_key: str, dir_fits: dict[str, Any], intact_dst: float) -> dict[str, Any]:
            r_sum = _summarize_method(acc[dir_key]["ridge"], dir_fits["ridge"], intact_dst)
            p_sum = _summarize_method(acc[dir_key]["procrustes"], dir_fits["procrustes"], intact_dst)
            r_sk = r_sum["stitched"]["normalized_skill"]
            p_sk = p_sum["stitched"]["normalized_skill"]
            retention = float(p_sk / r_sk) if abs(r_sk) > 1e-9 else 0.0
            return {
                "ridge": r_sum,
                "procrustes": p_sum,
                "procrustes_vs_ridge_skill_retention": retention,
                "procrustes_vs_ridge_metric_ratio": float(
                    p_sum["stitched"]["metric"] / max(r_sum["stitched"]["metric"], 1e-12)
                ),
            }

        return {
            "task": task_id,
            "cal_length": int(cal_length),
            "test_length": int(test_length),
            "n_cal": int(Za_mid.shape[0]),
            "n_test": int(total_test),
            "n_perm": int(n_perm),
            "split_a": int(split_a),
            "split_b": int(split_b),
            "intact_a": float(intact_a),
            "intact_b": float(intact_b),
            "a_to_b": _summarize_dir("a_to_b", fits_ab, intact_b),
            "b_to_a": _summarize_dir("b_to_a", fits_ba, intact_a),
        }
    finally:
        if was_train_a:
            model_a.train()
        if was_train_b:
            model_b.train()


# ---------------------------------------------------------------------------
# Part 3: Lie-Trotter Sparse-Gated Contact Switch
# ---------------------------------------------------------------------------

class SparseGatedDomainSwiGLU(nn.Module):
    """Per-layer sparse-gated Domain SwiGLU contact switch:

    ``delta(h) = gate(h) * swiglu(h)`` where
    ``gate(h) = sigmoid(w_g^T RMSNorm(h) + b_g)`` with ``b_g`` initialized to
    ``-3.0`` (``gate ~= 0.0474`` at step 0 -> nearly pure attention!).
    """

    def __init__(
        self,
        hidden_dim: int,
        d_ff: int = 256,
        gate_init_bias: float = -3.0,
        rms_eps: float = 1e-6,
        down_init_std: float = 1e-3,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.d_ff = int(d_ff)
        self.gate_norm = RMSNorm(hidden_dim, eps=rms_eps)
        self.gate_linear = nn.Linear(hidden_dim, 1, bias=True)
        nn.init.zeros_(self.gate_linear.weight)
        nn.init.constant_(self.gate_linear.bias, float(gate_init_bias))

        self.mlp_norm = RMSNorm(hidden_dim, eps=rms_eps)
        self.gate_proj = nn.Linear(hidden_dim, d_ff, bias=False)
        self.up_proj = nn.Linear(hidden_dim, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, hidden_dim, bias=False)
        if down_init_std > 0.0:
            nn.init.normal_(self.down_proj.weight, mean=0.0, std=float(down_init_std))
        else:
            nn.init.zeros_(self.down_proj.weight)

    def forward(self, h_attn: Tensor) -> tuple[Tensor, Tensor]:
        hf = h_attn.float()
        g = torch.sigmoid(self.gate_linear(self.gate_norm(hf)))  # [B, T, 1]
        hn = self.mlp_norm(hf)
        mlp_out = self.down_proj(F.silu(self.gate_proj(hn)) * self.up_proj(hn)).float()
        return g * mlp_out, g


class LieTrotterContactSwitchModel(nn.Module):
    """Frozen Attn-Only crystal + per-layer sparse-gated Domain SwiGLU contact switches.

    At every layer: ``h = h_attn + gate(h_attn) * swiglu(h_attn)`` with
    ``gate_init_bias = -3.0`` and L1 gate sparsity penalty ``lambda_gate * gate.mean()``
    added cleanly to ``compute_loss(batch)``. Attention backbone receives strictly
    ``0`` gradients. Compatible with ``train_transfer`` and ``evaluate_lengths``.
    """

    def __init__(
        self,
        attn_only_backbone: nn.Module,
        input_dim: int,
        output_dim: int,
        loss_kind: str = "mse",
        d_ff: int = 256,
        lambda_gate: float = 0.02,
        gate_init_bias: float = -3.0,
        use_rms_matcher: bool = True,
        pre_readout_rmsnorm: bool = True,
        init_seed: int | None = None,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        if loss_kind not in ("bce", "mse", "ce_groups"):
            raise ValueError(f"Unknown loss_kind: {loss_kind!r}")
        if d_ff < 1:
            raise ValueError(f"d_ff must be >= 1, got {d_ff}")
        if lambda_gate < 0.0:
            raise ValueError(f"lambda_gate must be >= 0, got {lambda_gate}")

        self.backbone = attn_only_backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        if not hasattr(self.backbone, "sub_slice") or not hasattr(self.backbone, "layers"):
            raise TypeError(
                "attn_only_backbone must expose .layers and .sub_slice() "
                f"(got {type(self.backbone).__name__})"
            )

        self.hidden_dim = int(self.backbone.hidden_dim)
        self.n_layers = len(self.backbone.layers)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.loss_kind = str(loss_kind)
        self.d_ff = int(d_ff)
        self.lambda_gate = float(lambda_gate)
        self.gate_init_bias = float(gate_init_bias)
        self.pre_readout_rmsnorm = bool(pre_readout_rmsnorm)
        self.rms_eps = float(rms_eps)
        self.proj_dim = None
        self.proj_seed = 12345

        if init_seed is not None:
            torch.manual_seed(int(init_seed))

        self.input_enc = nn.Linear(self.input_dim, self.hidden_dim)
        self.stats_matcher: nn.Module | None = (
            ScalarRMSMatcher(init_rms=1.0, eps=self.rms_eps) if use_rms_matcher else None
        )
        self._layer_slices: list[nn.Module] = [
            self.backbone.sub_slice(i, i) for i in range(self.n_layers)
        ]
        self.contact_switches = nn.ModuleList(
            [
                SparseGatedDomainSwiGLU(
                    self.hidden_dim,
                    d_ff=self.d_ff,
                    gate_init_bias=self.gate_init_bias,
                    rms_eps=self.rms_eps,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.decoder = nn.Linear(self.hidden_dim, self.output_dim)

    def train(self, mode: bool = True) -> "LieTrotterContactSwitchModel":
        super().train(mode)
        self.backbone.eval()
        for sub in self._layer_slices:
            sub.eval()
        return self

    def switch_param_count(self) -> int:
        return sum(p.numel() for p in self.contact_switches.parameters())

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def frozen_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)

    def forward_backbone_with_switches(
        self,
        x_embed: Tensor,
        position_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run frozen attention layers interleaved with sparse-gated Domain SwiGLU switches.

        Returns ``(h_out [B, T, H], gates [n_layers, B, T])``.
        """
        h = x_embed.float()
        gates: list[Tensor] = []
        for layer_slice, switch in zip(self._layer_slices, self.contact_switches):
            h_attn = layer_slice(h, position_ids=position_ids).float()
            delta, g = switch(h_attn)
            h = h_attn + delta
            gates.append(g.squeeze(-1))  # [B, T]
        return h, torch.stack(gates, dim=0)  # [n_layers, B, T]

    def predict_with_gates(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        x = batch.inputs.float()
        h = self.input_enc(x).float()
        if self.stats_matcher is not None:
            h = self.stats_matcher(h)
        h, gates = self.forward_backbone_with_switches(h, position_ids=position_ids)
        if self.pre_readout_rmsnorm:
            h = _rms_norm_paramfree(h, eps=self.rms_eps)
        preds = self.decoder(h).float()
        return preds, gates

    def predict(self, batch: TaskBatch, position_ids: Tensor | None = None) -> Tensor:
        preds, _ = self.predict_with_gates(batch, position_ids=position_ids)
        return preds

    def compute_loss(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        preds, gates = self.predict_with_gates(batch, position_ids=position_ids)
        task_loss, metrics = _compute_loss_and_metric(
            preds, batch, self.loss_kind, return_per_pos=return_per_pos
        )
        mean_gate = gates.mean()
        total_loss = task_loss + (self.lambda_gate * mean_gate if self.lambda_gate > 0.0 else 0.0)
        metrics["task_loss"] = float(task_loss.detach().item())
        metrics["mean_gate"] = float(mean_gate.detach().item())
        return total_loss, metrics

    def forward(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        return self.compute_loss(batch, position_ids=position_ids, return_per_pos=return_per_pos)


@torch.no_grad()
def measure_contact_gate_selectivity(
    model: LieTrotterContactSwitchModel,
    task: Any,
    length: int = 64,
    n_episodes: int = 128,
    device: torch.device | str = "cuda",
    *,
    batch_size: int = 32,
    seed: int = 15142,
) -> dict[str, Any]:
    """Measure gate selectivity at discontinuity (wall-impact / stick-slip) vs smooth interior steps.

    Returns ``mean_gate_at_discontinuity``, ``mean_gate_smooth_interior``,
    ``contact_selectivity_ratio = mean_gate_at_discontinuity / mean_gate_smooth_interior``,
    and per-layer breakdown. On smooth tasks without ``discontinuity_mask`` (e.g. P2),
    reports ``mean_gate_overall`` and ``contact_selectivity_ratio = None``.
    """
    dev = torch.device(device)
    was_training = model.training
    model.eval()
    n_layers = model.n_layers
    has_latents = hasattr(task, "sample_with_latents") and callable(task.sample_with_latents)
    task_id = task.name if hasattr(task, "name") else type(task).__name__

    disc_sum = torch.zeros(n_layers, dtype=torch.float64)
    disc_cnt = 0
    smooth_sum = torch.zeros(n_layers, dtype=torch.float64)
    smooth_cnt = 0
    all_sum = torch.zeros(n_layers, dtype=torch.float64)
    all_cnt = 0

    try:
        n_batches = max(1, math.ceil(n_episodes / batch_size))
        for bi in range(n_batches):
            cur_bs = min(batch_size, n_episodes - bi * batch_size)
            if cur_bs <= 0:
                break
            b_seed = derive_seed(f"exp15a_gate_sel::{task_id}::{length}::{seed}::{bi}")
            if has_latents:
                batch, latents = task.sample_with_latents(cur_bs, length, b_seed)
                disc_mask = latents.get("discontinuity_mask", None)
            else:
                batch = task.sample(cur_bs, length, b_seed)
                disc_mask = None

            batch_dev = TaskBatch(
                inputs=batch.inputs.to(dev),
                targets=batch.targets.to(dev),
                mask=batch.mask.to(dev),
                length=batch.length,
            )
            _, gates = model.predict_with_gates(batch_dev)  # [n_layers, B, T]
            gates_cpu = gates.detach().cpu().double()

            # Select active query tokens (where batch.mask > 0, length L in paired layout 2L+1)
            mask_bool = batch.mask > 0  # [B, T]
            active_pos = torch.nonzero(mask_bool[0], as_tuple=False).squeeze(-1)  # [L]
            g_active = gates_cpu.index_select(2, active_pos)  # [n_layers, B, L]

            all_sum += g_active.sum(dim=(1, 2))
            all_cnt += int(cur_bs * active_pos.numel())

            if disc_mask is not None and disc_mask.shape == (cur_bs, active_pos.numel()):
                dm = disc_mask.bool()  # [B, L]
                sm = ~dm
                n_d = int(dm.sum().item())
                n_s = int(sm.sum().item())
                if n_d > 0:
                    disc_sum += g_active[:, dm].sum(dim=1)
                    disc_cnt += n_d
                if n_s > 0:
                    smooth_sum += g_active[:, sm].sum(dim=1)
                    smooth_cnt += n_s
    finally:
        if was_training:
            model.train()

    per_layer_overall = (all_sum / max(all_cnt, 1)).tolist()
    mean_gate_overall = float(sum(per_layer_overall) / max(len(per_layer_overall), 1))

    if disc_cnt > 0 and smooth_cnt > 0:
        per_layer_disc = (disc_sum / float(disc_cnt)).tolist()
        per_layer_smooth = (smooth_sum / float(smooth_cnt)).tolist()
        mean_disc = float(sum(per_layer_disc) / len(per_layer_disc))
        mean_smooth = float(sum(per_layer_smooth) / len(per_layer_smooth))
        ratio = float(mean_disc / max(mean_smooth, 1e-9))
        per_layer = [
            {
                "layer_idx": li,
                "mean_gate_discontinuity": float(per_layer_disc[li]),
                "mean_gate_smooth": float(per_layer_smooth[li]),
                "selectivity_ratio": float(per_layer_disc[li] / max(per_layer_smooth[li], 1e-9)),
            }
            for li in range(n_layers)
        ]
    else:
        mean_disc = None
        mean_smooth = None
        ratio = None
        per_layer = [
            {"layer_idx": li, "mean_gate_overall": float(per_layer_overall[li])}
            for li in range(n_layers)
        ]

    return {
        "task": task_id,
        "length": int(length),
        "n_episodes": int(n_episodes),
        "mean_gate_overall": mean_gate_overall,
        "mean_gate_at_discontinuity": mean_disc,
        "mean_gate_smooth_interior": mean_smooth,
        "contact_selectivity_ratio": ratio,
        "n_discontinuity_steps": int(disc_cnt),
        "n_smooth_steps": int(smooth_cnt),
        "per_layer": per_layer,
    }
