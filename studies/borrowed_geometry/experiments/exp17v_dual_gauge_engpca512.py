#!/usr/bin/env python3
"""Pillar 4 (Exp 17V v2): Confound-Free Within-Subspace (`engpca512`) End-to-End Dual-Gauge
Closed-Loop Flight Adjudication (`Qwen2.5-7B -> Llama-3.1-8B`, `CLQuad2DEnv`).

Fixes ALL SEVEN bugs/confounds audited in Exp 17J and Exp 17V v1:
  1. Eliminates the fatal independent-W_bus slot-symmetry confound: transports W_bus^A(z)
     END-TO-END into Llama via R_PK_in (or R_TT_in) inside O(512) -- ZERO independent W_bus^B!
  2. Fixes extract_midpoint_states_mode off-by-one layer skip: passes layer_in = int(lo)
     (captures output of layer lo - 1, exact input to layer lo!).
  3. Eliminates cross-tokenizer truncation & fractional-position noise: uses exact character
     word-end alignment `align_passages_across_tokenizers` on ALL 320 WikiText-2 passages
     (max_len=256, warmup_tokens=16 -> ~33,808 aligned pairs; split 0..255 train vs 256..319 test).
  4. Eliminates O(r) overfitting & in-sample evaluation: r_id = 512 with ~27k train pairs (~53x
     oversampling), strict train/test splits for BOTH English (0..255 / 256..319) and test tones
     (0..191 / 192..255), reporting held-out test_r2 on EVERY gauge!
  5. Both-sides subspace lock: constrains BOTH entry (W_bus^A in span(U_in_src)) AND exit
     (readout & src_ctrl.decoder in span(U_out_src_attn)), verified orth_leak < 1e-5!
  6. Evaluates BOTH scale_mode='ols' AND scale_mode='iso' on every output gauge, logs exact
     (s_ols, s_iso), and uses single-scalar RMS matching at entry (zero directional leak!).
  7. PCA strictly on post-warmup aligned train passages 0..255 (no BOS sink), exact
     torque_mse_post key, and prefix-restricted by_k rotation similarity + 20-draw Haar null!

Six Symmetry-Consistent Closed-Loop quad2d Arms (64 unseen shock episodes):
  - Arm 0: Self-Twin Sanity Check (Qwen -> Qwen with R_in = I_512, R_out = I_512)
  - Arm 1: R_PK(Attn-Only) End-to-End (R_PK_in -> Llama 0%-MLP -> R_PK_out_attn -> decoder^A)
  - Arm 2: R_PK(Intact)    End-to-End (R_PK_in -> Llama 0%-MLP -> R_PK_out_intact -> decoder^A)
  - Arm 3: Hybrid Kill-Switch (R_PK_in -> Llama 0%-MLP -> R_TT_out_locked -> decoder^A)
  - Arm 4: R_TT End-to-End (R_TT_in -> Llama 0%-MLP -> R_TT_out -> decoder^A)
  - Arm 5: Haar Random End-to-End in O(512) (n=5 draws)
  - Arm 6: RowShuffle(Llama) + R_TT End-to-End ceiling
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17j_zeroshot_robotics_teleport import (
    D_BUS,
    DEFAULT_CONTEXT_LEN,
    MODEL_SPECS,
    AffineGaugeLayer,
    BusCoupledControllerModel,
    SyntheticTestToneBusTask,
    TeleportedControllerModel,
    _collect_synthetic_probe_states,
    _load_backbone,
    _rms_norm,
)
from studies.borrowed_geometry.lib.backbones import evict_hf_model_cache
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import strip_non_json, sync_dir_to_s3
from studies.borrowed_geometry.lib.exp17b_von_neumann import load_wikitext_passages
from studies.borrowed_geometry.lib.exp17c_gauge_teleport import (
    calibrate_affine_for_fixed_rotation,
    extract_midpoint_states_mode,
    fit_exact_procrustes_gauge,
)
from studies.borrowed_geometry.lib.exp8_rosetta import align_passages_across_tokenizers
from studies.borrowed_geometry.lib.exp9_robotics import (
    CLQuad2DEnv,
    FrozenControllerWrapper,
    evaluate_closed_loop_controller,
    train_closed_loop_dagger,
)


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def compute_top_k_pca_basis(X: Tensor, k: int) -> tuple[Tensor, Tensor, float]:
    """Compute exact fp64 orthonormal top-k PCA basis ``U in R^{d x k}`` (``U^T U = I_k``)
    strictly from aligned post-warmup training states ``X [M, d]``.
    """
    Xd = X.reshape(-1, X.shape[-1]).double().cpu()
    mu = Xd.mean(dim=0)
    Xc = Xd - mu
    k_eff = min(int(k), int(Xc.shape[0]), int(Xc.shape[1]))
    _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    U = Vh[:k_eff, :].T.contiguous()
    var_tot = float(S.pow(2).sum().item())
    var_exp = float(S[:k_eff].pow(2).sum().item() / max(var_tot, 1e-12))
    return U, mu, var_exp


def subspace_energy_fraction(H: Tensor, U: Tensor) -> float:
    """Fraction of centered variance of ``H`` captured by orthonormal basis ``U [d, k]``."""
    X = H.reshape(-1, H.shape[-1]).double().cpu()
    Xc = X - X.mean(dim=0)
    Ud = U.double().cpu()
    proj = (Xc @ Ud) @ Ud.T
    return float(proj.pow(2).sum().item() / max(float(Xc.pow(2).sum().item()), 1e-12))


def eval_affine_r2(X_in: Tensor, Y_tgt: Tensor, S: Tensor, b: Tensor) -> float:
    """Exact fp64 held-out R^2 of ``X_in @ S^T + b`` predicting ``Y_tgt``."""
    Xd = X_in.reshape(-1, X_in.shape[-1]).double().cpu()
    Yd = Y_tgt.reshape(-1, Y_tgt.shape[-1]).double().cpu()
    pred = Xd @ S.double().cpu().T + b.double().cpu()
    sst = float((Yd - Yd.mean(dim=0)).pow(2).sum().item())
    sse = float((Yd - pred).pow(2).sum().item())
    return float(1.0 - sse / max(sst, 1e-12))


class SubspaceLockedBusControllerModel(nn.Module):
    """Both-sides subspace-locked source controller:
      - Entry ``W_bus`` lies strictly inside ``span(U_in)`` (leak < 1e-5)
      - Exit ``decoder`` reads strictly inside ``span(U_out)`` (leak < 1e-5):
        ``decoder_eff(h) = dec_sub(h @ U_out)``, materialized cleanly onto ``self.decoder``
        after training so ``TeleportedControllerModel`` and ``FrozenControllerWrapper``
        work natively with ZERO orthogonal-complement readout leakage!
    """

    def __init__(
        self,
        backbone: nn.Module,
        w_bus: nn.Linear,
        U_out: Tensor,
        input_dim: int,
        output_dim: int,
        *,
        bus_rms_weight: float = 0.02,
        seed: int = 42,
    ):
        super().__init__()
        torch.manual_seed(int(seed))
        self.backbone = backbone
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        self.w_bus = copy.deepcopy(w_bus)
        for p in self.w_bus.parameters():
            p.requires_grad_(False)

        d_bus = int(self.w_bus.in_features)
        d_model, k_out = int(U_out.shape[0]), int(U_out.shape[1])
        self.register_buffer("U_out", U_out.detach().to(dtype=torch.float32).contiguous())  # [d_model, k_out]
        self.obs_to_bus = nn.Linear(int(input_dim), d_bus, bias=True)
        self.input_enc = nn.Sequential(self.obs_to_bus, self.w_bus)
        self.pre_readout_rmsnorm = True
        self.dec_sub = nn.Linear(k_out, int(output_dim), bias=True)
        self.bus_rms_weight = float(bus_rms_weight)
        self._d_model = d_model
        self._out_dim = int(output_dim)

    def decoder(self, h: Tensor) -> Tensor:
        return self.dec_sub(h.float() @ self.U_out)

    def materialize_ambient_decoder(self) -> tuple[nn.Linear, float]:
        """Materialize exact ``nn.Linear(d_model, out_dim)`` strictly inside ``span(U_out)``."""
        lin = nn.Linear(self._d_model, self._out_dim, bias=True).to(self.U_out.device)
        with torch.no_grad():
            # dec_sub(h @ U_out) = h @ (U_out @ dec_sub.weight.T) + b -> weight = dec_sub.weight @ U_out.T
            W = self.dec_sub.weight @ self.U_out.T  # [out_dim, d_model]
            lin.weight.copy_(W)
            lin.bias.copy_(self.dec_sub.bias)
            # Verify strict row containment inside span(U_out)
            proj = (W @ self.U_out) @ self.U_out.T
            leak = float((W - proj).norm().item() / max(float(W.norm().item()), 1e-12))
        lin.eval()
        for p in lin.parameters():
            p.requires_grad_(False)
        assert leak < 1e-5, f"Decoder subspace containment violated: leak={leak}"
        return lin, leak

    def forward(self, batch: Any) -> tuple[Tensor, Tensor]:
        x = batch.inputs.float()
        z = self.obs_to_bus(x)
        h_in = self.w_bus(z)
        h = _rms_norm(self.backbone(h_in).float())
        preds = self.decoder(h).float()
        sq = (preds - batch.targets.float()).pow(2).mean(dim=-1)
        m = batch.mask.float()
        mse = (sq * m).sum() / m.sum().clamp_min(1.0)
        rms_pen = (z.pow(2).mean() - 1.0).pow(2)
        return mse + self.bus_rms_weight * rms_pen, preds


def train_both_sides_subspace_bus(
    backbone: nn.Module,
    U_in: Tensor,
    U_out: Tensor,
    *,
    steps: int = 1200,
    batch_size: int = 64,
    seq_len: int = DEFAULT_CONTEXT_LEN,
    lr: float = 3e-3,
    device: torch.device,
    seed: int = 17960,
    label: str = "model",
) -> tuple[nn.Linear, dict[str, float]]:
    """Train ``W_bus: R^32 -> span(U_in)`` with test-tone readout ALSO locked strictly
    inside ``span(U_out)`` (both-sides subspace containment verified < 1e-5!).
    """
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    d_model, k_in = int(U_in.shape[0]), int(U_in.shape[1])
    k_out = int(U_out.shape[1])
    Ui = U_in.to(device=device, dtype=torch.float32).contiguous()
    Uo = U_out.to(device=device, dtype=torch.float32).contiguous()

    task = SyntheticTestToneBusTask()
    torch.manual_seed(int(seed))
    w_sub = nn.Linear(D_BUS, k_in, bias=True).to(device)
    nn.init.orthogonal_(w_sub.weight)
    with torch.no_grad():
        w_sub.weight.mul_(0.5)
        w_sub.bias.zero_()
    read_sub = nn.Linear(k_out, task.output_dim, bias=True).to(device)

    opt = torch.optim.AdamW(list(w_sub.parameters()) + list(read_sub.parameters()), lr=float(lr), weight_decay=1e-3)
    t0 = time.time()
    last_mse = 0.0
    for step in range(1, int(steps) + 1):
        prog = float(step - 1) / float(max(steps - 1, 1))
        cur_lr = float(lr) * (0.05 + 0.475 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        batch = task.sample_batch(batch_size, seq_len, seed=int(seed) * 10000 + step)
        x, y, m = batch.inputs.to(device), batch.targets.to(device), batch.mask.to(device)
        opt.zero_grad(set_to_none=True)
        h_in = F.linear(w_sub(x), Ui)
        h = _rms_norm(backbone(h_in).float())
        pred = read_sub(h @ Uo)
        loss = (((pred - y).pow(2).mean(dim=-1)) * m).sum() / m.sum().clamp_min(1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(w_sub.parameters()) + list(read_sub.parameters()), 1.0)
        opt.step()
        last_mse = float(loss.item())

    w_bus = nn.Linear(D_BUS, d_model, bias=True).to(device)
    with torch.no_grad():
        w_bus.weight.copy_(Ui @ w_sub.weight)
        w_bus.bias.copy_(Ui @ w_sub.bias)
    w_bus.eval()
    for p in w_bus.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        eb = task.sample_batch(128, seq_len, seed=int(seed) + 999999)
        x_in = w_bus(eb.inputs.to(device))
        proj = (x_in @ Ui) @ Ui.T
        leak = float((x_in - proj).norm().item() / max(float(x_in.norm().item()), 1e-12))
        eh = _rms_norm(backbone(x_in).float())
        ep = read_sub(eh @ Uo)
        ey, em = eb.targets.to(device), eb.mask.to(device)
        eval_total = float((((ep - ey).pow(2).mean(dim=-1)) * em).sum() / em.sum().clamp_min(1.0))
        eval_c1a = float((((ep[:, :, :1] - ey[:, :, :1]).pow(2).squeeze(-1)) * em).sum() / em.sum().clamp_min(1.0))
        eval_c2a = float((((ep[:, :, 1:9] - ey[:, :, 1:9]).pow(2).mean(dim=-1)) * em).sum() / em.sum().clamp_min(1.0))

    assert leak < 1e-4, f"Bus entry subspace leak={leak} on {label}"
    meta = {
        "k_in": k_in, "k_out": k_out, "entry_orth_leak": leak,
        "train_final_mse": last_mse, "eval_total_mse": eval_total,
        "eval_c1a_mse": eval_c1a, "eval_c2a_mse": eval_c2a, "elapsed_sec": float(time.time() - t0),
    }
    print(f"[Exp17V-v2 Bus {label}] leak={leak:.2e} eval_total={eval_total:.4f} c1a={eval_c1a:.4f} c2a={eval_c2a:.4f}", flush=True)
    return w_bus, meta


def fit_o_k_procrustes_map(
    X_fit: Tensor,
    Y_fit: Tensor,
    U_x: Tensor,
    U_y: Tensor,
    *,
    X_test: Tensor | None = None,
    Y_test: Tensor | None = None,
) -> dict[str, Any]:
    """Fit exact fp64 Orthogonal Procrustes ``R_k in O(k)`` strictly inside ``(U_x, U_y)``,
    embedded as ``R_emb = U_x @ R_k @ U_y^T`` (zero orthogonal-complement energy!).
    Returns BOTH ``ols`` and ``iso`` calibrations plus held-out ``test_r2``.
    """
    Ux = U_x.double().cpu()
    Uy = U_y.double().cpu()
    Xf = X_fit.reshape(-1, Ux.shape[0]).double().cpu()
    Yf = Y_fit.reshape(-1, Uy.shape[0]).double().cpu()
    g_sub = fit_exact_procrustes_gauge(Xf @ Ux, Yf @ Uy, scale_mode="ols")
    R_k = g_sub["R"].double()  # [k, k] orthogonal
    R_emb = Ux @ R_k @ Uy.T    # [d_x, d_y]

    g_ols = calibrate_affine_for_fixed_rotation(R_emb, Xf, Yf, scale_mode="ols", clamp_nonneg_ols=False)
    g_iso = calibrate_affine_for_fixed_rotation(R_emb, Xf, Yf, scale_mode="iso", clamp_nonneg_ols=False)
    out: dict[str, Any] = {
        "R_k": R_k,
        "R_emb": R_emb,
        "subspace_fit_r2": float(g_sub["fit_r2"]),
        "ols": g_ols,
        "iso": g_iso,
        "s_ols": float(g_ols["scale"]),
        "s_iso": float(g_iso["scale"]),
    }
    if X_test is not None and Y_test is not None:
        out["test_r2_ols"] = eval_affine_r2(X_test, Y_test, g_ols["S"], g_ols["b"])
        out["test_r2_iso"] = eval_affine_r2(X_test, Y_test, g_iso["S"], g_iso["b"])
    return out


def calibrate_output_both_modes(
    R_emb: Tensor,
    H_tgt_tr: Tensor,
    H_src_tr: Tensor,
    H_tgt_te: Tensor,
    H_src_te: Tensor,
) -> dict[str, Any]:
    """Hold ``R_emb`` strictly frozen and compute BOTH ``ols`` (unclamped + clamped) and ``iso``
    calibrations on train tones, evaluated strictly on held-out test tones!
    """
    Ht_tr = H_tgt_tr.reshape(-1, H_tgt_tr.shape[-1]).double().cpu()
    Hs_tr = H_src_tr.reshape(-1, H_src_tr.shape[-1]).double().cpu()
    g_ols = calibrate_affine_for_fixed_rotation(R_emb, Ht_tr, Hs_tr, scale_mode="ols", clamp_nonneg_ols=True)
    g_iso = calibrate_affine_for_fixed_rotation(R_emb, Ht_tr, Hs_tr, scale_mode="iso", clamp_nonneg_ols=False)
    return {
        "ols": {
            "S": g_ols["S"], "b": g_ols["b"], "s": float(g_ols["scale"]),
            "tone_test_r2": eval_affine_r2(H_tgt_te, H_src_te, g_ols["S"], g_ols["b"]),
        },
        "iso": {
            "S": g_iso["S"], "b": g_iso["b"], "s": float(g_iso["scale"]),
            "tone_test_r2": eval_affine_r2(H_tgt_te, H_src_te, g_iso["S"], g_iso["b"]),
        },
    }


def make_rms_matched_entry_layer(
    R_in_emb: Tensor,
    X_src_ref: Tensor,
    target_rms: float,
    *,
    rms_mult: float = 1.0,
) -> tuple[AffineGaugeLayer, float]:
    """Pure orthogonal entry transport ``x_B = s_rms * (x_A - mu_A) @ R_in_emb`` where ONLY
    1 uniform scalar ``s_rms`` matches the target backbone's operating entry RMS (fixing the
    15x Qwen vs Llama entry RMS mismatch with ZERO directional leak!).
    """
    Xd = X_src_ref.reshape(-1, X_src_ref.shape[-1]).double().cpu()
    mu_a = Xd.mean(dim=0)
    XR = (Xd - mu_a) @ R_in_emb.double().cpu()
    cur_rms = float(XR.pow(2).mean().sqrt().item())
    s_rms = float(rms_mult) * float(target_rms) / max(cur_rms, 1e-8)
    S = (s_rms * R_in_emb.double().cpu().T).float().contiguous()  # [d_tgt, d_src]
    b = (-s_rms * (mu_a @ R_in_emb.double().cpu())).float().contiguous()
    return AffineGaugeLayer(S, b), float(s_rms)


def orth_rotation_similarity_by_k(
    R1: Tensor, R2: Tensor, k_list: Sequence[int] = (32, 64, 128, 256, 512), n_haar: int = 20, seed: int = 17999
) -> dict[str, Any]:
    """Prefix-restricted ``tr(R1[:,:k]^T R2[:,:k]) / k`` and empirical 20-draw Haar null z-score."""
    A = R1.double().cpu()
    B = R2.double().cpu()
    r = int(A.shape[1])
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    haar_qs: list[Tensor] = []
    for _ in range(int(n_haar)):
        G = torch.randn((r, r), generator=gen, dtype=torch.float64)
        U, _, Vh = torch.linalg.svd(G, full_matrices=False)
        haar_qs.append(U @ Vh)

    res: dict[str, Any] = {"r": r}
    for k in k_list:
        ke = min(int(k), r)
        if f"k{ke}" in res:
            continue
        obs = float((A[:, :ke] * B[:, :ke]).sum().item() / float(ke))
        nulls = [float((A[:, :ke] * Q[:, :ke]).sum().item() / float(ke)) for Q in haar_qs]
        nm = float(statistics.mean(nulls))
        ns = float(statistics.pstdev(nulls)) if len(nulls) > 1 else 1e-8
        res[f"k{ke}"] = {
            "trace_cos": obs,
            "haar_mean": nm,
            "haar_std": ns,
            "z_vs_haar": float((obs - nm) / max(ns, 1e-8)),
        }
    return res


@torch.no_grad()
def _collect_locked_target_states(
    target_bb: nn.Module,
    w_bus_src: nn.Linear,
    entry_layer: AffineGaugeLayer,
    *,
    n_tone: int,
    n_iso: int,
    seq_len: int = DEFAULT_CONTEXT_LEN,
    batch_size: int = 32,
    device: torch.device,
    seed: int = 17970,
) -> Tensor:
    """Propagate the EXACT source bus stream ``Z -> W_bus^A -> entry_layer -> target_bb``
    (ZERO independent W_bus^B!). Returns post-backbone RMSNorm'd states ``[N, T//2, d_tgt]``.
    """
    task = SyntheticTestToneBusTask()
    tb = task.sample_batch(n_tone, seq_len, seed=int(seed)).inputs
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 777)
    zb = torch.randn((n_iso, seq_len, D_BUS), generator=gen)
    Z = torch.cat([tb, zb], dim=0)

    hs: list[Tensor] = []
    target_bb.eval()
    w_bus_src.eval()
    entry_layer.eval()
    for s in range(0, Z.shape[0], int(batch_size)):
        z_c = Z[s : s + int(batch_size)].to(device)
        x_b = entry_layer(w_bus_src(z_c).float())
        h_b = _rms_norm(target_bb(x_b).float())
        hs.append(h_b[:, seq_len // 2 :, :].cpu())
    return torch.cat(hs, dim=0)


@torch.no_grad()
def _extract_aligned_english_pair(
    src_repo: str,
    src_lo: int,
    src_hi: int,
    src_bb: nn.Module,
    tgt_repo: str,
    tgt_lo: int,
    tgt_hi: int,
    tgt_bb: nn.Module,
    passages_raw: list[str],
    *,
    n_train_passages: int = 256,
    warmup_tokens: int = 16,
    max_len: int = 256,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool = False,
    d_src_dry: int = 48,
    d_tgt_dry: int = 64,
) -> dict[str, Tensor]:
    """Extract exact character word-end aligned English states across Qwen & Llama
    (Bug #2 fixed: layer_in = int(lo)! Bug #3 fixed: align_passages_across_tokenizers
    with max_len=256, warmup_tokens=16, split strictly 0..255 train vs 256..319 test!).
    """
    if dry:
        gen = torch.Generator(device="cpu").manual_seed(17101)
        # Construct exact orthogonal-twin synthetic English manifold so Arm 1 & Arm 3 are non-trivial!
        n_tr, n_te, T = 40, 12, 24
        k_lat = min(16, d_src_dry, d_tgt_dry)
        Us, _ = torch.linalg.qr(torch.randn(d_src_dry, k_lat, generator=gen))
        Ut, _ = torch.linalg.qr(torch.randn(d_tgt_dry, k_lat, generator=gen))
        R_lat, _ = torch.linalg.qr(torch.randn(k_lat, k_lat, generator=gen))

        def _make_split(n_p: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
            Z = torch.randn(n_p, T, k_lat, generator=gen)
            e_s = Z @ Us.T
            e_t = (Z @ R_lat) @ Ut.T
            oa_s = _rms_norm(src_bb(e_s.to(device)).float()).cpu()
            oa_t = _rms_norm(tgt_bb(e_t.to(device)).float()).cpu()
            Wm_s = torch.randn(d_src_dry, d_src_dry, generator=gen) / math.sqrt(d_src_dry)
            Wm_t = torch.randn(d_tgt_dry, d_tgt_dry, generator=gen) / math.sqrt(d_tgt_dry)
            oi_s = _rms_norm(oa_s + 0.8 * torch.tanh(e_s @ Wm_s))
            oi_t = _rms_norm(oa_t + 0.8 * torch.tanh(e_t @ Wm_t))
            return (
                e_s.reshape(-1, d_src_dry), e_t.reshape(-1, d_tgt_dry),
                oa_s.reshape(-1, d_src_dry), oa_t.reshape(-1, d_tgt_dry),
                oi_s.reshape(-1, d_src_dry), oi_t.reshape(-1, d_tgt_dry),
            )

        es_tr, et_tr, oas_tr, oat_tr, ois_tr, oit_tr = _make_split(n_tr)
        es_te, et_te, oas_te, oat_te, ois_te, oit_te = _make_split(n_te)
        return {
            "in_src_tr": es_tr, "in_tgt_tr": et_tr, "in_src_te": es_te, "in_tgt_te": et_te,
            "attn_src_tr": oas_tr, "attn_tgt_tr": oat_tr, "attn_src_te": oas_te, "attn_tgt_te": oat_te,
            "int_src_tr": ois_tr, "int_tgt_tr": oit_tr, "int_src_te": ois_te, "int_tgt_te": oit_te,
        }

    from transformers import AutoTokenizer

    p_dicts = [{"id": i, "text": s, "prompt": s} for i, s in enumerate(passages_raw)]
    tok_s = AutoTokenizer.from_pretrained(src_repo, use_fast=True)
    tok_t = AutoTokenizer.from_pretrained(tgt_repo, use_fast=True)
    idx_s_all, idx_t_all, _ = align_passages_across_tokenizers(
        tok_s, tok_t, p_dicts, warmup_tokens=int(warmup_tokens), max_len=int(max_len), min_aligned_per_passage=10,
    )
    n_pairs_tot = sum(len(x) for x in idx_s_all)
    print(f"[Exp17V-v2 Align] {len(p_dicts)} passages -> {n_pairs_tot:,} exact word-end aligned pairs!", flush=True)

    def _extract_one(repo: str, tok: Any, lo: int, hi: int, bb: nn.Module, idx_all: list[list[int]]) -> dict[str, Tensor]:
        # Bug #2 FIXED: pass layer_in = int(lo) so extract_midpoint_states_mode captures L == lo - 1!
        st = extract_midpoint_states_mode(
            repo, int(lo), int(hi), int(hi), p_dicts, tok,
            mlp_mode="intact", device=device, compute_dtype=compute_dtype,
            batch_size=16, max_len=int(max_len),
        )
        in_tr, in_te, attn_tr, attn_te, int_tr, int_te = [], [], [], [], [], []
        bb.eval()
        for pi, idxs in enumerate(idx_all):
            if not idxs:
                continue
            e_p = st["in"][pi].float().cpu()   # [T_p, d] exact entry to layer lo!
            m_p = _rms_norm(st["mid"][pi].float().cpu())  # [T_p, d] intact exit of layer hi!
            a_p = _rms_norm(bb(e_p.unsqueeze(0).to(device)).float()).squeeze(0).cpu()
            ii = torch.tensor(idxs, dtype=torch.long)
            if pi < int(n_train_passages):
                in_tr.append(e_p[ii])
                attn_tr.append(a_p[ii])
                int_tr.append(m_p[ii])
            else:
                in_te.append(e_p[ii])
                attn_te.append(a_p[ii])
                int_te.append(m_p[ii])
        del st
        _cleanup_cuda()
        return {
            "in_tr": torch.cat(in_tr, dim=0), "in_te": torch.cat(in_te, dim=0),
            "attn_tr": torch.cat(attn_tr, dim=0), "attn_te": torch.cat(attn_te, dim=0),
            "int_tr": torch.cat(int_tr, dim=0), "int_te": torch.cat(int_te, dim=0),
        }

    src_d = _extract_one(src_repo, tok_s, src_lo, src_hi, src_bb, idx_s_all)
    tgt_d = _extract_one(tgt_repo, tok_t, tgt_lo, tgt_hi, tgt_bb, idx_t_all)
    return {
        "in_src_tr": src_d["in_tr"], "in_tgt_tr": tgt_d["in_tr"],
        "in_src_te": src_d["in_te"], "in_tgt_te": tgt_d["in_te"],
        "attn_src_tr": src_d["attn_tr"], "attn_tgt_tr": tgt_d["attn_tr"],
        "attn_src_te": src_d["attn_te"], "attn_tgt_te": tgt_d["attn_te"],
        "int_src_tr": src_d["int_tr"], "int_tgt_tr": tgt_d["int_tr"],
        "int_src_te": src_d["int_te"], "int_tgt_te": tgt_d["int_te"],
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exp 17V v2: Confound-Free Within-Subspace (engpca512) End-to-End Dual-Gauge Flight Adjudication."
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--source", default="qwen25_7b", choices=["qwen25_7b"])
    p.add_argument("--target", default="llama31_8b", choices=["llama31_8b"])
    p.add_argument("--k-pca", type=int, default=512)
    p.add_argument("--bus-steps", type=int, default=1200)
    p.add_argument("--dagger-rounds", type=int, default=4)
    p.add_argument("--dagger-init-steps", type=int, default=1200)
    p.add_argument("--dagger-steps", type=int, default=400)
    p.add_argument("--n-eval-eps", type=int, default=64)
    p.add_argument("--n-rand-draws", type=int, default=5)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--no-evict", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    compute_dtype = (
        torch.float32
        if (args.dry or device.type == "cpu")
        else (torch.bfloat16 if args.dtype == "bfloat16" else torch.float16)
    )

    k_pca = 16 if args.dry else int(args.k_pca)
    bus_steps = 8 if args.dry else int(args.bus_steps)
    n_tone_tr, n_iso_tr = (8, 8) if args.dry else (96, 96)
    n_tone_te, n_iso_te = (4, 4) if args.dry else (32, 32)
    dag_rounds = 1 if args.dry else int(args.dagger_rounds)
    dag_init = 8 if args.dry else int(args.dagger_init_steps)
    dag_steps = 4 if args.dry else int(args.dagger_steps)
    n_roll = 4 if args.dry else 64
    n_eval = 4 if args.dry else int(args.n_eval_eps)
    n_rand = 2 if args.dry else int(args.n_rand_draws)

    src_spec = MODEL_SPECS[args.source]
    tgt_spec = MODEL_SPECS[args.target]
    passages_raw = [] if args.dry else load_wikitext_passages()

    # === 1. Load Both 0%-MLP Attention Slices & Extract Exact Word-End Aligned English States ===
    print(f"\n[Exp17V-v2] === STAGE 1: Aligned English Extraction (320 passages, k_pca={k_pca}) ===", flush=True)
    src_bb, d_src = _load_backbone(args.source, mode="pretrained", device=device, compute_dtype=compute_dtype, dry=args.dry, seed=args.seed)
    tgt_bb, d_tgt = _load_backbone(args.target, mode="pretrained", device=device, compute_dtype=compute_dtype, dry=args.dry, seed=args.seed + 1)

    eng = _extract_aligned_english_pair(
        src_spec["repo"], src_spec["slice"][0], src_spec["slice"][1], src_bb,
        tgt_spec["repo"], tgt_spec["slice"][0], tgt_spec["slice"][1], tgt_bb,
        passages_raw, device=device, compute_dtype=compute_dtype, dry=args.dry,
        d_src_dry=d_src, d_tgt_dry=d_tgt,
    )
    U_in_src, _, var_in_src = compute_top_k_pca_basis(eng["in_src_tr"], k_pca)
    U_out_src, _, var_out_src = compute_top_k_pca_basis(eng["attn_src_tr"], k_pca)
    U_in_tgt, _, var_in_tgt = compute_top_k_pca_basis(eng["in_tgt_tr"], k_pca)
    U_out_tgt, _, var_out_tgt = compute_top_k_pca_basis(eng["attn_tgt_tr"], k_pca)
    r_id = int(min(U_in_src.shape[1], U_out_src.shape[1], U_in_tgt.shape[1], U_out_tgt.shape[1]))
    U_in_src, U_out_src = U_in_src[:, :r_id], U_out_src[:, :r_id]
    U_in_tgt, U_out_tgt = U_in_tgt[:, :r_id], U_out_tgt[:, :r_id]
    print(
        f"[Exp17V-v2 PCA r={r_id}] train_pairs={eng['in_src_tr'].shape[0]:,} test_pairs={eng['in_src_te'].shape[0]:,} | "
        f"var_exp src(in/out)={var_in_src:.3f}/{var_out_src:.3f} tgt(in/out)={var_in_tgt:.3f}/{var_out_tgt:.3f}",
        flush=True,
    )

    # Fit English O(r_id) gauges strictly on train passages 0..255, evaluate on held-out 256..319!
    pk_in = fit_o_k_procrustes_map(eng["in_src_tr"], eng["in_tgt_tr"], U_in_src, U_in_tgt, X_test=eng["in_src_te"], Y_test=eng["in_tgt_te"])
    pk_out_attn = fit_o_k_procrustes_map(eng["attn_tgt_tr"], eng["attn_src_tr"], U_out_tgt, U_out_src, X_test=eng["attn_tgt_te"], Y_test=eng["attn_src_te"])
    pk_out_int = fit_o_k_procrustes_map(eng["int_tgt_tr"], eng["int_src_tr"], U_out_tgt, U_out_src, X_test=eng["int_tgt_te"], Y_test=eng["int_src_te"])
    print(
        f"[Exp17V-v2 English Held-Out test_r2 (ols/iso)] "
        f"R_PK_in={pk_in['test_r2_ols']:.4f}/{pk_in['test_r2_iso']:.4f} | "
        f"R_PK_out_attn={pk_out_attn['test_r2_ols']:.4f}/{pk_out_attn['test_r2_iso']:.4f} | "
        f"R_PK_out_intact={pk_out_int['test_r2_ols']:.4f}/{pk_out_int['test_r2_iso']:.4f}",
        flush=True,
    )

    # === 2. Source Controller: Both-Sides Subspace-Locked W_bus^A & decoder^A + quad2d DAgger ===
    print(f"\n[Exp17V-v2] === STAGE 2: Source {args.source} Both-Sides Subspace-Locked quad2d ===", flush=True)
    w_bus_src, bus_src_meta = train_both_sides_subspace_bus(
        src_bb, U_in_src, U_out_src, steps=bus_steps, device=device, seed=17960, label=f"{args.source}_r{r_id}",
    )
    X_src_tr, H_src_tr = _collect_synthetic_probe_states(src_bb, w_bus_src, n_tone=n_tone_tr, n_iso=n_iso_tr, device=device, seed=17970)
    X_src_te, H_src_te = _collect_synthetic_probe_states(src_bb, w_bus_src, n_tone=n_tone_te, n_iso=n_iso_te, device=device, seed=18970)
    src_out_energy = subspace_energy_fraction(H_src_te, U_out_src)

    env = CLQuad2DEnv()
    src_ctrl = SubspaceLockedBusControllerModel(
        src_bb, w_bus_src, U_out_src, input_dim=env.input_dim, output_dim=env.output_dim, seed=args.seed,
    ).to(device)
    train_closed_loop_dagger(
        src_ctrl, env, device=device, n_rounds=dag_rounds, init_steps=dag_init, dagger_steps=dag_steps,
        n_rollout_eps=n_roll, batch_size=4 if args.dry else 32, lr=2e-3, seed=args.seed + 100, verbose=True,
    )
    src_native_eval = evaluate_closed_loop_controller(
        FrozenControllerWrapper(src_ctrl, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
        env, n_episodes=n_eval, seed=17990,
    )
    src_dec_amb, dec_leak = src_ctrl.materialize_ambient_decoder()
    print(
        f"[Exp17V-v2 Source Native] rmse={src_native_eval['post_shock_rmse']:.4f} "
        f"crash={src_native_eval['crash_rate']:.3f} tq={src_native_eval['torque_mse_post']:.2f} "
        f"dec_leak={dec_leak:.2e} H_src_in_Uout={src_out_energy:.4f}",
        flush=True,
    )

    # === Arm 0: Self-Twin Sanity Check (Qwen -> Qwen with R_in = I_r, R_out = I_r) ===
    I_in_s = U_in_src.double() @ U_in_src.double().T
    I_out_s = U_out_src.double() @ U_out_src.double().T
    arm0_ctrl = TeleportedControllerModel(
        target_backbone=src_bb,
        input_enc=nn.Sequential(copy.deepcopy(src_ctrl.obs_to_bus), copy.deepcopy(w_bus_src), AffineGaugeLayer(I_in_s.T.float(), torch.zeros(d_src))),
        output_gauge=AffineGaugeLayer(I_out_s.T.float(), torch.zeros(d_src)),
        src_decoder=src_dec_amb,
    ).to(device)
    arm0_eval = evaluate_closed_loop_controller(
        FrozenControllerWrapper(arm0_ctrl, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
        env, n_episodes=n_eval, seed=17990,
    )
    print(f"  [Arm0 Self-Twin Qwen->Qwen] rmse={arm0_eval['post_shock_rmse']:.4f} (native={src_native_eval['post_shock_rmse']:.4f})", flush=True)
    del arm0_ctrl

    # === 3. Target Operating Entry RMS & End-to-End Test-Tone Reference (Arm 4) ===
    print(f"\n[Exp17V-v2] === STAGE 3: Target {args.target} End-to-End Symmetry-Locked Teleportation ===", flush=True)
    w_bus_tgt, bus_tgt_meta = train_both_sides_subspace_bus(
        tgt_bb, U_in_tgt, U_out_tgt, steps=bus_steps, device=device, seed=17961, label=f"{args.target}_r{r_id}",
    )
    X_tgt_tr, H_tgt_tr_indep = _collect_synthetic_probe_states(tgt_bb, w_bus_tgt, n_tone=n_tone_tr, n_iso=n_iso_tr, device=device, seed=17970)
    X_tgt_te, _ = _collect_synthetic_probe_states(tgt_bb, w_bus_tgt, n_tone=n_tone_te, n_iso=n_iso_te, device=device, seed=18970)
    target_entry_rms = float(X_tgt_tr.double().pow(2).mean().sqrt().item())

    # Fit end-to-end R_TT_in in O(r_id) from X_src_tr -> X_tgt_tr (Arm 4)
    tt_in = fit_o_k_procrustes_map(X_src_tr, X_tgt_tr, U_in_src, U_in_tgt, X_test=X_src_te, Y_test=X_tgt_te)
    entry_pk_layer, s_rms_pk = make_rms_matched_entry_layer(pk_in["R_emb"], X_src_tr, target_entry_rms, rms_mult=1.0)
    entry_tt_layer, s_rms_tt = make_rms_matched_entry_layer(tt_in["R_emb"], X_src_tr, target_entry_rms, rms_mult=1.0)

    # Propagate EXACT R_PK_in-locked inputs through Llama 0%-MLP (zero independent W_bus^B!)
    H_tgt_tr_pk_in = _collect_locked_target_states(tgt_bb, w_bus_src, entry_pk_layer.to(device), n_tone=n_tone_tr, n_iso=n_iso_tr, device=device, seed=17970)
    H_tgt_te_pk_in = _collect_locked_target_states(tgt_bb, w_bus_src, entry_pk_layer.to(device), n_tone=n_tone_te, n_iso=n_iso_te, device=device, seed=18970)

    # Propagate EXACT R_TT_in-locked inputs through Llama 0%-MLP (Arm 4)
    H_tgt_tr_tt_in = _collect_locked_target_states(tgt_bb, w_bus_src, entry_tt_layer.to(device), n_tone=n_tone_tr, n_iso=n_iso_tr, device=device, seed=17970)
    H_tgt_te_tt_in = _collect_locked_target_states(tgt_bb, w_bus_src, entry_tt_layer.to(device), n_tone=n_tone_te, n_iso=n_iso_te, device=device, seed=18970)

    # Fit Arm 3 output gauge (R_TT_out_locked given R_PK_in!) & Arm 4 output gauge (R_TT_out given R_TT_in)
    tt_out_locked = fit_o_k_procrustes_map(H_tgt_tr_pk_in, H_src_tr, U_out_tgt, U_out_src, X_test=H_tgt_te_pk_in, Y_test=H_src_te)
    tt_out_e2e = fit_o_k_procrustes_map(H_tgt_tr_tt_in, H_src_tr, U_out_tgt, U_out_src, X_test=H_tgt_te_tt_in, Y_test=H_src_te)

    # Calibrate Arm 1 (R_PK_out_attn), Arm 2 (R_PK_out_intact), Arm 3 (R_TT_out_locked), Arm 4 (R_TT_out_e2e)
    cals = {
        "arm1_R_PK_attn_e2e": (entry_pk_layer, calibrate_output_both_modes(pk_out_attn["R_emb"], H_tgt_tr_pk_in, H_src_tr, H_tgt_te_pk_in, H_src_te)),
        "arm2_R_PK_intact_e2e": (entry_pk_layer, calibrate_output_both_modes(pk_out_int["R_emb"], H_tgt_tr_pk_in, H_src_tr, H_tgt_te_pk_in, H_src_te)),
        "arm3_hybrid_R_PK_in_plus_R_TT_out": (entry_pk_layer, calibrate_output_both_modes(tt_out_locked["R_emb"], H_tgt_tr_pk_in, H_src_tr, H_tgt_te_pk_in, H_src_te)),
        "arm4_R_TT_e2e": (entry_tt_layer, calibrate_output_both_modes(tt_out_e2e["R_emb"], H_tgt_tr_tt_in, H_src_tr, H_tgt_te_tt_in, H_src_te)),
    }

    arms_eval: dict[str, Any] = {"arm0_self_twin": arm0_eval}
    for aname, (in_lyr, cal_pair) in cals.items():
        arms_eval[aname] = {}
        for smode in ("ols", "iso"):
            cd = cal_pair[smode]
            ctrl = TeleportedControllerModel(
                target_backbone=tgt_bb,
                input_enc=nn.Sequential(copy.deepcopy(src_ctrl.obs_to_bus), copy.deepcopy(w_bus_src), copy.deepcopy(in_lyr)),
                output_gauge=AffineGaugeLayer(cd["S"], cd["b"]),
                src_decoder=src_dec_amb,
            ).to(device)
            ev = evaluate_closed_loop_controller(
                FrozenControllerWrapper(ctrl, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                env, n_episodes=n_eval, seed=17990,
            )
            ev["scale_s"] = float(cd["s"])
            ev["tone_test_r2"] = float(cd["tone_test_r2"])
            arms_eval[aname][smode] = ev
            print(
                f"  [{aname:34s} | {smode}] rmse={ev['post_shock_rmse']:.4f} "
                f"crash={ev['crash_rate']:.3f} tq={ev['torque_mse_post']:.2f} "
                f"s={cd['s']:.3f} tone_test_r2={cd['tone_test_r2']:.4f}",
                flush=True,
            )
            del ctrl

    # Arm 5: Haar Random End-to-End in O(r_id) (n_rand draws, both ols & iso)
    haar_evs = {"ols": [], "iso": []}
    for di in range(n_rand):
        gen = torch.Generator(device="cpu").manual_seed(17980 + 131 * di)
        G_in = torch.randn((r_id, r_id), generator=gen, dtype=torch.float64)
        U1, _, V1 = torch.linalg.svd(G_in, full_matrices=False)
        R_in_r = U_in_src.double() @ (U1 @ V1) @ U_in_tgt.double().T
        in_r_lyr, _ = make_rms_matched_entry_layer(R_in_r, X_src_tr, target_entry_rms)
        H_tr_r = _collect_locked_target_states(tgt_bb, w_bus_src, in_r_lyr.to(device), n_tone=n_tone_tr, n_iso=n_iso_tr, device=device, seed=17970)
        H_te_r = _collect_locked_target_states(tgt_bb, w_bus_src, in_r_lyr.to(device), n_tone=n_tone_te, n_iso=n_iso_te, device=device, seed=18970)

        G_out = torch.randn((r_id, r_id), generator=gen, dtype=torch.float64)
        U2, _, V2 = torch.linalg.svd(G_out, full_matrices=False)
        R_out_r = U_out_tgt.double() @ (U2 @ V2) @ U_out_src.double().T
        cal_r = calibrate_output_both_modes(R_out_r, H_tr_r, H_src_tr, H_te_r, H_src_te)
        for smode in ("ols", "iso"):
            cd = cal_r[smode]
            ctrl_r = TeleportedControllerModel(
                target_backbone=tgt_bb,
                input_enc=nn.Sequential(copy.deepcopy(src_ctrl.obs_to_bus), copy.deepcopy(w_bus_src), copy.deepcopy(in_r_lyr)),
                output_gauge=AffineGaugeLayer(cd["S"], cd["b"]),
                src_decoder=src_dec_amb,
            ).to(device)
            ev_r = evaluate_closed_loop_controller(
                FrozenControllerWrapper(ctrl_r, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                env, n_episodes=n_eval, seed=17990,
            )
            haar_evs[smode].append(ev_r)
            del ctrl_r

    arm5_agg = {
        smode: {
            "n_draws": len(evs),
            "post_shock_rmse_mean": float(statistics.mean([e["post_shock_rmse"] for e in evs])),
            "post_shock_rmse_std": float(statistics.pstdev([e["post_shock_rmse"] for e in evs])) if len(evs) > 1 else 0.0,
            "crash_rate_mean": float(statistics.mean([e["crash_rate"] for e in evs])),
        }
        for smode, evs in haar_evs.items()
    }
    print(
        f"  [arm5_haar_rand_e2e | ols/iso] rmse={arm5_agg['ols']['post_shock_rmse_mean']:.4f} / {arm5_agg['iso']['post_shock_rmse_mean']:.4f}",
        flush=True,
    )

    # Arm 6: RowShuffle(Target) + R_TT End-to-End Null
    del tgt_bb
    _cleanup_cuda()
    rs_bb, _ = _load_backbone(args.target, mode="row_shuffle", device=device, compute_dtype=compute_dtype, dry=args.dry, seed=args.seed + 77)
    H_tr_rs = _collect_locked_target_states(rs_bb, w_bus_src, entry_tt_layer.to(device), n_tone=n_tone_tr, n_iso=n_iso_tr, device=device, seed=17970)
    H_te_rs = _collect_locked_target_states(rs_bb, w_bus_src, entry_tt_layer.to(device), n_tone=n_tone_te, n_iso=n_iso_te, device=device, seed=18970)
    tt_out_rs = fit_o_k_procrustes_map(H_tr_rs, H_src_tr, U_out_tgt, U_out_src, X_test=H_te_rs, Y_test=H_src_te)
    cal_rs = calibrate_output_both_modes(tt_out_rs["R_emb"], H_tr_rs, H_src_tr, H_te_rs, H_src_te)
    arm6_eval: dict[str, Any] = {}
    for smode in ("ols", "iso"):
        cd = cal_rs[smode]
        ctrl_rs = TeleportedControllerModel(
            target_backbone=rs_bb,
            input_enc=nn.Sequential(copy.deepcopy(src_ctrl.obs_to_bus), copy.deepcopy(w_bus_src), copy.deepcopy(entry_tt_layer)),
            output_gauge=AffineGaugeLayer(cd["S"], cd["b"]),
            src_decoder=src_dec_amb,
        ).to(device)
        ev_rs = evaluate_closed_loop_controller(
            FrozenControllerWrapper(ctrl_rs, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
            env, n_episodes=n_eval, seed=17990,
        )
        ev_rs["tone_test_r2"] = float(cd["tone_test_r2"])
        arm6_eval[smode] = ev_rs
        del ctrl_rs
    print(f"  [arm6_rowshuffle_tgt_e2e | ols/iso] rmse={arm6_eval['ols']['post_shock_rmse']:.4f} / {arm6_eval['iso']['post_shock_rmse']:.4f}", flush=True)
    del rs_bb, src_bb
    _cleanup_cuda()

    # Rotation similarity in O(r_id) with prefix by_k and 20-draw Haar null
    geom = {
        "r_id": r_id,
        "R_PK_out_attn_vs_R_TT_out_locked": orth_rotation_similarity_by_k(pk_out_attn["R_k"], tt_out_locked["R_k"]),
        "R_PK_out_intact_vs_R_TT_out_locked": orth_rotation_similarity_by_k(pk_out_int["R_k"], tt_out_locked["R_k"]),
        "R_PK_out_attn_vs_R_PK_out_intact": orth_rotation_similarity_by_k(pk_out_attn["R_k"], pk_out_int["R_k"]),
    }

    # Pre-registered Void Gate & Outcome classification
    void_checks = {
        "src_native_flies": (src_native_eval["post_shock_rmse"] <= 0.07 and src_native_eval["crash_rate"] == 0.0),
        "eng_test_r2_ok": (pk_in["test_r2_ols"] >= 0.30 and pk_out_attn["test_r2_ols"] >= 0.40),
        "arm0_self_twin_exact": (abs(arm0_eval["post_shock_rmse"] - src_native_eval["post_shock_rmse"]) <= 1e-3),
        "arm4_tt_e2e_flies": (min(arms_eval["arm4_R_TT_e2e"]["ols"]["post_shock_rmse"], arms_eval["arm4_R_TT_e2e"]["iso"]["post_shock_rmse"]) <= 0.18),
    }
    void_passed = all(void_checks.values())
    a1_best = min(arms_eval["arm1_R_PK_attn_e2e"]["ols"]["post_shock_rmse"], arms_eval["arm1_R_PK_attn_e2e"]["iso"]["post_shock_rmse"])
    a3_best = min(arms_eval["arm3_hybrid_R_PK_in_plus_R_TT_out"]["ols"]["post_shock_rmse"], arms_eval["arm3_hybrid_R_PK_in_plus_R_TT_out"]["iso"]["post_shock_rmse"])
    if not void_passed:
        verdict = "VOID"
    elif a1_best <= 0.18:
        verdict = "OUTCOME_A_SINGLE_UNIFIED_GAUGE"
    elif a3_best <= 0.18 and a1_best >= 0.50:
        verdict = "OUTCOME_B_OUTPUT_DUAL_GAUGE"
    elif a3_best >= 0.50 and a1_best >= 0.50:
        verdict = "OUTCOME_C_INPUT_DUAL_GAUGE"
    else:
        verdict = "PARTIAL_INTERMEDIATE"

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17v_v2_dual_gauge_engpca512_e2e",
        "verdict": verdict,
        "void_gate_passed": bool(void_passed),
        "void_checks": void_checks,
        "source": args.source,
        "target": args.target,
        "r_id": r_id,
        "n_aligned_train_pairs": int(eng["in_src_tr"].shape[0]),
        "n_aligned_test_pairs": int(eng["in_src_te"].shape[0]),
        "pca_var_explained": {
            "src_in": var_in_src, "src_out_attn": var_out_src,
            "tgt_in": var_in_tgt, "tgt_out_attn": var_out_tgt,
        },
        "english_heldout_r2": {
            "R_PK_in_ols": pk_in["test_r2_ols"], "R_PK_in_iso": pk_in["test_r2_iso"],
            "R_PK_out_attn_ols": pk_out_attn["test_r2_ols"], "R_PK_out_attn_iso": pk_out_attn["test_r2_iso"],
            "R_PK_out_intact_ols": pk_out_int["test_r2_ols"], "R_PK_out_intact_iso": pk_out_int["test_r2_iso"],
        },
        "entry_rms_scales": {"target_entry_rms": target_entry_rms, "s_rms_pk": s_rms_pk, "s_rms_tt": s_rms_tt},
        "subspace_containment": {
            "bus_src_entry_leak": bus_src_meta["entry_orth_leak"],
            "decoder_src_exit_leak": dec_leak,
            "H_src_tone_in_U_out_energy": src_out_energy,
        },
        "source_native_quad2d": src_native_eval,
        "arms_quad2d": arms_eval,
        "arm5_haar_rand_e2e": arm5_agg,
        "arm6_rowshuffle_tgt_e2e": arm6_eval,
        "subspace_geometry": geom,
        "elapsed_sec": float(time.time() - t0),
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"\n[Exp17V-v2] VERDICT={verdict} (void_passed={void_passed}) in {(time.time() - t0)/60:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
