#!/usr/bin/env python3
"""Exp 20A — Track A Ultimate Binary Adversarial Tribunal (`KS-4A-Clean` & `KS-4E`).

Directly executes the two decisive kill-tests identified by the 2026-12-30 adversarial audit:

  Part A (`ks4a_clean` — No-Fallback Analytical Target + Bounded-kappa GCPA):
    Re-runs `Real -> Constructed-4L v3` (`english_1000M`, `proteins_1000M`, `qwen25_7b`)
    with `include_l3_gd1_fallback=False` (removing the hardcoded L3 H6..H7 1-step GD slot
    that recomputed GD1 from raw shifted tokens) AND evaluates:
      (1) Pure rigid O(d) x R_+
      (2) Subspace rigid O(r64) x R_+
      (3) Strictly bounded-condition-number GCPA (kappa(W_T) <= 10.0 via spectral ratio
          truncation, with matched fixed-spectrum Haar null)
      (4) Unconstrained Ridge (diagnostic reference)
    against all 18 hard nulls (`rs_constructed_4l_v3`, `pythia_410m_step0`, `rs_progen2_lrg_L0_7`).

  Part B (`ks4e_shift_ctrl` — Matched Non-Pretrained Shift-Equivariant RoPE Control):
    Constructs two independent 0-pretraining backbones (`shift_rand_A`, `shift_rand_B`) matching
    `english_1000M` / `proteins_1000M` identically (`d=768, 12L, 12H, head_dim=64, 0% MLP, RoPE
    theta=10000, RMSNorm`, empirical Q/K/V/O weight RMS matched), equipped with exact 0-SGD lag-1
    Dirac shift heads in L0..split-1 and frozen norm-matched random RoPE attention heads in
    L_split..11 (disjoint weights, disjoint adapter init_seeds).
    Evaluates head-to-head on `C2` (and `C1a`):
      1. `english_1000M <-> proteins_1000M` (disjoint corpora, disjoint init_seeds)
      2. `shift_rand_A <-> shift_rand_B` (0-pretraining shift+random-RoPE, disjoint init_seeds)
      3. `shift_rand_A <-> english_1000M` and `shift_rand_A <-> proteins_1000M`
    If `shift_rand_A <-> shift_rand_B` matches `english_1000M <-> proteins_1000M` within 0.15 R^2
    under rigid O(d), then pretraining is NOT necessary beyond shift-equivariant reservoir linear
    identifiability (verdict = KILL_KS4E).
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp17l_thirdparty_protein_and_gauge import (
    fit_spectral_whitened_orth_gauge,
)
from studies.borrowed_geometry.experiments.exp17o_operator_identification import (
    eval_analytical_c1a,
    extract_neural_c1a_preds_and_jacobian,
    sample_anisotropic_c1a,
)
from studies.borrowed_geometry.experiments.exp18c_zero_shared_world_closure import (
    _sample_unified_stitch_batches,
    compute_byp2_supervised_probe_mse,
    compute_byp_lag1_mse,
    evaluate_rank_r_and_cross_task,
)
from studies.borrowed_geometry.experiments.exp19b_ks4_universality_closure import (
    _dseed,
    _load_ks4_node,
    _partial_r,
)
from studies.borrowed_geometry.lib.clean_adapter import (
    default_clean_schedule,
    fit_adapter_clean,
)
from studies.borrowed_geometry.lib.constructed_4l_v3 import (
    build_constructed_4l_v3_operator,
    build_rowshuffle_constructed_4l_v3_operator,
)
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    FeynmanV2Operator,
    _FeynmanAttnBlock,
    _rope_rotation_matrix,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    evaluate_airtight_stitch,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.geometry import (
    _batch_task_error,
    _decode_from_backbone_exit,
    _run_model_capture_layer_steps,
    _run_second_half_and_readout,
    _split_backbone_halves,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
    TaskBatch,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_shift_random_rope_control(
    *,
    d_model: int = 768,
    n_layers: int = 12,
    n_heads: int = 12,
    head_dim: int = 64,
    split_layer: int = 6,
    rope_theta: float = 10000.0,
    w_std: float | None = None,
    seed: int = 7701,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> FeynmanV2Operator:
    """Matched 0-pretraining shift-equivariant RoPE control:
      - Exact same (d_model, n_layers, n_heads, head_dim, 0% MLP, RoPE, RMSNorm) as English-1B / Proteins-1B.
      - Layers 0..split_layer-1: 2 exact 0-SGD Dirac lag-1 shift heads (P(t, t-1) > 0.99 via high-freq
        RoPE weighting) + (n_heads-2) norm-matched frozen random RoPE heads.
      - Layers split_layer..n_layers-1: all n_heads norm-matched frozen random RoPE attention heads (0 pretraining).
    """
    assert n_heads * head_dim == d_model
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    g_u = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    U, _ = torch.linalg.qr(torch.randn((d_model, d_model), generator=g_u, dtype=torch.float64))

    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / float(head_dim))
    )
    pw = inv_freq.pow(1.5)
    pw = pw / pw.mean().clamp_min(1e-12)
    P_pos = torch.diag(torch.cat([torch.sqrt(pw), torch.sqrt(pw)], dim=0))
    R_neg1 = _rope_rotation_matrix(-1.0, head_dim, float(rope_theta))
    ones_hd = torch.ones((head_dim,), dtype=torch.float64) / math.sqrt(float(head_dim))
    s_lag1 = 18.0
    eff_w_std = float(w_std) if w_std is not None else (1.0 / math.sqrt(float(d_model)))
    n_shift_heads = min(2, n_heads // 2)

    layers = nn.ModuleList()
    layer_thetas = [float(rope_theta)] * int(n_layers)
    with torch.no_grad():
        for li in range(int(n_layers)):
            use_bias = li < int(split_layer)
            blk = _FeynmanAttnBlock(d_model=d_model, n_heads=n_heads, head_dim=head_dim)
            if use_bias:
                blk.q_proj = nn.Linear(d_model, d_model, bias=True)
                blk.k_proj = nn.Linear(d_model, d_model, bias=True)
            # Norm-matched random initialization for all heads
            for p in (blk.q_proj.weight, blk.k_proj.weight, blk.v_proj.weight, blk.o_proj.weight):
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * eff_w_std)
            if use_bias:
                blk.q_proj.bias.zero_()
                blk.k_proj.bias.zero_()
                # Embed exact Dirac lag-1 shift heads into distinct orthogonal subspaces
                for hi in range(n_shift_heads):
                    r0, r1 = hi * head_dim, (hi + 1) * head_dim
                    blk.q_proj.weight[r0:r1, :].zero_()
                    blk.k_proj.weight[r0:r1, :].zero_()
                    blk.q_proj.bias[r0:r1].copy_((s_lag1 * (R_neg1 @ P_pos @ ones_hd)).float())
                    blk.k_proj.bias[r0:r1].copy_((s_lag1 * (P_pos @ ones_hd)).float())
                    s0, s1, s2 = (2 * hi) * head_dim, (2 * hi + 1) * head_dim, (2 * hi + 2) * head_dim
                    src_sl = U[:, s0:s1].float()
                    dst_sl = U[:, s1:s2].float()
                    blk.v_proj.weight[r0:r1, :].copy_(src_sl.T)
                    blk.o_proj.weight[:, r0:r1].copy_(0.5 * dst_sl)
            blk.norm1.weight.fill_(1.0)
            layers.append(blk)

    return FeynmanV2Operator(
        layers=layers,
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
        layer_rope_thetas=layer_thetas,
        compute_dtype=compute_dtype,
        mode=f"shift_rand_s{seed}",
        slot_basis=U,
        layer_write_slots=tuple((0,) for _ in range(int(n_layers))),
    )


def _truncate_map_to_kappa(S: Tensor, mu_src: Tensor, mu_dst: Tensor, kappa_max: float = 10.0) -> tuple[Tensor, Tensor, float, int]:
    """Strictly truncate S = U diag(sigma) V^T to keep only modes with sigma_i >= sigma_0 / kappa_max.
    Guarantees condition number kappa(S_trunc) <= kappa_max strictly without amplifying noise.
    """
    U, sv, Vt = torch.linalg.svd(S.double(), full_matrices=False)
    if sv.numel() == 0 or float(sv[0].item()) <= 1e-12:
        return S.float(), (mu_dst.double() - S.double() @ mu_src.double()).float(), 1.0, 0
    thresh = float(sv[0].item()) / float(kappa_max)
    keep = sv >= thresh
    r_kept = int(keep.sum().item())
    sv_k = sv[:r_kept]
    S_k = (U[:, :r_kept] * sv_k.unsqueeze(0)) @ Vt[:r_kept, :]
    b_k = mu_dst.double() - S_k @ mu_src.double()
    kappa_eff = float(sv_k[0].item() / max(float(sv_k[-1].item()), 1e-12)) if r_kept > 0 else 1.0
    return S_k.float(), b_k.float(), kappa_eff, r_kept


@torch.no_grad()
def _eval_bounded_gcpa_and_haar(
    *,
    model_a: LinearTransferModel,
    model_b: LinearTransferModel,
    split_a: int,
    split_b: int,
    task: Any,
    task_id: str,
    device: torch.device,
    cal_length: int,
    test_length: int,
    n_cal: int,
    n_test: int,
    batch_size: int,
    rank_cap: int = 64,
    kappa_max: float = 10.0,
    n_rand_draws: int = 10,
    seed: int = 20051,
) -> dict[str, Any]:
    """Evaluate BOTH unbounded GCPA (for reference) and STRICT bounded-kappa GCPA (kappa <= kappa_max)
    with matched bounded-spectrum fixed-Haar nulls on identical unified test batches.
    """
    dev = torch.device(device)
    loss_kind = str(getattr(task, "loss_kind", "mse"))
    _, sec_a = _split_backbone_halves(model_a.backbone, split_a)
    _, sec_b = _split_backbone_halves(model_b.backbone, split_b)

    def _collect(tag: str, length: int, n_tot: int):
        za, zb = [], []
        batches = _sample_unified_stitch_batches(task, task_id=task_id, tag=tag, length=length, n_tot=n_tot, batch_size=batch_size)
        for b in batches:
            b_dev = TaskBatch(b.inputs.to(dev), b.targets.to(dev), b.mask.to(dev), b.length)
            za.append(_run_model_capture_layer_steps(model_a, b_dev, {split_a})[split_a].cpu())
            zb.append(_run_model_capture_layer_steps(model_b, b_dev, {split_b})[split_b].cpu())
        return torch.cat(za, 0), torch.cat(zb, 0), batches

    Za_c, Zb_c, _ = _collect("cal", cal_length, n_cal)
    Za_t, Zb_t, te_batches = _collect("test", test_length, n_test)

    err0, cnt0 = 0.0, 0
    for b in te_batches:
        e, c = _batch_task_error(torch.zeros_like(b.targets), b, loss_kind, task)
        err0 += e
        cnt0 += c
    mse_zero = float(err0 / max(cnt0, 1))

    def _eval_map(Z_src: Tensor, S: Tensor, b_vec: Tensor, d_sec: nn.Module, d_mod: LinearTransferModel, sp_d: int) -> float:
        S_d, b_d = S.to(dev), b_vec.to(dev)
        err_s, cnt_s, off = 0.0, 0, 0
        for b in te_batches:
            bs = int(b.inputs.shape[0])
            T_d = int(b.inputs.shape[1])
            hs = Z_src[off : off + bs].to(dev)
            off += bs
            hm = F.linear(hs.float(), S_d, b_d)
            hro = _run_second_half_and_readout(d_sec, d_mod, sp_d, hm, T_d)
            pred = _decode_from_backbone_exit(d_mod, hro)
            e, c = _batch_task_error(pred, b, loss_kind, task)
            err_s += e
            cnt_s += c
        return float(err_s / max(cnt_s, 1))

    out: dict[str, Any] = {"mse_zero": mse_zero}
    for dkey, Zs_c, Zd_c, Zs_t, d_sec, d_mod, sp_d in (
        ("a_to_b", Za_c, Zb_c, Za_t, sec_b, model_b, split_b),
        ("b_to_a", Zb_c, Za_c, Zb_t, sec_a, model_a, split_a),
    ):
        mu_s = Zs_c.reshape(-1, Zs_c.shape[-1]).double().mean(dim=0)
        mu_d = Zd_c.reshape(-1, Zd_c.shape[-1]).double().mean(dim=0)
        g = fit_spectral_whitened_orth_gauge(Zs_c, Zd_c, rank_cap=rank_cap, n_rand_draws=n_rand_draws, seed=seed)

        S_bnd, b_bnd, kappa_eff, r_kept = _truncate_map_to_kappa(g["S"], mu_s, mu_d, kappa_max=kappa_max)
        st_mse = _eval_map(Zs_t, S_bnd, b_bnd, d_sec, d_mod, sp_d)
        r_mses = []
        for rd in g["rand_draws"]:
            Sr, br, _, _ = _truncate_map_to_kappa(rd["S"], mu_s, mu_d, kappa_max=kappa_max)
            r_mses.append(_eval_map(Zs_t, Sr, br, d_sec, d_mod, sp_d))
        rm = np.asarray(r_mses, dtype=np.float64)
        r_std = float(np.std(rm, ddof=1)) if len(rm) > 1 else 0.0
        z_haar = float((np.mean(rm) - st_mse) / r_std) if r_std > 1e-6 else None
        out[dkey] = {
            "rank_kept": int(r_kept),
            "kappa_W_T": float(kappa_eff),
            "kappa_cap": float(kappa_max),
            "stitched_mse": float(st_mse),
            "r2_task": float(1.0 - st_mse / max(mse_zero, 1e-12)),
            "fixed_haar_mean_mse": float(np.mean(rm)),
            "fixed_haar_min_mse": float(np.min(rm)),
            "z_vs_fixed_haar": z_haar,
            "beats_fixed_haar_min": bool(st_mse < float(np.min(rm))),
        }
    return out


def _eval_pair_strict(
    *,
    src_name: str,
    dst_name: str,
    mod_src: LinearTransferModel,
    mod_dst: LinearTransferModel,
    sp_src: int,
    sp_dst: int,
    task_obj: Any,
    task_name: str,
    byp_lag1_mse: float,
    seed: int,
    device: torch.device,
    dry: bool,
    kappa_max: float = 10.0,
) -> dict[str, Any]:
    cal_len = 8 if dry else 16
    test_len = 12 if dry else 64
    n_cal = 16 if dry else 128
    n_test = 16 if dry else 256
    n_perm = 5 if dry else 50
    bs = 8 if dry else 32
    ranks = (8, 16) if dry else (32, 64)
    primary_r = 16 if dry else 64
    task_id = getattr(task_obj, "name", task_name)
    unified_te = _sample_unified_stitch_batches(
        task_obj, task_id=task_id, tag="test", length=test_len, n_tot=n_test, batch_size=bs
    )
    st = evaluate_airtight_stitch(
        model_a=mod_src, model_b=mod_dst,
        task=task_obj, split_a=sp_src, split_b=sp_dst,
        cal_length=cal_len, test_length=test_len, n_cal=n_cal, n_test=n_test,
        n_perm=n_perm, device=device, batch_size=bs,
        perm_seed=_dseed("exp20a_perm", src_name, dst_name, task_name, seed),
    )
    rk = evaluate_rank_r_and_cross_task(
        model_a=mod_src, model_b=mod_dst,
        split_a=sp_src, split_b=sp_dst,
        task=task_obj, task_name=task_name, device=device,
        cal_length=cal_len, test_length=test_len, n_cal=n_cal, n_test=n_test,
        n_perm=n_perm, batch_size=bs,
        perm_seed=_dseed("exp20a_rk", src_name, dst_name, task_name, seed),
        ranks=ranks,
    )
    gcpa = _eval_bounded_gcpa_and_haar(
        model_a=mod_src, model_b=mod_dst,
        split_a=sp_src, split_b=sp_dst,
        task=task_obj, task_id=task_id, device=device,
        cal_length=cal_len, test_length=test_len, n_cal=n_cal, n_test=n_test,
        batch_size=bs, rank_cap=16 if dry else 64, kappa_max=kappa_max,
        n_rand_draws=5 if dry else 10, seed=_dseed("exp20a_gcpa", src_name, dst_name, task_name, seed),
    )
    byp2_sup = compute_byp2_supervised_probe_mse(
        mod_src, sp_src, task_obj,
        cal_seed=_dseed("exp20a_byp2_cal", src_name, task_name, seed),
        test_seed=_dseed("exp20a_byp2_te", src_name, task_name, seed),
        n_cal=n_cal, n_test=n_test, l_cal=cal_len, l_test=test_len,
        device=device, test_batches=unified_te,
    )

    ab = st["a_to_b"]
    od_p = ab["procrustes"]
    rd_g = ab["ridge"]
    or_p = rk["a_to_b"][f"O_r{primary_r}"]
    gc_p = gcpa["a_to_b"]

    min6 = min(
        float(od_p["byp1_mse"]), float(od_p["byp2_mse"]),
        float(rd_g["byp1_mse"]), float(rd_g["byp2_mse"]),
        float(byp2_sup["byp2_supervised_mse"]), float(byp_lag1_mse),
    )
    od_m = float(min6 - float(od_p["stitched_mse"]))
    or_m = float(min6 - float(or_p["stitched_mse"]))
    gc_m = float(min6 - float(gc_p["stitched_mse"]))
    rd_m = float(min6 - float(rd_g["stitched_mse"]))

    return {
        "src": src_name,
        "dst": dst_name,
        "task": task_name,
        "seed": int(seed),
        "min6Byp": float(min6),
        "byp1_P": float(od_p["byp1_mse"]),
        "byp2_P": float(od_p["byp2_mse"]),
        "byp2_sup": float(byp2_sup["byp2_supervised_mse"]),
        "byp_lag1": float(byp_lag1_mse),
        "O_d": {
            "mse": float(od_p["stitched_mse"]), "r2": float(od_p["r2_task"]),
            "perm_p": float(od_p["perm_p"]), "margin_min6": od_m,
            "pass": bool(od_m >= 0.05 and float(od_p["r2_task"]) >= 0.30 and float(od_p["perm_p"]) < 0.05),
        },
        "O_r": {
            "rank": primary_r, "mse": float(or_p["stitched_mse"]), "r2": float(or_p["r2_task"]),
            "perm_p": float(or_p["perm_p"]), "margin_min6": or_m,
            "pass": bool(or_m >= 0.05 and float(or_p["r2_task"]) >= 0.30 and float(or_p["perm_p"]) < 0.05),
        },
        "GCPA_k10": {
            **gc_p, "margin_min6": gc_m,
            "pass": bool(gc_m >= 0.05 and float(gc_p["r2_task"]) >= 0.30 and bool(gc_p["beats_fixed_haar_min"]) and float(gc_p["kappa_W_T"]) <= kappa_max + 1e-3),
        },
        "Ridge": {
            "mse": float(rd_g["stitched_mse"]), "r2": float(rd_g["r2_task"]),
            "perm_p": float(rd_g["perm_p"]), "margin_min6": rd_m,
            "pass": bool(rd_m >= 0.05 and float(rd_g["r2_task"]) >= 0.30 and float(rd_g["perm_p"]) < 0.05),
        },
    }


def run_part_ks4a_clean(
    out_dir: Path,
    *,
    ckpt_dir: Path,
    s3_ckpt_prefix: str,
    seeds: list[int],
    train_steps: int,
    batch_size: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    dry: bool,
) -> dict[str, Any]:
    print("\n================ [Exp 20A-1] KS-4A-Clean: No-Fallback v3 + Bounded-kappa(<=10) GCPA ================", flush=True)
    op_v3 = build_constructed_4l_v3_operator(
        d_model=64 if dry else 256, n_layers=4, n_heads=8, head_dim=8 if dry else 32,
        include_l3_gd1_fallback=False, compute_dtype=compute_dtype,
    ).to(device).eval()
    op_rs_v3 = build_rowshuffle_constructed_4l_v3_operator(
        d_model=64 if dry else 256, n_layers=4, n_heads=8, head_dim=8 if dry else 32,
        compute_dtype=compute_dtype,
    ).to(device).eval()

    tasks_map = {
        "c1a": InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1),
        "c2": InContextLDSTask(d=2 if dry else 4, rho=0.98),
    }

    # Verify standalone L0..3 vs L0..1 with include_l3_gd1_fallback=False
    v3_verify: dict[str, Any] = {"include_l3_gd1_fallback": False}
    for tk, tobj in tasks_map.items():
        cands = default_clean_schedule(base_steps=6 if dry else train_steps, base_seed=42, primary_lr=3e-3, alt_lrs=(1e-2, 1e-3))
        m_full, r_full = fit_adapter_clean(
            op_v3, tobj, device=device, candidates=cands, batch_size=4 if dry else batch_size,
            train_min_len=4, train_max_len=8 if dry else 16, eval_lengths=(12,) if dry else (16, 32, 64),
            val_samples_per_length=16 if dry else 256, test_samples_per_length=16 if dry else 512,
            val_tag=f"exp20a_v3f_{tk}_val", test_tag=f"exp20a_v3f_{tk}_te", dry=dry,
        )
        half01, _ = _split_backbone_halves(op_v3, 2)
        _, r_01 = fit_adapter_clean(
            half01, tobj, device=device, candidates=cands, batch_size=4 if dry else batch_size,
            train_min_len=4, train_max_len=8 if dry else 16, eval_lengths=(12,) if dry else (16, 32, 64),
            val_samples_per_length=16 if dry else 256, test_samples_per_length=16 if dry else 512,
            val_tag=f"exp20a_v3h_{tk}_val", test_tag=f"exp20a_v3h_{tk}_te", dry=dry,
        )
        lk = "12" if dry else "64"
        mse_01 = float(r_01["val_selected_test"][lk])
        mse_03 = float(r_full["val_selected_test"][lk])
        v3_verify[tk] = {"l0_1_mse": mse_01, "l0_3_mse": mse_03, "delta_mse": mse_03 - mse_01}
        if tk == "c1a":
            d_c1a = 4 if dry else 8
            n_len = 12 if dry else 32
            res_s = sample_anisotropic_c1a(8 if dry else 24, n_len, d=d_c1a, kappa=1.0, seed=20011)
            batch_j, xs_j, ys_j = res_s[0], res_s[1], res_s[2]
            _, j_rls = eval_analytical_c1a("rls_exact", xs_j, ys_j, alpha=0.08)
            _, j_nw = eval_analytical_c1a("nw_kernel", xs_j, ys_j, beta=1.0)
            _, j_gd1 = eval_analytical_c1a("gd_1step", xs_j, ys_j, eta=0.1)
            _, j_mod = extract_neural_c1a_preds_and_jacobian(m_full, batch_j, d=d_c1a, device=device)
            mask_t = np.tril(np.ones((n_len, n_len), dtype=bool), k=-1)
            mask_t[: min(8, n_len // 2), :] = False
            jm = j_mod.cpu().numpy()[:, mask_t]
            jr = j_rls.numpy()[:, mask_t]
            jn = j_nw.numpy()[:, mask_t]
            jg = j_gd1.numpy()[:, mask_t]
            v3_verify[tk]["r_rls"] = float(np.corrcoef(jm.ravel(), jr.ravel())[0, 1]) if np.std(jm) > 1e-9 else 0.0
            v3_verify[tk]["p_nw_given_gd1"] = _partial_r(jm, jn, jg)
            v3_verify[tk]["p_rls_given_gd1"] = _partial_r(jm, jr, jg)
            v3_verify[tk]["frac_neg_jac"] = float(np.mean(jm < 0.0))
        print(f"  [v3-NoFallback {tk}] L0..1={mse_01:.4f} -> L0..3={mse_03:.4f} (Δ={mse_03 - mse_01:+.4f})", flush=True)

    real_donors = ["english_1000M", "proteins_1000M", "qwen25_7b"]
    null_donors = ["rs_constructed_4l_v3", "pythia_410m_step0", "rs_progen2_lrg_L0_7"]
    slices: dict[str, nn.Module] = {"v3_nofb": op_v3, "rs_constructed_4l_v3": op_rs_v3}
    splits: dict[str, dict[str, Any]] = {
        "v3_nofb": {"split_local": 2, "n_layers": 4},
        "rs_constructed_4l_v3": {"split_local": 2, "n_layers": 4},
    }
    for nm in real_donors + ["pythia_410m_step0", "rs_progen2_lrg_L0_7"]:
        sl, sp = _load_ks4_node(nm, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix, compute_dtype=compute_dtype, device=device, dry=dry)
        slices[nm] = sl
        splits[nm] = sp

    byp_lag1: dict[str, float] = {}
    for tk, tobj in tasks_map.items():
        te_u = _sample_unified_stitch_batches(tobj, task_id=getattr(tobj, "name", tk), tag="test", length=12 if dry else 64, n_tot=16 if dry else 256, batch_size=8 if dry else 32)
        byp_lag1[tk] = float(compute_byp_lag1_mse(tobj, cal_seed=20021, test_seed=20022, n_cal=16 if dry else 128, n_test=16 if dry else 256, l_cal=8 if dry else 16, l_test=12 if dry else 64, test_batches=te_u)["byp_lag1_mse"])

    adapters: dict[tuple[str, str, int], LinearTransferModel] = {}
    parent_fits: dict[str, float] = {}
    lk = "12" if dry else "64"
    for tk, tobj in tasks_map.items():
        for nm, sl in slices.items():
            for sd in seeds:
                cands = default_clean_schedule(base_steps=6 if dry else train_steps, base_seed=int(sd), primary_lr=3e-3, alt_lrs=(1e-2, 1e-3))
                mod, rep = fit_adapter_clean(
                    sl, tobj, device=device, candidates=cands, batch_size=4 if dry else batch_size,
                    train_min_len=4, train_max_len=8 if dry else 16, eval_lengths=(12,) if dry else (16, 32, 64),
                    val_samples_per_length=16 if dry else 256, test_samples_per_length=16 if dry else 512,
                    val_tag=f"exp20a_{tk}_val", test_tag=f"exp20a_{tk}_te", dry=dry,
                )
                adapters[(nm, tk, int(sd))] = mod
                parent_fits[f"{nm}__{tk}__s{sd}"] = float(rep["val_selected_test"][lk])

    real_items: list[dict[str, Any]] = []
    null_items: list[dict[str, Any]] = []
    for tk, tobj in tasks_map.items():
        for sd in seeds:
            for src in real_donors:
                rec = _eval_pair_strict(
                    src_name=src, dst_name="v3_nofb",
                    mod_src=adapters[(src, tk, int(sd))], mod_dst=adapters[("v3_nofb", tk, int(sd))],
                    sp_src=int(splits[src]["split_local"]), sp_dst=2,
                    task_obj=tobj, task_name=tk, byp_lag1_mse=byp_lag1[tk], seed=int(sd), device=device, dry=dry, kappa_max=10.0,
                )
                real_items.append(rec)
                print(
                    f"  [KS4A-Clean {src:14s} -> v3_nofb | {tk} s={sd}] "
                    f"O(d)={rec['O_d']['margin_min6']:+.3f} (R2={rec['O_d']['r2']:+.3f}, pass={rec['O_d']['pass']}) | "
                    f"GCPA_k10={rec['GCPA_k10']['margin_min6']:+.3f} (k={rec['GCPA_k10']['kappa_W_T']:.1f}, pass={rec['GCPA_k10']['pass']})",
                    flush=True,
                )
            for nd in null_donors:
                rec = _eval_pair_strict(
                    src_name=nd, dst_name="v3_nofb",
                    mod_src=adapters[(nd, tk, int(sd))], mod_dst=adapters[("v3_nofb", tk, int(sd))],
                    sp_src=int(splits[nd]["split_local"]), sp_dst=2,
                    task_obj=tobj, task_name=tk, byp_lag1_mse=byp_lag1[tk], seed=int(sd), device=device, dry=dry, kappa_max=10.0,
                )
                null_items.append(rec)

    p_od = sum(1 for r in real_items if r["O_d"]["pass"])
    p_gc = sum(1 for r in real_items if r["GCPA_k10"]["pass"])
    fp_od = sum(1 for r in null_items if r["O_d"]["pass"])
    fp_gc = sum(1 for r in null_items if r["GCPA_k10"]["pass"])
    fp_rd = sum(1 for r in null_items if r["Ridge"]["pass"])
    # Require non-trivial survival on rigid O(d) across >=2 disjoint worlds (e.g. English + Proteins) with 0 null FPs
    eng_p = sum(1 for r in real_items if r["src"] == "english_1000M" and r["O_d"]["pass"])
    pro_p = sum(1 for r in real_items if r["src"] == "proteins_1000M" and r["O_d"]["pass"])
    verdict = "PASS_KS4A_CLEAN" if (fp_od == 0 and fp_gc == 0 and eng_p >= 2 and pro_p >= 2) else "KILL_KS4A_CLEAN"

    out = {
        "schema_version": SCHEMA_VERSION,
        "part": "KS-4A-Clean",
        "verdict": verdict,
        "v3_verify": v3_verify,
        "n_real": len(real_items),
        "real_pass_O_d": p_od,
        "real_pass_GCPA_k10": p_gc,
        "english_pass_O_d": eng_p,
        "proteins_pass_O_d": pro_p,
        "n_nulls": len(null_items),
        "null_fp_O_d": fp_od,
        "null_fp_GCPA_k10": fp_gc,
        "null_fp_Ridge": fp_rd,
        "parent_fits": parent_fits,
        "real_items": real_items,
        "null_items": null_items,
    }
    atomic_write_json(out_dir / "part1_ks4a_clean.json", strip_non_json(out))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    print(f"  [KS-4A-Clean VERDICT] {verdict} | real O(d)={p_od}/{len(real_items)} (Eng={eng_p}/6, Pro={pro_p}/6) GCPA_k10={p_gc}/{len(real_items)} | null FP O(d)={fp_od} GCPA_k10={fp_gc} Ridge={fp_rd}", flush=True)
    del adapters, slices
    _cleanup()
    return out


def run_part_ks4e_shift_ctrl(
    out_dir: Path,
    *,
    ckpt_dir: Path,
    s3_ckpt_prefix: str,
    train_steps: int,
    batch_size: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    dry: bool,
) -> dict[str, Any]:
    print("\n================ [Exp 20A-2] KS-4E: Matched 0-Pretraining Shift+Random-RoPE Control vs English<->Proteins ================", flush=True)
    sl_e, sp_e = _load_ks4_node("english_1000M", ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix, compute_dtype=compute_dtype, device=device, dry=dry)
    sl_p, sp_p = _load_ks4_node("proteins_1000M", ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix, compute_dtype=compute_dtype, device=device, dry=dry)

    # Match architecture & weight RMS identically to english_1000M / proteins_1000M
    d_m = int(sl_e.hidden_size)
    n_l = int(sl_e.n_layers)
    hd = int(sl_e.head_dim)
    n_h = d_m // hd
    rope_theta = float(getattr(sl_e, "rope_theta", 10000.0))
    sp_ctrl = int(sp_e["split_local"])
    w_rms_vals = []
    for lyr in sl_e.layers:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj = getattr(lyr, attr, None)
            if proj is not None and hasattr(proj, "weight"):
                w_rms_vals.append(float(proj.weight.detach().float().pow(2).mean().sqrt().item()))
    w_std_matched = float(np.mean(w_rms_vals)) if w_rms_vals else (1.0 / math.sqrt(float(d_m)))
    ctrl_arch = {
        "d_model": d_m, "n_layers": n_l, "n_heads": n_h, "head_dim": hd,
        "rope_theta": rope_theta, "split_layer": sp_ctrl, "w_std_matched": w_std_matched,
    }
    print(f"  [KS4E] Matched ctrl arch to english_1000M: {ctrl_arch}", flush=True)

    sl_ca = build_shift_random_rope_control(
        d_model=d_m, n_layers=n_l, n_heads=n_h, head_dim=hd, split_layer=sp_ctrl,
        rope_theta=rope_theta, w_std=w_std_matched, seed=7701, compute_dtype=compute_dtype,
    ).to(device).eval()
    sl_cb = build_shift_random_rope_control(
        d_model=d_m, n_layers=n_l, n_heads=n_h, head_dim=hd, split_layer=sp_ctrl,
        rope_theta=rope_theta, w_std=w_std_matched, seed=7702, compute_dtype=compute_dtype,
    ).to(device).eval()

    slices = {"english_1000M": sl_e, "proteins_1000M": sl_p, "shift_rand_A": sl_ca, "shift_rand_B": sl_cb}
    splits = {
        "english_1000M": int(sp_e["split_local"]),
        "proteins_1000M": int(sp_p["split_local"]),
        "shift_rand_A": sp_ctrl,
        "shift_rand_B": sp_ctrl,
    }

    tasks_map = {
        "c2": InContextLDSTask(d=2 if dry else 4, rho=0.98),
        "c1a": InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1),
    }
    seeds = [42, 101] if dry else [42, 101, 202]
    disjoint_pairs = [(42, 101), (101, 42)] if dry else [(42, 101), (101, 202), (202, 42)]

    byp_lag1: dict[str, float] = {}
    for tk, tobj in tasks_map.items():
        te_u = _sample_unified_stitch_batches(tobj, task_id=getattr(tobj, "name", tk), tag="test", length=12 if dry else 64, n_tot=16 if dry else 256, batch_size=8 if dry else 32)
        byp_lag1[tk] = float(compute_byp_lag1_mse(tobj, cal_seed=20061, test_seed=20062, n_cal=16 if dry else 128, n_test=16 if dry else 256, l_cal=8 if dry else 16, l_test=12 if dry else 64, test_batches=te_u)["byp_lag1_mse"])

    adapters: dict[tuple[str, str, int], LinearTransferModel] = {}
    parent_fits: dict[str, float] = {}
    lk = "12" if dry else "64"
    for tk, tobj in tasks_map.items():
        for nm, sl in slices.items():
            for sd in seeds:
                cands = default_clean_schedule(base_steps=6 if dry else train_steps, base_seed=int(sd), primary_lr=3e-3, alt_lrs=(1e-2, 1e-3))
                mod, rep = fit_adapter_clean(
                    sl, tobj, device=device, candidates=cands, batch_size=4 if dry else batch_size,
                    train_min_len=4, train_max_len=8 if dry else 16, eval_lengths=(12,) if dry else (16, 32, 64),
                    val_samples_per_length=16 if dry else 256, test_samples_per_length=16 if dry else 512,
                    val_tag=f"exp20a_e_{tk}_val", test_tag=f"exp20a_e_{tk}_te", dry=dry,
                )
                adapters[(nm, tk, int(sd))] = mod
                parent_fits[f"{nm}__{tk}__s{sd}"] = float(rep["val_selected_test"][lk])
                print(f"  [KS4E Parent {nm:15s} {tk} s={sd}] test_mse(L={lk})={parent_fits[f'{nm}__{tk}__s{sd}']:.4f}", flush=True)

    pair_groups = {
        "pretrained_eng_pro": [("english_1000M", "proteins_1000M"), ("proteins_1000M", "english_1000M")],
        "ctrl_shift_A_B": [("shift_rand_A", "shift_rand_B"), ("shift_rand_B", "shift_rand_A")],
        "cross_ctrl_eng": [("shift_rand_A", "english_1000M"), ("english_1000M", "shift_rand_A")],
        "cross_ctrl_pro": [("shift_rand_A", "proteins_1000M"), ("proteins_1000M", "shift_rand_A")],
    }
    results_by_group: dict[str, list[dict[str, Any]]] = {g: [] for g in pair_groups}
    for tk, tobj in tasks_map.items():
        for gname, dirs in pair_groups.items():
            for src, dst in dirs:
                for sd_s, sd_d in disjoint_pairs:
                    rec = _eval_pair_strict(
                        src_name=src, dst_name=dst,
                        mod_src=adapters[(src, tk, sd_s)], mod_dst=adapters[(dst, tk, sd_d)],
                        sp_src=splits[src], sp_dst=splits[dst],
                        task_obj=tobj, task_name=tk, byp_lag1_mse=byp_lag1[tk],
                        seed=sd_s * 1000 + sd_d, device=device, dry=dry, kappa_max=10.0,
                    )
                    rec["seed_src"] = sd_s
                    rec["seed_dst"] = sd_d
                    results_by_group[gname].append(rec)
                    print(
                        f"  [KS4E {gname:18s} | {src:14s}->{dst:14s} | {tk} ({sd_s},{sd_d})] "
                        f"O(d) R2={rec['O_d']['r2']:+.3f} m6={rec['O_d']['margin_min6']:+.3f} pass={rec['O_d']['pass']} | "
                        f"GCPA_k10 R2={rec['GCPA_k10']['r2_task']:+.3f} pass={rec['GCPA_k10']['pass']}",
                        flush=True,
                    )

    # Pre-registered binary verdict on C2 rigid O(d):
    pre_c2 = [r for r in results_by_group["pretrained_eng_pro"] if r["task"] == "c2"]
    ctl_c2 = [r for r in results_by_group["ctrl_shift_A_B"] if r["task"] == "c2"]
    pre_od_pass = sum(1 for r in pre_c2 if r["O_d"]["pass"])
    ctl_od_pass = sum(1 for r in ctl_c2 if r["O_d"]["pass"])
    pre_r2_mean = float(np.mean([r["O_d"]["r2"] for r in pre_c2]))
    ctl_r2_mean = float(np.mean([r["O_d"]["r2"] for r in ctl_c2]))
    delta_r2 = pre_r2_mean - ctl_r2_mean
    verdict = "PASS_KS4E" if (pre_od_pass == len(pre_c2) and delta_r2 >= 0.15 and ctl_od_pass == 0) else (
        "PARTIAL_KS4E" if (pre_od_pass > ctl_od_pass and delta_r2 >= 0.15) else "KILL_KS4E"
    )

    out = {
        "schema_version": SCHEMA_VERSION,
        "part": "KS-4E",
        "verdict": verdict,
        "ctrl_arch": ctrl_arch,
        "c2_summary": {
            "pretrained_eng_pro_O_d_pass": f"{pre_od_pass}/{len(pre_c2)}",
            "pretrained_eng_pro_O_d_mean_r2": pre_r2_mean,
            "ctrl_shift_A_B_O_d_pass": f"{ctl_od_pass}/{len(ctl_c2)}",
            "ctrl_shift_A_B_O_d_mean_r2": ctl_r2_mean,
            "delta_r2_pretrained_minus_ctrl": delta_r2,
        },
        "parent_fits": parent_fits,
        "results_by_group": results_by_group,
    }
    atomic_write_json(out_dir / "part2_ks4e_shift_ctrl.json", strip_non_json(out))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    print(
        f"  [KS-4E VERDICT] {verdict} | C2 Pretrained Eng<->Pro O(d)={pre_od_pass}/{len(pre_c2)} (R2={pre_r2_mean:+.3f}) "
        f"vs 0-Pretrain Shift+RandRoPE={ctl_od_pass}/{len(ctl_c2)} (R2={ctl_r2_mean:+.3f}, ΔR2={delta_r2:+.3f})",
        flush=True,
    )
    del adapters, slices
    _cleanup()
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exp 20A — Track A Binary Adversarial Tribunal (KS-4A-Clean + KS-4E)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ckpt-dir", type=Path, default=Path("/tmp/exp20a_ckpts"))
    p.add_argument("--s3-ckpt-prefix", type=str, default="s3://pg-lineage-769063704696/results")
    p.add_argument("--parts", type=str, default="ks4a_clean,ks4e_shift_ctrl")
    p.add_argument("--seeds", type=str, default="42,101,202")
    p.add_argument("--train-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--dry", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = _resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device, bool(args.dry))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    parts = [s.strip().lower() for s in args.parts.split(",") if s.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.dry:
        seeds = seeds[:1]

    summary: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "experiment": "exp20a_track_a_tribunal", "dry": bool(args.dry)}
    if "ks4a_clean" in parts:
        summary["ks4a_clean"] = run_part_ks4a_clean(
            args.out_dir, ckpt_dir=args.ckpt_dir, s3_ckpt_prefix=args.s3_ckpt_prefix,
            seeds=seeds, train_steps=int(args.train_steps), batch_size=int(args.batch_size),
            device=device, compute_dtype=dtype, s3_sync_prefix=args.s3_sync_prefix, dry=bool(args.dry),
        )
    if "ks4e_shift_ctrl" in parts:
        summary["ks4e_shift_ctrl"] = run_part_ks4e_shift_ctrl(
            args.out_dir, ckpt_dir=args.ckpt_dir, s3_ckpt_prefix=args.s3_ckpt_prefix,
            train_steps=int(args.train_steps), batch_size=int(args.batch_size),
            device=device, compute_dtype=dtype, s3_sync_prefix=args.s3_sync_prefix, dry=bool(args.dry),
        )
    atomic_write_json(args.out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(args.out_dir, args.s3_sync_prefix)
    print(f"\n[Exp 20A DONE] Saved summary to {args.out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
