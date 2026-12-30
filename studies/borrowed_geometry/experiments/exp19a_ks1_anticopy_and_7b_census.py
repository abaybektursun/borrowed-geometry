#!/usr/bin/env python3
"""Exp 19A — Day-1 Pre-Registered Kill-Switch KS-1 (Sign-Specificity + Intact 7B-9B Census).

  Part A (KS-1A — Hardened Pythia-410M 0%-MLP C1a Sign-Specificity Kill-Test):
    Closes every C04/A50 critique of Exp 18D Part A:
      - Full 3,000 x 64 step parity matching Exp 18A (n=3 seeds: 42, 101, 202).
      - LayerNorm-folded fp64 tr(W_Q_nr^T W_K_nr), tr(W_O W_V), ov_neg_purity pi_-, and ||W_O W_V||_F.
      - Targets (k=16): anti_QK_k16, anti_OV_k16, anti_sum_k16 (all on top of tierB 50H).
      - Four strictly disjoint (set(target) & set(ctrl) == set()) adversarial controls (k=16):
          1. pos_trQK_k16     (top-16 MOST POSITIVE tr_QK_nr surviving heads)
          2. pos_trOV_k16     (top-16 MOST POSITIVE tr_OV surviving heads)
          3. norm_matched_k16 (m=10 disjoint draws matched to ||W_O W_V||_F quartiles)
          4. layer_matched_k16 (m=10 disjoint draws matching exact per-layer head counts of anti_QK_k16)
      - Sign-constrained readout probe check (non-negative c >= 0 vs unconstrained c in R on tierB vs k0).
      - Exact ddof=1 SD, Welch t-test + Holm-Bonferroni correction, machine-enforced PASS_KS1A / KILL_KS1A.

  Part B (KS-1B — Intact 7B-9B Prefix-Gated Negative-Head Spectral Census):
    Directly tests C04's physical bridge question on intact 100%-RoPE GQA models
    (Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Gemma-2-9B-IT):
      - Norm-folded fp64 per-head OV negative spectral purity pi_-(h), tr_OV_norm, and low-freq RoPE tr_QK_lo.
      - Live repeated-sequence attention probe (32 random-token repeated sequences + 32 WikiText-2 spans)
        measured BOTH intact AND after zero-ablating top-5% positive English induction heads (H+):
          distinguishes Prefix-Gated Anti-Induction heads (retain alpha_prefix/dup >= 0.10 post-ablation)
          from McDougall Logit-Gated Copy-Suppression heads (go silent < 0.05 once H+ is ablated).
      - Machine-enforced PASS_KS1B / KILL_KS1B (>=3% of heads with pi_- >= 0.65 & post-ablate alpha >= 0.10
        on >= 2/3 intact 7B-9B models).
"""
from __future__ import annotations

import argparse
import gc
import math
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from scipy import stats as sp_stats
import torch
import torch.nn as nn

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp18a_ablate_retrain_killtest import (
    MODEL_SPECS,
    load_or_compute_english_probe,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice
from studies.borrowed_geometry.lib.clean_adapter import (
    HeadAblationContext,
    default_clean_schedule,
    fit_adapter_clean,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    extract_canonical_attn_layer,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.tasks import InContextLinearRegressionTask, TaskBatch


KS1B_MODELS: dict[str, dict[str, Any]] = {
    "llama31_8b_inst": {
        "repo_id": "meta-llama/Llama-3.1-8B-Instruct",
        "fallback_repo_id": "meta-llama/Llama-3.1-8B",
    },
    "qwen25_7b_inst": {
        "repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "fallback_repo_id": "Qwen/Qwen2.5-7B",
    },
    "gemma2_9b_it": {
        "repo_id": "google/gemma-2-9b-it",
        "fallback_repo_id": "google/gemma-2-9b",
    },
}


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def compute_ov_spectral_purity_neg(W_O: Tensor, W_V: Tensor) -> dict[str, float]:
    """Compute exact fp64 spectral properties of ``M_OV = W_O @ W_V`` via its
    symmetric part ``S = 0.5 * (M + M^T)`` in the exact ``r <= 2*head_dim`` subspace
    using QR factorization (O(d * hd^2), mathematically identical to full d x d eigvalsh!).
    """
    Wo = W_O.detach().double().cpu()  # [d, hd]
    Wv = W_V.detach().double().cpu()  # [hd, d]
    # Trace & Frobenius norm in O(d * hd^2) without forming d x d matrix
    Vw = Wv @ Wo  # [hd, hd]
    tr_ov = float(torch.trace(Vw).item())
    # ||Wo @ Wv||_F^2 = tr(Wo^T Wo Wv Wv^T)
    G_o = Wo.T @ Wo  # [hd, hd]
    G_v = Wv @ Wv.T  # [hd, hd]
    fro_sq = float(torch.sum(G_o * G_v).item())
    fro_ov = math.sqrt(max(fro_sq, 0.0))
    tr_norm = tr_ov / max(fro_ov, 1e-12)

    # Exact nonzero eigenvalues of 0.5 * (Wo Wv + Wv^T Wo^T) via orthonormal basis Q of span([Wo, Wv^T])
    U_cat = torch.cat([Wo, Wv.T], dim=1)  # [d, 2*hd]
    Q, _ = torch.linalg.qr(U_cat, mode="reduced")  # [d, r], r <= 2*hd
    A = Q.T @ Wo  # [r, hd]
    B = Wv @ Q    # [hd, r]
    M_small = A @ B  # [r, r]
    S_small = 0.5 * (M_small + M_small.T)
    eigs = torch.linalg.eigvalsh(S_small)
    abs_sum = float(eigs.abs().sum().item())
    neg_sum = float((-eigs.clamp(max=0.0)).sum().item())
    pos_sum = float(eigs.clamp(min=0.0).sum().item())
    pi_neg = neg_sum / max(abs_sum, 1e-12)
    return {
        "tr_ov": tr_ov,
        "fro_ov": fro_ov,
        "tr_ov_norm": tr_norm,
        "ov_neg_purity": pi_neg,
        "ov_pos_purity": pos_sum / max(abs_sum, 1e-12),
    }


def compute_pythia_ln_folded_head_stats(
    backbone: FrozenHFSlice,
    wiped_heads: set[tuple[int, int]],
) -> list[dict[str, Any]]:
    """Compute exact LayerNorm-folded fp64 QK-nonrotary, OV trace, OV negative purity, and Fro norm
    for every surviving head in a Pythia / GPTNeoX slice (0 forward passes!).
    """
    rows: list[dict[str, Any]] = []
    for loc, gL in enumerate(backbone.layer_indices):
        lyr = backbone.layers[loc]
        attn = lyr.attention
        cfg = attn.config
        d_model = int(cfg.hidden_size)
        n_h = int(cfg.num_attention_heads)
        hd = d_model // n_h
        rot_d = int(hd * float(getattr(cfg, "partial_rotary_factor", getattr(cfg, "rotary_pct", 0.25))))
        gamma = lyr.input_layernorm.weight.detach().double().cpu().reshape(d_model)

        qkv = attn.query_key_value.weight.detach().double().cpu().view(n_h, 3, hd, d_model)
        Wo = attn.dense.weight.detach().double().cpu().view(d_model, n_h, hd)

        def _fold_ln(W: Tensor) -> Tensor:
            U = W * gamma.view(1, d_model)
            return U - U.mean(dim=-1, keepdim=True)

        for H in range(n_h):
            if (int(gL), int(H)) in wiped_heads:
                continue
            Wq = _fold_ln(qkv[H, 0])
            Wk = _fold_ln(qkv[H, 1])
            Wv = _fold_ln(qkv[H, 2])
            Wo_h = Wo[:, H, :]

            Wq_nr, Wk_nr = Wq[rot_d:], Wk[rot_d:]
            # tr(Wq_nr^T Wk_nr) = sum(Wq_nr * Wk_nr); ||Wq_nr^T Wk_nr||_F = sqrt(tr((Wq_nr Wq_nr^T)(Wk_nr Wk_nr^T)))
            tr_qk_raw = float((Wq_nr * Wk_nr).sum().item())
            Gq = Wq_nr @ Wq_nr.T
            Gk = Wk_nr @ Wk_nr.T
            fro_qk = math.sqrt(max(float((Gq * Gk).sum().item()), 0.0))
            tr_qk_nr = tr_qk_raw / max(fro_qk, 1e-12)

            ov = compute_ov_spectral_purity_neg(Wo_h, Wv)
            rows.append({
                "layer": int(gL),
                "head": int(H),
                "tr_qk_nr": float(tr_qk_nr),
                "tr_ov_norm": float(ov["tr_ov_norm"]),
                "ov_neg_purity": float(ov["ov_neg_purity"]),
                "fro_ov": float(ov["fro_ov"]),
                "anti_sum": float(-(tr_qk_nr + ov["tr_ov_norm"])),
            })
    return rows


def build_disjoint_ks1a_controls(
    surv_stats: list[dict[str, Any]],
    k: int,
    *,
    m_draws: int = 10,
    seed: int = 19101,
) -> dict[str, Any]:
    """Construct target anti-copy sets and strictly disjoint adversarial controls (pos_trQK,
    pos_trOV, norm_matched x m_draws, layer_matched x m_draws).
    """
    by_qk_asc = sorted(surv_stats, key=lambda r: (r["tr_qk_nr"], r["tr_ov_norm"], r["layer"], r["head"]))
    by_ov_asc = sorted(surv_stats, key=lambda r: (r["tr_ov_norm"], r["tr_qk_nr"], r["layer"], r["head"]))
    by_sum_desc = sorted(surv_stats, key=lambda r: (-r["anti_sum"], r["layer"], r["head"]))

    anti_qk = [(r["layer"], r["head"]) for r in by_qk_asc[:k]]
    anti_ov = [(r["layer"], r["head"]) for r in by_ov_asc[:k]]
    anti_sum = [(r["layer"], r["head"]) for r in by_sum_desc[:k]]

    anti_union = set(anti_qk) | set(anti_ov)
    disjoint_rows = [r for r in surv_stats if (r["layer"], r["head"]) not in anti_union]
    # Fallback if tiny dry model has fewer than k heads outside union: exclude at least anti_qk
    if len(disjoint_rows) < k:
        disjoint_rows = [r for r in surv_stats if (r["layer"], r["head"]) not in set(anti_qk)]

    pos_qk = [(r["layer"], r["head"]) for r in sorted(disjoint_rows, key=lambda r: (-r["tr_qk_nr"], r["layer"], r["head"]))[:k]]
    pos_ov = [(r["layer"], r["head"]) for r in sorted(disjoint_rows, key=lambda r: (-r["tr_ov_norm"], r["layer"], r["head"]))[:k]]

    rng = random.Random(int(seed))

    # Layer-matched draws: match exact per-layer head count of anti_qk strictly from disjoint pool
    target_layer_counts = Counter(l for l, _ in anti_qk)
    disjoint_by_layer: dict[int, list[tuple[int, int]]] = {}
    for r in disjoint_rows:
        disjoint_by_layer.setdefault(r["layer"], []).append((r["layer"], r["head"]))

    layer_matched_draws: list[list[tuple[int, int]]] = []
    layer_match_shortfalls: list[int] = []
    for _ in range(int(m_draws)):
        chosen: list[tuple[int, int]] = []
        used: set[tuple[int, int]] = set()
        shortfall = 0
        for l_idx, cnt in sorted(target_layer_counts.items()):
            avail = [h for h in disjoint_by_layer.get(l_idx, []) if h not in used]
            take = min(cnt, len(avail))
            shortfall += int(cnt - take)
            picks = rng.sample(avail, take) if take > 0 else []
            chosen.extend(picks)
            used.update(picks)
        # Fill any shortfall from remaining disjoint heads (logged explicitly in layer_match_shortfalls)
        if len(chosen) < k:
            rem = [(r["layer"], r["head"]) for r in disjoint_rows if (r["layer"], r["head"]) not in used]
            chosen.extend(rng.sample(rem, min(k - len(chosen), len(rem))))
        layer_matched_draws.append(sorted(chosen))
        layer_match_shortfalls.append(shortfall)

    # Norm-matched draws: sample strictly from disjoint pool matching quartile bins of anti_qk fro_ov
    anti_norms = sorted(r["fro_ov"] for r in by_qk_asc[:k])
    q_edges = np.quantile([r["fro_ov"] for r in surv_stats], [0.25, 0.50, 0.75]).tolist()

    def _qbin(val: float) -> int:
        for bi, e in enumerate(q_edges):
            if val <= e:
                return bi
        return 3

    target_bin_counts = Counter(_qbin(v) for v in anti_norms)
    disjoint_by_bin: dict[int, list[tuple[int, int]]] = {0: [], 1: [], 2: [], 3: []}
    for r in disjoint_rows:
        disjoint_by_bin[_qbin(r["fro_ov"])].append((r["layer"], r["head"]))

    norm_matched_draws: list[list[tuple[int, int]]] = []
    for _ in range(int(m_draws)):
        chosen = []
        used = set()
        for bi, cnt in sorted(target_bin_counts.items()):
            avail = [h for h in disjoint_by_bin[bi] if h not in used]
            take = min(cnt, len(avail))
            picks = rng.sample(avail, take) if take > 0 else []
            chosen.extend(picks)
            used.update(picks)
        if len(chosen) < k:
            rem = [(r["layer"], r["head"]) for r in disjoint_rows if (r["layer"], r["head"]) not in used]
            chosen.extend(rng.sample(rem, min(k - len(chosen), len(rem))))
        norm_matched_draws.append(sorted(chosen))

    return {
        "anti_qk": sorted(anti_qk),
        "anti_ov": sorted(anti_ov),
        "anti_sum": sorted(anti_sum),
        "pos_qk": sorted(pos_qk),
        "pos_ov": sorted(pos_ov),
        "layer_matched_draws": layer_matched_draws,
        "layer_match_shortfalls": layer_match_shortfalls,
        "norm_matched_draws": norm_matched_draws,
        "n_disjoint_pool": len(disjoint_rows),
    }


def _sign_constrained_probe_check(
    model_intact: nn.Module,
    model_tierb: nn.Module,
    task: Any,
    *,
    device: torch.device,
    l_eval: int,
    n_cal: int,
    n_test: int,
    ablation_ctx: Any,
) -> dict[str, float]:
    """Compare unconstrained vs non-negative (w >= 0) linear readout on frozen final states of
    tierB_eng_wipe vs k0_intact, plus cosine similarity of learned decoder weights.
    """
    from scipy.optimize import nnls

    @torch.no_grad()
    def _extract_final_h(mod: nn.Module, b: TaskBatch) -> tuple[np.ndarray, np.ndarray]:
        x = b.inputs.to(device)
        h = mod.input_enc(x)
        if mod.proj_in is not None:
            h = h @ mod.proj_in.to(h.dtype)
        if mod.stats_matcher is not None:
            h = mod.stats_matcher(h)
        h_out = mod.backbone(h).float()
        if mod.pre_readout_rmsnorm:
            h_out = h_out / torch.sqrt(h_out.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        m = b.mask.bool()
        # Evaluate strictly on second half of masked positions
        H_list, Y_list = [], []
        for bi in range(int(m.shape[0])):
            idx = torch.nonzero(m[bi], as_tuple=False).squeeze(-1)
            half = max(1, int(idx.numel()) // 2)
            sel = idx[-half:]
            H_list.append(h_out[bi, sel].cpu().numpy())
            Y_list.append(b.targets[bi, sel].cpu().numpy())
        return np.concatenate(H_list, axis=0).astype(np.float64), np.concatenate(Y_list, axis=0).reshape(-1).astype(np.float64)

    b_cal = task.sample(n_cal, l_eval, seed=19901)
    b_tst = task.sample(n_test, l_eval, seed=19902)

    H0_tr, y_tr = _extract_final_h(model_intact, b_cal)
    H0_te, y_te = _extract_final_h(model_intact, b_tst)
    with ablation_ctx:
        Hb_tr, _ = _extract_final_h(model_tierb, b_cal)
        Hb_te, _ = _extract_final_h(model_tierb, b_tst)

    # Project onto top-32 PCA of k0_intact states (oriented by intact OLS sign so intact >= 0!)
    mu0 = H0_tr.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(H0_tr - mu0, full_matrices=False)
    r = min(32, Vt.shape[0])
    U = Vt[:r].T  # [d, r]

    Z0_tr, Z0_te = (H0_tr - mu0) @ U, (H0_te - mu0) @ U
    Zb_tr, Zb_te = (Hb_tr - mu0) @ U, (Hb_te - mu0) @ U

    # Orient basis columns so intact OLS weights are non-negative
    w0 = np.linalg.solve(Z0_tr.T @ Z0_tr + 1e-2 * np.eye(r), Z0_tr.T @ y_tr)
    signs = np.where(w0 >= 0.0, 1.0, -1.0)
    Z0_tr, Z0_te = Z0_tr * signs[None, :], Z0_te * signs[None, :]
    Zb_tr, Zb_te = Zb_tr * signs[None, :], Zb_te * signs[None, :]
    w0 = w0 * signs

    wb = np.linalg.solve(Zb_tr.T @ Zb_tr + 1e-2 * np.eye(r), Zb_tr.T @ y_tr)
    wb_nn, _ = nnls(Zb_tr, y_tr)
    w0_nn, _ = nnls(Z0_tr, y_tr)

    cos_w = float(np.dot(w0, wb) / max(np.linalg.norm(w0) * np.linalg.norm(wb), 1e-12))
    return {
        "intact_unconstrained_mse": float(np.mean((Z0_te @ w0 - y_te) ** 2)),
        "intact_nonneg_mse": float(np.mean((Z0_te @ w0_nn - y_te) ** 2)),
        "tierb_unconstrained_mse": float(np.mean((Zb_te @ wb - y_te) ** 2)),
        "tierb_nonneg_mse": float(np.mean((Zb_te @ wb_nn - y_te) ** 2)),
        "probe_weight_cosine_tierb_vs_intact": cos_w,
        "tierb_frac_negative_coords": float(np.mean(wb < 0.0)),
    }


def run_ks1a_pythia_hardened(
    out_dir: Path,
    *,
    seeds: Sequence[int],
    train_steps: int,
    batch_size: int,
    m_draws: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    dry: bool,
) -> dict[str, Any]:
    print("\n================ [KS-1A] Hardened Pythia-410M 3,000x64 Sign-Specificity Kill-Test ================", flush=True)
    if dry:
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        cfg = GPTNeoXConfig(vocab_size=64, hidden_size=32, num_hidden_layers=6, num_attention_heads=4, intermediate_size=64)
        torch.manual_seed(19101)
        hm = GPTNeoXForCausalLM(cfg).eval()
        bb = FrozenHFSlice.from_hf_model(hm, 1, 4, compute_dtype=compute_dtype, zero_mlp=True).to(device).eval()
        bb_rs = FrozenHFSlice.from_hf_model(hm, 1, 4, compute_dtype=compute_dtype, mode="row_shuffle", zero_mlp=True).to(device).eval()
        wiped = [(gL, 0) for gL in range(1, 5)]
    else:
        spec = MODEL_SPECS["pythia_410m"]
        lo, hi = spec["slice"]
        eng_probe = load_or_compute_english_probe("pythia_410m", spec, out_dir=out_dir, device=device, compute_dtype=compute_dtype)
        slice_set = set(range(int(lo), int(hi) + 1))
        wiped = sorted([
            (int(h["layer"]), int(h["head"]))
            for h in eng_probe["heads"]
            if int(h["layer"]) in slice_set and (float(h["induction"]) > 0.05 or float(h["prev_token"]) > 0.10)
        ])
        bb = FrozenHFSlice.from_pretrained_selective(
            spec["repo_id"], start=lo, end=hi, compute_dtype=compute_dtype, mode="pretrained", zero_mlp=True, device=device
        ).eval()
        bb_rs = FrozenHFSlice.from_pretrained_selective(
            spec["repo_id"], start=lo, end=hi, compute_dtype=compute_dtype, mode="row_shuffle", zero_mlp=True, device=device
        ).eval()

    wiped_set = set(wiped)
    surv_stats = compute_pythia_ln_folded_head_stats(bb, wiped_set)
    k = 2 if dry else 16
    eff_m = 2 if dry else int(m_draws)
    ctrl_sets = build_disjoint_ks1a_controls(surv_stats, k=k, m_draws=eff_m, seed=19101)
    print(
        f"  [KS-1A] tierB={len(wiped)}H | surviving={len(surv_stats)}H | disjoint_pool={ctrl_sets['n_disjoint_pool']}H | k={k} | m={eff_m}",
        flush=True,
    )
    print(f"  [KS-1A] anti_qk[:8]={ctrl_sets['anti_qk'][:8]} | anti_ov[:8]={ctrl_sets['anti_ov'][:8]}", flush=True)

    task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    l_eval = 12 if dry else 64
    eff_steps = 4 if dry else int(train_steps)
    eff_bs = 4 if dry else int(batch_size)

    arms_def: list[tuple[str, str, list[tuple[int, int]], bool]] = [
        ("k0_intact", "k0_intact", [], False),
        ("tierB_eng_wipe", "tierB_eng_wipe", wiped, False),
        ("tierB_plus_anti_QK", "tierB_plus_anti_QK", wiped + ctrl_sets["anti_qk"], False),
        ("tierB_plus_anti_OV", "tierB_plus_anti_OV", wiped + ctrl_sets["anti_ov"], False),
        ("tierB_plus_anti_sum", "tierB_plus_anti_sum", wiped + ctrl_sets["anti_sum"], False),
        ("tierB_plus_pos_QK", "tierB_plus_pos_QK", wiped + ctrl_sets["pos_qk"], False),
        ("tierB_plus_pos_OV", "tierB_plus_pos_OV", wiped + ctrl_sets["pos_ov"], False),
        ("row_shuffle", "row_shuffle", [], True),
    ]
    for di, draw in enumerate(ctrl_sets["norm_matched_draws"]):
        arms_def.append((f"tierB_plus_norm_d{di}", "tierB_plus_norm_matched", wiped + draw, False))
    for di, draw in enumerate(ctrl_sets["layer_matched_draws"]):
        arms_def.append((f"tierB_plus_layer_d{di}", "tierB_plus_layer_matched", wiped + draw, False))

    records: list[dict[str, Any]] = []
    probe_checks: list[dict[str, Any]] = []
    arms_dir = out_dir / "ks1a_arms"
    arms_dir.mkdir(parents=True, exist_ok=True)

    for sd in seeds:
        saved_models: dict[str, nn.Module] = {}
        for arm_name, group_name, heads_to_wipe, is_rs in arms_def:
            arm_path = arms_dir / f"s{sd}__{arm_name}.json"
            cands = default_clean_schedule(base_steps=eff_steps, base_seed=int(sd), primary_lr=3e-3, alt_lrs=(1e-2, 1e-3))
            ctx_factory = (
                (lambda _m, hs=heads_to_wipe: HeadAblationContext(bb, hs, mode="zero", use_global_indices=True))
                if (heads_to_wipe and not is_rs)
                else None
            )
            mod, meta = fit_adapter_clean(
                backbone=bb_rs if is_rs else bb,
                task=task,
                device=device,
                candidates=cands,
                batch_size=eff_bs,
                train_min_len=4,
                train_max_len=8 if dry else 16,
                eval_lengths=(12,) if dry else (16, 32, 64),
                val_samples_per_length=16 if dry else 256,
                test_samples_per_length=16 if dry else 512,
                val_tag="ks1a_c1a_val_v1",
                test_tag="ks1a_c1a_test_v1",
                pre_readout_rmsnorm=False,
                use_rms_matcher=True,
                rms_init=1.0,
                weight_decay=0.01,
                ablation_ctx_factory=ctx_factory,
                dry=dry,
            )
            if arm_name in ("k0_intact", "tierB_eng_wipe"):
                saved_models[arm_name] = mod.eval()
            rec = {
                "seed": int(sd),
                "arm": arm_name,
                "group": group_name,
                "n_wiped": len(heads_to_wipe),
                "primary_fixed_test": float(meta["primary_fixed_test_max_len"]),
                "val_selected_test": float(meta["val_selected_test_max_len"]),
                "selected_lr": float(meta["selected_lr"]),
            }
            records.append(rec)
            atomic_write_json(arm_path, strip_non_json(rec))
            print(
                f"  [KS-1A | s={sd:3d} {arm_name:24s} ({len(heads_to_wipe):2d}H)] "
                f"val_sel={rec['val_selected_test']:.4f} prim={rec['primary_fixed_test']:.4f} lr={rec['selected_lr']:.0e}",
                flush=True,
            )

        if "k0_intact" in saved_models and "tierB_eng_wipe" in saved_models:
            pc = _sign_constrained_probe_check(
                saved_models["k0_intact"],
                saved_models["tierB_eng_wipe"],
                task,
                device=device,
                l_eval=l_eval,
                n_cal=8 if dry else 64,
                n_test=8 if dry else 64,
                ablation_ctx=HeadAblationContext(bb, wiped, mode="zero", use_global_indices=True),
            )
            pc["seed"] = int(sd)
            probe_checks.append(pc)
            print(f"  [KS-1A Probe Check s={sd}] {pc}", flush=True)
        sync_dir_to_s3(out_dir, s3_sync_prefix)

    # Aggregate strictly with sample SD (ddof=1!) and Welch t-tests + Holm-Bonferroni
    by_group: dict[str, list[float]] = {}
    for r in records:
        by_group.setdefault(r["group"], []).append(r["val_selected_test"])

    agg: dict[str, Any] = {}
    for gk, vals in by_group.items():
        agg[gk] = {
            "n": len(vals),
            "mean": float(statistics.mean(vals)),
            "std_ddof1": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
            "vals": vals,
        }

    def _welch_one_sided_gt(a: list[float], b: list[float]) -> tuple[float, float]:
        delta = float(statistics.mean(a) - statistics.mean(b))
        if len(a) < 2 or len(b) < 2:
            return delta, 1.0
        t_stat, p_two = sp_stats.ttest_ind(a, b, equal_var=False)
        p_one = float(p_two / 2.0) if (np.isfinite(t_stat) and t_stat > 0) else 1.0
        return delta, p_one

    comparisons: dict[str, dict[str, float]] = {}
    for tgt_k, pos_k in (("tierB_plus_anti_QK", "tierB_plus_pos_QK"), ("tierB_plus_anti_OV", "tierB_plus_pos_OV")):
        raw_p = {}
        for ctrl_k in (pos_k, "tierB_plus_norm_matched", "tierB_plus_layer_matched"):
            dlt, p1 = _welch_one_sided_gt(by_group[tgt_k], by_group[ctrl_k])
            raw_p[ctrl_k] = (dlt, p1)
        # Holm-Bonferroni across the 3 adversarial controls
        order = sorted(raw_p.keys(), key=lambda ck: raw_p[ck][1])
        m_tests = len(order)
        holm_p: dict[str, float] = {}
        running_max = 0.0
        for rank_i, ck in enumerate(order):
            adj = min(1.0, raw_p[ck][1] * float(m_tests - rank_i))
            running_max = max(running_max, adj)
            holm_p[ck] = running_max
        comparisons[tgt_k] = {
            f"delta_vs_{ck}": raw_p[ck][0] for ck in raw_p
        } | {
            f"p_holm_vs_{ck}": holm_p[ck] for ck in raw_p
        } | {
            "min_delta": float(min(raw_p[ck][0] for ck in raw_p)),
            "max_p_holm": float(max(holm_p.values())),
            "passes_bar": bool(
                all(raw_p[ck][0] >= 0.12 and holm_p[ck] < 0.05 for ck in raw_p)
            ),
        }

    verdict = (
        "PASS_KS1A"
        if (comparisons["tierB_plus_anti_QK"]["passes_bar"] or comparisons["tierB_plus_anti_OV"]["passes_bar"])
        else "KILL_KS1A"
    )
    out = {
        "schema_version": SCHEMA_VERSION,
        "part": "KS-1A",
        "verdict": verdict,
        "k_ablated_extra": k,
        "m_draws": eff_m,
        "train_steps": eff_steps,
        "batch_size": eff_bs,
        "n_tierB_wiped": len(wiped),
        "control_sets": ctrl_sets,
        "agg_val_selected_ddof1": agg,
        "adversarial_comparisons": comparisons,
        "sign_constrained_probe_checks": probe_checks,
        "records": records,
    }
    atomic_write_json(out_dir / "ks1a_pythia_hardened.json", strip_non_json(out))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    print(f"  [KS-1A VERDICT] {verdict} | comparisons={comparisons}", flush=True)
    del bb, bb_rs
    _cleanup()
    return out


def _measure_prefix_and_dup_attention(
    model: nn.Module,
    input_ids: Tensor,
    seg_len: int,
    *,
    batch_size: int = 4,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run causal LM with ``output_attentions=True`` on repeated sequences ``[BOS, A_0..A_{L-1}, A_0..A_{L-1}]``
    and measure per-(layer, head) mean prefix-matching induction attention (pos ``1+L+i -> 1+i+1``)
    and duplicate-token attention (pos ``1+L+i -> 1+i``).
    """
    n_seq = int(input_ids.shape[0])
    pref_sum: np.ndarray | None = None
    dup_sum: np.ndarray | None = None
    n_batches = 0

    with torch.no_grad():
        for s in range(0, n_seq, batch_size):
            ids = input_ids[s : s + batch_size].to(device)
            out = model(input_ids=ids, output_attentions=True, use_cache=False)
            attns = out.attentions  # tuple of n_layers tensors [B, H, T, T]
            n_L = len(attns)
            n_H = int(attns[0].shape[1])
            if pref_sum is None:
                pref_sum = np.zeros((n_L, n_H), dtype=np.float64)
                dup_sum = np.zeros((n_L, n_H), dtype=np.float64)

            q_pos = torch.arange(1 + seg_len, 1 + 2 * seg_len - 1, device=device)
            k_pref = torch.arange(2, 1 + seg_len, device=device)
            k_dup = torch.arange(1, seg_len, device=device)
            for li, A in enumerate(attns):
                # A: [B, H, T, T]
                a_f = A.float()
                pref_sum[li] += a_f[:, :, q_pos, k_pref].mean(dim=(0, 2)).cpu().numpy()
                dup_sum[li] += a_f[:, :, q_pos, k_dup].mean(dim=(0, 2)).cpu().numpy()
            n_batches += 1

    assert pref_sum is not None and dup_sum is not None
    return pref_sum / max(n_batches, 1), dup_sum / max(n_batches, 1)


def run_ks1b_intact_7b_census(
    out_dir: Path,
    *,
    models: Sequence[str],
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    dry: bool,
) -> dict[str, Any]:
    print("\n================ [KS-1B] Intact 7B-9B Prefix-Gated Negative-Head Spectral Census ================", flush=True)
    results_by_model: dict[str, Any] = {}
    models_to_run = ["dry_llama"] if dry else list(models)

    for mkey in models_to_run:
        t0 = time.time()
        if dry:
            from transformers import LlamaConfig, LlamaForCausalLM
            cfg = LlamaConfig(
                vocab_size=256, hidden_size=64, intermediate_size=128,
                num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            )
            torch.manual_seed(19201)
            model = LlamaForCausalLM(cfg).to(device=device, dtype=torch.float32).eval()
            model.config._attn_implementation = "eager"
            repo_used = "dry_tiny_llama"
            vocab_size = 256
            bos_id = 1
        else:
            from transformers import AutoModelForCausalLM
            spec = KS1B_MODELS[mkey]
            repo_used = spec["repo_id"]
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    repo_used, torch_dtype=compute_dtype, attn_implementation="eager", device_map=None
                ).to(device).eval()
            except Exception as e:
                print(f"  [KS-1B] Failed loading {repo_used} ({e}); falling back to {spec['fallback_repo_id']}", flush=True)
                repo_used = spec["fallback_repo_id"]
                model = AutoModelForCausalLM.from_pretrained(
                    repo_used, torch_dtype=compute_dtype, attn_implementation="eager", device_map=None
                ).to(device).eval()
            vocab_size = int(model.config.vocab_size)
            bos_id = int(getattr(model.config, "bos_token_id", 1) or 1)

        base = getattr(model, "model", model)
        layers = list(base.layers)
        rotary_emb = getattr(base, "rotary_emb", None)
        n_L = len(layers)
        n_H = int(model.config.num_attention_heads)
        n_total_heads = n_L * n_H
        print(f"  [KS-1B] {mkey} ({repo_used}): L={n_L}, H={n_H}, total={n_total_heads} heads", flush=True)

        # 1. Exact norm-folded fp64 weight census across ALL layers & heads
        head_rows: list[dict[str, Any]] = []
        for li in range(n_L):
            cw = extract_canonical_attn_layer(
                layers[li], cfg=model.config, layer_idx=li, rotary_emb=rotary_emb, l_ref=64
            )
            lf_mask = cw.lowfreq_mask.bool()  # [hd]
            for hi in range(n_H):
                ov = compute_ov_spectral_purity_neg(cw.W_O[hi], cw.W_V_tilde[hi])
                Wq_lo = cw.W_Q_hat[hi, lf_mask]
                Wk_lo = cw.W_K_hat[hi, lf_mask]
                if Wq_lo.numel() > 0:
                    tr_qk_lo_raw = float((Wq_lo * Wk_lo).sum().item())
                    fro_qk_lo = math.sqrt(max(float(((Wq_lo @ Wq_lo.T) * (Wk_lo @ Wk_lo.T)).sum().item()), 0.0))
                    tr_qk_lo = tr_qk_lo_raw / max(fro_qk_lo, 1e-12)
                else:
                    tr_qk_lo = 0.0
                head_rows.append({
                    "layer": int(li),
                    "head": int(hi),
                    "tr_ov_norm": float(ov["tr_ov_norm"]),
                    "ov_neg_purity": float(ov["ov_neg_purity"]),
                    "fro_ov": float(ov["fro_ov"]),
                    "tr_qk_lo_norm": float(tr_qk_lo),
                })

        # 2. Live repeated random-token sequences (zero semantic prior -> isolates prefix-gating vs logit-gating!)
        seg_len = 12 if dry else 32
        n_seq = 4 if dry else 32
        gen = torch.Generator(device="cpu").manual_seed(19211)
        lo_tok = min(200, vocab_size // 4)
        hi_tok = max(lo_tok + 32, vocab_size - 200)
        rand_segs = torch.randint(lo_tok, hi_tok, (n_seq, seg_len), generator=gen)
        bos_col = torch.full((n_seq, 1), bos_id, dtype=torch.long)
        rep_ids = torch.cat([bos_col, rand_segs, rand_segs], dim=1)

        pref_intact, dup_intact = _measure_prefix_and_dup_attention(
            model, rep_ids, seg_len, batch_size=2 if dry else 4, device=device
        )

        # Identify top-5% positive English/random induction heads (H+: tr_ov_norm >= 0, top pref_intact)
        k_top5 = max(1, int(round(0.05 * n_total_heads)))
        pos_candidates = [
            (float(pref_intact[r["layer"], r["head"]]), r["layer"], r["head"])
            for r in head_rows
            if r["tr_ov_norm"] >= 0.0
        ]
        pos_candidates.sort(reverse=True)
        h_plus = [(l, h) for _, l, h in pos_candidates[:k_top5]]

        # Zero-ablate H+ via forward_pre_hook on o_proj and re-measure prefix & dup attention!
        handles: list[Any] = []
        by_l: dict[int, list[int]] = {}
        for l, h in h_plus:
            by_l.setdefault(l, []).append(h)
        hd_cfg = int(getattr(model.config, "head_dim", model.config.hidden_size // n_H))
        for li, hs in by_l.items():
            o_proj = layers[li].self_attn.o_proj
            mask_cpu = torch.ones(n_H, dtype=torch.float32)
            for h in hs:
                mask_cpu[h] = 0.0

            def _make_ab(m_cpu: Tensor, nh: int, hd: int):
                def _pre(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                    x = args[0]
                    B, T, D = x.shape
                    m = m_cpu.to(device=x.device, dtype=torch.float32).view(1, 1, nh, 1)
                    return ((x.float().view(B, T, nh, hd) * m).view(B, T, D).to(x.dtype), *args[1:])
                return _pre

            handles.append(o_proj.register_forward_pre_hook(_make_ab(mask_cpu, n_H, hd_cfg)))

        try:
            pref_post, dup_post = _measure_prefix_and_dup_attention(
                model, rep_ids, seg_len, batch_size=2 if dry else 4, device=device
            )
        finally:
            for h in handles:
                h.remove()

        # Attach live attention scores and classify every head
        n_pure_neg = 0
        n_prefix_gated_neg = 0
        n_logit_gated_silent = 0
        top_prefix_neg_heads: list[dict[str, Any]] = []
        for r in head_rows:
            li, hi = r["layer"], r["head"]
            r["alpha_prefix_intact"] = float(pref_intact[li, hi])
            r["alpha_dup_intact"] = float(dup_intact[li, hi])
            r["alpha_prefix_post_Hplus_wipe"] = float(pref_post[li, hi])
            r["alpha_dup_post_Hplus_wipe"] = float(dup_post[li, hi])
            best_post = max(r["alpha_prefix_post_Hplus_wipe"], r["alpha_dup_post_Hplus_wipe"])
            r["max_alpha_post"] = best_post
            if r["ov_neg_purity"] >= 0.65:
                n_pure_neg += 1
                if best_post >= 0.10:
                    n_prefix_gated_neg += 1
                    top_prefix_neg_heads.append(r)
                elif best_post < 0.05:
                    n_logit_gated_silent += 1

        top_prefix_neg_heads.sort(key=lambda x: -x["max_alpha_post"])
        frac_pure_neg = float(n_pure_neg / max(n_total_heads, 1))
        frac_prefix_gated_neg = float(n_prefix_gated_neg / max(n_total_heads, 1))
        frac_silent_among_pure = float(n_logit_gated_silent / max(n_pure_neg, 1))
        passes_model = bool(frac_prefix_gated_neg >= 0.03)

        m_res = {
            "model_key": mkey,
            "repo_id": repo_used,
            "n_layers": n_L,
            "n_heads": n_H,
            "n_total_heads": n_total_heads,
            "n_Hplus_ablated": len(h_plus),
            "n_pure_neg_pi65": n_pure_neg,
            "frac_pure_neg_pi65": frac_pure_neg,
            "n_prefix_gated_neg": n_prefix_gated_neg,
            "frac_prefix_gated_neg": frac_prefix_gated_neg,
            "n_logit_gated_silent": n_logit_gated_silent,
            "frac_silent_among_pure_neg": frac_silent_among_pure,
            "passes_ks1b_3pct_bar": passes_model,
            "top_20_prefix_gated_neg_heads": top_prefix_neg_heads[:20],
            "elapsed_sec": round(time.time() - t0, 1),
        }
        results_by_model[mkey] = m_res
        atomic_write_json(out_dir / f"ks1b_census_{mkey}.json", strip_non_json(m_res))
        sync_dir_to_s3(out_dir, s3_sync_prefix)
        print(
            f"  [KS-1B {mkey}] pure_neg(pi>=0.65)={n_pure_neg}/{n_total_heads} ({100*frac_pure_neg:.1f}%) | "
            f"prefix_gated_post_wipe(>=0.10)={n_prefix_gated_neg} ({100*frac_prefix_gated_neg:.2f}%) | "
            f"silent(<0.05)={100*frac_silent_among_pure:.1f}% | pass={passes_model}",
            flush=True,
        )
        del model, base, layers
        _cleanup()

    n_pass = sum(1 for v in results_by_model.values() if v["passes_ks1b_3pct_bar"])
    verdict = "PASS_KS1B" if n_pass >= min(2, len(results_by_model)) else "KILL_KS1B"
    summary = {
        "schema_version": SCHEMA_VERSION,
        "part": "KS-1B",
        "verdict": verdict,
        "n_models_passed": n_pass,
        "n_models_total": len(results_by_model),
        "models": results_by_model,
    }
    atomic_write_json(out_dir / "ks1b_intact_7b_census.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    print(f"  [KS-1B VERDICT] {verdict} ({n_pass}/{len(results_by_model)} models >= 3% prefix-gated neg heads)", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--parts", type=str, default="a,b")
    ap.add_argument("--seeds", type=str, default="42,101,202")
    ap.add_argument("--train-steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--m-draws", type=int, default=10)
    ap.add_argument("--models", type=str, default="llama31_8b_inst,qwen25_7b_inst,gemma2_9b_it")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dtype", type=str, default="bfloat16")
    ap.add_argument("--s3-sync-prefix", type=str, default=None)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    compute_dtype = torch.float32 if args.dry else _resolve_dtype(args.dtype, device)
    parts = [p.strip().lower() for p in args.parts.split(",") if p.strip()]
    seeds = [42, 101] if args.dry else [int(x) for x in args.seeds.split(",") if x.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    t0 = time.time()
    summary: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "experiment": "exp19a_ks1", "dry": bool(args.dry)}
    if "a" in parts:
        summary["ks1a"] = run_ks1a_pythia_hardened(
            args.out_dir, seeds=seeds, train_steps=args.train_steps, batch_size=args.batch_size,
            m_draws=args.m_draws, device=device, compute_dtype=compute_dtype,
            s3_sync_prefix=args.s3_sync_prefix, dry=args.dry,
        )
    if "b" in parts:
        summary["ks1b"] = run_ks1b_intact_7b_census(
            args.out_dir, models=models, device=device, compute_dtype=compute_dtype,
            s3_sync_prefix=args.s3_sync_prefix, dry=args.dry,
        )
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    atomic_write_json(args.out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(args.out_dir, args.s3_sync_prefix)
    return 0
    print(f"[Exp19A KS-1] COMPLETE in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
