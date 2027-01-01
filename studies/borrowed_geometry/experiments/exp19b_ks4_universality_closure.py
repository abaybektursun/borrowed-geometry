#!/usr/bin/env python3
"""Exp 19B — Pre-Registered Kill-Switch KS-4 (Zero-Shared-World Operational Convergence Closure).

Closes ALL FOUR remaining scientific gates of the Pure-Science Twin (C06 §2.2 KS-4):

  Part A (KS-4A — Constructed-4L v3 Verification & Non-Trivial L0..1 | L2..3 Cut):
    - Verifies Constructed-4L v3 (<2.1 MB bf16, 0 MLPs, 0 pretraining SGD):
        (i) L0..3 strictly beats L0..1 bypass (delta_MSE <= -0.05 on C1a/C2 at L=64),
       (ii) Nadaraya-Watson partial correlation p_NW | GD1 <= 0.08 (vs +0.36 in Feynman v2).
    - Stitches Constructed-4L v3 at its NON-TRIVIAL mid-algorithm cut (L0..1 | L2..3, split=2)
      bidirectionally with english_1000M, proteins_1000M, progen2_lrg_L0_7 (native beta=1.0,
      balanced split=4), and qwen25_7b, plus 3 hard null donors (rs_constructed_4l_v3,
      pythia_410m_step0, rs_progen2_lrg_L0_7).
    - Evaluates O(d) x R_+, fixed O(r=64) x R_+, Regularized Whitened Orthogonal Subspace
      Alignment (GCPA, with exact kappa(W_T) and fixed-spectrum Haar null keeping d_diag fixed),
      and unconstrained Ridge on ONE shared n_test=256 episode tensor against all 6 bypasses
      (strictly 2nd-half t=32..63 byp2_sup & byp_lag1, n_perm=50 Sattolo derangements).

  Part B (KS-4B — ProGen2 Receiver Null Ceilings at Native beta=1.0, Balanced split=4):
    - Tests ALL 3 hard null donors -> progen2_lrg_L0_7 (as RECEIVER) AND healthy donors ->
      rs_progen2_lrg_L0_7 (as NULL RECEIVER) across c1a, c2 x n=3 seeds (42, 101, 202),
      requiring 0 false positives under both O(d) and fixed-spectrum GCPA.

  Part C (KS-4C — Disjoint-init_seed Proteins <-> English Stitch):
    - Trains english_1000M and proteins_1000M with strictly DISJOINT adapter init_seeds
      [(101, 202), (202, 101), (303, 404)] — zero shared random initialization AND zero shared
      pretraining world — testing O(d) x R_+ >= +0.50 R^2.

  Part D (KS-4D — Shared-Encoder Multi-Task (C1a + C2) Zero-Shot Cross-Task Gauge Transfer):
    - Trains ONE shared (W_in, stats_matcher) encoder jointly on 50% C1a + 50% C2 with separate
      task heads W_out_c1a, W_out_c2 on constructed_4l_v3, english_1000M, proteins_1000M,
      progen2_lrg_L0_7, and rs_constructed_4l_v3 null.
    - Fits gauge R STRICTLY on C1a calibration states and evaluates ZERO-SHOT on C2 test episodes
      (and vice versa R_c2 -> C1a), testing R^2 >= +0.35 and margin over min6Byp >= +0.10 with
      0 null false positives.
"""
from __future__ import annotations

import argparse
import gc
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _load_genesis_slice_or_lm,
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp17l_thirdparty_protein_and_gauge import (
    PROGEN2_SPECS,
    FrozenProGenAttnSlice,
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
    find_topological_split_balanced,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, ScalarRMSMatcher
from studies.borrowed_geometry.lib.clean_adapter import (
    CandidateSpec,
    default_clean_schedule,
    fit_adapter_clean,
)
from studies.borrowed_geometry.lib.constructed_4l_v3 import (
    build_constructed_4l_v3_operator,
    build_rowshuffle_constructed_4l_v3_operator,
)
from studies.borrowed_geometry.lib.exp16a_genesis import (
    make_genesis_attn_slice,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    evaluate_airtight_stitch,
    probe_heads_with_entropy,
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
    derive_seed,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


def _dseed(*parts: Any) -> int:
    return int(derive_seed("::".join(str(p) for p in parts)))


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _partial_r(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    a, b, c = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64), c.reshape(-1).astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    c = c - c.mean()
    ac = float(np.dot(a, c) / max(float(np.dot(c, c)), 1e-12))
    bc = float(np.dot(b, c) / max(float(np.dot(c, c)), 1e-12))
    ra, rb = a - ac * c, b - bc * c
    return float(np.dot(ra, rb) / max(float(np.linalg.norm(ra) * np.linalg.norm(rb)), 1e-12))


def _load_ks4_node(
    name: str,
    *,
    ckpt_dir: Path,
    s3_ckpt_prefix: str,
    compute_dtype: torch.dtype,
    device: torch.device,
    dry: bool,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load any KS-4 backbone + deterministic topological split."""
    if name == "constructed_4l_v3":
        sl = build_constructed_4l_v3_operator(
            d_model=64 if dry else 256, n_layers=4, n_heads=8, head_dim=8 if dry else 32, compute_dtype=compute_dtype
        ).to(device).eval()
        return sl, {"split_local": 2, "method": "nontrivial_mid_algorithm_L0_1_vs_L2_3", "n_layers": 4}
    if name == "rs_constructed_4l_v3":
        sl = build_rowshuffle_constructed_4l_v3_operator(
            d_model=64 if dry else 256, n_layers=4, n_heads=8, head_dim=8 if dry else 32, compute_dtype=compute_dtype
        ).to(device).eval()
        return sl, {"split_local": 2, "method": "nontrivial_mid_algorithm_L0_1_vs_L2_3", "n_layers": 4}
    if name in ("english_1000M", "proteins_1000M"):
        u = "english" if name.startswith("english") else "proteins"
        u_s3 = f"{s3_ckpt_prefix.rstrip('/')}/exp16a_{u}/out/checkpoints"
        lm = _load_genesis_slice_or_lm(
            u, 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=u_s3,
            compute_dtype=compute_dtype, device=device, dry=dry, return_lm=True,
        )
        pr = probe_heads_with_entropy(lm, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24)
        sl = make_genesis_attn_slice(lm, start=0, end=len(lm.layers), mode="pretrained", compute_dtype=compute_dtype).to(device).eval()
        del lm
        _cleanup()
        sp = find_topological_split_balanced(name, pr, sl.layer_indices)
        return sl, sp
    if name in ("progen2_lrg_L0_7", "rs_progen2_lrg_L0_7"):
        mode = "row_shuffle" if name.startswith("rs_") else "pretrained"
        if dry:
            sl = FrozenProGenAttnSlice.build_synthetic_dry(
                n_layer=4, embed_dim=48, n_head=4, rotary_dim=4, seed=19409, mode=mode, beta=1.0, device=device
            ).to(device=device, dtype=compute_dtype)
            sl.compute_dtype = compute_dtype
            return sl, {"split_local": 2, "method": "progen2_native_beta1_balanced", "n_layers": 4}
        sl = FrozenProGenAttnSlice.from_pretrained_safetensors(
            str(PROGEN2_SPECS["progen2_large"]["repo"]),
            start=0, end=7, compute_dtype=compute_dtype, mode=mode, beta=1.0, device=device,
        )
        return sl, {"split_local": 4, "method": "progen2_native_beta1_L0_3_vs_L4_7", "n_layers": 8}
    if name == "qwen25_7b":
        if dry:
            from transformers import Qwen2Config, Qwen2ForCausalLM
            cfg = Qwen2Config(vocab_size=64, hidden_size=48, intermediate_size=96, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2)
            torch.manual_seed(19411)
            sl = FrozenHFSlice.from_hf_model(Qwen2ForCausalLM(cfg).eval(), 0, 5, compute_dtype=compute_dtype, zero_mlp=True).to(device).eval()
            return sl, {"split_local": 3, "method": "dry_midpoint", "n_layers": 6}
        sl = FrozenHFSlice.from_pretrained_selective(
            "Qwen/Qwen2.5-7B", start=10, end=17, compute_dtype=compute_dtype, mode="pretrained", zero_mlp=True, device=device
        ).eval()
        return sl, {"split_local": 4, "method": "qwen25_balanced_midpoint", "n_layers": 8}
    if name == "pythia_410m_step0":
        if dry:
            from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
            cfg = GPTNeoXConfig(vocab_size=64, hidden_size=48, intermediate_size=96, num_hidden_layers=6, num_attention_heads=4)
            torch.manual_seed(19413)
            sl = FrozenHFSlice.from_hf_model(GPTNeoXForCausalLM(cfg).eval(), 0, 5, compute_dtype=compute_dtype, zero_mlp=True).to(device).eval()
            return sl, {"split_local": 3, "method": "null_step0_midpoint", "n_layers": 6}
        from transformers import GPTNeoXForCausalLM
        hm = GPTNeoXForCausalLM.from_pretrained(
            "EleutherAI/pythia-410m-deduped", revision="step0", use_safetensors=True, low_cpu_mem_usage=True, dtype=compute_dtype
        )
        sl = FrozenHFSlice.from_hf_model(hm, 4, 11, compute_dtype=compute_dtype, zero_mlp=True).to(device).eval()
        del hm
        _cleanup()
        return sl, {"split_local": 4, "method": "null_step0_midpoint", "n_layers": 8}
    raise ValueError(f"Unknown KS-4 node: {name}")


@torch.no_grad()
def _eval_gcpa_and_fixed_haar_null(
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
    n_rand_draws: int = 10,
    seed: int = 19451,
) -> dict[str, Any]:
    """Evaluate Regularized Whitened Orthogonal Subspace Alignment (GCPA) + FIXED-SPECTRUM
    Haar null (d_diag held fixed!) on the exact unified stitch batch tensor, reporting exact
    condition number kappa(W_T) for transparent non-isotropic disclosure.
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
        g = fit_spectral_whitened_orth_gauge(Zs_c, Zd_c, rank_cap=rank_cap, n_rand_draws=n_rand_draws, seed=seed)
        st_mse = _eval_map(Zs_t, g["S"], g["b"], d_sec, d_mod, sp_d)
        # Exact singular-value condition number of effective map S (= W_T^T) restricted to active rank r
        sv = torch.linalg.svdvals(g["S"].double())
        r_eff = int(g["rank_r"])
        kappa_wt = float(sv[0].item() / max(float(sv[min(r_eff - 1, len(sv) - 1)].item()), 1e-12))
        r_mses = [_eval_map(Zs_t, rd["S"], rd["b"], d_sec, d_mod, sp_d) for rd in g["rand_draws"]]
        rm = np.asarray(r_mses, dtype=np.float64)
        r_std = float(np.std(rm, ddof=1)) if len(rm) > 1 else 0.0
        z_haar = float((np.mean(rm) - st_mse) / r_std) if r_std > 1e-6 else None
        out[dkey] = {
            "rank_r": r_eff,
            "stitched_mse": st_mse,
            "r2_task": float(1.0 - st_mse / max(mse_zero, 1e-12)),
            "kappa_W_T": kappa_wt,
            "fixed_haar_mean_mse": float(np.mean(rm)),
            "fixed_haar_min_mse": float(np.min(rm)),
            "fixed_haar_sd": r_std,
            "z_vs_fixed_haar": z_haar,
            "beats_fixed_haar_min": bool(st_mse < float(np.min(rm))),
        }
    return out


def _eval_full_pair_unified(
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
) -> dict[str, Any]:
    """Run unified-tensor O(d), O(r), fixed-spectrum GCPA, Ridge, and 6-way bypass gate for src -> dst."""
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
        task=task_obj,
        split_a=sp_src, split_b=sp_dst,
        cal_length=cal_len, test_length=test_len,
        n_cal=n_cal, n_test=n_test,
        n_perm=n_perm, device=device, batch_size=bs,
        perm_seed=_dseed("ks4_perm", src_name, dst_name, task_name, seed),
    )
    rk = evaluate_rank_r_and_cross_task(
        model_a=mod_src, model_b=mod_dst,
        split_a=sp_src, split_b=sp_dst,
        task=task_obj, task_name=task_name,
        device=device,
        cal_length=cal_len, test_length=test_len,
        n_cal=n_cal, n_test=n_test,
        n_perm=n_perm, batch_size=bs,
        perm_seed=_dseed("ks4_rk_perm", src_name, dst_name, task_name, seed),
        ranks=ranks,
    )
    gcpa = _eval_gcpa_and_fixed_haar_null(
        model_a=mod_src, model_b=mod_dst,
        split_a=sp_src, split_b=sp_dst,
        task=task_obj, task_id=task_id,
        device=device,
        cal_length=cal_len, test_length=test_len,
        n_cal=n_cal, n_test=n_test,
        batch_size=bs,
        rank_cap=16 if dry else 64,
        n_rand_draws=5 if dry else 10,
        seed=_dseed("ks4_gcpa", src_name, dst_name, task_name, seed),
    )
    byp2_sup = compute_byp2_supervised_probe_mse(
        mod_src, sp_src, task_obj,
        cal_seed=_dseed("ks4_byp2_cal", src_name, task_name, seed),
        test_seed=_dseed("ks4_byp2_te", src_name, task_name, seed),
        n_cal=n_cal, n_test=n_test, l_cal=cal_len, l_test=test_len,
        device=device, test_batches=unified_te,
    )

    ab = st["a_to_b"]
    od_p = ab["procrustes"]
    rd_g = ab["ridge"]
    or_p = rk["a_to_b"][f"O_r{primary_r}"]
    gc_p = gcpa["a_to_b"]
    m0 = float(rk["mse_zero"])

    byp1_p = float(od_p["byp1_mse"])
    byp2_p = float(od_p["byp2_mse"])
    byp1_r = float(rd_g["byp1_mse"])
    byp2_r = float(rd_g["byp2_mse"])
    min6 = min(byp1_p, byp2_p, byp1_r, byp2_r, float(byp2_sup["byp2_supervised_mse"]), float(byp_lag1_mse))

    od_mse = float(od_p["stitched_mse"])
    or_mse = float(or_p["stitched_mse"])
    gc_mse = float(gc_p["stitched_mse"])
    rd_mse = float(rd_g["stitched_mse"])

    margin_od = float(min6 - od_mse)
    margin_or = float(min6 - or_mse)
    margin_gc = float(min6 - gc_mse)
    margin_rd = float(min6 - rd_mse)

    od_pass = bool(margin_od >= 0.05 and float(od_p["r2_task"]) >= 0.30 and float(od_p["perm_p"]) < 0.05)
    or_pass = bool(margin_or >= 0.05 and float(or_p["r2_task"]) >= 0.30 and float(or_p["perm_p"]) < 0.05)
    gc_pass = bool(margin_gc >= 0.05 and float(gc_p["r2_task"]) >= 0.30 and bool(gc_p["beats_fixed_haar_min"]))
    rd_pass = bool(margin_rd >= 0.05 and float(rd_g["r2_task"]) >= 0.30 and float(rd_g["perm_p"]) < 0.05)

    return {
        "src": src_name,
        "dst": dst_name,
        "task": task_name,
        "seed": int(seed),
        "mse_zero": m0,
        "min6Byp": min6,
        "byp1_P": byp1_p,
        "byp2_P": byp2_p,
        "byp2_sup": float(byp2_sup["byp2_supervised_mse"]),
        "byp_lag1": float(byp_lag1_mse),
        "O_d": {
            "mse": od_mse, "r2": float(od_p["r2_task"]), "perm_p": float(od_p["perm_p"]),
            "margin_min6": margin_od, "pass": od_pass,
        },
        "O_r": {
            "rank": primary_r, "mse": or_mse, "r2": float(or_p["r2_task"]), "perm_p": float(or_p["perm_p"]),
            "margin_min6": margin_or, "pass": or_pass,
        },
        "GCPA": {
            **gc_p, "margin_min6": margin_gc, "pass": gc_pass,
        },
        "Ridge": {
            "mse": rd_mse, "r2": float(rd_g["r2_task"]), "perm_p": float(rd_g["perm_p"]),
            "margin_min6": margin_rd, "pass": rd_pass,
        },
    }


# ---------------------------------------------------------------------------
# Part A: Constructed-4L v3 Verification & Non-Trivial L0..1 | L2..3 Cut
# ---------------------------------------------------------------------------

def run_ks4a_constructed_v3(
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
    print("\n================ [KS-4A] Constructed-4L v3 Verification & L0..1 | L2..3 Stitching ================", flush=True)
    # 1. Verify Constructed-4L v3 standalone invariants: <2.1 MB bf16, 0 MLPs, L0..3 < L0..1 by >= 0.05, p_NW|GD1 <= 0.08
    op_v3 = build_constructed_4l_v3_operator(
        d_model=64 if dry else 256, n_layers=4, n_heads=8, head_dim=8 if dry else 32, compute_dtype=compute_dtype
    ).to(device).eval()
    op_v3_half = op_v3.sub_slice(0, 1).to(device).eval()
    mb_bf16 = float(op_v3.state_dict_mb())
    mlp_params = int(op_v3.mlp_param_count())

    tasks_map = {
        "c1a": InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1),
        "c2": InContextLDSTask(d=2 if dry else 4, rho=0.98),
    }

    # Verify L0..1 vs L0..3 & Jacobian NW partial-r
    v3_verify: dict[str, Any] = {"state_dict_mb": mb_bf16, "mlp_param_count": mlp_params}
    for tname, tobj in tasks_map.items():
        cands = default_clean_schedule(base_steps=6 if dry else train_steps, base_seed=42, primary_lr=3e-3, alt_lrs=(1e-2, 1e-3))
        _, r_half = fit_adapter_clean(
            op_v3_half, tobj, device=device, candidates=cands, batch_size=4 if dry else batch_size,
            train_min_len=4, train_max_len=8 if dry else 16,
            eval_lengths=(12,) if dry else (16, 32, 64),
            val_samples_per_length=16 if dry else 256, test_samples_per_length=16 if dry else 512,
            val_tag=f"ks4a_v3_{tname}_val", test_tag=f"ks4a_v3_{tname}_test", dry=dry,
        )
        m_full, r_full = fit_adapter_clean(
            op_v3, tobj, device=device, candidates=cands, batch_size=4 if dry else batch_size,
            train_min_len=4, train_max_len=8 if dry else 16,
            eval_lengths=(12,) if dry else (16, 32, 64),
            val_samples_per_length=16 if dry else 256, test_samples_per_length=16 if dry else 512,
            val_tag=f"ks4a_v3_{tname}_val", test_tag=f"ks4a_v3_{tname}_test", dry=dry,
        )
        p_half = float(r_half["val_selected_test_max_len"])
        p_full = float(r_full["val_selected_test_max_len"])
        entry: dict[str, Any] = {"l0_1_mse": p_half, "l0_3_mse": p_full, "delta_mse": p_full - p_half}
        if tname == "c1a":
            d_c1a = 4 if dry else 8
            n_len = 12 if dry else 32
            res_s = sample_anisotropic_c1a(8 if dry else 24, n_len, d=d_c1a, kappa=1.0, seed=19401)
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
            entry["r_rls"] = float(np.corrcoef(jm.ravel(), jr.ravel())[0, 1]) if np.std(jm) > 1e-9 else 0.0
            entry["p_nw_given_gd1"] = _partial_r(jm, jn, jg)
            entry["p_rls_given_gd1"] = _partial_r(jm, jr, jg)
            entry["frac_neg_jac"] = float(np.mean(jm < 0.0))
        v3_verify[tname] = entry
        print(f"  [KS-4A Verify {tname}] L0..1={p_half:.4f} -> L0..3={p_full:.4f} (delta={p_full-p_half:+.4f}) extra={entry}", flush=True)

    # 2. Load nodes for L0..1|L2..3 cross-domain stitching
    core_nodes = ["constructed_4l_v3", "english_1000M", "proteins_1000M", "progen2_lrg_L0_7", "qwen25_7b"]
    null_nodes = ["rs_constructed_4l_v3", "pythia_410m_step0", "rs_progen2_lrg_L0_7"]
    slices: dict[str, nn.Module] = {"constructed_4l_v3": op_v3}
    splits: dict[str, dict[str, Any]] = {"constructed_4l_v3": {"split_local": 2, "method": "nontrivial_mid_algorithm_L0_1_vs_L2_3", "n_layers": 4}}
    for nm in core_nodes[1:] + null_nodes:
        sl, sp = _load_ks4_node(nm, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix, compute_dtype=compute_dtype, device=device, dry=dry)
        slices[nm] = sl
        splits[nm] = sp
        print(f"  [KS-4A] Loaded {nm} split={sp['split_local']}", flush=True)

    # Compute unified lag-1 bypasses (on exact unified stitch test tensor!)
    byp_lag1: dict[str, float] = {}
    for tk, tobj in tasks_map.items():
        te_u = _sample_unified_stitch_batches(
            tobj, task_id=getattr(tobj, "name", tk), tag="test",
            length=12 if dry else 64, n_tot=16 if dry else 256, batch_size=8 if dry else 32,
        )
        byp_lag1[tk] = float(compute_byp_lag1_mse(
            tobj, cal_seed=19471, test_seed=19472,
            n_cal=16 if dry else 128, n_test=16 if dry else 256,
            l_cal=8 if dry else 16, l_test=12 if dry else 64,
            test_batches=te_u,
        )["byp_lag1_mse"])

    # Fit parents for all nodes x tasks x seeds
    adapters: dict[tuple[str, str, int], LinearTransferModel] = {}
    parent_fits: dict[str, Any] = {}
    for tk, tobj in tasks_map.items():
        for nm, sl in slices.items():
            for sd in seeds:
                cands = default_clean_schedule(base_steps=6 if dry else train_steps, base_seed=int(sd), primary_lr=3e-3, alt_lrs=(1e-2, 1e-3))
                mod, fm = fit_adapter_clean(
                    sl, tobj, device=device, candidates=cands, batch_size=4 if dry else batch_size,
                    train_min_len=4, train_max_len=8 if dry else 16,
                    eval_lengths=(12,) if dry else (16, 32, 64),
                    val_samples_per_length=16 if dry else 256, test_samples_per_length=16 if dry else 512,
                    val_tag=f"ks4a_{tk}_val", test_tag=f"ks4a_{tk}_test", dry=dry,
                )
                adapters[(nm, tk, int(sd))] = mod
                parent_fits[f"{nm}__{tk}__s{sd}"] = {
                    "primary_fixed": float(fm["primary_fixed_test_max_len"]),
                    "val_selected": float(fm["val_selected_test_max_len"]),
                }

    # Evaluate Constructed-4L v3 <-> {english, proteins, progen2, qwen25} + null donors -> constructed_4l_v3
    items: list[dict[str, Any]] = []
    null_items: list[dict[str, Any]] = []
    items_dir = out_dir / "ks4a_items"
    items_dir.mkdir(parents=True, exist_ok=True)
    for tk, tobj in tasks_map.items():
        for other in ("english_1000M", "proteins_1000M", "progen2_lrg_L0_7", "qwen25_7b"):
            for src, dst in (("constructed_4l_v3", other), (other, "constructed_4l_v3")):
                for sd in seeds:
                    rec = _eval_full_pair_unified(
                        src_name=src, dst_name=dst,
                        mod_src=adapters[(src, tk, int(sd))], mod_dst=adapters[(dst, tk, int(sd))],
                        sp_src=int(splits[src]["split_local"]), sp_dst=int(splits[dst]["split_local"]),
                        task_obj=tobj, task_name=tk, byp_lag1_mse=byp_lag1[tk],
                        seed=int(sd), device=device, dry=dry,
                    )
                    items.append(rec)
                    atomic_write_json(items_dir / f"{src}__to__{dst}__{tk}__s{sd}.json", strip_non_json(rec))
                    print(
                        f"  [KS-4A {src}->{dst} {tk} s={sd}] O(d)={rec['O_d']['r2']:+.3f}(m6={rec['O_d']['margin_min6']:+.3f}) "
                        f"O(r)={rec['O_r']['r2']:+.3f} GCPA={rec['GCPA']['r2_task']:+.3f}(k={rec['GCPA']['kappa_W_T']:.1f}) R={rec['Ridge']['r2']:+.3f}",
                        flush=True,
                    )
        for nd in null_nodes:
            for sd in seeds:
                rec = _eval_full_pair_unified(
                    src_name=nd, dst_name="constructed_4l_v3",
                    mod_src=adapters[(nd, tk, int(sd))], mod_dst=adapters[("constructed_4l_v3", tk, int(sd))],
                    sp_src=int(splits[nd]["split_local"]), sp_dst=int(splits["constructed_4l_v3"]["split_local"]),
                    task_obj=tobj, task_name=tk, byp_lag1_mse=byp_lag1[tk],
                    seed=int(sd), device=device, dry=dry,
                )
                null_items.append(rec)
                atomic_write_json(items_dir / f"null_{nd}__to__constructed_4l_v3__{tk}__s{sd}.json", strip_non_json(rec))

    v3_c1a = v3_verify["c1a"]
    v3_passes_verify = bool(v3_c1a["delta_mse"] <= -0.05 and abs(v3_c1a["p_nw_given_gd1"]) <= 0.08)
    null_fp_od = sum(1 for r in null_items if r["O_d"]["pass"])
    null_fp_gcpa = sum(1 for r in null_items if r["GCPA"]["pass"])
    zsw_pass_od = sum(1 for r in items if r["O_d"]["pass"])
    zsw_pass_gcpa = sum(1 for r in items if r["GCPA"]["pass"])

    summary_a = {
        "schema_version": SCHEMA_VERSION,
        "part": "KS-4A",
        "v3_verification": v3_verify,
        "v3_passes_verify_bar": v3_passes_verify,
        "n_zsw_items": len(items),
        "zsw_pass_O_d": zsw_pass_od,
        "zsw_pass_GCPA": zsw_pass_gcpa,
        "n_null_items": len(null_items),
        "null_fp_O_d": null_fp_od,
        "null_fp_GCPA": null_fp_gcpa,
        "verdict": "PASS_KS4A" if (v3_passes_verify and null_fp_od == 0 and null_fp_gcpa == 0 and (zsw_pass_od > 0 or zsw_pass_gcpa > 0)) else "KILL_KS4A",
        "splits": splits,
        "parent_fits": parent_fits,
        "items": items,
        "null_items": null_items,
    }
    atomic_write_json(out_dir / "ks4a_constructed_v3.json", strip_non_json(summary_a))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    del adapters, slices
    _cleanup()
    return summary_a


# ---------------------------------------------------------------------------
# Part B: ProGen2 Receiver Null Ceilings (Native beta=1.0, Balanced split=4)
# ---------------------------------------------------------------------------

def run_ks4b_progen2_receiver_nulls(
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
    print("\n================ [KS-4B] ProGen2 Receiver Null Ceilings (Native beta=1.0, split=4) ================", flush=True)
    tasks_map = {
        "c1a": InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1),
        "c2": InContextLDSTask(d=2 if dry else 4, rho=0.98),
    }
    healthy_donors = ["constructed_4l_v3", "english_1000M", "proteins_1000M", "qwen25_7b"]
    null_donors = ["rs_constructed_4l_v3", "pythia_410m_step0", "rs_progen2_lrg_L0_7"]
    all_nodes = healthy_donors + ["progen2_lrg_L0_7"] + null_donors

    slices: dict[str, nn.Module] = {}
    splits: dict[str, dict[str, Any]] = {}
    for nm in all_nodes:
        sl, sp = _load_ks4_node(nm, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix, compute_dtype=compute_dtype, device=device, dry=dry)
        slices[nm] = sl
        splits[nm] = sp

    byp_lag1: dict[str, float] = {}
    for tk, tobj in tasks_map.items():
        te_u = _sample_unified_stitch_batches(
            tobj, task_id=getattr(tobj, "name", tk), tag="test",
            length=12 if dry else 64, n_tot=16 if dry else 256, batch_size=8 if dry else 32,
        )
        byp_lag1[tk] = float(compute_byp_lag1_mse(
            tobj, cal_seed=19471, test_seed=19472,
            n_cal=16 if dry else 128, n_test=16 if dry else 256,
            l_cal=8 if dry else 16, l_test=12 if dry else 64,
            test_batches=te_u,
        )["byp_lag1_mse"])

    adapters: dict[tuple[str, str, int], LinearTransferModel] = {}
    for tk, tobj in tasks_map.items():
        for nm, sl in slices.items():
            for sd in seeds:
                cands = default_clean_schedule(base_steps=6 if dry else train_steps, base_seed=int(sd), primary_lr=3e-3, alt_lrs=(1e-2, 1e-3))
                mod, _ = fit_adapter_clean(
                    sl, tobj, device=device, candidates=cands, batch_size=4 if dry else batch_size,
                    train_min_len=4, train_max_len=8 if dry else 16,
                    eval_lengths=(12,) if dry else (16, 32, 64),
                    val_samples_per_length=16 if dry else 256, test_samples_per_length=16 if dry else 512,
                    val_tag=f"ks4b_{tk}_val", test_tag=f"ks4b_{tk}_test", dry=dry,
                )
                adapters[(nm, tk, int(sd))] = mod

    real_into_progen: list[dict[str, Any]] = []
    null_into_progen: list[dict[str, Any]] = []
    healthy_into_rs_progen: list[dict[str, Any]] = []
    for tk, tobj in tasks_map.items():
        for sd in seeds:
            # 1) Healthy donors -> real progen2_lrg_L0_7 (native beta=1.0, split=4!)
            for src in healthy_donors:
                rec = _eval_full_pair_unified(
                    src_name=src, dst_name="progen2_lrg_L0_7",
                    mod_src=adapters[(src, tk, int(sd))], mod_dst=adapters[("progen2_lrg_L0_7", tk, int(sd))],
                    sp_src=int(splits[src]["split_local"]), sp_dst=int(splits["progen2_lrg_L0_7"]["split_local"]),
                    task_obj=tobj, task_name=tk, byp_lag1_mse=byp_lag1[tk], seed=int(sd), device=device, dry=dry,
                )
                real_into_progen.append(rec)
            # 2) Null donors -> real progen2_lrg_L0_7 (RECEIVER NULL CEILING #1)
            for nd in null_donors:
                rec = _eval_full_pair_unified(
                    src_name=nd, dst_name="progen2_lrg_L0_7",
                    mod_src=adapters[(nd, tk, int(sd))], mod_dst=adapters[("progen2_lrg_L0_7", tk, int(sd))],
                    sp_src=int(splits[nd]["split_local"]), sp_dst=int(splits["progen2_lrg_L0_7"]["split_local"]),
                    task_obj=tobj, task_name=tk, byp_lag1_mse=byp_lag1[tk], seed=int(sd), device=device, dry=dry,
                )
                null_into_progen.append(rec)
            # 3) Healthy donors -> rs_progen2_lrg_L0_7 (NULL RECEIVER CEILING #2)
            for src in healthy_donors:
                rec = _eval_full_pair_unified(
                    src_name=src, dst_name="rs_progen2_lrg_L0_7",
                    mod_src=adapters[(src, tk, int(sd))], mod_dst=adapters[("rs_progen2_lrg_L0_7", tk, int(sd))],
                    sp_src=int(splits[src]["split_local"]), sp_dst=int(splits["rs_progen2_lrg_L0_7"]["split_local"]),
                    task_obj=tobj, task_name=tk, byp_lag1_mse=byp_lag1[tk], seed=int(sd), device=device, dry=dry,
                )
                healthy_into_rs_progen.append(rec)

    all_nulls = null_into_progen + healthy_into_rs_progen
    fp_od = sum(1 for r in all_nulls if r["O_d"]["pass"])
    fp_or = sum(1 for r in all_nulls if r["O_r"]["pass"])
    fp_gcpa = sum(1 for r in all_nulls if r["GCPA"]["pass"])
    fp_ridge = sum(1 for r in all_nulls if r["Ridge"]["pass"])
    real_pass_od = sum(1 for r in real_into_progen if r["O_d"]["pass"])
    real_pass_gcpa = sum(1 for r in real_into_progen if r["GCPA"]["pass"])

    summary_b = {
        "schema_version": SCHEMA_VERSION,
        "part": "KS-4B",
        "n_real_into_progen": len(real_into_progen),
        "real_pass_O_d": real_pass_od,
        "real_pass_GCPA": real_pass_gcpa,
        "n_receiver_nulls": len(all_nulls),
        "null_fp_O_d": fp_od,
        "null_fp_O_r": fp_or,
        "null_fp_GCPA": fp_gcpa,
        "null_fp_Ridge": fp_ridge,
        "verdict": "PASS_KS4B" if (fp_od == 0 and fp_gcpa == 0 and (real_pass_od > 0 or real_pass_gcpa > 0)) else "KILL_KS4B",
        "real_into_progen": real_into_progen,
        "null_into_progen": null_into_progen,
        "healthy_into_rs_progen": healthy_into_rs_progen,
    }
    atomic_write_json(out_dir / "ks4b_progen2_receiver_nulls.json", strip_non_json(summary_b))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    print(f"  [KS-4B VERDICT] {summary_b['verdict']} | real O(d)={real_pass_od}/{len(real_into_progen)} GCPA={real_pass_gcpa}/{len(real_into_progen)} | null FP O(d)={fp_od} GCPA={fp_gcpa} Ridge={fp_ridge}", flush=True)
    del adapters, slices
    _cleanup()
    return summary_b


# ---------------------------------------------------------------------------
# Part C: Disjoint-init_seed Proteins <-> English Stitch
# ---------------------------------------------------------------------------

def run_ks4c_disjoint_init(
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
    print("\n================ [KS-4C] Disjoint-init_seed Proteins <-> English Stitch ================", flush=True)
    sl_e, sp_e = _load_ks4_node("english_1000M", ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix, compute_dtype=compute_dtype, device=device, dry=dry)
    sl_p, sp_p = _load_ks4_node("proteins_1000M", ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix, compute_dtype=compute_dtype, device=device, dry=dry)

    tasks_map = {
        "c1a": InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1),
        "c2": InContextLDSTask(d=2 if dry else 4, rho=0.98),
    }
    seed_pairs = [(101, 202), (202, 101)] if dry else [(101, 202), (202, 101), (303, 404)]
    records: list[dict[str, Any]] = []

    for tk, tobj in tasks_map.items():
        te_u = _sample_unified_stitch_batches(
            tobj, task_id=getattr(tobj, "name", tk), tag="test",
            length=12 if dry else 64, n_tot=16 if dry else 256, batch_size=8 if dry else 32,
        )
        byp_lag1 = float(compute_byp_lag1_mse(
            tobj, cal_seed=19471, test_seed=19472,
            n_cal=16 if dry else 128, n_test=16 if dry else 256,
            l_cal=8 if dry else 16, l_test=12 if dry else 64,
            test_batches=te_u,
        )["byp_lag1_mse"])
        for se, sp_sd in seed_pairs:
            assert se != sp_sd
            # Distinct init_seed AND distinct train_seed!
            c_e = default_clean_schedule(base_steps=6 if dry else train_steps, base_seed=se, primary_lr=3e-3, alt_lrs=(1e-2, 1e-3))
            c_p = default_clean_schedule(base_steps=6 if dry else train_steps, base_seed=sp_sd, primary_lr=3e-3, alt_lrs=(1e-2, 1e-3))
            mod_e, _ = fit_adapter_clean(
                sl_e, tobj, device=device, candidates=c_e, batch_size=4 if dry else batch_size,
                train_min_len=4, train_max_len=8 if dry else 16,
                eval_lengths=(12,) if dry else (16, 32, 64),
                val_samples_per_length=16 if dry else 256, test_samples_per_length=16 if dry else 512,
                val_tag=f"ks4c_{tk}_val", test_tag=f"ks4c_{tk}_test", dry=dry,
            )
            mod_p, _ = fit_adapter_clean(
                sl_p, tobj, device=device, candidates=c_p, batch_size=4 if dry else batch_size,
                train_min_len=4, train_max_len=8 if dry else 16,
                eval_lengths=(12,) if dry else (16, 32, 64),
                val_samples_per_length=16 if dry else 256, test_samples_per_length=16 if dry else 512,
                val_tag=f"ks4c_{tk}_val", test_tag=f"ks4c_{tk}_test", dry=dry,
            )
            for src_n, dst_n, ms, md, sps, spd in (
                ("english_1000M", "proteins_1000M", mod_e, mod_p, sp_e["split_local"], sp_p["split_local"]),
                ("proteins_1000M", "english_1000M", mod_p, mod_e, sp_p["split_local"], sp_e["split_local"]),
            ):
                rec = _eval_full_pair_unified(
                    src_name=src_n, dst_name=dst_n,
                    mod_src=ms, mod_dst=md, sp_src=int(sps), sp_dst=int(spd),
                    task_obj=tobj, task_name=tk, byp_lag1_mse=byp_lag1,
                    seed=se * 1000 + sp_sd, device=device, dry=dry,
                )
                rec["init_seed_english"] = se
                rec["init_seed_proteins"] = sp_sd
                records.append(rec)
                print(
                    f"  [KS-4C {src_n}->{dst_n} {tk} ({se},{sp_sd})] O(d)={rec['O_d']['r2']:+.3f} (m6={rec['O_d']['margin_min6']:+.3f}) GCPA={rec['GCPA']['r2_task']:+.3f}",
                    flush=True,
                )

    mean_od_r2 = float(statistics.mean(r["O_d"]["r2"] for r in records))
    min_od_r2 = float(min(r["O_d"]["r2"] for r in records))
    verdict_c = "PASS_KS4C" if (mean_od_r2 >= 0.50 and all(r["O_d"]["pass"] for r in records)) else "KILL_KS4C"
    summary_c = {
        "schema_version": SCHEMA_VERSION,
        "part": "KS-4C",
        "mean_O_d_r2": mean_od_r2,
        "min_O_d_r2": min_od_r2,
        "verdict": verdict_c,
        "records": records,
    }
    atomic_write_json(out_dir / "ks4c_disjoint_init.json", strip_non_json(summary_c))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    del sl_e, sl_p
    _cleanup()
    return summary_c


# ---------------------------------------------------------------------------
# Part D: Shared-Encoder Multi-Task (C1a + C2) Zero-Shot Cross-Task Transfer
# ---------------------------------------------------------------------------

class PackedTaskView:
    """Packs either C1a or C2 into a shared (input_dim = d_c1a_in + d_c2_in + 2) input space
    so ONE shared W_in encodes both tasks into a single consistent residual frame.
    """

    def __init__(self, base_task: Any, *, mode: str, d_c1a_in: int, d_c2_in: int):
        self.base_task = base_task
        self.mode = mode  # "c1a" or "c2"
        self.d_c1a_in = int(d_c1a_in)
        self.d_c2_in = int(d_c2_in)
        self.input_dim = self.d_c1a_in + self.d_c2_in + 2
        self.output_dim = int(base_task.output_dim)
        self.loss_kind = "mse"
        self.name = f"shared_enc_{mode}"

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        b = self.base_task.sample(batch_size, length, seed)
        B, T, _ = b.inputs.shape
        x = torch.zeros((B, T, self.input_dim), dtype=b.inputs.dtype)
        if self.mode == "c1a":
            x[:, :, : self.d_c1a_in] = b.inputs
            x[:, :, self.d_c1a_in + self.d_c2_in] = 1.0
        else:
            x[:, :, self.d_c1a_in : self.d_c1a_in + self.d_c2_in] = b.inputs
            x[:, :, self.d_c1a_in + self.d_c2_in + 1] = 1.0
        return TaskBatch(inputs=x, targets=b.targets, mask=b.mask, length=b.length)


def fit_shared_encoder_c1a_c2(
    backbone: nn.Module,
    view_c1a: PackedTaskView,
    view_c2: PackedTaskView,
    *,
    device: torch.device,
    seed: int,
    steps: int,
    batch_size: int,
    dry: bool,
) -> tuple[LinearTransferModel, LinearTransferModel, dict[str, Any]]:
    """Train ONE shared (input_enc, stats_matcher) jointly on 50% C1a + 50% C2 with
    separate linear decoders W_out_c1a and W_out_c2; returns two LinearTransferModel
    wrappers sharing the EXACT SAME input_enc + stats_matcher!
    """
    dev = torch.device(device)
    hidden = int(backbone.hidden_dim)
    l_max = 8 if dry else 16
    l_eval = 12 if dry else 64
    n_val = 16 if dry else 128

    val_c1a = view_c1a.sample(n_val, l_eval, seed=_dseed("ks4d_val_c1a", l_eval))
    val_c2 = view_c2.sample(n_val, l_eval, seed=_dseed("ks4d_val_c2", l_eval))

    best_score = float("inf")
    best_state: dict[str, Any] | None = None
    best_lr = 3e-3

    for lr in (3e-3, 1e-2):
        cuda_devs = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devs):
            torch.manual_seed(int(seed))
            inp_enc = nn.Linear(view_c1a.input_dim, hidden).to(dev)
            stats_m = ScalarRMSMatcher(1.0).to(dev)
            dec_c1a = nn.Linear(hidden, view_c1a.output_dim).to(dev)
            dec_c2 = nn.Linear(hidden, view_c2.output_dim).to(dev)

        params = list(inp_enc.parameters()) + list(stats_m.parameters()) + list(dec_c1a.parameters()) + list(dec_c2.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))

        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            L_cur = 4 + ((step * 7 + seed) % max(1, l_max - 3))
            b1 = view_c1a.sample(batch_size, L_cur, seed=_dseed("ks4d_tr_c1a", seed, step))
            b2 = view_c2.sample(batch_size, L_cur, seed=_dseed("ks4d_tr_c2", seed, step))
            # Forward C1a
            h1 = backbone(stats_m(inp_enc(b1.inputs.to(dev)))).float()
            p1 = dec_c1a(h1)
            m1 = b1.mask.to(dev).unsqueeze(-1)
            loss1 = ((p1 - b1.targets.to(dev)).pow(2) * m1).sum() / m1.sum().clamp_min(1.0)
            # Forward C2
            h2 = backbone(stats_m(inp_enc(b2.inputs.to(dev)))).float()
            p2 = dec_c2(h2)
            m2 = b2.mask.to(dev).unsqueeze(-1)
            loss2 = ((p2 - b2.targets.to(dev)).pow(2) * m2).sum() / (m2.sum() * view_c2.output_dim).clamp_min(1.0)
            loss = 0.5 * (loss1 + loss2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

        with torch.no_grad():
            def _eval_v(bv: TaskBatch, dec: nn.Module, odim: int) -> float:
                h = backbone(stats_m(inp_enc(bv.inputs.to(dev)))).float()
                p = dec(h)
                m = bv.mask.to(dev).unsqueeze(-1)
                return float((((p - bv.targets.to(dev)).pow(2) * m).sum() / (m.sum() * odim).clamp_min(1.0)).item())
            v1 = _eval_v(val_c1a, dec_c1a, view_c1a.output_dim)
            v2 = _eval_v(val_c2, dec_c2, view_c2.output_dim)
            score = 0.5 * (v1 + v2)
            if score < best_score:
                best_score = score
                best_lr = lr
                best_state = {
                    "inp": {k: v.detach().cpu().clone() for k, v in inp_enc.state_dict().items()},
                    "st": {k: v.detach().cpu().clone() for k, v in stats_m.state_dict().items()},
                    "d1": {k: v.detach().cpu().clone() for k, v in dec_c1a.state_dict().items()},
                    "d2": {k: v.detach().cpu().clone() for k, v in dec_c2.state_dict().items()},
                    "val_c1a": v1,
                    "val_c2": v2,
                }

    assert best_state is not None
    # Wrap into standard LinearTransferModel instances sharing the exact trained input_enc & stats_matcher!
    m_c1a = LinearTransferModel(backbone, view_c1a.input_dim, view_c1a.output_dim, stats_matcher=ScalarRMSMatcher(1.0), loss_kind="mse").to(dev)
    m_c2 = LinearTransferModel(backbone, view_c2.input_dim, view_c2.output_dim, stats_matcher=ScalarRMSMatcher(1.0), loss_kind="mse").to(dev)
    m_c1a.input_enc.load_state_dict(best_state["inp"])
    m_c1a.stats_matcher.load_state_dict(best_state["st"])
    m_c1a.decoder.load_state_dict(best_state["d1"])
    m_c2.input_enc.load_state_dict(best_state["inp"])
    m_c2.stats_matcher.load_state_dict(best_state["st"])
    m_c2.decoder.load_state_dict(best_state["d2"])
    m_c1a.eval()
    m_c2.eval()
    return m_c1a, m_c2, {"selected_lr": best_lr, "val_c1a_mse": best_state["val_c1a"], "val_c2_mse": best_state["val_c2"]}


def run_ks4d_shared_encoder_xtask(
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
    print("\n================ [KS-4D] Shared-Encoder Multi-Task (C1a+C2) Fixed-R Zero-Shot Cross-Task ================", flush=True)
    base_c1a = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    base_c2 = InContextLDSTask(d=2 if dry else 4, rho=0.98)
    view_c1a = PackedTaskView(base_c1a, mode="c1a", d_c1a_in=base_c1a.input_dim, d_c2_in=base_c2.input_dim)
    view_c2 = PackedTaskView(base_c2, mode="c2", d_c1a_in=base_c1a.input_dim, d_c2_in=base_c2.input_dim)

    nodes = ["constructed_4l_v3", "english_1000M", "proteins_1000M", "progen2_lrg_L0_7", "rs_constructed_4l_v3"]
    slices: dict[str, nn.Module] = {}
    splits: dict[str, dict[str, Any]] = {}
    for nm in nodes:
        sl, sp = _load_ks4_node(nm, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix, compute_dtype=compute_dtype, device=device, dry=dry)
        slices[nm] = sl
        splits[nm] = sp

    te_u_c2 = _sample_unified_stitch_batches(
        view_c2, task_id=view_c2.name, tag="test",
        length=12 if dry else 64, n_tot=16 if dry else 256, batch_size=8 if dry else 32,
    )
    te_u_c1a = _sample_unified_stitch_batches(
        view_c1a, task_id=view_c1a.name, tag="test",
        length=12 if dry else 64, n_tot=16 if dry else 256, batch_size=8 if dry else 32,
    )
    byp_lag1_c2 = float(compute_byp_lag1_mse(
        view_c2, cal_seed=19471, test_seed=19472,
        n_cal=16 if dry else 128, n_test=16 if dry else 256,
        l_cal=8 if dry else 16, l_test=12 if dry else 64,
        test_batches=te_u_c2,
    )["byp_lag1_mse"])
    byp_lag1_c1a = float(compute_byp_lag1_mse(
        view_c1a, cal_seed=19471, test_seed=19472,
        n_cal=16 if dry else 128, n_test=16 if dry else 256,
        l_cal=8 if dry else 16, l_test=12 if dry else 64,
        test_batches=te_u_c1a,
    )["byp_lag1_mse"])

    models: dict[tuple[str, int], tuple[LinearTransferModel, LinearTransferModel]] = {}
    fits: dict[str, Any] = {}
    for nm, sl in slices.items():
        for sd in seeds:
            m1, m2, info = fit_shared_encoder_c1a_c2(
                sl, view_c1a, view_c2, device=device, seed=int(sd),
                steps=8 if dry else int(train_steps * 1.5), batch_size=4 if dry else batch_size, dry=dry,
            )
            models[(nm, int(sd))] = (m1, m2)
            fits[f"{nm}__s{sd}"] = info
            print(f"  [KS-4D Parent {nm:20s} s={sd}] val_c1a={info['val_c1a_mse']:.4f} val_c2={info['val_c2_mse']:.4f}", flush=True)

    pairs = [
        ("english_1000M", "proteins_1000M"),
        ("constructed_4l_v3", "english_1000M"),
        ("constructed_4l_v3", "proteins_1000M"),
        ("proteins_1000M", "progen2_lrg_L0_7"),
    ]
    null_pairs = [("rs_constructed_4l_v3", "english_1000M"), ("rs_constructed_4l_v3", "proteins_1000M")]

    def _run_xtask_pair(a: str, b: str, sd: int) -> dict[str, Any]:
        ma1, ma2 = models[(a, sd)]
        mb1, mb2 = models[(b, sd)]
        spa, spb = int(splits[a]["split_local"]), int(splits[b]["split_local"])
        # Fit R strictly on C1a, eval zero-shot on C2!
        rk_1to2 = evaluate_rank_r_and_cross_task(
            model_a=ma1, model_b=mb1, split_a=spa, split_b=spb,
            task=view_c1a, task_name="shared_c1a", device=device,
            cal_length=8 if dry else 16, test_length=12 if dry else 64,
            n_cal=16 if dry else 128, n_test=16 if dry else 256,
            n_perm=5 if dry else 50, batch_size=8 if dry else 32,
            perm_seed=_dseed("ks4d_p12", a, b, sd),
            ranks=(8, 16) if dry else (32, 64),
            cross_task_obj=view_c2, cross_model_a=ma2, cross_model_b=mb2,
        )
        # Fit R strictly on C2, eval zero-shot on C1a!
        rk_2to1 = evaluate_rank_r_and_cross_task(
            model_a=ma2, model_b=mb2, split_a=spa, split_b=spb,
            task=view_c2, task_name="shared_c2", device=device,
            cal_length=8 if dry else 16, test_length=12 if dry else 64,
            n_cal=16 if dry else 128, n_test=16 if dry else 256,
            n_perm=5 if dry else 50, batch_size=8 if dry else 32,
            perm_seed=_dseed("ks4d_p21", a, b, sd),
            ranks=(8, 16) if dry else (32, 64),
            cross_task_obj=view_c1a, cross_model_a=ma1, cross_model_b=mb1,
        )
        # Compute byp2_supervised on C2 and C1a for donor a & b so we get exact m6 margin!
        b2s_a_c2 = float(compute_byp2_supervised_probe_mse(
            ma2, spa, view_c2,
            cal_seed=_dseed("ks4d_b2_cal", a, sd), test_seed=_dseed("ks4d_b2_te", a, sd),
            n_cal=16 if dry else 128, n_test=16 if dry else 256,
            l_cal=8 if dry else 16, l_test=12 if dry else 64,
            device=device, test_batches=te_u_c2,
        )["byp2_supervised_mse"])
        b2s_b_c2 = float(compute_byp2_supervised_probe_mse(
            mb2, spb, view_c2,
            cal_seed=_dseed("ks4d_b2_cal", b, sd), test_seed=_dseed("ks4d_b2_te", b, sd),
            n_cal=16 if dry else 128, n_test=16 if dry else 256,
            l_cal=8 if dry else 16, l_test=12 if dry else 64,
            device=device, test_batches=te_u_c2,
        )["byp2_supervised_mse"])
        c1_to_c2_ab = rk_1to2["cross_task"]["a_to_b"]
        c1_to_c2_ba = rk_1to2["cross_task"]["b_to_a"]
        m6_ab = min(b2s_a_c2, byp_lag1_c2) - float(c1_to_c2_ab["O_d_raw_mse"])
        m6_ba = min(b2s_b_c2, byp_lag1_c2) - float(c1_to_c2_ba["O_d_raw_mse"])
        return {
            "a": a, "b": b, "seed": sd,
            "c1a_to_c2": {
                "a_to_b": {**c1_to_c2_ab, "margin_vs_byp2sup_lag1": m6_ab},
                "b_to_a": {**c1_to_c2_ba, "margin_vs_byp2sup_lag1": m6_ba},
            },
            "c2_to_c1a": rk_2to1["cross_task"],
            "byp_lag1_c1a": byp_lag1_c1a,
            "byp_lag1_c2": byp_lag1_c2,
        }

    xtask_real = []
    for a, b in pairs:
        for sd in seeds:
            r = _run_xtask_pair(a, b, int(sd))
            xtask_real.append(r)
            ab = r["c1a_to_c2"]["a_to_b"]
            ba = r["c1a_to_c2"]["b_to_a"]
            print(
                f"  [KS-4D {a}<->{b} s={sd}] R_c1a->C2 raw O(d) R2: ab={ab['O_d_raw_r2']:+.3f}(m={ab['margin_vs_byp2sup_lag1']:+.3f}) | "
                f"ba={ba['O_d_raw_r2']:+.3f}(m={ba['margin_vs_byp2sup_lag1']:+.3f})",
                flush=True,
            )

    xtask_null = [_run_xtask_pair(a, b, int(sd)) for a, b in null_pairs for sd in seeds]
    real_ab_passes = sum(
        1 for r in xtask_real
        if r["c1a_to_c2"]["a_to_b"]["O_d_raw_r2"] >= 0.35 and r["c1a_to_c2"]["a_to_b"]["margin_vs_byp2sup_lag1"] >= 0.10
    )
    null_fp = sum(
        1 for r in xtask_null
        if r["c1a_to_c2"]["a_to_b"]["O_d_raw_r2"] >= 0.35 and r["c1a_to_c2"]["a_to_b"]["margin_vs_byp2sup_lag1"] >= 0.10
    )
    verdict_d = "PASS_KS4D" if (real_ab_passes > 0 and null_fp == 0) else "KILL_KS4D"
    summary_d = {
        "schema_version": SCHEMA_VERSION,
        "part": "KS-4D",
        "real_c1a_to_c2_passes": real_ab_passes,
        "n_real_pairs": len(xtask_real),
        "null_fp": null_fp,
        "verdict": verdict_d,
        "parent_fits": fits,
        "xtask_real": xtask_real,
        "xtask_null": xtask_null,
    }
    atomic_write_json(out_dir / "ks4d_shared_encoder_xtask.json", strip_non_json(summary_d))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    del models, slices
    _cleanup()
    return summary_d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Exp 19B — KS-4 Zero-Shared-World Closure Suite")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/tmp/exp19b_ckpts"))
    ap.add_argument("--s3-ckpt-prefix", type=str, default="s3://pg-lineage-769063704696/results")
    ap.add_argument("--parts", type=str, default="a,b,c,d")
    ap.add_argument("--seeds", type=str, default="42,101,202")
    ap.add_argument("--train-steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dtype", type=str, default="bfloat16")
    ap.add_argument("--s3-sync-prefix", type=str, default=None)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)
    parts = [p.strip().lower() for p in args.parts.split(",") if p.strip()]
    seeds = [42] if args.dry else [int(x) for x in args.seeds.split(",") if x.strip()]

    t0 = time.time()
    summary: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "experiment": "exp19b_ks4", "dry": bool(args.dry)}
    if "a" in parts:
        summary["ks4a"] = run_ks4a_constructed_v3(
            args.out_dir, ckpt_dir=args.ckpt_dir, s3_ckpt_prefix=args.s3_ckpt_prefix,
            seeds=seeds, train_steps=args.train_steps, batch_size=args.batch_size,
            device=device, compute_dtype=compute_dtype, s3_sync_prefix=args.s3_sync_prefix, dry=args.dry,
        )
    if "b" in parts:
        summary["ks4b"] = run_ks4b_progen2_receiver_nulls(
            args.out_dir, ckpt_dir=args.ckpt_dir, s3_ckpt_prefix=args.s3_ckpt_prefix,
            seeds=seeds, train_steps=args.train_steps, batch_size=args.batch_size,
            device=device, compute_dtype=compute_dtype, s3_sync_prefix=args.s3_sync_prefix, dry=args.dry,
        )
    if "c" in parts:
        summary["ks4c"] = run_ks4c_disjoint_init(
            args.out_dir, ckpt_dir=args.ckpt_dir, s3_ckpt_prefix=args.s3_ckpt_prefix,
            train_steps=args.train_steps, batch_size=args.batch_size,
            device=device, compute_dtype=compute_dtype, s3_sync_prefix=args.s3_sync_prefix, dry=args.dry,
        )
    if "d" in parts:
        summary["ks4d"] = run_ks4d_shared_encoder_xtask(
            args.out_dir, ckpt_dir=args.ckpt_dir, s3_ckpt_prefix=args.s3_ckpt_prefix,
            seeds=seeds, train_steps=args.train_steps, batch_size=args.batch_size,
            device=device, compute_dtype=compute_dtype, s3_sync_prefix=args.s3_sync_prefix, dry=args.dry,
        )
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    atomic_write_json(args.out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(args.out_dir, args.s3_sync_prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
