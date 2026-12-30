#!/usr/bin/env python3
"""Exp 18D — Surgical Mechanistic Closeout (2 Clean Parts, ~20 min on 1 GPU):

  Part A: Prospective Weight-Only Anti-Copy Kill-Test on Pure-MHA Pythia-410M (0%-MLP C1a, n=3):
    Tests our falsifiable prediction from Exp 18A's weight autopsy (p=0.000276):
    when all 50 positive English Induction + PrevToken heads are wiped (`tierB_eng_wipe`),
    continuous linear adapters survive via sign-flipped negative-identity Copy-Suppression
    heads (`tr(W_Q_nr^T W_K_nr) < 0`). Deleting ONLY the top-8 (and top-16) weight-only
    negative-`tr_QK_nr` surviving heads on top of `tierB_eng_wipe` is compared head-to-head
    against matched-count random surviving head deletions (`n=3` draws each) and `RowShuffle`.

  Part B: 3rd-Party Salesforce ProGen2 True Early-Layer Topological Cut (Exp 18C v2 Add-On):
    Tests `progen2_medium L0..11` (`split=5`, cutting strictly between `l1=1` and `l2=10`
    from `progen2_phi_fixed.json`) AND `progen2_large L0..7` (`split=3`, `l1=2 | l2=4`)
    stitched bidirectionally with `feynman_v2 (split=1)` and `english_1000M (split=7)`
    under the exact Exp 18C v2 6-way bypass gate (`byp1_P/R`, `byp2_P/R`, `byp2_sup`, `byp_lag1`)
    for both full-ambient `O(d) x R_+` and active-subspace `O(r) x R_+`, plus hard null
    `rowshuffle_progen2_medium`.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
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

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _load_genesis_slice_or_lm,
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp17l_thirdparty_protein_and_gauge import (
    PROGEN2_SPECS,
    FrozenProGenAttnSlice,
)
from studies.borrowed_geometry.experiments.exp18a_ablate_retrain_killtest import (
    MODEL_SPECS,
    load_or_compute_english_probe,
)
from studies.borrowed_geometry.experiments.exp18c_zero_shared_world_closure import (
    SUBSPACE_RANKS,
    compute_byp2_supervised_probe_mse,
    compute_byp_lag1_mse,
    evaluate_rank_r_and_cross_task,
    find_topological_split_balanced,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice
from studies.borrowed_geometry.lib.clean_adapter import (
    HeadAblationContext,
    default_clean_schedule,
    fit_adapter_clean,
)
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import build_feynman_v2_operator
from studies.borrowed_geometry.lib.exp16a_genesis import make_genesis_attn_slice
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    evaluate_airtight_stitch,
    probe_heads_with_entropy,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
)


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def rank_surviving_anticopy_heads_pythia(
    backbone: FrozenHFSlice,
    wiped_heads: set[tuple[int, int]],
) -> list[dict[str, Any]]:
    """Rank surviving Pythia/GPTNeoX heads strictly from frozen raw weights (0 forward passes!)
    by most-negative non-rotary ``tr(W_Q_nr^T W_K_nr)`` and combined ``-(tr_QK_nr + tr_OV)``.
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
        qkv = attn.query_key_value.weight.detach().double().cpu().view(n_h, 3, hd, d_model)
        Wo = attn.dense.weight.detach().double().cpu().view(d_model, n_h, hd)
        for H in range(n_h):
            if (int(gL), int(H)) in wiped_heads:
                continue
            Wq, Wk, Wv, Wo_h = qkv[H, 0], qkv[H, 1], qkv[H, 2], Wo[:, H, :]
            M_nr = Wq[rot_d:].T @ Wk[rot_d:]
            tr_qk = float(torch.trace(M_nr) / (Wq[rot_d:].norm() * Wk[rot_d:].norm() + 1e-12))
            tr_ov = float(torch.trace(Wo_h @ Wv) / (Wo_h.norm() * Wv.norm() + 1e-12))
            rows.append({
                "layer": int(gL),
                "head": int(H),
                "tr_qk_nr": tr_qk,
                "tr_ov": tr_ov,
                "anti_sum": float(-(tr_qk + tr_ov)),
            })
    rows.sort(key=lambda r: (r["tr_qk_nr"], r["tr_ov"], r["layer"], r["head"]))
    return rows


def run_part_a_pythia_anticopy(
    out_dir: Path,
    *,
    seeds: Sequence[int],
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    dry: bool,
) -> dict[str, Any]:
    print("\n================ [Exp18D Part A] Pythia-410M Prospective Anti-Copy Kill-Test ================", flush=True)
    if dry:
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        cfg = GPTNeoXConfig(vocab_size=64, hidden_size=32, num_hidden_layers=6, num_attention_heads=4, intermediate_size=64)
        torch.manual_seed(18401)
        hm = GPTNeoXForCausalLM(cfg).eval()
        bb = FrozenHFSlice.from_hf_model(hm, 1, 4, compute_dtype=compute_dtype, zero_mlp=True).to(device).eval()
        bb_rs = FrozenHFSlice.from_hf_model(hm, 1, 4, compute_dtype=compute_dtype, mode="row_shuffle", zero_mlp=True).to(device).eval()
        eng_heads = [{"layer": gL, "head": h, "induction": 0.2 if h == 0 else 0.01, "prev_token": 0.01} for gL in range(1, 5) for h in range(4)]
        wiped = sorted([(h["layer"], h["head"]) for h in eng_heads if h["induction"] > 0.05 or h["prev_token"] > 0.10])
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
    ranked_surv = rank_surviving_anticopy_heads_pythia(bb, wiped_set)
    k8 = min(8, max(1, len(ranked_surv) // 3))
    k16 = min(16, max(2, len(ranked_surv) // 2))
    anti_k8 = [(r["layer"], r["head"]) for r in ranked_surv[:k8]]
    anti_k16 = [(r["layer"], r["head"]) for r in ranked_surv[:k16]]
    surv_pool = [(r["layer"], r["head"]) for r in ranked_surv]

    print(f"  [Part A] tierB_wiped={len(wiped)}H | top-{k8} anti-copy (by trQK_nr): {anti_k8}", flush=True)
    arms: list[tuple[str, nn.Module, list[tuple[int, int]]]] = [
        ("k0_intact", bb, []),
        ("tierB_eng_wipe", bb, list(wiped)),
        (f"tierB_plus_anticopy_k{k8}", bb, sorted(wiped_set | set(anti_k8))),
        (f"tierB_plus_anticopy_k{k16}", bb, sorted(wiped_set | set(anti_k16))),
        ("row_shuffle", bb_rs, []),
    ]
    n_rand = 1 if dry else 3
    for di in range(n_rand):
        rng = random.Random(18450 + 37 * di)
        rk8 = rng.sample(surv_pool, k8)
        rk16 = rng.sample(surv_pool, k16)
        arms.append((f"tierB_plus_rand_k{k8}_d{di}", bb, sorted(wiped_set | set(rk8))))
        arms.append((f"tierB_plus_rand_k{k16}_d{di}", bb, sorted(wiped_set | set(rk16))))

    task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    l_test = 32 if dry else 64
    records: list[dict[str, Any]] = []
    for sd in seeds:
        for aname, cur_bb, ab_heads in arms:
            cands = default_clean_schedule(
                base_steps=4 if dry else 1000, base_seed=int(sd), primary_lr=3e-3, alt_lrs=(1e-2, 1e-3)
            )
            with HeadAblationContext(cur_bb, ab_heads, mode="zero", use_global_indices=True):
                _, fit_meta = fit_adapter_clean(
                    backbone=cur_bb, task=task, device=device, candidates=cands,
                    batch_size=4 if dry else 32, train_min_len=16, train_max_len=16,
                    eval_lengths=(16, l_test),
                    val_samples_per_length=16 if dry else 256,
                    test_samples_per_length=16 if dry else 512,
                    val_tag=f"exp18d_c1a_val_s{sd}", test_tag=f"exp18d_c1a_test_s{sd}",
                    pre_readout_rmsnorm=False, use_rms_matcher=True, rms_init=1.0,
                    weight_decay=0.01, dry=dry,
                )
            rec = {
                "arm": aname,
                "seed": int(sd),
                "n_ablated": len(ab_heads),
                "primary_fixed_test": float(fit_meta["primary_fixed_test_max_len"]),
                "val_selected_test": float(fit_meta["val_selected_test_max_len"]),
            }
            records.append(rec)
            print(
                f"  [Part A | s={sd:3d} {aname:28s} ({len(ab_heads):2d}H)] "
                f"val_sel={rec['val_selected_test']:.4f} prim={rec['primary_fixed_test']:.4f}",
                flush=True,
            )

    # Aggregate
    agg: dict[str, Any] = {}
    for rec in records:
        grp = rec["arm"].rsplit("_d", 1)[0] if "_rand_" in rec["arm"] else rec["arm"]
        agg.setdefault(grp, []).append(rec["val_selected_test"])
    summary_a = {
        "n_tierB_wiped": len(wiped),
        "anti_copy_k8": anti_k8,
        "anti_copy_k16": anti_k16,
        "top16_surviving_by_trQK_nr": ranked_surv[:16],
        "agg_val_selected_test": {
            k: {"n": len(vs), "mean": float(statistics.mean(vs)), "std": float(statistics.pstdev(vs)) if len(vs) > 1 else 0.0, "vals": vs}
            for k, vs in agg.items()
        },
        "records": records,
    }
    atomic_write_json(out_dir / "part_a_pythia_anticopy.json", strip_non_json(summary_a))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    del bb, bb_rs
    _cleanup()
    return summary_a


def run_part_b_progen2_early(
    out_dir: Path,
    *,
    ckpt_dir: Path,
    s3_ckpt_prefix: str,
    seeds: Sequence[int],
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    dry: bool,
) -> dict[str, Any]:
    print("\n================ [Exp18D Part B] ProGen2 Early-Layer Topological Cut (L0..11 & L0..7) ================", flush=True)
    n_perm = 4 if dry else 50
    n_cal = 16 if dry else 256
    n_test = 16 if dry else 256
    l_cal = 16
    l_test = 32 if dry else 64
    ranks = (8, 16) if dry else SUBSPACE_RANKS

    tasks_map = {
        "c1a": InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1),
        "c2": InContextLDSTask(d=2 if dry else 4, rho=0.98),
    }

    # Load 4 core nodes + 1 ProGen2 RowShuffle null
    slices: dict[str, nn.Module] = {}
    splits: dict[str, dict[str, Any]] = {}

    # 1. feynman_v2 (split=1)
    slices["feynman_v2"] = build_feynman_v2_operator(
        d_model=64 if dry else 256, n_layers=4, n_heads=8, head_dim=8 if dry else 32, compute_dtype=compute_dtype
    ).to(device).eval()
    splits["feynman_v2"] = {"split_local": 1, "method": "exact_feynman_L0_L1"}

    # 2. english_1000M (exact L_prev|L_ind split=7)
    lm_e = _load_genesis_slice_or_lm(
        "english", 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=f"{s3_ckpt_prefix.rstrip('/')}/exp16a_english/out/checkpoints",
        compute_dtype=compute_dtype, device=device, dry=dry, return_lm=True,
    )
    pr_e = probe_heads_with_entropy(lm_e, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24)
    slices["english_1000M"] = make_genesis_attn_slice(lm_e, start=0, end=len(lm_e.layers), mode="pretrained", compute_dtype=compute_dtype).to(device).eval()
    del lm_e
    _cleanup()
    splits["english_1000M"] = find_topological_split_balanced("english_1000M", pr_e, slices["english_1000M"].layer_indices)

    # 3. progen2_medium L0..11 (split=5: L0..4 [l1=1] | L5..11 [l2=10]!) & rowshuffle null
    for nm, repo_k, lo, hi, sp_loc, mode in (
        ("progen2_med_L0_11", "progen2_medium", 0, 11, 5, "pretrained"),
        ("progen2_lrg_L0_7", "progen2_large", 0, 7, 3, "pretrained"),
        ("rs_progen2_med_L0_11", "progen2_medium", 0, 11, 5, "row_shuffle"),
    ):
        if dry:
            sl = FrozenProGenAttnSlice.build_synthetic_dry(
                n_layer=4, embed_dim=48, n_head=4, rotary_dim=4, seed=18409, mode=mode, beta=2.0, device=device
            ).to(device=device, dtype=compute_dtype)
            sl.compute_dtype = compute_dtype
            sp_use = 2
        else:
            sl = FrozenProGenAttnSlice.from_pretrained_safetensors(
                str(PROGEN2_SPECS[repo_k]["repo"]), start=lo, end=hi,
                compute_dtype=compute_dtype, mode=mode, beta=2.0, device=device,
            )
            sp_use = sp_loc
        slices[nm] = sl
        splits[nm] = {"split_local": sp_use, "method": f"phi_fixed_early_cut_{lo}_{hi}"}
        print(f"  [Part B] Loaded {nm} split={sp_use}", flush=True)

    # Fit clean adapters
    adapters: dict[tuple[str, str, int], nn.Module] = {}
    parent_fits: dict[str, Any] = {}
    for tk, task_obj in tasks_map.items():
        for nm, sl in slices.items():
            for sd in seeds:
                cands = default_clean_schedule(
                    base_steps=4 if dry else 1000, base_seed=int(sd), primary_lr=3e-3, alt_lrs=(1e-2, 1e-3)
                )
                mod, fm = fit_adapter_clean(
                    backbone=sl, task=task_obj, device=device, candidates=cands,
                    batch_size=4 if dry else 32, train_min_len=16, train_max_len=16,
                    eval_lengths=(16, l_test),
                    val_samples_per_length=16 if dry else 256,
                    test_samples_per_length=16 if dry else 512,
                    val_tag=f"exp18d_{tk}_val", test_tag=f"exp18d_{tk}_test",
                    pre_readout_rmsnorm=False, use_rms_matcher=True, rms_init=1.0,
                    weight_decay=0.01, dry=dry,
                )
                adapters[(nm, tk, sd)] = mod.eval()
                parent_fits[f"{nm}__{tk}__s{sd}"] = float(fm["val_selected_test_max_len"])
                print(f"  [Part B Parent {nm:20s} {tk} s={sd}] val_sel={fm['val_selected_test_max_len']:.4f}", flush=True)

    lag1_by_tk = {
        tk: compute_byp_lag1_mse(tasks_map[tk], cal_seed=18301, test_seed=18321, n_cal=n_cal, n_test=n_test, l_cal=l_cal, l_test=l_test)["byp_lag1_mse"]
        for tk in tasks_map
    }
    sup_cache: dict[tuple[str, str, int], float] = {}

    def _sup(nm: str, tk: str, sd: int) -> float:
        k = (nm, tk, sd)
        if k not in sup_cache:
            sup_cache[k] = compute_byp2_supervised_probe_mse(
                adapters[k], int(splits[nm]["split_local"]), tasks_map[tk],
                cal_seed=sd * 1000 + 701, test_seed=sd * 1000 + 907,
                n_cal=n_cal, n_test=n_test, l_cal=l_cal, l_test=l_test, device=device,
            )["byp2_supervised_mse"]
        return sup_cache[k]

    pair_list = [
        ("progen2_med_L0_11", "feynman_v2", False),
        ("progen2_med_L0_11", "english_1000M", False),
        ("progen2_lrg_L0_7", "feynman_v2", False),
        ("progen2_lrg_L0_7", "english_1000M", False),
        ("rs_progen2_med_L0_11", "feynman_v2", True),
        ("rs_progen2_med_L0_11", "english_1000M", True),
    ]
    rows: list[dict[str, Any]] = []
    for tk in ("c1a", "c2"):
        for a_nm, b_nm, is_null in pair_list:
            for sd in seeds:
                st = evaluate_airtight_stitch(
                    model_a=adapters[(a_nm, tk, sd)], model_b=adapters[(b_nm, tk, sd)],
                    task=tasks_map[tk], split_a=int(splits[a_nm]["split_local"]), split_b=int(splits[b_nm]["split_local"]),
                    cal_length=l_cal, test_length=l_test, n_cal=n_cal, n_test=n_test, n_perm=n_perm,
                    device=device, batch_size=4 if dry else 32, perm_seed=sd * 1000 + (17 if tk == "c1a" else 31),
                )
                sub = evaluate_rank_r_and_cross_task(
                    model_a=adapters[(a_nm, tk, sd)], model_b=adapters[(b_nm, tk, sd)],
                    split_a=int(splits[a_nm]["split_local"]), split_b=int(splits[b_nm]["split_local"]),
                    task=tasks_map[tk], task_name=tk, device=device,
                    cal_length=l_cal, test_length=l_test, n_cal=n_cal, n_test=n_test, n_perm=n_perm,
                    batch_size=4 if dry else 32, perm_seed=sd * 1000 + (17 if tk == "c1a" else 31), ranks=ranks,
                )
                dirs = [("a_to_b", a_nm, b_nm)] if is_null else [("a_to_b", a_nm, b_nm), ("b_to_a", b_nm, a_nm)]
                for dkey, s_nm, d_nm in dirs:
                    p = st[dkey]["procrustes"]
                    r = st[dkey]["ridge"]
                    sd_sub = sub[dkey]
                    bk = min(sd_sub.keys(), key=lambda x: float(sd_sub[x]["stitched_mse"]))
                    b2_sup = _sup(s_nm, tk, sd)
                    min6 = min(float(p["byp1_mse"]), float(r["byp1_mse"]), float(p["byp2_mse"]), float(r["byp2_mse"]), b2_sup, lag1_by_tk[tk])
                    rec = {
                        "src": s_nm, "dst": d_nm, "task": tk, "seed": int(sd), "is_null": is_null,
                        "intact_src_r2": float(p["r2_intact_src"]), "intact_dst_r2": float(p["r2_intact_dst"]),
                        "O_d_mse": float(p["stitched_mse"]), "O_d_r2": float(p["r2_task"]), "O_d_p": float(p["perm_p"]),
                        "O_r_key": bk, "O_r_mse": float(sd_sub[bk]["stitched_mse"]), "O_r_r2": float(sd_sub[bk]["r2_task"]), "O_r_p": float(sd_sub[bk]["perm_p"]),
                        "ridge_mse": float(r["stitched_mse"]),
                        "byp1_min": min(float(p["byp1_mse"]), float(r["byp1_mse"])),
                        "byp2_min": min(float(p["byp2_mse"]), float(r["byp2_mse"]), b2_sup),
                        "byp2_sup": b2_sup, "min6": min6,
                        "m6_Od": float(min6 - float(p["stitched_mse"])),
                        "m6_Or": float(min6 - float(sd_sub[bk]["stitched_mse"])),
                    }
                    rows.append(rec)
                    print(
                        f"  [Part B | {tk} s={sd:3d} {s_nm:20s}->{d_nm:18s}] "
                        f"O(d)={rec['O_d_mse']:.3f}({rec['O_d_r2']:+.2f},p={rec['O_d_p']:.3f}) "
                        f"{bk}={rec['O_r_mse']:.3f}({rec['O_r_r2']:+.2f}) "
                        f"min6={min6:.3f}(b1={rec['byp1_min']:.2f},b2={rec['byp2_min']:.2f}) "
                        f"m6={rec['m6_Od']:+.3f}/{rec['m6_Or']:+.3f} R={rec['ridge_mse']:.3f}",
                        flush=True,
                    )

    summary_b = {
        "splits": splits,
        "parent_fits": parent_fits,
        "lag1_by_task": lag1_by_tk,
        "rows": rows,
    }
    atomic_write_json(out_dir / "part_b_progen2_early.json", strip_non_json(summary_b))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return summary_b


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ckpt-dir", type=Path, default=Path("/tmp/exp18d_ckpts"))
    p.add_argument("--s3-ckpt-prefix", type=str, default="s3://pg-lineage-769063704696/results")
    p.add_argument("--seeds", type=str, default="42,101,202")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--dry", action="store_true")
    args = p.parse_args(argv)

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)
    seeds = [42] if args.dry else [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    res_a = run_part_a_pythia_anticopy(
        args.out_dir, seeds=seeds, device=device, compute_dtype=compute_dtype,
        s3_sync_prefix=args.s3_sync_prefix, dry=args.dry,
    )
    res_b = run_part_b_progen2_early(
        args.out_dir, ckpt_dir=args.ckpt_dir, s3_ckpt_prefix=args.s3_ckpt_prefix,
        seeds=seeds, device=device, compute_dtype=compute_dtype,
        s3_sync_prefix=args.s3_sync_prefix, dry=args.dry,
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp18d_anticopy_and_progen2_early",
        "seeds": seeds,
        "part_a": res_a,
        "part_b": res_b,
        "elapsed_sec": float(time.time() - t0),
    }
    atomic_write_json(args.out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(args.out_dir, args.s3_sync_prefix)
    print(f"\n[Exp18D] ALL DONE in {(time.time() - t0)/60:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
