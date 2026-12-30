#!/usr/bin/env python3
"""Pillar 3 (Exp 18C): Clean Zero-Shared-World 5-Way-Bypass Rigid O(d) x R_+ Isometry Closure.

Closes EVERY defect audited in Exp 17A.5 (17a5_pentagram):
  1. Clean 5-node cross-kingdom set (0%-MLP, ZERO MusicGen dead weight, ZERO beta split-brain!):
       - ``feynman_v2``     (0-SGD 2 MB analytical matrix, hard split=1)
       - ``english_1000M``  (88M FineWeb-Edu, beta=1.0 locked)
       - ``proteins_1000M`` (88M UniRef50 32-AA biological proteins, beta=1.0 locked!)
       - ``progen2_large``  (3rd-party Salesforce 32-AA protein LM L19..26, beta=2.0 locked!)
       - ``qwen25_7b``      (Qwen/Qwen2.5-7B L10..17, beta=1.0 locked)
  2. Balanced topological cut (`find_topological_split_balanced`): maximizes
     (prev_h1 / prev_tot) + (ind_h2 / ind_tot) subject to ind_h1 / ind_tot <= 0.35 and
     len(half2) >= 3, len(half1) >= 2 (eliminating broken 7/1 and ind_h1 > ind_h2 splits!).
  3. Leak-free n=3 deterministic adapter seeds (42, 101, 202) via `lib/clean_adapter.py:fit_adapter_clean`
     (strict val_tag != test_tag, locked pre_readout_rmsnorm=False, symmetric across ALL nodes + nulls!).
  4. 5-Way Smith-et-al. (ICML 2025)-Proof Bypass Gate:
     Every rigid Procrustes stitch `st_P` MUST beat ALL FIVE:
       (a) byp1_proc  (receiver half 2 alone via Procrustes)
       (b) byp1_ridge (receiver half 2 alone via Ridge)
       (c) byp2_proc  (donor half 1 alone via Procrustes -> receiver output)
       (d) byp2_ridge (donor half 1 alone via Ridge -> receiver output)
       (e) byp2_supervised_probe (NEW! Direct supervised Ridge s_mid -> y with 80/20 episode
           CV alpha in {1e-2, 1e-1, 1, 10, 100} fit on L_cal=16 and evaluated strictly on L_test=64!)
  5. Hard Random-Init / Row-Shuffled Null Ceiling (`rowshuffle_feynman_v2`, `pythia_410m_step0`,
     `rowshuffle_progen2_large` stitched into EVERY core receiver on BOTH C1a and C2):
     Replaces misleading permutation z-scores (where random weights hit +20.8 sigma!) with
     strict effect-size clearance over the random-null ceiling R2_null_max(dst, task) + 0.35,
     explicitly logging 0/N Procrustes null false passes vs Ridge false-positive rate!
"""
from __future__ import annotations

import argparse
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
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _load_genesis_slice_or_lm,
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp17l_thirdparty_protein_and_gauge import (
    PROGEN2_SPECS,
    FrozenProGenAttnSlice,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, evict_hf_model_cache
from studies.borrowed_geometry.lib.clean_adapter import (
    default_clean_schedule,
    fit_adapter_clean,
)
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    build_feynman_v2_operator,
    build_row_shuffle_feynman_v2,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    evaluate_airtight_stitch,
    is_valid_json,
    probe_heads_with_entropy,
    pull_dir_from_s3,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.geometry import _run_model_capture_layer_steps
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
    TaskBatch,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


CORE_NODES: tuple[str, ...] = (
    "feynman_v2",
    "english_1000M",
    "proteins_1000M",
    "progen2_large",
    "qwen25_7b",
)

NULL_DONORS: tuple[str, ...] = (
    "rowshuffle_feynman_v2",
    "pythia_410m_step0",
    "rowshuffle_progen2_large",
)

ZERO_SHARED_WORLD_NODE_SETS = (
    frozenset({"feynman_v2"}),
    frozenset({"proteins_1000M", "progen2_large"}),
    frozenset({"english_1000M", "qwen25_7b"}),
)


def _is_zero_shared_world_pair(a: str, b: str) -> bool:
    for s in ZERO_SHARED_WORLD_NODE_SETS:
        if a in s and b in s:
            return False
    return True


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def find_topological_split_balanced(
    node_name: str,
    probe: dict[str, Any] | None,
    layer_indices: Sequence[int],
) -> dict[str, Any]:
    """Balanced topological cut maximizing (prev_h1/prev_tot) + (ind_h2/ind_tot) subject to:
      - ``len(half1) >= 2`` and ``len(half2) >= 3`` (for L >= 5; else L // 2)
      - ``ind_h1 / ind_tot <= 0.35`` (prevents donor pre-solving before the cut!)
    Falls back strictly to midpoint ``L // 2`` if no cut satisfies the induction cap.
    """
    L = len(layer_indices)
    if node_name in ("feynman_v2", "rowshuffle_feynman_v2"):
        return {"split_local": 1, "method": "exact_feynman_L0_L1", "n_layers": L, "ind_h1_frac": 0.0}
    if L < 5 or probe is None:
        sp = max(1, L // 2)
        return {"split_local": sp, "method": "midpoint_fallback", "n_layers": L, "ind_h1_frac": None}

    per_l = probe.get("per_layer") or probe.get("layers") or []
    prev_by_l = [0.0] * L
    ind_by_l = [0.0] * L
    for li, info in enumerate(per_l[:L]):
        if isinstance(info, dict):
            prev_by_l[li] = float(info.get("max_prev_score", info.get("prev_max", 0.0)))
            ind_by_l[li] = float(info.get("max_ind_score", info.get("ind_max", 0.0)))

    prev_tot = sum(prev_by_l) + 1e-9
    ind_tot = sum(ind_by_l) + 1e-9
    best_sp = L // 2
    best_score = -1e9
    best_frac = sum(ind_by_l[:best_sp]) / ind_tot
    found_valid = False
    for sp in range(2, L - 2):  # guarantees len(half1) >= 2 and len(half2) >= 3!
        ind_h1_frac = sum(ind_by_l[:sp]) / ind_tot
        if ind_h1_frac > 0.35:
            continue
        score = (sum(prev_by_l[:sp]) / prev_tot) + (sum(ind_by_l[sp:]) / ind_tot)
        if score > best_score:
            best_score = score
            best_sp = sp
            best_frac = ind_h1_frac
            found_valid = True
    return {
        "split_local": int(best_sp),
        "method": "balanced_topological" if found_valid else "midpoint_cap_fallback",
        "n_layers": int(L),
        "ind_h1_frac": float(best_frac),
    }


@torch.no_grad()
def _extract_donor_mid_states(
    src_model: LinearTransferModel,
    split_local: int,
    batch: TaskBatch,
    device: torch.device,
    batch_size: int = 32,
) -> Tensor:
    """Run donor encoder + Half 1 (``0 .. split_local - 1``) returning ``s_mid [N, T, d_src]``
    using the exact same ``_run_model_capture_layer_steps`` hook as ``evaluate_airtight_stitch``.
    """
    src_model.eval()
    outs: list[Tensor] = []
    n_tot = int(batch.inputs.shape[0])
    for s in range(0, n_tot, int(batch_size)):
        e = min(n_tot, s + int(batch_size))
        b_dev = TaskBatch(
            batch.inputs[s:e].to(device),
            batch.targets[s:e].to(device),
            batch.mask[s:e].to(device),
            batch.length,
        )
        cap = _run_model_capture_layer_steps(src_model, b_dev, {int(split_local)})
        outs.append(cap[int(split_local)].float().cpu())
    return torch.cat(outs, dim=0)


def compute_byp2_supervised_probe_mse(
    src_model: LinearTransferModel,
    split_local: int,
    task: Any,
    *,
    cal_seed: int,
    test_seed: int,
    n_cal: int,
    n_test: int,
    l_cal: int,
    l_test: int,
    device: torch.device,
) -> dict[str, float]:
    """Direct supervised linear probe ``s_mid -> y`` fit on calibration labels ``(s_mid, y)``
    with 80/20 episode CV over ``alpha in {1e-2, 1e-1, 1, 10, 100}`` at ``L_cal=16``,
    evaluated strictly on held-out ``L_test=64`` (100% Smith et al. ICML 2025 proof!).
    """
    b_cal = task.sample(int(n_cal), int(l_cal), seed=int(cal_seed))
    b_tst = task.sample(int(n_test), int(l_test), seed=int(test_seed))

    S_cal = _extract_donor_mid_states(src_model, split_local, b_cal, device).double()  # [N_cal, L_cal, d]
    S_tst = _extract_donor_mid_states(src_model, split_local, b_tst, device).double()  # [N_tst, L_tst, d]
    Y_cal = b_cal.targets.double()  # [N_cal, L_cal, out]
    M_cal = b_cal.mask.bool()       # [N_cal, L_cal]
    Y_tst = b_tst.targets.double()
    M_tst = b_tst.mask.bool()

    n_tr_ep = max(2, int(0.8 * int(n_cal)))
    X_tr = S_cal[:n_tr_ep][M_cal[:n_tr_ep]]
    y_tr = Y_cal[:n_tr_ep][M_cal[:n_tr_ep]]
    X_va = S_cal[n_tr_ep:][M_cal[n_tr_ep:]]
    y_va = Y_cal[n_tr_ep:][M_cal[n_tr_ep:]]
    X_te = S_tst[M_tst]
    y_te = Y_tst[M_tst]

    d = int(X_tr.shape[1])
    mu_x = X_tr.mean(dim=0)
    mu_y = y_tr.mean(dim=0)
    X_tr_c = X_tr - mu_x
    y_tr_c = y_tr - mu_y
    XtX = X_tr_c.T @ X_tr_c
    XtY = X_tr_c.T @ y_tr_c
    tr_scale = float(torch.trace(XtX).item()) / max(d, 1)

    best_alpha = 1.0
    best_va_mse = float("inf")
    for alpha in (1e-2, 1e-1, 1.0, 10.0, 100.0):
        A = XtX.clone()
        A.diagonal().add_(max(alpha * tr_scale / 10.0, 1e-6))
        W = torch.linalg.solve(A, XtY)
        b = mu_y - mu_x @ W
        pred_va = X_va @ W + b
        va_mse = float((pred_va - y_va).pow(2).mean().item())
        if va_mse < best_va_mse:
            best_va_mse = va_mse
            best_alpha = alpha

    # Refit on 100% of cal episodes with CV-selected alpha, evaluate ONCE on L_test=64!
    X_all = S_cal[M_cal]
    y_all = Y_cal[M_cal]
    mu_xa, mu_ya = X_all.mean(dim=0), y_all.mean(dim=0)
    X_ac, y_ac = X_all - mu_xa, y_all - mu_ya
    A_all = X_ac.T @ X_ac
    tr_a = float(torch.trace(A_all).item()) / max(d, 1)
    A_all.diagonal().add_(max(best_alpha * tr_a / 10.0, 1e-6))
    W_all = torch.linalg.solve(A_all, X_ac.T @ y_ac)
    b_all = mu_ya - mu_xa @ W_all
    pred_te = X_te @ W_all + b_all
    test_mse = float((pred_te - y_te).pow(2).mean().item())
    y_var = float((y_te - y_te.mean(dim=0)).pow(2).mean().item())
    test_r2 = float(1.0 - test_mse / max(y_var, 1e-12))
    return {
        "byp2_supervised_mse": test_mse,
        "byp2_supervised_r2": test_r2,
        "cv_alpha": float(best_alpha),
        "cv_val_mse": float(best_va_mse),
    }


def _load_closure_node(
    name: str,
    *,
    ckpt_dir: Path,
    s3_ckpt_prefix: str,
    compute_dtype: torch.dtype,
    device: torch.device,
    dry: bool,
) -> tuple[nn.Module, dict[str, Any]]:
    if name == "feynman_v2":
        sl = build_feynman_v2_operator(
            d_model=64 if dry else 256, n_layers=4, n_heads=8, head_dim=8 if dry else 32, compute_dtype=compute_dtype
        ).to(device).eval()
        sp = find_topological_split_balanced(name, None, list(range(4)))
        return sl, sp
    if name == "rowshuffle_feynman_v2":
        op0 = build_feynman_v2_operator(
            d_model=64 if dry else 256, n_layers=4, n_heads=8, head_dim=8 if dry else 32, compute_dtype=compute_dtype
        )
        sl = build_row_shuffle_feynman_v2(op0, seed=43).to(device).eval()
        sp = find_topological_split_balanced(name, None, list(range(4)))
        return sl, sp
    if name in ("english_1000M", "proteins_1000M"):
        u_s = name.split("_")[0]
        u_s3_prefix = f"{s3_ckpt_prefix.rstrip('/')}/exp16a_{u_s}/out/checkpoints"
        sl = _load_genesis_slice_or_lm(
            u_s, 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=u_s3_prefix,
            compute_dtype=compute_dtype, device=device, dry=dry,
        )
        pr = probe_heads_with_entropy(sl, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24)
        sp = find_topological_split_balanced(name, pr, sl.layer_indices)
        return sl, sp
    if name in ("progen2_large", "rowshuffle_progen2_large"):
        mode = "row_shuffle" if name.startswith("rowshuffle") else "pretrained"
        if dry:
            sl = FrozenProGenAttnSlice.build_synthetic_dry(
                n_layer=4, embed_dim=48, n_head=4, rotary_dim=4, seed=17109, mode=mode, beta=2.0, device=device
            ).to(device=device, dtype=compute_dtype)
            sl.compute_dtype = compute_dtype
        else:
            sl = FrozenProGenAttnSlice.from_pretrained_safetensors(
                str(PROGEN2_SPECS["progen2_large"]["repo"]),
                start=19, end=26, compute_dtype=compute_dtype, mode=mode, beta=2.0, device=device,
            )
        # Balanced midpoint split (4 + 4) on 8L L19..26 slice (progen2 Gaussian probe is flat)
        sp = {"split_local": max(1, len(sl.layers) // 2), "method": "progen2_balanced_midpoint", "n_layers": len(sl.layers), "ind_h1_frac": None}
        return sl, sp
    if name == "qwen25_7b":
        if dry:
            from transformers import Qwen2Config, Qwen2ForCausalLM
            cfg = Qwen2Config(vocab_size=64, hidden_size=48, intermediate_size=96, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
            torch.manual_seed(17801)
            sl = FrozenHFSlice.from_hf_model(Qwen2ForCausalLM(cfg).eval(), 0, 5, compute_dtype=compute_dtype, zero_mlp=True).to(device).eval()
        else:
            sl = FrozenHFSlice.from_pretrained_selective(
                "Qwen/Qwen2.5-7B", start=10, end=17, compute_dtype=compute_dtype, mode="pretrained", zero_mlp=True, device=device
            ).eval()
        pr = probe_heads_with_entropy(sl, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24)
        sp = find_topological_split_balanced(name, pr, sl.layer_indices)
        return sl, sp
    if name == "pythia_410m_step0":
        if dry:
            from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
            cfg = GPTNeoXConfig(vocab_size=64, hidden_size=48, intermediate_size=96, num_hidden_layers=6, num_attention_heads=4, max_position_embeddings=256)
            torch.manual_seed(17802)
            sl = FrozenHFSlice.from_hf_model(GPTNeoXForCausalLM(cfg).eval(), 0, 5, compute_dtype=compute_dtype, zero_mlp=True).to(device).eval()
        else:
            from transformers import AutoModel
            hm = AutoModel.from_pretrained(
                "EleutherAI/pythia-410m-deduped", revision="step0", use_safetensors=True, low_cpu_mem_usage=True, dtype=compute_dtype
            ).eval()
            sl = FrozenHFSlice.from_hf_model(hm, 4, 11, compute_dtype=compute_dtype, zero_mlp=True).to(device).eval()
            del hm
            _cleanup_mem()
        sp = {"split_local": max(1, len(sl.layers) // 2), "method": "null_step0_midpoint", "n_layers": len(sl.layers), "ind_h1_frac": None}
        return sl, sp
    raise ValueError(f"Unknown closure node: {name!r}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exp 18C: Clean Zero-Shared-World 5-Way-Bypass Rigid O(d)xR_+ Isometry Closure.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ckpt-dir", type=Path, default=Path("/tmp/exp18c_ckpts"))
    p.add_argument("--s3-ckpt-prefix", type=str, default="s3://pg-lineage-769063704696/results")
    p.add_argument("--nodes", type=str, default=",".join(CORE_NODES))
    p.add_argument("--null-donors", type=str, default=",".join(NULL_DONORS))
    p.add_argument("--tasks", type=str, default="c1a,c2")
    p.add_argument("--seeds", type=str, default="42,101,202")
    p.add_argument("--train-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-perm", type=int, default=50)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    items_dir = out_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and args.s3_sync_prefix:
        pull_dir_from_s3(args.s3_sync_prefix, out_dir)

    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)
    nodes = [x.strip() for x in args.nodes.split(",") if x.strip()]
    null_donors = [x.strip() for x in args.null_donors.split(",") if x.strip()]
    task_names = [x.strip() for x in args.tasks.split(",") if x.strip()]
    seeds = [42] if args.dry else [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    n_perm = 4 if args.dry else int(args.n_perm)
    n_cal = 16 if args.dry else 256
    n_test = 16 if args.dry else 256
    l_cal = 16
    l_test = 32 if args.dry else 64

    tasks_map = {
        "c1a": InContextLinearRegressionTask(d=4 if args.dry else 8, noise_std=0.1),
        "c2": InContextLDSTask(d=2 if args.dry else 4, rho=0.98),
    }

    # 1. Load all nodes & determine balanced topological cuts ONCE
    slices: dict[str, nn.Module] = {}
    splits: dict[str, dict[str, Any]] = {}
    all_node_names = list(dict.fromkeys(nodes + null_donors))
    for nm in all_node_names:
        print(f"[Exp18C] Loading node {nm} ...", flush=True)
        sl, sp = _load_closure_node(
            nm, ckpt_dir=args.ckpt_dir, s3_ckpt_prefix=args.s3_ckpt_prefix,
            compute_dtype=compute_dtype, device=device, dry=args.dry,
        )
        slices[nm] = sl
        splits[nm] = sp
        print(f"  [{nm}] split={sp}", flush=True)
    atomic_write_json(out_dir / "splits.json", strip_non_json(splits))

    # 2. Fit clean n=3 deterministic adapters per (node, task, seed) via fit_adapter_clean!
    adapters: dict[tuple[str, str, int], LinearTransferModel] = {}
    parent_fits: dict[str, Any] = {}
    for tk in task_names:
        task_obj = tasks_map[tk]
        for nm in all_node_names:
            for sd in seeds:
                cands = default_clean_schedule(
                    base_steps=4 if args.dry else int(args.train_steps),
                    base_seed=int(sd),
                    primary_lr=3e-3,
                    alt_lrs=(1e-2, 1e-3),
                )
                mod, fit_meta = fit_adapter_clean(
                    backbone=slices[nm],
                    task=task_obj,
                    device=device,
                    candidates=cands,
                    batch_size=4 if args.dry else int(args.batch_size),
                    train_min_len=16,
                    train_max_len=16,
                    eval_lengths=(16, l_test),
                    val_samples_per_length=16 if args.dry else 256,
                    test_samples_per_length=16 if args.dry else 512,
                    val_tag=f"exp18c_{tk}_val_v1",
                    test_tag=f"exp18c_{tk}_test_v1",
                    pre_readout_rmsnorm=False,
                    use_rms_matcher=True,
                    rms_init=1.0,
                    weight_decay=0.01,
                    dry=args.dry,
                )
                adapters[(nm, tk, sd)] = mod.eval()
                parent_fits[f"{nm}__{tk}__s{sd}"] = {
                    "primary_fixed_test": float(fit_meta["primary_fixed_test_max_len"]),
                    "val_selected_test": float(fit_meta["val_selected_test_max_len"]),
                    "selected_lr": float(fit_meta["selected_lr"]),
                }
                print(
                    f"  [Parent {nm:24s} {tk} s={sd}] primary={fit_meta['primary_fixed_test_max_len']:.4f} "
                    f"val_sel={fit_meta['val_selected_test_max_len']:.4f}",
                    flush=True,
                )
    atomic_write_json(out_dir / "parent_fits.json", strip_non_json(parent_fits))

    # Precompute 5th bypass (direct supervised probe s_mid -> y) once per (donor, task, seed)!
    sup_byp2_cache: dict[tuple[str, str, int], dict[str, float]] = {}

    def _get_sup_byp2(src_nm: str, tk: str, sd: int) -> dict[str, float]:
        key = (src_nm, tk, int(sd))
        if key not in sup_byp2_cache:
            sup_byp2_cache[key] = compute_byp2_supervised_probe_mse(
                adapters[(src_nm, tk, sd)],
                int(splits[src_nm]["split_local"]),
                tasks_map[tk],
                cal_seed=int(sd) * 1000 + (701 if tk == "c1a" else 733),
                test_seed=int(sd) * 1000 + (907 if tk == "c1a" else 941),
                n_cal=n_cal, n_test=n_test, l_cal=l_cal, l_test=l_test, device=device,
            )
        return sup_byp2_cache[key]

    def _pack_directed_rec(
        src_nm: str, dst_nm: str, tk: str, sd: int, is_null_pair: bool,
        dir_dict: Mapping[str, Any], sup_byp2: Mapping[str, float],
    ) -> dict[str, Any]:
        iid = f"{'null_' if is_null_pair else ''}{src_nm}__to__{dst_nm}__{tk}__s{sd}"
        ab_p = dir_dict["procrustes"]
        ab_r = dir_dict["ridge"]
        st_p = float(ab_p["stitched_mse"])
        st_r = float(ab_r["stitched_mse"])
        b1_p, b2_p = float(ab_p["byp1_mse"]), float(ab_p["byp2_mse"])
        b1_r, b2_r = float(ab_r["byp1_mse"]), float(ab_r["byp2_mse"])
        b2_sup = float(sup_byp2["byp2_supervised_mse"])
        min_all5 = min(b1_p, b2_p, b1_r, b2_r, b2_sup)
        r2_src = float(ab_p["r2_intact_src"])
        r2_dst = float(ab_p["r2_intact_dst"])
        r2_p = float(ab_p["r2_task"])
        r2_r = float(ab_r["r2_task"])

        rec = {
            "schema_version": SCHEMA_VERSION,
            "item_id": iid,
            "src": src_nm,
            "dst": dst_nm,
            "task": tk,
            "seed": int(sd),
            "is_null_pair": bool(is_null_pair),
            "is_zero_shared_world": bool((not is_null_pair) and _is_zero_shared_world_pair(src_nm, dst_nm)),
            "split_src": int(splits[src_nm]["split_local"]),
            "split_dst": int(splits[dst_nm]["split_local"]),
            "intact_src_mse": float(ab_p["intact_src_mse"]),
            "intact_dst_mse": float(ab_p["intact_dst_mse"]),
            "intact_src_r2": r2_src,
            "intact_dst_r2": r2_dst,
            "procrustes": {
                "stitched_mse": st_p,
                "r2_task": r2_p,
                "perm_p": float(ab_p["perm_p"]),
                "perm_z": None if ab_p["perm_z"] is None else float(ab_p["perm_z"]),
                "byp1_proc": b1_p,
                "byp2_proc": b2_p,
                "byp1_ridge": b1_r,
                "byp2_ridge": b2_r,
                "byp2_supervised": b2_sup,
                "min_all5_bypass": min_all5,
                "strict_5way_margin": float(min_all5 - st_p),
            },
            "ridge": {
                "stitched_mse": st_r,
                "r2_task": r2_r,
                "perm_p": float(ab_r["perm_p"]),
                "perm_z": None if ab_r["perm_z"] is None else float(ab_r["perm_z"]),
                "strict_5way_margin": float(min_all5 - st_r),
            },
            "byp2_supervised_detail": dict(sup_byp2),
        }
        atomic_write_json(items_dir / f"{iid}.json", strip_non_json(rec))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)
        print(
            f"  [{iid:52s}] st_P={st_p:.4f} (R2={r2_p:+.3f}) min5Byp={min_all5:.4f} "
            f"(sup={b2_sup:.4f}) margin={min_all5 - st_p:+.4f} | st_R={st_r:.4f}",
            flush=True,
        )
        return rec

    def _run_pair_bidirectional(a_nm: str, b_nm: str, tk: str, sd: int, is_null_a: bool) -> list[dict[str, Any]]:
        iid_ab = f"{'null_' if is_null_a else ''}{a_nm}__to__{b_nm}__{tk}__s{sd}"
        iid_ba = f"{b_nm}__to__{a_nm}__{tk}__s{sd}"
        p_ab = items_dir / f"{iid_ab}.json"
        p_ba = items_dir / f"{iid_ba}.json"
        if args.resume and is_valid_json(p_ab) and (is_null_a or is_valid_json(p_ba)):
            out = [json.loads(p_ab.read_text(encoding="utf-8"))]
            if not is_null_a:
                out.append(json.loads(p_ba.read_text(encoding="utf-8")))
            return out

        st = evaluate_airtight_stitch(
            model_a=adapters[(a_nm, tk, sd)],
            model_b=adapters[(b_nm, tk, sd)],
            task=tasks_map[tk],
            split_a=int(splits[a_nm]["split_local"]),
            split_b=int(splits[b_nm]["split_local"]),
            cal_length=l_cal,
            test_length=l_test,
            n_cal=n_cal,
            n_test=n_test,
            n_perm=n_perm,
            device=device,
            batch_size=4 if args.dry else int(args.batch_size),
            perm_seed=int(sd) * 1000 + (17 if tk == "c1a" else 31),
        )
        recs = [_pack_directed_rec(a_nm, b_nm, tk, sd, is_null_a, st["a_to_b"], _get_sup_byp2(a_nm, tk, sd))]
        if not is_null_a:
            recs.append(_pack_directed_rec(b_nm, a_nm, tk, sd, False, st["b_to_a"], _get_sup_byp2(b_nm, tk, sd)))
        return recs

    # 3. Run Hard Random-Init Null Ceiling FIRST (3 nulls -> EVERY core receiver on BOTH C1a & C2)
    null_recs: list[dict[str, Any]] = []
    null_r2_max: dict[tuple[str, str], float] = {}
    for tk in task_names:
        for dst_nm in nodes:
            r2s_p = []
            for null_nm in null_donors:
                for sd in seeds:
                    rec = _run_pair_bidirectional(null_nm, dst_nm, tk, sd, is_null_a=True)[0]
                    null_recs.append(rec)
                    r2s_p.append(rec["procrustes"]["r2_task"])
            null_r2_max[(dst_nm, tk)] = float(max(r2s_p)) if r2s_p else 0.0

    # 4. Run ALL Core Unordered Pairs ONCE (yielding BOTH directions a->b and b->a cleanly!)
    core_recs: list[dict[str, Any]] = []
    for tk in task_names:
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                for sd in seeds:
                    core_recs.extend(_run_pair_bidirectional(nodes[i], nodes[j], tk, sd, is_null_a=False))

    # 5. Grade EVERY Directed Pair & Null Pair Against Strict Pre-Registered 5-Way Gate!
    def _grade(rec: dict[str, Any], require_src_viable: bool = True) -> tuple[bool, bool]:
        dst_k = (rec["dst"], rec["task"])
        nmax = null_r2_max.get(dst_k, 0.0)
        p = rec["procrustes"]
        r = rec["ridge"]
        parents_ok = (rec["intact_dst_r2"] >= 0.50) and ((not require_src_viable) or (rec["intact_src_r2"] >= 0.50))
        p_pass = bool(
            parents_ok
            and p["strict_5way_margin"] >= 0.10
            and p["r2_task"] >= max(0.45, nmax + 0.35)
            and p["perm_p"] <= (1.0 / float(n_perm + 1) + 1e-6)
        )
        r_pass = bool(
            parents_ok
            and r["strict_5way_margin"] >= 0.10
            and r["r2_task"] >= 0.25
            and r["perm_p"] <= (1.0 / float(n_perm + 1) + 1e-6)
        )
        return p_pass, r_pass

    null_proc_fp = 0
    null_ridge_fp = 0
    for nr in null_recs:
        # Null false-positive check (does NOT require null src to be viable -- tests whether dead null tricks receiver!)
        p_fp, r_fp = _grade(nr, require_src_viable=False)
        nr["procrustes_false_pass"] = p_fp
        nr["ridge_false_pass"] = r_fp
        null_proc_fp += int(p_fp)
        null_ridge_fp += int(r_fp)

    # Aggregate across n=3 seeds per directed core pair
    pair_summary: dict[str, Any] = {}
    zsw_viable = 0
    zsw_pass = 0
    for tk in task_names:
        for src_nm in nodes:
            for dst_nm in nodes:
                if src_nm == dst_nm:
                    continue
                sub = [c for c in core_recs if c["src"] == src_nm and c["dst"] == dst_nm and c["task"] == tk]
                nmax = null_r2_max.get((dst_nm, tk), 0.0)
                passes = [_grade(c, require_src_viable=True)[0] for c in sub]
                mean_src_r2 = float(statistics.mean([c["intact_src_r2"] for c in sub]))
                mean_dst_r2 = float(statistics.mean([c["intact_dst_r2"] for c in sub]))
                viable = (mean_src_r2 >= 0.50 and mean_dst_r2 >= 0.50)
                all_pass = bool(viable and all(passes))
                pk = f"{src_nm}__to__{dst_nm}__{tk}"
                pair_summary[pk] = {
                    "src": src_nm, "dst": dst_nm, "task": tk,
                    "is_zero_shared_world": _is_zero_shared_world_pair(src_nm, dst_nm),
                    "n_seeds": len(sub),
                    "parents_viable": viable,
                    "mean_src_r2": mean_src_r2,
                    "mean_dst_r2": mean_dst_r2,
                    "null_r2_ceiling": nmax,
                    "st_P_mean": float(statistics.mean([c["procrustes"]["stitched_mse"] for c in sub])),
                    "st_P_std": float(statistics.pstdev([c["procrustes"]["stitched_mse"] for c in sub])) if len(sub) > 1 else 0.0,
                    "r2_P_mean": float(statistics.mean([c["procrustes"]["r2_task"] for c in sub])),
                    "min_all5_bypass_mean": float(statistics.mean([c["procrustes"]["min_all5_bypass"] for c in sub])),
                    "byp2_sup_mean": float(statistics.mean([c["procrustes"]["byp2_supervised"] for c in sub])),
                    "strict_5way_margin_mean": float(statistics.mean([c["procrustes"]["strict_5way_margin"] for c in sub])),
                    "n_seeds_strict_pass": int(sum(passes)),
                    "strict_pass": all_pass,
                }
                if _is_zero_shared_world_pair(src_nm, dst_nm) and viable:
                    zsw_viable += 1
                    zsw_pass += int(all_pass)

    zsw_rate = float(zsw_pass / max(zsw_viable, 1))
    verdict = (
        "PASS"
        if (zsw_viable > 0 and zsw_rate >= 0.80 and null_proc_fp == 0)
        else ("FAIL_NULL_FP" if null_proc_fp > 0 else ("PARTIAL" if zsw_rate >= 0.50 else "KILL"))
    )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp18c_zero_shared_world_closure",
        "verdict": verdict,
        "nodes": nodes,
        "null_donors": null_donors,
        "tasks": task_names,
        "seeds": seeds,
        "zero_shared_world_viable_pairs": zsw_viable,
        "zero_shared_world_strict_passes": zsw_pass,
        "zero_shared_world_pass_rate": zsw_rate,
        "null_procrustes_false_passes": null_proc_fp,
        "null_ridge_false_passes": null_ridge_fp,
        "null_total_evals": len(null_recs),
        "null_r2_ceiling_by_dst_task": {f"{d}__{t}": v for (d, t), v in null_r2_max.items()},
        "splits": splits,
        "pairs": pair_summary,
        "elapsed_sec": float(time.time() - t0),
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(
        f"\n[Exp18C] VERDICT={verdict} | ZSW strict pass={zsw_pass}/{zsw_viable} ({zsw_rate*100:.1f}%) | "
        f"Null FP: Proc={null_proc_fp}/{len(null_recs)}, Ridge={null_ridge_fp}/{len(null_recs)} "
        f"in {(time.time() - t0)/60:.2f} min.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
