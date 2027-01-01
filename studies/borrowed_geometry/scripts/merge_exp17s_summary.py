"""Merge Phase XV (Exp 17S: Engram Attention Purification) results across n=2 seeds
(42, 101) and 4 data-identical 100M-token arms:
  - dense_baseline
  - engram_L2
  - engram_L2_L6
  - engram_L2_unigram_null (capacity/FLOP-matched causal null)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json

ARM_ORDER: tuple[str, ...] = (
    "dense_baseline",
    "untied_baseline",
    "unigram_L2_nogate_noconv",
    "unigram_L2_noconv",
    "engram_L2_noconv",
    "engram_L2_unigram_null",
    "engram_L2",
    "engram_L2_L6",
)
SEEDS: tuple[int, ...] = (42, 101)
DEPTH_SLICES: tuple[str, ...] = (
    "early_L0_L3",
    "first_half_L0_L5",
    "second_half_L6_L11",
    "full_L0_L11",
)


def _stat(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 5),
        "std": round(float(arr.std(ddof=0)), 5),
        "min": round(float(arr.min()), 5),
        "max": round(float(arr.max()), 5),
    }


def main() -> int:
    res_dir = _REPO_ROOT / "studies/borrowed_geometry/results/exp17s_engram_purification"
    runs: dict[str, Any] = {}
    present_arms: list[str] = []
    for arm in ARM_ORDER:
        paths = [res_dir / f"s{seed}" / "runs" / f"{arm}_s{seed}.json" for seed in SEEDS]
        if not all(p.is_file() for p in paths):
            continue
        present_arms.append(arm)
        for seed, rp in zip(SEEDS, paths):
            rid = f"{arm}_s{seed}"
            runs[rid] = json.loads(rp.read_text(encoding="utf-8"))

    arms_agg: dict[str, Any] = {}
    for arm in present_arms:
        recs = [runs[f"{arm}_s{s}"] for s in SEEDS]
        # Trajectory across checkpoints (10M, 25M, 50M, 100M)
        n_ck = len(recs[0]["checkpoints"])
        traj = []
        for ci in range(n_ck):
            tok_m = recs[0]["checkpoints"][ci]["tokens_m"]
            traj.append({
                "tokens_m": tok_m,
                "intact_ppl": _stat([r["checkpoints"][ci]["lm_ppl"]["intact_ppl"] for r in recs]),
                "no_engram_ppl": _stat([r["checkpoints"][ci]["lm_ppl"]["no_engram_ppl"] for r in recs]),
                "no_early_mlp_ppl": _stat([r["checkpoints"][ci]["lm_ppl"]["no_early_mlp_ppl"] for r in recs]),
                "early_mlp_loss_delta": _stat([r["checkpoints"][ci]["lm_ppl"]["early_mlp_loss_delta"] for r in recs]),
                "attn_only_ppl": _stat([r["checkpoints"][ci]["lm_ppl"]["attn_only_ppl"] for r in recs]),
                "rom_quarantine_ratio": _stat([r["checkpoints"][ci]["lm_ppl"]["rom_quarantine_ratio"] for r in recs]),
                "c1a_l64": _stat([r["checkpoints"][ci]["bare_0mlp_full"]["c1a_l64"] for r in recs]),
                "c2_l64": _stat([r["checkpoints"][ci]["bare_0mlp_full"]["c2_l64"] for r in recs]),
                "p2_shuf_l64": _stat([r["checkpoints"][ci]["bare_0mlp_full"]["p2_shuf_l64"] for r in recs]),
            })

        depth_agg = {}
        for ds in DEPTH_SLICES:
            depth_agg[ds] = {
                m: _stat([r["depth_profile_100m"][ds][m] for r in recs])
                for m in ("c1a_l64", "c2_l64", "p2_shuf_l64")
            }

        op_agg = {
            "c1a_l64": _stat([r["operator_17o_100m"]["c1a_l64"] for r in recs]),
            "k1": _stat([r["operator_17o_100m"]["kappa_mse"]["k1"] for r in recs]),
            "k100": _stat([r["operator_17o_100m"]["kappa_mse"]["k100"] for r in recs]),
            "flush_ratio": _stat([r["operator_17o_100m"]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"] for r in recs]),
            "shock_c1a_late": _stat([r["operator_17o_100m"]["shock_c1a"]["late_post_mse"] for r in recs]),
            "shock_c2_late": _stat([r["operator_17o_100m"]["shock_c2"]["late_post_mse"] for r in recs]),
            "shock_c2_hl": _stat([r["operator_17o_100m"]["shock_c2"]["recovery_half_life_steps"] for r in recs]),
            "d16_l64": _stat([r["operator_17o_100m"]["d16_l64"] for r in recs]),
            "cos_rls": _stat([r["operator_17o_100m"]["jac_cos_vs_algos"]["rls_exact"] for r in recs]),
            "cos_gd3": _stat([r["operator_17o_100m"]["jac_cos_vs_algos"]["gd_3step"] for r in recs]),
        }

        stitch_agg = {}
        for tk in ("c1a", "c2"):
            stitch_agg[tk] = {
                "a_to_b_proc_mse": _stat([float(r["feynman_v2_stitch_100m"][tk]["a_to_b"]["procrustes"]["stitched_mse"]) for r in recs]),
                "a_to_b_proc_null": _stat([float(r["feynman_v2_stitch_100m"][tk]["a_to_b"]["procrustes"]["perm_mean"]) for r in recs]),
                "a_to_b_proc_z": _stat([float(r["feynman_v2_stitch_100m"][tk]["a_to_b"]["procrustes"]["perm_z"]) for r in recs]),
                "a_to_b_ridge_mse": _stat([float(r["feynman_v2_stitch_100m"][tk]["a_to_b"]["ridge"]["stitched_mse"]) for r in recs]),
                "a_to_b_ridge_z": _stat([float(r["feynman_v2_stitch_100m"][tk]["a_to_b"]["ridge"]["perm_z"]) for r in recs]),
                "b_to_a_proc_mse": _stat([float(r["feynman_v2_stitch_100m"][tk]["b_to_a"]["procrustes"]["stitched_mse"]) for r in recs]),
                "b_to_a_proc_null": _stat([float(r["feynman_v2_stitch_100m"][tk]["b_to_a"]["procrustes"]["perm_mean"]) for r in recs]),
                "b_to_a_proc_z": _stat([float(r["feynman_v2_stitch_100m"][tk]["b_to_a"]["procrustes"]["perm_z"]) for r in recs]),
                "b_to_a_ridge_mse": _stat([float(r["feynman_v2_stitch_100m"][tk]["b_to_a"]["ridge"]["stitched_mse"]) for r in recs]),
                "b_to_a_ridge_z": _stat([float(r["feynman_v2_stitch_100m"][tk]["b_to_a"]["ridge"]["perm_z"]) for r in recs]),
            }

        arms_agg[arm] = {
            "n_seeds": len(SEEDS),
            "n_backbone_params": recs[0]["n_backbone_params"],
            "n_engram_params": recs[0]["n_engram_params"],
            "trajectory": traj,
            "depth_profile_100m": depth_agg,
            "operator_17o_100m": op_agg,
            "feynman_v2_stitch_100m": stitch_agg,
        }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17s_engram_purification",
        "arm_order": list(present_arms),
        "seeds": list(SEEDS),
        "arms": arms_agg,
        "runs": runs,
    }
    out_p = res_dir / "summary.json"
    atomic_write_json(out_p, summary)

    print(f"Merged {len(runs)} runs ({len(present_arms)} arms x {len(SEEDS)} seeds) -> {out_p}\n")
    hdr = f"{'Arm':24s} | {'PPL':6s} | {'-L0..2 PPL':10s} | {'L0..3 C1a':9s} | {'L0..3 C2':8s} | {'L0..5 C1a':9s} | {'Full C1a':8s} | {'k100':6s} | {'cosRLS':6s}"
    print(hdr)
    print("-" * len(hdr))
    for arm in present_arms:
        a = arms_agg[arm]
        t_end = a["trajectory"][-1]
        dp = a["depth_profile_100m"]
        op = a["operator_17o_100m"]
        print(
            f"{arm:24s} | {t_end['intact_ppl']['mean']:6.2f} | {t_end['no_early_mlp_ppl']['mean']:10.1f} | "
            f"{dp['early_L0_L3']['c1a_l64']['mean']:9.4f} | {dp['early_L0_L3']['c2_l64']['mean']:8.4f} | "
            f"{dp['first_half_L0_L5']['c1a_l64']['mean']:9.4f} | {dp['full_L0_L11']['c1a_l64']['mean']:8.4f} | "
            f"{op['k100']['mean']:6.3f} | {op['cos_rls']['mean']:6.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
