"""Merge Phase XVI (Exp 17T: Iso-Parameter Compact Position-Wise ROM Depth-Placement
Law & Unified Platonic-Transformer Synthesis with Full & Half-Depth Shock Robotics)
across n=2 seeds (42, 101) and 6 strictly data-identical 100M-token arms.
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
    "rope_baseline",
    "rope_compact_L1",
    "rope_compact_L2",
    "rope_compact_L6",
    "alibi_baseline",
    "alibi_compact_L2",
)
SEEDS: tuple[int, ...] = (42, 101, 202)
DEPTH_SLICES: tuple[str, ...] = (
    "early_L0_L3",
    "first_half_L0_L5",
    "second_half_L6_L11",
    "full_L0_L11",
)


def _stat(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 5),
        "std": round(float(arr.std(ddof=0)), 5),
        "min": round(float(arr.min()), 5),
        "max": round(float(arr.max()), 5),
    }


def main() -> int:
    res_dir = _REPO_ROOT / "studies/borrowed_geometry/results/exp17t_platonic_architecture"
    runs: dict[str, Any] = {}
    present_arms: list[str] = []

    for arm in ARM_ORDER:
        found: list[tuple[int, Path]] = []
        for s in SEEDS:
            for cand in (
                res_dir / f"s{s}" / "runs" / f"{arm}_s{s}.json",
                res_dir / "runs" / f"{arm}_s{s}.json",
            ):
                if cand.is_file():
                    found.append((s, cand))
                    break
        if not found:
            continue
        present_arms.append(arm)
        for s, rp in found:
            runs[f"{arm}_s{s}"] = json.loads(rp.read_text(encoding="utf-8"))

    arms_agg: dict[str, Any] = {}
    for arm in present_arms:
        recs = [runs[f"{arm}_s{s}"] for s in SEEDS if f"{arm}_s{s}" in runs]
        n_ck = len(recs[0]["checkpoints"])
        traj = []
        for ci in range(n_ck):
            tok_m = recs[0]["checkpoints"][ci]["tokens_m"]
            traj.append({
                "tokens_m": tok_m,
                "intact_ppl": _stat([r["checkpoints"][ci]["lm_ppl"]["intact_ppl"] for r in recs]),
                "no_rom_ppl": _stat([r["checkpoints"][ci]["lm_ppl"]["no_rom_ppl"] for r in recs]),
                "no_early_mlp_ppl": _stat([r["checkpoints"][ci]["lm_ppl"]["no_early_mlp_ppl"] for r in recs]),
                "early_mlp_loss_delta": _stat([r["checkpoints"][ci]["lm_ppl"]["early_mlp_loss_delta"] for r in recs]),
                "rom_mean_gate_alpha": _stat([r["checkpoints"][ci]["lm_ppl"]["rom_mean_gate_alpha"] for r in recs]),
                "c1a_l64": _stat([r["checkpoints"][ci]["bare_0mlp_full"]["c1a_l64"] for r in recs]),
                "c2_l64": _stat([r["checkpoints"][ci]["bare_0mlp_full"]["c2_l64"] for r in recs]),
                "p2_shuf_l64": _stat([r["checkpoints"][ci]["bare_0mlp_full"]["p2_shuf_l64"] for r in recs]),
            })

        depth_agg = {
            ds: {
                m: _stat([r["depth_profile_100m"][ds][m] for r in recs])
                for m in ("c1a_l64", "c2_l64", "p2_shuf_l64")
            }
            for ds in DEPTH_SLICES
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
            "cos_ff90": _stat([r["operator_17o_100m"]["jac_cos_vs_algos"]["ff_rls_090"] for r in recs]),
            "cos_ff80": _stat([r["operator_17o_100m"]["jac_cos_vs_algos"]["ff_rls_080"] for r in recs]),
        }

        rob_agg: dict[str, Any] = {}
        for sk in ("full_L0_L11", "first_half_L0_L5"):
            if all(sk in r.get("robotics_100m", {}) for r in recs):
                rob_agg[sk] = {
                    env: {
                        "post_shock_rmse": _stat([float(r["robotics_100m"][sk][env]["post_shock_rmse"]) for r in recs]),
                        "pre_shock_rmse": _stat([float(r["robotics_100m"][sk][env]["pre_shock_rmse"]) for r in recs]),
                        "crash_rate": _stat([float(r["robotics_100m"][sk][env]["crash_rate"]) for r in recs]),
                    }
                    for env in ("quad2d", "arm2link")
                }

        arms_agg[arm] = {
            "seeds": [int(r["seed"]) for r in recs],
            "n_seeds": len(recs),
            "pe_variant": recs[0]["pe_variant"],
            "rom_site": recs[0]["rom_site"],
            "n_backbone_params": recs[0]["n_backbone_params"],
            "n_rom_params": recs[0]["n_rom_params"],
            "trajectory": traj,
            "depth_profile_100m": depth_agg,
            "operator_17o_100m": op_agg,
            "robotics_100m": rob_agg,
        }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17t_platonic_architecture",
        "arm_order": list(present_arms),
        "seeds": list(SEEDS),
        "arms": arms_agg,
        "runs": runs,
    }
    out_p = res_dir / "summary.json"
    atomic_write_json(out_p, summary)

    print(f"Merged {len(runs)} runs ({len(present_arms)} arms) -> {out_p}\n")
    hdr = (
        f"{'Arm':18s} | {'n':1s} | {'PPL':5s} | {'-L0..2':6s} | {'L0..3':6s} | {'L0..5':6s} | {'L6..11':6s} | "
        f"{'k100':5s} | {'Flush':5s} | {'12L Q2D/Arm':13s} | {'6L Q2D/Arm':13s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for arm in present_arms:
        a = arms_agg[arm]
        t = a["trajectory"][-1]
        dp = a["depth_profile_100m"]
        op = a["operator_17o_100m"]
        rb = a["robotics_100m"]
        r12 = f"{rb['full_L0_L11']['quad2d']['post_shock_rmse']['mean']:.4f}/{rb['full_L0_L11']['arm2link']['post_shock_rmse']['mean']:.3f}" if "full_L0_L11" in rb else "n/a"
        r6 = f"{rb['first_half_L0_L5']['quad2d']['post_shock_rmse']['mean']:.4f}/{rb['first_half_L0_L5']['arm2link']['post_shock_rmse']['mean']:.3f}" if "first_half_L0_L5" in rb else "n/a"
        print(
            f"{arm:18s} | {a['n_seeds']:1d} | {t['intact_ppl']['mean']:5.2f} | {t['no_early_mlp_ppl']['mean']:6.1f} | "
            f"{dp['early_L0_L3']['c1a_l64']['mean']:6.3f} | {dp['first_half_L0_L5']['c1a_l64']['mean']:6.3f} | "
            f"{dp['second_half_L6_L11']['c1a_l64']['mean']:6.3f} | {op['k100']['mean']:5.3f} | "
            f"{op['flush_ratio']['mean']:5.3f} | {r12:13s} | {r6:13s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
