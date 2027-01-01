"""Merge Phase XVII (Exp 17U: GPT-2-Small 126M-Param V=16,384 300M-Token Scaling Law
& Cross-Universe Falsification on UniRef50 V=32 Single-AA Proteins and V=4096 Pure
Symbolic Integers) across all completed regimes, arms, and seeds.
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

REGIME_ORDER: tuple[str, ...] = ("gpt125m_english", "proteins_aa32", "integers_v4096")
ARM_ORDER: tuple[str, ...] = ("rope_baseline", "rope_compact_L2", "alibi_compact_L2")
SEED_ORDER: tuple[int, ...] = (42, 101, 202)
DEPTH_SLICES: tuple[str, ...] = ("early_L0_L3", "first_half", "second_half", "full")


def _stat(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 5),
        "std": round(float(arr.std(ddof=0)), 5),
        "min": round(float(arr.min()), 5),
        "max": round(float(arr.max()), 5),
    }


def _find_run_files(res_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not res_dir.is_dir():
        return found
    for p in sorted(res_dir.rglob("*.json")):
        if p.name == "summary.json" or p.name == "meta.json":
            continue
        if p.parent.name != "runs":
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rid = d.get("run_id")
        if rid and "checkpoints" in d and "depth_profile_final" in d:
            found[str(rid)] = p
    return found


def main() -> int:
    res_dir = _REPO_ROOT / "studies/borrowed_geometry/results/exp17u_scaling_and_universes"
    run_paths = _find_run_files(res_dir)
    runs: dict[str, Any] = {
        rid: json.loads(p.read_text(encoding="utf-8")) for rid, p in sorted(run_paths.items())
    }

    regimes_agg: dict[str, Any] = {}
    for regime in REGIME_ORDER:
        arms_agg: dict[str, Any] = {}
        present_arms: list[str] = []
        for arm in ARM_ORDER:
            recs = [
                runs[f"{regime}_{arm}_s{s}"]
                for s in SEED_ORDER
                if f"{regime}_{arm}_s{s}" in runs
            ]
            if not recs:
                continue
            present_arms.append(arm)

            # Trajectory across checkpoints (aligned by tokens_m)
            n_ck = min(len(r["checkpoints"]) for r in recs)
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
                    m: _stat([r["depth_profile_final"][ds][m] for r in recs])
                    for m in ("c1a_l64", "c2_l64", "p2_shuf_l64")
                }
                for ds in DEPTH_SLICES
            }

            op_agg = {
                "c1a_l64": _stat([r["operator_17o_final"]["c1a_l64"] for r in recs]),
                "k1": _stat([r["operator_17o_final"]["kappa_mse"]["k1"] for r in recs]),
                "k100": _stat([r["operator_17o_final"]["kappa_mse"]["k100"] for r in recs]),
                "flush_ratio": _stat([r["operator_17o_final"]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"] for r in recs]),
                "shock_c1a_late": _stat([r["operator_17o_final"]["shock_c1a"]["late_post_mse"] for r in recs]),
                "shock_c2_late": _stat([r["operator_17o_final"]["shock_c2"]["late_post_mse"] for r in recs]),
                "shock_c2_hl": _stat([r["operator_17o_final"]["shock_c2"]["recovery_half_life_steps"] for r in recs]),
                "d16_l64": _stat([r["operator_17o_final"]["d16_l64"] for r in recs]),
                "cos_rls": _stat([r["operator_17o_final"]["jac_cos_vs_algos"]["rls_exact"] for r in recs]),
                "cos_ff90": _stat([r["operator_17o_final"]["jac_cos_vs_algos"]["ff_rls_090"] for r in recs]),
                "cos_ff80": _stat([r["operator_17o_final"]["jac_cos_vs_algos"]["ff_rls_080"] for r in recs]),
            }

            rob_agg: dict[str, Any] = {}
            for sk in ("full", "first_half"):
                if all(sk in r.get("robotics_final", {}) for r in recs):
                    rob_agg[sk] = {
                        env: {
                            "post_shock_rmse": _stat([float(r["robotics_final"][sk][env]["post_shock_rmse"]) for r in recs]),
                            "pre_shock_rmse": _stat([float(r["robotics_final"][sk][env]["pre_shock_rmse"]) for r in recs]),
                            "crash_rate": _stat([float(r["robotics_final"][sk][env]["crash_rate"]) for r in recs]),
                        }
                        for env in ("quad2d", "arm2link")
                    }

            arms_agg[arm] = {
                "seeds": [int(r["seed"]) for r in recs],
                "n_seeds": len(recs),
                "pe_variant": recs[0]["pe_variant"],
                "rom_site": recs[0]["rom_site"],
                "n_layers": int(recs[0]["n_layers"]),
                "hidden_size": int(recs[0]["hidden_size"]),
                "vocab_size": int(recs[0]["vocab_size"]),
                "n_backbone_params": int(recs[0]["n_backbone_params"]),
                "n_rom_params": int(recs[0]["n_rom_params"]),
                "trajectory": traj,
                "depth_profile_final": depth_agg,
                "operator_17o_final": op_agg,
                "robotics_final": rob_agg,
            }

        if present_arms:
            regimes_agg[regime] = {
                "arm_order": present_arms,
                "arms": arms_agg,
            }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17u_scaling_and_universes",
        "regime_order": list(regimes_agg.keys()),
        "regimes": regimes_agg,
        "runs": runs,
    }
    res_dir.mkdir(parents=True, exist_ok=True)
    out_p = res_dir / "summary.json"
    atomic_write_json(out_p, summary)

    print(f"Merged {len(runs)} Exp 17U runs across {len(regimes_agg)} regimes -> {out_p}\n")
    for regime, reg_d in regimes_agg.items():
        print(f"=== {regime} ===")
        hdr = (
            f"{'Arm':18s} | {'n':1s} | {'PPL':6s} | {'-L0..2':7s} | {'dL':5s} | "
            f"{'Early':5s} | {'1stH':5s} | {'2ndH':5s} | {'Full':5s} | {'k100':5s} | {'Flush':5s} | "
            f"{'Full Q2D/Arm':13s} | {'Half Q2D/Arm':13s}"
        )
        print(hdr)
        print("-" * len(hdr))
        for arm in reg_d["arm_order"]:
            a = reg_d["arms"][arm]
            t = a["trajectory"][-1]
            dp = a["depth_profile_final"]
            op = a["operator_17o_final"]
            rb = a["robotics_final"]
            rf = f"{rb['full']['quad2d']['post_shock_rmse']['mean']:.4f}/{rb['full']['arm2link']['post_shock_rmse']['mean']:.3f}" if "full" in rb else "n/a"
            rh = f"{rb['first_half']['quad2d']['post_shock_rmse']['mean']:.4f}/{rb['first_half']['arm2link']['post_shock_rmse']['mean']:.3f}" if "first_half" in rb else "n/a"
            print(
                f"{arm:18s} | {a['n_seeds']:1d} | {t['intact_ppl']['mean']:6.2f} | "
                f"{t['no_early_mlp_ppl']['mean']:7.1f} | {t['early_mlp_loss_delta']['mean']:5.2f} | "
                f"{dp['early_L0_L3']['c1a_l64']['mean']:5.3f} | {dp['first_half']['c1a_l64']['mean']:5.3f} | "
                f"{dp['second_half']['c1a_l64']['mean']:5.3f} | {dp['full']['c1a_l64']['mean']:5.3f} | "
                f"{op['k100']['mean']:5.3f} | {op['flush_ratio']['mean']:5.3f} | {rf:13s} | {rh:13s}"
            )
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
