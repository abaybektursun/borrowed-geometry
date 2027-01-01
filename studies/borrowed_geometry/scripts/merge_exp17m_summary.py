#!/usr/bin/env python3
"""Merge all Exp 17M (Phase X: Non-Transformer Platonic Universality) per-item JSONs
into unified ``phase1_summary.json``, ``phase2_summary.json``, ``phase3_summary.json``,
and ``summary.json``, and print clean verification tables directly from the metal.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json


def main() -> int:
    base = _REPO_ROOT / "studies/borrowed_geometry/results/exp17m_ssm_universality"
    p1_dir = base / "phase1_non_transformer_physics"
    p2_dir = base / "phase2_cross_paradigm_stitch"
    p3_dir = base / "phase3_cross_paradigm_robotics"

    # ---- Phase 1 ----
    p1_models: dict[str, Any] = {}
    for fp in sorted(p1_dir.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        tag = str(d.get("tag", fp.stem))
        p1_models[tag] = d
    p1_summary = {
        "schema_version": SCHEMA_VERSION,
        "phase": "phase1_non_transformer_physics",
        "n_models": len(p1_models),
        "models": p1_models,
    }
    atomic_write_json(base / "phase1_summary.json", p1_summary)

    # ---- Phase 2 ----
    p2_pairs: dict[str, Any] = {}
    for fp in sorted(p2_dir.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        p2_pairs[fp.stem] = d
    p2_summary = {
        "schema_version": SCHEMA_VERSION,
        "phase": "phase2_cross_paradigm_stitch",
        "n_pairs": len(p2_pairs),
        "pairs": p2_pairs,
    }
    atomic_write_json(base / "phase2_summary.json", p2_summary)

    # ---- Phase 3 ----
    p3_pairs: dict[str, Any] = {}
    classical: dict[str, Any] = {}
    cl_path = p3_dir / "classical_baselines.json"
    if cl_path.is_file():
        classical = json.loads(cl_path.read_text(encoding="utf-8"))
    for fp in sorted(p3_dir.glob("teleport_*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        pair_key = str(d.get("pair", fp.stem.replace("teleport_", "")))
        p3_pairs[pair_key] = d
    p3_summary = {
        "schema_version": SCHEMA_VERSION,
        "phase": "phase3_cross_paradigm_robotics",
        "classical_baselines": classical,
        "n_pairs": len(p3_pairs),
        "pairs": p3_pairs,
    }
    atomic_write_json(base / "phase3_summary.json", p3_summary)

    # ---- Unified Summary ----
    unified = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17m_ssm_non_transformer_universality",
        "phase1_models": sorted(p1_models.keys()),
        "phase2_pairs": sorted(p2_pairs.keys()),
        "phase3_pairs": sorted(p3_pairs.keys()),
        "phase1_summary_path": "phase1_summary.json",
        "phase2_summary_path": "phase2_summary.json",
        "phase3_summary_path": "phase3_summary.json",
    }
    atomic_write_json(base / "summary.json", unified)

    # ---- Print Metal Verification Tables ----
    print(f"=== PHASE 1 ({len(p1_models)} models) ===")
    for tag, d in p1_models.items():
        sl = d.get("opt_slice", [])
        conds = d.get("conditions", {})
        print(f"\n[{tag}] family={d.get('family')} d={d.get('hidden_size')} N={d.get('state_size')} best={d.get('best_band')} L{sl}")
        for cname, cv in conds.items():
            c1 = cv.get("c1a", {}).get("eval_l64", float("nan"))
            c2 = cv.get("c2", {}).get("eval_l64", float("nan"))
            p2 = cv.get("shuf_p2", {}).get("eval_l64", float("nan"))
            print(f"  {cname:16s}: C1a={c1:.4f}  C2={c2:.4f}  Shuf-P2={p2:.4f}")

    print(f"\n=== PHASE 2 ({len(p2_pairs)} stitches) ===")
    for key, d in p2_pairs.items():
        ia = d["intact_a"]["eval_l64"]
        ib = d["intact_b"]["eval_l64"]
        print(f"\n[{key}] intact A={ia:.4f}, B={ib:.4f}")
        for dk in ("a_to_b", "b_to_a"):
            r = d["airtight"][dk]["ridge"]
            p = d["airtight"][dk]["procrustes"]
            s = d["zero_shear_sw"][dk]
            print(
                f"  {dk}: Ridge={r['stitched_mse']:.4f}(b1={r['byp1_mse']:.3f},b2={r['byp2_mse']:.3f},z={r['perm_z']:+.1f},pass={r['airtight_pass']}) "
                f"| Iso={p['stitched_mse']:.4f}(z={p['perm_z']:+.1f}) "
                f"| SW_O_D={s['sw_orth_mse']:.4f}(null={s['sw_rand_mean_mse']:.4f},R2={s['sw_fit_r2']:.3f},aniso={s['sw_aniso_ratio']:.1f},orth={s['sw_orth_err']:.1e})"
            )

    print(f"\n=== PHASE 3 ({len(p3_pairs)} robotics teleports) ===")
    for key, d in p3_pairs.items():
        gd = d["gauge_diagnostics"]
        print(
            f"\n[{key}] d={d['d_src']}->{d['d_tgt']} | Bus R2_out: Iso={gd['out_proc_ols_fit_r2']:.4f} "
            f"SW_O_D={gd['out_sw_orth_fit_r2']:.4f}(aniso={gd['out_sw_orth_aniso_ratio']:.2f},orth={gd['out_sw_orth_orth_err']:.1e},null={gd['out_sw_rand_mean_r2']:.4f}) "
            f"Ridge={gd['out_ridge_fit_r2']:.4f}"
        )
        for env in ("quad2d", "arm2link"):
            ed = d["envs"][env]
            def _f(k: str) -> str:
                v = ed[k]
                return f"{v['post_shock_rmse']:.4f}({100*v['crash_rate']:.0f}%)"
            print(
                f"  {env:8s}: Src={_f('source_eval')} | Native={_f('native_target')} | "
                f"Iso={_f('zeroshot_iso_proc')} | SW_O_D={_f('zeroshot_sw_orth')} | "
                f"Ridge={_f('zeroshot_ridge')} | Null={_f('zeroshot_sw_rand_mean')} | "
                f"RS_SW={_f('row_shuffle_sw_orth')} | RS_R={_f('row_shuffle_ridge')}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
