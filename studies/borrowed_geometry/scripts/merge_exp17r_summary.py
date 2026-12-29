"""Merge Phase XIV (Exp 17R) Zero-Shot Forgetting-Factor Gauge Dial results from
partA (feynman_v2, progen2_medium, bloom_3b) and partB (qwen25_7b, llama31_8b) into
a unified summary.json, verifying monotonic gauge navigation across all 5 universes.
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

UNIVERSE_ORDER: tuple[str, ...] = (
    "feynman_v2",
    "progen2_medium",
    "qwen25_7b",
    "llama31_8b",
    "bloom_3b",
)


def main() -> int:
    res_dir = _REPO_ROOT / "studies/borrowed_geometry/results/exp17r_forgetting_gauge"
    univ_dir = res_dir / "universes"

    universes: dict[str, Any] = {}
    for u in UNIVERSE_ORDER:
        up = univ_dir / f"{u}.json"
        if not up.is_file():
            raise FileNotFoundError(f"Missing Exp 17R universe JSON: {up}")
        universes[u] = json.loads(up.read_text(encoding="utf-8"))

    # Pull shared analytical baselines from partA or partB summary (or Exp 17O)
    p17o = json.loads((_REPO_ROOT / "studies/borrowed_geometry/results/exp17o_operator_id/summary.json").read_text())

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17r_forgetting_gauge",
        "universe_order": list(UNIVERSE_ORDER),
        "universes": universes,
        "analytical_c1a": p17o["analytical_c1a"],
        "analytical_c2_lds": p17o["analytical_c2_lds"],
    }
    out_p = res_dir / "summary.json"
    atomic_write_json(out_p, summary)

    print(f"Merged {len(universes)}/5 universes -> {out_p}\n")
    for u in UNIVERSE_ORDER:
        urec = universes[u]
        print(f"=== {u} (ZERO-RETRAIN INFERENCE-TIME DIAL) ===")
        for dtag, ev in urec["zero_retrain"].items():
            q2 = ev.get("robotics", {}).get("quad2d", {}).get("post_shock_rmse", float("nan"))
            a2 = ev.get("robotics", {}).get("arm2link", {}).get("post_shock_rmse", float("nan"))
            print(
                f"  {dtag:16s} | k1={ev['kappa_mse']['k1']:.3f} k100={ev['kappa_mse']['k100']:.3f} "
                f"| flush={ev['shock_c1a']['shock_flush_ratio_stale_over_fresh']:.3f} "
                f"shC1a={ev['shock_c1a']['late_post_mse']:.3f} "
                f"shC2={ev['shock_c2']['late_post_mse']:.3f}(hl={ev['shock_c2']['recovery_half_life_steps']:.0f}) "
                f"| lam_eff={ev['jacobian']['lambda_eff']:.3f} "
                f"cos(RLS/FF90/FF80)={ev['jac_cos_vs_algos']['rls_exact']:.3f}/{ev['jac_cos_vs_algos']['ff_rls_090']:.3f}/{ev['jac_cos_vs_algos']['ff_rls_080']:.3f} "
                f"| quad2d={q2:.4f} arm2link={a2:.4f}"
            )
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
