"""Merge Phase Xb (Exp 17N: Controlled From-Scratch Non-Transformer Genesis)
results across all available seeds (n=2: 42, 101; and n=3: 202 when present) and 4
strictly data-identical 100M-token FineWeb-Edu architectures:
  - mamba2_selective   (full Mamba-2 selective SSM + Conv1d)
  - mamba2_no_conv1d   (-0.37% params: deletes short Conv1d before SSM)
  - mamba2_lti_s4      (fixed time-invariant LTI-S4 kernel + SiLU gate)
  - rwkv4_linear_rec   (1D-state linear recurrence without outer-product matrix state)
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

VARIANT_ORDER: tuple[str, ...] = (
    "mamba2_selective",
    "mamba2_no_conv1d",
    "mamba2_lti_s4",
    "rwkv4_linear_rec",
)
INTERVENTION_ORDER: tuple[str, ...] = (
    "no_conv1d",
    "conv1d_only",
    "no_selectivity",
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
    res_dir = _REPO_ROOT / "studies/borrowed_geometry/results/exp17n_non_transformer_genesis"
    runs_dir = res_dir / "runs"
    runs: dict[str, Any] = {}
    by_var: dict[str, list[dict[str, Any]]] = {v: [] for v in VARIANT_ORDER}

    for p in sorted(runs_dir.glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        v = rec["variant"]
        if v not in by_var:
            continue
        rid = f"{v}_s{rec['seed']}"
        runs[rid] = rec
        by_var[v].append(rec)

    for v in VARIANT_ORDER:
        by_var[v].sort(key=lambda r: int(r["seed"]))

    variants_agg: dict[str, Any] = {}
    for v in VARIANT_ORDER:
        recs = by_var[v]
        if not recs:
            continue
        n_ck = len(recs[0]["checkpoints"])
        traj = []
        for ci in range(n_ck):
            tok_m = recs[0]["checkpoints"][ci]["tokens_m"]
            traj.append({
                "tokens_m": tok_m,
                "intact_ppl": _stat([r["checkpoints"][ci]["lm_ppl"]["intact_ppl"] for r in recs]),
                "c1a_l16": _stat([r["checkpoints"][ci]["c1a_l16"] for r in recs]),
                "c1a_l64": _stat([r["checkpoints"][ci]["c1a_l64"] for r in recs]),
                "c2_l16": _stat([r["checkpoints"][ci]["c2_l16"] for r in recs]),
                "c2_l64": _stat([r["checkpoints"][ci]["c2_l64"] for r in recs]),
                "p2_shuf_l16": _stat([r["checkpoints"][ci]["p2_shuf_l16"] for r in recs]),
                "p2_shuf_l64": _stat([r["checkpoints"][ci]["p2_shuf_l64"] for r in recs]),
            })

        last_recs = [r["checkpoints"][-1] for r in recs]
        rs_agg = {
            m: _stat([lr["rowshuffle"][m] for lr in last_recs])
            for m in ("c1a_l64", "c2_l64", "p2_shuf_l64")
        }

        interv_agg: dict[str, Any] = {}
        for ik in INTERVENTION_ORDER:
            ivals = [lr["interventions"][ik] for lr in last_recs if ik in (lr.get("interventions") or {})]
            if ivals:
                interv_agg[ik] = {
                    m: _stat([iv[m] for iv in ivals])
                    for m in ("c1a_l64", "c2_l64", "p2_shuf_l64")
                }

        stitch_agg: dict[str, Any] = {}
        for tk in ("c1a", "c2"):
            srecs = [lr["feynman_v2_stitch"][tk] for lr in last_recs if tk in (lr.get("feynman_v2_stitch") or {})]
            if not srecs:
                continue
            stitch_agg[tk] = {}
            for dk in ("model_to_fv2_ridge", "fv2_to_model_ridge", "model_to_fv2_proc", "fv2_to_model_proc"):
                dvals = [sr[dk] for sr in srecs if dk in sr and isinstance(sr[dk], dict) and "stitched_mse" in sr[dk]]
                if dvals:
                    # Require BOTH airtight_pass AND genuine source-parent viability (intact_src_mse < 0.65)
                    # so a dead 0%-MLP parent passing raw inputs via residual skip into Feynman v2 is NEVER
                    # counted as a cross-paradigm stitch pass!
                    true_passes = sum(
                        1 for x in dvals
                        if x.get("airtight_pass") and float(x.get("intact_src_mse", 1.0)) < 0.65
                    )
                    stitch_agg[tk][dk] = {
                        "stitched_mse": _stat([float(x["stitched_mse"]) for x in dvals]),
                        "intact_src_mse": _stat([float(x.get("intact_src_mse", 1.0)) for x in dvals]),
                        "perm_mean": _stat([float(x["perm_mean"]) for x in dvals]),
                        "perm_z": _stat([float(x["perm_z"]) for x in dvals]),
                        "airtight_passes": int(true_passes),
                        "raw_airtight_passes": int(sum(1 for x in dvals if x.get("airtight_pass"))),
                        "n": len(dvals),
                    }

        variants_agg[v] = {
            "seeds": [int(r["seed"]) for r in recs],
            "n_seeds": len(recs),
            "n_params": int(recs[0]["n_params"]),
            "trajectory": traj,
            "rowshuffle_100m": rs_agg,
            "interventions_100m": interv_agg,
            "feynman_v2_stitch_100m": stitch_agg,
        }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17n_non_transformer_genesis",
        "variant_order": list(VARIANT_ORDER),
        "variants": variants_agg,
        "runs": runs,
    }
    out_p = res_dir / "summary.json"
    atomic_write_json(out_p, summary)

    print(f"Merged {len(runs)} Exp 17N runs -> {out_p}\n")
    hdr = (
        f"{'Variant':18s} | {'Seeds':10s} | {'Params':7s} | {'100M PPL':8s} | "
        f"{'C1a':7s} | {'RS C1a':7s} | {'C2':7s} | {'Shuf-P2':7s} | {'Stitch M->Fv2 (Ridge C1a)':25s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for v in VARIANT_ORDER:
        if v not in variants_agg:
            continue
        va = variants_agg[v]
        t_end = va["trajectory"][-1]
        rs = va["rowshuffle_100m"]
        st = va["feynman_v2_stitch_100m"].get("c1a", {}).get("model_to_fv2_ridge")
        st_s = (
            f"{st['stitched_mse']['mean']:.3f} (z={st['perm_z']['mean']:+.0f}, {st['airtight_passes']}/{st['n']} pass)"
            if st else "n/a"
        )
        print(
            f"{v:18s} | {','.join(map(str, va['seeds'])):10s} | {va['n_params']/1e6:6.2f}M | "
            f"{t_end['intact_ppl']['mean']:8.2f} | {t_end['c1a_l64']['mean']:7.4f} | "
            f"{rs['c1a_l64']['mean']:7.4f} | {t_end['c2_l64']['mean']:7.4f} | "
            f"{t_end['p2_shuf_l64']['mean']:7.4f} | {st_s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
