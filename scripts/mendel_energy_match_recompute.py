"""Recompute an arm's contrast on the cells where its energy-matched control ACTUALLY matched.

WHY THIS SCRIPT EXISTS. MN-6 and MN-2 both ran before `mendel_core.energy_matched_control`, so
their energy-matched controls were built by `conserved_core_probes.energy_matched_subspace` with
no check that the match held. It frequently did not: the routine returns its closest attempt whether or not
it met `tol`, and on this substrate 39.7% of MN-6's cells missed by more than 3%, the worst by
350x. The bias runs TOWARD the arm's conclusion — a control that captures more activation energy
than the sink shows a higher write fraction and inflates apparent sink-avoidance — so the number
cannot stand on the run's own aggregate alone.

The banked atlas carries `e_sink_target` and `e_matched_actual` per row, so the restriction is
recoverable from the artifact without re-running the arm. This script recomputes three contrasts
from that artifact and writes them beside it:

    all cells      the frozen rule, exactly as scored at run time and NOT swapped (§6/e)
    matched cells  the same rule restricted to cells where the control met its own tolerance
    haar band      the sink against the random band, which has no energy-matching dependency

All three are written whatever they say (§6/b banks both readings). Provenance discipline: this
reads the parquet, never a prior summary of it.

FAIL LOUD: no try/except, no fallback.
"""
import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd

from infra.pg import mendel_core as MC

# The two arms that shipped with the unchecked control, and the flag spellings each used. The
# spellings genuinely differ between the jobs; guessing one and silently getting NaN is worse than
# failing, so both are named and an atlas carrying neither is an error.
ARMS = {
    "MN-6": {"atlas": "s3://pg-lineage-769063704696/results/mendel_mn6_v1/out/atlas.parquet",
             "statistic": "lora_write_fraction",
             "target": "e_sink_target", "achieved": "e_matched_actual",
             "group": "item_id"},
    "MN-2": {"atlas": "s3://pg-lineage-769063704696/results/mendel_ftfam_v1/out/atlas.parquet",
             "statistic": "faculty_write_fraction",
             "target": "e_sink", "achieved": "e_matched",
             "group": "item_id"},
}


def load_atlas(src: str, cache: pathlib.Path) -> pd.DataFrame:
    if src.startswith("s3://"):
        cache.parent.mkdir(parents=True, exist_ok=True)
        if not cache.exists():
            subprocess.run(["aws", "s3", "cp", src, str(cache), "--profile", "fuelos",
                            "--region", "us-east-1", "--quiet"], check=True)
        src = str(cache)
    return pd.read_parquet(src)


def paired_frame(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """One row per (adapter, type, layer) with the three arms of the trinity side by side.

    Pairing on the CELL is what makes the difference a paired statistic: sink and control are two
    measurements of the same ΔW, so the adapter-to-adapter variance in write magnitude — which is
    large and uninteresting — cancels.
    """
    # The trinity rows only. The atlas also carries a single pooled SHUFFLE row for this statistic
    # (the repo-label permutation), which is an aggregate over cells and has no per-cell energy
    # flags — including it would KeyError rather than silently skew, but it is dropped by name so
    # the intent is on the page.
    d = df[(df["statistic"] == spec["statistic"])
           & df["control_id"].isin([MC.TREATMENT, MC.STRUCTURED, MC.HAAR])].copy()
    assert len(d), f"no {spec['statistic']} trinity rows in this atlas"
    probe = json.loads(d["flags"].iloc[0])
    assert spec["target"] in probe and spec["achieved"] in probe, (
        f"this atlas spells its energy flags {sorted(probe)}, not "
        f"{spec['target']!r}/{spec['achieved']!r} — the arm spec is wrong for this file")

    def rel(f):
        g = json.loads(f)
        return abs(g[spec["achieved"]] - g[spec["target"]]) / g[spec["target"]]

    d["rel_error"] = d["flags"].map(rel)
    key = [spec["group"], "type", "layer"]
    wide = d.pivot_table(index=key, columns="bank_id", values="value").reset_index()
    wide["rel_error"] = d.groupby(key)["rel_error"].first().values
    wide["matched"] = wide["rel_error"] <= MC.ENERGY_MATCH_TOL
    assert {"sink", "energy_matched", "haar"} <= set(wide.columns), sorted(wide.columns)
    return wide


def sign_test_p(n_below: int, n: int) -> float:
    """Exact two-sided binomial sign test: how surprising is `n_below` of `n` adapters below zero
    if the sign were a coin flip?

    Written out rather than routed through `permutation_pvalue`, which permutes GROUP LABELS on a
    value vector and answers a different question entirely — handed synthetic labels it returns
    ~0.73 here against the true 3.7e-11. The sign test is the right null for "does the direction
    replicate across adapters", because it uses only the sign and so cannot be moved by one
    adapter with a large delta.
    """
    assert 0 <= n_below <= n and n > 0, (n_below, n)
    tail = min(n_below, n - n_below)
    p = 2.0 * sum(math.comb(n, i) for i in range(tail + 1)) / 2.0 ** n
    return float(min(1.0, p))


def contrasts(wide: pd.DataFrame, seed: int, group: str) -> dict:
    ok = wide[wide["matched"]]
    per_adapter = (wide.groupby(group)[["sink", "energy_matched"]].mean()
                   .assign(delta=lambda x: x["sink"] - x["energy_matched"]))
    ok_adapter = (ok.groupby(group)[["sink", "energy_matched"]].mean()
                  .assign(delta=lambda x: x["sink"] - x["energy_matched"]))
    n_below = int((ok_adapter["delta"] < 0).sum())
    return {
        "n_cells": int(len(wide)),
        "n_cells_matched": int(len(ok)),
        "frac_matched": float(len(ok) / len(wide)),
        "worst_rel_error": float(wide["rel_error"].max()),
        "median_rel_error": float(wide["rel_error"].median()),
        "tol": MC.ENERGY_MATCH_TOL,
        "all_cells": MC.paired_delta_ci(wide["sink"].tolist(),
                                        wide["energy_matched"].tolist(), seed=seed),
        "matched_cells": MC.paired_delta_ci(ok["sink"].tolist(),
                                            ok["energy_matched"].tolist(), seed=seed),
        "haar_band": MC.paired_delta_ci(wide["sink"].tolist(), wide["haar"].tolist(), seed=seed),
        "group_level_matched": MC.paired_delta_ci(ok_adapter["sink"].tolist(),
                                                    ok_adapter["energy_matched"].tolist(),
                                                    seed=seed),
        "group_key": group,
        "n_groups": int(len(per_adapter)),
        "n_groups_below_on_matched_cells": n_below,
        "sign_test_p_matched": sign_test_p(n_below, len(ok_adapter)),
        # the analytic sanity check that found the defect in the first place
        "haar_mean_measured": float(wide["haar"].mean()),
        "haar_mean_analytic_sqrt_k_over_d": float(np.sqrt(32 / 2048)),
    }


def main():
    ap = argparse.ArgumentParser(description="energy-match restriction, from the banked artifact")
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--atlas", default=None, help="override the arm's default atlas URI")
    ap.add_argument("--out", required=True)
    # NOT next to --out: that directory is the banked-artifact tree, and `pg.package_code` tars the
    # WORKING TREE, so a cached parquet there ships to every subsequent instance.
    ap.add_argument("--cache", default=".mendel_cache",
                    help="where to keep the downloaded atlas (kept out of the artifact tree)")
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()
    spec = dict(ARMS[a.arm])
    if a.atlas:
        spec["atlas"] = a.atlas
    out = pathlib.Path(a.out)
    # Keyed on the SOURCE URI, not the arm. Keying on the arm meant MN-2's two runs -- the 10-FT
    # v2 and the 24-FT v1 -- collided in one cache file, so asking for v1 silently re-read v2 and
    # wrote a result labelled with v1's URI. Caught only because the cell count did not match what
    # the job reported. A cache that can mislabel provenance is worse than no cache.
    cache = (pathlib.Path(a.cache) /
             f"{a.arm.lower()}_{hashlib.sha256(spec['atlas'].encode()).hexdigest()[:12]}.parquet")
    wide = paired_frame(load_atlas(spec["atlas"], cache), spec)
    res = {"arm": a.arm, "source": spec["atlas"], "statistic": spec["statistic"],
           **contrasts(wide, a.seed, spec["group"])}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, sort_keys=True))
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=2))
    for k in ("all_cells", "matched_cells", "haar_band", "group_level_matched"):
        print(f"{k:24s} {res[k]['delta_mean']:+.5f} "
              f"[{res[k]['ci_lo']:+.5f}, {res[k]['ci_hi']:+.5f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
