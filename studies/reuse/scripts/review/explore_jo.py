"""Exploratory, after the Opus read of SPEC5 (2026-11-02): the scale-free quantity J/O*, the pole's mean activation on the new cluster's
contexts over its mean on the old cluster's, per checkpoint and aligned to the top-50 birth, from the dating bank alone. No rule attaches.
Also the two-step gain (J/O* at t_b over t_b-2), the share of cases with J below O* at t_b, and a doubling count of J/O* between adjacent
checkpoints. A (case, checkpoint) pair enters when it is valid under the 5b scale rule and the old cluster's mean is positive (the share
dropped is reported). Bootstrap over neurons, 2,000 draws, seed 1.

    python3 studies/reuse/scripts/review/explore_jo.py --verdict studies/reuse/results/dating/amend5b/verdict_dating.json --out studies/reuse/results/dating
"""
import argparse
import collections
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PRIM, FRESH, MUTED, GRID, INK = "#0072B2", "#E69F00", "#666666", "#DDDDDD", "#222222"


def boot(rows, stat, nb=2000, seed=1):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["neuron"]].append(r)
    ks = sorted(by)
    rng = np.random.default_rng(seed)
    vals = np.array([stat([r for i in rng.choice(len(ks), len(ks)) for r in by[ks[i]]]) for _ in range(nb)], float)
    vals = vals[np.isfinite(vals)]
    return {"value": float(stat(rows)), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)), "n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = json.load(open(a.verdict))
    out = pathlib.Path(a.out)
    cases = [c for c in V["cases"] if c["live"]]
    ts = list(range(16))
    for c in cases:
        c["jo"] = {t: c["mean_J"][t] / c["mean_O"][t] for t in ts if c["valid"][t] and c["mean_O"][t] > 0}
        b = c["birth"]
        c["gain"] = (c["jo"][b] / c["jo"][b - 2]) if (b in c["jo"] and b - 2 in c["jo"]) else float("nan")
        c["below"] = c["mean_J"][b] < c["mean_O"][b]
        pairs = [(t, t + 1) for t in ts[:-1] if t in c["jo"] and t + 1 in c["jo"]]
        c["jo_dbl"] = [(t, u) for t, u in pairs if c["jo"][t] > 0 and c["jo"][u] >= 2 * c["jo"][t]]
        others = [c["jo"][t + 2] / c["jo"][t] for t in ts[:-2] if t in c["jo"] and t + 2 in c["jo"] and t + 2 != b and c["jo"][t] > 0]
        c["gain_elsewhere"] = float(np.median(others)) if others else float("nan")
        c["gain_over_elsewhere"] = (c["gain"] / c["gain_elsewhere"]) if (np.isfinite(c["gain"]) and np.isfinite(c["gain_elsewhere"]) and c["gain_elsewhere"] > 0) else float("nan")
    res = {"rule": "none: exploratory, after the read", "entry": "valid under the 5b scale rule and mean_O > 0", "seed": 1}
    offs = list(range(-8, 4))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=160, gridspec_kw={"width_ratios": [1.2, 1.0]})
    for tag, col in (("primary", PRIM), ("fresh", FRESH)):
        rs = [c for c in cases if c["set"] == tag]
        curve = {t: {"median": float(np.median([c["jo"][t] for c in rs if t in c["jo"]])), "n": sum(t in c["jo"] for c in rs),
                     "n_valid": sum(c["valid"][t] for c in rs)} for t in ts}
        R = np.array([[c["jo"].get(c["birth"] + o, np.nan) if 0 <= c["birth"] + o < 16 else np.nan for o in offs] for c in rs])
        aligned = {o: {"median": float(np.nanmedian(R[:, i])), "q25": float(np.nanpercentile(R[:, i], 25)), "q75": float(np.nanpercentile(R[:, i], 75)),
                       "n": int(np.isfinite(R[:, i]).sum())} for i, o in enumerate(offs)}
        gain = boot([c for c in rs if np.isfinite(c["gain"])], lambda xs: float(np.median([x["gain"] for x in xs])))
        g_else = boot([c for c in rs if np.isfinite(c["gain_elsewhere"])], lambda xs: float(np.median([x["gain_elsewhere"] for x in xs])))
        g_rel = boot([c for c in rs if np.isfinite(c["gain_over_elsewhere"])], lambda xs: float(np.median([x["gain_over_elsewhere"] for x in xs])))
        below = float(np.mean([c["below"] for c in rs]))
        at_b = boot(rs, lambda xs: float(np.median([x["jo"][x["birth"]] for x in xs if x["birth"] in x["jo"]])))
        dbl = boot(rs, lambda xs: float(np.mean([bool(x["jo_dbl"]) for x in xs])))
        n_dbl = sum(len(c["jo_dbl"]) for c in rs); n_dbl_b = sum(1 for c in rs for t, u in c["jo_dbl"] if u == c["birth"])
        res[tag] = {"n": len(rs), "curve": curve, "aligned": aligned, "two_step_gain_at_tb": gain, "two_step_gain_elsewhere_median": g_else,
                    "gain_at_tb_over_own_gain_elsewhere": g_rel, "share_J_below_O_at_tb": below,
                    "median_JO_at_tb": at_b, "share_with_a_doubling_of_JO": dbl, "n_doubling_pairs": n_dbl, "n_doubling_pairs_ending_at_tb": n_dbl_b}
        print(f"{tag}: n {len(rs)} | J/O* at t_b {at_b['value']:.3f} [{at_b['lo']:.3f}, {at_b['hi']:.3f}] | two-step gain {gain['value']:.3f} [{gain['lo']:.3f}, {gain['hi']:.3f}] (n {gain['n']}) | gain elsewhere {g_else['value']:.3f} [{g_else['lo']:.3f}, {g_else['hi']:.3f}] | gain at t_b over own gain elsewhere {g_rel['value']:.3f} [{g_rel['lo']:.3f}, {g_rel['hi']:.3f}] (n {g_rel['n']}) | J below O* at t_b {below:.2f} | share with a doubling of J/O* {dbl['value']:.3f} [{dbl['lo']:.3f}, {dbl['hi']:.3f}], pairs {n_dbl}, ending at t_b {n_dbl_b}")
        print("   J/O* median by t: " + ", ".join(f"T_{t} {curve[t]['median']:.2f} ({curve[t]['n']}/{curve[t]['n_valid']})" for t in ts))
        print("   aligned: " + ", ".join(f"{o:+d} {aligned[o]['median']:.2f} ({aligned[o]['n']})" for o in offs))
        ax = axes[0]
        ax.fill_between(offs, [aligned[o]["q25"] for o in offs], [aligned[o]["q75"] for o in offs], color=col, alpha=0.15, lw=0)
        ax.plot(offs, [aligned[o]["median"] for o in offs], color=col, lw=2.2, marker="o", ms=4, label=f"{tag} (n at t_b {aligned[0]['n']})")
        ax = axes[1]
        ax.plot(ts, [curve[t]["median"] for t in ts], color=col, lw=2.2, marker="o", ms=4, label=tag)
    ax = axes[0]
    ax.axhline(1.0, color=MUTED, lw=1.0, ls=":")
    ax.axvline(0, color=MUTED, lw=1.0, ls=":")
    ax.set_ylim(0, 1.6)
    ax.set_xticks(offs)
    ax.set_xlabel("grid checkpoints from UNITE's birth (J's median activation reaches the pole's 99.9th percentile)", color=INK, fontsize=8)
    ax.set_ylabel("J/O*: the pole's mean activation on the new cluster over the old", color=INK, fontsize=8)
    ax.set_title("Scale-free: the new cluster relative to the old, aligned to the birth (median, interquartile band)", color=INK, fontsize=9)
    g = res["primary"]["two_step_gain_at_tb"]; g2 = res["fresh"]["two_step_gain_at_tb"]
    r1, r2 = res["primary"]["gain_at_tb_over_own_gain_elsewhere"], res["fresh"]["gain_at_tb_over_own_gain_elsewhere"]
    ax.text(0.02, 0.97, f"gain from t_b−2 to t_b: primary {g['value']:.2f} [{g['lo']:.2f}, {g['hi']:.2f}], fresh {g2['value']:.2f} [{g2['lo']:.2f}, {g2['hi']:.2f}]\n"
            f"over the case's own two-step gain elsewhere: {r1['value']:.2f} [{r1['lo']:.2f}, {r1['hi']:.2f}], {r2['value']:.2f} [{r2['lo']:.2f}, {r2['hi']:.2f}]\n"
            f"J below O* at t_b ({res['primary']['share_J_below_O_at_tb']:.2f}, {res['fresh']['share_J_below_O_at_tb']:.2f}) is the birth rule, not a finding",
            transform=ax.transAxes, va="top", fontsize=7.5, color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax = axes[1]
    ax.axhline(1.0, color=MUTED, lw=1.0, ls=":")
    ax.set_ylim(0, 1.6)
    ax.set_xticks(ts)
    ax.set_xticklabels([f"T_{t}" for t in ts], rotation=60, fontsize=7)
    ax.set_title("The same over the grid (medians over entering pairs)", color=INK, fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    for ax in axes:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9)
    fig.text(0.5, 0.005, f"exploratory, no rule; pairs valid under the 5b scale rule with the old cluster's mean positive; source {pathlib.Path(a.verdict).as_posix()}", ha="center", va="bottom", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    figdir = out / "figures" / "amend5b"
    for ext in ("png", "svg"):
        fig.savefig(figdir / f"fig2_jo.{ext}")
    json.dump(res, open(out / "explore_jo.json", "w"), indent=1)
    print("EXPLORE_JO_OK", out / "explore_jo.json", figdir / "fig2_jo.png")


if __name__ == "__main__":
    main()
