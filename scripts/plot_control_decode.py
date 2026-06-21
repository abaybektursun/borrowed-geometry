"""Local CCA + named-variable decode analysis + figures (no GPU).

Reads results/diagnostics/control_decode/raw.npz (per-seed control-projections
z_s, matched-rank random projections, shared raw states + goal) → CCA matrix vs
random-subspace chance vs shuffle-null, named-variable R² profiles, the §1
verdict, F1-F4, result.json.

    python3 scripts/plot_control_decode.py <results_dir>
"""

from __future__ import annotations

import json
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.diagnostics.control_decode import (
    build_named_vars, cca, shuffle_null, r2_profile, spearman, verdict,
)

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9})
POS_CTRL = 0.5   # positive-control: some var must decode above this per seed (GATE S3)
SHARED_R2 = 0.5  # a variable is "shared high-R²" if min over HIGH seeds ≥ this


def main(results_dir):
    d = Path(results_dir); fig = d / "figures"; fig.mkdir(parents=True, exist_ok=True)
    Z = np.load(d / "raw.npz")
    seeds = [int(s) for s in Z["seeds"]]; success = Z["success"].astype(float)
    z = Z["z"]; z_rand = Z["z_rand"]            # (S,N,5), (S,R,N,5)
    states_raw = Z["states_raw"]; goal = Z["goal"]
    n = len(seeds); R = z_rand.shape[1]

    med = float(np.median(success))
    hi = [i for i in range(n) if success[i] >= med]
    hi_pairs = list(combinations(hi, 2))

    # ---- CCA matrix (all pairs) ----
    M = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = cca(z[i], z[j])
    mean_control = float(np.mean([M[i, j] for i, j in hi_pairs]))

    # ---- chance (matched-rank random subspaces, HIGH pairs, averaged over draws) ----
    chance_pairs = []
    for i, j in hi_pairs:
        chance_pairs.append(np.mean([cca(z_rand[i, r], z_rand[j, r]) for r in range(R)]))
    mean_random = float(np.mean(chance_pairs))

    # ---- shuffle null (HIGH pairs) ----
    shuf = float(np.mean([shuffle_null(z[i], z[j], seed=7) for i, j in hi_pairs]))

    # ---- named-variable R² profiles ----
    varz = build_named_vars(states_raw, goal)
    var_names = list(varz)
    profiles = np.array([r2_profile(varz, z[i]) for i in range(n)])   # (S, V)
    pos_ctrl_ok = bool((profiles.max(1) >= POS_CTRL).all())
    prof_spear = float(np.mean([spearman(profiles[i], profiles[j]) for i, j in hi_pairs]))
    shared_high = [var_names[v] for v in range(len(var_names))
                   if profiles[hi, v].min() >= SHARED_R2]

    v, ratio = verdict(mean_control, mean_random, shuf, prof_spear)
    gate_ok = pos_ctrl_ok and abs(cca(z[0], z[0]) - 1.0) < 1e-6 and abs(shuf) < 0.15

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip() or "unknown"
    out = {
        "spec": "research/2026-05-28_control_subspace_decode_spec.md", "commit": sha,
        "N": int(Z["N"]), "k": int(Z["k"]),
        "seeds": [{"seed": seeds[i], "success": success[i],
                   "group": "HIGH" if i in hi else "LOW"} for i in range(n)],
        "cca": {"mean_high_pairs": round(mean_control, 4),
                "control_over_chance": round(ratio, 2),
                "matrix": [[round(float(M[i, j]), 4) for j in range(n)] for i in range(n)]},
        "chance_random_subspace": round(mean_random, 4),
        "shuffle_null": round(shuf, 4),
        "named_decode": {
            "variables": var_names,
            "R2_per_seed": {str(seeds[i]): [round(float(x), 4) for x in profiles[i]] for i in range(n)},
            "profile_spearman_mean": round(prof_spear, 4),
            "shared_high_R2_variables": shared_high,
            "positive_control_ok": pos_ctrl_ok},
        "gate_passed": gate_ok,
        "verdict": v,
        "raw_data": "raw.npz", "figures_dir": "figures/",
        "notes": ("Interface-invariant CCA on top-5 control-projections of the SAME 8000 cube "
                  "states. control_cca/chance=%.2f, shuffle=%.3f, profile_spearman=%.2f. %s "
                  "Limits: linear CCA, 5 seeds (3 high), held-out R²." % (
                      ratio, shuf, prof_spear,
                      {"SHARED_COMPUTATION": "DIVERGENT-in-H was interface reparametrization: seeds read the SAME task-info.",
                       "DISTINCT_COMPUTATION": "genuine solution multiplicity: seeds read DIFFERENT task-info.",
                       "AMBIGUOUS": "partial — escalate."}[v])),
    }
    (d / "result.json").write_text(json.dumps(out, indent=2))

    order = sorted(range(n), key=lambda i: -success[i])
    lbl = [f"s{seeds[i]}\n{success[i]:.0f}%" for i in order]

    # ---- F1 cca_matrix (HEADLINE) ----
    Mo = M[np.ix_(order, order)]
    figg, ax = plt.subplots(figsize=(5.6, 4.9))
    im = ax.imshow(Mo, vmin=0, vmax=1, cmap="magma")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(lbl, fontsize=7); ax.set_yticklabels(lbl, fontsize=7)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{Mo[i,j]:.2f}", ha="center", va="center",
                    color="w" if Mo[i, j] < 0.6 else "k", fontsize=7)
    ax.set_title(f"F1 — control-projection CCA (shared task-info?)\n"
                 f"verdict={v}  high-pair CCA={mean_control:.2f} = {ratio:.1f}× chance "
                 f"({mean_random:.2f}); shuffle={shuf:.2f}")
    figg.colorbar(im, fraction=0.046); figg.tight_layout()
    figg.savefig(fig / "cca_matrix.png"); plt.close(figg)

    # ---- F2 cca_vs_chance ----
    figg, ax = plt.subplots(figsize=(6.5, 4.2))
    xp = np.arange(len(hi_pairs))
    ctrl = [M[i, j] for i, j in hi_pairs]
    ax.bar(xp - 0.25, ctrl, 0.25, label="control CCA", color="#cc3311")
    ax.bar(xp, chance_pairs, 0.25, label="matched-rank random", color="#888")
    ax.bar(xp + 0.25, [shuffle_null(z[i], z[j], 7) for i, j in hi_pairs], 0.25,
           label="shuffle null", color="#ccc")
    ax.set_xticks(xp); ax.set_xticklabels([f"s{seeds[i]}–s{seeds[j]}" for i, j in hi_pairs], fontsize=7)
    ax.set_ylabel("CCA"); ax.set_ylim(0, 1)
    ax.set_title("F2 — control vs random-subspace chance vs shuffle (HIGH pairs)")
    ax.legend(fontsize=7); figg.tight_layout()
    figg.savefig(fig / "cca_vs_chance.png"); plt.close(figg)

    # ---- F3 decode_profiles (variables × seeds) ----
    Po = profiles[order].T                       # (V, S)
    figg, ax = plt.subplots(figsize=(6.5, 7))
    im = ax.imshow(np.clip(Po, 0, 1), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(n)); ax.set_xticklabels(lbl, fontsize=7)
    ax.set_yticks(range(len(var_names))); ax.set_yticklabels(var_names, fontsize=7)
    for vi in range(len(var_names)):
        for si in range(n):
            ax.text(si, vi, f"{Po[vi,si]:.2f}", ha="center", va="center",
                    color="w" if Po[vi, si] < 0.5 else "k", fontsize=6)
    ax.set_title(f"F3 — R²(var | control z) — same vars across seeds?\nshared high-R² rows = borrowed computation")
    figg.colorbar(im, fraction=0.046); figg.tight_layout()
    figg.savefig(fig / "decode_profiles.png"); plt.close(figg)

    # ---- F4 profile_correlation ----
    figg, ax = plt.subplots(figsize=(5, 4.3))
    if hi_pairs:
        a = profiles[hi_pairs[0][0]]; b = profiles[hi_pairs[0][1]]
        ax.scatter(a, b, s=30, color="#cc3311")
        for vi, nm in enumerate(var_names):
            ax.annotate(nm, (a[vi], b[vi]), fontsize=5, xytext=(2, 2), textcoords="offset points")
        ax.plot([0, 1], [0, 1], "k--", lw=0.6)
        ax.set_xlabel(f"R² profile s{seeds[hi_pairs[0][0]]}")
        ax.set_ylabel(f"R² profile s{seeds[hi_pairs[0][1]]}")
    ax.set_title(f"F4 — same variables across seeds?  mean ρ={prof_spear:.2f}")
    figg.tight_layout(); figg.savefig(fig / "profile_correlation.png"); plt.close(figg)

    print(f"[plot] verdict={v}  CCA_high={mean_control:.3f} ({ratio:.2f}× chance {mean_random:.3f}) "
          f"shuffle={shuf:.3f} profile_ρ={prof_spear:.2f} pos_ctrl={pos_ctrl_ok} "
          f"shared_high_R2={shared_high} → {d/'result.json'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/diagnostics/control_decode")
