"""Local analysis + figures for the transfer-mechanism probe (no GPU).

Reads results/diagnostics/transfer_mechanism/raw.npz (per-(substrate,target) R²,
per-seed control R², shuffle-null, JL-H for audit) → the double-dissociation
table, the §1 verdict, F1-F4, result.json.

    python3 scripts/plot_transfer_mechanism.py <results_dir>
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.diagnostics.transfer_mechanism import (
    CONTROL_TARGETS, TRIVIAL_TARGETS, ridge_multi, spearman, verdict,
)

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9})
SUBS = ["pretrained", "random", "shuffled"]


def main(results_dir):
    d = Path(results_dir); fig = d / "figures"; fig.mkdir(parents=True, exist_ok=True)
    Z = np.load(d / "raw.npz", allow_pickle=True)
    targets = [str(t) for t in Z["target_labels"]]
    R2 = {s: {targets[i]: float(Z[f"R2__{s}"][i]) for i in range(len(targets))}
          for s in SUBS if f"R2__{s}" in Z}
    pre, rnd = R2["pretrained"], R2["random"]
    gaps = {t: pre[t] - rnd[t] for t in targets}
    shuffle = float(Z["shuffle_null"]); lam = float(Z["lam"]); eps = float(Z["eps"])

    seeds = [int(s) for s in Z["seeds"]]; success = Z["success"].astype(float)
    seedR2 = {sd: Z[f"seedR2__{sd}"] for sd in seeds if f"seedR2__{sd}" in Z}   # (control,)
    have_seeds = len(seedR2) == len(seeds)
    # per control target: per-seed R² vs success Spearman
    var_spear = {}
    if have_seeds:
        SR = np.array([seedR2[sd] for sd in seeds])           # (n_seeds, n_control)
        for ci, t in enumerate(CONTROL_TARGETS):
            var_spear[t] = spearman(SR[:, ci], success)
    # candidate control quantity = largest pretrained−random gap
    cand = max(CONTROL_TARGETS, key=lambda t: gaps[t])
    cand_spear = var_spear.get(cand, 0.0)

    v, _ = verdict(pre, rnd, cand_spear)
    dissoc = (any(gaps[t] >= 0.2 and pre[t] >= 2 * max(rnd[t], 1e-6) for t in CONTROL_TARGETS)
              and all(abs(gaps[t]) < 0.1 for t in TRIVIAL_TARGETS))

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip() or "unknown"
    explains = (v == "VALUE_ORGANIZATION")
    out = {
        "spec": "research/2026-05-28_transfer_mechanism_spec.md", "commit": sha,
        "N": int(Z["N"]), "ridge_lambda": lam, "goal_eps": round(eps, 3),
        "R2": {s: {t: round(R2[s][t], 4) for t in targets} for s in R2},
        "gaps": {t: round(gaps[t], 4) for t in targets},
        "dissociation_holds": bool(dissoc),
        "variance": {"candidate_control_quantity": cand,
                     "spearman_R2_vs_success": {t: round(var_spear.get(t, float("nan")), 3) for t in CONTROL_TARGETS},
                     "candidate_spearman": round(cand_spear, 3)},
        "shuffle_null": round(shuffle, 4),
        "verdict": v,
        "named_borrowed_geometry": (
            f"linear decodability of {cand} present in pretrained (R²={pre[cand]:.2f}), "
            f"absent in random (R²={rnd[cand]:.2f})" if explains else
            "none — pretrained does not linearize control quantities beyond random"),
        "explains_plus59pt": explains,
        "raw_data": "raw.npz", "figures_dir": "figures/",
        "notes": ("Double dissociation: control gaps vs trivial gaps. "
                  + {"VALUE_ORGANIZATION": "+59pt = pretrained linearizing control structure random can't.",
                     "NULL": "+59pt NOT explained by linear value-organization → mechanism is nonlinear/dynamics; escalate.",
                     "AMBIGUOUS": "partial — escalate."}[v]
                  + " Limits: linear probe only, fixed shared P + mean-pool, 5 seeds, NC1 attention_scaling=1.0 caveat."),
    }
    (d / "result.json").write_text(json.dumps(out, indent=2))

    # optional JL local cross-check (probes-local): re-fit ridge on persisted JL-H
    if "Hjl__pretrained" in Z and "targets_data" in Z:
        dims = [int(x) for x in Z["target_dims"]]; cols = np.cumsum([0] + dims)
        tdict = {targets[i]: Z["targets_data"][:, cols[i]:cols[i + 1]] for i in range(len(targets))}
        jl_pre = ridge_multi(Z["Hjl__pretrained"], {cand: tdict[cand]}, lam)[cand]
        jl_rnd = ridge_multi(Z["Hjl__random"], {cand: tdict[cand]}, lam)[cand]
        print(f"[xcheck JL-256] {cand}: pretrained {jl_pre:.3f} (full {pre[cand]:.3f}) | "
              f"random {jl_rnd:.3f} (full {rnd[cand]:.3f})")

    ctl = [t for t in targets if t in CONTROL_TARGETS]; trv = [t for t in targets if t in TRIVIAL_TARGETS]
    order = ctl + trv
    colors = ["#cc3311"] * len(ctl) + ["#888"] * len(trv)

    # ---- F1 dissociation (HEADLINE) ----
    figg, ax = plt.subplots(figsize=(8, 4.3))
    xs = np.arange(len(order))
    ax.bar(xs, [gaps[t] for t in order], color=colors)
    ax.axhline(0.2, ls="--", c="green", lw=0.8, label="0.2 (value-org threshold)")
    ax.axhline(0.0, c="k", lw=0.6)
    ax.set_xticks(xs); ax.set_xticklabels(order, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("gap = R²(pretrained) − R²(random)")
    ax.set_title(f"F1 — does pretrained organize CONTROL (red) but not TRIVIAL (grey)?  verdict={v}")
    ax.legend(fontsize=7); figg.tight_layout()
    figg.savefig(fig / "dissociation.png"); plt.close(figg)

    # ---- F2 R²_by_substrate ----
    have = [s for s in SUBS if s in R2]
    Mtx = np.array([[R2[s][t] for t in order] for s in have])
    figg, ax = plt.subplots(figsize=(8.5, 3.4))
    im = ax.imshow(np.clip(Mtx, 0, 1), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(xs); ax.set_xticklabels(order, rotation=30, ha="right", fontsize=7)
    ax.set_yticks(range(len(have))); ax.set_yticklabels(have)
    for i in range(len(have)):
        for j in range(len(order)):
            ax.text(j, i, f"{Mtx[i,j]:.2f}", ha="center", va="center",
                    color="w" if Mtx[i, j] < 0.5 else "k", fontsize=6)
    ax.axvline(len(ctl) - 0.5, c="r", lw=1.2)
    ax.set_title("F2 — R² by substrate × target (left of line = control quantities)")
    figg.colorbar(im, fraction=0.025); figg.tight_layout()
    figg.savefig(fig / "R2_by_substrate.png"); plt.close(figg)

    # ---- F3 R²_vs_success ----
    figg, ax = plt.subplots(figsize=(5, 4.3))
    if have_seeds:
        SRc = np.array([seedR2[sd][CONTROL_TARGETS.index(cand)] for sd in seeds])
        for i, sd in enumerate(seeds):
            ax.scatter(SRc[i], success[i], s=60, c="#cc3311")
            ax.annotate(f"s{sd}", (SRc[i], success[i]), fontsize=7, xytext=(4, 2), textcoords="offset points")
        ax.set_title(f"F3 — does {cand} R² track success?  ρ={cand_spear:.2f}")
    else:
        ax.set_title("F3 — (no seed leg)")
    ax.set_xlabel(f"per-seed R²({cand}) [own trained interface]"); ax.set_ylabel("verified success (%)")
    figg.tight_layout(); figg.savefig(fig / "R2_vs_success.png"); plt.close(figg)

    # ---- F4 passthrough_check ----
    figg, ax = plt.subplots(figsize=(5, 4.3))
    jv = [R2[s]["joint_vel"] for s in have]
    ax.bar(range(len(have)), jv, color="#3366cc")
    for i, val in enumerate(jv):
        ax.text(i, val + 0.01, f"{val:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(have))); ax.set_xticklabels(have)
    ax.set_ylim(0, 1.05); ax.axhline(0.5, ls="--", c="r", lw=0.8)
    ax.set_ylabel("R²(joint_vel)")
    ax.set_title("F4 — passthrough: trivial feature decodes from ALL substrates (flat=substrate-agnostic)")
    figg.tight_layout(); figg.savefig(fig / "passthrough_check.png"); plt.close(figg)

    gj = "  ".join(f"{t}={gaps[t]:+.2f}" for t in order)
    print(f"[plot] verdict={v}  dissociation={dissoc}  candidate={cand} (ρ={cand_spear:.2f}) "
          f"shuffle_null={shuffle:.3f}\n       gaps: {gj}\n       → {d/'result.json'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/diagnostics/transfer_mechanism")
