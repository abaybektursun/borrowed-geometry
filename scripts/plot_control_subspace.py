"""Local cross-seed analysis + figures for the control-subspace probe (no GPU).

Reads extract.npz (per-seed U_s/k_s/success) + validate.npz (metric-gate rollouts)
from Modal → overlap matrix, chance, consensus subspace, §1 verdict, F1-F5,
result.json. The overlap matrix + consensus are regenerable here from saved U_s.

    python3 scripts/plot_control_subspace.py <results_dir>

results_dir must contain extract.npz and validate.npz (downloaded from the volume).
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
from src.diagnostics.control_subspace import (
    overlap_matrix, chance, consensus, consensus_alignment, verdict,
)

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9})
CONS_EIG = 0.7   # consensus eigenvalue threshold (§2)


def main(results_dir):
    d = Path(results_dir); fig = d / "figures"; fig.mkdir(parents=True, exist_ok=True)
    ex = np.load(d / "extract.npz")
    va = np.load(d / "validate.npz")

    seeds = [int(s) for s in ex["seeds"]]
    success = ex["success"].astype(float)            # verified best_eval
    k_s = ex["k_s"].astype(int)
    U_all = ex["U_all"]                              # (n, D, K)
    D = int(ex["d"]); k_common = int(np.median(k_s))
    Us = [U_all[i] for i in range(len(seeds))]

    # ---- HIGH / LOW split (verified success ≥ median) ----
    med = float(np.median(success))
    hi = [i for i in range(len(seeds)) if success[i] >= med]
    lo = [i for i in range(len(seeds)) if success[i] < med]
    ch = chance(k_common, D)

    # ---- overlap matrix at k_common ----
    O = overlap_matrix(Us, k_common)
    def block(rows, cols, diag):
        v = [O[i, j] for i in rows for j in cols if (not diag or i < j)]
        return float(np.mean(v)) if v else float("nan")
    within_high = block(hi, hi, True)
    within_low = block(lo, lo, True)
    high_low = block(hi, lo, False)

    # ---- consensus subspace over HIGH ----
    cons_evals, cons_vecs = consensus([Us[i] for i in hi], k_common)
    cons_dim = int((cons_evals >= CONS_EIG).sum())
    align = [consensus_alignment(Us[i], cons_vecs, cons_dim, k_common) for i in range(len(seeds))]

    # ---- validation (metric gate) ----
    ks = [int(x) for x in va["ks"]]
    drop_us = va["drop_us"].astype(float); drop_rand = va["drop_rand"].astype(float)
    base_frac = float(va["base_frac"]); zero_drop = float(va["zero_drop"])
    crash = 0.5 * base_frac
    passing = [ks[i] for i in range(len(ks)) if drop_us[i] >= crash and drop_rand[i] <= 0.5 * drop_us[i]]
    control_rank = int(min(passing)) if passing else -1
    gate_pass = bool(passing) and abs(zero_drop) <= 1e-6

    v = verdict(within_high, high_low, ch, cons_dim)

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip() or "unknown"
    out = {
        "spec": "research/2026-05-28_control_subspace_convergence_spec.md", "commit": sha,
        "seeds": [{"seed": seeds[i], "success": success[i], "k_eff": int(k_s[i]),
                   "consensus_alignment": round(align[i], 4),
                   "group": "HIGH" if i in hi else "LOW"} for i in range(len(seeds))],
        "k_common": k_common,
        "validation": {"control_rank": control_rank,
                       "Us_removal_drop": round(float(drop_us[list(ks).index(control_rank)]), 4) if control_rank in ks else round(float(drop_us.max()), 4),
                       "random_removal_drop": round(float(drop_rand[list(ks).index(control_rank)]), 4) if control_rank in ks else round(float(drop_rand.mean()), 4),
                       "base_frac": round(base_frac, 4), "zero_drop": round(zero_drop, 6),
                       "ks": ks, "drop_us": [round(float(x), 4) for x in drop_us],
                       "drop_rand": [round(float(x), 4) for x in drop_rand],
                       "passed": gate_pass},
        "overlaps": {"within_high": round(within_high, 5), "within_low": round(within_low, 5),
                     "high_low": round(high_low, 5), "chance": round(ch, 5),
                     "within_high_over_chance": round(within_high / ch, 2),
                     "within_high_over_high_low": round(within_high / high_low, 2) if high_low > 0 else None},
        "consensus": {"dim": cons_dim, "eig_threshold": CONS_EIG,
                      "top_eigenvalues": [round(float(x), 4) for x in cons_evals[:10]]},
        "consensus_alignment_vs_success": [[round(align[i], 4), success[i]] for i in range(len(seeds))],
        "verdict": v, "raw_data": "raw.npz", "figures_dir": "figures/",
        "notes": ("VERIFIED best_eval success (NOT spec-prose MPS numbers, which differ). "
                  "Same fixed 5000 dataset states for all seeds; per-seed g_s differ → H_s differ; "
                  "subspaces compared directly in shared R^d. control_rank from GATE S5 (k-sweep). "
                  "Reconciles the 4 prior probes: %s." %
                  {"CONVERGENT": "'distributed' = distributed WITHIN a shared low-rank consensus subspace = the borrowed geometry",
                   "DIVERGENT": "control constructed per-seed; no single borrowed-geometry subspace",
                   "AMBIGUOUS": "partial — escalate"}[v]),
    }
    (d / "result.json").write_text(json.dumps(out, indent=2))

    # bundle raw.npz (regenerable analysis inputs)
    np.savez(d / "raw.npz",
             seeds=ex["seeds"], success=success, k_s=k_s, eigvals=ex["eigvals"],
             overlap_matrix=O, within_high=within_high, within_low=within_low,
             high_low=high_low, chance=ch, k_common=k_common,
             consensus_evals=cons_evals[:200], consensus_alignment=np.array(align),
             val_ks=np.array(ks), val_drop_us=drop_us, val_drop_rand=drop_rand,
             base_frac=base_frac, zero_drop=zero_drop, control_rank=control_rank, d=D)

    order = sorted(range(len(seeds)), key=lambda i: -success[i])   # by success desc
    lbl = [f"s{seeds[i]}\n{success[i]:.0f}%" for i in order]

    # ---- F1 overlap_matrix (HEADLINE) ----
    Oo = O[np.ix_(order, order)]
    figg, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(Oo, vmin=0, vmax=max(0.05, Oo.max()), cmap="viridis")
    ax.set_xticks(range(len(seeds))); ax.set_yticks(range(len(seeds)))
    ax.set_xticklabels(lbl, fontsize=7); ax.set_yticklabels(lbl, fontsize=7)
    for i in range(len(seeds)):
        for j in range(len(seeds)):
            ax.text(j, i, f"{Oo[i,j]:.2f}", ha="center", va="center",
                    color="w" if Oo[i, j] < 0.6 * Oo.max() else "k", fontsize=7)
    ax.set_title(f"F1 — subspace overlap @k={k_common} (chance={ch:.3f})\n"
                 f"verdict={v}  within_high={within_high:.3f} ({within_high/ch:.1f}× chance)")
    figg.colorbar(im, fraction=0.046); figg.tight_layout()
    figg.savefig(fig / "overlap_matrix.png"); plt.close(figg)

    # ---- F2 alignment_vs_success ----
    figg, ax = plt.subplots(figsize=(5, 4.3))
    for i in range(len(seeds)):
        ax.scatter(align[i], success[i], s=60, c=("#cc3311" if i in hi else "#3366cc"))
        ax.annotate(f"s{seeds[i]}", (align[i], success[i]), fontsize=7, xytext=(4, 2),
                    textcoords="offset points")
    if cons_dim == 0 or np.std(align) < 1e-9:
        ax.set_title("F2 — no consensus subspace (dim=0): no alignment to track")
        ax.set_xlim(-0.05, 1.0)
    elif len(seeds) > 2:
        r = np.corrcoef(align, success)[0, 1]
        ax.set_title(f"F2 — does variance track consensus alignment?  r={r:.2f}")
    ax.set_xlabel(f"overlap with consensus subspace (dim={cons_dim})"); ax.set_ylabel("verified success (%)")
    figg.tight_layout(); figg.savefig(fig / "alignment_vs_success.png"); plt.close(figg)

    # ---- F3 consensus_spectrum ----
    figg, ax = plt.subplots(figsize=(6, 4.3))
    ax.plot(range(1, min(120, len(cons_evals)) + 1), cons_evals[:120], "o-", ms=3)
    ax.axhline(CONS_EIG, ls="--", c="r", label=f"{CONS_EIG} threshold → dim={cons_dim}")
    ax.axvline(k_common, ls=":", c="gray", label=f"k_common={k_common}")
    ax.set_xlabel("consensus eigenvalue rank"); ax.set_ylabel("eigenvalue ∈[0,1]")
    ax.set_title(f"F3 — shared subspace? plateau near 1 = shared dims (verdict={v})")
    ax.legend(fontsize=7); figg.tight_layout()
    figg.savefig(fig / "consensus_spectrum.png"); plt.close(figg)

    # ---- F4 validation_rank (metric gate, visual) ----
    figg, ax = plt.subplots(figsize=(6, 4.3))
    ax.plot(ks, base_frac - drop_us, "o-", c="#cc3311", label="remove U_s (control)")
    ax.plot(ks, base_frac - drop_rand, "s-", c="#888", label="remove random k-subspace")
    ax.axhline(base_frac, ls="--", c="k", label=f"intact={base_frac:.2f}")
    if control_rank > 0:
        ax.axvline(control_rank, ls=":", c="green", label=f"control_rank={control_rank}")
    ax.set_xlabel("# dims removed (k)"); ax.set_ylabel("success (fraction)")
    ax.set_title(f"F4 — metric GATE S5: U_s removal crashes, random doesn't ({'PASS' if gate_pass else 'FAIL'})")
    ax.legend(fontsize=7); figg.tight_layout()
    figg.savefig(fig / "validation_rank.png"); plt.close(figg)

    # ---- F5 effective_rank_vs_success ----
    figg, ax = plt.subplots(figsize=(5, 4.3))
    for i in range(len(seeds)):
        ax.scatter(k_s[i], success[i], s=60, c=("#cc3311" if i in hi else "#3366cc"))
        ax.annotate(f"s{seeds[i]}", (k_s[i], success[i]), fontsize=7, xytext=(4, 2),
                    textcoords="offset points")
    ax.set_xlabel("effective control rank k_eff (90% trace)"); ax.set_ylabel("verified success (%)")
    ax.set_title("F5 — is high-success control lower-rank?")
    figg.tight_layout(); figg.savefig(fig / "effective_rank_vs_success.png"); plt.close(figg)

    print(f"[plot] verdict={v}  within_high={within_high:.4f} ({within_high/ch:.1f}×chance, "
          f"{within_high/high_low:.1f}×high_low)  consensus_dim={cons_dim}  "
          f"control_rank={control_rank} gate={'PASS' if gate_pass else 'FAIL'}  → {d/'result.json'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/diagnostics/control_subspace")
