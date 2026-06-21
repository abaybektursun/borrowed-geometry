"""Local analysis + figures for the fragility-null probe (no GPU).

Reads raw.npz (from Modal) + fig17 C (local m1a) → selectivity, paired-diff test,
§1 verdict, dose-response, fig17 cross-check → result.json + F1–F5.

    python scripts/plot_fragility_null.py <results_dir> [ranking_repo]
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
from src.diagnostics.fragility_null import selectivity, paired_diff_p, verdict
from src.diagnostics.head_ablation import spearman

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9})


def _fig17_C(ranking_repo, heads):
    m = Path(ranking_repo) / "results/m1a"
    if not (m / "baseline.json").exists():
        return None
    base = json.loads((m / "baseline.json").read_text())["success_rate"]
    return np.array([base - json.loads((m / f"L26.{int(h)}.json").read_text())["success_rate"] for h in heads])


def main(results_dir, ranking_repo):
    d = Path(results_dir); fig = d / "figures"; fig.mkdir(parents=True, exist_ok=True)
    z = np.load(d / "raw.npz", allow_pickle=True)
    heads = [int(h) for h in z["heads"]]
    da, dr = z["drop_ablate"], z["drop_random"]
    intact = z["intact"]; base_frac = float(intact.mean())
    v, sel, p, degen = verdict(da, dr)
    C = _fig17_C(ranking_repo, heads)
    rho_C = spearman(da, C) if C is not None else None

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip() or "unknown"
    norms = [float(x) for x in z["norms"]]
    dose_heads = [int(h) for h in z["dose_heads"]] if z["dose_heads"].size else []
    dose = z["dose"] if z["dose"].size else None
    out = {
        "spec": "research/2026-05-28_fragility_null_spec.md", "commit": sha,
        "n_start_states": int(z["n_start"]), "n_draws": int(z["n_draws"]),
        "cube": {
            "base_success": float(z["base"]),
            "mean_drop_ablate": float(da.mean()), "mean_drop_random": float(dr.mean()),
            "selectivity": round(sel, 3), "paired_diff_p": round(p, 4),
            "degenerate_ratio": degen,
            "per_head": [{"head": f"L26.{heads[i]}", "drop_ablate": float(da[i]),
                          "drop_random": float(dr[i])} for i in range(len(heads))],
            "dose_response": ({"heads": [f"L26.{h}" for h in dose_heads], "norms": norms,
                               "drops": dose.tolist()} if dose is not None else None),
            "fig17_C_rank_match": (round(rho_C, 3) if rho_C is not None else None),
            "zero_drop": float(z["zero_drop"]), "big_drop": float(z["big_drop"]),
        },
        "scene": {"ran": False},
        "verdict": v, "raw_data": "raw.npz", "figures_dir": "figures/",
        "notes": "selectivity=mean_h drop_ablate/mean_h drop_random; paired t over heads. "
                 "fig17 C cross-check ρ=%s. Reconciles the 3 prior probes' 'diffuse' reading: "
                 "%s." % (round(rho_C, 3) if rho_C is not None else "n/a",
                          {"FRAGILITY": "diffuse = brittleness artifact",
                           "DISTRIBUTED_CONTROL": "diffuse = genuine distributed control",
                           "AMBIGUOUS": "partial — escalate"}[v]),
    }
    (d / "result.json").write_text(json.dumps(out, indent=2))

    x = np.arange(len(heads))
    # ---- F1 ablate_vs_random_by_head (headline) ----
    figg, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(x - 0.2, da, 0.4, label="drop_ablate (real head)", color="#cc3311")
    ax.bar(x + 0.2, dr, 0.4, label="drop_random (matched norm)", color="#888")
    ax.set_xticks(x); ax.set_xticklabels([f"{h}" for h in heads], fontsize=6)
    ax.set_xlabel("L26 head"); ax.set_ylabel("paired success drop (fraction)")
    ax.set_title(f"F1 — real head vs matched-norm random  verdict={v}  selectivity={sel:.2f}")
    ax.legend()
    figg.tight_layout(); figg.savefig(fig / "ablate_vs_random_by_head.png"); plt.close(figg)

    # ---- F2 drop_distributions ----
    figg, ax = plt.subplots(figsize=(5, 4.5))
    parts = ax.violinplot([da, dr], showmeans=True)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["ablate", "random"])
    ax.set_ylabel("per-head success drop")
    ax.set_title("F2 — do the distributions separate?  overlap→fragility")
    figg.tight_layout(); figg.savefig(fig / "drop_distributions.png"); plt.close(figg)

    # ---- F3 selectivity ----
    figg, ax = plt.subplots(figsize=(9, 4.2))
    per = np.where(np.abs(dr) > 1e-6, da / np.where(np.abs(dr) > 1e-6, dr, 1), np.nan)
    ax.axhspan(0, 1.3, color="orange", alpha=0.10); ax.axhspan(2.0, max(3, np.nanmax(per) if np.isfinite(per).any() else 3), color="green", alpha=0.10)
    ax.axhline(1.3, ls="--", c="orange", label="1.3 (fragility ≤)")
    ax.axhline(2.0, ls="--", c="green", label="2.0 (distributed ≥)")
    ax.axhline(sel, c="k", lw=2, label=f"aggregate selectivity={sel:.2f}")
    ax.scatter(x, np.clip(per, -1, 5), s=14, color="#444")
    ax.set_xticks(x); ax.set_xticklabels([f"{h}" for h in heads], fontsize=6)
    ax.set_ylabel("selectivity (clipped)"); ax.set_ylim(-1, 5)
    ax.set_title(f"F3 — verdict={v}  (aggregate selectivity={sel:.2f}, paired p={p:.3f})")
    ax.legend(fontsize=7)
    figg.tight_layout(); figg.savefig(fig / "selectivity.png"); plt.close(figg)

    # ---- F4 brittleness_dose_response ----
    if dose is not None:
        figg, ax = plt.subplots(figsize=(6, 4.5))
        for i, h in enumerate(dose_heads):
            ax.plot(norms, base_frac - np.array(dose[i]), "o-", label=f"L26.{h}")
        ax.set_xlabel("random-perturbation norm (×‖head‖)"); ax.set_ylabel("success (fraction)")
        ax.set_title("F4 — brittleness: success vs random-perturbation magnitude")
        ax.legend()
        figg.tight_layout(); figg.savefig(fig / "brittleness_dose_response.png"); plt.close(figg)

    # ---- F5 ablate_vs_fig17C ----
    if C is not None:
        figg, ax = plt.subplots(figsize=(5.5, 5))
        ax.scatter(C, da, s=20, color="#999")
        ax.set_xlabel("fig17 C (rollout success-drop, %)"); ax.set_ylabel("drop_ablate (this probe, frac)")
        ax.set_title(f"F5 — ablation arm reproduces fig17?  ρ={rho_C:.3f}")
        figg.tight_layout(); figg.savefig(fig / "ablate_vs_fig17C.png"); plt.close(figg)

    print(f"[plot] verdict={v} selectivity={sel:.2f} p={p:.3f} base={z['base']:.1f}%% "
          f"drop_ablate={da.mean():.3f} drop_random={dr.mean():.3f} ρ(ablate,C)={rho_C} → {d/'result.json'}")


if __name__ == "__main__":
    rd = sys.argv[1] if len(sys.argv) > 1 else "results/diagnostics/fragility_null"
    rr = sys.argv[2] if len(sys.argv) > 2 else "/Users/abaybektursun/projects/ntm-frozen-gemma"
    main(rd, rr)
