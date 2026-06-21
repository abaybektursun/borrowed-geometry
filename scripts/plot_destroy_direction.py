"""Plot Destroy-Direction Diagnostic — local, no GPU, deterministic.

Reads raw.npz + result.json, writes >=150-dpi PNGs to figures/. Each figure's
title states the question it answers (spec §7B). Regenerable forever from the
raw arrays; never spend GPU to remake a chart.

    python scripts/plot_destroy_direction.py <results_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9})


def main(results_dir: str):
    d = Path(results_dir)
    fig_dir = d / "figures"
    fig_dir.mkdir(exist_ok=True)
    z = np.load(d / "raw.npz", allow_pickle=True)
    res = json.loads((d / "result.json").read_text())

    labels = [str(x) for x in z["config_labels"]]
    heads = [str(x) for x in z["head_labels"]]
    df_cfg = z["df_per_config"]
    df_ph = z["df_per_config_per_head"]          # [nc, 3]
    R_real_c, R_iso_c, R_rand_c = z["R_real_config"], z["R_iso_config"], z["R_rand_config"]
    nc = len(labels)
    x = np.arange(nc)

    def bands(ax):
        ax.axhspan(0, 0.40, color="green", alpha=0.08)
        ax.axhspan(0.40, 0.80, color="gray", alpha=0.08)
        ax.axhspan(0.80, max(1.05, R_rand_c.max() * 0 + 1.05), color="red", alpha=0.08)
        ax.axhline(1.0, ls="--", c="k", lw=0.8, label="chance (random dir)")

    # ---- F1 df_by_config (headline) ----
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bands(ax)
    w = 0.2
    ax.bar(x, df_cfg, w * 1.6, color="steelblue", label="df (mean over heads)", zorder=3)
    for j, h in enumerate(heads):
        ax.plot(x, df_ph[:, j], "o", ms=5, label=f"df[{h}]", zorder=4)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("destructive_fraction  df = mean(R_real)/mean(R_rand)")
    ax.set_title(f"F1 — verdict={res['verdict']}  decision_df={res['decision_df']}  "
                 f"(green<=0.40 greenlight | red>=0.80 abandon)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(fig_dir / "df_by_config.png"); plt.close(fig)

    # ---- F2 R_distributions ----
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i in range(nc):
        ax.scatter(np.full(R_real_c.shape[1], i) - 0.12, R_real_c[i], s=8,
                   c="steelblue", alpha=0.5, label="R_real" if i == 0 else None)
        ax.scatter(np.full(R_rand_c.shape[1], i) + 0.12, R_rand_c[i], s=8,
                   c="darkorange", alpha=0.5, label="R_rand" if i == 0 else None)
        ax.plot(i, R_iso_c[i].mean(), "kx", ms=8, label="R_iso" if i == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("destruction_ratio R"); ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_title("F2 — does the mean hide variance? real (blue) vs random (orange), iso=x")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fig_dir / "R_distributions.png"); plt.close(fig)

    # ---- F3 calibration ----
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - 0.25, R_iso_c.mean(1), 0.25, label="R_iso (must be ~0)", color="crimson")
    ax.bar(x,        R_real_c.mean(1), 0.25, label="R_real", color="steelblue")
    ax.bar(x + 0.25, R_rand_c.mean(1), 0.25, label="R_rand", color="darkorange")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("mean R"); ax.set_yscale("log")
    ax.set_title("F3 — calibration: R_iso must sit on the floor (GATE S3: R_iso<0.10*R_rand)")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fig_dir / "calibration.png"); plt.close(fig)

    # ---- F4 eps_stability ----
    if "R_real_eps" in z:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        eps = z["eps_grid"]; tasks = [str(t) for t in z["sample_task_labels"]]
        for i, t in enumerate(tasks):
            ax.plot(eps, z["R_real_eps"][i], "o-", label=t)
        ax.set_xscale("log"); ax.set_xlabel("eps ratio"); ax.set_ylabel("R_real (v-head, batch 0)")
        ax.set_title("F4 — eps-stability: flat within +-10% => linear regime")
        ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(fig_dir / "eps_stability.png"); plt.close(fig)

    # ---- F5 running_mean ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    prim = [i for i in range(nc) if str(z["roles"][i]) == "PRIMARY"]
    for i in prim:
        r = R_real_c[i]
        rm = np.cumsum(r) / np.arange(1, len(r) + 1)
        ax.plot(np.arange(1, len(r) + 1), rm, label=labels[i])
    ax.set_xlabel("batch index"); ax.set_ylabel("running mean R_real")
    ax.set_title("F5 — did N batches suffice? flat tail => converged")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fig_dir / "running_mean.png"); plt.close(fig)

    # ---- F6 gram_and_delta ----
    if "sample_cos_gram" in z:
        tasks = [str(t) for t in z["sample_task_labels"]]
        n = len(tasks)
        fig, axes = plt.subplots(n, 2, figsize=(8, 4 * n), squeeze=False)
        for i, t in enumerate(tasks):
            im0 = axes[i, 0].imshow(z["sample_cos_gram"][i], cmap="viridis")
            axes[i, 0].set_title(f"{t}: cos_gram(H)"); fig.colorbar(im0, ax=axes[i, 0])
            im1 = axes[i, 1].imshow(z["sample_delta_gram"][i], cmap="magma")
            axes[i, 1].set_title(f"{t}: |dG| (where gradient pushes)"); fig.colorbar(im1, ax=axes[i, 1])
        fig.suptitle("F6 — what is the control gradient doing to the manifold?")
        fig.tight_layout(); fig.savefig(fig_dir / "gram_and_delta.png"); plt.close(fig)

        # ---- F7 delta_gram_spectrum ----
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for i, t in enumerate(tasks):
            ev = np.linalg.eigvalsh(z["sample_delta_gram"][i])[::-1]
            ax.plot(np.abs(ev) + 1e-12, label=t)
        ax.set_yscale("log"); ax.set_xlabel("eigenvalue index"); ax.set_ylabel("|eigenvalue| of |dG|")
        ax.set_title("F7 — low-rank (cheap to preserve) or diffuse destruction?")
        ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(fig_dir / "delta_gram_spectrum.png"); plt.close(fig)

    print(f"[plot] wrote figures to {fig_dir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
