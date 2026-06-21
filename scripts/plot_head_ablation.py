"""Local analysis + figures for the head-ablation map (no GPU).

Reads raw.npz (from Modal) + the §4 per-head rankings (local files), computes
PR / z / named-head / Spearman, applies the §1 decision rule, writes
result.json + figures/. The verdict lives here (not Modal) because it needs the
local §4 ranking files.

    python scripts/plot_head_ablation.py <results_dir> [ranking_repo]

ranking_repo defaults to the main worktree (holds results/head_ablation/copy_s42.json
= supervised binary-copy Δ, and results/m1a/ = L26 OGBench rollout drops).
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
from src.diagnostics.head_ablation import participation_ratio, zscores, spearman

NAMED = {26: [28], 27: [28, 2, 3], 28: [2]}  # §4.3 named heads per layer
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9})


def supervised_l26(ranking_repo: Path):
    """Per-L26-head supervised binary-copy importance (bit_err at length 120)."""
    f = ranking_repo / "results/head_ablation/copy_s42.json"
    if not f.exists():
        return None
    ab = json.loads(f.read_text())["ablations"]
    vec = {a["head"]: a["bit_err"]["120"] for a in ab if a.get("layer_idx") == 26}
    if len(vec) < 32:
        return None
    return np.array([vec[h] for h in range(32)])


def rollout_l26(ranking_repo: Path):
    """Per-L26-head OGBench rollout success-drop (baseline − ablated), fig17/m1a."""
    d = ranking_repo / "results/m1a"
    base_f = d / "baseline.json"
    if not base_f.exists():
        return None
    base = json.loads(base_f.read_text())["success_rate"]
    vec = {}
    for h in range(32):
        hf = d / f"L26.{h}.json"
        if not hf.exists():
            return None
        vec[h] = base - json.loads(hf.read_text())["success_rate"]
    return np.array([vec[h] for h in range(32)])


def main(results_dir: str, ranking_repo: str):
    d = Path(results_dir)
    repo = Path(ranking_repo)
    fig_dir = d / "figures"; fig_dir.mkdir(exist_ok=True)
    z = np.load(d / "raw.npz", allow_pickle=True)

    tasks = [str(t) for t in z["task_labels"]]
    layers = {t: int(z["layers"][i]) for i, t in enumerate(tasks)}
    imp_mean = {t: z["imp_mean"][i] for i, t in enumerate(tasks)}
    head_norms = {t: z["head_norms"][i] for i, t in enumerate(tasks)}
    labels = {t: [str(x) for x in z["head_labels"][i]] for i, t in enumerate(tasks)}
    nh = {t: int(z["n_heads"][i]) for i, t in enumerate(tasks)}

    # GATE: anchors finite + present
    assert np.isfinite(z["imp_per_state"]).all(), "non-finite imp_per_state"

    sup26 = supervised_l26(repo)
    roll26 = rollout_l26(repo)

    per_task = []
    notes = []
    for t in tasks:
        imp = imp_mean[t]; layer = layers[t]; n = nh[t]
        pr = participation_ratio(imp)
        zsc = zscores(imp)
        order = np.argsort(-imp)  # rank 1 = most important
        rank_of = {int(h): int(np.where(order == h)[0][0]) + 1 for h in range(n)}
        named = []
        for h in NAMED.get(layer, []):
            if h < n:
                named.append({"head": f"L{layer}.{h}", "imp": float(imp[h]),
                              "z": float(zsc[h]), "rank": rank_of[h]})
        rho_sup = rho_roll = None
        if layer == 26 and sup26 is not None:
            rho_sup = spearman(imp, sup26)
        if layer == 26 and roll26 is not None:
            rho_roll = spearman(imp, roll26)
        top5 = [f"L{layer}.{int(h)}" for h in order[:5]]
        per_task.append({
            "task": t, "slice_layer": f"L{layer}", "n_heads": n,
            "PR": pr, "PR_frac": pr / n, "named_heads": named,
            "spearman_rho_supervised": rho_sup, "spearman_rho_rollout": rho_roll,
            "top5_heads": top5,
            "noop_imp": float(z["noop_imp"][tasks.index(t)]),
            "ablate_all_imp": float(z["ablate_all_imp"][tasks.index(t)]),
            "max_z": float(zsc.max()),
        })

    # ---- §1 decision rule ----
    verdict = _verdict(per_task)

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip() or "unknown"
    if sup26 is None: notes.append("supervised Spearman dropped (copy_s42 L26 vector absent)")
    if roll26 is None: notes.append("rollout Spearman dropped (m1a L26 absent)")
    result = {
        "spec": "research/2026-05-27_head_ablation_map_spec.md",
        "commit": sha, "n_states": int(z["imp_per_state"].shape[2]),
        "tasks": per_task, "verdict": verdict,
        "raw_data": "raw.npz", "figures_dir": "figures/",
        "notes": "; ".join(notes) or "all legs ran",
    }
    (d / "result.json").write_text(json.dumps(result, indent=2))

    _figures(fig_dir, tasks, layers, imp_mean, head_norms, nh, sup26, roll26, per_task, verdict)
    print(f"[plot] verdict={verdict}")
    for pt in per_task:
        nh_str = ", ".join(f"{x['head']} z={x['z']:.2f} rank={x['rank']}" for x in pt["named_heads"]) or "none in slice"
        print(f"  {pt['task']} (L{layers[pt['task']]}): PR={pt['PR']:.2f}/{pt['n_heads']} "
              f"ρ_sup={pt['spearman_rho_supervised']} ρ_roll={pt['spearman_rho_rollout']} named[{nh_str}]")
    print(f"[plot] wrote {d/'result.json'} + figures/")


def _verdict(per_task):
    cube = next((p for p in per_task if p["task"] == "cube"), None)
    scene = next((p for p in per_task if p["task"] == "scene"), None)
    if cube is None or scene is None:
        return "INCOMPLETE"
    named = cube["named_heads"]
    top20 = max(1, round(0.20 * cube["n_heads"]))
    crystallized = any(h["z"] >= 2.0 and h["rank"] <= top20 for h in named) and cube["PR_frac"] <= 0.25
    scene_diffuse = scene["max_z"] < 2.0 and scene["PR_frac"] >= 0.50
    rho = cube["spearman_rho_supervised"]
    decoupled = (not any(h["rank"] <= round(0.25 * cube["n_heads"]) for h in named)) and \
                (rho is not None and abs(rho) < 0.2)
    if crystallized and scene_diffuse:
        return "CRYSTALLIZED-CONFIRMED"
    if decoupled:
        return "DECOUPLED"
    return "AMBIGUOUS"


def _figures(fig_dir, tasks, layers, imp_mean, head_norms, nh, sup26, roll26, per_task, verdict):
    # F1 importance_by_head (headline)
    fig, axes = plt.subplots(len(tasks), 1, figsize=(9, 3.2 * len(tasks)), squeeze=False)
    for ax, t in zip(axes[:, 0], tasks):
        imp = imp_mean[t]; layer = layers[t]; n = nh[t]
        mu, sd = imp.mean(), imp.std()
        ax.axhspan(max(0, mu - 2 * sd), mu + 2 * sd, color="gray", alpha=0.12, label="±2σ null")
        ax.vlines(range(n), 0, imp, color="#999")
        ax.scatter(range(n), imp, s=18, color="#999")
        for h in NAMED.get(layer, []):
            if h < n:
                ax.scatter([h], [imp[h]], s=70, color="#cc3311", zorder=5, label=f"named L{layer}.{h}")
        ax.set_title(f"{t} (L{layer}): per-head control importance  PR={participation_ratio(imp):.1f}/{n}")
        ax.set_xlabel("head"); ax.set_ylabel("imp = ||Δπ||/σ_a"); ax.legend(fontsize=7)
    fig.suptitle(f"F1 — which heads carry control?  verdict={verdict}")
    fig.tight_layout(); fig.savefig(fig_dir / "importance_by_head.png"); plt.close(fig)

    # F2 localization_profile
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for t in tasks:
        imp = np.sort(imp_mean[t])[::-1]
        ax.plot(range(len(imp)), imp, marker="o", ms=3,
                label=f"{t} (L{layers[t]}) PR={participation_ratio(imp_mean[t]):.1f}")
    ax.set_xlabel("head rank"); ax.set_ylabel("imp (sorted desc)")
    ax.set_title("F2 — crystallized (peaked) vs broader-manifold (diffuse)?"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "localization_profile.png"); plt.close(fig)

    # F3 vs_dualmeasurement (cube only)
    if "cube" in tasks and sup26 is not None:
        imp = imp_mean["cube"]
        rank_sup = sup26.argsort()[::-1].argsort() + 1  # rank 1 = most important (supervised)
        rho = spearman(imp, sup26)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(rank_sup, imp, s=20, color="#999")
        for h in NAMED.get(26, []):
            ax.scatter([rank_sup[h]], [imp[h]], s=80, color="#cc3311", zorder=5)
            ax.annotate(f"L26.{h}", (rank_sup[h], imp[h]), fontsize=8)
        ax.set_xlabel("§4 supervised binary-copy rank (1=top)"); ax.set_ylabel("control imp")
        ax.set_title(f"F3 — control heads = §4 named heads?  Spearman ρ={rho:.3f}")
        fig.tight_layout(); fig.savefig(fig_dir / "vs_dualmeasurement.png"); plt.close(fig)

    # F4 imp_vs_norm (norm confound)
    fig, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 4.5), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        imp = imp_mean[t]; nrm = head_norms[t]; layer = layers[t]
        ax.scatter(nrm, imp, s=18, color="#999")
        for h in NAMED.get(layer, []):
            if h < len(imp):
                ax.scatter([nrm[h]], [imp[h]], s=70, color="#cc3311", zorder=5)
        r = spearman(nrm, imp)
        ax.set_xlabel("head output-norm"); ax.set_ylabel("imp")
        ax.set_title(f"{t}: imp vs norm (ρ={r:.2f})")
    fig.suptitle("F4 — is importance real, or just head output-norm?")
    fig.tight_layout(); fig.savefig(fig_dir / "imp_vs_norm.png"); plt.close(fig)


if __name__ == "__main__":
    rd = sys.argv[1] if len(sys.argv) > 1 else "results/diagnostics/head_ablation"
    rr = sys.argv[2] if len(sys.argv) > 2 else "/Users/abaybektursun/projects/ntm-frozen-gemma"
    main(rd, rr)
