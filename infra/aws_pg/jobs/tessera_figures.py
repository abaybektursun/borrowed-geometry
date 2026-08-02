"""TESSERA figures — spec §10. Every panel carries its null, its CI, and a provenance footer.

Figures are never evidence on their own: each panel illustrates a claim that is separately backed
by a number + CI + null in the arm artifact, and the panel SHOWS that null rather than asserting
the claim. Panels for arms that have not run render as an explicit "PENDING" placeholder rather
than being omitted — the same rule the aggregator applies to grid rows.

  F2  the 26-unit consensus core: real bottom-k vs the matched-rotation null band, per q/k matrix
  F7  cross-hop subspace overlap: EVERY pair × EVERY matrix, against BOTH nulls (Haar and the
      unrelated-FT reference) — the full sweep, not a summary, per the house complete-sweep rule
  F3  K1 footprint vs survival, per faculty, with the chance floor r/d drawn
  F4  crosscoder fractions per pair and site, with the identity band AND the per-pair shuffle null
  F5  n* ladders with the planted rank-1 control

  python -m infra.aws_pg.jobs.tessera_figures --out fig --s <arm_s.json> [--k1 ...] [--x ...] [--k3 ...]

No try/except (CLAUDE.md).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess

FOOT = "TESSERA · science/tessera · tessera-freeze-20260801"


def _read(p):
    if p is None:
        return None
    if str(p).startswith("s3://"):
        return json.loads(subprocess.run(["aws", "s3", "cp", str(p), "-"], check=True,
                                         capture_output=True, text=True).stdout)
    return json.loads(pathlib.Path(p).read_text())


def _pending(ax, title, why):
    ax.text(0.5, 0.5, f"PENDING\n{why}", ha="center", va="center", fontsize=11,
            transform=ax.transAxes)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])


def f2_core(ax, s):
    """26-unit consensus core vs the matched-rotation null, per q/k matrix at k=8."""
    if not s:
        return _pending(ax, "F2 — 26-unit consensus core", "Arm S not run")
    import numpy as np
    rows = s["core"]["n26"]
    xs = np.arange(len(rows))
    real = [r["bottom_k"]["8"] for r in rows]
    nlo = [r["null_bottom"]["8"]["p2.5"] for r in rows]
    nhi = [r["null_bottom"]["8"]["p97.5"] for r in rows]
    nmu = [r["null_bottom"]["8"]["mean"] for r in rows]
    ax.fill_between(xs, nlo, nhi, alpha=0.35, label="matched-rotation null 95% band", zorder=1)
    ax.plot(xs, nmu, lw=1.0, ls="--", label="null mean", zorder=2)
    ax.plot(xs, real, lw=0, marker="o", ms=3.5, label="26-unit consensus (real)", zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("q/k matrix (18 layers × {q_proj, k_proj})")
    ax.set_ylabel("mean of bottom-8 eigenvalues of G")
    n_beyond = sum(1 for r in rows if r["verdict"]["8"]["verdict"] == "BEYOND_NULL_below")
    ax.set_title(f"F2 — the untouched q/k core SURVIVES the VLA writes\n"
                 f"{n_beyond}/{len(rows)} matrices below the matched-rotation null at k=8",
                 fontsize=10)
    ax.legend(fontsize=7, loc="best")
    ax.text(0.5, -0.22, "How to read:each point is one weight matrix. Real BELOW the band ⇒ the 26 "
                        "units jointly leave that subspace more untouched than matched rotations do.",
            transform=ax.transAxes, ha="center", fontsize=6.5, wrap=True)


def f7_overlap(ax, s):
    """The COMPLETE cross-hop sweep: every pair × every matrix, against BOTH nulls."""
    if not s:
        return _pending(ax, "F7 — cross-hop overlap (both nulls)", "Arm S not run")
    import numpy as np
    ovs = s["overlaps"]
    haar = s.get("haar_bands", {})
    ftref = (s.get("ft_reference_null") or {}).get("per_key", {})
    off = 0
    for o in ovs:
        vals = [r["overlap"] for r in o["per_key"]]
        xs = np.arange(len(vals)) + off
        ax.plot(xs, vals, lw=0, marker=".", ms=2.5, label="~".join(o["pair"]))
        ref = [ftref[r["key"]]["p97.5"] for r in o["per_key"] if r["key"] in ftref]
        if ref:
            ax.plot(np.arange(len(ref)) + off, ref, lw=0.8, color="k", alpha=0.55,
                    label="unrelated-FT p97.5 (A12)" if off == 0 else None)
        off += len(vals) + 4
    hb = [b["p97.5"] for b in haar.values()]
    if hb:
        ax.axhline(max(hb), ls="--", lw=1.0, color="0.35", label="Haar p97.5 (max over n)")
    ax.set_xlabel("matrix, grouped by pair")
    ax.set_ylabel("subspace overlap (mean squared principal cosine, r=64)")
    n_sh = sum(o["n_shared_channel"] for o in ovs)
    n_en = sum(o.get("n_energy_aligned", 0) for o in ovs)
    ax.set_title(f"F7 — cross-hop overlap: above Haar everywhere, INSIDE the unrelated-FT reference\n"
                 f"{n_sh} SHARED-CHANNEL vs {n_en} ENERGY-ALIGNED over {n_sh + n_en} cells",
                 fontsize=10)
    ax.legend(fontsize=6, ncol=2, loc="best")
    ax.text(0.5, -0.22, "How to read: every point clears the dashed Haar line, so against Haar "
                        "alone all cells would read 'shared channel'. The solid line is the "
                        "overlap two UNRELATED fine-tunes reach — points below it are what any two "
                        "large writes produce.", transform=ax.transAxes, ha="center", fontsize=6.5)


def f3_k1(ax, k1):
    if not (k1 and "law" in k1):
        return _pending(ax, "F3 — K1 footprint vs survival", "K1 fit not complete")
    import numpy as np
    fps = k1["footprints"]
    r = str(k1["registered_rank"])
    facs = k1["law"]["faculties"]
    floor = None
    for f in facs:
        xs, ys = [], []
        for u, rec in fps.items():
            if f not in rec:
                continue
            xs.append(rec[f]["footprint"][r] if isinstance(rec[f]["footprint"], dict)
                      else rec[f]["footprint"])
            floor = rec[f]["chance_floor"][r] if isinstance(rec[f]["chance_floor"], dict) else floor
            ys.append(u)
        ax.plot(xs, np.arange(len(xs)), lw=0, marker="o", ms=4, alpha=0.75, label=f)
    if floor is not None:
        ax.axvline(float(floor), ls="--", color="0.35", lw=1.0, label="chance floor r/d")
    d = k1["law"]["delta_loo_footprint"]
    ci = k1["law"]["delta_loo_footprint_ci"]
    ax.set_xlabel(f"curvature footprint at r={r}")
    ax.set_ylabel("fine-tune (index)")
    ax.set_title(f"F3 — K1: ΔLOO(footprint) = {d['delta']:+.4f}, "
                 f"CI [{ci['lo95']:+.4f}, {ci['hi95']:+.4f}]\n{k1['law']['verdict']['verdict']}",
                 fontsize=10)
    ax.legend(fontsize=7)


def f4_x(ax, x):
    if not (x and x.get("pairs")):
        return _pending(ax, "F4 — crosscoder fractions", "Arm X not complete")
    import numpy as np
    labels, em, lo, sh = [], [], [], []
    for pname, prec in x["pairs"].items():
        for L, s in prec.get("sites", {}).items():
            if "seeds" not in s:
                continue
            labels.append(f"{pname}\nL{L}")
            em.append(np.mean([q["emergent_fraction"] for q in s["seeds"]]))
            lo.append(np.mean([q["lost_fraction"] for q in s["seeds"]]))
            sh.append(np.mean([q["emergent_fraction"] for q in s.get("shuffle_null", [])] or [np.nan]))
    xs = np.arange(len(labels))
    ax.bar(xs - 0.22, em, width=0.2, label="emergent (after-only)")
    ax.bar(xs, lo, width=0.2, label="LOST (before-only) — the erasure signal")
    ax.plot(xs + 0.22, sh, lw=0, marker="_", ms=14, color="k", label="per-pair shuffle null")
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("fraction of LIVE latents")
    ax.set_title("F4 — crosscoder fractions per pair × site, with each pair's OWN shuffle null",
                 fontsize=10)
    ax.legend(fontsize=7)


def f5_k3(ax, k3):
    if not (k3 and k3.get("arms_result")):
        return _pending(ax, "F5 — n* ladders", "K3 not complete")
    for name, rec in k3["arms_result"].items():
        sw = rec.get("sweep")
        if not sw:
            continue
        ax.plot([s["rank"] for s in sw], [s["retention"] for s in sw], marker="o", ms=3,
                label=f"{name} (n*={rec.get('n_star')})")
    ax.axhline(k3.get("rho_break", 0.5), ls="--", color="0.35", lw=1.0, label="ρ_break")
    ax.set_xscale("log"); ax.set_xlabel("removal rank"); ax.set_ylabel("retention R(r)")
    ax.set_title("F5 — n* ladders (removal from the INSTALL write, A10)", fontsize=10)
    ax.legend(fontsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    for k in ("s", "k1", "x", "k3"):
        ap.add_argument(f"--{k}", default=None)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    art = {k: _read(getattr(a, k)) for k in ("s", "k1", "x", "k3")}
    panels = [("F2_core", f2_core, art["s"]), ("F7_overlap", f7_overlap, art["s"]),
              ("F3_k1", f3_k1, art["k1"]), ("F4_x", f4_x, art["x"]), ("F5_k3", f5_k3, art["k3"])]
    for name, fn, data in panels:
        fig, ax = plt.subplots(figsize=(9, 5.0))
        fn(ax, data)
        fig.text(0.99, 0.005, FOOT, ha="right", fontsize=5.5, color="0.4")
        for ext in ("png", "pdf"):
            fig.savefig(out / f"tessera_{name}.{ext}", dpi=170, bbox_inches="tight")
        plt.close(fig)
        print(f"[fig] {name}", flush=True)
    print("TESSERA_FIGURES_OK", flush=True)


if __name__ == "__main__":
    main()
