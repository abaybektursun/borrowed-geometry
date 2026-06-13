"""SHARP-1 CORRECTED unblind — rank ladder at FIXED α=512 (amendment 2026-06-13).

Reads {r64, r128, r256} cap@16k confirmation cells (all α=512, 3 seeds) + the W17
sealed r512 anchor (pointer 0.6455). Per-rank P(S≥0.5) via items+seeds bootstrap;
m=3 BH q=0.05; bracket = (highest dead rank, lowest recovering rank].

    python -m infra.aws_pg.jobs.sharp1_refix --out results/sharpfix \
        --w17-controls /tmp/w17_controls_a3.json --cells-dir /tmp/sharp1fix_cells
"""
from __future__ import annotations

import argparse
import json
import pathlib

SEEDS = (1337, 1338, 1339)
RANKS = (64, 128, 256)
R512_ANCHOR = 0.6455  # W17 sealed confirmation, fixed α=512 (pointer; not re-read here)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--w17-controls", required=True)
    ap.add_argument("--cells-dir", required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import numpy as np

    from infra.pg import sharpen as SH
    from infra.pg import w16_probes as W
    from infra.pg.w16_probes import bh_fdr

    C = json.loads(pathlib.Path(args.w17_controls).read_text())
    assert C["CONTROLS_OK"] is True and C["recipe"]["FROZEN"] is True
    h = C["item_hashes"]
    conf = W.mask_by(h, h, W.is_confirmation)
    b = np.asarray(W.mask_by(C["BEFORE"]["per_item"], h, W.is_confirmation), float)
    f = np.asarray(W.mask_by(C["FLOOR"]["per_item"], h, W.is_confirmation), float)

    rows = {p.name: json.loads(p.read_text())
            for p in sorted(pathlib.Path(args.cells_dir).rglob("cell_*.json"))}

    def arrays(rank):
        arrs, alphas, ces = [], set(), []
        for s in SEEDS:
            m = [r for r in rows.values()
                 if r["rank"] == rank and r["seed"] == s and r["n"] == 16000
                 and r["arm"] == "cap" and r["decoder"] == "pg"
                 and r["eval_split"] == "confirmation"]
            assert len(m) == 1, f"r{rank} s{s}: {len(m)} rows"
            assert len(m[0]["per_item"]) == len(conf), f"r{rank} s{s}: length drift — HALT"
            alphas.add(m[0]["adapter"]["alpha"])
            arrs.append(m[0]["per_item"])
            ces.append(m[0]["train"]["mean_loss_last_epoch"])
        assert alphas == {512.0}, f"r{rank}: alpha not fixed-512 — got {alphas} — HALT"
        return arrs, ces

    tests = {}
    for rank in RANKS:
        arrs, ces = arrays(rank)
        t = SH.s_vs_threshold(arrs, b, f, thr=0.5)
        t["fit_ce_last_mean"] = float(np.mean(ces))
        t["alpha"] = 512.0
        tests[f"r{rank}"] = t
        print(f"[SHARP1-FIX] r{rank} (α=512): S={t['point_S']:.4f} "
              f"CI[{t['ci95'][0]:.4f},{t['ci95'][1]:.4f}] p={t['p_one_sided']:.4f} "
              f"CE={t['fit_ce_last_mean']:.3f}")
    print(f"[SHARP1-FIX] r512 anchor (α=512, W17 sealed pointer): S={R512_ANCHOR}")

    bh = bh_fdr({k: v["p_one_sided"] for k, v in tests.items()}, q=0.05)
    sig = {r: bh[f"r{r}"]["significant"] for r in RANKS}
    # lowest recovering rank on the fixed-α ladder (r512 anchor recovers by construction)
    recovering = [r for r in RANKS if sig[r]] + [512]
    dead = [r for r in RANKS if not sig[r]]
    lo_rec = min(recovering)
    hi_dead = max(dead) if dead else None
    if hi_dead is not None and hi_dead > lo_rec:
        bracket = (f"NON-MONOTONIC HALT — dead rank {hi_dead} above recovering rank "
                   f"{lo_rec}; harness-indicted")
    elif hi_dead is None:
        bracket = f"gate ≤ {lo_rec} (all tested ranks recover at α=512)"
    else:
        bracket = f"gate ∈ ({hi_dead}, {lo_rec}] (fixed α=512, confirmation half)"
    print(f"[SHARP1-FIX] BRACKET: {bracket}")

    res = {"convention": "fixed alpha=512 (W17 rank-sweep convention)",
           "tests": tests, "bh": bh, "sig": sig, "r512_anchor_S": R512_ANCHOR,
           "bracket": bracket, "supersedes": "sharpen_metrics.json sharp1 (alpha=2r defect)"}
    (out / "sharp1fix_metrics.json").write_text(json.dumps(res, indent=1, default=str))
    print("[SHARP1-FIX] done")


if __name__ == "__main__":
    main()
