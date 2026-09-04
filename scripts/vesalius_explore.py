#!/usr/bin/env python3
"""VESALIUS post-freeze EXPLORATORY pass — coordinate-resolution structure.

Everything here is labelled EXPLORATORY in the result doc: it was not
pre-registered in the frozen spec (2458f585), which sized its primary estimand
at k=32. The spec's own width rider is what pointed here. No confirmatory weight.

Usage: python3 scripts/vesalius_explore.py <npz_dir> --out <json>
"""
import argparse
import itertools
import json
from collections import Counter
from math import comb

import numpy as np

SWEEPS = [("gemma2b", "gemma-2b", 18, 2048, 8, 256),
          ("qwen7b", "Qwen2.5-7B", 28, 3584, 28, 128),
          ("qwen14b", "Qwen2.5-14B", 48, 5120, 40, 128),
          ("qwen32b", "Qwen2.5-32B", 64, 5120, 40, 128),
          ("qwen72b", "Qwen2.5-72B", 80, 8192, 64, 128),
          ("llama70b_a", "Llama-3.1-70B/a", 80, 8192, 64, 128),
          ("llama70b_b", "Llama-3.1-70B/b", 80, 8192, 64, 128)]


def binom_tail(k, n, p):
    """P[X >= k] for X ~ Bin(n, p)."""
    return float(sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def gqa_tie_audit(z, nL, d, n_heads, head_dim):
    """At position 0 causal attention is degenerate, so o_proj_in receives the
    GQA-repeated value vector: exact ties at stride head_dim, multiplicity
    n_heads / n_kv_heads. sum_sq at the same cell is the control."""
    out = []
    for L in range(nL):
        p0 = z[f"L{L:02d}_o_proj_in_pos0_sq"]
        ss = z[f"L{L:02d}_o_proj_in_sum_sq"]
        _, c = np.unique(p0, return_counts=True)
        idx = np.nonzero(p0 == p0.max())[0]
        out.append({"layer": L, "distinct_pos0": int(np.unique(p0).size),
                    "distinct_sum_sq": int(np.unique(ss).size),
                    "median_tie_multiplicity": int(np.median(c)),
                    "max_tie_stride": int(np.diff(idx)[0]) if idx.size > 1 else None})
    return out


def sink_track(z, nL, site="gate_proj_in"):
    """Per-layer dominant position-0 coordinate and its share."""
    seq = []
    for L in range(nL):
        p0 = z[f"L{L:02d}_{site}_pos0_sq"]
        c = int(np.argmax(p0))
        seq.append({"layer": L, "coord": c, "share": float(p0[c] / p0.sum())})
    return seq


def main():
    p = argparse.ArgumentParser()
    p.add_argument("npz_dir")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    res = {"label": "POST-FREEZE EXPLORATORY — no confirmatory weight",
           "freeze_sha": "2458f5857604f1b4d0f974df656cab137046c43b",
           "sinks": {}, "gqa": {}, "shared_coords": {}}
    tracks = {}
    for tag, label, nL, d, nh, hd in SWEEPS:
        z = np.load(f"{a.npz_dir}/{tag}.npz")
        seq = sink_track(z, nL)
        tracks[label] = (seq, d)
        coords = [s["coord"] for s in seq]
        persistent = Counter(coords).most_common(1)[0][0]
        handoff = next(L for L, c in enumerate(coords) if c == persistent)
        res["sinks"][label] = {
            "d": d, "n_layers": nL,
            "persistent_coord": persistent,
            "persistent_dominant_layers": Counter(coords)[persistent],
            "handoff_layer": handoff,
            "pre_handoff_coords": sorted(set(coords[:handoff])),
            "median_share_of_pos0_when_dominant": float(np.median(
                [s["share"] for s in seq if s["coord"] == persistent])),
            "median_share_any_layer": float(np.median([s["share"] for s in seq])),
            "n_layers_single_coord_over_half": int(sum(s["share"] > 0.5 for s in seq)),
            "track": seq}
        g = gqa_tie_audit(z, nL, d, nh, hd)
        res["gqa"][label] = {
            "n_heads": nh, "head_dim": hd,
            "implied_kv_heads": int(np.median([r["distinct_pos0"] for r in g]) // hd),
            "median_distinct_pos0": int(np.median([r["distinct_pos0"] for r in g])),
            "median_distinct_sum_sq": int(np.median([r["distinct_sum_sq"] for r in g])),
            "median_tie_multiplicity": int(np.median(
                [r["median_tie_multiplicity"] for r in g])),
            "modal_tie_stride": Counter(
                r["max_tie_stride"] for r in g).most_common(1)[0][0],
            "n_layers_audited": nL}

    for x, y in itertools.combinations(tracks, 2):
        (sx, dx), (sy, dy) = tracks[x], tracks[y]
        if dx != dy:
            continue
        cx = [s["coord"] for s in sx]
        cy = [s["coord"] for s in sy]
        n = min(len(cx), len(cy))
        aligned = sum(cx[i] == cy[i] for i in range(n))
        res["shared_coords"][f"{x} vs {y}"] = {
            "d": dx, "shared_coordinate_set": sorted(set(cx) & set(cy)),
            "layer_aligned_matches": aligned, "n_layers_compared": n,
            "chance_rate": 1.0 / dx,
            "p_binom_ge_observed": binom_tail(aligned, n, 1.0 / dx)}

    json.dump(res, open(a.out, "w"), indent=2)
    for k, v in res["shared_coords"].items():
        print(f"{k}: {v['layer_aligned_matches']}/{v['n_layers_compared']} aligned, "
              f"p={v['p_binom_ge_observed']:.3e}, shared set {v['shared_coordinate_set']}")


if __name__ == "__main__":
    main()
