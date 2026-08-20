#!/usr/bin/env python3
"""VESALIUS critic pass (#9): re-derive every headline number by an independent
path. Imports nothing from analysis_vesalius; uses np.partition where the
instrument used argsort, and a reshape identity where it used np.unique.

Usage: python3 scripts/vesalius_critic.py <npz_dir> <cells.csv>
"""
import csv
import sys

import numpy as np

FAILED = []


def chk(name, got, want, tol=1e-9):
    good = abs(float(got) - float(want)) <= tol
    if not good:
        FAILED.append(name)
    print(f"  {'PASS' if good else '**FAIL**'}  {name}: {float(got):.10g} vs {want}")


def main(npz_dir, cells_csv):
    z = np.load(f"{npz_dir}/qwen72b.npz")
    p0 = z["L01_gate_proj_in_pos0_sq"]
    ss = z["L01_gate_proj_in_sum_sq"]
    pe = z["L01_gate_proj_in_pos_energy"]
    print("Result 1/2/4 — Qwen2.5-72B L01 gate_proj_in")
    chk("pos0 x uniform", pe[0] / pe.sum() * 512, 107.99184260413378)
    chk("coord 733 share of position-0 energy", p0[733] / p0.sum(), 0.9225, 5e-4)
    chk("coord 733 share of ALL energy at the site", p0[733] / pe.sum(), 0.195, 5e-4)
    t_sum = np.partition(ss, -32)[-32:].sum() / ss.sum()
    rest = ss - p0
    t_rest = np.partition(rest, -32)[-32:].sum() / rest.sum()
    chk("top-32 share, all positions", t_sum, 0.441, 5e-4)
    chk("top-32 share, position 0 removed", t_rest, 0.298, 5e-4)
    chk("delta32", t_rest - t_sum, -0.143, 5e-4)
    chk("conservation sum_sq vs pos_energy", ss.sum() / pe.sum(), 1.0, 1e-12)
    chk("pos0_sq sums to pos_energy[0]", p0.sum() / pe[0], 1.0, 1e-12)

    print("\nResult 3 — GQA value repetition, proved by reshape not by tie counts")
    for tag, nh, nkv in [("qwen7b", 28, 4), ("qwen14b", 40, 8),
                         ("qwen32b", 40, 8), ("qwen72b", 64, 8)]:
        zz = np.load(f"{npz_dir}/{tag}.npz")
        for arr, expect in (("pos0_sq", True), ("sum_sq", False)):
            v = zz[f"L05_o_proj_in_{arr}"].reshape(nkv, nh // nkv, -1)
            same = bool(np.all(v == v[:, :1, :]))
            good = same is expect
            if not good:
                FAILED.append(f"{tag}:{arr}")
            print(f"  {'PASS' if good else '**FAIL**'}  {tag} {arr}: query heads "
                  f"bit-identical within KV group = {same} (expected {expect})")

    print("\nResults 8 / E3 — coordinate alignment, recomputed from scratch")

    def am(tag, nL):
        zz = np.load(f"{npz_dir}/{tag}.npz")
        return [int(zz[f"L{L:02d}_gate_proj_in_pos0_sq"].argmax()) for L in range(nL)]
    chk("14B vs 32B layer-aligned matches",
        sum(x == y for x, y in zip(am("qwen14b", 48), am("qwen32b", 64))), 24, 0)
    chk("Llama slice a vs b layer-aligned matches",
        sum(x == y for x, y in zip(am("llama70b_a", 80), am("llama70b_b", 80))), 80, 0)

    print("\nResult 1 — stratum medians, from the shipped CSV")
    rows = list(csv.DictReader(open(cells_csv)))
    conf = {"Qwen2.5-14B", "Qwen2.5-32B", "Qwen2.5-72B", "Llama-3.1-70B/b"}
    sp = [r for r in rows if r["rung"] in conf and float(r["pos0_x_uniform"]) >= 20]
    chk("n confirmation SPIKE cells", len(sp), 5, 0)
    chk("median J32", np.median([float(r["J32"]) for r in sp]), 1 / 7, 1e-12)
    chk("median layer-shuffle null",
        np.median([float(r["J32_layer_null_med"]) for r in sp]), 0.0, 1e-12)

    print(f"\n{'ALL CHECKS PASS' if not FAILED else 'FAILURES: ' + str(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
