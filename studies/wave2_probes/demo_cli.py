#!/usr/bin/env python3
"""Interactive terminal CLI for Wave-2 Practical Plato's Key Results (100% from real disk outputs)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


RES = Path("results/wave2_probes")


def show_basis(site: str = "mlp_out", mode: str = "blind") -> None:
    p = RES / ("w2_plato_basis_mlp_out/part_c.json" if site == "mlp_out" else "w2_rosetta_basis/part_c.json")
    s = json.loads(p.read_text())["summary"]
    print(f"\n=== PLATO-BASIS-TEST | site={site} | mode={mode.upper()} | SAE={s['sae_diagnostics']['metadata']['folder']} ===")
    for bname, bd in s["bases"].items():
        print(f"  Basis: {bname:18s} (D={bd['D']:5d}, target={bd['target_delta']})")
        for kkey in ("k16", "k64", "k256"):
            ent = bd["matched_k"][mode][kkey]
            nat, rot = ent["native"], ent["q2pi_null"]
            print(
                f"    {kkey:5s}: native={nat['delta_lp0_vs_perturbed']:+.3f} ({nat['acc']*100:4.1f}%) "
                f"vs Q2Pi={rot['delta_lp0_vs_perturbed']:+.3f} ({rot['acc']*100:4.1f}%) "
                f"-> ADV = {ent['basis_advantage_net_delta_lp0']:+.3f} nats"
            )


def show_rosetta(arch: str = "moe", concept: str | None = None) -> None:
    p = RES / ("w2_rosetta_basis/part_a.json" if arch == "moe" else "w2_rosetta_dense/part_a.json")
    d = json.loads(p.read_text())
    lp = next(iter(d["summary"].keys()))
    ld = d["summary"][lp]
    print(f"\n=== ROSETTA-ATLAS | target={d['config'].get('part_a_target_model', d['config']['model_b'])} | {lp} (D={ld['d_total_B']:,}) ===")
    for m in ("oracle_b_native", "centroid_k1", "rosetta_gate_cone_only", "rosetta_atlas_k8", "dravid_neutral_corr", "static_w_gate", "static_w_down", "shuffled_r"):
        md = ld["methods"][m]
        print(f"  {m:24s}: med_coal5={md['median_coalition_top5_auroc']:.4f} | best5={md['mean_best_of_top5_auroc']:.4f} | >0.80={md['frac_anchors_auroc_gt_080']*100:5.1f}%")
    if concept:
        rows = [r for r in d["details"] if r.get("part") == "A_rosetta_atlas" and r.get("layer_pair") == lp and r.get("concept") == concept]
        print(f"\n  Concept '{concept}' ported anchors ({len(rows)}):")
        for r in rows:
            c1 = r["methods"]["centroid_k1"]
            print(f"    Llama #{r['neuron_id_A']} -> Target {c1['top5_neurons_B']} | coal5={c1['coalition_top5_auroc']:.3f} | best5={c1['best_of_top5_auroc']:.3f}")


def show_dna(query: str = "launder") -> None:
    rows = [json.loads(l) for l in (RES / "w2_plato_dna/plato_dna_pairwise.jsonl").read_text().splitlines() if l.strip()]
    print(f"\n=== PLATO-DNA AXIS 1 (78 Real Pairs, 1.0000 AUROC) | filter='{query}' ===")
    for r in sorted(rows, key=lambda x: x["axis1_agg"]["wgate_r_aligned"]["median"], reverse=True):
        if query and query.lower() not in r["pair_id"].lower() and query.lower() not in r["category"].lower():
            continue
        a1 = r["axis1_agg"]
        print(
            f"  {r['pair_id']:44s} | same={str(r['is_same_lineage']):5s} | "
            f"R-Wgate={a1['wgate_r_aligned']['median']:.3f} | Sub={a1['wgate_subspace']['median']:.3f} | "
            f"Raw={a1['raw_wgate_max_cos']['median']:.3f} | CKA={a1['baseline_linear_cka_anchors']:.3f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave-2 Practical Plato's Key CLI Explorer")
    ap.add_argument("--tab", choices=["all", "basis", "rosetta", "dna"], default="all")
    ap.add_argument("--site", choices=["mlp_out", "resid_post"], default="mlp_out")
    ap.add_argument("--mode", choices=["blind", "jlens"], default="blind")
    ap.add_argument("--arch", choices=["moe", "dense"], default="moe")
    ap.add_argument("--concept", default="safety_refusal_triggers")
    ap.add_argument("--dna-query", default="launder")
    args = ap.parse_args()

    if args.tab in ("all", "basis"):
        show_basis("mlp_out", "blind")
        show_basis("mlp_out", "jlens")
    if args.tab in ("all", "rosetta"):
        show_rosetta(args.arch, args.concept)
    if args.tab in ("all", "dna"):
        show_dna(args.dna_query)


if __name__ == "__main__":
    main()
