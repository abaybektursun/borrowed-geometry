"""Interactive CLI summary viewer for Wave-3 Frontier verified artifacts (`results/wave3_frontier/`).

Usage:
  python3 studies/wave3_frontier/demo_cli.py --all
  python3 studies/wave3_frontier/demo_cli.py --track a
  python3 studies/wave3_frontier/demo_cli.py --track b
  python3 studies/wave3_frontier/demo_cli.py --track c
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def show_track_a(root: Path) -> None:
    sp = root / "rosetta_v2" / "rosetta_v2_summary.json"
    if not sp.exists():
        print("[Track A] Missing rosetta_v2_summary.json")
        return
    d = _load(sp)
    print("\n================ TRACK A: ROSETTA-ATLAS v2 (Dense -> Sparse MoE) ================")
    for tid, tdata in d.get("targets", {}).items():
        print(
            f"\nTarget: {tid} | kind={tdata['target_kind']} | E={tdata['num_experts']} | "
            f"top_k={tdata['top_k']} | norm_topk_prob={tdata['effective_norm_topk_prob']}"
        )
        for reg, rdata in tdata.get("regimes", {}).items():
            for pk, lp in rdata.get("layer_pairs", {}).items():
                ms = lp["methods"]
                g3 = lp.get("gate3_empty_ablation_check") or {}
                print(f"  [{reg} | {pk}] heldout_cos={lp['procrustes_heldout_cos']:.3f} | gate3_diff={g3.get('max_abs_diff')}")
                print(
                    f"    ROSETTA-k8:  med={ms['rosetta_atlas_k8']['median_coalition_top5_auroc']:.3f} "
                    f"(>0.80={100*ms['rosetta_atlas_k8']['frac_anchors_auroc_gt_080']:.1f}%, "
                    f"inv={ms['rosetta_atlas_k8']['n_concepts_inverted_lt_050']}, "
                    f"CM5={ms['rosetta_atlas_k8']['code_math_5_subset']['mean_coalition_top5_auroc']:.3f})"
                )
                print(
                    f"    ROSETTA-z:   med={ms['rosetta_z_standardized']['median_coalition_top5_auroc']:.3f} "
                    f"(>0.80={100*ms['rosetta_z_standardized']['frac_anchors_auroc_gt_080']:.1f}%, "
                    f"inv={ms['rosetta_z_standardized']['n_concepts_inverted_lt_050']}, "
                    f"CM5={ms['rosetta_z_standardized']['code_math_5_subset']['mean_coalition_top5_auroc']:.3f})"
                )
                print(
                    f"    Dravid={ms['dravid_neutral_corr']['median_coalition_top5_auroc']:.3f} | "
                    f"ShufR={ms['shuffled_r']['median_coalition_top5_auroc']:.3f} | "
                    f"Oracle={ms['oracle_b_native']['median_coalition_top5_auroc']:.3f}"
                )
                ca = lp.get("causal_ablation", {}).get("k256", {}).get("methods", {})
                if ca:
                    print(
                        f"    Causal k=256 margin drop: ROSETTA-k8={ca['rosetta_atlas_k8']['mean_concept_margin_drop']:+.4f} "
                        f"| ROSETTA-z={ca['rosetta_z_standardized']['mean_concept_margin_drop']:+.4f} "
                        f"| Dravid={ca['dravid_neutral_corr']['mean_concept_margin_drop']:+.4f} "
                        f"| Rand={ca['random_k']['mean_concept_margin_drop']:+.4f} "
                        f"| Oracle={ca['oracle_b_native']['mean_concept_margin_drop']:+.4f}"
                    )


def show_track_b(root: Path) -> None:
    print("\n================ TRACK B: PLATO-BASIS-TEST v2 & THEOREM 1 ================")
    for d in sorted(root.glob("plato_basis_v2_*")):
        sp = d / "plato_basis_v2_summary.json"
        if not sp.exists():
            continue
        data = _load(sp)
        for cid, cdata in sorted(data.get("cells", {}).items()):
            fvu_c = cdata["sae_diagnostics"]["clean"]["fvu"]
            fvu_p = cdata["sae_diagnostics"]["perturbed"]["fvu"]
            l0_c = cdata["sae_diagnostics"]["clean"]["mean_l0"]
            print(
                f"\n[{cdata['model_family']} | {cid}] n={cdata['n_eval']} | "
                f"SAE FVU clean={fvu_c:.3f} pert={fvu_p:.3f} (L0={l0_c:.1f})"
            )
            for bname, bres in cdata["bases"].items():
                if "k64" not in bres["matched_k"]["blind"]:
                    continue
                eb = bres["matched_k"]["blind"]["k64"]
                eu = bres["matched_k"]["unsup_jlens"]["k64"]
                ej = bres["matched_k"]["jlens_signed"]["k64"]
                pnj = bres["pure_noise"]["jlens_signed"]["k64"]["norm_matched"]["delta_lp0_vs_perturbed"]
                pnu = bres["pure_noise"]["unsup_jlens"]["k64"]["norm_matched"]["delta_lp0_vs_perturbed"]
                eta_b = eb["native"].get("eta_k")
                eta_s = f"{eta_b:.3f}" if eta_b is not None else "n/a"
                print(
                    f"  {bname:<24} | Blind k64={eb['native']['delta_lp0_vs_perturbed']:+.3f} (eta={eta_s}, adv_Qr={eb['basis_adv_qresid_matched_dlp0']:+.3f}) "
                    f"| Unsup adv_Qr={eu['basis_adv_qresid_matched_dlp0']:+.3f} (noise={pnu:+.3f}) "
                    f"| J-Lens adv_Q2={ej['basis_adv_q2pi_matched_dlp0']:+.3f} (NOISE={pnj:+.3f}!)"
                )


def show_track_c(root: Path) -> None:
    sp = root / "jspace_sweep_v2" / "jspace_sweep_v2_summary.json"
    if not sp.exists():
        print("[Track C] Missing jspace_sweep_v2_summary.json")
        return
    d = _load(sp)
    res = d.get("results", {})
    print("\n================ TRACK C: WORKSPACE DISSOCIATION v2 (Exact J_KL) ================")
    b2_by_l = res["B2_nonverbal_probe"]["by_donor_layer"]
    for lk, cr in sorted(res.get("criterion_c_h1", {}).items()):
        b1 = res["B1_factual_2hop"]["by_donor_layer"][lk]
        b2_key = lk if lk in b2_by_l else next((k for k in b2_by_l if k.startswith(lk + "_")), lk)
        b2 = b2_by_l[b2_key]
        print(
            f"\n[{lk}] C-H1 PASS={cr['passes_c_h1']} | Ranks B1={b1['procrustes_effective_rank']} B2={b2['procrustes_effective_rank']} "
            f"| k*90={cr['per_item_k_star_90']} (E_JKL={cr['per_item_E_JKL_at_k_star']:.3f})"
        )
        print(
            f"  At per-item k*90={cr['per_item_k_star_90']}: B2 Formal raw rem={cr['b2_non_j_raw_formal_auroc_at_k_star']:.3f} / "
            f"{cr['b2_full_formal_auroc']:.3f} ({100*cr['b2_formal_auroc_retention_at_k_star']:.1f}%) | "
            f"B1 net Δlp0 rem={cr['b1_non_j_raw_net_delta_lp0_at_k_star']:+.3f} ({100*cr['b1_net_delta_lp0_retention_at_k_star']:.1f}%)"
        )
        print(
            f"  At Global k={cr['global_k_max']}: Fisher raw rem={cr['global_fisher_b2_non_j_raw_formal_auroc_at_k_max']:.3f} "
            f"({100*cr['global_fisher_b2_formal_retention_at_k_max']:.1f}%) | "
            f"MB raw rem={cr['global_mb_b2_non_j_raw_formal_auroc_at_k_max']:.3f} "
            f"({100*cr['global_mb_b2_formal_retention_at_k_max']:.1f}%)"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Wave-3 Frontier CLI Explorer")
    p.add_argument("--results-root", type=str, default="results/wave3_frontier")
    p.add_argument("--track", choices=("a", "b", "c", "all"), default="all")
    args = p.parse_args()
    root = Path(args.results_root)
    if args.track in ("a", "all"):
        show_track_a(root)
    if args.track in ("b", "all"):
        show_track_b(root)
    if args.track in ("c", "all"):
        show_track_c(root)


if __name__ == "__main__":
    main()
