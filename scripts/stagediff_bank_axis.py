"""Where does δ̄ ⊥ μ_C point? Laptop analysis of the banked trace activations (no model): for each band layer, the removed-
energy fraction of δ̄ ⊥ μ_C against (a) PC1 of the centred child activations with the mean direction removed and (b) the
maximum-energy direction orthogonal to μ̂_C (top eigenvector of the second moment projected off μ̂_C), with the cosine between
δ̄ ⊥ μ_C and that axis. Review E3b follow-up, 2026-09-05: if δ̄ ⊥ μ_C IS the stream's top off-mean energy axis, no control of
equal removed energy exists apart from that axis, and the trace test is VOID by construction.

    python scripts/stagediff_bank_axis.py --parent <trace_bank.pt of C4> --child <trace_bank.pt of C6> --hop H5p \
        --out studies/stagediff/results/review/perp_axis_H5p.json
"""
from __future__ import annotations

import argparse
import json
import os

import torch

BAND = range(12, 32)


def energy_fraction(H, u) -> float:
    return float(((H @ u) ** 2).mean() / (H.norm(dim=-1) ** 2).mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", required=True)
    ap.add_argument("--child", required=True)
    ap.add_argument("--hop", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    bP, bC = (torch.load(p, map_location="cpu", weights_only=False) for p in (a.parent, a.child))
    assert bP["corpus_sha256"] == bC["corpus_sha256"], "parent and child banks come from different corpora"
    AP, AC = bP["acts"].float(), bC["acts"].float()                       # [n, L, 5, d]
    d = AC.shape[-1]
    muC = AC.mean((0, 2)); muC = muC / muC.norm(dim=-1, keepdim=True)
    dbar = (AC.mean(0) - AP.mean(0)).mean(1); asrun = dbar / dbar.norm(dim=-1, keepdim=True)
    perp = asrun - (asrun * muC).sum(-1, keepdim=True) * muC; perp = perp / perp.norm(dim=-1, keepdim=True)
    rows = {}
    for L in BAND:
        H = AC[:, L].reshape(-1, d); mu = muC[L]
        X = AC[:, L, 1:].reshape(-1, d); X = X - X.mean(0, keepdim=True)
        pc1 = torch.linalg.svd(X, full_matrices=False).Vh[0]
        pc1 = pc1 - (pc1 @ mu) * mu; pc1 = pc1 / pc1.norm()
        P = torch.eye(d) - torch.outer(mu, mu)
        HP = H @ P
        M = HP.T @ HP / H.shape[0]
        ev, evec = torch.linalg.eigh(M)
        q = evec[:, -1]
        top = torch.topk(perp[L].abs(), 3)
        # the most energetic direction orthogonal to BOTH μ̂_C and δ̄ ⊥ μ_C: the control that is not δ̄ ⊥ μ_C (review-3, D1/D2)
        Q2 = torch.eye(d) - torch.outer(mu, mu) - torch.outer(perp[L], perp[L])
        HQ = H @ Q2
        q2 = torch.linalg.eigh(HQ.T @ HQ / H.shape[0]).eigenvectors[:, -1]
        # which content positions carry δ̄ ⊥ μ_C: shares of Σ_j (δ̄_j · perp)² over positions 0..4 (review-3, D3)
        dpos = AC.mean(0)[L] - AP.mean(0)[L]
        contrib = (dpos @ perp[L]) ** 2
        rows[int(L)] = {"perp_energy": energy_fraction(H, perp[L]), "pc1_offmean_energy": energy_fraction(H, pc1),
                        "max_offmean_axis_energy": energy_fraction(H, q), "abs_cos_perp_maxaxis": float(abs(q @ perp[L])),
                        "abs_cos_perp_pc1": float(abs(pc1 @ perp[L])),
                        "orth_axis_energy": energy_fraction(H, q2), "abs_cos_perp_orth": float(abs(q2 @ perp[L])),
                        "perp_position_shares": (contrib / contrib.sum()).tolist(),
                        "perp_top_coords": [(int(i), round(float(perp[L][i]), 3)) for i in top.indices]}
    cos = [r["abs_cos_perp_maxaxis"] for r in rows.values()]
    summary = {"hop": a.hop, "parent_bank": a.parent, "child_bank": a.child, "corpus_sha256": bC["corpus_sha256"], "band": [BAND[0], BAND[-1]],
               "abs_cos_perp_maxaxis_band_min": min(cos), "abs_cos_perp_maxaxis_band_median": sorted(cos)[len(cos) // 2], "abs_cos_perp_maxaxis_band_max": max(cos),
               "layers_where_perp_energy_exceeds_pc1_offmean": [L for L, r in rows.items() if r["perp_energy"] > r["pc1_offmean_energy"]],
               "layers_where_pc1_offmean_reaches_perp": [L for L, r in rows.items() if r["pc1_offmean_energy"] >= r["perp_energy"]],
               "layers_where_orth_axis_reaches_perp": [L for L, r in rows.items() if r["orth_axis_energy"] >= r["perp_energy"]],
               "perp_energy_band_mean": sum(r["perp_energy"] for r in rows.values()) / len(rows),
               "pc1_offmean_energy_band_mean": sum(r["pc1_offmean_energy"] for r in rows.values()) / len(rows),
               "orth_axis_energy_band_mean": sum(r["orth_axis_energy"] for r in rows.values()) / len(rows),
               "max_axis_energy_band_mean": sum(r["max_offmean_axis_energy"] for r in rows.values()) / len(rows),
               "perp_position0_share_band_min": min(r["perp_position_shares"][0] for r in rows.values()),
               "perp_position0_share_band_median": sorted(r["perp_position_shares"][0] for r in rows.values())[len(rows) // 2],
               "by_layer": rows}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=1)
    print(f"{a.hop}: |cos(δ̄⊥μ_C, max off-mean axis)| median {summary['abs_cos_perp_maxaxis_band_median']:.2f} (min {min(cos):.2f}, max {max(cos):.2f}); "
          f"perp energy {summary['perp_energy_band_mean']:.3f} vs axis {summary['max_axis_energy_band_mean']:.3f} → {a.out}")


if __name__ == "__main__":
    main()
