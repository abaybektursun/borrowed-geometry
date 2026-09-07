"""SINKPATCH Direction 2 — first-content-token shift per hop from the STAGEDIFF trace banks (SPEC §2.5). Laptop, banked
tensors only. Bank layout: acts [n_seq, 36, 5, d] fp16 at CONTENT positions 0..4 AFTER the start token (bos_offset 1 for
C1..C6; C0 has none, so its bank position 0 is the sequence start itself).

    python scripts/sinkpatch_banks.py --banks <dir with trace_{C0a,C1..C6}.pt> --out studies/sinkpatch/results/review/bank_shift.json

Per hop and band layer, at each bank position j: relative shift of the mean state ‖μ_C,j − μ_P,j‖ / ‖μ_P,j‖, norm ratio
mean‖h_C,j‖ / mean‖h_P,j‖, cos(μ_C,j, μ_P,j); per checkpoint the "massive fraction" at bank position 0 (share of windows
whose norm exceeds five times the median norm over positions 1..4 of the same window). P3 (disclosed) is read on the
band median of the position-0 relative shift: H4 < H5 < H5′.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from infra.pg.stagediff_models import BAND, HOPS

BANK_FILE = {"C0": "trace_C0a.pt", "C1": "trace_C1.pt", "C2": "trace_C2.pt", "C3": "trace_C3.pt", "C4": "trace_C4.pt",
             "C5": "trace_C5.pt", "C6": "trace_C6.pt"}


def load(banks: str, cid: str):
    b = torch.load(os.path.join(banks, BANK_FILE[cid]), map_location="cpu", weights_only=False)
    assert b["ckpt"] == cid and b["positions"] == [0, 1, 2, 3, 4], (b["ckpt"], b["positions"])
    return b


def per_ckpt(b, band) -> dict:
    A = b["acts"].float()                                                    # [n, L, 5, d]
    norms = A.norm(dim=-1)                                                   # [n, L, 5]
    ref = norms[:, :, 1:].median(dim=-1).values                              # [n, L] median over positions 1..4
    massive = (norms[:, :, 0] > 5 * ref).float().mean(0)                     # [L]
    return {"bos_offset": int(b["bos_offset"]), "n_windows": int(A.shape[0]),
            "mean_norm_pos0_by_layer": norms[:, :, 0].mean(0).tolist(),
            "mean_norm_pos1to4_by_layer": norms[:, :, 1:].mean((0, 2)).tolist(),
            "massive_fraction_pos0_by_layer": massive.tolist(),
            "massive_fraction_pos0_band_median": float(massive[list(band)].median()),
            "pos0_std_over_mean_band_median": float(torch.stack([A[:, L, 0].std(0).norm() / A[:, L, 0].mean(0).norm() for L in band]).median())}


def per_hop(bP, bC, band) -> dict:
    AP, AC = bP["acts"].float(), bC["acts"].float()
    assert bP["corpus_sha256"] == bC["corpus_sha256"]
    muP, muC = AP.mean(0), AC.mean(0)                                        # [L, 5, d]
    rel = (muC - muP).norm(dim=-1) / muP.norm(dim=-1).clamp_min(1e-12)       # [L, 5]
    ratio = AC.norm(dim=-1).mean(0) / AP.norm(dim=-1).mean(0).clamp_min(1e-12)
    cos = torch.nn.functional.cosine_similarity(muC, muP, dim=-1)
    bl = list(band)
    return {"rel_shift_by_layer_pos": rel.tolist(), "norm_ratio_by_layer_pos": ratio.tolist(), "cos_by_layer_pos": cos.tolist(),
            "band_median": {"rel_shift_pos0": float(rel[bl, 0].median()), "rel_shift_pos1to4": float(rel[bl, 1:].median()),
                            "norm_ratio_pos0": float(ratio[bl, 0].median()), "norm_ratio_pos1to4": float(ratio[bl, 1:].median()),
                            "cos_pos0": float(cos[bl, 0].median()), "cos_pos1to4": float(cos[bl, 1:].median())}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--banks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    banks = {c: load(a.banks, c) for c in BANK_FILE}
    out = {"note": "bank position 0 = FIRST CONTENT TOKEN (absolute position 1) for C1..C6; the start token itself is not in the banks",
           "band": [BAND[0], BAND[-1]], "checkpoints": {c: per_ckpt(b, BAND) for c, b in banks.items()}, "hops": {}}
    for h, (p, c) in HOPS.items():
        out["hops"][h] = {"parent": p, "child": c, **per_hop(banks[p], banks[c], BAND)}
    bm = {h: out["hops"][h]["band_median"]["rel_shift_pos0"] for h in ("H4", "H5", "H5p")}
    out["P3_disclosed"] = {"prediction": "rel_shift_pos0 band median: H4 < H5 < H5p", "values": bm,
                           "outcome": "CONFIRMED" if bm["H4"] < bm["H5"] < bm["H5p"] else "REFUTED",
                           "pos0_exceeds_pos1to4_at_robot_hops": {h: out["hops"][h]["band_median"]["rel_shift_pos0"] > out["hops"][h]["band_median"]["rel_shift_pos1to4"] for h in ("H5", "H5p")}}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for h, d in out["hops"].items():
        m = d["band_median"]
        print(f"{h:>3} {d['parent']}→{d['child']}: rel shift pos0 {m['rel_shift_pos0']:.3f} (pos1..4 {m['rel_shift_pos1to4']:.3f}); norm ratio pos0 {m['norm_ratio_pos0']:.2f}; "
              f"cos pos0 {m['cos_pos0']:.3f}; massive frac {out['checkpoints'][d['parent']]['massive_fraction_pos0_band_median']:.2f} → {out['checkpoints'][d['child']]['massive_fraction_pos0_band_median']:.2f}")
    print("P3 (disclosed):", out["P3_disclosed"]["outcome"], out["P3_disclosed"]["values"])


if __name__ == "__main__":
    main()
