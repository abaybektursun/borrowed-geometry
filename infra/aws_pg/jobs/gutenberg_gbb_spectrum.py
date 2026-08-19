"""GUTENBERG GB-B rider — bank the q_proj consensus-Gram SPECTRUM (the λ-knob artifact).

The draft's §E sentence "λ32/λ31 ≈ 1.00–1.01" has NO column-side artifact (verified 2026-08-19:
only the row-side λ33/λ32 = 1.001–1.023 exists, in 2026-08-14_director_mining_b1_rowside.md).
copernicus_a1_banks computed these eigenvalues and printed only min/max. This job rebuilds the
SAME Gram from the SAME frozen 24-delta manifest via the SAME imported path and banks the
bottom-64 + top-8 eigenvalues per layer plus the knob ratios. CPU-heavy (24 HF snapshot loads):
r7i.8xlarge, run when the Standard quota is free.

    pg run infra.aws_pg.jobs.gutenberg_gbb_spectrum --no-weights --type r7i.8xlarge \
        --args "--manifest-sha256 <sha>" --s3-prefix results/gutenberg_gbb_spectrum --budget-min 180
"""
import argparse
import json
import pathlib

import numpy as np

from infra.pg import copernicus_core as C
from infra.pg.humboldt_core import hf_setup

from infra.aws_pg.jobs.copernicus_a1_banks import MANIFEST, consensus_gram, load_manifest
from infra.aws_pg.jobs.invariant_core import N_LAYERS, PG1_REPO, _load_decoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--manifest-sha256", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    hf_setup()
    man = load_manifest(a.manifest, a.manifest_sha256)
    repos, shas, base_sha = man["repos"], man["shas"], man["base_sha"]
    layers = list(range(N_LAYERS))
    w_base = _load_decoder(PG1_REPO, base_sha)
    G = consensus_gram(repos, shas, w_base, layers)

    per_layer, ratios32, ratios33 = {}, [], []
    for L in layers:
        evals = np.linalg.eigvalsh(G[L])            # ascending, fp64
        lam = evals.copy()
        r32 = float(lam[31] / lam[30])              # λ32/λ31 (1-indexed bottom band edge)
        r33 = float(lam[32] / lam[31])              # λ33/λ32 (the k=32 boundary)
        ratios32.append(r32)
        ratios33.append(r33)
        per_layer[str(L)] = {"bottom64": lam[:64].tolist(), "top8": lam[-8:].tolist(),
                             "lam32_over_lam31": r32, "lam33_over_lam32": r33}
        print(f"[gbb] L{L}: λ32/λ31={r32:.4f} λ33/λ32={r33:.4f}", flush=True)

    (out / "gutenberg_gbb_spectrum.json").write_text(json.dumps({
        "object": "gutenberg_gbb_consensus_spectrum_v1",
        "estimand": "eigenvalues (ascending) of the q_proj consensus Gram "
                    "G_q(L) = Σ_i ΔWᵢᵀΔWᵢ/‖ΔWᵢ‖²_F over the frozen 24-delta manifest, fp64",
        "base_repo": PG1_REPO, "base_sha": base_sha, "manifest_sha256": man["sha256"],
        "n_ft": len(repos), "per_layer": per_layer,
        "lam32_over_lam31": {"min": min(ratios32), "median": float(np.median(ratios32)),
                             "max": max(ratios32)},
        "lam33_over_lam32": {"min": min(ratios33), "median": float(np.median(ratios33)),
                             "max": max(ratios33)},
        "code": G.provenance(), "utc": C.utc_now(),
    }, indent=2, sort_keys=True))
    print(f"GUTENBERG_GBB_OK lam33/lam32 median={float(np.median(ratios33)):.4f}", flush=True)


if __name__ == "__main__":
    main()
