"""CO-F5 (item 50) — outlier-set drift vs fine-tuning intensity, at per-layer resolution.

QUESTION (§3): does a model's outlier structure move MORE when fine-tuning writes harder? The
statistic is frozen at §6.3: Spearman(per-model outlier-overlap drop, per-layer ‖ΔW‖) with a
bootstrap CI over models×layers plus a shuffled-pairing null. MONOTONE fires iff the CI excludes 0
AND the estimate exceeds the shuffle band. §11 carries it at mid confidence.

WHICH OBJECT "OUTLIER SET" BINDS TO — an executor binding, disclosed because the frozen spec names
the statistic but not the object, and the program uses "outlier" in two senses:

  (a) SPECTRAL — the top-k singular subspace sitting outside the Marchenko-Pastur bulk. This is
      what this repo's own code calls an outlier set: `gauge_rmt.outlier_subspaces`, whose
      docstring reads "the 'outlier subspaces'", built for GAUGE-RMT's MP bulk/outlier probe.
  (b) ACTIVATION — the massive-activation coordinates CARRY's R-N(b) row measured when it found
      PG1 non-isoperimetric.

Bound to (a). Two reasons, neither of them preference. It is the object the program's code already
names, and it is computable from the artifact this arm can actually reach: reading (b) needs a
per-model per-layer activation outlier set for the 24-model cloud, and no such object is banked --
constructing one means 24 forward-pass harvests, which is a successor-scale job and not a W-F CPU
row. Recorded here rather than in the journal alone so the artifact carries its own binding.

Under (a) the drift is measured on the MODEL's weights, not on ΔW: outlier_subspaces(W_base) vs
outlier_subspaces(W_ft), per layer. ΔW has no base to drop from -- a cross-FT comparison of ΔW
outlier subspaces is CO-B1's agreement statistic, a different question.

THE PRECISION FLOOR IS NOT OPTIONAL. ΔW is small next to W, so the top-k subspace may barely move
and every drop could sit at the numerical floor of the SVD itself. A Spearman over numerical noise
would look exactly like a Spearman over a real effect. So each (repo, layer) drop is measured
against a SELF-BAND: the same W_base decomposed twice under a float32 round-trip, which is a
perturbation of the same order as storage precision and none of the order of fine-tuning. If the
observed drops sit inside that band the arm is VOID-INSTRUMENT and says nothing about monotonicity
-- the ceiling branch that §6.5's one-sided-threshold rule requires.

    python3 -m infra.aws_pg.jobs.copernicus_f5 --out out
"""
import argparse
import json
import pathlib

import numpy as np

from infra.pg import copernicus_core as C
from infra.pg.gauge_rmt import outlier_subspaces, subspace_overlap
from infra.aws_pg.jobs.invariant_core import (
    PG1_REPO, _load_decoder, _decoder_matrices, _ftype, _delete_cache,
)
from infra.aws_pg.jobs.copernicus_a1_banks import load_manifest, MANIFEST

ARM = "CO-F5"
QUEUE_ITEM = "50"
WAVE = "WF"
TYPE = "q_proj"          # square 2048x2048, and the site ERLANGEN scoped H_repelled to
K = 32
N_BOOT = 2000
N_SHUFFLE = 2000
SEED = 1337


def drift(W_base, W_ft, k=K):
    """1 - overlap(top-k left singular subspace of W_base, of W_ft). 0 = the outlier set did not
    move at all; 1 = it moved to an orthogonal span."""
    U_b, _ = outlier_subspaces(W_base, k)
    U_f, _ = outlier_subspaces(W_ft, k)
    return 1.0 - subspace_overlap(U_b, U_f)


def precision_floor(W_base, k=K):
    """The drift a float32 round-trip of the SAME matrix produces. Any observed drift at or below
    this is the decomposition's own noise, not fine-tuning."""
    return drift(W_base, np.asarray(W_base, dtype=np.float32).astype(np.float64), k)


def spearman(x, y):
    """Spearman rho via Pearson on ranks. Ties get average ranks."""
    def rank(v):
        v = np.asarray(v, dtype=np.float64)
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=np.float64)
        r[order] = np.arange(len(v), dtype=np.float64)
        # average ranks within tied groups, or ties bias the correlation
        _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        sums = np.zeros(len(cnt)); np.add.at(sums, inv, r)
        return (sums / cnt)[inv]
    rx, ry = rank(x), rank(y)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    assert den > 0, "a constant series has no rank correlation"
    return float((rx * ry).sum() / den)


def bootstrap_ci(x, y, n=N_BOOT, seed=SEED, lo=2.5, hi=97.5):
    """Percentile CI over resampled (drop, ‖ΔW‖) PAIRS -- pairs, so the association is what is
    resampled and not the two margins independently."""
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    draws = []
    for _ in range(n):
        idx = rng.integers(0, len(x), len(x))
        if len(np.unique(x[idx])) < 2 or len(np.unique(y[idx])) < 2:
            continue                      # a degenerate resample has no rank correlation
        draws.append(spearman(x[idx], y[idx]))
    d = np.array(draws)
    return {"n_draws": len(d), "mean": float(d.mean()),
            "ci_lo": float(np.percentile(d, lo)), "ci_hi": float(np.percentile(d, hi))}


def shuffle_band(x, y, n=N_SHUFFLE, seed=SEED, lo=2.5, hi=97.5):
    """The null the frozen rule names: break the PAIRING, keep both margins. This controls for the
    marginal distributions of drop and ‖ΔW‖ -- including that both are layer-structured -- which a
    normal-theory p-value would not."""
    rng = np.random.default_rng(seed + 1)
    x, y = np.asarray(x), np.asarray(y)
    d = np.array([spearman(x, y[rng.permutation(len(y))]) for _ in range(n)])
    return {"n_draws": int(n), "mean": float(d.mean()),
            "lo": float(np.percentile(d, lo)), "hi": float(np.percentile(d, hi))}


def verdict(ci, shuf, drops, floor):
    """§6.3: MONOTONE iff the CI excludes 0 AND exceeds the shuffle band. Guarded first by the
    instrument: drift that never leaves its own precision floor cannot rank anything."""
    above_floor = float(np.median(drops)) > floor
    if not above_floor:
        return "VOID-INSTRUMENT", {"reason": "median drift at or below the float32 self-band",
                                   "median_drift": float(np.median(drops)),
                                   "precision_floor": floor}
    excludes_zero = ci["ci_lo"] > 0.0 or ci["ci_hi"] < 0.0
    exceeds_null = ci["ci_lo"] > shuf["hi"]
    if excludes_zero and exceeds_null:
        return "MONOTONE", {"ci": ci, "shuffle_hi": shuf["hi"]}
    return "REFUTER-FIRED", {"excludes_zero": excludes_zero, "exceeds_null": exceeds_null,
                             "ci": ci, "shuffle": shuf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--manifest-sha256", default=None)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    C.hf_setup()

    man = load_manifest(a.manifest, a.manifest_sha256)
    repos, shas, base_sha = man["repos"], man["shas"], man["base_sha"]

    rep = {"object": "copernicus_f5_v1", "arm": ARM, "program": "copernicus",
           "queue_item": QUEUE_ITEM, "type": TYPE, "k": K, "n_ft": len(repos),
           "base_repo": PG1_REPO, "base_sha": base_sha,
           "manifest_sha256": man["sha256"],
           "outlier_binding": ("SPECTRAL: gauge_rmt.outlier_subspaces top-k left singular "
                               "subspace of the WEIGHTS (base vs fine-tune), per layer. The "
                               "activation-outlier reading is not banked for this cloud."),
           "provenance": C.provenance(), "utc": C.utc_now(), "rows": []}

    def save():
        (out / "copernicus_f5.json").write_text(json.dumps(rep, indent=2, default=float))
    save()

    import torch
    w_base = _load_decoder(PG1_REPO, base_sha)
    base_mats = {k: v for k, v in w_base.items()
                 if TYPE in k and k.endswith(".weight") and "layers." in k}
    assert base_mats, f"no {TYPE} matrices in the base decoder"
    layers = sorted(int(k.split("layers.")[1].split(".")[0]) for k in base_mats)
    print(f"[f5] {len(layers)} layers of {TYPE}", flush=True)

    # the instrument's own floor, per layer, before any fine-tune is looked at
    floors = {}
    for k, v in base_mats.items():
        L = int(k.split("layers.")[1].split(".")[0])
        floors[L] = precision_floor(v.to(torch.float64).numpy())
    rep["precision_floor"] = {"per_layer": floors, "max": max(floors.values())}
    print(f"[f5] float32 self-band max {max(floors.values()):.3e}", flush=True)
    save()

    for ridx, repo in enumerate(repos):
        print(f"[f5] {repo} ({ridx + 1}/{len(repos)})", flush=True)
        w_ft = _load_decoder(repo, shas[repo])
        matched = _decoder_matrices(w_base, w_ft)
        for key, (wb, wf) in sorted(matched.items()):
            if _ftype(key) != TYPE:
                continue
            L = int(key.split("layers.")[1].split(".")[0])
            B = wb.to(torch.float64).numpy()
            F = wf.to(torch.float64).numpy()
            dw = float(np.linalg.norm(F - B))
            assert dw > 0, f"zero ΔW {key} in {repo}"
            rep["rows"].append({"repo": repo, "layer": L, "drift": drift(B, F),
                                "dW_fro": dw, "floor": floors[L]})
        del w_ft, matched
        _delete_cache(repo)
        save()

    drops = [r["drift"] for r in rep["rows"]]
    norms = [r["dW_fro"] for r in rep["rows"]]
    assert len(drops) == len(repos) * len(layers), (
        f"{len(drops)} cells, expected {len(repos)} x {len(layers)}")
    rep["n_cells"] = len(drops)
    rep["rho"] = spearman(drops, norms)
    rep["bootstrap"] = bootstrap_ci(drops, norms)
    rep["shuffle_null"] = shuffle_band(drops, norms)
    rep["verdict"], rep["evidence"] = verdict(
        rep["bootstrap"], rep["shuffle_null"], drops, rep["precision_floor"]["max"])
    save()
    print(f"[f5] rho={rep['rho']:.4f} verdict={rep['verdict']}", flush=True)


if __name__ == "__main__":
    main()
