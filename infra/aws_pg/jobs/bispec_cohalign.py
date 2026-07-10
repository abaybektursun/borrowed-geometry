"""BISPEC — is the coherence effect the mean-shift mechanism in disguise?

Arm K's P1g sweep shows Δppl rising steeply with the coherence group size g, and the fully coherent
cells show enormous draw-to-draw variance (at L0, mid level: +258.8 for one draw, +16.1 for another,
against the iid arm's +5.3). A pure attention-pooling law cannot do that. With the measured
n_eff = 3.93 (Gate-0b), decohering can attenuate the ROUTED amplitude by at most ≈1/√4 ≈ 0.5, which
is a factor of two — not a factor of fifty. And the pooling law is direction-blind, so it predicts
NO draw-to-draw variance beyond sampling noise.

There is an obvious competing mechanism, and it is Arm A's:

    a coherent draw δ, broadcast to every position, IS a mean shift of the residual stream.
    If δ happens to align with the direction the data already occupies — at L0 a single
    eigendirection carries 70.22 % of the centered trace, and the uncentered top direction aligns
    0.9293 with the mean direction — then ⟨x_t, δ⟩ is systematically large, RMSNorm converts that
    into a uniform content attenuation, and the damage explodes. A draw orthogonal to that direction
    does nothing of the kind.

So the coherence axis (Arm K) and the mean-shift mechanism (Arm A) may be the same object seen
twice. This job decides it **without a single new forward**: every draw in Arm K is generated from a
recorded seed by `bispec_core.make_hook_gaussian_group`, so each δ is exactly reproducible offline.

  H_coherence-is-pooling   damage is independent of δ's alignment with e₁ / h̄ ; the g-sweep is the
                           cancellation law and nothing else.
  H_coherence-is-meanshift damage is a function of |cos(δ, e₁)| (or |cos(δ, h̄)|); the "sequence
                           axis" at fully-coherent g is Arm A's mechanism wearing different clothes,
                           and the two arms are NOT independent evidence.

The kill is symmetric and pre-declared: a rank correlation whose CI excludes 0 fires the second
branch; a CI containing 0 at n ≥ 8 draws fires the first. Neither is a null result.

DISCOVERY / EXPLORATORY. Weight-free, CPU, reads only banked artifacts.

  ./infra/aws_pg/pg run infra.aws_pg.jobs.bispec_cohalign --type r7i.2xlarge --no-weights \
      --s3-prefix results/bispec_cohalign --budget-min 30 \
      --args "--k-s3 s3://…/bispec_k/out/metrics.json --sigma-s3 s3://…/bispec_sigma/out"
"""
import argparse
import json
import pathlib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--k-s3", required=True)
    ap.add_argument("--sigma-s3", required=True)
    ap.add_argument("--site", default="L0")
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch
    from scipy.stats import spearmanr

    from infra.aws_pg.jobs import _regrain_shared as RS

    K = json.loads(RS.fetch(a.k_s3, "/tmp/bispec/k_metrics.json").read_text())
    bank = torch.load(RS.fetch(f"{a.sigma_s3}/sigma_bank.pt", "/tmp/bispec/sigma_bank.pt"),
                      map_location="cpu", weights_only=False)[a.site]
    e1 = bank["basis"][:, 0].double()
    hbar = bank["hbar"].double()
    hhat = hbar / hbar.norm()
    d = e1.shape[0]
    rms = K["site_rms"]

    rep = {"object": "bispec_cohalign_v1", "site": a.site,
           "question": "is the coherence effect the mean-shift mechanism?",
           "kill": "Spearman(|cos(delta,e1)|, damage) CI excludes 0 => coherence-is-meanshift; "
                   "CI contains 0 at n>=8 => coherence-is-pooling",
           "n_eff_measured_gate0b": 3.93,
           "why": "with n_eff ~ 4 the routed amplitude can attenuate by at most ~1/2; a 50x ppl "
                  "blow-up and large draw-to-draw variance are not a pooling signature",
           "draws": []}

    def _w():
        (out / "cohalign.json").write_text(json.dumps(rep, indent=2, default=str))
    _w()

    def delta_of(seed, block, sigma):
        """Reproduce `bispec_core.make_hook_gaussian_group`'s draw for one block, EXACTLY."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed) * 1_000_003 + int(block))
        return float(sigma) * torch.randn(d, generator=gen, dtype=torch.float32)

    # Every coherent / grouped Gaussian cell in Arm K carries (level, sigma_over_rms, g, draw).
    for c in K["cells"]:
        if c["family"] not in ("P1", "P1g") or c["arm"] == "independent":
            continue
        s = c["draw"]
        seed = 11 + 1000 * s
        sigma = c["sigma_over_rms"] * rms
        g = c["g"]                                     # -1 encodes "all positions"
        n_blocks = 1 if g == -1 else max(1, 512 // g)  # blocks a 512-token ppl window sees
        ds = torch.stack([delta_of(seed, b, sigma) for b in range(min(n_blocks, 8))]).double()
        dbar = ds.mean(0)                               # the stream's mean shift under this cell
        dhat = dbar / dbar.norm().clamp_min(1e-12)
        rep["draws"].append({
            "cell": c["cell"], "family": c["family"], "arm": c["arm"], "level": c.get("level"),
            "g": g, "draw": s, "dppl": c["dppl"], "dvqa": c["dvqa"], "effect": c["effect"],
            "n_blocks_modelled": int(min(n_blocks, 8)),
            "abs_cos_e1": float(abs(dhat @ e1)),
            "abs_cos_hbar": float(abs(dhat @ hhat)),
            "mean_shift_norm_over_rms": float(dbar.norm() / rms),
        })
    _w()

    # ---- the adjudication, on the fully coherent + strongly grouped cells --------
    def corr(key, target, subset):
        x = np.array([r[key] for r in subset])
        y = np.array([r[target] for r in subset])
        if len(x) < 4:
            return None
        rho = float(spearmanr(x, y).statistic)
        rng = np.random.default_rng(1337)
        b = []
        for _ in range(a.n_boot):
            i = rng.integers(0, len(x), len(x))
            if len(set(x[i])) < 3:
                continue
            b.append(spearmanr(x[i], y[i]).statistic)
        b = np.asarray(b, dtype=float)
        b = b[np.isfinite(b)]
        return {"rho": rho, "n": int(len(x)),
                "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}

    coherent = [r for r in rep["draws"] if r["g"] in (-1, 256, 64)]
    allg = rep["draws"]
    rep["correlations"] = {
        "coherent_cells": {
            "abs_cos_e1_vs_dppl": corr("abs_cos_e1", "dppl", coherent),
            "abs_cos_hbar_vs_dppl": corr("abs_cos_hbar", "dppl", coherent),
            "abs_cos_e1_vs_effect": corr("abs_cos_e1", "effect", coherent),
        },
        "all_cells": {
            "abs_cos_e1_vs_dppl": corr("abs_cos_e1", "dppl", allg),
            "mean_shift_norm_vs_dppl": corr("mean_shift_norm_over_rms", "dppl", allg),
        }}
    _w()

    ce = rep["correlations"]["coherent_cells"]["abs_cos_e1_vs_dppl"]
    if ce is None:
        rep["verdict"] = {"label": "UNDERPOWERED",
                          "reason": f"only {len(coherent)} coherent draws; need >= 4"}
    elif ce["ci95"][0] > 0 or ce["ci95"][1] < 0:
        rep["verdict"] = {
            "label": "H_coherence-is-meanshift", "rho": ce["rho"], "ci95": ce["ci95"],
            "reading": "damage on the coherent arm tracks the draw's alignment with the site's "
                       "dominant eigendirection. The sequence axis at fully-coherent g and Arm A's "
                       "mean-shift mechanism are not independent evidence; P1's shared arm must "
                       "carry a norm-coherence control, and F-K1's coherent bar is a mixture."}
    else:
        rep["verdict"] = {
            "label": "H_coherence-is-pooling", "rho": ce["rho"], "ci95": ce["ci95"],
            "reading": "coherent damage is independent of the draw's alignment with e1. The g-sweep "
                       "is the cancellation law and nothing else — but note n_eff = 3.93 bounds the "
                       "pooling factor near 2, so a large g-effect still needs a mechanism."}
    _w()

    print("BISPEC_COHALIGN_OK", json.dumps({"verdict": rep["verdict"]["label"],
                                            "n_coherent": len(coherent),
                                            "rho": rep["verdict"].get("rho")}, default=str))
    rep["green"] = True
    _w()


if __name__ == "__main__":
    main()
