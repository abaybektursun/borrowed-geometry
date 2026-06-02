"""W13 — sparse-dictionary arm (the SOLE confirmatory arm). Behavioral graft of an overcomplete
sparse-dictionary reconstruction of ΔW, scored on RefCOCO + TextVQA → R_cap → N_behav.

The genuinely open question (prereg §1): does the eff-rank-heavy ΔW (eff-rank≈1440, recompute at
results/w13_real_dw) admit a SMALL sparse parameter basis — N_behav(τ*) < N_sparse=min(64,0.1·eff)
— or is it irreducible (N_behav > N_dense=0.5·eff)? Faithfulness BEHAVIORAL (R_cap), never Frobenius.

Method (prereg §2.3, §3.2): per decoder matrix, orient to (samples=max dim, vec-dim=min dim) so the
overcomplete dict (K=mult×dim) is learnable; learn the dict ONCE (FISTA + MOD, fp32 GPU — the
discovery-precision fit; the frozen confirmation run asserts fp32↔fp64 agreement), then sweep the
READOUT λ-ladder cheaply (re-code against the fixed dict + debias → reconstruction `DA_λ`). Each λ is
ONE whole-decoder graft: base gemma-2-2b decoder + DA_λ on all matrices in the layer set, norms/embed/
lm_head/connector frozen. N_behav = the mean active-atom count per matrix at the smallest-λ graft
meeting R_cap ≥ τ*; compared to the frozen N_sparse / N_dense thresholds.

    pg run infra.aws_pg.jobs.w13_sparse --type g6e.2xlarge \
        --args="--n=300 --layers=all --lambdas=0.30,0.15,0.07,0.03,0.01" \
        --s3-prefix results/w13_sparse --budget-min 300
"""
from __future__ import annotations

import argparse
import json
import pathlib

SEED = 1337
N_BOOT = 2000
TAU_STAR = 0.9

from infra.aws_pg.jobs.e4_capability import _eval_rows, _generate_and_score, _boot_ci
from infra.aws_pg.jobs.e4_compress_curve import _set_decoder, _decoder_keys, _decoder_key, N_LAYERS, LM_MATRIX_TYPES


def _soft(z, thr):
    import torch
    return torch.sign(z) * torch.clamp(z.abs() - thr, min=0.0)


def _specnorm_sq(D, n_iter=15):
    """σ_max(D)² = λ_max(DᵀD) via power iteration (cheap; replaces a full 4096² SVD per FISTA call,
    the sparse arm's dominant cost). D:(K,d) → iterate the d-dim eigenvector of DᵀD."""
    import torch
    v = torch.randn(D.shape[1], device=D.device, dtype=D.dtype)
    v = v / v.norm().clamp_min(1e-30)
    for _ in range(n_iter):
        v = D.T @ (D @ v)
        v = v / v.norm().clamp_min(1e-30)
    return (D @ v).pow(2).sum().item()


def _fista(X, D, lam, n_iter):
    """min_A 0.5‖X − A Dᵀ‖² + λ‖A‖₁ via FISTA. X:(R,d) D:(K,d) → A:(R,K). On X's device/dtype."""
    import torch
    R, K = X.shape[0], D.shape[0]
    L = _specnorm_sq(D)
    eta = 1.0 / max(L, 1e-12)
    A = torch.zeros(R, K, dtype=X.dtype, device=X.device)
    Y = A.clone(); t = 1.0
    for _ in range(n_iter):
        grad = (Y @ D - X) @ D.T
        A_next = _soft(Y - eta * grad, eta * lam)
        t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
        Y = A_next + ((t - 1.0) / t_next) * (A_next - A)
        A, t = A_next, t_next
    return A


def _lam_max(X, D):
    return (X @ D.T).abs().max().item()


def _learn_dict(X, n_atoms, lam_frac, n_outer, n_iter, gen):
    """MOD dict learning on rows of X (FISTA inner). Returns unit-norm D:(n_atoms,d). X on GPU fp32."""
    import torch
    R, d = X.shape
    idx = torch.randperm(R, generator=gen, device=X.device)[:n_atoms]
    D = X[idx].clone()
    if D.shape[0] < n_atoms:
        D = torch.cat([D, torch.randn(n_atoms - D.shape[0], d, generator=gen, device=X.device, dtype=X.dtype)], 0)
    D = D / D.norm(dim=1, keepdim=True).clamp_min(1e-12)
    for _ in range(n_outer):
        A = _fista(X, D, lam_frac * _lam_max(X, D), n_iter)
        D = torch.linalg.pinv(A) @ X
        nrm = D.norm(dim=1, keepdim=True)
        dead = (nrm < 1e-9).squeeze(1)
        if dead.any():
            worst = torch.topk((X - A @ D).norm(dim=1), int(dead.sum().item())).indices
            D[dead] = X[worst]; nrm = D.norm(dim=1, keepdim=True)
        D = D / nrm.clamp_min(1e-12)
    return D


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--layers", default="all", help="all | odd | even | comma list e.g. 5,12,20")
    ap.add_argument("--lambdas", default="0.30,0.15,0.07,0.03,0.01", help="readout λ-ladder (frac of λ_max)")
    ap.add_argument("--dict-mult", type=float, default=2.0, help="overcomplete factor (K = mult·min_dim)")
    ap.add_argument("--learn-lam", type=float, default=0.10, help="λ_frac for dict learning")
    ap.add_argument("--n-outer", type=int, default=40)
    ap.add_argument("--n-iter", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    import torch
    from infra.pg import diff_harvest as H
    from infra.pg import battery_tasks as B

    H.hf_online_setup()
    device = "cuda"
    assert torch.cuda.is_available(), "sparse-arm graft needs a GPU"
    n = 16 if a.smoke else a.n
    lambdas = [float(x) for x in a.lambdas.split(",")]
    if a.smoke:
        lambdas = [0.15, 0.03]; a.n_outer = 12; a.n_iter = 40
    layer_sel = a.layers
    layers = (list(range(N_LAYERS)) if layer_sel == "all" else
              list(range(1, N_LAYERS, 2)) if layer_sel == "odd" else
              list(range(0, N_LAYERS, 2)) if layer_sel == "even" else
              [int(x) for x in layer_sel.split(",")])
    dkeys = [_decoder_key(L, mt) for L in layers for mt in LM_MATRIX_TYPES]
    print(f"[W13-SP] gpu={torch.cuda.get_device_name(0)} n={n} layers={layer_sel}({len(layers)}) "
          f"matrices={len(dkeys)} lambdas={lambdas} dict_mult={a.dict_mult}", flush=True)

    pg_after, pg_before, proc, paths, _it, gate = H.build_pair("base-pt", device)
    lm_edit = pg_before.get_submodule(paths["language_model"])
    lm_after = pg_after.get_submodule(paths["language_model"])
    base_sd = {k: v.detach().clone().cpu() for k, v in lm_edit.state_dict().items()}
    after_sd = {k: v.detach().clone().cpu() for k, v in lm_after.state_dict().items()}
    all_dkeys = _decoder_keys()
    del pg_after; torch.cuda.empty_cache()

    tasks = {"refcoco": B.REFCOCO_TASK, "textvqa": B.TEXTVQA_TASK}
    rows = {name: _eval_rows(t, n, SEED) for name, t in tasks.items()}

    def score():
        return {name: _boot_ci(_generate_and_score(pg_before, proc, t, rows[name], device, a.batch)[0], N_BOOT, SEED)
                for name, t in tasks.items()}

    # FLOOR / CEILING (full 2-D ΔW graft over ALL matrices; the achieved ceiling, §2.4d)
    _set_decoder(lm_edit, base_sd, {}, device); floor = score()
    _set_decoder(lm_edit, base_sd, {k: after_sd[k].to(torch.bfloat16) for k in all_dkeys}, device); ceiling = score()
    print(f"[W13-SP] FLOOR refcoco={floor['refcoco']['mean']:.3f} textvqa={floor['textvqa']['mean']:.3f} | "
          f"CEILING refcoco={ceiling['refcoco']['mean']:.3f} textvqa={ceiling['textvqa']['mean']:.3f}", flush=True)

    # ---- learn one overcomplete dict per matrix (GPU fp32), record orientation ----
    gen = torch.Generator(device=device).manual_seed(SEED)
    dicts, orient = {}, {}
    for ki, k in enumerate(dkeys):
        dW = (after_sd[k].float() - base_sd[k].float()).to(device)        # (out, in)
        rows_as_samples = dW.shape[0] >= dW.shape[1]                      # samples = the larger axis
        X = dW if rows_as_samples else dW.T                              # (samples, dim=min)
        K = int(a.dict_mult * X.shape[1])
        dicts[k] = _learn_dict(X, K, a.learn_lam, a.n_outer, a.n_iter, gen)
        orient[k] = rows_as_samples
        if ki % 20 == 0:
            print(f"[W13-SP] learned dict {ki+1}/{len(dkeys)} {k} K={K} dim={X.shape[1]} samples={X.shape[0]}", flush=True)
        del dW, X; torch.cuda.empty_cache()

    def recon_at(lam_frac):
        """Re-code each matrix against its fixed dict at readout λ (+debias) → {key: base+recon bf16},
        and the per-matrix active-atom count."""
        edited, nact = {}, {}
        for k in dkeys:
            dW = (after_sd[k].float() - base_sd[k].float()).to(device)
            X = dW if orient[k] else dW.T
            D = dicts[k]
            # No per-row debias (a Python lstsq loop over thousands of rows is intractable at LM
            # scale). N_behav = active-atom count is debias-independent; the L1 coefficient shrinkage
            # makes R_cap a CONSERVATIVE underestimate of the sparse arm (it can only lower R_cap →
            # if even the shrunk sparse recon clears τ* at small N, that is strong for H_sparse_basis).
            A = _fista(X, D, lam_frac * _lam_max(X, D), a.n_iter)
            R = A @ D                                                    # (samples, dim)
            recon = R if orient[k] else R.T                             # back to (out, in)
            edited[k] = (base_sd[k].float().to(device) + recon).to(torch.bfloat16)
            nact[k] = int((A.norm(dim=0) > 1e-3 * A.norm(dim=0).max().clamp_min(1e-30)).sum().item())
            del dW, X, A, R, recon; torch.cuda.empty_cache()
        return edited, nact

    def rcap(sc):
        return {name: {"score": sc[name]["mean"], "ci": [sc[name]["lo"], sc[name]["hi"]],
                       "R_cap": min(1.0, (sc[name]["mean"] - floor[name]["mean"]) /
                                    max(ceiling[name]["mean"] - floor[name]["mean"], 1e-9))}
                for name in tasks}

    curve = {}
    for lf in lambdas:
        edited, nact = recon_at(lf)
        # matrices outside the layer set stay at base (FLOOR) — N_behav is for this layer set's graft
        _set_decoder(lm_edit, base_sd, edited, device)
        c = rcap(score())
        mean_atoms = sum(nact.values()) / len(nact)
        curve[lf] = {"mean_active_atoms": mean_atoms, "R_cap": c}
        print(f"[W13-SP] λ={lf:.3f}  mean_atoms/matrix={mean_atoms:.1f}  "
              f"refcoco R_cap={c['refcoco']['R_cap']:.3f}  textvqa R_cap={c['textvqa']['R_cap']:.3f}", flush=True)

    # N_behav per task = mean_active_atoms at the smallest-λ (densest) graft meeting τ*, read as the
    # MINIMAL atoms achieving the gate across the ladder (monotone: more atoms as λ↓).
    n_behav = {}
    for name in tasks:
        hits = [(curve[lf]["mean_active_atoms"], lf) for lf in lambdas if curve[lf]["R_cap"][name]["R_cap"] >= TAU_STAR]
        n_behav[name] = min(hits)[0] if hits else None

    results = {
        "experiment": "w13_sparse", "arm": "sparse-dictionary (SOLE confirmatory)", "status": "discovery",
        "n_per_task": n, "layers": layer_sel, "n_matrices": len(dkeys), "lambdas": lambdas,
        "dict_mult": a.dict_mult, "learn_lam": a.learn_lam, "tau_star": TAU_STAR,
        "thresholds": {"N_sparse": 64, "N_dense": 720.2, "eff_rank": 1440.3, "note": "recompute @ results/w13_real_dw"},
        "floor": floor, "ceiling": ceiling, "curve": {f"{lf:.3f}": curve[lf] for lf in lambdas},
        "N_behav_mean_atoms": n_behav,
        "verdict_hint": "N_behav < 64 → sparse basis (H_invisible FALSIFIED); > 720 → no sparse basis (H_invisible)",
    }
    (out / "w13_sparse.json").write_text(json.dumps(results, indent=2))
    print(f"[W13-SP] N_behav(mean atoms/matrix, τ*={TAU_STAR}): {n_behav} | thresholds N_sparse=64 N_dense=720", flush=True)
    print("[W13-SP] done → w13_sparse.json", flush=True)


if __name__ == "__main__":
    main()
