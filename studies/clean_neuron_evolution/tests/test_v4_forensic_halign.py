"""CPU unit tests for V4 Forensic Gallery + Alignment-Free H_ALIGN runner."""
from __future__ import annotations

import numpy as np
import pytest

from studies.clean_neuron_evolution.experiments.run_v4_forensic_and_halign import (
    bootstrap_mean_ci,
    compute_auroc_fp64,
    compute_birth_and_dt_twin_delta,
    compute_bogatyy_static_bridge,
    compute_two_sided_overlap_and_spearman,
    compute_within_cluster_cosine_tightness,
    fit_eval_ridge_probe_auroc,
    select_top_k_one_per_doc,
)


def test_alignment_free_ridge_probe_separable_and_primal_parity():
    """Dual Woodbury Ridge probe recovers ~1.0 AUROC, matches primal solver, and is rotation/scale invariant."""
    rng = np.random.default_rng(123)
    d = 128
    n_pos, n_neg = 32, 96
    signal_dir = rng.standard_normal(d).astype(np.float32)
    signal_dir /= np.linalg.norm(signal_dir)

    def _make_split(seed_offset: int):
        r = np.random.default_rng(seed_offset)
        X_pos = (r.standard_normal((n_pos, d)) * 0.5 + 2.5 * signal_dir[None, :]).astype(np.float32)
        X_neg = (r.standard_normal((n_neg, d)) * 0.5).astype(np.float32)
        X = np.concatenate([X_pos, X_neg], axis=0)
        y = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])
        return X, y

    X_tr, y_tr = _make_split(1)
    X_ev, y_ev = _make_split(2)

    res = fit_eval_ridge_probe_auroc(X_tr, y_tr, X_ev, y_ev)
    assert res["auroc"] > 0.98

    # Verify exact mathematical equivalence to primal (X_c^T X_c + lam I)^{-1} X_c^T y_c
    lam = res["best_lam"]
    Xc = X_tr.astype(np.float64) - X_tr.astype(np.float64).mean(axis=0, keepdims=True)
    yc = y_tr.astype(np.float64) - y_tr.astype(np.float64).mean()
    w_primal = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ yc)
    pred_primal = y_tr.astype(np.float64).mean() + (
        X_ev.astype(np.float64) - X_tr.astype(np.float64).mean(axis=0, keepdims=True)
    ) @ w_primal
    max_diff = float(np.max(np.abs(pred_primal - res["scores_eval"])))
    assert max_diff < 1e-10, f"Dual vs primal Ridge mismatch: {max_diff}"

    # Verify exact invariance to arbitrary orthogonal rotation + 50x scaling (zero Procrustes!)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    X_tr_rot = ((X_tr.astype(np.float64) @ Q) * 50.0).astype(np.float32)
    X_ev_rot = ((X_ev.astype(np.float64) @ Q) * 50.0).astype(np.float32)
    res_rot = fit_eval_ridge_probe_auroc(X_tr_rot, y_tr, X_ev_rot, y_ev)
    assert abs(res_rot["auroc"] - res["auroc"]) < 1e-6


def test_alignment_free_ridge_probe_null_noise():
    """On pure isotropic noise, OOS Ridge probe AUROC stays near 0.5."""
    rng = np.random.default_rng(7)
    d = 64
    X_tr = rng.standard_normal((160, d)).astype(np.float32)
    X_ev = rng.standard_normal((160, d)).astype(np.float32)
    y_tr = np.concatenate([np.ones(32, dtype=np.int64), np.zeros(128, dtype=np.int64)])
    y_ev = np.concatenate([np.ones(32, dtype=np.int64), np.zeros(128, dtype=np.int64)])

    res = fit_eval_ridge_probe_auroc(X_tr, y_tr, X_ev, y_ev)
    assert 0.35 <= res["auroc"] <= 0.65


def test_two_sided_harvest_one_per_doc_and_overlap_spearman():
    """Two-sided harvest enforces <=1 token/doc, skips pos 0, and computes exact Jaccard & Spearman."""
    rng = np.random.default_rng(42)
    n_docs, seq_len, k = 40, 16, 12
    doc_ids = np.arange(100, 100 + n_docs, dtype=np.int64)

    # Put huge distractor at pos 0 to verify skip_pos0=True works
    scores_early = rng.standard_normal((n_docs, seq_len)).astype(np.float32)
    scores_early[:, 0] = 999.0
    # Make first 6 docs strongly peak at pos 5 in BOTH early and final
    scores_final = rng.standard_normal((n_docs, seq_len)).astype(np.float32)
    scores_final[:, 0] = 999.0
    for i in range(6):
        scores_early[i, 5] = 20.0 - i
        scores_final[i, 5] = 20.0 - i
    # Make next 6 docs peak only in early (pos 7), and docs 12..17 peak only in final (pos 9)
    for i in range(6, 12):
        scores_early[i, 7] = 10.0 - (i - 6) * 0.5
        scores_final[i, 7] = -2.0
    for i in range(12, 18):
        scores_final[i, 9] = 10.0 - (i - 12) * 0.5
        scores_early[i, 9] = -2.0

    e_pairs, e_vals = select_top_k_one_per_doc(scores_early, doc_ids, k=k, skip_pos0=True)
    f_pairs, f_vals = select_top_k_one_per_doc(scores_final, doc_ids, k=k, skip_pos0=True)

    # Strictly <= 1 token per doc and never pos 0
    assert len(set(e_pairs[:, 0].tolist())) == k
    assert len(set(f_pairs[:, 0].tolist())) == k
    assert np.all(e_pairs[:, 1] >= 1)
    assert np.all(f_pairs[:, 1] >= 1)
    assert np.all(np.diff(e_vals) <= 1e-9)

    # Exact intersection = 6, union = 18 -> Jaccard = 6/18 = 1/3
    union_keys = list(dict.fromkeys(
        [(int(d), int(p)) for d, p in e_pairs.tolist()] + [(int(d), int(p)) for d, p in f_pairs.tolist()]
    ))
    e_u_vals = [float(scores_early[d - 100, p]) for d, p in union_keys]
    f_u_vals = [float(scores_final[d - 100, p]) for d, p in union_keys]

    ov = compute_two_sided_overlap_and_spearman(e_pairs, f_pairs, e_u_vals, f_u_vals)
    assert ov["intersection_count"] == 6
    assert ov["union_count"] == 18
    assert abs(ov["jaccard"] - (6.0 / 18.0)) < 1e-12
    assert -1.0 <= ov["union_spearman"] <= 1.0


def test_bogatyy_static_cooccurrence_bridge():
    """Bogatyy static cosine bridge detects shared static subspace vs orthogonal/random modes."""
    rng = np.random.default_rng(99)
    vocab, d = 500, 64
    E = rng.standard_normal((vocab, d)).astype(np.float32)

    # Build a shared static direction for tokens 0..9 (Mode A) and 10..19 (Mode B)
    shared = rng.standard_normal(d).astype(np.float32)
    shared /= np.linalg.norm(shared)
    E[0:10] = (0.1 * rng.standard_normal((10, d)) + 2.0 * shared[None, :]).astype(np.float32)
    E[10:20] = (0.1 * rng.standard_normal((10, d)) + 2.0 * shared[None, :]).astype(np.float32)

    rand_ids = np.arange(100, 300, dtype=np.int64)
    res_shared = compute_bogatyy_static_bridge(E, np.arange(0, 10), np.arange(10, 20), rand_ids)
    assert res_shared["bridge_cos"] > 0.7
    assert res_shared["bridge_delta"] > 0.65
    assert res_shared["bridge_z"] > 3.0

    # Unrelated random token sets should have bridge_delta near 0
    res_null = compute_bogatyy_static_bridge(E, np.arange(300, 320), np.arange(320, 340), rand_ids)
    assert abs(res_null["bridge_delta"]) < 0.15


def test_within_cluster_cosine_tightness_real_vs_diffuse():
    """Tight monosemantic and 2-cluster clouds have high within-cluster cosine; diffuse clouds ~0."""
    rng = np.random.default_rng(2026)
    d = 128

    # 1. Diffuse isotropic cloud (simulating rotated K*=1)
    X_diffuse = rng.standard_normal((32, d)).astype(np.float32)
    t_diff = compute_within_cluster_cosine_tightness(X_diffuse, labels=np.zeros(32, dtype=np.int64))
    assert abs(t_diff["overall_mean_cos"]) < 0.10
    assert abs(t_diff["within_cluster_mean_cos"]) < 0.10

    # 2. Tight monosemantic real K*=1 cluster
    u = rng.standard_normal(d).astype(np.float32)
    u /= np.linalg.norm(u)
    X_mono = (u[None, :] + 0.05 * rng.standard_normal((32, d))).astype(np.float32)
    t_mono = compute_within_cluster_cosine_tightness(X_mono, labels=np.zeros(32, dtype=np.int64))
    assert t_mono["overall_mean_cos"] > 0.70
    assert t_mono["within_cluster_mean_cos"] > 0.70

    # 3. Tight 2-cluster real K*=2 neuron with orthogonal modes
    v = rng.standard_normal(d).astype(np.float32)
    v = v - np.dot(v, u) * u
    v /= np.linalg.norm(v)
    X_two = np.concatenate([
        (u[None, :] + 0.05 * rng.standard_normal((16, d))).astype(np.float32),
        (v[None, :] + 0.05 * rng.standard_normal((16, d))).astype(np.float32),
    ], axis=0)
    lbl = np.array([0] * 16 + [1] * 16, dtype=np.int64)
    t_two = compute_within_cluster_cosine_tightness(X_two, labels=lbl)
    assert t_two["within_cluster_mean_cos"] > 0.70
    assert abs(t_two["between_cluster_mean_cos"]) < 0.15
    assert t_two["within_cluster_mean_cos"] > t_two["overall_mean_cos"] + 0.25


def test_birth_ordering_and_dt_twin_delta_4ckpts():
    """Verify emergence timing, b_score, and delta_birth_dt_log on T=4 checkpoint trajectories."""
    rng = np.random.default_rng(55)
    # 16 tokens in Mode 0 (rises early at t=1, higher final value 6.0)
    # 16 tokens in Mode 1 (rises late at t=3, lower final value 4.0)
    m0 = np.array([0.1, 5.0, 5.5, 6.0])[:, None] + 0.05 * rng.standard_normal((4, 16))
    m1 = np.array([0.1, 0.2, 0.3, 4.0])[:, None] + 0.05 * rng.standard_normal((4, 16))
    y_tr = np.concatenate([m0, m1], axis=1)
    y_ev = np.concatenate([m0, m1], axis=1) + 0.05 * rng.standard_normal((4, 32))
    labels = np.array([0] * 16 + [1] * 16, dtype=np.int64)
    tok_ids = list(range(32))

    res = compute_birth_and_dt_twin_delta(
        y_tr, y_ev, labels, labels, tok_ids, n_twin_draws=40, seed=0
    )
    assert res["valid_split"] is True
    assert res["older_mode"] == 0
    assert res["b_score"] == 1.0
    assert np.isfinite(res["delta_birth_dt_log"])

    ci = bootstrap_mean_ci([1.0, 2.0, 3.0, 4.0], n_boot=200, seed=0)
    assert ci["n"] == 4
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    assert compute_auroc_fp64([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
