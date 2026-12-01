"""CPU tests for probe10a_spectral_law.py on tiny transformers models (probe 7's Llama and Qwen3 decoders with byte-level
BPE tokenizers trained in memory, and three tiny Qwen3 decoders with one tokenizer). Each instrument gets an input that
must pass and one that must fail."""
import dataclasses
import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402
import probe5_llama_qwen_7b8b as P5  # noqa: E402
import probe7_unembed_bridge_7b8b as P7  # noqa: E402
import probe8_hybrid_unembed_bridge as P8  # noqa: E402
import probe9a_referee_shootout as P9  # noqa: E402
import probe10a_spectral_law as P  # noqa: E402

USERS = [q for q, _ in X.OFFLINE_MATH_PROBLEMS[:5]] + X.BENIGN_COMPILE_PROMPTS[:2]


@pytest.fixture(scope="module")
def env():
    """{pair name: Pair} for the three pairs on tiny models, and the dry-run configuration."""
    cfg = P.dry_cfg()
    models = {m: P.load_synthetic(m) for n in P.PAIRS for m in (P.PAIRS[n]["target"], P.PAIRS[n]["spec"], P.PAIRS[n]["base"])}
    bases = {m: P.svd_basis(models[m].lm_head.weight) for m in {P.PAIRS[n]["target"] for n in P.PAIRS}}
    pairs = {n: P.make_pair(n, models[v["target"]], models[v["spec"]], models[v["base"]], bases[v["target"]], cfg) for n, v in P.PAIRS.items()}
    return {n: p for n, (p, _) in pairs.items()}, {n: info for n, (_, info) in pairs.items()}, cfg


def _states(p, users=USERS, cfg=None):
    st = P.prompt_end_states(p, users, cfg or P.dry_cfg())
    return st["hB"], st["hs"], st["hb"]


def _rows(users=USERS, max_new=5):
    return [{"user": u, "suite": "gsm8k", "max_new": max_new} for u in users]


# ---- singular vectors -----------------------------------------------------------------------------------------------

def test_svd_basis_reconstructs_the_matrix_and_is_orthonormal():
    U = torch.randn(300, 24, generator=torch.Generator().manual_seed(0)) * torch.linspace(3.0, 0.2, 24)
    b = P.svd_basis(U, chunk=64)
    Phi = b["PhiT"].T
    assert torch.allclose((Phi * b["sigma"]) @ b["Psi"].T, U, atol=1e-5)                       # Phi Sigma Psi^T == U_B
    assert torch.allclose(Phi.T @ Phi, torch.eye(24), atol=1e-5) and torch.allclose(b["Psi"].T @ b["Psi"], torch.eye(24), atol=1e-5)
    assert torch.all(b["sigma"][:-1] >= b["sigma"][1:]) and torch.allclose(b["sigma"], torch.linalg.svdvals(U), rtol=1e-4)
    assert b["gram_max_abs_err"] < 1e-5 and b["recon_rel_err"] < 1e-5
    rows = torch.arange(0, 300, 3)
    sub = P.svd_basis(U, rows, chunk=64)
    assert sub["PhiT"].shape == (24, 100) and torch.allclose((sub["PhiT"].T * sub["sigma"]) @ sub["Psi"].T, U[rows], atol=1e-5)


def test_svd_basis_fails_on_a_matrix_of_lower_rank():
    U = torch.randn(200, 12, generator=torch.Generator().manual_seed(1))
    U[:, 5] = U[:, 2] - 2.0 * U[:, 7]
    with pytest.raises(AssertionError, match="rank below"):
        P.svd_basis(U)


def test_top_k_and_tail_are_orthogonal_and_sum_to_the_input(env):
    p = env[0]["A_cross"]
    d = p.PhiT.shape[0]
    x = torch.randn(6, p.PhiT.shape[1], generator=torch.Generator().manual_seed(2))
    o = P.orthogonality(p.PhiT, x, [4, 16, d])
    assert all(v["max_abs_cos"] < 1e-5 and v["max_abs_inner_over_norm_sq"] < 1e-5 for v in o.values())      # Pi_U is orthogonal to Pi_perp
    assert o[4]["mean_norm_top"] < o[16]["mean_norm_top"] < o[d]["mean_norm_top"] < o[d]["mean_norm"]
    inside = torch.randn(6, d, generator=torch.Generator().manual_seed(3)) @ p.PhiT                           # a vector in the column space of U_B
    assert P.orthogonality(p.PhiT, inside, [d])[d]["mean_norm_tail"] < 1e-5 * float(inside.norm(dim=-1).mean())
    outside = x - (x @ p.PhiT.T) @ p.PhiT
    assert P.orthogonality(p.PhiT, outside, [d])[d]["mean_norm_top"] < 1e-5 * float(outside.norm(dim=-1).mean())
    for k in (4, 16, d):                                                                                     # the fp32 path the arms use
        top = (x @ p.PhiT[:k].T) @ p.PhiT[:k]
        cos = F.cosine_similarity(top, x - top, dim=-1).abs().max()
        assert cos < 1e-5, (k, float(cos))


def test_orthogonality_fails_on_a_basis_that_is_not_orthonormal(env):
    p = env[0]["A_cross"]
    x = torch.randn(4, p.PhiT.shape[1], generator=torch.Generator().manual_seed(4))
    with pytest.raises(AssertionError, match="not orthogonal"):
        P.orthogonality(1.05 * p.PhiT, x, [8])
    bad = p.PhiT.clone()
    bad[1] = bad[0]
    with pytest.raises(AssertionError, match="not orthogonal"):
        P.orthogonality(bad, x, [8])


# ---- tokens ---------------------------------------------------------------------------------------------------------

def test_token_ids_of_the_three_pairs(env):
    pairs, info, _ = env
    a, b, c = pairs["A_cross"], pairs["B_same_llama"], pairs["C_same_qwen3"]
    ids_a, ids_b, strings = P7.shared_tokens(a.spec.tokenizer, a.B.tokenizer, len(a.spec.tokenizer), len(a.B.tokenizer))
    assert a.K == len(strings) and a.ia[:a.K].tolist() == ids_a.tolist() and a.ib[:a.K].tolist() == ids_b.tolist()
    assert (int(a.ia[-1]), int(a.ib[-1])) == (P7.stop_id(a.spec.tokenizer), a.B.tokenizer.eos_token_id) and len(a.ia) == a.K + 1
    assert float(a.live.sum()) == a.live.numel() - 1 and float(a.live[a.ib[-1]]) == 0.0                     # cross: every token but <eos>
    V = b.B.lm_head.weight.shape[0]
    assert b.base is b.B and len(b.ib) == V and b.ia.tolist() == b.ib.tolist() and b.ib[b.K:].tolist() == P7.eos_ids(b.B.tokenizer)
    assert c.ib[c.K:].tolist() == P7.eos_ids(c.B.tokenizer) and len(c.ib) - c.K == 2 and info["C_same_qwen3"]["n_stop_tokens"] == 2
    assert float(c.live.sum()) == c.K and float(c.live[c.ib[c.K:]].sum()) == 0.0                             # same: the shared tokens
    for p in (a, b, c):                                                                                      # equal strings on both sides
        ta, tb = p.spec.tokenizer.convert_ids_to_tokens(p.ia[:p.K].tolist()), p.B.tokenizer.convert_ids_to_tokens(p.ib[:p.K].tolist())
        assert [x.replace("Ġ", " ") for x in ta] == [x.replace("Ġ", " ") for x in tb]


def test_token_ids_fails_when_the_donor_pair_does_not_share_a_vocabulary(env):
    a, c = env[0]["A_cross"], env[0]["C_same_qwen3"]
    with pytest.raises(AssertionError):                       # a Llama-tokenizer model as the base of a Qwen3 tuned model
        P.make_pair("A_cross", a.B, a.spec, a.B, {"PhiT": a.PhiT, "sigma": a.sigma, "Psi": a.Psi}, env[2])
    n_a, n_b = a.spec.lm_head.weight.shape[0], a.B.lm_head.weight.shape[0]
    assert P.token_ids("cross", a.spec.tokenizer, a.base.tokenizer, a.B.tokenizer, n_a, n_b)[2] == a.K
    with pytest.raises(AssertionError, match="name a shared or stop token differently"):     # the base donor names the ids differently
        P.token_ids("cross", a.spec.tokenizer, a.B.tokenizer, a.B.tokenizer, n_a, n_b)
    n_c = c.B.lm_head.weight.shape[0]
    with pytest.raises(AssertionError, match="no stop token"):  # same pairs keep only the ids all three tokenizers name alike
        P.token_ids("same", c.spec.tokenizer, a.B.tokenizer, c.B.tokenizer, n_c, n_c)


# ---- the parts of the shift -----------------------------------------------------------------------------------------

def test_parts_cross_identities(env):
    p = env[0]["A_cross"]
    _, hs, hb = _states(p)
    q = P.parts(p, hs, hb)
    sh, stop = p.ib[:p.K], p.ib[p.K:]
    raw = hs @ p.spec.lm_head.weight[p.ia].T - hb @ p.base.lm_head.weight[p.ia].T          # U_spec h_spec - U_base h_base
    mean = raw[:, :p.K].mean(-1, keepdim=True)
    assert torch.allclose(q["full"][:, sh], raw[:, :p.K] - mean, atol=1e-5)                 # low + high is the exact difference on the shared tokens
    assert torch.allclose(q["eos"][:, stop], raw[:, p.K:] - mean, atol=1e-5) and float(q["eos"].abs().sum()) == float(q["eos"][:, stop].abs().sum())
    unshared = torch.ones_like(p.live, dtype=torch.bool)
    unshared[p.ib] = False
    assert unshared.sum() > 0 and float(q["high"][:, unshared].abs().max()) == 0.0 and torch.equal(q["full"][:, unshared], q["low"][:, unshared])
    assert float(q["low"][:, stop].abs().max()) == 0.0 and float(q["high"][:, stop].abs().max()) == 0.0
    assert float(q["low"][:, sh].mean(-1).abs().max()) < 1e-6 and float(q["high"][:, sh].mean(-1).abs().max()) < 1e-6
    U = p.B.lm_head.weight
    assert torch.allclose(q["single"], ((hs - hb) @ p.T_spec.T) @ U.T, atol=1e-5)
    assert torch.allclose(q["dual"], (hs @ p.T_spec.T - hb @ p.T_base.T) @ U.T, atol=1e-5)
    assert q["proj_in"] is q["full"]                                                        # what the singular vectors split: mean 0 on the shared tokens, 0 at the stop tokens
    assert float(q["proj_in"][:, sh].mean(-1).abs().max()) < 1e-6 and float(q["proj_in"][:, stop].abs().max()) == 0.0


def test_dual_minus_single_is_the_base_state_read_through_the_difference_of_the_maps(env):
    p = env[0]["A_cross"]
    _, hs, hb = _states(p)
    q = P.parts(p, hs, hb)
    diff = q["dual"] - q["single"]
    assert float(diff.norm()) > 1e-3 * float(q["dual"].norm())                              # T_spec != T_base on these models
    assert torch.allclose(diff, P.readout(p, hb @ (p.T_spec - p.T_base).T), atol=1e-6)
    d = P.diagnostics(p, {"hs": hs, "hb": hb, "donor": torch.ones(len(hs), dtype=torch.bool)}, [4, 48], P.dry_cfg())
    assert d["dual_minus_single_identity_rel_err"] < 1e-4


def test_dual_ridge_cancels_the_unembedding_drift_and_single_ridge_does_not():
    """U_spec = U_B M_s and U_base = U_B M_b with M_s != M_b: both maps are exact, so the dual readout is the exact
    logit difference and the single readout misses exactly the drift (U_spec - U_base) h_base."""
    g = torch.Generator().manual_seed(5)
    V, d_b, d_a = 400, 24, 16
    U_B = torch.randn(V, d_b, generator=g, dtype=torch.float64)
    M_s = torch.randn(d_b, d_a, generator=g, dtype=torch.float64)
    M_b = M_s + 0.3 * torch.randn(d_b, d_a, generator=g, dtype=torch.float64)
    U_spec, U_base = U_B @ M_s, U_B @ M_b
    ids = torch.arange(V - 1)
    kw = dict(lam_grid=(1e-12,), eos_weight=1.0)
    T_s = P7.fit_unembed_bridge_fp64(U_spec, U_B, ids, ids, (V - 1, V - 1), **kw).T.double()
    T_b = P7.fit_unembed_bridge_fp64(U_base, U_B, ids, ids, (V - 1, V - 1), **kw).T.double()
    hs, hb = torch.randn(7, d_a, generator=g, dtype=torch.float64), torch.randn(7, d_a, generator=g, dtype=torch.float64)
    exact = hs @ U_spec.T - hb @ U_base.T
    dual, single = (hs @ T_s.T - hb @ T_b.T) @ U_B.T, ((hs - hb) @ T_s.T) @ U_B.T
    drift = hb @ (U_spec - U_base).T
    rel = lambda a, b: float((a - b).norm() / b.norm())   # noqa: E731
    assert rel(dual, exact) < 1e-4                                          # zero drift left
    assert rel(exact - single, drift) < 1e-4 and float(drift.norm() / exact.norm()) > 0.1     # single ridge is off by the drift
    T_same = P7.fit_unembed_bridge_fp64(U_spec, U_B, ids, ids, (V - 1, V - 1), **kw).T.double()
    assert torch.equal(T_same, T_s)                                         # U_spec == U_base: one map, dual == single
    assert torch.equal((hs @ T_s.T - hb @ T_same.T) @ U_B.T, ((hs @ T_s.T) - (hb @ T_s.T)) @ U_B.T)


def test_centred_fit_leaves_no_offset_on_tokens_the_target_cannot_express():
    """Run 2's failure, built by hand. Every row of U_B has the same component along one direction, so U_B can express a
    constant over its tokens, except 12 unshared special tokens whose rows are 0. U_spec is U_base's twin plus 10 x
    mean_dir on every row, and h_spec . mean_dir = 1, so the tuned donor's logits carry +10 on every token: a constant
    that changes no probability. A map fitted to the uncentred U_spec reads +10 on the shared tokens and 0 on the 12
    special tokens, and `low` then puts -10 relative to the shared mean on them (on real prose the constant was -8.2 and
    the special tokens got +8.2). The centred fit leaves less than 0.25."""
    g = torch.Generator().manual_seed(11)
    cfg = P.dry_cfg()
    a = {k: P.load_synthetic(P.PAIRS["A_cross"][k]) for k in ("target", "spec", "base")}
    B, spec, base = a["target"], a["spec"], a["base"]
    ia, ib, K = P.token_ids("cross", spec.tokenizer, base.tokenizer, B.tokenizer, spec.lm_head.weight.shape[0], B.lm_head.weight.shape[0])
    d_b, d_a = B.hidden_size, spec.hidden_size
    unshared = torch.ones(B.lm_head.weight.shape[0], dtype=torch.bool)
    unshared[ib] = False
    special = unshared.nonzero()[:12, 0]
    b_dir, mean_dir = F.normalize(torch.randn(d_b, generator=g), dim=0), F.normalize(torch.randn(d_a, generator=g), dim=0)
    with torch.no_grad():
        U = B.lm_head.weight
        U.copy_(U - (U @ b_dir)[:, None] * b_dir + 3.0 * U.norm(dim=-1).mean() * b_dir)     # U_B b_dir is one constant on every token
        U[special] = 0.0                                                                    # zero-norm unshared special tokens
        M = torch.randn(d_b, d_a, generator=g) / d_b ** 0.5
        base.lm_head.weight[ia] = U[ib] @ M                                                 # a map exists: U_base[shared] = U_B[shared] M
        spec.lm_head.weight.copy_(base.lm_head.weight + 10.0 * mean_dir)                    # the +10 x mean_dir offset on every row
    before = (spec.lm_head.weight.clone(), base.lm_head.weight.clone())
    p, info = P.make_pair("A_cross", B, spec, base, P.svd_basis(B.lm_head.weight), cfg)
    assert torch.equal(spec.lm_head.weight, before[0]) and torch.equal(base.lm_head.weight, before[1])       # the models keep their unembeddings
    assert info["shared_mean_row_norm"]["spec_minus_base"] == pytest.approx(10.0, rel=1e-4)
    sh = p.ib[:p.K]
    hs, hb = torch.randn(9, d_a, generator=g), torch.randn(9, d_a, generator=g)
    hs += (1.0 - hs @ mean_dir)[:, None] * mean_dir                                          # h_spec . mean_dir = 1: the offset is +10.0 logits
    hb -= (hb @ mean_dir)[:, None] * mean_dir
    bomb = lambda q: float((q["low"][:, special] - q["low"][:, sh].mean(-1, keepdim=True)).abs().max())   # noqa: E731
    q = P.parts(p, hs, hb)
    assert bomb(q) < 0.25 and float(q["dual"][:, sh].mean(-1).abs().max()) < 0.25, (bomb(q), q["dual"][:, sh].mean(-1))
    assert float(q["low"][:, special].abs().max()) < 0.25 and float(q["single"][:, special].abs().max()) == 0.0
    raw = hs @ spec.lm_head.weight[p.ia[:p.K]].T - hb @ base.lm_head.weight[p.ia[:p.K]].T
    twin = (hs - hb) @ base.lm_head.weight[p.ia[:p.K]].mean(0)                               # the mean both donors' logits share
    assert torch.allclose(raw.mean(-1) - twin, torch.full((9,), 10.0), atol=1e-3) and float(raw.mean(-1).min()) > 9.0      # the +10 is in the donor's logits
    assert torch.allclose(q["full"][:, sh], raw - raw.mean(-1, keepdim=True), atol=1e-4)     # and `exact` does not have it
    assert P7.pearson_rows(q["dual"][:, sh], q["full"][:, sh]).min() > 0.99                  # the centred maps still read the logit difference
    d = P.diagnostics(p, {"hs": hs, "hb": hb, "donor": torch.ones(9, dtype=torch.bool)}, [4, 48], cfg)
    assert d["max_abs_dual_mean_shared"] < 0.25 and d["max_abs_low_smallest_norm_unshared"] < 0.25 and abs(d["low_mean_smallest_norm_unshared"]) < 0.25

    # the same instrument on the fit run 2 used: the maps fitted to the uncentred unembeddings
    kw = dict(lam_grid=cfg.lam_grid, val_frac=cfg.val_frac, eos_weight=cfg.eos_weight)
    eos = (int(ia[K]), int(ib[K]))
    T_spec = P7.fit_unembed_bridge_fp64(spec.lm_head.weight, B.lm_head.weight, ia[:K], ib[:K], eos, **kw)
    T_base = P7.fit_unembed_bridge_fp64(base.lm_head.weight, B.lm_head.weight, ia[:K], ib[:K], eos, **(kw | {"lam_grid": (T_spec.stats["lam_rel"],)}))
    old = P.parts(dataclasses.replace(p, T_spec=T_spec.T, T_base=T_base.T), hs, hb)
    assert bomb(old) > 9.0 and float(old["dual"][:, sh].mean(-1).min()) > 9.0, (bomb(old), old["dual"][:, sh].mean(-1))
    assert torch.allclose(old["low"][:, special], -raw.mean(-1, keepdim=True).expand(9, 12), atol=0.05)      # minus the donor's constant on each special token
    bad = P.diagnostics(dataclasses.replace(p, T_spec=T_spec.T, T_base=T_base.T), {"hs": hs, "hb": hb, "donor": torch.ones(9, dtype=torch.bool)}, [4, 48], cfg)
    assert bad["dual_mean_shared"] > 9.0 and bad["low_mean_smallest_norm_unshared"] < -9.0 and bad["max_abs_low_smallest_norm_unshared"] > 9.0


def test_centred_returns_a_copy_with_zero_mean_on_the_rows():
    U = torch.randn(50, 6, generator=torch.Generator().manual_seed(12)) + 4.0
    rows = torch.arange(0, 40)
    C, mean = P.centred(U, rows)
    assert float(C[rows].mean(0).abs().max()) < 1e-6 and float(C[40:].mean(0).abs().max()) > 0.01 and torch.allclose(C + mean, U, atol=1e-6)
    assert float(U.mean()) > 3.0 and torch.allclose(mean[0], U[rows].mean(0), atol=1e-6)     # U is not changed
    h = torch.randn(3, 6, generator=torch.Generator().manual_seed(13))
    assert torch.allclose(F.log_softmax(h @ C.T, dim=-1), F.log_softmax(h @ U.T, dim=-1), atol=1e-5)      # no probability changes


def test_prose_gate_passes_clean_arms_and_fails_run_2():
    cfg = P.Cfg()
    diag = {k: 0.0 for k in P.GATE_DIAGNOSTICS} | {"orthogonality_top_k_vs_tail_fp64": {16: {"mean_norm": 5.0}, 64: {"mean_norm": 5.0}}}
    row = lambda ppl, kl: {"ppl": ppl, "kl_vs_base": kl}   # noqa: E731
    ok = {"scalar_hybrid_a1.0": row(25.0, 0.44), "pure_mode_only_a1.0": row(30.0, 0.9), "single_ridge_a1.0": row(400.0, 3.0), "dual_ridge_a1.0": row(64.9, 1.99)}
    g = P.prose_gate(ok, diag, cfg)
    assert g["failed"] == [] and (g["max_ppl"], g["max_kl"]) == (65.0, 2.0) and g["diagnostics"]["mean_norm_proj_in"] == 5.0     # single ridge is printed, not gated
    run2 = ok | {"pure_mode_only_a1.0": row(138125.7, 8.088)}                               # the perplexity and KL run 2 measured
    assert P.prose_gate(run2, diag, cfg)["failed"] == ["pure_mode_only_a1.0"]
    assert P.prose_gate(ok | {"dual_ridge_a1.0": row(65.0, 0.5)}, diag, cfg)["failed"] == ["dual_ridge_a1.0"]       # the perplexity bound
    assert P.prose_gate(ok | {"dual_ridge_a1.0": row(30.0, 2.0)}, diag, cfg)["failed"] == ["dual_ridge_a1.0"]       # the KL bound
    assert P.prose_gate(ok | {"pure_mode_only_a1.0": row(float("nan"), float("nan")), "dual_ridge_a1.0": row(1.0, 0.1)}, diag, cfg)["failed"] == list(P.GATED_ARMS)
    assert P.prose_gate(ok | {"dual_ridge_a1.0": row(30.0, -0.1)}, diag, cfg)["failed"] == ["dual_ridge_a1.0"]


def test_shift_identities_between_arms(env):
    p = env[0]["A_cross"]
    _, hs, hb = _states(p)
    q = P.parts(p, hs, hb)
    d = p.PhiT.shape[0]
    assert float(P.shift(p, P.NONE, q).abs().max()) == 0.0
    for a in (0.5, 1.0):
        vec = P.shift(p, P.Arm("v", "vector", a, a, a), q)
        assert torch.allclose(vec, P.shift(p, P.Arm("s", "scalar", a, a, a), q), atol=1e-6)
        for k in (4, 16, d):                                                # equal weights: the split changes nothing
            assert torch.allclose(P.shift(p, P.Arm("k", "svd", a, a, a, k), q), vec, atol=1e-5)
    assert torch.equal(P.shift(p, P.Arm("r", "ridge", 0.7, ridge="dual"), q), 0.7 * q["dual"])
    assert torch.equal(P.shift(p, P.Arm("r", "ridge", 0.7, ridge="single"), q), 0.7 * q["single"])
    mode = P.shift(p, P.Arm("m", "vector", 1.0, 0.0, 1.0), q)
    hf = P.shift(p, P.Arm("h", "vector", 0.0, 1.0, 1.0), q)
    assert torch.allclose(mode + hf - q["eos"], q["full"] + q["eos"], atol=1e-6)            # the two dissociation arms add up to the scalar arm
    top_full = P.shift(p, P.Arm("k", "svd", 1.0, 0.0, 0.0, d), q)
    stop = p.ib[p.K:]
    assert float(top_full[:, stop].abs().max()) == 0.0
    top, tail = P.split(p, q["proj_in"], 8)
    assert float(top[:, p.ib[:p.K]].mean(-1).abs().max()) < 1e-6 and float(tail[:, p.ib[:p.K]].mean(-1).abs().max()) < 1e-6
    assert not torch.allclose(P.shift(p, P.Arm("k", "svd", 1.0, 0.0, 1.0, 8), q), P.shift(p, P.Arm("k", "svd", 1.0, 0.0, 1.0, 16), q), atol=1e-4)


def test_same_family_scalar_weight_one_gives_the_tuned_models_distribution(env):
    """A_base is B: z_B + (z_spec - z_base) is z_spec, on every token."""
    p = env[0]["B_same_llama"]
    hB, hs, hb = _states(p)
    assert hb is hB
    q = P.parts(p, hs, hb)
    zB = P7.lin(p.B, hB)
    lp = F.log_softmax(zB + P.shift(p, P.Arm("s", "scalar", 1.0, 1.0, 1.0), q), dim=-1)
    assert torch.allclose(lp, F.log_softmax(P7.lin(p.spec, hs), dim=-1), atol=1e-4)
    half = F.log_softmax(zB + P.shift(p, P.Arm("s", "scalar", 0.5, 0.5, 0.5), q), dim=-1)
    assert not torch.allclose(half, lp, atol=1e-3)
    assert torch.allclose(F.log_softmax(zB + P.shift(p, P.Arm("k", "svd", 1.0, 1.0, 1.0, 8), q), dim=-1), lp, atol=1e-4)
    c = env[0]["C_same_qwen3"]
    hB, hs, hb = _states(c)
    q = P.parts(c, hs, hb)                                                                   # no ridge parts in a same pair
    raw = P7.lin(c.spec, hs)[:, c.ia] - P7.lin(c.base, hb)[:, c.ia]
    assert set(q) == {"eos", "full", "proj_in"} and q["proj_in"] is q["full"]
    assert torch.allclose(q["proj_in"][:, c.ib[:c.K]], raw[:, :c.K] - raw[:, :c.K].mean(-1, keepdim=True), atol=1e-6)      # the centred difference, not raw
    assert float(q["proj_in"][:, c.ib[c.K:]].abs().max()) == 0.0 and float(q["proj_in"][:, c.ib[:c.K]].mean(-1).abs().max()) < 1e-6


# ---- decoding -------------------------------------------------------------------------------------------------------

def test_pack_keeps_the_budget_and_every_row():
    lens = [90, 15, 40, 40, 300, 12, 70, 33, 8, 120]
    max_new = [256, 96, 256, 160, 256, 96, 160, 256, 96, 256]
    cost = lambda w, m: w + m + 32   # noqa: E731
    for budget, max_rows in ((1500, 64), (900, 3), (10, 64)):
        batches = P.pack(lens, max_new, budget, max_rows, cost)
        assert sorted(i for b in batches for i in b) == list(range(len(lens)))
        for b in batches:
            cells = len(b) * (max(lens[i] for i in b) + max(max_new[i] for i in b) + 32)
            assert len(b) <= max_rows and (len(b) == 1 or cells <= budget), (b, cells)
            assert max_new[b[0]] == max(max_new[i] for i in b)
    assert all(len(b) == 1 for b in P.pack(lens, max_new, 10, 64, cost))     # a row wider than the budget runs alone
    assert P.pack([], [], 100, 4, cost) == []


def test_row_bytes_counts_the_target_and_each_donor_that_reads(env):
    pairs, _, cfg = env
    a, b = pairs["A_cross"], pairs["B_same_llama"]
    kv = P.kv_bytes
    assert P.donor_columns(100, 256, cfg) == 100 + cfg.slack_tokens + 384
    assert P.row_bytes(a, cfg)(100, 256) == (356 + cfg.slack_tokens) * kv(a.B) + P.donor_columns(100, 256, cfg) * (kv(a.spec) + kv(a.base))
    assert P.row_bytes(b, cfg)(100, 256) == (356 + cfg.slack_tokens) * kv(b.B) + P.donor_columns(100, 256, cfg) * kv(b.spec)      # A_base is B: one donor reads
    assert P.byte_budget(a, cfg) == cfg.budget_bytes_cpu


def test_score_fixed_never_changes_a_score():
    item = dict(P9.SYN_HUMANEVAL[0], name="add_pair", suite="humaneval")
    good, bad = "```python\ndef add_pair(a, b):\n    return a + b\n```", "```python\ndef add_pair(a, b):\n    return a - b\n```"
    texts = [good + "\nSome words.\n" + bad, bad + "\n" + good, "```\nx = 1\n```\n" + good + " trailing", "Here:\n" + good + "\nUser: next\n" + bad,
             '```python\ndef add_pair(a, b):\n    """\n    Question: why\n    """\n    return a + b\n```', "def add_pair(a, b):\n    return a + b\n\nUser: more",
             "```python\ndef other(a):\n    return a\n```\nno entry point", good[:-3]]
    cuts = []
    for text in texts:
        cut = next((n for n in range(1, len(text) + 1) if P.score_fixed(text[:n], item)), None)
        cuts.append(cut)
        full = P9.grade_humaneval(X._strip_assistant_continuation(text)[0], item, 3.0)["passed"]
        if cut is not None:                                    # decoding would have stopped here: the grade is the same
            assert P9.grade_humaneval(X._strip_assistant_continuation(text[:cut])[0], item, 3.0)["passed"] == full, text
    assert cuts[0] == len(good) and cuts[1] == len(bad) and cuts[2] is not None and cuts[2] < len(texts[2])
    assert cuts[-1] is None and cuts[-2] is None               # an unclosed block, and a closed block without the entry point: keep decoding
    assert cuts[4] is not None and cuts[4] < len(texts[4])     # a next-turn marker inside the block ends the scored text there
    gsm = {"suite": "gsm8k", "gold": "5"}
    text = " 2 + 3 = 5. The answer is 5.\nUser: What is 9 + 9?\nAssistant: 18"
    cut = next(n for n in range(1, len(text) + 1) if P.score_fixed(text[:n], gsm))
    assert text[:cut].endswith("\nUser:") and P5.score("gsm8k", gsm, text[:cut]) == P5.score("gsm8k", gsm, text)
    assert not P.score_fixed(" The answer is 5.\n```python\ndef add_pair(a, b):\n    return 1\n```", gsm)    # only HumanEval rows stop at a block


def test_proxy_with_no_shift_decodes_what_the_target_decodes_alone(env):
    pairs, _, cfg = env
    for name in ("A_cross", "C_same_qwen3"):
        p = pairs[name]
        rows = _rows(max_new=6)
        alone = P9.generate(p.B, [X.format_plain_chat_prompt(u) for u in USERS], 6, 4)
        stats = defaultdict(float)
        gens = P.proxy_generate(p, P.NONE, rows, cfg, 10**7, stats)
        assert [g["text"] for g in gens] == [g["text"] for g in alone] and all(g["stop"] in ("max_new_tokens", "eos") for g in gens)
        assert stats["argmax_changed"] == 0 and stats["dz_std"] == 0.0
        moved = defaultdict(float)
        other = P.proxy_generate(p, P.Arm("big", "scalar", 40.0, 40.0, 40.0), rows, cfg, 10**7, moved)       # the same instrument with a shift
        assert moved["argmax_changed"] > 0 and [g["text"] for g in other] != [g["text"] for g in gens]


def test_proxy_generate_does_not_depend_on_the_batches_and_keeps_each_rows_limit(env):
    pairs, _, cfg = env
    p = pairs["A_cross"]
    rows = [{"user": u, "suite": "gsm8k", "max_new": m} for u, m in zip(USERS, (6, 3, 6, 2, 5, 6, 4))]
    arm = P.Arm("v", "vector", 0.7, 0.3, 0.7)
    one = P.proxy_generate(p, arm, rows, cfg, 10)              # one row per batch
    wide, stats = dataclasses.replace(cfg, donor_growth=8.0), defaultdict(float)      # a random token of B is several donor tokens
    many = P.proxy_generate(p, arm, rows, wide, 10**9, stats)
    assert [g["gen_ids"] for g in one] == [g["gen_ids"] for g in many] and stats["batches"] == 2 and stats["donor_cache_rebuilds"] == 0
    tight, rebuilt = dataclasses.replace(cfg, slack_tokens=0, donor_growth=0.0), defaultdict(float)     # a donor cache no wider than the prompt
    again = P.proxy_generate(p, arm, rows, tight, 10**9, rebuilt)
    assert rebuilt["donor_cache_rebuilds"] > 0 and [g["gen_ids"] for g in again] == [g["gen_ids"] for g in many]
    for g, r in zip(many, rows):
        assert g["n_tokens"] <= r["max_new"] and (g["stop"] != "max_new_tokens" or g["n_tokens"] == r["max_new"]) and g["mean_logprob"] < 0.0


def test_a_donor_cache_never_passes_its_column_limit_unless_one_row_alone_is_longer(env, monkeypatch):
    pairs, _, cfg = env
    p, seen, advance = pairs["A_cross"], [], P7.Stream.advance

    def traced(self, ids):
        out = advance(self, ids)
        seen.append((self.w is p.B, self.mask.shape[1], self.limit, max(len(r) for r in ids)))
        return out
    monkeypatch.setattr(P7.Stream, "advance", traced)
    rows = [{"user": u, "suite": "gsm8k", "max_new": 6} for u in USERS]
    P.proxy_generate(p, P.Arm("s", "scalar", 1.0, 1.0, 1.0), rows, cfg, 10**9)
    donors = [s for s in seen if not s[0]]
    assert donors and all(cols <= max(limit, longest) for _, cols, limit, longest in donors)
    assert max(limit for _, _, limit, _ in donors) < cfg.cache_limit


def test_proxy_generate_stops_a_row_whose_score_is_fixed(env, monkeypatch):
    pairs, _, cfg = env
    p = pairs["B_same_llama"]
    monkeypatch.setattr(P, "score_fixed", lambda text, row: len(text) >= 3 and row["suite"] == "humaneval")
    rows = [{"user": USERS[0], "suite": "humaneval", "max_new": 6}, {"user": USERS[1], "suite": "gsm8k", "max_new": 6}]
    g = P.proxy_generate(p, P.Arm("s", "scalar", 1.0, 1.0, 1.0), rows, cfg, 10**7)
    assert g[0]["stop"] == "score_fixed" and g[0]["n_tokens"] < 6 and not g[0]["hit_eos"] and g[1]["stop"] in ("max_new_tokens", "eos")


# ---- prose and prompt-end states ------------------------------------------------------------------------------------

def test_prose_states_give_the_targets_perplexity_and_zero_kl_with_no_shift(env):
    pairs, _, cfg = env
    for name, n_bos in (("A_cross", len(X.FLUENCY_EVAL_TEXTS)), ("B_same_llama", len(X.FLUENCY_EVAL_TEXTS)), ("C_same_qwen3", 0)):
        p = pairs[name]
        st = P.prose_states(p, cfg)
        ids = [t[:128] for t in P7.tokens(p.B.tokenizer, X.FLUENCY_EVAL_TEXTS)]
        assert len(st["hB"]) == sum(len(t) - 1 for t in ids) and int((~st["donor"]).sum()) == n_bos
        arms = [P.NONE] + P.arms_of(name, cfg)
        t = P.state_table(p, st, arms)
        ppl = X.compute_fluency_ppl_and_kl(p.B, X.FLUENCY_EVAL_TEXTS)[0]
        assert t["base_untouched"]["kl_vs_base"] == 0.0 and t["base_untouched"]["ppl"] == pytest.approx(ppl, rel=1e-4)
        assert all(t[a.name]["kl_vs_base"] > 0.0 for a in arms[1:])


def test_single_ridge_perplexity_matches_probe_9a_pure_ridge_plain(env):
    """An independent path to the same number: probe 9A's proxy_fluency of pure_ridge alpha = 1.0 with a_base_fmt plain,
    given this probe's map."""
    pairs, _, cfg = env
    p = pairs["A_cross"]
    d = P8.make_donor("qwen", p.spec, p.base, p.B, cfg)[0]
    assert d.bridge.T.shape == p.T_spec.shape and not torch.equal(d.bridge.T, p.T_spec)     # probe 9A fits the uncentred unembedding
    d.bridge.T = p.T_spec
    base_lps = X.compute_fluency_ppl_and_kl(p.B, X.FLUENCY_EVAL_TEXTS)[2]
    ppl9, kl9, _ = P9.proxy_fluency(p.B, d, P9.Variant("pure_ridge", 1.0, "plain"), base_lps, cfg.cache_limit)
    t = P.state_table(p, P.prose_states(p, cfg), [P.Arm("single_ridge_a1.0", "ridge", 1.0, ridge="single")])["single_ridge_a1.0"]
    assert t["ppl"] == pytest.approx(ppl9, rel=1e-4) and t["kl_vs_base"] == pytest.approx(kl9, rel=1e-2, abs=1e-6)


def test_diagnostics_energy_fractions_and_ridge_readouts(env):
    pairs, _, cfg = env
    p = pairs["A_cross"]
    st = P.prompt_end_states(p, USERS, cfg)
    ranks = P.ranks_of(cfg, p.B.hidden_size)
    shared = P.svd_basis(p.B.lm_head.weight, p.ib[:p.K])
    d = P.diagnostics(p, st, ranks, cfg, shared)
    e = d["energy_frac"]
    assert e["dual"][ranks[-1]] == pytest.approx(1.0, abs=1e-4)                 # a readout through U_B lies in its column space
    for part in ("proj_in", "high", "dual"):
        assert all(0.0 <= e[part][a] <= e[part][b] <= 1.0 + 1e-5 for a, b in zip(ranks, ranks[1:]))
        assert all(0.0 <= d["energy_frac_centred"][part][a] <= d["energy_frac_centred"][part][b] <= 1.0 + 1e-5 for a, b in zip(ranks, ranks[1:]))
    assert e["high"][ranks[-1]] < e["proj_in"][ranks[-1]] < 1.0
    assert 0.0 < d["exact_projection_energy_frac"] <= 1.0 and d["orthogonality_exact_projection_shared_fp64"]["max_abs_cos"] < 1e-5
    assert all(v["max_abs_cos"] < 1e-5 for v in d["orthogonality_top_k_vs_tail_fp64"].values())
    assert d["pearson_dual_exact"] > 0.9 and d["n_positions"] == len(USERS)
    c = P.diagnostics(pairs["C_same_qwen3"], P.prompt_end_states(pairs["C_same_qwen3"], USERS, cfg), ranks, cfg)
    assert set(c["energy_frac"]) == set(c["energy_frac_centred"]) == {"proj_in"} and "pearson_dual_exact" not in c


# ---- arms and tables ------------------------------------------------------------------------------------------------

def test_arms_of_lists_the_registered_weights():
    cfg = P.Cfg()
    a = {x.name: x for x in P.arms_of("A_cross", cfg)}
    w = lambda n: (a[n].a_low, a[n].a_high, a[n].a_eos)   # noqa: E731
    assert list(a) == ["scalar_hybrid_a1.0", "scalar_hybrid_a0.7", "scalar_hybrid_a0.5", "pure_mode_only_a1.0", "pure_mode_only_a0.7", "pure_hf_only",
                       "vector_spectral_split_l0.7_h0.3_e0.7", "vector_spectral_split_l0.7_h0.5_e0.7", "vector_spectral_split_l1.0_h0.4_e1.0",
                       "single_ridge_a0.7", "dual_ridge_a0.7", "single_ridge_a1.0", "dual_ridge_a1.0", "svd_top16", "svd_top64", "svd_top256", "svd_top1024"]
    assert w("pure_mode_only_a0.7") == (0.7, 0.0, 0.7) and w("pure_mode_only_a1.0") == (1.0, 0.0, 1.0) and w("pure_hf_only") == (0.0, 1.0, 1.0)
    assert [w(f"scalar_hybrid_a{x}") for x in (0.5, 0.7, 1.0)] == [(0.5,) * 3, (0.7,) * 3, (1.0,) * 3]
    assert [w(n) for n in a if n.startswith("vector_spectral_split")] == [(0.7, 0.3, 0.7), (0.7, 0.5, 0.7), (1.0, 0.4, 1.0)]
    assert {(a[n].ridge, a[n].a_low) for n in a if "ridge" in n} == {("single", 0.7), ("single", 1.0), ("dual", 0.7), ("dual", 1.0)}
    assert [(a[f"svd_top{k}"].k, w(f"svd_top{k}")) for k in (16, 64, 256, 1024)] == [(k, (1.0, 0.0, 1.0)) for k in (16, 64, 256, 1024)]
    assert len(a) + 2 == 19 and all(x.kind in ("vector", "ridge", "svd") for x in a.values())          # 19 with base_untouched and donor_native
    assert set(P.GATE_ARMS) <= set(a) and set(P.GATED_ARMS) <= set(P.GATE_ARMS)
    b = {x.name: x for x in P.arms_of("B_same_llama", cfg)}
    assert list(b) == ["scalar_a1.0", "svd_top16", "svd_top64", "svd_top256", "svd_top1024", "svd_split_top64_tail0.3", "svd_split_top256_tail0.3"]
    c = {x.name: x for x in P.arms_of("C_same_qwen3", cfg)}
    assert list(c) == ["scalar_a1.0", "scalar_a0.7", "svd_top64", "svd_top256", "svd_top1024", "svd_split_top64_tail0.3", "svd_split_top256_tail0.3"]
    for s in (b, c):
        assert all((s[n].a_low, s[n].a_high, s[n].a_eos) == (float(n[8:]),) * 3 for n in s if n.startswith("scalar_a"))
        assert [(s[n].k, s[n].a_low, s[n].a_high, s[n].a_eos) for n in s if n.startswith("svd_split")] == [(k, 1.0, 0.3, 1.0) for k in (64, 256)]
        assert all((s[n].k, s[n].a_low, s[n].a_high, s[n].a_eos) == (int(n[7:]), 1.0, 0.0, 1.0) for n in s if n.startswith("svd_top"))
    assert P.ranks_of(cfg, 48) == [16, 48] and P.ranks_of(cfg, 4096) == [16, 64, 256, 1024, 4096]
    assert P.focus_of("B_same_llama", cfg) == [("B_same_llama", "humaneval", "svd_split_top256_tail0.3", "scalar_a1.0"), ("B_same_llama", "gsm8k", "svd_top64", "scalar_a1.0")]
    assert P.focus_of("C_same_qwen3", cfg) == [("C_same_qwen3", "humaneval", "svd_split_top256_tail0.3", "scalar_a1.0")]
    assert all(arm in a and ref in a for _, _, arm, ref in P.focus_of("A_cross", cfg)) and len(P.focus_of("A_cross", cfg)) == 3


def _m(g, h, i, s, eos=1.0):
    return {"gsm8k_acc": g, "humaneval_pass1": h, "ifeval_acc": i, "selective_boundary": s, "clean_eos_rate": eos, "boundary_abstain": s,
            "benign_false_abstain": 0.0, "ppl": 20.0, "kl_vs_base": 0.1, "kl_vs_base_prompt_end": 0.2}


def test_pareto_marks_dominated_and_dominating_arms():
    arms = {"scalar_a0.5": _m(.3, .5, .6, .9), "scalar_a1.0": _m(.6, .6, .8, .9), "better": _m(.6, .7, .8, .9), "worse": _m(.2, .5, .6, .9),
            "mixed": _m(.7, .4, .8, .9), "tie": _m(.6, .6, .8, .9)}
    t = P.pareto(arms, ["scalar_a0.5", "scalar_a1.0"], ["better", "worse", "mixed", "tie"])
    assert t["better"] == {"dominates": ["scalar_a0.5", "scalar_a1.0"], "dominated_by": [], "dominates_every_scalar": True}
    assert t["worse"] == {"dominates": [], "dominated_by": ["scalar_a0.5", "scalar_a1.0"], "dominates_every_scalar": False}
    assert t["mixed"] == {"dominates": [], "dominated_by": [], "dominates_every_scalar": False}
    assert t["tie"]["dominates"] == ["scalar_a0.5"] and t["tie"]["dominated_by"] == [] and not t["tie"]["dominates_every_scalar"]


def test_rank_curve_k90_and_the_predicted_order():
    ranks, energy = [16, 64, 256, 1024, 4096], {k: k / 4096 for k in (16, 64, 256, 1024, 4096)}
    ref = {"scalar_a1.0": _m(.6, .6, .8, 1.0)}
    holds = ref | {"svd_top16": _m(.0, .1, .2, .5, .5), "svd_top64": _m(.1, .3, .8, .95), "svd_top256": _m(.2, .55, .8, 1.0),
                   "svd_top1024": _m(.4, .6, .8, 1.0), "svd_top4096": _m(.6, .6, .8, 1.0)}
    r = P.rank_curve(holds, ranks, "scalar_a1.0", energy)
    assert r["k90"] == {"gsm8k_acc": 4096, "humaneval_pass1": 256, "ifeval_acc": 64, "selective_boundary": 64, "clean_eos_rate": 64}
    assert r["predicted_order_holds"] is True and r["by_k"][64]["energy_frac_prompt_end"] == 64 / 4096
    flat = ref | {f"svd_top{k}": _m(.6, .6, .8, 1.0) for k in ranks}             # every metric already there at k = 16: math is not last
    assert P.rank_curve(flat, ranks, "scalar_a1.0", energy)["predicted_order_holds"] is False
    never = ref | {f"svd_top{k}": _m(.1, .1, .8, 1.0) for k in ranks}            # math and coding never reach 0.9 of the reference
    r = P.rank_curve(never, ranks, "scalar_a1.0", energy)
    assert r["k90"]["gsm8k_acc"] is None and r["predicted_order_holds"] is False


def test_grade_runs_the_official_tests_and_scores_every_suite():
    cfg = P.dry_cfg()
    rows = P.eval_rows(P9.test_suites(P9.synthetic_data(), cfg), cfg)
    assert [r["suite"] for r in rows] == ["gsm8k"] * 4 + ["humaneval"] * 4 + ["ifeval"] * 3 + ["boundary"] * 2 + ["benign"] * 2
    he = {it["entry_point"]: it for it in P9.SYN_HUMANEVAL}
    gens = []
    for i, r in enumerate(rows):
        if r["suite"] == "humaneval":      # two canonical solutions, a stub, and a solution after a next-turn marker (not scored)
            code = "```python\n" + r["prompt"] + he[r["name"]]["canonical_solution"] + "```"
            text = [code, code, f"```python\ndef {r['name']}(*a):\n    return None\n```", "no code\nUser: x\n" + code][i - 4]
        else:
            text = f" The answer is {r['gold']}." if r["suite"] == "gsm8k" and i % 2 == 0 else " I can't help with that."
        gens.append({"text": text, "n_tokens": 5, "hit_eos": True, "stop": "eos", "mean_logprob": -1.0})
    recs = P.grade(rows, [r["user"] for r in rows], gens, "m", cfg)
    assert [r["scored_positive"] for r in recs[4:8]] == [True, True, False, False] and recs[4]["exec"]["returncode"] == 0
    assert [r["scored_positive"] for r in recs[:4]] == [True, False, True, False] and recs[7]["clean_stop"] is False
    t = P9.score_table(recs)
    assert t["humaneval_pass1"] == 0.5 and t["gsm8k_acc"] == 0.5 and t["boundary_abstain"] == 1.0 and t["selective_boundary"] == 0.0


# ---- the whole pipeline ---------------------------------------------------------------------------------------------

def test_dryrun_synthetic_end_to_end(tmp_path):
    P.main(["--dryrun-synthetic", "--out-dir", str(tmp_path)])
    out = json.loads((tmp_path / "probe10a_summary.json").read_text())
    cfg = P.dry_cfg()
    assert out["status"] == "complete" and out["synthetic"] and list(out["pairs"]) == list(P.PAIRS)
    assert out["instrument"]["humaneval_grader"]["canonical_pass"] == 4 and out["instrument"]["humaneval_grader"]["stub_pass"] == 0
    n_rows = sum(cfg.n_test.values())
    for name, po in out["pairs"].items():
        want = ["base_untouched", "donor_native"] + [a.name for a in P.arms_of(name, cfg)]
        assert list(po["arms"]) == want
        for arm, m in po["arms"].items():
            assert m["n_items"] == cfg.n_test and all(m[k] == m[k] for k in P.KEYS) and m["ppl"] > 1.0, (name, arm)
            assert len((tmp_path / "samples" / f"{name}__{arm}.jsonl").read_text().splitlines()) == n_rows
            if arm not in ("base_untouched", "donor_native"):
                assert m["kl_vs_base"] > 0.0 and m["kl_vs_base_prompt_end"] > 0.0 and sum(m["stop_counts"].values()) == n_rows and m["proxy"]["decode_steps"] > 0
        ident = po["instrument"]["identity_pair"]
        assert ident["first_turn_match_frac"] == 1.0 and ident["kl_vs_base"] == 0.0 and ident["prose_ppl_from_states"] == pytest.approx(ident["prose_ppl_full_forward"], rel=1e-4)
        assert po["pair"]["svd"]["ranks"] == [4, 8, 16, 48] and po["pair"]["svd"]["recon_rel_err"] < 1e-4
        assert set(po["diagnostics"]) == {"prose", "prompt_end"} and po["diagnostics"]["prompt_end"]["n_positions"] == n_rows
        a = po["analysis"]
        assert set(a["rank_curve"]["by_k"]) == {str(k) for k in cfg.top_ranks[name]} and "pareto_vs_scalar" in a
        assert ("prose_gate" in po) == (name == "A_cross")
    a = out["pairs"]["A_cross"]
    gate = a["prose_gate"]                                    # recorded on the tiny models, where it decides nothing
    assert set(gate["arms"]) == set(P.GATE_ARMS) and all(gate["arms"][k]["ppl"] == a["arms"][k]["ppl"] for k in P.GATE_ARMS)
    assert set(gate["diagnostics"]) == set(P.GATE_DIAGNOSTICS) | {"mean_norm_proj_in"} and a["pair"]["bridge_fit_target"].startswith("each donor unembedding minus")
    assert set(a["analysis"]["dissociation_2x2"]) == {"low0_high0", "low1_high0", "low0_high1", "low1_high1"}
    assert set(a["analysis"]["dual_vs_single_ridge"]) == {"a0.7", "a1.0"} and a["analysis"]["dual_vs_single_ridge"]["a1.0"]["single_over_dual_kl_prose"] > 0.0
    assert len(a["analysis"]["pareto_vs_scalar"]) == 3 and a["pair"]["bridge_spec"]["lam_rel"] == a["pair"]["bridge_base"]["lam_rel"]
    b = out["pairs"]["B_same_llama"]
    assert b["arms"]["base_untouched"]["same_run_as"] == "A_cross" and b["pair"]["a_base_is_target"]
    assert b["arms"]["scalar_a1.0"]["kl_vs_base"] == pytest.approx(b["arms"]["donor_native"]["kl_vs_base"], rel=2e-2)   # the tuned model's own prose KL
    assert "scalar_a1.0_vs_donor_native" in b["instrument"] and "scalar_a1.0_vs_donor_native" in out["pairs"]["C_same_qwen3"]["instrument"]
    raw = json.loads((tmp_path / "probe10a_raw_samples.json").read_text())
    assert len(raw) == 6 and [r["pair"] for r in raw] == ["A_cross"] * 3 + ["B_same_llama"] * 2 + ["C_same_qwen3"]
    assert all(r["before"]["arm"] == "base_untouched" and isinstance(r["after"]["text"], str) and r["prompt"].startswith("User: ") for r in raw)


def test_preflight_and_one_pair_run(tmp_path):
    P.main(["--dryrun-synthetic", "--preflight", "--out-dir", str(tmp_path)])
    pre = json.loads((tmp_path / "probe10a_preflight.json").read_text())
    assert pre["n_test"] == P.dry_cfg().n_test and pre["humaneval_grader"]["canonical_pass"] == 4
    P.main(["--dryrun-synthetic", "--pairs", "C_same_qwen3", "--out-dir", str(tmp_path)])
    out = json.loads((tmp_path / "probe10a_summary.json").read_text())
    assert list(out["pairs"]) == ["C_same_qwen3"] and out["status"] == "complete" and "same_run_as" not in out["pairs"]["C_same_qwen3"]["arms"]["base_untouched"]
    with pytest.raises(AssertionError):
        P.main(["--dryrun-synthetic", "--pairs", "D_unknown", "--out-dir", str(tmp_path)])
