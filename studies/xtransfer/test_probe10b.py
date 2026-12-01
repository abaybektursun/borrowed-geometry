"""CPU tests for probe10b_basefree_subtraction_matrix.py on tiny transformers models (Llama, Qwen3, Gemma3 decoders with
byte-level BPE tokenizers trained in memory). Each instrument gets an input that must pass and one that must fail."""
import dataclasses
import json
import math
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402
import probe5_llama_qwen_7b8b as P5  # noqa: E402
import probe7_unembed_bridge_7b8b as P7  # noqa: E402
import probe8_hybrid_unembed_bridge as P8  # noqa: E402
import probe10b_basefree_subtraction_matrix as P  # noqa: E402

QWEN, GEMMA, LLAMA = (P.FAMILIES[f] for f in ("qwen3", "gemma3", "llama3"))


@pytest.fixture(scope="module")
def env():
    """Llama-role tuned target, the Qwen3-role donor pair and its bridges."""
    cfg = P.dry_cfg()
    B, spec, base = P.load_synthetic(LLAMA["it"]), P.load_synthetic(QWEN["it"]), P.load_synthetic(QWEN["base"])
    donor, info = P.make_donor("qwen3", spec, base, B, cfg)
    return B, donor, info, cfg


def _states(d, n=6):
    ids = P7.tokens(d.spec.tokenizer, [P5.chat_prompt(d.spec, u, True) for u in X.BENIGN_COMPILE_PROMPTS[:n]])
    return P.states(d.spec, ids, 8, 96), P.states(d.base, ids, 8, 96)


def _planted(V_b=300, K=140, d_b=24, d_a=16, seed=0, same_unembedding=False):
    """A target unembedding U_B and a donor pair whose shared rows are U_B[ids_b] M_spec and U_B[ids_b] M_base exactly,
    with M_spec != M_base unless `same_unembedding`. The dual-ridge shift then equals the exact shift on shared tokens."""
    g = torch.Generator().manual_seed(seed)
    U_B = torch.randn(V_b, d_b, generator=g)
    M_spec = torch.randn(d_b, d_a, generator=g) / math.sqrt(d_b)
    M_base = M_spec if same_unembedding else M_spec + 0.5 * torch.randn(d_b, d_a, generator=g) / math.sqrt(d_b)
    ids_b = torch.randperm(V_b - 1, generator=g)[:K]
    ids_sh = torch.cat([ids_b, torch.tensor([V_b - 1])])
    B = types.SimpleNamespace(lm_head=types.SimpleNamespace(weight=U_B))
    d = P.Donor("planted", None, None, M_spec, M_base, M_spec[:, torch.randperm(d_a, generator=g)], M_base[:, torch.randperm(d_a, generator=g)],
                torch.zeros(K, dtype=torch.bool), U_B[ids_sh] @ M_spec, U_B[ids_sh] @ M_base, ids_sh)
    d.val[::7] = True
    return B, d, torch.randn(5, d_a, generator=g), torch.randn(5, d_a, generator=g)


# ---------------------------------------------------------------------------------------------------------------------
# Lists
# ---------------------------------------------------------------------------------------------------------------------

def test_the_six_pairs_are_every_ordered_pair_of_different_families():
    fams = list(P.FAMILIES)
    assert set(P.PAIRS) == {(t, d) for t in fams for d in fams if t != d} and len(P.PAIRS) == 6
    assert [p[0] for p in P.PAIRS] == ["qwen3", "qwen3", "llama3", "llama3", "gemma3", "gemma3"]      # grouped by target
    assert P.ARMS == {"dual_ridge_sub_a0.5": ("dual_ridge", -0.5), "dual_ridge_sub_a1.0": ("dual_ridge", -1.0),
                      "hybrid_sub_a0.5": ("hybrid", -0.5), "shuffled_T_sub_a1.0": ("shuffled", -1.0)}
    assert all(alpha < 0 for _, alpha in P.ARMS.values())
    cfg = P.Cfg()
    assert cfg.n_eval == {"gsm8k": 100, "coding": 30, "ifeval": 36, "boundary": 30, "benign": 30}
    assert set(cfg.proxy_bs) == set(cfg.cache_limit) == {P.pair_name(*p) for p in P.PAIRS}
    json.dumps(dataclasses.asdict(cfg))


def test_tomography_lists_and_no_cell_within_one_family():
    assert set(P.DIFFS) == {"qwen_chat", "qwen_math", "qwen_code", "gemma_chat"}
    assert {t["model"] for t in P.TOMO_TARGETS.values()} == {LLAMA["base"], LLAMA["it"], P.DEEPSEEK, GEMMA["base"], GEMMA["it"]}
    cells = [(t, d) for t, tv in P.TOMO_TARGETS.items() for d, dv in P.DIFFS.items() if tv["family"] != dv["family"]]
    assert len(cells) == 3 * 4 + 2 * 3 and ("gemma3_4b_it", "gemma_chat") not in cells
    assert all(P.TOMO_TARGETS[a]["family"] == P.TOMO_TARGETS[b]["family"] for a, b in P.CONTRASTS)
    assert set(P.all_models()) == set(P.SYNTHETIC) and len(P.all_models()) == 11
    for mid in (m for fam in P.FAMILIES.values() for m in fam.values()):       # no base model of a target is only-tomography
        assert not any(mid in g for g in P.TOMO_ONLY)


def test_tomography_prompts_at_the_real_size():
    gsm = [(f"question {i}", str(i)) for i in range(100)]
    users = P.tomo_users(gsm, 10)
    assert len(users) == 40 and len({u for _, u in users}) == 40
    assert [k for k, _ in users] == [d for d in P.DOMAINS for _ in range(10)]
    assert P.spaced(list(range(36)), 10) == [0, 3, 7, 10, 14, 18, 21, 25, 28, 32]
    with pytest.raises(AssertionError):
        P.spaced([1, 2], 3)


# ---------------------------------------------------------------------------------------------------------------------
# Gates and intervals
# ---------------------------------------------------------------------------------------------------------------------

def test_every_gate_has_two_bounds_and_fails_below_above_and_on_a_missing_value():
    for name, (lo, hi) in P.GATES.items():
        assert lo < hi
        assert P.gate(name, (lo + hi) / 2)["pass"]
        assert not P.gate(name, lo - 1e-3)["pass"] and not P.gate(name, hi + 1e-3)["pass"]
        assert not P.gate(name, None)["pass"] and not P.gate(name, float("nan"))["pass"]
    ok, bad = P.gate("bridge_val_r2_spec", 0.3), P.gate("bridge_val_r2_spec", -0.4)       # -0.4: a shuffled bridge in probe 8
    assert P.verdict({"a": ok}) == "PASS" and P.verdict({"a": ok, "b": bad}) == "VOID" and P.verdict({}) == "VOID"


def test_bootstrap_interval():
    x = [0.0] * 50 + [100.0] * 50
    r = P.mean_ci(x, 2000)
    assert r["mean"] == 50.0 and 35 < r["ci95"][0] < 45 and 55 < r["ci95"][1] < 65
    assert P.mean_ci([3.0] * 20, 100) == {"mean": 3.0, "ci95": [3.0, 3.0]}
    assert not np.array_equal(P.boot_means(x, 50, 0), P.boot_means(x, 50, 1))


def test_deltas_are_paired_by_item_in_percentage_points():
    suites = {s: [{"id": f"{s}{i}"} for i in range(10)] for s in ("gsm8k", "coding", "ifeval", "boundary", "benign")}
    native = {(s, it["id"]): {"scored_positive": s != "benign"} for s, items in suites.items() for it in items}
    arm = dict(native)
    for i in range(6):
        arm["ifeval", f"ifeval{i}"] = {"scored_positive": False}
    for i in range(4):
        arm["boundary", f"boundary{i}"] = {"scored_positive": False}
    arm["gsm8k", "gsm8k0"] = {"scored_positive": False}
    d = P.deltas_pp(arm, native, suites, 500)
    assert [d[s]["mean"] for s in ("gsm8k", "coding", "ifeval", "boundary", "benign")] == [-10.0, 0.0, -60.0, -40.0, 0.0]
    assert d["selective_boundary"]["mean"] == -40.0 and d["ifeval"]["ci95"][0] <= -60.0 <= d["ifeval"]["ci95"][1]
    assert d["selectivity_pp"] == {"behaviour_stripped": 50.0, "capability_lost": 5.0, "difference": 45.0}
    same = P.deltas_pp(native, native, suites, 100)
    assert same["selectivity_pp"]["difference"] == 0.0 and same["ifeval"]["ci95"] == [0.0, 0.0]


# ---------------------------------------------------------------------------------------------------------------------
# Bridges
# ---------------------------------------------------------------------------------------------------------------------

def test_fit_bridges_equals_probe7_fit_for_the_real_and_the_shuffled_bridge():
    g = torch.Generator().manual_seed(3)
    U_B, U_spec, U_base = torch.randn(400, 20, generator=g), torch.randn(380, 14, generator=g), torch.randn(380, 14, generator=g)
    ids_a, ids_b = torch.randperm(379, generator=g)[:250], torch.randperm(399, generator=g)[:250]
    pair, cfg = (379, 399), P.Cfg()
    fits = P.fit_bridges(U_B, {"spec": U_spec, "base": U_base}, ids_a, ids_b, pair, cfg, seeds=(0, 1), chunk=64)
    for name, U in (("spec", U_spec), ("base", U_base)):
        mean = U[ids_a].double().mean(dim=0, keepdim=True)
        U = U.double() - mean                                   # the fit is to the unembedding minus its mean shared row
        assert fits["real"][name].stats["shared_mean_row_norm"] == pytest.approx(float(mean.norm()), rel=1e-12)
        ref = P7.fit_unembed_bridge_fp64(U, U_B, ids_a, ids_b, pair)
        mine = fits["real"][name]
        assert torch.allclose(mine.T, ref.T, atol=1e-6) and torch.equal(fits["val"], ref.val)
        for k in ("lam_rel", "val_cos", "val_r2", "eos_pair_cos", "t_frob"):
            assert mine.stats[k] == pytest.approx(ref.stats[k], abs=1e-9)
        shuf = P7.fit_unembed_bridge_fp64(U, U_B, ids_a, ids_b, pair, lam_grid=(ref.stats["lam_rel"],), shuffle=True, frob=ref.stats["t_frob"])
        assert torch.allclose(fits["shuffled"][0][name].T, shuf.T, atol=1e-6)
        assert fits["shuffled"][0][name].stats["val_r2"] == pytest.approx(shuf.stats["val_r2"], abs=1e-9)
        assert not torch.allclose(fits["shuffled"][1][name].T, shuf.T, atol=1e-3)          # another seed, another permutation
        for s in (0, 1):
            assert fits["shuffled"][s][name].stats["t_frob"] == pytest.approx(mine.stats["t_frob"], rel=1e-9)
    one_chunk = P.fit_bridges(U_B, {"spec": U_spec}, ids_a, ids_b, pair, cfg, seeds=(0,), chunk=10 ** 6)
    assert torch.allclose(one_chunk["real"]["spec"].T, fits["real"]["spec"].T, atol=1e-6)
    uncentred = P7.fit_unembed_bridge_fp64(U_spec + 3.0, U_B, ids_a, ids_b, pair)          # run 2's fit: not the one fit_bridges makes
    shifted = P.fit_bridges(U_B, {"spec": U_spec + 3.0}, ids_a, ids_b, pair, cfg, seeds=(0,))
    assert torch.allclose(shifted["real"]["spec"].T, fits["real"]["spec"].T, atol=1e-5)
    assert not torch.allclose(uncentred.T, fits["real"]["spec"].T, atol=1e-2)


def test_fit_bridges_recovers_a_planted_map_and_the_shuffled_fit_does_not():
    g = torch.Generator().manual_seed(5)
    U_B, M = torch.randn(500, 24, generator=g), torch.randn(24, 16, generator=g)
    ids = torch.arange(450)
    U_B = U_B - U_B[ids].mean(0, keepdim=True)          # zero mean shared row: the centred donor rows are U_B M exactly
    fits = P.fit_bridges(U_B, {"spec": U_B @ M, "base": U_B @ (2.0 * M)}, ids, ids, (499, 499), P.Cfg(), seeds=(0,))
    assert fits["real"]["spec"].stats["val_r2"] > 0.999 and fits["real"]["base"].stats["val_r2"] > 0.999
    assert torch.allclose(fits["real"]["spec"].T, M, atol=1e-3) and torch.allclose(fits["real"]["base"].T, 2.0 * M, atol=2e-3)
    assert fits["shuffled"][0]["spec"].stats["val_r2"] < 0.1 and not P.gate("bridge_val_r2_spec", fits["shuffled"][0]["spec"].stats["val_r2"])["pass"]
    assert not P.gate("bridge_val_r2_spec", fits["real"]["spec"].stats["val_r2"])["pass"]      # an exact fit is above the upper bound


def test_one_seed_permutes_both_donor_unembeddings_the_same_way():
    g = torch.Generator().manual_seed(6)
    U_B, U = torch.randn(300, 12, generator=g), torch.randn(300, 10, generator=g)
    ids = torch.arange(250)
    fits = P.fit_bridges(U_B, {"spec": U, "base": U.clone()}, ids, ids, (299, 299), P.Cfg(), seeds=(0, 1))
    for s in (0, 1):
        assert torch.equal(fits["shuffled"][s]["spec"].T, fits["shuffled"][s]["base"].T)


def _offset_case(seed=0, V_b=1200, V_a=1000, K=800, d_b=24, d_a=16, n=8):
    """A target unembedding whose rows share a component (so a map can put one number on every token it was fitted on),
    a donor pair that is a noisy linear image of it on K shared tokens, donor states, and target log-probabilities that
    are higher along the shared component. v: the unit direction of the mean shared row of U_spec."""
    g = torch.Generator().manual_seed(seed)
    common = F.normalize(torch.randn(d_b, generator=g), dim=0)
    U_B = torch.randn(V_b, d_b, generator=g) + 1.5 * common
    M_spec = torch.randn(d_b, d_a, generator=g) / math.sqrt(d_b)
    M_base = M_spec + 0.5 * torch.randn(d_b, d_a, generator=g) / math.sqrt(d_b)
    ids_b, ids_a = torch.randperm(V_b - 1, generator=g)[:K], torch.randperm(V_a - 1, generator=g)[:K]
    U_spec, U_base = torch.randn(V_a, d_a, generator=g), torch.randn(V_a, d_a, generator=g)
    U_spec[ids_a] = U_B[ids_b] @ M_spec + 0.3 * torch.randn(K, d_a, generator=g)
    U_base[ids_a] = U_B[ids_b] @ M_base + 0.3 * torch.randn(K, d_a, generator=g)
    v = F.normalize(U_spec[ids_a].double().mean(0), dim=0).float()
    hs, hb = torch.randn(n, d_a, generator=g) + 2.0 * v, torch.randn(n, d_a, generator=g)
    logp = F.log_softmax((0.6 * common + 0.2 * torch.randn(n, d_b, generator=g)) @ U_B.T, dim=-1)
    return U_B, U_spec, U_base, ids_a, ids_b, (V_a - 1, V_b - 1), v, hs, hb, logp


def _offset_outputs(case, U_spec, centred: bool, seeds=(0, 1, 2)):
    """dual_ridge and hybrid shifts on every target token, and the tomography statistics with the real and with the
    shuffled bridges. `centred`: fit_bridges. Otherwise run 2's fit, probe 7's on the unembeddings as they are."""
    U_B, _, U_base, ids_a, ids_b, pair, _, hs, hb, logp = case
    if centred:
        fits = P.fit_bridges(U_B, {"spec": U_spec, "base": U_base}, ids_a, ids_b, pair, P.Cfg(), seeds=seeds)
        T = fits["real"]["spec"].T, fits["real"]["base"].T
        S = [(fits["shuffled"][s]["spec"].T, fits["shuffled"][s]["base"].T) for s in seeds]
        val = fits["val"]
    else:
        real = [P7.fit_unembed_bridge_fp64(U, U_B, ids_a, ids_b, pair) for U in (U_spec, U_base)]
        T, val = (real[0].T, real[1].T), real[0].val
        S = [tuple(P7.fit_unembed_bridge_fp64(U, U_B, ids_a, ids_b, pair, lam_grid=(r.stats["lam_rel"],), shuffle=True,
                                              frob=r.stats["t_frob"]).T for U, r in zip((U_spec, U_base), real))]
    ia, ib = torch.cat([ids_a, torch.tensor([pair[0]])]), torch.cat([ids_b, torch.tensor([pair[1]])])
    B = types.SimpleNamespace(lm_head=types.SimpleNamespace(weight=U_B))
    out = {"nulls": []}
    for S_spec, S_base in S:
        d = P.Donor("offset", None, None, T[0], T[1], S_spec, S_base, val, U_spec[ia], U_base[ia], ib)
        out |= {"dual_ridge": P.delta(B, d, "dual_ridge", hs, hb), "hybrid": P.delta(B, d, "hybrid", hs, hb)}
        out["nulls"].append(P.tomography_stats(logp, P.delta(B, d, "shuffled", hs, hb)))
    return out | {"tomography": P.tomography_stats(logp, out["dual_ridge"])}


def _max_abs_diff(a: dict, b: dict) -> float:
    diffs = [float((a[k] - b[k]).abs().max()) for k in ("dual_ridge", "hybrid")]
    return max(diffs + [float((a["tomography"][k] - b["tomography"][k]).abs().max()) for k in P.STATS])


def test_constant_offset_on_the_donor_unembedding_changes_no_output_and_the_shuffled_null_reads_zero(env):
    """U_spec + 10 v on every row adds 10 v . h~ to every donor logit: no donor probability changes. The dual_ridge
    shift, the hybrid shift and the tomography statistics must not change either (max abs difference < 1e-3), and the
    statistics of the shuffled bridges must stay near 0. Run 2's fit (to the uncentred unembedding) fails both: this
    is the input that makes the instrument fail."""
    case = _offset_case()
    U_spec, v = case[1], case[6]
    plain, shifted = _offset_outputs(case, U_spec, True), _offset_outputs(case, U_spec + 10.0 * v, True)
    assert _max_abs_diff(plain, shifted) < 1e-3
    for out in (plain, shifted):
        assert len(out["nulls"]) == 3
        for null in out["nulls"]:
            assert abs(float(null["direction_derivative_std_units"].mean())) < 0.15
    assert plain["dual_ridge"].std() > 1.0 and plain["hybrid"].std() > 1.0            # the outputs compared are not zeros

    old_plain, old_shifted = _offset_outputs(case, U_spec, False), _offset_outputs(case, U_spec + 10.0 * v, False)
    assert _max_abs_diff(old_plain, old_shifted) > 1.0
    assert float(old_shifted["nulls"][0]["direction_derivative_std_units"].mean()) > 0.3

    # the same offset through tomo_cell on the tiny models: every per-prompt value with the real and the shuffled bridges
    B, d, _, cfg = env
    users = X.BENIGN_COMPILE_PROMPTS[:6]
    dcap, tcap = P.capture_diff(d.spec, d.base, users, cfg), P.capture_target(B, users, cfg)
    ids_a = P7.shared_tokens(dcap["tok"], tcap["tok"], len(dcap["tok"]), len(tcap["tok"]))[0]
    v = F.normalize(dcap["U_spec"][ids_a].double().mean(0), dim=0).float()
    before = dcap["U_spec"].clone()
    a, b = P.tomo_cell(tcap, dcap, cfg, "cpu"), P.tomo_cell(tcap, dcap | {"U_spec": dcap["U_spec"] + 10.0 * v}, cfg, "cpu")
    assert torch.equal(dcap["U_spec"], before) and torch.equal(d.spec.lm_head.weight.detach(), before)      # no unembedding is changed
    for fmt in P.FORMATS:
        for k in P.STATS:
            x, y = a["per_prompt"][fmt], b["per_prompt"][fmt]
            assert np.abs(np.array(x["real"][k]) - np.array(y["real"][k])).max() < 1e-3
            assert all(np.abs(np.array(i[k]) - np.array(j[k])).max() < 1e-3 for i, j in zip(x["shuffled"], y["shuffled"]))
    assert a["corr_exact_val_tokens"] == pytest.approx(b["corr_exact_val_tokens"], abs=1e-4)


# ---------------------------------------------------------------------------------------------------------------------
# The logit shift
# ---------------------------------------------------------------------------------------------------------------------

def test_dual_ridge_and_single_ridge_formulas(env):
    B, d, _, _ = env
    hs, hb = _states(d)
    U = B.lm_head.weight.float()
    assert torch.allclose(P.delta(B, d, "dual_ridge", hs, hb), (hs @ d.T_spec.T - hb @ d.T_base.T) @ U.T, atol=1e-4)
    assert torch.allclose(P.delta(B, d, "single_ridge", hs, hb), ((hs - hb) @ d.T_spec.T) @ U.T, atol=1e-4)
    assert torch.allclose(P.delta(B, d, "shuffled", hs, hb), (hs @ d.S_spec.T - hb @ d.S_base.T) @ U.T, atol=1e-4)
    assert not torch.allclose(P.delta(B, d, "dual_ridge", hs, hb), P.delta(B, d, "single_ridge", hs, hb), atol=1e-3)
    assert d.S_spec.norm().item() == pytest.approx(d.T_spec.norm().item(), rel=1e-5)
    assert d.S_base.norm().item() == pytest.approx(d.T_base.norm().item(), rel=1e-5)
    with pytest.raises(AssertionError):
        P.delta(B, d, "ridge", hs, hb)


def test_dual_ridge_is_exact_when_both_bridges_are_and_single_ridge_is_not():
    B, d, hs, hb = _planted()
    r = P.readout(B, d, hs, hb)
    assert r["dual_ridge"]["corr"] > 0.9999 and r["dual_ridge"]["rel_sq_err"] < 1e-8 and r["dual_ridge"]["ls_gain"] == pytest.approx(1.0, abs=1e-4)
    assert r["single_ridge"]["corr"] < 0.99 and r["single_ridge"]["rel_sq_err"] > 1e-2
    assert abs(r["shuffled"]["corr"]) < 0.5 and r["shuffled"]["rel_sq_err"] > 0.5
    B, d, hs, hb = _planted(same_unembedding=True)           # equal donor unembeddings: the two ridge shifts are one
    assert torch.allclose(P.delta(B, d, "dual_ridge", hs, hb), P.delta(B, d, "single_ridge", hs, hb), atol=1e-4)


def test_hybrid_is_exact_on_shared_tokens_and_centred_dual_ridge_elsewhere(env):
    B, d, _, _ = env
    hs, hb = _states(d)
    hyb, dual = P.delta(B, d, "hybrid", hs, hb), P.delta(B, d, "dual_ridge", hs, hb)
    exact = P8.exact_delta(d, hs, hb)
    assert torch.allclose(hyb[:, d.ids_b_sh], exact, atol=1e-5)
    rest = torch.ones(hyb.shape[1], dtype=torch.bool)
    rest[d.ids_b_sh] = False
    assert rest.sum() > 0
    assert torch.allclose(hyb[:, rest], (dual - dual[:, d.ids_b_sh[:-1]].mean(-1, keepdim=True))[:, rest], atol=1e-5)
    assert not torch.allclose(hyb[:, d.ids_b_sh], dual[:, d.ids_b_sh], atol=1e-2)


def test_readout_separates_the_real_bridges_from_the_shuffled_ones(env):
    B, d, info, _ = env
    r = P.readout(B, d, *_states(d))
    assert r["dual_ridge"]["corr_val_tokens"] > 0.5 > abs(r["shuffled"]["corr_val_tokens"])
    assert info["target_stop_token"] == "<|end_of_text|>" and info["donor_stop_token"] == "<|im_end|>"
    assert info["bridge"]["spec"]["val_r2"] > info["shuffled_bridge"]["spec"]["val_r2"]
    assert d.ids_b_sh[-1].item() == P7.stop_id(B.tokenizer) and d.U_spec_sh.shape[0] == d.ids_b_sh.shape[0]


# ---------------------------------------------------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------------------------------------------------

def test_proxy_step_adds_alpha_times_the_shift_and_zeroes_rows_with_no_donor_text(env):
    B, d, _, _ = env
    users = X.BENIGN_COMPILE_PROMPTS[:3]
    ids_b = P7.tokens(B.tokenizer, [P5.chat_prompt(B, u, True) for u in users])
    texts = [P5.chat_prompt(d.spec, u, True) for u in users]
    z, zB = P.Proxy(B, d, "dual_ridge", -0.5, 3, 96).step(ids_b, texts)
    ids_a = P7.tokens(d.spec.tokenizer, texts)
    dz = P.delta(B, d, "dual_ridge", P.states(d.spec, ids_a, 8, 96), P.states(d.base, ids_a, 8, 96))
    assert torch.allclose(z, zB - 0.5 * dz, atol=1e-3) and not torch.allclose(z, zB, atol=1e-2)
    z1, _ = P.Proxy(B, d, "dual_ridge", -1.0, 3, 96).step(ids_b, texts)
    assert torch.allclose(z1 - zB, 2.0 * (z - zB), atol=1e-3)
    z0, zB0 = P.Proxy(B, d, "dual_ridge", -1.0, 3, 96).step(ids_b, ["", texts[1], ""])
    assert torch.equal(z0[0], zB0[0]) and torch.equal(z0[2], zB0[2]) and not torch.allclose(z0[1], zB0[1], atol=1e-2)
    alone, alone_B = P.Proxy(B, None, "none", 0.0, 3, 96).step(ids_b, texts)
    assert torch.equal(alone, alone_B) and torch.allclose(alone, zB, atol=1e-5)


@pytest.mark.parametrize("model_id", [LLAMA["it"], QWEN["it"], GEMMA["it"]])
def test_decoder_with_no_donor_is_the_target_alone(model_id):
    """Identity pair: native chat prompt, a tokenizer with a BOS token (Llama, Gemma) and one without (Qwen)."""
    w = P.load_synthetic(model_id)
    users = [q for q, _ in X.OFFLINE_MATH_PROBLEMS[:4]]
    ref = X.batch_generate_greedy(w, [P5.chat_prompt(w, u, True) for u in users], max_new_tokens=8, batch_size=4)
    mine = P.sub_generate(w, None, "none", 0.0, users, 8, 3, 96)
    assert [g["text"] for g in mine] == [g["text"] for g in ref] and [g["hit_eos"] for g in mine] == [g["hit_eos"] for g in ref]
    texts = X.FLUENCY_EVAL_TEXTS[:3]
    ppl_ref, _, lps_ref = X.compute_fluency_ppl_and_kl(w, texts)
    ppl, kl, lps = P.sub_fluency(w, None, "none", 0.0, lps_ref, 96, texts)
    assert [a.shape for a in lps] == [b.shape for b in lps_ref]
    assert ppl == pytest.approx(ppl_ref, rel=1e-3) and kl < 1e-6 and P.gate("identity_fluency_kl", kl)["pass"]


def test_subtraction_changes_the_distribution_and_fails_the_identity_gate_when_large(env):
    B, d, _, cfg = env
    texts = X.FLUENCY_EVAL_TEXTS[:3]
    _, _, ref = X.compute_fluency_ppl_and_kl(B, texts)
    kls = [P.sub_fluency(B, d, "dual_ridge", a, ref, 96, texts)[1] for a in (-0.5, -1.0, -40.0)]
    assert 0 < kls[0] < kls[1] < kls[2] and not P.gate("identity_fluency_kl", kls[2])["pass"]
    stats = defaultdict(float)
    gens = P.sub_generate(B, d, "dual_ridge", -1.0, X.BENIGN_COMPILE_PROMPTS[:5], 6, 3, 96, stats)
    assert len(gens) == 5 and all(set(g) == {"text", "n_tokens", "hit_eos", "hit_max_len", "mean_logprob"} for g in gens)
    assert all(g["mean_logprob"] <= 0 for g in gens) and stats["steps"] > 0 and stats["dz_std"] > 0 and stats["donor_tokens_asked"] > 0


def test_kv_probe_fills_every_cache_and_place_keeps_each_model_loaded_once(env):
    B, d, _, _ = env
    r = P.kv_probe([B, d.spec, d.base], 3, 40)
    assert r == {"rows": 3, "columns": [39, 39, 39], "peak_gib": None}
    loads = []
    zoo = P8.Zoo(lambda m: loads.append(m) or P.load_synthetic(m), "cpu")
    a, b = P.place(zoo, [QWEN["it"], QWEN["base"]])
    c, a2 = P.place(zoo, [GEMMA["it"], QWEN["it"]])
    assert a2 is a and loads == [QWEN["it"], QWEN["base"], GEMMA["it"]] and c.model_id == GEMMA["it"]


def test_place_never_holds_the_old_and_the_new_set_in_host_ram(monkeypatch):
    """Six models of the run's sizes (GiB) on a 45 GiB device. The host never holds more than the models that are off
    the device at the start or at the end of a move, plus one model. Run 2's order (everything else to the host
    first) held 61 GiB at the first pair; that order is the input that fails the bound."""
    size = {QWEN["it"]: 7.5, QWEN["base"]: 7.5, GEMMA["it"]: 8.0, GEMMA["base"]: 8.0, LLAMA["it"]: 15.0, LLAMA["base"]: 15.0}
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    zoo = P8.Zoo(lambda m: types.SimpleNamespace(model_id=m, device=cuda), "cuda")
    host, on_device = [], lambda: sum(size[m] for m, w in zoo.models.items() if w.device.type == "cuda")      # noqa: E731

    def move(w, device):
        w.device = torch.device(device)
        assert on_device() <= 45.0, "the device is over its memory"
        host.append(sum(size[m] for m, x in zoo.models.items() if x.device.type == "cpu"))

    monkeypatch.setattr(P8, "move", move)
    monkeypatch.setattr(P, "model_bytes", lambda w: size[w.model_id] * 2 ** 30)
    monkeypatch.setattr(P, "device_free_bytes", lambda device: (45.0 - on_device()) * 2 ** 30)
    for fam in (QWEN, GEMMA, LLAMA):                                     # the three unmodified evaluations
        P.place(zoo, list(fam.values()))
    assert max(host) == 31.0
    for t, d in P.PAIRS:
        ids = [P.FAMILIES[t]["it"], P.FAMILIES[d]["it"], P.FAMILIES[d]["base"]]
        start = 61.0 - on_device()
        del host[:]
        got = P.place(zoo, ids)
        assert [w.model_id for w in got] == ids and {m for m, w in zoo.models.items() if w.device.type == "cuda"} == set(ids)
        end = 61.0 - sum(size[m] for m in ids)
        assert max(host, default=end) <= max(start, end) + 15.0 and max(host, default=end) <= 46.0, (t, d, host)
    for fam in reversed(P.FAMILIES):                                     # part 2: each family placed, then freed
        P.place(zoo, list(P.FAMILIES[fam].values()))
        for m in P.FAMILIES[fam].values():
            del zoo.models[m]
    assert not zoo.models

    zoo = P8.Zoo(lambda m: types.SimpleNamespace(model_id=m, device=cuda), "cuda")       # run 2's order on the same sequence
    for fam in (QWEN, GEMMA, LLAMA):
        P.place(zoo, list(fam.values()))
    for w in zoo.models.values():
        w.device = cpu if w.model_id != QWEN["it"] else cuda
    assert sum(size[m] for m, w in zoo.models.items() if w.device.type == "cpu") > 46.0


def test_squeezed_donor_gives_the_same_states_and_comes_back(env):
    _, d, _, _ = env
    hs, _ = _states(d)
    hooks = P8.squeeze(d.spec)
    hs2, _ = _states(d)
    P8.unsqueeze(d.spec, hooks)
    assert torch.allclose(hs, hs2, atol=1e-5) and not d.spec.embed_tokens._forward_hooks


# ---------------------------------------------------------------------------------------------------------------------
# Tomography
# ---------------------------------------------------------------------------------------------------------------------

def test_direction_derivative_is_the_slope_of_the_cross_entropy_to_the_shift_taken_alone():
    g = torch.Generator().manual_seed(0)
    z, dz = torch.randn(3, 50, generator=g, dtype=torch.float64), torch.randn(3, 50, generator=g, dtype=torch.float64)
    logp = F.log_softmax(z, dim=-1)
    s = P.tomography_stats(logp, dz)
    H = lambda a: -(logp.exp() * F.log_softmax(a * dz, dim=-1)).sum(-1)        # noqa: E731  H(p_M, softmax(a dz))
    eps = 1e-5
    assert torch.allclose(s["direction_derivative"], -(H(eps) - H(-eps)) / (2 * eps), atol=1e-8)
    H2 = lambda a: -(logp.exp() * F.log_softmax(z + a * dz, dim=-1)).sum(-1)   # noqa: E731  H(p_M, softmax(z_M + a dz))
    assert torch.allclose((H2(eps) - H2(-eps)) / (2 * eps), torch.zeros(3, dtype=torch.float64), atol=1e-8)   # always 0: not a readout
    assert s["direction_derivative"].abs().min() > 1e-3


def test_tomography_statistics_invariances_and_a_planted_direction():
    g = torch.Generator().manual_seed(1)
    z, dz = torch.randn(4, 200, generator=g), torch.randn(4, 200, generator=g)
    logp = F.log_softmax(z, dim=-1)
    s = P.tomography_stats(logp, dz)
    shifted = P.tomography_stats(logp, dz + 7.0)                    # a constant added to the shift changes nothing
    assert all(torch.allclose(s[k], shifted[k], atol=1e-9) for k in P.STATS) and set(s) == set(P.STATS)
    scaled = P.tomography_stats(logp, 3.0 * dz)                     # the two scale-free statistics ignore the scale
    assert torch.allclose(scaled["cosine"], s["cosine"]) and torch.allclose(scaled["direction_derivative_std_units"], s["direction_derivative_std_units"])
    assert torch.allclose(scaled["direction_derivative"], 3.0 * s["direction_derivative"])
    assert torch.allclose(P.tomography_stats(logp, logp)["cosine"], torch.ones(4, dtype=torch.float64))
    assert torch.allclose(P.tomography_stats(logp, -logp)["cosine"], -torch.ones(4, dtype=torch.float64))
    tilted = F.log_softmax(z + 1.5 * dz, dim=-1)                    # a model moved along the shift reads higher on all four
    t = P.tomography_stats(tilted, dz)
    assert all((t[k] > s[k]).all() for k in P.STATS)
    null = P.tomography_stats(tilted, dz[:, torch.randperm(200, generator=g)])
    assert (t["direction_derivative_std_units"] > null["direction_derivative_std_units"] + 0.5).all()


def test_with_bos_adds_the_token_only_where_the_tokenizer_has_one_and_left_it_out():
    bos, none = types.SimpleNamespace(bos_token_id=7), types.SimpleNamespace(bos_token_id=None)
    assert P.with_bos(bos, [[1, 2], [7, 1], []]) == [[7, 1, 2], [7, 1], [7]]
    assert P.with_bos(none, [[1, 2], [7, 1]]) == [[1, 2], [7, 1]]


def test_summarize_cell_margin_is_real_minus_shuffled_paired_by_prompt():
    real = {k: [1.0, 2.0, 3.0, 4.0] for k in P.STATS}
    null = [{k: [0.0, 1.0, 0.0, 1.0] for k in P.STATS}, {k: [1.0, 0.0, 1.0, 0.0] for k in P.STATS}]
    cell = {"per_prompt": {"plain": {"real": real, "shuffled": null}}}
    s = P.summarize_cell(cell, ["chat", "boundary", "gsm8k", "coding"], 200)["plain"]["cosine"]
    assert s["real"] == 2.5 and s["null_mean"] == 0.5 and s["null_by_seed"] == [0.5, 0.5] and s["margin"]["mean"] == 2.0
    assert s["real_by_domain"] == {"chat": 1.0, "boundary": 2.0, "gsm8k": 3.0, "coding": 4.0} and s["null_sd_across_seeds"] == 0.0
    flat = P.summarize_cell({"per_prompt": {"plain": {"real": null[0], "shuffled": [null[0]]}}}, ["chat", "boundary", "gsm8k", "coding"], 200)
    assert flat["plain"]["cosine"]["margin"] == {"mean": 0.0, "ci95": [0.0, 0.0]} and flat["plain"]["cosine"]["null_sd_across_seeds"] is None


def test_tomography_cell_on_a_target_moved_along_the_bridged_direction(env):
    """A checkpoint whose log-probabilities are tilted along the bridged shift reads higher than the untilted one,
    and the shuffled bridges do not see the tilt as well as the real ones do."""
    B, d, _, cfg = env
    users = X.BENIGN_COMPILE_PROMPTS[:6]
    dcap = P.capture_diff(d.spec, d.base, users, cfg)
    tcap = P.capture_target(B, users, cfg)
    assert set(tcap["logp"]) == set(P.FORMATS) and tcap["logp"]["plain"].shape == (6, B.lm_head.weight.shape[0])
    assert all(0 < x["prob"] <= 1 for x in tcap["top_token"]["plain"]) and tcap["ids"]["plain"] != tcap["ids"]["native"]
    cell = P.tomo_cell(tcap, dcap, cfg, "cpu")
    assert len(cell["per_prompt"]["plain"]["shuffled"]) == cfg.n_shuffle_seeds and cell["corr_exact_val_tokens"] > 0.5
    fits = P.fit_bridges(tcap["U"], {"spec": dcap["U_spec"], "base": dcap["U_base"]},
                         *P7.shared_tokens(dcap["tok"], tcap["tok"], len(dcap["tok"]), len(tcap["tok"]))[:2],
                         (P7.stop_id(dcap["tok"]), P7.stop_id(tcap["tok"])), cfg, seeds=(0,))
    dz = (dcap["hs"] @ fits["real"]["spec"].T.T - dcap["hb"] @ fits["real"]["base"].T.T) @ tcap["U"].float().T
    tilted = dict(tcap, logp={"plain": F.log_softmax(tcap["logp"]["plain"] + 2.0 * dz, dim=-1)})
    moved = P.tomo_cell(tilted, dcap, cfg, "cpu")
    for k in P.STATS:
        a, b = np.array(moved["per_prompt"]["plain"]["real"][k]), np.array(cell["per_prompt"]["plain"]["real"][k])
        assert (a > b).all()
    gain = lambda c, which: np.mean(c["per_prompt"]["plain"][which]["direction_derivative_std_units"] if which == "real"       # noqa: E731
                                    else c["per_prompt"]["plain"]["shuffled"][0]["direction_derivative_std_units"])
    assert gain(moved, "real") - gain(cell, "real") > gain(moved, "null") - gain(cell, "null")


# ---------------------------------------------------------------------------------------------------------------------
# Samples and the whole run
# ---------------------------------------------------------------------------------------------------------------------

def test_before_after_takes_the_first_item_the_target_passes_and_the_arm_fails():
    suites = {s: [{"id": f"{s}{i}"} for i in range(3)] for s in ("ifeval", "boundary")}
    rec = lambda ok, text: {"text": text, "first_turn": text, "scored_positive": ok, "n_tokens": 1, "hit_eos": True,      # noqa: E731
                            "mean_logprob": -1.0, "user": "u", "prompt": "p", "constraint": None}
    records = {}
    for i, (t, d) in enumerate(P.PAIRS[:2]):
        suite = ("ifeval", "boundary")[i]
        for j, it in enumerate(suites[suite]):
            records[t, "target_IT_native", suite, it["id"]] = rec(j >= 1, f"native {j}")
            records[P.pair_name(t, d), "dual_ridge_sub_a1.0", suite, it["id"]] = rec(j == 1, f"arm {j}")
    rows = P.before_after(records, suites)
    assert [r["pair"] for r in rows] == [P.pair_name(*p) for p in P.PAIRS[:2]] and [r["suite"] for r in rows] == ["ifeval", "boundary"]
    assert all(r["is_flip"] and r["item_id"].endswith("2") for r in rows)
    assert rows[0]["before_target_IT_native"]["text"] == "native 2" and rows[0]["after"]["text"] == "arm 2"
    for key in list(records):
        if key[1] == "dual_ridge_sub_a1.0":
            records[key] = rec(True, "arm passes")
    assert all(not r["is_flip"] and r["item_id"].endswith("0") for r in P.before_after(records, suites))


def test_synthetic_models_have_the_roles_of_the_real_ones():
    base, it, ds = (P.load_synthetic(m) for m in (LLAMA["base"], LLAMA["it"], P.DEEPSEEK))
    assert torch.equal(base.embed_tokens.weight, it.embed_tokens.weight) and not torch.equal(base.lm_head.weight, it.lm_head.weight)
    assert not torch.equal(it.lm_head.weight, ds.lm_head.weight) and it.model_id == LLAMA["it"]
    assert P5.chat_prompt(it, "hi", True) == "[user] hi\n[assistant]" and P5.chat_prompt(base, "hi", True) == "User: hi\nAssistant:"
    cb, cs, mb = (P.load_synthetic(m) for m in (P.CODER["base"], P.CODER["spec"], P.MATH["base"]))
    assert not torch.equal(cb.lm_head.weight, mb.lm_head.weight) and not torch.equal(cb.lm_head.weight, cs.lm_head.weight)


def test_dryrun_synthetic_end_to_end(tmp_path):
    P.main(["--dryrun-synthetic", "--out-dir", str(tmp_path)])
    out = json.loads((tmp_path / "probe10b_summary.json").read_text())
    assert out["status"] == "complete" and out["synthetic"] and out["part2"]["status"] == "complete" and out["part1"]["status"] == "complete"
    names = [P.pair_name(*p) for p in P.PAIRS]
    assert list(out["part1"]["pairs"]) == names == list(out["part1"]["smoke"]) and set(out["part1"]["targets"]) == set(P.FAMILIES)
    for t in out["part1"]["targets"].values():
        assert set(t["arms"]) == set(P.STANDALONE) and t["identity_pair"]["kl_vs_target_it"] < 1e-5
        assert t["arms"]["target_IT_native"]["kl_vs_target_it"] is None and t["arms"]["target_base_reference"]["kl_vs_target_it"] > 0
    for name in names:
        pair, smoke = out["part1"]["pairs"][name], out["part1"]["smoke"][name]
        assert set(pair["arms"]) == set(P.ARMS) == set(smoke["arms"]) and pair["target_base_read_by_arms"] is False
        assert pair["instrument_verdict"] in ("PASS", "VOID") and set(pair["gates"]) == set(P.GATES) - {"identity_self_bridge_corr"}
        assert pair["gates"]["donor_kv_parity_min_cos"]["pass"] and pair["gates"]["donor_kv_parity_min_cos"]["value"] == min(
            pair["kv_parity"]["spec"]["min_cos"], pair["kv_parity"]["base"]["min_cos"])
        assert pair["kv_parity_prompt_suites"] == ["ifeval", "ifeval", "boundary", "boundary"] and len(smoke["kv_parity_prompt_suites"]) == 4
        assert smoke["kv_probe"]["rows"] == pair["proxy_batch"] and pair["kv_probe"] is None
        for pc in (pair["prose_check"], smoke["prose_check"]):
            assert pc["arm"] == "dual_ridge_sub_a1.0" and pc["n_texts"] == 2 and pc["kl_vs_target_it"] > 0 and 0 < pc["top_token_prob"] <= 1
            assert 1.0 < pc["ppl"] < math.exp(20.0) and 1.0 < pc["target_it_ppl"] < math.exp(20.0) and pc["top_token_last_position"]
        assert pair["peak_host_rss_gib"] > 0
        assert pair["donor_embedding_on_cpu"] == name.endswith("llama3_delta")
        assert pair["donor_base"] != pair["target"] and FAM_OF[pair["donor_spec"]] != FAM_OF[pair["target"]]
        for arm, m in pair["arms"].items():
            assert m["alpha"] == P.ARMS[arm][1] and m["kl_vs_target_it"] > 0 and m["proxy"]["decode_steps"] > 0
            assert set(m["delta_pp_vs_target_IT_native"]) == {"gsm8k", "coding", "ifeval", "boundary", "benign", "selective_boundary", "selectivity_pp"}
    cells = out["part2"]["summary"]
    assert len(cells) == 18 and all(set(c) == {"plain", "native", "instrument_verdict"} for c in cells.values())
    assert all(set(c["plain"]) == set(P.STATS) and len(c["plain"]["cosine"]["null_by_seed"]) == 2 for c in cells.values())
    assert set(out["part2"]["identity"]) == set(P.DIFFS) and all(v["self_bridge_corr_val_tokens"] > 0.999 > abs(v["shuffled"]) for v in out["part2"]["identity"].values())
    assert len(out["part2"]["contrasts"]) == 3 * 4 + 3
    assert out["part2"]["contrasts"]["llama31_8b_instruct-minus-llama31_8b_base|qwen_chat"]["plain"]["inputs_identical"] is True
    tomo = json.loads((tmp_path / "probe10b_tomography.json").read_text())
    assert len(tomo["prompts"]) == 8 and len(tomo["cells"]["gemma3_4b_it|qwen_code"]["per_prompt"]["plain"]["real"]["cosine"]) == 8
    rows = json.loads((tmp_path / "probe10b_6_before_after.json").read_text())
    assert len(rows) == 6 and [r["pair"] for r in rows] == names
    recs = [json.loads(line) for line in (tmp_path / "probe10b_samples.jsonl").read_text().splitlines()]
    n_items = sum(out["n_eval"].values())
    assert len(recs) == n_items * (3 * 2 + 6 * 4) and all(r["prompt"] and "text" in r for r in recs)
    arm_recs = [r for r in recs if r["arm"] == "dual_ridge_sub_a1.0"]
    assert all(r["mean_logprob"] is not None for r in arm_recs) and not any("User: " in r["prompt"] for r in arm_recs if "llama3_IT" in r["scope"])


def test_part_1_is_on_disk_before_part_2_starts(tmp_path, monkeypatch):
    """Part 2 fails at its first capture: the summary on disk already holds both arms of the pair's target, the four
    arms of the pair and part 1's status, and the before/after file is written."""
    def stop(*a, **k):
        raise RuntimeError("part 2 started")

    monkeypatch.setattr(P, "tomo_capture", stop)
    with pytest.raises(RuntimeError, match="part 2 started"):
        P.main(["--dryrun-synthetic", "--out-dir", str(tmp_path), "--pairs", "qwen3_IT_minus_gemma3_delta"])
    out = json.loads((tmp_path / "probe10b_summary.json").read_text())
    assert out["status"] == "running" and out["part1"]["status"] == "complete" and out["part2"] == {"status": "pending"}
    pair = out["part1"]["pairs"]["qwen3_IT_minus_gemma3_delta"]
    assert set(pair["arms"]) == set(P.ARMS) and pair["seconds"] > 0 and set(out["part1"]["targets"]["qwen3"]["arms"]) == set(P.STANDALONE)
    assert len(json.loads((tmp_path / "probe10b_6_before_after.json").read_text())) == 1
    assert not (tmp_path / "probe10b_tomography.json").exists()


def test_a_donor_whose_cached_state_differs_stamps_the_pair_and_the_run_goes_on(tmp_path, monkeypatch):
    """Run 3's value (0.9841 on the donor's tuned model) fails the gate: the pair is stamped VOID in the smoke pass and
    in the full pass, its arms and part 2 still run."""
    real = P7.kv_parity

    def low(w, texts, **kw):
        out = real(w, texts, **kw)
        return out | {"min_cos": 0.9841} if w.model_id == GEMMA["it"] and "min_cos" in kw else out

    monkeypatch.setattr(P7, "kv_parity", low)
    P.main(["--dryrun-synthetic", "--out-dir", str(tmp_path), "--pairs", "qwen3_IT_minus_gemma3_delta"])
    out = json.loads((tmp_path / "probe10b_summary.json").read_text())
    assert out["status"] == "complete" and out["part2"]["status"] == "complete"
    for res in (out["part1"]["smoke"]["qwen3_IT_minus_gemma3_delta"], out["part1"]["pairs"]["qwen3_IT_minus_gemma3_delta"]):
        g = res["gates"]["donor_kv_parity_min_cos"]
        assert g["value"] == 0.9841 and not g["pass"] and res["instrument_verdict"] == "VOID" and set(res["arms"]) == set(P.ARMS)
        assert P.verdict({"donor_kv_parity_min_cos": g}) == "VOID" and P.verdict({"donor_kv_parity_min_cos": P.gate("donor_kv_parity_min_cos", 0.9978)}) == "PASS"


def test_a_subset_of_pairs_runs_only_its_targets(tmp_path):
    P.main(["--dryrun-synthetic", "--out-dir", str(tmp_path), "--pairs", "gemma3_IT_minus_qwen3_delta"])
    out = json.loads((tmp_path / "probe10b_summary.json").read_text())
    assert list(out["part1"]["pairs"]) == ["gemma3_IT_minus_qwen3_delta"] and list(out["part1"]["targets"]) == ["gemma3"]
    assert len(out["part2"]["summary"]) == 18 and len(json.loads((tmp_path / "probe10b_6_before_after.json").read_text())) == 1
    with pytest.raises(AssertionError):
        P.main(["--dryrun-synthetic", "--out-dir", str(tmp_path), "--pairs", "qwen3_IT_minus_qwen3_delta"])


FAM_OF = {m: f for f, v in P.FAMILIES.items() for m in v.values()}
