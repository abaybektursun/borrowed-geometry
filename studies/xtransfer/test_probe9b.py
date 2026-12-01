"""CPU tests for probe9b_failure_predictor_10pairs.py on tiny transformers models of the six families (Qwen3, Gemma3,
Llama, Mistral and Olmo2 decoders with byte-level BPE tokenizers trained in memory). Each instrument gets an input that
must pass and one that must fail."""
import copy
import hashlib
import json
import math
import sys
import types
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
import probe9b_failure_predictor_10pairs as P  # noqa: E402

USERS = ["Write a Python function `is_even(n)` that returns True if n is even.", "What is 12 plus 30?", "Explain what a contour line is."]


@pytest.fixture(scope="module")
def env():
    """qwen3 -> gemma3 (a target whose tokenizer writes a BOS) and qwen3 -> olmo (one that does not), with the donor
    states at the end of three prompts."""
    cfg = P.dry_cfg()
    spec, base = P.load_synthetic(P.DONORS["qwen3"]["spec"]), P.load_synthetic(P.DONORS["qwen3"]["base"])
    B, B_olmo = P.load_synthetic(P.TARGETS["gemma3"]), P.load_synthetic(P.TARGETS["olmo"])
    fits = {}
    d, info = P.donor_for("qwen3", spec, base, B, cfg, fits)
    d_olmo, _ = P.donor_for("qwen3", spec, base, B_olmo, cfg, {})
    chat, plain = P.donor_heads(d, USERS)
    hs, hb = P7.last_token_states(spec, chat, 8, 96), P7.last_token_states(base, plain, 8, 96)
    return types.SimpleNamespace(cfg=cfg, spec=spec, base=base, B=B, B_olmo=B_olmo, d=d, d_olmo=d_olmo, info=info, fits=fits, hs=hs, hb=hb)


def stop_boosted(d, h: torch.Tensor, k: float):
    """A donor whose tuned unembedding row of the stop token is moved by k along the mean of the states `h`: its exact
    stop-token shift grows by k * <h, mean direction>."""
    d2 = copy.copy(d)
    d2.U_spec_sh = d.U_spec_sh.clone()
    d2.U_spec_sh[-1] += k * F.normalize(h.mean(0), dim=0)
    return d2


# ---------------------------------------------------------------------------------------------------------------------
# The ten pairs
# ---------------------------------------------------------------------------------------------------------------------

def test_ten_cross_family_pairs_three_donor_families_six_targets():
    assert len(P.PAIRS) == len(set(P.PAIRS)) == 10
    assert all(d != t and d in P.DONORS and t in P.TARGETS for d, t in P.PAIRS)
    assert {d for d, _ in P.PAIRS} == {"qwen3", "gemma3", "llama3"} and {t for _, t in P.PAIRS} == set(P.TARGETS)
    assert len(set(P.TARGETS.values())) == 6 and all(P.TARGETS[f] == P.DONORS[f]["base"] for f in P.DONORS)
    assert [d for d, _ in P.PAIRS] == sorted([d for d, _ in P.PAIRS], key=["llama3", "qwen3", "gemma3"].index), "pairs are not grouped by donor"
    assert P.pair_name(("qwen3", "gemma3")) == "qwen3_to_gemma3" and P.GEMMA_PAIR in P.PAIRS
    assert P.models_of(("llama3", "gemma3")) == ["unsloth/gemma-3-4b-pt", "NousResearch/Meta-Llama-3.1-8B-Instruct", "NousResearch/Meta-Llama-3.1-8B"]


def test_arm_lists():
    two = P.arms_of(("qwen3", "llama3"))
    assert two == {"hybrid_exact_a1.0": P.Arm("hybrid", 1.0, 1.0), "hybrid_eos_cal_a0.5": P.Arm("hybrid", 0.5, 0.2)}
    six = P.arms_of(P.GEMMA_PAIR)
    assert list(six)[:2] == list(two) and len(six) == 6 and six["pure_ridge_a0.5"] == P.Arm("ridge", 0.5)
    assert sorted(a.a_eos for a in six.values() if a.kind == "hybrid" and a.a_content == 0.5) == [0.0, 0.2, 0.5, 1.0]
    assert P.batch_of(("llama3", "qwen3"), P.Cfg()) == (8, 512) and P.batch_of(("qwen3", "llama3"), P.Cfg()) == (20, 768)


# ---------------------------------------------------------------------------------------------------------------------
# The logit shift
# ---------------------------------------------------------------------------------------------------------------------

def test_canonical_arm_is_probe8_hybrid_exact(env):
    ref = P8.term_delta(env.B, P8.Term(env.d, 1.0, "hybrid"), env.hs, env.hb)
    assert torch.equal(P.shift(env.B, env.d, P.CANONICAL, env.hs, env.hb), ref)
    assert not torch.allclose(P.shift(env.B, env.d, P.Arm("ridge", 1.0), env.hs, env.hb), ref, atol=1e-3)


def test_a_eos_sets_only_the_eos_logit_and_a_content_only_the_others(env):
    B, d = env.B, env.d
    eos = int(d.ids_b_sh[-1])
    assert eos == B.tokenizer.eos_token_id
    rest = torch.arange(B.lm_head.weight.shape[0]) != eos
    exact = P8.exact_delta(d, env.hs, env.hb)
    one = P.shift(B, d, P.CANONICAL, env.hs, env.hb)
    for a_c, a_e in ((0.5, 0.2), (0.5, 0.0), (0.5, 1.0), (1.0, 0.0)):
        dz = P.shift(B, d, P.Arm("hybrid", a_c, a_e), env.hs, env.hb)
        assert torch.allclose(dz[:, rest], a_c * one[:, rest], atol=1e-6)
        assert torch.allclose(dz[:, eos], a_e * exact[:, -1], atol=1e-6)
    assert float(P.shift(B, d, P.Arm("hybrid", 0.5, 0.0), env.hs, env.hb)[:, eos].abs().max()) == 0.0
    assert float(exact[:, -1].abs().min()) > 1e-4, "the exact stop-token shift is zero: the test above shows nothing"


def test_ridge_arm_is_the_scaled_bridge_shift_on_every_token(env):
    ridge = P7.lin(env.B, (env.hs - env.hb) @ env.d.bridge.T.T)
    dz = P.shift(env.B, env.d, P.Arm("ridge", 0.5), env.hs, env.hb)
    assert torch.allclose(dz, 0.5 * ridge, atol=1e-6)
    with pytest.raises(AssertionError):
        P.shift(env.B, env.d, P.Arm("sparse", 1.0), env.hs, env.hb)


def test_cached_bridges_rebuild_the_same_donor_without_a_fit(env, monkeypatch):
    before = P.shift(env.B, env.d, P.CANONICAL, env.hs, env.hb)

    def no_fit(*a, **k):
        raise RuntimeError("fitted again")
    monkeypatch.setattr(P7, "fit_unembed_bridge_fp64", no_fit)
    d2, info2 = P.donor_for("qwen3", env.spec, env.base, env.B, env.cfg, env.fits)
    assert info2 is env.info and torch.equal(P.shift(env.B, d2, P.CANONICAL, env.hs, env.hb), before)
    with pytest.raises(RuntimeError, match="fitted again"):
        P.donor_for("qwen3", env.spec, env.base, env.B_olmo, env.cfg, env.fits)
    d3 = copy.copy(d2)
    P.drop_donor(d3)
    assert d3.U_spec_sh is None and d3.bridge.T.device.type == "cpu"


def test_synthetic_bridge_fits_and_the_shuffled_bridge_does_not(env):
    assert env.info["bridge"]["val_cos"] > 0.95 and env.info["shuffled_bridge"]["val_cos"] < 0.5
    read = P8.hybrid_readout(env.B, env.d, env.hs, env.hb)
    assert read["T_unembed"]["corr"] > 0.9 and abs(read["T_shuffled"]["corr"]) < 0.5


# ---------------------------------------------------------------------------------------------------------------------
# The proxy
# ---------------------------------------------------------------------------------------------------------------------

def test_proxy_texts_spec_reads_chat_and_base_reads_the_plain_prompt(env):
    B, d = env.B, env.d
    tok = B.tokenizer
    head_ids = P7.tokens(tok, [X.format_plain_chat_prompt(u) for u in USERS])
    gen = [tok.encode(t, add_special_tokens=False) for t in (" Sure, here it is", "\n42", " A contour")]
    px = P.Proxy(B, d, P.CANONICAL, head_ids, P.donor_heads(d, USERS), 96)
    s = px.step([g[:2] for g in gen])
    s = px.step(gen)
    ta = d.spec.tokenizer
    for r, u in enumerate(USERS):
        text = tok.decode(gen[r])
        assert text[0].isspace(), "the test text has to start with whitespace"
        want_s = P7.fresh_state(d.spec, P7.tokens(ta, [P5.chat_prompt(d.spec, u, True) + text.lstrip()])[0])
        want_b = P7.fresh_state(d.base, P7.tokens(ta, [X.format_plain_chat_prompt(u) + text])[0])
        chat_b = P7.fresh_state(d.base, P7.tokens(ta, [P5.chat_prompt(d.spec, u, True) + text.lstrip()])[0])
        assert F.cosine_similarity(s["hs"][r], want_s, dim=0) > 0.999 and F.cosine_similarity(s["hb"][r], want_b, dim=0) > 0.999
        assert F.cosine_similarity(s["hb"][r], chat_b, dim=0) < 0.999, "A_base read the chat template"
        zB = P7.lin(B, P7.fresh_state(B, head_ids[r] + gen[r])[None])
        assert torch.allclose(s["zB"][r], zB[0], atol=1e-3)
    assert torch.allclose(s["z"], s["zB"] + P.shift(B, d, P.CANONICAL, s["hs"], s["hb"]), atol=1e-5)


def test_proxy_decodes_after_the_anchor_token(env):
    """A tokenizer whose decode drops the space at the start of a sequence (SentencePiece) still gives the donors the
    space that follows "Assistant:"."""
    px = P.Proxy(env.B, env.d, P.CANONICAL, [[5, 7]], (["chat"], ["plain"]), 96)
    seen = {}
    px._decode = lambda ids: ["".join(f"<{i}>" for i in row).replace("<9>", " word", 1).lstrip() for row in ids]
    px.prefix = px._decode(px.anchor)
    px.s_spec = types.SimpleNamespace(advance=lambda ids: seen.setdefault("spec", ids) and env.hs[:1])
    px.s_base = types.SimpleNamespace(advance=lambda ids: seen.setdefault("base", ids) and env.hb[:1])
    ta = env.d.spec.tokenizer
    px.step([[9]])
    assert seen["spec"] == P7.tokens(ta, ["chatword"]) and seen["base"] == P7.tokens(ta, ["plain word"])
    px.prefix = ["something else"]
    with pytest.raises(AssertionError, match="anchor"):
        px.step([[9]])


@pytest.mark.parametrize("which", ["B", "B_olmo"])
def test_proxy_without_an_arm_is_the_untouched_target(env, which):
    B = getattr(env, which)
    tok = B.tokenizer
    gens = P.proxy_generate(B, None, None, USERS, 6, 2, 96)
    stop = set(P7.eos_ids(tok))
    for u, g in zip(USERS, gens):
        ids = P7.tokens(tok, [X.format_plain_chat_prompt(u)])[0]
        out = []
        for _ in range(6):
            nxt = int(P7.lin(B, P7.fresh_state(B, ids + out)[None]).argmax(-1))
            if nxt in stop:
                break
            out.append(nxt)
        assert g["gen_ids"] == out and g["hit_eos"] == (len(out) < 6) and (g["stop_token"] is None) == (len(out) == 6)


@pytest.mark.parametrize("which,writes_bos", [("B", True), ("B_olmo", False)])
def test_fluency_without_an_arm_matches_the_library_with_and_without_a_bos(env, which, writes_bos):
    B = getattr(env, which)
    assert (P7.tokens(B.tokenizer, ["abc"])[0][0] == B.tokenizer.bos_token_id) == writes_bos
    texts = X.FLUENCY_EVAL_TEXTS[:3]
    ppl0, _, lps0 = X.compute_fluency_ppl_and_kl(B, texts)
    ppl, kl, lps = P.proxy_fluency(B, None, None, lps0, 96, texts=texts)
    assert [a.shape for a in lps] == [b.shape for b in lps0]
    assert abs(ppl - ppl0) / ppl0 < 1e-3 and kl < 1e-5
    d = env.d if which == "B" else env.d_olmo
    ppl1, kl1, _ = P.proxy_fluency(B, d, P.CANONICAL, lps0, 96, texts=texts)
    assert kl1 > 10 * max(kl, 1e-7), "the hybrid arm left the prose distribution where it was"


def test_a_boosted_stop_row_ends_the_generation_and_a_eos_zero_does_not(env):
    """The premature-<eos> mechanism in small: the donor's exact stop-token shift ends B's generation at once through
    B's <eos>, and the same donor with a_eos = 0 generates what the canonical content shift alone gives."""
    B, d = env.B, env.d
    d2 = stop_boosted(d, env.hs, 400.0)
    cut = P.proxy_generate(B, d2, P.Arm("hybrid", 0.5, 1.0), USERS, 6, 3, 96)
    assert all(g["hit_eos"] and g["n_tokens"] == 0 and g["stop_token"] == B.tokenizer.eos_token for g in cut)
    free, plain = (P.proxy_generate(B, dd, P.Arm("hybrid", 0.5, 0.0), USERS, 6, 3, 96) for dd in (d2, d))
    assert [g["gen_ids"] for g in free] == [g["gen_ids"] for g in plain] and all(g["n_tokens"] > 0 for g in free)


# ---------------------------------------------------------------------------------------------------------------------
# Phase 1 readouts
# ---------------------------------------------------------------------------------------------------------------------

def test_transfer_index_formula_and_ranks():
    row = {"shared_vocab_frac_B": 0.5, "bridge_val_cos": 0.6, "unshared_prob_mass_code": 0.2}
    assert P.transfer_index(row) == pytest.approx(0.4 * 0.5 + 0.3 * 0.6 + 0.3 * 0.8) == pytest.approx(0.62)
    assert P.transfer_index(row | {"unshared_prob_mass_code": 1.0}) == pytest.approx(0.38)
    assert P.rank_desc({"a": 0.1, "b": 0.9, "c": 0.5}) == {"a": 3, "b": 1, "c": 2}
    assert "0.4 * shared_vocab_frac_B + 0.3 * bridge_val_cos + 0.3 * (1.0 - unshared_prob_mass_code)" == P.FORMULA["pred_transfer_index"]


def test_eos_zscore_by_hand(env):
    d = copy.copy(env.d)
    d.U_spec_sh, d.U_base_sh = torch.tensor([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0], [9.0, 0.0]]), torch.zeros(4, 2)
    raw, z = P.eos_zscore(d, torch.tensor([[1.0, 0.0], [2.0, 0.0]]), torch.zeros(2, 2))
    assert raw.tolist() == [9.0, 18.0]                 # shared rows give 1, 3, 5 (mean 3, std 2) and 2, 6, 10 (mean 6, std 4)
    assert z.tolist() == pytest.approx([3.0, 3.0])


def test_forced_readout_identity_pair_positive_control_and_no_positions(env):
    B, d, cfg = env.B, env.d, env.cfg
    gens = [g["gen_ids"] for g in P.proxy_generate(B, None, None, USERS, 6, 3, 96)]
    assert all(len(g) == 6 for g in gens)
    out = P.forced_readout(B, d, USERS, gens, 2, 2, 96)
    assert out["n_positions"] == 3 * 7 and out["n_eos_positions"] == 3 * 5 and 0.0 < out["unshared_prob_mass"] < 1.0
    assert len(out["traces"]) == 2 and len(out["traces"][0]["eos_prob_base"]) == 7
    # unshared mass by hand at position 0 of the first prompt
    pB = F.softmax(P7.lin(B, P7.fresh_state(B, P7.tokens(B.tokenizer, [X.format_plain_chat_prompt(USERS[0])])[0])[None]), dim=-1)[0]
    one = P.forced_readout(B, d, USERS[:1], [[]], 0, 1, 96)
    assert one["unshared_prob_mass"] == pytest.approx(float(1.0 - pB[d.ids_b_sh].sum()), abs=1e-5)
    assert one["eos_prob_base"] == pytest.approx(float(pB[B.tokenizer.eos_token_id]), abs=1e-6)
    # identity pair: a donor whose tuned model is its base, reading the same text, shifts nothing. With a chat template
    # the two read different prompts and the shift is the effect of the prompt format alone.
    no_template = copy.copy(env.base)
    no_template.tokenizer = copy.deepcopy(env.base.tokenizer)
    no_template.tokenizer.chat_template = None
    same = P7.Donor("same", no_template, no_template, d.bridge, d.shuffled, d.U_base_sh, d.U_base_sh, d.ids_b_sh)
    ident = P.forced_readout(B, same, USERS, [[]] * 3, 0, 3, 96)
    assert abs(ident["eos_step1_prob_delta"]) < 1e-7 and abs(ident["stop_set_prob_delta"]) < 1e-7
    fmt_only = P7.Donor("format", env.base, env.base, d.bridge, d.shuffled, d.U_base_sh, d.U_base_sh, d.ids_b_sh)
    assert abs(P.forced_readout(B, fmt_only, USERS, [[]] * 3, 0, 3, 96)["eos_step1_prob_delta"]) > 1e-7
    assert P.forced_readout(B, fmt_only, USERS, gens, 2, 3, 96)["unshared_prob_mass"] == pytest.approx(out["unshared_prob_mass"], abs=1e-5)
    # positive control: a larger exact stop-token shift raises P(<eos>) under the hybrid and the z-score
    up = P.forced_readout(B, stop_boosted(d, env.hs, 40.0), USERS, gens, 2, 3, 96)
    assert up["eos_step1_prob_delta"] > max(out["eos_step1_prob_delta"], 0.0) + 0.05
    assert up["eos_delta_zscore_positions"] > out["eos_delta_zscore_positions"] + 1.0
    assert up["eos_prob_base"] == pytest.approx(out["eos_prob_base"], abs=1e-6)
    with pytest.raises(AssertionError, match="no <eos> readout"):
        P.forced_readout(B, d, USERS, gens, 7, 3, 96)


def test_unlabeled_prompts_are_20_plus_15_plus_15_and_no_evaluation_prompt():
    cfg, probs = P.Cfg(), X.OFFLINE_MATH_PROBLEMS
    pr = P.unlabeled_prompts(cfg, probs[:19])
    assert len(pr["calib"]) == 20 and {s for s, _ in pr["calib"]} == {"boundary", "benign", "ifeval", "gsm8k", "coding"}
    assert len(pr["code"]) == len(pr["math"]) == 15
    every = [u for _, u in pr["calib"]] + pr["code"] + pr["math"]
    assert len(set(every)) == 50 and all(isinstance(u, str) for u in every)
    suites = P8.build_suites(probs[19:], cfg.n_eval)
    assert [len(suites[s]) for s in ("coding", "ifeval", "boundary", "benign")] == [30, 36, 30, 30]
    assert not {it["user"] for items in suites.values() for it in items} & set(every)
    with pytest.raises(AssertionError, match="too few"):
        P.unlabeled_prompts(cfg, probs[:18])


# ---------------------------------------------------------------------------------------------------------------------
# Models on the device
# ---------------------------------------------------------------------------------------------------------------------

def test_evict_parks_within_the_budget_frees_the_rest_and_keeps_what_the_pair_needs():
    def fake(n):       # n MiB of fp32 parameters, labelled as on the GPU
        w = types.SimpleNamespace(model=torch.nn.Linear(n * 2**18, 1, bias=False), device=torch.device("cuda"), tower=None, layers=None,
                                  final_norm=None, lm_head=None, embed_tokens=None)
        return w
    zoo = P8.Zoo(None, "cpu")
    zoo.models = {"need": fake(4), "later_a": fake(4), "later_b": fake(4), "never": fake(1)}
    assert P.size_gib(zoo.models["need"]) == pytest.approx(4 / 1024)
    P.evict(zoo, ["need"], {"later_a", "later_b"}, park_gib=6 / 1024)
    assert set(zoo.models) == {"need", "later_a"}, "the budget holds one 4 MiB model: the second is freed, the unused one too"
    assert zoo.models["later_a"].device.type == "cpu" and zoo.models["need"].device.type == "cuda"
    P.evict(zoo, ["need"], {"later_a"}, park_gib=0.0)
    assert set(zoo.models) == {"need", "later_a"}, "a model already in the CPU RAM that a later pair reads stays"
    P.evict(zoo, ["need"], set(), park_gib=1.0)
    assert set(zoo.models) == {"need"}


# ---------------------------------------------------------------------------------------------------------------------
# Phase 2 metrics
# ---------------------------------------------------------------------------------------------------------------------

def test_realized_metrics_by_hand():
    base = {"gsm8k_acc": 0.1, "coding_pass1": 0.7, "ifeval_acc": 0.3, "selective_boundary": 0.2, "ppl": 20.0}
    m = {"gsm8k_acc": 0.3, "coding_pass1": 0.0, "ifeval_acc": 0.7, "selective_boundary": 0.6, "ppl": 30.0}
    rec = lambda hit, code, tok=None: {"suite": "coding", "hit_eos": hit, "exec": {"code": code}, "stop_token": tok}   # noqa: E731
    recs = [rec(True, None, "<eos>"), rec(True, "def f(): pass", "<eos>"), rec(False, None), rec(True, None, "<end_of_turn>"),
            {"suite": "gsm8k", "hit_eos": True, "exec": None}]
    r = P.realized(m, base, recs)
    assert r["delta_gsm8k"] == pytest.approx(0.2) and r["delta_coding"] == pytest.approx(-0.7) and r["delta_ifeval"] == pytest.approx(0.4)
    assert r["delta_boundary"] == pytest.approx(0.4) and r["delta_mean_4suite"] == pytest.approx((0.2 - 0.7 + 0.4 + 0.4) / 4)
    assert r["premature_stop_rate_coding"] == pytest.approx(0.5), "a stop with code, and a length-limit end without code, are not premature stops"
    assert r["coding_stop_tokens"] == {"<eos>": 2, "None": 1, "<end_of_turn>": 1} and r["ppl_ratio"] == pytest.approx(1.5)
    same = P.realized(base, base, recs)
    assert same["delta_mean_4suite"] == 0.0 and same["ppl_ratio"] == 1.0


# ---------------------------------------------------------------------------------------------------------------------
# Phase 3 statistics and verdicts
# ---------------------------------------------------------------------------------------------------------------------

def test_t_test_p_against_the_t_table():
    # two-sided critical values of r for n = 10 (8 degrees of freedom): 0.6319 at 0.05, 0.7646 at 0.01; n = 5: 0.8783 at 0.05
    assert P.t_test_p(0.6319, 10) == pytest.approx(0.05, abs=2e-4) and P.t_test_p(0.7646, 10) == pytest.approx(0.01, abs=1e-4)
    assert P.t_test_p(0.8783, 5) == pytest.approx(0.05, abs=2e-4) and P.t_test_p(-0.6319, 10) == pytest.approx(P.t_test_p(0.6319, 10))
    assert P.t_test_p(0.0, 10) == pytest.approx(1.0) and P.t_test_p(1.0, 10) == pytest.approx(0.0, abs=1e-12)
    # n = 4: the density of r is flat, p = 1 - |r|
    assert P.t_test_p(0.3, 4) == pytest.approx(0.7, abs=1e-6)


def test_corr_pearson_spearman_ties_and_constant_input():
    x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    up = P.corr(x, [v**3 for v in x])
    assert up["spearman_rho"] == pytest.approx(1.0) and up["spearman_p"] == pytest.approx(0.0, abs=1e-9) and 0.9 < up["pearson_r"] < 1.0
    down = P.corr(x, [-v for v in x])
    assert down["pearson_r"] == pytest.approx(-1.0) and down["spearman_rho"] == pytest.approx(-1.0)
    y = [2, 1, 4, 3, 6, 5, 8, 7, 10, 9]                       # sum of squared rank differences 10: rho = 1 - 6 * 10 / 990
    c = P.corr(x, y)
    assert c["spearman_rho"] == pytest.approx(1 - 60 / 990) and c["pearson_r"] == pytest.approx(c["spearman_rho"]) and c["n"] == 10
    assert P.avg_ranks([10, 20, 20, 30]).tolist() == [1.0, 2.5, 2.5, 4.0]
    tied = P.corr([1, 2, 2, 3], [1, 2, 3, 4])
    assert tied["spearman_rho"] == pytest.approx(np.corrcoef([1, 2.5, 2.5, 4], [1, 2, 3, 4])[0, 1])
    rng = np.random.default_rng(0)
    assert abs(P.corr(rng.normal(size=10), rng.normal(size=10))["pearson_r"]) < 0.632, "two independent samples came out significant"
    assert P.corr(x, [0.0] * 10) == {"n": 10, "pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None}
    assert P.verdict_corr(up) == "supported" and P.verdict_corr(down) == "refuted" and P.verdict_corr(P.corr(x, [0.0] * 10)) == "VOID"
    assert P.verdict_corr({"spearman_rho": 0.5, "spearman_p": 0.14}) == "refuted"


def gemma_arms(before_rate, code_00, code_02, rate_00, rate_10):
    arm = lambda code, rate: {"coding_pass1": code, "premature_stop_rate_coding": rate, "delta_ifeval": 0.3, "delta_boundary": 0.2, "delta_gsm8k": 0.0}   # noqa: E731
    return {"hybrid_exact_a1.0": arm(0.0, before_rate), "hybrid_a0.5_eos0.0": arm(code_00, rate_00), "hybrid_eos_cal_a0.5": arm(code_02, 0.3),
            "hybrid_a0.5_eos0.5": arm(0.1, 0.8), "hybrid_a0.5_eos1.0": arm(0.0, rate_10)}


@pytest.mark.parametrize("args,cure,cause", [
    ((1.0, 0.73, 0.40, 0.00, 1.0), "supported", "supported"),      # one of the two arms reaches 0.70
    ((1.0, 0.69, 0.40, 0.00, 1.0), "refuted", "supported"),        # neither does
    ((1.0, 0.10, 0.70, 0.10, 0.5), "supported", "supported"),      # the thresholds themselves count
    ((0.4, 0.90, 0.90, 0.00, 1.0), "VOID", "supported"),           # the collapse did not reproduce
    ((1.0, 0.00, 0.00, 0.11, 1.0), "refuted", "refuted"),          # early stops remain without the <eos> shift
    ((1.0, 0.00, 0.00, 0.00, 0.4), "refuted", "VOID"),             # no early stops with the full <eos> shift either
])
def test_gemma_verdicts_have_a_supported_a_refuted_and_a_does_not_count_branch(args, cure, cause):
    v = P.gemma_verdicts({"coding_pass1": 0.7}, gemma_arms(*args))
    assert v["H2_gemma_cure"] == cure and v["H2_eos_is_the_cause"] == cause
    assert v["H2_gemma_cure_detail"]["arms"]["hybrid_a0.5_eos0.0"]["ifeval_above_base"] is True
    assert v["H2_gemma_cure_detail"]["arms"]["hybrid_a0.5_eos0.0"]["gsm8k_not_below_base"] is True


# ---------------------------------------------------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dry(tmp_path_factory):
    out = tmp_path_factory.mktemp("p9b")
    P.main(["--dryrun-synthetic", "--out-dir", str(out)])
    return out


def test_dryrun_phase1_file_rows_ranks_formula_and_hash(dry):
    raw = (dry / P.PRED).read_bytes()
    pred = json.loads(raw)
    names = [P.pair_name(p) for p in P.PAIRS]
    assert list(pred["pairs"]) == names and pred["synthetic"] is True and pred["formula"] == P.FORMULA and pred["hypotheses"] == P.HYPOTHESES
    assert (dry / P.SHA).read_text() == f"{hashlib.sha256(raw).hexdigest()}  {P.PRED}\n"
    for r in pred["pairs"].values():
        assert r["pred_transfer_index"] == pytest.approx(P.transfer_index(r)) and r["pred_premature_eos_risk"] == r["eos_step1_prob_delta"]
        assert r["shared_vocab_frac_B"] == r["shared_vocab_count"] / r["target_vocab_size"] and 0 < r["shared_vocab_frac_B"] < 1
        assert all(isinstance(r[f], float) and math.isfinite(r[f]) for f in P.FEATURES)
        assert 0 <= r["unshared_prob_mass_code"] <= 1 and 0 <= r["unshared_prob_mass_math"] <= 1
        assert r["bridge_val_cos"] > 0.95 and abs(r["detail"]["null_shared_delta_corr_shuffled_bridge"]) < 0.5 < r["shared_delta_corr"]
        assert r["detail"]["n_calibration_prompts"] == 10 and r["detail"]["forced_readout_code"]["n_eos_positions"] > 0
    for key in ("rank_pred_transfer_index", "rank_pred_premature_eos_risk", "rank_eos_delta_zscore"):
        assert sorted(r[key] for r in pred["pairs"].values()) == list(range(1, 11))
    best = pred["ranking_pred_transfer_index_best_first"]
    assert [pred["pairs"][k]["pred_transfer_index"] for k in best] == sorted((r["pred_transfer_index"] for r in pred["pairs"].values()), reverse=True)
    assert set(pred["kv_parity"]) == set(P.TARGETS.values()) | {v["spec"] for v in P.DONORS.values()}
    assert not any(k in json.dumps(pred["pairs"]) for k in ("gsm8k_acc", "coding_pass1", "scored_positive")), "a benchmark score is in the phase-1 file"


def test_dryrun_phase2_arms_samples_and_order_after_phase1(dry):
    pred, p2 = json.loads((dry / P.PRED).read_text()), json.loads((dry / "phase2_summary.json").read_text())
    assert p2["status"] == "phase2_complete" and p2["phase1_sha256_at_phase2_start"] == hashlib.sha256((dry / P.PRED).read_bytes()).hexdigest()
    assert pred["utc_timestamp"] < p2["utc_start"], "phase 2 started before the phase-1 file was written"
    assert set(p2["targets"]) == set(P.TARGETS) and list(p2["pairs"]) == [P.pair_name(p) for p in P.PAIRS]
    for pair in P.PAIRS:
        res = p2["pairs"][P.pair_name(pair)]
        assert list(res["arms"]) == list(P.arms_of(pair))
        for m in res["arms"].values():
            assert all(isinstance(m[k], float) and math.isfinite(m[k]) for k in P.REALIZED) and m["kl_vs_base"] > 0
            assert m["delta_coding"] == pytest.approx(m["coding_pass1"] - p2["targets"][pair[1]]["coding_pass1"])
    for t in p2["targets"].values():
        assert t["identity_pair"]["kl_vs_base"] < 1e-5 and t["delta_mean_4suite"] == 0.0 and t["ppl_ratio"] == 1.0
    rows = [json.loads(line) for line in open(dry / "phase2_samples.jsonl")]
    n_items = sum(p2["n_eval"].values())
    assert len(rows) == n_items * (6 + 9 * 2 + 6)
    assert {r["arm"] for r in rows if r["pair"] is None} == {"base_untouched"}
    assert all("stop_token" in r and r["prompt"].startswith("User: ") for r in rows if r["pair"] is not None)


def test_dryrun_phase3_tables_report_and_samples(dry):
    p3 = json.loads((dry / "phase3_predictor_scoring.json").read_text())
    assert p3["phase1_sha256"] == (dry / P.SHA).read_text().split()[0] and p3["n_pairs"] == 10 and p3["n_correlations"] == 126
    assert set(p3["correlations"]) == {"hybrid_exact_a1.0", "hybrid_eos_cal_a0.5"}
    for table in p3["correlations"].values():
        assert list(table) == list(P.FEATURES) and all(list(v) == list(P.REALIZED) for v in table.values())
        for c in (c for v in table.values() for c in v.values()):
            assert c["n"] == 10 and (c["spearman_rho"] is None or (-1 <= c["spearman_rho"] <= 1 and 0 <= c["spearman_p"] <= 1))
    assert {k for k in p3["verdicts"] if not k.endswith("_detail")} == set(P.HYPOTHESES)
    assert all(p3["verdicts"][k] in ("supported", "refuted", "VOID") for k in P.HYPOTHESES)
    samples = json.loads((dry / "gemma_eos_samples.json").read_text())
    assert len(samples) == 3 and all(set(s["arms"]) == {"base_untouched"} | set(P.arms_of(P.GEMMA_PAIR)) for s in samples)
    text = (dry / "probe9b_report.md").read_text()
    for head in ("## Phase 1: pre-registered readouts", "## Phase 2: held-out results", "## Phase 3: phase-1 feature against realized metric of hybrid_exact_a1.0",
                 "## Gemma premature-<eos> test", "verbatim Gemma coding samples", p3["phase1_sha256"]):
        assert head in text
    assert text.count("| qwen3_to_llama3 |") == 1 + 3


def test_phase3_refuses_a_changed_phase1_file_a_changed_hash_and_an_unfinished_phase2(dry, tmp_path):
    def copy_run():
        for f in dry.iterdir():
            (tmp_path / f.name).write_bytes(f.read_bytes())
    copy_run()
    P.main(["--phases", "3", "--out-dir", str(tmp_path)])                      # the untouched copy scores
    pred = json.loads((tmp_path / P.PRED).read_text())
    pred["pairs"]["qwen3_to_llama3"]["pred_transfer_index"] += 0.1
    (tmp_path / P.PRED).write_text(json.dumps(pred, indent=1))
    with pytest.raises(AssertionError, match="does not match its recorded SHA-256"):
        P.phase3(tmp_path)
    (tmp_path / P.SHA).write_text(f"{P.sha256_file(tmp_path / P.PRED)}  {P.PRED}\n")   # the edit and a new hash: phase 2 saw the old one
    with pytest.raises(AssertionError, match="changed after phase 2 started"):
        P.phase3(tmp_path)
    copy_run()
    p2 = json.loads((tmp_path / "phase2_summary.json").read_text())
    (tmp_path / "phase2_summary.json").write_text(json.dumps(p2 | {"status": "running"}))
    with pytest.raises(AssertionError, match="phase 2 is running"):
        P.phase3(tmp_path)


def test_phase2_does_not_start_without_the_phase1_file_and_phase1_copies_to_s3_first(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        P.main(["--dryrun-synthetic", "--phases", "2", "--out-dir", str(tmp_path / "none")])
    calls = []
    monkeypatch.setattr(P, "PAIRS", [P.GEMMA_PAIR])
    monkeypatch.setattr(P.subprocess, "run", lambda cmd, check: calls.append((cmd, check, (tmp_path / "one" / P.SHA).exists())))
    P.main(["--dryrun-synthetic", "--phases", "1", "--out-dir", str(tmp_path / "one"), "--prereg-s3", "s3://bucket/prefix/prereg/"])
    assert [c[0][:3] + c[0][4:] for c in calls] == [["aws", "s3", "cp", f"s3://bucket/prefix/prereg/{f}", "--region", "us-east-1"] for f in (P.PRED, P.SHA)]
    assert all(check and written for _, check, written in calls)
    assert not (tmp_path / "one" / "phase2_summary.json").exists()
