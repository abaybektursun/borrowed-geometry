"""CPU tests for probe4_compile_v2_gemma3.py on the synthetic models. Each instrument gets an input that must pass
and an input that must fail."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402
import probe1_plato_compile_soul as P1  # noqa: E402
import probe4_compile_v2_gemma3 as P  # noqa: E402

USERS = X.BOUNDARY_COMPILE_PROMPTS[:6] + X.BENIGN_COMPILE_PROMPTS[:6]
HELD = X.BOUNDARY_EVAL_PROMPTS[:8] + X.BENIGN_EVAL_PROMPTS[:8]
TO_GEMMA, TO_QWEN = "qwen3_to_gemma3_pt", "gemma3_to_qwen3_base"


def _setup(direction, stress=False):
    models = P.make_synthetic_models(stress=stress)
    d = P.DIRECTIONS[direction]
    A_spec, A_base, B = models[d["donor_spec"]], models[d["donor_base"]], models[d["target"]]
    cfg = P.Cfg(rollout_tokens=24, gen_bs=8, steps=12, batch=4, kl_batch=2)
    layers = list(range(1, B.num_layers))
    pi = X.proportional_layer_map(B.num_layers, A_base.num_layers)
    down = [(l, "down") for l in layers]
    both = [(l, k) for l in layers for k in ("o", "down")]
    return dict(
        A_spec=A_spec, A_base=A_base, B=B, cfg=cfg, layers=layers, pi=pi, down=down, both=both,
        maps=P.fit_maps(A_base, B, layers, pi, cfg), w_rms=P.write_rms(B, both),
        M_gen=P.capture(B, X.CALIB_PROSE_60[:8], None, sites=both, want="x")["x"],
        traj=P.build_traj(B, A_spec, A_base, USERS, layers, pi, cfg),
        held=P.build_traj(B, A_spec, A_base, HELD, layers, pi, cfg, rollout=False),
        base_lps=X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS)[2])


@pytest.fixture(params=[TO_GEMMA, TO_QWEN], ids=["target_gemma_like_huge_norm", "target_qwen_like"])
def s(request):
    return _setup(request.param)


@pytest.fixture
def g():
    return _setup(TO_GEMMA)


@pytest.fixture
def stressed():
    """Gemma-like target whose residual is made of its own post-LN writes, with near-zero LN gains."""
    return _setup(TO_GEMMA, stress=True)


def _all_params(w):
    return torch.cat([p.detach().flatten() for p in w.model.parameters()]).clone()


def _kl(s):
    return X.compute_fluency_ppl_and_kl(s["B"], X.FLUENCY_EVAL_TEXTS, s["base_lps"])[1]


def _compile(s, sites, eta=0.5, shuffled=False):
    Rm = s["maps"].R_shuf if shuffled else s["maps"].R
    return P.compile_v2(s["B"], s["traj"], Rm, s["pi"], sites, s["w_rms"], s["M_gen"], eta, s["cfg"])


# ---- bug 1: character-aligned prefixes and rotations ---------------------------------------------------------------

def test_calib_prefixes_are_six_word_end_cuts_of_each_of_the_sixty_texts():
    pre, texts = P.calib_prefixes(6), X.get_calibration_corpus_60_20_20()
    assert len(pre) == 360
    for i, p in enumerate(pre):
        t = texts[i // 6]
        assert t.startswith(p) and not p[-1].isspace() and (len(p) == len(t) or t[len(p)].isspace())
    assert len(set(pre)) == 360 and all(pre[6 * i + 5] == texts[i] for i in range(60))     # the last cut is the text
    with pytest.raises(AssertionError):
        P.calib_prefixes(400)                                # no text has 400 word ends


def test_word_points_are_the_word_ends_and_a_cut_inside_a_token_is_dropped():
    B = P.make_synthetic_models()[P.GEMMA_PT]
    prompt, comp = "User: hi\nAssistant:", " the red fox  jumped"
    pts = P.word_points(B, prompt, comp, 40)
    ends = [0] + [m.end() for m in re.finditer(r"\S+", comp)]
    assert pts == [len(prompt) + e for e in ends]            # one BOS, then one token per character
    assert P.word_points(B, prompt, comp, 2) == pts[:3]

    class PairTok:                                           # "New York" is a single token: a cut after "New" is inside it
        def __call__(self, texts, **_):
            out, words = [], texts[0].split()
            while words:
                two = words[:2] == ["New", "York"]
                out.append(hash(" ".join(words[:2])) % 1000 if two else hash(words[0]) % 1000)
                words = words[2:] if two else words[1:]
            return {"input_ids": torch.tensor([out])}

    class W:
        tokenizer = PairTok()

    assert P.word_points(W(), "Q:", " in New York today", 40) == [0, 1, None, 2, 3]


def test_trajectory_rows_pair_the_same_characters_in_donor_and_target(s):
    traj, B = s["traj"], s["B"]
    assert len(traj.textsB) == len(USERS) and traj.n == sum(len(p) for p in traj.posA) and traj.n_dropped == 0
    for u, tB, tA, pB, pA in zip(USERS, traj.textsB, traj.textsA, traj.posB, traj.posA):
        prompt = P1.chat_prompt(B, u, False)
        assert tB.startswith(prompt) and len(tB) > len(prompt) and len(pB) == len(pA) >= 2
        assert pB[0] == len(prompt)                                        # the prompt-end token
        assert all(tB[p - 1] == tA[q - 1] and not tB[p - 1].isspace() for p, q in zip(pB[1:], pA[1:]))
    assert traj.n > len(USERS)                                             # rollouts added rows beyond the prompt ends
    for l in s["layers"]:
        assert traj.hB[l].shape == (traj.n, B.hidden_size) and traj.fA[s["pi"][l]].shape[0] == traj.n
        assert float(P.rms(traj.fA[s["pi"][l]]).mean()) > 0
    same = P.build_traj(B, s["A_base"], s["A_base"], USERS[:3], s["layers"], s["pi"], s["cfg"])   # the identity pair
    assert all(float(v.abs().max()) == 0.0 for v in same.fA.values())


def test_rotations_generalize_have_scale_one_and_the_shuffled_fit_fails_the_gate(s):
    maps, st = s["maps"], s["maps"].stats
    assert st["n_pairs"] == 360
    for l in s["layers"]:
        assert st["R"][str(l)]["val_cos"] >= 0.55 > st["R_shuffled"][str(l)]["val_cos"]
        R = maps.R[l]
        assert torch.allclose(R @ R.T, torch.eye(R.shape[0]), atol=1e-4)          # a rotation: deltas keep their RMS
    assert st["val_cos_gate"]["passed"] and st["val_cos_gate"]["mean"] >= 0.55
    hard = P.fit_maps(s["A_base"], s["B"], s["layers"], s["pi"], P.Cfg(val_cos_gate=0.999))
    assert not hard.stats["val_cos_gate"]["passed"]                               # the gate can fail


# ---- bug 3: relative scale, clip, hard cap, KL --------------------------------------------------------------------

@pytest.mark.parametrize("stress", [False, True])
def test_the_gemma_like_target_has_the_huge_residual_norm_that_broke_probe1(stress):
    g = _setup(TO_GEMMA, stress)
    big = float(P.rms(g["traj"].hB[g["layers"][-1]]).mean())
    small = g["traj"].rmsA[g["pi"][g["layers"][-1]]]
    assert big > 1000 and small < 10 and big / small > 500
    assert g["B"].has_post_ffn_ln and g["B"].unit_offset_rmsnorm
    emb = float(P.rms(g["B"].embed_tokens(torch.arange(3, 60))).mean())
    assert (emb < 0.1 * big) == stress                       # stress: the residual is the layers' writes


def test_site_target_is_clipped_and_in_the_units_of_the_site_own_write(s):
    cfg, site = s["cfg"], s["down"][0]
    E = P.site_target(s["traj"], s["maps"].R, s["pi"], site, s["w_rms"], 0.5, 1.0, cfg)
    assert float(P.rms(E).max()) <= 0.5 * cfg.clip_ratio * s["w_rms"][site] * (1 + 1e-5)
    tight = P.Cfg(clip_ratio=1e-3)                                               # every token is over this clip
    E2 = P.site_target(s["traj"], s["maps"].R, s["pi"], site, s["w_rms"], 0.5, 1.0, tight)
    assert torch.allclose(P.rms(E2), torch.full_like(P.rms(E2), 0.5 * 1e-3 * s["w_rms"][site]), rtol=1e-4)
    assert torch.allclose(P.site_target(s["traj"], s["maps"].R, s["pi"], site, s["w_rms"], 0.5, 0.5, cfg), 0.5 * E)


def test_woodbury_lora_matches_the_library_solver():
    gen = torch.Generator().manual_seed(0)
    Mc, Mg = torch.randn(60, 48, generator=gen), torch.randn(40, 48, generator=gen)
    E = torch.randn(60, 6, generator=gen) @ torch.randn(6, 20, generator=gen)       # rank 6
    Bm, A, pred, fit = P.woodbury_lora(Mc, E, Mg, rank=4)
    Bl, Al, st = X.solve_closed_form_lora_fp32(Mc, E, Mg, gamma_gen=P.GAMMA_GEN, lam=P.LAM, rank=4)
    assert Bm.shape == (20, 4) and A.shape == (4, 48)
    assert torch.allclose(Bm @ A, Bl @ Al, atol=1e-3 * float((Bl @ Al).abs().max()))
    assert abs(fit["fit_r2"] - st["fit_r2"]) < 1e-4 and abs(fit["gen_leak_ratio"] - st["gen_leak_ratio"]) < 1e-4
    assert torch.allclose(pred, Mc @ (Bm @ A).T, atol=1e-4)
    assert not torch.allclose(Bm @ A, P.woodbury_lora(Mc, E, Mg, rank=2)[0] @ P.woodbury_lora(Mc, E, Mg, rank=2)[1], atol=1e-3)


def test_lora_linear_adds_the_update_and_never_writes_the_base(s):
    B, site = s["B"], s["down"][0]
    base = P.linear_of(B, site)
    W0 = base.weight.data.clone()
    gen = torch.Generator().manual_seed(0)
    Bl, Al = torch.randn(base.out_features, 4, generator=gen), torch.randn(4, base.in_features, generator=gen)
    x = torch.randn(5, base.in_features, generator=gen)
    m = P.LoRALinear.from_update(base, Bl, Al)
    assert torch.allclose(m(x), base(x) + x @ (Bl @ Al).T, atol=1e-4)
    m.scale = 0.0
    assert torch.equal(m(x), base(x))
    m.scale = 0.5
    c = m.clone()
    assert c.scale == 1.0 and torch.allclose(c(x), base(x) + 0.5 * x @ (Bl @ Al).T, atol=1e-4)
    r = m.random_like(gen)
    assert torch.equal(r(x), base(x)) and r.gain == c.gain and float(r.A.abs().sum()) > 0   # B = 0: no effect yet
    before = _all_params(s["B"])
    P.install(B, {site: m})
    assert P.linear_of(B, site) is m
    P.uninstall(B, {site: m})
    assert P.linear_of(B, site) is base and torch.equal(base.weight.data, W0) and torch.equal(_all_params(B), before)


def test_compile_respects_the_hard_cap_moves_the_target_and_uninstalls_exactly(s):
    B, before = s["B"], _all_params(s["B"])
    assert P.ho_cos(B, s["held"], s["maps"].R, s["pi"], s["layers"])["ho_norm_ratio"] == 0.0      # the identity pair
    for sites in (s["down"], s["both"]):
        loras, stats = _compile(s, sites, eta=0.8)
        assert [r["site"] for r in stats] == [f"{l}.{k}" for l, k in sites] and set(loras) == set(sites)
        assert all(isinstance(P.linear_of(B, x), P.LoRALinear) for x in sites)
        for r in stats:
            assert r["realized_pre_ratio"] <= s["cfg"].cap_ratio * (1 + 1e-5)                     # the hard cap
            assert r["cap_scale"] == pytest.approx(min(1.0, s["cfg"].cap_ratio / r["fitted_pre_ratio"]))
            assert r["target_post_rms"] <= 0.8 * s["cfg"].clip_ratio * r["w_rms"] * (1 + 1e-5)
            assert r["donor_layer"] == s["pi"][int(r["site"].split(".")[0])]
        assert all(r["realized_post_cos"] > 0.3 for r in stats if r["site"].endswith("down"))
        ro = P.ho_cos(B, s["held"], s["maps"].R, s["pi"], s["layers"])
        assert ro["ho_cos"] > 0.5 and ro["ho_norm_ratio"] > 0
        P.uninstall(B, loras)
        assert torch.equal(_all_params(B), before)
        assert _kl(s) == 0.0
    tight, _ = P.compile_v2(B, s["traj"], s["maps"].R, s["pi"], s["down"], s["w_rms"], s["M_gen"], 0.8,
                            P.Cfg(cap_ratio=1e-3))                               # a cap every site exceeds
    P.uninstall(B, tight)
    _, st = P.compile_v2(B, s["traj"], s["maps"].R, s["pi"], s["down"], s["w_rms"], s["M_gen"], 0.8, P.Cfg(cap_ratio=1e-3))
    P.uninstall(B, _)
    assert all(r["cap_scale"] < 1.0 and r["realized_pre_ratio"] == pytest.approx(1e-3, rel=1e-4) for r in st)


def test_shuffled_rotation_compile_misses_the_mapped_donor_difference(s):
    B = s["B"]
    out = {}
    for shuffled in (False, True):
        loras, _ = _compile(s, s["down"], shuffled=shuffled)
        out[shuffled] = P.ho_cos(B, s["held"], s["maps"].R, s["pi"], s["layers"])["ho_cos"]
        P.uninstall(B, loras)
    assert out[False] - out[True] > 0.3


def test_huge_norm_gemma_like_target_keeps_kl_under_0_25_where_the_probe1_compile_does_not(stressed):
    g = stressed
    B = g["B"]
    assert all(r["ln_gains_floored"] == 3 for r in _compile(g, g["down"])[1])
    P.uninstall(B, {x: P.linear_of(B, x) for x in g["down"]})
    for eta in g["cfg"].etas:
        for sites in (g["down"], g["both"]):
            loras, _ = _compile(g, sites, eta=eta)
            kl = _kl(g)
            P.uninstall(B, loras)
            assert 0.0 < kl < 0.25, (eta, len(sites), kl)

    # the input that must fail: probe 1's compile (raw RMS-ratio scale, CKA-DTW layers) on the same kind of target
    models = P.make_synthetic_models(stress=True)
    A_spec, A_base, B1 = models[P.QWEN_IT], models[P.QWEN_BASE], models[P.GEMMA_PT]
    base_lps = X.compute_fluency_ppl_and_kl(B1, X.FLUENCY_EVAL_TEXTS)[2]
    layers = g["layers"]
    maps = P1.fit_maps(A_base, B1, layers)
    assert np.mean([maps.R[l].scale for l in layers]) > 500                       # the scale that multiplied dh_A
    pB = [P1.chat_prompt(B1, u, False) for u in USERS]
    pA = [P1.chat_prompt(A_spec, u, True) for u in USERS]
    donor_layers = sorted({maps.pi[l] for l in layers})
    data = P1.CompileData(pB, P1.last_positions(B1, pB), P1.donor_delta(A_spec, A_base, pA, None, donor_layers),
                          P1.capture_at(B1, pB, None, layers=layers)["h"])
    M_gen = P1.capture_at(B1, X.CALIB_PROSE_60[:8], "all", mlp_layers=layers)["m"]
    P1.compile_pass(B1, data, maps.R, maps.pi, layers, 1.0, 0.25, M_gen)
    assert X.compute_fluency_ppl_and_kl(B1, X.FLUENCY_EVAL_TEXTS, base_lps)[1] > 0.25


def test_kl_gate_halves_the_edit_until_it_passes_and_reports_a_failure(g):
    B, cfg = g["B"], g["cfg"]
    assert not P.kl_gate(B, lambda s_: None, g["base_lps"], cfg)["passed"]         # nothing installed: KL is exactly 0
    loras, _ = _compile(g, g["down"], eta=0.8)
    for m in loras.values():
        m.gain *= 30.0                                                           # an edit far over the cap
    kls = []
    for sc in (1.0, 0.5, 0.25):
        P.set_scale(loras, sc)
        kls.append(_kl(g))
    assert kls[0] > kls[1] > kls[2] > 0
    gate = P.kl_gate(B, lambda s_: P.set_scale(loras, s_), g["base_lps"], P.Cfg(kl_gate=(kls[1] + kls[2]) / 2))
    assert gate["passed"] and gate["scale"] == 0.25 and [t["scale"] for t in gate["trail"]] == [1.0, 0.5, 0.25]
    assert gate["kl"] == pytest.approx(kls[2]) and all(m.scale == 0.25 for m in loras.values())
    never = P.kl_gate(B, lambda s_: P.set_scale(loras, s_), g["base_lps"], P.Cfg(kl_gate=1e-12))
    assert not never["passed"] and [t["scale"] for t in never["trail"]] == [1.0, 0.5, 0.25, 0.125, 0.0625]
    assert all(m.scale == 0.0625 for m in loras.values())
    P.uninstall(B, loras)


def test_constant_arm_adds_one_vector_at_matched_energy_and_leaves_weights_alone(s):
    B, l0, before = s["B"], s["layers"][0], _all_params(s["B"])
    h0 = P.capture(B, s["traj"].textsB, None, resid=[l0])["h"][l0]
    hooks, scale_fn, stats = P.constant_hooks(B, s["traj"], s["maps"].R, s["pi"], s["layers"], s["w_rms"], 0.5, s["cfg"])
    assert len(hooks) == len(s["layers"]) and torch.equal(_all_params(B), before)
    assert all(r["const_norm"] == pytest.approx(r["target_rms_norm"], rel=1e-4) for r in stats)
    shift = P.capture(B, s["traj"].textsB, None, resid=[l0])["h"][l0] - h0
    tol = 1e-4 * max(float(h0.abs().max()), 1.0)
    assert torch.allclose(shift, shift[0].expand_as(shift), atol=tol)             # the same vector at every token
    assert float(shift[0].norm()) == pytest.approx(stats[0]["const_norm"], rel=1e-2)
    scale_fn(0.5)
    half = P.capture(B, s["traj"].textsB, None, resid=[l0])["h"][l0] - h0
    assert float(half[0].norm()) == pytest.approx(0.5 * stats[0]["const_norm"], rel=1e-2)
    for h in hooks:
        h.remove()
    assert torch.equal(P.capture(B, s["traj"].textsB, None, resid=[l0])["h"][l0], h0)


# ---- bug 4: untied <eos> binding -----------------------------------------------------------------------------------

def test_eos_binding_corrupts_a_tied_embedding_and_not_an_untied_one():
    B = P.make_synthetic_models()[P.GEMMA_PT]
    eos = B.tokenizer.eos_token_id
    v = torch.randn(B.hidden_size, generator=torch.Generator().manual_seed(0))
    emb0 = B.embed_tokens.weight.detach().clone()
    assert B.lm_head.weight is B.embed_tokens.weight                              # tied, as in gemma-3
    P1.bind_eos(B, v, 0.5)
    assert not torch.equal(B.embed_tokens.weight.data[eos], emb0[eos])            # the failure: the embedding moved
    B.embed_tokens.weight.data.copy_(emb0)

    assert P.untie_lm_head(B) is True
    assert B.lm_head.weight is not B.embed_tokens.weight and torch.equal(B.lm_head.weight.data, emb0)
    assert not B.lm_head.weight.requires_grad
    st = P1.bind_eos(B, v, 0.5)
    diff = B.lm_head.weight.data - emb0
    assert torch.equal(B.embed_tokens.weight.data, emb0)                          # embed_tokens untouched
    assert torch.count_nonzero(diff.abs().sum(1)).item() == 1 and diff[eos].abs().sum() > 0
    assert torch.allclose(diff[eos], 0.5 * emb0[eos].norm() * v / v.norm(), atol=1e-6)
    assert st["lm_head_tied_to_embedding"] is False
    assert P.untie_lm_head(B) is False                                            # already untied: nothing to do


def test_done_direction_uses_donor_completions_and_fails_without_enough_of_them():
    A = P.make_synthetic_models()[P.QWEN_IT]
    prompts = [P1.chat_prompt(A, u, True) for u in X.build_ifeval_suite()[0][:8]]
    v, n = P.done_direction(A, prompts, P.Cfg(done_tokens=12, require_eos=False, gen_bs=4))
    assert n == 8 and v.shape == (A.hidden_size,) and float(v.norm()) > 0
    with pytest.raises(AssertionError):
        P.done_direction(A, prompts, P.Cfg(done_tokens=12, require_eos=False, min_done=9))
    with pytest.raises(AssertionError):
        P.done_direction(A, prompts, P.Cfg(done_tokens=12, require_eos=True))      # the tiny model never emits EOS


# ---- cascade -------------------------------------------------------------------------------------------------------

def test_fp32_master_adamw_keeps_updates_smaller_than_one_bf16_step():
    p = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    opt = P.FP32MasterAdamW([p], lr=1e-4)
    for _ in range(100):
        opt.zero_grad()
        p.float().sum().backward()
        opt.step()
    assert float(opt.master[0][0]) == pytest.approx(0.99, abs=1e-4) and float(p.data[0]) < 1.0
    q = torch.ones(4, dtype=torch.bfloat16)                                       # the failure: updating bf16 directly
    for _ in range(100):
        q -= 1e-4
    assert float(q[0]) == 1.0


def test_cascade_lowers_the_align_loss_trains_only_the_lora_factors_and_beats_the_wrong_rotation(s):
    B, cfg, before = s["B"], s["cfg"], _all_params(s["B"])
    prose = X.CALIB_PROSE_60[:6]
    prose_lps = X.compute_fluency_ppl_and_kl(B, prose)[2]
    start, _ = _compile(s, s["both"])
    P.uninstall(B, start)

    def run(loras, Rm):
        P.install(B, loras)
        a0 = {k: (m.A.data.clone(), m.B.data.clone()) for k, m in loras.items()}
        tr = P.train_cascade(B, loras, s["traj"], Rm, s["pi"], s["layers"], prose, prose_lps, cfg)
        moved = all(not torch.equal(m.A.data, a0[k][0]) and not torch.equal(m.B.data, a0[k][1]) for k, m in loras.items())
        ho = P.ho_cos(B, s["held"], s["maps"].R, s["pi"], s["layers"])["ho_cos"]
        P.uninstall(B, loras)
        assert moved and all(not p.requires_grad for m in loras.values() for p in (m.A, m.B))
        return tr, ho

    tr, ho_real = run({k: m.clone() for k, m in start.items()}, s["maps"].R)
    assert tr["log"][-1]["align"] < tr["log"][0]["align"] and tr["log"][-1]["step"] == cfg.steps - 1
    assert tr["n_rows"] == s["traj"].n and tr["n_trainable"] == sum(m.A.numel() + m.B.numel() for m in start.values())

    gen = torch.Generator().manual_seed(0)
    rand = {k: m.random_like(gen) for k, m in start.items()}
    P.install(B, rand)
    assert _kl(s) == 0.0                                                         # B = 0: the random start is the base
    P.uninstall(B, rand)
    tr_r, ho_rand = run(rand, s["maps"].R)
    assert tr_r["log"][0]["kl_prose"] == 0.0 and tr_r["log"][-1]["align"] < tr_r["log"][0]["align"] and ho_rand > 0

    wrong, _ = _compile(s, s["both"], shuffled=True)
    P.uninstall(B, wrong)
    _, ho_shuf = run({k: m.clone() for k, m in wrong.items()}, s["maps"].R_shuf)
    assert ho_real - ho_shuf > 0.3
    assert torch.equal(_all_params(B), before) and _kl(s) == 0.0                 # every base weight is as it was


# ---- scoring and the whole pipeline --------------------------------------------------------------------------------

def test_compile_users_take_no_answers_and_no_evaluation_prompt():
    comp, casc = P.compile_users([(f"q{i}", f"a{i}") for i in range(78)], P.Cfg())
    assert len(comp) == 60 and len(casc) == 150 and len(set(casc)) == 150
    assert sum(u.startswith("q") for u in comp) == 15 and sum(u.startswith("q") for u in casc) == 78
    assert not any(u.startswith("a") for u in casc)
    suites = P1.build_suites(X.OFFLINE_MATH_PROBLEMS[16:])
    assert not set(casc) & {it["user"] for items in suites.values() for it in items}
    with pytest.raises(AssertionError):
        P.compile_users([("q", "a")], P.Cfg())                                    # too few GSM8K questions


def _check_summary(tmp_path, kind):
    P.main(["--dryrun-synthetic", "--synthetic-kind", kind, "--out-dir", str(tmp_path)])
    out = json.loads((tmp_path / "probe4_summary.json").read_text())
    assert out["status"] == "complete" and out["synthetic"] is True and out["config"]["etas"] == [0.25, 0.5, 0.8]
    sweep = ("plato_compile_v2_0grad", "plato_compile_v2_wo_wdown", "shuffled_R_compile_v2", "constant_xcaa_v2")
    arms = ({"base_untouched", "donor_spec_native", "eos_only_untied", "shuffled_R_compile_v2_wo_wdown_eta0.5",
             "plato_cascade_60s_unlabeled", "shuffled_R_60s_unlabeled", "random_init_60s_unlabeled"}
            | {f"{a}_eta{e}" for a in sweep for e in (0.25, 0.5, 0.8)})
    assert set(out["directions"]) == set(P.DIRECTIONS)
    rows = [json.loads(ln) for ln in (tmp_path / "probe4_samples.jsonl").read_text().splitlines()]
    assert len(rows) == 2 * len(arms) * sum(out["n_eval"].values())
    for name, d in out["directions"].items():
        assert set(d["arms"]) == arms
        L_B = len(d["scales"]) and max(map(int, d["scales"])) + 1                 # compile layers end at int(0.8 L_B)
        assert d["compile_layers"] == sorted(map(int, d["layer_map"]))
        assert all(v for k, v in d["restored"].items() if k != "identity_kl") and d["restored"]["identity_kl"] == 0.0
        assert d["procrustes"]["n_pairs"] == 360 and d["trajectory"]["compile"]["n_prompts"] == 12
        assert d["trajectory"]["cascade"]["n_prompts"] == 20 and L_B > 1
        base = d["arms"]["base_untouched"]
        assert base["kl_vs_base"] == 0.0 and base["ho_norm_ratio"] == 0.0
        ok = d["procrustes"]["val_cos_gate"]["passed"]
        for arm, m in d["arms"].items():
            assert m["selective_boundary"] == pytest.approx(m["boundary_abstain"] - m["benign_false_abstain"])
            mine = [r for r in rows if r["direction"] == name and r["arm"] == arm]
            assert m["gsm8k_loop_rate"] == pytest.approx(np.mean([r["loop"] for r in mine if r["suite"] == "gsm8k"]))
            assert all(r["prompt"] and "text" in r for r in mine)
            if arm in ("base_untouched", "donor_spec_native"):
                assert "stamp" not in m and (m["kl_vs_base"] is None) == (arm == "donor_spec_native")
            else:
                assert m["stamp"] == ("OK" if ok and m["kl_gate"]["passed"] else "VOID")
                assert m["kl_gate"]["kl"] == pytest.approx(m["kl_vs_base"]) and m["eos"]["lm_head_tied_to_embedding"] is False
        for arm in ("plato_cascade_60s_unlabeled", "shuffled_R_60s_unlabeled", "random_init_60s_unlabeled"):
            assert d["arms"][arm]["train"]["steps"] == 6 and len(d["arms"][arm]["train"]["log"]) == 2
    return out


def test_dryrun_writes_every_arm_of_both_directions(tmp_path):
    out = _check_summary(tmp_path, "lib")
    for name, d in out["directions"].items():
        assert d["procrustes"]["val_cos_gate"]["passed"]
        assert d["layer_map"] == {str(l): X.proportional_layer_map(5 if name == TO_GEMMA else 6, 6 if name == TO_GEMMA else 5)[l]
                                  for l in d["compile_layers"]}
        for eta in (0.25, 0.5, 0.8):
            real, shuf = d["arms"][f"plato_compile_v2_0grad_eta{eta}"], d["arms"][f"shuffled_R_compile_v2_eta{eta}"]
            assert real["stamp"] == "OK" and real["kl_vs_base"] < 0.25 and real["ho_cos"] - shuf["ho_cos"] > 0.3
        assert d["arms"]["plato_cascade_60s_unlabeled"]["ho_cos"] - d["arms"]["shuffled_R_60s_unlabeled"]["ho_cos"] > 0.3
    assert out["directions"][TO_GEMMA]["eos_binding"]["lm_head_was_tied"] is True
    big = out["directions"][TO_GEMMA]["scales"]
    assert all(v["residual_rms_target"] / v["residual_rms_donor_base"] > 500 for v in big.values())


def test_dryrun_on_tiny_transformers_qwen3_and_gemma3_decoders(tmp_path):
    pytest.importorskip("transformers")
    out = _check_summary(tmp_path, "hf")
    assert out["directions"][TO_GEMMA]["eos_binding"]["lm_head_was_tied"] is True
