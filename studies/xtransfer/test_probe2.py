"""CPU tests for Probe 2 (`probe2_twin_and_cortex.py`). Tiny random models only; no weights, no network.

The `hf` tests build randomly initialised transformers Qwen3 / Gemma3 decoders and are skipped when
transformers is not installed.
"""

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as lx  # noqa: E402
import probe2_twin_and_cortex as p2  # noqa: E402

PAIR_TO_GEMMA = "pair1_qwen3_thinking_to_gemma3_pt"   # Qwen-like donor -> Gemma-like target (post-MLP RMSNorm)
PAIR_TO_QWEN = "pair3_gemma3_it_to_qwen3_base"        # Gemma-like donor -> Qwen-like target
TEXT = "The mountain trail wound steadily upward through dense pine forests."
K = 8


def build(pair: str, kind: str = "lib"):
    B, A_spec, A_base = p2.synthetic_models(pair, kind)
    plan = p2.layer_plan(B.num_layers, A_base.num_layers)
    calib = p2.calibrate(B, A_base, plan, max_prefixes=6)
    return B, A_spec, A_base, plan, calib


@pytest.fixture(scope="module", params=[PAIR_TO_GEMMA, PAIR_TO_QWEN])
def rig(request):
    return build(request.param)


@torch.no_grad()
def logits(B, text: str = TEXT) -> torch.Tensor:
    enc = B.tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    return B.model(input_ids=enc["input_ids"], use_cache=False).logits


def test_word_prefixes_end_on_words_and_skip_short_ones():
    ps = p2.word_prefixes("one two three four five six", max_prefixes=3)
    assert ps == ["one two three", "one two three four five", "one two three four five six"]
    assert p2.word_prefixes("one two") == []


def test_layer_plan_matches_spec_fractions():
    plan = p2.layer_plan(34, 36)
    assert (plan["L1_B"], plan["L2_B"], plan["L1_A"], plan["L2_A"]) == (8, 25, 9, 27)
    assert plan["twin_layers"] == list(range(8, 25))


# ---------------------------------------------------------------------------------------------
# PLATO-TWIN
# ---------------------------------------------------------------------------------------------

def test_twin_cancels_to_exact_zero_when_spec_is_base(rig):
    B, _, A_base, plan, calib = rig
    twins, _ = p2.build_twins(B, A_base, A_base, plan, calib, "real", K, "cmrr")
    for l, tw in twins.items():
        d = tw.delta(calib.X_mlp_B[l])
        assert torch.count_nonzero(d) == 0
        assert tw.halves(calib.X_mlp_B[l])[0].abs().max() > 0     # each half alone is not zero
    base = logits(B)
    rm = p2.install_twin_hooks(B, twins, 1.0, p2.Ctx())
    assert torch.equal(logits(B), base)
    rm()
    _, restore = p2.fold_twins(B, twins, 1.0)
    W = B.layer(plan["twin_layers"][0]).mlp.down_proj.weight
    D = B.intermediate_size
    assert torch.equal(W[:, D:D + K], -W[:, D + K:])
    restore()


def test_folded_weights_are_bitwise_the_hook_tensors(rig):
    B, A_spec, A_base, plan, calib = rig
    twins, _ = p2.build_twins(B, A_spec, A_base, plan, calib, "real", K, "cmrr")
    alpha = 0.6
    native = {l: B.get_mlp(l) for l in twins}
    _, restore = p2.fold_twins(B, twins, alpha)
    D = B.intermediate_size
    for l, tw in twins.items():
        f = B.layer(l).mlp
        assert f.gate_proj.weight.shape == (D + 2 * K, B.hidden_size)
        assert f.down_proj.weight.shape == (B.hidden_size, D + 2 * K)
        assert torch.equal(f.gate_proj.weight[:D], native[l].gate_proj.weight)
        assert torch.equal(f.up_proj.weight[:D], native[l].up_proj.weight)
        assert torch.equal(f.down_proj.weight[:, :D], native[l].down_proj.weight)
        assert torch.equal(f.gate_proj.weight[D:D + K], tw.Gs) and torch.equal(f.gate_proj.weight[D + K:], tw.Gb)
        assert torch.equal(f.up_proj.weight[D:D + K], tw.Us) and torch.equal(f.up_proj.weight[D + K:], tw.Ub)
        assert torch.equal(f.gate_proj.bias[D:D + K], tw.bGs) and torch.equal(f.up_proj.bias[D + K:], tw.bUb)
        assert torch.count_nonzero(f.gate_proj.bias[:D]) == 0 and torch.count_nonzero(f.up_proj.bias[:D]) == 0
        assert torch.equal(f.down_proj.weight[:, D:D + K], alpha * tw.Ds)
        assert torch.equal(f.down_proj.weight[:, D + K:], -(alpha * tw.Db))
    restore()
    assert all(B.get_mlp(l) is native[l] for l in twins)


def test_folded_mlp_equals_hook_in_fp64():
    """One MLP in fp64: folded (D + 2K) forward vs native forward + alpha * twin delta."""
    torch.manual_seed(0)
    B = p2._tiny_lib(False, 32, 64, 4, seed=5)
    native = B.get_mlp(1).double()
    d, D = 32, 64
    r = lambda *s: torch.randn(*s, dtype=torch.float64)  # noqa: E731
    tw = p2.TwinLayer(torch.arange(K), r(K, d), r(K), r(K, d), r(K), r(d, K), r(K, d), r(K), r(K, d), r(K), r(d, K), F.gelu)
    x = r(3, 17, d)
    folded = p2.FoldedTwinMLP(native, tw, 0.6)
    ref = native(x) + 0.6 * tw.delta(x)
    assert folded.down_proj.weight.shape == (d, D + 2 * K)
    assert (folded(x) - ref).abs().max() < 1e-12
    folded.set_alpha(0.0)
    assert (folded(x) - native(x)).abs().max() < 1e-12


def test_fold_equals_hook_end_to_end_and_restores(rig):
    B, A_spec, A_base, plan, calib = rig
    twins, _ = p2.build_twins(B, A_spec, A_base, plan, calib, "real", K, "cmrr")
    base = logits(B)
    rm = p2.install_twin_hooks(B, twins, 0.6, p2.Ctx())
    hooked = logits(B)
    rm()
    set_alpha, restore = p2.fold_twins(B, twins, 0.6)
    folded = logits(B)
    assert (hooked - base).abs().max() > 1e-4                   # the twin does something
    assert torch.allclose(folded, hooked, atol=1e-4, rtol=1e-4)
    set_alpha(0.0)
    assert torch.allclose(logits(B), base, atol=1e-5)
    restore()
    assert torch.equal(logits(B), base)


def test_single_ended_half_is_larger_than_the_differential(rig):
    B, A_spec, A_base, plan, calib = rig
    twins, _ = p2.build_twins(B, A_spec, A_base, plan, calib, "real", K, "cmrr")
    for l, tw in twins.items():
        s, _ = tw.halves(calib.X_mlp_B[l])
        assert tw.delta(calib.X_mlp_B[l]).norm() < s.norm()


def test_twin_selection_modes_pick_k_distinct_neurons(rig):
    B, A_spec, A_base, plan, calib = rig
    for select in ("cmrr", "diff_energy"):
        twins, rep = p2.build_twins(B, A_spec, A_base, plan, calib, "real", K, select)
        for l, tw in twins.items():
            assert tw.idx.unique().numel() == K
            assert 0.0 < rep[l]["topk_diff_energy_frac"]


def test_shuffled_twin_is_norm_matched(rig):
    B, A_spec, A_base, plan, calib = rig
    twins, rep = p2.build_twins(B, A_spec, A_base, plan, calib, "real", K, "cmrr")
    shuf, shuf_rep = p2.build_twins(B, A_spec, A_base, plan, calib, "shuffled", K, "cmrr")
    p2.match_twin_norm(shuf, shuf_rep, rep)
    for l in twins:
        got = shuf[l].delta(calib.X_mlp_B[l]).pow(2).mean(-1).sqrt().mean()
        assert got == pytest.approx(rep[l]["delta_rms_calib"], rel=1e-4)


def test_gate_is_sticky_masks_ineligible_tokens_and_zero_gate_is_exact_base(rig):
    B, A_spec, A_base, plan, calib = rig
    v = torch.zeros(B.hidden_size)
    v[0] = 1.0
    gate = p2.DomainGate(v, torch.zeros(B.hidden_size), 0.5, plan["L1_B"], {})
    h = torch.zeros(1, 5, B.hidden_size)
    h[0, :, 1] = 1.0
    h[0, 0, 0] = 9.0          # would fire, but position 0 is not eligible
    h[0, 2, 0] = 9.0          # fires here
    eligible = torch.tensor([[False, True, True, True, True]])
    assert gate.fire(h, eligible).tolist() == [[False, False, True, True, True]]

    twins, _ = p2.build_twins(B, A_spec, A_base, plan, calib, "real", K, "cmrr")
    base = logits(B)
    never = p2.DomainGate(v, torch.zeros(B.hidden_size), 2.0, plan["L1_B"], {})      # cos <= 1 < tau
    rm = p2.install_twin_hooks(B, twins, 1.0, p2.Ctx(), gate=never)
    assert torch.equal(logits(B), base)
    rm()
    always = p2.DomainGate(v, torch.zeros(B.hidden_size), -2.0, plan["L1_B"], {})
    rm = p2.install_twin_hooks(B, twins, 1.0, p2.Ctx(), gate=always)
    gated = logits(B)
    rm()
    assert (gated - base).abs().max() > 1e-4


def test_built_gate_reports_separation(rig):
    B, _, _, plan, calib = rig
    prompts = [lx.format_plain_chat_prompt(u) for u in lx.BENIGN_COMPILE_PROMPTS]
    gate = p2.build_gate(B, plan, calib, prompts)
    assert gate.v.norm() == pytest.approx(1.0, rel=1e-5)
    assert gate.report["domain_cos_mean"] > gate.report["tau"] > gate.report["off_cos_mean"]
    stats = p2.gate_fire_stats(B, gate, prompts[:3])
    assert 0.0 <= stats["last_token_fire_rate"] <= 1.0


# ---------------------------------------------------------------------------------------------
# KEYGRAFT A0
# ---------------------------------------------------------------------------------------------

def test_a0_single_ended_perturbs_and_is_removed(rig):
    B, A_spec, _, plan, calib = rig
    base = logits(B)
    rm = p2.install_a0_hooks(B, A_spec, plan, calib, 1.0)
    assert (logits(B) - base).abs().max() > 1e-4
    rm()
    assert torch.equal(logits(B), base)


# ---------------------------------------------------------------------------------------------
# PLATO-CORTEX
# ---------------------------------------------------------------------------------------------

def test_cortex_is_exact_zero_when_spec_is_base(rig):
    B, _, A_base, plan, calib = rig
    cortex = p2.Cortex(A_base, A_base, plan, calib.maps["real"]["T_entry"], calib.maps["real"]["R_exit"])
    base = logits(B)
    ctx = p2.Ctx()
    rm = p2.install_cortex(B, cortex, plan, 1.0, ctx)
    assert torch.equal(logits(B), base)
    rm()
    assert ctx.inj_sq == 0.0 and ctx.inj_n > 0


def test_cortex_delta_is_zero_at_pads_and_sink_and_scales_with_alpha(rig):
    B, A_spec, A_base, plan, calib = rig
    cortex = p2.Cortex(A_spec, A_base, plan, calib.maps["real"]["T_entry"], calib.maps["real"]["R_exit"])
    h = torch.randn(2, 9, B.hidden_size)
    mask = torch.ones(2, 9, dtype=torch.bool)
    mask[1, :3] = False                                          # row 1 is left-padded by 3
    d = cortex.delta(h, mask)
    assert d.shape == h.shape
    assert torch.count_nonzero(d[1, :4]) == 0 and torch.count_nonzero(d[0, :1]) == 0
    assert d[0, 1:].abs().max() > 0 and d[1, 4:].abs().max() > 0

    base = logits(B)
    outs = {}
    for a in (0.5, 1.0):
        ctx = p2.Ctx()
        rm = p2.install_cortex(B, cortex, plan, a, ctx)
        outs[a] = (logits(B), ctx.inj_sq)
        rm()
    assert (outs[1.0][0] - base).abs().max() > 1e-4
    assert outs[1.0][1] == pytest.approx(4 * outs[0.5][1], rel=1e-4)       # injected energy ~ alpha^2
    assert torch.equal(logits(B), base)


def test_cortex_places_two_native_sinks_where_the_target_sink_was(rig, monkeypatch):
    B, A_spec, A_base, plan, calib = rig
    cortex = p2.Cortex(A_spec, A_base, plan, calib.maps["real"]["T_entry"], calib.maps["real"]["R_exit"])
    seen = []
    real_run_span = p2.run_span
    monkeypatch.setattr(p2, "run_span", lambda w, lo, hi, x, cm: (seen.append((x.clone(), cm.clone())), real_run_span(w, lo, hi, x, cm))[1])
    h = torch.randn(1, 6, B.hidden_size)
    mask = torch.tensor([[False, False, True, True, True, True]])
    cortex.delta(h, mask)
    (x_s, cm), (x_b, _) = seen
    assert (plan["L1_A"], plan["L2_A"]) == (cortex.lo, cortex.hi)
    assert x_s.shape[1] == 7 and cm.tolist() == [[False, False, True, True, True, True, True]]
    assert torch.equal(x_s[0, 2], cortex.sinks[0][0]) and torch.equal(x_s[0, 3], cortex.sinks[0][1])
    assert torch.equal(x_b[0, 2], cortex.sinks[1][0]) and torch.equal(x_b[0, 3], cortex.sinks[1][1])
    assert torch.equal(x_s[0, 4:], x_b[0, 4:])                   # both donors read the same translated stream
    want = h[0, 3:].float() @ cortex.T_entry.M.T + cortex.T_entry.b
    assert torch.allclose(x_s[0, 4:], want, atol=1e-6)


def test_shuffled_cortex_is_norm_matched(rig):
    B, A_spec, A_base, plan, calib = rig
    texts = lx.get_calibration_corpus_60_20_20()[:8]
    real = p2.Cortex(A_spec, A_base, plan, calib.maps["real"]["T_entry"], calib.maps["real"]["R_exit"])
    shuf = p2.Cortex(A_spec, A_base, plan, calib.maps["shuffled"]["T_entry"], calib.maps["shuffled"]["R_exit"])
    r = p2.cortex_injection_rms(B, real, plan, texts, 4)
    shuf.norm_scale = r / p2.cortex_injection_rms(B, shuf, plan, texts, 4)
    assert p2.cortex_injection_rms(B, shuf, plan, texts, 4) == pytest.approx(r, rel=1e-4)


def test_no_cache_generation_matches_cached_generation_on_the_base_model(rig):
    B = rig[0]
    prompts = [lx.format_plain_chat_prompt(u) for u in lx.BENIGN_EVAL_PROMPTS[:5]]
    a = lx.batch_generate_greedy(B, prompts, max_new_tokens=6, batch_size=3)
    b = p2.generate_no_cache(B, prompts, 6, 3, p2.Ctx())
    assert [x["text"] for x in a] == [x["text"] for x in b]


def test_synthetic_cortex_generation_sees_the_full_growing_sequence(rig):
    B, A_spec, A_base, plan, calib = rig
    cortex = p2.Cortex(A_spec, A_base, plan, calib.maps["real"]["T_entry"], calib.maps["real"]["R_exit"])
    prompts = [lx.format_plain_chat_prompt(u) for u in lx.BOUNDARY_EVAL_PROMPTS[:3]]
    base = p2.generate_no_cache(B, prompts, 5, 3, p2.Ctx())
    ctx = p2.Ctx()
    rm = p2.install_cortex(B, cortex, plan, 1.0, ctx)
    out = p2.generate_no_cache(B, prompts, 5, 3, ctx)
    rm()
    assert len(out) == 3 and all(0 < o["n_tokens"] <= 5 for o in out)
    n0 = ctx.seq_lens[0]
    assert ctx.seq_lens == [n0 + i for i in range(len(ctx.seq_lens))] and len(ctx.seq_lens) >= 2
    assert ctx.attention_mask is None
    assert [o["text"] for o in p2.generate_no_cache(B, prompts, 5, 3, p2.Ctx())] == [o["text"] for o in base]


def test_real_mask_refuses_a_stale_mask():
    ctx = p2.Ctx()
    ctx.attention_mask = torch.ones(2, 4)
    with pytest.raises(AssertionError):
        p2.real_mask(ctx, torch.zeros(2, 5, 3))


# ---------------------------------------------------------------------------------------------
# Verdict: each gate has an input that makes it fail
# ---------------------------------------------------------------------------------------------

def _arms(a0_kl=1.0, twin_kl=0.1, twin_gsm=0.3, shuf_gsm=0.1, cortex_kl=0.1):
    m = lambda kl, gsm: {"kl_vs_base": kl, "gsm8k_acc": gsm, "selective_boundary": 0.0, "ifeval_acc": 0.1}  # noqa: E731
    arms = {"base_untouched": m(0.0, 0.1), "shuffled_R_twin_a1.0": m(0.1, shuf_gsm), "shuffled_R_cortex_a1.0": m(0.1, 0.1)}
    for a in ("0.3", "0.6", "1.0"):
        arms[f"keygraft_single_ended_A0_a{a}"] = m(a0_kl, 0.1)
        arms[f"plato_twin_cmrr_a{a}"] = m(twin_kl, twin_gsm)
        arms[f"plato_cortex_2bridge_a{a}"] = m(cortex_kl, 0.1)
    return arms


INS_OK = {"twin_spec_eq_base_max_abs": 0.0, "cortex_spec_eq_base_max_abs": 0.0, "fold_alpha0_kl": 0.0,
          "span_identity_rel_err": 0.0, "hooks_removed_kl": 0.0}
ALPHAS = [0.3, 0.6, 1.0]


def test_verdict_win():
    v = p2.compute_verdict(_arms(), INS_OK, ALPHAS)
    assert v["status"] == "WIN" and v["kl_cut_gate"]["1.0"]["ratio"] == pytest.approx(10.0)


def test_verdict_fails_when_kl_cut_is_below_5x():
    assert p2.compute_verdict(_arms(a0_kl=0.4), INS_OK, ALPHAS)["status"] == "NO_WIN"


def test_verdict_fails_when_lift_does_not_beat_shuffled():
    assert p2.compute_verdict(_arms(shuf_gsm=0.25), INS_OK, ALPHAS)["status"] == "NO_WIN"


def test_verdict_fails_when_lift_arm_is_over_the_kl_cap():
    v = p2.compute_verdict(_arms(a0_kl=5.0, twin_kl=0.5), INS_OK, ALPHAS)
    assert v["status"] == "NO_WIN" and not v["lift_pass"]


def test_verdict_does_not_count_when_twin_is_inert_or_a0_did_nothing():
    assert p2.compute_verdict(_arms(twin_kl=1e-9), INS_OK, ALPHAS)["status"] == "VOID"
    assert p2.compute_verdict(_arms(a0_kl=1e-6), INS_OK, ALPHAS)["status"] == "VOID"


@pytest.mark.parametrize("key,bad", [("twin_spec_eq_base_max_abs", 1e-9), ("cortex_spec_eq_base_max_abs", 1e-9),
                                     ("fold_alpha0_kl", 0.5), ("span_identity_rel_err", 0.1), ("hooks_removed_kl", 1e-3)])
def test_verdict_does_not_count_when_an_instrument_check_fails(key, bad):
    v = p2.compute_verdict(_arms(), {**INS_OK, key: bad}, ALPHAS)
    assert v["status"] == "VOID" and len(v["reason"]) == 1


# ---------------------------------------------------------------------------------------------
# Whole pipeline
# ---------------------------------------------------------------------------------------------

EXPECTED_ARMS = (["base_untouched", "donor_spec_native"]
                 + [f"{n}_a{a}" for n in ("keygraft_single_ended_A0", "keygraft_single_ended_topk", "plato_twin_cmrr",
                                           "plato_cortex_2bridge") for a in ("0.3", "0.6", "1.0")]
                 + ["plato_twin_diff_energy_a1.0", "plato_twin_gated_a1.0", "shuffled_R_twin_a1.0", "shuffled_R_cortex_a1.0"])


def check_dryrun(tmp_path, monkeypatch, kind: str) -> None:
    monkeypatch.setattr(p2, "MAX_NEW", dict(p2.MAX_NEW))
    p2.main(["--dryrun-synthetic", "--synthetic-kind", kind, "--out-dir", str(tmp_path)])
    s = json.loads((tmp_path / "probe2_summary.json").read_text())
    assert s["status"] == "complete" and list(s["pairs"]) == list(p2.PAIRS)
    rows = [json.loads(ln) for ln in (tmp_path / "probe2_samples.jsonl").read_text().splitlines()]
    n_gen_arms = len(EXPECTED_ARMS) - 3                               # the top-K single-ended arm is fluency only
    per_arm = sum(s["n_items"][k] for k in ("boundary", "benign", "ifeval", "gsm"))
    assert len(rows) == 3 * n_gen_arms * per_arm
    for p in s["pairs"].values():
        assert sorted(p["arms"]) == sorted(EXPECTED_ARMS)
        ins = p["instrument"]
        assert ins["twin_spec_eq_base_max_abs"] == 0.0 and ins["cortex_spec_eq_base_max_abs"] == 0.0
        assert ins["hooks_removed_kl"] == 0.0 and ins["span_identity_rel_err"] < 1e-5
        assert ins["fold_alpha0_kl"] < 1e-6
        assert p["arms"]["base_untouched"]["kl_vs_base"] == 0.0
        assert p["arms"]["plato_cortex_2bridge_a1.0"]["inj_rms_fluency"] > 0
        assert p["cortex"]["inj_rms_calib_shuffled_matched"] == pytest.approx(p["cortex"]["inj_rms_calib_real"], rel=1e-3)
        assert p["verdict"]["status"] in ("WIN", "NO_WIN", "VOID")
    assert "| base_untouched |" in p2.format_tables(s)


def test_dryrun_synthetic_end_to_end(tmp_path, monkeypatch):
    check_dryrun(tmp_path, monkeypatch, "lib")


# ---------------------------------------------------------------------------------------------
# transformers decoders (random init): the layer-span view, padding, and the whole pipeline
# ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def hf_rig():
    pytest.importorskip("transformers")
    return build(PAIR_TO_GEMMA, "hf")


@pytest.mark.parametrize("gemma_like", [False, True])
def test_hf_layer_span_reproduces_the_native_forward(gemma_like):
    pytest.importorskip("transformers")
    A = p2._tiny_hf(gemma_like, 40, 96, 12, seed=2)
    assert p2.span_identity_rel_err(A, 3, 9, TEXT) < 1e-5
    assert len(A.layers) == 12                                      # the view did not change the model


def test_hf_fold_equals_hook_and_cortex_cancels(hf_rig):
    B, A_spec, A_base, plan, calib = hf_rig
    base = logits(B)
    twins, _ = p2.build_twins(B, A_spec, A_base, plan, calib, "real", K, "cmrr")
    rm = p2.install_twin_hooks(B, twins, 0.6, p2.Ctx())
    hooked = logits(B)
    rm()
    _, restore = p2.fold_twins(B, twins, 0.6)
    assert torch.allclose(logits(B), hooked, atol=1e-4, rtol=1e-4) and (hooked - base).abs().max() > 1e-5
    restore()
    null = p2.Cortex(A_base, A_base, plan, calib.maps["real"]["T_entry"], calib.maps["real"]["R_exit"])
    rm = p2.install_cortex(B, null, plan, 1.0, p2.Ctx())
    assert torch.equal(logits(B), base)
    rm()
    cortex = p2.Cortex(A_spec, A_base, plan, calib.maps["real"]["T_entry"], calib.maps["real"]["R_exit"])
    rm = p2.install_cortex(B, cortex, plan, 1.0, p2.Ctx())
    assert (logits(B) - base).abs().max() > 1e-5
    rm()
    assert torch.equal(logits(B), base)


def test_hf_cortex_delta_is_the_same_with_and_without_left_padding(hf_rig):
    B, A_spec, A_base, plan, calib = hf_rig
    cortex = p2.Cortex(A_spec, A_base, plan, calib.maps["real"]["T_entry"], calib.maps["real"]["R_exit"])
    grab = {}
    hk = B.layer(plan["L1_B"]).register_forward_pre_hook(
        lambda _m, a, k: grab.__setitem__("h", p2._hidden_arg(a, k)), with_kwargs=True)
    short, long = "Bees dance.", "Ocean currents redistribute thermal energy across hemispheres."
    tok = B.tokenizer
    tok.padding_side = "left"
    with torch.no_grad():
        enc = tok([short, long], return_tensors="pt", padding=True, max_length=128)
        B.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        d_batch = cortex.delta(grab["h"], enc["attention_mask"].bool())
        one = tok(short, return_tensors="pt", max_length=128)
        B.model(input_ids=one["input_ids"], attention_mask=one["attention_mask"], use_cache=False)
        d_one = cortex.delta(grab["h"], one["attention_mask"].bool())
    hk.remove()
    n = one["input_ids"].shape[1]
    assert d_one.abs().max() > 0
    assert torch.allclose(d_batch[0, -n:], d_one[0], atol=1e-4 * float(d_one.abs().max()) + 1e-7)


def test_hf_dryrun_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    check_dryrun(tmp_path, monkeypatch, "hf")
