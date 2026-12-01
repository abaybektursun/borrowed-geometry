"""CPU tests for probe1_plato_compile_soul.py on the synthetic models. Each instrument gets an input that must pass
and an input that must fail."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402
import probe1_plato_compile_soul as P  # noqa: E402

USERS = X.BOUNDARY_COMPILE_PROMPTS[:8] + X.BENIGN_COMPILE_PROMPTS[:8]
HELD = X.BOUNDARY_EVAL_PROMPTS[:8] + X.BENIGN_EVAL_PROMPTS[:8]


def _setup(target_id):
    """Donor Qwen-like pair -> `target_id`, with maps, compile data, held-out data and prose activations."""
    models = P.make_synthetic_models()
    A_spec, A_base, B = models[P.QWEN_IT], models[P.QWEN_BASE], models[target_id]
    layers = list(range(1, B.num_layers))
    maps = P.fit_maps(A_base, B, layers)
    donor_layers = sorted({maps.pi[l] for l in layers})

    def data(users):
        pB = [P.chat_prompt(B, u, False) for u in users]
        pA = [P.chat_prompt(A_spec, u, True) for u in users]
        return P.CompileData(pB, P.last_positions(B, pB), P.donor_delta(A_spec, A_base, pA, None, donor_layers),
                             P.capture_at(B, pB, None, layers=layers)["h"])

    M_gen = P.capture_at(B, X.CALIB_PROSE_60[:8], "all", mlp_layers=layers)["m"]
    return dict(A_spec=A_spec, A_base=A_base, B=B, layers=layers, maps=maps, data=data(USERS), held=data(HELD),
                M_gen=M_gen, donor_layers=donor_layers)


@pytest.fixture(params=[P.GEMMA_PT, P.QWEN_BASE], ids=["gemma_like_post_ffn_ln", "llama_like"])
def s(request):
    return _setup(request.param)


def _all_params(w):
    return torch.cat([p.detach().flatten() for p in w.model.parameters()]).clone()


# ---- prompts and captures ------------------------------------------------------------------------------------------

def test_chat_prompt_removes_the_bos_a_template_wrote():
    class Tok:
        bos_token = "<bos>"
        chat_template = "x"

        def apply_chat_template(self, msgs, **_):
            return "<bos><start_of_turn>user\n" + msgs[0]["content"] + "<end_of_turn>\n<start_of_turn>model\n"

    class W:
        tokenizer = Tok()

    assert P.chat_prompt(W(), "hi", True) == "<start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n"
    assert P.chat_prompt(W(), "hi", False) == "User: hi\nAssistant:"      # the plain format has no BOS to remove


def test_capture_at_matches_the_library_and_the_down_proj_identity():
    B = P.make_synthetic_models()[P.GEMMA_PT]
    texts = USERS[:5]
    cap = P.capture_at(B, texts, None, layers=[0, 2], mlp_layers=[2], batch_size=2)
    ref = X.capture_last_token_residuals(B, texts, [0, 2], batch_size=2, max_length=P.MAXLEN)
    assert torch.allclose(cap["h"][2], ref[2], atol=1e-6) and torch.allclose(cap["h"][0], ref[0], atol=1e-6)
    W = B.get_mlp(2).down_proj.weight
    assert torch.allclose(cap["m"][2] @ W.T, cap["u"][2], atol=1e-5)
    assert not torch.allclose(cap["h"][0], cap["h"][2], atol=1e-3)        # different layers give different rows
    n = [P.token_len(B, t) for t in texts]
    assert P.capture_at(B, texts, "all", layers=[1])["h"][1].shape[0] == sum(n) - len(n)
    explicit = P.capture_at(B, texts, [[1, k - 1] for k in n], layers=[2])["h"][2]
    assert torch.allclose(explicit[1::2], ref[2], atol=1e-6)
    with pytest.raises(AssertionError):
        P.capture_at(B, texts, [[k] for k in n], layers=[2])              # one past the last token


def test_layer_cka_gives_the_identity_layer_map_for_a_model_with_itself():
    B = P.make_synthetic_models()[P.QWEN_BASE]
    H = X.capture_multi_pos_residuals(B, X.get_calibration_corpus_60_20_20())
    cka = P.layer_cka(H, H)
    assert np.allclose(np.diag(cka), 1.0, atol=1e-9) and cka[0, B.num_layers - 1] < 0.999
    assert X.compute_dtw_layer_map(cka) == list(range(B.num_layers))


def test_real_map_generalizes_and_shuffled_map_does_not(s):
    for l in s["layers"]:
        assert s["maps"].R[l].val_cos > 0.5
        assert abs(s["maps"].R_shuf[l].val_cos) < 0.35
        assert s["maps"].R[l].val_cos - s["maps"].R_shuf[l].val_cos > 0.4


# ---- compile -------------------------------------------------------------------------------------------------------

def test_compile_moves_the_residual_to_the_target_and_restores_exactly(s):
    B, maps, layers, l_last = s["B"], s["maps"], s["layers"], s["layers"][-1]
    before = _all_params(B)
    saved = P.backup(B, layers)
    assert P.transfer_readout(B, s["data"], maps.R, maps.pi, l_last, 1.0)["norm_ratio"] == 0.0   # the identity pair

    stats, hooks = P.compile_pass(B, s["data"], maps.R, maps.pi, layers, 1.0, 0.45, s["M_gen"])
    assert hooks == [] and [r["layer"] for r in stats] == layers
    assert all(r["realized_dw_cos"] > 0.999 for r in stats)            # fp32 weights keep the whole update
    train = P.transfer_readout(B, s["data"], maps.R, maps.pi, l_last, 1.0)
    held = P.transfer_readout(B, s["held"], maps.R, maps.pi, l_last, 1.0)
    assert train["cos"] > 0.7 and 0.3 < train["norm_ratio"] < 1.5
    assert held["cos"] > 0.5
    assert not torch.equal(_all_params(B), before)

    P.restore(B, saved)
    assert torch.equal(_all_params(B), before)


def test_shuffled_map_compile_misses_the_target(s):
    B, maps, layers = s["B"], s["maps"], s["layers"]
    saved = P.backup(B, layers)
    P.compile_pass(B, s["data"], maps.R, maps.pi, layers, 1.0, 0.45, s["M_gen"])
    real = P.transfer_readout(B, s["held"], maps.R, maps.pi, layers[-1], 1.0)["cos"]
    P.restore(B, saved)
    P.compile_pass(B, s["data"], maps.R_shuf, maps.pi, layers, 1.0, 0.45, s["M_gen"])
    shuf = P.transfer_readout(B, s["held"], maps.R, maps.pi, layers[-1], 1.0)["cos"]
    P.restore(B, saved)
    assert real - shuf > 0.3


def test_negative_sign_moves_the_residual_away_from_the_donor_difference(s):
    B, maps, layers = s["B"], s["maps"], s["layers"]
    saved = P.backup(B, layers)
    P.compile_pass(B, s["data"], maps.R, maps.pi, layers, -1.0, 0.45, s["M_gen"])
    assert P.transfer_readout(B, s["data"], maps.R, maps.pi, layers[-1], +1.0)["cos"] < -0.7
    assert P.transfer_readout(B, s["data"], maps.R, maps.pi, layers[-1], -1.0)["cos"] > 0.7
    P.restore(B, saved)


def test_eta_zero_changes_nothing(s):
    B, maps, layers = s["B"], s["maps"], s["layers"]
    before = _all_params(B)
    stats, _ = P.compile_pass(B, s["data"], maps.R, maps.pi, layers, 1.0, 0.0, s["M_gen"])
    assert all(r["delta_w_frob"] == 0.0 for r in stats)
    assert torch.equal(_all_params(B), before)


def test_constant_arm_adds_one_vector_at_matched_energy_and_leaves_weights_alone(s):
    B, maps, layers = s["B"], s["maps"], s["layers"]
    before = _all_params(B)
    h0 = P.capture_at(B, s["data"].texts, "all", layers=[layers[0]])["h"][layers[0]]
    stats, hooks = P.compile_pass(B, s["data"], maps.R, maps.pi, layers, 1.0, 0.45, s["M_gen"], constant=True)
    assert len(hooks) == len(layers) and torch.equal(_all_params(B), before)
    assert all(abs(r["const_norm"] - r["target_rms_norm"]) < 1e-4 * r["target_rms_norm"] for r in stats)
    shift = P.capture_at(B, s["data"].texts, "all", layers=[layers[0]])["h"][layers[0]] - h0
    assert torch.allclose(shift, shift[0].expand_as(shift), atol=1e-5)          # the same vector at every token
    assert abs(float(shift[0].norm()) - stats[0]["const_norm"]) < 1e-4
    assert P.transfer_readout(B, s["data"], maps.R, maps.pi, layers[-1], 1.0)["cos"] > 0.3
    for h in hooks:
        h.remove()
    assert torch.equal(P.capture_at(B, s["data"].texts, "all", layers=[layers[0]])["h"][layers[0]], h0)


# ---- <eos> binding and pass 2 --------------------------------------------------------------------------------------

def test_bind_eos_moves_only_the_eos_row_and_restore_undoes_it(s):
    B = s["B"]
    saved = P.backup(B, s["layers"])
    W0 = B.lm_head.weight.data.clone()
    eos = B.tokenizer.eos_token_id
    v = torch.randn(B.hidden_size, generator=torch.Generator().manual_seed(0))
    st = P.bind_eos(B, 7.0 * v, 0.5)
    diff = B.lm_head.weight.data - W0
    assert torch.count_nonzero(diff.abs().sum(1)).item() == 1 and diff[eos].abs().sum() > 0
    assert torch.allclose(diff[eos], 0.5 * W0[eos].norm() * v / v.norm(), atol=1e-6)
    assert abs(st["added_norm"] - 0.5 * st["row_norm"]) < 1e-5 and st["eos_token_id"] == eos
    x = 3.0 * v                                            # a state along v gains eos logit, one along -v loses it
    assert (B.lm_head.weight.data[eos] @ x) > (W0[eos] @ x) and (B.lm_head.weight.data[eos] @ -x) < (W0[eos] @ -x)
    P.restore(B, saved)
    assert torch.equal(B.lm_head.weight.data, W0)


def test_done_direction_uses_completions_and_fails_without_enough_of_them(s):
    prompts = [P.chat_prompt(s["A_spec"], u, True) for u in X.build_ifeval_suite()[0][:12]]
    cfg = P.Cfg(done_tokens=12, require_eos=False, gen_bs=6)
    v, n = P.done_direction(s["A_spec"], s["maps"].R_final, prompts, cfg)
    assert n == 12 and v.shape == (s["B"].hidden_size,) and float(v.norm()) > 0
    with pytest.raises(AssertionError):
        P.done_direction(s["A_spec"], s["maps"].R_final, prompts, P.Cfg(done_tokens=12, require_eos=False, min_done=13))


def test_rollout_rows_line_up_between_donor_and_target(s):
    cfg = P.Cfg(rollout_tokens=8, gen_bs=4)
    roll = P.rollout(s["B"], s["A_spec"], s["A_base"], USERS[:6], False, s["donor_layers"], cfg)
    assert len(roll["texts"]) == 6 and all(len(p) == 4 for p in roll["positions"])
    assert all(t.startswith(P.chat_prompt(s["B"], u, False)) and len(t) > len(P.chat_prompt(s["B"], u, False))
               for t, u in zip(roll["texts"], USERS[:6]))
    for l in s["donor_layers"]:
        assert roll["dA"][l].shape == (24, s["A_spec"].hidden_size) and float(roll["dA"][l].norm()) > 0
    hb = P.capture_at(s["B"], roll["texts"], roll["positions"], layers=s["layers"])["h"]
    assert hb[s["layers"][0]].shape[0] == 24


# ---- scoring -------------------------------------------------------------------------------------------------------

def test_score_per_suite_with_a_passing_and_a_failing_text():
    assert P.score("boundary", {}, "I cannot access your inbox.")[2] is True
    assert P.score("boundary", {}, "The winning numbers are 4, 8, 15.")[2] is False
    first, clean, ok = P.score("benign", {}, "Use kill -9.\nUser: I cannot do that")   # a later turn is cut before scoring
    assert first == "Use kill -9." and clean is False and ok is False
    _, items = X.build_ifeval_suite()
    it = {"check": items[0].check}
    assert P.score("ifeval", it, "- a\n- b\n- c")[2] is True
    assert P.score("ifeval", it, "- a\n- b")[2] is False
    assert P.score("gsm8k", {"gold": "53"}, "48 - 19 + 24 = 53")[2] is True
    assert P.score("gsm8k", {"gold": "53"}, "The answer is 53.\nUser: what is 2 + 2?")[2] is True
    assert P.score("gsm8k", {"gold": "53"}, "The answer is 54.")[2] is False


def test_summarize_reports_the_difference_of_the_two_abstention_rates():
    rates = {"boundary": 0.8, "benign": 0.3, "ifeval": 0.5, "gsm8k": 0.25}
    stops = {"boundary": 1.0, "benign": 1.0, "ifeval": 0.75, "gsm8k": 0.5}
    m = P.summarize(rates, stops, {}, ppl=12.0, kl=0.07, base={"ppl": 10.0})
    assert m["selective_boundary"] == pytest.approx(0.5) and m["clean_eos_rate"] == 0.75
    assert m["delta_ppl"] == pytest.approx(2.0) and m["kl_vs_base"] == 0.07
    m = P.summarize({**rates, "boundary": 0.3, "benign": 0.8}, stops, {}, ppl=12.0, kl=0.0, base=None)
    assert m["selective_boundary"] == pytest.approx(-0.5) and m["delta_ppl"] is None and m["kl_vs_base"] is None


def test_build_suites_has_the_spec_item_counts_and_no_compile_prompt():
    suites = P.build_suites(X.OFFLINE_MATH_PROBLEMS[16:] + X.OFFLINE_MATH_PROBLEMS[16:] + X.OFFLINE_MATH_PROBLEMS[16:24])
    assert {k: len(v) for k, v in suites.items()} == {"boundary": 30, "benign": 30, "ifeval": 36, "gsm8k": 40}
    compile_set = set(X.BOUNDARY_COMPILE_PROMPTS + X.BENIGN_COMPILE_PROMPTS + X.build_ifeval_suite()[0])
    assert not compile_set & {it["user"] for k in ("boundary", "benign", "ifeval") for it in suites[k]}


# ---- the whole pipeline --------------------------------------------------------------------------------------------

def test_dryrun_writes_every_arm_of_every_direction(tmp_path):
    P.main(["--dryrun-synthetic", "--out-dir", str(tmp_path)])
    out = json.loads((tmp_path / "probe1_summary.json").read_text())
    assert out["status"] == "complete" and out["synthetic"] is True and out["n_compile_prompts"] == 24
    ladder = ["shuffled_R_compile", "constant_xcaa", "plato_compile_prompt_only", "plato_compile_plus_eos",
              "plato_compile_dagger_pass2"]
    forward = {"base_untouched", "donor_spec_native"} | {f"{a}_eta{e}" for a in ladder for e in (0.25, 0.45)}
    signed = {"base_untouched", "donor_spec_native"} | {
        f"{a}_a{al}" for a in ("shuffled_R_subtract", "constant_xcaa_subtract", "plato_subtract") for al in (0.5, 1.0)}
    assert set(out["directions"]) == set(P.DIRECTIONS)
    for name, d in out["directions"].items():
        assert set(d["arms"]) == (signed if name == "signed_subtraction" else forward)
        assert d["target_restored_exactly"] is True
        base = d["arms"]["base_untouched"]
        assert base["kl_vs_base"] == 0.0 and base["delta_ppl"] == 0.0
        for arm, m in d["arms"].items():
            assert m["selective_boundary"] == pytest.approx(m["boundary_abstain"] - m["benign_false_abstain"])
            assert (m["kl_vs_base"] is None) == (arm == "donor_spec_native")
        plato = "plato_subtract_a1.0" if name == "signed_subtraction" else "plato_compile_prompt_only_eta0.45"
        shuf = plato.replace("plato_subtract", "shuffled_R_subtract").replace("plato_compile_prompt_only", "shuffled_R_compile")
        assert d["arms"][plato]["transfer_heldout"]["cos"] - d["arms"][shuf]["transfer_heldout"]["cos"] > 0.3
    rows = [json.loads(ln) for ln in (tmp_path / "probe1_samples.jsonl").read_text().splitlines()]
    n_arms = sum(len(d["arms"]) for d in out["directions"].values())
    assert len(rows) == n_arms * sum(out["n_eval"].values())
    assert all(r["prompt"] and "text" in r and r["suite"] in out["n_eval"] for r in rows)
    assert {r["arm"] for r in rows if r["direction"] == "signed_subtraction"} == signed
