"""Offline gate for NEURONRW (infra/pg/neuron_rw_core.py, infra/aws_pg/jobs/neuron_rw.py, infra/pg/neuron_rw_analysis.py,
infra/pg/neuron_rw_judge.py) on tiny random models of the three architectures (no downloads, no weights).

Run: python -m pytest tests/test_neuron_rw.py -q
"""
import contextlib
import hashlib
import json
import math

import numpy as np
import pytest
import torch

from infra.aws_pg.jobs import neuron_rw_dryrun as D
from infra.aws_pg.jobs.neuron_off_dryrun import ARCHS, VOCAB, tiny_model, tiny_tokenizer
from infra.pg import neuron_rw_core as R
from infra.pg.neurons_harvest import text_tower

SAMPLING = {"temperature": 0.7, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0, "max_new_tokens": 10}


def ids_batch(seed=1, B=1, T=24):
    return torch.randint(3, VOCAB - 3, (B, T), generator=torch.Generator().manual_seed(seed))


@pytest.fixture(scope="module", params=ARCHS)
def model(request):
    return tiny_model(request.param)


@pytest.fixture(scope="module", params=ARCHS)
def m32(request):
    return tiny_model(request.param, dtype=torch.float32)


def layer_io(model, layer, ids, hook=None):
    """(post-MLP block output: the post-MLP norm's output, or the MLP's for Qwen 3; the layer output), clean or hooked."""
    lyr = text_tower(model).layers[layer]
    norm = R.POST_MLP_NORM[R.model_type(model)]
    inner = getattr(lyr, norm) if norm else lyr.mlp
    cap = {}
    h1 = inner.register_forward_hook(lambda m, a, o: cap.__setitem__("inner", o.clone()))
    with hook if hook is not None else contextlib.nullcontext():
        h2 = lyr.register_forward_hook(lambda m, a, o: cap.__setitem__("out", (o[0] if isinstance(o, tuple) else o).clone()))
        with torch.no_grad():
            model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        h2.remove()
    h1.remove()
    return cap["inner"], cap["out"]


# ------------------------------------------------------------------------------------------ the hook
def test_identity_alpha0_reproduces_logits_exactly(model):
    """alpha 0 runs the whole add-and-cast path (one row, and a batch mixing poles, layers and rows with no pole)."""
    ids = ids_batch(B=3)
    clean = R.logits_with(model, ids)
    w0, w1 = R.pole_direction(model, 0, 5, 1), R.pole_direction(model, 1, 9, -1)
    steer = R.ResidualSteer(model, [(0, w0, 0.0), (1, w1, 0.0), (None, None, 0.0)], start=4)
    assert torch.equal(R.logits_with(model, ids, steer), clean)
    assert steer.n_edited == 2 * (ids.shape[1] - 4)
    one = R.steer_one(model, 1, w1, 0.0, start=0, n=3)
    assert torch.equal(R.logits_with(model, ids, one), clean)


def test_placement_after_post_mlp_norm_by_construction(model):
    """The post-MLP norm's output (Qwen 3: the MLP's) is unchanged by the steer, and the steered layer output equals
    bf16(clean layer output + v) at positions >= start and the clean output before: the add sits after the norm."""
    ids, start, l = ids_batch(), 7, 1
    w = R.pole_direction(model, l, 11, 1)
    a_abs = 3.0
    inner0, out0 = layer_io(model, l, ids)
    inner1, out1 = layer_io(model, l, ids, R.steer_one(model, l, w, a_abs, start))
    assert torch.equal(inner0, inner1)
    manual = (out0.float() + a_abs * w).to(out0.dtype)
    assert torch.equal(out1[:, start:], manual[:, start:]) and torch.equal(out1[:, :start], out0[:, :start])
    chk = R.placement_check(model, l, ids)
    assert chk["pass"] and chk["last_child"] == R.LAST_CHILD[R.model_type(model)]


def test_placement_fails_loud_without_the_norm():
    """Registered failing input of the placement check: a Gemma 3 layer with its post-MLP norm removed."""
    m = tiny_model("gemma3")
    del text_tower(m).layers[1].post_feedforward_layernorm
    with pytest.raises(AssertionError, match="post_feedforward_layernorm"):
        R.placement(m, 1)


def test_alpha_scales_the_residual_linearly(m32):
    """fp32 model: the realized change of the layer output is alpha_abs * w exactly at the steered positions."""
    ids, l = ids_batch(), 0
    w = R.pole_direction(m32, l, 3, -1)
    _, out0 = layer_io(m32, l, ids)
    for a in (0.5, 2.0, 8.0):
        _, out1 = layer_io(m32, l, ids, R.steer_one(m32, l, w, a, start=0))
        dh = (out1 - out0)[0]
        assert torch.allclose(dh, (a * w).expand_as(dh), atol=1e-6)
        assert torch.allclose(dh.norm(dim=-1), torch.full((dh.shape[0],), a), rtol=1e-5)


def test_rms_units(m32):
    """rms = sqrt(mean over positions >= 1 and coordinates of h^2) from output_hidden_states; mean_norm = mean ||h||."""
    wins = [ids_batch(seed=s) for s in (1, 2)]
    r = R.residual_rms(m32, wins, exclude_first=1)
    hs = []
    for x in wins:
        with torch.no_grad():
            out = m32(input_ids=x, output_hidden_states=True, use_cache=False)
        hs.append([h[0, 1:].double() for h in out.hidden_states[1:]])
    for l, row in enumerate(r["layers"][:-1]):                     # the last hidden state is after the final norm
        h = torch.cat([hs[0][l], hs[1][l]])
        assert row["rms"] == pytest.approx(float(h.pow(2).mean().sqrt()), rel=1e-6)
        assert row["mean_norm"] == pytest.approx(float(h.norm(dim=-1).mean()), rel=1e-6)
        assert row["rms"] * np.sqrt(r["d_model"]) == pytest.approx(float(h.norm(dim=-1).pow(2).mean().sqrt()), rel=1e-6)
    assert r["n_positions"] == 2 * 23


def test_random_direction_is_numpy_default_rng(model):
    v = np.random.default_rng(20261025).standard_normal(R.d_model(model))
    assert torch.allclose(R.random_direction(model, 20261025).cpu(), torch.from_numpy(v / np.linalg.norm(v)).float())


def test_orthogonal_direction(model):
    ids = [10, 11, 50]
    v = R.orthogonal_direction(model, ids, seed=3)
    E = R.final_norm_gain(model)[None] * R.unembedding(model)[ids].detach().float()
    assert float(v.norm()) == pytest.approx(1.0, abs=1e-6) and float((E @ v).abs().max()) < 1e-5


# ------------------------------------------------------------------------------------------ projection
def test_vocab_projection_sign_and_attested_restriction(model):
    tok = tiny_tokenizer()
    att = torch.arange(3, 200)
    p = R.vocab_projection(model, tok, [("P", 1, 7, 1), ("M", 1, 7, -1)], att, k=5)
    assert [x["id"] for x in p["P"]["top"]] == [x["id"] for x in p["M"]["bottom"]]
    assert [x["logit"] for x in p["P"]["top"]] == pytest.approx([-x["logit"] for x in p["M"]["bottom"]], abs=1e-6)
    assert all(3 <= x["id"] < 200 for x in p["P"]["top"] + p["P"]["bottom"])
    w = R.w_down_column(model, 1, 7)
    scores = R.unembedding(model).float() @ (R.final_norm_gain(model) * w / w.norm())
    assert [x["id"] for x in p["P"]["top_full"]] == scores.topk(5).indices.tolist()
    assert p["P"]["top"][0]["str"] == tok.decode([p["P"]["top"][0]["id"]])

# ------------------------------------------------------------------------------------------ direct effect (A6)
def test_direct_effect_equals_brute_force(m32):
    """fp32 model. The three direct paths of repair_readout against the model's own modules: delta_r (frozen post-MLP
    scale) and delta_r (post-MLP norm recomputed) read as the change of the layer output when the post-MLP block's output
    at t is replaced; the final paths through the model's own lm_head with the final-norm output replaced (frozen scale)
    or its input shifted (recomputed)."""
    ids, layer, neuron, t = ids_batch(seed=4), 0, 13, 9
    tgt = int(ids[0, t + 1])
    out_ = R.repair_readout(m32, ids, [t], [tgt], layer, neuron)
    r = out_["rows"][0]
    tower = text_tower(m32)
    lyr = tower.layers[layer]
    col = R.w_down_column(m32, layer, neuron)
    norm_name = R.POST_MLP_NORM[R.model_type(m32)]
    cap = {}

    def run(hooks, pre=None):
        hs = [mod.register_forward_hook(fn) for mod, fn in hooks]
        if pre is not None:
            hs.append(tower.norm.register_forward_pre_hook(pre))
        hs.append(lyr.register_forward_hook(lambda m, a, o: cap.__setitem__("out", R.hidden_of(o))))
        hs.append(tower.norm.register_forward_pre_hook(lambda m, a: cap.__setitem__("h", a[0].clone())))
        with torch.no_grad():
            lg = m32(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        for h in hs:
            h.remove()
        return lg
    lg0 = run([])
    out0, h0 = cap["out"].clone(), cap["h"].clone()
    a_t = r["a_ours"]
    if norm_name:
        norm = getattr(lyr, norm_name)
        y = {}
        hy = norm.register_forward_pre_hook(lambda m, a: y.__setitem__("y", a[0].clone()))
        run([])
        hy.remove()
        y_mod = y["y"].clone()
        y_mod[0, t] -= a_t * col
        repl = norm(y_mod)
        run([(norm, lambda m, a, o: repl)])
        d_renorm = (out0 - cap["out"])[0, t]
        s_post = R.inv_rms(y["y"][0, t], R.norm_eps(norm))
        d_frozen = R.norm_gain_exact(norm) * a_t * col * s_post
    else:
        def sub(m, a, o):
            o = o.clone()
            o[0, t] -= a_t * col
            return o
        run([(lyr.mlp, sub)])
        d_renorm = d_frozen = (out0 - cap["out"])[0, t]
    assert float(d_frozen.norm()) == pytest.approx(r["delta_r_norm"], rel=1e-4)
    s = R.inv_rms(h0[0, t], R.norm_eps(tower.norm))
    g = R.norm_gain_exact(tower.norm)
    nll = lambda lg: float(-torch.log_softmax(lg[0, t].float(), -1)[tgt])  # noqa: E731

    def frozen(delta):
        def f(m, a, o):
            o = o.clone()
            o[0, t] -= g * delta * s
            return o
        return f
    assert nll(run([(tower.norm, frozen(d_frozen))])) - nll(lg0) == pytest.approx(r["direct_dnll"], abs=2e-4)
    assert nll(run([(tower.norm, frozen(d_renorm))])) - nll(lg0) == pytest.approx(r["direct_dnll_postrenorm"], abs=2e-4)
    shift = lambda m, a: (a[0] - torch.nn.functional.pad(d_frozen[None, None], (0, 0, t, a[0].shape[1] - t - 1)),)  # noqa: E731
    assert nll(run([], pre=shift)) - nll(lg0) == pytest.approx(r["direct_dnll_finalrenorm"], abs=2e-4)
    assert r["clean_nll_manual"] == pytest.approx(r["clean_nll_ours"], abs=1e-4) == nll(lg0)
    assert abs(r["clean_nll_manual_early"] - r["clean_nll_ours"]) > 1e-3
    mid = tower.layers[len(tower.layers) // 2]                       # G-repair-fit's failing input reads n_layers // 2
    hk = mid.register_forward_pre_hook(lambda m, a: cap.__setitem__("e", a[0][0, t].clone()))
    run([])
    hk.remove()
    e = cap["e"]
    lg_e = R.softcap(m32, m32.get_output_embeddings()(g * e * R.inv_rms(e, R.norm_eps(tower.norm))))
    assert float(-torch.log_softmax(lg_e.float(), -1)[tgt]) == pytest.approx(r["clean_nll_manual_early"], abs=2e-4)
    assert R.early_layer(m32) == len(tower.layers) // 2
    assert r["clean_nll_manual_model_dtype"] == pytest.approx(r["clean_nll_ours"], abs=1e-6)
    if not norm_name:
        assert r["direct_dnll"] == pytest.approx(r["direct_dnll_postrenorm"], abs=1e-6)


# ------------------------------------------------------------------------------------------ hook output types, G-gen
def test_hook_output_types(model):
    """Bug 13 (A11): the hook works on a bare tensor and on a tuple led by one, returns the same type, raises otherwise."""
    w = R.pole_direction(model, 1, 3, 1)
    st = R.steer_one(model, 1, w, 2.0, start=0)
    h = torch.zeros(1, 5, R.d_model(model), dtype=model.dtype)
    out_t = st._hook(1, h)
    assert isinstance(out_t, torch.Tensor) and torch.allclose(out_t[0, 0].float(), (2.0 * w).to(model.dtype).float())
    out_tuple = st._hook(1, (h, "cache"))
    assert isinstance(out_tuple, tuple) and out_tuple[1] == "cache" and torch.equal(out_tuple[0], out_t)
    with pytest.raises(TypeError, match="neither a tensor nor a tuple"):
        st._hook(1, {"hidden_states": h})
    with pytest.raises(TypeError):
        R.hidden_of(("not a tensor",))


def test_gen_gate_step_index(m32):
    """Bug 12 (A2): the absolute-position hook realizes v at decode steps 1-3 (cos 1, ratio 1); the hook keyed on the
    index within the current forward steers the prefill position only (decode steps get dh = 0)."""
    tok = tiny_tokenizer()
    w = R.pole_direction(m32, 1, 5, -1)
    S = {**SAMPLING, "max_new_tokens": 4}
    good = R.generate_rows(m32, tok, "Here is some text:\n", [(1, w, 3.0)] * 2, 7, S)
    bad = R.generate_rows(m32, tok, "Here is some text:\n", [(1, w, 3.0)] * 2, 7, S, keyed="per_forward")
    for row in good:
        steps = {k: (c, r_) for k, c, r_ in row["realized_steps"]}
        assert sorted(steps) == [0, 1, 2, 3] and all(c > 0.9999 and abs(r_ - 1) < 1e-5 for c, r_ in steps.values())
        assert row["realized_cos"] == pytest.approx(min(c for c, _ in steps.values()))
    for row in bad:
        steps = {k: (c, r_) for k, c, r_ in row["realized_steps"]}
        assert steps[0][0] > 0.9999 and all(steps[k] == (0.0, 0.0) for k in (1, 2, 3)) and row["realized_cos"] == 0.0
    zero = R.generate_rows(m32, tok, "Here is some text:\n", [(1, w, 0.0), (None, None, 0.0)], 7, S)
    assert [z["realized_cos"] for z in zero] == [None, None]


def test_literal_overlap():
    """SPEC §5.1 (A1): NFKC + casefold, P/S stripped, no-space scripts as substrings, stems, prefixes, short tokens."""
    lab = "Fires on React's useEffect hooks in components; also on 中文 text and on the word 'tables'."
    assert R.literal_overlap(lab, [" useEffect"]) and R.literal_overlap(lab, ["USEEFFECT"])
    assert R.literal_overlap(lab, ["hook"])                            # stem: hooks -> hook
    assert R.literal_overlap(lab, ["table"]) and R.literal_overlap(lab, ["compon"])   # stem; >= 4-character prefix
    assert R.literal_overlap(lab, ["中"])                               # no-space script: substring
    assert not R.literal_overlap(lab, ["a", "...", " ", "ing"])        # 1 character, no L/N, suffix alone
    assert R.literal_overlap(lab, ["on"]) and not R.literal_overlap(lab, ["xon"])    # 2-3 characters: equality only
    assert R.literal_overlap("the word cat", ["cats"])                # stem cats -> cat matches the word cat
    assert R.literal_overlap("ＡＢＣＤ value", ["abcd"])                 # NFKC folds full-width letters


def test_coherence_halves():
    """SPEC §5.2 (A7): the band is frozen on a seeded half and tested on the other; label-prompted passing input."""
    a0 = [{"nll_clean_mean": 1.0 + 2.0 * (i % 11) / 10, "n_new_tokens": 20, "i": i} for i in range(100)]
    cal, test = R.split_halves(a0, "Q4B")
    assert len(cal) == 50 and len(test) == 50 and not ({r["i"] for r in cal} & {r["i"] for r in test})
    assert R.split_halves(a0, "Q4B") == (cal, test) and R.split_halves(a0, "G4") != (cal, test)
    band = R.coherence_band(cal, [{"nll_clean_mean": 3.2}] * 10)
    fail = {"repeated": {"nll_clean_mean": 0.2, "n_new_tokens": 96}, "random": {"nll_clean_mean": 9.0, "n_new_tokens": 96}}
    nat = [{"nll_clean_mean": 2.0, "n_new_tokens": 96}] * 20
    good = R.g_coh(band, fail, nat, test, [{"nll_clean_mean": 2.0, "n_new_tokens": 30}] * 40)
    assert good["pass"] and good["passing_inputs"]["label_prompted"]["share_coherent"] == 1.0
    bad = R.g_coh(band, fail, nat, test, [{"nll_clean_mean": 9.0, "n_new_tokens": 30}] * 40)
    assert not bad["pass"]
    assert not R.g_coh(band, {**fail, "repeated": {"nll_clean_mean": 2.0, "n_new_tokens": 96}}, nat, test)["pass"]


def test_paired_and_two_way_bootstrap():
    """Bug 16 (A3, A10): the Arm 1 replicate resamples one prompt index set for both poles; the Arm 2 replicate resamples
    poles, prompts within pole, and the shared alpha = 0 prompts once per replicate."""
    rng = np.random.default_rng(0)
    num_ = rng.integers(0, 10, 20).astype(float)
    den = np.full(20, 10.0)
    same = {"t1.0": (num_, den), "t-1.0": (num_[::-1], den), "c1.0": (num_, den), "c-1.0": (num_[::-1], den)}
    d = R.paired_ratio_boot(same, lambda Rr: (Rr["t1.0"] - Rr["t-1.0"]) - (Rr["c1.0"] - Rr["c-1.0"]))
    assert d["lo"] == d["hi"] == 0.0                                   # one index set: identical poles cancel exactly
    steer = {f"P{k}": [k % 2, 1, 0, 1, (k + 1) % 2] for k in range(30)}
    zero = {f"P{k}": {i: int(i in (1, 3)) for i in range(5)} for k in range(30)}     # every pole: the same alpha = 0 pattern
    tw = R.two_way_boot(steer, zero, list(range(5)), lambda md, m0, poles: {
        "m0_spread": float(np.std(m0)), "distinct": float(len(set(poles))), "o": float(md.mean())})
    assert max(abs(tw["m0_spread"]["lo"]), abs(tw["m0_spread"]["hi"])) < 1e-12       # one alpha = 0 draw shared by every pole
    assert tw["distinct"]["hi"] < 30                                   # poles are resampled
    assert tw["o"]["lo"] < tw["o"]["est"] < tw["o"]["hi"]             # prompts within pole are resampled

# ------------------------------------------------------------------------------------------ sampling
def test_generate_rows_identity_rows_and_scoring(m32):
    """Rows steered at alpha 0 (a pole at a layer) draw exactly what rows with no pole draw at the same batch slots;
    batched clean scoring equals one teacher-forced forward per row."""
    tok = tiny_tokenizer()
    w = R.pole_direction(m32, 1, 9, 1)
    a = R.generate_rows(m32, tok, "import numpy", [(None, None, 0.0)] * 3, 7, SAMPLING)
    b = R.generate_rows(m32, tok, "import numpy", [(1, w, 0.0), (0, w, 0.0), (None, None, 0.0)], 7, SAMPLING)
    assert [x["completion_token_ids"] for x in a] == [x["completion_token_ids"] for x in b]
    p = R.prompt_ids(tok, "import numpy")
    comps = [x["completion_token_ids"] for x in a] + [[]]
    sc = R.score_rows(m32, p, comps, tok.pad_token_id)
    ref = [float(R.steered_nll(m32, p + c, len(p), None).double().mean()) for c in comps[:-1]]
    assert sc[:-1] == pytest.approx(ref, abs=1e-5) and sc[-1] is None


def test_steered_generation_matches_reference_loop(m32):
    """Cached generation with the steer = a no-cache loop of full forwards, the steer from P - 1 (positions counted
    across cached steps)."""
    tok = tiny_tokenizer()
    w, a_abs = R.pole_direction(m32, 1, 17, -1), 5.0
    got = R.generate_rows(m32, tok, "import numpy", [(1, w, a_abs)] * 2, 11, SAMPLING)
    p = R.prompt_ids(tok, "import numpy")
    ids = torch.tensor([p] * 2)
    torch.manual_seed(11)
    for _ in range(SAMPLING["max_new_tokens"]):
        with torch.no_grad():
            lg = R.logits_with(m32, ids, R.steer_one(m32, 1, w, a_abs, len(p) - 1, n=2))[:, -1].float()
        ids = torch.cat([ids, torch.multinomial(torch.softmax(lg / 0.7, -1), 1)], 1)
    ref = [o[:o.index(2)] if 2 in o else o for o in ids[:, len(p):].tolist()]
    assert [x["completion_token_ids"] for x in got] == ref


def test_prompt_ids_refuses_a_double_bos():
    tok = tiny_tokenizer(bos=True)
    assert R.prompt_ids(tok, "import numpy")[0] == tok.bos_token_id
    with pytest.raises(AssertionError, match="tokenizes to a BOS"):
        R.prompt_ids(tok, "<bos>import numpy")

# ------------------------------------------------------------------------------------------ fixtures shared below
import pathlib  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

from infra.aws_pg.jobs import neuron_rw as J  # noqa: E402
from infra.pg import neuron_off_analysis as OA  # noqa: E402
from infra.pg import neuron_rw_analysis as A  # noqa: E402
from infra.pg import neuron_rw_judge as JG  # noqa: E402
from infra.pg import neurons_llm as L  # noqa: E402

FAST = dict(outer=200, inner=200)
GATES_OK = {"gates": {g: True for g in D.MODEL_GATES} | {"coherence": True}}
PLAN_DIR = pathlib.Path(__file__).resolve().parents[1] / "studies" / "neuronrw" / "plan"


@pytest.fixture(scope="module")
def dry_bank(tmp_path_factory):
    """The qwen3 dry arm0 cell, run once for the analysis and judge tests."""
    out = tmp_path_factory.mktemp("dry")
    job = D.build("qwen3", out, "arm0")
    job.run()
    return job.out, job.plan


def pid(l, n, s):
    return f"L{l:02d}N{n}{'+' if s > 0 else '-'}"


def jrow(i, task, pole, answer, label_set="reexplained", **kw):
    return {"id": f"judge:x:{i:06d}", "label_set": label_set, "task": task, "pole": pole, "answer": answer, "preflight": False, **kw}


def arm0_world(n_one=320, n_unk=40, p_true=0.6, p_shuf=0.2, p_fixed=0.2, p_orig=0.7, p_vocab=0.75, seed=0):
    """roles + judge rows (three label sets, yn_fixed, fc3, pc, retest), projections and both re-explanations."""
    rng = np.random.default_rng(seed)
    one = [pid(i % 30, i, 1) for i in range(n_one)]
    unk = [pid(i % 30, 1000 + i, -1) for i in range(n_unk)]
    poles = {p: {"class": "ONE", "tercile": i % 3, "sign": 1, "layer": i % 30, "label": f"label {i} about tables",
                 "explainer_model": ["anthropic/claude-opus-5-5", "anthropic/claude-sonnet-5-5"][i % 2]} for i, p in enumerate(one)}
    poles |= {p: {"class": "UNK", "tercile": i % 3, "sign": -1, "layer": i % 30, "label": f"unk label {i}",
                  "explainer_model": "anthropic/claude-opus-5-5"} for i, p in enumerate(unk)}
    roles = {"model_key": "Q4B", "one": sorted(one), "unk": sorted(unk), "poles": poles,
             "pairs": [{"pair_id": f"P{i}", "one": one[i], "ctrl": unk[i]} for i in range(n_unk)]}
    yn, orig, voc, fc3, k = [], [], [], [], 0
    for p in one + unk:
        for task, pr in (("yn_true", p_true), ("yn_shuf1", p_shuf), ("yn_shuf2", p_shuf), ("yn_fixed", p_fixed)):
            yn.append(jrow(k, task, p, "yes" if rng.random() < pr else "no"))
            k += 1
        for task, pr in (("yn_true", p_orig), ("yn_shuf1", p_shuf), ("yn_shuf2", p_shuf)):
            orig.append(jrow(k, task, p, "yes" if rng.random() < pr else "no", "original"))
            k += 1
            if p in poles and poles[p]["class"] == "ONE":
                voc.append(jrow(k, task, p, "yes" if rng.random() < (p_vocab if task == "yn_true" else pr) else "no", "with_vocab"))
                k += 1
        ok = rng.random() < 0.5
        fc3.append(jrow(k, "fc3", p, "A" if ok else "B", correct=ok, truth="A"))
        k += 1
    retest = [{**r, "id": f"judge:r:{j:06d}", "retest_of": r["id"]} for j, r in enumerate([x for x in yn if x["task"] == "yn_true"][:30] + fc3[:30])]
    pc = [jrow(10_000 + i * 2 + (t == "pc_shuf"), t, one[i], "yes" if (t == "pc_true") == (i % 10 != 0) else "no")
          for i in range(50) for t in ("pc_true", "pc_shuf")]
    proj = {p: {"top": [{"str": s} for s in ([" tables"] if i % 2 == 0 else []) + [f" tok{j}" for j in range(20)]][:20]}
            for i, p in enumerate(one + unk)}
    rx = {p: {"explanation": f"re-explained {i}" + (" tables" if i % 4 == 0 else ""), "class": "ONE" if i % 5 else "UNK"}
          for i, p in enumerate(one + unk)}
    rxv = {p: {"explanation": f"with vocabulary {i} tables", "class": "ONE"} for i, p in enumerate(one)}
    return roles, yn, voc, orig, fc3, retest, pc, proj, rx, rxv


def freeze0_of(roles, yn, voc, fc3, retest, pc):
    ret = {r["retest_of"] for r in retest}
    return A.freeze0_compute("Q4B", roles, [r for r in yn if r["task"] in ("yn_shuf1", "yn_shuf2", "yn_fixed") or r["id"] in ret] +
                             [r for r in voc if r["task"] in ("yn_shuf1", "yn_shuf2")] + [r for r in fc3 if r["id"] in ret],
                             retest, pc, n_distinct_of(pc), **FAST)


def n_distinct_of(pc):
    """A20 fixture: plan n_distinct per G-judge0 pole (every fifth pole has 10-12 distinct tokens)."""
    poles = sorted({r["pole"] for r in pc})
    return {p: 11 if k % 5 == 0 else 20 for k, p in enumerate(poles)}


G0 = {"g_proj": {"pass": True, "failing_input": {"fails": True}}}
SUB = {"tasks": {"ONE": ["yn_true", "yn_shuf1", "yn_shuf2", "yn_fixed"], "UNK": ["yn_true", "yn_shuf1", "yn_shuf2"]},
       "secondary_tasks": {"with_vocab": ["yn_true"], "original": ["yn_true"]}, "retest_tasks": ["yn_true", "yn_shuf1"],
       "g_n_arm0": 140}


def coh_inputs():
    return [{"input": "failing_1_repeated_token", "nll_clean_mean": 0.1, "n_new_tokens": 96},
            {"input": "failing_2_random_attested", "nll_clean_mean": 9.0, "n_new_tokens": 96},
            {"input": "passing_1_natural_test_spans", "nll_clean_mean": [2.0] * 50, "n_new_tokens": [96] * 50}]


def spread(i, k):
    return 1.0 + 2.0 * ((i * 7 + k * 3) % 10) / 9


def arm1_world(n_prompts=20, n_samples=10, doses=(-2, -1, 0, 1, 2), target_rate=None, ctrl_rate=0.5, collapse=None, realized=1.0,
               ctrl_amp=0.2):
    """One target/control pair; presence of 'FOREIGN KEY' per (pole, alpha); the control swings +-2 * ctrl_amp by prompt
    with mean 0;
    collapse(pole, alpha, k) marks rows collapsed (nll 9); realized(pole, alpha) the steered rows' realized_cos."""
    target_rate = target_rate or {-2: 0.1, -1: 0.2, 0: 0.3, 1: 0.6, 2: 0.9}
    rz = realized if callable(realized) else (lambda p, a: realized)
    prompts = [{"i": i, "prompt": f"CREATE TABLE t{i} ("} for i in range(n_prompts)]
    rows = []
    for i in range(n_prompts):
        s_i = 1 if i % 2 == 0 else -1
        ctrl = {d: ctrl_rate + ctrl_amp * s_i * np.sign(d) for d in doses}
        for k in range(n_samples):
            for pole, a, rate in [(None, 0.0, target_rate[0])] + [(p, float(a), r[a]) for a in doses if a != 0
                                                                   for p, r in (("L11N1+", target_rate), ("L11N2+", ctrl))]:
                bad = collapse is not None and collapse(pole, a, k)
                text = " FOREIGN KEY (x)" if (k + i) % 10 < round(rate * 10) else " PRIMARY KEY (x)"
                row = {"pole": pole, "alpha": a, "prompt_i": i, "k": k, "condition": "steer", "completion": text, "n_new_tokens": 20,
                       "nll_clean_mean": 9.0 if bad else (spread(i, k) if pole is None else 2.0)}
                if pole is not None:
                    row["realized_cos"] = rz(pole, a)
                rows.append(row)
    roles = {"model_key": "Q4B", "arm1": [{"target": "L11N1+", "ctrl": "L11N2+", "d": 0.2, "regex": r"(?i)\bforeign\s+key\b",
                                          "readout": "presence", "prompt_set": "S", "status": "kept"}]}
    plan = {"doses": list(doses), "prompt_sets": {"S": prompts}}
    return roles, plan, {"S": rows}, [{"nll_clean_mean": v} for v in np.linspace(1.5, 3.2, 50)], coh_inputs()


ROOM1 = dict(room_outer=100, room_inner=200)


def arm1_run(metrics=GATES_OK, **kw):
    roles, plan, sets, cal, inp = arm1_world(**kw)
    thr = A.freeze1_compute("Q4B", roles, plan, sets, cal, inp, None, **ROOM1)
    return thr, A.unblind1_compute("Q4B", roles, plan, thr, sets, metrics, [{"pole": "L11N1+", "fires": True}] * 17)["targets"]["L11N1+"]


def arm2_world(n_one=80, n_unk=40, n_contributing=80, on_label=0.6, base=0.33, realized=1.0):
    """roles.arm2 in make_plan's format, fc3 answers per (pole, dose, prompt), guesses, steered sample rows (realized_cos),
    label-prompted answers and rows; thresholds from freeze2."""
    rng = np.random.default_rng(1)
    one = [pid(1, 100 + i, 1) for i in range(n_one)]
    unk = [pid(1, 500 + i, -1) for i in range(n_unk)]
    poles = {p: {"class": "ONE", "tercile": i % 3, "confidence": 0.5 + 0.4 * ((i * 37) % 11) / 10, "label": f"L{i}",
                 "explainer_model": "x"} for i, p in enumerate(one)}
    poles |= {p: {"class": "UNK", "tercile": i % 3, "confidence": 0.5, "label": f"U{i}", "explainer_model": "x"} for i, p in enumerate(unk)}
    ent = [{"pole": p, "role": "ONE", "stratum": ["agree", "disagree"][i % 2] + f"-{i % 3}", "matched": unk[i] if i < n_unk else None,
            "draw_index": i, "truth": "ABC"[i % 3], "candidates": None} for i, p in enumerate(one)]
    ent += [{"pole": q, "role": "UNK", "stratum": None, "matched": one[i], "draw_index": None, "truth": "ABC"[i % 3],
             "candidates": None} for i, q in enumerate(unk)]
    for e in ent:
        c = [x for x in one if x != e["pole"]][:2]
        e["candidates"] = {"A": [e["pole"]] + c, "B": [c[0], e["pole"], c[1]], "C": c + [e["pole"]]}[e["truth"]]
    roles = {"model_key": "Q4B", "poles": poles, "arm2": ent}
    fc3, guess, samples, k = [], [], [], 0
    for e in ent:
        p = e["pole"]
        if e["role"] == "ONE" and one.index(p) >= n_contributing:
            continue
        for a, rate in ((0.0, base), (4.0, on_label), (2.0, base)):
            for i in range(5):
                ok = rng.random() < rate
                fc3.append(jrow(k, "fc3_alpha0" if a == 0 else "fc3_steer", p, e["truth"] if ok else "Z", correct=ok, alpha=a, prompt_i=i))
                k += 1
            if a:
                samples.append({"condition": "steer", "pole": p, "alpha": a, "realized_cos": realized, "n_new_tokens": 20,
                                "nll_clean_mean": 2.0, "k": 0, "prompt_i": 0})
        guess.append(jrow(k, "guess", p, "a guess", alpha=4.0, prompt_i=0))
        k += 1
    labelled = []
    for e in ent[:N_LABEL]:
        fc3.append(jrow(k, "fc3_label_prompt", e["pole"], e["truth"], correct=True, alpha=0.0, prompt_i=None))
        k += 1
        labelled += [{"condition": "label_prompt", "pole": e["pole"], "nll_clean_mean": 2.0, "n_new_tokens": 30}] * 10
    a0 = [{"nll_clean_mean": spread(i, 0), "n_new_tokens": 20} for i in range(150)]
    thr = A.freeze2_compute("Q4B", roles, [r for r in fc3 if r["task"] in ("fc3_alpha0", "fc3_label_prompt")], [], a0,
                            [{"nll_clean_mean": 2.0}] * 20, coh_inputs(), labelled, **FAST)
    return roles, fc3, guess, thr, samples


N_LABEL = 40


# ------------------------------------------------------------------------------------------ SPEC §8.1 named tests
def test_jsonl_split_u2028(tmp_path):
    """Bug 1: U+2028, U+2029 and U+0085 inside strings; every JSON-lines reader of the code gets the right count."""
    recs = [{"pole": "L00N1+", "label": "a\u2028b"}, {"pole": "L00N2-", "label": "c\u2029d\u0085e"}, {"pole": "L00N3+"}]
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    assert len(text.splitlines()) > 3
    f = tmp_path / "x.jsonl"
    f.write_text(text, encoding="utf-8")
    for name, got in {"core.jsonl": R.jsonl(text), "core.read_jsonl": R.read_jsonl(f), "neurons_llm.read_jsonl": L.read_jsonl(f),
                      "neuron_off_analysis.jsonl": OA.jsonl(text)}.items():
        assert got == recs, name
    for mod in (R, J, A, JG, D):
        src = pathlib.Path(mod.__file__).read_text()
        assert not [x for x in src.split("\n") if re.search(r"[\w\)\]]\.splitlines\(", x) and "str.splitlines" not in x], mod.__name__


def test_cancel_stamp_everywhere():
    """Bug 2: a cancelled model's labels carry the stamp in the verdict, every secondary row and grid.md; zero counting
    models print "0 counted models"; an interval crossing its margin says so."""
    roles, yn, voc, orig, fc3, retest, pc, proj, rx, rxv = arm0_world()
    thr = freeze0_of(roles, yn, voc, fc3, retest, pc)
    bad = {"gates": {**GATES_OK["gates"], "determinism": False}}
    v = A.unblind0_compute("Q4B", roles, thr, G0, yn, voc, orig, fc3, bad, proj, rx, rxv, SUB, **FAST)
    stamp = "CANCELLED (job gate determinism failed)"
    assert all(r["label"] == stamp and r["label_if_not_cancelled"] for r in v["rows"].values())
    sec = v["secondary"]
    rows = list(sec["by_sign"].values()) + list(sec["by_explainer"].values()) + list(sec["by_tercile"].values()) + \
        [sec["H_ONE_without_same_neuron"], sec["reexplained_as_ONE"], sec["original_label_set"]["A"],
         sec["with_vocab_label_set"]["A"]] + \
        [x for ls in sec["literal_overlap"].values() for x in (ls["literal"], ls["non_literal"])]
    assert all(r["label"] == stamp for r in rows)
    assert all("CANCELLED" in line for line in A.grid0(v))
    assert A.study_label([stamp] * 3, "H_WRITE") == "MIXED (0 counted models)"
    assert "| 0 counted models" in A.study_grid(0, {"H_write": "MIXED (0 counted models)"}, [], ["G4", "O7", "Q4B"])[0]
    assert "interval crosses margin delta_w 0.15" in A.label_write({"est": 0.1, "lo": 0.05, "hi": 0.2}, {"lo": 0.1, "hi": 0.2}, 0.15)
    ok = A.unblind0_compute("Q4B", roles, thr, G0, yn, voc, orig, fc3, GATES_OK, proj, rx, rxv, SUB, **FAST)
    assert ok["rows"]["H_write"]["label"].startswith("H_WRITE, interval above margin") and "[R-pass" in ok["rows"]["H_write"]["label"]


def test_not_shown_to_fire_label():
    """Bug 3 (A2): Arm 1 with G-place failed, G-gen failed, no d*, 49 coherent samples, or a +-d* cell with median
    realized_cos < 0.95 reads INSTRUMENT NOT SHOWN TO FIRE, never NO SWING; Arm 2 with 55 of 80 contributing poles reads
    CANCELLED: NO COHERENT DOSE; an Arm 2 cell with realized_cos < 0.95 leaves its pole out."""
    _, good = arm1_run()
    assert good["label"].startswith("SWINGS") and good["d_star"] == 2
    for gate in ("place", "gen"):
        _, t = arm1_run(metrics={"gates": {**GATES_OK["gates"], gate: False}})
        assert t["label"].startswith(f"INSTRUMENT NOT SHOWN TO FIRE (job gate {gate} failed")
    _, t = arm1_run(collapse=lambda p, a, k: p is not None)
    assert t["label"].startswith("INSTRUMENT NOT SHOWN TO FIRE (no coherent range")
    _, t = arm1_run(n_prompts=7, n_samples=14, collapse=lambda p, a, k: p == "L11N1+" and k % 2 == 1)
    assert t["d_star"] == 2 and t["label"].startswith("INSTRUMENT NOT SHOWN TO FIRE (fewer than 50 coherent samples")
    _, t = arm1_run(realized=lambda p, a: 0.9 if (p == "L11N2+" and a == -2.0) else 1.0)
    assert t["label"].startswith("INSTRUMENT NOT SHOWN TO FIRE (median realized_cos below 0.95 (['L11N2+ -2'])")
    roles2, fc3, guess, thr2, samples = arm2_world(n_contributing=55)
    v = A.unblind2_compute("Q4B", roles2, thr2, fc3, guess, GATES_OK, 4.0, samples)
    assert v["rows"]["H_suff"]["label"].startswith("CANCELLED: NO COHERENT DOSE (55 of 80 ONE poles contributing at d_p, need 56)")
    roles2, fc3, guess, thr2, samples = arm2_world(realized=0.5)
    v = A.unblind2_compute("Q4B", roles2, thr2, fc3, guess, GATES_OK, 4.0, samples)
    assert v["g_n"]["n_contributing"] == 0 and v["secondary"]["cells_not_shown_to_fire"]


def test_pc_pooled_room(tmp_path):
    """Bug 4: G-pc takes the mean over the pooled poles (one pole below the floor does not fail it), its alpha = 0 input
    fails, the planted shift passes; no gate kills a single pole or item."""
    job = D.build("qwen3", tmp_path, "arm0")
    job.measure_rms()
    per = job.pc_mean(job.pc_texts(), job.plan["pc"]["alpha"])["per"]
    assert min(per.values()) < np.mean(list(per.values()))
    job.plan["pc"]["floor_nats"] = (min(per.values()) + np.mean(list(per.values()))) / 2
    pc = job.g_pc()
    assert pc["pass"] and not pc["failing_input"]["pass"] and pc["failing_input"]["mean_dnll"] == 0.0
    assert min(pc["per_pole_mean_dnll"].values()) < pc["floor_nats"]
    src = pathlib.Path(J.__file__).read_text()
    assert not [x for x in src.split("\n") if "per_pole" in x and "pass" in x]


def test_tokenize_one_bos(tmp_path):
    """Bug 5: a tokenizer that adds BOS by default gives exactly one BOS through the job's encoder; tokcheck."""
    tok = tiny_tokenizer(bos=True)
    assert tok("import numpy").input_ids[0] == tok.bos_token_id
    assert R.prompt_ids(tok, "import numpy").count(tok.bos_token_id) == 1
    sets = {"S": [{"i": 0, "prompt": "import numpy", "continuation": " as np"}, {"i": 1, "prompt": "import numpy as", "continuation": ""}]}
    out = A.tokcheck_compute(sets, ["Here is some text:\n"], lambda t: tok(t, add_special_tokens=False).input_ids, tok.bos_token_id)
    assert out["n_records"] == 2 and out["prefix_failing"] == [{"prompt_set": "S", "i": 1}] and out["neutral_with_bos"] == []
    tok.backend_tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "arm0_Q4B.json").write_text(json.dumps({"prompt_sets": sets, "neutral_prompts": ["Text:\n"], "bos_id": 1}))
    A.main(["tokcheck", "--plan-dir", str(tmp_path), "--tokenizer", f"Q4B={tmp_path}"])


def test_deterministic_mode(tmp_path):
    """Bug 6: deterministic algorithms on, warn_only off, CUBLAS_WORKSPACE_CONFIG set before torch; G-ident exactly 0."""
    job = D.build("qwen3", tmp_path, "arm0")
    assert torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()
    src = pathlib.Path(J.__file__).read_text()
    main = src[src.index("def main():"):]
    assert main.index('os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"') < main.index("import torch")
    job.measure_rms()
    spans = job.gate_spans()
    clean = [job.logits(ids) for ids, _ in spans]
    g = job.g_identity(job.plan["poles"][0], spans, clean)
    assert g["max_abs_dlogit"] == 0.0 and g["failing_input"]["max_abs_dlogit"] > 0


def test_known_failing_input_shift(tmp_path):
    """Bug 7: the layer-0 MLP zero moves the readout by more than the tolerance; a shift below failing_min_shift_nats
    aborts the job."""
    job = D.build("qwen3", tmp_path / "a", "arm0")
    job.measure_rms()
    k = job.g_known()
    assert k["pass"] and k["failing_input"]["shift"] > k["nll_abs_tol"] and not k["failing_input"]["pass"]
    assert k["failing_input"]["layers_zeroed"] == [0, R.known_zero_last(job.model)]       # A24: layers 0 .. n_layers // 4
    l0 = k["failing_input"]["layer0_only"]
    assert l0["reported"] and l0["shift"] == pytest.approx(k["failing_input"]["shift"])     # tiny models: n_layers // 4 = 0
    job = D.build("qwen3", tmp_path / "b", "arm0", edit_plan=lambda p: p["known"].__setitem__("failing_min_shift_nats", 100.0))
    with pytest.raises(SystemExit, match="gate failure"):
        job.run()
    m = json.loads((job.out / "metrics.json").read_text())
    assert m["status"] == "aborted_gate" and m["gates"]["known"] is False


def test_freeze_before_unblind_and_room(tmp_path):
    """Bug 8: unblind refuses without a committed thresholds file and an earlier PREDICTIONS commit; on a fixture R-pass
    fails at n = 5, passes at the full n, R-null is <= 0.05 and R-equiv is reported."""
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
    git("init", "-q")
    thr, jr = tmp_path / "thresholds_arm0_T.json", tmp_path / "JOURNAL.md"
    with pytest.raises(PermissionError, match="missing"):
        A.unblind_refusals(thr, jr)
    thr.write_text("{}")
    jr.write_text("# journal\n")
    git("add", "JOURNAL.md")
    git("commit", "-q", "-m", "journal")
    with pytest.raises(PermissionError, match="not committed"):
        A.unblind_refusals(thr, jr)
    git("add", thr.name)
    git("commit", "-q", "-m", "thresholds")
    with pytest.raises(PermissionError, match="no PREDICTIONS heading"):
        A.unblind_refusals(thr, jr)
    jr.write_text("# journal\n\n## 2026-10-26T03:07:48Z — PREDICTIONS\n")
    git("add", "JOURNAL.md")
    git("commit", "-q", "-m", "predictions after thresholds")
    with pytest.raises(PermissionError, match="not strictly before"):
        A.unblind_refusals(thr, jr)
    thr2 = tmp_path / "thresholds_arm0_U.json"
    thr2.write_text("{}")
    git("add", thr2.name)
    git("commit", "-q", "-m", "thresholds after predictions")
    A.unblind_refusals(thr2, jr)
    half = np.random.default_rng(0).choice([-1.0, 0.0, 1.0], size=150, p=[0.15, 0.7, 0.15])
    null = np.concatenate([half, -half])                               # y_s1 - y_s2: two exchangeable shuffled labels
    rng = np.random.default_rng(R.SEED)
    delta_w = float(np.percentile(np.abs(null[rng.integers(0, 300, (R.N_BOOT, 300))].mean(1)), 97.5))
    rm = R.room("H_write", null, 300, 0.15, delta_w, **FAST)
    assert rm["failing_input_n5"]["fails"] and rm["r_pass"] >= 0.8 and rm["r_null"] <= 0.05 and rm["readable"]
    assert 0 <= rm["r_equiv"] <= 1 and "R-equiv" in R.room_stamp(rm)


def budget_cells(gen=10.0, probe=12.0, fwd=13000.0):
    th = {"gen_rows_per_s": gen, "gen_rows_per_s_arm1probe": probe, "arm1_mean_prompt_tokens": 300.0,
          "score_tokens_per_s": 8000.0, "forward_tokens_per_s": fwd}
    plan = {"natural_spans": {"calibration_windows": list(range(16)), "test_windows": list(range(16)), "spans_per_window": 16,
                              "prompt_tokens": 32, "cont_tokens": 96}, "bos_id": None}
    return {m: {"metrics": {"throughput": th}, "manifest": {"load_s": 300.0, "stage_s": {"rms": 10.0, "gates": 200.0}}, "plan": plan}
            for m in ("Q4B", "G4", "O7")}


BUDGET_PLAN = {"models": {m: {"arm2_rows": 18450, "arm2_score_tokens": 2.55e6} for m in ("Q4B", "G4", "O7")}}
DOSES = {m: {"arm2_doses": [2, 4, 8]} for m in ("Q4B", "G4", "O7")}


def test_budget_uses_arm_rate():
    """Bug 9 (A9): Arm 1 from its own probe rate and prompt length, Arm 2 from the sweep's rate, teacher forcing at the
    forward rate; the ladder in order; G-n stays at 0.7 of the drawn ONE poles."""
    base = A.budget_compute(budget_cells(), BUDGET_PLAN, DOSES, 1.0, {"Q4B": 4, "G4": 3})
    assert base["decision"] == "run" and len(base["steps"]) == 1
    p0 = base["steps"][0]["projected_hours"]
    rows1, rows2 = 4 * 20 * 17 * 10, 120 * 3 * 5 * 10 + 50 + 400
    slow_probe = A.budget_compute(budget_cells(probe=6.0), BUDGET_PLAN, DOSES, 1.0, {"Q4B": 4, "G4": 3})["steps"][0]["projected_hours"]
    assert slow_probe["arm1_Q4B"] - p0["arm1_Q4B"] == pytest.approx(rows1 * (1 / 6 - 1 / 12) / 3600)
    assert slow_probe["arm2_Q4B"] == p0["arm2_Q4B"]                    # Arm 2 never uses Arm 1's rate
    slow_gen = A.budget_compute(budget_cells(gen=5.0), BUDGET_PLAN, DOSES, 1.0, {"Q4B": 4, "G4": 3})["steps"][0]["projected_hours"]
    assert slow_gen["arm2_O7"] - p0["arm2_O7"] == pytest.approx(rows2 * (1 / 5 - 1 / 10) / 3600) and slow_gen["arm1_Q4B"] == p0["arm1_Q4B"]
    slow_fwd = A.budget_compute(budget_cells(fwd=1000.0), BUDGET_PLAN, DOSES, 1.0, {"Q4B": 4, "G4": 3})["steps"][0]["projected_hours"]
    assert slow_fwd["arm1_Q4B"] - p0["arm1_Q4B"] == pytest.approx(32 * 16 * 128 * (1 / 1000 - 1 / 13000) / 3600)
    tight = A.budget_compute(budget_cells(gen=2.0, probe=2.0), BUDGET_PLAN, DOSES, 4.0, {"Q4B": 4, "G4": 3})
    assert [s["applied"] for s in tight["steps"]] == [list(A.LADDER[:k]) for k in range(len(tight["steps"]))]
    assert all(a["total"] > b["total"] for a, b in zip(tight["steps"], tight["steps"][1:]))
    stop = A.budget_compute(budget_cells(gen=0.1, probe=0.1), BUDGET_PLAN, DOSES, 10.0, {"Q4B": 4, "G4": 3})
    assert stop["decision"].startswith("stop (P11)") and stop["steps"][-1]["g_n_arm2_min_poles"] == 42


def test_budget_min_from_preflight():
    """A15 (§9.4 L3b): Arm 0 minutes from the pre_q4b preflight's measured rates (O7 at 0.56) and load + gate time + 0.1 h
    over plan/budget.json's work counts, max(60, ceil(78 x hours)); a preflight that did not complete is refused."""
    bp = json.loads((PLAN_DIR / "budget.json").read_text())
    th = {"forward_tokens_per_s": 13000.0, "gen_rows_per_s": 12.0, "score_tokens_per_s": 9000.0}
    met = {"model_key": "Q4B", "stage": "arm0", "status": "complete", "throughput": th}
    man = {"load_s": 120.0, "stage_s": {"rms": 30.0, "gates": 210.0}}
    out = A.budget_min_compute(met, man, bp)
    fixed = 360.0 / 3600 + 0.1
    b = bp["models"]["O7"]
    h7 = fixed + ((b["arm0_forward_tokens"] + b["arm0_tonly_tokens"]) / (0.56 * 13000) + b["arm0_sweep_rows"] / (0.56 * 12) +
                  b["arm0_score_tokens"] / (0.56 * 9000)) / 3600
    assert out["cells"]["O7"]["projected_hours"] == pytest.approx(h7) and out["cells"]["O7"]["budget_min"] == max(60, math.ceil(78 * h7))
    assert out["cells"]["Q4B"]["rate_factor"] == 1.0 and out["cells"]["Q4B"]["budget_min"] == math.ceil(78 * out["cells"]["Q4B"]["projected_hours"])
    fast = A.budget_min_compute({**met, "throughput": {k: 100 * v for k, v in th.items()}}, {"load_s": 1.0, "stage_s": {"gates": 1.0}}, bp)
    assert all(c["budget_min"] == 60 for c in fast["cells"].values())                       # the 60-minute floor
    assert A.budget_compute(budget_cells(), BUDGET_PLAN, DOSES, 1.0, {"Q4B": 4, "G4": 3})["steps"][0]["budget_min"]["arm1_Q4B"] >= 60
    with pytest.raises(AssertionError, match="not a completed Q4B arm0 preflight"):
        A.budget_min_compute({**met, "status": "aborted_gate"}, man, bp)


@pytest.mark.parametrize("arch", ["gemma3", "olmo3"])
def test_hook_after_postnorm(arch):
    """Bug 10: on tiny Gemma 3 and Olmo 3 the realized change at the layer output equals v within bf16 rounding; the
    MLP-input placement fails G-place; the down_proj-output placement (reported) is not v."""
    m = tiny_model(arch)
    ids = ids_batch(T=40)[0].tolist()
    rms = R.residual_rms(m, [ids_batch(T=40)], 1)["layers"][1]["rms"]
    w = R.pole_direction(m, 1, 13, 1)
    good = R.realized_change(m, ids, 8, 1, w, 4 * rms, "layer_output")
    assert good["cos_median"] > 0.99 and abs(good["ratio_median"] - 1) < 0.05
    bad = R.realized_change(m, ids, 8, 1, w, 4 * rms, "mlp_input")
    assert bad["cos_median"] < 0.95 or not 0.9 <= bad["ratio_median"] <= 1.1
    rep = R.realized_change(m, ids, 8, 1, w, 4 * rms, "down_proj_output")
    assert abs(rep["ratio_median"] - 1) > 0.1


def test_no_same_neuron_control(tmp_path):
    """Bug 11: make_plan.same_neuron and the Arm 2 builder in plan/make_plan.py on a synthetic answers file never pair two
    poles of one neuron, even when the other pole of the neuron is the only exact match."""
    mp = JG.make_plan_module(PLAN_DIR)
    mv = {"density": 0.1, "meanabs": 0.1, "ho_med": 1.0}
    rows = {}
    one = [pid(1, 100 + i, 1) for i in range(90)]
    for i, p in enumerate(one):
        rows[p] = {"layer": 1, "neuron": 100 + i, "sign": 1, "tercile": i % 3, "class": "ONE", "eligible": True, **mv}
    rows[pid(1, 100, 1)].update(density=0.5)
    same = pid(1, 100, -1)
    rows[same] = {"layer": 1, "neuron": 100, "sign": -1, "tercile": 0, "class": "UNK", "eligible": True, **mv, "density": 0.5}
    for i in range(50):
        rows[pid(1, 500 + i, -1)] = {"layer": 1, "neuron": 500 + i, "sign": -1, "tercile": i % 3, "class": "UNK", "eligible": True,
                                     **mv, "density": 0.1 * (1.01 + i / 100)}
    assert mp.same_neuron(rows, pid(1, 100, 1), same) and not mp.same_neuron(rows, pid(1, 100, 1), pid(1, 500, -1))
    state, results = tmp_path / "state", tmp_path / "results"
    state.mkdir()
    results.mkdir()
    (state / "dose_scale_Q4B.json").write_text(json.dumps({"alpha_c": 8}))
    (results / "judge_a0-yn-Q4B.jsonl").write_text("".join(json.dumps(jrow(i, "yn_true", p, "yes" if i % 2 else "no")) + "\n"
                                                           for i, p in enumerate(one)))
    (results / "reexplain_Q4B.jsonl").write_text("".join(json.dumps({"pole": p, "explanation": f"x {p}"}) + "\n" for p in rows))
    known = {"contexts": [{"clean_nll_banked": 1.0, "dnll_banked": 0.1}] * 20}
    arm0 = {"pc": {"poles": [], "texts": "t"}, "gen_gate": {"alphas": [1, 32]}, "floor": {"alpha_fail": 32}, "natural_spans": {}}
    roles = {"inputs": {}}
    plan = mp.build_arm2("Q4B", rows, one, [], set(), arm0, known, {"revision": "r", "bos_id": None, "tokens_sha256": "s", "hidden": 64},
                         {"repo": "x", "branch": None, "tokname": "qwen3"}, state, results, roles)
    ents = roles["arm2"]
    assert plan["primary_dose"] == 4.0 and any(e["role"] == "UNK" for e in ents)
    for e in ents:
        assert e["matched"] is None or not mp.same_neuron(rows, e["pole"], e["matched"])
        assert not any(mp.same_neuron(rows, e["pole"], c) for c in e["candidates"] if c != e["pole"])
    assert same not in [e["pole"] for e in ents if e["matched"] == pid(1, 100, 1)]


# ------------------------------------------------------------------------------------------ one test per analysis subcommand
def test_gates0_projection_and_repair_fit(dry_bank):
    out, plan = dry_bank
    proj = {r["pole"]: r for r in R.read_jsonl(out / "arm0" / "projections.jsonl")}
    vocab = {p: {"promoted": [[x["str"], x["logit"] * r["w_down_norm"]] for x in r["top_full"][:10]]} for p, r in proj.items()}
    recs = {json.loads(f.read_text())["pole"]: json.loads(f.read_text()) for f in (out / "arm0" / "repair").glob("*.json")}
    g = A.gates0_compute(proj, vocab, recs)
    assert g["g_proj"]["pass"] and g["g_proj"]["failing_input"]["fails"]
    assert not A.g_proj(proj, {p: {"promoted": v["promoted"][::-1]} for p, v in vocab.items()})["pass"]
    assert all(f["pass"] and f["tonly_identity_max"] == 0.0 for f in g["g_repair_fit"].values()), g["g_repair_fit"]
    assert g["repair_fit_summary"]["n"] == len(plan["repair"])
    rec = next(iter(recs.values()))
    assert [c["k"] for c in rec["contexts"]] == list(range(len(rec["contexts"])))
    assert all(c["tonly_dnll"] == pytest.approx(c["tonly_ablated_nll"] - c["tonly_clean_nll"]) for c in rec["contexts"])


def test_dose_scale_rule(dry_bank):
    out, plan = dry_bank
    cal = [r for r in R.read_jsonl(out / "arm0" / "natural_spans.jsonl") if r["set"] == "calibration"]
    rms = json.loads((out / "arm0" / "rms.json").read_text())
    pc = json.loads((out / "controls.json").read_text())["pc"]
    d = A.dose_scale_compute("Q4B", R.read_jsonl(out / "sweep" / "samples.jsonl"), cal, R.read_jsonl(out / "samples" / "coherence_inputs.jsonl"),
                             rms, plan["sweep"]["poles"], {**pc, "alpha": 4})
    assert set(d["collapse_rate_by_dose"]) == {"-4.0", "-1.0", "1.0", "4.0"} and d["liu_alpha_star"] > 0
    sweep = [{"alpha": 0.0, "nll_clean_mean": 2.0, "n_new_tokens": 20} for i in range(40)] + \
        [{"alpha": a, "nll_clean_mean": 9.0 if (a >= 8 and k < 12) else 2.0, "n_new_tokens": 20} for a in (-16.0, -8.0, 4.0, 8.0, 16.0) for k in range(20)]
    pc = {"alpha": 16.0, "mean_dnll": 12.3, "ceiling_nats": 15.0, "pass": True}
    d = A.dose_scale_compute("G4", sweep, [{"nll_clean_mean": 3.2}] * 10, coh_inputs(), rms, plan["sweep"]["poles"], pc)
    assert d["g_coh"]["pass"] and d["alpha_c"] == d["alpha_c_frozen"] == 8.0 and d["alpha_c_fallback"] is None
    assert d["d_p"] == 4.0 and d["arm2_doses"] == [2, 4] and d["arm1_doses"][0] == -8.0
    assert d["liu_inputs"]["held_out_alpha_c_prediction"] == (16, 32) and d["liu_verdict_frozen"].startswith("missed")   # A17
    bad_coh = [x if x["input"] != "failing_1_repeated_token" else {**x, "nll_clean_mean": 2.0} for x in coh_inputs()]
    f = A.dose_scale_compute("G4", sweep, [{"nll_clean_mean": 3.2}] * 10, bad_coh, rms, plan["sweep"]["poles"], pc)
    assert not f["g_coh"]["pass"] and f["alpha_c"] == 16.0 and f["alpha_c_frozen"] == 8.0      # A24: the G-pc dose below the ceiling
    assert f["arm1_doses"][0] == -16.0 and f["d_p"] == 8.0 and f["alpha_c_fallback"]["pc_mean_dnll"] == 12.3
    assert f["liu_verdict_frozen"] == d["liu_verdict_frozen"] and f["stamp"] == "coherence gate not shown to work"
    with pytest.raises(AssertionError, match="no G-pc reading below the ceiling"):
        A.dose_scale_compute("G4", sweep, [{"nll_clean_mean": 3.2}] * 10, bad_coh, rms, plan["sweep"]["poles"],
                             {**pc, "mean_dnll": 15.5, "pass": False})


def test_replacement_rule():
    roles = {"model_key": "Q4B", "arm1": [{"target": f"C{k}", "status": "candidate_replacement", "order": k} for k in range(3)] +
             [{"target": "K", "status": "kept"}]}
    fire = lambda p, n: [{"pole": p, "fires": i < n} for i in range(20)]  # noqa: E731
    rule = {"threshold_frac": 0.3, "min_prompts": 15}
    r = A.replacement_compute(roles, fire("C0", 14) + fire("C1", 15) + fire("C2", 20), rule)
    assert r["replacement"] == "C1" and r["firing"] == {"C0": 14, "C1": 15, "C2": 20}
    r = A.replacement_compute(roles, fire("C0", 3) + fire("C1", 0) + fire("C2", 14), rule)
    assert r["replacement"] is None and r["statement"].startswith("dropped: no candidate fires on at least 15 of 20")


def test_label_wording_a4():
    """A4: REFUTED only when wholly on the wrong side; NOT SHOWN when covering the null outside the margin; EQUIVALENT inside;
    the room stamp follows every label; H_pred_conf is an equivalence row."""
    assert A.label_dir({"est": 0.1, "lo": -0.05, "hi": 0.3}).startswith("NOT SHOWN, interval crosses 0")
    assert A.label_dir({"est": 0.0, "lo": -0.05, "hi": 0.05}).startswith("EQUIVALENT")
    assert A.label_dir({"est": -0.2, "lo": -0.3, "hi": -0.0}).startswith("REFUTED")
    assert A.label_dir({"est": 0.2, "lo": 0.1, "hi": 0.3}).startswith("SUPPORTED, interval above 0")
    assert A.label_dir({"est": -0.3, "lo": -0.4, "hi": -0.1}, flip=True).startswith("SUPPORTED")
    assert A.label_write({"est": 0.05, "lo": -0.02, "hi": 0.12}, {"lo": 0.0, "hi": 0.1}, 0.04).startswith("NOT SHOWN")
    assert A.label_write({"est": 0.2, "lo": 0.1, "hi": 0.3}, {"lo": -0.1, "hi": 0.2}, 0.05).startswith("ABOVE SHUFFLE, NOT ABOVE FIXED-LABEL NULL")
    assert A.label_repair({"est": 1.0, "lo": 0.9, "hi": 1.2}).startswith("EQUIVALENT TO NO REPAIR")
    assert A.label_repair({"est": 2.0, "lo": 1.0, "hi": math.inf}).startswith("REFUTED")
    assert A.label_suff({"est": 0.34, "lo": 0.3, "hi": 0.4}, {"lo": -0.1, "hi": 0.1}).startswith("EQUIVALENT TO CHANCE")
    assert A.label_suff({"est": 0.4, "lo": 0.3, "hi": 0.5}, {"lo": -0.1, "hi": 0.1}).startswith("NOT SHOWN")
    assert A.label_conf({"est": 0.0, "lo": -0.1, "hi": 0.15}).startswith("SUPPORTED")
    assert A.label_conf({"est": 0.3, "lo": 0.1, "hi": 0.5}).startswith("REFUTED (positive)")
    assert A.label_conf({"est": 0.1, "lo": -0.1, "hi": 0.4}).startswith("NOT SHOWN")
    assert A.label_swing(0.3, {"est": 0.25, "lo": 0.1, "hi": 0.4}, "presence").startswith("SWINGS")
    assert A.label_swing(0.05, {"est": 0.0, "lo": -0.05, "hi": 0.06}, "presence").startswith("NO SWING")
    assert A.label_swing(0.15, {"est": 0.1, "lo": -0.05, "hi": 0.2}, "presence").startswith("UNRESOLVED")
    rm = {"r_pass": 0.5, "r_equiv": 0.3, "stamps": ["underpowered for a direction"], "readable": True, "equiv_readable": False}
    assert R.apply_room("EQUIVALENT, interval crosses 0", set(), rm).startswith("EQUIVALENT NOT READABLE")
    assert R.apply_room("NOT SHOWN, x", set(), rm).endswith("[R-pass 0.50, R-equiv 0.30; underpowered for a direction]")


def test_freeze0_unblind0_study0(tmp_path):
    """Arm 0 per model, then study0 on three verdict files: B1 (A16) = with-vocabulary minus re-explained s over ONE
    items, pooled over the counted models, with its room row (plant +0.10, margin +-0.05)."""
    roles, yn, voc, orig, fc3, retest, pc, proj, rx, rxv = arm0_world()
    with pytest.raises(AssertionError, match="outside the retest pairs"):
        A.freeze0_compute("Q4B", roles, yn, retest, pc, n_distinct_of(pc), **FAST)
    thr = freeze0_of(roles, yn, voc, fc3, retest, pc)
    assert len(thr["null_values"]["B1"]) == 320 and thr["room"]["B1_model"]["effect"] == 0.10
    assert 0 < thr["delta_w"] < 0.1 and thr["g_judge0"]["pass"] and thr["g_retest"]["yn_true"]["kappa"] == 1.0
    assert thr["g_retest"]["yn_true"]["failing_input"]["fails"] and 0.1 < thr["fixed_rate"]["est"] < 0.3
    v = A.unblind0_compute("Q4B", roles, thr, G0, yn, voc, orig, fc3, GATES_OK, proj, rx, rxv, SUB, **FAST)
    assert v["rows"]["H_write"]["label"].startswith("H_WRITE") and v["n_items"] == 360 and v["g_n"]["pass"]
    assert v["g_n"]["need"] == 140 and v["g_n"]["failing_input"] == {"n": 139, "fails": True}
    b1 = v["rows"]["B1_model"]
    assert b1["n"] == 320 and b1["L"]["est"] > 0 and "[R-pass" in b1["label"]
    assert v["rows"]["fc3"]["label"] == "NOT MEASURED (A22: Arm 0 fc3 is not run)"
    with_fc3 = A.unblind0_compute("Q4B", roles, thr, G0, yn, voc, orig, fc3, GATES_OK, proj, rx, rxv,
                                  {**SUB, "tasks": {c: t + ["fc3"] for c, t in SUB["tasks"].items()}}, **FAST)
    assert "chance 1/3" in with_fc3["rows"]["fc3"]["label"]
    assert len(v["pair_values_B1"]) == 320 and len(v["null_values_B1"]) == 320
    lit = v["secondary"]["literal_overlap"]
    assert lit["reexplained"]["n_literal"] == 80 and lit["original"]["n_literal"] == 160 and lit["with_vocab"]["n_literal"] == 160
    banks = []
    for m in ("Q4B", "G4", "O7"):
        (tmp_path / f"verdict_arm0_{m}.json").write_text(json.dumps({**v, "model_key": m}))
        (tmp_path / f"bank_{m}").mkdir()
        (tmp_path / f"bank_{m}" / "controls.json").write_text(json.dumps({"known": {"failing_input": {"shift": 1.0, "min_shift_nats": 0.5}}}))
        banks += ["--bank", f"{m}={tmp_path / f'bank_{m}'}"]
    A.main(["study0", "--results-dir", str(tmp_path)] + banks)
    st = json.loads((tmp_path / "study_arm0.json").read_text())
    assert st["B1_pooled"]["L"]["n"] == 960 and st["B1_pooled"]["label"].startswith("SUPPORTED, interval above 0")
    assert st["B1_pooled"]["room"]["effect"] == 0.10 and "B1 leak L" in (tmp_path / "grid.md").read_text()
    labs = [v["rows"]["H_write"]["label"], v["rows"]["H_write"]["label"], "CANCELLED (x)"]
    assert A.study_label(labs, "H_WRITE") == "H_WRITE"
    assert A.study_label(["EQUIVALENT, a", "EQUIVALENT, b", "NOT SHOWN, c"], "SUPPORTED") == "EQUIVALENT"


def repair_recs(ratio=lambda i: 0.3, n_poles=30, d_even=lambda i: 0.05, manual_err=0.001, wrong_err=0.5):
    rng = np.random.default_rng(0)
    roles = {"model_key": "Q4B", "poles": {}, "pairs": []}
    recs = {}
    for i in range(n_poles):
        p = pid(4, i, 1 if i % 2 == 0 else -1)
        roles["poles"][p] = {"class": "ONE" if i % 2 == 0 else "UNK"}
        cs = []
        for k in range(100):
            d = (0.05 if k % 2 else d_even(i)) + 0.01 * rng.standard_normal()
            cs.append({"k": k, "tok": 2048 * k + 5, "a_ours": 2.0, "a_off": 2.0, "clean_nll_ours": 1.0, "clean_nll_off": 1.0,
                       "clean_nll_manual": 1.0 + manual_err, "clean_nll_manual_early": 3.0, "clean_nll_manual_model_dtype": 1.0,
                       "clean_nll_manual_model_dtype_wrong_eps": 1.0 + wrong_err,
                       "direct_dnll": d, "direct_dnll_postrenorm": d,
                       "direct_dnll_finalrenorm": d, "tonly_dnll": ratio(i) * 0.05, "dnll_off": ratio(i) * 0.05,
                       "tonly_identity_max_abs_dlogit": 0.0 if k == 0 else None})
        recs[p] = {"pole": p, "layer": 4, "failing_input": {"layer": 18}, "contexts": cs}
    roles["pairs"] = [{"one": pid(4, 2 * j, 1), "ctrl": pid(4, 2 * j + 1, -1)} for j in range(n_poles // 2)]
    return roles, recs


def test_repair_odd_even_and_pooled():
    """A6: qualify on odd k, estimate on even k from the t-only total; D_p <= 0 on the even half gives an infinite ratio."""
    roles, recs = repair_recs()
    r = A.repair_compute(roles, recs, GATES_OK)
    assert r["H_repair"]["label"].startswith("H_REPAIR, interval below 0.5") and r["n_qualifying"] == 30
    roles2, recs2 = repair_recs(lambda i: (0.5, 1.0, 1.5)[i % 3])
    r2 = A.repair_compute(roles2, recs2, GATES_OK)
    assert r2["H_repair"]["label"].split(",")[0] in ("NOT SHOWN", "EQUIVALENT TO NO REPAIR")
    roles3, recs3 = repair_recs(d_even=lambda i: -0.05 if i < 20 else 0.05)
    r3 = A.repair_compute(roles3, recs3, GATES_OK)
    assert r3["n_direct_not_replicated"] == 20 and r3["M_r"]["est"] == math.inf and r3["H_repair"]["label"].startswith("REFUTED")
    p = A.repair_pooled({"Q4B": r, "G4": r3}, {"Q4B": roles, "G4": roles3})
    assert p["pairs_dropped_infinite"] == 10 and p["paired_ratio_diff"]["n"] == 20
    bad = dict(recs)
    k0 = next(iter(bad))
    bad[k0] = {**bad[k0], "contexts": [{**c, "tonly_identity_max_abs_dlogit": 0.5 if c["k"] == 0 else None} for c in bad[k0]["contexts"]]}
    assert A.repair_compute(roles, bad, GATES_OK)["n_fit"] == 29                # identity != 0: the pole leaves the rows


def test_freeze1_unblind1_paired_and_room():
    """SPEC §7.3 (A18): R-pass plants 0.30 on a copy of the control; on a control with S_c near 0 (per-prompt swing
    +-0.1) the SWINGS rule (|S_t| >= 0.20) fires in >= 80% at 20 prompts and below 80% on the first 2 prompts."""
    thr, t = arm1_run(ctrl_amp=0.05)
    p = thr["pairs"]["L11N1+"]
    assert p["d_star"] == 2 and p["room"]["r_pass"] >= 0.8 and p["room"]["failing_input_2_prompts"]["fails"]
    assert t["label"].startswith("SWINGS, interval above 0 (paired S_t - S_c)") and "underpowered for a swing" not in t["label"]
    assert "[R-pass" in t["label"] and t["firing_count"] == 17
    assert A.ROOM1_PLANT == {"presence": 0.30, "count": 1.5}
    assert t["S"]["L11N1+"] == pytest.approx(0.8) and abs(t["S"]["L11N2+"]) < 0.05
    roles, plan, sets, cal, inp = arm1_world(ctrl_amp=0.05)
    blind = {"S": [r if r["pole"] != "L11N1+" else {k: r[k] for k in ("pole", "alpha", "prompt_i", "k", "n_new_tokens", "nll_clean_mean",
                                                                   "realized_cos")} for r in sets["S"]]}
    thr2 = A.freeze1_compute("Q4B", roles, plan, blind, cal, inp, None, **ROOM1)            # never reads a target completion
    assert thr2["pairs"]["L11N1+"]["room"] == p["room"]
    _, flat = arm1_run(target_rate={-2: 0.5, -1: 0.5, 0: 0.5, 1: 0.5, 2: 0.5})
    assert flat["label"].split(",")[0].split(" [")[0] in ("NO SWING", "UNRESOLVED")


def test_freeze2_unblind2_two_way():
    roles, fc3, guess, thr, samples = arm2_world()
    assert thr["g_judge2"]["pass"] and thr["g_coh"]["pass"] and thr["g_coh"]["passing_inputs"]["label_prompted"]["pass"]
    with pytest.raises(AssertionError, match="steered answer"):
        A.freeze2_compute("Q4B", roles, fc3, [], [], [], coh_inputs(), [], **FAST)
    v = A.unblind2_compute("Q4B", roles, thr, fc3, guess, GATES_OK, 4.0, samples)
    assert v["g_n"]["pass"] and head_of(v["rows"]["H_suff"]["label"]) in ("SUPPORTED", "ABOVE CHANCE, NOT ABOVE ALPHA = 0", "NOT SHOWN")
    assert "chance 1/3" in v["rows"]["H_suff"]["label"] and "[R-pass" in v["rows"]["H_suff"]["label"]
    assert v["rows"]["H_suff"]["o_dp"]["lo"] < v["rows"]["H_suff"]["o_dp"]["est"] < v["rows"]["H_suff"]["o_dp"]["hi"]
    assert len(v["secondary"]["guesses"]) == 10 and v["rows"]["H_pred_conf"]["spearman"]["est"] is not None


def head_of(label):
    return label.split(",")[0].split(" [")[0]


def test_missed_predictions_table():
    v1 = {"Q4B": {"targets": {"L27N2924-": {"label": "NO SWING, x", "S": {"L27N2924-": 0.01, "L27N7674+": 0.02}, "control": "L27N7674+"},
                              "L11N5238+": {"label": "NO SWING, y", "S": {"L11N5238+": 0.0, "L11N4144+": 0.3}, "control": "L11N4144+"}}}}
    rows = A.missed_compute(v1, {"Q4B": {"alpha_c": 8, "alpha_c_frozen": 8}, "G4": {"alpha_c": 64, "alpha_c_frozen": 32}})
    by = {r["prediction"]: r for r in rows}
    assert by["SPEC §5.6 Q4B L27N2924-"]["missed"] and not by["SPEC §5.6 Q4B L11N5238+"]["missed"]
    assert by["SPEC §5.6 Q4B L11N5238+ control"]["missed"] and by["SPEC §5.6 summary: alpha_c >= 16 (Q4B)"]["missed"]
    assert by["SPEC §5.3 / §11 held-out alpha_c from Liu 2026 (Q4B)"]["missed"]
    assert not by["SPEC §5.3 / §11 held-out alpha_c from Liu 2026 (G4)"]["missed"]               # A17: 16 or 32
    g4 = {r["prediction"]: r for r in A.missed_compute(v1, {"G4": {"alpha_c": 32, "alpha_c_frozen": 64}})}
    assert g4["SPEC §5.3 / §11 held-out alpha_c from Liu 2026 (G4)"]["missed"]                 # A24: scored on the frozen alpha_c


# ------------------------------------------------------------------------------------------ judge and RE-EXPLAIN
def test_reexplain_requests():
    """Bug 15 (A1, A16, A19): on the real parent files the rebuilt rx requests differ from the parent only by the two user
    lines and the two system passages, the rxv requests only by the model; ids carry the explainer: prefix and pass
    make_request; the model is the record's reported_models[0]; both batches hash to the manifest; a request edited
    anywhere else, or an id without its role prefix, is refused."""
    rx, rxv, rep = JG.rebuild_reexplain("Q4B", PLAN_DIR)
    assert rep["n_requests"] == 550 and rep["by_class"] == {"ONE": 358, "UNK": 192} and rep["n_verified"] == 550
    assert rep["with_vocab"]["n_requests"] == rep["with_vocab"]["n_verified"] == 358 and rep["n_through_make_request"] == 550
    assert all(r["id"].startswith("explainer:rx:") for r in rx) and all(r["id"].startswith("explainer:rxv:") for r in rxv)
    rec = json.loads(pathlib.Path(json.loads((PLAN_DIR / "judge_prompts.json").read_text())["judge"]["sources"]
                                  ["model_backend_temperature"]["path"]).read_text())
    assert all(r["model"] == rec["reported_models"][0] for r in rx + rxv)
    man = json.loads((PLAN_DIR / "reexplain_Q4B.json").read_text())
    parent = {q["id"]: q for q in R.read_jsonl(man["parent_requests"]["path"])}
    q = parent["explainer:" + rxv[0]["id"][len("explainer:rxv:"):] + ":0"]
    assert {k for k in JG.REQUEST_KEYS if rxv[0][k] != q[k]} <= {"id", "model"} and "Output vocabulary, most promoted: " in rxv[0]["user"]
    with pytest.raises(AssertionError, match="user differs"):
        JG.verify_reexplain_vocab([{**rxv[0], "user": rxv[0]["user"] + "\n"}], parent, rec["reported_models"][0])
    with pytest.raises(ValueError, match="must start with the role"):
        JG.through_make_request([{**rx[0], "id": "rx:" + rx[0]["id"][len("explainer:rx:"):]}])
    assert JG.canonical_sha256(rxv) == man["with_vocab"]["requests_sha256"]
    rows, dec = JG.collect_reexplain({rxv[0]["id"]: {"explanation": "e", "class": "ONE", "confidence": 0.5, "jobs": "j"}},
                                     {rxv[1]["id"]}, [rxv[0]["id"], rxv[1]["id"]], "m", JG.RX_ID["rxv"])
    assert rows[0]["pole"] == rxv[0]["id"][len("explainer:rxv:"):] and dec == [{"pole": rxv[1]["id"][14:], "id": rxv[1]["id"]}]
    two = rx[:2]
    assert JG.verify_reexplain(two, parent, rec["reported_models"][0])["n_verified"] == 2
    with pytest.raises(AssertionError, match="user text edited"):
        JG.verify_reexplain([{**two[0], "user": two[0]["user"].replace("\n", "\n\n", 1)}], parent, rec["reported_models"][0])
    with pytest.raises(AssertionError, match="system text edited"):
        JG.verify_reexplain([{**two[0], "system": two[0]["system"] + " extra"}], parent, rec["reported_models"][0])
    with pytest.raises(AssertionError, match="model"):
        JG.verify_reexplain([{**two[0], "model": "some-other-model"}], parent, rec["reported_models"][0])
    assert JG.canonical_sha256(rx) == man["requests_sha256"]


def judge_fixture(dry_bank, tmp_path):
    out, plan = dry_bank
    items = [q["pole"] for q in plan["poles"]]
    roles = {"model_key": "Q4B", "one": items[:6],
             "poles": {p: {"label": f"Fires on the word list in code number {k}", "class": "ONE" if k < 6 else "UNK"}
                       for k, p in enumerate(items)}}
    draws = {"model_key": "Q4B", "items": items, "retest": items[:2],
             "judge0_pc": [{"pole": e["pole"], "shuf1": items[0]} for e in plan["judge0_pc"]],
             "draws": {p: {"shuf1": items[(k + 1) % 8], "shuf2": items[(k + 2) % 8], "fixed_list": items[(k + 3) % 8],
                           "fc3_candidates": [p, items[(k + 4) % 8], items[(k + 5) % 8]], "fc3_truth": "A"} for k, p in enumerate(items)}}
    draws["a22"] = {**SUB, "items": items, "judge0_pc_poles": [plan["judge0_pc"][0]["pole"]], "retest": items[:2]}
    shutil.copy(PLAN_DIR / "judge_prompts.json", tmp_path / "judge_prompts.json")
    (tmp_path / "roles_Q4B.json").write_text(json.dumps(roles))
    (tmp_path / "judge_draws_Q4B.json").write_text(json.dumps(draws))
    res = tmp_path / "results"
    res.mkdir()
    (res / "reexplain_Q4B.jsonl").write_text("".join(json.dumps({"pole": p, "explanation": f"Marks a token in prose, case {k}",
                                                                 "class": "ONE"}) + "\n" for k, p in enumerate(items)))
    (res / "reexplain_vocab_Q4B.jsonl").write_text("".join(json.dumps({"pole": p, "explanation": f"Writes words in prose, case {k}",
                                                                       "class": "ONE"}) + "\n" for k, p in enumerate(items[:6])))
    return out, items, roles, res


def build_j0_a0(out, tmp_path, res, jd, prompt_tokens=350, completion_tokens=100):
    JG.main(["build", "--step", "J0", "--model", "Q4B", "--bank", str(out), "--plan-dir", str(tmp_path), "--results-dir", str(res),
             "--out", str(jd)])
    plant_usage(jd, "j0-Q4B", prompt_tokens, completion_tokens)
    JG.main(["build", "--step", "A0", "--model", "Q4B", "--bank", str(out), "--plan-dir", str(tmp_path), "--results-dir", str(res),
             "--out", str(jd)])


def plant_usage(jd, batch, prompt_tokens, completion_tokens):
    """usage rows as neurons_llm writes them, one per request of the batch."""
    L.append_jsonl(pathlib.Path(jd) / "responses" / f"{batch}.usage.jsonl",
                   [{"id": r["id"], "model": r["model"], "latency_s": 1.0, "finish_reason": "stop", "prompt_tokens": prompt_tokens,
                     "completion_tokens": completion_tokens, "utc": "2026-10-26T00:00:00Z", "attempts": 1}
                    for r in R.read_jsonl(pathlib.Path(jd) / "requests" / f"{batch}.jsonl")])


def test_judge_build0_and_collect(dry_bank, tmp_path, capsys):
    """A22: A0 judges the a22 subsample with the per-class task lists (ONE 4, UNK 3), the secondary label sets on ONE
    items only, judge0_pc_poles and the retest tasks; no a0-fc3 batch; the stop-rule projection is printed."""
    out, items, roles, res = judge_fixture(dry_bank, tmp_path)
    jd = tmp_path / "judge"
    build_j0_a0(out, tmp_path, res, jd)
    assert "JUDGE_BUDGET" in capsys.readouterr().out and not (jd / "requests" / "a0-fc3-Q4B.jsonl").exists()
    reqs, keys = R.read_jsonl(jd / "requests" / "a0-yn-Q4B.jsonl"), R.read_jsonl(jd / "keys" / "a0-yn-Q4B.jsonl")
    jp = json.loads((PLAN_DIR / "judge_prompts.json").read_text())["judge"]
    by = {c: sorted({k["task"] for k in keys if roles["poles"][k["pole"]]["class"] == c}) for c in ("ONE", "UNK")}
    assert by == {"ONE": sorted(SUB["tasks"]["ONE"]), "UNK": sorted(SUB["tasks"]["UNK"])}
    assert len(reqs) == 6 * 4 + 2 * 3 and all(tuple(r) == JG.REQUEST_KEYS and (r["model"], r["temperature"], r["max_tokens"]) ==
                                   (jp["model"], jp["temperature"], jp["max_tokens"]) for r in reqs)
    assert all(re.fullmatch(r"judge:a0-yn-Q4B:\d{6}", r["id"]) for r in reqs) and [r["id"] for r in reqs] == [k["id"] for k in keys]
    assert sorted({k["task"] for k in keys}) == ["yn_fixed", "yn_shuf1", "yn_shuf2", "yn_true"]
    fixed = [k for k in keys if k["task"] == "yn_fixed"]
    assert all(k["shown_label_pole"] == k["pole"] and k["list_pole"] != k["pole"] for k in fixed)
    assert {k["label_set"] for k in R.read_jsonl(jd / "keys" / "a0-yn-orig-Q4B.jsonl")} == {"original"}
    kv = R.read_jsonl(jd / "keys" / "a0-yn-vocab-Q4B.jsonl")
    assert {k["label_set"] for k in kv} == {"with_vocab"} and {k["pole"] for k in kv} <= set(items[:6])
    assert [k["task"] for k in kv] == ["yn_true"] * 6 and len(R.read_jsonl(jd / "keys" / "a0-yn-orig-Q4B.jsonl")) == 6
    assert all("Writes words in prose" in r["user"] for r in R.read_jsonl(jd / "requests" / "a0-yn-vocab-Q4B.jsonl"))
    kr = R.read_jsonl(jd / "keys" / "a0-retest-Q4B.jsonl")
    assert sorted((k["pole"], k["task"]) for k in kr) == sorted((p, t) for p in items[:2] for t in SUB["retest_tasks"])
    assert len(R.read_jsonl(jd / "keys" / "a0-pc-Q4B.jsonl")) == 2 and len(R.read_jsonl(jd / "requests" / "j0-Q4B.jsonl")) == 44
    for b in ("a0-yn", "a0-yn-vocab", "a0-yn-orig", "a0-pc", "a0-retest"):
        batch = f"{b}-Q4B"
        rq = R.read_jsonl(jd / "requests" / f"{batch}.jsonl")
        ans = lambda r: {"match": "yes"} if "match" in r["schema"]["properties"] else {"choice": "A"}  # noqa: E731
        L.append_jsonl(jd / "responses" / f"{batch}.jsonl", [{"id": r["id"], "model": r["model"], "text": json.dumps(ans(r)),
                                                               "utc": "2026-10-26T00:00:00Z", "backend": "manual"} for r in rq[1:]])
        L.append_jsonl(jd / "responses" / f"{batch}.declined.jsonl", [{"id": rq[0]["id"]}])
    JG.main(["collect", "--step", "A0", "--model", "Q4B", "--out", str(jd), "--results-dir", str(res), "--backend", "manual"])
    r_ = R.read_jsonl(res / "judge_a0-yn-Q4B.jsonl")
    assert len(r_) == 30 and sum(x["declined"] for x in r_) == 1 and all(x["correct"] for x in r_ if not x["declined"])
    assert all(x["preflight"] is False and x["label_set"] == "reexplained" for x in r_)
    assert not (res / "judge_a0-fc3-Q4B.jsonl").exists()


def test_judge_requests_blind(dry_bank, tmp_path):
    """Bug 14 (A11): across every request build writes for J0, A0, J2, A2, no system or user text holds a pole id, a
    layer pattern, a class name, a dose, a model name or the study name; ids are opaque and start with "judge:"."""
    out, items, roles, res = judge_fixture(dry_bank, tmp_path)
    jd = tmp_path / "judge"
    build_j0_a0(out, tmp_path, res, jd)
    roles2, _, _, _, _ = arm2_world()
    labels = {p: f"Marks a token in prose, case {k}" for k, p in enumerate(roles2["poles"])}
    plan = {"doses": [2.0, 4.0], "primary_dose": 4.0, "neutral_prompts": ["a", "b"], "poles": [{"pole": e["pole"]} for e in roles2["arm2"]]}
    samples = [{"condition": "steer", "pole": None, "alpha": 0.0, "prompt_i": i, "k": k, "completion": f"some text {k}", "n_new_tokens": 20,
                "nll_clean_mean": 2.0} for i in range(2) for k in range(5)]
    samples += [{"condition": "steer", "pole": e["pole"], "alpha": 4.0, "prompt_i": 0, "k": k, "completion": f"steered text {k}",
                 "n_new_tokens": 20, "nll_clean_mean": 2.0} for e in roles2["arm2"][:5] for k in range(4)]
    jp = JG.load_prompts(PLAN_DIR)
    built = []
    for step in ("J2", "A2"):
        built += JG.build2_compute(step, "Q4B", roles2, jp, plan, samples, BAND, labels)[0]
    reqs = [r for f in sorted((jd / "requests").glob("*.jsonl")) for r in R.read_jsonl(f)] + [r for _, rq, _ in built for r in rq]
    assert len(reqs) > 50
    forbidden = re.compile(r"L\d+N\d+|\b(ONE|UNK|TWO-REL|UNREL)\b|(?i:\balpha\b|α|\bdose\b|claude|sonnet|opus|qwen|gemma|olmo|neuronrw|neuronoff)")
    poles = set(items) | set(roles2["poles"])
    for r in reqs:
        assert r["id"].startswith("judge:") and re.fullmatch(r"judge:[a-z0-9-]+-Q4B:\d{6}", r["id"]), r["id"]
        for field in ("system", "user"):
            assert not forbidden.search(r[field]), (r["id"], forbidden.search(r[field]).group(0))
            assert not any(p in r[field] for p in poles)


BAND = {"lo": 1.0, "hi": 3.0, "hi_alpha0": 3.0, "hi_natural": 3.0, "n_alpha0": 100, "n_natural": 256}


def test_judge_build2_coherent_cells(tmp_path):
    roles, _, _, _, _ = arm2_world()
    poles = [e["pole"] for e in roles["arm2"]]
    labels = {p: f"label {p}" for p in roles["poles"]}
    plan = {"doses": [2.0, 4.0], "primary_dose": 4.0, "neutral_prompts": ["a", "b"], "poles": [{"pole": p} for p in poles]}
    samples = [{"condition": "steer", "pole": None, "alpha": 0.0, "prompt_i": i, "k": k, "completion": f"t{k}", "n_new_tokens": 20,
                "nll_clean_mean": 2.0} for i in range(2) for k in range(10)]
    p0 = poles[0]
    samples += [{"condition": "steer", "pole": p0, "alpha": 4.0, "prompt_i": 0, "k": k, "completion": f"s{k}", "n_new_tokens": 20,
                 "nll_clean_mean": 2.0 if k < 3 else 9.0} for k in range(10)]
    samples += [{"condition": "steer", "pole": p0, "alpha": 2.0, "prompt_i": 0, "k": k, "completion": f"u{k}", "n_new_tokens": 20,
                 "nll_clean_mean": 2.0 if k < 2 else 9.0} for k in range(10)]
    samples += [{"condition": "label_prompt", "pole": p0, "alpha": 0.0, "prompt_i": None, "k": k, "completion": f"l{k}",
                 "n_new_tokens": 20, "nll_clean_mean": 2.0} for k in range(10)]
    jp = JG.load_prompts(PLAN_DIR)
    out = {b: (r, k) for b, r, k in JG.build2_compute("A2", "Q4B", roles, jp, plan, samples, BAND, labels)[0]}
    keys = out["a2-fc3-Q4B"][1]
    mine = [k for k in keys if k["pole"] == p0]
    assert sorted((k["task"], k["alpha"], k["n_texts_shown"]) for k in mine) == \
        [("fc3_alpha0", 0.0, 10), ("fc3_alpha0", 0.0, 10), ("fc3_label_prompt", 0.0, 10), ("fc3_steer", 4.0, 3)]
    assert len(out["a2-guess-Q4B"][1]) == 1 and out["a2-guess-Q4B"][1][0]["n_texts_shown"] == 3
    pool = [j for j, k in enumerate(keys) if k["task"] in ("fc3_steer", "fc3_alpha0")]           # A22: the fc3 cells only
    n = round(0.1 * len(pool))
    pick = sorted(np.random.default_rng([R.SEED, 0, 13]).choice(pool, n, replace=False).tolist())
    assert [k["retest_of"] for k in out["a2-retest-Q4B"][1]] == [keys[j]["id"] for j in pick] or \
        sorted(k["retest_of"] for k in out["a2-retest-Q4B"][1]) == sorted(keys[j]["id"] for j in pick)
    j2 = JG.build2_compute("J2", "Q4B", roles, jp, plan, samples, BAND, labels)[0][0]
    assert j2[0] == "j2-Q4B" and all(k["preflight"] and k["task"] in ("fc3_alpha0", "fc3_label_prompt") for k in j2[2])


# ------------------------------------------------------------------------------------------ the job, dry (every stage)
@pytest.mark.parametrize("arch", ARCHS)
def test_dry_run_every_stage_writes_metrics_inside_the_loop(arch, tmp_path):
    """arm0, arm1, arm2 on the tiny model: every model gate (G-gen included) passes with its failing input failing;
    every SCHEMA v3 key is present; metrics.json is read back from disk after every write; generate calls are counted
    one write at a time; G-coh is recorded (a random model gives every string the same NLL, so it cannot pass);
    steered rows carry realized_cos."""
    rms = None
    for stage in ("arm0", "arm1", "arm2"):
        job = D.build(arch, tmp_path, stage, rms=rms)
        seen = D.run_watched(job)
        m = json.loads((job.out / "metrics.json").read_text())
        assert m["status"] == "complete" and all(m["gates"][g] for g in D.MODEL_GATES) and seen[-1]["status"] == "complete"
        assert isinstance(m["gates"]["coherence"], bool)
        assert D.schema_check(job.out, stage) > 20
        ctl = json.loads((job.out / "controls.json").read_text())
        assert ctl["identity"]["max_abs_dlogit"] == 0.0 and ctl["identity"]["failing_input"]["max_abs_dlogit"] > 0
        assert all(x["failing_input"]["steps"][0]["cos"] == 0.0 for x in ctl["gen"])
        neg = [x for x in ctl["place"] if x["alpha"] == -1.0]                    # A21: alpha = -1, signed cosine
        assert len(neg) == 3 and all(x["cos_median"] >= 0.95 and x["failing_input"]["cos_median"] < -0.99
                                     and not x["failing_input"]["pass"] for x in neg)
        if stage == "arm0":
            rms = json.loads((job.out / "arm0" / "rms.json").read_text())
            assert sorted({x["repair_poles_done"] for x in seen if "repair_poles_done" in x}) == [0, 1, 2, 3]
            assert m["throughput"]["gen_rows_per_s_arm1probe"] > 0 and m["throughput"]["arm1_mean_prompt_tokens"] > 0
        else:
            calls = [x["n_generate_calls_done"] for x in seen if "n_generate_calls_done" in x]
            planned = m["progress"]["n_generate_calls_planned"]
            assert calls[-1] == planned and sorted(set(calls)) == list(range(1, planned + 1))
            assert json.loads((job.out / stage / "rms_check.json").read_text())["max_rel_diff"] == 0.0


def test_job_aborts_on_a_planted_known_number_failure(tmp_path):
    def plant(plan):
        plan["known"]["own_clean_nll_mean_banked"] += 1.0
    job = D.build("qwen3", tmp_path, "arm0", edit_plan=plant)
    with pytest.raises(SystemExit, match="gate failure"):
        job.run()
    m = json.loads((job.out / "metrics.json").read_text())
    assert m["status"] == "aborted_gate" and m["gates"]["known"] is False and m["gates"]["identity"] is True
    assert not (job.out / "arm0" / "projections.jsonl").exists() and not (job.out / "sweep" / "samples.jsonl").exists()


def test_job_refuses_an_rms_file_of_another_model(tmp_path):
    job = D.build("qwen3", tmp_path / "a", "arm1")
    job.rms_banked = {**job.rms_banked, "model_key": "G4"}
    with pytest.raises(AssertionError, match="another model"):
        job.measure_rms()


# ------------------------------------------------------------------------------------------ A20, A21 (post-freeze fixes)
def test_firing_set_rule_and_job_count(tmp_path):
    """A20: ranked by frequency over the positions, ties by best rank, top 20, distinct count; plan and job rules agree;
    the job raises when its count differs from the plan's or falls below 10 (registered failing inputs)."""
    mp = JG.make_plan_module(PLAN_DIR)
    strings = ["b", "a", "a", "c", "b", "d"] + [f"t{k % 25}" for k in range(60)]
    top, n = J.firing_set(strings)
    assert (top, n) == mp.firing_set(strings) and n == 29 and len(top) == 20
    assert top[:3] == ["t0", "t1", "t2"] and J.firing_set(["b", "a", "a", "b", "c"]) == (["b", "a", "c"], 3)
    rng = np.random.default_rng(0)
    for _ in range(50):
        xs = [f"s{v}" for v in rng.integers(0, rng.integers(1, 40), rng.integers(1, 200))]
        assert J.firing_set(xs) == mp.firing_set(xs)
    job = D.build("qwen3", tmp_path / "a", "arm0")
    job.firing_tokens()
    rows = R.read_jsonl(job.out / "arm0" / "firing_tokens.jsonl")
    assert [r["n_distinct"] for r in rows] == [e["n_distinct"] for e in job.plan["judge0_pc"]] and all(10 <= len(r["tokens"]) <= 20 for r in rows)
    job.plan["judge0_pc"][0]["n_distinct"] += 1
    with pytest.raises(AssertionError, match="distinct firing tokens"):
        job.firing_tokens()
    job.plan["judge0_pc"][0] = {**job.plan["judge0_pc"][0], "top_tok": job.plan["judge0_pc"][0]["top_tok"][:1], "n_distinct": 1}
    with pytest.raises(AssertionError, match="distinct firing tokens"):
        job.firing_tokens()
    with pytest.raises(AssertionError, match="firing-token tokenizer sha256"):
        D.build("qwen3", tmp_path / "b", "arm0", edit_plan=lambda p: p["judge0_pc_rule"]["tokenizer"].__setitem__("sha256", "x"))


def test_make_plan_judge0_pc_replacement():
    """A20 on the committed plans: top-1,000 positions, n_distinct >= 10 everywhere, the one replacement (G4 L01N5562+,
    1 distinct) recorded with its own same-tercile shuf1, and the runner's counts for the short poles reproduced from
    the corpus tokens and tokenizer file."""
    from tokenizers import Tokenizer
    nd = {}
    for m in ("Q4B", "G4", "O7"):
        a0 = json.loads((PLAN_DIR / f"arm0_{m}.json").read_text())
        dr = json.loads((PLAN_DIR / f"judge_draws_{m}.json").read_text())
        roles = json.loads((PLAN_DIR / f"roles_{m}.json").read_text())
        assert len(a0["judge0_pc"]) == 100 and all(len(e["top_tok"]) == 1000 and e["n_distinct"] >= 10 for e in a0["judge0_pc"])
        assert [e["pole"] for e in a0["judge0_pc"]] == [e["pole"] for e in dr["judge0_pc"]]
        nd[m] = {e["pole"]: e["n_distinct"] for e in a0["judge0_pc"]}
        for x in a0["judge0_pc_replacements"]:
            q, s1 = x["replacement"], next(e["shuf1"] for e in dr["judge0_pc"] if e["pole"] == x["replacement"])
            assert roles["poles"][q]["class"] == roles["poles"][s1]["class"] == "ONE"
            assert roles["poles"][q]["tercile"] == roles["poles"][s1]["tercile"] and s1[:-1] != q[:-1]
    reps = {m: [(x["original"], x["n_distinct_original"], x["replacement"]) for x in
                json.loads((PLAN_DIR / f"arm0_{m}.json").read_text())["judge0_pc_replacements"]] for m in nd}
    assert reps == {"Q4B": [], "G4": [("L01N5562+", 1, "L24N8171-")], "O7": []}
    assert {p: n for p, n in nd["Q4B"].items() if n < 20} == {"L00N4968+": 14, "L03N8511+": 11, "L33N1238+": 15}
    assert {p: n for p, n in nd["G4"].items() if n < 20} == {"L29N4505+": 10}
    a0 = json.loads((PLAN_DIR / "arm0_Q4B.json").read_text())
    tk_rel = a0["judge0_pc_rule"]["tokenizer"]["path"]
    corpus = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus")
    assert hashlib.sha256((corpus / tk_rel).read_bytes()).hexdigest() == a0["judge0_pc_rule"]["tokenizer"]["sha256"]
    tk, tokens = Tokenizer.from_file(str(corpus / tk_rel)), np.load(corpus / "tok" / "qwen3" / "tokens.npy", mmap_mode="r")
    e = next(e for e in a0["judge0_pc"] if e["pole"] == "L00N4968+")
    assert J.firing_set([tk.decode([int(tokens[t])], skip_special_tokens=False) for t in e["top_tok"]])[1] == 14


def test_realized_cos_signed(m32):
    """A21: realized_cos is against the signed intended vector, so a negative dose banks about +1.0; the hook adding -v
    (the registered failing input) gives about -1.0, and rows carrying it read INSTRUMENT NOT SHOWN TO FIRE."""
    tok = tiny_tokenizer()
    w = R.pole_direction(m32, 1, 5, 1)
    S = {**SAMPLING, "max_new_tokens": 4}
    for a in (-3.0, 3.0):
        rows = R.generate_rows(m32, tok, "Here is some text:\n", [(1, w, a)] * 2, 7, S)
        assert all(r["realized_cos"] > 0.9999 for r in rows)
    ids = ids_batch(T=40)[0].tolist()
    good = R.realized_change(m32, ids, 8, 1, w, -1.0, "layer_output")
    bad = R.realized_change(m32, ids, 8, 1, w, -1.0, "layer_output_wrong_sign")
    assert good["cos_median"] >= 0.95 and bad["cos_median"] < -0.9999 and abs(bad["ratio_median"] - 1) < 1e-4
    _, t = arm1_run(realized=lambda p, a: bad["cos_median"] if a < 0 else good["cos_median"])
    assert t["label"].startswith("INSTRUMENT NOT SHOWN TO FIRE (median realized_cos below 0.95")
    _, t = arm1_run(realized=lambda p, a: good["cos_median"])
    assert t["label"].startswith("SWINGS")


def test_judge0_gate_floor_split(tmp_path):
    """A20: the G-judge0 yes-rate is printed for the 10-12 group and the rest; "floor too low" beside the label when the
    10-12 group is below 0.60 while the rest is at or above it; the gate still reads all poles; J0 command."""
    nd = {f"P{k}": 11 if k < 20 else 25 for k in range(100)}
    pt = {p: int(k >= 20 or k < 5) for k, p in enumerate(nd)}
    g = A.judge0_gate(pt, {p: 0 for p in nd}, 0.2, nd)
    assert g["pass"] and g["by_distinct"]["10-12"] == {"n": 20, "pc_true_yes_rate": 0.25} and "floor too low" in g["label"]
    assert A.judge0_gate({p: 1 for p in nd}, {p: 0 for p in nd}, 0.2, nd)["floor_note"] is None
    with pytest.raises(AssertionError, match="without a plan n_distinct"):
        A.judge0_gate({"Q": 1}, {}, 0.2, nd)
    (tmp_path / "arm0_T.json").write_text(json.dumps({"judge0_pc": [{"pole": p, "n_distinct": n} for p, n in nd.items()]}))
    rows = [jrow(k, t, p, "yes" if (t == "pc_true" and pt[p]) else "no", preflight=True)
            for k, (p, t) in enumerate((p, t) for p in list(nd)[:30] for t in ("pc_true", "pc_shuf", "yn_shuf1"))]
    (tmp_path / "judge_j0-T.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    A.main(["judge0", "--model", "T", "--plan-dir", str(tmp_path), "--results-dir", str(tmp_path)])
    out = json.loads((tmp_path / "j0_gates_T.json").read_text())["g_judge0"]
    assert out["n_pc"] == 30 and out["by_distinct"]["13-20"]["n"] == 10 and "floor too low" in out["label"]



# ------------------------------------------------------------------------------------------ A22 (judge budget)
def test_a22_subsample_determinism():
    """A22: stratified draws are proportional by largest remainder and reproduce from their seed (same seed, same draw;
    another seed, another draw); the committed a22 blocks are what make_plan's rule gives on the committed roles."""
    mp = JG.make_plan_module(PLAN_DIR)
    pool = [f"p{k:03d}" for k in range(97)]
    st = lambda x: int(x[1:]) % 3  # noqa: E731
    a = mp.stratified(pool, 50, st, np.random.default_rng([R.SEED, 0, 16]))
    assert a == mp.stratified(pool, 50, st, np.random.default_rng([R.SEED, 0, 16]))
    assert a != mp.stratified(pool, 50, st, np.random.default_rng([R.SEED, 0, 17])) and len(a) == 50
    assert [sum(st(x) == t for x in a) for t in (0, 1, 2)] == [17, 17, 16]           # 97 = 33 + 32 + 32: 17.01, 16.49, 16.49
    total = 0
    for m in ("Q4B", "G4", "O7"):
        d = json.loads((PLAN_DIR / f"judge_draws_{m}.json").read_text())
        roles = json.loads((PLAN_DIR / f"roles_{m}.json").read_text())
        a0 = json.loads((PLAN_DIR / f"arm0_{m}.json").read_text())
        sub, mi = d["a22"], {"Q4B": 0, "G4": 1, "O7": 2}[m]
        by_id = {x["pair_id"]: x for x in roles["pairs"]}
        terc = lambda p: roles["poles"][p]["tercile"]  # noqa: E731
        assert sub["pairs"] == mp.stratified(sorted(by_id), sub["n_pairs"], lambda i: terc(by_id[i]["one"]),
                                             np.random.default_rng([R.SEED, mi, 16]))
        in_pairs = {by_id[i]["one"] for i in sub["pairs"]}
        assert sub["one_extra"] == mp.stratified([p for p in roles["one"] if p not in in_pairs], sub["n_one_extra"], terc,
                                                 np.random.default_rng([R.SEED, mi, 17]))
        assert sub["judge0_pc_poles"] == mp.stratified([e["pole"] for e in a0["judge0_pc"]], sub["judge0_pc_n"], terc,
                                                       np.random.default_rng([R.SEED, mi, 19]))
        assert len(sub["items"]) == 150 and sum(roles["poles"][p]["class"] == "ONE" for p in sub["items"]) == 100
        assert set(sub["retest"]) <= set(sub["items"]) and len(sub["retest"]) == 15 and sub["g_n_arm0"] == 140
        assert sub["seeds"] == {"pairs": [R.SEED, mi, 16], "one_extra": [R.SEED, mi, 17], "retest": [R.SEED, mi, 18],
                                "judge0_pc": [R.SEED, mi, 19]}
        total += 1
    jp = json.loads((PLAN_DIR / "judge_prompts.json").read_text())
    assert jp["arm2_judged"]["prompts"] == jp["arm2_judged"]["guess_prompts"] == [0, 1]
    assert jp["budget"]["calls_worst_case"] == {"J0": 140, "A0": 2640, "J2": 120, "A2": 4008}
    assert jp["budget"]["calls_worst_case_total"] == 6908 and (jp["budget"]["limit_usd"], jp["budget"]["stop_usd"]) == (50.0, 48.0)   # A28


def a0_inputs(m):
    """Real roles and draws of model m with synthetic projections, firing tokens and labels for every pole."""
    roles = json.loads((PLAN_DIR / f"roles_{m}.json").read_text())
    draws = json.loads((PLAN_DIR / f"judge_draws_{m}.json").read_text())
    proj = {p: {"top": [{"str": f" t{j}"} for j in range(20)]} for p in roles["poles"]}
    ft = {e["pole"]: {"tokens": [f"f{j}" for j in range(12)]} for e in draws["judge0_pc"]}
    labels = {p: f"label {k}" for k, p in enumerate(roles["poles"])}
    return roles, draws, proj, ft, labels


def test_a22_call_counts_per_step():
    """The builder's counts on the committed plans: J0 140; A0 880 per model (550 primary, 100 + 100 secondary, 100
    G-judge0, 30 retest) = 2,640; and on a worst-case Arm 2 plan (120 poles, 3 doses, every cell coherent) J2 120 and
    A2 1,336 per model = 4,008; total 6,908 = the A22 table."""
    jp = JG.load_prompts(PLAN_DIR)
    roles, draws, proj, ft, labels = a0_inputs("Q4B")
    j0 = JG.build0_compute("J0", "Q4B", roles, draws, jp, proj, ft, labels, {})[0]
    n = {"J0": sum(len(r) for _, r, _ in j0), "A0": 0}
    for m in ("Q4B", "G4", "O7"):
        roles, draws, proj, ft, labels = a0_inputs(m)
        out = {b: len(r) for b, r, _ in JG.build0_compute("A0", m, roles, draws, jp, proj, ft, labels, labels)[0]}
        assert out == {f"a0-yn-{m}": 550, f"a0-yn-vocab-{m}": 100, f"a0-yn-orig-{m}": 100, f"a0-pc-{m}": 100,
                       f"a0-retest-{m}": 30}
        n["A0"] += sum(out.values())
    roles2, _, _, _, _ = arm2_world()
    assert len(roles2["arm2"]) == 120
    plan = {"doses": [2.0, 4.0, 8.0], "primary_dose": 4.0, "neutral_prompts": ["a", "b", "c", "d", "e"],
            "poles": [{"pole": e["pole"]} for e in roles2["arm2"]]}
    row = lambda pole, a, i, k, c="steer": {"condition": c, "pole": pole, "alpha": a, "prompt_i": i, "k": k, "completion": f"x{k}",  # noqa: E731
                                            "n_new_tokens": 20, "nll_clean_mean": 2.0}
    samples = [row(None, 0.0, i, k) for i in range(5) for k in range(3)]
    samples += [row(e["pole"], a, i, k) for e in roles2["arm2"] for a in plan["doses"] for i in range(5) for k in range(3)]
    samples += [row(e["pole"], 0.0, None, k, "label_prompt") for e in roles2["arm2"][:40] for k in range(3)]
    labels2 = {p: f"label {k}" for k, p in enumerate(roles2["poles"])}
    a2 = {b: len(r) for b, r, _ in JG.build2_compute("A2", "Q4B", roles2, jp, plan, samples, BAND, labels2)[0]}
    assert a2 == {"a2-fc3-Q4B": 960 + 40, "a2-guess-Q4B": 240, "a2-retest-Q4B": 96}
    n["J2"] = sum(len(r) for _, r, _ in JG.build2_compute("J2", "Q4B", roles2, jp, plan, samples, BAND, labels2)[0])
    n["A2"] = 3 * sum(a2.values())
    assert n == {"J0": 140, "A0": 2640, "J2": 120, "A2": 4008} and sum(n.values()) == 6908


def test_a22_stop_rule(dry_bank, tmp_path, capsys):
    """A22 cost rule: under the stop line A0 builds and the projection is printed; a planted over-budget projection
    (J0 usage priced so the rest passes 28 USD, or spent already near the line) refuses the step before any file is
    written; after J2, Arm 2 is projected from J2's own mean cost."""
    out, items, roles, res = judge_fixture(dry_bank, tmp_path)
    jp = JG.load_prompts(tmp_path)
    bud = jp["budget"]
    jd = tmp_path / "judge"
    build_j0_a0(out, tmp_path, res, jd, 350, 100)                                   # about 0.0017 USD per yn call
    pr = json.loads([x for x in capsys.readouterr().out.split("\n") if x.startswith("JUDGE_BUDGET")][0][len("JUDGE_BUDGET "):])
    unit = (350 * 2 + 100 * 10) / 1e6
    assert pr["unit_usd"] == pytest.approx(unit) and pr["step_calls"] == 30 + 6 + 6 + 2 + 4 and not pr["refuse"]
    assert pr["rest_usd"] == pytest.approx(2640 * unit + (120 + 4008) * (unit + 1400 * 2 / 1e6))
    jd2 = tmp_path / "judge2"
    JG.main(["build", "--step", "J0", "--model", "Q4B", "--bank", str(out), "--plan-dir", str(tmp_path), "--results-dir", str(res),
             "--out", str(jd2)])
    plant_usage(jd2, "j0-Q4B", 6000, 100)                                           # rest: about 6,900 calls x 13 mUSD > 48
    with pytest.raises(SystemExit, match="A22 stop rule: A0 refused"):
        JG.main(["build", "--step", "A0", "--model", "Q4B", "--bank", str(out), "--plan-dir", str(tmp_path), "--results-dir",
                 str(res), "--out", str(jd2)])
    assert not (jd2 / "requests" / "a0-yn-Q4B.jsonl").exists()
    big = JG.projection("A0", jd, bud, 10)
    L.append_jsonl(jd / "responses" / "spent-Q4B.usage.jsonl", [{"id": "judge:spent:000000", "prompt_tokens": 24_000_000 - 350 * 44,
                                                                 "completion_tokens": 0}])
    near = JG.projection("J2", jd, bud, 120)                                        # spent about 48 USD: J2 must not start
    assert not big["refuse"] and near["refuse"] and near["spent_usd"] > 47.9 and near["unit_source"].startswith("J0 mean fc3")
    with pytest.raises(SystemExit, match="A22 stop rule: A0 refused"):                # run refuses before any call
        JG.main(["run", "--step", "A0", "--model", "Q4B", "--plan-dir", str(tmp_path), "--out", str(jd)])
    plant_usage(tmp_path / "judge", "a0-yn-Q4B", 350, 100)
    j2 = tmp_path / "judge" / "requests" / "j2-Q4B.jsonl"
    j2.write_text(json.dumps({"id": "judge:j2-Q4B:000000", "model": "m"}) + "\n")
    plant_usage(tmp_path / "judge", "j2-Q4B", 2000, 50)
    after = JG.projection("A2", tmp_path / "judge", bud, 100)
    assert after["unit_source"] == "J2 mean" and after["unit_usd"] == pytest.approx((2000 * 2 + 50 * 10) / 1e6)



def test_repair_fit_manual_path_precision(model, m32):
    """Preflight 2 (G-repair-fit): the fp32 manual path reproduces the model exactly when the model runs in fp32, and the
    model-dtype manual path reproduces it exactly in bf16; in bf16 the fp32 manual path differs from the model only by
    the model's own rounding. The failing input reads the residual entering n_layers // 2."""
    ids = ids_batch(T=40)
    pos = list(range(5, 39, 3))
    tgt = [int(ids[0, p + 1]) for p in pos]
    r32 = R.repair_readout(m32, ids, pos, tgt, 0, 13)["rows"]
    r16 = R.repair_readout(model, ids, pos, tgt, 0, 13)["rows"]
    assert max(abs(r["clean_nll_manual"] - r["clean_nll_ours"]) for r in r32) < 1e-5
    assert max(abs(r["clean_nll_manual_model_dtype"] - r["clean_nll_ours"]) for r in r32 + r16) < 1e-6
    assert 0 < max(abs(r["clean_nll_manual"] - r["clean_nll_ours"]) for r in r16) < 1e-2
    assert R.early_layer(model) == len(text_tower(model).layers) // 2
    w = np.abs([r["clean_nll_manual_model_dtype_wrong_eps"] - r["clean_nll_ours"] for r in r16])
    assert np.median(w) > 0.01 or np.percentile(w, 95) > 0.05                   # A23 failing input exceeds the limits
    tower = text_tower(model)
    h = torch.randn(3, R.d_model(model), generator=torch.Generator().manual_seed(0)).to(model.dtype)
    ref = R.manual_logits_model_dtype(model, h)
    real = model.get_output_embeddings()(tower.norm(h))
    assert torch.equal(R.softcap(model, real), ref)                             # same arithmetic as the model's modules
    seen = []                       # the norm module only ever sees norm_gain's probe of ones; lm_head is never called
    hk = tower.norm.register_forward_hook(lambda m, a, o: seen.append(bool((a[0] == 1).all())))
    hl = model.get_output_embeddings().register_forward_hook(lambda m, a, o: seen.append(False))
    out = R.manual_logits_model_dtype(model, h)
    hk.remove()
    hl.remove()
    assert torch.equal(out, ref) and seen and all(seen)


def test_repair_failing_input_banked(dry_bank):
    """Each repair file and controls.json bank the failing-input layer (n_layers // 2) and its median shift per pole;
    the analysis reports the layer and the model-dtype comparison beside G-repair-fit."""
    out, plan = dry_bank
    ctl = json.loads((out / "controls.json").read_text())["repair_failing_input"]
    recs = [json.loads(f.read_text()) for f in sorted((out / "arm0" / "repair").glob("*.json"))]
    assert len(ctl) == len(recs) == len(plan["repair"]) and {c["pole"] for c in ctl} == {r["pole"] for r in recs}
    for r in recs:
        fi = r["failing_input"]
        assert fi["layer"] == plan["n_layers"] // 2
        assert fi["median_abs_shift_nats"] == pytest.approx(float(np.median([abs(c["clean_nll_manual_early"] - c["clean_nll_ours"])
                                                                             for c in r["contexts"]])))
        f = A.repair_fit(r)
        assert f["failing_input"]["layer"] == fi["layer"] and f["model_dtype_median_abs"] < 1e-6 and f["pass"]
        assert f["failing_input_amended"]["fails"] and f["frozen"]["pass"]



def test_repair_fit_amended_and_frozen_readings():
    """A23 on planted data: the fp32 manual path 0.03 nats off the model's NLL fails the frozen reading while the
    model-dtype manual path passes the amended gate; the H_repair label carries both readings; a wrong-epsilon path
    that does not exceed the limits (the registered failing input passing) cancels the amended reading."""
    roles, recs = repair_recs(manual_err=0.03)
    r = A.repair_compute(roles, recs, GATES_OK)
    f = next(iter(r["fit"].values()))
    assert f["pass"] and not f["frozen"]["pass"] and f["frozen"]["manual_median_abs"] == pytest.approx(0.03)
    assert r["n_fit"] == 30 and r["H_repair"]["label"].startswith("H_REPAIR, interval below 0.5")
    assert "[frozen G-repair-fit reading (fp32 manual vs model NLL): 30 of 30 poles out, FAIL; label under it: CANCELLED" in r["H_repair"]["label"]
    assert r["frozen_reading"]["n_fit"] == 0 and r["frozen_reading"]["H_repair"]["label"].startswith("CANCELLED")
    ok = A.repair_compute(*repair_recs(), GATES_OK)
    assert "0 of 30 poles out, PASS" in ok["H_repair"]["label"] and ok["frozen_reading"]["n_fit"] == 30
    bad = A.repair_compute(*repair_recs(wrong_err=0.001), GATES_OK)
    assert bad["H_repair"]["label"].startswith("CANCELLED") and "wrong-epsilon failing input did not exceed" in bad["H_repair"]["label"]



# ------------------------------------------------------------------------------------------ A24 (Arm 0 gate fixes)
def test_g_proj_amended_overlap():
    """A24: a list matches at >= 9 of 10 strings (order ignored); order swaps fail the frozen exact reading and pass the
    amended one; 8 of 10 fails; the numeric check is primary; the neighbouring neuron's column fails (overlap ~0)."""
    poles = [f"L03N{k}+" for k in range(100, 200)]
    toks = {p: [f" w{k}_{j}" for j in range(12)] for k, p in enumerate(poles)}
    vocab = {p: {"promoted": [[t, 10.0 - j * 0.1] for j, t in enumerate(toks[p][:10])]} for p in poles}

    def proj(order):
        return {p: {"w_down_norm": 1.0, "top_full": [{"str": toks[p][j], "logit": 10.0 - j * 0.1} for j in order(p)]} for p in poles}
    same = A.g_proj(proj(lambda p: range(10)), vocab)
    assert same["pass"] and same["frozen"]["pass"] and same["failing_input"]["fails"] and same["failing_input"]["median_overlap"] == 0
    swap = A.g_proj(proj(lambda p: [1, 0] + list(range(2, 10)) if p in poles[:10] else range(10)), vocab)
    assert swap["pass"] and swap["share_top10_overlap"] == 1.0 and swap["frozen"]["share_top10_equal"] == 0.9 and not swap["frozen"]["pass"]
    edge = A.g_proj(proj(lambda p: list(range(9)) + [10]), vocab)                            # the 10th/11th boundary swapped
    assert edge["overlap_histogram"] == {"9": 100} and edge["share_top10_overlap"] == 1.0
    two = A.g_proj(proj(lambda p: list(range(8)) + [10, 11] if p == poles[0] else range(10)), vocab)
    assert two["share_top10_overlap"] == 0.99 and two["pass"]
    three = A.g_proj(proj(lambda p: list(range(8)) + [10, 11] if p in poles[:2] else range(10)), vocab)
    assert three["share_top10_overlap"] == 0.98 and not three["pass"]
    off = {p: {**v, "top_full": [{**x, "logit": x["logit"] * 1.01} for x in v["top_full"]]} for p, v in proj(lambda p: range(10)).items()}
    assert not A.g_proj(off, vocab)["pass"] and not A.g_proj(off, vocab)["numeric_pass"]    # numeric check primary
    assert same["failing_input"]["rule"].startswith("bank made before A24")
    nb = {p: {**v, "neighbour": {"neuron": 0, "top_full": [f" n{j}" for j in range(10)]}} for p, v in proj(lambda p: range(10)).items()}
    lit = A.g_proj(nb, vocab)
    assert lit["failing_input"]["rule"].startswith("the banked list against our top 10 of the neighbouring") and lit["failing_input"]["fails"]
    leak = {p: {**v, "neighbour": {"neuron": 0, "top_full": toks[p][:10] if p in poles[:2] else [f" n{j}" for j in range(10)]}}
            for p, v in nb.items()}
    assert not A.g_proj(leak, vocab)["failing_input"]["fails"]                              # 2% of poles at 9-of-10: too loose
    with pytest.raises(AssertionError, match="neighbour column"):
        A.g_proj({**proj(lambda p: range(10)), poles[0]: nb[poles[0]]}, vocab)


def test_known_failing_input_zeroes_early_layers(m32):
    """A24: MlpZeroLayers zeroes the MLP output of layers 0 .. last at positions >= exclude_first and nowhere else."""
    tower = text_tower(m32)
    ids = ids_batch(T=24)
    outs = {}
    hs = [tower.layers[l].mlp.down_proj.register_forward_hook(lambda m, a, o, l=l: outs.__setitem__(l, o.clone()))
          for l in range(len(tower.layers))]
    with R.MlpZeroLayers(m32, 0, exclude_first=5) as z:
        m32(input_ids=ids, use_cache=False)
    assert z.calls == 1 and float(outs[0][0, 5:].abs().max()) == 0.0 and float(outs[0][0, :5].abs().max()) > 0
    assert float(outs[1][0, 5:].abs().max()) > 0                                             # layer 1 untouched at last = 0
    with R.MlpZeroLayers(m32, 1, exclude_first=0):
        m32(input_ids=ids, use_cache=False)
    for h in hs:
        h.remove()
    assert all(float(outs[l].abs().max()) == 0.0 for l in (0, 1))
    assert R.known_zero_last(m32) == len(tower.layers) // 4



def test_dose_stamp_on_arm1_arm2_labels(tmp_path):
    """A24 (3) and §13 reading 2: a model whose sweep G-coh failed gets its stamp and running alpha_c beside every Arm 1
    and Arm 2 label; a model whose G-coh passed gets nothing."""
    (tmp_path / "dose_scale_G4.json").write_text(json.dumps({"stamp": "coherence gate not shown to work", "alpha_c": 32,
                                                             "alpha_c_frozen": 64, "alpha_c_fallback": {"pc_alpha": 32}}))
    (tmp_path / "dose_scale_Q4B.json").write_text(json.dumps({"stamp": None, "alpha_c": 64, "alpha_c_frozen": 64, "alpha_c_fallback": None}))
    v = {"targets": {"T": {"label": "SWINGS, x", "S": {}}}, "rows": {"H_suff": {"label": "CANCELLED (y)", "label_if_not_cancelled": "NOT SHOWN"}}}
    A.stamp_labels(v, A.dose_stamp(tmp_path, "G4"))
    tail = " [exploratory: dose scale not validated; coherence gate not shown to work; running alpha_c 32 (A24), frozen alpha_c 64 (A27)]"
    assert v["targets"]["T"]["label"] == "SWINGS, x" + tail and v["rows"]["H_suff"]["label_if_not_cancelled"].endswith(tail)
    assert A.dose_stamp(tmp_path, "Q4B") == ""


# ------------------------------------------------------------------------------------------ A25 (room check plant)
def test_a25_bernoulli_plant_degenerate_null():
    """A25: with every shuffled answer "no" (p_sh = 0) the frozen constant plant cannot fail at n = 5, while the
    Bernoulli plant reads R-pass well below 0.80 at n = 5 and passes at n = 150; the +0.0 plant fires at most 5% at
    n = 5 and stays below the power line at full n; the frozen reading is printed beside in the room stamp."""
    recs = [[0.0, 0.0, 0.0]] * 150
    rm = R.room("H_write", [0.0] * 150, 150, 0.15, 0.0, plant=recs, **FAST)
    assert rm["r_pass"] >= 0.8 and rm["failing_input_n5"]["r_pass"] < 0.2 and rm["failing_input_n5"]["fails"]
    z = rm["failing_input_zero_plant"]
    assert z["r_pass_n5"] <= 0.05 and z["r_pass_full_n"] < 0.8 and z["fails"] and rm["readable"] and not rm["cancelled"]
    fz = rm["frozen_constant_plant"]
    assert fz["failing_input_n5"]["r_pass"] == 1.0 and not fz["failing_input_n5"]["fails"]
    assert "frozen constant plant: R-pass 1.00, n = 5 1.00 (cannot fail)" in R.room_stamp(rm)
    frozen = R.room("H_write", [0.0] * 150, 150, 0.15, 0.0, **FAST)                      # the frozen check, for contrast
    assert "room check cannot fail" in frozen["stamps"] and not frozen["readable"]
    zero = R.room("H_write", [0.0] * 150, 150, 0.0, 0.0, plant=recs, **FAST)              # a +0.0 plant has no power
    assert zero["r_pass"] < 0.8 and "underpowered for a direction" in zero["stamps"]
    loose = R.room("H_write", [0.0] * 150, 150, 1.0, 0.0, plant=recs, **FAST)            # p_sh + E (1 - p_sh) = 1: constant
    assert not loose["failing_input_n5"]["fails"] and "room check cannot fail" in loose["stamps"] and not loose["readable"]


def test_a25_plant_per_rule():
    """A25 effects per row (H_write 0.15, H_depth 0.20 on tercile 2, H_ONE 0.15 on the ONE side, B1 0.10 on the
    with-vocabulary side); the unplanted side is Bernoulli(p_sh); shuffled answers stay as judged."""
    rng = np.random.default_rng(0)
    p = 0.3
    recs = [[1.0, 0.0, p]] * 4000
    v = R.planted_values("H_write", recs, 4000, 0.15, rng)
    assert np.mean(v) == pytest.approx(p + 0.15 * (1 - p) - 0.5, abs=0.03)              # shuffles (1, 0) kept: mean 0.5
    v = R.planted_values("B1", recs, 4000, 0.10, rng)
    assert np.mean(v) == pytest.approx(0.10 * (1 - p), abs=0.03)
    one = R.planted_values("H_ONE", [[0.0, 0.0, 1.0, 1.0, p]] * 4000, 4000, 0.15, rng)
    assert np.mean(one) == pytest.approx(0.15 * (1 - p) + 1.0, abs=0.03)
    x, y = R.planted_values("H_depth", ([[0.0, 0.0, p]] * 4000, [[0.0, 0.0, p]] * 3000), (4000, 3000), 0.20, rng)
    assert len(x) == 4000 and len(y) == 3000 and np.mean(x) - np.mean(y) == pytest.approx(0.20 * (1 - p), abs=0.03)
    with pytest.raises(AssertionError, match="no Bernoulli plant"):
        R.room_draws("H_suff", [0.0] * 10, 10, 0.15, plant=recs)
    for rule, null, n, e, pl in (("H_depth", ([0.0] * 60, [0.0] * 60), (60, 60), 0.20, ([[0.0, 0.0, 0.0]] * 60,) * 2),
                                 ("H_ONE", [0.0] * 80, 80, 0.15, [[0.0, 0.0, 0.0, 0.0, 0.0]] * 80),
                                 ("B1", [0.0] * 300, 300, 0.10, [[0.0, 0.0, 0.0]] * 300)):
        rm = R.room(rule, null, n, e, 0.0, plant=pl, **FAST)
        assert rm["failing_input_n5"]["fails"] and rm["failing_input_zero_plant"]["fails"], (rule, rm)


# ------------------------------------------------------------------------------------------ A26 (G-known windows)
def test_known_on_arm0_windows(tmp_path):
    """A26: an Arm 1 stage whose plan carries 3 of the 6 known contexts reads G-known on the Arm 0 known block and
    reproduces the Arm 0 readings bit for bit on the same windows; the truncated reading (its own 3 contexts, windows
    cut at their last context) reads shorter windows and is printed beside, not gating; a stage without the Arm 0
    block, or with another pole's, is refused."""
    a0 = D.build("qwen3", tmp_path / "a0", "arm0")
    a0.measure_rms()
    k0 = a0.g_known()
    a1 = D.build("qwen3", tmp_path / "a1", "arm1")
    a1.measure_rms()
    k1 = a1.g_known()
    assert len(a1.plan["known"]["contexts"]) == D.N_KNOWN_STAGE < len(a1.known["contexts"]) == len(a0.plan["known"]["contexts"])
    assert k1["ours"] == k0["ours"] and k1["windows"] == k0["windows"] and k1["a"] == k0["a"] and k1["pass"] == k0["pass"]
    assert k1["failing_input"]["shift"] == k0["failing_input"]["shift"]
    t = k1["truncated_windows_reading"]
    full = dict(map(tuple, k0["windows"]))
    assert t["reported"] and any(n < full[w] for w, n in t["windows"]) and all(n <= full[w] for w, n in t["windows"])
    assert t["a"]["n_contexts"] == D.N_KNOWN_STAGE and "truncated_windows_reading" not in k0
    plan1 = json.loads((tmp_path / "a1" / "inputs" / "arm1.json").read_text())
    kw = dict(stage="arm1", model=a1.model, tok=a1.tok, tokens=a1.tokens, plan_sha256="x", meta={"model_key": "Q4B"}, rms_banked=a1.rms_banked)
    with pytest.raises(AssertionError, match="--known-plan"):
        J.Job(tmp_path / "x", plan=plan1, **kw)
    with pytest.raises(AssertionError, match="another pole"):
        J.Job(tmp_path / "y", plan=plan1, known_arm0={**a0.plan["known"], "neuron": a0.plan["known"]["neuron"] + 1}, **kw)


# ------------------------------------------------------------------------------------------ A27 (P8 paths)
def test_a27_arm2_without_coherence_filter():
    """A27 (1): with G-coh failed, the A2 build shows every sample (band None), and unblind2 stamps every label "coherence
    gate not shown to work" instead of cancelling, with the frozen coherent-only reading (CANCELLED) beside; with G-coh
    passed nothing changes."""
    roles, _, _, _, _ = arm2_world()
    p0 = roles["arm2"][0]["pole"]
    labels = {p: f"label {p}" for p in roles["poles"]}
    plan = {"doses": [2.0, 4.0], "primary_dose": 4.0, "neutral_prompts": ["a", "b"], "poles": [{"pole": e["pole"]} for e in roles["arm2"]]}
    samples = [{"condition": "steer", "pole": p0, "alpha": 4.0, "prompt_i": 0, "k": k, "completion": f"s{k}", "n_new_tokens": 20,
                "nll_clean_mean": 2.0 if k < 3 else 9.0} for k in range(10)]
    jp = JG.load_prompts(PLAN_DIR)
    shown = lambda band: {k["pole"]: k["n_texts_shown"] for k in  # noqa: E731
                          {b: k for b, r, k in JG.build2_compute("A2", "Q4B", roles, jp, plan, samples, band, labels)[0]}["a2-fc3-Q4B"]
                          if k["task"] == "fc3_steer"}
    assert shown(BAND)[p0] == 3 and shown(None)[p0] == 10                                       # filter off: all 10 samples
    roles2, fc3, guess, thr, smp = arm2_world()
    ok = A.unblind2_compute("Q4B", roles2, thr, fc3, guess, GATES_OK, 4.0, smp)
    assert "coherence gate not shown to work" not in ok["rows"]["H_suff"]["label"] and "frozen_coherent_only" not in ok
    bad_thr = {**thr, "g_coh": {**thr["g_coh"], "pass": False}}
    v = A.unblind2_compute("Q4B", roles2, bad_thr, fc3, guess, GATES_OK, 4.0, smp)
    assert all(r["label"].endswith("[coherence gate not shown to work]") and not r["label"].startswith("CANCELLED")
               for r in v["rows"].values())
    assert A.head(v["rows"]["H_suff"]["label"]) == A.head(ok["rows"]["H_suff"]["label"]) and v["coherence_filter"] is False
    assert v["frozen_coherent_only"]["rows"]["H_suff"]["label"] == "CANCELLED (coherence gate not shown to work)"


def test_a27_study2_on_q4b_alone():
    """A27 (2): models whose dose scale is the A24 fallback keep their printed rows but leave the study verdicts; H_suff is
    decided on Q4B alone."""
    gc_ok = {"passing_inputs": {"natural_test": {"pass": True}, "alpha0": {"pass": True}, "label_prompted": {"pass": False}}}
    row = lambda lab, gc=gc_ok: {"rows": {"H_suff": {"label": lab}, "H_depth": {"label": "NOT SHOWN, x"}}, "g_coh": gc}  # noqa: E731
    vs = {"Q4B": row("SUPPORTED, interval above 1/3 [R-pass 0.90, R-equiv 0.60]"), "G4": row("REFUTED, y [dose scale not validated]"),
          "O7": row("REFUTED, z [dose scale not validated]")}
    ds = {"Q4B": {"alpha_c_fallback": None}, "G4": {"alpha_c_fallback": {"pc_alpha": 32}}, "O7": {"alpha_c_fallback": {"pc_alpha": 32}}}
    out = A.study2_compute(vs, ds)
    assert out["H_suff"] == "SUPPORTED (decided on Q4B alone, A27)" and out["counted"] == ["Q4B"]
    assert sorted(out["excluded"]) == ["G4", "O7"] and out["excluded_rows"]["G4"]["H_suff"].startswith("REFUTED")
    assert A.study2_compute({**vs, "Q4B": row("CANCELLED (x)")}, ds)["H_suff"] == "MIXED (0 counted models)"
    assert A.study2_compute(vs, {m: {"alpha_c_fallback": None} for m in vs})["H_suff"] == "MIXED (3 counted models)"
    nat_bad = {"passing_inputs": {**gc_ok["passing_inputs"], "natural_test": {"pass": False}}}       # A27 (4)
    assert A.study2_compute({**vs, "Q4B": row(vs["Q4B"]["rows"]["H_suff"]["label"], nat_bad)}, ds)["H_suff"].startswith("NO HEADLINE")


def test_a27_unblind1_exploratory_curves():
    """A27 (3): with G-coh failed, unblind1's coherent-only labels read CANCELLED and the all-sample curves print with an
    exploratory stamp; with G-coh passed there are no all-sample curves and the label is not cancelled."""
    roles, plan, sets, cal, inp = arm1_world()
    thr = A.freeze1_compute("Q4B", roles, plan, sets, cal, inp, None, **ROOM1)
    ok = A.unblind1_compute("Q4B", roles, plan, thr, sets, GATES_OK, [])["targets"]["L11N1+"]
    assert not ok["label"].startswith("CANCELLED") and "curves_all_samples" not in ok
    bad = {**thr, "g_coh": {**thr["g_coh"], "pass": False}}
    t = A.unblind1_compute("Q4B", roles, plan, bad, sets, GATES_OK, [])["targets"]["L11N1+"]
    assert t["label"] == "CANCELLED (coherence gate not shown to work)" and t["label_if_not_cancelled"]
    cs = t["curves_all_samples"]
    assert cs["stamp"].startswith("exploratory") and cs["curves"]["L11N1+"]["2.0"]["n"] == 200
    assert cs["curves"]["L11N1+"]["2.0"]["R"] == pytest.approx(0.9)


def test_a27_dose_stamp_text(tmp_path):
    (tmp_path / "dose_scale_G4.json").write_text(json.dumps({"stamp": "coherence gate not shown to work", "alpha_c": 32,
                                                             "alpha_c_frozen": 64, "alpha_c_fallback": {"pc_alpha": 32}}))
    assert A.dose_stamp(tmp_path, "G4").startswith(" [exploratory: dose scale not validated; coherence gate not shown to work;")


# ------------------------------------------------------------------------------------------ A28 (judge limit $50)
def test_a28_o7_arm2_projection(tmp_path):
    """A28: limit 50 USD, stop 48. The O7 A2 step at 22.50 USD spent plus a projected 9.55 USD now starts; a planted
    26 USD step on the same spend (48.50 USD) is refused."""
    jp = json.loads((PLAN_DIR / "judge_prompts.json").read_text())
    bud = jp["budget"]
    assert (bud["limit_usd"], bud["stop_usd"]) == (50.0, 48.0)
    jd = tmp_path / "judge"
    (jd / "keys").mkdir(parents=True)
    keys = [{"id": f"judge:j0-Q4B:{i:06d}", "task": "fc3" if i % 5 == 4 else "yn_true"} for i in range(140)]
    (jd / "keys" / "j0-Q4B.jsonl").write_text("".join(json.dumps(k) + "\n" for k in keys))
    use = lambda b, n, pt, ct: L.append_jsonl(jd / "responses" / f"{b}.usage.jsonl", [  # noqa: E731
        {"id": f"judge:{b}:{i:06d}", "prompt_tokens": pt, "completion_tokens": ct} for i in range(n)])
    use("j0-Q4B", 140, 350, 100)
    use("j2-Q4B", 120, 2000, 100)                                                   # Arm 2 unit: J2's mean, 0.005 USD
    other = (140 * (350 * 2 + 100 * 10) + 120 * (2000 * 2 + 100 * 10)) / 1e6
    L.append_jsonl(jd / "responses" / "a0-yn-O7.usage.jsonl", [{"id": "judge:a0-yn-O7:000000",
                                                                "prompt_tokens": round((22.50 - other) * 1e6 / 2), "completion_tokens": 0}])
    ok = JG.projection("A2", jd, bud, 1910)                                         # 1,910 x 0.005 = 9.55 USD
    assert ok["spent_usd"] == pytest.approx(22.50, abs=1e-6) and ok["step_usd"] == pytest.approx(9.55) and not ok["refuse"]
    bad = JG.projection("A2", jd, bud, 5200)                                        # 26 USD: 22.50 + 26 = 48.50 > 48
    assert bad["step_usd"] == pytest.approx(26.0) and bad["refuse"]


# ------------------------------------------------------------------------------------------ review additions (2026-10-26)
def test_literal_split_and_repetition():
    """literal_split: an item is literal when its re-explained label names one of its own top-20 promoted tokens; D_w
    and the Arm 2 paired gain are computed per group; the repetition metric is the distinct-bigram ratio (< 0.5)."""
    assert A.distinct_bigram_ratio("a b a b a b") == pytest.approx(0.4) and A.distinct_bigram_ratio("the cat sat on the mat") == 1.0
    assert A.distinct_bigram_ratio("ab") == 0.0
    one = [pid(1, k, 1) for k in range(40)]
    roles = {"one": one, "poles": {p: {"class": "ONE"} for p in one},
             "arm2": [{"pole": p, "role": "ONE"} for p in one]}
    proj = {p: {"top": [{"str": " tables" if k < 10 else f" zz{k}"}] + [{"str": f" t{j}"} for j in range(19)]} for k, p in enumerate(one)}
    rx = {p: {"explanation": "Fires on tables in prose" if k < 10 else "Fires on dates"} for k, p in enumerate(one)}
    yn = []
    for k, p in enumerate(one):
        for task, ans in (("yn_true", "yes" if k < 10 or k % 10 == 0 else "no"), ("yn_shuf1", "no"), ("yn_shuf2", "no"), ("yn_fixed", "no")):
            yn.append(jrow(len(yn), task, p, ans))
    fc3 = []
    for k, p in enumerate(one):
        for i in (0, 1):
            fc3.append(jrow(len(fc3), "fc3_alpha0", p, "A", correct=False, alpha=0.0, prompt_i=i))
            fc3.append(jrow(len(fc3), "fc3_steer", p, "A", correct=k < 10, alpha=32.0, prompt_i=i))
    samples = [{"condition": "steer", "pole": one[0], "alpha": 32.0, "prompt_i": 0, "k": j, "completion": "a b a b a b a b",
                "nll_clean_mean": 2.0, "n_new_tokens": 20} for j in range(4)]
    samples += [{"condition": "steer", "pole": None, "alpha": 0.0, "prompt_i": 0, "k": j, "completion": "the cat sat on the mat",
                 "nll_clean_mean": 9.0, "n_new_tokens": 20} for j in range(4)]
    out = A.literal_split_compute("Q4B", roles, SUB, yn, proj, rx, fc3, 32.0, samples, BAND)
    assert out["arm0"]["literal"]["n"] == 10 and out["arm0"]["literal"]["D_w"]["est"] == 1.0
    assert out["arm0"]["non_literal"]["n"] == 30 and out["arm0"]["non_literal"]["D_w"]["est"] == pytest.approx(0.1)
    assert out["arm2"]["literal"]["paired_gain"]["est"] == 1.0 and out["arm2"]["non_literal"]["paired_gain"]["est"] == 0.0
    assert out["arm2"]["literal"]["paired_gain_two_way"]["est"] == 1.0
    assert out["arm2"]["p_lit"]["reading"] == "in sample (P-lit was built from these data), not a test"    # review C3: Q4B, G4
    assert A.literal_split_compute("O7", roles, SUB, yn, proj, rx, fc3, 32.0)["arm2"]["p_lit"]["reading"] == "P-lit confirmed"
    hi = [r if r["task"] != "fc3_steer" else {**r, "correct": True} for r in fc3]       # every pole gains 1.0: refuted
    assert A.literal_split_compute("O7", roles, SUB, yn, proj, rx, hi, 32.0)["arm2"]["p_lit"]["reading"] == "P-lit refuted"
    rep = out["repetition"]["by_dose"]
    assert rep["32.0"]["share_cells_repetitive"] == 1.0 and rep["0.0"]["share_cells_repetitive"] == 0.0
    assert rep["0.0"]["band_collapse_share"] == 1.0 and rep["32.0"]["band_collapse_share"] == 0.0


def missed_res(preds):
    """Planted results for missed_full: every scorer has its inputs."""
    rate = lambda e: {"est": e, "lo": e - 0.05, "hi": e + 0.05, "n": 100}  # noqa: E731
    lab = lambda h: {"label": f"{h}, x"}  # noqa: E731
    v2q = {"g_coh": {"pass": False}, "rows": {"H_suff": {"o_dp": rate(0.531)}, "H_pred_agree": lab("NOT SHOWN"), "H_pred_conf": lab("NOT SHOWN")}}
    roles = {"Q4B": {"one": ["P1", "P2"], "arm2": [{"pole": "P1", "role": "ONE"}, {"pole": "P2", "role": "ONE"}, {"pole": "U1", "role": "UNK"}]}}
    return {"s0": {"frozen_rule": {"H_write": "MIXED (1 counted models)", "H_depth": "MIXED (1 counted models)",
                                   "B1_pooled": {"label": "NOT SHOWN, x", "value": rate(0.02), "counted": ["Q4B"]},
                                   "H_ONE_pooled": {"label": "NOT SHOWN, y", "value": rate(0.02), "counted": ["Q4B"]}},
                   "H_write": "H_WRITE", "H_depth": "MIXED (3 counted models)", "B1_pooled": {"label": "EQUIVALENT, x", "L": rate(0.013)},
                   "H_ONE_pooled": {"label": "NOT SHOWN, z", "d": rate(0.05)}},
            "s2": {"frozen_rule": {"H_suff": "CANCELLED (P8: coherence gate not shown to work on every model)",
                                   "H_suff_two_model_rule_on_Q4B": "MIXED (1 counted models)",
                                   "H_depth": "CANCELLED (P8: coherence gate not shown to work on every model)"},
                   "amended_exploratory": {"H_suff": "SUPPORTED (decided on Q4B alone, A27)", "H_depth": "NOT SHOWN (decided on Q4B alone, A27)"}},
            "v0": {"Q4B": {"A": rate(0.18), "Sh": rate(0.005), "Fx": rate(0.02)}}, "v2": {"Q4B": v2q},
            "t0": {"Q4B": {"g_judge0": {"pass": True}}}, "t2": {"Q4B": {"g_judge2": {"pass": True}, "o_alpha0": {"P1": 0.3, "P2": 0.4, "U1": 0.9}}},
            "roles": roles, "rx_class": {"Q4B": {"P1": "ONE", "P2": "ONE"}},
            "repair": {"Q4B": {"n_qualifying": 16, "n_measured": 156, "frozen_reading": {"n_qualifying": 2}}},
            "repair_pooled": {"H_repair": {"label": "CANCELLED (x)"}, "H_repair_ONE": {"label": "CANCELLED (y)"}},
            "gates": [("arm0_o7/1", {"known": False, "pc": True}), ("arm0_q4b/1", {"known": True})],
            "rows56": [{"pred_id": "alpha_c >= 16 in every model", "prediction": "SPEC §5.6 summary: alpha_c >= 16 (Q4B)"},
                       {"pred_id": "Liu", "prediction": "SPEC §5.3 / §11 held-out alpha_c from Liu 2026 (Q4B)"},
                       {"pred_id": "swing", "prediction": "SPEC §5.6 summary: at most 2 of 7 targets SWING"}]}


def test_missed_full_list():
    """Review B2: every row of the scored PREDICTIONS table is a row (or a §5.6 row) with a status in {landed, missed,
    not scorable, not readable} under each rule; totals count predictions; an unmapped row or a bound missing from the
    predicted text is refused."""
    preds = A.prediction_rows((pathlib.Path(__file__).resolve().parents[1] / "studies" / "neuronrw" / "JOURNAL.md").read_text())
    assert len(preds) == 21 and preds["H_suff, study label"]["predicted"].startswith("NOT SHOWN")
    rows = {r["pred_id"]: r for r in A.missed_full(preds, missed_res(preds))}
    assert len(rows) == 21 - 3                                       # alpha_c guess, Liu and the swing count sit in §5.6 rows
    assert all(r["status_frozen"] in A.STATUSES and r["status_amended"] in A.STATUSES for r in rows.values())
    hw = rows["H_write (re-explained labels), study label"]
    assert (hw["status_frozen"], hw["status_amended"]) == ("missed", "landed")
    for k in ("H_pred_agree, study label", "H_pred_conf, study label", "H_depth (Arm 2), study label", "H_suff, study label"):
        assert rows[k]["status_frozen"] == "not scorable"
    for k in ("H_repair, pooled", "H_repair_ONE, pooled", "fc3 accuracy, ONE, every model"):
        assert rows[k]["status_frozen"] == rows[k]["status_amended"] == "not scorable"
    assert rows["H_ONE, pooled"]["status_frozen"] == "landed" and rows["B1 leak, pooled (A16 definition)"]["status_frozen"] == "missed"
    assert next(r for k, r in rows.items() if k.startswith("α = 0"))["observed_frozen"] == "Q4B 0.350"
    t = A.tally([{"pred_id": "a", "s": "landed"}, {"pred_id": "a", "s": "missed"}, {"pred_id": "b", "s": "not scorable"}], "s")
    assert t == {"landed": 0, "missed": 1, "not scorable": 1, "not readable": 0, "predictions": 2}
    with pytest.raises(AssertionError, match="has no scorer"):
        A.missed_full({**preds, "a new prediction": {"predicted": "x", "probability": "y"}}, missed_res(preds))
    with pytest.raises(AssertionError, match="bounds"):
        A.missed_full({**preds, "H_suff, study label": {"predicted": "SUPPORTED", "probability": "x"}}, missed_res(preds))


def test_frozen_study_readings(tmp_path):
    """Review E2: study0 prints the frozen-rule verdict first (G4 CANCELLED by the exact-order G-proj, O7 by the layer-0
    G-known failing input, Q4B H_WRITE NOT READABLE under the constant-plant room check) and study2 prints H_suff
    CANCELLED under P8 with the two-model rule, then the amended readings marked exploratory, with the Q4B coherence
    stamp and frozen coherent-only reading beside."""
    room_cf = {"frozen_constant_plant": {"failing_input_n5": {"fails": False}}}
    v = lambda fz: {"g_proj": {"frozen": {"share_top10_equal": fz, "pass": fz >= 0.99}}, "model_reasons": [],  # noqa: E731
                    "pair_values_B1": [0.0, 1.0], "null_values_B1": [0.0, 0.0], "pair_values_H_ONE": [0.0, 1.0], "null_values_H_ONE": [0.0, 0.0],
                    "rows": {"H_write": {"label": "H_WRITE, interval above margin", "room": room_cf},
                             "H_depth": {"label": "NOT SHOWN, x", "room": room_cf}}}
    vs = {"Q4B": v(0.998), "G4": v(0.880), "O7": v(1.0)}
    known = {"Q4B": {"shift": 3.37, "min_shift_nats": 0.5}, "G4": {"shift": 1.13, "min_shift_nats": 0.5, "layer0_only": None},
             "O7": {"shift": 2.32, "min_shift_nats": 0.5, "layer0_only": {"shift": 0.114}}}
    fr = A.study0_frozen(vs, known, **FAST)
    assert fr["labels"]["G4"]["H_write"].startswith("CANCELLED (frozen G-proj: exact-order share 0.880")
    assert fr["labels"]["O7"]["H_write"].startswith("CANCELLED (frozen G-known failing input (layer 0 only) shifts 0.114")
    assert fr["labels"]["Q4B"]["H_write"].startswith("H_WRITE NOT READABLE") and fr["H_write"] == "MIXED (1 counted models)"
    gc = lambda ok: {"pass": ok, "passing_inputs": {"natural_test": {"pass": True}, "alpha0": {"pass": True}}}  # noqa: E731
    lab = "SUPPORTED, interval above chance 1/3 [coherence gate not shown to work]"
    v2 = {"model_key": "Q4B", "g_coh": gc(False), "rows": {"H_suff": {"label": lab, "o_dp": {"est": 0.531, "lo": 0.425, "hi": 0.637}},
                                                           "H_depth": {"label": "NOT SHOWN, y"}},
          "frozen_coherent_only": {"rows": {"H_suff": {"label": "CANCELLED (coherence gate not shown to work)",
                                                       "o_dp": {"est": 0.487, "lo": 0.38, "hi": 0.6}, "paired_minus_alpha0": {"est": 0.14}}}}}
    (tmp_path / "verdict_arm2_Q4B.json").write_text(json.dumps(v2))
    (tmp_path / "dose_scale_Q4B.json").write_text(json.dumps({"alpha_c_fallback": None}))
    A.main(["study2", "--results-dir", str(tmp_path), "--plan-dir", str(tmp_path)])
    st = json.loads((tmp_path / "study_arm2.json").read_text())
    assert list(st)[:3] == ["frozen_rule", "amended_exploratory", "Q4B_H_suff"]
    cancelled = "CANCELLED (P8: coherence gate not shown to work on every model)"
    assert st["frozen_rule"]["H_suff"] == cancelled and st["frozen_rule"]["H_suff_two_model_rule_on_Q4B"] == "MIXED (1 counted models)"
    assert st["H_suff"].startswith(f"frozen: {cancelled}") and "amended, exploratory: SUPPORTED" in st["H_suff"]
    assert st["H_depth"].startswith(f"frozen: {cancelled}; amended, exploratory:")                      # review C8
    assert st["Q4B_H_suff"]["frozen_coherent_only"]["o_dp"]["est"] == 0.487 and "coherence gate not shown to work" in st["Q4B_H_suff"]["label"]
    grid = (tmp_path / "grid.md").read_text().split("\n")
    i_f = next(i for i, x in enumerate(grid) if "H_suff (frozen rule)" in x)
    i_a = next(i for i, x in enumerate(grid) if "H_suff (amended, exploratory)" in x)
    assert i_f < i_a and any("frozen coherent-only: CANCELLED" in x for x in grid)


def test_a28_closeout_readings():
    """A28 (3): a Liu row of a model whose sweep G-coh failed reads "not decidable with this coherence instrument";
    unblind0 prints the frozen exact-order G-proj reading beside every label of that model; study0's frozen block shows
    the room-check-only and the G-proj/G-known-only readings."""
    rows = A.liu_not_decidable([{"prediction": "SPEC §5.3 / §11 held-out alpha_c from Liu 2026 (G4)", "observed_frozen": "64",
                                 "observed_amended": "64", "missed_frozen": True, "missed_amended": True},
                                {"prediction": "SPEC §5.3 / §11 held-out alpha_c from Liu 2026 (Q4B)", "observed_frozen": "64",
                                 "observed_amended": "64", "missed_frozen": False, "missed_amended": False}],
                               {"G4": {"stamp": "coherence gate not shown to work"}, "Q4B": {"stamp": None}})
    assert rows[0]["missed_amended"] is None and rows[0]["why"] == "not decidable with this coherence instrument"
    assert rows[0]["observed_frozen"].endswith("[collapse instrument failed G-coh on G4]") and rows[1]["missed_amended"] is False
    roles, yn, voc, orig, fc3, retest, pc, proj, rx, rxv = arm0_world()
    thr = freeze0_of(roles, yn, voc, fc3, retest, pc)
    g0 = {"g_proj": {**G0["g_proj"], "frozen": {"share_top10_equal": 0.880, "pass": False}}}
    v = A.unblind0_compute("G4", roles, thr, g0, yn, voc, orig, fc3, GATES_OK, proj, rx, rxv, SUB, **FAST)
    assert all("[frozen G-proj reading: exact-order share 0.880 < 0.99, CANCELLED under the frozen rule]" in r["label"]
               for r in v["rows"].values())
    room_cf = {"frozen_constant_plant": {"failing_input_n5": {"fails": False}}}
    vv = lambda fz: {"g_proj": {"frozen": {"share_top10_equal": fz, "pass": fz >= 0.99}}, "model_reasons": [],  # noqa: E731
                     "pair_values_B1": [0.0, 1.0], "null_values_B1": [0.0, 0.0], "pair_values_H_ONE": [0.0, 1.0], "null_values_H_ONE": [0.0, 0.0],
                     "rows": {k: {"label": lab, "room": room_cf} for k, lab in (("H_write", "H_WRITE, x"), ("H_depth", "NOT SHOWN, y"))}}
    fr = A.study0_frozen({"Q4B": vv(1.0), "G4": vv(0.88)}, {m: {"shift": 3.0, "min_shift_nats": 0.5} for m in ("Q4B", "G4")}, **FAST)
    assert all(x.startswith("H_WRITE NOT READABLE (frozen constant-plant room check cannot fail)")
               for x in fr["H_write_room_check_only"]["labels"].values())
    assert fr["H_write_frozen_g_proj_g_known_only"]["study"] == "MIXED (1 counted models)"


def test_review_second_pass(tmp_path):
    """B1: the frozen pooled H_ONE and B1 rows pool only the models the frozen rules count. C10: unblind2 resamples the
    judged alpha = 0 prompts only (no replicate is dropped). C8: grid regenerates every row from the results files,
    the study H_depth Arm 2 row with its frozen reading, and refuses to overwrite."""
    room_cf = {"frozen_constant_plant": {"failing_input_n5": {"fails": False}}}
    v = lambda fz, b1, h1: {"g_proj": {"frozen": {"share_top10_equal": fz, "pass": fz >= 0.99}}, "model_reasons": [],  # noqa: E731
                            "rows": {k: {"label": "NOT SHOWN, x", "room": room_cf} for k in ("H_write", "H_depth")},
                            "pair_values_B1": b1, "null_values_B1": [0.0] * len(b1), "pair_values_H_ONE": h1,
                            "null_values_H_ONE": [0.0] * len(h1)}
    vs = {"Q4B": v(1.0, [0.0, 0.0, 1.0, 0.0] * 5, [1.0, 0.0] * 5), "G4": v(0.88, [1.0] * 20, [1.0] * 10),
          "O7": v(1.0, [1.0] * 20, [1.0] * 10)}
    known = {"Q4B": {"shift": 3.0, "min_shift_nats": 0.5}, "G4": {"shift": 1.1, "min_shift_nats": 0.5},
             "O7": {"shift": 2.3, "min_shift_nats": 0.5, "layer0_only": {"shift": 0.11}}}
    fr = A.study0_frozen(vs, known, **FAST)
    assert fr["counted"] == ["Q4B"] and fr["B1_pooled"]["value"]["n"] == 20 and fr["B1_pooled"]["value"]["est"] == 0.25
    assert fr["H_ONE_pooled"]["value"]["n"] == 10 and fr["H_ONE_pooled"]["value"]["est"] == 0.5
    roles2, fc3, guess, thr, smp = arm2_world()
    two = [r for r in fc3 if not (r["task"] == "fc3_alpha0" and r["prompt_i"] >= 2)]     # A22: alpha = 0 judged on prompts 0, 1
    v2 = A.unblind2_compute("Q4B", roles2, thr, two, guess, GATES_OK, 4.0, smp)
    assert v2["rows"]["H_suff"]["paired_minus_alpha0"]["n_finite"] == R.N_BOOT
    (tmp_path / "verdict_arm2_Q4B.json").write_text(json.dumps({**v2, "model_key": "Q4B"}))
    st = {"frozen_rule": {"H_suff": "CANCELLED (P8)", "H_suff_two_model_rule_on_Q4B": "MIXED (1 counted models)", "H_depth": "CANCELLED (P8)"},
          "amended_exploratory": {"H_suff": "SUPPORTED (decided on Q4B alone, A27)", "H_depth": "NOT SHOWN (decided on Q4B alone, A27)"},
          "Q4B_H_suff": None, "counted": ["Q4B"]}
    (tmp_path / "study_arm2.json").write_text(json.dumps(st))
    A.main(["grid", "--results-dir", str(tmp_path), "--out", str(tmp_path / "grid_new.md")])
    g = (tmp_path / "grid_new.md").read_text()
    assert "| study | 2 | H_depth (frozen rule) | CANCELLED (P8) |" in g and "| Q4B | 2 | H_suff o(d_p) |" in g
    assert g.index("H_depth (frozen rule)") < g.index("H_depth (amended, exploratory)")
    with pytest.raises(AssertionError, match="refusing to overwrite"):
        A.main(["grid", "--results-dir", str(tmp_path), "--out", str(tmp_path / "grid_new.md")])


def test_g4_secondary_rows_carry_frozen_g_proj_stamp():
    """Review A7: every Arm 0 label of a model that fails the frozen exact-order G-proj, primary and secondary (the
    with-vocabulary and original-label yes-rate rows, literal overlap, by sign, by explainer, by tercile, ...), carries
    the frozen G-proj stamp; study0's room-check-only reading of that model carries it too; a passing model carries none."""
    def labels(o):
        if isinstance(o, dict):
            return [v for k, v in o.items() if k == "label"] + [x for k, v in o.items() if k != "label" for x in labels(v)]
        return [x for v in o for x in labels(v)] if isinstance(o, list) else []
    roles, yn, voc, orig, fc3, retest, pc, proj, rx, rxv = arm0_world()
    thr = freeze0_of(roles, yn, voc, fc3, retest, pc)
    stamp = "[frozen G-proj reading: exact-order share 0.880 < 0.99, CANCELLED under the frozen rule]"
    g4 = A.unblind0_compute("G4", roles, thr, {"g_proj": {**G0["g_proj"], "frozen": {"share_top10_equal": 0.880, "pass": False}}},
                            yn, voc, orig, fc3, GATES_OK, proj, rx, rxv, SUB, **FAST)
    sec = labels(g4["secondary"])
    assert len(sec) > 15 and all(stamp in x for x in sec + labels(g4["rows"]))
    assert stamp in g4["secondary"]["with_vocab_label_set"]["A"]["label"] and stamp in g4["secondary"]["original_label_set"]["A"]["label"]
    q = A.unblind0_compute("Q4B", roles, thr, {"g_proj": {**G0["g_proj"], "frozen": {"share_top10_equal": 0.998, "pass": True}}},
                           yn, voc, orig, fc3, GATES_OK, proj, rx, rxv, SUB, **FAST)
    assert not any("frozen G-proj" in x for x in labels(q["secondary"]) + labels(q["rows"]))
    room_cf = {"frozen_constant_plant": {"failing_input_n5": {"fails": False}}}
    vv = lambda fz: {"g_proj": {"frozen": {"share_top10_equal": fz, "pass": fz >= 0.99}}, "model_reasons": [],  # noqa: E731
                     "pair_values_B1": [0.0, 1.0], "null_values_B1": [0.0, 0.0], "pair_values_H_ONE": [0.0, 1.0], "null_values_H_ONE": [0.0, 0.0],
                     "rows": {k: {"label": lab, "room": room_cf} for k, lab in (("H_write", "H_WRITE, x"), ("H_depth", "NOT SHOWN, y"))}}
    fr = A.study0_frozen({"Q4B": vv(1.0), "G4": vv(0.88)}, {m: {"shift": 3.0, "min_shift_nats": 0.5} for m in ("Q4B", "G4")}, **FAST)
    assert fr["H_write_room_check_only"]["labels"]["G4"].endswith(stamp) and "frozen G-proj" not in fr["H_write_room_check_only"]["labels"]["Q4B"]


def test_missed_not_scorable_rule():
    """Review N1: a CANCELLED Arm 1 target makes its target row and its control row not scorable, and the count of
    SWINGS over cancelled labels is not scorable; a target that is not cancelled is scored as before."""
    v1 = {"Q4B": {"targets": {"L27N2924-": {"label": "CANCELLED (coherence gate not shown to work)", "S": {"L27N2924-": 0.12, "C1": -0.27},
                                            "control": "C1"},
                              "L11N5238+": {"label": "NO SWING, y", "S": {"L11N5238+": 0.0, "C2": 0.3}, "control": "C2"}}}}
    by = {r["prediction"]: r for r in A.missed_compute(v1, {})}
    assert by["SPEC §5.6 Q4B L27N2924-"]["missed"] is None and by["SPEC §5.6 Q4B L27N2924- control"]["missed"] is None
    assert by["SPEC §5.6 Q4B L27N2924-"]["why"] == "readout cancelled by a gate"
    assert by["SPEC §5.6 Q4B L11N5238+"]["missed"] is False and by["SPEC §5.6 Q4B L11N5238+ control"]["missed"] is True
    assert by["SPEC §5.6 summary: at most 2 of 7 targets SWING"]["missed"] is None and A.status(None) == "not scorable"
    v1["Q4B"]["targets"]["L27N2924-"]["label"] = "UNRESOLVED, z"
    assert A.missed_compute(v1, {})[-1]["missed"] is False                      # no cancelled label: the count is scored
