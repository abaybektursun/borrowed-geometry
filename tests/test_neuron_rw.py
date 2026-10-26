"""Offline gate for NEURONRW (infra/pg/neuron_rw_core.py, infra/aws_pg/jobs/neuron_rw.py, infra/pg/neuron_rw_analysis.py,
infra/pg/neuron_rw_judge.py) on tiny random models of the three architectures (no downloads, no weights).

Run: python -m pytest tests/test_neuron_rw.py -q
"""
import contextlib
import json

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


# ------------------------------------------------------------------------------------------ direct effect
def test_direct_effect_equals_brute_force(m32):
    """fp32 model. delta_r by brute force: replace the post-MLP block's output at position t by its value with
    a_i := 0 there and read the layer output change; direct NLLs by brute force: the model's own forward with the
    final-norm output replaced (frozen scale) or its input shifted (renormalized) at t."""
    ids, layer, neuron, t = ids_batch(seed=4), 0, 13, 9
    tgt = int(ids[0, t + 1])
    r = R.repair_readout(m32, ids, [t], [tgt], layer, neuron)[0]
    tower = text_tower(m32)
    lyr = tower.layers[layer]
    col = R.w_down_column(m32, layer, neuron)
    norm_name = R.POST_MLP_NORM[R.model_type(m32)]
    cap = {}

    def run(hooks):
        hs = [mod.register_forward_hook(fn) for mod, fn in hooks]
        hs.append(lyr.register_forward_hook(lambda m, a, o: cap.__setitem__("out", o[0] if isinstance(o, tuple) else o)))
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
    else:
        def sub(m, a, o):
            o = o.clone()
            o[0, t] -= a_t * col
            return o
        run([(lyr.mlp, sub)])
    delta = (out0 - cap["out"])[0, t]
    assert float(delta.norm()) == pytest.approx(r["delta_r_norm"], rel=1e-4)
    s = R.inv_rms(h0[0, t], R.norm_eps(tower.norm))
    g = R.norm_gain_exact(tower.norm)

    def frozen(m, a, o):
        o = o.clone()
        o[0, t] -= g * delta * s
        return o
    lg_f = run([(tower.norm, frozen)])
    nll = lambda lg: float(-torch.log_softmax(lg[0, t].float(), -1)[tgt])  # noqa: E731
    assert nll(lg_f) - nll(lg0) == pytest.approx(r["direct_dnll_frozen"], abs=2e-4)
    hk = tower.norm.register_forward_pre_hook(lambda m, a: (a[0] - torch.nn.functional.pad(
        delta[None, None], (0, 0, t, a[0].shape[1] - t - 1)),))
    lg_r = run([])
    hk.remove()
    assert nll(lg_r) - nll(lg0) == pytest.approx(r["direct_dnll_renorm"], abs=2e-4)
    assert r["clean_nll_manual"] == pytest.approx(r["clean_nll_ours"], abs=1e-4) == nll(lg0)
    assert abs(r["clean_nll_manual_early"] - r["clean_nll_ours"]) > 1e-3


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
import subprocess  # noqa: E402

from infra.aws_pg.jobs import neuron_rw as J  # noqa: E402
from infra.pg import neuron_off_analysis as OA  # noqa: E402
from infra.pg import neuron_rw_analysis as A  # noqa: E402
from infra.pg import neuron_rw_judge as JG  # noqa: E402
from infra.pg import neurons_llm as L  # noqa: E402

FAST = dict(outer=200, inner=200)
GATES_OK = {"gates": {g: True for g in D.MODEL_GATES} | {"coherence": True}}


@pytest.fixture(scope="module")
def dry_bank(tmp_path_factory):
    """The qwen3 dry arm0 cell, run once for the analysis and judge tests."""
    out = tmp_path_factory.mktemp("dry")
    job = D.build("qwen3", out, "arm0")
    job.run()
    return job.out, job.plan


def pid(l, n, s):
    return f"L{l:02d}N{n}{'+' if s > 0 else '-'}"


def arm0_world(n_one=320, n_unk=40, p_true=0.6, p_shuf=0.2, seed=0):
    """roles + judge rows (a0-yn, a0-fc3, a0-pc, a0-retest) with known rates."""
    rng = np.random.default_rng(seed)
    one = [pid(i % 30, i, 1) for i in range(n_one)]
    unk = [pid(i % 30, 1000 + i, -1) for i in range(n_unk)]
    poles = {p: {"class": "ONE", "tercile": i % 3, "mentions_shown": i % 5 == 0, "sign": 1, "layer": i % 30,
                 "explainer_model": ["anthropic/claude-opus-5-5", "anthropic/claude-sonnet-5-5"][i % 2], "label": f"label {p}"}
             for i, p in enumerate(one)}
    poles |= {p: {"class": "UNK", "tercile": i % 3, "mentions_shown": False, "sign": -1, "layer": i % 30,
                  "explainer_model": "anthropic/claude-opus-5-5", "label": f"label {p}"} for i, p in enumerate(unk)}
    roles = {"model_key": "Q4B", "one": sorted(one), "unk": sorted(unk), "poles": poles,
             "pairs": [{"pair_id": f"P{i}", "one": one[i], "ctrl": unk[i]} for i in range(n_unk)]}
    yn, fc3, k = [], [], 0
    for p in one + unk:
        for task, pr in (("yn_true", p_true), ("yn_shuf1", p_shuf), ("yn_shuf2", p_shuf)):
            yn.append({"id": f"a0-yn-Q4B:{k:06d}", "task": task, "pole": p, "answer": "yes" if rng.random() < pr else "no"})
            k += 1
        ok = rng.random() < 0.5
        fc3.append({"id": f"a0-fc3-Q4B:{k:06d}", "task": "fc3", "pole": p, "answer": "A" if ok else "B", "correct": ok, "truth": "A"})
        k += 1
    retest = [{"id": f"a0-retest-Q4B:{j:06d}", "task": r["task"], "pole": r["pole"], "answer": r["answer"], "retest_of": r["id"]}
              for j, r in enumerate([x for x in yn if x["task"] == "yn_true"][:30] + fc3[:30])]
    pc = [{"id": f"pc{i}", "task": t, "pole": one[i], "answer": "yes" if (t == "pc_true") == (i % 10 != 0) else "no"}
          for i in range(50) for t in ("pc_true", "pc_shuf")]
    return roles, yn, fc3, retest, pc


def coherent_row(**kw):
    return {"n_new_tokens": 20, "nll_clean_mean": 2.0, **kw}


BAND = {"lo": 1.0, "hi": 3.0, "hi_alpha0": 3.0, "hi_natural": 3.0, "n_alpha0": 100, "n_natural": 256}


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
    roles, yn, fc3, retest, pc = arm0_world()
    ret = {r["retest_of"] for r in retest}
    thr = A.freeze0_compute("Q4B", roles, [r for r in yn if r["task"] != "yn_true" or r["id"] in ret] +
                            [r for r in fc3 if r["id"] in ret], retest, pc, **FAST)
    g0 = {"g_proj": {"pass": True, "failing_input": {"fails": True}}}
    bad = {"gates": {**GATES_OK["gates"], "determinism": False}}
    v = A.unblind0_compute("Q4B", roles, thr, g0, yn, fc3, bad, **FAST)
    stamp = "CANCELLED (job gate determinism failed)"
    assert all(r["label"] == stamp and r["label_if_not_cancelled"] for r in v["rows"].values())
    sec = v["secondary"]
    for row in list(sec["by_sign"].values()) + list(sec["by_explainer"].values()) + list(sec["by_tercile"].values()) + \
            [sec["H_ONE_without_same_neuron"]]:
        assert row["label"] == stamp
    assert all("CANCELLED" in line for line in A.grid0(v))
    assert A.study_label([stamp] * 3, "H_WRITE") == "MIXED (0 counted models)"
    assert "| 0 counted models" in A.study_grid(0, {"H_write": "MIXED (0 counted models)"}, [], ["G4", "O7", "Q4B"])[0]
    assert "interval crosses margin delta_w 0.15" in A.label_write({"est": 0.1, "lo": 0.05, "hi": 0.2}, {"lo": 0.1}, 0.15)
    ok = A.unblind0_compute("Q4B", roles, thr, g0, yn, fc3, GATES_OK, **FAST)
    assert ok["rows"]["H_write"]["label"].startswith("H_WRITE, interval above margin")


def arm1_world(n_prompts=20, n_samples=10, doses=(-2, -1, 0, 1, 2), target_rate=None, ctrl_rate=0.5, collapse=None):
    """One target/control pair; presence of 'FOREIGN KEY' at the given rate per (pole, alpha); collapse(pole, alpha, k)
    marks rows collapsed (nll 9)."""
    target_rate = target_rate or {-2: 0.1, -1: 0.2, 0: 0.3, 1: 0.6, 2: 0.9}
    prompts = [{"i": i, "prompt": f"CREATE TABLE t{i} ("} for i in range(n_prompts)]
    rows = []
    for i in range(n_prompts):
        for k in range(n_samples):
            s_i = 1 if i % 2 == 0 else -1                                   # the control swings +-0.4 by prompt, mean 0
            ctrl = {d: ctrl_rate + (0.2 * s_i * np.sign(d)) for d in doses}
            for pole, a, rate in [(None, 0.0, target_rate[0])] + [(p, float(a), r[a]) for a in doses if a != 0
                                                                   for p, r in (("L11N1+", target_rate), ("L11N2+", ctrl))]:
                bad = collapse is not None and collapse(pole, a, k)
                text = " FOREIGN KEY (x)" if (k + i) % 10 < round(rate * 10) else " PRIMARY KEY (x)"
                rows.append({"pole": pole, "alpha": a, "prompt_i": i, "k": k, "condition": "steer", "completion": text,
                             "n_new_tokens": 20, "nll_clean_mean": 9.0 if bad else 2.0})
    roles = {"model_key": "Q4B", "arm1": [{"target": "L11N1+", "ctrl": "L11N2+", "d": 0.2, "regex": r"(?i)\bforeign\s+key\b",
                                          "readout": "presence", "prompt_set": "S", "status": "kept"}]}
    plan = {"doses": list(doses), "prompt_sets": {"S": prompts}}
    inputs = [{"input": "failing_1_repeated_token", "nll_clean_mean": 0.1, "n_new_tokens": 96},
              {"input": "failing_2_random_attested", "nll_clean_mean": 9.0, "n_new_tokens": 96},
              {"input": "passing_1_natural_test_spans", "nll_clean_mean": [2.0] * 50, "n_new_tokens": [96] * 50},
              {"input": "passing_2_alpha0_samples", "nll_clean_mean": [2.0] * 50, "n_new_tokens": [20] * 50}]
    alpha0 = [r for r in rows if r["pole"] is None] + [{"nll_clean_mean": 1.0, "n_new_tokens": 20}, {"nll_clean_mean": 3.0, "n_new_tokens": 20}]
    spans = [{"nll_clean_mean": v} for v in np.linspace(1.5, 3.0, 50)]
    return roles, plan, {"S": rows}, alpha0, spans, inputs


def test_not_shown_to_fire_label():
    """Bug 3: Arm 1 with G-place failed, with no d*, and with 49 coherent samples read INSTRUMENT NOT SHOWN TO FIRE,
    never NO SWING; Arm 2 with 55 contributing poles reads CANCELLED: NO COHERENT DOSE."""
    roles, plan, sets, a0, spans, inp = arm1_world()
    thr = A.freeze1_compute("Q4B", roles, plan, sets, a0, spans, inp, None)
    good = A.unblind1_compute("Q4B", roles, plan, thr, sets, GATES_OK, [])["targets"]["L11N1+"]
    assert good["label"].startswith("SWINGS") and good["d_star"] == 2
    place_bad = {"gates": {**GATES_OK["gates"], "place": False}}
    lab = A.unblind1_compute("Q4B", roles, plan, thr, sets, place_bad, [])["targets"]["L11N1+"]["label"]
    assert lab.startswith("INSTRUMENT NOT SHOWN TO FIRE (job gate place failed")
    roles, plan, sets, a0, spans, inp = arm1_world(collapse=lambda p, a, k: p is not None)
    thr = A.freeze1_compute("Q4B", roles, plan, sets, a0, spans, inp, None)
    lab = A.unblind1_compute("Q4B", roles, plan, thr, sets, GATES_OK, [])["targets"]["L11N1+"]["label"]
    assert lab.startswith("INSTRUMENT NOT SHOWN TO FIRE (no coherent range")
    roles, plan, sets, a0, spans, inp = arm1_world(n_prompts=7, n_samples=14, collapse=lambda p, a, k: p == "L11N1+" and k % 2 == 1)
    thr = A.freeze1_compute("Q4B", roles, plan, sets, a0, spans, inp, None)
    t = A.unblind1_compute("Q4B", roles, plan, thr, sets, GATES_OK, [])["targets"]["L11N1+"]
    assert t["d_star"] == 2 and t["label"].startswith("INSTRUMENT NOT SHOWN TO FIRE (fewer than 50 coherent samples")
    roles2, fc3, guess, thr2 = arm2_world(n_contributing=55)
    v = A.unblind2_compute("Q4B", roles2, thr2, fc3, guess, GATES_OK, 4.0)
    assert v["rows"]["H_suff"]["label"].startswith("CANCELLED: NO COHERENT DOSE (55 of 80")
    assert not any(r["label"].startswith("NO SWING") for r in [good])


def test_pc_pooled_room(tmp_path):
    """Bug 4: G-pc takes the mean over the pooled poles (one pole below the floor does not fail it), its alpha = 0
    input fails, the planted shift passes; no gate kills a single pole or item."""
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
    job = D.build("qwen3", tmp_path / "b", "arm0", edit_plan=lambda p: p["known"].__setitem__("failing_min_shift_nats", 100.0))
    with pytest.raises(SystemExit, match="gate failure"):
        job.run()
    m = json.loads((job.out / "metrics.json").read_text())
    assert m["status"] == "aborted_gate" and m["gates"]["known"] is False


def test_freeze_before_unblind_and_room(tmp_path):
    """Bug 8: unblind refuses without a committed thresholds file and an earlier PREDICTIONS commit; on a fixture R-pass
    fails at n = 5, passes at the full n, and R-null is <= 0.05."""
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


def budget_cells(gen=10.0, fwd=13000.0):
    th = {"gen_rows_per_s": gen, "score_tokens_per_s": 8000.0, "forward_tokens_per_s": fwd}
    plan = {"natural_spans": {"calibration_windows": list(range(16)), "test_windows": list(range(16)), "spans_per_window": 16,
                              "prompt_tokens": 32, "cont_tokens": 96}, "bos_id": None}
    return {m: {"metrics": {"throughput": th}, "manifest": {"load_s": 300.0, "stage_s": {"rms": 10.0, "gates": 200.0}}, "plan": plan}
            for m in ("Q4B", "G4", "O7")}


BUDGET_PLAN = {"models": {m: {"arm1_rows": 13600, "arm1_score_tokens": 5.82e6, "arm2_rows": 18450, "arm2_score_tokens": 2.55e6}
                          for m in ("Q4B", "G4", "O7")}}
DOSES = {m: {"arm2_doses": [2, 4, 8]} for m in ("Q4B", "G4", "O7")}


def test_budget_uses_arm_rate():
    """Bug 9: generation rows/s for generation, forward tokens/s for teacher forcing, from the arm's own cell; the ladder
    in order."""
    base = A.budget_compute(budget_cells(), BUDGET_PLAN, DOSES, 1.0, {"Q4B": 4, "G4": 3})
    assert base["decision"] == "run" and len(base["steps"]) == 1
    slow_gen = A.budget_compute(budget_cells(gen=5.0), BUDGET_PLAN, DOSES, 1.0, {"Q4B": 4, "G4": 3})["steps"][0]["projected_hours"]
    slow_fwd = A.budget_compute(budget_cells(fwd=1000.0), BUDGET_PLAN, DOSES, 1.0, {"Q4B": 4, "G4": 3})["steps"][0]["projected_hours"]
    p0 = base["steps"][0]["projected_hours"]
    rows2 = 120 * 3 * 5 * 10 + 50 + 400
    assert slow_gen["arm2_O7"] - p0["arm2_O7"] == pytest.approx(rows2 * (1 / 5 - 1 / 10) / 3600)
    assert slow_fwd["arm1_Q4B"] - p0["arm1_Q4B"] == pytest.approx(32 * 16 * 128 * (1 / 1000 - 1 / 13000) / 3600)
    tight = A.budget_compute(budget_cells(gen=2.0), BUDGET_PLAN, DOSES, 4.0, {"Q4B": 4, "G4": 3})
    assert [s["applied"] for s in tight["steps"]] == [list(A.LADDER[:k]) for k in range(len(tight["steps"]))]
    assert all(a["total"] > b["total"] for a, b in zip(tight["steps"], tight["steps"][1:]))
    stop = A.budget_compute(budget_cells(gen=0.1), BUDGET_PLAN, DOSES, 10.0, {"Q4B": 4, "G4": 3})
    assert stop["decision"].startswith("stop (P11)") and len(stop["steps"]) == len(A.LADDER)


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


def unk_roles():
    mv = {"density": 0.1, "meanabs": 0.1, "ho_med": 1.0}
    poles = {}
    one = [pid(1, 100 + i, 1) for i in range(90)]
    for i, p in enumerate(one):
        poles[p] = {"class": "ONE", "layer": 1, "neuron": 100 + i, "sign": 1, "tercile": i % 3, "label": f"L{i}", "match_vars": mv,
                    "eligible": True, "confidence": 0.5, "explainer_model": "x"}
    same = pid(1, 100, -1)                                             # the other pole of the first ONE pole's neuron
    unk = [same] + [pid(1, 500 + i, -1) for i in range(50)]
    for i, p in enumerate(unk):
        poles[p] = {"class": "UNK", "layer": 1, "neuron": 100 if p == same else 500 + i, "sign": -1, "tercile": i % 3,
                    "label": f"U{i}", "match_vars": mv if p == same else {**mv, "density": 0.1 * (1.01 + i / 100)},
                    "eligible": True, "confidence": 0.5, "explainer_model": "x"}
    return {"model_key": "Q4B", "one": sorted(one), "unk": sorted(unk), "poles": poles, "arm1": [], "pairs": []}


def test_no_same_neuron_control(monkeypatch):
    """Bug 11: the Arm 2 control rule never returns the other pole of the same neuron, even when it is the only exact
    match: L01N100- matches L01N100+ at distance 0 and is far from every other pole."""
    roles = unk_roles()
    odd = {"density": 0.5, "meanabs": 0.1, "ho_med": 1.0}
    roles["poles"][pid(1, 100, 1)]["match_vars"] = odd
    roles["poles"][pid(1, 100, -1)]["match_vars"] = odd
    monkeypatch.setattr(A, "N_UNK2", 80)                                 # every drawn ONE pole takes a control
    yt = {p: int(i % 2 == 0) for i, p in enumerate(roles["one"])}
    d = A.draw2_compute("Q4B", roles, {"sweep": {"poles": []}}, yt)
    ctrl = {e["matched_one"]: e["pole"] for e in d["entries"] if e["role"] == "UNK"}
    assert all(c[:-1] != o[:-1] for o, c in ctrl.items())
    if pid(1, 100, 1) in ctrl:
        assert ctrl[pid(1, 100, 1)] != pid(1, 100, -1)


# ------------------------------------------------------------------------------------------ one test per analysis subcommand
def test_gates0_projection_and_repair_fit(dry_bank):
    out, plan = dry_bank
    proj = {r["pole"]: r for r in R.read_jsonl(out / "arm0" / "projections.jsonl")}
    vocab = {p: {"promoted": [[x["str"], x["logit"] * r["w_down_norm"]] for x in r["top_full"][:10]]} for p, r in proj.items()}
    recs = {json.loads(f.read_text())["pole"]: json.loads(f.read_text()) for f in (out / "arm0" / "repair").glob("*.json")}
    g = A.gates0_compute(proj, vocab, recs)
    assert g["g_proj"]["pass"] and g["g_proj"]["failing_input"]["fails"]
    worse = {p: {"promoted": v["promoted"][::-1]} for p, v in vocab.items()}
    assert not A.g_proj(proj, worse)["pass"]
    fits = g["g_repair_fit"]
    assert all(f["pass"] for f in fits.values()), fits                # dry references: a_off and clean NLL are the job's own rule
    assert g["repair_fit_summary"]["n"] == len(plan["repair"])


def test_dose_scale_rule(dry_bank):
    out, _ = dry_bank
    cal = [r for r in R.read_jsonl(out / "arm0" / "natural_spans.jsonl") if r["set"] == "calibration"]
    d = A.dose_scale_compute("Q4B", R.read_jsonl(out / "sweep" / "samples.jsonl"), cal, R.read_jsonl(out / "samples" / "coherence_inputs.jsonl"))
    assert d["alpha_c"] in (1, 4, 64) and set(d["collapse_rate_by_dose"]) == {"-4.0", "-1.0", "1.0", "4.0"}
    sweep = [coherent_row(alpha=0.0) for _ in range(20)] + [coherent_row(alpha=a, nll_clean_mean=9.0 if (a >= 8 and k < 12) else 2.0)
                                                            for a in (-16.0, -8.0, 4.0, 8.0, 16.0) for k in range(20)]
    inp = arm1_world()[5]
    d = A.dose_scale_compute("Q4B", sweep + [coherent_row(alpha=0.0, nll_clean_mean=v) for v in (1.0, 3.0)],
                             [{"nll_clean_mean": 2.5}] * 10, inp)
    assert d["alpha_c"] == 8.0 and d["d_p"] == 4.0 and d["arm2_doses"] == [2, 4] and d["arm1_doses"][0] == -8.0


def test_replacement_rule():
    roles = {"model_key": "Q4B", "arm1": [{"target": f"C{k}", "status": "candidate_replacement", "order": k} for k in range(3)] +
             [{"target": "K", "status": "kept"}]}
    fire = lambda p, n: [{"pole": p, "fires": i < n} for i in range(20)]  # noqa: E731
    rule = {"threshold_frac": 0.3, "min_prompts": 15}
    r = A.replacement_compute(roles, fire("C0", 14) + fire("C1", 15) + fire("C2", 20), rule)
    assert r["replacement"] == "C1" and r["firing"] == {"C0": 14, "C1": 15, "C2": 20}
    r = A.replacement_compute(roles, fire("C0", 3) + fire("C1", 0) + fire("C2", 14), rule)
    assert r["replacement"] is None and r["statement"].startswith("dropped: no candidate fires on at least 15 of 20")


def test_freeze0_unblind0_study0():
    roles, yn, fc3, retest, pc = arm0_world()
    ret = {r["retest_of"] for r in retest}
    with pytest.raises(AssertionError, match="outside the retest pairs"):
        A.freeze0_compute("Q4B", roles, yn, retest, pc, **FAST)
    thr = A.freeze0_compute("Q4B", roles, [r for r in yn if r["task"] != "yn_true" or r["id"] in ret] +
                            [r for r in fc3 if r["id"] in ret], retest, pc, **FAST)
    assert 0 < thr["delta_w"] < 0.1 and thr["g_judge0"]["pass"] and thr["g_retest"]["yn_true"]["kappa"] == 1.0
    assert thr["g_retest"]["yn_true"]["failing_input"]["fails"]
    g0 = {"g_proj": {"pass": True, "failing_input": {"fails": True}}}
    v = A.unblind0_compute("Q4B", roles, thr, g0, yn, fc3, GATES_OK, **FAST)
    assert v["rows"]["H_write"]["label"].startswith("H_WRITE") and v["n_items"] == 360 and v["g_n"]["pass"]
    assert v["rows"]["H_depth"]["label"].split(",")[0] in ("REFUTED", "SUPPORTED", "REVERSED")
    assert "chance 1/3" in v["rows"]["fc3"]["label"]
    labs = [v["rows"]["H_write"]["label"], v["rows"]["H_write"]["label"], "CANCELLED (x)"]
    assert A.study_label(labs, "H_WRITE") == "H_WRITE"


def repair_recs(ratio=lambda i: 0.3, n_poles=30):
    rng = np.random.default_rng(0)
    roles = {"model_key": "Q4B", "poles": {}, "pairs": []}
    recs = {}
    for i in range(n_poles):
        p = pid(4, i, 1 if i % 2 == 0 else -1)
        roles["poles"][p] = {"class": "ONE" if i % 2 == 0 else "UNK"}
        cs = []
        for k in range(100):
            d = 0.05 + 0.01 * rng.standard_normal()
            cs.append({"tok": 2048 * k + 5, "a_ours": 2.0, "a_off": 2.0, "clean_nll_ours": 1.0, "clean_nll_off": 1.0,
                       "clean_nll_manual": 1.001, "clean_nll_manual_early": 3.0, "direct_dnll_frozen": d,
                       "direct_dnll_renorm": d, "dnll_off": ratio(i) * 0.05})
        recs[p] = {"pole": p, "layer": 4, "contexts": cs}
    roles["pairs"] = [{"one": pid(4, 2 * j, 1), "ctrl": pid(4, 2 * j + 1, -1)} for j in range(n_poles // 2)]
    return roles, recs


def test_repair_labels_and_pooled():
    roles, recs = repair_recs()
    r = A.repair_compute(roles, recs, GATES_OK)
    assert r["H_repair"]["label"].startswith("H_REPAIR, interval below 0.5") and r["n_qualifying"] == 30
    roles2, recs2 = repair_recs(lambda i: (0.5, 1.0, 1.5)[i % 3])
    recs2[next(iter(recs2))]["contexts"][0]["clean_nll_manual"] = 9.0      # one context off: the median still passes
    r2 = A.repair_compute(roles2, recs2, GATES_OK)
    assert r2["H_repair"]["label"].startswith("REFUTED: NO REPAIR SHOWN")
    p = A.repair_pooled({"Q4B": r, "G4": r2}, {"Q4B": roles, "G4": roles2})
    assert p["paired_ratio_diff"]["n"] == 30 and "interval" in p["H_repair_ONE"]["label"]
    bad = {**recs}
    k = next(iter(bad))
    bad[k] = {**bad[k], "contexts": [{**c, "a_ours": 3.0} for c in bad[k]["contexts"]]}
    assert not A.repair_compute(roles, bad, GATES_OK)["H_repair"]["label"].startswith("CANCELLED")   # 1 of 30 out < 30%


def test_freeze1_unblind1_reads_controls_only():
    roles, plan, sets, a0, spans, inp = arm1_world()
    thr = A.freeze1_compute("Q4B", roles, plan, sets, a0, spans, inp, None)
    p = thr["pairs"]["L11N1+"]
    assert p["d_star"] == 2 and abs(p["control_swing"]["est"]) < 0.05 and p["room"]["room"] and p["room"]["failing_input"]["fails"]
    targets_blind = {"S": [r if r["pole"] != "L11N1+" else {k: r[k] for k in ("pole", "alpha", "prompt_i", "k", "n_new_tokens",
                                                                               "nll_clean_mean")} for r in sets["S"]]}
    thr2 = A.freeze1_compute("Q4B", roles, plan, targets_blind, a0, spans, inp, None)   # never reads a target completion
    assert thr2["pairs"]["L11N1+"]["control_swing"] == p["control_swing"]
    v = A.unblind1_compute("Q4B", roles, plan, thr, sets, GATES_OK, [{"pole": "L11N1+", "fires": True}] * 17)
    t = v["targets"]["L11N1+"]
    assert t["label"].startswith("SWINGS, interval above threshold +0.2") and t["firing_count"] == 17
    assert t["S_target"]["est"] == pytest.approx(0.8)


def arm2_world(n_contributing=80, on_label=0.6, base=0.33):
    rng = np.random.default_rng(1)
    roles = unk_roles()
    yt = {p: int(i % 2 == 0) for i, p in enumerate(roles["one"])}
    d = A.draw2_compute("Q4B", roles, {"sweep": {"poles": []}}, yt)
    roles["arm2"] = d["entries"]
    fc3, guess = [], []
    ones = [e["pole"] for e in d["entries"] if e["role"] == "ONE"]
    for e in d["entries"]:
        p = e["pole"]
        if e["role"] == "ONE" and ones.index(p) >= n_contributing:
            continue
        for a, rate in ((0.0, base), (4.0, on_label), (2.0, base)):
            for i in range(5):
                ok = rng.random() < rate
                fc3.append({"id": f"x{len(fc3)}", "task": "fc3_alpha0" if a == 0 else "fc3_steer", "pole": p, "alpha": a, "prompt_i": i,
                            "answer": e["truth"] if ok else "Z", "correct": ok})
        guess.append({"task": "guess", "pole": p, "prompt_i": 0, "answer": "a guess"})
    for e in d["label_prompts"]:
        fc3.append({"id": f"x{len(fc3)}", "task": "fc3_label_prompt", "pole": e["pole"], "alpha": 0.0, "prompt_i": None,
                    "answer": "A", "correct": True})
    inp = arm1_world()[5]
    a0 = [coherent_row(alpha=0.0, nll_clean_mean=v) for v in np.linspace(1.0, 3.0, 50)]
    thr = A.freeze2_compute("Q4B", roles, [r for r in fc3 if r["task"] in ("fc3_alpha0", "fc3_label_prompt")], [], a0,
                            [{"nll_clean_mean": 2.0}] * 20, inp, **FAST)
    return roles, fc3, guess, thr


def test_draw2_rule():
    roles = unk_roles()
    yt = {p: int(i % 3 == 0) for i, p in enumerate(roles["one"])}
    d = A.draw2_compute("Q4B", roles, {"sweep": {"poles": [{"pole": roles["one"][0]}]}}, yt)
    ones = [e for e in d["entries"] if e["role"] == "ONE"]
    assert len(ones) == 80 and sum(d["quotas"].values()) == 80 and roles["one"][0] not in [e["pole"] for e in ones]
    assert len([e for e in d["entries"] if e["role"] == "UNK"]) <= 40 and len(d["label_prompts"]) == 40
    assert all(e["candidates"]["ABC".index(e["truth"])] == e["pole"] for e in d["entries"])
    assert d["label_prompts"][0]["prompt"].startswith("Here is some text about the following: ")
    assert d == A.draw2_compute("Q4B", roles, {"sweep": {"poles": [{"pole": roles["one"][0]}]}}, yt)      # seeded
    with pytest.raises(AssertionError, match="lack a yn_true answer"):
        A.draw2_compute("Q4B", roles, {"sweep": {"poles": []}}, {})


def test_freeze2_unblind2_study2():
    roles, fc3, guess, thr = arm2_world()
    assert thr["g_judge2"]["pass"] and thr["g_coh"]["pass"]
    with pytest.raises(AssertionError, match="steered answer"):
        A.freeze2_compute("Q4B", roles, fc3, [], [], [], [], **FAST)
    v = A.unblind2_compute("Q4B", roles, thr, fc3, guess, GATES_OK, 4.0)
    assert v["g_n"]["pass"] and v["rows"]["H_suff"]["label"].split(",")[0] in ("SUPPORTED", "ABOVE CHANCE, NOT ABOVE ALPHA = 0")
    assert "chance 1/3" in v["rows"]["H_suff"]["label"] and len(v["secondary"]["guesses"]) == 10
    assert v["rows"]["H_pred_conf"]["label"].startswith("NOT")                 # confidence is constant: no correlation computed


def test_missed_predictions_table():
    v1 = {"Q4B": {"targets": {"L27N2924-": {"label": "NO SWING, interval crosses threshold +0.2", "S_target": {"est": 0.01},
                                           "control_swing": {"est": 0.02}},
                              "L11N5238+": {"label": "NO SWING, x", "S_target": {"est": 0.0}, "control_swing": {"est": 0.3}}}}}
    rows = A.missed_compute(v1, {"Q4B": {"alpha_c": 8}})
    by = {r["prediction"]: r for r in rows}
    assert by["SPEC §5.6 Q4B L27N2924-"]["missed"] and not by["SPEC §5.6 Q4B L11N5238+"]["missed"]
    assert by["SPEC §5.6 Q4B L11N5238+ control"]["missed"] and by["SPEC §5.6 summary: alpha_c >= 16 (Q4B)"]["missed"]


# ------------------------------------------------------------------------------------------ judge
def fake_prompts(tmp_path):
    st = json.loads(JG.SETTINGS.read_text())
    t = {"system": "S", "user": "{tokens}|{label}"}
    jp = {"schema": "neuronrw/judge-prompts/v1", "a0_yn": t, "a0_fc3": {"system": "S", "user": "{tokens}|{A}|{B}|{C}"},
          "a2_guess": {"system": "S", "user": "{texts}"}, "a2_fc3": {"system": "S", "user": "{texts}|{A}|{B}|{C}"},
          "schemas": {"yn": {"type": "object", "properties": {"match": {"type": "string", "enum": ["yes", "no"]}}, "required": ["match"],
                             "additionalProperties": False},
                      "fc3": {"type": "object", "properties": {"choice": {"type": "string", "enum": ["A", "B", "C"]}},
                              "required": ["choice"], "additionalProperties": False},
                      "guess": {"type": "object", "properties": {"guess": {"type": "string"}}, "required": ["guess"],
                                "additionalProperties": False}},
          "model": st["models"]["judge"], "backend": st["backend"], "base_url": st["base_url"], "temperature": st["temperature"],
          "max_tokens": 8000, "role": "judge"}
    (tmp_path / "judge_prompts.json").write_text(json.dumps(jp))
    return jp


def test_judge_build0_and_collect(dry_bank, tmp_path):
    out, plan = dry_bank
    items = [q["pole"] for q in plan["poles"]]
    roles = {"model_key": "Q4B", "poles": {p: {"label": f"inputs of unit {k}"} for k, p in enumerate(items)}}
    draws = {"model_key": "Q4B", "items": items, "retest": items[:2], "judge0_pc": [{"pole": e["pole"], "shuf1": items[0]}
                                                                                     for e in plan["judge0_pc"]],
             "draws": {p: {"shuf1": items[(k + 1) % 8], "shuf2": items[(k + 2) % 8],
                           "fc3_candidates": [p, items[(k + 3) % 8], items[(k + 4) % 8]], "fc3_truth": "A"} for k, p in enumerate(items)}}
    (tmp_path / "roles_Q4B.json").write_text(json.dumps(roles))
    (tmp_path / "judge_draws_Q4B.json").write_text(json.dumps(draws))
    fake_prompts(tmp_path)
    jd = tmp_path / "judge"
    for step in ("J0", "A0"):
        JG.main(["build", "--step", step, "--model", "Q4B", "--bank", str(out), "--plan-dir", str(tmp_path), "--out", str(jd)])
    reqs = R.read_jsonl(jd / "requests" / "a0-yn-Q4B.jsonl")
    keys = R.read_jsonl(jd / "keys" / "a0-yn-Q4B.jsonl")
    assert len(reqs) == 24 and all(tuple(r) == JG.REQUEST_KEYS for r in reqs)
    assert all(re.fullmatch(r"a0-yn-Q4B:\d{6}", r["id"]) for r in reqs) and [r["id"] for r in reqs] == [k["id"] for k in keys]
    assert not any(p in r["user"] for r in reqs for p in items)                # blind: no pole id in any request
    assert sorted(k["task"] for k in keys) == sorted(["yn_true", "yn_shuf1", "yn_shuf2"] * 8) and not keys[0]["preflight"]
    assert len(R.read_jsonl(jd / "requests" / "a0-retest-Q4B.jsonl")) == 4 and len(R.read_jsonl(jd / "requests" / "j0-Q4B.jsonl")) == 36
    assert all(k["preflight"] for k in R.read_jsonl(jd / "keys" / "j0-Q4B.jsonl"))
    with pytest.raises(AssertionError, match="refusing to overwrite"):
        JG.main(["build", "--step", "A0", "--model", "Q4B", "--bank", str(out), "--plan-dir", str(tmp_path), "--out", str(jd)])
    for b in ("a0-yn", "a0-fc3", "a0-pc", "a0-retest"):
        batch = f"{b}-Q4B"
        rq = R.read_jsonl(jd / "requests" / f"{batch}.jsonl")
        ans = lambda r: {"match": "yes"} if "match" in r["schema"]["properties"] else {"choice": "A"}  # noqa: E731
        L.append_jsonl(jd / "responses" / f"{batch}.jsonl", [{"id": r["id"], "model": r["model"], "text": json.dumps(ans(r)),
                                                               "utc": "2026-10-26T00:00:00Z", "backend": "manual"} for r in rq[1:]])
        L.append_jsonl(jd / "responses" / f"{batch}.declined.jsonl", [{"id": rq[0]["id"]}])
    JG.main(["collect", "--step", "A0", "--model", "Q4B", "--out", str(jd), "--results-dir", str(tmp_path / "results"), "--backend", "manual"])
    res = R.read_jsonl(tmp_path / "results" / "judge_a0-fc3-Q4B.jsonl")
    assert len(res) == 8 and sum(r["declined"] for r in res) == 1 and all(r["correct"] for r in res if not r["declined"])
    yn = R.read_jsonl(tmp_path / "results" / "judge_a0-yn-Q4B.jsonl")
    assert {r["answer"] for r in yn if not r["declined"]} == {"yes"}


def test_judge_build2_coherent_cells(tmp_path):
    roles, _, _, _ = arm2_world()
    poles = [e["pole"] for e in roles["arm2"]]
    plan = {"doses": [2.0, 4.0], "neutral_prompts": ["a", "b"], "poles": [{"pole": p} for p in poles]}
    samples = [{"condition": "steer", "pole": None, "alpha": 0.0, "prompt_i": i, "k": k, "completion": f"t{k}", "n_new_tokens": 20,
                "nll_clean_mean": 2.0} for i in range(2) for k in range(10)]
    p0 = poles[0]
    samples += [{"condition": "steer", "pole": p0, "alpha": 4.0, "prompt_i": 0, "k": k, "completion": f"s{k}", "n_new_tokens": 20,
                 "nll_clean_mean": 2.0 if k < 3 else 9.0} for k in range(10)]
    samples += [{"condition": "steer", "pole": p0, "alpha": 2.0, "prompt_i": 0, "k": k, "completion": f"u{k}", "n_new_tokens": 20,
                 "nll_clean_mean": 2.0 if k < 2 else 9.0} for k in range(10)]
    samples += [{"condition": "label_prompt", "pole": p0, "alpha": 0.0, "prompt_i": None, "k": k, "completion": f"l{k}",
                 "n_new_tokens": 20, "nll_clean_mean": 2.0} for k in range(10)]
    jp = fake_prompts(tmp_path)
    out = {b: (r, k) for b, r, k in JG.build2_compute("A2", "Q4B", roles, jp, plan, 4.0, samples, BAND)}
    keys = out["a2-fc3-Q4B"][1]
    mine = [k for k in keys if k["pole"] == p0]
    assert sorted((k["task"], k["alpha"], k["n_texts_shown"]) for k in mine) == \
        [("fc3_alpha0", 0.0, 10), ("fc3_alpha0", 0.0, 10), ("fc3_label_prompt", 0.0, 10), ("fc3_steer", 4.0, 3)]
    assert len(out["a2-guess-Q4B"][1]) == 1 and out["a2-guess-Q4B"][1][0]["n_texts_shown"] == 3
    assert len(out["a2-retest-Q4B"][0]) == round(0.1 * len(keys))
    j2 = JG.build2_compute("J2", "Q4B", roles, jp, plan, 4.0, samples, BAND)[0]
    assert j2[0] == "j2-Q4B" and all(k["preflight"] and k["task"] in ("fc3_alpha0", "fc3_label_prompt") for k in j2[2])


# ------------------------------------------------------------------------------------------ the job, dry (every stage)
@pytest.mark.parametrize("arch", ARCHS)
def test_dry_run_every_stage_writes_metrics_inside_the_loop(arch, tmp_path):
    """arm0, arm1, arm2 on the tiny model: every model gate passes with its failing input failing; every SCHEMA v2 key
    is present; metrics.json is read back from disk after every write; generate calls are counted one write at a time;
    G-coh is recorded (a random model gives every string the same NLL, so it cannot pass)."""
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
        if stage == "arm0":
            rms = json.loads((job.out / "arm0" / "rms.json").read_text())
            assert sorted({x["repair_poles_done"] for x in seen if "repair_poles_done" in x}) == [0, 1, 2, 3]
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
    assert not (job.out / "arm0" / "projections.jsonl").exists()


def test_job_refuses_an_rms_file_of_another_model(tmp_path):
    job = D.build("qwen3", tmp_path / "a", "arm1")
    job.rms_banked = {**job.rms_banked, "model_key": "G4"}
    with pytest.raises(AssertionError, match="another model"):
        job.measure_rms()
