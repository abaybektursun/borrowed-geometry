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


def test_jsonl_splits_on_newline_only(tmp_path):
    """U+2028 inside a record (the parent verdict file has them): str.splitlines() would break the record."""
    recs = [{"pole": "L00N1+", "label": "a b"}, {"pole": "L00N2-", "label": "c d"}]
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    assert len(text.splitlines()) == 4
    assert R.jsonl(text) == recs
    (tmp_path / "x.jsonl").write_text(text, encoding="utf-8")
    assert R.read_jsonl(tmp_path / "x.jsonl") == recs


# ------------------------------------------------------------------------------------------ the job, dry
@pytest.mark.parametrize("arch", ARCHS)
def test_dry_run_every_stage_writes_metrics_inside_the_loop(arch, tmp_path):
    """arm0, arm1, arm2 on the tiny model: every gate passes with its failing input failing; metrics.json is read back
    from disk after every write; generate calls are counted one write at a time."""
    rms = None
    for stage in ("arm0", "arm1", "arm2"):
        job = D.build(arch, tmp_path, stage, rms=rms)
        seen = D.run_watched(job)
        m = json.loads((job.out / "metrics.json").read_text())
        assert m["status"] == "complete" and all(m["gates"].values()) and seen[-1]["status"] == "complete"
        ctl = json.loads((job.out / "controls.json").read_text())
        assert ctl["identity"]["max_abs_dlogit"] == 0.0 and ctl["identity"]["failing_input"]["max_abs_dlogit"] > 0
        assert ctl["determinism"]["max_abs_dlogit_clean_repeat"] == 0.0
        if stage == "arm0":
            rms = json.loads((job.out / "arm0" / "rms.json").read_text())
            assert sorted({x["repair_poles_done"] for x in seen if "repair_poles_done" in x}) == [0, 1, 2, 3]
            n_spans = sum(1 for _ in open(job.out / "arm0" / "natural_spans.jsonl"))
            assert n_spans == 16
        else:
            calls = [x["n_generate_calls_done"] for x in seen if "n_generate_calls_done" in x]
            planned = m["progress"]["n_generate_calls_planned"]
            assert calls[-1] == planned and sorted(set(calls)) == list(range(1, planned + 1))
        coh = R.read_jsonl(job.out / "samples" / "coherence_inputs.jsonl")
        assert [x["input"] for x in coh] == ["failing_1_repeated_token", "failing_2_random_attested",
                                             "passing_1_natural_test_spans", "passing_2_alpha0_samples"]


def test_job_aborts_on_a_planted_known_number_failure(tmp_path):
    """A banked known number 1 nat off stops the job after the gates, status aborted_gate on disk, no stage output."""
    def plant(plan):
        plan["known"]["own_clean_nll_mean_banked"] += 1.0
    job = D.build("qwen3", tmp_path, "arm0", edit_plan=plant)
    with pytest.raises(SystemExit, match="gate failure"):
        job.run()
    m = json.loads((job.out / "metrics.json").read_text())
    assert m["status"] == "aborted_gate" and m["gates"]["known"] is False and m["gates"]["identity"] is True
    assert not (job.out / "arm0" / "projections.jsonl").exists()


def test_job_aborts_when_the_positive_control_has_no_room(tmp_path):
    """A pc floor above anything the planted poles reach: G-pc fails ("instrument not shown to fire")."""
    job = D.build("gemma3", tmp_path, "arm0", edit_plan=lambda p: p["pc"].__setitem__("floor_nats", 14.0))
    with pytest.raises(SystemExit, match="gate failure"):
        job.run()
    assert json.loads((job.out / "metrics.json").read_text())["gates"]["pc"] is False
