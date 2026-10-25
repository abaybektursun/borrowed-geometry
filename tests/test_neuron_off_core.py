"""Offline gate for infra/pg/neuron_off_core.py on tiny random bf16 models of the three architectures (no downloads).

Run: python -m pytest tests/test_neuron_off_core.py -q
"""
import numpy as np
import pytest
import torch

from infra.aws_pg.jobs.neuron_off_dryrun import ARCHS, VOCAB, tiny_model, tiny_tokenizer
from infra.pg import neuron_off_core as C
from infra.pg.neurons_harvest import MLPTap


def ids_batch(seed=1, B=3, T=24):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, VOCAB - 3, (B, T), generator=g)


def recomputed_a(model, ids, layer):
    """a = act(g) * u in fp32 from the model's own gate_proj / up_proj outputs (MLPTap), not from down_proj."""
    layers = C.decoder_layers(model)
    tap, out = MLPTap(layers), {}

    def fn(lyr, g, u, a_model):
        if lyr == layer:
            out["a"] = layers[lyr].mlp.act_fn(g.float()) * u.float()
    tap.run(fn, lambda: C.forward(model, ids, False))
    return out["a"]


def mixed_pole(a, sign):
    """A neuron whose pole fires at some positions but not all, and not at position 0 of row 0."""
    fire = a > 0 if sign == "+" else a < 0
    for n in range(a.shape[-1]):
        f = fire[..., n]
        if 0 < f.sum() < f.numel() and not f[0, 0]:
            return n
    raise AssertionError("no mixed neuron")


@pytest.fixture(scope="module", params=ARCHS)
def model(request):
    return tiny_model(request.param)


def test_identity_reproduces_logits_exactly(model):
    for layer in (0, 1):
        r = C.nll_clean_hooked(model, ids_batch(), C.PoleAblator(model, "identity", layer))
        assert r["max_abs_dlogit"].max().item() == 0.0
        assert torch.equal(r["clean"], r["hooked"])


def test_floor_gives_zero_dnll(model):
    ids = ids_batch()
    for sign in C.SIGNS:
        n = mixed_pole(recomputed_a(model, ids, 0), sign)
        r = C.nll_clean_hooked(model, ids, C.PoleAblator(model, "floor", 0, n, sign))
        assert r["fire"].any()                      # the coordinate fires; the floor still edits nothing
        assert torch.equal(r["hooked"] - r["clean"], torch.zeros_like(r["clean"]))


@pytest.mark.parametrize("sign", C.SIGNS)
def test_pole_changes_only_where_it_fires(model, sign):
    ids = ids_batch()
    last = len(C.decoder_layers(model)) - 1
    for layer in (0, last):
        n = mixed_pole(recomputed_a(model, ids, layer), sign)
        abl = C.PoleAblator(model, "pole", layer, n, sign)
        seen = {}
        h = abl.down.register_forward_hook(lambda m, args, out: seen.__setitem__("x", args[0].float()))
        C.next_token(model, ids)
        x_clean = seen["x"]
        r = C.nll_clean_hooked(model, ids, abl)
        x_hooked = seen["x"]
        h.remove()
        fire = abl.fire
        # (1) the down_proj input changes exactly at (firing positions, neuron n), to 0
        changed = x_hooked != x_clean
        assert torch.equal(changed[..., n], fire) and not changed[..., :n].any() and not changed[..., n + 1:].any()
        assert (x_hooked[..., n][fire] == 0).all()
        # (2) logits before a row's first firing position are untouched (causal)
        dl = r["max_abs_dlogit"]
        for b in range(ids.shape[0]):
            first = int(fire[b].nonzero()[0]) if fire[b].any() else ids.shape[1]
            assert (dl[b, :first] == 0).all()
        # (3) at the last layer nothing mixes positions afterwards: logits change only where the pole fires
        if layer == last:
            moved = dl > 0
            assert moved.any() and not (moved & ~fire[:, :-1]).any()


def test_mlp_zero_changes_nll(model):
    for layer in (0, 1):
        r = C.nll_clean_hooked(model, ids_batch(), C.PoleAblator(model, "mlp_zero", layer))
        assert (r["hooked"] - r["clean"]).abs().max().item() > 0


@pytest.mark.parametrize("sign", C.SIGNS)
def test_fire_mask_matches_recomputed_sign(model, sign):
    ids = ids_batch()
    for layer in (0, 1):
        a = recomputed_a(model, ids, layer)
        for n in (0, 7, 127):
            abl = C.PoleAblator(model, "pole", layer, n, sign)
            C.next_token(model, ids, abl)
            expect = a[..., n] > 0 if sign == "+" else a[..., n] < 0
            assert torch.equal(abl.fire.cpu(), expect)


def test_exclude_first_never_edits_leading_positions(model):
    ids = ids_batch()
    for mode in ("pole", "mlp_zero"):
        abl = C.PoleAblator(model, mode, 0, 3, "+", exclude_first=2)
        seen = {}
        h = abl.down.register_forward_hook(lambda m, args, out: seen.__setitem__("x", args[0].float()))
        C.next_token(model, ids)
        x_clean = seen["x"]
        C.next_token(model, ids, abl)
        x_hooked = seen["x"]
        h.remove()
        assert torch.equal(x_hooked[:, :2], x_clean[:, :2]) and not torch.equal(x_hooked[:, 2:], x_clean[:, 2:])


def test_sample_matches_reference_sampler(model):
    """Cached generation with the hook = a no-cache loop of full forwards (positions counted across cached steps)."""
    m32, tok = tiny_model(model.config.model_type, dtype=torch.float32), tiny_tokenizer()
    abl = C.PoleAblator(m32, "pole", 1, 17, "-", exclude_first=2)
    got = C.sample(m32, tok, "import numpy", abl, n=4, seed=7, max_new_tokens=12)
    ids = tok("import numpy", return_tensors="pt").input_ids.repeat(4, 1)
    P = ids.shape[1]
    torch.manual_seed(7)
    for _ in range(12):
        with abl:
            logits = C.forward(m32, ids, True).logits[:, -1].float()
        ids = torch.cat([ids, torch.multinomial(torch.softmax(logits / 0.7, -1), 1)], 1)
    ref = [o[:o.index(2)] if 2 in o else o for o in ids[:, P:].tolist()]
    assert [g["completion_token_ids"] for g in got] == ref


def test_cached_generation_counts_positions(model):
    """In a cached generate, step k feeds position P+k: the hook edits it exactly as one full forward would."""
    m32, tok = tiny_model(model.config.model_type, dtype=torch.float32), tiny_tokenizer()
    ids = tok("import numpy as np", return_tensors="pt").input_ids
    P = ids.shape[1]
    kw = dict(attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=16, min_new_tokens=16, pad_token_id=0)
    clean = m32.generate(ids, **kw)
    a = recomputed_a(m32, clean, 1)[0, P:-1]                          # a neuron whose - pole fires on generated tokens
    n = int(((a < 0).sum(0) >= 3).nonzero()[0])
    abl = C.PoleAblator(m32, "pole", 1, n, "-", exclude_first=2)
    with abl:
        out = m32.generate(ids, **kw)
    n_gen = abl.n_edited
    ref = C.next_token(m32, out[:, :-1], abl)                        # every position the generation fed in
    assert n_gen == int(ref["edit"].sum())
    assert ref["edit"][:, P:].any() and not ref["edit"][:, :2].any()


def test_match_controls_nearest_same_layer_unk(tmp_path):
    B = 400
    edges = (10.0 ** np.linspace(-6, 4, B + 1)).astype(np.float32)
    hist = np.zeros((4, 2, B), np.int32)
    hist[0, 0, 200], hist[1, 0, 204], hist[2, 1, 300], hist[3, 0, 200] = 50, 50, 50, 50   # |a| ~1e-1, ~1.3e-1, ~3e1
    npt = np.array([[50, 50], [50, 50], [50, 50], [50, 50]])
    for lyr in (0, 1):
        np.savez(tmp_path / f"layer_{lyr:02d}.npz", hist=hist, hist_edges=edges, n_pole_tokens=npt)
    classes = {"L00N0+": {"layer": 0, "class": "ONE"}, "L00N1+": {"layer": 0, "class": "UNK"},
               "L00N2-": {"layer": 0, "class": "TWO-REL"}, "L00N3+": {"layer": 0, "class": "ONE"},
               "L01N3+": {"layer": 1, "class": "UNK"}}
    feats = C.pole_features(tmp_path, list(classes))
    assert feats["L00N0+"]["rate"] == 0.5
    m = C.match_controls(classes, feats)
    # L01N3+ is identical to L00N0+ but in another layer; L00N3+ is identical but ONE; L00N2- is TWO-REL;
    # the nearest legal pick (class UNK, same layer) is L00N1+
    assert [(x["test"]["pole"], x["control"]["pole"]) for x in m] == [("L00N0+", "L00N1+"), ("L00N3+", "L00N1+")]


@pytest.mark.parametrize("arch", ARCHS)
def test_job_aborts_on_planted_gate_failure(arch, tmp_path):
    """A banked known number 1 nat off must stop the job before any pole, with status aborted_gate on disk."""
    import json
    from infra.aws_pg.jobs.neuron_off_dryrun import build

    def plant(plan):
        plan["known"]["nll_corpus_first_120k"] += 1.0
    job = build(arch, tmp_path, edit_plan=plant)
    with pytest.raises(SystemExit, match="gate failure"):
        job.run()
    m = json.loads((job.out / "metrics.json").read_text())
    assert m["status"] == "aborted_gate" and m["gates"]["known_number_pass"] is False
    assert m["progress"]["n_poles_done"] == 0 and not list((job.out / "poles").iterdir())
