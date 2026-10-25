"""Offline gate for infra/pg/neuron_off_core.py on tiny random bf16 models of the three architectures (no downloads).

Run: python -m pytest tests/test_neuron_off_core.py -q
"""
import numpy as np
import pytest
import torch

from infra.aws_pg.jobs.neuron_off_dryrun import ARCHS, VOCAB, tiny_model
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


def test_match_controls_nearest_same_layer_non_one(tmp_path):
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
    # L01N3+ is identical to L00N0+ but in another layer; L00N3+ is identical but ONE; the nearest legal pick is L00N1+
    assert [(x["test"]["pole"], x["control"]["pole"]) for x in m] == [("L00N0+", "L00N1+"), ("L00N3+", "L00N1+")]
