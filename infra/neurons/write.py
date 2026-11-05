"""Write: the written value (mean, zero, median, resample) into a set of MLP neurons, at every window position or at the marked token only, with
the identity assertion; the readout of a unit under a write; head zeroing at o_proj's input; the column edit of a weight matrix.

Replaces (logic moved here, behaviour unchanged): reuse_ablate (window_start, ablation_dict, replaced, readout, job_fall, cancel, random_matched is in
sets), instruments_values (median_table, draw_index, resample_tables, tables, constant_tables, written, mean_check), instruments_e5 (replaced_at,
readout_marked), mechanics (ablate, write_neuron) and alwayson_edit (edit_columns, frobenius_of_edit, strength_matching).

Written values per neuron, each a table [L, W] from the background capture X [P, L, W] (capture.background_a):
  mean    ā = X.mean(0)             zero     0
  median  the median over P (the mean of the two middle order statistics for even P)
  res<r>  draw r (seeds 0..3): per neuron one position index from default_rng(r).integers(0, P, (L, W)); the value X[index, l, k]
Positions: "window" writes at every window position >= start (1 after a BOS, else 0); "marked" writes at the marked position of each row only.
The identity assertion: a post-hook on down_proj checks that the module received exactly the written values (and, at "marked", the clean input
everywhere else) and counts the calls; the readout asserts one call per written layer per batch. The identity arm hooks every layer below L and
writes nothing, so its fall must be 0.
Fall: the mean over contexts with a_P > 0 of (before - after) / before. Cancel rule: own >= 2 |random| and at least 3 contexts with a_P > 0.
Fail loud: no try/except, no fallback; asserts carry their reason.
"""
from __future__ import annotations

import contextlib

import numpy as np
import torch

from infra.neurons import capture as C

SEEDS = (0, 1, 2, 3)
VALUES = ("mean", "zero", "median") + tuple(f"res{r}" for r in SEEDS)
MEAN_TOL = 1e-5
CANCEL_RATIO, MIN_POS = 2.0, 3


# ------------------------------------------------------------------------------------------ the written value
def median_table(X: torch.Tensor) -> torch.Tensor:
    s, P = X.sort(0).values, X.shape[0]
    return s[P // 2] if P % 2 else 0.5 * (s[P // 2 - 1] + s[P // 2])


def draw_index(n_pos: int, shape: tuple, seeds=SEEDS) -> np.ndarray:
    return np.stack([np.random.default_rng(r).integers(0, n_pos, shape) for r in seeds])


def resample_tables(X: torch.Tensor, idx: np.ndarray) -> torch.Tensor:
    ii = torch.as_tensor(idx, device=X.device, dtype=torch.long)
    assert ii.shape[1:] == X.shape[1:], (tuple(ii.shape), tuple(X.shape))
    return torch.stack([X.gather(0, ii[r][None]).squeeze(0) for r in range(ii.shape[0])])


def tables(X: torch.Tensor, abar: torch.Tensor, seeds=SEEDS) -> tuple:
    """{value: [L, W]} for every written value, and the resample draw indices [R, L, W]."""
    assert X.shape[1:] == abar.shape, (tuple(X.shape), tuple(abar.shape))
    idx = draw_index(X.shape[0], tuple(X.shape[1:]), seeds)
    res = resample_tables(X, idx)
    out = {"mean": abar.float(), "zero": torch.zeros_like(abar, dtype=torch.float32), "median": median_table(X)}
    return {**out, **{f"res{r}": res[i] for i, r in enumerate(seeds)}}, idx


def mean_check(X: torch.Tensor, abar: torch.Tensor) -> dict:
    """X.mean(0) against ā to 1e-5 (1 + |ā|); failing input: the mean over the first half of the positions."""
    close = lambda x: bool(((x - abar).abs() <= MEAN_TOL * (1 + abar.abs())).all())
    half = X[: X.shape[0] // 2].mean(0)
    return {"pass": close(X.mean(0)), "max_abs": float((X.mean(0) - abar).abs().max()), "failing_input": "the mean over the first half of the positions",
            "failing_input_max_abs": float((half - abar).abs().max()), "failing_input_failed": not close(half), "tol": MEAN_TOL}


def written(S: list, value: str, tab: dict, L: int, device, identity: bool = False) -> dict:
    """{l: (idx, values)}: the set's neurons and their written values; identity hooks every layer below L with nothing written."""
    if identity:
        assert not S, "the identity arm has an empty set"
        e = torch.zeros(0, dtype=torch.long, device=device)
        return {l: (e, torch.zeros(0, device=device)) for l in range(L)}
    assert S and len(set(S)) == len(S), "a set is empty or names a neuron twice"
    by = {}
    for l, k in S:
        assert 0 <= l < L, f"layer {l} is not upstream of layer {L}"
        by.setdefault(l, []).append(k)
    out = {}
    for l, ks in by.items():
        idx = torch.tensor(ks, dtype=torch.long, device=device)
        out[l] = (idx, torch.zeros(len(ks), device=device) if value == "zero" else tab[value][l, idx].float())
    return out


# ------------------------------------------------------------------------------------------ the hooks
def window_start(bos) -> int:
    return 0 if bos is None else 1


@contextlib.contextmanager
def replaced(layers, write: dict, start: int | None = None, pos: torch.Tensor | None = None):
    """Write each layer's values into down_proj's input: at every position >= start ("window"), or at (row, pos[row]) only ("marked"). The post-hook
    asserts down_proj received exactly that input and counts the calls."""
    assert (start is None) != (pos is None), "give start (every window position) or pos (the marked token), not both"
    rec, orig, hs = {"calls": 0}, {}, []
    for l, (idx, val) in write.items():
        def put(a, idx=idx, val=val):
            a = a.clone()
            if pos is None:
                a[:, start:, idx] = val.to(a.dtype)
            else:
                rows = torch.arange(len(pos), device=pos.device)
                a[rows[:, None], pos[:, None], idx[None, :]] = val.to(a.dtype)[None, :]
            return a

        def pre(m, args, l=l, put=put):
            orig[l] = args[0]
            return (put(args[0]), *args[1:])

        def post(m, args, out, l=l, put=put):
            assert torch.equal(args[0], put(orig.pop(l))), "down_proj did not receive the written input"
            rec["calls"] += 1
        hs += [layers[l].mlp.down_proj.register_forward_pre_hook(pre), layers[l].mlp.down_proj.register_forward_hook(post)]
    yield rec
    for h in hs:
        h.remove()


@torch.inference_mode()
def readout(model, toks, unit: dict, write: dict | None, *, at: str = "window", tokens, length, bos, batch: int, hw: int, device) -> dict:
    """The unit's a [N] = sum over terms of w sign act(g) u at the marked token, and g, u [N, T], forward stopped after the unit's layer, under the
    write at "window" or "marked" positions. Rows keep the order of `toks`."""
    assert at in ("window", "marked"), at
    tower = C.text_tower(model)
    layers, L, write = list(tower.layers), unit["layer"], write or {}
    assert all(l < L for l in write), "a written layer is not upstream of the unit"
    ns = torch.tensor([t["n"] for t in unit["terms"]], device=device)
    ws = torch.tensor([t["w"] * t["sign"] for t in unit["terms"]], device=device, dtype=torch.float32)
    toks = np.asarray(toks)
    order = np.argsort(toks % hw, kind="stable")
    gs, us = [], []
    for b0 in range(0, len(toks), batch):
        idx = order[b0:b0 + batch]
        x, pos = C.pack(tokens, toks[idx], length, bos, hw, device)
        rows, keep = torch.arange(len(idx), device=device), {}
        hs = [layers[L].mlp.gate_proj.register_forward_hook(lambda m, a, o: keep.__setitem__("g", o)),
              layers[L].mlp.up_proj.register_forward_hook(lambda m, a, o: keep.__setitem__("u", o))]
        where = {"start": window_start(bos)} if at == "window" else {"pos": pos}
        with C.upto_layer(tower, L), replaced(layers, write, **where) as rec:
            C.forward(model, x, False)
        for h in hs:
            h.remove()
        assert rec["calls"] == len(write), f"{rec['calls']} write checks for {len(write)} written layers"
        gs.append(keep["g"][rows, pos][:, ns].float())
        us.append(keep["u"][rows, pos][:, ns].float())
    inv = torch.as_tensor(np.argsort(order), device=device)
    g, u = torch.cat(gs)[inv], torch.cat(us)[inv]
    return {"a": (ws * layers[L].mlp.act_fn(g) * u).sum(1).cpu().numpy(), "g": g.cpu().numpy(), "u": u.cpu().numpy()}


@contextlib.contextmanager
def heads_zeroed(layers, heads: dict, n_heads: int, head_dim: int):
    """heads {layer: [head]}: those heads' slices of o_proj's input set to 0 in every forward; every layer is hooked (an empty list writes nothing)."""
    assert all(0 <= int(h) < n_heads for v in heads.values() for h in v), heads
    rec, hs = {"calls": 0}, []
    for i, layer in enumerate(layers):
        hh = sorted({int(h) for h in heads.get(i, [])})

        def f(m, args, hh=hh):
            y = args[0].clone()
            assert y.shape[-1] == n_heads * head_dim, (tuple(y.shape), n_heads, head_dim)
            if hh:
                y.view(*y.shape[:-1], n_heads, head_dim)[..., hh, :] = 0
            rec["calls"] += 1
            return (y, *args[1:])
        hs.append(layer.self_attn.o_proj.register_forward_pre_hook(f))
    yield rec
    for h in hs:
        h.remove()


@contextlib.contextmanager
def added(layers, L: int, k: int, value: float, start: int = 1):
    """value added to neuron k of layer L's down_proj input at every position >= start: the identity gates' failing input."""
    def f(m, args):
        y = args[0].clone()
        y[:, start:, k] += value
        return (y, *args[1:])
    h = layers[L].mlp.down_proj.register_forward_pre_hook(f)
    yield
    h.remove()


# ------------------------------------------------------------------------------------------ falls and the weight edit
def fall(before, after) -> dict:
    """The fall over contexts with a_P > 0: mean and median of (before - after) / before, and the counts."""
    b, a = np.asarray(before, np.float64), np.asarray(after, np.float64)
    p = b > 0
    f = (b[p] - a[p]) / b[p]
    return {"mean": float(f.mean()) if p.any() else float("nan"), "median": float(np.median(f)) if p.any() else float("nan"),
            "n_pos": int(p.sum()), "n": int(b.size)}


def cancelled(own: float, rand: float, n_pos: int) -> bool:
    return bool(not (own >= CANCEL_RATIO * abs(rand)) or n_pos < MIN_POS)


def edit_columns(W: np.ndarray, cols, u: np.ndarray, strength: float) -> np.ndarray:
    """W[:, cols] <- W[:, cols] - s u (u^T W[:, cols]) in fp32; u a unit vector, cols distinct."""
    assert W.dtype == np.float32 and W.ndim == 2 and u.dtype == np.float32 and u.shape == (W.shape[0],), (W.dtype, W.shape, u.dtype, u.shape)
    assert abs(float(np.linalg.norm(u.astype(np.float64))) - 1.0) < 1e-5, "u is not a unit vector"
    c = np.asarray(cols, np.int64)
    assert c.ndim == 1 and c.size and len(set(c.tolist())) == c.size and 0 <= c.min() and c.max() < W.shape[1], "columns not distinct or out of range"
    E = W.copy()
    E[:, c] = W[:, c] - np.float32(strength) * np.outer(u, u @ W[:, c])
    return E


def strength_matching(W: np.ndarray, cols_target, cols_ref, u: np.ndarray, strength_ref: float) -> float:
    """The strength at which the edit on cols_target has the Frobenius norm of the strength_ref edit on cols_ref."""
    p = u.astype(np.float64) @ W.astype(np.float64)
    t, r = (p[np.asarray(cols_target)] ** 2).sum(), (p[np.asarray(cols_ref)] ** 2).sum()
    assert t > 0, "the target columns carry no component along u"
    return float(strength_ref * np.sqrt(r / t))


# ------------------------------------------------------------------------------------------ checks on tiny tensors
def selfcheck() -> dict:
    from infra.neurons.toy import toy_model
    rng, out = np.random.default_rng(0), {}
    P, L, W = 200, 3, 7
    X = torch.tensor(rng.standard_t(2, (P, L, W)) * rng.uniform(0.1, 5, (1, L, W)), dtype=torch.float32)
    abar = X.mean(0)
    mc = mean_check(X, abar)
    assert mc["pass"] and mc["failing_input_failed"], mc
    tab, idx = tables(X, abar)
    for n in (P, P - 1):
        assert np.allclose(median_table(X[:n]).numpy(), np.median(X[:n].numpy(), 0), atol=1e-6), n
    Xn = X.numpy()
    assert all(np.array_equal(tab[f"res{r}"].numpy(), np.array([[Xn[idx[i, l, k], l, k] for k in range(W)] for l in range(L)])) for i, r in enumerate(SEEDS))
    const = resample_tables(abar[None].expand(P, L, W).contiguous(), idx)
    assert torch.equal(const[0], abar) and not torch.equal(resample_tables((2 * abar)[None].expand(P, L, W).contiguous(), idx)[0], abar)
    out["values"] = "mean = X.mean(0) (the half mean fails); median = numpy's; resample draws reproducible; a constant capture resamples to itself"
    model = toy_model("olmo3")
    layers = list(model.model.layers)
    toks = np.arange(97 * 3) % 97
    unit = C.pole_unit("L03N5+")
    kw = dict(tokens=toks, length=None, bos=1, batch=4, hw=97, device="cpu")
    pos = np.array([9, 20, 33, 50, 61, 80])
    base = readout(model, pos, unit, None, **kw)
    S = [(0, 1), (1, 2), (2, 3), (2, 4)]
    ident = readout(model, pos, unit, written([], "mean", tab, L, "cpu", identity=True), **kw)
    assert np.array_equal(ident["a"], base["a"]), "the identity arm moved the readout"
    w = readout(model, pos, unit, written(S, "res1", tab, L, "cpu"), **kw)
    m = readout(model, pos, unit, written(S, "res1", tab, L, "cpu"), at="marked", **kw)
    assert not np.allclose(w["a"], base["a"]) and not np.allclose(m["a"], base["a"]) and not np.allclose(w["a"], m["a"])
    x, mark = C.pack(toks, pos, None, 1, 97, "cpu")
    with C.upto_layer(model.model, 3), replaced(layers, written(S, "zero", tab, L, "cpu"), pos=mark) as rec:
        C.forward(model, x, False)
    assert rec["calls"] == 3
    wr, seen = written(S, "res2", tab, L, "cpu"), {}
    with replaced(layers, wr, start=1), C.mlp_tap(layers, lambda l, a: seen.__setitem__(l, a.float())):
        C.forward(model, x, False)
    assert all(torch.equal(seen[l][:, 1:, ix], val[None, None].expand(len(pos), seen[l].shape[1] - 1, -1)) for l, (ix, val) in wr.items()), \
        "a layer received another layer's values"
    with C.upto_layer(model.model, 3), added(layers, 0, 1, 5.0):
        C.forward(model, x, False)
    out["write"] = "identity arm leaves a_P exactly; every-position and marked-token writes move it, differently; the post-hook saw every write"
    with heads_zeroed(layers, {1: [0, 2]}, 4, 8) as hz:
        C.forward(model, x, False)
    assert hz["calls"] == 4
    f = fall([1.0, 2.0, -1.0], [0.5, 2.0, 0.0])
    assert f["mean"] == 0.25 and f["n_pos"] == 2 and cancelled(0.3, 0.2, 5) and not cancelled(0.5, 0.2, 5) and cancelled(0.5, 0.0, 2)
    Wm = rng.normal(0, 1, (6, 5)).astype(np.float32)
    u = rng.normal(0, 1, 6).astype(np.float32)
    u /= np.linalg.norm(u)
    E = edit_columns(Wm, [1, 3], u, 1.0)
    assert np.allclose(u @ E[:, [1, 3]], 0, atol=1e-5) and np.array_equal(E[:, [0, 2, 4]], Wm[:, [0, 2, 4]])
    s = strength_matching(Wm, [0], [1, 3], u, 1.0)
    assert np.isclose(abs(s) * abs(u @ Wm[:, 0]), np.sqrt(((u @ Wm[:, [1, 3]]) ** 2).sum()), rtol=1e-5)
    out["edit"] = "a strength-1 edit removes u from the edited columns and leaves the rest; the matched strength equalizes the Frobenius norms"
    return out
