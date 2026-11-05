"""Capture: hooks on the MLP input, the attention weights and the attention output, and the per-context attribution A with its coefficient c, for
OLMo 3 (and OLMo 2), Gemma 3 and Qwen 3 through one adapter.

Replaces (logic moved here, formulas unchanged): unite_route (pack, upto_layer, capture, cap_rows, Rows, coefficients, attribution, term_gu,
source_terms, neuron_sum, completeness), instruments_adapter (Adapter, Rows, capture, gelu_tanh_grad, coefficients, unit_terms, direct_A,
coefficients_c, completeness, background_mean_a, capture_background), reuse_ablate.direct_A and background_mean_a, instruments_linear (c_error, the
c check), instruments_values.capture_background, mechanics (tap, attn_tap, o_tap), neurons_harvest (text_tower, forward, act_name, parse_pole,
pole_id) and neuron_rw_core (norm_eps, norm_gain, norm_gain_exact, inv_rms).

Three facts per architecture, read from the module tree:
  olmo3, olmo2  the MLP reads h_L itself; attention adds post_attention_layernorm(attn); the MLP adds post_feedforward_layernorm(mlp).
  gemma3        the MLP reads pre_feedforward_layernorm(h_L); attention adds post_attention_layernorm(attn); the MLP adds post_feedforward_layernorm(mlp).
  qwen3         the MLP reads post_attention_layernorm(h_L); attention adds self_attn's output; the MLP adds its own output (s_l = 1).
For neuron k of layer l < L and the pole P of neuron n at layer L, sign sigma, with r_L = 1 / rms of the pre-MLP norm's input (1 without one):
    A_k(x) = sigma a_k(x) s_l(x) [c_g(x) r_L(x) G'.d_k + c_u(x) r_L(x) U'.d_k],   G' = G gamma_pre,  d_k = gamma_post_l W_down_l[:, k],
c_g = act'(g) u, c_u = act(g), s_l = 1 / rms of the post-MLP norm's input. c is the same sum with every a_k set to 1, so A = a c.
Completeness: r_L (G'.(embedding + sum of attention and MLP terms)) equals g; its failing input reads the columns from the next layer (shift 1).
The selfcheck runs on toy.toy_model(), a tiny decoder in plain torch with the module names of the three families.
Fail loud: no try/except, no fallback; asserts carry their reason.
"""
from __future__ import annotations

import contextlib
import math
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCH = {"olmo3": {"attn_out": "post_attention_layernorm", "post_mlp_norm": "post_feedforward_layernorm", "pre_mlp_norm": None},
        "olmo2": {"attn_out": "post_attention_layernorm", "post_mlp_norm": "post_feedforward_layernorm", "pre_mlp_norm": None},
        "gemma3": {"attn_out": "post_attention_layernorm", "post_mlp_norm": "post_feedforward_layernorm", "pre_mlp_norm": "pre_feedforward_layernorm"},
        "qwen3": {"attn_out": "self_attn", "post_mlp_norm": None, "pre_mlp_norm": "post_attention_layernorm"}}
MLP = ("gate_proj", "up_proj", "down_proj", "act_fn")
GELU_K = math.sqrt(2.0 / math.pi)
C_TOL = 1e-5
POLE_RE = re.compile(r"^L(\d+)N(\d+)([+-])$")


# ------------------------------------------------------------------------------------------ names and norms
def parse_pole(p: str) -> tuple:
    m = POLE_RE.match(p)
    assert m, f"bad pole id {p!r}"
    return int(m[1]), int(m[2]), "+-".index(m[3])


def pole_id(layer: int, neuron: int, sign: int) -> str:
    return f"L{layer:02d}N{neuron}{'+-'[sign]}"


def pole_unit(pole: str) -> dict:
    L, n, s = parse_pole(pole)
    return {"unit": pole, "layer": L, "terms": [{"n": n, "sign": 1.0 if s == 0 else -1.0, "w": 1.0}]}


def norm_eps(norm) -> float:
    for k in ("eps", "variance_epsilon"):
        if hasattr(norm, k):
            return float(getattr(norm, k))
    raise AssertionError(f"{type(norm).__name__} has neither eps nor variance_epsilon")


@torch.no_grad()
def norm_gain_exact(norm) -> torch.Tensor:
    """gamma with norm(x) = gamma x inv_rms(x) exactly: norm(ones) in fp32 times sqrt(1 + eps)."""
    one = torch.ones(1, norm.weight.shape[0], dtype=torch.float32, device=norm.weight.device)
    return norm(one)[0].float() * math.sqrt(1.0 + norm_eps(norm))


def inv_rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.rsqrt(x.float().pow(2).mean(-1) + eps)


def text_tower(model):
    tower = model.model.language_model if model.config.model_type in ("gemma3", "qwen3_5") else model.model
    assert hasattr(tower, "layers") and hasattr(tower, "norm"), type(tower).__name__
    return tower


def act_name(act) -> str:
    """Which function the module computes, measured on a grid (not read from a class name)."""
    x = torch.linspace(-8, 8, 321)
    y = act(x)
    if torch.allclose(y, F.silu(x), atol=1e-5):
        return "silu"
    assert torch.allclose(y, F.gelu(x, approximate="tanh"), atol=1e-5), f"activation {type(act).__name__} is neither silu nor gelu_tanh"
    return "gelu_tanh"


def forward(model, x, logits: bool):
    return model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=0 if logits else 1)


@contextlib.contextmanager
def upto_layer(tower, L: int):
    """The forward stops after layer L: nothing later can affect L's inputs."""
    full = tower.layers
    tower.layers = nn.ModuleList(list(full)[:L + 1])
    yield
    tower.layers = full


def pack(tokens, toks, length, bos, hw: int, device, pad: int = 0):
    """Right-padded ids ending at each global position: the harvest window's prefix cut to `length` tokens (None: the full prefix), BOS first when
    defined. Returns ids [N, S] and the marked position of each row."""
    rows = []
    for t in toks:
        t = int(t)
        start = t - t % hw if length is None else max(t - t % hw, t - length + 1)
        rows.append(([bos] if bos is not None else []) + np.asarray(tokens[start:t + 1]).astype(np.int64).tolist())
    x = torch.full((len(rows), max(map(len, rows))), pad, dtype=torch.long)
    for i, r in enumerate(rows):
        x[i, :len(r)] = torch.tensor(r, dtype=torch.long)
    return x.to(device), torch.tensor([len(r) - 1 for r in rows], device=device)


# ------------------------------------------------------------------------------------------ the adapter
class Adapter:
    """The module tree of one model: the three facts above, asserted (no bias, one activation, the layer count)."""

    def __init__(self, model, n_layers: int | None = None):
        self.arch = model.config.model_type
        assert self.arch in ARCH, f"no adapter for model_type {self.arch}"
        self.spec, self.tower = ARCH[self.arch], text_tower(model)
        self.layers = list(self.tower.layers)
        cfg = model.config.get_text_config()
        assert len(self.layers) == cfg.num_hidden_layers and (n_layers is None or len(self.layers) == n_layers), (len(self.layers), n_layers)
        self.hidden, self.width = int(cfg.hidden_size), int(self.layers[0].mlp.down_proj.weight.shape[1])
        for i, layer in enumerate(self.layers):
            assert all(hasattr(layer.mlp, n) for n in MLP), f"layer {i}: an MLP module is missing"
            for n in MLP[:3]:
                assert getattr(getattr(layer.mlp, n), "bias", None) is None, f"layer {i} mlp.{n} has a bias"
            for key in ("attn_out", "post_mlp_norm", "pre_mlp_norm"):
                if self.spec[key] is not None:
                    assert getattr(getattr(layer, self.spec[key]), "bias", None) is None, f"layer {i} {self.spec[key]} has a bias"
        acts = {act_name(l.mlp.act_fn) for l in self.layers}
        assert len(acts) == 1, f"layers use different activations: {acts}"
        self.act = acts.pop()
        self.d, self._gain = [None] * len(self.layers), {}

    def attn_out(self, l):
        return getattr(self.layers[l], self.spec["attn_out"])

    def norm(self, l, key):
        n = self.spec[key]
        return None if n is None else getattr(self.layers[l], n)

    def gain(self, l, key) -> torch.Tensor:
        if (l, key) not in self._gain:
            n, w = self.norm(l, key), self.layers[l].mlp.down_proj.weight
            self._gain[l, key] = norm_gain_exact(n) if n is not None else torch.ones(self.hidden, device=w.device, dtype=torch.float32)
        return self._gain[l, key]

    def column(self, l: int, shift: int = 0) -> torch.Tensor:
        """d [hidden, W] = gamma_post_l W_down; shift != 0 reads W_down from layer l + shift (the completeness gate's failing input)."""
        if shift:
            return self.gain(l, "post_mlp_norm")[:, None] * self.layers[(l + shift) % len(self.layers)].mlp.down_proj.weight.float()
        if self.d[l] is None:
            self.d[l] = self.gain(l, "post_mlp_norm")[:, None] * self.layers[l].mlp.down_proj.weight.float()
        return self.d[l]

    def inputs(self, L: int, n: int):
        m, g = self.layers[L].mlp, self.gain(L, "pre_mlp_norm")
        return m.gate_proj.weight[n].float() * g, m.up_proj.weight[n].float() * g

    def loads(self, L: int, n: int, shift: int = 0) -> list:
        """Per l < L: (G'.d_k, U'.d_k), each [W]."""
        G, U = self.inputs(L, n)
        return [(self.column(l, shift).T @ G, self.column(l, shift).T @ U) for l in range(L)]

    def coefficients(self, g, u):
        """c_g = act'(g) u, c_u = act(g)."""
        if self.act == "silu":
            sig = torch.sigmoid(g)
            return (sig + g * sig * (1 - sig)) * u, g * sig
        t = torch.tanh(GELU_K * (g + 0.044715 * g ** 3))
        return (0.5 * (1 + t) + 0.5 * g * (1 - t * t) * GELU_K * (1 + 3 * 0.044715 * g * g)) * u, F.gelu(g, approximate="tanh")


# ------------------------------------------------------------------------------------------ hooks
@torch.inference_mode()
def capture(ad: Adapter, model, toks, upto: int, gu_layers, *, tokens, length, bos, batch: int, hw: int, device) -> dict:
    """At each global position in `toks`, layers 0..upto: a [N, W] (act(g) u in fp32), s [N], the attention and MLP terms as added to the residual
    [N, d], and for `gu_layers` g, u [N, W] and r [N]; embedding [N, d]. Rows keep the order of `toks`."""
    layers, toks = ad.layers[:upto + 1], np.asarray(toks)
    acts = [l.mlp.act_fn for l in layers]
    order = np.argsort(toks % hw, kind="stable")
    out = {"a": {}, "g": {}, "u": {}, "s": {}, "r": {}, "attn": {}, "mlp": {}, "emb": []}
    for b0 in range(0, len(toks), batch):
        idx = order[b0:b0 + batch]
        x, pos = pack(tokens, toks[idx], length, bos, hw, device)
        rows = torch.arange(len(idx), device=device)
        at = lambda v: v[rows, pos].float()
        keep, fired = {}, []
        put = lambda k, l, v: out[k].setdefault(l, []).append(v)
        hs = [ad.tower.embed_tokens.register_forward_hook(lambda m, a, o: out["emb"].append(at(o)))]
        for l, layer in enumerate(layers):
            hs.append(layer.mlp.gate_proj.register_forward_hook(lambda m, a, o: keep.__setitem__("g", o)))
            hs.append(layer.mlp.up_proj.register_forward_hook(lambda m, a, o: keep.__setitem__("u", o)))

            def down(m, a, l=l):
                g, u = at(keep.pop("g")), at(keep.pop("u"))
                fired.append(l)
                put("a", l, acts[l](g) * u)
                if l in gu_layers:
                    put("g", l, g)
                    put("u", l, u)
            hs.append(layer.mlp.down_proj.register_forward_pre_hook(down))
            hs.append(ad.attn_out(l).register_forward_hook(lambda m, a, o, l=l: put("attn", l, at(o[0] if isinstance(o, tuple) else o))))
            post, pre = ad.norm(l, "post_mlp_norm"), ad.norm(l, "pre_mlp_norm")
            def on_out(m, a, o, l=l, e=norm_eps(post) if post is not None else None):
                put("s", l, inv_rms(at(a[0]), e) if e is not None else torch.ones(len(idx), device=device))
                put("mlp", l, at(o))
            hs.append((post if post is not None else layer.mlp).register_forward_hook(on_out))
            if l in gu_layers and pre is not None:
                hs.append(pre.register_forward_hook(lambda m, a, o, l=l, e=norm_eps(pre): put("r", l, inv_rms(at(a[0]), e))))
        with upto_layer(ad.tower, upto):
            forward(model, x, False)
        for h in hs:
            h.remove()
        assert fired == list(range(upto + 1)), f"MLP hooks fired for layers {fired}"
    inv = torch.as_tensor(np.argsort(order), device=device)
    res = {k: {l: torch.cat(v)[inv] for l, v in out[k].items()} for k in ("a", "g", "u", "s", "r", "attn", "mlp")}
    res["emb"] = torch.cat(out["emb"])[inv]
    for l in gu_layers:
        if l not in res["r"]:
            assert ad.norm(l, "pre_mlp_norm") is None, f"layer {l}: the pre-MLP norm did not fire"
            res["r"][l] = torch.ones(len(toks), device=res["emb"].device)
    return res


def cap_rows(cap: dict, idx) -> dict:
    ii = torch.as_tensor(np.asarray(idx), device=cap["emb"].device)
    return {**{k: {l: v[ii] for l, v in cap[k].items()} for k in ("a", "g", "u", "s", "r", "attn", "mlp")}, "emb": cap["emb"][ii]}


def background_a(ad: Adapter, model, positions, n_layers: int, **kw) -> torch.Tensor:
    """X [P, n_layers, W] fp32: every neuron's a at the marked token of each background position. Its mean over P is ā."""
    cap = capture(ad, model, np.asarray(positions), n_layers - 1, set(), **kw)
    return torch.stack([cap["a"][l] for l in range(n_layers)], 1)


@contextlib.contextmanager
def hooks(modules, fn, pre: bool):
    """fn(i, x) on each module's input (pre) or output (post); fn must return None (nothing is written)."""
    def mk(i):
        def on_in(m, a):
            assert fn(i, a[0]) is None, "a tap returned a value (it would replace the input)"

        def on_out(m, a, o):
            assert fn(i, o) is None, "a tap returned a value (it would replace the output)"
        return on_in if pre else on_out
    hs = [m.register_forward_pre_hook(mk(i)) if pre else m.register_forward_hook(mk(i)) for i, m in enumerate(modules)]
    yield
    for h in hs:
        h.remove()


def mlp_tap(layers, fn):
    """fn(layer, a) with a the down_proj input [B, S, W] (the model's own activation)."""
    return hooks([l.mlp.down_proj for l in layers], fn, True)


def attn_weights_tap(layers, fn):
    """fn(layer, (output, weights)): weights [B, H, S, S] under eager attention, None under sdpa (fn must refuse None)."""
    return hooks([l.self_attn for l in layers], fn, False)


def attn_out_tap(layers, fn):
    """fn(layer, z) with z the o_proj input [B, S, H D] (the heads' outputs before o_proj)."""
    return hooks([l.self_attn.o_proj for l in layers], fn, True)


# ------------------------------------------------------------------------------------------ attribution and its coefficient
def attribution(cap: dict, L: int, terms: list, W: int) -> torch.Tensor:
    """[N, L W]: sum over terms of w sign a s (c_g G'.d + c_u U'.d). terms: (w, sign, c_g, c_u, loads)."""
    N = cap["emb"].shape[0]
    if L == 0:
        return torch.zeros(N, 0, device=cap["emb"].device)
    parts = []
    for l in range(L):
        base = cap["a"][l] * cap["s"][l][:, None]
        parts.append(sum(w * sg * base * (cg[:, None] * lo[l][0][None] + cu[:, None] * lo[l][1][None]) for w, sg, cg, cu, lo in terms))
    return torch.cat(parts, 1)


def unit_terms(ad: Adapter, cap: dict, unit: dict, shift: int = 0) -> list:
    L = unit["layer"]
    idx = torch.tensor([t["n"] for t in unit["terms"]], device=cap["emb"].device)
    g, u, r = cap["g"][L][:, idx], cap["u"][L][:, idx], cap["r"][L]
    out = []
    for i, t in enumerate(unit["terms"]):
        cg, cu = ad.coefficients(g[:, i], u[:, i])
        out.append((t["w"], t["sign"], cg * r, cu * r, ad.loads(L, t["n"], shift)))
    return out


def direct_A(ad: Adapter, cap: dict, unit: dict) -> torch.Tensor:
    """[N, L W]: the per-context direct attribution of the unit's activation to every upstream neuron."""
    return attribution(cap, unit["layer"], unit_terms(ad, cap, unit), ad.width)


def ones_cap(cap: dict, L: int, shift: int = 0) -> dict:
    return {"a": {l: torch.ones_like(cap["a"][l]) for l in range(L)}, "s": {l: cap["s"][(l + shift) % L] for l in range(L)}, "emb": cap["emb"]}


def c_error(A, a, c) -> float:
    return float((A - a * c).abs().max() / A.abs().max().clamp_min(1e-30))


@torch.inference_mode()
def coefficient(ad: Adapter, cap: dict, unit: dict, A: torch.Tensor) -> tuple:
    """c [N, L W] (the attribution with a = 1) and its check: max |A - a c| / max |A| <= 1e-5; failing input c with the loads from the next layer."""
    L = unit["layer"]
    c = attribution(ones_cap(cap, L), L, unit_terms(ad, cap, unit), ad.width)
    a = torch.cat([cap["a"][l] for l in range(L)], 1)
    err = c_error(A, a, c)
    fail = c_error(A, a, attribution(ones_cap(cap, L), L, unit_terms(ad, cap, unit, shift=1), ad.width))
    assert err <= C_TOL, (unit["unit"], err, "A is not a c")
    return c, {"value": err, "failing_input": fail, "tol": C_TOL, "failing_input_failed": fail > C_TOL}


def completeness(ad: Adapter, cap: dict, L: int, n: int, shift: int = 0) -> dict:
    """|r_L G'.(embedding + attention + MLP terms) - g| and the same for u, each over the pole's max |g| or |u| at these contexts."""
    G, U = ad.inputs(L, n)
    g_m = torch.zeros(cap["emb"].shape[0], device=cap["emb"].device)
    u_m = g_m.clone()
    for l, (lg, lu) in enumerate(ad.loads(L, n, shift)):
        g_m, u_m = g_m + cap["s"][l] * (cap["a"][l] @ lg), u_m + cap["s"][l] * (cap["a"][l] @ lu)
    g_hat = g_m + sum(cap["attn"][l] @ G for l in range(L + 1)) + cap["emb"] @ G
    u_hat = u_m + sum(cap["attn"][l] @ U for l in range(L + 1)) + cap["emb"] @ U
    r, g, u = cap["r"][L], cap["g"][L][:, n], cap["u"][L][:, n]
    return {"err_g": ((r * g_hat - g).abs() / g.abs().max()).cpu().numpy(), "err_u": ((r * u_hat - u).abs() / u.abs().max()).cpu().numpy()}


# ------------------------------------------------------------------------------------------ checks on tiny tensors
def selfcheck() -> dict:
    from infra.neurons.toy import toy_model
    out = {}
    g = torch.linspace(-6, 6, 241, dtype=torch.float64, requires_grad=True)
    (dg,) = torch.autograd.grad(F.gelu(g, approximate="tanh").sum(), g)
    toks = np.arange(97 * 3) % 97
    for arch in ("olmo3", "qwen3", "gemma3"):
        model = toy_model(arch)
        ad = Adapter(model)
        if arch == "gemma3":
            e = float((ad.coefficients(g.detach(), torch.ones_like(g))[0] - dg).abs().max())
            assert e < 1e-12, e
        pos = np.array([5, 17, 40, 63, 70, 95])
        L, n = 3, 7
        cap = capture(ad, model, pos, L, {L}, tokens=toks, length=None, bos=None, batch=4, hw=97, device="cpu")
        x, mark = pack(toks, pos, None, None, 97, "cpu")
        own = {}
        with mlp_tap(ad.layers, lambda l, a: own.__setitem__(l, a[torch.arange(len(pos)), mark].float())):
            forward(model, x, False)
        e_a = float((own[L] - cap["a"][L]).abs().max())
        assert e_a < 1e-5, (arch, e_a, "a recomputed is not the down_proj input")
        ok, bad = completeness(ad, cap, L, n), completeness(ad, cap, L, n, shift=1)
        assert ok["err_g"].max() < 1e-4 and ok["err_u"].max() < 1e-4 and bad["err_g"].max() > 1e-2, (arch, ok["err_g"].max(), bad["err_g"].max())
        unit = pole_unit(pole_id(L, n, 1))
        A = direct_A(ad, cap, unit)
        c, rec = coefficient(ad, cap, unit, A)
        assert rec["failing_input_failed"] and A.shape == (len(pos), L * ad.width), (arch, rec)
        out[arch] = f"a = down_proj input to {e_a:.0e}; completeness {ok['err_g'].max():.1e} (wrong layer {bad['err_g'].max():.2f}); A = a c to {rec['value']:.1e}"
    model = toy_model("olmo3")
    ad = Adapter(model)
    seen = {}
    x = torch.tensor([[1, 2, 3, 4, 5]])
    with attn_weights_tap(ad.layers, lambda l, o: seen.__setitem__(("w", l), tuple(o[1].shape))), \
            attn_out_tap(ad.layers, lambda l, z: seen.__setitem__(("z", l), tuple(z.shape))):
        forward(model, x, False)
    assert seen[("w", 0)] == (1, 4, 5, 5) and seen[("z", 3)] == (1, 5, 32), seen
    out["taps"] = "attention weights [B, H, S, S] and the o_proj input [B, S, H D] read at every layer"
    assert parse_pole("L04N802+") == (4, 802, 0) and pole_id(4, 802, 0) == "L04N802+"
    return out
