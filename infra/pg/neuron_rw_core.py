"""NEURONRW core (studies/neuronrw/SCHEMA.md v1): push poles' W_down columns into the residual stream, read what the
model writes, and measure the direct path of one neuron's write.

The object (as in NEURONOFF): a = act(g) * u, the input of `mlp.down_proj`, one coordinate per neuron; a pole is
(layer, neuron, sign). u_i = W_down[:, i] / ||W_down[:, i]||_2 (fp32, from the model's bf16 weight); the pole's
written direction is w = sign * u_i.

`ResidualSteer` is a forward hook on the decoder layer module itself, so it edits the layer's output: the residual
stream after the residual add, which follows `post_feedforward_layernorm` in Gemma 3 and Olmo 3 (Qwen 3 has no
post-MLP norm; its residual add follows the MLP directly). HF modeling code (transformers 5.9.0), the decoder layer
forward ends:
    gemma3:  hidden_states = self.mlp(hidden_states)
             hidden_states = self.post_feedforward_layernorm(hidden_states)
             hidden_states = residual + hidden_states
    olmo3:   hidden_states = self.mlp(hidden_states)
             hidden_states = self.post_feedforward_layernorm(hidden_states)
             hidden_states = residual + hidden_states
    qwen3:   hidden_states = self.mlp(hidden_states)
             hidden_states = residual + hidden_states
`placement(model, layer)` locates these module names in the loaded model and fails loud when they are missing;
`placement_check(model, layer, ids)` also runs one forward and reads the order in which the layer's children ran:
the post-MLP norm (Gemma 3, Olmo 3) or the MLP (Qwen 3) must be the last child before the hook point.

The hook (SCHEMA §2) holds one row spec per batch row: (layer or None, w or None, alpha_abs), alpha_abs = alpha * RMS_l
(SCHEMA conventions). On every call at a hooked layer it copies the layer output to fp32, adds alpha_abs_b * w_b to
row b (0 for a row steered at another layer or at none) at every sequence position >= `start` (positions counted
across the forwards of one `with` block, so cached generation step k is position P + k), and casts back to the model
dtype. It runs its add on every call, including alpha 0, so alpha = 0 exercises the whole add-and-cast path and must
reproduce the unhooked logits exactly. Directions: `pole_direction` (sign * u_i), `random_direction` (a seeded unit
Gaussian), `orthogonal_direction` (a seeded unit direction orthogonal to the effective unembeddings of given tokens).

Also here: per-layer residual RMS on a text sample (b), the vocabulary projection of a pole (c), the direct-effect
readout of one neuron's write at given positions for the self-repair ratio (d), batched steered sampling with each
row's mean NLL under the unhooked model (e), and the one JSON-lines reader (f), which splits on "\\n" only.

Fail loud: no try/except, no fallback; asserts carry their reason.
"""
from __future__ import annotations

import contextlib
import json
import math
import pathlib

import numpy as np
import torch
import torch.nn.functional as F

from infra.pg import neuron_off_core as C
from infra.pg.neurons_harvest import text_tower

SIGNS = (1, -1)
POST_MLP_NORM = {"gemma3": "post_feedforward_layernorm", "olmo3": "post_feedforward_layernorm", "qwen3": None}
LAST_CHILD = {"gemma3": "post_feedforward_layernorm", "olmo3": "post_feedforward_layernorm", "qwen3": "mlp"}
SCORE_POSITIONS = 2048        # rows x positions per fp32 log-softmax when scoring samples
VOCAB_CHUNK = 32768           # W_U rows per fp32 matmul


# ------------------------------------------------------------------------------------------ (f) JSON lines
def jsonl(text: str) -> list:
    """JSON lines split on "\\n" only: str.splitlines() also splits on U+2028/U+2029, which JSON allows raw inside a
    string (the parent verdict file has them)."""
    return [json.loads(x) for x in text.split("\n") if x.strip()]


def read_jsonl(path) -> list:
    return jsonl(pathlib.Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------ placement
def model_type(model) -> str:
    mt = model.config.model_type
    assert mt in POST_MLP_NORM, f"model_type {mt!r} not in {sorted(POST_MLP_NORM)}"
    return mt


def d_model(model) -> int:
    return text_tower(model).norm.weight.shape[0]


def module_name(model, module) -> str:
    names = [n for n, m in model.named_modules() if m is module]
    assert len(names) == 1, f"module found under {len(names)} names"
    return names[0]


def placement(model, layer: int) -> dict:
    """The hook module (the decoder layer) and its post-MLP norm, by qualified name in the loaded model."""
    mt = model_type(model)
    layers = text_tower(model).layers
    assert 0 <= layer < len(layers), f"layer {layer} out of range 0..{len(layers) - 1}"
    children = dict(layers[layer].named_children())
    assert "mlp" in children and hasattr(children["mlp"], "down_proj"), f"layer {layer} has no mlp.down_proj"
    norm = POST_MLP_NORM[mt]
    if norm is None:
        assert "post_feedforward_layernorm" not in children, f"{mt} layer {layer} has a post_feedforward_layernorm"
    else:
        assert norm in children, f"{mt} layer {layer}: no child {norm!r} (children {sorted(children)})"
    return {"model_type": mt, "hook_module": module_name(model, layers[layer]),
            "post_mlp_norm": None if norm is None else module_name(model, children[norm]),
            "expected_last_child": LAST_CHILD[mt]}


@torch.no_grad()
def placement_check(model, layer: int, ids: torch.Tensor) -> dict:
    """placement() plus the order in which the layer's direct children ran during one forward of `ids`;
    pass when the last child before the layer's own output hook is the expected one."""
    p = placement(model, layer)
    lyr = text_tower(model).layers[layer]
    order, handles = [], []
    for name, child in lyr.named_children():
        handles.append(child.register_forward_hook(lambda m, a, o, name=name: order.append(name)))
    handles.append(lyr.register_forward_hook(lambda m, a, o: order.append("<layer output>")))
    ids = ids.to(model.device)
    model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1)
    for h in handles:
        h.remove()
    assert order.count("<layer output>") == 1, f"layer {layer} output hook fired {order.count('<layer output>')} times"
    last = order[order.index("<layer output>") - 1]
    return {**p, "layer": layer, "call_order": order, "last_child": last, "pass": last == p["expected_last_child"]}


# ------------------------------------------------------------------------------------------ directions
@torch.no_grad()
def w_down_column(model, layer: int, neuron: int) -> torch.Tensor:
    w = text_tower(model).layers[layer].mlp.down_proj.weight
    assert 0 <= neuron < w.shape[1], f"neuron {neuron} out of range 0..{w.shape[1] - 1}"
    return w[:, neuron].float()


def pole_direction(model, layer: int, neuron: int, sign: int) -> torch.Tensor:
    """w = sign * W_down[:, i] / ||W_down[:, i]||_2, fp32, on the model's device."""
    assert sign in SIGNS, f"sign must be +1 or -1, got {sign!r}"
    col = w_down_column(model, layer, neuron)
    n = col.norm()
    assert n > 0, f"L{layer}N{neuron}: zero W_down column"
    return col / n * sign


def random_direction(model, seed: int) -> torch.Tensor:
    """SPEC §6 G-floor-dir: numpy default_rng(seed).standard_normal(d), normalized, fp32."""
    v = torch.from_numpy(np.random.default_rng(seed).standard_normal(d_model(model))).float()
    return (v / v.norm()).to(model.device)


@torch.no_grad()
def orthogonal_direction(model, token_ids: list, seed: int) -> torch.Tensor:
    """A seeded unit direction orthogonal to gain_final * W_U[v] for every v in token_ids (the tokens' effective
    unembeddings: its direct logit effect on those tokens is 0)."""
    E = final_norm_gain(model)[None, :] * unembedding(model)[torch.tensor(token_ids, device=model.device)].float()
    q, _ = torch.linalg.qr(E.T.double())
    v = random_direction(model, seed).double()
    v = v - q @ (q.T @ v)
    v = (v / v.norm()).float()
    assert float((E @ v).abs().max() / E.norm(dim=1).max()) < 1e-5, "orthogonal direction is not orthogonal"
    return v


# ------------------------------------------------------------------------------------------ (a) the hook
class ResidualSteer:
    """Forward hooks on the decoder layers named by the row specs. rows: one (layer or None, w or None, alpha_abs)
    per batch row; a row with layer None must have alpha_abs 0 and receives no add. `calls` counts forwards (calls
    of the first hooked layer); `n_edited` counts (row, position) pairs steered since the `with` block opened;
    `realized_cos[b]` = cos(bf16(h + v) - h, w) at position `start` in the first forward (None at alpha 0)."""

    fire = None                     # neuron_off_core.next_token reads ablator.fire; a steer has no firing mask

    def __init__(self, model, rows: list, start: int):
        assert rows, "no rows"
        assert start >= 0, f"start {start} < 0"
        d, dev = d_model(model), model.device
        layers = sorted({r[0] for r in rows if r[0] is not None})
        self.placement = {l: placement(model, l) for l in layers}
        self.delta = {}
        for l in layers:
            rows_l = []
            for layer, w, a in rows:
                assert math.isfinite(a), f"alpha_abs {a} is not finite"
                if layer is None:
                    assert w is None and a == 0.0, "a row with no layer must have no direction and alpha 0"
                if layer == l:
                    assert w.shape == (d,) and w.dtype == torch.float32, f"direction must be fp32 [{d}]"
                    rows_l.append(a * w.to(dev))
                else:
                    rows_l.append(torch.zeros(d, dtype=torch.float32, device=dev))
            self.delta[l] = torch.stack(rows_l)                                    # [B, d]
        self.dirs = [None if w is None else w.to(dev) for _, w, _ in rows]
        self.realized_cos = [None] * len(rows)          # cos(realized change, w) at position `start`, first forward
        self.n_rows = len(rows)
        self.rows_at = {l: sum(r[0] == l for r in rows) for l in layers}
        self.layer_of = [r[0] for r in rows]
        self.modules = {l: text_tower(model).layers[l] for l in layers}
        self.start, self.handles = start, []
        self.offset = {l: 0 for l in layers}
        self.n_calls = {l: 0 for l in layers}
        self.n_edited = 0

    @property
    def calls(self) -> int:
        return self.n_calls[min(self.n_calls)] if self.n_calls else 0

    def __enter__(self):
        assert not self.handles, "hooks already registered"
        self.offset = {l: 0 for l in self.offset}
        self.n_edited = 0
        self.handles = [m.register_forward_hook(lambda mod, a, o, l=l: self._hook(l, o)) for l, m in self.modules.items()]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _hook(self, l, out):
        h = out[0] if isinstance(out, tuple) else out
        B, T = h.shape[:2]
        assert B == self.n_rows, f"batch {B} rows, steer built for {self.n_rows}"
        hf = h.to(torch.float32, copy=True)
        mask = (self.offset[l] + torch.arange(T, device=h.device)) >= self.start
        hf[:, mask] += self.delta[l][:, None, :]
        h2 = hf.to(h.dtype)
        j = self.start - self.offset[l]
        if self.n_calls[l] == 0 and 0 <= j < T:                 # SCHEMA §3.4 realized_cos
            dh = h2[:, j].float() - h[:, j].float()
            for b in range(B):
                if self.layer_of[b] == l and self.dirs[b] is not None and float(dh[b].norm()) > 0:
                    self.realized_cos[b] = float(dh[b] @ self.dirs[b] / dh[b].norm())
        self.n_edited += self.rows_at[l] * int(mask.sum())
        self.offset[l] += T
        self.n_calls[l] += 1
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2


def steer_one(model, layer: int, w: torch.Tensor, alpha_abs: float, start: int, n: int = 1) -> ResidualSteer:
    """n identical rows steered at one layer."""
    return ResidualSteer(model, [(layer, w, alpha_abs)] * n, start)


@torch.no_grad()
def logits_with(model, ids: torch.Tensor, hook=None) -> torch.Tensor:
    """Full-sequence logits (model dtype) with `hook` (a ResidualSteer or PoleAblator, or None) active."""
    ids = ids.to(model.device)
    with hook if hook is not None else contextlib.nullcontext():
        return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits


# ------------------------------------------------------------------------------------------ (b) residual RMS
@torch.no_grad()
def residual_rms(model, windows: list, exclude_first: int) -> dict:
    """SCHEMA §3.3 rms.json body: per decoder layer l, over every position p >= exclude_first of every window ([1, T]
    id tensors), with h_l the layer's output (the steering hook point) in fp32:
      rms = sqrt(mean over positions p and coordinates j of h_l[p, j]^2)   (per-coordinate RMS)
      mean_norm, median_norm = mean and median of ||h_l[p]||_2.
    Units: residual-stream coordinates; alpha * rms * w has L2 norm alpha * rms."""
    layers = text_tower(model).layers
    norms = {i: [] for i in range(len(layers))}
    handles = []
    for i, lyr in enumerate(layers):
        def grab(m, a, o, i=i):
            h = o[0] if isinstance(o, tuple) else o
            norms[i].append(h[0, exclude_first:].float().norm(dim=-1).double().cpu())
        handles.append(lyr.register_forward_hook(grab))
    for ids in windows:
        assert ids.shape[0] == 1 and ids.shape[1] > exclude_first, f"window shape {tuple(ids.shape)}"
        ids = ids.to(model.device)
        model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1)
    for h in handles:
        h.remove()
    d, out = d_model(model), []
    for i in range(len(layers)):
        assert len(norms[i]) == len(windows), f"layer {i} hook fired {len(norms[i])} times for {len(windows)} windows"
        x = torch.cat(norms[i])
        out.append({"layer": i, "rms": float((x.pow(2).sum() / (x.numel() * d)).sqrt()), "mean_norm": float(x.mean()),
                    "median_norm": float(x.median())})
    return {"exclude_first": exclude_first, "n_positions": int(x.numel()), "d_model": d, "layers": out}


# ------------------------------------------------------------------------------------------ norms and unembedding
def norm_eps(norm) -> float:
    for k in ("eps", "variance_epsilon"):
        if hasattr(norm, k):
            return float(getattr(norm, k))
    raise AssertionError(f"{type(norm).__name__} has neither eps nor variance_epsilon")


@torch.no_grad()
def norm_gain(norm) -> torch.Tensor:
    """SCHEMA §3.3: norm(ones(d)) in fp32 (Gemma's 1 + weight, Qwen's and Olmo's weight, times 1/sqrt(1 + eps))."""
    return norm(torch.ones(1, norm.weight.shape[0], dtype=torch.float32, device=norm.weight.device))[0].float()


def norm_gain_exact(norm) -> torch.Tensor:
    """gamma with norm(x) = gamma * x * inv_rms(x) exactly: norm_gain times sqrt(1 + eps)."""
    return norm_gain(norm) * math.sqrt(1.0 + norm_eps(norm))


def inv_rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    """1 / sqrt(mean(x^2) + eps) over the last axis, fp32."""
    return torch.rsqrt(x.float().pow(2).mean(-1) + eps)


def final_norm_gain(model) -> torch.Tensor:
    return norm_gain(text_tower(model).norm)


def unembedding(model) -> torch.Tensor:
    head = model.get_output_embeddings()
    assert getattr(head, "bias", None) is None, "lm_head has a bias"
    return head.weight


def softcap(model, logits: torch.Tensor) -> torch.Tensor:
    """The model's final_logit_softcapping (cap * tanh(logits / cap)) when its config sets one (SPEC §2.3)."""
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    return logits if cap is None else cap * torch.tanh(logits / cap)


@torch.no_grad()
def unembed(model, x: torch.Tensor) -> torch.Tensor:
    """W_U @ x for x [K, d] in fp32 -> [K, V], VOCAB_CHUNK rows of W_U at a time."""
    W = unembedding(model)
    x = x.float().to(W.device)
    return torch.cat([x @ W[r:r + VOCAB_CHUNK].float().T for r in range(0, W.shape[0], VOCAB_CHUNK)], 1)


# ------------------------------------------------------------------------------------------ (c) vocab projection
@torch.no_grad()
def vocab_projection(model, tok, poles: list, attested_ids: torch.Tensor, k: int = 20) -> dict:
    """SCHEMA §3.3 projection lines without the pole fields: {pole id: {"w_down_norm", "top", "bottom", "top_full",
    "bottom_full"}} from the fp32 scores W_U @ (gain * w), gain = final_norm(ones), w = sign * u_i; top/bottom over
    `attested_ids` (a 1-D id tensor), *_full over the whole vocabulary; entries {"id", "str": tok.decode([id]),
    "logit"}. poles = [(pole id, layer, neuron, sign)]. The scores are a direction's projection, not a position's
    logits: no softcap."""
    g = final_norm_gain(model)
    keep = torch.zeros(unembedding(model).shape[0], dtype=torch.bool, device=g.device)
    keep[attested_ids.to(g.device)] = True

    def entries(vals, ids):
        return [{"id": int(i), "str": tok.decode([int(i)]), "logit": float(v)} for v, i in zip(vals, ids)]
    out = {}
    for pid, l, n, s in poles:
        scores = unembed(model, (g * pole_direction(model, l, n, s))[None])[0]
        inf = torch.tensor(float("inf"), device=scores.device)
        top, bot = torch.where(keep, scores, -inf).topk(k), torch.where(keep, scores, inf).topk(k, largest=False)
        tf, bf = scores.topk(k), scores.topk(k, largest=False)
        out[pid] = {"w_down_norm": float(w_down_column(model, l, n).norm()),
                    "top": entries(top.values, top.indices), "bottom": entries(bot.values, bot.indices),
                    "top_full": entries(tf.values, tf.indices), "bottom_full": entries(bf.values, bf.indices)}
    return out


# ------------------------------------------------------------------------------------------ (d) direct effect
def nll_rows(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """-log softmax(logits)[target] per row, fp32."""
    return -F.log_softmax(logits.float(), -1).gather(-1, targets.to(logits.device)[:, None])[:, 0]


@torch.no_grad()
def repair_readout(model, ids: torch.Tensor, positions: list, targets: list, layer: int, neuron: int) -> list:
    """SCHEMA §3.3 repair context fields from one clean forward of ids ([1, T]) at `positions` (targets = the next
    token at each). Per position, fp32:
      a_ours           the clean a_i (down_proj input) there;
      clean_nll_ours   the model's own NLL of the target (its logits at that position);
      delta_r          the layer's residual contribution minus the same with a_i := 0 at that position only:
                       Qwen 3 a_i * W_down[:, i]; Gemma 3, Olmo 3 post_feedforward_layernorm(y) -
                       post_feedforward_layernorm(y - a_i * W_down[:, i]), y the clean down_proj output, each norm
                       recomputed (the module applied to fp32 input);
      h, s             the final residual (final-norm input) and s = 1 / sqrt(mean(h^2) + eps), final_rms = sqrt(mean h^2);
      clean_nll_manual NLL from W_U @ (gamma * h * s) (gamma = norm_gain_exact): the frozen-scale path on the clean
                       residual, which must agree with clean_nll_ours (G-repair-fit);
      direct_nll_frozen  NLL from W_U @ (gamma * (h - delta_r) * s): the clean final-norm scale kept;
      direct_nll_renorm  NLL from W_U @ final_norm(h - delta_r): the final norm recomputed;
      direct_dnll_frozen, direct_dnll_renorm = each minus clean_nll_manual; delta_r_norm = ||delta_r||_2;
      clean_nll_manual_early  the same frozen-scale path applied to the residual entering decoder layer n_layers - 2
                       instead of the final norm's input (G-repair-fit's registered failing input, SPEC §6).
    Every manual path applies the config's final_logit_softcapping when set (SPEC §2.3)."""
    assert ids.shape[0] == 1 and len(positions) == len(targets) > 0, "a batch of 1 and one target per position"
    tower = text_tower(model)
    lyr = tower.layers[layer]
    post = POST_MLP_NORM[model_type(model)]
    cap, handles = {}, []
    handles.append(lyr.mlp.down_proj.register_forward_pre_hook(lambda m, a: cap.__setitem__("a", a[0][0, :, neuron].float())))
    handles.append(tower.norm.register_forward_pre_hook(lambda m, a: cap.__setitem__("h", a[0][0].float())))
    handles.append(tower.layers[len(tower.layers) - 2].register_forward_pre_hook(
        lambda m, a: cap.__setitem__("early", a[0][0].float())))
    if post:
        handles.append(getattr(lyr, post).register_forward_pre_hook(lambda m, a: cap.__setitem__("y", a[0][0].float())))
    ids = ids.to(model.device)
    pos = torch.tensor(positions, device=model.device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=pos).logits[0]
    for h in handles:
        h.remove()
    tgt = torch.tensor(targets, device=model.device)
    a, h = cap["a"][pos], cap["h"][pos]
    col = w_down_column(model, layer, neuron)
    removed = a[:, None] * col[None, :]
    if post:
        norm = getattr(lyr, post)
        y = cap["y"][pos]
        delta_r = norm(y) - norm(y - removed)
    else:
        delta_r = removed
    s = inv_rms(h, norm_eps(tower.norm))
    g = norm_gain_exact(tower.norm)
    K = len(positions)
    e = cap["early"][pos]
    x = torch.cat([g * h * s[:, None], g * (h - delta_r) * s[:, None], tower.norm(h - delta_r).float(),
                   g * e * inv_rms(e, norm_eps(tower.norm))[:, None]])
    nll = nll_rows(softcap(model, unembed(model, x)), tgt.repeat(4)).cpu()
    clean_manual, frozen, renorm, early = nll[:K], nll[K:2 * K], nll[2 * K:3 * K], nll[3 * K:]
    own = nll_rows(logits, tgt).cpu()
    return [{"a_ours": float(a[k]), "clean_nll_ours": float(own[k]), "clean_nll_manual": float(clean_manual[k]),
             "direct_nll_frozen": float(frozen[k]), "direct_nll_renorm": float(renorm[k]),
             "direct_dnll_frozen": float(frozen[k] - clean_manual[k]), "direct_dnll_renorm": float(renorm[k] - clean_manual[k]),
             "delta_r_norm": float(delta_r[k].norm()), "final_rms": float(h[k].pow(2).mean().sqrt()),
             "clean_nll_manual_early": float(early[k])} for k in range(K)]


# ------------------------------------------------------------------------------------------ (e) steered sampling
def prompt_ids(tok, prompt: str) -> list:
    """BOS (when the tokenizer defines one, prepended explicitly) + tok(prompt, add_special_tokens=False)."""
    body = tok(prompt, add_special_tokens=False).input_ids
    assert tok.bos_token_id is None or not body or body[0] != tok.bos_token_id, f"{prompt[:40]!r} tokenizes to a BOS"
    return C.bos_prefix(tok) + body


@torch.no_grad()
def generate_rows(model, tok, prompt: str, rows: list, seed: int, sampling: dict) -> list:
    """One generate call: len(rows) continuations of BOS + prompt, row b steered by rows[b] = (layer or None, w or
    None, alpha_abs) from sequence position P - 1 onward (P = prompt length with BOS: the first generated token is
    already steered). torch.manual_seed(seed) right before generate; every sampling knob from `sampling`
    (temperature, top_k, top_p, max_new_tokens; repetition_penalty must be 1.0). A call whose rows all have layer
    None runs with no hook. Each item: completion (new tokens before the first EOS, decoded with
    skip_special_tokens=True), completion_token_ids, n_new_tokens, stopped_eos, realized_cos (the steer's, None for
    an unsteered row or alpha 0)."""
    assert sampling.get("repetition_penalty", 1.0) == 1.0, "repetition_penalty other than 1.0 is not supported"
    p = prompt_ids(tok, prompt)
    ids = torch.tensor([p], device=model.device).repeat(len(rows), 1)
    steer = ResidualSteer(model, rows, start=len(p) - 1) if any(r[0] is not None for r in rows) else None
    cfg = C.generation_config(tok, sampling["temperature"], sampling["max_new_tokens"], sampling["top_k"], sampling["top_p"])
    torch.manual_seed(seed)
    with steer if steer is not None else contextlib.nullcontext():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), generation_config=cfg)
    if steer is not None:
        assert steer.calls >= 1, "the steering hook never fired"
    eos, res = tok.eos_token_id, []
    for b, o in enumerate(out[:, len(p):].tolist()):
        stop = eos in o
        new = o[:o.index(eos)] if stop else o
        res.append({"completion": tok.decode(new, skip_special_tokens=True), "completion_token_ids": new,
                    "n_new_tokens": len(new), "stopped_eos": stop,
                    "realized_cos": None if steer is None else steer.realized_cos[b]})
    return res


@torch.no_grad()
def score_rows(model, p: list, completions: list, pad: int) -> list:
    """Per completion (a list of token ids): the mean NLL (nats) of its tokens under the unhooked model with the
    prompt ids p (BOS included) as context, None for an empty completion. Rows are right-padded with `pad` and scored
    together (causal: a pad after a row's last token changes nothing before it), logits only at the scored positions,
    fp32 log-softmax on at most SCORE_POSITIONS (rows x positions) at a time."""
    P, out = len(p), [None] * len(completions)
    live = [j for j, c in enumerate(completions) if c]
    if not live:
        return out
    L = max(len(completions[j]) for j in live)
    step = max(1, SCORE_POSITIONS // L)
    pos = torch.arange(P - 1, P - 1 + L, device=model.device)
    for s in range(0, len(live), step):
        js = live[s:s + step]
        ids = torch.tensor([p + completions[j] + [pad] * (L - len(completions[j])) for j in js], device=model.device)
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=pos).logits
        lp = F.log_softmax(logits.float(), -1)
        for r, j in enumerate(js):
            n = len(completions[j])
            t = torch.tensor(completions[j], device=model.device)
            out[j] = float(-lp[r, torch.arange(n, device=model.device), t].double().mean())
        del logits, lp
    return out


@torch.no_grad()
def steered_nll(model, ids: list, P: int, rows_hook: ResidualSteer | None) -> torch.Tensor:
    """Teacher-forced NLL [n] of ids[P:] given ids[:P] (one row), the hook active from its own start; the prediction
    columns P - 1 .. len(ids) - 2."""
    n = len(ids) - P
    assert n > 0, "nothing to score"
    r = C.next_token(model, torch.tensor([ids]), rows_hook, positions=list(range(P - 1, P - 1 + n)), targets=ids[P:])
    return r["nll"][0]


# ------------------------------------------------------------------------------------------ G-place placements
@torch.no_grad()
def realized_change(model, ids: list, P: int, layer: int, w: torch.Tensor, alpha_abs: float, where: str) -> dict:
    """SPEC §6 G-place: the realized change dh of decoder layer `layer`'s output at positions >= P - 1 when
    alpha_abs * w is added at `where`: "layer_output" (the steering hook), "mlp_input" (forward pre-hook on
    layer.mlp, the registered failing input) or "down_proj_output" (forward hook on mlp.down_proj, before the
    post-MLP norm; reported). Median and range of cos(dh, w) and ||dh|| / |alpha_abs| over those positions."""
    lyr = text_tower(model).layers[layer]
    t = torch.tensor([ids], device=model.device)
    mask = (torch.arange(t.shape[1], device=t.device) >= P - 1)[None, :, None]
    w = w.to(model.device)
    cap = {}

    def run(key):
        h = lyr.register_forward_hook(lambda m, a, o: cap.__setitem__(key, (o[0] if isinstance(o, tuple) else o)[0].float()))
        model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False, logits_to_keep=1)
        h.remove()
    run("clean")
    add = lambda x: (x.float() + mask * (alpha_abs * w)).to(x.dtype)  # noqa: E731
    if where == "layer_output":
        with ResidualSteer(model, [(layer, w, alpha_abs)], P - 1):
            run("steered")
    elif where == "mlp_input":
        hk = lyr.mlp.register_forward_pre_hook(lambda m, a: (add(a[0]),) + tuple(a[1:]))
        run("steered")
        hk.remove()
    else:
        assert where == "down_proj_output", where
        hk = lyr.mlp.down_proj.register_forward_hook(lambda m, a, o: add(o))
        run("steered")
        hk.remove()
    dh = (cap["steered"] - cap["clean"])[P - 1:]
    cos = (dh @ w) / dh.norm(dim=-1).clamp_min(1e-30)
    ratio = dh.norm(dim=-1) / abs(alpha_abs)
    return {"placement": where, "n_positions": int(dh.shape[0]), "cos_median": float(cos.median()),
            "cos_min": float(cos.min()), "ratio_median": float(ratio.median()), "ratio_min": float(ratio.min()),
            "ratio_max": float(ratio.max())}


# ------------------------------------------------------------------------------------------ firing check (§5.5)
@torch.no_grad()
def firing_max(model, ids: list, layer: int, neuron: int, sign: int, first: int) -> tuple:
    """(max over positions >= first of sign * a_i, its position) in one clean forward of ids."""
    down = text_tower(model).layers[layer].mlp.down_proj
    cap = {}
    h = down.register_forward_pre_hook(lambda m, a: cap.__setitem__("a", a[0][0, :, neuron].float() * sign))
    t = torch.tensor([ids], device=model.device)
    model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False, logits_to_keep=1)
    h.remove()
    x = cap["a"][first:]
    assert x.numel(), f"no position >= {first} in {len(ids)} tokens"
    j = int(x.argmax())
    return float(x[j]), j + first


# ------------------------------------------------------------------------------------------ coherence (§5.2)
MIN_NEW = 8
COH_SHARE = 0.90


def coherence_band(alpha0: list, natural: list) -> dict:
    """SPEC §5.2: L = 2.5th percentile of nll_clean_mean over the alpha = 0 rows (rows with a null value, n_new = 0,
    counted and not used); U = max(97.5th percentile of the same, 97.5th percentile over the natural calibration
    spans). SCHEMA §3.1 band keys."""
    v = [r["nll_clean_mean"] for r in alpha0 if r["nll_clean_mean"] is not None]
    s = [r["nll_clean_mean"] for r in natural]
    assert v and s, "coherence band needs alpha = 0 samples and calibration spans"
    ha, hn = float(np.percentile(v, 97.5)), float(np.percentile(s, 97.5))
    return {"lo": float(np.percentile(v, 2.5)), "hi": max(ha, hn), "hi_alpha0": ha, "hi_natural": hn,
            "n_alpha0": len(v), "n_alpha0_empty": len(alpha0) - len(v), "n_natural": len(s)}


def is_coherent(row: dict, band: dict) -> bool:
    v = row["nll_clean_mean"]
    return row["n_new_tokens"] >= MIN_NEW and v is not None and band["lo"] <= v <= band["hi"]


def g_coh(band: dict, inputs: list) -> dict:
    """SPEC §6 G-coh on the registered inputs of samples/coherence_inputs.jsonl: both failing inputs collapsed, both
    passing inputs coherent at >= 0.90, L < U. SCHEMA §3.1 coherence block."""
    by = {r["input"]: r for r in inputs}
    fail = {k: {"nll": by[n]["nll_clean_mean"], "collapsed": not is_coherent(by[n], band)}
            for k, n in (("repeated", "failing_1_repeated_token"), ("random", "failing_2_random_attested"))}
    pas = {}
    for k, n in (("natural_test", "passing_1_natural_test_spans"), ("alpha0", "passing_2_alpha0_samples")):
        r = by[n]
        flags = [is_coherent({"nll_clean_mean": v, "n_new_tokens": m}, band) for v, m in zip(r["nll_clean_mean"], r["n_new_tokens"])]
        share = sum(flags) / len(flags) if flags else float("nan")
        pas[k] = {"n": len(flags), "share_coherent": share, "pass": bool(flags) and share >= COH_SHARE}
    ok = all(x["collapsed"] for x in fail.values()) and all(x["pass"] for x in pas.values()) and band["lo"] < band["hi"]
    return {"band": band, "failing_inputs": fail, "passing_inputs": pas, "pass": bool(ok)}


# ------------------------------------------------------------------------------------------ statistics (SPEC §7, §7.5)
SEED = 20261025
N_BOOT = 10_000
MODEL_INDEX = {"Q4B": 0, "G4": 1, "O7": 2}
ROOM_OUTER, ROOM_INNER = 2_000, 1_000
ROOM_NULL_MAX, ROOM_PASS_MIN, ROOM_FAIL_N = 0.05, 0.80, 5


def num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _pct(v) -> tuple:
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def ci(x, stat=np.mean) -> dict:
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        return {"n": 0, "est": None, "lo": None, "hi": None}
    rng = np.random.default_rng(SEED)
    lo, hi = _pct(stat(x[rng.integers(0, len(x), (N_BOOT, len(x)))], axis=1))
    return {"n": len(x), "est": float(stat(x)), "lo": lo, "hi": hi}


def two_group(x, y, f) -> dict:
    """f(mean x, mean y) with x and y resampled separately from one generator."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if not len(x) or not len(y):
        return {"n": [len(x), len(y)], "est": None, "lo": None, "hi": None}
    rng = np.random.default_rng(SEED)
    mx = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    my = y[rng.integers(0, len(y), (N_BOOT, len(y)))].mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = f(mx, my)
    lo, hi = _pct(v[np.isfinite(v)]) if np.isfinite(v).any() else (None, None)
    return {"n": [len(x), len(y)], "est": float(f(x.mean(), y.mean())) if y.mean() != 0 or f is not ratio else None,
            "lo": lo, "hi": hi, "n_nonfinite": int((~np.isfinite(v)).sum())}


def diff(a, b):
    return a - b


def ratio(a, b):
    return a / b


def pooled(groups: list, stat=np.mean) -> dict:
    """stat over the concatenation of groups, each group resampled within itself."""
    groups = [np.asarray(g, dtype=np.float64) for g in groups if len(g)]
    if not groups:
        return {"n": 0, "est": None, "lo": None, "hi": None}
    rng = np.random.default_rng(SEED)
    draws = np.concatenate([g[rng.integers(0, len(g), (N_BOOT, len(g)))] for g in groups], axis=1)
    lo, hi = _pct(stat(draws, axis=1))
    return {"n": int(sum(len(g) for g in groups)), "est": float(stat(np.concatenate(groups))), "lo": lo, "hi": hi}


def ranks(a) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    r = np.empty(len(a))
    r[a.argsort(kind="stable")] = np.arange(len(a))
    for v in np.unique(a):
        r[a == v] = r[a == v].mean()
    return r


def spearman(x, y) -> float:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return float("nan")
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def spearman_ci(x, y) -> dict:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    v = np.array([spearman(x[i], y[i]) for i in rng.integers(0, len(x), (N_BOOT, len(x)))])
    lo, hi = _pct(v[np.isfinite(v)]) if np.isfinite(v).any() else (None, None)
    return {"n": len(x), "est": spearman(x, y), "lo": lo, "hi": hi}


def kappa(a: list, b: list):
    """Cohen's kappa of two equal-length categorical answer lists; None with fewer than two categories."""
    cats = sorted(set(a) | set(b))
    if len(cats) < 2 or not a:
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return None if pe == 1 else (po - pe) / (1 - pe)


def derangement(n: int, model_key: str) -> np.ndarray:
    rng = np.random.default_rng([SEED, MODEL_INDEX[model_key], 11])
    while True:
        p = rng.permutation(n)
        if n < 2 or not (p == np.arange(n)).any():
            return p


# ------------------------------------------------------------------------------------------ room checks (§7.5, A4)
def _lo_mean(s: np.ndarray, rng, inner: int) -> float:
    return float(np.percentile(s[rng.integers(0, len(s), (inner, len(s)))].mean(1), 2.5))


def fires(rule: str, vals, rng, inner: int, margin: float = 0.0, conf=None) -> bool:
    """The rule's simulated supported condition on one outer draw (A4)."""
    if rule in ("H_write", "H_ONE", "H_suff"):
        s = vals
        lo = _lo_mean(s, rng, inner)
        target = 1 / 3 if rule == "H_suff" else 0.0
        return lo > target and (rule != "H_write" or s.mean() >= margin)
    if rule in ("H_depth", "H_pred_agree"):
        x, y = vals
        mx = x[rng.integers(0, len(x), (inner, len(x)))].mean(1)
        my = y[rng.integers(0, len(y), (inner, len(y)))].mean(1)
        if rule == "H_depth":
            return float(np.percentile(mx - my, 2.5)) > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            r = mx / my
        r = r[np.isfinite(r)]
        return bool(len(r)) and float(np.percentile(r, 2.5)) > 1 and (y.mean() > 0 and x.mean() / y.mean() >= 2)
    assert rule == "H_pred_conf", rule
    o, c = vals
    idx = rng.integers(0, len(o), (inner, len(o)))
    v = np.array([spearman(o[i], c[i]) for i in idx])
    v = v[np.isfinite(v)]
    return bool(len(v)) and (np.percentile(v, 2.5) > 0 or np.percentile(v, 97.5) < 0)


def room_draws(rule: str, null, n, effect, margin=0.0, outer=ROOM_OUTER, inner=ROOM_INNER) -> dict:
    """R-null and R-pass at size n (an int, or a pair of group sizes); `null` an array or a pair of arrays."""
    rng = np.random.default_rng(SEED)

    def draw(planted: bool):
        hits = 0
        for _ in range(outer):
            if rule in ("H_depth", "H_pred_agree"):
                x0, y0 = (np.asarray(v, dtype=np.float64) for v in null)
                x = x0[rng.integers(0, len(x0), n[0])]
                y = y0[rng.integers(0, len(y0), n[1])]
                if planted:
                    x = x * 2 if rule == "H_pred_agree" else x + effect
                vals = (x, y)
            elif rule == "H_pred_conf":
                o0, c0 = (np.asarray(v, dtype=np.float64) for v in null)
                i = rng.integers(0, len(o0), n)
                o, c = o0[i], rng.permutation(c0[i])
                if planted:
                    o = o + effect * (ranks(c) / n - 0.5)
                vals = (o, c)
            else:
                v0 = np.asarray(null, dtype=np.float64)
                vals = v0[rng.integers(0, len(v0), n)] + (effect if planted else 0.0)
            hits += fires(rule, vals, rng, inner, margin)
        return hits / outer
    return {"n": n, "r_null": draw(False), "r_pass": draw(True)}


def room(rule: str, null, n, effect, margin=0.0, outer=ROOM_OUTER, inner=ROOM_INNER) -> dict:
    """§7.5 with its registered failing input (R-pass at n = 5 must fail) and stamps."""
    if (isinstance(n, tuple) and min(n) < 1) or (not isinstance(n, tuple) and n < 1) or not np.size(null[0] if
                                                                                                   isinstance(null, tuple) else null):
        return {"n": n, "cancelled": True, "stamps": ["room check not computed (no data)"], "readable": False}
    r = room_draws(rule, null, n, effect, margin, outer, inner)
    n5 = (ROOM_FAIL_N, ROOM_FAIL_N) if isinstance(n, tuple) else ROOM_FAIL_N
    f = room_draws(rule, null, n5, effect, margin, outer, inner)
    can_fail = f["r_pass"] < ROOM_PASS_MIN
    stamps = []
    if not can_fail:
        stamps.append("room check cannot fail")
    if r["r_null"] > ROOM_NULL_MAX:
        stamps.append("rule fires on the null")
    if r["r_pass"] < ROOM_PASS_MIN:
        stamps.append("underpowered for a direction")
    return {**r, "effect": effect, "failing_input_n5": {**f, "fails": can_fail}, "cancelled": not can_fail,
            "stamps": stamps, "readable": can_fail and r["r_null"] <= ROOM_NULL_MAX}


def apply_room(label: str, supported: set, rm: dict | None) -> str:
    """A supported label whose room check says it cannot be read is replaced by that statement."""
    if rm is None:
        return label
    if label.split(",")[0] in supported and not rm["readable"]:
        return f"{label.split(',')[0]} NOT READABLE ({'; '.join(rm['stamps'])})" + label[len(label.split(',')[0]):]
    return label + ("" if not rm["stamps"] else f" [{'; '.join(rm['stamps'])}]")
