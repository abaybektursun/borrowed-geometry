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
    of the first hooked layer); `n_edited` counts (row, position) pairs steered since the `with` block opened."""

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
        self.n_rows = len(rows)
        self.rows_at = {l: sum(r[0] == l for r in rows) for l in layers}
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
        self.n_edited += self.rows_at[l] * int(mask.sum())
        self.offset[l] += T
        self.n_calls[l] += 1
        h2 = hf.to(h.dtype)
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
    skip_special_tokens=True), completion_token_ids, n_new_tokens, stopped_eos."""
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
    for o in out[:, len(p):].tolist():
        stop = eos in o
        new = o[:o.index(eos)] if stop else o
        res.append({"completion": tok.decode(new, skip_special_tokens=True), "completion_token_ids": new,
                    "n_new_tokens": len(new), "stopped_eos": stop})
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
