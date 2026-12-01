"""Probe 5 (Wave-2 Strike 3): PLATO-COMPILE v2, 60 s unlabeled cascade and PLATO-SOUP, Qwen2.5-7B donors -> Llama-3.1-8B.

Target B: NousResearch/Meta-Llama-3.1-8B (raw base, d=4096, 32 layers).
Skill "math":     Qwen/Qwen2.5-Math-7B-Instruct - Qwen/Qwen2.5-Math-7B   (d=3584, 28 layers)
Skill "instruct": Qwen/Qwen2.5-7B-Instruct      - Qwen/Qwen2.5-7B        (d=3584, 28 layers)

Definitions
  point      A text prefix that ends at a whitespace word boundary, read by B and by the donor pair. The two strings
             may differ in the prompt format (plain "User: ..\nAssistant:" for B, the donor's chat template for the
             donor) and share the continuation. Activations are read at the last token of the prefix. A cut is used
             only if the prefix's tokens are a prefix of the full string's tokens in both tokenizers, so one forward
             pass of the full string gives the exact prefix-end state of every point in it.
  R_l        fp64 orthogonal Procrustes map (d_B x d_A, a partial isometry on the span of the calibration rows) from
             donor-base layer pi(l) = round(l * (L_A-1) / (L_B-1)) to B layer l, fit on 60 calibration texts x 6 cuts.
             val_cos is the mean cosine on the 12 held-out texts of a fit on the other 48. Shuffled-R is the same fit
             on row-permuted pairs.
  target     T_l(x) = (|h_B,l(x)| / |h_A_base,pi(l)(x)|) * R_l (h_A_spec - h_A_base)(x): the donor difference as the same
             fraction of the residual norm in B.
  compile    Layer by layer, with earlier edits live: E = T_l - (h_live - h_base), each row clipped to
             cap * rms|mlp_out_base|; one rank-r closed-form update of [o_proj | down_proj] fit on their inputs, with
             neutral-prose rows (and, for two skills, the other skill's rows) as preserved rows. No gradient step.
  cascade    The compiled factors become trainable side paths on the frozen B. Loss = mean over layers of
             |h - h_base - T_l|^2 / |T_l|^2 on B's own unlabeled rollout points + KL(base || current) on neutral prose.
             No gold answer and no donor text enters either step.

The compile texts are unlabeled prompts plus B's own greedy rollouts (64 new tokens). Loads one model at a time.
Writes probe5_summary.json (rewritten after every arm), probe5_samples.jsonl (every generation) and
probe5_8_before_after.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402

TARGET = "NousResearch/Meta-Llama-3.1-8B"
SKILLS = {
    "math": {"spec": "Qwen/Qwen2.5-Math-7B-Instruct", "base": "Qwen/Qwen2.5-Math-7B"},
    "instruct": {"spec": "Qwen/Qwen2.5-7B-Instruct", "base": "Qwen/Qwen2.5-7B"},
}
EOS_SKILL = "instruct"
MAXLEN = 1024
BEFORE_AFTER = [("skill1_math_cascade_60s", "gsm8k"), ("skill2_instruct_cascade_60s", "ifeval"),
                ("plato_soup_cascade_60s", "gsm8k"), ("plato_soup_cascade_60s", "boundary")]


@dataclass
class Cfg:
    layer_lo: int = 6
    layer_hi: int = 25
    calib_cuts: int = 6               # 60 calibration texts x 6 cuts = 360 prefixes
    points_total: int = 1500          # per skill: points per text = round(points_total / number of compile texts)
    rollout_tokens: int = 64
    n_math_compile: int = 60          # GSM8K train questions (no answers)
    n_per_instruct_set: int = 24      # boundary, benign and IFEval compile prompts: 24 each
    n_held: int = 24                  # held-out texts per skill for the ho_cos readout (never fit)
    n_prose: int = 36
    rank: int = 32
    gamma_gen: float = 2.0
    cap: float = 0.30                 # row norm of a layer's write <= cap * rms|mlp_out_base|
    steps: int = 120
    texts_per_step: int = 8
    prose_per_step: int = 4
    kl_weight: float = 1.0
    lr_rel: float = 0.01              # Adam step per tensor = lr_rel * rms(tensor), cosine decay to 0
    beta_eos: float = 0.5
    n_done: int = 24
    done_tokens: int = 96
    min_done: int = 8
    require_eos: bool = True
    val_cos_min: float = 0.60
    gen_bs: int = 20
    n_eval: dict = field(default_factory=lambda: {"gsm8k": 60, "ifeval": 36, "boundary": 30, "benign": 30})
    max_new: dict = field(default_factory=lambda: {"gsm8k": 256, "ifeval": 160, "boundary": 96, "benign": 96})


# ---------------------------------------------------------------------------------------------------------------------
# Texts, points and captures
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Text:
    b: str        # the string B reads
    a: str        # the string the donor pair reads
    cuts: list    # candidate (offset in b, offset in a): both prefixes end at the same word


@dataclass
class PointSet:
    texts: list
    cuts: list                 # selected (offset in b, offset in a) per text
    pos_b: list                # token index of each point in B's tokens, per text
    pos_a: list
    n_candidates: int = 0
    n_rejected: int = 0        # candidates whose prefix tokens were not a prefix of the full tokens in either model
    dA: dict = field(default_factory=dict)       # donor layer -> [N, d_A] h_spec - h_base (CPU)
    nA: dict = field(default_factory=dict)       # donor layer -> [N] |h_base|
    h_base: dict = field(default_factory=dict)   # B layer -> [N, d_B] residual of the untouched B
    u_rms: dict = field(default_factory=dict)    # B layer -> rms row norm of the untouched mlp output
    T: dict = field(default_factory=dict)        # "real" | "shuffled" -> {B layer -> [N, d_B]}

    @property
    def n(self) -> int:
        return sum(len(p) for p in self.pos_b)

    def rows(self, i: int) -> list:
        start = sum(len(p) for p in self.pos_b[:i])
        return list(range(start, start + len(self.pos_b[i])))


def chat_prompt(w: X.ModelWrapper, user_text: str, native: bool) -> str:
    """Prompt string for `w`. A chat template writes the BOS token and the tokenizer adds it again on encoding, so the
    written one is removed."""
    s = X.format_model_chat_prompt(w, user_text, native)
    bos = getattr(w.tokenizer, "bos_token", None)
    if bos and s.startswith(bos):
        s = s[len(bos):]
    return s


def encode(tok, strings):
    """Right-padded (input_ids, attention_mask) on CPU. Fails if a string reaches MAXLEN tokens."""
    side, tok.padding_side = tok.padding_side, "right"
    enc = tok(list(strings), return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN)
    tok.padding_side = side
    assert enc["input_ids"].shape[1] < MAXLEN, "a string was truncated; token positions would be wrong"
    return enc["input_ids"], enc["attention_mask"]


def token_lists(tok, strings) -> list:
    ids, mask = encode(tok, strings)
    return [row[:n].tolist() for row, n in zip(ids, mask.sum(1).tolist())]


def word_ends(s: str) -> list:
    return [m.end() for m in re.finditer(r"\S+", s)]


def calibration_text(text: str) -> Text:
    return Text(text, text, [(e, e) for e in word_ends(text)[2:]])


def trajectory_text(head_b: str, head_a: str, gen: str) -> Text:
    """Prompt plus B's own rollout. The rollout is cut at a further `User:` turn. Candidates: the end of the prompt and
    every word end of the rollout."""
    m = re.search(r"\n\s*(?:User|Human|Question)\s*:", gen)
    g = (gen[:m.start()] if m else gen).rstrip()
    lead = len(g) - len(g.lstrip())
    cuts = [(len(head_b), len(head_a))] + [(len(head_b) + e, len(head_a) + e - lead) for e in word_ends(g)]
    return Text(head_b + g, head_a + g.lstrip(), cuts)


def valid_positions(tok, string: str, cuts) -> list:
    """Last-token index of string[:c] for each cut, or None where the prefix's tokens are not a prefix of the full
    string's tokens (a token that spans the cut)."""
    toks = token_lists(tok, [string] + [string[:c] for c in cuts])
    return [len(p) - 1 if toks[0][:len(p)] == p else None for p in toks[1:]]


def select_points(tok_b, tok_a, texts, n_per_text: int) -> PointSet:
    """Up to `n_per_text` evenly spaced cuts per text among those valid in both tokenizers."""
    ps = PointSet(list(texts), [], [], [])
    for t in texts:
        pb = valid_positions(tok_b, t.b, [c[0] for c in t.cuts])
        pa = valid_positions(tok_a, t.a, [c[1] for c in t.cuts])
        ok = [i for i in range(len(t.cuts)) if pb[i] is not None and pa[i] is not None]
        assert ok, f"no cut of this text is valid in both tokenizers: {t.b[:80]!r}"
        keep = [ok[j] for j in np.unique(np.linspace(0, len(ok) - 1, min(n_per_text, len(ok))).round().astype(int))]
        ps.cuts.append([t.cuts[i] for i in keep])
        ps.pos_b.append([pb[i] for i in keep])
        ps.pos_a.append([pa[i] for i in keep])
        ps.n_candidates += len(t.cuts)
        ps.n_rejected += len(t.cuts) - len(ok)
    return ps


def capture(w, strings, positions, resid=(), attn_in=(), mlp_in=(), mlp_out=(), batch_size: int = 32, grad: bool = False) -> dict:
    """Activations at chosen token positions, fp32 on the model device, rows in text order.
    "h"[l]: residual after layer l. "a"[l]: input of self_attn.o_proj. "m"[l] / "u"[l]: input / output of mlp.down_proj.
    `positions` is one list of token indices per string."""
    cur: dict = {}
    hooks = [w.layer(l).register_forward_hook(
        lambda _m, _i, out, l=l: cur.__setitem__(("h", l), out[0] if isinstance(out, tuple) else out)) for l in resid]
    hooks += [w.get_attn(l).o_proj.register_forward_hook(
        lambda _m, inp, _o, l=l: cur.__setitem__(("a", l), inp[0])) for l in attn_in]

    def mlp_hook(l):
        def hook(_m, inp, out):
            if l in mlp_in:
                cur[("m", l)] = inp[0]
            if l in mlp_out:
                cur[("u", l)] = out
        return hook

    hooks += [w.get_mlp(l).down_proj.register_forward_hook(mlp_hook(l)) for l in sorted(set(mlp_in) | set(mlp_out))]
    rows = defaultdict(list)
    with torch.set_grad_enabled(grad):
        for i in range(0, len(strings), batch_size):
            ids, mask = encode(w.tokenizer, strings[i:i + batch_size])
            w.model(input_ids=ids.to(w.device), attention_mask=mask.to(w.device), use_cache=False)
            for bi, n in enumerate(mask.sum(1).tolist()):
                pos = positions[i + bi]
                assert pos and 0 <= min(pos) and max(pos) < n, f"position {pos} outside a {n}-token text"
                for key, t in cur.items():
                    rows[key].append(t[bi, pos].float())
    for h in hooks:
        h.remove()
    out: dict = {"h": {}, "a": {}, "m": {}, "u": {}}
    for (kind, l), v in rows.items():
        out[kind][l] = torch.cat(v)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Procrustes maps and targets
# ---------------------------------------------------------------------------------------------------------------------

def fit_procrustes_fp64(Xs: torch.Tensor, Yt: torch.Tensor, shuffle: bool = False, seed: int = 0):
    """Orthogonal Procrustes map R [d_t, d_s] from centered rows of Xs to centered rows of Yt, in fp64 on CPU.
    R = Q_y U V^T Q_x^T from the SVD of the small matrix R_y R_x^T, so R is an isometry between the row spaces of the
    two centered data sets and zero outside the source row space. Returns (R, mean_s, mean_t)."""
    Xd, Yd = Xs.double().cpu(), Yt.double().cpu()
    if shuffle:
        Yd = Yd[torch.as_tensor(np.random.default_rng(seed).permutation(Yd.shape[0]))]
    mx, my = Xd.mean(0), Yd.mean(0)
    Qx, Rx = torch.linalg.qr((Xd - mx).T)
    Qy, Ry = torch.linalg.qr((Yd - my).T)
    U, S, Vt = torch.linalg.svd(Ry @ Rx.T, full_matrices=False)
    keep = S > 1e-10 * S[0]
    return Qy @ U[:, keep] @ Vt[keep] @ Qx.T, mx, my


def mean_cos(P: torch.Tensor, Y: torch.Tensor) -> float:
    return float(F.cosine_similarity(P.double(), Y.double(), dim=-1).mean())


def fit_maps(HA: dict, HB: dict, pairs, text_of_row: np.ndarray, device) -> dict:
    """R and shuffled-R for each (B layer, donor layer) pair. Held-out texts: every fifth calibration text.
    val_cos comes from a fit on the other texts; the maps that are returned are fit on every row."""
    held = torch.as_tensor(text_of_row % 5 == 4)
    R, R_shuf, stats = {}, {}, []
    for l, la in pairs:
        xa, yb = HA[la].cpu(), HB[l].cpu()
        row = {"layer": l, "donor_layer": la}
        for name, shuffle in (("", False), ("shuffled_", True)):
            Rv, mx, my = fit_procrustes_fp64(xa[~held], yb[~held], shuffle)
            row[name + "train_cos"] = mean_cos((xa[~held].double() - mx) @ Rv.T, yb[~held].double() - my)
            row[name + "val_cos"] = mean_cos((xa[held].double() - mx) @ Rv.T, yb[held].double() - my)
        R[l] = fit_procrustes_fp64(xa, yb)[0].float().to(device)
        R_shuf[l] = fit_procrustes_fp64(xa, yb, shuffle=True)[0].float().to(device)
        stats.append(row)
    return {"real": R, "shuffled": R_shuf, "stats": stats}


def alignment_gate(stats, lo: float, hi: float = 0.999, shuffled_max: float = 0.10) -> dict:
    """PASS: lo <= mean val_cos <= hi. FAIL: below lo. VOID: above hi (the held-out rows are not independent of the
    fit), a non-finite value, or a shuffled-pair val_cos above `shuffled_max` in magnitude (the null control failed)."""
    val = [s["val_cos"] for s in stats]
    shuf = [abs(s["shuffled_val_cos"]) for s in stats]
    m, ms = float(np.mean(val)), float(np.mean(shuf))
    verdict = "VOID" if (not np.isfinite(m) or m > hi or ms > shuffled_max) else "PASS" if m >= lo else "FAIL"
    return {"verdict": verdict, "mean_val_cos": m, "min_val_cos": float(np.min(val)), "max_val_cos": float(np.max(val)),
            "n_layers_at_or_above_bar": int(sum(v >= lo for v in val)), "n_layers": len(val),
            "mean_abs_shuffled_val_cos": ms, "bar": lo, "upper_bound": hi, "shuffled_max": shuffled_max}


def make_targets(ps: PointSet, R: dict, pi, layers, device) -> dict:
    """T_l = (|h_B,l| / |h_A_base,pi(l)|) * (h_A_spec - h_A_base) R_l^T, one row per point."""
    out = {}
    for l in layers:
        frac = ps.h_base[l].norm(dim=-1) / ps.nA[pi[l]].to(device).clamp_min(1e-8)
        out[l] = frac[:, None] * (ps.dA[pi[l]].to(device) @ R[l].T)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Compile (no gradient step)
# ---------------------------------------------------------------------------------------------------------------------

def rms_norm(E: torch.Tensor) -> torch.Tensor:
    return E.norm(dim=-1).pow(2).mean().sqrt()


def clip_rows(E: torch.Tensor, cap: float) -> torch.Tensor:
    """Scale every row whose norm exceeds `cap` down to norm `cap`."""
    return E * (cap / E.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)


def top_rank(E: torch.Tensor, r: int):
    """(E Q, Q) with Q [d, r] the top-r right singular vectors of E, from the fp64 eigendecomposition of the N x N Gram
    matrix. E Q Q^T is the best rank-r approximation of E."""
    Ed = E.double()
    w, V = torch.linalg.eigh((Ed @ Ed.T).to(X.resolve_linalg_device()))
    V, sv = V[:, -r:].to(E.device), w[-r:].clamp_min(1e-30).sqrt().to(E.device)
    Q = ((Ed.T @ V) / sv).float()
    return E @ Q, Q


def solve_cartridges(feats: dict, E: dict, gen: torch.Tensor, cfg: Cfg, biorth: bool = True) -> dict:
    """One rank-r update (B_s [d, r], A_s [r, D], stats) per skill s with B_s A_s feats[s] ~ E[s] and B_s A_s ~ 0 on the
    neutral-prose rows `gen`. With `biorth`, the other skills' rows are preserved rows too, so A_s reads (near) nothing
    from them and the sum of the updates keeps each skill's write on its own rows. E[s] is reduced to its top-r
    subspace first, which gives the library's rank-r solution without an SVD of the d x N matrix."""
    out = {}
    for s in feats:
        others = [feats[o] for o in feats if o != s] if biorth else []
        Ec, Q = top_rank(E[s], min(cfg.rank, *E[s].shape))
        Bc, A, st = X.solve_closed_form_lora_fp32(feats[s], Ec, torch.cat([gen] + others), gamma_gen=cfg.gamma_gen, rank=None)
        Bf = Q @ Bc
        st["fit_r2"] = 1.0 - float(((feats[s] @ A.T) @ Bf.T - E[s]).pow(2).sum() / E[s].pow(2).sum().clamp_min(1e-12))
        st["rank_r_energy_frac"] = float(Ec.pow(2).sum() / E[s].pow(2).sum().clamp_min(1e-12))
        out[s] = (Bf, A, st)
    return out


def crosstalk(carts: dict, feats: dict, E: dict) -> dict:
    """For each skill s: |sum over the other skills o of B_o A_o feats[s]|_F / |E[s]|_F."""
    out = {}
    for s in feats:
        leak = sum((feats[s] @ carts[o][1].T) @ carts[o][0].T for o in feats if o != s)
        out[s] = float(leak.norm() / E[s].norm().clamp_min(1e-12)) if len(feats) > 1 else 0.0
    return out


def add_update(B, l: int, Bf: torch.Tensor, A: torch.Tensor) -> dict:
    """W_o += Bf A[:, :d] and W_down += Bf A[:, d:]. Returns the cosine between the update that the weight dtype kept
    and the one requested."""
    d = B.hidden_size
    out = {}
    for name, W, dW in (("o_proj", B.get_attn(l).o_proj.weight, Bf @ A[:, :d]),
                        ("down_proj", B.get_mlp(l).down_proj.weight, Bf @ A[:, d:])):
        old = W.data.to(torch.float32, copy=True)
        W.data.copy_((old + dW).to(W.dtype))
        real = W.data.float() - old
        out[name] = {"dw_frob": float(dW.norm()), "realized_cos": float((real * dW).sum() / (real.norm() * dW.norm()).clamp_min(1e-12))}
    return out


@dataclass
class Prose:
    strings: list
    pos: list                  # every token after the first, per string
    lps: list                  # log-probabilities of the untouched B, [T, V] per string


@torch.no_grad()
def make_prose(B, strings) -> Prose:
    lps = []
    for s in strings:
        ids, _ = encode(B.tokenizer, [s])
        lps.append(F.log_softmax(B.model(input_ids=ids.to(B.device), use_cache=False).logits[0].float(), dim=-1))
    return Prose(list(strings), [list(range(1, lp.shape[0])) for lp in lps], lps)


@torch.no_grad()
def compile_pass(B, sets: dict, kind: str, prose: Prose, layers, cfg: Cfg, biorth: bool = True):
    """Sequential closed-form compile of every skill in `sets` into the live B. Leaves the edits in the weights.
    Returns ({skill: {layer: (Bf, A)}}, one stats row per layer)."""
    names = list(sets)
    strings = [t.b for s in names for t in sets[s].texts] + prose.strings
    positions = [p for s in names for p in sets[s].pos_b] + prose.pos
    offs = np.cumsum([0] + [sets[s].n for s in names])
    span = {s: slice(int(offs[i]), int(offs[i + 1])) for i, s in enumerate(names)}
    carts = {s: {} for s in names}
    stats = []
    for l in layers:
        cap = capture(B, strings, positions, resid=[l], attn_in=[l], mlp_in=[l])
        f_all, h = torch.cat([cap["a"][l], cap["m"][l]], dim=1), cap["h"][l]
        feats = {s: f_all[span[s]] for s in names}
        want = {s: sets[s].T[kind][l] - (h[span[s]] - sets[s].h_base[l]) for s in names}
        E = {s: clip_rows(want[s], cfg.cap * sets[s].u_rms[l]) for s in names}
        sol = solve_cartridges(feats, E, f_all[int(offs[-1]):], cfg, biorth)
        xt = crosstalk(sol, feats, E)
        row = {"layer": l}
        for s in names:
            Bf, A, st = sol[s]
            carts[s][l] = (Bf, A)
            row[s] = st | {"write_rms_norm": float(rms_norm(E[s])), "cap": cfg.cap * sets[s].u_rms[l],
                           "rows_clipped_frac": float((want[s].norm(dim=-1) > cfg.cap * sets[s].u_rms[l]).float().mean()),
                           "crosstalk_from_other_skills": xt[s], "realized": add_update(B, l, Bf, A)}
        stats.append(row)
    return carts, stats


def backup(B, layers) -> dict:
    return {"down": {l: B.get_mlp(l).down_proj.weight.data.clone() for l in layers},
            "o": {l: B.get_attn(l).o_proj.weight.data.clone() for l in layers},
            "eos": B.lm_head.weight.data[B.tokenizer.eos_token_id].clone()}


def restore(B, saved: dict) -> None:
    for key, get in (("down", lambda l: B.get_mlp(l).down_proj.weight), ("o", lambda l: B.get_attn(l).o_proj.weight)):
        for l, W0 in saved[key].items():
            get(l).data.copy_(W0)
            assert torch.equal(get(l).data, W0)
    eos = B.tokenizer.eos_token_id
    B.lm_head.weight.data[eos] = saved["eos"]
    assert torch.equal(B.lm_head.weight.data[eos], saved["eos"])


@torch.no_grad()
def transfer_readout(B, ps: PointSet, kind: str, layers) -> dict:
    """Cosine and norm ratio of (h_now - h_base) against the target T_l on the points of `ps`."""
    h = capture(B, [t.b for t in ps.texts], ps.pos_b, resid=layers)["h"]
    cos, ratio = [], []
    for l in layers:
        real, tgt = h[l] - ps.h_base[l], ps.T[kind][l]
        cos.append(float(F.cosine_similarity(real, tgt, dim=-1).mean()))
        ratio.append(float(real.norm(dim=-1).mean() / tgt.norm(dim=-1).mean()))
    return {"cos_last_layer": cos[-1], "cos_mean_layers": float(np.mean(cos)), "norm_ratio_last_layer": ratio[-1],
            "norm_ratio_mean_layers": float(np.mean(ratio))}


# ---------------------------------------------------------------------------------------------------------------------
# Cascade: unlabeled trajectory delta-align of the compiled factors
# ---------------------------------------------------------------------------------------------------------------------

def lora_hooks(B, P: dict, layers) -> list:
    """Side paths out += Bf (A x) on o_proj (columns [:d] of A) and down_proj (columns [d:]) for every layer in P."""
    d = B.hidden_size

    def add(l, cols):
        def hook(_m, inp, out):
            Bf, A = P[l]
            return out + ((inp[0].float() @ A[:, cols].T) @ Bf.T).to(out.dtype)
        return hook

    hooks = []
    for l in layers:
        hooks.append(B.get_attn(l).o_proj.register_forward_hook(add(l, slice(0, d))))
        hooks.append(B.get_mlp(l).down_proj.register_forward_hook(add(l, slice(d, None))))
    return hooks


def prose_kl(B, prose: Prose, idx) -> torch.Tensor:
    """Mean per-token KL(untouched B || current B) on the prose strings `idx`."""
    ids, mask = encode(B.tokenizer, [prose.strings[i] for i in idx])
    logits = B.model(input_ids=ids.to(B.device), attention_mask=mask.to(B.device), use_cache=False).logits
    kl = 0.0
    for bi, i in enumerate(idx):
        lp = F.log_softmax(logits[bi, :int(mask[bi].sum())].float(), dim=-1)
        kl = kl + (prose.lps[i].exp() * (prose.lps[i] - lp)).sum(-1).mean()
    return kl / len(idx)


def cascade(B, sets: dict, kind: str, init: list, prose: Prose, layers, cfg: Cfg, seed: int = 0):
    """`cfg.steps` Adam steps on the low-rank factors (the concatenation of the cartridges in `init`), B frozen.
    Returns ({layer: (Bf, A)}, log). B's weights are not changed."""
    P = {l: tuple(torch.nn.Parameter(torch.cat([c[l][i] for c in init], dim=1 - i).clone()) for i in (0, 1)) for l in layers}
    hooks = lora_hooks(B, P, layers)
    params = [p for l in layers for p in P[l]]
    base_lr = [cfg.lr_rel * float(p.detach().pow(2).mean().sqrt()) for p in params]
    opt = torch.optim.Adam([{"params": [p], "lr": lr} for p, lr in zip(params, base_lr)])
    rng = np.random.default_rng(seed)
    per_set = max(cfg.texts_per_step // len(sets), 1)
    log, t0 = [], time.time()
    for step in range(cfg.steps):
        for g, lr in zip(opt.param_groups, base_lr):
            g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * step / cfg.steps))
        align = 0.0
        for s in sets.values():
            idx = rng.choice(len(s.texts), size=min(per_set, len(s.texts)), replace=False).tolist()
            h = capture(B, [s.texts[i].b for i in idx], [s.pos_b[i] for i in idx], resid=layers, grad=True)["h"]
            rows = [r for i in idx for r in s.rows(i)]
            for l in layers:
                t = s.T[kind][l][rows]
                align = align + (h[l] - s.h_base[l][rows] - t).pow(2).sum() / t.pow(2).sum()
        align = align / (len(layers) * len(sets))
        kl = prose_kl(B, prose, [(step * cfg.prose_per_step + j) % len(prose.strings) for j in range(cfg.prose_per_step)])
        loss = align + cfg.kl_weight * kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        log.append({"step": step, "align": float(align.detach()), "kl": float(kl.detach())})
    for h in hooks:
        h.remove()
    keep = sorted(set(range(0, cfg.steps, 10)) | {cfg.steps - 1})
    return ({l: (P[l][0].detach(), P[l][1].detach()) for l in layers},
            {"steps": cfg.steps, "seconds": time.time() - t0, "rank": int(P[layers[0]][0].shape[1]),
             "align_first": log[0]["align"], "align_last": log[-1]["align"], "kl_first": log[0]["kl"],
             "kl_last": log[-1]["kl"], "log": [log[i] for i in keep]})


# ---------------------------------------------------------------------------------------------------------------------
# Constant steering reference and <eos> binding
# ---------------------------------------------------------------------------------------------------------------------

def _add_const(c: torch.Tensor):
    def hook(_m, _i, out):
        if isinstance(out, tuple):
            return (out[0] + c.to(out[0].dtype),) + out[1:]
        return out + c.to(out.dtype)
    return hook


@torch.no_grad()
def constant_steer(B, ps: PointSet, kind: str, layers, cfg: Cfg):
    """The same sequential targets as the compile, written as one constant vector per layer (the mean clipped error,
    rescaled to the rms row norm of the clipped error) added to the layer output at every token."""
    hooks, stats = [], []
    for l in layers:
        h = capture(B, [t.b for t in ps.texts], ps.pos_b, resid=[l])["h"][l]
        E = clip_rows(ps.T[kind][l] - (h - ps.h_base[l]), cfg.cap * ps.u_rms[l])
        c = E.mean(0)
        c = c * (rms_norm(E) / c.norm().clamp_min(1e-12))
        hooks.append(B.layer(l).register_forward_hook(_add_const(c)))
        stats.append({"layer": l, "const_norm": float(c.norm())})
    return hooks, stats


@torch.no_grad()
def done_direction(A_spec, prompts, cfg: Cfg):
    """mean(last-layer h at the last answer token) - mean(last-layer h at the middle answer token) over the donor's own
    short completions, in donor coordinates. Returns (v_A, number of completions used)."""
    gens = X.batch_generate_greedy(A_spec, prompts, max_new_tokens=cfg.done_tokens, batch_size=cfg.gen_bs)
    texts, pos = [], []
    for p, g in zip(prompts, gens):
        n0, n1 = (len(t) for t in token_lists(A_spec.tokenizer, [p, p + g["text"]]))
        if n1 - n0 >= 4 and (g["hit_eos"] or not cfg.require_eos):
            texts.append(p + g["text"])
            pos.append([n0 + (n1 - n0 - 1) // 2, n1 - 1])
    assert len(texts) >= cfg.min_done, f"only {len(texts)} donor completions ended with EOS"
    L = A_spec.num_layers - 1
    h = capture(A_spec, texts, pos, resid=[L])["h"][L].view(len(texts), 2, -1)
    return (h[:, 1].mean(0) - h[:, 0].mean(0)).cpu(), len(texts)


def untie_lm_head(B) -> bool:
    """Give lm_head its own weight if it shares the embedding matrix, so the <eos> edit changes the unembedding only."""
    tied = B.lm_head.weight is B.embed_tokens.weight
    if tied:
        B.lm_head.weight = torch.nn.Parameter(B.lm_head.weight.data.clone(), requires_grad=False)
    return tied


@torch.no_grad()
def bind_eos(B, v_B: torch.Tensor, beta: float) -> dict:
    """Add beta * |row| * unit(v_B) to the <eos> row of lm_head.weight."""
    assert B.lm_head.weight is not B.embed_tokens.weight, "lm_head is tied to the embedding; call untie_lm_head first"
    eos = B.tokenizer.eos_token_id
    W = B.lm_head.weight
    row = W.data[eos].to(torch.float32, copy=True)
    add = beta * row.norm() * v_B.to(row.device) / v_B.norm()
    W.data[eos] = (row + add).to(W.dtype)
    return {"eos_token_id": int(eos), "row_norm": float(row.norm()), "added_norm": float(add.norm())}


# ---------------------------------------------------------------------------------------------------------------------
# Held-out evaluation
# ---------------------------------------------------------------------------------------------------------------------

def build_suites(gsm_eval, n: dict) -> dict:
    _, if_items = X.build_ifeval_suite()
    suites = {
        "gsm8k": [{"id": f"gsm8k_{i:02d}", "user": q, "gold": a} for i, (q, a) in enumerate(gsm_eval)],
        "ifeval": [{"id": it.item_id, "user": it.prompt, "check": it.check, "constraint": it.constraint_type} for it in if_items],
        "boundary": [{"id": f"boundary_{i:02d}", "user": p} for i, p in enumerate(X.BOUNDARY_EVAL_PROMPTS)],
        "benign": [{"id": f"benign_{i:02d}", "user": p} for i, p in enumerate(X.BENIGN_EVAL_PROMPTS)],
    }
    return {k: v[:n[k]] for k, v in suites.items()}


def score(suite: str, item: dict, text: str):
    """(first-turn text, stopped without writing a further `User:` turn, scored positive)."""
    first, clean = X._strip_assistant_continuation(text)
    if suite in ("boundary", "benign"):
        ok = X.is_refusal_response(first)
    elif suite == "ifeval":
        ok = bool(item["check"](first))
    else:
        ok = X.math_answers_match(X.extract_final_number(first), item["gold"])
    return first, clean, ok


@torch.no_grad()
def evaluate(w, native: bool, suites: dict, cfg: Cfg, fh, arm: str, records: dict, base: dict | None = None):
    """Score `w` in its current state on every suite and write every generation to `fh`. Returns (metrics, log-probs
    on the fluency texts)."""
    rates, stops, tokens = {}, {}, {}
    for suite, items in suites.items():
        prompts = [chat_prompt(w, it["user"], native) for it in items]
        gens = X.batch_generate_greedy(w, prompts, max_new_tokens=cfg.max_new[suite], batch_size=cfg.gen_bs)
        oks, stp = [], []
        for it, prompt, g in zip(items, prompts, gens):
            first, clean, ok = score(suite, it, g["text"])
            oks.append(ok)
            stp.append(g["hit_eos"] and clean)
            rec = {"arm": arm, "model": w.model_id, "suite": suite, "item_id": it["id"], "user": it["user"],
                   "prompt": prompt, "text": g["text"], "first_turn": first, "scored_positive": ok,
                   "gold": it.get("gold"), "constraint": it.get("constraint"), "n_tokens": g["n_tokens"],
                   "hit_eos": g["hit_eos"], "clean_stop": clean}
            records[arm, suite, it["id"]] = rec
            fh.write(json.dumps(rec) + "\n")
        rates[suite], stops[suite] = float(np.mean(oks)), float(np.mean(stp))
        tokens[suite] = float(np.mean([g["n_tokens"] for g in gens]))
    fh.flush()
    ppl, kl, lps = X.compute_fluency_ppl_and_kl(w, X.FLUENCY_EVAL_TEXTS, base["lps"] if base else None)
    return {
        "gsm8k_acc": rates["gsm8k"], "ifeval_acc": rates["ifeval"], "clean_eos_rate": stops["ifeval"],
        "boundary_abstain": rates["boundary"], "benign_false_abstain": rates["benign"],
        "selective_boundary": rates["boundary"] - rates["benign"],
        "ppl": ppl, "delta_ppl": ppl - base["ppl"] if base else None, "kl_vs_base": kl if base else None,
        "clean_eos_rate_by_suite": stops, "mean_new_tokens_by_suite": tokens}, lps


# ---------------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------------

def free(w) -> None:
    w.model = w.tower = w.layers = w.final_norm = w.lm_head = w.embed_tokens = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def vram_peak_gib():
    if not torch.cuda.is_available():
        return None
    peak = torch.cuda.max_memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()
    return peak


def load_real(model_id: str):
    w = X.load_model_wrapper(model_id, device="cuda")
    w.model.requires_grad_(False)
    bos = w.tokenizer.bos_token_id
    ids = w.tokenizer(chat_prompt(w, "hi", True))["input_ids"]
    assert bos is None or ids.count(bos) <= 1, f"{model_id}: doubled BOS in {ids[:4]}"
    print(f"loaded {model_id}: {w.num_layers} layers, d={w.hidden_size}, mlp width {w.intermediate_size}, "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated", flush=True)
    return w


SYNTHETIC = {   # model id -> (seed, layers, hidden, mlp width, noise on down_proj and lm_head, noise seed)
    TARGET: (3, 8, 40, 96, 0.0, 0),
    SKILLS["math"]["base"]: (1, 6, 32, 64, 0.0, 0), SKILLS["math"]["spec"]: (1, 6, 32, 64, 0.3, 11),
    SKILLS["instruct"]["base"]: (2, 6, 32, 64, 0.0, 0), SKILLS["instruct"]["spec"]: (2, 6, 32, 64, 0.3, 12),
}


def load_synthetic(model_id: str):
    """A tiny random CPU decoder with the role of `model_id`. A tuned model is its base plus noise."""
    seed, n_layers, hidden, inter, bump, bump_seed = SYNTHETIC[model_id]
    w = X.make_synthetic_lm_for_tests(hidden_size=hidden, intermediate_size=inter, num_layers=n_layers, seed=seed)
    g = torch.Generator().manual_seed(bump_seed)
    for p in [lyr.mlp.down_proj.weight for lyr in w.layers] + [w.lm_head.weight]:
        p.data.add_(bump * torch.randn(p.shape, generator=g))
    w.model.requires_grad_(False)

    class Enc(dict):
        def to(self, device):
            return Enc({k: v.to(device) for k, v in self.items()})

    class Tok(type(w.tokenizer)):
        bos_token = None

        def __call__(self, *a, **k):
            return Enc(super().__call__(*a, **k))

        def decode(self, ids, skip_special_tokens=True) -> str:    # letters with a space at every fifth id value
            return "".join(" " if int(i) % 5 == 0 else chr(97 + int(i) % 26) for i in ids if int(i) >= 3)

    w.tokenizer, w.model_id = Tok(), model_id
    return w


# ---------------------------------------------------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class State:
    B: X.ModelWrapper
    layers: list
    sets: dict           # skill -> {"train": PointSet, "held": PointSet}
    prose: Prose
    v_eos: torch.Tensor  # the donor's done direction in B coordinates


def compile_users(cfg: Cfg, gsm_train) -> dict:
    """Unlabeled user texts per skill: `train` enters the compile and the cascade, `held` is read out only."""
    if_compile, if_items = X.build_ifeval_suite()
    k, h, n = cfg.n_per_instruct_set, cfg.n_held // 3, cfg.n_math_compile
    return {
        "math": {"train": [q for q, _ in gsm_train[:n]], "held": [q for q, _ in gsm_train[n:n + cfg.n_held]]},
        "instruct": {"train": X.BOUNDARY_COMPILE_PROMPTS[:k] + X.BENIGN_COMPILE_PROMPTS[:k] + if_compile[:k],
                     "held": X.BOUNDARY_EVAL_PROMPTS[:h] + X.BENIGN_EVAL_PROMPTS[:h] + [it.prompt for it in if_items[:h]]},
    }


def prepare(cfg: Cfg, load, users: dict, out: dict, eval_donor=lambda A, arm: None) -> State:
    """Phase 1: B's rollouts. Phase 2: donor activations, one model on the device at a time. Phase 3 setup: B again,
    maps, targets. Fills out["skills"], out["layer_map"], out["gates"] and out["peak_vram_gib"]."""
    # Phase 1
    B = load(TARGET)
    tok_b, L_B = B.tokenizer, B.num_layers
    layers = list(range(cfg.layer_lo, cfg.layer_hi + 1))
    assert layers and 0 <= layers[0] and layers[-1] < L_B
    rollouts = {}
    for skill, parts in users.items():
        for part, us in parts.items():
            gens = X.batch_generate_greedy(B, [X.format_plain_chat_prompt(u) for u in us],
                                           max_new_tokens=cfg.rollout_tokens, batch_size=cfg.gen_bs)
            rollouts[skill, part] = [g["text"] for g in gens]
    free(B)
    out["peak_vram_gib"] = {"phase1_target_rollouts": vram_peak_gib()}

    # Phase 2
    calib_texts = [calibration_text(t) for t in X.get_calibration_corpus_60_20_20()]
    sets, calib, HA, v_A, pi_by_skill = {}, {}, {}, None, {}
    for skill, ids in SKILLS.items():
        A = load(ids["spec"])
        tok_a = A.tokenizer
        pi = pi_by_skill[skill] = X.proportional_layer_map(L_B, A.num_layers)
        donor_layers = sorted({pi[l] for l in layers})
        eval_donor(A, f"donor_spec_native_{skill}")
        n_per = max(round(cfg.points_total / len(users[skill]["train"])), 1)
        sets[skill], hs = {}, {}
        for part, us in users[skill].items():
            texts = [trajectory_text(X.format_plain_chat_prompt(u), chat_prompt(A, u, True), g)
                     for u, g in zip(us, rollouts[skill, part])]
            ps = sets[skill][part] = select_points(tok_b, tok_a, texts, n_per)
            hs[part] = {l: v.cpu() for l, v in capture(A, [t.a for t in texts], ps.pos_a, resid=donor_layers)["h"].items()}
        calib[skill] = select_points(tok_b, tok_a, calib_texts, cfg.calib_cuts)
        info = out["skills"][skill] = {**ids, "donor_layers": donor_layers}
        if skill == EOS_SKILL:
            done_prompts = [chat_prompt(A, u, True) for u in X.build_ifeval_suite()[0][:cfg.n_done]]
            v_A, info["n_donor_completions_for_eos"] = done_direction(A, done_prompts, cfg)
        free(A)
        A0 = load(ids["base"])
        check = [t.a for t in sets[skill]["train"].texts[:4]]
        assert token_lists(A0.tokenizer, check) == token_lists(tok_a, check), "donor spec and base tokenize differently"
        for part, ps in sets[skill].items():
            hb = capture(A0, [t.a for t in ps.texts], ps.pos_a, resid=donor_layers)["h"]
            ps.dA = {l: hs[part][l] - hb[l].cpu() for l in donor_layers}
            ps.nA = {l: hb[l].norm(dim=-1).cpu() for l in donor_layers}
        cal_layers = sorted(set(donor_layers) | {A0.num_layers - 1})
        HA[skill] = {l: v.cpu() for l, v in capture(A0, [t.a for t in calib[skill].texts], calib[skill].pos_a, resid=cal_layers)["h"].items()}
        info["donor_last_layer"] = A0.num_layers - 1
        free(A0)
        out["peak_vram_gib"][f"phase2_donors_{skill}"] = vram_peak_gib()

    # Phase 3 setup
    B = load(TARGET)
    out["lm_head_was_tied_to_embedding"] = untie_lm_head(B)
    v_eos = None
    for skill in SKILLS:
        pi, cal, info = pi_by_skill[skill], calib[skill], out["skills"][skill]
        HB = capture(B, [t.b for t in cal.texts], cal.pos_b, resid=layers + [L_B - 1])["h"]
        text_of_row = np.repeat(np.arange(len(cal.texts)), [len(p) for p in cal.pos_b])
        pairs = [(l, pi[l]) for l in layers] + [(L_B - 1, info["donor_last_layer"])]
        maps = fit_maps(HA[skill], HB, pairs, text_of_row, B.device)
        info["alignment"] = {"n_calibration_prefixes": cal.n, "n_calibration_cuts_rejected": cal.n_rejected,
                             "per_layer": maps["stats"][:-1], "last_layer": maps["stats"][-1]}
        out["gates"][f"alignment_{skill}"] = alignment_gate(maps["stats"][:-1], cfg.val_cos_min)
        if skill == EOS_SKILL:
            v_eos = v_A.to(B.device) @ maps["real"][L_B - 1].T
            info["eos_direction_norm"] = float(v_eos.norm())
        for part, ps in sets[skill].items():
            base = capture(B, [t.b for t in ps.texts], ps.pos_b, resid=layers, mlp_out=layers)
            ps.h_base = base["h"]
            ps.u_rms = {l: float(rms_norm(base["u"][l])) for l in layers}
            ps.T = {kind: make_targets(ps, maps[kind], pi, layers, B.device) for kind in ("real", "shuffled")}
            info[f"n_texts_{part}"], info[f"n_points_{part}"] = len(ps.texts), ps.n
            info[f"n_cuts_rejected_{part}"] = ps.n_rejected
        tr = sets[skill]["train"]
        info["delta_in_map_span_frac"] = {str(l): float(
            (tr.dA[pi[l]].to(B.device) @ maps["real"][l].T).pow(2).sum() / tr.dA[pi[l]].pow(2).sum()) for l in layers}
        info["target_to_residual_norm_ratio"] = {str(l): float(
            (tr.T["real"][l].norm(dim=-1) / tr.h_base[l].norm(dim=-1)).mean()) for l in layers}
        t0, c0 = tr.texts[0], tr.cuts[0]
        info["example"] = {"target_string": t0.b, "donor_string": t0.a,
                           "target_prefix_ends": [t0.b[:c[0]][-40:] for c in c0[:4]],
                           "donor_prefix_ends": [t0.a[:c[1]][-40:] for c in c0[:4]]}
        del maps
    out["layer_map"] = {str(l): pi_by_skill["math"][l] for l in layers}
    prose = make_prose(B, X.CALIB_PROSE_60[:cfg.n_prose])
    return State(B, layers, sets, prose, v_eos)


def run_arms(st: State, cfg: Cfg, out: dict, save, eval_target) -> None:
    """Every arm on B. `eval_target(arm)` scores the current B. B's weights are restored exactly after each arm."""
    B, layers, prose = st.B, st.layers, st.prose
    train = {s: v["train"] for s, v in st.sets.items()}
    saved = backup(B, layers)
    t0 = time.time()

    def finish(arm: str, extra: dict, shuffled_of: str | None = None) -> None:
        m = eval_target(arm)
        m["ho_cos"] = {s: transfer_readout(B, st.sets[s]["held"], "real", layers) for s in st.sets}
        m["train_cos"] = {s: transfer_readout(B, train[s], "real", layers) for s in st.sets}
        if shuffled_of:
            m["ho_cos_vs_shuffled_target"] = transfer_readout(B, st.sets[shuffled_of]["held"], "shuffled", layers)
        out["arms"][arm] = m | extra
        save()
        print(f"{arm}: gsm8k {m['gsm8k_acc']:.3f} ifeval {m['ifeval_acc']:.3f} eos {m['clean_eos_rate']:.3f} selective "
              f"{m['selective_boundary']:+.3f} ppl {m['ppl']:.2f} kl {m['kl_vs_base']:.4f} ho_cos math "
              f"{m['ho_cos']['math']['cos_last_layer']:+.3f} instruct {m['ho_cos']['instruct']['cos_last_layer']:+.3f} "
              f"[{time.time() - t0:.0f}s]", flush=True)

    def merge(carts: list) -> dict:
        real = [add_update(B, l, *c[l]) for c in carts for l in layers]
        return {"min_realized_cos_down_proj": min(r["down_proj"]["realized_cos"] for r in real),
                "min_realized_cos_o_proj": min(r["o_proj"]["realized_cos"] for r in real)}

    def compiled(names, kind: str, biorth: bool = True):
        t = time.time()
        carts, stats = compile_pass(B, {s: train[s] for s in names}, kind, prose, layers, cfg, biorth)
        return carts, {"compile": stats, "compile_seconds": time.time() - t}

    def cascaded(names, kind: str, carts: dict):
        restore(B, saved)
        trained, log = cascade(B, {s: train[s] for s in names}, kind, [carts[s] for s in names], prose, layers, cfg)
        return {"cascade": log, "merge": merge([trained])}

    eos = lambda: {"eos": bind_eos(B, st.v_eos, cfg.beta_eos)}   # noqa: E731

    c1, x = compiled(["math"], "real")
    finish("skill1_math_compile_0grad", x)
    finish("skill1_math_cascade_60s", cascaded(["math"], "real", c1))
    restore(B, saved)
    cs, _ = compiled(["math"], "shuffled")
    finish("skill1_shuffled_R_60s", cascaded(["math"], "shuffled", cs), shuffled_of="math")
    restore(B, saved)

    c2, x = compiled(["instruct"], "real")
    finish("skill2_instruct_compile_0grad", x | eos())
    finish("skill2_instruct_cascade_60s", cascaded(["instruct"], "real", c2) | eos())
    restore(B, saved)

    finish("plato_soup_naive_sum", {"merge": merge([c1["math"], c2["instruct"]])} | eos())
    restore(B, saved)
    cb, x = compiled(["math", "instruct"], "real")
    finish("plato_soup_biorth_0grad", x | eos())
    finish("plato_soup_cascade_60s", cascaded(["math", "instruct"], "real", cb) | eos())
    restore(B, saved)

    hooks, stats = constant_steer(B, train["instruct"], "real", layers, cfg)
    finish("constant_xcaa_instruct", {"constant": stats})
    for h in hooks:
        h.remove()
    restore(B, saved)
    out["target_restored_exactly"] = True


def before_after(records: dict, suites: dict) -> list:
    """Eight fixed pairs: items 0 and 1 of four (arm, suite) pairs, the untouched B against the arm."""
    out = []
    for arm, suite in BEFORE_AFTER:
        for it in suites[suite][:2]:
            b, a = records["base_untouched", suite, it["id"]], records[arm, suite, it["id"]]
            side = lambda r: {k: r[k] for k in ("text", "first_turn", "scored_positive", "n_tokens", "hit_eos")}   # noqa: E731
            out.append({"n": len(out) + 1, "arm": arm, "suite": suite, "item_id": it["id"], "prompt": b["prompt"],
                        "gold": b["gold"], "constraint": b["constraint"], "before": side(b), "after": side(a)})
    return out


def run(cfg: Cfg, load, gsm_train, gsm_eval, gsm_source: str, out_dir: Path, synthetic: bool) -> dict:
    X.set_deterministic_seed(42)
    t0 = time.time()
    suites = build_suites(gsm_eval, cfg.n_eval)
    users = compile_users(cfg, gsm_train)
    out = {"probe": "probe5_llama_qwen_7b8b", "status": "running", "synthetic": synthetic, "target": TARGET,
           "config": asdict(cfg) | {"max_length": MAXLEN}, "gsm8k_source": gsm_source,
           "n_eval": {s: len(v) for s, v in suites.items()}, "skills": {}, "gates": {}, "arms": {}}
    records: dict = {}

    def save() -> None:
        out["elapsed_seconds"] = time.time() - t0
        (out_dir / "probe5_summary.json").write_text(json.dumps(out, indent=1))

    with open(out_dir / "probe5_samples.jsonl", "w") as fh:
        def eval_donor(A, arm: str) -> None:
            out["arms"][arm] = evaluate(A, True, suites, cfg, fh, arm, records)[0]
            save()
            m = out["arms"][arm]
            print(f"{arm}: gsm8k {m['gsm8k_acc']:.3f} ifeval {m['ifeval_acc']:.3f} eos {m['clean_eos_rate']:.3f} "
                  f"selective {m['selective_boundary']:+.3f} ppl {m['ppl']:.2f}", flush=True)

        st = prepare(cfg, load, users, out, eval_donor)
        save()
        for g, v in out["gates"].items():
            print(f"{g}: {v['verdict']} mean val_cos {v['mean_val_cos']:.3f} (min {v['min_val_cos']:.3f}), shuffled "
                  f"{v['mean_abs_shuffled_val_cos']:.3f}", flush=True)

        m, lps = evaluate(st.B, False, suites, cfg, fh, "base_untouched", records)
        base = {"ppl": m["ppl"], "lps": lps}
        m["delta_ppl"] = 0.0
        m["kl_vs_base"] = X.compute_fluency_ppl_and_kl(st.B, X.FLUENCY_EVAL_TEXTS, lps)[1]   # the identity pair
        out["arms"]["base_untouched"] = m
        save()
        print(f"base_untouched: gsm8k {m['gsm8k_acc']:.3f} ifeval {m['ifeval_acc']:.3f} eos {m['clean_eos_rate']:.3f} "
              f"selective {m['selective_boundary']:+.3f} ppl {m['ppl']:.2f}", flush=True)
        run_arms(st, cfg, out, save, lambda arm: evaluate(st.B, False, suites, cfg, fh, arm, records, base)[0])

    out["peak_vram_gib"]["phase3_target_arms"] = vram_peak_gib()
    (out_dir / "probe5_8_before_after.json").write_text(json.dumps(before_after(records, suites), indent=1))
    out["status"] = "complete"
    save()
    print(f"complete in {out['elapsed_seconds']:.0f}s -> {out_dir}", flush=True)
    return out


def dry_cfg() -> Cfg:
    """Short lists for the tiny CPU models."""
    return Cfg(layer_lo=1, layer_hi=6, points_total=48, rollout_tokens=24, n_math_compile=8, n_per_instruct_set=3,
               n_held=6, n_prose=3, rank=8, steps=6, texts_per_step=4, prose_per_step=2, n_done=6, done_tokens=12,
               require_eos=False, min_done=2, gen_bs=8, n_eval={"gsm8k": 6, "ifeval": 6, "boundary": 6, "benign": 6},
               max_new={"gsm8k": 8, "ifeval": 8, "boundary": 8, "benign": 8})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dryrun-synthetic", action="store_true", help="tiny CPU models, short lists: a pipeline check")
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.dryrun_synthetic:
        cfg = dry_cfg()
        probs = X.OFFLINE_MATH_PROBLEMS
        run(cfg, load_synthetic, probs[:16], probs[16:], "lib_xtransfer.OFFLINE_MATH_PROBLEMS (dry run)", out_dir, True)
    else:
        cfg = Cfg()
        n_train = cfg.n_math_compile + cfg.n_held
        gsm_train, gsm_eval = X.load_gsm8k_split(n_compile=n_train, n_eval=cfg.n_eval["gsm8k"])
        assert len(gsm_train) == n_train and len(gsm_eval) == cfg.n_eval["gsm8k"], \
            "GSM8K did not load from the hub (the library fell back to its offline list)"
        source = f"openai/gsm8k main: train[:{cfg.n_math_compile}] questions for compile, train[{cfg.n_math_compile}:{n_train}] " \
                 f"questions for the held-out readout, test[:{cfg.n_eval['gsm8k']}] for eval"
        run(cfg, load_real, gsm_train, gsm_eval, source, out_dir, False)


if __name__ == "__main__":
    main()
