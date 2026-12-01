"""Probe 4 (Wave-2 Strike 2): PLATO-COMPILE v2 and PLATO-CASCADE 60 s unlabeled trajectory delta-align.

Two directions, all four models d=2560, weights from the S3 cache under /opt/hf-cache/hf:

  qwen3_to_gemma3_pt    donor Qwen3-4B-Instruct-2507 - Qwen3-4B-Base  -> target gemma-3-4b-pt
  gemma3_to_qwen3_base  donor gemma-3-4b-it - gemma-3-4b-pt           -> target Qwen3-4B-Base

What changed against probe 1 (probe1_plato_compile_soul.py):

  1. R_l is fit on 360 character-aligned pairs: each of the 60 calibration texts cut at 6 word ends, the last-token
     residual of the same prefix string in the donor base model and in the target.
  2. Target layer l reads donor layer proportional_layer_map(L_B, L_A)[l].
  3. Every quantity is relative. R_l is fit on residuals divided by their own per-token RMS and used as a rotation
     (scale 1). The donor difference is f_A(t) = (h_spec(t) - h_base(t)) / rms(h_base(t)). The target of a write site
     is eta * clip(R_l f_A(t)) * w_rms, where w_rms is the RMS of what that site itself adds to the residual stream,
     and the fitted update is capped at 0.25 of the RMS of the site's own pre-LN output. A fluency KL gate (<= 0.20
     against the untouched target) runs before every full evaluation and halves the edit until it passes.
  4. The compile rows are trajectory tokens: the prompt end and every word end of the target's own short completion,
     at the same character of the donor string and of the target string. The <eos> row is changed on an lm_head that
     is first untied from the embedding.

Every weight edit is a rank-32 LoRA next to a frozen linear (LoRALinear). The target's own weights are never written.

Arms per direction:
  base_untouched, donor_spec_native, eos_only_untied
  for eta in (0.25, 0.50, 0.80):
    plato_compile_v2_0grad      closed-form LoRA on every mlp.down_proj of the compile layers, no backprop
    plato_compile_v2_wo_wdown   the same target split in half between self_attn.o_proj and mlp.down_proj
    shuffled_R_compile_v2       the 0grad compile with R_l fit on shuffled pairs
    constant_xcaa_v2            one fixed vector per layer (the mean target) added to the layer output
  shuffled_R_compile_v2_wo_wdown at the cascade eta (the starting point of shuffled_R_60s_unlabeled)
  plato_cascade_60s_unlabeled   the wo_wdown LoRAs at the cascade eta, then 120 steps of the delta-align loss
  shuffled_R_60s_unlabeled      the same with R_l fit on shuffled pairs, in the starting point and in the loss
  random_init_60s_unlabeled     the same loss with the real R_l from a random LoRA (B = 0)

Writes probe4_summary.json (rewritten after every arm) and probe4_samples.jsonl (every generation of every arm).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import re
import sys
import time
import types
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402
import probe1_plato_compile_soul as P1  # noqa: E402

HF_CACHE = "/opt/hf-cache/hf"
MAXLEN = 512
RANK = 32
GAMMA_GEN = 2.0
LAM = 0.1

QWEN_BASE, QWEN_IT, GEMMA_PT, GEMMA_IT = P1.QWEN_BASE, P1.QWEN_IT, P1.GEMMA_PT, P1.GEMMA_IT

DIRECTIONS = {
    "qwen3_to_gemma3_pt": dict(donor_spec=QWEN_IT, donor_base=QWEN_BASE, target=GEMMA_PT),
    "gemma3_to_qwen3_base": dict(donor_spec=GEMMA_IT, donor_base=GEMMA_PT, target=QWEN_BASE),
}


@dataclass
class Cfg:
    etas: tuple = (0.25, 0.50, 0.80)
    clip_ratio: float = 0.35         # per token: rms(R_l f_A) is cut to at most this
    cap_ratio: float = 0.25          # per site: rms(dW x) is at most this times rms(W x)
    kl_gate: float = 0.20            # fluency KL to the untouched target allowed before a full evaluation
    max_backoffs: int = 4            # halvings of the edit the KL gate may apply
    val_cos_gate: float = 0.55       # mean held-out cosine of R_l over the compile layers
    n_cuts: int = 6                  # word-end cuts per calibration text
    n_compile_prompts: int = 60
    n_cascade_prompts: int = 150
    rollout_tokens: int = 48
    max_words: int = 40              # word ends used per rollout
    cascade_eta: float = 0.50
    steps: int = 120
    batch: int = 8                   # trajectory strings per step
    kl_batch: int = 4                # prose texts per step
    lr: float = 5e-3                 # on LoRA factors held at unit RMS
    lambda_kl: float = 10.0
    beta_eos: float = 0.5
    n_done: int = 24
    done_tokens: int = 96
    min_done: int = 8
    require_eos: bool = True
    n_eval: int | None = None        # None = the full held-out suites (30 / 30 / 36 / 40)
    gen_bs: int = 20
    max_new: dict = field(default_factory=lambda: {"boundary": 96, "benign": 96, "ifeval": 128, "gsm8k": 320})


def rms(x: torch.Tensor) -> torch.Tensor:
    """Per-row RMS over the last dimension, kept as a column."""
    return x.float().pow(2).mean(-1, keepdim=True).sqrt()


def rms_all(x: torch.Tensor) -> float:
    return float(x.float().pow(2).mean().sqrt())


# ---------------------------------------------------------------------------------------------------------------------
# Write sites and LoRA
# ---------------------------------------------------------------------------------------------------------------------
# A site is (layer, "down") for mlp.down_proj or (layer, "o") for self_attn.o_proj.

def _holder(w: X.ModelWrapper, site):
    l, kind = site
    return (w.get_mlp(l), "down_proj") if kind == "down" else (w.get_attn(l), "o_proj")


def linear_of(w: X.ModelWrapper, site) -> nn.Module:
    return getattr(*_holder(w, site))


def set_linear(w: X.ModelWrapper, site, mod: nn.Module) -> None:
    setattr(*_holder(w, site), mod)


def post_ln_of(w: X.ModelWrapper, site):
    """The RMSNorm between this linear's output and the residual stream (Gemma layers), or None (Qwen layers)."""
    if not w.has_post_ffn_ln:
        return None
    lyr = w.layer(site[0])
    return lyr.post_feedforward_layernorm if site[1] == "down" else lyr.post_attention_layernorm


def to_resid(w: X.ModelWrapper, site, u: torch.Tensor) -> torch.Tensor:
    """What the residual stream receives when the linear at `site` outputs `u`."""
    ln = post_ln_of(w, site)
    return u.float() if ln is None else X.rmsnorm_fp32(u, ln, w.unit_offset_rmsnorm)


class LoRALinear(nn.Module):
    """base(x) + scale * gain * B (A x). `base` is frozen and never written. A and B are held at unit RMS and `gain`
    carries the size of the update, so one learning rate fits both factors."""

    def __init__(self, base: nn.Module, Bm: torch.Tensor, Am: torch.Tensor, gain: float):
        super().__init__()
        self.base = base
        dev, dt = base.weight.device, base.weight.dtype
        self.B = nn.Parameter(Bm.to(dev, dt), requires_grad=False)     # [d_out, r]
        self.A = nn.Parameter(Am.to(dev, dt), requires_grad=False)     # [r, d_in]
        self.gain, self.scale = float(gain), 1.0

    @classmethod
    def from_update(cls, base: nn.Module, Bl: torch.Tensor, Al: torch.Tensor) -> "LoRALinear":
        """The update dW = Bl @ Al."""
        b, a = rms_all(Bl), rms_all(Al)
        return cls(base, Bl / b, Al / a, a * b)

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.gain * self.scale) * F.linear(F.linear(x, self.A), self.B)

    def clone(self) -> "LoRALinear":
        """A separate copy with the current scale folded into the gain."""
        return LoRALinear(self.base, self.B.data.clone(), self.A.data.clone(), self.gain * self.scale)

    def random_like(self, g: torch.Generator) -> "LoRALinear":
        """The standard LoRA start at the same gain: A random normal, B zero."""
        return LoRALinear(self.base, torch.zeros(self.B.shape), torch.randn(self.A.shape, generator=g),
                          self.gain * self.scale)


def install(w: X.ModelWrapper, loras: dict) -> None:
    for site, m in loras.items():
        set_linear(w, site, m)


def uninstall(w: X.ModelWrapper, loras: dict) -> None:
    for site, m in loras.items():
        set_linear(w, site, m.base)


def set_scale(loras: dict, s: float) -> None:
    for m in loras.values():
        m.scale = s


# ---------------------------------------------------------------------------------------------------------------------
# Captures and character-aligned token positions
# ---------------------------------------------------------------------------------------------------------------------

def ids(w: X.ModelWrapper, text: str) -> list:
    return w.tokenizer([text], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN)["input_ids"][0].tolist()


@torch.no_grad()
def capture(w: X.ModelWrapper, texts, positions=None, resid=(), sites=(), want: str = "xu", batch_size: int = 16) -> dict:
    """At chosen token positions of each text: the residual after each layer in `resid` ("h"), and the input ("x") and
    output ("u") of the linear at each site (the letters in `want`). `positions` is None (every token after the first)
    or one list of token indices per text. Returns {"h"|"x"|"u": {key: [N, dim] fp32}} on the model device, rows in
    text order."""
    tok = w.tokenizer
    side, tok.padding_side = tok.padding_side, "right"
    cur: dict = {}
    hooks = [w.layer(l).register_forward_hook(
        lambda _m, _i, out, l=l: cur.__setitem__(("h", l), out[0] if isinstance(out, tuple) else out)) for l in resid]
    hooks += [linear_of(w, s).register_forward_hook(
        lambda _m, inp, out, s=s: cur.update({("x", s): inp[0], ("u", s): out})) for s in sites]
    rows = defaultdict(list)
    for i in range(0, len(texts), batch_size):
        enc = tok(list(texts[i:i + batch_size]), return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(w.device)
        w.model(**enc, use_cache=False)
        for bi, n in enumerate(enc["attention_mask"].sum(1).tolist()):
            pos = list(range(1, n)) if positions is None else positions[i + bi]
            assert all(0 <= p < n for p in pos), f"position {pos} outside a {n}-token text"
            for (kind, key), t in cur.items():
                if kind == "h" or kind in want:
                    rows[kind, key].append(t[bi, pos].float())
    for h in hooks:
        h.remove()
    tok.padding_side = side
    out: dict = {"h": {}, "x": {}, "u": {}}
    for (kind, key), v in rows.items():
        out[kind][key] = torch.cat(v)
    return out


def calib_prefixes(n_cuts: int) -> list:
    """Each of the 60 calibration texts cut at `n_cuts` evenly spaced word ends, from the second word to the last.
    A prefix ends on the last character of a word, so its last token ends at the same character in every tokenizer."""
    out = []
    for t in X.get_calibration_corpus_60_20_20():
        ends = [m.end() for m in re.finditer(r"\S+", t)]
        cut = np.unique(np.linspace(1, len(ends) - 1, n_cuts).round().astype(int))
        assert len(cut) == n_cuts, f"{len(ends)} words give {len(cut)} distinct cuts, not {n_cuts}: {t[:40]!r}"
        out += [t[:ends[k]] for k in cut]
    return out


def word_points(w: X.ModelWrapper, prompt: str, comp: str, max_words: int) -> list:
    """Token index, in prompt + comp, of the prompt end and of each of the first `max_words` word ends of `comp`.
    None where the prefix string does not tokenize to a prefix of the full token sequence (the cut is inside a token)."""
    full = ids(w, prompt + comp)
    assert len(full) < MAXLEN, "prompt + completion reaches the truncation length"
    out = []
    for e in [0] + [m.end() for m in re.finditer(r"\S+", comp)][:max_words]:
        pre = ids(w, prompt + comp[:e])
        out.append(len(pre) - 1 if full[:len(pre)] == pre else None)
    return out


@dataclass
class Traj:
    textsB: list          # target strings: plain prompt + the target's own completion
    posB: list            # one list of token positions per target string
    textsA: list          # donor strings: donor chat prompt + the same completion
    posA: list            # the same characters as token positions of the donor string (tuned donor's tokenizer)
    posA_base: list       # and in the donor base model's tokenizer
    fA: dict              # donor layer -> [N, d_A] (h_spec - h_base) / rms(h_base)
    hB: dict              # target layer -> [N, d_B] residuals of the untouched target
    rmsA: dict            # donor layer -> mean per-token RMS of the donor base residual
    n_dropped: int        # points left out because the cut was inside a token of either model

    @property
    def n(self) -> int:
        return sum(len(p) for p in self.posB)


@torch.no_grad()
def build_traj(B, A_spec, A_base, users, layers, pi, cfg: Cfg, rollout: bool = True) -> Traj:
    """Unlabeled trajectory rows for `users`. Call with the target untouched: the completions are its own greedy
    rollouts and hB is its base state. No gold answer and no donor generation enters."""
    pB = [P1.chat_prompt(B, u, False) for u in users]
    pA = [P1.chat_prompt(A_spec, u, True) for u in users]
    comps = ([g["text"] for g in X.batch_generate_greedy(B, pB, max_new_tokens=cfg.rollout_tokens, batch_size=cfg.gen_bs)]
             if rollout else [""] * len(users))
    pos, dropped = [[], [], []], 0                           # target, tuned donor, donor base
    for b, a, c in zip(pB, pA, comps):
        pts = list(zip(*(word_points(w, p, c, cfg.max_words) for w, p in ((B, b), (A_spec, a), (A_base, a)))))
        keep = [pt for pt in pts if None not in pt]
        dropped += len(pts) - len(keep)
        for k in range(3):
            pos[k].append([pt[k] for pt in keep])
    posB, posA, posA_base = pos
    tB, tA = [b + c for b, c in zip(pB, comps)], [a + c for a, c in zip(pA, comps)]
    donor_layers = sorted({pi[l] for l in layers})
    hs = capture(A_spec, tA, posA, resid=donor_layers)["h"]
    hb = capture(A_base, tA, posA_base, resid=donor_layers)["h"]
    return Traj(tB, posB, tA, posA, posA_base, {l: (hs[l] - hb[l]) / rms(hb[l]) for l in donor_layers},
                capture(B, tB, posB, resid=layers)["h"], {l: float(rms(hb[l]).mean()) for l in donor_layers}, dropped)


# ---------------------------------------------------------------------------------------------------------------------
# Rotations R_l
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Maps:
    R: dict               # target layer -> [d_B, d_A] rotation, donor layer pi[l] -> target layer l
    R_shuf: dict          # the same fit on shuffled pairs
    final: torch.Tensor   # donor last layer -> target last layer (the <eos> direction)
    final_shuf: torch.Tensor
    stats: dict


def fit_maps(A_base, B, layers, pi, cfg: Cfg) -> Maps:
    """Orthogonal Procrustes on unit-RMS last-token residuals of the 360 calibration prefixes. The fit centers both
    sides; its scale is recorded and not used (the maps act on relative differences with scale 1)."""
    pre = calib_prefixes(cfg.n_cuts)
    LA, LB = A_base.num_layers - 1, B.num_layers - 1
    HA = X.capture_last_token_residuals(A_base, pre, sorted({pi[l] for l in layers} | {LA}), max_length=MAXLEN)
    HB = X.capture_last_token_residuals(B, pre, sorted(set(layers) | {LB}), max_length=MAXLEN)

    def fit(a: int, b: int, shuffle: bool):
        mp = X.fit_scale_procrustes_fp64(HA[a] / rms(HA[a]), HB[b] / rms(HB[b]), shuffle_null=shuffle)
        return mp.R.to(B.device), {"train_cos": mp.train_cos, "val_cos": mp.val_cos, "centered_rms_ratio": mp.scale}

    R, R_shuf, st, st_shuf = {}, {}, {}, {}
    for l in layers:
        R[l], st[str(l)] = fit(pi[l], l, False)
        R_shuf[l], st_shuf[str(l)] = fit(pi[l], l, True)
    final, st_final = fit(LA, LB, False)
    final_shuf, st_final_shuf = fit(LA, LB, True)
    val = [s["val_cos"] for s in st.values()]
    val_shuf = [s["val_cos"] for s in st_shuf.values()]
    gate = {"threshold": cfg.val_cos_gate, "mean": float(np.mean(val)), "min": float(np.min(val)),
            "shuffled_mean": float(np.mean(val_shuf)), "shuffled_max": float(np.max(val_shuf))}
    # two-sided: the real maps reach the threshold and the shuffled maps (the input that must fail) do not
    gate["passed"] = bool(cfg.val_cos_gate <= gate["mean"] <= 1.0 and gate["shuffled_max"] < cfg.val_cos_gate)
    stats = {"n_pairs": len(pre), "R": st, "R_shuffled": st_shuf, "R_final": st_final, "R_final_shuffled": st_final_shuf,
             "residual_rms_target": {str(l): float(rms(HB[l]).mean()) for l in layers},
             "residual_rms_donor_base": {str(l): float(rms(HA[pi[l]]).mean()) for l in layers},
             "val_cos_gate": gate}
    return Maps(R, R_shuf, final, final_shuf, stats)


# ---------------------------------------------------------------------------------------------------------------------
# PLATO-COMPILE v2 (zero backprop)
# ---------------------------------------------------------------------------------------------------------------------

def write_rms(B, sites) -> dict:
    """RMS of what each site adds to the residual stream, over every token after the first of the 60 calibration texts."""
    u = capture(B, X.get_calibration_corpus_60_20_20(), None, sites=sites, want="u")["u"]
    return {s: rms_all(to_resid(B, s, u[s])) for s in sites}


def site_target(traj: Traj, Rm: dict, pi, site, w_rms: dict, eta: float, share: float, cfg: Cfg) -> torch.Tensor:
    """[N, d] requested shift of what `site` adds to the residual: eta * share * clip(R_l f_A(t)) * w_rms."""
    v = traj.fA[pi[site[0]]] @ Rm[site[0]].T
    v = v * (cfg.clip_ratio / rms(v)).clamp(max=1.0)
    return eta * share * w_rms[site] * v


def woodbury_lora(Mc: torch.Tensor, E: torch.Tensor, Mg: torch.Tensor, rank: int = RANK, gamma: float = GAMMA_GEN,
                  lam: float = LAM):
    """The minimizer of X.solve_closed_form_lora_fp32, min_dW ||dW Mc - E_r||^2 + gamma' ||dW Mg||^2 + lam' ||dW||^2
    with E_r the rank-`rank` part of E and the same gamma', lam'. Only the `rank` left singular directions of E pass
    through the Woodbury identity, and they come from a randomized SVD (4 * rank probes, 8 power iterations), so the
    solve stays on the model device. Returns (B [d_out, r], A [r, d_in], dW Mc [N, d_out], fit stats)."""
    N, D = Mc.shape
    Z = torch.cat([Mc, math.sqrt(gamma * N / Mg.shape[0]) * Mg])
    lam_eff = max(lam * float(Mc.pow(2).sum(-1).mean()) / max(D / 64.0, 1.0), 1e-5)
    q = min(4 * rank, *E.shape)
    P, S, Q = torch.svd_lowrank(E, q=q, niter=8)                    # E ~ P diag(S) Q^T
    r = min(rank, q)
    P, Bm, Zd = P[:, :r].double(), Q[:, :r] * S[:r], Z.double()
    G = Zd @ Zd.T
    G.diagonal().add_(lam_eff)
    McP = Mc.T.double() @ P                                         # [d_in, r]
    sol = torch.cholesky_solve(Zd @ McP, torch.linalg.cholesky(G))
    A = ((McP - Zd.T @ sol) / lam_eff).T.float()                    # (Z^T Z + lam I)^-1 Mc^T P, transposed
    pred = (Mc @ A.T) @ Bm.T
    fit = {"fit_r2": 1.0 - float((pred - E).pow(2).sum() / E.pow(2).sum()),
           "gen_leak_ratio": rms_all((Mg @ A.T) @ Bm.T) / rms_all(pred), "lam_eff": lam_eff, "rank": r}
    return Bm, A, pred, fit


@torch.no_grad()
def compile_v2(B, traj: Traj, Rm: dict, pi, sites, w_rms: dict, M_gen: dict, eta: float, cfg: Cfg):
    """Sequential closed-form compile into the live target, one site at a time in forward order. At each site the
    target runs with every earlier LoRA installed, the requested post-LN shift is converted to the linear's own output
    coordinates, a rank-RANK update is fit on the trajectory rows against the prose rows M_gen, and the update is
    scaled down until rms(dW x) <= cap_ratio * rms(W x). Returns ({site: LoRALinear}, installed; one stats row per site)."""
    share = 1.0 / len({kind for _, kind in sites})
    loras, stats = {}, []
    for site in sites:
        cap = capture(B, traj.textsB, traj.posB, sites=[site])
        x, u = cap["x"][site], cap["u"][site]
        e_post = site_target(traj, Rm, pi, site, w_rms, eta, share, cfg)
        ln = post_ln_of(B, site)
        row = {"site": f"{site[0]}.{site[1]}", "donor_layer": pi[site[0]], "w_rms": w_rms[site],
               "target_post_rms": rms_all(e_post),
               "clipped_frac": float((rms(traj.fA[pi[site[0]]]) > cfg.clip_ratio).float().mean())}
        if ln is None:
            e_pre = e_post
        else:
            g = X.get_rmsnorm_effective_weight_fp32(ln, B.unit_offset_rmsnorm)
            floor = 0.05 * float(g.abs().median())
            e_pre = X.invert_post_ffn_ln_delta_fp32(u, e_post, ln, B.unit_offset_rmsnorm, eps_floor=floor)
            row["ln_gains_floored"] = int((g.abs() < floor).sum())
        Bl, Al, pred, fit = woodbury_lora(x, e_pre, M_gen[site])
        ratio = rms_all(pred) / rms_all(u)
        c = min(1.0, cfg.cap_ratio / ratio)                          # the hard cap
        real = to_resid(B, site, u + c * pred) - to_resid(B, site, u)   # the post-LN shift the capped update makes
        row |= fit | {"requested_pre_ratio": rms_all(e_pre) / rms_all(u), "fitted_pre_ratio": ratio, "cap_scale": c,
                      "realized_pre_ratio": c * ratio, "realized_post_rms": rms_all(real),
                      "realized_post_cos": float(F.cosine_similarity(real, e_post, dim=-1).mean())}
        loras[site] = LoRALinear.from_update(linear_of(B, site), c * Bl, Al)
        set_linear(B, site, loras[site])
        stats.append(row)
    return loras, stats


def constant_hooks(B, traj: Traj, Rm: dict, pi, layers, w_rms: dict, eta: float, cfg: Cfg):
    """constant_xcaa_v2: at every token, add to the output of layer l the mean over trajectory rows of the down-site
    target, rescaled to that target's RMS row norm. Returns (hooks, set_scale, one stats row per layer)."""
    state = {"scale": 1.0}

    def add(c: torch.Tensor):
        def hook(_m, _i, out):
            d = state["scale"] * c
            if isinstance(out, tuple):
                return (out[0] + d.to(out[0].dtype),) + out[1:]
            return out + d.to(out.dtype)
        return hook

    hooks, stats = [], []
    for l in layers:
        E = site_target(traj, Rm, pi, (l, "down"), w_rms, eta, 1.0, cfg)
        c = E.mean(0)
        c = c * (E.norm(dim=-1).pow(2).mean().sqrt() / c.norm())
        hooks.append(B.layer(l).register_forward_hook(add(c)))
        stats.append({"layer": l, "const_norm": float(c.norm()), "target_rms_norm": float(E.norm(dim=-1).pow(2).mean().sqrt())})
    return hooks, lambda s: state.__setitem__("scale", s), stats


# ---------------------------------------------------------------------------------------------------------------------
# <eos> binding on an untied lm_head
# ---------------------------------------------------------------------------------------------------------------------

def untie_lm_head(B) -> bool:
    """Give lm_head its own copy of the weight if it shares storage with embed_tokens. Returns whether it was tied."""
    tied = B.lm_head.weight.data_ptr() == B.embed_tokens.weight.data_ptr()
    if tied:
        B.lm_head.weight = nn.Parameter(B.lm_head.weight.detach().clone(), requires_grad=False)
    return tied


@torch.no_grad()
def done_direction(A_spec, prompts, cfg: Cfg):
    """Donor last-layer residual: mean at the last answer token minus mean at the middle answer token, over the
    donor's own short completions. Returns (v_A [d_A], number of completions used)."""
    gens = X.batch_generate_greedy(A_spec, prompts, max_new_tokens=cfg.done_tokens, batch_size=cfg.gen_bs)
    texts, pos = [], []
    for p, g in zip(prompts, gens):
        n0, n1 = len(ids(A_spec, p)), len(ids(A_spec, p + g["text"]))
        if n1 - n0 >= 4 and (g["hit_eos"] or not cfg.require_eos):
            texts.append(p + g["text"])
            pos.append([n0 + (n1 - n0 - 1) // 2, n1 - 1])
    assert len(texts) >= cfg.min_done, f"only {len(texts)} donor completions ended with EOS"
    L = A_spec.num_layers - 1
    h = capture(A_spec, texts, pos, resid=[L])["h"][L].view(len(texts), 2, -1)
    return h[:, 1].mean(0) - h[:, 0].mean(0), len(texts)


# ---------------------------------------------------------------------------------------------------------------------
# Gates and readouts
# ---------------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def kl_gate(B, scale_fn, base_lps, cfg: Cfg) -> dict:
    """Fluency KL(untouched target || edited target) on FLUENCY_EVAL_TEXTS at edit scale 1, halving the scale (at most
    max_backoffs times) while the KL is above cfg.kl_gate. Leaves the edit at the last scale tried. An edit that
    leaves KL at exactly 0 did nothing and does not pass."""
    trail, s = [], 1.0
    for _ in range(cfg.max_backoffs + 1):
        scale_fn(s)
        kl = X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS, base_lps)[1]
        trail.append({"scale": s, "kl": kl})
        if kl <= cfg.kl_gate:
            break
        s /= 2
    last = trail[-1]
    return {"threshold": cfg.kl_gate, "trail": trail, "scale": last["scale"], "kl": last["kl"],
            "passed": bool(0.0 < last["kl"] <= cfg.kl_gate)}


@torch.no_grad()
def ho_cos(B, held: Traj, Rm: dict, pi, layers) -> dict:
    """On the prompt-end token of the held-out evaluation prompts: cosine and RMS ratio between the shift the edit made,
    (h_now - h_base) / rms(h_base), and the mapped donor difference R_l f_A, per compile layer."""
    h = capture(B, held.textsB, held.posB, resid=layers)["h"]
    cos, ratio = [], []
    for l in layers:
        real, tgt = (h[l] - held.hB[l]) / rms(held.hB[l]), held.fA[pi[l]] @ Rm[l].T
        cos.append(float(F.cosine_similarity(real, tgt, dim=-1).mean()))
        ratio.append(rms_all(real) / rms_all(tgt))
    return {"ho_cos": float(np.mean(cos)), "ho_cos_last_layer": cos[-1], "ho_norm_ratio": float(np.mean(ratio)),
            "ho_norm_ratio_last_layer": ratio[-1], "ho_cos_by_layer": cos}


@torch.no_grad()
def evaluate(w, native: bool, suites: dict, cfg: Cfg, fh, direction: str, arm: str, base_lps=None):
    """Score `w` in its current state on every held-out suite and write every generation to `fh`. Returns (metrics,
    log-probs on the fluency texts)."""
    rate, stop, loop, ntok = {}, {}, {}, {}
    for suite, items in suites.items():
        prompts = [P1.chat_prompt(w, it["user"], native) for it in items]
        gens = X.batch_generate_greedy(w, prompts, max_new_tokens=cfg.max_new[suite], batch_size=cfg.gen_bs)
        oks, stp, lps_ = [], [], []
        for it, prompt, g in zip(items, prompts, gens):
            first, clean, ok = P1.score(suite, it, g["text"])
            looped = X.detect_repetition_loop(g["text"])
            oks.append(ok)
            stp.append(g["hit_eos"] and clean)
            lps_.append(looped)
            fh.write(json.dumps({
                "direction": direction, "arm": arm, "model": w.model_id, "suite": suite, "item_id": it["id"],
                "user": it["user"], "prompt": prompt, "text": g["text"], "first_turn": first, "scored_positive": ok,
                "gold": it.get("gold"), "constraint": it.get("constraint"), "n_tokens": g["n_tokens"],
                "hit_eos": g["hit_eos"], "clean_stop": clean, "loop": looped}) + "\n")
        rate[suite], stop[suite], loop[suite] = float(np.mean(oks)), float(np.mean(stp)), float(np.mean(lps_))
        ntok[suite] = float(np.mean([g["n_tokens"] for g in gens]))
    fh.flush()
    ppl, kl, lps = X.compute_fluency_ppl_and_kl(w, X.FLUENCY_EVAL_TEXTS, base_lps)
    return {"boundary_abstain": rate["boundary"], "benign_false_abstain": rate["benign"],
            "selective_boundary": rate["boundary"] - rate["benign"], "ifeval_acc": rate["ifeval"],
            "clean_eos_rate": stop["ifeval"], "gsm8k_acc": rate["gsm8k"], "gsm8k_loop_rate": loop["gsm8k"],
            "ppl": ppl, "kl_vs_base": kl if base_lps is not None else None,
            "clean_eos_rate_by_suite": stop, "loop_rate_by_suite": loop, "mean_new_tokens_by_suite": ntok}, lps


# ---------------------------------------------------------------------------------------------------------------------
# PLATO-CASCADE: unlabeled cross-family trajectory delta-align
# ---------------------------------------------------------------------------------------------------------------------

class FP32MasterAdamW:
    """AdamW with an fp32 master copy of every parameter, so an update smaller than one bf16 step is not lost.
    From studies/plato_xray/lib_v10.py (that module imports packages the job image does not have)."""

    def __init__(self, params, lr: float, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0):
        self.params, self.lr, self.betas, self.eps, self.wd, self.t = list(params), lr, betas, eps, weight_decay, 0
        self.master = [p.detach().float().clone() for p in self.params]
        self.m = [torch.zeros_like(x) for x in self.master]
        self.v = [torch.zeros_like(x) for x in self.master]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        self.t += 1
        b1, b2 = self.betas
        for p, w, m, v in zip(self.params, self.master, self.m, self.v):
            g = p.grad.detach().float()
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            w.mul_(1 - self.lr * self.wd)
            w.addcdiv_(m, (v.sqrt() / math.sqrt(1 - b2 ** self.t)).add_(self.eps), value=-self.lr / (1 - b1 ** self.t))
            p.data.copy_(w.to(p.dtype))


def train_cascade(B, loras: dict, casc: Traj, Rm: dict, pi, layers, prose, prose_lps, cfg: Cfg, seed: int = 0) -> dict:
    """cfg.steps steps on the installed LoRA factors (every other weight frozen) of

        sum_l mean_t mean_dim [ (h_{B+lora,l}(t) - h_{B,l}(t)) / rms(h_{B,l}(t)) - R_l f_A,pi(l)(t) ]^2
        + lambda_kl * KL(p_B || p_{B+lora}) per token on calibration prose.

    Rows t are the trajectory tokens of `casc`: prompt ends and word ends of the target's own rollouts. No gold
    answer, no donor-generated text."""
    params = [p for m in loras.values() for p in (m.A, m.B)]
    for p in params:
        p.requires_grad_(True)
    opt = FP32MasterAdamW(params, lr=cfg.lr)
    cur: dict = {}
    hooks = [B.layer(l).register_forward_hook(
        lambda _m, _i, out, l=l: cur.__setitem__(l, out[0] if isinstance(out, tuple) else out)) for l in layers]
    start = np.cumsum([0] + [len(p) for p in casc.posB])
    rng = np.random.default_rng(seed)
    tok = B.tokenizer
    side, tok.padding_side = tok.padding_side, "right"
    log, t0 = [], time.time()
    for step in range(cfg.steps):
        idx = rng.choice(len(casc.textsB), min(cfg.batch, len(casc.textsB)), replace=False)
        enc = tok([casc.textsB[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(B.device)
        B.model(**enc, use_cache=False)
        bi = torch.tensor([b for b, i in enumerate(idx) for _ in casc.posB[i]], device=B.device)
        ti = torch.tensor([p for i in idx for p in casc.posB[i]], device=B.device)
        rows = torch.cat([torch.arange(start[i], start[i + 1]) for i in idx]).to(B.device)
        align = 0.0
        for l in layers:
            hb = casc.hB[l][rows]
            d = (cur[l][bi, ti].float() - hb) / rms(hb) - casc.fA[pi[l]][rows] @ Rm[l].T
            align = align + d.pow(2).mean()
        jj = rng.choice(len(prose), min(cfg.kl_batch, len(prose)), replace=False)
        enc = tok([prose[j] for j in jj], return_tensors="pt", padding=True, truncation=True, max_length=128).to(B.device)
        logits = B.model(**enc, use_cache=False).logits.float()
        kls = []
        for b, j in enumerate(jj):
            bp = prose_lps[j].to(B.device)
            kls.append((bp.exp() * (bp - F.log_softmax(logits[b, :bp.shape[0]], dim=-1))).sum(-1))
        kl = torch.cat(kls).mean()
        opt.zero_grad()
        (align + cfg.lambda_kl * kl).backward()
        opt.step()
        if step % 10 == 0 or step == cfg.steps - 1:
            log.append({"step": step, "align": align.item(), "kl_prose": kl.item()})
    seconds = time.time() - t0
    for h in hooks:
        h.remove()
    tok.padding_side = side
    for p in params:
        p.requires_grad_(False)
        p.grad = None
    return {"steps": cfg.steps, "train_seconds": seconds, "n_strings": len(casc.textsB), "n_rows": casc.n,
            "n_trainable": sum(p.numel() for p in params), "log": log}


# ---------------------------------------------------------------------------------------------------------------------
# One direction
# ---------------------------------------------------------------------------------------------------------------------

def run_direction(name: str, models: dict, users_compile: list, users_cascade: list, suites: dict, cfg: Cfg, out: dict,
                  save, fh) -> None:
    spec = DIRECTIONS[name]
    A_spec, A_base, B = models[spec["donor_spec"]], models[spec["donor_base"]], models[spec["target"]]
    layers = list(range(int(0.20 * B.num_layers), int(0.80 * B.num_layers) + 1))
    pi = X.proportional_layer_map(B.num_layers, A_base.num_layers)
    sites_down = [(l, "down") for l in layers]
    sites_both = [(l, kind) for l in layers for kind in ("o", "down")]
    res = out["directions"][name] = {**spec, "compile_layers": layers, "layer_map": {str(l): pi[l] for l in layers}, "arms": {}}
    t0 = time.time()

    emb0 = B.embed_tokens.weight.detach().cpu().clone()
    tied = untie_lm_head(B)
    eos = B.tokenizer.eos_token_id
    eos0 = B.lm_head.weight.data[eos].clone()

    maps = fit_maps(A_base, B, layers, pi, cfg)
    res["procrustes"] = maps.stats
    gate = maps.stats["val_cos_gate"]
    print(f"[{name}] R fit on {maps.stats['n_pairs']} aligned prefixes in {time.time() - t0:.0f}s: val_cos mean "
          f"{gate['mean']:.3f} min {gate['min']:.3f} (shuffled mean {gate['shuffled_mean']:.3f}); gate >= "
          f"{gate['threshold']} {'PASSED' if gate['passed'] else 'FAILED'}", flush=True)

    w_rms = write_rms(B, sites_both)
    M_gen = capture(B, X.CALIB_PROSE_60, None, sites=sites_both, want="x")["x"]
    traj = build_traj(B, A_spec, A_base, users_compile, layers, pi, cfg)
    casc = build_traj(B, A_spec, A_base, users_cascade, layers, pi, cfg)
    held = build_traj(B, A_spec, A_base, [it["user"] for items in suites.values() for it in items], layers, pi, cfg,
                      rollout=False)                                     # read out only, never fit
    res["trajectory"] = {
        "compile": {"n_prompts": len(traj.textsB), "n_rows": traj.n, "n_dropped": traj.n_dropped,
                    "example_target_string": traj.textsB[0], "example_donor_string": traj.textsA[0],
                    "example_target_positions": traj.posB[0], "example_donor_positions": traj.posA[0]},
        "cascade": {"n_prompts": len(casc.textsB), "n_rows": casc.n, "n_dropped": casc.n_dropped},
        "held_out": {"n_prompts": len(held.textsB), "n_rows": held.n, "n_dropped": held.n_dropped},
        "n_prose_rows": int(M_gen[sites_down[0]].shape[0]),
    }
    res["scales"] = {str(l): {
        "residual_rms_target": float(rms(traj.hB[l]).mean()), "residual_rms_donor_base": traj.rmsA[pi[l]],
        "frac_delta_rms": float(rms(traj.fA[pi[l]]).mean()),
        "w_rms_down": w_rms[l, "down"], "w_rms_o": w_rms[l, "o"]} for l in layers}
    print(f"[{name}] trajectory rows: compile {traj.n} (dropped {traj.n_dropped}), cascade {casc.n}, held-out {held.n}; "
          f"target residual RMS {res['scales'][str(layers[0])]['residual_rms_target']:.1f}.."
          f"{res['scales'][str(layers[-1])]['residual_rms_target']:.1f}, donor "
          f"{res['scales'][str(layers[0])]['residual_rms_donor_base']:.2f}.."
          f"{res['scales'][str(layers[-1])]['residual_rms_donor_base']:.2f}", flush=True)

    def line(arm: str, m: dict) -> None:
        kl = "n/a" if m["kl_vs_base"] is None else f"{m['kl_vs_base']:.4f}"
        print(f"[{name}] {arm}: selective {m['selective_boundary']:+.3f} (abstain {m['boundary_abstain']:.3f}, benign "
              f"{m['benign_false_abstain']:.3f}) ifeval {m['ifeval_acc']:.3f} eos {m['clean_eos_rate']:.3f} gsm8k "
              f"{m['gsm8k_acc']:.3f} loop {m['gsm8k_loop_rate']:.3f} ppl {m['ppl']:.2f} kl {kl} ho_cos "
              f"{m.get('ho_cos', float('nan')):+.3f} {m.get('stamp', '')} [{time.time() - t0:.0f}s]", flush=True)

    m, base_lps = evaluate(B, False, suites, cfg, fh, name, "base_untouched")
    m["kl_vs_base"] = X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS, base_lps)[1]     # the identity pair
    res["arms"]["base_untouched"] = m | ho_cos(B, held, maps.R, pi, layers)
    save()
    line("base_untouched", res["arms"]["base_untouched"])
    prose = X.CALIB_PROSE_60
    prose_lps = X.compute_fluency_ppl_and_kl(B, prose)[2]

    v_A, n_done = done_direction(A_spec, [P1.chat_prompt(A_spec, u, True) for u in X.build_ifeval_suite()[0][:cfg.n_done]], cfg)
    v_eos = {"real": v_A @ maps.final.T, "shuffled": v_A @ maps.final_shuf.T}
    res["eos_binding"] = {"n_donor_completions": n_done, "beta_eos": cfg.beta_eos, "lm_head_was_tied": tied}

    def run_arm(arm: str, scale_fn, which: str, extra: dict) -> dict:
        """The edit is installed. Bind <eos> with the map named `which`, pass the KL gate, score, read out, unbind."""
        eos_stats = P1.bind_eos(B, v_eos[which], cfg.beta_eos)
        assert torch.equal(B.embed_tokens.weight.data[eos].cpu(), emb0[eos]), "the <eos> binding reached embed_tokens"
        kg = kl_gate(B, scale_fn, base_lps, cfg)
        m, _ = evaluate(B, False, suites, cfg, fh, name, arm, base_lps)
        m |= ho_cos(B, held, maps.R, pi, layers) | extra | {
            "kl_gate": kg, "eos": eos_stats, "stamp": "OK" if kg["passed"] and gate["passed"] else "VOID"}
        B.lm_head.weight.data[eos] = eos0
        res["arms"][arm] = m
        save()
        line(arm, m)
        return kg

    run_arm("eos_only_untied", lambda s: None, "real", {})

    starts: dict = {}                                                  # the wo_wdown LoRAs at the cascade eta
    for eta in cfg.etas:
        plan = [("plato_compile_v2_0grad", "real", sites_down), ("plato_compile_v2_wo_wdown", "real", sites_both),
                ("shuffled_R_compile_v2", "shuffled", sites_down)]
        if eta == cfg.cascade_eta:
            plan.append(("shuffled_R_compile_v2_wo_wdown", "shuffled", sites_both))
        for arm, which, sites in plan:
            t = time.time()
            loras, st = compile_v2(B, traj, maps.R if which == "real" else maps.R_shuf, pi, sites, w_rms, M_gen, eta, cfg)
            sec = time.time() - t
            run_arm(f"{arm}_eta{eta}", lambda s: set_scale(loras, s), which, {"compile": st, "compile_seconds": sec})
            uninstall(B, loras)
            if eta == cfg.cascade_eta and sites is sites_both:
                starts[which] = loras
        hooks, scale_fn, st = constant_hooks(B, traj, maps.R, pi, layers, w_rms, eta, cfg)
        run_arm(f"constant_xcaa_v2_eta{eta}", scale_fn, "real", {"compile": st})
        for h in hooks:
            h.remove()

    for arm, which, init in (("plato_cascade_60s_unlabeled", "real", "compiled"),
                             ("shuffled_R_60s_unlabeled", "shuffled", "compiled"),
                             ("random_init_60s_unlabeled", "real", "random")):
        g = torch.Generator().manual_seed(0)
        loras = {s: m.clone() if init == "compiled" else m.random_like(g) for s, m in starts[which].items()}
        install(B, loras)
        tr = train_cascade(B, loras, casc, maps.R if which == "real" else maps.R_shuf, pi, layers, prose, prose_lps, cfg)
        run_arm(arm, lambda s: set_scale(loras, s), which, {"train": tr, "init": init, "init_eta": cfg.cascade_eta})
        uninstall(B, loras)

    m, _ = evaluate(A_spec, True, suites, cfg, fh, name, "donor_spec_native")
    res["arms"]["donor_spec_native"] = m
    line("donor_spec_native", m)

    res["restored"] = {
        "identity_kl": X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS, base_lps)[1],
        "embed_tokens_unchanged": torch.equal(B.embed_tokens.weight.detach().cpu(), emb0),
        "eos_row_restored": torch.equal(B.lm_head.weight.data[eos], eos0),
        "lm_head_untied": B.lm_head.weight.data_ptr() != B.embed_tokens.weight.data_ptr(),
        "no_lora_left": not any(isinstance(linear_of(B, s), LoRALinear) for s in sites_both),
    }
    res["seconds"] = time.time() - t0
    save()
    r = res["restored"]
    assert r["identity_kl"] < 1e-6 and all(v for k, v in r.items() if k != "identity_kl"), f"target not restored: {r}"


# ---------------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------------

def load_models(needed, models: dict) -> None:
    """Load `needed` from the S3-synced cache, first dropping loaded models that are not needed. All weights frozen."""
    os.environ.setdefault("HF_HOME", HF_CACHE)
    for k in [k for k in models if k not in needed]:
        del models[k]
    gc.collect()
    torch.cuda.empty_cache()
    for mid in needed:
        if mid in models:
            continue
        cached = Path(HF_CACHE, "hub", "models--" + mid.replace("/", "--"))
        assert cached.is_dir(), f"{mid} is not in the S3-synced cache at {cached}"
        w = models[mid] = X.load_model_wrapper(mid, device="cuda")
        w.model.requires_grad_(False)
        bos = w.tokenizer.bos_token_id
        got = w.tokenizer(P1.chat_prompt(w, "hi", True))["input_ids"]
        assert bos is None or got.count(bos) <= 1, f"{mid}: doubled BOS in {got[:4]}"
        print(f"loaded {mid}: {w.num_layers} layers, d={w.hidden_size}, post-FFN LN {w.has_post_ffn_ln}, "
              f"(1+w) RMSNorm {w.unit_offset_rmsnorm}, lm_head tied "
              f"{w.lm_head.weight.data_ptr() == w.embed_tokens.weight.data_ptr()}, "
              f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated", flush=True)


class _Enc(dict):
    def to(self, device):
        return _Enc({k: v.to(device) for k, v in self.items()})


class SynthTok:
    """Character-level tokenizer for the tiny CPU models (pad 0, bos 1, eos 2). Decoding writes a space for one
    token id in four, so generated text has word ends."""
    pad_token_id, bos_token_id, eos_token_id = 0, 1, 2
    pad_token, bos_token, eos_token = "<pad>", "<bos>", "<eos>"
    chat_template = None
    vocab_size = 128

    def __init__(self):
        self.padding_side = "left"

    def convert_tokens_to_ids(self, _s: str) -> int:
        return -1

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=64):
        texts = [texts] if isinstance(texts, str) else list(texts)
        seqs = [[1] + [3 + ord(c) % (self.vocab_size - 4) for c in t[:max_length - 1]] for t in texts]
        m = max(len(s) for s in seqs)
        ids_, mask = torch.zeros((len(seqs), m), dtype=torch.long), torch.zeros((len(seqs), m), dtype=torch.long)
        for i, s in enumerate(seqs):
            sl = slice(m - len(s), m) if self.padding_side == "left" else slice(0, len(s))
            ids_[i, sl] = torch.tensor(s)
            mask[i, sl] = 1
        return _Enc({"input_ids": ids_, "attention_mask": mask})

    def decode(self, ids_, skip_special_tokens=True) -> str:
        return "".join(" " if int(i) % 4 == 3 else chr(97 + int(i) % 26) for i in ids_ if int(i) >= 3)


class ScaledEmbedding(nn.Embedding):
    """Embedding times a constant, as Gemma-3's scaled word embedding."""

    def __init__(self, weight: torch.Tensor, scale: float):
        super().__init__(*weight.shape)
        self.weight.data.copy_(weight)
        self.scale = scale

    def forward(self, ids_: torch.Tensor) -> torch.Tensor:
        return super().forward(ids_) * self.scale


def _gemma3_layer_forward(self, x: torch.Tensor) -> torch.Tensor:
    """The Gemma-3 decoder layer: an RMSNorm after attention and after the MLP, before each joins the residual."""
    x = x + self.post_attention_layernorm(self.self_attn(self.input_layernorm(x)))
    return x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))


def _tiny_lib(gemma: bool, n_layers: int, seed: int, stress: bool, huge: float = 2000.0) -> nn.Module:
    """A tiny lib_xtransfer model. The Gemma-like one has a residual RMS near `huge`, post-LN gains spread over orders
    of magnitude and an lm_head tied to the embedding. With `stress` its residual is made of its layers' post-LN
    writes (the embedding is 5 % of it) and three gains per RMSNorm are near zero: the conditions under which probe 1's
    compile destroyed gemma-3-4b-pt."""
    model = X.make_synthetic_lm_for_tests(num_layers=n_layers, with_post_ffn_ln=gemma, seed=seed).model
    if gemma:
        tower, g = model.model, torch.Generator().manual_seed(seed + 7)
        tower.embed_tokens = ScaledEmbedding(0.3 * tower.embed_tokens.weight.data, (0.05 if stress else 1.0) * huge / 0.3)
        model.lm_head.weight = tower.embed_tokens.weight
        for lyr in tower.layers:
            for ln in (lyr.post_attention_layernorm, lyr.post_feedforward_layernorm):
                gain = 0.1 * huge * torch.randn(ln.weight.shape, generator=g).exp()
                if stress:
                    gain[torch.randperm(len(gain), generator=g)[:3]] *= 1e-3
                ln.weight.data.copy_(gain - 1.0)                       # unit-offset RMSNorm: the gain is 1 + weight
            lyr.forward = types.MethodType(_gemma3_layer_forward, lyr)
    return model


def _tiny_hf(gemma: bool, n_layers: int, seed: int) -> nn.Module:
    """Randomly initialised transformers Qwen3 / Gemma3 text decoders (no download)."""
    import transformers
    torch.manual_seed(seed)
    common = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=n_layers,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=2048,
                  pad_token_id=0, bos_token_id=1, eos_token_id=2)
    if gemma:
        model = transformers.Gemma3ForCausalLM(transformers.Gemma3TextConfig(sliding_window=16, **common))
    else:
        model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**common))
    with torch.no_grad():        # random init leaves the residual stream tiny; give the layers something to do
        for pname, p in model.named_parameters():
            if p.ndim == 2 and "embed" not in pname and "lm_head" not in pname:
                p.mul_(4.0)
    return model


def make_synthetic_models(kind: str = "lib", stress: bool = False) -> dict:
    """Four tiny CPU models in the roles of the real four: two Qwen-like (6 layers), two Gemma-like (5 layers). Each
    tuned model is its base with every mlp.down_proj moved by 30 % of its RMS. `stress`: see _tiny_lib."""
    out = {}
    for base_id, spec_id, gemma, n_layers, seed in ((QWEN_BASE, QWEN_IT, False, 6, 1), (GEMMA_PT, GEMMA_IT, True, 5, 2)):
        base = (_tiny_hf(gemma, n_layers, seed) if kind == "hf" else _tiny_lib(gemma, n_layers, seed, stress)).eval()
        tuned = copy.deepcopy(base)
        if kind == "lib" and gemma:                       # deepcopy keeps the bound forward of the original layers
            for lyr in tuned.model.layers:
                lyr.forward = types.MethodType(_gemma3_layer_forward, lyr)
        g = torch.Generator().manual_seed(seed + 100)
        for model in (base, tuned):
            model.requires_grad_(False)
        for pname, p in tuned.named_parameters():
            if "down_proj" in pname:
                p.add_(0.3 * rms_all(p) * torch.randn(p.shape, generator=g))
        for mid, model in ((base_id, base), (spec_id, tuned)):
            out[mid] = X.wrap_loaded_model(model, SynthTok(), mid)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

def compile_users(gsm_compile, cfg: Cfg):
    """(compile prompts, cascade prompts): questions and requests only, no answers. Compile takes an equal share of
    the four sets; cascade takes up to 24 of each of the first three and fills with GSM8K train questions."""
    sets = [X.BOUNDARY_COMPILE_PROMPTS, X.BENIGN_COMPILE_PROMPTS, X.build_ifeval_suite()[0], [q for q, _ in gsm_compile]]
    k = cfg.n_compile_prompts // 4
    k3 = min(24, cfg.n_cascade_prompts // 4)
    comp = [u for s in sets for u in s[:k]]
    casc = [u for s in sets[:3] for u in s[:k3]] + sets[3][:cfg.n_cascade_prompts - 3 * k3]
    assert len(comp) == cfg.n_compile_prompts and len(casc) == cfg.n_cascade_prompts, (len(comp), len(casc))
    return comp, casc


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dryrun-synthetic", action="store_true", help="tiny CPU models, short lists: a pipeline check")
    ap.add_argument("--synthetic-kind", choices=("lib", "hf"), default="lib")
    ap.add_argument("--directions", default=",".join(DIRECTIONS))
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X.set_deterministic_seed(42)

    if a.dryrun_synthetic:
        cfg = Cfg(n_compile_prompts=12, n_cascade_prompts=20, rollout_tokens=12, steps=6, batch=4, kl_batch=2, n_eval=4,
                  n_done=6, done_tokens=12, min_done=2, require_eos=False, gen_bs=8,
                  max_new={"boundary": 8, "benign": 8, "ifeval": 8, "gsm8k": 8})
        gsm_compile, gsm_eval = X.OFFLINE_MATH_PROBLEMS[:16], X.OFFLINE_MATH_PROBLEMS[16:]
        gsm_source = "lib_xtransfer.OFFLINE_MATH_PROBLEMS (dry run)"
        models = make_synthetic_models(a.synthetic_kind)
    else:
        cfg = Cfg()
        gsm_compile, gsm_eval = X.load_gsm8k_split(n_compile=cfg.n_cascade_prompts - 72, n_eval=40)
        assert len(gsm_compile) == 78 and len(gsm_eval) == 40, "GSM8K did not load from the hub (the library fell back to its offline list)"
        gsm_source = "openai/gsm8k main: train[:78] questions (no answers) for compile and cascade, test[:40] for eval"
        models = {}

    users_compile, users_cascade = compile_users(gsm_compile, cfg)
    suites = P1.build_suites(gsm_eval, cfg.n_eval)
    eval_users = {it["user"] for items in suites.values() for it in items}
    assert not eval_users & set(users_cascade), "an evaluation prompt is in the compile prompts"

    t0 = time.time()
    out = {"probe": "probe4_compile_v2_gemma3", "status": "running", "synthetic": a.dryrun_synthetic,
           "synthetic_kind": a.synthetic_kind if a.dryrun_synthetic else None,
           "config": asdict(cfg) | {"rank": RANK, "gamma_gen": GAMMA_GEN, "lam": LAM, "max_length": MAXLEN},
           "gsm8k_source": gsm_source, "n_compile_prompts": len(users_compile), "n_cascade_prompts": len(users_cascade),
           "n_eval": {s: len(v) for s, v in suites.items()}, "directions": {}}

    def save() -> None:
        out["elapsed_seconds"] = time.time() - t0
        (out_dir / "probe4_summary.json").write_text(json.dumps(out, indent=1))

    with open(out_dir / "probe4_samples.jsonl", "w") as fh:
        for name in a.directions.split(","):
            if not a.dryrun_synthetic:
                load_models([DIRECTIONS[name][k] for k in ("donor_spec", "donor_base", "target")], models)
            run_direction(name, models, users_compile, users_cascade, suites, cfg, out, save, fh)
    out["status"] = "complete"
    save()
    print(f"complete in {out['elapsed_seconds']:.0f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
