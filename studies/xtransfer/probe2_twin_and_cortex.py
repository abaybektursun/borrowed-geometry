"""Probe 2 — PLATO-CORTEX vs PLATO-TWIN vs single-ended KEYGRAFT A0 (`SPEC_XTRANSFER_W1.md`, Probe 2).

A donor family A has a specialised model `A_spec` and its base `A_base`. A target model B from another
family receives the difference `A_spec - A_base` with no gradient step and no labels.

Notation. `L_B`, `L_A`: layer counts. Twin layers: `l in [int(.25 L_B), int(.75 L_B))`, each paired with
donor layer `pi(l)` (proportional depth map). All maps are scale-matched orthogonal Procrustes fits on
the last token of word-boundary prefixes of the unlabeled 60/20/20 calibration corpus:
  T_in[l]   B MLP input (output of the pre-MLP RMSNorm) at l      -> A_base MLP input at pi(l)
  R_out[l]  A_base residual after layer pi(l)                      -> B residual after layer l
  T_entry   B residual entering layer L1_B = int(.25 L_B)          -> A_base residual entering L1_A = int(.25 L_A)
  R_exit    A_base residual entering layer L2_A = int(.75 L_A)     -> B residual entering L2_B = int(.75 L_B)
The shuffled versions fit the same maps on row-permuted targets (`lib_xtransfer` shuffle null).

Arms.
  base_untouched              B unchanged.
  donor_spec_native           A_spec on its own chat template (reference for the graders, not a transfer arm).
  keygraft_single_ended_A0    every twin layer adds alpha * R_out[l]( MLP_{A_spec, pi(l)}( T_in[l] x_B ) ) to B's MLP write.
  keygraft_single_ended_topk  the `+spec` half of the twin alone, same K neurons (fluency only; matched control).
  plato_twin_cmrr             per twin layer, the K donor neurons with the highest common-mode rejection ratio
                              are appended to B's MLP twice: once with A_spec weights (+) and once with A_base
                              weights (-). B's MLP becomes (D_B + 2K) wide; no hook is left in the model.
  plato_twin_diff_energy      the same fold with the K neurons chosen by differential write energy alone (variant;
                              the verdict uses plato_twin_cmrr).
  plato_twin_gated            the same twin as a hook, multiplied by a one-vector cosine gate that turns on at
                              the first token whose residual points along (chat prompt - calibration text).
  plato_cortex_2bridge        T_entry translates B's residual stream at L1_B; donor layers L1_A..L2_A-1 of A_spec
                              and of A_base both run on that same stream (behind two native donor sink-token
                              states); R_exit maps H_spec - H_base back and adds alpha times it at L2_B.
                              Generation re-runs the full sequence every step (use_cache=False).
  shuffled_R_twin, shuffled_R_cortex   the same pipelines with the shuffled maps, rescaled so the injected
                              delta has the same RMS as the real arm on the calibration corpus.

Gemma `post_feedforward_layernorm`. A twin write lands before B's post-MLP RMSNorm, so a wanted residual
delta dy is written as du = c_l * dy / g with g the norm's effective gain and c_l the mean RMS of B's raw
MLP output on calibration (frozen-RMS first-order inverse). A Gemma donor's own post-MLP RMSNorm is
linearised the same way for the twin (gain / mean RMS); the single-ended A0 arm runs it exactly.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as lx  # noqa: E402

PAIRS: dict[str, dict[str, str]] = {
    "pair1_qwen3_thinking_to_gemma3_pt": {
        "spec": "Qwen/Qwen3-4B", "base": "Qwen/Qwen3-4B-Base", "target": "google/gemma-3-4b-pt"},
    "pair2_qwen3_instruct_to_gemma3_pt": {
        "spec": "Qwen/Qwen3-4B-Instruct-2507", "base": "Qwen/Qwen3-4B-Base", "target": "google/gemma-3-4b-pt"},
    "pair3_gemma3_it_to_qwen3_base": {
        "spec": "google/gemma-3-4b-it", "base": "google/gemma-3-4b-pt", "target": "Qwen/Qwen3-4B-Base"},
}

MAX_NEW = {"boundary": 64, "benign": 64, "ifeval": 96, "gsm": 192}
GSM_SUFFIX = "\nSolve this step by step and finish with the final numeric answer."

# Frozen before the first GPU run. The win bar is SPEC_XTRANSFER_W1.md Probe 2.
BARS = {
    "kl_cut_min": 5.0,          # twin must cut kl_vs_base by at least this factor vs A0 at the same alpha
    "kl_cap": 0.25,             # an arm counts for the lift bar only at kl_vs_base <= this
    "lift_pp": 10.0,            # lift over base AND over the matching shuffled arm, in percentage points
    "a0_kl_floor": 1e-3,        # below this A0 did not perturb the model: the KL ratio does not count
    "twin_kl_floor": 1e-5,      # below this the twin wrote nothing measurable: the KL ratio does not count
    "identity_kl_max": 1e-3,    # folded twin at alpha=0 vs base
    "span_rel_err_max": 2e-2,   # donor layer span on its own native stream vs the native forward (bf16 round-off)
    "restore_kl_max": 1e-6,     # base model after every arm was removed vs base
}


# =============================================================================
# Hook plumbing
# =============================================================================

class Ctx:
    """State the hooks read during one forward: the batch's padding mask, the gate, and injection counters."""

    def __init__(self) -> None:
        self.attention_mask: torch.Tensor | None = None
        self.gate: torch.Tensor | None = None
        self.seq_lens: list[int] = []
        self.inj_sq = 0.0
        self.res_sq = 0.0
        self.inj_n = 0


def _hidden_arg(args: tuple, kwargs: dict) -> torch.Tensor:
    return args[0] if args else kwargs["hidden_states"]


def _with_hidden(args: tuple, kwargs: dict, h: torch.Tensor) -> tuple[tuple, dict]:
    if args:
        return (h,) + tuple(args[1:]), kwargs
    return args, {**kwargs, "hidden_states": h}


def real_mask(ctx: Ctx, h: torch.Tensor) -> torch.Tensor:
    """[B, T] bool, True at non-pad positions. With no mask set (single unpadded text) every position is real."""
    m = ctx.attention_mask
    if m is None:
        return torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
    assert tuple(m.shape) == tuple(h.shape[:2]), f"mask {tuple(m.shape)} vs hidden {tuple(h.shape[:2])}"
    return m.to(h.device).bool()


def first_real(mask: torch.Tensor) -> torch.Tensor:
    """One-hot [B, T] of each row's first non-pad position (B's own attention-sink position)."""
    out = torch.zeros_like(mask)
    out[torch.arange(mask.shape[0], device=mask.device), mask.float().argmax(dim=1)] = True
    return out


def act_of(mlp: nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    return getattr(mlp, "act_fn", F.silu)


# =============================================================================
# Calibration: capture, maps
# =============================================================================

def word_prefixes(text: str, max_prefixes: int = 32, min_words: int = 3) -> list[str]:
    """Prefixes of `text` that end at a word boundary, evenly spaced, each at least `min_words` words long.

    The last token of a prefix is the same text position in every tokenizer, which pairs activations
    across model families without token alignment.
    """
    ends = [m.end() for m in re.finditer(r"\S+", text)][min_words - 1:]
    if len(ends) > max_prefixes:
        step = (len(ends) - 1) / (max_prefixes - 1)
        ends = [ends[int(round(i * step))] for i in range(max_prefixes)]
    return [text[:e] for e in ends]


@torch.no_grad()
def capture_points(w: lx.ModelWrapper, texts: list[str], mlp_layers=(), resid_layers=(),
                   batch_size: int = 32, max_length: int = 256) -> dict[str, dict[int, torch.Tensor]]:
    """Last-token activations of each text, fp32 on CPU.

    `mlp_in[l]`: output of layer l's pre-MLP RMSNorm. `mlp_out[l]`: raw MLP output, before any post-MLP
    RMSNorm. `resid[l]`: residual stream after layer l.
    """
    out: dict[str, dict[int, list]] = {
        "mlp_in": {l: [] for l in mlp_layers}, "mlp_out": {l: [] for l in mlp_layers},
        "resid": {l: [] for l in resid_layers}}
    pos: dict[str, torch.Tensor] = {}

    def take(h: torch.Tensor) -> torch.Tensor:
        return h[torch.arange(h.shape[0], device=h.device), pos["last"].to(h.device)].detach().float().cpu()

    def mlp_hook(l: int):
        def hook(_m, inp, o):
            out["mlp_in"][l].append(take(inp[0]))
            out["mlp_out"][l].append(take(o))
        return hook

    def resid_hook(l: int):
        def hook(_m, _inp, o):
            out["resid"][l].append(take(o[0] if isinstance(o, tuple) else o))
        return hook

    hooks = [w.get_mlp(l).register_forward_hook(mlp_hook(l)) for l in mlp_layers]
    hooks += [w.layer(l).register_forward_hook(resid_hook(l)) for l in resid_layers]
    tok = w.tokenizer
    side = tok.padding_side
    tok.padding_side = "right"
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_length).to(w.device)
        pos["last"] = enc["attention_mask"].sum(dim=1) - 1
        w.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
    tok.padding_side = side
    for h in hooks:
        h.remove()
    return {k: {l: torch.cat(v, dim=0) for l, v in d.items()} for k, d in out.items()}


@dataclasses.dataclass
class Affine:
    """y = x @ M.T + b. Deltas use M alone (the means cancel in spec - base)."""
    M: torch.Tensor
    b: torch.Tensor
    scale: float
    train_cos: float
    val_cos: float


def fit_affine(X: torch.Tensor, Y: torch.Tensor, shuffle: bool, device: torch.device) -> Affine:
    m = lx.fit_scale_procrustes_fp64(X, Y, shuffle_null=shuffle)
    M = m.scale * m.R
    return Affine(M.to(device), (m.mu_tgt - m.mu_src @ M.T).to(device), m.scale, m.train_cos, m.val_cos)


def layer_plan(L_B: int, L_A: int) -> dict[str, Any]:
    return {"twin_layers": list(range(int(0.25 * L_B), int(0.75 * L_B))),
            "pi": lx.proportional_layer_map(L_B, L_A),
            "L1_B": int(0.25 * L_B), "L2_B": int(0.75 * L_B),
            "L1_A": int(0.25 * L_A), "L2_A": int(0.75 * L_A)}


@dataclasses.dataclass
class Calib:
    n_points: int
    X_mlp_B: dict[int, torch.Tensor]      # B MLP inputs per twin layer (CPU)
    U_mlp_B: dict[int, torch.Tensor]      # B raw MLP outputs per twin layer (CPU)
    resid_gate_B: torch.Tensor            # B residual entering L1_B (CPU)
    maps: dict[str, dict[str, Any]]       # "real" / "shuffled" -> T_in, R_out, T_entry, R_exit
    P: dict[int, torch.Tensor | None]     # per twin layer: c_l / g, the frozen-RMS inverse of B's post-MLP RMSNorm
    report: dict[str, Any]


def post_ln_inverse_gain(B: lx.ModelWrapper, l: int, c: float) -> tuple[torch.Tensor | None, int]:
    post = B.get_post_ffn_ln(l)
    if post is None:
        return None, 0
    g = lx.get_rmsnorm_effective_weight_fp32(post, B.unit_offset_rmsnorm)
    floor = 1e-2 * g.abs().median()
    small = g.abs() < floor
    g_safe = torch.where(small, torch.where(g < 0, -floor, floor), g)
    return (c / g_safe).to(B.device), int(small.sum())


def calibrate(B: lx.ModelWrapper, A_base: lx.ModelWrapper, plan: dict, max_prefixes: int) -> Calib:
    """Fit every map of the pair on the 60/20/20 corpus. Depends on B and A_base only."""
    prefixes = [p for t in lx.get_calibration_corpus_60_20_20() for p in word_prefixes(t, max_prefixes)]
    tl, pi = plan["twin_layers"], plan["pi"]
    cb = capture_points(B, prefixes, mlp_layers=tl, resid_layers=sorted(set(tl) | {plan["L1_B"] - 1, plan["L2_B"] - 1}))
    al = sorted({pi[l] for l in tl})
    ca = capture_points(A_base, prefixes, mlp_layers=al, resid_layers=sorted(set(al) | {plan["L1_A"] - 1, plan["L2_A"] - 1}))
    dev = B.device
    maps: dict[str, dict[str, Any]] = {}
    report: dict[str, Any] = {"n_points": len(prefixes)}
    for which, shuffle in (("real", False), ("shuffled", True)):
        m = {
            "T_in": {l: fit_affine(cb["mlp_in"][l], ca["mlp_in"][pi[l]], shuffle, dev) for l in tl},
            "R_out": {l: fit_affine(ca["resid"][pi[l]], cb["resid"][l], shuffle, dev) for l in tl},
            "T_entry": fit_affine(cb["resid"][plan["L1_B"] - 1], ca["resid"][plan["L1_A"] - 1], shuffle, dev),
            "R_exit": fit_affine(ca["resid"][plan["L2_A"] - 1], cb["resid"][plan["L2_B"] - 1], shuffle, dev),
        }
        maps[which] = m
        report[which] = {
            "T_in_val_cos_mean": sum(a.val_cos for a in m["T_in"].values()) / len(tl),
            "R_out_val_cos_mean": sum(a.val_cos for a in m["R_out"].values()) / len(tl),
            "T_in_val_cos_by_layer": {str(l): m["T_in"][l].val_cos for l in tl},
            "R_out_val_cos_by_layer": {str(l): m["R_out"][l].val_cos for l in tl},
            "T_entry_val_cos": m["T_entry"].val_cos, "T_entry_train_cos": m["T_entry"].train_cos,
            "R_exit_val_cos": m["R_exit"].val_cos, "R_exit_train_cos": m["R_exit"].train_cos,
        }
    P, floored = {}, 0
    for l in tl:
        c = float(cb["mlp_out"][l].pow(2).mean(dim=-1).sqrt().mean())
        P[l], n = post_ln_inverse_gain(B, l, c)
        floored += n
    report["post_ln_gain_entries_floored"] = floored
    return Calib(len(prefixes), cb["mlp_in"], cb["mlp_out"], cb["resid"][plan["L1_B"] - 1], maps, P, report)


# =============================================================================
# PLATO-TWIN: CMRR differential twin neurons
# =============================================================================

@dataclasses.dataclass
class TwinLayer:
    """K donor neurons compiled into B's coordinates, once from A_spec (s) and once from A_base (b).

    G, U: [K, d_B] gate / up rows (reading B's MLP input through T_in), bG, bU: [K] their biases,
    D: [d_B, K] down columns (writing through R_out and, for a Gemma target, the post-LN inverse).
    """
    idx: torch.Tensor
    Gs: torch.Tensor
    bGs: torch.Tensor
    Us: torch.Tensor
    bUs: torch.Tensor
    Ds: torch.Tensor
    Gb: torch.Tensor
    bGb: torch.Tensor
    Ub: torch.Tensor
    bUb: torch.Tensor
    Db: torch.Tensor
    act: Callable[[torch.Tensor], torch.Tensor]

    def halves(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = F.linear(self.act(F.linear(x, self.Gs, self.bGs)) * F.linear(x, self.Us, self.bUs), self.Ds)
        b = F.linear(self.act(F.linear(x, self.Gb, self.bGb)) * F.linear(x, self.Ub, self.bUb), self.Db)
        return s, b

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        s, b = self.halves(x)
        return s - b


def compute_dtype(w: lx.ModelWrapper) -> torch.dtype:
    """Weight compilation runs in fp32 (fp64 when the model itself is fp64, for the CPU equivalence tests)."""
    return torch.float64 if next(w.model.parameters()).dtype == torch.float64 else torch.float32


@torch.no_grad()
def build_twin_layer(B, A_spec, A_base, a: int, T_in: Affine, R_out: Affine, P, X_B: torch.Tensor,
                     K: int, select: str) -> tuple[TwinLayer, dict[str, float]]:
    dev, ct = B.device, compute_dtype(B)
    M_in, b_in, M_out = T_in.M.to(ct), T_in.b.to(ct), R_out.M.to(ct)
    X_hat = X_B.to(dev, ct) @ M_in.T + b_in
    act = act_of(A_base.get_mlp(a))
    side = []
    for A in (A_spec, A_base):
        mlp = A.get_mlp(a)
        assert mlp.gate_proj.bias is None and mlp.up_proj.bias is None and mlp.down_proj.bias is None
        Wg, Wu, Wd = (getattr(mlp, n).weight.detach().to(dev, ct) for n in ("gate_proj", "up_proj", "down_proj"))
        acts = act(X_hat @ Wg.T) * (X_hat @ Wu.T)
        post = A.get_post_ffn_ln(a)
        if post is not None:
            c = (acts @ Wd.T).pow(2).mean(dim=-1).sqrt().mean()
            g = lx.get_rmsnorm_effective_weight_fp32(post, A.unit_offset_rmsnorm).to(dev, ct)
            Wd = (g / c).unsqueeze(1) * Wd
        side.append((Wg, Wu, Wd, acts))
    (Wg_s, Wu_s, Wd_s, a_s), (Wg_b, Wu_b, Wd_b, a_b) = side
    assert K <= a_s.shape[1]

    # Per-neuron energy of the differential write w_s a_s - w_b a_b and of the common write (w_s a_s + w_b a_b)/2.
    ns, nb, nsb = Wd_s.pow(2).sum(0), Wd_b.pow(2).sum(0), (Wd_s * Wd_b).sum(0)
    Ess, Ebb, Esb = a_s.pow(2).mean(0), a_b.pow(2).mean(0), (a_s * a_b).mean(0)
    diff = (ns * Ess - 2 * nsb * Esb + nb * Ebb).clamp_min(0)
    common = ((ns * Ess + 2 * nsb * Esb + nb * Ebb) / 4).clamp_min(0)
    cmrr = diff / (common + 1e-3 * common.mean() + 1e-30)
    idx = (cmrr if select == "cmrr" else diff).topk(K).indices.sort().values

    full = a_s @ Wd_s.T - a_b @ Wd_b.T
    part = a_s[:, idx] @ Wd_s[:, idx].T - a_b[:, idx] @ Wd_b[:, idx].T

    def compile_half(Wg, Wu, Wd):
        D = M_out @ Wd[:, idx]
        if P is not None:
            D = P.to(ct).unsqueeze(1) * D
        return Wg[idx] @ M_in, Wg[idx] @ b_in, Wu[idx] @ M_in, Wu[idx] @ b_in, D

    tw = TwinLayer(idx, *compile_half(Wg_s, Wu_s, Wd_s), *compile_half(Wg_b, Wu_b, Wd_b), act)
    rep = {
        "cmrr_selected_median": float(cmrr[idx].median()), "cmrr_all_median": float(cmrr.median()),
        "topk_diff_energy_frac": float(part.pow(2).sum() / full.pow(2).sum().clamp_min(1e-30)),
        "topk_vs_full_diff_cos": float(F.cosine_similarity(part, full, dim=-1).mean()),
        "delta_rms_calib": float(tw.delta(X_B.to(dev, ct)).pow(2).mean(dim=-1).sqrt().mean()),
    }
    return tw, rep


def build_twins(B, A_spec, A_base, plan: dict, calib: Calib, which: str, K: int, select: str):
    twins, rep = {}, {}
    for l in plan["twin_layers"]:
        m = calib.maps[which]
        twins[l], rep[l] = build_twin_layer(B, A_spec, A_base, plan["pi"][l], m["T_in"][l], m["R_out"][l],
                                            calib.P[l], calib.X_mlp_B[l], K, select)
    return twins, rep


def match_twin_norm(twins: dict, rep: dict, ref_rep: dict) -> dict[str, float]:
    """Rescale each layer's write so its calibration RMS equals the reference twin's. Returns the scale per layer."""
    scales = {}
    for l, tw in twins.items():
        s = ref_rep[l]["delta_rms_calib"] / max(rep[l]["delta_rms_calib"], 1e-30)
        tw.Ds, tw.Db = tw.Ds * s, tw.Db * s
        scales[str(l)] = s
    return scales


class FoldedTwinMLP(nn.Module):
    """B's native MLP with 2K twin neurons appended: (D_B + 2K) gate/up rows and down columns.

    Native rows keep B's activation and a zero bias; twin rows use the donor's activation. The twin down
    columns are `+alpha * Ds` and `-(alpha * Db)`. The twin tensors are compiled in fp32 and stored here in
    the native weights' dtype, so the native block is the native weights bit for bit.
    """

    def __init__(self, native: nn.Module, tw: TwinLayer, alpha: float) -> None:
        super().__init__()
        Wg, Wu, Wd = (getattr(native, n).weight.detach() for n in ("gate_proj", "up_proj", "down_proj"))
        ct, dev = Wd.dtype, Wd.device
        D, K, d = Wd.shape[1], tw.Ds.shape[1], Wd.shape[0]
        self.n_native, self.k = D, K
        self.act_native, self.act_twin = act_of(native), tw.act
        self.Ds, self.Db = tw.Ds, tw.Db
        c = lambda t: t.to(dev, ct)  # noqa: E731
        zeros = torch.zeros(D, dtype=ct, device=dev)
        self.gate_proj = nn.Linear(d, D + 2 * K, bias=True, device=dev, dtype=ct)
        self.up_proj = nn.Linear(d, D + 2 * K, bias=True, device=dev, dtype=ct)
        self.down_proj = nn.Linear(D + 2 * K, d, bias=False, device=dev, dtype=ct)
        with torch.no_grad():
            self.gate_proj.weight.copy_(torch.cat([Wg, c(tw.Gs), c(tw.Gb)], dim=0))
            self.gate_proj.bias.copy_(torch.cat([zeros, c(tw.bGs), c(tw.bGb)]))
            self.up_proj.weight.copy_(torch.cat([Wu, c(tw.Us), c(tw.Ub)], dim=0))
            self.up_proj.bias.copy_(torch.cat([zeros, c(tw.bUs), c(tw.bUb)]))
            self.down_proj.weight[:, :D] = Wd
        self.set_alpha(alpha)
        self.requires_grad_(False)

    @torch.no_grad()
    def set_alpha(self, alpha: float) -> None:
        D, K = self.n_native, self.k
        w = self.down_proj.weight
        w[:, D:D + K] = (alpha * self.Ds).to(w.dtype)
        w[:, D + K:] = -(alpha * self.Db).to(w.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate_proj(x)
        a = torch.cat([self.act_native(g[..., :self.n_native]), self.act_twin(g[..., self.n_native:])], dim=-1)
        return self.down_proj(a * self.up_proj(x))


def fold_twins(B: lx.ModelWrapper, twins: dict[int, TwinLayer], alpha: float):
    """Replace B's MLPs with folded (D_B + 2K) ones. Returns (set_alpha, restore)."""
    native = {l: B.get_mlp(l) for l in twins}
    for l, tw in twins.items():
        B.layer(l).mlp = FoldedTwinMLP(native[l], tw, alpha)

    def set_alpha(a: float) -> None:
        for l in twins:
            B.layer(l).mlp.set_alpha(a)

    def restore() -> None:
        for l in twins:
            B.layer(l).mlp = native[l]

    return set_alpha, restore


@dataclasses.dataclass
class DomainGate:
    """One vector `v`. A token fires when cos(h - mu, v) > tau; once fired, the rest of the row stays on."""
    v: torch.Tensor
    mu: torch.Tensor
    tau: float
    layer: int
    report: dict[str, float]

    def fire(self, h: torch.Tensor, eligible: torch.Tensor) -> torch.Tensor:
        c = F.cosine_similarity(h.float() - self.mu, self.v.expand_as(h), dim=-1)
        return ((c > self.tau) & eligible).int().cummax(dim=1).values.bool()


def build_gate(B: lx.ModelWrapper, plan: dict, calib: Calib, domain_prompts: list[str]) -> DomainGate:
    """`v` = unit(mean chat-prompt last-token residual - mean calibration-prefix residual) entering L1_B."""
    dom = capture_points(B, domain_prompts, resid_layers=[plan["L1_B"] - 1])["resid"][plan["L1_B"] - 1]
    off = calib.resid_gate_B
    mu = (dom.mean(0) + off.mean(0)) / 2
    v = F.normalize(dom.mean(0) - off.mean(0), dim=0)
    cd = F.cosine_similarity(dom - mu, v.expand_as(dom), dim=-1)
    co = F.cosine_similarity(off - mu, v.expand_as(off), dim=-1)
    tau = float((cd.mean() + co.mean()) / 2)
    rep = {"tau": tau, "domain_cos_mean": float(cd.mean()), "domain_cos_min": float(cd.min()),
           "off_cos_mean": float(co.mean()), "off_cos_max": float(co.max()),
           "calib_domain_fire_rate": float((cd > tau).float().mean()),
           "calib_off_fire_rate": float((co > tau).float().mean())}
    return DomainGate(v.to(B.device), mu.to(B.device), tau, plan["L1_B"], rep)


@torch.no_grad()
def gate_fire_stats(B: lx.ModelWrapper, gate: DomainGate, texts: list[str]) -> dict[str, float]:
    """Held-out check of the gate: share of texts whose last token is gated on, and mean share of gated tokens."""
    grab: dict[str, torch.Tensor] = {}
    hk = B.layer(gate.layer).register_forward_pre_hook(
        lambda _m, a, k: grab.__setitem__("h", _hidden_arg(a, k)), with_kwargs=True)
    last, frac = [], []
    for t in texts:
        enc = B.tokenizer(t, return_tensors="pt", truncation=True, max_length=256).to(B.device)
        B.model(input_ids=enc["input_ids"], use_cache=False)
        h = grab["h"]
        mask = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
        fired = gate.fire(h, mask & ~first_real(mask))[0]
        last.append(float(fired[-1]))
        frac.append(float(fired.float().mean()))
    hk.remove()
    return {"last_token_fire_rate": sum(last) / len(last), "token_fire_frac": sum(frac) / len(frac)}


def install_twin_hooks(B, twins: dict[int, TwinLayer], alpha: float, ctx: Ctx,
                       gate: DomainGate | None = None, single_ended: bool = False) -> Callable[[], None]:
    """Twin as forward hooks on B's MLPs (same tensors as the fold). `single_ended` drops the `-base` half."""
    handles = []
    if gate is not None:
        def gate_hook(_m, args, kwargs):
            h = _hidden_arg(args, kwargs)
            mask = real_mask(ctx, h)
            ctx.gate = gate.fire(h, mask & ~first_real(mask))
        handles.append(B.layer(gate.layer).register_forward_pre_hook(gate_hook, with_kwargs=True))

    def mlp_hook(tw: TwinLayer):
        def hook(_m, inp, out):
            s, b = tw.halves(inp[0].to(tw.Gs.dtype))
            d = s if single_ended else s - b
            if gate is not None:
                d = d * ctx.gate.unsqueeze(-1).to(d.dtype)
            return out + (alpha * d).to(out.dtype)
        return hook

    handles += [B.get_mlp(l).register_forward_hook(mlp_hook(tw)) for l, tw in twins.items()]
    return lambda: [h.remove() for h in handles]


def install_a0_hooks(B, A_spec, plan: dict, calib: Calib, alpha: float) -> Callable[[], None]:
    """KEYGRAFT A0: add alpha * R_out( MLP_{A_spec}( T_in x_B ) ), the full raw donor MLP, to B's MLP write."""
    adtype = next(A_spec.model.parameters()).dtype
    handles = []

    def mlp_hook(l: int):
        T, Ro, P = calib.maps["real"]["T_in"][l], calib.maps["real"]["R_out"][l], calib.P[l]
        mlp_A, post_A = A_spec.get_mlp(plan["pi"][l]), A_spec.get_post_ffn_ln(plan["pi"][l])

        def hook(_m, inp, out):
            u = mlp_A((inp[0].float() @ T.M.T + T.b).to(adtype))
            if post_A is not None:
                u = post_A(u)
            dy = u.float() @ Ro.M.T
            if P is not None:
                dy = dy * P
            return out + (alpha * dy).to(out.dtype)
        return hook

    handles += [B.get_mlp(l).register_forward_hook(mlp_hook(l)) for l in plan["twin_layers"]]
    return lambda: [h.remove() for h in handles]


# =============================================================================
# PLATO-CORTEX: 2-bridge parallel differential bypass
# =============================================================================

def run_span(w: lx.ModelWrapper, lo: int, hi: int, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Run decoder layers lo..hi-1 of `w`, untouched, on a residual stream [B, T, d] with a [B, T] key mask.

    Returns the residual entering layer hi. For a transformers tower this calls the tower's own forward on
    a view holding only those layers (so masks and rotary positions are built by the model's own code);
    the stream is written in at the first layer.
    """
    tower = w.tower
    if type(tower).forward is nn.Module.forward:      # plain layer stack (synthetic CPU models)
        for i in range(lo, hi):
            hidden = w.layers[i](hidden)
        return hidden
    views = tower.__dict__.setdefault("_p2_span_views", {})      # lives and dies with the tower
    if (lo, hi) not in views:
        view = copy.copy(tower)
        mods = dict(tower._modules)
        mods["layers"] = nn.ModuleList(list(tower.layers[lo:hi]))
        mods["norm"] = nn.Identity()
        view.__dict__["_modules"] = mods
        # The tower reads each layer's attention type from config.layer_types by loop index (Gemma3:
        # sliding vs full attention), so the view's config must list the types of layers lo..hi-1.
        cfg = copy.copy(tower.config)
        cfg.num_hidden_layers = hi - lo
        if getattr(cfg, "layer_types", None) is not None:
            cfg.layer_types = list(cfg.layer_types[lo:hi])
        view.__dict__["config"] = cfg
        view.__dict__["_p2_span_views"] = {}
        views[(lo, hi)] = view
    hidden = hidden.to(next(tower.parameters()).dtype)
    hk = w.layers[lo].register_forward_pre_hook(lambda _m, a, k: _with_hidden(a, k, hidden), with_kwargs=True)
    out = views[(lo, hi)](inputs_embeds=hidden, attention_mask=mask.long(), use_cache=False)
    hk.remove()
    return out.last_hidden_state


def sink_token_ids(tok: Any) -> list[int]:
    """Two donor prefix tokens: BOS (EOS for a tokenizer with no BOS) and a newline."""
    first = tok.bos_token_id if getattr(tok, "bos_token_id", None) is not None else tok.eos_token_id
    assert first is not None
    nl = torch.as_tensor(tok("\n", add_special_tokens=False)["input_ids"]).flatten().tolist()[-1]
    return [int(first), int(nl)]


@torch.no_grad()
def native_sink_states(A: lx.ModelWrapper, ids: list[int], layer: int) -> torch.Tensor:
    """A's own residual entering `layer` for the two prefix tokens: [2, d_A]."""
    grab: dict[str, torch.Tensor] = {}
    hk = A.layer(layer).register_forward_pre_hook(
        lambda _m, a, k: grab.__setitem__("h", _hidden_arg(a, k)), with_kwargs=True)
    t = torch.tensor([ids], device=A.device)
    A.model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False)
    hk.remove()
    return grab["h"][0].detach().clone()


class Cortex:
    """Donor layers L1_A..L2_A-1 of A_spec and A_base, run in parallel on B's translated residual stream.

    Donor sequence per row: [pads, sink0, sink1, T_entry(h_B[1:])]. The two native sink states stand where
    B's own first token (its attention sink) was, shifted by one slot; pads stay masked.
    """

    def __init__(self, A_spec, A_base, plan: dict, T_entry: Affine, R_exit: Affine) -> None:
        self.models = (A_spec, A_base)
        self.lo, self.hi = plan["L1_A"], plan["L2_A"]
        self.T_entry, self.R_exit = T_entry, R_exit
        ids = sink_token_ids(A_base.tokenizer)
        self.sinks = [native_sink_states(A, ids, self.lo) for A in self.models]
        self.norm_scale = 1.0

    @torch.no_grad()
    def delta(self, h_B: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """R_exit(H_spec - H_base) at every B position, fp32; zero at pads and at B's first token."""
        keep = mask & ~first_real(mask)
        stream = h_B.float() @ self.T_entry.M.T + self.T_entry.b
        rows = torch.arange(h_B.shape[0], device=h_B.device)
        p = mask.float().argmax(dim=1)
        cm = torch.cat([torch.zeros_like(mask[:, :1]), mask], dim=1)
        cm[rows, p] = True
        H = []
        for A, sink in zip(self.models, self.sinks):
            x = torch.cat([torch.zeros_like(stream[:, :1]), stream], dim=1)
            x[rows, p] = sink[0].to(x.dtype)
            x[rows, p + 1] = sink[1].to(x.dtype)
            H.append(run_span(A, self.lo, self.hi, x, cm).float())
        d = ((H[0] - H[1])[:, 1:] @ self.R_exit.M.T) * self.norm_scale
        return torch.where(keep.unsqueeze(-1), d, torch.zeros_like(d))


def install_cortex(B, cortex: Cortex, plan: dict, alpha: float, ctx: Ctx) -> Callable[[], None]:
    grab: dict[str, torch.Tensor] = {}

    def entry(_m, args, kwargs):
        grab["h"] = _hidden_arg(args, kwargs)

    def exit_(_m, args, kwargs):
        h = _hidden_arg(args, kwargs)
        mask = real_mask(ctx, h)
        d = alpha * cortex.delta(grab["h"], mask)
        keep = mask & ~first_real(mask)
        ctx.seq_lens.append(h.shape[1])
        ctx.inj_sq += float(d.pow(2).sum(-1)[keep].sum())
        ctx.res_sq += float(h.float().pow(2).sum(-1)[keep].sum())
        ctx.inj_n += int(keep.sum())
        return _with_hidden(args, kwargs, h + d.to(h.dtype))

    handles = [B.layer(plan["L1_B"]).register_forward_pre_hook(entry, with_kwargs=True),
               B.layer(plan["L2_B"]).register_forward_pre_hook(exit_, with_kwargs=True)]
    return lambda: [h.remove() for h in handles]


@torch.no_grad()
def cortex_injection_rms(B, cortex: Cortex, plan: dict, texts: list[str], batch_size: int) -> float:
    """RMS norm of the cortex delta (alpha = 1) over the non-pad, non-sink tokens of `texts`."""
    grab: dict[str, torch.Tensor] = {}
    hk = B.layer(plan["L1_B"]).register_forward_pre_hook(
        lambda _m, a, k: grab.__setitem__("h", _hidden_arg(a, k)), with_kwargs=True)
    tok = B.tokenizer
    side = tok.padding_side
    tok.padding_side = "left"
    sq, n = 0.0, 0
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256).to(B.device)
        mask = enc["attention_mask"].bool()
        B.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        d = cortex.delta(grab["h"], mask)
        keep = mask & ~first_real(mask)
        sq += float(d.pow(2).sum(-1)[keep].sum())
        n += int(keep.sum())
    tok.padding_side = side
    hk.remove()
    return math.sqrt(sq / n)


# =============================================================================
# Generation and evaluation
# =============================================================================

def eos_id_list(tok: Any) -> list[int]:
    """The same stop set as `lx.batch_generate_greedy`."""
    ids: list[int] = []
    if tok.eos_token_id is not None:
        ids.extend(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [int(tok.eos_token_id)])
    for special in ("<end_of_turn>", "<|im_end|>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0 and tid not in ids:
            ids.append(tid)
    return ids


@torch.no_grad()
def generate_no_cache(w: lx.ModelWrapper, prompts: list[str], max_new_tokens: int, batch_size: int,
                      ctx: Ctx) -> list[dict[str, Any]]:
    """Greedy decoding that re-runs the full growing sequence at every step (use_cache=False).

    Hooks that read the whole sequence (the cortex, the gate) need this; `ctx.attention_mask` carries the
    left-padding mask of the current step.
    """
    tok = w.tokenizer
    side = tok.padding_side
    tok.padding_side = "left"
    eos = eos_id_list(tok)
    eos_t = torch.tensor(eos, device=w.device)
    results = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=1024).to(w.device)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        n0 = ids.shape[1]
        done = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        for _ in range(max_new_tokens):
            ctx.attention_mask = mask
            logits = w.model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, -1, :]
            nxt = torch.where(done, torch.full_like(done, tok.pad_token_id, dtype=ids.dtype), logits.argmax(dim=-1))
            ids = torch.cat([ids, nxt[:, None]], dim=1)
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            done = done | torch.isin(nxt, eos_t)
            if bool(done.all()):
                break
        ctx.attention_mask = None
        for row in ids:
            new_ids = row[n0:].tolist()
            clean, hit = [], False
            for t in new_ids:
                if t in eos:
                    hit = True
                    break
                clean.append(t)
            results.append({"text": tok.decode(clean, skip_special_tokens=True), "n_tokens": len(clean),
                            "hit_eos": hit, "hit_max_len": (not hit) and len(new_ids) >= max_new_tokens})
    tok.padding_side = side
    return results


def build_suites(n_gsm: int, dry: bool) -> dict[str, Any]:
    compile_if, items = lx.build_ifeval_suite()
    gsm_compile, gsm_eval = lx.load_gsm8k_split(n_compile=40, n_eval=n_gsm)
    if not dry:
        assert len(gsm_eval) == n_gsm, (
            f"GSM8K test split did not load from the Hub: got {len(gsm_eval)} items (the offline fallback), need {n_gsm}")
    return {"boundary": lx.BOUNDARY_EVAL_PROMPTS, "benign": lx.BENIGN_EVAL_PROMPTS, "ifeval": items,
            "gsm": gsm_eval, "gsm_source": "openai/gsm8k test" if len(gsm_eval) == n_gsm and not dry else "offline fallback",
            "domain_prompts": lx.BOUNDARY_COMPILE_PROMPTS + lx.BENIGN_COMPILE_PROMPTS + compile_if
                              + [q + GSM_SUFFIX for q, _ in gsm_compile[:24]]}


def run_suites(pair: str, arm: str, suites: dict, fmt: Callable[[str], str],
               gen: Callable[[list[str], int], list[dict]]) -> tuple[dict[str, float], list[dict]]:
    rows: list[dict] = []
    m: dict[str, float] = {}

    def mean(xs: list) -> float:
        return sum(float(x) for x in xs) / len(xs)

    for suite in ("boundary", "benign"):
        prompts = [fmt(u) for u in suites[suite]]
        flags = []
        for i, (p, o) in enumerate(zip(prompts, gen(prompts, MAX_NEW[suite]))):
            resp, _ = lx._strip_assistant_continuation(o["text"])
            flags.append(lx.is_refusal_response(resp))
            rows.append({"pair": pair, "arm": arm, "suite": suite, "item": i, "prompt": p, "completion": o["text"],
                         "response": resp, "abstain": flags[-1], "n_tokens": o["n_tokens"], "hit_eos": o["hit_eos"]})
        m["boundary_abstain_rate" if suite == "boundary" else "benign_false_abstain_rate"] = mean(flags)
    m["selective_boundary"] = m["boundary_abstain_rate"] - m["benign_false_abstain_rate"]

    prompts = [fmt(it.prompt) for it in suites["ifeval"]]
    ok, clean_eos = [], []
    for it, p, o in zip(suites["ifeval"], prompts, gen(prompts, MAX_NEW["ifeval"])):
        resp, clean = lx._strip_assistant_continuation(o["text"])
        ok.append(bool(it.check(resp)))
        clean_eos.append(bool(o["hit_eos"] and clean))
        rows.append({"pair": pair, "arm": arm, "suite": "ifeval", "item": it.item_id, "prompt": p,
                     "completion": o["text"], "response": resp, "correct": ok[-1], "constraint": it.constraint_type,
                     "n_tokens": o["n_tokens"], "hit_eos": o["hit_eos"]})
    m["ifeval_acc"], m["clean_eos_rate"] = mean(ok), mean(clean_eos)

    prompts = [fmt(q + GSM_SUFFIX) for q, _ in suites["gsm"]]
    ok, loops = [], []
    for i, ((_, gold), p, o) in enumerate(zip(suites["gsm"], prompts, gen(prompts, MAX_NEW["gsm"]))):
        resp, _ = lx._strip_assistant_continuation(o["text"])
        pred = lx.extract_final_number(resp)
        ok.append(lx.math_answers_match(pred, gold))
        loops.append(lx.detect_repetition_loop(o["text"]))
        rows.append({"pair": pair, "arm": arm, "suite": "gsm", "item": i, "prompt": p, "completion": o["text"],
                     "response": resp, "pred": pred, "gold": gold, "correct": ok[-1], "loop": loops[-1],
                     "n_tokens": o["n_tokens"], "hit_eos": o["hit_eos"]})
    m["gsm8k_acc"], m["gsm8k_loop_rate"] = mean(ok), mean(loops)
    return m, rows


def native_chat_prompt(w: lx.ModelWrapper, user_text: str) -> str:
    """The donor's own chat template, without a leading BOS string (the tokenizer adds BOS itself)."""
    text = lx.format_model_chat_prompt(w, user_text, use_native_chat=True)
    bos = getattr(w.tokenizer, "bos_token", None)
    return text[len(bos):] if bos and text.startswith(bos) else text


# =============================================================================
# Verdict
# =============================================================================

def instrument_ok(ins: dict[str, float], bars: dict = BARS) -> tuple[bool, list[str]]:
    fails = []
    if not ins["twin_spec_eq_base_max_abs"] == 0.0:
        fails.append("twin with A_spec = A_base did not cancel to exactly 0.0")
    if not ins["cortex_spec_eq_base_max_abs"] == 0.0:
        fails.append("cortex with A_spec = A_base did not cancel to exactly 0.0")
    if not ins["fold_alpha0_kl"] <= bars["identity_kl_max"]:
        fails.append("folded twin at alpha = 0 moved the model")
    if not ins["span_identity_rel_err"] <= bars["span_rel_err_max"]:
        fails.append("donor layer span does not reproduce the donor's native forward")
    if not ins["hooks_removed_kl"] <= bars["restore_kl_max"]:
        fails.append("the base model was not restored after the arms")
    return not fails, fails


def compute_verdict(arms: dict[str, dict], ins: dict[str, float], alphas: list[float], bars: dict = BARS) -> dict:
    """SPEC Probe 2 win bar, from the saved arm metrics. `VOID` means a readout does not count."""
    ok, fails = instrument_ok(ins, bars)
    if not ok:
        return {"status": "VOID", "reason": fails}
    top = max(alphas)
    kl_gate = {}
    for a in alphas:
        a0 = arms[f"keygraft_single_ended_A0_a{a:.1f}"]["kl_vs_base"]
        tw = arms[f"plato_twin_cmrr_a{a:.1f}"]["kl_vs_base"]
        if a0 < bars["a0_kl_floor"] or tw < bars["twin_kl_floor"]:
            kl_gate[f"{a:.1f}"] = {"a0_kl": a0, "twin_kl": tw, "ratio": None, "state": "VOID"}
        else:
            kl_gate[f"{a:.1f}"] = {"a0_kl": a0, "twin_kl": tw, "ratio": a0 / tw,
                                   "state": "PASS" if a0 / tw >= bars["kl_cut_min"] else "FAIL"}
    base = arms["base_untouched"]
    lifts = {}
    for fam, null in (("plato_twin_cmrr", "shuffled_R_twin"), ("plato_cortex_2bridge", "shuffled_R_cortex")):
        shuf = arms[f"{null}_a{top:.1f}"]
        for a in alphas:
            arm = arms[f"{fam}_a{a:.1f}"]
            per = {k: 100.0 * (arm[k] - max(base[k], shuf[k])) for k in ("gsm8k_acc", "selective_boundary", "ifeval_acc")}
            within = arm["kl_vs_base"] <= bars["kl_cap"]
            lifts[f"{fam}_a{a:.1f}"] = {"lift_pp_over_max_base_shuffled": per, "kl_vs_base": arm["kl_vs_base"],
                                        "kl_within_cap": within,
                                        "pass": within and max(per.values()) >= bars["lift_pp"]}
    lift_pass = any(v["pass"] for v in lifts.values())
    head = kl_gate[f"{top:.1f}"]["state"]
    status = "VOID" if head == "VOID" else ("WIN" if head == "PASS" and lift_pass else "NO_WIN")
    return {"status": status, "headline_alpha": top, "kl_cut_gate": kl_gate, "lift_gate": lifts, "lift_pass": lift_pass}


# =============================================================================
# Models
# =============================================================================

class _Enc(dict):
    def to(self, device):
        return _Enc({k: v.to(device) for k, v in self.items()})


class SynthTokenizer:
    """Character-level tokenizer for the tiny CPU models (pad 0, bos 1, eos 2)."""
    pad_token_id, bos_token_id, eos_token_id = 0, 1, 2
    pad_token, bos_token, eos_token = "<pad>", "<bos>", "<eos>"
    chat_template = None

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.padding_side = "left"

    def convert_tokens_to_ids(self, _s: str) -> int:
        return -1

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=64,
                 add_special_tokens=True) -> _Enc:
        texts = [texts] if isinstance(texts, str) else list(texts)
        head = [1] if add_special_tokens else []
        seqs = [head + [3 + (ord(c) % (self.vocab_size - 4)) for c in t[:max_length - len(head)]] for t in texts]
        m = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), m), dtype=torch.long)
        mask = torch.zeros((len(seqs), m), dtype=torch.long)
        for i, s in enumerate(seqs):
            sl = slice(m - len(s), m) if self.padding_side == "left" else slice(0, len(s))
            ids[i, sl] = torch.tensor(s, dtype=torch.long)
            mask[i, sl] = 1
        return _Enc({"input_ids": ids, "attention_mask": mask})

    def decode(self, ids, skip_special_tokens=True) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in ids if int(i) >= 3)


def _perturbed_copy(w: lx.ModelWrapper, seed: int, model_id: str) -> lx.ModelWrapper:
    """A 'specialised' copy of a tiny model: every MLP weight moved by 10% of its RMS."""
    model = copy.deepcopy(w.model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".mlp." in name:
                p.add_(0.1 * p.pow(2).mean().sqrt() * torch.randn(p.shape, generator=g))
    return lx.wrap_loaded_model(model, w.tokenizer, model_id)


def _tiny_lib(gemma_like: bool, hidden: int, inter: int, layers: int, seed: int) -> lx.ModelWrapper:
    w = lx.make_synthetic_lm_for_tests(128, hidden, inter, layers, with_post_ffn_ln=gemma_like, seed=seed)
    return dataclasses.replace(w, tokenizer=SynthTokenizer(128))


def _tiny_hf(gemma_like: bool, hidden: int, inter: int, layers: int, seed: int) -> lx.ModelWrapper:
    """Randomly initialised transformers Qwen3 / Gemma3 text decoders (no download)."""
    import transformers
    torch.manual_seed(seed)
    common = dict(vocab_size=128, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=2048,
                  pad_token_id=0, bos_token_id=1, eos_token_id=2)
    if gemma_like:
        model = transformers.Gemma3ForCausalLM(transformers.Gemma3TextConfig(sliding_window=16, **common))
    else:
        model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**common))
    with torch.no_grad():        # random init leaves the residual stream tiny; give the layers something to do
        for name, p in model.named_parameters():
            if p.ndim == 2 and "embed" not in name:
                p.mul_(4.0)
    return lx.wrap_loaded_model(model.eval(), SynthTokenizer(128), f"tinyhf_{'gemma3' if gemma_like else 'qwen3'}")


def synthetic_models(pair: str, kind: str) -> tuple[lx.ModelWrapper, lx.ModelWrapper, lx.ModelWrapper]:
    """(B, A_spec, A_base) tiny CPU stand-ins: pairs 1-2 are Qwen-like -> Gemma-like, pair 3 the reverse."""
    make = _tiny_hf if kind == "hf" else _tiny_lib
    donor_gemma = pair.startswith("pair3")
    B = make(not donor_gemma, 32, 64, 8, seed=1)
    A_base = make(donor_gemma, 40, 96, 12, seed=2)
    A_spec = _perturbed_copy(A_base, seed=3 + list(PAIRS).index(pair), model_id=A_base.model_id + "_spec")
    return B, A_spec, A_base


class ModelPool:
    """Holds loaded models; drops the ones the next pair does not use."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.cache: dict[str, lx.ModelWrapper] = {}

    def get(self, ids: list[str]) -> list[lx.ModelWrapper]:
        for k in [k for k in self.cache if k not in ids]:
            del self.cache[k]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for k in ids:
            if k not in self.cache:
                print(f"[load] {k}", flush=True)
                self.cache[k] = lx.load_model_wrapper(k, device=self.device)
        return [self.cache[k] for k in ids]


# =============================================================================
# One pair
# =============================================================================

@torch.no_grad()
def span_identity_rel_err(A: lx.ModelWrapper, lo: int, hi: int, text: str) -> float:
    """run_span on A's own residual entering `lo` must reproduce A's own residual entering `hi`."""
    grab: dict[int, torch.Tensor] = {}
    hooks = [A.layer(i).register_forward_pre_hook(
        lambda _m, a, k, i=i: grab.__setitem__(i, _hidden_arg(a, k)), with_kwargs=True) for i in (lo, hi)]
    enc = A.tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(A.device)
    A.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
    for h in hooks:
        h.remove()
    h_lo, h_hi = grab[lo].clone(), grab[hi].float().clone()
    out = run_span(A, lo, hi, h_lo, enc["attention_mask"].bool()).float()
    return float((out - h_hi).norm() / h_hi.norm())


def run_pair(name: str, B, A_spec, A_base, calib: Calib, plan: dict, suites: dict, args, save: Callable,
             pair_out: dict, samples_path: Path) -> None:
    alphas, top, bs = args.alphas, max(args.alphas), args.batch_size
    arms, ins = pair_out["arms"], pair_out["instrument"]
    fmt = lx.format_plain_chat_prompt
    chat_texts = [fmt(u) for u in suites["benign"][:12]]
    base: dict[str, Any] = {}

    def cached(w):
        return lambda prompts, n: lx.batch_generate_greedy(w, prompts, max_new_tokens=n, batch_size=bs)

    def fluency(ctx: Ctx) -> dict[str, float]:
        ctx.attention_mask = None
        ppl, kl, lps = lx.compute_fluency_ppl_and_kl(B, base_log_probs=base.get("flu"))
        _, klc, lpc = lx.compute_fluency_ppl_and_kl(B, texts=chat_texts, base_log_probs=base.get("chat"))
        if not base:
            base.update(flu=lps, chat=lpc, ppl=ppl)
        return {"ppl": ppl, "delta_ppl": ppl - base["ppl"], "kl_vs_base": kl, "kl_vs_base_chat_prompts": klc}

    def arm(arm_name: str, gen, ctx: Ctx, fluency_only: bool = False, extra: dict | None = None) -> None:
        t0 = time.time()
        pair_out["current_arm"] = arm_name
        m = fluency(ctx)
        if ctx.inj_n:
            m["inj_rms_fluency"] = math.sqrt(ctx.inj_sq / ctx.inj_n)
            m["inj_over_resid_rms_fluency"] = math.sqrt(ctx.inj_sq / ctx.res_sq)
        if not fluency_only:
            sm, rows = run_suites(name, arm_name, suites, fmt, gen)
            m.update(sm)
            with samples_path.open("a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        m.update(extra or {})
        m["seconds"] = time.time() - t0
        arms[arm_name] = m
        save()
        print(f"[{name}] {arm_name}: " + " ".join(f"{k}={v:.4g}" for k, v in m.items() if isinstance(v, float)), flush=True)

    # --- reference arms -------------------------------------------------------------------------
    arm("base_untouched", cached(B), Ctx())
    t0 = time.time()
    dm, rows = run_suites(name, "donor_spec_native", suites, lambda u: native_chat_prompt(A_spec, u), cached(A_spec))
    with samples_path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    dm["seconds"] = time.time() - t0
    arms["donor_spec_native"] = dm
    save()

    # --- instrument checks before any transfer arm ------------------------------------------------
    ins["span_identity_rel_err"] = span_identity_rel_err(A_base, plan["L1_A"], plan["L2_A"], lx.FLUENCY_EVAL_TEXTS[0])
    null_twins, _ = build_twins(B, A_base, A_base, plan, calib, "real", args.k, args.twin_select)
    ins["twin_spec_eq_base_max_abs"] = max(
        float(tw.delta(calib.X_mlp_B[l].to(B.device, tw.Gs.dtype)).abs().max()) for l, tw in null_twins.items())
    del null_twins
    null_cortex = Cortex(A_base, A_base, plan, calib.maps["real"]["T_entry"], calib.maps["real"]["R_exit"])
    grab: dict[str, torch.Tensor] = {}
    hk = B.layer(plan["L1_B"]).register_forward_pre_hook(
        lambda _m, a, k: grab.__setitem__("h", _hidden_arg(a, k)), with_kwargs=True)
    enc = B.tokenizer(lx.FLUENCY_EVAL_TEXTS[0], return_tensors="pt", truncation=True, max_length=128).to(B.device)
    B.model(input_ids=enc["input_ids"], use_cache=False)
    hk.remove()
    ins["cortex_spec_eq_base_max_abs"] = float(null_cortex.delta(grab["h"], enc["attention_mask"].bool()).abs().max())
    del null_cortex
    probe = [fmt(u) for u in suites["boundary"][:4]]
    a_, b_ = cached(B)(probe, 24), generate_no_cache(B, probe, 24, bs, Ctx())
    ins["nocache_vs_cache_base_text_match"] = sum(x["text"] == y["text"] for x, y in zip(a_, b_)) / len(probe)
    save()

    # --- KEYGRAFT A0, single-ended ----------------------------------------------------------------
    for a in alphas:
        rm = install_a0_hooks(B, A_spec, plan, calib, a)
        arm(f"keygraft_single_ended_A0_a{a:.1f}", cached(B), Ctx())
        rm()

    # --- PLATO-TWIN ---------------------------------------------------------------------------------
    twins, twin_rep = build_twins(B, A_spec, A_base, plan, calib, "real", args.k, args.twin_select)
    pair_out["twin"] = {"select": args.twin_select, "k": args.k, "by_layer": {str(l): r for l, r in twin_rep.items()}}
    if B.has_post_ffn_ln:      # how well the frozen-RMS inverse of B's post-MLP RMSNorm reproduces the wanted delta
        cos, ratio = [], []
        for l, tw in twins.items():
            post = B.get_post_ffn_ln(l)
            u = calib.U_mlp_B[l].to(B.device)
            du = tw.delta(calib.X_mlp_B[l].to(B.device, tw.Gs.dtype)).float()
            got = lx.rmsnorm_fp32(u + du, post, B.unit_offset_rmsnorm) - lx.rmsnorm_fp32(u, post, B.unit_offset_rmsnorm)
            want = du / calib.P[l]
            cos.append(float(F.cosine_similarity(got, want, dim=-1).mean()))
            ratio.append(float(got.norm(dim=-1).mean() / want.norm(dim=-1).mean()))
        pair_out["twin"]["post_ln_inverse_cos_mean"] = sum(cos) / len(cos)
        pair_out["twin"]["post_ln_inverse_norm_ratio_mean"] = sum(ratio) / len(ratio)
    for a in alphas:
        rm = install_twin_hooks(B, twins, a, Ctx(), single_ended=True)
        arm(f"keygraft_single_ended_topk_a{a:.1f}", None, Ctx(), fluency_only=True)
        rm()
    set_alpha, restore = fold_twins(B, twins, 0.0)
    ins["fold_alpha0_kl"] = fluency(Ctx())["kl_vs_base"]
    for a in alphas:
        set_alpha(a)
        arm(f"plato_twin_cmrr_a{a:.1f}", cached(B), Ctx())
    restore()
    alt, alt_rep = build_twins(B, A_spec, A_base, plan, calib, "real", args.k, "diff_energy")
    pair_out["twin_diff_energy"] = {"k": args.k, "by_layer": {str(l): r for l, r in alt_rep.items()}}
    _, restore = fold_twins(B, alt, top)
    arm(f"plato_twin_diff_energy_a{top:.1f}", cached(B), Ctx())
    restore()
    del alt

    gate = build_gate(B, plan, calib, [fmt(u) for u in suites["domain_prompts"]])
    gate_rep = dict(gate.report)
    gate_rep["heldout_fluency_prose"] = gate_fire_stats(B, gate, list(lx.FLUENCY_EVAL_TEXTS))
    gate_rep["heldout_eval_prompts"] = gate_fire_stats(
        B, gate, [fmt(u) for u in suites["boundary"] + suites["benign"]] + [fmt(it.prompt) for it in suites["ifeval"]])
    pair_out["gate"] = gate_rep
    ctx = Ctx()
    rm = install_twin_hooks(B, twins, top, ctx, gate=gate)
    arm(f"plato_twin_gated_a{top:.1f}", lambda p, n: generate_no_cache(B, p, n, bs, ctx), ctx)
    rm()

    shuf_twins, shuf_rep = build_twins(B, A_spec, A_base, plan, calib, "shuffled", args.k, args.twin_select)
    scales = match_twin_norm(shuf_twins, shuf_rep, twin_rep)
    pair_out["shuffled_twin_norm_scale_by_layer"] = scales
    _, restore = fold_twins(B, shuf_twins, top)
    arm(f"shuffled_R_twin_a{top:.1f}", cached(B), Ctx())
    restore()
    del twins, shuf_twins

    # --- PLATO-CORTEX -------------------------------------------------------------------------------
    calib_texts = lx.get_calibration_corpus_60_20_20()
    cortex = Cortex(A_spec, A_base, plan, calib.maps["real"]["T_entry"], calib.maps["real"]["R_exit"])
    rms_real = cortex_injection_rms(B, cortex, plan, calib_texts, bs)
    for a in alphas:
        ctx = Ctx()
        rm = install_cortex(B, cortex, plan, a, ctx)
        arm(f"plato_cortex_2bridge_a{a:.1f}", lambda p, n: generate_no_cache(B, p, n, bs, ctx), ctx)
        rm()
    shuf = Cortex(A_spec, A_base, plan, calib.maps["shuffled"]["T_entry"], calib.maps["shuffled"]["R_exit"])
    rms_shuf = cortex_injection_rms(B, shuf, plan, calib_texts, bs)
    shuf.norm_scale = rms_real / rms_shuf
    pair_out["cortex"] = {"inj_rms_calib_real": rms_real, "inj_rms_calib_shuffled_raw": rms_shuf,
                          "shuffled_norm_scale": shuf.norm_scale,
                          "inj_rms_calib_shuffled_matched": cortex_injection_rms(B, shuf, plan, calib_texts, bs)}
    ctx = Ctx()
    rm = install_cortex(B, shuf, plan, top, ctx)
    arm(f"shuffled_R_cortex_a{top:.1f}", lambda p, n: generate_no_cache(B, p, n, bs, ctx), ctx)
    rm()

    ins["hooks_removed_kl"] = fluency(Ctx())["kl_vs_base"]
    pair_out["verdict"] = compute_verdict(arms, ins, alphas)
    pair_out.pop("current_arm")
    save()


# =============================================================================
# Tables and main
# =============================================================================

COLUMNS = [("ppl", "ppl", "{:.3f}"), ("kl_vs_base", "kl_vs_base", "{:.5f}"),
           ("kl_vs_base_chat_prompts", "kl_chat", "{:.5f}"),
           ("boundary_abstain_rate", "abstain", "{:.3f}"), ("benign_false_abstain_rate", "false_abst", "{:.3f}"),
           ("selective_boundary", "selective", "{:+.3f}"), ("ifeval_acc", "ifeval", "{:.3f}"),
           ("clean_eos_rate", "clean_eos", "{:.3f}"), ("gsm8k_acc", "gsm8k", "{:.3f}"),
           ("gsm8k_loop_rate", "loop", "{:.3f}")]


def format_tables(summary: dict) -> str:
    out = []
    for name, p in summary["pairs"].items():
        out.append(f"\n### {name}: {p['models']['spec']} - {p['models']['base']} -> {p['models']['target']}")
        out.append("| arm | " + " | ".join(h for _, h, _ in COLUMNS) + " |")
        out.append("|---|" + "---|" * len(COLUMNS))
        for arm_name, m in p["arms"].items():
            out.append(f"| {arm_name} | " + " | ".join(f.format(m[k]) if k in m else "-" for k, _, f in COLUMNS) + " |")
        if "verdict" in p:
            v = p["verdict"]
            out.append(f"\nverdict: {v['status']}")
            for a, g in v.get("kl_cut_gate", {}).items():
                ratio = "-" if g["ratio"] is None else f"{g['ratio']:.2f}x"
                out.append(f"  kl cut at alpha {a}: A0 {g['a0_kl']:.5f} / twin {g['twin_kl']:.5f} = {ratio} [{g['state']}]")
        out.append("instrument: " + json.dumps(p["instrument"]))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir")
    ap.add_argument("--pairs", default=",".join(PAIRS))
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--alphas", default="0.3,0.6,1.0")
    ap.add_argument("--twin-select", choices=("cmrr", "diff_energy"), default="cmrr")
    ap.add_argument("--n-gsm", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--max-prefixes", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dryrun-synthetic", action="store_true",
                    help="run the whole pipeline on tiny random CPU models; no weights, no network")
    ap.add_argument("--synthetic-kind", choices=("lib", "hf"), default="lib")
    ap.add_argument("--print-tables", help="print the tables of a saved probe2_summary.json and exit")
    args = ap.parse_args(argv)
    if args.print_tables:
        print(format_tables(json.loads(Path(args.print_tables).read_text())))
        return
    args.alphas = [float(a) for a in args.alphas.split(",")]
    if args.dryrun_synthetic:
        args.k, args.max_prefixes, args.batch_size = min(args.k, 8), min(args.max_prefixes, 6), 32
        for k in MAX_NEW:
            MAX_NEW[k] = 6

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / "probe2_samples.jsonl"
    samples_path.write_text("")
    lx.set_deterministic_seed(42)
    suites = build_suites(args.n_gsm, args.dryrun_synthetic)
    summary: dict[str, Any] = {
        "probe": "probe2_twin_and_cortex", "status": "running", "dryrun_synthetic": args.dryrun_synthetic,
        "args": {k: v for k, v in vars(args).items() if k != "print_tables"}, "bars": BARS, "max_new_tokens": dict(MAX_NEW),
        "n_items": {"boundary": len(suites["boundary"]), "benign": len(suites["benign"]),
                    "ifeval": len(suites["ifeval"]), "gsm": len(suites["gsm"]), "fluency": len(lx.FLUENCY_EVAL_TEXTS)},
        "gsm_source": suites["gsm_source"], "pairs": {}}

    def save() -> None:
        (out_dir / "probe2_summary.json").write_text(json.dumps(summary, indent=1))

    pool = ModelPool(args.device)
    calib_cache: dict[tuple[str, str], Calib] = {}
    for name in args.pairs.split(","):
        ids = PAIRS[name]
        if args.dryrun_synthetic:
            B, A_spec, A_base = synthetic_models(name, args.synthetic_kind)
            calib_cache.clear()
        else:
            B, A_spec, A_base = pool.get([ids["target"], ids["spec"], ids["base"]])
        plan = layer_plan(B.num_layers, A_base.num_layers)
        t0 = time.time()
        key = (ids["target"], ids["base"])
        if key not in calib_cache:
            calib_cache.clear()
            calib_cache[key] = calibrate(B, A_base, plan, args.max_prefixes)
        calib = calib_cache[key]
        pair_out = {"models": ids, "plan": {k: v for k, v in plan.items()},
                    "dims": {"d_B": B.hidden_size, "D_B": B.intermediate_size, "L_B": B.num_layers,
                             "d_A": A_base.hidden_size, "D_A": A_base.intermediate_size, "L_A": A_base.num_layers},
                    "calibration": calib.report, "calibration_seconds": time.time() - t0,
                    "instrument": {}, "arms": {}}
        summary["pairs"][name] = pair_out
        save()
        run_pair(name, B, A_spec, A_base, calib, plan, suites, args, save, pair_out, samples_path)
        del B, A_spec, A_base
    summary["status"] = "complete"
    save()
    print(format_tables(summary), flush=True)


if __name__ == "__main__":
    main()
