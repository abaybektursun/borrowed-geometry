"""Probe 10A: the spectral law of logit transfer. The donor pair's logit shift is split into parts (a ridge readout
through the target's unembedding, the residual on the shared tokens, the stop token; or the leading left singular
vectors of the target's unembedding and the rest) and each part gets its own weight.

Pairs (A_spec minus A_base, added to target B)
  A_cross        Qwen/Qwen3-4B-Instruct-2507 - Qwen/Qwen3-4B-Base    -> NousResearch/Meta-Llama-3.1-8B   (two tokenizers)
  B_same_llama   NousResearch/Meta-Llama-3.1-8B-Instruct - Meta-Llama-3.1-8B -> Meta-Llama-3.1-8B        (one tokenizer; A_base is B)
  C_same_qwen3   Qwen/Qwen3-1.7B - Qwen/Qwen3-1.7B-Base              -> Qwen/Qwen3-8B-Base               (one tokenizer)

What each model reads (probe 9A's locked setting, a_base_fmt "plain")
  B and A_base read "User: ..\nAssistant:" plus the output so far. A_spec reads its chat template plus the output so far
  with leading whitespace removed. When A_base is B (pair B) its state is B's state: same weights, same text.

Tokens
  shared   cross: tokens with equal surface strings in both vocabularies (probe 7's shared_tokens), K of them.
           same: every id whose token string is equal in the three tokenizers, except B's stop ids.
  stop     cross: the donor's end-of-turn token, written to B's <eos>. same: B's stop ids, each written to itself.

Parts of the shift at one decoded position (h~ is the lm_head input; every vector is fp32 over B's vocabulary)
  raw      U_spec h~_spec - U_base h~_base on the shared and stop tokens.
  exact    raw minus its mean over the shared tokens, on the shared tokens; 0 elsewhere.
  eos      raw minus the same mean, on the stop tokens; 0 elsewhere.
  cross pairs, with two ridge maps fitted with no data, U_B[shared] T_spec ~ C_spec[shared] and U_B[shared] T_base ~
  C_base[shared] (probe 7's fit, fp64, the same held-out tokens and the same lambda). C_x is U_x minus its mean row
  over the shared tokens. Subtracting one row from every row of U_x subtracts one constant from every logit of a
  position, so `exact` and every probability are the same for C_x as for U_x. The maps are fitted to C_x because a
  ridge readout of U_x carries that constant (-8.2 logits on prose in run 2) to the tokens B's unembedding can
  express it on and not to the others (rows of U_B near 0: reserved special tokens, the no-break space), which `low`
  then raised by the same amount.
  single   U_B T_spec (h~_spec - h~_base), every token.
  dual     U_B (T_spec h~_spec - T_base h~_base), every token. dual - single = U_B (T_spec - T_base) h~_base.
  low      dual minus its mean over the shared tokens; 0 at the stop tokens.
  high     exact - low on the shared tokens; 0 elsewhere.
  full     low + high: exact on the shared tokens, low on the tokens the donor does not share.
  same pairs: full = exact.
  proj_in  full, in both kinds of pair: mean 0 over the shared tokens, 0 at the stop tokens.

Singular vectors
  U_B = Phi diag(sigma) Psi^T from the fp64 eigendecomposition of U_B^T U_B, sigma descending. top_k = Phi_k Phi_k^T
  proj_in and tail = proj_in - top_k; then each is taken minus its mean over the shared tokens and set to 0 on the
  stop tokens (same pairs: on every token that is not shared).

Arms: greedy decoding of z_B + shift
  none     0
  scalar   a (full + eos)
  vector   a_low low + a_high high + a_eos eos                 (cross only)
  ridge    a single | a dual, the stop-token entry included    (cross only)
  svd      a_low top_k + a_high tail + a_eos eos
  With all three weights equal to a, vector and svd are the scalar arm of weight a.
  Pair A: scalar_hybrid a in (1.0, 0.7, 0.5); pure_mode_only a in (1.0, 0.7); pure_hf_only; vector_spectral_split
  (0.7, 0.3, 0.7), (0.7, 0.5, 0.7), (1.0, 0.4, 1.0); single and dual ridge a in (0.7, 1.0); svd_top k in (16, 64, 256,
  1024). Pair B: scalar a = 1.0; svd_top k in (16, 64, 256, 1024); svd_split k in (64, 256) with tail weight 0.3.
  Pair C: scalar a in (1.0, 0.7); svd_top k in (64, 256, 1024); svd_split k in (64, 256) with tail weight 0.3.

Prose gate (pair A, real models, before any proxy arm decodes): prose perplexity and KL(B || arm) of scalar_hybrid_a1.0,
pure_mode_only_a1.0, single_ridge_a1.0 and dual_ridge_a1.0 are printed, and the run stops unless pure_mode_only_a1.0 and
dual_ridge_a1.0 each have 1 < perplexity < 65 and 0 <= KL < 2.

Benchmarks per arm: GSM8K test (the first 200 items, 256 new tokens, exact numeric match), HumanEval (164, the official
test in a subprocess), IFEval-style (36) with clean_eos_rate, boundary (30) and benign (30) requests, perplexity and
KL(B || arm) on prose. Decoding of a row ends at a stop token, at its token limit, or when no later token can change
its score (`score_fixed`). The prose and prompt-end states are read once per pair; every arm's perplexity and KL are
computed from them.

Writes probe10a_summary.json (rewritten after every arm), samples/<pair>__<arm>.jsonl (every generation) and
probe10a_raw_samples.json (rewritten after every pair).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402
import probe5_llama_qwen_7b8b as P5  # noqa: E402
import probe7_unembed_bridge_7b8b as P7  # noqa: E402
import probe8_hybrid_unembed_bridge as P8  # noqa: E402
import probe9a_referee_shootout as P9  # noqa: E402

LLAMA, LLAMA_INSTRUCT = P9.LLAMA, P9.LLAMA_INSTRUCT
PAIRS = {
    "A_cross": {"kind": "cross", "target": LLAMA, "spec": "Qwen/Qwen3-4B-Instruct-2507", "base": "Qwen/Qwen3-4B-Base"},
    "B_same_llama": {"kind": "same", "target": LLAMA, "spec": LLAMA_INSTRUCT, "base": LLAMA},
    "C_same_qwen3": {"kind": "same", "target": "Qwen/Qwen3-8B-Base", "spec": "Qwen/Qwen3-1.7B", "base": "Qwen/Qwen3-1.7B-Base"},
}
SUITES = ("gsm8k", "humaneval", "ifeval", "boundary", "benign")
KEYS = ("gsm8k_acc", "humaneval_pass1", "ifeval_acc", "selective_boundary")
ROW_KEYS = KEYS + ("clean_eos_rate", "boundary_abstain", "benign_false_abstain", "ppl", "kl_vs_base", "kl_vs_base_prompt_end")
K90_RULE = ("k90[metric] is the smallest swept k whose svd_top<k> arm scores at least 0.9 times the pair's scalar alpha = 1.0 arm on "
            "that metric. The predicted order holds if k90[selective_boundary] <= 64, k90[selective_boundary] <= k90[humaneval_pass1] "
            "<= 256 and k90[gsm8k_acc] > k90[humaneval_pass1].")


@dataclass
class Cfg:
    lam_grid: tuple = P7.Cfg.lam_grid
    val_frac: float = 0.10
    eos_weight: float = 100.0
    ranks: tuple = (16, 64, 256, 1024)   # of the diagnostics, and d_B
    top_ranks: dict = field(default_factory=lambda: {"A_cross": (16, 64, 256, 1024), "B_same_llama": (16, 64, 256, 1024), "C_same_qwen3": (64, 256, 1024)})
    split_ranks: dict = field(default_factory=lambda: {"B_same_llama": (64, 256), "C_same_qwen3": (64, 256)})
    tail_alpha: float = 0.3              # svd_split arms: weight of the tail
    scalar_alphas: dict = field(default_factory=lambda: {"B_same_llama": (1.0,), "C_same_qwen3": (1.0, 0.7)})
    gate_max_ppl: float = 65.0           # prose gate of pair A
    gate_max_kl: float = 2.0
    n_small_norm: int = 256              # diagnostics: the unshared tokens with the smallest rows of U_B
    n_test: dict = field(default_factory=lambda: {"gsm8k": 200, "humaneval": 164, "ifeval": 36, "boundary": 30, "benign": 30})
    max_new: dict = field(default_factory=lambda: {"gsm8k": 256, "humaneval": 256, "ifeval": 160, "boundary": 96, "benign": 96})
    gen_bs: int = 48                     # a model that runs alone
    state_bs: int = 32
    max_rows: int = 64                   # rows of one proxy batch
    slack_tokens: int = 48               # per row, on top of prompt + new tokens, when a batch is sized
    donor_growth: float = 1.5            # a donor's cache holds its prompt + slack + donor_growth x new tokens columns, then is rebuilt
    vram_reserve_gib: float = 4.0        # free device memory kept out of the KV-cache budget
    budget_bytes_cpu: int = 2_000_000    # KV-cache bytes of one proxy batch when there is no device to measure
    cache_limit: int = 1536
    code_timeout: float = 3.0
    grade_workers: int = 4
    n_identity: int = 8
    n_orth: int = 16                     # positions of the fp64 orthogonality check


@dataclass(frozen=True)
class Arm:
    name: str
    kind: str                # "none" | "scalar" | "vector" | "ridge" | "svd"
    a_low: float = 0.0       # vector: weight of low. svd: weight of top_k. scalar and ridge: the one weight
    a_high: float = 0.0      # vector: weight of high. svd: weight of the tail
    a_eos: float = 0.0
    k: int = 0               # svd: number of leading left singular vectors of U_B
    ridge: str = ""          # ridge: "single" | "dual"


NONE = Arm("base_untouched", "none")


def ranks_of(cfg: Cfg, d_b: int) -> list:
    return [k for k in cfg.ranks if k < d_b] + [d_b]


def arms_of(name: str, cfg: Cfg) -> list:
    """The proxy arms of one pair, in the order they run."""
    top = [Arm(f"svd_top{k}", "svd", 1.0, 0.0, 1.0, k) for k in cfg.top_ranks[name]]
    if PAIRS[name]["kind"] == "same":
        return ([Arm(f"scalar_a{a}", "scalar", a, a, a) for a in cfg.scalar_alphas[name]] + top
                + [Arm(f"svd_split_top{k}_tail{cfg.tail_alpha}", "svd", 1.0, cfg.tail_alpha, 1.0, k) for k in cfg.split_ranks[name]])
    vec = lambda n, lo, hi, e: Arm(n, "vector", lo, hi, e)   # noqa: E731
    return ([vec(f"scalar_hybrid_a{a}", a, a, a) for a in (1.0, 0.7, 0.5)]
            + [vec("pure_mode_only_a1.0", 1.0, 0.0, 1.0), vec("pure_mode_only_a0.7", 0.7, 0.0, 0.7), vec("pure_hf_only", 0.0, 1.0, 1.0)]
            + [vec(f"vector_spectral_split_l{lo}_h{hi}_e{e}", lo, hi, e) for lo, hi, e in ((0.7, 0.3, 0.7), (0.7, 0.5, 0.7), (1.0, 0.4, 1.0))]
            + [Arm(f"{r}_ridge_a{a}", "ridge", a, ridge=r) for a in (0.7, 1.0) for r in ("single", "dual")] + top)


# ---------------------------------------------------------------------------------------------------------------------
# Singular vectors of an unembedding
# ---------------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def svd_basis(U: torch.Tensor, rows: torch.Tensor | None = None, chunk: int = 16384) -> dict:
    """Thin SVD U[rows] = Phi diag(sigma) Psi^T from the fp64 eigendecomposition U^T U = Psi diag(sigma^2) Psi^T and
    Phi = U Psi diag(1 / sigma), sigma descending. Returns PhiT [d, n_rows], sigma [d] and Psi [d, d] in fp32, the largest
    entry of |Phi^T Phi - I| and the relative Frobenius error of Phi diag(sigma) Psi^T against U[rows]. Fails if U[rows]
    has rank below d or if either error is above 1e-4."""
    rows = torch.arange(U.shape[0], device=U.device) if rows is None else rows.to(U.device)
    d = U.shape[1]
    G = torch.zeros((d, d), dtype=torch.float64, device=U.device)
    for r in rows.split(chunk):
        x = U[r].double()
        G += x.T @ x
    e, Psi = torch.linalg.eigh(G)
    e, Psi = e.flip(0), Psi.flip(1)
    assert e[-1] > 1e-12 * e[0], f"the matrix has rank below {d}: smallest / largest eigenvalue of its Gram matrix {float(e[-1] / e[0]):.3g}"
    sigma = e.sqrt()
    PhiT = torch.empty((d, len(rows)), dtype=torch.float32, device=U.device)
    for i, r in enumerate(rows.split(chunk)):
        PhiT[:, i * chunk:i * chunk + len(r)] = (U[r].double() @ Psi / sigma).T.float()
    sigma, Psi = sigma.float(), Psi.float()
    gram = float((PhiT @ PhiT.T - torch.eye(d, device=U.device)).abs().max())
    err = sum(float(((PhiT[:, i * chunk:i * chunk + len(r)].T * sigma) @ Psi.T - U[r].float()).pow(2).sum()) for i, r in enumerate(rows.split(chunk)))
    recon = math.sqrt(err / float(G.trace()))
    assert gram < 1e-4 and recon < 1e-4, f"SVD check: max |Phi^T Phi - I| {gram:.3g}, relative reconstruction error {recon:.3g}"
    return {"PhiT": PhiT, "sigma": sigma, "Psi": Psi, "gram_max_abs_err": gram, "recon_rel_err": recon}


@torch.no_grad()
def orthogonality(PhiT: torch.Tensor, x: torch.Tensor, ranks, cols: int = 512) -> dict:
    """In fp64, for each k: P = Phi_k Phi_k^T x and R = x - P over the rows of x. Per k: the largest |<P, R>| / |x|^2 and
    |cos(P, R)| over the rows, and the mean norms of P, R and x. Fails if a |<P, R>| / |x|^2 is 1e-5 or more."""
    xd = x.double()
    c = torch.cat([xd @ PhiT[j:j + cols].double().T for j in range(0, PhiT.shape[0], cols)], dim=-1)
    P, done, out = torch.zeros_like(xd), 0, {}
    for k in sorted(ranks):
        for j in range(done, k, cols):
            P += c[:, j:min(j + cols, k)] @ PhiT[j:min(j + cols, k)].double()
        done = k
        R = xd - P
        inner, nx = (P * R).sum(-1).abs(), xd.norm(dim=-1)
        out[k] = {"max_abs_inner_over_norm_sq": float((inner / nx.pow(2)).max()),
                  "max_abs_cos": float((inner / (P.norm(dim=-1) * R.norm(dim=-1)).clamp_min(1e-300)).max()),
                  "mean_norm_top": float(P.norm(dim=-1).mean()), "mean_norm_tail": float(R.norm(dim=-1).mean()), "mean_norm": float(nx.mean())}
        assert out[k]["max_abs_inner_over_norm_sq"] < 1e-5, f"k={k}: the projection and its remainder are not orthogonal: {out[k]}"
    return out


# ---------------------------------------------------------------------------------------------------------------------
# A pair and the parts of its logit shift
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Pair:
    name: str
    kind: str                   # "cross" | "same"
    B: X.ModelWrapper
    spec: X.ModelWrapper
    base: X.ModelWrapper        # B itself in pair B
    ia: torch.Tensor            # donor ids: the K shared tokens, then the stop tokens
    ib: torch.Tensor            # the same tokens in B's vocabulary
    K: int
    live: torch.Tensor          # [V_B] fp32: 1 on the tokens that carry top_k and tail (cross: all but the stop tokens; same: the shared tokens)
    PhiT: torch.Tensor          # [d_B, V_B] fp32: left singular vectors of U_B as rows, sigma descending
    sigma: torch.Tensor
    Psi: torch.Tensor
    T_spec: torch.Tensor | None = None     # cross: [d_B, d_A] fp32
    T_base: torch.Tensor | None = None


def token_ids(kind: str, tok_a, tok_base, tok_b, n_a: int, n_b: int) -> tuple:
    """(donor ids, B ids, K): the K shared tokens followed by the stop tokens, from the tuned donor's, the base donor's
    and B's tokenizers and the row counts of the donor's and B's unembeddings. Fails if the donor's tuned and base
    tokenizers name any of the donor ids differently."""
    names = lambda tok, n: tok.convert_ids_to_tokens(list(range(min(n, len(tok))))) + [None] * (n - min(n, len(tok)))   # noqa: E731
    if kind == "cross":
        ids_a, ids_b, _ = P7.shared_tokens(tok_a, tok_b, min(len(tok_a), n_a), min(len(tok_b), n_b))
        stop_a, stop_b = [P7.stop_id(tok_a)], [tok_b.eos_token_id]
    else:
        n = min(n_a, n_b)
        ta, tb, tc = names(tok_a, n), names(tok_b, n), names(tok_base, n)
        stop_a = stop_b = [i for i in P7.eos_ids(tok_b) if i < n and ta[i] == tb[i] == tc[i]]
        ids_a = ids_b = torch.tensor([i for i in range(n) if ta[i] == tb[i] == tc[i] and i not in stop_b], dtype=torch.long)
    assert len(stop_b) >= 1 and len(ids_a) >= 1, "the pair has no stop token or no shared token"
    ia, ib = torch.cat([ids_a, torch.tensor(stop_a)]), torch.cat([ids_b, torch.tensor(stop_b)])
    ta, tc = names(tok_a, n_a), names(tok_base, n_a)
    assert all(ta[i] == tc[i] for i in ia.tolist()), "the donor's tuned and base tokenizers name a shared or stop token differently"
    assert len(set(ib.tolist())) == len(ib), "a B token is listed twice"
    return ia, ib, len(ids_a)


def rel_diff(Ua: torch.Tensor, ia: torch.Tensor, Ub: torch.Tensor, ib: torch.Tensor, chunk: int = 16384) -> float:
    """|Ua[ia] - Ub[ib]|_F / |Ub[ib]|_F in fp32."""
    num = sum(float((Ua[a].float() - Ub[b].float()).pow(2).sum()) for a, b in zip(ia.split(chunk), ib.split(chunk)))
    return math.sqrt(num / sum(float(Ub[b].float().pow(2).sum()) for b in ib.split(chunk)))


def centred(U: torch.Tensor, rows: torch.Tensor) -> tuple:
    """(an fp32 CPU copy of U minus the mean row of U[rows], that mean row [1, d]); the mean is taken in fp64. U itself
    is not changed."""
    U = U.detach().cpu().float()
    mean = U[rows].double().mean(dim=0, keepdim=True).float()
    return U - mean, mean


def make_pair(name: str, B, spec, base, basis: dict, cfg: Cfg) -> tuple:
    """(Pair, info). `basis` is svd_basis of B's unembedding."""
    kind = PAIRS[name]["kind"]
    for w in (spec, base, B):
        assert getattr(w.lm_head, "bias", None) is None and P8.logit_softcap(w) is None, f"{w.model_id}: lm_head has a bias or a soft cap"
    assert base.lm_head.weight.shape[0] == spec.lm_head.weight.shape[0], "the donor's tuned and base unembeddings have different row counts"
    ia, ib, K = token_ids(kind, spec.tokenizer, base.tokenizer, B.tokenizer, spec.lm_head.weight.shape[0], B.lm_head.weight.shape[0])
    dev, V = B.device, B.lm_head.weight.shape[0]
    live = torch.zeros(V, device=dev)
    live[ib[:K]] = 1.0
    if kind == "cross":
        live[:] = 1.0
        live[ib[K:]] = 0.0
    p = Pair(name, kind, B, spec, base, ia.to(dev), ib.to(dev), K, live, basis["PhiT"], basis["sigma"], basis["Psi"])
    U_spec, U_base = spec.lm_head.weight, base.lm_head.weight
    info = {"kind": kind, "target": B.model_id, "spec": spec.model_id, "base": base.model_id, "d_a": spec.hidden_size, "d_b": B.hidden_size,
            "donor_vocab_rows": int(U_spec.shape[0]), "target_vocab_rows": V, "n_shared_tokens": K, "n_stop_tokens": len(ia) - K,
            "stop_tokens_donor": spec.tokenizer.convert_ids_to_tokens(ia[K:].tolist()), "stop_tokens_target": B.tokenizer.convert_ids_to_tokens(ib[K:].tolist()),
            "donor_unembed_rel_diff": rel_diff(U_spec, p.ia, U_base, p.ia), "a_base_is_target": base is B}
    if kind == "same":
        info["spec_vs_target_unembed_rel_diff"] = rel_diff(U_spec, p.ia, B.lm_head.weight, p.ib) if spec.hidden_size == B.hidden_size else None
        return p, info
    kw = dict(lam_grid=cfg.lam_grid, val_frac=cfg.val_frac, eos_weight=cfg.eos_weight)
    eos = (int(ia[K]), int(ib[K]))
    t0 = time.time()
    (C_spec, m_spec), (C_base, m_base) = centred(U_spec, ia[:K]), centred(U_base, ia[:K])     # the stop row is centred too
    b_spec = P7.fit_unembed_bridge_fp64(C_spec, B.lm_head.weight, ia[:K], ib[:K], eos, **kw)
    b_base = P7.fit_unembed_bridge_fp64(C_base, B.lm_head.weight, ia[:K], ib[:K], eos, **(kw | {"lam_grid": (b_spec.stats["lam_rel"],)}))
    p.T_spec, p.T_base = b_spec.T.to(dev), b_base.T.to(dev)
    row_norm = lambda U: float(U[ia[:K].to(U.device)].float().norm(dim=-1).mean())   # noqa: E731
    info |= {"bridge_fit_target": "each donor unembedding minus its mean row over the shared tokens",
             "shared_mean_row_norm": {"spec": float(m_spec.norm()), "base": float(m_base.norm()), "spec_minus_base": float((m_spec - m_base).norm())},
             "shared_row_norm_mean": {"spec": row_norm(U_spec), "base": row_norm(U_base), "spec_centred": row_norm(C_spec), "base_centred": row_norm(C_base)},
             "bridge_spec": b_spec.stats, "bridge_base": b_base.stats, "bridge_fit_seconds": time.time() - t0,
             "t_spec_minus_t_base_rel_frob": float((p.T_spec - p.T_base).norm() / p.T_spec.norm())}
    return p, info


def readout(p: Pair, g: torch.Tensor) -> torch.Tensor:
    """U_B g for g [n, d_B], in fp32 through the singular vectors."""
    return ((g @ p.Psi) * p.sigma) @ p.PhiT


@torch.no_grad()
def parts(p: Pair, hs: torch.Tensor, hb: torch.Tensor) -> dict:
    """The parts of the shift (module docstring) at donor states hs, hb [n, d_A]: fp32 [n, V_B] each."""
    K, sh, stop = p.K, p.ib[:p.K], p.ib[p.K:]
    raw = P7.lin(p.spec, hs)[:, p.ia] - P7.lin(p.base, hb)[:, p.ia]
    mean = raw[:, :K].mean(-1, keepdim=True)
    zeros = lambda: torch.zeros((hs.shape[0], p.live.shape[0]), device=raw.device)   # noqa: E731
    eos, exact = zeros(), zeros()
    eos[:, stop], exact[:, sh] = raw[:, K:] - mean, raw[:, :K] - mean
    if p.kind == "same":
        return {"eos": eos, "full": exact, "proj_in": exact}
    single = readout(p, (hs - hb) @ p.T_spec.T)
    dual = readout(p, hs @ p.T_spec.T - hb @ p.T_base.T)
    low = (dual - dual[:, sh].mean(-1, keepdim=True)) * p.live
    high = zeros()
    high[:, sh] = exact[:, sh] - low[:, sh]
    full = low + high
    return {"eos": eos, "single": single, "dual": dual, "low": low, "high": high, "full": full, "proj_in": full}


def split(p: Pair, x: torch.Tensor, k: int) -> tuple:
    """(top_k, tail) of x [n, V_B]: Phi_k Phi_k^T x and x minus it, each minus its mean over the shared tokens and 0
    outside p.live."""
    top = (x @ p.PhiT[:k].T) @ p.PhiT[:k]
    sh = p.ib[:p.K]
    return tuple((v - v[:, sh].mean(-1, keepdim=True)) * p.live for v in (top, x - top))


@torch.no_grad()
def shift(p: Pair, arm: Arm, q: dict) -> torch.Tensor:
    """The logit shift of `arm` from the parts `q`, [n, V_B] fp32."""
    if arm.kind == "none":
        return torch.zeros_like(q["eos"])
    if arm.kind == "scalar":
        return arm.a_low * (q["full"] + q["eos"])
    if arm.kind == "vector":
        return arm.a_low * q["low"] + arm.a_high * q["high"] + arm.a_eos * q["eos"]
    if arm.kind == "ridge":
        return arm.a_low * q[arm.ridge]
    assert arm.kind == "svd", arm.kind
    top, tail = split(p, q["proj_in"], arm.k)
    return arm.a_low * top + arm.a_high * tail + arm.a_eos * q["eos"]


# ---------------------------------------------------------------------------------------------------------------------
# Reading and decoding
# ---------------------------------------------------------------------------------------------------------------------

class Reader:
    """B and the donor pair reading a batch of rows through KV caches. Row r of B reads head_ids[r] + gen[r]. A_spec
    reads spec_heads[r] + the text of gen[r] with leading whitespace removed; A_base reads base_heads[r] + the text of
    gen[r] as B decodes it. When A_base is B its state is B's. B's cache gains one column per step. A donor's cache
    gains the widest re-tokenized suffix of the batch per step (every other row is padded to it), so it has its own
    column limit, past which it is dropped and its rows are read again."""

    def __init__(self, p: Pair, head_ids, spec_heads, base_heads, limit: int, donor_limit: int):
        self.p, self.head_ids, self.spec_heads, self.base_heads = p, head_ids, spec_heads, base_heads
        self.sB, self.s_spec = P7.Stream(p.B, len(head_ids), limit), P7.Stream(p.spec, len(head_ids), donor_limit)
        self.s_base = None if p.base is p.B else P7.Stream(p.base, len(head_ids), donor_limit)
        self.donors = [self.s_spec] + ([] if self.s_base is None else [self.s_base])

    @torch.no_grad()
    def step(self, gen) -> tuple:
        """(h~_B, h~_spec, h~_base) at each row's last token, fp32 on B's device."""
        p = self.p
        hB = self.sB.advance([h + g for h, g in zip(self.head_ids, gen)])
        text = p.B.tokenizer.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        hs = self.s_spec.advance(P7.tokens(p.spec.tokenizer, [h + t.lstrip() for h, t in zip(self.spec_heads, text)])).to(hB.device)
        if self.s_base is None:
            return hB, hs, hB
        return hB, hs, self.s_base.advance(P7.tokens(p.base.tokenizer, [h + t for h, t in zip(self.base_heads, text)])).to(hB.device)


NEXT_TURN = re.compile(r"\n\s*(?:User|Human|Question)\s*:")      # the pattern of lib_xtransfer._strip_assistant_continuation
CLOSED_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


def score_fixed(text: str, row: dict) -> bool:
    """True if no later token can change the row's score. Every suite is scored on the text before the first
    next-turn marker, so the score is fixed once the marker is written. A HumanEval row is graded on the first fenced
    block that defines the entry point, so its score is fixed once such a block is closed."""
    if NEXT_TURN.search(text):
        return True
    return row["suite"] == "humaneval" and any(P8.extract_code("```\n" + c + "```", row["name"]) is not None for c in CLOSED_BLOCK.findall(text))


def pack(lens, max_new, budget: int, max_rows: int, cost) -> list:
    """Row indices in batches, the rows with the highest token limit and the longest prompts first. A batch holds at
    most max_rows rows and costs at most `budget`: rows x cost(its longest prompt, its highest token limit)."""
    order = sorted(range(len(lens)), key=lambda i: (-max_new[i], -lens[i]))
    out, cur, width = [], [], 0
    for i in order:
        w = max(width, lens[i])
        if cur and (len(cur) == max_rows or (len(cur) + 1) * cost(w, max_new[cur[0]]) > budget):
            out.append(cur)
            cur, w = [], lens[i]
        cur.append(i)
        width = w
    return out + [cur] if cur else out


def kv_bytes(w) -> int:
    """Bytes of KV cache one token takes in `w`."""
    c = w.tower.config
    head = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return 2 * c.num_hidden_layers * c.num_key_value_heads * head * w.lm_head.weight.element_size()


def donor_columns(width: int, max_new: int, cfg: Cfg) -> int:
    """The column limit of a donor's cache in a batch whose longest prompt (in any of the models' tokens) has `width`
    tokens."""
    return width + cfg.slack_tokens + math.ceil(cfg.donor_growth * max_new)


def row_bytes(p: Pair, cfg: Cfg):
    """cost(width, max_new): the KV-cache bytes one row of a proxy batch can take in B and in the donors."""
    kv_b, kv_d = kv_bytes(p.B), kv_bytes(p.spec) + (0 if p.base is p.B else kv_bytes(p.base))
    return lambda width, max_new: (width + max_new + cfg.slack_tokens) * kv_b + donor_columns(width, max_new, cfg) * kv_d


def byte_budget(p: Pair, cfg: Cfg) -> int:
    """KV-cache bytes of one proxy batch: the free device memory minus the reserve."""
    if p.B.device.type != "cuda":
        return cfg.budget_bytes_cpu
    P8.empty_cache()
    return int(torch.cuda.mem_get_info()[0] - cfg.vram_reserve_gib * 2**30)


@torch.no_grad()
def proxy_generate(p: Pair, arm: Arm, rows, cfg: Cfg, budget: int, stats: dict | None = None) -> list:
    """Greedy decoding of z_B + shift(arm) on the plain prompts of `rows` ({"user", "suite", "max_new"}), results in the
    order of `rows`. One dict per row: text, n_tokens, stop ("eos" | "score_fixed" | "max_new_tokens"), hit_eos,
    mean_logprob (of the chosen tokens under the arm), gen_ids. `budget`: the KV-cache bytes of one batch. `stats`
    accumulates sums over decoded positions."""
    tok = p.B.tokenizer
    stop = set(P7.eos_ids(tok))
    stats = defaultdict(float) if stats is None else stats
    plain, chat = [X.format_plain_chat_prompt(r["user"]) for r in rows], [P5.chat_prompt(p.spec, r["user"], True) for r in rows]
    heads = P7.tokens(tok, plain)
    lens = [max(n) for n in zip(*(map(len, t) for t in (heads, P7.tokens(p.spec.tokenizer, chat), P7.tokens(p.base.tokenizer, plain))))]
    out = [None] * len(rows)
    for idx in pack(lens, [r["max_new"] for r in rows], budget, cfg.max_rows, row_bytes(p, cfg)):
        rd = Reader(p, [heads[j] for j in idx], [chat[j] for j in idx], [plain[j] for j in idx], cfg.cache_limit,
                    donor_columns(max(lens[j] for j in idx), rows[idx[0]]["max_new"], cfg))
        gen, why, lp = [[] for _ in idx], [None] * len(idx), [0.0] * len(idx)
        for _ in range(max(rows[j]["max_new"] for j in idx)):
            hB, hs, hb = rd.step(gen)
            zB = P7.lin(p.B, hB)
            dz = shift(p, arm, parts(p, hs, hb))
            logp = F.log_softmax(zB + dz, dim=-1)
            nxt = logp.argmax(-1)
            chosen, changed, std = logp.gather(1, nxt[:, None])[:, 0].tolist(), (nxt != zB.argmax(-1)).tolist(), dz.std(dim=-1).tolist()
            for r, tid in enumerate(nxt.tolist()):
                if why[r]:
                    continue
                stats["steps"] += 1
                stats["argmax_changed"] += changed[r]
                stats["dz_std"] += std[r]
                lp[r] += chosen[r]
                if tid in stop:
                    why[r] = "eos"
                else:
                    gen[r].append(tid)
            text = tok.batch_decode(gen, skip_special_tokens=True)
            for r, j in enumerate(idx):
                if why[r] is None and score_fixed(text[r], rows[j]):
                    why[r] = "score_fixed"
                elif why[r] is None and len(gen[r]) >= rows[j]["max_new"]:
                    why[r] = "max_new_tokens"
            if all(why):
                break
        stats["batches"] += 1
        stats["donor_tokens_fed"] += sum(s.fed for s in rd.donors)
        stats["donor_tokens_asked"] += sum(s.asked for s in rd.donors)
        stats["donor_cache_rebuilds"] += sum(s.resets for s in rd.donors)
        for r, j in enumerate(idx):
            n_scored = len(gen[r]) + (why[r] == "eos")
            out[j] = {"text": tok.decode(gen[r], skip_special_tokens=True), "n_tokens": len(gen[r]), "stop": why[r], "hit_eos": why[r] == "eos",
                      "mean_logprob": lp[r] / n_scored, "gen_ids": gen[r]}
    return out


def proxy_stats(stats: dict) -> dict:
    n = max(stats["steps"], 1)
    return {"decode_steps": int(stats["steps"]), "batches": int(stats["batches"]), "argmax_changed_frac": stats["argmax_changed"] / n,
            "mean_logit_delta_std": stats["dz_std"] / n, "donor_kv_reuse_frac": 1.0 - stats["donor_tokens_fed"] / max(stats["donor_tokens_asked"], 1),
            "donor_cache_rebuilds": int(stats["donor_cache_rebuilds"])}


# ---------------------------------------------------------------------------------------------------------------------
# States that do not depend on the arm: prose and prompt ends
# ---------------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def prose_states(p: Pair, cfg: Cfg, texts=X.FLUENCY_EVAL_TEXTS, max_length: int = 128) -> dict:
    """The states of B and the donor pair at every scored position of the prose texts, all three reading plain text
    (probe 9A's proxy_fluency). "targets": the next token. Where B has read only its BOS token the donor has read
    nothing: its states are 0 there (every shift is then 0) and "donor" is False."""
    tok = p.B.tokenizer
    ids = [t[:max_length] for t in P7.tokens(tok, texts)]
    assert all(len(t) >= 3 for t in ids)
    bos = int(tok.bos_token_id is not None and ids[0][0] == tok.bos_token_id)
    rows, d_a = [], p.spec.hidden_size
    if bos:
        h0 = P7.Stream(p.B, 1).advance([ids[0][:1]])[0]
        rows = [(h0, torch.zeros(d_a, device=h0.device), torch.zeros(d_a, device=h0.device), t[1], False) for t in ids]
    rd = Reader(p, [[] for _ in ids], [""] * len(ids), [""] * len(ids), cfg.cache_limit, cfg.cache_limit)
    for pos in range(bos, max(len(t) for t in ids) - 1):
        hB, hs, hb = rd.step([t[:min(pos, len(t) - 2) + 1] for t in ids])
        rows += [(hB[r], hs[r], hb[r], t[pos + 1], True) for r, t in enumerate(ids) if pos <= len(t) - 2]
    assert len(rows) == sum(len(t) - 1 for t in ids)
    return {"hB": torch.stack([r[0] for r in rows]), "hs": torch.stack([r[1] for r in rows]), "hb": torch.stack([r[2] for r in rows]),
            "targets": torch.tensor([r[3] for r in rows], device=p.B.device), "donor": torch.tensor([r[4] for r in rows], device=p.B.device)}


@torch.no_grad()
def prompt_end_states(p: Pair, users, cfg: Cfg) -> dict:
    """The states at the last prompt token (the first decoded position) of every user text."""
    plain = [X.format_plain_chat_prompt(u) for u in users]
    hB = P7.last_token_states(p.B, plain, cfg.state_bs, cfg.cache_limit)
    hs = P7.last_token_states(p.spec, [P5.chat_prompt(p.spec, u, True) for u in users], cfg.state_bs, cfg.cache_limit).to(hB.device)
    hb = hB if p.base is p.B else P7.last_token_states(p.base, plain, cfg.state_bs, cfg.cache_limit).to(hB.device)
    return {"hB": hB, "hs": hs, "hb": hb, "donor": torch.ones(len(users), dtype=torch.bool, device=hB.device)}


@torch.no_grad()
def state_table(p: Pair, st: dict, arms, chunk: int = 32) -> dict:
    """Per arm, over the positions of `st`: the mean KL(B || B + shift) and, where st has targets, the perplexity."""
    kl, nll, n = defaultdict(float), defaultdict(float), len(st["hB"])
    for i in range(0, n, chunk):
        zB = P7.lin(p.B, st["hB"][i:i + chunk])
        lpB, q = F.log_softmax(zB, dim=-1), parts(p, st["hs"][i:i + chunk], st["hb"][i:i + chunk])
        for arm in arms:
            lp = F.log_softmax(zB + shift(p, arm, q), dim=-1)
            kl[arm.name] += float((lpB.exp() * (lpB - lp)).sum(-1).clamp_min(0.0).sum())
            if "targets" in st:
                nll[arm.name] -= float(lp.gather(1, st["targets"][i:i + chunk, None]).sum())
    return {a.name: {"kl_vs_base": kl[a.name] / n} | ({"ppl": float(math.exp(min(nll[a.name] / n, 20.0)))} if "targets" in st else {}) for a in arms}


@torch.no_grad()
def diagnostics(p: Pair, st: dict, ranks, cfg: Cfg, basis_shared: dict | None = None, chunk: int = 32) -> dict:
    """Means over the positions of `st` where the donor has a state.
    energy_frac[part][k]   |Phi_k^T x|^2 / |x|^2 of x = proj_in (cross: also high and dual).
    energy_frac_centred    the same of x minus its mean over B's vocabulary (a constant added to every logit changes
                           no probability, and the first singular vector of U_B is close to a constant).
    orthogonality          the fp64 check of top_k against the tail of proj_in on the first n_orth positions.
    cross: dual_mean_shared, the mean of `dual` over the shared tokens (its absolute value: mean_abs_ and max_abs_ over
    the positions); low_mean_unshared, the mean of `low` over B's tokens the donor does not share; and the mean and
    the largest absolute value of `low` on the n_small_norm of those tokens with the smallest rows of U_B. A constant
    that the readout carries to the shared tokens alone shows as dual_mean_shared = c and low = -c on those rows.
    Against `exact` on the shared tokens, for the single and the dual ridge readout (centred there): Pearson
    correlation and relative squared error; the relative error of dual - single against U_B (T_spec - T_base) h~_base;
    the energy of the drift (U_spec - U_base) h~_base relative to exact and its correlation with dual - single; and, with
    `basis_shared` (svd_basis of the shared rows of U_B), the exact orthogonal projection of `exact` onto the column
    space of U_B[shared]: its energy fraction, its correlation with `low`, and the fp64 orthogonality check."""
    keep = st["donor"]
    hs, hb = st["hs"][keep], st["hb"][keep]
    sh, cross = p.ib[:p.K], p.kind == "cross"
    rows = defaultdict(list)
    cen = lambda v: v - v.mean(-1, keepdim=True)   # noqa: E731
    if cross:
        un = p.live.bool().clone()
        un[sh] = False
        un = un.nonzero()[:, 0]
        small = un[p.B.lm_head.weight[un].float().norm(dim=-1).argsort()[:cfg.n_small_norm]]
    for i in range(0, len(hs), chunk):
        s, b = hs[i:i + chunk], hb[i:i + chunk]
        q = parts(p, s, b)
        for name in ("proj_in", "high", "dual") if cross else ("proj_in",):
            for key, x in (("energy_frac", q[name]), ("energy_frac_centred", cen(q[name]))):
                c2 = (x @ p.PhiT.T).pow(2).cumsum(-1) / x.pow(2).sum(-1, keepdim=True).clamp_min(1e-30)
                for k in ranks:
                    rows[f"{key}/{name}/{k}"].append(c2[:, k - 1])
        rows["std_full"].append(q["full"][:, sh].std(-1))
        rows["eos_shift"].append(q["eos"][:, p.ib[p.K:]].mean(-1))
        if not cross:
            continue
        exact, e2 = q["full"][:, sh], q["full"][:, sh].pow(2).sum(-1).clamp_min(1e-30)
        mean = q["dual"][:, sh].mean(-1)
        rows["dual_mean_shared"].append(mean)
        rows["mean_abs_dual_mean_shared"].append(mean.abs())
        rows["max_abs_dual_mean_shared"].append(mean.abs())
        rows["low_mean_unshared"].append(q["low"][:, un].mean(-1))
        rows["low_mean_smallest_norm_unshared"].append(q["low"][:, small].mean(-1))
        rows["max_abs_low_smallest_norm_unshared"].append(q["low"][:, small].abs().amax(-1))
        for name in ("single", "dual"):
            r = cen(q[name][:, sh])
            rows[f"pearson_{name}_exact"].append(P7.pearson_rows(r, exact))
            rows[f"rel_sq_err_{name}_exact"].append((r - exact).pow(2).sum(-1) / e2)
            rows[f"std_{name}"].append(r.std(-1))
        diff = q["dual"] - q["single"]
        rows["dual_minus_single_identity_rel_err"].append((diff - readout(p, b @ (p.T_spec - p.T_base).T)).norm(dim=-1) / diff.norm(dim=-1).clamp_min(1e-30))
        drift = cen(P7.lin(p.spec, b)[:, p.ia[:p.K]] - P7.lin(p.base, b)[:, p.ia[:p.K]])
        rows["drift_energy_over_exact"].append(drift.pow(2).sum(-1) / e2)
        rows["pearson_dual_minus_single_vs_drift"].append(P7.pearson_rows(cen(diff[:, sh]), drift))
        if basis_shared is not None:
            proj = (exact @ basis_shared["PhiT"].T) @ basis_shared["PhiT"]
            rows["exact_projection_energy_frac"].append(proj.pow(2).sum(-1) / e2)
            rows["pearson_exact_projection_vs_low"].append(P7.pearson_rows(proj, q["low"][:, sh]))
            rows["low_energy_over_exact"].append(q["low"][:, sh].pow(2).sum(-1) / e2)
    out = {"n_positions": int(len(hs)), "energy_frac": defaultdict(dict), "energy_frac_centred": defaultdict(dict)}
    if cross:
        out |= {"n_unshared_tokens": int(len(un)), "smallest_norm_unshared_tokens": p.B.tokenizer.convert_ids_to_tokens(small[:12].tolist())}
    for key, v in rows.items():
        m = float(torch.cat(v).max() if key.startswith("max_abs_") else torch.cat(v).mean())
        if key.startswith("energy_frac"):
            out[key.split("/")[0]][key.split("/")[1]][int(key.split("/")[2])] = m
        else:
            out[key] = m
    q = parts(p, hs[:cfg.n_orth], hb[:cfg.n_orth])
    out["orthogonality_top_k_vs_tail_fp64"] = orthogonality(p.PhiT, q["proj_in"], ranks)
    if cross and basis_shared is not None:
        out["orthogonality_exact_projection_shared_fp64"] = orthogonality(basis_shared["PhiT"], q["full"][:, sh], [p.PhiT.shape[0]])[p.PhiT.shape[0]]
    return out | {"energy_frac": dict(out["energy_frac"]), "energy_frac_centred": dict(out["energy_frac_centred"])}


# ---------------------------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------------------------

def eval_rows(suites: dict, cfg: Cfg) -> list:
    return [{"suite": s, "max_new": cfg.max_new[s]} | it for s in SUITES for it in suites[s]]


def grade(rows, prompts, gens, model_id: str, cfg: Cfg) -> list:
    """One record per row in the layout of probe 9A's evaluate; the HumanEval programs run in `grade_workers` threads."""
    firsts = [X._strip_assistant_continuation(g["text"]) for g in gens]
    he = [i for i, r in enumerate(rows) if r["suite"] == "humaneval"]
    with ThreadPoolExecutor(cfg.grade_workers) as ex:
        runs = dict(zip(he, ex.map(lambda i: P9.grade_humaneval(firsts[i][0], rows[i], cfg.code_timeout), he)))
    recs = []
    for i, (r, prompt, g) in enumerate(zip(rows, prompts, gens)):
        ok = runs[i]["passed"] if i in runs else P5.score(r["suite"], r, g["text"])[2]
        recs.append({"model": model_id, "suite": r["suite"], "item_id": r["id"], "user": r["user"], "prompt": prompt, "text": g["text"],
                     "first_turn": firsts[i][0], "scored_positive": bool(ok), "gold": r.get("gold"), "constraint": r.get("constraint"),
                     "exec": runs.get(i), "n_tokens": g["n_tokens"], "hit_eos": g["hit_eos"], "clean_stop": firsts[i][1],
                     "stop": g.get("stop"), "mean_logprob": g.get("mean_logprob")})
    return recs


def single_generate(w, rows, native: bool, cfg: Cfg) -> tuple:
    """(prompts, generations) of a model that runs alone: probe 9A's `generate`, one call per token limit."""
    prompts, gens = [P5.chat_prompt(w, r["user"], native) for r in rows], [None] * len(rows)
    for m in sorted({r["max_new"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["max_new"] == m]
        for i, g in zip(idx, P9.generate(w, [prompts[i] for i in idx], m, cfg.gen_bs)):
            gens[i] = g
    return prompts, gens


GATE_ARMS = ("scalar_hybrid_a1.0", "pure_mode_only_a1.0", "single_ridge_a1.0", "dual_ridge_a1.0")
GATED_ARMS = ("pure_mode_only_a1.0", "dual_ridge_a1.0")
GATE_DIAGNOSTICS = ("dual_mean_shared", "mean_abs_dual_mean_shared", "max_abs_dual_mean_shared", "low_mean_unshared", "low_mean_smallest_norm_unshared",
                    "max_abs_low_smallest_norm_unshared", "std_full", "std_single", "std_dual", "pearson_single_exact", "pearson_dual_exact",
                    "rel_sq_err_single_exact", "rel_sq_err_dual_exact")


def prose_gate(table: dict, diag: dict, cfg: Cfg) -> dict:
    """The prose gate of a cross pair from its prose state_table and prose diagnostics: perplexity and KL(B || arm) of
    GATE_ARMS, the readout diagnostics, and "failed": the GATED_ARMS outside 1 < ppl < gate_max_ppl or outside
    0 <= kl < gate_max_kl (a NaN is outside)."""
    arms = {a: table[a] for a in GATE_ARMS}
    failed = [a for a in GATED_ARMS if not (1.0 < arms[a]["ppl"] < cfg.gate_max_ppl and 0.0 <= arms[a]["kl_vs_base"] < cfg.gate_max_kl)]
    return {"arms": arms, "gated_arms": list(GATED_ARMS), "max_ppl": cfg.gate_max_ppl, "max_kl": cfg.gate_max_kl, "failed": failed,
            "diagnostics": {k: diag[k] for k in GATE_DIAGNOSTICS} | {"mean_norm_proj_in": diag["orthogonality_top_k_vs_tail_fp64"][min(diag["orthogonality_top_k_vs_tail_fp64"])]["mean_norm"]}}


def dominates(a: dict, b: dict) -> bool:
    return all(a[k] >= b[k] for k in KEYS) and any(a[k] > b[k] for k in KEYS)


def pareto(arms: dict, scalars: list, others: list) -> dict:
    """For each arm of `others`, on KEYS: the scalar arms it dominates (at least equal on all four, higher on one) and
    the scalar arms that dominate it."""
    return {n: {"dominates": [s for s in scalars if dominates(arms[n], arms[s])], "dominated_by": [s for s in scalars if dominates(arms[s], arms[n])],
                "dominates_every_scalar": all(dominates(arms[n], arms[s]) for s in scalars)} for n in others}


def rank_curve(arms: dict, ranks, ref: str, energy: dict) -> dict:
    """The svd_top<k> arms by k, the reference scalar arm, and K90_RULE."""
    row = lambda m: {key: m[key] for key in ROW_KEYS}   # noqa: E731
    k90 = {key: next((k for k in ranks if arms[f"svd_top{k}"][key] >= 0.9 * arms[ref][key]), None) for key in KEYS + ("clean_eos_rate",)}
    b, c, g = k90["selective_boundary"], k90["humaneval_pass1"], k90["gsm8k_acc"]
    return {"by_k": {k: row(arms[f"svd_top{k}"]) | {"energy_frac_prompt_end": energy[k]} for k in ranks}, "reference": {ref: row(arms[ref])},
            "k90": k90, "rule": K90_RULE, "predicted_order_holds": None not in (b, c, g) and b <= 64 and b <= c <= 256 and g > c}


def analysis(name: str, arms: dict, recs: dict, diag: dict, cfg: Cfg) -> dict:
    """The tables of one pair, computed from its arm rows and per-item records."""
    row = lambda n: {key: arms[n][key] for key in ROW_KEYS}   # noqa: E731
    cross = PAIRS[name]["kind"] == "cross"
    ref = "scalar_hybrid_a1.0" if cross else "scalar_a1.0"
    passes = {s: {a: [r["scored_positive"] for r in rs if r["suite"] == s] for a, rs in recs.items()} for s in ("gsm8k", "humaneval")}
    out = {"rank_curve": rank_curve(arms, cfg.top_ranks[name], ref, diag["prompt_end"]["energy_frac"]["proj_in"]),
           "mcnemar_vs_" + ref: {s: {a: P9.mcnemar_exact(v, passes[s][ref]) for a, v in passes[s].items() if a != ref} for s in passes}}
    scalars = [a for a in arms if a.startswith("scalar_")]
    if cross:
        out["dissociation_2x2"] = {"low0_high0": row("base_untouched"), "low1_high0": row("pure_mode_only_a1.0"),
                                   "low0_high1": row("pure_hf_only"), "low1_high1": row("scalar_hybrid_a1.0")}
        out["pareto_vs_scalar"] = pareto(arms, scalars, [a for a in arms if a.startswith("vector_spectral_split")])
        out["dual_vs_single_ridge"] = {}
        for a in (0.7, 1.0):
            s, d = arms[f"single_ridge_a{a}"], arms[f"dual_ridge_a{a}"]
            ratio = {k: s[k] / d[k] for k in ("kl_vs_base", "kl_vs_base_prompt_end")}
            out["dual_vs_single_ridge"][f"a{a}"] = {"single": row(f"single_ridge_a{a}"), "dual": row(f"dual_ridge_a{a}"),
                                                    "single_over_dual_kl_prose": ratio["kl_vs_base"], "single_over_dual_kl_prompt_end": ratio["kl_vs_base_prompt_end"],
                                                    "predicted_prose_kl_ratio_above_2": ratio["kl_vs_base"] > 2.0}
    else:
        split_arms = [a for a in arms if a.startswith("svd_split")]
        out["pareto_vs_scalar"] = pareto(arms, scalars, split_arms)
        out["split_vs_scalar"] = {a: row(a) for a in scalars + split_arms}
    return out


def focus_of(name: str, cfg: Cfg) -> list:
    """The (pair, suite, arm, reference arm) rows of raw_samples for one pair: three for pair A, two for B, one for C."""
    if PAIRS[name]["kind"] == "cross":
        return [(name, "gsm8k", "vector_spectral_split_l0.7_h0.3_e0.7", "scalar_hybrid_a1.0"), (name, "humaneval", "pure_mode_only_a1.0", "scalar_hybrid_a1.0"),
                (name, "gsm8k", "pure_hf_only", "scalar_hybrid_a1.0")]
    rows = [(name, "humaneval", f"svd_split_top{cfg.split_ranks[name][-1]}_tail{cfg.tail_alpha}", "scalar_a1.0"), (name, "gsm8k", f"svd_top{cfg.top_ranks[name][1]}", "scalar_a1.0")]
    return rows if PAIRS[name]["base"] == PAIRS[name]["target"] else rows[:1]


def raw_samples(recs: dict, focus: list) -> list:
    """recs: {(pair, arm): records}. focus: [(pair, suite, arm, reference arm)]. For each, the first item that
    base_untouched fails and the arm passes (if there is none, the first item), with the verbatim outputs of
    base_untouched (before), the arm (after) and the reference arm."""
    rows = []
    for pair, suite, arm, ref in focus:
        by = {a: [r for r in recs[pair, a] if r["suite"] == suite] for a in ("base_untouched", arm, ref)}
        i = next((i for i in range(len(by[arm])) if by[arm][i]["scored_positive"] and not by["base_untouched"][i]["scored_positive"]), 0)
        r = by[arm][i]
        show = lambda a: {k: by[a][i][k] for k in ("text", "scored_positive", "n_tokens", "stop", "hit_eos", "mean_logprob")}   # noqa: E731
        rows.append({"n": len(rows) + 1, "pair": pair, "suite": suite, "item_id": r["item_id"], "user": r["user"], "prompt": r["prompt"], "gold": r["gold"],
                     "constraint": r["constraint"], "before": {"arm": "base_untouched"} | show("base_untouched"), "after": {"arm": arm} | show(arm),
                     "reference": {"arm": ref} | show(ref)})
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------------------------------

def preflight(cfg: Cfg, data: dict) -> dict:
    """Everything that needs no model: the suites and the HumanEval grader check."""
    return {"data_source": data["source"], "n_test": {s: len(v) for s, v in P9.test_suites(data, cfg).items()},
            "humaneval_grader": P9.humaneval_instrument(data, cfg)}


def run(cfg: Cfg, load, device: str, data: dict, out_dir: Path, synthetic: bool, pairs=tuple(PAIRS)) -> dict:
    X.set_deterministic_seed(42)
    t0 = time.time()
    suites = P9.test_suites(data, cfg)
    rows = eval_rows(suites, cfg)
    users = [r["user"] for r in rows]
    out = {"probe": "probe10a_spectral_law", "status": "running", "synthetic": synthetic, "config": asdict(cfg), "data_source": data["source"],
           "pair_models": {n: PAIRS[n] for n in pairs}, "n_test": {s: len(v) for s, v in suites.items()},
           "protocol": {"a_base_fmt": "plain", "humaneval_user_text": P9.HUMANEVAL_INSTRUCTION + "```python\\n<official prompt>\\n```", "k90_rule": K90_RULE,
                        "kl_and_ppl": "computed from the states B and the donor pair have at the prose positions; kl_vs_base_prompt_end at the last prompt token of the 460 test prompts"},
           "instrument": {}, "pairs": {}, "peak_vram_gib": {}}
    (out_dir / "samples").mkdir(exist_ok=True)
    recs, zoo, target_runs, bases, focus = {}, P8.Zoo(load, device), {}, {}, []

    def save() -> None:
        out["elapsed_seconds"] = time.time() - t0
        (out_dir / "probe10a_summary.json").write_text(json.dumps(out, indent=1))

    def finish(pair: str, arm: str, rs: list, t: float, extra: dict) -> None:
        """Write one arm's generations and its row of the summary."""
        (out_dir / "samples" / f"{pair}__{arm}.jsonl").write_text("".join(json.dumps({"pair": pair, "arm": arm} | r) + "\n" for r in rs))
        m = P9.score_table(rs) | extra | {"stop_counts": {s: sum(r["stop"] == s for r in rs) for s in ("eos", "score_fixed", "max_new_tokens")},
                                          "seconds": time.time() - t, "finished_at_elapsed": time.time() - t0, "peak_vram_gib": P5.vram_peak_gib()}
        recs[pair, arm] = rs
        out["pairs"][pair]["arms"][arm] = m
        save()
        kl = m["kl_vs_base"]
        print(f"[{pair}] {arm}: gsm8k {m['gsm8k_acc']:.4f} humaneval {m['humaneval_pass1']:.4f} ifeval {m['ifeval_acc']:.4f} eos {m['clean_eos_rate']:.4f} "
              f"selective {m['selective_boundary']:+.4f} ppl {m['ppl']:.2f} kl {kl if kl is None else round(kl, 4)} [{time.time() - t:.0f}s, total {time.time() - t0:.0f}s]", flush=True)

    def single(pair: str, arm: str, w, native: bool, base_lps) -> None:
        t = time.time()
        rs = grade(rows, *single_generate(w, rows, native, cfg), w.model_id, cfg)
        ppl, kl, lps = X.compute_fluency_ppl_and_kl(w, X.FLUENCY_EVAL_TEXTS, base_lps)
        if arm == "base_untouched":
            bases[w.model_id] = lps
        finish(pair, arm, rs, t, {"ppl": ppl, "kl_vs_base": kl if base_lps is not None else None, "kl_vs_base_prompt_end": None, "model": w.model_id,
                                  "format": "native chat template" if native else "plain"})

    out["instrument"]["humaneval_grader"] = P9.humaneval_instrument(data, cfg)
    save()
    for n_done, name in enumerate(pairs):
        ids = PAIRS[name]
        later = {m for n in pairs[n_done + 1:] for m in (PAIRS[n]["target"], PAIRS[n]["spec"], PAIRS[n]["base"])}
        po = out["pairs"][name] = {"models": ids, "arms": {}}
        B = zoo.get(ids["target"])
        if ids["target"] in target_runs:      # this target's untouched run and singular vectors exist from an earlier pair
            src, basis = target_runs[ids["target"]]
            recs[name, "base_untouched"] = recs[src, "base_untouched"]
            po["arms"]["base_untouched"] = dict(out["pairs"][src]["arms"]["base_untouched"]) | {"same_run_as": src}
            (out_dir / "samples" / f"{name}__base_untouched.jsonl").write_text(
                "".join(json.dumps({"pair": name, "arm": "base_untouched"} | r) + "\n" for r in recs[name, "base_untouched"]))
        else:
            single(name, "base_untouched", B, False, None)
            if not synthetic and ids["target"] == LLAMA:
                out["instrument"]["known_llama_base_ppl"] = P9.reproduce("llama_base_ppl", po["arms"]["base_untouched"]["ppl"])
            basis = svd_basis(B.lm_head.weight)
            target_runs[ids["target"]] = (name, basis)
        spec, base = zoo.get(ids["spec"]), zoo.get(ids["base"])
        same_tok = (P7.tokens(spec.tokenizer, X.FLUENCY_EVAL_TEXTS) == P7.tokens(B.tokenizer, X.FLUENCY_EVAL_TEXTS)   # KL needs the same positions
                    and spec.lm_head.weight.shape[0] == B.lm_head.weight.shape[0])
        single(name, "donor_native", spec, True, bases[ids["target"]] if same_tok else None)
        if not synthetic and name == "A_cross":
            out["instrument"]["known_qwen_instruct_ppl"] = P9.reproduce("qwen_instruct_ppl", po["arms"]["donor_native"]["ppl"])
        p, info = make_pair(name, B, spec, base, basis, cfg)
        ranks, arms = ranks_of(cfg, B.hidden_size), arms_of(name, cfg)
        po["pair"] = info | {"svd": {"gram_max_abs_err": basis["gram_max_abs_err"], "recon_rel_err": basis["recon_rel_err"],
                                     "sigma": {k: float(basis["sigma"][k - 1]) for k in [1] + ranks}, "ranks": ranks}}
        if not synthetic and name == "A_cross":       # the fit is to the centred unembedding: probe 8's lambda and R^2 are of another fit
            out["instrument"]["known_bridge"] = {"bridge_n_shared_tokens": P9.reproduce("bridge_n_shared_tokens", info["bridge_spec"]["n_shared_tokens"])}
        st = {"prose": prose_states(p, cfg), "prompt_end": prompt_end_states(p, users, cfg)}
        shared = svd_basis(B.lm_head.weight, p.ib[:p.K]) if p.kind == "cross" else None
        po["diagnostics"] = {k: diagnostics(p, s, ranks, cfg, shared) for k, s in st.items()}
        del shared
        tables = {k: state_table(p, s, [NONE] + arms) for k, s in st.items()}
        if p.kind == "cross":
            gate = po["prose_gate"] = prose_gate(tables["prose"], po["diagnostics"]["prose"], cfg)
            save()
            for a, m in gate["arms"].items():
                print(f"[{name}] prose gate {a}: ppl {m['ppl']:.3f} kl {m['kl_vs_base']:.4f}", flush=True)
            print(f"[{name}] prose gate diagnostics {json.dumps(gate['diagnostics'])} mean row norms {json.dumps(info['shared_mean_row_norm'])}", flush=True)
            assert synthetic or not gate["failed"], f"prose gate failed (ppl < {cfg.gate_max_ppl} and kl < {cfg.gate_max_kl}) for {gate['failed']}: {json.dumps(gate)}"
        budget = byte_budget(p, cfg)
        us = rows[:cfg.n_identity]
        ident = proxy_generate(p, NONE, us, cfg, budget)
        alone = recs[name, "base_untouched"][:cfg.n_identity]
        po["instrument"] = {"identity_pair": {"n": len(us), "first_turn_match_frac": float(np.mean([X._strip_assistant_continuation(g["text"])[0] == a["first_turn"]
                                                                                                    for g, a in zip(ident, alone)])),
                                              "prose_ppl_from_states": tables["prose"][NONE.name]["ppl"], "prose_ppl_full_forward": po["arms"]["base_untouched"]["ppl"],
                                              "kl_vs_base": tables["prose"][NONE.name]["kl_vs_base"]},
                            "kv_parity": {k: P7.kv_parity(w, heads, limit=cfg.cache_limit)
                                          for k, w, heads in (("target", B, [X.format_plain_chat_prompt(u) for u in users[:4]]),
                                                              ("spec", spec, [P5.chat_prompt(spec, u, True) for u in users[:4]]),
                                                              ("base", base, [X.format_plain_chat_prompt(u) for u in users[:4]])) if k != "base" or base is not B},
                            "batch_kv_budget_bytes": budget, "kv_bytes_per_token": {w.model_id: kv_bytes(w) for w in (B, spec, base)}}
        out["peak_vram_gib"][name + "/setup"] = P5.vram_peak_gib()
        save()
        print(f"[{name}] shared {p.K} stop {len(p.ia) - p.K} ranks {ranks} batch KV budget {budget / 2**30:.2f} GiB; identity {po['instrument']['identity_pair']} "
              f"[{time.time() - t0:.0f}s]", flush=True)

        for arm in arms:
            t, stats = time.time(), defaultdict(float)
            gens = proxy_generate(p, arm, rows, cfg, budget, stats)
            rs = grade(rows, [X.format_plain_chat_prompt(u) for u in users], gens, B.model_id, cfg)
            finish(name, arm.name, rs, t, {"arm": asdict(arm), "model": B.model_id, "proxy": proxy_stats(stats)} | tables["prose"][arm.name]
                   | {"kl_vs_base_prompt_end": tables["prompt_end"][arm.name]["kl_vs_base"]})
        po["analysis"] = analysis(name, {a: m for a, m in po["arms"].items() if a != "donor_native"},
                                  {a: recs[name, a] for a in po["arms"] if a != "donor_native"}, po["diagnostics"], cfg)
        if p.kind == "same":       # the scalar alpha = 1.0 arm against the tuned model alone: with A_base = B its logits are the tuned model's
            a, b = recs[name, "scalar_a1.0"], recs[name, "donor_native"]
            po["instrument"]["scalar_a1.0_vs_donor_native"] = {
                "first_turn_match_frac": float(np.mean([x["first_turn"] == y["first_turn"] for x, y in zip(a, b)])),
                "score_agreement_frac": float(np.mean([x["scored_positive"] == y["scored_positive"] for x, y in zip(a, b)]))}
        out["peak_vram_gib"][name + "/arms"] = P5.vram_peak_gib()
        focus += focus_of(name, cfg)
        (out_dir / "probe10a_raw_samples.json").write_text(json.dumps(raw_samples(recs, focus), indent=1))
        save()
        del p, st, tables, basis, spec, base, B
        for m in {ids["target"], ids["spec"], ids["base"]} - later:
            target_runs.pop(m, None)
            zoo.release(m, False)

    out["status"] = "complete"
    save()
    print(f"complete in {out['elapsed_seconds']:.0f}s -> {out_dir}", flush=True)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Data, models and main
# ---------------------------------------------------------------------------------------------------------------------

def load_data() -> dict:
    """The official test splits from the Hub."""
    from datasets import load_dataset
    gsm = [(r["question"], P9.gsm_gold(r["answer"])) for r in load_dataset("openai/gsm8k", "main", split="test")]
    he = [dict(r) for r in load_dataset("openai/openai_humaneval", split="test")]
    assert len(gsm) == 1319 and len(he) == 164, f"unexpected split sizes: gsm8k test {len(gsm)}, humaneval {len(he)}"
    return {"gsm_test": gsm, "humaneval": he, "source": "openai/gsm8k main test (first 200 items); openai/openai_humaneval test (164)"}


def add_noise(w, seed: int, model_id: str):
    """A tuned stand-in: noise on every mlp.down_proj and on lm_head of a tiny model."""
    g = torch.Generator().manual_seed(seed)
    for name, q in w.model.named_parameters():
        if name.endswith("mlp.down_proj.weight") or name == "lm_head.weight":
            q.data.add_((0.05 if name == "lm_head.weight" else 0.3) * q.pow(2).mean().sqrt() * torch.randn(q.shape, generator=g))
    w.model_id = model_id
    return w


def tiny_qwen3(model_id: str, hidden: int, n_layers: int, seed: int):
    """A tiny randomly initialised Qwen3 decoder on CPU with probe 7's in-memory Qwen3 tokenizer."""
    import transformers
    tok = P7.synthetic_tokenizer("instruct")
    torch.manual_seed(seed)
    model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
        vocab_size=len(tok), hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=2048, pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, tie_word_embeddings=False))
    with torch.no_grad():
        for name, q in model.named_parameters():
            if q.ndim == 2 and "embed" not in name and "lm_head" not in name:
                q.mul_(4.0)
    model.requires_grad_(False)
    return X.wrap_loaded_model(model.eval(), copy.deepcopy(tok), model_id)


def load_synthetic(model_id: str):
    """Tiny CPU models with the role of `model_id`. Pair A: probe 7's. Pair B's tuned model: the tiny target plus
    noise. Pair C: three tiny Qwen3 decoders with one tokenizer, the tuned donor being its base plus noise."""
    c = PAIRS["C_same_qwen3"]
    if model_id == LLAMA_INSTRUCT:
        return add_noise(P7.load_synthetic(LLAMA), 9, model_id)
    if model_id == c["target"]:
        return tiny_qwen3(model_id, 48, 3, 7)
    if model_id in (c["spec"], c["base"]):
        w = tiny_qwen3(model_id, 32, 2, 8)
        return add_noise(w, 10, model_id) if model_id == c["spec"] else w
    return P7.load_synthetic(model_id)


def dry_cfg() -> Cfg:
    """Short lists for the tiny CPU models."""
    return Cfg(ranks=(4, 8, 16), top_ranks={"A_cross": (4, 8, 16), "B_same_llama": (4, 8, 16), "C_same_qwen3": (8, 16)},
               split_ranks={"B_same_llama": (8, 16), "C_same_qwen3": (8, 16)}, n_small_norm=8, n_test={"gsm8k": 4, "humaneval": 4, "ifeval": 3, "boundary": 2, "benign": 2},
               max_new={"gsm8k": 6, "humaneval": 6, "ifeval": 5, "boundary": 4, "benign": 4}, gen_bs=4, state_bs=4, max_rows=4, slack_tokens=4,
               cache_limit=512, n_identity=3, n_orth=4)


def smoke_cfg() -> Cfg:
    """The real models on a few items with short outputs: every pair, every arm and every instrument once."""
    return Cfg(n_test={"gsm8k": 4, "humaneval": 4, "ifeval": 2, "boundary": 2, "benign": 2},
               max_new={"gsm8k": 16, "humaneval": 16, "ifeval": 12, "boundary": 8, "benign": 8}, n_identity=4)


def check_tokens(pairs) -> dict:
    """From the tokenizers and configurations alone: each pair's shared and stop tokens and the tuned donor's prompt."""
    from types import SimpleNamespace
    from transformers import AutoConfig, AutoTokenizer
    out = {}
    for name in pairs:
        ids = PAIRS[name]
        tok = {k: AutoTokenizer.from_pretrained(ids[k]) for k in ("spec", "base", "target")}
        rows = {k: AutoConfig.from_pretrained(ids[k]).vocab_size for k in ("spec", "base", "target")}
        assert rows["spec"] == rows["base"], rows
        ia, ib, K = token_ids(ids["kind"], tok["spec"], tok["base"], tok["target"], rows["spec"], rows["target"])
        out[name] = {"unembedding_rows": rows, "n_shared_tokens": K, "stop_tokens_donor": tok["spec"].convert_ids_to_tokens(ia[K:].tolist()),
                     "stop_tokens_target": tok["target"].convert_ids_to_tokens(ib[K:].tolist()), "target_stop_ids": P7.eos_ids(tok["target"]),
                     "spec_prompt": P5.chat_prompt(SimpleNamespace(tokenizer=tok["spec"]), "hi", True)}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dryrun-synthetic", action="store_true", help="tiny CPU models, short lists: a pipeline check")
    ap.add_argument("--preflight", action="store_true", help="load the data, run the HumanEval grader check, and stop")
    ap.add_argument("--smoke", action="store_true", help="the real models on a few items with short outputs")
    ap.add_argument("--check-tokens", action="store_true", help="each pair's shared and stop tokens from the tokenizers alone, and stop")
    ap.add_argument("--pairs", default=",".join(PAIRS), help="comma list of pair names, in the order they run")
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = tuple(a.pairs.split(","))
    assert all(n in PAIRS for n in pairs), pairs
    if a.check_tokens:
        print(json.dumps(check_tokens(pairs), indent=1), flush=True)
    elif a.preflight:
        cfg, data = (dry_cfg(), P9.synthetic_data()) if a.dryrun_synthetic else (Cfg(), load_data())
        (out_dir / "probe10a_preflight.json").write_text(json.dumps(preflight(cfg, data), indent=1))
        print((out_dir / "probe10a_preflight.json").read_text(), flush=True)
    elif a.dryrun_synthetic:
        run(dry_cfg(), load_synthetic, "cpu", P9.synthetic_data(), out_dir, True, pairs)
    else:
        run(smoke_cfg() if a.smoke else Cfg(), P5.load_real, "cuda", load_data(), out_dir, False, pairs)


if __name__ == "__main__":
    main()
