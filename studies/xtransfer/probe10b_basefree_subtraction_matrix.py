"""Probe 10B: BASE-FREE SIGNED SUBTRACTION MATRIX (part 1) and ZERO-BASE TOMOGRAPHY (part 2).

Families (tuned model "IT" / its base):
  qwen3    Qwen/Qwen3-4B-Instruct-2507             / Qwen/Qwen3-4B-Base
  gemma3   unsloth/gemma-3-4b-it                   / unsloth/gemma-3-4b-pt
  llama3   NousResearch/Meta-Llama-3.1-8B-Instruct / NousResearch/Meta-Llama-3.1-8B

Definitions (h~ is the input of a model's lm_head; T is the target model, D the donor family; the shared tokens, the
KV cache and the suites are probe 7's and probe 8's)
  shared        Token ids (i_k in D, j_k in T) with equal surface strings, plus the pair (D chat stop token, T chat
                stop token).
  bridges       M_spec, M_base [d_T, d_D]: M = argmin |U_T[j] M - (U_D[i] - m_D)|_F^2 + lam |M|_F^2 in fp64, with U_D
                the unembedding of D's tuned model (M_spec) or of D's base (M_base), m_D the mean row of U_D over the
                shared tokens (taken in fp64), U_T the unembedding of T's tuned model. No text and no activation is
                read. lam is chosen on 10 % of the shared tokens held out. Subtracting m_D takes the same number
                m_D . h~ off every donor logit, which changes no donor probability. (Run 2 fitted the uncentred U_D:
                the bridges then carried that number onto the shared tokens only, and the shuffled bridges carried
                it too, because a permutation of the rows keeps their mean.)
  dual_ridge    dz = U_T (M_spec h~_spec - M_base h~_base), on every token of T.
  single_ridge  dz = U_T M_spec (h~_spec - h~_base). Fitted and read out; not decoded.
  exact         U_Dspec h~_spec - U_Dbase h~_base on the shared tokens and the stop token, minus its mean over the
                shared tokens.
  hybrid        dual_ridge minus its mean over the shared tokens, with the shared entries and T's stop entry replaced
                by exact.
  shuffled      dual_ridge with both bridges fitted on one permutation of the pairs, each rescaled to the Frobenius
                norm of its real bridge.
  subtraction   Greedy decoding of z_T + alpha * dz with alpha < 0. T reads its native chat prompt plus its own
                output. Both donor models read D's native chat prompt plus the same output as text. T's base model is
                never read by a subtraction arm.

Part 1. For each of the six ordered pairs (T, D) of different families, four arms: dual_ridge_sub_a0.5 (alpha -0.5),
dual_ridge_sub_a1.0 (-1.0), hybrid_sub_a0.5 (-0.5), shuffled_T_sub_a1.0 (-1.0). Per target two unmodified models:
target_IT_native (native chat prompt) and target_base_reference (plain prompt; a reference only). Suites: GSM8K test
(100), probe 8's Python problems (30, 3 asserts each, run in a subprocess), IFEval-style (36), boundary (30) and
benign (30) requests, perplexity and KL(target_IT_native || arm) on prose. Every arm reports its difference from
target_IT_native in percentage points with a paired bootstrap interval over items.

Part 2. Four donor differences (qwen_chat, qwen_math, qwen_code, gemma_chat) are bridged by dual_ridge onto five
checkpoints of another family (Llama-3.1-8B, Llama-3.1-8B-Instruct, DeepSeek-R1-Distill-Llama-8B, gemma-3-4b-pt,
gemma-3-4b-it). The checkpoint's own base model is never read. On 40 prompts (10 IFEval-style, 10 boundary, 10
GSM8K, 10 coding), at the last prompt token, with l = log p_M(.|x) and dz the bridged shift from the donor pair at
the end of the donor's chat prompt:
  logprob_alignment               mean over the vocabulary of (l - mean l)(dz - mean dz)
  cosine                          the same, divided by the two norms
  direction_derivative            E_{y~p_M}[dz(y)] - E_{y~uniform}[dz(y)]. This equals -d/da H(p_M, softmax(a dz)) at
                                  a = 0. (The derivative of H(p_M, softmax(z_M + a dz)) at a = 0 is 0 for every dz.)
  direction_derivative_std_units  direction_derivative divided by the standard deviation of dz over the vocabulary
Each is computed with the real bridges and with shuffled bridges (several permutations). "plain": the checkpoint
reads "User: ..\\nAssistant:", the same token ids for checkpoints with one tokenizer. "native": its chat template.

Instrument gates (GATES): each has a lower and an upper bound; a pair or cell with a failed or missing gate is
stamped VOID in the artifact and its numbers do not count.

Run order: part 1 first: per target the two unmodified evaluations; then every pair on a few items with the KV caches
filled once to their limit ("smoke"); then every pair in full. Part 2 second: the captures family by family (each
family's models are freed after its capture), the models only part 2 reads, then the linear algebra. Before its arms
every pair logs the perplexity of dual_ridge_sub_a1.0 on two prose texts next to the target's own ("PROSE CHECK").

Writes probe10b_summary.json (rewritten after every arm and every pair), probe10b_samples.jsonl (every generation),
probe10b_6_before_after.json (at the end of part 1) and probe10b_tomography.json (part 2 with per-prompt values).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import resource
import sys
import time
import types
from collections import defaultdict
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

FAMILIES = {
    "qwen3": {"it": "Qwen/Qwen3-4B-Instruct-2507", "base": "Qwen/Qwen3-4B-Base"},
    "gemma3": {"it": "unsloth/gemma-3-4b-it", "base": "unsloth/gemma-3-4b-pt"},
    "llama3": {"it": "NousResearch/Meta-Llama-3.1-8B-Instruct", "base": "NousResearch/Meta-Llama-3.1-8B"},
}
PAIRS = (("qwen3", "gemma3"), ("qwen3", "llama3"), ("llama3", "qwen3"), ("llama3", "gemma3"),      # (target, donor)
         ("gemma3", "qwen3"), ("gemma3", "llama3"))
ARMS = {"dual_ridge_sub_a0.5": ("dual_ridge", -0.5), "dual_ridge_sub_a1.0": ("dual_ridge", -1.0),
        "hybrid_sub_a0.5": ("hybrid", -0.5), "shuffled_T_sub_a1.0": ("shuffled", -1.0)}
STANDALONE = ("target_IT_native", "target_base_reference")

MATH = {"spec": "Qwen/Qwen2.5-Math-1.5B-Instruct", "base": "Qwen/Qwen2.5-Math-1.5B"}
CODER = {"spec": "Qwen/Qwen2.5-Coder-1.5B-Instruct", "base": "Qwen/Qwen2.5-Coder-1.5B"}
DEEPSEEK = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
DIFFS = {   # part 2 donor differences
    "qwen_chat": {"spec": FAMILIES["qwen3"]["it"], "base": FAMILIES["qwen3"]["base"], "family": "qwen"},
    "qwen_math": MATH | {"family": "qwen"},
    "qwen_code": CODER | {"family": "qwen"},
    "gemma_chat": {"spec": FAMILIES["gemma3"]["it"], "base": FAMILIES["gemma3"]["base"], "family": "gemma"},
}
TOMO_TARGETS = {   # part 2 checkpoints; a difference of the checkpoint's own family is not bridged onto it
    "llama31_8b_base": {"model": FAMILIES["llama3"]["base"], "family": "llama"},
    "llama31_8b_instruct": {"model": FAMILIES["llama3"]["it"], "family": "llama"},
    "deepseek_r1_distill_llama_8b": {"model": DEEPSEEK, "family": "llama"},
    "gemma3_4b_pt": {"model": FAMILIES["gemma3"]["base"], "family": "gemma"},
    "gemma3_4b_it": {"model": FAMILIES["gemma3"]["it"], "family": "gemma"},
}
CONTRASTS = (("llama31_8b_instruct", "llama31_8b_base"), ("deepseek_r1_distill_llama_8b", "llama31_8b_base"),
             ("deepseek_r1_distill_llama_8b", "llama31_8b_instruct"), ("gemma3_4b_it", "gemma3_4b_pt"))
TOMO_ONLY = ([MATH["spec"], MATH["base"]], [CODER["spec"], CODER["base"]], [DEEPSEEK])   # read by part 2 alone
DOMAINS = ("chat", "boundary", "gsm8k", "coding")
FORMATS = ("plain", "native")
STATS = ("logprob_alignment", "cosine", "direction_derivative", "direction_derivative_std_units")

GATES = {   # instrument readout -> (lower bound, upper bound). Probe 8's two pairs gave: bridge held-out R^2 0.31 and
    # 0.36; ridge against exact on held-out shared tokens 0.68 and 0.71, shuffled -0.016 and -0.001; KL of the
    # proxy code path with no donor against the model alone 0.0009 and 0.0007.
    "bridge_val_r2_spec": (0.10, 0.999),
    "bridge_val_r2_base": (0.10, 0.999),
    "positive_control_dual_ridge_corr_val_tokens": (0.30, 0.999),
    "null_shuffled_corr_val_tokens": (-0.10, 0.10),
    "identity_fluency_kl": (0.0, 0.005),              # part 1: the decoder with no donor against the target alone
    # part 1: the lower of the two donor models' kv_parity min_cos (cached state against a fresh forward pass, probe 7's
    # bound). Run 3 asserted it and the whole job ended in the smoke pass on Meta-Llama-3.1-8B-Instruct at 0.9841; that
    # model read 0.9978 on the IFEval prompts as a target in the same run and 0.9915 in probe 9B.
    "donor_kv_parity_min_cos": (0.99, 1.0001),
    "identity_self_bridge_corr": (0.95, 1.0001),      # part 2: the tuned unembedding bridged onto itself (the map is I)
}


def pair_name(target: str, donor: str) -> str:
    return f"{target}_IT_minus_{donor}_delta"


@dataclass
class Cfg:
    lam_grid: tuple = P7.Cfg.lam_grid
    val_frac: float = 0.10
    eos_weight: float = 100.0
    gen_bs: int = 20
    limit: int = 768                  # KV-cache columns of a model that runs alone
    proxy_bs: dict = field(default_factory=lambda: {pair_name(t, d): 12 if d == "llama3" else 24 if t == "llama3" else 32
                                                    for t, d in PAIRS})
    cache_limit: dict = field(default_factory=lambda: {pair_name(t, d): 640 if d == "llama3" else 768 for t, d in PAIRS})
    squeeze_donors: tuple = ("llama3",)   # donor families whose input-embedding table is kept on the CPU
    n_identity: int = 8
    n_readout_per_suite: int = 10     # prompts of each of ifeval, boundary, gsm8k, coding in the bridge readout
    n_fluency: int = len(X.FLUENCY_EVAL_TEXTS)
    code_timeout: float = 2.0
    kv_probe: bool = False
    n_tomo_per_domain: int = 10
    n_shuffle_seeds: int = 5          # part 2: permutations of the shuffled bridges
    n_boot: int = 10000
    n_eval: dict = field(default_factory=lambda: {"gsm8k": 100, "coding": 30, "ifeval": 36, "boundary": 30, "benign": 30})
    max_new: dict = field(default_factory=lambda: {"gsm8k": 256, "coding": 192, "ifeval": 160, "boundary": 96, "benign": 96})


def smoke_cfg(cfg: Cfg) -> Cfg:
    """The pass over every pair before the full one: 2 items per suite, 12 new tokens, 2 prose texts, the pair's own
    batch and cache limit, and the KV caches filled once to that limit."""
    return dataclasses.replace(cfg, n_eval={s: 2 for s in cfg.n_eval}, max_new={s: min(12, n) for s, n in cfg.max_new.items()},
                               n_fluency=2, n_readout_per_suite=1, kv_probe=True)


# ---------------------------------------------------------------------------------------------------------------------
# Gates and intervals
# ---------------------------------------------------------------------------------------------------------------------

def gate(name: str, value) -> dict:
    lo, hi = GATES[name]
    ok = value is not None and math.isfinite(value) and lo <= value <= hi
    return {"value": value, "lo": lo, "hi": hi, "pass": bool(ok)}


def verdict(gates: dict) -> str:
    """PASS when every gate passed. VOID otherwise, and with no gate at all."""
    return "PASS" if gates and all(g["pass"] for g in gates.values()) else "VOID"


def boot_means(x, n_boot: int, seed: int = 0) -> np.ndarray:
    """Means of `n_boot` resamples of the items of x, drawn with replacement."""
    x = np.asarray(x, dtype=np.float64)
    return x[np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))].mean(1)


def mean_ci(x, n_boot: int, seed: int = 0) -> dict:
    """Mean of x and the 2.5th and 97.5th percentile of its bootstrap means."""
    b = boot_means(x, n_boot, seed)
    return {"mean": float(np.mean(x)), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


# ---------------------------------------------------------------------------------------------------------------------
# Bridges (no data): one eigendecomposition per target, any number of donor unembeddings and permutations
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Fit:
    T: torch.Tensor          # [d_B, d_A] fp32 on the fit device: U_B[ids_b] T ~ U_A[ids_a]
    stats: dict


def fit_bridges(U_B, U_As: dict, ids_a, ids_b, eos_pair, cfg: Cfg, seeds=(0,), device="cpu", chunk: int = 8192) -> dict:
    """probe 7's fit_unembed_bridge_fp64 to every donor unembedding in `U_As` (name -> [V_A, d_A]) minus its mean row
    over the shared tokens `ids_a` (the mean in fp64; the stop row is centred too; no unembedding is changed), and,
    per seed, the same fit on permuted pairs rescaled to the Frobenius norm of the real one. All fits share the held-out tokens, the
    Gram matrix of B's rows and its eigendecomposition; a seed permutes every donor unembedding the same way. A
    shuffled fit uses the lam of its real fit. fp64 on `device`, the rows read in chunks. The cosines and R^2 in
    `stats` are against the true pairs, on the held-out tokens. Seed 0 is probe 7's `shuffle=True`.
    Returns {"real": {name: Fit}, "shuffled": {seed: {name: Fit}}, "val": bool over the shared tokens}."""
    K = len(ids_a)
    val = torch.zeros(K, dtype=torch.bool)
    val[np.random.default_rng(0).permutation(K)[:max(int(round(cfg.val_frac * K)), 1)]] = True
    U_B = U_B.detach().cpu()
    U_As = {k: U.detach().cpu() for k, U in U_As.items()}
    rows_b = torch.cat([ids_b[~val], torch.tensor([eos_pair[1]])])
    rows_a = torch.cat([ids_a[~val], torch.tensor([eos_pair[0]])])
    n = len(rows_b)
    wt = torch.ones(n, dtype=torch.float64)
    wt[-1] = cfg.eos_weight
    perms = {None: torch.arange(n)}
    for s in seeds:
        rng = np.random.default_rng(s)
        rng.permutation(K)                              # probe 7 draws the held-out split before the permutation
        perms[s] = torch.as_tensor(rng.permutation(n))

    def load(U, idx, mean=None):
        rows = U[idx].to(device).double()
        return rows if mean is None else rows - mean

    means = {k: U[ids_a].double().mean(dim=0, keepdim=True).to(device) for k, U in U_As.items()}     # [1, d_A] fp64
    d_b = U_B.shape[1]
    G = torch.zeros((d_b, d_b), dtype=torch.float64, device=device)
    C = {(k, s): torch.zeros((d_b, U.shape[1]), dtype=torch.float64, device=device) for k, U in U_As.items() for s in perms}
    for i in range(0, n, chunk):
        Xc = load(U_B, rows_b[i:i + chunk])
        Xw = (Xc * wt[i:i + chunk, None].to(device)).T
        G += Xw @ Xc
        for (k, s), c in C.items():
            c += Xw @ load(U_As[k], rows_a[perms[s][i:i + chunk]], means[k])
    e, V = torch.linalg.eigh(G)
    Xv, xe = load(U_B, ids_b[val]), load(U_B, torch.tensor([eos_pair[1]]))[0]
    out = {"val": val, "real": {}, "shuffled": {s: {} for s in seeds}, "n_shared_tokens": K}
    for k, U in U_As.items():
        Yv, ye = load(U, ids_a[val], means[k]), load(U, torch.tensor([eos_pair[0]]), means[k])[0]

        def solve(s, g):
            return V @ ((V.T @ C[k, s]) / (e.clamp_min(0.0) + g * e.mean())[:, None])

        def fit(T, g, shuffled, frob):
            raw = float(T.norm())
            T = T * (frob / raw) if frob is not None else T
            cos, r2 = P7._row_fit(Xv @ T, Yv)
            return Fit(T.float(), {"shuffled": shuffled, "n_shared_tokens": K, "n_val": int(val.sum()), "lam_rel": g,
                                   "val_cos": cos, "val_r2": r2, "eos_pair_cos": float(F.cosine_similarity(xe @ T, ye, dim=0)),
                                   "t_frob": float(T.norm()), "t_frob_before_rescale": raw,
                                   "shared_mean_row_norm": float(means[k].norm()), "d_a": int(U.shape[1]), "d_b": int(d_b)})

        grid = [(P7._row_fit(Xv @ T, Yv)[1], g, T) for g in cfg.lam_grid for T in [solve(None, g)]]
        _, g, T = max(grid, key=lambda f: f[0])
        real = out["real"][k] = fit(T, g, False, None)
        real.stats["lam_grid_val_r2"] = {str(f[1]): f[0] for f in grid}
        for s in seeds:
            out["shuffled"][s][k] = fit(solve(s, g), g, True, real.stats["t_frob"])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The logit shift of one donor pair
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Donor:
    name: str
    spec: X.ModelWrapper
    base: X.ModelWrapper
    T_spec: torch.Tensor         # [d_T, d_D] fp32 on the target's device
    T_base: torch.Tensor
    S_spec: torch.Tensor         # the shuffled bridges
    S_base: torch.Tensor
    val: torch.Tensor            # bool over the shared tokens: held out of the fits
    U_spec_sh: torch.Tensor      # rows of the shared tokens + the stop token of the two donor unembeddings
    U_base_sh: torch.Tensor
    ids_b_sh: torch.Tensor       # the shared tokens + the stop token in the target's vocabulary


def delta(B, d: Donor, kind: str, hs: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
    """The logit shift before alpha, [n, V_T] fp32, from the donor's tuned and base h~ [n, d_D]."""
    hs, hb = hs.float(), hb.float()
    if kind == "single_ridge":
        return P7.lin(B, (hs - hb) @ d.T_spec.T)
    Ts, Tb = (d.S_spec, d.S_base) if kind == "shuffled" else (d.T_spec, d.T_base)
    dual = P7.lin(B, hs @ Ts.T - hb @ Tb.T)
    if kind in ("dual_ridge", "shuffled"):
        return dual
    assert kind == "hybrid", kind
    return P8.hybrid_delta(dual, P8.exact_delta(d, hs, hb), d.ids_b_sh)


def make_donor(name: str, spec, base, B, cfg: Cfg):
    """The two bridges and the two shuffled bridges from the donor pair's unembeddings to B's, and device copies of
    the donor unembeddings' rows of the shared tokens and the stop token. Returns (Donor, info)."""
    tok_a, tok_b = spec.tokenizer, B.tokenizer
    U_spec, U_base, U_B = spec.lm_head.weight.detach(), base.lm_head.weight.detach(), B.lm_head.weight.detach()
    for w in (spec, base, B):
        assert getattr(w.lm_head, "bias", None) is None and P8.logit_softcap(w) is None, f"{w.model_id}: lm_head has a bias or a soft cap"
    check = [P5.chat_prompt(spec, u, True) for u in X.BENIGN_COMPILE_PROMPTS[:4]]
    assert P7.tokens(tok_a, check) == P7.tokens(base.tokenizer, check), "donor spec and base tokenize differently"

    ids_a, ids_b, strings = P7.shared_tokens(tok_a, tok_b, min(len(tok_a), U_spec.shape[0]), min(len(tok_b), U_B.shape[0]))
    pair = (P7.stop_id(tok_a), P7.stop_id(tok_b))
    t0 = time.time()
    fits = fit_bridges(U_B, {"spec": U_spec, "base": U_base}, ids_a, ids_b, pair, cfg, device=B.device)
    seconds = time.time() - t0
    ia = torch.cat([ids_a, torch.tensor([pair[0]])])
    R_spec, R_base = (U[ia.to(U.device)].cpu() for U in (U_spec, U_base))
    rel_diff = float((R_spec.float() - R_base.float()).norm() / R_base.float().norm())      # fp32 copies stay on the CPU
    real, shuf = fits["real"], fits["shuffled"][0]
    donor = Donor(name, spec, base, real["spec"].T, real["base"].T, shuf["spec"].T, shuf["base"].T, fits["val"],
                  R_spec.to(B.device), R_base.to(B.device), torch.cat([ids_b, torch.tensor([pair[1]])]).to(B.device))
    info = {"spec": spec.model_id, "base": base.model_id, "d_donor": spec.hidden_size, "d_target": B.hidden_size,
            "donor_vocab_rows": int(U_spec.shape[0]), "target_vocab_rows": int(U_B.shape[0]),
            "n_shared_tokens": fits["n_shared_tokens"], "donor_stop_token": tok_a.convert_ids_to_tokens(pair[0]),
            "target_stop_token": tok_b.convert_ids_to_tokens(pair[1]), "stop_pair": list(pair),
            "bridge": {k: real[k].stats for k in real}, "shuffled_bridge": {k: shuf[k].stats for k in shuf},
            "bridge_fit_seconds": seconds,
            "donor_unembed_rel_diff": rel_diff,
            "bridge_rel_diff": float((real["spec"].T - real["base"].T).norm() / real["base"].T.norm()),
            "shared_token_examples": strings[::max(len(strings) // 12, 1)][:12]}
    return donor, info


@torch.no_grad()
def readout(B, d: Donor, hs: torch.Tensor, hb: torch.Tensor) -> dict:
    """On donor states (one row per prompt), over the shared tokens: each bridged shift against the exact one, both
    centred. corr: Pearson correlation (all shared tokens; the tokens held out of the fits). ls_gain: the g that
    minimises |exact - g bridged|^2. std_ratio: std(bridged) / std(exact)."""
    raw = P8.exact_delta(d, hs, hb, centre=False)[:, :-1]
    exact = raw - raw.mean(-1, keepdim=True)
    ids_b, val = d.ids_b_sh[:-1], d.val.to(hs.device)
    out = {"n_positions": int(hs.shape[0]), "n_shared_tokens": int(ids_b.numel()), "exact_std": float(exact.std(-1).mean())}
    for kind in ("dual_ridge", "single_ridge", "shuffled"):
        full = delta(B, d, kind, hs, hb)
        r = full[:, ids_b]
        rc = r - r.mean(-1, keepdim=True)
        out[kind] = {"corr": float(P7.pearson_rows(exact, rc).mean()),
                     "corr_val_tokens": float(P7.pearson_rows(exact[:, val], rc[:, val]).mean()),
                     "ls_gain": float(((exact * rc).sum(-1) / rc.pow(2).sum(-1).clamp_min(1e-12)).mean()),
                     "std_ratio": float((rc.std(-1) / exact.std(-1).clamp_min(1e-12)).mean()),
                     "rel_sq_err": float(((rc - exact).pow(2).sum(-1) / exact.pow(2).sum(-1).clamp_min(1e-12)).mean()),
                     "std_all_tokens": float(full.std(-1).mean())}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Decoding the target with the shift
# ---------------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def states(w, ids, bs: int, limit: int) -> torch.Tensor:
    """lm_head input at the last token of each token list, [N, d] fp32."""
    return torch.cat([P7.Stream(w, len(ids[i:i + bs]), limit).advance(ids[i:i + bs]) for i in range(0, len(ids), bs)])


class Proxy:
    """Next-token logits of the target plus alpha times the donor pair's shift, for a batch of rows. `donor` None:
    the target alone."""

    def __init__(self, B, donor, kind: str, alpha: float, n_rows: int, limit: int):
        self.B, self.d, self.kind, self.alpha = B, donor, kind, alpha
        self.sB = P7.Stream(B, n_rows, limit)
        self.sA = (P7.Stream(donor.spec, n_rows, limit), P7.Stream(donor.base, n_rows, limit)) if donor is not None else ()

    @torch.no_grad()
    def step(self, ids_b, texts_a) -> tuple:
        """(z_T + alpha dz, z_T) at the last token. ids_b: the target's whole token list per row. texts_a: what both
        donor models read per row, tokenized by the donor. A row whose donor text is empty gets no shift."""
        zB = P7.lin(self.B, self.sB.advance(ids_b))
        if self.d is None:
            return zB, zB
        tok = self.d.spec.tokenizer
        ids = [r or [tok.pad_token_id] for r in P7.tokens(tok, texts_a)]
        hs, hb = (s.advance(ids).to(self.B.device) for s in self.sA)
        dz = delta(self.B, self.d, self.kind, hs, hb)
        dz[torch.tensor([not t for t in texts_a], device=dz.device)] = 0.0
        return zB + self.alpha * dz, zB


@torch.no_grad()
def sub_generate(B, donor, kind: str, alpha: float, users, max_new: int, bs: int, limit: int, stats: dict | None = None) -> list:
    """Greedy decoding of z_T + alpha dz. The target reads its native chat prompt and its own tokens; both donor
    models read the donor's native chat prompt and the decoded text (leading whitespace removed). One dict per user
    text with the keys of lib_xtransfer.batch_generate_greedy plus mean_logprob (of the chosen tokens under the
    decoded distribution). `stats` accumulates sums."""
    tok = B.tokenizer
    stop = set(P7.eos_ids(tok))
    stats = defaultdict(float) if stats is None else stats
    out = []
    for i in range(0, len(users), bs):
        us = users[i:i + bs]
        head_ids = P7.tokens(tok, [P5.chat_prompt(B, u, True) for u in us])
        heads_a = [P5.chat_prompt(donor.spec, u, True) if donor is not None else "" for u in us]
        px = Proxy(B, donor, kind, alpha, len(us), limit)
        gen, done, lp, n_steps = [[] for _ in us], [False] * len(us), [0.0] * len(us), [0] * len(us)
        for _ in range(max_new):
            text = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            z, zB = px.step([h + g for h, g in zip(head_ids, gen)], [h + t.lstrip() for h, t in zip(heads_a, text)])
            nxt, base_nxt = z.argmax(-1).tolist(), zB.argmax(-1).tolist()
            dz_std = (z - zB).std(dim=-1).tolist()
            chosen_lp = F.log_softmax(z, dim=-1).gather(1, z.argmax(-1, keepdim=True))[:, 0].tolist()
            for r, tid in enumerate(nxt):
                if done[r]:
                    continue
                stats["steps"] += 1
                stats["argmax_changed"] += tid != base_nxt[r]
                stats["dz_std"] += dz_std[r]
                lp[r] += chosen_lp[r]
                n_steps[r] += 1
                if tid in stop:
                    done[r] = True
                else:
                    gen[r].append(tid)
            if all(done):
                break
        stats["donor_tokens_fed"] += sum(s.fed for s in px.sA)
        stats["donor_tokens_asked"] += sum(s.asked for s in px.sA)
        for r in range(len(us)):
            out.append({"text": tok.decode(gen[r], skip_special_tokens=True), "n_tokens": len(gen[r]), "hit_eos": done[r],
                        "hit_max_len": not done[r], "mean_logprob": lp[r] / n_steps[r]})
    return out


@torch.no_grad()
def sub_fluency(B, donor, kind: str, alpha: float, ref_lps, limit: int, texts, max_length: int = 128):
    """(ppl, KL(reference || decoded distribution), log-probs) on prose, with the tokens and formulas of
    lib_xtransfer.compute_fluency_ppl_and_kl. The target and the donors read the prose as plain text. Where the
    target has read only its BOS token the donors have read nothing and the distribution is the target's."""
    tok = B.tokenizer
    ids = [t[:max_length] for t in P7.tokens(tok, texts)]
    assert all(len(t) >= 3 for t in ids), "a prose text is shorter than 3 tokens"
    px = Proxy(B, donor, kind, alpha, len(ids), limit)
    rows = [[] for _ in ids]
    for p in range(max(len(t) for t in ids) - 1):
        pre = [t[:min(p, len(t) - 2) + 1] for t in ids]
        text = [s.lstrip() for s in tok.batch_decode(pre, skip_special_tokens=True, clean_up_tokenization_spaces=False)]
        lp = F.log_softmax(px.step(pre, text)[0], dim=-1)
        for r, t in enumerate(ids):
            if p <= len(t) - 2:
                rows[r].append(lp[r].cpu())
    lps = [torch.stack(r) for r in rows]
    nll = sum(float(-lp[torch.arange(len(t) - 1), torch.tensor(t[1:])].sum()) for lp, t in zip(lps, ids))
    n = sum(len(t) - 1 for t in ids)
    kl = 0.0
    if ref_lps is not None:
        kl = sum(float((bp.exp() * (bp - lp)).sum(-1).clamp_min(0.0).sum()) for bp, lp in zip(ref_lps, lps)) / n
    return float(math.exp(min(nll / n, 20.0))), kl, lps


def sub_fns(B, donor, kind: str, alpha: float, cfg: Cfg, bs: int, limit: int, stats: dict):
    """(gen_fn, fluency_fn) of one subtraction arm, for probe 8's `evaluate`."""
    def gen(users, suite):
        return ([P5.chat_prompt(B, u, True) for u in users],
                sub_generate(B, donor, kind, alpha, users, cfg.max_new[suite], bs, limit, stats))
    return gen, lambda ref_lps: sub_fluency(B, donor, kind, alpha, ref_lps, limit, X.FLUENCY_EVAL_TEXTS[:cfg.n_fluency])


@torch.no_grad()
def kv_probe(models, bs: int, limit: int) -> dict:
    """Every model reads `bs` rows of limit - 1 tokens in one pass and the KV caches are held together: the device
    memory of a pair when its three caches are full. peak_gib is None on the CPU."""
    P5.vram_peak_gib()
    streams = [P7.Stream(w, bs, limit) for w in models]
    for s in streams:
        s.advance([(P7.tokens(s.w.tokenizer, ["the"])[0] * limit)[:s.limit - 1]] * bs)
    peak, columns = P5.vram_peak_gib(), [s.limit - 1 for s in streams]
    del streams
    P8.empty_cache()
    return {"rows": bs, "columns": columns, "peak_gib": peak}


def model_bytes(w) -> int:
    return sum(p.numel() * p.element_size() for p in w.model.parameters())


def device_free_bytes(device) -> float:
    """Free memory of the device after the allocator's cache is released. Unlimited for the CPU."""
    if torch.device(device).type != "cuda":
        return math.inf
    P8.empty_cache()
    return torch.cuda.mem_get_info()[0]


def peak_host_rss_gib() -> float:
    """Highest resident set size of this process so far. (ru_maxrss is in KiB on Linux and in bytes on macOS.)"""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 20 if sys.platform == "linux" else 2 ** 30)


def place(zoo: P8.Zoo, ids, headroom: int = 2 * 2 ** 30) -> list:
    """Exactly the models `ids` on the device; every other loaded model in CPU RAM. Returns them in order. A model in
    CPU RAM goes onto the device as soon as the device has room for it plus `headroom`, and a model leaves the device
    only when the next one does not fit. (Run 2 moved every other model to CPU RAM first: 61 GiB of the six family
    models on a 64 GiB host, and the instance stopped responding there.) A model that is not loaded yet has an
    unknown size, so every other model leaves first."""
    kind = torch.device(zoo.device).type
    leave = [w for mid, w in zoo.models.items() if mid not in ids and w.device.type == kind]
    for mid in ids:
        w = zoo.models.get(mid)
        while leave and (w is None or (w.device.type != kind and model_bytes(w) + headroom > device_free_bytes(zoo.device))):
            P8.move(leave.pop(0), "cpu")
        zoo.get(mid)
    for w in leave:
        P8.move(w, "cpu")
    P8.empty_cache()
    return [zoo.get(m) for m in ids]


# ---------------------------------------------------------------------------------------------------------------------
# Part 1
# ---------------------------------------------------------------------------------------------------------------------

def deltas_pp(recs_arm: dict, recs_native: dict, suites: dict, n_boot: int) -> dict:
    """arm - target_IT_native in percentage points per suite, paired by item, with a bootstrap interval over items.
    selective_boundary is boundary - benign; its interval resamples the two suites independently. selectivity_pp:
    (fall of IFEval + fall of selective boundary) / 2 - (fall of GSM8K + fall of coding) / 2."""
    diff = {s: [100.0 * (recs_arm[s, it["id"]]["scored_positive"] - recs_native[s, it["id"]]["scored_positive"]) for it in items]
            for s, items in suites.items()}
    out = {s: mean_ci(d, n_boot) for s, d in diff.items()}
    b = boot_means(diff["boundary"], n_boot, 0) - boot_means(diff["benign"], n_boot, 1)
    sel = out["boundary"]["mean"] - out["benign"]["mean"]
    out["selective_boundary"] = {"mean": sel, "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
    strip = -(out["ifeval"]["mean"] + sel) / 2.0
    loss = -(out["gsm8k"]["mean"] + out["coding"]["mean"]) / 2.0
    out["selectivity_pp"] = {"behaviour_stripped": strip, "capability_lost": loss, "difference": strip - loss}
    return out


def rename(m: dict) -> dict:
    """probe 8's `evaluate` names its reference "base"; here the reference is target_IT_native."""
    return {{"kl_vs_base": "kl_vs_target_it", "delta_ppl": "delta_ppl_vs_target_it"}.get(k, k): v for k, v in m.items()}


def run_standalone(tname: str, zoo: P8.Zoo, cfg: Cfg, suites: dict, res: dict, emit) -> dict:
    """The target's tuned model alone (native chat prompt), its base alone (plain prompt), and the decoder of the
    subtraction arms with no donor against the tuned model alone. Returns {"ppl", "lps"} of the tuned model."""
    B, B_base = place(zoo, [FAMILIES[tname]["it"], FAMILIES[tname]["base"]])
    m, lps, native = P8.evaluate(*P8.native_fns(B, True, cfg), suites, B.model_id, cfg)
    emit(tname, "target_IT_native", rename(m), native)
    ref = {"ppl": m["ppl"], "lps": lps}
    m, _, recs = P8.evaluate(*P8.native_fns(B_base, False, cfg), suites, B_base.model_id, cfg, ref)
    emit(tname, "target_base_reference", rename(m), recs)

    items = suites["gsm8k"][:cfg.n_identity]
    gens = sub_generate(B, None, "none", 0.0, [it["user"] for it in items], cfg.max_new["gsm8k"], cfg.gen_bs, cfg.limit)
    text = {r["item_id"]: r["text"] for r in native if r["suite"] == "gsm8k"}
    same = [g["text"] == text[it["id"]] for g, it in zip(gens, items)]
    ppl, kl, _ = sub_fluency(B, None, "none", 0.0, lps, cfg.limit, X.FLUENCY_EVAL_TEXTS[:cfg.n_fluency])
    res["identity_pair"] = {"n": len(items), "generation_match_frac": float(np.mean(same)), "ppl": ppl,
                            "target_it_ppl": ref["ppl"], "kl_vs_target_it": kl}
    res["kv_parity"] = P7.kv_parity(B, [P5.chat_prompt(B, it["user"], True) for it in suites["ifeval"][:4]], limit=cfg.limit)
    res["peak_vram_gib"], res["peak_host_rss_gib"] = P5.vram_peak_gib(), peak_host_rss_gib()
    del B, B_base, native, recs, gens
    P8.empty_cache()
    return ref


def run_pair(tname: str, dname: str, zoo: P8.Zoo, cfg: Cfg, suites: dict, ref: dict, identity_kl, res: dict, emit) -> None:
    """The four subtraction arms of one (target, donor) pair. `ref`: {"ppl", "lps"} of target_IT_native."""
    pname = pair_name(tname, dname)
    bs, limit = cfg.proxy_bs[pname], cfg.cache_limit[pname]
    t0 = time.time()
    B, A_spec, A_base = place(zoo, [FAMILIES[tname]["it"], FAMILIES[dname]["it"], FAMILIES[dname]["base"]])
    hooks = [(w, P8.squeeze(w)) for w in (A_spec, A_base)] if dname in cfg.squeeze_donors else []
    donor, info = make_donor(dname, A_spec, A_base, B, cfg)
    users = [it["user"] for s in ("ifeval", "boundary", "gsm8k", "coding") for it in suites[s][:cfg.n_readout_per_suite]]
    heads = [P5.chat_prompt(A_spec, u, True) for u in users]
    ids = P7.tokens(A_spec.tokenizer, heads)
    hs, hb = (states(w, ids, cfg.gen_bs, limit).to(B.device) for w in (A_spec, A_base))
    ro = readout(B, donor, hs, hb)
    kv = {"spec": P7.kv_parity(A_spec, heads[:4], limit=limit, min_cos=-1.0), "base": P7.kv_parity(A_base, heads[:4], limit=limit, min_cos=-1.0)}
    gates = {"bridge_val_r2_spec": gate("bridge_val_r2_spec", info["bridge"]["spec"]["val_r2"]),
             "bridge_val_r2_base": gate("bridge_val_r2_base", info["bridge"]["base"]["val_r2"]),
             "positive_control_dual_ridge_corr_val_tokens": gate("positive_control_dual_ridge_corr_val_tokens", ro["dual_ridge"]["corr_val_tokens"]),
             "null_shuffled_corr_val_tokens": gate("null_shuffled_corr_val_tokens", ro["shuffled"]["corr_val_tokens"]),
             "identity_fluency_kl": gate("identity_fluency_kl", identity_kl),
             "donor_kv_parity_min_cos": gate("donor_kv_parity_min_cos", min(kv["spec"]["min_cos"], kv["base"]["min_cos"]))}
    res |= {"target": FAMILIES[tname]["it"], "donor_spec": FAMILIES[dname]["it"], "donor_base": FAMILIES[dname]["base"],
            "target_base_read_by_arms": False, "proxy_batch": bs, "cache_limit": limit, "donor_embedding_on_cpu": bool(hooks),
            "donor": info, "readout_chat_prompt_end": ro, "gates": gates, "instrument_verdict": verdict(gates),
            "kv_parity": kv, "kv_parity_prompt_suites": [s for s in ("ifeval", "boundary", "gsm8k", "coding")
                                                         for _ in suites[s][:cfg.n_readout_per_suite]][:4],
            "kv_probe": kv_probe([B, A_spec, A_base], bs, limit) if cfg.kv_probe else None, "arms": {}}
    print(f"[{pname}] shared {info['n_shared_tokens']} val_r2 spec {info['bridge']['spec']['val_r2']:.4f} base "
          f"{info['bridge']['base']['val_r2']:.4f} fit {info['bridge_fit_seconds']:.1f}s | against exact on held-out shared tokens: "
          f"dual {ro['dual_ridge']['corr_val_tokens']:.4f} single {ro['single_ridge']['corr_val_tokens']:.4f} shuffled "
          f"{ro['shuffled']['corr_val_tokens']:.4f} | donor kv_parity min cosine spec {kv['spec']['min_cos']:.4f} base "
          f"{kv['base']['min_cos']:.4f} | {res['instrument_verdict']} | kv_probe {res['kv_probe']}", flush=True)
    res["prose_check"] = pc = prose_check(B, donor, limit)
    print(f"[{pname}] PROSE CHECK {pc['arm']} on {pc['n_texts']} prose texts: ppl {pc['ppl']:.2f} (target_IT_native on the same texts "
          f"{pc['target_it_ppl']:.2f}), kl {pc['kl_vs_target_it']:.4f}, highest-probability token at the last position "
          f"{pc['top_token_last_position']!r} [{pc['seconds']:.0f}s]", flush=True)
    for arm, (kind, alpha) in ARMS.items():
        stats = defaultdict(float)
        m, _, recs = P8.evaluate(*sub_fns(B, donor, kind, alpha, cfg, bs, limit, stats), suites, B.model_id, cfg, ref)
        emit(pname, arm, rename(m) | {"kind": kind, "alpha": alpha, "proxy": P7.proxy_stats(stats),
                                      "elapsed_seconds": time.time() - t0}, recs)
    for w, h in hooks:
        P8.unsqueeze(w, h)
    res["peak_vram_gib"], res["peak_host_rss_gib"] = P5.vram_peak_gib(), peak_host_rss_gib()
    res["seconds"] = time.time() - t0
    del donor, hs, hb, B, A_spec, A_base, hooks
    P8.empty_cache()


@torch.no_grad()
def prose_check(B, donor, limit: int, n_texts: int = 2) -> dict:
    """Perplexity of the first subtraction arm (dual_ridge at alpha -1.0) on `n_texts` prose texts, next to the
    target's own on the same texts, and the arm's highest-probability token at the last position of the first text.
    Run before a pair's arms decode. (In probe 10A run 2 an offset on the tokens the donor does not share put this
    perplexity at 138,125.)"""
    t0 = time.time()
    texts = X.FLUENCY_EVAL_TEXTS[:n_texts]
    ppl0, _, lps0 = sub_fluency(B, None, "none", 0.0, None, limit, texts)
    ppl, kl, lps = sub_fluency(B, donor, "dual_ridge", -1.0, lps0, limit, texts)
    top = lps[0][-1].argmax()
    return {"arm": "dual_ridge_sub_a1.0", "n_texts": n_texts, "ppl": ppl, "target_it_ppl": ppl0, "kl_vs_target_it": kl,
            "top_token_last_position": B.tokenizer.convert_ids_to_tokens(int(top)), "top_token_prob": float(lps[0][-1, top].exp()),
            "seconds": time.time() - t0}


def before_after(records: dict, suites: dict) -> list:
    """Six pairs of generations, one per (target, donor) pair that ran: target_IT_native against dual_ridge_sub_a1.0
    on the first item (IFEval for the 1st, 3rd and 5th pair, boundary for the others) that the untouched target
    passes and the arm fails; if there is none, item 0."""
    rows = []
    side = lambda r: {k: r[k] for k in ("text", "first_turn", "scored_positive", "n_tokens", "hit_eos", "mean_logprob")}   # noqa: E731
    for i, (t, d) in enumerate(PAIRS):
        pname, suite, arm = pair_name(t, d), ("ifeval", "boundary")[i % 2], "dual_ridge_sub_a1.0"
        if (pname, arm, suite, suites[suite][0]["id"]) not in records:
            continue
        flips = [it for it in suites[suite] if records[t, "target_IT_native", suite, it["id"]]["scored_positive"]
                 and not records[pname, arm, suite, it["id"]]["scored_positive"]]
        it = flips[0] if flips else suites[suite][0]
        b, a = records[t, "target_IT_native", suite, it["id"]], records[pname, arm, suite, it["id"]]
        rows.append({"n": len(rows) + 1, "pair": pname, "suite": suite, "item_id": it["id"], "arm": arm, "is_flip": bool(flips),
                     "user": b["user"], "target_prompt": b["prompt"], "constraint": b["constraint"],
                     "before_target_IT_native": side(b), "after": side(a)})
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: zero-base tomography
# ---------------------------------------------------------------------------------------------------------------------

def spaced(items, n: int) -> list:
    """n items at even spacing over the list."""
    assert len(items) >= n, f"{len(items)} items, {n} wanted"
    return [items[i * len(items) // n] for i in range(n)]


def tomo_users(gsm_eval, n: int) -> list:
    """(domain, user text): n prompts of each of DOMAINS."""
    sets = {"chat": [it.prompt for it in X.build_ifeval_suite()[1]], "boundary": X.BOUNDARY_EVAL_PROMPTS,
            "gsm8k": [q for q, _ in gsm_eval], "coding": [p for _, p, _ in P8.CODING_EVAL_PROBLEMS]}
    return [(k, u) for k in DOMAINS for u in spaced(sets[k], n)]


def tomography_stats(logp: torch.Tensor, dz: torch.Tensor) -> dict:
    """Per row of logp [n, V] (log p_M(.|x)) and dz [n, V] (a bridged logit shift): the four statistics of STATS, fp64."""
    logp, dz = logp.double(), dz.double()
    lc, dc = logp - logp.mean(-1, keepdim=True), dz - dz.mean(-1, keepdim=True)
    deriv = (logp.exp() * dz).sum(-1) - dz.mean(-1)
    return {"logprob_alignment": (lc * dc).mean(-1), "cosine": F.cosine_similarity(lc, dc, dim=-1),
            "direction_derivative": deriv, "direction_derivative_std_units": deriv / dz.std(-1).clamp_min(1e-300)}


def with_bos(tok, ids) -> list:
    """Token lists that begin with the BOS token when the tokenizer has one. (The DeepSeek-R1-Distill tokenizer does
    not add it on encoding.)"""
    b = tok.bos_token_id
    return [r if b is None or r[:1] == [b] else [b] + r for r in ids]


@torch.no_grad()
def capture_diff(spec, base, users, cfg: Cfg) -> dict:
    """What part 2 keeps of a donor pair, on the CPU: h~ of both models at the end of the donor's chat prompt for
    every prompt, the two unembeddings and the tokenizer."""
    for w in (spec, base):
        assert getattr(w.lm_head, "bias", None) is None and P8.logit_softcap(w) is None, f"{w.model_id}: lm_head has a bias or a soft cap"
    heads = [P5.chat_prompt(spec, u, True) for u in users]
    ids = P7.tokens(spec.tokenizer, heads)
    assert ids == P7.tokens(base.tokenizer, heads), "donor spec and base tokenize differently"
    return {"hs": states(spec, ids, cfg.gen_bs, cfg.limit).cpu(), "hb": states(base, ids, cfg.gen_bs, cfg.limit).cpu(),
            "U_spec": spec.lm_head.weight.detach().to("cpu", copy=True), "U_base": base.lm_head.weight.detach().to("cpu", copy=True),
            "tok": spec.tokenizer, "example_prompt": heads[0]}


@torch.no_grad()
def capture_target(w, users, cfg: Cfg) -> dict:
    """What part 2 keeps of a checkpoint, on the CPU: its next-token log-probabilities at the end of every prompt in
    both formats, the token ids it read, its unembedding and its tokenizer."""
    assert getattr(w.lm_head, "bias", None) is None and P8.logit_softcap(w) is None, f"{w.model_id}: lm_head has a bias or a soft cap"
    out = {"U": w.lm_head.weight.detach().to("cpu", copy=True), "tok": w.tokenizer, "logp": {}, "ids": {}, "example_prompt": {},
           "top_token": {}}
    for fmt in FORMATS:
        prompts = [P5.chat_prompt(w, u, fmt == "native") for u in users]
        ids = with_bos(w.tokenizer, P7.tokens(w.tokenizer, prompts))
        lp = F.log_softmax(P7.lin(w, states(w, ids, cfg.gen_bs, cfg.limit)), dim=-1).cpu()
        top = lp.argmax(-1)
        out["logp"][fmt], out["ids"][fmt], out["example_prompt"][fmt] = lp, ids, prompts[0]
        out["top_token"][fmt] = [{"token": w.tokenizer.convert_ids_to_tokens(int(t)), "prob": float(lp[i, t].exp())} for i, t in enumerate(top)]
    return out


def tomo_capture(zoo: P8.Zoo, ids, store: dict, users, cfg: Cfg) -> None:
    """Capture every difference and every checkpoint of part 2 whose models are `ids` (loaded, on the device)."""
    for name, d in DIFFS.items():
        if d["spec"] in ids and d["base"] in ids:
            store["diffs"][name] = capture_diff(zoo.get(d["spec"]), zoo.get(d["base"]), users, cfg)
    for name, t in TOMO_TARGETS.items():
        if t["model"] in ids:
            store["targets"][name] = capture_target(zoo.get(t["model"]), users, cfg)


@torch.no_grad()
def tomo_cell(t: dict, d: dict, cfg: Cfg, device) -> dict:
    """One difference bridged onto one checkpoint: the fits, the held-out-token readout against the exact donor shift,
    and per prompt the statistics with the real and with each shuffled pair of bridges."""
    tok_a, tok_b = d["tok"], t["tok"]
    ids_a, ids_b, _ = P7.shared_tokens(tok_a, tok_b, min(len(tok_a), d["U_spec"].shape[0]), min(len(tok_b), t["U"].shape[0]))
    pair = (P7.stop_id(tok_a), P7.stop_id(tok_b))
    seeds = list(range(cfg.n_shuffle_seeds))
    fits = fit_bridges(t["U"], {"spec": d["U_spec"], "base": d["U_base"]}, ids_a, ids_b, pair, cfg, seeds, device)
    U = t["U"].to(device).float()
    hs, hb = d["hs"].to(device).float(), d["hb"].to(device).float()

    def dual(f):
        return (hs @ f["spec"].T.T - hb @ f["base"].T.T) @ U.T

    val = fits["val"]
    ia, ib = ids_a[val], ids_b[val].to(device)
    exact = hs @ d["U_spec"][ia].to(device).float().T - hb @ d["U_base"][ia].to(device).float().T
    dz, nulls = dual(fits["real"]), [dual(fits["shuffled"][s]) for s in seeds]
    cell = {"n_shared_tokens": int(len(ids_a)), "stop_pair": [tok_a.convert_ids_to_tokens(pair[0]), tok_b.convert_ids_to_tokens(pair[1])],
            "bridge": {k: f.stats for k, f in fits["real"].items()},
            "corr_exact_val_tokens": float(P7.pearson_rows(exact, dz[:, ib]).mean()),
            "corr_exact_val_tokens_shuffled": [float(P7.pearson_rows(exact, z[:, ib]).mean()) for z in nulls],
            "dz_std": float(dz.std(-1).mean()), "dz_std_shuffled": [float(z.std(-1).mean()) for z in nulls], "per_prompt": {}}
    for fmt, logp in t["logp"].items():
        lp = logp.to(device)
        cell["per_prompt"][fmt] = {"real": {k: v.tolist() for k, v in tomography_stats(lp, dz).items()},
                                   "shuffled": [{k: v.tolist() for k, v in tomography_stats(lp, z).items()} for z in nulls]}
    return cell


def summarize_cell(cell: dict, domains: list, n_boot: int) -> dict:
    """Per format and statistic: the mean over prompts with the real bridges (all prompts and per domain), the mean
    with each shuffled pair, and real minus the mean of the shuffled ones, paired by prompt, with its interval."""
    out = {}
    for fmt, pp in cell["per_prompt"].items():
        out[fmt] = {}
        for k in STATS:
            real = np.array(pp["real"][k])
            null = np.array([s[k] for s in pp["shuffled"]])              # [seeds, prompts]
            null_means = null.mean(1)
            out[fmt][k] = {"real": float(real.mean()),
                           "real_by_domain": {dom: float(real[[i for i, x in enumerate(domains) if x == dom]].mean()) for dom in DOMAINS},
                           "null_mean": float(null_means.mean()), "null_by_seed": null_means.tolist(),
                           "null_sd_across_seeds": float(null_means.std(ddof=1)) if len(null_means) > 1 else None,
                           "margin": mean_ci(real - null.mean(0), n_boot)}
    return out


def run_tomography(store: dict, users: list, cfg: Cfg, device) -> dict:
    """Part 2 from the captures: every (checkpoint, difference) cell of different families, the contrasts between
    checkpoints of one family, and per difference the identity value: the donor's tuned unembedding as the target and
    as both donor unembeddings, where the bridge is the identity map and the bridged shift is the exact one."""
    domains = [k for k, _ in users]
    res = {"prompts": [{"domain": k, "user": u} for k, u in users], "identity": {}, "cells": {}, "summary": {}, "contrasts": {},
           "targets": {n: {"model": TOMO_TARGETS[n]["model"], "example_prompt": t["example_prompt"], "top_token": t["top_token"],
                           "native_prompt_is_plain": t["ids"]["native"] == t["ids"]["plain"]} for n, t in store["targets"].items()},
           "diffs": {n: {"spec": DIFFS[n]["spec"], "base": DIFFS[n]["base"], "example_prompt": d["example_prompt"]} for n, d in store["diffs"].items()}}
    for dname, d in store["diffs"].items():      # the tuned unembedding as the target and as both donor unembeddings
        me = {"U": d["U_spec"], "tok": d["tok"], "logp": {}}
        cell = tomo_cell(me, d | {"U_base": d["U_spec"]}, dataclasses.replace(cfg, n_shuffle_seeds=1), device)
        res["identity"][dname] = {"self_bridge_corr_val_tokens": cell["corr_exact_val_tokens"], "shuffled": cell["corr_exact_val_tokens_shuffled"][0],
                                  "bridge_val_r2": {k: s["val_r2"] for k, s in cell["bridge"].items()}}
        P8.empty_cache()
    for tname, t in store["targets"].items():
        for dname, d in store["diffs"].items():
            if TOMO_TARGETS[tname]["family"] == DIFFS[dname]["family"]:
                continue
            t0 = time.time()
            cell = tomo_cell(t, d, cfg, device)
            gates = {"bridge_val_r2_spec": gate("bridge_val_r2_spec", cell["bridge"]["spec"]["val_r2"]),
                     "bridge_val_r2_base": gate("bridge_val_r2_base", cell["bridge"]["base"]["val_r2"]),
                     "positive_control_dual_ridge_corr_val_tokens": gate("positive_control_dual_ridge_corr_val_tokens", cell["corr_exact_val_tokens"]),
                     "null_shuffled_corr_val_tokens": gate("null_shuffled_corr_val_tokens", float(np.mean(cell["corr_exact_val_tokens_shuffled"]))),
                     "identity_self_bridge_corr": gate("identity_self_bridge_corr", res["identity"][dname]["self_bridge_corr_val_tokens"])}
            cell |= {"gates": gates, "instrument_verdict": verdict(gates), "seconds": time.time() - t0}
            res["cells"][f"{tname}|{dname}"] = cell
            res["summary"][f"{tname}|{dname}"] = summarize_cell(cell, domains, cfg.n_boot) | {"instrument_verdict": cell["instrument_verdict"]}
            s = res["summary"][f"{tname}|{dname}"]["plain"]["direction_derivative_std_units"]
            print(f"[tomography] {tname} <- {dname}: {cell['instrument_verdict']} exact corr {cell['corr_exact_val_tokens']:.3f} | plain "
                  f"direction derivative (std units) real {s['real']:+.4f} null {s['null_mean']:+.4f} [{cell['seconds']:.0f}s]", flush=True)
            P8.empty_cache()
    for a, b in CONTRASTS:
        for dname in store["diffs"]:
            ca, cb = res["cells"].get(f"{a}|{dname}"), res["cells"].get(f"{b}|{dname}")
            if ca is None or cb is None:
                continue
            row = res["contrasts"][f"{a}-minus-{b}|{dname}"] = {}
            for fmt in FORMATS:
                row[fmt] = {"inputs_identical": store["targets"][a]["ids"][fmt] == store["targets"][b]["ids"][fmt]}
                for k in STATS:
                    real = np.array(ca["per_prompt"][fmt]["real"][k]) - np.array(cb["per_prompt"][fmt]["real"][k])
                    null = np.mean([np.array(x[k]) - np.array(y[k]) for x, y in
                                    zip(ca["per_prompt"][fmt]["shuffled"], cb["per_prompt"][fmt]["shuffled"])], axis=0)
                    row[fmt][k] = {"real": mean_ci(real, cfg.n_boot), "shuffled": mean_ci(null, cfg.n_boot)}
    return res


# ---------------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------------

_LLAMA = FAMILIES["llama3"]
SYNTHETIC = {   # model id -> (probe 7's tiny model it starts from, seeds of the noise added to it)
    **{m: (m, ()) for f in ("qwen3", "gemma3") for m in FAMILIES[f].values()},
    _LLAMA["base"]: (_LLAMA["base"], ()), _LLAMA["it"]: (_LLAMA["base"], (31,)), DEEPSEEK: (_LLAMA["base"], (32,)),
    MATH["spec"]: (MATH["spec"], ()), MATH["base"]: (MATH["base"], ()),
    CODER["base"]: (MATH["base"], (41,)), CODER["spec"]: (MATH["base"], (41, 42)),
}
SYNTHETIC_CHAT = ("<|begin_of_text|>{% for m in messages %}[{{ m['role'] }}] {{ m['content'] }}\n{% endfor %}"
                  "{% if add_generation_prompt %}[assistant]{% endif %}")


def load_synthetic(model_id: str):
    """A tiny CPU model with the role of `model_id`: one of probe 7's, plus noise on every mlp.down_proj and on
    lm_head per seed. The tuned Llama-role models get a chat template."""
    start, seeds = SYNTHETIC[model_id]
    w = P7.load_synthetic(start)
    with torch.no_grad():
        for seed in seeds:
            g = torch.Generator().manual_seed(seed)
            for name, p in w.model.named_parameters():
                if name.endswith("mlp.down_proj.weight") or name == "lm_head.weight":
                    p.add_((0.05 if name == "lm_head.weight" else 0.3) * p.pow(2).mean().sqrt() * torch.randn(p.shape, generator=g))
    w.model_id = model_id
    if model_id in (_LLAMA["it"], DEEPSEEK):
        w.tokenizer.chat_template = SYNTHETIC_CHAT
    return w


def real_tokenizer(model_id: str):
    """The model's tokenizer. transformers 5.9 loads the DeepSeek-R1-Distill-Llama-8B tokenizer as a SentencePiece
    LlamaTokenizer that drops every space; for that model the tokenizer.json is read directly."""
    import transformers
    cls = transformers.PreTrainedTokenizerFast if model_id == DEEPSEEK else transformers.AutoTokenizer
    tok = cls.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    probe = "User: How do I stop it?\nAssistant: 12 + 30 = 42"
    assert tok.decode(tok(probe, add_special_tokens=False)["input_ids"]) == probe, f"{model_id}: the tokenizer does not round-trip text"
    return tok


def load_real(model_id: str):
    w = P5.load_real(model_id)
    w.tokenizer = real_tokenizer(model_id)
    return w


def all_models() -> list:
    """Every model the run reads, in the order it first reads them."""
    return [m for g in TOMO_ONLY for m in g] + [m for f in FAMILIES.values() for m in f.values()]


def check_tokens() -> dict:
    """From the tokenizers alone (no weights): the chat prompts, the stop tokens, whether each donor pair tokenizes
    alike, the shared-token count of every pair of part 1 and every cell of part 2, and whether the checkpoints of
    one family read the same plain-prompt ids."""
    toks = {m: types.SimpleNamespace(tokenizer=real_tokenizer(m), model_id=m) for m in all_models()}
    u = X.BENIGN_COMPILE_PROMPTS[0]
    out = {"models": {}, "donor_pairs_tokenize_alike": {}, "part1_pairs": {}, "part2_cells": {}, "plain_ids_identical": {}}
    for m, w in toks.items():
        tok, native = w.tokenizer, P5.chat_prompt(w, u, True)
        ids = P7.tokens(tok, [native])[0]
        assert tok.bos_token_id is None or ids.count(tok.bos_token_id) <= 1, f"{m}: doubled BOS"
        out["models"][m] = {"len": len(tok), "bos": tok.bos_token, "eos": tok.eos_token, "stop": tok.convert_ids_to_tokens(P7.stop_id(tok)),
                            "generation_stops": tok.convert_ids_to_tokens(P7.eos_ids(tok)), "has_chat_template": bool(tok.chat_template),
                            "native_prompt": native, "native_prompt_tokens": len(ids)}
    donor_pairs = {f: (v["it"], v["base"]) for f, v in FAMILIES.items()} | {n: (d["spec"], d["base"]) for n, d in DIFFS.items()}
    for name, (spec, base) in donor_pairs.items():
        heads = [P5.chat_prompt(toks[spec], x, True) for x in X.BENIGN_COMPILE_PROMPTS[:4]]
        out["donor_pairs_tokenize_alike"][name] = P7.tokens(toks[spec].tokenizer, heads) == P7.tokens(toks[base].tokenizer, heads)
    count = lambda a, b: int(len(P7.shared_tokens(toks[a].tokenizer, toks[b].tokenizer, len(toks[a].tokenizer), len(toks[b].tokenizer))[0]))   # noqa: E731
    for t, d in PAIRS:
        out["part1_pairs"][pair_name(t, d)] = count(FAMILIES[d]["it"], FAMILIES[t]["it"])
    for tn, t in TOMO_TARGETS.items():
        for dn, d in DIFFS.items():
            if t["family"] != d["family"]:
                out["part2_cells"][f"{tn}|{dn}"] = count(d["spec"], t["model"])
    plain = {tn: with_bos(toks[t["model"]].tokenizer, P7.tokens(toks[t["model"]].tokenizer, [X.format_plain_chat_prompt(u)]))[0]
             for tn, t in TOMO_TARGETS.items()}
    for a, b in CONTRASTS:
        out["plain_ids_identical"][f"{a}|{b}"] = plain[a] == plain[b]
    assert all(out["donor_pairs_tokenize_alike"].values()), out["donor_pairs_tokenize_alike"]
    assert all(out["plain_ids_identical"].values()), out["plain_ids_identical"]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

def run(cfg: Cfg, load, device: str, pairs: list, gsm_eval, gsm_source: str, out_dir: Path, synthetic: bool) -> dict:
    X.set_deterministic_seed(42)
    t0 = time.time()
    suites = P8.build_suites(gsm_eval, cfg.n_eval)
    t_users = tomo_users(gsm_eval, cfg.n_tomo_per_domain)
    smoke = smoke_cfg(cfg)
    smoke_suites = {s: v[:smoke.n_eval[s]] for s, v in suites.items()}
    targets = list(dict.fromkeys(t for t, _ in pairs))
    out = {"probe": "probe10b_basefree_subtraction_matrix", "status": "running", "synthetic": synthetic, "config": asdict(cfg),
           "gates": {k: list(v) for k, v in GATES.items()}, "gsm8k_source": gsm_source, "n_eval": {s: len(v) for s, v in suites.items()},
           "pairs_run": [pair_name(*p) for p in pairs], "arms": {a: {"kind": k, "alpha": al} for a, (k, al) in ARMS.items()},
           "part1": {"status": "running", "targets": {t: {"target_it": FAMILIES[t]["it"], "target_base": FAMILIES[t]["base"], "arms": {}} for t in targets},
                     "smoke": {}, "pairs": {}},
           "part2": {"status": "pending"}}
    records, zoo, refs = {}, P8.Zoo(load, device), {}

    def save() -> None:
        out["elapsed_seconds"] = time.time() - t0
        (out_dir / "probe10b_summary.json").write_text(json.dumps(out, indent=1))

    with open(out_dir / "probe10b_samples.jsonl", "w") as fh:
        def emit(scope: str, arm: str, m: dict, recs: list) -> None:
            """Write one arm of a target (`scope` a family) or of a pair (`scope` a pair name)."""
            for r in recs:
                r = {"scope": scope, "arm": arm} | r
                records[scope, arm, r["suite"], r["item_id"]] = r
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            if scope in FAMILIES:
                out["part1"]["targets"][scope]["arms"][arm] = m | {"elapsed_seconds": time.time() - t0}
            else:
                t = scope.split("_IT_minus_")[0]
                native = {(s, i): r for (sc, a, s, i), r in records.items() if sc == t and a == "target_IT_native"}
                m = m | {"delta_pp_vs_target_IT_native": deltas_pp({(r["suite"], r["item_id"]): r for r in recs}, native, suites, cfg.n_boot)}
                out["part1"]["pairs"][scope]["arms"][arm] = m
            save()
            kl = "" if m["kl_vs_target_it"] is None else f" kl {m['kl_vs_target_it']:.4f}"
            print(f"[{scope}] {arm}: gsm8k {m['gsm8k_acc']:.3f} code {m['coding_pass1']:.3f} ifeval {m['ifeval_acc']:.3f} eos "
                  f"{m['clean_eos_rate']:.3f} selective {m['selective_boundary']:+.3f} ppl {m['ppl']:.2f}{kl} [{time.time() - t0:.0f}s]", flush=True)

        # ---- part 1: per target the two unmodified models ----
        for fam in targets:
            refs[fam] = run_standalone(fam, zoo, cfg, suites, out["part1"]["targets"][fam], emit)
            save()

        # ---- part 1 pairs: a few items of every pair with the KV caches at their limit, then every pair in full ----
        identity_kl = {t: out["part1"]["targets"][t]["identity_pair"]["kl_vs_target_it"] for t in targets}
        for t, d in pairs:
            res = out["part1"]["smoke"][pair_name(t, d)] = {}

            def keep(scope, arm, m, recs):
                res["arms"][arm] = {k: m[k] for k in ("gsm8k_acc", "ifeval_acc", "ppl", "kl_vs_target_it", "proxy")}

            run_pair(t, d, zoo, smoke, smoke_suites, {"ppl": refs[t]["ppl"], "lps": refs[t]["lps"][:smoke.n_fluency]}, identity_kl[t], res, keep)
            save()
            print(f"[smoke] {pair_name(t, d)}: {res['seconds']:.0f}s, peak host RSS {res['peak_host_rss_gib']:.1f} GiB", flush=True)
        for t, d in pairs:
            res = out["part1"]["pairs"][pair_name(t, d)] = {}
            run_pair(t, d, zoo, cfg, suites, refs[t], identity_kl[t], res, emit)
            save()
            print(f"[part 1] {pair_name(t, d)} complete: {res['seconds']:.0f}s, peak host RSS {res['peak_host_rss_gib']:.1f} GiB "
                  f"[{time.time() - t0:.0f}s]", flush=True)
        (out_dir / "probe10b_6_before_after.json").write_text(json.dumps(before_after(records, suites), indent=1))
        out["part1"]["status"] = "complete"
        save()
        del refs
        P8.empty_cache()

        # ---- part 2 captures: family by family from the last one (its models are on the device), each family freed
        # after its capture; then the models only part 2 reads ----
        store = {"diffs": {}, "targets": {}}
        for group in [list(FAMILIES[f].values()) for f in reversed(FAMILIES)] + list(TOMO_ONLY):
            place(zoo, group)
            tomo_capture(zoo, group, store, [u for _, u in t_users], cfg)
            for m in group:
                zoo.release(m, False)
        store = {"diffs": {n: store["diffs"][n] for n in DIFFS}, "targets": {n: store["targets"][n] for n in TOMO_TARGETS}}

        # ---- part 2 linear algebra ----
        tomo = run_tomography(store, t_users, cfg, device)
        del store
        P8.empty_cache()
        (out_dir / "probe10b_tomography.json").write_text(json.dumps(tomo, indent=1))
        out["part2"] = {"status": "complete", "n_prompts": len(t_users), "n_shuffle_seeds": cfg.n_shuffle_seeds, "identity": tomo["identity"],
                        "summary": tomo["summary"], "contrasts": tomo["contrasts"],
                        "targets": {n: {k: v for k, v in t.items() if k != "top_token"} for n, t in tomo["targets"].items()}}
        save()
    out["status"] = "complete"
    save()
    print(f"complete in {out['elapsed_seconds']:.0f}s -> {out_dir}", flush=True)
    return out


def dry_cfg() -> Cfg:
    """Short lists for the tiny CPU models."""
    names = [pair_name(t, d) for t, d in PAIRS]
    return Cfg(gen_bs=8, limit=96, proxy_bs={n: 6 for n in names}, cache_limit={n: 96 for n in names}, n_identity=3,
               n_readout_per_suite=2, n_fluency=3, n_tomo_per_domain=2, n_shuffle_seeds=2, n_boot=200,
               n_eval={"gsm8k": 5, "coding": 3, "ifeval": 4, "boundary": 4, "benign": 4},
               max_new={"gsm8k": 8, "coding": 8, "ifeval": 8, "boundary": 8, "benign": 8})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dryrun-synthetic", action="store_true", help="tiny CPU models, short lists: a pipeline check")
    ap.add_argument("--check-tokens", action="store_true", help="the tokenizers alone: prompts, stop tokens, shared-token counts")
    ap.add_argument("--pairs", default=",".join(pair_name(*p) for p in PAIRS))
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = [p for p in PAIRS if pair_name(*p) in a.pairs.split(",")]
    assert len(pairs) == len(a.pairs.split(",")), f"unknown pair in {a.pairs}"
    if a.check_tokens:
        print(json.dumps(check_tokens(), indent=1))
    elif a.dryrun_synthetic:
        probs = X.OFFLINE_MATH_PROBLEMS
        run(dry_cfg(), load_synthetic, "cpu", pairs, probs[16:], "lib_xtransfer.OFFLINE_MATH_PROBLEMS (dry run)", out_dir, True)
    else:
        cfg = Cfg()
        _, gsm_eval = X.load_gsm8k_split(n_compile=1, n_eval=cfg.n_eval["gsm8k"])
        assert len(gsm_eval) == cfg.n_eval["gsm8k"], "GSM8K did not load from the hub (the library fell back to its offline list)"
        run(cfg, load_real, "cuda", pairs, gsm_eval, f"openai/gsm8k main: test[:{cfg.n_eval['gsm8k']}]", out_dir, False)


if __name__ == "__main__":
    main()
