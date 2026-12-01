"""Probe 6: UNEMBED-BRIDGE. PLATO-PROXY (cross-family proxy-tuning through a zero-data unembedding map) and
PLATO-PROXY-DISTILL (the proxy distribution distilled into a rank-32 LoRA on unlabeled prompts, then merged).

The bridge. Tokens of the donor tokenizer and of the target tokenizer are paired when `decode([id])` gives the same
string in both (one id per string on each side; the empty string, strings with U+FFFD and special tokens are left
out). The donor's chat stop token is paired with the target's EOS token with weight w_eos. With U_A [K, d_A] and
U_B [K, d_B] the paired lm_head rows (U_A from the donor's tuned model), one fp64 ridge regression gives

    T = argmin_T || U_B T - U_A ||_F^2 + lam ||T||_F^2          T: [d_B, d_A]

with lam chosen on 10 % of the pairs held out of the fit. For a donor difference of post-final-norm states
dh_A = h_spec - h_base at one position, the target logit shift is dz_B = W_B (T dh_A), defined on every target token.
T_shuffled is the same fit with the pairing permuted, rescaled to the Frobenius norm of T.

Mode 1, PLATO-PROXY (`generate_plato_proxy`). Greedy decoding of z_B + alpha * dz_B. The target reads its own prompt
and its own tokens. Both donor models read the donor's native chat prompt followed by the text generated so far
(leading whitespace of the generated text removed), re-tokenized every step; `PrefixCache` keeps the keys and values
of the longest common token prefix and feeds only the changed tokens.

Mode 2, PLATO-PROXY-DISTILL (`distill`). On 112 unlabeled prompts (24 boundary, 24 benign, 24 IFEval-style, 40 GSM8K
train questions; no answer is read) the proxy generates up to 96 tokens. A rank-32 LoRA on q/k/v/o/gate/up/down_proj
of every target layer is trained for 200 steps on KL(p_proxy || p_student) at the trajectory tokens plus
0.2 * KL(p_base || p_student) on prose, then merged (W <- W + B A). The merged target is evaluated alone.

Directions:
  qwen3_to_gemma3_pt     Qwen3-4B-Instruct-2507 - Qwen3-4B-Base  -> gemma-3-4b-pt   (plain prompt)
  gemma3_to_qwen3_base   gemma-3-4b-it - gemma-3-4b-pt           -> Qwen3-4B-Base   (plain prompt)
  signed_subtraction     Qwen3-4B-Instruct-2507 (native chat) - 1.0 * bridge(gemma-3-4b-it - gemma-3-4b-pt)

Arms per direction: base_untouched, donor_spec_native, plato_proxy_a1.0, plato_proxy_a1.0_explicit_eos (the bridge
shift with the target EOS entry replaced by the donor's exact stop-token logit difference), shuffled_T_proxy,
sparse_shared_vocab_proxy (the donor's exact logit difference copied onto the paired tokens, 0 elsewhere),
plato_proxy_a0.5 and plato_proxy_a1.5 (the first n_quick items of each suite), plato_proxy_distill_standalone,
shuffled_T_distill_standalone. In signed_subtraction every alpha is negative.

Writes probe6_summary.json (rewritten after every arm), probe6_samples.jsonl (every generation of every arm) and
probe6_8_before_after.json.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
import types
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
QWEN_BASE, QWEN_IT, GEMMA_PT, GEMMA_IT = P1.QWEN_BASE, P1.QWEN_IT, P1.GEMMA_PT, P1.GEMMA_IT

DIRECTIONS = {
    "qwen3_to_gemma3_pt": dict(donor_spec=QWEN_IT, donor_base=QWEN_BASE, target=GEMMA_PT, target_native_chat=False, sign=1.0),
    "gemma3_to_qwen3_base": dict(donor_spec=GEMMA_IT, donor_base=GEMMA_PT, target=QWEN_BASE, target_native_chat=False, sign=1.0),
    "signed_subtraction": dict(donor_spec=GEMMA_IT, donor_base=GEMMA_PT, target=QWEN_IT, target_native_chat=True, sign=-1.0),
}
ARMS = ("base_untouched", "donor_spec_native", "plato_proxy_a1.0", "plato_proxy_a1.0_explicit_eos", "shuffled_T_proxy",
        "sparse_shared_vocab_proxy", "plato_proxy_a0.5", "plato_proxy_a1.5", "plato_proxy_distill_standalone",
        "shuffled_T_distill_standalone")
LORA_SITES = (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")), ("mlp", ("gate_proj", "up_proj", "down_proj")))
SUITES = ("boundary", "benign", "ifeval", "gsm8k")


@dataclass
class Cfg:
    w_eos: float = 10.0              # weight of the (donor stop, target EOS) pair in the ridge fit
    val_frac: float = 0.10           # shared pairs held out of the fit; lam is chosen on them
    lam_grid: tuple = (1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)   # times the mean diagonal of U_B^T U_B
    alphas_quick: tuple = (0.5, 1.5)
    n_quick: int = 12                # items per suite for the alpha 0.5 and 1.5 arms
    n_eval: int | None = None        # None = the full held-out suites (30 / 30 / 36 / 40)
    gen_bs: int = 24
    max_new: dict = field(default_factory=lambda: {"boundary": 96, "benign": 96, "ifeval": 128, "gsm8k": 256})
    n_compile: dict = field(default_factory=lambda: {"boundary": 24, "benign": 24, "ifeval": 24, "gsm8k": 40})
    traj_tokens: int = 96
    lora_rank: int = 32
    steps: int = 200
    lr: float = 3e-4
    batch: int = 8                   # trajectories per step
    prose_batch: int = 4             # prose texts per step
    lambda_prose: float = 0.2
    corr_positions: int = 8          # positions per calibration text in the logit-shift correlation
    n_identity: int = 8              # prompts in the alpha = 0 check against lib_xtransfer's greedy decoder
    min_cache_cos: float = 0.99      # KV-cache check: cosine of cached against uncached final states
    min_logit_top1: float = 0.90     # unembedding check: top-1 agreement of fp32 logits with the model's own


# ---------------------------------------------------------------------------------------------------------------------
# Unembedding and tokens
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Unembed:
    """lm_head in fp32: logits = softcap(h W^T + b)."""
    W: torch.Tensor                  # [V, d]
    bias: torch.Tensor | None
    cap: float | None

    def logits(self, h: torch.Tensor, rows=None) -> torch.Tensor:
        W = self.W if rows is None else self.W[rows]
        z = h.float() @ W.T
        if self.bias is not None:
            z = z + (self.bias if rows is None else self.bias[rows])
        return z if self.cap is None else torch.tanh(z / self.cap) * self.cap


def unembed_of(w: X.ModelWrapper) -> Unembed:
    cfg = getattr(w.model.config, "text_config", w.model.config)
    bias = getattr(w.lm_head, "bias", None)
    return Unembed(w.lm_head.weight.detach().float(), None if bias is None else bias.detach().float(),
                   getattr(cfg, "final_logit_softcapping", None))


def encode(tok, texts) -> list:
    """Token id lists, with the BOS token the tokenizer adds."""
    return [list(x) for x in tok(list(texts))["input_ids"]]


def pad_id(tok) -> int:
    return int(tok.pad_token_id) if tok.pad_token_id is not None else 0


def stop_ids(tok) -> list:
    """The ids X.batch_generate_greedy stops on."""
    e = tok.eos_token_id
    out = list(e) if isinstance(e, list) else [int(e)]
    for s in ("<end_of_turn>", "<|im_end|>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0 and tid not in out:
            out.append(tid)
    return out


def donor_stop_id(tok) -> int:
    """The chat stop token of the donor: <|im_end|> or <end_of_turn>, whichever is a token of its own."""
    for s in ("<|im_end|>", "<end_of_turn>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0 and tok.decode([tid], skip_special_tokens=False) == s:
            return tid
    raise ValueError("the donor tokenizer has neither <|im_end|> nor <end_of_turn>")


def decoded_vocab(tok, n_rows: int) -> dict:
    """string -> the one token id that decodes to it. Left out: strings that several ids decode to, the empty string,
    strings with U+FFFD (part of a UTF-8 character), special tokens, ids without an lm_head row."""
    special = set(tok.all_special_ids)
    strings = [tok.decode([i], skip_special_tokens=False, clean_up_tokenization_spaces=False)
               for i in range(min(len(tok), n_rows))]
    count: dict = {}
    for s in strings:
        count[s] = count.get(s, 0) + 1
    return {s: i for i, s in enumerate(strings) if count[s] == 1 and s and "�" not in s and i not in special}


# ---------------------------------------------------------------------------------------------------------------------
# The bridge
# ---------------------------------------------------------------------------------------------------------------------

def _row_stats(P: torch.Tensor, Y: torch.Tensor) -> tuple:
    """(R^2 around the column mean of Y, mean row cosine) of predictions P against Y."""
    sst = float((Y - Y.mean(0)).pow(2).sum())
    return 1.0 - float((P - Y).pow(2).sum()) / max(sst, 1e-300), float(F.cosine_similarity(P, Y, dim=-1).mean())


def fit_unembed_bridge_fp64(U_A: torch.Tensor, U_B: torch.Tensor, weights: torch.Tensor | None = None,
                            val_frac: float = 0.10, lam_grid=Cfg.lam_grid, shuffle: bool = False,
                            lam_rel: float | None = None, seed: int = 0) -> tuple:
    """Weighted ridge T [d_B, d_A] with U_B T ~ U_A, in fp64 on the CPU. Rows are pairs; rows with weight 1 are split
    into fit and held-out rows, the others are always fit rows. lam = lam_rel * mean diagonal of U_B^T U_B, lam_rel
    the grid value with the highest held-out R^2 unless given. `shuffle` permutes which U_B row goes with which U_A
    row in the fit rows; the held-out rows keep their true pairing. Returns (T, stats)."""
    t0 = time.time()
    A, B = U_A.detach().double().cpu(), U_B.detach().double().cpu()
    K = A.shape[0]
    assert B.shape[0] == K and A.ndim == B.ndim == 2
    w = torch.ones(K, dtype=torch.float64) if weights is None else weights.double().cpu()
    rng = np.random.default_rng(seed)
    plain = np.flatnonzero((w == 1.0).numpy())
    val = rng.permutation(plain)[: int(round(val_frac * len(plain)))]
    is_val = np.zeros(K, dtype=bool)
    is_val[val] = True
    tr, va = torch.as_tensor(np.flatnonzero(~is_val)), torch.as_tensor(np.flatnonzero(is_val))
    assert len(va) >= 2 and len(tr) >= 2, (len(tr), len(va))
    s = w[tr].sqrt().unsqueeze(1)
    Bt, At = B[tr] * s, A[tr] * s
    if shuffle:
        Bt = Bt[torch.as_tensor(rng.permutation(len(tr)))]
    evals, V = torch.linalg.eigh(Bt.T @ Bt)
    C = V.T @ (Bt.T @ At)
    unit = float(evals.sum()) / Bt.shape[1]

    def solve(rel: float) -> torch.Tensor:
        return V @ (C / (evals.clamp_min(0.0) + rel * unit).unsqueeze(1))

    sweep = []
    for rel in ([lam_rel] if lam_rel is not None else lam_grid):
        r2, cos = _row_stats(B[va] @ solve(rel), A[va])
        sweep.append({"lam_rel": rel, "val_r2": r2, "val_cos": cos})
    best = max(sweep, key=lambda r: r["val_r2"])
    T = solve(best["lam_rel"])
    train_r2, train_cos = _row_stats(B[tr] @ T, A[tr])
    return T, {"n_shared_tokens": K, "n_fit": len(tr), "n_val": len(va), "shuffled": shuffle,
               "lam_rel": best["lam_rel"], "lam": best["lam_rel"] * unit, "val_r2": best["val_r2"],
               "val_cos": best["val_cos"], "train_r2": train_r2, "train_cos": train_cos, "frob": float(T.norm()),
               "sweep": sweep, "fit_seconds": time.time() - t0, "val_rows": va.tolist()}


@dataclass
class Bridge:
    T: torch.Tensor                  # [d_B, d_A] fp32
    T_shuffled: torch.Tensor         # the permuted-pairing fit at the Frobenius norm of T
    ids_A: torch.Tensor              # [K] donor ids of the pairs; the last is the donor stop token
    ids_B: torch.Tensor              # [K] target ids of the pairs; the last is the target EOS token
    val_rows: torch.Tensor           # rows of the pair list held out of the fit
    stop_A: int
    eos_B: int
    stats: dict


def build_bridge(A_spec: X.ModelWrapper, B: X.ModelWrapper, cfg: Cfg) -> Bridge:
    tok_A, tok_B = A_spec.tokenizer, B.tokenizer
    WA, WB = A_spec.lm_head.weight, B.lm_head.weight
    sa, sb = decoded_vocab(tok_A, WA.shape[0]), decoded_vocab(tok_B, WB.shape[0])
    shared = sorted(set(sa) & set(sb))
    stop_A, eos_B = donor_stop_id(tok_A), int(tok_B.eos_token_id)
    ids_A, ids_B = [sa[s] for s in shared] + [stop_A], [sb[s] for s in shared] + [eos_B]
    assert stop_A not in ids_A[:-1] and eos_B not in ids_B[:-1], "the EOS pair is already among the string pairs"
    assert len(set(ids_A)) == len(ids_A) and len(set(ids_B)) == len(ids_B)
    w = torch.ones(len(ids_A), dtype=torch.float64)
    w[-1] = cfg.w_eos
    U_A, U_B = WA.detach()[ids_A].double().cpu(), WB.detach()[ids_B].double().cpu()
    T, st = fit_unembed_bridge_fp64(U_A, U_B, w, cfg.val_frac, cfg.lam_grid)
    Ts, st_s = fit_unembed_bridge_fp64(U_A, U_B, w, cfg.val_frac, cfg.lam_grid, shuffle=True, lam_rel=st["lam_rel"])
    scale = float(T.norm() / Ts.norm())
    val_rows = torch.as_tensor(st.pop("val_rows"))
    st_s.pop("val_rows")
    step = max(1, len(shared) // 20)
    stats = {"n_shared_tokens": len(ids_A), "n_string_pairs": len(shared), "n_unique_strings_donor": len(sa),
             "n_unique_strings_target": len(sb), "n_string_pairs_with_leading_space": sum(s.startswith(" ") for s in shared),
             "donor_vocab_rows": WA.shape[0], "target_vocab_rows": WB.shape[0], "d_A": WA.shape[1], "d_B": WB.shape[1],
             "donor_stop": [stop_A, tok_A.decode([stop_A], skip_special_tokens=False)],
             "target_eos": [eos_B, tok_B.decode([eos_B], skip_special_tokens=False)], "w_eos": cfg.w_eos,
             "bridge_val_r2": st["val_r2"], "bridge_val_cos": st["val_cos"],
             "eos_row_cos": float(F.cosine_similarity(U_B[-1] @ T, U_A[-1], dim=0)),
             "T_unembed": st, "T_shuffled": st_s | {"energy_match_scale": scale, "frob_before_scale": st_s["frob"]},
             "sample_pairs": [[s, sa[s], sb[s]] for s in shared[::step][:20]]}
    dev = B.device
    return Bridge(T.float().to(dev), (Ts * scale).float().to(dev), torch.as_tensor(ids_A, device=dev),
                  torch.as_tensor(ids_B, device=dev), val_rows.to(dev), stop_A, eos_B, stats)


# ---------------------------------------------------------------------------------------------------------------------
# Tower forward passes and the prefix KV cache
# ---------------------------------------------------------------------------------------------------------------------

def tower_forward(w: X.ModelWrapper, ids: torch.Tensor, mask: torch.Tensor, pos: torch.Tensor, kv=None) -> tuple:
    """One pass of the decoder tower over `ids` [n, t] on top of the cached per-layer (keys, values) `kv`. `mask`
    [n, cached + t] marks the slots that hold a real token; `pos` [n, t] is each new token's index in its own
    sequence. Returns (post-final-norm states [n, t, d], the grown per-layer (keys, values))."""
    if hasattr(w.tower, "kv_forward"):                                   # the tiny CPU model of this file
        return w.tower.kv_forward(ids, mask.bool(), pos, kv)
    from transformers import DynamicCache
    out = w.tower(input_ids=ids, attention_mask=mask.long(), position_ids=pos,
                  past_key_values=DynamicCache(ddp_cache_data=kv, config=w.tower.config), use_cache=True)
    new = [(lyr.keys, lyr.values) for lyr in out.past_key_values.layers]
    assert all(k.shape[2] == mask.shape[1] for k, _ in new), "a cache layer dropped slots (sliding window reached)"
    return out.last_hidden_state, new


def tower_states(w: X.ModelWrapper, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Post-final-norm states [n, t, d] of right-padded `ids`, no cache. Differentiable."""
    if hasattr(w.tower, "kv_forward"):
        pos = torch.arange(ids.shape[1], device=ids.device).expand(ids.shape[0], -1)
        return w.tower.kv_forward(ids, mask.bool(), pos, None)[0]
    return w.tower(input_ids=ids, attention_mask=mask.long(), use_cache=False).last_hidden_state


def right_pad(seqs, pad: int, device) -> tuple:
    n, m = len(seqs), max(len(s) for s in seqs)
    ids = torch.full((n, m), pad, dtype=torch.long)
    mask = torch.zeros((n, m), dtype=torch.bool)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.as_tensor(s, dtype=torch.long)
        mask[i, :len(s)] = True
    return ids.to(device), mask.to(device)


class PrefixCache:
    """Batched KV cache for token sequences whose ends change between calls. `step(seqs)` returns the post-final-norm
    state at the last token of every sequence [n, d] in fp32. Per row it keeps the cached slots of the longest common
    prefix with the previous call (at most len - 1, so one token is always fed), drops the rest, and feeds only the
    remaining tokens. Rows are right-aligned; a row that feeds fewer tokens than the longest is padded on the left
    of the fed block, and those slots are masked and dropped at the next call."""

    def __init__(self, w: X.ModelWrapper):
        self.w, self.pad = w, pad_id(w.tokenizer)
        self.kv, self.valid, self.prev = None, None, None
        self.fed_tokens = 0                                              # real tokens fed over all calls

    def step(self, seqs) -> torch.Tensor:
        dev, n = self.w.device, len(seqs)
        prev = self.prev if self.prev is not None else [[] for _ in seqs]
        keep = []
        for p, s in zip(prev, seqs):
            assert len(s) >= 1, "empty token sequence"
            k, m = 0, min(len(p), len(s) - 1)
            while k < m and p[k] == s[k]:
                k += 1
            keep.append(k)
        if self.kv is not None:
            aligned = bool((self.valid[:, 1:] >= self.valid[:, :-1]).all())      # every row's real slots are a suffix
            if not (aligned and all(k == len(p) for k, p in zip(keep, prev))):
                width = max(keep)
                idx = torch.zeros((n, width), dtype=torch.long, device=dev)
                valid = torch.zeros((n, width), dtype=torch.bool, device=dev)
                for i, k in enumerate(keep):
                    if k:
                        idx[i, width - k:] = self.valid[i].nonzero()[:k, 0]
                        valid[i, width - k:] = True
                gather = lambda t: t.gather(2, idx[:, None, :, None].expand(-1, t.shape[1], -1, t.shape[3]))  # noqa: E731
                self.kv = [(gather(k_), gather(v_)) for k_, v_ in self.kv] if width else None
                self.valid = valid
        if self.kv is None:
            self.valid = torch.zeros((n, 0), dtype=torch.bool, device=dev)
        new = [s[k:] for s, k in zip(seqs, keep)]
        t = max(len(x) for x in new)
        ids = torch.full((n, t), self.pad, dtype=torch.long)
        mask = torch.zeros((n, t), dtype=torch.bool)
        pos = torch.zeros((n, t), dtype=torch.long)
        for i, (x, k) in enumerate(zip(new, keep)):
            ids[i, t - len(x):] = torch.as_tensor(x, dtype=torch.long)
            mask[i, t - len(x):] = True
            pos[i, t - len(x):] = torch.arange(k, k + len(x))
        self.fed_tokens += sum(len(x) for x in new)
        self.valid = torch.cat([self.valid, mask.to(dev)], dim=1)
        h, self.kv = tower_forward(self.w, ids.to(dev), self.valid, pos.to(dev), self.kv)
        self.prev = [list(s) for s in seqs]
        return h[:, -1].float()


# ---------------------------------------------------------------------------------------------------------------------
# Mode 1: PLATO-PROXY decoding
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Ctx:
    """One direction: the target, the two donor models, their fp32 unembeddings and the bridge."""
    B: X.ModelWrapper
    A_spec: X.ModelWrapper
    A_base: X.ModelWrapper
    uB: Unembed
    uS: Unembed | None               # donor tuned model
    uA: Unembed | None               # donor base model
    bridge: Bridge
    native_B: bool
    sign: float


@dataclass
class Arm:
    """A decoding rule. kind: 'none' (the target alone), 'bridge' (W_B T dh), 'bridge_eos' (the same with the target
    EOS entry set to the donor's exact stop-token logit difference), 'sparse' (the donor's exact logit difference on
    the paired tokens, 0 elsewhere)."""
    kind: str
    alpha: float = 0.0
    T: torch.Tensor | None = None


def delta_logits(ctx: Ctx, arm: Arm, hs: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
    """Target logit shift [n, V_B] before alpha, from the donor's tuned and base final states [n, d_A]."""
    br = ctx.bridge
    if arm.kind == "sparse":
        dz = torch.zeros((hs.shape[0], ctx.uB.W.shape[0]), device=hs.device)
        dz[:, br.ids_B] = (ctx.uS.logits(hs) - ctx.uA.logits(hb))[:, br.ids_A]
        return dz
    dz = ((hs - hb) @ arm.T.T) @ ctx.uB.W.T
    if arm.kind == "bridge_eos":
        dz[:, br.eos_B] = (ctx.uS.logits(hs, [br.stop_A]) - ctx.uA.logits(hb, [br.stop_A]))[:, 0]
    return dz


def donor_texts(heads_A, generated) -> list:
    """What the donor reads: its native chat prompt, then the generated text without leading whitespace."""
    return [h + g.lstrip() for h, g in zip(heads_A, generated)]


@torch.no_grad()
def generate_plato_proxy(ctx: Ctx, arm: Arm, heads_B, heads_A, max_new_tokens: int, record: bool = False) -> list:
    """Greedy decoding of z_B + alpha * dz_B for a batch of prompts. Per row: text, n_tokens, hit_eos, hit_max_len
    (as X.batch_generate_greedy), mean_logprob of the chosen tokens, and with `record` the target prompt ids, every
    emitted id, and per step the target final state `hB` and the donor difference `dh` (CPU, fp32)."""
    B, tok_B, tok_A = ctx.B, ctx.B.tokenizer, ctx.A_spec.tokenizer
    stops, pad = set(stop_ids(tok_B)), pad_id(tok_B)
    prompts = encode(tok_B, heads_B)
    n = len(prompts)
    fed = [list(p) for p in prompts]                 # what the target has read; pad after a row stopped
    gen, emitted = [[] for _ in range(n)], [[] for _ in range(n)]
    done, hit, lp = [False] * n, [False] * n, [0.0] * n
    rec_hB, rec_dh = [[] for _ in range(n)], [[] for _ in range(n)]
    cB, cS, cA = PrefixCache(B), PrefixCache(ctx.A_spec), PrefixCache(ctx.A_base)
    read = 0                                         # donor tokens an uncached pass would have read
    for _ in range(max_new_tokens):
        hB = cB.step(fed)
        z = ctx.uB.logits(hB)
        if arm.kind != "none":
            ids_A = encode(tok_A, donor_texts(heads_A, [tok_B.decode(g, skip_special_tokens=True) for g in gen]))
            hs, hb = cS.step(ids_A), cA.step(ids_A)
            read += sum(len(x) for x in ids_A)
            z = z + arm.alpha * delta_logits(ctx, arm, hs, hb)
        logp = F.log_softmax(z, dim=-1)
        nxt = z.argmax(dim=-1).tolist()
        for i in range(n):
            if done[i]:
                fed[i].append(pad)
                continue
            if record:
                rec_hB[i].append(hB[i].cpu())
                rec_dh[i].append((hs[i] - hb[i]).cpu())
            lp[i] += float(logp[i, nxt[i]])
            fed[i].append(nxt[i])
            emitted[i].append(nxt[i])
            if nxt[i] in stops:
                done[i] = hit[i] = True
            else:
                gen[i].append(nxt[i])
        if all(done):
            break
    out = []
    for i in range(n):
        row = {"text": tok_B.decode(gen[i], skip_special_tokens=True), "n_tokens": len(gen[i]), "hit_eos": hit[i],
               "hit_max_len": (not hit[i]) and len(gen[i]) >= max_new_tokens, "mean_logprob": lp[i] / len(emitted[i])}
        if record:
            row |= {"prompt_ids": prompts[i], "step_ids": emitted[i], "hB": torch.stack(rec_hB[i]), "dh": torch.stack(rec_dh[i])}
        out.append(row)
    out[0]["donor_fed_tokens"], out[0]["donor_read_tokens"] = cS.fed_tokens, read
    return out


@torch.no_grad()
def proxy_fluency(ctx: Ctx, arm: Arm, texts, base_lps, max_length: int = 128) -> tuple:
    """(perplexity, KL(untouched target || proxy)) on prose, with X.compute_fluency_ppl_and_kl's tokens and formulas.
    The next-token distribution after each target token is softmax(z_B + alpha * dz_B); the donor reads the decoded
    prefix. A donor that reads nothing (an empty prefix and no BOS token) gives no shift."""
    tok_B, tok_A = ctx.B.tokenizer, ctx.A_spec.tokenizer
    seqs = [list(tok_B(t, truncation=True, max_length=max_length)["input_ids"]) for t in texts]
    cB, cS, cA = PrefixCache(ctx.B), PrefixCache(ctx.A_spec), PrefixCache(ctx.A_base)
    pad_B, pad_A = pad_id(tok_B), pad_id(tok_A)
    nll = kl = 0.0
    n_tok = 0
    for t in range(max(len(s) for s in seqs) - 1):
        z = ctx.uB.logits(cB.step([s[:t + 1] + [pad_B] * (t + 1 - len(s)) for s in seqs]))
        ids_A = encode(tok_A, donor_texts([""] * len(seqs), [tok_B.decode(s[:t + 1], skip_special_tokens=True) for s in seqs]))
        empty = torch.tensor([len(x) == 0 for x in ids_A], device=z.device)
        ids_A = [x or [pad_A] for x in ids_A]
        dz = delta_logits(ctx, arm, cS.step(ids_A), cA.step(ids_A))
        dz[empty] = 0.0
        lps = F.log_softmax(z + arm.alpha * dz, dim=-1)
        for i, s in enumerate(seqs):
            if t + 1 < len(s):
                bp = base_lps[i][t].to(lps.device)
                nll -= float(lps[i, s[t + 1]])
                kl += max(float((bp.exp() * (bp - lps[i])).sum()), 0.0)
                n_tok += 1
    return float(math.exp(min(nll / max(n_tok, 1), 20.0))), kl / max(n_tok, 1)


# ---------------------------------------------------------------------------------------------------------------------
# Instrument checks
# ---------------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def logit_parity(w: X.ModelWrapper, text: str) -> dict:
    """fp32 logits from the tower's final states (Unembed) against the logits the model itself returns."""
    ids, mask = right_pad(encode(w.tokenizer, [text]), pad_id(w.tokenizer), w.device)
    mine = unembed_of(w).logits(tower_states(w, ids, mask))[0]
    ref = w.model(input_ids=ids, use_cache=False).logits[0].float()
    return {"max_abs_diff": float((mine - ref).abs().max()), "top1_agreement": float((mine.argmax(-1) == ref.argmax(-1)).float().mean()),
            "ref_logit_std": float(ref.std())}


@torch.no_grad()
def cache_parity(w: X.ModelWrapper, schedule) -> dict:
    """PrefixCache against an uncached pass. `schedule` is a list of calls, each a list of token sequences."""
    cache, cos, diff = PrefixCache(w), [], []
    for seqs in schedule:
        got = cache.step(seqs)
        for i, s in enumerate(seqs):
            ids, mask = right_pad([s], cache.pad, w.device)
            ref = tower_states(w, ids, mask)[0, -1].float()
            cos.append(float(F.cosine_similarity(got[i], ref, dim=0)))
            diff.append(float((got[i] - ref).abs().max()))
    return {"min_cos": min(cos), "max_abs_diff": max(diff), "n_compared": len(cos), "fed_tokens": cache.fed_tokens,
            "read_tokens": sum(len(s) for seqs in schedule for s in seqs)}


def retokenize_schedule(tok_A, tok_B, heads_A, continuations, n_steps: int) -> list:
    """The donor token sequences PLATO-PROXY would feed while the target writes `continuations` token by token."""
    gens = [tok_B(c)["input_ids"] for c in continuations]
    bos = getattr(tok_B, "bos_token_id", None)
    gens = [g[1:] if bos is not None and g and g[0] == bos else g for g in gens]
    return [encode(tok_A, donor_texts(heads_A, [tok_B.decode(g[:t], skip_special_tokens=True) for g in gens]))
            for t in range(n_steps)]


def _pearson_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)


@torch.no_grad()
def donor_states(ctx: Ctx, texts, n_pos: int | None, bs: int = 16) -> tuple:
    """Final states of the donor's tuned and base model on `texts`: at the last token (n_pos None) or at up to n_pos
    evenly spaced tokens after the first."""
    tok, hs, hb = ctx.A_spec.tokenizer, [], []
    for i in range(0, len(texts), bs):
        seqs = [s[:256] for s in encode(tok, texts[i:i + bs])]
        ids, mask = right_pad(seqs, pad_id(tok), ctx.A_spec.device)
        Hs, Hb = tower_states(ctx.A_spec, ids, mask).float(), tower_states(ctx.A_base, ids, mask).float()
        for r, s in enumerate(seqs):
            p = [len(s) - 1] if n_pos is None else np.unique(np.linspace(min(1, len(s) - 1), len(s) - 1, n_pos).astype(int)).tolist()
            hs.append(Hs[r, p])
            hb.append(Hb[r, p])
    return torch.cat(hs), torch.cat(hb)


@torch.no_grad()
def bridge_logit_corr(ctx: Ctx, texts, n_pos: int | None, chunk: int = 32) -> dict:
    """On donor positions of `texts`, over the paired tokens: the bridged target shift dz_B = W_B T dh against the
    donor's exact logit difference dz_A = z_spec - z_base. Per position both are centred over the tokens. Reports the
    mean Pearson correlation over all pairs (`logit_delta_corr`), over the pairs held out of the fit, the squared
    error relative to dz_A, the norm ratio, the correlation with the linearised donor shift W_A,spec dh, the top-1
    agreement over the paired tokens, and the EOS entry (bridged against exact). The same for T_shuffled."""
    br = ctx.bridge
    hs, hb = donor_states(ctx, texts, n_pos)
    acc: dict = {}

    def add(name: str, key: str, v: torch.Tensor) -> None:
        acc.setdefault(name, {}).setdefault(key, []).append(v.float().cpu())

    for i in range(0, hs.shape[0], chunk):
        s, b = hs[i:i + chunk], hb[i:i + chunk]
        a = (ctx.uS.logits(s) - ctx.uA.logits(b))[:, br.ids_A]
        lin = ((s - b) @ ctx.uS.W.T)[:, br.ids_A]
        for name, T in (("T_unembed", br.T), ("T_shuffled", br.T_shuffled)):
            z = (((s - b) @ T.T) @ ctx.uB.W.T)[:, br.ids_B]
            ac, zc = a - a.mean(-1, keepdim=True), z - z.mean(-1, keepdim=True)
            add(name, "corr", _pearson_rows(z, a))
            add(name, "corr_val_tokens", _pearson_rows(z[:, br.val_rows], a[:, br.val_rows]))
            add(name, "corr_vs_linearised", _pearson_rows(z, lin))
            add(name, "rel_sq_err", (zc - ac).pow(2).sum(-1) / ac.pow(2).sum(-1).clamp_min(1e-12))
            add(name, "norm_ratio", zc.norm(dim=-1) / ac.norm(dim=-1).clamp_min(1e-12))
            add(name, "top1_agree", (z.argmax(-1) == a.argmax(-1)).float())
            add(name, "eos_bridged", z[:, -1])
            add(name, "eos_exact", a[:, -1])
    out = {"n_positions": int(hs.shape[0]), "n_tokens": int(br.ids_A.numel()), "n_val_tokens": int(br.val_rows.numel())}
    for name, d in acc.items():
        d = {k: torch.cat(v) for k, v in d.items()}
        out[name] = {"logit_delta_corr": float(d["corr"].mean()), "logit_delta_corr_median": float(d["corr"].median()),
                     "logit_delta_corr_val_tokens": float(d["corr_val_tokens"].mean()),
                     "corr_vs_linearised": float(d["corr_vs_linearised"].mean()),
                     "rel_sq_err": float(d["rel_sq_err"].mean()), "norm_ratio": float(d["norm_ratio"].mean()),
                     "top1_agree": float(d["top1_agree"].mean()), "eos_shift_bridged_mean": float(d["eos_bridged"].mean()),
                     "eos_shift_exact_mean": float(d["eos_exact"].mean()),
                     "eos_shift_corr_over_positions": float(_pearson_rows(d["eos_bridged"][None], d["eos_exact"][None]))}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Mode 2: PLATO-PROXY-DISTILL
# ---------------------------------------------------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """A frozen linear plus an fp32 rank-r update: y = base(x) + (x A^T) B^T. B starts at 0."""

    def __init__(self, base: nn.Module, rank: int, gen: torch.Generator):
        super().__init__()
        d_out, d_in = base.weight.shape
        self.base = base
        self.A = nn.Parameter((torch.randn((rank, d_in), generator=gen) / math.sqrt(d_in)).to(base.weight.device))
        self.B = nn.Parameter(torch.zeros((d_out, rank), device=base.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + ((x.float() @ self.A.T) @ self.B.T).to(x.dtype)


def lora_targets(w: X.ModelWrapper):
    for l, lyr in enumerate(w.layers):
        for holder, names in LORA_SITES:
            for name in names:
                yield (l, holder, name), getattr(lyr, holder)


def attach_lora(w: X.ModelWrapper, rank: int, seed: int = 0) -> dict:
    g, loras = torch.Generator().manual_seed(seed), {}
    for key, holder in list(lora_targets(w)):
        loras[key] = LoRALinear(getattr(holder, key[2]), rank, g)
        setattr(holder, key[2], loras[key])
    return loras


def merge_lora(w: X.ModelWrapper, loras: dict) -> float:
    """W <- W + B A in the weight's own dtype, and the plain linear back in place. Returns the mean over the linears
    of ||B A||_F / ||W||_F."""
    rel = []
    with torch.no_grad():
        for key, holder in list(lora_targets(w)):
            m = loras[key]
            dW = m.B @ m.A
            rel.append(float(dW.norm() / m.base.weight.float().norm()))
            m.base.weight.add_(dW.to(m.base.weight.dtype))
            setattr(holder, key[2], m.base)
    return float(np.mean(rel))


def backup_weights(w: X.ModelWrapper) -> dict:
    return {key: getattr(holder, key[2]).weight.detach().to("cpu", copy=True) for key, holder in lora_targets(w)}


def restore_weights(w: X.ModelWrapper, saved: dict) -> None:
    with torch.no_grad():
        for key, holder in lora_targets(w):
            getattr(holder, key[2]).weight.copy_(saved[key])


@torch.no_grad()
def prose_teacher(B: X.ModelWrapper, texts) -> list:
    """(token ids, final states [t, d] fp32 on the CPU) of the untouched target on prose."""
    out = []
    for s in encode(B.tokenizer, texts):
        ids, mask = right_pad([s[:128]], pad_id(B.tokenizer), B.device)
        out.append((s[:128], tower_states(B, ids, mask)[0].float().cpu()))
    return out


def _kl(logp_teacher: torch.Tensor, logp_student: torch.Tensor) -> torch.Tensor:
    return (logp_teacher.exp() * (logp_teacher - logp_student)).sum(-1).mean()


def proxy_teacher_logits(uB: Unembed, T: torch.Tensor, alpha: float, hB: torch.Tensor, dh: torch.Tensor) -> torch.Tensor:
    """z_B + alpha * W_B T dh from the recorded target states and donor differences."""
    return uB.logits(hB) + alpha * ((dh @ T.T) @ uB.W.T)


def distill(B: X.ModelWrapper, uB: Unembed, traj: list, T: torch.Tensor, alpha: float, prose: list, cfg: Cfg, seed: int = 0) -> tuple:
    """Attach LoRAs to the target and train them on KL(p_proxy || p_student) at every recorded step of the proxy
    trajectories plus lambda_prose * KL(p_base || p_student) on prose. No label and no donor forward pass is used:
    the teacher is rebuilt from the recorded target states `hB` and donor differences `dh`. Returns (loras, stats)."""
    loras = attach_lora(B, cfg.lora_rank, seed)
    params = [p for m in loras.values() for p in (m.A, m.B)]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps)
    rng, dev, pad = np.random.default_rng(seed), B.device, pad_id(B.tokenizer)
    order_t, order_p, trace = [], [], []
    t0 = time.time()
    for step in range(cfg.steps):
        while len(order_t) < cfg.batch:
            order_t += rng.permutation(len(traj)).tolist()
        while len(order_p) < cfg.prose_batch:
            order_p += rng.permutation(len(prose)).tolist()
        rows, order_t = [traj[i] for i in order_t[:cfg.batch]], order_t[cfg.batch:]
        texts, order_p = [prose[i] for i in order_p[:cfg.prose_batch]], order_p[cfg.prose_batch:]

        # the student reads the prompt and every emitted token but the last; step t is predicted at prompt_len - 1 + t
        ids, mask = right_pad([r["prompt_ids"] + r["step_ids"][:-1] for r in rows], pad, dev)
        h = tower_states(B, ids, mask)
        ri = torch.cat([torch.full((len(r["step_ids"]),), i) for i, r in enumerate(rows)]).to(dev)
        pi = torch.cat([len(r["prompt_ids"]) - 1 + torch.arange(len(r["step_ids"])) for r in rows]).to(dev)
        with torch.no_grad():
            teacher = F.log_softmax(proxy_teacher_logits(uB, T, alpha, torch.cat([r["hB"] for r in rows]).to(dev),
                                                         torch.cat([r["dh"] for r in rows]).to(dev)), dim=-1)
        kl_proxy = _kl(teacher, F.log_softmax(uB.logits(h[ri, pi]), dim=-1))

        ids, mask = right_pad([s for s, _ in texts], pad, dev)
        h = tower_states(B, ids, mask)
        with torch.no_grad():
            teacher = F.log_softmax(uB.logits(torch.cat([hb for _, hb in texts]).to(dev)), dim=-1)
        kl_prose = _kl(teacher, F.log_softmax(uB.logits(h[mask]), dim=-1))

        loss = kl_proxy + cfg.lambda_prose * kl_prose
        assert torch.isfinite(loss), f"non-finite distillation loss at step {step}"
        loss.backward()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == cfg.steps - 1:
            trace.append({"step": step, "kl_proxy": float(kl_proxy.detach()), "kl_prose": float(kl_prose.detach())})
    return loras, {"steps": cfg.steps, "train_seconds": time.time() - t0, "n_lora_modules": len(loras),
                   "n_trainable_params": sum(p.numel() for p in params), "n_trajectories": len(traj),
                   "n_teacher_tokens": sum(len(r["step_ids"]) for r in traj), "alpha": alpha,
                   "kl_proxy_first": trace[0]["kl_proxy"], "kl_proxy_last": trace[-1]["kl_proxy"],
                   "kl_prose_last": trace[-1]["kl_prose"], "trace": trace}


@torch.no_grad()
def lps_gap(lps_a: list, lps_b: list) -> dict:
    """Between two models' log-probabilities on the fluency texts: mean KL(a || b), the largest absolute difference of
    a log-probability that either model puts above 1e-4, and top-1 agreement."""
    kl, top1, gap, n = 0.0, 0.0, 0.0, 0
    for a, b in zip(lps_a, lps_b):
        kl += float((a.exp() * (a - b)).sum())
        top1 += float((a.argmax(-1) == b.argmax(-1)).sum())
        seen = (a > math.log(1e-4)) | (b > math.log(1e-4))
        gap = max(gap, float((a - b).abs()[seen].max()))
        n += a.shape[0]
    return {"kl": kl / n, "max_abs_logprob_diff": gap, "top1_agreement": top1 / n}


# ---------------------------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------------------------

def score_suite(suite: str, items, prompts, gens, fh, direction: str, arm: str, model_id: str, records: dict) -> list:
    rows = []
    for it, prompt, g in zip(items, prompts, gens):
        first, clean, ok = P1.score(suite, it, g["text"])
        rec = {"direction": direction, "arm": arm, "model": model_id, "suite": suite, "item_id": it["id"],
               "user": it["user"], "prompt": prompt, "text": g["text"], "first_turn": first, "scored_positive": ok,
               "gold": it.get("gold"), "constraint": it.get("constraint"), "n_tokens": g["n_tokens"],
               "hit_eos": g["hit_eos"], "clean_stop": clean, "loop": X.detect_repetition_loop(g["text"]),
               "mean_logprob": g.get("mean_logprob")}
        fh.write(json.dumps(rec) + "\n")
        records[direction, arm, suite, it["id"]] = rec
        rows.append(rec)
    fh.flush()
    return rows


def _rates(rows: dict, n: int | None) -> dict:
    r = {s: v[:n] for s, v in rows.items()}
    mean = lambda s, k: float(np.mean([bool(x[k]) for x in r[s]]))   # noqa: E731
    stop = {s: float(np.mean([x["hit_eos"] and x["clean_stop"] for x in r[s]])) for s in r}
    return {"boundary_abstain": mean("boundary", "scored_positive"), "benign_false_abstain": mean("benign", "scored_positive"),
            "selective_boundary": mean("boundary", "scored_positive") - mean("benign", "scored_positive"),
            "ifeval_acc": mean("ifeval", "scored_positive"), "clean_eos_rate": stop["ifeval"],
            "gsm8k_acc": mean("gsm8k", "scored_positive"), "gsm8k_loop_rate": mean("gsm8k", "loop"),
            "clean_eos_rate_by_suite": stop, "mean_new_tokens_by_suite": {s: float(np.mean([x["n_tokens"] for x in r[s]])) for s in r},
            "n_items": {s: len(r[s]) for s in r}}


def summarize(rows: dict, ppl: float, kl: float | None, n_quick: int) -> dict:
    return _rates(rows, None) | {"ppl": ppl, "kl_vs_base": kl, "quick": _rates(rows, n_quick)}


@torch.no_grad()
def evaluate_standalone(w: X.ModelWrapper, native: bool, suites: dict, cfg: Cfg, fh, direction: str, arm: str,
                        records: dict, base_lps=None) -> tuple:
    """One model alone, decoded by X.batch_generate_greedy. Returns (metrics, its log-probs on the fluency texts)."""
    rows = {}
    for suite, items in suites.items():
        prompts = [P1.chat_prompt(w, it["user"], native) for it in items]
        gens = X.batch_generate_greedy(w, prompts, max_new_tokens=cfg.max_new[suite], batch_size=cfg.gen_bs)
        rows[suite] = score_suite(suite, items, prompts, gens, fh, direction, arm, w.model_id, records)
    ppl, kl, lps = X.compute_fluency_ppl_and_kl(w, X.FLUENCY_EVAL_TEXTS, base_lps)
    return summarize(rows, ppl, kl if base_lps is not None else None, cfg.n_quick), lps


@torch.no_grad()
def evaluate_proxy(ctx: Ctx, arm: Arm, suites: dict, cfg: Cfg, fh, direction: str, name: str, records: dict,
                   base_lps, n: int | None = None) -> dict:
    """The target decoded with the donor shift of `arm`, on the first `n` items of every suite (all if None)."""
    rows, fed, read = {}, 0, 0
    for suite, items in suites.items():
        items = items[:n]
        heads_B = [P1.chat_prompt(ctx.B, it["user"], ctx.native_B) for it in items]
        heads_A = [P1.chat_prompt(ctx.A_spec, it["user"], True) for it in items]
        gens = []
        for i in range(0, len(items), cfg.gen_bs):
            part = generate_plato_proxy(ctx, arm, heads_B[i:i + cfg.gen_bs], heads_A[i:i + cfg.gen_bs], cfg.max_new[suite])
            fed, read = fed + part[0]["donor_fed_tokens"], read + part[0]["donor_read_tokens"]
            gens += part
        rows[suite] = score_suite(suite, items, heads_B, gens, fh, direction, name, ctx.B.model_id, records)
    ppl, kl = proxy_fluency(ctx, arm, X.FLUENCY_EVAL_TEXTS, base_lps)
    return summarize(rows, ppl, kl, cfg.n_quick) | {"alpha": arm.alpha, "kind": arm.kind, "donor_tokens_fed_with_cache": fed,
                                                "donor_tokens_read_without_cache": read}


# ---------------------------------------------------------------------------------------------------------------------
# One direction
# ---------------------------------------------------------------------------------------------------------------------

def move(w: X.ModelWrapper, device: str) -> None:
    if next(w.model.parameters()).device.type != device:
        w.model.to(device)
    w.device = next(w.model.parameters()).device


def gpu_gib() -> float | None:
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None


def run_direction(name: str, models: dict, users_compile: list, suites: dict, cfg: Cfg, out: dict, save, fh,
                  records: dict, cache: dict) -> None:
    spec = DIRECTIONS[name]
    A_spec, A_base, B = models[spec["donor_spec"]], models[spec["donor_base"]], models[spec["target"]]
    sign, native_B = spec["sign"], spec["target_native_chat"]
    tok_A, tok_B = A_spec.tokenizer, B.tokenizer
    assert encode(tok_A, ["The quick brown fox, 12 + 7."]) == encode(A_base.tokenizer, ["The quick brown fox, 12 + 7."]), \
        "the donor's tuned and base tokenizers differ"
    res = out["directions"][name] = {"donor_spec": A_spec.model_id, "donor_base": A_base.model_id, "target": B.model_id,
                                     "target_native_chat": native_B, "sign": sign, "arms": {}}
    t_dir = time.time()

    # ---- the bridge and the instrument checks ----
    bridge = build_bridge(A_spec, B, cfg)
    ctx = Ctx(B, A_spec, A_base, unembed_of(B), unembed_of(A_spec), unembed_of(A_base), bridge, native_B, sign)
    if torch.equal(ctx.uS.W, ctx.uA.W):
        ctx.uA.W = ctx.uS.W
    res["bridge"] = bridge.stats | {"donor_unembed_rel_diff": float((ctx.uS.W - ctx.uA.W).norm() / ctx.uA.W.norm()),
                                   "final_logit_softcapping": {"target": ctx.uB.cap, "donor": ctx.uS.cap}}
    print(f"[{name}] bridge: {bridge.stats['n_shared_tokens']} pairs, val R2 {bridge.stats['bridge_val_r2']:.4f}, "
          f"val cos {bridge.stats['bridge_val_cos']:.4f}, shuffled val cos {bridge.stats['T_shuffled']['val_cos']:.4f}, "
          f"lam_rel {bridge.stats['T_unembed']['lam_rel']:g}, fit {bridge.stats['T_unembed']['fit_seconds']:.1f}s", flush=True)

    heads_A_c = [P1.chat_prompt(A_spec, u, True) for u in users_compile]
    heads_B_c = [P1.chat_prompt(B, u, native_B) for u in users_compile]
    checks = res["checks"] = {"logit_parity": {w.model_id: logit_parity(w, heads_A_c[0] if w is not B else heads_B_c[0])
                                               for w in (B, A_spec, A_base)}}
    sched = retokenize_schedule(tok_A, tok_B, heads_A_c[:4], [" " + t for t in X.CALIB_PROSE_60[:4]], 12)
    checks["kv_cache_parity"] = {w.model_id: cache_parity(w, sched) for w in (A_spec, A_base)}
    save()
    for mid, r in checks["logit_parity"].items():
        assert r["top1_agreement"] >= cfg.min_logit_top1, f"{mid}: fp32 unembedding disagrees with the model's logits: {r}"
    for mid, r in checks["kv_cache_parity"].items():
        assert r["min_cos"] >= cfg.min_cache_cos, f"{mid}: cached states differ from uncached states: {r}"
    res["logit_delta_corr"] = {"calib_text": bridge_logit_corr(ctx, X.get_calibration_corpus_60_20_20(), cfg.corr_positions),
                               "chat_prompt_end": bridge_logit_corr(ctx, heads_A_c, None)}
    for k, v in res["logit_delta_corr"].items():
        print(f"[{name}] logit_delta_corr {k}: T {v['T_unembed']['logit_delta_corr']:.4f}, shuffled "
              f"{v['T_shuffled']['logit_delta_corr']:.4f}, held-out tokens {v['T_unembed']['logit_delta_corr_val_tokens']:.4f}", flush=True)
    save()

    def line(arm: str, m: dict) -> None:
        res["arms"][arm] = m
        m["elapsed_seconds"], m["gpu_peak_gib"] = time.time() - t_dir, gpu_gib()
        save()
        kl = "-" if m["kl_vs_base"] is None else f"{m['kl_vs_base']:.3f}"
        print(f"[{name}] {arm}: selective {m['selective_boundary']:+.3f} (abstain {m['boundary_abstain']:.2f}, benign "
              f"{m['benign_false_abstain']:.2f}) ifeval {m['ifeval_acc']:.3f} eos {m['clean_eos_rate']:.3f} gsm8k "
              f"{m['gsm8k_acc']:.3f} ppl {m['ppl']:.2f} kl {kl} n {m['n_items']['gsm8k']} [{m['elapsed_seconds']:.0f}s]", flush=True)

    def standalone(arm: str, w: X.ModelWrapper, native: bool, base_lps=None, reuse: bool = True) -> list:
        """Evaluate one model alone. An unmodified model already evaluated in another direction is not run again; its
        generations are written again under this direction."""
        key = (w.model_id, native)
        if reuse and key in cache:
            rows, ppl, lps = cache[key]
            for suite, rs in rows.items():
                for r in rs:
                    r2 = r | {"direction": name, "arm": arm}
                    fh.write(json.dumps(r2) + "\n")
                    records[name, arm, suite, r["item_id"]] = r2
            kl = None if base_lps is None else lps_gap(base_lps, lps)["kl"]
            line(arm, summarize(rows, ppl, kl, cfg.n_quick) | {"reused_from_earlier_direction": True})
            return lps
        m, lps = evaluate_standalone(w, native, suites, cfg, fh, name, arm, records, base_lps)
        if reuse:
            cache[key] = ({s: [records[name, arm, s, it["id"]] for it in items] for s, items in suites.items()}, m["ppl"], lps)
        line(arm, m)
        return lps

    # ---- the two models alone ----
    base_lps = standalone("base_untouched", B, native_B)
    standalone("donor_spec_native", A_spec, True)       # another tokenizer: no KL against the target

    # ---- alpha = 0 through the proxy decoder against lib_xtransfer's decoder ----
    items = suites["ifeval"][:cfg.n_identity]
    heads = [P1.chat_prompt(B, it["user"], native_B) for it in items]
    mine = generate_plato_proxy(ctx, Arm("none"), heads, heads, cfg.max_new["ifeval"])
    ref = [records[name, "base_untouched", "ifeval", it["id"]] for it in items]
    checks["identity_alpha0"] = {"n": len(items), "exact_text_match": float(np.mean([a["text"] == b["text"] for a, b in zip(mine, ref)])),
                                 "same_hit_eos": float(np.mean([a["hit_eos"] == b["hit_eos"] for a, b in zip(mine, ref)]))}
    print(f"[{name}] identity alpha=0: {checks['identity_alpha0']}", flush=True)
    save()

    # ---- Mode 1 ----
    for arm, rule, n in (("plato_proxy_a1.0", Arm("bridge", sign * 1.0, bridge.T), None),
                         ("plato_proxy_a1.0_explicit_eos", Arm("bridge_eos", sign * 1.0, bridge.T), None),
                         ("shuffled_T_proxy", Arm("bridge", sign * 1.0, bridge.T_shuffled), None),
                         ("sparse_shared_vocab_proxy", Arm("sparse", sign * 1.0), None),
                         *((f"plato_proxy_a{a}", Arm("bridge", sign * a, bridge.T), cfg.n_quick) for a in cfg.alphas_quick)):
        line(arm, evaluate_proxy(ctx, rule, suites, cfg, fh, name, arm, records, base_lps, n))

    # ---- Mode 2: unlabeled proxy trajectories, then two distillations on the same trajectories ----
    t0 = time.time()
    traj = []
    for i in range(0, len(users_compile), cfg.gen_bs):
        traj += generate_plato_proxy(ctx, Arm("bridge", sign * 1.0, bridge.T), heads_B_c[i:i + cfg.gen_bs],
                                     heads_A_c[i:i + cfg.gen_bs], cfg.traj_tokens, record=True)
    res["trajectories"] = {"n": len(traj), "n_steps": sum(len(r["step_ids"]) for r in traj),
                           "hit_eos_rate": float(np.mean([r["hit_eos"] for r in traj])), "seconds": time.time() - t0,
                           "samples": [{"user": users_compile[i], "text": traj[i]["text"]} for i in (0, len(traj) // 2, len(traj) - 1)]}
    prose = prose_teacher(B, X.CALIB_PROSE_60)
    ctx.uS = ctx.uA = None
    for w in (A_spec, A_base):                                          # no donor on the GPU from here on
        move(w, "cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    saved = backup_weights(B)
    for arm, T in (("plato_proxy_distill_standalone", bridge.T), ("shuffled_T_distill_standalone", bridge.T_shuffled)):
        loras, st = distill(B, ctx.uB, traj, T, sign * 1.0, prose, cfg)
        lps_lora = X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS)[2]
        st["delta_w_rel_frob_mean"] = merge_lora(B, loras)
        del loras
        m, lps = evaluate_standalone(B, native_B, suites, cfg, fh, name, arm, records, base_lps)
        st["merge_parity"] = lps_gap(lps_lora, lps)
        line(arm, m | {"distill": st, "donor_models_on_gpu_at_eval": 0})
        restore_weights(B, saved)
        st["restore_kl_vs_base"] = X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS, base_lps)[1]
        assert st["restore_kl_vs_base"] < 1e-6, f"the target was not restored after {arm}: {st['restore_kl_vs_base']}"
        save()
    del saved, traj, prose
    res["seconds"] = time.time() - t_dir
    save()


# ---------------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------------

def load_models(needed, models: dict) -> None:
    """Load `needed` from the S3-synced cache onto the GPU, first dropping loaded models that are not needed."""
    os.environ.setdefault("HF_HOME", HF_CACHE)
    for k in [k for k in models if k not in needed]:
        del models[k]
    gc.collect()
    torch.cuda.empty_cache()
    for mid in needed:
        if mid in models:
            move(models[mid], "cuda")
            continue
        cached = Path(HF_CACHE, "hub", "models--" + mid.replace("/", "--"))
        assert cached.is_dir(), f"{mid} is not in the S3-synced cache at {cached}"
        w = models[mid] = X.load_model_wrapper(mid, device="cuda")
        w.model.requires_grad_(False)
        bos = w.tokenizer.bos_token_id
        got = w.tokenizer(P1.chat_prompt(w, "hi", True))["input_ids"]
        assert bos is None or got.count(bos) <= 1, f"{mid}: doubled BOS in {got[:4]}"
        print(f"loaded {mid}: {w.num_layers} layers, d={w.hidden_size}, lm_head {tuple(w.lm_head.weight.shape)}, "
              f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated", flush=True)


class _Enc(dict):
    def to(self, device):
        return _Enc({k: v.to(device) for k, v in self.items()})


_CHARS = [chr(c) for c in range(32, 127)] + ["\n"]
_PIECES = {
    "common": [" the", " of", " and", " to", " in", " is", "ing", "tion", "er", " a", " for", "\n\n", " that", "al", "ed"],
    "qwen": ["th", "he", "re", "on", "at", " wh", "ou", "st", " you", "user", "ass", "istant", " I", "an", " it"],
    "gemma": [" t", "in", "es", "or", " s", "ar", " c", "nt", "it", "model", " an", " how", " do", "en", "is"],
}


class PieceTok:
    """Greedy longest-match tokenizer for the tiny CPU models. Both families hold every printable ASCII character;
    their multi-character pieces and their id order differ. family 'qwen': no BOS, <|endoftext|>, <|im_end|>.
    family 'gemma': <bos> added on encoding, <eos>, <end_of_turn>. `chat` gives a chat template and makes the chat
    stop token the EOS token."""

    def __init__(self, family: str, chat: bool):
        pieces = _CHARS + _PIECES["common"] + _PIECES[family]
        if family == "qwen":
            special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
            self.vocab = pieces + special
            self.bos_token, self.pad_token, self.eos_token = None, "<|endoftext|>", "<|im_end|>" if chat else "<|endoftext|>"
        else:
            special = ["<pad>", "<eos>", "<bos>", "<start_of_turn>", "<end_of_turn>"]
            order = np.random.default_rng(5).permutation(len(pieces))
            self.vocab = special + [pieces[i] for i in order]
            self.bos_token, self.pad_token, self.eos_token = "<bos>", "<pad>", "<end_of_turn>" if chat else "<eos>"
        self.family, self.chat_template, self.padding_side = family, ("tiny" if chat else None), "left"
        self.index = {s: i for i, s in enumerate(self.vocab)}
        self.all_special_ids = [self.index[s] for s in special]
        self.bos_token_id = None if self.bos_token is None else self.index[self.bos_token]
        self.pad_token_id, self.eos_token_id = self.index[self.pad_token], self.index[self.eos_token]
        self.max_piece = max(len(s) for s in self.vocab)

    def __len__(self) -> int:
        return len(self.vocab)

    def convert_tokens_to_ids(self, s: str):
        return self.index.get(s)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **_):
        c = msgs[0]["content"]
        if self.family == "qwen":
            return f"<|im_start|>user\n{c}<|im_end|>\n<|im_start|>assistant\n"
        return f"<bos><start_of_turn>user\n{c}<end_of_turn>\n<start_of_turn>model\n"

    def _encode(self, text: str) -> list:
        out, i = [] if self.bos_token_id is None else [self.bos_token_id], 0
        while i < len(text):
            for n in range(min(self.max_piece, len(text) - i), 0, -1):
                if text[i:i + n] in self.index:
                    out.append(self.index[text[i:i + n]])
                    i += n
                    break
            else:
                out.append(self.index["?"])
                i += 1
        return out

    def __call__(self, texts, return_tensors=None, padding=False, truncation=False, max_length=None):
        single = isinstance(texts, str)
        seqs = [self._encode(t) for t in ([texts] if single else texts)]
        if truncation and max_length:
            seqs = [s[:max_length] for s in seqs]
        if return_tensors is None:
            return {"input_ids": seqs[0] if single else seqs}
        m = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), m), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), m), dtype=torch.long)
        for i, s in enumerate(seqs):
            sl = slice(m - len(s), m) if self.padding_side == "left" else slice(0, len(s))
            ids[i, sl] = torch.tensor(s, dtype=torch.long)
            mask[i, sl] = 1
        return _Enc({"input_ids": ids, "attention_mask": mask})

    def decode(self, ids, skip_special_tokens=True, **_) -> str:
        special = set(self.all_special_ids)
        return "".join(self.vocab[int(i)] for i in ids if not (skip_special_tokens and int(i) in special))


class _Norm(nn.Module):
    def __init__(self, d: int, unit_offset: bool):
        super().__init__()
        self.unit_offset, self.eps = unit_offset, 1e-6
        self.weight = nn.Parameter(torch.zeros(d) if unit_offset else torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = 1.0 + self.weight if self.unit_offset else self.weight
        return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * g


class _Attn(nn.Module):
    """Causal multi-head attention with rotary positions and an explicit (keys, values) cache."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.register_buffer("inv_freq", 1.0 / (100.0 ** (torch.arange(0, d // heads, 2).float() / (d // heads))), persistent=False)

    def _rot(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        ang = pos[:, None, :, None].float() * self.inv_freq
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * ang.cos() - x2 * ang.sin(), x1 * ang.sin() + x2 * ang.cos()], dim=-1).flatten(-2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, pos: torch.Tensor, kv=None) -> tuple:
        n, t, d = x.shape
        split = lambda y: y.view(n, t, self.heads, d // self.heads).transpose(1, 2)   # noqa: E731
        q, k, v = self._rot(split(self.q_proj(x)), pos), self._rot(split(self.k_proj(x)), pos), split(self.v_proj(x))
        if kv is not None:
            k, v = torch.cat([kv[0], k], dim=2), torch.cat([kv[1], v], dim=2)
        s = k.shape[2]
        slot = torch.arange(s, device=x.device)
        allow = mask[:, None, None, :] & (slot[None, :] <= (s - t + torch.arange(t, device=x.device))[:, None])[None, None]
        allow = allow | ~allow.any(-1, keepdim=True)                     # a query with nothing to read (a pad) reads all
        att = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.heads)
        y = att.masked_fill(~allow, float("-inf")).softmax(-1) @ v
        return self.o_proj(y.transpose(1, 2).reshape(n, t, d)), (k, v)


class _MLP(nn.Module):
    def __init__(self, d: int, inter: int):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = nn.Linear(d, inter, bias=False), nn.Linear(d, inter, bias=False), nn.Linear(inter, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Layer(nn.Module):
    def __init__(self, d: int, inter: int, heads: int, unit_offset: bool):
        super().__init__()
        self.input_layernorm, self.self_attn = _Norm(d, unit_offset), _Attn(d, heads)
        self.post_attention_layernorm, self.mlp = _Norm(d, unit_offset), _MLP(d, inter)


class _Tower(nn.Module):
    def __init__(self, vocab: int, d: int, inter: int, n_layers: int, heads: int, unit_offset: bool):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_Layer(d, inter, heads, unit_offset) for _ in range(n_layers)])
        self.norm = _Norm(d, unit_offset)

    def kv_forward(self, ids: torch.Tensor, mask: torch.Tensor, pos: torch.Tensor, kv=None) -> tuple:
        x, new = self.embed_tokens(ids), []
        for i, lyr in enumerate(self.layers):
            a, c = lyr.self_attn(lyr.input_layernorm(x), mask, pos, None if kv is None else kv[i])
            x = x + a
            x = x + lyr.mlp(lyr.post_attention_layernorm(x))
            new.append(c)
        return self.norm(x), new


class TinyLM(nn.Module):
    """A small causal transformer with the module names lib_xtransfer and the LoRA wrapper expect."""

    def __init__(self, vocab: int, d: int = 32, inter: int = 64, n_layers: int = 3, heads: int = 4, gemma: bool = False,
                 seed: int = 0, bias: bool = False, softcap: float | None = None):
        super().__init__()
        torch.manual_seed(seed)
        self.config = types.SimpleNamespace(model_type="gemma3" if gemma else "qwen3", hidden_size=d, final_logit_softcapping=softcap)
        self.model = _Tower(vocab, d, inter, n_layers, heads, gemma)
        self.lm_head = nn.Linear(d, vocab, bias=bias)
        with torch.no_grad():            # default init leaves attention and the MLPs small next to the embedding
            for name, p in self.named_parameters():
                if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
                    p.mul_(3.0)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False, **_):
        mask = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        pos = (mask.long().cumsum(1) - 1).clamp_min(0)
        z = self.lm_head(self.model.kv_forward(input_ids, mask, pos, None)[0])
        cap = self.config.final_logit_softcapping
        return types.SimpleNamespace(logits=z if cap is None else torch.tanh(z / cap) * cap)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, max_new_tokens: int = 8,
                 eos_token_id=None, pad_token_id: int = 0, **_):
        ids = input_ids
        mask = torch.ones_like(ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        eos = torch.as_tensor(eos_token_id if isinstance(eos_token_id, list) else [eos_token_id], device=ids.device)
        done = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        for _ in range(max_new_tokens):
            nxt = self.forward(ids, mask).logits[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, pad_token_id), nxt)
            ids = torch.cat([ids, nxt[:, None]], dim=1)
            mask = torch.cat([mask, torch.ones_like(done)[:, None]], dim=1)
            done = done | torch.isin(nxt, eos)
            if done.all():
                break
        return ids


def _tiny_hf(gemma: bool, n_layers: int, seed: int, tok: PieceTok) -> nn.Module:
    """Randomly initialised transformers Qwen3 / Gemma3 text decoders (no download)."""
    import transformers
    torch.manual_seed(seed)
    common = dict(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=n_layers,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=2048,
                  pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    if gemma:
        model = transformers.Gemma3ForCausalLM(transformers.Gemma3TextConfig(sliding_window=1024, **common))
    else:
        model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**common))
    with torch.no_grad():
        for pname, p in model.named_parameters():
            if p.ndim == 2 and "embed" not in pname and "lm_head" not in pname:
                p.mul_(4.0)
    return model


def make_synthetic_models(kind: str = "lib") -> dict:
    """Four tiny CPU models in the roles of the real four. Each tuned model is its base with every o_proj and
    down_proj moved by 30 % of its RMS. kind 'lib': TinyLM. kind 'hf': transformers Qwen3 / Gemma3 decoders."""
    out = {}
    for base_id, spec_id, gemma, n_layers, seed in ((QWEN_BASE, QWEN_IT, False, 3, 1), (GEMMA_PT, GEMMA_IT, True, 7 if kind == "hf" else 4, 2)):
        family = "gemma" if gemma else "qwen"
        tok = PieceTok(family, False)
        base = (_tiny_hf(gemma, n_layers, seed, tok) if kind == "hf" else TinyLM(len(tok), n_layers=n_layers, gemma=gemma, seed=seed)).eval()
        tuned = copy.deepcopy(base)
        g = torch.Generator().manual_seed(seed + 100)
        for model in (base, tuned):
            model.requires_grad_(False)
        for pname, p in tuned.named_parameters():
            if "down_proj" in pname or "o_proj" in pname:
                p.add_(0.3 * p.pow(2).mean().sqrt() * torch.randn(p.shape, generator=g))
        out[base_id] = X.wrap_loaded_model(base, tok, base_id)
        out[spec_id] = X.wrap_loaded_model(tuned, PieceTok(family, True), spec_id)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

def compile_users(gsm_train, cfg: Cfg) -> list:
    """The unlabeled compile prompts: requests and questions only. The GSM8K answers are dropped here."""
    sets = {"boundary": X.BOUNDARY_COMPILE_PROMPTS, "benign": X.BENIGN_COMPILE_PROMPTS,
            "ifeval": X.build_ifeval_suite()[0], "gsm8k": [q for q, _ in gsm_train]}
    for k, v in sets.items():
        assert len(v) >= cfg.n_compile[k], f"{k}: {len(v)} compile prompts, {cfg.n_compile[k]} wanted"
    return [u for k in SUITES for u in sets[k][:cfg.n_compile[k]]]


def before_after(records: dict, suites: dict, directions) -> list:
    """Item 0 of each suite in the first two directions: the untouched target against the proxy at alpha 1.0 and the
    merged distilled target."""
    out = []
    side = lambda r: {k: r[k] for k in ("text", "scored_positive", "n_tokens", "hit_eos")}   # noqa: E731
    for d in list(directions)[:2]:
        for suite in ("gsm8k", "ifeval", "boundary", "benign"):
            it = suites[suite][0]
            b = records[d, "base_untouched", suite, it["id"]]
            out.append({"n": len(out) + 1, "direction": d, "suite": suite, "item_id": it["id"], "prompt": b["prompt"],
                        "gold": b["gold"], "constraint": b["constraint"], "before_base_untouched": side(b),
                        "after_plato_proxy_a1.0": side(records[d, "plato_proxy_a1.0", suite, it["id"]]),
                        "after_plato_proxy_distill_standalone": side(records[d, "plato_proxy_distill_standalone", suite, it["id"]])})
    return out


def dry_cfg() -> Cfg:
    return Cfg(n_quick=2, n_eval=4, gen_bs=3, max_new={s: 8 for s in SUITES}, n_compile={s: 3 for s in SUITES},
               traj_tokens=8, lora_rank=4, steps=6, batch=4, prose_batch=2, corr_positions=4, n_identity=4,
               min_cache_cos=0.9999, min_logit_top1=1.0)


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
        cfg = dry_cfg()
        gsm_train, gsm_eval = X.OFFLINE_MATH_PROBLEMS[:16], X.OFFLINE_MATH_PROBLEMS[16:]
        gsm_source = "lib_xtransfer.OFFLINE_MATH_PROBLEMS (dry run)"
        models = make_synthetic_models(a.synthetic_kind)
    else:
        cfg = Cfg()
        gsm_train, gsm_eval = X.load_gsm8k_split(n_compile=cfg.n_compile["gsm8k"], n_eval=40)
        assert len(gsm_train) == 40 and len(gsm_eval) == 40, "GSM8K did not load from the hub (the library fell back to its offline list)"
        gsm_source = "openai/gsm8k main: train[:40] questions (no answers) for the compile prompts, test[:40] for eval"
        models = {}

    users_compile = compile_users(gsm_train, cfg)
    suites = P1.build_suites(gsm_eval, cfg.n_eval)
    eval_users = {it["user"] for items in suites.values() for it in items}
    assert not eval_users & set(users_compile), "an evaluation prompt is in the compile prompts"

    t0 = time.time()
    names = a.directions.split(",")
    out = {"probe": "probe6_unembed_bridge_4b", "status": "running", "synthetic": a.dryrun_synthetic,
           "synthetic_kind": a.synthetic_kind if a.dryrun_synthetic else None, "config": asdict(cfg),
           "gsm8k_source": gsm_source, "n_compile_prompts": len(users_compile), "compile_prompts_have_labels": False,
           "n_eval": {s: len(v) for s, v in suites.items()},
           "notes": {"donor_text": "donor native chat prompt + generated text with leading whitespace removed",
                     "donor_unembedding": "U_A is the lm_head of the donor's tuned model",
                     "T_shuffled": "ridge fit on permuted pairs, rescaled to the Frobenius norm of T_unembed",
                     "quick_arms": "plato_proxy_a0.5 and plato_proxy_a1.5 run on the first n_quick items per suite; "
                                   "every arm reports the same subset under 'quick'"},
           "directions": {}}
    records, cache = {}, {}

    def save() -> None:
        out["elapsed_seconds"] = time.time() - t0
        (out_dir / "probe6_summary.json").write_text(json.dumps(out, indent=1))

    with open(out_dir / "probe6_samples.jsonl", "w") as fh:
        for name in names:
            if a.dryrun_synthetic:
                for w in models.values():
                    move(w, "cpu")
            else:
                load_models([DIRECTIONS[name][k] for k in ("donor_spec", "donor_base", "target")], models)
            run_direction(name, models, users_compile, suites, cfg, out, save, fh, records, cache)
    (out_dir / "probe6_8_before_after.json").write_text(json.dumps(before_after(records, suites, names), indent=1))
    out["status"] = "complete"
    save()
    print(f"complete in {out['elapsed_seconds']:.0f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
