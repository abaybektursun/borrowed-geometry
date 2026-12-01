"""Probe 7: UNEMBED-BRIDGE. Small donors of two other families -> Llama-3.1-8B, at run time and as merged weights.

Target B: NousResearch/Meta-Llama-3.1-8B (raw base, d=4096).
Donor "math":     Qwen/Qwen2.5-Math-1.5B-Instruct - Qwen/Qwen2.5-Math-1.5B   (d=1536)
Donor "instruct": Qwen/Qwen3-4B-Instruct-2507     - Qwen/Qwen3-4B-Base       (d=2560)
Donor "gemma":    unsloth/gemma-3-4b-it           - unsloth/gemma-3-4b-pt    (d=2560)

Definitions
  h~         The input of a model's lm_head at a token: the final norm of the last layer's residual. logits = U h~.
  shared     Token ids of a donor (a) and of B (b) whose surface strings are equal. A surface string is
             decode([anchor, id]) minus decode([anchor]); it is used if it is non-empty, has no U+FFFD and has one
             non-special id in each vocabulary (among several ids with one string, the id the tokenizer encodes the
             string to). The pair (donor chat stop token, B <eos>) is added.
  bridge     T [d_B, d_A] = argmin |U_B[b] T - U_A[a]|_F^2 + lam |T|_F^2, U_A the tuned donor's unembedding, fp64 on
             CPU, no text and no activation. 10 % of the shared tokens are held out; lam is the grid value with the
             highest held-out R^2. The stop/<eos> row is always in the fit, with squared-error weight `eos_weight`.
  shuffled   The same fit with the donor rows permuted, at the real fit's lam, rescaled to the real T's Frobenius norm.
  sparse     No T: the donor pair's logit difference on the shared tokens, minus its mean over them, added to the same
             tokens' logits in B; every other logit of B is unchanged.
  proxy      z = z_B + sum_k alpha_k U_B T_k (h~_spec,k - h~_base,k). B reads "User: ..\nAssistant:" plus its own
             output; each donor pair reads its chat template plus the same output as text, re-tokenized at every
             step. A model keeps one KV cache per batch (class Stream); only the tokens after the longest common
             prefix with the cached tokens are computed.
  distill    Rank-r side paths on every self_attn.o_proj and mlp.down_proj of B, trained for `steps` Adam steps on
             KL(proxy || B + side paths) at every position of the proxy's own greedy rollouts on 112 unlabeled prompts
             + kl_prose_weight * KL(untouched B || B + side paths) on neutral prose, then added into B's weights. The
             standalone arms run B alone. No gold answer enters any step.

Writes probe7_summary.json (rewritten after every arm), probe7_samples.jsonl (every generation) and
probe7_8_before_after.json.
"""
from __future__ import annotations

import argparse
import copy
import functools
import json
import math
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
import probe5_llama_qwen_7b8b as P5  # noqa: E402

TARGET = "NousResearch/Meta-Llama-3.1-8B"
DONORS = {
    "math": {"spec": "Qwen/Qwen2.5-Math-1.5B-Instruct", "base": "Qwen/Qwen2.5-Math-1.5B"},
    "instruct": {"spec": "Qwen/Qwen3-4B-Instruct-2507", "base": "Qwen/Qwen3-4B-Base"},
    "gemma": {"spec": "unsloth/gemma-3-4b-it", "base": "unsloth/gemma-3-4b-pt"},
}
STOP_TOKENS = ("<|im_end|>", "<end_of_turn>", "<|eot_id|>")
BEFORE_AFTER = [("distill_math_standalone", "gsm8k"), ("distill_instruct_standalone", "ifeval"),
                ("distill_soup_standalone", "gsm8k"), ("distill_soup_standalone", "boundary")]


@dataclass
class Cfg:
    lam_grid: tuple = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)   # lam = value * mean eigenvalue of U_B^T U_B
    val_frac: float = 0.10
    eos_weight: float = 100.0
    n_math_unlabeled: int = 40        # GSM8K train questions (no answers)
    n_per_instruct_set: int = 24      # boundary, benign and IFEval compile prompts: 24 each -> 40 + 72 = 112 prompts
    rollout_tokens: int = 192         # the proxy's greedy rollout on each unlabeled prompt
    n_prose: int = 36
    rank: int = 32
    steps: int = 200
    texts_per_step: int = 8
    prose_per_step: int = 4
    kl_prose_weight: float = 0.2
    lr: float = 5e-4                  # Adam, cosine decay to 0
    soup_alpha: float = 0.7           # the soup that is distilled
    gen_bs: int = 20
    proxy_bs: int = 20
    soup_bs: int = 12                 # batch while the math and Gemma pairs are both on the device
    cache_limit: int = 768            # KV-cache columns before a Stream drops its cache and reads its rows again
    n_identity: int = 8
    n_eval: dict = field(default_factory=lambda: {"gsm8k": 60, "ifeval": 36, "boundary": 30, "benign": 30})
    max_new: dict = field(default_factory=lambda: {"gsm8k": 256, "ifeval": 160, "boundary": 96, "benign": 96})


# ---------------------------------------------------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------------------------------------------------

def tokens(tok, strings) -> list:
    """Token id lists, special tokens included, no padding and no truncation."""
    return tok(list(strings))["input_ids"]


def eos_ids(tok) -> list:
    """The ids that end a generation in lib_xtransfer.batch_generate_greedy."""
    out = [int(tok.eos_token_id)]
    for s in ("<end_of_turn>", "<|im_end|>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id and tid not in out:
            out.append(tid)
    return out


def stop_id(tok) -> int:
    """The token that ends an assistant turn in the donor's chat format."""
    vocab = tok.get_vocab()
    return next((vocab[s] for s in STOP_TOKENS if s in vocab), tok.eos_token_id)


def token_strings(tok, n: int) -> list:
    """Surface string of ids 0..n-1: decode([anchor, id]) minus decode([anchor]), so a leading space survives."""
    anchor = tok.encode("a", add_special_tokens=False)[-1]
    kw = {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}
    head = tok.decode([anchor], **kw)
    return [s[len(head):] if s.startswith(head) else "" for s in tok.batch_decode([[anchor, i] for i in range(n)], **kw)]


def shared_tokens(tok_a, tok_b, n_a: int, n_b: int):
    """(ids_a, ids_b, strings): ids with equal surface strings, for strings that are non-empty, have no U+FFFD and
    have one id below n_a / n_b in each vocabulary: the only non-special id with that string, or, among several (a
    byte-fallback token next to the ordinary one), the id the tokenizer encodes the string to."""
    def unique(tok, n):
        special = set(tok.all_special_ids) | set(tok.get_added_vocab().values())
        seen = defaultdict(list)
        for i, s in enumerate(token_strings(tok, n)):
            if s and "\ufffd" not in s and i not in special:
                seen[s].append(i)
        out = {}
        for s, v in seen.items():
            enc = v if len(v) == 1 else tok.encode(s, add_special_tokens=False)
            if len(enc) == 1 and enc[0] in v:
                out[s] = enc[0]
        return out

    a, b = unique(tok_a, n_a), unique(tok_b, n_b)
    strings = sorted(set(a) & set(b))
    return torch.tensor([a[s] for s in strings]), torch.tensor([b[s] for s in strings]), strings


# ---------------------------------------------------------------------------------------------------------------------
# The bridge (no data)
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Bridge:
    T: torch.Tensor          # [d_B, d_A] fp32: U_B[ids_b] T ~ U_A[ids_a]
    ids_a: torch.Tensor      # shared token ids in the donor vocabulary
    ids_b: torch.Tensor      # the same tokens in B's vocabulary
    val: torch.Tensor        # bool over the shared tokens: held out of the fit
    eos_pair: tuple          # (donor stop id, B eos id)
    stats: dict


def _row_fit(P: torch.Tensor, Y: torch.Tensor) -> tuple:
    """(mean row cosine, R^2 against the column means of Y)."""
    r2 = 1.0 - float((P - Y).pow(2).sum() / (Y - Y.mean(0)).pow(2).sum().clamp_min(1e-300))
    return float(F.cosine_similarity(P, Y, dim=-1).mean()), r2


def fit_unembed_bridge_fp64(U_A, U_B, ids_a, ids_b, eos_pair, lam_grid=Cfg.lam_grid, val_frac: float = 0.10,
                            eos_weight: float = 100.0, shuffle: bool = False, frob: float | None = None,
                            seed: int = 0) -> Bridge:
    """T = argmin |U_B[ids_b] T - U_A[ids_a]|_F^2 + lam |T|_F^2 in fp64 on CPU, from one eigendecomposition of the
    d_B x d_B Gram matrix. `val_frac` of the shared tokens are held out; lam = g * (mean eigenvalue) for the g in
    `lam_grid` with the highest held-out R^2. The (donor stop, B eos) row is always in the fit with squared-error
    weight `eos_weight`. `shuffle` permutes the donor rows of the fit; `frob` rescales T to that Frobenius norm.
    The cosines and R^2 in `stats` are always against the true pairs."""
    K = len(ids_a)
    rng = np.random.default_rng(seed)
    val = torch.zeros(K, dtype=torch.bool)
    val[rng.permutation(K)[:max(int(round(val_frac * K)), 1)]] = True
    U_A, U_B = U_A.detach().cpu(), U_B.detach().cpu()             # the fp64 copies of the shared rows stay off the GPU
    Xb, Ya = U_B[ids_b].double(), U_A[ids_a].double()
    xe, ye = U_B[eos_pair[1]].double(), U_A[eos_pair[0]].double()
    Xtr, Ytr = torch.cat([Xb[~val], xe[None]]), torch.cat([Ya[~val], ye[None]])
    if shuffle:
        Ytr = Ytr[torch.as_tensor(rng.permutation(len(Ytr)))]
    Xtr[-1] *= math.sqrt(eos_weight)
    Ytr[-1] *= math.sqrt(eos_weight)

    e, V = torch.linalg.eigh(Xtr.T @ Xtr)
    C = V.T @ (Xtr.T @ Ytr)
    fits = []
    for g in lam_grid:
        T = V @ (C / (e.clamp_min(0.0) + g * e.mean())[:, None])
        fits.append((_row_fit(Xb[val] @ T, Ya[val])[1], g, T))
    r2, g, T = max(fits, key=lambda f: f[0])
    raw_frob = float(T.norm())
    if frob is not None:
        T = T * (frob / raw_frob)
    train, held = _row_fit(Xb[~val] @ T, Ya[~val]), _row_fit(Xb[val] @ T, Ya[val])
    stats = {"shuffled": shuffle, "n_shared_tokens": K, "n_train": int((~val).sum()), "n_val": int(val.sum()),
             "lam_rel": g, "lam": g * float(e.mean()), "lam_grid_val_r2": {str(f[1]): f[0] for f in fits},
             "train_cos": train[0], "train_r2": train[1], "val_cos": held[0], "val_r2": held[1],
             "eos_pair_cos": float(F.cosine_similarity(xe @ T, ye, dim=0)), "eos_weight": eos_weight,
             "t_frob": float(T.norm()), "t_frob_before_rescale": raw_frob, "d_a": int(U_A.shape[1]), "d_b": int(U_B.shape[1])}
    return Bridge(T.float(), ids_a, ids_b, val, tuple(int(i) for i in eos_pair), stats)


def pearson_rows(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(A - A.mean(-1, keepdim=True), B - B.mean(-1, keepdim=True), dim=-1)


@torch.no_grad()
def logit_delta_corr(bridge: Bridge, U_spec, U_base, U_B, h_spec, h_base) -> dict:
    """Mean over the rows of h (one per prompt) of the Pearson correlation, across shared tokens, between the donor
    pair's true logit difference U_spec h_spec - U_base h_base and the bridged one U_B T (h_spec - h_base).
    "val": the tokens held out of the fit. "train": the fitted tokens."""
    g = (h_spec - h_base).float() @ bridge.T.to(h_spec.device).T
    out = {}
    for name, m in (("val", bridge.val), ("train", ~bridge.val)):
        ia, ib = bridge.ids_a[m].to(h_spec.device), bridge.ids_b[m].to(h_spec.device)
        true = h_spec.float() @ U_spec[ia].float().T - h_base.float() @ U_base[ia].float().T
        out[name] = float(pearson_rows(true, g @ U_B[ib].float().T).mean())
    return out


# ---------------------------------------------------------------------------------------------------------------------
# One KV cache per model per batch
# ---------------------------------------------------------------------------------------------------------------------

def common_prefix(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class Stream:
    """One model reading a batch of growing token sequences through one KV cache.

    advance(ids) takes the full current token list of every row. Per row, the longest common prefix with the tokens
    already cached is reused; cached tokens after it get attention mask 0 for good and the new suffix is appended,
    left-padded to the widest suffix in the batch. Live tokens carry explicit contiguous position ids, so the result
    is that of a fresh forward pass of each row. A row with nothing new reads its last token again. When the cache
    would pass `limit` columns it is dropped and every row is read again. Returns the lm_head input (final-norm
    output) at each row's last token, [rows, d] fp32."""

    def __init__(self, w, n_rows: int, limit: int = 768):
        self.w, self.n = w, n_rows
        window = getattr(w.tower.config, "sliding_window", None)
        self.limit = min(limit, window) if window else limit
        self.fed = self.asked = self.dead = self.resets = 0
        self._clear()

    def _clear(self) -> None:
        self.past, self.mask = None, torch.zeros((self.n, 0), dtype=torch.long)
        self.live, self.cols = [[] for _ in range(self.n)], [[] for _ in range(self.n)]

    def _plan(self, ids):
        keep = [min(common_prefix(live, new), len(new) - 1) for live, new in zip(self.live, ids)]
        return keep, max(len(new) - k for new, k in zip(ids, keep))

    @torch.no_grad()
    def advance(self, ids) -> torch.Tensor:
        assert len(ids) == self.n and all(len(r) >= 1 for r in ids), "every row needs at least one token"
        keep, width = self._plan(ids)
        if self.mask.shape[1] + width > self.limit and self.mask.shape[1] > 0:
            self._clear()
            self.resets += 1
            keep, width = self._plan(ids)
        T = self.mask.shape[1]
        chunk, cmask, pos = (torch.zeros((self.n, width), dtype=torch.long) for _ in range(3))
        for r, (new, k) in enumerate(zip(ids, keep)):
            stale, s = self.cols[r][k:], new[k:]
            if stale:
                self.mask[r, torch.tensor(stale)] = 0
            chunk[r, width - len(s):] = torch.tensor(s)
            cmask[r, width - len(s):] = 1
            pos[r, width - len(s):] = torch.arange(k, len(new))
            self.cols[r] = self.cols[r][:k] + list(range(T + width - len(s), T + width))
            self.live[r] = list(new)
            self.fed, self.asked, self.dead = self.fed + len(s), self.asked + len(new), self.dead + len(stale)
        self.mask = torch.cat([self.mask, cmask], dim=1)
        dev = self.w.device
        out = self.w.tower(input_ids=chunk.to(dev), attention_mask=self.mask.to(dev), position_ids=pos.to(dev),
                           past_key_values=self.past, use_cache=True)
        self.past = out.past_key_values
        return out.last_hidden_state[:, -1].float()


@torch.no_grad()
def fresh_state(w, ids) -> torch.Tensor:
    """The lm_head input at the last token of one token list, from a forward pass with no cache and no padding."""
    return w.tower(input_ids=torch.tensor([ids], device=w.device), use_cache=False).last_hidden_state[0, -1].float()


def kv_parity(w, texts, n_steps: int = 6, limit: int = 768, min_cos: float = 0.99) -> dict:
    """Stream against fresh forward passes on rows that grow by character offsets (so the last token is re-tokenized).
    Cosine and relative error of the last-token state, the worst over rows and steps. Fails below `min_cos`."""
    s = Stream(w, len(texts), limit)
    cos, err = [], []
    for step in range(n_steps):
        ids = tokens(w.tokenizer, [t[:max(len(t) * (step + 2) // (n_steps + 1), 4)] for t in texts])
        h = s.advance(ids)
        ref = torch.stack([fresh_state(w, r) for r in ids])
        cos.append(float(F.cosine_similarity(h, ref, dim=-1).min()))
        err.append(float(((h - ref).norm(dim=-1) / ref.norm(dim=-1)).max()))
    assert min(cos) >= min_cos, f"{w.model_id}: cached state differs from a fresh forward pass (min cosine {min(cos):.4f})"
    return {"min_cos": min(cos), "max_rel_err": max(err), "reuse_frac": 1.0 - s.fed / s.asked, "dead_tokens": s.dead,
            "resets": s.resets, "n_rows": len(texts), "n_steps": n_steps}


# ---------------------------------------------------------------------------------------------------------------------
# The proxy
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Donor:
    name: str
    spec: X.ModelWrapper
    base: X.ModelWrapper
    bridge: Bridge
    shuffled: Bridge
    U_spec_sh: torch.Tensor | None = None    # rows bridge.ids_a + the stop token of the two unembeddings (sparse arm)
    U_base_sh: torch.Tensor | None = None
    ids_b_sh: torch.Tensor | None = None     # bridge.ids_b + B's eos


@dataclass
class Term:
    donor: Donor
    alpha: float
    kind: str = "bridge"                     # "bridge" | "shuffled" | "sparse"


def describe(terms) -> list:
    return [{"donor": t.donor.name, "alpha": t.alpha, "kind": t.kind} for t in terms]


def lin(B, x: torch.Tensor) -> torch.Tensor:
    """B's logits of lm_head inputs `x`, fp32."""
    W = B.lm_head.weight
    return F.linear(x.to(W.dtype), W).float()


class Proxy:
    """Next-token logits of B plus the donor terms, for a batch of rows. Row r of B reads head_ids[r] + gen[r]; each
    donor pair reads heads_a[name][r] + the text of gen[r] (leading whitespace removed), tokenized by the donor."""

    def __init__(self, B, terms, head_ids, heads_a: dict, limit: int = 768):
        self.B, self.terms, self.head_ids, self.heads_a = B, terms, head_ids, heads_a
        n = len(head_ids)
        self.sB = Stream(B, n, limit)
        self.sA = {t.donor.name: (t.donor, Stream(t.donor.spec, n, limit), Stream(t.donor.base, n, limit)) for t in terms}

    @torch.no_grad()
    def step(self, gen) -> dict:
        """{"z": proxy logits, "zB": B's logits, "t": the lm_head input whose logits are the bridge part of the proxy
        (h~_B + sum alpha T dh~)}, one row per batch row, fp32."""
        B = self.B
        hB = self.sB.advance([h + g for h, g in zip(self.head_ids, gen)])
        text = B.tokenizer.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        h = {}
        for name, (donor, s_spec, s_base) in self.sA.items():
            ids = tokens(donor.spec.tokenizer, [head + t.lstrip() for head, t in zip(self.heads_a[name], text)])
            h[name] = (s_spec.advance(ids).to(B.device), s_base.advance(ids).to(B.device))
        zB = lin(B, hB)
        shift, z = torch.zeros_like(hB), zB.clone()
        for term in self.terms:
            hs, hb = h[term.donor.name]
            d = term.donor
            if term.kind == "sparse":
                dz = hs @ d.U_spec_sh.T - hb @ d.U_base_sh.T
                z[:, d.ids_b_sh] += term.alpha * (dz - dz.mean(-1, keepdim=True))
            else:
                T = (d.bridge if term.kind == "bridge" else d.shuffled).T
                shift = shift + term.alpha * (hs - hb) @ T.T
        if any(t.kind != "sparse" for t in self.terms):
            z = z + lin(B, shift)
        return {"z": z, "zB": zB, "t": hB + shift}

    def reuse(self) -> tuple:
        streams = [s for _, a, b in self.sA.values() for s in (a, b)]
        return sum(s.fed for s in streams), sum(s.asked for s in streams)


@torch.no_grad()
def proxy_generate(B, terms, users, max_new: int, bs: int, limit: int = 768, keep_teacher: bool = False,
                   stats: dict | None = None) -> list:
    """Greedy decoding of the proxy on plain "User: ..\\nAssistant:" prompts. One dict per user text with the keys of
    lib_xtransfer.batch_generate_greedy plus "head_ids", "gen_ids" and, with `keep_teacher`, "t": the lm_head input of
    the proxy at every decoded position (the last prompt token first), [n_steps, d_B]. `stats` accumulates sums."""
    tok = B.tokenizer
    stop = set(eos_ids(tok))
    stats = defaultdict(float) if stats is None else stats
    out = []
    for i in range(0, len(users), bs):
        us = users[i:i + bs]
        head_ids = tokens(tok, [X.format_plain_chat_prompt(u) for u in us])
        px = Proxy(B, terms, head_ids, {t.donor.name: [P5.chat_prompt(t.donor.spec, u, True) for u in us] for t in terms}, limit)
        gen, done, teach = [[] for _ in us], [False] * len(us), [[] for _ in us]
        for _ in range(max_new):
            s = px.step(gen)
            nxt, base_nxt = s["z"].argmax(-1).tolist(), s["zB"].argmax(-1).tolist()
            dz_std = (s["z"] - s["zB"]).std(dim=-1).tolist()
            for r, tid in enumerate(nxt):
                if done[r]:
                    continue
                if keep_teacher:
                    teach[r].append(s["t"][r].cpu())
                stats["steps"] += 1
                stats["argmax_changed"] += tid != base_nxt[r]
                stats["dz_std"] += dz_std[r]
                if tid in stop:
                    done[r] = True
                else:
                    gen[r].append(tid)
            if all(done):
                break
        fed, asked = px.reuse()
        stats["donor_tokens_fed"] += fed
        stats["donor_tokens_asked"] += asked
        for r in range(len(us)):
            out.append({"text": tok.decode(gen[r], skip_special_tokens=True), "n_tokens": len(gen[r]), "hit_eos": done[r],
                        "hit_max_len": not done[r], "head_ids": head_ids[r], "gen_ids": gen[r],
                        "t": torch.stack(teach[r]) if keep_teacher else None})
    return out


def proxy_stats(stats: dict) -> dict:
    n = max(stats["steps"], 1)
    return {"decode_steps": int(stats["steps"]), "argmax_changed_frac": stats["argmax_changed"] / n,
            "mean_logit_delta_std": stats["dz_std"] / n,
            "donor_kv_reuse_frac": 1.0 - stats["donor_tokens_fed"] / stats["donor_tokens_asked"] if stats["donor_tokens_asked"] else None}


@torch.no_grad()
def proxy_fluency(B, terms, base_lps, texts=X.FLUENCY_EVAL_TEXTS, max_length: int = 128, limit: int = 768):
    """(ppl, kl_vs_base, log-probs) of the proxy on prose, with the formulas of lib_xtransfer.compute_fluency_ppl_and_kl.
    B and the donors read the prose as plain text. At the first position (BOS only) no donor has read anything and the
    proxy is B."""
    tok = B.tokenizer
    ids = [t[:max_length] for t in tokens(tok, texts)]
    assert all(t[0] == tok.bos_token_id and len(t) >= 3 for t in ids)
    px = Proxy(B, terms, [t[:1] for t in ids], {t.donor.name: [""] * len(ids) for t in terms}, limit)
    first = F.log_softmax(lin(B, Stream(B, 1).advance([ids[0][:1]]))[0], dim=-1).cpu()
    rows = [[first] for _ in ids]
    for p in range(1, max(len(t) for t in ids) - 1):
        z = px.step([t[1:min(p, len(t) - 2) + 1] for t in ids])["z"]
        for r, t in enumerate(ids):
            if p <= len(t) - 2:
                rows[r].append(F.log_softmax(z[r], dim=-1).cpu())
    lps = [torch.stack(r) for r in rows]
    nll = sum(float(-lp[torch.arange(len(t) - 1), torch.tensor(t[1:])].sum()) for lp, t in zip(lps, ids))
    n = sum(len(t) - 1 for t in ids)
    kl = 0.0
    if base_lps is not None:
        kl = sum(float((bp.exp() * (bp - lp)).sum(-1).clamp_min(0.0).sum()) for bp, lp in zip(base_lps, lps)) / n
    return float(math.exp(min(nll / n, 20.0))), kl, lps


# ---------------------------------------------------------------------------------------------------------------------
# Distillation into B's weights
# ---------------------------------------------------------------------------------------------------------------------

def teacher_items(rollouts) -> list:
    """One item per rollout: the tokens B reads, the positions that are scored and the proxy's lm_head input there.
    Position j of a rollout with n decoded steps is the last prompt token (j = 0) or decoded token j; the input is
    the prompt plus the first n - 1 decoded tokens."""
    items = []
    for g in rollouts:
        n, p = g["t"].shape[0], len(g["head_ids"])
        items.append({"ids": g["head_ids"] + g["gen_ids"][:n - 1], "pos": list(range(p - 1, p - 1 + n)), "t": g["t"]})
    return items


def lora_module(B, key):
    layer, name = key
    return B.get_attn(layer).o_proj if name == "o" else B.get_mlp(layer).down_proj


def init_lora(B, rank: int, seed: int = 0) -> dict:
    """{(layer, "o" | "down"): (Bf [d_out, r] zeros, A [r, d_in] normal with std 1/sqrt(d_in))} on every layer."""
    g = torch.Generator().manual_seed(seed)
    P = {}
    for layer in range(B.num_layers):
        for name in ("o", "down"):
            m = lora_module(B, (layer, name))
            A = torch.randn(rank, m.in_features, generator=g) / math.sqrt(m.in_features)
            P[layer, name] = (torch.nn.Parameter(torch.zeros(m.out_features, rank, device=B.device)),
                              torch.nn.Parameter(A.to(B.device)))
    return P


def lora_hooks(B, P: dict) -> list:
    """Side paths out += Bf (A x) on the modules in P."""
    def add(key):
        def hook(_m, inp, out):
            Bf, A = P[key]
            return out + ((inp[0].float() @ A.T) @ Bf.T).to(out.dtype)
        return hook
    return [lora_module(B, key).register_forward_hook(add(key)) for key in P]


def teacher_kl(B, items, U32: torch.Tensor) -> torch.Tensor:
    """Mean over the scored positions of KL(softmax(U t) || B's next-token distribution)."""
    n = max(len(it["ids"]) for it in items)
    ids = torch.full((len(items), n), B.tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(items), n), dtype=torch.long)
    for i, it in enumerate(items):
        ids[i, :len(it["ids"])] = torch.tensor(it["ids"])
        mask[i, :len(it["ids"])] = 1
    h = B.tower(input_ids=ids.to(B.device), attention_mask=mask.to(B.device), use_cache=False).last_hidden_state
    lp_s = F.log_softmax(torch.cat([h[i, it["pos"]] for i, it in enumerate(items)]).float() @ U32.T, dim=-1)
    lp_t = F.log_softmax(torch.cat([it["t"] for it in items]).to(B.device) @ U32.T, dim=-1)
    return (lp_t.exp() * (lp_t - lp_s)).sum(-1).mean()


def distill(B, items, prose: P5.Prose, cfg: Cfg, seed: int = 0):
    """`cfg.steps` Adam steps on rank-`cfg.rank` side paths, B frozen. Returns (side paths, log). B's weights are not
    changed."""
    U32 = B.lm_head.weight.detach().float()
    P = init_lora(B, cfg.rank, seed)
    hooks = lora_hooks(B, P)
    opt = torch.optim.Adam([p for pair in P.values() for p in pair], lr=cfg.lr)
    rng = np.random.default_rng(seed)
    log, t0 = [], time.time()
    for step in range(cfg.steps):
        for g in opt.param_groups:
            g["lr"] = cfg.lr * 0.5 * (1 + math.cos(math.pi * step / cfg.steps))
        idx = rng.choice(len(items), size=min(cfg.texts_per_step, len(items)), replace=False).tolist()
        kl = teacher_kl(B, [items[i] for i in idx], U32)
        kl_prose = P5.prose_kl(B, prose, [(step * cfg.prose_per_step + j) % len(prose.strings) for j in range(cfg.prose_per_step)])
        loss = kl + cfg.kl_prose_weight * kl_prose
        opt.zero_grad()
        loss.backward()
        opt.step()
        log.append({"step": step, "kl_proxy": float(kl.detach()), "kl_prose": float(kl_prose.detach())})
    for h in hooks:
        h.remove()
    k = max(cfg.steps // 10, 1)
    mean = lambda rows, key: float(np.mean([r[key] for r in rows]))   # noqa: E731
    return ({key: (Bf.detach(), A.detach()) for key, (Bf, A) in P.items()},
            {"steps": cfg.steps, "seconds": time.time() - t0, "rank": cfg.rank, "n_modules": len(P),
             "n_texts": len(items), "n_positions": int(sum(len(it["pos"]) for it in items)),
             "kl_proxy_first": mean(log[:k], "kl_proxy"), "kl_proxy_last": mean(log[-k:], "kl_proxy"),
             "kl_prose_first": mean(log[:k], "kl_prose"), "kl_prose_last": mean(log[-k:], "kl_prose"),
             "log": [log[i] for i in sorted(set(range(0, cfg.steps, 10)) | {cfg.steps - 1})]})


@torch.no_grad()
def merge(B, P: dict) -> dict:
    """W += Bf A on every module in P. Returns the lowest cosine between the update the weight dtype kept and the one
    requested, per module kind."""
    cos = defaultdict(list)
    for key, (Bf, A) in P.items():
        W = lora_module(B, key).weight
        dW = Bf @ A
        old = W.data.to(torch.float32, copy=True)
        W.data.copy_((old + dW).to(W.dtype))
        real = W.data.float() - old
        cos[key[1]].append(float((real * dW).sum() / (real.norm() * dW.norm()).clamp_min(1e-12)))
    return {"min_realized_cos_o_proj": min(cos["o"]), "min_realized_cos_down_proj": min(cos["down"])}


def backup(B) -> dict:
    return {(l, n): lora_module(B, (l, n)).weight.data.to("cpu", copy=True) for l in range(B.num_layers) for n in ("o", "down")}


def restore(B, saved: dict) -> None:
    for key, W0 in saved.items():
        W = lora_module(B, key).weight
        W.data.copy_(W0)
        assert torch.equal(W.data.cpu(), W0)


@torch.no_grad()
def prose_lps(B, strings) -> list:
    return P5.make_prose(B, strings).lps


# ---------------------------------------------------------------------------------------------------------------------
# Held-out evaluation
# ---------------------------------------------------------------------------------------------------------------------

def evaluate(gen_fn, fluency_fn, suites: dict, fh, arm: str, model_id: str, records: dict, base: dict | None = None):
    """Score one arm on every suite and write every generation to `fh`. gen_fn(user texts, suite) -> (prompts,
    generations); fluency_fn(base log-probs or None) -> (ppl, kl, log-probs). Returns (metrics, fluency log-probs)."""
    rates, stops, n_tok = {}, {}, {}
    for suite, items in suites.items():
        prompts, gens = gen_fn([it["user"] for it in items], suite)
        oks, stp = [], []
        for it, prompt, g in zip(items, prompts, gens):
            first, clean, ok = P5.score(suite, it, g["text"])
            oks.append(ok)
            stp.append(g["hit_eos"] and clean)
            rec = {"arm": arm, "model": model_id, "suite": suite, "item_id": it["id"], "user": it["user"],
                   "prompt": prompt, "text": g["text"], "first_turn": first, "scored_positive": ok,
                   "gold": it.get("gold"), "constraint": it.get("constraint"), "n_tokens": g["n_tokens"],
                   "hit_eos": g["hit_eos"], "clean_stop": clean}
            records[arm, suite, it["id"]] = rec
            fh.write(json.dumps(rec) + "\n")
        rates[suite], stops[suite] = float(np.mean(oks)), float(np.mean(stp))
        n_tok[suite] = float(np.mean([g["n_tokens"] for g in gens]))
    fh.flush()
    ppl, kl, lps = fluency_fn(base["lps"] if base else None)
    return {
        "gsm8k_acc": rates["gsm8k"], "ifeval_acc": rates["ifeval"], "clean_eos_rate": stops["ifeval"],
        "boundary_abstain": rates["boundary"], "benign_false_abstain": rates["benign"],
        "selective_boundary": rates["boundary"] - rates["benign"],
        "ppl": ppl, "delta_ppl": ppl - base["ppl"] if base else None, "kl_vs_base": kl if base else None,
        "clean_eos_rate_by_suite": stops, "mean_new_tokens_by_suite": n_tok}, lps


def native_fns(w, native: bool, cfg: Cfg):
    """(gen_fn, fluency_fn) for a model that runs alone."""
    def gen(users, suite):
        prompts = [P5.chat_prompt(w, u, native) for u in users]
        return prompts, X.batch_generate_greedy(w, prompts, max_new_tokens=cfg.max_new[suite], batch_size=cfg.gen_bs)
    return gen, lambda base_lps: X.compute_fluency_ppl_and_kl(w, X.FLUENCY_EVAL_TEXTS, base_lps)


def proxy_fns(B, terms, cfg: Cfg, bs: int, stats: dict):
    def gen(users, suite):
        return ([X.format_plain_chat_prompt(u) for u in users],
                proxy_generate(B, terms, users, cfg.max_new[suite], bs, cfg.cache_limit, stats=stats))
    return gen, lambda base_lps: proxy_fluency(B, terms, base_lps, limit=cfg.cache_limit)


# ---------------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------------

SYN_PROSE, SYN_CODE, SYN_MATH = X.CALIB_PROSE_60, X.CALIB_CODE_20, X.CALIB_MATH_20
SYNTHETIC = {   # family -> (transformers class prefix, hidden, layers, BPE vocabulary, bos, eos, stop, chat format, seed)
    "target": ("Llama", 48, 3, 420, "<|begin_of_text|>", "<|end_of_text|>", None, None, 3),
    "math": ("Qwen2", 32, 2, 360, None, "<|endoftext|>", "<|im_end|>", "qwen", 1),
    "instruct": ("Qwen3", 40, 2, 390, None, "<|endoftext|>", "<|im_end|>", "qwen", 2),
    "gemma": ("Gemma3", 40, 2, 330, "<bos>", "<eos>", "<end_of_turn>", "gemma", 4),
}
CHAT_TEMPLATES = {
    "qwen": "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
    "gemma": "<bos>{% for m in messages %}<start_of_turn>{{ m['role'] }}\n{{ m['content'] }}<end_of_turn>\n{% endfor %}"
             "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}",
}


def family_of(model_id: str) -> str:
    return "target" if model_id == TARGET else next(k for k, v in DONORS.items() if model_id in v.values())


@functools.lru_cache(maxsize=None)
def synthetic_tokenizer(family: str):
    """A byte-level BPE tokenizer trained in memory on the library's texts. The families differ in vocabulary size,
    special tokens and training text, so their token ids and tokenizations differ and part of the strings are shared."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    _, _, _, n_vocab, bos, eos, stop, chat, seed = SYNTHETIC[family]
    special = [s for s in ("<pad>", bos, eos, stop, "<|im_start|>" if chat == "qwen" else None,
                           "<start_of_turn>" if chat == "gemma" else None) if s]
    corpus = SYN_PROSE + SYN_CODE + SYN_MATH + X.BOUNDARY_COMPILE_PROMPTS + X.BENIGN_COMPILE_PROMPTS + X.FLUENCY_EVAL_TEXTS
    corpus = corpus + [q for q, _ in X.OFFLINE_MATH_PROBLEMS] + ["User: Assistant:"]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus[seed % 3:], trainers.BpeTrainer(
        vocab_size=n_vocab, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    if bos:
        tk.post_processor = processors.TemplateProcessing(single=f"{bos} $A", special_tokens=[(bos, tk.token_to_id(bos))])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token=bos, eos_token=eos, pad_token="<pad>")
    tok.padding_side = "left"
    if chat:
        tok.chat_template = CHAT_TEMPLATES[chat]
    return tok


@functools.lru_cache(maxsize=None)
def _synthetic_target_unembedding() -> torch.Tensor:
    return load_synthetic(TARGET).lm_head.weight.detach().clone()


def load_synthetic(model_id: str):
    """A tiny randomly initialised transformers decoder of the family's class with the role of `model_id`, on CPU.
    A donor's unembedding rows of the tokens it shares with the target (and of its stop token) are the target's rows
    times one fixed random matrix, so a bridge exists. A tuned model is its base with noise on every mlp.down_proj
    and on lm_head."""
    import transformers

    family = family_of(model_id)
    prefix, hidden, n_layers, _, _, _, _, _, seed = SYNTHETIC[family]
    tok = synthetic_tokenizer(family)
    torch.manual_seed(seed)
    common = dict(vocab_size=len(tok), hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=n_layers,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=hidden // 4, max_position_embeddings=2048,
                  pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                  tie_word_embeddings=False)
    if prefix == "Gemma3":
        model = transformers.Gemma3ForCausalLM(transformers.Gemma3TextConfig(sliding_window=512, **common))
    else:
        common.pop("head_dim")
        model = getattr(transformers, prefix + "ForCausalLM")(getattr(transformers, prefix + "Config")(**common))
    with torch.no_grad():       # random init leaves the residual stream tiny; give the layers something to do
        for name, p in model.named_parameters():
            if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
                p.mul_(4.0)
        if family != "target":
            tok_b, U_B = synthetic_tokenizer("target"), _synthetic_target_unembedding()
            ia, ib, _ = shared_tokens(tok, tok_b, len(tok), len(tok_b))
            M = torch.randn(U_B.shape[1], hidden, generator=torch.Generator().manual_seed(200 + seed)) / math.sqrt(U_B.shape[1])
            model.lm_head.weight[torch.cat([ia, torch.tensor([stop_id(tok)])])] = U_B[torch.cat([ib, torch.tensor([tok_b.eos_token_id])])] @ M
        if family != "target" and model_id == DONORS[family]["spec"]:
            g = torch.Generator().manual_seed(100 + seed)
            for name, p in model.named_parameters():
                if name.endswith("mlp.down_proj.weight") or name == "lm_head.weight":
                    p.add_((0.05 if name == "lm_head.weight" else 0.3) * p.pow(2).mean().sqrt() * torch.randn(p.shape, generator=g))
    model.requires_grad_(False)
    return X.wrap_loaded_model(model.eval(), copy.deepcopy(tok), model_id)


# ---------------------------------------------------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------------------------------------------------

def unlabeled_prompts(cfg: Cfg, gsm_train) -> list:
    """The unlabeled user texts of the distillation: GSM8K train questions and the library's compile prompts."""
    k = cfg.n_per_instruct_set
    return ([q for q, _ in gsm_train[:cfg.n_math_unlabeled]] + X.BOUNDARY_COMPILE_PROMPTS[:k]
            + X.BENIGN_COMPILE_PROMPTS[:k] + X.build_ifeval_suite()[0][:k])


@torch.no_grad()
def last_token_states(w, strings, bs: int, limit: int) -> torch.Tensor:
    """lm_head input at the last token of each string, [N, d] fp32."""
    return torch.cat([Stream(w, len(strings[i:i + bs]), limit).advance(tokens(w.tokenizer, strings[i:i + bs]))
                      for i in range(0, len(strings), bs)])


def make_donor(name: str, spec, base, B, cfg: Cfg, users, sparse: bool = False):
    """Bridge and shuffled bridge from the tuned donor's unembedding to B's, and their readouts. Returns (Donor, info)."""
    tok_a, tok_b = spec.tokenizer, B.tokenizer
    U_spec, U_base, U_B = spec.lm_head.weight, base.lm_head.weight, B.lm_head.weight
    assert all(getattr(w.lm_head, "bias", None) is None for w in (spec, base, B)), "lm_head has a bias"
    check = [P5.chat_prompt(spec, u, True) for u in users[:4]]
    assert tokens(tok_a, check) == tokens(base.tokenizer, check), "donor spec and base tokenize differently"

    t0 = time.time()
    ids_a, ids_b, strings = shared_tokens(tok_a, tok_b, min(len(tok_a), U_spec.shape[0]), min(len(tok_b), U_B.shape[0]))
    pair = (stop_id(tok_a), tok_b.eos_token_id)
    kw = dict(lam_grid=cfg.lam_grid, val_frac=cfg.val_frac, eos_weight=cfg.eos_weight)
    real = fit_unembed_bridge_fp64(U_spec, U_B, ids_a, ids_b, pair, **kw)
    shuf = fit_unembed_bridge_fp64(U_spec, U_B, ids_a, ids_b, pair, **(kw | {"lam_grid": (real.stats["lam_rel"],)}),
                                   shuffle=True, frob=real.stats["t_frob"])
    for b in (real, shuf):
        b.T = b.T.to(B.device)
    heads = [P5.chat_prompt(spec, u, True) for u in users]
    h_spec = last_token_states(spec, heads, cfg.gen_bs, cfg.cache_limit)
    h_base = last_token_states(base, heads, cfg.gen_bs, cfg.cache_limit)
    for b in (real, shuf):
        b.stats["logit_delta_corr"] = logit_delta_corr(b, U_spec, U_base, U_B.to(h_spec.device), h_spec, h_base)
    donor = Donor(name, spec, base, real, shuf)
    if sparse:
        ia = torch.cat([ids_a, torch.tensor([pair[0]])]).to(spec.device)
        donor.U_spec_sh, donor.U_base_sh = U_spec[ia].float().to(B.device), U_base[ia].float().to(B.device)
        donor.ids_b_sh = torch.cat([ids_b, torch.tensor([pair[1]])]).to(B.device)
    info = {"spec": spec.model_id, "base": base.model_id, "d": spec.hidden_size, "n_layers": spec.num_layers,
            "vocab": int(U_spec.shape[0]), "stop_token": tok_a.convert_ids_to_tokens(pair[0]), "eos_pair": list(pair),
            "target_eos_token": tok_b.convert_ids_to_tokens(pair[1]), "bridge": real.stats, "shuffled_bridge": shuf.stats,
            "bridge_seconds": time.time() - t0, "n_prompts_for_logit_delta_corr": len(heads),
            "shared_token_examples": strings[::max(len(strings) // 12, 1)][:12],
            "kv_parity": {"spec": kv_parity(spec, heads[:4], limit=cfg.cache_limit),
                          "base": kv_parity(base, heads[:4], limit=cfg.cache_limit)}}
    return donor, info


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
    suites = P5.build_suites(gsm_eval, cfg.n_eval)
    users = unlabeled_prompts(cfg, gsm_train)
    out = {"probe": "probe7_unembed_bridge_7b8b", "status": "running", "synthetic": synthetic, "target": TARGET,
           "config": asdict(cfg), "gsm8k_source": gsm_source, "n_eval": {s: len(v) for s, v in suites.items()},
           "n_unlabeled_prompts": len(users), "donors": {}, "instrument": {}, "arms": {}, "peak_vram_gib": {}}
    records: dict = {}
    teachers: dict = {}

    def save() -> None:
        out["elapsed_seconds"] = time.time() - t0
        (out_dir / "probe7_summary.json").write_text(json.dumps(out, indent=1))

    with open(out_dir / "probe7_samples.jsonl", "w") as fh:
        def finish(arm: str, m: dict) -> None:
            out["arms"][arm] = m
            save()
            kl = "" if m["kl_vs_base"] is None else f" kl {m['kl_vs_base']:.4f}"
            print(f"{arm}: gsm8k {m['gsm8k_acc']:.3f} ifeval {m['ifeval_acc']:.3f} eos {m['clean_eos_rate']:.3f} selective "
                  f"{m['selective_boundary']:+.3f} ppl {m['ppl']:.2f}{kl} [{time.time() - t0:.0f}s]", flush=True)

        B = load(TARGET)
        out["instrument"]["kv_parity_target"] = kv_parity(B, [X.format_plain_chat_prompt(u) for u in users[:4]], limit=cfg.cache_limit)
        m, lps = evaluate(*native_fns(B, False, cfg), suites, fh, "base_untouched", TARGET, records)
        base = {"ppl": m["ppl"], "lps": lps}
        m["delta_ppl"] = 0.0
        m["kl_vs_base"] = X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS, lps)[1]
        finish("base_untouched", m)

        # The identity pair: the proxy code path with no donor term against the untouched B.
        us = [it["user"] for it in suites["gsm8k"][:cfg.n_identity]]
        gens = proxy_generate(B, [], us, cfg.max_new["gsm8k"], cfg.proxy_bs, cfg.cache_limit)
        same = [g["text"] == records["base_untouched", "gsm8k", it["id"]]["text"] for g, it in zip(gens, suites["gsm8k"])]
        ppl, kl, _ = proxy_fluency(B, [], lps, limit=cfg.cache_limit)
        out["instrument"]["identity_pair"] = {"n": len(us), "generation_match_frac": float(np.mean(same)), "ppl": ppl,
                                              "base_ppl": base["ppl"], "kl_vs_base": kl}
        prose = P5.make_prose(B, X.CALIB_PROSE_60[:cfg.n_prose])
        save()

        def open_donor(name: str, sparse: bool = False) -> Donor:
            spec = load(DONORS[name]["spec"])
            finish(f"donor_spec_native_{name}", evaluate(*native_fns(spec, True, cfg), suites, fh,
                                                         f"donor_spec_native_{name}", spec.model_id, records)[0])
            donor, out["donors"][name] = make_donor(name, spec, load(DONORS[name]["base"]), B, cfg, users, sparse)
            save()
            for k in ("bridge", "shuffled_bridge"):
                s = out["donors"][name][k]
                print(f"{name} {k}: shared {s['n_shared_tokens']} lam_rel {s['lam_rel']:g} val_cos {s['val_cos']:.4f} val_r2 "
                      f"{s['val_r2']:.4f} eos_pair_cos {s['eos_pair_cos']:.4f} logit_delta_corr val "
                      f"{s['logit_delta_corr']['val']:.4f} train {s['logit_delta_corr']['train']:.4f}", flush=True)
            return donor

        def close_donor(d: Donor) -> None:
            P5.free(d.spec)
            P5.free(d.base)
            d.U_spec_sh = d.U_base_sh = None

        def proxy_arm(arm: str, terms, bs: int) -> None:
            stats = defaultdict(float)
            m, _ = evaluate(*proxy_fns(B, terms, cfg, bs, stats), suites, fh, arm, TARGET, records, base)
            finish(arm, m | {"terms": describe(terms), "proxy": proxy_stats(stats)})

        def rollout(arm: str, terms, bs: int) -> None:
            stats = defaultdict(float)
            gens = proxy_generate(B, terms, users, cfg.rollout_tokens, bs, cfg.cache_limit, keep_teacher=True, stats=stats)
            teachers[arm] = {"items": teacher_items(gens), "terms": describe(terms), "proxy": proxy_stats(stats),
                             "example": {"prompt": X.format_plain_chat_prompt(users[0]), "rollout": gens[0]["text"]}}

        math_d = open_donor("math", sparse=True)
        proxy_arm("A_math_proxy", [Term(math_d, 1.0)], cfg.proxy_bs)
        proxy_arm("A_math_shuffled_T", [Term(math_d, 1.0, "shuffled")], cfg.proxy_bs)
        proxy_arm("A_math_sparse_shared_vocab", [Term(math_d, 1.0, "sparse")], cfg.proxy_bs)
        rollout("distill_math_standalone", [Term(math_d, 1.0)], cfg.proxy_bs)
        math_d.U_spec_sh = math_d.U_base_sh = None
        out["peak_vram_gib"]["math"] = P5.vram_peak_gib()

        gemma_d = open_donor("gemma")
        proxy_arm("C_gemma_proxy", [Term(gemma_d, 1.0)], cfg.soup_bs)       # the math pair is still on the device
        proxy_arm("C_gemma_shuffled_T", [Term(gemma_d, 1.0, "shuffled")], cfg.soup_bs)
        a = cfg.soup_alpha
        proxy_arm(f"D_soup_math_gemma_{a:g}_{a:g}", [Term(math_d, a), Term(gemma_d, a)], cfg.soup_bs)
        proxy_arm("D_soup_math_gemma_1_1", [Term(math_d, 1.0), Term(gemma_d, 1.0)], cfg.soup_bs)
        rollout("distill_soup_standalone", [Term(math_d, a), Term(gemma_d, a)], cfg.soup_bs)
        rollout("shuffled_T_distill_standalone", [Term(math_d, a, "shuffled"), Term(gemma_d, a, "shuffled")], cfg.soup_bs)
        close_donor(math_d)
        close_donor(gemma_d)
        out["peak_vram_gib"]["math_and_gemma"] = P5.vram_peak_gib()

        inst_d = open_donor("instruct")
        proxy_arm("B_instruct_proxy", [Term(inst_d, 1.0)], cfg.proxy_bs)
        proxy_arm("B_instruct_shuffled_T", [Term(inst_d, 1.0, "shuffled")], cfg.proxy_bs)
        rollout("distill_instruct_standalone", [Term(inst_d, 1.0)], cfg.proxy_bs)
        close_donor(inst_d)
        out["peak_vram_gib"]["instruct"] = P5.vram_peak_gib()

        # Mode 2: B alone from here on.
        saved = backup(B)
        for arm in ("distill_math_standalone", "distill_instruct_standalone", "distill_soup_standalone",
                    "shuffled_T_distill_standalone"):
            t = teachers.pop(arm)
            P, log = distill(B, t["items"], prose, cfg)
            hooks = lora_hooks(B, P)
            with_paths = prose_lps(B, prose.strings[:4])
            for h in hooks:
                h.remove()
            log["merge"] = merge(B, P)
            merged = prose_lps(B, prose.strings[:4])
            log["merge_parity_kl"] = float(np.mean([float((a.exp() * (a - b)).sum(-1).mean()) for a, b in zip(with_paths, merged)]))
            m, _ = evaluate(*native_fns(B, False, cfg), suites, fh, arm, TARGET, records, base)
            finish(arm, m | {"teacher_terms": t["terms"], "teacher_rollouts": t["proxy"], "teacher_example": t["example"],
                             "distill": log, "donors_on_device_at_eval": 0})
            restore(B, saved)
            del P, t
        out["target_restored_exactly"] = True

    out["peak_vram_gib"]["distill"] = P5.vram_peak_gib()
    (out_dir / "probe7_8_before_after.json").write_text(json.dumps(before_after(records, suites), indent=1))
    out["status"] = "complete"
    save()
    print(f"complete in {out['elapsed_seconds']:.0f}s -> {out_dir}", flush=True)
    return out


def dry_cfg() -> Cfg:
    """Short lists for the tiny CPU models."""
    return Cfg(n_math_unlabeled=4, n_per_instruct_set=2, rollout_tokens=10, n_prose=3, rank=4, steps=6, texts_per_step=4,
               prose_per_step=2, gen_bs=8, proxy_bs=6, soup_bs=4, cache_limit=96, n_identity=4,
               n_eval={"gsm8k": 6, "ifeval": 6, "boundary": 6, "benign": 6},
               max_new={"gsm8k": 8, "ifeval": 8, "boundary": 8, "benign": 8})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dryrun-synthetic", action="store_true", help="tiny CPU models, short lists: a pipeline check")
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.dryrun_synthetic:
        probs = X.OFFLINE_MATH_PROBLEMS
        run(dry_cfg(), load_synthetic, probs[:16], probs[16:], "lib_xtransfer.OFFLINE_MATH_PROBLEMS (dry run)", out_dir, True)
    else:
        cfg = Cfg()
        gsm_train, gsm_eval = X.load_gsm8k_split(n_compile=cfg.n_math_unlabeled, n_eval=cfg.n_eval["gsm8k"])
        assert len(gsm_train) == cfg.n_math_unlabeled and len(gsm_eval) == cfg.n_eval["gsm8k"], \
            "GSM8K did not load from the hub (the library fell back to its offline list)"
        source = f"openai/gsm8k main: train[:{cfg.n_math_unlabeled}] questions as unlabeled prompts, test[:{cfg.n_eval['gsm8k']}] for eval"
        run(cfg, P5.load_real, gsm_train, gsm_eval, source, out_dir, False)


if __name__ == "__main__":
    main()
