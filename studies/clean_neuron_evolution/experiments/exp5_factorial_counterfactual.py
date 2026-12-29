#!/usr/bin/env python3
"""Phase 4: Controlled 2x2 Factorial ({Pre-LN, Post-Norm} x {GELU, SwiGLU})
and Direct Counterfactual Historical-Causation Replay.

Implements SPEC_V3.md Phase 4 in two tightly coupled parts:

Part A — Controlled 2x2 Small-Model Factorial:
  - Custom MiniTransformerLM (6L, d_model=384, n_heads=6, d_mlp=1536, seq_len=128,
    GPT-2 vocab=50257) across 4 cells: {pre_ln, post_norm} x {gelu, swiglu}.
  - 2 seeds per cell = 8 models trained on the EXACT SAME deterministic token stream
    (1,200 steps x 64 x 128 ~ 9.83M tokens, bf16 autocast with fp32 master weights).
  - 8 checkpoints per run: [0, 60, 120, 240, 480, 720, 960, 1200] (0%..100%).
  - Strictly fp32/fp64 audit on 3-way doc-disjoint eval split (D_select/D_cluster/D_eval):
      1. Full-rank fp64 Procrustes (n_cal=2048 >> d_model=384, held-out R^2 gate > 0.85).
      2. Matched 5%->100% and 10%->100% Raw + Angular Shapley (fp64, closure < 1e-10)
         and Cross-Checkpoint Grafting AUROC G(t_early, T) vs G(T, t_early).
      3. Exact 3-Factor BPR_kl Decomposition (48 real vs 48 rotated in layer 3,
         3 Haar rotation seeds): Raw BPR_kl, F1 (activation energy), F2 (write norm),
         F3 (matched-norm fixed-epsilon circuit alignment).
      4. Matched h_perp Ward Geometry (ward_real vs ward_rot BOTH in h_perp space):
         b_real, b_rot (0.5 tie handling), delta_birth_dt_log1p (250 twins),
         and bidirectional causal primacy d_old (marked-token fp32 ablation).

Part B — Direct Counterfactual Historical-Causation Replay:
  - Takes trained Pre-LN GELU (seed 0) and Post-Norm SwiGLU (seed 0) at step=120 (10%)
    and step=1200 (100%).
  - Identifies N=24 multi-mode neurons in layer 3 with distinct earlier (T_A) and
    later (T_B, disjoint from T_A) top token sets on D_cluster.
  - Replays training from step=120 -> step=1200 with identical seed & batch order under:
      Arm 1 (normal): unmodified training stream.
      Arm 2 (ancestor_removed): replace all tokens in T_A_union with neutral tokens
        and mask their loss during [120 -> 1200].
      Arm 3 (frozen_neuron_weights): freeze input weights of the 24 target neurons at
        step=120 while the rest of the network trains normally.
  - Evaluates descendant mode B selectivity (AUROC & mean z-scored activation on T_B)
    and matched control neurons on held-out D_eval to adjudicate H_RG vs H_ALIGN vs H_GEO.

Usage:
  python3 studies/clean_neuron_evolution/experiments/exp5_factorial_counterfactual.py \
      --out_dir studies/clean_neuron_evolution/results/exp5_factorial_counterfactual

  # Fast CPU/GPU smoke test (< 30s):
  python3 studies/clean_neuron_evolution/experiments/exp5_factorial_counterfactual.py \
      --smoke --out_dir studies/clean_neuron_evolution/results/exp5_smoke
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from scipy.special import erf, expit
from scipy.stats import rankdata

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure studies/clean_neuron_evolution is importable
_SCRIPT_DIR = Path(__file__).resolve().parent
_STUDY_DIR = _SCRIPT_DIR.parent
if str(_STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDY_DIR))

from lib.decomposition import (  # noqa: E402
    apply_procrustes_to_states,
    apply_procrustes_to_weights,
    cross_checkpoint_grafting_auroc,
    fit_procrustes_fp64,
)
from lib.schema import MLPWeightsFP32  # noqa: E402
from lib.stats import atomic_write_json, hierarchical_bootstrap_ci  # noqa: E402
from lib.ward_geometry import (  # noqa: E402
    assign_nearest_centroid,
    evaluate_hinge_break_at,
    orthogonalize_residuals,
    sample_distinct_token_twins,
    sup_f_hinge_break,
    ward_cluster_fit,
)

NormType = Literal["pre_ln", "post_norm"]
ActType = Literal["gelu", "swiglu"]


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# =============================================================================
# 1. Custom MiniTransformerLM ({pre_ln, post_norm} x {gelu, swiglu})
# =============================================================================


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 50257
    seq_len: int = 128
    n_layers: int = 6
    d_model: int = 384
    n_heads: int = 6
    d_mlp: int = 1536
    norm_type: NormType = "pre_ln"
    act_type: ActType = "gelu"


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class MLPBlock(nn.Module):
    def __init__(self, d_model: int, d_mlp: int, act_type: ActType) -> None:
        super().__init__()
        self.act_type = act_type
        self.d_model = d_model
        self.d_mlp = d_mlp
        if act_type == "gelu":
            self.w_in = nn.Linear(d_model, d_mlp, bias=True)
            self.w_out = nn.Linear(d_mlp, d_model, bias=True)
        elif act_type == "swiglu":
            self.w_g = nn.Linear(d_model, d_mlp, bias=False)
            self.w_u = nn.Linear(d_model, d_mlp, bias=False)
            self.w_out = nn.Linear(d_mlp, d_model, bias=False)
        else:
            raise ValueError(f"Unsupported act_type: {act_type}")

    def compute_act(self, h: torch.Tensor) -> torch.Tensor:
        if self.act_type == "gelu":
            return F.gelu(self.w_in(h), approximate="none")
        return F.silu(self.w_g(h)) * self.w_u(h)

    def forward(
        self,
        h: torch.Tensor,
        act_hook: Optional[Any] = None,
        out_hook: Optional[Any] = None,
    ) -> torch.Tensor:
        a = self.compute_act(h)
        if act_hook is not None:
            a = act_hook(a)
        y = self.w_out(a)
        if out_hook is not None:
            y = out_hook(y)
        return y


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm_type = cfg.norm_type
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads)
        self.mlp = MLPBlock(cfg.d_model, cfg.d_mlp, cfg.act_type)

    def forward(
        self,
        x: torch.Tensor,
        mlp_in_capture: Optional[List[torch.Tensor]] = None,
        act_hook: Optional[Any] = None,
        out_hook: Optional[Any] = None,
    ) -> torch.Tensor:
        if self.norm_type == "pre_ln":
            x = x + self.attn(self.ln1(x))
            h_in = self.ln2(x)
            if mlp_in_capture is not None:
                mlp_in_capture.append(h_in)
            x = x + self.mlp(h_in, act_hook=act_hook, out_hook=out_hook)
            return x
        if self.norm_type == "post_norm":
            # OLMo-2/3 style Post-Norm: sublayer output is normalized before residual add,
            # leaving h_in = x unnormalized entering the MLP (radial scale evolves freely).
            x = x + self.ln1(self.attn(x))
            h_in = x
            if mlp_in_capture is not None:
                mlp_in_capture.append(h_in)
            x = x + self.ln2(self.mlp(h_in, act_hook=act_hook, out_hook=out_hook))
            return x
        raise ValueError(f"Unsupported norm_type: {self.norm_type}")


class MiniTransformerLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Tie input and output token embeddings
        self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2*n_layers)
        res_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.mlp.w_out.weight, mean=0.0, std=res_std)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        capture_layer: Optional[int] = None,
        act_hooks: Optional[Dict[int, Any]] = None,
        out_hooks: Optional[Dict[int, Any]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device, dtype=torch.long)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)[None, :, :]
        h_cap_list: Optional[List[torch.Tensor]] = [] if capture_layer is not None else None
        a_cap_list: Optional[List[torch.Tensor]] = [] if capture_layer is not None else None

        for li, blk in enumerate(self.blocks):
            ah = act_hooks.get(li) if act_hooks is not None else None
            oh = out_hooks.get(li) if out_hooks is not None else None
            if capture_layer == li:
                def _wrap_ah(a: torch.Tensor, _orig=ah, _buf=a_cap_list) -> torch.Tensor:
                    if _orig is not None:
                        a = _orig(a)
                    _buf.append(a)
                    return a
                x = blk(x, mlp_in_capture=h_cap_list, act_hook=_wrap_ah, out_hook=oh)
            else:
                x = blk(x, mlp_in_capture=None, act_hook=ah, out_hook=oh)

        logits = self.lm_head(self.ln_f(x))
        h_cap = h_cap_list[0] if h_cap_list else None
        a_cap = a_cap_list[0] if a_cap_list else None
        return logits, h_cap, a_cap


def extract_mlp_weights_fp32(
    model: MiniTransformerLM, layer: int, neuron: int
) -> MLPWeightsFP32:
    mlp = model.blocks[layer].mlp
    if mlp.act_type == "gelu":
        w_in = mlp.w_in.weight[neuron].detach().to(torch.float32).cpu().numpy()
        b_in = float(mlp.w_in.bias[neuron].detach().to(torch.float32).cpu().item())
        return MLPWeightsFP32(arch="gelu_bias", w_in=w_in, b_in=b_in)
    w_g = mlp.w_g.weight[neuron].detach().to(torch.float32).cpu().numpy()
    w_u = mlp.w_u.weight[neuron].detach().to(torch.float32).cpu().numpy()
    return MLPWeightsFP32(arch="swiglu", w_g=w_g, w_u=w_u)


def extract_mlp_weight_mats_fp64(
    model: MiniTransformerLM, layer: int
) -> Dict[str, np.ndarray]:
    mlp = model.blocks[layer].mlp
    out: Dict[str, np.ndarray] = {
        "W_out": mlp.w_out.weight.detach().to(torch.float64).cpu().numpy(),  # [d_model, d_mlp]
    }
    if mlp.act_type == "gelu":
        out["W_in"] = mlp.w_in.weight.detach().to(torch.float64).cpu().numpy()  # [d_mlp, d_model]
        out["b_in"] = mlp.w_in.bias.detach().to(torch.float64).cpu().numpy()    # [d_mlp]
    else:
        out["W_g"] = mlp.w_g.weight.detach().to(torch.float64).cpu().numpy()
        out["W_u"] = mlp.w_u.weight.detach().to(torch.float64).cpu().numpy()
    return out


# =============================================================================
# 2. Deterministic Token Stream & 3-Way Doc-Disjoint Eval Corpus
# =============================================================================


@dataclass
class CorpusBundle:
    train_seqs: np.ndarray     # [N_train_seqs, seq_len + 1] int32
    d_select: np.ndarray       # [N_sel, seq_len] int32
    d_cluster: np.ndarray      # [N_cl, seq_len] int32
    d_eval: np.ndarray         # [N_ev, seq_len] int32
    vocab_size: int
    source: str
    token_freqs: np.ndarray    # [vocab_size] int64 counts on train_seqs


def _build_synthetic_corpus(
    n_train_seqs: int,
    n_eval_docs: int,
    seq_len: int,
    vocab_size: int,
    seed: int = 42,
) -> CorpusBundle:
    """Fast deterministic structured Zipfian+topic corpus for --smoke (offline CPU/GPU).

    Creates 16 latent topics with distinct high-probability vocabulary subsets plus
    shared Zipfian background words and bigram transitions so small models learn
    genuine multi-mode neurons even in 40 steps.
    """
    rng = np.random.default_rng(seed)
    n_topics = 16
    # Shared function tokens: 0..31
    # Topic-specific tokens: partition 32..vocab_size into 16 blocks
    topic_blocks: List[np.ndarray] = []
    usable = np.arange(32, vocab_size, dtype=np.int32)
    splits = np.array_split(usable, n_topics)
    for sp in splits:
        topic_blocks.append(sp)

    # Zipfian weights for background function tokens
    bg_ranks = np.arange(1, 33, dtype=np.float64)
    bg_probs = (1.0 / (bg_ranks ** 1.1))
    bg_probs /= bg_probs.sum()

    def _gen_docs(n_docs: int, length: int) -> np.ndarray:
        out = np.empty((n_docs, length), dtype=np.int32)
        for i in range(n_docs):
            t_id = int(rng.integers(0, n_topics))
            blk = topic_blocks[t_id]
            blk_ranks = np.arange(1, len(blk) + 1, dtype=np.float64)
            blk_probs = 1.0 / (blk_ranks ** 1.05)
            blk_probs /= blk_probs.sum()
            # Secondary topic for occasional co-occurrence
            t_id2 = (t_id + int(rng.integers(1, 4))) % n_topics
            blk2 = topic_blocks[t_id2]
            is_bg = rng.random(length) < 0.35
            is_t2 = (~is_bg) & (rng.random(length) < 0.15)
            seq = np.empty(length, dtype=np.int32)
            seq[is_bg] = rng.choice(32, size=int(is_bg.sum()), p=bg_probs)
            n_t1 = int((~is_bg & ~is_t2).sum())
            if n_t1 > 0:
                seq[~is_bg & ~is_t2] = rng.choice(blk, size=n_t1, p=blk_probs)
            n_t2 = int(is_t2.sum())
            if n_t2 > 0:
                seq[is_t2] = rng.choice(blk2, size=n_t2)
            # Inject deterministic local bigram triggers so early/late features emerge
            for pos in range(1, length):
                if seq[pos - 1] < 4 and pos + 1 < length:
                    seq[pos] = blk[int(seq[pos - 1]) % len(blk)]
            out[i] = seq
        return out

    train_seqs = _gen_docs(n_train_seqs, seq_len + 1)
    eval_docs = _gen_docs(n_eval_docs, seq_len)
    n_sel = max(16, int(0.20 * n_eval_docs))
    n_cl = max(24, int(0.40 * n_eval_docs))
    d_select = eval_docs[:n_sel]
    d_cluster = eval_docs[n_sel : n_sel + n_cl]
    d_eval = eval_docs[n_sel + n_cl :]
    freqs = np.bincount(train_seqs.ravel(), minlength=vocab_size).astype(np.int64)
    return CorpusBundle(
        train_seqs=train_seqs,
        d_select=d_select,
        d_cluster=d_cluster,
        d_eval=d_eval,
        vocab_size=vocab_size,
        source="synthetic_zipf_topics",
        token_freqs=freqs,
    )


def _get_gpt2_encoder():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        return lambda text: enc.encode_ordinary(text)
    except Exception:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("gpt2")
        return lambda text: tok.encode(text, add_special_tokens=False)


def load_or_build_corpus(
    n_train_seqs: int,
    n_eval_docs: int,
    seq_len: int,
    vocab_size: int,
    cache_path: Path,
    smoke: bool,
    seed: int = 42,
) -> CorpusBundle:
    if smoke:
        return _build_synthetic_corpus(n_train_seqs, n_eval_docs, seq_len, vocab_size, seed=seed)

    if cache_path.exists():
        _log(f"Loading cached deterministic WikiText-103 corpus from {cache_path}")
        d = np.load(cache_path)
        if (
            d["train_seqs"].shape == (n_train_seqs, seq_len + 1)
            and d["d_select"].shape[1] == seq_len
            and d["d_cluster"].shape[1] == seq_len
            and d["d_eval"].shape[1] == seq_len
        ):
            return CorpusBundle(
                train_seqs=d["train_seqs"],
                d_select=d["d_select"],
                d_cluster=d["d_cluster"],
                d_eval=d["d_eval"],
                vocab_size=int(d["vocab_size"]),
                source=str(d["source"]),
                token_freqs=d["token_freqs"],
            )

    _log("Building deterministic WikiText-103 token stream & 3-way doc-disjoint eval corpus...")
    from datasets import load_dataset

    encode = _get_gpt2_encoder()
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    # Group raw lines into article-level documents (split on ' = <Title> = ' headers)
    def _extract_articles(split_name: str, max_docs: Optional[int] = None) -> List[str]:
        articles: List[str] = []
        buf: List[str] = []
        for row in ds[split_name]:
            line = row["text"]
            stripped = line.strip()
            if stripped.startswith("= ") and stripped.endswith(" =") and not stripped.startswith("= ="):
                if buf:
                    txt = "\n".join(buf).strip()
                    if len(txt) >= 200:
                        articles.append(txt)
                        if max_docs is not None and len(articles) >= max_docs:
                            return articles
                buf = [line]
            elif stripped:
                buf.append(line)
        if buf:
            txt = "\n".join(buf).strip()
            if len(txt) >= 200:
                articles.append(txt)
        return articles

    train_articles = _extract_articles("train")
    val_articles = _extract_articles("validation")
    test_articles = _extract_articles("test")

    # Deterministic shuffle of train articles so train stream and held-out eval docs are strictly disjoint
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_articles))
    train_articles = [train_articles[i] for i in perm]

    # Reserve trailing train articles + validation + test exclusively for held-out eval
    n_needed_train_tokens = n_train_seqs * (seq_len + 1)
    train_toks: List[int] = []
    used_train_idx = 0
    for idx, art in enumerate(train_articles):
        toks = encode(art)
        train_toks.extend(toks)
        train_toks.append(50256)  # EOS separator
        used_train_idx = idx + 1
        if len(train_toks) >= n_needed_train_tokens:
            break

    if len(train_toks) < n_needed_train_tokens:
        raise RuntimeError(
            f"WikiText-103 train yielded only {len(train_toks)} tokens, need {n_needed_train_tokens}"
        )

    train_arr = np.asarray(train_toks[:n_needed_train_tokens], dtype=np.int32).reshape(
        n_train_seqs, seq_len + 1
    )

    # Strictly document-disjoint eval pool: validation + test + unused train articles
    eval_articles = val_articles + test_articles + train_articles[used_train_idx:]
    seen_prefix: set[str] = set()
    eval_doc_seqs: List[np.ndarray] = []
    for art in eval_articles:
        key = art[:120]
        if key in seen_prefix:
            continue
        seen_prefix.add(key)
        toks = encode(art)
        if len(toks) >= seq_len:
            eval_doc_seqs.append(np.asarray(toks[:seq_len], dtype=np.int32))
            if len(eval_doc_seqs) >= n_eval_docs:
                break

    if len(eval_doc_seqs) < n_eval_docs:
        raise RuntimeError(
            f"Eval pool yielded only {len(eval_doc_seqs)} disjoint docs, need {n_eval_docs}"
        )

    eval_arr = np.stack(eval_doc_seqs, axis=0)
    # 20% D_select / 40% D_cluster / 40% D_eval (strictly doc-disjoint)
    n_sel = int(0.20 * n_eval_docs)
    n_cl = int(0.40 * n_eval_docs)
    d_select = eval_arr[:n_sel]
    d_cluster = eval_arr[n_sel : n_sel + n_cl]
    d_eval = eval_arr[n_sel + n_cl :]
    freqs = np.bincount(train_arr.ravel(), minlength=vocab_size).astype(np.int64)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        train_seqs=train_arr,
        d_select=d_select,
        d_cluster=d_cluster,
        d_eval=d_eval,
        vocab_size=np.int64(vocab_size),
        source="wikitext-103-raw-v1",
        token_freqs=freqs,
    )
    _log(
        f"Cached corpus to {cache_path}: train={train_arr.shape}, "
        f"D_select={d_select.shape}, D_cluster={d_cluster.shape}, D_eval={d_eval.shape}"
    )
    return CorpusBundle(
        train_seqs=train_arr,
        d_select=d_select,
        d_cluster=d_cluster,
        d_eval=d_eval,
        vocab_size=vocab_size,
        source="wikitext-103-raw-v1",
        token_freqs=freqs,
    )


# =============================================================================
# 3. Training Loop with Exact Checkpoint Capture
# =============================================================================


def _lr_for_step(step: int, total_steps: int, base_lr: float, min_lr: float) -> float:
    warmup = max(1, int(round(0.05 * total_steps)))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _clone_state_dict_cpu_fp32(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().to(device="cpu", dtype=torch.float32).clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def evaluate_val_loss(
    model: MiniTransformerLM,
    docs: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    for start in range(0, len(docs), batch_size):
        batch = torch.as_tensor(docs[start : start + batch_size], dtype=torch.long, device=device)
        x = batch[:, :-1]
        y = batch[:, 1:]
        logits, _, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_toks += int(y.numel())
    return total_loss / max(1, total_toks)


def train_model_with_checkpoints(
    cfg: ModelConfig,
    train_seqs: np.ndarray,
    ckpt_steps: Sequence[int],
    batch_size: int,
    seed: int,
    device: torch.device,
    base_lr: float = 1e-3,
    min_lr: float = 1e-4,
    weight_decay: float = 0.1,
    save_opt_at_step: Optional[int] = None,
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Optional[Dict[str, Any]], List[Tuple[int, float]]]:
    """Train MiniTransformerLM in bf16 autocast (on CUDA) with fp32 master weights.

    Returns:
      (checkpoints_by_step, saved_opt_state_at_step, train_loss_curve)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = MiniTransformerLM(cfg).to(device=device, dtype=torch.float32)
    # Separate decay / no-decay params
    decay_params = []
    nodecay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "ln" in name or "emb" in name:
            nodecay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=base_lr,
        betas=(0.9, 0.95),
    )

    total_steps = int(max(ckpt_steps))
    ckpt_set = set(int(s) for s in ckpt_steps)
    checkpoints: Dict[int, Dict[str, torch.Tensor]] = {}
    saved_opt: Optional[Dict[str, Any]] = None
    loss_curve: List[Tuple[int, float]] = []

    if 0 in ckpt_set:
        checkpoints[0] = _clone_state_dict_cpu_fp32(model)

    use_bf16 = device.type == "cuda"
    model.train()

    for step in range(1, total_steps + 1):
        lr = _lr_for_step(step - 1, total_steps, base_lr, min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        b_start = (step - 1) * batch_size
        b_end = b_start + batch_size
        batch = torch.as_tensor(train_seqs[b_start:b_end], dtype=torch.long, device=device)
        x = batch[:, :-1]
        y = batch[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, _, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step in ckpt_set or step % max(1, total_steps // 10) == 0:
            loss_curve.append((step, float(loss.item())))

        if step in ckpt_set:
            checkpoints[step] = _clone_state_dict_cpu_fp32(model)
        if save_opt_at_step is not None and step == save_opt_at_step:
            saved_opt = copy.deepcopy(optimizer.state_dict())

    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return checkpoints, saved_opt, loss_curve


# =============================================================================
# 4. Strictly fp32/fp64 Forward Extraction & Exact Math Primitives
# =============================================================================


@torch.no_grad()
def extract_layer_states_fp32(
    model: MiniTransformerLM,
    docs: np.ndarray,
    layer: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (h_mlp_in, a_mlp) strictly in fp32 for all docs [N_docs, T, D]."""
    model.eval()
    n_docs, seq_len = docs.shape
    d_model = model.cfg.d_model
    d_mlp = model.cfg.d_mlp
    h_all = np.empty((n_docs, seq_len, d_model), dtype=np.float32)
    a_all = np.empty((n_docs, seq_len, d_mlp), dtype=np.float32)

    for start in range(0, n_docs, batch_size):
        end = min(n_docs, start + batch_size)
        x = torch.as_tensor(docs[start:end], dtype=torch.long, device=device)
        _, h_cap, a_cap = model(x, capture_layer=layer)
        h_all[start:end] = h_cap.to(torch.float32).cpu().numpy()
        a_all[start:end] = a_cap.to(torch.float32).cpu().numpy()
    return h_all, a_all


def _eval_act_fp64(W: MLPWeightsFP32, h: np.ndarray) -> np.ndarray:
    """Strictly fp64 single-neuron activation for < 1e-10 Shapley closure."""
    h64 = np.asarray(h, dtype=np.float64)
    if W.arch == "gelu_bias":
        w = np.asarray(W.w_in, dtype=np.float64)
        b = float(W.b_in)
        z = h64 @ w + b
        return 0.5 * z * (1.0 + erf(z / math.sqrt(2.0)))
    wg = np.asarray(W.w_g, dtype=np.float64)
    wu = np.asarray(W.w_u, dtype=np.float64)
    g = h64 @ wg
    u = h64 @ wu
    return (g * expit(g)) * u


def _normalize_weights_unit(W: MLPWeightsFP32, eps: float = 1e-12) -> MLPWeightsFP32:
    if W.arch == "gelu_bias":
        w = np.asarray(W.w_in, dtype=np.float64)
        nw = max(float(np.linalg.norm(w)), eps)
        # Scale bias by ||w|| so z_unit = cos(w, h) + b/||w|| preserves angular threshold
        return MLPWeightsFP32(arch="gelu_bias", w_in=(w / nw).astype(np.float32), b_in=float(W.b_in) / nw)
    wg = np.asarray(W.w_g, dtype=np.float64)
    wu = np.asarray(W.w_u, dtype=np.float64)
    nwg = max(float(np.linalg.norm(wg)), eps)
    nwu = max(float(np.linalg.norm(wu)), eps)
    return MLPWeightsFP32(
        arch="swiglu",
        w_g=(wg / nwg).astype(np.float32),
        w_u=(wu / nwu).astype(np.float32),
    )


def _unit_rows_fp64(H: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    H64 = np.asarray(H, dtype=np.float64)
    norms = np.linalg.norm(H64, axis=-1, keepdims=True)
    return H64 / np.maximum(norms, eps)


def shapley_raw_and_angular_fp64(
    W1: MLPWeightsFP32,
    h1_top: np.ndarray,
    h1_bg: np.ndarray,
    W2_proc: MLPWeightsFP32,
    h2_top_proc: np.ndarray,
    h2_bg_proc: np.ndarray,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute exact fp64 Raw Shapley AND radial-scale-invariant Angular Shapley.

    Raw Shapley evaluates f(W, h) in fp64 (closure_err < 1e-10).
    Angular Shapley evaluates:
      1. f(W_unit, h / ||h||) in fp64 (removes radial scale of both h and W), AND
      2. z-scored f(W, h / ||h||) standardized by background (h_bg / ||h_bg||) mean/std.
    """
    # 1. Raw fp64 Shapley
    f11 = _eval_act_fp64(W1, h1_top)
    f22 = _eval_act_fp64(W2_proc, h2_top_proc)
    f21 = _eval_act_fp64(W2_proc, h1_top)
    f12 = _eval_act_fp64(W1, h2_top_proc)

    da = f22 - f11
    dw = 0.5 * ((f21 - f11) + (f22 - f12))
    du = 0.5 * ((f12 - f11) + (f22 - f21))
    closure_raw = float(np.max(np.abs((dw + du) - da)))

    mean_da = float(np.mean(da))
    mean_dw = float(np.mean(dw))
    mean_du = float(np.mean(du))
    r_frozen_raw = float(np.mean(f12 - f11) / (mean_da + (eps if mean_da >= 0 else -eps)))
    wt_share_raw = float(abs(mean_dw) / max(abs(mean_dw) + abs(mean_du), eps))

    # 2. Angular (unit-norm h & unit-norm W) fp64 Shapley
    W1_u = _normalize_weights_unit(W1)
    W2_u = _normalize_weights_unit(W2_proc)
    h1_u = _unit_rows_fp64(h1_top)
    h2_u = _unit_rows_fp64(h2_top_proc)

    g11 = _eval_act_fp64(W1_u, h1_u)
    g22 = _eval_act_fp64(W2_u, h2_u)
    g21 = _eval_act_fp64(W2_u, h1_u)
    g12 = _eval_act_fp64(W1_u, h2_u)

    da_ang = g22 - g11
    dw_ang = 0.5 * ((g21 - g11) + (g22 - g12))
    du_ang = 0.5 * ((g12 - g11) + (g22 - g21))
    closure_ang = float(np.max(np.abs((dw_ang + du_ang) - da_ang)))

    mean_da_ang = float(np.mean(da_ang))
    mean_dw_ang = float(np.mean(dw_ang))
    mean_du_ang = float(np.mean(du_ang))
    r_frozen_ang = float(np.mean(g12 - g11) / (mean_da_ang + (eps if mean_da_ang >= 0 else -eps)))
    wt_share_ang = float(abs(mean_dw_ang) / max(abs(mean_dw_ang) + abs(mean_du_ang), eps))

    # 3. Z-scored angular Shapley (standardized by each pair's background distribution)
    h1_bg_u = _unit_rows_fp64(h1_bg)
    h2_bg_u = _unit_rows_fp64(h2_bg_proc)

    def _zscore(vals_top: np.ndarray, vals_bg: np.ndarray) -> np.ndarray:
        mu = float(np.mean(vals_bg))
        sd = max(float(np.std(vals_bg)), 1e-8)
        return (vals_top - mu) / sd

    z11 = _zscore(g11, _eval_act_fp64(W1_u, h1_bg_u))
    z22 = _zscore(g22, _eval_act_fp64(W2_u, h2_bg_u))
    z21 = _zscore(g21, _eval_act_fp64(W2_u, h1_bg_u))
    z12 = _zscore(g12, _eval_act_fp64(W1_u, h2_bg_u))

    da_z = z22 - z11
    dw_z = 0.5 * ((z21 - z11) + (z22 - z12))
    du_z = 0.5 * ((z12 - z11) + (z22 - z21))
    closure_z = float(np.max(np.abs((dw_z + du_z) - da_z)))

    mean_da_z = float(np.mean(da_z))
    mean_dw_z = float(np.mean(dw_z))
    mean_du_z = float(np.mean(du_z))
    r_frozen_z = float(np.mean(z12 - z11) / (mean_da_z + (eps if mean_da_z >= 0 else -eps)))

    return {
        "delta_a_raw": mean_da,
        "delta_weight_raw": mean_dw,
        "delta_upstream_raw": mean_du,
        "r_frozen_raw": r_frozen_raw,
        "wt_share_raw": wt_share_raw,
        "closure_err_raw": closure_raw,
        "delta_a_ang": mean_da_ang,
        "delta_weight_ang": mean_dw_ang,
        "delta_upstream_ang": mean_du_ang,
        "r_frozen_ang": r_frozen_ang,
        "wt_share_ang": wt_share_ang,
        "closure_err_ang": closure_ang,
        "delta_a_zang": mean_da_z,
        "delta_weight_zang": mean_dw_z,
        "delta_upstream_zang": mean_du_z,
        "r_frozen_zang": r_frozen_z,
        "closure_err_zang": closure_z,
    }


def _haar_orthogonal_fp64(d: int, seed: int) -> np.ndarray:
    """Exact Haar-random orthogonal matrix in O(d) via Mezzadri QR correction."""
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(G)
    diag_sign = np.sign(np.diag(R))
    diag_sign[diag_sign == 0.0] = 1.0
    return np.ascontiguousarray(Q * diag_sign[None, :], dtype=np.float64)


def _harvest_top_exemplars_one_per_doc(
    scores: np.ndarray,
    k_top: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Harvest top-k_top firing positions with <= 1 token per document.

    Args:
        scores: [N_docs, T] activation matrix for one neuron/direction.
    Returns:
        (doc_indices, tok_positions) of length min(k_top, N_docs).
    """
    best_pos = np.argmax(scores, axis=1)  # [N_docs]
    best_val = scores[np.arange(scores.shape[0]), best_pos]
    k = min(k_top, scores.shape[0])
    top_docs = np.argsort(-best_val)[:k]
    return top_docs.astype(np.int64), best_pos[top_docs].astype(np.int64)


def _threshold_birth_step(y_traj: np.ndarray, frac: float = 0.5) -> int:
    """First checkpoint index where trajectory reaches frac * max(y_traj)."""
    y = np.asarray(y_traj, dtype=np.float64)
    y_max = float(np.max(y))
    y_min = float(np.min(y))
    if y_max <= y_min + 1e-12:
        return len(y) - 1
    thr = y_min + frac * (y_max - y_min)
    hits = np.nonzero(y >= thr)[0]
    return int(hits[0]) if hits.size > 0 else len(y) - 1


def _compute_b_real_tie_half(tb0: int, tb1: int) -> float:
    """SPEC_V3 consistent 0.5 tie handling: 1 if larger cluster 0 born earlier, 0.5 if tie."""
    if tb0 < tb1:
        return 1.0
    if tb0 == tb1:
        return 0.5
    return 0.0


def _sup_f_log1p_twins(
    Y_eval: np.ndarray,
    group_indices: Sequence[np.ndarray],
    token_ids_eval: Sequence[int],
    fixed_t_breaks: Sequence[int],
    n_draws: int,
    seed: int,
) -> Dict[str, float]:
    """Out-of-sample sup-F hinge break on D_eval vs distinct-token twins (log1p scale)."""
    Y = np.asarray(Y_eval, dtype=np.float64)
    group_sizes = [int(len(g)) for g in group_indices]
    f_real: List[float] = []
    for g_i, idx in enumerate(group_indices):
        y_g = np.median(Y[:, idx], axis=1)
        tb = int(fixed_t_breaks[g_i])
        if 2 <= tb <= Y.shape[0] - 2:
            f_val = evaluate_hinge_break_at(y_g, tb)
        else:
            f_val, _ = sup_f_hinge_break(y_g)
        f_real.append(f_val)

    dt_twins = sample_distinct_token_twins(token_ids_eval, group_sizes, n_draws=n_draws, seed=seed)
    f_dt = np.zeros((n_draws, len(group_sizes)), dtype=np.float64)
    for d_i, twin_groups in enumerate(dt_twins):
        for g_i, idx in enumerate(twin_groups):
            y_g = np.median(Y[:, idx], axis=1)
            tb = int(fixed_t_breaks[g_i])
            if 2 <= tb <= Y.shape[0] - 2:
                f_dt[d_i, g_i] = evaluate_hinge_break_at(y_g, tb)
            else:
                f_dt[d_i, g_i], _ = sup_f_hinge_break(y_g)

    log1p_real = float(np.mean(np.log1p(np.maximum(f_real, 0.0))))
    log1p_dt_draws = np.mean(np.log1p(np.maximum(f_dt, 0.0)), axis=1)
    log1p_dt_mean = float(np.mean(log1p_dt_draws))
    p_val = float((1 + np.sum(log1p_dt_draws >= log1p_real)) / (n_draws + 1))
    return {
        "log1p_f_real": log1p_real,
        "log1p_f_dt_twin": log1p_dt_mean,
        "delta_birth_dt_log1p": log1p_real - log1p_dt_mean,
        "p_val_dt": p_val,
    }


# =============================================================================
# 5. Exact 3-Factor BPR_kl Decomposition (fp32 KL over 9-token horizon [t*, t*+8])
# =============================================================================


@torch.no_grad()
def _eval_marked_direction_kl_fp32(
    model: MiniTransformerLM,
    layer: int,
    docs: np.ndarray,
    doc_ids: np.ndarray,
    tok_pos: np.ndarray,
    direction_u: np.ndarray,        # [d_mlp] unit vector (e_j or r_j)
    w_out_u: np.ndarray,            # [d_model] = W_out @ u
    fixed_eps: Optional[float],     # None => exact zero-ablation -(a.u) W_out u; float => -eps * w_hat
    batch_size: int,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Compute exact fp32 KL(p_clean || p_abl) over 9-token horizon [t*, t*+8].

    Returns:
      (mean_kl_horizon_9, mean_kl_immediate, mean_act_sq)
    """
    model.eval()
    u_t = torch.as_tensor(direction_u, dtype=torch.float32, device=device)
    w_t = torch.as_tensor(w_out_u, dtype=torch.float32, device=device)
    w_norm = float(torch.linalg.norm(w_t).item())
    w_hat_t = w_t / max(w_norm, 1e-12)

    n = len(doc_ids)
    kls_h9: List[float] = []
    kls_imm: List[float] = []
    act_sqs: List[float] = []

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        b_docs = doc_ids[start:end]
        b_pos = tok_pos[start:end]
        x = torch.as_tensor(docs[b_docs], dtype=torch.long, device=device)
        B, T = x.shape
        pos_t = torch.as_tensor(b_pos, dtype=torch.long, device=device)
        b_arange = torch.arange(B, device=device)

        # Clean forward (strictly fp32)
        logits_clean, _, a_clean = model(x, capture_layer=layer)
        a_marked = a_clean[b_arange, pos_t, :]  # [B, d_mlp]
        proj = a_marked @ u_t                   # [B]
        act_sqs.extend((proj * proj).cpu().tolist())

        # Perturbation at marked token t* ONLY
        if fixed_eps is None:
            delta_y = -proj[:, None] * w_t[None, :]  # [B, d_model]
        else:
            # Sign-matched fixed-L2-norm directional perturbation: -eps * sign(a.u) * w_hat
            signs = torch.where(proj >= 0, torch.ones_like(proj), -torch.ones_like(proj))
            delta_y = (-float(fixed_eps) * signs)[:, None] * w_hat_t[None, :]

        def _out_hook(y: torch.Tensor) -> torch.Tensor:
            y_mod = y.clone()
            y_mod[b_arange, pos_t, :] = y_mod[b_arange, pos_t, :] + delta_y
            return y_mod

        logits_abl, _, _ = model(x, out_hooks={layer: _out_hook})

        log_p_clean = F.log_softmax(logits_clean.to(torch.float32), dim=-1)
        p_clean = log_p_clean.exp()
        log_p_abl = F.log_softmax(logits_abl.to(torch.float32), dim=-1)
        kl_all = torch.sum(p_clean * (log_p_clean - log_p_abl), dim=-1).clamp_min(0.0)  # [B, T]

        for bi in range(B):
            tp = int(b_pos[bi])
            end_h = min(T, tp + 9)
            kls_imm.append(float(kl_all[bi, tp].item()))
            kls_h9.append(float(kl_all[bi, tp:end_h].mean().item()))

    return float(np.mean(kls_h9)), float(np.mean(kls_imm)), float(np.mean(act_sqs))


def run_bpr_kl_3factor_audit(
    model: MiniTransformerLM,
    layer: int,
    d_eval: np.ndarray,
    a_eval: np.ndarray,
    real_neurons: np.ndarray,
    rot_mats: List[np.ndarray],
    k_top_bpr: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Exact 3-Factor BPR_kl Decomposition: 48 real vs 48 rotated (3 rotation seeds)."""
    w_mats = extract_mlp_weight_mats_fp64(model, layer)
    W_out = w_mats["W_out"]  # [d_model, d_mlp]
    d_mlp = model.cfg.d_mlp

    # 1. Real cohort raw KL, F1 (act^2), F2 (||w_out||^2), and median ||delta_y||
    real_kl_raw: List[float] = []
    real_act_sq: List[float] = []
    real_wnorm_sq: List[float] = []
    real_dy_norms: List[float] = []
    real_exemplars: List[Tuple[int, np.ndarray, np.ndarray]] = []

    for j in real_neurons.tolist():
        doc_ids, tok_pos = _harvest_top_exemplars_one_per_doc(a_eval[:, :, j], k_top_bpr)
        real_exemplars.append((j, doc_ids, tok_pos))
        e_j = np.zeros(d_mlp, dtype=np.float64)
        e_j[j] = 1.0
        w_j = W_out[:, j]
        wn2 = float(np.dot(w_j, w_j))
        kl_h9, _, act2 = _eval_marked_direction_kl_fp32(
            model, layer, d_eval, doc_ids, tok_pos, e_j, w_j, None, batch_size, device
        )
        real_kl_raw.append(kl_h9)
        real_act_sq.append(act2)
        real_wnorm_sq.append(wn2)
        real_dy_norms.append(math.sqrt(max(act2 * wn2, 1e-12)))

    fixed_eps = float(np.median(real_dy_norms))

    # 2. Real cohort matched-norm fixed-epsilon KL (F3 numerator)
    real_kl_fixed: List[float] = []
    for j, doc_ids, tok_pos in real_exemplars:
        e_j = np.zeros(d_mlp, dtype=np.float64)
        e_j[j] = 1.0
        w_j = W_out[:, j]
        kl_f, _, _ = _eval_marked_direction_kl_fp32(
            model, layer, d_eval, doc_ids, tok_pos, e_j, w_j, fixed_eps, batch_size, device
        )
        real_kl_fixed.append(kl_f)

    # 3. Rotated cohorts across 3 rotation seeds (identical selection indices real_neurons)
    rot_kl_raw: List[float] = []
    rot_kl_fixed: List[float] = []
    rot_act_sq: List[float] = []
    rot_wnorm_sq: List[float] = []

    a_eval_flat = a_eval.reshape(-1, d_mlp)
    n_docs, seq_len = d_eval.shape
    for R_s in rot_mats:
        # Project only the selected 48 rotated directions: [N_docs*T, 48]
        R_sub = R_s[real_neurons, :].astype(np.float32)  # [48, d_mlp]
        a_rot_sub = (a_eval_flat @ R_sub.T).reshape(n_docs, seq_len, len(real_neurons))
        for idx_r, j in enumerate(real_neurons.tolist()):
            doc_ids, tok_pos = _harvest_top_exemplars_one_per_doc(a_rot_sub[:, :, idx_r], k_top_bpr)
            r_vec = R_s[j, :]  # unit vector in R^{d_mlp}
            w_r = W_out @ r_vec
            wn2 = float(np.dot(w_r, w_r))
            kl_h9, _, act2 = _eval_marked_direction_kl_fp32(
                model, layer, d_eval, doc_ids, tok_pos, r_vec, w_r, None, batch_size, device
            )
            kl_f, _, _ = _eval_marked_direction_kl_fp32(
                model, layer, d_eval, doc_ids, tok_pos, r_vec, w_r, fixed_eps, batch_size, device
            )
            rot_kl_raw.append(kl_h9)
            rot_kl_fixed.append(kl_f)
            rot_act_sq.append(act2)
            rot_wnorm_sq.append(wn2)

    eps = 1e-12
    bpr_kl = float(np.mean(real_kl_raw) / max(float(np.mean(rot_kl_raw)), eps))
    f1_energy = float(np.mean(real_act_sq) / max(float(np.mean(rot_act_sq)), eps))
    f2_wnorm = float(np.mean(real_wnorm_sq) / max(float(np.mean(rot_wnorm_sq)), eps))
    f3_align = float(np.mean(real_kl_fixed) / max(float(np.mean(rot_kl_fixed)), eps))
    f123_product = f1_energy * f2_wnorm * f3_align

    return {
        "bpr_kl": bpr_kl,
        "F1_act_energy": f1_energy,
        "F2_write_norm": f2_wnorm,
        "F3_matched_norm_align": f3_align,
        "F1_x_F2_x_F3": f123_product,
        "fixed_eps": fixed_eps,
        "mean_kl_real_raw": float(np.mean(real_kl_raw)),
        "mean_kl_rot_raw": float(np.mean(rot_kl_raw)),
        "mean_kl_real_fixed": float(np.mean(real_kl_fixed)),
        "mean_kl_rot_fixed": float(np.mean(rot_kl_fixed)),
        "n_real": int(len(real_neurons)),
        "n_rot_seeds": int(len(rot_mats)),
    }


# =============================================================================
# 6. Exact fp32 Upstream Driver Screening & Bidirectional Causal Primacy d_old
# =============================================================================


def _compute_upstream_drivers_agrad_fp32(
    model: MiniTransformerLM,
    target_layer: int,
    target_neuron: int,
    docs: np.ndarray,
    doc_ids: np.ndarray,
    tok_pos: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Exact fp32 a * grad upstream MLP driver attribution across layers 0..target_layer-1.

    Automatically propagates through post_mlp_ln in Post-Norm models!
    Returns [target_layer, d_mlp] mean attribution score.
    """
    model.eval()
    n = len(doc_ids)
    x = torch.as_tensor(docs[doc_ids], dtype=torch.long, device=device)
    pos_t = torch.as_tensor(tok_pos, dtype=torch.long, device=device)
    b_arange = torch.arange(n, device=device)

    saved_acts: Dict[int, torch.Tensor] = {}

    def _make_hook(li: int):
        def _hook(a: torch.Tensor) -> torch.Tensor:
            a.retain_grad()
            saved_acts[li] = a
            return a
        return _hook

    hooks = {li: _make_hook(li) for li in range(target_layer)}
    model.zero_grad(set_to_none=True)
    _, _, a_tgt = model(x, capture_layer=target_layer, act_hooks=hooks)
    obj = a_tgt[b_arange, pos_t, target_neuron].sum()
    obj.backward()

    scores = np.zeros((target_layer, model.cfg.d_mlp), dtype=np.float64)
    for li in range(target_layer):
        a_l = saved_acts[li].detach()
        g_l = saved_acts[li].grad.detach()
        # Marked-token attribution a * grad averaged over examples
        attr = (a_l[b_arange, pos_t, :] * g_l[b_arange, pos_t, :]).mean(dim=0)
        scores[li] = attr.to(torch.float64).cpu().numpy()

    model.zero_grad(set_to_none=True)
    return scores


@torch.no_grad()
def _marked_upstream_zero_ablation_fp32(
    model: MiniTransformerLM,
    target_layer: int,
    target_neuron: int,
    upstream_drivers: Sequence[Tuple[int, int]],
    docs: np.ndarray,
    doc_ids: np.ndarray,
    tok_pos: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    """Exact fp32 marked-token-only zero ablation of upstream_drivers."""
    model.eval()
    n = len(doc_ids)
    x = torch.as_tensor(docs[doc_ids], dtype=torch.long, device=device)
    pos_t = torch.as_tensor(tok_pos, dtype=torch.long, device=device)
    b_arange = torch.arange(n, device=device)

    _, _, a_clean = model(x, capture_layer=target_layer)
    clean_vals = a_clean[b_arange, pos_t, target_neuron].to(torch.float64).cpu().numpy()

    by_layer: Dict[int, List[int]] = {}
    for ul, un in upstream_drivers:
        by_layer.setdefault(ul, []).append(un)

    hooks: Dict[int, Any] = {}
    for ul, units in by_layer.items():
        u_idx = torch.as_tensor(units, dtype=torch.long, device=device)

        def _make_abl(uidx: torch.Tensor):
            def _hook(a: torch.Tensor) -> torch.Tensor:
                a_mod = a.clone()
                # Zero ONLY at marked token pos_t
                a_mod[b_arange[:, None], pos_t[:, None], uidx[None, :]] = 0.0
                return a_mod
            return _hook

        hooks[ul] = _make_abl(u_idx)

    _, _, a_abl = model(x, capture_layer=target_layer, act_hooks=hooks)
    abl_vals = a_abl[b_arange, pos_t, target_neuron].to(torch.float64).cpu().numpy()

    e_clean = float(np.mean(clean_vals))
    e_abl = float(np.mean(abl_vals))
    denom = max(float(np.mean(np.abs(clean_vals))), 1e-6)
    i_marked = float((e_clean - e_abl) / denom)
    return {"e_clean": e_clean, "e_abl": e_abl, "i_marked": i_marked}


@torch.no_grad()
def _off_token_null_kl_gate_fp32(
    model: MiniTransformerLM,
    layer: int,
    neuron: int,
    docs: np.ndarray,
    a_eval: np.ndarray,
    doc_ids: np.ndarray,
    device: torch.device,
    seed: int = 0,
) -> float:
    """SPEC_V3 off-token null: ablate a true random non-firing token (|a| < median(|a|)) in same seq."""
    model.eval()
    rng = np.random.default_rng(seed)
    n = min(len(doc_ids), 8)
    b_docs = doc_ids[:n]
    off_pos = []
    for d in b_docs:
        abs_a = np.abs(a_eval[d, :, neuron])
        med = float(np.median(abs_a))
        cands = np.nonzero(abs_a <= med)[0]
        off_pos.append(int(rng.choice(cands)) if cands.size > 0 else 0)

    x = torch.as_tensor(docs[b_docs], dtype=torch.long, device=device)
    pos_t = torch.as_tensor(off_pos, dtype=torch.long, device=device)
    b_arange = torch.arange(n, device=device)

    logits_clean, _, _ = model(x)

    def _hook(a: torch.Tensor) -> torch.Tensor:
        a_mod = a.clone()
        a_mod[b_arange, pos_t, neuron] = 0.0
        return a_mod

    logits_abl, _, _ = model(x, act_hooks={layer: _hook})
    log_pc = F.log_softmax(logits_clean.to(torch.float32), dim=-1)
    pc = log_pc.exp()
    log_pa = F.log_softmax(logits_abl.to(torch.float32), dim=-1)
    kl = torch.sum(pc * (log_pc - log_pa), dim=-1).clamp_min(0.0)
    return float(kl[b_arange, pos_t].mean().item())


# =============================================================================
# 7. Full Part A Audit on One Trained Model
# =============================================================================


def audit_single_model(
    cfg: ModelConfig,
    cell_name: str,
    seed: int,
    checkpoints: Dict[int, Dict[str, torch.Tensor]],
    ckpt_steps: Sequence[int],
    corpus: CorpusBundle,
    audit_layer: int,
    n_panel: int,
    k_ex: int,
    n_twin_draws: int,
    n_causal: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.time()
    step_5 = int(ckpt_steps[1])    # 5%
    step_10 = int(ckpt_steps[2])   # 10%
    step_final = int(ckpt_steps[-1])  # 100%

    model = MiniTransformerLM(cfg).to(device=device, dtype=torch.float32)

    # Load final checkpoint first to select panel & extract D_select, D_cluster, D_eval states
    model.load_state_dict(checkpoints[step_final])
    val_loss_final = evaluate_val_loss(model, corpus.d_eval, batch_size, device)

    h_sel_final, a_sel_final = extract_layer_states_fp32(model, corpus.d_select, audit_layer, batch_size, device)
    h_cl_final, a_cl_final = extract_layer_states_fp32(model, corpus.d_cluster, audit_layer, batch_size, device)
    h_ev_final, a_ev_final = extract_layer_states_fp32(model, corpus.d_eval, audit_layer, batch_size, device)
    w_mats_final = extract_mlp_weight_mats_fp64(model, audit_layer)

    # Select n_panel active real neurons deterministically on D_select (matched for rotated!)
    rng = np.random.default_rng(1000 + seed)
    act_std = a_sel_final.reshape(-1, cfg.d_mlp).std(axis=0)
    active_pool = np.nonzero(act_std > 1e-4)[0]
    if active_pool.size < n_panel:
        active_pool = np.arange(cfg.d_mlp)
    real_neurons = np.sort(rng.choice(active_pool, size=min(n_panel, active_pool.size), replace=False))

    # 3 Haar-random orthogonal rotation matrices in O(d_mlp)
    rot_mats = [_haar_orthogonal_fp64(cfg.d_mlp, seed=5000 + seed * 10 + s) for s in range(3)]

    # --- 3. Exact 3-Factor BPR_kl Decomposition (at t_final) ---
    k_top_bpr = min(16, len(corpus.d_eval) // 2)
    bpr_res = run_bpr_kl_3factor_audit(
        model=model,
        layer=audit_layer,
        d_eval=corpus.d_eval,
        a_eval=a_ev_final,
        real_neurons=real_neurons,
        rot_mats=rot_mats,
        k_top_bpr=k_top_bpr,
        batch_size=batch_size,
        device=device,
    )

    # Harvest top exemplars on D_cluster and D_eval for real neurons & rot_0 virtual neurons
    n_cl_docs, seq_len = corpus.d_cluster.shape
    n_ev_docs = corpus.d_eval.shape[0]
    R0_sub = rot_mats[0][real_neurons, :].astype(np.float32)  # [n_panel, d_mlp]
    a_cl_rot0_final = (a_cl_final.reshape(-1, cfg.d_mlp) @ R0_sub.T).reshape(n_cl_docs, seq_len, len(real_neurons))
    a_ev_rot0_final = (a_ev_final.reshape(-1, cfg.d_mlp) @ R0_sub.T).reshape(n_ev_docs, seq_len, len(real_neurons))

    real_cl_ex: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    real_ev_ex: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    rot_cl_ex: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    rot_ev_ex: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for idx_n, j in enumerate(real_neurons.tolist()):
        real_cl_ex[j] = _harvest_top_exemplars_one_per_doc(a_cl_final[:, :, j], k_ex)
        real_ev_ex[j] = _harvest_top_exemplars_one_per_doc(a_ev_final[:, :, j], k_ex)
        rot_cl_ex[idx_n] = _harvest_top_exemplars_one_per_doc(a_cl_rot0_final[:, :, idx_n], k_ex)
        rot_ev_ex[idx_n] = _harvest_top_exemplars_one_per_doc(a_ev_rot0_final[:, :, idx_n], k_ex)

    # Extract trajectories across all 8 checkpoints for Ward birth detection & Shapley
    T_ckpts = len(ckpt_steps)
    real_cl_traj = np.zeros((len(real_neurons), T_ckpts, k_ex), dtype=np.float32)
    real_ev_traj = np.zeros((len(real_neurons), T_ckpts, k_ex), dtype=np.float32)
    rot_cl_traj = np.zeros((len(real_neurons), T_ckpts, k_ex), dtype=np.float32)
    rot_ev_traj = np.zeros((len(real_neurons), T_ckpts, k_ex), dtype=np.float32)

    # Cache states/weights at step_5 and step_10 for Procrustes + Shapley + Grafting
    saved_h_sel: Dict[int, np.ndarray] = {step_final: h_sel_final}
    saved_h_ev: Dict[int, np.ndarray] = {step_final: h_ev_final}
    saved_W_panel: Dict[int, Dict[int, MLPWeightsFP32]] = {
        step_final: {j: extract_mlp_weights_fp32(model, audit_layer, j) for j in real_neurons.tolist()}
    }

    for t_i, st in enumerate(ckpt_steps):
        if st == step_final:
            a_cl_t = a_cl_final
            a_ev_t = a_ev_final
        else:
            model.load_state_dict(checkpoints[st])
            _, a_cl_t = extract_layer_states_fp32(model, corpus.d_cluster, audit_layer, batch_size, device)
            h_ev_t, a_ev_t = extract_layer_states_fp32(model, corpus.d_eval, audit_layer, batch_size, device)
            if st in (step_5, step_10):
                h_sel_t, _ = extract_layer_states_fp32(model, corpus.d_select, audit_layer, batch_size, device)
                saved_h_sel[st] = h_sel_t
                saved_h_ev[st] = h_ev_t
                saved_W_panel[st] = {
                    j: extract_mlp_weights_fp32(model, audit_layer, j) for j in real_neurons.tolist()
                }

        a_cl_rot0_t = (a_cl_t.reshape(-1, cfg.d_mlp) @ R0_sub.T).reshape(n_cl_docs, seq_len, len(real_neurons))
        a_ev_rot0_t = (a_ev_t.reshape(-1, cfg.d_mlp) @ R0_sub.T).reshape(n_ev_docs, seq_len, len(real_neurons))

        for idx_n, j in enumerate(real_neurons.tolist()):
            d_c, p_c = real_cl_ex[j]
            d_e, p_e = real_ev_ex[j]
            real_cl_traj[idx_n, t_i] = a_cl_t[d_c, p_c, j]
            real_ev_traj[idx_n, t_i] = a_ev_t[d_e, p_e, j]

            rd_c, rp_c = rot_cl_ex[idx_n]
            rd_e, rp_e = rot_ev_ex[idx_n]
            rot_cl_traj[idx_n, t_i] = a_cl_rot0_t[rd_c, rp_c, idx_n]
            rot_ev_traj[idx_n, t_i] = a_ev_rot0_t[rd_e, rp_e, idx_n]

    # --- 1 & 2. Full-Rank fp64 Procrustes + Raw/Angular Shapley + Grafting (5%->100% and 10%->100%) ---
    n_cal = min(max(2048, 4 * cfg.d_model), h_sel_final.shape[0] * h_sel_final.shape[1])
    n_ev_flat = h_ev_final.shape[0] * h_ev_final.shape[1]
    cal_idx = rng.choice(h_sel_final.shape[0] * h_sel_final.shape[1], size=n_cal, replace=False)
    ev_r2_idx = rng.choice(n_ev_flat, size=min(n_cal, n_ev_flat), replace=False)
    bg_idx = rng.choice(n_ev_flat, size=min(512, n_ev_flat), replace=False)

    h_sel_final_flat = h_sel_final.reshape(-1, cfg.d_model)
    h_ev_final_flat = h_ev_final.reshape(-1, cfg.d_model)
    H_f_cal = h_sel_final_flat[cal_idx].astype(np.float64)
    H_f_ev_r2 = h_ev_final_flat[ev_r2_idx].astype(np.float64)
    H_f_bg = h_ev_final_flat[bg_idx]

    shapley_summary: Dict[str, Any] = {}
    for pair_label, st_early in (("5_to_100", step_5), ("10_to_100", step_10)):
        h_sel_e_flat = saved_h_sel[st_early].reshape(-1, cfg.d_model)
        h_ev_e_flat = saved_h_ev[st_early].reshape(-1, cfg.d_model)
        H_e_cal = h_sel_e_flat[cal_idx].astype(np.float64)
        H_e_ev_r2 = h_ev_e_flat[ev_r2_idx].astype(np.float64)

        Q = fit_procrustes_fp64(H_e_cal, H_f_cal)
        H_pred_cal = H_e_cal @ Q
        alpha_cal = float(
            np.sum(H_f_cal * H_pred_cal) / max(float(np.sum(H_pred_cal * H_pred_cal)), 1e-12)
        )
        H_pred = H_e_ev_r2 @ Q
        ss_res_unscaled = float(np.sum((H_f_ev_r2 - H_pred) ** 2))
        ss_res_scaled = float(np.sum((H_f_ev_r2 - alpha_cal * H_pred) ** 2))
        ss_tot_uncentered = float(np.sum(H_f_ev_r2 ** 2))
        r2_heldout = 1.0 - ss_res_unscaled / max(ss_tot_uncentered, 1e-12)
        r2_scale_adj = 1.0 - ss_res_scaled / max(ss_tot_uncentered, 1e-12)
        cos_sim_ev = float(
            np.mean(
                np.sum(H_f_ev_r2 * H_pred, axis=1)
                / np.maximum(
                    np.linalg.norm(H_f_ev_r2, axis=1) * np.linalg.norm(H_pred, axis=1), 1e-12
                )
            )
        )

        H_e_bg = h_ev_e_flat[bg_idx]
        H_f_bg_proc = apply_procrustes_to_states(H_f_bg, Q)

        recs = []
        g_ef_list, g_fe_list, g_ee_list, g_ff_list = [], [], [], []
        max_closure = 0.0
        for j in real_neurons.tolist():
            d_e, p_e = real_ev_ex[j]
            h_e_top = saved_h_ev[st_early][d_e, p_e, :]
            h_f_top = h_ev_final[d_e, p_e, :]
            h_f_top_proc = apply_procrustes_to_states(h_f_top, Q)

            W_e = saved_W_panel[st_early][j]
            W_f = saved_W_panel[step_final][j]
            W_f_proc = apply_procrustes_to_weights(W_f, Q)

            sh = shapley_raw_and_angular_fp64(
                W1=W_e,
                h1_top=h_e_top,
                h1_bg=H_e_bg,
                W2_proc=W_f_proc,
                h2_top_proc=h_f_top_proc,
                h2_bg_proc=H_f_bg_proc,
            )
            max_closure = max(max_closure, sh["closure_err_raw"], sh["closure_err_ang"], sh["closure_err_zang"])
            recs.append(sh)

            # Grafting AUROC G(t_w, t_h)
            h_e_both = np.concatenate([h_e_top, H_e_bg], axis=0)
            h_f_both_proc = np.concatenate([h_f_top_proc, H_f_bg_proc], axis=0)
            mask = np.zeros(h_e_both.shape[0], dtype=bool)
            mask[: len(d_e)] = True
            g_ee_list.append(cross_checkpoint_grafting_auroc(W_e, h_e_both, mask))
            g_ff_list.append(cross_checkpoint_grafting_auroc(W_f_proc, h_f_both_proc, mask))
            g_ef_list.append(cross_checkpoint_grafting_auroc(W_e, h_f_both_proc, mask))
            g_fe_list.append(cross_checkpoint_grafting_auroc(W_f_proc, h_e_both, mask))

        if max_closure >= 1e-10:
            raise AssertionError(f"fp64 Shapley closure error {max_closure:.3e} >= 1e-10 for {cell_name}")

        def _m(key: str) -> float:
            return float(np.mean([r[key] for r in recs]))

        shapley_summary[pair_label] = {
            "procrustes_r2_heldout": float(r2_heldout),
            "procrustes_r2_scale_adjusted": float(r2_scale_adj),
            "procrustes_alpha_cal": float(alpha_cal),
            "procrustes_cos_sim": float(cos_sim_ev),
            "procrustes_n_cal": int(n_cal),
            "r2_gate_pass_085": bool(max(r2_heldout, r2_scale_adj) > 0.85),
            "max_closure_err_fp64": float(max_closure),
            "delta_a_raw": _m("delta_a_raw"),
            "delta_weight_raw": _m("delta_weight_raw"),
            "delta_upstream_raw": _m("delta_upstream_raw"),
            "r_frozen_raw": float(np.median([r["r_frozen_raw"] for r in recs])),
            "wt_share_raw": _m("wt_share_raw"),
            "delta_a_ang": _m("delta_a_ang"),
            "delta_weight_ang": _m("delta_weight_ang"),
            "delta_upstream_ang": _m("delta_upstream_ang"),
            "r_frozen_ang": float(np.median([r["r_frozen_ang"] for r in recs])),
            "wt_share_ang": _m("wt_share_ang"),
            "delta_weight_zang": _m("delta_weight_zang"),
            "delta_upstream_zang": _m("delta_upstream_zang"),
            "r_frozen_zang": float(np.median([r["r_frozen_zang"] for r in recs])),
            "G_early_early": float(np.mean(g_ee_list)),
            "G_final_final": float(np.mean(g_ff_list)),
            "G_early_final": float(np.mean(g_ef_list)),
            "G_final_early": float(np.mean(g_fe_list)),
            "G_diff_ef_minus_fe": float(np.mean(g_ef_list) - np.mean(g_fe_list)),
        }

    # --- 4. Matched h_perp Ward Geometry (ward_real vs ward_rot BOTH in h_perp space!) ---
    def _ward_eval_cohort(is_rotated: bool) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        b_vals: List[float] = []
        delta_dt_vals: List[float] = []
        p_dt_vals: List[float] = []
        multimode_records: List[Dict[str, Any]] = []

        for idx_n, j in enumerate(real_neurons.tolist()):
            if not is_rotated:
                d_c, p_c = real_cl_ex[j]
                d_e, p_e = real_ev_ex[j]
                Y_cl = real_cl_traj[idx_n]  # [T, k_ex]
                Y_ev = real_ev_traj[idx_n]
                if cfg.act_type == "gelu":
                    W_basis = w_mats_final["W_in"][j]
                else:
                    W_basis = np.stack([w_mats_final["W_g"][j], w_mats_final["W_u"][j]], axis=0)
            else:
                d_c, p_c = rot_cl_ex[idx_n]
                d_e, p_e = rot_ev_ex[idx_n]
                Y_cl = rot_cl_traj[idx_n]
                Y_ev = rot_ev_traj[idx_n]
                r_vec = rot_mats[0][j, :]
                if cfg.act_type == "gelu":
                    W_basis = r_vec @ w_mats_final["W_in"]  # [d_model]
                else:
                    W_basis = np.stack(
                        [r_vec @ w_mats_final["W_g"], r_vec @ w_mats_final["W_u"]], axis=0
                    )

            h_cl_perp = orthogonalize_residuals(h_cl_final[d_c, p_c, :], W_basis)
            h_ev_perp = orthogonalize_residuals(h_ev_final[d_e, p_e, :], W_basis)

            labels_cl, centroids = ward_cluster_fit(h_cl_perp, n_clusters=2, normalize=True)
            labels_ev = assign_nearest_centroid(h_ev_perp, centroids, normalize=True)

            cl_g0 = np.nonzero(labels_cl == 0)[0]
            cl_g1 = np.nonzero(labels_cl == 1)[0]
            ev_g0 = np.nonzero(labels_ev == 0)[0]
            ev_g1 = np.nonzero(labels_ev == 1)[0]
            if cl_g0.size < 2 or cl_g1.size < 2 or ev_g0.size < 2 or ev_g1.size < 2:
                continue

            # Birth steps on D_eval (consistent with SPEC_V3) and fixed t_b from D_cluster
            tb0_ev = _threshold_birth_step(np.median(Y_ev[:, ev_g0], axis=1))
            tb1_ev = _threshold_birth_step(np.median(Y_ev[:, ev_g1], axis=1))
            b_val = _compute_b_real_tie_half(tb0_ev, tb1_ev)
            b_vals.append(b_val)

            _, tb0_supf = sup_f_hinge_break(np.median(Y_cl[:, cl_g0], axis=1))
            _, tb1_supf = sup_f_hinge_break(np.median(Y_cl[:, cl_g1], axis=1))
            ev_toks = [int(corpus.d_eval[int(d_e[k]), int(p_e[k])]) for k in range(len(d_e))]
            twin_res = _sup_f_log1p_twins(
                Y_eval=Y_ev,
                group_indices=[ev_g0, ev_g1],
                token_ids_eval=ev_toks,
                fixed_t_breaks=[tb0_supf, tb1_supf],
                n_draws=n_twin_draws,
                seed=7000 + seed * 1000 + (500 if is_rotated else 0) + j,
            )
            delta_dt_vals.append(twin_res["delta_birth_dt_log1p"])
            p_dt_vals.append(twin_res["p_val_dt"])

            older_c = 0 if tb0_ev <= tb1_ev else 1
            younger_c = 1 - older_c
            multimode_records.append(
                {
                    "neuron": int(j),
                    "cl_docs_A": d_c[labels_cl == older_c],
                    "cl_pos_A": p_c[labels_cl == older_c],
                    "cl_docs_B": d_c[labels_cl == younger_c],
                    "cl_pos_B": p_c[labels_cl == younger_c],
                    "ev_docs_A": d_e[labels_ev == older_c],
                    "ev_pos_A": p_e[labels_ev == older_c],
                    "ev_docs_B": d_e[labels_ev == younger_c],
                    "ev_pos_B": p_e[labels_ev == younger_c],
                    "b_val": b_val,
                    "delta_dt": twin_res["delta_birth_dt_log1p"],
                }
            )

        summary = {
            "n_multimode": int(len(b_vals)),
            "b_mean": float(np.mean(b_vals)) if b_vals else 0.5,
            "delta_birth_dt_log1p": float(np.mean(delta_dt_vals)) if delta_dt_vals else 0.0,
            "frac_p_lt_005": float(np.mean([p < 0.05 for p in p_dt_vals])) if p_dt_vals else 0.0,
        }
        return summary, multimode_records

    ward_real_sum, real_mm_recs = _ward_eval_cohort(is_rotated=False)
    ward_rot_sum, _ = _ward_eval_cohort(is_rotated=True)

    # --- 4b. Bidirectional Causal Primacy d_old (on final model, strictly fp32) ---
    model.load_state_dict(checkpoints[step_final])
    d_old_vals: List[float] = []
    i_ab_vals: List[float] = []
    i_ba_vals: List[float] = []
    i_null_vals: List[float] = []
    off_tok_kls: List[float] = []

    top_k_drivers = min(16, cfg.d_mlp // 4)
    causal_subset = real_mm_recs[: min(n_causal, len(real_mm_recs))]
    for idx_c, rec in enumerate(causal_subset):
        j = rec["neuron"]
        scores_a = _compute_upstream_drivers_agrad_fp32(
            model, audit_layer, j, corpus.d_cluster, rec["cl_docs_A"][:12], rec["cl_pos_A"][:12], device
        )
        scores_b = _compute_upstream_drivers_agrad_fp32(
            model, audit_layer, j, corpus.d_cluster, rec["cl_docs_B"][:12], rec["cl_pos_B"][:12], device
        )
        flat_a = scores_a.ravel()
        flat_b = scores_b.ravel()
        U_A = [(int(f // cfg.d_mlp), int(f % cfg.d_mlp)) for f in np.argsort(-flat_a)[:top_k_drivers]]
        U_B = [(int(f // cfg.d_mlp), int(f % cfg.d_mlp)) for f in np.argsort(-flat_b)[:top_k_drivers]]

        res_ab = _marked_upstream_zero_ablation_fp32(
            model, audit_layer, j, U_A, corpus.d_eval, rec["ev_docs_B"][:12], rec["ev_pos_B"][:12], device
        )
        res_ba = _marked_upstream_zero_ablation_fp32(
            model, audit_layer, j, U_B, corpus.d_eval, rec["ev_docs_A"][:12], rec["ev_pos_A"][:12], device
        )
        i_ab_vals.append(res_ab["i_marked"])
        i_ba_vals.append(res_ba["i_marked"])
        d_old_vals.append(res_ab["i_marked"] - res_ba["i_marked"])

        # Random-neuron null (bounded by mean(|a_clean|))
        if len(causal_subset) > 1:
            null_rec = causal_subset[(idx_c + 1) % len(causal_subset)]
            res_null = _marked_upstream_zero_ablation_fp32(
                model,
                audit_layer,
                null_rec["neuron"],
                U_A,
                corpus.d_eval,
                null_rec["ev_docs_B"][:12],
                null_rec["ev_pos_B"][:12],
                device,
            )
            i_null_vals.append(res_null["i_marked"])

        off_kl = _off_token_null_kl_gate_fp32(
            model, audit_layer, j, corpus.d_eval, a_ev_final, rec["ev_docs_B"], device, seed=seed + idx_c
        )
        off_tok_kls.append(off_kl)

    elapsed = time.time() - t0
    _log(
        f"  Audited {cell_name} seed={seed} ({elapsed:.1f}s): "
        f"val_loss={val_loss_final:.3f}, R2(5->100)={shapley_summary['5_to_100']['procrustes_r2_heldout']:.3f}, "
        f"BPR_kl={bpr_res['bpr_kl']:.2f} (F1={bpr_res['F1_act_energy']:.2f}, F2={bpr_res['F2_write_norm']:.2f}, "
        f"F3={bpr_res['F3_matched_norm_align']:.2f}), "
        f"b_real={ward_real_sum['b_mean']:.3f} vs b_rot={ward_rot_sum['b_mean']:.3f}, "
        f"d_old={float(np.mean(d_old_vals)) if d_old_vals else 0.0:+.3f}"
    )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "cell": cell_name,
        "norm_type": cfg.norm_type,
        "act_type": cfg.act_type,
        "seed": int(seed),
        "val_loss_final": float(val_loss_final),
        "shapley": shapley_summary,
        "bpr_kl_3factor": bpr_res,
        "ward_h_perp": {
            "b_real": ward_real_sum["b_mean"],
            "b_rot": ward_rot_sum["b_mean"],
            "delta_birth_dt_log1p_real": ward_real_sum["delta_birth_dt_log1p"],
            "delta_birth_dt_log1p_rot": ward_rot_sum["delta_birth_dt_log1p"],
            "n_multimode_real": ward_real_sum["n_multimode"],
            "n_multimode_rot": ward_rot_sum["n_multimode"],
            "frac_p_lt_005_real": ward_real_sum["frac_p_lt_005"],
            "frac_p_lt_005_rot": ward_rot_sum["frac_p_lt_005"],
        },
        "causal_primacy": {
            "n_causal": int(len(d_old_vals)),
            "i_marked_A_to_B": float(np.mean(i_ab_vals)) if i_ab_vals else 0.0,
            "i_marked_B_to_A": float(np.mean(i_ba_vals)) if i_ba_vals else 0.0,
            "d_old": float(np.mean(d_old_vals)) if d_old_vals else 0.0,
            "i_null_rand_neuron": float(np.mean(i_null_vals)) if i_null_vals else 0.0,
            "off_token_kl_max": float(max(off_tok_kls)) if off_tok_kls else 0.0,
            "off_token_kl_gate_pass": bool((max(off_tok_kls) if off_tok_kls else 0.0) < 0.01),
        },
    }


# =============================================================================
# 8. Part B — Direct Counterfactual Historical-Causation Replay
# =============================================================================


def _auroc_mann_whitney(scores: np.ndarray, pos_mask: np.ndarray) -> float:
    y = np.asarray(pos_mask, dtype=bool)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(scores, method="average")
    u = float(np.sum(ranks[y]) - n_pos * (n_pos + 1) / 2.0)
    return float(u / (n_pos * n_neg))


def _select_counterfactual_neurons(
    cfg: ModelConfig,
    ckpt_early: Dict[str, torch.Tensor],
    ckpt_final: Dict[str, torch.Tensor],
    corpus: CorpusBundle,
    audit_layer: int,
    n_target: int,
    k_ex: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Select N multi-mode neurons in audit_layer with disjoint top token sets T_A (earlier) & T_B (later)."""
    model = MiniTransformerLM(cfg).to(device=device, dtype=torch.float32)

    model.load_state_dict(ckpt_early)
    _, a_cl_early = extract_layer_states_fp32(model, corpus.d_cluster, audit_layer, batch_size, device)

    model.load_state_dict(ckpt_final)
    h_cl_final, a_cl_final = extract_layer_states_fp32(model, corpus.d_cluster, audit_layer, batch_size, device)
    w_mats = extract_mlp_weight_mats_fp64(model, audit_layer)

    # Exclude top-32 ultra-frequent stopwords/function tokens from T_A so Arm 2 doesn't corrupt grammar
    top_stop_k = min(32, max(8, cfg.vocab_size // 64))
    stopwords = set(np.argsort(-corpus.token_freqs)[:top_stop_k].tolist())

    # Candidate pool: scan up to 256 active neurons with highest kurtosis/variance
    a_flat = a_cl_final.reshape(-1, cfg.d_mlp)
    stds = a_flat.std(axis=0)
    cand_neurons = np.argsort(-stds)[: min(256, cfg.d_mlp)]

    candidates: List[Dict[str, Any]] = []
    for j in cand_neurons.tolist():
        d_c, p_c = _harvest_top_exemplars_one_per_doc(a_cl_final[:, :, j], k_ex)
        if cfg.act_type == "gelu":
            W_basis = w_mats["W_in"][j]
        else:
            W_basis = np.stack([w_mats["W_g"][j], w_mats["W_u"][j]], axis=0)
        h_perp = orthogonalize_residuals(h_cl_final[d_c, p_c, :], W_basis)
        labels, _ = ward_cluster_fit(h_perp, n_clusters=2, normalize=True)
        g0 = np.nonzero(labels == 0)[0]
        g1 = np.nonzero(labels == 1)[0]
        if g0.size < 3 or g1.size < 3:
            continue

        # Earlier-emerging mode A = higher relative early activation (a_early / a_final)
        r0 = float(np.median(a_cl_early[d_c[g0], p_c[g0], j]) / max(float(np.median(a_cl_final[d_c[g0], p_c[g0], j])), 1e-6))
        r1 = float(np.median(a_cl_early[d_c[g1], p_c[g1], j]) / max(float(np.median(a_cl_final[d_c[g1], p_c[g1], j])), 1e-6))
        if r0 >= r1:
            idx_A, idx_B = g0, g1
            early_gap = r0 - r1
        else:
            idx_A, idx_B = g1, g0
            early_gap = r1 - r0

        toks_A_raw = [int(corpus.d_cluster[d_c[k], p_c[k]]) for k in idx_A]
        toks_B_raw = [int(corpus.d_cluster[d_c[k], p_c[k]]) for k in idx_B]

        # Count non-stopword tokens in each mode
        cnt_A: Dict[int, int] = {}
        for t in toks_A_raw:
            if t not in stopwords:
                cnt_A[t] = cnt_A.get(t, 0) + 1
        cnt_B: Dict[int, int] = {}
        for t in toks_B_raw:
            if t not in stopwords:
                cnt_B[t] = cnt_B.get(t, 0) + 1

        # Top-3 signature tokens per mode, strictly disjoint
        top_A = [t for t, _ in sorted(cnt_A.items(), key=lambda kv: (-kv[1], kv[0]))[:4]]
        top_A_set = set(top_A)
        top_B = [t for t, _ in sorted(cnt_B.items(), key=lambda kv: (-kv[1], kv[0])) if t not in top_A_set][:4]

        if not top_A or not top_B:
            continue

        # Check that T_B actually appears in D_eval (so we can evaluate AUROC cleanly)
        eval_toks_flat = corpus.d_eval.ravel()
        n_ev_B = int(np.isin(eval_toks_flat, top_B).sum())
        n_ev_A = int(np.isin(eval_toks_flat, top_A).sum())
        if n_ev_B < 5 or n_ev_A < 5:
            continue

        candidates.append(
            {
                "neuron": int(j),
                "T_A": top_A,
                "T_B": top_B,
                "early_gap": float(early_gap),
                "n_ev_A": n_ev_A,
                "n_ev_B": n_ev_B,
            }
        )

    # Sort by early_gap descending so A is genuinely earlier-emerging than B
    candidates.sort(key=lambda c: (-c["early_gap"], -min(c["n_ev_A"], c["n_ev_B"])))

    # Greedily select n_target neurons keeping T_A_union and T_B_union strictly disjoint!
    selected: List[Dict[str, Any]] = []
    T_A_union: set[int] = set()
    T_B_union: set[int] = set()
    for c in candidates:
        tA = [t for t in c["T_A"] if t not in T_B_union]
        tB = [t for t in c["T_B"] if t not in T_A_union and t not in set(tA)]
        if not tA or not tB:
            continue
        c_clean = dict(c)
        c_clean["T_A"] = tA[:3]
        c_clean["T_B"] = tB[:3]
        selected.append(c_clean)
        T_A_union.update(c_clean["T_A"])
        T_B_union.update(c_clean["T_B"])
        if len(selected) >= n_target:
            break

    # Matched control neurons: active neurons whose top tokens on D_cluster do NOT overlap T_A_union
    sel_ids = {c["neuron"] for c in selected}
    controls: List[Dict[str, Any]] = []
    for j in cand_neurons.tolist():
        if j in sel_ids:
            continue
        d_c, p_c = _harvest_top_exemplars_one_per_doc(a_cl_final[:, :, j], min(16, k_ex))
        toks_j = [int(corpus.d_cluster[d_c[k], p_c[k]]) for k in range(len(d_c))]
        cnt_j: Dict[int, int] = {}
        for t in toks_j:
            if t not in stopwords and t not in T_A_union:
                cnt_j[t] = cnt_j.get(t, 0) + 1
        top_ctrl = [t for t, _ in sorted(cnt_j.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
        if not top_ctrl:
            continue
        if int(np.isin(corpus.d_eval.ravel(), top_ctrl).sum()) < 5:
            continue
        controls.append({"neuron": int(j), "T_ctrl": top_ctrl})
        if len(controls) >= len(selected):
            break

    # Pick a neutral replacement token outside T_A_union U T_B_union (mid-frequency token)
    forbidden = T_A_union | T_B_union
    freq_order = np.argsort(-corpus.token_freqs)
    neutral_tok = 0
    for tok in freq_order[top_stop_k:]:
        ti = int(tok)
        if ti not in forbidden and corpus.token_freqs[ti] > 0:
            neutral_tok = ti
            break

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "targets": selected,
        "controls": controls,
        "T_A_union": sorted(T_A_union),
        "T_B_union": sorted(T_B_union),
        "neutral_tok": int(neutral_tok),
    }


def _replay_from_step(
    cfg: ModelConfig,
    ckpt_start: Dict[str, torch.Tensor],
    opt_start: Dict[str, Any],
    train_seqs: np.ndarray,
    start_step: int,
    end_step: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    arm: Literal["normal", "ancestor_removed", "frozen_neuron_weights"],
    audit_layer: int,
    target_neurons: Sequence[int],
    T_A_union: Sequence[int],
    neutral_tok: int,
    base_lr: float = 1e-3,
    min_lr: float = 1e-4,
    weight_decay: float = 0.1,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    """Replay training from start_step -> end_step with identical seed & batch order."""
    torch.manual_seed(seed + 12345)
    np.random.seed(seed + 12345)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + 12345)

    model = MiniTransformerLM(cfg).to(device=device, dtype=torch.float32)
    model.load_state_dict(ckpt_start)

    decay_params = []
    nodecay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "ln" in name or "emb" in name:
            nodecay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=base_lr,
        betas=(0.9, 0.95),
    )
    optimizer.load_state_dict(copy.deepcopy(opt_start))

    # Snapshot frozen target input weights if Arm 3
    mlp = model.blocks[audit_layer].mlp
    tgt_idx = torch.as_tensor(list(target_neurons), dtype=torch.long, device=device)
    frozen_snap: Dict[str, torch.Tensor] = {}
    if arm == "frozen_neuron_weights":
        if cfg.act_type == "gelu":
            frozen_snap["w_in"] = mlp.w_in.weight.detach()[tgt_idx].clone()
            frozen_snap["b_in"] = mlp.w_in.bias.detach()[tgt_idx].clone()
        else:
            frozen_snap["w_g"] = mlp.w_g.weight.detach()[tgt_idx].clone()
            frozen_snap["w_u"] = mlp.w_u.weight.detach()[tgt_idx].clone()

    # Fast lookup mask for T_A_union if Arm 2
    ta_mask_lut = torch.zeros(cfg.vocab_size, dtype=torch.bool, device=device)
    if arm == "ancestor_removed" and len(T_A_union) > 0:
        ta_mask_lut[torch.as_tensor(list(T_A_union), dtype=torch.long, device=device)] = True

    use_bf16 = device.type == "cuda"
    model.train()
    n_replaced = 0
    n_total_toks = 0

    for step in range(start_step + 1, end_step + 1):
        lr = _lr_for_step(step - 1, end_step, base_lr, min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        b_start = (step - 1) * batch_size
        b_end = b_start + batch_size
        batch = torch.as_tensor(train_seqs[b_start:b_end], dtype=torch.long, device=device)
        x = batch[:, :-1].clone()
        y = batch[:, 1:].clone()

        if arm == "ancestor_removed":
            x_is_ta = ta_mask_lut[x]
            y_is_ta = ta_mask_lut[y]
            n_replaced += int(x_is_ta.sum().item())
            n_total_toks += int(x.numel())
            x[x_is_ta] = neutral_tok
            y[y_is_ta] = -100  # mask loss on ancestor tokens

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, _, _ = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Exact weight freeze enforcement (handles AdamW decoupled weight decay cleanly!)
        if arm == "frozen_neuron_weights":
            with torch.no_grad():
                if cfg.act_type == "gelu":
                    mlp.w_in.weight[tgt_idx] = frozen_snap["w_in"]
                    mlp.w_in.bias[tgt_idx] = frozen_snap["b_in"]
                else:
                    mlp.w_g.weight[tgt_idx] = frozen_snap["w_g"]
                    mlp.w_u.weight[tgt_idx] = frozen_snap["w_u"]

    # Verify exact freeze invariant for Arm 3
    max_freeze_drift = 0.0
    if arm == "frozen_neuron_weights":
        with torch.no_grad():
            if cfg.act_type == "gelu":
                max_freeze_drift = max(
                    float((mlp.w_in.weight[tgt_idx] - frozen_snap["w_in"]).abs().max().item()),
                    float((mlp.w_in.bias[tgt_idx] - frozen_snap["b_in"]).abs().max().item()),
                )
            else:
                max_freeze_drift = max(
                    float((mlp.w_g.weight[tgt_idx] - frozen_snap["w_g"]).abs().max().item()),
                    float((mlp.w_u.weight[tgt_idx] - frozen_snap["w_u"]).abs().max().item()),
                )
        if max_freeze_drift > 0.0:
            raise AssertionError(f"Arm 3 freeze drift violated: {max_freeze_drift}")

    final_sd = _clone_state_dict_cpu_fp32(model)
    meta = {
        "frac_tokens_replaced": float(n_replaced / max(1, n_total_toks)),
        "max_freeze_drift": float(max_freeze_drift),
    }
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return final_sd, meta


def _eval_counterfactual_arm_on_deval(
    cfg: ModelConfig,
    state_dict: Dict[str, torch.Tensor],
    corpus: CorpusBundle,
    audit_layer: int,
    sel_info: Dict[str, Any],
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate descendant B selectivity, ancestor A selectivity, control neurons, and val loss."""
    model = MiniTransformerLM(cfg).to(device=device, dtype=torch.float32)
    model.load_state_dict(state_dict)
    val_loss = evaluate_val_loss(model, corpus.d_eval, batch_size, device)
    _, a_ev = extract_layer_states_fp32(model, corpus.d_eval, audit_layer, batch_size, device)
    a_flat = a_ev.reshape(-1, cfg.d_mlp).astype(np.float64)
    toks_flat = corpus.d_eval.ravel()

    auroc_B_list, z_B_list = [], []
    auroc_A_list, z_A_list = [], []
    for c in sel_info["targets"]:
        j = c["neuron"]
        scores = a_flat[:, j]
        mu = float(np.mean(scores))
        sd = max(float(np.std(scores)), 1e-8)
        z = (scores - mu) / sd

        mask_B = np.isin(toks_flat, c["T_B"])
        mask_A = np.isin(toks_flat, c["T_A"])
        mask_bg_B = ~mask_A  # compare B against non-A tokens
        mask_bg_A = ~mask_B

        auroc_B_list.append(_auroc_mann_whitney(scores[mask_bg_B], mask_B[mask_bg_B]))
        z_B_list.append(float(np.mean(z[mask_B])) if mask_B.any() else 0.0)
        auroc_A_list.append(_auroc_mann_whitney(scores[mask_bg_A], mask_A[mask_bg_A]))
        z_A_list.append(float(np.mean(z[mask_A])) if mask_A.any() else 0.0)

    auroc_ctrl_list, z_ctrl_list = [], []
    for c in sel_info["controls"]:
        j = c["neuron"]
        scores = a_flat[:, j]
        mu = float(np.mean(scores))
        sd = max(float(np.std(scores)), 1e-8)
        z = (scores - mu) / sd
        mask_c = np.isin(toks_flat, c["T_ctrl"])
        auroc_ctrl_list.append(_auroc_mann_whitney(scores, mask_c))
        z_ctrl_list.append(float(np.mean(z[mask_c])) if mask_c.any() else 0.0)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "val_loss": float(val_loss),
        "auroc_B_mean": float(np.mean(auroc_B_list)) if auroc_B_list else 0.5,
        "z_mean_B": float(np.mean(z_B_list)) if z_B_list else 0.0,
        "auroc_A_mean": float(np.mean(auroc_A_list)) if auroc_A_list else 0.5,
        "z_mean_A": float(np.mean(z_A_list)) if z_A_list else 0.0,
        "auroc_ctrl_mean": float(np.mean(auroc_ctrl_list)) if auroc_ctrl_list else 0.5,
        "z_mean_ctrl": float(np.mean(z_ctrl_list)) if z_ctrl_list else 0.0,
        "per_neuron_auroc_B": [float(x) for x in auroc_B_list],
        "per_neuron_z_B": [float(x) for x in z_B_list],
    }


def run_part_b_counterfactual_for_model(
    cell_name: str,
    cfg: ModelConfig,
    ckpt_start: Dict[str, torch.Tensor],
    opt_start: Dict[str, Any],
    ckpt_final: Dict[str, torch.Tensor],
    corpus: CorpusBundle,
    start_step: int,
    end_step: int,
    audit_layer: int,
    n_target: int,
    k_ex: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    _log(f"[Part B] Running 3-arm counterfactual replay for {cell_name} (step {start_step} -> {end_step})...")
    sel_info = _select_counterfactual_neurons(
        cfg=cfg,
        ckpt_early=ckpt_start,
        ckpt_final=ckpt_final,
        corpus=corpus,
        audit_layer=audit_layer,
        n_target=n_target,
        k_ex=k_ex,
        batch_size=batch_size,
        device=device,
    )
    target_ids = [c["neuron"] for c in sel_info["targets"]]
    _log(
        f"  Selected {len(target_ids)} target neurons, {len(sel_info['controls'])} controls, "
        f"|T_A_union|={len(sel_info['T_A_union'])}, |T_B_union|={len(sel_info['T_B_union'])}"
    )

    baseline_early = _eval_counterfactual_arm_on_deval(
        cfg, ckpt_start, corpus, audit_layer, sel_info, batch_size, device
    )

    arm_results: Dict[str, Any] = {"baseline_step_start": baseline_early}
    for arm in ("normal", "ancestor_removed", "frozen_neuron_weights"):
        sd_arm, meta_arm = _replay_from_step(
            cfg=cfg,
            ckpt_start=ckpt_start,
            opt_start=opt_start,
            train_seqs=corpus.train_seqs,
            start_step=start_step,
            end_step=end_step,
            batch_size=batch_size,
            seed=0,
            device=device,
            arm=arm,  # type: ignore[arg-type]
            audit_layer=audit_layer,
            target_neurons=target_ids,
            T_A_union=sel_info["T_A_union"],
            neutral_tok=sel_info["neutral_tok"],
        )
        ev_arm = _eval_counterfactual_arm_on_deval(
            cfg, sd_arm, corpus, audit_layer, sel_info, batch_size, device
        )
        ev_arm["replay_meta"] = meta_arm
        arm_results[arm] = ev_arm

    # Compute retention ratios & hypothesis adjudication
    a1_auroc = arm_results["normal"]["auroc_B_mean"]
    a2_auroc = arm_results["ancestor_removed"]["auroc_B_mean"]
    a3_auroc = arm_results["frozen_neuron_weights"]["auroc_B_mean"]
    a0_auroc = baseline_early["auroc_B_mean"]

    a1_z = arm_results["normal"]["z_mean_B"]
    a2_z = arm_results["ancestor_removed"]["z_mean_B"]
    a3_z = arm_results["frozen_neuron_weights"]["z_mean_B"]
    a0_z = baseline_early["z_mean_B"]

    gain_auroc = max(a1_auroc - a0_auroc, 1e-6)
    gain_z = max(a1_z - a0_z, 1e-6)

    ret_arm2_auroc_gain = float((a2_auroc - a0_auroc) / gain_auroc)
    ret_arm3_auroc_gain = float((a3_auroc - a0_auroc) / gain_auroc)
    ret_arm2_z_ratio = float(a2_z / max(a1_z, 1e-6))
    ret_arm3_z_ratio = float(a3_z / max(a1_z, 1e-6))
    a1_z_A = arm_results["normal"]["z_mean_A"]
    a2_z_A = arm_results["ancestor_removed"]["z_mean_A"]
    ret_arm2_z_A_ratio = float(a2_z_A / max(a1_z_A, 1e-6))

    # Pre-registered adjudication logic:
    # - H_RG: removing ancestor A collapses descendant B (ret_arm2_z_ratio < 0.5)
    # - H_ALIGN: B survives A-removal (ret_arm2_z_ratio >= 0.7) AND freezing W_j kills B (ret_arm3_z_ratio < 0.5)
    # - H_GEO: B survives BOTH A-removal AND freezing W_j (both >= 0.7)
    if ret_arm2_z_ratio < 0.5:
        verdict = "H_RG_SUPPORTED"
    elif ret_arm2_z_ratio >= 0.7 and ret_arm3_z_ratio < 0.5:
        verdict = "H_ALIGN_SUPPORTED"
    elif ret_arm2_z_ratio >= 0.7 and ret_arm3_z_ratio >= 0.7:
        verdict = "H_GEO_SUPPORTED"
    else:
        verdict = "MIXED_INTERMEDIATE"

    _log(
        f"  [Part B {cell_name}] Descendant B AUROC: start={a0_auroc:.3f} | "
        f"normal={a1_auroc:.3f} | anc_removed={a2_auroc:.3f} | frozen_W={a3_auroc:.3f} || "
        f"z_B: normal={a1_z:.2f}, anc_rem={a2_z:.2f} (ratio={ret_arm2_z_ratio:.2f}), "
        f"frozen_W={a3_z:.2f} (ratio={ret_arm3_z_ratio:.2f}) -> {verdict}"
    )

    return {
        "cell": cell_name,
        "start_step": int(start_step),
        "end_step": int(end_step),
        "n_targets": int(len(target_ids)),
        "n_controls": int(len(sel_info["controls"])),
        "n_T_A_union": int(len(sel_info["T_A_union"])),
        "n_T_B_union": int(len(sel_info["T_B_union"])),
        "arms": arm_results,
        "comparisons": {
            "retention_arm2_auroc_gain": ret_arm2_auroc_gain,
            "retention_arm3_auroc_gain": ret_arm3_auroc_gain,
            "retention_arm2_z_ratio": ret_arm2_z_ratio,
            "retention_arm3_z_ratio": ret_arm3_z_ratio,
            "retention_arm2_z_A_ratio": ret_arm2_z_A_ratio,
            "delta_val_loss_arm2_vs_arm1": float(
                arm_results["ancestor_removed"]["val_loss"] - arm_results["normal"]["val_loss"]
            ),
            "delta_ctrl_auroc_arm2_vs_arm1": float(
                arm_results["ancestor_removed"]["auroc_ctrl_mean"]
                - arm_results["normal"]["auroc_ctrl_mean"]
            ),
            "verdict": verdict,
        },
    }


# =============================================================================
# 9. Main Orchestrator
# =============================================================================


def aggregate_factorial_cells(run_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_cell: Dict[str, List[Dict[str, Any]]] = {}
    for r in run_records:
        by_cell.setdefault(r["cell"], []).append(r)

    cell_means: Dict[str, Any] = {}
    for cell, recs in by_cell.items():
        cell_means[cell] = {
            "n_seeds": len(recs),
            "val_loss_final": float(np.mean([r["val_loss_final"] for r in recs])),
            "procrustes_r2_5_100": float(np.mean([r["shapley"]["5_to_100"]["procrustes_r2_heldout"] for r in recs])),
            "procrustes_r2_10_100": float(np.mean([r["shapley"]["10_to_100"]["procrustes_r2_heldout"] for r in recs])),
            "r_frozen_raw_5_100": float(np.mean([r["shapley"]["5_to_100"]["r_frozen_raw"] for r in recs])),
            "r_frozen_ang_5_100": float(np.mean([r["shapley"]["5_to_100"]["r_frozen_ang"] for r in recs])),
            "wt_share_raw_5_100": float(np.mean([r["shapley"]["5_to_100"]["wt_share_raw"] for r in recs])),
            "wt_share_ang_5_100": float(np.mean([r["shapley"]["5_to_100"]["wt_share_ang"] for r in recs])),
            "G_ef_minus_fe_5_100": float(np.mean([r["shapley"]["5_to_100"]["G_diff_ef_minus_fe"] for r in recs])),
            "bpr_kl": float(np.mean([r["bpr_kl_3factor"]["bpr_kl"] for r in recs])),
            "F1_act_energy": float(np.mean([r["bpr_kl_3factor"]["F1_act_energy"] for r in recs])),
            "F2_write_norm": float(np.mean([r["bpr_kl_3factor"]["F2_write_norm"] for r in recs])),
            "F3_matched_norm_align": float(np.mean([r["bpr_kl_3factor"]["F3_matched_norm_align"] for r in recs])),
            "b_real": float(np.mean([r["ward_h_perp"]["b_real"] for r in recs])),
            "b_rot": float(np.mean([r["ward_h_perp"]["b_rot"] for r in recs])),
            "delta_birth_dt_log1p_real": float(np.mean([r["ward_h_perp"]["delta_birth_dt_log1p_real"] for r in recs])),
            "delta_birth_dt_log1p_rot": float(np.mean([r["ward_h_perp"]["delta_birth_dt_log1p_rot"] for r in recs])),
            "d_old": float(np.mean([r["causal_primacy"]["d_old"] for r in recs])),
        }

    # Main effects (2x2 contrasts): Post-Norm minus Pre-LN, and SwiGLU minus GELU
    def _contrast(metric: str) -> Dict[str, float]:
        pre_ln = np.mean([cell_means[c][metric] for c in cell_means if c.startswith("pre_ln")])
        post_norm = np.mean([cell_means[c][metric] for c in cell_means if c.startswith("post_norm")])
        gelu = np.mean([cell_means[c][metric] for c in cell_means if c.endswith("gelu")])
        swiglu = np.mean([cell_means[c][metric] for c in cell_means if c.endswith("swiglu")])
        return {
            "post_norm_minus_pre_ln": float(post_norm - pre_ln),
            "swiglu_minus_gelu": float(swiglu - gelu),
        }

    contrasts = {
        m: _contrast(m)
        for m in (
            "bpr_kl",
            "F1_act_energy",
            "F2_write_norm",
            "F3_matched_norm_align",
            "r_frozen_raw_5_100",
            "r_frozen_ang_5_100",
            "b_real",
            "d_old",
        )
    }
    return {"by_cell": cell_means, "main_effects_2x2": contrasts}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4: 2x2 Factorial & Counterfactual Replay")
    p.add_argument(
        "--out_dir",
        type=str,
        default="studies/clean_neuron_evolution/results/exp5_factorial_counterfactual",
        help="Output directory for canonical JSON summary and corpus cache.",
    )
    p.add_argument("--smoke", action="store_true", help="Fast CPU/GPU smoke mode (<30s).")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    t_global = time.time()
    if args.smoke:
        base_cfg = dict(vocab_size=512, seq_len=32, n_layers=2, d_model=64, n_heads=4, d_mlp=256)
        ckpt_steps = [0, 2, 4, 8, 16, 24, 32, 40]
        seeds = [0]
        batch_size = 16
        eval_batch_size = 32
        n_eval_docs = 120
        audit_layer = 1
        n_panel = 12
        k_ex = 12
        n_twin_draws = 30
        n_causal = 4
        n_cf_targets = 6
    else:
        base_cfg = dict(vocab_size=50257, seq_len=128, n_layers=6, d_model=384, n_heads=6, d_mlp=1536)
        ckpt_steps = [0, 60, 120, 240, 480, 720, 960, 1200]
        seeds = [0, 1]
        batch_size = 64
        eval_batch_size = 64
        n_eval_docs = 1500
        audit_layer = 3
        n_panel = 48
        k_ex = 48
        n_twin_draws = 250
        n_causal = 16
        n_cf_targets = 24

    total_steps = ckpt_steps[-1]
    n_train_seqs = total_steps * batch_size
    _log(
        f"Starting Phase 4 ({'SMOKE' if args.smoke else 'FULL'}) on {device} | "
        f"steps={total_steps}, batch={batch_size}, seq_len={base_cfg['seq_len']}, "
        f"seeds={seeds}, audit_layer={audit_layer}"
    )

    corpus = load_or_build_corpus(
        n_train_seqs=n_train_seqs,
        n_eval_docs=n_eval_docs,
        seq_len=base_cfg["seq_len"],
        vocab_size=base_cfg["vocab_size"],
        cache_path=out_dir / "corpus_cache.npz",
        smoke=args.smoke,
        seed=42,
    )

    cells: List[Tuple[str, NormType, ActType]] = [
        ("pre_ln__gelu", "pre_ln", "gelu"),
        ("pre_ln__swiglu", "pre_ln", "swiglu"),
        ("post_norm__gelu", "post_norm", "gelu"),
        ("post_norm__swiglu", "post_norm", "swiglu"),
    ]
    part_b_cells = {"pre_ln__gelu", "post_norm__swiglu"}
    step_10 = ckpt_steps[2]

    run_records: List[Dict[str, Any]] = []
    part_b_cache: Dict[str, Dict[str, Any]] = {}

    # === PART A: Controlled 2x2 Factorial ===
    for cell_name, norm_type, act_type in cells:
        cfg = ModelConfig(norm_type=norm_type, act_type=act_type, **base_cfg)
        for seed in seeds:
            t_tr = time.time()
            need_part_b = (cell_name in part_b_cells) and (seed == 0)
            _log(f"[Part A] Training {cell_name} seed={seed} ({total_steps} steps)...")
            ckpts, opt_at_10, loss_curve = train_model_with_checkpoints(
                cfg=cfg,
                train_seqs=corpus.train_seqs,
                ckpt_steps=ckpt_steps,
                batch_size=batch_size,
                seed=seed,
                device=device,
                save_opt_at_step=step_10 if need_part_b else None,
            )
            _log(
                f"  Trained {cell_name} seed={seed} in {time.time() - t_tr:.1f}s "
                f"(final train_loss={loss_curve[-1][1]:.3f})"
            )

            audit_rec = audit_single_model(
                cfg=cfg,
                cell_name=cell_name,
                seed=seed,
                checkpoints=ckpts,
                ckpt_steps=ckpt_steps,
                corpus=corpus,
                audit_layer=audit_layer,
                n_panel=n_panel,
                k_ex=k_ex,
                n_twin_draws=n_twin_draws,
                n_causal=n_causal,
                batch_size=eval_batch_size,
                device=device,
            )
            audit_rec["train_loss_final"] = float(loss_curve[-1][1])
            run_records.append(audit_rec)

            if need_part_b:
                part_b_cache[cell_name] = {
                    "cfg": cfg,
                    "ckpt_start": ckpts[step_10],
                    "opt_start": opt_at_10,
                    "ckpt_final": ckpts[total_steps],
                }

            # Free checkpoints promptly to keep RAM low
            del ckpts, opt_at_10
            gc.collect()

    part_a_agg = aggregate_factorial_cells(run_records)

    # === PART B: Direct Counterfactual Historical-Causation Replay ===
    part_b_results: Dict[str, Any] = {}
    for cell_name in ("pre_ln__gelu", "post_norm__swiglu"):
        bundle = part_b_cache[cell_name]
        part_b_results[cell_name] = run_part_b_counterfactual_for_model(
            cell_name=cell_name,
            cfg=bundle["cfg"],
            ckpt_start=bundle["ckpt_start"],
            opt_start=bundle["opt_start"],
            ckpt_final=bundle["ckpt_final"],
            corpus=corpus,
            start_step=step_10,
            end_step=total_steps,
            audit_layer=audit_layer,
            n_target=n_cf_targets,
            k_ex=k_ex,
            batch_size=batch_size,
            device=device,
        )
        del part_b_cache[cell_name]
        gc.collect()

    # Global gates check
    all_closure_ok = all(
        r["shapley"]["5_to_100"]["max_closure_err_fp64"] < 1e-10
        and r["shapley"]["10_to_100"]["max_closure_err_fp64"] < 1e-10
        for r in run_records
    )
    all_off_tok_ok = all(r["causal_primacy"]["off_token_kl_gate_pass"] for r in run_records)
    all_r2_ok = all(r["shapley"]["5_to_100"]["r2_gate_pass_085"] for r in run_records)
    all_freeze_ok = all(
        part_b_results[c]["arms"]["frozen_neuron_weights"]["replay_meta"]["max_freeze_drift"] == 0.0
        for c in part_b_results
    )

    summary = {
        "study": "clean_neuron_evolution",
        "stage": "phase4_factorial_counterfactual",
        "smoke": bool(args.smoke),
        "device": str(device),
        "elapsed_seconds": float(time.time() - t_global),
        "config": {
            "base_model": base_cfg,
            "ckpt_steps": list(ckpt_steps),
            "seeds": list(seeds),
            "batch_size": int(batch_size),
            "n_train_tokens": int(n_train_seqs * base_cfg["seq_len"]),
            "corpus_source": corpus.source,
            "n_eval_docs": {
                "D_select": int(len(corpus.d_select)),
                "D_cluster": int(len(corpus.d_cluster)),
                "D_eval": int(len(corpus.d_eval)),
            },
            "audit_layer": int(audit_layer),
            "n_panel": int(n_panel),
            "k_ex": int(k_ex),
            "n_twin_draws": int(n_twin_draws),
            "n_causal": int(n_causal),
            "n_cf_targets": int(n_cf_targets),
        },
        "gates": {
            "shapley_fp64_closure_lt_1e10": bool(all_closure_ok),
            "off_token_kl_lt_001": bool(all_off_tok_ok),
            "procrustes_r2_5_100_gt_085": bool(all_r2_ok),
            "arm3_exact_weight_freeze_zero_drift": bool(all_freeze_ok),
        },
        "part_a_factorial": {
            "runs": run_records,
            "aggregate": part_a_agg,
        },
        "part_b_counterfactual_replay": part_b_results,
    }

    out_path = out_dir / "exp5_factorial_counterfactual_summary.json"
    atomic_write_json(out_path, summary)
    _log(f"Wrote canonical Phase 4 summary to {out_path} in {time.time() - t_global:.1f}s")


if __name__ == "__main__":
    main()
