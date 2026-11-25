"""CLI runner for SCALEREGIME Instrument I3 (Compositional Causal Isolation / Spillover).

Supports:
  1. Offline laptop CPU verification with zero weight downloads (<15s):
       python3 -m studies.scaleregime.run_i3 --model synthetic_dense
       python3 -m studies.scaleregime.run_i3 --model synthetic_moe
  2. Real Hugging Face models (Dense & 3D-param MoE, transformers 5.22.x) on GPU:
       python3 -m studies.scaleregime.run_i3 --model Qwen/Qwen3-32B --dtype bf16
       python3 -m studies.scaleregime.run_i3 --model Qwen/Qwen3-30B-A3B --dtype bf16
       python3 -m studies.scaleregime.run_i3 --model google/gemma-4-31B-it --dtype bf16
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.scaleregime.lib.data import (
    WIKITEXT_CONFIG,
    WIKITEXT_REPO,
    chunk_documents_fixed_chars,
    parse_wikitext_documents,
)
from studies.scaleregime.lib.spillover import (
    I3Config,
    resolve_branch_specs,
    run_i3_instrument,
    scan_corpus_and_harvest,
    select_target_layers,
    verify_checkpointed_attribution_parity,
)
from studies.scaleregime.lib.hooks import find_mlp_layers
from studies.scaleregime.lib.stats import sha256_seed


# ---------------------------------------------------------------------------
# Tiny 6-layer synthetic models (Dense & 3D-param MoE) matching transformers 5.22.x
# ---------------------------------------------------------------------------


class _SyntheticRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(x.dtype) * self.weight


class _SyntheticCausalAttention(nn.Module):
    """Lightweight causal multi-head self-attention so all_pos vs marked_only genuinely differ."""

    def __init__(self, d: int, n_heads: int = 4) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        return self.o_proj(out)


class _SyntheticDenseMLP(nn.Module):
    """Exact Qwen3MLP / Gemma4TextMLP signature."""

    def __init__(self, d: int, d_act: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d_act, bias=False)
        self.up_proj = nn.Linear(d, d_act, bias=False)
        self.down_proj = nn.Linear(d_act, d, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _SyntheticMoeExperts(nn.Module):
    """Exact Qwen3MoeExperts / Gemma4TextExperts 3D-parameter signature."""

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * intermediate_dim, hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden_dim, intermediate_dim))
        self.act_fn = nn.SiLU()

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, self.gate_up_proj[e]).chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            contrib = F.linear(h, self.down_proj[e]) * top_k_weights[token_idx, top_k_pos, None]
            final_hidden = final_hidden.index_add(0, token_idx, contrib.to(final_hidden.dtype))
        return final_hidden


class _SyntheticRouter(nn.Module):
    def __init__(self, d: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k
        self.proj = nn.Linear(d, num_experts, bias=False)

    def forward(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.proj(flat)
        probs = F.softmax(logits.float(), dim=-1)
        weights, indices = torch.topk(probs, k=self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return logits, weights.to(flat.dtype), indices


class _SyntheticMoeBlock(nn.Module):
    def __init__(self, d: int, num_experts: int, top_k: int, d_exp: int) -> None:
        super().__init__()
        self.gate = _SyntheticRouter(d, num_experts, top_k)
        self.experts = _SyntheticMoeExperts(num_experts, d, d_exp)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, t, d = hidden_states.shape
        flat = hidden_states.reshape(-1, d)
        _, w, idx = self.gate(flat)
        out = self.experts(flat, idx, w)
        return out.reshape(b, t, d)


class _SyntheticDecoderLayer(nn.Module):
    """Matches HF transformers 5.22.x GradientCheckpointingLayer call semantics."""

    gradient_checkpointing: bool = False

    def __init__(self, d: int, mlp: nn.Module) -> None:
        super().__init__()
        self.attn_norm = _SyntheticRMSNorm(d)
        self.self_attn = _SyntheticCausalAttention(d, n_heads=4)
        self.mlp_norm = _SyntheticRMSNorm(d)
        self.mlp = mlp

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.gradient_checkpointing and self.training:
            return self._gradient_checkpointing_func(
                lambda *a: super(_SyntheticDecoderLayer, self).__call__(*a, **kwargs), *args
            )
        return super().__call__(*args, **kwargs)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = hidden_states + 0.5 * self.self_attn(self.attn_norm(hidden_states))
        h = h + 2.0 * self.mlp(self.mlp_norm(h))
        return h


class _SyntheticGemma4ParallelLayer(nn.Module):
    """Matches Gemma4TextDecoderLayer parallel dense+MoE branch topology & checkpointing."""

    gradient_checkpointing: bool = False

    def __init__(self, d: int, d_dense: int, num_experts: int, top_k: int, d_exp: int) -> None:
        super().__init__()
        self.enable_moe_block = True
        self.attn_norm = _SyntheticRMSNorm(d)
        self.self_attn = _SyntheticCausalAttention(d, n_heads=4)
        self.pre_feedforward_layernorm = _SyntheticRMSNorm(d)
        self.mlp = _SyntheticDenseMLP(d, d_dense)
        self.post_feedforward_layernorm_1 = _SyntheticRMSNorm(d)
        self.router = _SyntheticRouter(d, num_experts, top_k)
        self.pre_feedforward_layernorm_2 = _SyntheticRMSNorm(d)
        self.experts = _SyntheticMoeExperts(num_experts, d, d_exp)
        self.post_feedforward_layernorm_2 = _SyntheticRMSNorm(d)
        self.post_feedforward_layernorm = _SyntheticRMSNorm(d)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.gradient_checkpointing and self.training:
            return self._gradient_checkpointing_func(
                lambda *a: super(_SyntheticGemma4ParallelLayer, self).__call__(*a, **kwargs), *args
            )
        return super().__call__(*args, **kwargs)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = hidden_states + 0.5 * self.self_attn(self.attn_norm(hidden_states))
        residual = h
        h1 = self.post_feedforward_layernorm_1(self.mlp(self.pre_feedforward_layernorm(h)))
        flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = self.router(flat)
        h2 = self.experts(self.pre_feedforward_layernorm_2(flat), top_k_index, top_k_weights).reshape(
            residual.shape
        )
        h2 = self.post_feedforward_layernorm_2(h2)
        return residual + 1.5 * self.post_feedforward_layernorm(h1 + h2)


class _SyntheticI3LM(nn.Module):
    def __init__(self, vocab_size: int, d: int, layers: list[nn.Module], nest_mode: str = "model") -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d)
        backbone = nn.Module()
        backbone.layers = nn.ModuleList(layers)
        backbone.norm = _SyntheticRMSNorm(d)
        if nest_mode == "language_model":
            wrapper = nn.Module()
            wrapper.language_model = backbone
            self.model = wrapper
            self._backbone = backbone
        else:
            self.model = backbone
            self._backbone = backbone
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        del use_cache
        x = self.embed(input_ids)
        for layer in self._backbone.layers:
            x = layer(x)
        x = self._backbone.norm(x)
        return self.lm_head(x)


def _make_synthetic_corpus(n_scan: int, seq_len: int, vocab_size: int, seed: int) -> torch.Tensor:
    """Create structured multi-topic synthetic token sequences with real predictive patterns."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(sha256_seed("i3_synth_corpus", seed, n_scan, seq_len, vocab_size))
    n_topics = 8
    topic_span = vocab_size // n_topics
    tokens = torch.zeros((n_scan, seq_len), dtype=torch.long)
    for i in range(n_scan):
        topic = i % n_topics
        lo = topic * topic_span
        hi = lo + topic_span
        # Mix topic-specific tokens (75%) and global background tokens (25%) with bigram structure
        cur = int(torch.randint(lo, hi, (1,), generator=gen).item())
        tokens[i, 0] = 0  # BOS marker
        for t in range(1, seq_len):
            r = float(torch.rand((), generator=gen).item())
            if r < 0.50:
                cur = lo + ((cur - lo + 1) % topic_span)
            elif r < 0.80:
                cur = int(torch.randint(lo, hi, (1,), generator=gen).item())
            else:
                cur = int(torch.randint(1, vocab_size, (1,), generator=gen).item())
            tokens[i, t] = cur
    return tokens


def _build_synthetic_i3_model(
    kind: str,
    corpus_ids: torch.Tensor,
    vocab_size: int = 128,
    seed: int = 0,
) -> _SyntheticI3LM:
    """Build and briefly train a 6-layer synthetic dense or MoE model on CPU (<1s)."""
    d = 48
    n_layers = 6
    torch.manual_seed(sha256_seed("i3_synth_model", kind, seed))

    nest_mode = "model"
    if kind == "synthetic_dense":
        # Variable intermediate_size across layers (mirrors Gemma4-E2B double-wide MLP)
        layers: list[nn.Module] = [
            _SyntheticDecoderLayer(d=d, mlp=_SyntheticDenseMLP(d=d, d_act=192 if li < 3 else 320))
            for li in range(n_layers)
        ]
    elif kind == "synthetic_moe":
        layers = [
            _SyntheticDecoderLayer(
                d=d,
                mlp=_SyntheticMoeBlock(d=d, num_experts=8, top_k=2, d_exp=40),
            )
            for _ in range(n_layers)
        ]
    elif kind == "synthetic_parallel":
        nest_mode = "language_model"
        layers = [
            _SyntheticGemma4ParallelLayer(d=d, d_dense=128, num_experts=8, top_k=2, d_exp=40)
            for _ in range(n_layers)
        ]
    else:
        raise ValueError(f"Unknown synthetic model kind: {kind!r}")

    model = _SyntheticI3LM(vocab_size=vocab_size, d=d, layers=layers, nest_mode=nest_mode)
    for name, p in model.named_parameters():
        if "norm" in name and "weight" in name:
            nn.init.ones_(p)
        elif p.ndim >= 2:
            fan_in = p.shape[-1]
            nn.init.normal_(p, mean=0.0, std=0.9 / math.sqrt(fan_in))

    # Brief training (~0.4s on CPU) so later layers compose upstream MLP features and
    # lm_head yields realistic low-loss correct AND high-loss wrong next-token predictions.
    model.train()
    train_batch = corpus_ids[: min(24, int(corpus_ids.shape[0]))]
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-2, weight_decay=0.0)
    targets = train_batch[:, 1:]
    for _ in range(18):
        opt.zero_grad()
        logits = model(train_batch)[:, :-1, :]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        loss.backward()
        opt.step()

    model.eval()
    return model


# ---------------------------------------------------------------------------
# Real Hugging Face Model & Wikitext-2 Train Passage Loader
# ---------------------------------------------------------------------------


def _load_wikitext_scan_ids(
    tokenizer: Any,
    n_scan: int,
    seq_len: int,
    seed: int,
) -> torch.Tensor:
    """Load n_scan deterministic passages of exact length seq_len from wikitext-2-raw-v1 train."""
    from datasets import load_dataset

    ds = load_dataset(WIKITEXT_REPO, WIKITEXT_CONFIG, split="train")
    if "text" not in ds.column_names:
        raise ValueError(f"Expected 'text' column in {WIKITEXT_REPO}/{WIKITEXT_CONFIG}/train")
    lines = [row for row in ds["text"]]
    docs = parse_wikitext_documents(lines)
    chunks = chunk_documents_fixed_chars(
        docs,
        char_len=max(900, seq_len * 6),
        min_chars=max(500, seq_len * 4),
        seed_tag=f"scaleregime:i3:wikitext2:train:seed{seed}:v1",
    )

    bos_id = getattr(tokenizer, "bos_token_id", None)
    rows: list[list[int]] = []
    for ch in chunks:
        toks = [int(t) for t in tokenizer.encode(ch["text"], add_special_tokens=False)]
        if bos_id is not None:
            if len(toks) < seq_len - 1:
                continue
            row = [int(bos_id)] + toks[: seq_len - 1]
        else:
            if len(toks) < seq_len:
                continue
            row = toks[:seq_len]
        rows.append(row)
        if len(rows) >= n_scan:
            break

    if len(rows) < n_scan:
        raise RuntimeError(
            f"Only produced {len(rows)} passages of length {seq_len} from wikitext-2-raw-v1 train "
            f"(requested {n_scan})"
        )
    return torch.tensor(rows, dtype=torch.long)


def _load_hf_model_and_tokenizer(
    model_id: str,
    revision: str | None,
    dtype_str: str,
    device_map: str,
) -> tuple[nn.Module, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    if dtype_str not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype_str!r}; expected one of {sorted(dtype_map)}")
    torch_dtype = dtype_map[dtype_str]

    kwargs: dict[str, Any] = {}
    if revision is not None:
        kwargs["revision"] = revision

    tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    cfg = AutoConfig.from_pretrained(model_id, **kwargs)
    model_type = getattr(cfg, "model_type", "")

    load_kwargs = dict(kwargs)
    load_kwargs["dtype"] = torch_dtype
    if device_map != "none":
        load_kwargs["device_map"] = device_map

    if model_type == "gemma4":
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SCALEREGIME Instrument I3 (Compositional Causal Isolation / Spillover)"
    )
    p.add_argument(
        "--model",
        type=str,
        required=True,
        help="HF model ID (e.g. Qwen/Qwen3-32B) or 'synthetic_dense' / 'synthetic_moe' / 'synthetic_parallel'",
    )
    p.add_argument("--revision", type=str, default=None, help="Optional pinned HF revision SHA")
    p.add_argument("--dtype", type=str, default="bf16", choices=("bf16", "fp16", "fp32"))
    p.add_argument("--device-map", type=str, default="auto", help="HF device_map ('auto' or 'none')")
    p.add_argument("--n-scan", type=int, default=None, help="Number of scan passages (default 512 real / 128 synth)")
    p.add_argument("--seq-len", type=int, default=None, help="Tokens per passage (default 128 real / 32 synth)")
    p.add_argument("--n-pairs", type=int, default=None, help="Disjoint pairs per depth (default 32 real / 16 synth)")
    p.add_argument("--k-ctx", type=int, default=16, help="Top triggering contexts per target neuron")
    p.add_argument("--m-drivers", type=int, default=32, help="Number of upstream driver neurons per target")
    p.add_argument("--max-cos-sim", type=float, default=0.15, help="Max centered context cosine similarity for disjoint pairs")
    p.add_argument("--attr-batch-size", type=int, default=4, help="Micro-batch size for attribution (4 is <0.7 GiB on 32B/96G with ckpt)")
    p.add_argument("--eval-batch-size", type=int, default=16, help="Batch size for no-grad intervention eval")
    p.add_argument("--scan-batch-size", type=int, default=16, help="Batch size for corpus scan")
    p.add_argument("--branch", type=str, default="auto", choices=("auto", "dense", "moe"))
    p.add_argument("--n-boot", type=int, default=10000, help="Paired bootstrap resamples")
    p.add_argument("--seed", type=int, default=0, help="Deterministic root seed")
    p.add_argument(
        "--no-grad-checkpointing",
        action="store_true",
        help="Disable upstream gradient checkpointing during attribution",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for metrics.json, controls.json, verdict.json, and samples/i3_samples.jsonl",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    is_synthetic = args.model in ("synthetic_dense", "synthetic_moe", "synthetic_parallel")
    n_scan = args.n_scan if args.n_scan is not None else (128 if is_synthetic else 512)
    seq_len = args.seq_len if args.seq_len is not None else (32 if is_synthetic else 128)
    n_pairs = args.n_pairs if args.n_pairs is not None else (16 if is_synthetic else 32)

    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
    elif os.environ.get("OUT_DIR") or os.environ.get("CB_OUT_DIR"):
        out_dir = Path(os.environ.get("OUT_DIR") or os.environ.get("CB_OUT_DIR"))
    else:
        safe_name = args.model.replace("/", "__")
        out_dir = Path(__file__).resolve().parent / "results" / f"i3_{safe_name}"

    config = I3Config(
        n_pairs=n_pairs,
        k_ctx=args.k_ctx,
        m_drivers=args.m_drivers,
        max_cos_sim=args.max_cos_sim,
        attr_batch_size=args.attr_batch_size,
        eval_batch_size=args.eval_batch_size,
        scan_batch_size=args.scan_batch_size,
        use_grad_checkpointing=not args.no_grad_checkpointing,
        branch=args.branch,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    extra_meta: dict[str, Any] = {}
    if is_synthetic:
        input_ids = _make_synthetic_corpus(n_scan=n_scan, seq_len=seq_len, vocab_size=128, seed=args.seed)
        model = _build_synthetic_i3_model(args.model, corpus_ids=input_ids, vocab_size=128, seed=args.seed)
        tokenizer = None

        # Verify checkpointed vs uncheckpointed attribution parity explicitly on synthetic models.
        targets = find_mlp_layers(model)
        specs = resolve_branch_specs(targets, branch=config.branch)
        d_layers = select_target_layers(len(specs), config.depth_fracs)
        probe_l = d_layers[-1][1]
        c_stats, trackers, _ = scan_corpus_and_harvest(
            model, specs, input_ids, [probe_l], config
        )
        # Pick the strongest active neuron at probe_l for the parity check
        mean_top = trackers[probe_l].top_vals.mean(dim=0)
        probe_neuron = int(torch.argmax(mean_top).item())
        probe_ctxs = [
            (int(trackers[probe_l].top_docs[r, probe_neuron].item()), int(trackers[probe_l].top_pos[r, probe_neuron].item()))
            for r in range(config.k_ctx)
        ]
        parity = verify_checkpointed_attribution_parity(
            model=model,
            input_ids=input_ids,
            target_layer=probe_l,
            target_neuron=probe_neuron,
            contexts=probe_ctxs,
            corpus_stats=c_stats,
            config=config,
        )
        extra_meta["checkpointed_attribution_parity"] = parity
    else:
        model, tokenizer = _load_hf_model_and_tokenizer(
            model_id=args.model,
            revision=args.revision,
            dtype_str=args.dtype,
            device_map=args.device_map,
        )
        input_ids = _load_wikitext_scan_ids(
            tokenizer=tokenizer,
            n_scan=n_scan,
            seq_len=seq_len,
            seed=args.seed,
        )
        extra_meta["revision"] = args.revision
        extra_meta["dtype"] = args.dtype

    res = run_i3_instrument(
        model=model,
        input_ids=input_ids,
        config=config,
        tokenizer=tokenizer,
        output_dir=out_dir,
        model_name=args.model,
        extra_metadata=extra_meta,
    )
    elapsed = time.perf_counter() - t0

    m = res["metrics"]
    c = res["controls"]
    v = res["verdict"]
    ap = m["overall"]["all_pos"]
    mo = m["overall"]["marked_only"]

    summary = {
        "model": args.model,
        "verdict": v["verdict"],
        "elapsed_sec": round(elapsed, 2),
        "n_pairs_total": m["n_pairs_total"],
        "match_frac_10pct": c["matching_summary"]["frac_both_within_10pct"],
        "match_stage_counts": c["matching_summary"].get("match_stage_counts"),
        "exact_layer_counts_preserved_frac": c["matching_summary"].get("exact_layer_counts_preserved_frac"),
        "act_ratio_range": [
            round(c["matching_summary"]["act_ratio_min"], 4),
            round(c["matching_summary"]["act_ratio_max"], 4),
        ],
        "wnorm_ratio_range": [
            round(c["matching_summary"]["wnorm_ratio_min"], 4),
            round(c["matching_summary"]["wnorm_ratio_max"], 4),
        ],
        "identity_max_abs": c["identity_check"]["overall_max_abs"],
        "all_pos": {
            "F_own_median": round(ap["F_own"]["point"], 4),
            "F_cross_median": round(ap["F_cross"]["point"], 4),
            "F_rand_median": round(ap["F_rand"]["point"], 4),
            "S_off": {k: round(val, 4) if isinstance(val, float) else val for k, val in ap["S_off"].items()},
            "dS_off": {k: round(val, 4) if isinstance(val, float) else val for k, val in ap["dS_off"].items()},
            "delta_norm_rel_cross": round(ap["radial_norm_coupling"]["delta_norm_rel_cross"]["point"], 5),
            "delta_norm_rel_rand": round(ap["radial_norm_coupling"]["delta_norm_rel_rand"]["point"], 5),
            "driver_jaccard_mean": round(ap["hub_overlap"]["driver_jaccard"]["point"], 4),
        },
        "marked_only": {
            "F_own_median": round(mo["F_own"]["point"], 4),
            "F_cross_median": round(mo["F_cross"]["point"], 4),
            "F_rand_median": round(mo["F_rand"]["point"], 4),
            "S_off": {k: round(val, 4) if isinstance(val, float) else val for k, val in mo["S_off"].items()},
            "dS_off": {k: round(val, 4) if isinstance(val, float) else val for k, val in mo["dS_off"].items()},
        },
        "checkpointed_attribution_parity": extra_meta.get("checkpointed_attribution_parity"),
        "output_dir": str(out_dir),
    }
    print(json.dumps(summary, indent=2))
    if v["verdict"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
