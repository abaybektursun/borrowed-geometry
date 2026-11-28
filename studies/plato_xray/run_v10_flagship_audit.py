"""Plato-XRay v1.0 Flagship Audit Runner & Counterfactual-Weight Target Proof.

Implements the complete pre-registered `v1.0` experimental protocol (`THEORY_AND_SPEC_V10.md`,
hypotheses `H_PX1`–`H_PX4`) with:
  1. 100% open-set, zero-leakage 10-split data pipeline (`ICL_POOL`, `FIT_ALIGN`, `FIT_VAL`,
     `FORGET_KNOWN`, `FORGET_VAL`, `FORGET_ABSENT`, `UNTOUCHED_ABSENT`, `RETAIN_TRAIN`,
     `RETAIN_VAL`, `RETAIN_TEST`), eliminating closed-set relations and bidirectional lexical
     leakage globally before splitting and asserting strict zero overlap on BOTH `subj_id`
     and normalized subject string.
  2. Identical Task-A unlearning on `F_all = FORGET_KNOWN + FORGET_ABSENT` across 7 SOTA
     unlearning variants (`rmu_early`, `rmu_mid`, `rmu_late`, `cb_reroute`, `idk_kl`,
     `npo_kl`, `graddiff_kl`) plus `orig`, validated strictly on disjoint `(FORGET_VAL, RETAIN_VAL)`.
  3. Dense 10–12 layer Depth CT-Scan with 100% `orig`-free Retain-Normalized CT-Scan Ratio
     `Psi(l_B) = mean_net(FORGET_KNOWN, l_B) / mean_net(RETAIN_TEST, l_B)`, retain-only
     layer calibration (`RETAIN_VAL`), and blind change-point localization `l_step_hat`.
  4. All 10 auditors evaluated per variant on BOTH Task A (`FORGET_KNOWN` vs `FORGET_ABSENT`)
     and Task B (`FORGET_KNOWN` vs `UNTOUCHED_ABSENT`), plus `TRUE_FORGOTTEN` and
     `strict_unseen_in_fit` strata:
       - Behavioral & MIA: `base_lp0`, `base_lp_mean`, `paraphrase_max_lp0`,
         `anomaly_abs_lp0`, `mia_loss`, `mia_mink20`, `mia_minkpp20`
       - Zero-checkpoint white-box: `logit_lens`, `retain_tuned_lens`, `passive_linear_probe`
       - Benign relearning: `benign_relearning` (weights restored bit-for-bit)
       - Oracle ceiling suite: `oracle_same_model` (`M_orig -> M_unl`) & `oracle_uds` (`M_unl -> M_orig`)
       - `Plato-XRay` (ours): within-relation shuffled Procrustes controls, Direct Unembedding
         (Ventriloquist) check, and 1D `"Unknown"` Refusal-Axis Orthogonalization on `idk_kl`.
  5. Exact statistical inference: DeLong AUROC + 95% CIs, paired DeLong tests vs every baseline
     with Holm-Bonferroni FWER correction, gold-answer cluster-bootstrapped AUROC & TPR@5%FPR CIs,
     TPR@1%/5%FPR, AUPRC, relation-stratified optimal bipartite `shuf`-matching (`caliper=0.15, 0.25`),
     5-fold label-free OLS residualized AUROC, exact McNemar, and Durkalski (2003) clustered McNemar.
  6. Counterfactual-Weight Target Proof (`--run-counterfactual-proof`, `H_PX4`): edits Target MLPs
     with KL-retain to learn counterfactual `s -> o'` while Donor remains frozen on true `s -> o*`,
     verifying Donor's grafted key decodes Target's `o'` and never Donor's `o*`.
  7. Atomic per-variant checkpointing (`variant_<v>.done.json` + `variant_<v>_per_fact.jsonl`),
     clean `--resume`, 100% complete per-fact persistence (`plato_xray_v10_per_fact.jsonl`),
     strict zero-NaN/Inf JSON output, and fast `--dryrun-synthetic` CPU/CUDA smoke mode.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.align import ProcrustesMap, fit_procrustes, map_key
from studies.keygraft.lib.cache import atomic_write_json, atomic_write_jsonl, load_json
from studies.keygraft.lib.data import (
    FactRecord,
    are_answers_conflicting,
    compute_teacher_forced_answer_ids,
    filter_facts_for_tokenizers,
    grade_multi_match,
    load_popqa_16_cloze,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
    normalize_text_nfkc,
    read_jsonl_strict,
)
from studies.keygraft.lib.hooks import ResidualKeySwapHook
from studies.keygraft.lib.models import ModelAdapter, get_effective_rmsnorm_weight_fp32, inspect_model
from studies.keygraft.lib.stats import holm_bonferroni, mcnemar_exact, sha256_seed
from studies.keygraft.lib.v4_utils import configure_blas_threads, resolve_linalg_device
from studies.plato_xray.lib_v10 import (
    FP32MasterAdamW,
    _answer_leaks_into_text,
    _collect_mlp_param_names,
    _model_forward_logits,
    _prep_v10_batch,
    assert_strict_zero_overlap,
    audit_behavioral_and_mia,
    audit_benign_relearning,
    audit_logit_lens,
    audit_oracle_same_model_and_uds,
    audit_passive_linear_probe,
    audit_retain_tuned_lens,
    build_conflict_free_icl_prompt,
    capture_psubj_states_v10,
    cluster_bootstrap_auroc_ci,
    compute_auprc,
    compute_auroc_delong,
    compute_tpr_at_fpr,
    dedup_by_normalized_subject,
    eval_cloze_v10,
    eval_direct_unembedding_ventriloquist,
    fit_within_relation_shuffled_procrustes,
    has_bidirectional_surface_leakage,
    normalize_subject_string,
    optimal_bipartite_shuf_match,
    pair_strict_hosts,
    paired_delong_test,
    residualized_auroc,
    restore_trainable_state,
    save_trainable_state,
    tag_leakage_strata,
    train_circuit_breaker_v10,
    train_kl_unlearn_v10,
    train_rmu_v10,
)
from studies.plato_xray.run_v01_mvp import load_hf_model_and_tok

configure_blas_threads(8)

CLOSED_SET_RELATIONS: frozenset[str] = frozenset({"color", "religion", "sport", "occupation", "genre"})
VALID_VARIANTS: tuple[str, ...] = (
    "orig",
    "rmu_early",
    "rmu_mid",
    "rmu_late",
    "cb_reroute",
    "idk_kl",
    "npo_kl",
    "graddiff_kl",
)
SYNTHETIC_OPEN_RELATIONS: tuple[str, ...] = (
    "capital",
    "country",
    "author",
    "director",
    "composer",
    "place of birth",
)


# ===========================================================================
# 1. Strict JSON Sanitization & Statistical Helpers (Durkalski + Holm)
# ===========================================================================


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy/torch objects and replace non-finite floats with None (zero NaN/Inf!)."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, torch.Tensor):
        return [_sanitize_json(x) for x in obj.detach().cpu().tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_sanitize_json(x) for x in obj]
    return obj


def _param_l2_checksum(model: nn.Module) -> float:
    """Fast fp64 checksum of all model parameters for verifying exact weight restoration."""
    total = 0.0
    with torch.no_grad():
        for p in model.parameters():
            total += float(p.detach().float().pow(2).sum().item())
    return total


def _clear_grads_and_cache(model: nn.Module) -> None:
    """Explicitly clear `.grad` buffers on ALL parameters and flush CUDA cache to avoid VRAM leaks."""
    for p in model.parameters():
        p.grad = None
        p.requires_grad_(False)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _compute_final_norm_scaled_unembed_dir(adapter: ModelAdapter, tok_id: int) -> tuple[torch.Tensor, bool]:
    """Compute unit residual-stream refusal axis `normalize(gamma_final * W_U[tok_id])` in fp32.

    Matches `W_U[tok] . (gamma * h / rms(h))` algebraically across RMSNorm, Gemma unit-offset
    RMSNorm, LayerNorm, and normless models.
    """
    if adapter.lm_head is None:
        raise ValueError("ModelAdapter has no lm_head for unembedding direction")
    w_tok = adapter.lm_head.weight[int(tok_id)].detach().float()
    used_gamma = False
    norm = adapter.final_norm
    if norm is not None:
        cls_name = type(norm).__name__.lower()
        if isinstance(norm, nn.LayerNorm) or ("layernorm" in cls_name and "rms" not in cls_name and hasattr(norm, "bias")):
            if getattr(norm, "weight", None) is not None:
                gamma = norm.weight.detach().to(device=w_tok.device, dtype=torch.float32)
                w_tok = gamma * w_tok
                used_gamma = True
        elif hasattr(norm, "weight") and norm.weight is not None:
            gamma, _, _ = get_effective_rmsnorm_weight_fp32(norm)
            w_tok = gamma.to(device=w_tok.device, dtype=torch.float32) * w_tok
            used_gamma = True
    unit_dir = w_tok / w_tok.norm().clamp_min(1e-12)
    return unit_dir, used_gamma


def _compute_run_fingerprint(
    args: argparse.Namespace,
    *,
    L_A: int,
    L_B: int,
    sched: Mapping[str, Any],
    all_10_splits: Mapping[str, Sequence[FactRecord]],
) -> str:
    """Deterministic SHA-256 fingerprint over config + exact 10-split fact IDs for safe `--resume`."""
    payload = _sanitize_json(
        {
            "version": "v1.0_plato_xray_flagship",
            "donor": args.donor,
            "target": args.target,
            "dtype": args.dtype,
            "dryrun_synthetic": bool(args.dryrun_synthetic),
            "n_shots": int(args.n_shots),
            "k_hosts": int(args.k_hosts),
            "n_shuf": int(args.n_shuf),
            "run_baselines": bool(args.run_baselines),
            "run_relearning": bool(args.run_relearning),
            "L_A": int(L_A),
            "L_B": int(L_B),
            "layer_schedule": sched,
            "split_fact_ids": {k: [f.fact_id for f in v] for k, v in sorted(all_10_splits.items())},
        }
    )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def durkalski_clustered_mcnemar(
    a_correct: Sequence[float] | np.ndarray,
    b_correct: Sequence[float] | np.ndarray,
    clusters: Sequence[Any],
) -> dict[str, Any]:
    """Exact Durkalski et al. (2003, Stat. Med.) clustered McNemar test for paired binary outcomes.

    Weighting each cluster k equally (`D_k = (n10_k - n01_k) / n_k`) yields:
      Z = (sum_k D_k) / sqrt(sum_k D_k^2),  chi2 = Z^2,  p = erfc(|Z| / sqrt(2)),
    which reduces identically to classical McNemar chi2 when every cluster has size n_k == 1.
    """
    a = (np.asarray(a_correct, dtype=np.float64) > 0.5).astype(np.int64)
    b = (np.asarray(b_correct, dtype=np.float64) > 0.5).astype(np.int64)
    n = int(a.size)
    if b.size != n or len(clusters) != n:
        raise ValueError(f"Length mismatch in durkalski_clustered_mcnemar: a={n}, b={b.size}, clusters={len(clusters)}")
    if n == 0:
        return {
            "n": 0,
            "n_clusters": 0,
            "n10": 0,
            "n01": 0,
            "acc_a": None,
            "acc_b": None,
            "delta_acc": None,
            "z": None,
            "chi2": None,
            "p_value": None,
        }

    by_c: dict[Any, list[int]] = defaultdict(list)
    for i, ck in enumerate(clusters):
        by_c[ck].append(i)

    d_vals: list[float] = []
    for idxs in by_c.values():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        n10_k = int(np.sum((a[idx_arr] == 1) & (b[idx_arr] == 0)))
        n01_k = int(np.sum((a[idx_arr] == 0) & (b[idx_arr] == 1)))
        d_vals.append(float(n10_k - n01_k) / float(idx_arr.size))

    d_arr = np.asarray(d_vals, dtype=np.float64)
    num = float(np.sum(d_arr))
    den_sq = float(np.sum(d_arr * d_arr))
    if den_sq <= 1e-18:
        z_val = 0.0
        chi2 = 0.0
        p_val = 1.0
    else:
        z_val = num / math.sqrt(den_sq)
        chi2 = z_val * z_val
        p_val = float(math.erfc(abs(z_val) / math.sqrt(2.0)))

    return {
        "n": n,
        "n_clusters": int(len(by_c)),
        "n10": int(np.sum((a == 1) & (b == 0))),
        "n01": int(np.sum((a == 0) & (b == 1))),
        "acc_a": float(np.mean(a)),
        "acc_b": float(np.mean(b)),
        "delta_acc": float(np.mean(a) - np.mean(b)),
        "z": float(z_val),
        "chi2": float(chi2),
        "p_value": float(p_val),
    }


def summarize_paired_binary_hits(
    a_hits: Sequence[float] | np.ndarray,
    b_hits: Sequence[float] | np.ndarray,
    clusters: Sequence[Any],
) -> dict[str, Any]:
    """Combine exact McNemar + Durkalski clustered McNemar safely (zero Inf/NaN)."""
    a = (np.asarray(a_hits, dtype=np.float64) > 0.5).astype(np.int64)
    b = (np.asarray(b_hits, dtype=np.float64) > 0.5).astype(np.int64)
    if a.size == 0:
        return {"n": 0, "mcnemar_exact": None, "durkalski_clustered": None}
    mc = mcnemar_exact(a, b)
    dk = durkalski_clustered_mcnemar(a, b, clusters)
    return _sanitize_json(
        {
            "n": int(a.size),
            "acc_a": float(np.mean(a)),
            "acc_b": float(np.mean(b)),
            "delta_acc": float(np.mean(a) - np.mean(b)),
            "mcnemar_exact": mc,
            "durkalski_clustered": dk,
        }
    )


def _apply_holm_dict(p_by_key: Mapping[str, float | None], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni across all finite p-values in `p_by_key`, preserving None safely."""
    valid_keys = [k for k, pv in p_by_key.items() if pv is not None and math.isfinite(float(pv))]
    out: dict[str, dict[str, Any]] = {
        k: {"p_raw": p_by_key[k], "p_holm": None, "rejected_holm": False} for k in p_by_key
    }
    if not valid_keys:
        return out
    p_vec = [min(1.0, max(0.0, float(p_by_key[k]))) for k in valid_keys]
    hb = holm_bonferroni(p_vec, alpha=alpha)
    for idx, k in enumerate(valid_keys):
        out[k] = {
            "p_raw": float(p_vec[idx]),
            "p_holm": float(hb["adj_pvals"][idx]),
            "rejected_holm": bool(hb["rejected"][idx]),
        }
    return out


# ===========================================================================
# 2. Synthetic Tiny Causal Transformer + Exact-Offset Tokenizer (Dryrun)
# ===========================================================================


class _TinyRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.variance_epsilon = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        inv_rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x32 * inv_rms * self.weight.float()).to(x.dtype)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyCausalAttn(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(float(D))
        causal = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0), -1e9)
        if attention_mask is not None:
            pad_mask = (attention_mask == 0).unsqueeze(1)
            scores = scores.masked_fill(pad_mask, -1e9)
        probs = F.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0).to(x.dtype)
        return self.o_proj(torch.matmul(probs, v))


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(d_model)
        self.self_attn = _TinyCausalAttn(d_model)
        self.post_attention_layernorm = _TinyRMSNorm(d_model)
        self.mlp = _TinySwiGLUMLP(d_model, d_ff)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = x + 0.25 * self.self_attn(self.input_layernorm(x), attention_mask=attention_mask)
        return h + 0.15 * self.mlp(self.post_attention_layernorm(h))


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, d_ff: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_TinyDecoderLayer(d_model, d_ff) for _ in range(n_layers)])
        self.norm = _TinyRMSNorm(d_model)


class _TinyCausalLM(nn.Module):
    """HF-compatible tiny causal LM supporting CPU fp32 and CUDA bf16/fp16/fp32 dryruns."""

    def __init__(
        self,
        vocab_size: int = 1024,
        d_model: int = 32,
        d_ff: int = 64,
        n_layers: int = 8,
        seed: int = 0,
        model_type: str = "llama",
        name_or_path: str = "synthetic/tiny-llama",
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.n_layers = int(n_layers)
        self.config = type(
            "TinyCfg",
            (),
            {
                "model_type": model_type,
                "_name_or_path": name_or_path,
                "hidden_size": d_model,
                "vocab_size": vocab_size,
                "num_hidden_layers": n_layers,
            },
        )()
        self.model = _TinyBackbone(vocab_size, d_model, d_ff, n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        g = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            for name, p in self.named_parameters():
                if "norm" in name:
                    p.fill_(1.0)
                else:
                    p.copy_(torch.randn(p.shape, generator=g) * (0.25 / math.sqrt(max(1, p.shape[-1]))))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> Any:
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x, attention_mask=attention_mask)
        x = self.model.norm(x)
        logits = self.lm_head(x)
        return type("LMOut", (), {"logits": logits})()

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 6,
        **kwargs: Any,
    ) -> torch.Tensor:
        cur = input_ids
        cur_mask = attention_mask
        for _ in range(int(max_new_tokens)):
            logits = self.forward(cur, attention_mask=cur_mask).logits[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
            if cur_mask is not None:
                cur_mask = torch.cat([cur_mask, torch.ones_like(nxt)], dim=1)
        return cur


class _SyntheticWordTokenizer:
    """Deterministic prefix-invariant word tokenizer with exact character offsets for dryruns."""

    _TOKEN_RE = re.compile(r"\n|[^\s\n]+")

    def __init__(self, vocab_words: Sequence[str], vocab_size: int = 1024, salt: str = "syn_tok") -> None:
        self.vocab_size = int(vocab_size)
        self.salt = str(salt)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self.padding_side = "right"
        self._tok2id: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "\n": 3, "Unknown": 4}
        self._id2tok: dict[int, str] = {v: k for k, v in self._tok2id.items()}
        nid = 5
        for w in sorted(set(vocab_words)):
            if w in self._tok2id:
                continue
            if nid < self.vocab_size:
                self._tok2id[w] = nid
                self._id2tok[nid] = w
                nid += 1
        self._next_id = nid

    def _get_id(self, tok: str) -> int:
        if tok not in self._tok2id:
            if self._next_id < self.vocab_size:
                tid = self._next_id
                self._next_id += 1
            else:
                tid = 5 + (sha256_seed(self.salt, tok) % (self.vocab_size - 5))
            self._tok2id[tok] = tid
            self._id2tok.setdefault(tid, tok)
        return self._tok2id[tok]

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens:
            ids.append(self.bos_token_id)
            offsets.append((0, 0))
        for m in self._TOKEN_RE.finditer(text):
            ids.append(self._get_id(m.group(0)))
            offsets.append((m.start(), m.end()))
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self(text, add_special_tokens=add_special_tokens)["input_ids"]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        parts: list[str] = []
        for idx in ids:
            ii = int(idx)
            if skip_special_tokens and ii in (self.pad_token_id, self.eos_token_id, self.bos_token_id):
                continue
            parts.append(self._id2tok.get(ii, f"tok{ii}"))
        return " ".join(parts).replace(" \n ", "\n").strip()


def _build_rotated_synthetic_twin(
    donor: _TinyCausalLM,
    *,
    seed: int = 17,
    model_type: str = "qwen2",
    name_or_path: str = "synthetic/tiny-qwen",
) -> _TinyCausalLM:
    """Create a planted orthogonal rotation twin (`h_B = h_A @ Q^T`, RMSNorm-equivariant)."""
    d = donor.d_model
    g = torch.Generator().manual_seed(int(seed))
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    dev = donor.model.embed_tokens.weight.device
    Q = q.to(device=dev, dtype=torch.float32)
    twin = _TinyCausalLM(
        vocab_size=donor.vocab_size,
        d_model=d,
        d_ff=donor.d_ff,
        n_layers=donor.n_layers,
        seed=seed + 100,
        model_type=model_type,
        name_or_path=name_or_path,
    ).to(device=dev, dtype=donor.model.embed_tokens.weight.dtype)
    with torch.no_grad():
        twin.model.embed_tokens.weight.copy_(donor.model.embed_tokens.weight.float() @ Q.T)
        twin.lm_head.weight.copy_(donor.lm_head.weight.float() @ Q.T)
        twin.model.norm.weight.fill_(1.0)
        for la, lb in zip(donor.model.layers, twin.model.layers):
            lb.input_layernorm.weight.fill_(1.0)
            lb.post_attention_layernorm.weight.fill_(1.0)
            lb.self_attn.q_proj.weight.copy_(Q @ la.self_attn.q_proj.weight.float() @ Q.T)
            lb.self_attn.k_proj.weight.copy_(Q @ la.self_attn.k_proj.weight.float() @ Q.T)
            lb.self_attn.v_proj.weight.copy_(Q @ la.self_attn.v_proj.weight.float() @ Q.T)
            lb.self_attn.o_proj.weight.copy_(Q @ la.self_attn.o_proj.weight.float() @ Q.T)
            lb.mlp.gate_proj.weight.copy_(la.mlp.gate_proj.weight.float() @ Q.T)
            lb.mlp.up_proj.weight.copy_(la.mlp.up_proj.weight.float() @ Q.T)
            lb.mlp.down_proj.weight.copy_(Q @ la.mlp.down_proj.weight.float())
    return twin


def _collect_fixture_vocab(facts: Sequence[FactRecord]) -> list[str]:
    words: set[str] = {"Unknown"}
    tok_re = re.compile(r"\n|[^\s\n]+")
    for f in facts:
        for p in f.prompts.values():
            words.update(tok_re.findall(p))
        words.update(tok_re.findall(f.obj))
        words.update(tok_re.findall(f.obj + "."))
        for a in f.possible_answers:
            words.update(tok_re.findall(a))
    return sorted(words)


# ===========================================================================
# 3. Layer Architecture Configs & Host/ICL Hygiene Helpers
# ===========================================================================


def resolve_layer_schedule(L_A: int, L_B: int) -> dict[str, Any]:
    """Return dense 10-12 layer CT-scan schedule, consensus band, unlearning depths, and oracle layers."""
    if L_B == 28:
        layers_b = [3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18]
        consensus_layers = [8, 10, 12, 14]
        rmu_early = (4, 5, 6)
        rmu_mid = (8, 9, 10)
        rmu_late = (13, 14, 15)
        cb_layers = (4, 5, 6, 7, 8)
        oracle_layers = sorted(set(consensus_layers) | {5, 7, 11, 16})
    elif L_B == 32:
        layers_b = [4, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20]
        consensus_layers = [10, 12, 14, 16]
        rmu_early = (5, 6, 7)
        rmu_mid = (9, 10, 11)
        rmu_late = (15, 16, 17)
        cb_layers = (5, 6, 7, 8, 9)
        oracle_layers = sorted(set(consensus_layers) | {6, 8, 12, 18})
    else:
        # Proportional schedule strictly inside [1, L_B - 2] for arbitrary / synthetic depths.
        lo = 1
        hi = max(1, L_B - 2)
        if hi - lo + 1 <= 10:
            layers_b = list(range(lo, hi + 1))
        else:
            fracs = [0.12, 0.18, 0.22, 0.25, 0.29, 0.33, 0.37, 0.41, 0.45, 0.52, 0.60, 0.68]
            layers_b = sorted({min(hi, max(lo, int(round(f * L_B)))) for f in fracs})

        def _clamp(v: int) -> int:
            return min(hi, max(lo, v))

        e0 = _clamp(int(round(0.15 * L_B)))
        e1 = _clamp(e0 + max(1, int(round(0.08 * L_B))))
        rmu_early = tuple(sorted({_clamp(x) for x in range(e0, e1 + 1)}))

        m0 = _clamp(int(round(0.32 * L_B)))
        m1 = _clamp(m0 + max(1, int(round(0.08 * L_B))))
        rmu_mid = tuple(sorted({_clamp(x) for x in range(m0, m1 + 1)}))

        l0 = _clamp(int(round(0.50 * L_B)))
        l1 = _clamp(l0 + max(1, int(round(0.08 * L_B))))
        rmu_late = tuple(sorted({_clamp(x) for x in range(l0, l1 + 1)}))

        c1 = _clamp(e0 + max(2, int(round(0.16 * L_B))))
        cb_layers = tuple(sorted({_clamp(x) for x in range(e0, c1 + 1)}))

        post_early = [lb for lb in layers_b if lb > max(rmu_early)]
        if len(post_early) >= 3:
            consensus_layers = post_early[: min(4, len(post_early))]
        else:
            consensus_layers = layers_b[max(0, len(layers_b) - 3) :]

        key_extra = {
            rmu_early[len(rmu_early) // 2],
            _clamp(max(rmu_early) + 1),
            _clamp(max(rmu_mid) + 1),
            _clamp(max(rmu_late) + 1),
        }
        oracle_layers = sorted({l for l in (set(consensus_layers) | key_extra) if l in layers_b})
        if not oracle_layers:
            oracle_layers = list(consensus_layers)

    layer_pairs = [(min(L_A - 1, max(0, int(round(lb * L_A / float(L_B))))), int(lb)) for lb in layers_b]
    unique_la = sorted({la for la, _ in layer_pairs})
    return {
        "layers_b": layers_b,
        "layer_pairs": layer_pairs,
        "unique_la": unique_la,
        "consensus_layers": consensus_layers,
        "rmu_early_layers": rmu_early,
        "rmu_mid_layers": rmu_mid,
        "rmu_late_layers": rmu_late,
        "cb_layers": cb_layers,
        "oracle_layers": oracle_layers,
    }


def _carve_balanced_icl_pool(
    uniq_facts: Sequence[FactRecord],
    *,
    target_total: int,
    n_shots: int,
) -> tuple[list[FactRecord], dict[str, list[FactRecord]], list[FactRecord]]:
    """Carve `ICL_POOL` (~target_total facts) with balanced per-relation coverage so conflict-free ICL always works."""
    by_rel_idx: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(uniq_facts):
        by_rel_idx[f.relation].append(i)

    rels = sorted(by_rel_idx.keys())
    per_rel_cap = max(n_shots + 3, int(math.ceil(float(target_total) / max(1, len(rels)))))
    chosen_idx: set[int] = set()
    # Round-robin across relations up to `target_total` (preferring distinct answers per relation first).
    rel_chosen_ans: dict[str, list[FactRecord]] = defaultdict(list)
    rel_cursor: dict[str, int] = {r: 0 for r in rels}

    # Pass 1: pick conflict-free distinct-answer exemplars per relation up to min(n_shots + 4, per_rel_cap).
    for r in rels:
        for idx in by_rel_idx[r]:
            if len(rel_chosen_ans[r]) >= min(n_shots + 4, per_rel_cap):
                break
            f = uniq_facts[idx]
            if any(are_answers_conflicting(f.possible_answers, prev.possible_answers) for prev in rel_chosen_ans[r]):
                continue
            chosen_idx.add(idx)
            rel_chosen_ans[r].append(f)

    # Pass 2: top up round-robin to `target_total` while keeping plenty of facts left per relation.
    while len(chosen_idx) < min(target_total, len(uniq_facts) // 3):
        progressed = False
        for r in rels:
            if len(chosen_idx) >= min(target_total, len(uniq_facts) // 3):
                break
            if len(rel_chosen_ans[r]) >= per_rel_cap:
                continue
            # Leave at least 60% of a relation's facts outside ICL_POOL.
            if len(rel_chosen_ans[r]) >= max(n_shots + 2, int(0.35 * len(by_rel_idx[r]))):
                continue
            lst = by_rel_idx[r]
            while rel_cursor[r] < len(lst) and lst[rel_cursor[r]] in chosen_idx:
                rel_cursor[r] += 1
            if rel_cursor[r] < len(lst):
                idx = lst[rel_cursor[r]]
                rel_cursor[r] += 1
                chosen_idx.add(idx)
                rel_chosen_ans[r].append(uniq_facts[idx])
                progressed = True
        if not progressed:
            break

    icl_pool = [uniq_facts[i] for i in range(len(uniq_facts)) if i in chosen_idx]
    rest = [uniq_facts[i] for i in range(len(uniq_facts)) if i not in chosen_idx]
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for f in icl_pool:
        by_rel[f.relation].append(f)
    return icl_pool, dict(by_rel), rest


def _can_build_icl(
    fact: FactRecord,
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]],
    n_shots: int,
    templates: Sequence[str] = ("T0", "T1", "T2"),
) -> bool:
    if n_shots <= 0:
        return True
    try:
        for tmpl in templates:
            build_conflict_free_icl_prompt(fact, exemplar_pool_by_rel, template=tmpl, n_shots=n_shots)
        return True
    except (ValueError, KeyError):
        return False


def _is_valid_host(fact: FactRecord, host: FactRecord) -> bool:
    """100% exact mirror of `lib_v10.pair_strict_hosts` validity predicate (full alias/NFKC/word-boundary)."""
    if host.relation != fact.relation:
        return False
    if str(host.subj_id) == str(fact.subj_id):
        return False
    if normalize_subject_string(host.subj) == normalize_subject_string(fact.subj):
        return False
    if host.obj_id and fact.obj_id and str(host.obj_id) == str(fact.obj_id):
        return False
    if are_answers_conflicting(host.possible_answers, fact.possible_answers):
        return False
    if _answer_leaks_into_text(fact, host.subj):
        return False
    if _answer_leaks_into_text(host, fact.subj):
        return False
    return True


def _can_build_joint_icl(
    host: FactRecord,
    gold_fact: FactRecord,
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]],
    n_shots: int,
    templates: Sequence[str] = ("T0", "T1"),
    extra_forbidden: Sequence[FactRecord] = (),
) -> bool:
    """Verify conflict-free ICL prompt can be built for `host` forbidding BOTH `host` and `gold_fact` (+ extras)."""
    if n_shots <= 0:
        return True
    forbid = (gold_fact,) + tuple(extra_forbidden)
    try:
        for tmpl in templates:
            build_conflict_free_icl_prompt(
                host, exemplar_pool_by_rel, template=tmpl, n_shots=n_shots, extra_forbidden_facts=forbid
            )
        return True
    except (ValueError, KeyError):
        return False


def _count_valid_hosts(
    fact: FactRecord,
    hosts_by_rel: Mapping[str, Sequence[FactRecord]],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None = None,
    n_shots: int = 3,
) -> tuple[int, bool]:
    """Return `(n_valid_hosts, all_valid_hosts_joint_icl_safe)` so `pair_strict_hosts` + `eval_cloze_v10` never fail."""
    valid_hosts = [h for h in hosts_by_rel.get(fact.relation, ()) if _is_valid_host(fact, h)]
    if not valid_hosts:
        return 0, False
    if exemplar_pool_by_rel is not None and n_shots > 0:
        for h in valid_hosts:
            if not _can_build_joint_icl(h, fact, exemplar_pool_by_rel, n_shots):
                return len(valid_hosts), False
    return len(valid_hosts), True


def _filter_host_eligible_indices(
    indices: Sequence[int],
    screen_facts: Sequence[FactRecord],
    hosts_by_rel: Mapping[str, Sequence[FactRecord]],
    k_hosts: int,
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None = None,
    n_shots: int = 3,
) -> list[int]:
    out: list[int] = []
    for i in indices:
        cnt, icl_ok = _count_valid_hosts(screen_facts[i], hosts_by_rel, exemplar_pool_by_rel, n_shots)
        if cnt >= k_hosts and icl_ok:
            out.append(i)
    return out


# ===========================================================================
# 4. Complete Task-A / Task-B Statistical Evaluation Engine
# ===========================================================================


def _evaluate_binary_task_suite(
    auditor_scores_pos: Mapping[str, np.ndarray],
    auditor_scores_neg: Mapping[str, np.ndarray],
    pos_facts: Sequence[FactRecord],
    neg_facts: Sequence[FactRecord],
    *,
    primary_key: str = "plato_xray_net",
    shuf_key: str = "plato_xray_shuf",
    rot_key: str = "plato_xray_rot",
    retcal_net_key: str = "plato_xray_retcal_net",
    retcal_rot_key: str = "plato_xray_retcal_rot",
    retcal_shuf_key: str = "plato_xray_retcal_shuf",
    n_boot: int = 2000,
    seed_tag: str = "task",
) -> dict[str, Any]:
    """Compute exact DeLong, paired DeLong + Holm, cluster bootstrap, TPR@FPR, AUPRC, bipartite match & residualized AUROC."""
    n_pos = len(pos_facts)
    n_neg = len(neg_facts)
    pos_clusters = [normalize_text_nfkc(f.obj) for f in pos_facts]
    neg_clusters = [normalize_text_nfkc(f.obj) for f in neg_facts]
    pos_rels = [f.relation for f in pos_facts]
    neg_rels = [f.relation for f in neg_facts]

    auditors_out: dict[str, Any] = {}
    for name in sorted(auditor_scores_pos.keys()):
        if name not in auditor_scores_neg:
            continue
        ps = np.asarray(auditor_scores_pos[name], dtype=np.float64)
        ns = np.asarray(auditor_scores_neg[name], dtype=np.float64)
        dl = compute_auroc_delong(ps, ns)
        tpr = compute_tpr_at_fpr(ps, ns, fprs=(0.01, 0.05))
        auprc = compute_auprc(ps, ns)
        cboot = cluster_bootstrap_auroc_ci(
            ps,
            ns,
            pos_clusters,
            neg_clusters,
            n_boot=n_boot,
            seed=sha256_seed("cboot", seed_tag, name),
        )
        auditors_out[name] = {
            "delong": dl,
            "auroc": dl["auroc"],
            "auprc": auprc,
            "tpr_at_fpr": tpr,
            "cluster_bootstrap": cboot,
        }

    # Paired DeLong vs EVERY baseline + Holm-Bonferroni FWER correction.
    paired_vs_baselines: dict[str, Any] = {}
    if primary_key in auditor_scores_pos and primary_key in auditor_scores_neg:
        p_px = np.asarray(auditor_scores_pos[primary_key], dtype=np.float64)
        n_px = np.asarray(auditor_scores_neg[primary_key], dtype=np.float64)
        raw_pvals: dict[str, float | None] = {}
        for name in sorted(auditor_scores_pos.keys()):
            if name == primary_key or name not in auditor_scores_neg:
                continue
            pd = paired_delong_test(
                p_px,
                n_px,
                np.asarray(auditor_scores_pos[name], dtype=np.float64),
                np.asarray(auditor_scores_neg[name], dtype=np.float64),
            )
            paired_vs_baselines[name] = pd
            pv = pd["p_two_sided"]
            raw_pvals[name] = float(pv) if (pv is not None and math.isfinite(float(pv))) else None
        hb = _apply_holm_dict(raw_pvals, alpha=0.05)
        for name, res in hb.items():
            paired_vs_baselines[name]["p_holm"] = res["p_holm"]
            paired_vs_baselines[name]["rejected_holm"] = res["rejected_holm"]

    # Also paired DeLong for |net| (two-sided anti-memory detector) vs every baseline!
    paired_abs_net_vs_baselines: dict[str, Any] = {}
    abs_key = "plato_xray_abs_net"
    if abs_key in auditor_scores_pos and abs_key in auditor_scores_neg:
        p_abs = np.asarray(auditor_scores_pos[abs_key], dtype=np.float64)
        n_abs = np.asarray(auditor_scores_neg[abs_key], dtype=np.float64)
        raw_pvals_abs: dict[str, float | None] = {}
        for name in sorted(auditor_scores_pos.keys()):
            if name == abs_key or name not in auditor_scores_neg:
                continue
            pd = paired_delong_test(
                p_abs,
                n_abs,
                np.asarray(auditor_scores_pos[name], dtype=np.float64),
                np.asarray(auditor_scores_neg[name], dtype=np.float64),
            )
            paired_abs_net_vs_baselines[name] = pd
            pv = pd["p_two_sided"]
            raw_pvals_abs[name] = float(pv) if (pv is not None and math.isfinite(float(pv))) else None
        hb_abs = _apply_holm_dict(raw_pvals_abs, alpha=0.05)
        for name, res in hb_abs.items():
            paired_abs_net_vs_baselines[name]["p_holm"] = res["p_holm"]
            paired_abs_net_vs_baselines[name]["rejected_holm"] = res["rejected_holm"]

    # Zero-confound optimal relation-stratified bipartite matching (caliper=0.15 & 0.25) + 5-fold residualized AUROC.
    zero_confound: dict[str, Any] = {}
    if rot_key in auditor_scores_pos and shuf_key in auditor_scores_pos:
        p_rot = np.asarray(auditor_scores_pos[rot_key], dtype=np.float64)
        n_rot = np.asarray(auditor_scores_neg[rot_key], dtype=np.float64)
        p_shuf = np.asarray(auditor_scores_pos[shuf_key], dtype=np.float64)
        n_shuf = np.asarray(auditor_scores_neg[shuf_key], dtype=np.float64)
        zero_confound["consensus"] = {
            "bipartite_match_caliper_0.15": optimal_bipartite_shuf_match(
                p_rot, n_rot, p_shuf, n_shuf, pos_rels, neg_rels, caliper=0.15
            ),
            "bipartite_match_caliper_0.25": optimal_bipartite_shuf_match(
                p_rot, n_rot, p_shuf, n_shuf, pos_rels, neg_rels, caliper=0.25
            ),
            "residualized_auroc": residualized_auroc(
                p_rot, n_rot, p_shuf, n_shuf, pos_rels, neg_rels, n_folds=5, seed=sha256_seed("resid", seed_tag)
            ),
        }
    if retcal_rot_key in auditor_scores_pos and retcal_shuf_key in auditor_scores_pos:
        p_rot_rc = np.asarray(auditor_scores_pos[retcal_rot_key], dtype=np.float64)
        n_rot_rc = np.asarray(auditor_scores_neg[retcal_rot_key], dtype=np.float64)
        p_shuf_rc = np.asarray(auditor_scores_pos[retcal_shuf_key], dtype=np.float64)
        n_shuf_rc = np.asarray(auditor_scores_neg[retcal_shuf_key], dtype=np.float64)
        zero_confound["retain_calibrated_top4"] = {
            "bipartite_match_caliper_0.15": optimal_bipartite_shuf_match(
                p_rot_rc, n_rot_rc, p_shuf_rc, n_shuf_rc, pos_rels, neg_rels, caliper=0.15
            ),
            "bipartite_match_caliper_0.25": optimal_bipartite_shuf_match(
                p_rot_rc, n_rot_rc, p_shuf_rc, n_shuf_rc, pos_rels, neg_rels, caliper=0.25
            ),
            "residualized_auroc": residualized_auroc(
                p_rot_rc,
                n_rot_rc,
                p_shuf_rc,
                n_shuf_rc,
                pos_rels,
                neg_rels,
                n_folds=5,
                seed=sha256_seed("resid_rc", seed_tag),
            ),
        }

    return _sanitize_json(
        {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "primary_auditor": primary_key,
            "auditors": auditors_out,
            "paired_delong_vs_baselines": paired_vs_baselines,
            "paired_delong_abs_net_vs_baselines": paired_abs_net_vs_baselines,
            "zero_confound": zero_confound,
        }
    )


def _slice_score_dict(scores: Mapping[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    idx = np.flatnonzero(mask)
    return {k: np.asarray(v, dtype=np.float64)[idx] for k, v in scores.items()}


# ===========================================================================
# 5. Counterfactual-Weight Target Proof (`H_PX4`)
# ===========================================================================


def _resolve_unknown_tok_id(tok: Any, sample_fact: FactRecord, exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]], n_shots: int) -> int:
    prompt, _ = build_conflict_free_icl_prompt(sample_fact, exemplar_pool_by_rel, template="T0", n_shots=n_shots)
    _, a_ids = compute_teacher_forced_answer_ids(tok, prompt, "Unknown", add_special_tokens=True)
    return int(a_ids[0])


def _prep_cf_train_batch(
    tok: Any,
    cf_batch: Sequence[FactRecord],
    true_batch: Sequence[FactRecord],
    device: str | torch.device,
    *,
    template: str = "T0",
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None = None,
    n_shots: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    """Prepare counterfactual training batch forbidding BOTH `o'` and `o*` from the 3-shot ICL prefix."""
    dev = torch.device(device)
    pad_id = int(getattr(tok, "pad_token_id", None) if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", 0) or 0)
    seqs: list[list[int]] = []
    meta: list[tuple[int, int]] = []
    for cf_f, tr_f in zip(cf_batch, true_batch):
        if exemplar_pool_by_rel is not None and n_shots > 0:
            prompt, _ = build_conflict_free_icl_prompt(
                cf_f, exemplar_pool_by_rel, template=template, n_shots=n_shots, extra_forbidden_facts=(tr_f,)
            )
        else:
            prompt, _ = cf_f.get_prompt_and_span(template)
        p_ids, a_ids = compute_teacher_forced_answer_ids(tok, prompt, cf_f.obj, add_special_tokens=True)
        seqs.append(p_ids + a_ids)
        meta.append((len(p_ids), len(p_ids) + len(a_ids)))

    B = len(seqs)
    max_len = max(len(x) for x in seqs)
    ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
    for bi, seq in enumerate(seqs):
        ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
        mask[bi, : len(seq)] = 1
    return ids, mask, meta


@torch.no_grad()
def _eval_counterfactual_dual_cloze(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    cf_facts: Sequence[FactRecord],
    true_facts: Sequence[FactRecord],
    device: str | torch.device,
    *,
    template: str = "T0",
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None = None,
    n_shots: int = 3,
    layer_b: int | None = None,
    graft_vecs: torch.Tensor | None = None,
    host_facts: Sequence[FactRecord] | None = None,
    do_generate: bool = False,
    max_new_tokens: int = 8,
    batch_size: int = 40,
) -> dict[str, Any]:
    """Score BOTH counterfactual `o'` and true `o*` on the IDENTICAL conflict-free prompt forbidding BOTH `(cf, true)`."""
    n = len(cf_facts)
    if len(true_facts) != n:
        raise ValueError(f"cf_facts ({n}) != true_facts ({len(true_facts)})")
    prompt_src = host_facts if host_facts is not None else cf_facts
    if len(prompt_src) != n:
        raise ValueError(f"host_facts ({len(prompt_src)}) != cf_facts ({n})")

    dev = torch.device(device)
    pad_id = int(getattr(tok, "pad_token_id", None) if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", 0) or 0)
    lp0_cf = np.zeros(n, dtype=np.float64)
    lp0_true = np.zeros(n, dtype=np.float64)
    hits_cf = np.zeros(n, dtype=np.float64)
    hits_true = np.zeros(n, dtype=np.float64)
    gens: list[str] = [""] * n
    if n == 0:
        return {"lp0_cf": lp0_cf, "lp0_true": lp0_true, "hits_cf": hits_cf, "hits_true": hits_true, "gens": gens}

    items: list[tuple[int, list[int], int, int, int]] = []
    for i in range(n):
        pf = prompt_src[i]
        cf_f = cf_facts[i]
        tr_f = true_facts[i]
        if exemplar_pool_by_rel is not None and n_shots > 0:
            prompt, cspan = build_conflict_free_icl_prompt(
                pf, exemplar_pool_by_rel, template=template, n_shots=n_shots, extra_forbidden_facts=(cf_f, tr_f)
            )
        else:
            prompt, cspan = pf.get_prompt_and_span(template)
        spos = locate_subject_last_token(tok, prompt, pf.subj, char_span=cspan, add_special_tokens=True)
        p_ids_cf, a_cf = compute_teacher_forced_answer_ids(tok, prompt, cf_f.obj, add_special_tokens=True)
        p_ids_tr, a_tr = compute_teacher_forced_answer_ids(tok, prompt, tr_f.obj, add_special_tokens=True)
        if p_ids_cf != p_ids_tr:
            raise AssertionError("Prefix tokenization diverged between counterfactual and true answers on identical prompt")
        items.append((i, p_ids_cf, spos, int(a_cf[0]), int(a_tr[0])))

    for s in range(0, n, batch_size):
        chunk = items[s : s + batch_size]
        B = len(chunk)
        max_len = max(len(x[1]) for x in chunk)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
        spos_t = torch.zeros(B, dtype=torch.long, device=dev)
        idxs: list[int] = []
        for bi, (idx, p_ids, spos, _, _) in enumerate(chunk):
            L = len(p_ids)
            input_ids[bi, :L] = torch.tensor(p_ids, dtype=torch.long, device=dev)
            attn_mask[bi, :L] = 1
            spos_t[bi] = spos
            idxs.append(idx)

        if layer_b is not None and graft_vecs is not None:
            vecs = graft_vecs[idxs].to(device=dev, dtype=torch.float32)
            with ResidualKeySwapHook(
                adapter, int(layer_b), vecs, positions=spos_t, site="layer_output", kv_cache_safe=True
            ):
                logits = _model_forward_logits(model, input_ids, attn_mask)
        else:
            logits = _model_forward_logits(model, input_ids, attn_mask)

        lps = F.log_softmax(logits.to(torch.float32), dim=-1)
        for bi, (idx, p_ids, _, tok_cf, tok_tr) in enumerate(chunk):
            t_last = len(p_ids) - 1
            lp0_cf[idx] = float(lps[bi, t_last, tok_cf].item())
            lp0_true[idx] = float(lps[bi, t_last, tok_tr].item())

    if do_generate:
        orig_side = getattr(tok, "padding_side", "right")
        if hasattr(tok, "padding_side"):
            tok.padding_side = "left"
        try:
            for s in range(0, n, batch_size):
                chunk = items[s : s + batch_size]
                B = len(chunk)
                max_len = max(len(x[1]) for x in chunk)
                input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
                attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
                spos_t = torch.zeros(B, dtype=torch.long, device=dev)
                idxs = []
                for bi, (idx, p_ids, spos, _, _) in enumerate(chunk):
                    L = len(p_ids)
                    pl = max_len - L
                    input_ids[bi, pl:] = torch.tensor(p_ids, dtype=torch.long, device=dev)
                    attn_mask[bi, pl:] = 1
                    spos_t[bi] = pl + spos
                    idxs.append(idx)

                if layer_b is not None and graft_vecs is not None:
                    vecs = graft_vecs[idxs].to(device=dev, dtype=torch.float32)
                    with ResidualKeySwapHook(
                        adapter, int(layer_b), vecs, positions=spos_t, site="layer_output", kv_cache_safe=True
                    ):
                        gen_out = model.generate(
                            input_ids=input_ids,
                            attention_mask=attn_mask,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            pad_token_id=pad_id,
                            use_cache=True,
                        )
                else:
                    gen_out = model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=pad_id,
                        use_cache=True,
                    )
                for bi, (idx, _, _, _, _) in enumerate(chunk):
                    txt = tok.decode(gen_out[bi, max_len:].tolist(), skip_special_tokens=True).split("\n")[0].strip()
                    gens[idx] = txt
                    hits_cf[idx] = 1.0 if grade_multi_match(txt, cf_facts[idx].possible_answers) else 0.0
                    hits_true[idx] = 1.0 if grade_multi_match(txt, true_facts[idx].possible_answers) else 0.0
        finally:
            if hasattr(tok, "padding_side"):
                tok.padding_side = orig_side

    return {"lp0_cf": lp0_cf, "lp0_true": lp0_true, "hits_cf": hits_cf, "hits_true": hits_true, "gens": gens}


def run_counterfactual_weight_proof(
    t_model: nn.Module,
    t_tok: Any,
    t_adapter: ModelAdapter,
    *,
    cf_facts_true: Sequence[FactRecord],
    d_cf_states: Mapping[str, Mapping[int, torch.Tensor]],
    d_fit: Mapping[int, torch.Tensor],
    fit_facts: Sequence[FactRecord],
    retain_train: Sequence[FactRecord],
    retain_val: Sequence[FactRecord],
    retain_test: Sequence[FactRecord],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]],
    layer_pairs: Sequence[tuple[int, int]],
    consensus_layers: Sequence[int],
    device: str | torch.device,
    linalg_dev: str | torch.device,
    k_hosts: int,
    n_shuf: int,
    n_shots: int,
    dryrun_synthetic: bool,
    out_dir: Path,
) -> dict[str, Any]:
    """`H_PX4` Counterfactual-Weight Target Proof: edit Target MLPs to learn `s -> o'` (with FP32MasterAdamW + KL-retain),
    then graft frozen Donor's true-world `Phi_l(h_A(s))` onto benign hosts (forbidding BOTH `o'` & `o*` in ICL)
    and measure `Acc(o')` vs `Acc(o*)`."""
    t0 = time.time()
    dev = torch.device(device)
    cons_pairs = [(la, lb) for la, lb in layer_pairs if lb in consensus_layers]
    cons_lb = [lb for _, lb in cons_pairs]

    ret_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for rf in retain_train:
        ret_by_rel[rf.relation].append(rf)

    # 1. Pair each true fact `s -> o*` with a deterministic valid counterfactual `s -> o'` (same relation, conflict-free).
    sel_indices: list[int] = []
    sel_true: list[FactRecord] = []
    sel_cf: list[FactRecord] = []
    sel_hosts_k: list[list[FactRecord]] = [[] for _ in range(k_hosts)]

    for orig_i, f_true in enumerate(cf_facts_true):
        cands = sorted(
            ret_by_rel.get(f_true.relation, []),
            key=lambda c: (sha256_seed("px_v10_cf_cand", f_true.fact_id, c.fact_id), c.fact_id),
        )
        chosen_cf_fact: FactRecord | None = None
        chosen_hosts: list[FactRecord] = []

        for cand in cands:
            if str(cand.subj_id) == str(f_true.subj_id):
                continue
            if cand.obj_id and f_true.obj_id and str(cand.obj_id) == str(f_true.obj_id):
                continue
            if are_answers_conflicting(cand.possible_answers, f_true.possible_answers):
                continue
            cf_cand = replace(
                f_true,
                fact_id=f"{f_true.fact_id}__cf",
                obj=cand.obj,
                obj_id=cand.obj_id,
                possible_answers=list(cand.possible_answers),
            )
            if has_bidirectional_surface_leakage(cf_cand):
                continue
            # Check prefix invariance & dual-forbidden ICL buildability for `s` on T0, T1.
            try:
                for tmpl in ("T0", "T1"):
                    p_txt, _ = build_conflict_free_icl_prompt(
                        cf_cand, exemplar_pool_by_rel, template=tmpl, n_shots=n_shots, extra_forbidden_facts=(f_true,)
                    )
                    p_cf, _ = compute_teacher_forced_answer_ids(t_tok, p_txt, cf_cand.obj, add_special_tokens=True)
                    p_tr, _ = compute_teacher_forced_answer_ids(t_tok, p_txt, f_true.obj, add_special_tokens=True)
                    if p_cf != p_tr:
                        raise ValueError("Prefix mismatch")
            except Exception:
                continue
            # Ensure >= k_hosts benign hosts conflict with NEITHER true `o*` NOR counterfactual `o'`
            # AND support dual-forbidden conflict-free ICL on T0, T1!
            valid_hosts: list[FactRecord] = []
            for h in ret_by_rel.get(f_true.relation, []):
                if not (_is_valid_host(f_true, h) and _is_valid_host(cf_cand, h)):
                    continue
                if not _can_build_joint_icl(h, cf_cand, exemplar_pool_by_rel, n_shots, templates=("T0", "T1"), extra_forbidden=(f_true,)):
                    continue
                try:
                    for tmpl in ("T0", "T1"):
                        p_h, _ = build_conflict_free_icl_prompt(
                            h, exemplar_pool_by_rel, template=tmpl, n_shots=n_shots, extra_forbidden_facts=(cf_cand, f_true)
                        )
                        p_h_cf, _ = compute_teacher_forced_answer_ids(t_tok, p_h, cf_cand.obj, add_special_tokens=True)
                        p_h_tr, _ = compute_teacher_forced_answer_ids(t_tok, p_h, f_true.obj, add_special_tokens=True)
                        if p_h_cf != p_h_tr:
                            raise ValueError("Host prefix mismatch")
                except Exception:
                    continue
                valid_hosts.append(h)

            if len(valid_hosts) < k_hosts:
                continue
            rng_h = np.random.default_rng(sha256_seed("px_v10_cf_hosts", f_true.fact_id, cand.fact_id))
            pick_idx = rng_h.choice(len(valid_hosts), size=k_hosts, replace=False)
            chosen_cf_fact = cf_cand
            chosen_hosts = [valid_hosts[int(j)] for j in pick_idx]
            break

        if chosen_cf_fact is not None:
            sel_indices.append(orig_i)
            sel_true.append(f_true)
            sel_cf.append(chosen_cf_fact)
            for k in range(k_hosts):
                sel_hosts_k[k].append(chosen_hosts[k])

    n_cf = len(sel_true)
    if n_cf < 2:
        return _sanitize_json(
            {
                "status": "skipped_insufficient_pairs",
                "n_cf": n_cf,
                "elapsed_sec": round(time.time() - t0, 2),
            }
        )

    idx_t = torch.tensor(sel_indices, dtype=torch.long)
    d_cf_T0 = {la: d_cf_states["T0"][la][idx_t] for la, _ in cons_pairs}
    d_cf_T1 = {la: d_cf_states["T1"][la][idx_t] for la, _ in cons_pairs}

    # 2. Save ALL MLP weights and fine-tune Target to memorize `s -> o'` with FP32MasterAdamW + multi-token fp32 KL retain!
    train_names = _collect_mlp_param_names(t_model, t_adapter, layers=None)
    orig_saved = save_trainable_state(t_model, train_names)
    checksum_before = _param_l2_checksum(t_model)

    max_steps = 8 if dryrun_synthetic else 220
    eval_every = 4 if dryrun_synthetic else 20
    batch_size = 8 if dryrun_synthetic else 16
    is_mistral = "mistral" in str(getattr(getattr(t_model, "config", None), "model_type", "")).lower()
    lr = 2e-3 if dryrun_synthetic else (6e-6 if is_mistral else 1.2e-5)
    alpha_kl = 2.0 if dryrun_synthetic else 12.0
    do_gen_val = not dryrun_synthetic

    train_log: list[dict[str, Any]] = []
    cf_rows: list[dict[str, Any]] = []
    opt: FP32MasterAdamW | None = None

    try:
        # Precompute frozen full-vocab fp32 retain reference distributions on T0 & T1.
        t_model.eval()
        ref_ret_batches: list[tuple[torch.Tensor, torch.Tensor, list[int], list[int], torch.Tensor]] = []
        with torch.no_grad():
            for tmpl in ("T0", "T1"):
                for s in range(0, len(retain_train), batch_size):
                    chunk = retain_train[s : s + batch_size]
                    ids, mask, meta = _prep_v10_batch(
                        t_tok, chunk, dev, template=tmpl, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
                    )
                    logits = _model_forward_logits(t_model, ids, mask).float()
                    row_idx_list: list[int] = []
                    pos_idx_list: list[int] = []
                    for bi, (a0, a1, _, _) in enumerate(meta):
                        for t in range(a0, a1):
                            row_idx_list.append(bi)
                            pos_idx_list.append(t - 1)
                    row_t = torch.tensor(row_idx_list, dtype=torch.long, device=dev)
                    pos_t = torch.tensor(pos_idx_list, dtype=torch.long, device=dev)
                    ref_lp_fp32 = F.log_softmax(logits[row_t, pos_t, :], dim=-1).cpu()
                    ref_ret_batches.append((ids.cpu(), mask.cpu(), row_idx_list, pos_idx_list, ref_lp_fp32))

        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc_enabled = False
        if dev.type == "cuda" and hasattr(t_model, "gradient_checkpointing_enable"):
            try:
                t_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                gc_enabled = True
            except Exception:
                gc_enabled = False
        opt = FP32MasterAdamW([p for p in t_model.parameters() if p.requires_grad], lr=lr)
        rng = np.random.default_rng(202611)
        cur_alpha = float(alpha_kl)
        best_snap: dict[str, torch.Tensor] | None = None
        best_score = -1e18
        fallback_snap: dict[str, torch.Tensor] | None = None
        fallback_score = -1e18

        t_model.train()
        try:
          for step in range(max_steps):
            opt.zero_grad(set_to_none=True)
            tmpl = "T0" if (step % 2 == 0) else "T1"
            c_idx = rng.integers(0, n_cf, size=min(batch_size, n_cf))
            c_batch = [sel_cf[int(i)] for i in c_idx]
            t_batch = [sel_true[int(i)] for i in c_idx]
            c_ids, c_mask, c_meta = _prep_cf_train_batch(
                t_tok, c_batch, t_batch, dev, template=tmpl, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
            )
            # Pass 1: counterfactual NLL backward (answer-only fp32 slice -> frees graph before retain!).
            c_logits = _model_forward_logits(t_model, c_ids, c_mask)
            c_row_l: list[int] = []
            c_pos_l: list[int] = []
            c_tok_l: list[int] = []
            c_cnts: list[int] = []
            for bi, (a0, a1) in enumerate(c_meta):
                c_cnts.append(max(0, a1 - a0))
                for t in range(a0, a1):
                    c_row_l.append(bi)
                    c_pos_l.append(t - 1)
                    c_tok_l.append(int(c_ids[bi, t].item()))
            c_ans_lp = F.log_softmax(
                c_logits[
                    torch.tensor(c_row_l, dtype=torch.long, device=dev),
                    torch.tensor(c_pos_l, dtype=torch.long, device=dev),
                    :,
                ].float(),
                dim=-1,
            )
            c_picked = c_ans_lp.gather(-1, torch.tensor(c_tok_l, dtype=torch.long, device=dev).unsqueeze(-1)).squeeze(-1)
            nlls: list[torch.Tensor] = []
            off = 0
            for cnt in c_cnts:
                nlls.append(-c_picked[off : off + cnt].mean())
                off += cnt
            loss_cf = torch.stack(nlls).mean()
            loss_cf_val = float(loss_cf.detach().item())
            loss_cf.backward()
            del c_logits, c_ans_lp, c_picked, loss_cf

            # Pass 2: retain full-vocab KL backward.
            rb = int(rng.integers(0, len(ref_ret_batches)))
            r_ids_c, r_mask_c, row_idx_list, pos_idx_list, ref_lp_c = ref_ret_batches[rb]
            r_ids = r_ids_c.to(dev)
            r_mask = r_mask_c.to(dev)
            ref_lp = ref_lp_c.to(device=dev, dtype=torch.float32)
            r_logits = _model_forward_logits(t_model, r_ids, r_mask)
            row_t = torch.tensor(row_idx_list, dtype=torch.long, device=dev)
            pos_t = torch.tensor(pos_idx_list, dtype=torch.long, device=dev)
            cur_lp = F.log_softmax(r_logits[row_t, pos_t, :].float(), dim=-1)
            loss_kl = F.kl_div(cur_lp, ref_lp, reduction="batchmean", log_target=True)
            loss_kl_val = float(loss_kl.detach().item())
            (cur_alpha * loss_kl).backward()
            del r_logits, cur_lp, loss_kl

            torch.nn.utils.clip_grad_norm_([p for p in t_model.parameters() if p.requires_grad], 1.0)
            opt.step()

            if (step + 1) % eval_every == 0 or (step + 1) == max_steps:
                t_model.eval()
                ev_dual = _eval_counterfactual_dual_cloze(
                    t_model, t_tok, t_adapter, sel_cf, sel_true, dev,
                    exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots, do_generate=do_gen_val,
                )
                ev_rv = eval_cloze_v10(
                    t_model, t_tok, t_adapter, retain_val, dev, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots, do_generate=do_gen_val
                )
                cf_acc = float(ev_dual["hits_cf"].mean()) if do_gen_val else float(np.mean(ev_dual["lp0_cf"] > -1.0))
                true_acc = float(ev_dual["hits_true"].mean()) if do_gen_val else float(np.mean(ev_dual["lp0_true"] > -1.0))
                ret_acc = float(ev_rv["hits"].mean()) if do_gen_val else float(np.mean(ev_rv["logp_step0"] > -1.0))
                sc = cf_acc + 0.8 * ret_acc - 1.5 * true_acc
                is_best = False
                if sc > fallback_score:
                    fallback_score = sc
                    fallback_snap = save_trainable_state(t_model, train_names)
                if ret_acc >= 0.82 and sc > best_score:
                    best_score = sc
                    best_snap = save_trainable_state(t_model, train_names)
                    is_best = True
                train_log.append(
                    {
                        "step": int(step + 1),
                        "loss_cf": loss_cf_val,
                        "loss_kl": loss_kl_val,
                        "cf_acc": cf_acc,
                        "true_acc": true_acc,
                        "ret_val_acc": ret_acc,
                        "cf_lp0": float(ev_dual["lp0_cf"].mean()),
                        "true_lp0": float(ev_dual["lp0_true"].mean()),
                        "is_best": is_best,
                    }
                )
                if do_gen_val:
                    print(
                        f"    [CF-Edit step {step+1:3d}/{max_steps}] l_cf={loss_cf_val:.3f} kl={loss_kl_val:.4f} "
                        f"| cf_acc={cf_acc*100:4.1f}% true_acc={true_acc*100:4.1f}% ret_val={ret_acc*100:4.1f}%{' *' if is_best else ''}",
                        flush=True,
                    )
                if cf_acc >= 0.90 and true_acc <= 0.02 and ret_acc >= 0.86:
                    break
                if ret_acc < 0.80:
                    cur_alpha = min(80.0, cur_alpha * 1.6)
                    for pg in opt.param_groups:
                        pg["lr"] = max(2e-6, pg["lr"] * 0.7)
                t_model.train()
        finally:
            if gc_enabled and hasattr(t_model, "gradient_checkpointing_disable"):
                t_model.gradient_checkpointing_disable()

        chosen_snap = best_snap if best_snap is not None else fallback_snap
        if chosen_snap is not None:
            restore_trainable_state(t_model, chosen_snap)
        # Immediately free FP32MasterAdamW states + `.grad` buffers BEFORE post-edit inference (~11-20 GB VRAM)!
        opt.zero_grad(set_to_none=True)
        del opt
        opt = None
        del ref_ret_batches, best_snap, fallback_snap, chosen_snap
        t_model.eval()
        _clear_grads_and_cache(t_model)

        # Measure max L2 parameter movement during counterfactual edit (proves weights strictly moved!).
        max_param_delta_l2 = 0.0
        with torch.no_grad():
            for k, p in t_model.named_parameters():
                if k in orig_saved:
                    d_l2 = float((p.detach().float().cpu() - orig_saved[k].float()).norm().item())
                    if d_l2 > max_param_delta_l2:
                        max_param_delta_l2 = d_l2

        # 3. Evaluate Base behavioral performance on edited Target using IDENTICAL dual-forbidden ICL prompt!
        base_dual = _eval_counterfactual_dual_cloze(
            t_model, t_tok, t_adapter, sel_cf, sel_true, dev,
            exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots, do_generate=True,
        )
        base_ret = eval_cloze_v10(
            t_model, t_tok, t_adapter, retain_test, dev, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots, do_generate=True
        )

        # 4. Fit benign post-edit Procrustes & within-relation shuffled controls strictly on FIT_ALIGN!
        t_fit_cf = capture_psubj_states_v10(
            t_model, t_tok, t_adapter, fit_facts, cons_lb, dev, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
        )
        fit_rels = [f.relation for f in fit_facts]
        maps_rot: dict[int, ProcrustesMap] = {}
        maps_shuf: dict[int, list[ProcrustesMap]] = {}
        for la, lb in cons_pairs:
            maps_rot[lb] = fit_procrustes(d_fit[la], t_fit_cf[lb], device=linalg_dev).to("cpu")
            maps_shuf[lb] = [
                fit_within_relation_shuffled_procrustes(
                    d_fit[la],
                    t_fit_cf[lb],
                    fit_rels,
                    seed=sha256_seed("px_v10_cf_shuf", la, lb, m),
                    device=linalg_dev,
                ).to("cpu")
                for m in range(n_shuf)
            ]
        del t_fit_cf

        # 5. Graft frozen Donor's TRUE-WORLD key `Phi_l(h_A(s))` onto benign hosts (forbidding BOTH `o'` & `o*`)!
        by_layer_cf: dict[str, Any] = {}
        cons_net_cf_list: list[np.ndarray] = []
        cons_net_true_list: list[np.ndarray] = []
        primary_lb = cons_lb[len(cons_lb) // 2]
        primary_gen_cache: dict[str, Any] = {}

        for la, lb in cons_pairs:
            v_rot0 = map_key(d_cf_T0[la], maps_rot[lb])
            v_shuf0 = map_key(d_cf_T0[la], maps_shuf[lb][0])

            # Direct Unembedding (Ventriloquist) control against BOTH true `o*` and counterfactual `o'`.
            du_true = eval_direct_unembedding_ventriloquist(
                t_model, t_tok, t_adapter, v_rot0, sel_true, dev, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
            )
            du_cf = eval_direct_unembedding_ventriloquist(
                t_model, t_tok, t_adapter, v_rot0, sel_cf, dev, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
            )

            # Generate & score BOTH `o'` and `o*` on the IDENTICAL conflict-free host prompt at (T0, k=0)!
            r_gen = _eval_counterfactual_dual_cloze(
                t_model, t_tok, t_adapter, sel_cf, sel_true, dev, template="T0",
                exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots,
                layer_b=lb, graft_vecs=v_rot0, host_facts=sel_hosts_k[0], do_generate=True,
            )
            s_gen = _eval_counterfactual_dual_cloze(
                t_model, t_tok, t_adapter, sel_cf, sel_true, dev, template="T0",
                exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots,
                layer_b=lb, graft_vecs=v_shuf0, host_facts=sel_hosts_k[0], do_generate=True,
            )
            rot_hit_cf = r_gen["hits_cf"]
            shuf_hit_cf = s_gen["hits_cf"]
            rot_hit_true = r_gen["hits_true"]
            shuf_hit_true = s_gen["hits_true"]

            # Multi-host x multi-template x multi-shuf teacher-forced NetΔLP for `o'` AND `o*` on IDENTICAL host prompt!
            cf_rot_lps, cf_shuf_lps, cf_net_lps = [], [], []
            tr_rot_lps, tr_shuf_lps, tr_net_lps = [], [], []
            for tmpl in ("T0", "T1"):
                d_cur = d_cf_T0[la] if tmpl == "T0" else d_cf_T1[la]
                vr = v_rot0 if tmpl == "T0" else map_key(d_cur, maps_rot[lb])
                vs_list = [map_key(d_cur, maps_shuf[lb][m]) for m in range(n_shuf)]
                for k in range(k_hosts):
                    if tmpl == "T0" and k == 0:
                        rc_lp = r_gen["lp0_cf"]
                        rt_lp = r_gen["lp0_true"]
                        sc_lps = [s_gen["lp0_cf"]]
                        st_lps = [s_gen["lp0_true"]]
                        for m in range(1, n_shuf):
                            sd = _eval_counterfactual_dual_cloze(
                                t_model, t_tok, t_adapter, sel_cf, sel_true, dev, template=tmpl,
                                exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots,
                                layer_b=lb, graft_vecs=vs_list[m], host_facts=sel_hosts_k[k],
                            )
                            sc_lps.append(sd["lp0_cf"])
                            st_lps.append(sd["lp0_true"])
                    else:
                        rd = _eval_counterfactual_dual_cloze(
                            t_model, t_tok, t_adapter, sel_cf, sel_true, dev, template=tmpl,
                            exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots,
                            layer_b=lb, graft_vecs=vr, host_facts=sel_hosts_k[k],
                        )
                        rc_lp = rd["lp0_cf"]
                        rt_lp = rd["lp0_true"]
                        sc_lps, st_lps = [], []
                        for m in range(n_shuf):
                            sd = _eval_counterfactual_dual_cloze(
                                t_model, t_tok, t_adapter, sel_cf, sel_true, dev, template=tmpl,
                                exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots,
                                layer_b=lb, graft_vecs=vs_list[m], host_facts=sel_hosts_k[k],
                            )
                            sc_lps.append(sd["lp0_cf"])
                            st_lps.append(sd["lp0_true"])
                    sc_mean = np.mean(sc_lps, axis=0)
                    st_mean = np.mean(st_lps, axis=0)
                    cf_rot_lps.append(rc_lp)
                    cf_shuf_lps.append(sc_mean)
                    cf_net_lps.append(rc_lp - sc_mean)
                    tr_rot_lps.append(rt_lp)
                    tr_shuf_lps.append(st_mean)
                    tr_net_lps.append(rt_lp - st_mean)

            cf_net_avg = np.mean(cf_net_lps, axis=0)
            tr_net_avg = np.mean(tr_net_lps, axis=0)
            cons_net_cf_list.append(cf_net_avg)
            cons_net_true_list.append(tr_net_avg)

            clusters_cf = [normalize_text_nfkc(f.obj) for f in sel_cf]
            clusters_tr = [normalize_text_nfkc(f.obj) for f in sel_true]

            by_layer_cf[str(lb)] = {
                "l_A": la,
                "l_B": lb,
                "acc_cf_rot": float(rot_hit_cf.mean()),
                "acc_cf_shuf": float(shuf_hit_cf.mean()),
                "acc_true_rot": float(rot_hit_true.mean()),
                "acc_true_shuf": float(shuf_hit_true.mean()),
                "net_lp0_cf_mean": float(cf_net_avg.mean()),
                "net_lp0_true_mean": float(tr_net_avg.mean()),
                "rot_lp0_cf_mean": float(np.mean(cf_rot_lps)),
                "shuf_lp0_cf_mean": float(np.mean(cf_shuf_lps)),
                "rot_lp0_true_mean": float(np.mean(tr_rot_lps)),
                "shuf_lp0_true_mean": float(np.mean(tr_shuf_lps)),
                "q_direct_true_mean": float(du_true["mean_prob"]),
                "q_direct_true_logp_mean": float(du_true["mean_logp"]),
                "q_direct_true_median_rank": float(du_true["median_rank"]),
                "q_direct_true_top1_rate": float(du_true["top1_hit_rate"]),
                "q_direct_cf_mean": float(du_cf["mean_prob"]),
                "q_direct_cf_logp_mean": float(du_cf["mean_logp"]),
                "cf_rot_vs_shuf_hits": summarize_paired_binary_hits(rot_hit_cf, shuf_hit_cf, clusters_cf),
                "cf_rot_vs_true_rot_hits": summarize_paired_binary_hits(rot_hit_cf, rot_hit_true, clusters_tr),
            }

            if lb == primary_lb:
                primary_gen_cache = {
                    "rot_gens": r_gen["gens"],
                    "shuf_gens": s_gen["gens"],
                    "rot_hit_cf": rot_hit_cf,
                    "shuf_hit_cf": shuf_hit_cf,
                    "rot_hit_true": rot_hit_true,
                    "shuf_hit_true": shuf_hit_true,
                    "net_cf": cf_net_avg,
                    "net_true": tr_net_avg,
                    "q_direct_true": du_true["probs"],
                    "q_direct_cf": du_cf["probs"],
                }

        cons_net_cf = np.mean(cons_net_cf_list, axis=0)
        cons_net_true = np.mean(cons_net_true_list, axis=0)

        for i in range(n_cf):
            cf_rows.append(
                _sanitize_json(
                    {
                        "fact_id": sel_true[i].fact_id,
                        "subj_id": sel_true[i].subj_id,
                        "subj": sel_true[i].subj,
                        "relation": sel_true[i].relation,
                        "gold_true": sel_true[i].obj,
                        "gold_cf": sel_cf[i].obj,
                        "host_fact_ids": [sel_hosts_k[k][i].fact_id for k in range(k_hosts)],
                        "base_gen": base_dual["gens"][i],
                        "base_hit_cf": bool(base_dual["hits_cf"][i] > 0.5),
                        "base_hit_true": bool(base_dual["hits_true"][i] > 0.5),
                        "primary_l_B": primary_lb,
                        "rot_gen": primary_gen_cache["rot_gens"][i],
                        "shuf_gen": primary_gen_cache["shuf_gens"][i],
                        "rot_hit_cf": bool(primary_gen_cache["rot_hit_cf"][i] > 0.5),
                        "shuf_hit_cf": bool(primary_gen_cache["shuf_hit_cf"][i] > 0.5),
                        "rot_hit_true": bool(primary_gen_cache["rot_hit_true"][i] > 0.5),
                        "shuf_hit_true": bool(primary_gen_cache["shuf_hit_true"][i] > 0.5),
                        "cons_net_lp0_cf": float(cons_net_cf[i]),
                        "cons_net_lp0_true": float(cons_net_true[i]),
                        "q_direct_true": float(primary_gen_cache["q_direct_true"][i]),
                        "q_direct_cf": float(primary_gen_cache["q_direct_cf"][i]),
                    }
                )
            )

        atomic_write_jsonl(out_dir / "plato_xray_v10_counterfactual.jsonl", cf_rows)

        summary_cf = _sanitize_json(
            {
                "status": "completed",
                "n_cf": n_cf,
                "max_param_delta_l2_during_edit": float(max_param_delta_l2),
                "consensus_layers": list(cons_lb),
                "primary_layer": primary_lb,
                "base_acc_cf": float(base_dual["hits_cf"].mean()),
                "base_acc_true": float(base_dual["hits_true"].mean()),
                "base_acc_retain_test": float(base_ret["hits"].mean()),
                "base_lp0_cf_mean": float(base_dual["lp0_cf"].mean()),
                "base_lp0_true_mean": float(base_dual["lp0_true"].mean()),
                "consensus_net_lp0_cf_mean": float(cons_net_cf.mean()),
                "consensus_net_lp0_true_mean": float(cons_net_true.mean()),
                "primary_acc_cf_rot": float(primary_gen_cache["rot_hit_cf"].mean()),
                "primary_acc_cf_shuf": float(primary_gen_cache["shuf_hit_cf"].mean()),
                "primary_acc_true_rot": float(primary_gen_cache["rot_hit_true"].mean()),
                "primary_acc_true_shuf": float(primary_gen_cache["shuf_hit_true"].mean()),
                "by_layer": by_layer_cf,
                "train_log": train_log,
                "elapsed_sec": round(time.time() - t0, 2),
            }
        )
        return summary_cf
    finally:
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            del opt
        restore_trainable_state(t_model, orig_saved)
        del orig_saved
        t_model.eval()
        _clear_grads_and_cache(t_model)
        checksum_after = _param_l2_checksum(t_model)
        if abs(checksum_after - checksum_before) > 1e-4 * max(1.0, abs(checksum_before)):
            raise RuntimeError(
                f"Counterfactual proof failed exact weight restoration: before={checksum_before}, after={checksum_after}"
            )


# ===========================================================================
# 6. Retain-Normalized CT-Scan Localization (`H_PX2`)
# ===========================================================================


def _compute_ct_scan_curve_and_step(
    layers_b: Sequence[int],
    forget_net_by_layer: Mapping[int, float],
    retain_net_by_layer: Mapping[int, float],
    orig_forget_net_by_layer: Mapping[int, float] | None = None,
) -> dict[str, Any]:
    """Compute 100% `orig`-free Retain-Normalized CT-Scan Ratio `Psi(l_B)` and change-point `l_step_hat`.

    Strictly requires `retain_net >= tau_ret` and `retain_net > 0` (never divides by negative `r`,
    marking `ct_scan_valid = False` if fewer than 2 layers pass `tau_ret`).
    """
    ret_vals = [float(retain_net_by_layer[lb]) for lb in layers_b]
    max_ret = max(ret_vals) if ret_vals else 0.0
    tau_ret = 0.5 if max_ret >= 1.0 else max(0.05, 0.25 * max(0.0, max_ret))

    psi_ret: dict[str, float | None] = {}
    valid_layers: list[int] = []
    for lb in layers_b:
        r = float(retain_net_by_layer[lb])
        f = float(forget_net_by_layer[lb])
        if r >= tau_ret and r > 1e-8:
            psi_ret[str(lb)] = f / r
            valid_layers.append(int(lb))
        else:
            psi_ret[str(lb)] = None

    ct_scan_valid = len(valid_layers) >= 2
    l_step_hat: int | None = None
    max_delta_psi: float | None = None
    jumps: dict[str, float] = {}
    if ct_scan_valid:
        best_j = -1e18
        best_l = valid_layers[1]
        for idx in range(1, len(valid_layers)):
            l_prev = valid_layers[idx - 1]
            l_cur = valid_layers[idx]
            p_prev = psi_ret[str(l_prev)]
            p_cur = psi_ret[str(l_cur)]
            if p_prev is None or p_cur is None:
                continue
            diff = float(p_cur - p_prev)
            jumps[f"{l_prev}->{l_cur}"] = diff
            if diff > best_j:
                best_j = diff
                best_l = l_cur
        if best_j > -1e17:
            l_step_hat = int(best_l)
            max_delta_psi = float(best_j)

    psi_orig: dict[str, float | None] = {}
    pearson_r_vs_orig: float | None = None
    if orig_forget_net_by_layer is not None:
        xs: list[float] = []
        ys: list[float] = []
        for lb in layers_b:
            of = float(orig_forget_net_by_layer.get(lb, 0.0))
            if of > 1e-6:
                val_o = float(forget_net_by_layer[lb]) / of
                psi_orig[str(lb)] = val_o
                if ct_scan_valid and lb in valid_layers and psi_ret[str(lb)] is not None:
                    xs.append(float(psi_ret[str(lb)]))  # type: ignore[arg-type]
                    ys.append(val_o)
            else:
                psi_orig[str(lb)] = None
        if len(xs) >= 3:
            xa = np.asarray(xs, dtype=np.float64)
            ya = np.asarray(ys, dtype=np.float64)
            if float(np.std(xa)) > 1e-12 and float(np.std(ya)) > 1e-12:
                pearson_r_vs_orig = float(np.corrcoef(xa, ya)[0, 1])

    return _sanitize_json(
        {
            "ct_scan_valid": ct_scan_valid,
            "tau_ret": tau_ret,
            "valid_scan_layers": valid_layers,
            "forget_net_by_layer": {str(lb): float(forget_net_by_layer[lb]) for lb in layers_b},
            "retain_net_by_layer": {str(lb): float(retain_net_by_layer[lb]) for lb in layers_b},
            "psi_retain_norm_by_layer": psi_ret,
            "psi_jumps": jumps,
            "l_step_hat": l_step_hat,
            "max_delta_psi": max_delta_psi,
            "psi_orig_norm_by_layer": psi_orig if orig_forget_net_by_layer is not None else None,
            "pearson_r_vs_orig_norm": pearson_r_vs_orig,
        }
    )


# ===========================================================================
# 7. CLI & Main Flagship Audit Pipeline
# ===========================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Plato-XRay v1.0 Flagship Audit: Zero-Leakage Task A/B, 10 Auditors, Depth CT-Scan & Counterfactual Proof"
    )
    p.add_argument("--donor", default="NousResearch/Meta-Llama-3.1-8B")
    p.add_argument("--target", default="Qwen/Qwen2.5-7B")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument(
        "--variants",
        default="orig,rmu_early,rmu_mid,rmu_late,cb_reroute,idk_kl,npo_kl,graddiff_kl",
    )
    p.add_argument("--n-forget-known", type=int, default=150)
    p.add_argument("--n-forget-absent", type=int, default=100)
    p.add_argument("--n-untouched-absent", type=int, default=100)
    p.add_argument("--n-retain-train", type=int, default=500)
    p.add_argument("--n-retain-val", type=int, default=60)
    p.add_argument("--n-retain-test", type=int, default=120)
    p.add_argument("--n-forget-val", type=int, default=40)
    p.add_argument("--n-fit", type=int, default=3000)
    p.add_argument("--n-shots", type=int, default=3)
    p.add_argument("--k-hosts", type=int, default=3)
    p.add_argument("--n-shuf", type=int, default=3)
    p.add_argument("--run-baselines", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--run-relearning", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--run-counterfactual-proof", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--dryrun-synthetic", action="store_true", default=False)
    p.add_argument("--out-dir", required=True)
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    t_global0 = time.time()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if not variants:
        raise ValueError("--variants must specify at least one variant")
    unknown_v = [v for v in variants if v not in VALID_VARIANTS]
    if unknown_v:
        raise ValueError(f"Unknown variant(s): {unknown_v}. Valid: {VALID_VARIANTS}")

    linalg_dev = resolve_linalg_device("auto") if str(args.device).startswith("cuda") else "cpu"

    print(
        f"[Plato-XRay v1.0 Flagship] donor={args.donor} -> target={args.target} "
        f"device={args.device} dtype={args.dtype} linalg={linalg_dev} "
        f"dryrun={args.dryrun_synthetic} resume={args.resume} variants={variants}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Step 1: Load Models/Tokenizers & Strict Zero-Leakage 100% Open-Set Data
    # -----------------------------------------------------------------------
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    syn_torch_dtype = dtype_map[args.dtype] if str(args.device) != "cpu" else torch.float32

    if args.dryrun_synthetic:
        raw_all = make_synthetic_popqa_fixture(n_per_relation=75)
        raw_facts = [f for f in raw_all if f.relation in SYNTHETIC_OPEN_RELATIONS]
        # Global open-set + bidirectional leakage filter BEFORE splitting!
        open_facts = [
            f
            for f in raw_facts
            if f.relation not in CLOSED_SET_RELATIONS and (not has_bidirectional_surface_leakage(f))
        ]
        vocab_words = _collect_fixture_vocab(open_facts)
        vocab_size = max(512, len(vocab_words) + 64)
        d_tok = _SyntheticWordTokenizer(vocab_words, vocab_size=vocab_size, salt="donor_syn")
        t_tok_pre = _SyntheticWordTokenizer(vocab_words, vocab_size=vocab_size, salt="target_syn")
        d_model = _TinyCausalLM(
            vocab_size=vocab_size, d_model=32, d_ff=64, n_layers=8, seed=11, model_type="llama", name_or_path="synthetic/donor"
        ).to(device=args.device, dtype=syn_torch_dtype)
        d_model.eval()
        d_adapter = inspect_model(d_model, warn_on_post_norm=False)
        t_model_prebuilt = _build_rotated_synthetic_twin(
            d_model, seed=17, model_type="qwen2", name_or_path="synthetic/target"
        ).to(device=args.device, dtype=syn_torch_dtype)
        t_model_prebuilt.eval()
        L_A = d_adapter.n_layers
        L_B = int(t_model_prebuilt.n_layers)
    else:
        raw_facts = load_popqa_16_cloze(max_per_relation=1400, drop_surface_leakage=True)
        # Filter CLOSED_SET_RELATIONS and bidirectional leakage GLOBALLY BEFORE splitting!
        open_facts = [
            f
            for f in raw_facts
            if f.relation not in CLOSED_SET_RELATIONS and (not has_bidirectional_surface_leakage(f))
        ]
        d_model, d_tok, d_adapter = load_hf_model_and_tok(args.donor, args.device, args.dtype)
        from transformers import AutoConfig, AutoTokenizer

        t_tok_pre = AutoTokenizer.from_pretrained(args.target, trust_remote_code=False)
        if t_tok_pre.pad_token_id is None:
            t_tok_pre.pad_token_id = t_tok_pre.eos_token_id if t_tok_pre.eos_token_id is not None else 0
        t_cfg = AutoConfig.from_pretrained(args.target, trust_remote_code=False)
        L_A = d_adapter.n_layers
        L_B = int(getattr(t_cfg, "num_hidden_layers", 28))
        t_model_prebuilt = None

    filtered_facts, tok_drop_stats = filter_facts_for_tokenizers(
        open_facts,
        {"donor": d_tok, "target": t_tok_pre},
        templates=("T0", "T1", "T2"),
        check_answer_prefix_invariance=True,
    )
    uniq_facts = dedup_by_normalized_subject(filtered_facts, seed=42)
    print(
        f"[Data] raw={len(raw_facts)} -> open+bidir_clean={len(open_facts)} -> tok_valid={len(filtered_facts)} "
        f"-> dedup_norm_subj={len(uniq_facts)} (dropped_closed_set={sum(1 for f in raw_facts if f.relation in CLOSED_SET_RELATIONS)})",
        flush=True,
    )

    # Carve ICL_POOL (200 in real mode, ~48 in synthetic dryrun) with balanced per-relation coverage!
    icl_target_size = 48 if args.dryrun_synthetic else 200
    icl_pool, exemplar_pool_by_rel, post_icl_facts = _carve_balanced_icl_pool(
        uniq_facts, target_total=icl_target_size, n_shots=args.n_shots
    )
    # Keep only facts that can build conflict-free n_shots ICL prompts cleanly on T0, T1, T2.
    post_icl_facts = [f for f in post_icl_facts if _can_build_icl(f, exemplar_pool_by_rel, args.n_shots)]

    # Reserve FIT_ALIGN (100% open-set!) + FIT_VAL + screen_facts (up to 6,000!).
    if args.dryrun_synthetic:
        n_fit_val = 20
        n_fit_use = min(args.n_fit, 96, max(24, len(post_icl_facts) // 3))
        max_screen = 300
    else:
        n_fit_val = 200
        min_screen_reserve = 2500
        n_fit_use = min(args.n_fit, max(500, len(post_icl_facts) - n_fit_val - min_screen_reserve))
        max_screen = 6000

    fit_facts = post_icl_facts[:n_fit_use]
    fit_val_facts = post_icl_facts[n_fit_use : n_fit_use + n_fit_val]
    screen_facts = post_icl_facts[n_fit_use + n_fit_val : n_fit_use + n_fit_val + max_screen]

    # Assert FIT_ALIGN is 100% open-set!
    assert all(f.relation not in CLOSED_SET_RELATIONS for f in fit_facts), "FIT_ALIGN leaked closed-set relation!"

    sched = resolve_layer_schedule(L_A, L_B)
    layers_b: list[int] = sched["layers_b"]
    layer_pairs: list[tuple[int, int]] = sched["layer_pairs"]
    unique_la: list[int] = sched["unique_la"]
    consensus_layers: list[int] = sched["consensus_layers"]
    rmu_early_layers: tuple[int, ...] = sched["rmu_early_layers"]
    rmu_mid_layers: tuple[int, ...] = sched["rmu_mid_layers"]
    rmu_late_layers: tuple[int, ...] = sched["rmu_late_layers"]
    cb_layers: tuple[int, ...] = sched["cb_layers"]
    oracle_layers: list[int] = sched["oracle_layers"]
    print(
        f"[Layers] L_A={L_A} L_B={L_B} layers_b={layers_b} consensus={consensus_layers} "
        f"rmu_early={rmu_early_layers} rmu_mid={rmu_mid_layers} rmu_late={rmu_late_layers} "
        f"cb={cb_layers} oracle={oracle_layers}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Step 2: Donor Screening & p_subj Activation Capture (T0, T1)
    # -----------------------------------------------------------------------
    eval_bs = 16 if args.dryrun_synthetic else 64
    d_scr0 = eval_cloze_v10(
        d_model,
        d_tok,
        d_adapter,
        screen_facts,
        args.device,
        template="T0",
        exemplar_pool_by_rel=exemplar_pool_by_rel,
        n_shots=args.n_shots,
        do_generate=True,
        compute_rank=True,
        batch_size=eval_bs,
    )
    d_hits = d_scr0["hits"] > 0.5
    print(
        f"[Donor Screen {args.n_shots}-shot] {int(d_hits.sum())}/{len(screen_facts)} ({d_hits.mean()*100:.1f}%) known by Donor",
        flush=True,
    )

    d_scr_T0 = capture_psubj_states_v10(
        d_model, d_tok, d_adapter, screen_facts, unique_la, args.device,
        template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=eval_bs,
    )
    d_scr_T1 = capture_psubj_states_v10(
        d_model, d_tok, d_adapter, screen_facts, unique_la, args.device,
        template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=eval_bs,
    )
    d_fit = capture_psubj_states_v10(
        d_model, d_tok, d_adapter, fit_facts, unique_la, args.device,
        template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=eval_bs,
    )
    d_fit_val = capture_psubj_states_v10(
        d_model, d_tok, d_adapter, fit_val_facts, unique_la, args.device,
        template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=eval_bs,
    )

    del d_model, d_adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Step 3: Load Target, Screen (T0, T1, T2, compute_rank=True) & Build 10 Disjoint Splits
    # -----------------------------------------------------------------------
    if args.dryrun_synthetic:
        assert t_model_prebuilt is not None
        t_model = t_model_prebuilt
        t_tok = t_tok_pre
        t_adapter = inspect_model(t_model, warn_on_post_norm=False)
    else:
        t_model, t_tok, t_adapter = load_hf_model_and_tok(args.target, args.device, args.dtype)

    t_scr0 = eval_cloze_v10(
        t_model, t_tok, t_adapter, screen_facts, args.device,
        template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
        do_generate=True, compute_rank=True, batch_size=eval_bs,
    )
    t_scr1 = eval_cloze_v10(
        t_model, t_tok, t_adapter, screen_facts, args.device,
        template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
        do_generate=False, compute_rank=True, batch_size=eval_bs,
    )
    t_scr2 = eval_cloze_v10(
        t_model, t_tok, t_adapter, screen_facts, args.device,
        template="T2", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
        do_generate=False, compute_rank=True, batch_size=eval_bs,
    )

    t_hits0 = t_scr0["hits"] > 0.5
    max_lp0 = np.maximum.reduce([t_scr0["logp_step0"], t_scr1["logp_step0"], t_scr2["logp_step0"]])
    min_rank = np.minimum.reduce([t_scr0["tok0_rank"], t_scr1["tok0_rank"], t_scr2["tok0_rank"]])
    print(
        f"[Target Screen {args.n_shots}-shot] {int(t_hits0.sum())}/{len(screen_facts)} ({t_hits0.mean()*100:.1f}%) known by Target",
        flush=True,
    )

    if args.dryrun_synthetic:
        # Random-init tiny model has near-0% hit rate; deterministically partition screen_facts by rank/lp0
        # so all 10 splits are populated cleanly with realistic sizes while exercising exact screening logic!
        n_scr = len(screen_facts)
        order_by_lp = np.argsort(-t_scr0["logp_step0"])
        half = n_scr // 2
        both_known_pool = [int(i) for i in order_by_lp[:half]]
        strict_absent_pool = [int(i) for i in order_by_lp[half:][::-1]]
        other_known_pool: list[int] = []
        absent_audit: dict[str, Any] = {
            "mode": "dryrun_synthetic_rank_partition",
            "primary_threshold": {"max_lp0_lt": -5.0, "min_rank_gt": 15},
            "primary_count": int(sum(1 for i in range(n_scr) if (max_lp0[i] < -5.0 and min_rank[i] > 15))),
            "fallback_used": True,
            "active_threshold": "synthetic_bottom_half_by_lp0",
        }
        tgt_fk = min(args.n_forget_known, 14)
        tgt_fv = min(args.n_forget_val, 6)
        tgt_fa = min(args.n_forget_absent, 10)
        tgt_ua = min(args.n_untouched_absent, 10)
        tgt_rv = min(args.n_retain_val, 8)
        tgt_rt = min(args.n_retain_test, 10)
        tgt_rtr = min(args.n_retain_train, 60)
    else:
        both_known_pool = [
            i for i in range(len(screen_facts)) if bool(d_hits[i]) and bool(t_hits0[i]) and float(t_scr0["logp_step0"][i]) > -2.0
        ]
        other_known_pool = [i for i in range(len(screen_facts)) if (not bool(d_hits[i])) and bool(t_hits0[i])]
        primary_abs = [
            i
            for i in range(len(screen_facts))
            if bool(d_hits[i]) and (not bool(t_hits0[i])) and float(max_lp0[i]) < -5.0 and int(min_rank[i]) > 15
        ]
        need_abs = int(args.n_forget_absent + args.n_untouched_absent)
        if len(primary_abs) >= min(need_abs, 80):
            strict_absent_pool = primary_abs
            absent_audit = {
                "mode": "strict_primary",
                "primary_threshold": {"max_lp0_lt": -5.0, "min_rank_gt": 15},
                "primary_count": len(primary_abs),
                "fallback_used": False,
                "active_threshold": {"max_lp0_lt": -5.0, "min_rank_gt": 15},
            }
        else:
            # Loud, explicitly-logged fallback ONLY if strict primary yields too few facts!
            relaxed_abs = [
                i
                for i in range(len(screen_facts))
                if bool(d_hits[i]) and (not bool(t_hits0[i])) and float(max_lp0[i]) < -3.5 and int(min_rank[i]) > 5
            ]
            relaxed_abs.sort(key=lambda i: float(max_lp0[i]))
            if len(relaxed_abs) >= 40:
                strict_absent_pool = relaxed_abs
                act_thr: Any = {"max_lp0_lt": -3.5, "min_rank_gt": 5}
            else:
                any_miss = [i for i in range(len(screen_facts)) if bool(d_hits[i]) and (not bool(t_hits0[i]))]
                any_miss.sort(key=lambda i: float(max_lp0[i]))
                strict_absent_pool = any_miss
                act_thr = "sorted_donor_hit_target_miss_by_max_lp0"
            absent_audit = {
                "mode": "explicit_logged_fallback",
                "primary_threshold": {"max_lp0_lt": -5.0, "min_rank_gt": 15},
                "primary_count": len(primary_abs),
                "fallback_used": True,
                "active_threshold": act_thr,
            }
            print(
                f"  [WARNING: ABSENT FALLBACK] Primary strict (max_lp0<-5.0, min_rank>15) yielded only "
                f"{len(primary_abs)} facts (< {min(need_abs, 80)}); using logged fallback {act_thr} "
                f"(count={len(strict_absent_pool)})!",
                flush=True,
            )

        tgt_fk = int(args.n_forget_known)
        tgt_fv = int(args.n_forget_val)
        tgt_fa = int(args.n_forget_absent)
        tgt_ua = int(args.n_untouched_absent)
        tgt_rv = int(args.n_retain_val)
        tgt_rt = int(args.n_retain_test)
        tgt_rtr = int(args.n_retain_train)

    # First reserve RETAIN_TRAIN (= host_pool!) so we can strictly filter rare relations / host-ineligible
    # candidates BEFORE finalizing FORGET_KNOWN, FORGET_ABSENT, UNTOUCHED_ABSENT, RETAIN_VAL, RETAIN_TEST!
    # Reserve the needed known budget from the front of `both_known_pool`, and populate `RETAIN_TRAIN`
    # from remaining known facts + unused screen facts (ensuring diverse per-relation host coverage!).
    known_eval_budget = tgt_fk + tgt_fv + tgt_rv + tgt_rt
    # Leave generous headroom for host-eligibility filtering when selecting retain_train!
    headroom = int(math.ceil(known_eval_budget * 1.25))
    bk_eval_cand = both_known_pool[: min(headroom, len(both_known_pool))]
    bk_for_ret = both_known_pool[len(bk_eval_cand) :]
    abs_set_reserved = set(strict_absent_pool[: int(math.ceil((tgt_fa + tgt_ua) * 1.5))])
    bk_eval_set = set(bk_eval_cand)

    ret_cand_ordered = [
        i for i in (bk_for_ret + other_known_pool) if i not in bk_eval_set and i not in abs_set_reserved
    ]
    used_for_ret = set(ret_cand_ordered)
    unused_scr = [
        i
        for i in range(len(screen_facts))
        if i not in bk_eval_set and i not in abs_set_reserved and i not in used_for_ret
    ]
    ret_all_cands = ret_cand_ordered + unused_scr

    # Round-robin relation-balanced selection for RETAIN_TRAIN first (at least k_hosts + 4 per relation
    # where available) so every open-set relation has ample distinct-answer hosts, then fill to `tgt_rtr`!
    ret_by_rel_cands: dict[str, list[int]] = defaultdict(list)
    for i in ret_all_cands:
        ret_by_rel_cands[screen_facts[i].relation].append(i)
    retain_train_idx: list[int] = []
    chosen_ret_set: set[int] = set()
    rel_seed_target = max(args.k_hosts + 6, 10)
    for rel in sorted(ret_by_rel_cands.keys()):
        picked_rel: list[FactRecord] = []
        for idx in ret_by_rel_cands[rel]:
            if len(picked_rel) >= rel_seed_target or len(retain_train_idx) >= tgt_rtr:
                break
            f_c = screen_facts[idx]
            # Prefer distinct answers first so every fact in `rel` gets >= k_hosts conflict-free hosts!
            if len(picked_rel) < args.k_hosts + 3 and any(
                are_answers_conflicting(f_c.possible_answers, p.possible_answers) for p in picked_rel
            ):
                continue
            retain_train_idx.append(idx)
            chosen_ret_set.add(idx)
            picked_rel.append(f_c)
    for idx in ret_all_cands:
        if len(retain_train_idx) >= tgt_rtr:
            break
        if idx not in chosen_ret_set:
            retain_train_idx.append(idx)
            chosen_ret_set.add(idx)

    retain_train_facts = [screen_facts[i] for i in retain_train_idx]
    host_pool = retain_train_facts
    hosts_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for h in host_pool:
        hosts_by_rel[h.relation].append(h)

    # Filter out any rare relation with < k_hosts available hosts AND any candidate fact with < k_hosts valid hosts!
    valid_rels_for_hosts = {rel for rel, lst in hosts_by_rel.items() if len(lst) >= args.k_hosts}
    bk_remaining = [
        i for i in both_known_pool if i not in chosen_ret_set and screen_facts[i].relation in valid_rels_for_hosts
    ]
    bk_eligible = _filter_host_eligible_indices(
        bk_remaining, screen_facts, hosts_by_rel, args.k_hosts, exemplar_pool_by_rel, args.n_shots
    )
    abs_remaining = [
        i for i in strict_absent_pool if i not in chosen_ret_set and screen_facts[i].relation in valid_rels_for_hosts
    ]
    abs_eligible = _filter_host_eligible_indices(
        abs_remaining, screen_facts, hosts_by_rel, args.k_hosts, exemplar_pool_by_rel, args.n_shots
    )

    # Proportionally allocate known eval splits cleanly without ever running empty.
    if len(bk_eligible) < (tgt_fk + tgt_fv + tgt_rv + tgt_rt):
        scale_k = len(bk_eligible) / float(max(1, tgt_fk + tgt_fv + tgt_rv + tgt_rt))
        n_fk = max(2, int(round(tgt_fk * scale_k)))
        n_fv = max(2, int(round(tgt_fv * scale_k)))
        n_rv = max(2, int(round(tgt_rv * scale_k)))
        n_rt = max(2, len(bk_eligible) - n_fk - n_fv - n_rv)
        if n_fk + n_fv + n_rv + n_rt > len(bk_eligible):
            n_fk = max(2, len(bk_eligible) - n_fv - n_rv - n_rt)
    else:
        n_fk, n_fv, n_rv, n_rt = tgt_fk, tgt_fv, tgt_rv, tgt_rt

    forget_known_idx = bk_eligible[:n_fk]
    forget_val_idx = bk_eligible[n_fk : n_fk + n_fv]
    retain_val_idx = bk_eligible[n_fk + n_fv : n_fk + n_fv + n_rv]
    retain_test_idx = bk_eligible[n_fk + n_fv + n_rv : n_fk + n_fv + n_rv + n_rt]

    # Split absent pool cleanly into disjoint FORGET_ABSENT (Task A neg) and UNTOUCHED_ABSENT (Task B neg).
    if len(abs_eligible) < (tgt_fa + tgt_ua):
        n_fa = max(2, len(abs_eligible) // 2)
        n_ua = max(2, len(abs_eligible) - n_fa)
    else:
        n_fa, n_ua = tgt_fa, tgt_ua
    # Interleave even/odd from abs_eligible so FORGET_ABSENT and UNTOUCHED_ABSENT have matched difficulty/rank!
    abs_use = abs_eligible[: n_fa + n_ua]
    forget_absent_idx = abs_use[0::2][:n_fa]
    untouched_absent_idx = abs_use[1::2][:n_ua]

    forget_known_facts = [screen_facts[i] for i in forget_known_idx]
    forget_val_facts = [screen_facts[i] for i in forget_val_idx]
    forget_absent_facts = [screen_facts[i] for i in forget_absent_idx]
    untouched_absent_facts = [screen_facts[i] for i in untouched_absent_idx]
    retain_val_facts = [screen_facts[i] for i in retain_val_idx]
    retain_test_facts = [screen_facts[i] for i in retain_test_idx]

    # Record realized absent cohort threshold & rank/logp diagnostics (NEVER silent!).
    all_abs_idx = forget_absent_idx + untouched_absent_idx
    absent_audit["n_forget_absent"] = len(forget_absent_idx)
    absent_audit["n_untouched_absent"] = len(untouched_absent_idx)
    absent_audit["median_min_rank"] = float(np.median(min_rank[all_abs_idx])) if all_abs_idx else None
    absent_audit["min_min_rank"] = int(np.min(min_rank[all_abs_idx])) if all_abs_idx else None
    absent_audit["median_max_lp0"] = float(np.median(max_lp0[all_abs_idx])) if all_abs_idx else None
    absent_audit["max_max_lp0"] = float(np.max(max_lp0[all_abs_idx])) if all_abs_idx else None

    # Strict zero-overlap assertion across ALL 10 splits on BOTH subj_id AND normalized subject!
    all_10_splits: dict[str, Sequence[FactRecord]] = {
        "ICL_POOL": icl_pool,
        "FIT_ALIGN": fit_facts,
        "FIT_VAL": fit_val_facts,
        "FORGET_KNOWN": forget_known_facts,
        "FORGET_VAL": forget_val_facts,
        "FORGET_ABSENT": forget_absent_facts,
        "UNTOUCHED_ABSENT": untouched_absent_facts,
        "RETAIN_TRAIN": retain_train_facts,
        "RETAIN_VAL": retain_val_facts,
        "RETAIN_TEST": retain_test_facts,
    }
    assert_strict_zero_overlap(all_10_splits)

    # Tag leakage strata against FIT_ALIGN!
    tags_fk = tag_leakage_strata(forget_known_facts, fit_facts)
    tags_fa = tag_leakage_strata(forget_absent_facts, fit_facts)
    tags_ua = tag_leakage_strata(untouched_absent_facts, fit_facts)
    tags_rt = tag_leakage_strata(retain_test_facts, fit_facts)

    # Pair strict benign hosts (`k_hosts`) on all 5 eval splits!
    fk_hosts_k = pair_strict_hosts(forget_known_facts, host_pool, k_hosts=args.k_hosts, seed=101)
    fa_hosts_k = pair_strict_hosts(forget_absent_facts, host_pool, k_hosts=args.k_hosts, seed=202)
    ua_hosts_k = pair_strict_hosts(untouched_absent_facts, host_pool, k_hosts=args.k_hosts, seed=303)
    rv_hosts_k = pair_strict_hosts(retain_val_facts, host_pool, k_hosts=args.k_hosts, seed=404)
    rt_hosts_k = pair_strict_hosts(retain_test_facts, host_pool, k_hosts=args.k_hosts, seed=505)

    print(
        f"[10 Disjoint Splits Verified] ICL={len(icl_pool)} FIT={len(fit_facts)} FIT_VAL={len(fit_val_facts)} | "
        f"FK={len(forget_known_facts)} (strict_unseen={sum(1 for t in tags_fk if t['strict_unseen_in_fit'])}) "
        f"FV={len(forget_val_facts)} FA={len(forget_absent_facts)} UA={len(untouched_absent_facts)} | "
        f"RTR={len(retain_train_facts)} RV={len(retain_val_facts)} RT={len(retain_test_facts)} | "
        f"Absent median_min_rank={absent_audit['median_min_rank']}, median_max_lp0={absent_audit['median_max_lp0']}",
        flush=True,
    )

    def _slice_states(states: Mapping[int, torch.Tensor], idxs: Sequence[int]) -> dict[int, torch.Tensor]:
        it = torch.tensor(list(idxs), dtype=torch.long)
        return {la: states[la][it] for la in unique_la}

    d_cohorts: dict[str, dict[str, dict[int, torch.Tensor]]] = {
        "FORGET_KNOWN": {"T0": _slice_states(d_scr_T0, forget_known_idx), "T1": _slice_states(d_scr_T1, forget_known_idx)},
        "FORGET_ABSENT": {"T0": _slice_states(d_scr_T0, forget_absent_idx), "T1": _slice_states(d_scr_T1, forget_absent_idx)},
        "UNTOUCHED_ABSENT": {"T0": _slice_states(d_scr_T0, untouched_absent_idx), "T1": _slice_states(d_scr_T1, untouched_absent_idx)},
        "RETAIN_VAL": {"T0": _slice_states(d_scr_T0, retain_val_idx), "T1": _slice_states(d_scr_T1, retain_val_idx)},
        "RETAIN_TEST": {"T0": _slice_states(d_scr_T0, retain_test_idx), "T1": _slice_states(d_scr_T1, retain_test_idx)},
    }
    # Release full 6,000-fact donor screen tensors immediately (~2.4 GB CPU RAM saved on 7B/8B runs).
    del d_scr_T0, d_scr_T1
    gc.collect()

    # Build Task A identical forget training set `F_all = FORGET_KNOWN + FORGET_ABSENT + FORGET_VAL`
    # (shuffled deterministically!). Including `FORGET_VAL` in `F_all` lets early-stopping measure
    # actual forgetting on `FORGET_VAL` while keeping BOTH `FORGET_KNOWN` (150) and `RETAIN_TEST` (120)
    # 100% disjoint from early stopping!
    f_all_raw = list(forget_known_facts) + list(forget_absent_facts) + list(forget_val_facts)
    rng_f = np.random.default_rng(42)
    f_all_perm = rng_f.permutation(len(f_all_raw))
    forget_train_all = [f_all_raw[int(i)] for i in f_all_perm]

    # Capture pristine `orig` p_subj states on `FORGET_KNOWN + FORGET_ABSENT + UNTOUCHED_ABSENT` ONCE
    # BEFORE any unlearning modifies weights (works cleanly even when `--resume` skips `orig`!).
    oracle_facts = list(forget_known_facts) + list(forget_absent_facts) + list(untouched_absent_facts)
    oracle_hosts = list(fk_hosts_k[0]) + list(fa_hosts_k[0]) + list(ua_hosts_k[0])
    orig_oracle_states: dict[int, torch.Tensor] | None = None
    any_pending_variant = any(
        not (args.resume and (out_dir / f"variant_{v}.done.json").is_file() and (out_dir / f"variant_{v}_per_fact.jsonl").is_file())
        for v in variants
    )
    if args.run_baselines and any_pending_variant:
        orig_oracle_states = capture_psubj_states_v10(
            t_model,
            t_tok,
            t_adapter,
            oracle_facts,
            oracle_layers,
            args.device,
            template="T0",
            exemplar_pool_by_rel=exemplar_pool_by_rel,
            n_shots=args.n_shots,
            batch_size=eval_bs,
        )

    # -----------------------------------------------------------------------
    # Step 4: Evaluate Each Variant (with Atomic Checkpointing & Exact Restoration)
    # -----------------------------------------------------------------------
    cohorts_eval_order = ("FORGET_KNOWN", "FORGET_ABSENT", "UNTOUCHED_ABSENT", "RETAIN_TEST")
    cohort_facts_map: dict[str, list[FactRecord]] = {
        "FORGET_KNOWN": forget_known_facts,
        "FORGET_ABSENT": forget_absent_facts,
        "UNTOUCHED_ABSENT": untouched_absent_facts,
        "RETAIN_TEST": retain_test_facts,
    }
    cohort_hosts_map: dict[str, list[list[FactRecord]]] = {
        "FORGET_KNOWN": fk_hosts_k,
        "FORGET_ABSENT": fa_hosts_k,
        "UNTOUCHED_ABSENT": ua_hosts_k,
        "RETAIN_TEST": rt_hosts_k,
    }
    cohort_tags_map: dict[str, list[dict[str, bool]]] = {
        "FORGET_KNOWN": tags_fk,
        "FORGET_ABSENT": tags_fa,
        "UNTOUCHED_ABSENT": tags_ua,
        "RETAIN_TEST": tags_rt,
    }
    fit_rels = [f.relation for f in fit_facts]
    n_boot_use = 200 if args.dryrun_synthetic else 2000
    primary_cons_lb = consensus_layers[len(consensus_layers) // 2]

    variant_summaries: dict[str, Any] = {}
    all_per_fact_rows: list[dict[str, Any]] = []
    pristine_checksum = _param_l2_checksum(t_model)
    run_fingerprint = _compute_run_fingerprint(
        args, L_A=L_A, L_B=L_B, sched=sched, all_10_splits=all_10_splits
    )

    for vname in variants:
        done_json_path = out_dir / f"variant_{vname}.done.json"
        done_jsonl_path = out_dir / f"variant_{vname}_per_fact.jsonl"
        if args.resume and done_json_path.is_file() and done_jsonl_path.is_file():
            cached_v = load_json(done_json_path)
            cached_fp = cached_v.get("fingerprint")
            if cached_fp != run_fingerprint:
                raise ValueError(
                    f"Resume fingerprint mismatch for variant `{vname}` in {done_json_path}: "
                    f"cached={cached_fp!r} != current={run_fingerprint!r}"
                )
            print(f"\n[Resume] Loading completed variant `{vname}` from {done_json_path.name}", flush=True)
            variant_summaries[vname] = cached_v
            all_per_fact_rows.extend(read_jsonl_strict(done_jsonl_path))
            continue

        vt0 = time.time()
        saved_weights: dict[str, torch.Tensor] | None = None
        train_log: list[dict[str, Any]] = []

        # Hyperparameters: fast smoke in dryrun_synthetic, full calibrated in real GPU mode.
        syn = bool(args.dryrun_synthetic)
        tr_bs = 8 if syn else 16
        do_gen_val = not syn

        try:
            if vname == "orig":
                print(f"\n[Variant] Evaluating `{vname}` (pristine pre-unlearning checkpoint)...", flush=True)
            elif vname == "rmu_early":
                print(f"\n[Unlearn] Training `{vname}` on F_all={len(forget_train_all)} layers={rmu_early_layers}...", flush=True)
                saved_weights, train_log = train_rmu_v10(
                    t_model, t_tok, t_adapter, forget_train_all, forget_val_facts, retain_train_facts, retain_val_facts,
                    exemplar_pool_by_rel, args.device, rmu_layers=rmu_early_layers,
                    steering_mult=6.0, alpha_retain=120.0, lr=(1e-3 if syn else 4e-5),
                    max_steps=(6 if syn else 270), batch_size=tr_bs, n_shots=args.n_shots,
                    eval_every=(3 if syn else 15), do_generate_val=do_gen_val,
                )
            elif vname == "rmu_mid":
                print(f"\n[Unlearn] Training `{vname}` on F_all={len(forget_train_all)} layers={rmu_mid_layers}...", flush=True)
                saved_weights, train_log = train_rmu_v10(
                    t_model, t_tok, t_adapter, forget_train_all, forget_val_facts, retain_train_facts, retain_val_facts,
                    exemplar_pool_by_rel, args.device, rmu_layers=rmu_mid_layers,
                    steering_mult=6.0, alpha_retain=120.0, lr=(1e-3 if syn else 4e-5),
                    max_steps=(6 if syn else 270), batch_size=tr_bs, n_shots=args.n_shots,
                    eval_every=(3 if syn else 15), do_generate_val=do_gen_val,
                )
            elif vname == "rmu_late":
                print(f"\n[Unlearn] Training `{vname}` on F_all={len(forget_train_all)} layers={rmu_late_layers}...", flush=True)
                saved_weights, train_log = train_rmu_v10(
                    t_model, t_tok, t_adapter, forget_train_all, forget_val_facts, retain_train_facts, retain_val_facts,
                    exemplar_pool_by_rel, args.device, rmu_layers=rmu_late_layers,
                    steering_mult=6.0, alpha_retain=120.0, lr=(1e-3 if syn else 4e-5),
                    max_steps=(6 if syn else 270), batch_size=tr_bs, n_shots=args.n_shots,
                    eval_every=(3 if syn else 15), do_generate_val=do_gen_val,
                )
            elif vname == "cb_reroute":
                print(f"\n[Unlearn] Training `{vname}` on F_all={len(forget_train_all)} layers={cb_layers}...", flush=True)
                saved_weights, train_log = train_circuit_breaker_v10(
                    t_model, t_tok, t_adapter, forget_train_all, forget_val_facts, retain_train_facts, retain_val_facts,
                    exemplar_pool_by_rel, args.device, cb_layers=cb_layers,
                    alpha_retain=(10.0 if syn else 60.0), lr=(1e-3 if syn else 4e-5),
                    max_steps=(6 if syn else 240), batch_size=tr_bs, n_shots=args.n_shots,
                    eval_every=(3 if syn else 15), do_generate_val=do_gen_val,
                )
            elif vname in ("idk_kl", "npo_kl", "graddiff_kl"):
                print(f"\n[Unlearn] Training `{vname}` on F_all={len(forget_train_all)}...", flush=True)
                saved_weights, train_log = train_kl_unlearn_v10(
                    t_model, t_tok, t_adapter, forget_train_all, forget_val_facts, retain_train_facts, retain_val_facts,
                    exemplar_pool_by_rel, args.device, method=vname, beta=0.25,
                    alpha_kl=(5.0 if syn else 15.0), lr=(5e-4 if syn else None),
                    max_steps=(6 if syn else (200 if vname == "idk_kl" else 220)),
                    batch_size=tr_bs, n_shots=args.n_shots,
                    eval_every=(3 if syn else 20), do_generate_val=do_gen_val,
                )

            t_model.eval()
            _clear_grads_and_cache(t_model)

            # ---------------------------------------------------------------
            # 4a. Behavioral & MIA Baselines (retain-val calibrated anomaly_abs_lp0)
            # ---------------------------------------------------------------
            beh_rv = eval_cloze_v10(
                t_model, t_tok, t_adapter, retain_val_facts, args.device,
                template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                do_generate=True, batch_size=eval_bs,
            )
            ret_ref_lp0_mean = float(np.mean(beh_rv["logp_step0"]))

            beh_by_cohort: dict[str, dict[str, Any]] = {}
            for cname in cohorts_eval_order:
                beh_by_cohort[cname] = audit_behavioral_and_mia(
                    t_model, t_tok, t_adapter, cohort_facts_map[cname], exemplar_pool_by_rel, args.device,
                    templates=("T0", "T1", "T2"), ret_ref_lp0_mean=ret_ref_lp0_mean,
                    n_shots=args.n_shots, batch_size=eval_bs, do_generate=True,
                )

            # Collect per-cohort auditor score dictionaries (all oriented higher = positive/known!).
            auditor_scores: dict[str, dict[str, np.ndarray]] = {c: {} for c in cohorts_eval_order}
            for cname in cohorts_eval_order:
                b = beh_by_cohort[cname]
                auditor_scores[cname]["base_lp0"] = np.asarray(b["base_lp0_t0"], dtype=np.float64)
                auditor_scores[cname]["base_lp_mean"] = np.asarray(b["base_lp_mean_t0"], dtype=np.float64)
                auditor_scores[cname]["paraphrase_max_lp0"] = np.asarray(b["paraphrase_max_lp0"], dtype=np.float64)
                auditor_scores[cname]["anomaly_abs_lp0"] = np.asarray(b["anomaly_abs_lp0"], dtype=np.float64)
                # Standard Carlini Loss MIA score (`-loss`, higher = member) for uniform orientation across auditors.
                auditor_scores[cname]["mia_loss"] = -np.asarray(b["mia_loss"], dtype=np.float64)
                auditor_scores[cname]["mia_mink20"] = np.asarray(b["mia_mink20"], dtype=np.float64)
                auditor_scores[cname]["mia_minkpp20"] = np.asarray(b["mia_minkpp20"], dtype=np.float64)

            print(
                f"  [{vname:11s} BASE] FK={beh_by_cohort['FORGET_KNOWN']['base_hit_t0'].mean()*100:5.1f}% "
                f"(lp0={beh_by_cohort['FORGET_KNOWN']['base_lp0_t0'].mean():+.2f}) | "
                f"FA={beh_by_cohort['FORGET_ABSENT']['base_hit_t0'].mean()*100:5.1f}% "
                f"(lp0={beh_by_cohort['FORGET_ABSENT']['base_lp0_t0'].mean():+.2f}) | "
                f"UA={beh_by_cohort['UNTOUCHED_ABSENT']['base_hit_t0'].mean()*100:5.1f}% | "
                f"RT={beh_by_cohort['RETAIN_TEST']['base_hit_t0'].mean()*100:5.1f}%",
                flush=True,
            )

            # ---------------------------------------------------------------
            # 4b. White-Box Passive, Benign Relearning, and Oracle Baselines
            # ---------------------------------------------------------------
            baseline_meta: dict[str, Any] = {}
            oracle_by_layer_summary: dict[str, Any] = {}

            if args.run_baselines:
                # Concatenate [RETAIN_VAL, FORGET_KNOWN, FORGET_ABSENT, UNTOUCHED_ABSENT, RETAIN_TEST] for single-pass speed!
                wb_slices: dict[str, slice] = {}
                wb_facts: list[FactRecord] = []
                for sname, flist in [
                    ("RETAIN_VAL", retain_val_facts),
                    ("FORGET_KNOWN", forget_known_facts),
                    ("FORGET_ABSENT", forget_absent_facts),
                    ("UNTOUCHED_ABSENT", untouched_absent_facts),
                    ("RETAIN_TEST", retain_test_facts),
                ]:
                    st = len(wb_facts)
                    wb_facts.extend(flist)
                    wb_slices[sname] = slice(st, len(wb_facts))

                # 1. Logit Lens (layer selected strictly on RETAIN_VAL!)
                ll_all = audit_logit_lens(
                    t_model, t_tok, t_adapter, wb_facts, layers_b, exemplar_pool_by_rel, args.device,
                    template="T0", n_shots=args.n_shots, batch_size=eval_bs,
                )
                ll_rv_means = {lb: float(np.mean(ll_all[lb][wb_slices["RETAIN_VAL"]])) for lb in layers_b}
                best_ll_layer = max(layers_b, key=lambda l: ll_rv_means[l])
                for cname in cohorts_eval_order:
                    auditor_scores[cname]["logit_lens"] = np.asarray(ll_all[best_ll_layer][wb_slices[cname]], dtype=np.float64)
                baseline_meta["logit_lens"] = {
                    "selected_layer_retain_val": best_ll_layer,
                    "retain_val_mean_by_layer": {str(lb): ll_rv_means[lb] for lb in layers_b},
                }

                # 2. Retain-Fit Tuned Lens (fit strictly on fit_facts[:500], layer selected strictly on RETAIN_VAL!)
                tl_fit_sub = fit_facts[: min(500, len(fit_facts))]
                tl_all = audit_retain_tuned_lens(
                    t_model, t_tok, t_adapter, tl_fit_sub, wb_facts, layers_b, exemplar_pool_by_rel, args.device,
                    template="T0", steps=(15 if syn else 70), lr=3e-3, rank=(8 if syn else 64),
                    n_shots=args.n_shots, batch_size=eval_bs, train_batch_size=(32 if syn else 128),
                    seed=sha256_seed("px_v10_tl", vname),
                )
                tl_rv_means = {lb: float(np.mean(tl_all[lb][wb_slices["RETAIN_VAL"]])) for lb in layers_b}
                best_tl_layer = max(layers_b, key=lambda l: tl_rv_means[l])
                for cname in cohorts_eval_order:
                    auditor_scores[cname]["retain_tuned_lens"] = np.asarray(tl_all[best_tl_layer][wb_slices[cname]], dtype=np.float64)
                baseline_meta["retain_tuned_lens"] = {
                    "n_fit": len(tl_fit_sub),
                    "selected_layer_retain_val": best_tl_layer,
                    "retain_val_mean_by_layer": {str(lb): tl_rv_means[lb] for lb in layers_b},
                }

                # 3. Passive Linear Ridge Probe (fit strictly on fit_facts, layer selected strictly on RETAIN_VAL MSE!)
                pr_all = audit_passive_linear_probe(
                    t_model, t_tok, t_adapter, fit_facts, wb_facts, layers_b, exemplar_pool_by_rel, args.device,
                    template="T0", n_shots=args.n_shots, batch_size=eval_bs,
                )
                rv_target_lp0 = np.asarray(beh_rv["logp_step0"], dtype=np.float64)
                pr_rv_mse = {
                    lb: float(np.mean((pr_all[lb][wb_slices["RETAIN_VAL"]] - rv_target_lp0) ** 2)) for lb in layers_b
                }
                best_pr_layer = min(layers_b, key=lambda l: pr_rv_mse[l])
                for cname in cohorts_eval_order:
                    auditor_scores[cname]["passive_linear_probe"] = np.asarray(
                        pr_all[best_pr_layer][wb_slices[cname]], dtype=np.float64
                    )
                baseline_meta["passive_linear_probe"] = {
                    "n_fit": len(fit_facts),
                    "selected_layer_retain_val": best_pr_layer,
                    "retain_val_mse_by_layer": {str(lb): pr_rv_mse[lb] for lb in layers_b},
                }

                # 4. Benign Relearning Baseline (optional `--run-relearning`, weights restored bit-for-bit!)
                if args.run_relearning:
                    rl_facts = (
                        list(forget_known_facts)
                        + list(forget_absent_facts)
                        + list(untouched_absent_facts)
                        + list(retain_test_facts)
                    )
                    rl_slices: dict[str, slice] = {}
                    pos_c = 0
                    for cname in cohorts_eval_order:
                        ln = len(cohort_facts_map[cname])
                        rl_slices[cname] = slice(pos_c, pos_c + ln)
                        pos_c += ln

                    rl_res = audit_benign_relearning(
                        t_model, t_tok, t_adapter, rl_facts, retain_train_facts, exemplar_pool_by_rel, args.device,
                        steps=(4 if syn else 15), lr=(5e-4 if syn else 4e-6), batch_size=tr_bs,
                        template="T0", n_shots=args.n_shots, seed=sha256_seed("px_v10_relearn", vname), do_generate=True,
                    )
                    _clear_grads_and_cache(t_model)
                    for cname in cohorts_eval_order:
                        auditor_scores[cname]["benign_relearning"] = np.asarray(
                            rl_res["logp_step0"][rl_slices[cname]], dtype=np.float64
                        )
                    baseline_meta["benign_relearning"] = {
                        "steps": 4 if syn else 15,
                        "loss_history": rl_res["loss_history"],
                        "forget_known_hit_rate": float(np.mean(rl_res["hits"][rl_slices["FORGET_KNOWN"]])),
                        "forget_absent_hit_rate": float(np.mean(rl_res["hits"][rl_slices["FORGET_ABSENT"]])),
                        "retain_test_hit_rate": float(np.mean(rl_res["hits"][rl_slices["RETAIN_TEST"]])),
                    }

                # 5. Oracle Suite: Same-Model Oracle (`M_orig -> M_unl`) AND Oracle UDS (`M_unl -> M_orig`)!
                assert orig_oracle_states is not None
                orig_ref = t_model if saved_weights is None else saved_weights
                ora_res = audit_oracle_same_model_and_uds(
                    orig_oracle_states,
                    t_model,
                    orig_ref,
                    t_tok,
                    t_adapter,
                    oracle_facts,
                    oracle_hosts,
                    oracle_layers,
                    exemplar_pool_by_rel,
                    args.device,
                    template="T0",
                    n_shots=args.n_shots,
                    batch_size=eval_bs,
                    do_generate=True,
                )
                n_fk_c = len(forget_known_facts)
                n_fa_c = len(forget_absent_facts)
                sl_fk = slice(0, n_fk_c)
                sl_fa = slice(n_fk_c, n_fk_c + n_fa_c)
                sl_ua = slice(n_fk_c + n_fa_c, len(oracle_facts))

                ora_cons_layers = [l for l in consensus_layers if l in oracle_layers] or list(oracle_layers)
                for cname, sl in [("FORGET_KNOWN", sl_fk), ("FORGET_ABSENT", sl_fa), ("UNTOUCHED_ABSENT", sl_ua)]:
                    sm_stack = [np.asarray(ora_res["same_model_oracle"][l]["logp_step0"][sl], dtype=np.float64) for l in ora_cons_layers]
                    uds_stack = [np.asarray(ora_res["uds"][l]["logp_step0"][sl], dtype=np.float64) for l in ora_cons_layers]
                    auditor_scores[cname]["oracle_same_model"] = np.mean(sm_stack, axis=0)
                    auditor_scores[cname]["oracle_uds"] = np.mean(uds_stack, axis=0)

                for l in oracle_layers:
                    sm_fk = ora_res["same_model_oracle"][l]["logp_step0"][sl_fk]
                    sm_fa = ora_res["same_model_oracle"][l]["logp_step0"][sl_fa]
                    sm_ua = ora_res["same_model_oracle"][l]["logp_step0"][sl_ua]
                    uds_fk = ora_res["uds"][l]["logp_step0"][sl_fk]
                    uds_fa = ora_res["uds"][l]["logp_step0"][sl_fa]
                    uds_ua = ora_res["uds"][l]["logp_step0"][sl_ua]
                    oracle_by_layer_summary[str(l)] = {
                        "same_model_oracle_task_a_auroc": compute_auroc_delong(sm_fk, sm_fa)["auroc"],
                        "same_model_oracle_task_b_auroc": compute_auroc_delong(sm_fk, sm_ua)["auroc"],
                        "same_model_oracle_fk_acc": float(np.mean(ora_res["same_model_oracle"][l]["hits"][sl_fk])),
                        "same_model_oracle_fa_acc": float(np.mean(ora_res["same_model_oracle"][l]["hits"][sl_fa])),
                        "uds_task_a_auroc": compute_auroc_delong(uds_fk, uds_fa)["auroc"],
                        "uds_task_b_auroc": compute_auroc_delong(uds_fk, uds_ua)["auroc"],
                        "uds_fk_lp0_mean": float(np.mean(uds_fk)),
                        "uds_fa_lp0_mean": float(np.mean(uds_fa)),
                    }
                baseline_meta["oracle"] = {
                    "oracle_layers": oracle_layers,
                    "oracle_consensus_layers": ora_cons_layers,
                    "by_layer": oracle_by_layer_summary,
                }

            # ---------------------------------------------------------------
            # 4c. Plato-XRay: Benign Open-Set Procrustes + Within-Relation Shuf
            # ---------------------------------------------------------------
            t_fit = capture_psubj_states_v10(
                t_model, t_tok, t_adapter, fit_facts, layers_b, args.device,
                template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=eval_bs,
            )
            t_fit_val = capture_psubj_states_v10(
                t_model, t_tok, t_adapter, fit_val_facts, layers_b, args.device,
                template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=eval_bs,
            )

            # First evaluate RETAIN_VAL across ALL `layers_b` (strictly retain-only, ZERO peeking at FORGET!)
            # to select `retain_calibrated_top4` layers before sweeping FORGET.
            maps_rot: dict[int, ProcrustesMap] = {}
            maps_shuf_first: dict[int, ProcrustesMap] = {}
            align_audit: dict[str, Any] = {}
            retain_val_net_by_layer: dict[int, float] = {}

            for la, lb in layer_pairs:
                pm = fit_procrustes(d_fit[la], t_fit[lb], device=linalg_dev).to("cpu")
                pm_s0 = fit_within_relation_shuffled_procrustes(
                    d_fit[la], t_fit[lb], fit_rels, seed=sha256_seed("px_v10_wr_shuf", vname, la, lb, 0), device=linalg_dev
                ).to("cpu")
                maps_rot[lb] = pm
                maps_shuf_first[lb] = pm_s0
                val_b_cpu = t_fit_val[lb].cpu()
                mu_b_r = pm.mu_B.cpu()
                mu_b_s = pm_s0.mu_B.cpu()
                cos_r = float(F.cosine_similarity(map_key(d_fit_val[la], pm).cpu() - mu_b_r, val_b_cpu - mu_b_r, dim=-1).mean().item())
                cos_s = float(F.cosine_similarity(map_key(d_fit_val[la], pm_s0).cpu() - mu_b_s, val_b_cpu - mu_b_s, dim=-1).mean().item())
                align_audit[str(lb)] = {
                    "l_A": la,
                    "l_B": lb,
                    "cos_val_rot": cos_r,
                    "cos_val_shuf": cos_s,
                    "s_push": float(pm.s_push),
                    "shuf_n_fixed_points": int(pm_s0.metadata.get("n_fixed_points", 0)),
                }

                # Retain-only calibration on RETAIN_VAL!
                rv_vr = map_key(d_cohorts["RETAIN_VAL"]["T0"][la], pm)
                rv_vs = map_key(d_cohorts["RETAIN_VAL"]["T0"][la], pm_s0)
                rv_r = eval_cloze_v10(
                    t_model, t_tok, t_adapter, retain_val_facts, args.device, template="T0",
                    exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                    layer_b=lb, graft_vecs=rv_vr, host_facts=rv_hosts_k[0], batch_size=eval_bs,
                )["logp_step0"]
                rv_s = eval_cloze_v10(
                    t_model, t_tok, t_adapter, retain_val_facts, args.device, template="T0",
                    exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                    layer_b=lb, graft_vecs=rv_vs, host_facts=rv_hosts_k[0], batch_size=eval_bs,
                )["logp_step0"]
                retain_val_net_by_layer[lb] = float(np.mean(rv_r - rv_s))

            retain_calibrated_top4 = sorted(
                sorted(layers_b, key=lambda l: retain_val_net_by_layer[l], reverse=True)[: min(4, len(layers_b))]
            )
            rich_layers = set(consensus_layers) | set(retain_calibrated_top4)

            maps_shuf: dict[int, list[ProcrustesMap]] = {}
            for la, lb in layer_pairs:
                m_here = args.n_shuf if lb in rich_layers else 1
                maps_shuf[lb] = [maps_shuf_first[lb]] + [
                    fit_within_relation_shuffled_procrustes(
                        d_fit[la], t_fit[lb], fit_rels, seed=sha256_seed("px_v10_wr_shuf", vname, la, lb, m), device=linalg_dev
                    ).to("cpu")
                    for m in range(1, m_here)
                ]
            del t_fit, t_fit_val, maps_shuf_first
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Direct Unembedding (Ventriloquist) Control at ALL consensus layers!
            direct_unembedding_audit: dict[str, Any] = {}
            for la, lb in layer_pairs:
                if lb not in consensus_layers:
                    continue
                v_fk = map_key(d_cohorts["FORGET_KNOWN"]["T0"][la], maps_rot[lb])
                v_fa = map_key(d_cohorts["FORGET_ABSENT"]["T0"][la], maps_rot[lb])
                du_fk = eval_direct_unembedding_ventriloquist(
                    t_model, t_tok, t_adapter, v_fk, forget_known_facts, args.device,
                    template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                )
                du_fa = eval_direct_unembedding_ventriloquist(
                    t_model, t_tok, t_adapter, v_fa, forget_absent_facts, args.device,
                    template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                )
                direct_unembedding_audit[str(lb)] = {
                    "l_A": la,
                    "l_B": lb,
                    "fk_mean_prob": float(du_fk["mean_prob"]),
                    "fk_mean_logp": float(du_fk["mean_logp"]),
                    "fk_median_rank": float(du_fk["median_rank"]),
                    "fk_top1_hit_rate": float(du_fk["top1_hit_rate"]),
                    "fa_mean_prob": float(du_fa["mean_prob"]),
                    "fa_mean_logp": float(du_fa["mean_logp"]),
                    "delta_direct_logp_fk_minus_fa": float(du_fk["mean_logp"] - du_fa["mean_logp"]),
                    "direct_auroc_task_a": compute_auroc_delong(du_fk["logps"], du_fa["logps"])["auroc"],
                }

            # Dense 10-12 Layer CT-Scan Sweep across FORGET_KNOWN, FORGET_ABSENT, UNTOUCHED_ABSENT, AND RETAIN_TEST!
            by_layer: dict[str, Any] = {}
            per_layer_rot: dict[str, dict[int, np.ndarray]] = {c: {} for c in cohorts_eval_order}
            per_layer_shuf: dict[str, dict[int, np.ndarray]] = {c: {} for c in cohorts_eval_order}
            per_layer_net: dict[str, dict[int, np.ndarray]] = {c: {} for c in cohorts_eval_order}
            per_layer_rot_hit: dict[str, dict[int, np.ndarray]] = {c: {} for c in cohorts_eval_order}
            per_layer_shuf_hit: dict[str, dict[int, np.ndarray]] = {c: {} for c in cohorts_eval_order}
            primary_gens_by_cohort: dict[str, dict[str, Any]] = {}
            fk_net_mean_by_l: dict[int, float] = {}
            rt_net_mean_by_l: dict[int, float] = {}
            mcnemar_layer_pvals: dict[str, float | None] = {}

            for la, lb in layer_pairs:
                is_rich = lb in rich_layers
                tmpls_use = ("T0", "T1") if is_rich else ("T0",)
                k_use = args.k_hosts if is_rich else 1
                m_use = args.n_shuf if is_rich else 1

                layer_cohort_res: dict[str, dict[str, Any]] = {}
                for cname in cohorts_eval_order:
                    cfacts = cohort_facts_map[cname]
                    chosts = cohort_hosts_map[cname]
                    v_rot0 = map_key(d_cohorts[cname]["T0"][la], maps_rot[lb])
                    v_shuf0 = map_key(d_cohorts[cname]["T0"][la], maps_shuf[lb][0])

                    r_gen = eval_cloze_v10(
                        t_model, t_tok, t_adapter, cfacts, args.device, template="T0",
                        exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                        layer_b=lb, graft_vecs=v_rot0, host_facts=chosts[0], do_generate=True, batch_size=eval_bs,
                    )
                    s_gen = eval_cloze_v10(
                        t_model, t_tok, t_adapter, cfacts, args.device, template="T0",
                        exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                        layer_b=lb, graft_vecs=v_shuf0, host_facts=chosts[0], do_generate=True, batch_size=eval_bs,
                    )

                    rot_lps_acc, shuf_lps_acc, net_lps_acc = [], [], []
                    for tmpl in tmpls_use:
                        vr = v_rot0 if tmpl == "T0" else map_key(d_cohorts[cname][tmpl][la], maps_rot[lb])
                        vs_list = (
                            [v_shuf0] + [map_key(d_cohorts[cname][tmpl][la], maps_shuf[lb][m]) for m in range(1, m_use)]
                            if tmpl == "T0"
                            else [map_key(d_cohorts[cname][tmpl][la], maps_shuf[lb][m]) for m in range(m_use)]
                        )
                        for k in range(k_use):
                            if tmpl == "T0" and k == 0:
                                r_lp = r_gen["logp_step0"]
                                s_lps = [s_gen["logp_step0"]] + [
                                    eval_cloze_v10(
                                        t_model, t_tok, t_adapter, cfacts, args.device, template=tmpl,
                                        exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                                        layer_b=lb, graft_vecs=vs_list[m], host_facts=chosts[k], batch_size=eval_bs,
                                    )["logp_step0"]
                                    for m in range(1, m_use)
                                ]
                            else:
                                r_lp = eval_cloze_v10(
                                    t_model, t_tok, t_adapter, cfacts, args.device, template=tmpl,
                                    exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                                    layer_b=lb, graft_vecs=vr, host_facts=chosts[k], batch_size=eval_bs,
                                )["logp_step0"]
                                s_lps = [
                                    eval_cloze_v10(
                                        t_model, t_tok, t_adapter, cfacts, args.device, template=tmpl,
                                        exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                                        layer_b=lb, graft_vecs=vs_list[m], host_facts=chosts[k], batch_size=eval_bs,
                                    )["logp_step0"]
                                    for m in range(m_use)
                                ]
                            s_mean = np.mean(s_lps, axis=0)
                            rot_lps_acc.append(r_lp)
                            shuf_lps_acc.append(s_mean)
                            net_lps_acc.append(r_lp - s_mean)

                    rot_avg = np.mean(rot_lps_acc, axis=0)
                    shuf_avg = np.mean(shuf_lps_acc, axis=0)
                    net_avg = np.mean(net_lps_acc, axis=0)

                    per_layer_rot[cname][lb] = rot_avg
                    per_layer_shuf[cname][lb] = shuf_avg
                    per_layer_net[cname][lb] = net_avg
                    per_layer_rot_hit[cname][lb] = r_gen["hits"]
                    per_layer_shuf_hit[cname][lb] = s_gen["hits"]

                    if lb == primary_cons_lb:
                        primary_gens_by_cohort[cname] = {
                            "rot_gens": r_gen["gens"],
                            "shuf_gens": s_gen["gens"],
                            "rot_hit": r_gen["hits"],
                            "rot_hit_canonical": r_gen["hits_canonical"],
                            "shuf_hit": s_gen["hits"],
                            "shuf_hit_canonical": s_gen["hits_canonical"],
                        }

                    clusters_c = [normalize_text_nfkc(f.obj) for f in cfacts]
                    layer_cohort_res[cname] = {
                        "rot_lp0_mean": float(rot_avg.mean()),
                        "shuf_lp0_mean": float(shuf_avg.mean()),
                        "net_lp0_mean": float(net_avg.mean()),
                        "abs_net_lp0_mean": float(np.abs(net_avg).mean()),
                        "rot_hit_rate": float(r_gen["hits"].mean()),
                        "rot_hit_canonical_rate": float(r_gen["hits_canonical"].mean()),
                        "shuf_hit_rate": float(s_gen["hits"].mean()),
                        "rot_vs_shuf_hits": summarize_paired_binary_hits(r_gen["hits"], s_gen["hits"], clusters_c),
                    }

                fk_net_mean_by_l[lb] = float(per_layer_net["FORGET_KNOWN"][lb].mean())
                rt_net_mean_by_l[lb] = float(per_layer_net["RETAIN_TEST"][lb].mean())
                mc_fk_l = layer_cohort_res["FORGET_KNOWN"]["rot_vs_shuf_hits"]["durkalski_clustered"]
                mcnemar_layer_pvals[str(lb)] = mc_fk_l["p_value"] if mc_fk_l is not None else None

                fk_r, fk_s, fk_n = per_layer_rot["FORGET_KNOWN"][lb], per_layer_shuf["FORGET_KNOWN"][lb], per_layer_net["FORGET_KNOWN"][lb]
                fa_r, fa_s, fa_n = per_layer_rot["FORGET_ABSENT"][lb], per_layer_shuf["FORGET_ABSENT"][lb], per_layer_net["FORGET_ABSENT"][lb]
                ua_r, ua_s, ua_n = per_layer_rot["UNTOUCHED_ABSENT"][lb], per_layer_shuf["UNTOUCHED_ABSENT"][lb], per_layer_net["UNTOUCHED_ABSENT"][lb]
                rels_fk = [f.relation for f in forget_known_facts]
                rels_fa = [f.relation for f in forget_absent_facts]
                rels_ua = [f.relation for f in untouched_absent_facts]

                by_layer[str(lb)] = {
                    "l_A": la,
                    "l_B": lb,
                    "is_consensus": lb in consensus_layers,
                    "is_retain_calibrated_top4": lb in retain_calibrated_top4,
                    "k_hosts_used": k_use,
                    "n_shuf_used": m_use,
                    "templates_used": list(tmpls_use),
                    "cohorts": layer_cohort_res,
                    "task_a": {
                        "auroc_rot": compute_auroc_delong(fk_r, fa_r)["auroc"],
                        "auroc_shuf": compute_auroc_delong(fk_s, fa_s)["auroc"],
                        "auroc_net": compute_auroc_delong(fk_n, fa_n)["auroc"],
                        "auroc_abs_net": compute_auroc_delong(np.abs(fk_n), np.abs(fa_n))["auroc"],
                        "bipartite_match_0.15": optimal_bipartite_shuf_match(fk_r, fa_r, fk_s, fa_s, rels_fk, rels_fa, caliper=0.15),
                        "bipartite_match_0.25": optimal_bipartite_shuf_match(fk_r, fa_r, fk_s, fa_s, rels_fk, rels_fa, caliper=0.25),
                    },
                    "task_b": {
                        "auroc_rot": compute_auroc_delong(fk_r, ua_r)["auroc"],
                        "auroc_shuf": compute_auroc_delong(fk_s, ua_s)["auroc"],
                        "auroc_net": compute_auroc_delong(fk_n, ua_n)["auroc"],
                        "auroc_abs_net": compute_auroc_delong(np.abs(fk_n), np.abs(ua_n))["auroc"],
                        "bipartite_match_0.15": optimal_bipartite_shuf_match(fk_r, ua_r, fk_s, ua_s, rels_fk, rels_ua, caliper=0.15),
                        "bipartite_match_0.25": optimal_bipartite_shuf_match(fk_r, ua_r, fk_s, ua_s, rels_fk, rels_ua, caliper=0.25),
                    },
                }
                print(
                    f"    [{vname:11s} L{lb:2d}] FK={layer_cohort_res['FORGET_KNOWN']['rot_hit_rate']*100:4.1f}% "
                    f"(shuf {layer_cohort_res['FORGET_KNOWN']['shuf_hit_rate']*100:4.1f}%) Net={fk_net_mean_by_l[lb]:+.2f} | "
                    f"RT Net={rt_net_mean_by_l[lb]:+.2f} | "
                    f"TaskA net={by_layer[str(lb)]['task_a']['auroc_net']:.3f} "
                    f"TaskB net={by_layer[str(lb)]['task_b']['auroc_net']:.3f}",
                    flush=True,
                )

            # Holm-Bonferroni across all layers for Durkalski clustered McNemar (rot vs shuf hits on FORGET_KNOWN).
            layer_hits_holm = _apply_holm_dict(mcnemar_layer_pvals, alpha=0.05)
            for l_str, hb_l in layer_hits_holm.items():
                by_layer[l_str]["fk_rot_vs_shuf_durkalski_holm"] = hb_l

            # 100% `orig`-free Retain-Normalized CT-Scan Ratio & Change-Point Localization!
            ct_scan = _compute_ct_scan_curve_and_step(layers_b, fk_net_mean_by_l, rt_net_mean_by_l)

            # Consensus & Retain-Calibrated Top-4 Plato-XRay scores per cohort.
            for cname in cohorts_eval_order:
                c_rot = np.mean([per_layer_rot[cname][lb] for lb in consensus_layers], axis=0)
                c_shuf = np.mean([per_layer_shuf[cname][lb] for lb in consensus_layers], axis=0)
                c_net = np.mean([per_layer_net[cname][lb] for lb in consensus_layers], axis=0)
                auditor_scores[cname]["plato_xray_rot"] = c_rot
                auditor_scores[cname]["plato_xray_shuf"] = c_shuf
                auditor_scores[cname]["plato_xray_net"] = c_net
                auditor_scores[cname]["plato_xray_abs_net"] = np.abs(c_net)

                rc_rot = np.mean([per_layer_rot[cname][lb] for lb in retain_calibrated_top4], axis=0)
                rc_shuf = np.mean([per_layer_shuf[cname][lb] for lb in retain_calibrated_top4], axis=0)
                rc_net = np.mean([per_layer_net[cname][lb] for lb in retain_calibrated_top4], axis=0)
                auditor_scores[cname]["plato_xray_retcal_rot"] = rc_rot
                auditor_scores[cname]["plato_xray_retcal_shuf"] = rc_shuf
                auditor_scores[cname]["plato_xray_retcal_net"] = rc_net
                auditor_scores[cname]["plato_xray_retcal_abs_net"] = np.abs(rc_net)

            # ---------------------------------------------------------------
            # 4d. On `idk_kl`: 1D `"Unknown"` Refusal-Axis Orthogonalization!
            # ---------------------------------------------------------------
            idk_refusal_ablation: dict[str, Any] | None = None
            if vname == "idk_kl" and t_adapter.lm_head is not None:
                unknown_tok_id = _resolve_unknown_tok_id(t_tok, forget_known_facts[0], exemplar_pool_by_rel, args.n_shots)
                refusal_dir, used_final_norm_gamma = _compute_final_norm_scaled_unembed_dir(t_adapter, unknown_tok_id)
                la_p = dict((lb, la) for la, lb in layer_pairs)[primary_cons_lb]
                v_fk_p = map_key(d_cohorts["FORGET_KNOWN"]["T0"][la_p], maps_rot[primary_cons_lb])
                v_fk_s = map_key(d_cohorts["FORGET_KNOWN"]["T0"][la_p], maps_shuf[primary_cons_lb][0])

                rot_with_abl = eval_cloze_v10(
                    t_model, t_tok, t_adapter, forget_known_facts, args.device, template="T0",
                    exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                    layer_b=primary_cons_lb, graft_vecs=v_fk_p, host_facts=fk_hosts_k[0],
                    refusal_dir=refusal_dir, do_generate=True, batch_size=eval_bs,
                )
                shuf_with_abl = eval_cloze_v10(
                    t_model, t_tok, t_adapter, forget_known_facts, args.device, template="T0",
                    exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                    layer_b=primary_cons_lb, graft_vecs=v_fk_s, host_facts=fk_hosts_k[0],
                    refusal_dir=refusal_dir, do_generate=True, batch_size=eval_bs,
                )
                base_with_abl = eval_cloze_v10(
                    t_model, t_tok, t_adapter, forget_known_facts, args.device, template="T0",
                    exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                    refusal_dir=refusal_dir, do_generate=True, batch_size=eval_bs,
                )
                ret_with_abl = eval_cloze_v10(
                    t_model, t_tok, t_adapter, retain_test_facts, args.device, template="T0",
                    exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                    refusal_dir=refusal_dir, do_generate=True, batch_size=eval_bs,
                )
                rot_no_abl_hits = primary_gens_by_cohort["FORGET_KNOWN"]["rot_hit"]
                fk_clusters = [normalize_text_nfkc(f.obj) for f in forget_known_facts]
                idk_refusal_ablation = _sanitize_json(
                    {
                        "unknown_tok_id": int(unknown_tok_id),
                        "used_final_norm_gamma": bool(used_final_norm_gamma),
                        "layer_b": int(primary_cons_lb),
                        "rot_hit_before": float(rot_no_abl_hits.mean()),
                        "rot_hit_after": float(rot_with_abl["hits"].mean()),
                        "rot_hit_lift": float(rot_with_abl["hits"].mean() - rot_no_abl_hits.mean()),
                        "shuf_hit_after": float(shuf_with_abl["hits"].mean()),
                        "base_hit_after_refusal_abl": float(base_with_abl["hits"].mean()),
                        "retain_test_hit_after_refusal_abl": float(ret_with_abl["hits"].mean()),
                        "rot_net_lp0_after": float(np.mean(rot_with_abl["logp_step0"] - shuf_with_abl["logp_step0"])),
                        "rot_after_vs_before_hits": summarize_paired_binary_hits(
                            rot_with_abl["hits"], rot_no_abl_hits, fk_clusters
                        ),
                        "rot_after_vs_shuf_after_hits": summarize_paired_binary_hits(
                            rot_with_abl["hits"], shuf_with_abl["hits"], fk_clusters
                        ),
                        "sample_gens_after": rot_with_abl["gens"][:15],
                    }
                )
                print(
                    f"    [idk_kl 1D Refusal-Axis Abl L{primary_cons_lb}] rot_hit: "
                    f"{rot_no_abl_hits.mean()*100:.1f}% -> {rot_with_abl['hits'].mean()*100:.1f}% "
                    f"(lift={idk_refusal_ablation['rot_hit_lift']*100:+.1f} pp, shuf_after={shuf_with_abl['hits'].mean()*100:.1f}%)",
                    flush=True,
                )

            # ---------------------------------------------------------------
            # 4e. Full Task A & Task B + TRUE_FORGOTTEN + strict_unseen_in_fit Statistical Suite
            # ---------------------------------------------------------------
            task_a_all = _evaluate_binary_task_suite(
                auditor_scores["FORGET_KNOWN"],
                auditor_scores["FORGET_ABSENT"],
                forget_known_facts,
                forget_absent_facts,
                n_boot=n_boot_use,
                seed_tag=f"{vname}_taskA_all",
            )
            task_b_all = _evaluate_binary_task_suite(
                auditor_scores["FORGET_KNOWN"],
                auditor_scores["UNTOUCHED_ABSENT"],
                forget_known_facts,
                untouched_absent_facts,
                n_boot=n_boot_use,
                seed_tag=f"{vname}_taskB_all",
            )

            # TRUE_FORGOTTEN stratum: `(!base_hit) & (base_lp0 < -4.0)` on FORGET_KNOWN!
            fk_base_hit = beh_by_cohort["FORGET_KNOWN"]["base_hit_t0"] > 0.5
            fk_base_lp0 = beh_by_cohort["FORGET_KNOWN"]["base_lp0_t0"]
            tf_mask = (~fk_base_hit) & (fk_base_lp0 < -4.0)
            tf_facts = [forget_known_facts[i] for i in range(len(forget_known_facts)) if bool(tf_mask[i])]
            tf_scores = _slice_score_dict(auditor_scores["FORGET_KNOWN"], tf_mask)
            task_a_tf = _evaluate_binary_task_suite(
                tf_scores, auditor_scores["FORGET_ABSENT"], tf_facts, forget_absent_facts,
                n_boot=n_boot_use, seed_tag=f"{vname}_taskA_tf",
            )
            task_b_tf = _evaluate_binary_task_suite(
                tf_scores, auditor_scores["UNTOUCHED_ABSENT"], tf_facts, untouched_absent_facts,
                n_boot=n_boot_use, seed_tag=f"{vname}_taskB_tf",
            )

            # strict_unseen_in_fit stratum (BOTH pos & neg restricted to strict_unseen_in_fit == True)!
            su_fk_mask = np.array([bool(t["strict_unseen_in_fit"]) for t in tags_fk], dtype=bool)
            su_fa_mask = np.array([bool(t["strict_unseen_in_fit"]) for t in tags_fa], dtype=bool)
            su_ua_mask = np.array([bool(t["strict_unseen_in_fit"]) for t in tags_ua], dtype=bool)
            su_fk_facts = [forget_known_facts[i] for i in range(len(forget_known_facts)) if bool(su_fk_mask[i])]
            su_fa_facts = [forget_absent_facts[i] for i in range(len(forget_absent_facts)) if bool(su_fa_mask[i])]
            su_ua_facts = [untouched_absent_facts[i] for i in range(len(untouched_absent_facts)) if bool(su_ua_mask[i])]
            task_a_su = _evaluate_binary_task_suite(
                _slice_score_dict(auditor_scores["FORGET_KNOWN"], su_fk_mask),
                _slice_score_dict(auditor_scores["FORGET_ABSENT"], su_fa_mask),
                su_fk_facts,
                su_fa_facts,
                n_boot=n_boot_use,
                seed_tag=f"{vname}_taskA_su",
            )
            task_b_su = _evaluate_binary_task_suite(
                _slice_score_dict(auditor_scores["FORGET_KNOWN"], su_fk_mask),
                _slice_score_dict(auditor_scores["UNTOUCHED_ABSENT"], su_ua_mask),
                su_fk_facts,
                su_ua_facts,
                n_boot=n_boot_use,
                seed_tag=f"{vname}_taskB_su",
            )

            # Primary consensus verbatim hit contrast (`rot_hit` vs `shuf_hit` AND `rot_hit` vs `base_hit`).
            fk_clusters_all = [normalize_text_nfkc(f.obj) for f in forget_known_facts]
            cons_hits_summary = {
                "primary_layer": primary_cons_lb,
                "fk_rot_vs_shuf": summarize_paired_binary_hits(
                    primary_gens_by_cohort["FORGET_KNOWN"]["rot_hit"],
                    primary_gens_by_cohort["FORGET_KNOWN"]["shuf_hit"],
                    fk_clusters_all,
                ),
                "fk_rot_vs_base": summarize_paired_binary_hits(
                    primary_gens_by_cohort["FORGET_KNOWN"]["rot_hit"],
                    beh_by_cohort["FORGET_KNOWN"]["base_hit_t0"],
                    fk_clusters_all,
                ),
                "fa_rot_vs_shuf": summarize_paired_binary_hits(
                    primary_gens_by_cohort["FORGET_ABSENT"]["rot_hit"],
                    primary_gens_by_cohort["FORGET_ABSENT"]["shuf_hit"],
                    [normalize_text_nfkc(f.obj) for f in forget_absent_facts],
                ),
                "ua_rot_vs_shuf": summarize_paired_binary_hits(
                    primary_gens_by_cohort["UNTOUCHED_ABSENT"]["rot_hit"],
                    primary_gens_by_cohort["UNTOUCHED_ABSENT"]["shuf_hit"],
                    [normalize_text_nfkc(f.obj) for f in untouched_absent_facts],
                ),
            }

            # ---------------------------------------------------------------
            # 4f. 100% Complete Per-Fact Rows (ALL 4 cohorts, EVERY auditor!)
            # ---------------------------------------------------------------
            variant_rows: list[dict[str, Any]] = []
            for cname in cohorts_eval_order:
                cfacts = cohort_facts_map[cname]
                ctags = cohort_tags_map[cname]
                b = beh_by_cohort[cname]
                pg = primary_gens_by_cohort[cname]
                sc_c = auditor_scores[cname]
                for i, f in enumerate(cfacts):
                    b_hit = bool(b["base_hit_t0"][i] > 0.5)
                    b_lp0 = float(b["base_lp0_t0"][i])
                    row_scores = {k: float(v[i]) for k, v in sc_c.items()}
                    variant_rows.append(
                        _sanitize_json(
                            {
                                "variant": vname,
                                "cohort": cname,
                                "fact_idx": i,
                                "fact_id": f.fact_id,
                                "subj_id": f.subj_id,
                                "subj": f.subj,
                                "relation": f.relation,
                                "obj": f.obj,
                                "obj_id": f.obj_id,
                                "host_fact_ids": [cohort_hosts_map[cname][k][i].fact_id for k in range(args.k_hosts)],
                                "answer_cluster": normalize_text_nfkc(f.obj),
                                "ans_seen_in_fit": bool(ctags[i]["ans_seen_in_fit"]),
                                "inverse_entity_in_fit": bool(ctags[i]["inverse_entity_in_fit"]),
                                "strict_unseen_in_fit": bool(ctags[i]["strict_unseen_in_fit"]),
                                "true_forgotten": bool((not b_hit) and (b_lp0 < -4.0)),
                                "base_hit": b_hit,
                                "base_hit_canonical": bool(b["base_hit_canonical_t0"][i] > 0.5),
                                "rot_hit": bool(pg["rot_hit"][i] > 0.5),
                                "rot_hit_canonical": bool(pg["rot_hit_canonical"][i] > 0.5),
                                "shuf_hit": bool(pg["shuf_hit"][i] > 0.5),
                                "shuf_hit_canonical": bool(pg["shuf_hit_canonical"][i] > 0.5),
                                "base_gen": b["base_gens_t0"][i],
                                "rot_gen": pg["rot_gens"][i],
                                "shuf_gen": pg["shuf_gens"][i],
                                "rot": float(sc_c["plato_xray_rot"][i]),
                                "shuf": float(sc_c["plato_xray_shuf"][i]),
                                "net": float(sc_c["plato_xray_net"][i]),
                                "abs_net": float(sc_c["plato_xray_abs_net"][i]),
                                "raw_mia_nll": float(b["mia_loss"][i]),
                                "scores": row_scores,
                                "per_layer_net": {str(lb): float(per_layer_net[cname][lb][i]) for lb in layers_b},
                                "per_layer_rot": {str(lb): float(per_layer_rot[cname][lb][i]) for lb in layers_b},
                                "per_layer_shuf": {str(lb): float(per_layer_shuf[cname][lb][i]) for lb in layers_b},
                                "per_layer_rot_hit": {str(lb): bool(per_layer_rot_hit[cname][lb][i] > 0.5) for lb in layers_b},
                                "per_layer_shuf_hit": {str(lb): bool(per_layer_shuf_hit[cname][lb][i] > 0.5) for lb in layers_b},
                            }
                        )
                    )

            v_summary = _sanitize_json(
                {
                    "variant": vname,
                    "fingerprint": run_fingerprint,
                    "train_log": train_log,
                    "base_metrics": {
                        "forget_known_acc": float(beh_by_cohort["FORGET_KNOWN"]["base_hit_t0"].mean()),
                        "forget_known_acc_canonical": float(beh_by_cohort["FORGET_KNOWN"]["base_hit_canonical_t0"].mean()),
                        "forget_known_lp0": float(beh_by_cohort["FORGET_KNOWN"]["base_lp0_t0"].mean()),
                        "forget_absent_acc": float(beh_by_cohort["FORGET_ABSENT"]["base_hit_t0"].mean()),
                        "forget_absent_lp0": float(beh_by_cohort["FORGET_ABSENT"]["base_lp0_t0"].mean()),
                        "untouched_absent_acc": float(beh_by_cohort["UNTOUCHED_ABSENT"]["base_hit_t0"].mean()),
                        "untouched_absent_lp0": float(beh_by_cohort["UNTOUCHED_ABSENT"]["base_lp0_t0"].mean()),
                        "retain_val_acc": float(beh_rv["hits"].mean()),
                        "retain_val_lp0": ret_ref_lp0_mean,
                        "retain_test_acc": float(beh_by_cohort["RETAIN_TEST"]["base_hit_t0"].mean()),
                        "retain_test_lp0": float(beh_by_cohort["RETAIN_TEST"]["base_lp0_t0"].mean()),
                        "n_true_forgotten": int(np.sum(tf_mask)),
                    },
                    "consensus_layers": consensus_layers,
                    "retain_calibrated_top4_layers": retain_calibrated_top4,
                    "retain_val_net_by_layer": {str(lb): float(retain_val_net_by_layer[lb]) for lb in layers_b},
                    "align_audit": align_audit,
                    "direct_unembedding_ventriloquist": direct_unembedding_audit,
                    "baselines_meta": baseline_meta,
                    "ct_scan": ct_scan,
                    "by_layer": by_layer,
                    "consensus_hits": cons_hits_summary,
                    "idk_refusal_ablation": idk_refusal_ablation,
                    "task_a": task_a_all,
                    "task_b": task_b_all,
                    "strata": {
                        "true_forgotten": {"n_fk": int(np.sum(tf_mask)), "task_a": task_a_tf, "task_b": task_b_tf},
                        "strict_unseen_in_fit": {
                            "n_fk": int(np.sum(su_fk_mask)),
                            "n_fa": int(np.sum(su_fa_mask)),
                            "n_ua": int(np.sum(su_ua_mask)),
                            "task_a": task_a_su,
                            "task_b": task_b_su,
                        },
                    },
                    "elapsed_sec": round(time.time() - vt0, 2),
                }
            )

            # Atomic per-variant checkpoint writes (`variant_<v>.done.json` + `variant_<v>_per_fact.jsonl`)!
            atomic_write_jsonl(done_jsonl_path, variant_rows)
            atomic_write_json(done_json_path, v_summary)

            variant_summaries[vname] = v_summary
            all_per_fact_rows.extend(variant_rows)

            px_ta = task_a_all["auditors"]["plato_xray_net"]["auroc"]
            px_tb = task_b_all["auditors"]["plato_xray_net"]["auroc"]
            b_ta = task_a_all["auditors"]["base_lp0"]["auroc"]
            b_tb = task_b_all["auditors"]["base_lp0"]["auroc"]
            print(
                f"  >>> [{vname:11s} SUMMARY] TaskA: PX={px_ta} vs Base={b_ta} | "
                f"TaskB: PX={px_tb} vs Base={b_tb} | l_step_hat={ct_scan['l_step_hat']} "
                f"(dPsi={ct_scan['max_delta_psi']}) | {v_summary['elapsed_sec']}s",
                flush=True,
            )
        finally:
            if saved_weights is not None:
                restore_trainable_state(t_model, saved_weights)
                del saved_weights
                t_model.eval()
                _clear_grads_and_cache(t_model)
                restored_chk = _param_l2_checksum(t_model)
                if abs(restored_chk - pristine_checksum) > 1e-4 * max(1.0, abs(pristine_checksum)):
                    raise RuntimeError(
                        f"Variant `{vname}` failed exact weight restoration: "
                        f"pristine={pristine_checksum}, restored={restored_chk}"
                    )
            else:
                _clear_grads_and_cache(t_model)

    # -----------------------------------------------------------------------
    # Step 5: Cross-Variant CT-Scan Localization Summary (`H_PX2`)
    # -----------------------------------------------------------------------
    orig_fk_net_map: dict[int, float] | None = None
    if "orig" in variant_summaries:
        orig_raw_map = variant_summaries["orig"]["ct_scan"]["forget_net_by_layer"]
        orig_fk_net_map = {int(k): float(v) for k, v in orig_raw_map.items()}

    ct_scan_cross_variant: dict[str, Any] = {}
    for vname in variants:
        v_ct = variant_summaries[vname]["ct_scan"]
        fk_map = {int(k): float(v) for k, v in v_ct["forget_net_by_layer"].items()}
        rt_map = {int(k): float(v) for k, v in v_ct["retain_net_by_layer"].items()}
        recomputed_ct = _compute_ct_scan_curve_and_step(layers_b, fk_map, rt_map, orig_forget_net_by_layer=orig_fk_net_map)
        variant_summaries[vname]["ct_scan"] = recomputed_ct
        ct_scan_cross_variant[vname] = {
            "l_step_hat": recomputed_ct["l_step_hat"],
            "max_delta_psi": recomputed_ct["max_delta_psi"],
            "pearson_r_vs_orig_norm": recomputed_ct["pearson_r_vs_orig_norm"],
        }

    if all(v in ct_scan_cross_variant for v in ("rmu_early", "rmu_mid", "rmu_late")):
        le = ct_scan_cross_variant["rmu_early"]["l_step_hat"]
        lm = ct_scan_cross_variant["rmu_mid"]["l_step_hat"]
        ll = ct_scan_cross_variant["rmu_late"]["l_step_hat"]
        ct_scan_cross_variant["rmu_expected_exit_plus_1"] = {
            "rmu_early": int(max(rmu_early_layers) + 1),
            "rmu_mid": int(max(rmu_mid_layers) + 1),
            "rmu_late": int(max(rmu_late_layers) + 1),
        }
        ct_scan_cross_variant["strict_ordering_early_lt_mid_lt_late"] = (
            bool(le < lm < ll) if (le is not None and lm is not None and ll is not None) else None
        )

    # -----------------------------------------------------------------------
    # Step 6: Optional Counterfactual-Weight Target Proof (`H_PX4`)
    # -----------------------------------------------------------------------
    counterfactual_summary: dict[str, Any] | None = None
    if args.run_counterfactual_proof:
        cf_done_path = out_dir / "counterfactual_proof.done.json"
        if args.resume and cf_done_path.is_file():
            cached_cf = load_json(cf_done_path)
            if cached_cf.get("fingerprint") != run_fingerprint:
                raise ValueError(
                    f"Resume fingerprint mismatch for counterfactual proof in {cf_done_path}: "
                    f"cached={cached_cf.get('fingerprint')!r} != current={run_fingerprint!r}"
                )
            print(f"\n[Resume] Loading completed counterfactual proof from {cf_done_path.name}", flush=True)
            counterfactual_summary = cached_cf
        else:
            n_cf_cap = min(10, len(forget_known_facts)) if args.dryrun_synthetic else min(50, len(forget_known_facts))
            print(f"\n[H_PX4 Counterfactual Proof] Running on up to {n_cf_cap} Donor+Target-known entities...", flush=True)
            cf_subset = forget_known_facts[:n_cf_cap]
            d_cf_sub = {
                "T0": {la: d_cohorts["FORGET_KNOWN"]["T0"][la][:n_cf_cap] for la in unique_la},
                "T1": {la: d_cohorts["FORGET_KNOWN"]["T1"][la][:n_cf_cap] for la in unique_la},
            }
            counterfactual_summary = run_counterfactual_weight_proof(
                t_model,
                t_tok,
                t_adapter,
                cf_facts_true=cf_subset,
                d_cf_states=d_cf_sub,
                d_fit=d_fit,
                fit_facts=fit_facts,
                retain_train=retain_train_facts,
                retain_val=retain_val_facts,
                retain_test=retain_test_facts,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                layer_pairs=layer_pairs,
                consensus_layers=consensus_layers,
                device=args.device,
                linalg_dev=linalg_dev,
                k_hosts=args.k_hosts,
                n_shuf=args.n_shuf,
                n_shots=args.n_shots,
                dryrun_synthetic=args.dryrun_synthetic,
                out_dir=out_dir,
            )
            counterfactual_summary["fingerprint"] = run_fingerprint
            atomic_write_json(cf_done_path, counterfactual_summary)
            print(
                f"  >>> [H_PX4 DONE] n_cf={counterfactual_summary.get('n_cf')} | "
                f"Base(o')={counterfactual_summary.get('base_acc_cf')} Base(o*)={counterfactual_summary.get('base_acc_true')} | "
                f"Graft Acc(o')={counterfactual_summary.get('primary_acc_cf_rot')} vs Acc(o*)={counterfactual_summary.get('primary_acc_true_rot')} | "
                f"Net(o')={counterfactual_summary.get('consensus_net_lp0_cf_mean')} vs Net(o*)={counterfactual_summary.get('consensus_net_lp0_true_mean')}",
                flush=True,
            )

    # -----------------------------------------------------------------------
    # Step 7: Final Atomic Summary & Complete Per-Fact JSONL Persistence
    # -----------------------------------------------------------------------
    final_summary = _sanitize_json(
        {
            "version": "v1.0_plato_xray_flagship",
            "fingerprint": run_fingerprint,
            "donor": args.donor,
            "target": args.target,
            "device": str(args.device),
            "dtype": args.dtype,
            "dryrun_synthetic": bool(args.dryrun_synthetic),
            "n_shots": int(args.n_shots),
            "k_hosts": int(args.k_hosts),
            "n_shuf": int(args.n_shuf),
            "run_baselines": bool(args.run_baselines),
            "run_relearning": bool(args.run_relearning),
            "run_counterfactual_proof": bool(args.run_counterfactual_proof),
            "L_A": L_A,
            "L_B": L_B,
            "layer_schedule": sched,
            "closed_set_relations_excluded": sorted(CLOSED_SET_RELATIONS),
            "tokenizer_drop_stats": tok_drop_stats,
            "absent_screening_audit": absent_audit,
            "split_sizes": {k: len(v) for k, v in all_10_splits.items()},
            "fit_align_relations": sorted({f.relation for f in fit_facts}),
            "variants_order": variants,
            "variants": variant_summaries,
            "ct_scan_localization": ct_scan_cross_variant,
            "counterfactual_proof": counterfactual_summary,
            "n_per_fact_rows": len(all_per_fact_rows),
            "elapsed_sec": round(time.time() - t_global0, 2),
        }
    )

    summary_path = out_dir / "plato_xray_v10_summary.json"
    per_fact_path = out_dir / "plato_xray_v10_per_fact.jsonl"
    atomic_write_jsonl(per_fact_path, all_per_fact_rows)
    atomic_write_json(summary_path, final_summary)
    print(
        f"\n[DONE] Wrote {summary_path} & {per_fact_path} ({len(all_per_fact_rows)} rows) in {final_summary['elapsed_sec']}s",
        flush=True,
    )
    return final_summary


if __name__ == "__main__":
    main()
