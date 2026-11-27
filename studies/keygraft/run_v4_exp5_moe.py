"""KEYGRAFT v4 — EXP-5 (E4: 2 x 2 Causal MoE Router x Shared-Expert Clamp) & Active-Expert E1.5.

Cleanly supports all three target MoE architectures (transformers 4.x `module_list` AND
transformers 5.x `fused_3d` + tuple routers, `norm_topk_prob=False/True`, optional
`shared_expert` and `post_ffn_norm`):
  1. `SyntheticCausalLM(is_moe=True)` (CPU dryrun)
  2. `allenai/OLMoE-1B-7B-0924` (E=64, K=8, norm_topk_prob=False)
  3. `Qwen/Qwen3-30B-A3B-Base` (E=128, K=8, norm_topk_prob=True)

Implements:
  - `CausalMoEClampHook`: hooks ONLY `mlp_block` output at the single subject position
    `p_subj` (leaving every other position `t != p_subj` 100% untouched from `orig_out`)
    and recomputes the exact MoE output at `[b, p_subj]` in fp32.
  - Mandatory `G_MOE_PARITY` self-check before any counterfactual arm: clamps 3 test
    prompts to their OWN captured `(router_idx, router_weights, expert_acts)` at `p_subj`
    across all `post_layers` and asserts `max_abs_logit_diff < 5e-2` in bf16 (`< 1e-4` in
    fp32 synthetic), failing loudly with per-layer diagnostics on any discrepancy.
  - Wave-1 fixed-template `T0` screening & sequential single-model VRAM residency
    (Donor A freed completely in caller scope before loading MoE Recipient B).
  - EXP-5 (`E4`) 2 x 2 causal MoE factorial across `post_layers = [l_B + 1 .. L_B - 1]`:
      * `base`            : unpatched host prompt (baseline logp)
      * `C_shuf`          : `R_shuffled` donor key swap at `l_B`
      * `C00`             : `z_hat_B = mu_B + s_push * R_out @ (z_A - mu_A)` at `l_B`,
                            untouched MoE downstream (records routing overlap & top-1 match)
      * `C10`             : `z_hat_B` at `l_B` + oracle target `(top_idx, top_w)` ONLY at
                            `p_subj` across `post_layers` (experts run on swapped `u_swap`)
      * `C01`             : `z_hat_B` at `l_B` + swapped router untouched, clamping ONLY
                            shared experts `e in set(swap_idx) & set(tgt_idx)` to target
                            post-gating SwiGLU activations `tgt_expert_acts[e]`
      * `C11`             : `self_swap` (`z_B_target` at `l_B`, ceiling)
      * `C11_clamp_both`  : bonus verification on first 32 pairs (`z_hat_B` + oracle router
                            + oracle expert acts on ALL target experts)
    with full 4-level clean alias grading (`raw`, `clean_no_cd`, `clean_no_bcd`, `obj_only`),
    step-0 & full-object teacher-forced gold `logp`, exact McNemar `p`, answer-cluster
    bootstrap 95% CIs, and super-additive synergy `Delta_syn = (C11-C00)-(C10-C00)-(C01-C00)`.
  - Active-Expert `E1.5` under `R_out`, `R_delta` (and `R_mid`) using true routed active
    write energy `E[w_e * |a_{e,j}|] * ||w_down_{e,j}||_2` across `POOL_TEST` (fixing the
    OLMoE static-L2 fallback), evaluating BOTH raw & column-demeaned `W_down` against
    5-draw subspace-matched `Q_512` and Haar `R_rand`, plus MoE Barrier-3 frame geometry
    (`R_mid`, `R_delta`, `R_out`, `R_joint`, split-half reliability, and centered `POOL_TEST`
    cosines).

Usage:
  python3 -m studies.keygraft.run_v4_exp5_moe --dryrun-synthetic --out-dir /tmp/test_v4_exp5_moe
  python3 -m studies.keygraft.run_v4_exp5_moe \\
      --donor NousResearch/Meta-Llama-3.1-8B \\
      --recipient allenai/OLMoE-1B-7B-0924 \\
      --l-a 8 --l-b 4 --n-fit 2000 --max-pairs 350 \\
      --out-dir results/keygraft/v4_exp5_olmoe
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import inspect
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from studies.keygraft.lib.align import (
    ProcrustesMap,
    fit_procrustes,
    fit_shuffled_procrustes,
    make_random_orth_map,
    map_key,
)
from studies.keygraft.lib.cache import (
    atomic_save_npz,
    atomic_save_torch,
    atomic_write_json,
    atomic_write_jsonl,
    load_torch,
)
from studies.keygraft.lib.data import (
    AnswerTokenizationError,
    FactRecord,
    assert_zero_subject_overlap,
    build_swap_pairs,
    compute_dataset_manifest_sha256,
    compute_teacher_forced_answer_ids,
    filter_facts_for_tokenizers,
    grade_multi_match,
    load_popqa_16_cloze,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
    summarize_dataset,
    tag_answer_seen_in_fit,
)
from studies.keygraft.lib.hooks import (
    RecipientAnatomyCaptureHook,
    ResidualCaptureHook,
    ResidualKeySwapHook,
    _ensure_adapter,
    _normalize_positions,
    make_q2pi_transform,
)
from studies.keygraft.lib.models import (
    LayerSpec,
    ModelAdapter,
    apply_activation_fp32,
    get_effective_rmsnorm_weight_fp32,
    inspect_model,
    run_startup_sanity,
)
from studies.keygraft.lib.stats import (
    mcnemar_exact,
    paired_bootstrap_ci,
    sha256_seed,
)
from studies.keygraft.lib.v4_utils import (
    configure_blas_threads,
    fact_alias_profile,
    grade_all_clean_modes,
    resolve_linalg_device,
)

configure_blas_threads(8)
from studies.keygraft.run_phase0 import (
    _sanitize_for_strict_json,
    build_synthetic_tokenizer,
    free_model_vram,
    load_hf_tokenizer,
    resolve_device,
)


# ---------------------------------------------------------------------------
# Model Loading & PopQA Filtered Loader
# ---------------------------------------------------------------------------


def _model_accepts_use_cache(model: nn.Module) -> bool:
    """Inspect `model.forward` signature once instead of wrapping hooked forwards in `except TypeError`."""
    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == "use_cache" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _call_model_forward(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    use_cache: bool = False,
    past_key_values: Any = None,
) -> Any:
    """Invoke `model` cleanly without swallowing hook `TypeError`s inside broad try/except blocks."""
    if past_key_values is not None:
        return model(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache)
    if _model_accepts_use_cache(model):
        return model(input_ids=input_ids, use_cache=use_cache)
    return model(input_ids)


def _ensure_tokenizer_pad_token(tok: Any) -> Any:
    """Ensure pad_token and pad_token_id are set cleanly (e.g. Mistral-7B-v0.1 SentencePiece)."""
    if getattr(tok, "pad_token", None) is None:
        eos_tok = getattr(tok, "eos_token", None)
        if eos_tok is not None:
            tok.pad_token = eos_tok
    if getattr(tok, "pad_token_id", None) is None:
        eos_id = getattr(tok, "eos_token_id", None)
        if eos_id is not None:
            tok.pad_token_id = int(eos_id)
    return tok


def load_hf_tokenizer_v4(model_id: str) -> Any:
    """Load HF tokenizer with SentencePiece / Mistral-7B-v0.1 pad_token safety."""
    tok = load_hf_tokenizer(model_id)
    return _ensure_tokenizer_pad_token(tok)


def load_hf_causal_lm_v4(
    model_id: str,
    device: torch.device,
    *,
    device_map_mode: str = "single",
) -> nn.Module:
    """Load HF CausalLM in bf16 on CUDA or fp32 on CPU without swallowing OOM/load errors.

    When `device_map_mode == "auto"`, or when multiple GPUs are visible and single-GPU VRAM
    is < 70 GB (e.g., sharding a 30B MoE across multi-24GB/40GB GPUs), uses `device_map="auto"`.
    Otherwise streams directly onto `device` (when `accelerate` is installed) or loads + `.to(device)`.
    """
    from transformers import AutoModelForCausalLM

    if device_map_mode not in ("single", "auto"):
        raise ValueError(f"device_map_mode must be 'single' or 'auto', got {device_map_mode!r}")

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    load_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
    }
    has_accelerate = importlib.util.find_spec("accelerate") is not None

    if device.type == "cuda":
        n_gpus = torch.cuda.device_count()
        dev_idx = device.index if device.index is not None else 0
        total_vram_gb = float(torch.cuda.get_device_properties(dev_idx).total_memory) / (1024.0 ** 3)
        use_auto_shard = (device_map_mode == "auto") or (n_gpus > 1 and total_vram_gb < 70.0)

        if use_auto_shard:
            if not has_accelerate:
                raise RuntimeError(
                    f"device_map='auto' requested (n_gpus={n_gpus}, vram_per_gpu={total_vram_gb:.1f}GB) "
                    "but `accelerate` is not installed."
                )
            print(
                f"  [loader] Loading {model_id} with device_map='auto' "
                f"(n_gpus={n_gpus}, gpu0_vram={total_vram_gb:.1f}GB, dtype={dtype})"
            )
            model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", **load_kwargs)
            model.eval()
            return model

        if has_accelerate:
            print(
                f"  [loader] Loading {model_id} onto single device {device} "
                f"(vram={total_vram_gb:.1f}GB, dtype={dtype})"
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id, device_map={"": str(device)}, **load_kwargs
            )
            model.eval()
            return model

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.to(device)
    model.eval()
    return model


def load_popqa_filtered(
    tok_A: Any,
    tok_B: Any,
    *,
    dryrun_synthetic: bool = False,
    templates: Sequence[str] = ("T0", "T1", "T2", "T3"),
) -> tuple[list[FactRecord], dict[str, Any]]:
    """Load PopQA-16-Cloze (or offline synthetic fixture) and filter for cross-tokenizer invariance."""
    if dryrun_synthetic:
        raw_facts = make_synthetic_popqa_fixture(n_per_relation=20)
    else:
        raw_facts = load_popqa_16_cloze(drop_surface_leakage=True)

    facts, drop_report = filter_facts_for_tokenizers(
        raw_facts,
        {"donor": tok_A, "recipient": tok_B},
        templates=templates,
        drop_surface_leakage=True,
        check_answer_prefix_invariance=True,
    )
    assert_zero_subject_overlap(facts)
    tag_answer_seen_in_fit(facts)
    return facts, drop_report


def select_stratified_fit_facts(
    pool_fit: Sequence[FactRecord],
    n_fit: int,
    *,
    seed: str = "keygraft_v4_exp5_fit",
) -> list[FactRecord]:
    """Deterministically select up to `n_fit` relation-stratified facts from POOL_FIT (no head-slicing!)."""
    if n_fit <= 0:
        raise ValueError(f"n_fit must be >= 1, got {n_fit}")
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for f in pool_fit:
        by_rel[f.relation].append(f)

    ordered_by_rel: dict[str, list[FactRecord]] = {}
    for rel in sorted(by_rel.keys()):
        ordered_by_rel[rel] = sorted(
            by_rel[rel],
            key=lambda x: hashlib.sha256(f"{seed}|{rel}|{x.fact_id}".encode("utf-8")).hexdigest(),
        )

    selected: list[FactRecord] = []
    rels = sorted(ordered_by_rel.keys())
    cursors = {r: 0 for r in rels}
    target = min(int(n_fit), len(pool_fit))
    while len(selected) < target:
        progressed = False
        for rel in rels:
            idx = cursors[rel]
            if idx < len(ordered_by_rel[rel]):
                selected.append(ordered_by_rel[rel][idx])
                cursors[rel] = idx + 1
                progressed = True
                if len(selected) >= target:
                    break
        if not progressed:
            break
    return selected


def subsample_pairs_deterministic(
    pairs: Sequence[tuple[FactRecord, FactRecord]],
    max_pairs: int,
    *,
    seed: str = "keygraft_v4_exp5_moe_cap",
) -> list[tuple[FactRecord, FactRecord]]:
    """Unbiased deterministic subsample preserving natural relation proportions (no alphabetical head-slice)."""
    if len(pairs) <= max_pairs:
        return list(pairs)
    ranked = sorted(
        pairs,
        key=lambda ht: hashlib.sha256(
            f"{seed}|{ht[0].fact_id}|{ht[1].fact_id}".encode("utf-8")
        ).hexdigest(),
    )
    return ranked[:max_pairs]


# ---------------------------------------------------------------------------
# Bit-Exact MoE Expert & Router Helpers (fused_3d + module_list + Synthetic)
# ---------------------------------------------------------------------------


def _should_norm_topk_prob(spec: LayerSpec) -> bool:
    """Resolve effective `norm_topk_prob` across HF transformers 4.x/5.x and SyntheticMoeBlock."""
    if bool(spec.norm_topk_prob):
        return True
    if bool(getattr(spec.mlp_block, "norm_topk_prob", False)):
        return True
    if spec.router is not None and bool(getattr(spec.router, "norm_topk_prob", False)):
        return True
    # SyntheticMoeBlock in studies/keygraft/dryrun.py ALWAYS divides topk_w by topk_w.sum(...)
    # even though its config does not declare `norm_topk_prob=True`.
    if type(spec.mlp_block).__name__ == "SyntheticMoeBlock":
        return True
    return False


def _extract_router_tuple_parts(
    out: Any,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Parse router output across single-tensor (nn.Linear) and 3-tuple (TopKRouter) routers.

    Returns `(raw_first, topk_weights_or_None, topk_index_or_None)`.
    """
    if isinstance(out, tuple):
        raw_first = out[0]
        if (
            len(out) >= 3
            and isinstance(out[1], torch.Tensor)
            and isinstance(out[2], torch.Tensor)
        ):
            if out[2].dtype in (torch.int32, torch.int64):
                return raw_first, out[1].detach(), out[2].detach().long()
            if out[1].dtype in (torch.int32, torch.int64):
                return raw_first, out[2].detach(), out[1].detach().long()
        return raw_first, None, None
    return out, None, None


def _reshape_token_tensor_to_3d(
    t: torch.Tensor,
    b_sz: int,
    seq_len: int,
) -> torch.Tensor:
    if t.ndim == 3 and t.shape[0] == b_sz and t.shape[1] == seq_len:
        return t
    if t.ndim == 2 and t.shape[0] == b_sz * seq_len:
        return t.view(b_sz, seq_len, t.shape[-1])
    if t.ndim == 2 and b_sz == 1 and t.shape[0] == seq_len:
        return t.unsqueeze(0)
    raise ValueError(
        f"Cannot align MoE tensor of shape {tuple(t.shape)} to (B={b_sz}, T={seq_len})"
    )


def _compute_experts_act_batch_fp32(
    spec: LayerSpec,
    e: int,
    u_rows_fp32: torch.Tensor,  # [M, d_model]
) -> torch.Tensor:
    """Compute unweighted post-gating SwiGLU activations `a_e(u)` in fp32 for expert `e` -> [M, d_exp]."""
    experts = spec.experts
    if experts is None:
        raise ValueError(f"Layer {spec.layer_idx} has no experts module")
    d_in = int(u_rows_fp32.shape[-1])
    if spec.experts_format == "fused_3d":
        gu_w = experts.gate_up_proj[e].detach().to(device=u_rows_fp32.device, dtype=torch.float32)
        if gu_w.shape[1] == d_in:
            # Standard transformers 5.x layout: [E, 2*d_exp, d_model]
            gu = F.linear(u_rows_fp32, gu_w)
        elif gu_w.shape[0] == d_in:
            # Transposed layout fallback: [E, d_model, 2*d_exp]
            gu = u_rows_fp32 @ gu_w
        else:
            raise ValueError(
                f"Layer {spec.layer_idx} fused gate_up_proj[{e}] shape {tuple(gu_w.shape)} "
                f"incompatible with hidden dim {d_in}"
            )
        gate, up = gu.chunk(2, dim=-1)
        return apply_activation_fp32(gate, spec.act_name) * up
    elif spec.experts_format == "module_list":
        exp_mod = experts[int(e)]  # type: ignore[index]
        gw = exp_mod.gate_proj.weight.detach().to(device=u_rows_fp32.device, dtype=torch.float32)
        gb = (
            exp_mod.gate_proj.bias.detach().to(device=u_rows_fp32.device, dtype=torch.float32)
            if exp_mod.gate_proj.bias is not None
            else None
        )
        uw = exp_mod.up_proj.weight.detach().to(device=u_rows_fp32.device, dtype=torch.float32)
        ub = (
            exp_mod.up_proj.bias.detach().to(device=u_rows_fp32.device, dtype=torch.float32)
            if exp_mod.up_proj.bias is not None
            else None
        )
        gate = F.linear(u_rows_fp32, gw, gb)
        up = F.linear(u_rows_fp32, uw, ub)
        return apply_activation_fp32(gate, spec.act_name) * up
    else:
        raise ValueError(
            f"Unsupported experts_format={spec.experts_format!r} at layer {spec.layer_idx}"
        )


def _compute_experts_down_batch_fp32(
    spec: LayerSpec,
    e: int,
    a_rows_fp32: torch.Tensor,  # [M, d_exp]
) -> torch.Tensor:
    """Compute expert down-projection `W_down_e @ a_e` in fp32 for expert `e` -> [M, d_model]."""
    experts = spec.experts
    if experts is None:
        raise ValueError(f"Layer {spec.layer_idx} has no experts module")
    d_exp = int(a_rows_fp32.shape[-1])
    if spec.experts_format == "fused_3d":
        dn_w = experts.down_proj[e].detach().to(device=a_rows_fp32.device, dtype=torch.float32)
        if dn_w.shape[1] == d_exp:
            # Standard transformers 5.x layout: [E, d_model, d_exp]
            return F.linear(a_rows_fp32, dn_w)
        elif dn_w.shape[0] == d_exp:
            # Transposed layout fallback: [E, d_exp, d_model]
            return a_rows_fp32 @ dn_w
        else:
            raise ValueError(
                f"Layer {spec.layer_idx} fused down_proj[{e}] shape {tuple(dn_w.shape)} "
                f"incompatible with d_exp {d_exp}"
            )
    elif spec.experts_format == "module_list":
        exp_mod = experts[int(e)]  # type: ignore[index]
        dw = exp_mod.down_proj.weight.detach().to(device=a_rows_fp32.device, dtype=torch.float32)
        db = (
            exp_mod.down_proj.bias.detach().to(device=a_rows_fp32.device, dtype=torch.float32)
            if exp_mod.down_proj.bias is not None
            else None
        )
        return F.linear(a_rows_fp32, dw, db)
    else:
        raise ValueError(
            f"Unsupported experts_format={spec.experts_format!r} at layer {spec.layer_idx}"
        )


def _compute_shared_expert_batch_fp32(
    spec: LayerSpec,
    u_rows_fp32: torch.Tensor,  # [B, d_model]
) -> torch.Tensor:
    """Compute optional `shared_expert` (+ optional `shared_expert_gate`) output in fp32 -> [B, d_model]."""
    se = spec.shared_expert
    assert se is not None
    dev = u_rows_fp32.device
    gw = se.gate_proj.weight.detach().to(device=dev, dtype=torch.float32)
    gb = se.gate_proj.bias.detach().to(device=dev, dtype=torch.float32) if se.gate_proj.bias is not None else None
    uw = se.up_proj.weight.detach().to(device=dev, dtype=torch.float32)
    ub = se.up_proj.bias.detach().to(device=dev, dtype=torch.float32) if se.up_proj.bias is not None else None
    dw = se.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
    db = se.down_proj.bias.detach().to(device=dev, dtype=torch.float32) if se.down_proj.bias is not None else None

    a_se = apply_activation_fp32(F.linear(u_rows_fp32, gw, gb), spec.act_name) * F.linear(u_rows_fp32, uw, ub)
    out_se = F.linear(a_se, dw, db)

    se_gate = getattr(spec.mlp_block, "shared_expert_gate", None)
    if isinstance(se_gate, nn.Linear):
        sgw = se_gate.weight.detach().to(device=dev, dtype=torch.float32)
        sgb = se_gate.bias.detach().to(device=dev, dtype=torch.float32) if se_gate.bias is not None else None
        out_se = out_se * torch.sigmoid(F.linear(u_rows_fp32, sgw, sgb))
    return out_se


def _resolve_live_routing_at_pos(
    spec: LayerSpec,
    b_sz: int,
    seq_len: int,
    pos_t: torch.Tensor,  # [B]
    u_p_fp32: torch.Tensor,  # [B, d_model]
    experts_cap: tuple[torch.Tensor, torch.Tensor] | None,
    router_cap: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve exact `(top_k_index [B, K], top_k_weights [B, K] fp32, top1_idx [B])` used by the model at `pos_t`.

    Priority order ensures bit-exact agreement with the model's live forward pass:
      1. Exact `(top_k_index, top_k_weights)` captured directly by `experts` pre-hook (`fused_3d` in transformers 5.x).
      2. Exact `(top_k_index, top_k_weights)` returned directly by 3-tuple `router` (transformers 5.x `TopKRouter`).
      3. Exact fp32 softmax + topk (+ `_should_norm_topk_prob`) computed from captured `router` logits
         (`module_list` in transformers 4.x and `SyntheticMoeBlock`).
    """
    b_idx = torch.arange(b_sz, device=pos_t.device)
    if experts_cap is not None:
        tk_idx_raw, tk_w_raw = experts_cap
        tk_idx_3d = _reshape_token_tensor_to_3d(tk_idx_raw, b_sz, seq_len)
        tk_w_3d = _reshape_token_tensor_to_3d(tk_w_raw, b_sz, seq_len)
        idx_p = tk_idx_3d[b_idx, pos_t].to(device=pos_t.device, dtype=torch.long)
        w_p = tk_w_3d[b_idx, pos_t].to(device=pos_t.device, dtype=torch.float32)
        top1_p = idx_p.gather(1, w_p.argmax(dim=-1, keepdim=True)).squeeze(-1)
        return idx_p, w_p, top1_p

    if router_cap is not None:
        raw_first, tup_w, tup_idx = router_cap
        if tup_w is not None and tup_idx is not None:
            tk_idx_3d = _reshape_token_tensor_to_3d(tup_idx, b_sz, seq_len)
            tk_w_3d = _reshape_token_tensor_to_3d(tup_w, b_sz, seq_len)
            idx_p = tk_idx_3d[b_idx, pos_t].to(device=pos_t.device, dtype=torch.long)
            w_p = tk_w_3d[b_idx, pos_t].to(device=pos_t.device, dtype=torch.float32)
            top1_p = idx_p.gather(1, w_p.argmax(dim=-1, keepdim=True)).squeeze(-1)
            return idx_p, w_p, top1_p

        logits_3d = _reshape_token_tensor_to_3d(raw_first, b_sz, seq_len)
        logits_p = logits_3d[b_idx, pos_t].to(device=pos_t.device, dtype=torch.float32)
    else:
        if spec.router is None or not isinstance(spec.router, nn.Linear):
            raise RuntimeError(
                f"Layer {spec.layer_idx}: neither experts pre-hook nor router post-hook captured routing"
            )
        rw = spec.router.weight.detach().to(device=u_p_fp32.device, dtype=torch.float32)
        rb = (
            spec.router.bias.detach().to(device=u_p_fp32.device, dtype=torch.float32)
            if spec.router.bias is not None
            else None
        )
        logits_p = F.linear(u_p_fp32, rw, rb)

    probs_p = F.softmax(logits_p, dim=-1)
    k_top = min(int(spec.top_k or 8), int(probs_p.shape[-1]))
    w_p, idx_p = torch.topk(probs_p, k=k_top, dim=-1)
    if _should_norm_topk_prob(spec):
        w_p = w_p / w_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    top1_p = probs_p.argmax(dim=-1)
    return idx_p.long(), w_p.float(), top1_p.long()


@dataclass
class TargetMoERef:
    """Clean target reference routing & active-expert SwiGLU activations at `p_subj` (and optional `t_ans`)."""

    top_idx_by_layer: dict[int, torch.Tensor]  # layer -> LongTensor [K] (CPU) at p_subj
    top_w_by_layer: dict[int, torch.Tensor]  # layer -> FloatTensor [K] (CPU) at p_subj
    top1_by_layer: dict[int, int]  # layer -> int at p_subj
    expert_acts_by_layer: dict[int, dict[int, torch.Tensor]]  # layer -> {e: FloatTensor [d_exp] (CPU)} at p_subj
    shared_out_by_layer: dict[int, torch.Tensor]  # optional layer -> FloatTensor [d_model] (CPU) at p_subj
    # Optional answer-position (t_ans = seq_len - 1) captures from the exact same forward pass:
    ans_top_idx_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    ans_top_w_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    ans_top1_by_layer: dict[int, int] = field(default_factory=dict)
    ans_expert_acts_by_layer: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)
    ans_shared_out_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)


class CausalMoEClampHook:
    """Bit-exact counterfactual MoE clamping hook at `p_subj`, `t_ans`, or `[p_subj, t_ans]` across `post_layers`.

    CRITICAL INVARIANTS (Lesson #4 + EXP-5b Dual-Position Zero-Double-Clamping):
      - Hooks ONLY `spec.mlp_block` output at the configured position(s), leaving EVERY other token
        position `t not in active_positions(b)` bit-for-bit untouched from `orig_out` (`0.0` drift)!
      - When `clamp_positions == "subj_and_ans"`, if `p_ans[b] == p_subj[b]` for any batch item `b`,
        clamps ONLY ONCE using the `"subj"` slot (NEVER adds `delta_fp32` twice to the same token!).
      - Recomputes the exact MoE output strictly in fp32 using the layer's exact `router`,
        `norm_topk_prob`, `experts` (`fused_3d` OR `module_list`), and optional `shared_expert`.
        Any layer-level `post_ffn_norm` naturally runs AFTER `mlp_block` exits!
      - KV-cache safe (`kv_cache_safe=True`): patches strictly on prompt prefill, never touches
        `seq_len == 1` autoregressive decode steps.
      - Records BOTH `observed_routing` (at `p_subj`, when `positions` is given) AND
        `observed_routing_ans` (at `t_ans`) on prefill.

    Modes:
      - `"observe_only"`: returns `orig_out` 100% unmodified; records live `(top_idx, top_w, top1)`
        at both `p_subj` and `t_ans` on prefill (used by `C00`!).
      - `"oracle_router_only"` (`C10` / `C10_dual`): overrides ONLY `(top_idx, top_w)` with `target_refs[b]`.
      - `"oracle_shared_expert_acts_only"` (`C01` / `C01_dual` / `C01_ans_only`): keeps swapped router's
        `(swap_idx, swap_w)` untouched, clamping ONLY shared experts `e in set(swap_idx) & set(tgt_idx)`
        to target post-gating SwiGLU activations.
      - `"oracle_both"` (`G_MOE_PARITY` self-clamp & `C11_clamp_both` / `C11_clamp_both_dual`):
        overrides BOTH `(top_idx, top_w)` and every selected expert's SwiGLU activation.
    """

    VALID_MODES = (
        "observe_only",
        "oracle_router_only",
        "oracle_shared_expert_acts_only",
        "oracle_both",
    )
    VALID_CLAMP_POSITIONS = (
        "subj",
        "ans",
        "subj_and_ans",
    )

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        layers: Sequence[int],
        *,
        mode: str,
        positions: int | Sequence[int] | torch.Tensor | None = None,
        target_refs: Sequence[TargetMoERef] | None = None,
        clamp_positions: str = "subj",
        ans_positions: int | Sequence[int] | torch.Tensor | None = None,
        kv_cache_safe: bool = True,
        use_delta_clamp: bool = True,
        record_layer_diffs: bool = False,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported CausalMoEClampHook mode {mode!r}; expected {self.VALID_MODES}")
        if clamp_positions not in self.VALID_CLAMP_POSITIONS:
            raise ValueError(
                f"Unsupported clamp_positions {clamp_positions!r}; expected {self.VALID_CLAMP_POSITIONS}"
            )
        if mode != "observe_only" and target_refs is None:
            raise ValueError(f"CausalMoEClampHook mode={mode!r} requires target_refs")
        if clamp_positions in ("subj", "subj_and_ans") and positions is None:
            raise ValueError(
                f"CausalMoEClampHook clamp_positions={clamp_positions!r} requires `positions` (p_subj)"
            )
        self.adapter = _ensure_adapter(model)
        self.layers = [int(l) for l in layers if self.adapter.get_layer(int(l)).is_moe]
        self.mode = mode
        self.positions = positions
        self.clamp_positions = clamp_positions
        self.ans_positions = ans_positions
        self.target_refs = list(target_refs) if target_refs is not None else None
        self.kv_cache_safe = bool(kv_cache_safe)
        self.use_delta_clamp = bool(use_delta_clamp)
        self.record_layer_diffs = bool(record_layer_diffs)

        self.observed_routing: dict[int, dict[str, torch.Tensor]] = {}
        self.observed_routing_ans: dict[int, dict[str, torch.Tensor]] = {}
        self.fired_layers: set[int] = set()
        self.layer_max_abs_diffs: dict[int, float] = {}
        self.layer_max_rel_l2_errs: dict[int, float] = {}
        self.layer_max_off_pos_drifts: dict[int, float] = {}
        self.max_off_pos_drift: float = 0.0

        self._handles: list[Any] = []
        self._prefill_done: set[int] = set()
        self._last_mlp_in: dict[int, torch.Tensor] = {}
        self._last_experts_cap: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._last_router_cap: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}

    def reset(self) -> None:
        self._prefill_done.clear()
        self._last_mlp_in.clear()
        self._last_experts_cap.clear()
        self._last_router_cap.clear()
        self.observed_routing.clear()
        self.observed_routing_ans.clear()
        self.fired_layers.clear()
        self.layer_max_abs_diffs.clear()
        self.layer_max_rel_l2_errs.clear()
        self.layer_max_off_pos_drifts.clear()
        self.max_off_pos_drift = 0.0

    @staticmethod
    def _eval_moe_rows_fp32(
        spec: LayerSpec,
        u_p_fp32: torch.Tensor,  # [B, d_model]
        use_idx: torch.Tensor,  # [B, K]
        use_w: torch.Tensor,  # [B, K]
        *,
        clamped_acts_by_b: Sequence[Mapping[int, torch.Tensor]] | None = None,
        require_all_clamped: bool = False,
        override_shared_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact fp32 MoE output `[B, d_model]` at selected position(s) for `(use_idx, use_w)` and optional act overrides."""
        li = spec.layer_idx
        b_sz, d_model = int(u_p_fp32.shape[0]), int(u_p_fp32.shape[1])
        dev = u_p_fp32.device
        k_top = int(use_idx.shape[1])
        y_out = torch.zeros((b_sz, d_model), device=dev, dtype=torch.float32)

        by_expert_compute: dict[int, list[tuple[int, float]]] = defaultdict(list)
        by_expert_clamped: dict[int, list[tuple[int, float, torch.Tensor]]] = defaultdict(list)

        use_idx_cpu = use_idx.detach().cpu().tolist()
        use_w_cpu = use_w.detach().cpu().tolist()
        for b in range(b_sz):
            c_map = clamped_acts_by_b[b] if clamped_acts_by_b is not None else None
            for s in range(k_top):
                e = int(use_idx_cpu[b][s])
                w_val = float(use_w_cpu[b][s])
                if c_map is not None and (e in c_map):
                    by_expert_clamped[e].append((b, w_val, c_map[e]))
                elif require_all_clamped:
                    avail = sorted(c_map.keys()) if c_map is not None else []
                    raise KeyError(
                        f"Layer {li} b={b}: target expert {e} missing from tgt_expert_acts (available={avail})"
                    )
                else:
                    by_expert_compute[e].append((b, w_val))

        all_active_experts = sorted(set(by_expert_compute.keys()) | set(by_expert_clamped.keys()))
        for e in all_active_experts:
            comp_items = by_expert_compute.get(e, [])
            clamp_items = by_expert_clamped.get(e, [])
            a_parts: list[torch.Tensor] = []
            b_rows: list[int] = []
            w_vals: list[float] = []

            if comp_items:
                c_b_idx = torch.tensor([it[0] for it in comp_items], dtype=torch.long, device=dev)
                a_comp = _compute_experts_act_batch_fp32(spec, e, u_p_fp32.index_select(0, c_b_idx))
                a_parts.append(a_comp)
                b_rows.extend(it[0] for it in comp_items)
                w_vals.extend(it[1] for it in comp_items)

            if clamp_items:
                a_clamp = torch.stack([it[2] for it in clamp_items], dim=0).to(
                    device=dev, dtype=torch.float32
                )
                a_parts.append(a_clamp)
                b_rows.extend(it[0] for it in clamp_items)
                w_vals.extend(it[1] for it in clamp_items)

            a_all = a_parts[0] if len(a_parts) == 1 else torch.cat(a_parts, dim=0)
            down_all = _compute_experts_down_batch_fp32(spec, e, a_all)
            w_t = torch.tensor(w_vals, device=dev, dtype=torch.float32).unsqueeze(-1)
            b_t = torch.tensor(b_rows, device=dev, dtype=torch.long)
            y_out.index_add_(0, b_t, down_all * w_t)

        if spec.shared_expert is not None:
            if override_shared_out is not None:
                y_out = y_out + override_shared_out.to(device=dev, dtype=torch.float32)
            else:
                y_out = y_out + _compute_shared_expert_batch_fp32(spec, u_p_fp32)

        return y_out

    def _compute_clamped_rows_fp32(
        self,
        spec: LayerSpec,
        u_p_fp32: torch.Tensor,  # [M, d_model]
        swap_idx: torch.Tensor,  # [M, K]
        swap_w: torch.Tensor,  # [M, K]
        *,
        slot: str = "subj",
        refs: Sequence[TargetMoERef] | None = None,
    ) -> torch.Tensor:
        """Compute exact clamped MoE output `[M, d_model]` in fp32 for slot `'subj'` or `'ans'`."""
        use_refs = self.target_refs if refs is None else refs
        assert use_refs is not None
        li = spec.layer_idx
        b_sz = int(u_p_fp32.shape[0])
        dev = u_p_fp32.device
        if len(use_refs) != b_sz:
            raise ValueError(
                f"Layer {li} slot={slot}: target_refs len ({len(use_refs)}) != rows ({b_sz})"
            )

        if slot == "subj":
            idx_attr = "top_idx_by_layer"
            w_attr = "top_w_by_layer"
            acts_attr = "expert_acts_by_layer"
            se_attr = "shared_out_by_layer"
        elif slot == "ans":
            idx_attr = "ans_top_idx_by_layer"
            w_attr = "ans_top_w_by_layer"
            acts_attr = "ans_expert_acts_by_layer"
            se_attr = "ans_shared_out_by_layer"
        else:
            raise ValueError(f"Unsupported slot {slot!r}; expected 'subj' or 'ans'")

        if self.mode in ("oracle_router_only", "oracle_both"):
            for bi, ref in enumerate(use_refs):
                if li not in getattr(ref, idx_attr) or li not in getattr(ref, w_attr):
                    raise KeyError(
                        f"Layer {li} b={bi}: TargetMoERef missing {slot!r} routing capture "
                        f"(ensure capture_moe_targets_for_prompts ran with capture_ans=True)"
                    )
            use_idx = torch.stack(
                [getattr(ref, idx_attr)[li] for ref in use_refs], dim=0
            ).to(device=dev, dtype=torch.long)
            use_w = torch.stack(
                [getattr(ref, w_attr)[li] for ref in use_refs], dim=0
            ).to(device=dev, dtype=torch.float32)
        else:
            use_idx = swap_idx.to(device=dev, dtype=torch.long)
            use_w = swap_w.to(device=dev, dtype=torch.float32)

        clamped_acts: list[dict[int, torch.Tensor]] | None = None
        if self.mode in ("oracle_shared_expert_acts_only", "oracle_both"):
            clamped_acts = []
            for bi, ref in enumerate(use_refs):
                amap = getattr(ref, acts_attr)
                if li not in amap:
                    raise KeyError(
                        f"Layer {li} b={bi}: TargetMoERef missing {slot!r} expert_acts capture"
                    )
                clamped_acts.append(amap[li])

        override_se = (
            torch.stack([getattr(ref, se_attr)[li] for ref in use_refs], dim=0)
            if (
                spec.shared_expert is not None
                and self.mode == "oracle_both"
                and all(li in getattr(ref, se_attr) for ref in use_refs)
            )
            else None
        )
        return self._eval_moe_rows_fp32(
            spec,
            u_p_fp32,
            use_idx,
            use_w,
            clamped_acts_by_b=clamped_acts,
            require_all_clamped=(self.mode == "oracle_both"),
            override_shared_out=override_se,
        )

    def attach(self) -> "CausalMoEClampHook":
        if self._handles:
            raise RuntimeError("CausalMoEClampHook already attached")
        self.reset()
        try:
            for l_idx in self.layers:
                spec = self.adapter.get_layer(l_idx)

                def _make_mlp_pre(li: int):
                    def _pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
                        if args and isinstance(args[0], torch.Tensor):
                            self._last_mlp_in[li] = args[0].detach()
                    return _pre

                self._handles.append(spec.mlp_block.register_forward_pre_hook(_make_mlp_pre(l_idx)))

                if spec.experts_format == "fused_3d" and spec.experts is not None:
                    def _make_exp_pre(li: int):
                        def _pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
                            if len(args) >= 3 and isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor):
                                self._last_experts_cap[li] = (args[1].detach(), args[2].detach())
                        return _pre

                    self._handles.append(spec.experts.register_forward_pre_hook(_make_exp_pre(l_idx)))

                if spec.router is not None:
                    def _make_router_post(li: int):
                        def _post(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                            self._last_router_cap[li] = _extract_router_tuple_parts(out)
                        return _post

                    self._handles.append(spec.router.register_forward_hook(_make_router_post(l_idx)))

                def _make_mlp_post(li: int, sp: LayerSpec):
                    def _post(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
                        u_in = self._last_mlp_in.pop(li, None)
                        exp_cap = self._last_experts_cap.pop(li, None)
                        rtr_cap = self._last_router_cap.pop(li, None)

                        is_tuple = isinstance(out, tuple)
                        hs_out = out[0] if is_tuple else out
                        if not isinstance(hs_out, torch.Tensor) or hs_out.ndim != 3:
                            raise RuntimeError(
                                f"CausalMoEClampHook layer {li}: expected 3D Tensor from mlp_block, "
                                f"got {type(hs_out).__name__} with shape {getattr(hs_out, 'shape', None)}"
                            )

                        b_sz, seq_len, _ = hs_out.shape
                        if self.kv_cache_safe and seq_len == 1 and li in self._prefill_done:
                            return None

                        if u_in is None:
                            if inp and isinstance(inp[0], torch.Tensor):
                                u_in = inp[0].detach()
                            else:
                                raise RuntimeError(f"Layer {li}: failed to capture mlp_block input tensor")

                        b_idx = torch.arange(b_sz, device=hs_out.device)
                        u_3d = _reshape_token_tensor_to_3d(u_in, b_sz, seq_len)

                        pos_subj: torch.Tensor | None = None
                        if self.positions is not None:
                            pos_subj = _normalize_positions(self.positions, b_sz, seq_len, hs_out.device)
                            if pos_subj.ndim != 1:
                                raise ValueError(
                                    f"CausalMoEClampHook expects 1 subj position per batch item, got {pos_subj.shape}"
                                )

                        if self.ans_positions is not None:
                            pos_ans = _normalize_positions(self.ans_positions, b_sz, seq_len, hs_out.device)
                            if pos_ans.ndim != 1:
                                raise ValueError(
                                    f"CausalMoEClampHook expects 1 ans position per batch item, got {pos_ans.shape}"
                                )
                        else:
                            pos_ans = torch.full((b_sz,), seq_len - 1, dtype=torch.long, device=hs_out.device)

                        is_prefill = li not in self._prefill_done
                        need_subj = (pos_subj is not None) and (
                            (self.clamp_positions in ("subj", "subj_and_ans")) or is_prefill
                        )
                        need_ans = (self.clamp_positions in ("ans", "subj_and_ans")) or is_prefill

                        u_subj_fp32: torch.Tensor | None = None
                        swap_idx_subj: torch.Tensor | None = None
                        swap_w_subj: torch.Tensor | None = None
                        swap_top1_subj: torch.Tensor | None = None
                        if need_subj:
                            assert pos_subj is not None
                            u_subj_fp32 = u_3d[b_idx, pos_subj].float()
                            swap_idx_subj, swap_w_subj, swap_top1_subj = _resolve_live_routing_at_pos(
                                sp, b_sz, seq_len, pos_subj, u_subj_fp32, exp_cap, rtr_cap
                            )

                        u_ans_fp32: torch.Tensor | None = None
                        swap_idx_ans: torch.Tensor | None = None
                        swap_w_ans: torch.Tensor | None = None
                        swap_top1_ans: torch.Tensor | None = None
                        if need_ans:
                            if (
                                need_subj
                                and pos_subj is not None
                                and torch.equal(pos_ans, pos_subj)
                                and u_subj_fp32 is not None
                                and swap_idx_subj is not None
                                and swap_w_subj is not None
                                and swap_top1_subj is not None
                            ):
                                u_ans_fp32 = u_subj_fp32
                                swap_idx_ans = swap_idx_subj
                                swap_w_ans = swap_w_subj
                                swap_top1_ans = swap_top1_subj
                            else:
                                u_ans_fp32 = u_3d[b_idx, pos_ans].float()
                                swap_idx_ans, swap_w_ans, swap_top1_ans = _resolve_live_routing_at_pos(
                                    sp, b_sz, seq_len, pos_ans, u_ans_fp32, exp_cap, rtr_cap
                                )

                        if is_prefill:
                            if swap_idx_subj is not None and swap_w_subj is not None and swap_top1_subj is not None:
                                self.observed_routing[li] = {
                                    "top_k_index": swap_idx_subj.detach().cpu(),
                                    "top_k_weights": swap_w_subj.detach().cpu(),
                                    "top1_index": swap_top1_subj.detach().cpu(),
                                }
                            if swap_idx_ans is not None and swap_w_ans is not None and swap_top1_ans is not None:
                                self.observed_routing_ans[li] = {
                                    "top_k_index": swap_idx_ans.detach().cpu(),
                                    "top_k_weights": swap_w_ans.detach().cpu(),
                                    "top1_index": swap_top1_ans.detach().cpu(),
                                }

                        self.fired_layers.add(li)
                        self._prefill_done.add(li)
                        if self.mode == "observe_only":
                            # Guaranteed zero-modification passthrough for C00!
                            return None

                        assert self.target_refs is not None
                        hs_mod = hs_out.clone()
                        clamped_mask = torch.zeros((b_sz, seq_len), dtype=torch.bool, device=hs_out.device)

                        def _apply_slot_update(
                            row_b: torch.Tensor,
                            row_pos: torch.Tensor,
                            u_rows: torch.Tensor,
                            s_idx: torch.Tensor,
                            s_w: torch.Tensor,
                            slot_name: str,
                            slot_refs: Sequence[TargetMoERef],
                        ) -> None:
                            recomp_unclamped_fp32 = self._eval_moe_rows_fp32(sp, u_rows, s_idx, s_w)
                            recomp_clamped_fp32 = self._compute_clamped_rows_fp32(
                                sp, u_rows, s_idx, s_w, slot=slot_name, refs=slot_refs
                            )
                            if self.record_layer_diffs:
                                orig_p_fp32 = hs_out[row_b, row_pos].detach().float()
                                raw_err = recomp_unclamped_fp32 - orig_p_fp32
                                abs_d = float(raw_err.abs().max().item())
                                rel_l2 = float(
                                    (
                                        torch.linalg.norm(raw_err, dim=-1)
                                        / torch.linalg.norm(orig_p_fp32, dim=-1).clamp_min(1e-8)
                                    ).max().item()
                                )
                                self.layer_max_abs_diffs[li] = max(self.layer_max_abs_diffs.get(li, 0.0), abs_d)
                                self.layer_max_rel_l2_errs[li] = max(
                                    self.layer_max_rel_l2_errs.get(li, 0.0), rel_l2
                                )
                            if self.use_delta_clamp:
                                # Exact residual delta-clamp: eliminates bf16/fp32 recompute drift when clamped==unclamped!
                                delta_fp32 = recomp_clamped_fp32 - recomp_unclamped_fp32
                                hs_mod[row_b, row_pos] = hs_out[row_b, row_pos] + delta_fp32.to(hs_out.dtype)
                            else:
                                hs_mod[row_b, row_pos] = recomp_clamped_fp32.to(hs_out.dtype)

                        if self.clamp_positions in ("subj", "subj_and_ans"):
                            assert (
                                pos_subj is not None
                                and u_subj_fp32 is not None
                                and swap_idx_subj is not None
                                and swap_w_subj is not None
                            )
                            _apply_slot_update(
                                b_idx,
                                pos_subj,
                                u_subj_fp32,
                                swap_idx_subj,
                                swap_w_subj,
                                "subj",
                                self.target_refs,
                            )
                            clamped_mask[b_idx, pos_subj] = True

                        if self.clamp_positions == "ans":
                            assert (
                                u_ans_fp32 is not None
                                and swap_idx_ans is not None
                                and swap_w_ans is not None
                            )
                            _apply_slot_update(
                                b_idx,
                                pos_ans,
                                u_ans_fp32,
                                swap_idx_ans,
                                swap_w_ans,
                                "ans",
                                self.target_refs,
                            )
                            clamped_mask[b_idx, pos_ans] = True
                        elif self.clamp_positions == "subj_and_ans":
                            assert (
                                pos_subj is not None
                                and u_ans_fp32 is not None
                                and swap_idx_ans is not None
                                and swap_w_ans is not None
                            )
                            # CRITICAL INVARIANT — ZERO DOUBLE-CLAMPING:
                            # If pos_ans[b] == pos_subj[b], clamp ONLY ONCE via the "subj" slot above!
                            distinct_b = torch.nonzero(pos_ans != pos_subj, as_tuple=False).reshape(-1)
                            if distinct_b.numel() > 0:
                                distinct_list = distinct_b.detach().cpu().tolist()
                                pos_ans_d = pos_ans.index_select(0, distinct_b)
                                _apply_slot_update(
                                    distinct_b,
                                    pos_ans_d,
                                    u_ans_fp32.index_select(0, distinct_b),
                                    swap_idx_ans.index_select(0, distinct_b),
                                    swap_w_ans.index_select(0, distinct_b),
                                    "ans",
                                    [self.target_refs[b] for b in distinct_list],
                                )
                                clamped_mask[distinct_b, pos_ans_d] = True

                        if self.record_layer_diffs:
                            off_mask = ~clamped_mask
                            if bool(off_mask.any().item()):
                                off_drift = float((hs_mod[off_mask] - hs_out[off_mask]).abs().max().item())
                            else:
                                off_drift = 0.0
                            self.layer_max_off_pos_drifts[li] = max(
                                self.layer_max_off_pos_drifts.get(li, 0.0), off_drift
                            )
                            self.max_off_pos_drift = max(self.max_off_pos_drift, off_drift)

                        return (hs_mod, *out[1:]) if is_tuple else hs_mod

                    return _post

                self._handles.append(spec.mlp_block.register_forward_hook(_make_mlp_post(l_idx, spec)))
        except Exception:
            self.remove()
            raise
        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()
        self._last_mlp_in.clear()
        self._last_experts_cap.clear()
        self._last_router_cap.clear()

    def __enter__(self) -> "CausalMoEClampHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


# ---------------------------------------------------------------------------
# Clean Target Reference MoE Capture & G_MOE_PARITY Self-Check
# ---------------------------------------------------------------------------


def _capture_moe_slot_at_pos(
    sp: LayerSpec,
    b_sz: int,
    seq_len: int,
    pos_dev: torch.Tensor,
    u_3d: torch.Tensor,
    exp_cap: tuple[torch.Tensor, torch.Tensor] | None,
    rtr_cap: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[int, torch.Tensor]], torch.Tensor | None]:
    """Capture `(idx_cpu, w_cpu, top1_cpu, acts_per_b, se_cpu)` at token position `pos_dev [B]`."""
    b_idx = torch.arange(b_sz, device=pos_dev.device)
    u_p_fp32 = u_3d[b_idx, pos_dev].float()
    idx_p, w_p, top1_p = _resolve_live_routing_at_pos(
        sp, b_sz, seq_len, pos_dev, u_p_fp32, exp_cap, rtr_cap
    )
    idx_cpu = idx_p.detach().cpu()
    w_cpu = w_p.detach().cpu()
    top1_cpu = top1_p.detach().cpu()
    acts_per_b: list[dict[int, torch.Tensor]] = [{} for _ in range(b_sz)]

    by_e: dict[int, list[int]] = defaultdict(list)
    idx_list = idx_cpu.tolist()
    for b in range(b_sz):
        for e in idx_list[b]:
            by_e[int(e)].append(b)
    for e, b_rows in by_e.items():
        uniq_b = sorted(set(b_rows))
        b_t = torch.tensor(uniq_b, dtype=torch.long, device=u_p_fp32.device)
        a_e = _compute_experts_act_batch_fp32(sp, e, u_p_fp32.index_select(0, b_t)).detach().cpu()
        for j, b in enumerate(uniq_b):
            acts_per_b[b][e] = a_e[j]

    se_cpu: torch.Tensor | None = None
    if sp.shared_expert is not None:
        se_cpu = _compute_shared_expert_batch_fp32(sp, u_p_fp32).detach().cpu()

    return idx_cpu, w_cpu, top1_cpu, acts_per_b, se_cpu


@torch.no_grad()
def capture_moe_targets_for_prompts(
    adapter: ModelAdapter,
    prompt_ids_list: Sequence[list[int]],
    subj_pos_list: Sequence[int],
    layers: Sequence[int],
    *,
    batch_size: int = 16,
    device: torch.device,
    capture_ans: bool = True,
    ans_pos_list: Sequence[int] | None = None,
) -> list[TargetMoERef]:
    """Capture clean target `(top_idx, top_w, top1, expert_acts[K])` at `p_subj` (and `t_ans`) in ONE forward pass."""
    moe_layers = [int(l) for l in layers if adapter.get_layer(int(l)).is_moe]
    n = len(prompt_ids_list)
    if ans_pos_list is not None:
        if len(ans_pos_list) != n:
            raise ValueError(f"ans_pos_list len ({len(ans_pos_list)}) != prompt_ids_list len ({n})")
        capture_ans = True
    refs: list[TargetMoERef | None] = [None] * n

    by_len: dict[int, list[int]] = defaultdict(list)
    for i, ids in enumerate(prompt_ids_list):
        by_len[len(ids)].append(i)

    # Register lightweight capture hooks on all `moe_layers` once.
    last_mlp_in: dict[int, torch.Tensor] = {}
    last_exp_cap: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    last_rtr_cap: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}
    SlotCap = tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[int, torch.Tensor]], torch.Tensor | None]
    batch_capture: dict[int, tuple[SlotCap, SlotCap | None]] = {}
    current_pos_holder: dict[str, torch.Tensor | None] = {"pos": None, "ans_pos": None}
    handles: list[Any] = []

    try:
        for l_idx in moe_layers:
            spec = adapter.get_layer(l_idx)

            def _mk_mlp_pre(li: int):
                def _pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
                    if args and isinstance(args[0], torch.Tensor):
                        last_mlp_in[li] = args[0].detach()
                return _pre

            handles.append(spec.mlp_block.register_forward_pre_hook(_mk_mlp_pre(l_idx)))

            if spec.experts_format == "fused_3d" and spec.experts is not None:
                def _mk_exp_pre(li: int):
                    def _pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
                        if len(args) >= 3 and isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor):
                            last_exp_cap[li] = (args[1].detach(), args[2].detach())
                    return _pre

                handles.append(spec.experts.register_forward_pre_hook(_mk_exp_pre(l_idx)))

            if spec.router is not None:
                def _mk_rtr_post(li: int):
                    def _post(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                        last_rtr_cap[li] = _extract_router_tuple_parts(out)
                    return _post

                handles.append(spec.router.register_forward_hook(_mk_rtr_post(l_idx)))

            def _mk_mlp_post(li: int, sp: LayerSpec):
                def _post(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                    u_in = last_mlp_in.pop(li, None)
                    exp_cap = last_exp_cap.pop(li, None)
                    rtr_cap = last_rtr_cap.pop(li, None)
                    pos_t = current_pos_holder["pos"]
                    if pos_t is None or u_in is None:
                        return
                    hs_out = out[0] if isinstance(out, tuple) else out
                    b_sz, seq_len, _ = hs_out.shape
                    pos_dev = _normalize_positions(pos_t, b_sz, seq_len, hs_out.device)
                    u_3d = _reshape_token_tensor_to_3d(u_in, b_sz, seq_len)

                    subj_cap = _capture_moe_slot_at_pos(sp, b_sz, seq_len, pos_dev, u_3d, exp_cap, rtr_cap)
                    ans_cap: SlotCap | None = None
                    if capture_ans:
                        ans_raw = current_pos_holder["ans_pos"]
                        if ans_raw is not None:
                            ans_dev = _normalize_positions(ans_raw, b_sz, seq_len, hs_out.device)
                        else:
                            ans_dev = torch.full((b_sz,), seq_len - 1, dtype=torch.long, device=hs_out.device)
                        if torch.equal(ans_dev, pos_dev):
                            ans_cap = subj_cap
                        else:
                            ans_cap = _capture_moe_slot_at_pos(sp, b_sz, seq_len, ans_dev, u_3d, exp_cap, rtr_cap)

                    batch_capture[li] = (subj_cap, ans_cap)
                return _post

            handles.append(spec.mlp_block.register_forward_hook(_mk_mlp_post(l_idx, spec)))

        was_training = adapter.model.training
        adapter.model.eval()
        try:
            for _slen, indices in by_len.items():
                for start in range(0, len(indices), batch_size):
                    chunk = indices[start : start + batch_size]
                    inp = torch.tensor([prompt_ids_list[i] for i in chunk], dtype=torch.long, device=device)
                    pos_t = torch.tensor([int(subj_pos_list[i]) for i in chunk], dtype=torch.long, device=device)
                    ans_t = (
                        torch.tensor([int(ans_pos_list[i]) for i in chunk], dtype=torch.long, device=device)
                        if ans_pos_list is not None
                        else None
                    )
                    batch_capture.clear()
                    current_pos_holder["pos"] = pos_t
                    current_pos_holder["ans_pos"] = ans_t
                    _call_model_forward(adapter.model, inp, use_cache=False)
                    current_pos_holder["pos"] = None
                    current_pos_holder["ans_pos"] = None

                    for bi, orig_i in enumerate(chunk):
                        t_idx: dict[int, torch.Tensor] = {}
                        t_w: dict[int, torch.Tensor] = {}
                        t_top1: dict[int, int] = {}
                        t_acts: dict[int, dict[int, torch.Tensor]] = {}
                        t_se: dict[int, torch.Tensor] = {}
                        a_idx: dict[int, torch.Tensor] = {}
                        a_w: dict[int, torch.Tensor] = {}
                        a_top1: dict[int, int] = {}
                        a_acts: dict[int, dict[int, torch.Tensor]] = {}
                        a_se: dict[int, torch.Tensor] = {}
                        for li in moe_layers:
                            subj_cap, ans_cap = batch_capture[li]
                            idx_c, w_c, top1_c, acts_b, se_c = subj_cap
                            t_idx[li] = idx_c[bi]
                            t_w[li] = w_c[bi]
                            t_top1[li] = int(top1_c[bi].item())
                            t_acts[li] = acts_b[bi]
                            if se_c is not None:
                                t_se[li] = se_c[bi]
                            if ans_cap is not None:
                                a_idx_c, a_w_c, a_top1_c, a_acts_b, a_se_c = ans_cap
                                a_idx[li] = a_idx_c[bi]
                                a_w[li] = a_w_c[bi]
                                a_top1[li] = int(a_top1_c[bi].item())
                                a_acts[li] = a_acts_b[bi]
                                if a_se_c is not None:
                                    a_se[li] = a_se_c[bi]
                        refs[orig_i] = TargetMoERef(
                            top_idx_by_layer=t_idx,
                            top_w_by_layer=t_w,
                            top1_by_layer=t_top1,
                            expert_acts_by_layer=t_acts,
                            shared_out_by_layer=t_se,
                            ans_top_idx_by_layer=a_idx,
                            ans_top_w_by_layer=a_w,
                            ans_top1_by_layer=a_top1,
                            ans_expert_acts_by_layer=a_acts,
                            ans_shared_out_by_layer=a_se,
                        )
        finally:
            if was_training:
                adapter.model.train()
    finally:
        for h in reversed(handles):
            h.remove()
        last_mlp_in.clear()
        last_exp_cap.clear()
        last_rtr_cap.clear()

    return [r for r in refs if r is not None]


@torch.no_grad()
def run_g_moe_parity_check(
    adapter: ModelAdapter,
    tokenizer: Any,
    test_facts: Sequence[FactRecord],
    post_layers: Sequence[int],
    *,
    device: torch.device,
    n_prompts: int = 3,
    check_dual_pos: bool = False,
) -> dict[str, Any]:
    """Mandatory G_MOE_PARITY self-check (Lesson #4 — Bit-Exact MoE Forward Parity + EXP-5b Dual-Pos).

    Verifies BOTH:
      (a) Raw per-layer recompute accuracy on EVERY `l in moe_post_layers`:
          compares `recomp_unclamped_fp32` vs `orig_out.float()` at `[b, p_subj]` (and `[b, t_ans]`
          when `check_dual_pos=True`), asserting `max_rel_l2_err < 2e-2` in bf16 (`< 1e-4` in fp32)
          AND `fired_layers == set(moe_post_layers)`.
      (b) End-to-end delta-clamped self-clamp logit parity:
          compares `B=1` hooked vs `B=1` unhooked across ALL 3 clamp modes (`oracle_both`,
          `oracle_router_only`, `oracle_shared_expert_acts_only`) AND `B=2` hooked vs `B=2` unhooked,
          asserting `max_abs_logit_diff < 1e-4` (fp32) / `< 1e-3` (bf16).
      (c) Secondary raw-replacement (`use_delta_clamp=False`) end-to-end check on `oracle_both`,
          asserting `raw_recomp_mean_abs_logit_diff < 5e-2` (bf16) / `< 1e-4` (fp32) and
          `raw_recomp_top1_match_rate == 1.0`.
      (d) When `check_dual_pos=True`, ALSO verifies `clamp_positions="subj_and_ans"` across `B=1` &
          `B=2`, all 3 clamp modes, `all_layers_fired == True`, `off_pos_max_drift == 0.0` (both
          internal across all layers AND external unhooked-vs-hooked perturbation test at layer 0!),
          raw replacement, and dual-pos KV-cache equivalence.
    """
    moe_post_layers = [int(l) for l in post_layers if adapter.get_layer(int(l)).is_moe]
    if not moe_post_layers:
        raise RuntimeError(f"G_MOE_PARITY: no MoE layers found in post_layers={list(post_layers)}")
    expected_layer_set = set(moe_post_layers)

    sample_facts = list(test_facts[: max(1, min(int(n_prompts), len(test_facts)))])
    prompt_ids_list: list[list[int]] = []
    subj_pos_list: list[int] = []
    ans_pos_list: list[int] = []
    for f in sample_facts:
        prompt, span = f.get_prompt_and_span("T0")
        p_subj = locate_subject_last_token(tokenizer, prompt, f.subj, char_span=span)
        ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        prompt_ids_list.append(ids)
        subj_pos_list.append(p_subj)
        ans_pos_list.append(len(ids) - 1)

    model = adapter.model
    model_dtype = next(model.parameters()).dtype
    is_fp32 = model_dtype == torch.float32
    delta_logit_tol = 1e-4 if is_fp32 else 1e-3
    raw_rel_l2_tol = 1e-4 if is_fp32 else 2e-2
    raw_mean_logit_tol = 1e-4 if is_fp32 else max(5e-2, 3e-3 * len(moe_post_layers))

    # 1. Capture clean self-references across all `moe_post_layers` (capturing BOTH p_subj and t_ans in one pass!).
    self_refs = capture_moe_targets_for_prompts(
        adapter,
        prompt_ids_list,
        subj_pos_list,
        moe_post_layers,
        batch_size=1,
        device=device,
        capture_ans=True,
    )

    # 2. Collect unhooked baseline logits for B=1 prompts AND for B=2 duplicated prompt 0.
    base_logits_list: list[torch.Tensor] = []
    for ids in prompt_ids_list:
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = _call_model_forward(model, inp, use_cache=False)
        logits = out.logits if hasattr(out, "logits") else out[0]
        base_logits_list.append(logits[:, -1, :].detach().float().cpu())

    b2_inp = torch.tensor([prompt_ids_list[0], prompt_ids_list[0]], dtype=torch.long, device=device)
    out_b2_base = _call_model_forward(model, b2_inp, use_cache=False)
    base_logits_b2 = (out_b2_base.logits if hasattr(out_b2_base, "logits") else out_b2_base[0])[:, -1, :].detach().float().cpu()

    # 3. Verify all 3 active clamp modes (`subj`) with exact residual delta-clamp + per-layer raw recompute check.
    mode_reports: dict[str, Any] = {}
    worst_delta_logit_diff = 0.0
    worst_layer_abs_diffs: dict[int, float] = {}
    worst_layer_rel_l2_errs: dict[int, float] = {}
    all_layers_fired = True

    for mode in ("oracle_both", "oracle_router_only", "oracle_shared_expert_acts_only"):
        max_abs = 0.0
        mean_abs_vals: list[float] = []
        max_rel = 0.0
        top1_matches = 0
        layer_abs_acc: dict[int, float] = {}
        layer_rel_l2_acc: dict[int, float] = {}

        for i, ids in enumerate(prompt_ids_list):
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            with CausalMoEClampHook(
                adapter,
                moe_post_layers,
                mode=mode,
                positions=[subj_pos_list[i]],
                target_refs=[self_refs[i]],
                clamp_positions="subj",
                kv_cache_safe=False,
                use_delta_clamp=True,
                record_layer_diffs=True,
            ) as hk:
                out = _call_model_forward(model, inp, use_cache=False)
                logits = (out.logits if hasattr(out, "logits") else out[0])[:, -1, :].detach().float().cpu()
                if hk.fired_layers != expected_layer_set:
                    all_layers_fired = False
                    raise RuntimeError(
                        f"[G_MOE_PARITY FAILED] Mode {mode} prompt {i}: fired_layers={sorted(hk.fired_layers)} "
                        f"!= expected moe_post_layers={sorted(expected_layer_set)}"
                    )
                for li, ld in hk.layer_max_abs_diffs.items():
                    layer_abs_acc[li] = max(layer_abs_acc.get(li, 0.0), ld)
                for li, lr in hk.layer_max_rel_l2_errs.items():
                    layer_rel_l2_acc[li] = max(layer_rel_l2_acc.get(li, 0.0), lr)

            diff_vec = (logits - base_logits_list[i]).abs()
            d_max = float(diff_vec.max().item())
            d_mean = float(diff_vec.mean().item())
            base_scale = float(base_logits_list[i].abs().max().clamp_min(1e-8).item())
            d_rel = d_max / base_scale
            max_abs = max(max_abs, d_max)
            mean_abs_vals.append(d_mean)
            max_rel = max(max_rel, d_rel)
            if int(logits.argmax(dim=-1).item()) == int(base_logits_list[i].argmax(dim=-1).item()):
                top1_matches += 1

        worst_delta_logit_diff = max(worst_delta_logit_diff, max_abs)
        for li, ld in layer_abs_acc.items():
            worst_layer_abs_diffs[li] = max(worst_layer_abs_diffs.get(li, 0.0), ld)
        for li, lr in layer_rel_l2_acc.items():
            worst_layer_rel_l2_errs[li] = max(worst_layer_rel_l2_errs.get(li, 0.0), lr)

        mode_reports[mode] = {
            "max_abs_logit_diff": max_abs,
            "mean_abs_logit_diff": float(np.mean(mean_abs_vals)),
            "max_rel_logit_diff": max_rel,
            "top1_exact_match": f"{top1_matches}/{len(prompt_ids_list)}",
            "max_layer_raw_recomp_abs_diff": max(layer_abs_acc.values()) if layer_abs_acc else 0.0,
            "max_layer_raw_recomp_rel_l2_err": max(layer_rel_l2_acc.values()) if layer_rel_l2_acc else 0.0,
        }

    # 4. Batched B=2 check: capture refs at B=2 and compare B=2 hooked strictly against B=2 unhooked (`base_logits_b2`)!
    self_refs_b2 = capture_moe_targets_for_prompts(
        adapter,
        [prompt_ids_list[0], prompt_ids_list[0]],
        [subj_pos_list[0], subj_pos_list[0]],
        moe_post_layers,
        batch_size=2,
        device=device,
        capture_ans=True,
    )
    with CausalMoEClampHook(
        adapter,
        moe_post_layers,
        mode="oracle_both",
        positions=[subj_pos_list[0], subj_pos_list[0]],
        target_refs=self_refs_b2,
        clamp_positions="subj",
        kv_cache_safe=False,
        use_delta_clamp=True,
    ) as hk_b2:
        out_b2 = _call_model_forward(model, b2_inp, use_cache=False)
        logits_b2 = (out_b2.logits if hasattr(out_b2, "logits") else out_b2[0])[:, -1, :].detach().float().cpu()
        if hk_b2.fired_layers != expected_layer_set:
            raise RuntimeError(
                f"[G_MOE_PARITY FAILED] B=2 check fired_layers={sorted(hk_b2.fired_layers)} "
                f"!= expected={sorted(expected_layer_set)}"
            )
    b2_diff = float((logits_b2 - base_logits_b2).abs().max().item())
    worst_delta_logit_diff = max(worst_delta_logit_diff, b2_diff)

    # 5. Secondary raw-replacement (`use_delta_clamp=False`) end-to-end sanity check on all 3 prompts.
    raw_recomp_max_abs = 0.0
    raw_recomp_mean_abs_vals: list[float] = []
    raw_recomp_top1_hits = 0
    for i, ids in enumerate(prompt_ids_list):
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with CausalMoEClampHook(
            adapter,
            moe_post_layers,
            mode="oracle_both",
            positions=[subj_pos_list[i]],
            target_refs=[self_refs[i]],
            clamp_positions="subj",
            kv_cache_safe=False,
            use_delta_clamp=False,
        ):
            out_raw = _call_model_forward(model, inp, use_cache=False)
            logits_raw = (out_raw.logits if hasattr(out_raw, "logits") else out_raw[0])[:, -1, :].detach().float().cpu()
        dv = (logits_raw - base_logits_list[i]).abs()
        raw_recomp_max_abs = max(raw_recomp_max_abs, float(dv.max().item()))
        raw_recomp_mean_abs_vals.append(float(dv.mean().item()))
        if int(logits_raw.argmax(dim=-1).item()) == int(base_logits_list[i].argmax(dim=-1).item()):
            raw_recomp_top1_hits += 1
    raw_recomp_mean_abs = float(np.mean(raw_recomp_mean_abs_vals))
    raw_recomp_top1_rate = float(raw_recomp_top1_hits / len(prompt_ids_list))

    # 6. KV-cache greedy equivalence check on prompt 0 (3 steps; no broad except hiding hook bugs!).
    supports_kv_cache = False
    kv_parity_max_diff: float | None = None
    kv_dual_parity_max_diff: float | None = None

    def _run_kv_parity_once(clamp_pos_arg: str) -> tuple[bool, float]:
        inp0 = torch.tensor([prompt_ids_list[0]], dtype=torch.long, device=device)
        toks_uncached: list[int] = []
        logits_uncached_last: torch.Tensor | None = None
        cur_u = inp0.clone()
        with CausalMoEClampHook(
            adapter,
            moe_post_layers,
            mode="oracle_both",
            positions=[subj_pos_list[0]],
            ans_positions=[ans_pos_list[0]],
            clamp_positions=clamp_pos_arg,
            target_refs=[self_refs[0]],
            kv_cache_safe=False,
            use_delta_clamp=True,
        ):
            for _step in range(3):
                ou = _call_model_forward(model, cur_u, use_cache=False)
                lu = ou.logits[:, -1, :].detach().float().cpu()
                nt = int(lu.argmax(dim=-1).item())
                toks_uncached.append(nt)
                logits_uncached_last = lu
                cur_u = torch.cat([cur_u, torch.tensor([[nt]], dtype=torch.long, device=device)], dim=-1)

        toks_cached: list[int] = []
        logits_cached_last: torch.Tensor | None = None
        with CausalMoEClampHook(
            adapter,
            moe_post_layers,
            mode="oracle_both",
            positions=[subj_pos_list[0]],
            ans_positions=[ans_pos_list[0]],
            clamp_positions=clamp_pos_arg,
            target_refs=[self_refs[0]],
            kv_cache_safe=True,
            use_delta_clamp=True,
        ):
            oc = _call_model_forward(model, inp0, use_cache=True)
            past_kv = oc.past_key_values
            for _step in range(3):
                lc = oc.logits[:, -1, :].detach().float().cpu()
                nt = int(lc.argmax(dim=-1).item())
                toks_cached.append(nt)
                logits_cached_last = lc
                if _step < 2:
                    oc = _call_model_forward(
                        model,
                        torch.tensor([[nt]], dtype=torch.long, device=device),
                        use_cache=True,
                        past_key_values=past_kv,
                    )
                    past_kv = oc.past_key_values

        assert logits_uncached_last is not None and logits_cached_last is not None
        diff_v = float((logits_cached_last - logits_uncached_last).abs().max().item())
        kv_tol = 1e-4 if is_fp32 else 1e-1
        return bool(toks_cached == toks_uncached and diff_v < kv_tol), diff_v

    if _model_accepts_use_cache(model):
        inp0 = torch.tensor([prompt_ids_list[0]], dtype=torch.long, device=device)
        out_probe = _call_model_forward(model, inp0, use_cache=True)
        if getattr(out_probe, "past_key_values", None) is not None:
            supports_kv_cache, kv_parity_max_diff = _run_kv_parity_once("subj")

    # 7. Dual-Position `[p_subj, t_ans]` Verification (mandatory when `check_dual_pos=True`)
    dual_pos_report: dict[str, Any] | None = None
    dual_pos_passed = True
    if check_dual_pos:
        dual_mode_reports: dict[str, Any] = {}
        dual_b2_mode_diffs: dict[str, float] = {}
        dual_worst_delta = 0.0
        dual_worst_layer_rel_l2 = 0.0
        dual_worst_off_pos_drift = 0.0
        dual_all_layers_fired = True

        for mode in ("oracle_both", "oracle_router_only", "oracle_shared_expert_acts_only"):
            d_max_abs = 0.0
            d_mean_vals: list[float] = []
            d_top1_hits = 0
            d_layer_rel = 0.0
            d_off_drift = 0.0

            for i, ids in enumerate(prompt_ids_list):
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                with CausalMoEClampHook(
                    adapter,
                    moe_post_layers,
                    mode=mode,
                    positions=[subj_pos_list[i]],
                    ans_positions=[ans_pos_list[i]],
                    clamp_positions="subj_and_ans",
                    target_refs=[self_refs[i]],
                    kv_cache_safe=False,
                    use_delta_clamp=True,
                    record_layer_diffs=True,
                ) as hk_d:
                    out_d = _call_model_forward(model, inp, use_cache=False)
                    logits_d = (out_d.logits if hasattr(out_d, "logits") else out_d[0])[:, -1, :].detach().float().cpu()
                    if hk_d.fired_layers != expected_layer_set:
                        dual_all_layers_fired = False
                        raise RuntimeError(
                            f"[G_MOE_PARITY DUAL-POS FAILED] B=1 mode={mode} prompt={i}: "
                            f"fired_layers={sorted(hk_d.fired_layers)} != expected={sorted(expected_layer_set)}"
                        )
                    if hk_d.layer_max_rel_l2_errs:
                        d_layer_rel = max(d_layer_rel, max(hk_d.layer_max_rel_l2_errs.values()))
                    d_off_drift = max(d_off_drift, hk_d.max_off_pos_drift)

                dv = (logits_d - base_logits_list[i]).abs()
                d_max_abs = max(d_max_abs, float(dv.max().item()))
                d_mean_vals.append(float(dv.mean().item()))
                if int(logits_d.argmax(dim=-1).item()) == int(base_logits_list[i].argmax(dim=-1).item()):
                    d_top1_hits += 1

            # B=2 check for EVERY dual-pos mode against `base_logits_b2`!
            with CausalMoEClampHook(
                adapter,
                moe_post_layers,
                mode=mode,
                positions=[subj_pos_list[0], subj_pos_list[0]],
                ans_positions=[ans_pos_list[0], ans_pos_list[0]],
                clamp_positions="subj_and_ans",
                target_refs=self_refs_b2,
                kv_cache_safe=False,
                use_delta_clamp=True,
                record_layer_diffs=True,
            ) as hk_d2:
                out_d2 = _call_model_forward(model, b2_inp, use_cache=False)
                logits_d2 = (out_d2.logits if hasattr(out_d2, "logits") else out_d2[0])[:, -1, :].detach().float().cpu()
                if hk_d2.fired_layers != expected_layer_set:
                    dual_all_layers_fired = False
                    raise RuntimeError(
                        f"[G_MOE_PARITY DUAL-POS FAILED] B=2 mode={mode}: "
                        f"fired_layers={sorted(hk_d2.fired_layers)} != expected={sorted(expected_layer_set)}"
                    )
                if hk_d2.layer_max_rel_l2_errs:
                    d_layer_rel = max(d_layer_rel, max(hk_d2.layer_max_rel_l2_errs.values()))
                d_off_drift = max(d_off_drift, hk_d2.max_off_pos_drift)

            d2_diff = float((logits_d2 - base_logits_b2).abs().max().item())
            dual_b2_mode_diffs[mode] = d2_diff
            dual_worst_delta = max(dual_worst_delta, d_max_abs, d2_diff)
            dual_worst_layer_rel_l2 = max(dual_worst_layer_rel_l2, d_layer_rel)
            dual_worst_off_pos_drift = max(dual_worst_off_pos_drift, d_off_drift)

            dual_mode_reports[mode] = {
                "b1_max_abs_logit_diff": d_max_abs,
                "b1_mean_abs_logit_diff": float(np.mean(d_mean_vals)),
                "b1_top1_exact_match": f"{d_top1_hits}/{len(prompt_ids_list)}",
                "b2_max_abs_logit_diff": d2_diff,
                "max_layer_raw_recomp_rel_l2_err": d_layer_rel,
                "max_off_pos_drift": d_off_drift,
            }

        # Raw replacement (`use_delta_clamp=False`) for `subj_and_ans`
        dual_raw_max_abs = 0.0
        dual_raw_mean_vals: list[float] = []
        dual_raw_top1_hits = 0
        for i, ids in enumerate(prompt_ids_list):
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            with CausalMoEClampHook(
                adapter,
                moe_post_layers,
                mode="oracle_both",
                positions=[subj_pos_list[i]],
                ans_positions=[ans_pos_list[i]],
                clamp_positions="subj_and_ans",
                target_refs=[self_refs[i]],
                kv_cache_safe=False,
                use_delta_clamp=False,
            ):
                out_dr = _call_model_forward(model, inp, use_cache=False)
                logits_dr = (out_dr.logits if hasattr(out_dr, "logits") else out_dr[0])[:, -1, :].detach().float().cpu()
            dv = (logits_dr - base_logits_list[i]).abs()
            dual_raw_max_abs = max(dual_raw_max_abs, float(dv.max().item()))
            dual_raw_mean_vals.append(float(dv.mean().item()))
            if int(logits_dr.argmax(dim=-1).item()) == int(base_logits_list[i].argmax(dim=-1).item()):
                dual_raw_top1_hits += 1
        dual_raw_mean_abs = float(np.mean(dual_raw_mean_vals))
        dual_raw_top1_rate = float(dual_raw_top1_hits / len(prompt_ids_list))

        # External non-zero perturbation off-position drift check at first MoE post-layer!
        first_l = moe_post_layers[0]
        first_spec = adapter.get_layer(first_l)
        inp0 = torch.tensor([prompt_ids_list[0]], dtype=torch.long, device=device)
        orig_l0_buf: dict[str, torch.Tensor] = {}

        def _cap_orig_l0(mod: nn.Module, inp_a: Any, out_a: Any) -> None:
            hs = out_a[0] if isinstance(out_a, tuple) else out_a
            orig_l0_buf["val"] = hs.detach().clone()

        h_orig = first_spec.mlp_block.register_forward_hook(_cap_orig_l0)
        try:
            _call_model_forward(model, inp0, use_cache=False)
        finally:
            h_orig.remove()
        orig_l0 = orig_l0_buf["val"]

        ref0 = self_refs[0]
        pert_subj_acts = {
            e: (a * 1.5 + 0.25) for e, a in ref0.expert_acts_by_layer[first_l].items()
        }
        pert_ans_acts = {
            e: (a * 1.5 - 0.25) for e, a in ref0.ans_expert_acts_by_layer[first_l].items()
        }
        pert_ref = TargetMoERef(
            top_idx_by_layer={first_l: ref0.top_idx_by_layer[first_l]},
            top_w_by_layer={first_l: ref0.top_w_by_layer[first_l]},
            top1_by_layer={first_l: ref0.top1_by_layer[first_l]},
            expert_acts_by_layer={first_l: pert_subj_acts},
            shared_out_by_layer=(
                {first_l: ref0.shared_out_by_layer[first_l]} if first_l in ref0.shared_out_by_layer else {}
            ),
            ans_top_idx_by_layer={first_l: ref0.ans_top_idx_by_layer[first_l]},
            ans_top_w_by_layer={first_l: ref0.ans_top_w_by_layer[first_l]},
            ans_top1_by_layer={first_l: ref0.ans_top1_by_layer[first_l]},
            ans_expert_acts_by_layer={first_l: pert_ans_acts},
            ans_shared_out_by_layer=(
                {first_l: ref0.ans_shared_out_by_layer[first_l]}
                if first_l in ref0.ans_shared_out_by_layer
                else {}
            ),
        )
        mod_l0_buf: dict[str, torch.Tensor] = {}

        def _cap_mod_l0(mod: nn.Module, inp_a: Any, out_a: Any) -> None:
            hs = out_a[0] if isinstance(out_a, tuple) else out_a
            mod_l0_buf["val"] = hs.detach().clone()

        with CausalMoEClampHook(
            adapter,
            [first_l],
            mode="oracle_both",
            positions=[subj_pos_list[0]],
            ans_positions=[ans_pos_list[0]],
            clamp_positions="subj_and_ans",
            target_refs=[pert_ref],
            kv_cache_safe=False,
            use_delta_clamp=True,
            record_layer_diffs=True,
        ) as hk_ext:
            # Registered AFTER CausalMoEClampHook so it observes the hook-modified output directly!
            h_mod = first_spec.mlp_block.register_forward_hook(_cap_mod_l0)
            try:
                _call_model_forward(model, inp0, use_cache=False)
            finally:
                h_mod.remove()
            dual_worst_off_pos_drift = max(dual_worst_off_pos_drift, hk_ext.max_off_pos_drift)

        mod_l0 = mod_l0_buf["val"]
        seq_t = int(orig_l0.shape[1])
        p_s0 = subj_pos_list[0]
        p_a0 = ans_pos_list[0]
        off_indices = [t for t in range(seq_t) if t not in (p_s0, p_a0)]
        ext_off_pos_drift = (
            float((mod_l0[0, off_indices] - orig_l0[0, off_indices]).abs().max().item())
            if off_indices
            else 0.0
        )
        ext_subj_delta = float((mod_l0[0, p_s0] - orig_l0[0, p_s0]).abs().max().item())
        ext_ans_delta = float((mod_l0[0, p_a0] - orig_l0[0, p_a0]).abs().max().item())

        # Also verify `clamp_positions="ans"` parity directly (covers `C01_ans_only` path!)
        with CausalMoEClampHook(
            adapter,
            moe_post_layers,
            mode="oracle_shared_expert_acts_only",
            positions=[subj_pos_list[0]],
            ans_positions=[ans_pos_list[0]],
            clamp_positions="ans",
            target_refs=[self_refs[0]],
            kv_cache_safe=False,
            use_delta_clamp=True,
        ) as hk_ans:
            out_ans = _call_model_forward(model, inp0, use_cache=False)
            lg_ans = (out_ans.logits if hasattr(out_ans, "logits") else out_ans[0])[:, -1, :].detach().float().cpu()
            ans_only_fired = hk_ans.fired_layers == expected_layer_set
        ans_only_max_diff = float((lg_ans - base_logits_list[0]).abs().max().item())
        dual_worst_delta = max(dual_worst_delta, ans_only_max_diff)
        dual_all_layers_fired = dual_all_layers_fired and ans_only_fired

        if supports_kv_cache:
            dual_kv_ok, kv_dual_parity_max_diff = _run_kv_parity_once("subj_and_ans")
            if not dual_kv_ok:
                supports_kv_cache = False

        dual_delta_ok = bool(math.isfinite(dual_worst_delta) and dual_worst_delta < delta_logit_tol)
        dual_rel_ok = bool(math.isfinite(dual_worst_layer_rel_l2) and dual_worst_layer_rel_l2 < raw_rel_l2_tol)
        dual_raw_ok = bool(
            math.isfinite(dual_raw_mean_abs)
            and dual_raw_mean_abs < raw_mean_logit_tol
            and (dual_raw_top1_rate == 1.0 or (not is_fp32 and dual_raw_max_abs < 0.05))
        )
        ext_off_tol = 0.0 if is_fp32 else 1e-4
        dual_off_ok = bool(dual_worst_off_pos_drift == 0.0 and ext_off_pos_drift <= ext_off_tol)
        dual_active_ok = bool(ext_subj_delta > 0.0 and ext_ans_delta > 0.0)
        dual_pos_passed = (
            dual_all_layers_fired and dual_delta_ok and dual_rel_ok and dual_raw_ok and dual_off_ok and dual_active_ok
        )

        dual_pos_report = {
            "passed": dual_pos_passed,
            "all_layers_fired": dual_all_layers_fired,
            "delta_clamp_ok": dual_delta_ok,
            "raw_layer_rel_l2_ok": dual_rel_ok,
            "raw_end2end_ok": dual_raw_ok,
            "off_pos_zero_drift_ok": dual_off_ok,
            "active_perturbation_ok": dual_active_ok,
            "delta_max_abs_logit_diff": dual_worst_delta,
            "batched_b2_max_abs_logit_diff": max(dual_b2_mode_diffs.values()) if dual_b2_mode_diffs else 0.0,
            "max_layer_raw_recomp_rel_l2_err": dual_worst_layer_rel_l2,
            "raw_recomp_max_abs_logit_diff": dual_raw_max_abs,
            "raw_recomp_mean_abs_logit_diff": dual_raw_mean_abs,
            "raw_recomp_top1_match_rate": dual_raw_top1_rate,
            "internal_off_pos_max_drift": dual_worst_off_pos_drift,
            "external_off_pos_max_drift": ext_off_pos_drift,
            "external_perturb_subj_max_delta": ext_subj_delta,
            "external_perturb_ans_max_delta": ext_ans_delta,
            "kv_cache_parity_max_diff": kv_dual_parity_max_diff,
            "modes": dual_mode_reports,
        }

    max_layer_rel_l2 = max(worst_layer_rel_l2_errs.values()) if worst_layer_rel_l2_errs else float("inf")
    delta_ok = bool(math.isfinite(worst_delta_logit_diff) and worst_delta_logit_diff < delta_logit_tol)
    layer_rel_ok = bool(math.isfinite(max_layer_rel_l2) and max_layer_rel_l2 < raw_rel_l2_tol)
    raw_end2end_ok = bool(
        math.isfinite(raw_recomp_mean_abs)
        and raw_recomp_mean_abs < raw_mean_logit_tol
        and (raw_recomp_top1_rate == 1.0 or (not is_fp32 and raw_recomp_max_abs < 0.05))
    )
    passed = all_layers_fired and delta_ok and layer_rel_ok and raw_end2end_ok and dual_pos_passed

    l0_spec = adapter.get_layer(moe_post_layers[0])
    l0_w_sum = float(self_refs[0].top_w_by_layer[moe_post_layers[0]].sum().item())
    diag: dict[str, Any] = {
        "passed": passed,
        "all_layers_fired": all_layers_fired,
        "delta_clamp_ok": delta_ok,
        "raw_layer_rel_l2_ok": layer_rel_ok,
        "raw_end2end_ok": raw_end2end_ok,
        "check_dual_pos": bool(check_dual_pos),
        "dual_pos_passed": bool(dual_pos_passed),
        "model_dtype": str(model_dtype),
        "tol": float(delta_logit_tol),
        "raw_layer_rel_l2_tol": float(raw_rel_l2_tol),
        "raw_mean_logit_tol": float(raw_mean_logit_tol),
        "n_prompts": len(prompt_ids_list),
        "n_moe_post_layers": len(moe_post_layers),
        "experts_format": l0_spec.experts_format,
        "mlp_block_class": type(l0_spec.mlp_block).__name__,
        "router_class": type(l0_spec.router).__name__ if l0_spec.router is not None else "None",
        "num_experts": l0_spec.num_experts,
        "top_k": l0_spec.top_k,
        "d_exp": l0_spec.d_exp,
        "spec_norm_topk_prob": bool(l0_spec.norm_topk_prob),
        "effective_norm_topk_prob": bool(_should_norm_topk_prob(l0_spec)),
        "sample_layer0_topk_weight_sum": l0_w_sum,
        "has_shared_expert": l0_spec.shared_expert is not None,
        "has_post_ffn_norm": bool(l0_spec.has_post_ffn_norm),
        "max_abs_logit_diff": worst_delta_logit_diff,
        "batched_b2_max_abs_logit_diff": b2_diff,
        "max_layer_raw_recomp_rel_l2_err": max_layer_rel_l2,
        "raw_recomp_max_abs_logit_diff": raw_recomp_max_abs,
        "raw_recomp_mean_abs_logit_diff": raw_recomp_mean_abs,
        "raw_recomp_top1_match_rate": raw_recomp_top1_rate,
        "modes": mode_reports,
        "supports_kv_cache": supports_kv_cache,
        "kv_cache_parity_max_diff": kv_parity_max_diff,
        "per_layer_max_abs_moe_out_diff": {str(k): v for k, v in sorted(worst_layer_abs_diffs.items())},
        "per_layer_max_rel_l2_moe_out_err": {str(k): v for k, v in sorted(worst_layer_rel_l2_errs.items())},
    }
    if dual_pos_report is not None:
        diag["dual_pos"] = dual_pos_report

    if not passed:
        gu_shape = (
            tuple(l0_spec.experts.gate_up_proj.shape)
            if (l0_spec.experts_format == "fused_3d" and l0_spec.experts is not None)
            else None
        )
        dn_shape = (
            tuple(l0_spec.experts.down_proj.shape)
            if (l0_spec.experts_format == "fused_3d" and l0_spec.experts is not None)
            else None
        )
        raise RuntimeError(
            f"[G_MOE_PARITY FAILED] delta_max_abs={worst_delta_logit_diff:.6e} (tol={delta_logit_tol:.1e}), "
            f"max_layer_rel_l2={max_layer_rel_l2:.6e} (tol={raw_rel_l2_tol:.1e}), "
            f"raw_mean_logit_diff={raw_recomp_mean_abs:.6e} (tol={raw_mean_logit_tol:.1e}), "
            f"raw_top1_match={raw_recomp_top1_rate:.3f}, dual_pos_passed={dual_pos_passed}!\n"
            f"Diagnostics: dtype={model_dtype}, format={l0_spec.experts_format}, "
            f"mlp_cls={diag['mlp_block_class']}, router_cls={diag['router_class']}, "
            f"norm_topk_prob(spec={l0_spec.norm_topk_prob}, eff={diag['effective_norm_topk_prob']}), "
            f"topk_w_sum={l0_w_sum:.6f}, gate_up_shape={gu_shape}, down_shape={dn_shape}\n"
            f"Modes={mode_reports}\nDualPos={dual_pos_report}\n"
            f"Per-layer rel L2 errs={diag['per_layer_max_rel_l2_moe_out_err']}"
        )

    return diag


# ---------------------------------------------------------------------------
# Fast Batched T0 Screening + Single-Layer (h_mid, d_mlp, h_out) & Active Energy
# ---------------------------------------------------------------------------


@torch.no_grad()
def _batched_greedy_decode(
    model: nn.Module,
    prompt_ids_batch: Sequence[list[int]],
    *,
    max_new_tokens: int,
    device: torch.device,
    use_kv_cache: bool,
) -> tuple[list[list[int]], torch.Tensor]:
    """Run exact equal-length batched greedy decode -> (gen_ids [B][T_new], step0_logits_last_fp32 [B, V])."""
    inp = torch.tensor(prompt_ids_batch, dtype=torch.long, device=device)
    gen_cols: list[torch.Tensor] = []
    step0_logits: torch.Tensor | None = None

    if use_kv_cache:
        out = model(input_ids=inp, use_cache=True)
        past_kv = getattr(out, "past_key_values", None)
        if past_kv is not None:
            for step in range(max_new_tokens):
                logits_last = out.logits[:, -1, :].float()
                if step == 0:
                    step0_logits = logits_last.detach()
                next_tok = logits_last.argmax(dim=-1)
                gen_cols.append(next_tok)
                if step + 1 < max_new_tokens:
                    out = model(
                        input_ids=next_tok.unsqueeze(-1),
                        past_key_values=past_kv,
                        use_cache=True,
                    )
                    past_kv = out.past_key_values
            assert step0_logits is not None
            gen_mat = torch.stack(gen_cols, dim=1).cpu().tolist()
            return [[int(t) for t in row] for row in gen_mat], step0_logits

    cur = inp
    for step in range(max_new_tokens):
        out = _call_model_forward(model, cur, use_cache=False)
        logits = out.logits if hasattr(out, "logits") else out[0]
        logits_last = logits[:, -1, :].float()
        if step == 0:
            step0_logits = logits_last.detach()
        next_tok = logits_last.argmax(dim=-1)
        gen_cols.append(next_tok)
        if step + 1 < max_new_tokens:
            cur = torch.cat([cur, next_tok.unsqueeze(-1)], dim=-1)
    assert step0_logits is not None
    gen_mat = torch.stack(gen_cols, dim=1).cpu().tolist()
    return [[int(t) for t in row] for row in gen_mat], step0_logits


@torch.no_grad()
def screen_t0_recall_batched(
    model: nn.Module,
    tokenizer: Any,
    facts: Sequence[FactRecord],
    *,
    max_new_tokens: int = 12,
    batch_size: int = 16,
    device: torch.device,
    use_kv_cache: bool = True,
    label: str = "model",
) -> tuple[dict[str, bool], dict[str, str]]:
    """Fast equal-length batched T0 greedy recall screening on POOL_TEST."""
    n = len(facts)
    prompt_ids_list: list[list[int]] = []
    by_len: dict[int, list[int]] = defaultdict(list)
    for i, f in enumerate(facts):
        prompt, _ = f.get_prompt_and_span("T0")
        ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        prompt_ids_list.append(ids)
        by_len[len(ids)].append(i)

    pass_map: dict[str, bool] = {}
    gen_map: dict[str, str] = {}
    done = 0
    was_training = model.training
    model.eval()
    try:
        for _slen, indices in by_len.items():
            for start in range(0, len(indices), batch_size):
                chunk = indices[start : start + batch_size]
                gen_lists, _ = _batched_greedy_decode(
                    model,
                    [prompt_ids_list[i] for i in chunk],
                    max_new_tokens=max_new_tokens,
                    device=device,
                    use_kv_cache=use_kv_cache,
                )
                for bi, orig_i in enumerate(chunk):
                    f = facts[orig_i]
                    gen_text = tokenizer.decode(gen_lists[bi], skip_special_tokens=True)
                    ok = grade_multi_match(gen_text, f.possible_answers)
                    pass_map[f.fact_id] = bool(ok)
                    gen_map[f.fact_id] = gen_text
                done += len(chunk)
                if done == n or done % max(256, batch_size * 16) < batch_size:
                    n_hits = sum(1 for v in pass_map.values() if v)
                    print(f"  [screen {label}] {done}/{n} | T0 recall={n_hits}/{done} ({100.0 * n_hits / max(1, done):.1f}%)")
    finally:
        if was_training:
            model.train()
    return pass_map, gen_map


@torch.no_grad()
def extract_layer_states_and_active_energy(
    adapter: ModelAdapter,
    tokenizer: Any,
    facts: Sequence[FactRecord],
    layer_idx: int,
    *,
    batch_size: int = 16,
    device: torch.device,
    accumulate_active_energy: bool = False,
    label: str = "model",
) -> dict[str, Any]:
    """Capture fp32 `(h_mid, d_mlp, h_out)` at `layer_idx` (`t_subj`) + optional true active write energy.

    - For dense layers: `active_energy[j] = E[|a_j|] * ||W_down[:, j]||_2` (with `post_ffn_norm` if present).
    - For MoE layers:   `active_energy[e*d_exp + j] = E[w_e * |a_{e,j}|] * ||W_down_e[:, j]||_2`
                        accumulated across all routed top-K activations (0 when expert not routed!).
    """
    spec = adapter.get_layer(layer_idx)
    d_model = adapter.d_model
    n_facts = len(facts)

    prompt_ids_list: list[list[int]] = []
    subj_pos_arr = np.empty(n_facts, dtype=np.int32)
    by_len: dict[int, list[int]] = defaultdict(list)
    for i, f in enumerate(facts):
        prompt, span = f.get_prompt_and_span("T0")
        p_subj = locate_subject_last_token(tokenizer, prompt, f.subj, char_span=span)
        ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        prompt_ids_list.append(ids)
        subj_pos_arr[i] = p_subj
        by_len[len(ids)].append(i)

    h_mid_arr = np.empty((n_facts, d_model), dtype=np.float32)
    d_mlp_arr = np.empty((n_facts, d_model), dtype=np.float32)
    h_out_arr = np.empty((n_facts, d_model), dtype=np.float32)

    dense_abs_sum: torch.Tensor | None = None
    moe_routed_abs_sum: torch.Tensor | None = None
    if accumulate_active_energy and spec.is_moe:
        assert spec.num_experts is not None and spec.d_exp is not None
        moe_routed_abs_sum = torch.zeros((int(spec.num_experts), int(spec.d_exp)), dtype=torch.float64)

    # Direct d_mlp capture at post_ffn_norm (if present) else mlp_block (avoids bf16 h_out - h_mid cancellation!)
    d_mlp_mod = spec.post_ffn_norm if spec.post_ffn_norm is not None else spec.mlp_block
    d_mlp_buf: dict[str, torch.Tensor | None] = {"val": None}
    cur_pos_holder: dict[str, torch.Tensor | None] = {"pos": None}

    # MoE active energy hooks (only when accumulate_active_energy and spec.is_moe)
    last_mlp_in: dict[str, torch.Tensor | None] = {"val": None}
    last_exp_cap: dict[str, tuple[torch.Tensor, torch.Tensor] | None] = {"val": None}
    last_rtr_cap: dict[str, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None] = {"val": None}

    handles: list[Any] = []
    cap_mid = ResidualCaptureHook(adapter, layers=[layer_idx], site="pre_mlp", to_cpu=True)
    cap_out = ResidualCaptureHook(adapter, layers=[layer_idx], site="layer_output", to_cpu=True)
    cap_dense_act = (
        RecipientAnatomyCaptureHook(adapter, layers=[layer_idx], capture_moe_expert_acts=False, to_cpu=True)
        if (accumulate_active_energy and spec.dense_mlp is not None)
        else None
    )

    was_training = adapter.model.training
    adapter.model.eval()
    try:
        cap_mid.attach()
        cap_out.attach()
        if cap_dense_act is not None:
            cap_dense_act.attach()

        def _d_mlp_post(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
            pos_t = cur_pos_holder["pos"]
            if pos_t is None:
                return
            hs = out[0] if isinstance(out, tuple) else out
            if isinstance(hs, torch.Tensor) and hs.ndim == 3:
                pos_dev = pos_t.to(hs.device)
                b_idx = torch.arange(hs.shape[0], device=hs.device)
                d_mlp_buf["val"] = hs[b_idx, pos_dev].detach().float().cpu()

        handles.append(d_mlp_mod.register_forward_hook(_d_mlp_post))

        if accumulate_active_energy and spec.is_moe:
            def _mlp_pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
                if args and isinstance(args[0], torch.Tensor):
                    last_mlp_in["val"] = args[0].detach()

            handles.append(spec.mlp_block.register_forward_pre_hook(_mlp_pre))

            if spec.experts_format == "fused_3d" and spec.experts is not None:
                def _exp_pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
                    if len(args) >= 3 and isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor):
                        last_exp_cap["val"] = (args[1].detach(), args[2].detach())

                handles.append(spec.experts.register_forward_pre_hook(_exp_pre))

            if spec.router is not None:
                def _rtr_post(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                    last_rtr_cap["val"] = _extract_router_tuple_parts(out)

                handles.append(spec.router.register_forward_hook(_rtr_post))

            def _moe_energy_post(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                u_in = last_mlp_in["val"]
                exp_cap = last_exp_cap["val"]
                rtr_cap = last_rtr_cap["val"]
                last_mlp_in["val"] = None
                last_exp_cap["val"] = None
                last_rtr_cap["val"] = None
                pos_t = cur_pos_holder["pos"]
                if pos_t is None or u_in is None or moe_routed_abs_sum is None:
                    return
                hs = out[0] if isinstance(out, tuple) else out
                b_sz, seq_len, _ = hs.shape
                pos_dev = pos_t.to(hs.device)
                b_idx = torch.arange(b_sz, device=hs.device)
                u_3d = _reshape_token_tensor_to_3d(u_in, b_sz, seq_len)
                u_p_fp32 = u_3d[b_idx, pos_dev].float()
                idx_p, w_p, _ = _resolve_live_routing_at_pos(
                    spec, b_sz, seq_len, pos_dev, u_p_fp32, exp_cap, rtr_cap
                )
                idx_list = idx_p.detach().cpu().tolist()
                w_list = w_p.detach().cpu().tolist()
                by_e: dict[int, list[tuple[int, float]]] = defaultdict(list)
                for b in range(b_sz):
                    for s_i, e in enumerate(idx_list[b]):
                        by_e[int(e)].append((b, float(w_list[b][s_i])))
                for e, bw_pairs in by_e.items():
                    b_t = torch.tensor([p[0] for p in bw_pairs], dtype=torch.long, device=u_p_fp32.device)
                    w_t = torch.tensor([p[1] for p in bw_pairs], dtype=torch.float32, device=u_p_fp32.device).unsqueeze(-1)
                    a_e = _compute_experts_act_batch_fp32(spec, e, u_p_fp32.index_select(0, b_t))
                    contrib = (w_t.abs() * a_e.abs()).sum(dim=0).detach().cpu().to(torch.float64)
                    moe_routed_abs_sum[e].add_(contrib)

            handles.append(spec.mlp_block.register_forward_hook(_moe_energy_post))

        done = 0
        for _slen, indices in by_len.items():
            for start in range(0, len(indices), batch_size):
                chunk = indices[start : start + batch_size]
                inp = torch.tensor([prompt_ids_list[i] for i in chunk], dtype=torch.long, device=device)
                pos_t = torch.tensor([int(subj_pos_arr[i]) for i in chunk], dtype=torch.long, device=device)

                cap_mid.clear()
                cap_out.clear()
                cap_mid.set_positions(pos_t)
                cap_out.set_positions(pos_t)
                if cap_dense_act is not None:
                    cap_dense_act.clear()
                    cap_dense_act.set_positions(pos_t)
                d_mlp_buf["val"] = None
                cur_pos_holder["pos"] = pos_t

                _call_model_forward(adapter.model, inp, use_cache=False)
                cur_pos_holder["pos"] = None

                idx_np = np.asarray(chunk, dtype=np.int64)
                h_mid_arr[idx_np] = cap_mid.captured[layer_idx].numpy()
                h_out_arr[idx_np] = cap_out.captured[layer_idx].numpy()
                assert d_mlp_buf["val"] is not None
                d_mlp_arr[idx_np] = d_mlp_buf["val"].numpy()

                if cap_dense_act is not None and layer_idx in cap_dense_act.dense_acts:
                    s_vec = cap_dense_act.dense_acts[layer_idx].abs().to(torch.float64).sum(dim=0)
                    dense_abs_sum = s_vec.clone() if dense_abs_sum is None else dense_abs_sum + s_vec

                done += len(chunk)
                if done == n_facts or done % max(512, batch_size * 32) < batch_size:
                    print(f"  [extract {label} L{layer_idx}] {done}/{n_facts}")
    finally:
        for h in reversed(handles):
            h.remove()
        if cap_dense_act is not None:
            cap_dense_act.remove()
        cap_out.remove()
        cap_mid.remove()
        if was_training:
            adapter.model.train()

    # Sanity-check additive decomposition h_out ~= h_mid + d_mlp (pre-norm / hybrid-norm invariant)
    resid_decomp_err = float(
        np.max(np.linalg.norm((h_mid_arr + d_mlp_arr) - h_out_arr, axis=-1) / np.maximum(np.linalg.norm(h_out_arr, axis=-1), 1e-8))
    )

    active_energy: torch.Tensor | None = None
    if accumulate_active_energy:
        if spec.dense_mlp is not None and dense_abs_sum is not None:
            w_down = spec.dense_mlp.down_proj.weight.detach().float().cpu()
            if spec.post_ffn_norm is not None:
                gp, _, _ = get_effective_rmsnorm_weight_fp32(spec.post_ffn_norm)
                w_down = w_down * gp.cpu().unsqueeze(1)
            col_norms = torch.linalg.norm(w_down, dim=0).to(torch.float64)
            active_energy = ((dense_abs_sum / float(max(1, n_facts))) * col_norms).float()
        elif spec.is_moe and moe_routed_abs_sum is not None and spec.experts is not None:
            w_down = _extract_moe_wdown_flat_fp32(spec)
            col_norms = torch.linalg.norm(w_down, dim=0).to(torch.float64)
            mean_routed_abs = (moe_routed_abs_sum.reshape(-1) / float(max(1, n_facts)))
            active_energy = (mean_routed_abs * col_norms).float()

    return {
        "h_mid": h_mid_arr,
        "d_mlp": d_mlp_arr,
        "h_out": h_out_arr,
        "subj_pos": subj_pos_arr,
        "resid_decomp_max_rel_err": resid_decomp_err,
        "active_energy": active_energy,
    }


def _extract_moe_wdown_flat_fp32(spec: LayerSpec) -> torch.Tensor:
    """Extract recipient W_down `[d_B, E*d_exp]` in fp32 CPU in expert-major `[e * d_exp + j]` order."""
    assert spec.experts is not None
    if spec.experts_format == "fused_3d":
        dn = spec.experts.down_proj.detach().float().cpu()
        if dn.shape[1] == spec.d_model:
            # [E, d_B, d_exp] -> [d_B, E*d_exp]
            w_b = dn.permute(1, 0, 2).reshape(spec.d_model, -1)
        elif dn.shape[2] == spec.d_model:
            # [E, d_exp, d_B] -> [d_B, E*d_exp]
            w_b = dn.permute(2, 0, 1).reshape(spec.d_model, -1)
        else:
            raise ValueError(f"Unexpected fused down_proj shape {tuple(dn.shape)} for d_model={spec.d_model}")
    elif spec.experts_format == "module_list":
        w_b = torch.cat(
            [e.down_proj.weight.detach().float().cpu() for e in spec.experts],  # type: ignore[union-attr]
            dim=1,
        )
    else:
        raise ValueError(f"Unsupported experts_format={spec.experts_format!r}")

    if spec.post_ffn_norm is not None:
        gamma_b, _, _ = get_effective_rmsnorm_weight_fp32(spec.post_ffn_norm)
        w_b = w_b * gamma_b.cpu().unsqueeze(1)
    return w_b


# ---------------------------------------------------------------------------
# EXP-5 Causal Arm Evaluation (Greedy Decode + Step-0 & Full-Obj Gold LogP)
# ---------------------------------------------------------------------------


def _resolve_target_gold_ids(
    tokenizer: Any,
    host_prompt: str,
    target_obj: str,
) -> list[int]:
    """Compute exact prefix-concatenated answer token IDs for `target_obj` after `host_prompt`."""
    try:
        _, a_ids = compute_teacher_forced_answer_ids(
            tokenizer, host_prompt, target_obj, add_special_tokens=True
        )
        return [int(t) for t in a_ids]
    except AnswerTokenizationError:
        ids = tokenizer(f" {target_obj}", add_special_tokens=False)["input_ids"]
        if not ids:
            ids = tokenizer(target_obj, add_special_tokens=False)["input_ids"]
        if not ids:
            raise ValueError(f"Empty tokenization for target_obj={target_obj!r}")
        return [int(t) for t in ids]


@torch.no_grad()
def evaluate_exp5_arm(
    adapter: ModelAdapter,
    tokenizer: Any,
    pairs: Sequence[tuple[FactRecord, FactRecord]],
    pair_indices_global: Sequence[int],
    *,
    arm_name: str,
    l_B: int,
    moe_post_layers: Sequence[int],
    z_swap_all: torch.Tensor | None,  # [N_pairs, d_B] or None (for base)
    moe_clamp_mode: str | None,  # None | "observe_only" | "oracle_router_only" | "oracle_shared_expert_acts_only" | "oracle_both"
    target_refs_by_id: Mapping[str, TargetMoERef],
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    use_kv_cache: bool,
    clamp_positions: str = "subj",
) -> dict[str, Any]:
    """Evaluate one EXP-5 arm across `pairs`: greedy decode, 4 clean alias modes, step-0 & full-obj logp."""
    n = len(pairs)
    host_prompts: list[str] = []
    host_ids_list: list[list[int]] = []
    host_pos_list: list[int] = []
    gold_ans_ids_list: list[list[int]] = []

    by_len: dict[int, list[int]] = defaultdict(list)
    for i, (host_f, target_f) in enumerate(pairs):
        prompt, span = host_f.get_prompt_and_span("T0")
        p_subj = locate_subject_last_token(tokenizer, prompt, host_f.subj, char_span=span)
        ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        gold_ids = _resolve_target_gold_ids(tokenizer, prompt, target_f.obj)
        host_prompts.append(prompt)
        host_ids_list.append(ids)
        host_pos_list.append(p_subj)
        gold_ans_ids_list.append(gold_ids)
        by_len[len(ids)].append(i)

    acc_raw = np.zeros(n, dtype=np.int8)
    acc_no_cd = np.zeros(n, dtype=np.int8)
    acc_no_bcd = np.zeros(n, dtype=np.int8)
    acc_obj_only = np.zeros(n, dtype=np.int8)
    logp_step0 = np.full(n, np.nan, dtype=np.float32)
    logp_obj_sum = np.full(n, np.nan, dtype=np.float32)
    logp_obj_mean = np.full(n, np.nan, dtype=np.float32)
    gen_texts: list[str] = [""] * n

    # Routing overlap arrays (populated when moe_clamp_mode == "observe_only", i.e. C00) at BOTH p_subj and t_ans!
    n_ml = len(moe_post_layers)
    shared_frac_by_layer = np.full((n, n_ml), np.nan, dtype=np.float32)
    jaccard_by_layer = np.full((n, n_ml), np.nan, dtype=np.float32)
    top1_match_by_layer = np.full((n, n_ml), np.nan, dtype=np.float32)
    ans_shared_frac_by_layer = np.full((n, n_ml), np.nan, dtype=np.float32)
    ans_jaccard_by_layer = np.full((n, n_ml), np.nan, dtype=np.float32)
    ans_top1_match_by_layer = np.full((n, n_ml), np.nan, dtype=np.float32)

    was_training = adapter.model.training
    adapter.model.eval()
    try:
        done = 0
        for _slen, indices in by_len.items():
            for start in range(0, len(indices), batch_size):
                chunk = indices[start : start + batch_size]
                p_len = len(host_ids_list[chunk[0]])
                pos_t = torch.tensor([host_pos_list[i] for i in chunk], dtype=torch.long, device=device)
                ans_pos_t = torch.full((len(chunk),), p_len - 1, dtype=torch.long, device=device)
                chunk_refs = [target_refs_by_id[pairs[i][1].fact_id] for i in chunk]

                swap_hook = (
                    ResidualKeySwapHook(
                        adapter,
                        layer_idx=l_B,
                        z_hat_B=z_swap_all[chunk].to(device=device, dtype=torch.float32),
                        positions=pos_t,
                        site="layer_output",
                        kv_cache_safe=use_kv_cache,
                    )
                    if z_swap_all is not None
                    else None
                )
                clamp_hook = (
                    CausalMoEClampHook(
                        adapter,
                        moe_post_layers,
                        mode=moe_clamp_mode,
                        positions=pos_t,
                        ans_positions=ans_pos_t,
                        clamp_positions=clamp_positions,
                        target_refs=chunk_refs if moe_clamp_mode != "observe_only" else None,
                        kv_cache_safe=use_kv_cache,
                    )
                    if moe_clamp_mode is not None
                    else None
                )

                if swap_hook is not None:
                    swap_hook.attach()
                if clamp_hook is not None:
                    clamp_hook.attach()
                try:
                    gen_lists, step0_logits = _batched_greedy_decode(
                        adapter.model,
                        [host_ids_list[i] for i in chunk],
                        max_new_tokens=max_new_tokens,
                        device=device,
                        use_kv_cache=use_kv_cache,
                    )
                    step0_lp = F.log_softmax(step0_logits, dim=-1)

                    # Record C00 routing diagnostics cleanly at BOTH p_subj and t_ans!
                    if clamp_hook is not None and moe_clamp_mode == "observe_only":
                        for li_pos, li in enumerate(moe_post_layers):
                            obs = clamp_hook.observed_routing.get(li)
                            if obs is not None:
                                obs_idx_list = obs["top_k_index"].tolist()
                                obs_top1_list = obs["top1_index"].tolist()
                                for bi, orig_i in enumerate(chunk):
                                    tgt_ref = chunk_refs[bi]
                                    s_set = set(int(e) for e in obs_idx_list[bi])
                                    t_set = set(int(e) for e in tgt_ref.top_idx_by_layer[li].tolist())
                                    k_eff = max(1, len(t_set))
                                    inter = len(s_set & t_set)
                                    union = max(1, len(s_set | t_set))
                                    shared_frac_by_layer[orig_i, li_pos] = float(inter / k_eff)
                                    jaccard_by_layer[orig_i, li_pos] = float(inter / union)
                                    top1_match_by_layer[orig_i, li_pos] = (
                                        1.0 if int(obs_top1_list[bi]) == int(tgt_ref.top1_by_layer[li]) else 0.0
                                    )

                            obs_ans = clamp_hook.observed_routing_ans.get(li)
                            if obs_ans is not None:
                                obs_a_idx_list = obs_ans["top_k_index"].tolist()
                                obs_a_top1_list = obs_ans["top1_index"].tolist()
                                for bi, orig_i in enumerate(chunk):
                                    tgt_ref = chunk_refs[bi]
                                    if li not in tgt_ref.ans_top_idx_by_layer:
                                        continue
                                    s_set = set(int(e) for e in obs_a_idx_list[bi])
                                    t_set = set(int(e) for e in tgt_ref.ans_top_idx_by_layer[li].tolist())
                                    k_eff = max(1, len(t_set))
                                    inter = len(s_set & t_set)
                                    union = max(1, len(s_set | t_set))
                                    ans_shared_frac_by_layer[orig_i, li_pos] = float(inter / k_eff)
                                    ans_jaccard_by_layer[orig_i, li_pos] = float(inter / union)
                                    ans_top1_match_by_layer[orig_i, li_pos] = (
                                        1.0
                                        if int(obs_a_top1_list[bi]) == int(tgt_ref.ans_top1_by_layer[li])
                                        else 0.0
                                    )
                finally:
                    if clamp_hook is not None:
                        clamp_hook.remove()
                    if swap_hook is not None:
                        swap_hook.remove()

                for bi, orig_i in enumerate(chunk):
                    _, target_f = pairs[orig_i]
                    g_text = tokenizer.decode(gen_lists[bi], skip_special_tokens=True)
                    gen_texts[orig_i] = g_text
                    grades = grade_all_clean_modes(g_text, target_f.obj, target_f.possible_answers)
                    acc_raw[orig_i] = 1 if grades["raw"] else 0
                    acc_no_cd[orig_i] = 1 if grades["clean_no_cd"] else 0
                    acc_no_bcd[orig_i] = 1 if grades["clean_no_bcd"] else 0
                    acc_obj_only[orig_i] = 1 if grades["obj_only"] else 0

                    g0 = gold_ans_ids_list[orig_i][0]
                    lp0 = float(step0_lp[bi, g0].item())
                    logp_step0[orig_i] = lp0
                    if len(gold_ans_ids_list[orig_i]) == 1:
                        logp_obj_sum[orig_i] = lp0
                        logp_obj_mean[orig_i] = lp0

                # Exact full multi-token teacher-forced gold `obj` logp for multi-token objects in this chunk.
                multi_by_alen: dict[int, list[int]] = defaultdict(list)
                for orig_i in chunk:
                    if len(gold_ans_ids_list[orig_i]) > 1:
                        multi_by_alen[len(gold_ans_ids_list[orig_i])].append(orig_i)

                for a_len, m_idxs in multi_by_alen.items():
                    p_len = len(host_ids_list[m_idxs[0]])
                    seqs = [host_ids_list[i] + gold_ans_ids_list[i][:-1] for i in m_idxs]
                    inp_tf = torch.tensor(seqs, dtype=torch.long, device=device)
                    pos_tf = torch.tensor([host_pos_list[i] for i in m_idxs], dtype=torch.long, device=device)
                    # CRITICAL: In teacher-forced multi-token sequences, prompt t_ans is `p_len - 1`, NOT `seq_len - 1`!
                    ans_pos_tf = torch.full((len(m_idxs),), p_len - 1, dtype=torch.long, device=device)
                    refs_tf = [target_refs_by_id[pairs[i][1].fact_id] for i in m_idxs]

                    sw_tf = (
                        ResidualKeySwapHook(
                            adapter,
                            layer_idx=l_B,
                            z_hat_B=z_swap_all[m_idxs].to(device=device, dtype=torch.float32),
                            positions=pos_tf,
                            site="layer_output",
                            kv_cache_safe=False,
                        )
                        if z_swap_all is not None
                        else None
                    )
                    cl_tf = (
                        CausalMoEClampHook(
                            adapter,
                            moe_post_layers,
                            mode=moe_clamp_mode,
                            positions=pos_tf,
                            ans_positions=ans_pos_tf,
                            clamp_positions=clamp_positions,
                            target_refs=refs_tf if moe_clamp_mode != "observe_only" else None,
                            kv_cache_safe=False,
                        )
                        if (moe_clamp_mode is not None and moe_clamp_mode != "observe_only")
                        else None
                    )
                    if sw_tf is not None:
                        sw_tf.attach()
                    if cl_tf is not None:
                        cl_tf.attach()
                    try:
                        out_tf = _call_model_forward(adapter.model, inp_tf, use_cache=False)
                        logits_tf = out_tf.logits if hasattr(out_tf, "logits") else out_tf[0]
                        pred_logits = logits_tf[:, p_len - 1 : p_len + a_len - 1, :].float()
                        lp_tf = F.log_softmax(pred_logits, dim=-1)
                        tgt_toks = torch.tensor(
                            [gold_ans_ids_list[i] for i in m_idxs], dtype=torch.long, device=device
                        )
                        tok_lp = lp_tf.gather(-1, tgt_toks.unsqueeze(-1)).squeeze(-1)  # [B_m, a_len]
                        sums = tok_lp.sum(dim=-1).cpu().tolist()
                        for bi, orig_i in enumerate(m_idxs):
                            s_val = float(sums[bi])
                            logp_obj_sum[orig_i] = s_val
                            logp_obj_mean[orig_i] = s_val / float(a_len)
                    finally:
                        if cl_tf is not None:
                            cl_tf.remove()
                        if sw_tf is not None:
                            sw_tf.remove()

                done += len(chunk)
                if done == n or done % max(128, batch_size * 8) < batch_size:
                    print(
                        f"  [EXP-5 {arm_name}] {done}/{n} | raw={100.0 * acc_raw[:done].mean():.1f}% "
                        f"clean_no_bcd={100.0 * acc_no_bcd[:done].mean():.1f}%"
                    )
    finally:
        if was_training:
            adapter.model.train()

    samples: list[dict[str, Any]] = []
    for i, (host_f, target_f) in enumerate(pairs):
        prof = fact_alias_profile(target_f.obj, target_f.possible_answers)
        samples.append(
            {
                "pair_idx": int(pair_indices_global[i]),
                "arm": arm_name,
                "clamp_positions": clamp_positions if moe_clamp_mode is not None else "none",
                "host_fact_id": host_f.fact_id,
                "target_fact_id": target_f.fact_id,
                "relation": target_f.relation,
                "relation_type": target_f.relation_type,
                "host_subj": host_f.subj,
                "target_subj": target_f.subj,
                "target_obj": target_f.obj,
                "has_cd": bool(prof["has_cd"]),
                "has_bcd": bool(prof["has_bcd"]),
                "ans_seen_in_fit": bool(target_f.ans_seen_in_fit),
                "host_prompt": host_prompts[i],
                "generated_text": gen_texts[i],
                "acc_raw": bool(acc_raw[i]),
                "acc_clean_no_cd": bool(acc_no_cd[i]),
                "acc_clean_no_bcd": bool(acc_no_bcd[i]),
                "acc_obj_only": bool(acc_obj_only[i]),
                "logp_step0": float(logp_step0[i]),
                "logp_obj_sum": float(logp_obj_sum[i]),
                "logp_obj_mean": float(logp_obj_mean[i]),
            }
        )

    return {
        "arm": arm_name,
        "clamp_positions": clamp_positions,
        "n": n,
        "acc_raw": acc_raw,
        "acc_clean_no_cd": acc_no_cd,
        "acc_clean_no_bcd": acc_no_bcd,
        "acc_obj_only": acc_obj_only,
        "logp_step0": logp_step0,
        "logp_obj_sum": logp_obj_sum,
        "logp_obj_mean": logp_obj_mean,
        "shared_frac_by_layer": shared_frac_by_layer,
        "jaccard_by_layer": jaccard_by_layer,
        "top1_match_by_layer": top1_match_by_layer,
        "ans_shared_frac_by_layer": ans_shared_frac_by_layer,
        "ans_jaccard_by_layer": ans_jaccard_by_layer,
        "ans_top1_match_by_layer": ans_top1_match_by_layer,
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# EXP-5 Statistical Aggregation (2 x 2 Causal Factorial + Synergy)
# ---------------------------------------------------------------------------


def _compute_factorial_stats_block(
    vals_by_arm: Mapping[str, np.ndarray],
    clusters: Sequence[str],
    strata: Sequence[str],
    *,
    is_binary: bool,
    n_boot: int,
    seed_prefix: str,
) -> dict[str, Any]:
    """Compute exact matched 2x2 MoE factorial (`C00`, `C10`, `C01`, `C11_clamp_both`) + full ceiling (`C11_self_swap`)."""
    n = int(vals_by_arm["C00"].size)
    if n < 2:
        return {"status": "too_few_samples", "n": n}

    arms = ("base", "C_shuf", "C00", "C10", "C01", "C11_clamp_both", "C11_self_swap")
    arm_means: dict[str, Any] = {}
    for a in arms:
        arr = np.asarray(vals_by_arm[a], dtype=np.float64)
        ci_a = paired_bootstrap_ci(
            arr,
            n_boot=n_boot,
            seed=(seed_prefix, "arm", a),
            clusters=clusters,
            strata=strata,
        )
        arm_means[a] = {
            "mean": float(arr.mean()),
            "ci_low": float(ci_a["ci_low"]),
            "ci_high": float(ci_a["ci_high"]),
            "se": float(ci_a["se"]),
            "n_hits": int(arr.sum()) if is_binary else None,
        }

    def _pair_contrast(a_name: str, b_name: str, tag: str) -> dict[str, Any]:
        xa = np.asarray(vals_by_arm[a_name], dtype=np.float64)
        xb = np.asarray(vals_by_arm[b_name], dtype=np.float64)
        ci = paired_bootstrap_ci(
            xa,
            xb,
            n_boot=n_boot,
            seed=(seed_prefix, tag),
            clusters=clusters,
            strata=strata,
        )
        res: dict[str, Any] = {
            "diff": float(ci["point"]),
            "ci_low": float(ci["ci_low"]),
            "ci_high": float(ci["ci_high"]),
            "se": float(ci["se"]),
            "cluster_boot_p": float(ci["p_value"]),
        }
        if is_binary:
            mc = mcnemar_exact(xa.astype(np.int64), xb.astype(np.int64))
            res["mcnemar"] = mc
            res["mcnemar_p"] = float(mc["p_value"])
        return res

    c00 = np.asarray(vals_by_arm["C00"], dtype=np.float64)
    c10 = np.asarray(vals_by_arm["C10"], dtype=np.float64)
    c01 = np.asarray(vals_by_arm["C01"], dtype=np.float64)
    c11_moe = np.asarray(vals_by_arm["C11_clamp_both"], dtype=np.float64)
    c11_self = np.asarray(vals_by_arm["C11_self_swap"], dtype=np.float64)

    # Primary matched 2x2 MoE factorial synergy (all 4 cells share identical swapped key `z_hat_out`!):
    #   Delta_syn_moe = (C11_clamp_both - C00) - (C10 - C00) - (C01 - C00)
    syn_moe_vec = (c11_moe - c00) - (c10 - c00) - (c01 - c00)
    syn_moe_ci = paired_bootstrap_ci(
        syn_moe_vec,
        n_boot=n_boot,
        seed=(seed_prefix, "synergy_moe"),
        clusters=clusters,
        strata=strata,
    )

    # Ceiling-referenced synergy against full `C11_self_swap` (includes non-MoE attention + residual effects):
    syn_self_vec = (c11_self - c00) - (c10 - c00) - (c01 - c00)
    syn_self_ci = paired_bootstrap_ci(
        syn_self_vec,
        n_boot=n_boot,
        seed=(seed_prefix, "synergy_vs_self_swap"),
        clusters=clusters,
        strata=strata,
    )

    router_lift = float((c10 - c00).mean())
    within_lift = float((c01 - c00).mean())
    moe_gap = float((c11_moe - c00).mean())
    self_gap = float((c11_self - c00).mean())
    syn_moe_pt = float(syn_moe_ci["point"])
    syn_self_pt = float(syn_self_ci["point"])

    moe_denom_ok = abs(moe_gap) > 1e-12
    self_denom_ok = abs(self_gap) > 1e-12
    return {
        "status": "ok",
        "n": n,
        "is_binary": is_binary,
        "arms": arm_means,
        "net_C00_minus_C_shuf": _pair_contrast("C00", "C_shuf", "c00_vs_shuf"),
        "router_lift_C10_minus_C00": _pair_contrast("C10", "C00", "c10_vs_c00"),
        "within_shared_lift_C01_minus_C00": _pair_contrast("C01", "C00", "c01_vs_c00"),
        "router_vs_within_C10_minus_C01": _pair_contrast("C10", "C01", "c10_vs_c01"),
        "total_moe_gap_C11_clamp_both_minus_C00": _pair_contrast("C11_clamp_both", "C00", "c11_moe_vs_c00"),
        "total_ceiling_gap_C11_self_swap_minus_C00": _pair_contrast("C11_self_swap", "C00", "c11_self_vs_c00"),
        "non_moe_residual_gap_C11_self_swap_minus_C11_clamp_both": _pair_contrast(
            "C11_self_swap", "C11_clamp_both", "c11_self_vs_c11_moe"
        ),
        "synergy_delta_moe": {
            "point": syn_moe_pt,
            "ci_low": float(syn_moe_ci["ci_low"]),
            "ci_high": float(syn_moe_ci["ci_high"]),
            "se": float(syn_moe_ci["se"]),
            "p_value": float(syn_moe_ci["p_value"]),
            "n_clusters": int(syn_moe_ci["n_clusters"]),
            "n_strata": int(syn_moe_ci["n_strata"]),
        },
        "synergy_delta_vs_self_swap": {
            "point": syn_self_pt,
            "ci_low": float(syn_self_ci["ci_low"]),
            "ci_high": float(syn_self_ci["ci_high"]),
            "se": float(syn_self_ci["se"]),
            "p_value": float(syn_self_ci["p_value"]),
            "n_clusters": int(syn_self_ci["n_clusters"]),
            "n_strata": int(syn_self_ci["n_strata"]),
        },
        "gap_decomposition_moe": {
            "total_moe_gap_C11_clamp_both_minus_C00": moe_gap,
            "router_lift_C10_minus_C00": router_lift,
            "within_shared_lift_C01_minus_C00": within_lift,
            "synergy_delta_moe": syn_moe_pt,
            "frac_moe_gap_router": (router_lift / moe_gap) if moe_denom_ok else None,
            "frac_moe_gap_within_shared": (within_lift / moe_gap) if moe_denom_ok else None,
            "frac_moe_gap_synergy": (syn_moe_pt / moe_gap) if moe_denom_ok else None,
        },
        "gap_decomposition_vs_self_swap": {
            "total_ceiling_gap_C11_self_swap_minus_C00": self_gap,
            "moe_clamped_gap_C11_clamp_both_minus_C00": moe_gap,
            "non_moe_residual_gap_C11_self_swap_minus_C11_clamp_both": float((c11_self - c11_moe).mean()),
            "router_lift_C10_minus_C00": router_lift,
            "within_shared_lift_C01_minus_C00": within_lift,
            "synergy_delta_vs_self_swap": syn_self_pt,
            "frac_ceiling_gap_moe_total": (moe_gap / self_gap) if self_denom_ok else None,
            "frac_ceiling_gap_router": (router_lift / self_gap) if self_denom_ok else None,
            "frac_ceiling_gap_within_shared": (within_lift / self_gap) if self_denom_ok else None,
            "frac_ceiling_gap_synergy": (syn_self_pt / self_gap) if self_denom_ok else None,
        },
    }


def _compute_dual_pos_stats_block(
    vals_by_arm: Mapping[str, np.ndarray],
    clusters: Sequence[str],
    strata: Sequence[str],
    *,
    is_binary: bool,
    n_boot: int,
    seed_prefix: str,
) -> dict[str, Any]:
    """Compute paired dual-position `[p_subj, t_ans]` 2x2 factorial, paired contrasts, and ceiling-gap closure shares."""
    n = int(vals_by_arm["C00"].size)
    if n < 2:
        return {"status": "too_few_samples", "n": n}

    # 1. Core matched 2x2 factorial over `[base, C_shuf, C00, C10_dual, C01_dual, C11_clamp_both_dual, C11_self_swap]`
    dual_factorial_vals = {
        "base": vals_by_arm["base"],
        "C_shuf": vals_by_arm["C_shuf"],
        "C00": vals_by_arm["C00"],
        "C10": vals_by_arm["C10_dual"],
        "C01": vals_by_arm["C01_dual"],
        "C11_clamp_both": vals_by_arm["C11_clamp_both_dual"],
        "C11_self_swap": vals_by_arm["C11_self_swap"],
    }
    base_block = _compute_factorial_stats_block(
        dual_factorial_vals,
        clusters=clusters,
        strata=strata,
        is_binary=is_binary,
        n_boot=n_boot,
        seed_prefix=f"{seed_prefix}__dual",
    )

    # 2. Explicit per-arm summary table for all dual-pos + reference arms
    all_arm_names = (
        "base",
        "C_shuf",
        "C00",
        "C10",
        "C01",
        "C11_clamp_both",
        "C10_dual",
        "C01_dual",
        "C11_clamp_both_dual",
        "C01_ans_only",
        "C11_self_swap",
    )
    arms_explicit: dict[str, Any] = {}
    for a in all_arm_names:
        arr = np.asarray(vals_by_arm[a], dtype=np.float64)
        ci_a = paired_bootstrap_ci(
            arr,
            n_boot=n_boot,
            seed=(seed_prefix, "dual_arm", a),
            clusters=clusters,
            strata=strata,
        )
        arms_explicit[a] = {
            "mean": float(arr.mean()),
            "ci_low": float(ci_a["ci_low"]),
            "ci_high": float(ci_a["ci_high"]),
            "se": float(ci_a["se"]),
            "n_hits": int(arr.sum()) if is_binary else None,
        }

    def _pair_contrast(a_name: str, b_name: str, tag: str) -> dict[str, Any]:
        xa = np.asarray(vals_by_arm[a_name], dtype=np.float64)
        xb = np.asarray(vals_by_arm[b_name], dtype=np.float64)
        ci = paired_bootstrap_ci(
            xa,
            xb,
            n_boot=n_boot,
            seed=(seed_prefix, "dual_cmp", tag),
            clusters=clusters,
            strata=strata,
        )
        res: dict[str, Any] = {
            "diff": float(ci["point"]),
            "ci_low": float(ci["ci_low"]),
            "ci_high": float(ci["ci_high"]),
            "se": float(ci["se"]),
            "cluster_boot_p": float(ci["p_value"]),
        }
        if is_binary:
            mc = mcnemar_exact(xa.astype(np.int64), xb.astype(np.int64))
            res["mcnemar"] = mc
            res["mcnemar_p"] = float(mc["p_value"])
        return res

    paired_comparisons = {
        "C01_dual_minus_C01": _pair_contrast("C01_dual", "C01", "c01_dual_vs_c01"),
        "C10_dual_minus_C10": _pair_contrast("C10_dual", "C10", "c10_dual_vs_c10"),
        "C11_clamp_both_dual_minus_C11_clamp_both": _pair_contrast(
            "C11_clamp_both_dual", "C11_clamp_both", "c11_dual_vs_c11"
        ),
        "C11_self_swap_minus_C11_clamp_both_dual": _pair_contrast(
            "C11_self_swap", "C11_clamp_both_dual", "self_vs_c11_dual"
        ),
        "C01_ans_only_minus_C00": _pair_contrast("C01_ans_only", "C00", "c01_ans_vs_c00"),
        "C01_dual_minus_C01_ans_only": _pair_contrast("C01_dual", "C01_ans_only", "c01_dual_vs_c01_ans"),
        "C01_dual_minus_C00": _pair_contrast("C01_dual", "C00", "c01_dual_vs_c00"),
        "C10_dual_minus_C00": _pair_contrast("C10_dual", "C00", "c10_dual_vs_c00"),
        "C11_clamp_both_dual_minus_C00": _pair_contrast("C11_clamp_both_dual", "C00", "c11_dual_vs_c00"),
        "C10_dual_minus_C01_dual": _pair_contrast("C10_dual", "C01_dual", "c10_dual_vs_c01_dual"),
    }

    c00 = np.asarray(vals_by_arm["C00"], dtype=np.float64)
    c01 = np.asarray(vals_by_arm["C01"], dtype=np.float64)
    c11_s = np.asarray(vals_by_arm["C11_clamp_both"], dtype=np.float64)
    c10_d = np.asarray(vals_by_arm["C10_dual"], dtype=np.float64)
    c01_d = np.asarray(vals_by_arm["C01_dual"], dtype=np.float64)
    c11_d = np.asarray(vals_by_arm["C11_clamp_both_dual"], dtype=np.float64)
    c01_a = np.asarray(vals_by_arm["C01_ans_only"], dtype=np.float64)
    c_self = np.asarray(vals_by_arm["C11_self_swap"], dtype=np.float64)

    self_gap = float((c_self - c00).mean())
    denom_ok = abs(self_gap) > 1e-12

    def _share(num: float) -> float | None:
        return (num / self_gap) if denom_ok else None

    ceiling_gap_closure = {
        "total_ceiling_gap_C11_self_swap_minus_C00": self_gap,
        "C01_subj_gap_closure_share": _share(float((c01 - c00).mean())),
        "C01_ans_only_gap_closure_share": _share(float((c01_a - c00).mean())),
        "C01_dual_gap_closure_share": _share(float((c01_d - c00).mean())),
        "C10_dual_gap_closure_share": _share(float((c10_d - c00).mean())),
        "C11_clamp_both_subj_gap_closure_share": _share(float((c11_s - c00).mean())),
        "C11_clamp_both_dual_gap_closure_share": _share(float((c11_d - c00).mean())),
        "remaining_non_moe_dual_gap_share": _share(float((c_self - c11_d).mean())),
        "incremental_C01_dual_minus_C01_closure_share": _share(float((c01_d - c01).mean())),
        "incremental_C11_dual_minus_C11_closure_share": _share(float((c11_d - c11_s).mean())),
    }

    return {
        **base_block,
        "arms_all": arms_explicit,
        "paired_comparisons": paired_comparisons,
        "ceiling_gap_closure": ceiling_gap_closure,
    }


# ---------------------------------------------------------------------------
# MoE Barrier-3 Frame Geometry + Active-Expert E1.5 (R_out, R_delta, R_mid)
# ---------------------------------------------------------------------------


def _fit_joint_procrustes_fp64(
    X_mid_A: np.ndarray,
    X_mid_B: np.ndarray,
    D_mlp_A: np.ndarray,
    D_mlp_B: np.ndarray,
    eps: float = 1e-8,
    *,
    device: str | torch.device | None = None,
) -> ProcrustesMap:
    """Fit ONE single global fp64 orthogonal/semi-orthogonal map R_joint on variance-normalized [h_mid ; d_mlp]."""
    linalg_dev = resolve_linalg_device(device)
    with torch.no_grad():
        xm_a = torch.as_tensor(X_mid_A, dtype=torch.float64, device=linalg_dev)
        xm_b = torch.as_tensor(X_mid_B, dtype=torch.float64, device=linalg_dev)
        dm_a = torch.as_tensor(D_mlp_A, dtype=torch.float64, device=linalg_dev)
        dm_b = torch.as_tensor(D_mlp_B, dtype=torch.float64, device=linalg_dev)

        xm_a_c = xm_a - xm_a.mean(dim=0)
        xm_b_c = xm_b - xm_b.mean(dim=0)
        dm_a_c = dm_a - dm_a.mean(dim=0)
        dm_b_c = dm_b - dm_b.mean(dim=0)

        nx_a = float(torch.linalg.norm(xm_a_c).clamp_min(eps).item())
        nx_b = float(torch.linalg.norm(xm_b_c).clamp_min(eps).item())
        nd_a = float(torch.linalg.norm(dm_a_c).clamp_min(eps).item())
        nd_b = float(torch.linalg.norm(dm_b_c).clamp_min(eps).item())

        z_joint_a = torch.cat([xm_a_c / nx_a, dm_a_c / nd_a], dim=0)
        z_joint_b = torch.cat([xm_b_c / nx_b, dm_b_c / nd_b], dim=0)
        return fit_procrustes(z_joint_a, z_joint_b, device=linalg_dev).to("cpu")


def _norm_frob_cos(R1: torch.Tensor, R2: torch.Tensor) -> float:
    r1 = R1.detach().to(device="cpu", dtype=torch.float64)
    r2 = R2.detach().to(device="cpu", dtype=torch.float64)
    denom = float((torch.linalg.norm(r1) * torch.linalg.norm(r2)).clamp_min(1e-12).item())
    return float((r1 * r2).sum().item() / denom)


def _centered_heldout_metrics(
    Z_A_fit: np.ndarray,
    Z_B_fit: np.ndarray,
    Z_A_test: np.ndarray,
    Z_B_test: np.ndarray,
    R_mat: torch.Tensor,
) -> dict[str, float]:
    """Evaluate strictly centered held-out cosine & R^2 using train means `(mu_A_fit, mu_B_fit)` (Lesson #45)."""
    za_f = torch.as_tensor(Z_A_fit, dtype=torch.float64)
    zb_f = torch.as_tensor(Z_B_fit, dtype=torch.float64)
    za_t = torch.as_tensor(Z_A_test, dtype=torch.float64)
    zb_t = torch.as_tensor(Z_B_test, dtype=torch.float64)
    R64 = R_mat.detach().to(device="cpu", dtype=torch.float64)

    mu_a = za_f.mean(dim=0)
    mu_b = zb_f.mean(dim=0)
    za_fc = za_f - mu_a
    zb_fc = zb_f - mu_b
    proj_fc = za_fc @ R64.T
    s_push = float((torch.linalg.norm(zb_fc) / torch.linalg.norm(proj_fc).clamp_min(1e-12)).item())

    za_tc = za_t - mu_a
    zb_tc = zb_t - mu_b
    pred_tc = s_push * (za_tc @ R64.T)

    cos_per = F.cosine_similarity(pred_tc, zb_tc, dim=-1)
    ss_res = float(((zb_tc - pred_tc) ** 2).sum().item())
    ss_tot = float((zb_tc ** 2).sum().clamp_min(1e-12).item())
    r2 = 1.0 - (ss_res / ss_tot)
    return {
        "mean_centered_cos": float(cos_per.mean().item()),
        "median_centered_cos": float(cos_per.median().item()),
        "centered_r2": float(r2),
        "s_push": s_push,
    }


def compute_moe_frame_geometry(
    *,
    h_mid_A_fit: np.ndarray,
    d_mlp_A_fit: np.ndarray,
    h_out_A_fit: np.ndarray,
    h_mid_B_fit: np.ndarray,
    d_mlp_B_fit: np.ndarray,
    h_out_B_fit: np.ndarray,
    h_mid_A_test: np.ndarray,
    d_mlp_A_test: np.ndarray,
    h_out_A_test: np.ndarray,
    h_mid_B_test: np.ndarray,
    d_mlp_B_test: np.ndarray,
    h_out_B_test: np.ndarray,
    map_mid: ProcrustesMap,
    map_delta: ProcrustesMap,
    map_out: ProcrustesMap,
    map_joint: ProcrustesMap,
    map_shuf: ProcrustesMap,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Compute MoE Barrier-3 frame geometry: matrix traces, split-half reliability, and centered POOL_TEST cosines."""
    linalg_dev = resolve_linalg_device(device)
    traces = {
        "cos_R_mid_vs_R_delta": _norm_frob_cos(map_mid.R, map_delta.R),
        "cos_R_mid_vs_R_out": _norm_frob_cos(map_mid.R, map_out.R),
        "cos_R_delta_vs_R_out": _norm_frob_cos(map_delta.R, map_out.R),
        "cos_R_joint_vs_R_mid": _norm_frob_cos(map_joint.R, map_mid.R),
        "cos_R_joint_vs_R_delta": _norm_frob_cos(map_joint.R, map_delta.R),
        "cos_R_joint_vs_R_out": _norm_frob_cos(map_joint.R, map_out.R),
    }

    # Split-half reliability on POOL_FIT (Lesson #49 — controls for Marchenko-Pastur bulk noise!)
    n_fit = int(h_mid_A_fit.shape[0])
    split_half: dict[str, Any] = {"available": False, "n_fit": n_fit}
    if n_fit >= 8:
        h1 = slice(0, n_fit // 2)
        h2 = slice(n_fit // 2, 2 * (n_fit // 2))
        r_mid_1 = fit_procrustes(h_mid_A_fit[h1], h_mid_B_fit[h1], device=linalg_dev).R.cpu()
        r_mid_2 = fit_procrustes(h_mid_A_fit[h2], h_mid_B_fit[h2], device=linalg_dev).R.cpu()
        r_del_1 = fit_procrustes(d_mlp_A_fit[h1], d_mlp_B_fit[h1], device=linalg_dev).R.cpu()
        r_del_2 = fit_procrustes(d_mlp_A_fit[h2], d_mlp_B_fit[h2], device=linalg_dev).R.cpu()
        r_out_1 = fit_procrustes(h_out_A_fit[h1], h_out_B_fit[h1], device=linalg_dev).R.cpu()
        r_out_2 = fit_procrustes(h_out_A_fit[h2], h_out_B_fit[h2], device=linalg_dev).R.cpu()
        split_half = {
            "available": True,
            "n_half": n_fit // 2,
            "self_mid_h1_h2": _norm_frob_cos(r_mid_1, r_mid_2),
            "self_delta_h1_h2": _norm_frob_cos(r_del_1, r_del_2),
            "self_out_h1_h2": _norm_frob_cos(r_out_1, r_out_2),
            "cross_mid_h1_vs_delta_h2": _norm_frob_cos(r_mid_1, r_del_2),
            "cross_mid_h2_vs_delta_h1": _norm_frob_cos(r_mid_2, r_del_1),
            "cross_mid_h1_vs_out_h2": _norm_frob_cos(r_mid_1, r_out_2),
        }

    maps_dict = {
        "R_mid": map_mid.R,
        "R_delta": map_delta.R,
        "R_out": map_out.R,
        "R_joint": map_joint.R,
        "R_shuf": map_shuf.R,
    }
    heldout: dict[str, dict[str, Any]] = {}
    for target_name, (af, bf, at, bt) in (
        ("h_mid", (h_mid_A_fit, h_mid_B_fit, h_mid_A_test, h_mid_B_test)),
        ("d_mlp", (d_mlp_A_fit, d_mlp_B_fit, d_mlp_A_test, d_mlp_B_test)),
        ("h_out", (h_out_A_fit, h_out_B_fit, h_out_A_test, h_out_B_test)),
    ):
        heldout[target_name] = {
            mname: _centered_heldout_metrics(af, bf, at, bt, r_mat)
            for mname, r_mat in maps_dict.items()
        }

    return {
        "n_fit": n_fit,
        "n_test": int(h_mid_A_test.shape[0]),
        "d_A": int(map_out.d_A),
        "d_B": int(map_out.d_B),
        "matrix_traces": traces,
        "split_half_reliability": split_half,
        "heldout_centered_pool_test": heldout,
    }


def run_v4_e15_moe_dictionary(
    w_down_A: torch.Tensor,  # [d_A, d_act_A] (already post_ffn_norm-scaled if present)
    w_down_B: torch.Tensor,  # [d_B, E*d_exp] (already post_ffn_norm-scaled if present)
    donor_active_energy: torch.Tensor,  # [d_act_A]
    recip_active_energy: torch.Tensor,  # [E*d_exp]
    map_obj: ProcrustesMap,
    *,
    map_label: str,
    l_A: int,
    l_B: int,
    z_a_fit: np.ndarray,
    z_b_fit: np.ndarray,
    top_n: int = 512,
    n_q_draws: int = 5,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Active-expert E1.5 dictionary alignment under `map_obj` (`raw` & `col_demeaned` vs 5-draw `Q_N` & `R_rand`)."""
    w_a = w_down_A.detach().float().cpu()
    w_b = w_down_B.detach().float().cpu()
    d_a, d_act_a = w_a.shape
    d_b, d_act_b = w_b.shape
    n_h = min(int(top_n), d_act_a, d_act_b)

    e_a = donor_active_energy.detach().float().cpu()
    e_b = recip_active_energy.detach().float().cpu()
    if int(e_a.numel()) != d_act_a or int(e_b.numel()) != d_act_b:
        raise ValueError(
            f"Active energy length mismatch: e_a={e_a.numel()} vs {d_act_a}, e_b={e_b.numel()} vs {d_act_b}"
        )

    sel_a = torch.topk(e_a, k=n_h, largest=True).indices
    sel_b = torch.topk(e_b, k=n_h, largest=True).indices

    R = map_obj.R.detach().float().cpu()
    R_rand = make_random_orth_map(
        map_obj,
        seed=("v4_exp5_e15_rand", map_label, l_A, l_B),
        Z_A=z_a_fit,
        Z_B=z_b_fit,
    ).R.detach().float().cpu()

    w_a_sub_raw = w_a.index_select(1, sel_a)  # [d_A, n_h]
    w_b_sub_raw = w_b.index_select(1, sel_b)  # [d_B, n_h]

    def _chunked_max_cos_vs_all_b(u_m_sub: torch.Tensor, u_b_full: torch.Tensor, chunk_cols: int = 8192) -> np.ndarray:
        """Compute max_j |<u_m_sub[:, i], u_b_full[:, j]>| without materializing a huge [N, 100k] matrix."""
        best = torch.full((u_m_sub.shape[1],), -1.0, dtype=torch.float32)
        u_m_t = u_m_sub.transpose(0, 1)  # [n_h, d_B]
        for s in range(0, u_b_full.shape[1], chunk_cols):
            e = min(u_b_full.shape[1], s + chunk_cols)
            sim_c = (u_m_t @ u_b_full[:, s:e]).abs().max(dim=1).values
            best = torch.maximum(best, sim_c)
        return best.numpy().astype(np.float64)

    def _run_variant(variant_name: str, demean_cols: bool) -> dict[str, Any]:
        if demean_cols:
            w_a_s = w_a_sub_raw - w_a_sub_raw.mean(dim=1, keepdim=True)
            w_b_s = w_b_sub_raw - w_b_sub_raw.mean(dim=1, keepdim=True)
            w_b_mean = w_b.mean(dim=1, keepdim=True)
            u_b_all = F.normalize(w_b - w_b_mean, dim=0)
        else:
            w_a_s = w_a_sub_raw
            w_b_s = w_b_sub_raw
            u_b_all = F.normalize(w_b, dim=0)

        u_a_s = F.normalize(w_a_s, dim=0)
        u_b_s = F.normalize(w_b_s, dim=0)

        def _eval_sub(w_mapped_sub: torch.Tensor) -> dict[str, Any]:
            u_m = F.normalize(w_mapped_sub, dim=0)
            sim_all = _chunked_max_cos_vs_all_b(u_m, u_b_all)
            sim_sub = (u_m.transpose(0, 1) @ u_b_s).abs().numpy()
            row_ind, col_ind = linear_sum_assignment(-sim_sub)
            hung_vals = sim_sub[row_ind, col_ind].astype(np.float64)
            max_sub = sim_sub.max(axis=1).astype(np.float64)
            return {
                "mean_max_cos_topN_vs_allB": float(sim_all.mean()),
                "mean_max_cos_topN": float(max_sub.mean()),
                "hungarian_mean_cos_topN": float(hung_vals.mean()),
                "_max_cos_sub": max_sub,
                "_max_cos_allB": sim_all,
                "_hungarian_vals": hung_vals,
            }

        res_true = _eval_sub(R @ w_a_s)
        res_rand = _eval_sub(R_rand @ w_a_s)

        q_nb_runs = []
        q_na_runs = []
        for q_seed in range(n_q_draws):
            q_tr = make_q2pi_transform(layer_idx=l_A, d_act=n_h, seed=q_seed, device="cpu")
            q_nb_runs.append(_eval_sub(R @ q_tr.forward(u_a_s)))
            q_na_runs.append(_eval_sub(R @ q_tr.forward(w_a_s)))

        def _avg_q(runs: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "n_q_draws": len(runs),
                "mean_max_cos_topN_vs_allB": float(np.mean([r["mean_max_cos_topN_vs_allB"] for r in runs])),
                "mean_max_cos_topN": float(np.mean([r["mean_max_cos_topN"] for r in runs])),
                "hungarian_mean_cos_topN": float(np.mean([r["hungarian_mean_cos_topN"] for r in runs])),
                "std_max_cos_topN_across_draws": float(np.std([r["mean_max_cos_topN"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
                "std_hungarian_across_draws": float(np.std([r["hungarian_mean_cos_topN"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
            }

        q_nb = _avg_q(q_nb_runs)
        q_na = _avg_q(q_na_runs)

        ci_max_vs_q_nb = paired_bootstrap_ci(
            res_true["_max_cos_sub"],
            np.full_like(res_true["_max_cos_sub"], q_nb["mean_max_cos_topN"]),
            n_boot=n_boot,
            seed=("e15", map_label, variant_name, "max_q_nb"),
        )
        ci_hung_vs_q_nb = paired_bootstrap_ci(
            res_true["_hungarian_vals"],
            np.full_like(res_true["_hungarian_vals"], q_nb["hungarian_mean_cos_topN"]),
            n_boot=n_boot,
            seed=("e15", map_label, variant_name, "hung_q_nb"),
        )
        ci_allB_vs_q_nb = paired_bootstrap_ci(
            res_true["_max_cos_allB"],
            np.full_like(res_true["_max_cos_allB"], q_nb["mean_max_cos_topN_vs_allB"]),
            n_boot=n_boot,
            seed=("e15", map_label, variant_name, "allB_q_nb"),
        )
        ci_max_vs_q_na = paired_bootstrap_ci(
            res_true["_max_cos_sub"],
            np.full_like(res_true["_max_cos_sub"], q_na["mean_max_cos_topN"]),
            n_boot=n_boot,
            seed=("e15", map_label, variant_name, "max_q_na"),
        )
        ci_max_vs_rand = paired_bootstrap_ci(
            res_true["_max_cos_sub"],
            res_rand["_max_cos_sub"],
            n_boot=n_boot,
            seed=("e15", map_label, variant_name, "max_rand"),
        )
        ci_hung_vs_rand = paired_bootstrap_ci(
            res_true["_hungarian_vals"],
            res_rand["_hungarian_vals"],
            n_boot=n_boot,
            seed=("e15", map_label, variant_name, "hung_rand"),
        )

        def _strip(d: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in d.items() if not k.startswith("_")}

        return {
            "variant": variant_name,
            "R_Wdown_A": _strip(res_true),
            "R_Wdown_A_Q_topN_norm_before_5draws": q_nb,
            "R_Wdown_A_Q_topN_norm_after_5draws": q_na,
            "R_rand_Wdown_A": _strip(res_rand),
            "delta_max_cos_vs_q_norm_before": ci_max_vs_q_nb,
            "delta_hungarian_vs_q_norm_before": ci_hung_vs_q_nb,
            "delta_max_cos_allB_vs_q_norm_before": ci_allB_vs_q_nb,
            "delta_max_cos_vs_q_norm_after": ci_max_vs_q_na,
            "delta_max_cos_vs_rand": ci_max_vs_rand,
            "delta_hungarian_vs_rand": ci_hung_vs_rand,
        }

    return {
        "map_label": map_label,
        "l_A": int(l_A),
        "l_B": int(l_B),
        "d_act_A": int(d_act_a),
        "d_act_B": int(d_act_b),
        "top_n": int(n_h),
        "col_selection_criterion": "symmetric_routed_active_write_energy",
        "frac_recip_experts_nonzero_energy": float((e_b > 0).float().mean().item()),
        "raw": _run_variant("raw", demean_cols=False),
        "col_demeaned": _run_variant("col_demeaned", demean_cols=True),
    }


# ---------------------------------------------------------------------------
# Synthetic Fused-3D MoE Parity Verification (Transformers 5.x OLMoE & Qwen3-MoE)
# ---------------------------------------------------------------------------


def _verify_synthetic_fused3d_moe_parity(
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    *,
    check_dual_pos: bool = False,
) -> dict[str, Any]:
    """Verify `CausalMoEClampHook` & `G_MOE_PARITY` on synthetic transformers-5.x `fused_3d` MoE blocks.

    Exercises BOTH:
      - OLMoE-style (`norm_topk_prob=False`, tuple `TopKRouter`, fused 3D `gate_up_proj`/`down_proj`)
      - Qwen3-MoE-style (`norm_topk_prob=True`, tuple `TopKRouter`, fused 3D + `shared_expert`)
    """
    from types import SimpleNamespace
    from studies.keygraft.dryrun import SyntheticCausalSelfAttention, SyntheticRMSNorm, SyntheticSwiGLUMLP

    class _SynthTopKRouter(nn.Module):
        def __init__(self, d: int, num_experts: int, top_k: int, norm_topk_prob: bool) -> None:
            super().__init__()
            self.num_experts = num_experts
            self.top_k = top_k
            self.norm_topk_prob = norm_topk_prob
            self.weight = nn.Parameter(torch.randn(num_experts, d) * 0.2)

        def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            logits = F.linear(flat, self.weight)
            probs = F.softmax(logits.float(), dim=-1)
            topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            if self.norm_topk_prob:
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            return logits, topk_w.to(logits.dtype), topk_idx

    class _SynthFused3DExperts(nn.Module):
        def __init__(self, num_experts: int, d: int, d_exp: int) -> None:
            super().__init__()
            self.num_experts = num_experts
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * d_exp, d) * 0.15)
            self.down_proj = nn.Parameter(torch.randn(num_experts, d, d_exp) * 0.15)
            self.act_fn = nn.SiLU()

        def forward(
            self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
        ) -> torch.Tensor:
            out = torch.zeros_like(hidden_states)
            for e in range(self.num_experts):
                mask = top_k_index == e
                if not bool(mask.any().item()):
                    continue
                tok_idx, slot_idx = torch.where(mask)
                gate, up = F.linear(hidden_states[tok_idx], self.gate_up_proj[e]).chunk(2, dim=-1)
                h = self.act_fn(gate) * up
                contrib = F.linear(h, self.down_proj[e]) * top_k_weights[tok_idx, slot_idx].unsqueeze(-1)
                out.index_add_(0, tok_idx, contrib.to(out.dtype))
            return out

    class _SynthFusedMoeBlock(nn.Module):
        def __init__(
            self, d: int, num_experts: int, top_k: int, d_exp: int, norm_topk_prob: bool, with_shared: bool
        ) -> None:
            super().__init__()
            self.norm_topk_prob = norm_topk_prob
            self.top_k = top_k
            self.gate = _SynthTopKRouter(d, num_experts, top_k, norm_topk_prob)
            self.experts = _SynthFused3DExperts(num_experts, d, d_exp)
            self.shared_expert = SyntheticSwiGLUMLP(d, d_exp) if with_shared else None

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            b, t, d = hidden_states.shape
            flat = hidden_states.reshape(-1, d)
            _, top_k_weights, top_k_index = self.gate(flat)
            out = self.experts(flat, top_k_index, top_k_weights).reshape(b, t, d)
            if self.shared_expert is not None:
                out = out + self.shared_expert(hidden_states)
            return out

    class _SynthFusedLayer(nn.Module):
        def __init__(self, d: int, e: int, k: int, d_exp: int, norm_topk_prob: bool, with_shared: bool) -> None:
            super().__init__()
            self.input_layernorm = SyntheticRMSNorm(d)
            self.self_attn = SyntheticCausalSelfAttention(d, num_heads=4)
            self.post_attention_layernorm = SyntheticRMSNorm(d)
            self.mlp = _SynthFusedMoeBlock(d, e, k, d_exp, norm_topk_prob, with_shared)

        def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
            hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
            return hidden_states

    class _SynthFusedLM(nn.Module):
        def __init__(self, norm_topk_prob: bool, with_shared: bool, seed: int) -> None:
            super().__init__()
            torch.manual_seed(seed)
            self.config = SimpleNamespace(
                vocab_size=256,
                hidden_size=32,
                num_hidden_layers=3,
                num_experts=6,
                num_experts_per_tok=2,
                norm_topk_prob=norm_topk_prob,
            )
            bb = nn.Module()
            bb.embed_tokens = nn.Embedding(256, 32)
            bb.layers = nn.ModuleList(
                [_SynthFusedLayer(32, 6, 2, 16, norm_topk_prob, with_shared) for _ in range(3)]
            )
            bb.norm = SyntheticRMSNorm(32)
            self.model = bb
            self.lm_head = nn.Linear(32, 256, bias=False)
            self.eval()

        def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
            x = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                x = layer(x)
            return SimpleNamespace(logits=self.lm_head(self.model.norm(x)))

    tok = build_synthetic_tokenizer(add_bos=False, vocab_size=256)
    syn_facts = make_synthetic_popqa_fixture(n_per_relation=8)[:3]
    reports: dict[str, Any] = {}
    for tag, ntp, sh, sd in (
        ("fused_3d_olmoe_style_norm_false", False, False, 101),
        ("fused_3d_qwen3_style_norm_true_shared", True, True, 202),
    ):
        m = _SynthFusedLM(norm_topk_prob=ntp, with_shared=sh, seed=sd).to(device=device, dtype=dtype)
        ad = inspect_model(m, warn_on_post_norm=False)
        assert ad.get_layer(1).experts_format == "fused_3d"
        assert ad.get_layer(1).norm_topk_prob == ntp
        rep = run_g_moe_parity_check(
            ad,
            tok,
            syn_facts,
            post_layers=[1, 2],
            device=device,
            n_prompts=3,
            check_dual_pos=check_dual_pos,
        )
        reports[tag] = {
            "passed": rep["passed"],
            "dual_pos_passed": rep.get("dual_pos_passed", True),
            "experts_format": rep["experts_format"],
            "norm_topk_prob": rep["effective_norm_topk_prob"],
            "has_shared_expert": rep["has_shared_expert"],
            "max_abs_logit_diff": rep["max_abs_logit_diff"],
            "dual_pos_max_abs_logit_diff": (
                rep["dual_pos"]["delta_max_abs_logit_diff"] if "dual_pos" in rep else None
            ),
        }
    return reports


# ---------------------------------------------------------------------------
# CLI & Main Runner
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KEYGRAFT v4 EXP-5 / EXP-5b (2x2 Causal MoE Router x Shared-Expert Clamp, Dual-Pos & Active-Expert E1.5)"
    )
    parser.add_argument("--donor", type=str, default="NousResearch/Meta-Llama-3.1-8B")
    parser.add_argument("--recipient", type=str, default="allenai/OLMoE-1B-7B-0924")
    parser.add_argument("--l-a", type=int, default=None, help="Donor layer index (default: 8 real, 1 synthetic)")
    parser.add_argument("--l-b", type=int, default=None, help="Recipient MoE layer index (default: 4 real, 1 synthetic)")
    parser.add_argument("--out-dir", type=str, default="results/keygraft/v4_exp5_moe")
    parser.add_argument("--n-fit", type=int, default=2000, help="Stratified POOL_FIT count for Procrustes (e.g. 500 or 2000)")
    parser.add_argument("--max-pairs", type=int, default=350, help="Max TEST_BOTH_KNOWN swap pairs for EXP-5")
    parser.add_argument("--max-new-tokens", type=int, default=12, help="Greedy decode length for screening & EXP-5")
    parser.add_argument(
        "--clamp-positions",
        type=str,
        choices=("subj", "ans", "subj_and_ans"),
        default="subj",
        help="Token position(s) for MoE clamping in the primary 7-arm factorial ('subj', 'ans', or 'subj_and_ans')",
    )
    parser.add_argument(
        "--also-eval-dual-pos",
        action="store_true",
        help=(
            "After canonical 7-arm p_subj factorial, immediately evaluate paired dual-position [p_subj, t_ans] "
            "arms (C10_dual, C01_dual, C11_clamp_both_dual) + C01_ans_only on the exact same model and test_pairs"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume Donor Pass 1 from cached stage_donor.pt if present and matching (donor, l_A, n_fit, manifest_sha256)",
    )
    parser.add_argument(
        "--donor-cache",
        type=str,
        default=None,
        help="Optional explicit path to stage_donor.pt cache file (default: <out_dir>/stage_donor.pt)",
    )
    parser.add_argument("--skip-e15", action="store_true", help="Skip active-expert E1.5 dictionary alignment")
    parser.add_argument("--dryrun-synthetic", action="store_true", help="Fast synthetic end-to-end verification")
    parser.add_argument(
        "--dryrun-dtype",
        "--dtype",
        dest="dryrun_dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help="Weight dtype for --dryrun-synthetic models ('float32' or 'bfloat16'; alias: --dtype)",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-boot", type=int, default=5000, help="Cluster bootstrap draws (capped to 500 in synthetic dryrun)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--device-map",
        type=str,
        choices=("single", "auto"),
        default="single",
        help="GPU placement mode: 'single' (auto-upgrades to 'auto' if >1 GPU & VRAM < 70GB) or 'auto'",
    )
    return parser.parse_args(argv)


def _summarize_routing_overlap_arrays(
    moe_post_layers: Sequence[int],
    sf_mat: np.ndarray,
    jc_mat: np.ndarray,
    t1_mat: np.ndarray,
) -> dict[str, Any]:
    """Summarize `[n_pairs, n_ml]` routing overlap arrays across layers."""
    per_layer: dict[str, Any] = {}
    for li_pos, li in enumerate(moe_post_layers):
        col_sf = sf_mat[:, li_pos]
        col_jc = jc_mat[:, li_pos]
        col_t1 = t1_mat[:, li_pos]
        fin = np.isfinite(col_sf)
        per_layer[str(li)] = {
            "mean_shared_expert_frac": float(col_sf[fin].mean()) if fin.any() else None,
            "mean_router_jaccard": float(col_jc[fin].mean()) if fin.any() else None,
            "top1_match_rate": float(col_t1[fin].mean()) if fin.any() else None,
            "frac_any_shared_expert": float((col_sf[fin] > 0.0).mean()) if fin.any() else None,
        }
    return {
        "mean_shared_expert_frac_all_post_layers": float(np.nanmean(sf_mat)) if np.isfinite(sf_mat).any() else None,
        "mean_router_jaccard_all_post_layers": float(np.nanmean(jc_mat)) if np.isfinite(jc_mat).any() else None,
        "mean_top1_match_rate_all_post_layers": float(np.nanmean(t1_mat)) if np.isfinite(t1_mat).any() else None,
        "per_layer": per_layer,
    }


DONOR_STAGE_CACHE_SCHEMA_VERSION = "keygraft_v4_exp5_donor_cache_v1"


def _try_load_donor_stage_cache(
    cache_path: Path,
    *,
    donor_name: str,
    l_A: int,
    n_fit: int,
    dataset_manifest_sha256: str,
    fit_fact_ids: Sequence[str],
    test_fact_ids: Sequence[str],
    max_new_tokens: int,
    skip_e15: bool,
    is_syn: bool,
    dryrun_dtype: str,
) -> tuple[dict[str, Any] | None, str]:
    """Validate and load `stage_donor.pt` if it matches `(donor, l_A, n_fit, manifest_sha256, ...)`."""
    if not cache_path.is_file():
        return None, f"cache file not found at {cache_path}"
    cached = load_torch(cache_path, map_location="cpu")
    if not isinstance(cached, dict):
        return None, "cache payload is not a dict"
    required_keys = (
        "donor_pass_t0",
        "donor_fit_ext",
        "donor_test_ext",
        "w_down_A_cpu",
        "donor_active_energy_cpu",
        "donor_meta",
        "dataset_manifest_sha256",
    )
    missing = [k for k in required_keys if k not in cached]
    if missing:
        return None, f"missing keys {missing}"

    ck = cached.get("cache_key", {})
    if not isinstance(ck, dict):
        return None, "missing cache_key metadata"
    if cached.get("schema_version") != DONOR_STAGE_CACHE_SCHEMA_VERSION:
        return None, f"schema_version mismatch ({cached.get('schema_version')!r})"

    if ck.get("donor") != donor_name:
        return None, f"donor mismatch ({ck.get('donor')!r} != {donor_name!r})"
    if ck.get("l_A") != int(l_A):
        return None, f"l_A mismatch ({ck.get('l_A')!r} != {int(l_A)!r})"
    if ck.get("n_fit") != int(n_fit):
        return None, f"n_fit mismatch ({ck.get('n_fit')!r} != {int(n_fit)!r})"
    if cached.get("dataset_manifest_sha256") != dataset_manifest_sha256:
        return (
            None,
            f"manifest_sha256 mismatch ({cached.get('dataset_manifest_sha256')!r} != {dataset_manifest_sha256!r})",
        )
    if bool(ck.get("dryrun_synthetic", False)) != bool(is_syn):
        return None, f"dryrun_synthetic mismatch ({ck.get('dryrun_synthetic')!r} != {is_syn!r})"
    if is_syn and str(ck.get("dryrun_dtype", "float32")) != str(dryrun_dtype):
        return None, f"dryrun_dtype mismatch ({ck.get('dryrun_dtype')!r} != {dryrun_dtype!r})"
    if ck.get("max_new_tokens") is not None and int(ck["max_new_tokens"]) != int(max_new_tokens):
        return None, f"max_new_tokens mismatch ({ck.get('max_new_tokens')!r} != {int(max_new_tokens)!r})"
    if list(ck.get("fit_fact_ids", [])) != list(fit_fact_ids):
        return None, "fit_fact_ids sequence mismatch"
    if list(ck.get("test_fact_ids", [])) != list(test_fact_ids):
        return None, "test_fact_ids sequence mismatch"
    if (not skip_e15) and (
        cached["w_down_A_cpu"] is None or cached["donor_active_energy_cpu"] is None
    ):
        return None, "cache created with --skip-e15 but current run requires E1.5 donor tensors"

    return cached, "ok"


def run_exp5_moe(args: argparse.Namespace) -> dict[str, Any]:
    configure_blas_threads(8)
    t_start = time.perf_counter()
    device = resolve_device(args.device)
    if args.dryrun_synthetic and args.device == "auto":
        device = torch.device("cpu")
    linalg_dev = resolve_linalg_device(device)
    dryrun_dtype_str = str(getattr(args, "dryrun_dtype", "float32"))
    syn_dtype = torch.bfloat16 if dryrun_dtype_str == "bfloat16" else torch.float32
    clamp_positions = str(getattr(args, "clamp_positions", "subj"))
    also_eval_dual_pos = bool(getattr(args, "also_eval_dual_pos", False))
    resume_flag = bool(getattr(args, "resume", False))
    donor_cache_arg = getattr(args, "donor_cache", None)

    if clamp_positions not in CausalMoEClampHook.VALID_CLAMP_POSITIONS:
        raise ValueError(
            f"Unsupported --clamp-positions={clamp_positions!r}; expected {CausalMoEClampHook.VALID_CLAMP_POSITIONS}"
        )
    if also_eval_dual_pos and clamp_positions != "subj":
        raise ValueError(
            f"--also-eval-dual-pos requires --clamp-positions subj (got --clamp-positions {clamp_positions!r})"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    is_syn = bool(args.dryrun_synthetic)
    l_A = int(args.l_a) if args.l_a is not None else (1 if is_syn else 8)
    l_B = int(args.l_b) if args.l_b is not None else (1 if is_syn else 4)
    n_boot = min(int(args.n_boot), 500) if is_syn else int(args.n_boot)

    donor_name = "synthetic_donor_dense_d32" if is_syn else str(args.donor)
    recip_name = "synthetic_recip_moe_d40" if is_syn else str(args.recipient)
    print(
        f"[v4 EXP-5 MoE] donor={donor_name} (L{l_A}) -> recipient={recip_name} (L{l_B}) | "
        f"n_fit={args.n_fit} | max_pairs={args.max_pairs} | clamp_positions={clamp_positions} | "
        f"also_eval_dual_pos={also_eval_dual_pos} | resume={resume_flag} | device={device} | "
        f"linalg_dev={linalg_dev} | dryrun_dtype={dryrun_dtype_str} | out_dir={out_dir}"
    )

    # ------------------------------------------------------------------
    # Step 0: Load BOTH tokenizers & PopQA filtered dataset BEFORE any model weights
    # ------------------------------------------------------------------
    if is_syn:
        tok_A = build_synthetic_tokenizer(add_bos=True, vocab_size=1024)
        tok_B = build_synthetic_tokenizer(add_bos=False, vocab_size=1024)
    else:
        print("[v4 EXP-5] Loading donor & recipient tokenizers...")
        tok_A = load_hf_tokenizer_v4(donor_name)
        tok_B = load_hf_tokenizer_v4(recip_name)

    facts, drop_report = load_popqa_filtered(tok_A, tok_B, dryrun_synthetic=is_syn)
    dataset_summary = summarize_dataset(facts)
    dataset_manifest_sha256 = str(
        dataset_summary.get("manifest_sha256") or compute_dataset_manifest_sha256(facts)
    )
    pool_fit_all = [f for f in facts if f.split == "POOL_FIT"]
    pool_test_all = [f for f in facts if f.split == "POOL_TEST"]
    fit_facts = select_stratified_fit_facts(pool_fit_all, n_fit=int(args.n_fit))
    test_facts = list(pool_test_all)
    if is_syn:
        test_facts = test_facts[:48]
    test_idx_map = {f.fact_id: i for i, f in enumerate(test_facts)}
    fit_fact_ids = [f.fact_id for f in fit_facts]
    test_fact_ids = [f.fact_id for f in test_facts]

    print(
        f"[v4 EXP-5] PopQA filtered: total={len(facts)} | POOL_FIT_sel={len(fit_facts)}/{len(pool_fit_all)} "
        f"| POOL_TEST={len(test_facts)} | manifest={dataset_manifest_sha256[:12]}..."
    )

    # ------------------------------------------------------------------
    # Step 1: Load Donor A (or Resume from `stage_donor.pt`) -> FREE DONOR A!
    # ------------------------------------------------------------------
    default_donor_cache_path = out_dir / "stage_donor.pt"
    donor_cache_read_path = Path(donor_cache_arg) if donor_cache_arg else default_donor_cache_path
    donor_cache_hit = False

    donor_pass_t0: dict[str, bool]
    donor_fit_ext: dict[str, Any]
    donor_test_ext: dict[str, Any]
    w_down_A_cpu: torch.Tensor | None
    donor_active_energy_cpu: torch.Tensor | None
    donor_meta: dict[str, Any]

    if resume_flag:
        cached_donor, cache_reason = _try_load_donor_stage_cache(
            donor_cache_read_path,
            donor_name=donor_name,
            l_A=l_A,
            n_fit=int(args.n_fit),
            dataset_manifest_sha256=dataset_manifest_sha256,
            fit_fact_ids=fit_fact_ids,
            test_fact_ids=test_fact_ids,
            max_new_tokens=int(args.max_new_tokens),
            skip_e15=bool(args.skip_e15),
            is_syn=is_syn,
            dryrun_dtype=dryrun_dtype_str,
        )
        if cached_donor is not None:
            donor_cache_hit = True
            donor_pass_t0 = cached_donor["donor_pass_t0"]
            donor_fit_ext = cached_donor["donor_fit_ext"]
            donor_test_ext = cached_donor["donor_test_ext"]
            w_down_A_cpu = cached_donor["w_down_A_cpu"]
            donor_active_energy_cpu = cached_donor["donor_active_energy_cpu"]
            donor_meta = dict(cached_donor["donor_meta"])
            print(
                f"[v4 EXP-5][Pass 1] RESUME CACHE HIT ({donor_cache_read_path}) — "
                f"skipping Donor A load, screening & extraction completely!"
            )
        else:
            print(
                f"[v4 EXP-5][Pass 1] Resume requested but donor cache missed ({cache_reason}); "
                "running fresh Donor A Pass 1..."
            )

    if not donor_cache_hit:
        print(f"[v4 EXP-5][Pass 1] Loading Donor A: {donor_name}...")
        if is_syn:
            from studies.keygraft.dryrun import SyntheticCausalLM

            donor: nn.Module = SyntheticCausalLM(
                vocab_size=1024,
                hidden_size=32,
                intermediate_size=96,
                num_layers=4,
                is_moe=False,
                seed_tag="v4_exp5_donor",
            ).to(device=device, dtype=syn_dtype)
        else:
            donor = load_hf_causal_lm_v4(donor_name, device=device, device_map_mode=args.device_map)

        donor_adapter = inspect_model(donor, warn_on_post_norm=True)
        if not (0 <= l_A < donor_adapter.n_layers):
            raise ValueError(f"l_A={l_A} out of range for donor with {donor_adapter.n_layers} layers")
        donor_sanity = run_startup_sanity(donor, tok_A, device=device)
        donor_meta = {
            "donor": donor_name,
            "l_A": l_A,
            "arch": donor_adapter.arch,
            "d_model": donor_adapter.d_model,
            "n_layers": donor_adapter.n_layers,
            "startup_sanity_passed": bool(donor_sanity["passed"]),
        }

        print("[v4 EXP-5][Pass 1] Screening Donor A T0 recall on POOL_TEST...")
        donor_pass_t0, _ = screen_t0_recall_batched(
            donor,
            tok_A,
            test_facts,
            max_new_tokens=int(args.max_new_tokens),
            batch_size=int(args.batch_size),
            device=device,
            use_kv_cache=not is_syn,
            label="donor_A",
        )

        print(f"[v4 EXP-5][Pass 1] Extracting Donor A L{l_A} (h_mid, d_mlp, h_out) on POOL_FIT ({len(fit_facts)})...")
        donor_fit_ext = extract_layer_states_and_active_energy(
            donor_adapter,
            tok_A,
            fit_facts,
            l_A,
            batch_size=int(args.batch_size),
            device=device,
            accumulate_active_energy=False,
            label="donor_A_fit",
        )
        print(f"[v4 EXP-5][Pass 1] Extracting Donor A L{l_A} (h_mid, d_mlp, h_out) + active energy on POOL_TEST ({len(test_facts)})...")
        donor_test_ext = extract_layer_states_and_active_energy(
            donor_adapter,
            tok_A,
            test_facts,
            l_A,
            batch_size=int(args.batch_size),
            device=device,
            accumulate_active_energy=not bool(args.skip_e15),
            label="donor_A_test",
        )

        # Save Donor A W_down & active energy to CPU BEFORE freeing Donor A!
        w_down_A_cpu = None
        donor_active_energy_cpu = donor_test_ext["active_energy"]
        if not bool(args.skip_e15):
            spec_a = donor_adapter.get_layer(l_A)
            if spec_a.dense_mlp is not None:
                w_a = spec_a.dense_mlp.down_proj.weight.detach().float().cpu()
                if spec_a.post_ffn_norm is not None:
                    ga, _, _ = get_effective_rmsnorm_weight_fp32(spec_a.post_ffn_norm)
                    w_a = w_a * ga.cpu().unsqueeze(1)
                w_down_A_cpu = w_a
            elif spec_a.is_moe:
                w_down_A_cpu = _extract_moe_wdown_flat_fp32(spec_a)

        # CRITICAL (Lesson #21): Free Donor A completely in caller scope BEFORE loading Recipient B!
        print("[v4 EXP-5][Pass 1] Freeing Donor A completely from VRAM & RAM...")
        free_model_vram(donor)
        del donor_adapter
        del donor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        donor_stage_payload = {
            "schema_version": DONOR_STAGE_CACHE_SCHEMA_VERSION,
            "donor_pass_t0": donor_pass_t0,
            "donor_fit_ext": donor_fit_ext,
            "donor_test_ext": donor_test_ext,
            "w_down_A_cpu": w_down_A_cpu,
            "donor_active_energy_cpu": donor_active_energy_cpu,
            "donor_meta": donor_meta,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "cache_key": {
                "donor": donor_name,
                "l_A": int(l_A),
                "n_fit": int(args.n_fit),
                "n_fit_actual": len(fit_facts),
                "n_test_actual": len(test_facts),
                "max_new_tokens": int(args.max_new_tokens),
                "dryrun_synthetic": is_syn,
                "dryrun_dtype": dryrun_dtype_str,
                "dataset_manifest_sha256": dataset_manifest_sha256,
                "fit_fact_ids": fit_fact_ids,
                "test_fact_ids": test_fact_ids,
            },
        }
        atomic_save_torch(default_donor_cache_path, donor_stage_payload)
        print(f"[v4 EXP-5][Pass 1] Saved atomic donor stage cache -> {default_donor_cache_path}")
        if donor_cache_arg and donor_cache_read_path != default_donor_cache_path and not donor_cache_read_path.exists():
            atomic_save_torch(donor_cache_read_path, donor_stage_payload)
            print(f"[v4 EXP-5][Pass 1] Also populated requested --donor-cache -> {donor_cache_read_path}")

    # ------------------------------------------------------------------
    # Step 2: Load MoE Recipient B -> MANDATORY G_MOE_PARITY CHECK (fail fast!)
    # ------------------------------------------------------------------
    print(f"[v4 EXP-5][Pass 2] Loading MoE Recipient B: {recip_name}...")
    if is_syn:
        from studies.keygraft.dryrun import SyntheticCausalLM

        recipient: nn.Module = SyntheticCausalLM(
            vocab_size=1024,
            hidden_size=40,
            intermediate_size=96,
            num_layers=4,
            is_moe=True,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=24,
            seed_tag="v4_exp5_recip_moe",
        ).to(device=device, dtype=syn_dtype)
    else:
        recipient = load_hf_causal_lm_v4(recip_name, device=device, device_map_mode=args.device_map)

    adapter_B = inspect_model(recipient, warn_on_post_norm=True)
    if not adapter_B.is_moe:
        raise ValueError(f"Recipient {recip_name} ({adapter_B.arch}) is NOT a MoE model!")
    if not (0 <= l_B < adapter_B.n_layers - 1):
        raise ValueError(
            f"l_B={l_B} must satisfy 0 <= l_B < L_B - 1 ({adapter_B.n_layers - 1}) so post_layers is non-empty"
        )
    post_layers = list(range(l_B + 1, adapter_B.n_layers))
    moe_post_layers = [l for l in post_layers if adapter_B.get_layer(l).is_moe]
    if not moe_post_layers:
        raise ValueError(f"No MoE layers in post_layers={post_layers}")

    recip_sanity = run_startup_sanity(recipient, tok_B, device=device)

    need_dual_pos_parity = (clamp_positions != "subj") or also_eval_dual_pos
    print(
        f"[v4 EXP-5][G_MOE_PARITY] Verifying bit-exact MoE forward parity across {len(moe_post_layers)} post_layers "
        f"(check_dual_pos={need_dual_pos_parity})..."
    )
    g_moe_parity = run_g_moe_parity_check(
        adapter_B,
        tok_B,
        test_facts[:3],
        moe_post_layers,
        device=device,
        n_prompts=3,
        check_dual_pos=need_dual_pos_parity,
    )
    dual_msg = (
        f" | dual_pos_max_abs={g_moe_parity['dual_pos']['delta_max_abs_logit_diff']:.3e} "
        f"(off_pos_drift={g_moe_parity['dual_pos']['external_off_pos_max_drift']:.1e})"
        if "dual_pos" in g_moe_parity
        else ""
    )
    print(
        f"[v4 EXP-5][G_MOE_PARITY] PASSED! max_abs_logit_diff={g_moe_parity['max_abs_logit_diff']:.3e} "
        f"< tol={g_moe_parity['tol']:.1e}{dual_msg} | format={g_moe_parity['experts_format']} | "
        f"norm_topk_prob={g_moe_parity['effective_norm_topk_prob']} | kv_cache={g_moe_parity['supports_kv_cache']}"
    )

    fused3d_synthetic_parity: dict[str, Any] | None = None
    if is_syn:
        print("[v4 EXP-5][G_MOE_PARITY] Also verifying synthetic transformers-5.x fused_3d MoE parity (OLMoE + Qwen3-MoE)...")
        fused3d_synthetic_parity = _verify_synthetic_fused3d_moe_parity(
            device, dtype=syn_dtype, check_dual_pos=need_dual_pos_parity
        )
        for tag, rep in fused3d_synthetic_parity.items():
            print(
                f"  [{tag}] passed={rep['passed']} max_abs_logit_diff={rep['max_abs_logit_diff']:.3e} "
                f"dual_pos_max={rep['dual_pos_max_abs_logit_diff']}"
            )

    use_kv_cache = bool(g_moe_parity["supports_kv_cache"])

    # ------------------------------------------------------------------
    # Step 3: Screen Recipient B T0 -> Build TEST_BOTH_KNOWN Swap Pairs -> Extract L_B States & Fit Maps
    # ------------------------------------------------------------------
    print("[v4 EXP-5][Pass 2] Screening Recipient B T0 recall on POOL_TEST...")
    recip_pass_t0, _ = screen_t0_recall_batched(
        recipient,
        tok_B,
        test_facts,
        max_new_tokens=int(args.max_new_tokens),
        batch_size=int(args.batch_size),
        device=device,
        use_kv_cache=use_kv_cache,
        label="recip_B",
    )

    test_both_known = [
        f for f in test_facts if donor_pass_t0.get(f.fact_id, False) and recip_pass_t0.get(f.fact_id, False)
    ]
    synthetic_bk_fallback = False
    if is_syn and len(test_both_known) < 8:
        synthetic_bk_fallback = True
        test_both_known = list(test_facts)

    all_bk_pairs = build_swap_pairs(test_both_known, seed="keygraft_v4_exp5_moe")
    max_pairs_eff = min(int(args.max_pairs), 16) if is_syn else int(args.max_pairs)
    test_pairs = subsample_pairs_deterministic(all_bk_pairs, max_pairs=max_pairs_eff)
    n_pairs = len(test_pairs)
    if n_pairs == 0:
        raise RuntimeError(
            f"Zero TEST_BOTH_KNOWN swap pairs found! donor_t0_hits={sum(donor_pass_t0.values())}, "
            f"recip_t0_hits={sum(recip_pass_t0.values())}, both_known={len(test_both_known)}"
        )
    print(
        f"[v4 EXP-5] TEST_BOTH_KNOWN={len(test_both_known)} | total_pairs={len(all_bk_pairs)} "
        f"| eval_pairs={n_pairs} | moe_post_layers={moe_post_layers}"
    )

    print(f"[v4 EXP-5][Pass 2] Extracting Recipient B L{l_B} (h_mid, d_mlp, h_out) on POOL_FIT ({len(fit_facts)})...")
    recip_fit_ext = extract_layer_states_and_active_energy(
        adapter_B,
        tok_B,
        fit_facts,
        l_B,
        batch_size=int(args.batch_size),
        device=device,
        accumulate_active_energy=False,
        label="recip_B_fit",
    )
    print(
        f"[v4 EXP-5][Pass 2] Extracting Recipient B L{l_B} (h_mid, d_mlp, h_out) + routed active energy "
        f"on POOL_TEST ({len(test_facts)})..."
    )
    recip_test_ext = extract_layer_states_and_active_energy(
        adapter_B,
        tok_B,
        test_facts,
        l_B,
        batch_size=int(args.batch_size),
        device=device,
        accumulate_active_energy=not bool(args.skip_e15),
        label="recip_B_test",
    )

    print(f"[v4 EXP-5] Fitting fp64 Procrustes maps on {linalg_dev} (R_out, R_mid, R_delta, R_joint, R_shuffled)...")
    map_out = fit_procrustes(donor_fit_ext["h_out"], recip_fit_ext["h_out"], device=linalg_dev).to("cpu")
    map_mid = fit_procrustes(donor_fit_ext["h_mid"], recip_fit_ext["h_mid"], device=linalg_dev).to("cpu")
    map_delta = fit_procrustes(donor_fit_ext["d_mlp"], recip_fit_ext["d_mlp"], device=linalg_dev).to("cpu")
    map_joint = _fit_joint_procrustes_fp64(
        donor_fit_ext["h_mid"],
        recip_fit_ext["h_mid"],
        donor_fit_ext["d_mlp"],
        recip_fit_ext["d_mlp"],
        device=linalg_dev,
    )
    map_shuf = fit_shuffled_procrustes(
        donor_fit_ext["h_out"], recip_fit_ext["h_out"], seed="keygraft_v4_exp5_moe_shuf", device=linalg_dev
    ).to("cpu")
    print(
        f"  R_out: s_pk={map_out.s_pk:.4f}, s_push={map_out.s_push:.4f}, rho_push={map_out.metadata['rho_push']:.4f} | "
        f"cos(R_mid, R_delta)={_norm_frob_cos(map_mid.R, map_delta.R):.4f}"
    )

    # ------------------------------------------------------------------
    # Step 4: Capture Clean Target Reference Routing & Expert Activations at BOTH `p_subj` & `t_ans`
    # ------------------------------------------------------------------
    unique_targets: dict[str, FactRecord] = {}
    for _, t_f in test_pairs:
        unique_targets[t_f.fact_id] = t_f
    uniq_target_ids = sorted(unique_targets.keys())
    uniq_prompt_ids: list[list[int]] = []
    uniq_subj_pos: list[int] = []
    for tid in uniq_target_ids:
        tf = unique_targets[tid]
        pr, sp = tf.get_prompt_and_span("T0")
        uniq_subj_pos.append(locate_subject_last_token(tok_B, pr, tf.subj, char_span=sp))
        uniq_prompt_ids.append(list(tok_B(pr, add_special_tokens=True)["input_ids"]))

    print(
        f"[v4 EXP-5] Capturing clean target MoE routing & active-expert SwiGLU acts at [p_subj, t_ans] for "
        f"{len(uniq_target_ids)} unique targets across {len(moe_post_layers)} layers (single forward pass)..."
    )
    uniq_refs = capture_moe_targets_for_prompts(
        adapter_B,
        uniq_prompt_ids,
        uniq_subj_pos,
        moe_post_layers,
        batch_size=int(args.batch_size),
        device=device,
        capture_ans=True,
    )
    target_refs_by_id = {tid: ref for tid, ref in zip(uniq_target_ids, uniq_refs)}

    # ------------------------------------------------------------------
    # Step 5: Run EXP-5 — Canonical 7-Arm 2x2 MoE Factorial (+ Optional Dual-Pos Arms!)
    # ------------------------------------------------------------------
    target_indices_p = [test_idx_map[t.fact_id] for _, t in test_pairs]
    z_A_targets = torch.from_numpy(donor_test_ext["h_out"][target_indices_p])
    z_B_targets = torch.from_numpy(recip_test_ext["h_out"][target_indices_p])
    # Exact spec: z_hat_B = mu_B + s_push * R_out @ (z_A - mu_A)
    z_hat_out = map_key(z_A_targets, map_out, mode="push")
    z_hat_shuf = map_key(z_A_targets, map_shuf, mode="push")

    arm_specs: list[tuple[str, torch.Tensor | None, str | None, str]] = [
        ("base", None, None, clamp_positions),
        ("C_shuf", z_hat_shuf, None, clamp_positions),
        ("C00", z_hat_out, "observe_only", clamp_positions),
        ("C10", z_hat_out, "oracle_router_only", clamp_positions),
        ("C01", z_hat_out, "oracle_shared_expert_acts_only", clamp_positions),
        ("C11_clamp_both", z_hat_out, "oracle_both", clamp_positions),
        ("C11_self_swap", z_B_targets, None, clamp_positions),
    ]

    dual_arm_specs: list[tuple[str, torch.Tensor | None, str | None, str]] = (
        [
            ("C10_dual", z_hat_out, "oracle_router_only", "subj_and_ans"),
            ("C01_dual", z_hat_out, "oracle_shared_expert_acts_only", "subj_and_ans"),
            ("C11_clamp_both_dual", z_hat_out, "oracle_both", "subj_and_ans"),
            ("C01_ans_only", z_hat_out, "oracle_shared_expert_acts_only", "ans"),
        ]
        if also_eval_dual_pos
        else []
    )
    all_arm_specs = arm_specs + dual_arm_specs

    arm_results: dict[str, dict[str, Any]] = {}
    all_samples: list[dict[str, Any]] = []
    all_pair_indices = list(range(n_pairs))

    for arm_name, z_swap_mat, clamp_mode, arm_clamp_pos in all_arm_specs:
        print(
            f"[v4 EXP-5] Running arm `{arm_name}` (n={n_pairs}, clamp_mode={clamp_mode}, "
            f"clamp_positions={arm_clamp_pos})..."
        )
        res = evaluate_exp5_arm(
            adapter_B,
            tok_B,
            test_pairs,
            all_pair_indices,
            arm_name=arm_name,
            l_B=l_B,
            moe_post_layers=moe_post_layers,
            z_swap_all=z_swap_mat,
            moe_clamp_mode=clamp_mode,
            target_refs_by_id=target_refs_by_id,
            max_new_tokens=int(args.max_new_tokens),
            batch_size=int(args.batch_size),
            device=device,
            use_kv_cache=use_kv_cache,
            clamp_positions=arm_clamp_pos,
        )
        arm_results[arm_name] = res

    # Attach delta_logp (relative to `base`) to every sample record before saving JSONL
    base_lp0 = arm_results["base"]["logp_step0"]
    base_lpm = arm_results["base"]["logp_obj_mean"]
    for arm_name, _, _, _ in all_arm_specs:
        res = arm_results[arm_name]
        for i, rec in enumerate(res["samples"]):
            rec["delta_logp_step0"] = float(res["logp_step0"][i] - base_lp0[i])
            rec["delta_logp_obj_mean"] = float(res["logp_obj_mean"][i] - base_lpm[i])
        all_samples.extend(res["samples"])

    # ------------------------------------------------------------------
    # Step 6: Compute Exact EXP-5 Statistics, Dual-Pos Stats & Per-Layer C00 Routing Diagnostics
    # ------------------------------------------------------------------
    pair_clusters = [t.obj_id for _, t in test_pairs]
    pair_strata = [t.relation for _, t in test_pairs]
    type_i_mask = np.array([t.relation_type == "Type-I" for _, t in test_pairs], dtype=bool)
    type_ii_mask = np.array([t.relation_type == "Type-II" for _, t in test_pairs], dtype=bool)
    alias_profiles = [fact_alias_profile(t.obj, t.possible_answers) for _, t in test_pairs]
    has_cd_arr = np.array([1 if p["has_cd"] else 0 for p in alias_profiles], dtype=np.int8)
    has_bcd_arr = np.array([1 if p["has_bcd"] else 0 for p in alias_profiles], dtype=np.int8)
    no_bcd_fact_mask = has_bcd_arr == 0

    def _slice_stats(
        metric_key: str,
        mask: np.ndarray,
        *,
        is_binary: bool,
        subtract_base: bool,
        seed_tag: str,
    ) -> dict[str, Any]:
        idxs = np.where(mask)[0]
        if idxs.size < 2:
            return {"status": "too_few_samples", "n": int(idxs.size)}
        base_v = arm_results["base"][metric_key][idxs].astype(np.float64)
        vals = {
            a: (
                arm_results[a][metric_key][idxs].astype(np.float64) - base_v
                if subtract_base
                else arm_results[a][metric_key][idxs].astype(np.float64)
            )
            for a in ("base", "C_shuf", "C00", "C10", "C01", "C11_clamp_both", "C11_self_swap")
        }
        return _compute_factorial_stats_block(
            vals,
            clusters=[pair_clusters[i] for i in idxs],
            strata=[pair_strata[i] for i in idxs],
            is_binary=is_binary,
            n_boot=n_boot,
            seed_prefix=seed_tag,
        )

    all_mask = np.ones(n_pairs, dtype=bool)
    slice_defs: tuple[tuple[str, str, np.ndarray, bool, bool, str], ...] = (
        ("all_pairs__raw", "acc_raw", all_mask, True, False, "all_raw"),
        ("all_pairs__clean_no_cd", "acc_clean_no_cd", all_mask, True, False, "all_nocd"),
        ("all_pairs__clean_no_bcd", "acc_clean_no_bcd", all_mask, True, False, "all_nobcd"),
        ("all_pairs__obj_only", "acc_obj_only", all_mask, True, False, "all_obj"),
        ("type_I__raw", "acc_raw", type_i_mask, True, False, "t1_raw"),
        ("type_I__clean_no_bcd", "acc_clean_no_bcd", type_i_mask, True, False, "t1_nobcd"),
        ("type_II__raw", "acc_raw", type_ii_mask, True, False, "t2_raw"),
        ("type_II__clean_no_bcd", "acc_clean_no_bcd", type_ii_mask, True, False, "t2_nobcd"),
        ("clean_facts_no_bcd_subset__clean_no_bcd", "acc_clean_no_bcd", no_bcd_fact_mask, True, False, "sub_nobcd"),
        ("continuous_all__delta_logp_step0", "logp_step0", all_mask, False, True, "all_dlp0"),
        ("continuous_type_I__delta_logp_step0", "logp_step0", type_i_mask, False, True, "t1_dlp0"),
        ("continuous_all__delta_logp_obj_mean", "logp_obj_mean", all_mask, False, True, "all_dlpm"),
        ("continuous_all__delta_logp_obj_sum", "logp_obj_sum", all_mask, False, True, "all_dlps"),
    )
    stats_blocks = {
        sname: _slice_stats(mkey, msk, is_binary=is_bin, subtract_base=sub_b, seed_tag=stag)
        for sname, mkey, msk, is_bin, sub_b, stag in slice_defs
    }

    # C00 per-layer routing overlap summary at BOTH `p_subj` and `t_ans`!
    c00_sf = arm_results["C00"]["shared_frac_by_layer"]  # [n_pairs, n_ml]
    c00_jc = arm_results["C00"]["jaccard_by_layer"]
    c00_t1 = arm_results["C00"]["top1_match_by_layer"]
    c00_routing_summary = _summarize_routing_overlap_arrays(moe_post_layers, c00_sf, c00_jc, c00_t1)

    c00_ans_sf = arm_results["C00"]["ans_shared_frac_by_layer"]  # [n_pairs, n_ml]
    c00_ans_jc = arm_results["C00"]["ans_jaccard_by_layer"]
    c00_ans_t1 = arm_results["C00"]["ans_top1_match_by_layer"]
    c00_routing_summary_ans = _summarize_routing_overlap_arrays(
        moe_post_layers, c00_ans_sf, c00_ans_jc, c00_ans_t1
    )

    # Optional EXP-5b Dual-Position `[p_subj, t_ans]` statistical block
    exp5_dual_pos_summary: dict[str, Any] | None = None
    if also_eval_dual_pos:
        dual_arm_keys = (
            "base",
            "C_shuf",
            "C00",
            "C10",
            "C01",
            "C11_clamp_both",
            "C10_dual",
            "C01_dual",
            "C11_clamp_both_dual",
            "C01_ans_only",
            "C11_self_swap",
        )

        def _slice_dual_stats(
            metric_key: str,
            mask: np.ndarray,
            *,
            is_binary: bool,
            subtract_base: bool,
            seed_tag: str,
        ) -> dict[str, Any]:
            idxs = np.where(mask)[0]
            if idxs.size < 2:
                return {"status": "too_few_samples", "n": int(idxs.size)}
            base_v = arm_results["base"][metric_key][idxs].astype(np.float64)
            vals = {
                a: (
                    arm_results[a][metric_key][idxs].astype(np.float64) - base_v
                    if subtract_base
                    else arm_results[a][metric_key][idxs].astype(np.float64)
                )
                for a in dual_arm_keys
            }
            return _compute_dual_pos_stats_block(
                vals,
                clusters=[pair_clusters[i] for i in idxs],
                strata=[pair_strata[i] for i in idxs],
                is_binary=is_binary,
                n_boot=n_boot,
                seed_prefix=seed_tag,
            )

        dual_stats_blocks = {
            sname: _slice_dual_stats(mkey, msk, is_binary=is_bin, subtract_base=sub_b, seed_tag=stag)
            for sname, mkey, msk, is_bin, sub_b, stag in slice_defs
        }
        headline_slices = (
            "all_pairs__clean_no_bcd",
            "type_I__clean_no_bcd",
            "type_II__clean_no_bcd",
            "continuous_all__delta_logp_step0",
            "continuous_all__delta_logp_obj_mean",
        )
        headline_closure: dict[str, Any] = {}
        for hs in headline_slices:
            blk = dual_stats_blocks.get(hs, {})
            if blk.get("status") == "ok":
                headline_closure[hs] = {
                    "n": blk["n"],
                    "ceiling_gap_closure": blk["ceiling_gap_closure"],
                    "C01_dual_minus_C01": blk["paired_comparisons"]["C01_dual_minus_C01"],
                    "C11_clamp_both_dual_minus_C11_clamp_both": blk["paired_comparisons"][
                        "C11_clamp_both_dual_minus_C11_clamp_both"
                    ],
                    "C11_self_swap_minus_C11_clamp_both_dual": blk["paired_comparisons"][
                        "C11_self_swap_minus_C11_clamp_both_dual"
                    ],
                    "C01_ans_only_minus_C00": blk["paired_comparisons"]["C01_ans_only_minus_C00"],
                }
            else:
                headline_closure[hs] = blk

        exp5_dual_pos_summary = {
            "n_pairs": n_pairs,
            "n_type_I": int(type_i_mask.sum()),
            "n_type_II": int(type_ii_mask.sum()),
            "n_pairs_without_bcd_aliases": int(no_bcd_fact_mask.sum()),
            "arms_evaluated": [a for a, _, _, _ in dual_arm_specs],
            "c00_routing_overlap_ans": c00_routing_summary_ans,
            "headline_ceiling_closure": headline_closure,
            "statistics": dual_stats_blocks,
        }

    # Summary comparison: matched MoE `(1,1)` (`C11_clamp_both`) vs full key-swap ceiling (`C11_self_swap`) across ALL `n_pairs`
    c11_clamp_vs_ceiling_summary = {
        "n_pairs": n_pairs,
        "C00_raw_acc": float(arm_results["C00"]["acc_raw"].mean()),
        "C11_clamp_both_raw_acc": float(arm_results["C11_clamp_both"]["acc_raw"].mean()),
        "C11_self_swap_raw_acc": float(arm_results["C11_self_swap"]["acc_raw"].mean()),
        "C00_clean_no_bcd_acc": float(arm_results["C00"]["acc_clean_no_bcd"].mean()),
        "C11_clamp_both_clean_no_bcd_acc": float(arm_results["C11_clamp_both"]["acc_clean_no_bcd"].mean()),
        "C11_self_swap_clean_no_bcd_acc": float(arm_results["C11_self_swap"]["acc_clean_no_bcd"].mean()),
        "C00_delta_logp_step0": float((arm_results["C00"]["logp_step0"] - base_lp0).mean()),
        "C11_clamp_both_delta_logp_step0": float((arm_results["C11_clamp_both"]["logp_step0"] - base_lp0).mean()),
        "C11_self_swap_delta_logp_step0": float((arm_results["C11_self_swap"]["logp_step0"] - base_lp0).mean()),
    }

    # ------------------------------------------------------------------
    # Step 7: MoE Barrier-3 Frame Geometry + Active-Expert E1.5 (R_out, R_delta, R_mid)
    # ------------------------------------------------------------------
    print("[v4 EXP-5] Computing MoE Barrier-3 frame geometry (R_mid, R_delta, R_out, R_joint, split-half)...")
    frame_geometry = compute_moe_frame_geometry(
        h_mid_A_fit=donor_fit_ext["h_mid"],
        d_mlp_A_fit=donor_fit_ext["d_mlp"],
        h_out_A_fit=donor_fit_ext["h_out"],
        h_mid_B_fit=recip_fit_ext["h_mid"],
        d_mlp_B_fit=recip_fit_ext["d_mlp"],
        h_out_B_fit=recip_fit_ext["h_out"],
        h_mid_A_test=donor_test_ext["h_mid"],
        d_mlp_A_test=donor_test_ext["d_mlp"],
        h_out_A_test=donor_test_ext["h_out"],
        h_mid_B_test=recip_test_ext["h_mid"],
        d_mlp_B_test=recip_test_ext["d_mlp"],
        h_out_B_test=recip_test_ext["h_out"],
        map_mid=map_mid,
        map_delta=map_delta,
        map_out=map_out,
        map_joint=map_joint,
        map_shuf=map_shuf,
        device=linalg_dev,
    )

    e15_results: dict[str, Any] = {"skipped": bool(args.skip_e15)}
    if not bool(args.skip_e15):
        print(f"[v4 EXP-5] Running Active-Expert E1.5 under R_out, R_delta, and R_mid (top_n=512, 5-draw Q_N)...")
        spec_b_lb = adapter_B.get_layer(l_B)
        if spec_b_lb.is_moe:
            w_down_B_cpu = _extract_moe_wdown_flat_fp32(spec_b_lb)
        elif spec_b_lb.dense_mlp is not None:
            w_b = spec_b_lb.dense_mlp.down_proj.weight.detach().float().cpu()
            if spec_b_lb.post_ffn_norm is not None:
                gb, _, _ = get_effective_rmsnorm_weight_fp32(spec_b_lb.post_ffn_norm)
                w_b = w_b * gb.cpu().unsqueeze(1)
            w_down_B_cpu = w_b
        else:
            raise RuntimeError(f"Layer {l_B} has neither MoE experts nor dense MLP for E1.5")

        recip_active_energy_cpu = recip_test_ext["active_energy"]
        assert w_down_A_cpu is not None and donor_active_energy_cpu is not None and recip_active_energy_cpu is not None

        e15_boot = min(n_boot, 1000)
        e15_results = {
            "skipped": False,
            "R_out": run_v4_e15_moe_dictionary(
                w_down_A_cpu,
                w_down_B_cpu,
                donor_active_energy_cpu,
                recip_active_energy_cpu,
                map_out,
                map_label="R_out",
                l_A=l_A,
                l_B=l_B,
                z_a_fit=donor_fit_ext["h_out"],
                z_b_fit=recip_fit_ext["h_out"],
                top_n=512,
                n_q_draws=5,
                n_boot=e15_boot,
            ),
            "R_delta": run_v4_e15_moe_dictionary(
                w_down_A_cpu,
                w_down_B_cpu,
                donor_active_energy_cpu,
                recip_active_energy_cpu,
                map_delta,
                map_label="R_delta",
                l_A=l_A,
                l_B=l_B,
                z_a_fit=donor_fit_ext["d_mlp"],
                z_b_fit=recip_fit_ext["d_mlp"],
                top_n=512,
                n_q_draws=5,
                n_boot=e15_boot,
            ),
            "R_mid": run_v4_e15_moe_dictionary(
                w_down_A_cpu,
                w_down_B_cpu,
                donor_active_energy_cpu,
                recip_active_energy_cpu,
                map_mid,
                map_label="R_mid",
                l_A=l_A,
                l_B=l_B,
                z_a_fit=donor_fit_ext["h_mid"],
                z_b_fit=recip_fit_ext["h_mid"],
                top_n=512,
                n_q_draws=5,
                n_boot=e15_boot,
            ),
        }

    # ------------------------------------------------------------------
    # Step 8: Persist Atomic Summary JSON, Per-Fact NPZ, and Samples JSONL
    # ------------------------------------------------------------------
    npz_payload: dict[str, Any] = {
        "host_fact_id": np.asarray([h.fact_id for h, _ in test_pairs], dtype=str),
        "target_fact_id": np.asarray([t.fact_id for _, t in test_pairs], dtype=str),
        "relation": np.asarray([t.relation for _, t in test_pairs], dtype=str),
        "relation_type": np.asarray([t.relation_type for _, t in test_pairs], dtype=str),
        "target_obj": np.asarray([t.obj for _, t in test_pairs], dtype=str),
        "target_obj_id": np.asarray([t.obj_id for _, t in test_pairs], dtype=str),
        "has_cd": has_cd_arr,
        "has_bcd": has_bcd_arr,
        "ans_seen_in_fit": np.asarray([1 if t.ans_seen_in_fit else 0 for _, t in test_pairs], dtype=np.int8),
        "moe_post_layers": np.asarray(moe_post_layers, dtype=np.int32),
        "c00_shared_frac_by_layer": c00_sf,
        "c00_jaccard_by_layer": c00_jc,
        "c00_top1_match_by_layer": c00_t1,
        "c00_shared_frac_mean": np.nanmean(c00_sf, axis=1).astype(np.float32),
        "c00_top1_match_mean": np.nanmean(c00_t1, axis=1).astype(np.float32),
        "c00_ans_shared_frac_by_layer": c00_ans_sf,
        "c00_ans_jaccard_by_layer": c00_ans_jc,
        "c00_ans_top1_match_by_layer": c00_ans_t1,
        "c00_ans_shared_frac_mean": np.nanmean(c00_ans_sf, axis=1).astype(np.float32),
        "c00_ans_top1_match_mean": np.nanmean(c00_ans_t1, axis=1).astype(np.float32),
    }
    for arm_name, _, _, _ in all_arm_specs:
        r = arm_results[arm_name]
        npz_payload[f"{arm_name}_acc_raw"] = r["acc_raw"]
        npz_payload[f"{arm_name}_acc_clean_no_cd"] = r["acc_clean_no_cd"]
        npz_payload[f"{arm_name}_acc_clean_no_bcd"] = r["acc_clean_no_bcd"]
        npz_payload[f"{arm_name}_acc_obj_only"] = r["acc_obj_only"]
        npz_payload[f"{arm_name}_logp_step0"] = r["logp_step0"]
        npz_payload[f"{arm_name}_logp_obj_sum"] = r["logp_obj_sum"]
        npz_payload[f"{arm_name}_logp_obj_mean"] = r["logp_obj_mean"]
        npz_payload[f"{arm_name}_delta_logp_step0"] = (r["logp_step0"] - base_lp0).astype(np.float32)
        npz_payload[f"{arm_name}_delta_logp_obj_mean"] = (r["logp_obj_mean"] - base_lpm).astype(np.float32)

    per_fact_path = out_dir / "exp5_moe_per_fact.npz"
    samples_path = samples_dir / "exp5_moe_samples.jsonl"
    summary_path = out_dir / "exp5_moe_summary.json"

    atomic_save_npz(per_fact_path, npz_payload)
    atomic_write_jsonl(samples_path, [_sanitize_for_strict_json(s) for s in all_samples])

    summary: dict[str, Any] = {
        "schema_version": "keygraft_v4_exp5_moe_v1",
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "dryrun_synthetic": is_syn,
        "dryrun_dtype": dryrun_dtype_str,
        "synthetic_both_known_fallback": synthetic_bk_fallback,
        "device": str(device),
        "linalg_device": str(linalg_dev),
        "config": {
            "donor": donor_name,
            "recipient": recip_name,
            "l_A": l_A,
            "l_B": l_B,
            "post_layers": post_layers,
            "moe_post_layers": moe_post_layers,
            "n_fit_requested": int(args.n_fit),
            "n_fit_actual": len(fit_facts),
            "max_pairs_requested": int(args.max_pairs),
            "n_pairs_evaluated": n_pairs,
            "max_new_tokens": int(args.max_new_tokens),
            "n_boot": n_boot,
            "skip_e15": bool(args.skip_e15),
            "device_map": str(args.device_map),
            "swap_scale_mode": "push",
            "causal_clamp_mode": "residual_delta_fp32",
            "clamp_positions": clamp_positions,
            "also_eval_dual_pos": also_eval_dual_pos,
            "resume": resume_flag,
            "donor_cache_hit": donor_cache_hit,
            "donor_cache_path": str(donor_cache_read_path if donor_cache_hit else default_donor_cache_path),
        },
        "dataset": dataset_summary,
        "tokenizer_drop_report": drop_report,
        "donor_meta": {
            **donor_meta,
            "t0_recall_pool_test": float(sum(donor_pass_t0.values()) / max(1, len(test_facts))),
            "t0_hits_pool_test": int(sum(donor_pass_t0.values())),
            "resid_decomp_max_rel_err_test": donor_test_ext["resid_decomp_max_rel_err"],
        },
        "recipient_meta": {
            "recipient": recip_name,
            "l_B": l_B,
            "arch": adapter_B.arch,
            "d_model": adapter_B.d_model,
            "n_layers": adapter_B.n_layers,
            "is_moe": adapter_B.is_moe,
            "startup_sanity_passed": bool(recip_sanity["passed"]),
            "t0_recall_pool_test": float(sum(recip_pass_t0.values()) / max(1, len(test_facts))),
            "t0_hits_pool_test": int(sum(recip_pass_t0.values())),
            "n_test_both_known": len(test_both_known),
            "n_total_bk_swap_pairs": len(all_bk_pairs),
            "resid_decomp_max_rel_err_test": recip_test_ext["resid_decomp_max_rel_err"],
        },
        "G_MOE_PARITY": g_moe_parity,
        "G_MOE_PARITY_synthetic_fused3d": fused3d_synthetic_parity,
        "procrustes_scales": {
            "R_out": {
                "s_pk": map_out.s_pk,
                "s_push": map_out.s_push,
                "s_pull": map_out.s_pull,
                "rho_push": map_out.metadata.get("rho_push"),
                "train_cos_mean": map_out.metadata.get("train_cos_mean"),
            },
            "R_mid": {
                "s_pk": map_mid.s_pk,
                "s_push": map_mid.s_push,
                "s_pull": map_mid.s_pull,
                "rho_push": map_mid.metadata.get("rho_push"),
                "train_cos_mean": map_mid.metadata.get("train_cos_mean"),
            },
            "R_delta": {
                "s_pk": map_delta.s_pk,
                "s_push": map_delta.s_push,
                "s_pull": map_delta.s_pull,
                "rho_push": map_delta.metadata.get("rho_push"),
                "train_cos_mean": map_delta.metadata.get("train_cos_mean"),
            },
            "R_shuffled": {
                "s_pk": map_shuf.s_pk,
                "s_push": map_shuf.s_push,
                "s_pull": map_shuf.s_pull,
            },
        },
        "exp5_causal_moe_2x2": {
            "n_pairs": n_pairs,
            "n_type_I": int(type_i_mask.sum()),
            "n_type_II": int(type_ii_mask.sum()),
            "n_pairs_without_bcd_aliases": int(no_bcd_fact_mask.sum()),
            "clamp_positions": clamp_positions,
            "c00_routing_overlap": c00_routing_summary,
            "c00_routing_overlap_ans": c00_routing_summary_ans,
            "statistics": stats_blocks,
            "c11_clamp_both_vs_self_swap": c11_clamp_vs_ceiling_summary,
        },
        "moe_barrier3_frame_geometry": frame_geometry,
        "e15_active_expert_wdown": e15_results,
        "artifacts": {
            "summary_json": str(summary_path),
            "per_fact_npz": str(per_fact_path),
            "samples_jsonl": str(samples_path),
            "stage_donor_pt": str(donor_cache_read_path if donor_cache_hit else default_donor_cache_path),
        },
    }
    if exp5_dual_pos_summary is not None:
        summary["exp5_dual_pos_2x2"] = exp5_dual_pos_summary

    atomic_write_json(summary_path, _sanitize_for_strict_json(summary))
    print(f"[v4 EXP-5] Completed in {summary['elapsed_sec']:.1f}s -> {summary_path}")

    # Clean up recipient VRAM cleanly before exit
    free_model_vram(recipient)
    del adapter_B
    del recipient
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_exp5_moe(args)


if __name__ == "__main__":
    main()
