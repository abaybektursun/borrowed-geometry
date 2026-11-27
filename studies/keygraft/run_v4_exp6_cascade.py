"""KEYGRAFT v4 — EXP-6 (`E3_RJOINT_CASCADE`): Multi-Layer `R_joint^(l)` Prefix Cascade.

Tests true zero-gradient multi-layer cross-family MLP weight grafting across exact 1-to-1
prefix layers `L0..l_end` (e.g. `l_end=8` for `Llama-3.1-8B -> Qwen2.5-7B`, `l_end=12` for
`Llama-3.1-8B -> Qwen3-8B-Base`) alongside matched oracle, sublayer-sum, attention-only,
wrong-subject, and `K4` ceiling arms, plus `H_KG7` viability (`Ret_known` & `KL_known`).

Pipeline (strictly single-model VRAM residency + atomic `--resume` checkpoints):
  - Stage 1 (Donor A only): Screen/extract ALL layers `0..l_end` (`h_in`, `d_attn`, `h_mid`,
    `d_mlp`, `h_out`) at `t_subj` for `POOL_FIT` (`n_fit=5000`), `POOL_TEST` (`n_test=1000`),
    and `TEST_TRULY_ABSENT` (`T0` & `T1`) + copy Donor `L0..l_end` MLP weights to CPU fp32 ->
    save atomic `stage_donor.pt` -> completely free Donor VRAM/RAM.
  - Stage 2 (Recipient B + Multi-Layer Geometry & `G_PLANTED_CASCADE` Gate):
      * Fit per-layer `R_joint^(l)` (`[h_mid; d_mlp]`), per-layer `R_full3^(l)`
        (`[h_in; d_attn; d_mlp]`), dedicated `(R_in, R_dattn, R_mid, R_dmlp, R_out)^(l)`,
        and one depth-global `R_global` stacked across `0..l_end` (all fp64 SVDs on
        `resolve_linalg_device(args.linalg_device)`).
      * Record per-layer held-out `POOL_TEST` centered cosines & adjacent-layer gauge
        similarity `tr(R_joint^(l)^T R_joint^(l+1)) / d_min`.
      * Mandatory `G_PLANTED_CASCADE` positive control on synthetic Haar-rotated twins
        (`d_A == d_B` & padded `d_B > d_A`, plus rectangular `d_B < d_A` geometry check):
        asserts `min_trace >= 0.9999`, exact logit parity (`< 1e-3` fp32) for `M2a`, `M2b`,
        `M3a_Rjoint`, `M3a_Rfull3`, and `M3b`, `M2a == M2b` on 1-token subjects, and `0.0`
        off-position drift.
      * Runtime identity + off-position drift + KV-cache parity check on the real loaded
        Recipient B.
  - Stage 3 (9-Arm Multi-Layer Causal Eval + `H_KG7` Viability):
      1. `base`
      2. `M1_single_last_Rjoint`
      3. `M2a_live_mlp_cascade_tsubj`
      4. `M2b_live_mlp_cascade_subj_span`
      5. `M2c_oracle_mlp_cascade_tsubj`
      6. `M2d_wrong_subj_same_rel_mlp_cascade`
      7. `M3a_sublayer_sum_Rfull3`
      8. `M3b_attn_only_cascade_tsubj`
      9. `K4_hout_swap`
    Stratified overall, by `S1`/`S2`, and by Recipient subject BPE length (`subj_1tok`,
    `subj_multitok`, `exact_1tok_both`), with 4-level clean grading, `ΔLogP`, exact McNemar
    tests, answer-cluster bootstrap CIs, and `H_KG7` viability (`Ret_known`, `KL_known`).

Usage:
  python3 -m studies.keygraft.run_v4_exp6_cascade --dryrun-synthetic --out-dir /tmp/test_exp6_fp32
  python3 -m studies.keygraft.run_v4_exp6_cascade \\
      --donor NousResearch/Meta-Llama-3.1-8B \\
      --recipient Qwen/Qwen2.5-7B \\
      --l-end 8 --phase0-dir results/keygraft/wave1_phase0_llama31_qwen25 \\
      --out-dir results/keygraft/v4_exp6_qwen25
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.align import (
    ProcrustesMap,
    fit_procrustes,
    map_key,
)
from studies.keygraft.lib.cache import (
    atomic_save_npz,
    atomic_save_torch,
    atomic_write_json,
    atomic_write_jsonl,
    load_npz,
    load_torch,
)
from studies.keygraft.lib.data import (
    ALL_RELATIONS,
    FactRecord,
    _build_fact_record,
    are_answers_conflicting,
    assign_subject_splits,
    attach_manifest_sha256,
    compute_teacher_forced_answer_ids,
    filter_facts_for_tokenizers,
    grade_top1_match,
    load_popqa_16_cloze,
    locate_subject_last_token,
    locate_subject_token_span,
    normalize_text_nfkc,
    render_template,
    tag_answer_seen_in_fit,
)
from studies.keygraft.lib.hooks import (
    ResidualKeySwapHook,
    _ensure_adapter,
)
from studies.keygraft.lib.models import (
    ModelAdapter,
    apply_activation_fp32,
    apply_rmsnorm_fp32,
    build_planted_rotated_twin,
    inspect_model,
    sample_haar_orthogonal,
)
from studies.keygraft.lib.stats import (
    mcnemar_exact,
    paired_bootstrap_ci,
    sha256_seed,
)
from studies.keygraft.lib.v4_utils import (
    configure_blas_threads,
    fact_alias_profile,
    filter_clean_answers,
    fit_joint_procrustes,
    grade_all_clean_modes,
    resolve_linalg_device,
)
from studies.keygraft.run_bootstrap_split import _spectral_class
from studies.keygraft.run_phase0 import (
    build_synthetic_tokenizer,
    deserialize_facts_jsonl,
    free_model_vram,
    load_hf_tokenizer,
    resolve_device,
)

configure_blas_threads(8)


CAUSAL_ARM_ORDER: tuple[str, ...] = (
    "base",
    "M1_single_last_Rjoint",
    "M2a_live_mlp_cascade_tsubj",
    "M2b_live_mlp_cascade_subj_span",
    "M2c_oracle_mlp_cascade_tsubj",
    "M2d_wrong_subj_same_rel_mlp_cascade",
    "M3a_sublayer_sum_Rfull3",
    "M3b_attn_only_cascade_tsubj",
    "K4_hout_swap",
)

VIABILITY_ARM_ORDER: tuple[str, ...] = (
    "base",
    "M2a_live_mlp_cascade_tsubj",
    "M2b_live_mlp_cascade_subj_span",
)

CLEAN_MODES: tuple[str, ...] = ("raw", "clean_no_cd", "clean_no_bcd", "obj_only")
STREAM_NAMES: tuple[str, ...] = ("h_in", "d_attn", "h_mid", "d_mlp", "h_out")
STREAM_COS_KEYS: dict[str, str] = {
    "h_in": "kappa_in",
    "d_attn": "rho_dattn",
    "h_mid": "kappa_mid",
    "d_mlp": "rho_dmlp",
    "h_out": "kappa_out",
}


# ---------------------------------------------------------------------------
# General Utilities
# ---------------------------------------------------------------------------


def _sanitize_json(obj: Any) -> Any:
    """Recursively sanitize floats/numpy scalars for strict JSON (`allow_nan=False`)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _stratified_shuffle_cap(
    facts: Sequence[FactRecord],
    limit: int | None,
    seed_tag: str,
) -> list[FactRecord]:
    """Deterministic round-robin relation-stratified shuffle + cap."""
    if not facts:
        return []
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for f in facts:
        by_rel[f.relation].append(f)

    rel_order = sorted(
        by_rel.keys(),
        key=lambda r: hashlib.sha256(f"{seed_tag}|rel|{r}".encode("utf-8")).hexdigest(),
    )
    queues: dict[str, list[FactRecord]] = {}
    for rel in rel_order:
        queues[rel] = sorted(
            by_rel[rel],
            key=lambda x: hashlib.sha256(f"{seed_tag}|{rel}|{x.fact_id}".encode("utf-8")).hexdigest(),
        )

    out: list[FactRecord] = []
    max_len = max(len(q) for q in queues.values())
    for idx in range(max_len):
        for rel in rel_order:
            q = queues[rel]
            if idx < len(q):
                out.append(q[idx])
                if limit is not None and len(out) >= limit:
                    return out
    return out


def _load_hf_causal_lm(model_id: str, device: torch.device, dtype_str: str = "bfloat16") -> nn.Module:
    from transformers import AutoModelForCausalLM

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_str.lower(), torch.bfloat16)
    if device.type == "cpu":
        torch_dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model


def _release_model(model: Any) -> None:
    """Aggressively release a model from GPU VRAM and CPU RAM."""
    free_model_vram(model)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _model_supports_use_cache(model: nn.Module) -> bool:
    sig = inspect.signature(model.forward)
    return "use_cache" in sig.parameters


def _forward_no_cache(model: nn.Module, inp: torch.Tensor, supports_use_cache: bool) -> Any:
    if supports_use_cache:
        return model(input_ids=inp, use_cache=False)
    return model(input_ids=inp)


def _select_donor_mlp_exec_device(
    donor_mlps: Mapping[int, Mapping[str, Any]],
    model_device: torch.device,
) -> torch.device:
    """Use CUDA for Donor fp32 MLPs only when ample free VRAM remains; otherwise run CPU fp32 (0 VRAM)."""
    if model_device.type != "cuda" or not torch.cuda.is_available():
        return torch.device("cpu")
    total_bytes = 0
    for wdict in donor_mlps.values():
        for v in wdict.values():
            if isinstance(v, torch.Tensor):
                total_bytes += v.numel() * v.element_size()
    free_bytes, _ = torch.cuda.mem_get_info(model_device)
    # Keep >= 8 GiB headroom so 24 GB GPUs never OOM.
    if free_bytes > total_bytes + 8 * (1024**3):
        return model_device
    return torch.device("cpu")


def _stage_donor_mlps_to_device(
    donor_mlps: Mapping[int, Mapping[str, Any]],
    exec_device: torch.device,
) -> dict[int, dict[str, Any]]:
    """Pre-stage donor fp32 MLP weights onto `exec_device` once (avoids per-forward PCIe copies)."""
    staged: dict[int, dict[str, Any]] = {}
    for l_idx, wdict in donor_mlps.items():
        staged[int(l_idx)] = {
            k: (v.to(device=exec_device, dtype=torch.float32) if isinstance(v, torch.Tensor) else v)
            for k, v in wdict.items()
        }
    return staged


# ---------------------------------------------------------------------------
# Synthetic Mixed-Length Fixture & Real PopQA Loader
# ---------------------------------------------------------------------------


def make_mixed_len_synthetic_popqa_fixture(*, n_per_relation: int = 30) -> list[FactRecord]:
    """Deterministic offline 16-relation PopQA fixture with 1-token, 2-token, and 3-token subjects.

    Ensures `--dryrun-synthetic` exercises `subj_1tok`, `subj_multitok`, `exact_1tok_both`,
    and exact `M2a == M2b` 1-token subject parity end-to-end.
    """
    subj_prefixes = ("New", "Old", "Saint", "Port", "Mount", "Lake", "North", "South", "East", "West")
    mid_words = ("Grand", "Upper", "Lower", "Royal", "High", "Great")
    obj_bank = (
        "Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Theta", "Kappa",
        "Lambda", "Sigma", "Omega", "Orion", "Vega", "Lyra", "Cygnus", "Draco",
        "Taurus", "Aries", "Cetus", "Hydra",
    )

    records: list[FactRecord] = []
    for r_idx, rel in enumerate(ALL_RELATIONS):
        rel_slug = rel.replace(" ", "_")
        for i in range(n_per_relation):
            pre = subj_prefixes[i % len(subj_prefixes)]
            mid = mid_words[i % len(mid_words)]
            if i % 3 == 0:
                subj = f"SoloR{r_idx}N{i}"  # Exact 1-token subject
            elif i % 3 == 1:
                subj = f"{pre} EntityR{r_idx}N{i}"  # Exact 2-token subject
            else:
                subj = f"{pre} {mid} EntityR{r_idx}N{i}"  # Exact 3-token subject

            if i < n_per_relation // 2:
                obj = f"{obj_bank[i % 4]} Val{r_idx}"
            else:
                obj = f"{obj_bank[i % len(obj_bank)]} UniqR{r_idx}N{i}"
            alias = f"{obj} Alt"
            records.append(
                _build_fact_record(
                    fact_id=f"syn_{rel_slug}_{i:03d}",
                    subj_id=f"Q{r_idx:02d}{i:04d}",
                    subj=subj,
                    relation=rel,
                    obj=obj,
                    obj_id=f"O{r_idx:02d}{i:04d}",
                    possible_answers=[obj, alias],
                    s_pop=float(1000 - 10 * i),
                    o_pop=float(500 - 5 * i),
                    source="synthetic_popqa_mixed_len",
                )
            )

    assign_subject_splits(records)
    tag_answer_seen_in_fit(records)
    attach_manifest_sha256(records)
    return records


def load_popqa_filtered_exp6(
    tok_A: Any,
    tok_B: Any,
    *,
    phase0_dir: Path | None = None,
    dryrun_synthetic: bool = False,
) -> dict[str, Any]:
    """Load Wave-1 fixed-template PopQA filtered across both tokenizers (+ optional Phase 0 splits)."""
    if dryrun_synthetic:
        raw_facts = make_mixed_len_synthetic_popqa_fixture(n_per_relation=30)
        for f in raw_facts:
            for tk in ("T0", "T1", "T2", "T3"):
                p = f.prompts[tk]
                tok_A(f"{p} {f.obj}")
                tok_B(f"{p} {f.obj}")
                for a in f.possible_answers:
                    tok_A(f"{p} {a}")
                    tok_B(f"{p} {a}")
            tok_A(f.subj, add_special_tokens=False)
            tok_B(f.subj, add_special_tokens=False)
        kept, drop_rep = filter_facts_for_tokenizers(
            raw_facts, {"donor": tok_A, "recipient": tok_B}, templates=("T0", "T1")
        )
        return {
            "facts": kept,
            "drop_report": drop_rep,
            "pre_screened_absent_ids": None,
            "pre_screened_both_known_ids": None,
            "high_purity_ids": set(),
            "data_source": "synthetic_popqa_mixed_len",
        }

    if phase0_dir is not None:
        f_path = phase0_dir / "facts_filtered.jsonl"
        pf_path = phase0_dir / "phase0_per_fact.npz"
        if f_path.is_file() and pf_path.is_file():
            p0_facts = deserialize_facts_jsonl(f_path)
            pf = load_npz(pf_path)
            sample_chk = p0_facts[: min(64, len(p0_facts))]
            wave1_ok = bool(sample_chk) and all(
                f.prompts.get("T0") == render_template(f.relation, f.subj, "T0").prompt
                and f.prompts.get("T1") == render_template(f.relation, f.subj, "T1").prompt
                for f in sample_chk
            )
            has_strata = "strata" in pf and "fact_ids" in pf and len(p0_facts) == int(pf["fact_ids"].shape[0])
            if wave1_ok and has_strata:
                strata_map = {str(pf["fact_ids"][i]): str(pf["strata"][i]) for i in range(len(p0_facts))}
                hp5_arr = pf.get("high_purity_rank_gt_5")
                hp5_ids = {
                    str(pf["fact_ids"][i])
                    for i in range(len(p0_facts))
                    if hp5_arr is not None and int(hp5_arr[i]) == 1
                }
                kept, drop_rep = filter_facts_for_tokenizers(
                    p0_facts, {"donor": tok_A, "recipient": tok_B}, templates=("T0", "T1")
                )
                kept_ids = {f.fact_id for f in kept}
                absent_ids = [
                    f.fact_id
                    for f in kept
                    if f.split == "POOL_TEST" and strata_map.get(f.fact_id) == "TEST_TRULY_ABSENT"
                ]
                bk_ids = [
                    f.fact_id
                    for f in kept
                    if f.split == "POOL_TEST" and strata_map.get(f.fact_id) == "TEST_BOTH_KNOWN"
                ]
                if absent_ids:
                    print(
                        f"[Data] Reusing Wave-1 Phase 0 split from {phase0_dir}: "
                        f"kept={len(kept)}/{len(p0_facts)} (dropped={drop_rep['dropped_total']}), "
                        f"TEST_TRULY_ABSENT={len(absent_ids)}, TEST_BOTH_KNOWN={len(bk_ids)}"
                    )
                    return {
                        "facts": kept,
                        "drop_report": drop_rep,
                        "pre_screened_absent_ids": absent_ids,
                        "pre_screened_both_known_ids": bk_ids if bk_ids else None,
                        "high_purity_ids": hp5_ids & kept_ids,
                        "data_source": f"phase0_wave1:{phase0_dir}",
                    }
            print(
                f"[Data] Warning: --phase0-dir={phase0_dir} lacked Wave-1 templates (wave1_ok={wave1_ok}) "
                f"or TEST_TRULY_ABSENT (has_strata={has_strata}); falling back to fresh PopQA-16-Cloze."
            )
        else:
            print(
                f"[Data] Warning: --phase0-dir={phase0_dir} missing facts_filtered.jsonl or phase0_per_fact.npz; "
                "falling back to fresh PopQA-16-Cloze."
            )

    raw_facts = load_popqa_16_cloze()
    kept, drop_rep = filter_facts_for_tokenizers(
        raw_facts, {"donor": tok_A, "recipient": tok_B}, templates=("T0", "T1")
    )
    print(
        f"[Data] Loaded fresh PopQA-16-Cloze Wave-1 templates: "
        f"kept={len(kept)}/{len(raw_facts)} (dropped={drop_rep['dropped_total']})"
    )
    return {
        "facts": kept,
        "drop_report": drop_rep,
        "pre_screened_absent_ids": None,
        "pre_screened_both_known_ids": None,
        "high_purity_ids": set(),
        "data_source": "popqa_16_cloze_fresh",
    }


# ---------------------------------------------------------------------------
# Multi-Layer Batched Extraction (`L0..l_end`: h_in, d_attn, h_mid, d_mlp, h_out)
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_multilayer_states_single_pass(
    model: nn.Module,
    tokenizer: Any,
    facts: Sequence[FactRecord],
    l_end: int,
    *,
    template: str = "T0",
    batch_size: int = 16,
    device: torch.device,
) -> dict[str, Any]:
    """Extract fp32 states across ALL layers `0..l_end` at `t_subj` in ONE batched pass.

    Stores compact exact basis (`h_in_0 [N, d]`, `h_mid [L, N, d]`, `h_out [L, N, d]`)
    from which all 5 streams (`h_in`, `d_attn`, `h_mid`, `d_mlp`, `h_out`) are recovered
    exactly, and verifies residual telescoping at every layer `0..l_end`.
    """
    t0 = time.perf_counter()
    adapter = inspect_model(model, warn_on_post_norm=False)
    n_layers = int(l_end) + 1
    if n_layers > adapter.n_layers:
        raise ValueError(f"l_end={l_end} requires {n_layers} layers, but {adapter.arch} has {adapter.n_layers}")

    d_model = int(adapter.d_model)
    model_dtype = next(model.parameters()).dtype
    n_facts = len(facts)
    fid_to_row = {f.fact_id: i for i, f in enumerate(facts)}

    if n_facts == 0:
        return {
            "l_end": int(l_end),
            "n_layers": n_layers,
            "d_model": d_model,
            "template": template,
            "fid_to_row": {},
            "h_in_0": torch.empty((0, d_model), dtype=torch.float32),
            "h_mid": torch.empty((n_layers, 0, d_model), dtype=torch.float32),
            "h_out": torch.empty((n_layers, 0, d_model), dtype=torch.float32),
            "identity_check": {"passed": True, "n_facts": 0},
            "elapsed_sec": 0.0,
        }

    prompt_ids_list: list[list[int]] = []
    subj_pos_arr = np.empty(n_facts, dtype=np.int32)
    by_len: dict[int, list[int]] = defaultdict(list)
    for i, f in enumerate(facts):
        prompt, span = f.get_prompt_and_span(template)
        p_subj = locate_subject_last_token(tokenizer, prompt, f.subj, char_span=span)
        ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        prompt_ids_list.append(ids)
        subj_pos_arr[i] = p_subj
        by_len[len(ids)].append(i)

    h_in_0_all = torch.empty((n_facts, d_model), dtype=torch.float32)
    h_mid_all = torch.empty((n_layers, n_facts, d_model), dtype=torch.float32)
    h_out_all = torch.empty((n_layers, n_facts, d_model), dtype=torch.float32)

    buf_in: dict[int, torch.Tensor] = {}
    buf_mid: dict[int, torch.Tensor] = {}
    buf_out: dict[int, torch.Tensor] = {}
    cur_pos_t: list[torch.Tensor] = []

    def _slice_pos(x: torch.Tensor) -> torch.Tensor:
        xf = x.detach().float()
        b_idx = torch.arange(xf.shape[0], device=xf.device)
        return xf[b_idx, cur_pos_t[0]].cpu()

    handles: list[Any] = []
    for l_idx in range(n_layers):
        spec = adapter.get_layer(l_idx)
        pre_mod = spec.pre_mlp_norm if spec.pre_mlp_norm is not None else spec.mlp_block

        def _make_in_hook(layer_i: int):
            def _h_in(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                hs = args[0] if (args and isinstance(args[0], torch.Tensor)) else kwargs.get("hidden_states")
                if isinstance(hs, torch.Tensor):
                    buf_in[layer_i] = _slice_pos(hs)

            return _h_in

        def _make_mid_hook(layer_i: int):
            def _h_mid(mod: nn.Module, args: tuple[Any, ...]) -> None:
                if args and isinstance(args[0], torch.Tensor):
                    buf_mid[layer_i] = _slice_pos(args[0])

            return _h_mid

        def _make_out_hook(layer_i: int):
            def _h_out(mod: nn.Module, inp: Any, out: Any) -> None:
                hs = out[0] if isinstance(out, tuple) else out
                if isinstance(hs, torch.Tensor):
                    buf_out[layer_i] = _slice_pos(hs)

            return _h_out

        handles.append(spec.layer.register_forward_pre_hook(_make_in_hook(l_idx), with_kwargs=True))
        handles.append(pre_mod.register_forward_pre_hook(_make_mid_hook(l_idx)))
        handles.append(spec.layer.register_forward_hook(_make_out_hook(l_idx)))

    max_chain_err = 0.0
    max_telescope_err = 0.0
    supports_use_cache = _model_supports_use_cache(model)
    was_training = model.training
    model.eval()
    try:
        for _, indices in by_len.items():
            for start in range(0, len(indices), batch_size):
                chunk = indices[start : start + batch_size]
                inp = torch.tensor([prompt_ids_list[i] for i in chunk], dtype=torch.long, device=device)
                pos_t = torch.tensor([int(subj_pos_arr[i]) for i in chunk], dtype=torch.long, device=device)
                cur_pos_t[:] = [pos_t]
                buf_in.clear()
                buf_mid.clear()
                buf_out.clear()

                _forward_no_cache(model, inp, supports_use_cache)

                idx_t = torch.tensor(chunk, dtype=torch.long)
                h0 = buf_in[0]
                h_in_0_all[idx_t] = h0

                running = h0.clone()
                for l_idx in range(n_layers):
                    hi = buf_in[l_idx]
                    hm = buf_mid[l_idx]
                    ho = buf_out[l_idx]
                    if l_idx > 0:
                        chain_err = float((hi - buf_out[l_idx - 1]).abs().max().item())
                        max_chain_err = max(max_chain_err, chain_err)
                    d_attn = hm - hi
                    d_mlp = ho - hm
                    running = running + d_attn + d_mlp
                    h_mid_all[l_idx, idx_t] = hm
                    h_out_all[l_idx, idx_t] = ho

                tele_err = float((running - buf_out[l_end]).abs().max().item())
                max_telescope_err = max(max_telescope_err, tele_err)
    finally:
        for h in reversed(handles):
            h.remove()
        if was_training:
            model.train()

    chain_tol = 1e-4 if model_dtype == torch.float32 else 1e-2
    tele_tol = 1e-3 if model_dtype == torch.float32 else 5e-2
    if max_chain_err >= chain_tol:
        raise AssertionError(
            f"Layer chaining h_in^(l) == h_out^(l-1) failed on {adapter.arch}: "
            f"max_err={max_chain_err:.3e} >= {chain_tol:.3e}"
        )
    if max_telescope_err >= tele_tol:
        raise AssertionError(
            f"Residual telescoping h_0 + sum(d_attn + d_mlp) == h_out^(l_end) failed on {adapter.arch}: "
            f"max_err={max_telescope_err:.3e} >= {tele_tol:.3e}"
        )

    return {
        "l_end": int(l_end),
        "n_layers": n_layers,
        "d_model": d_model,
        "template": template,
        "fid_to_row": fid_to_row,
        "h_in_0": h_in_0_all,
        "h_mid": h_mid_all,
        "h_out": h_out_all,
        "identity_check": {
            "model_dtype": str(model_dtype),
            "n_facts": n_facts,
            "n_layers": n_layers,
            "max_layer_chain_err": max_chain_err,
            "max_residual_telescope_err": max_telescope_err,
            "passed": True,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def derive_layer_streams(
    ext: Mapping[str, Any],
    layer_idx: int,
    row_indices: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Return exact fp32 `{h_in, d_attn, h_mid, d_mlp, h_out}` `[N, d]` for `layer_idx`."""
    h_in_full = ext["h_in_0"] if layer_idx == 0 else ext["h_out"][layer_idx - 1]
    h_mid_full = ext["h_mid"][layer_idx]
    h_out_full = ext["h_out"][layer_idx]
    if row_indices is not None:
        h_in = h_in_full.index_select(0, row_indices)
        h_mid = h_mid_full.index_select(0, row_indices)
        h_out = h_out_full.index_select(0, row_indices)
    else:
        h_in, h_mid, h_out = h_in_full, h_mid_full, h_out_full
    return {
        "h_in": h_in,
        "d_attn": h_mid - h_in,
        "h_mid": h_mid,
        "d_mlp": h_out - h_mid,
        "h_out": h_out,
    }


def _row_indices_for_facts(ext: Mapping[str, Any], facts: Sequence[FactRecord]) -> torch.Tensor:
    fmap = ext["fid_to_row"]
    return torch.tensor([fmap[f.fact_id] for f in facts], dtype=torch.long)


# ---------------------------------------------------------------------------
# Fast Batched Recall Screening (Used When --phase0-dir Omitted or Viability Needs Screening)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _fast_greedy_decode_batch(
    model: nn.Module,
    prompt_id_lists: Sequence[list[int]],
    *,
    max_new_tokens: int,
    device: torch.device,
    use_kv_cache: bool = True,
) -> tuple[list[int], list[list[int]]]:
    if not prompt_id_lists:
        return [], []
    inp = torch.tensor(prompt_id_lists, dtype=torch.long, device=device)
    gen_cols: list[torch.Tensor] = []
    first_ids: list[int] = []
    supports_use_cache = _model_supports_use_cache(model)

    if use_kv_cache and supports_use_cache:
        out = model(input_ids=inp, use_cache=True)
        past = getattr(out, "past_key_values", None)
        if past is not None:
            raw = out.logits if hasattr(out, "logits") else out[0]
            next_tok = torch.argmax(raw[:, -1, :].float(), dim=-1)
            first_ids = [int(x) for x in next_tok.cpu().tolist()]
            gen_cols.append(next_tok)
            for _ in range(max_new_tokens - 1):
                out = model(
                    input_ids=next_tok.unsqueeze(-1),
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                raw = out.logits if hasattr(out, "logits") else out[0]
                next_tok = torch.argmax(raw[:, -1, :].float(), dim=-1)
                gen_cols.append(next_tok)
            gen_mat = torch.stack(gen_cols, dim=1).cpu().tolist()
            return first_ids, [[int(t) for t in row] for row in gen_mat]

    cur = inp
    for step in range(max_new_tokens):
        out = _forward_no_cache(model, cur, supports_use_cache)
        raw = out.logits if hasattr(out, "logits") else out[0]
        next_tok = torch.argmax(raw[:, -1, :].float(), dim=-1)
        if step == 0:
            first_ids = [int(x) for x in next_tok.cpu().tolist()]
        gen_cols.append(next_tok)
        cur = torch.cat([cur, next_tok.unsqueeze(-1)], dim=-1)
    gen_mat = torch.stack(gen_cols, dim=1).cpu().tolist()
    return first_ids, [[int(t) for t in row] for row in gen_mat]


@torch.no_grad()
def screen_model_recall_batched(
    model: nn.Module,
    tokenizer: Any,
    facts: Sequence[FactRecord],
    *,
    template: str,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, dict[str, bool]]:
    """Fast batched greedy recall screen returning `{fact_id: {'raw': bool, 'clean_no_bcd': bool}}`."""
    if not facts:
        return {}
    by_len: dict[int, list[int]] = defaultdict(list)
    pids_list: list[list[int]] = []
    for i, f in enumerate(facts):
        p, _ = f.get_prompt_and_span(template)
        ids = list(tokenizer(p, add_special_tokens=True)["input_ids"])
        pids_list.append(ids)
        by_len[len(ids)].append(i)

    results: dict[str, dict[str, bool]] = {}
    was_training = model.training
    model.eval()
    try:
        for _, idxs in by_len.items():
            for start in range(0, len(idxs), batch_size):
                chunk = idxs[start : start + batch_size]
                _, gen_lists = _fast_greedy_decode_batch(
                    model,
                    [pids_list[i] for i in chunk],
                    max_new_tokens=max_new_tokens,
                    device=device,
                    use_kv_cache=True,
                )
                for bi, orig_i in enumerate(chunk):
                    f = facts[orig_i]
                    txt = (
                        tokenizer.decode(gen_lists[bi], skip_special_tokens=True)
                        if hasattr(tokenizer, "decode")
                        else " ".join(map(str, gen_lists[bi]))
                    )
                    g = grade_all_clean_modes(txt, f.obj, f.possible_answers)
                    results[f.fact_id] = {
                        "raw": bool(g["raw"]),
                        "clean_no_bcd": bool(g["clean_no_bcd"]),
                    }
    finally:
        if was_training:
            model.train()
    return results


# ---------------------------------------------------------------------------
# Stage 2: Multi-Block fp64 Procrustes (`R_joint`, `R_full3`, `R_global`) & Geometry
# ---------------------------------------------------------------------------


def make_stream_view_for_R(
    R_cpu_fp32: torch.Tensor,
    Z_A: torch.Tensor,
    Z_B: torch.Tensor,
    *,
    kind: str,
    linalg_dev: str | torch.device,
    eps: float = 1e-8,
) -> ProcrustesMap:
    """Attach exact fp64 stream-specific `(mu_A, mu_B, s_pk, s_pull, s_push)` to a shared orthogonal `R`."""
    with torch.no_grad():
        za = Z_A.to(device=linalg_dev, dtype=torch.float64)
        zb = Z_B.to(device=linalg_dev, dtype=torch.float64)
        R64 = R_cpu_fp32.to(device=linalg_dev, dtype=torch.float64)
        mu_a = za.mean(dim=0)
        mu_b = zb.mean(dim=0)
        za_c = za - mu_a
        zb_c = zb - mu_b
        na = float(torch.linalg.norm(za_c).clamp_min(eps).item())
        nb = float(torch.linalg.norm(zb_c).clamp_min(eps).item())
        s_pk = float(nb / max(na, eps))
        s_push = float((nb / torch.linalg.norm(za_c @ R64.T).clamp_min(eps)).item())
        s_pull = float((na / torch.linalg.norm(zb_c @ R64).clamp_min(eps)).item())
        d_b, d_a = int(R64.shape[0]), int(R64.shape[1])
        return ProcrustesMap(
            R=R_cpu_fp32.detach().cpu().float().contiguous(),
            mu_A=mu_a.detach().cpu().float().contiguous(),
            mu_B=mu_b.detach().cpu().float().contiguous(),
            s_pk=s_pk,
            s_pull=s_pull,
            s_push=s_push,
            d_A=d_a,
            d_B=d_b,
            n_train=int(za.shape[0]),
            rank=min(d_a, d_b, max(1, int(za.shape[0]) - 1)),
            kind=kind,
            metadata={"linalg_device": str(linalg_dev)},
        )


def fit_multi_block_procrustes_R(
    blocks_A: Sequence[torch.Tensor],
    blocks_B: Sequence[torch.Tensor],
    *,
    device: str | torch.device | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Exact fp64 orthogonal Procrustes `R [d_B, d_A]` over Frobenius-normalized centered blocks.

    Accumulates the exact stacked cross-covariance `M = sum_k Z_{B,k}^T Z_{A,k}` block-by-block
    in fp64 (memory O(d_A * d_B), zero giant-stack OOM), then computes thin SVD `U S V^T -> U V^T`.
    """
    if not blocks_A or len(blocks_A) != len(blocks_B):
        raise ValueError("blocks_A and blocks_B must be non-empty sequences of equal length")
    linalg_dev = resolve_linalg_device(device)
    with torch.no_grad():
        d_a = int(blocks_A[0].shape[1])
        d_b = int(blocks_B[0].shape[1])
        M = torch.zeros((d_b, d_a), dtype=torch.float64, device=linalg_dev)
        for za_in, zb_in in zip(blocks_A, blocks_B):
            za = za_in.to(device=linalg_dev, dtype=torch.float64)
            zb = zb_in.to(device=linalg_dev, dtype=torch.float64)
            za_c = za - za.mean(dim=0, keepdim=True)
            zb_c = zb - zb.mean(dim=0, keepdim=True)
            na = torch.linalg.norm(za_c).clamp_min(eps)
            nb = torch.linalg.norm(zb_c).clamp_min(eps)
            M = M + (zb_c / nb).T @ (za_c / na)
        u64, _, vh64 = torch.linalg.svd(M, full_matrices=False)
        R64 = u64 @ vh64
        d_min = min(d_a, d_b)
        tr_rtr = float((R64 * R64).sum().item())
        if abs(tr_rtr - float(d_min)) >= 1e-3:
            raise AssertionError(
                f"Multi-block Procrustes orthogonality invariant failed: tr(R^T R)={tr_rtr:.6f} vs {d_min}"
            )
        return R64.cpu().float().contiguous()


def _norm_trace_fp64(R1: torch.Tensor, R2: torch.Tensor) -> float:
    r1 = R1.detach().to(torch.float64).cpu()
    r2 = R2.detach().to(torch.float64).cpu()
    d_min = min(int(r1.shape[0]), int(r1.shape[1]))
    return float((r1 * r2).sum().item() / float(max(1, d_min)))


def _centered_cos_mean_fp64(
    Z_A_test: torch.Tensor,
    Z_B_test: torch.Tensor,
    pm: ProcrustesMap,
) -> float:
    with torch.no_grad():
        za = Z_A_test.detach().to(torch.float64).cpu()
        zb = Z_B_test.detach().to(torch.float64).cpu()
        mu_a = pm.mu_A.detach().to(torch.float64).cpu()
        mu_b = pm.mu_B.detach().to(torch.float64).cpu()
        R = pm.R.detach().to(torch.float64).cpu()
        pred_c = (za - mu_a) @ R.T
        true_c = zb - mu_b
        cos_v = F.cosine_similarity(pred_c, true_c, dim=-1)
        return float(cos_v.mean().item())


def compute_multilayer_geometry(
    donor_ext: Mapping[str, Any],
    recip_ext: Mapping[str, Any],
    fit_facts: Sequence[FactRecord],
    test_facts: Sequence[FactRecord],
    *,
    l_end: int,
    linalg_device: str | torch.device,
) -> dict[str, Any]:
    """Fit per-layer `R_joint`, `R_full3`, dedicated maps, and depth-global `R_global` across `0..l_end`."""
    t0 = time.perf_counter()
    linalg_dev = resolve_linalg_device(linalg_device)
    n_layers = int(l_end) + 1

    fit_idx_A = _row_indices_for_facts(donor_ext, fit_facts)
    fit_idx_B = _row_indices_for_facts(recip_ext, fit_facts)
    test_idx_A = _row_indices_for_facts(donor_ext, test_facts)
    test_idx_B = _row_indices_for_facts(recip_ext, test_facts)

    # First collect per-layer fit/test streams and accumulate exact R_global blocks
    global_blocks_A: list[torch.Tensor] = []
    global_blocks_B: list[torch.Tensor] = []
    fit_streams_A: list[dict[str, torch.Tensor]] = []
    fit_streams_B: list[dict[str, torch.Tensor]] = []
    test_streams_A: list[dict[str, torch.Tensor]] = []
    test_streams_B: list[dict[str, torch.Tensor]] = []

    for l_idx in range(n_layers):
        sa_f = derive_layer_streams(donor_ext, l_idx, fit_idx_A)
        sb_f = derive_layer_streams(recip_ext, l_idx, fit_idx_B)
        sa_t = derive_layer_streams(donor_ext, l_idx, test_idx_A)
        sb_t = derive_layer_streams(recip_ext, l_idx, test_idx_B)
        fit_streams_A.append(sa_f)
        fit_streams_B.append(sb_f)
        test_streams_A.append(sa_t)
        test_streams_B.append(sb_t)
        # Multi-layer generalization of R_joint^(l): stack equal-Frobenius (h_mid, d_mlp) per layer
        # (avoids double-weighting h_in^(l) == h_out^(l-1) across adjacent layers).
        for sname in ("h_mid", "d_mlp"):
            global_blocks_A.append(sa_f[sname])
            global_blocks_B.append(sb_f[sname])

    R_global = fit_multi_block_procrustes_R(global_blocks_A, global_blocks_B, device=linalg_dev)

    maps_by_layer: dict[int, dict[str, Any]] = {}
    by_layer_summary: dict[str, Any] = {}

    R_joint_list: list[torch.Tensor] = []
    R_full3_list: list[torch.Tensor] = []
    R_mid_list: list[torch.Tensor] = []
    R_dmlp_list: list[torch.Tensor] = []
    R_out_list: list[torch.Tensor] = []

    cos_mat_Rjoint = np.empty((n_layers, len(STREAM_NAMES)), dtype=np.float32)
    cos_mat_Rfull3 = np.empty((n_layers, len(STREAM_NAMES)), dtype=np.float32)
    cos_mat_ded = np.empty((n_layers, len(STREAM_NAMES)), dtype=np.float32)
    cos_mat_Rglobal = np.empty((n_layers, len(STREAM_NAMES)), dtype=np.float32)

    for l_idx in range(n_layers):
        sa_f, sb_f = fit_streams_A[l_idx], fit_streams_B[l_idx]
        sa_t, sb_t = test_streams_A[l_idx], test_streams_B[l_idx]

        # 1. Dedicated per-stream Procrustes maps
        ded_maps: dict[str, ProcrustesMap] = {}
        for sname in STREAM_NAMES:
            ded_maps[sname] = fit_procrustes(sa_f[sname], sb_f[sname], device=linalg_dev).to("cpu")

        # 2. Per-layer R_joint^(l) on [h_mid; d_mlp]
        joint_res = fit_joint_procrustes(
            sa_f["h_mid"], sb_f["h_mid"], sa_f["d_mlp"], sb_f["d_mlp"], device=linalg_dev
        )
        R_joint = joint_res["R"].detach().cpu().float()
        joint_views: dict[str, ProcrustesMap] = {
            "h_mid": joint_res["map_mid_view"],
            "d_mlp": joint_res["map_delta_view"],
        }
        for sname in ("h_in", "d_attn", "h_out"):
            joint_views[sname] = make_stream_view_for_R(
                R_joint, sa_f[sname], sb_f[sname], kind=f"R_joint_L{l_idx}_{sname}", linalg_dev=linalg_dev
            )

        # 3. Per-layer R_full3^(l) on [h_in; d_attn; d_mlp]
        R_full3 = fit_multi_block_procrustes_R(
            [sa_f["h_in"], sa_f["d_attn"], sa_f["d_mlp"]],
            [sb_f["h_in"], sb_f["d_attn"], sb_f["d_mlp"]],
            device=linalg_dev,
        )
        full3_views: dict[str, ProcrustesMap] = {
            sname: make_stream_view_for_R(
                R_full3, sa_f[sname], sb_f[sname], kind=f"R_full3_L{l_idx}_{sname}", linalg_dev=linalg_dev
            )
            for sname in STREAM_NAMES
        }

        # 4. Depth-global R_global views for layer l_idx
        global_views: dict[str, ProcrustesMap] = {
            sname: make_stream_view_for_R(
                R_global, sa_f[sname], sb_f[sname], kind=f"R_global_L{l_idx}_{sname}", linalg_dev=linalg_dev
            )
            for sname in STREAM_NAMES
        }

        R_joint_list.append(R_joint)
        R_full3_list.append(R_full3)
        R_mid_list.append(ded_maps["h_mid"].R)
        R_dmlp_list.append(ded_maps["d_mlp"].R)
        R_out_list.append(ded_maps["h_out"].R)

        maps_by_layer[l_idx] = {
            "dedicated": ded_maps,
            "R_joint": R_joint,
            "R_joint_views": joint_views,
            "R_full3": R_full3,
            "R_full3_views": full3_views,
            "R_global_views": global_views,
        }

        # Held-out centered cosines on POOL_TEST
        hc_j, hc_f3, hc_ded, hc_g = {}, {}, {}, {}
        ret_j, ret_f3, ret_g = {}, {}, {}
        for si, sname in enumerate(STREAM_NAMES):
            ck = STREAM_COS_KEYS[sname]
            vj = _centered_cos_mean_fp64(sa_t[sname], sb_t[sname], joint_views[sname])
            vf3 = _centered_cos_mean_fp64(sa_t[sname], sb_t[sname], full3_views[sname])
            vd = _centered_cos_mean_fp64(sa_t[sname], sb_t[sname], ded_maps[sname])
            vg = _centered_cos_mean_fp64(sa_t[sname], sb_t[sname], global_views[sname])
            hc_j[ck], hc_f3[ck], hc_ded[ck], hc_g[ck] = vj, vf3, vd, vg
            cos_mat_Rjoint[l_idx, si] = vj
            cos_mat_Rfull3[l_idx, si] = vf3
            cos_mat_ded[l_idx, si] = vd
            cos_mat_Rglobal[l_idx, si] = vg
            denom = vd if abs(vd) > 1e-8 else None
            ret_j[ck] = float(vj / denom) if denom is not None else None
            ret_f3[ck] = float(vf3 / denom) if denom is not None else None
            ret_g[ck] = float(vg / denom) if denom is not None else None

        by_layer_summary[str(l_idx)] = {
            "layer": int(l_idx),
            "heldout_centered_cos": {
                "R_joint": hc_j,
                "R_full3": hc_f3,
                "dedicated": hc_ded,
                "R_global": hc_g,
            },
            "retention_vs_dedicated": {
                "R_joint": ret_j,
                "R_full3": ret_f3,
                "R_global": ret_g,
            },
            "pairwise_traces": {
                "R_mid_vs_R_dmlp": _norm_trace_fp64(ded_maps["h_mid"].R, ded_maps["d_mlp"].R),
                "R_in_vs_R_dattn": _norm_trace_fp64(ded_maps["h_in"].R, ded_maps["d_attn"].R),
                "R_dattn_vs_R_dmlp": _norm_trace_fp64(ded_maps["d_attn"].R, ded_maps["d_mlp"].R),
                "R_joint_vs_R_mid": _norm_trace_fp64(R_joint, ded_maps["h_mid"].R),
                "R_joint_vs_R_dmlp": _norm_trace_fp64(R_joint, ded_maps["d_mlp"].R),
                "R_joint_vs_R_full3": _norm_trace_fp64(R_joint, R_full3),
                "R_joint_vs_R_out": _norm_trace_fp64(R_joint, ded_maps["h_out"].R),
                "R_full3_vs_R_out": _norm_trace_fp64(R_full3, ded_maps["h_out"].R),
            },
            "trace_vs_R_global": {
                "R_joint": _norm_trace_fp64(R_joint, R_global),
                "R_full3": _norm_trace_fp64(R_full3, R_global),
                "R_mid": _norm_trace_fp64(ded_maps["h_mid"].R, R_global),
                "R_dmlp": _norm_trace_fp64(ded_maps["d_mlp"].R, R_global),
                "R_out": _norm_trace_fp64(ded_maps["h_out"].R, R_global),
            },
            "scales_R_joint": {
                "s_pull_mid": float(joint_views["h_mid"].s_pull),
                "s_push_mid": float(joint_views["h_mid"].s_push),
                "s_pull_dmlp": float(joint_views["d_mlp"].s_pull),
                "s_push_dmlp": float(joint_views["d_mlp"].s_push),
            },
        }

    # Adjacent-layer gauge similarity + full L x L R_joint gauge similarity matrix
    def _adj_list(r_list: Sequence[torch.Tensor]) -> list[dict[str, Any]]:
        out = []
        for l_prev in range(len(r_list) - 1):
            out.append(
                {
                    "pair": f"L{l_prev}-L{l_prev + 1}",
                    "l_prev": int(l_prev),
                    "l_next": int(l_prev + 1),
                    "norm_trace": _norm_trace_fp64(r_list[l_prev], r_list[l_prev + 1]),
                }
            )
        return out

    adj_j = _adj_list(R_joint_list)
    adj_f3 = _adj_list(R_full3_list)
    adj_mid = _adj_list(R_mid_list)
    adj_dmlp = _adj_list(R_dmlp_list)
    adj_out = _adj_list(R_out_list)

    rjoint_layer_mat = np.empty((n_layers, n_layers), dtype=np.float32)
    rfull3_layer_mat = np.empty((n_layers, n_layers), dtype=np.float32)
    for i in range(n_layers):
        for j in range(n_layers):
            rjoint_layer_mat[i, j] = _norm_trace_fp64(R_joint_list[i], R_joint_list[j])
            rfull3_layer_mat[i, j] = _norm_trace_fp64(R_full3_list[i], R_full3_list[j])

    global_summary = {
        "mean_kappa_mid_R_global": float(cos_mat_Rglobal[:, 2].mean()),
        "mean_rho_dmlp_R_global": float(cos_mat_Rglobal[:, 3].mean()),
        "mean_kappa_out_R_global": float(cos_mat_Rglobal[:, 4].mean()),
        "mean_kappa_mid_R_joint": float(cos_mat_Rjoint[:, 2].mean()),
        "mean_rho_dmlp_R_joint": float(cos_mat_Rjoint[:, 3].mean()),
        "mean_kappa_out_R_joint": float(cos_mat_Rjoint[:, 4].mean()),
        "mean_kappa_mid_R_full3": float(cos_mat_Rfull3[:, 2].mean()),
        "mean_rho_dmlp_R_full3": float(cos_mat_Rfull3[:, 3].mean()),
        "mean_kappa_out_R_full3": float(cos_mat_Rfull3[:, 4].mean()),
        "mean_kappa_mid_dedicated": float(cos_mat_ded[:, 2].mean()),
        "mean_rho_dmlp_dedicated": float(cos_mat_ded[:, 3].mean()),
        "mean_kappa_out_dedicated": float(cos_mat_ded[:, 4].mean()),
        "mean_trace_R_joint_vs_R_global": float(
            np.mean([by_layer_summary[str(l)]["trace_vs_R_global"]["R_joint"] for l in range(n_layers)])
        ),
    }

    summary = {
        "l_end": int(l_end),
        "n_layers": n_layers,
        "n_fit": len(fit_facts),
        "n_test": len(test_facts),
        "d_A": int(donor_ext["d_model"]),
        "d_B": int(recip_ext["d_model"]),
        "by_layer": by_layer_summary,
        "adjacent_layer_gauge_similarity": {
            "R_joint": adj_j,
            "R_full3": adj_f3,
            "R_mid": adj_mid,
            "R_dmlp": adj_dmlp,
            "R_out": adj_out,
            "summary": {
                "R_joint_mean": float(np.mean([x["norm_trace"] for x in adj_j])) if adj_j else None,
                "R_joint_min": float(np.min([x["norm_trace"] for x in adj_j])) if adj_j else None,
                "R_full3_mean": float(np.mean([x["norm_trace"] for x in adj_f3])) if adj_f3 else None,
                "R_out_mean": float(np.mean([x["norm_trace"] for x in adj_out])) if adj_out else None,
            },
        },
        "global_map_summary": global_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    npz_geom = {
        "geom_layers": np.arange(n_layers, dtype=np.int32),
        "geom_streams": np.asarray(STREAM_NAMES, dtype=str),
        "geom_cos_R_joint": cos_mat_Rjoint,
        "geom_cos_R_full3": cos_mat_Rfull3,
        "geom_cos_dedicated": cos_mat_ded,
        "geom_cos_R_global": cos_mat_Rglobal,
        "geom_R_joint_layer_trace_matrix": rjoint_layer_mat,
        "geom_R_full3_layer_trace_matrix": rfull3_layer_mat,
    }
    return {
        "maps_by_layer": maps_by_layer,
        "R_global": R_global,
        "summary": summary,
        "npz": npz_geom,
    }


# ---------------------------------------------------------------------------
# Multi-Layer Cascade Hooks (Live MLP Weight Graft, Oracle MLP, Sublayer-Sum, Attn-Only)
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_donor_mlp_fp32(
    x_A_fp32: torch.Tensor,
    donor_mlp_weights: Mapping[str, Any],
    *,
    exec_device: torch.device,
) -> torch.Tensor:
    """Evaluate Donor's exact dense SwiGLU MLP in fp32 (with pre_mlp_norm & optional post_ffn_norm)."""
    x_dev = x_A_fp32.to(device=exec_device, dtype=torch.float32)
    norm_w = donor_mlp_weights["norm_weight"].to(device=exec_device, dtype=torch.float32)
    u_A = apply_rmsnorm_fp32(x_dev, norm_w, float(donor_mlp_weights["norm_eps"]))
    w_gate = donor_mlp_weights["W_gate"].to(device=exec_device, dtype=torch.float32)
    w_up = donor_mlp_weights["W_up"].to(device=exec_device, dtype=torch.float32)
    w_down = donor_mlp_weights["W_down"].to(device=exec_device, dtype=torch.float32)
    gate = F.linear(u_A, w_gate)
    up = F.linear(u_A, w_up)
    a = apply_activation_fp32(gate, str(donor_mlp_weights.get("act_name", "silu"))) * up
    d_mlp_A = F.linear(a, w_down)
    post_w = donor_mlp_weights.get("post_ffn_norm_weight")
    if post_w is not None:
        d_mlp_A = apply_rmsnorm_fp32(
            d_mlp_A,
            post_w.to(device=exec_device, dtype=torch.float32),
            float(donor_mlp_weights.get("post_ffn_norm_eps") or 1e-6),
        )
    return d_mlp_A


def _build_span_flat_indices(
    spans: Sequence[tuple[int, int]],
    b_sz: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(spans) != b_sz:
        raise ValueError(f"spans length {len(spans)} != batch_size {b_sz}")
    b_flat: list[int] = []
    t_flat: list[int] = []
    for bi, (t0, t1) in enumerate(spans):
        s = int(t0) if int(t0) >= 0 else seq_len + int(t0)
        e = int(t1) if int(t1) >= 0 else seq_len + int(t1)
        if not (0 <= s <= e < seq_len):
            raise IndexError(f"Span ({t0}, {t1}) resolved ({s}, {e}) out of bounds for seq_len={seq_len}")
        for pos in range(s, e + 1):
            b_flat.append(bi)
            t_flat.append(pos)
    return (
        torch.tensor(b_flat, dtype=torch.long, device=device),
        torch.tensor(t_flat, dtype=torch.long, device=device),
    )


def _resolve_batch_positions(
    positions: Sequence[int] | torch.Tensor,
    b_sz: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(positions, torch.Tensor):
        plist = [int(p) for p in positions.detach().cpu().reshape(-1).tolist()]
    else:
        plist = [int(p) for p in positions]
    if len(plist) != b_sz:
        raise ValueError(f"positions length {len(plist)} != batch_size {b_sz}")
    resolved = [p if p >= 0 else seq_len + p for p in plist]
    for bi, p in enumerate(resolved):
        if not (0 <= p < seq_len):
            raise IndexError(f"Position {plist[bi]} (resolved {p}) out of bounds for seq_len={seq_len}")
    return torch.tensor(resolved, dtype=torch.long, device=device)


class LiveMultiLayerMlpCascadeHook:
    """TRUE ZERO-GRADIENT multi-layer weight-graft hook (`M1`, `M2a`, `M2b`).

    Recipient Attention runs completely LIVE at every layer. At each hooked layer `l` and
    STRICTLY at token positions inside `spans[b] = (t_start, t_end)` (inclusive):
      1. Pull live `x_B = h_mid_B^(l)` into Donor space via `map_mid^(l)`:
           `x_A_hat = mu_A_mid + s_pull_mid * R^T @ (x_B - mu_B_mid)`
      2. Evaluate Donor's frozen `MLP_A^(l)` in fp32 (ZERO Donor activations used at inference!).
      3. Push centered delta back via `map_dmlp^(l)`:
           `d_B_hat = mu_B_d + s_push_d * R @ (MLP_A^(l)(x_A_hat) - mu_A_d)`
      4. Set `h_out_B^(l)[b, t] = x_B + d_B_hat` for `t in spans[b]`, leaving all `t not in spans[b]`
         bit-for-bit untouched.

    On 1-token subjects (`t_start == t_end == t_subj`), `M2b` executes the EXACT same indices
    and arithmetic as `M2a`.
    """

    def __init__(
        self,
        model_or_adapter: nn.Module | ModelAdapter,
        layers: Sequence[int],
        *,
        donor_mlps_by_layer: Mapping[int, Mapping[str, Any]],
        map_mid_by_layer: Mapping[int, ProcrustesMap],
        map_dmlp_by_layer: Mapping[int, ProcrustesMap],
        spans: Sequence[tuple[int, int]],
        exec_device: torch.device | str = "cpu",
        kv_cache_safe: bool = True,
    ) -> None:
        self.adapter = _ensure_adapter(model_or_adapter)
        self.layers = [int(l) for l in layers]
        self.donor_mlps = {int(l): donor_mlps_by_layer[int(l)] for l in self.layers}
        self.map_mid = {int(l): map_mid_by_layer[int(l)] for l in self.layers}
        self.map_dmlp = {int(l): map_dmlp_by_layer[int(l)] for l in self.layers}
        self.spans = [(int(a), int(b)) for a, b in spans]
        self.exec_device = torch.device(exec_device)
        self.kv_cache_safe = bool(kv_cache_safe)

        self._handles: list[Any] = []
        self._pending: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._prefill_done: set[int] = set()

    def reset(self) -> None:
        self._pending.clear()
        self._prefill_done.clear()

    def attach(self) -> "LiveMultiLayerMlpCascadeHook":
        if self._handles:
            raise RuntimeError("LiveMultiLayerMlpCascadeHook already attached")
        self.reset()
        try:
            for l_idx in self.layers:
                spec = self.adapter.get_layer(l_idx)
                pre_mod = spec.pre_mlp_norm if spec.pre_mlp_norm is not None else spec.mlp_block

                def _make_pre(layer_i: int):
                    pm_mid = self.map_mid[layer_i]
                    pm_del = self.map_dmlp[layer_i]
                    w_mlp = self.donor_mlps[layer_i]

                    def _cap_and_compute(mod: nn.Module, args: tuple[Any, ...]) -> None:
                        if not args or not isinstance(args[0], torch.Tensor) or args[0].ndim != 3:
                            return
                        hs = args[0]
                        b_sz, seq_len, _ = hs.shape
                        if self.kv_cache_safe and seq_len == 1 and (layer_i in self._prefill_done):
                            self._pending.pop(layer_i, None)
                            return
                        b_flat, t_flat = _build_span_flat_indices(self.spans, b_sz, seq_len, hs.device)
                        x_b_sel = hs[b_flat, t_flat, :].detach().float()  # [M, d_B]

                        # Pull back -> Donor MLP -> Push centered write (all strictly fp32)
                        x_b_ex = x_b_sel.to(self.exec_device)
                        mu_b_m = pm_mid.mu_B.to(device=self.exec_device, dtype=torch.float32)
                        mu_a_m = pm_mid.mu_A.to(device=self.exec_device, dtype=torch.float32)
                        R_m = pm_mid.R.to(device=self.exec_device, dtype=torch.float32)
                        x_a_hat = mu_a_m + float(pm_mid.s_pull) * ((x_b_ex - mu_b_m) @ R_m)

                        d_a = eval_donor_mlp_fp32(x_a_hat, w_mlp, exec_device=self.exec_device)

                        mu_a_d = pm_del.mu_A.to(device=self.exec_device, dtype=torch.float32)
                        mu_b_d = pm_del.mu_B.to(device=self.exec_device, dtype=torch.float32)
                        R_d = pm_del.R.to(device=self.exec_device, dtype=torch.float32)
                        d_b_hat = mu_b_d + float(pm_del.s_push) * F.linear(d_a - mu_a_d, R_d)

                        self._pending[layer_i] = (
                            b_flat,
                            t_flat,
                            x_b_sel,
                            d_b_hat.to(device=hs.device, dtype=torch.float32),
                        )
                        self._prefill_done.add(layer_i)

                    return _cap_and_compute

                def _make_post(layer_i: int):
                    def _replace_out(mod: nn.Module, inp: Any, out: Any) -> Any:
                        item = self._pending.pop(layer_i, None)
                        if item is None:
                            return out
                        b_flat, t_flat, x_b_sel, d_b_hat = item
                        base_out = out[0] if isinstance(out, tuple) else out
                        out_fp32 = base_out.float().clone()
                        out_fp32[b_flat, t_flat, :] = x_b_sel.to(out_fp32.device) + d_b_hat.to(out_fp32.device)
                        new_out = out_fp32.to(base_out.dtype)
                        return (new_out, *out[1:]) if isinstance(out, tuple) else new_out

                    return _replace_out

                self._handles.append(pre_mod.register_forward_pre_hook(_make_pre(l_idx)))
                self._handles.append(spec.layer.register_forward_hook(_make_post(l_idx)))
        except Exception:
            self.remove()
            raise
        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()
        self._pending.clear()

    def __enter__(self) -> "LiveMultiLayerMlpCascadeHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


class OracleMultiLayerMlpCascadeHook:
    """Multi-layer oracle MLP cascade (`M2c`, `M2d`): Recipient Attention live; MLP write replaced at `t_subj`."""

    def __init__(
        self,
        model_or_adapter: nn.Module | ModelAdapter,
        layers: Sequence[int],
        *,
        d_mlp_hat_by_layer: Mapping[int, torch.Tensor],  # [B, d_B] per layer
        positions: Sequence[int],
        kv_cache_safe: bool = True,
    ) -> None:
        self.adapter = _ensure_adapter(model_or_adapter)
        self.layers = [int(l) for l in layers]
        self.d_mlp_hat = {int(l): d_mlp_hat_by_layer[int(l)].detach().float() for l in self.layers}
        self.positions = [int(p) for p in positions]
        self.kv_cache_safe = bool(kv_cache_safe)
        self._handles: list[Any] = []
        self._pending: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._prefill_done: set[int] = set()

    def reset(self) -> None:
        self._pending.clear()
        self._prefill_done.clear()

    def attach(self) -> "OracleMultiLayerMlpCascadeHook":
        if self._handles:
            raise RuntimeError("OracleMultiLayerMlpCascadeHook already attached")
        self.reset()
        try:
            for l_idx in self.layers:
                spec = self.adapter.get_layer(l_idx)
                pre_mod = spec.pre_mlp_norm if spec.pre_mlp_norm is not None else spec.mlp_block

                def _make_pre(layer_i: int):
                    def _cap(mod: nn.Module, args: tuple[Any, ...]) -> None:
                        if not args or not isinstance(args[0], torch.Tensor) or args[0].ndim != 3:
                            return
                        hs = args[0]
                        b_sz, seq_len, _ = hs.shape
                        if self.kv_cache_safe and seq_len == 1 and (layer_i in self._prefill_done):
                            self._pending.pop(layer_i, None)
                            return
                        pos_t = _resolve_batch_positions(self.positions, b_sz, seq_len, hs.device)
                        b_idx = torch.arange(b_sz, device=hs.device)
                        self._pending[layer_i] = (pos_t, hs[b_idx, pos_t, :].detach().float())
                        self._prefill_done.add(layer_i)

                    return _cap

                def _make_post(layer_i: int):
                    d_vec = self.d_mlp_hat[layer_i]

                    def _rep(mod: nn.Module, inp: Any, out: Any) -> Any:
                        item = self._pending.pop(layer_i, None)
                        if item is None:
                            return out
                        pos_t, x_mid = item
                        base_out = out[0] if isinstance(out, tuple) else out
                        b_sz = base_out.shape[0]
                        b_idx = torch.arange(b_sz, device=base_out.device)
                        d_dev = d_vec.to(device=base_out.device, dtype=torch.float32)
                        if d_dev.ndim == 1:
                            d_dev = d_dev.unsqueeze(0).expand(b_sz, -1)
                        out_fp32 = base_out.float().clone()
                        out_fp32[b_idx, pos_t, :] = x_mid.to(out_fp32.device) + d_dev
                        new_out = out_fp32.to(base_out.dtype)
                        return (new_out, *out[1:]) if isinstance(out, tuple) else new_out

                    return _rep

                self._handles.append(pre_mod.register_forward_pre_hook(_make_pre(l_idx)))
                self._handles.append(spec.layer.register_forward_hook(_make_post(l_idx)))
        except Exception:
            self.remove()
            raise
        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()
        self._pending.clear()

    def __enter__(self) -> "OracleMultiLayerMlpCascadeHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


class SublayerCascadeHook:
    """Sequential multi-layer sublayer-write cascade at `t_subj` across `0..l_end` (`M3a` & `M3b`).

    - Patches `h_in^(0)(t_subj) <- h_in_0_hat`.
    - When `replace_mlp=True` (`M3a_sublayer_sum_Rfull3` / `M3a_sublayer_sum_Rjoint`):
        At every layer `l in 0..l_end`, sets `h_out^(l)(t_subj) = h_in^(l)(t_subj) + d_attn_hat^(l) + d_mlp_hat^(l)`,
        so layer `l+1` receives the exact chained state `h_0_hat + sum_{j<=l} (d_attn_hat^(j) + d_mlp_hat^(j))`
        and all later tokens `t > t_subj` attend to the chained subject state at every layer!
    - When `replace_mlp=False` (`M3b_attn_only_cascade_tsubj`):
        At every layer `l in 0..l_end`, replaces `h_mid^(l)(t_subj) <- h_in^(l)(t_subj) + d_attn_hat^(l)`
        BEFORE `pre_mlp_norm` (and adds `(h_mid_new - h_mid_orig)` after layer `l`), so Recipient's
        `MLP_B^(l)` executes LIVE on `h_in^(l) + d_attn_hat^(l)` while all `t != t_subj` stay untouched!
    """

    def __init__(
        self,
        model_or_adapter: nn.Module | ModelAdapter,
        l_end: int,
        *,
        h_in_0_hat: torch.Tensor,
        d_attn_hat_by_layer: Mapping[int, torch.Tensor],
        d_mlp_hat_by_layer: Mapping[int, torch.Tensor] | None,
        positions: Sequence[int],
        replace_mlp: bool = True,
        kv_cache_safe: bool = True,
    ) -> None:
        self.adapter = _ensure_adapter(model_or_adapter)
        self.l_end = int(l_end)
        self.layers = list(range(self.l_end + 1))
        self.h_in_0_hat = h_in_0_hat.detach().float()
        self.d_attn_hat = {l: d_attn_hat_by_layer[l].detach().float() for l in self.layers}
        self.replace_mlp = bool(replace_mlp)
        if self.replace_mlp:
            if d_mlp_hat_by_layer is None:
                raise ValueError("d_mlp_hat_by_layer is required when replace_mlp=True")
            self.d_mlp_hat = {l: d_mlp_hat_by_layer[l].detach().float() for l in self.layers}
        else:
            self.d_mlp_hat = {}
        self.positions = [int(p) for p in positions]
        self.kv_cache_safe = bool(kv_cache_safe)

        self._handles: list[Any] = []
        self._pending_in: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._pending_delta: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._prefill_in_done: set[int] = set()
        self._prefill_mid_done: set[int] = set()

    def reset(self) -> None:
        self._pending_in.clear()
        self._pending_delta.clear()
        self._prefill_in_done.clear()
        self._prefill_mid_done.clear()

    def _expand(self, vec: torch.Tensor, b_sz: int, device: torch.device) -> torch.Tensor:
        t = vec.to(device=device, dtype=torch.float32)
        return t.unsqueeze(0).expand(b_sz, -1) if t.ndim == 1 else t

    def attach(self) -> "SublayerCascadeHook":
        if self._handles:
            raise RuntimeError("SublayerCascadeHook already attached")
        self.reset()
        try:
            for l_idx in self.layers:
                spec = self.adapter.get_layer(l_idx)
                pre_mod = spec.pre_mlp_norm if spec.pre_mlp_norm is not None else spec.mlp_block

                def _make_layer_pre(layer_i: int):
                    def _pre(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
                        use_kw = False
                        if args and isinstance(args[0], torch.Tensor):
                            hs = args[0]
                        elif "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
                            hs = kwargs["hidden_states"]
                            use_kw = True
                        else:
                            return args, kwargs
                        if hs.ndim != 3:
                            return args, kwargs
                        b_sz, seq_len, _ = hs.shape
                        if self.kv_cache_safe and seq_len == 1 and (layer_i in self._prefill_in_done):
                            self._pending_in.pop(layer_i, None)
                            return args, kwargs

                        pos_t = _resolve_batch_positions(self.positions, b_sz, seq_len, hs.device)
                        b_idx = torch.arange(b_sz, device=hs.device)
                        self._prefill_in_done.add(layer_i)

                        if layer_i == 0:
                            h0_dev = self._expand(self.h_in_0_hat, b_sz, hs.device)
                            hs_fp32 = hs.float().clone()
                            hs_fp32[b_idx, pos_t, :] = h0_dev
                            self._pending_in[layer_i] = (pos_t, h0_dev)
                            new_hs = hs_fp32.to(hs.dtype)
                            if use_kw:
                                new_kw = dict(kwargs)
                                new_kw["hidden_states"] = new_hs
                                return args, new_kw
                            return (new_hs, *args[1:]), kwargs
                        else:
                            self._pending_in[layer_i] = (pos_t, hs[b_idx, pos_t, :].detach().float())
                            return args, kwargs

                    return _pre

                self._handles.append(spec.layer.register_forward_pre_hook(_make_layer_pre(l_idx), with_kwargs=True))

                if self.replace_mlp:
                    def _make_layer_post_m3a(layer_i: int):
                        d_attn_vec = self.d_attn_hat[layer_i]
                        d_mlp_vec = self.d_mlp_hat[layer_i]

                        def _post(mod: nn.Module, inp: Any, out: Any) -> Any:
                            item = self._pending_in.pop(layer_i, None)
                            if item is None:
                                return out
                            pos_t, h_in_sel = item
                            base_out = out[0] if isinstance(out, tuple) else out
                            b_sz = base_out.shape[0]
                            b_idx = torch.arange(b_sz, device=base_out.device)
                            da = self._expand(d_attn_vec, b_sz, base_out.device)
                            dm = self._expand(d_mlp_vec, b_sz, base_out.device)
                            out_fp32 = base_out.float().clone()
                            out_fp32[b_idx, pos_t, :] = h_in_sel.to(out_fp32.device) + da + dm
                            new_out = out_fp32.to(base_out.dtype)
                            return (new_out, *out[1:]) if isinstance(out, tuple) else new_out

                        return _post

                    self._handles.append(spec.layer.register_forward_hook(_make_layer_post_m3a(l_idx)))
                else:
                    def _make_pre_mlp_m3b(layer_i: int):
                        d_attn_vec = self.d_attn_hat[layer_i]

                        def _pre_mlp(mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                            if not args or not isinstance(args[0], torch.Tensor) or args[0].ndim != 3:
                                return args
                            hs = args[0]
                            b_sz, seq_len, _ = hs.shape
                            if self.kv_cache_safe and seq_len == 1 and (layer_i in self._prefill_mid_done):
                                self._pending_delta.pop(layer_i, None)
                                return args
                            item = self._pending_in.pop(layer_i, None)
                            if item is None:
                                return args
                            pos_t, h_in_sel = item
                            b_idx = torch.arange(b_sz, device=hs.device)
                            hs_fp32 = hs.float().clone()
                            orig_mid = hs_fp32[b_idx, pos_t, :]
                            da = self._expand(d_attn_vec, b_sz, hs.device)
                            new_mid = h_in_sel.to(hs.device) + da
                            self._pending_delta[layer_i] = (pos_t, new_mid - orig_mid)
                            hs_fp32[b_idx, pos_t, :] = new_mid
                            self._prefill_mid_done.add(layer_i)
                            return (hs_fp32.to(hs.dtype), *args[1:])

                        return _pre_mlp

                    def _make_layer_post_m3b(layer_i: int):
                        def _post(mod: nn.Module, inp: Any, out: Any) -> Any:
                            item = self._pending_delta.pop(layer_i, None)
                            if item is None:
                                return out
                            pos_t, delta = item
                            base_out = out[0] if isinstance(out, tuple) else out
                            b_sz = base_out.shape[0]
                            b_idx = torch.arange(b_sz, device=base_out.device)
                            out_fp32 = base_out.float().clone()
                            out_fp32[b_idx, pos_t, :] = out_fp32[b_idx, pos_t, :] + delta.to(out_fp32.device)
                            new_out = out_fp32.to(base_out.dtype)
                            return (new_out, *out[1:]) if isinstance(out, tuple) else new_out

                        return _post

                    self._handles.append(pre_mod.register_forward_pre_hook(_make_pre_mlp_m3b(l_idx)))
                    self._handles.append(spec.layer.register_forward_hook(_make_layer_post_m3b(l_idx)))
        except Exception:
            self.remove()
            raise
        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()
        self._pending_in.clear()
        self._pending_delta.clear()

    def __enter__(self) -> "SublayerCascadeHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


# ---------------------------------------------------------------------------
# Stage 2 Gate: `G_PLANTED_CASCADE` Positive Control + Real Runtime Parity
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_g_planted_cascade_gate(
    *,
    l_end: int,
    seed: int,
    linalg_device: str | torch.device,
) -> dict[str, Any]:
    """Mandatory `G_PLANTED_CASCADE` positive control on synthetic Haar-rotated twins (`0..l_end`).

    Tests:
      1. Exact square Haar twin (`d_A = d_B = 32`, full model rotation across ALL layers `0..l_end`):
         - Fit per-layer `R_joint^(l)`, `R_full3^(l)`, and `R_global` on calibration prompts.
         - Assert `min_trace >= 0.9999`.
         - Run `M2a_live_mlp_cascade_tsubj`, `M2b_live_mlp_cascade_subj_span`, `M3a_sublayer_sum_Rjoint`,
           `M3a_sublayer_sum_Rfull3`, and `M3b_attn_only_cascade_tsubj` on the twin and assert exact
           logit parity (`max_abs_logit_diff < 1e-3` in fp32) against unhooked `B_twin`.
         - Assert `M2a == M2b` on 1-token subject (`< 1e-5`) and exact `0.0` off-position drift!
      2. Rectangular padded Haar twin (`d_A = 32, d_B = 40`, `pad_extra_dim = 8`): same full checks!
      3. Rectangular down-projection (`d_A = 40, d_B = 32`) lossless lift geometry check (`min_trace >= 0.9999`).
    """
    from studies.keygraft.dryrun import SyntheticCausalLM

    t0 = time.perf_counter()
    linalg_dev = resolve_linalg_device(linalg_device)
    n_layers_cas = int(l_end) + 1
    num_model_layers = max(n_layers_cas + 2, 5)
    d_A = 32
    d_pad = 8
    d_B_pad = d_A + d_pad

    tok = build_synthetic_tokenizer(add_bos=True, vocab_size=2048)
    syn_facts = make_mixed_len_synthetic_popqa_fixture(n_per_relation=14)  # 224 facts (> 6 * d_A)
    for f in syn_facts:
        tok(f.prompts["T0"])
    tok.vocab_size = max(512, tok._next_id + 16)

    model_A = SyntheticCausalLM(
        vocab_size=tok.vocab_size,
        hidden_size=d_A,
        intermediate_size=96,
        num_layers=num_model_layers,
        num_heads=4,
        seed_tag=f"g_planted_cascade_A_{seed}",
    ).float()
    model_A.eval()
    adapter_A = inspect_model(model_A, warn_on_post_norm=False)
    donor_mlps_A = {l: adapter_A.extract_dense_mlp_weights_fp32(l) for l in range(n_layers_cas)}

    cal_facts = syn_facts[:192]
    # Pick one explicit multi-token subject fact and one explicit 1-token subject fact for eval
    probe_multi = next(
        f for f in syn_facts[192:]
        if (lambda sp: sp[1] - sp[0] + 1 >= 2)(locate_subject_token_span(tok, f.prompts["T0"], f.subj, char_span=f.subject_spans["T0"]))
    )
    probe_1tok = next(
        f for f in syn_facts[192:]
        if (lambda sp: sp[1] - sp[0] + 1 == 1)(locate_subject_token_span(tok, f.prompts["T0"], f.subj, char_span=f.subject_spans["T0"]))
    )

    ext_A_cal = extract_multilayer_states_single_pass(
        model_A, tok, cal_facts, l_end, template="T0", batch_size=32, device=torch.device("cpu")
    )
    ext_A_probe = extract_multilayer_states_single_pass(
        model_A, tok, [probe_multi, probe_1tok], l_end, template="T0", batch_size=2, device=torch.device("cpu")
    )

    def _run_twin_case(label: str, pad_extra_dim: int, case_seed: int) -> dict[str, Any]:
        d_b = d_A + pad_extra_dim
        q_raw = sample_haar_orthogonal(d_out=d_b, d_in=d_A, seed=("g_planted_cascade_Q", label, case_seed))
        u, _, vh = torch.linalg.svd(q_raw.to(dtype=torch.float64), full_matrices=False)
        q_exact = (u @ vh).float()  # [d_b, d_A]

        twin_B = build_planted_rotated_twin(model_A, q_exact, pad_extra_dim=pad_extra_dim, keep_fp32=True)
        twin_B.eval()
        adapter_B = inspect_model(twin_B, warn_on_post_norm=False)

        ext_B_cal = extract_multilayer_states_single_pass(
            twin_B, tok, cal_facts, l_end, template="T0", batch_size=32, device=torch.device("cpu")
        )

        # Fit per-layer R_joint, R_full3, and R_global
        geom = compute_multilayer_geometry(
            ext_A_cal, ext_B_cal, cal_facts[:160], cal_facts[160:], l_end=l_end, linalg_device=linalg_dev
        )
        maps_l = geom["maps_by_layer"]
        R_global = geom["R_global"]

        tr_joint = [_norm_trace_fp64(maps_l[l]["R_joint"], q_exact) for l in range(n_layers_cas)]
        tr_full3 = [_norm_trace_fp64(maps_l[l]["R_full3"], q_exact) for l in range(n_layers_cas)]
        tr_global = _norm_trace_fp64(R_global, q_exact)
        min_tr_joint = float(min(tr_joint))
        min_tr_full3 = float(min(tr_full3))
        min_trace = min(min_tr_joint, min_tr_full3, tr_global)
        if min_trace < 0.9999:
            raise AssertionError(
                f"G_PLANTED_CASCADE ({label}) trace recovery failed: min_trace={min_trace:.6f} < 0.9999 "
                f"(joint={min_tr_joint:.6f}, full3={min_tr_full3:.6f}, global={tr_global:.6f})"
            )

        # Evaluate M2a, M2b, M3a_Rjoint, M3a_Rfull3, M3b on probe_multi AND M2a==M2b on probe_1tok
        p_m, sp_m = probe_multi.get_prompt_and_span("T0")
        t0_m, t1_m = locate_subject_token_span(tok, p_m, probe_multi.subj, char_span=sp_m)
        inp_m = torch.tensor([tok(p_m, add_special_tokens=True)["input_ids"]], dtype=torch.long)

        p_1, sp_1 = probe_1tok.get_prompt_and_span("T0")
        t0_1, t1_1 = locate_subject_token_span(tok, p_1, probe_1tok.subj, char_span=sp_1)
        if t0_1 != t1_1:
            raise AssertionError(f"Expected 1-token subject span for probe_1tok, got {(t0_1, t1_1)}")
        inp_1 = torch.tensor([tok(p_1, add_special_tokens=True)["input_ids"]], dtype=torch.long)

        # Base unhooked twin logits + layer l_end output for off-position checks
        cap_base: dict[str, torch.Tensor] = {}

        def _cap_base_out(m: nn.Module, i: Any, o: Any) -> None:
            hs = o[0] if isinstance(o, tuple) else o
            cap_base["h_out"] = hs.detach().float().clone()

        hb = adapter_B.get_layer(l_end).layer.register_forward_hook(_cap_base_out)
        try:
            lg_base_m = twin_B(input_ids=inp_m).logits[0, -1].float()
            h_out_base_m = cap_base["h_out"].clone()
            lg_base_1 = twin_B(input_ids=inp_1).logits[0, -1].float()
        finally:
            hb.remove()

        # Verify twin logits match model_A logits
        lg_a_m = model_A(input_ids=inp_m).logits[0, -1].float()
        twin_vs_a_diff = float((lg_base_m - lg_a_m).abs().max().item())

        map_mid_l = {l: maps_l[l]["R_joint_views"]["h_mid"] for l in range(n_layers_cas)}
        map_del_l = {l: maps_l[l]["R_joint_views"]["d_mlp"] for l in range(n_layers_cas)}

        # M2a on multi-token subject (t_subj only)
        with LiveMultiLayerMlpCascadeHook(
            adapter_B, range(n_layers_cas),
            donor_mlps_by_layer=donor_mlps_A, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
            spans=[(t1_m, t1_m)], exec_device="cpu", kv_cache_safe=False,
        ):
            lg_m2a = twin_B(input_ids=inp_m).logits[0, -1].float()
        m2a_diff = float((lg_m2a - lg_base_m).abs().max().item())

        # M2b on multi-token subject (full subject span [t0_m..t1_m])
        with LiveMultiLayerMlpCascadeHook(
            adapter_B, range(n_layers_cas),
            donor_mlps_by_layer=donor_mlps_A, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
            spans=[(t0_m, t1_m)], exec_device="cpu", kv_cache_safe=False,
        ):
            lg_m2b = twin_B(input_ids=inp_m).logits[0, -1].float()
        m2b_diff = float((lg_m2b - lg_base_m).abs().max().item())

        # M2a == M2b parity on 1-token subject
        with LiveMultiLayerMlpCascadeHook(
            adapter_B, range(n_layers_cas),
            donor_mlps_by_layer=donor_mlps_A, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
            spans=[(t1_1, t1_1)], exec_device="cpu", kv_cache_safe=False,
        ):
            lg_m2a_1 = twin_B(input_ids=inp_1).logits[0, -1].float()
        with LiveMultiLayerMlpCascadeHook(
            adapter_B, range(n_layers_cas),
            donor_mlps_by_layer=donor_mlps_A, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
            spans=[(t0_1, t1_1)], exec_device="cpu", kv_cache_safe=False,
        ):
            lg_m2b_1 = twin_B(input_ids=inp_1).logits[0, -1].float()
        m2a_eq_m2b_1tok = float((lg_m2a_1 - lg_m2b_1).abs().max().item())
        m2a_1tok_vs_base = float((lg_m2a_1 - lg_base_1).abs().max().item())

        # M3a_sublayer_sum_Rjoint, M3a_sublayer_sum_Rfull3, M3b_attn_only on probe_multi
        row_m = torch.tensor([ext_A_probe["fid_to_row"][probe_multi.fact_id]], dtype=torch.long)

        def _build_sublayer_hats(view_key: str) -> tuple[torch.Tensor, dict[int, torch.Tensor], dict[int, torch.Tensor]]:
            s0 = derive_layer_streams(ext_A_probe, 0, row_m)
            h0_hat = map_key(s0["h_in"], maps_l[0][view_key]["h_in"], mode="push")
            da_hat = {}
            dm_hat = {}
            for l in range(n_layers_cas):
                sl = derive_layer_streams(ext_A_probe, l, row_m)
                da_hat[l] = map_key(sl["d_attn"], maps_l[l][view_key]["d_attn"], mode="push")
                dm_hat[l] = map_key(sl["d_mlp"], maps_l[l][view_key]["d_mlp"], mode="push")
            return h0_hat, da_hat, dm_hat

        h0_j, da_j, dm_j = _build_sublayer_hats("R_joint_views")
        with SublayerCascadeHook(
            adapter_B, l_end, h_in_0_hat=h0_j, d_attn_hat_by_layer=da_j, d_mlp_hat_by_layer=dm_j,
            positions=[t1_m], replace_mlp=True, kv_cache_safe=False,
        ):
            lg_m3a_rj = twin_B(input_ids=inp_m).logits[0, -1].float()
        m3a_rj_diff = float((lg_m3a_rj - lg_base_m).abs().max().item())

        h0_f3, da_f3, dm_f3 = _build_sublayer_hats("R_full3_views")
        with SublayerCascadeHook(
            adapter_B, l_end, h_in_0_hat=h0_f3, d_attn_hat_by_layer=da_f3, d_mlp_hat_by_layer=dm_f3,
            positions=[t1_m], replace_mlp=True, kv_cache_safe=False,
        ):
            lg_m3a_f3 = twin_B(input_ids=inp_m).logits[0, -1].float()
        m3a_f3_diff = float((lg_m3a_f3 - lg_base_m).abs().max().item())

        with SublayerCascadeHook(
            adapter_B, l_end, h_in_0_hat=h0_f3, d_attn_hat_by_layer=da_f3, d_mlp_hat_by_layer=None,
            positions=[t1_m], replace_mlp=False, kv_cache_safe=False,
        ):
            lg_m3b = twin_B(input_ids=inp_m).logits[0, -1].float()
        m3b_diff = float((lg_m3b - lg_base_m).abs().max().item())

        # Off-position drift checks under a large random perturbation:
        #   (a) Single-layer hook at l_end: ALL positions t != t1_m must have EXACT 0.0 drift!
        #   (b) Full L0..l_end cascade on [t0_m..t1_m]: ALL pre-subject positions t < t0_m must have EXACT 0.0 drift!
        gen = torch.Generator(device="cpu").manual_seed(sha256_seed("g_planted_offpos", label, case_seed))
        pert_d = {l: torch.randn((1, d_b), dtype=torch.float32, device="cpu", generator=gen) * 3.0 for l in range(n_layers_cas)}
        cap_s: dict[str, torch.Tensor] = {}

        def _cap_s(m: nn.Module, i: Any, o: Any) -> None:
            hs = o[0] if isinstance(o, tuple) else o
            cap_s["h_out"] = hs.detach().float().clone()

        with OracleMultiLayerMlpCascadeHook(
            adapter_B, [l_end], d_mlp_hat_by_layer={l_end: pert_d[l_end]}, positions=[t1_m], kv_cache_safe=False,
        ):
            hs_h = adapter_B.get_layer(l_end).layer.register_forward_hook(_cap_s)
            try:
                _ = twin_B(input_ids=inp_m)
            finally:
                hs_h.remove()
        off_mask = torch.ones(h_out_base_m.shape[1], dtype=torch.bool)
        off_mask[t1_m] = False
        single_layer_off_pos_drift = float((cap_s["h_out"][0, off_mask] - h_out_base_m[0, off_mask]).abs().max().item())

        cap_c: dict[str, torch.Tensor] = {}

        def _cap_c(m: nn.Module, i: Any, o: Any) -> None:
            hs = o[0] if isinstance(o, tuple) else o
            cap_c["h_out"] = hs.detach().float().clone()

        # Perturb donor MLP W_down slightly to verify pre-subject tokens have exact 0.0 drift across L0..l_end
        pert_mlps = {
            l: {**donor_mlps_A[l], "W_down": donor_mlps_A[l]["W_down"] * 1.5}
            for l in range(n_layers_cas)
        }
        with LiveMultiLayerMlpCascadeHook(
            adapter_B, range(n_layers_cas),
            donor_mlps_by_layer=pert_mlps, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
            spans=[(t0_m, t1_m)], exec_device="cpu", kv_cache_safe=False,
        ):
            hc_h = adapter_B.get_layer(l_end).layer.register_forward_hook(_cap_c)
            try:
                _ = twin_B(input_ids=inp_m)
            finally:
                hc_h.remove()
        pre_subj_drift = float((cap_c["h_out"][0, :t0_m] - h_out_base_m[0, :t0_m]).abs().max().item())

        for nm, val in (
            ("M2a_live_mlp_cascade_tsubj", m2a_diff),
            ("M2b_live_mlp_cascade_subj_span", m2b_diff),
            ("M2a_1tok_vs_base", m2a_1tok_vs_base),
            ("M3a_sublayer_sum_Rjoint", m3a_rj_diff),
            ("M3a_sublayer_sum_Rfull3", m3a_f3_diff),
            ("M3b_attn_only_cascade", m3b_diff),
        ):
            if not math.isfinite(val) or val >= 1e-3:
                raise AssertionError(f"G_PLANTED_CASCADE ({label}) {nm} parity failed: max_logit_diff={val:.3e} >= 1e-3")
        if m2a_eq_m2b_1tok >= 1e-5:
            raise AssertionError(
                f"G_PLANTED_CASCADE ({label}) 1-tok M2a==M2b parity failed: diff={m2a_eq_m2b_1tok:.3e} >= 1e-5"
            )
        if single_layer_off_pos_drift > 0.0 or pre_subj_drift > 0.0:
            raise AssertionError(
                f"G_PLANTED_CASCADE ({label}) non-zero off-position drift: "
                f"single_layer={single_layer_off_pos_drift:.3e}, cascade_pre_subj={pre_subj_drift:.3e}"
            )

        return {
            "passed": True,
            "d_A": d_A,
            "d_B": d_b,
            "twin_vs_donor_max_logit_diff": twin_vs_a_diff,
            "min_trace_R_joint": min_tr_joint,
            "min_trace_R_full3": min_tr_full3,
            "trace_R_global": tr_global,
            "min_trace": min_trace,
            "M2a_live_mlp_cascade_tsubj_max_logit_diff": m2a_diff,
            "M2b_live_mlp_cascade_subj_span_max_logit_diff": m2b_diff,
            "M3a_sublayer_sum_Rjoint_max_logit_diff": m3a_rj_diff,
            "M3a_sublayer_sum_Rfull3_max_logit_diff": m3a_f3_diff,
            "M3b_attn_only_cascade_max_logit_diff": m3b_diff,
            "m2a_eq_m2b_1tok_max_logit_diff": m2a_eq_m2b_1tok,
            "single_layer_off_pos_max_drift": single_layer_off_pos_drift,
            "cascade_pre_subj_off_pos_max_drift": pre_subj_drift,
        }

    sq_res = _run_twin_case("square_dA_eq_dB", pad_extra_dim=0, case_seed=seed)
    rect_pad_res = _run_twin_case("rectangular_dB_gt_dA", pad_extra_dim=d_pad, case_seed=seed + 13)

    # Case 3: Rectangular d_B < d_A lossless lift geometry recovery check (d_A_big=40 -> d_B_small=32)
    q_down_raw = sample_haar_orthogonal(d_out=d_A, d_in=d_B_pad, seed=("g_planted_cascade_down", seed))
    u_d, _, vh_d = torch.linalg.svd(q_down_raw.to(dtype=torch.float64), full_matrices=False)
    q_down = (u_d @ vh_d).float()  # [d_B_small=32, d_A_big=40], Q Q^T = I_32
    ext_lift_A = {
        "l_end": l_end,
        "n_layers": n_layers_cas,
        "d_model": d_B_pad,
        "fid_to_row": ext_A_cal["fid_to_row"],
        "h_in_0": (ext_A_cal["h_in_0"].double() @ q_down.double()).float(),
        "h_mid": torch.matmul(ext_A_cal["h_mid"].double(), q_down.double()).float(),
        "h_out": torch.matmul(ext_A_cal["h_out"].double(), q_down.double()).float(),
    }
    geom_down = compute_multilayer_geometry(
        ext_lift_A, ext_A_cal, cal_facts[:160], cal_facts[160:], l_end=l_end, linalg_device=linalg_dev
    )
    tr_down_j = [_norm_trace_fp64(geom_down["maps_by_layer"][l]["R_joint"], q_down) for l in range(n_layers_cas)]
    tr_down_f3 = [_norm_trace_fp64(geom_down["maps_by_layer"][l]["R_full3"], q_down) for l in range(n_layers_cas)]
    min_tr_down = float(min(min(tr_down_j), min(tr_down_f3)))
    if min_tr_down < 0.9999:
        raise AssertionError(f"G_PLANTED_CASCADE rectangular d_B<d_A trace failed: {min_tr_down:.6f} < 0.9999")

    return {
        "all_passed": True,
        "l_end": int(l_end),
        "n_cascade_layers": n_layers_cas,
        "square_twin": sq_res,
        "rectangular_padded_twin": rect_pad_res,
        "rectangular_down_geometry": {
            "passed": True,
            "d_A": d_B_pad,
            "d_B": d_A,
            "min_trace_R_joint": float(min(tr_down_j)),
            "min_trace_R_full3": float(min(tr_down_f3)),
            "min_trace": min_tr_down,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


@torch.no_grad()
def verify_cascade_hooks_runtime(
    model: nn.Module,
    tokenizer: Any,
    facts: Sequence[FactRecord],
    l_end: int,
    device: torch.device,
) -> dict[str, Any]:
    """Runtime identity, off-position drift, 1-tok parity, and KV-cache check on the REAL Recipient B."""
    t0 = time.perf_counter()
    adapter = inspect_model(model, warn_on_post_norm=False)
    n_layers = int(l_end) + 1
    model_dtype = next(model.parameters()).dtype
    is_fp32 = model_dtype == torch.float32
    d_B = int(adapter.d_model)

    # Pick a multi-token subject fact if available (fallback to facts[0]) and a 1-token subject fact if available
    probe_fact = facts[0]
    probe_1tok: FactRecord | None = None
    for f in facts:
        p, sp = f.get_prompt_and_span("T0")
        a, b = locate_subject_token_span(tokenizer, p, f.subj, char_span=sp)
        if b > a and probe_fact is facts[0]:
            probe_fact = f
        if b == a and probe_1tok is None:
            probe_1tok = f
        if (probe_fact is not facts[0]) and (probe_1tok is not None):
            break

    prompt, span = probe_fact.get_prompt_and_span("T0")
    t_start, t_end = locate_subject_token_span(tokenizer, prompt, probe_fact.subj, char_span=span)
    p_subj = t_end
    ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
    inp = torch.tensor([ids], dtype=torch.long, device=device)

    # Capture base logits and all 0..l_end states at p_subj + full h_out^(l_end)
    ext_self = extract_multilayer_states_single_pass(
        model, tokenizer, [probe_fact], l_end, template="T0", batch_size=1, device=device
    )
    cap_base: dict[str, torch.Tensor] = {}

    def _cap_base(m: nn.Module, i: Any, o: Any) -> None:
        hs = o[0] if isinstance(o, tuple) else o
        cap_base["h_out"] = hs.detach().float().cpu()

    hb = adapter.get_layer(l_end).layer.register_forward_hook(_cap_base)
    try:
        out_base = model(input_ids=inp)
        base_logits = (out_base.logits if hasattr(out_base, "logits") else out_base[0])[0, -1].float()
    finally:
        hb.remove()
    h_out_base_full = cap_base["h_out"]

    h0_self = ext_self["h_in_0"]
    da_self = {l: derive_layer_streams(ext_self, l)["d_attn"] for l in range(n_layers)}
    dm_self = {l: derive_layer_streams(ext_self, l)["d_mlp"] for l in range(n_layers)}

    # 1. Exact identity checks (Oracle MLP cascade, SublayerSum M3a, AttnOnly M3b)
    with OracleMultiLayerMlpCascadeHook(
        adapter, range(n_layers), d_mlp_hat_by_layer=dm_self, positions=[p_subj], kv_cache_safe=False,
    ):
        o = model(input_ids=inp)
        lg = (o.logits if hasattr(o, "logits") else o[0])[0, -1].float()
    exact_oracle_diff = float((lg - base_logits).abs().max().item())

    with SublayerCascadeHook(
        adapter, l_end, h_in_0_hat=h0_self, d_attn_hat_by_layer=da_self, d_mlp_hat_by_layer=dm_self,
        positions=[p_subj], replace_mlp=True, kv_cache_safe=False,
    ):
        o = model(input_ids=inp)
        lg = (o.logits if hasattr(o, "logits") else o[0])[0, -1].float()
    exact_m3a_diff = float((lg - base_logits).abs().max().item())

    with SublayerCascadeHook(
        adapter, l_end, h_in_0_hat=h0_self, d_attn_hat_by_layer=da_self, d_mlp_hat_by_layer=None,
        positions=[p_subj], replace_mlp=False, kv_cache_safe=False,
    ):
        o = model(input_ids=inp)
        lg = (o.logits if hasattr(o, "logits") else o[0])[0, -1].float()
    exact_m3b_diff = float((lg - base_logits).abs().max().item())

    exact_tol = 1e-4 if is_fp32 else 1e-2
    for nm, val in (
        ("exact_oracle_mlp_ident", exact_oracle_diff),
        ("exact_sublayer_sum_ident", exact_m3a_diff),
        ("exact_attn_only_ident", exact_m3b_diff),
    ):
        if not math.isfinite(val) or val >= exact_tol:
            raise AssertionError(
                f"Real Recipient B {nm} parity failed (dtype={model_dtype}): {val:.3e} >= {exact_tol:.3e}"
            )

    # 2. LiveMultiLayerMlpCascadeHook self-weight parity (Recipient's own L0..l_end MLPs, R=I, mu=0, s=1)
    self_mlps = {
        l: {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in adapter.extract_dense_mlp_weights_fp32(l).items()}
        for l in range(n_layers)
    }
    eye_pm = ProcrustesMap(
        R=torch.eye(d_B, dtype=torch.float32),
        mu_A=torch.zeros(d_B, dtype=torch.float32),
        mu_B=torch.zeros(d_B, dtype=torch.float32),
        s_pk=1.0,
        s_pull=1.0,
        s_push=1.0,
        d_A=d_B,
        d_B=d_B,
        n_train=1,
        rank=d_B,
        kind="identity",
    )
    eye_map_l = {l: eye_pm for l in range(n_layers)}
    exec_dev = _select_donor_mlp_exec_device(self_mlps, device)

    with LiveMultiLayerMlpCascadeHook(
        adapter, range(n_layers),
        donor_mlps_by_layer=self_mlps, map_mid_by_layer=eye_map_l, map_dmlp_by_layer=eye_map_l,
        spans=[(p_subj, p_subj)], exec_device=exec_dev, kv_cache_safe=False,
    ):
        o = model(input_ids=inp)
        lg_live_ts = (o.logits if hasattr(o, "logits") else o[0])[0, -1].float()
    live_ts_max = float((lg_live_ts - base_logits).abs().max().item())
    live_ts_mean = float((lg_live_ts - base_logits).abs().mean().item())
    live_ts_top1 = int(torch.argmax(lg_live_ts).item()) == int(torch.argmax(base_logits).item())

    with LiveMultiLayerMlpCascadeHook(
        adapter, range(n_layers),
        donor_mlps_by_layer=self_mlps, map_mid_by_layer=eye_map_l, map_dmlp_by_layer=eye_map_l,
        spans=[(t_start, t_end)], exec_device=exec_dev, kv_cache_safe=False,
    ):
        o = model(input_ids=inp)
        lg_live_sp = (o.logits if hasattr(o, "logits") else o[0])[0, -1].float()
    live_sp_max = float((lg_live_sp - base_logits).abs().max().item())
    live_sp_mean = float((lg_live_sp - base_logits).abs().mean().item())
    live_sp_top1 = int(torch.argmax(lg_live_sp).item()) == int(torch.argmax(base_logits).item())

    # Depth-scaled bf16 tolerance (per HARNESS.md): fp32 stays strict < 1e-4 max logit diff;
    # bf16 checks mean abs logit diff + top1 match + depth-scaled max logit bound (immune to 152K-vocab bf16 ULP).
    live_tol = 1e-4 if is_fp32 else max(5e-2, 5e-3 * n_layers)
    live_max_tol = 1e-4 if is_fp32 else max(0.25, 0.05 * n_layers)
    if is_fp32:
        live_ok = (live_ts_max < live_tol) and (live_sp_max < live_tol)
    else:
        live_ok = (
            live_ts_mean < live_tol
            and live_sp_mean < live_tol
            and live_ts_max < live_max_tol
            and live_sp_max < live_max_tol
            and live_ts_top1
            and live_sp_top1
        )
    if not live_ok:
        raise AssertionError(
            f"Real Recipient B LiveMultiLayerMlpCascadeHook self-weight parity failed (dtype={model_dtype}): "
            f"tsubj(max={live_ts_max:.3e}, mean={live_ts_mean:.3e}, top1={live_ts_top1}), "
            f"span(max={live_sp_max:.3e}, mean={live_sp_mean:.3e}, top1={live_sp_top1}), "
            f"mean_tol={live_tol:.3e}, max_tol={live_max_tol:.3e}"
        )

    # 3. 1-token subject M2a == M2b exact parity check on real model
    m2a_eq_m2b_1tok: float | None = None
    if probe_1tok is not None:
        p1, sp1 = probe_1tok.get_prompt_and_span("T0")
        a1, b1 = locate_subject_token_span(tokenizer, p1, probe_1tok.subj, char_span=sp1)
        if a1 != b1:
            raise AssertionError(f"Expected 1-token span for probe_1tok, got {(a1, b1)}")
        inp1 = torch.tensor([tokenizer(p1, add_special_tokens=True)["input_ids"]], dtype=torch.long, device=device)
        with LiveMultiLayerMlpCascadeHook(
            adapter, range(n_layers),
            donor_mlps_by_layer=self_mlps, map_mid_by_layer=eye_map_l, map_dmlp_by_layer=eye_map_l,
            spans=[(b1, b1)], exec_device=exec_dev, kv_cache_safe=False,
        ):
            o_a = model(input_ids=inp1)
            lg_a = (o_a.logits if hasattr(o_a, "logits") else o_a[0])[0, -1].float()
        with LiveMultiLayerMlpCascadeHook(
            adapter, range(n_layers),
            donor_mlps_by_layer=self_mlps, map_mid_by_layer=eye_map_l, map_dmlp_by_layer=eye_map_l,
            spans=[(a1, b1)], exec_device=exec_dev, kv_cache_safe=False,
        ):
            o_b = model(input_ids=inp1)
            lg_b = (o_b.logits if hasattr(o_b, "logits") else o_b[0])[0, -1].float()
        m2a_eq_m2b_1tok = float((lg_a - lg_b).abs().max().item())
        if m2a_eq_m2b_1tok > 1e-6:
            raise AssertionError(f"1-tok M2a == M2b parity failed on real Recipient B: {m2a_eq_m2b_1tok:.3e}")

    # 4. Liveness + exact 0.0 off-position drift checks
    gen = torch.Generator(device="cpu").manual_seed(sha256_seed("exp6_runtime_probe", l_end))
    delta_probe = torch.randn((1, d_B), dtype=torch.float32, device="cpu", generator=gen) * 2.0
    cap_s: dict[str, torch.Tensor] = {}

    def _cap_s(m: nn.Module, i: Any, o: Any) -> None:
        hs = o[0] if isinstance(o, tuple) else o
        cap_s["h_out"] = hs.detach().float().cpu()

    with OracleMultiLayerMlpCascadeHook(
        adapter, [l_end], d_mlp_hat_by_layer={l_end: dm_self[l_end] + delta_probe}, positions=[p_subj], kv_cache_safe=False,
    ):
        hs_h = adapter.get_layer(l_end).layer.register_forward_hook(_cap_s)
        try:
            o_pr = model(input_ids=inp)
            lg_pr = (o_pr.logits if hasattr(o_pr, "logits") else o_pr[0])[0, -1].float()
        finally:
            hs_h.remove()
    live_diff = float((lg_pr - base_logits).abs().max().item())
    if live_diff <= 1e-4:
        raise AssertionError(f"Runtime cascade hook liveness check failed: diff={live_diff:.3e}")

    off_mask = torch.ones(h_out_base_full.shape[1], dtype=torch.bool)
    off_mask[p_subj] = False
    single_off_drift = float((cap_s["h_out"][0, off_mask] - h_out_base_full[0, off_mask]).abs().max().item())
    if single_off_drift > 0.0:
        raise AssertionError(f"Non-zero single-layer off-position drift on real Recipient B: {single_off_drift:.3e}")

    # Also verify LiveMultiLayerMlpCascadeHook leaves BOTH t < t_start AND t > t_end bit-for-bit untouched
    cap_live_off: dict[str, torch.Tensor] = {}

    def _cap_live_off(m: nn.Module, i: Any, o: Any) -> None:
        hs = o[0] if isinstance(o, tuple) else o
        cap_live_off["h_out"] = hs.detach().float().cpu()

    live_pert_mlp = {
        l_end: {
            k: (v * 1.5 if k == "W_down" and isinstance(v, torch.Tensor) else v)
            for k, v in self_mlps[l_end].items()
        }
    }
    with LiveMultiLayerMlpCascadeHook(
        adapter,
        [l_end],
        donor_mlps_by_layer=live_pert_mlp,
        map_mid_by_layer={l_end: eye_map_l[l_end]},
        map_dmlp_by_layer={l_end: eye_map_l[l_end]},
        spans=[(t_start, t_end)],
        exec_device=exec_dev,
        kv_cache_safe=False,
    ):
        hl_h = adapter.get_layer(l_end).layer.register_forward_hook(_cap_live_off)
        try:
            _ = model(input_ids=inp)
        finally:
            hl_h.remove()
    live_off_mask = torch.ones(h_out_base_full.shape[1], dtype=torch.bool)
    live_off_mask[t_start : t_end + 1] = False
    live_off_drift = float((cap_live_off["h_out"][0, live_off_mask] - h_out_base_full[0, live_off_mask]).abs().max().item())
    if live_off_drift > 0.0:
        raise AssertionError(
            f"Non-zero LiveMultiLayerMlpCascadeHook off-span drift (incl. t > t_end): {live_off_drift:.3e}"
        )

    # Full L0..l_end cascade pre-subject off-position drift check (exact 0.0 for all t < t_start)
    cap_pre: dict[str, torch.Tensor] = {}

    def _cap_pre(m: nn.Module, i: Any, o: Any) -> None:
        hs = o[0] if isinstance(o, tuple) else o
        cap_pre["h_out"] = hs.detach().float().cpu()

    pert_dm = {l: dm_self[l] + delta_probe for l in range(n_layers)}
    with OracleMultiLayerMlpCascadeHook(
        adapter, range(n_layers), d_mlp_hat_by_layer=pert_dm, positions=[p_subj], kv_cache_safe=False,
    ):
        hp_h = adapter.get_layer(l_end).layer.register_forward_hook(_cap_pre)
        try:
            _ = model(input_ids=inp)
        finally:
            hp_h.remove()
    pre_subj_drift = float((cap_pre["h_out"][0, :t_start] - h_out_base_full[0, :t_start]).abs().max().item())
    if pre_subj_drift > 0.0:
        raise AssertionError(f"Non-zero pre-subject drift across L0..l_end cascade: {pre_subj_drift:.3e}")

    # 5. KV-cache decode parity test across L0..l_end cascade
    kv_verified = False
    kv_step2_diff: float | None = None
    if _model_supports_use_cache(model):
        with OracleMultiLayerMlpCascadeHook(
            adapter, range(n_layers), d_mlp_hat_by_layer=pert_dm, positions=[p_subj], kv_cache_safe=True,
        ):
            o1 = model(input_ids=inp, use_cache=True)
            past = getattr(o1, "past_key_values", None)
            if past is not None:
                l1 = (o1.logits if hasattr(o1, "logits") else o1[0])[0, -1].float()
                t1 = int(torch.argmax(l1).item())
                o2 = model(
                    input_ids=torch.tensor([[t1]], dtype=torch.long, device=device),
                    past_key_values=past,
                    use_cache=True,
                )
                l2_kv = (o2.logits if hasattr(o2, "logits") else o2[0])[0, -1].float()
        if past is not None:
            inp2 = torch.tensor([ids + [t1]], dtype=torch.long, device=device)
            with OracleMultiLayerMlpCascadeHook(
                adapter, range(n_layers), d_mlp_hat_by_layer=pert_dm, positions=[p_subj], kv_cache_safe=False,
            ):
                o2_full = model(input_ids=inp2, use_cache=False)
                l2_full = (o2_full.logits if hasattr(o2_full, "logits") else o2_full[0])[0, -1].float()
            kv_step2_diff = float((l2_kv - l2_full).abs().max().item())
            kv_tol = 1e-3 if is_fp32 else 0.15
            kv_verified = (kv_step2_diff < kv_tol) and (
                int(torch.argmax(l2_kv).item()) == int(torch.argmax(l2_full).item())
            )

    del self_mlps
    gc.collect()

    return {
        "passed": True,
        "model_dtype": str(model_dtype),
        "l_end": int(l_end),
        "n_cascade_layers": n_layers,
        "exact_oracle_mlp_ident_max_logit_diff": exact_oracle_diff,
        "exact_sublayer_sum_ident_max_logit_diff": exact_m3a_diff,
        "exact_attn_only_ident_max_logit_diff": exact_m3b_diff,
        "live_self_weight_tsubj_max_logit_diff": live_ts_max,
        "live_self_weight_tsubj_mean_logit_diff": live_ts_mean,
        "live_self_weight_tsubj_top1_match": bool(live_ts_top1),
        "live_self_weight_span_max_logit_diff": live_sp_max,
        "live_self_weight_span_mean_logit_diff": live_sp_mean,
        "live_self_weight_span_top1_match": bool(live_sp_top1),
        "live_self_weight_tol": float(live_tol),
        "live_self_weight_max_tol": float(live_max_tol),
        "m2a_eq_m2b_1tok_max_logit_diff": m2a_eq_m2b_1tok,
        "liveness_max_logit_diff": live_diff,
        "single_layer_off_pos_max_drift": single_off_drift,
        "cascade_pre_subj_off_pos_max_drift": pre_subj_drift,
        "kv_cache_decode_verified": bool(kv_verified),
        "kv_cache_step2_logit_diff": kv_step2_diff,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Stage 3: 9-Arm Multi-Layer Causal Eval + `H_KG7` Viability
# ---------------------------------------------------------------------------


def _build_wrong_subject_same_rel_map(
    facts: Sequence[FactRecord], seed: int = 0
) -> tuple[dict[str, int | None], set[str], dict[str, Any]]:
    """Map each fact_id -> row index of a DIFFERENT same-relation subject (never cross-relation)."""
    by_rel: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(facts):
        by_rel[f.relation].append(i)

    mapping: dict[str, int | None] = {}
    valid_fids: set[str] = set()
    excluded_singleton_rels: set[str] = set()
    n_conflict_free = 0
    n_same_rel = 0
    for rel, idxs in by_rel.items():
        ordered = sorted(
            idxs,
            key=lambda idx: hashlib.sha256(f"exp6_wrong_subj|{seed}|{rel}|{facts[idx].fact_id}".encode("utf-8")).hexdigest(),
        )
        m = len(ordered)
        for pos, i in enumerate(ordered):
            host = facts[i]
            host_norm = normalize_text_nfkc(host.subj)
            chosen: int | None = None
            conflict_free = False
            for off in range(1, m):
                j = ordered[(pos + off) % m]
                cand = facts[j]
                if cand.subj_id == host.subj_id or normalize_text_nfkc(cand.subj) == host_norm:
                    continue
                if not are_answers_conflicting(host.possible_answers, cand.possible_answers):
                    chosen = j
                    conflict_free = True
                    break
            if chosen is None:
                for off in range(1, m):
                    j = ordered[(pos + off) % m]
                    cand = facts[j]
                    if cand.subj_id != host.subj_id and normalize_text_nfkc(cand.subj) != host_norm:
                        chosen = j
                        break
            if chosen is not None:
                n_same_rel += 1
                if conflict_free:
                    n_conflict_free += 1
                mapping[host.fact_id] = chosen
                valid_fids.add(host.fact_id)
            else:
                mapping[host.fact_id] = None
                excluded_singleton_rels.add(rel)

    return mapping, valid_fids, {
        "n_total": len(facts),
        "n_same_rel": n_same_rel,
        "n_conflict_free_same_rel": n_conflict_free,
        "n_excluded_singleton_rel": len(facts) - n_same_rel,
        "excluded_singleton_relations": sorted(excluded_singleton_rels),
    }


@torch.no_grad()
def _eval_arm_batched(
    model: nn.Module,
    tok_A: Any,
    tok_B: Any,
    facts: Sequence[FactRecord],
    *,
    template: str,
    arm_name: str,
    hook_factory: Any | None,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    use_kv_cache: bool,
    return_step0_log_probs: bool = False,
) -> tuple[list[dict[str, Any]], torch.Tensor | None]:
    """Evaluate one causal arm across all facts on `template` with equal-length batching in fp32."""
    n = len(facts)
    prompts: list[str] = []
    p_ids_list: list[list[int]] = []
    a_ids_list: list[list[int]] = []
    subj_pos_list: list[int] = []
    subj_span_B_list: list[tuple[int, int]] = []
    subj_len_A_list: list[int] = []
    subj_len_B_list: list[int] = []

    by_plen: dict[int, list[int]] = defaultdict(list)
    by_plen_alen: dict[tuple[int, int], list[int]] = defaultdict(list)

    for i, f in enumerate(facts):
        p, span = f.get_prompt_and_span(template)
        p_ids, a_ids = compute_teacher_forced_answer_ids(tok_B, p, f.obj)
        s0_b, s1_b = locate_subject_token_span(tok_B, p, f.subj, char_span=span)
        s0_a, s1_a = locate_subject_token_span(tok_A, p, f.subj, char_span=span)
        prompts.append(p)
        p_ids_list.append(p_ids)
        a_ids_list.append(a_ids)
        subj_pos_list.append(s1_b)
        subj_span_B_list.append((s0_b, s1_b))
        subj_len_A_list.append(int(s1_a - s0_a + 1))
        subj_len_B_list.append(int(s1_b - s0_b + 1))
        by_plen[len(p_ids)].append(i)
        by_plen_alen[(len(p_ids), len(a_ids))].append(i)

    first_ids = [0] * n
    gen_id_lists: list[list[int]] = [[] for _ in range(n)]
    logp_sum_arr = np.empty(n, dtype=np.float64)
    logp_norm_arr = np.empty(n, dtype=np.float64)
    step0_lp_buf: torch.Tensor | None = None

    supports_use_cache = _model_supports_use_cache(model)
    was_training = model.training
    model.eval()
    try:
        for _, idxs in by_plen.items():
            for start in range(0, len(idxs), batch_size):
                chunk = idxs[start : start + batch_size]
                inp = torch.tensor([p_ids_list[i] for i in chunk], dtype=torch.long, device=device)
                pos_chunk = [subj_pos_list[i] for i in chunk]
                span_chunk = [subj_span_B_list[i] for i in chunk]
                hook = hook_factory(chunk, pos_chunk, span_chunk) if hook_factory is not None else None

                if use_kv_cache:
                    if hook is not None:
                        hook.attach()
                    try:
                        out0 = model(input_ids=inp, use_cache=True)
                        past = out0.past_key_values
                        raw0 = out0.logits if hasattr(out0, "logits") else out0[0]
                        first_logits = raw0[:, -1, :].float()
                        lp0 = F.log_softmax(first_logits, dim=-1)
                        if return_step0_log_probs:
                            if step0_lp_buf is None:
                                step0_lp_buf = torch.empty((n, lp0.shape[-1]), dtype=torch.float32)
                            step0_lp_buf[torch.tensor(chunk, dtype=torch.long)] = lp0.detach().cpu()
                        next_tok = torch.argmax(first_logits, dim=-1)
                        gen_cols = [next_tok]
                        for bi, orig_i in enumerate(chunk):
                            first_ids[orig_i] = int(next_tok[bi].item())
                            if len(a_ids_list[orig_i]) == 1:
                                v = float(lp0[bi, a_ids_list[orig_i][0]].item())
                                logp_sum_arr[orig_i] = v
                                logp_norm_arr[orig_i] = v
                        for _ in range(max_new_tokens - 1):
                            out_s = model(
                                input_ids=next_tok.unsqueeze(-1),
                                past_key_values=past,
                                use_cache=True,
                            )
                            past = out_s.past_key_values
                            raw_s = out_s.logits if hasattr(out_s, "logits") else out_s[0]
                            next_tok = torch.argmax(raw_s[:, -1, :].float(), dim=-1)
                            gen_cols.append(next_tok)
                    finally:
                        if hook is not None:
                            hook.remove()
                else:
                    cur = inp
                    gen_cols = []
                    for step in range(max_new_tokens):
                        if hook is not None:
                            hook.attach()
                        try:
                            out_s = _forward_no_cache(model, cur, supports_use_cache)
                        finally:
                            if hook is not None:
                                hook.remove()
                        raw_s = out_s.logits if hasattr(out_s, "logits") else out_s[0]
                        step_logits = raw_s[:, -1, :].float()
                        next_tok = torch.argmax(step_logits, dim=-1)
                        if step == 0:
                            lp0 = F.log_softmax(step_logits, dim=-1)
                            if return_step0_log_probs:
                                if step0_lp_buf is None:
                                    step0_lp_buf = torch.empty((n, lp0.shape[-1]), dtype=torch.float32)
                                step0_lp_buf[torch.tensor(chunk, dtype=torch.long)] = lp0.detach().cpu()
                            for bi, orig_i in enumerate(chunk):
                                first_ids[orig_i] = int(next_tok[bi].item())
                                if len(a_ids_list[orig_i]) == 1:
                                    v = float(lp0[bi, a_ids_list[orig_i][0]].item())
                                    logp_sum_arr[orig_i] = v
                                    logp_norm_arr[orig_i] = v
                        gen_cols.append(next_tok)
                        cur = torch.cat([cur, next_tok.unsqueeze(-1)], dim=-1)

                gen_mat = torch.stack(gen_cols, dim=1).cpu().tolist()
                for bi, orig_i in enumerate(chunk):
                    gen_id_lists[orig_i] = [int(t) for t in gen_mat[bi]]

        # Teacher-forced logp for multi-token answers
        for (p_len, a_len), idxs in by_plen_alen.items():
            if a_len <= 1:
                continue
            for start in range(0, len(idxs), batch_size):
                chunk = idxs[start : start + batch_size]
                seqs = [p_ids_list[i] + a_ids_list[i] for i in chunk]
                inp = torch.tensor(seqs, dtype=torch.long, device=device)
                pos_chunk = [subj_pos_list[i] for i in chunk]
                span_chunk = [subj_span_B_list[i] for i in chunk]
                hook = hook_factory(chunk, pos_chunk, span_chunk) if hook_factory is not None else None
                if hook is not None:
                    hook.attach()
                try:
                    out_tf = _forward_no_cache(model, inp, supports_use_cache)
                finally:
                    if hook is not None:
                        hook.remove()
                raw_tf = out_tf.logits if hasattr(out_tf, "logits") else out_tf[0]
                pred_logits = raw_tf[:, p_len - 1 : p_len + a_len - 1, :].float()
                lp = F.log_softmax(pred_logits, dim=-1)
                tgt = inp[:, p_len : p_len + a_len]
                tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(dim=-1).cpu().tolist()
                for bi, orig_i in enumerate(chunk):
                    s_val = float(tok_lp[bi])
                    logp_sum_arr[orig_i] = s_val
                    logp_norm_arr[orig_i] = s_val / float(a_len)
    finally:
        if was_training:
            model.train()

    rows: list[dict[str, Any]] = []
    for i, f in enumerate(facts):
        gen_text = (
            tok_B.decode(gen_id_lists[i], skip_special_tokens=True)
            if hasattr(tok_B, "decode")
            else " ".join(map(str, gen_id_lists[i]))
        )
        acc_top1 = grade_top1_match(tok_B, first_ids[i], prompts[i], f.possible_answers)
        grades = grade_all_clean_modes(gen_text, f.obj, f.possible_answers)
        la_tok = subj_len_A_list[i]
        lb_tok = subj_len_B_list[i]
        rows.append(
            {
                "template": template,
                "arm": arm_name,
                "fact_id": f.fact_id,
                "relation": f.relation,
                "relation_type": f.relation_type,
                "spectral_class": _spectral_class(f.relation),
                "ans_seen_in_fit": bool(f.ans_seen_in_fit),
                "cluster": normalize_text_nfkc(f.obj),
                "subject": f.subj,
                "gold_obj": f.obj,
                "possible_answers": list(f.possible_answers),
                "clean_answers_no_bcd": filter_clean_answers(f.obj, f.possible_answers, mode="clean_no_bcd"),
                "prompt": prompts[i],
                "subj_len_A": la_tok,
                "subj_len_B": lb_tok,
                "subj_span_B": [int(subj_span_B_list[i][0]), int(subj_span_B_list[i][1])],
                "exact_1tok_both": bool(la_tok == 1 and lb_tok == 1),
                "generated_text": gen_text,
                "top1_token_id": int(first_ids[i]),
                "n_target_tokens": len(a_ids_list[i]),
                "logp_sum": float(logp_sum_arr[i]),
                "logp_norm": float(logp_norm_arr[i]),
                "acc_top1": int(acc_top1),
                "raw": int(grades["raw"]),
                "clean_no_cd": int(grades["clean_no_cd"]),
                "clean_no_bcd": int(grades["clean_no_bcd"]),
                "obj_only": int(grades["obj_only"]),
            }
        )
    return rows, step0_lp_buf


def _stratum_predicates(high_purity_ids: set[str]) -> list[tuple[str, Any]]:
    return [
        ("overall", lambda r: True),
        ("S1", lambda r: r["spectral_class"] == "S1"),
        ("S2", lambda r: r["spectral_class"] == "S2"),
        ("subj_1tok", lambda r: int(r["subj_len_B"]) == 1),
        ("subj_multitok", lambda r: int(r["subj_len_B"]) >= 2),
        ("exact_1tok_both", lambda r: bool(r["exact_1tok_both"])),
        ("ans_unseen_in_fit", lambda r: not bool(r["ans_seen_in_fit"])),
        ("high_purity_rank_gt_5", lambda r: r["fact_id"] in high_purity_ids),
    ]


def _safe_cluster_bootstrap(
    x: np.ndarray,
    y: np.ndarray | None,
    clusters: Sequence[str],
    strata_raw: Sequence[str],
    *,
    n_boot: int,
    seed: Any,
) -> dict[str, Any]:
    if x.size < 4 or len(set(clusters)) < 2:
        pt = float((x - y).mean()) if y is not None else float(x.mean())
        return {"point": pt, "ci_low": None, "ci_high": None, "se": None, "p_value": None}
    by_s: dict[str, set[str]] = defaultdict(set)
    for sk, ck in zip(strata_raw, clusters):
        by_s[sk].add(ck)
    use_strata = strata_raw if (len(by_s) >= 1 and all(len(cs) >= 2 for cs in by_s.values())) else None
    ci = paired_bootstrap_ci(
        x, y, clusters=clusters, strata=use_strata, n_boot=n_boot, seed=seed
    )
    return {
        "point": float(ci["point"]),
        "ci_low": float(ci["ci_low"]) if ci.get("ci_low") is not None else None,
        "ci_high": float(ci["ci_high"]) if ci.get("ci_high") is not None else None,
        "se": float(ci["se"]) if ci.get("se") is not None else None,
        "p_value": float(ci["p_value"]) if ci.get("p_value") is not None else None,
    }


def _summarize_causal_arm(
    rows: Sequence[dict[str, Any]],
    high_purity_ids: set[str],
    *,
    n_boot: int,
    seed: int,
    tag: str,
) -> dict[str, Any]:
    def _agg(sub: Sequence[dict[str, Any]], s_name: str) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        bcd_arr = np.asarray([r["clean_no_bcd"] for r in sub], dtype=np.float64)
        dlp_arr = np.asarray([r["dlogp"] for r in sub], dtype=np.float64)
        clusters = [r["cluster"] for r in sub]
        strata_raw = [r["relation"] for r in sub]
        ci_bcd = _safe_cluster_bootstrap(
            bcd_arr, None, clusters, strata_raw, n_boot=n_boot, seed=(tag, s_name, "clean_no_bcd", seed)
        )
        out: dict[str, Any] = {
            "n": len(sub),
            "acc_top1": float(np.mean([r["acc_top1"] for r in sub])),
            "n_hits_clean_no_bcd": int(sum(r["clean_no_bcd"] for r in sub)),
            "mean_logp_norm": float(np.mean([r["logp_norm"] for r in sub])),
            "mean_dlogp": float(dlp_arr.mean()),
            "median_dlogp": float(np.median(dlp_arr)),
            "ci_low_clean_no_bcd": ci_bcd["ci_low"],
            "ci_high_clean_no_bcd": ci_bcd["ci_high"],
            "se_clean_no_bcd": ci_bcd["se"],
        }
        for cm in CLEAN_MODES:
            out[cm] = float(np.mean([r[cm] for r in sub]))
        return out

    return {
        sname: _agg([r for r in rows if pred(r)], sname)
        for sname, pred in _stratum_predicates(high_purity_ids)
    }


def _paired_contrast_report(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    *,
    high_purity_ids: set[str],
    tag: str,
    n_boot: int,
    seed: int,
    allowed_fact_ids: set[str] | None = None,
) -> dict[str, Any]:
    b_by_fid = {r["fact_id"]: r for r in rows_b}
    paired_a: list[dict[str, Any]] = []
    paired_b: list[dict[str, Any]] = []
    for ra in rows_a:
        fid = ra["fact_id"]
        if allowed_fact_ids is not None and fid not in allowed_fact_ids:
            continue
        if fid in b_by_fid:
            paired_a.append(ra)
            paired_b.append(b_by_fid[fid])

    def _sub(pred: Any, sub_tag: str) -> dict[str, Any]:
        idxs = [i for i, r in enumerate(paired_a) if pred(r)]
        if not idxs:
            return {"n": 0, "available": False}
        clusters = [paired_a[i]["cluster"] for i in idxs]
        strata_raw = [paired_a[i]["relation"] for i in idxs]
        res: dict[str, Any] = {"n": len(idxs), "available": True}
        for cm in CLEAN_MODES:
            va = np.asarray([paired_a[i][cm] for i in idxs], dtype=np.int64)
            vb = np.asarray([paired_b[i][cm] for i in idxs], dtype=np.int64)
            mc = mcnemar_exact(va, vb)
            ci = _safe_cluster_bootstrap(
                va.astype(np.float64),
                vb.astype(np.float64),
                clusters,
                strata_raw,
                n_boot=n_boot,
                seed=(tag, sub_tag, cm, seed),
            )
            res[cm] = {
                "acc_a": float(va.mean()),
                "acc_b": float(vb.mean()),
                "diff": float(ci["point"]),
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
                "se": ci["se"],
                "boot_p": ci["p_value"],
                "mcnemar_n10": int(mc["n10"]),
                "mcnemar_n01": int(mc["n01"]),
                "mcnemar_p": float(mc["p_value"]),
            }
        la = np.asarray([paired_a[i]["logp_norm"] for i in idxs], dtype=np.float64)
        lb = np.asarray([paired_b[i]["logp_norm"] for i in idxs], dtype=np.float64)
        ci_lp = _safe_cluster_bootstrap(
            la, lb, clusters, strata_raw, n_boot=n_boot, seed=(tag, sub_tag, "dlogp", seed)
        )
        res["dlogp"] = {
            "mean_a": float(la.mean()),
            "mean_b": float(lb.mean()),
            "diff": float(ci_lp["point"]),
            "ci_low": ci_lp["ci_low"],
            "ci_high": ci_lp["ci_high"],
            "se": ci_lp["se"],
            "boot_p": ci_lp["p_value"],
        }
        return res

    return {sname: _sub(pred, sname) for sname, pred in _stratum_predicates(high_purity_ids)}


@torch.no_grad()
def run_exp6_causal_suite(
    *,
    recip_model: nn.Module,
    tok_A: Any,
    tok_B: Any,
    absent_facts: Sequence[FactRecord],
    high_purity_ids: set[str],
    donor_ext_t0: Mapping[str, Any],
    donor_ext_t1: Mapping[str, Any],
    donor_mlps: Mapping[int, Mapping[str, Any]],
    maps_by_layer: Mapping[int, Mapping[str, Any]],
    l_end: int,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    donor_exec_device: torch.device,
    use_kv_cache: bool,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Run all 9 multi-layer cascade arms on `TEST_TRULY_ABSENT` (`T0` & `T1`)."""
    t0 = time.perf_counter()
    adapter_B = inspect_model(recip_model, warn_on_post_norm=False)
    n_layers = int(l_end) + 1
    all_layers = list(range(n_layers))

    map_mid_j = {l: maps_by_layer[l]["R_joint_views"]["h_mid"] for l in all_layers}
    map_del_j = {l: maps_by_layer[l]["R_joint_views"]["d_mlp"] for l in all_layers}

    wrong_map, valid_wrong_fids, wrong_meta = _build_wrong_subject_same_rel_map(absent_facts, seed=seed)
    valid_wrong_rows = [i for i, f in enumerate(absent_facts) if f.fact_id in valid_wrong_fids]
    valid_wrong_facts = [absent_facts[i] for i in valid_wrong_rows]
    valid_wrong_src_idx = torch.tensor(
        [int(wrong_map[f.fact_id]) for f in valid_wrong_facts], dtype=torch.long  # type: ignore[arg-type]
    )

    # Pre-compute per-template projected vectors for oracle / sublayer / K4 arms in fp32 on CPU
    donor_ext_by_tmpl = {"T0": donor_ext_t0, "T1": donor_ext_t1}
    proj_by_tmpl: dict[str, dict[str, Any]] = {}
    for tmpl in ("T0", "T1"):
        d_ext = donor_ext_by_tmpl[tmpl]
        r_idx = _row_indices_for_facts(d_ext, absent_facts)
        s0 = derive_layer_streams(d_ext, 0, r_idx)
        h0_full3 = map_key(s0["h_in"], maps_by_layer[0]["R_full3_views"]["h_in"], mode="push")
        da_full3: dict[int, torch.Tensor] = {}
        dm_full3: dict[int, torch.Tensor] = {}
        dm_rjoint: dict[int, torch.Tensor] = {}
        dm_rjoint_wrong: dict[int, torch.Tensor] = {}
        for l in all_layers:
            sl = derive_layer_streams(d_ext, l, r_idx)
            da_full3[l] = map_key(sl["d_attn"], maps_by_layer[l]["R_full3_views"]["d_attn"], mode="push")
            dm_full3[l] = map_key(sl["d_mlp"], maps_by_layer[l]["R_full3_views"]["d_mlp"], mode="push")
            dm_j = map_key(sl["d_mlp"], map_del_j[l], mode="push")
            dm_rjoint[l] = dm_j
            dm_rjoint_wrong[l] = dm_j.index_select(0, valid_wrong_src_idx)
        s_end = derive_layer_streams(d_ext, l_end, r_idx)
        hout_k4 = map_key(s_end["h_out"], maps_by_layer[l_end]["dedicated"]["h_out"], mode="push")
        proj_by_tmpl[tmpl] = {
            "h0_full3": h0_full3,
            "da_full3": da_full3,
            "dm_full3": dm_full3,
            "dm_rjoint": dm_rjoint,
            "dm_rjoint_wrong": dm_rjoint_wrong,
            "hout_k4": hout_k4,
        }

    def _make_factory(tmpl: str, arm_name: str):
        pr = proj_by_tmpl[tmpl]
        if arm_name == "base":
            return None
        if arm_name == "M1_single_last_Rjoint":
            return lambda idxs, pos, spans: LiveMultiLayerMlpCascadeHook(
                adapter_B,
                [l_end],
                donor_mlps_by_layer=donor_mlps,
                map_mid_by_layer=map_mid_j,
                map_dmlp_by_layer=map_del_j,
                spans=[(p, p) for p in pos],
                exec_device=donor_exec_device,
                kv_cache_safe=use_kv_cache,
            )
        if arm_name == "M2a_live_mlp_cascade_tsubj":
            return lambda idxs, pos, spans: LiveMultiLayerMlpCascadeHook(
                adapter_B,
                all_layers,
                donor_mlps_by_layer=donor_mlps,
                map_mid_by_layer=map_mid_j,
                map_dmlp_by_layer=map_del_j,
                spans=[(p, p) for p in pos],
                exec_device=donor_exec_device,
                kv_cache_safe=use_kv_cache,
            )
        if arm_name == "M2b_live_mlp_cascade_subj_span":
            return lambda idxs, pos, spans: LiveMultiLayerMlpCascadeHook(
                adapter_B,
                all_layers,
                donor_mlps_by_layer=donor_mlps,
                map_mid_by_layer=map_mid_j,
                map_dmlp_by_layer=map_del_j,
                spans=spans,
                exec_device=donor_exec_device,
                kv_cache_safe=use_kv_cache,
            )
        if arm_name == "M2c_oracle_mlp_cascade_tsubj":
            return lambda idxs, pos, spans: OracleMultiLayerMlpCascadeHook(
                adapter_B,
                all_layers,
                d_mlp_hat_by_layer={l: pr["dm_rjoint"][l][idxs] for l in all_layers},
                positions=pos,
                kv_cache_safe=use_kv_cache,
            )
        if arm_name == "M2d_wrong_subj_same_rel_mlp_cascade":
            return lambda idxs, pos, spans: OracleMultiLayerMlpCascadeHook(
                adapter_B,
                all_layers,
                d_mlp_hat_by_layer={l: pr["dm_rjoint_wrong"][l][idxs] for l in all_layers},
                positions=pos,
                kv_cache_safe=use_kv_cache,
            )
        if arm_name == "M3a_sublayer_sum_Rfull3":
            return lambda idxs, pos, spans: SublayerCascadeHook(
                adapter_B,
                l_end,
                h_in_0_hat=pr["h0_full3"][idxs],
                d_attn_hat_by_layer={l: pr["da_full3"][l][idxs] for l in all_layers},
                d_mlp_hat_by_layer={l: pr["dm_full3"][l][idxs] for l in all_layers},
                positions=pos,
                replace_mlp=True,
                kv_cache_safe=use_kv_cache,
            )
        if arm_name == "M3b_attn_only_cascade_tsubj":
            return lambda idxs, pos, spans: SublayerCascadeHook(
                adapter_B,
                l_end,
                h_in_0_hat=pr["h0_full3"][idxs],
                d_attn_hat_by_layer={l: pr["da_full3"][l][idxs] for l in all_layers},
                d_mlp_hat_by_layer=None,
                positions=pos,
                replace_mlp=False,
                kv_cache_safe=use_kv_cache,
            )
        if arm_name == "K4_hout_swap":
            return lambda idxs, pos, spans: ResidualKeySwapHook(
                adapter_B,
                l_end,
                pr["hout_k4"][idxs],
                positions=pos,
                site="layer_output",
                kv_cache_safe=use_kv_cache,
            )
        raise ValueError(f"Unknown arm_name: {arm_name}")

    alias_profiles = [fact_alias_profile(f.obj, f.possible_answers) for f in absent_facts]
    n_abs = len(absent_facts)
    fid_to_abs_idx = {f.fact_id: i for i, f in enumerate(absent_facts)}
    npz_causal: dict[str, np.ndarray] = {
        "fact_ids": np.asarray([f.fact_id for f in absent_facts], dtype=str),
        "relations": np.asarray([f.relation for f in absent_facts], dtype=str),
        "spectral_class": np.asarray([_spectral_class(f.relation) for f in absent_facts], dtype=str),
        "ans_seen_in_fit": np.asarray([int(f.ans_seen_in_fit) for f in absent_facts], dtype=np.int8),
        "high_purity_rank_gt_5": np.asarray([int(f.fact_id in high_purity_ids) for f in absent_facts], dtype=np.int8),
        "valid_same_rel_wrong_subj": np.asarray([int(f.fact_id in valid_wrong_fids) for f in absent_facts], dtype=np.int8),
        "has_cd": np.asarray([int(p["has_cd"]) for p in alias_profiles], dtype=np.int8),
        "has_bcd": np.asarray([int(p["has_bcd"]) for p in alias_profiles], dtype=np.int8),
    }

    contrasts_spec = (
        ("M1_minus_base", "M1_single_last_Rjoint", "base", False),
        ("M2a_minus_base", "M2a_live_mlp_cascade_tsubj", "base", False),
        ("M2b_minus_base", "M2b_live_mlp_cascade_subj_span", "base", False),
        ("M2a_minus_M1", "M2a_live_mlp_cascade_tsubj", "M1_single_last_Rjoint", False),
        ("M2b_minus_M2a", "M2b_live_mlp_cascade_subj_span", "M2a_live_mlp_cascade_tsubj", False),
        ("M2c_minus_M2d", "M2c_oracle_mlp_cascade_tsubj", "M2d_wrong_subj_same_rel_mlp_cascade", True),
        ("M2c_minus_M2a", "M2c_oracle_mlp_cascade_tsubj", "M2a_live_mlp_cascade_tsubj", False),
        ("M3a_minus_M2c", "M3a_sublayer_sum_Rfull3", "M2c_oracle_mlp_cascade_tsubj", False),
        ("M3a_minus_M3b", "M3a_sublayer_sum_Rfull3", "M3b_attn_only_cascade_tsubj", False),
        ("M3b_minus_base", "M3b_attn_only_cascade_tsubj", "base", False),
        ("M2c_minus_M3b", "M2c_oracle_mlp_cascade_tsubj", "M3b_attn_only_cascade_tsubj", False),
        ("K4_minus_M3a", "K4_hout_swap", "M3a_sublayer_sum_Rfull3", False),
        ("K4_minus_M2a", "K4_hout_swap", "M2a_live_mlp_cascade_tsubj", False),
        ("K4_minus_M2b", "K4_hout_swap", "M2b_live_mlp_cascade_subj_span", False),
        ("K4_minus_M2c", "K4_hout_swap", "M2c_oracle_mlp_cascade_tsubj", False),
    )

    all_samples: list[dict[str, Any]] = []
    by_template_summary: dict[str, Any] = {}
    base_zero_hits: dict[str, int] = {}
    m2a_eq_m2b_audit: dict[str, Any] = {}
    bpe_counts: dict[str, int] = {}
    is_fp32_model = next(recip_model.parameters()).dtype == torch.float32

    for tmpl in ("T0", "T1"):
        arm_rows: dict[str, list[dict[str, Any]]] = {}
        for arm_name in CAUSAL_ARM_ORDER:
            eval_facts = valid_wrong_facts if arm_name == "M2d_wrong_subj_same_rel_mlp_cascade" else absent_facts
            rows, _ = _eval_arm_batched(
                recip_model,
                tok_A,
                tok_B,
                eval_facts,
                template=tmpl,
                arm_name=arm_name,
                hook_factory=_make_factory(tmpl, arm_name),
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                device=device,
                use_kv_cache=use_kv_cache,
                return_step0_log_probs=False,
            )
            arm_rows[arm_name] = rows

        # Record subject token lengths & base hits for this template
        base_rows = arm_rows["base"]
        npz_causal[f"{tmpl}_subj_len_A"] = np.asarray([r["subj_len_A"] for r in base_rows], dtype=np.int16)
        npz_causal[f"{tmpl}_subj_len_B"] = np.asarray([r["subj_len_B"] for r in base_rows], dtype=np.int16)
        bpe_counts[f"n_subj_1tok_{tmpl}"] = sum(1 for r in base_rows if int(r["subj_len_B"]) == 1)
        bpe_counts[f"n_subj_multitok_{tmpl}"] = sum(1 for r in base_rows if int(r["subj_len_B"]) >= 2)
        bpe_counts[f"n_exact_1tok_both_{tmpl}"] = sum(1 for r in base_rows if bool(r["exact_1tok_both"]))
        base_zero_hits[f"{tmpl}_raw_hits"] = sum(int(r["raw"]) for r in base_rows)
        base_zero_hits[f"{tmpl}_clean_no_bcd_hits"] = sum(int(r["clean_no_bcd"]) for r in base_rows)

        # Verify M2a == M2b parity on all 1-token subjects in Recipient B
        m2a_by_fid = {r["fact_id"]: r for r in arm_rows["M2a_live_mlp_cascade_tsubj"]}
        m2b_by_fid = {r["fact_id"]: r for r in arm_rows["M2b_live_mlp_cascade_subj_span"]}
        lp_diffs_1tok: list[float] = []
        txt_matches_1tok: list[bool] = []
        for r in base_rows:
            if int(r["subj_len_B"]) == 1:
                ra = m2a_by_fid[r["fact_id"]]
                rb = m2b_by_fid[r["fact_id"]]
                lp_diffs_1tok.append(abs(float(ra["logp_norm"]) - float(rb["logp_norm"])))
                txt_matches_1tok.append(ra["generated_text"] == rb["generated_text"])
        if lp_diffs_1tok:
            max_lp_1tok = float(max(lp_diffs_1tok))
            mean_lp_1tok = float(np.mean(lp_diffs_1tok))
            txt_rate_1tok = float(np.mean(txt_matches_1tok))
            n_cascade_layers = int(l_end) + 1
            tol_1tok = 1e-4 if is_fp32_model else max(0.10, 0.025 * n_cascade_layers)
            mean_tol_1tok = 1e-4 if is_fp32_model else 0.05
            if max_lp_1tok >= tol_1tok or mean_lp_1tok >= mean_tol_1tok:
                raise AssertionError(
                    f"1-token M2a == M2b parity audit failed on {tmpl}: "
                    f"max_logp_diff={max_lp_1tok:.3e} (tol={tol_1tok:.3e}), "
                    f"mean_logp_diff={mean_lp_1tok:.3e} (tol={mean_tol_1tok:.3e})"
                )
            m2a_eq_m2b_audit[tmpl] = {
                "n_1tok": len(lp_diffs_1tok),
                "max_abs_logp_diff": max_lp_1tok,
                "mean_abs_logp_diff": mean_lp_1tok,
                "exact_text_match_rate": txt_rate_1tok,
                "passed": True,
            }
        else:
            m2a_eq_m2b_audit[tmpl] = {
                "n_1tok": 0,
                "max_abs_logp_diff": None,
                "exact_text_match_rate": None,
                "passed": True,
            }

        base_lp_by_fid = {r["fact_id"]: r["logp_norm"] for r in base_rows}
        arms_summ: dict[str, Any] = {}
        for arm_name in CAUSAL_ARM_ORDER:
            rows = arm_rows[arm_name]
            lp_norm_arr = np.full(n_abs, np.nan, dtype=np.float32)
            lp_sum_arr = np.full(n_abs, np.nan, dtype=np.float32)
            dlp_arr = np.full(n_abs, np.nan, dtype=np.float32)
            top1_arr = np.full(n_abs, -1, dtype=np.int8)
            cm_arrs = {cm: np.full(n_abs, -1, dtype=np.int8) for cm in CLEAN_MODES}

            for r in rows:
                r["dlogp"] = float(r["logp_norm"] - base_lp_by_fid[r["fact_id"]])
                all_samples.append(r)
                gi = fid_to_abs_idx[r["fact_id"]]
                lp_norm_arr[gi] = float(r["logp_norm"])
                lp_sum_arr[gi] = float(r["logp_sum"])
                dlp_arr[gi] = float(r["dlogp"])
                top1_arr[gi] = int(r["acc_top1"])
                for cm in CLEAN_MODES:
                    cm_arrs[cm][gi] = int(r[cm])

            arms_summ[arm_name] = _summarize_causal_arm(
                rows, high_purity_ids, n_boot=n_boot, seed=seed, tag=f"{tmpl}_{arm_name}"
            )
            npz_causal[f"{tmpl}_{arm_name}_logp_norm"] = lp_norm_arr
            npz_causal[f"{tmpl}_{arm_name}_logp_sum"] = lp_sum_arr
            npz_causal[f"{tmpl}_{arm_name}_dlogp"] = dlp_arr
            npz_causal[f"{tmpl}_{arm_name}_acc_top1"] = top1_arr
            for cm in CLEAN_MODES:
                npz_causal[f"{tmpl}_{arm_name}_{cm}"] = cm_arrs[cm]

        contrasts_out: dict[str, Any] = {}
        for cname, a_name, b_name, restrict_wrong in contrasts_spec:
            contrasts_out[cname] = _paired_contrast_report(
                arm_rows[a_name],
                arm_rows[b_name],
                high_purity_ids=high_purity_ids,
                tag=f"{tmpl}_{cname}",
                n_boot=n_boot,
                seed=seed,
                allowed_fact_ids=valid_wrong_fids if restrict_wrong else None,
            )

        by_template_summary[tmpl] = {
            "arms": arms_summ,
            "contrasts": contrasts_out,
        }

    causal_summary = {
        "skipped": False,
        "n_absent": n_abs,
        "n_S1": sum(1 for f in absent_facts if _spectral_class(f.relation) == "S1"),
        "n_S2": sum(1 for f in absent_facts if _spectral_class(f.relation) == "S2"),
        **bpe_counts,
        "n_high_purity_rank_gt_5": sum(1 for f in absent_facts if f.fact_id in high_purity_ids),
        "n_has_bcd_aliases": sum(1 for p in alias_profiles if p["has_bcd"]),
        "base_zero_hits_verified": base_zero_hits,
        "m2a_eq_m2b_on_1tok_audit": m2a_eq_m2b_audit,
        "wrong_subject_pairing": wrong_meta,
        "max_new_tokens": int(max_new_tokens),
        "use_kv_cache": bool(use_kv_cache),
        "by_template": by_template_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return causal_summary, npz_causal, all_samples


@torch.no_grad()
def run_viability_h_kg7(
    *,
    recip_model: nn.Module,
    tok_A: Any,
    tok_B: Any,
    known_facts: Sequence[FactRecord],
    donor_mlps: Mapping[int, Mapping[str, Any]],
    maps_by_layer: Mapping[int, Mapping[str, Any]],
    l_end: int,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    donor_exec_device: torch.device,
    use_kv_cache: bool,
    synthetic_fallback: bool,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate `H_KG7` viability (`Ret_known` & `KL_known` at `t_ans`) on `TEST_BOTH_KNOWN` (`T0`)."""
    t0 = time.perf_counter()
    n_k = len(known_facts)
    if n_k == 0:
        return {
            "applicable": False,
            "reason": "no_known_facts",
            "synthetic_fallback": bool(synthetic_fallback),
            "n_known": 0,
            "arms": {},
            "elapsed_sec": 0.0,
        }, {}

    adapter_B = inspect_model(recip_model, warn_on_post_norm=False)
    all_layers = list(range(int(l_end) + 1))
    map_mid_j = {l: maps_by_layer[l]["R_joint_views"]["h_mid"] for l in all_layers}
    map_del_j = {l: maps_by_layer[l]["R_joint_views"]["d_mlp"] for l in all_layers}

    def _make_viab_factory(arm_name: str):
        if arm_name == "base":
            return None
        if arm_name == "M2a_live_mlp_cascade_tsubj":
            return lambda idxs, pos, spans: LiveMultiLayerMlpCascadeHook(
                adapter_B,
                all_layers,
                donor_mlps_by_layer=donor_mlps,
                map_mid_by_layer=map_mid_j,
                map_dmlp_by_layer=map_del_j,
                spans=[(p, p) for p in pos],
                exec_device=donor_exec_device,
                kv_cache_safe=use_kv_cache,
            )
        if arm_name == "M2b_live_mlp_cascade_subj_span":
            return lambda idxs, pos, spans: LiveMultiLayerMlpCascadeHook(
                adapter_B,
                all_layers,
                donor_mlps_by_layer=donor_mlps,
                map_mid_by_layer=map_mid_j,
                map_dmlp_by_layer=map_del_j,
                spans=spans,
                exec_device=donor_exec_device,
                kv_cache_safe=use_kv_cache,
            )
        raise ValueError(f"Unknown viability arm: {arm_name}")

    rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    lp_by_arm: dict[str, torch.Tensor] = {}
    for arm_name in VIABILITY_ARM_ORDER:
        rows, step0_lp = _eval_arm_batched(
            recip_model,
            tok_A,
            tok_B,
            known_facts,
            template="T0",
            arm_name=arm_name,
            hook_factory=_make_viab_factory(arm_name),
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=device,
            use_kv_cache=use_kv_cache,
            return_step0_log_probs=True,
        )
        assert step0_lp is not None
        rows_by_arm[arm_name] = rows
        lp_by_arm[arm_name] = step0_lp  # [n_k, V] fp32 log_softmax

    base_rows = rows_by_arm["base"]
    base_lp = lp_by_arm["base"].to(torch.float64)
    base_probs = torch.exp(base_lp)
    base_bcd = np.asarray([r["clean_no_bcd"] for r in base_rows], dtype=np.int8)
    base_top1_ids = np.asarray([r["top1_token_id"] for r in base_rows], dtype=np.int64)
    base_logp_norm = np.asarray([r["logp_norm"] for r in base_rows], dtype=np.float64)
    subj_len_b = np.asarray([r["subj_len_B"] for r in base_rows], dtype=np.int16)

    npz_viab: dict[str, np.ndarray] = {
        "viab_fact_ids": np.asarray([f.fact_id for f in known_facts], dtype=str),
        "viab_subj_len_B": subj_len_b,
    }
    arms_out: dict[str, Any] = {}

    for arm_name in VIABILITY_ARM_ORDER:
        rows = rows_by_arm[arm_name]
        arm_lp = lp_by_arm[arm_name].to(torch.float64)
        # Forward KL(p_base || p_arm) in fp64 (zero numerical cancellation, >= 0)
        kl_vec = (base_probs * (base_lp - arm_lp)).sum(dim=-1).clamp_min(0.0).numpy()
        if arm_name == "base":
            kl_vec = np.zeros_like(kl_vec)

        arm_bcd = np.asarray([r["clean_no_bcd"] for r in rows], dtype=np.int8)
        arm_top1_ids = np.asarray([r["top1_token_id"] for r in rows], dtype=np.int64)
        arm_dlogp = np.asarray([r["logp_norm"] for r in rows], dtype=np.float64) - base_logp_norm

        npz_viab[f"viab_{arm_name}_clean_no_bcd"] = arm_bcd
        npz_viab[f"viab_{arm_name}_kl_known"] = kl_vec.astype(np.float32)
        npz_viab[f"viab_{arm_name}_dlogp"] = arm_dlogp.astype(np.float32)

        def _agg_v(mask: np.ndarray) -> dict[str, Any]:
            m_n = int(mask.sum())
            if m_n == 0:
                return {"n": 0}
            sub_rows = [rows[i] for i in range(n_k) if mask[i]]
            b_acc = float(base_bcd[mask].mean())
            a_acc = float(arm_bcd[mask].mean())
            b_hit_mask = mask & (base_bcd == 1)
            cond_ret = float(arm_bcd[b_hit_mask].mean()) if int(b_hit_mask.sum()) > 0 else None
            ratio_ret = float(a_acc / b_acc) if b_acc > 0.0 else None
            kls = kl_vec[mask]
            return {
                "n": m_n,
                "raw": float(np.mean([r["raw"] for r in sub_rows])),
                "clean_no_cd": float(np.mean([r["clean_no_cd"] for r in sub_rows])),
                "clean_no_bcd": a_acc,
                "obj_only": float(np.mean([r["obj_only"] for r in sub_rows])),
                "acc_top1": float(np.mean([r["acc_top1"] for r in sub_rows])),
                "n_hits_clean_no_bcd": int(arm_bcd[mask].sum()),
                "ret_known_ratio_clean_no_bcd": ratio_ret,
                "ret_known_cond_clean_no_bcd": cond_ret,
                "kl_known_mean": float(kls.mean()),
                "kl_known_median": float(np.median(kls)),
                "kl_known_p90": float(np.quantile(kls, 0.90)),
                "kl_known_max": float(kls.max()),
                "mean_dlogp": float(arm_dlogp[mask].mean()),
                "top1_agree_with_base": float((arm_top1_ids[mask] == base_top1_ids[mask]).mean()),
            }

        arms_out[arm_name] = {
            "overall": _agg_v(np.ones(n_k, dtype=bool)),
            "subj_1tok": _agg_v(subj_len_b == 1),
            "subj_multitok": _agg_v(subj_len_b >= 2),
        }

    return {
        "applicable": True,
        "synthetic_fallback": bool(synthetic_fallback),
        "n_known": n_k,
        "n_subj_1tok": int((subj_len_b == 1).sum()),
        "n_subj_multitok": int((subj_len_b >= 2).sum()),
        "arms": arms_out,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }, npz_viab


# ---------------------------------------------------------------------------
# CLI & Main Orchestrator
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_v4_exp6_cascade",
        description="KEYGRAFT v4 EXP-6 (E3_RJOINT_CASCADE): Multi-layer per-layer R_joint^(l) prefix cascade.",
    )
    p.add_argument("--donor", default="NousResearch/Meta-Llama-3.1-8B", help="Donor HF model ID")
    p.add_argument("--recipient", default="Qwen/Qwen2.5-7B", help="Recipient HF model ID")
    p.add_argument("--l-end", type=int, default=8, help="Final cascade layer l_end (exact bijection 0..l_end)")
    p.add_argument("--n-fit", type=int, default=5000, help="Stratified POOL_FIT size (default 5000)")
    p.add_argument("--n-test", type=int, default=1000, help="Stratified POOL_TEST size (default 1000)")
    p.add_argument("--n-absent", type=int, default=150, help="Stratified TEST_TRULY_ABSENT size (default 150)")
    p.add_argument("--n-known-viability", type=int, default=100, help="TEST_BOTH_KNOWN size for H_KG7 viability (default 100)")
    p.add_argument(
        "--phase0-dir",
        default=None,
        help="Optional Wave-1 Phase 0 dir (facts_filtered.jsonl + phase0_per_fact.npz) to reuse exact splits",
    )
    p.add_argument("--batch-size", type=int, default=16, help="Batch size for extraction & eval (default 16)")
    p.add_argument("--max-new-tokens", type=int, default=12, help="Greedy decode length (default 12)")
    p.add_argument("--device", default="auto", help="Model device ('auto', 'cuda', 'cpu')")
    p.add_argument("--linalg-device", default="auto", help="fp64 SVD device ('auto', 'cuda', 'cpu')")
    p.add_argument("--dryrun-synthetic", action="store_true", help="Run fast synthetic verification end-to-end")
    p.add_argument(
        "--dryrun-dtype",
        "--dtype",
        dest="dryrun_dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help="Weight dtype for --dryrun-synthetic models ('float32' or 'bfloat16'; alias: --dtype)",
    )
    p.add_argument("--resume", action="store_true", help="Resume from atomic stage checkpoints if present")
    p.add_argument("--out-dir", default="results/keygraft/v4_exp6_cascade", help="Output directory")
    p.add_argument("--seed", type=int, default=0, help="Deterministic seed (default 0)")
    p.add_argument("--n-boot", type=int, default=2000, help="Cluster bootstrap draws (2000 real, 50 synthetic)")
    p.add_argument("--hf-dtype", default="bfloat16", help="HF weight dtype on GPU (default bfloat16)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    configure_blas_threads(8)
    args = build_parser().parse_args(argv)
    t_global = time.perf_counter()

    device = torch.device("cpu") if (args.dryrun_synthetic and args.device == "auto") else resolve_device(args.device)
    linalg_dev = resolve_linalg_device(
        "cpu" if (args.dryrun_synthetic and args.linalg_device == "auto") else args.linalg_device
    )
    syn_dtype = torch.bfloat16 if str(args.dryrun_dtype) == "bfloat16" else torch.float32

    l_end = 2 if (args.dryrun_synthetic and int(args.l_end) == 8) else int(args.l_end)
    if l_end < 0:
        raise ValueError(f"--l-end must be >= 0, got {l_end}")
    n_cascade_layers = l_end + 1
    syn_num_layers = max(6, n_cascade_layers + 2)

    n_boot = min(int(args.n_boot), 50) if args.dryrun_synthetic else int(args.n_boot)
    max_new_tokens = min(int(args.max_new_tokens), 6) if args.dryrun_synthetic else int(args.max_new_tokens)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    stage_donor_path = out_dir / "stage_donor.pt"

    print(
        f"[v4_exp6_cascade] mode={'DRYRUN-SYNTHETIC' if args.dryrun_synthetic else 'HF-GPU'} | "
        f"donor={args.donor} -> recipient={args.recipient} | L0..L{l_end} ({n_cascade_layers} layers) | "
        f"device={device} | linalg_dev={linalg_dev} | "
        f"dtype={args.dryrun_dtype if args.dryrun_synthetic else args.hf_dtype} | "
        f"resume={args.resume} | out_dir={out_dir}"
    )

    elapsed_by_stage: dict[str, float] = {}

    # ------------------------------------------------------------------
    # 0. Load Both Tokenizers + Wave-1 Filtered PopQA Splits
    # ------------------------------------------------------------------
    if args.dryrun_synthetic:
        from studies.keygraft.dryrun import SyntheticCausalLM

        tok_A = build_synthetic_tokenizer(add_bos=True, vocab_size=8192)
        tok_B = build_synthetic_tokenizer(add_bos=False, vocab_size=8192)
        data_pack = load_popqa_filtered_exp6(tok_A, tok_B, dryrun_synthetic=True)
        v_A = max(256, tok_A._next_id + 16)
        v_B = max(256, tok_B._next_id + 16)
        tok_A.vocab_size = v_A
        tok_B.vocab_size = v_B
    else:
        tok_A = load_hf_tokenizer(args.donor)
        tok_B = load_hf_tokenizer(args.recipient)
        p0_path = Path(args.phase0_dir) if args.phase0_dir is not None else None
        data_pack = load_popqa_filtered_exp6(tok_A, tok_B, phase0_dir=p0_path, dryrun_synthetic=False)

    all_facts: list[FactRecord] = data_pack["facts"]
    fact_by_id: dict[str, FactRecord] = {f.fact_id: f for f in all_facts}
    pool_fit_all = [f for f in all_facts if f.split == "POOL_FIT"]
    pool_test_all = [f for f in all_facts if f.split == "POOL_TEST"]

    n_fit_eff = min(int(args.n_fit), len(pool_fit_all))
    n_test_eff = min(int(args.n_test), len(pool_test_all))
    fit_facts = _stratified_shuffle_cap(pool_fit_all, n_fit_eff, f"exp6_fit_{args.seed}")
    test_facts = _stratified_shuffle_cap(pool_test_all, n_test_eff, f"exp6_test_{args.seed}")
    fit_fids_set = {f.fact_id for f in fit_facts}
    test_fids_set = {f.fact_id for f in test_facts}

    pre_absent_ids: list[str] | None = data_pack["pre_screened_absent_ids"]
    pre_bk_ids: list[str] | None = data_pack["pre_screened_both_known_ids"]
    high_purity_ids: set[str] = set(data_pack["high_purity_ids"])

    if args.dryrun_synthetic:
        absent_candidates_for_donor = _stratified_shuffle_cap(
            pool_test_all, min(int(args.n_absent), 36), f"exp6_abs_{args.seed}"
        )
        high_purity_ids = {f.fact_id for i, f in enumerate(absent_candidates_for_donor) if i % 2 == 0}
        absent_screening_mode = "synthetic_pool_test_cap"
    elif pre_absent_ids is not None:
        p0_abs = [fact_by_id[fid] for fid in pre_absent_ids if fid in fact_by_id]
        absent_candidates_for_donor = _stratified_shuffle_cap(
            p0_abs, min(int(args.n_absent), len(p0_abs)), f"exp6_abs_{args.seed}"
        )
        absent_screening_mode = "phase0_wave1_exact"
    else:
        absent_candidates_for_donor = []
        absent_screening_mode = "auto_t0_t1_screen"

    facts_manifest_sha256 = hashlib.sha256(
        "\n".join(
            f"{f.fact_id}|{f.split}|{sorted(f.prompts.items())}" for f in all_facts
        ).encode("utf-8")
    ).hexdigest()

    donor_ckpt_sig = {
        "donor": str(args.donor),
        "recipient": str(args.recipient),
        "l_end": int(l_end),
        "n_fit": n_fit_eff,
        "n_test": n_test_eff,
        "n_absent_req": int(args.n_absent),
        "absent_screening_mode": absent_screening_mode,
        "phase0_dir": str(args.phase0_dir) if args.phase0_dir is not None else None,
        "hf_dtype": str(args.hf_dtype),
        "dataset_manifest_sha256": facts_manifest_sha256,
        "dryrun_synthetic": bool(args.dryrun_synthetic),
        "dryrun_dtype": str(args.dryrun_dtype),
        "seed": int(args.seed),
    }

    # ------------------------------------------------------------------
    # 1. STAGE 1: Donor A ONLY -> Extract L0..l_end + MLPs -> stage_donor.pt -> Free VRAM
    # ------------------------------------------------------------------
    t_s1 = time.perf_counter()
    resumed_donor = False
    donor_ckpt: dict[str, Any] | None = None
    if args.resume and stage_donor_path.is_file():
        loaded = load_torch(stage_donor_path, map_location="cpu")
        if isinstance(loaded, dict) and loaded.get("signature") == donor_ckpt_sig:
            donor_ckpt = loaded
            resumed_donor = True
            print(f"[Stage 1 | Resume] Loaded matching donor checkpoint from {stage_donor_path}")
        else:
            print(f"[Stage 1 | Resume] Checkpoint signature mismatch at {stage_donor_path}; recomputing Stage 1.")

    if donor_ckpt is None:
        print(f"[Stage 1] Loading Donor A ({args.donor})...")
        if args.dryrun_synthetic:
            donor_model: nn.Module = SyntheticCausalLM(
                vocab_size=tok_A.vocab_size,
                hidden_size=48,
                intermediate_size=128,
                num_layers=syn_num_layers,
                num_heads=4,
                seed_tag=f"exp6_donor_{args.seed}",
            ).to(device=device, dtype=syn_dtype)
        else:
            donor_model = _load_hf_causal_lm(args.donor, device=device, dtype_str=args.hf_dtype)

        donor_adapter = inspect_model(donor_model, warn_on_post_norm=True)
        if n_cascade_layers > donor_adapter.n_layers:
            raise ValueError(f"Donor {args.donor} has {donor_adapter.n_layers} layers < l_end+1={n_cascade_layers}")
        donor_mlps: dict[int, dict[str, Any]] = {}
        for l_idx in range(n_cascade_layers):
            donor_mlps[l_idx] = {
                k: (v.cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in donor_adapter.extract_dense_mlp_weights_fp32(l_idx).items()
            }

        donor_known_t0_t1_fids: list[str] = []
        donor_known_t0_fids: list[str] = []
        if absent_screening_mode == "auto_t0_t1_screen":
            print(f"[Stage 1] Auto-screening Donor recall on POOL_TEST (n={len(pool_test_all)}) T0 -> T1...")
            d_t0 = screen_model_recall_batched(
                donor_model, tok_A, pool_test_all, template="T0",
                max_new_tokens=max_new_tokens, batch_size=max(args.batch_size, 32), device=device,
            )
            d_t0_facts = [f for f in pool_test_all if d_t0.get(f.fact_id, {}).get("clean_no_bcd", False)]
            donor_known_t0_fids = [f.fact_id for f in d_t0_facts]
            d_t1 = screen_model_recall_batched(
                donor_model, tok_A, d_t0_facts, template="T1",
                max_new_tokens=max_new_tokens, batch_size=max(args.batch_size, 32), device=device,
            )
            donor_known_t0_t1_facts = [f for f in d_t0_facts if d_t1.get(f.fact_id, {}).get("clean_no_bcd", False)]
            donor_known_t0_t1_fids = [f.fact_id for f in donor_known_t0_t1_facts]
            absent_candidates_for_donor = donor_known_t0_t1_facts
            print(
                f"[Stage 1] Donor Clean -[B+C+D] recall: T0={len(d_t0_facts)}/{len(pool_test_all)}, "
                f"T0&T1={len(donor_known_t0_t1_facts)}"
            )

        union_t0_fids = sorted(fit_fids_set | test_fids_set | {f.fact_id for f in absent_candidates_for_donor})
        union_t0_facts = [fact_by_id[fid] for fid in union_t0_fids]
        print(
            f"[Stage 1] Extracting Donor L0..L{l_end} T0 states (n={len(union_t0_facts)}) "
            f"& T1 absent states (n={len(absent_candidates_for_donor)})..."
        )
        donor_ext_t0 = extract_multilayer_states_single_pass(
            donor_model, tok_A, union_t0_facts, l_end, template="T0", batch_size=args.batch_size, device=device,
        )
        donor_ext_t1 = extract_multilayer_states_single_pass(
            donor_model, tok_A, absent_candidates_for_donor, l_end, template="T1", batch_size=args.batch_size, device=device,
        )
        donor_meta = {
            "donor": str(args.donor),
            "arch": donor_adapter.arch,
            "d_model": int(donor_adapter.d_model),
            "n_layers": int(donor_adapter.n_layers),
            "has_post_ffn_norm": bool(donor_adapter.has_post_ffn_norm),
            "has_post_attn_norm": bool(donor_adapter.has_post_attn_norm),
            "extraction_identity_T0": donor_ext_t0["identity_check"],
            "extraction_identity_T1": donor_ext_t1["identity_check"],
        }

        donor_ckpt = {
            "signature": donor_ckpt_sig,
            "donor_meta": donor_meta,
            "donor_mlps": donor_mlps,
            "donor_ext_t0": donor_ext_t0,
            "donor_ext_t1": donor_ext_t1,
            "absent_candidate_fids": [f.fact_id for f in absent_candidates_for_donor],
            "donor_known_t0_fids": donor_known_t0_fids,
            "donor_known_t0_t1_fids": donor_known_t0_t1_fids,
        }
        atomic_save_torch(stage_donor_path, donor_ckpt)
        print(f"[Stage 1] Saved atomic donor checkpoint -> {stage_donor_path}")

        # STRICT SINGLE-MODEL VRAM RESIDENCY: Destroy Donor A completely before loading Recipient B!
        del donor_adapter
        _release_model(donor_model)
        del donor_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        print("[Stage 1 -> Stage 2] Donor A completely freed from GPU/RAM.")

    donor_meta = donor_ckpt["donor_meta"]
    donor_mlps = donor_ckpt["donor_mlps"]
    donor_ext_t0 = donor_ckpt["donor_ext_t0"]
    donor_ext_t1 = donor_ckpt["donor_ext_t1"]
    absent_candidates_for_donor = [fact_by_id[fid] for fid in donor_ckpt["absent_candidate_fids"] if fid in fact_by_id]
    donor_known_t0_fids = list(donor_ckpt.get("donor_known_t0_fids", []))
    donor_known_t0_t1_fids = list(donor_ckpt.get("donor_known_t0_t1_fids", []))
    elapsed_by_stage["stage1_donor"] = round(time.perf_counter() - t_s1, 3)

    # ------------------------------------------------------------------
    # 2. STAGE 2A: `G_PLANTED_CASCADE` Positive Control (MUST PASS BEFORE CAUSAL ARMS!)
    # ------------------------------------------------------------------
    t_gp = time.perf_counter()
    print(f"[Stage 2] Running mandatory G_PLANTED_CASCADE positive control across L0..L{l_end}...")
    g_planted_res = run_g_planted_cascade_gate(l_end=l_end, seed=args.seed, linalg_device=linalg_dev)
    sq_g = g_planted_res["square_twin"]
    rp_g = g_planted_res["rectangular_padded_twin"]
    print(
        f"[Stage 2] G_PLANTED_CASCADE PASS ({g_planted_res['elapsed_sec']:.2f}s): "
        f"sq(min_tr={sq_g['min_trace']:.6f}, M2a={sq_g['M2a_live_mlp_cascade_tsubj_max_logit_diff']:.2e}, "
        f"M2b={sq_g['M2b_live_mlp_cascade_subj_span_max_logit_diff']:.2e}, "
        f"M3a_Rj={sq_g['M3a_sublayer_sum_Rjoint_max_logit_diff']:.2e}, off_pos={sq_g['single_layer_off_pos_max_drift']:.1e}) | "
        f"rect(min_tr={rp_g['min_trace']:.6f}, M2a={rp_g['M2a_live_mlp_cascade_tsubj_max_logit_diff']:.2e})"
    )
    elapsed_by_stage["stage2_planted_cascade"] = round(time.perf_counter() - t_gp, 3)

    # ------------------------------------------------------------------
    # 3. STAGE 2B: Load Recipient B ONLY -> Extract L0..l_end -> Fit Multi-Layer Geometry
    # ------------------------------------------------------------------
    t_s2 = time.perf_counter()
    print(f"[Stage 2] Loading Recipient B ({args.recipient})...")
    if args.dryrun_synthetic:
        recip_model: nn.Module = SyntheticCausalLM(
            vocab_size=tok_B.vocab_size,
            hidden_size=40,
            intermediate_size=96,
            num_layers=syn_num_layers,
            num_heads=4,
            seed_tag=f"exp6_recip_{args.seed}",
        ).to(device=device, dtype=syn_dtype)
    else:
        recip_model = _load_hf_causal_lm(args.recipient, device=device, dtype_str=args.hf_dtype)

    recip_adapter = inspect_model(recip_model, warn_on_post_norm=True)
    if n_cascade_layers > recip_adapter.n_layers:
        raise ValueError(f"Recipient {args.recipient} has {recip_adapter.n_layers} layers < l_end+1={n_cascade_layers}")

    union_recip_fids = sorted(fit_fids_set | test_fids_set)
    union_recip_facts = [fact_by_id[fid] for fid in union_recip_fids]
    print(f"[Stage 2] Extracting Recipient B L0..L{l_end} T0 states (n={len(union_recip_facts)})...")
    recip_ext = extract_multilayer_states_single_pass(
        recip_model, tok_B, union_recip_facts, l_end, template="T0", batch_size=args.batch_size, device=device,
    )
    recip_meta = {
        "recipient": str(args.recipient),
        "arch": recip_adapter.arch,
        "d_model": int(recip_adapter.d_model),
        "n_layers": int(recip_adapter.n_layers),
        "has_post_ffn_norm": bool(recip_adapter.has_post_ffn_norm),
        "has_post_attn_norm": bool(recip_adapter.has_post_attn_norm),
        "extraction_identity_T0": recip_ext["identity_check"],
    }

    stage_geom_path = out_dir / "stage_geom.pt"
    geom_pack = None
    if args.resume and stage_geom_path.is_file():
        loaded_geom = load_torch(stage_geom_path, map_location="cpu")
        if isinstance(loaded_geom, dict) and loaded_geom.get("signature") == donor_ckpt_sig:
            geom_pack = loaded_geom["geom_pack"]
            print(f"[Stage 2 | Resume] Loaded matching geometry checkpoint from {stage_geom_path}")
    if geom_pack is None:
        print(f"[Stage 2] Fitting per-layer R_joint, R_full3, dedicated maps & depth-global R_global on {linalg_dev}...")
        geom_pack = compute_multilayer_geometry(
            donor_ext_t0, recip_ext, fit_facts, test_facts, l_end=l_end, linalg_device=linalg_dev,
        )
        atomic_save_torch(stage_geom_path, {"signature": donor_ckpt_sig, "geom_pack": geom_pack})
        print(f"[Stage 2] Saved atomic geometry checkpoint -> {stage_geom_path}")
    g_sum = geom_pack["summary"]
    gms = g_sum["global_map_summary"]
    adj_s = g_sum["adjacent_layer_gauge_similarity"]["summary"]
    adj_str = f" | adj tr(R_joint)={adj_s['R_joint_mean']:.4f}" if adj_s["R_joint_mean"] is not None else ""
    print(
        f"[Stage 2 Geometry | {g_sum['elapsed_sec']:.2f}s] "
        f"mean κ_mid: ded={gms['mean_kappa_mid_dedicated']:.4f}, R_joint={gms['mean_kappa_mid_R_joint']:.4f}, "
        f"R_global={gms['mean_kappa_mid_R_global']:.4f} | "
        f"mean ρ_dmlp: ded={gms['mean_rho_dmlp_dedicated']:.4f}, R_joint={gms['mean_rho_dmlp_R_joint']:.4f}, "
        f"R_global={gms['mean_rho_dmlp_R_global']:.4f}{adj_str}"
    )

    # Resolve final `absent_facts` & `viability_facts` (`TEST_BOTH_KNOWN`)
    viability_synthetic_fallback = False
    if args.dryrun_synthetic:
        absent_facts = list(absent_candidates_for_donor)
        viability_facts = _stratified_shuffle_cap(
            pool_test_all, min(int(args.n_known_viability), 18), f"exp6_viab_{args.seed}"
        )
        viability_synthetic_fallback = True
    elif absent_screening_mode == "auto_t0_t1_screen":
        donor_known_t0_t1_facts = [fact_by_id[fid] for fid in donor_known_t0_t1_fids if fid in fact_by_id]
        print(f"[Stage 2] Auto-screening Recipient B recall on {len(donor_known_t0_t1_facts)} Donor-known facts...")
        r_t0 = screen_model_recall_batched(
            recip_model, tok_B, donor_known_t0_t1_facts, template="T0",
            max_new_tokens=max_new_tokens, batch_size=max(args.batch_size, 32), device=device,
        )
        # Ensure Recipient fails BOTH raw AND clean_no_bcd on T0 & T1 so base hits == 0!
        r_fail_t0_facts = [
            f for f in donor_known_t0_t1_facts
            if not (r_t0.get(f.fact_id, {}).get("raw", False) or r_t0.get(f.fact_id, {}).get("clean_no_bcd", False))
        ]
        r_pass_t0_clean_facts = [
            f for f in donor_known_t0_t1_facts if r_t0.get(f.fact_id, {}).get("clean_no_bcd", False)
        ]
        r_t1 = screen_model_recall_batched(
            recip_model, tok_B, r_fail_t0_facts, template="T1",
            max_new_tokens=max_new_tokens, batch_size=max(args.batch_size, 32), device=device,
        )
        auto_absent_pool = [
            f for f in r_fail_t0_facts
            if not (r_t1.get(f.fact_id, {}).get("raw", False) or r_t1.get(f.fact_id, {}).get("clean_no_bcd", False))
        ]
        absent_facts = _stratified_shuffle_cap(
            auto_absent_pool, min(int(args.n_absent), len(auto_absent_pool)), f"exp6_abs_{args.seed}"
        )
        viability_facts = _stratified_shuffle_cap(
            r_pass_t0_clean_facts, min(int(args.n_known_viability), len(r_pass_t0_clean_facts)), f"exp6_viab_{args.seed}"
        )
        print(
            f"[Stage 2] Auto-screened: TEST_TRULY_ABSENT={len(absent_facts)}/{len(auto_absent_pool)} (fail T0&T1), "
            f"TEST_BOTH_KNOWN(T0)={len(viability_facts)}/{len(r_pass_t0_clean_facts)}"
        )
    else:
        # Phase 0 Wave-1 reuse
        absent_facts = list(absent_candidates_for_donor)
        if pre_bk_ids:
            bk_facts_all = [fact_by_id[fid] for fid in pre_bk_ids if fid in fact_by_id]
            viability_facts = _stratified_shuffle_cap(
                bk_facts_all, min(int(args.n_known_viability), len(bk_facts_all)), f"exp6_viab_{args.seed}"
            )
        else:
            # Screen a slice of POOL_TEST for Recipient-known T0 facts
            cand_k = _stratified_shuffle_cap(pool_test_all, min(600, len(pool_test_all)), f"exp6_viab_cand_{args.seed}")
            r_k = screen_model_recall_batched(
                recip_model, tok_B, cand_k, template="T0",
                max_new_tokens=max_new_tokens, batch_size=max(args.batch_size, 32), device=device,
            )
            rk_pass = [f for f in cand_k if r_k.get(f.fact_id, {}).get("clean_no_bcd", False)]
            viability_facts = _stratified_shuffle_cap(
                rk_pass, min(int(args.n_known_viability), len(rk_pass)), f"exp6_viab_{args.seed}"
            )

    elapsed_by_stage["stage2_recip_and_geometry"] = round(time.perf_counter() - t_s2, 3)

    # Free Recipient fit/test activation tensors now that all Procrustes maps are fitted!
    del recip_ext
    gc.collect()

    # ------------------------------------------------------------------
    # 4. STAGE 3A: Real Recipient B Runtime Hook Parity Gate
    # ------------------------------------------------------------------
    t_rt = time.perf_counter()
    parity_probe_facts = absent_facts if absent_facts else test_facts[:16]
    print(f"[Stage 3] Verifying real Recipient B runtime hook identity, off-pos=0.0, 1-tok parity & KV-cache...")
    runtime_parity_res = verify_cascade_hooks_runtime(
        recip_model, tok_B, parity_probe_facts, l_end=l_end, device=device,
    )
    print(
        f"[Stage 3] Runtime Parity PASS ({runtime_parity_res['elapsed_sec']:.2f}s): "
        f"exact_oracle={runtime_parity_res['exact_oracle_mlp_ident_max_logit_diff']:.2e}, "
        f"exact_M3a={runtime_parity_res['exact_sublayer_sum_ident_max_logit_diff']:.2e}, "
        f"live_self={runtime_parity_res['live_self_weight_tsubj_max_logit_diff']:.2e}, "
        f"off_pos={runtime_parity_res['single_layer_off_pos_max_drift']:.1e}, "
        f"kv_cache={runtime_parity_res['kv_cache_decode_verified']}"
    )
    elapsed_by_stage["stage3_runtime_parity"] = round(time.perf_counter() - t_rt, 3)

    donor_exec_device = _select_donor_mlp_exec_device(donor_mlps, device)
    donor_mlps_staged = _stage_donor_mlps_to_device(donor_mlps, donor_exec_device)
    use_kv_cache = bool(runtime_parity_res["kv_cache_decode_verified"])
    print(f"[Stage 3] Donor fp32 MLP execution device={donor_exec_device} (pre-staged once) | use_kv_cache={use_kv_cache}")

    # ------------------------------------------------------------------
    # 5. STAGE 3B: 9-Arm Multi-Layer Causal Evaluation (`TEST_TRULY_ABSENT`, T0 & T1)
    # ------------------------------------------------------------------
    t_c = time.perf_counter()
    npz_all: dict[str, np.ndarray] = dict(geom_pack["npz"])
    causal_samples: list[dict[str, Any]] = []
    if absent_facts:
        print(
            f"[Stage 3] Evaluating all {len(CAUSAL_ARM_ORDER)} arms on T0 & T1 "
            f"(n_absent={len(absent_facts)}, max_new_tokens={max_new_tokens}, n_boot={n_boot})..."
        )
        causal_summary, npz_causal, causal_samples = run_exp6_causal_suite(
            recip_model=recip_model,
            tok_A=tok_A,
            tok_B=tok_B,
            absent_facts=absent_facts,
            high_purity_ids=high_purity_ids,
            donor_ext_t0=donor_ext_t0,
            donor_ext_t1=donor_ext_t1,
            donor_mlps=donor_mlps_staged,
            maps_by_layer=geom_pack["maps_by_layer"],
            l_end=l_end,
            max_new_tokens=max_new_tokens,
            batch_size=args.batch_size,
            device=device,
            donor_exec_device=donor_exec_device,
            use_kv_cache=use_kv_cache,
            n_boot=n_boot,
            seed=args.seed,
        )
        npz_all.update(npz_causal)
        for tmpl in ("T0", "T1"):
            arms_t = causal_summary["by_template"][tmpl]["arms"]
            row_str = " | ".join(
                f"{a}:{100.0 * float(arms_t[a]['overall'].get('clean_no_bcd', 0.0)):.1f}%"
                for a in CAUSAL_ARM_ORDER
            )
            print(f"[EXP-6 Causal {tmpl} Clean -[B+C+D]] {row_str}")
    else:
        causal_summary = {"skipped": True, "n_absent": 0, "reason": "zero_absent_facts_found", "by_template": {}}
        print("[Stage 3] WARNING: 0 TEST_TRULY_ABSENT facts found!")
    elapsed_by_stage["stage3_causal_9arm"] = round(time.perf_counter() - t_c, 3)

    # ------------------------------------------------------------------
    # 6. STAGE 3C: `H_KG7` Viability (`Ret_known` & `KL_known` on `TEST_BOTH_KNOWN`, T0)
    # ------------------------------------------------------------------
    t_v = time.perf_counter()
    print(f"[Stage 3] Running H_KG7 viability check on n_known={len(viability_facts)} facts (T0)...")
    viability_summary, npz_viab = run_viability_h_kg7(
        recip_model=recip_model,
        tok_A=tok_A,
        tok_B=tok_B,
        known_facts=viability_facts,
        donor_mlps=donor_mlps_staged,
        maps_by_layer=geom_pack["maps_by_layer"],
        l_end=l_end,
        max_new_tokens=max_new_tokens,
        batch_size=args.batch_size,
        device=device,
        donor_exec_device=donor_exec_device,
        use_kv_cache=use_kv_cache,
        synthetic_fallback=viability_synthetic_fallback,
    )
    del donor_mlps_staged
    npz_all.update(npz_viab)
    if viability_summary.get("applicable"):
        va = viability_summary["arms"]
        print(
            f"[H_KG7 Viability | {viability_summary['elapsed_sec']:.2f}s] "
            f"base={100.0 * va['base']['overall']['clean_no_bcd']:.1f}% | "
            f"M2a={100.0 * va['M2a_live_mlp_cascade_tsubj']['overall']['clean_no_bcd']:.1f}% "
            f"(KL={va['M2a_live_mlp_cascade_tsubj']['overall']['kl_known_mean']:.4f}) | "
            f"M2b={100.0 * va['M2b_live_mlp_cascade_subj_span']['overall']['clean_no_bcd']:.1f}% "
            f"(KL={va['M2b_live_mlp_cascade_subj_span']['overall']['kl_known_mean']:.4f})"
        )
    elapsed_by_stage["stage3_viability_h_kg7"] = round(time.perf_counter() - t_v, 3)

    # Clean up Recipient B VRAM cleanly before persisting final artifacts
    del recip_adapter
    _release_model(recip_model)
    del recip_model
    gc.collect()

    # ------------------------------------------------------------------
    # 7. Persist Atomic Artifacts (NPZ, Strict `\n`-only JSONL, Strict Summary JSON)
    # ------------------------------------------------------------------
    per_fact_path = out_dir / "exp6_cascade_per_fact.npz"
    samples_path = samples_dir / "exp6_cascade_samples.jsonl"
    summary_path = out_dir / "v4_exp6_cascade_summary.json"

    atomic_save_npz(per_fact_path, npz_all)
    atomic_write_jsonl(samples_path, [_sanitize_json(s) for s in causal_samples])

    total_elapsed = round(time.perf_counter() - t_global, 3)
    master_summary = {
        "schema_version": "keygraft_v4_exp6_cascade_v1",
        "runner_type": "exp6_cascade",
        "elapsed_sec": total_elapsed,
        "elapsed_by_stage": elapsed_by_stage,
        "config": {
            "donor": str(args.donor),
            "recipient": str(args.recipient),
            "l_end": int(l_end),
            "n_cascade_layers": int(n_cascade_layers),
            "out_dir": str(out_dir),
            "phase0_dir": str(args.phase0_dir) if args.phase0_dir is not None else None,
            "data_source": data_pack["data_source"],
            "absent_screening_mode": absent_screening_mode,
            "n_fit_requested": int(args.n_fit),
            "n_fit_actual": len(fit_facts),
            "n_test_requested": int(args.n_test),
            "n_test_actual": len(test_facts),
            "n_absent_requested": int(args.n_absent),
            "n_absent_actual": len(absent_facts),
            "n_known_viability_requested": int(args.n_known_viability),
            "n_known_viability_actual": len(viability_facts),
            "max_new_tokens": int(max_new_tokens),
            "batch_size": int(args.batch_size),
            "dryrun_synthetic": bool(args.dryrun_synthetic),
            "dryrun_dtype": str(args.dryrun_dtype),
            "hf_dtype": str(args.hf_dtype),
            "device": str(device),
            "linalg_device": str(linalg_dev),
            "seed": int(args.seed),
            "n_boot": int(n_boot),
            "resumed_donor": bool(resumed_donor),
            "donor_mlp_exec_device": str(donor_exec_device),
        },
        "data_drop_report": data_pack["drop_report"],
        "donor_meta": donor_meta,
        "recipient_meta": recip_meta,
        "G_PLANTED_CASCADE": g_planted_res,
        "runtime_hook_parity": runtime_parity_res,
        "exp6_multilayer_geometry": g_sum,
        "exp6_causal_cascade": causal_summary,
        "viability_h_kg7": viability_summary,
        "artifacts": {
            "summary_json": str(summary_path),
            "per_fact_npz": str(per_fact_path),
            "samples_jsonl": str(samples_path),
            "stage_donor_pt": str(stage_donor_path),
        },
    }
    atomic_write_json(summary_path, _sanitize_json(master_summary))
    print(f"[v4_exp6_cascade] DONE in {total_elapsed:.2f}s -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
