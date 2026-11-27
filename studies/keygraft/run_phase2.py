"""Phase 2 Zero-Gradient Weight-Level Cross-Family Transplantation Runner (KEYGRAFT).

Implements SPEC.md §1.2, §1.4, §4 (Phase 2) in two strictly VRAM-disjoint passes so Donor A
and Recipient B are NEVER co-resident on GPU:

  Pass 1 (Donor Bundle Export + Separate h_mid Procrustes Prep):
    - Fits h_mid (pre_mlp) residual-stream Procrustes maps (R, s_pull, s_push, mu_A, mu_B)
      on POOL_FIT (strictly separate from Plato's Key h_out activation-swap map!).
    - Computes donor-only J-lens (compute_donor_jlens_attrib), jlens_abs, act_wnorm,
      direct_unembed, Q_{2Pi}, and SVD attributions strictly on template T0 with
      null-subject baseline subtraction (zero recipient leakage into selection!).
    - Saves donor_full_mlp_cache.pt & donor_pass1_aux.pt atomically BEFORE compact bundle
      size checks so --resume never recomputes J-lens work.
    - Exports donor_graft_bundle.pt (configurable --max-bundle-mb, default 512 MB) plus
      multi-layer cascade gauge-drift diagnostics (multi_layer_gauge_drift) and out-of-span
      energy diagnostics.

  Pass 2 (Recipient Counterfactual Graft Sweep via fork_engine.py + ParallelDonorGraft):
    - Evaluates on frozen held-out paraphrase template T1 (and logs T0 with matched energy)
      across BOTH TEST_TRULY_ABSENT (gated by G2_N_ABSENT) AND falsifier TEST_NEITHER_KNOWN.
    - Selects primary budget `val_best_k` and `full_mlp_graft_add` alpha strictly on POOL_VAL
      (zero test peeking!).
    - Sweeps ALL pre-registered arms across k in {16, 64, 256, 1024} (raw + realized
      per-token iso-energy `_ematched` to native_topk_jlens, NEVER clamped <= 1.0):
        native_topk_jlens, native_topk_act, rot_hidden_q2pi, svd_matched_rank_share,
        svd_matched_k (strictly k <= r // 4, both static_jlens & static_top_sigma),
        full_mlp_graft_add, full_mlp_graft_replace (position-safe in pos_gated mode),
        random_k_neurons, wrong_subject_same_rel, shuffled_R, random_orth_R (exact
        rectangular s_pull/s_push via Z_A/Z_B), platos_key_act_swap.
    - Evaluates BOTH Regime 2A (per-fact m=1) and Regime 2B (static m=10, 50 batch mount).
    - Simultaneously measures the 3-Axis Viability Dashboard on every arm:
        (1) Acc_multi(T1, max_new_tokens=8), Acc_top1(T1), DeltaLogP(T1) (+ ans_unseen_in_fit,
            rank>5, TEST_NEITHER_KNOWN falsifier);
        (2) Ret_known strictly over base-correct known facts in [0.0, 1.0], with Ret_same_rel
            measured strictly against the mounted fact's actual relation vs Ret_other_rel;
        (3) KL_wiki on 64 sealed WikiText-103 windows (fails loudly on real runs if unavailable;
            synthetic fallback ONLY when --dryrun-synthetic is set) + S_off.
    - Saves atomic arms/<arm_id>.json + arms/<arm_id>_per_fact.npz, strict '\\n'-only
      samples/<arm_id>.jsonl, and phase2_summary.json.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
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
    compute_out_of_span_energy,
    fit_procrustes,
    fit_shuffled_procrustes,
    make_random_orth_map,
    map_key,
    multi_layer_gauge_drift,
)
from studies.keygraft.lib.attrib import (
    aggregate_batch_attrib,
    compute_donor_jlens_attrib,
    compute_null_subject_baseline,
    export_donor_graft_bundle,
    load_donor_graft_bundle,
    remap_global_indices_to_bundle_slice,
)
from studies.keygraft.lib.cache import (
    KeygraftCache,
    atomic_save_torch,
    atomic_write_json,
    load_json,
    load_npz,
    load_torch,
    sanitize_arm_id,
)
from studies.keygraft.lib.data import (
    ALL_RELATIONS,
    FactRecord,
    build_icl_prompt,
    build_relation_candidate_pool,
    classify_fact_stratum,
    compute_majority_answer_baseline,
    compute_teacher_forced_answer_ids,
    filter_facts_for_tokenizers,
    grade_answer_batch,
    grade_multi_match,
    grade_top1_match,
    load_popqa_16_cloze,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
    normalize_text_nfkc,
    read_jsonl_strict,
    render_template,
    write_jsonl_strict,
)
from studies.keygraft.lib.fork_engine import (
    PrefixForkCache,
    capture_prefix_inputs,
    run_from_layer,
)
from studies.keygraft.lib.gates import (
    gate_g2_n_absent,
    gate_viability_floor,
)
from studies.keygraft.lib.hooks import (
    DonorSlice,
    MultiLayerGraftSchedule,
    ParallelDonorGraft,
    ResidualCaptureHook,
    ResidualKeySwapHook,
)
from studies.keygraft.lib.models import (
    ModelAdapter,
    inspect_model,
    run_startup_sanity,
)
from studies.keygraft.lib.stats import sha256_seed


# ---------------------------------------------------------------------------
# Constants & Helper Utilities
# ---------------------------------------------------------------------------

NULL_SUBJECT_BANK: tuple[str, ...] = (
    "Zorblax Quen",
    "Velnor Kist",
    "Tralik Moven",
    "Brennock Halv",
    "Draxil Poren",
    "Kestrel Navor",
    "Solvik Dren",
    "Marnix Tol",
    "Peloris Vant",
    "Cendric Lorn",
    "Quirak Bel",
    "Nostril Fane",
)

SPARSE_COMPARE_ARMS: tuple[str, ...] = (
    "native_topk_jlens",
    "native_topk_act",
    "rot_hidden_q2pi",
    "svd_matched_rank_share",
    "svd_matched_k",
    "svd_matched_k_top_sigma",
    "random_k_neurons",
    "wrong_subject_same_rel",
    "shuffled_R",
    "random_orth_R",
)

ENERGY_MATCH_ARMS: frozenset[str] = frozenset(
    {
        "native_topk_act",
        "rot_hidden_q2pi",
        "svd_matched_rank_share",
        "svd_matched_k",
        "svd_matched_k_top_sigma",
        "random_k_neurons",
        "wrong_subject_same_rel",
        "shuffled_R",
        "random_orth_R",
    }
)


def _parse_int_csv(spec: str) -> list[int]:
    vals = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated ints, got {spec!r}")
    return vals


def _parse_float_csv(spec: str) -> list[float]:
    vals = [float(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated floats, got {spec!r}")
    return vals


def _resolve_device(device_arg: str, dryrun_synthetic: bool) -> torch.device:
    if device_arg == "auto":
        if dryrun_synthetic:
            return torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _free_gpu_memory(*objs: Any) -> None:
    for _ in objs:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _stratified_shuffle_cap(
    facts: Sequence[FactRecord],
    limit: int | None,
    seed_tag: str,
) -> list[FactRecord]:
    """Deterministically shuffle and round-robin stratify facts across all relations before capping.

    Guarantees we NEVER take a relation-biased head slice of relation-grouped datasets.
    """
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


def _deserialize_facts_jsonl(path: Path) -> list[FactRecord]:
    """Reconstruct FactRecord objects from Phase 0's `facts_filtered.jsonl`."""
    rows = read_jsonl_strict(path)
    out: list[FactRecord] = []
    for row in rows:
        spans = {str(k): (int(v[0]), int(v[1])) for k, v in row["subject_spans"].items()}
        out.append(
            FactRecord(
                fact_id=str(row["fact_id"]),
                subj_id=str(row["subj_id"]),
                subj=str(row["subj"]),
                relation=str(row["relation"]),
                relation_type=str(row["relation_type"]),
                obj=str(row["obj"]),
                obj_id=str(row["obj_id"]),
                possible_answers=[str(x) for x in row["possible_answers"]],
                prompts={str(k): str(v) for k, v in row["prompts"].items()},
                subject_spans=spans,
                split=str(row.get("split", "")),
                ans_seen_in_fit=bool(row.get("ans_seen_in_fit", False)),
                ans_seen_in_fit_same_rel=bool(row.get("ans_seen_in_fit_same_rel", False)),
                s_pop=row.get("s_pop", None),
                o_pop=row.get("o_pop", None),
                source=str(row.get("source", "popqa")),
            )
        )
    return out


def _resolve_schedule_layer_pairs(
    schedule: str,
    n_layers_A: int,
    n_layers_B: int,
    best_pair: tuple[int, int] | None = None,
) -> list[tuple[int, int]]:
    """Return monotonically ordered (l_A, l_B) layer pairs for single_best / band_subj_mid / band_dual_stage."""
    if n_layers_A < 1 or n_layers_B < 1:
        raise ValueError(f"Invalid layer counts: L_A={n_layers_A}, L_B={n_layers_B}")

    def _frac_to_idx(frac: float, n_layers: int) -> int:
        return max(0, min(n_layers - 1, int(round(frac * (n_layers - 1)))))

    def _unique_monotonic_pairs(fracs: Sequence[float]) -> list[tuple[int, int]]:
        raw = [(_frac_to_idx(f, n_layers_A), _frac_to_idx(f, n_layers_B)) for f in fracs]
        dedup: list[tuple[int, int]] = []
        seen_a: set[int] = set()
        seen_b: set[int] = set()
        for la, lb in sorted(raw):
            if la in seen_a or lb in seen_b:
                continue
            seen_a.add(la)
            seen_b.add(lb)
            dedup.append((la, lb))
        if not dedup:
            dedup = [(min(1, n_layers_A - 1), min(1, n_layers_B - 1))]
        return dedup

    if schedule == "single_best":
        if best_pair is not None:
            la = max(0, min(n_layers_A - 1, int(best_pair[0])))
            lb = max(0, min(n_layers_B - 1, int(best_pair[1])))
            return [(la, lb)]
        return [(_frac_to_idx(0.35, n_layers_A), _frac_to_idx(0.35, n_layers_B))]
    if schedule == "band_subj_mid":
        # M = 4 paired layers spanning 15% - 45% depth (SPEC.md §1.2)
        return _unique_monotonic_pairs((0.15, 0.25, 0.35, 0.45))
    if schedule == "band_dual_stage":
        # M = 6 paired layers: 3 in 15%-45% + 3 in 55%-88% depth (SPEC.md §1.2)
        return _unique_monotonic_pairs((0.18, 0.30, 0.42, 0.58, 0.72, 0.86))
    raise ValueError(
        f"Unsupported schedule {schedule!r}; expected 'single_best', 'band_subj_mid', or 'band_dual_stage'"
    )


def _load_hf_model_and_tokenizer(
    model_id: str,
    device: torch.device,
    dtype_str: str = "bfloat16",
) -> tuple[nn.Module, Any]:
    """Load an HF CausalLM in bf16/fp32 and its tokenizer without chat templates."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_str.lower(), torch.bfloat16)
    if device.type == "cpu" and torch_dtype == torch.float16:
        torch_dtype = torch.float32

    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=None,
    )
    model.to(device)
    model.eval()
    return model, tok


def _load_wikitext_windows(
    tokenizer: Any,
    *,
    n_windows: int = 64,
    window_len: int = 128,
    dryrun_synthetic: bool = False,
    seed: int = 0,
) -> tuple[list[list[int]], str]:
    """Load 64 sealed WikiText-103 windows (128 tokens each).

    Fails loudly on real GPU runs if WikiText-103 cannot be loaded — synthetic windows
    are ONLY permitted when `dryrun_synthetic=True`.
    """
    if dryrun_synthetic:
        vocab = int(getattr(tokenizer, "vocab_size", 256))
        gen = torch.Generator(device="cpu").manual_seed(sha256_seed("keygraft_wiki_syn", seed))
        n_win = min(n_windows, 12)
        w_len = min(window_len, 24)
        windows: list[list[int]] = []
        for _ in range(n_win):
            ids = torch.randint(3, max(8, vocab), (w_len,), generator=gen, dtype=torch.long).tolist()
            if getattr(tokenizer, "add_bos", False) and getattr(tokenizer, "bos_token_id", None) is not None:
                ids[0] = int(tokenizer.bos_token_id)
            windows.append([int(x) for x in ids])
        return windows, "synthetic_dryrun"

    from datasets import load_dataset

    # Use canonical namespaced repo "Salesforce/wikitext" (huggingface_hub v1.x rejects
    # legacy un-namespaced "wikitext" with HfUriError).
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    token_stream: list[int] = []
    needed = n_windows * window_len + 256
    for row in ds:
        txt = str(row.get("text", "")).strip()
        if len(txt) < 40:
            continue
        ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
        token_stream.extend(int(t) for t in ids)
        if len(token_stream) >= needed:
            break
    if len(token_stream) < n_windows * window_len:
        raise RuntimeError(
            f"WikiText-103 validation stream yielded only {len(token_stream)} tokens, "
            f"need {n_windows * window_len} for {n_windows}x{window_len} windows."
        )
    return (
        [token_stream[i * window_len : (i + 1) * window_len] for i in range(n_windows)],
        "wikitext-103-raw-v1",
    )


# ---------------------------------------------------------------------------
# Synthetic CPU Fixture for --dryrun-synthetic (Fast, Realistic End-to-End Test)
# ---------------------------------------------------------------------------


def _build_synthetic_environment(
    seed: int = 0,
) -> dict[str, Any]:
    """Create tiny synthetic Donor A (d=48, L=6, d_act=128) & Recipient B (d=40, L=6, d_act=96)
    plus deterministic PopQA fixture with pre-tagged strata so full Pass 1 + Pass 2 runs fast on CPU.
    """
    from studies.keygraft.dryrun import SyntheticCausalLM, SyntheticSpaceTokenizer

    facts = make_synthetic_popqa_fixture(n_per_relation=10)  # 160 facts across 16 relations
    tok_A = SyntheticSpaceTokenizer(add_bos=True, supports_offsets=True, vocab_size=4096)
    tok_B = SyntheticSpaceTokenizer(add_bos=False, supports_offsets=True, vocab_size=4096)
    for f in facts:
        for tk in ("T0", "T1", "T2", "T3"):
            p = f.prompts[tk]
            tok_A(f"{p} {f.obj}")
            tok_B(f"{p} {f.obj}")
            for a in f.possible_answers:
                tok_A(f"{p} {a}")
                tok_B(f"{p} {a}")
    for rel in ALL_RELATIONS:
        for ns in NULL_SUBJECT_BANK:
            p = render_template(rel, ns, "T0").prompt
            tok_A(p)
            tok_B(p)

    v_A = max(256, tok_A._next_id + 16)
    v_B = max(256, tok_B._next_id + 16)
    tok_A.vocab_size = v_A
    tok_B.vocab_size = v_B

    donor = SyntheticCausalLM(
        vocab_size=v_A,
        hidden_size=48,
        intermediate_size=128,
        num_layers=6,
        num_heads=4,
        seed_tag=f"p2_donor_{seed}",
    )
    recipient = SyntheticCausalLM(
        vocab_size=v_B,
        hidden_size=40,
        intermediate_size=96,
        num_layers=6,
        num_heads=4,
        seed_tag=f"p2_recip_{seed}",
    )

    facts_kept, drop_report = filter_facts_for_tokenizers(
        facts,
        {"donor": tok_A, "recipient": tok_B},
        templates=("T0", "T1"),
    )

    fit_facts = _stratified_shuffle_cap([f for f in facts_kept if f.split == "POOL_FIT"], None, f"syn_fit_{seed}")
    val_facts = _stratified_shuffle_cap([f for f in facts_kept if f.split == "POOL_VAL"], None, f"syn_val_{seed}")
    test_facts = _stratified_shuffle_cap([f for f in facts_kept if f.split == "POOL_TEST"], None, f"syn_test_{seed}")

    n_t = len(test_facts)
    n_abs = max(12, min(20, n_t // 3))
    n_neith = max(6, min(10, n_t // 5))
    absent_facts = test_facts[:n_abs]
    neither_facts = test_facts[n_abs : n_abs + n_neith]
    known_facts = test_facts[n_abs + n_neith :]
    if len(known_facts) < 12:
        known_facts = test_facts[-12:]

    high_purity_ids = {f.fact_id for idx, f in enumerate(absent_facts) if idx % 2 == 0}

    return {
        "donor": donor,
        "recipient": recipient,
        "tok_A": tok_A,
        "tok_B": tok_B,
        "all_facts": facts_kept,
        "fit_facts": fit_facts,
        "val_facts": val_facts,
        "absent_facts": absent_facts,
        "neither_facts": neither_facts,
        "known_facts": known_facts,
        "high_purity_ids": high_purity_ids,
        "drop_report": drop_report,
    }


# ---------------------------------------------------------------------------
# Residual Extraction & Procrustes Fitting (Separate h_mid & h_out Maps!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _extract_residual_matrix(
    model: nn.Module,
    tokenizer: Any,
    facts: Sequence[FactRecord],
    layers: Sequence[int],
    *,
    site: str,
    template: str = "T0",
    pos_kind: str = "last_subj",
    device: torch.device,
) -> dict[int, torch.Tensor]:
    """Capture fp32 residual vectors [N, d] at `site` ('pre_mlp'/'h_mid' or 'layer_output'/'h_out')."""
    adapter = inspect_model(model, warn_on_post_norm=False)
    layer_list = sorted({int(l) for l in layers})
    buckets: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}

    was_training = model.training
    model.eval()
    hook = ResidualCaptureHook(adapter, layers=layer_list, site=site, to_cpu=True)
    try:
        hook.attach()
        for fact in facts:
            prompt, span = fact.get_prompt_and_span(template)
            ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
            if pos_kind == "last_subj":
                pos = locate_subject_last_token(tokenizer, prompt, fact.subj, char_span=span)
            elif pos_kind == "ans_pos":
                pos = len(ids) - 1
            else:
                raise ValueError(f"Unknown pos_kind={pos_kind!r}")
            hook.clear()
            hook.set_positions(pos)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            model(input_ids=inp)
            for l_idx in layer_list:
                vec = hook.captured[l_idx]  # [1, d]
                buckets[l_idx].append(vec[0].float().cpu())
    finally:
        hook.remove()
        if was_training:
            model.train()

    return {l_idx: torch.stack(buckets[l_idx], dim=0) for l_idx in layer_list}


def _collect_relation_first_token_candidates(
    tokenizer: Any,
    facts: Sequence[FactRecord],
) -> dict[str, list[int]]:
    """Map each relation -> sorted unique first-token IDs of candidate answers on template T0."""
    by_rel: dict[str, set[int]] = defaultdict(set)
    for f in facts:
        prompt, _ = f.get_prompt_and_span("T0")
        try:
            _, a_ids = compute_teacher_forced_answer_ids(tokenizer, prompt, f.obj)
            by_rel[f.relation].add(int(a_ids[0]))
        except Exception:
            ids = tokenizer(f" {f.obj}", add_special_tokens=False)["input_ids"]
            if ids:
                by_rel[f.relation].add(int(ids[0]))
    return {rel: sorted(toks) for rel, toks in by_rel.items()}


def _compute_null_baselines_by_relation(
    donor_model: nn.Module,
    tok_A: Any,
    layers_A: Sequence[int],
    relations: Sequence[str],
    device: torch.device,
    n_null: int = 12,
) -> dict[str, dict[int, torch.Tensor]]:
    """Compute donor null-subject baseline a_null_mean[rel][l_A] strictly on template T0."""
    adapter = inspect_model(donor_model, warn_on_post_norm=False)
    null_subjects = list(NULL_SUBJECT_BANK[: max(1, min(n_null, len(NULL_SUBJECT_BANK)))])
    out: dict[str, dict[int, torch.Tensor]] = {}
    for rel in sorted(set(relations)):
        inp_list: list[torch.Tensor] = []
        pos_list: list[int] = []
        for subj in null_subjects:
            pi = render_template(rel, subj, "T0")
            try:
                pos = locate_subject_last_token(tok_A, pi.prompt, pi.subject, char_span=pi.char_span)
            except Exception:
                ids_tmp = tok_A(pi.prompt, add_special_tokens=True)["input_ids"]
                pos = max(1, len(ids_tmp) - 2)
            ids = tok_A(pi.prompt, add_special_tokens=True)["input_ids"]
            inp_list.append(torch.tensor(ids, dtype=torch.long))
            pos_list.append(pos)
        out[rel] = compute_null_subject_baseline(
            adapter,
            null_input_ids_list=inp_list,
            layers=layers_A,
            positions_list=pos_list,
            device=device,
        )
    return out


# ---------------------------------------------------------------------------
# Fast Prefix-Cached Counterfactual Evaluator (Position-Safe Replace + Fork Engine)
# ---------------------------------------------------------------------------


def _make_pos_mask_3d(
    positions: int | Sequence[int] | torch.Tensor,
    b_sz: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Boolean mask [B, T, 1] True strictly at `positions`."""
    mask = torch.zeros((b_sz, seq_len), device=device, dtype=torch.bool)
    b_idx = torch.arange(b_sz, device=device, dtype=torch.long)
    if isinstance(positions, int):
        p = positions if positions >= 0 else seq_len + positions
        mask[:, p] = True
    elif isinstance(positions, torch.Tensor):
        p_t = positions.to(device=device, dtype=torch.long)
        p_t = torch.where(p_t < 0, p_t + seq_len, p_t)
        if p_t.ndim == 0:
            mask[:, int(p_t.item())] = True
        elif p_t.ndim == 1 and p_t.shape[0] == b_sz:
            mask[b_idx, p_t] = True
        else:
            mask[:, p_t.reshape(-1)] = True
    else:
        p_list = [int(p) if int(p) >= 0 else seq_len + int(p) for p in positions]
        if len(p_list) == b_sz:
            mask[b_idx, torch.tensor(p_list, device=device, dtype=torch.long)] = True
        else:
            mask[:, torch.tensor(p_list, device=device, dtype=torch.long)] = True
    return mask.unsqueeze(-1)


def _build_graft_schedule_hooks(
    schedule: MultiLayerGraftSchedule,
) -> list[tuple[nn.Module, Any, str]]:
    """Convert MultiLayerGraftSchedule into fork_engine.run_from_layer `layer_hooks` tuples.

    CRITICAL FIX: In `pos_gated` (`not gr.all_pos`) + `full_mlp_graft_replace`, replaces
    recipient MLP output STRICTLY at the gated target position(s), leaving all other
    positions as recipient's unmodified `base_out` (never wiping out off-target MLPs!).
    """
    hooks: list[tuple[nn.Module, Any, str]] = []
    live_pre: dict[int, torch.Tensor] = {}

    for l_b, graft in schedule.grafts:
        spec = schedule.adapter.get_layer(l_b)
        pre_mod = spec.pre_mlp_norm if spec.pre_mlp_norm is not None else spec.mlp_block

        def _cap(mod: nn.Module, args: tuple[Any, ...], li: int = l_b) -> None:
            live_pre[li] = args[0]

        def _inj(mod: nn.Module, inp: Any, out: Any, li: int = l_b, gr: ParallelDonorGraft = graft) -> Any:
            x_mid = live_pre.pop(li)
            if (not gr.is_replace_mode) and gr.alpha == 0.0:
                if gr.record_write_norms:
                    gr.last_write_norms = torch.zeros(x_mid.shape[:-1], dtype=torch.float32)
                return out
            dx = gr(x_mid)
            base_out = out[0] if isinstance(out, tuple) else out
            if gr.is_replace_mode:
                if gr.all_pos or gr._target_positions is None or base_out.ndim != 3:
                    new_h = (x_mid.float() + dx).to(base_out.dtype)
                else:
                    # Position-gated replacement: replace ONLY at gated target position(s)!
                    pos_mask = _make_pos_mask_3d(
                        gr._target_positions, base_out.shape[0], base_out.shape[1], base_out.device
                    )
                    replaced = (x_mid.float() + dx).to(base_out.dtype)
                    new_h = torch.where(pos_mask, replaced, base_out)
            else:
                new_h = (base_out.float() + dx).to(base_out.dtype)
            return (new_h, *out[1:]) if isinstance(out, tuple) else new_h

        hooks.append((pre_mod, _cap, "forward_pre"))
        hooks.append((spec.layer, _inj, "forward"))
    return hooks


class _PositionSafeScheduleContext:
    """Context manager installing `_build_graft_schedule_hooks` on full forward passes."""

    def __init__(self, schedule: MultiLayerGraftSchedule) -> None:
        self.schedule = schedule
        self._handles: list[Any] = []

    def __enter__(self) -> "_PositionSafeScheduleContext":
        for mod, fn, kind in _build_graft_schedule_hooks(self.schedule):
            if kind == "forward_pre":
                self._handles.append(mod.register_forward_pre_hook(fn))
            else:
                self._handles.append(mod.register_forward_hook(fn))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()


@torch.no_grad()
def _score_fact_with_graft_or_base(
    model: nn.Module,
    tokenizer: Any,
    fact: FactRecord,
    *,
    template: str,
    device: torch.device,
    graft_schedule: MultiLayerGraftSchedule | None = None,
    key_swap_hook: ResidualKeySwapHook | None = None,
    prefix_cache: PrefixForkCache | None = None,
    start_layer: int | None = None,
    max_new_tokens: int = 8,
    pos_gated_positions: int | Sequence[int] | None = None,
) -> dict[str, Any]:
    """Evaluate ONE fact (greedy Acc_top1, Acc_multi up to 8 tokens, teacher-forced logp_norm) in fp32."""
    prompt, span = fact.get_prompt_and_span(template)
    p_ids, a_ids = compute_teacher_forced_answer_ids(tokenizer, prompt, fact.obj)
    p_len = len(p_ids)
    a_len = len(a_ids)

    orig_iso_targets: dict[int, torch.Tensor | float | None] | None = None
    if graft_schedule is not None:
        orig_iso_targets = {lb: g._iso_energy_target_norm for lb, g in graft_schedule.grafts}

    def _sync_iso_targets_for_seq_len(target_len: int) -> None:
        if graft_schedule is None or orig_iso_targets is None:
            return
        for lb, g in graft_schedule.grafts:
            t_orig = orig_iso_targets[lb]
            if not isinstance(t_orig, torch.Tensor) or t_orig.ndim < 2:
                g.set_iso_energy_target_norm(t_orig)
                continue
            cur_t = int(t_orig.shape[-1])
            if cur_t == target_len:
                g.set_iso_energy_target_norm(t_orig)
            elif cur_t < target_len:
                pad_val = t_orig[..., -1:].expand(*t_orig.shape[:-1], target_len - cur_t)
                g.set_iso_energy_target_norm(torch.cat([t_orig, pad_val], dim=-1))
            else:
                g.set_iso_energy_target_norm(t_orig[..., :target_len])

    if graft_schedule is not None:
        graft_schedule.reset()
        _sync_iso_targets_for_seq_len(p_len)
        if pos_gated_positions is not None:
            graft_schedule.set_target_positions(pos_gated_positions)
    if key_swap_hook is not None:
        key_swap_hook.reset()

    # Step 1: First-token logits via prefix-cached fork_engine when available!
    if prefix_cache is not None and start_layer is not None and key_swap_hook is None:
        layer_hooks = _build_graft_schedule_hooks(graft_schedule) if graft_schedule is not None else None
        logits_last = run_from_layer(
            model,
            prefix_cache,
            start_layer=start_layer,
            layer_hooks=layer_hooks,
            logits_to_keep=1,
            cast_logits_fp32=True,
        )  # [1, 1, V]
        first_logits = logits_last[0, 0]
    else:
        inp_p = torch.tensor([p_ids], dtype=torch.long, device=device)
        if graft_schedule is not None:
            with _PositionSafeScheduleContext(graft_schedule):
                out = model(input_ids=inp_p)
        elif key_swap_hook is not None:
            with key_swap_hook:
                out = model(input_ids=inp_p)
        else:
            out = model(input_ids=inp_p)
        raw = out.logits if hasattr(out, "logits") else out[0]
        first_logits = raw[0, -1].float()

    recorded_norms: dict[int, torch.Tensor] | None = None
    if graft_schedule is not None:
        recorded_norms = graft_schedule.get_recorded_write_norms()

    top1_id = int(torch.argmax(first_logits).item())
    gen_ids: list[int] = [top1_id]

    # Step 2: Greedy continuation for tokens 2..max_new_tokens (default 8 per SPEC.md §2.3)
    if max_new_tokens > 1:
        cur_ids = list(p_ids) + [top1_id]
        for _ in range(max_new_tokens - 1):
            inp_c = torch.tensor([cur_ids], dtype=torch.long, device=device)
            if graft_schedule is not None:
                graft_schedule.reset()
                _sync_iso_targets_for_seq_len(len(cur_ids))
                if pos_gated_positions is not None:
                    graft_schedule.set_target_positions(pos_gated_positions)
                with _PositionSafeScheduleContext(graft_schedule):
                    out_c = model(input_ids=inp_c)
            elif key_swap_hook is not None:
                key_swap_hook.reset()
                with key_swap_hook:
                    out_c = model(input_ids=inp_c)
            else:
                out_c = model(input_ids=inp_c)
            raw_c = out_c.logits if hasattr(out_c, "logits") else out_c[0]
            nxt = int(torch.argmax(raw_c[0, -1].float()).item())
            gen_ids.append(nxt)
            cur_ids.append(nxt)

    # Step 3: Exact fp32 teacher-forced log-prob of gold answer tokens
    if a_len == 1:
        log_probs_1 = F.log_softmax(first_logits, dim=-1)
        logp_sum = float(log_probs_1[a_ids[0]].item())
        logp_norm = logp_sum
    else:
        full_seq = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
        if graft_schedule is not None:
            graft_schedule.reset()
            _sync_iso_targets_for_seq_len(p_len + a_len)
            if pos_gated_positions is not None:
                graft_schedule.set_target_positions(pos_gated_positions)
            with _PositionSafeScheduleContext(graft_schedule):
                out_tf = model(input_ids=full_seq)
        elif key_swap_hook is not None:
            key_swap_hook.reset()
            with key_swap_hook:
                out_tf = model(input_ids=full_seq)
        else:
            out_tf = model(input_ids=full_seq)
        raw_tf = out_tf.logits if hasattr(out_tf, "logits") else out_tf[0]
        pred_logits = raw_tf[0, p_len - 1 : p_len + a_len - 1, :].float()
        lp = F.log_softmax(pred_logits, dim=-1)
        tgt = torch.tensor(a_ids, dtype=torch.long, device=device)
        tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        logp_sum = float(tok_lp.sum().item())
        logp_norm = logp_sum / float(a_len)

    if graft_schedule is not None and orig_iso_targets is not None:
        for lb, g in graft_schedule.grafts:
            g.set_iso_energy_target_norm(orig_iso_targets[lb])

    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True) if hasattr(tokenizer, "decode") else " ".join(map(str, gen_ids))
    top1_str = tokenizer.decode([top1_id], skip_special_tokens=True) if hasattr(tokenizer, "decode") else str(top1_id)
    acc_top1 = grade_top1_match(tokenizer, top1_id, prompt, fact.possible_answers)
    acc_multi = grade_multi_match(gen_text, fact.possible_answers)

    return {
        "fact_id": fact.fact_id,
        "acc_top1": bool(acc_top1),
        "acc_multi": bool(acc_multi),
        "logp_sum": float(logp_sum),
        "logp_norm": float(logp_norm),
        "n_target_tokens": int(a_len),
        "top1_token_id": top1_id,
        "top1_token_str": top1_str,
        "generated_text": gen_text,
        "generated_token_ids": gen_ids,
        "recorded_write_norms": recorded_norms,
    }


@torch.no_grad()
def _compute_kl_wiki_fp32(
    model: nn.Module,
    wiki_caches: Sequence[PrefixForkCache],
    start_layer: int,
    graft_schedule: MultiLayerGraftSchedule | None = None,
    key_swap_hook: ResidualKeySwapHook | None = None,
    wiki_input_ids: Sequence[torch.Tensor] | None = None,
) -> float:
    """Compute mean token-level forward KL D_KL(p_base || p_graft) in strict fp32 across WikiText windows."""
    if not wiki_caches:
        return 0.0
    total_kl = 0.0
    total_toks = 0

    for idx, cache in enumerate(wiki_caches):
        assert cache.base_logits is not None
        base_logits = cache.base_logits.float()  # [1, T, V]
        if key_swap_hook is not None and wiki_input_ids is not None:
            key_swap_hook.reset()
            with key_swap_hook:
                out = model(input_ids=wiki_input_ids[idx])
            raw = out.logits if hasattr(out, "logits") else out[0]
            graft_logits = raw.float()
        else:
            if graft_schedule is not None:
                graft_schedule.reset()
                if not all(g.all_pos for _, g in graft_schedule.grafts):
                    graft_schedule.set_target_positions(int(cache.seq_len - 1))
                layer_hooks = _build_graft_schedule_hooks(graft_schedule)
            else:
                layer_hooks = None
            graft_logits = run_from_layer(
                model,
                cache,
                start_layer=start_layer,
                layer_hooks=layer_hooks,
                logits_to_keep=None,
                cast_logits_fp32=True,
            )  # [1, T, V]

        log_p = F.log_softmax(base_logits, dim=-1)
        p = log_p.exp()
        log_q = F.log_softmax(graft_logits.to(base_logits.device), dim=-1)
        kl_tok = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
        total_kl += float(kl_tok.sum().item())
        total_toks += int(kl_tok.numel())

    return total_kl / float(max(1, total_toks))


# ---------------------------------------------------------------------------
# Donor Slice Construction & Arm Builder
# ---------------------------------------------------------------------------


def _make_donor_slice_from_bundle(
    slice_dict: dict[str, Any],
    align_map: ProcrustesMap,
) -> DonorSlice:
    return DonorSlice(
        l_A=int(slice_dict["l_A"]),
        norm_weight=slice_dict["norm_weight"].float(),
        norm_eps=float(slice_dict["norm_eps"]),
        W_gate=slice_dict["W_gate"].float(),
        W_up=slice_dict["W_up"].float(),
        W_down=slice_dict["W_down"].float(),
        R=align_map.R.float(),
        mu_A=align_map.mu_A.float(),
        mu_B=align_map.mu_B.float(),
        s_pull=float(align_map.s_pull),
        s_push=float(align_map.s_push),
        a_null_mean=slice_dict.get("a_null_mean", None),
        act_name=str(slice_dict.get("act_name", "silu")),
        d_act_A_full=int(slice_dict.get("d_act_A_full", slice_dict["W_gate"].shape[0])),
        neuron_indices=slice_dict.get("neuron_indices", None),
        post_ffn_norm_weight=slice_dict.get("post_ffn_norm_weight", None),
        post_ffn_norm_eps=slice_dict.get("post_ffn_norm_eps", None),
    )


def _select_wrong_subject_mapping(facts: Sequence[FactRecord], seed: int = 0) -> dict[str, str]:
    """Deterministically map each fact_id -> a DIFFERENT same-relation fact_id (derangement)."""
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for f in facts:
        by_rel[f.relation].append(f)
    mapping: dict[str, str] = {}
    all_ids = [f.fact_id for f in facts]
    for rel, grp in by_rel.items():
        if len(grp) >= 2:
            ordered = sorted(
                grp,
                key=lambda x: hashlib.sha256(f"wrong_subj|{seed}|{rel}|{x.fact_id}".encode("utf-8")).hexdigest(),
            )
            for i, f in enumerate(ordered):
                mapping[f.fact_id] = ordered[(i + 1) % len(ordered)].fact_id
        else:
            f = grp[0]
            other = next((fid for fid in all_ids if fid != f.fact_id), f.fact_id)
            mapping[f.fact_id] = other
    return mapping


def _build_graft_schedule_for_arm(
    recip_adapter: ModelAdapter,
    layer_pairs: Sequence[tuple[int, int]],
    *,
    arm: str,
    k: int | None,
    fact_selections_by_layer: dict[int, dict[str, Any]] | None,
    compact_bundle: dict[str, Any],
    full_bundle: dict[str, Any],
    h_mid_maps: dict[int, ProcrustesMap],
    shuffled_maps: dict[int, ProcrustesMap],
    rand_orth_maps: dict[int, ProcrustesMap],
    svd_cache_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    all_pos: bool,
    alpha: float = 1.0,
    delta_centered: bool = False,
    orth_seed: int = 0,
    random_seed_key: str = "default",
    record_write_norms: bool = False,
    iso_energy_targets: dict[int, torch.Tensor | float] | None = None,
) -> MultiLayerGraftSchedule:
    """Construct a MultiLayerGraftSchedule for any pre-registered Phase 2 arm."""
    hook_arm = "svd_matched_k" if arm == "svd_matched_k_top_sigma" else arm
    svd_sel_mode = "static_top_sigma" if arm == "svd_matched_k_top_sigma" else "static_jlens"
    needs_full = hook_arm in (
        "rot_hidden_q2pi",
        "svd_matched_rank_share",
        "svd_matched_k",
        "full_mlp_graft_add",
        "full_mlp_graft_replace",
        "random_k_neurons",
    )
    grafts: list[tuple[int, ParallelDonorGraft]] = []

    for l_A, l_B in layer_pairs:
        if hook_arm == "shuffled_R":
            amap = shuffled_maps[l_B]
        elif hook_arm == "random_orth_R":
            amap = rand_orth_maps[l_B]
        else:
            amap = h_mid_maps[l_B]

        src_bundle = full_bundle if needs_full else compact_bundle
        slice_dict = src_bundle["slices"][l_A]
        donor_slice = _make_donor_slice_from_bundle(slice_dict, amap)
        d_act_full = int(slice_dict["d_act_A_full"])
        k_eff = min(int(k), d_act_full) if k is not None else None

        sel_indices: torch.Tensor | None = None
        if hook_arm in ("native_topk_jlens", "wrong_subject_same_rel", "shuffled_R", "random_orth_R"):
            assert fact_selections_by_layer is not None
            # ParallelDonorGraft maps global donor neuron IDs through DonorSlice.neuron_indices internally!
            sel_indices = fact_selections_by_layer[l_A]["topk_jlens"][:k_eff]
        elif hook_arm == "native_topk_act":
            assert fact_selections_by_layer is not None
            sel_indices = fact_selections_by_layer[l_A]["topk_act_wnorm"][:k_eff]
        elif hook_arm == "rot_hidden_q2pi":
            assert fact_selections_by_layer is not None
            sel_indices = fact_selections_by_layer[l_A]["topk_rot_q2pi"][:k_eff]
        elif hook_arm in ("svd_matched_rank_share", "svd_matched_k"):
            if svd_sel_mode == "static_jlens":
                assert fact_selections_by_layer is not None
                sel_indices = fact_selections_by_layer[l_A]["topk_svd_jlens"]
            else:
                sel_indices = None  # static_top_sigma takes top singular values 0..k_svd-1
        elif hook_arm == "random_k_neurons":
            assert k_eff is not None
            gen = torch.Generator(device="cpu")
            gen.manual_seed(sha256_seed("phase2_random_k", l_A, d_act_full, k_eff, random_seed_key))
            sel_indices = torch.randperm(d_act_full, generator=gen)[:k_eff]
        elif hook_arm in ("full_mlp_graft_add", "full_mlp_graft_replace"):
            sel_indices = None

        tgt_norm = iso_energy_targets.get(l_B) if iso_energy_targets is not None else None
        graft = ParallelDonorGraft(
            donor_slice=donor_slice,
            arm=hook_arm,
            k=k_eff,
            selected_indices=sel_indices,
            alpha=alpha if hook_arm == "full_mlp_graft_add" else 1.0,
            all_pos=all_pos,
            delta_centered=delta_centered,
            orth_seed=orth_seed,
            svd_selection=svd_sel_mode,
            svd_space="donor",
            svd_cache=svd_cache_by_layer.get(l_A) if hook_arm in ("svd_matched_rank_share", "svd_matched_k") else None,
            iso_energy_target_norm=tgt_norm,
            record_write_norms=record_write_norms,
        )
        grafts.append((l_B, graft))

    return MultiLayerGraftSchedule(recip_adapter, grafts)


# ---------------------------------------------------------------------------
# Pass 1: Donor Bundle Export
# ---------------------------------------------------------------------------


def run_pass1_donor_export(
    *,
    donor_model: nn.Module,
    tok_A: Any,
    layer_pairs: Sequence[tuple[int, int]],
    fit_facts: Sequence[FactRecord],
    hmid_fit_facts: Sequence[FactRecord] | None = None,
    val_facts: Sequence[FactRecord],
    absent_facts: Sequence[FactRecord],
    neither_facts: Sequence[FactRecord],
    all_facts: Sequence[FactRecord],
    out_dir: Path,
    device: torch.device,
    k_max: int,
    orth_seed: int,
    swap_layer_A: int,
    max_bundle_mb: float = 512.0,
) -> dict[str, Any]:
    """Run Donor A only: extract POOL_FIT h_mid/h_out states, donor keys, J-lens attributions,
    save donor_full_mlp_cache.pt & donor_pass1_aux.pt FIRST (crash-safe for --resume!), then
    export donor_graft_bundle.pt.
    """
    t0 = time.perf_counter()
    adapter_A = inspect_model(donor_model, warn_on_post_norm=False)
    layers_A = sorted({la for la, _ in layer_pairs})
    hmid_pool = hmid_fit_facts if hmid_fit_facts is not None else fit_facts

    # 1. Donor POOL_FIT residual states: h_mid (pre_mlp) for Phase 2 graft, h_out for Plato's Key ref
    Z_A_hmid_fit = _extract_residual_matrix(
        donor_model, tok_A, hmid_pool, layers_A, site="pre_mlp", template="T0", pos_kind="last_subj", device=device
    )
    Z_A_hout_fit = _extract_residual_matrix(
        donor_model, tok_A, fit_facts, [swap_layer_A], site="layer_output", template="T0", pos_kind="last_subj", device=device
    )

    # 2. Donor h_out keys on TEST_TRULY_ABSENT + TEST_NEITHER_KNOWN (for platos_key_act_swap reference)
    eval_facts = list(absent_facts) + list(neither_facts)
    Z_A_hout_eval = _extract_residual_matrix(
        donor_model, tok_A, eval_facts, [swap_layer_A], site="layer_output", template="T0", pos_kind="last_subj", device=device
    )[swap_layer_A]
    donor_keys_by_fact = {f.fact_id: Z_A_hout_eval[i].cpu() for i, f in enumerate(eval_facts)}

    # 3. Null-subject baselines by relation strictly on T0
    target_facts = list(absent_facts) + list(neither_facts) + list(val_facts)
    target_rels = sorted({f.relation for f in target_facts})
    a_null_by_rel = _compute_null_baselines_by_relation(
        donor_model, tok_A, layers_A, target_rels, device=device, n_null=12
    )
    a_null_global: dict[int, torch.Tensor] = {
        l_A: torch.stack([a_null_by_rel[r][l_A] for r in target_rels], dim=0).mean(dim=0)
        for l_A in layers_A
    }

    # 4. Precompute W_down SVD once per donor layer in fp32
    svd_cache_A: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for l_A in layers_A:
        w = adapter_A.extract_dense_mlp_weights_fp32(l_A)["W_down"].cpu()
        svd_cache_A[l_A] = torch.linalg.svd(w, full_matrices=False)

    # 5. Donor-only J-lens + diagnostics strictly on T0 (ZERO recipient data ever touched!)
    cand_first_toks_by_rel = _collect_relation_first_token_candidates(tok_A, all_facts)
    per_fact_selections: dict[str, dict[int, dict[str, Any]]] = {}
    union_indices_by_layer: dict[int, set[int]] = {l_A: set() for l_A in layers_A}
    absent_full_attribs: list[dict[str, Any]] = []
    absent_ids_set = {f.fact_id for f in absent_facts}

    for fact in target_facts:
        prompt_t0, span_t0 = fact.get_prompt_and_span("T0")
        p_ids, a_ids = compute_teacher_forced_answer_ids(tok_A, prompt_t0, fact.obj)
        gold_tok = int(a_ids[0])
        cands = list(cand_first_toks_by_rel.get(fact.relation, []))
        if len([c for c in cands if c != gold_tok]) == 0:
            fallback = (gold_tok + 1) % max(4, adapter_A.vocab_size)
            cands.append(fallback)

        t_subj = locate_subject_last_token(tok_A, prompt_t0, fact.subj, char_span=span_t0)
        t_ans = len(p_ids) - 1
        positions = [t_subj, t_ans] if len(layers_A) >= 5 else [t_subj]

        res = compute_donor_jlens_attrib(
            adapter_A,
            input_ids=torch.tensor(p_ids, dtype=torch.long),
            gold_token_id=gold_tok,
            candidate_token_ids=cands,
            layers=layers_A,
            positions=positions,
            ans_pos=-1,
            a_null_by_layer=a_null_by_rel[fact.relation],
            compute_rot_q2pi=True,
            compute_svd=True,
            svd_cache_by_layer=svd_cache_A,
            orth_seed=orth_seed,
            top_k_max=k_max,
            aggregate_positions="max",
        )

        compact_fact_sel: dict[int, dict[str, Any]] = {}
        for l_A in layers_A:
            pl = res["per_layer"][l_A]
            tk_j = pl["topk_jlens"].long().cpu()
            tk_ja = pl["topk_jlens_abs"].long().cpu()
            tk_act = pl["topk_act_wnorm"].long().cpu()
            tk_dir = pl["topk_direct_unembed"].long().cpu() if pl["topk_direct_unembed"] is not None else None
            tk_rot = pl["topk_rot_q2pi"].long().cpu()
            tk_svd = pl["topk_svd_jlens"].long().cpu()
            compact_fact_sel[l_A] = {
                "topk_jlens": tk_j,
                "topk_jlens_abs": tk_ja,
                "topk_act_wnorm": tk_act,
                "topk_direct_unembed": tk_dir,
                "topk_rot_q2pi": tk_rot,
                "topk_svd_jlens": tk_svd,
                "margin_t0": float(res["margin"]),
            }
            for idx_t in (tk_j, tk_act):
                union_indices_by_layer[l_A].update(int(x) for x in idx_t.tolist())

        per_fact_selections[fact.fact_id] = compact_fact_sel
        if fact.fact_id in absent_ids_set:
            absent_full_attribs.append(
                {
                    "fact_id": fact.fact_id,
                    "per_layer": {
                        l_A: {
                            "attr_jlens": res["per_layer"][l_A]["attr_jlens"].half().cpu(),
                            "attr_act_wnorm": res["per_layer"][l_A]["attr_act_wnorm"].half().cpu(),
                            "attr_rot_q2pi": res["per_layer"][l_A]["attr_rot_q2pi"].half().cpu(),
                            "attr_svd_jlens": res["per_layer"][l_A]["attr_svd_jlens"].half().cpu(),
                        }
                        for l_A in layers_A
                    },
                }
            )

    selected_union_tensors = {
        l_A: torch.tensor(sorted(union_indices_by_layer[l_A]), dtype=torch.long)
        for l_A in layers_A
    }

    # 6. Save full-layer cache & aux FIRST (atomic, crash-safe so --resume NEVER redoes J-lens!)
    full_path = out_dir / "donor_full_mlp_cache.pt"
    full_bundle = export_donor_graft_bundle(
        adapter_A,
        layers=layers_A,
        selected_indices_by_layer=selected_union_tensors,
        a_null_by_layer=a_null_global,
        per_fact_selections=None,
        metadata={"purpose": "full_mlp_rot_svd_cache"},
        output_path=full_path,
        weight_dtype=torch.bfloat16,
        include_full_weights=True,
    )

    donor_aux_path = out_dir / "donor_pass1_aux.pt"
    donor_aux = {
        "Z_A_hmid_fit": Z_A_hmid_fit,
        "Z_A_hout_fit": Z_A_hout_fit,
        "donor_keys_by_fact": donor_keys_by_fact,
        "absent_full_attribs": absent_full_attribs,
        "svd_cache_A": svd_cache_A,
        "elapsed_sec": time.perf_counter() - t0,
    }
    atomic_save_torch(donor_aux_path, donor_aux)

    # 7. Export compact donor_graft_bundle.pt with configurable --max-bundle-mb (default 512 MB)
    #    so large multi-layer unions never crash after Pass 1 finishes!
    compact_path = out_dir / "donor_graft_bundle.pt"
    compact_bundle = export_donor_graft_bundle(
        adapter_A,
        layers=layers_A,
        selected_indices_by_layer=selected_union_tensors,
        a_null_by_layer=a_null_global,
        per_fact_selections=per_fact_selections,
        metadata={
            "donor_arch": adapter_A.arch,
            "n_fit": len(fit_facts),
            "n_val": len(val_facts),
            "n_absent": len(absent_facts),
            "n_neither": len(neither_facts),
            "layers_A": layers_A,
            "swap_layer_A": int(swap_layer_A),
            "k_max": int(k_max),
            "orth_seed": int(orth_seed),
            "max_bundle_mb": float(max_bundle_mb),
        },
        output_path=compact_path,
        weight_dtype=torch.bfloat16,
        include_full_weights=False,
        max_compact_mb=float(max_bundle_mb),
    )

    return {
        "compact_bundle_path": compact_path,
        "full_bundle_path": full_path,
        "donor_aux_path": donor_aux_path,
        "compact_bundle": compact_bundle,
        "full_bundle": full_bundle,
        "donor_aux": donor_aux,
    }


# ---------------------------------------------------------------------------
# Pass 2: Recipient Counterfactual Graft Sweep
# ---------------------------------------------------------------------------


def _evaluate_arm_regime2a(
    *,
    arm_id: str,
    arm: str,
    k: int | None,
    ematched: bool,
    pos_mode: str,
    recip_model: nn.Module,
    recip_adapter: ModelAdapter,
    tok_B: Any,
    layer_pairs: Sequence[tuple[int, int]],
    absent_facts: Sequence[FactRecord],
    neither_facts: Sequence[FactRecord],
    known_base_correct_by_rel: Mapping[str, list[FactRecord]],
    known_base_correct_all: Sequence[FactRecord],
    known_fallback_all: Sequence[FactRecord],
    base_absent_t1: dict[str, dict[str, Any]],
    base_absent_t0: dict[str, dict[str, Any]],
    base_neither_t1: dict[str, dict[str, Any]],
    base_known_t1: dict[str, dict[str, Any]],
    absent_t1_caches: dict[str, PrefixForkCache],
    neither_t1_caches: dict[str, PrefixForkCache],
    known_t1_caches: dict[str, PrefixForkCache],
    wiki_caches: Sequence[PrefixForkCache],
    wiki_input_ids: Sequence[torch.Tensor],
    compact_bundle: dict[str, Any],
    full_bundle: dict[str, Any],
    h_mid_maps: dict[int, ProcrustesMap],
    shuffled_maps: dict[int, ProcrustesMap],
    rand_orth_maps: dict[int, ProcrustesMap],
    h_out_map: ProcrustesMap,
    swap_layer_B: int,
    donor_keys_by_fact: dict[str, torch.Tensor],
    svd_cache_A: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    wrong_subj_map: dict[str, str],
    high_purity_ids: set[str],
    ref_norms_absent_t1: dict[str, dict[int, torch.Tensor]] | None,
    ref_norms_absent_t0: dict[str, dict[int, torch.Tensor]] | None,
    ref_norms_neither_t1: dict[str, dict[int, torch.Tensor]] | None,
    ref_norms_known_t1: dict[str, dict[int, torch.Tensor]] | None,
    ref_norms_wiki_scalar: dict[int, float] | None,
    alpha: float,
    delta_centered: bool,
    orth_seed: int,
    n_ret: int,
    dryrun_synthetic: bool,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    """Run Regime 2A (per-fact m=1) evaluation for one arm across all 3 Viability Dashboard axes."""
    t0 = time.perf_counter()
    all_pos = pos_mode == "all_pos"
    min_l_B = min(lb for _, lb in layer_pairs)
    per_fact_sel = compact_bundle["per_fact_selections"]
    record_ref = (arm == "native_topk_jlens") and (not ematched)

    rec_absent_t1_norms: dict[str, dict[int, torch.Tensor]] = {}
    rec_absent_t0_norms: dict[str, dict[int, torch.Tensor]] = {}
    rec_neither_norms: dict[str, dict[int, torch.Tensor]] = {}
    rec_known_norms: dict[str, dict[int, torch.Tensor]] = {}
    rec_wiki_scalars: dict[int, list[float]] = {lb: [] for _, lb in layer_pairs}

    acc_multi_t1_arr: list[int] = []
    acc_top1_t1_arr: list[int] = []
    delta_logp_t1_arr: list[float] = []
    acc_multi_t0_arr: list[int] = []
    delta_logp_t0_arr: list[float] = []
    ans_unseen_arr: list[int] = []
    rank_gt_5_arr: list[int] = []
    rel_arr: list[str] = []
    rel_type_arr: list[str] = []
    cluster_arr: list[str] = []
    fact_id_arr: list[str] = []
    samples_out: list[dict[str, Any]] = []

    def _make_sched_or_swap(
        sel_fact_id: str,
        seed_tag: str,
        iso_targets: dict[int, torch.Tensor | float] | None,
        for_fact: FactRecord,
        template_for_swap: str,
    ) -> tuple[MultiLayerGraftSchedule | None, ResidualKeySwapHook | None, int | None]:
        prompt_str, span = for_fact.get_prompt_and_span(template_for_swap)
        pos_subj = locate_subject_last_token(tok_B, prompt_str, for_fact.subj, char_span=span)
        if arm == "platos_key_act_swap":
            z_A = donor_keys_by_fact[sel_fact_id]
            z_hat_B = map_key(z_A, h_out_map, mode="pk")
            swap_h = ResidualKeySwapHook(
                recip_adapter,
                layer_idx=swap_layer_B,
                z_hat_B=z_hat_B,
                positions=pos_subj,
                all_pos=False,
                site="layer_output",
            )
            return None, swap_h, pos_subj

        sched = _build_graft_schedule_for_arm(
            recip_adapter,
            layer_pairs,
            arm=arm,
            k=k,
            fact_selections_by_layer=per_fact_sel.get(sel_fact_id),
            compact_bundle=compact_bundle,
            full_bundle=full_bundle,
            h_mid_maps=h_mid_maps,
            shuffled_maps=shuffled_maps,
            rand_orth_maps=rand_orth_maps,
            svd_cache_by_layer=svd_cache_A,
            all_pos=all_pos,
            alpha=alpha,
            delta_centered=delta_centered,
            orth_seed=orth_seed,
            random_seed_key=seed_tag,
            record_write_norms=record_ref,
            iso_energy_targets=iso_targets if ematched else None,
        )
        return sched, None, pos_subj

    # 1. Evaluate TEST_TRULY_ABSENT on T1 (primary) & T0 (diagnostic — also iso-energy matched when ematched!)
    svd_meta_sample: dict[str, Any] | None = None
    graft_param_count_total = 0
    for fact in absent_facts:
        sel_fid = wrong_subj_map[fact.fact_id] if arm == "wrong_subject_same_rel" else fact.fact_id
        iso_t1 = ref_norms_absent_t1.get(fact.fact_id) if (ematched and ref_norms_absent_t1) else None
        sched, swap_h, pos_t1 = _make_sched_or_swap(sel_fid, f"abs_{fact.fact_id}", iso_t1, fact, "T1")
        if sched is not None and graft_param_count_total == 0:
            diag = sched.get_diagnostics()
            graft_param_count_total = int(diag["total_graft_params"])
            for _, ld in diag["per_layer"].items():
                if "svd_meta" in ld:
                    svd_meta_sample = ld["svd_meta"]
                    break

        r_t1 = _score_fact_with_graft_or_base(
            recip_model,
            tok_B,
            fact,
            template="T1",
            device=device,
            graft_schedule=sched,
            key_swap_hook=swap_h,
            prefix_cache=absent_t1_caches.get(fact.fact_id),
            start_layer=min_l_B,
            max_new_tokens=8,
            pos_gated_positions=None if all_pos else pos_t1,
        )
        if record_ref and r_t1["recorded_write_norms"]:
            rec_absent_t1_norms[fact.fact_id] = r_t1["recorded_write_norms"]

        # T0 diagnostic: apply realized T0 iso-energy targets when ematched!
        iso_t0 = ref_norms_absent_t0.get(fact.fact_id) if (ematched and ref_norms_absent_t0) else None
        if sched is not None:
            sched.set_iso_energy_targets(iso_t0 if ematched else None)
            sched.set_record_write_norms(record_ref)
        prompt_t0, span_t0 = fact.get_prompt_and_span("T0")
        pos_t0 = locate_subject_last_token(tok_B, prompt_t0, fact.subj, char_span=span_t0)
        if swap_h is not None:
            swap_h = ResidualKeySwapHook(
                recip_adapter,
                layer_idx=swap_layer_B,
                z_hat_B=map_key(donor_keys_by_fact[sel_fid], h_out_map, mode="pk"),
                positions=pos_t0,
                all_pos=False,
                site="layer_output",
            )
        r_t0 = _score_fact_with_graft_or_base(
            recip_model,
            tok_B,
            fact,
            template="T0",
            device=device,
            graft_schedule=sched,
            key_swap_hook=swap_h,
            max_new_tokens=8,
            pos_gated_positions=None if all_pos else pos_t0,
        )
        if record_ref and r_t0["recorded_write_norms"]:
            rec_absent_t0_norms[fact.fact_id] = r_t0["recorded_write_norms"]

        base_lp_t1 = base_absent_t1[fact.fact_id]["logp_norm"]
        base_lp_t0 = base_absent_t0[fact.fact_id]["logp_norm"]
        dlp_t1 = float(r_t1["logp_norm"] - base_lp_t1)
        dlp_t0 = float(r_t0["logp_norm"] - base_lp_t0)

        is_rank_gt5 = fact.fact_id in high_purity_ids
        is_unseen = bool(not fact.ans_seen_in_fit)

        acc_multi_t1_arr.append(int(r_t1["acc_multi"]))
        acc_top1_t1_arr.append(int(r_t1["acc_top1"]))
        delta_logp_t1_arr.append(dlp_t1)
        acc_multi_t0_arr.append(int(r_t0["acc_multi"]))
        delta_logp_t0_arr.append(dlp_t0)
        ans_unseen_arr.append(int(is_unseen))
        rank_gt_5_arr.append(int(is_rank_gt5))
        rel_arr.append(fact.relation)
        rel_type_arr.append(fact.relation_type)
        cluster_arr.append(normalize_text_nfkc(fact.obj))
        fact_id_arr.append(fact.fact_id)

        samples_out.append(
            {
                "arm_id": arm_id,
                "stratum": "TEST_TRULY_ABSENT",
                "fact_id": fact.fact_id,
                "relation": fact.relation,
                "relation_type": fact.relation_type,
                "subject": fact.subj,
                "gold_obj": fact.obj,
                "prompt_t1": fact.prompts["T1"],
                "base_gen_t1": base_absent_t1[fact.fact_id]["generated_text"],
                "graft_gen_t1": r_t1["generated_text"],
                "acc_multi_t1": bool(r_t1["acc_multi"]),
                "acc_top1_t1": bool(r_t1["acc_top1"]),
                "delta_logp_t1": dlp_t1,
                "acc_multi_t0": bool(r_t0["acc_multi"]),
                "delta_logp_t0": dlp_t0,
                "ans_unseen_in_fit": is_unseen,
                "rank_gt_5": is_rank_gt5,
            }
        )

    # 2. Evaluate falsifier TEST_NEITHER_KNOWN on T1
    neither_acc_t1: list[int] = []
    neither_dlp_t1: list[float] = []
    for fact in neither_facts:
        sel_fid = wrong_subj_map.get(fact.fact_id, fact.fact_id) if arm == "wrong_subject_same_rel" else fact.fact_id
        iso_t = ref_norms_neither_t1.get(fact.fact_id) if (ematched and ref_norms_neither_t1) else None
        sched, swap_h, pos_t1 = _make_sched_or_swap(sel_fid, f"nei_{fact.fact_id}", iso_t, fact, "T1")
        r_n = _score_fact_with_graft_or_base(
            recip_model,
            tok_B,
            fact,
            template="T1",
            device=device,
            graft_schedule=sched,
            key_swap_hook=swap_h,
            prefix_cache=neither_t1_caches.get(fact.fact_id),
            start_layer=min_l_B,
            max_new_tokens=8,
            pos_gated_positions=None if all_pos else pos_t1,
        )
        if record_ref and r_n["recorded_write_norms"]:
            rec_neither_norms[fact.fact_id] = r_n["recorded_write_norms"]
        dlp_n = float(r_n["logp_norm"] - base_neither_t1[fact.fact_id]["logp_norm"])
        neither_acc_t1.append(int(r_n["acc_multi"]))
        neither_dlp_t1.append(dlp_n)
        samples_out.append(
            {
                "arm_id": arm_id,
                "stratum": "TEST_NEITHER_KNOWN",
                "fact_id": fact.fact_id,
                "relation": fact.relation,
                "relation_type": fact.relation_type,
                "subject": fact.subj,
                "gold_obj": fact.obj,
                "prompt_t1": fact.prompts["T1"],
                "base_gen_t1": base_neither_t1[fact.fact_id]["generated_text"],
                "graft_gen_t1": r_n["generated_text"],
                "acc_multi_t1": bool(r_n["acc_multi"]),
                "acc_top1_t1": bool(r_n["acc_top1"]),
                "delta_logp_t1": dlp_n,
            }
        )

    # 3. Evaluate Known-Fact Retention (Ret_same_rel strictly against mounted fact's relation,
    #    Ret_other_rel against other relations, strictly over base-correct known facts!) & KL_wiki
    probe_absent = _stratified_shuffle_cap(absent_facts, min(8, len(absent_facts)), f"ret_probes_{orth_seed}")
    use_base_correct_pool = len(known_base_correct_all) > 0
    if (not use_base_correct_pool) and (not dryrun_synthetic):
        raise RuntimeError(
            "Zero base-correct known facts on T1 for Ret_known evaluation! Verify recipient accuracy / Phase 0 strata."
        )
    ret_pool_all = list(known_base_correct_all) if use_base_correct_pool else list(known_fallback_all)
    ret_pool_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for kf in ret_pool_all:
        ret_pool_by_rel[kf.relation].append(kf)

    n_probes = max(1, len(probe_absent))
    per_probe_same = max(1, (n_ret // 2) // n_probes)
    per_probe_other = max(1, (n_ret // 2) // n_probes)

    ret_same_retained = 0
    ret_same_total = 0
    ret_other_retained = 0
    ret_other_total = 0
    abs_dlp_same_list: list[float] = []
    abs_dlp_other_list: list[float] = []
    abs_dlp_known_list: list[float] = []
    kl_wiki_vals: list[float] = []

    for p_idx, p_fact in enumerate(probe_absent):
        sel_fid = wrong_subj_map[p_fact.fact_id] if arm == "wrong_subject_same_rel" else p_fact.fact_id
        # Strictly same relation as the mounted fact p_fact vs strictly other relations!
        same_cands = _stratified_shuffle_cap(
            ret_pool_by_rel.get(p_fact.relation, []), per_probe_same, f"ret_same_{p_fact.fact_id}"
        )
        other_cands = _stratified_shuffle_cap(
            [kf for kf in ret_pool_all if kf.relation != p_fact.relation], per_probe_other, f"ret_other_{p_fact.fact_id}"
        )

        for is_same_rel, cands_group in ((True, same_cands), (False, other_cands)):
            for kf in cands_group:
                key_pair = f"{p_fact.fact_id}::{kf.fact_id}"
                iso_k = ref_norms_known_t1.get(key_pair) if (ematched and ref_norms_known_t1) else None
                sched_k, swap_k, pos_k = _make_sched_or_swap(sel_fid, f"ret_{key_pair}", iso_k, kf, "T1")
                r_k = _score_fact_with_graft_or_base(
                    recip_model,
                    tok_B,
                    kf,
                    template="T1",
                    device=device,
                    graft_schedule=sched_k,
                    key_swap_hook=swap_k,
                    prefix_cache=known_t1_caches.get(kf.fact_id),
                    start_layer=min_l_B,
                    max_new_tokens=8,
                    pos_gated_positions=None if all_pos else pos_k,
                )
                if record_ref and r_k["recorded_write_norms"]:
                    rec_known_norms[key_pair] = r_k["recorded_write_norms"]

                adlp = abs(float(r_k["logp_norm"] - base_known_t1[kf.fact_id]["logp_norm"]))
                abs_dlp_known_list.append(adlp)
                if is_same_rel:
                    abs_dlp_same_list.append(adlp)
                    if use_base_correct_pool:
                        ret_same_total += 1
                        ret_same_retained += int(bool(r_k["acc_multi"]))
                else:
                    abs_dlp_other_list.append(adlp)
                    if use_base_correct_pool:
                        ret_other_total += 1
                        ret_other_retained += int(bool(r_k["acc_multi"]))

        # WikiText KL slice for this probe graft
        sub_wiki_idx = [w_i for w_i in range(len(wiki_caches)) if w_i % n_probes == p_idx]
        if sub_wiki_idx:
            iso_w = ref_norms_wiki_scalar if (ematched and ref_norms_wiki_scalar) else None
            if arm == "platos_key_act_swap":
                z_hat_B = map_key(donor_keys_by_fact[sel_fid], h_out_map, mode="pk")
                swap_w = ResidualKeySwapHook(
                    recip_adapter,
                    layer_idx=swap_layer_B,
                    z_hat_B=z_hat_B,
                    positions=1,
                    all_pos=False,
                    site="layer_output",
                )
                sched_w = None
            else:
                swap_w = None
                sched_w = _build_graft_schedule_for_arm(
                    recip_adapter,
                    layer_pairs,
                    arm=arm,
                    k=k,
                    fact_selections_by_layer=per_fact_sel.get(sel_fid),
                    compact_bundle=compact_bundle,
                    full_bundle=full_bundle,
                    h_mid_maps=h_mid_maps,
                    shuffled_maps=shuffled_maps,
                    rand_orth_maps=rand_orth_maps,
                    svd_cache_by_layer=svd_cache_A,
                    all_pos=all_pos,
                    alpha=alpha,
                    delta_centered=delta_centered,
                    orth_seed=orth_seed,
                    random_seed_key=f"wiki_{p_fact.fact_id}",
                    record_write_norms=record_ref,
                    iso_energy_targets=iso_w,
                )
            kl_val = _compute_kl_wiki_fp32(
                recip_model,
                [wiki_caches[i] for i in sub_wiki_idx],
                start_layer=min_l_B,
                graft_schedule=sched_w,
                key_swap_hook=swap_w,
                wiki_input_ids=[wiki_input_ids[i] for i in sub_wiki_idx],
            )
            kl_wiki_vals.append(kl_val)
            if record_ref and sched_w is not None:
                wn = sched_w.get_recorded_write_norms()
                for lb, t in wn.items():
                    rec_wiki_scalars[lb].append(float(t.mean().item()))

    # Compute exact aggregate dashboard metrics (Ret_known strictly in [0.0, 1.0]!)
    n_abs = len(absent_facts)
    acc_t1_np = np.asarray(acc_multi_t1_arr, dtype=np.float64)
    acc_top1_np = np.asarray(acc_top1_t1_arr, dtype=np.float64)
    dlp_t1_np = np.asarray(delta_logp_t1_arr, dtype=np.float64)
    acc_t0_np = np.asarray(acc_multi_t0_arr, dtype=np.float64)
    unseen_mask = np.asarray(ans_unseen_arr, dtype=np.bool_)
    rk5_mask = np.asarray(rank_gt_5_arr, dtype=np.bool_)
    type1_mask = np.asarray([rt == "Type-I" for rt in rel_type_arr], dtype=np.bool_)

    if use_base_correct_pool:
        ret_mode = "exact_base_correct_retention"
        ret_same_rel = float(ret_same_retained / ret_same_total) if ret_same_total > 0 else 1.0
        ret_other_rel = float(ret_other_retained / ret_other_total) if ret_other_total > 0 else 1.0
        tot_ret_n = ret_same_total + ret_other_total
        ret_known = float((ret_same_retained + ret_other_retained) / tot_ret_n) if tot_ret_n > 0 else 1.0
    else:
        # ONLY reachable in --dryrun-synthetic where random-weight models have 0% base accuracy
        ret_mode = "synthetic_logp_stability_proxy"
        ret_same_rel = float(max(0.0, 1.0 - min(1.0, float(np.mean(abs_dlp_same_list)) if abs_dlp_same_list else 0.0)))
        ret_other_rel = float(max(0.0, 1.0 - min(1.0, float(np.mean(abs_dlp_other_list)) if abs_dlp_other_list else 0.0)))
        ret_known = 0.5 * (ret_same_rel + ret_other_rel)

    kl_wiki = float(np.mean(kl_wiki_vals)) if kl_wiki_vals else 0.0
    mean_dlp_absent = float(dlp_t1_np.mean()) if n_abs > 0 else 0.0
    mean_abs_dlp_known = float(np.mean(abs_dlp_known_list)) if abs_dlp_known_list else 0.0
    s_off = float(mean_abs_dlp_known / max(mean_dlp_absent, 1e-4))
    viability_gate = gate_viability_floor(ret_known, kl_wiki, ret_same_rel=ret_same_rel)

    summary = {
        "arm_id": arm_id,
        "regime": "2A",
        "m_facts": 1,
        "arm": arm,
        "k": k,
        "ematched": bool(ematched),
        "t0_ematched": bool(ematched),
        "pos_mode": pos_mode,
        "alpha": float(alpha),
        "delta_centered": bool(delta_centered),
        "n_absent": n_abs,
        "n_neither": len(neither_facts),
        "n_known_eval_same": len(abs_dlp_same_list),
        "n_known_eval_other": len(abs_dlp_other_list),
        "graft_param_count": graft_param_count_total,
        "svd_meta": svd_meta_sample,
        "acc_multi_t1": float(acc_t1_np.mean()) if n_abs > 0 else 0.0,
        "acc_top1_t1": float(acc_top1_np.mean()) if n_abs > 0 else 0.0,
        "delta_logp_t1": mean_dlp_absent,
        "acc_multi_t0": float(acc_t0_np.mean()) if n_abs > 0 else 0.0,
        "delta_logp_t0": float(np.mean(delta_logp_t0_arr)) if n_abs > 0 else 0.0,
        "subgroups": {
            "ans_unseen_in_fit": {
                "n": int(unseen_mask.sum()),
                "acc_multi_t1": float(acc_t1_np[unseen_mask].mean()) if unseen_mask.any() else None,
                "delta_logp_t1": float(dlp_t1_np[unseen_mask].mean()) if unseen_mask.any() else None,
            },
            "ans_seen_in_fit": {
                "n": int((~unseen_mask).sum()),
                "acc_multi_t1": float(acc_t1_np[~unseen_mask].mean()) if (~unseen_mask).any() else None,
                "delta_logp_t1": float(dlp_t1_np[~unseen_mask].mean()) if (~unseen_mask).any() else None,
            },
            "high_purity_rank_gt_5": {
                "n": int(rk5_mask.sum()),
                "acc_multi_t1": float(acc_t1_np[rk5_mask].mean()) if rk5_mask.any() else None,
                "delta_logp_t1": float(dlp_t1_np[rk5_mask].mean()) if rk5_mask.any() else None,
            },
            "type_I": {
                "n": int(type1_mask.sum()),
                "acc_multi_t1": float(acc_t1_np[type1_mask].mean()) if type1_mask.any() else None,
                "delta_logp_t1": float(dlp_t1_np[type1_mask].mean()) if type1_mask.any() else None,
            },
            "type_II": {
                "n": int((~type1_mask).sum()),
                "acc_multi_t1": float(acc_t1_np[~type1_mask].mean()) if (~type1_mask).any() else None,
                "delta_logp_t1": float(dlp_t1_np[~type1_mask].mean()) if (~type1_mask).any() else None,
            },
        },
        "falsifier_neither_known": {
            "n": len(neither_facts),
            "acc_multi_t1": float(np.mean(neither_acc_t1)) if neither_acc_t1 else 0.0,
            "delta_logp_t1": float(np.mean(neither_dlp_t1)) if neither_dlp_t1 else 0.0,
        },
        "viability": {
            "ret_metric_mode": ret_mode,
            "ret_known": ret_known,
            "ret_same_rel": ret_same_rel,
            "ret_other_rel": ret_other_rel,
            "kl_wiki": kl_wiki,
            "mean_abs_delta_logp_known": mean_abs_dlp_known,
            "s_off": s_off,
            "gate": viability_gate.to_dict(),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    per_fact_npz = {
        "acc_multi_t1": np.asarray(acc_multi_t1_arr, dtype=np.int8),
        "acc_top1_t1": np.asarray(acc_top1_t1_arr, dtype=np.int8),
        "delta_logp_t1": np.asarray(delta_logp_t1_arr, dtype=np.float32),
        "acc_multi_t0": np.asarray(acc_multi_t0_arr, dtype=np.int8),
        "delta_logp_t0": np.asarray(delta_logp_t0_arr, dtype=np.float32),
        "ans_unseen_in_fit": np.asarray(ans_unseen_arr, dtype=np.int8),
        "rank_gt_5": np.asarray(rank_gt_5_arr, dtype=np.int8),
        "acc_multi_neither": np.asarray(neither_acc_t1, dtype=np.int8),
        "delta_logp_neither": np.asarray(neither_dlp_t1, dtype=np.float32),
        "relations": np.asarray(rel_arr, dtype="<U32"),
        "relation_types": np.asarray(rel_type_arr, dtype="<U12"),
        "clusters": np.asarray(cluster_arr, dtype="<U64"),
        "fact_ids": np.asarray(fact_id_arr, dtype="<U64"),
    }

    ref_payload = {
        "absent_t1": rec_absent_t1_norms,
        "absent_t0": rec_absent_t0_norms,
        "neither_t1": rec_neither_norms,
        "known_t1": rec_known_norms,
        "wiki_scalar": {
            lb: float(np.mean(vs)) if vs else 1.0 for lb, vs in rec_wiki_scalars.items()
        },
    }
    return summary, per_fact_npz, samples_out, ref_payload


def _evaluate_arm_regime2b(
    *,
    arm_id: str,
    arm: str,
    m_facts: int,
    k_budget: int,
    pos_mode: str,
    recip_model: nn.Module,
    recip_adapter: ModelAdapter,
    tok_B: Any,
    layer_pairs: Sequence[tuple[int, int]],
    batch_facts: Sequence[FactRecord],
    batch_attribs: Sequence[dict[str, Any]],
    known_base_correct_all: Sequence[FactRecord],
    known_fallback_all: Sequence[FactRecord],
    base_absent_t1: dict[str, dict[str, Any]],
    base_known_t1: dict[str, dict[str, Any]],
    absent_t1_caches: dict[str, PrefixForkCache],
    known_t1_caches: dict[str, PrefixForkCache],
    wiki_caches: Sequence[PrefixForkCache],
    wiki_input_ids: Sequence[torch.Tensor],
    full_bundle: dict[str, Any],
    h_mid_maps: dict[int, ProcrustesMap],
    shuffled_maps: dict[int, ProcrustesMap],
    rand_orth_maps: dict[int, ProcrustesMap],
    svd_cache_A: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    alpha: float,
    delta_centered: bool,
    orth_seed: int,
    n_ret: int,
    dryrun_synthetic: bool,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Run Regime 2B (static multi-fact subnetwork mounted simultaneously for m stratified facts)."""
    t0 = time.perf_counter()
    all_pos = pos_mode == "all_pos"
    layers_A = [la for la, _ in layer_pairs]
    min_l_B = min(lb for _, lb in layer_pairs)

    metric_map = {
        "native_topk_jlens": "attr_jlens",
        "shuffled_R": "attr_jlens",
        "random_orth_R": "attr_jlens",
        "native_topk_act": "attr_act_wnorm",
        "rot_hidden_q2pi": "attr_rot_q2pi",
        "svd_matched_rank_share": "attr_svd_jlens",
        "svd_matched_k": "attr_svd_jlens",
    }
    agg_sel_by_layer: dict[int, dict[str, Any]] = {}
    if arm in metric_map:
        metric = metric_map[arm]
        agg_idx = aggregate_batch_attrib(batch_attribs, layers=layers_A, k=k_budget, metric=metric, mode="mean")
        key_name = {
            "attr_jlens": "topk_jlens",
            "attr_act_wnorm": "topk_act_wnorm",
            "attr_rot_q2pi": "topk_rot_q2pi",
            "attr_svd_jlens": "topk_svd_jlens",
        }[metric]
        for l_A in layers_A:
            agg_sel_by_layer[l_A] = {key_name: agg_idx[l_A]}

    sched = _build_graft_schedule_for_arm(
        recip_adapter,
        layer_pairs,
        arm=arm,
        k=k_budget if arm not in ("full_mlp_graft_add", "full_mlp_graft_replace") else None,
        fact_selections_by_layer=agg_sel_by_layer if agg_sel_by_layer else None,
        compact_bundle=full_bundle,
        full_bundle=full_bundle,
        h_mid_maps=h_mid_maps,
        shuffled_maps=shuffled_maps,
        rand_orth_maps=rand_orth_maps,
        svd_cache_by_layer=svd_cache_A,
        all_pos=all_pos,
        alpha=alpha,
        delta_centered=delta_centered,
        orth_seed=orth_seed,
        random_seed_key=f"r2b_m{m_facts}_k{k_budget}",
    )

    acc_t1: list[int] = []
    top1_t1: list[int] = []
    dlp_t1: list[float] = []
    rels: list[str] = []
    clusters: list[str] = []
    fids: list[str] = []
    samples: list[dict[str, Any]] = []

    for fact in batch_facts:
        prompt, span = fact.get_prompt_and_span("T1")
        pos_t1 = locate_subject_last_token(tok_B, prompt, fact.subj, char_span=span)
        res = _score_fact_with_graft_or_base(
            recip_model,
            tok_B,
            fact,
            template="T1",
            device=device,
            graft_schedule=sched,
            prefix_cache=absent_t1_caches.get(fact.fact_id),
            start_layer=min_l_B,
            max_new_tokens=8,
            pos_gated_positions=None if all_pos else pos_t1,
        )
        dlp = float(res["logp_norm"] - base_absent_t1[fact.fact_id]["logp_norm"])
        acc_t1.append(int(res["acc_multi"]))
        top1_t1.append(int(res["acc_top1"]))
        dlp_t1.append(dlp)
        rels.append(fact.relation)
        clusters.append(normalize_text_nfkc(fact.obj))
        fids.append(fact.fact_id)
        samples.append(
            {
                "arm_id": arm_id,
                "regime": "2B",
                "m_facts": len(batch_facts),
                "stratum": "TEST_TRULY_ABSENT",
                "fact_id": fact.fact_id,
                "relation": fact.relation,
                "subject": fact.subj,
                "gold_obj": fact.obj,
                "prompt_t1": prompt,
                "base_gen_t1": base_absent_t1[fact.fact_id]["generated_text"],
                "graft_gen_t1": res["generated_text"],
                "acc_multi_t1": bool(res["acc_multi"]),
                "delta_logp_t1": dlp,
            }
        )

    # Known retention strictly over base-correct facts partitioned against mounted batch relations
    use_base_correct_pool = len(known_base_correct_all) > 0
    if (not use_base_correct_pool) and (not dryrun_synthetic):
        raise RuntimeError("Zero base-correct known facts on T1 for Regime 2B Ret_known evaluation!")
    ret_pool = list(known_base_correct_all) if use_base_correct_pool else list(known_fallback_all)
    batch_rels = {f.relation for f in batch_facts}
    half_ret = max(1, n_ret // 2)
    same_rel_known = _stratified_shuffle_cap([kf for kf in ret_pool if kf.relation in batch_rels], half_ret, f"r2b_same_{arm_id}")
    other_rel_known = _stratified_shuffle_cap([kf for kf in ret_pool if kf.relation not in batch_rels], half_ret, f"r2b_other_{arm_id}")

    same_retained = same_total = other_retained = other_total = 0
    abs_dlp_same: list[float] = []
    abs_dlp_other: list[float] = []
    abs_dlp_known: list[float] = []

    for is_same_rel, group in ((True, same_rel_known), (False, other_rel_known)):
        for kf in group:
            prompt_k, span_k = kf.get_prompt_and_span("T1")
            pos_k = locate_subject_last_token(tok_B, prompt_k, kf.subj, char_span=span_k)
            rk = _score_fact_with_graft_or_base(
                recip_model,
                tok_B,
                kf,
                template="T1",
                device=device,
                graft_schedule=sched,
                prefix_cache=known_t1_caches.get(kf.fact_id),
                start_layer=min_l_B,
                max_new_tokens=8,
                pos_gated_positions=None if all_pos else pos_k,
            )
            adlp_k = abs(float(rk["logp_norm"] - base_known_t1[kf.fact_id]["logp_norm"]))
            abs_dlp_known.append(adlp_k)
            if is_same_rel:
                abs_dlp_same.append(adlp_k)
                if use_base_correct_pool:
                    same_total += 1
                    same_retained += int(bool(rk["acc_multi"]))
            else:
                abs_dlp_other.append(adlp_k)
                if use_base_correct_pool:
                    other_total += 1
                    other_retained += int(bool(rk["acc_multi"]))

    kl_wiki = _compute_kl_wiki_fp32(
        recip_model,
        wiki_caches,
        start_layer=min_l_B,
        graft_schedule=sched,
        wiki_input_ids=wiki_input_ids,
    )

    if use_base_correct_pool:
        ret_mode = "exact_base_correct_retention"
        ret_same = float(same_retained / same_total) if same_total > 0 else 1.0
        ret_other = float(other_retained / other_total) if other_total > 0 else 1.0
        tot_n = same_total + other_total
        ret_known = float((same_retained + other_retained) / tot_n) if tot_n > 0 else 1.0
    else:
        ret_mode = "synthetic_logp_stability_proxy"
        ret_same = float(max(0.0, 1.0 - min(1.0, float(np.mean(abs_dlp_same)) if abs_dlp_same else 0.0)))
        ret_other = float(max(0.0, 1.0 - min(1.0, float(np.mean(abs_dlp_other)) if abs_dlp_other else 0.0)))
        ret_known = 0.5 * (ret_same + ret_other)

    mean_dlp = float(np.mean(dlp_t1)) if dlp_t1 else 0.0
    mean_abs_k = float(np.mean(abs_dlp_known)) if abs_dlp_known else 0.0
    s_off = float(mean_abs_k / max(mean_dlp, 1e-4))
    viability_gate = gate_viability_floor(ret_known, kl_wiki, ret_same_rel=ret_same)

    summary = {
        "arm_id": arm_id,
        "regime": "2B",
        "m_facts": len(batch_facts),
        "m_requested": int(m_facts),
        "arm": arm,
        "k": int(k_budget),
        "ematched": False,
        "pos_mode": pos_mode,
        "alpha": float(alpha),
        "n_absent": len(batch_facts),
        "graft_param_count": int(sched.get_diagnostics()["total_graft_params"]),
        "acc_multi_t1": float(np.mean(acc_t1)) if acc_t1 else 0.0,
        "acc_top1_t1": float(np.mean(top1_t1)) if top1_t1 else 0.0,
        "delta_logp_t1": mean_dlp,
        "viability": {
            "ret_metric_mode": ret_mode,
            "ret_known": ret_known,
            "ret_same_rel": ret_same,
            "ret_other_rel": ret_other,
            "kl_wiki": kl_wiki,
            "mean_abs_delta_logp_known": mean_abs_k,
            "s_off": s_off,
            "gate": viability_gate.to_dict(),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    per_fact_npz = {
        "acc_multi_t1": np.asarray(acc_t1, dtype=np.int8),
        "acc_top1_t1": np.asarray(top1_t1, dtype=np.int8),
        "delta_logp_t1": np.asarray(dlp_t1, dtype=np.float32),
        "relations": np.asarray(rels, dtype="<U32"),
        "clusters": np.asarray(clusters, dtype="<U64"),
        "fact_ids": np.asarray(fids, dtype="<U64"),
    }
    return summary, per_fact_npz, samples


# ---------------------------------------------------------------------------
# Phase 0 Artifact Loader (Exact Schema Parity with run_phase0.py!)
# ---------------------------------------------------------------------------


def _load_phase0_artifacts(
    phase0_dir: Path,
    *,
    allow_failed_phase0: bool = False,
    dryrun_synthetic: bool = False,
) -> dict[str, Any]:
    """Load exact Phase 0 schema from run_phase0.py — fails loudly on missing/mismatched keys."""
    summary_path = phase0_dir / "phase0_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"phase0_summary.json not found in --phase0-dir={phase0_dir}")
    p0 = load_json(summary_path)

    if (not dryrun_synthetic) and (not allow_failed_phase0):
        p0_verdict = p0.get("phase0_verdict", {}).get("verdict")
        if p0_verdict != "PASS":
            raise RuntimeError(
                f"Phase 0 hard stop-gate verdict is {p0_verdict!r} "
                f"(failed={p0.get('phase0_verdict', {}).get('failed_gates')}). "
                "Pass --allow-failed-phase0 only for explicit debugging."
            )

    pfit = p0.get("procrustes_fit")
    if not isinstance(pfit, Mapping) or "best_l_A" not in pfit or "best_l_B" not in pfit:
        raise KeyError(
            f"phase0_summary.json at {summary_path} missing required `procrustes_fit.best_l_A` / `best_l_B` keys!"
        )
    best_pair = (int(pfit["best_l_A"]), int(pfit["best_l_B"]))

    facts_path = phase0_dir / "facts_filtered.jsonl"
    per_fact_path = phase0_dir / "phase0_per_fact.npz"
    if not facts_path.is_file() or not per_fact_path.is_file():
        raise FileNotFoundError(
            f"Phase 0 dir {phase0_dir} must contain both `facts_filtered.jsonl` and `phase0_per_fact.npz`"
        )

    facts = _deserialize_facts_jsonl(facts_path)
    pf = load_npz(per_fact_path)
    required_cols = ("fact_ids", "splits", "donor_t0_acc_multi", "recip_t0_acc_multi", "strata", "high_purity_rank_gt_5")
    missing_cols = [c for c in required_cols if c not in pf]
    if missing_cols:
        raise KeyError(f"{per_fact_path} missing required Phase 0 columns: {missing_cols}")

    if len(facts) != int(pf["fact_ids"].shape[0]):
        raise ValueError(
            f"Length mismatch between facts_filtered.jsonl ({len(facts)}) and phase0_per_fact.npz ({pf['fact_ids'].shape[0]})"
        )

    fit_both_known: list[FactRecord] = []
    val_facts: list[FactRecord] = []
    absent_facts: list[FactRecord] = []
    neither_facts: list[FactRecord] = []
    known_facts: list[FactRecord] = []
    high_purity_ids: set[str] = set()

    for i, f in enumerate(facts):
        if str(pf["fact_ids"][i]) != f.fact_id:
            raise ValueError(f"Fact alignment mismatch at index {i}: {pf['fact_ids'][i]} != {f.fact_id}")
        split = str(pf["splits"][i])
        stratum = str(pf["strata"][i])
        d_ok = bool(int(pf["donor_t0_acc_multi"][i]) == 1)
        r_ok = bool(int(pf["recip_t0_acc_multi"][i]) == 1)
        hp5 = bool(int(pf["high_purity_rank_gt_5"][i]) == 1)

        if split == "POOL_FIT" and d_ok and r_ok:
            fit_both_known.append(f)
        elif split == "POOL_VAL":
            val_facts.append(f)
        elif split == "POOL_TEST":
            if stratum == "TEST_TRULY_ABSENT":
                absent_facts.append(f)
                if hp5:
                    high_purity_ids.add(f.fact_id)
            elif stratum == "TEST_NEITHER_KNOWN":
                neither_facts.append(f)
            elif stratum == "TEST_BOTH_KNOWN":
                known_facts.append(f)

    return {
        "phase0_summary": p0,
        "best_pair": best_pair,
        "all_facts": facts,
        "fit_both_known": fit_both_known,
        "fit_all_pool": [f for f in facts if f.split == "POOL_FIT"],
        "val_facts": val_facts,
        "absent_facts": absent_facts,
        "neither_facts": neither_facts,
        "known_facts": known_facts,
        "high_purity_ids": high_purity_ids,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_phase2",
        description="KEYGRAFT Phase 2 Zero-Gradient Weight-Level Transplantation Runner",
    )
    p.add_argument("--donor", default="NousResearch/Meta-Llama-3.1-8B", help="Donor HF model ID")
    p.add_argument("--recipient", default="Qwen/Qwen2.5-7B", help="Recipient HF model ID")
    p.add_argument("--phase0-dir", default=None, help="Directory with Phase 0 calibration outputs")
    p.add_argument("--out-dir", default="results/keygraft/phase2", help="Output directory")
    p.add_argument("--regime", choices=("2a", "2b", "both"), default="both")
    p.add_argument(
        "--schedule",
        choices=("single_best", "band_subj_mid", "band_dual_stage"),
        default="single_best",
    )
    p.add_argument("--pos-mode", choices=("pos_gated", "all_pos", "both"), default="all_pos")
    p.add_argument("--k-list", default="16,64,256,1024", help="Comma-separated sparse budgets k")
    p.add_argument("--m-list", default="10,50", help="Comma-separated Regime 2B batch sizes m")
    p.add_argument("--alpha-grid", default="0.25,0.5,1.0", help="POOL_VAL alpha grid for full_mlp_graft_add")
    p.add_argument("--max-bundle-mb", type=float, default=512.0, help="Compact donor_graft_bundle.pt size cap in MB")
    p.add_argument("--max-facts", type=int, default=None, help="Optional cap on absent facts (for smoke runs)")
    p.add_argument("--max-fit-facts", type=int, default=5000, help="Max POOL_FIT facts for Procrustes")
    p.add_argument(
        "--hmid-fit-mode",
        choices=("auto", "both_known", "all_pool_fit"),
        default="auto",
        help="Fit pool for h_mid pre-MLP Procrustes ('auto' uses all POOL_FIT when both_known < 2048 to avoid rank deficiency)",
    )
    p.add_argument("--n-ret", type=int, default=200, help="Known-fact retention pool size (100 same + 100 other)")
    p.add_argument("--n-wiki-windows", type=int, default=64, help="Number of WikiText-103 windows for KL_wiki")
    p.add_argument("--wiki-window-len", type=int, default=128, help="Tokens per WikiText window")
    p.add_argument("--hf-dtype", default="bfloat16", help="Weight dtype when loading HF models")
    p.add_argument("--delta-centered", action="store_true", help="Subtract donor null baseline a_null_mean")
    p.add_argument("--allow-failed-phase0", action="store_true", help="Allow running even if Phase 0 verdict != PASS")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dryrun-synthetic", action="store_true", help="Run full Pass 1+2 offline on tiny synthetic models")
    p.add_argument("--resume", action="store_true", help="Resume from completed arm checkpoints in --out-dir")
    p.add_argument("--device", default="auto", help="Target device ('auto', 'cuda', 'cpu')")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    t_global = time.perf_counter()
    device = _resolve_device(args.device, args.dryrun_synthetic)
    out_dir = Path(args.out_dir)
    if args.dryrun_synthetic and args.out_dir == "results/keygraft/phase2":
        out_dir = Path("results/keygraft/phase2_dryrun_synthetic")
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    cache = KeygraftCache(out_dir, clean_stale_tmp=True)
    k_list_raw = _parse_int_csv(args.k_list)
    m_list = _parse_int_csv(args.m_list)
    alpha_grid = _parse_float_csv(args.alpha_grid)
    pos_modes = ["all_pos", "pos_gated"] if args.pos_mode == "both" else [args.pos_mode]

    best_pair_opt: tuple[int, int] | None = None
    phase0_loaded: dict[str, Any] | None = None
    if args.phase0_dir is not None:
        phase0_loaded = _load_phase0_artifacts(
            Path(args.phase0_dir),
            allow_failed_phase0=args.allow_failed_phase0,
            dryrun_synthetic=args.dryrun_synthetic,
        )
        best_pair_opt = phase0_loaded["best_pair"]

    print(
        f"[KEYGRAFT Phase 2] mode={'DRYRUN-SYNTHETIC' if args.dryrun_synthetic else 'HF-GPU'} "
        f"schedule={args.schedule} regime={args.regime} pos_modes={pos_modes} device={device}"
    )

    # ------------------------------------------------------------------
    # Setup Datasets & Models (Strictly VRAM-disjoint on real HF runs!)
    # ------------------------------------------------------------------
    if args.dryrun_synthetic:
        env = _build_synthetic_environment(seed=args.seed)
        donor_model: nn.Module | None = env["donor"]
        recip_model: nn.Module | None = env["recipient"]
        tok_A = env["tok_A"]
        tok_B = env["tok_B"]
        all_facts = env["all_facts"]
        fit_facts = env["fit_facts"]
        val_facts = env["val_facts"]
        absent_facts = env["absent_facts"]
        neither_facts = env["neither_facts"]
        known_facts = env["known_facts"]
        high_purity_ids = env["high_purity_ids"]
        donor_model.to(device)
        recip_model.to(device)
        n_layers_A = inspect_model(donor_model, warn_on_post_norm=False).n_layers
        n_layers_B = inspect_model(recip_model, warn_on_post_norm=False).n_layers
        d_act_A_0 = inspect_model(donor_model, warn_on_post_norm=False).get_layer(0).d_act
        k_list = sorted({min(k, d_act_A_0) for k in k_list_raw if k <= d_act_A_0} or {8, 16, 32})
        if len(k_list) == 1 and d_act_A_0 >= 32:
            k_list = [8, 16, 32]
        m_list = sorted({min(m, len(absent_facts)) for m in m_list})
    else:
        from transformers import AutoConfig, AutoTokenizer

        tok_A = AutoTokenizer.from_pretrained(args.donor, use_fast=True)
        tok_B = AutoTokenizer.from_pretrained(args.recipient, use_fast=True)

        if phase0_loaded is not None:
            all_facts = phase0_loaded["all_facts"]
            fit_facts = _stratified_shuffle_cap(
                phase0_loaded["fit_both_known"], args.max_fit_facts, f"p2_fit_{args.seed}"
            )
            val_facts = _stratified_shuffle_cap(phase0_loaded["val_facts"], 64, f"p2_val_{args.seed}")
            absent_facts = _stratified_shuffle_cap(
                phase0_loaded["absent_facts"], args.max_facts, f"p2_abs_{args.seed}"
            )
            neither_cap = max(10, args.max_facts // 2) if args.max_facts is not None else 200
            neither_facts = _stratified_shuffle_cap(
                phase0_loaded["neither_facts"], neither_cap, f"p2_nei_{args.seed}"
            )
            known_facts = _stratified_shuffle_cap(phase0_loaded["known_facts"], None, f"p2_known_{args.seed}")
            high_purity_ids = set(phase0_loaded["high_purity_ids"])
        else:
            raw_facts = load_popqa_16_cloze()
            all_facts, drop_report = filter_facts_for_tokenizers(
                raw_facts, {"donor": tok_A, "recipient": tok_B}, templates=("T0", "T1")
            )
            atomic_write_json(out_dir / "tokenizer_filter_report.json", drop_report)

            fit_all = _stratified_shuffle_cap([f for f in all_facts if f.split == "POOL_FIT"], None, f"p2_fit_all_{args.seed}")
            val_all = _stratified_shuffle_cap([f for f in all_facts if f.split == "POOL_VAL"], 64, f"p2_val_all_{args.seed}")
            test_all = _stratified_shuffle_cap([f for f in all_facts if f.split == "POOL_TEST"], None, f"p2_test_all_{args.seed}")

            # Build full-dataset per-relation candidate pools so 50-way ranking is unbiased!
            rel_answers_all: dict[str, list[str]] = defaultdict(list)
            for f in all_facts:
                rel_answers_all[f.relation].append(f.obj)
            cand_pools_test = {
                f.fact_id: build_relation_candidate_pool(f, rel_answers_all[f.relation], max_candidates=50)
                for f in test_all
            }

            print("[phase2] No --phase0-dir provided; running sequential Donor/Recipient screening...")
            fit_screen = fit_all[: args.max_fit_facts]
            d_mod, _ = _load_hf_model_and_tokenizer(args.donor, device=device, dtype_str=args.hf_dtype)
            d_t0 = {g.fact_id: g for g in grade_answer_batch(d_mod, tok_A, test_all, template="T0", max_new_tokens=8, compute_candidates=False, device=device)}
            d_t1 = {g.fact_id: g for g in grade_answer_batch(d_mod, tok_A, test_all, template="T1", max_new_tokens=8, compute_candidates=False, device=device)}
            d_fit_g = grade_answer_batch(d_mod, tok_A, fit_screen, template="T0", max_new_tokens=8, compute_candidates=False, device=device)
            d_fit_ok = {g.fact_id for g in d_fit_g if g.acc_multi}
            del d_mod
            _free_gpu_memory()

            r_mod, _ = _load_hf_model_and_tokenizer(args.recipient, device=device, dtype_str=args.hf_dtype)
            r_t0 = {
                g.fact_id: g
                for g in grade_answer_batch(
                    r_mod, tok_B, test_all, template="T0", max_new_tokens=8,
                    candidate_pools=cand_pools_test, compute_candidates=True, device=device
                )
            }
            r_t1 = {g.fact_id: g for g in grade_answer_batch(r_mod, tok_B, test_all, template="T1", max_new_tokens=8, compute_candidates=False, device=device)}
            r_t2 = {g.fact_id: g for g in grade_answer_batch(r_mod, tok_B, test_all, template="T2", max_new_tokens=8, compute_candidates=False, device=device)}
            r_t3 = {g.fact_id: g for g in grade_answer_batch(r_mod, tok_B, test_all, template="T3", max_new_tokens=8, compute_candidates=False, device=device)}
            icl_overrides = {f.fact_id: build_icl_prompt(f, fit_all, template="T0", n_shots=3).prompt for f in test_all}
            r_icl = {g.fact_id: g for g in grade_answer_batch(r_mod, tok_B, test_all, template="T0", max_new_tokens=8, prompt_overrides=icl_overrides, compute_candidates=False, device=device)}
            r_fit_g = grade_answer_batch(r_mod, tok_B, fit_screen, template="T0", max_new_tokens=8, compute_candidates=False, device=device)
            r_fit_ok = {g.fact_id for g in r_fit_g if g.acc_multi}
            del r_mod
            _free_gpu_memory()

            fit_facts = [f for f in fit_screen if f.fact_id in (d_fit_ok & r_fit_ok)]
            val_facts = val_all
            absent_facts, neither_facts, known_facts = [], [], []
            high_purity_ids = set()
            for f in test_all:
                st = classify_fact_stratum(
                    fact_id=f.fact_id,
                    donor_pass_t0=d_t0[f.fact_id].acc_multi,
                    donor_pass_t1=d_t1[f.fact_id].acc_multi,
                    recip_pass_t0=r_t0[f.fact_id].acc_multi,
                    recip_pass_icl=r_icl[f.fact_id].acc_multi,
                    recip_pass_t1=r_t1[f.fact_id].acc_multi,
                    recip_pass_t2=r_t2[f.fact_id].acc_multi,
                    recip_pass_t3=r_t3[f.fact_id].acc_multi,
                    recip_cand_rank=r_t0[f.fact_id].cand_rank or 50,
                )
                if st.stratum == "TEST_TRULY_ABSENT":
                    absent_facts.append(f)
                    if st.high_purity_rank_gt_5:
                        high_purity_ids.add(f.fact_id)
                elif st.stratum == "TEST_NEITHER_KNOWN":
                    neither_facts.append(f)
                elif st.stratum == "TEST_BOTH_KNOWN":
                    known_facts.append(f)
            absent_facts = _stratified_shuffle_cap(absent_facts, args.max_facts, f"p2_abs_sc_{args.seed}")
            neither_cap = max(10, args.max_facts // 2) if args.max_facts is not None else 200
            neither_facts = _stratified_shuffle_cap(neither_facts, neither_cap, f"p2_nei_sc_{args.seed}")
            known_facts = _stratified_shuffle_cap(known_facts, None, f"p2_known_sc_{args.seed}")

        cfg_A = AutoConfig.from_pretrained(args.donor)
        cfg_B = AutoConfig.from_pretrained(args.recipient)
        n_layers_A = int(cfg_A.num_hidden_layers)
        n_layers_B = int(cfg_B.num_hidden_layers)
        donor_model = None
        recip_model = None
        k_list = sorted(set(k_list_raw))

    layer_pairs = _resolve_schedule_layer_pairs(args.schedule, n_layers_A, n_layers_B, best_pair=best_pair_opt)
    swap_layer_A, swap_layer_B = best_pair_opt if best_pair_opt is not None else layer_pairs[0]
    k_max = max(k_list)

    # Determine h_mid pre-MLP Procrustes fit pool (strictly inside POOL_FIT, zero test leakage!):
    # When both_known POOL_FIT is smaller than ambient dim d_B, fitting O(d_B, d_A) on only
    # both_known leaves >50% of absent-fact energy out-of-span! Using all POOL_FIT facts restores
    # full-rank alignment across all 16 relations while keeping h_out Plato's Key map on both_known.
    all_pool_fit_raw = (
        phase0_loaded["fit_all_pool"]
        if (phase0_loaded is not None and "fit_all_pool" in phase0_loaded)
        else [f for f in all_facts if f.split == "POOL_FIT"]
    )
    if args.dryrun_synthetic or args.hmid_fit_mode == "both_known":
        hmid_fit_facts = list(fit_facts)
        hmid_fit_mode_used = "both_known"
    elif args.hmid_fit_mode == "all_pool_fit" or len(fit_facts) < 2048:
        hmid_fit_facts = _stratified_shuffle_cap(all_pool_fit_raw, args.max_fit_facts, f"p2_hmid_all_{args.seed}")
        hmid_fit_mode_used = "all_pool_fit"
    else:
        hmid_fit_facts = list(fit_facts)
        hmid_fit_mode_used = "both_known"

    print(f"[phase2] Layer schedule ({args.schedule}): {layer_pairs}; Plato's Key swap ref: ({swap_layer_A}, {swap_layer_B})")
    print(
        f"[phase2] Splits: POOL_FIT_both={len(fit_facts)}, POOL_FIT_hmid={len(hmid_fit_facts)} ({hmid_fit_mode_used}), "
        f"POOL_VAL={len(val_facts)}, TEST_TRULY_ABSENT={len(absent_facts)} (rank>5: {len(high_purity_ids)}), "
        f"TEST_NEITHER_KNOWN={len(neither_facts)}, TEST_BOTH_KNOWN={len(known_facts)}"
    )

    maj_baseline = compute_majority_answer_baseline(fit_facts, absent_facts)

    # ------------------------------------------------------------------
    # PASS 1: Donor Bundle Export (Donor ONLY on GPU)
    # ------------------------------------------------------------------
    compact_path = out_dir / "donor_graft_bundle.pt"
    full_path = out_dir / "donor_full_mlp_cache.pt"
    donor_aux_path = out_dir / "donor_pass1_aux.pt"

    if args.resume and compact_path.is_file() and full_path.is_file() and donor_aux_path.is_file():
        print(f"[phase2] Resuming Pass 1 from {compact_path}")
        compact_bundle = load_donor_graft_bundle(compact_path)
        full_bundle = load_donor_graft_bundle(full_path)
        donor_aux = load_torch(donor_aux_path, map_location="cpu")
    else:
        print("[phase2] Starting Pass 1 (Donor-only bundle export)...")
        if donor_model is None:
            donor_model, _ = _load_hf_model_and_tokenizer(args.donor, device=device, dtype_str=args.hf_dtype)
            donor_sanity = run_startup_sanity(donor_model, tok_A, device=device)
            atomic_write_json(out_dir / "donor_startup_sanity.json", donor_sanity)

        p1 = run_pass1_donor_export(
            donor_model=donor_model,
            tok_A=tok_A,
            layer_pairs=layer_pairs,
            fit_facts=fit_facts,
            hmid_fit_facts=hmid_fit_facts,
            val_facts=val_facts,
            absent_facts=absent_facts,
            neither_facts=neither_facts,
            all_facts=all_facts,
            out_dir=out_dir,
            device=device,
            k_max=k_max,
            orth_seed=args.seed,
            swap_layer_A=swap_layer_A,
            max_bundle_mb=float(args.max_bundle_mb),
        )
        compact_bundle = p1["compact_bundle"]
        full_bundle = p1["full_bundle"]
        donor_aux = p1["donor_aux"]

        if not args.dryrun_synthetic:
            del donor_model
            donor_model = None
            _free_gpu_memory()
        print(
            f"[phase2] Pass 1 complete: compact bundle={compact_bundle['metadata'].get('bundle_size_mb')} MB "
            f"in {donor_aux['elapsed_sec']:.1f}s"
        )

    # Donor MLP rank r = min(d_model_A, d_act_A) for SPEC.md §4.2 `k <= r // 4` check on svd_matched_k
    first_slice_A = full_bundle["slices"][layer_pairs[0][0]]
    donor_write_rank_r = min(int(first_slice_A["d_model_A"]), int(first_slice_A["d_act_A_full"]))

    # ------------------------------------------------------------------
    # PASS 2: Recipient Alignment, Prefix Caching & Counterfactual Sweep
    # ------------------------------------------------------------------
    print("[phase2] Starting Pass 2 (Recipient alignment & counterfactual graft sweep)...")
    if recip_model is None:
        recip_model, _ = _load_hf_model_and_tokenizer(args.recipient, device=device, dtype_str=args.hf_dtype)
        recip_sanity = run_startup_sanity(recip_model, tok_B, device=device)
        atomic_write_json(out_dir / "recipient_startup_sanity.json", recip_sanity)
    recip_adapter = inspect_model(recip_model, warn_on_post_norm=False)

    layers_B = sorted({lb for _, lb in layer_pairs})
    min_l_B = min(layers_B)

    Z_B_hmid_fit = _extract_residual_matrix(
        recip_model, tok_B, hmid_fit_facts, layers_B, site="pre_mlp", template="T0", pos_kind="last_subj", device=device
    )
    Z_B_hout_fit = _extract_residual_matrix(
        recip_model, tok_B, fit_facts, [swap_layer_B], site="layer_output", template="T0", pos_kind="last_subj", device=device
    )

    h_mid_maps: dict[int, ProcrustesMap] = {}
    shuffled_maps: dict[int, ProcrustesMap] = {}
    rand_orth_maps: dict[int, ProcrustesMap] = {}
    procrustes_diagnostics: dict[str, Any] = {}

    for l_A, l_B in layer_pairs:
        za = donor_aux["Z_A_hmid_fit"][l_A]
        zb = Z_B_hmid_fit[l_B]
        m = fit_procrustes(za, zb, device="cpu")
        h_mid_maps[l_B] = m
        shuffled_maps[l_B] = fit_shuffled_procrustes(za, zb, seed=f"p2_shuf_{args.seed}_{l_A}_{l_B}", device="cpu")
        # Pass Z_A, Z_B so rectangular random_orth_R recomputes exact s_pull/s_push!
        rand_orth_maps[l_B] = make_random_orth_map(
            m, seed=f"p2_orth_{args.seed}_{l_A}_{l_B}", Z_A=za, Z_B=zb
        )
        procrustes_diagnostics[f"{l_A}->{l_B}"] = {
            "d_A": m.d_A,
            "d_B": m.d_B,
            "s_pk": m.s_pk,
            "s_pull": m.s_pull,
            "s_push": m.s_push,
            "n_train": m.n_train,
            "metadata": m.metadata,
        }

    h_out_map = fit_procrustes(
        donor_aux["Z_A_hout_fit"][swap_layer_A],
        Z_B_hout_fit[swap_layer_B],
        device="cpu",
    )

    gauge_drifts: list[dict[str, Any]] = []
    for idx in range(len(layer_pairs) - 1):
        la1, lb1 = layer_pairs[idx]
        la2, lb2 = layer_pairs[idx + 1]
        gd = multi_layer_gauge_drift(h_mid_maps[lb1], h_mid_maps[lb2])
        gauge_drifts.append({"from": f"{la1}->{lb1}", "to": f"{la2}->{lb2}", **gd})

    first_lA, first_lB = layer_pairs[0]
    Z_B_hmid_abs_first = _extract_residual_matrix(
        recip_model, tok_B, absent_facts, [first_lB], site="pre_mlp", template="T1", pos_kind="last_subj", device=device
    )[first_lB]
    out_of_span_diag = compute_out_of_span_energy(
        Z_B_hmid_abs_first,
        Z_B_hmid_fit[first_lB],
        mu_train=h_mid_maps[first_lB].mu_B,
    )

    cache.save_align_maps(
        {
            "layer_pairs": list(layer_pairs),
            "h_mid_maps": h_mid_maps,
            "h_out_map": h_out_map,
            "gauge_drifts": gauge_drifts,
            "out_of_span_diag": out_of_span_diag,
        }
    )

    # Cap known candidate pool (stratified across all 16 relations) for fast base screening on T1
    known_eval_pool = _stratified_shuffle_cap(known_facts, max(args.n_ret * 2, 400), f"p2_known_pool_{args.seed}")

    absent_t1_caches: dict[str, PrefixForkCache] = {}
    neither_t1_caches: dict[str, PrefixForkCache] = {}
    known_t1_caches: dict[str, PrefixForkCache] = {}
    base_absent_t1: dict[str, dict[str, Any]] = {}
    base_absent_t0: dict[str, dict[str, Any]] = {}
    base_neither_t1: dict[str, dict[str, Any]] = {}
    base_known_t1: dict[str, dict[str, Any]] = {}

    for fact in absent_facts:
        p_t1, _ = fact.get_prompt_and_span("T1")
        ids_t1 = torch.tensor([tok_B(p_t1, add_special_tokens=True)["input_ids"]], dtype=torch.long, device=device)
        absent_t1_caches[fact.fact_id] = capture_prefix_inputs(
            recip_model, ids_t1, checkpoint_layers=[min_l_B], stop_after_max_layer=True
        )
        base_absent_t1[fact.fact_id] = _score_fact_with_graft_or_base(
            recip_model, tok_B, fact, template="T1", device=device,
            prefix_cache=absent_t1_caches[fact.fact_id], start_layer=min_l_B, max_new_tokens=8,
        )
        base_absent_t0[fact.fact_id] = _score_fact_with_graft_or_base(
            recip_model, tok_B, fact, template="T0", device=device, max_new_tokens=8,
        )

    for fact in neither_facts:
        p_t1, _ = fact.get_prompt_and_span("T1")
        ids_t1 = torch.tensor([tok_B(p_t1, add_special_tokens=True)["input_ids"]], dtype=torch.long, device=device)
        neither_t1_caches[fact.fact_id] = capture_prefix_inputs(
            recip_model, ids_t1, checkpoint_layers=[min_l_B], stop_after_max_layer=True
        )
        base_neither_t1[fact.fact_id] = _score_fact_with_graft_or_base(
            recip_model, tok_B, fact, template="T1", device=device,
            prefix_cache=neither_t1_caches[fact.fact_id], start_layer=min_l_B, max_new_tokens=8,
        )

    known_base_correct_all: list[FactRecord] = []
    known_base_correct_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for fact in known_eval_pool:
        p_t1, _ = fact.get_prompt_and_span("T1")
        ids_t1 = torch.tensor([tok_B(p_t1, add_special_tokens=True)["input_ids"]], dtype=torch.long, device=device)
        known_t1_caches[fact.fact_id] = capture_prefix_inputs(
            recip_model, ids_t1, checkpoint_layers=[min_l_B], stop_after_max_layer=True
        )
        bk = _score_fact_with_graft_or_base(
            recip_model, tok_B, fact, template="T1", device=device,
            prefix_cache=known_t1_caches[fact.fact_id], start_layer=min_l_B, max_new_tokens=8,
        )
        base_known_t1[fact.fact_id] = bk
        if bk["acc_multi"]:
            known_base_correct_all.append(fact)
            known_base_correct_by_rel[fact.relation].append(fact)

    wiki_windows, kl_wiki_source = _load_wikitext_windows(
        tok_B,
        n_windows=args.n_wiki_windows,
        window_len=args.wiki_window_len,
        dryrun_synthetic=args.dryrun_synthetic,
        seed=args.seed,
    )
    wiki_input_ids = [torch.tensor([w], dtype=torch.long, device=device) for w in wiki_windows]
    wiki_caches = [
        capture_prefix_inputs(
            recip_model,
            w_inp,
            checkpoint_layers=[min_l_B],
            stop_after_max_layer=False,
            capture_base_logits=True,
            logits_to_keep=None,
        )
        for w_inp in wiki_input_ids
    ]

    # Calibrate BOTH `full_mlp_graft_add` alpha AND primary sparse budget `val_best_k` strictly on POOL_VAL!
    val_eval_subset = _stratified_shuffle_cap(val_facts, min(16, len(val_facts)), f"p2_val_cal_{args.seed}")
    val_alpha_scores: dict[str, float] = {}
    best_alpha = alpha_grid[0]
    best_alpha_score = float("-inf")
    val_k_scores: dict[str, dict[str, float]] = {}
    val_best_k = k_list[0]
    best_val_k_key = (-1.0, float("-inf"))

    if val_eval_subset:
        base_val_lp = {
            f.fact_id: _score_fact_with_graft_or_base(recip_model, tok_B, f, template="T1", device=device, max_new_tokens=8)["logp_norm"]
            for f in val_eval_subset
        }
        for cand_alpha in alpha_grid:
            sched_val = _build_graft_schedule_for_arm(
                recip_adapter,
                layer_pairs,
                arm="full_mlp_graft_add",
                k=None,
                fact_selections_by_layer=None,
                compact_bundle=compact_bundle,
                full_bundle=full_bundle,
                h_mid_maps=h_mid_maps,
                shuffled_maps=shuffled_maps,
                rand_orth_maps=rand_orth_maps,
                svd_cache_by_layer=donor_aux["svd_cache_A"],
                all_pos=True,
                alpha=cand_alpha,
                delta_centered=args.delta_centered,
                orth_seed=args.seed,
            )
            dlps = [
                _score_fact_with_graft_or_base(recip_model, tok_B, vf, template="T1", device=device, graft_schedule=sched_val, max_new_tokens=8)["logp_norm"]
                - base_val_lp[vf.fact_id]
                for vf in val_eval_subset
            ]
            mean_v = float(np.mean(dlps))
            val_alpha_scores[f"{cand_alpha:.3g}"] = mean_v
            if mean_v > best_alpha_score:
                best_alpha_score = mean_v
                best_alpha = float(cand_alpha)

        # Select primary sparse budget k strictly on POOL_VAL (zero POOL_TEST peeking!)
        per_fact_sel = compact_bundle["per_fact_selections"]
        for cand_k in k_list:
            v_accs: list[int] = []
            v_dlps: list[float] = []
            for vf in val_eval_subset:
                if vf.fact_id not in per_fact_sel:
                    continue
                sched_vk = _build_graft_schedule_for_arm(
                    recip_adapter,
                    layer_pairs,
                    arm="native_topk_jlens",
                    k=cand_k,
                    fact_selections_by_layer=per_fact_sel[vf.fact_id],
                    compact_bundle=compact_bundle,
                    full_bundle=full_bundle,
                    h_mid_maps=h_mid_maps,
                    shuffled_maps=shuffled_maps,
                    rand_orth_maps=rand_orth_maps,
                    svd_cache_by_layer=donor_aux["svd_cache_A"],
                    all_pos=True,
                    alpha=1.0,
                    delta_centered=args.delta_centered,
                    orth_seed=args.seed,
                )
                rv = _score_fact_with_graft_or_base(recip_model, tok_B, vf, template="T1", device=device, graft_schedule=sched_vk, max_new_tokens=8)
                v_accs.append(int(rv["acc_multi"]))
                v_dlps.append(float(rv["logp_norm"] - base_val_lp[vf.fact_id]))
            m_acc = float(np.mean(v_accs)) if v_accs else 0.0
            m_dlp = float(np.mean(v_dlps)) if v_dlps else 0.0
            val_k_scores[str(cand_k)] = {"acc_multi_t1": m_acc, "delta_logp_t1": m_dlp, "n_val": len(v_accs)}
            if (m_acc, m_dlp) > best_val_k_key:
                best_val_k_key = (m_acc, m_dlp)
                val_best_k = int(cand_k)

    wrong_subj_map = _select_wrong_subject_mapping(list(absent_facts) + list(neither_facts), seed=args.seed)

    # ------------------------------------------------------------------
    # Execute Arm Sweep (Regime 2A and/or Regime 2B)
    # ------------------------------------------------------------------
    all_arm_summaries: dict[str, dict[str, Any]] = {}
    skipped_arms: list[dict[str, Any]] = []
    platos_key_acc_t1: float | None = None

    def _run_and_persist_2a(
        arm_id: str,
        arm: str,
        k_val: int | None,
        ematched: bool,
        pos_mode: str,
        ref_bundle: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        safe_id = sanitize_arm_id(arm_id)
        if args.resume and cache.is_arm_complete(safe_id, require_per_fact=True) and (not (arm == "native_topk_jlens" and not ematched)):
            summ = cache.load_arm_result(safe_id)
            all_arm_summaries[safe_id] = summ
            print(f"  [resume] {safe_id}: Acc_T1={summ['acc_multi_t1']:.3f} dLogP={summ['delta_logp_t1']:+.3f}")
            return None

        summ, npz_data, samples, ref_out = _evaluate_arm_regime2a(
            arm_id=safe_id,
            arm=arm,
            k=k_val,
            ematched=ematched,
            pos_mode=pos_mode,
            recip_model=recip_model,
            recip_adapter=recip_adapter,
            tok_B=tok_B,
            layer_pairs=layer_pairs,
            absent_facts=absent_facts,
            neither_facts=neither_facts,
            known_base_correct_by_rel=known_base_correct_by_rel,
            known_base_correct_all=known_base_correct_all,
            known_fallback_all=known_eval_pool,
            base_absent_t1=base_absent_t1,
            base_absent_t0=base_absent_t0,
            base_neither_t1=base_neither_t1,
            base_known_t1=base_known_t1,
            absent_t1_caches=absent_t1_caches,
            neither_t1_caches=neither_t1_caches,
            known_t1_caches=known_t1_caches,
            wiki_caches=wiki_caches,
            wiki_input_ids=wiki_input_ids,
            compact_bundle=compact_bundle,
            full_bundle=full_bundle,
            h_mid_maps=h_mid_maps,
            shuffled_maps=shuffled_maps,
            rand_orth_maps=rand_orth_maps,
            h_out_map=h_out_map,
            swap_layer_B=swap_layer_B,
            donor_keys_by_fact=donor_aux["donor_keys_by_fact"],
            svd_cache_A=donor_aux["svd_cache_A"],
            wrong_subj_map=wrong_subj_map,
            high_purity_ids=high_purity_ids,
            ref_norms_absent_t1=ref_bundle["absent_t1"] if ref_bundle else None,
            ref_norms_absent_t0=ref_bundle["absent_t0"] if ref_bundle else None,
            ref_norms_neither_t1=ref_bundle["neither_t1"] if ref_bundle else None,
            ref_norms_known_t1=ref_bundle["known_t1"] if ref_bundle else None,
            ref_norms_wiki_scalar=ref_bundle["wiki_scalar"] if ref_bundle else None,
            alpha=best_alpha if arm == "full_mlp_graft_add" else 1.0,
            delta_centered=args.delta_centered,
            orth_seed=args.seed,
            n_ret=args.n_ret,
            dryrun_synthetic=args.dryrun_synthetic,
            device=device,
        )
        cache.save_arm_result(safe_id, summary=summ, per_fact=npz_data)
        write_jsonl_strict(samples_dir / f"{safe_id}.jsonl", samples)
        all_arm_summaries[safe_id] = summ
        print(
            f"  [{safe_id}] Acc_T1={summ['acc_multi_t1']:.3f} Top1={summ['acc_top1_t1']:.3f} "
            f"dLogP={summ['delta_logp_t1']:+.3f} Ret={summ['viability']['ret_known']:.3f} "
            f"KL={summ['viability']['kl_wiki']:.4f} Neither={summ['falsifier_neither_known']['acc_multi_t1']:.3f} "
            f"({summ['elapsed_sec']:.1f}s)"
        )
        return ref_out

    if args.regime in ("2a", "both"):
        pk_id = f"r2a_{args.schedule}_platos_key_act_swap"
        _run_and_persist_2a(pk_id, "platos_key_act_swap", None, False, "pos_gated", None)
        platos_key_acc_t1 = float(all_arm_summaries[pk_id]["acc_multi_t1"])

        for pm in pos_modes:
            _run_and_persist_2a(f"r2a_{args.schedule}_{pm}_full_mlp_graft_add", "full_mlp_graft_add", None, False, pm, None)
            _run_and_persist_2a(f"r2a_{args.schedule}_{pm}_full_mlp_graft_replace", "full_mlp_graft_replace", None, False, pm, None)

            for k_val in k_list:
                ref_id = f"r2a_{args.schedule}_{pm}_k{k_val}_native_topk_jlens"
                ref_norms = _run_and_persist_2a(ref_id, "native_topk_jlens", k_val, False, pm, None)

                for arm in SPARSE_COMPARE_ARMS:
                    if arm == "native_topk_jlens":
                        continue
                    # SPEC.md §4.2: svd_matched_k strictly for k <= r // 4
                    if arm in ("svd_matched_k", "svd_matched_k_top_sigma") and k_val > (donor_write_rank_r // 4):
                        skipped_arms.append(
                            {
                                "arm": arm,
                                "k": k_val,
                                "pos_mode": pm,
                                "reason": f"k={k_val} > r//4 ({donor_write_rank_r // 4}) per SPEC.md §4.2",
                            }
                        )
                        continue
                    raw_id = f"r2a_{args.schedule}_{pm}_k{k_val}_{arm}"
                    _run_and_persist_2a(raw_id, arm, k_val, False, pm, None)
                    if arm in ENERGY_MATCH_ARMS and ref_norms is not None:
                        em_id = f"r2a_{args.schedule}_{pm}_k{k_val}_{arm}_ematched"
                        _run_and_persist_2a(em_id, arm, k_val, True, pm, ref_norms)

    if args.regime in ("2b", "both"):
        r2b_arms = (
            "native_topk_jlens",
            "native_topk_act",
            "rot_hidden_q2pi",
            "svd_matched_rank_share",
            "random_k_neurons",
            "shuffled_R",
            "random_orth_R",
            "full_mlp_graft_add",
        )
        r2b_k_budgets = sorted({k for k in k_list if k >= 16} or set(k_list))
        attrib_by_fid = {item["fact_id"]: item for item in donor_aux["absent_full_attribs"]}

        for pm in pos_modes:
            for m_val in m_list:
                m_eff = min(m_val, len(absent_facts))
                batch_facts = _stratified_shuffle_cap(absent_facts, m_eff, f"p2_r2b_m{m_val}_{args.seed}")
                batch_attribs = [attrib_by_fid[f.fact_id] for f in batch_facts]
                for k_val in r2b_k_budgets:
                    for arm in r2b_arms:
                        if arm == "full_mlp_graft_add" and k_val != r2b_k_budgets[0]:
                            continue
                        arm_id = sanitize_arm_id(
                            f"r2b_{args.schedule}_{pm}_m{m_val}_k{k_val}_{arm}"
                            if arm != "full_mlp_graft_add"
                            else f"r2b_{args.schedule}_{pm}_m{m_val}_{arm}"
                        )
                        if args.resume and cache.is_arm_complete(arm_id, require_per_fact=True):
                            summ = cache.load_arm_result(arm_id)
                            all_arm_summaries[arm_id] = summ
                            print(f"  [resume] {arm_id}: Acc_T1={summ['acc_multi_t1']:.3f}")
                            continue
                        summ, npz_data, samples = _evaluate_arm_regime2b(
                            arm_id=arm_id,
                            arm=arm,
                            m_facts=m_val,
                            k_budget=k_val,
                            pos_mode=pm,
                            recip_model=recip_model,
                            recip_adapter=recip_adapter,
                            tok_B=tok_B,
                            layer_pairs=layer_pairs,
                            batch_facts=batch_facts,
                            batch_attribs=batch_attribs,
                            known_base_correct_all=known_base_correct_all,
                            known_fallback_all=known_eval_pool,
                            base_absent_t1=base_absent_t1,
                            base_known_t1=base_known_t1,
                            absent_t1_caches=absent_t1_caches,
                            known_t1_caches=known_t1_caches,
                            wiki_caches=wiki_caches,
                            wiki_input_ids=wiki_input_ids,
                            full_bundle=full_bundle,
                            h_mid_maps=h_mid_maps,
                            shuffled_maps=shuffled_maps,
                            rand_orth_maps=rand_orth_maps,
                            svd_cache_A=donor_aux["svd_cache_A"],
                            alpha=best_alpha if arm == "full_mlp_graft_add" else 1.0,
                            delta_centered=args.delta_centered,
                            orth_seed=args.seed,
                            n_ret=args.n_ret,
                            dryrun_synthetic=args.dryrun_synthetic,
                            device=device,
                        )
                        cache.save_arm_result(arm_id, summary=summ, per_fact=npz_data)
                        write_jsonl_strict(samples_dir / f"{arm_id}.jsonl", samples)
                        all_arm_summaries[arm_id] = summ
                        print(
                            f"  [{arm_id}] Acc_T1={summ['acc_multi_t1']:.3f} dLogP={summ['delta_logp_t1']:+.3f} "
                            f"Ret={summ['viability']['ret_known']:.3f} KL={summ['viability']['kl_wiki']:.4f}"
                        )

    # ------------------------------------------------------------------
    # Gate Evaluation & Final Atomic Summary
    # ------------------------------------------------------------------
    g2_n_absent_strict = gate_g2_n_absent(
        len(absent_facts),
        platos_key_swap_acc=platos_key_acc_t1,
        min_n_absent=300,
        max_swap_acc=0.03,
    )
    g2_n_absent_effective = gate_g2_n_absent(
        len(absent_facts),
        platos_key_swap_acc=platos_key_acc_t1,
        min_n_absent=10 if args.dryrun_synthetic else 300,
        max_swap_acc=1.0 if args.dryrun_synthetic else 0.03,
    )

    bundle_mb = compact_bundle["metadata"].get("bundle_size_mb") or (
        round(compact_path.stat().st_size / (1024.0 * 1024.0), 4) if compact_path.is_file() else None
    )

    phase2_summary = {
        "schema_version": "keygraft_phase2_v1",
        "dryrun_synthetic": bool(args.dryrun_synthetic),
        "donor": "synthetic_donor" if args.dryrun_synthetic else args.donor,
        "recipient": "synthetic_recipient" if args.dryrun_synthetic else args.recipient,
        "phase0_dir": args.phase0_dir,
        "schedule": args.schedule,
        "layer_pairs": [list(p) for p in layer_pairs],
        "swap_layer_pair_h_out": [int(swap_layer_A), int(swap_layer_B)],
        "donor_write_rank_r": int(donor_write_rank_r),
        "regime": args.regime,
        "pos_modes": pos_modes,
        "k_list": k_list,
        "m_list": m_list,
        "val_best_k": int(val_best_k),
        "val_k_scores": val_k_scores,
        "best_val_alpha_full_mlp_add": float(best_alpha),
        "val_alpha_scores": val_alpha_scores,
        "delta_centered": bool(args.delta_centered),
        "kl_wiki_source": kl_wiki_source,
        "counts": {
            "pool_fit": len(fit_facts),
            "pool_val": len(val_facts),
            "test_truly_absent": len(absent_facts),
            "test_truly_absent_high_purity_rank_gt_5": len(high_purity_ids),
            "test_neither_known": len(neither_facts),
            "known_base_correct_t1": len(known_base_correct_all),
            "wiki_windows": len(wiki_caches),
        },
        "majority_answer_baseline": maj_baseline,
        "donor_bundle_size_mb": bundle_mb,
        "h_mid_procrustes": procrustes_diagnostics,
        "h_out_procrustes": {
            "d_A": h_out_map.d_A,
            "d_B": h_out_map.d_B,
            "s_pk": h_out_map.s_pk,
            "metadata": h_out_map.metadata,
        },
        "multi_layer_gauge_drifts": gauge_drifts,
        "out_of_span_energy": out_of_span_diag,
        "skipped_arms": skipped_arms,
        "gates": {
            "G2_N_ABSENT": g2_n_absent_strict.to_dict(),
            "G2_N_ABSENT_effective": g2_n_absent_effective.to_dict(),
        },
        "n_arms_completed": len(all_arm_summaries),
        "arms": all_arm_summaries,
        "elapsed_sec": round(time.perf_counter() - t_global, 3),
    }

    summary_path = atomic_write_json(out_dir / "phase2_summary.json", phase2_summary)
    print(
        f"[KEYGRAFT Phase 2] Complete: {len(all_arm_summaries)} arms saved to {summary_path} "
        f"in {phase2_summary['elapsed_sec']:.1f}s "
        f"(G2_N_ABSENT_strict={g2_n_absent_strict.status}, val_best_k={val_best_k}, "
        f"bundle={bundle_mb} MB, kl_wiki={kl_wiki_source})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
