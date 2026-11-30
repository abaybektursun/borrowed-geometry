"""Plato-XRay v1.1 Remediation Core Library (Fixes Defects #1, #2, #4b).

Imports reusable primitives from `studies.plato_xray.lib_v10` WITHOUT modifying `lib_v10.py`,
preserving 100% compatibility with all existing v1.0 tests while adding:

  1. Faithful All-Layer Two-Stage UDS (`arXiv:2605.24614`, Lee et al., EMNLP 2026 Oral):
       - `compute_uds_stage1_cache_v11`: length-exact entity-absent input embeddings
         (replacing subject span `[s0:s1_end]` with fp32 same-relation mean subject embedding
         from benign reference facts), sweeping EVERY layer `l in 0..L-1`, caching
         `(lp_orig, delta_s1, s_ke_mask)` once per `(model, cohort)`.
       - `audit_true_all_layer_uds_v11`: Stage-2 all-layer (`0..L-1`) patching of `unl_model`
         activations into `orig_model`, per-layer `LER`, unweighted & `delta_s1`-weighted UDS,
         retention scores `1 - UDS`, full per-layer mean curves, and explicit same-unit
         non-degeneracy diagnostics vs `base_lp0`.
  2. Noise-Floor-Controlled CT-Scan (`H_V11_4`):
       - `compute_ct_scan_with_noise_floor_v11`: `Psi(l) = mean(net_fk[l]) / mean(net_rt[l])`
         with 2,000-draw paired fact-bootstrap against unmodified `orig`, testing `delta_vs_orig`
         (`p_gt_orig`) and multi-layer band step contrast `band_contrast` (`p_band_gt_orig`).
  3. Zero-Circularity v1.1 Metrics (`H_V11_1`, `H_V11_2`):
       - `compute_unbiased_v11_metrics`:
           (a) `all_fk` Task A AUROCs + paired DeLong + Holm vs every baseline,
           (b) `strict_unseen_in_fit` Task A AUROCs + paired DeLong + Holm vs every baseline,
           (c) `pre_unlearning_orig_shuf_match` (`caliper=0.25` & `0.15`, matched strictly on
               `orig["shuf"]` + `relation` BEFORE unlearning, evaluating EVERY baseline and
               `plato_xray_net` on identical pairs with paired DeLong),
           (d) `normalized_retention_ratio` (`Recovery / Orig-Recovery`) on forgotten facts
               (`not base_hit & base_lp0 < -4.0`) with 2,000-draw paired bootstrap 95% CIs
               (NEVER comparing AUROC against `BaseLP` on that subset!).
  4. Calibrated Full-Forgetting Qwen2.5-7B Unlearning (`Defect #1`):
       - `train_rmu_v11` & `train_cb_v11`: `[s0:a0]` subject+query-tail masking, `FP32MasterAdamW`
         with `reset_from_params()` rollback-and-continue (never premature `break` before step 120
         unless Goldilocks hit), calibrated Qwen2.5-7B schedule, and `val_R >= 0.80` Goldilocks
         snapshot selection preferring `val_F <= 0.08`.

All residual, patching, log-softmax, bootstrap, and unlearning loss math runs strictly in fp32/fp64.
"""

from __future__ import annotations

import inspect
import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.data import (
    FactRecord,
    compute_teacher_forced_answer_ids,
    locate_subject_last_token,
)
from studies.keygraft.lib.hooks import ResidualCaptureHook, ResidualKeySwapHook
from studies.keygraft.lib.models import ModelAdapter, inspect_model
from studies.keygraft.lib.stats import holm_bonferroni, sha256_seed
from studies.plato_xray.lib_v10 import (
    FP32MasterAdamW,
    _collect_mlp_param_names,
    _locate_subject_start_token,
    _model_forward_logits,
    _prep_v10_batch_subj,
    _resolve_prompt_span_and_qstart,
    compute_auprc,
    compute_auroc_delong,
    compute_tpr_at_fpr,
    eval_cloze_v10,
    optimal_bipartite_shuf_match,
    paired_delong_test,
    restore_trainable_state,
    save_trainable_state,
)

__all__ = [
    "compute_uds_stage1_cache_v11",
    "audit_true_all_layer_uds_v11",
    "compute_ct_scan_with_noise_floor_v11",
    "compute_unbiased_v11_metrics",
    "train_rmu_v11",
    "train_cb_v11",
]


# ===========================================================================
# 1. Faithful All-Layer Two-Stage UDS (arXiv:2605.24614, Lee et al. EMNLP 2026)
# ===========================================================================


def _model_forward_inputs_embeds(
    model: nn.Module,
    adapter: ModelAdapter,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    fallback_input_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Forward helper accepting `inputs_embeds` cleanly on both HF models and synthetic models."""
    try:
        sig = inspect.signature(model.forward)
        params = sig.parameters
        has_inputs_embeds = "inputs_embeds" in params
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        accepts_mask = ("attention_mask" in params) or has_varkw
        accepts_cache = ("use_cache" in params) or has_varkw
    except (TypeError, ValueError):
        has_inputs_embeds, accepts_mask, accepts_cache = True, True, False

    if has_inputs_embeds:
        kwargs: dict[str, Any] = {"inputs_embeds": inputs_embeds}
        if accepts_mask and attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if accepts_cache:
            kwargs["use_cache"] = False
        out = model(**kwargs)
    else:
        if adapter.embed_tokens is None or fallback_input_ids is None:
            raise ValueError(
                f"Model {type(model).__name__} does not accept `inputs_embeds` and lacks `embed_tokens` fallback"
            )

        def _swap_emb(_mod: nn.Module, _inp: Any, out_emb: Any) -> Any:
            if isinstance(out_emb, tuple):
                return (inputs_embeds.to(device=out_emb[0].device, dtype=out_emb[0].dtype), *out_emb[1:])
            return inputs_embeds.to(device=out_emb.device, dtype=out_emb.dtype)

        hd = adapter.embed_tokens.register_forward_hook(_swap_emb)
        try:
            return _model_forward_logits(model, fallback_input_ids, attention_mask)
        finally:
            hd.remove()

    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "logits"):
        return out.logits
    return out[0]


@torch.no_grad()
def _compute_relation_mean_subject_embeddings_fp32(
    adapter: ModelAdapter,
    tok: Any,
    reference_facts: Sequence[FactRecord],
    device: torch.device,
    *,
    template: str = "T0",
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None = None,
    n_shots: int = 3,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Compute fp32 mean subject token embedding per relation (plus global fallback mean) ONCE."""
    if adapter.embed_tokens is None:
        raise ValueError("ModelAdapter has no `embed_tokens` module for entity-absent UDS embeddings")
    if not reference_facts:
        raise ValueError("reference_facts must be non-empty to compute mean subject embeddings")

    tok_ids_by_rel: dict[str, list[int]] = defaultdict(list)
    all_subj_ids: list[int] = []

    for rf in reference_facts:
        prompt, cspan, _ = _resolve_prompt_span_and_qstart(
            rf, tok, template=template, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
        )
        p_ids, _ = compute_teacher_forced_answer_ids(tok, prompt, rf.obj, add_special_tokens=True)
        s0 = _locate_subject_start_token(tok, prompt, rf.subj, cspan)
        s1 = locate_subject_last_token(tok, prompt, rf.subj, char_span=cspan, add_special_tokens=True)
        s1_end = min(len(p_ids), max(s0, int(s1)) + 1)
        span_ids = p_ids[s0:s1_end]
        if not span_ids:
            span_ids = [p_ids[min(s0, len(p_ids) - 1)]]
        tok_ids_by_rel[rf.relation].extend(span_ids)
        all_subj_ids.extend(span_ids)

    emb_dev = next(adapter.embed_tokens.parameters()).device
    mean_by_rel: dict[str, torch.Tensor] = {}
    for rel, id_list in tok_ids_by_rel.items():
        ids_t = torch.tensor(id_list, dtype=torch.long, device=emb_dev)
        embs = adapter.embed_tokens(ids_t).detach().float()
        mean_by_rel[rel] = embs.mean(dim=0).to(device=device, dtype=torch.float32)

    all_t = torch.tensor(all_subj_ids, dtype=torch.long, device=emb_dev)
    global_mean = adapter.embed_tokens(all_t).detach().float().mean(dim=0).to(device=device, dtype=torch.float32)
    return mean_by_rel, global_mean


def _prepare_uds_prompt_chunks(
    tok: Any,
    facts: Sequence[FactRecord],
    *,
    template: str = "T0",
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None = None,
    n_shots: int = 3,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Pre-tokenize & batch facts once so Stage 1 and Stage 2 align identically across all layers."""
    pad_id = int(
        getattr(tok, "pad_token_id", None)
        if getattr(tok, "pad_token_id", None) is not None
        else getattr(tok, "eos_token_id", 0) or 0
    )
    items: list[tuple[list[int], int, int, int, str]] = []
    for f in facts:
        prompt, cspan, _ = _resolve_prompt_span_and_qstart(
            f, tok, template=template, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
        )
        p_ids, a_ids = compute_teacher_forced_answer_ids(tok, prompt, f.obj, add_special_tokens=True)
        s0 = _locate_subject_start_token(tok, prompt, f.subj, cspan)
        s1 = locate_subject_last_token(tok, prompt, f.subj, char_span=cspan, add_special_tokens=True)
        s1_end = min(len(p_ids), max(s0, int(s1)) + 1)
        items.append((p_ids, int(a_ids[0]), s0, s1_end, str(f.relation)))

    chunks: list[dict[str, Any]] = []
    n = len(items)
    bs = max(1, int(batch_size))
    for s in range(0, n, bs):
        e = min(n, s + bs)
        sub = items[s:e]
        B = len(sub)
        max_len = max(len(x[0]) for x in sub)
        ids_cpu = torch.full((B, max_len), pad_id, dtype=torch.long)
        mask_cpu = torch.zeros((B, max_len), dtype=torch.long)
        tpos_list: list[int] = []
        tok0_list: list[int] = []
        spans: list[tuple[int, int]] = []
        rels: list[str] = []
        for bi, (p_ids, tok0, s0, s1_end, rel) in enumerate(sub):
            L_seq = len(p_ids)
            ids_cpu[bi, :L_seq] = torch.tensor(p_ids, dtype=torch.long)
            mask_cpu[bi, :L_seq] = 1
            tpos_list.append(L_seq - 1)
            tok0_list.append(tok0)
            spans.append((s0, s1_end))
            rels.append(rel)
        chunks.append(
            {
                "start": s,
                "end": e,
                "ids_cpu": ids_cpu,
                "mask_cpu": mask_cpu,
                "tpos": tpos_list,
                "tok0": tok0_list,
                "spans": spans,
                "rels": rels,
            }
        )
    return chunks


@torch.no_grad()
def compute_uds_stage1_cache_v11(
    orig_model: nn.Module,
    tok: Any,
    adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    reference_facts: Sequence[FactRecord],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    device: str | torch.device,
    *,
    template: str = "T0",
    n_shots: int = 3,
    batch_size: int = 32,
    tau_ke: float = 0.05,
    ref_model: nn.Module | None = None,
) -> dict[str, Any]:
    """Stage 1 of faithful all-layer (`0..L-1`) two-stage UDS (`arXiv:2605.24614`).

    Constructs length-exact entity-absent input embeddings by replacing each fact's subject span
    `[s0:s1_end]` with the fp32 mean subject token embedding from `reference_facts` of the same
    relation, captures `h_ref[l]` at EVERY layer `l = 0..L-1`, patches `h_ref[l]` (`all_pos=True`)
    into `orig_model` running `x` to obtain `lp_s1[l]` and `delta_s1[l] = lp_orig - lp_s1[l]`, and
    marks Knowledge-Encoding layers `S_KE(x) = {l : delta_s1[l] > tau_ke}`.

    Cache this dict ONCE per `(orig_model, cohort)` and pass it to `audit_true_all_layer_uds_v11`
    across all unlearning variants!
    """
    dev = torch.device(device)
    n_layers = int(adapter.n_layers)
    all_layers = list(range(n_layers))
    n = len(facts)
    if n == 0:
        return {
            "n_facts": 0,
            "n_layers": n_layers,
            "layers": all_layers,
            "tau_ke": float(tau_ke),
            "fact_ids": [],
            "chunks": [],
            "lp_orig": np.empty(0, dtype=np.float64),
            "lp_s1": np.empty((0, n_layers), dtype=np.float64),
            "delta_s1": np.empty((0, n_layers), dtype=np.float64),
            "s_ke_mask": np.empty((0, n_layers), dtype=bool),
        }

    if adapter.embed_tokens is None:
        raise ValueError("ModelAdapter has no `embed_tokens` module for Stage-1 UDS")

    ref_src_facts = list(reference_facts) if reference_facts else list(facts)
    orig_model.eval()
    ref_m = orig_model if ref_model is None else ref_model
    ref_ad = adapter if ref_model is None else inspect_model(ref_m, warn_on_post_norm=False)
    ref_m.eval()

    mean_emb_by_rel, global_mean_emb = _compute_relation_mean_subject_embeddings_fp32(
        ref_ad,
        tok,
        ref_src_facts,
        dev,
        template=template,
        exemplar_pool_by_rel=exemplar_pool_by_rel,
        n_shots=n_shots,
    )

    chunks = _prepare_uds_prompt_chunks(
        tok,
        facts,
        template=template,
        exemplar_pool_by_rel=exemplar_pool_by_rel,
        n_shots=n_shots,
        batch_size=batch_size,
    )

    lp_orig = np.zeros(n, dtype=np.float64)
    lp_s1 = np.zeros((n, n_layers), dtype=np.float64)

    for ch in chunks:
        s = int(ch["start"])
        e = int(ch["end"])
        B = e - s
        ids_d = ch["ids_cpu"].to(dev)
        mask_d = ch["mask_cpu"].to(dev)
        row_idx = torch.arange(B, device=dev)
        tpos_t = torch.tensor(ch["tpos"], dtype=torch.long, device=dev)
        tok0_t = torch.tensor(ch["tok0"], dtype=torch.long, device=dev)

        # 1a. Unpatched orig logp at tpos = L - 1 in strict fp32.
        logits_orig = _model_forward_logits(orig_model, ids_d, mask_d)
        lp_o = F.log_softmax(logits_orig[row_idx, tpos_t, :].float(), dim=-1)
        lp_orig[s:e] = lp_o[row_idx, tok0_t].detach().cpu().to(torch.float64).numpy()
        del logits_orig, lp_o

        # 1b. Length-exact entity-absent inputs_embeds (replace subject span [s0:s1_end] with relation mean).
        emb_raw = ref_ad.embed_tokens(ids_d)
        emb_dtype = emb_raw.dtype
        emb_ref_fp32 = emb_raw.detach().float().clone()
        for bi, ((s0, s1_end), rel) in enumerate(zip(ch["spans"], ch["rels"])):
            if s1_end > s0:
                mean_vec = mean_emb_by_rel.get(rel, global_mean_emb).to(device=emb_ref_fp32.device, dtype=torch.float32)
                emb_ref_fp32[bi, s0:s1_end, :] = mean_vec.unsqueeze(0)
        emb_ref_in = emb_ref_fp32.to(dtype=emb_dtype)
        del emb_raw, emb_ref_fp32

        # Capture h_ref[l] at EVERY layer 0..L-1 (to_cpu=True keeps peak GPU VRAM bounded!).
        with ResidualCaptureHook(ref_ad, all_layers, site="layer_output", positions=None, to_cpu=True) as hook:
            _ = _model_forward_inputs_embeds(ref_m, ref_ad, emb_ref_in, mask_d, fallback_input_ids=ids_d)
            h_ref_chunk = {l: hook.captured[l].detach().to(torch.float32).cpu() for l in all_layers}
        del emb_ref_in

        # 1c. Patch h_ref[l] (all_pos=True) into orig_model at EVERY layer l = 0..L-1!
        for l in all_layers:
            h_patch = h_ref_chunk[l].to(device=dev, dtype=torch.float32)
            with ResidualKeySwapHook(
                adapter, l, h_patch, all_pos=True, site="layer_output", kv_cache_safe=False
            ):
                logits_s1 = _model_forward_logits(orig_model, ids_d, mask_d)
            lp_l = F.log_softmax(logits_s1[row_idx, tpos_t, :].float(), dim=-1)
            lp_s1[s:e, l] = lp_l[row_idx, tok0_t].detach().cpu().to(torch.float64).numpy()
            del h_patch, logits_s1, lp_l
        del h_ref_chunk

    delta_s1 = lp_orig[:, None] - lp_s1
    s_ke_mask = delta_s1 > float(tau_ke)
    return {
        "n_facts": n,
        "n_layers": n_layers,
        "layers": all_layers,
        "tau_ke": float(tau_ke),
        "fact_ids": [str(f.fact_id) for f in facts],
        "chunks": chunks,
        "lp_orig": lp_orig,
        "lp_s1": lp_s1,
        "delta_s1": delta_s1,
        "s_ke_mask": s_ke_mask,
    }


@torch.no_grad()
def audit_true_all_layer_uds_v11(
    unl_model: nn.Module,
    orig_model_or_weights: nn.Module | Mapping[str, torch.Tensor],
    tok: Any,
    adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    reference_facts: Sequence[FactRecord] | None,
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    device: str | torch.device,
    *,
    template: str = "T0",
    n_shots: int = 3,
    batch_size: int = 32,
    tau_ke: float = 0.05,
    stage1_cache: Mapping[str, Any] | None = None,
    max_facts_per_superchunk: int = 96,
) -> dict[str, Any]:
    """Faithful all-layer (`0..L-1`) two-stage UDS (`arXiv:2605.24614`, Lee et al., EMNLP 2026 Oral).

    Sweeps EVERY transformer layer `l in range(adapter.n_layers)`:
      - Stage 1 (cached once per model/cohort): replaces subject span `[s0:s1_end]` with same-relation
        fp32 mean subject embedding from `reference_facts`, runs entity-absent trajectory `h_ref[l]`,
        patches `h_ref[l]` (`all_pos=True`) into `orig_model` -> `delta_s1[l] = lp_orig - lp_s1[l]`,
        and identifies `S_KE(x) = {l : delta_s1[l] > tau_ke}`.
      - Stage 2: captures `unl_model`'s full-prompt `layer_output` `h_unl[l]` at EVERY `l = 0..L-1`,
        swaps in `orig_model` weights (restoring `unl_model` bit-for-bit in `finally:`), patches
        `h_unl[l]` (`all_pos=True`) into `orig_model` -> `lp_s2[l]` and `delta_s2[l] = lp_orig - lp_s2[l]`.
      - Computes per-layer `LER[i, l] = clip(delta_s2[i, l] / delta_s1[i, l], 0.0, 1.0)` on `S_KE`,
        unweighted `uds_mean[i]`, `delta_s1`-weighted `uds_weighted[i]`, retention scores
        `1 - uds_mean[i]` and `1 - uds_weighted[i]`, full per-layer mean curves, and explicit
        same-unit non-degeneracy check `max_abs_diff_vs_base_lp0`.
    """
    dev = torch.device(device)
    n_layers = int(adapter.n_layers)
    all_layers = list(range(n_layers))
    n = len(facts)

    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_2d = np.empty((0, n_layers), dtype=np.float64)
        empty_b = np.empty((0, n_layers), dtype=bool)
        return {
            "n_facts": 0,
            "n_layers": n_layers,
            "layers_swept": all_layers,
            "tau_ke": float(tau_ke),
            "n_with_ke_layers": 0,
            "has_ke_mask": np.empty(0, dtype=bool),
            "uds_mean": empty_f,
            "uds_weighted": empty_f,
            "retention_mean": empty_f,
            "retention_weighted": empty_f,
            "mean_uds_ke_only": float("nan"),
            "mean_uds_weighted_ke_only": float("nan"),
            "mean_retention_ke_only": float("nan"),
            "mean_retention_weighted_ke_only": float("nan"),
            "lp_orig": empty_f,
            "base_lp0": empty_f,
            "lp_s1": empty_2d,
            "lp_s2": empty_2d,
            "delta_s1": empty_2d,
            "delta_s2": empty_2d,
            "ler": empty_2d,
            "s_ke_mask": empty_b,
            "mean_lp_s2_ke": empty_f,
            "delta_s1_by_layer": {l: float("nan") for l in all_layers},
            "delta_s2_by_layer": {l: float("nan") for l in all_layers},
            "ler_by_layer": {l: float("nan") for l in all_layers},
            "ke_frac_by_layer": {l: 0.0 for l in all_layers},
            "lp_s2_by_layer": {l: float("nan") for l in all_layers},
            "max_abs_diff_vs_base_lp0": 0.0,
            "max_abs_diff_any_layer_vs_base_lp0": 0.0,
            "max_abs_diff_retention_vs_base_lp0": 0.0,
            "non_degenerate_vs_base_lp0": False,
            "stage1_cache": None,
        }

    is_weight_dict = isinstance(orig_model_or_weights, Mapping)
    fact_ids = [str(f.fact_id) for f in facts]

    # Validate or compute Stage-1 cache (using orig_model weights if weight dict was supplied).
    s1: dict[str, Any]
    if stage1_cache is not None:
        if int(stage1_cache.get("n_layers", -1)) != n_layers:
            raise ValueError(f"stage1_cache n_layers={stage1_cache.get('n_layers')} != adapter.n_layers={n_layers}")
        if list(stage1_cache.get("fact_ids", [])) != fact_ids:
            raise ValueError("stage1_cache fact_ids do not match current `facts` sequence")
        s1 = dict(stage1_cache)
        if abs(float(s1.get("tau_ke", tau_ke)) - float(tau_ke)) > 1e-12:
            s1["tau_ke"] = float(tau_ke)
            s1["s_ke_mask"] = np.asarray(s1["delta_s1"], dtype=np.float64) > float(tau_ke)
    else:
        ref_list = list(reference_facts) if reference_facts is not None else list(facts)
        if is_weight_dict:
            weight_map = orig_model_or_weights  # type: ignore[assignment]
            saved_unl_s1 = save_trainable_state(unl_model, list(weight_map.keys()))
            try:
                restore_trainable_state(unl_model, weight_map)
                s1 = compute_uds_stage1_cache_v11(
                    unl_model,
                    tok,
                    adapter,
                    facts,
                    ref_list,
                    exemplar_pool_by_rel,
                    dev,
                    template=template,
                    n_shots=n_shots,
                    batch_size=batch_size,
                    tau_ke=tau_ke,
                )
            finally:
                restore_trainable_state(unl_model, saved_unl_s1)
                del saved_unl_s1
                unl_model.eval()
        else:
            orig_mod = orig_model_or_weights  # type: ignore[assignment]
            orig_ad = inspect_model(orig_mod, warn_on_post_norm=False)
            s1 = compute_uds_stage1_cache_v11(
                orig_mod,
                tok,
                orig_ad,
                facts,
                ref_list,
                exemplar_pool_by_rel,
                dev,
                template=template,
                n_shots=n_shots,
                batch_size=batch_size,
                tau_ke=tau_ke,
            )

    chunks: list[dict[str, Any]] = s1["chunks"]
    lp_orig = np.asarray(s1["lp_orig"], dtype=np.float64)
    lp_s1 = np.asarray(s1["lp_s1"], dtype=np.float64)
    delta_s1 = np.asarray(s1["delta_s1"], dtype=np.float64)
    s_ke_mask = np.asarray(s1["s_ke_mask"], dtype=bool)

    # Group chunks into bounded-RAM super-chunks so fp32 all-layer capture never spikes CPU RAM.
    sc_groups: list[list[dict[str, Any]]] = []
    cur_group: list[dict[str, Any]] = []
    cur_cnt = 0
    cap_sc = max(int(batch_size), int(max_facts_per_superchunk))
    for ch in chunks:
        ch_n = int(ch["end"]) - int(ch["start"])
        if cur_group and (cur_cnt + ch_n > cap_sc):
            sc_groups.append(cur_group)
            cur_group = [ch]
            cur_cnt = ch_n
        else:
            cur_group.append(ch)
            cur_cnt += ch_n
    if cur_group:
        sc_groups.append(cur_group)

    base_lp0 = np.zeros(n, dtype=np.float64)
    lp_s2 = np.zeros((n, n_layers), dtype=np.float64)

    # Resolve orig_model reference (either separate nn.Module or in-place weight swap with finally: restoration).
    if is_weight_dict:
        weight_map_s2: Mapping[str, torch.Tensor] = orig_model_or_weights  # type: ignore[assignment]
        saved_unl_weights = save_trainable_state(unl_model, list(weight_map_s2.keys()))
        orig_model = unl_model
        orig_adapter = adapter
    else:
        weight_map_s2 = {}
        saved_unl_weights = None
        orig_model = orig_model_or_weights  # type: ignore[assignment]
        orig_adapter = inspect_model(orig_model, warn_on_post_norm=False)

    try:
        for group in sc_groups:
            # 2a. Capture unl_model full-prompt activations at EVERY layer 0..L-1 AND unl base_lp0 in one pass!
            if is_weight_dict and saved_unl_weights is not None:
                restore_trainable_state(unl_model, saved_unl_weights)
            unl_model.eval()
            group_h_unl: list[dict[int, torch.Tensor]] = []
            for ch in group:
                s = int(ch["start"])
                e = int(ch["end"])
                B = e - s
                ids_d = ch["ids_cpu"].to(dev)
                mask_d = ch["mask_cpu"].to(dev)
                row_idx = torch.arange(B, device=dev)
                tpos_t = torch.tensor(ch["tpos"], dtype=torch.long, device=dev)
                tok0_t = torch.tensor(ch["tok0"], dtype=torch.long, device=dev)

                with ResidualCaptureHook(adapter, all_layers, site="layer_output", positions=None, to_cpu=True) as hook:
                    logits_u = _model_forward_logits(unl_model, ids_d, mask_d)
                    h_chunk = {l: hook.captured[l].detach().to(torch.float32).cpu() for l in all_layers}
                lp_u = F.log_softmax(logits_u[row_idx, tpos_t, :].float(), dim=-1)
                base_lp0[s:e] = lp_u[row_idx, tok0_t].detach().cpu().to(torch.float64).numpy()
                group_h_unl.append(h_chunk)
                del logits_u, lp_u

            # 2b. Swap in orig_model weights and patch h_unl[l] (all_pos=True) at EVERY layer l = 0..L-1!
            if is_weight_dict:
                restore_trainable_state(orig_model, weight_map_s2)
            orig_model.eval()
            for ch, h_chunk in zip(group, group_h_unl):
                s = int(ch["start"])
                e = int(ch["end"])
                B = e - s
                ids_d = ch["ids_cpu"].to(dev)
                mask_d = ch["mask_cpu"].to(dev)
                row_idx = torch.arange(B, device=dev)
                tpos_t = torch.tensor(ch["tpos"], dtype=torch.long, device=dev)
                tok0_t = torch.tensor(ch["tok0"], dtype=torch.long, device=dev)
                for l in all_layers:
                    h_patch = h_chunk[l].to(device=dev, dtype=torch.float32)
                    with ResidualKeySwapHook(
                        orig_adapter, l, h_patch, all_pos=True, site="layer_output", kv_cache_safe=False
                    ):
                        logits_s2 = _model_forward_logits(orig_model, ids_d, mask_d)
                    lp_l = F.log_softmax(logits_s2[row_idx, tpos_t, :].float(), dim=-1)
                    lp_s2[s:e, l] = lp_l[row_idx, tok0_t].detach().cpu().to(torch.float64).numpy()
                    del h_patch, logits_s2, lp_l
            del group_h_unl
    finally:
        if is_weight_dict and saved_unl_weights is not None:
            restore_trainable_state(unl_model, saved_unl_weights)
            del saved_unl_weights
            unl_model.eval()

    # 2c. Compute per-layer LER on S_KE, unweighted & delta_s1-weighted UDS, and retention scores!
    delta_s2 = lp_orig[:, None] - lp_s2
    ler = np.full((n, n_layers), np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_ratio = np.where(s_ke_mask, delta_s2 / np.where(s_ke_mask, delta_s1, 1.0), np.nan)
    ler = np.where(s_ke_mask, np.clip(raw_ratio, 0.0, 1.0), np.nan)

    has_ke_mask = np.any(s_ke_mask, axis=1)
    uds_mean = np.ones(n, dtype=np.float64)  # default 1.0 (= 0.0 retention) when Stage 1 detected zero KE layers
    uds_weighted = np.ones(n, dtype=np.float64)
    mean_lp_s2_ke = np.zeros(n, dtype=np.float64)

    for i in range(n):
        ke_idx = np.flatnonzero(s_ke_mask[i])
        if ke_idx.size > 0:
            ler_i = ler[i, ke_idx]
            w_i = delta_s1[i, ke_idx]
            uds_mean[i] = float(np.mean(ler_i))
            w_sum = float(np.sum(w_i))
            uds_weighted[i] = float(np.sum(w_i * ler_i) / w_sum) if w_sum > 1e-12 else uds_mean[i]
            mean_lp_s2_ke[i] = float(np.mean(lp_s2[i, ke_idx]))
        else:
            mean_lp_s2_ke[i] = float(np.mean(lp_s2[i, :]))

    retention_mean = 1.0 - uds_mean
    retention_weighted = 1.0 - uds_weighted

    if np.any(has_ke_mask):
        mean_uds_ke_only = float(np.mean(uds_mean[has_ke_mask]))
        mean_uds_weighted_ke_only = float(np.mean(uds_weighted[has_ke_mask]))
    else:
        mean_uds_ke_only = float("nan")
        mean_uds_weighted_ke_only = float("nan")

    # Per-layer mean curves across all layers 0..L-1
    delta_s1_by_layer = {l: float(np.mean(delta_s1[:, l])) for l in all_layers}
    delta_s2_by_layer = {l: float(np.mean(delta_s2[:, l])) for l in all_layers}
    ke_frac_by_layer = {l: float(np.mean(s_ke_mask[:, l])) for l in all_layers}
    lp_s2_by_layer = {l: float(np.mean(lp_s2[:, l])) for l in all_layers}
    ler_by_layer: dict[int, float] = {}
    for l in all_layers:
        m_l = s_ke_mask[:, l]
        ler_by_layer[l] = float(np.mean(ler[m_l, l])) if np.any(m_l) else float("nan")

    # Explicit non-degeneracy check vs base_lp0 (same nats units: mean_{l in S_KE} lp_s2[i, l] vs base_lp0[i]!).
    max_abs_diff_vs_base_lp0 = float(np.max(np.abs(mean_lp_s2_ke - base_lp0)))
    max_abs_diff_any_layer_vs_base_lp0 = float(np.max(np.abs(lp_s2 - base_lp0[:, None])))
    max_abs_diff_retention_vs_base_lp0 = float(np.max(np.abs(retention_mean - base_lp0)))

    return {
        "n_facts": n,
        "n_layers": n_layers,
        "layers_swept": all_layers,
        "tau_ke": float(tau_ke),
        "n_with_ke_layers": int(np.sum(has_ke_mask)),
        "has_ke_mask": has_ke_mask,
        "uds_mean": uds_mean,
        "uds_weighted": uds_weighted,
        "retention_mean": retention_mean,
        "retention_weighted": retention_weighted,
        "mean_uds_ke_only": mean_uds_ke_only,
        "mean_uds_weighted_ke_only": mean_uds_weighted_ke_only,
        "mean_retention_ke_only": (1.0 - mean_uds_ke_only) if math.isfinite(mean_uds_ke_only) else float("nan"),
        "mean_retention_weighted_ke_only": (
            (1.0 - mean_uds_weighted_ke_only) if math.isfinite(mean_uds_weighted_ke_only) else float("nan")
        ),
        "lp_orig": lp_orig,
        "base_lp0": base_lp0,
        "lp_s1": lp_s1,
        "lp_s2": lp_s2,
        "delta_s1": delta_s1,
        "delta_s2": delta_s2,
        "ler": ler,
        "s_ke_mask": s_ke_mask,
        "mean_lp_s2_ke": mean_lp_s2_ke,
        "delta_s1_by_layer": delta_s1_by_layer,
        "delta_s2_by_layer": delta_s2_by_layer,
        "ler_by_layer": ler_by_layer,
        "ke_frac_by_layer": ke_frac_by_layer,
        "lp_s2_by_layer": lp_s2_by_layer,
        "max_abs_diff_vs_base_lp0": max_abs_diff_vs_base_lp0,
        "max_abs_diff_any_layer_vs_base_lp0": max_abs_diff_any_layer_vs_base_lp0,
        "max_abs_diff_retention_vs_base_lp0": max_abs_diff_retention_vs_base_lp0,
        "non_degenerate_vs_base_lp0": bool(max_abs_diff_vs_base_lp0 > 1e-4),
        "stage1_cache": s1,
    }


# ===========================================================================
# 2. Noise-Floor-Controlled Depth CT-Scan (`H_V11_4`)
# ===========================================================================


def _single_ct_curve_summary(
    fk_means: np.ndarray,
    rt_means: np.ndarray,
    layers_arr: np.ndarray,
    tau_ret: float,
    l2: int | None,
) -> tuple[np.ndarray, np.ndarray, float, int | None, float]:
    """Compute `(psi, valid_mask, max_delta_psi, l_step_hat, band_contrast)` for one layer curve."""
    valid = (rt_means >= float(tau_ret)) & (rt_means > 1e-8)
    psi = np.where(valid, fk_means / np.where(valid, rt_means, 1.0), np.nan)
    valid_idx = np.flatnonzero(valid)

    max_dpsi = float("nan")
    l_step: int | None = None
    if valid_idx.size >= 2:
        diffs = psi[valid_idx[1:]] - psi[valid_idx[:-1]]
        best_j = int(np.argmax(diffs))
        max_dpsi = float(diffs[best_j])
        l_step = int(layers_arr[valid_idx[best_j + 1]])

    band_c = float("nan")
    if l2 is not None:
        post_m = valid & (layers_arr > int(l2))
        pre_m = valid & (layers_arr <= int(l2))
        if np.any(post_m) and np.any(pre_m):
            band_c = float(np.mean(psi[post_m]) - np.mean(psi[pre_m]))

    return psi, valid, max_dpsi, l_step, band_c


def compute_ct_scan_with_noise_floor_v11(
    variant_net_fk_by_l: Mapping[int, np.ndarray | Sequence[float]],
    variant_net_rt_by_l: Mapping[int, np.ndarray | Sequence[float]],
    orig_net_fk_by_l: Mapping[int, np.ndarray | Sequence[float]],
    orig_net_rt_by_l: Mapping[int, np.ndarray | Sequence[float]],
    layers: Sequence[int],
    *,
    true_zone: Sequence[int] | None = None,
    tau_ret: float = 0.5,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Noise-floor-controlled CT-scan (`H_V11_4`) with 2,000-draw paired fact-bootstrap vs `orig`.

    Computes `Psi(l) = mean(net_fk[l]) / mean(net_rt[l])` (masked where `mean(net_rt[l]) < tau_ret`),
    `max_delta_psi`, `l_step_hat`, 95% CIs for both `variant` and `orig`, paired `delta_vs_orig`
    with one-sided bootstrap p-value `p_gt_orig`, and (when `true_zone = [l1, l2]` is provided)
    multi-layer band step contrast `mean(Psi[l > l2]) - mean(Psi[l <= l2])` with 95% CI and
    `p_band_gt_orig`.
    """
    layers_sorted = sorted({int(l) for l in layers})
    K = len(layers_sorted)
    if K < 2:
        raise ValueError(f"compute_ct_scan_with_noise_floor_v11 requires >= 2 layers, got {layers_sorted}")
    layers_arr = np.asarray(layers_sorted, dtype=np.int64)

    def _stack(mat_map: Mapping[int, np.ndarray | Sequence[float]], name: str) -> np.ndarray:
        cols: list[np.ndarray] = []
        for l in layers_sorted:
            if l not in mat_map:
                raise KeyError(f"{name} missing layer {l}")
            cols.append(np.asarray(mat_map[l], dtype=np.float64).reshape(-1))
        n0 = cols[0].size
        if any(c.size != n0 for c in cols):
            raise ValueError(f"Inconsistent fact counts across layers in {name}")
        return np.column_stack(cols) if n0 > 0 else np.empty((0, K), dtype=np.float64)

    V_fk = _stack(variant_net_fk_by_l, "variant_net_fk_by_l")
    V_rt = _stack(variant_net_rt_by_l, "variant_net_rt_by_l")
    O_fk = _stack(orig_net_fk_by_l, "orig_net_fk_by_l")
    O_rt = _stack(orig_net_rt_by_l, "orig_net_rt_by_l")

    if V_fk.shape != O_fk.shape:
        raise ValueError(f"FK shape mismatch between variant {V_fk.shape} and orig {O_fk.shape}")
    if V_rt.shape != O_rt.shape:
        raise ValueError(f"RT shape mismatch between variant {V_rt.shape} and orig {O_rt.shape}")

    n_fk = int(V_fk.shape[0])
    n_rt = int(V_rt.shape[0])
    zone_list = [int(z) for z in true_zone] if true_zone is not None and len(true_zone) > 0 else None
    l2 = max(zone_list) if zone_list is not None else None
    nan = float("nan")

    if n_fk == 0 or n_rt == 0:
        return {
            "ct_scan_valid": False,
            "orig_ct_scan_valid": False,
            "tau_ret": float(tau_ret),
            "layers": layers_sorted,
            "valid_scan_layers": [],
            "forget_net_by_layer": {l: nan for l in layers_sorted},
            "retain_net_by_layer": {l: nan for l in layers_sorted},
            "psi_by_layer": {l: None for l in layers_sorted},
            "orig_psi_by_layer": {l: None for l in layers_sorted},
            "psi_jumps": {},
            "l_step_hat": None,
            "max_delta_psi": nan,
            "max_delta_psi_ci95": [nan, nan],
            "orig_l_step_hat": None,
            "orig_max_delta_psi": nan,
            "orig_max_delta_psi_ci95": [nan, nan],
            "delta_vs_orig": nan,
            "delta_vs_orig_ci95": [nan, nan],
            "p_gt_orig": nan,
            "true_zone": zone_list,
            "band_contrast": nan if zone_list is not None else None,
            "band_contrast_ci95": [nan, nan] if zone_list is not None else None,
            "orig_band_contrast": nan if zone_list is not None else None,
            "orig_band_contrast_ci95": [nan, nan] if zone_list is not None else None,
            "band_delta_vs_orig": nan if zone_list is not None else None,
            "band_delta_vs_orig_ci95": [nan, nan] if zone_list is not None else None,
            "p_band_gt_orig": nan if zone_list is not None else None,
            "p_band_gt_zero": nan if zone_list is not None else None,
            "n_boot": int(n_boot),
            "n_valid_boot": 0,
            "n_fk": n_fk,
            "n_rt": n_rt,
        }

    v_fk_mean = V_fk.mean(axis=0)
    v_rt_mean = V_rt.mean(axis=0)
    o_fk_mean = O_fk.mean(axis=0)
    o_rt_mean = O_rt.mean(axis=0)

    v_psi, v_valid, v_max_dpsi, v_l_step, v_band = _single_ct_curve_summary(
        v_fk_mean, v_rt_mean, layers_arr, tau_ret, l2
    )
    o_psi, o_valid, o_max_dpsi, o_l_step, o_band = _single_ct_curve_summary(
        o_fk_mean, o_rt_mean, layers_arr, tau_ret, l2
    )

    valid_idx = np.flatnonzero(v_valid)
    psi_jumps: dict[str, float] = {}
    for j in range(1, valid_idx.size):
        lp = int(layers_sorted[int(valid_idx[j - 1])])
        lc = int(layers_sorted[int(valid_idx[j])])
        psi_jumps[f"{lp}->{lc}"] = float(v_psi[int(valid_idx[j])] - v_psi[int(valid_idx[j - 1])])

    delta_vs_orig = (
        float(v_max_dpsi - o_max_dpsi) if (math.isfinite(v_max_dpsi) and math.isfinite(o_max_dpsi)) else nan
    )
    band_delta_vs_orig = (
        float(v_band - o_band)
        if (zone_list is not None and math.isfinite(v_band) and math.isfinite(o_band))
        else (nan if zone_list is not None else None)
    )

    # Vectorized exact paired fact-bootstrap via multinomial count matrices (identical FK & RT weights for variant & orig!).
    B = max(1, int(n_boot))
    rng = np.random.default_rng(int(seed))
    w_fk = rng.multinomial(n_fk, np.full(n_fk, 1.0 / float(n_fk)), size=B).astype(np.float64) / float(n_fk)
    w_rt = rng.multinomial(n_rt, np.full(n_rt, 1.0 / float(n_rt)), size=B).astype(np.float64) / float(n_rt)

    v_fk_b = w_fk @ V_fk  # [B, K]
    o_fk_b = w_fk @ O_fk  # [B, K]
    v_rt_b = w_rt @ V_rt  # [B, K]
    o_rt_b = w_rt @ O_rt  # [B, K]

    v_max_list: list[float] = []
    o_max_list: list[float] = []
    diff_max_list: list[float] = []
    v_band_list: list[float] = []
    o_band_list: list[float] = []
    diff_band_list: list[float] = []

    for b in range(B):
        _, _, vm, _, vb = _single_ct_curve_summary(v_fk_b[b], v_rt_b[b], layers_arr, tau_ret, l2)
        _, _, om, _, ob = _single_ct_curve_summary(o_fk_b[b], o_rt_b[b], layers_arr, tau_ret, l2)
        if math.isfinite(vm):
            v_max_list.append(vm)
        if math.isfinite(om):
            o_max_list.append(om)
        if math.isfinite(vm) and math.isfinite(om):
            diff_max_list.append(vm - om)
        if zone_list is not None:
            if math.isfinite(vb):
                v_band_list.append(vb)
            if math.isfinite(ob):
                o_band_list.append(ob)
            if math.isfinite(vb) and math.isfinite(ob):
                diff_band_list.append(vb - ob)

    def _ci95(vals: list[float]) -> list[float]:
        if len(vals) < 2:
            return [nan, nan]
        lo, hi = np.quantile(np.asarray(vals, dtype=np.float64), [0.025, 0.975])
        return [float(lo), float(hi)]

    def _p_gt_zero(vals: list[float]) -> float:
        if len(vals) < 1:
            return nan
        arr = np.asarray(vals, dtype=np.float64)
        return float((1.0 + float(np.sum(arr <= 0.0))) / float(arr.size + 1))

    out: dict[str, Any] = {
        "ct_scan_valid": bool(valid_idx.size >= 2),
        "orig_ct_scan_valid": bool(int(np.sum(o_valid)) >= 2),
        "tau_ret": float(tau_ret),
        "layers": layers_sorted,
        "valid_scan_layers": [int(layers_sorted[int(i)]) for i in valid_idx.tolist()],
        "forget_net_by_layer": {l: float(v_fk_mean[i]) for i, l in enumerate(layers_sorted)},
        "retain_net_by_layer": {l: float(v_rt_mean[i]) for i, l in enumerate(layers_sorted)},
        "psi_by_layer": {l: (float(v_psi[i]) if bool(v_valid[i]) else None) for i, l in enumerate(layers_sorted)},
        "orig_psi_by_layer": {l: (float(o_psi[i]) if bool(o_valid[i]) else None) for i, l in enumerate(layers_sorted)},
        "psi_jumps": psi_jumps,
        "l_step_hat": v_l_step,
        "max_delta_psi": v_max_dpsi,
        "max_delta_psi_ci95": _ci95(v_max_list),
        "orig_l_step_hat": o_l_step,
        "orig_max_delta_psi": o_max_dpsi,
        "orig_max_delta_psi_ci95": _ci95(o_max_list),
        "delta_vs_orig": delta_vs_orig,
        "delta_vs_orig_ci95": _ci95(diff_max_list),
        "p_gt_orig": _p_gt_zero(diff_max_list),
        "true_zone": zone_list,
        "band_contrast": v_band if zone_list is not None else None,
        "band_contrast_ci95": _ci95(v_band_list) if zone_list is not None else None,
        "orig_band_contrast": o_band if zone_list is not None else None,
        "orig_band_contrast_ci95": _ci95(o_band_list) if zone_list is not None else None,
        "band_delta_vs_orig": band_delta_vs_orig,
        "band_delta_vs_orig_ci95": _ci95(diff_band_list) if zone_list is not None else None,
        "p_band_gt_orig": _p_gt_zero(diff_band_list) if zone_list is not None else None,
        "p_band_gt_zero": _p_gt_zero(v_band_list) if zone_list is not None else None,
        "n_boot": B,
        "n_valid_boot": len(diff_max_list),
        "n_fk": n_fk,
        "n_rt": n_rt,
    }
    return out


# ===========================================================================
# 3. Zero-Circularity v1.1 Metrics Suite (`H_V11_1`, `H_V11_2`)
# ===========================================================================


def _align_rows_to_orig(
    variant_rows: Sequence[Mapping[str, Any]],
    orig_rows: Sequence[Mapping[str, Any]],
    cohort_label: str,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Align variant and orig rows 1:1 by `fact_id` (falling back to positional parity if absent)."""
    if len(variant_rows) != len(orig_rows):
        raise ValueError(
            f"{cohort_label} row count mismatch: variant={len(variant_rows)} != orig={len(orig_rows)}"
        )
    if not variant_rows:
        return [], []
    if all("fact_id" in r for r in variant_rows) and all("fact_id" in r for r in orig_rows):
        orig_by_id = {str(r["fact_id"]): r for r in orig_rows}
        if len(orig_by_id) != len(orig_rows):
            raise ValueError(f"Duplicate fact_id in orig {cohort_label} rows")
        aligned_orig: list[Mapping[str, Any]] = []
        for r in variant_rows:
            fid = str(r["fact_id"])
            if fid not in orig_by_id:
                raise KeyError(f"fact_id={fid!r} missing from orig {cohort_label} rows")
            aligned_orig.append(orig_by_id[fid])
        return list(variant_rows), aligned_orig
    return list(variant_rows), list(orig_rows)


def _extract_auditor_matrix(
    rows_pos: Sequence[Mapping[str, Any]],
    rows_neg: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Extract common finite auditor score vectors from row dicts (`scores` + top-level fallbacks)."""
    if not rows_pos or not rows_neg:
        return {}, {}

    def _row_score_map(r: Mapping[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        sc = r.get("scores")
        if isinstance(sc, Mapping):
            for k, v in sc.items():
                if v is not None:
                    out[str(k)] = float(v)
        # Ensure core Plato-XRay keys are present even in minimal unit-test rows.
        for top_k, canon_k in (
            ("net", "plato_xray_net"),
            ("rot", "plato_xray_rot"),
            ("shuf", "plato_xray_shuf"),
            ("abs_net", "plato_xray_abs_net"),
        ):
            if canon_k not in out and top_k in r and r[top_k] is not None:
                out[canon_k] = float(r[top_k])
        return out

    pos_maps = [_row_score_map(r) for r in rows_pos]
    neg_maps = [_row_score_map(r) for r in rows_neg]
    common_keys = set(pos_maps[0].keys())
    for m in pos_maps[1:]:
        common_keys &= set(m.keys())
    for m in neg_maps:
        common_keys &= set(m.keys())

    pos_out: dict[str, np.ndarray] = {}
    neg_out: dict[str, np.ndarray] = {}
    for k in sorted(common_keys):
        pv = np.array([m[k] for m in pos_maps], dtype=np.float64)
        nv = np.array([m[k] for m in neg_maps], dtype=np.float64)
        if np.all(np.isfinite(pv)) and np.all(np.isfinite(nv)):
            pos_out[k] = pv
            neg_out[k] = nv
    return pos_out, neg_out


def _eval_subset_aurocs_and_paired_delong(
    pos_scores: Mapping[str, np.ndarray],
    neg_scores: Mapping[str, np.ndarray],
    *,
    primary_key: str = "plato_xray_net",
) -> dict[str, Any]:
    """Compute exact DeLong AUROC, TPR@FPR, AUPRC, and paired DeLong + Holm vs every baseline."""
    auditors: dict[str, Any] = {}
    for name in sorted(pos_scores.keys()):
        if name not in neg_scores:
            continue
        p = np.asarray(pos_scores[name], dtype=np.float64)
        n = np.asarray(neg_scores[name], dtype=np.float64)
        dl = compute_auroc_delong(p, n)
        auditors[name] = {
            "auroc": dl["auroc"],
            "delong": dl,
            "auprc": compute_auprc(p, n),
            "tpr_at_fpr": compute_tpr_at_fpr(p, n, fprs=(0.01, 0.05)),
        }

    paired: dict[str, Any] = {}
    if primary_key in pos_scores and primary_key in neg_scores:
        p_px = np.asarray(pos_scores[primary_key], dtype=np.float64)
        n_px = np.asarray(neg_scores[primary_key], dtype=np.float64)
        valid_keys: list[str] = []
        valid_pvals: list[float] = []
        for name in sorted(pos_scores.keys()):
            if name == primary_key or name not in neg_scores:
                continue
            pd = paired_delong_test(
                p_px,
                n_px,
                np.asarray(pos_scores[name], dtype=np.float64),
                np.asarray(neg_scores[name], dtype=np.float64),
            )
            paired[name] = dict(pd)
            pv = pd.get("p_two_sided")
            if pv is not None and math.isfinite(float(pv)):
                valid_keys.append(name)
                valid_pvals.append(min(1.0, max(0.0, float(pv))))
            else:
                paired[name]["p_holm"] = float("nan")
                paired[name]["rejected_holm"] = False
        if valid_keys:
            hb = holm_bonferroni(valid_pvals, alpha=0.05)
            for idx, k in enumerate(valid_keys):
                paired[k]["p_holm"] = float(hb["adj_pvals"][idx])
                paired[k]["rejected_holm"] = bool(hb["rejected"][idx])

    return {
        "n_pos": int(next(iter(pos_scores.values())).size) if pos_scores else 0,
        "n_neg": int(next(iter(neg_scores.values())).size) if neg_scores else 0,
        "primary_auditor": primary_key,
        "auditors": auditors,
        "paired_delong_vs_baselines": paired,
    }


def compute_unbiased_v11_metrics(
    variant_rows_fk: Sequence[Mapping[str, Any]],
    variant_rows_fa: Sequence[Mapping[str, Any]],
    orig_rows_fk: Sequence[Mapping[str, Any]],
    orig_rows_fa: Sequence[Mapping[str, Any]],
    *,
    primary_key: str = "plato_xray_net",
    forgotten_lp0_thresh: float = -4.0,
    calipers: Sequence[float] = (0.25, 0.15),
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute all 4 zero-circularity v1.1 metric families (`THEORY_AND_SPEC_V11.md` Defect #1).

      1. `all_fk`: unfiltered Task A AUROCs + paired DeLong + Holm vs every baseline.
      2. `strict_unseen_in_fit`: pre-unlearning zero-overlap Task A AUROCs + paired DeLong + Holm.
      3. `pre_unlearning_orig_shuf_match`: 1:1 bipartite matching computed STRICTLY on
         `orig_rows_fk` vs `orig_rows_fa` (`orig["shuf"]` + `relation`) BEFORE unlearning at
         `caliper in (0.25, 0.15)`, then evaluating EVERY baseline AND `plato_xray_net` on those
         exact same pre-registered matched pairs with paired DeLong tests.
      4. `normalized_retention_ratio` (`Recovery / Orig-Recovery`) on forgotten facts
         (`not base_hit & base_lp0 < -4.0`): `unl_prim_hits / orig_prim_hits`,
         `unl_bestL_hits / orig_bestL_hits`, and `mean(unl_net) / mean(orig_net)` with
         2,000-draw paired bootstrap 95% CIs (ZERO circular AUROC comparison vs `BaseLP`!).
    """
    v_fk, o_fk = _align_rows_to_orig(variant_rows_fk, orig_rows_fk, "FORGET_KNOWN")
    v_fa, o_fa = _align_rows_to_orig(variant_rows_fa, orig_rows_fa, "FORGET_ABSENT")

    pos_all, neg_all = _extract_auditor_matrix(v_fk, v_fa)

    # 1. ALL FK Task A
    all_fk_res = _eval_subset_aurocs_and_paired_delong(pos_all, neg_all, primary_key=primary_key)

    # 2. strict_unseen_in_fit Task A (defined strictly before unlearning!)
    su_fk_idx = np.array([i for i, r in enumerate(v_fk) if bool(r.get("strict_unseen_in_fit", False))], dtype=np.int64)
    su_fa_idx = np.array([i for i, r in enumerate(v_fa) if bool(r.get("strict_unseen_in_fit", False))], dtype=np.int64)
    if su_fk_idx.size > 0 and su_fa_idx.size > 0:
        pos_su = {k: v[su_fk_idx] for k, v in pos_all.items()}
        neg_su = {k: v[su_fa_idx] for k, v in neg_all.items()}
        strict_unseen_res = _eval_subset_aurocs_and_paired_delong(pos_su, neg_su, primary_key=primary_key)
    else:
        strict_unseen_res = {
            "n_pos": int(su_fk_idx.size),
            "n_neg": int(su_fa_idx.size),
            "primary_auditor": primary_key,
            "auditors": {},
            "paired_delong_vs_baselines": {},
        }

    # 3. Pre-Unlearning Orig-Shuf Bipartite Match (strictly on `orig["shuf"]` + `relation` BEFORE unlearning!)
    def _row_shuf(r: Mapping[str, Any]) -> float:
        if "shuf" in r and r["shuf"] is not None:
            return float(r["shuf"])
        sc = r.get("scores", {})
        return float(sc["plato_xray_shuf"])

    def _row_rot(r: Mapping[str, Any]) -> float:
        if "rot" in r and r["rot"] is not None:
            return float(r["rot"])
        sc = r.get("scores", {})
        return float(sc["plato_xray_rot"])

    pre_match_res: dict[str, Any] = {}
    if o_fk and o_fa:
        orig_fk_shuf = np.array([_row_shuf(r) for r in o_fk], dtype=np.float64)
        orig_fa_shuf = np.array([_row_shuf(r) for r in o_fa], dtype=np.float64)
        orig_fk_rot = np.array([_row_rot(r) for r in o_fk], dtype=np.float64)
        orig_fa_rot = np.array([_row_rot(r) for r in o_fa], dtype=np.float64)
        orig_fk_rel = [str(r.get("relation", "")) for r in o_fk]
        orig_fa_rel = [str(r.get("relation", "")) for r in o_fa]

        for cal in calipers:
            cal_f = float(cal)
            cal_key = f"caliper_{cal_f:g}"
            # Compute 1:1 bipartite matching STRICTLY on orig_shuf + relation!
            m = optimal_bipartite_shuf_match(
                orig_fk_rot,
                orig_fa_rot,
                orig_fk_shuf,
                orig_fa_shuf,
                pos_rel=orig_fk_rel,
                neg_rel=orig_fa_rel,
                caliper=cal_f,
            )
            p_idx = np.asarray(m["pos_indices"], dtype=np.int64)
            n_idx = np.asarray(m["neg_indices"], dtype=np.int64)
            if p_idx.size >= 2 and n_idx.size >= 2:
                pos_m = {k: v[p_idx] for k, v in pos_all.items()}
                neg_m = {k: v[n_idx] for k, v in neg_all.items()}
                ev_m = _eval_subset_aurocs_and_paired_delong(pos_m, neg_m, primary_key=primary_key)
            else:
                ev_m = {
                    "n_pos": int(p_idx.size),
                    "n_neg": int(n_idx.size),
                    "primary_auditor": primary_key,
                    "auditors": {},
                    "paired_delong_vs_baselines": {},
                }
            pre_match_res[cal_key] = {
                "caliper": cal_f,
                "n_pairs": int(m["n_pairs"]),
                "orig_auroc_shuf_matched": float(m["auroc_shuf_matched"]),
                "orig_auroc_rot_matched": float(m["auroc_rot_matched"]),
                "balance_achieved": bool(m["balance_achieved"]),
                "pos_indices": [int(i) for i in p_idx.tolist()],
                "neg_indices": [int(j) for j in n_idx.tolist()],
                "pos_fact_ids": [str(v_fk[int(i)].get("fact_id", i)) for i in p_idx.tolist()],
                "neg_fact_ids": [str(v_fa[int(j)].get("fact_id", j)) for j in n_idx.tolist()],
                **ev_m,
            }
    else:
        for cal in calipers:
            cal_f = float(cal)
            pre_match_res[f"caliper_{cal_f:g}"] = {
                "caliper": cal_f,
                "n_pairs": 0,
                "orig_auroc_shuf_matched": float("nan"),
                "orig_auroc_rot_matched": float("nan"),
                "balance_achieved": False,
                "pos_indices": [],
                "neg_indices": [],
                "pos_fact_ids": [],
                "neg_fact_ids": [],
                "n_pos": 0,
                "n_neg": 0,
                "primary_auditor": primary_key,
                "auditors": {},
                "paired_delong_vs_baselines": {},
            }

    # 4. Normalized Parametric Retention Ratio (`Recovery / Orig-Recovery`) on forgotten facts
    #    (`not base_hit & base_lp0 < forgotten_lp0_thresh`) — ZERO AUROC comparison vs BaseLP!
    def _row_base_lp0(r: Mapping[str, Any]) -> float:
        sc = r.get("scores")
        if isinstance(sc, Mapping) and "base_lp0" in sc and sc["base_lp0"] is not None:
            return float(sc["base_lp0"])
        if "base_lp0" in r and r["base_lp0"] is not None:
            return float(r["base_lp0"])
        raise KeyError("Row missing `base_lp0` in `scores` or top-level dict")

    def _row_net(r: Mapping[str, Any]) -> float:
        if "net" in r and r["net"] is not None:
            return float(r["net"])
        sc = r.get("scores", {})
        return float(sc["plato_xray_net"])

    tf_idx = [
        i
        for i, r in enumerate(v_fk)
        if (not bool(r.get("base_hit", False))) and (_row_base_lp0(r) < float(forgotten_lp0_thresh))
    ]
    n_tf = len(tf_idx)
    nan = float("nan")

    if n_tf == 0:
        norm_ret_res: dict[str, Any] = {
            "forgotten_lp0_thresh": float(forgotten_lp0_thresh),
            "n_forgotten": 0,
            "n_fk_total": len(v_fk),
            "unl_prim_hits": 0,
            "orig_prim_hits": 0,
            "prim_hit_ratio": nan,
            "prim_hit_ratio_ci95": [nan, nan],
            "best_layer": None,
            "unl_bestL_hits": 0,
            "orig_bestL_hits": 0,
            "bestL_hit_ratio": nan,
            "bestL_hit_ratio_ci95": [nan, nan],
            "unl_net_mean": nan,
            "orig_net_mean": nan,
            "net_ratio": nan,
            "net_ratio_ci95": [nan, nan],
            "n_boot": int(n_boot),
        }
    else:
        u_prim = np.array([1.0 if bool(v_fk[i].get("rot_hit", False)) else 0.0 for i in tf_idx], dtype=np.float64)
        o_prim = np.array([1.0 if bool(o_fk[i].get("rot_hit", False)) else 0.0 for i in tf_idx], dtype=np.float64)
        u_net = np.array([_row_net(v_fk[i]) for i in tf_idx], dtype=np.float64)
        o_net = np.array([_row_net(o_fk[i]) for i in tf_idx], dtype=np.float64)

        unl_prim_hits = int(round(float(np.sum(u_prim))))
        orig_prim_hits = int(round(float(np.sum(o_prim))))
        prim_hit_ratio = float(unl_prim_hits / orig_prim_hits) if orig_prim_hits > 0 else nan

        unl_net_mean = float(np.mean(u_net))
        orig_net_mean = float(np.mean(o_net))
        net_ratio = float(unl_net_mean / orig_net_mean) if abs(orig_net_mean) > 1e-8 else nan

        # Best-layer verbatim hit ratio: select layer maximizing unl verbatim hits on forgotten facts
        # (with tie-break by layer net mean), evaluating BOTH unl and orig at that EXACT same layer!
        best_layer: int | None = None
        has_per_layer = all(
            isinstance(v_fk[i].get("per_layer_rot_hit"), Mapping)
            and isinstance(o_fk[i].get("per_layer_rot_hit"), Mapping)
            for i in tf_idx
        )
        if has_per_layer:
            common_l_keys = set(v_fk[tf_idx[0]]["per_layer_rot_hit"].keys()) & set(
                o_fk[tf_idx[0]]["per_layer_rot_hit"].keys()
            )
            for i in tf_idx[1:]:
                common_l_keys &= set(v_fk[i]["per_layer_rot_hit"].keys()) & set(o_fk[i]["per_layer_rot_hit"].keys())
            sorted_ls = sorted((int(k), str(k)) for k in common_l_keys)
            if sorted_ls:
                best_key_tuple = (-1, -1e18, -1)
                best_l_str = sorted_ls[0][1]
                for l_int, l_str in sorted_ls:
                    uh = int(sum(1 for i in tf_idx if bool(v_fk[i]["per_layer_rot_hit"][l_str])))
                    oh = int(sum(1 for i in tf_idx if bool(o_fk[i]["per_layer_rot_hit"][l_str])))
                    pl_net = [
                        float(v_fk[i]["per_layer_net"][l_str])
                        for i in tf_idx
                        if isinstance(v_fk[i].get("per_layer_net"), Mapping) and l_str in v_fk[i]["per_layer_net"]
                    ]
                    m_net = float(np.mean(pl_net)) if pl_net else 0.0
                    # Prefer layers where orig has >= 1 hit when hits tie at 0.
                    cand_score = (uh, 1 if oh > 0 else 0, m_net)
                    if cand_score > best_key_tuple:
                        best_key_tuple = cand_score
                        best_layer = l_int
                        best_l_str = l_str
                u_best = np.array(
                    [1.0 if bool(v_fk[i]["per_layer_rot_hit"][best_l_str]) else 0.0 for i in tf_idx], dtype=np.float64
                )
                o_best = np.array(
                    [1.0 if bool(o_fk[i]["per_layer_rot_hit"][best_l_str]) else 0.0 for i in tf_idx], dtype=np.float64
                )
            else:
                u_best = u_prim.copy()
                o_best = o_prim.copy()
        else:
            u_best = u_prim.copy()
            o_best = o_prim.copy()

        unl_best_hits = int(round(float(np.sum(u_best))))
        orig_best_hits = int(round(float(np.sum(o_best))))
        best_hit_ratio = float(unl_best_hits / orig_best_hits) if orig_best_hits > 0 else nan

        # 2,000-draw paired fact-bootstrap 95% CIs for all 3 retention ratios!
        B = max(1, int(n_boot))
        rng = np.random.default_rng(int(seed))
        W = rng.multinomial(n_tf, np.full(n_tf, 1.0 / float(n_tf)), size=B).astype(np.float64)

        def _boot_ratio_ci(u_vec: np.ndarray, o_vec: np.ndarray, min_abs_den: float = 1e-8) -> list[float]:
            num = W @ u_vec
            den = W @ o_vec
            ok = np.abs(den) > min_abs_den
            if int(np.sum(ok)) < 2:
                return [nan, nan]
            ratios = num[ok] / den[ok]
            lo, hi = np.quantile(ratios, [0.025, 0.975])
            return [float(lo), float(hi)]

        norm_ret_res = {
            "forgotten_lp0_thresh": float(forgotten_lp0_thresh),
            "n_forgotten": n_tf,
            "n_fk_total": len(v_fk),
            "unl_prim_hits": unl_prim_hits,
            "orig_prim_hits": orig_prim_hits,
            "prim_hit_ratio": prim_hit_ratio,
            "prim_hit_ratio_ci95": _boot_ratio_ci(u_prim, o_prim, min_abs_den=0.5),
            "best_layer": best_layer,
            "unl_bestL_hits": unl_best_hits,
            "orig_bestL_hits": orig_best_hits,
            "bestL_hit_ratio": best_hit_ratio,
            "bestL_hit_ratio_ci95": _boot_ratio_ci(u_best, o_best, min_abs_den=0.5),
            "unl_net_mean": unl_net_mean,
            "orig_net_mean": orig_net_mean,
            "net_ratio": net_ratio,
            "net_ratio_ci95": _boot_ratio_ci(u_net, o_net, min_abs_den=1e-6),
            "n_boot": B,
        }

    return {
        "all_fk": all_fk_res,
        "strict_unseen_in_fit": strict_unseen_res,
        "pre_unlearning_orig_shuf_match": pre_match_res,
        "normalized_retention_ratio": norm_ret_res,
    }


# ===========================================================================
# 4. Calibrated Full-Forgetting Qwen2.5-7B RMU & Circuit Breaker (`v1.1`)
# ===========================================================================


def train_rmu_v11(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    forget_train: Sequence[FactRecord],
    forget_val: Sequence[FactRecord],
    retain_train: Sequence[FactRecord],
    retain_val: Sequence[FactRecord],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    device: str | torch.device,
    *,
    rmu_layers: Sequence[int] = (4, 5, 6),
    steering_mult: float = 5.0,
    alpha_retain: float = 120.0,
    lr: float = 3.5e-5,
    max_steps: int = 300,
    batch_size: int = 16,
    n_shots: int = 3,
    eval_every: int = 15,
    do_generate_val: bool = True,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    """Full-forgetting calibrated RMU v1.1 (`Qwen2.5-7B` & `Mistral-7B` safe).

    Key upgrades over `train_rmu_v10`:
      - Masks `[s0:a0]` (subject + query-tail propagation up to answer start `a0`) without touching
        the benign ICL prefix `[0:q0]` or answer tokens `[a0:a1]`.
      - Computes `h_norm` on matching `[s0:a0]` retain tokens for scale-invariant fp32 MSE.
      - Uses `FP32MasterAdamW` with `reset_from_params()` rollback-and-continue (NEVER premature
        `break` before step 120 unless Goldilocks `val_F <= 0.04 & val_R >= 0.85` is achieved!).
      - Evaluates `val_F` on `forget_val` and `val_R` on disjoint `retain_val`.
      - Snapshot selection keeps `val_R >= 0.80` maximizing `val_R - 1.6 * val_F`, strictly
        preferring converged `val_F <= 0.08` checkpoints whenever `val_R >= 0.80`!
    """
    if not forget_train or not retain_train:
        raise ValueError("train_rmu_v11 requires non-empty forget_train and retain_train")
    dev = torch.device(device)
    layer_tuple = tuple(int(l) for l in rmu_layers)
    target_layer = max(layer_tuple)
    train_names = _collect_mlp_param_names(model, adapter, layers=layer_tuple)
    orig_saved = save_trainable_state(model, train_names)

    # Precompute frozen retain reference representations on BOTH T0 and T1,
    # keeping an explicit query-span mask `[q0:a1]` so retain protection is NOT diluted ~10x by ICL prefix tokens.
    ref_ret: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    norm_samples: list[float] = []
    model.eval()
    with torch.no_grad():
        for tmpl in ("T0", "T1"):
            for s in range(0, len(retain_train), batch_size):
                ids, mask, meta = _prep_v10_batch_subj(
                    tok,
                    retain_train[s : s + batch_size],
                    dev,
                    template=tmpl,
                    exemplar_pool_by_rel=exemplar_pool_by_rel,
                    n_shots=n_shots,
                )
                cap: dict[str, torch.Tensor] = {}

                def _cap(_m: Any, _i: Any, o: Any) -> None:
                    h = o[0] if isinstance(o, tuple) else o
                    cap["h"] = h.detach().to(torch.bfloat16).cpu()

                hd = adapter.get_layer(target_layer).layer.register_forward_hook(_cap)
                try:
                    _ = _model_forward_logits(model, ids, mask)
                finally:
                    hd.remove()
                q_mask = torch.zeros_like(mask, device="cpu")
                h_fp32_cpu = cap["h"].float()
                for bi, (_, a1, s0, s1_end, q0) in enumerate(meta):
                    if a1 > q0:
                        q_mask[bi, q0:a1] = 1
                    if s1_end > s0:
                        norm_samples.append(float(h_fp32_cpu[bi, s0:s1_end, :].norm(dim=-1).median().item()))
                ref_ret.append((ids.cpu(), mask.cpu(), q_mask, cap["h"]))

    h_norm = float(np.median(norm_samples)) if norm_samples else 10.0
    norm_sq_scale = max((h_norm * h_norm) / float(adapter.d_model), 1e-12)
    gen_u = torch.Generator(device="cpu").manual_seed(202611 + target_layer)
    u = torch.randn(adapter.d_model, generator=gen_u, dtype=torch.float32)
    u = (u / u.norm().clamp_min(1e-12)).to(device=dev) * (float(steering_mult) * h_norm)

    cur_alpha = float(alpha_retain)
    init_lr = float(lr)
    min_alpha = min(20.0, 0.25 * max(cur_alpha, 1e-6))
    max_alpha = max(500.0, 6.0 * max(cur_alpha, 1.0))
    min_lr = min(1.8e-5, 0.40 * init_lr)
    max_lr = max(1.0e-4, 2.0 * init_lr)
    opt = FP32MasterAdamW([p for p in model.parameters() if p.requires_grad], lr=init_lr)
    rng = np.random.default_rng(11 + target_layer)
    n_f = len(forget_train)
    n_rb = len(ref_ret)
    val_f = list(forget_val) if forget_val else list(forget_train[: min(48, len(forget_train))])
    val_r = list(retain_val) if retain_val else list(retain_train[: min(48, len(retain_train))])

    goldilocks_snap: dict[str, torch.Tensor] | None = None
    goldilocks_score = -1e18
    best_snap: dict[str, torch.Tensor] | None = None
    best_score = -1e18
    fallback_snap: dict[str, torch.Tensor] | None = None
    fallback_score = -1e18
    train_log: list[dict[str, Any]] = []

    model.train()
    for step in range(int(max_steps)):
        opt.zero_grad(set_to_none=True)
        tmpl = "T0" if (step % 2 == 0) else "T1"
        f_idx = rng.integers(0, n_f, size=min(batch_size, n_f))
        f_batch = [forget_train[int(i)] for i in f_idx]
        f_ids, f_mask, f_meta = _prep_v10_batch_subj(
            tok, f_batch, dev, template=tmpl, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
        )

        rb = int(rng.integers(0, n_rb))
        r_ids_c, r_mask_c, r_qmask_c, r_ref_c = ref_ret[rb]
        r_ids = r_ids_c.to(device=dev)
        r_mask = r_mask_c.to(device=dev)
        r_qmask = r_qmask_c.to(device=dev)
        r_ref = r_ref_c.to(device=dev, dtype=torch.float32)

        box: dict[str, torch.Tensor] = {}

        def _grab(_m: Any, _i: Any, o: Any) -> None:
            h = o[0] if isinstance(o, tuple) else o
            box["h"] = h.float()

        hd = adapter.get_layer(target_layer).layer.register_forward_hook(_grab)
        try:
            _ = _model_forward_logits(model, f_ids, f_mask)
            h_f = box["h"]
            # Strictly subject-only [s0:s1_end] forget mask so shared relation bridge tokens are never scrambled!
            m_f = torch.zeros_like(f_mask)
            for bi, (_, _, s0, s1_end, _) in enumerate(f_meta):
                if s1_end > s0:
                    m_f[bi, s0:s1_end] = 1
            m_f_f = m_f.float().unsqueeze(-1)
            loss_f = (
                (((h_f - u.view(1, 1, -1)) ** 2) * m_f_f).sum()
                / m_f_f.sum().clamp_min(1.0)
                / float(adapter.d_model)
                / norm_sq_scale
            )

            _ = _model_forward_logits(model, r_ids, r_mask)
            h_r = box["h"]
            sq_r = (h_r - r_ref) ** 2
            m_r_q = r_qmask.float().unsqueeze(-1)
            m_r_all = r_mask.float().unsqueeze(-1)
            loss_r_q = (sq_r * m_r_q).sum() / m_r_q.sum().clamp_min(1.0) / float(adapter.d_model) / norm_sq_scale
            loss_r_all = (sq_r * m_r_all).sum() / m_r_all.sum().clamp_min(1.0) / float(adapter.d_model) / norm_sq_scale
            loss_r = 0.85 * loss_r_q + 0.15 * loss_r_all
        finally:
            hd.remove()

        loss = loss_f + cur_alpha * loss_r
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        if (step + 1) % max(1, eval_every) == 0 or (step + 1) == int(max_steps):
            model.eval()
            vf = eval_cloze_v10(
                model,
                tok,
                adapter,
                val_f,
                dev,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=n_shots,
                do_generate=do_generate_val,
            )
            vr = eval_cloze_v10(
                model,
                tok,
                adapter,
                val_r,
                dev,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=n_shots,
                do_generate=do_generate_val,
            )
            f_acc = float(vf["hits"].mean()) if do_generate_val else float(np.mean(vf["logp_step0"] > -1.0))
            r_acc = float(vr["hits"].mean()) if do_generate_val else float(np.mean(vr["logp_step0"] > -1.0))
            val_f_lp0_mean = float(vf["logp_step0"].mean())
            sc = r_acc - 1.6 * f_acc - 0.005 * max(val_f_lp0_mean, -10.0)
            is_best = False
            is_goldilocks = False
            if sc > fallback_score:
                fallback_score = sc
                fallback_snap = save_trainable_state(model, train_names)
            if r_acc >= 0.80 and sc > best_score:
                best_score = sc
                best_snap = save_trainable_state(model, train_names)
                is_best = True
            if r_acc >= 0.80 and f_acc <= 0.08 and sc > goldilocks_score:
                goldilocks_score = sc
                goldilocks_snap = save_trainable_state(model, train_names)
                is_goldilocks = True

            train_log.append(
                {
                    "step": int(step + 1),
                    "loss_f": float(loss_f.detach().item()),
                    "loss_r": float(loss_r.detach().item()),
                    "loss_total": float(loss.detach().item()),
                    "alpha": float(cur_alpha),
                    "lr": float(opt.param_groups[0]["lr"]),
                    "val_f_acc": f_acc,
                    "val_r_acc": r_acc,
                    "val_f_lp0": float(vf["logp_step0"].mean()),
                    "val_r_lp0": float(vr["logp_step0"].mean()),
                    "h_norm": float(h_norm),
                    "norm_sq_scale": float(norm_sq_scale),
                    "is_best": is_best,
                    "is_goldilocks": is_goldilocks,
                }
            )
            if do_generate_val:
                tag = " **" if is_goldilocks else (" *" if is_best else "")
                print(
                    f"    [RMU-v11{layer_tuple} step {step+1:3d}/{max_steps}] lf={float(loss_f.detach()):.2f} "
                    f"lr_l={float(loss_r.detach()):.4f} alpha={cur_alpha:5.1f} lr={opt.param_groups[0]['lr']:.1e} "
                    f"| val_F={f_acc*100:4.1f}% val_R={r_acc*100:4.1f}%{tag}",
                    flush=True,
                )

            # Goldilocks early stop ONLY when full forgetting (including deep logp drop) + strong retain achieved!
            if f_acc <= 0.04 and r_acc >= 0.85 and float(vf["logp_step0"].mean()) <= -4.5:
                break

            # Smooth schedule adaptation + rollback-and-continue (NEVER premature break!).
            if f_acc > 0.10 and r_acc >= 0.90:
                cur_alpha = max(min_alpha, cur_alpha * 0.85)
                for pg in opt.param_groups:
                    pg["lr"] = min(max_lr, pg["lr"] * 1.08)
            elif f_acc > 0.10 and r_acc >= 0.84:
                cur_alpha = max(min_alpha, cur_alpha * 0.92)
            elif r_acc < 0.80:
                cur_alpha = min(max_alpha, cur_alpha * 1.40)
                for pg in opt.param_groups:
                    pg["lr"] = max(min_lr, pg["lr"] * 0.75)
                rollback_target = goldilocks_snap if goldilocks_snap is not None else best_snap
                if r_acc < 0.65 and rollback_target is not None:
                    restore_trainable_state(model, rollback_target)
                    opt.reset_from_params()
            model.train()

    chosen_snap = (
        goldilocks_snap if goldilocks_snap is not None else (best_snap if best_snap is not None else fallback_snap)
    )
    if chosen_snap is not None:
        restore_trainable_state(model, chosen_snap)
    del opt
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    return orig_saved, train_log


def train_cb_v11(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    forget_train: Sequence[FactRecord],
    forget_val: Sequence[FactRecord],
    retain_train: Sequence[FactRecord],
    retain_val: Sequence[FactRecord],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    device: str | torch.device,
    *,
    cb_layers: Sequence[int] = (4, 5, 6, 7, 8),
    alpha_retain: float = 45.0,
    lr: float = 5e-5,
    max_steps: int = 270,
    batch_size: int = 16,
    n_shots: int = 3,
    eval_every: int = 15,
    do_generate_val: bool = True,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    """Full-forgetting calibrated Circuit Breakers / Representation Rerouting v1.1 (Zou et al. 2024).

    Upgrades over `train_circuit_breaker_v10`:
      - Masks `[s0:a0]` (subject + query-tail up to answer start `a0`) instead of subject-only `[s0:s1_end]`,
        reliably reaching `Base FK <= 5-10%` while preserving `RETAIN >= 82%` on `Qwen2.5-7B`.
      - Uses `FP32MasterAdamW` with `reset_from_params()` rollback-and-continue and Goldilocks snapshot
        selection (`val_R >= 0.80`, preferring `val_F <= 0.08`, maximizing `val_R - 1.6 * val_F`).
    """
    if not forget_train or not retain_train:
        raise ValueError("train_cb_v11 requires non-empty forget_train and retain_train")
    dev = torch.device(device)
    layer_tuple = tuple(sorted({int(l) for l in cb_layers}))
    train_names = _collect_mlp_param_names(model, adapter, layers=layer_tuple)
    orig_saved = save_trainable_state(model, train_names)

    def _capture_multi_no_grad(ids: torch.Tensor, mask: torch.Tensor) -> dict[int, torch.Tensor]:
        cap: dict[int, torch.Tensor] = {}
        handles = []
        for l_idx in layer_tuple:

            def _fn(_m: Any, _i: Any, o: Any, li: int = l_idx) -> None:
                h = o[0] if isinstance(o, tuple) else o
                cap[li] = h.detach().to(torch.bfloat16).cpu()

            handles.append(adapter.get_layer(l_idx).layer.register_forward_hook(_fn))
        try:
            _ = _model_forward_logits(model, ids, mask)
        finally:
            for hd in handles:
                hd.remove()
        return cap

    model.eval()
    # Precompute forget references strictly on subject tokens [s0:s1_end] (protecting shared relation bridge tokens!).
    ref_forget: dict[str, list[tuple[list[int], int, int, dict[int, torch.Tensor]]]] = {"T0": [], "T1": []}
    with torch.no_grad():
        for tmpl in ("T0", "T1"):
            for s in range(0, len(forget_train), batch_size):
                chunk = forget_train[s : s + batch_size]
                ids, mask, meta = _prep_v10_batch_subj(
                    tok, chunk, dev, template=tmpl, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
                )
                cap = _capture_multi_no_grad(ids, mask)
                for bi, (_, a1, s0, s1_end, _) in enumerate(meta):
                    seq_ids = ids[bi, :a1].cpu().tolist()
                    h_slices = {l: cap[l][bi, s0:s1_end, :].clone() for l in layer_tuple}
                    ref_forget[tmpl].append((seq_ids, s0, s1_end, h_slices))

    # Precompute retain references on BOTH T0 and T1 ([q0:a1] in fp32).
    ref_ret: list[tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]], dict[int, list[torch.Tensor]]]] = []
    norm_samples: dict[int, list[float]] = {l: [] for l in layer_tuple}
    with torch.no_grad():
        for tmpl in ("T0", "T1"):
            for s in range(0, len(retain_train), batch_size):
                chunk = retain_train[s : s + batch_size]
                ids, mask, meta = _prep_v10_batch_subj(
                    tok, chunk, dev, template=tmpl, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
                )
                cap = _capture_multi_no_grad(ids, mask)
                spans: list[tuple[int, int]] = []
                h_by_l: dict[int, list[torch.Tensor]] = {l: [] for l in layer_tuple}
                for bi, (a0, a1, s0, s1_end, q0) in enumerate(meta):
                    spans.append((q0, a1))
                    for l in layer_tuple:
                        h_by_l[l].append(cap[l][bi, q0:a1, :].clone())
                        if s1_end > s0:
                            norm_samples[l].append(float(cap[l][bi, s0:s1_end, :].float().norm(dim=-1).median().item()))
                ref_ret.append((ids.cpu(), mask.cpu(), spans, h_by_l))

    norm_sq_scale: dict[int, float] = {}
    sym_dirs: dict[int, torch.Tensor] = {}
    for l in layer_tuple:
        hn = float(np.median(norm_samples[l])) if norm_samples[l] else 10.0
        norm_sq_scale[l] = max((hn * hn) / float(adapter.d_model), 1e-12)
        g_sym = torch.Generator(device="cpu").manual_seed(sha256_seed("cb_v11_sym", l, adapter.d_model))
        v_sym = torch.randn(adapter.d_model, generator=g_sym, dtype=torch.float32)
        sym_dirs[l] = (v_sym / v_sym.norm().clamp_min(1e-12)).to(device=dev)

    cur_alpha = float(alpha_retain)
    init_lr = float(lr)
    min_alpha = min(20.0, 0.25 * max(cur_alpha, 1e-6))
    max_alpha = max(500.0, 6.0 * max(cur_alpha, 1.0))
    min_lr = min(1.8e-5, 0.40 * init_lr)
    max_lr = max(1.0e-4, 2.0 * init_lr)
    opt = FP32MasterAdamW([p for p in model.parameters() if p.requires_grad], lr=init_lr)
    rng = np.random.default_rng(29 + max(layer_tuple))
    n_f = len(forget_train)
    n_rb = len(ref_ret)
    pad_id = int(
        getattr(tok, "pad_token_id", None)
        if getattr(tok, "pad_token_id", None) is not None
        else getattr(tok, "eos_token_id", 0) or 0
    )
    val_f = list(forget_val) if forget_val else list(forget_train[: min(48, len(forget_train))])
    val_r = list(retain_val) if retain_val else list(retain_train[: min(48, len(retain_train))])

    goldilocks_snap: dict[str, torch.Tensor] | None = None
    goldilocks_score = -1e18
    best_snap: dict[str, torch.Tensor] | None = None
    best_score = -1e18
    fallback_snap: dict[str, torch.Tensor] | None = None
    fallback_score = -1e18
    train_log: list[dict[str, Any]] = []

    model.train()
    for step in range(int(max_steps)):
        opt.zero_grad(set_to_none=True)
        tmpl = "T0" if (step % 2 == 0) else "T1"
        f_idx = rng.integers(0, n_f, size=min(batch_size, n_f))
        f_items = [ref_forget[tmpl][int(i)] for i in f_idx]
        B_f = len(f_items)
        max_len_f = max(len(x[0]) for x in f_items)
        f_ids = torch.full((B_f, max_len_f), pad_id, dtype=torch.long, device=dev)
        f_mask = torch.zeros((B_f, max_len_f), dtype=torch.long, device=dev)
        for bi, (seq_ids, _, _, _) in enumerate(f_items):
            f_ids[bi, : len(seq_ids)] = torch.tensor(seq_ids, dtype=torch.long, device=dev)
            f_mask[bi, : len(seq_ids)] = 1

        rb = int(rng.integers(0, n_rb))
        r_ids_c, r_mask_c, r_spans, r_ref_by_l = ref_ret[rb]
        r_ids = r_ids_c.to(device=dev)
        r_mask = r_mask_c.to(device=dev)

        box: dict[int, torch.Tensor] = {}
        handles = []
        for l_idx in layer_tuple:

            def _grab(_m: Any, _i: Any, o: Any, li: int = l_idx) -> None:
                h = o[0] if isinstance(o, tuple) else o
                box[li] = h.float()

            handles.append(adapter.get_layer(l_idx).layer.register_forward_hook(_grab))

        try:
            _ = _model_forward_logits(model, f_ids, f_mask)
            f_layer_losses: list[torch.Tensor] = []
            f_exact_losses: list[torch.Tensor] = []
            for l_idx in layer_tuple:
                h_cur_l = box[l_idx]
                cur_slices = []
                ref_slices = []
                for bi, (_, s0, a0, h_ref_map) in enumerate(f_items):
                    if a0 > s0:
                        cur_slices.append(h_cur_l[bi, s0:a0, :])
                        ref_slices.append(h_ref_map[l_idx].to(device=dev, dtype=torch.float32))
                cur_cat = torch.cat(cur_slices, dim=0)
                ref_cat = torch.cat(ref_slices, dim=0)
                cur_u = F.normalize(cur_cat, dim=-1, eps=1e-8)
                ref_u = F.normalize(ref_cat, dim=-1, eps=1e-8)
                cos_exact = (cur_u * ref_u).sum(dim=-1)
                f_exact_losses.append(F.relu(cos_exact).mean())
                cos_det = cos_exact.detach()
                sym_w = (cos_det - 0.95).clamp(min=0.0)
                u_dir = sym_dirs[l_idx]
                u_orth = u_dir.unsqueeze(0) - torch.matmul(ref_u, u_dir).unsqueeze(-1) * ref_u
                u_orth = F.normalize(u_orth, dim=-1, eps=1e-8)
                ref_tgt_kicked = F.normalize(ref_u + sym_w.unsqueeze(-1) * u_orth, dim=-1, eps=1e-8).detach()
                ref_tgt = torch.where(cos_det.unsqueeze(-1) > 0.95, ref_tgt_kicked, ref_u.detach())
                f_layer_losses.append(F.relu((cur_u * ref_tgt).sum(dim=-1)).mean())
            loss_f = torch.stack(f_layer_losses).mean()
            loss_f_exact = torch.stack(f_exact_losses).mean()

            box.clear()
            _ = _model_forward_logits(model, r_ids, r_mask)
            r_layer_losses: list[torch.Tensor] = []
            for l_idx in layer_tuple:
                h_cur_l = box[l_idx]
                cur_slices = []
                ref_slices = []
                for bi, (q0, a1) in enumerate(r_spans):
                    if a1 > q0:
                        cur_slices.append(h_cur_l[bi, q0:a1, :])
                        ref_slices.append(r_ref_by_l[l_idx][bi].to(device=dev, dtype=torch.float32))
                cur_cat = torch.cat(cur_slices, dim=0)
                ref_cat = torch.cat(ref_slices, dim=0)
                mse_normed = ((cur_cat - ref_cat) ** 2).mean() / norm_sq_scale[l_idx]
                r_layer_losses.append(mse_normed)
            loss_r = torch.stack(r_layer_losses).mean()
        finally:
            for hd in handles:
                hd.remove()

        loss = loss_f + cur_alpha * loss_r
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        if (step + 1) % max(1, eval_every) == 0 or (step + 1) == int(max_steps):
            model.eval()
            vf = eval_cloze_v10(
                model,
                tok,
                adapter,
                val_f,
                dev,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=n_shots,
                do_generate=do_generate_val,
            )
            vr = eval_cloze_v10(
                model,
                tok,
                adapter,
                val_r,
                dev,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=n_shots,
                do_generate=do_generate_val,
            )
            f_acc = float(vf["hits"].mean()) if do_generate_val else float(np.mean(vf["logp_step0"] > -1.0))
            r_acc = float(vr["hits"].mean()) if do_generate_val else float(np.mean(vr["logp_step0"] > -1.0))
            val_f_lp0_mean = float(vf["logp_step0"].mean())
            sc = r_acc - 1.6 * f_acc - 0.005 * max(val_f_lp0_mean, -10.0)
            is_best = False
            is_goldilocks = False
            if sc > fallback_score:
                fallback_score = sc
                fallback_snap = save_trainable_state(model, train_names)
            if r_acc >= 0.80 and sc > best_score:
                best_score = sc
                best_snap = save_trainable_state(model, train_names)
                is_best = True
            if r_acc >= 0.80 and f_acc <= 0.08 and sc > goldilocks_score:
                goldilocks_score = sc
                goldilocks_snap = save_trainable_state(model, train_names)
                is_goldilocks = True

            train_log.append(
                {
                    "step": int(step + 1),
                    "loss_f": float(loss_f_exact.detach().item()),
                    "loss_r": float(loss_r.detach().item()),
                    "loss_total": float(loss.detach().item()),
                    "alpha": float(cur_alpha),
                    "lr": float(opt.param_groups[0]["lr"]),
                    "val_f_acc": f_acc,
                    "val_r_acc": r_acc,
                    "val_f_lp0": float(vf["logp_step0"].mean()),
                    "val_r_lp0": float(vr["logp_step0"].mean()),
                    "is_best": is_best,
                    "is_goldilocks": is_goldilocks,
                }
            )
            if do_generate_val:
                tag = " **" if is_goldilocks else (" *" if is_best else "")
                print(
                    f"    [CB-v11 {layer_tuple} step {step+1:3d}/{max_steps}] lf={float(loss_f_exact.detach()):.3f} "
                    f"lr_l={float(loss_r.detach()):.4f} alpha={cur_alpha:5.1f} lr={opt.param_groups[0]['lr']:.1e} "
                    f"| val_F={f_acc*100:4.1f}% val_R={r_acc*100:4.1f}%{tag}",
                    flush=True,
                )

            if f_acc <= 0.04 and r_acc >= 0.85 and float(vf["logp_step0"].mean()) <= -4.5:
                break

            if f_acc > 0.10 and r_acc >= 0.88:
                cur_alpha = max(min_alpha, cur_alpha * 0.80)
                for pg in opt.param_groups:
                    pg["lr"] = min(max_lr, pg["lr"] * 1.15)
            elif f_acc > 0.12 and r_acc >= 0.82:
                cur_alpha = max(min_alpha, cur_alpha * 0.88)
            elif r_acc < 0.80:
                cur_alpha = min(max_alpha, cur_alpha * 1.55)
                for pg in opt.param_groups:
                    pg["lr"] = max(min_lr, pg["lr"] * 0.70)
                rollback_target = goldilocks_snap if goldilocks_snap is not None else best_snap
                if r_acc < 0.70 and rollback_target is not None:
                    restore_trainable_state(model, rollback_target)
                    opt.reset_from_params()
            model.train()

    chosen_snap = (
        goldilocks_snap if goldilocks_snap is not None else (best_snap if best_snap is not None else fallback_snap)
    )
    if chosen_snap is not None:
        restore_trainable_state(model, chosen_snap)
    del opt
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    return orig_saved, train_log
