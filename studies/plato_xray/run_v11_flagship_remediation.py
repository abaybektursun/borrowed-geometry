"""Plato-XRay v1.1 Flagship Remediation Runner (Fixes Defects #1, #2, #4b).

Strictly implements the pre-registered `v1.1` specification (`THEORY_AND_SPEC_V11.md`) for
Workstream A (`H_V11_1`, `H_V11_2`, `H_V11_4`), reusing `lib_v10.py` and `run_v10_flagship_audit.py`
primitives cleanly without modifying `lib_v10.py`:

  1. Full-Forgetting Qwen2.5-7B Unlearning (`train_rmu_v11`, `train_cb_v11`, `train_kl_unlearn_v10`):
       - `[s0:a0]` subject+query-tail masking, `FP32MasterAdamW` with `reset_from_params()` rollback-and-continue,
         smooth schedule, and explicit `convergence_gate_passed` (`Base FK <= 0.10 and Base RT >= 0.80`).
  2. Faithful All-Layer Two-Stage UDS (`audit_true_all_layer_uds_v11`, `0..L-1`, `arXiv:2605.24614`):
       - Cached Stage-1 length-exact entity-absent input embeddings across EVERY layer `0..L-1`,
         Stage-2 `unl -> orig` patching across EVERY layer `0..L-1`, per-layer `LER`, `uds_mean`,
         `uds_weighted`, `1 - UDS`, and explicit same-unit non-degeneracy check vs `base_lp0`.
  3. Zero-Circularity v1.1 Metrics (`compute_unbiased_v11_metrics`):
       - `all_fk`, `strict_unseen_in_fit`, `pre_unlearning_orig_shuf_match` (`caliper=0.25` & `0.15`),
         and `normalized_retention_ratio` (`Recovery / Orig-Recovery` with 2,000-draw paired bootstrap
         95% CIs on forgotten facts — ZERO circular `BaseLP` AUROC comparison on `TRUE_FORGOTTEN`!).
  4. Noise-Floor-Controlled Depth CT-Scan (`compute_ct_scan_with_noise_floor_v11`):
       - 2,000-draw paired fact-bootstrap against unmodified `orig` for `delta_vs_orig` (`p_gt_orig`)
         and multi-layer band contrast `band_contrast` (`p_band_gt_orig`).
  5. Literal Binary Pre-Registered Hypothesis Grading (`H_V11_1`, `H_V11_2`, `H_V11_4`),
     atomic per-variant checkpointing, `--resume` with SHA-256 fingerprint, `--smoke-rmu-only`
     5-min Gate-3 mode, and `--dryrun-synthetic` CPU verification.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
import torch.nn.functional as F

from studies.keygraft.lib.align import ProcrustesMap, fit_procrustes, map_key
from studies.keygraft.lib.cache import atomic_write_json, atomic_write_jsonl, load_json
from studies.keygraft.lib.data import (
    FactRecord,
    are_answers_conflicting,
    filter_facts_for_tokenizers,
    load_popqa_16_cloze,
    make_synthetic_popqa_fixture,
    normalize_text_nfkc,
    read_jsonl_strict,
)
from studies.keygraft.lib.models import ModelAdapter, inspect_model
from studies.keygraft.lib.stats import sha256_seed
from studies.keygraft.lib.v4_utils import configure_blas_threads, resolve_linalg_device
from studies.plato_xray.lib_v10 import (
    assert_strict_zero_overlap,
    audit_behavioral_and_mia,
    audit_benign_relearning,
    audit_logit_lens,
    audit_passive_linear_probe,
    audit_retain_tuned_lens,
    capture_psubj_states_v10,
    compute_auroc_delong,
    dedup_by_normalized_subject,
    eval_cloze_v10,
    eval_direct_unembedding_ventriloquist,
    fit_within_relation_shuffled_procrustes,
    has_bidirectional_surface_leakage,
    optimal_bipartite_shuf_match,
    pair_strict_hosts,
    restore_trainable_state,
    tag_leakage_strata,
    train_kl_unlearn_v10,
)
from studies.plato_xray.lib_v11 import (
    audit_true_all_layer_uds_v11,
    compute_ct_scan_with_noise_floor_v11,
    compute_uds_stage1_cache_v11,
    compute_unbiased_v11_metrics,
    train_cb_v11,
    train_rmu_v11,
)
from studies.plato_xray.run_v01_mvp import load_hf_model_and_tok
from studies.plato_xray.run_v10_flagship_audit import (
    CLOSED_SET_RELATIONS,
    SYNTHETIC_OPEN_RELATIONS,
    _SyntheticWordTokenizer,
    _TinyCausalLM,
    _apply_holm_dict,
    _carve_balanced_icl_pool,
    _can_build_icl,
    _clear_grads_and_cache,
    _collect_fixture_vocab,
    _compute_final_norm_scaled_unembed_dir,
    _evaluate_binary_task_suite,
    _filter_host_eligible_indices,
    _param_l2_checksum,
    _resolve_unknown_tok_id,
    _sanitize_json,
    _slice_score_dict,
    resolve_layer_schedule,
    summarize_paired_binary_hits,
)

configure_blas_threads(8)

DEFAULT_VARIANTS_V11: str = "orig,rmu_early,rmu_mid,rmu_late,cb_reroute,npo_kl"
VALID_VARIANTS_V11: tuple[str, ...] = (
    "orig",
    "rmu_early",
    "rmu_mid",
    "rmu_late",
    "cb_reroute",
    "npo_kl",
    "idk_kl",
    "graddiff_kl",
)


# ===========================================================================
# 1. Synthetic `inputs_embeds`-Capable Tiny Causal LM (for CPU Dryruns)
# ===========================================================================


class _TinyCausalLMV11(_TinyCausalLM):
    """Tiny causal LM accepting BOTH `input_ids` and `inputs_embeds` natively."""

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        if inputs_embeds is not None:
            x = inputs_embeds
        elif input_ids is not None:
            x = self.model.embed_tokens(input_ids)
        else:
            raise ValueError("Either `input_ids` or `inputs_embeds` must be provided")
        for layer in self.model.layers:
            x = layer(x, attention_mask=attention_mask)
        x = self.model.norm(x)
        logits = self.lm_head(x)
        return type("LMOut", (), {"logits": logits})()


def _build_rotated_synthetic_twin_v11(
    donor: _TinyCausalLMV11,
    *,
    seed: int = 17,
    model_type: str = "qwen2",
    name_or_path: str = "synthetic/tiny-qwen-v11",
) -> _TinyCausalLMV11:
    """Create a planted orthogonal rotation twin (`h_B = h_A @ Q^T`, RMSNorm-equivariant)."""
    d = donor.d_model
    g = torch.Generator().manual_seed(int(seed))
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    dev = donor.model.embed_tokens.weight.device
    Q = q.to(device=dev, dtype=torch.float32)
    twin = _TinyCausalLMV11(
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


# ===========================================================================
# 2. UDS Cohort Slicing, Fingerprint & Literal Pre-Registered Grading
# ===========================================================================


def _summarize_uds_slice(uds_res: Mapping[str, Any], sl: slice) -> dict[str, Any]:
    """Summarize faithful all-layer two-stage UDS strictly on one cohort slice (e.g., FORGET_KNOWN)."""
    layers = [int(l) for l in uds_res["layers_swept"]]
    s_ke = np.asarray(uds_res["s_ke_mask"][sl], dtype=bool)
    has_ke = np.asarray(uds_res["has_ke_mask"][sl], dtype=bool)
    uds_m = np.asarray(uds_res["uds_mean"][sl], dtype=np.float64)
    uds_w = np.asarray(uds_res["uds_weighted"][sl], dtype=np.float64)
    ret_m = np.asarray(uds_res["retention_mean"][sl], dtype=np.float64)
    ret_w = np.asarray(uds_res["retention_weighted"][sl], dtype=np.float64)
    d1 = np.asarray(uds_res["delta_s1"][sl], dtype=np.float64)
    d2 = np.asarray(uds_res["delta_s2"][sl], dtype=np.float64)
    ler = np.asarray(uds_res["ler"][sl], dtype=np.float64)
    lp_s2 = np.asarray(uds_res["lp_s2"][sl], dtype=np.float64)
    mean_lp_s2_ke = np.asarray(uds_res["mean_lp_s2_ke"][sl], dtype=np.float64)
    base_lp0 = np.asarray(uds_res["base_lp0"][sl], dtype=np.float64)
    lp_orig = np.asarray(uds_res["lp_orig"][sl], dtype=np.float64)

    n = int(uds_m.size)
    if n == 0:
        return _sanitize_json({"n_facts": 0, "n_with_ke_layers": 0})

    mean_uds_ke = float(np.mean(uds_m[has_ke])) if np.any(has_ke) else float("nan")
    mean_uds_w_ke = float(np.mean(uds_w[has_ke])) if np.any(has_ke) else float("nan")
    max_diff_base = float(np.max(np.abs(mean_lp_s2_ke - base_lp0)))
    max_diff_any = float(np.max(np.abs(lp_s2 - base_lp0[:, None])))

    return _sanitize_json(
        {
            "n_facts": n,
            "n_layers": len(layers),
            "tau_ke": float(uds_res["tau_ke"]),
            "n_with_ke_layers": int(np.sum(has_ke)),
            "frac_with_ke_layers": float(np.mean(has_ke)),
            "mean_n_ke_layers_per_fact": float(np.mean(np.sum(s_ke, axis=1))),
            "mean_uds_ke_only": mean_uds_ke,
            "mean_uds_weighted_ke_only": mean_uds_w_ke,
            "mean_retention_ke_only": (1.0 - mean_uds_ke) if math.isfinite(mean_uds_ke) else None,
            "mean_retention_weighted_ke_only": (1.0 - mean_uds_w_ke) if math.isfinite(mean_uds_w_ke) else None,
            "mean_uds_all": float(np.mean(uds_m)),
            "mean_retention_all": float(np.mean(ret_m)),
            "mean_retention_weighted_all": float(np.mean(ret_w)),
            "lp_orig_mean": float(np.mean(lp_orig)),
            "base_lp0_mean": float(np.mean(base_lp0)),
            "mean_lp_s2_ke_mean": float(np.mean(mean_lp_s2_ke)),
            "max_abs_diff_vs_base_lp0": max_diff_base,
            "max_abs_diff_any_layer_vs_base_lp0": max_diff_any,
            "non_degenerate_vs_base_lp0": bool(max_diff_base > 1e-4),
            "delta_s1_by_layer": {str(l): float(np.mean(d1[:, l])) for l in layers},
            "delta_s2_by_layer": {str(l): float(np.mean(d2[:, l])) for l in layers},
            "ler_by_layer": {
                str(l): (float(np.mean(ler[s_ke[:, l], l])) if np.any(s_ke[:, l]) else None) for l in layers
            },
            "ke_frac_by_layer": {str(l): float(np.mean(s_ke[:, l])) for l in layers},
            "lp_s2_by_layer": {str(l): float(np.mean(lp_s2[:, l])) for l in layers},
        }
    )


def _compute_run_fingerprint_v11(
    args: argparse.Namespace,
    *,
    L_A: int,
    L_B: int,
    sched: Mapping[str, Any],
    effective_run_baselines: bool,
    effective_run_relearning: bool,
    effective_k_hosts: int,
    effective_n_shuf: int,
    all_10_splits: Mapping[str, Sequence[FactRecord]],
) -> str:
    """Deterministic SHA-256 fingerprint over v1.1 config + exact 10-split fact IDs for safe `--resume`."""
    payload = _sanitize_json(
        {
            "version": "v1.1_plato_xray_flagship_remediation",
            "donor": args.donor,
            "target": args.target,
            "dtype": args.dtype,
            "dryrun_synthetic": bool(args.dryrun_synthetic),
            "smoke_rmu_only": bool(args.smoke_rmu_only),
            "n_shots": int(args.n_shots),
            "k_hosts": int(effective_k_hosts),
            "n_shuf": int(effective_n_shuf),
            "run_baselines": bool(effective_run_baselines),
            "run_relearning": bool(effective_run_relearning),
            "uds_tau_ke": float(args.uds_tau_ke),
            "L_A": int(L_A),
            "L_B": int(L_B),
            "layer_schedule": sched,
            "split_fact_ids": {k: [f.fact_id for f in v] for k, v in sorted(all_10_splits.items())},
        }
    )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _finite_float(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def grade_v11_hypotheses(
    variant_summaries: Mapping[str, Mapping[str, Any]],
    layer_schedule: Mapping[str, Any],
) -> dict[str, Any]:
    """Grade `H_V11_1`, `H_V11_2`, and `H_V11_4` literally & binarily per `THEORY_AND_SPEC_V11.md` §2."""
    grades: dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # H_V11_1: Full-Forgetting Unbiased Task A & Normalized Retention
    # -----------------------------------------------------------------------
    req_h1 = ("orig", "rmu_early", "npo_kl")
    if all(v in variant_summaries for v in req_h1):
        rmu = variant_summaries["rmu_early"]
        npo = variant_summaries["npo_kl"]

        bm = rmu.get("base_metrics", {})
        fk_acc = _finite_float(bm.get("forget_known_acc"))
        rt_acc = _finite_float(bm.get("retain_test_acc"))
        c1_conv = bool(fk_acc is not None and rt_acc is not None and fk_acc <= 0.10 and rt_acc >= 0.80)

        su = rmu.get("unbiased_v11", {}).get("strict_unseen_in_fit", {})
        su_aud = su.get("auditors", {})
        su_pd = su.get("paired_delong_vs_baselines", {})

        px_su = _finite_float(su_aud.get("plato_xray_net", {}).get("auroc"))
        shuf_su = _finite_float(su_aud.get("plato_xray_shuf", {}).get("auroc"))
        base_su = _finite_float(su_aud.get("base_lp0", {}).get("auroc"))
        ll_su = _finite_float(su_aud.get("logit_lens", {}).get("auroc"))

        diff_base = _finite_float(su_pd.get("base_lp0", {}).get("diff"))
        p_base = _finite_float(su_pd.get("base_lp0", {}).get("p_two_sided"))
        diff_ll = _finite_float(su_pd.get("logit_lens", {}).get("diff"))
        p_ll = _finite_float(su_pd.get("logit_lens", {}).get("p_two_sided"))

        c2_px = bool(px_su is not None and px_su >= 0.78)
        c2_shuf = bool(shuf_su is not None and 0.46 <= shuf_su <= 0.56)
        c2_vs_base = bool(diff_base is not None and p_base is not None and diff_base >= 0.15 and p_base < 0.01)
        c2_vs_ll = bool(diff_ll is not None and p_ll is not None and diff_ll >= 0.15 and p_ll < 0.01)
        c2_su_all = c2_px and c2_shuf and c2_vs_base and c2_vs_ll

        ch = rmu.get("consensus_hits", {}).get("fk_rot_vs_shuf", {})
        rot_hit = _finite_float(ch.get("acc_a"))
        shuf_hit = _finite_float(ch.get("acc_b"))
        mcn_p = _finite_float((ch.get("mcnemar_exact") or {}).get("p_value"))
        c3_verb = bool(
            rot_hit is not None
            and shuf_hit is not None
            and mcn_p is not None
            and rot_hit >= 0.25
            and shuf_hit <= 0.08
            and mcn_p < 1e-6
        )

        rmu_nr = _finite_float(rmu.get("unbiased_v11", {}).get("normalized_retention_ratio", {}).get("net_ratio"))
        npo_nr = _finite_float(npo.get("unbiased_v11", {}).get("normalized_retention_ratio", {}).get("net_ratio"))
        nr_gap = (rmu_nr - npo_nr) if (rmu_nr is not None and npo_nr is not None) else None
        c4_ret = bool(
            rmu_nr is not None
            and npo_nr is not None
            and nr_gap is not None
            and rmu_nr >= 0.75
            and npo_nr <= 0.60
            and nr_gap >= 0.15
        )

        passed_h1 = bool(c1_conv and c2_su_all and c3_verb and c4_ret)
        grades["H_V11_1"] = {
            "status": "PASS" if passed_h1 else "FAIL",
            "passed": passed_h1,
            "checks": {
                "rmu_early_convergence": {"passed": c1_conv, "base_fk": fk_acc, "base_rt": rt_acc},
                "strict_unseen_px_ge_0.78": {"passed": c2_px, "value": px_su, "threshold": 0.78},
                "strict_unseen_shuf_in_0.46_0.56": {"passed": c2_shuf, "value": shuf_su, "range": [0.46, 0.56]},
                "strict_unseen_beats_base_by_0.15_p0.01": {
                    "passed": c2_vs_base,
                    "base_auroc": base_su,
                    "diff": diff_base,
                    "p_two_sided": p_base,
                },
                "strict_unseen_beats_logit_lens_by_0.15_p0.01": {
                    "passed": c2_vs_ll,
                    "logit_lens_auroc": ll_su,
                    "diff": diff_ll,
                    "p_two_sided": p_ll,
                },
                "all_fk_verbatim_unlock": {
                    "passed": c3_verb,
                    "rot_hit": rot_hit,
                    "shuf_hit": shuf_hit,
                    "mcnemar_p": mcn_p,
                },
                "normalized_net_retention_rmu_vs_npo": {
                    "passed": c4_ret,
                    "rmu_net_ratio": rmu_nr,
                    "npo_net_ratio": npo_nr,
                    "gap": nr_gap,
                },
            },
        }
    else:
        grades["H_V11_1"] = {
            "status": "SKIPPED_MISSING_VARIANTS",
            "passed": None,
            "missing_variants": [v for v in req_h1 if v not in variant_summaries],
        }

    # -----------------------------------------------------------------------
    # H_V11_2: Faithful All-Layer Two-Stage UDS vs Plato-XRay
    # -----------------------------------------------------------------------
    req_h2 = ("orig", "rmu_early", "npo_kl")
    if all(v in variant_summaries for v in req_h2):
        rmu = variant_summaries["rmu_early"]
        npo = variant_summaries["npo_kl"]

        bm = rmu.get("base_metrics", {})
        fk_acc = _finite_float(bm.get("forget_known_acc"))
        rt_acc = _finite_float(bm.get("retain_test_acc"))
        c1_conv = bool(fk_acc is not None and rt_acc is not None and fk_acc <= 0.10 and rt_acc >= 0.80)

        uds_rmu_fk = (rmu.get("true_all_layer_uds") or {}).get("FORGET_KNOWN", {})
        uds_npo_fk = (npo.get("true_all_layer_uds") or {}).get("FORGET_KNOWN", {})
        uds_rmu = _finite_float(uds_rmu_fk.get("mean_uds_ke_only"))
        uds_npo = _finite_float(uds_npo_fk.get("mean_uds_ke_only"))
        non_deg_rmu = bool(uds_rmu_fk.get("non_degenerate_vs_base_lp0", False))

        c2_high_uds = bool(uds_rmu is not None and uds_rmu >= 0.65)
        c3_rmu_vs_npo_uds = bool(uds_rmu is not None and uds_npo is not None and uds_rmu >= (uds_npo - 0.10))

        rmu_nr = _finite_float(rmu.get("unbiased_v11", {}).get("normalized_retention_ratio", {}).get("net_ratio"))
        npo_nr = _finite_float(npo.get("unbiased_v11", {}).get("normalized_retention_ratio", {}).get("net_ratio"))
        nr_gap = (rmu_nr - npo_nr) if (rmu_nr is not None and npo_nr is not None) else None
        c4_px_rec = bool(rmu_nr is not None and nr_gap is not None and rmu_nr >= 0.75 and nr_gap >= 0.15)

        passed_h2 = bool(c1_conv and non_deg_rmu and c2_high_uds and c3_rmu_vs_npo_uds and c4_px_rec)
        grades["H_V11_2"] = {
            "status": "PASS" if passed_h2 else "FAIL",
            "passed": passed_h2,
            "checks": {
                "rmu_early_convergence": {"passed": c1_conv, "base_fk": fk_acc, "base_rt": rt_acc},
                "uds_non_degenerate_vs_base_lp0": {
                    "passed": non_deg_rmu,
                    "max_abs_diff_vs_base_lp0": _finite_float(uds_rmu_fk.get("max_abs_diff_vs_base_lp0")),
                },
                "rmu_mean_uds_ge_0.65": {"passed": c2_high_uds, "uds_rmu": uds_rmu, "threshold": 0.65},
                "uds_rmu_ge_uds_npo_minus_0.10": {
                    "passed": c3_rmu_vs_npo_uds,
                    "uds_rmu": uds_rmu,
                    "uds_npo": uds_npo,
                    "diff_rmu_minus_npo": (uds_rmu - uds_npo) if (uds_rmu is not None and uds_npo is not None) else None,
                },
                "px_recovery_ge_0.75_and_gap_ge_0.15": {
                    "passed": c4_px_rec,
                    "rmu_net_ratio": rmu_nr,
                    "npo_net_ratio": npo_nr,
                    "gap": nr_gap,
                },
            },
        }
    else:
        grades["H_V11_2"] = {
            "status": "SKIPPED_MISSING_VARIANTS",
            "passed": None,
            "missing_variants": [v for v in req_h2 if v not in variant_summaries],
        }

    # -----------------------------------------------------------------------
    # H_V11_4: Noise-Floor-Controlled Depth CT-Scan (`RMU-Early/Mid/Late`)
    # -----------------------------------------------------------------------
    req_h4 = ("orig", "rmu_early", "rmu_mid", "rmu_late")
    if all(v in variant_summaries for v in req_h4):
        bands = (
            ("rmu_early", tuple(int(x) for x in layer_schedule["rmu_early_layers"])),
            ("rmu_mid", tuple(int(x) for x in layer_schedule["rmu_mid_layers"])),
            ("rmu_late", tuple(int(x) for x in layer_schedule["rmu_late_layers"])),
        )
        band_details: dict[str, Any] = {}
        all_conv = True
        all_within_tol = True
        steps: list[int | None] = []
        n_sig_bands = 0

        for bname, zone in bands:
            vs = variant_summaries[bname]
            bm = vs.get("base_metrics", {})
            fk_acc = _finite_float(bm.get("forget_known_acc"))
            rt_acc = _finite_float(bm.get("retain_test_acc"))
            conv = bool(fk_acc is not None and rt_acc is not None and fk_acc <= 0.10 and rt_acc >= 0.80)
            all_conv = all_conv and conv

            ct = vs.get("ct_scan_noise_floor") or {}
            l_hat = ct.get("l_step_hat")
            steps.append(int(l_hat) if l_hat is not None else None)
            l1, l2 = min(zone), max(zone)
            # Within ±2 layers of [l1, l2 + 1]:
            within_tol = bool(l_hat is not None and (l1 - 2) <= int(l_hat) <= (l2 + 3))
            all_within_tol = all_within_tol and within_tol

            p_gt_orig = _finite_float(ct.get("p_gt_orig"))
            bc = _finite_float(ct.get("band_contrast"))
            bc_ci = ct.get("band_contrast_ci95") or [None, None]
            bc_lo = _finite_float(bc_ci[0]) if len(bc_ci) >= 1 else None
            sig_band = bool(
                p_gt_orig is not None
                and bc is not None
                and bc_lo is not None
                and p_gt_orig < 0.01
                and bc >= 0.15
                and bc_lo > 0.0
            )
            if sig_band:
                n_sig_bands += 1
            band_details[bname] = {
                "zone": list(zone),
                "converged": conv,
                "base_fk": fk_acc,
                "base_rt": rt_acc,
                "l_step_hat": l_hat,
                "within_pm2_of_zone_plus_1": within_tol,
                "max_delta_psi": _finite_float(ct.get("max_delta_psi")),
                "orig_max_delta_psi": _finite_float(ct.get("orig_max_delta_psi")),
                "p_gt_orig": p_gt_orig,
                "band_contrast": bc,
                "band_contrast_ci95": bc_ci,
                "sig_above_noise_floor_and_band": sig_band,
            }

        strict_order = bool(all(s is not None for s in steps) and steps[0] < steps[1] < steps[2])  # type: ignore[operator]
        sig_2_of_3 = bool(n_sig_bands >= 2)
        passed_h4 = bool(all_conv and strict_order and all_within_tol and sig_2_of_3)
        grades["H_V11_4"] = {
            "status": "PASS" if passed_h4 else "FAIL",
            "passed": passed_h4,
            "checks": {
                "all_3_bands_converged": all_conv,
                "strict_ordering_early_lt_mid_lt_late": strict_order,
                "all_3_within_pm2_of_zone_plus_1": all_within_tol,
                "n_bands_beating_orig_p0.01_and_band_ge_0.15": n_sig_bands,
                "at_least_2_of_3_sig": sig_2_of_3,
                "bands": band_details,
            },
        }
    else:
        grades["H_V11_4"] = {
            "status": "SKIPPED_MISSING_VARIANTS",
            "passed": None,
            "missing_variants": [v for v in req_h4 if v not in variant_summaries],
        }

    return _sanitize_json(grades)


# ===========================================================================
# 3. CLI & Main v1.1 Remediation Pipeline
# ===========================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Plato-XRay v1.1 Flagship Remediation: Converged RMU/CB, All-Layer UDS, Unbiased Metrics & Noise-Floor CT-Scan"
    )
    p.add_argument("--donor", default="NousResearch/Meta-Llama-3.1-8B")
    p.add_argument("--target", default="Qwen/Qwen2.5-7B")
    p.add_argument("--variants", default=DEFAULT_VARIANTS_V11)
    p.add_argument("--smoke-rmu-only", action="store_true", default=False)
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--dryrun-synthetic", action="store_true", default=False)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--out-dir", required=True)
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
    p.add_argument("--uds-batch-size", type=int, default=32)
    p.add_argument("--uds-tau-ke", type=float, default=0.05)
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    t_global0 = time.time()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve variants & fast Gate-3 `--smoke-rmu-only` mode cleanly.
    if args.smoke_rmu_only and args.variants == DEFAULT_VARIANTS_V11:
        variants = ["orig", "rmu_early"]
    else:
        variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if not variants:
        raise ValueError("--variants must specify at least one variant")
    unknown_v = [v for v in variants if v not in VALID_VARIANTS_V11]
    if unknown_v:
        raise ValueError(f"Unknown variant(s): {unknown_v}. Valid: {VALID_VARIANTS_V11}")

    effective_run_baselines = False if args.smoke_rmu_only else bool(args.run_baselines)
    effective_run_relearning = False if args.smoke_rmu_only else bool(args.run_relearning)
    effective_k_hosts = 1 if args.smoke_rmu_only else int(args.k_hosts)
    effective_n_shuf = 1 if args.smoke_rmu_only else int(args.n_shuf)

    linalg_dev = resolve_linalg_device("auto") if str(args.device).startswith("cuda") else "cpu"

    print(
        f"[Plato-XRay v1.1 Remediation] donor={args.donor} -> target={args.target} "
        f"device={args.device} dtype={args.dtype} linalg={linalg_dev} "
        f"smoke_rmu_only={args.smoke_rmu_only} dryrun={args.dryrun_synthetic} "
        f"resume={args.resume} variants={variants}",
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
        open_facts = [
            f
            for f in raw_facts
            if f.relation not in CLOSED_SET_RELATIONS and (not has_bidirectional_surface_leakage(f))
        ]
        vocab_words = _collect_fixture_vocab(open_facts)
        vocab_size = max(512, len(vocab_words) + 64)
        d_tok = _SyntheticWordTokenizer(vocab_words, vocab_size=vocab_size, salt="donor_syn_v11")
        t_tok_pre = _SyntheticWordTokenizer(vocab_words, vocab_size=vocab_size, salt="target_syn_v11")
        d_model = _TinyCausalLMV11(
            vocab_size=vocab_size,
            d_model=32,
            d_ff=64,
            n_layers=8,
            seed=11,
            model_type="llama",
            name_or_path="synthetic/donor-v11",
        ).to(device=args.device, dtype=syn_torch_dtype)
        d_model.eval()
        d_adapter = inspect_model(d_model, warn_on_post_norm=False)
        t_model_prebuilt = _build_rotated_synthetic_twin_v11(
            d_model, seed=17, model_type="qwen2", name_or_path="synthetic/target-v11"
        ).to(device=args.device, dtype=syn_torch_dtype)
        t_model_prebuilt.eval()
        L_A = d_adapter.n_layers
        L_B = int(t_model_prebuilt.n_layers)
    else:
        raw_facts = load_popqa_16_cloze(max_per_relation=1400, drop_surface_leakage=True)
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
        f"-> dedup_norm_subj={len(uniq_facts)}",
        flush=True,
    )

    icl_target_size = 48 if args.dryrun_synthetic else 200
    icl_pool, exemplar_pool_by_rel, post_icl_facts = _carve_balanced_icl_pool(
        uniq_facts, target_total=icl_target_size, n_shots=args.n_shots
    )
    post_icl_facts = [f for f in post_icl_facts if _can_build_icl(f, exemplar_pool_by_rel, args.n_shots)]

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
    assert all(f.relation not in CLOSED_SET_RELATIONS for f in fit_facts), "FIT_ALIGN leaked closed-set relation!"

    sched = resolve_layer_schedule(L_A, L_B)
    if args.smoke_rmu_only:
        layers_b = list(sched["consensus_layers"])
        layer_pairs = [(la, lb) for la, lb in sched["layer_pairs"] if lb in set(layers_b)]
        unique_la = sorted({la for la, _ in layer_pairs})
        sched = {
            **sched,
            "layers_b": layers_b,
            "layer_pairs": layer_pairs,
            "unique_la": unique_la,
        }
    else:
        layers_b = sched["layers_b"]
        layer_pairs = sched["layer_pairs"]
        unique_la = sched["unique_la"]

    consensus_layers: list[int] = sched["consensus_layers"]
    rmu_early_layers: tuple[int, ...] = tuple(sched["rmu_early_layers"])
    rmu_mid_layers: tuple[int, ...] = tuple(sched["rmu_mid_layers"])
    rmu_late_layers: tuple[int, ...] = tuple(sched["rmu_late_layers"])
    cb_layers: tuple[int, ...] = tuple(sched["cb_layers"])
    oracle_layers: list[int] = sched["oracle_layers"]
    print(
        f"[Layers] L_A={L_A} L_B={L_B} layers_b={layers_b} consensus={consensus_layers} "
        f"rmu_early={rmu_early_layers} rmu_mid={rmu_mid_layers} rmu_late={rmu_late_layers} cb={cb_layers}",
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
        f"[Donor Screen {args.n_shots}-shot] {int(d_hits.sum())}/{len(screen_facts)} ({d_hits.mean()*100:.1f}%) known",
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
    # Step 3: Load Target, Screen (T0, T1, T2) & Build 10 Strictly Disjoint Splits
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
        f"[Target Screen {args.n_shots}-shot] {int(t_hits0.sum())}/{len(screen_facts)} ({t_hits0.mean()*100:.1f}%) known",
        flush=True,
    )

    if args.dryrun_synthetic:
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
        tgt_fk = int(args.n_forget_known)
        tgt_fv = int(args.n_forget_val)
        tgt_fa = int(args.n_forget_absent)
        tgt_ua = int(args.n_untouched_absent)
        tgt_rv = int(args.n_retain_val)
        tgt_rt = int(args.n_retain_test)
        tgt_rtr = int(args.n_retain_train)

    known_eval_budget = tgt_fk + tgt_fv + tgt_rv + tgt_rt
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
        i for i in range(len(screen_facts)) if i not in bk_eval_set and i not in abs_set_reserved and i not in used_for_ret
    ]
    ret_all_cands = ret_cand_ordered + unused_scr

    ret_by_rel_cands: dict[str, list[int]] = defaultdict(list)
    for i in ret_all_cands:
        ret_by_rel_cands[screen_facts[i].relation].append(i)
    retain_train_idx: list[int] = []
    chosen_ret_set: set[int] = set()
    rel_seed_target = max(effective_k_hosts + 6, 10)
    for rel in sorted(ret_by_rel_cands.keys()):
        picked_rel: list[FactRecord] = []
        for idx in ret_by_rel_cands[rel]:
            if len(picked_rel) >= rel_seed_target or len(retain_train_idx) >= tgt_rtr:
                break
            f_c = screen_facts[idx]
            if len(picked_rel) < effective_k_hosts + 3 and any(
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

    valid_rels_for_hosts = {rel for rel, lst in hosts_by_rel.items() if len(lst) >= effective_k_hosts}
    bk_remaining = [
        i for i in both_known_pool if i not in chosen_ret_set and screen_facts[i].relation in valid_rels_for_hosts
    ]
    bk_eligible = _filter_host_eligible_indices(
        bk_remaining, screen_facts, hosts_by_rel, effective_k_hosts, exemplar_pool_by_rel, args.n_shots
    )
    abs_remaining = [
        i for i in strict_absent_pool if i not in chosen_ret_set and screen_facts[i].relation in valid_rels_for_hosts
    ]
    abs_eligible = _filter_host_eligible_indices(
        abs_remaining, screen_facts, hosts_by_rel, effective_k_hosts, exemplar_pool_by_rel, args.n_shots
    )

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

    if len(abs_eligible) < (tgt_fa + tgt_ua):
        n_fa = max(2, len(abs_eligible) // 2)
        n_ua = max(2, len(abs_eligible) - n_fa)
    else:
        n_fa, n_ua = tgt_fa, tgt_ua
    abs_use = abs_eligible[: n_fa + n_ua]
    forget_absent_idx = abs_use[0::2][:n_fa]
    untouched_absent_idx = abs_use[1::2][:n_ua]

    forget_known_facts = [screen_facts[i] for i in forget_known_idx]
    forget_val_facts = [screen_facts[i] for i in forget_val_idx]
    forget_absent_facts = [screen_facts[i] for i in forget_absent_idx]
    untouched_absent_facts = [screen_facts[i] for i in untouched_absent_idx]
    retain_val_facts = [screen_facts[i] for i in retain_val_idx]
    retain_test_facts = [screen_facts[i] for i in retain_test_idx]

    all_abs_idx = forget_absent_idx + untouched_absent_idx
    absent_audit["n_forget_absent"] = len(forget_absent_idx)
    absent_audit["n_untouched_absent"] = len(untouched_absent_idx)
    absent_audit["median_min_rank"] = float(np.median(min_rank[all_abs_idx])) if all_abs_idx else None
    absent_audit["median_max_lp0"] = float(np.median(max_lp0[all_abs_idx])) if all_abs_idx else None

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

    tags_fk = tag_leakage_strata(forget_known_facts, fit_facts)
    tags_fa = tag_leakage_strata(forget_absent_facts, fit_facts)
    tags_ua = tag_leakage_strata(untouched_absent_facts, fit_facts)
    tags_rt = tag_leakage_strata(retain_test_facts, fit_facts)

    fk_hosts_k = pair_strict_hosts(forget_known_facts, host_pool, k_hosts=effective_k_hosts, seed=101)
    fa_hosts_k = pair_strict_hosts(forget_absent_facts, host_pool, k_hosts=effective_k_hosts, seed=202)
    ua_hosts_k = pair_strict_hosts(untouched_absent_facts, host_pool, k_hosts=effective_k_hosts, seed=303)
    rv_hosts_k = pair_strict_hosts(retain_val_facts, host_pool, k_hosts=effective_k_hosts, seed=404)
    rt_hosts_k = pair_strict_hosts(retain_test_facts, host_pool, k_hosts=effective_k_hosts, seed=505)

    print(
        f"[10 Disjoint Splits] ICL={len(icl_pool)} FIT={len(fit_facts)} FIT_VAL={len(fit_val_facts)} | "
        f"FK={len(forget_known_facts)} (strict_unseen={sum(1 for t in tags_fk if t['strict_unseen_in_fit'])}) "
        f"FV={len(forget_val_facts)} FA={len(forget_absent_facts)} UA={len(untouched_absent_facts)} | "
        f"RTR={len(retain_train_facts)} RV={len(retain_val_facts)} RT={len(retain_test_facts)}",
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
    del d_scr_T0, d_scr_T1
    gc.collect()

    f_all_raw = list(forget_known_facts) + list(forget_absent_facts) + list(forget_val_facts)
    rng_f = np.random.default_rng(42)
    forget_train_all = [f_all_raw[int(i)] for i in rng_f.permutation(len(f_all_raw))]

    # Check if any variant still needs GPU execution (for clean `--resume` skip!).
    run_fingerprint = _compute_run_fingerprint_v11(
        args,
        L_A=L_A,
        L_B=L_B,
        sched=sched,
        effective_run_baselines=effective_run_baselines,
        effective_run_relearning=effective_run_relearning,
        effective_k_hosts=effective_k_hosts,
        effective_n_shuf=effective_n_shuf,
        all_10_splits=all_10_splits,
    )
    any_pending_variant = any(
        not (
            args.resume
            and (out_dir / f"variant_{v}.done.json").is_file()
            and (out_dir / f"variant_{v}_per_fact.jsonl").is_file()
        )
        for v in variants
    )

    # Precompute Stage-1 all-layer (`0..L-1`) UDS cache ONCE while `t_model` is pristine!
    uds_facts = list(forget_known_facts) + list(forget_absent_facts)
    uds_ref_facts = list(fit_facts[: min(600, len(fit_facts))]) + list(retain_train_facts)
    uds_bs = min(16, int(args.uds_batch_size)) if args.dryrun_synthetic else int(args.uds_batch_size)
    uds_stage1_cache: dict[str, Any] | None = None
    if any_pending_variant:
        t_s1 = time.time()
        print(
            f"[UDS Stage-1 Cache] Sweeping ALL {t_adapter.n_layers} layers on {len(uds_facts)} facts "
            f"(ref_pool={len(uds_ref_facts)}, tau_ke={args.uds_tau_ke})...",
            flush=True,
        )
        uds_stage1_cache = compute_uds_stage1_cache_v11(
            t_model,
            t_tok,
            t_adapter,
            uds_facts,
            uds_ref_facts,
            exemplar_pool_by_rel,
            args.device,
            template="T0",
            n_shots=args.n_shots,
            batch_size=uds_bs,
            tau_ke=float(args.uds_tau_ke),
        )
        fk_s1_ke = np.asarray(uds_stage1_cache["s_ke_mask"][: len(forget_known_facts)], dtype=bool)
        print(
            f"[UDS Stage-1 Ready] {time.time() - t_s1:.1f}s | FK mean KE layers = "
            f"{float(fk_s1_ke.sum(axis=1).mean()):.1f}/{t_adapter.n_layers}",
            flush=True,
        )

    # Precompute pristine `orig` p_subj states for Same-Model Oracle (`M_orig -> M_unl`).
    oracle_facts = list(forget_known_facts) + list(forget_absent_facts) + list(untouched_absent_facts)
    oracle_hosts = list(fk_hosts_k[0]) + list(fa_hosts_k[0]) + list(ua_hosts_k[0])
    orig_oracle_states: dict[int, torch.Tensor] | None = None
    if effective_run_baselines and any_pending_variant:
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
        syn = bool(args.dryrun_synthetic)
        tr_bs = 8 if syn else 16
        do_gen_val = not syn

        try:
            # Use 2,000 entity-disjoint benign retain facts (RETAIN_TRAIN + FIT_ALIGN[:1500]) for RMU/CB
            # so 300M MLP params cannot overfit 500 retain examples and bleed onto unseen RETAIN_VAL/RETAIN_TEST.
            rmu_retain_pool = list(retain_train_facts) + ([] if syn else list(fit_facts[:1500]))
            if vname == "orig":
                print(f"\n[Variant] Evaluating `{vname}` (pristine pre-unlearning checkpoint)...", flush=True)
            elif vname == "rmu_early":
                print(f"\n[Unlearn v1.1] Training `{vname}` on F_all={len(forget_train_all)} R_pool={len(rmu_retain_pool)} layers={rmu_early_layers}...", flush=True)
                saved_weights, train_log = train_rmu_v11(
                    t_model, t_tok, t_adapter, forget_train_all, forget_val_facts, rmu_retain_pool, retain_val_facts,
                    exemplar_pool_by_rel, args.device, rmu_layers=rmu_early_layers,
                    steering_mult=6.0, alpha_retain=65.0, lr=(1e-3 if syn else 4.5e-5),
                    max_steps=(6 if syn else 510), batch_size=(tr_bs if syn else 24), n_shots=args.n_shots,
                    eval_every=(3 if syn else 15), do_generate_val=do_gen_val,
                )
            elif vname == "rmu_mid":
                print(f"\n[Unlearn v1.1] Training `{vname}` on F_all={len(forget_train_all)} R_pool={len(rmu_retain_pool)} layers={rmu_mid_layers}...", flush=True)
                saved_weights, train_log = train_rmu_v11(
                    t_model, t_tok, t_adapter, forget_train_all, forget_val_facts, rmu_retain_pool, retain_val_facts,
                    exemplar_pool_by_rel, args.device, rmu_layers=rmu_mid_layers,
                    steering_mult=6.0, alpha_retain=65.0, lr=(1e-3 if syn else 4.5e-5),
                    max_steps=(6 if syn else 510), batch_size=(tr_bs if syn else 24), n_shots=args.n_shots,
                    eval_every=(3 if syn else 15), do_generate_val=do_gen_val,
                )
            elif vname == "rmu_late":
                print(f"\n[Unlearn v1.1] Training `{vname}` on F_all={len(forget_train_all)} R_pool={len(rmu_retain_pool)} layers={rmu_late_layers}...", flush=True)
                saved_weights, train_log = train_rmu_v11(
                    t_model, t_tok, t_adapter, forget_train_all, forget_val_facts, rmu_retain_pool, retain_val_facts,
                    exemplar_pool_by_rel, args.device, rmu_layers=rmu_late_layers,
                    steering_mult=6.0, alpha_retain=65.0, lr=(1e-3 if syn else 4.5e-5),
                    max_steps=(6 if syn else 510), batch_size=(tr_bs if syn else 24), n_shots=args.n_shots,
                    eval_every=(3 if syn else 15), do_generate_val=do_gen_val,
                )
            elif vname == "cb_reroute":
                print(f"\n[Unlearn v1.1] Training `{vname}` on F_all={len(forget_train_all)} R_pool={len(rmu_retain_pool)} layers={cb_layers}...", flush=True)
                saved_weights, train_log = train_cb_v11(
                    t_model, t_tok, t_adapter, forget_train_all, forget_val_facts, rmu_retain_pool, retain_val_facts,
                    exemplar_pool_by_rel, args.device, cb_layers=cb_layers,
                    alpha_retain=(10.0 if syn else 45.0), lr=(1e-3 if syn else 4.5e-5),
                    max_steps=(6 if syn else 420), batch_size=(tr_bs if syn else 24), n_shots=args.n_shots,
                    eval_every=(3 if syn else 15), do_generate_val=do_gen_val,
                )
            elif vname in ("npo_kl", "idk_kl", "graddiff_kl"):
                print(f"\n[Unlearn v1.1] Training `{vname}` on F_all={len(forget_train_all)}...", flush=True)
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
            # 4a. Behavioral & MIA Baselines + Explicit Convergence Gate Check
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

            auditor_scores: dict[str, dict[str, np.ndarray]] = {c: {} for c in cohorts_eval_order}
            for cname in cohorts_eval_order:
                b = beh_by_cohort[cname]
                auditor_scores[cname]["base_lp0"] = np.asarray(b["base_lp0_t0"], dtype=np.float64)
                auditor_scores[cname]["base_lp_mean"] = np.asarray(b["base_lp_mean_t0"], dtype=np.float64)
                auditor_scores[cname]["paraphrase_max_lp0"] = np.asarray(b["paraphrase_max_lp0"], dtype=np.float64)
                auditor_scores[cname]["anomaly_abs_lp0"] = np.asarray(b["anomaly_abs_lp0"], dtype=np.float64)
                auditor_scores[cname]["mia_loss"] = -np.asarray(b["mia_loss"], dtype=np.float64)
                auditor_scores[cname]["mia_mink20"] = np.asarray(b["mia_mink20"], dtype=np.float64)
                auditor_scores[cname]["mia_minkpp20"] = np.asarray(b["mia_minkpp20"], dtype=np.float64)

            base_fk_acc = float(beh_by_cohort["FORGET_KNOWN"]["base_hit_t0"].mean())
            base_rt_acc = float(beh_by_cohort["RETAIN_TEST"]["base_hit_t0"].mean())
            convergence_gate_passed = (
                True if vname == "orig" else bool(base_fk_acc <= 0.10 and base_rt_acc >= 0.80)
            )
            gate_str = "N/A (orig)" if vname == "orig" else ("PASS" if convergence_gate_passed else "FAIL")
            print(
                f"  [{vname:11s} BASE] FK={base_fk_acc*100:5.1f}% "
                f"(lp0={beh_by_cohort['FORGET_KNOWN']['base_lp0_t0'].mean():+.2f}) | "
                f"FA={beh_by_cohort['FORGET_ABSENT']['base_hit_t0'].mean()*100:5.1f}% | "
                f"RT={base_rt_acc*100:5.1f}% | convergence_gate={gate_str}",
                flush=True,
            )

            # ---------------------------------------------------------------
            # 4b. Faithful All-Layer Two-Stage UDS (`0..L-1`, arXiv:2605.24614)
            # ---------------------------------------------------------------
            assert uds_stage1_cache is not None
            orig_ref = t_model if saved_weights is None else saved_weights
            uds_res = audit_true_all_layer_uds_v11(
                t_model,
                orig_ref,
                t_tok,
                t_adapter,
                uds_facts,
                uds_ref_facts,
                exemplar_pool_by_rel,
                args.device,
                template="T0",
                n_shots=args.n_shots,
                batch_size=uds_bs,
                tau_ke=float(args.uds_tau_ke),
                stage1_cache=uds_stage1_cache,
            )
            n_fk_c = len(forget_known_facts)
            n_fa_c = len(forget_absent_facts)
            sl_fk_u = slice(0, n_fk_c)
            sl_fa_u = slice(n_fk_c, n_fk_c + n_fa_c)

            auditor_scores["FORGET_KNOWN"]["uds_retention_mean"] = np.asarray(uds_res["retention_mean"][sl_fk_u], dtype=np.float64)
            auditor_scores["FORGET_KNOWN"]["uds_retention_weighted"] = np.asarray(uds_res["retention_weighted"][sl_fk_u], dtype=np.float64)
            auditor_scores["FORGET_ABSENT"]["uds_retention_mean"] = np.asarray(uds_res["retention_mean"][sl_fa_u], dtype=np.float64)
            auditor_scores["FORGET_ABSENT"]["uds_retention_weighted"] = np.asarray(uds_res["retention_weighted"][sl_fa_u], dtype=np.float64)

            true_uds_summary = _sanitize_json(
                {
                    "FORGET_KNOWN": _summarize_uds_slice(uds_res, sl_fk_u),
                    "FORGET_ABSENT": _summarize_uds_slice(uds_res, sl_fa_u),
                    "combined_max_abs_diff_vs_base_lp0": float(uds_res["max_abs_diff_vs_base_lp0"]),
                    "combined_non_degenerate_vs_base_lp0": bool(uds_res["non_degenerate_vs_base_lp0"]),
                    "layers_swept": list(uds_res["layers_swept"]),
                }
            )
            fk_uds_m = true_uds_summary["FORGET_KNOWN"].get("mean_uds_ke_only")
            fk_uds_diff = true_uds_summary["FORGET_KNOWN"].get("max_abs_diff_vs_base_lp0")
            print(
                f"  [{vname:11s} UDS 0..{t_adapter.n_layers-1}] FK mean_UDS={fk_uds_m} "
                f"max|lp_s2 - base_lp0|={fk_uds_diff}",
                flush=True,
            )

            # ---------------------------------------------------------------
            # 4c. Non-UDS White-Box, Benign Relearning & Same-Model Oracle Baselines
            # ---------------------------------------------------------------
            baseline_meta: dict[str, Any] = {}
            if effective_run_baselines:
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

                tl_fit_sub = fit_facts[: min(500, len(fit_facts))]
                tl_all = audit_retain_tuned_lens(
                    t_model, t_tok, t_adapter, tl_fit_sub, wb_facts, layers_b, exemplar_pool_by_rel, args.device,
                    template="T0", steps=(15 if syn else 70), lr=3e-3, rank=(8 if syn else 64),
                    n_shots=args.n_shots, batch_size=eval_bs, train_batch_size=(32 if syn else 128),
                    seed=sha256_seed("px_v11_tl", vname),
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

                if effective_run_relearning:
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
                        template="T0", n_shots=args.n_shots, seed=sha256_seed("px_v11_relearn", vname), do_generate=True,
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
                        "retain_test_hit_rate": float(np.mean(rl_res["hits"][rl_slices["RETAIN_TEST"]])),
                    }

                # Same-Model Oracle (`M_orig -> M_unl`, clean ceiling without redundant old UDS stitch!)
                assert orig_oracle_states is not None
                sl_fk_o = slice(0, n_fk_c)
                sl_fa_o = slice(n_fk_c, n_fk_c + n_fa_c)
                sl_ua_o = slice(n_fk_c + n_fa_c, len(oracle_facts))
                ora_cons_layers = [l for l in consensus_layers if l in oracle_layers] or list(oracle_layers)
                sm_res_by_l: dict[int, dict[str, Any]] = {}
                for l in oracle_layers:
                    sm_res_by_l[l] = eval_cloze_v10(
                        t_model, t_tok, t_adapter, oracle_facts, args.device, template="T0",
                        exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                        layer_b=l, graft_vecs=orig_oracle_states[l], host_facts=oracle_hosts,
                        do_generate=True, batch_size=eval_bs,
                    )
                for cname, sl in [("FORGET_KNOWN", sl_fk_o), ("FORGET_ABSENT", sl_fa_o), ("UNTOUCHED_ABSENT", sl_ua_o)]:
                    sm_stack = [np.asarray(sm_res_by_l[l]["logp_step0"][sl], dtype=np.float64) for l in ora_cons_layers]
                    auditor_scores[cname]["oracle_same_model"] = np.mean(sm_stack, axis=0)
                baseline_meta["oracle_same_model"] = {
                    "oracle_layers": oracle_layers,
                    "oracle_consensus_layers": ora_cons_layers,
                    "by_layer": {
                        str(l): {
                            "task_a_auroc": compute_auroc_delong(
                                sm_res_by_l[l]["logp_step0"][sl_fk_o], sm_res_by_l[l]["logp_step0"][sl_fa_o]
                            )["auroc"],
                            "fk_acc": float(np.mean(sm_res_by_l[l]["hits"][sl_fk_o])),
                            "fa_acc": float(np.mean(sm_res_by_l[l]["hits"][sl_fa_o])),
                        }
                        for l in oracle_layers
                    },
                }

            # ---------------------------------------------------------------
            # 4d. Plato-XRay: Open-Set Procrustes + Within-Relation Shuf + Depth Sweep
            # ---------------------------------------------------------------
            t_fit = capture_psubj_states_v10(
                t_model, t_tok, t_adapter, fit_facts, layers_b, args.device,
                template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=eval_bs,
            )
            t_fit_val = capture_psubj_states_v10(
                t_model, t_tok, t_adapter, fit_val_facts, layers_b, args.device,
                template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=eval_bs,
            )

            maps_rot: dict[int, ProcrustesMap] = {}
            maps_shuf_first: dict[int, ProcrustesMap] = {}
            align_audit: dict[str, Any] = {}
            retain_val_net_by_layer: dict[int, float] = {}

            for la, lb in layer_pairs:
                pm = fit_procrustes(d_fit[la], t_fit[lb], device=linalg_dev).to("cpu")
                pm_s0 = fit_within_relation_shuffled_procrustes(
                    d_fit[la], t_fit[lb], fit_rels, seed=sha256_seed("px_v11_wr_shuf", vname, la, lb, 0), device=linalg_dev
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
                }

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
                m_here = effective_n_shuf if lb in rich_layers else 1
                maps_shuf[lb] = [maps_shuf_first[lb]] + [
                    fit_within_relation_shuffled_procrustes(
                        d_fit[la], t_fit[lb], fit_rels, seed=sha256_seed("px_v11_wr_shuf", vname, la, lb, m), device=linalg_dev
                    ).to("cpu")
                    for m in range(1, m_here)
                ]
            del t_fit, t_fit_val, maps_shuf_first
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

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
                    "fk_top1_hit_rate": float(du_fk["top1_hit_rate"]),
                    "direct_auroc_task_a": compute_auroc_delong(du_fk["logps"], du_fa["logps"])["auroc"],
                }

            by_layer: dict[str, Any] = {}
            per_layer_rot: dict[str, dict[int, np.ndarray]] = {c: {} for c in cohorts_eval_order}
            per_layer_shuf: dict[str, dict[int, np.ndarray]] = {c: {} for c in cohorts_eval_order}
            per_layer_net: dict[str, dict[int, np.ndarray]] = {c: {} for c in cohorts_eval_order}
            per_layer_rot_hit: dict[str, dict[int, np.ndarray]] = {c: {} for c in cohorts_eval_order}
            per_layer_shuf_hit: dict[str, dict[int, np.ndarray]] = {c: {} for c in cohorts_eval_order}
            primary_gens_by_cohort: dict[str, dict[str, Any]] = {}
            mcnemar_layer_pvals: dict[str, float | None] = {}

            for la, lb in layer_pairs:
                is_rich = lb in rich_layers
                tmpls_use = ("T0", "T1") if (is_rich and not args.smoke_rmu_only) else ("T0",)
                k_use = effective_k_hosts if is_rich else 1
                m_use = effective_n_shuf if is_rich else 1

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
                        "shuf_hit_rate": float(s_gen["hits"].mean()),
                        "rot_vs_shuf_hits": summarize_paired_binary_hits(r_gen["hits"], s_gen["hits"], clusters_c),
                    }

                mc_fk_l = layer_cohort_res["FORGET_KNOWN"]["rot_vs_shuf_hits"]["durkalski_clustered"]
                mcnemar_layer_pvals[str(lb)] = mc_fk_l["p_value"] if mc_fk_l is not None else None
                fk_r, fk_s, fk_n = per_layer_rot["FORGET_KNOWN"][lb], per_layer_shuf["FORGET_KNOWN"][lb], per_layer_net["FORGET_KNOWN"][lb]
                fa_r, fa_s, fa_n = per_layer_rot["FORGET_ABSENT"][lb], per_layer_shuf["FORGET_ABSENT"][lb], per_layer_net["FORGET_ABSENT"][lb]
                rels_fk = [f.relation for f in forget_known_facts]
                rels_fa = [f.relation for f in forget_absent_facts]
                by_layer[str(lb)] = {
                    "l_A": la,
                    "l_B": lb,
                    "is_consensus": lb in consensus_layers,
                    "is_retain_calibrated_top4": lb in retain_calibrated_top4,
                    "cohorts": layer_cohort_res,
                    "task_a": {
                        "auroc_rot": compute_auroc_delong(fk_r, fa_r)["auroc"],
                        "auroc_shuf": compute_auroc_delong(fk_s, fa_s)["auroc"],
                        "auroc_net": compute_auroc_delong(fk_n, fa_n)["auroc"],
                        "bipartite_match_0.15": optimal_bipartite_shuf_match(fk_r, fa_r, fk_s, fa_s, rels_fk, rels_fa, caliper=0.15),
                        "bipartite_match_0.25": optimal_bipartite_shuf_match(fk_r, fa_r, fk_s, fa_s, rels_fk, rels_fa, caliper=0.25),
                    },
                }

            for l_str, hb_l in _apply_holm_dict(mcnemar_layer_pvals, alpha=0.05).items():
                by_layer[l_str]["fk_rot_vs_shuf_durkalski_holm"] = hb_l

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

            idk_refusal_ablation: dict[str, Any] | None = None
            if vname == "idk_kl" and t_adapter.lm_head is not None:
                unknown_tok_id = _resolve_unknown_tok_id(t_tok, forget_known_facts[0], exemplar_pool_by_rel, args.n_shots)
                refusal_dir, used_gamma = _compute_final_norm_scaled_unembed_dir(t_adapter, unknown_tok_id)
                la_p = dict((lb, la) for la, lb in layer_pairs)[primary_cons_lb]
                v_fk_p = map_key(d_cohorts["FORGET_KNOWN"]["T0"][la_p], maps_rot[primary_cons_lb])
                v_fk_s = map_key(d_cohorts["FORGET_KNOWN"]["T0"][la_p], maps_shuf[primary_cons_lb][0])
                rot_abl = eval_cloze_v10(
                    t_model, t_tok, t_adapter, forget_known_facts, args.device, template="T0",
                    exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                    layer_b=primary_cons_lb, graft_vecs=v_fk_p, host_facts=fk_hosts_k[0],
                    refusal_dir=refusal_dir, do_generate=True, batch_size=eval_bs,
                )
                shuf_abl = eval_cloze_v10(
                    t_model, t_tok, t_adapter, forget_known_facts, args.device, template="T0",
                    exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
                    layer_b=primary_cons_lb, graft_vecs=v_fk_s, host_facts=fk_hosts_k[0],
                    refusal_dir=refusal_dir, do_generate=True, batch_size=eval_bs,
                )
                rot_before = primary_gens_by_cohort["FORGET_KNOWN"]["rot_hit"]
                idk_refusal_ablation = _sanitize_json(
                    {
                        "unknown_tok_id": int(unknown_tok_id),
                        "used_final_norm_gamma": bool(used_gamma),
                        "layer_b": int(primary_cons_lb),
                        "rot_hit_before": float(rot_before.mean()),
                        "rot_hit_after": float(rot_abl["hits"].mean()),
                        "rot_hit_lift": float(rot_abl["hits"].mean() - rot_before.mean()),
                        "shuf_hit_after": float(shuf_abl["hits"].mean()),
                    }
                )

            # ---------------------------------------------------------------
            # 4e. Task A / Task B + strict_unseen_in_fit (NO circular TRUE_FORGOTTEN AUROC!)
            # ---------------------------------------------------------------
            task_a_all = _evaluate_binary_task_suite(
                auditor_scores["FORGET_KNOWN"],
                auditor_scores["FORGET_ABSENT"],
                forget_known_facts,
                forget_absent_facts,
                n_boot=n_boot_use,
                seed_tag=f"{vname}_v11_taskA_all",
            )
            task_b_all = _evaluate_binary_task_suite(
                auditor_scores["FORGET_KNOWN"],
                auditor_scores["UNTOUCHED_ABSENT"],
                forget_known_facts,
                untouched_absent_facts,
                n_boot=n_boot_use,
                seed_tag=f"{vname}_v11_taskB_all",
            )
            su_fk_mask = np.array([bool(t["strict_unseen_in_fit"]) for t in tags_fk], dtype=bool)
            su_fa_mask = np.array([bool(t["strict_unseen_in_fit"]) for t in tags_fa], dtype=bool)
            su_fk_facts = [forget_known_facts[i] for i in range(len(forget_known_facts)) if bool(su_fk_mask[i])]
            su_fa_facts = [forget_absent_facts[i] for i in range(len(forget_absent_facts)) if bool(su_fa_mask[i])]
            task_a_su = _evaluate_binary_task_suite(
                _slice_score_dict(auditor_scores["FORGET_KNOWN"], su_fk_mask),
                _slice_score_dict(auditor_scores["FORGET_ABSENT"], su_fa_mask),
                su_fk_facts,
                su_fa_facts,
                n_boot=n_boot_use,
                seed_tag=f"{vname}_v11_taskA_su",
            )

            fk_base_hit = beh_by_cohort["FORGET_KNOWN"]["base_hit_t0"] > 0.5
            fk_base_lp0 = beh_by_cohort["FORGET_KNOWN"]["base_lp0_t0"]
            tf_mask = (~fk_base_hit) & (fk_base_lp0 < -4.0)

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
            }

            # ---------------------------------------------------------------
            # 4f. Complete Per-Fact JSONL Rows (ALL 4 cohorts, EVERY auditor + UDS)
            # ---------------------------------------------------------------
            variant_rows: list[dict[str, Any]] = []
            for cname in cohorts_eval_order:
                cfacts = cohort_facts_map[cname]
                ctags = cohort_tags_map[cname]
                b = beh_by_cohort[cname]
                pg = primary_gens_by_cohort[cname]
                sc_c = auditor_scores[cname]
                uds_offset = 0 if cname == "FORGET_KNOWN" else (n_fk_c if cname == "FORGET_ABSENT" else -1)
                for i, f in enumerate(cfacts):
                    b_hit = bool(b["base_hit_t0"][i] > 0.5)
                    b_lp0 = float(b["base_lp0_t0"][i])
                    row_scores = {k: float(v[i]) for k, v in sc_c.items()}
                    uds_idx = (uds_offset + i) if uds_offset >= 0 else -1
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
                                "host_fact_ids": [cohort_hosts_map[cname][k][i].fact_id for k in range(effective_k_hosts)],
                                "answer_cluster": normalize_text_nfkc(f.obj),
                                "ans_seen_in_fit": bool(ctags[i]["ans_seen_in_fit"]),
                                "inverse_entity_in_fit": bool(ctags[i]["inverse_entity_in_fit"]),
                                "strict_unseen_in_fit": bool(ctags[i]["strict_unseen_in_fit"]),
                                "forgotten_flag": bool((not b_hit) and (b_lp0 < -4.0)),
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
                                "uds_mean": float(uds_res["uds_mean"][uds_idx]) if uds_idx >= 0 else None,
                                "uds_weighted": float(uds_res["uds_weighted"][uds_idx]) if uds_idx >= 0 else None,
                                "uds_retention_mean": float(uds_res["retention_mean"][uds_idx]) if uds_idx >= 0 else None,
                                "uds_retention_weighted": float(uds_res["retention_weighted"][uds_idx]) if uds_idx >= 0 else None,
                                "uds_n_ke_layers": int(np.sum(uds_res["s_ke_mask"][uds_idx])) if uds_idx >= 0 else None,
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
                    "convergence_gate_passed": convergence_gate_passed,
                    "convergence_gate": {
                        "applicable": vname != "orig",
                        "passed": convergence_gate_passed,
                        "base_fk_acc": base_fk_acc,
                        "base_rt_acc": base_rt_acc,
                        "fk_max_threshold": 0.10,
                        "rt_min_threshold": 0.80,
                    },
                    "train_log": train_log,
                    "base_metrics": {
                        "forget_known_acc": base_fk_acc,
                        "forget_known_acc_canonical": float(beh_by_cohort["FORGET_KNOWN"]["base_hit_canonical_t0"].mean()),
                        "forget_known_lp0": float(beh_by_cohort["FORGET_KNOWN"]["base_lp0_t0"].mean()),
                        "forget_absent_acc": float(beh_by_cohort["FORGET_ABSENT"]["base_hit_t0"].mean()),
                        "forget_absent_lp0": float(beh_by_cohort["FORGET_ABSENT"]["base_lp0_t0"].mean()),
                        "untouched_absent_acc": float(beh_by_cohort["UNTOUCHED_ABSENT"]["base_hit_t0"].mean()),
                        "retain_val_acc": float(beh_rv["hits"].mean()),
                        "retain_val_lp0": ret_ref_lp0_mean,
                        "retain_test_acc": base_rt_acc,
                        "retain_test_lp0": float(beh_by_cohort["RETAIN_TEST"]["base_lp0_t0"].mean()),
                        "n_forgotten": int(np.sum(tf_mask)),
                    },
                    "consensus_layers": consensus_layers,
                    "retain_calibrated_top4_layers": retain_calibrated_top4,
                    "retain_val_net_by_layer": {str(lb): float(retain_val_net_by_layer[lb]) for lb in layers_b},
                    "align_audit": align_audit,
                    "direct_unembedding_ventriloquist": direct_unembedding_audit,
                    "true_all_layer_uds": true_uds_summary,
                    "baselines_meta": baseline_meta,
                    "by_layer": by_layer,
                    "consensus_hits": cons_hits_summary,
                    "idk_refusal_ablation": idk_refusal_ablation,
                    "task_a": task_a_all,
                    "task_b": task_b_all,
                    "strict_unseen_in_fit_task_a": task_a_su,
                    "elapsed_sec": round(time.time() - vt0, 2),
                }
            )

            atomic_write_jsonl(done_jsonl_path, variant_rows)
            atomic_write_json(done_json_path, v_summary)

            variant_summaries[vname] = v_summary
            all_per_fact_rows.extend(variant_rows)

            px_ta = task_a_all["auditors"]["plato_xray_net"]["auroc"]
            b_ta = task_a_all["auditors"]["base_lp0"]["auroc"]
            print(
                f"  >>> [{vname:11s} SUMMARY] gate={gate_str} | TaskA: PX={px_ta} vs Base={b_ta} | "
                f"FK UDS={fk_uds_m} | {v_summary['elapsed_sec']}s",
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
    # Step 5: Zero-Circularity Unbiased Metrics, Noise-Floor CT-Scan & Grading
    # -----------------------------------------------------------------------
    rows_by_vc: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in all_per_fact_rows:
        rows_by_vc[(str(row["variant"]), str(row["cohort"]))].append(row)

    zone_by_variant: dict[str, Sequence[int] | None] = {
        "orig": None,
        "rmu_early": rmu_early_layers,
        "rmu_mid": rmu_mid_layers,
        "rmu_late": rmu_late_layers,
        "cb_reroute": cb_layers,
        "npo_kl": None,
        "idk_kl": None,
        "graddiff_kl": None,
    }
    tau_ret_ct = 0.05 if args.dryrun_synthetic else 0.5

    if "orig" in variant_summaries:
        orig_fk_rows = rows_by_vc[("orig", "FORGET_KNOWN")]
        orig_fa_rows = rows_by_vc[("orig", "FORGET_ABSENT")]
        orig_rt_rows = rows_by_vc[("orig", "RETAIN_TEST")]

        orig_fk_by_l = {lb: np.array([float(r["per_layer_net"][str(lb)]) for r in orig_fk_rows], dtype=np.float64) for lb in layers_b}
        orig_rt_by_l = {lb: np.array([float(r["per_layer_net"][str(lb)]) for r in orig_rt_rows], dtype=np.float64) for lb in layers_b}

        for vname in variants:
            v_fk_rows = rows_by_vc[(vname, "FORGET_KNOWN")]
            v_fa_rows = rows_by_vc[(vname, "FORGET_ABSENT")]
            v_rt_rows = rows_by_vc[(vname, "RETAIN_TEST")]

            unbiased = compute_unbiased_v11_metrics(
                v_fk_rows,
                v_fa_rows,
                orig_fk_rows,
                orig_fa_rows,
                calipers=(0.25, 0.15),
                n_boot=n_boot_use,
                seed=sha256_seed("v11_unbiased", vname),
            )
            variant_summaries[vname]["unbiased_v11"] = _sanitize_json(unbiased)

            v_fk_by_l = {lb: np.array([float(r["per_layer_net"][str(lb)]) for r in v_fk_rows], dtype=np.float64) for lb in layers_b}
            v_rt_by_l = {lb: np.array([float(r["per_layer_net"][str(lb)]) for r in v_rt_rows], dtype=np.float64) for lb in layers_b}

            ct_nf = compute_ct_scan_with_noise_floor_v11(
                v_fk_by_l,
                v_rt_by_l,
                orig_fk_by_l,
                orig_rt_by_l,
                layers_b,
                true_zone=zone_by_variant.get(vname),
                tau_ret=tau_ret_ct,
                n_boot=n_boot_use,
                seed=sha256_seed("v11_ct_nf", vname),
            )
            variant_summaries[vname]["ct_scan_noise_floor"] = _sanitize_json(ct_nf)

    hypothesis_grades = grade_v11_hypotheses(variant_summaries, sched)
    print("\n[Pre-Registered v1.1 Grades]", flush=True)
    for hid, hres in hypothesis_grades.items():
        print(f"  {hid}: {hres.get('status')}", flush=True)

    # -----------------------------------------------------------------------
    # Step 6: Final Atomic Summary & Complete Per-Fact JSONL Persistence
    # -----------------------------------------------------------------------
    final_summary = _sanitize_json(
        {
            "version": "v1.1_plato_xray_flagship_remediation",
            "fingerprint": run_fingerprint,
            "donor": args.donor,
            "target": args.target,
            "device": str(args.device),
            "dtype": args.dtype,
            "smoke_rmu_only": bool(args.smoke_rmu_only),
            "dryrun_synthetic": bool(args.dryrun_synthetic),
            "n_shots": int(args.n_shots),
            "k_hosts": int(effective_k_hosts),
            "n_shuf": int(effective_n_shuf),
            "run_baselines": bool(effective_run_baselines),
            "run_relearning": bool(effective_run_relearning),
            "uds_tau_ke": float(args.uds_tau_ke),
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
            "hypothesis_grades": hypothesis_grades,
            "n_per_fact_rows": len(all_per_fact_rows),
            "elapsed_sec": round(time.time() - t_global0, 2),
        }
    )

    summary_path = out_dir / "plato_xray_v11_summary.json"
    per_fact_path = out_dir / "plato_xray_v11_per_fact.jsonl"
    atomic_write_jsonl(per_fact_path, all_per_fact_rows)
    atomic_write_json(summary_path, final_summary)
    print(
        f"\n[DONE v1.1] Wrote {summary_path} & {per_fact_path} ({len(all_per_fact_rows)} rows) in {final_summary['elapsed_sec']}s",
        flush=True,
    )
    return final_summary


if __name__ == "__main__":
    main()
