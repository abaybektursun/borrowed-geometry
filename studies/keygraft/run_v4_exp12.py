"""KEYGRAFT v4 Verification Runner: EXP-1a, EXP-1b, and EXP-2 for Any Dense Cross-Family Pair.

Runs strictly sequentially (load Donor A -> extract all CPU tensors + donor MLP weights ->
free Donor A VRAM/RAM -> load Recipient B -> run all geometry, spectral, E1.5, and causal evals)
with all alignment/SVD/spectral/correlation math in fp64 and all hook/residual/logit math in fp32.

Experiments covered:
  - EXP-1a (H_KG8 & de Varda 2611.26920):
      * E1.5 W_down alignment under R_out, R_mid, and R_delta (full-rank fp64 Procrustes),
        selecting top-512 columns by BOTH raw active energy E[|a|]*||w|| and relation-centered
        active energy E[|a - mu_rel|]*||w||, evaluated on BOTH raw columns AND column-demeaned
        columns (subtracting the 512-column mean vector before unit-norm, testing P4_E15_DEMEAN).
      * Baselines: 5-draw subspace-matched Q_{512} (both normalize-before-Q `nb` and
        normalize-after-Q `na`), R_rand, per-column 99.9th-percentile excess, and mutual-best-match
        (MBM) count.
      * Gauge-free activation-correlation matching across POOL_TEST (n=1000) for top-512 neurons
        (both raw and relation-centered activations) vs 5-draw Q_{512}-rotated activations and
        fact-shuffled null.
  - EXP-1b (H_KG4 Spectral Test):
      * Exact 2-BPE-token human-subject spectral rank (r_eff, e_8) comparing human S1
        (sport, occupation, religion, place of birth) vs human S2 (father, mother) across
        intersection (len_A==2 & len_B==2), donor-only, recipient-only, and in-prompt 2-tok span,
        with matched-n subsampling (min(32, min_rel_n), 20 draws), exact_permutation_diff_p,
        within-relation subject bootstrap, and relation-demeaned pooled 2-token subject bootstrap.
  - EXP-2 (Frame Geometry + R_joint + Planted Twin + Causal K3_bypass & Controls):
      * Planted-twin positive control (Haar orthogonal Q_twin; asserts normalized traces >= 0.999
        and centered cosines >= 0.999).
      * Real POOL_TEST held-out frame geometry: R_mid, R_out, R_delta, R_joint, R_rand pairwise
        normalized traces, split-half reliability (same-quantity vs cross-quantity traces),
        top-PC restricted traces (k_pc in {128, 256, 512, 1024}), principal angles between
        top-128 subspaces of h_mid and d_mlp, and held-out raw & centered cosines on h_mid
        (kappa_mid), d_mlp (rho_cent), and h_out + const_mu_B_d baseline.
      * Causal unconfounded 8-arm evaluation on TEST_TRULY_ABSENT (n=150, T0 & T1) using
        PreMlpBypassKeySwapHook (K3_bypass_frozen_mlpB) and PosGatedCenteredMlpReplaceHook
        (K2_pos_gated_Rdelta_centered, K2_pos_gated_Rjoint_centered), with runtime identity parity
        checks (< 1e-5), full multi-level clean grading (raw, clean_no_cd, clean_no_bcd, obj_only),
        paired bootstrap CIs, exact McNemar tests, NPZ arrays, and full per-fact JSONL samples.

Usage:
  python3 -m studies.keygraft.run_v4_exp12 --dryrun-synthetic --out-dir /tmp/test_v4_exp12
  python3 -m studies.keygraft.run_v4_exp12 \\
      --donor NousResearch/Meta-Llama-3.1-8B \\
      --recipient Qwen/Qwen2.5-7B \\
      --l-a 8 --l-b 8 \\
      --phase0-dir results/keygraft/llama31_8b__qwen25_7b_w1/phase0 \\
      --out-dir results/keygraft/v4_exp12_qwen25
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
    atomic_write_json,
    atomic_write_jsonl,
    load_npz,
)
from studies.keygraft.lib.data import (
    CLOZE_TEMPLATES,
    FactRecord,
    SubjectAlignmentError,
    are_answers_conflicting,
    compute_teacher_forced_answer_ids,
    filter_facts_for_tokenizers,
    grade_multi_match,
    grade_top1_match,
    load_popqa_16_cloze,
    locate_subject_last_token,
    locate_subject_token_span,
    make_synthetic_popqa_fixture,
    normalize_text_nfkc,
    render_template,
)
from studies.keygraft.lib.fork_engine import capture_prefix_inputs, run_from_layer  # noqa: F401
from studies.keygraft.lib.hooks import (
    ResidualKeySwapHook,
    _ensure_adapter,
    make_q2pi_transform,
)
from studies.keygraft.lib.models import (
    ModelAdapter,
    apply_activation_fp32,
    apply_rmsnorm_fp32,
    get_effective_rmsnorm_weight_fp32,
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
    exact_permutation_diff_p,
    fact_alias_profile,
    fit_joint_procrustes,
    grade_all_clean_modes,
    resolve_linalg_device,
    spectral_effective_rank_and_e8_from_gram,
    spectral_effective_rank_and_e8_gram,
    spectral_effective_rank_and_e8_indexed_gram,
)
from studies.keygraft.run_bootstrap_split import (
    SPECTRAL_S1_RELATIONS,
    SPECTRAL_S2_RELATIONS,
    _spectral_class,
)
from studies.keygraft.run_phase0 import (
    build_synthetic_tokenizer,
    deserialize_facts_jsonl,
    free_model_vram,
    load_hf_tokenizer,
    resolve_device,
)

configure_blas_threads(8)


HUMAN_S1_RELATIONS: tuple[str, ...] = ("sport", "occupation", "religion", "place of birth")
HUMAN_S2_RELATIONS: tuple[str, ...] = ("father", "mother")
HUMAN_ALL_RELATIONS: tuple[str, ...] = HUMAN_S1_RELATIONS + HUMAN_S2_RELATIONS

CAUSAL_ARM_ORDER: tuple[str, ...] = (
    "base",
    "K3_live_mlpB",
    "K3_bypass_frozen_mlpB",
    "K3_wrong_subject_same_rel",
    "K3_bypass_wrong_subject_same_rel",
    "K3_shuffled_R",
    "K4_hout_swap",
    "K2_pos_gated_Rdelta_centered",
    "K2_pos_gated_Rjoint_centered",
)

CLEAN_MODES: tuple[str, ...] = ("raw", "clean_no_cd", "clean_no_bcd", "obj_only")


# ---------------------------------------------------------------------------
# General Utilities: Strict JSON, Stratified Sampling, Model Loading, Joint Map
# ---------------------------------------------------------------------------


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats and numpy scalars for strict JSON (allow_nan=False)."""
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
    """Deterministic round-robin relation-stratified shuffle + cap (matching run_bootstrap_split.py)."""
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
    """Inspect `model.forward` explicitly for `use_cache` support (avoids swallowing hook TypeErrors)."""
    sig = inspect.signature(model.forward)
    return "use_cache" in sig.parameters


def _forward_no_cache(model: nn.Module, inp: torch.Tensor, supports_use_cache: bool) -> Any:
    if supports_use_cache:
        return model(input_ids=inp, use_cache=False)
    return model(input_ids=inp)


def load_popqa_filtered(
    tok_A: Any,
    tok_B: Any,
    *,
    phase0_dir: Path | None = None,
    dryrun_synthetic: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Load Wave-1 fixed-template PopQA filtered across both tokenizers (+ optional Wave-1 Phase 0 splits).

    If `phase0_dir` contains Wave-1 `facts_filtered.jsonl` + `phase0_per_fact.npz`, reuses the exact
    Wave-1 `TEST_TRULY_ABSENT` fact IDs and `high_purity_rank_gt_5` tags. Otherwise loads fresh
    PopQA-16-Cloze (`load_popqa_16_cloze`) and filters across `(tok_A, tok_B)` for automatic screening.
    """
    if dryrun_synthetic:
        raw_facts = make_synthetic_popqa_fixture(n_per_relation=30)  # 480 facts, all 2-token subjects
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
            "high_purity_ids": set(),
            "data_source": "synthetic_popqa_fixture",
        }

    # Try optional Phase 0 Wave-1 directory first
    if phase0_dir is not None:
        f_path = phase0_dir / "facts_filtered.jsonl"
        pf_path = phase0_dir / "phase0_per_fact.npz"
        if f_path.is_file() and pf_path.is_file():
            p0_facts = deserialize_facts_jsonl(f_path)
            pf = load_npz(pf_path)
            # Verify Wave-1 fixed T0 templates match current data.py CLOZE_TEMPLATES!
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
                if absent_ids:
                    print(
                        f"[Data] Reusing exact Wave-1 Phase 0 split from {phase0_dir}: "
                        f"kept={len(kept)}/{len(p0_facts)} (dropped={drop_rep['dropped_total']}), "
                        f"TEST_TRULY_ABSENT={len(absent_ids)}"
                    )
                    return {
                        "facts": kept,
                        "drop_report": drop_rep,
                        "pre_screened_absent_ids": absent_ids,
                        "high_purity_ids": hp5_ids & kept_ids,
                        "data_source": f"phase0_wave1:{phase0_dir}",
                    }
            print(
                f"[Data] Warning: --phase0-dir={phase0_dir} lacked Wave-1 templates (wave1_ok={wave1_ok}) "
                f"or TEST_TRULY_ABSENT (has_strata={has_strata}); falling back to fresh PopQA-16-Cloze + auto-screening."
            )
        else:
            print(
                f"[Data] Warning: --phase0-dir={phase0_dir} missing facts_filtered.jsonl or phase0_per_fact.npz; "
                "falling back to fresh PopQA-16-Cloze + auto-screening."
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
        "high_purity_ids": set(),
        "data_source": "popqa_16_cloze_fresh",
    }


# ---------------------------------------------------------------------------
# Single-Pass Batched Extraction (h_mid, d_mlp, h_out, a_mlp + Active Energy)
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_layer_states_single_pass(
    model: nn.Module,
    tokenizer: Any,
    facts: Sequence[FactRecord],
    layer_idx: int,
    *,
    fit_fact_ids: set[str],
    test_fact_ids: set[str],
    template: str = "T0",
    batch_size: int = 16,
    device: torch.device,
    top_n_e15: int = 512,
) -> dict[str, Any]:
    """Single batched pass extracting fp32 h_mid, d_mlp, h_out, active write energies, and top-N a_mlp_test.

    Accounts cleanly for `post_ffn_norm` if present and explicitly verifies:
      1. Exact identity: max(|(h_mid + d_mlp) - h_out|) < 1e-4
      2. Branch-sum verification: ||(h_mid + mlp_branch_out) - h_out||_F / ||h_out||_F
         (< 1e-4 in fp32, < 1e-2 in bf16) confirming h_mid + MLP_branch == h_out.
    """
    t0 = time.perf_counter()
    adapter = inspect_model(model, warn_on_post_norm=False)
    spec = adapter.get_layer(layer_idx)
    if spec.dense_mlp is None:
        raise ValueError(f"Layer {layer_idx} ({spec.kind}) is not a dense MLP layer")
    d_model = int(spec.d_model)
    d_act = int(spec.dense_mlp.down_proj.in_features)
    model_dtype = next(model.parameters()).dtype

    # Effective W_down columns (folding post_ffn_norm gamma if present)
    w_down = spec.dense_mlp.down_proj.weight.detach().float().cpu()  # [d_model, d_act]
    if spec.post_ffn_norm is not None:
        gamma_post, _, _ = get_effective_rmsnorm_weight_fp32(spec.post_ffn_norm)
        w_down_eff = w_down * gamma_post.cpu().unsqueeze(1)
    else:
        w_down_eff = w_down
    w_col_norms = torch.linalg.norm(w_down_eff, dim=0)  # [d_act]

    n_facts = len(facts)
    fid_to_row = {f.fact_id: i for i, f in enumerate(facts)}
    fit_rows = [i for i, f in enumerate(facts) if f.fact_id in fit_fact_ids]
    test_rows = [i for i, f in enumerate(facts) if f.fact_id in test_fact_ids]
    fit_row_to_local = {r: li for li, r in enumerate(fit_rows)}
    test_row_to_local = {r: li for li, r in enumerate(test_rows)}

    # Tokenize and bucket by exact sequence length (zero padding!)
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

    h_mid_all = torch.empty((n_facts, d_model), dtype=torch.float32)
    d_mlp_all = torch.empty((n_facts, d_model), dtype=torch.float32)
    h_out_all = torch.empty((n_facts, d_model), dtype=torch.float32)

    # Temporarily hold fit/test a_mlp on CPU in fp32 (immediately freed right after energy/slice!)
    a_mlp_fit_tmp = torch.empty((len(fit_rows), d_act), dtype=torch.float32)
    a_mlp_test_tmp = torch.empty((len(test_rows), d_act), dtype=torch.float32)

    pre_mod = spec.pre_mlp_norm if spec.pre_mlp_norm is not None else spec.mlp_block
    branch_mod = spec.post_ffn_norm if spec.post_ffn_norm is not None else spec.mlp_block

    buf: dict[str, torch.Tensor] = {}
    cur_pos_t: list[torch.Tensor] = []
    cur_bt: list[tuple[int, int]] = []

    def _slice_pos(x: torch.Tensor) -> torch.Tensor:
        xf = x.detach().float()
        if xf.ndim == 2 and cur_bt:
            b_sz, slen = cur_bt[0]
            if xf.shape[0] == b_sz * slen:
                xf = xf.view(b_sz, slen, -1)
        b_idx = torch.arange(xf.shape[0], device=xf.device)
        return xf[b_idx, cur_pos_t[0]].cpu()

    def _h_pre_mlp(mod: nn.Module, args: tuple[Any, ...]) -> None:
        if args and isinstance(args[0], torch.Tensor):
            buf["h_mid"] = _slice_pos(args[0])

    def _h_down_pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
        if args and isinstance(args[0], torch.Tensor):
            buf["a_mlp"] = _slice_pos(args[0])

    def _h_branch_post(mod: nn.Module, inp: Any, out: Any) -> None:
        hs = out[0] if isinstance(out, tuple) else out
        if isinstance(hs, torch.Tensor):
            buf["mlp_branch"] = _slice_pos(hs)

    def _h_layer_post(mod: nn.Module, inp: Any, out: Any) -> None:
        hs = out[0] if isinstance(out, tuple) else out
        if isinstance(hs, torch.Tensor):
            buf["h_out"] = _slice_pos(hs)

    handles = [
        pre_mod.register_forward_pre_hook(_h_pre_mlp),
        spec.dense_mlp.down_proj.register_forward_pre_hook(_h_down_pre),
        branch_mod.register_forward_hook(_h_branch_post),
        spec.layer.register_forward_hook(_h_layer_post),
    ]

    max_ident_err = 0.0
    max_branch_abs_err = 0.0
    branch_err_sq_sum = 0.0
    hout_sq_sum = 0.0

    supports_use_cache = _model_supports_use_cache(model)
    was_training = model.training
    model.eval()
    try:
        for slen, indices in by_len.items():
            for start in range(0, len(indices), batch_size):
                chunk = indices[start : start + batch_size]
                inp = torch.tensor([prompt_ids_list[i] for i in chunk], dtype=torch.long, device=device)
                pos_t = torch.tensor([int(subj_pos_arr[i]) for i in chunk], dtype=torch.long, device=device)
                cur_pos_t[:] = [pos_t]
                cur_bt[:] = [(len(chunk), slen)]
                buf.clear()

                _forward_no_cache(model, inp, supports_use_cache)

                hm = buf["h_mid"]
                ho = buf["h_out"]
                mb = buf["mlp_branch"]
                am = buf["a_mlp"]
                dm = ho - hm

                # Check exact identity h_mid + d_mlp == h_out and branch agreement
                ident_err = float(((hm + dm) - ho).abs().max().item())
                br_diff = (hm + mb) - ho
                br_abs = float(br_diff.abs().max().item())
                max_ident_err = max(max_ident_err, ident_err)
                max_branch_abs_err = max(max_branch_abs_err, br_abs)
                branch_err_sq_sum += float((br_diff * br_diff).sum().item())
                hout_sq_sum += float((ho * ho).sum().item())

                idx_t = torch.tensor(chunk, dtype=torch.long)
                h_mid_all[idx_t] = hm
                d_mlp_all[idx_t] = dm
                h_out_all[idx_t] = ho

                for bi, global_row in enumerate(chunk):
                    if global_row in fit_row_to_local:
                        a_mlp_fit_tmp[fit_row_to_local[global_row]] = am[bi]
                    if global_row in test_row_to_local:
                        a_mlp_test_tmp[test_row_to_local[global_row]] = am[bi]
    finally:
        for h in reversed(handles):
            h.remove()
        if was_training:
            model.train()

    branch_rel_err = math.sqrt(branch_err_sq_sum / max(hout_sq_sum, 1e-30))
    if max_ident_err >= 1e-4:
        raise AssertionError(f"h_mid + d_mlp == h_out identity check failed at L{layer_idx}: max_err={max_ident_err:.3e}")
    branch_tol = 1e-4 if model_dtype == torch.float32 else 1.5e-2
    if branch_rel_err >= branch_tol:
        raise AssertionError(
            f"h_mid + mlp_branch == h_out verification failed at L{layer_idx} (dtype={model_dtype}): "
            f"rel_err={branch_rel_err:.3e} >= {branch_tol:.3e} (max_abs={max_branch_abs_err:.3e})"
        )

    # Compute BOTH raw and relation-centered active write energies on POOL_FIT in fp32
    if len(fit_rows) == 0:
        raise ValueError("fit_fact_ids produced 0 matching rows during extraction")
    raw_mean_abs = a_mlp_fit_tmp.abs().mean(dim=0)
    raw_active_energy = raw_mean_abs * w_col_norms

    # Relation-centered |a_mlp - mu_rel| across POOL_FIT
    rel_groups: dict[str, list[int]] = defaultdict(list)
    for local_i, global_row in enumerate(fit_rows):
        rel_groups[facts[global_row].relation].append(local_i)
    rel_abs_sum = torch.zeros(d_act, dtype=torch.float64)
    for rel, loc_idxs in rel_groups.items():
        idx_t = torch.tensor(loc_idxs, dtype=torch.long)
        sub_a = a_mlp_fit_tmp.index_select(0, idx_t).to(torch.float64)
        mu_r = sub_a.mean(dim=0, keepdim=True)
        rel_abs_sum += (sub_a - mu_r).abs().sum(dim=0)
    rel_centered_mean_abs = (rel_abs_sum / float(len(fit_rows))).float()
    rel_centered_active_energy = rel_centered_mean_abs * w_col_norms

    # Free large POOL_FIT activation matrix immediately!
    del a_mlp_fit_tmp
    gc.collect()

    # Slice POOL_TEST activations ONLY for the selected top-N neurons (both criteria)
    k_sel = min(int(top_n_e15), d_act)
    sel_raw = torch.topk(raw_active_energy, k=k_sel, largest=True).indices
    sel_rel = torch.topk(rel_centered_active_energy, k=k_sel, largest=True).indices
    a_test_sel_raw = a_mlp_test_tmp.index_select(1, sel_raw).clone()  # [N_test, k_sel]
    a_test_sel_rel = a_mlp_test_tmp.index_select(1, sel_rel).clone()  # [N_test, k_sel]
    del a_mlp_test_tmp
    gc.collect()

    return {
        "layer_idx": int(layer_idx),
        "d_model": d_model,
        "d_act": d_act,
        "has_post_ffn_norm": bool(spec.has_post_ffn_norm),
        "fid_to_row": fid_to_row,
        "test_fids_ordered": [facts[r].fact_id for r in test_rows],
        "h_mid": h_mid_all,
        "d_mlp": d_mlp_all,
        "h_out": h_out_all,
        "w_down_eff": w_down_eff,
        "raw_active_energy": raw_active_energy,
        "rel_centered_active_energy": rel_centered_active_energy,
        "sel_raw": sel_raw,
        "sel_rel": sel_rel,
        "a_test_sel_raw": a_test_sel_raw,
        "a_test_sel_rel": a_test_sel_rel,
        "identity_check": {
            "model_dtype": str(model_dtype),
            "has_post_ffn_norm": bool(spec.has_post_ffn_norm),
            "h_mid_plus_d_mlp_eq_h_out_max_abs_err": max_ident_err,
            "h_mid_plus_branch_eq_h_out_max_abs_err": max_branch_abs_err,
            "h_mid_plus_branch_eq_h_out_rel_err": branch_rel_err,
            "passed": True,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Fast Batched Greedy Recall Screening (Used Only When --phase0-dir Omitted)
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
    """Exact greedy decoding on an equal-length batch (with automatic KV-cache when supported)."""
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
) -> dict[str, bool]:
    """Fast batched greedy recall screen returning `{fact_id: passed_raw_acc_multi}`."""
    if not facts:
        return {}
    by_len: dict[int, list[int]] = defaultdict(list)
    pids_list: list[list[int]] = []
    for i, f in enumerate(facts):
        p, _ = f.get_prompt_and_span(template)
        ids = list(tokenizer(p, add_special_tokens=True)["input_ids"])
        pids_list.append(ids)
        by_len[len(ids)].append(i)

    passed: dict[str, bool] = {}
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
                    passed[f.fact_id] = bool(grade_multi_match(txt, f.possible_answers))
    finally:
        if was_training:
            model.train()
    return passed


# ---------------------------------------------------------------------------
# EXP-1a: Column-Demeaned E1.5 Under R_out / R_mid / R_delta + Activation Matching
# ---------------------------------------------------------------------------


def _eval_similarity_matrix_fp64(sim: np.ndarray) -> dict[str, Any]:
    """Compute mean max cos, Hungarian mean cos, MBM count/cos, and upper-tail quantiles on [N, N] |sim|."""
    n = int(sim.shape[0])
    max_a = sim.max(axis=1).astype(np.float64)
    max_b = sim.max(axis=0).astype(np.float64)
    row_ind, col_ind = linear_sum_assignment(-sim)
    hung_vals = sim[row_ind, col_ind].astype(np.float64)

    best_b_for_a = sim.argmax(axis=1)
    best_a_for_b = sim.argmax(axis=0)
    mbm_mask = best_a_for_b[best_b_for_a] == np.arange(n)
    mbm_count = int(mbm_mask.sum())
    mbm_cos_mean = float(max_a[mbm_mask].mean()) if mbm_count > 0 else 0.0

    return {
        "n": n,
        "mean_max_cos": float(max_a.mean()),
        "mean_max_cos_B_to_A": float(max_b.mean()),
        "hungarian_mean_cos": float(hung_vals.mean()),
        "mbm_count": mbm_count,
        "mbm_frac": float(mbm_count / max(1, n)),
        "mbm_mean_cos": mbm_cos_mean,
        "q99_colmax": float(np.quantile(max_a, 0.99)),
        "q999_colmax": float(np.quantile(max_a, 0.999)),
        "q999_entry": float(np.quantile(sim, 0.999)),
        "_max_a": max_a,
        "_hung_vals": hung_vals,
        "_mbm_mask": mbm_mask.astype(np.int8),
        "_sim": sim,
    }


def _col_normalize_fp64(w: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    w64 = w.to(torch.float64)
    norms = torch.linalg.norm(w64, dim=0, keepdim=True).clamp_min(eps)
    return w64 / norms


def _rank1_mean_energy_t(w_sub: torch.Tensor) -> float:
    """Empirical rank-1 mean-column energy t = ||mean_j(u_j)||_2^2 = c^2 (Lemma 2 diagnostic)."""
    u = _col_normalize_fp64(w_sub)
    mu_u = u.mean(dim=1)
    return float((mu_u * mu_u).sum().item())


def run_exp1a_e15_and_act_matching(
    *,
    w_down_A: torch.Tensor,
    w_down_B: torch.Tensor,
    donor_energies: Mapping[str, torch.Tensor],
    recip_energies: Mapping[str, torch.Tensor],
    donor_a_test_by_crit: Mapping[str, torch.Tensor],
    recip_a_test_by_crit: Mapping[str, torch.Tensor],
    test_relations: Sequence[str],
    maps_by_name: Mapping[str, ProcrustesMap],
    pm_rand: ProcrustesMap,
    l_A: int,
    l_B: int,
    top_n: int = 512,
    n_q_draws: int = 5,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run EXP-1a: E1.5 under {R_out, R_mid, R_delta} x {raw, rel_centered} x {raw_cols, demeaned}
    plus gauge-free activation-correlation matching on POOL_TEST."""
    t0 = time.perf_counter()
    d_act_A = int(w_down_A.shape[1])
    d_act_B = int(w_down_B.shape[1])
    n_h = min(int(top_n), d_act_A, d_act_B)

    R_rand64 = pm_rand.R.detach().to(torch.float64).cpu()

    # Pre-normalize full W_down_B (raw and column-demeaned) for topN_vs_allB
    w_b64_full = w_down_B.detach().to(torch.float64).cpu()
    u_b_full_raw = _col_normalize_fp64(w_b64_full)
    u_b_full_dem = _col_normalize_fp64(w_b64_full - w_b64_full.mean(dim=1, keepdim=True))

    w_a64_full = w_down_A.detach().to(torch.float64).cpu()

    e15_results: dict[str, Any] = {}
    npz_out: dict[str, np.ndarray] = {}

    for crit_name in ("raw_active_energy", "rel_centered_active_energy"):
        sel_a = torch.topk(donor_energies[crit_name].detach().float().cpu(), k=n_h, largest=True).indices
        sel_b = torch.topk(recip_energies[crit_name].detach().float().cpu(), k=n_h, largest=True).indices

        w_a_sub_raw = w_a64_full.index_select(1, sel_a)  # [d_A, n_h]
        w_b_sub_raw = w_b64_full.index_select(1, sel_b)  # [d_B, n_h]

        w_a_sub_dem = w_a_sub_raw - w_a_sub_raw.mean(dim=1, keepdim=True)
        w_b_sub_dem = w_b_sub_raw - w_b_sub_raw.mean(dim=1, keepdim=True)

        crit_dict: dict[str, Any] = {
            "n_h": n_h,
            "t_c2_mean_write_energy_A_raw": _rank1_mean_energy_t(w_a_sub_raw),
            "t_c2_mean_write_energy_B_raw": _rank1_mean_energy_t(w_b_sub_raw),
            "t_c2_mean_write_energy_A_demeaned": _rank1_mean_energy_t(w_a_sub_dem),
            "t_c2_mean_write_energy_B_demeaned": _rank1_mean_energy_t(w_b_sub_dem),
            "modes": {},
        }

        for col_mode, wa_sub, wb_sub, ub_full in (
            ("raw_columns", w_a_sub_raw, w_b_sub_raw, u_b_full_raw),
            ("column_demeaned", w_a_sub_dem, w_b_sub_dem, u_b_full_dem),
        ):
            ua_sub = _col_normalize_fp64(wa_sub)  # [d_A, n_h]
            ub_sub = _col_normalize_fp64(wb_sub)  # [d_B, n_h]

            # Precompute 5 Q_{n_h} rotated versions of ua_sub (nb) and wa_sub (na)
            q_ua_draws: list[torch.Tensor] = []
            q_wa_draws: list[torch.Tensor] = []
            for q_seed in range(n_q_draws):
                q2pi = make_q2pi_transform(layer_idx=l_A, d_act=n_h, seed=seed + q_seed, device="cpu")
                q_ua_draws.append(q2pi.forward(ua_sub.float()).to(torch.float64))
                q_wa_draws.append(q2pi.forward(wa_sub.float()).to(torch.float64))

            def _eval_w_mapped(w_mapped: torch.Tensor) -> dict[str, Any]:
                u_m = _col_normalize_fp64(w_mapped)
                sim_sub = (u_m.T @ ub_sub).abs().numpy()
                res = _eval_similarity_matrix_fp64(sim_sub)
                sim_all = (u_m.T @ ub_full).abs().max(dim=1).values.numpy().astype(np.float64)
                res["mean_max_cos_vs_allB"] = float(sim_all.mean())
                return res

            # R_rand baseline (independent of map R)
            res_rand = _eval_w_mapped(R_rand64 @ wa_sub)

            mode_by_map: dict[str, Any] = {}
            for map_name in ("R_out", "R_mid", "R_delta"):
                R64 = maps_by_name[map_name].R.detach().to(torch.float64).cpu()
                res_true = _eval_w_mapped(R64 @ wa_sub)

                nb_runs = [_eval_w_mapped(R64 @ q_u) for q_u in q_ua_draws]
                na_runs = [_eval_w_mapped(R64 @ q_w) for q_w in q_wa_draws]

                def _agg_q(runs: list[dict[str, Any]]) -> dict[str, Any]:
                    pooled_colmax = np.concatenate([r["_max_a"] for r in runs], axis=0)
                    pooled_entries = np.concatenate([r["_sim"].reshape(-1) for r in runs], axis=0)
                    q999_colmax_null = float(np.quantile(pooled_colmax, 0.999))
                    q99_colmax_null = float(np.quantile(pooled_colmax, 0.99))
                    q999_entry_null = float(np.quantile(pooled_entries, 0.999))
                    return {
                        "n_draws": len(runs),
                        "mean_max_cos": float(np.mean([r["mean_max_cos"] for r in runs])),
                        "std_max_cos": float(np.std([r["mean_max_cos"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
                        "mean_max_cos_vs_allB": float(np.mean([r["mean_max_cos_vs_allB"] for r in runs])),
                        "hungarian_mean_cos": float(np.mean([r["hungarian_mean_cos"] for r in runs])),
                        "std_hungarian": float(np.std([r["hungarian_mean_cos"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
                        "mbm_count_mean": float(np.mean([r["mbm_count"] for r in runs])),
                        "mbm_count_std": float(np.std([r["mbm_count"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
                        "mbm_frac_mean": float(np.mean([r["mbm_frac"] for r in runs])),
                        "q99_colmax_null": q99_colmax_null,
                        "q999_colmax_null": q999_colmax_null,
                        "q999_entry_null": q999_entry_null,
                    }

                q_nb = _agg_q(nb_runs)
                q_na = _agg_q(na_runs)

                # Per-column 99.9th-percentile excess vs Q_{512} nb null
                true_colmax = res_true["_max_a"]
                true_entries = res_true["_sim"].reshape(-1)
                n_cols_gt_q999_nb = int(np.sum(true_colmax > q_nb["q999_colmax_null"]))
                n_cols_gt_q99_nb = int(np.sum(true_colmax > q_nb["q99_colmax_null"]))
                n_entries_gt_q999_nb = int(np.sum(true_entries > q_nb["q999_entry_null"]))
                frac_entries_gt_q999_nb = float(n_entries_gt_q999_nb / max(1, true_entries.size))

                ci_max_vs_qnb = paired_bootstrap_ci(
                    true_colmax,
                    np.full_like(true_colmax, q_nb["mean_max_cos"]),
                    n_boot=n_boot,
                    seed=("e15", crit_name, col_mode, map_name, "max_qnb", seed),
                )
                ci_hung_vs_qnb = paired_bootstrap_ci(
                    res_true["_hung_vals"],
                    np.full_like(res_true["_hung_vals"], q_nb["hungarian_mean_cos"]),
                    n_boot=n_boot,
                    seed=("e15", crit_name, col_mode, map_name, "hung_qnb", seed),
                )
                ci_max_vs_qna = paired_bootstrap_ci(
                    true_colmax,
                    np.full_like(true_colmax, q_na["mean_max_cos"]),
                    n_boot=n_boot,
                    seed=("e15", crit_name, col_mode, map_name, "max_qna", seed),
                )
                ci_hung_vs_qna = paired_bootstrap_ci(
                    res_true["_hung_vals"],
                    np.full_like(res_true["_hung_vals"], q_na["hungarian_mean_cos"]),
                    n_boot=n_boot,
                    seed=("e15", crit_name, col_mode, map_name, "hung_qna", seed),
                )
                ci_max_vs_rand = paired_bootstrap_ci(
                    true_colmax,
                    res_rand["_max_a"],
                    n_boot=n_boot,
                    seed=("e15", crit_name, col_mode, map_name, "max_rand", seed),
                )
                ci_hung_vs_rand = paired_bootstrap_ci(
                    res_true["_hung_vals"],
                    res_rand["_hung_vals"],
                    n_boot=n_boot,
                    seed=("e15", crit_name, col_mode, map_name, "hung_rand", seed),
                )

                def _strip(d: dict[str, Any]) -> dict[str, Any]:
                    return {k: v for k, v in d.items() if not k.startswith("_")}

                mode_by_map[map_name] = {
                    "true": _strip(res_true),
                    "Q_sub_nb": q_nb,
                    "Q_sub_na": q_na,
                    "R_rand": _strip(res_rand),
                    "excess_vs_Q_nb": {
                        "delta_mean_max_cos": float(res_true["mean_max_cos"] - q_nb["mean_max_cos"]),
                        "delta_hungarian": float(res_true["hungarian_mean_cos"] - q_nb["hungarian_mean_cos"]),
                        "delta_mbm_count": float(res_true["mbm_count"] - q_nb["mbm_count_mean"]),
                        "delta_q999_colmax": float(res_true["q999_colmax"] - q_nb["q999_colmax_null"]),
                        "delta_q99_colmax": float(res_true["q99_colmax"] - q_nb["q99_colmax_null"]),
                        "delta_q999_entry": float(res_true["q999_entry"] - q_nb["q999_entry_null"]),
                        "n_cols_exceed_null_q999": n_cols_gt_q999_nb,
                        "expected_cols_at_q999": float(0.001 * n_h),
                        "n_cols_exceed_null_q99": n_cols_gt_q99_nb,
                        "n_entries_exceed_null_q999": n_entries_gt_q999_nb,
                        "frac_entries_exceed_null_q999": frac_entries_gt_q999_nb,
                        "entry_q999_enrichment_ratio": float(frac_entries_gt_q999_nb / 0.001),
                    },
                    "ci_max_vs_Q_nb": ci_max_vs_qnb,
                    "ci_hung_vs_Q_nb": ci_hung_vs_qnb,
                    "ci_max_vs_Q_na": ci_max_vs_qna,
                    "ci_hung_vs_Q_na": ci_hung_vs_qna,
                    "ci_max_vs_R_rand": ci_max_vs_rand,
                    "ci_hung_vs_R_rand": ci_hung_vs_rand,
                }

                pfx = f"e15_{crit_name}_{col_mode}_{map_name}"
                npz_out[f"{pfx}_max_cos"] = true_colmax.astype(np.float32)
                npz_out[f"{pfx}_hung"] = res_true["_hung_vals"].astype(np.float32)
                npz_out[f"{pfx}_mbm"] = res_true["_mbm_mask"]

            crit_dict["modes"][col_mode] = mode_by_map
        e15_results[crit_name] = crit_dict

    # ------------------------------------------------------------------
    # Gauge-free Activation-Correlation Matching Across POOL_TEST (n=1000)
    # ------------------------------------------------------------------
    def _standardize_cols_fp64(mat: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
        c = mat - mat.mean(axis=0, keepdims=True)
        sd = c.std(axis=0, keepdims=True)
        valid = (sd.reshape(-1) > eps)
        safe_sd = np.where(sd > eps, sd, 1.0)
        z = np.where(sd > eps, c / safe_sd, 0.0)
        return z, valid

    def _relation_center_np(mat: np.ndarray, rels: Sequence[str]) -> np.ndarray:
        out = mat.copy()
        by_r: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rels):
            by_r[r].append(i)
        for r, idxs in by_r.items():
            if len(idxs) >= 2:
                out[idxs] -= out[idxs].mean(axis=0, keepdims=True)
            else:
                out[idxs] = 0.0
        return out

    act_matching_results: dict[str, Any] = {}
    for crit_name in ("raw_active_energy", "rel_centered_active_energy"):
        A_raw = donor_a_test_by_crit[crit_name][:, :n_h].detach().to(torch.float64).cpu().numpy()
        B_raw = recip_a_test_by_crit[crit_name][:, :n_h].detach().to(torch.float64).cpu().numpy()
        n_te = int(A_raw.shape[0])
        act_matching_results[crit_name] = {}

        for act_mode, A_m, B_m in (
            ("raw_activations", A_raw, B_raw),
            ("rel_centered_activations", _relation_center_np(A_raw, test_relations), _relation_center_np(B_raw, test_relations)),
        ):
            A_z, valid_a = _standardize_cols_fp64(A_m)
            B_z, valid_b = _standardize_cols_fp64(B_m)
            corr_true = np.clip(np.abs((A_z.T @ B_z) / float(max(1, n_te))), 0.0, 1.0)
            res_true = _eval_similarity_matrix_fp64(corr_true)

            # 5-draw Q_{n_h}-rotated activations (both on standardized A_z and on raw A_m!)
            q_std_runs: list[dict[str, Any]] = []
            q_raw_runs: list[dict[str, Any]] = []
            shuf_runs: list[dict[str, Any]] = []
            rng_shuf = np.random.default_rng(sha256_seed("act_match_shuf", crit_name, act_mode, seed))

            for q_seed in range(n_q_draws):
                q2pi = make_q2pi_transform(layer_idx=l_A, d_act=n_h, seed=seed + 100 + q_seed, device="cpu")
                # Q on standardized activations (unit-variance controlled, nb-equivalent)
                Az_rot_raw = q2pi.forward(torch.from_numpy(A_z.astype(np.float32))).to(torch.float64).numpy()
                Az_rot, _ = _standardize_cols_fp64(Az_rot_raw)
                corr_q_std = np.clip(np.abs((Az_rot.T @ B_z) / float(max(1, n_te))), 0.0, 1.0)
                q_std_runs.append(_eval_similarity_matrix_fp64(corr_q_std))

                # Q on raw activations (na-equivalent)
                Am_rot_raw = q2pi.forward(torch.from_numpy(A_m.astype(np.float32))).to(torch.float64).numpy()
                Am_rot, _ = _standardize_cols_fp64(Am_rot_raw)
                corr_q_raw = np.clip(np.abs((Am_rot.T @ B_z) / float(max(1, n_te))), 0.0, 1.0)
                q_raw_runs.append(_eval_similarity_matrix_fp64(corr_q_raw))

                # Fact-shuffled null (destroys cross-model fact correspondence)
                perm = rng_shuf.permutation(n_te)
                corr_sh = np.clip(np.abs((A_z.T @ B_z[perm]) / float(max(1, n_te))), 0.0, 1.0)
                shuf_runs.append(_eval_similarity_matrix_fp64(corr_sh))

            def _agg_act(runs: list[dict[str, Any]]) -> dict[str, Any]:
                pooled_cm = np.concatenate([r["_max_a"] for r in runs], axis=0)
                return {
                    "n_draws": len(runs),
                    "mean_max_abs_r": float(np.mean([r["mean_max_cos"] for r in runs])),
                    "std_max_abs_r": float(np.std([r["mean_max_cos"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
                    "hungarian_mean_abs_r": float(np.mean([r["hungarian_mean_cos"] for r in runs])),
                    "std_hungarian": float(np.std([r["hungarian_mean_cos"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
                    "mbm_count_mean": float(np.mean([r["mbm_count"] for r in runs])),
                    "mbm_count_std": float(np.std([r["mbm_count"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
                    "mbm_frac_mean": float(np.mean([r["mbm_frac"] for r in runs])),
                    "q999_colmax_null": float(np.quantile(pooled_cm, 0.999)),
                }

            q_std_agg = _agg_act(q_std_runs)
            q_raw_agg = _agg_act(q_raw_runs)
            shuf_agg = _agg_act(shuf_runs)

            ci_max_vs_qstd = paired_bootstrap_ci(
                res_true["_max_a"],
                np.full_like(res_true["_max_a"], q_std_agg["mean_max_abs_r"]),
                n_boot=n_boot,
                seed=("act_match", crit_name, act_mode, "max_qstd", seed),
            )
            ci_hung_vs_qstd = paired_bootstrap_ci(
                res_true["_hung_vals"],
                np.full_like(res_true["_hung_vals"], q_std_agg["hungarian_mean_abs_r"]),
                n_boot=n_boot,
                seed=("act_match", crit_name, act_mode, "hung_qstd", seed),
            )
            ci_max_vs_qraw = paired_bootstrap_ci(
                res_true["_max_a"],
                np.full_like(res_true["_max_a"], q_raw_agg["mean_max_abs_r"]),
                n_boot=n_boot,
                seed=("act_match", crit_name, act_mode, "max_qraw", seed),
            )
            ci_hung_vs_qraw = paired_bootstrap_ci(
                res_true["_hung_vals"],
                np.full_like(res_true["_hung_vals"], q_raw_agg["hungarian_mean_abs_r"]),
                n_boot=n_boot,
                seed=("act_match", crit_name, act_mode, "hung_qraw", seed),
            )
            ci_hung_vs_shuf = paired_bootstrap_ci(
                res_true["_hung_vals"],
                np.full_like(res_true["_hung_vals"], shuf_agg["hungarian_mean_abs_r"]),
                n_boot=n_boot,
                seed=("act_match", crit_name, act_mode, "hung_shuf", seed),
            )

            act_matching_results[crit_name][act_mode] = {
                "n_test_facts": n_te,
                "n_neurons": n_h,
                "n_nonzero_std_A": int(valid_a.sum()),
                "n_nonzero_std_B": int(valid_b.sum()),
                "true": {
                    "mean_max_abs_r": res_true["mean_max_cos"],
                    "mean_max_abs_r_B_to_A": res_true["mean_max_cos_B_to_A"],
                    "hungarian_mean_abs_r": res_true["hungarian_mean_cos"],
                    "mbm_count": res_true["mbm_count"],
                    "mbm_frac": res_true["mbm_frac"],
                    "mbm_mean_abs_r": res_true["mbm_mean_cos"],
                    "q99_colmax": res_true["q99_colmax"],
                    "q999_colmax": res_true["q999_colmax"],
                    "n_cols_exceed_qstd_q999": int(np.sum(res_true["_max_a"] > q_std_agg["q999_colmax_null"])),
                },
                "Q_on_standardized": q_std_agg,
                "Q_on_raw": q_raw_agg,
                "fact_shuffled_null": shuf_agg,
                "delta_vs_Q_std": {
                    "mean_max_abs_r": float(res_true["mean_max_cos"] - q_std_agg["mean_max_abs_r"]),
                    "hungarian_mean_abs_r": float(res_true["hungarian_mean_cos"] - q_std_agg["hungarian_mean_abs_r"]),
                    "mbm_count": float(res_true["mbm_count"] - q_std_agg["mbm_count_mean"]),
                },
                "delta_vs_Q_raw": {
                    "mean_max_abs_r": float(res_true["mean_max_cos"] - q_raw_agg["mean_max_abs_r"]),
                    "hungarian_mean_abs_r": float(res_true["hungarian_mean_cos"] - q_raw_agg["hungarian_mean_abs_r"]),
                    "mbm_count": float(res_true["mbm_count"] - q_raw_agg["mbm_count_mean"]),
                },
                "ci_max_vs_Q_std": ci_max_vs_qstd,
                "ci_hung_vs_Q_std": ci_hung_vs_qstd,
                "ci_max_vs_Q_raw": ci_max_vs_qraw,
                "ci_hung_vs_Q_raw": ci_hung_vs_qraw,
                "ci_hung_vs_shuf": ci_hung_vs_shuf,
            }

            pfx = f"actmatch_{crit_name}_{act_mode}"
            npz_out[f"{pfx}_max_r"] = res_true["_max_a"].astype(np.float32)
            npz_out[f"{pfx}_hung_r"] = res_true["_hung_vals"].astype(np.float32)
            npz_out[f"{pfx}_mbm"] = res_true["_mbm_mask"]

    summary = {
        "l_A": int(l_A),
        "l_B": int(l_B),
        "d_act_A": d_act_A,
        "d_act_B": d_act_B,
        "top_n": n_h,
        "n_q_draws": int(n_q_draws),
        "wdown_e15": e15_results,
        "activation_correlation_matching": act_matching_results,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return summary, npz_out


# ---------------------------------------------------------------------------
# EXP-1b: Matched 2-BPE-Token Human-Subject Spectral Test (H_KG4)
# ---------------------------------------------------------------------------


def _spectral_profile_fp64(
    Z: np.ndarray,
    *,
    device: str | torch.device | None = None,
) -> tuple[float, float]:
    """Compute exact fp64 Roy-Vetterli effective rank r_eff and top-8 variance fraction e_8 via Gram eigvalsh."""
    if Z.ndim != 2 or Z.shape[0] < 2:
        return float("nan"), float("nan")
    r_eff, e8 = spectral_effective_rank_and_e8_gram(Z, center=True, device=device)
    return float(r_eff), float(e8)


def _spectral_profile_from_gram_fp64(
    G_sub: np.ndarray,
    *,
    device: str | torch.device | None = None,
) -> tuple[float, float]:
    """Exact fp64 (r_eff, e_8) from an uncentered [m, m] Gram submatrix via double-centering + eigvalsh."""
    if G_sub.ndim != 2 or int(G_sub.shape[0]) < 2:
        return float("nan"), float("nan")
    r_eff, e8 = spectral_effective_rank_and_e8_from_gram(G_sub, double_center=True, device=device)
    return float(r_eff), float(e8)


def identify_2tok_human_facts(
    facts: Sequence[FactRecord],
    tok_A: Any,
    tok_B: Any,
) -> dict[str, Any]:
    """Tag human S1/S2 facts with standalone & in-prompt BPE token lengths in Donor A and Recipient B."""
    meta_by_fid: dict[str, dict[str, Any]] = {}
    selected_fids: set[str] = set()
    for f in facts:
        if f.relation not in HUMAN_ALL_RELATIONS:
            continue
        len_a = len(tok_A(f.subj, add_special_tokens=False)["input_ids"])
        len_b = len(tok_B(f.subj, add_special_tokens=False)["input_ids"])
        prompt_t0, span_t0 = f.get_prompt_and_span("T0")
        try:
            a0, a1 = locate_subject_token_span(tok_A, prompt_t0, f.subj, char_span=span_t0)
            span_len_a = int(a1 - a0 + 1)
        except SubjectAlignmentError:
            span_len_a = -1
        try:
            b0, b1 = locate_subject_token_span(tok_B, prompt_t0, f.subj, char_span=span_t0)
            span_len_b = int(b1 - b0 + 1)
        except SubjectAlignmentError:
            span_len_b = -1

        is_any_2tok = (len_a == 2) or (len_b == 2) or (span_len_a == 2 and span_len_b == 2)
        if is_any_2tok:
            selected_fids.add(f.fact_id)
            meta_by_fid[f.fact_id] = {
                "relation": f.relation,
                "split": f.split,
                "len_A": int(len_a),
                "len_B": int(len_b),
                "span_len_A": span_len_a,
                "span_len_B": span_len_b,
                "s_chr": len(f.subj),
                "s_wrd": len(f.subj.split()),
            }
    return {"selected_fids": selected_fids, "meta_by_fid": meta_by_fid}


def run_exp1b_matched_2tok_spectral(
    *,
    facts: Sequence[FactRecord],
    human_2tok_info: Mapping[str, Any],
    h_out_A: torch.Tensor,
    fid_to_row_A: Mapping[str, int],
    h_out_B: torch.Tensor,
    fid_to_row_B: Mapping[str, int],
    n_draws: int = 20,
    n_boot_pooled: int = 400,
    n_perm_pooled: int = 2000,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Run EXP-1b: matched-2-BPE-token human-subject S1 vs S2 spectral test (H_KG4)."""
    t0 = time.perf_counter()
    linalg_dev = resolve_linalg_device(device)
    meta_by_fid: Mapping[str, dict[str, Any]] = human_2tok_info["meta_by_fid"]
    fact_by_id = {f.fact_id: f for f in facts}

    cohort_preds = {
        "intersection_2tok": lambda m: (m["len_A"] == 2) and (m["len_B"] == 2),
        "donor_A_2tok": lambda m: m["len_A"] == 2,
        "recipient_B_2tok": lambda m: m["len_B"] == 2,
        "in_prompt_span_intersection_2tok": lambda m: (m["span_len_A"] == 2) and (m["span_len_B"] == 2),
    }

    results_by_split: dict[str, Any] = {}
    for split_mode in ("POOL_TEST", "ALL_SPLITS"):
        cohort_out: dict[str, Any] = {}
        for cohort_name, pred_fn in cohort_preds.items():
            fids_by_rel: dict[str, list[str]] = {r: [] for r in HUMAN_ALL_RELATIONS}
            for fid, m in meta_by_fid.items():
                if split_mode == "POOL_TEST" and m["split"] != "POOL_TEST":
                    continue
                if fid in fid_to_row_A and fid in fid_to_row_B and pred_fn(m):
                    fids_by_rel[m["relation"]].append(fid)
            for r in HUMAN_ALL_RELATIONS:
                fids_by_rel[r].sort()

            counts_by_rel = {r: len(fids_by_rel[r]) for r in HUMAN_ALL_RELATIONS}
            elig_counts = [c for c in counts_by_rel.values() if c >= 4]
            if not elig_counts:
                cohort_out[cohort_name] = {
                    "available": False,
                    "counts_by_relation": counts_by_rel,
                    "reason": "no_relation_with_at_least_4_subjects",
                }
                continue

            min_all_n = min(counts_by_rel.values())
            min_rel_n = min_all_n if min_all_n >= 4 else min(elig_counts)
            n_sub = min(32, int(min_rel_n))
            rng = np.random.default_rng(sha256_seed("exp1b", split_mode, cohort_name, seed))

            per_rel: dict[str, Any] = {}
            za_by_rel: dict[str, np.ndarray] = {}
            zb_by_rel: dict[str, np.ndarray] = {}
            ga_by_rel: dict[str, torch.Tensor] = {}
            gb_by_rel: dict[str, torch.Tensor] = {}

            for r in HUMAN_ALL_RELATIONS:
                fids = fids_by_rel[r]
                n_r = len(fids)
                if n_r < 2:
                    per_rel[r] = {"n": n_r, "spectral_class": _spectral_class(r), "eligible_matched_n": False}
                    continue
                idx_a = [fid_to_row_A[fid] for fid in fids]
                idx_b = [fid_to_row_B[fid] for fid in fids]
                za = h_out_A[idx_a].to(torch.float64).numpy()
                zb = h_out_B[idx_b].to(torch.float64).numpy()
                za_by_rel[r] = za
                zb_by_rel[r] = zb

                za_t = torch.from_numpy(za).to(device=linalg_dev, dtype=torch.float64)
                zb_t = torch.from_numpy(zb).to(device=linalg_dev, dtype=torch.float64)
                ga_r = za_t @ za_t.T
                gb_r = zb_t @ zb_t.T
                ga_by_rel[r] = ga_r
                gb_by_rel[r] = gb_r

                reff_a_raw, e8_a_raw = spectral_effective_rank_and_e8_from_gram(
                    ga_r, double_center=True, device=linalg_dev
                )
                reff_b_raw, e8_b_raw = spectral_effective_rank_and_e8_from_gram(
                    gb_r, double_center=True, device=linalg_dev
                )

                if n_r >= n_sub:
                    sub_idx = np.stack(
                        [rng.choice(n_r, size=n_sub, replace=False) for _ in range(n_draws)],
                        axis=0,
                    )
                    ra_arr, ea_arr = spectral_effective_rank_and_e8_indexed_gram(
                        ga_r, sub_idx, double_center=True, device=linalg_dev
                    )
                    rb_arr, eb_arr = spectral_effective_rank_and_e8_indexed_gram(
                        gb_r, sub_idx, double_center=True, device=linalg_dev
                    )
                    ra_m, rb_m = float(np.mean(ra_arr)), float(np.mean(rb_arr))
                    ea_m, eb_m = float(np.mean(ea_arr)), float(np.mean(eb_arr))
                    ra_sd = float(np.std(ra_arr, ddof=1)) if ra_arr.size > 1 else 0.0
                    rb_sd = float(np.std(rb_arr, ddof=1)) if rb_arr.size > 1 else 0.0
                    elig = True
                else:
                    ra_m = rb_m = ea_m = eb_m = ra_sd = rb_sd = float("nan")
                    elig = False

                s_chrs = [len(fact_by_id[fid].subj) for fid in fids]
                s_wrds = [len(fact_by_id[fid].subj.split()) for fid in fids]
                per_rel[r] = {
                    "n": n_r,
                    "spectral_class": _spectral_class(r),
                    "eligible_matched_n": elig,
                    "n_sub": int(n_sub),
                    "mean_s_chr": float(np.mean(s_chrs)),
                    "mean_s_wrd": float(np.mean(s_wrds)),
                    "r_eff_A": ra_m,
                    "r_eff_B": rb_m,
                    "r_eff_avg": 0.5 * (ra_m + rb_m) if (math.isfinite(ra_m) and math.isfinite(rb_m)) else float("nan"),
                    "r_eff_A_draw_std": ra_sd,
                    "r_eff_B_draw_std": rb_sd,
                    "e8_A": ea_m,
                    "e8_B": eb_m,
                    "e8_avg": 0.5 * (ea_m + eb_m) if (math.isfinite(ea_m) and math.isfinite(eb_m)) else float("nan"),
                    "r_eff_A_raw": float(reff_a_raw),
                    "r_eff_B_raw": float(reff_b_raw),
                    "e8_A_raw": float(e8_a_raw),
                    "e8_B_raw": float(e8_b_raw),
                }

            # 1. Relation-level exact permutation test (S1 human vs S2 human)
            rel_perm: dict[str, Any] = {}
            for mkey in ("r_eff_A", "r_eff_B", "r_eff_avg", "e8_A", "e8_B", "e8_avg"):
                s1_vals = [
                    per_rel[r][mkey]
                    for r in HUMAN_S1_RELATIONS
                    if per_rel[r].get("eligible_matched_n") and math.isfinite(per_rel[r][mkey])
                ]
                s2_vals = [
                    per_rel[r][mkey]
                    for r in HUMAN_S2_RELATIONS
                    if per_rel[r].get("eligible_matched_n") and math.isfinite(per_rel[r][mkey])
                ]
                rel_perm[mkey] = exact_permutation_diff_p(
                    s1_vals, s2_vals, seed=("exp1b_relperm", split_mode, cohort_name, mkey, seed)
                )

            # 2. Pooled relation-demeaned 2-token subject bootstrap (replace=True, duplicate-rate matched)
            #    + pooled 2-token fact-level permutation test (2,000 draws; batched Gram eigvalsh!)
            s1_elig = [r for r in HUMAN_S1_RELATIONS if r in za_by_rel and za_by_rel[r].shape[0] >= 4]
            s2_elig = [r for r in HUMAN_S2_RELATIONS if r in za_by_rel and za_by_rel[r].shape[0] >= 4]
            pooled_boot: dict[str, Any] = {"available": False}
            pooled_perm: dict[str, Any] = {"available": False}
            within_rel_subj_boot: dict[str, Any] = {"available": False}

            if s1_elig and s2_elig:
                s1_a_pool = np.concatenate([za_by_rel[r] - za_by_rel[r].mean(axis=0, keepdims=True) for r in s1_elig], axis=0)
                s2_a_pool = np.concatenate([za_by_rel[r] - za_by_rel[r].mean(axis=0, keepdims=True) for r in s2_elig], axis=0)
                s1_b_pool = np.concatenate([zb_by_rel[r] - zb_by_rel[r].mean(axis=0, keepdims=True) for r in s1_elig], axis=0)
                s2_b_pool = np.concatenate([zb_by_rel[r] - zb_by_rel[r].mean(axis=0, keepdims=True) for r in s2_elig], axis=0)

                n1_pool = int(s1_a_pool.shape[0])
                n2_pool = int(s2_a_pool.shape[0])
                m_pool = min(64, n1_pool, n2_pool)
                if m_pool >= 6:
                    # Precompute exact fp64 Gram matrices on linalg_dev for batched O(m_pool^3) eigvalsh
                    Z_A_all = torch.from_numpy(np.concatenate([s1_a_pool, s2_a_pool], axis=0)).to(
                        device=linalg_dev, dtype=torch.float64
                    )
                    Z_B_all = torch.from_numpy(np.concatenate([s1_b_pool, s2_b_pool], axis=0)).to(
                        device=linalg_dev, dtype=torch.float64
                    )
                    G_A_all = Z_A_all @ Z_A_all.T
                    G_B_all = Z_B_all @ Z_B_all.T
                    G_A_s1 = G_A_all[:n1_pool, :n1_pool]
                    G_A_s2 = G_A_all[n1_pool:, n1_pool:]
                    G_B_s1 = G_B_all[:n1_pool, :n1_pool]
                    G_B_s2 = G_B_all[n1_pool:, n1_pool:]

                    metric_keys_1b = ("r_eff_A", "r_eff_B", "r_eff_avg", "e8_A", "e8_B", "e8_avg")

                    # Unbiased matched-m_pool point estimate (20 draws without replacement, batched)
                    rng_pt = np.random.default_rng(sha256_seed("exp1b_pool_pt", split_mode, cohort_name, seed))
                    n_pt_draws = 1 if (n1_pool == m_pool and n2_pool == m_pool) else 20
                    pt_u1 = np.empty((n_pt_draws, m_pool), dtype=np.int64)
                    pt_u2 = np.empty((n_pt_draws, m_pool), dtype=np.int64)
                    for di in range(n_pt_draws):
                        pt_u1[di] = np.arange(n1_pool) if n1_pool == m_pool else rng_pt.choice(n1_pool, size=m_pool, replace=False)
                        pt_u2[di] = np.arange(n2_pool) if n2_pool == m_pool else rng_pt.choice(n2_pool, size=m_pool, replace=False)
                    ra1_pt, ea1_pt = spectral_effective_rank_and_e8_indexed_gram(G_A_s1, pt_u1, device=linalg_dev)
                    ra2_pt, ea2_pt = spectral_effective_rank_and_e8_indexed_gram(G_A_s2, pt_u2, device=linalg_dev)
                    rb1_pt, eb1_pt = spectral_effective_rank_and_e8_indexed_gram(G_B_s1, pt_u1, device=linalg_dev)
                    rb2_pt, eb2_pt = spectral_effective_rank_and_e8_indexed_gram(G_B_s2, pt_u2, device=linalg_dev)
                    pt_unbiased = {
                        "r_eff_A": float(np.mean(ra1_pt - ra2_pt)),
                        "r_eff_B": float(np.mean(rb1_pt - rb2_pt)),
                        "r_eff_avg": float(np.mean(0.5 * ((ra1_pt + rb1_pt) - (ra2_pt + rb2_pt)))),
                        "e8_A": float(np.mean(ea1_pt - ea2_pt)),
                        "e8_B": float(np.mean(eb1_pt - eb2_pt)),
                        "e8_avg": float(np.mean(0.5 * ((ea1_pt + eb1_pt) - (ea2_pt + eb2_pt)))),
                    }

                    # 2a. Pooled bootstrap WITH replacement (`replace=True`), duplicate-rate matched
                    n_bp = int(n_boot_pooled)
                    rng_p = np.random.default_rng(sha256_seed("exp1b_pool_boot_rep", split_mode, cohort_name, seed))
                    boot_i1 = np.empty((n_bp, m_pool), dtype=np.int64)
                    boot_i2 = np.empty((n_bp, m_pool), dtype=np.int64)
                    for bi in range(n_bp):
                        base1 = np.arange(n1_pool) if n1_pool == m_pool else rng_p.choice(n1_pool, size=m_pool, replace=False)
                        base2 = np.arange(n2_pool) if n2_pool == m_pool else rng_p.choice(n2_pool, size=m_pool, replace=False)
                        boot_i1[bi] = base1[rng_p.integers(0, m_pool, size=m_pool)]
                        boot_i2[bi] = base2[rng_p.integers(0, m_pool, size=m_pool)]

                    ra1_b, ea1_b = spectral_effective_rank_and_e8_indexed_gram(G_A_s1, boot_i1, device=linalg_dev)
                    ra2_b, ea2_b = spectral_effective_rank_and_e8_indexed_gram(G_A_s2, boot_i2, device=linalg_dev)
                    rb1_b, eb1_b = spectral_effective_rank_and_e8_indexed_gram(G_B_s1, boot_i1, device=linalg_dev)
                    rb2_b, eb2_b = spectral_effective_rank_and_e8_indexed_gram(G_B_s2, boot_i2, device=linalg_dev)
                    diffs = {
                        "r_eff_A": ra1_b - ra2_b,
                        "r_eff_B": rb1_b - rb2_b,
                        "r_eff_avg": 0.5 * ((ra1_b + rb1_b) - (ra2_b + rb2_b)),
                        "e8_A": ea1_b - ea2_b,
                        "e8_B": eb1_b - eb2_b,
                        "e8_avg": 0.5 * ((ea1_b + eb1_b) - (ea2_b + eb2_b)),
                    }

                    pooled_stats: dict[str, Any] = {
                        "available": True,
                        "replace": True,
                        "duplicate_rate_matched": True,
                        "m_pool_matched": int(m_pool),
                        "n_s1_pool": n1_pool,
                        "n_s2_pool": n2_pool,
                        "n_draws": n_bp,
                    }
                    for mk, arr in diffs.items():
                        lo, hi = np.quantile(arr, [0.025, 0.975])
                        p_le = (int(np.sum(arr <= 0.0)) + 1) / (n_bp + 1)
                        p_ge = (int(np.sum(arr >= 0.0)) + 1) / (n_bp + 1)
                        pooled_stats[mk] = {
                            "point_diff_unbiased_no_replace": pt_unbiased[mk],
                            "mean_diff_s1_minus_s2": float(arr.mean()),
                            "boot_std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                            "ci_low": float(lo),
                            "ci_high": float(hi),
                            "p_two_sided": float(min(1.0, 2.0 * min(p_le, p_ge))),
                        }
                    pooled_boot = pooled_stats

                    # 2b. Pooled 2-token fact-level permutation test (batched Gram eigvalsh!)
                    n_tot_pool = n1_pool + n2_pool
                    n_perm_eff = int(n_perm_pooled)
                    k_eval = 1 if (n1_pool == m_pool and n2_pool == m_pool) else 5
                    rng_perm = np.random.default_rng(sha256_seed("exp1b_pool_perm", split_mode, cohort_name, seed))

                    # Pre-draw indices in exact RNG order: first obs (k_eval), then n_perm_eff * k_eval
                    n_perm_rows = (1 + n_perm_eff) * k_eval
                    perm_u1 = np.empty((n_perm_rows, m_pool), dtype=np.int64)
                    perm_u2 = np.empty((n_perm_rows, m_pool), dtype=np.int64)

                    g1_obs = np.arange(n1_pool, dtype=np.int64)
                    g2_obs = np.arange(n1_pool, n_tot_pool, dtype=np.int64)
                    row_ptr = 0
                    for _ in range(k_eval):
                        perm_u1[row_ptr] = g1_obs if n1_pool == m_pool else rng_perm.choice(g1_obs, size=m_pool, replace=False)
                        perm_u2[row_ptr] = g2_obs if n2_pool == m_pool else rng_perm.choice(g2_obs, size=m_pool, replace=False)
                        row_ptr += 1

                    for _ in range(n_perm_eff):
                        perm = rng_perm.permutation(n_tot_pool)
                        g1_p = perm[:n1_pool]
                        g2_p = perm[n1_pool:]
                        for _ in range(k_eval):
                            perm_u1[row_ptr] = g1_p if n1_pool == m_pool else rng_perm.choice(g1_p, size=m_pool, replace=False)
                            perm_u2[row_ptr] = g2_p if n2_pool == m_pool else rng_perm.choice(g2_p, size=m_pool, replace=False)
                            row_ptr += 1

                    ra1_pm, ea1_pm = spectral_effective_rank_and_e8_indexed_gram(G_A_all, perm_u1, device=linalg_dev)
                    ra2_pm, ea2_pm = spectral_effective_rank_and_e8_indexed_gram(G_A_all, perm_u2, device=linalg_dev)
                    rb1_pm, eb1_pm = spectral_effective_rank_and_e8_indexed_gram(G_B_all, perm_u1, device=linalg_dev)
                    rb2_pm, eb2_pm = spectral_effective_rank_and_e8_indexed_gram(G_B_all, perm_u2, device=linalg_dev)

                    perm_all_diffs = {
                        "r_eff_A": (ra1_pm - ra2_pm).reshape(1 + n_perm_eff, k_eval).mean(axis=1),
                        "r_eff_B": (rb1_pm - rb2_pm).reshape(1 + n_perm_eff, k_eval).mean(axis=1),
                        "r_eff_avg": (0.5 * ((ra1_pm + rb1_pm) - (ra2_pm + rb2_pm))).reshape(1 + n_perm_eff, k_eval).mean(axis=1),
                        "e8_A": (ea1_pm - ea2_pm).reshape(1 + n_perm_eff, k_eval).mean(axis=1),
                        "e8_B": (eb1_pm - eb2_pm).reshape(1 + n_perm_eff, k_eval).mean(axis=1),
                        "e8_avg": (0.5 * ((ea1_pm + eb1_pm) - (ea2_pm + eb2_pm))).reshape(1 + n_perm_eff, k_eval).mean(axis=1),
                    }

                    perm_stats: dict[str, Any] = {
                        "available": True,
                        "n_perm": n_perm_eff,
                        "k_sub_per_perm": int(k_eval),
                        "m_pool_matched": int(m_pool),
                        "n_s1_pool": n1_pool,
                        "n_s2_pool": n2_pool,
                    }
                    for mk in metric_keys_1b:
                        obs_v = float(perm_all_diffs[mk][0])
                        null_arr = perm_all_diffs[mk][1:]
                        extreme = int(np.sum(np.abs(null_arr) >= abs(obs_v) - 1e-12))
                        p_val = float((extreme + 1) / (n_perm_eff + 1))
                        perm_stats[mk] = {
                            "obs_diff_s1_minus_s2": obs_v,
                            "null_mean": float(null_arr.mean()),
                            "null_std": float(null_arr.std(ddof=1)) if null_arr.size > 1 else 0.0,
                            "p_value": p_val,
                        }
                    pooled_perm = perm_stats

                # 3. Within-relation subject bootstrap at fixed n_sub (batched Gram eigvalsh!)
                s1_m = [r for r in s1_elig if za_by_rel[r].shape[0] >= n_sub]
                s2_m = [r for r in s2_elig if za_by_rel[r].shape[0] >= n_sub]
                if s1_m and s2_m:
                    n_bw = min(200, int(n_boot_pooled))
                    rng_w = np.random.default_rng(sha256_seed("exp1b_within", split_mode, cohort_name, seed))
                    # Pre-draw indices in exact RNG order (for bi -> s1_m -> s2_m)
                    w_idx_by_rel: dict[str, np.ndarray] = {
                        r: np.empty((n_bw, n_sub), dtype=np.int64) for r in (s1_m + s2_m)
                    }
                    for bi in range(n_bw):
                        for r in s1_m:
                            w_idx_by_rel[r][bi] = rng_w.integers(0, za_by_rel[r].shape[0], size=n_sub)
                        for r in s2_m:
                            w_idx_by_rel[r][bi] = rng_w.integers(0, za_by_rel[r].shape[0], size=n_sub)

                    def _batched_grp_mean(rlist: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                        ra_sum = np.zeros(n_bw, dtype=np.float64)
                        rb_sum = np.zeros(n_bw, dtype=np.float64)
                        ea_sum = np.zeros(n_bw, dtype=np.float64)
                        eb_sum = np.zeros(n_bw, dtype=np.float64)
                        for r in rlist:
                            ra_r, ea_r = spectral_effective_rank_and_e8_indexed_gram(
                                ga_by_rel[r], w_idx_by_rel[r], double_center=True, device=linalg_dev
                            )
                            rb_r, eb_r = spectral_effective_rank_and_e8_indexed_gram(
                                gb_by_rel[r], w_idx_by_rel[r], double_center=True, device=linalg_dev
                            )
                            ra_sum += ra_r
                            rb_sum += rb_r
                            ea_sum += ea_r
                            eb_sum += eb_r
                        inv_n = 1.0 / float(len(rlist))
                        return ra_sum * inv_n, rb_sum * inv_n, ea_sum * inv_n, eb_sum * inv_n

                    ra1_w, rb1_w, ea1_w, eb1_w = _batched_grp_mean(s1_m)
                    ra2_w, rb2_w, ea2_w, eb2_w = _batched_grp_mean(s2_m)
                    w_diffs = {
                        "r_eff_A": ra1_w - ra2_w,
                        "r_eff_B": rb1_w - rb2_w,
                        "r_eff_avg": 0.5 * ((ra1_w + rb1_w) - (ra2_w + rb2_w)),
                        "e8_A": ea1_w - ea2_w,
                        "e8_B": eb1_w - eb2_w,
                        "e8_avg": 0.5 * ((ea1_w + eb1_w) - (ea2_w + eb2_w)),
                    }

                    w_stats: dict[str, Any] = {
                        "available": True,
                        "n_sub": int(n_sub),
                        "n_s1_rels": len(s1_m),
                        "n_s2_rels": len(s2_m),
                        "n_boot": n_bw,
                    }
                    for mk, arr in w_diffs.items():
                        lo, hi = np.quantile(arr, [0.025, 0.975])
                        p_le = (int(np.sum(arr <= 0.0)) + 1) / (n_bw + 1)
                        p_ge = (int(np.sum(arr >= 0.0)) + 1) / (n_bw + 1)
                        w_stats[mk] = {
                            "mean_diff_s1_minus_s2": float(arr.mean()),
                            "ci_low": float(lo),
                            "ci_high": float(hi),
                            "p_two_sided": float(min(1.0, 2.0 * min(p_le, p_ge))),
                        }
                    within_rel_subj_boot = w_stats

            cohort_out[cohort_name] = {
                "available": True,
                "n_sub_matched": int(n_sub),
                "n_draws": int(n_draws),
                "counts_by_relation": counts_by_rel,
                "per_relation": per_rel,
                "exact_permutation_relation_level": rel_perm,
                "pooled_fact_level_permutation": pooled_perm,
                "pooled_rel_demeaned_subject_bootstrap": pooled_boot,
                "within_relation_subject_bootstrap": within_rel_subj_boot,
            }
        results_by_split[split_mode] = cohort_out

    return {
        "human_s1_relations": list(HUMAN_S1_RELATIONS),
        "human_s2_relations": list(HUMAN_S2_RELATIONS),
        "splits": results_by_split,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# EXP-2 Part A: Frame Geometry + Split-Half + Top-PC + Principal Angles + Planted Twin
# ---------------------------------------------------------------------------


def _norm_trace(R1: torch.Tensor, R2: torch.Tensor) -> float:
    """Normalized trace tr(R1^T R2) / min(d_A, d_B) in fp64 (equals tr/d_B when d_B <= d_A)."""
    r1 = R1.detach().to(torch.float64)
    r2 = R2.detach().to(torch.float64)
    d_min = min(int(r1.shape[0]), int(r1.shape[1]))
    return float((r1 * r2).sum().item() / float(max(1, d_min)))


def _batch_cosine_fp64(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> np.ndarray:
    p = pred.to(torch.float64)
    t = target.to(torch.float64)
    num = (p * t).sum(dim=-1)
    den = (torch.linalg.norm(p, dim=-1) * torch.linalg.norm(t, dim=-1)).clamp_min(eps)
    return (num / den).cpu().numpy()


def _agg_vec(arr: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def _principal_angles_fp64(U: torch.Tensor, V: torch.Tensor) -> tuple[dict[str, float], np.ndarray]:
    """Compute exact fp64 principal-angle cosines between orthonormal column bases U [d, k], V [d, k]."""
    sigmas = torch.linalg.svdvals(U.to(torch.float64).T @ V.to(torch.float64)).clamp(0.0, 1.0).cpu().numpy()
    return (
        {
            "k": int(sigmas.size),
            "mean_cos": float(sigmas.mean()),
            "mean_cos2_overlap": float((sigmas * sigmas).mean()),
            "median_cos": float(np.median(sigmas)),
            "max_cos": float(sigmas.max()),
            "min_cos": float(sigmas.min()),
            "frac_gt_0p5": float((sigmas > 0.5).mean()),
        },
        sigmas.astype(np.float32),
    )


def compute_frame_geometry(
    X_mid_A_fit: torch.Tensor,
    X_mid_B_fit: torch.Tensor,
    D_mlp_A_fit: torch.Tensor,
    D_mlp_B_fit: torch.Tensor,
    X_mid_A_test: torch.Tensor,
    X_mid_B_test: torch.Tensor,
    D_mlp_A_test: torch.Tensor,
    D_mlp_B_test: torch.Tensor,
    *,
    seed: int = 0,
    compute_extended: bool = True,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Fit R_mid, R_out, R_delta, R_joint, R_rand in fp64 (on CUDA when available) and compute frame geometry."""
    t0 = time.perf_counter()
    linalg_dev = resolve_linalg_device(device)
    H_out_A_fit = (X_mid_A_fit.to(torch.float64) + D_mlp_A_fit.to(torch.float64)).float()
    H_out_B_fit = (X_mid_B_fit.to(torch.float64) + D_mlp_B_fit.to(torch.float64)).float()
    H_out_A_test = (X_mid_A_test.to(torch.float64) + D_mlp_A_test.to(torch.float64)).float()
    H_out_B_test = (X_mid_B_test.to(torch.float64) + D_mlp_B_test.to(torch.float64)).float()

    pm_mid = fit_procrustes(X_mid_A_fit, X_mid_B_fit, device=linalg_dev, truncate_to_sample_rank=False).to("cpu")
    pm_out = fit_procrustes(H_out_A_fit, H_out_B_fit, device=linalg_dev, truncate_to_sample_rank=False).to("cpu")
    pm_delta = fit_procrustes(D_mlp_A_fit, D_mlp_B_fit, device=linalg_dev, truncate_to_sample_rank=False).to("cpu")
    joint_res = fit_joint_procrustes(
        X_mid_A_fit, X_mid_B_fit, D_mlp_A_fit, D_mlp_B_fit, device=linalg_dev, truncate_to_sample_rank=False
    )
    pm_rand = make_random_orth_map(
        pm_mid, seed=("exp2_rand_orth", seed), Z_A=X_mid_A_fit, Z_B=X_mid_B_fit
    )
    pm_shuf = fit_shuffled_procrustes(X_mid_A_fit, X_mid_B_fit, seed=("exp2_shuf", seed), device=linalg_dev).to("cpu")

    map_names = ("R_mid", "R_out", "R_delta", "R_joint", "R_rand")
    R_dict = {
        "R_mid": pm_mid.R.detach().to(torch.float64).cpu(),
        "R_out": pm_out.R.detach().to(torch.float64).cpu(),
        "R_delta": pm_delta.R.detach().to(torch.float64).cpu(),
        "R_joint": joint_res["R"].detach().to(torch.float64).cpu(),
        "R_rand": pm_rand.R.detach().to(torch.float64).cpu(),
    }

    # 1. Pairwise normalized traces
    n_m = len(map_names)
    trace_mat = np.empty((n_m, n_m), dtype=np.float64)
    pairwise_traces: dict[str, dict[str, float]] = {}
    for i, mi in enumerate(map_names):
        pairwise_traces[mi] = {}
        for j, mj in enumerate(map_names):
            tr_val = _norm_trace(R_dict[mi], R_dict[mj])
            trace_mat[i, j] = tr_val
            pairwise_traces[mi][mj] = tr_val

    # 2. Held-out POOL_TEST raw & centered cosines on h_mid, d_mlp, h_out
    xm_a_f64 = X_mid_A_fit.to(torch.float64)
    xm_b_f64 = X_mid_B_fit.to(torch.float64)
    dm_a_f64 = D_mlp_A_fit.to(torch.float64)
    dm_b_f64 = D_mlp_B_fit.to(torch.float64)
    ho_a_f64 = H_out_A_fit.to(torch.float64)
    ho_b_f64 = H_out_B_fit.to(torch.float64)

    mu_a_mid = xm_a_f64.mean(dim=0)
    mu_b_mid = xm_b_f64.mean(dim=0)
    mu_a_del = dm_a_f64.mean(dim=0)
    mu_b_del = dm_b_f64.mean(dim=0)
    mu_a_out = ho_a_f64.mean(dim=0)
    mu_b_out = ho_b_f64.mean(dim=0)

    xm_a_fc = xm_a_f64 - mu_a_mid
    xm_b_fc = xm_b_f64 - mu_b_mid
    dm_a_fc = dm_a_f64 - mu_a_del
    dm_b_fc = dm_b_f64 - mu_b_del
    ho_a_fc = ho_a_f64 - mu_a_out
    ho_b_fc = ho_b_f64 - mu_b_out

    nx_b_fit = float(torch.linalg.norm(xm_b_fc).clamp_min(1e-12).item())
    nd_b_fit = float(torch.linalg.norm(dm_b_fc).clamp_min(1e-12).item())
    no_b_fit = float(torch.linalg.norm(ho_b_fc).clamp_min(1e-12).item())

    xm_a_t = X_mid_A_test.to(torch.float64)
    xm_b_t = X_mid_B_test.to(torch.float64)
    dm_a_t = D_mlp_A_test.to(torch.float64)
    dm_b_t = D_mlp_B_test.to(torch.float64)
    ho_a_t = H_out_A_test.to(torch.float64)
    ho_b_t = H_out_B_test.to(torch.float64)

    xm_a_tc = xm_a_t - mu_a_mid
    xm_b_tc = xm_b_t - mu_b_mid
    dm_a_tc = dm_a_t - mu_a_del
    dm_b_tc = dm_b_t - mu_b_del
    ho_a_tc = ho_a_t - mu_a_out
    ho_b_tc = ho_b_t - mu_b_out

    heldout_cos: dict[str, Any] = {}
    per_fact_cos: dict[str, np.ndarray] = {}

    for mname in map_names:
        R64 = R_dict[mname]
        s_mid = nx_b_fit / float(torch.linalg.norm(xm_a_fc @ R64.T).clamp_min(1e-12).item())
        s_del = nd_b_fit / float(torch.linalg.norm(dm_a_fc @ R64.T).clamp_min(1e-12).item())
        s_out = no_b_fit / float(torch.linalg.norm(ho_a_fc @ R64.T).clamp_min(1e-12).item())

        pred_mid_c = s_mid * (xm_a_tc @ R64.T)
        pred_del_c = s_del * (dm_a_tc @ R64.T)
        pred_out_c = s_out * (ho_a_tc @ R64.T)

        k_mid = _batch_cosine_fp64(pred_mid_c, xm_b_tc)
        r_mid = _batch_cosine_fp64(mu_b_mid + pred_mid_c, xm_b_t)
        rho_c = _batch_cosine_fp64(pred_del_c, dm_b_tc)
        r_del = _batch_cosine_fp64(mu_b_del + pred_del_c, dm_b_t)
        c_out = _batch_cosine_fp64(pred_out_c, ho_b_tc)
        r_out = _batch_cosine_fp64(mu_b_out + pred_out_c, ho_b_t)

        heldout_cos[mname] = {
            "kappa_mid_centered": _agg_vec(k_mid),
            "raw_cos_mid": _agg_vec(r_mid),
            "rho_cent_delta": _agg_vec(rho_c),
            "raw_cos_delta": _agg_vec(r_del),
            "centered_cos_hout": _agg_vec(c_out),
            "raw_cos_hout": _agg_vec(r_out),
            "s_push_mid": float(s_mid),
            "s_push_delta": float(s_del),
            "s_push_hout": float(s_out),
        }
        per_fact_cos[f"test_{mname}_kappa_mid"] = k_mid.astype(np.float32)
        per_fact_cos[f"test_{mname}_raw_mid"] = r_mid.astype(np.float32)
        per_fact_cos[f"test_{mname}_rho_cent"] = rho_c.astype(np.float32)
        per_fact_cos[f"test_{mname}_raw_delta"] = r_del.astype(np.float32)
        per_fact_cos[f"test_{mname}_cent_hout"] = c_out.astype(np.float32)
        per_fact_cos[f"test_{mname}_raw_hout"] = r_out.astype(np.float32)

    # Constant mean-shift baseline `const_mu_B_d` (and mid/out)
    const_del_raw = _batch_cosine_fp64(mu_b_del.unsqueeze(0).expand_as(dm_b_t), dm_b_t)
    const_mid_raw = _batch_cosine_fp64(mu_b_mid.unsqueeze(0).expand_as(xm_b_t), xm_b_t)
    const_out_raw = _batch_cosine_fp64(mu_b_out.unsqueeze(0).expand_as(ho_b_t), ho_b_t)
    alpha2_delta_B = float(
        (mu_b_del.pow(2).sum() / dm_b_t.pow(2).sum(dim=-1).mean().clamp_min(1e-30)).item()
    )
    heldout_cos["const_mu_B_d"] = {
        "raw_cos_delta": _agg_vec(const_del_raw),
        "raw_cos_mid": _agg_vec(const_mid_raw),
        "raw_cos_hout": _agg_vec(const_out_raw),
        "alpha2_mean_energy_frac_delta_B": alpha2_delta_B,
    }
    per_fact_cos["test_const_mu_B_d_raw_delta"] = const_del_raw.astype(np.float32)

    split_half_res: dict[str, Any] = {}
    top_pc_res: dict[str, Any] = {}
    principal_angles_res: dict[str, Any] = {}

    if compute_extended:
        # Compute POOL_FIT SVDs once on linalg_dev (CUDA when available -> ~100x faster!)
        _, _, vh_mid_A = torch.linalg.svd(xm_a_fc.to(linalg_dev), full_matrices=False)
        _, _, vh_del_A = torch.linalg.svd(dm_a_fc.to(linalg_dev), full_matrices=False)
        _, _, vh_mid_B = torch.linalg.svd(xm_b_fc.to(linalg_dev), full_matrices=False)
        _, _, vh_del_B = torch.linalg.svd(dm_b_fc.to(linalg_dev), full_matrices=False)
        vh_mid_A = vh_mid_A.cpu()
        vh_del_A = vh_del_A.cpu()
        vh_mid_B = vh_mid_B.cpu()
        vh_del_B = vh_del_B.cpu()
        max_rank = min(int(vh_mid_A.shape[0]), int(vh_del_A.shape[0]), int(vh_mid_B.shape[0]), int(vh_del_B.shape[0]))

        # 3. Split-half reliability (disjoint interleaved halves H1, H2 of N_fit // 2 each):
        #    (a) truncate_to_sample_rank=True (eliminates random SVD nullspace noise when N_fit//2 < d_min),
        #        including BOTH full-half R_joint (2 * N_fit//2 stacked rows) AND rank-matched R_joint
        #        (N_fit//4 rows per block -> 2 * N_fit//4 = N_fit//2 stacked rows, matching R_mid/R_delta rank!).
        #    (b) Top-PC restricted split-half overlaps on POOL_FIT top-k PCs (k in {256, 512, 1024}).
        #    (c) Untruncated legacy diagnostic logging exact nullspace dimension count.
        n_fit = int(X_mid_A_fit.shape[0])
        h1_idx = torch.arange(0, n_fit - (n_fit % 2), 2, dtype=torch.long)
        h2_idx = torch.arange(1, n_fit - (n_fit % 2), 2, dtype=torch.long)
        # Disjoint relation-stratified quarter slices (N_fit // 4 rows -> stacked [mid; delta] has N_fit // 2 rows!)
        h1_q_idx = h1_idx[0::2]
        h2_q_idx = h2_idx[0::2]
        n_half = int(h1_idx.numel())
        n_quarter = int(h1_q_idx.numel())
        d_min = min(int(X_mid_A_fit.shape[1]), int(X_mid_B_fit.shape[1]))

        def _fit_half(idx: torch.Tensor, q_idx: torch.Tensor, *, truncate: bool) -> dict[str, torch.Tensor]:
            m_mid = fit_procrustes(X_mid_A_fit[idx], X_mid_B_fit[idx], device=linalg_dev, truncate_to_sample_rank=truncate)
            m_out = fit_procrustes(H_out_A_fit[idx], H_out_B_fit[idx], device=linalg_dev, truncate_to_sample_rank=truncate)
            m_del = fit_procrustes(D_mlp_A_fit[idx], D_mlp_B_fit[idx], device=linalg_dev, truncate_to_sample_rank=truncate)
            m_jnt_full = fit_joint_procrustes(
                X_mid_A_fit[idx], X_mid_B_fit[idx], D_mlp_A_fit[idx], D_mlp_B_fit[idx],
                device=linalg_dev,
                truncate_to_sample_rank=truncate,
            )
            m_jnt_rm = fit_joint_procrustes(
                X_mid_A_fit[q_idx], X_mid_B_fit[q_idx], D_mlp_A_fit[q_idx], D_mlp_B_fit[q_idx],
                device=linalg_dev,
                truncate_to_sample_rank=truncate,
            )
            return {
                "R_mid": m_mid.R.detach().to(torch.float64).cpu(),
                "R_out": m_out.R.detach().to(torch.float64).cpu(),
                "R_delta": m_del.R.detach().to(torch.float64).cpu(),
                "R_joint": m_jnt_full["R"].detach().to(torch.float64).cpu(),
                "R_joint_rank_matched": m_jnt_rm["R"].detach().to(torch.float64).cpu(),
            }

        sh_names = ("R_mid", "R_out", "R_delta", "R_joint", "R_joint_rank_matched")

        def _frob_cos(R1: torch.Tensor, R2: torch.Tensor) -> float:
            n1 = float(torch.linalg.norm(R1).item())
            n2 = float(torch.linalg.norm(R2).item())
            if n1 <= 1e-12 or n2 <= 1e-12:
                return 0.0
            return float((R1 * R2).sum().item() / (n1 * n2))

        def _summarize_sh_pair(H1_d: Mapping[str, torch.Tensor], H2_d: Mapping[str, torch.Tensor]) -> tuple[dict[str, Any], np.ndarray]:
            mat_cos = np.empty((len(sh_names), len(sh_names)), dtype=np.float64)
            cross_cos: dict[str, dict[str, float]] = {}
            cross_dmin: dict[str, dict[str, float]] = {}
            for i, n1 in enumerate(sh_names):
                cross_cos[n1] = {}
                cross_dmin[n1] = {}
                for j, n2 in enumerate(sh_names):
                    vc = _frob_cos(H1_d[n1], H2_d[n2])
                    vd = _norm_trace(H1_d[n1], H2_d[n2])
                    mat_cos[i, j] = vc
                    cross_cos[n1][n2] = vc
                    cross_dmin[n1][n2] = vd
            rel_m = cross_cos["R_mid"]["R_mid"]
            rel_d = cross_cos["R_delta"]["R_delta"]
            cross_md = 0.5 * (cross_cos["R_mid"]["R_delta"] + cross_cos["R_delta"]["R_mid"])
            disatten_md = float(cross_md / math.sqrt(rel_m * rel_d)) if (rel_m > 1e-12 and rel_d > 1e-12) else None
            return {
                "same_quantity_frob_cos": {nm: cross_cos[nm][nm] for nm in sh_names},
                "same_quantity_over_d_min": {nm: cross_dmin[nm][nm] for nm in sh_names},
                "cross_quantity_frob_cos": cross_cos,
                "cross_quantity_over_d_min": cross_dmin,
                "mid_vs_delta_mean_cross_frob_cos": cross_md,
                "mid_vs_delta_disattenuated_corr": disatten_md,
            }, mat_cos

        H1_trunc = _fit_half(h1_idx, h1_q_idx, truncate=True)
        H2_trunc = _fit_half(h2_idx, h2_q_idx, truncate=True)
        sh_trunc_summary, sh_trunc_mat = _summarize_sh_pair(H1_trunc, H2_trunc)

        H1_untr = _fit_half(h1_idx, h1_q_idx, truncate=False)
        H2_untr = _fit_half(h2_idx, h2_q_idx, truncate=False)
        sh_untr_summary, sh_untr_mat = _summarize_sh_pair(H1_untr, H2_untr)

        # Split-half traces restricted to top-k PCs of POOL_FIT (k in {256, 512, 1024})
        sh_k_cands = [k for k in (256, 512, 1024) if k <= max_rank]
        if not sh_k_cands:
            sh_k_cands = sorted({max(2, min(max_rank, int(round(max_rank * f)))) for f in (0.25, 0.5, 0.75)})

        sh_top_pc: dict[str, Any] = {}
        for k_pc in sh_k_cands:
            U_m = vh_mid_A[:k_pc, :].T  # [d_A, k_pc]
            U_d = vh_del_A[:k_pc, :].T  # [d_A, k_pc]

            def _sh_pc_block(U: torch.Tensor) -> dict[str, Any]:
                same_q = {
                    nm: float(((H1_trunc[nm] @ U) * (H2_trunc[nm] @ U)).sum().item() / float(k_pc))
                    for nm in sh_names
                }
                c12 = float(((H1_trunc["R_mid"] @ U) * (H2_trunc["R_delta"] @ U)).sum().item() / float(k_pc))
                c21 = float(((H1_trunc["R_delta"] @ U) * (H2_trunc["R_mid"] @ U)).sum().item() / float(k_pc))
                c_md = 0.5 * (c12 + c21)
                rm, rd = same_q["R_mid"], same_q["R_delta"]
                dis = float(c_md / math.sqrt(rm * rd)) if (rm > 1e-12 and rd > 1e-12) else None
                return {
                    "same_quantity": same_q,
                    "R_mid_H1_vs_R_delta_H2": c12,
                    "R_delta_H1_vs_R_mid_H2": c21,
                    "mid_vs_delta_mean_cross": c_md,
                    "mid_vs_delta_disattenuated_corr": dis,
                }

            sh_top_pc[str(k_pc)] = {
                "on_h_mid_A_top_k": _sh_pc_block(U_m),
                "on_d_mlp_A_top_k": _sh_pc_block(U_d),
            }

        split_half_res = {
            "n_half": n_half,
            "n_quarter_for_rank_matched_joint": n_quarter,
            "d_min": d_min,
            "half_eff_rank_mid_delta": min(d_min, n_half - 1),
            "half_eff_rank_joint_full": min(d_min, 2 * n_half - 1),
            "half_eff_rank_joint_rank_matched": min(d_min, 2 * n_quarter - 1),
            "n_untruncated_nullspace_dims": max(0, d_min - (n_half - 1)),
            "truncated_rank_clean": sh_trunc_summary,
            "top_pc_restricted": sh_top_pc,
            "untruncated_legacy_diag": sh_untr_summary,
            # Convenience top-level aliases pointing to clean truncated Frobenius cosine reliability
            "same_quantity": sh_trunc_summary["same_quantity_frob_cos"],
            "mid_vs_delta_mean_cross_trace": sh_trunc_summary["mid_vs_delta_mean_cross_frob_cos"],
            "mid_vs_delta_disattenuated_corr": sh_trunc_summary["mid_vs_delta_disattenuated_corr"],
        }
        per_fact_cos["split_half_trunc_trace_matrix"] = sh_trunc_mat.astype(np.float32)
        per_fact_cos["split_half_untrunc_trace_matrix"] = sh_untr_mat.astype(np.float32)

        # 4. Top-PC restricted full-fit traces & principal angles
        k_candidates = [k for k in (128, 256, 512, 1024) if k <= max_rank]
        if not k_candidates:
            # Tiny synthetic fallback so top-PC path is still tested thoroughly
            k_candidates = sorted({max(2, min(max_rank, int(round(max_rank * f)))) for f in (0.2, 0.4, 0.6, 0.8)})

        for k_pc in k_candidates:
            U_mid_A = vh_mid_A[:k_pc, :].T  # [d_A, k_pc]
            U_del_A = vh_del_A[:k_pc, :].T  # [d_A, k_pc]

            def _sub_overlap(R1: torch.Tensor, R2: torch.Tensor, U: torch.Tensor) -> dict[str, float]:
                A1 = R1 @ U  # [d_B, k_pc]
                A2 = R2 @ U
                tr_ov = float((A1 * A2).sum().item() / float(k_pc))
                sv = torch.linalg.svdvals(A1.T @ A2).clamp(0.0, 1.0)
                return {
                    "norm_trace_overlap": tr_ov,
                    "mean_sv": float(sv.mean().item()),
                    "frob_overlap": float(torch.linalg.norm(A1.T @ A2).item() / math.sqrt(float(k_pc))),
                }

            top_pc_res[str(k_pc)] = {
                "on_h_mid_A_top_k": {
                    "R_mid_vs_R_delta": _sub_overlap(R_dict["R_mid"], R_dict["R_delta"], U_mid_A),
                    "R_mid_vs_R_joint": _sub_overlap(R_dict["R_mid"], R_dict["R_joint"], U_mid_A),
                    "R_delta_vs_R_joint": _sub_overlap(R_dict["R_delta"], R_dict["R_joint"], U_mid_A),
                    "R_mid_vs_R_out": _sub_overlap(R_dict["R_mid"], R_dict["R_out"], U_mid_A),
                },
                "on_d_mlp_A_top_k": {
                    "R_mid_vs_R_delta": _sub_overlap(R_dict["R_mid"], R_dict["R_delta"], U_del_A),
                    "R_mid_vs_R_joint": _sub_overlap(R_dict["R_mid"], R_dict["R_joint"], U_del_A),
                    "R_delta_vs_R_joint": _sub_overlap(R_dict["R_delta"], R_dict["R_joint"], U_del_A),
                    "R_delta_vs_R_out": _sub_overlap(R_dict["R_delta"], R_dict["R_out"], U_del_A),
                },
            }

        k_pa = 128 if max_rank >= 128 else max(4, max_rank // 2)
        V_mid_B = vh_mid_B[:k_pa, :].T
        V_del_B = vh_del_B[:k_pa, :].T
        V_mid_A = vh_mid_A[:k_pa, :].T
        V_del_A = vh_del_A[:k_pa, :].T

        pa_B, sv_B = _principal_angles_fp64(V_mid_B, V_del_B)
        pa_A, sv_A = _principal_angles_fp64(V_mid_A, V_del_A)

        def _orth_col_basis(mat: torch.Tensor) -> torch.Tensor:
            q, _ = torch.linalg.qr(mat.to(torch.float64), mode="reduced")
            return q

        pa_rmid_midA_vs_midB, sv_rm_mm = _principal_angles_fp64(_orth_col_basis(R_dict["R_mid"] @ V_mid_A), V_mid_B)
        pa_rdel_delA_vs_delB, sv_rd_dd = _principal_angles_fp64(_orth_col_basis(R_dict["R_delta"] @ V_del_A), V_del_B)
        pa_rmid_delA_vs_delB, sv_rm_dd = _principal_angles_fp64(_orth_col_basis(R_dict["R_mid"] @ V_del_A), V_del_B)
        pa_rjnt_midA_vs_midB, _ = _principal_angles_fp64(_orth_col_basis(R_dict["R_joint"] @ V_mid_A), V_mid_B)
        pa_rjnt_delA_vs_delB, _ = _principal_angles_fp64(_orth_col_basis(R_dict["R_joint"] @ V_del_A), V_del_B)

        principal_angles_res = {
            "k_subspace": int(k_pa),
            "h_mid_B_vs_d_mlp_B": pa_B,
            "h_mid_A_vs_d_mlp_A": pa_A,
            "R_mid_midA_vs_midB": pa_rmid_midA_vs_midB,
            "R_delta_delA_vs_delB": pa_rdel_delA_vs_delB,
            "R_mid_delA_vs_delB": pa_rmid_delA_vs_delB,
            "R_joint_midA_vs_midB": pa_rjnt_midA_vs_midB,
            "R_joint_delA_vs_delB": pa_rjnt_delA_vs_delB,
        }
        per_fact_cos["pa_sv_h_mid_B_vs_d_mlp_B"] = sv_B
        per_fact_cos["pa_sv_h_mid_A_vs_d_mlp_A"] = sv_A
        per_fact_cos["pa_sv_R_mid_midA_vs_midB"] = sv_rm_mm
        per_fact_cos["pa_sv_R_delta_delA_vs_delB"] = sv_rd_dd
        per_fact_cos["pa_sv_R_mid_delA_vs_delB"] = sv_rm_dd

    per_fact_cos["pairwise_trace_matrix"] = trace_mat.astype(np.float32)

    return {
        "maps": {
            "R_mid": pm_mid,
            "R_out": pm_out,
            "R_delta": pm_delta,
            "R_joint_mid": joint_res["map_mid_view"],
            "R_joint_delta": joint_res["map_delta_view"],
            "R_rand": pm_rand,
            "R_shuf": pm_shuf,
        },
        "summary": {
            "n_fit": int(X_mid_A_fit.shape[0]),
            "n_test": int(X_mid_A_test.shape[0]),
            "d_A": int(X_mid_A_fit.shape[1]),
            "d_B": int(X_mid_B_fit.shape[1]),
            "map_scales": {
                "R_mid": {"s_pk": pm_mid.s_pk, "s_pull": pm_mid.s_pull, "s_push": pm_mid.s_push, "rank": pm_mid.rank},
                "R_out": {"s_pk": pm_out.s_pk, "s_pull": pm_out.s_pull, "s_push": pm_out.s_push, "rank": pm_out.rank},
                "R_delta": {"s_pk": pm_delta.s_pk, "s_pull": pm_delta.s_pull, "s_push": pm_delta.s_push, "rank": pm_delta.rank},
                "R_joint": {
                    "s_pull_mid": float(joint_res["s_pull_mid"]),
                    "s_push_mid": float(joint_res["s_push_mid"]),
                    "s_pull_delta": float(joint_res["s_pull_delta"]),
                    "s_push_delta": float(joint_res["s_push_delta"]),
                },
            },
            "pairwise_normalized_traces": pairwise_traces,
            "split_half_reliability": split_half_res,
            "top_pc_restricted_traces": top_pc_res,
            "principal_angles": principal_angles_res,
            "heldout_test_cosines": heldout_cos,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        },
        "npz": per_fact_cos,
    }


def run_planted_twin_positive_controls(
    X_mid_A_fit: torch.Tensor,
    X_mid_B_fit: torch.Tensor,
    D_mlp_A_fit: torch.Tensor,
    D_mlp_B_fit: torch.Tensor,
    X_mid_A_test: torch.Tensor,
    X_mid_B_test: torch.Tensor,
    D_mlp_A_test: torch.Tensor,
    D_mlp_B_test: torch.Tensor,
    *,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Run exact planted-twin positive controls via `sample_haar_orthogonal` + `compute_frame_geometry`.

    Tests BOTH:
      1. Square `d_A -> d_A` Haar twin directly on Donor A's `(X_mid_A, D_mlp_A)`.
      2. Dimension-matched `d_A -> d_B` Haar twin:
         - when d_B >= d_A: `X_twin = X_A @ Q^T`, `D_twin = D_A @ Q^T`
         - when d_B < d_A: exact lossless embedding `X_A_syn = X_B @ Q`, `X_B_syn = X_B`
           (prevents anisotropic ker(Q) leakage when projecting d_A -> d_B < d_A).
    Asserts all pairwise normalized traces across {R_mid, R_out, R_delta, R_joint} >= 0.999 AND
    all held-out centered cosines (kappa_mid, rho_cent) >= 0.999!
    """
    linalg_dev = resolve_linalg_device(device)
    d_A = int(X_mid_A_fit.shape[1])
    d_B = int(X_mid_B_fit.shape[1])

    def _refine_haar_fp64(q_fp32: torch.Tensor) -> torch.Tensor:
        u, _, vh = torch.linalg.svd(q_fp32.to(device=linalg_dev, dtype=torch.float64), full_matrices=False)
        return (u @ vh).cpu()

    def _check_twin(label: str, geom_summary: dict[str, Any]) -> dict[str, Any]:
        tr = geom_summary["pairwise_normalized_traces"]
        hc = geom_summary["heldout_test_cosines"]
        keys = ("R_mid", "R_out", "R_delta", "R_joint")
        min_trace = min(tr[a][b] for a in keys for b in keys)
        min_kappa = min(hc[a]["kappa_mid_centered"]["mean"] for a in keys)
        min_rho = min(hc[a]["rho_cent_delta"]["mean"] for a in keys)
        if min_trace < 0.999:
            raise AssertionError(f"Planted-twin control '{label}' trace check failed: min_trace={min_trace:.6f} < 0.999")
        if min_kappa < 0.999 or min_rho < 0.999:
            raise AssertionError(
                f"Planted-twin control '{label}' centered cosine check failed: "
                f"min_kappa_mid={min_kappa:.6f}, min_rho_cent={min_rho:.6f} < 0.999"
            )
        return {
            "label": label,
            "d_A": geom_summary["d_A"],
            "d_B": geom_summary["d_B"],
            "min_pairwise_trace": float(min_trace),
            "min_kappa_mid_centered": float(min_kappa),
            "min_rho_cent_delta": float(min_rho),
            "pairwise_normalized_traces": {a: {b: tr[a][b] for b in keys} for a in keys},
            "passed": True,
        }

    # Control 1: Square Haar Q in O(d_A) directly on Donor A states
    q_sq = _refine_haar_fp64(sample_haar_orthogonal(d_out=d_A, d_in=d_A, seed=("exp2_twin_sq", seed)))
    xm_tw_f = (X_mid_A_fit.to(torch.float64) @ q_sq.T).float()
    dm_tw_f = (D_mlp_A_fit.to(torch.float64) @ q_sq.T).float()
    xm_tw_t = (X_mid_A_test.to(torch.float64) @ q_sq.T).float()
    dm_tw_t = (D_mlp_A_test.to(torch.float64) @ q_sq.T).float()
    g_sq = compute_frame_geometry(
        X_mid_A_fit, xm_tw_f, D_mlp_A_fit, dm_tw_f,
        X_mid_A_test, xm_tw_t, D_mlp_A_test, dm_tw_t,
        seed=seed + 11, compute_extended=False, device=linalg_dev,
    )
    res_sq = _check_twin("square_dA_to_dA", g_sq["summary"])

    # Control 2: Matched-dimension Haar Q in R^{d_B x d_A}
    q_rect = _refine_haar_fp64(sample_haar_orthogonal(d_out=d_B, d_in=d_A, seed=("exp2_twin_rect", seed)))
    if d_B >= d_A:
        xa_mf, xb_mf = X_mid_A_fit, (X_mid_A_fit.to(torch.float64) @ q_rect.T).float()
        da_mf, db_mf = D_mlp_A_fit, (D_mlp_A_fit.to(torch.float64) @ q_rect.T).float()
        xa_mt, xb_mt = X_mid_A_test, (X_mid_A_test.to(torch.float64) @ q_rect.T).float()
        da_mt, db_mt = D_mlp_A_test, (D_mlp_A_test.to(torch.float64) @ q_rect.T).float()
        rect_mode = "push_dA_to_dB"
    else:
        xa_mf, xb_mf = (X_mid_B_fit.to(torch.float64) @ q_rect).float(), X_mid_B_fit
        da_mf, db_mf = (D_mlp_B_fit.to(torch.float64) @ q_rect).float(), D_mlp_B_fit
        xa_mt, xb_mt = (X_mid_B_test.to(torch.float64) @ q_rect).float(), X_mid_B_test
        da_mt, db_mt = (D_mlp_B_test.to(torch.float64) @ q_rect).float(), D_mlp_B_test
        rect_mode = "lossless_lift_dB_to_dA"

    g_rect = compute_frame_geometry(
        xa_mf, xb_mf, da_mf, db_mf,
        xa_mt, xb_mt, da_mt, db_mt,
        seed=seed + 17, compute_extended=False, device=linalg_dev,
    )
    res_rect = _check_twin(f"matched_dims_{d_A}_to_{d_B}_{rect_mode}", g_rect["summary"])

    return {
        "square_dA": res_sq,
        "matched_dims": res_rect,
        "all_passed": bool(res_sq["passed"] and res_rect["passed"]),
    }


# ---------------------------------------------------------------------------
# EXP-2 Part B: Causal Hooks (K3_live, K3_bypass, K2_pos_gated_centered)
# ---------------------------------------------------------------------------


def _resolve_batch_positions(
    positions: int | Sequence[int] | torch.Tensor,
    b_sz: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(positions, int):
        pos_list = [int(positions)] * b_sz
    elif isinstance(positions, torch.Tensor):
        pos_list = [int(p) for p in positions.detach().cpu().reshape(-1).tolist()]
        if len(pos_list) == 1 and b_sz > 1:
            pos_list = pos_list * b_sz
    else:
        pos_list = [int(p) for p in positions]
        if len(pos_list) == 1 and b_sz > 1:
            pos_list = pos_list * b_sz
    if len(pos_list) != b_sz:
        raise ValueError(f"positions length {len(pos_list)} != batch_size {b_sz}")
    resolved = [p if p >= 0 else seq_len + p for p in pos_list]
    for bi, p in enumerate(resolved):
        if not (0 <= p < seq_len):
            raise IndexError(f"Position {pos_list[bi]} (resolved {p}) out of bounds for seq_len={seq_len}")
    return torch.tensor(resolved, dtype=torch.long, device=device)


def _expand_batch_vec(vec: torch.Tensor, b_sz: int, d: int, device: torch.device) -> torch.Tensor:
    t = vec.to(device=device, dtype=torch.float32)
    if t.ndim == 1:
        if t.shape[0] != d:
            raise ValueError(f"Vector dim {t.shape[0]} != expected {d}")
        return t.unsqueeze(0).expand(b_sz, d)
    if t.ndim == 2 and t.shape == (b_sz, d):
        return t
    raise ValueError(f"Vector shape {tuple(t.shape)} incompatible with ({b_sz}, {d})")


class BatchedPreMlpLiveKeySwapHook:
    """Batched K3_live_mlpB hook: `h_out(t_subj) = x_hat_B + MLP_B(x_hat_B)` (KV-cache safe)."""

    def __init__(
        self,
        model_or_adapter: nn.Module | ModelAdapter,
        layer_idx: int,
        x_patched_B: torch.Tensor,
        positions: int | Sequence[int] | torch.Tensor,
        kv_cache_safe: bool = True,
    ) -> None:
        self.adapter = _ensure_adapter(model_or_adapter)
        self.layer_idx = int(layer_idx)
        self.spec = self.adapter.get_layer(self.layer_idx)
        self.x_patched_B = x_patched_B.detach().float()
        self.positions = positions
        self.kv_cache_safe = bool(kv_cache_safe)
        self._handles: list[Any] = []
        self._pending_delta: torch.Tensor | None = None
        self._pending_pos: torch.Tensor | None = None
        self._prefill_applied = False

    def reset(self) -> None:
        self._pending_delta = None
        self._pending_pos = None
        self._prefill_applied = False

    def attach(self) -> "BatchedPreMlpLiveKeySwapHook":
        if self._handles:
            raise RuntimeError("BatchedPreMlpLiveKeySwapHook already attached")
        self.reset()
        pre_mod = self.spec.pre_mlp_norm if self.spec.pre_mlp_norm is not None else self.spec.mlp_block

        def _pre_mlp(mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            if not args or not isinstance(args[0], torch.Tensor) or args[0].ndim != 3:
                return args
            hs = args[0]
            b_sz, seq_len, d = hs.shape
            if self.kv_cache_safe and seq_len == 1 and self._prefill_applied:
                self._pending_delta = None
                self._pending_pos = None
                return args
            pos_t = _resolve_batch_positions(self.positions, b_sz, seq_len, hs.device)
            b_idx = torch.arange(b_sz, device=hs.device)
            hs_fp32 = hs.float().clone()
            orig_slice = hs_fp32[b_idx, pos_t, :]
            patched_slice = _expand_batch_vec(self.x_patched_B, b_sz, d, hs.device)
            self._pending_delta = patched_slice - orig_slice
            self._pending_pos = pos_t
            hs_fp32[b_idx, pos_t, :] = patched_slice
            self._prefill_applied = True
            return (hs_fp32.to(hs.dtype), *args[1:])

        def _post_layer(mod: nn.Module, inp: Any, out: Any) -> Any:
            if self._pending_delta is None or self._pending_pos is None:
                return out
            delta = self._pending_delta
            pos_t = self._pending_pos
            self._pending_delta = None
            self._pending_pos = None
            base_out = out[0] if isinstance(out, tuple) else out
            b_sz = base_out.shape[0]
            b_idx = torch.arange(b_sz, device=base_out.device)
            out_fp32 = base_out.float().clone()
            out_fp32[b_idx, pos_t, :] = out_fp32[b_idx, pos_t, :] + delta.to(out_fp32.device)
            new_out = out_fp32.to(base_out.dtype)
            return (new_out, *out[1:]) if isinstance(out, tuple) else new_out

        self._handles.append(pre_mod.register_forward_pre_hook(_pre_mlp))
        self._handles.append(self.spec.layer.register_forward_hook(_post_layer))
        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()
        self._pending_delta = None
        self._pending_pos = None

    def __enter__(self) -> "BatchedPreMlpLiveKeySwapHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


class PreMlpBypassKeySwapHook:
    """Unconfounded K3_bypass_frozen_mlpB hook: `h_out(t_subj) = x_hat_B + MLP_B(x_B_unpatched)`.

    Runs `MLP_B(x_B_unpatched)` completely untouched and adds `(x_hat_B - x_B_unpatched)`
    ONLY to the residual stream AFTER `MLP_B` (strictly at `positions`, 0 drift elsewhere).
    """

    def __init__(
        self,
        model_or_adapter: nn.Module | ModelAdapter,
        layer_idx: int,
        x_hat_B: torch.Tensor,
        positions: int | Sequence[int] | torch.Tensor,
        kv_cache_safe: bool = True,
    ) -> None:
        self.adapter = _ensure_adapter(model_or_adapter)
        self.layer_idx = int(layer_idx)
        self.spec = self.adapter.get_layer(self.layer_idx)
        self.x_hat_B = x_hat_B.detach().float()
        self.positions = positions
        self.kv_cache_safe = bool(kv_cache_safe)
        self._handles: list[Any] = []
        self._pending_delta: torch.Tensor | None = None
        self._pending_pos: torch.Tensor | None = None
        self._prefill_applied = False

    def reset(self) -> None:
        self._pending_delta = None
        self._pending_pos = None
        self._prefill_applied = False

    def attach(self) -> "PreMlpBypassKeySwapHook":
        if self._handles:
            raise RuntimeError("PreMlpBypassKeySwapHook already attached")
        self.reset()
        pre_mod = self.spec.pre_mlp_norm if self.spec.pre_mlp_norm is not None else self.spec.mlp_block

        def _capture_unpatched_pre_mlp(mod: nn.Module, args: tuple[Any, ...]) -> None:
            if not args or not isinstance(args[0], torch.Tensor) or args[0].ndim != 3:
                return
            hs = args[0]
            b_sz, seq_len, d = hs.shape
            if self.kv_cache_safe and seq_len == 1 and self._prefill_applied:
                self._pending_delta = None
                self._pending_pos = None
                return
            pos_t = _resolve_batch_positions(self.positions, b_sz, seq_len, hs.device)
            b_idx = torch.arange(b_sz, device=hs.device)
            orig_slice = hs[b_idx, pos_t, :].detach().float()
            x_hat_dev = _expand_batch_vec(self.x_hat_B, b_sz, d, hs.device)
            self._pending_delta = x_hat_dev - orig_slice
            self._pending_pos = pos_t
            self._prefill_applied = True

        def _add_bypass_delta_post_layer(mod: nn.Module, inp: Any, out: Any) -> Any:
            if self._pending_delta is None or self._pending_pos is None:
                return out
            delta = self._pending_delta
            pos_t = self._pending_pos
            self._pending_delta = None
            self._pending_pos = None
            base_out = out[0] if isinstance(out, tuple) else out
            b_sz = base_out.shape[0]
            b_idx = torch.arange(b_sz, device=base_out.device)
            out_fp32 = base_out.float().clone()
            out_fp32[b_idx, pos_t, :] = out_fp32[b_idx, pos_t, :] + delta.to(out_fp32.device)
            new_out = out_fp32.to(base_out.dtype)
            return (new_out, *out[1:]) if isinstance(out, tuple) else new_out

        self._handles.append(pre_mod.register_forward_pre_hook(_capture_unpatched_pre_mlp))
        self._handles.append(self.spec.layer.register_forward_hook(_add_bypass_delta_post_layer))
        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()
        self._pending_delta = None
        self._pending_pos = None

    def __enter__(self) -> "PreMlpBypassKeySwapHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


@torch.no_grad()
def compute_donor_centered_mlp_write_fp32(
    x_A_rt: torch.Tensor,
    donor_mlp_weights: Mapping[str, Any],
    *,
    R: torch.Tensor,
    mu_A_d: torch.Tensor,
    mu_B_d: torch.Tensor,
    s_push_d: float,
) -> torch.Tensor:
    """Evaluate Donor's exact l_A SwiGLU MLP on x_A_rt and push centered write to Recipient B:
        d_hat_B = mu_B_d + s_push_d * R @ (d_MLP_A(x_A_rt) - mu_A_d)
    """
    x_f = x_A_rt.detach().float().cpu()
    u_A = apply_rmsnorm_fp32(x_f, donor_mlp_weights["norm_weight"].cpu(), float(donor_mlp_weights["norm_eps"]))
    gate = F.linear(u_A, donor_mlp_weights["W_gate"].cpu())
    up = F.linear(u_A, donor_mlp_weights["W_up"].cpu())
    a = apply_activation_fp32(gate, str(donor_mlp_weights.get("act_name", "silu"))) * up
    d_mlp_A = F.linear(a, donor_mlp_weights["W_down"].cpu())
    if donor_mlp_weights.get("post_ffn_norm_weight") is not None:
        d_mlp_A = apply_rmsnorm_fp32(
            d_mlp_A,
            donor_mlp_weights["post_ffn_norm_weight"].cpu(),
            float(donor_mlp_weights.get("post_ffn_norm_eps") or 1e-6),
        )
    R_cpu = R.detach().float().cpu()
    mu_a = mu_A_d.detach().float().cpu()
    mu_b = mu_B_d.detach().float().cpu()
    return mu_b + float(s_push_d) * F.linear(d_mlp_A - mu_a, R_cpu)


class PosGatedCenteredMlpReplaceHook:
    """Position-gated centered Donor MLP replacement strictly at `t_subj` (0 drift on all other tokens).

    At `t_subj`: `h_out(t_subj) = x_B(t_subj) + d_hat_B` where
        `d_hat_B = mu_B_d + s_push_d * R @ (d_MLP_A(x_A_rt) - mu_A_d)`.
    At all `t != t_subj`: `h_out(t)` is bit-for-bit untouched.
    """

    def __init__(
        self,
        model_or_adapter: nn.Module | ModelAdapter,
        layer_idx: int,
        d_hat_B: torch.Tensor,
        positions: int | Sequence[int] | torch.Tensor,
        kv_cache_safe: bool = True,
    ) -> None:
        self.adapter = _ensure_adapter(model_or_adapter)
        self.layer_idx = int(layer_idx)
        self.spec = self.adapter.get_layer(self.layer_idx)
        self.d_hat_B = d_hat_B.detach().float()
        self.positions = positions
        self.kv_cache_safe = bool(kv_cache_safe)
        self._handles: list[Any] = []
        self._pending_x_mid: torch.Tensor | None = None
        self._pending_pos: torch.Tensor | None = None
        self._prefill_applied = False

    def reset(self) -> None:
        self._pending_x_mid = None
        self._pending_pos = None
        self._prefill_applied = False

    def attach(self) -> "PosGatedCenteredMlpReplaceHook":
        if self._handles:
            raise RuntimeError("PosGatedCenteredMlpReplaceHook already attached")
        self.reset()
        pre_mod = self.spec.pre_mlp_norm if self.spec.pre_mlp_norm is not None else self.spec.mlp_block

        def _cap_x_mid(mod: nn.Module, args: tuple[Any, ...]) -> None:
            if not args or not isinstance(args[0], torch.Tensor) or args[0].ndim != 3:
                return
            hs = args[0]
            b_sz, seq_len, _ = hs.shape
            if self.kv_cache_safe and seq_len == 1 and self._prefill_applied:
                self._pending_x_mid = None
                self._pending_pos = None
                return
            pos_t = _resolve_batch_positions(self.positions, b_sz, seq_len, hs.device)
            b_idx = torch.arange(b_sz, device=hs.device)
            self._pending_x_mid = hs[b_idx, pos_t, :].detach().float()
            self._pending_pos = pos_t
            self._prefill_applied = True

        def _replace_at_subj_post_layer(mod: nn.Module, inp: Any, out: Any) -> Any:
            if self._pending_x_mid is None or self._pending_pos is None:
                return out
            x_mid = self._pending_x_mid
            pos_t = self._pending_pos
            self._pending_x_mid = None
            self._pending_pos = None
            base_out = out[0] if isinstance(out, tuple) else out
            b_sz, _, d = base_out.shape
            b_idx = torch.arange(b_sz, device=base_out.device)
            d_hat_dev = _expand_batch_vec(self.d_hat_B, b_sz, d, base_out.device)
            out_fp32 = base_out.float().clone()
            out_fp32[b_idx, pos_t, :] = x_mid.to(out_fp32.device) + d_hat_dev
            new_out = out_fp32.to(base_out.dtype)
            return (new_out, *out[1:]) if isinstance(out, tuple) else new_out

        self._handles.append(pre_mod.register_forward_pre_hook(_cap_x_mid))
        self._handles.append(self.spec.layer.register_forward_hook(_replace_at_subj_post_layer))
        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()
        self._pending_x_mid = None
        self._pending_pos = None

    def __enter__(self) -> "PosGatedCenteredMlpReplaceHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


@torch.no_grad()
def verify_causal_hooks_runtime(
    model: nn.Module,
    tokenizer: Any,
    fact: FactRecord,
    layer_idx: int,
    device: torch.device,
) -> dict[str, Any]:
    """Runtime verification on the actual loaded recipient model:
      1. PreMlpBypassKeySwapHook identity parity when x_hat_B == x_B_unpatched (< 1e-5).
      2. PreMlpBypassKeySwapHook positive liveness + exact layer output equation check.
      3. PosGatedCenteredMlpReplaceHook identity parity (< 1e-5) + exact 0.0 off-position drift.
      4. KV-cache decode parity check (determines whether use_cache=True is safe for this model).
    """
    adapter = inspect_model(model, warn_on_post_norm=False)
    spec = adapter.get_layer(layer_idx)
    prompt, span = fact.get_prompt_and_span("T0")
    p_subj = locate_subject_last_token(tokenizer, prompt, fact.subj, char_span=span)
    ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
    inp = torch.tensor([ids], dtype=torch.long, device=device)

    pre_mod = spec.pre_mlp_norm if spec.pre_mlp_norm is not None else spec.mlp_block
    cap: dict[str, torch.Tensor] = {}

    def _cap_mid(m: nn.Module, a: tuple[Any, ...]) -> None:
        cap["h_mid"] = a[0].detach().float().clone()

    def _cap_out(m: nn.Module, i: Any, o: Any) -> None:
        hs = o[0] if isinstance(o, tuple) else o
        cap["h_out"] = hs.detach().float().clone()

    h1 = pre_mod.register_forward_pre_hook(_cap_mid)
    h2 = spec.layer.register_forward_hook(_cap_out)
    try:
        out_base = model(input_ids=inp)
        base_logits = (out_base.logits if hasattr(out_base, "logits") else out_base[0])[0, -1].float()
    finally:
        h2.remove()
        h1.remove()

    x_b_self = cap["h_mid"][0, p_subj].cpu()
    h_out_base_full = cap["h_out"].cpu()
    d_mlp_self = h_out_base_full[0, p_subj] - x_b_self

    # 1. K3_bypass identity check: x_hat_B == x_B_unpatched -> max logit diff < 1e-5
    with PreMlpBypassKeySwapHook(adapter, layer_idx, x_b_self, [p_subj]):
        out_id = model(input_ids=inp)
        lg_id = (out_id.logits if hasattr(out_id, "logits") else out_id[0])[0, -1].float()
    bypass_ident_diff = float((lg_id - base_logits).abs().max().item())
    if bypass_ident_diff >= 1e-5:
        raise AssertionError(f"PreMlpBypassKeySwapHook identity parity failed: max_logit_diff={bypass_ident_diff:.3e} >= 1e-5")

    # 2. K3_bypass liveness + exact layer output equation: h_out_new(p) - h_out_base(p) == delta
    gen = torch.Generator(device="cpu").manual_seed(sha256_seed("v4_hook_verify", layer_idx))
    delta_probe = torch.randn(x_b_self.shape, dtype=x_b_self.dtype, device="cpu", generator=gen).to(x_b_self.device) * 1.5
    x_probe = x_b_self + delta_probe
    cap_p: dict[str, torch.Tensor] = {}

    def _cap_out_p(m: nn.Module, i: Any, o: Any) -> None:
        hs = o[0] if isinstance(o, tuple) else o
        cap_p["h_out"] = hs.detach().float().cpu()

    with PreMlpBypassKeySwapHook(adapter, layer_idx, x_probe, [p_subj]):
        hp = spec.layer.register_forward_hook(_cap_out_p)
        try:
            out_pr = model(input_ids=inp)
            lg_pr = (out_pr.logits if hasattr(out_pr, "logits") else out_pr[0])[0, -1].float()
        finally:
            hp.remove()
    bypass_live_diff = float((lg_pr - base_logits).abs().max().item())
    if bypass_live_diff <= 1e-4:
        raise AssertionError(f"PreMlpBypassKeySwapHook liveness check failed: diff={bypass_live_diff:.3e}")

    # Check exact 0.0 off-position drift for K3_bypass
    off_mask = torch.ones(h_out_base_full.shape[1], dtype=torch.bool)
    off_mask[p_subj] = False
    bypass_off_pos_drift = float((cap_p["h_out"][0, off_mask] - h_out_base_full[0, off_mask]).abs().max().item())
    if bypass_off_pos_drift > 0.0:
        raise AssertionError(f"PreMlpBypassKeySwapHook had non-zero off-position drift: {bypass_off_pos_drift:.3e}")

    # 3. PosGatedCenteredMlpReplaceHook identity + off-pos 0.0 drift + liveness
    with PosGatedCenteredMlpReplaceHook(adapter, layer_idx, d_mlp_self, [p_subj]):
        out_k2_id = model(input_ids=inp)
        lg_k2_id = (out_k2_id.logits if hasattr(out_k2_id, "logits") else out_k2_id[0])[0, -1].float()
    k2_ident_diff = float((lg_k2_id - base_logits).abs().max().item())
    if k2_ident_diff >= 1e-5:
        raise AssertionError(f"PosGatedCenteredMlpReplaceHook identity parity failed: {k2_ident_diff:.3e} >= 1e-5")

    cap_k2: dict[str, torch.Tensor] = {}

    def _cap_out_k2(m: nn.Module, i: Any, o: Any) -> None:
        hs = o[0] if isinstance(o, tuple) else o
        cap_k2["h_out"] = hs.detach().float().cpu()

    with PosGatedCenteredMlpReplaceHook(adapter, layer_idx, d_mlp_self + delta_probe, [p_subj]):
        hk2 = spec.layer.register_forward_hook(_cap_out_k2)
        try:
            out_k2_pr = model(input_ids=inp)
            lg_k2_pr = (out_k2_pr.logits if hasattr(out_k2_pr, "logits") else out_k2_pr[0])[0, -1].float()
        finally:
            hk2.remove()
    k2_live_diff = float((lg_k2_pr - base_logits).abs().max().item())
    k2_off_pos_drift = float((cap_k2["h_out"][0, off_mask] - h_out_base_full[0, off_mask]).abs().max().item())
    if k2_live_diff <= 1e-4:
        raise AssertionError(f"PosGatedCenteredMlpReplaceHook liveness check failed: {k2_live_diff:.3e}")
    if k2_off_pos_drift > 0.0:
        raise AssertionError(f"PosGatedCenteredMlpReplaceHook had non-zero off-pos drift: {k2_off_pos_drift:.3e}")

    # 4. KV-cache decode parity test under PreMlpBypassKeySwapHook (decides fast KV-cache decode path)
    #    Inspect forward signature explicitly instead of swallowing hook errors under bare `except Exception`.
    kv_cache_verified = False
    kv_step2_logit_diff: float | None = None
    if _model_supports_use_cache(model):
        with PreMlpBypassKeySwapHook(adapter, layer_idx, x_probe, [p_subj], kv_cache_safe=True):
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
            with PreMlpBypassKeySwapHook(adapter, layer_idx, x_probe, [p_subj], kv_cache_safe=False):
                o2_full = model(input_ids=inp2, use_cache=False)
                l2_full = (o2_full.logits if hasattr(o2_full, "logits") else o2_full[0])[0, -1].float()
            kv_step2_logit_diff = float((l2_kv - l2_full).abs().max().item())
            kv_tol = 1e-3 if next(model.parameters()).dtype == torch.float32 else 0.15
            kv_cache_verified = (kv_step2_logit_diff < kv_tol) and (
                int(torch.argmax(l2_kv).item()) == int(torch.argmax(l2_full).item())
            )

    return {
        "layer_idx": int(layer_idx),
        "k3_bypass_identity_max_logit_diff": bypass_ident_diff,
        "k3_bypass_liveness_max_logit_diff": bypass_live_diff,
        "k3_bypass_off_pos_max_drift": bypass_off_pos_drift,
        "k2_pos_gated_identity_max_logit_diff": k2_ident_diff,
        "k2_pos_gated_liveness_max_logit_diff": k2_live_diff,
        "k2_pos_gated_off_pos_max_drift": k2_off_pos_drift,
        "kv_cache_decode_verified": kv_cache_verified,
        "kv_cache_step2_logit_diff": kv_step2_logit_diff,
        "passed": True,
    }


def _build_wrong_subject_same_rel_map(
    facts: Sequence[FactRecord], seed: int = 0
) -> tuple[dict[str, int | None], set[str], dict[str, Any]]:
    """Map each fact_id -> row index of a DIFFERENT same-relation subject (preferring non-conflicting answer).

    NEVER falls back to a different relation: singleton relations (or relations with no distinct
    second subject) are mapped to `None` and excluded from wrong-subject contrasts!
    """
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
            key=lambda idx: hashlib.sha256(f"v4_wrong_subj|{seed}|{rel}|{facts[idx].fact_id}".encode("utf-8")).hexdigest(),
        )
        m = len(ordered)
        for pos, i in enumerate(ordered):
            host = facts[i]
            host_norm = normalize_text_nfkc(host.subj)
            chosen: int | None = None
            conflict_free = False
            # Pass 1: same relation, different subject, non-conflicting answers
            for off in range(1, m):
                j = ordered[(pos + off) % m]
                cand = facts[j]
                if cand.subj_id == host.subj_id or normalize_text_nfkc(cand.subj) == host_norm:
                    continue
                if not are_answers_conflicting(host.possible_answers, cand.possible_answers):
                    chosen = j
                    conflict_free = True
                    break
            # Pass 2: same relation, different subject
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
                # Strict hygiene: NEVER mix across relations — exclude singleton relations cleanly!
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
    tokenizer: Any,
    facts: Sequence[FactRecord],
    *,
    template: str,
    arm_name: str,
    hook_factory: Any | None,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    use_kv_cache: bool,
) -> list[dict[str, Any]]:
    """Evaluate one causal arm across all facts on `template` with equal-length batching in fp32."""
    n = len(facts)
    prompts: list[str] = []
    p_ids_list: list[list[int]] = []
    a_ids_list: list[list[int]] = []
    subj_pos_list: list[int] = []

    by_plen: dict[int, list[int]] = defaultdict(list)
    by_plen_alen: dict[tuple[int, int], list[int]] = defaultdict(list)

    for i, f in enumerate(facts):
        p, span = f.get_prompt_and_span(template)
        p_ids, a_ids = compute_teacher_forced_answer_ids(tokenizer, p, f.obj)
        p_subj = locate_subject_last_token(tokenizer, p, f.subj, char_span=span)
        prompts.append(p)
        p_ids_list.append(p_ids)
        a_ids_list.append(a_ids)
        subj_pos_list.append(p_subj)
        by_plen[len(p_ids)].append(i)
        by_plen_alen[(len(p_ids), len(a_ids))].append(i)

    first_ids = [0] * n
    gen_id_lists: list[list[int]] = [[] for _ in range(n)]
    logp_sum_arr = np.empty(n, dtype=np.float64)
    logp_norm_arr = np.empty(n, dtype=np.float64)

    supports_use_cache = _model_supports_use_cache(model)
    was_training = model.training
    model.eval()
    try:
        # 1. Greedy decoding (batched by equal prompt length) + 1-token answer logp directly from step 0!
        for _, idxs in by_plen.items():
            for start in range(0, len(idxs), batch_size):
                chunk = idxs[start : start + batch_size]
                inp = torch.tensor([p_ids_list[i] for i in chunk], dtype=torch.long, device=device)
                pos_chunk = [subj_pos_list[i] for i in chunk]

                hook = hook_factory(chunk, pos_chunk) if hook_factory is not None else None

                if use_kv_cache:
                    if hook is not None:
                        hook.attach()
                    try:
                        out0 = model(input_ids=inp, use_cache=True)
                        past = out0.past_key_values
                        raw0 = out0.logits if hasattr(out0, "logits") else out0[0]
                        first_logits = raw0[:, -1, :].float()
                        lp0 = F.log_softmax(first_logits, dim=-1)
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

        # 2. Teacher-forced logp for multi-token answers (a_len > 1), batched by (p_len, a_len)
        for (p_len, a_len), idxs in by_plen_alen.items():
            if a_len <= 1:
                continue
            for start in range(0, len(idxs), batch_size):
                chunk = idxs[start : start + batch_size]
                seqs = [p_ids_list[i] + a_ids_list[i] for i in chunk]
                inp = torch.tensor(seqs, dtype=torch.long, device=device)
                pos_chunk = [subj_pos_list[i] for i in chunk]
                hook = hook_factory(chunk, pos_chunk) if hook_factory is not None else None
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
            tokenizer.decode(gen_id_lists[i], skip_special_tokens=True)
            if hasattr(tokenizer, "decode")
            else " ".join(map(str, gen_id_lists[i]))
        )
        acc_top1 = grade_top1_match(tokenizer, first_ids[i], prompts[i], f.possible_answers)
        grades = grade_all_clean_modes(gen_text, f.obj, f.possible_answers)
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
                "prompt": prompts[i],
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
    return rows


def _summarize_causal_arm(rows: Sequence[dict[str, Any]], high_purity_ids: set[str]) -> dict[str, Any]:
    def _agg(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        out: dict[str, Any] = {
            "n": len(sub),
            "acc_top1": float(np.mean([r["acc_top1"] for r in sub])),
            "mean_logp_norm": float(np.mean([r["logp_norm"] for r in sub])),
            "mean_dlogp": float(np.mean([r["dlogp"] for r in sub])),
        }
        for cm in CLEAN_MODES:
            out[cm] = float(np.mean([r[cm] for r in sub]))
        return out

    return {
        "overall": _agg(rows),
        "S1": _agg([r for r in rows if r["spectral_class"] == "S1"]),
        "S2": _agg([r for r in rows if r["spectral_class"] == "S2"]),
        "ans_unseen_in_fit": _agg([r for r in rows if not r["ans_seen_in_fit"]]),
        "high_purity_rank_gt_5": _agg([r for r in rows if r["fact_id"] in high_purity_ids]),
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
    """Paired cluster-bootstrap CIs + exact McNemar tests across overall, S1, S2, and Clean -[B+C+D]."""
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

    def _sub(mask_fn: Any, sub_tag: str) -> dict[str, Any]:
        idxs = [i for i, r in enumerate(paired_a) if mask_fn(r)]
        if not idxs:
            return {"n": 0, "available": False}
        clusters = [paired_a[i]["cluster"] for i in idxs]
        strata_raw = [paired_a[i]["relation"] for i in idxs]
        by_s: dict[str, set[str]] = defaultdict(set)
        for s_k, c_k in zip(strata_raw, clusters):
            by_s[s_k].add(c_k)
        use_strata = strata_raw if any(len(cs) >= 2 for cs in by_s.values()) else None

        res: dict[str, Any] = {"n": len(idxs), "available": True}
        # Binary accuracy contrasts across all 4 clean modes
        for cm in CLEAN_MODES:
            va = np.asarray([paired_a[i][cm] for i in idxs], dtype=np.int64)
            vb = np.asarray([paired_b[i][cm] for i in idxs], dtype=np.int64)
            mc = mcnemar_exact(va, vb)
            if len(idxs) >= 4 and len(set(clusters)) >= 2:
                ci = paired_bootstrap_ci(
                    va.astype(np.float64),
                    vb.astype(np.float64),
                    clusters=clusters,
                    strata=use_strata,
                    n_boot=n_boot,
                    seed=(tag, sub_tag, cm, seed),
                )
            else:
                ci = {"point": float((va - vb).mean()), "ci_low": None, "ci_high": None, "p_value": None}
            res[cm] = {
                "acc_a": float(va.mean()),
                "acc_b": float(vb.mean()),
                "diff": float(ci["point"]),
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
                "boot_p": ci["p_value"],
                "mcnemar_n10": int(mc["n10"]),
                "mcnemar_n01": int(mc["n01"]),
                "mcnemar_p": float(mc["p_value"]),
            }

        # Continuous dlogp contrast
        la = np.asarray([paired_a[i]["logp_norm"] for i in idxs], dtype=np.float64)
        lb = np.asarray([paired_b[i]["logp_norm"] for i in idxs], dtype=np.float64)
        if len(idxs) >= 4 and len(set(clusters)) >= 2:
            ci_lp = paired_bootstrap_ci(
                la, lb, clusters=clusters, strata=use_strata, n_boot=n_boot, seed=(tag, sub_tag, "dlogp", seed)
            )
        else:
            ci_lp = {"point": float((la - lb).mean()), "ci_low": None, "ci_high": None, "p_value": None}
        res["dlogp"] = {
            "mean_a": float(la.mean()),
            "mean_b": float(lb.mean()),
            "diff": float(ci_lp["point"]),
            "ci_low": ci_lp["ci_low"],
            "ci_high": ci_lp["ci_high"],
            "boot_p": ci_lp["p_value"],
        }
        return res

    return {
        "overall": _sub(lambda r: True, "overall"),
        "S1": _sub(lambda r: r["spectral_class"] == "S1", "S1"),
        "S2": _sub(lambda r: r["spectral_class"] == "S2", "S2"),
        "ans_unseen_in_fit": _sub(lambda r: not r["ans_seen_in_fit"], "ans_unseen"),
        "high_purity_rank_gt_5": _sub(lambda r: r["fact_id"] in high_purity_ids, "hp5"),
    }


@torch.no_grad()
def run_exp2_causal_suite(
    *,
    recip_model: nn.Module,
    tok_B: Any,
    absent_facts: Sequence[FactRecord],
    high_purity_ids: set[str],
    x_A_absent: torch.Tensor,
    h_out_A_absent: torch.Tensor,
    donor_mlp_weights: Mapping[str, Any],
    maps: Mapping[str, ProcrustesMap],
    l_B: int,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    use_kv_cache: bool,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Run all 9 causal arms (including single-factor K3_bypass wrong-subject control) on T0 & T1."""
    t0 = time.perf_counter()
    adapter_B = inspect_model(recip_model, warn_on_post_norm=False)

    pm_mid = maps["R_mid"]
    pm_out = maps["R_out"]
    pm_del = maps["R_delta"]
    pm_jnt_mid = maps["R_joint_mid"]
    pm_jnt_del = maps["R_joint_delta"]
    pm_shuf = maps["R_shuf"]

    # Precompute all per-fact target vectors in fp32 on CPU
    x_hat_B = map_key(x_A_absent.float(), pm_mid, mode="push")  # [N_abs, d_B]
    x_hat_B_shuf = map_key(x_A_absent.float(), pm_shuf, mode="push")  # [N_abs, d_B]
    h_out_hat_B = map_key(h_out_A_absent.float(), pm_out, mode="push")  # [N_abs, d_B]

    wrong_map, valid_wrong_fids, wrong_meta = _build_wrong_subject_same_rel_map(absent_facts, seed=seed)
    valid_wrong_rows = [i for i, f in enumerate(absent_facts) if f.fact_id in valid_wrong_fids]
    valid_wrong_facts = [absent_facts[i] for i in valid_wrong_rows]
    valid_wrong_src_idx = torch.tensor(
        [int(wrong_map[f.fact_id]) for f in valid_wrong_facts], dtype=torch.long  # type: ignore[arg-type]
    )
    x_hat_B_wrong_valid = x_hat_B.index_select(0, valid_wrong_src_idx)

    # Round-tripped donor keys x_A_rt for dual-gauge R_delta and single-gauge R_joint
    def _roundtrip_x_A(x_A: torch.Tensor, pm: ProcrustesMap) -> torch.Tensor:
        R = pm.R.detach().float().cpu()
        mu_a = pm.mu_A.detach().float().cpu()
        dx = x_A.float().cpu() - mu_a.unsqueeze(0)
        return mu_a.unsqueeze(0) + float(pm.s_pull * pm.s_push) * ((dx @ R.T) @ R)

    x_A_rt_mid = _roundtrip_x_A(x_A_absent, pm_mid)
    x_A_rt_jnt = _roundtrip_x_A(x_A_absent, pm_jnt_mid)

    d_hat_B_rdelta = compute_donor_centered_mlp_write_fp32(
        x_A_rt_mid,
        donor_mlp_weights,
        R=pm_del.R,
        mu_A_d=pm_del.mu_A,
        mu_B_d=pm_del.mu_B,
        s_push_d=pm_del.s_push,
    )
    d_hat_B_rjoint = compute_donor_centered_mlp_write_fp32(
        x_A_rt_jnt,
        donor_mlp_weights,
        R=pm_jnt_del.R,
        mu_A_d=pm_jnt_del.mu_A,
        mu_B_d=pm_jnt_del.mu_B,
        s_push_d=pm_jnt_del.s_push,
    )

    wrong_subj_arms = frozenset({"K3_wrong_subject_same_rel", "K3_bypass_wrong_subject_same_rel"})

    def _make_factory(arm_name: str):
        if arm_name == "base":
            return None
        if arm_name == "K3_live_mlpB":
            return lambda idxs, pos: BatchedPreMlpLiveKeySwapHook(
                adapter_B, l_B, x_hat_B[idxs], pos, kv_cache_safe=use_kv_cache
            )
        if arm_name == "K3_bypass_frozen_mlpB":
            return lambda idxs, pos: PreMlpBypassKeySwapHook(
                adapter_B, l_B, x_hat_B[idxs], pos, kv_cache_safe=use_kv_cache
            )
        if arm_name == "K3_wrong_subject_same_rel":
            return lambda idxs, pos: BatchedPreMlpLiveKeySwapHook(
                adapter_B, l_B, x_hat_B_wrong_valid[idxs], pos, kv_cache_safe=use_kv_cache
            )
        if arm_name == "K3_bypass_wrong_subject_same_rel":
            return lambda idxs, pos: PreMlpBypassKeySwapHook(
                adapter_B, l_B, x_hat_B_wrong_valid[idxs], pos, kv_cache_safe=use_kv_cache
            )
        if arm_name == "K3_shuffled_R":
            return lambda idxs, pos: BatchedPreMlpLiveKeySwapHook(
                adapter_B, l_B, x_hat_B_shuf[idxs], pos, kv_cache_safe=use_kv_cache
            )
        if arm_name == "K4_hout_swap":
            return lambda idxs, pos: ResidualKeySwapHook(
                adapter_B, l_B, h_out_hat_B[idxs], positions=pos, site="layer_output", kv_cache_safe=use_kv_cache
            )
        if arm_name == "K2_pos_gated_Rdelta_centered":
            return lambda idxs, pos: PosGatedCenteredMlpReplaceHook(
                adapter_B, l_B, d_hat_B_rdelta[idxs], pos, kv_cache_safe=use_kv_cache
            )
        if arm_name == "K2_pos_gated_Rjoint_centered":
            return lambda idxs, pos: PosGatedCenteredMlpReplaceHook(
                adapter_B, l_B, d_hat_B_rjoint[idxs], pos, kv_cache_safe=use_kv_cache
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

    all_samples: list[dict[str, Any]] = []
    by_template_summary: dict[str, Any] = {}

    contrasts_spec = (
        ("K3_live_minus_K3_wrong_subj", "K3_live_mlpB", "K3_wrong_subject_same_rel", True),
        ("K3_bypass_minus_K3_bypass_wrong_subj", "K3_bypass_frozen_mlpB", "K3_bypass_wrong_subject_same_rel", True),
        ("K4_minus_K3_bypass", "K4_hout_swap", "K3_bypass_frozen_mlpB", False),
        ("K3_live_minus_K3_bypass", "K3_live_mlpB", "K3_bypass_frozen_mlpB", False),
        ("K2_Rdelta_minus_base", "K2_pos_gated_Rdelta_centered", "base", False),
        ("K2_Rjoint_minus_base", "K2_pos_gated_Rjoint_centered", "base", False),
        ("K3_live_minus_K3_shuffled_R", "K3_live_mlpB", "K3_shuffled_R", False),
        ("K4_minus_K3_live", "K4_hout_swap", "K3_live_mlpB", False),
        ("K2_Rdelta_minus_K2_Rjoint", "K2_pos_gated_Rdelta_centered", "K2_pos_gated_Rjoint_centered", False),
    )

    for tmpl in ("T0", "T1"):
        arm_rows: dict[str, list[dict[str, Any]]] = {}
        for arm_name in CAUSAL_ARM_ORDER:
            eval_facts = valid_wrong_facts if arm_name in wrong_subj_arms else absent_facts
            rows = _eval_arm_batched(
                recip_model,
                tok_B,
                eval_facts,
                template=tmpl,
                arm_name=arm_name,
                hook_factory=_make_factory(arm_name),
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                device=device,
                use_kv_cache=use_kv_cache,
            )
            arm_rows[arm_name] = rows

        base_lp_by_fid = {r["fact_id"]: r["logp_norm"] for r in arm_rows["base"]}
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

            arms_summ[arm_name] = _summarize_causal_arm(rows, high_purity_ids)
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
        "n_absent": len(absent_facts),
        "n_S1": sum(1 for f in absent_facts if _spectral_class(f.relation) == "S1"),
        "n_S2": sum(1 for f in absent_facts if _spectral_class(f.relation) == "S2"),
        "n_high_purity_rank_gt_5": sum(1 for f in absent_facts if f.fact_id in high_purity_ids),
        "n_has_bcd_aliases": sum(1 for p in alias_profiles if p["has_bcd"]),
        "wrong_subject_pairing": wrong_meta,
        "max_new_tokens": int(max_new_tokens),
        "use_kv_cache": bool(use_kv_cache),
        "by_template": by_template_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return causal_summary, npz_causal, all_samples


# ---------------------------------------------------------------------------
# CLI & Main Orchestrator
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_v4_exp12",
        description="KEYGRAFT v4 Verification Suite: EXP-1a, EXP-1b, and EXP-2 (dense cross-family pairs).",
    )
    p.add_argument("--donor", default="NousResearch/Meta-Llama-3.1-8B", help="Donor HF model ID")
    p.add_argument("--recipient", default="Qwen/Qwen2.5-7B", help="Recipient HF model ID")
    p.add_argument("--l-a", type=int, default=8, help="Donor layer index l_A")
    p.add_argument("--l-b", type=int, default=8, help="Recipient layer index l_B")
    p.add_argument("--out-dir", default="results/keygraft/v4_exp12", help="Output directory")
    p.add_argument(
        "--phase0-dir",
        default=None,
        help="Optional Wave-1 Phase 0 dir (facts_filtered.jsonl + phase0_per_fact.npz) to reuse exact TEST_TRULY_ABSENT IDs",
    )
    p.add_argument("--n-fit", type=int, default=5000, help="Stratified POOL_FIT size (default 5000)")
    p.add_argument("--n-test", type=int, default=1000, help="Stratified POOL_TEST size (default 1000)")
    p.add_argument("--n-absent", type=int, default=150, help="Stratified TEST_TRULY_ABSENT size (default 150)")
    p.add_argument("--max-new-tokens", type=int, default=12, help="Greedy decode length (default 12)")
    p.add_argument("--batch-size", type=int, default=16, help="Batch size for extraction & eval (default 16)")
    p.add_argument("--skip-causal-absent", action="store_true", help="Skip EXP-2 causal absent 8-arm eval (fast geometry-only)")
    p.add_argument("--dryrun-synthetic", action="store_true", help="Run fast synthetic verification end-to-end")
    p.add_argument(
        "--dryrun-dtype",
        "--dtype",
        dest="dryrun_dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help="Weight dtype for --dryrun-synthetic models ('float32' or 'bfloat16'; alias: --dtype)",
    )
    p.add_argument("--seed", type=int, default=0, help="Deterministic seed (default 0)")
    p.add_argument("--n-boot", type=int, default=2000, help="Bootstrap draws (default 2000)")
    p.add_argument("--hf-dtype", default="bfloat16", help="HF weight dtype on GPU (default bfloat16)")
    p.add_argument("--device", default="auto", help="Device ('auto', 'cuda', 'cpu')")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    configure_blas_threads(8)
    parser = build_parser()
    args = parser.parse_args(argv)
    t_global = time.perf_counter()

    device = torch.device("cpu") if (args.dryrun_synthetic and args.device == "auto") else resolve_device(args.device)
    linalg_dev = resolve_linalg_device(device)
    syn_dtype = torch.bfloat16 if str(args.dryrun_dtype) == "bfloat16" else torch.float32
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    l_A = 2 if args.dryrun_synthetic else int(args.l_a)
    l_B = 2 if args.dryrun_synthetic else int(args.l_b)
    n_boot = min(int(args.n_boot), 200) if args.dryrun_synthetic else int(args.n_boot)
    n_boot_e1b = 60 if args.dryrun_synthetic else 400
    n_perm_e1b = 250 if args.dryrun_synthetic else 2000
    max_new_tokens = min(int(args.max_new_tokens), 6) if args.dryrun_synthetic else int(args.max_new_tokens)

    print(
        f"[v4_exp12] mode={'DRYRUN-SYNTHETIC' if args.dryrun_synthetic else 'HF-GPU'} | "
        f"donor={args.donor} (L{l_A}) -> recipient={args.recipient} (L{l_B}) | "
        f"device={device} | linalg_dev={linalg_dev} | "
        f"dtype={args.dryrun_dtype if args.dryrun_synthetic else args.hf_dtype} | out_dir={out_dir}"
    )

    # ------------------------------------------------------------------
    # 1. Load Both Tokenizers + Wave-1 Filtered PopQA Data
    # ------------------------------------------------------------------
    if args.dryrun_synthetic:
        from studies.keygraft.dryrun import SyntheticCausalLM

        tok_A = build_synthetic_tokenizer(add_bos=True, vocab_size=8192)
        tok_B = build_synthetic_tokenizer(add_bos=False, vocab_size=8192)
        data_pack = load_popqa_filtered(tok_A, tok_B, dryrun_synthetic=True, seed=args.seed)
        v_A = max(256, tok_A._next_id + 16)
        v_B = max(256, tok_B._next_id + 16)
        tok_A.vocab_size = v_A
        tok_B.vocab_size = v_B
    else:
        tok_A = load_hf_tokenizer(args.donor)
        tok_B = load_hf_tokenizer(args.recipient)
        p0_path = Path(args.phase0_dir) if args.phase0_dir is not None else None
        data_pack = load_popqa_filtered(tok_A, tok_B, phase0_dir=p0_path, dryrun_synthetic=False, seed=args.seed)

    all_facts: list[FactRecord] = data_pack["facts"]
    fact_by_id: dict[str, FactRecord] = {f.fact_id: f for f in all_facts}
    pool_fit_all = [f for f in all_facts if f.split == "POOL_FIT"]
    pool_test_all = [f for f in all_facts if f.split == "POOL_TEST"]

    n_fit_eff = min(int(args.n_fit), len(pool_fit_all))
    n_test_eff = min(int(args.n_test), len(pool_test_all))
    fit_facts = _stratified_shuffle_cap(pool_fit_all, n_fit_eff, f"v4_fit_{args.seed}")
    test_facts = _stratified_shuffle_cap(pool_test_all, n_test_eff, f"v4_test_{args.seed}")
    fit_fids_set = {f.fact_id for f in fit_facts}
    test_fids_set = {f.fact_id for f in test_facts}

    # Exact 2-BPE-token human-subject facts for EXP-1b
    human_2tok_info = identify_2tok_human_facts(all_facts, tok_A, tok_B)
    human_2tok_fids: set[str] = human_2tok_info["selected_fids"]

    pre_screened_absent_ids: list[str] | None = data_pack["pre_screened_absent_ids"]
    high_purity_ids: set[str] = set(data_pack["high_purity_ids"])
    absent_screening_mode = "skipped"

    if args.skip_causal_absent:
        absent_candidates_for_donor: list[FactRecord] = []
    elif args.dryrun_synthetic:
        absent_candidates_for_donor = _stratified_shuffle_cap(
            pool_test_all, min(int(args.n_absent), 32), f"bs_abs_{args.seed}"
        )
        high_purity_ids = {f.fact_id for i, f in enumerate(absent_candidates_for_donor) if i % 2 == 0}
        absent_screening_mode = "synthetic_pool_test_cap"
    elif pre_screened_absent_ids is not None:
        p0_abs = [fact_by_id[fid] for fid in pre_screened_absent_ids if fid in fact_by_id]
        absent_candidates_for_donor = _stratified_shuffle_cap(
            p0_abs, min(int(args.n_absent), len(p0_abs)), f"bs_abs_{args.seed}"
        )
        absent_screening_mode = "phase0_wave1_exact"
    else:
        absent_candidates_for_donor = []  # Populated via Donor T0 & T1 recall screening below
        absent_screening_mode = "auto_t0_t1_screen"

    # ------------------------------------------------------------------
    # 2. PASS 1: Load Donor A ONLY -> Extract All CPU Tensors -> Free Donor A
    # ------------------------------------------------------------------
    print(f"[Pass 1] Loading Donor A ({args.donor})...")
    if args.dryrun_synthetic:
        donor_model: nn.Module = SyntheticCausalLM(
            vocab_size=tok_A.vocab_size,
            hidden_size=48,
            intermediate_size=128,
            num_layers=6,
            num_heads=4,
            seed_tag=f"v4_donor_{args.seed}",
        ).to(device=device, dtype=syn_dtype)
    else:
        donor_model = _load_hf_causal_lm(args.donor, device=device, dtype_str=args.hf_dtype)

    donor_adapter = inspect_model(donor_model, warn_on_post_norm=True)
    donor_mlp_weights = {
        k: (v.cpu() if isinstance(v, torch.Tensor) else v)
        for k, v in donor_adapter.extract_dense_mlp_weights_fp32(l_A).items()
    }

    # If auto-screening TEST_TRULY_ABSENT, screen Donor T0 -> T1 on POOL_TEST now while Donor is resident!
    donor_known_t0_t1_facts: list[FactRecord] = []
    if absent_screening_mode == "auto_t0_t1_screen":
        print(f"[Pass 1] Auto-screening Donor recall on POOL_TEST (n={len(pool_test_all)}) T0 -> T1...")
        d_pass_t0 = screen_model_recall_batched(
            donor_model,
            tok_A,
            pool_test_all,
            template="T0",
            max_new_tokens=max_new_tokens,
            batch_size=max(args.batch_size, 32),
            device=device,
        )
        d_t0_facts = [f for f in pool_test_all if d_pass_t0.get(f.fact_id, False)]
        d_pass_t1 = screen_model_recall_batched(
            donor_model,
            tok_A,
            d_t0_facts,
            template="T1",
            max_new_tokens=max_new_tokens,
            batch_size=max(args.batch_size, 32),
            device=device,
        )
        donor_known_t0_t1_facts = [f for f in d_t0_facts if d_pass_t1.get(f.fact_id, False)]
        absent_candidates_for_donor = donor_known_t0_t1_facts
        print(
            f"[Pass 1] Donor recall: T0={len(d_t0_facts)}/{len(pool_test_all)}, "
            f"T0&T1={len(donor_known_t0_t1_facts)}"
        )

    # Deduplicated union of ALL facts needed from Donor A in ONE single batched extraction pass!
    union_donor_fids = sorted(
        fit_fids_set
        | test_fids_set
        | human_2tok_fids
        | {f.fact_id for f in absent_candidates_for_donor}
    )
    union_donor_facts = [fact_by_id[fid] for fid in union_donor_fids]
    print(f"[Pass 1] Extracting Donor A L{l_A} states in ONE batched pass (n_union={len(union_donor_facts)})...")
    donor_ext = extract_layer_states_single_pass(
        donor_model,
        tok_A,
        union_donor_facts,
        l_A,
        fit_fact_ids=fit_fids_set,
        test_fact_ids=test_fids_set,
        template="T0",
        batch_size=args.batch_size,
        device=device,
        top_n_e15=512,
    )
    print(
        f"[Pass 1] Donor A extraction done in {donor_ext['elapsed_sec']:.2f}s | "
        f"identity_err={donor_ext['identity_check']['h_mid_plus_d_mlp_eq_h_out_max_abs_err']:.2e} | "
        f"branch_rel_err={donor_ext['identity_check']['h_mid_plus_branch_eq_h_out_rel_err']:.2e}"
    )

    # STRICT 1-MODEL VRAM HYGIENE: Destroy Donor A BEFORE loading Recipient B!
    del donor_adapter
    _release_model(donor_model)
    del donor_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    print("[Pass 1 -> Pass 2] Donor A freed from GPU/RAM.")

    # ------------------------------------------------------------------
    # 3. PASS 2: Load Recipient B ONLY -> Extract States + Screen Absent
    # ------------------------------------------------------------------
    print(f"[Pass 2] Loading Recipient B ({args.recipient})...")
    if args.dryrun_synthetic:
        recip_model: nn.Module = SyntheticCausalLM(
            vocab_size=tok_B.vocab_size,
            hidden_size=40,
            intermediate_size=96,
            num_layers=6,
            num_heads=4,
            seed_tag=f"v4_recip_{args.seed}",
        ).to(device=device, dtype=syn_dtype)
    else:
        recip_model = _load_hf_causal_lm(args.recipient, device=device, dtype_str=args.hf_dtype)

    union_recip_fids = sorted(fit_fids_set | test_fids_set | human_2tok_fids)
    union_recip_facts = [fact_by_id[fid] for fid in union_recip_fids]
    print(f"[Pass 2] Extracting Recipient B L{l_B} states in ONE batched pass (n_union={len(union_recip_facts)})...")
    recip_ext = extract_layer_states_single_pass(
        recip_model,
        tok_B,
        union_recip_facts,
        l_B,
        fit_fact_ids=fit_fids_set,
        test_fact_ids=test_fids_set,
        template="T0",
        batch_size=args.batch_size,
        device=device,
        top_n_e15=512,
    )
    print(
        f"[Pass 2] Recipient B extraction done in {recip_ext['elapsed_sec']:.2f}s | "
        f"identity_err={recip_ext['identity_check']['h_mid_plus_d_mlp_eq_h_out_max_abs_err']:.2e} | "
        f"branch_rel_err={recip_ext['identity_check']['h_mid_plus_branch_eq_h_out_rel_err']:.2e}"
    )

    # Resolve final `absent_facts` for EXP-2 causal eval
    absent_facts: list[FactRecord] = []
    if not args.skip_causal_absent:
        if absent_screening_mode == "auto_t0_t1_screen":
            print(f"[Pass 2] Auto-screening Recipient recall on {len(donor_known_t0_t1_facts)} Donor-known facts...")
            r_pass_t0 = screen_model_recall_batched(
                recip_model,
                tok_B,
                donor_known_t0_t1_facts,
                template="T0",
                max_new_tokens=max_new_tokens,
                batch_size=max(args.batch_size, 32),
                device=device,
            )
            r_fail_t0_facts = [f for f in donor_known_t0_t1_facts if not r_pass_t0.get(f.fact_id, False)]
            r_pass_t1 = screen_model_recall_batched(
                recip_model,
                tok_B,
                r_fail_t0_facts,
                template="T1",
                max_new_tokens=max_new_tokens,
                batch_size=max(args.batch_size, 32),
                device=device,
            )
            auto_absent_pool = [f for f in r_fail_t0_facts if not r_pass_t1.get(f.fact_id, False)]
            absent_facts = _stratified_shuffle_cap(
                auto_absent_pool, min(int(args.n_absent), len(auto_absent_pool)), f"bs_abs_{args.seed}"
            )
            print(
                f"[Pass 2] Auto-screened TEST_TRULY_ABSENT: fail_T0={len(r_fail_t0_facts)}, "
                f"fail_T0&T1={len(auto_absent_pool)}, selected={len(absent_facts)}"
            )
        else:
            absent_facts = list(absent_candidates_for_donor)

    # ------------------------------------------------------------------
    # 4. Gather Matched Fit/Test Matrices & Run EXP-2 Frame Geometry + Planted Twin
    # ------------------------------------------------------------------
    def _gather(ext: Mapping[str, Any], key: str, fseq: Sequence[FactRecord]) -> torch.Tensor:
        fmap = ext["fid_to_row"]
        idx = torch.tensor([fmap[f.fact_id] for f in fseq], dtype=torch.long)
        return ext[key].index_select(0, idx)

    X_mid_A_fit = _gather(donor_ext, "h_mid", fit_facts)
    D_mlp_A_fit = _gather(donor_ext, "d_mlp", fit_facts)
    X_mid_B_fit = _gather(recip_ext, "h_mid", fit_facts)
    D_mlp_B_fit = _gather(recip_ext, "d_mlp", fit_facts)

    X_mid_A_test = _gather(donor_ext, "h_mid", test_facts)
    D_mlp_A_test = _gather(donor_ext, "d_mlp", test_facts)
    X_mid_B_test = _gather(recip_ext, "h_mid", test_facts)
    D_mlp_B_test = _gather(recip_ext, "d_mlp", test_facts)

    print("[EXP-2] Running Planted-Twin positive controls...")
    planted_twin_res = run_planted_twin_positive_controls(
        X_mid_A_fit, X_mid_B_fit, D_mlp_A_fit, D_mlp_B_fit,
        X_mid_A_test, X_mid_B_test, D_mlp_A_test, D_mlp_B_test,
        seed=args.seed,
        device=linalg_dev,
    )
    print(
        f"[EXP-2] Planted-Twin PASS: square min_tr={planted_twin_res['square_dA']['min_pairwise_trace']:.6f}, "
        f"matched_dims min_tr={planted_twin_res['matched_dims']['min_pairwise_trace']:.6f}"
    )

    print("[EXP-2] Computing full real held-out frame geometry (R_mid, R_out, R_delta, R_joint, split-half, top-PC, PA)...")
    geom_real = compute_frame_geometry(
        X_mid_A_fit, X_mid_B_fit, D_mlp_A_fit, D_mlp_B_fit,
        X_mid_A_test, X_mid_B_test, D_mlp_A_test, D_mlp_B_test,
        seed=args.seed, compute_extended=True, device=linalg_dev,
    )
    g_sum = geom_real["summary"]
    tr_g = g_sum["pairwise_normalized_traces"]
    hc_g = g_sum["heldout_test_cosines"]
    print(
        f"[EXP-2 Geometry | {g_sum['elapsed_sec']:.2f}s] "
        f"<R_mid, R_delta>={tr_g['R_mid']['R_delta']:.4f} | "
        f"<R_mid, R_joint>={tr_g['R_mid']['R_joint']:.4f} | "
        f"<R_delta, R_joint>={tr_g['R_delta']['R_joint']:.4f} | "
        f"rho_cent: R_mid={hc_g['R_mid']['rho_cent_delta']['mean']:.4f}, "
        f"R_delta={hc_g['R_delta']['rho_cent_delta']['mean']:.4f}, "
        f"R_joint={hc_g['R_joint']['rho_cent_delta']['mean']:.4f} | "
        f"kappa_mid: R_mid={hc_g['R_mid']['kappa_mid_centered']['mean']:.4f}, "
        f"R_joint={hc_g['R_joint']['kappa_mid_centered']['mean']:.4f}"
    )
    atomic_save_npz(out_dir / "exp2_geometry.npz", geom_real["npz"])

    # ------------------------------------------------------------------
    # 5. EXP-1a: E1.5 Under R_out/R_mid/R_delta (Raw & Demeaned) + Activation Matching
    # ------------------------------------------------------------------
    # Reorder a_test_sel matrices cleanly to exact `test_facts` order!
    def _align_test_acts(ext: Mapping[str, Any], key: str) -> torch.Tensor:
        order_map = {fid: i for i, fid in enumerate(ext["test_fids_ordered"])}
        idx = torch.tensor([order_map[f.fact_id] for f in test_facts], dtype=torch.long)
        return ext[key].index_select(0, idx)

    donor_a_test_by_crit = {
        "raw_active_energy": _align_test_acts(donor_ext, "a_test_sel_raw"),
        "rel_centered_active_energy": _align_test_acts(donor_ext, "a_test_sel_rel"),
    }
    recip_a_test_by_crit = {
        "raw_active_energy": _align_test_acts(recip_ext, "a_test_sel_raw"),
        "rel_centered_active_energy": _align_test_acts(recip_ext, "a_test_sel_rel"),
    }

    print("[EXP-1a] Running E1.5 (R_out, R_mid, R_delta x raw/rel_centered x raw/demeaned) + activation matching...")
    exp1a_summary, exp1a_npz = run_exp1a_e15_and_act_matching(
        w_down_A=donor_ext["w_down_eff"],
        w_down_B=recip_ext["w_down_eff"],
        donor_energies={
            "raw_active_energy": donor_ext["raw_active_energy"],
            "rel_centered_active_energy": donor_ext["rel_centered_active_energy"],
        },
        recip_energies={
            "raw_active_energy": recip_ext["raw_active_energy"],
            "rel_centered_active_energy": recip_ext["rel_centered_active_energy"],
        },
        donor_a_test_by_crit=donor_a_test_by_crit,
        recip_a_test_by_crit=recip_a_test_by_crit,
        test_relations=[f.relation for f in test_facts],
        maps_by_name={
            "R_out": geom_real["maps"]["R_out"],
            "R_mid": geom_real["maps"]["R_mid"],
            "R_delta": geom_real["maps"]["R_delta"],
        },
        pm_rand=geom_real["maps"]["R_rand"],
        l_A=l_A,
        l_B=l_B,
        top_n=512,
        n_q_draws=5,
        n_boot=min(n_boot, 1000),
        seed=args.seed,
    )
    atomic_save_npz(out_dir / "exp1_metrics.npz", exp1a_npz)
    e15_raw_rdel = exp1a_summary["wdown_e15"]["raw_active_energy"]["modes"]["raw_columns"]["R_delta"]["excess_vs_Q_nb"]
    e15_dem_rdel = exp1a_summary["wdown_e15"]["raw_active_energy"]["modes"]["column_demeaned"]["R_delta"]["excess_vs_Q_nb"]
    am_raw = exp1a_summary["activation_correlation_matching"]["raw_active_energy"]["raw_activations"]["delta_vs_Q_std"]
    print(
        f"[EXP-1a | {exp1a_summary['elapsed_sec']:.2f}s] "
        f"E1.5(R_delta) dHung raw={e15_raw_rdel['delta_hungarian']:+.5f}, dem={e15_dem_rdel['delta_hungarian']:+.5f} | "
        f"ActMatch dHung vs Q_std={am_raw['hungarian_mean_abs_r']:+.5f}"
    )

    # ------------------------------------------------------------------
    # 6. EXP-1b: Matched 2-BPE-Token Human-Subject Spectral Test (H_KG4)
    # ------------------------------------------------------------------
    print("[EXP-1b] Running matched 2-BPE-token human-subject spectral test...")
    exp1b_summary = run_exp1b_matched_2tok_spectral(
        facts=all_facts,
        human_2tok_info=human_2tok_info,
        h_out_A=donor_ext["h_out"],
        fid_to_row_A=donor_ext["fid_to_row"],
        h_out_B=recip_ext["h_out"],
        fid_to_row_B=recip_ext["fid_to_row"],
        n_draws=20,
        n_boot_pooled=n_boot_e1b,
        n_perm_pooled=n_perm_e1b,
        seed=args.seed,
        device=linalg_dev,
    )
    inter_pt = exp1b_summary["splits"]["POOL_TEST"]["intersection_2tok"]
    if inter_pt.get("available"):
        rp = inter_pt["exact_permutation_relation_level"]["r_eff_avg"]
        pp = inter_pt["pooled_fact_level_permutation"].get("r_eff_avg", {})
        print(
            f"[EXP-1b | {exp1b_summary['elapsed_sec']:.2f}s] POOL_TEST intersection_2tok (n_sub={inter_pt['n_sub_matched']}): "
            f"counts={inter_pt['counts_by_relation']} | rel_perm diff={rp.get('diff')} (p={rp.get('p_value')}) | "
            f"fact_perm diff={pp.get('obs_diff_s1_minus_s2')} (p={pp.get('p_value')})"
        )

    # ------------------------------------------------------------------
    # 7. EXP-2 Causal Suite: Runtime Hook Parity + 8 Arms on T0 & T1
    # ------------------------------------------------------------------
    hook_verify_res: dict[str, Any] = {"skipped": True}
    causal_summary: dict[str, Any] = {"skipped": True}

    if not args.skip_causal_absent and absent_facts:
        print(f"[EXP-2 Causal] Verifying PreMlpBypassKeySwapHook & PosGatedCenteredMlpReplaceHook identity parity (<1e-5)...")
        hook_verify_res = verify_causal_hooks_runtime(
            recip_model, tok_B, absent_facts[0], l_B, device=device
        )
        print(
            f"[EXP-2 Causal] Hook parity PASS: "
            f"K3_bypass_ident={hook_verify_res['k3_bypass_identity_max_logit_diff']:.2e}, "
            f"K2_ident={hook_verify_res['k2_pos_gated_identity_max_logit_diff']:.2e}, "
            f"off_pos_drift={hook_verify_res['k2_pos_gated_off_pos_max_drift']:.2e}, "
            f"kv_cache={hook_verify_res['kv_cache_decode_verified']}"
        )

        x_A_absent = _gather(donor_ext, "h_mid", absent_facts)
        h_out_A_absent = _gather(donor_ext, "h_out", absent_facts)

        print(
            f"[EXP-2 Causal] Evaluating all {len(CAUSAL_ARM_ORDER)} arms on T0 & T1 "
            f"(n_absent={len(absent_facts)}, max_new_tokens={max_new_tokens})..."
        )
        causal_summary, npz_causal, causal_samples = run_exp2_causal_suite(
            recip_model=recip_model,
            tok_B=tok_B,
            absent_facts=absent_facts,
            high_purity_ids=high_purity_ids,
            x_A_absent=x_A_absent,
            h_out_A_absent=h_out_A_absent,
            donor_mlp_weights=donor_mlp_weights,
            maps=geom_real["maps"],
            l_B=l_B,
            max_new_tokens=max_new_tokens,
            batch_size=args.batch_size,
            device=device,
            use_kv_cache=bool(hook_verify_res["kv_cache_decode_verified"]),
            n_boot=n_boot,
            seed=args.seed,
        )
        atomic_save_npz(out_dir / "exp2_causal_per_fact.npz", npz_causal)
        atomic_write_jsonl(samples_dir / "exp2_causal_samples.jsonl", [_sanitize_json(s) for s in causal_samples])
        for tmpl in ("T0", "T1"):
            arms_t = causal_summary["by_template"][tmpl]["arms"]
            line = " | ".join(
                f"{a}:{100.0 * arms_t[a]['overall']['clean_no_bcd']:.1f}%" for a in CAUSAL_ARM_ORDER
            )
            print(f"[EXP-2 Causal {tmpl} Clean -[B+C+D]] {line}")
    elif not args.skip_causal_absent and not absent_facts:
        causal_summary = {"skipped": False, "n_absent": 0, "reason": "zero_absent_facts_found"}
        print("[EXP-2 Causal] WARNING: 0 TEST_TRULY_ABSENT facts found after screening!")

    # Clean up recipient model at end
    _release_model(recip_model)
    del recip_model
    gc.collect()

    # ------------------------------------------------------------------
    # 8. Persist Master Strict JSON Summary
    # ------------------------------------------------------------------
    master_summary = {
        "config": {
            "donor": args.donor,
            "recipient": args.recipient,
            "l_a": int(l_A),
            "l_b": int(l_B),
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
            "max_new_tokens": int(max_new_tokens),
            "batch_size": int(args.batch_size),
            "skip_causal_absent": bool(args.skip_causal_absent),
            "dryrun_synthetic": bool(args.dryrun_synthetic),
            "dryrun_dtype": str(args.dryrun_dtype),
            "seed": int(args.seed),
            "n_boot": int(n_boot),
            "device": str(device),
            "linalg_device": str(linalg_dev),
            "hf_dtype": str(args.hf_dtype),
            "total_elapsed_sec": round(time.perf_counter() - t_global, 3),
        },
        "data_drop_report": data_pack["drop_report"],
        "verification": {
            "donor_extraction_identity": donor_ext["identity_check"],
            "recipient_extraction_identity": recip_ext["identity_check"],
            "planted_twin_positive_controls": planted_twin_res,
            "causal_hooks_runtime_parity": hook_verify_res,
        },
        "exp1a": exp1a_summary,
        "exp1b": exp1b_summary,
        "exp2_geometry": geom_real["summary"],
        "exp2_causal": causal_summary,
    }
    summary_path = atomic_write_json(out_dir / "v4_exp12_summary.json", _sanitize_json(master_summary))
    print(f"[v4_exp12] DONE in {master_summary['config']['total_elapsed_sec']:.2f}s -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
