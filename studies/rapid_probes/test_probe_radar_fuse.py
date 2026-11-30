"""Gate-2 CPU unit tests for Probe 1 (`Plato-Radar` + `Plato-Fuse`).

Verifies:
  1. Exact identity parity when `alpha = 0.0` (`max_abs_logit_diff == 0.0`) across
     `p_subj`, `t_ans` (positive and `-1`), `dual`, mixed per-sample batches, and fp32/bf16.
  2. Exact planted-rotation recovery (`donor = Q @ target`, both square d_A=d_B and
     rectangular semi-orthogonal d_A > d_B) -> `d_plat < 1e-4`, `ang_plat < 1e-4`,
     `kl_plat_tans < 1e-5`, and `Plato-Fuse` matches intact logits & generations.
  3. Decode-step KV guard (`seq_len == 1` untouched for `p_subj`, `t_ans = T-1`, `t_ans = -1`,
     and `dual`, plus non-cache `-1` guard and `seq_len <= pos` guard).
  4. Within-relation fixed-point-free derangement & relation-stratified subsampling invariants.
  5. Full `--dryrun-synthetic --device cpu --dtype float32` end-to-end execution producing
     valid JSON + strict `\\n`-only JSONL with zero NaN/Inf, zero subject overlap, non-degenerate
     UQ/entropy/CMP/CME metrics, and complete Part A + Part B schemas.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch

from studies.keygraft.dryrun import SyntheticCausalLM, SyntheticSpaceTokenizer
from studies.keygraft.lib.align import fit_procrustes, map_key
from studies.keygraft.lib.data import (
    ALL_RELATIONS,
    assert_zero_subject_overlap,
    make_synthetic_popqa_fixture,
    read_jsonl_strict,
)
from studies.keygraft.lib.models import (
    build_planted_rotated_twin,
    inspect_model,
    sample_haar_orthogonal,
)
from studies.keygraft.lib.stats import sha256_seed
from studies.rapid_probes.probe_radar_fuse import (
    ALPHA_GRID,
    DEPTH_FRACS,
    BlendIntervention,
    MultiSiteSoftBlendHook,
    _decode_tokens_clean,
    _safe_delong_paired,
    build_aligned_prompts_and_positions,
    build_arg_parser,
    build_shared_50way_candidate_pools,
    capture_states_and_uq_batch,
    compute_geometric_discrepancies_fp32,
    compute_kl_plat_tans_batch,
    compute_text_disagree,
    fit_l2_logistic_fp64,
    fit_within_relation_shuffled_procrustes,
    greedy_generate_equal_len_batch,
    main,
    make_within_relation_derangement,
    oof_l2_logistic_fp64,
    predict_l2_logistic_fp64,
    resolve_depth_layers,
    score_cmp_cme_batch,
    stratified_subsample,
)


def _assert_all_finite_recursive(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite_recursive(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_all_finite_recursive(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"


# ---------------------------------------------------------------------------
# 1. Exact Identity Parity When alpha = 0.0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_alpha_zero_exact_identity_parity(dtype: torch.dtype) -> None:
    """alpha = 0.0 MUST produce max_abs_logit_diff == 0.0 bit-for-bit across all sites & dtypes."""
    model = SyntheticCausalLM(
        vocab_size=64, hidden_size=24, intermediate_size=48, num_layers=6, num_heads=4, seed_tag="id_t1"
    ).to(dtype=dtype).eval()
    adapter = inspect_model(model, warn_on_post_norm=False)

    gen = torch.Generator(device="cpu").manual_seed(sha256_seed("alpha0_inp"))
    inp = torch.randint(3, 64, (4, 10), generator=gen, dtype=torch.long)
    big_target = torch.randn((4, 24), generator=gen, dtype=torch.float32) * 50.0

    with torch.no_grad():
        base_logits = model(inp).logits.float()

        # p_subj, t_ans (explicit positive), t_ans (-1), dual (distinct layers), dual (same layer)
        cases = [
            ("p_subj", [BlendIntervention(2, [3, 4, 2, 5], big_target, alpha=0.0)]),
            ("t_ans_pos", [BlendIntervention(4, [9, 9, 9, 9], big_target, alpha=0.0)]),
            ("t_ans_neg1", [BlendIntervention(4, -1, big_target, alpha=0.0)]),
            (
                "dual_diff_layers",
                [
                    BlendIntervention(2, [3, 4, 2, 5], big_target, alpha=0.0),
                    BlendIntervention(4, [9, 9, 9, 9], big_target, alpha=0.0),
                ],
            ),
            (
                "dual_same_layer",
                [
                    BlendIntervention(3, [3, 4, 2, 5], big_target, alpha=0.0),
                    BlendIntervention(3, [9, 9, 9, 9], big_target, alpha=0.0),
                ],
            ),
            (
                "tensor_all_zero",
                [BlendIntervention(2, [3, 4, 2, 5], big_target, alpha=torch.zeros(4))],
            ),
        ]

        for name, ivs in cases:
            with MultiSiteSoftBlendHook(adapter, ivs, kv_cache_safe=True) as hook:
                hooked_logits = model(inp).logits.float()
            max_diff = float((hooked_logits - base_logits).abs().max().item())
            assert max_diff == 0.0, f"{name} ({dtype}) had max_abs_logit_diff={max_diff} != 0.0"
            assert hook.n_patched_calls == 0
            assert hook.n_zero_alpha_noop >= 1

        # Mixed per-sample alpha: rows 0 & 2 have alpha=0.0 (exact 0.0 diff), rows 1 & 3 have alpha=0.5 (changed)
        mixed_alpha = torch.tensor([0.0, 0.5, 0.0, 0.5], dtype=torch.float32)
        with MultiSiteSoftBlendHook(
            adapter,
            [BlendIntervention(2, [3, 4, 2, 5], big_target, alpha=mixed_alpha)],
            kv_cache_safe=True,
        ):
            mixed_logits = model(inp).logits.float()
        diff_zero_rows = float((mixed_logits[[0, 2]] - base_logits[[0, 2]]).abs().max().item())
        diff_active_rows = float((mixed_logits[[1, 3]] - base_logits[[1, 3]]).abs().max().item())
        assert diff_zero_rows == 0.0, f"Zero-alpha rows in mixed batch drifted by {diff_zero_rows}"
        assert diff_active_rows > 1e-2, f"Active-alpha rows did not change (diff={diff_active_rows})"


# ---------------------------------------------------------------------------
# 2. Exact Planted-Rotation Recovery (Square & Rectangular Semi-Orthogonal)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pad_extra_dim", [0, 8])
def test_planted_rotation_recovery_radar_and_fuse(pad_extra_dim: int) -> None:
    """donor = Q @ target MUST recover d_plat < 1e-4, ang_plat < 1e-4, kl < 1e-5, and intact Fuse parity."""
    d_B = 24
    d_A = d_B + pad_extra_dim
    vocab_size = 96

    target = SyntheticCausalLM(
        vocab_size=vocab_size,
        hidden_size=d_B,
        intermediate_size=48,
        num_layers=6,
        num_heads=4,
        seed_tag=f"planted_tgt_{pad_extra_dim}",
    ).float().eval()

    q_semi = sample_haar_orthogonal(d_A, d_B, seed=("planted_Q", pad_extra_dim))
    donor = build_planted_rotated_twin(
        target, q_semi, pad_extra_dim=pad_extra_dim, keep_fp32=True
    ).eval()

    ad_A = inspect_model(donor, warn_on_post_norm=False)
    ad_B = inspect_model(target, warn_on_post_norm=False)
    layers_A = resolve_depth_layers(ad_A.n_layers, DEPTH_FRACS)
    layers_B = resolve_depth_layers(ad_B.n_layers, DEPTH_FRACS)

    # Build 64 fit prompts + 16 test prompts (full-rank > d_A)
    gen = torch.Generator(device="cpu").manual_seed(sha256_seed("planted_prompts", pad_extra_dim))
    n_fit, n_test = 64, 16
    seq_len = 9

    class _DummyFact:
        def __init__(self, fid: str, rel: str) -> None:
            self.fact_id = fid
            self.relation = rel

    fit_facts = [_DummyFact(f"fit_{i}", ALL_RELATIONS[i % 4]) for i in range(n_fit)]
    test_facts = [_DummyFact(f"test_{i}", ALL_RELATIONS[i % 4]) for i in range(n_test)]
    prompt_meta: dict[str, dict[str, Any]] = {}
    for rec in fit_facts + test_facts:
        toks = torch.randint(3, vocab_size, (seq_len,), generator=gen, dtype=torch.long).tolist()
        p_subj = 4
        t_ans = seq_len - 1
        prompt_meta[rec.fact_id] = {
            "A": {"p_ids": toks, "p_subj": p_subj, "t_ans": t_ans},
            "B": {"p_ids": toks, "p_subj": p_subj, "t_ans": t_ans},
        }

    dev = torch.device("cpu")
    fit_A = capture_states_and_uq_batch(
        donor, ad_A, fit_facts, prompt_meta, model_key="A", layer_indices=layers_A, batch_size=16, device=dev
    )
    fit_B = capture_states_and_uq_batch(
        target, ad_B, fit_facts, prompt_meta, model_key="B", layer_indices=layers_B, batch_size=16, device=dev
    )
    test_A = capture_states_and_uq_batch(
        donor, ad_A, test_facts, prompt_meta, model_key="A", layer_indices=layers_A, batch_size=16, device=dev
    )
    test_B = capture_states_and_uq_batch(
        target, ad_B, test_facts, prompt_meta, model_key="B", layer_indices=layers_B, batch_size=16, device=dev
    )

    fit_rels = [f.relation for f in fit_facts]
    phi_subj, phi_tans, shuf_subj, shuf_tans = [], [], [], []
    for k in range(len(DEPTH_FRACS)):
        phi_subj.append(fit_procrustes(fit_A["h_subj"][k], fit_B["h_subj"][k], device="cpu"))
        phi_tans.append(fit_procrustes(fit_A["h_tans"][k], fit_B["h_tans"][k], device="cpu"))
        shuf_subj.append(
            fit_within_relation_shuffled_procrustes(
                fit_A["h_subj"][k], fit_B["h_subj"][k], fit_rels, seed=42, tag=f"ps_{k}", device="cpu"
            )
        )
        shuf_tans.append(
            fit_within_relation_shuffled_procrustes(
                fit_A["h_tans"][k], fit_B["h_tans"][k], fit_rels, seed=42, tag=f"pt_{k}", device="cpu"
            )
        )

    geom_subj = compute_geometric_discrepancies_fp32(test_A["h_subj"], test_B["h_subj"], phi_subj, shuf_subj)
    geom_tans = compute_geometric_discrepancies_fp32(test_A["h_tans"], test_B["h_tans"], phi_tans, shuf_tans)

    # Exact geometric recovery (< 1e-4) vs shuffled_R control (>> 0.1)
    assert float(geom_subj["d_plat"].max()) < 1e-4, f"d_plat_subj max={geom_subj['d_plat'].max()}"
    assert float(geom_tans["d_plat"].max()) < 1e-4, f"d_plat_tans max={geom_tans['d_plat'].max()}"
    assert float(geom_subj["ang_plat"].max()) < 1e-4, f"ang_plat_subj max={geom_subj['ang_plat'].max()}"
    assert float(geom_tans["ang_plat"].max()) < 1e-4, f"ang_plat_tans max={geom_tans['ang_plat'].max()}"
    assert float(geom_subj["shuf_ang_plat"].mean()) > 0.25, "shuffled_R control unexpectedly small"
    assert float(geom_tans["shuf_ang_plat"].mean()) > 0.25, "shuffled_R control unexpectedly small"

    # Pre-generation causal KL at t_ans (< 1e-5)
    kl_rot, kl_shuf = compute_kl_plat_tans_batch(
        target,
        ad_B,
        test_facts,
        prompt_meta,
        h_hat_tans_by_frac=geom_tans["h_hat_rot"],
        layer_indices_B=layers_B,
        batch_size=16,
        device=dev,
        h_shuf_tans_by_frac=geom_tans["h_hat_shuf"],
    )
    assert kl_shuf is not None
    assert float(kl_rot.max()) < 1e-5, f"Planted kl_plat_tans max={kl_rot.max()} >= 1e-5"
    assert float(kl_shuf.mean()) > float(kl_rot.mean()) * 100.0 + 1e-3

    # Plato-Fuse parity at p_subj, t_ans, and dual across alphas -> matches intact target!
    inp_test = torch.tensor(
        [prompt_meta[f.fact_id]["B"]["p_ids"] for f in test_facts], dtype=torch.long
    )
    with torch.no_grad():
        intact_logits = target(inp_test).logits.float()
        intact_gen = greedy_generate_equal_len_batch(
            target, inp_test, max_new_tokens=4, pad_token_id=0
        )

        l_s = layers_B[1]
        l_t = layers_B[4]
        for alpha in (0.0, 0.35, 0.5, 1.0):
            ivs_dual = [
                BlendIntervention(l_s, [4] * n_test, geom_subj["h_hat_rot"][1], alpha=alpha),
                BlendIntervention(l_t, [seq_len - 1] * n_test, geom_tans["h_hat_rot"][4], alpha=alpha),
            ]
            with MultiSiteSoftBlendHook(ad_B, ivs_dual, kv_cache_safe=True):
                fuse_logits = target(inp_test).logits.float()
            max_diff = float((fuse_logits - intact_logits).abs().max().item())
            assert max_diff < 1e-3, f"Planted Plato-Fuse dual alpha={alpha} diff={max_diff} >= 1e-3"

            with MultiSiteSoftBlendHook(ad_B, ivs_dual, kv_cache_safe=True):
                fuse_gen = greedy_generate_equal_len_batch(
                    target, inp_test, max_new_tokens=4, pad_token_id=0
                )
            assert fuse_gen == intact_gen, f"Planted Plato-Fuse gen mismatch at alpha={alpha}"


# ---------------------------------------------------------------------------
# 3. Decode-Step KV Guard (`seq_len == 1` Untouched)
# ---------------------------------------------------------------------------


def test_decode_step_kv_guard() -> None:
    """seq_len == 1 decode steps MUST remain completely untouched across p_subj, t_ans, -1, and dual."""
    model = SyntheticCausalLM(
        vocab_size=64, hidden_size=24, intermediate_size=48, num_layers=6, num_heads=4, seed_tag="kv_guard"
    ).eval()
    adapter = inspect_model(model, warn_on_post_norm=False)

    gen = torch.Generator(device="cpu").manual_seed(sha256_seed("kv_guard_inp"))
    prefill_ids = torch.randint(3, 64, (2, 8), generator=gen, dtype=torch.long)
    decode_1tok = torch.randint(3, 64, (2, 1), generator=gen, dtype=torch.long)
    short_4tok = torch.randint(3, 64, (2, 4), generator=gen, dtype=torch.long)
    extended_9tok = torch.cat([prefill_ids, decode_1tok], dim=1)
    huge_target = torch.full((2, 24), 100.0, dtype=torch.float32)

    with torch.no_grad():
        base_prefill = model(prefill_ids).logits.float()
        base_decode1 = model(decode_1tok).logits.float()
        base_short4 = model(short_4tok).logits.float()
        base_ext9 = model(extended_9tok).logits.float()

        # 3a. Direct seq_len == 1 calls across p_subj, explicit t_ans, -1, and dual -> ALL untouched
        for label, ivs in (
            ("p_subj", [BlendIntervention(2, [3, 4], huge_target, alpha=1.0)]),
            ("t_ans_pos", [BlendIntervention(4, [7, 7], huge_target, alpha=1.0)]),
            ("t_ans_neg1", [BlendIntervention(4, -1, huge_target, alpha=1.0)]),
            (
                "dual_neg1",
                [
                    BlendIntervention(2, [3, 4], huge_target, alpha=1.0),
                    BlendIntervention(4, -1, huge_target, alpha=1.0),
                ],
            ),
        ):
            with MultiSiteSoftBlendHook(adapter, ivs, kv_cache_safe=True) as hook:
                out_1 = model(decode_1tok).logits.float()
            assert float((out_1 - base_decode1).abs().max().item()) == 0.0, f"{label} corrupted seq_len=1"
            assert hook.n_patched_calls == 0
            assert hook.n_skipped_decode_calls >= 1

        # 3b. Simulated KV-cache 2-step sequence: prefill (T=8) patches, then decode (T=1) untouched!
        for label, ivs in (
            ("t_ans_pos_kv", [BlendIntervention(4, [7, 7], huge_target, alpha=1.0)]),
            ("t_ans_neg1_kv", [BlendIntervention(4, -1, huge_target, alpha=1.0)]),
            (
                "dual_kv",
                [
                    BlendIntervention(2, [3, 4], huge_target, alpha=1.0),
                    BlendIntervention(4, -1, huge_target, alpha=1.0),
                ],
            ),
        ):
            with MultiSiteSoftBlendHook(adapter, ivs, kv_cache_safe=True) as hook:
                out_pre = model(prefill_ids).logits.float()
                patched_after_pre = hook.n_patched_calls
                out_dec = model(decode_1tok).logits.float()
            assert float((out_pre - base_prefill).abs().max().item()) > 1.0, f"{label} failed to patch prefill"
            assert patched_after_pre == len(ivs)
            assert float((out_dec - base_decode1).abs().max().item()) == 0.0, f"{label} corrupted KV decode step"
            assert hook.n_patched_calls == patched_after_pre
            assert hook.n_skipped_decode_calls >= len(ivs)

        # 3c. Negative index (-1) NEVER slides onto newly generated token in non-KV-cache T=9 step
        with MultiSiteSoftBlendHook(
            adapter, [BlendIntervention(4, -1, huge_target, alpha=1.0)], kv_cache_safe=True
        ) as hook:
            _ = model(prefill_ids)
            out_ext9 = model(extended_9tok).logits.float()
        assert float((out_ext9 - base_ext9).abs().max().item()) == 0.0
        assert hook.n_patched_calls == 1
        assert hook.n_skipped_decode_calls == 1

        # 3d. hidden.shape[1] <= pos guard (pos=5, seq_len=4 -> untouched)
        with MultiSiteSoftBlendHook(
            adapter, [BlendIntervention(2, [5, 5], huge_target, alpha=1.0)], kv_cache_safe=True
        ) as hook:
            out_short = model(short_4tok).logits.float()
        assert float((out_short - base_short4).abs().max().item()) == 0.0
        assert hook.n_patched_calls == 0
        assert hook.n_skipped_decode_calls == 1


# ---------------------------------------------------------------------------
# 4. Within-Relation Derangement & Stratified Subsampling
# ---------------------------------------------------------------------------


def test_within_relation_derangement_and_stratification() -> None:
    rels = ["capital"] * 10 + ["author"] * 8 + ["sport"] * 5
    perm, meta = make_within_relation_derangement(rels, seed=42, tag="t_derang")
    assert len(perm) == len(rels)
    assert len(set(perm)) == len(rels)
    assert meta["n_fixed_points"] == 0
    assert meta["within_relation_frac"] == 1.0
    for i, p in enumerate(perm):
        assert p != i
        assert rels[p] == rels[i]

    # Singleton relation edge case still guarantees 0 fixed points
    rels_single = ["capital"] * 5 + ["rare_singleton"]
    perm_s, meta_s = make_within_relation_derangement(rels_single, seed=42, tag="t_single")
    assert meta_s["n_fixed_points"] == 0
    assert all(p != i for i, p in enumerate(perm_s))

    # Relation-stratified subsampling never head-slices into 1-2 relations
    records = make_synthetic_popqa_fixture(n_per_relation=12)
    assert_zero_subject_overlap(records)
    fit_pool = [r for r in records if r.split == "POOL_FIT"]
    sub = stratified_subsample(fit_pool, target_n=32, seed=42, tag="t_strat")
    assert len(sub) == 32
    represented_rels = {r.relation for r in sub}
    assert len(represented_rels) == len(ALL_RELATIONS), (
        f"Expected all {len(ALL_RELATIONS)} relations represented, got {len(represented_rels)}"
    )


# ---------------------------------------------------------------------------
# 5. Full End-to-End --dryrun-synthetic Execution (CPU fp32 & bf16)
# ---------------------------------------------------------------------------


def test_dryrun_synthetic_end_to_end_cpu(tmp_path: Path) -> None:
    """Full `--dryrun-synthetic --device cpu --dtype float32` runs cleanly with zero NaN/Inf."""
    out_dir = tmp_path / "radar_fuse_out"
    summary = main(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--out-dir",
            str(out_dir),
            "--seed",
            "42",
        ]
    )

    summary_path = out_dir / "radar_fuse_summary.json"
    per_fact_path = out_dir / "radar_fuse_per_fact.jsonl"
    assert summary_path.is_file()
    assert per_fact_path.is_file()

    # Load from disk to verify strict JSON & strict '\n'-only JSONL roundtrip
    disk_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = read_jsonl_strict(per_fact_path)
    assert len(rows) == disk_summary["dataset"]["selected_split_counts"]["POOL_TEST"]
    assert len(rows) > 0

    # Zero NaN/Inf anywhere in summary or per-fact JSONL
    _assert_all_finite_recursive(disk_summary, "summary")
    _assert_all_finite_recursive(rows, "per_fact")

    # Zero subject overlap, full relation stratification, unseen-in-fit coverage
    assert disk_summary["dataset"]["zero_subject_overlap_verified"] is True
    assert len(disk_summary["dataset"]["test_relation_counts"]) == len(ALL_RELATIONS)
    assert disk_summary["dataset"]["test_ans_unseen_in_fit"] > 0

    # Alpha=0 exact identity verified
    assert disk_summary["part_b_fuse"]["alpha0_identity_verified"] is True
    assert disk_summary["part_b_fuse"]["alpha0_max_abs_logp_diff"] == 0.0

    # Non-degenerate UQ/entropy/CMP/CME/BB-LLR distributions (guards against precedence/zeroing bugs!)
    ent_B = np.array([r["entropy_B"] for r in rows], dtype=np.float64)
    cme_v = np.array([r["cme"] for r in rows], dtype=np.float64)
    cmp_v = np.array([r["cmp"] for r in rows], dtype=np.float64)
    bb_llr = np.array([r["bb_llr"] for r in rows], dtype=np.float64)
    assert float(ent_B.mean()) > 0.1 and float(ent_B.std()) > 0.1
    assert float(cme_v.mean()) > 0.1 and float(cme_v.std()) > 0.1
    assert float(cmp_v.mean()) > 0.1 and float(cmp_v.std()) > 0.1
    assert float(bb_llr.std()) > 0.05

    # OOF VAL calibration & empty CMP/CME logging verified
    assert disk_summary["part_a_radar"]["val_calibration"]["radar_combo_oof_folds"] == 5
    assert "cmp_cme_empty_gen" in disk_summary["part_a_radar"]

    # Part A completeness: all required slices, labels, baselines, paired DeLong + Holm tests
    part_a = disk_summary["part_a_radar"]["test_results"]
    for label_mode in ("clean_no_bcd", "raw"):
        assert label_mode in part_a
        for slice_name in ("ALL_TEST", "CONFIDENT_070", "CONFIDENT_050", "ANS_UNSEEN_IN_FIT"):
            sl = part_a[label_mode][slice_name]
            assert sl["n"] > 0
            assert sl["holm_family_size"] > 0
            for feat in (
                "radar_combo",
                "radar_full_combo",
                "uq_only_combo",
                "bb_2model_combo",
                "bb_plus_radar_combo",
                "bb_plus_radar_full_combo",
                "d_plat_subj_mean",
                "d_plat_tans_mean",
                "ang_plat_subj_mean",
                "ang_plat_tans_mean",
                "kl_plat_tans_mean",
                "shuf_radar_combo",
                "one_minus_max_prob_B",
                "entropy_B",
                "neg_logit_margin_B",
                "h_B_norm_tans_mean",
                "logit_lens_kl_B_mid55",
                "cmp",
                "cme",
                "bb_llr",
                "bb_llr_mean",
                "text_disagree",
                "one_minus_pA_Btok0",
            ):
                assert feat in sl["aurocs"]
            assert sl["aurocs"]["radar_combo"]["available"] is True
            for cmp_key in (
                "vs_entropy_B",
                "vs_one_minus_max_prob_B",
                "vs_uq_only_combo",
                "vs_cmp",
                "vs_bb_llr",
                "vs_bb_2model_combo",
                "vs_text_disagree",
            ):
                p_res = sl["paired_delong"]["radar_combo"][cmp_key]
                assert p_res["available"] is True
                assert p_res["p_holm"] is not None
                assert p_res["p_value"] <= p_res["p_holm"] + 1e-12 <= 1.0 + 1e-12
            # Carbon High exact nested M1_Plat vs M0_BB comparison
            m1_vs_m0 = sl["paired_delong"]["bb_plus_radar_combo"]["vs_bb_2model_combo"]
            assert m1_vs_m0["available"] is True
            assert m1_vs_m0["p_holm"] is not None

    # Part B completeness: 6-depth val sweep, full alpha grid, adaptive arms, baselines, 2x2 + McNemar
    part_b = disk_summary["part_b_fuse"]
    assert len(part_b["val_depth_sweep"]["p_subj"]) == len(DEPTH_FRACS)
    assert len(part_b["val_depth_sweep"]["t_ans"]) == len(DEPTH_FRACS)
    for site in ("p_subj", "t_ans", "dual"):
        for arm_kind in ("rot", "shuffled_R"):
            for alpha in ALPHA_GRID:
                entry = part_b["test_alpha_grid"][site][arm_kind][f"{alpha:.2f}"]
                c22 = entry["clean_no_bcd"]["contingency_2x2"]
                assert set(c22.keys()) == {"A1_B1", "A1_B0", "A0_B1", "A0_B0"}
                assert sum(c22[c]["n"] for c in c22) == len(rows)
                mcn = entry["clean_no_bcd"]["mcnemar"]
                assert "vs_standalone_B" in mcn
                assert "vs_standalone_A" in mcn
                assert "vs_routing_max_prob" in mcn
                assert "vs_routing_cal_entropy" in mcn
                if arm_kind == "rot":
                    assert "vs_shuffled_R" in mcn

    assert "adaptive_entropy" in part_b
    assert "adaptive_radar" in part_b
    o50 = part_b["baselines"]["oracle_50way_closed_set"]
    assert o50["closed_candidate_set_oracle"] is True
    assert o50["newline_terminated"] is True
    assert o50["min_n_cands"] >= 2
    assert "routing_raw_max_prob" in part_b["baselines"]
    assert "routing_val_cal_entropy" in part_b["baselines"]

    # Raw metal inspection fields present in every JSONL row
    required_row_fields = {
        "fact_id",
        "gold",
        "gen_A",
        "gen_B",
        "gen_fuse_best",
        "gen_shuf_best",
        "max_prob_B",
        "d_plat",
        "ang_plat",
        "cmp",
        "cme",
        "bb_llr",
        "bb_llr_mean",
        "bb_2model_combo",
        "bb_plus_radar_combo",
        "b_gen_empty_for_cmp",
        "n_cands",
        "ans_unseen_in_fit",
    }
    for r in rows:
        assert required_row_fields.issubset(r.keys())
        assert r["n_cands"] >= 2

    # Sanity-check fast dryrun budget (< 15s on CPU; target < 10s)
    assert summary["elapsed_sec"] < 15.0, f"Dryrun took {summary['elapsed_sec']:.2f}s"


def test_gate2_audit_remediations() -> None:
    """Directly verify all 7 Gate-2 audit fixes."""
    # 1. Default --n-fit bumped to 4500 & rank-deficient Procrustes truncates cleanly
    defaults = build_arg_parser().parse_args([])
    assert defaults.n_fit == 4500

    gen = torch.Generator(device="cpu").manual_seed(sha256_seed("rank_def_test"))
    za_small = torch.randn((12, 24), generator=gen, dtype=torch.float32)
    zb_small = torch.randn((12, 24), generator=gen, dtype=torch.float32)
    rels_small = ["capital"] * 6 + ["author"] * 6
    pm_rd = fit_within_relation_shuffled_procrustes(
        za_small, zb_small, rels_small, seed=42, tag="rd_test", device="cpu", truncate_to_sample_rank=True
    )
    assert pm_rd.metadata["is_sample_rank_deficient"] is True
    assert pm_rd.metadata["truncated_to_sample_rank"] is True
    assert pm_rd.rank == 11

    # 2. 5-fold OOF VAL logistic predictions differ genuinely from in-sample predictions
    rng = np.random.default_rng(123)
    X_v = rng.normal(size=(40, 4))
    y_v = (X_v[:, 0] + 0.5 * rng.normal(size=40) > 0.0).astype(np.int64)
    cal = fit_l2_logistic_fp64(X_v, y_v, l2_reg=1.0)
    insample = predict_l2_logistic_fp64(cal, X_v)
    oof = oof_l2_logistic_fp64(X_v, y_v, n_folds=5, l2_reg=1.0, seed=42)
    assert oof.shape == insample.shape
    assert np.all(np.isfinite(oof))
    assert float(np.max(np.abs(oof - insample))) > 1e-3

    # 3. Fair bidirectional text_disagree & clean_up_tokenization_spaces=False
    assert compute_text_disagree(" Paris", " Paris, France") == 0.0
    assert compute_text_disagree(" Paris, France", " Paris") == 0.0
    assert compute_text_disagree(" Paris", " London") == 1.0
    assert compute_text_disagree(" Mexico", " Mexico City") == 1.0

    seen_kwargs: dict[str, Any] = {}

    class _MockHFTokenizer:
        def decode(self, ids: Any, **kwargs: Any) -> str:
            seen_kwargs.update(kwargs)
            return " Paris"

    assert _decode_tokens_clean(_MockHFTokenizer(), [1, 2]) == " Paris"
    assert seen_kwargs.get("clean_up_tokenization_spaces") is False

    # 5. 50-way candidate pool skips prefix-conflicting distractors & appends '\n'
    records = make_synthetic_popqa_fixture(n_per_relation=10)
    f0 = [r for r in records if r.split == "POOL_TEST"][0]
    f0.obj = "New York"
    f0.possible_answers = ["New York", "NYC"]
    tok_A = SyntheticSpaceTokenizer(add_bos=True, vocab_size=256)
    tok_B = SyntheticSpaceTokenizer(add_bos=False, vocab_size=256)
    fit_pool = [r for r in records if r.split == "POOL_FIT"]
    kept, pmeta, _ = build_aligned_prompts_and_positions(
        [f0], fit_pool, tok_A, tok_B, n_shots=0, seed=42
    )
    assert len(kept) == 1
    pools = build_shared_50way_candidate_pools(
        kept,
        {f0.relation: ["New York", "New York City", "New", "Boston", "Chicago"]},
        pmeta,
        tok_A,
        tok_B,
        max_candidates=10,
        append_newline=True,
    )
    entry = pools[f0.fact_id]
    assert "New York City" not in entry["candidates"]
    assert "New" not in entry["candidates"]
    assert "Boston" in entry["candidates"]
    assert entry["n_skipped_conflicting"] >= 2
    assert entry["n_cands"] == len(entry["candidates"])
    # Terminator '\n' appended to both gold and distractors
    assert len(entry["a_ids_A"][0]) == len(pmeta[f0.fact_id]["A"]["gold_a_ids"]) + 1
    assert len(entry["a_ids_B"][0]) == len(pmeta[f0.fact_id]["B"]["gold_a_ids"]) + 1

    # 6. Zero-variance nonzero-delta DeLong returns available=False, z_stat=None, p_value=None (NEVER p=1.0)
    y_deg = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    perfect = np.array([10.0, 9.0, 8.0, 7.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    constant = np.zeros(8, dtype=np.float64)
    deg = _safe_delong_paired(y_deg, perfect, constant)
    assert deg["degenerate_zero_var"] is True
    assert deg["available"] is False
    assert deg["z_stat"] is None
    assert deg["p_value"] is None

    # 7a. ICL pool split assertion fails loudly outside try/except if non-POOL_FIT exemplar passed
    bad_pool = [r for r in records if r.split == "POOL_TEST"][:4]
    with pytest.raises(ValueError, match="ICL leakage violation"):
        build_aligned_prompts_and_positions(
            [f0], bad_pool, tok_A, tok_B, n_shots=3, seed=42
        )

    # 7b. Empty/whitespace B_gen is explicitly flagged in score_cmp_cme_batch
    tiny_model = SyntheticCausalLM(vocab_size=256, hidden_size=16, intermediate_size=32, num_layers=2).eval()
    cmp_res = score_cmp_cme_batch(
        tiny_model, tok_A, kept, pmeta, ["   \n\t  "], batch_size=2, device=torch.device("cpu"), model_key="A"
    )
    assert cmp_res["n_empty_gen"] == 1
    assert bool(cmp_res["empty_gen_mask"][0]) is True
    assert cmp_res["empty_gen_frac"] == 1.0


def test_dryrun_synthetic_bfloat16_cpu(tmp_path: Path) -> None:
    """Verify bfloat16 model dtype + fp32 hooks/Procrustes/metrics run cleanly end-to-end."""
    out_dir = tmp_path / "radar_fuse_bf16"
    summary = main(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "bfloat16",
            "--n-fit",
            "48",
            "--n-val",
            "16",
            "--n-test",
            "24",
            "--out-dir",
            str(out_dir),
            "--seed",
            "7",
        ]
    )
    _assert_all_finite_recursive(summary, "bf16_summary")
    assert summary["config"]["dtype"] == "bfloat16"
    assert summary["part_b_fuse"]["alpha0_identity_verified"] is True
    assert summary["part_b_fuse"]["alpha0_max_abs_logp_diff"] == 0.0
