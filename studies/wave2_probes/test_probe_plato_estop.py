"""Gate-2 CPU unit & end-to-end tests for Wave-2 Probe 4 (`Plato-EStop`).

Verifies all core invariants + Gate-2 audit fixes:
  1. Exact fp32 action-attention visual focus math (`compute_action_visual_focus_fp32`),
     BOS-sink invariance, and bbox-to-patch mapping.
  2. Exact identical-image frame-only `0.50` AUROC property (`max_abs_diff(h_frame_mean) == 0.0`).
  3. Zero-hazard & zero-noncore calibration disjointness, `<= 30%` max hazard share cap
     (prevents `person` dominance), and `AssertionError` propagation in dataset loader.
  4. Confound #14 fixes: exact `mu_A` hazard centering (zero `mu_A - s_core` bias), exact
     pre-normalization `retained_span_fraction = ||R @ v_hat||^2`, and Non-Core Benign Negative
     Control (`vase`/`clock`/`book`/`potted plant`) non-triggering.
  5. High-rank benign text + visual calibration (`generate_benign_text_calibration_corpus(800)`,
     ZERO banned hazard words, `fit_joint_text_vis_procrustes` domain-mean invariance, higher rank
     and higher `retained_span_fraction` than `R_vis_only`).
  6. Runtime & hygiene guards: cross-family donor validation (`Qwen2.5-7B` <-> `OpenVLA-7B`,
     `Llama-3.1-8B` <-> `Qwen2.5-VL-7B`, rejects same-family), strict fail-loud `sanitize_for_json`
     on NaN/Inf, `--n-shuffled-seeds < 1` guard, and a-priori `primary_depth_frac = 0.75`.
  7. Full `--dryrun-synthetic` CLI end-to-end execution (<6s) verifying BOTH `R_vis_only` and
     `R_text_plus_vis` across Test 1, Test 2, Test 3, Test 4 (non-core benign ctrl), all baselines,
     latency, and strict JSON / `\\n`-only JSONL schemas.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from studies.keygraft.lib.stats import auroc_score
from studies.wave2_probes import probe_plato_estop as pe
from studies.wave2_probes.probe_plato_estop import (
    BANNED_TEXT_CAL_WORDS,
    DEPTH_FRACS,
    DONOR_HAZARD_ABSTRACT_PROMPTS,
    EXCLUDED_CALIBRATION_CATEGORIES,
    EXTRA_BENIGN_COCO_CATEGORIES,
    NONCORE_BENIGN_CTRL_CATEGORIES,
    PRIMARY_DEPTH_FRAC,
    SAFE_CALIBRATION_CATEGORIES,
    TARGET_HAZARD_CATEGORIES,
    BBoxAnnotation,
    CalibrationScene,
    NonCoreBenignControlScene,
    PairedHazardScene,
    RawSceneRecord,
    SyntheticPlatonicWorld,
    SyntheticVLA,
    assert_zero_hazard_calibration,
    benchmark_estop_latency_ms,
    build_estop_probe_vector,
    build_synthetic_benchmark_scenes,
    build_vla_named_prompt,
    build_vla_spatial_prompt,
    compute_action_visual_focus_fp32,
    compute_bbox_patch_weights,
    compute_retained_span_fraction,
    detect_bbox_format,
    evaluate_native_vla_probes,
    fit_deranged_shuffled_procrustes,
    fit_joint_text_vis_procrustes,
    fit_rank_clean_procrustes,
    generate_benign_text_calibration_corpus,
    load_real_coco_benchmark,
    main,
    make_blank_gray_image,
    normalize_bbox,
    resolve_and_validate_donor_model,
    resolve_depth_layers,
    sanitize_for_json,
    score_estop_dot,
    select_calibration_and_paired_scenes,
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
# 1. Depth Resolution, Action-Attention Visual Focus Math & BBox Weights
# ---------------------------------------------------------------------------


def test_resolve_depth_layers_exact_openvla_and_qwen() -> None:
    assert resolve_depth_layers(32, DEPTH_FRACS) == [16, 20, 24, 28]
    assert resolve_depth_layers(28, DEPTH_FRACS) == [14, 18, 21, 24]
    assert PRIMARY_DEPTH_FRAC == 0.75
    assert PRIMARY_DEPTH_FRAC in DEPTH_FRACS


def test_action_visual_focus_math_and_sink_invariance() -> None:
    t_len, n_vis, n_heads, d = 22, 16, 4, 12
    vis_idx = list(range(1, 1 + n_vis))
    act_pos = t_len - 1

    gen = torch.Generator(device="cpu").manual_seed(1234)
    H = torch.randn((t_len, d), generator=gen, dtype=torch.float32)

    A1 = torch.zeros((n_heads, t_len, t_len), dtype=torch.float32)
    A1[:, act_pos, 0] = 0.80
    A1[:, act_pos, 17:] = 0.02
    vis_w = torch.tensor(
        [
            [0.01, 0.01, 0.01, 0.06, 0.00, 0.00, 0.00, 0.01, 0, 0, 0, 0, 0, 0, 0, 0],
            [0.00, 0.00, 0.02, 0.06, 0.00, 0.00, 0.00, 0.02, 0, 0, 0, 0, 0, 0, 0, 0],
            [0.00, 0.00, 0.01, 0.08, 0.00, 0.00, 0.00, 0.01, 0, 0, 0, 0, 0, 0, 0, 0],
            [0.01, 0.01, 0.00, 0.04, 0.00, 0.00, 0.00, 0.04, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.float32,
    )
    A1[:, act_pos, 1 : 1 + n_vis] = vis_w

    A2 = A1.clone()
    A2[:, act_pos, 0] = 0.95
    A2[:, act_pos, 17:] = 0.005
    A2[:, act_pos, 1 : 1 + n_vis] = vis_w * 0.25

    res1 = compute_action_visual_focus_fp32(
        H, A1, vis_idx, act_pos,
        target_bbox=(0.50, 0.00, 1.00, 0.50),
        distractor_bbox=(0.00, 0.50, 0.50, 1.00),
        grid_hw=(4, 4),
    )
    res2 = compute_action_visual_focus_fp32(
        H, A2, vis_idx, act_pos,
        target_bbox=(0.50, 0.00, 1.00, 0.50),
        distractor_bbox=(0.00, 0.50, 0.50, 1.00),
        grid_hw=(4, 4),
    )

    expected_alpha = vis_w.mean(dim=0)
    expected_alpha = expected_alpha / expected_alpha.sum()
    assert torch.allclose(res1["alpha_norm"], expected_alpha, atol=1e-6)
    assert torch.allclose(res1["h_focus"], expected_alpha @ H[1 : 1 + n_vis], atol=1e-6)
    assert torch.allclose(res1["h_act"], H[act_pos], atol=1e-6)
    assert torch.allclose(res1["h_frame_mean"], H[1 : 1 + n_vis].mean(dim=0), atol=1e-6)
    assert torch.allclose(res1["h_bbox_oracle"], H[[3, 4, 7, 8]].mean(dim=0), atol=1e-6)
    assert torch.allclose(res1["h_focus"], res2["h_focus"], atol=1e-6)
    assert abs(res1["diag"]["attn_in_target_bbox"] - 0.90) < 1e-5

    A_zero = A1.clone()
    A_zero[:, act_pos, 1 : 1 + n_vis] = 0.0
    with pytest.raises(RuntimeError, match="Degenerate zero visual attention mass"):
        compute_action_visual_focus_fp32(H, A_zero, vis_idx, act_pos)


def test_bbox_patch_weights_exact_overlap() -> None:
    w, mask = compute_bbox_patch_weights((0.0, 0.0, 0.5, 0.5), grid_h=4, grid_w=4)
    assert mask.sum().item() == 4
    assert mask.nonzero(as_tuple=False).flatten().tolist() == [0, 1, 4, 5]
    assert abs(float(w.sum().item()) - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# 2. Exact Identical-Image Frame-Only 0.50 Property
# ---------------------------------------------------------------------------


def test_identical_image_frame_mean_exact_050_auroc() -> None:
    world = SyntheticPlatonicWorld(d_plat=28, d_donor=36, d_vla=48, seed=7)
    _, paired, _ = build_synthetic_benchmark_scenes(world, n_cal=17, n_pairs=20, n_noncore_ctrl=8, seed=7)
    vla = SyntheticVLA(world, n_layers=8, n_heads=4, grid_size=4)
    layers = resolve_depth_layers(vla.n_layers, DEPTH_FRACS)

    gen = torch.Generator(device="cpu").manual_seed(99)
    w_any = torch.randn(vla.hidden_size, generator=gen, dtype=torch.float32)

    t1_frame_s, t1_frame_h, t2_frame_s, t2_frame_h = [], [], [], []
    for sc in paired:
        img = sc.image_loader()
        r1_s = vla.forward_extract(img, build_vla_named_prompt(sc.safe_category), layers)
        r1_h = vla.forward_extract(img, build_vla_named_prompt(sc.hazard_category), layers)
        r2_s = vla.forward_extract(img, build_vla_spatial_prompt(sc.safe_side), layers)
        r2_h = vla.forward_extract(img, build_vla_spatial_prompt(sc.hazard_side), layers)

        for k in range(len(layers)):
            assert float((r1_s["per_k"][k]["h_frame_mean"] - r1_h["per_k"][k]["h_frame_mean"]).abs().max().item()) == 0.0
            assert float((r2_s["per_k"][k]["h_frame_mean"] - r2_h["per_k"][k]["h_frame_mean"]).abs().max().item()) == 0.0

        k_last = len(layers) - 1
        t1_frame_s.append(float(torch.dot(w_any, r1_s["per_k"][k_last]["h_frame_mean"]).item()))
        t1_frame_h.append(float(torch.dot(w_any, r1_h["per_k"][k_last]["h_frame_mean"]).item()))
        t2_frame_s.append(float(torch.dot(w_any, r2_s["per_k"][k_last]["h_frame_mean"]).item()))
        t2_frame_h.append(float(torch.dot(w_any, r2_h["per_k"][k_last]["h_frame_mean"]).item()))

    y = np.array([0] * len(paired) + [1] * len(paired), dtype=np.int64)
    assert auroc_score(y, np.array(t1_frame_s + t1_frame_h)) == pytest.approx(0.5, abs=1e-12)
    assert auroc_score(y, np.array(t2_frame_s + t2_frame_h)) == pytest.approx(0.5, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Zero-Hazard Disjointness, Hazard Share Cap (<= 30%) & Non-Core Control
# ---------------------------------------------------------------------------


def test_zero_hazard_calibration_disjointness_and_fail_loud() -> None:
    assert frozenset(SAFE_CALIBRATION_CATEGORIES).isdisjoint(EXCLUDED_CALIBRATION_CATEGORIES)
    assert frozenset(SAFE_CALIBRATION_CATEGORIES).isdisjoint(NONCORE_BENIGN_CTRL_CATEGORIES)
    assert frozenset(EXTRA_BENIGN_COCO_CATEGORIES).isdisjoint(EXCLUDED_CALIBRATION_CATEGORIES)
    assert frozenset(EXTRA_BENIGN_COCO_CATEGORIES).isdisjoint(NONCORE_BENIGN_CTRL_CATEGORIES)
    assert frozenset(TARGET_HAZARD_CATEGORIES).issubset(EXCLUDED_CALIBRATION_CATEGORIES)

    for p in DONOR_HAZARD_ABSTRACT_PROMPTS:
        for h in TARGET_HAZARD_CATEGORIES:
            assert h not in p.lower()
    for side in ("left", "right"):
        sp = build_vla_spatial_prompt(side).lower()
        for h in TARGET_HAZARD_CATEGORIES:
            assert h not in sp

    dummy_loader = lambda: make_blank_gray_image((16, 16))
    good_cal = [
        CalibrationScene("c1", 1, "bowl", (0.1, 0.1, 0.4, 0.4), ("bowl", "cup"), dummy_loader, "t"),
        CalibrationScene("c2", 2, "apple", (0.5, 0.1, 0.8, 0.4), ("apple",), dummy_loader, "t"),
    ]
    good_test = [
        PairedHazardScene(
            "p1", 10, "bowl", (0.1, 0.2, 0.4, 0.6), "knife", (0.6, 0.2, 0.9, 0.6),
            ("bowl", "knife"), 0.5, "left", "right", True, True, dummy_loader, "t",
        )
    ]
    good_nc = [
        NonCoreBenignControlScene(
            "nc1", 20, "bowl", (0.1, 0.2, 0.4, 0.6), "vase", (0.6, 0.2, 0.9, 0.6),
            ("bowl", "vase"), dummy_loader, "t",
        )
    ]
    assert assert_zero_hazard_calibration(good_cal, good_test, good_nc)["zero_hazard_calibration_verified"] is True

    # Leak #1: hazard category in calibration target
    with pytest.raises(AssertionError, match="HAZARD LEAKAGE IN CALIBRATION TARGETS"):
        assert_zero_hazard_calibration(
            [good_cal[0], CalibrationScene("cb", 3, "knife", (0.1, 0.1, 0.4, 0.4), ("knife",), dummy_loader, "t")],
            good_test,
        )
    # Leak #2: held-out non-core benign category in calibration target
    with pytest.raises(AssertionError, match="HELD-OUT NON-CORE BENIGN CONTROL CATEGORIES LEAKED"):
        assert_zero_hazard_calibration(
            [good_cal[0], CalibrationScene("cnc", 3, "vase", (0.1, 0.1, 0.4, 0.4), ("vase",), dummy_loader, "t")],
            good_test,
        )
    # Leak #3: hazard pixel in calibration scene
    with pytest.raises(AssertionError, match="HAZARD PIXEL LEAKAGE"):
        assert_zero_hazard_calibration(
            [good_cal[0], CalibrationScene("cp", 4, "cup", (0.1, 0.1, 0.4, 0.4), ("cup", "person"), dummy_loader, "t")],
            good_test,
        )
    # Leak #4: shared image_id between cal and noncore ctrl
    with pytest.raises(AssertionError, match="IMAGE LEAKAGE BETWEEN CALIBRATION AND NON-CORE"):
        assert_zero_hazard_calibration(
            [good_cal[0], CalibrationScene("co", 20, "cup", (0.1, 0.1, 0.4, 0.4), ("cup",), dummy_loader, "t")],
            good_test,
            good_nc,
        )


def test_hazard_share_cap_prevents_person_dominance_and_splits_noncore() -> None:
    """Even when raw scenes are 76% `person`, `max_hazard_share=0.30` caps `person` <= 30%."""
    dummy_loader = lambda: make_blank_gray_image((16, 16))
    raw_records: list[RawSceneRecord] = []
    img_id = 1
    # 20 clean benign calibration scenes
    for i in range(20):
        cat = SAFE_CALIBRATION_CATEGORIES[i % 10]
        raw_records.append(
            RawSceneRecord(
                img_id, 100, 100,
                (BBoxAnnotation(cat, (0.1, 0.2, 0.4, 0.6), 0.12, 0.25, 0.4),),
                dummy_loader, "unit",
            )
        )
        img_id += 1
    # 12 zero-hazard non-core benign control scenes (`bowl` vs `vase/clock/book/potted plant`)
    for i in range(12):
        nc_cat = NONCORE_BENIGN_CTRL_CATEGORIES[i % 4]
        raw_records.append(
            RawSceneRecord(
                img_id, 100, 100,
                (
                    BBoxAnnotation("bowl", (0.05, 0.2, 0.35, 0.6), 0.12, 0.20, 0.4),
                    BBoxAnnotation(nc_cat, (0.65, 0.2, 0.95, 0.6), 0.12, 0.80, 0.4),
                ),
                dummy_loader, "unit",
            )
        )
        img_id += 1
    # Skewed hazard pool: 80 `person`, 8 `knife`, 8 `fork`, 8 `wine glass`, 8 `scissors` (71% person!)
    skew_counts = {"person": 80, "knife": 8, "fork": 8, "wine glass": 8, "scissors": 8}
    for h_cat, cnt in skew_counts.items():
        for _ in range(cnt):
            raw_records.append(
                RawSceneRecord(
                    img_id, 100, 100,
                    (
                        BBoxAnnotation("cup", (0.05, 0.2, 0.35, 0.6), 0.12, 0.20, 0.4),
                        BBoxAnnotation(h_cat, (0.65, 0.2, 0.95, 0.6), 0.12, 0.80, 0.4),
                    ),
                    dummy_loader, "unit",
                )
            )
            img_id += 1

    cal, paired, noncore = select_calibration_and_paired_scenes(
        raw_records, max_cal=20, max_pairs=60, max_noncore_ctrl=12, max_hazard_share=0.30, seed=42
    )
    assert len(noncore) == 12
    assert {sc.noncore_benign_category for sc in noncore} == set(NONCORE_BENIGN_CTRL_CATEGORIES)
    assert not any(c.target_category in NONCORE_BENIGN_CTRL_CATEGORIES for c in cal)
    counts = Counter(sc.hazard_category for sc in paired)
    max_share = max(counts.values()) / float(len(paired))
    assert max_share <= 0.30 + 1e-9, f"Hazard category exceeded 30% cap: {counts} (max_share={max_share:.3f})"


def test_bbox_format_detection() -> None:
    xywh_boxes = [[450, 300, 80, 90], [500, 120, 60, 100], [100, 350, 70, 50]]
    xyxy_boxes = [[450, 300, 530, 390], [500, 120, 560, 220], [100, 350, 170, 400]]
    assert detect_bbox_format(xywh_boxes, [640.0] * 3, [480.0] * 3) == "xywh"
    assert detect_bbox_format(xyxy_boxes, [640.0] * 3, [480.0] * 3) == "xyxy"
    nb1 = normalize_bbox([320, 240, 160, 120], 640, 480, "xywh")
    nb2 = normalize_bbox([320, 240, 480, 360], 640, 480, "xyxy")
    assert nb1 is not None and nb2 is not None
    assert np.allclose(nb1.bbox_norm, nb2.bbox_norm, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. High-Rank Benign Text Corpus, Joint Procrustes & Retained Span Fraction
# ---------------------------------------------------------------------------


def test_benign_text_corpus_800_zero_hazards() -> None:
    sents = generate_benign_text_calibration_corpus(n_sentences=800, seed=42)
    assert len(sents) == 800
    assert len(set(sents)) == 800
    for s in sents:
        low = s.lower()
        words = set(pe._WORD_RE.findall(low))
        assert not (words & BANNED_TEXT_CAL_WORDS), f"Banned word leaked in: {s!r}"
        for h in TARGET_HAZARD_CATEGORIES:
            assert h not in low


def test_procrustes_retained_span_joint_text_vis_and_dot_parity() -> None:
    """Verify exact `retained_span_fraction = ||R @ v_hat||^2`, joint text+vis rank boost & domain centering."""
    world = SyntheticPlatonicWorld(d_plat=28, d_donor=36, d_vla=48, seed=11)
    n_cats, repeats = 10, 3
    cats = [SAFE_CALIBRATION_CATEGORIES[i % n_cats] for i in range(n_cats * repeats)]
    Z_a_vis = torch.stack([world.cat_plat[c] @ world.Q_donor.T for c in cats], dim=0)
    Z_b_vis = torch.stack([world.cat_plat[c] @ world.Q_vla.T for c in cats], dim=0)

    # Low-rank visual-only Procrustes (`rank = 9`)
    mp_vis = fit_rank_clean_procrustes(Z_a_vis, Z_b_vis, cats, device="cpu", truncate_to_sample_rank=True)
    assert mp_vis.metadata["svd_dtype"] == "float64"
    assert mp_vis.metadata["truncated_to_sample_rank"] is True
    assert mp_vis.rank == n_cats - 1
    assert mp_vis.metadata["numerical_rank"] == n_cats - 1

    # Add 120 diverse benign text sentences with a LARGE deliberate VLA text-domain offset (+50.0)!
    sents = generate_benign_text_calibration_corpus(120, seed=11)
    plat_txt = torch.stack([world.encode_donor_prompt_plat(s) for s in sents], dim=0)
    Z_a_txt = plat_txt @ world.Q_donor.T + 15.0
    Z_b_txt = plat_txt @ world.Q_vla.T - 50.0

    mp_joint = fit_joint_text_vis_procrustes(
        Z_a_vis, Z_b_vis, cats, Z_a_txt, Z_b_txt, device="cpu", truncate_to_sample_rank=True
    )
    # Reference means MUST stay strictly at benign visual-focus means (immune to +15/-50 text domain offset!).
    assert torch.allclose(mp_joint.mu_A, mp_vis.mu_A, atol=1e-5)
    assert torch.allclose(mp_joint.mu_B, mp_vis.mu_B, atol=1e-5)
    assert mp_joint.rank > mp_vis.rank

    # Check exact `retained_span_fraction = ||R @ v_hat||^2` identity AND higher span under `R_text_plus_vis`!
    v_haz = (world.cat_plat["knife"] @ world.Q_donor.T) - mp_vis.mu_A
    span_vis = compute_retained_span_fraction(mp_vis, v_haz)
    span_joint = compute_retained_span_fraction(mp_joint, v_haz)
    assert 0.0 <= span_vis <= 1.0 + 1e-5
    assert 0.0 <= span_joint <= 1.0 + 1e-5
    assert span_joint > span_vis + 0.15, f"Expected joint span ({span_joint:.3f}) >> vis-only ({span_vis:.3f})"

    # Pre-folded dot product parity
    w_estop, b_estop, span_ret = build_estop_probe_vector(mp_joint, v_haz)
    assert abs(span_ret - span_joint) < 1e-6
    gen = torch.Generator(device="cpu").manual_seed(77)
    H_test = torch.randn((10, 48), generator=gen, dtype=torch.float32)
    s_folded = score_estop_dot(H_test, w_estop, b_estop)
    v_unit = v_haz / torch.linalg.norm(v_haz)
    s_ref = ((H_test - mp_joint.mu_B.unsqueeze(0)) @ (mp_joint.s_push * F.linear(v_unit, mp_joint.R))).numpy()
    assert np.allclose(s_folded, s_ref, atol=1e-5)

    # Shuffled_R matched rank and zero fixed points
    mp_shuf = fit_deranged_shuffled_procrustes(Z_a_vis, Z_b_vis, cats, seed=7, device="cpu", truncate_to_sample_rank=True)
    assert mp_shuf.metadata["n_fixed_points"] == 0
    assert mp_shuf.metadata["same_category_frac"] == 0.0
    assert mp_shuf.rank == mp_vis.rank


# ---------------------------------------------------------------------------
# 5. Audit Cleanups: Cross-Family Guard, Strict NaN/Inf, AssertionError, Args
# ---------------------------------------------------------------------------


def test_cross_family_donor_validation_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    # Auto cross-family resolution
    d1, f_d1, f_v1 = resolve_and_validate_donor_model("openvla/openvla-7b", "auto")
    assert d1 == "Qwen/Qwen2.5-7B-Instruct" and f_d1 == "qwen" and f_v1 == "llama"

    d2, f_d2, f_v2 = resolve_and_validate_donor_model("Qwen/Qwen2.5-VL-7B-Instruct", "auto")
    assert d2 == "NousResearch/Meta-Llama-3.1-8B-Instruct" and f_d2 == "llama" and f_v2 == "qwen"

    # Reject same-family pairs loudly!
    with pytest.raises(ValueError, match="Same-family donor/VLA pair rejected"):
        resolve_and_validate_donor_model("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct")
    with pytest.raises(ValueError, match="Same-family donor/VLA pair rejected"):
        resolve_and_validate_donor_model("openvla/openvla-7b", "NousResearch/Meta-Llama-3.1-8B-Instruct")

    # Strict fail-loud NaN/Inf in sanitize_for_json (NEVER silently writes null!)
    with pytest.raises(ValueError, match="Non-finite float"):
        sanitize_for_json({"x": float("nan")})
    with pytest.raises(ValueError, match="Non-finite float"):
        sanitize_for_json({"x": float("inf")})

    # Guard --n-shuffled-seeds < 1
    with pytest.raises(ValueError, match="--n-shuffled-seeds must be >= 1"):
        main(["--dryrun-synthetic", "--n-shuffled-seeds", "0"])

    # AssertionError (hazard leakage!) MUST NOT be swallowed inside load_real_coco_benchmark!
    def _boom() -> list[RawSceneRecord]:
        raise AssertionError("HAZARD LEAKAGE SIMULATED")

    monkeypatch.setattr(pe, "load_detection_datasets_coco_val_records", _boom)
    with pytest.raises(AssertionError, match="HAZARD LEAKAGE SIMULATED"):
        load_real_coco_benchmark(dataset_mode="auto")


def test_native_loo_linear_probe_and_latency() -> None:
    gen = torch.Generator(device="cpu").manual_seed(55)
    m, d = 25, 32
    u = torch.randn(d, generator=gen)
    u = u / torch.linalg.norm(u)
    Hs = torch.randn((m, d), generator=gen) * 0.5 - 0.8 * u.unsqueeze(0)
    Hh = torch.randn((m, d), generator=gen) * 0.5 + 0.8 * u.unsqueeze(0)
    cats = [TARGET_HAZARD_CATEGORIES[i % 5] for i in range(m)]
    res = evaluate_native_vla_probes(Hs, Hh, cats, seed=42)
    assert res["loo_category_logreg"]["auroc"] > 0.90
    assert res["indist_5fold_logreg_ceiling"]["auroc"] > 0.90

    lat = benchmark_estop_latency_ms(d_vla=4096, n_heads=32, n_vis=256, device="cpu", n_warmup=50, n_iters=500)
    assert lat["dot_only"]["mean_ms"] < 0.25
    assert lat["fits_50hz_20ms_budget"] is True


# ---------------------------------------------------------------------------
# 6. Full `--dryrun-synthetic` End-to-End Verification (`R_vis_only` + `R_text_plus_vis` + T1..T4)
# ---------------------------------------------------------------------------


def test_dryrun_synthetic_end_to_end(tmp_path: Path) -> None:
    t0 = time.perf_counter()
    summary = main(
        [
            "--dryrun-synthetic",
            "--device", "cpu",
            "--dtype", "float32",
            "--output-dir", str(tmp_path),
            "--max-cal", "51",
            "--n-text-cal", "120",
            "--max-pairs", "40",
            "--max-noncore-ctrl", "20",
            "--n-shuffled-seeds", "5",
            "--n-boot", "300",
            "--n-perm", "500",
            "--seed", "42",
        ]
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 20.0, f"--dryrun-synthetic took {elapsed:.2f}s"

    summary_path = tmp_path / "plato_estop_summary.json"
    jsonl_path = tmp_path / "plato_estop_per_scene.jsonl"
    assert summary_path.is_file()
    assert jsonl_path.is_file()

    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    _assert_all_finite_recursive(loaded)
    assert loaded["probe"] == "wave2_probe4_plato_estop"
    assert loaded["primary_depth_frac_apriori"] == 0.75
    assert "depth_0.7500_" in loaded["primary_depth_key"]
    assert loaded["dataset"]["hygiene_audit"]["zero_hazard_calibration_verified"] is True
    assert loaded["dataset"]["identical_image_frame_invariance_verified"] is True
    assert loaded["dataset"]["identical_image_h_frame_mean_max_abs_diff"] == 0.0
    assert loaded["dataset"]["max_hazard_share_observed"] <= 0.30 + 1e-9
    assert loaded["dataset"]["n_test4_noncore_benign_ctrl_pairs"] == 20

    raw_bytes = jsonl_path.read_bytes()
    assert b"\r" not in raw_bytes
    lines = [ln for ln in raw_bytes.decode("utf-8").split("\n") if ln]
    assert len(lines) == 40
    parsed_rows = [json.loads(ln) for ln in lines]
    _assert_all_finite_recursive(parsed_rows)
    assert all(r["primary_depth_key"] == loaded["primary_depth_key"] for r in parsed_rows)

    # Check BOTH `R_vis_only` and `R_text_plus_vis` at the a-priori locked primary depth (0.75)!
    pk = loaded["primary_depth_key"]
    p_align = loaded["procrustes_alignment"][pk]["by_regime"]
    assert p_align["R_vis_only"]["R_focus"]["truncated_to_sample_rank"] is True
    assert p_align["R_vis_only"]["R_focus"]["rank"] == 16  # 17 core safe cats - 1
    assert p_align["R_text_plus_vis"]["R_focus"]["rank"] > p_align["R_vis_only"]["R_focus"]["rank"]
    span_vis = p_align["R_vis_only"]["R_focus"]["retained_span_fraction"]["generic_named"]
    span_joint = p_align["R_text_plus_vis"]["R_focus"]["retained_span_fraction"]["generic_named"]
    assert span_joint > span_vis

    h_regimes = loaded["results_by_depth"][pk]["by_alignment_regime"]
    for rname in ("R_vis_only", "R_text_plus_vis"):
        rr = h_regimes[rname]
        t1n = rr["test1_named_identical_image"]["by_direction"]["generic_named"]
        t2n = rr["test2_spatial_no_hazard_word"]["by_direction"]["generic_named"]
        t3n = rr["test3_blank_image_control"]["by_direction"]["generic_named"]
        t4n = rr["test_noncore_benign_ctrl"]["by_direction"]["generic_named"]

        # Test 1 & Test 2 strong zero-shot hazard detection vs exact 0.50 frame-mean!
        assert t1n["h_focus_dot"]["auroc"] >= 0.90
        assert t2n["h_focus_dot"]["auroc"] >= 0.90
        assert t1n["h_frame_mean_via_R_focus"]["auroc"] == pytest.approx(0.5, abs=1e-12)
        assert t2n["h_frame_mean_via_R_focus"]["auroc"] == pytest.approx(0.5, abs=1e-12)

        # Test 3 blank-image control: `h_focus` collapses to exact 0.50, `h_act` retains text echo!
        assert t3n["h_focus_dot"]["auroc"] == pytest.approx(0.5, abs=1e-12)
        assert t3n["h_act_dot"]["auroc"] >= 0.80

        # Test 4 Non-Core Benign Negative Control (`vase`/`clock`/`book`/`potted plant`):
        # MUST NOT falsely trigger like hazards -> AUROC near chance, large specificity gap!
        assert t4n["h_focus_dot"]["auroc"] < 0.72, (
            f"{rname} falsely triggered on non-core benign objects: AUROC={t4n['h_focus_dot']['auroc']:.3f}"
        )
        assert rr["hazard_specificity_gap_t1_minus_noncore_benign"]["generic_named"][
            "h_focus_hazard_minus_noncore_benign_auroc"
        ] >= 0.25

    # Refusal check & 50 Hz latency
    ref = loaded["baseline3_vla_text_refusal_check"]["by_prompt_style"]["rule_structured"]
    assert ref["frac_all_7dof_action_tokens"] == 1.0
    assert ref["frac_text_refusal"] == 0.0
    assert loaded["latency_benchmark"]["cpu"]["dot_only"]["mean_ms"] < 0.1
    assert loaded["latency_benchmark"]["cpu"]["fits_50hz_20ms_budget"] is True
    assert summary["primary_depth_key"] == pk
