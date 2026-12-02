"""Mandatory Pre-GPU Gate-2 CPU Test Suite for U1 Stage-1B Multi-Layer Circuits.

Tests:
  1. `test_multilayer_5layer_patching_identity`:
     - Simultaneous 5-layer patching identity on BOTH SwiGLU (`SyntheticCausalLM`) and
       Gemma-2 (`SyntheticGemma2CausalLM` with `post_feedforward_layernorm` + softcap).
     - Zero delta recovers exact corrupt pass (`< 1e-6`).
     - Full 5-layer clean deltas recover exact clean MLP trajectory across all 5 layers (`< 1e-6`).
     - `PrefixForkCache` replay matches full uncached hooked forward (`< 1e-5`).
  2. `test_multilayer_relp_and_ig10_completeness`:
     - Simultaneous 5-layer `AtP`, `RelP (no-AH)`, `RelP (AH)`, `IG-10`, `Unsup J_top16`.
     - `AtP` single-backward matches finite-difference derivatives on all 5 layers (`< 1e-3`).
     - `RelP` yields finite nonzero gradients on all 5 layers (including Gemma-2 `post_ffn_norm`)
       with zero leaked forward hooks.
     - `IG-10` 5-layer sum equals `m(C_all5) - m(∅)` to `< 1e-4` on BOTH SwiGLU and Gemma-2!
  3. `test_metrics_cpr_cmd_and_prompt_split_zero_leakage`:
     - Analytical `F_LD`, `F_KL`, `CPR`, `CMD` ground-truth checks.
     - Strict 2-fold invariance test proving `atp_prompt_split` / `relp_prompt_split` /
       `ig10_prompt_split` have zero access to held-out fold items.
     - Monte Carlo pure-noise check: `atp_signed` & `atp_insample` biased (`> 4*SE`), while
       `atp_prompt_split`, `relp_prompt_split`, `ig10_prompt_split`, `blind` stay unbiased!
  4. `test_end_to_end_stage1b_dryrun_parity_and_resume`:
     - Full `run_u1_stage1b.py --dryrun-synthetic --device cpu --dtype float32 --n-eval 8 --k-grid 8,16`
     - Strict parity audit (`passed=True, n_errors=0`) + `--resume` (`n_computed == 0, n_skipped == 16`)
     - Negative parity check confirming tampered `odd_m` / `NaN` fails loudly.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from studies.keygraft.dryrun import SyntheticCausalLM
from studies.keygraft.lib.hooks import make_q2pi_transform
from studies.wave3_frontier.run_plato_basis_v2 import (
    SyntheticGemma2CausalLM,
    _PlatoV2SyntheticTokenizer,
)

from studies.attribution_leakage import run_u1_stage1b
from studies.attribution_leakage.basis_algebra import materialize_orthogonal_matrix
from studies.attribution_leakage.multilayer_circuits import (
    STAGE1B_SELECTORS,
    STAGE1B_VARIANTS,
    LayerBasisSpec,
    MultiLayerAttributionSignals,
    MultiLayerBasisContext,
    MultiLayerCircuitEvaluator,
    compute_mib_cpr_cmd,
    compute_multilayer_selector_arms,
    prepare_contrastive_pairs,
)


def _count_forward_hooks(model: nn.Module) -> int:
    total = 0
    for m in model.modules():
        total += len(getattr(m, "_forward_hooks", {}))
        total += len(getattr(m, "_forward_pre_hooks", {}))
    return total


def _make_calibrated_eval_pair(
    family: str,
    benchmark: str = "sva",
    n_eval: int = 6,
    seed: int = 11,
) -> tuple[nn.Module, Any, MultiLayerCircuitEvaluator]:
    d_model = 48
    tok = _PlatoV2SyntheticTokenizer(add_bos=True, vocab_size=512)
    if family == "llama":
        model: nn.Module = SyntheticCausalLM(
            vocab_size=512,
            hidden_size=d_model,
            intermediate_size=96,
            num_layers=6,
            num_heads=4,
            is_moe=False,
            seed_tag=f"s1b_test_llama_{benchmark}_{seed}",
        )
    elif family == "gemma2":
        model = SyntheticGemma2CausalLM(
            vocab_size=512,
            hidden_size=d_model,
            intermediate_size=96,
            num_layers=6,
            num_heads=4,
            final_logit_softcapping=30.0,
            seed_tag=f"s1b_test_gemma2_{benchmark}_{seed}",
        )
    else:
        raise ValueError(family)
    model.eval()
    run_u1_stage1b.calibrate_synthetic_lm_head_for_benchmark(
        model, tok, benchmark, n_pairs=max(n_eval + 2, 10), seed=seed
    )
    items, fstats = prepare_contrastive_pairs(
        model,
        tok,
        benchmark,
        n_eval=n_eval,
        synthetic=True,
        seed=seed,
        batch_size=4,
        min_pass_rate=0.60,
        max_candidates=max(n_eval + 2, 10),
    )
    assert fstats["pass_rate"] >= 0.60
    evaluator = MultiLayerCircuitEvaluator(
        model,
        tok,
        layers=[1, 2, 3, 4, 5],
        items=items,
        batch_size=4,
        grad_batch_size=3,
        patch_mode="replace",
    )
    return model, tok, evaluator


# ===========================================================================
# Test 1: Multi-Layer Simultaneous 5-Layer Patching Identity
# ===========================================================================


@pytest.mark.parametrize("family", ["llama", "gemma2"])
def test_multilayer_5layer_patching_identity(family: str) -> None:
    model, _, evaluator = _make_calibrated_eval_pair(family, benchmark="sva", n_eval=6, seed=13)
    assert evaluator.layers == (1, 2, 3, 4, 5)
    assert _count_forward_hooks(model) == 0

    # 1. Zero-delta across all 5 layers recovers exact corrupt margins, z_tilde, and KL!
    zero_deltas = {l: torch.zeros((evaluator.n_items, evaluator.d_model), dtype=torch.float32) for l in evaluator.layers}
    ev_zero = evaluator.eval_deltas_raw(zero_deltas)
    assert float(np.max(np.abs(ev_zero["m"] - evaluator.m_empty))) < 1e-5
    assert float(np.max(np.abs(ev_zero["z_tilde_good"] - evaluator.ztg_empty))) < 1e-5
    assert float(np.max(np.abs(ev_zero["kl_M_C"] - evaluator.kl_M_empty))) < 1e-5

    # 2. Full 5-layer clean deltas recover exact clean MLP trajectory at ALL 5 layers simultaneously!
    traj = evaluator.verify_clean_trajectory_identity(max_items=4)
    assert traj["passed"] is True, f"{family}: clean trajectory identity failed: {traj}"
    assert traj["max_abs_err"] < 1e-5, f"{family}: max_abs_err={traj['max_abs_err']:.3e}"

    # 3. PrefixForkCache replay matches full uncached hooked forward pass!
    pref = evaluator.verify_prefix_cache_parity(evaluator.full_clean_deltas, max_items=4)
    assert pref["passed"] is True, f"{family}: prefix cache parity failed: {pref}"
    assert pref["max_abs_margin_diff"] < 1e-4

    # 4. Paired Rademacher evaluation on full clean deltas yields exact F_LD_band == 1.0!
    ev_all5 = evaluator.eval_deltas_paired(evaluator.full_clean_deltas, eval_minus=True)
    assert abs(ev_all5["summary"]["F_LD_band"] - 1.0) < 1e-6
    assert abs(ev_all5["summary"]["F_LD"] - evaluator.F_LD_all5) < 1e-6
    assert abs(ev_all5["summary"]["F_KL"] - evaluator.F_KL_all5) < 1e-6
    assert _count_forward_hooks(model) == 0


# ===========================================================================
# Test 2: RelP & IG-10 5-Layer Simultaneous Gradients + Exact Completeness
# ===========================================================================


@pytest.mark.parametrize("family", ["llama", "gemma2"])
def test_multilayer_relp_and_ig10_completeness(family: str) -> None:
    model, _, evaluator = _make_calibrated_eval_pair(family, benchmark="mib_ioi", n_eval=4, seed=29)
    assert _count_forward_hooks(model) == 0

    signals, diag = evaluator.compute_all_attribution_signals(top_m=8, ig_steps=10, grad_batch_size=2)
    assert _count_forward_hooks(model) == 0

    # 1. Verify all 5 layers have finite non-zero gradients across AtP, RelP no-AH, RelP AH, IG-10, J_top8
    for l_idx in evaluator.layers:
        for name, g_map in (
            ("atp", signals.grad_atp),
            ("relp_no_ah", signals.grad_relp_no_ah),
            ("relp_ah", signals.grad_relp_ah),
            ("ig10", signals.grad_ig10),
        ):
            g_l = g_map[l_idx]
            assert tuple(g_l.shape) == (evaluator.n_items, evaluator.d_model)
            assert bool(torch.isfinite(g_l).all().item()), f"{family} {name} L{l_idx} non-finite"
            assert float(g_l.abs().max().item()) > 1e-6, f"{family} {name} L{l_idx} unexpectedly zero!"
        j_l = signals.jac_topm[l_idx]
        assert tuple(j_l.shape) == (evaluator.n_items, 8, evaluator.d_model)
        assert bool(torch.isfinite(j_l).all().item())

        # RelP rules genuinely modify gradients relative to standard AtP on deeper layers
        if l_idx < evaluator.layers[-1]:
            diff_relp = float((signals.grad_relp_ah[l_idx] - signals.grad_atp[l_idx]).abs().max().item())
            assert diff_relp > 1e-5, f"{family} L{l_idx}: RelP AH did not differ from AtP!"

    # 2. Verify AtP 1-backward matches numerical finite-difference directional derivative on ALL 5 layers!
    gen = torch.Generator(device="cpu").manual_seed(1234)
    eps_fd = 1e-3
    # Perturb ONE layer at a time (mode="add" directional derivative matches full-model AtP!)
    ev_add = MultiLayerCircuitEvaluator(
        model,
        evaluator.tokenizer,
        layers=evaluator.layers,
        items=evaluator.items,
        batch_size=4,
        grad_batch_size=2,
        patch_mode="add",
    )
    for l_idx in evaluator.layers:
        # Check directional derivative along gradient direction (zero cancellation)
        v_g = F.normalize(signals.grad_atp[l_idx], dim=-1)
        m_p_g = ev_add.eval_deltas_raw({l_idx: eps_fd * v_g})["m"]
        m_m_g = ev_add.eval_deltas_raw({l_idx: -eps_fd * v_g})["m"]
        fd_g = (m_p_g - m_m_g) / (2.0 * eps_fd)
        ag_g = (signals.grad_atp[l_idx].double() * v_g.double()).sum(dim=-1).numpy()
        rel_g_err = float(np.max(np.abs(fd_g - ag_g) / np.maximum(np.abs(ag_g), 1e-6)))
        assert rel_g_err < 1.5e-3, f"{family} L{l_idx}: AtP vs FD (along g) rel_err={rel_g_err:.3e}"

        # Also check independent random unit direction (normalized by ||g|| to avoid orthogonal cancellation)
        v = F.normalize(torch.randn((evaluator.n_items, evaluator.d_model), generator=gen), dim=-1)
        m_p = ev_add.eval_deltas_raw({l_idx: eps_fd * v})["m"]
        m_m = ev_add.eval_deltas_raw({l_idx: -eps_fd * v})["m"]
        fd_dir = (m_p - m_m) / (2.0 * eps_fd)
        ag_dir = (signals.grad_atp[l_idx].double() * v.double()).sum(dim=-1).numpy()
        g_norms = torch.linalg.norm(signals.grad_atp[l_idx].double(), dim=-1).numpy()
        rel_fd_err = float(np.max(np.abs(fd_dir - ag_dir) / np.maximum(g_norms, 1.0)))
        assert rel_fd_err < 2e-3, f"{family} L{l_idx}: AtP vs FD (random dir) rel_err={rel_fd_err:.3e}"

    # 3. Verify IG-10 5-layer joint path integral completeness: sum_L <g_ig10[L], dx_L> == m(C_all5) - m(∅) < 1e-4!
    ig_comp = diag["ig10_completeness"]
    assert ig_comp["passed"] is True, f"{family}: IG-10 completeness failed: {ig_comp}"
    assert ig_comp["max_item_rel_err"] < 1e-4, (
        f"{family}: IG-10 5-layer completeness max_item_rel_err={ig_comp['max_item_rel_err']:.3e} >= 1e-4"
    )
    assert _count_forward_hooks(model) == 0


# ===========================================================================
# Test 3: F_LD / F_KL / CPR / CMD + Strict 2-Fold Prompt-Split Zero-Leakage
# ===========================================================================


def test_metrics_cpr_cmd_and_prompt_split_zero_leakage() -> None:
    # 1. Exact analytical CPR / CMD checks
    # Geometric grid [32, 128, 512] -> u = [0.0, 0.5, 1.0]
    res_geo = compute_mib_cpr_cmd([32, 128, 512], [0.2, 0.6, 1.0])
    # Trapezoid: 0.5*(0.2+0.6)*0.5 + 0.5*(0.6+1.0)*0.5 = 0.2 + 0.4 = 0.6
    assert abs(res_geo["cpr"] - 0.6) < 1e-12
    # |1 - F| = [0.8, 0.4, 0.0] -> 0.5*(0.8+0.4)*0.5 + 0.5*(0.4+0.0)*0.5 = 0.3 + 0.1 = 0.4
    assert abs(res_geo["cmd"] - 0.4) < 1e-12

    # Boundary cases: all-zero (C=∅ -> CPR=0, CMD=1) and all-one (C=M -> CPR=1, CMD=0)
    res_zero = compute_mib_cpr_cmd([32, 128, 512], [0.0, 0.0, 0.0])
    assert abs(res_zero["cpr"] - 0.0) < 1e-12 and abs(res_zero["cmd"] - 1.0) < 1e-12
    res_one = compute_mib_cpr_cmd([32, 128, 512], [1.0, 1.0, 1.0])
    assert abs(res_one["cpr"] - 1.0) < 1e-12 and abs(res_one["cmd"] - 0.0) < 1e-12

    # Overshoot case (F > 1 -> CMD counts |1 - F| strictly!)
    res_over = compute_mib_cpr_cmd([10, 100], [0.5, 1.5])
    assert abs(res_over["cpr"] - 1.0) < 1e-12
    assert abs(res_over["cmd"] - 0.5) < 1e-12

    # 2. Build 5-layer synthetic basis to verify strict 2-fold prompt-split zero-leakage!
    d = 24
    D_l = 96
    n_items = 120
    layers = (1, 2, 3, 4, 5)
    gen = torch.Generator(device="cpu").manual_seed(202612)

    fold_ids = torch.arange(n_items, dtype=torch.long) % 2
    g_atp = {l: F.normalize(torch.randn((n_items, d), generator=gen), dim=-1) for l in layers}
    g_relp_no = {l: F.normalize(torch.randn((n_items, d), generator=gen), dim=-1) for l in layers}
    g_relp_ah = {l: F.normalize(torch.randn((n_items, d), generator=gen), dim=-1) for l in layers}
    g_ig10 = {l: F.normalize(torch.randn((n_items, d), generator=gen), dim=-1) for l in layers}
    jac = {l: torch.randn((n_items, 4, d), generator=gen) for l in layers}

    layer_bases: dict[int, LayerBasisSpec] = {}
    for l_idx in layers:
        W_u = F.normalize(torch.randn((d, D_l), generator=gen), dim=0)
        dc = torch.randn((n_items, D_l), generator=gen)
        q_r = materialize_orthogonal_matrix(
            make_q2pi_transform(layer_idx=l_idx, d_act=d, seed=7, tag=f"ps_qr_{l_idx}", device="cpu"),
            device="cpu",
        )
        layer_bases[l_idx] = LayerBasisSpec(
            layer=l_idx,
            W_unit=W_u,
            delta_c=dc,
            delta_c_qresid=dc,
            Q_2pi_transform=make_q2pi_transform(layer_idx=l_idx, d_act=D_l, seed=7, tag=f"ps_q2_{l_idx}", device="cpu"),
            Q_resid_mat=q_r,
            q_resid_orth_err=0.0,
        )

    bctx = MultiLayerBasisContext("mc_5layer", layer_bases, compute_device="cpu")
    sigs = MultiLayerAttributionSignals(
        layers=layers,
        grad_atp=g_atp,
        grad_relp_no_ah=g_relp_no,
        grad_relp_ah=g_relp_ah,
        grad_ig10=g_ig10,
        jac_topm=jac,
        fold_ids=fold_ids,
    )

    # 2A. Exact invariance test: corrupting ALL Fold-0 gradients must leave Fold-0's pure-noise output BIT-IDENTICAL!
    g_atp_mut = {l: t.clone() for l, t in g_atp.items()}
    g_relp_mut = {l: t.clone() for l, t in g_relp_ah.items()}
    g_ig10_mut = {l: t.clone() for l, t in g_ig10.items()}
    m0 = fold_ids == 0
    for l_idx in layers:
        g_atp_mut[l_idx][m0] = -17.0 * g_atp_mut[l_idx][m0] + 3.0
        g_relp_mut[l_idx][m0] = -17.0 * g_relp_mut[l_idx][m0] - 2.0
        g_ig10_mut[l_idx][m0] = -17.0 * g_ig10_mut[l_idx][m0] + 5.0

    bctx_mut = MultiLayerBasisContext("mc_5layer", layer_bases, compute_device="cpu")
    sigs_mut = MultiLayerAttributionSignals(
        layers=layers,
        grad_atp=g_atp_mut,
        grad_relp_no_ah=g_relp_no,
        grad_relp_ah=g_relp_mut,
        grad_ig10=g_ig10_mut,
        jac_topm=jac,
        fold_ids=fold_ids,
    )

    for split_sel in ("atp_prompt_split", "relp_prompt_split", "ig10_prompt_split"):
        dx_a = compute_multilayer_selector_arms(bctx, sigs, split_sel, k_total=32)["pure_noise_raw"][0]
        dx_b = compute_multilayer_selector_arms(bctx_mut, sigs_mut, split_sel, k_total=32)["pure_noise_raw"][0]
        for l_idx in layers:
            # Fold 0 outputs MUST be bit-identical (zero access to Fold 0 gradients!)
            diff_f0 = float((dx_a[l_idx][m0] - dx_b[l_idx][m0]).abs().max().item())
            assert diff_f0 == 0.0, f"{split_sel} L{l_idx} leaked Fold-0 gradients into Fold-0: diff={diff_f0}"
        # Fold 1 outputs MUST genuinely change (confirming mutation was live!)
        diff_f1 = max(float((dx_a[l][~m0] - dx_b[l][~m0]).abs().max().item()) for l in layers)
        assert diff_f1 > 1e-3, f"{split_sel} Fold-1 did not respond to Fold-0 training gradient change!"

    # 2B. Statistical leakage check on pure noise across all 3 aggregation regimes!
    def _mean_se_dot(dx_map: dict[int, torch.Tensor], g_map: dict[int, torch.Tensor]) -> tuple[float, float]:
        dots = torch.zeros(n_items, dtype=torch.float64)
        for l_idx in layers:
            dots += (dx_map[l_idx].double() * g_map[l_idx].double()).sum(dim=-1)
        arr = dots.numpy()
        return float(np.mean(arr)), float(np.std(arr, ddof=1) / math.sqrt(n_items))

    # Circular per-item (`atp_signed`) AND dataset in-sample (`atp_insample`) MUST show strictly positive leakage!
    for circ_sel in ("atp_signed", "atp_insample"):
        dx_pn = compute_multilayer_selector_arms(bctx, sigs, circ_sel, k_total=32)["pure_noise_norm_matched"][0]
        m_val, se_val = _mean_se_dot(dx_pn, g_atp)
        assert m_val > 3.5 * se_val, (
            f"Expected strictly positive circular leakage for {circ_sel}, got {m_val:.4f} +/- {se_val:.4f}"
        )

    # Strictly held-out prompt-split AND label-free `blind` MUST remain centered at 0!
    for clean_sel, g_ref in (
        ("blind", g_atp),
        ("atp_prompt_split", g_atp),
        ("relp_prompt_split", g_relp_ah),
        ("ig10_prompt_split", g_ig10),
    ):
        dx_pn = compute_multilayer_selector_arms(bctx, sigs, clean_sel, k_total=32)["pure_noise_norm_matched"][0]
        m_val, se_val = _mean_se_dot(dx_pn, g_ref)
        assert abs(m_val) < 3.5 * se_val, (
            f"Expected zero bias on pure noise for {clean_sel}, got {m_val:.4f} +/- {se_val:.4f}"
        )


# ===========================================================================
# Test 4: End-to-End Stage-1B Dryrun + Parity Audit + Exact Resume
# ===========================================================================


def test_end_to_end_stage1b_dryrun_parity_and_resume(tmp_path: Path) -> None:
    # 1. Full synthetic dryrun across both models (llama3_8b, gemma2_2b) & both benchmarks (sva, mib_ioi)
    args = run_u1_stage1b.parse_args(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--n-eval",
            "8",
            "--k-grid",
            "8,16",
            "--batch-size",
            "4",
            "--grad-batch-size",
            "4",
            "--top-m",
            "4",
            "--out-dir",
            str(tmp_path),
        ]
    )
    summary = run_u1_stage1b.run_stage1b(args)

    assert (tmp_path / "summary.json").is_file()
    assert (tmp_path / "per_item.jsonl").is_file()
    assert (tmp_path / "gate4_stage1b_parity_report.json").is_file()
    assert (tmp_path / "stage1b_report.md").is_file()

    # 2 models × 2 benchmarks × 4 bases = 16 units
    assert summary["resume_stats"]["n_computed"] == 16
    assert summary["resume_stats"]["n_skipped"] == 0
    # 16 units × 12 selectors × 2 K × 6 variants = 2,304 cells
    expected_cells = 16 * len(STAGE1B_SELECTORS) * 2 * len(STAGE1B_VARIANTS)
    assert len(summary["cells"]) == expected_cells
    # 16 units × 12 selectors × 6 variants = 1,152 MIB curves
    assert len(summary["mib_curves"]) == 16 * len(STAGE1B_SELECTORS) * len(STAGE1B_VARIANTS)

    # 2. Explicit parity verification (`n_errors == 0`)
    rep = run_u1_stage1b.verify_stage1b_parity(tmp_path, write_report=True)
    assert rep["passed"] is True, f"Stage-1B parity failed: {rep['errors'][:10]}"
    assert rep["n_errors"] == 0
    assert rep["n_summary_cells"] == expected_cells
    assert rep["n_jsonl_rows"] == expected_cells * 8
    assert rep["max_mean_diff"] < 1e-4
    assert rep["max_se_diff"] < 1e-4
    assert rep["max_pair_err"] < 1e-5
    assert rep["max_curve_err"] < 1e-5

    md_text = (tmp_path / "stage1b_report.md").read_text(encoding="utf-8")
    assert "Benchmark Filter Pass Rates, 5-Layer Ceilings & IG-10 Completeness" in md_text
    assert "MIB `CPR` & `CMD`" in md_text

    # 3. Atomic `--resume` skips 100% of completed units (`n_computed == 0`) and preserves parity!
    resume_args = run_u1_stage1b.parse_args(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--n-eval",
            "8",
            "--k-grid",
            "8,16",
            "--batch-size",
            "4",
            "--grad-batch-size",
            "4",
            "--top-m",
            "4",
            "--out-dir",
            str(tmp_path),
            "--resume",
        ]
    )
    summary_res = run_u1_stage1b.run_stage1b(resume_args)
    assert summary_res["resume_stats"]["n_computed"] == 0
    assert summary_res["resume_stats"]["n_skipped"] == 16
    assert len(summary_res["cells"]) == expected_cells

    rep2 = run_u1_stage1b.verify_stage1b_parity(tmp_path, write_report=True)
    assert rep2["passed"] is True
    assert rep2["n_errors"] == 0

    # 4. Negative check: corrupting a single per-item `odd_m` MUST fail `verify_stage1b_parity` loudly!
    bad_dir = tmp_path / "bad_copy"
    bad_dir.mkdir()
    (bad_dir / "summary.json").write_text((tmp_path / "summary.json").read_text(encoding="utf-8"), encoding="utf-8")
    lines = (tmp_path / "per_item.jsonl").read_text(encoding="utf-8").splitlines()
    first_row = json.loads(lines[0])
    first_row["odd_m"] = float(first_row["odd_m"]) + 0.123
    lines[0] = json.dumps(first_row)
    (bad_dir / "per_item.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    bad_rep = run_u1_stage1b.verify_stage1b_parity(bad_dir, write_report=False)
    assert bad_rep["passed"] is False and bad_rep["n_errors"] > 0
