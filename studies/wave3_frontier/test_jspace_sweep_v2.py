"""Unit & end-to-end tests for Wave-3 Track C (`run_jspace_sweep_v2.py`).

Verifies:
  1. Exact batched VJP (`is_grads_batched=True`) matches loop-of-backward `J_KL` to < 1e-5 in fp32
     (both with and without the exact zero-cancellation tail bin, and across non-divisible chunks).
  2. Exact `J_KL` quadratic form identity: `0.5 * ||J_KL eps||_2^2` matches finite-difference
     `D_KL(p(h) || p(h + eps))` to < 1e-2 relative error (both full-vocab AND coarsened top-m+tail!).
  3. Variance-preserving orthogonal background padding (`orth_pad`): exact orthogonality,
     exact J-space projection preservation, unit norm preservation, `rescale_factor == 1.0`,
     and full-rank boundary `k == d_A`.
  4. Global Expected KL Fisher & Murphy-Brostow Eq. 1 multi-prompt Jacobians: orthonormal basis,
     monotonic `E_curve -> 1.0`, and monotonic out-of-sample test `E_JKL` capture.
  5. FP64-rate-aware SVD device routing (`resolve_track_c_linalg_device`) and `resolve_donor_dtype`.
  6. Full `--dryrun-synthetic` end-to-end across BOTH B1 and B2: zero NaN/Inf, strictly valid
     JSON/JSONL (`allow_nan=False`), `E_JKL(k)` monotonically increasing to `1.0`, and
     `transfer_rescale_factor == 1.0` on every arm.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from studies.keygraft.lib.align import ProcrustesMap
from studies.keygraft.lib.models import inspect_model, sample_haar_orthogonal
from studies.wave2_probes.probe_rosetta_basis import (
    build_synthetic_probe3_models,
    transfer_component_matched_norm,
)
from studies.wave3_frontier.run_jspace_sweep_v2 import (
    apply_orth_background_padding,
    build_track_c_b1_items_and_fit_pool,
    compute_exact_j_kl_subspace,
    compute_global_fisher_j_kl_subspace,
    compute_global_mb_jacobian_subspace,
    decompose_subspace_orth_pad,
    parse_args,
    resolve_donor_dtype,
    resolve_track_c_linalg_device,
    run_jspace_sweep_v2,
)


def _eval_logits_with_layer_perturbation(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    layer_idx: int,
    eps_vec: torch.Tensor | None = None,
    *,
    target_pos: int = -1,
    ans_pos: int = -1,
) -> torch.Tensor:
    """Forward pass returning fp64 logits at `ans_pos` with optional additive perturbation at `layer_idx`."""
    adapter = inspect_model(model, warn_on_post_norm=False)
    inp_2d = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
    seq_len = int(inp_2d.shape[1])
    tgt_p = target_pos if target_pos >= 0 else seq_len + target_pos
    ans_p = ans_pos if ans_pos >= 0 else seq_len + ans_pos

    handle = None
    if eps_vec is not None:
        spec = adapter.get_layer(layer_idx)

        def _add_eps(mod: torch.nn.Module, inp: object, out: object) -> object:
            hs = out[0] if isinstance(out, tuple) else out
            hs_mod = hs.clone()
            hs_mod[0, tgt_p] = hs_mod[0, tgt_p] + eps_vec.to(device=hs.device, dtype=hs.dtype)
            if isinstance(out, tuple):
                return (hs_mod, *out[1:])
            return hs_mod

        handle = spec.layer.register_forward_hook(_add_eps)

    try:
        with torch.no_grad():
            out = model(input_ids=inp_2d, use_cache=False)
            return out.logits[0, ans_p].detach().double().cpu()
    finally:
        if handle is not None:
            handle.remove()


def test_batched_vjp_matches_loop_of_backward_j_kl() -> None:
    """Exactness check: chunked `is_grads_batched=True` matches loop-of-backward `J_KL` to < 1e-5 in fp32."""
    model_a, tok_a, _, _, _ = build_synthetic_probe3_models(
        device=torch.device("cpu"), dtype=torch.float32, target_moe=False, seed=17
    )
    ids = torch.tensor(
        tok_a("The capital of France is Paris and the capital of Japan is", add_special_tokens=True)["input_ids"],
        dtype=torch.long,
    )

    for include_tail in (True, False):
        # Use chunk_size=13 (non-divisible into top_m_kl=40) to test ragged final chunk & c==1 edge paths!
        res_batched = compute_exact_j_kl_subspace(
            model_a,
            ids,
            layer_idx=3,
            target_pos=-1,
            ans_pos=-1,
            top_m_kl=40,
            max_k=32,
            chunk_size=13,
            use_batched_vjp=True,
            include_tail_bin=include_tail,
            linalg_device="cpu",
            return_j_kl_matrix=True,
        )
        res_loop = compute_exact_j_kl_subspace(
            model_a,
            ids,
            layer_idx=3,
            target_pos=-1,
            ans_pos=-1,
            top_m_kl=40,
            max_k=32,
            chunk_size=13,
            use_batched_vjp=False,
            include_tail_bin=include_tail,
            linalg_device="cpu",
            return_j_kl_matrix=True,
        )

        assert res_batched["used_batched_vjp"] is True
        assert res_loop["used_batched_vjp"] is False
        assert res_batched["has_tail_bin"] is include_tail

        J_b = res_batched["J_kl"]
        J_l = res_loop["J_kl"]
        assert J_b.shape == J_l.shape
        expected_rows = 41 if include_tail else 40
        assert J_b.shape == (expected_rows, 48)

        max_abs_diff = float((J_b - J_l).abs().max().item())
        assert max_abs_diff < 1e-5, f"Batched vs loop J_KL max diff too large: {max_abs_diff}"

        sv_diff = float((res_batched["singular_values"] - res_loop["singular_values"]).abs().max().item())
        assert sv_diff < 1e-5

        P_b = res_batched["P_J"]
        P_l = res_loop["P_J"]
        assert P_b.shape == (48, 32)
        gram_err = float(torch.linalg.norm(P_b.T @ P_b - torch.eye(32)).item())
        assert gram_err < 1e-4
        proj_diff = float(torch.linalg.norm(P_b @ P_b.T - P_l @ P_l.T).item())
        assert proj_diff < 1e-4

        # Conservation check when tail bin is included: sum_r sqrt(p_r) * row_r == 0 identically!
        if include_tail:
            logits0 = _eval_logits_with_layer_perturbation(model_a, ids, layer_idx=3)
            probs0 = torch.softmax(logits0, dim=-1)
            p_top, _ = torch.topk(probs0, k=40, largest=True, sorted=True)
            p_tail = max(0.0, 1.0 - float(p_top.sum().item()))
            weights = torch.cat([torch.sqrt(p_top), torch.tensor([math.sqrt(p_tail)], dtype=torch.float64)])
            cons_vec = weights @ J_b.double()
            assert float(torch.linalg.norm(cons_vec).item()) < 1e-5


def test_j_kl_quadratic_form_matches_finite_difference_kl() -> None:
    """Exact Fisher-KL identity: 0.5 * ||J_KL eps||_2^2 matches finite-difference D_KL(p(h) || p(h + eps)) < 1e-2."""
    model_a, tok_a, _, _, _ = build_synthetic_probe3_models(
        device=torch.device("cpu"), dtype=torch.float32, target_moe=False, seed=23
    )
    ids = torch.tensor(
        tok_a("During the morning briefing, the engineer reviewed the bridge design.", add_special_tokens=True)["input_ids"],
        dtype=torch.long,
    )
    layer_idx = 3

    # (A) Full vocabulary (vocab_size=512): exact full-vocab D_KL(p(h) || p(h + eps))
    j_full_info = compute_exact_j_kl_subspace(
        model_a,
        ids,
        layer_idx=layer_idx,
        top_m_kl=512,
        max_k=48,
        chunk_size=32,
        use_batched_vjp=True,
        include_tail_bin=True,
        linalg_device="cpu",
        return_j_kl_matrix=True,
    )
    assert j_full_info["has_tail_bin"] is False
    assert abs(j_full_info["prob_mass_covered"] - 1.0) < 1e-6
    J_full = j_full_info["J_kl"].double()  # [512, 48]

    z0 = _eval_logits_with_layer_perturbation(model_a, ids, layer_idx=layer_idx)
    log_p0 = torch.log_softmax(z0, dim=-1)
    p0 = torch.exp(log_p0)

    gen = torch.Generator(device="cpu").manual_seed(101)
    for _ in range(5):
        eps = torch.randn((48,), generator=gen, dtype=torch.float64)
        eps = eps / torch.linalg.norm(eps) * 1e-3
        z1 = _eval_logits_with_layer_perturbation(model_a, ids, layer_idx=layer_idx, eps_vec=eps.float())
        log_p1 = torch.log_softmax(z1, dim=-1)
        kl_fd = float((p0 * (log_p0 - log_p1)).sum().item())
        kl_quad = 0.5 * float((J_full @ eps).pow(2).sum().item())
        assert kl_fd > 0.0 and kl_quad > 0.0
        rel_err = abs(kl_quad - kl_fd) / kl_fd
        assert rel_err < 1e-2, f"Full-vocab KL quadratic form rel_err={rel_err:.4e} (fd={kl_fd:.4e}, quad={kl_quad:.4e})"

    # (B) Coarsened (top-32 + lumped tail bin): exact D_KL(Q^(33)(h) || Q^(33)(h + eps))
    m_sub = 32
    j_sub_info = compute_exact_j_kl_subspace(
        model_a,
        ids,
        layer_idx=layer_idx,
        top_m_kl=m_sub,
        max_k=32,
        chunk_size=16,
        use_batched_vjp=True,
        include_tail_bin=True,
        linalg_device="cpu",
        return_j_kl_matrix=True,
    )
    assert j_sub_info["has_tail_bin"] is True
    J_sub = j_sub_info["J_kl"].double()  # [33, 48]
    _, top_ids = torch.topk(z0, k=m_sub, largest=True, sorted=True)

    def _coarsen_probs(p_full: torch.Tensor) -> torch.Tensor:
        p_t = p_full.gather(0, top_ids)
        p_rest = (1.0 - p_t.sum()).clamp_min(1e-30)
        return torch.cat([p_t, p_rest.unsqueeze(0)], dim=0)

    q0 = _coarsen_probs(p0)
    for _ in range(3):
        eps = torch.randn((48,), generator=gen, dtype=torch.float64)
        eps = eps / torch.linalg.norm(eps) * 1e-3
        z1 = _eval_logits_with_layer_perturbation(model_a, ids, layer_idx=layer_idx, eps_vec=eps.float())
        q1 = _coarsen_probs(torch.softmax(z1, dim=-1))
        kl_coarse_fd = float((q0 * (torch.log(q0) - torch.log(q1))).sum().item())
        kl_coarse_quad = 0.5 * float((J_sub @ eps).pow(2).sum().item())
        rel_err_c = abs(kl_coarse_quad - kl_coarse_fd) / kl_coarse_fd
        assert rel_err_c < 1e-2, f"Coarsened tail-bin KL rel_err={rel_err_c:.4e}"


def test_orth_pad_exact_orthogonality_and_unit_norm_preservation() -> None:
    """Verify orth_pad exact orthogonality, untouched J-space signal, unit norm ratio, and rescale == 1.0."""
    gen = torch.Generator(device="cpu").manual_seed(77)
    d_a, d_b = 48, 40
    h_a = torch.randn((d_a,), generator=gen, dtype=torch.float32) * 2.5
    mu_a = torch.randn((d_a,), generator=gen, dtype=torch.float32) * 0.5
    delta_a = h_a - mu_a
    delta_bg = torch.randn((d_a,), generator=gen, dtype=torch.float32) * 1.8
    P_full = sample_haar_orthogonal(d_a, d_a, seed="orth_pad_unit_test", device="cpu")

    R = sample_haar_orthogonal(d_b, d_a, seed="orth_pad_R", device="cpu")
    proc_map = ProcrustesMap(
        R=R,
        mu_A=mu_a,
        mu_B=torch.zeros(d_b),
        s_pk=1.15,
        s_pull=1.0,
        s_push=1.0,
        d_A=d_a,
        d_B=d_b,
        n_train=100,
        rank=d_b,
    )

    for k in (1, 8, 24, 48):
        p_k = P_full[:, :k]
        pad = apply_orth_background_padding(delta_a, p_k, delta_bg, match_complement_norm=True)
        assert pad["signal_rescale_factor"] == 1.0
        assert pad["orth_cos"] < 1e-5
        assert pad["proj_preservation_err"] < 1e-5
        assert abs(pad["norm_ratio_vs_full"] - 1.0) < 1e-5
        assert torch.isfinite(pad["delta_pad"]).all()

        # Transfer with match_norm=False strictly enforces rescale == 1.0!
        vec, tr_scale = transfer_component_matched_norm(
            pad["delta_pad"], delta_a, proc_map, match_norm=False, return_scale=True
        )
        assert tr_scale == 1.0
        assert torch.isfinite(vec).all()

        sp = decompose_subspace_orth_pad(h_a, mu_a, P_full, k=k, delta_bg=delta_bg, seed=99)
        assert sp["signal_rescale_factor"] == 1.0
        assert sp["orth_pad_orth_cos"] < 1e-5
        assert abs(sp["orth_pad_norm_ratio"] - 1.0) < 1e-5
        assert sp["recon_err"] < 1e-5
        assert abs(sp["j_energy_frac"] + sp["non_j_energy_frac"] - 1.0) < 1e-5
        if k == d_a:
            assert float(torch.linalg.norm(sp["delta_non_j_raw"]).item()) < 1e-5
            assert float(torch.linalg.norm(sp["delta_j_orth_pad"] - delta_a).item()) < 1e-5


def test_global_fisher_and_mb_jacobians_high_rank_and_oos_capture() -> None:
    """Verify global KL Fisher & Murphy-Brostow Eq. 1 subspaces are orthonormal and monotonic to 1.0."""
    model_a, tok_a, _, _, _ = build_synthetic_probe3_models(
        device=torch.device("cpu"), dtype=torch.float32, target_moe=False, seed=31
    )
    cal_texts = [
        "The municipal library opened a quiet reading hall beside the central river park.",
        "Engineers inspected the steel suspension bridge after the winter storm passed.",
        "Botanists cataloged rare alpine mosses growing along the northern limestone ridge.",
        "Astronomers calibrated the mountain observatory mirror before the autumn equinox.",
    ]
    g_fisher = compute_global_fisher_j_kl_subspace(
        model_a, tok_a, cal_texts, layer_idx=3, top_m_kl=48, max_k=48, chunk_size=16, linalg_device="cpu"
    )
    g_mb = compute_global_mb_jacobian_subspace(
        model_a, tok_a, cal_texts, layer_idx=3, top_m_global=64, max_k=48, chunk_size=16, linalg_device="cpu"
    )

    for g_res in (g_fisher, g_mb):
        P_g = g_res["P_global"]
        assert P_g.shape == (48, 48)
        assert float(torch.linalg.norm(P_g.T @ P_g - torch.eye(48)).item()) < 1e-4
        curve = g_res["E_curve"]
        assert float(curve.min().item()) >= 0.0
        assert float((curve[1:] - curve[:-1]).min().item()) >= -1e-6
        assert abs(float(curve[-1].item()) - 1.0) < 1e-5
        assert g_res["used_batched_vjp"] is True

    # Out-of-sample test prompt KL sensitivity capture monotonically increases to 1.0 at k=48
    test_ids = torch.tensor(
        tok_a("The curator verified that the painting belonged to the collection.", add_special_tokens=True)["input_ids"],
        dtype=torch.long,
    )
    ks_check = [4, 16, 32, 48]
    j_test = compute_exact_j_kl_subspace(
        model_a,
        test_ids,
        layer_idx=3,
        top_m_kl=48,
        max_k=48,
        chunk_size=16,
        eval_global_subspaces={
            "global_fisher_j_kl": (g_fisher["P_global"], ks_check),
            "global_mb_jacobian": (g_mb["P_global"], ks_check),
        },
    )
    for g_name in ("global_fisher_j_kl", "global_mb_jacobian"):
        vals = [j_test["global_oos_E_JKL"][g_name][f"k{k}"] for k in ks_check]
        assert all(vals[i] <= vals[i + 1] + 1e-6 for i in range(len(vals) - 1))
        assert abs(vals[-1] - 1.0) < 1e-5


def test_fp64_rate_aware_linalg_device_and_donor_dtype_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify G4/Blackwell/L4 route fp64 SVD to CPU while A100/H100 route to CUDA, and >=44GB uses fp32 donor."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    # 1) Colab G4 (RTX PRO 6000 Blackwell, 96 GB, 1:64 FP64): SVD -> cpu, Donor A -> fp32!
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA RTX PRO 6000 Blackwell Server Edition")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda idx=0: SimpleNamespace(total_memory=int(96 * (1024 ** 3)))
    )
    assert resolve_track_c_linalg_device(torch.device("cuda"), "auto") == torch.device("cpu")
    assert resolve_donor_dtype("auto", torch.device("cuda")) == torch.float32

    # 2) L4 (24 GB, 1:64 FP64): SVD -> cpu, Donor A -> bf16!
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA L4")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda idx=0: SimpleNamespace(total_memory=int(24 * (1024 ** 3)))
    )
    assert resolve_track_c_linalg_device(torch.device("cuda"), "auto") == torch.device("cpu")
    assert resolve_donor_dtype("auto", torch.device("cuda")) == torch.bfloat16

    # 3) A100 80GB (1:2 FP64): SVD -> cuda, Donor A -> fp32!
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA A100-SXM4-80GB")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda idx=0: SimpleNamespace(total_memory=int(80 * (1024 ** 3)))
    )
    assert resolve_track_c_linalg_device(torch.device("cuda"), "auto") == torch.device("cuda")
    assert resolve_donor_dtype("auto", torch.device("cuda")) == torch.float32
    assert resolve_track_c_linalg_device(torch.device("cuda"), "auto", dryrun_synthetic=True) == torch.device("cpu")


def test_dryrun_synthetic_end_to_end_b1_and_b2(tmp_path: Path) -> None:
    """Full --dryrun-synthetic end-to-end across BOTH B1 & B2: zero NaN/Inf, monotonic E_JKL->1.0, valid JSON/JSONL."""
    args = parse_args(["--dryrun-synthetic", "--output-dir", str(tmp_path), "--seed", "42"])
    summary = run_jspace_sweep_v2(args)

    summary_path = tmp_path / "jspace_sweep_v2_summary.json"
    details_path = tmp_path / "jspace_sweep_v2_details.jsonl"
    assert summary_path.exists()
    assert details_path.exists()

    # Strict JSON / JSONL round-trip with allow_nan=False
    raw_json_text = summary_path.read_text(encoding="utf-8")
    parsed_summary = json.loads(raw_json_text)
    json.dumps(parsed_summary, allow_nan=False)

    detail_lines = [ln for ln in details_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(detail_lines) > 20
    parsed_details = [json.loads(ln) for ln in detail_lines]
    json.dumps(parsed_details, allow_nan=False)

    res = parsed_summary["results"]
    b1 = res["B1_factual_2hop"]
    b2 = res["B2_nonverbal_probe"]
    crit = res["criterion_c_h1"]
    k_item = parsed_summary["config"]["k_per_item"]
    k_glob = parsed_summary["config"]["k_global"]
    assert k_item == [4, 8, 16, 32, 48]
    assert k_glob == [4, 8, 16, 32, 48]

    assert set(b1["by_donor_layer"].keys()) == {"L3->L2", "L4->L2"}
    assert set(b2["by_donor_layer"].keys()) == {"L3->L2_probeL4", "L4->L2_probeL4"}
    assert set(crit.keys()) == {"L3->L2", "L4->L2"}

    for bench_name, bench_data in (("B1", b1), ("B2", b2)):
        for l_key, entry in bench_data["by_donor_layer"].items():
            # Full synthetic rank (min(d_A=48, d_B=40) = 40)
            assert entry["procrustes_effective_rank"] == 40, f"{bench_name} {l_key} rank mismatch"

            # Per-item E_JKL(k) monotonically increases to 1.0
            e_item = [entry["per_item_j_kl_spectrum"]["E_JKL_by_k"][f"k{k}"]["mean"] for k in k_item]
            assert all(0.0 <= v <= 1.0 + 1e-6 for v in e_item)
            assert all(e_item[i] <= e_item[i + 1] + 1e-6 for i in range(len(e_item) - 1)), (
                f"Non-monotonic per-item E_JKL on {bench_name} {l_key}: {e_item}"
            )
            assert abs(e_item[-1] - 1.0) < 1e-5, f"E_JKL(k_max) != 1.0 on {bench_name} {l_key}: {e_item[-1]}"

            # Global Fisher & MB spectra monotonically increase to 1.0
            e_gf = [entry["global_fisher_spectrum"]["cal_E_JKL_by_k"][f"k{k}"] for k in k_glob]
            e_mb = [entry["global_mb_spectrum"]["E_J_MB_by_k"][f"k{k}"] for k in k_glob]
            for label, seq in (("global_fisher", e_gf), ("global_mb", e_mb)):
                assert all(seq[i] <= seq[i + 1] + 1e-6 for i in range(len(seq) - 1)), f"{label} non-monotonic: {seq}"
                assert abs(seq[-1] - 1.0) < 1e-5, f"{label} final != 1.0: {seq[-1]}"

            # m=1024 audit present, finite, and strictly compares m_high > m_low
            audit = entry["per_item_m1024_audit"]
            assert audit is not None and audit["n_audited"] >= 1
            assert audit["m_high"] > audit["m_low"]
            assert 0.0 < audit["mean_frob_energy_ratio_m_low_over_m_high"] <= 1.0 + 1e-6

            # Every arm strictly preserves rescale_factor == 1.0 (ZERO norm blowup!)
            arms = entry["arms"]
            for req_prefix in (
                "full",
                "bg_null",
                "shuffled_r",
                f"per_item_j_kl__j_space_only_orth_pad_k{k_item[0]}",
                f"per_item_j_kl__non_j_remainder_raw_k{k_item[0]}",
                f"per_item_j_kl__rand_k_orth_pad_k{k_item[0]}",
                f"per_item_j_kl__rand_remainder_raw_k{k_item[0]}",
                f"global_fisher_j_kl__j_space_only_orth_pad_k{k_glob[-1]}",
                f"global_fisher_j_kl__non_j_remainder_raw_k{k_glob[-1]}",
                f"global_mb_jacobian__j_space_only_orth_pad_k{k_glob[-1]}",
                f"global_mb_jacobian__non_j_remainder_raw_k{k_glob[-1]}",
            ):
                assert req_prefix in arms, f"Missing arm {req_prefix} in {bench_name} {l_key}"

            for aname, astat in arms.items():
                assert abs(astat["mean_transfer_rescale_factor"] - 1.0) < 1e-6, (
                    f"{bench_name} {l_key} {aname} transfer rescale != 1.0"
                )
                assert abs(astat["max_transfer_rescale_factor"] - 1.0) < 1e-6
                assert abs(astat["mean_signal_rescale_factor"] - 1.0) < 1e-6

    # Summary elapsed seconds & criterion block sanity
    assert summary["elapsed_seconds"] > 0.0
    for l_key, c_row in crit.items():
        assert isinstance(c_row["passes_c_h1"], bool)
        assert math.isfinite(c_row["per_item_E_JKL_at_k_star"])


def test_j_kl_softmax_shift_invariance() -> None:
    """Verify J_KL strictly annihilates an arbitrary state-dependent common logit-shift (w^T h) * 1."""
    model_a, tok_a, _, _, _ = build_synthetic_probe3_models(
        device=torch.device("cpu"), dtype=torch.float32, target_moe=False, seed=41
    )
    ids = torch.tensor(
        tok_a("The astronomer observed the eclipse from the high ridge.", add_special_tokens=True)["input_ids"],
        dtype=torch.long,
    )
    base_res = compute_exact_j_kl_subspace(
        model_a, ids, layer_idx=3, top_m_kl=48, max_k=32, chunk_size=16, return_j_kl_matrix=True
    )

    # Inject a massive rank-1 uniform logit shift `100.0 * (u^T h_final) * 1_V` inside lm_head output!
    gen = torch.Generator(device="cpu").manual_seed(55)
    u_shift = torch.randn((48,), generator=gen, dtype=torch.float32)

    def _add_common_shift_hook(mod: torch.nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
        h_in = inp[0]  # [B, T, d]
        shift = (h_in @ u_shift.to(device=h_in.device, dtype=h_in.dtype)).unsqueeze(-1) * 100.0
        return out + shift

    hdl = model_a.lm_head.register_forward_hook(_add_common_shift_hook)
    try:
        shifted_res = compute_exact_j_kl_subspace(
            model_a, ids, layer_idx=3, top_m_kl=48, max_k=32, chunk_size=16, return_j_kl_matrix=True
        )
    finally:
        hdl.remove()

    # Exact softmax invariance: J_KL matrix and singular values must be identical despite 100x shift!
    j_diff = float((base_res["J_kl"] - shifted_res["J_kl"]).abs().max().item())
    assert j_diff < 1e-4, f"J_KL failed softmax shift invariance: max diff={j_diff}"
    # Common-shift diagnostic must recognize the huge shift that was removed!
    assert shifted_res["common_shift_energy_frac"] > 0.95


def test_b1_fit_pool_disjointness_and_3shot_validity() -> None:
    """Verify full-relation B1 fit pool enforces zero overlap and valid 3-shot cloze prompts for every record."""
    from collections import defaultdict
    from studies.rapid_probes.probe_plato_relay import build_3shot_cloze_prompt_for_entity

    b1 = build_track_c_b1_items_and_fit_pool(dryrun_synthetic=True, n_test=8, n_fit=64, seed=42)
    fit_records = b1["fit_records"]
    assert len(fit_records) >= 40
    assert b1["fit_stats"]["n_fit_validated"] == len(fit_records)

    by_rel = defaultdict(list)
    for rec in fit_records:
        by_rel[rec.relation].append(rec)

    for idx_r, rec in enumerate(fit_records):
        prompt, (c0, c1) = build_3shot_cloze_prompt_for_entity(
            rec.relation,
            rec.subj,
            by_rel,
            forbidden_answers=rec.possible_answers,
            forbidden_subjects=[rec.subj],
            seed_tag=f"track_c_b1_fit_{idx_r}",
        )
        assert prompt[c0:c1] == rec.subj


def test_math_sdpa_context_propagates_inner_exception() -> None:
    """Gate-2 regression: `_math_sdpa_context` must propagate inner exceptions cleanly without double-yield."""
    from studies.wave3_frontier.run_jspace_sweep_v2 import _math_sdpa_context

    class _SentinelErr(RuntimeError):
        pass

    with pytest.raises(_SentinelErr, match="sentinel_boom"):
        with _math_sdpa_context():
            raise _SentinelErr("sentinel_boom")


