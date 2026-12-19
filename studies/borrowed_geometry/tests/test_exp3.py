"""Gate-2 local CPU unit tests for Borrowed Geometry Experiment 3."""
from __future__ import annotations

import json
import math
import time

import torch
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
)

from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, RoPETransformer
from studies.borrowed_geometry.lib.mechanistic import (
    _rankdata_avg,
    _rankdata_avg_batched,
    _spearman_batched_last_dim,
    probe_continuous_task_attention,
    probe_english_heads,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
    RealRotatedTabularTask,
    eval_c1_analytical_baselines,
    preprocess_tabular_splits,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel
from studies.borrowed_geometry.run_exp2 import _MockTokenizer
from studies.borrowed_geometry.run_exp3 import parse_args, run_exp3


def test_rankdata_avg_batched_exact_tie_parity():
    cases = [
        torch.tensor([10.0, 20.0, 20.0, 20.0, 30.0]),
        torch.tensor([5.0, 5.0, 1.0, 5.0, 1.0]),
        torch.tensor([0.0, -0.0, 0.0, 0.0, 0.0]),
        torch.tensor([3.14, -2.71, 0.0, -2.71, 3.14, 1.0]),
        torch.tensor([7.0]),
    ]
    for v in cases:
        ref = _rankdata_avg(v.double())
        got = _rankdata_avg_batched(v)
        assert got.dtype == torch.float64
        assert torch.equal(got, ref), f"Mismatch on {v}: got={got}, ref={ref}"

    # Multi-dimensional batched stress test with random quantized ties + continuous values
    gen = torch.Generator().manual_seed(123)
    mat = torch.randint(-3, 4, (4, 5, 17), generator=gen).to(torch.float32)
    mat[0, 0, :] = 0.0  # all zeros row
    mat[1, 2, :] = torch.randn(17, generator=gen)  # distinct continuous floats
    got_3d = _rankdata_avg_batched(mat)
    assert got_3d.shape == (4, 5, 17) and got_3d.dtype == torch.float64
    for i in range(4):
        for j in range(5):
            ref = _rankdata_avg(mat[i, j].double())
            assert torch.allclose(got_3d[i, j], ref, atol=0.0, rtol=0.0)

    # Batched Spearman handles constant / near-constant rows cleanly (returns 0.0)
    a = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0], [1.0, 1.0 + 1e-14, 1.0, 1.0]], dtype=torch.float64)
    b = torch.tensor([[10.0, 20.0, 30.0, 40.0], [1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]], dtype=torch.float64)
    rhos = _spearman_batched_last_dim(a, b)
    assert abs(rhos[0].item() - 1.0) < 1e-12
    assert rhos[1].item() == 0.0
    assert rhos[2].item() == 0.0


def test_mistral_sliding_window_parity_and_continuous_attention_probes():
    torch.manual_seed(0)
    # 1. Mistral sliding window exact parity at T > sliding_window
    m_cfg = MistralConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
        num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=128,
        sliding_window=12, rope_theta=10_000.0,
    )
    hf_mistral = MistralForCausalLM(m_cfg).eval()
    x_long = torch.randn(1, 24, 32)  # T=24 > sliding_window=12
    with torch.no_grad():
        ref = hf_mistral.model(inputs_embeds=x_long, output_hidden_states=True, use_cache=False).hidden_states[3]
    sl_m = FrozenHFSlice.from_hf_model(hf_mistral, start=0, end=2, compute_dtype=torch.float32)
    with torch.no_grad():
        got = sl_m(x_long)
    assert (got - ref).abs().max().item() < 1e-4

    # 2. Continuous attention probes on synthetic C1 linear, Real Tabular, and C2 LDS
    l_cfg = LlamaConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
        num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=128,
        rope_theta=500_000.0,
    )
    hf_llama = LlamaForCausalLM(l_cfg).eval()
    tok = _MockTokenizer(vocab_size=128, bos_token_id=1, eos_token_id=2)
    eng_probe = probe_english_heads(
        hf_model=hf_llama, tokenizer=tok, layer_indices=[1, 2, 3, 4],
        device="cpu", n_passages=4, repeat_len=8,
    )

    sl = FrozenHFSlice.from_hf_model(hf_llama, start=1, end=4, compute_dtype=torch.float32)
    w_before = [p.detach().clone() for p in sl.parameters()]
    orig_impl = sl.attn_impl
    orig_layer_impls = [getattr(lyr.self_attn.config, "_attn_implementation", None) for lyr in sl.layers]

    # C1 linear
    t_c1 = InContextLinearRegressionTask(d=8, noise_std=0.1)
    m_c1 = LinearTransferModel(sl, t_c1.input_dim, t_c1.output_dim, init_seed=0, loss_kind="mse")
    res_c1 = probe_continuous_task_attention(
        m_c1, t_c1, eng_probe, device="cpu", task_kind="c1_linear",
        length=10, n_samples=16, batch_size=8, seed=23456,
    )
    assert res_c1["n_heads_total"] == 32
    assert len(res_c1["heads"]) == 32
    assert len(res_c1["top10_induction_heads"]) == 10
    assert len(res_c1["top10_bind_heads"]) == 10
    assert set(res_c1["correlations"].keys()) == {
        "english_prev_token_vs_y_to_x_bind",
        "english_induction_vs_y_slot_raw_awcos",
        "english_induction_vs_y_slot_dot_spearman",
        "english_induction_vs_y_slot_cos_spearman",
        "english_dup_token_vs_x_slot_raw_awcos",
    }
    for c in res_c1["correlations"].values():
        assert math.isfinite(c["rho"]) and -1.0 <= c["rho"] <= 1.0
        assert 0.0 < c["p_value"] <= 1.0

    # Real tabular
    gen = torch.Generator().manual_seed(7)
    t_real = RealRotatedTabularTask(torch.randn(64, 8, generator=gen), torch.randn(64, generator=gen))
    res_real = probe_continuous_task_attention(
        m_c1, t_real, eng_probe, device="cpu", task_kind="real_tabular",
        length=10, n_samples=16, batch_size=8, seed=23456,
    )
    assert res_real["task_kind"] == "real_tabular" and res_real["n_heads_total"] == 32

    # C2 LDS
    t_c2 = InContextLDSTask(d=6, rho=0.98)
    m_c2 = LinearTransferModel(sl, t_c2.input_dim, t_c2.output_dim, init_seed=0, loss_kind="mse")
    res_c2 = probe_continuous_task_attention(
        m_c2, t_c2, eng_probe, device="cpu", task_kind="c2_lds",
        length=12, n_samples=16, batch_size=8, seed=23456,
    )
    assert res_c2["n_heads_total"] == 32
    assert len(res_c2["top10_induction_heads"]) == 10
    assert len(res_c2["top10_bind_heads"]) == 10
    assert set(res_c2["correlations"].keys()) == {
        "english_prev_token_vs_trans_bind",
        "english_induction_vs_shifted_raw_awcos",
        "english_induction_vs_shifted_dot_spearman",
        "english_induction_vs_shifted_cos_spearman",
        "english_dup_token_vs_unshifted_raw_awcos",
    }
    for c in res_c2["correlations"].values():
        assert math.isfinite(c["rho"]) and -1.0 <= c["rho"] <= 1.0
        assert 0.0 < c["p_value"] <= 1.0

    # Clean restoration + zero weight mutation
    assert sl.attn_impl == orig_impl
    assert [getattr(lyr.self_attn.config, "_attn_implementation", None) for lyr in sl.layers] == orig_layer_impls
    for p0, p1 in zip(w_before, sl.parameters()):
        assert torch.equal(p0, p1)


def test_real_rotated_tabular_zero_leakage_haar_and_anti_bypass():
    gen = torch.Generator().manual_seed(99)
    # 1. Train-only preprocessing: perturbing test split MUST NOT change train outputs!
    x_tr_raw = torch.randn(200, 14, generator=gen, dtype=torch.float64)
    x_tr_raw[0, 0] = 1e4  # extreme outlier to test winsorization
    w_true = torch.randn(14, generator=gen, dtype=torch.float64) / math.sqrt(14)
    y_tr_raw = x_tr_raw @ w_true + 0.1 * torch.randn(200, generator=gen, dtype=torch.float64)
    x_te_raw = torch.randn(120, 14, generator=gen, dtype=torch.float64)
    y_te_raw = x_te_raw @ w_true + 0.1 * torch.randn(120, generator=gen, dtype=torch.float64)

    x_tr1, y_tr1, x_te1, y_te1 = preprocess_tabular_splits(x_tr_raw, y_tr_raw, x_te_raw, y_te_raw, target_dim=8)
    x_tr2, y_tr2, _, _ = preprocess_tabular_splits(x_tr_raw, y_tr_raw, x_te_raw * 50.0 + 999.0, y_te_raw * -10.0, target_dim=8)
    assert torch.equal(x_tr1, x_tr2) and torch.equal(y_tr1, y_tr2)
    assert x_tr1.shape == (200, 8) and x_te1.shape == (120, 8)
    assert x_tr1.mean(dim=0).abs().max().item() < 1e-5
    assert (x_tr1.std(dim=0, correction=0) - 1.0).abs().max().item() < 1e-4
    assert abs(y_tr1.mean().item()) < 1e-5 and abs(y_tr1.std(correction=0).item() - 1.0) < 1e-4

    # 2. Layout, zero future leakage, without-replacement sampling, & Haar orthogonality
    # Construct a clean d=8 dataset with distinct row norms so we can verify without-replacement + Q^T Q = I
    x_base = torch.randn(400, 8, generator=gen, dtype=torch.float64)
    w8 = torch.randn(8, generator=gen, dtype=torch.float64) / math.sqrt(8)
    y_base = x_base @ w8 + 0.1 * torch.randn(400, generator=gen, dtype=torch.float64)
    x_std, y_std, _, _ = preprocess_tabular_splits(x_base, y_base, x_base[:80], y_base[:80], target_dim=8)
    task = RealRotatedTabularTask(x_std, y_std, name="synth_real", noise_std=0.5)

    batch = task.sample(batch_size=16, length=20, seed=42)
    assert batch.inputs.shape == (16, 41, 12)
    assert batch.targets.shape == (16, 41, 1)
    assert (batch.inputs[:, 0, 11] == 1.0).all()
    assert (batch.inputs[:, 1::2, 8] == 0.0).all()
    assert (batch.inputs[:, 1::2, 9] == 1.0).all()
    assert torch.equal(batch.inputs[:, 2::2, 8], batch.targets[:, 1::2, 0])
    assert (batch.inputs[:, 2::2, 10] == 1.0).all()
    assert (batch.mask[:, 0] == 0.0).all()
    assert (batch.mask[:, 1::2] == 1.0).all()
    assert (batch.mask[:, 2::2] == 0.0).all()
    assert task.position_blocks(4) == [[0], [1, 2], [3, 4], [5, 6], [7, 8]]

    # Strict causality through a backbone
    bb = RoPETransformer(hidden_dim=32, num_layers=2, n_heads=4, intermediate_dim=64, freeze=True)
    mdl = LinearTransferModel(bb, task.input_dim, task.output_dim, init_seed=0, loss_kind="mse").eval()
    with torch.no_grad():
        p1 = mdl.decoder(mdl.backbone(mdl.input_enc(batch.inputs.float())).float())
        x_pert = batch.inputs.clone()
        x_pert[:, 10:, :] += 10.0  # perturb y_4 and later
        p2 = mdl.decoder(mdl.backbone(mdl.input_enc(x_pert.float())).float())
        assert (p1[:, :10] - p2[:, :10]).abs().max().item() < 1e-6

    # Without-replacement + Haar orthogonality (Q^T Q = I preserves row norms & Gram matrix!)
    x_rot = batch.inputs[:, 1::2, :8]  # [B, 20, 8]
    row_norms_base = x_std.norm(dim=-1)
    for b in range(16):
        norms_b = x_rot[b].norm(dim=-1)
        # Match each rotated row back to its unique original row by norm (distinct float32 norms)
        dists = (norms_b.unsqueeze(1) - row_norms_base.unsqueeze(0)).abs()
        matched = dists.argmin(dim=-1)
        assert dists.min(dim=-1).values.max().item() < 1e-4  # exact norm preservation -> orthogonal Q
        assert torch.unique(matched).numel() == 20  # strictly without replacement!
        gram_rot = x_rot[b] @ x_rot[b].T
        gram_raw = x_std[matched] @ x_std[matched].T
        assert (gram_rot - gram_raw).abs().max().item() < 1e-4  # Q^T Q = I exact!

    # 3. Empirical anti-bypass proof:
    # A static linear model fit across episodes on (X_rot, y_rot) gets MSE ~ 1.0,
    # whereas causal in-context Ridge achieves MSE << 1.0!
    b_train = task.sample(batch_size=256, length=32, seed=1001)
    b_test = task.sample(batch_size=256, length=32, seed=1002)
    x_tr_flat = b_train.inputs[:, 1::2, :8].reshape(-1, 8).double()
    y_tr_flat = b_train.targets[:, 1::2, 0].reshape(-1, 1).double()
    x_te_flat = b_test.inputs[:, 1::2, :8].reshape(-1, 8).double()
    y_te_flat = b_test.targets[:, 1::2, 0].reshape(-1, 1).double()

    w_static = torch.linalg.lstsq(x_tr_flat, y_tr_flat).solution
    static_mse = float(((x_te_flat @ w_static - y_te_flat) ** 2).mean().item())
    assert 0.85 < static_mse < 1.15, f"Expected static linear bypass MSE ~ 1.0, got {static_mse}"

    base_res = eval_c1_analytical_baselines(task, lengths=(32,), samples_per_length=128, batch_size=64)["32"]
    ridge_mse = base_res["bayes_ridge_mse"]["mse_second_half"]
    zero_mse = base_res["trivial_zero_mse"]["mse_second_half"]
    assert ridge_mse < 0.25, f"Expected causal Ridge MSE << 1.0, got {ridge_mse}"
    assert ridge_mse < 0.3 * static_mse and 0.85 < zero_mse < 1.15


def test_run_exp3_dryrun_bf16_resume_and_exp2_reuse(tmp_path):
    out_dir = tmp_path / "exp3_smoke"
    t0 = time.time()
    args = parse_args([
        "--dryrun-synthetic",
        "--device", "cpu",
        "--dtype", "bfloat16",
        "--out-dir", str(out_dir),
    ])
    summary = run_exp3(args)
    wall = time.time() - t0
    assert wall < 25.0, f"Dryrun took too long: {wall:.2f}s"

    # Without --exp2-dir: 7 (qwen_3a) + 7 (mistral_3b) + 8 (llama_3c: 2 fallback + c1a_mt + 5 real_cal) = 22 arms
    assert summary["completed_arms_count"] == 22
    assert summary["pending_arms"] == []
    assert summary["pending_evals"] == []
    assert summary["pending_mech"] == []
    assert set(summary["probes"]) == {"qwen_english_probe", "mistral_english_probe", "llama_english_probe"}
    assert set(summary["baselines"]) == {"real_cal_housing", "real_diabetes", "real_breast_cancer"}
    assert len(summary["completed_evals"]) == 4
    assert len(summary["completed_mech"]) == 11

    # Mistral English probe covers ALL layers (0..15 in dryrun)
    m_probe = json.loads((out_dir / "probes" / "mistral_english_probe.json").read_text())
    assert m_probe["layer_indices"] == list(range(16))

    # Mistral 1a dual mech includes both alignments + winning arm ablation
    m1a = json.loads((out_dir / "mech" / "mistral_1a_mech.json").read_text())
    assert "task_alignment_mid" in m1a and "task_alignment_mid_stats" in m1a
    assert m1a["winner_arm"] in ("mistral_1a_mid", "mistral_1a_mid_stats")
    assert "ablation" in m1a

    # In-domain real_cal arm includes cross-dataset zero-shot eval on diabetes & breast_cancer
    rc = json.loads((out_dir / "arms" / "real_cal_llama_mid_stats.json").read_text())
    assert set(rc["cross_dataset_eval"].keys()) == {"diabetes", "breast_cancer"}

    # Full resume: zero files rewritten
    arms_dir, evals_dir, mech_dir = out_dir / "arms", out_dir / "evals", out_dir / "mech"
    mt_arms = {p.name: p.stat().st_mtime_ns for p in arms_dir.glob("*.json")}
    mt_evals = {p.name: p.stat().st_mtime_ns for p in evals_dir.glob("*.json")}
    mt_mech = {p.name: p.stat().st_mtime_ns for p in mech_dir.glob("*.json")}

    resume_args = parse_args([
        "--dryrun-synthetic",
        "--device", "cpu",
        "--dtype", "bfloat16",
        "--out-dir", str(out_dir),
        "--resume",
    ])
    summary2 = run_exp3(resume_args)
    assert summary2["completed_arms_count"] == 22
    assert {p.name: p.stat().st_mtime_ns for p in arms_dir.glob("*.json")} == mt_arms
    assert {p.name: p.stat().st_mtime_ns for p in evals_dir.glob("*.json")} == mt_evals
    assert {p.name: p.stat().st_mtime_ns for p in mech_dir.glob("*.json")} == mt_mech

    # Delete 1 arm + 1 eval + 1 mech -> resume regenerates ONLY those 3 files
    del_arm = arms_dir / "real_cal_mt_rope.json"
    del_eval = evals_dir / "zs_qwen_c1a_real_tabular.json"
    del_mech = mech_dir / "c2_llama_cont_attn.json"
    del_arm.unlink()
    del_eval.unlink()
    del_mech.unlink()

    summary3 = run_exp3(resume_args)
    assert summary3["pending_arms"] == [] and summary3["pending_evals"] == [] and summary3["pending_mech"] == []
    assert del_arm.exists() and del_eval.exists() and del_mech.exists()
    for name, mt in mt_arms.items():
        if name != del_arm.name:
            assert (arms_dir / name).stat().st_mtime_ns == mt
    for name, mt in mt_evals.items():
        if name != del_eval.name:
            assert (evals_dir / name).stat().st_mtime_ns == mt
    for name, mt in mt_mech.items():
        if name != del_mech.name:
            assert (mech_dir / name).stat().st_mtime_ns == mt

    # Verify --exp2-dir reuse skips training c1a_llama_mid_stats & c2_llama_mid_stats
    out_reuse = tmp_path / "exp3_reuse"
    reuse_args = parse_args([
        "--dryrun-synthetic",
        "--phases", "llama_3c",
        "--device", "cpu",
        "--dtype", "bfloat16",
        "--exp2-dir", str(out_dir),
        "--out-dir", str(out_reuse),
    ])
    summary_reuse = run_exp3(reuse_args)
    assert summary_reuse["completed_arms_count"] == 6  # c1a_mt_rope_randpos + 5 real_cal (NO fallback c1a/c2 llama!)
    assert "c1a_llama_mid_stats" not in summary_reuse["arms"]
    assert "c2_llama_mid_stats" not in summary_reuse["arms"]
    assert set(summary_reuse["completed_mech"]) == {
        "c1a_llama_cont_attn",
        "c2_llama_cont_attn",
        "zs_cal_llama_mid_stats_mech",
        "real_cal_llama_mid_stats_mech",
    }
