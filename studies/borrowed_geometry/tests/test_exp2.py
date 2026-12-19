"""Gate-2 local CPU unit tests for Borrowed Geometry Experiment 2."""
from __future__ import annotations

import json
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, InputStatsMatcher, RoPETransformer
from studies.borrowed_geometry.lib.mechanistic import (
    probe_english_heads,
    probe_task_attention_alignment,
    run_causal_head_ablation,
)
from studies.borrowed_geometry.lib.tasks import (
    AssociativeRecallTask,
    InContextLDSTask,
    InContextLinearRegressionTask,
    InContextNonlinearRegressionTask,
    JointMultiHopTask,
    TaskBatch,
    eval_c1_analytical_baselines,
    eval_c2_analytical_baselines,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, evaluate_lengths
from studies.borrowed_geometry.run_exp2 import _MockTokenizer, parse_args, run_exp2


def test_continuous_tasks_zero_leakage_and_causality():
    torch.manual_seed(0)
    # 1. C1a Linear & C1c Nonlinear: y_i never appears at <= 2i+1; perturbing >= 2i+2 cannot affect <= 2i+1.
    for task in (
        InContextLinearRegressionTask(d=8, noise_std=0.1),
        InContextNonlinearRegressionTask(d=4, hidden=16, noise_std=0.1),
    ):
        batch = task.sample(batch_size=16, length=10, seed=7)
        assert batch.inputs.shape == (16, 21, task.d + 4)
        assert batch.targets.shape == (16, 21, 1)
        assert (batch.inputs[:, 0, task.d + 3] == 1.0).all()
        assert (batch.inputs[:, 1::2, task.d] == 0.0).all()
        assert (batch.inputs[:, 1::2, task.d + 1] == 1.0).all()
        assert torch.equal(batch.inputs[:, 2::2, task.d], batch.targets[:, 1::2, 0])
        assert (batch.inputs[:, 2::2, task.d + 2] == 1.0).all()
        assert (batch.mask[:, 0] == 0.0).all()
        assert (batch.mask[:, 1::2] == 1.0).all()
        assert (batch.mask[:, 2::2] == 0.0).all()

        bb = RoPETransformer(hidden_dim=32, num_layers=2, n_heads=4, intermediate_dim=64, freeze=True)
        mdl = LinearTransferModel(bb, task.input_dim, task.output_dim, init_seed=0, loss_kind="mse").eval()
        with torch.no_grad():
            h1 = mdl.decoder(mdl.backbone(mdl.input_enc(batch.inputs.float())).float())
            x_pert = batch.inputs.clone()
            # Perturb y_4 (at t = 10) and everything after; predictions up to t = 9 (x_4) must be untouched!
            x_pert[:, 10:, :] += 10.0
            h2 = mdl.decoder(mdl.backbone(mdl.input_enc(x_pert.float())).float())
            assert (h1[:, :10] - h2[:, :10]).abs().max().item() < 1e-6

    # 2. C2 LDS: x_{s+1} never appears at <= s+1; perturbing >= s+2 cannot affect <= s+1.
    t_lds = InContextLDSTask(d=6, rho=0.98)
    b_lds = t_lds.sample(batch_size=128, length=20, seed=11)
    assert b_lds.inputs.shape == (128, 21, 7)
    assert b_lds.targets.shape == (128, 21, 6)
    assert (b_lds.inputs[:, 0, 6] == 1.0).all() and (b_lds.mask[:, 0] == 0.0).all()
    assert (b_lds.mask[:, 1:] == 1.0).all()
    assert torch.equal(b_lds.inputs[:, 2:, :6], b_lds.targets[:, 1:-1, :6])
    # Exact stationary covariance ~ I_d at both early and late steps.
    assert 0.85 < b_lds.targets[:, 1, :].var().item() < 1.15
    assert 0.85 < b_lds.targets[:, 20, :].var().item() < 1.15

    bb2 = RoPETransformer(hidden_dim=32, num_layers=2, n_heads=4, intermediate_dim=64, freeze=True)
    mdl2 = LinearTransferModel(bb2, t_lds.input_dim, t_lds.output_dim, init_seed=0, loss_kind="mse").eval()
    with torch.no_grad():
        x_sub = b_lds.inputs[:8]
        p1 = mdl2.decoder(mdl2.backbone(mdl2.input_enc(x_sub.float())).float())
        x_pert2 = x_sub.clone()
        # Perturb x_5 (at t = 6) and all future tokens; predictions up to t = 5 must be untouched!
        x_pert2[:, 6:, :] += 10.0
        p2 = mdl2.decoder(mdl2.backbone(mdl2.input_enc(x_pert2.float())).float())
        assert (p1[:, :6] - p2[:, :6]).abs().max().item() < 1e-6


def test_analytical_baselines_ordering():
    # C1a Linear: bayes_ridge < nadaraya_watson < trivial_zero
    t_lin = InContextLinearRegressionTask(d=8, noise_std=0.1)
    res_c1 = eval_c1_analytical_baselines(t_lin, lengths=(24,), samples_per_length=128, batch_size=64)["24"]
    assert abs(res_c1["noise_floor"] - 0.01) < 1e-9
    ridge_sh = res_c1["bayes_ridge_mse"]["mse_second_half"]
    nw_sh = res_c1["nadaraya_watson_mse"]["mse_second_half"]
    zero_sh = res_c1["trivial_zero_mse"]["mse_second_half"]
    assert res_c1["noise_floor"] < ridge_sh < nw_sh < zero_sh
    assert len(res_c1["bayes_ridge_mse"]["mse_by_pos"]) == 24

    # C1c Nonlinear: standardized near unit variance, NW beats trivial zero
    t_nl = InContextNonlinearRegressionTask(d=4, hidden=16, noise_std=0.1)
    res_nl = eval_c1_analytical_baselines(t_nl, lengths=(24,), samples_per_length=128, batch_size=64)["24"]
    assert 0.7 < res_nl["trivial_zero_mse"]["mse_second_half"] < 1.4
    assert res_nl["nadaraya_watson_mse"]["mse_second_half"] < res_nl["trivial_zero_mse"]["mse_second_half"]

    # C2 LDS: noise_floor < online_rls < nadaraya_watson < trivial_zero < persistence
    t_lds = InContextLDSTask(d=6, rho=0.98)
    res_c2 = eval_c2_analytical_baselines(t_lds, lengths=(30,), samples_per_length=128, batch_size=64)["30"]
    floor = res_c2["noise_floor"]
    rls_sh = res_c2["online_rls_mse"]["mse_second_half"]
    nw2_sh = res_c2["nadaraya_watson_mse"]["mse_second_half"]
    zero2_sh = res_c2["trivial_zero_mse"]["mse_second_half"]
    pers_sh = res_c2["persistence_mse"]["mse_second_half"]
    assert abs(floor - (1.0 - 0.98 ** 2)) < 1e-9
    assert floor < rls_sh < nw2_sh < zero2_sh < pers_sh


def test_joint_multihop_forced_and_mixed_eval():
    task = JointMultiHopTask(num_bits=8, hop2_prob=0.5)
    assert task.bayes_bit_error_floor(6) == 0.0

    for fh in (1, 2, None):
        b = task.sample(batch_size=32, length=6, seed=42, force_hop=fh)
        assert b.inputs.shape == (32, 28, 11)
        assert b.targets.shape == (32, 28, 8)
        assert b.mask.sum().item() == 32.0
        n1 = n2 = 0
        for i in range(32):
            h1_a = b.inputs[i, 1:13:2, :8]
            h1_b = b.inputs[i, 2:14:2, :8]
            h2_b = b.inputs[i, 14:26:2, :8]
            h2_v = b.inputs[i, 15:27:2, :8]
            # All 2N keys disjoint
            assert torch.unique(torch.cat([h1_a, h1_b], dim=0), dim=0).shape[0] == 12
            q = b.inputs[i, 27, :8]
            tgt = b.targets[i, 27]
            m_a = (h1_a == q).all(dim=-1).nonzero(as_tuple=True)[0]
            m_b = (h2_b == q).all(dim=-1).nonzero(as_tuple=True)[0]
            if len(m_a) == 1:
                assert len(m_b) == 0
                mid = h1_b[m_a[0]]
                idx2 = (h2_b == mid).all(dim=-1).nonzero(as_tuple=True)[0]
                assert len(idx2) == 1 and torch.equal(h2_v[idx2[0]], tgt)
                n2 += 1
            else:
                assert len(m_b) == 1 and torch.equal(h2_v[m_b[0]], tgt)
                n1 += 1
        if fh == 1:
            assert n1 == 32 and n2 == 0
        elif fh == 2:
            assert n2 == 32 and n1 == 0
        else:
            assert n1 > 0 and n2 > 0

    bb = RoPETransformer(hidden_dim=32, num_layers=2, n_heads=4, intermediate_dim=64, freeze=True)
    mdl = LinearTransferModel(bb, task.input_dim, task.output_dim, init_seed=0, loss_kind="bce")
    ev = evaluate_lengths(mdl, task, lengths=(4, 6), batch_size=8, samples_per_length=16, device="cpu")
    assert set(ev.keys()) == {"1hop_L4", "2hop_L4", "1hop_L6", "2hop_L6"}


def test_layer_reverse_lis_one_and_no_mutation():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
    )
    hf = LlamaForCausalLM(cfg).eval()
    orig_l1 = hf.model.layers[1].self_attn.q_proj.weight.detach().clone()
    orig_l4 = hf.model.layers[4].self_attn.q_proj.weight.detach().clone()

    sl = FrozenHFSlice.from_hf_model(hf, start=1, end=4, compute_dtype=torch.float32, mode="layer_reverse")
    assert sl.layer_perm == [3, 2, 1, 0]
    assert sl.layer_indices == [4, 3, 2, 1]
    assert torch.equal(sl.layers[0].self_attn.q_proj.weight, orig_l4)
    assert torch.equal(sl.layers[3].self_attn.q_proj.weight, orig_l1)
    # Caller model untouched
    assert torch.equal(hf.model.layers[1].self_attn.q_proj.weight, orig_l1)
    x = torch.randn(2, 6, 32, requires_grad=True)
    out = sl(x)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_mechanistic_probes_and_causal_ablations_llama_and_qwen2():
    # Test both Llama (bos_token_id=1) and Qwen2 (bos_token_id=None, eos_token_id=2)
    specs = [
        (
            "llama",
            LlamaForCausalLM(LlamaConfig(
                vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=128,
            )).eval(),
            _MockTokenizer(vocab_size=128, bos_token_id=1, eos_token_id=2),
            1,
        ),
        (
            "qwen2",
            Qwen2ForCausalLM(Qwen2Config(
                vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=128,
            )).eval(),
            _MockTokenizer(vocab_size=128, bos_token_id=None, eos_token_id=2),
            2,
        ),
    ]

    for label, hf_model, tok, expected_anchor in specs:
        torch.manual_seed(0)
        orig_attn_impl = getattr(hf_model.config, "_attn_implementation", None)
        probe = probe_english_heads(
            hf_model=hf_model,
            tokenizer=tok,
            layer_indices=[1, 2, 3, 4],
            device="cpu",
            n_passages=4,
            repeat_len=8,
        )
        assert probe["anchor_id"] == expected_anchor, label
        assert probe["n_heads"] == 8 and len(probe["heads"]) == 32
        assert getattr(hf_model.config, "_attn_implementation", None) == orig_attn_impl

        sl = FrozenHFSlice.from_hf_model(hf_model, start=1, end=4, compute_dtype=torch.float32)
        w_before = [p.detach().clone() for p in sl.parameters()]

        # BCE model: task alignment + zero/mean causal ablation
        t_ar = AssociativeRecallTask(num_bits=8, unique_keys=True)
        sm = InputStatsMatcher(torch.zeros(32), torch.ones(32), learnable_affine=True)
        mdl_bce = LinearTransferModel(sl, t_ar.input_dim, t_ar.output_dim, stats_matcher=sm, init_seed=0, loss_kind="bce")

        align = probe_task_attention_alignment(mdl_bce, t_ar, probe, device="cpu", length=6, n_samples=16, seed=7)
        assert align["n_heads_total"] == 32
        assert set(align["correlations"].keys()) == {
            "induction_vs_val_retrieval",
            "prev_token_vs_key_bind",
            "dup_token_vs_val_retrieval",
        }

        ab_bce = run_causal_head_ablation(
            model=mdl_bce,
            task=t_ar,
            english_probe=probe,
            eval_lengths=[4, 8],
            device="cpu",
            ks=(1, 2),
            n_rand_draws=2,
            eval_samples=16,
            eval_batch_size=8,
            ablation_modes=("zero", "mean"),
            seed=42,
        )
        assert ab_bce["metric"] == "bit_err"
        assert set(ab_bce["ablations"].keys()) == {"zero", "mean"}
        assert "top_induction" in ab_bce["ablations"]["zero"]["2"]
        assert "top_ind_plus_prev" in ab_bce["ablations"]["zero"]["2"]
        assert "layer_entropy_matched_rand" in ab_bce["ablations"]["mean"]["2"]

        # MSE model: double-dissociation causal ablation (zero & mean)
        t_lin = InContextLinearRegressionTask(d=8, noise_std=0.1)
        mdl_mse = LinearTransferModel(sl, t_lin.input_dim, t_lin.output_dim, init_seed=0, loss_kind="mse")
        ab_mse = run_causal_head_ablation(
            model=mdl_mse,
            task=t_lin,
            english_probe=probe,
            eval_lengths=[8, 16],
            device="cpu",
            ks=(1, 2),
            n_rand_draws=2,
            eval_samples=16,
            eval_batch_size=8,
            ablation_modes=("zero", "mean"),
            seed=42,
        )
        assert ab_mse["metric"] == "mse_second_half"
        assert ab_mse["all_heads"]["zero"]["8"] != ab_mse["baseline"]["8"]

        # Verify ZERO mutation of frozen backbone weights!
        for p_before, p_after in zip(w_before, sl.parameters()):
            assert torch.equal(p_before, p_after)


def test_run_exp2_dryrun_and_resume(tmp_path):
    out_dir = tmp_path / "exp2_smoke"
    args = parse_args([
        "--dryrun-synthetic",
        "--device", "cpu",
        "--dtype", "float32",
        "--out-dir", str(out_dir),
    ])
    summary = run_exp2(args)

    assert summary["completed_count"] == 45
    assert summary["pending_arms"] == []
    assert summary["pending_mech"] == []
    assert set(summary["probes"]) == {"llama_english_probe", "qwen_english_probe"}
    assert set(summary["baselines"]) == {"c1a_linear", "c1c_nonlinear", "c2_lds"}
    assert len(summary["completed_mech"]) == 8
    assert summary["meta"]["llama"]["gate3_max_abs_diff"] < 1e-4
    assert summary["meta"]["qwen"]["gate3_max_abs_diff"] < 1e-4

    arms_dir = out_dir / "arms"
    mech_dir = out_dir / "mech"
    winner = json.loads((arms_dir / "mt_sweep_winner_base1M_randpos.json").read_text())
    assert "winner_source" in winner and winner["rope_base"] == 1_000_000.0
    rev = json.loads((arms_dir / "llama_1a_layer_reverse_s42.json").read_text())
    assert rev["layer_perm"] == [3, 2, 1, 0]
    joint = json.loads((arms_dir / "llama_2hop_joint_mid_stats.json").read_text())
    assert "1hop_L30" in joint["final_eval"] and "2hop_L30" in joint["final_eval"]
    c1a = json.loads((arms_dir / "c1a_llama_mid_stats.json").read_text())
    assert "eval_details" in c1a and len(c1a["eval_details"]["64"]["mse_by_pos"]) == 64

    # Resume when everything exists: zero files rewritten.
    mtimes_arms = {p.name: p.stat().st_mtime_ns for p in arms_dir.glob("*.json")}
    mtimes_mech = {p.name: p.stat().st_mtime_ns for p in mech_dir.glob("*.json")}
    resume_args = parse_args([
        "--dryrun-synthetic",
        "--device", "cpu",
        "--dtype", "float32",
        "--out-dir", str(out_dir),
        "--resume",
    ])
    summary2 = run_exp2(resume_args)
    assert summary2["completed_count"] == 45
    assert {p.name: p.stat().st_mtime_ns for p in arms_dir.glob("*.json")} == mtimes_arms
    assert {p.name: p.stat().st_mtime_ns for p in mech_dir.glob("*.json")} == mtimes_mech

    # Delete 1 arm + 1 mech file and resume -> regenerates ONLY those 2 files.
    del_arm = arms_dir / "mt_sweep_L2_lr1e3_norandpos.json"
    del_mech = mech_dir / "c2_qwen_mid_stats_ablation.json"
    del_arm.unlink()
    del_mech.unlink()
    summary3 = run_exp2(resume_args)
    assert summary3["completed_count"] == 45 and summary3["pending_mech"] == []
    assert del_arm.exists() and del_mech.exists()
    for name, mt in mtimes_arms.items():
        if name != del_arm.name:
            assert (arms_dir / name).stat().st_mtime_ns == mt
    for name, mt in mtimes_mech.items():
        if name != del_mech.name:
            assert (mech_dir / name).stat().st_mtime_ns == mt
