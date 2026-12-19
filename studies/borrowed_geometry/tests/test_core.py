"""Gate-2 local CPU unit tests for revitalized Borrowed Geometry core."""
from __future__ import annotations

import torch
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    InputStatsMatcher,
    RoPETransformer,
    calibrate_layer_stats,
)
from studies.borrowed_geometry.lib.tasks import AssociativeRecallTask, MultiHopRecallTask
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    TrainConfig,
    derive_seed,
    sample_pair_preserving_positions,
    train_transfer,
)


def test_associative_recall_unique_and_bayes_floor():
    task_u = AssociativeRecallTask(num_bits=8, unique_keys=True)
    batch = task_u.sample(batch_size=32, length=30, seed=0)
    assert batch.inputs.shape == (32, 2 * 30 + 5, 11)
    assert batch.targets.shape == (32, 2 * 30 + 5, 8)
    assert batch.mask.sum().item() == 32.0
    assert task_u.bayes_bit_error_floor(30) == 0.0

    keys = batch.inputs[:, 1 : 1 + 60 : 2, :8]
    for b in range(32):
        assert torch.unique(keys[b], dim=0).shape[0] == 30

    # Direct readout variant
    task_d = AssociativeRecallTask(num_bits=8, unique_keys=True, direct_readout=True)
    bd = task_d.sample(batch_size=8, length=5, seed=0)
    assert bd.inputs.shape == (8, 2 * 5 + 3, 10)
    assert bd.mask[:, 2 * 5 + 2].sum().item() == 8.0

    # Non-unique Bayes floor: L=30 (8-bit) and large-collision regime (4-bit, L=400).
    task_c8 = AssociativeRecallTask(num_bits=8, unique_keys=False)
    assert abs(task_c8.bayes_bit_error_floor(30) - 0.026837) < 1e-4
    task_c4 = AssociativeRecallTask(num_bits=4, unique_keys=False)
    assert abs(task_c4.bayes_bit_error_floor(400) - 0.4216) < 0.005


def test_multihop_recall_correctness_and_disjoint_keys():
    task = MultiHopRecallTask(num_bits=8)
    batch = task.sample(batch_size=16, length=6, seed=123)
    assert batch.inputs.shape == (16, 4 * 6 + 4, 11)
    assert batch.targets.shape == (16, 4 * 6 + 4, 8)
    assert batch.mask.sum().item() == 16.0

    for b in range(16):
        hop1_a = batch.inputs[b, 1:13:2, :8]
        hop1_b = batch.inputs[b, 2:14:2, :8]
        hop2_b = batch.inputs[b, 14:26:2, :8]
        hop2_v = batch.inputs[b, 15:27:2, :8]
        query = batch.inputs[b, 27, :8]
        target = batch.targets[b, 27]

        idx1 = (hop1_a == query).all(dim=-1).nonzero(as_tuple=True)[0]
        assert len(idx1) == 1
        mid_b = hop1_b[idx1[0]]
        idx2 = (hop2_b == mid_b).all(dim=-1).nonzero(as_tuple=True)[0]
        assert len(idx2) == 1
        assert torch.equal(hop2_v[idx2[0]], target)


def test_rope_transformer_order_sensitivity_causality_and_randpos():
    torch.manual_seed(0)
    bb = RoPETransformer(
        hidden_dim=32, num_layers=2, n_heads=4, intermediate_dim=64, rope_base=500_000.0, freeze=True
    )
    assert sum(p.numel() for p in bb.parameters() if p.requires_grad) == 0
    bb.train(True)
    assert bb.training is False

    # Swapping prefix tokens [A, B, C] vs [B, A, C] MUST change output at C via RoPE
    # (far above fp32 machine epsilon, whereas a NoPE attention layer would be invariant).
    x1 = torch.randn(1, 6, 32)
    x2 = x1.clone()
    x2[:, 0], x2[:, 1] = x1[:, 1].clone(), x1[:, 0].clone()
    out1, out2 = bb(x1), bb(x2)
    assert (out1[0, 5] - out2[0, 5]).abs().max().item() > 1e-5

    # Strict causality: perturbing future token t=5 must NOT change output at t=0..4.
    x3 = x1.clone()
    x3[0, 5] += 5.0
    out3 = bb(x3)
    assert (out1[:, :5] - out3[:, :5]).abs().max().item() < 1e-6

    # Pair-preserving random positions: strictly increasing, pairs stay +1, bounded by max_pos.
    gen = torch.Generator().manual_seed(42)
    pos = sample_pair_preserving_positions(batch_size=8, seq_len=15, max_pos=128, gen=gen)
    assert pos.shape == (8, 15)
    assert (pos[:, 1:] > pos[:, :-1]).all()
    assert pos.max().item() <= 128
    # Pairs (1,2), (3,4), (5,6), ... stay consecutive (+1)
    for t in range(1, 14, 2):
        assert ((pos[:, t + 1] - pos[:, t]) == 1).all()


def test_frozen_hf_slice_parity_no_mutation_and_sliding_window():
    configs = [
        (
            LlamaForCausalLM,
            LlamaConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=128,
            ),
        ),
        (
            Qwen2ForCausalLM,
            Qwen2Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=128,
            ),
        ),
        (
            Qwen3ForCausalLM,
            Qwen3Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=128,
                use_sliding_window=True,
                sliding_window=4,
                max_window_layers=2,
            ),
        ),
        (
            Gemma2ForCausalLM,
            Gemma2Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                sliding_window=4,
                max_position_embeddings=128,
            ),
        ),
    ]

    for mdl_cls, cfg in configs:
        torch.manual_seed(42)
        model = mdl_cls(cfg).eval()
        orig_w = model.model.layers[1].self_attn.q_proj.weight.detach().clone()
        x = torch.randn(2, 10, 32)  # T=10 > sliding_window=4!

        with torch.no_grad():
            full_out = model.model(inputs_embeds=x, output_hidden_states=True, use_cache=False)
            ref_after_l2 = full_out.hidden_states[3]

        sl = FrozenHFSlice.from_hf_model(model, start=0, end=2, compute_dtype=torch.float32)
        assert sum(p.numel() for p in sl.parameters() if p.requires_grad) == 0
        sl.train(True)
        assert sl.training is False
        with torch.no_grad():
            got = sl(x)
        max_diff = (got - ref_after_l2).abs().max().item()
        assert max_diff < 1e-4, f"{mdl_cls.__name__} slice parity diff={max_diff}"

        # RowShuffle MUST NOT mutate the caller's live model and MUST preserve Frobenius norm.
        sl_row = FrozenHFSlice.from_hf_model(
            model, start=1, end=3, compute_dtype=torch.bfloat16, mode="row_shuffle"
        )
        assert torch.equal(model.model.layers[1].self_attn.q_proj.weight, orig_w)
        assert model.model.layers[1].self_attn.q_proj.weight.dtype == torch.float32
        assert sl_row.rotary_emb is None or all(
            b.dtype == torch.float32 for b in sl_row.rotary_emb.buffers()
        )
        row_w = sl_row.layers[0].self_attn.q_proj.weight.float()
        assert abs(row_w.norm().item() - orig_w.norm().item()) < 0.1

        # Verify bf16 forward + backward to fp32 input works cleanly!
        x_req = x.clone().requires_grad_(True)
        out_bf16 = sl_row(x_req)
        assert out_bf16.dtype == torch.float32
        out_bf16.sum().backward()
        assert x_req.grad is not None and torch.isfinite(x_req.grad).all()

        # LayerShuffle permutes non-trivially and runs cleanly.
        sl_lay = FrozenHFSlice.from_hf_model(
            model, start=1, end=3, compute_dtype=torch.float32, mode="layer_shuffle"
        )
        assert sl_lay.layer_perm != [0, 1, 2]
        assert torch.isfinite(sl_lay(x)).all()

        # Calibrate layer stats with early-stop + BOS skipping.
        ids = [torch.randint(0, 64, (1, 12)) for _ in range(3)]
        mu, sd = calibrate_layer_stats(model, ids, layer_idx=2, device="cpu", skip_bos=True)
        assert mu.shape == (32,) and sd.shape == (32,) and (sd > 0).all()
        sm = InputStatsMatcher(mu, sd)
        assert torch.isfinite(sm(x)).all()


def test_linear_transfer_online_randpos_and_finite_pool():
    assert derive_seed("train::1::0") != derive_seed("eval::heldout_v1::10::0")
    task = AssociativeRecallTask(num_bits=4, unique_keys=True)

    # 1. Online + Ruoss RandPos smoke
    bb = RoPETransformer(hidden_dim=32, num_layers=2, n_heads=4, intermediate_dim=64, freeze=False)
    model = LinearTransferModel(bb, input_dim=task.input_dim, output_dim=task.output_dim, init_seed=7)
    cfg = TrainConfig(
        seed=7,
        total_steps=12,
        batch_size=16,
        lr=1e-3,
        warmup_steps=2,
        train_min_len=2,
        train_max_len=4,
        eval_lengths=(2, 4),
        eval_every=12,
        eval_samples_per_length=32,
        eval_batch_size=16,
        log_every=4,
        rand_pos_max=32,
    )
    res = train_transfer(model, task, cfg, device="cpu", verbose=False)
    assert res["trainable_params"] > 0 and res["frozen_params"] == 0
    assert "2" in res["final_eval"] and "4" in res["final_eval"]

    # 2. Fixed-length finite-pool smoke on frozen backbone (verifies gradient flow to input_enc)
    bb2 = RoPETransformer(hidden_dim=32, num_layers=2, n_heads=4, intermediate_dim=64, freeze=True)
    model2 = LinearTransferModel(bb2, input_dim=task.input_dim, output_dim=task.output_dim, init_seed=7)
    w_in_before = model2.input_enc.weight.detach().clone()
    cfg2 = TrainConfig(
        seed=7,
        total_steps=40,
        batch_size=16,
        lr=1e-2,
        warmup_steps=2,
        train_min_len=4,
        train_max_len=4,
        eval_lengths=(4,),
        eval_every=40,
        eval_samples_per_length=32,
        eval_batch_size=16,
        log_every=10,
        finite_train_size=16,
    )
    res2 = train_transfer(model2, task, cfg2, device="cpu", verbose=False)
    assert res2["frozen_params"] > 0 and res2["trainable_params"] > 0
    assert (model2.input_enc.weight.detach() - w_in_before).abs().max().item() > 1e-3
    assert res2["train_log"][-1]["loss"] < res2["train_log"][0]["loss"] - 0.03
    assert "4" in res2["final_eval"]


def test_run_exp1_dryrun_and_resume(tmp_path):
    import json
    from studies.borrowed_geometry.run_exp1 import parse_args, run_exp1

    out_dir = tmp_path / "exp1_smoke"
    args = parse_args([
        "--dryrun-synthetic",
        "--device", "cpu",
        "--dtype", "float32",
        "--suites", "1a,1b,1c",
        "--out-dir", str(out_dir),
    ])
    summary = run_exp1(args)

    assert summary["completed_count"] == 24
    assert summary["pending_arms"] == []
    assert summary["meta"]["rope_base"] == 500_000.0
    assert summary["meta"]["mid_slice"] == [8, 11]
    assert summary["meta"]["early_slice"] == [4, 7]
    assert summary["meta"]["gate3_max_abs_diff"] < 1e-4

    arms_dir = out_dir / "arms"
    mid_arm = json.loads((arms_dir / "1a_frozen_mid.json").read_text())
    stats_arm = json.loads((arms_dir / "1a_frozen_mid_stats.json").read_text())
    lshuf_arm = json.loads((arms_dir / "1a_layer_shuffle.json").read_text())
    rp_arm = json.loads((arms_dir / "1a_mt_rope_randpos.json").read_text())

    assert stats_arm["trainable_params"] == mid_arm["trainable_params"] + 2 * 64
    assert lshuf_arm["layer_perm"] != [0, 1, 2, 3]
    assert rp_arm["config"]["rand_pos_max"] == 140
    assert set(mid_arm["final_eval"].keys()) == {"4", "8", "12", "20", "30", "60"}

    # Resume when all arms exist: no arm files are rewritten.
    mtimes_before = {p.name: p.stat().st_mtime_ns for p in arms_dir.glob("*.json")}
    resume_args = parse_args([
        "--dryrun-synthetic",
        "--device", "cpu",
        "--dtype", "float32",
        "--suites", "1a,1b,1c",
        "--out-dir", str(out_dir),
        "--resume",
    ])
    summary2 = run_exp1(resume_args)
    assert summary2["completed_count"] == 24
    mtimes_after = {p.name: p.stat().st_mtime_ns for p in arms_dir.glob("*.json")}
    assert mtimes_after == mtimes_before

    # Resume with one missing mt_rope arm: config-only load regenerates only that arm and preserves gate3 meta.
    target = arms_dir / "1c_n500_mt_rope.json"
    target.unlink()
    summary3 = run_exp1(resume_args)
    assert summary3["completed_count"] == 24
    assert summary3["total_planned"] == 24
    assert summary3["meta"]["gate3_max_abs_diff"] == summary["meta"]["gate3_max_abs_diff"]
    assert target.exists()
    for name, prev_mt in mtimes_before.items():
        if name != target.name:
            assert (arms_dir / name).stat().st_mtime_ns == prev_mt

    # Subset resume preserves total_planned >= completed_count.
    sub_args = parse_args([
        "--dryrun-synthetic", "--device", "cpu", "--dtype", "float32",
        "--suites", "1a", "--out-dir", str(out_dir), "--resume",
    ])
    summary4 = run_exp1(sub_args)
    assert summary4["total_planned"] == 24 and summary4["completed_count"] == 24


def test_task_position_blocks_and_eval_nan_fail_loud():
    import pytest
    from types import SimpleNamespace
    from studies.borrowed_geometry.lib.transfer import evaluate_lengths
    from studies.borrowed_geometry.run_exp1 import _extract_rope_base

    gen = torch.Generator().manual_seed(123)

    # 1. AssociativeRecallTask (standard & direct_readout): pairs + query->readout tail stay +1.
    for direct in (False, True):
        t_ar = AssociativeRecallTask(num_bits=8, unique_keys=True, direct_readout=direct)
        L = 6
        b_ar = t_ar.sample(batch_size=8, length=L, seed=0)
        pos = sample_pair_preserving_positions(
            batch_size=8, seq_len=b_ar.inputs.shape[1], max_pos=140, gen=gen,
            blocks=t_ar.position_blocks(L),
        )
        assert (pos[:, 1:] > pos[:, :-1]).all() and pos.max().item() <= 140
        for i in range(L):
            assert ((pos[:, 2 * i + 2] - pos[:, 2 * i + 1]) == 1).all()
        tail_end = 2 * L + 2 if direct else 2 * L + 4
        for idx in range(2 * L + 1, tail_end):
            assert ((pos[:, idx + 1] - pos[:, idx]) == 1).all()

    # 2. MultiHopRecallTask: BOTH hop-1 (A,B) AND hop-2 (B,V) pairs AND query tail stay +1.
    t_mh = MultiHopRecallTask(num_bits=8)
    L = 5
    b_mh = t_mh.sample(batch_size=8, length=L, seed=0)
    pos_mh = sample_pair_preserving_positions(
        batch_size=8, seq_len=b_mh.inputs.shape[1], max_pos=140, gen=gen,
        blocks=t_mh.position_blocks(L),
    )
    assert (pos_mh[:, 1:] > pos_mh[:, :-1]).all() and pos_mh.max().item() <= 140
    for i in range(L):
        assert ((pos_mh[:, 2 * i + 2] - pos_mh[:, 2 * i + 1]) == 1).all()
        assert ((pos_mh[:, 2 * L + 3 + 2 * i] - pos_mh[:, 2 * L + 2 + 2 * i]) == 1).all()
    assert ((pos_mh[:, 4 * L + 3] - pos_mh[:, 4 * L + 2]) == 1).all()

    # 3. evaluate_lengths fails loud on NaN logits.
    t_small = AssociativeRecallTask(num_bits=4, unique_keys=True)
    bb = RoPETransformer(hidden_dim=16, num_layers=1, n_heads=2, intermediate_dim=32, freeze=True)
    mdl = LinearTransferModel(bb, t_small.input_dim, t_small.output_dim, init_seed=0)
    with torch.no_grad():
        mdl.decoder.weight.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="Non-finite eval loss"):
        evaluate_lengths(mdl, t_small, lengths=(4,), batch_size=4, samples_per_length=4, device="cpu")

    # 4. _extract_rope_base prioritizes full_attention over sliding_attention.
    cfg_multi = SimpleNamespace(
        rope_parameters={
            "sliding_attention": {"rope_theta": 10_000.0},
            "full_attention": {"rope_theta": 1_000_000.0},
        }
    )
    assert _extract_rope_base(cfg_multi) == 1_000_000.0
