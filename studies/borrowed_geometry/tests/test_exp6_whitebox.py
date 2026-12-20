"""Fast CPU unit tests for Experiment 6 White-Box Dissection, Circuit Sufficiency,
Universal Computational Bus, and Topological Circuit Stitching.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from transformers import (
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, ScalarRMSMatcher
from studies.borrowed_geometry.lib.tasks import (
    InContextBilinearRegressionTask,
    InContextLinearRegressionTask,
    InContextNonlinearRegressionTask,
    RealRotatedTabularTask,
    TaskBatch,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel
from studies.borrowed_geometry.lib.whitebox import (
    _get_post_attn_residual_hook_target,
    _pad_batch_to_c1a_layout,
    find_topological_split,
    probe_quadratic_feature_emergence,
    run_circuit_sufficiency_curve,
    run_sublayer_mlp_ablation,
    run_universal_bus_swap,
    train_shared_multitask_bus,
)


def _make_qwen2_slice(seed: int = 101) -> FrozenHFSlice:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    hf = Qwen2ForCausalLM(cfg).eval()
    return FrozenHFSlice.from_hf_model(hf, start=1, end=4, compute_dtype=torch.float32)


def _make_gemma4_heterogeneous_slice(seed: int = 202) -> FrozenHFSlice:
    torch.manual_seed(seed)
    tcfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        hidden_size_per_layer_input=0,
        sliding_window=8,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
    )
    cfg = Gemma4Config(text_config=tcfg, vision_config=None, audio_config=None)
    hf = Gemma4ForConditionalGeneration(cfg)
    with torch.no_grad():
        for i, lyr in enumerate(hf.model.language_model.layers):
            lyr.layer_scalar.fill_(0.85 + 0.03 * i)
    hf.eval()
    # Slice [1, 4] has head_dims = [16, 32, 16, 16] (heterogeneous!).
    return FrozenHFSlice.from_hf_model(hf, start=1, end=4, compute_dtype=torch.float32)


def _make_synthetic_english_probe(layer_indices: list[int], n_heads: int = 4) -> dict:
    """Deterministic probe planting PrevToken at layer_indices[1] and Induction at layer_indices[2]."""
    heads = []
    lp_target = layer_indices[1]
    li_target = layer_indices[2]
    for L in layer_indices:
        for h in range(n_heads):
            prev_s = 0.05 + 0.01 * h
            ind_s = 0.04 + 0.01 * h
            if L == lp_target and h == 1:
                prev_s = 0.85
            if L == li_target and h in (0, 2):
                ind_s = 0.90 - 0.05 * h
            heads.append(
                {
                    "layer": int(L),
                    "head": int(h),
                    "prev_token": float(prev_s),
                    "induction": float(ind_s),
                    "dup_token": 0.1 + 0.02 * h,
                    "entropy": 1.0 + 0.1 * ((L + h) % 4),
                }
            )
    return {
        "layer_indices": [int(L) for L in layer_indices],
        "n_heads": int(n_heads),
        "heads": heads,
    }


def _count_all_hooks(module: torch.nn.Module) -> int:
    total = 0
    for m in module.modules():
        total += len(m._forward_hooks) + len(m._forward_pre_hooks)
    return total


@pytest.mark.parametrize("arch", ["qwen2", "gemma4"])
def test_sublayer_mlp_ablation_hooks_and_reports(arch: str):
    sl = _make_qwen2_slice() if arch == "qwen2" else _make_gemma4_heterogeneous_slice()
    probe = _make_synthetic_english_probe(list(sl.layer_indices), n_heads=4)
    task = InContextBilinearRegressionTask(d=4, noise_std=0.1)
    model = LinearTransferModel(
        sl,
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        stats_matcher=ScalarRMSMatcher(1.0),
        init_seed=7,
        loss_kind="mse",
    ).eval()

    check_batch = task.sample(batch_size=4, length=6, seed=777)
    with torch.no_grad():
        loss_before, m_before = model(check_batch)

    res = run_sublayer_mlp_ablation(
        model=model,
        task=task,
        english_probe=probe,
        lengths=(6, 8),
        device="cpu",
        eval_samples=8,
        batch_size=4,
        mean_cache_samples=8,
        seed=91001,
    )

    # Exact 0.0 parity after call & zero lingering hooks
    assert _count_all_hooks(model) == 0
    with torch.no_grad():
        loss_after, m_after = model(check_batch)
    assert abs(loss_after.item() - loss_before.item()) == 0.0
    assert abs(m_after["mse_second_half"] - m_before["mse_second_half"]) == 0.0

    # Verify JSON-serializability and all 5 sub-reports
    json.dumps(res)
    assert res["metric"] == "mse_second_half"
    assert res["ind_layer"] == sl.layer_indices[2]
    assert res["pre_ind_layers"] == list(sl.layer_indices[:2])
    assert res["post_ind_layers"] == list(sl.layer_indices[2:])
    expected_target = "mlp" if arch == "qwen2" else "post_feedforward_layernorm"
    assert res["hook_targets"] == [expected_target] * len(sl.layer_indices)

    for key in ("intact", "ablate_all_mlps", "ablate_pre_ind_mlps", "ablate_post_ind_mlps"):
        for lk in ("6", "8"):
            v = res[key][lk]
            assert math.isfinite(v) and v >= 0.0

    # Ablating all MLPs must actually perturb predictions relative to intact
    assert res["ablate_all_mlps"]["8"] != res["intact"]["8"]

    # Leave-one-MLP-out report for every layer in slice
    assert set(res["ablate_each_layer_mlp"].keys()) == {str(L) for L in sl.layer_indices}
    for loc, gL in enumerate(sl.layer_indices):
        row = res["ablate_each_layer_mlp"][str(gL)]
        assert row["local_idx"] == loc
        assert row["layer"] == gL
        for lk in ("6", "8"):
            assert math.isfinite(row["per_length"][lk]) and row["per_length"][lk] >= 0.0


def test_sublayer_mlp_ablation_fails_loud_without_mlp():
    sl = _make_qwen2_slice()
    probe = _make_synthetic_english_probe(list(sl.layer_indices), n_heads=4)
    task = InContextBilinearRegressionTask(d=4, noise_std=0.1)
    model = LinearTransferModel(sl, input_dim=task.input_dim, output_dim=task.output_dim, init_seed=7, loss_kind="mse")
    delattr(sl.layers[0], "mlp")
    with pytest.raises(ValueError, match="no `.mlp` submodule"):
        run_sublayer_mlp_ablation(
            model=model,
            task=task,
            english_probe=probe,
            lengths=(6,),
            device="cpu",
            eval_samples=4,
            batch_size=4,
            mean_cache_samples=4,
        )


@pytest.mark.parametrize("arch", ["qwen2", "gemma4"])
def test_probe_quadratic_feature_emergence_sublayer_parity_and_attribution(arch: str):
    sl = _make_qwen2_slice() if arch == "qwen2" else _make_gemma4_heterogeneous_slice()
    task = InContextBilinearRegressionTask(d=4, noise_std=0.1)
    # Omit stats_matcher so entry is strictly linear in x -> exact linear_r2 ~ 1.0, quad_r2 ~ 0.0!
    model = LinearTransferModel(
        sl,
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        stats_matcher=None,
        init_seed=19,
        loss_kind="mse",
    ).eval()

    # 1. Verify at the metal that post_attn hook captures exact residual + attn_branch on layer 0!
    raw = task.sample(batch_size=2, length=6, seed=555)
    with torch.no_grad():
        h_in = model.input_enc(raw.inputs.float()).float()
        B, T, _ = h_in.shape
        pos_ids = torch.arange(T).unsqueeze(0).expand(B, -1)
        layer0 = sl.layers[0]
        lt0 = sl.layer_types[0]
        pos_emb = sl.rotary_emb(h_in, pos_ids, layer_type=lt0) if sl._rotary_has_layer_type and lt0 else sl.rotary_emb(h_in, pos_ids)

        from studies.borrowed_geometry.lib.backbones import _build_4d_causal_mask

        attn_kwargs: dict = {
            "hidden_states": layer0.input_layernorm(h_in),
            "position_embeddings": pos_emb,
            "position_ids": pos_ids,
        }
        if arch == "gemma4":
            mask0 = (
                _build_4d_causal_mask(B, T, h_in.dtype, h_in.device, sliding_window=sl.sliding_window, boolean=True)
                if lt0 == "sliding_attention" and sl.sliding_window is not None and T > sl.sliding_window
                else None
            )
            attn_kwargs["attention_mask"] = mask0
            attn_kwargs["shared_kv_states"] = {}
        else:
            attn_kwargs["attention_mask"] = None

        attn_out, _ = layer0.self_attn(**attn_kwargs)
        if arch == "gemma4":
            expected_post_attn = h_in + layer0.post_attention_layernorm(attn_out)
        else:
            expected_post_attn = h_in + attn_out

        pa_mod, pa_name = _get_post_attn_residual_hook_target(layer0, sl.layer_indices[0])
        assert pa_name == ("pre_feedforward_layernorm" if arch == "gemma4" else "post_attention_layernorm")
        got: list[torch.Tensor] = []
        handle = pa_mod.register_forward_pre_hook(lambda _m, args: got.append(args[0].detach().clone()))
        try:
            _ = sl(h_in, position_ids=pos_ids)
        finally:
            handle.remove()
        assert (got[0] - expected_post_attn).abs().max().item() < 1e-5

    # 2. Run full quadratic emergence probe
    res = probe_quadratic_feature_emergence(
        model=model,
        task=task,
        device="cpu",
        length=12,
        n_episodes=32,
        batch_size=16,
        seed=91002,
    )
    assert _count_all_hooks(model) == 0
    json.dumps(res)

    expected_order = ["entry"]
    for gL in sl.layer_indices:
        expected_order.extend([f"L{gL}_post_attn", f"L{gL}_post_mlp"])
    assert res["sublayer_order"] == expected_order
    assert res["d"] == 4
    assert res["quad_dim"] == 10  # d*(d+1)//2
    assert res["n_train_episodes"] == 24 and res["n_test_episodes"] == 8

    # At linear entry, linear R^2 must be ~1.0 and orthogonal quadratic R^2 near 0.0
    assert res["sublayers"]["entry"]["linear_r2"] > 0.999
    assert res["sublayers"]["entry"]["quad_r2"] < 0.15

    # Every sublayer metric finite; exact telescoping attribution sum
    for key in expected_order:
        row = res["sublayers"][key]
        assert math.isfinite(row["linear_r2"])
        assert math.isfinite(row["quad_r2"])
        assert math.isfinite(row["delta_quad_r2"])

    summ = res["summary"]
    recon_gain = summ["total_delta_quad_r2_attn"] + summ["total_delta_quad_r2_mlp"]
    assert abs(recon_gain - summ["total_quad_r2_gain"]) < 1e-12
    assert len(res["per_layer_attribution"]) == len(sl.layer_indices)


@pytest.mark.parametrize("arch", ["qwen2", "gemma4"])
def test_circuit_sufficiency_curve_heterogeneous_and_endpoints(arch: str):
    sl = _make_qwen2_slice() if arch == "qwen2" else _make_gemma4_heterogeneous_slice()
    probe = _make_synthetic_english_probe(list(sl.layer_indices), n_heads=4)
    task = InContextLinearRegressionTask(d=4, noise_std=0.1)
    model = LinearTransferModel(
        sl,
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        stats_matcher=ScalarRMSMatcher(1.0),
        init_seed=23,
        loss_kind="mse",
    ).eval()

    check_batch = task.sample(batch_size=4, length=6, seed=888)
    with torch.no_grad():
        loss_before, _ = model(check_batch)

    total_heads = len(sl.layer_indices) * 4  # 16
    res = run_circuit_sufficiency_curve(
        model=model,
        task=task,
        english_probe=probe,
        lengths=(6, 8),
        device="cpu",
        ks=(0, 2, 4, total_heads),
        n_random_draws=3,
        eval_samples=8,
        batch_size=4,
        mean_cache_samples=8,
        seed=91003,
    )

    # Zero lingering hooks & exact 0.0 restoration
    assert _count_all_hooks(model) == 0
    with torch.no_grad():
        loss_after, _ = model(check_batch)
    assert abs(loss_after.item() - loss_before.item()) == 0.0

    json.dumps(res)
    if arch == "gemma4":
        assert res["head_dim"] is None
        assert res["head_dims_per_layer"] == [16, 32, 16, 16]
    else:
        assert res["head_dim"] == 16
        assert res["head_dims_per_layer"] == [16, 16, 16, 16]

    # Exact endpoint identities: keep_all == intact and keep_0 == ablate_all!
    for lk in ("6", "8"):
        assert res["by_k"]["0"]["keep_english_metric"][lk] == res["ablate_all"][lk]
        assert res["by_k"]["0"]["sufficiency_fraction"][lk] == 0.0
        assert res["by_k"][str(total_heads)]["keep_english_metric"][lk] == res["intact"][lk]
        if abs(res["ablate_all"][lk] - res["intact"][lk]) > 1e-12:
            assert abs(res["by_k"][str(total_heads)]["sufficiency_fraction"][lk] - 1.0) < 1e-12

    for k in (2, 4):
        entry = res["by_k"][str(k)]
        assert len(entry["keep_english_heads"]) == k
        assert len({tuple(p) for p in entry["keep_english_heads"]}) == k
        assert entry["n_ablated"] == total_heads - k
        for lk in ("6", "8"):
            assert math.isfinite(entry["keep_english_metric"][lk])
            assert math.isfinite(entry["keep_random_mean"][lk])
            assert math.isfinite(entry["keep_random_std"][lk])
            assert math.isfinite(entry["sufficiency_fraction"][lk])


def test_pad_batch_to_c1a_layout_and_universal_bus_swap():
    # 1. Exact channel alignment check for d=4 -> d=8
    task_d4 = InContextBilinearRegressionTask(d=4, noise_std=0.1)
    raw4 = task_d4.sample(batch_size=3, length=5, seed=1234)
    padded8 = _pad_batch_to_c1a_layout(raw4, src_d=4, dst_d=8)

    assert padded8.inputs.shape == (3, 11, 12)
    # x features [0..3] preserved identically
    assert torch.equal(padded8.inputs[:, :, :4], raw4.inputs[:, :, :4])
    # padded zero channels [4..7] identically zero
    assert torch.equal(padded8.inputs[:, :, 4:8], torch.zeros(3, 11, 4))
    # [y_val, is_x, is_y, is_anchor] shifted cleanly from [4..7] -> [8..11]
    assert torch.equal(padded8.inputs[:, :, 8:12], raw4.inputs[:, :, 4:8])
    # Anchor token has channel 11 == 1.0, query tokens have channel 9 == 1.0, y tokens have channel 10 == 1.0
    assert (padded8.inputs[:, 0, 11] == 1.0).all()
    assert (padded8.inputs[:, 1::2, 9] == 1.0).all()
    assert (padded8.inputs[:, 2::2, 10] == 1.0).all()
    assert torch.equal(padded8.inputs[:, 2::2, 8], raw4.inputs[:, 2::2, 4])

    # 2. Universal bus swap: assert 0.0 change in base_model.input_enc, stats_matcher, and backbone!
    sl = _make_qwen2_slice(seed=303)
    c1a = InContextLinearRegressionTask(d=8, noise_std=0.1)
    base_model = LinearTransferModel(
        sl,
        input_dim=c1a.input_dim,
        output_dim=c1a.output_dim,
        stats_matcher=ScalarRMSMatcher(1.0),
        init_seed=31,
        loss_kind="mse",
    )

    snap = {name: p.detach().clone() for name, p in base_model.named_parameters()}

    c1c = InContextNonlinearRegressionTask(d=4, hidden=8, noise_std=0.1)
    l4b = InContextBilinearRegressionTask(d=4, noise_std=0.1)
    gen = torch.Generator().manual_seed(404)
    cal_tr = RealRotatedTabularTask(torch.randn(40, 8, generator=gen), torch.randn(40, generator=gen), name="cal_tr")
    cal_te = RealRotatedTabularTask(torch.randn(40, 8, generator=gen), torch.randn(40, generator=gen), name="cal_te")

    swap_res = run_universal_bus_swap(
        base_model=base_model,
        target_tasks={
            "c1c": c1c,
            "l4b": l4b,
            "real_cal_housing": (cal_tr, cal_te),
        },
        device="cpu",
        steps=4,
        lr=3e-3,
        batch_size=4,
        eval_lengths=(6, 8),
        eval_samples=8,
        seed=91004,
    )
    json.dumps(swap_res)

    # Every single parameter of base_model must be frozen and unchanged to EXACT 0.0!
    for name, p in base_model.named_parameters():
        assert not p.requires_grad, f"{name} remained trainable!"
        diff = (p.detach() - snap[name]).abs().max().item()
        assert diff == 0.0, f"base_model parameter {name} changed by {diff}"

    assert swap_res["tasks"]["c1c"]["padded_zero_channels"] == 4
    assert swap_res["tasks"]["l4b"]["padded_zero_channels"] == 4
    assert swap_res["tasks"]["real_cal_housing"]["padded_zero_channels"] == 0
    for tk in ("c1c", "l4b", "real_cal_housing"):
        trow = swap_res["tasks"][tk]
        assert trow["trainable_params"] == sl.hidden_dim + 1
        assert trow["zero_shot_base_eval"] is not None
        for lk in ("6", "8"):
            assert math.isfinite(trow["final_eval"][lk]) and trow["final_eval"][lk] >= 0.0

    # 3. Shared multi-task bus: train ONE shared W_in on {C1a, C1c}, freeze, transfer to {L4-B, real_cal_housing}!
    bb_snap = {name: p.detach().clone() for name, p in sl.named_parameters()}
    mt_res = train_shared_multitask_bus(
        backbone=sl,
        stats_matcher=ScalarRMSMatcher(1.0),
        train_tasks={"c1a": c1a, "c1c": c1c},
        heldout_tasks={"l4b": l4b, "real_cal_housing": (cal_tr, cal_te)},
        device="cpu",
        steps=4,
        lr=1e-3,
        batch_size=4,
        eval_lengths=(6, 8),
        eval_samples=8,
        heldout_readout_steps=4,
        heldout_readout_lr=3e-3,
        seed=91005,
    )
    json.dumps(mt_res)
    assert mt_res["bus_input_dim"] == 12
    assert set(mt_res["train_tasks"].keys()) == {"c1a", "c1c"}
    assert set(mt_res["heldout_transfer"]["tasks"].keys()) == {"l4b", "real_cal_housing"}
    for name, p in sl.named_parameters():
        assert (p.detach() - bb_snap[name]).abs().max().item() == 0.0


def test_find_topological_split_on_real_exp_probes():
    repo_root = Path(__file__).resolve().parents[1]
    cases = [
        (
            "Llama-3.1-8B",
            repo_root / "results/exp2_full/probes/llama_english_probe.json",
            list(range(12, 18)),
            14,
            15,
            3,
            [12, 13, 14],
            [15, 16, 17],
        ),
        (
            "Qwen2.5-7B",
            repo_root / "results/exp5_full/probes/qwen_7b_english_probe.json",
            list(range(10, 16)),
            13,
            14,
            4,
            [10, 11, 12, 13],
            [14, 15],
        ),
        (
            "Gemma-4-31B",
            repo_root / "results/exp5_full/probes/gemma4_31b_english_probe.json",
            list(range(21, 27)),
            22,
            23,
            2,
            [21, 22],
            [23, 24, 25, 26],
        ),
        (
            "Qwen2.5-32B",
            repo_root / "results/exp5_full/probes/qwen_32b_english_probe.json",
            list(range(33, 39)),
            34,
            35,
            2,
            [33, 34],
            [35, 36, 37, 38],
        ),
    ]

    for name, path, layers, exp_lp, exp_li, exp_split, exp_first, exp_second in cases:
        assert path.exists(), f"Missing real probe file for {name}: {path}"
        probe = json.loads(path.read_text(encoding="utf-8"))
        out = find_topological_split(probe, layers)
        json.dumps(out)
        assert out["best_prev_layer"] == exp_lp, f"{name}: got lp={out['best_prev_layer']} != {exp_lp}"
        assert out["best_ind_layer"] == exp_li, f"{name}: got li={out['best_ind_layer']} != {exp_li}"
        assert out["split_local"] == exp_split, f"{name}: got split_local={out['split_local']} != {exp_split}"
        assert out["first_half_layers"] == exp_first
        assert out["second_half_layers"] == exp_second
        assert exp_lp in out["first_half_layers"] and exp_li not in out["first_half_layers"]
        assert exp_li in out["second_half_layers"]

    # Fail-loud checks
    synth_probe = _make_synthetic_english_probe([1, 2, 3, 4], n_heads=4)
    with pytest.raises(ValueError, match=">= 2 layers"):
        find_topological_split(synth_probe, [1])
    with pytest.raises(KeyError, match="Missing slice layers"):
        find_topological_split(synth_probe, [1, 2, 99])
