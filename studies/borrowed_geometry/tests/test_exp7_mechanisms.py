"""Fast CPU unit tests for Experiment 7 mechanisms:
  - Selective shard downloading in ``_SafetensorsCheckpoint``
  - True SSM ``random_init`` (``A_log``, ``D``, ``dt_proj.bias``, ``conv1d``)
  - Parameterless ``pre_readout_rmsnorm`` on ``LinearTransferModel``
  - ``CanonicalUniversalBusTask`` & ``pack_task_batch_to_bus``
  - ``evaluate_zero_backprop_ridge``
  - ``run_physics_circuit_autopsy`` (1-pass head attribution + monomial probe + MLP + sufficiency)
  - ``run_mamba_qwen_split_sweep``
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, RoPETransformer, _SafetensorsCheckpoint
from studies.borrowed_geometry.lib.exp7_mechanisms import (
    BUS_IDX_IS_ANCHOR,
    BUS_IDX_IS_QUERY_DELIM,
    BUS_IDX_IS_X,
    BUS_IDX_IS_Y,
    BUS_TOTAL_DIM,
    BUS_X_DIM,
    CanonicalUniversalBusTask,
    evaluate_zero_backprop_ridge,
    pack_task_batch_to_bus,
    run_mamba_qwen_split_sweep,
    run_physics_circuit_autopsy,
)
from studies.borrowed_geometry.lib.tasks import InContextLinearRegressionTask, TaskBatch
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


# ---------------------------------------------------------------------------
# 1. Index-aware Selective Shard Download
# ---------------------------------------------------------------------------

def test_selective_shard_parsing_and_resolve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weight_map = {
        "model.embed_tokens.weight": "model-00001-of-00010.safetensors",
        "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00010.safetensors",
        "model.layers.1.self_attn.q_proj.weight": "model-00002-of-00010.safetensors",
        "model.layers.20.self_attn.q_proj.weight": "model-00005-of-00010.safetensors",
        "model.layers.20.mlp.down_proj.weight": "model-00005-of-00010.safetensors",
        "model.layers.21.self_attn.q_proj.weight": "model-00005-of-00010.safetensors",
        "model.layers.22.self_attn.q_proj.weight": "model-00006-of-00010.safetensors",
        "model.layers.79.mlp.down_proj.weight": "model-00010-of-00010.safetensors",
        "model.norm.weight": "model-00010-of-00010.safetensors",
        "lm_head.weight": "model-00010-of-00010.safetensors",
    }

    # Only layers 20..22 requested -> ONLY shards 00005 and 00006 (excludes embed shard 00001 & norm shard 00010!)
    shards = _SafetensorsCheckpoint.select_needed_shards(
        weight_map, needed_layer_indices=[20, 21, 22], include_embeddings=False
    )
    assert shards == [
        "model-00005-of-00010.safetensors",
        "model-00006-of-00010.safetensors",
    ]

    # Including embeddings adds shard 00001 and norm shard 00010
    shards_emb = _SafetensorsCheckpoint.select_needed_shards(
        weight_map, needed_layer_indices=[20], include_embeddings=True
    )
    assert shards_emb == [
        "model-00001-of-00010.safetensors",
        "model-00005-of-00010.safetensors",
        "model-00010-of-00010.safetensors",
    ]

    # Mock huggingface_hub to prove _resolve_snapshot_dir downloads ONLY needed shards
    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    captured_calls: list[dict] = []

    def _fake_hf_hub_download(repo_id: str, filename: str, revision=None):
        assert filename == "model.safetensors.index.json"
        return str(index_path)

    def _fake_snapshot_download(repo_id: str, revision=None, allow_patterns=None):
        captured_calls.append({"repo_id": repo_id, "allow_patterns": list(allow_patterns)})
        return str(tmp_path)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = _fake_hf_hub_download  # type: ignore[attr-defined]
    fake_hub.snapshot_download = _fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    ckpt = _SafetensorsCheckpoint("org/fake-72b-model", needed_layer_indices=[20, 21, 22])
    resolved = ckpt._resolve_snapshot_dir()
    assert resolved == tmp_path
    assert len(captured_calls) == 1
    patterns = captured_calls[0]["allow_patterns"]
    assert "*.safetensors" not in patterns
    assert "model-00005-of-00010.safetensors" in patterns
    assert "model-00006-of-00010.safetensors" in patterns
    assert "model-00001-of-00010.safetensors" not in patterns
    assert "model-00010-of-00010.safetensors" not in patterns

    # Fallback when index.json is missing (single-shard model.safetensors)
    def _missing_index(repo_id: str, filename: str, revision=None):
        raise FileNotFoundError("no index")

    fake_hub.hf_hub_download = _missing_index  # type: ignore[attr-defined]
    captured_calls.clear()
    ckpt_fb = _SafetensorsCheckpoint("org/fake-single-shard", needed_layer_indices=[0, 1])
    ckpt_fb._resolve_snapshot_dir()
    assert len(captured_calls) == 1
    assert "*.safetensors" in captured_calls[0]["allow_patterns"]


# ---------------------------------------------------------------------------
# 2. True random_init for SSM (Falcon-Mamba-like) layers
# ---------------------------------------------------------------------------

class _MockMambaMixer(nn.Module):
    def __init__(self, hidden_dim: int = 16, d_state: int = 8):
        super().__init__()
        self.in_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.conv1d = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, groups=hidden_dim, padding=3)
        self.A_log = nn.Parameter(torch.full((hidden_dim, d_state), 3.14159))
        self.D = nn.Parameter(torch.full((hidden_dim,), 7.77))
        self.dt_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        nn.init.constant_(self.dt_proj.bias, 5.55)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.in_proj(x))


class _MockMambaLayer(nn.Module):
    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        self.mixer = _MockMambaMixer(hidden_dim=hidden_dim)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        return hidden_states + self.mixer(hidden_states)


def test_ssm_random_init_reinitializes_A_log_D_dt_and_conv1d() -> None:
    layer = _MockMambaLayer(hidden_dim=16)
    with torch.no_grad():
        layer.mixer.conv1d.weight.fill_(2.5)
        layer.mixer.conv1d.bias.fill_(1.25)

    orig_A = layer.mixer.A_log.detach().clone()
    orig_D = layer.mixer.D.detach().clone()
    orig_dt_b = layer.mixer.dt_proj.bias.detach().clone()
    orig_conv_w = layer.mixer.conv1d.weight.detach().clone()
    orig_conv_b = layer.mixer.conv1d.bias.detach().clone()

    slc = FrozenHFSlice(
        layers=nn.ModuleList([layer]),
        rotary_emb=None,
        hidden_dim=16,
        layer_indices=[0],
        layer_types=["linear_attention"],
        compute_dtype=torch.float32,
        mode="random_init",
        shuffle_seed=123,
    )

    m = slc.layers[0].mixer
    assert not torch.allclose(m.A_log, orig_A)
    assert not torch.allclose(m.D, orig_D)
    assert not torch.allclose(m.dt_proj.bias, orig_dt_b)
    assert not torch.allclose(m.conv1d.weight, orig_conv_w)
    assert not torch.allclose(m.conv1d.bias, orig_conv_b)

    # A = -exp(A_log) must be strictly negative and well-conditioned in [-16, -0.5]
    A = -torch.exp(m.A_log)
    assert torch.all(A <= -0.5 + 1e-5) and torch.all(A >= -16.0 - 1e-5)
    # D must have non-zero variance (not constant 1.0)
    assert float(m.D.std().item()) > 0.01
    # conv1d.bias zeroed
    assert torch.allclose(m.conv1d.bias, torch.zeros_like(m.conv1d.bias))


# ---------------------------------------------------------------------------
# 3. Parameterless pre_readout_rmsnorm on LinearTransferModel
# ---------------------------------------------------------------------------

class _HugeScaleBackbone(nn.Module):
    def __init__(self, hidden_dim: int = 32, scale: float = 4000.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.scale = scale

    def forward(self, x: torch.Tensor, position_ids=None) -> torch.Tensor:
        return x * self.scale


def test_pre_readout_rmsnorm_zero_extra_params_and_unit_rms() -> None:
    bb = _HugeScaleBackbone(hidden_dim=32, scale=4000.0)
    m_off = LinearTransferModel(bb, input_dim=8, output_dim=4, init_seed=7, loss_kind="mse", pre_readout_rmsnorm=False)
    m_on = LinearTransferModel(bb, input_dim=8, output_dim=4, init_seed=7, loss_kind="mse", pre_readout_rmsnorm=True)

    # Zero extra trainable parameters
    assert m_on.trainable_param_count() == m_off.trainable_param_count()
    assert m_on.frozen_param_count() == m_off.frozen_param_count()

    # Capture tensor entering decoder
    captured_in: list[torch.Tensor] = []

    def _hook(_mod, args):
        captured_in.append(args[0].detach().clone())

    h = m_on.decoder.register_forward_pre_hook(_hook)
    try:
        batch = TaskBatch(
            inputs=torch.randn(4, 10, 8),
            targets=torch.randn(4, 10, 4),
            mask=torch.ones(4, 10),
            length=4,
        )
        loss, _ = m_on(batch)
        assert torch.isfinite(loss)
    finally:
        h.remove()

    assert len(captured_in) == 1
    rms = captured_in[0].pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


# ---------------------------------------------------------------------------
# 4. CanonicalUniversalBusTask & pack_task_batch_to_bus
# ---------------------------------------------------------------------------

def test_canonical_universal_bus_and_packing() -> None:
    task_joint = CanonicalUniversalBusTask(mode="joint", noise_std=0.05)
    assert task_joint.input_dim == BUS_TOTAL_DIM == 20
    assert task_joint.output_dim == 4

    # Test all 3 subtasks explicitly
    b_1a = task_joint.sample(batch_size=8, length=6, seed=1, force_subtask="1a")
    assert b_1a.inputs.shape == (8, 2 * 6 + 3, 20)
    assert b_1a.targets.shape == (8, 2 * 6 + 3, 4)
    assert torch.all(b_1a.inputs[:, 0, BUS_IDX_IS_ANCHOR] == 1.0)
    assert torch.all(b_1a.inputs[:, 2 * 6 + 1, BUS_IDX_IS_QUERY_DELIM] == 1.0)
    assert torch.all(b_1a.mask[:, -1] == 1.0)
    assert float(b_1a.mask[:, :-1].abs().max().item()) == 0.0
    # Zero-padding beyond 8 key bits
    assert float(b_1a.inputs[:, :, 8:BUS_X_DIM].abs().max().item()) == 0.0

    b_c1a = task_joint.sample(batch_size=16, length=8, seed=2, force_subtask="c1a")
    assert b_c1a.inputs.shape == (16, 2 * 8 + 1, 20)
    assert float(b_c1a.inputs[:, :, BUS_IDX_IS_QUERY_DELIM].abs().max().item()) == 0.0
    # Zero leakage: y_slot at x-query tokens (odd positions) must be identically 0
    assert float(b_c1a.inputs[:, 1::2, BUS_X_DIM:BUS_IDX_IS_X].abs().max().item()) == 0.0
    # x_slot at y-value tokens (even positions >= 2) must be identically 0
    assert float(b_c1a.inputs[:, 2::2, :BUS_X_DIM].abs().max().item()) == 0.0

    b_l4b = task_joint.sample(batch_size=64, length=8, seed=3, force_subtask="l4b")
    assert b_l4b.inputs.shape == (64, 2 * 8 + 1, 20)
    assert float(b_l4b.inputs[:, :, BUS_IDX_IS_QUERY_DELIM].abs().max().item()) == 0.0
    assert float(b_l4b.inputs[:, 1::2, BUS_X_DIM:BUS_IDX_IS_X].abs().max().item()) == 0.0

    # c1a_only mode always emits paired T = 2L + 1 with is_query_delim == 0
    task_c1a_only = CanonicalUniversalBusTask(mode="c1a_only")
    for s in range(10):
        b = task_c1a_only.sample(batch_size=4, length=5, seed=s)
        assert b.inputs.shape == (4, 11, 20)
        assert float(b.inputs[:, :, BUS_IDX_IS_QUERY_DELIM].abs().max().item()) == 0.0

    # pack_task_batch_to_bus on a d_x=4, d_y=1 paired task
    lin_task = InContextLinearRegressionTask(d=4, noise_std=0.1)
    raw = lin_task.sample(batch_size=6, length=5, seed=42)
    packed = pack_task_batch_to_bus(raw, d_x=4, d_y=1, d_bus=20)
    assert packed.inputs.shape == (6, 11, 20)
    assert packed.targets.shape == (6, 11, 1)
    assert torch.allclose(packed.inputs[:, :, :4], raw.inputs[:, :, :4])
    assert float(packed.inputs[:, :, 4:12].abs().max().item()) == 0.0
    assert torch.allclose(packed.inputs[:, :, 12:13], raw.inputs[:, :, 4:5])
    assert float(packed.inputs[:, :, 13:16].abs().max().item()) == 0.0
    assert torch.allclose(packed.inputs[:, :, BUS_IDX_IS_X : BUS_IDX_IS_ANCHOR + 1], raw.inputs[:, :, 5:8])
    assert float(packed.inputs[:, :, BUS_IDX_IS_QUERY_DELIM].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. evaluate_zero_backprop_ridge end-to-end
# ---------------------------------------------------------------------------

def test_evaluate_zero_backprop_ridge_end_to_end() -> None:
    bb = RoPETransformer(hidden_dim=32, num_layers=2, n_heads=4, intermediate_dim=64, freeze=True, init_seed=7)
    bus_model = LinearTransferModel(bb, input_dim=20, output_dim=4, init_seed=11, loss_kind="mse")
    task = InContextLinearRegressionTask(d=4, noise_std=0.1)

    res = evaluate_zero_backprop_ridge(
        bus_model=bus_model,
        task=task,
        d_x=4,
        d_y=1,
        n_fit=25,
        fit_length=8,
        eval_lengths=(8, 12),
        n_eval=16,
        alphas=(1e-2, 1.0, 100.0),
        seed=5,
        batch_size=8,
        device="cpu",
    )

    assert res["best_alpha"] in (1e-2, 1.0, 100.0)
    assert res["W_out"].shape == (32, 1)
    assert res["b_out"].shape == (1,)
    assert torch.isfinite(res["W_out"]).all()
    assert torch.isfinite(res["b_out"]).all()
    for lk in ("8", "12"):
        row = res["per_length"][lk]
        for k in ("mse_second_half", "mse_all", "t0_mse", "episode_shuffle_mse"):
            assert k in row and row[k] >= 0.0 and torch.isfinite(torch.tensor(row[k]))


# ---------------------------------------------------------------------------
# 6. run_physics_circuit_autopsy (1-pass head attribution + monomial probe)
# ---------------------------------------------------------------------------

def _make_tiny_qwen_slice(seed: int = 19, n_layers: int = 3) -> tuple[FrozenHFSlice, dict]:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    hf = Qwen2ForCausalLM(cfg)
    hf.eval()
    slc = FrozenHFSlice.from_hf_model(hf, start=0, end=n_layers - 1, compute_dtype=torch.float32)

    # Synthetic English probe dict matching probe_english_heads schema
    heads = []
    for lyr in range(n_layers):
        for hd in range(4):
            heads.append(
                {
                    "layer": lyr,
                    "head": hd,
                    "prev_token": 0.9 if (lyr == 0 and hd == 0) else 0.1 + 0.05 * hd,
                    "induction": 0.95 if (lyr == n_layers - 1 and hd in (0, 1)) else 0.05 + 0.03 * lyr,
                    "entropy": 1.0 + 0.1 * hd,
                }
            )
    probe = {"n_heads": 4, "heads": heads}
    return slc, probe


def test_run_physics_circuit_autopsy_on_mock_transformer() -> None:
    slc, probe = _make_tiny_qwen_slice(seed=19, n_layers=3)
    task = InContextLinearRegressionTask(d=4, noise_std=0.1)
    model = LinearTransferModel(slc, input_dim=task.input_dim, output_dim=1, init_seed=3, loss_kind="mse")

    out = run_physics_circuit_autopsy(
        model=model,
        task=task,
        probe_result=probe,
        lengths=(6,),
        device="cpu",
        fractions=(0.10, 0.25),
        ks=(2, 4),
        compare_ks=(2, 4),
        n_random_draws=2,
        eval_samples=8,
        mean_cache_samples=8,
        attr_samples=8,
        probe_n_episodes=12,
        probe_length=6,
        batch_size=4,
        seed=77,
    )

    assert out["n_heads_total"] == 12
    assert "0.10" in out["fraction_to_k"] and "0.25" in out["fraction_to_k"]
    # 1-pass head attribution produced finite non-negative scores for all 12 heads
    attr = out["head_attribution"]
    assert len(attr["heads"]) == 12
    assert all(h["physics_attr"] >= 0.0 for h in attr["heads"])
    assert any(h["physics_attr"] > 0.0 for h in attr["heads"])
    assert -1.0 <= attr["spearman_with_english_induction"] <= 1.0
    assert "2" in attr["sufficiency_comparison"] and "4" in attr["sufficiency_comparison"]
    for k_str in ("2", "4"):
        cmp = attr["sufficiency_comparison"][k_str]
        assert set(cmp.keys()) >= {
            "top_k_english",
            "top_k_physics_attributed",
            "top_k_non_induction_physics",
        }
    # MLP ablation + monomial probe populated
    assert "ablate_all_mlps" in out["mlp_ablation"]
    mp = out["monomial_probe"]
    assert mp["sublayer_order"][0] == "entry"
    assert len(mp["sublayer_order"]) == 1 + 2 * 3
    assert "final_nonlinear_r2" in mp["summary"]


# ---------------------------------------------------------------------------
# 7. run_mamba_qwen_split_sweep
# ---------------------------------------------------------------------------

def test_run_mamba_qwen_split_sweep() -> None:
    task = InContextLinearRegressionTask(d=4, noise_std=0.1)
    bb_mamba = RoPETransformer(hidden_dim=24, num_layers=6, n_heads=4, intermediate_dim=48, freeze=True, init_seed=1)
    bb_qwen = RoPETransformer(hidden_dim=32, num_layers=4, n_heads=4, intermediate_dim=64, freeze=True, init_seed=2)
    m_mamba = LinearTransferModel(bb_mamba, input_dim=task.input_dim, output_dim=1, init_seed=10, loss_kind="mse")
    m_qwen = LinearTransferModel(bb_qwen, input_dim=task.input_dim, output_dim=1, init_seed=20, loss_kind="mse")

    out = run_mamba_qwen_split_sweep(
        mamba_model=m_mamba,
        qwen_model=m_qwen,
        task=task,
        qwen_split=2,
        mamba_splits=(2, 4),
        cal_length=6,
        test_length=6,
        device="cpu",
        n_cka_episodes=12,
        n_cal=12,
        n_test=8,
        batch_size=4,
    )

    assert len(out["cka_by_mamba_layer"]) == 6
    assert 1 <= out["s_cka_star"] < 6
    assert out["s_cka_star"] in out["sweep_splits"]
    for ms in out["sweep_splits"]:
        row = out["sweep_results"][str(ms)]
        assert "mamba_to_qwen" in row and "qwen_to_mamba" in row
        for dkey in ("mamba_to_qwen", "qwen_to_mamba"):
            ctrls = row[dkey]["controls"]
            assert set(ctrls.keys()) == {"bypass_first_half", "bypass_second_half", "episode_shuffled"}
    assert out["best_cut"]["mamba_split"] in out["sweep_splits"]
