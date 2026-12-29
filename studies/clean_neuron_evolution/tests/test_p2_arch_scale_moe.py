"""Pure-CPU unit tests for V5 Phase 2 (Architecture x Scale x MoE Phase Diagram)."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v5_physics.run_p2_arch_scale_moe import (
    P2_FAMILY_SPECS,
    FastOrthogonalTransform,
    OlmoeAdapter,
    compute_moe_f1_trained_vs_init_fp32,
    compute_rho_mean_fp64,
    fwht_fp32,
    mask_weakest_native_mean_fp32,
    mask_weakest_rotated_mean_fp32,
    run_dense_ablation_zero_and_mean_fp32,
    run_moe_ablation_zero_and_mean_fp32,
)
from studies.clean_neuron_evolution.experiments.run_v4_quantile_bpr import (
    make_full_orthogonal_matrix_fp32,
    mask_weakest_native_fp32,
)


# ---------------------------------------------------------------------------
# Lightweight Mock Models (Pure CPU)
# ---------------------------------------------------------------------------

class MockRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.to(torch.float32)
        return (x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight).to(x.dtype)


class MockOlmoMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MockOlmo1Layer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.post_attention_layernorm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mlp = MockOlmoMLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.post_attention_layernorm(x))


class MockOlmo1Model(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 16, d_mlp: int = 32, n_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(model_type="olmo", hidden_size=d_model, intermediate_size=d_mlp)
        self.embed = nn.Embedding(vocab, d_model)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([MockOlmo1Layer(d_model, d_mlp) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids: torch.Tensor):
        h = self.embed(input_ids)
        for lyr in self.model.layers:
            h = lyr(h)
        return SimpleNamespace(logits=self.lm_head(h))


class MockGptNeoxMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.dense_h_to_4h = nn.Linear(d_model, d_mlp, bias=True)
        self.dense_4h_to_h = nn.Linear(d_mlp, d_model, bias=True)
        self.act = nn.GELU(approximate="none")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense_4h_to_h(self.act(self.dense_h_to_4h(x)))


class MockGptNeoxLayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.post_attention_layernorm = nn.LayerNorm(d_model)
        self.mlp = MockGptNeoxMLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.post_attention_layernorm(x))


class MockGptNeoxModel(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 16, d_mlp: int = 32, n_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(model_type="gpt_neox", hidden_size=d_model, hidden_act="gelu")
        self.embed = nn.Embedding(vocab, d_model)
        self.gpt_neox = nn.Module()
        self.gpt_neox.layers = nn.ModuleList([MockGptNeoxLayer(d_model, d_mlp) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids: torch.Tensor):
        h = self.embed(input_ids)
        for lyr in self.gpt_neox.layers:
            h = lyr(h)
        return SimpleNamespace(logits=self.lm_head(h))


class MockOlmoeTopKRouter(nn.Module):
    def __init__(self, d_model: int, num_experts: int, top_k: int, norm_topk_prob: bool = False):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.weight = nn.Parameter(torch.randn(num_experts, d_model) * 0.2)

    def forward(self, h: torch.Tensor):
        logits = F.linear(h, self.weight)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        w, idx = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            w = w / w.sum(dim=-1, keepdim=True)
        return logits, w.to(h.dtype), idx


class MockFusedExperts(nn.Module):
    def __init__(self, num_experts: int, d_model: int, d_exp: int):
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * d_exp, d_model) * 0.15)
        self.down_proj = nn.Parameter(torch.randn(num_experts, d_model, d_exp) * 0.15)

    def forward(self, h: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(h)
        for e in range(self.num_experts):
            hm = (top_k_index == e)
            if not bool(hm.any().item()):
                continue
            tok_idx, k_pos = torch.where(hm)
            g, u = F.linear(h[tok_idx], self.gate_up_proj[e]).chunk(2, dim=-1)
            a = F.silu(g) * u
            y = F.linear(a, self.down_proj[e]) * top_k_weights[tok_idx, k_pos, None]
            out.index_add_(0, tok_idx, y)
        return out


class MockSparseMoeBlock(nn.Module):
    def __init__(self, d_model: int, d_exp: int, num_experts: int = 4, top_k: int = 2, fused: bool = True):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = False
        self.fused = fused
        if fused:
            self.gate = MockOlmoeTopKRouter(d_model, num_experts, top_k, norm_topk_prob=False)
            self.experts = MockFusedExperts(num_experts, d_model, d_exp)
        else:
            self.gate = nn.Linear(d_model, num_experts, bias=False)
            self.experts = nn.ModuleList([MockOlmoMLP(d_model, d_exp) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = x.reshape(-1, D)
        if self.fused:
            _, w, idx = self.gate(h)
            y = self.experts(h, idx, w)
        else:
            logits = self.gate(h)
            probs = F.softmax(logits, dim=-1, dtype=torch.float32)
            w, idx = torch.topk(probs, self.top_k, dim=-1)
            y = torch.zeros_like(h)
            for e in range(self.num_experts):
                hm = (idx == e)
                if not bool(hm.any().item()):
                    continue
                tok_idx, k_pos = torch.where(hm)
                ye = self.experts[e](h[tok_idx]) * w[tok_idx, k_pos, None].to(h.dtype)
                y.index_add_(0, tok_idx, ye)
        return y.reshape(B, T, D)


class MockOlmoeLayer(nn.Module):
    def __init__(self, d_model: int, d_exp: int, num_experts: int = 4, top_k: int = 2, fused: bool = True):
        super().__init__()
        self.post_attention_layernorm = MockRMSNorm(d_model)
        self.mlp = MockSparseMoeBlock(d_model, d_exp, num_experts=num_experts, top_k=top_k, fused=fused)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.post_attention_layernorm(x))


class MockOlmoeModel(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 16, d_exp: int = 16, num_experts: int = 4, top_k: int = 2, n_layers: int = 2, fused: bool = True):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="olmoe", hidden_size=d_model, intermediate_size=d_exp,
            num_experts=num_experts, num_experts_per_tok=top_k, norm_topk_prob=False,
        )
        self.embed = nn.Embedding(vocab, d_model)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [MockOlmoeLayer(d_model, d_exp, num_experts=num_experts, top_k=top_k, fused=fused) for _ in range(n_layers)]
        )
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids: torch.Tensor):
        h = self.embed(input_ids)
        for lyr in self.model.layers:
            h = lyr(h)
        return SimpleNamespace(logits=self.lm_head(h))


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------

def test_p2_family_specs_verified():
    expected = {"olmo1-7b", "olmoe-1b-7b", "pythia70m", "pythia410m", "pythia1.4b", "pythia12b"}
    assert set(P2_FAMILY_SPECS.keys()) == expected
    for fam, sp in P2_FAMILY_SPECS.items():
        assert len(sp["layers"]) == 4
        assert sp["rev_5pct"] != sp["rev_final"]
        if fam.startswith("pythia"):
            assert "-deduped" not in sp["model_id"]
            assert sp["rev_5pct"] == "step7000"
            assert sp["rev_final"] == "step143000"
    assert P2_FAMILY_SPECS["olmoe-1b-7b"]["is_moe"] is True
    assert P2_FAMILY_SPECS["olmo1-7b"]["is_moe"] is False


def test_fast_orthogonal_transform_exact_isometry():
    torch.manual_seed(0)
    # Test both dense QR mode and power-of-2 FWHT/Butterfly mode
    for dim, thresh in ((32, 64), (64, 32)):
        tr = FastOrthogonalTransform(dim=dim, seed=123, device=torch.device("cpu"), dense_threshold=thresh)
        x = torch.randn(10, dim, dtype=torch.float32)
        y = tr.forward(x)
        x_rec = tr.inverse(y)
        # Norm preservation & exact inversion
        assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5, rtol=1e-5)
        assert torch.allclose(x, x_rec, atol=1e-5, rtol=1e-5)
        # Explicit matrix orthogonality Q^T Q = I
        eye = torch.eye(dim, dtype=torch.float32)
        Q_mat = tr.forward(eye)  # rows are Q e_i
        gram = Q_mat @ Q_mat.t()
        assert float((gram - eye).abs().max().item()) < 1e-5


def test_zero_vs_mean_ablation_and_rho_mean():
    torch.manual_seed(7)
    # Biased activations: large constant mean + small noise
    N, D = 256, 32
    mu_true = torch.full((D,), 3.0, dtype=torch.float32)
    noise = torch.randn(N, D, dtype=torch.float32) * 0.2
    a = mu_true.unsqueeze(0) + noise
    mu_emp = a.mean(dim=0)

    rho = compute_rho_mean_fp64(a.numpy())
    assert rho["rho_mean_all"] > 50.0  # Strong mean floor

    # Threshold that ablates all entries (threshold > max |a|)
    thr_all = float(a.abs().max().item()) + 1.0
    a_zero, fz = mask_weakest_native_fp32(a, thr_all)
    a_mean, fm = mask_weakest_native_mean_fp32(a, mu_emp, thr_all)
    assert fz == 1.0 and fm == 1.0
    # Zero ablation incurs huge MSE (~9.0); mean ablation incurs only variance (~0.04)
    err_zero = float((a - a_zero).pow(2).mean().item())
    err_mean = float((a - a_mean).pow(2).mean().item())
    assert err_zero > 50.0 * err_mean

    # Rotated mean ablation with threshold=0 is exact identity
    R = make_full_orthogonal_matrix_fp32(D, seed=99, device=torch.device("cpu"))
    a_rot_id, fr0 = mask_weakest_rotated_mean_fp32(a, R, mu_emp, threshold=0.0)
    assert fr0 == 0.0
    assert torch.allclose(a, a_rot_id, atol=1e-5)


@pytest.mark.parametrize("model_cls", [MockOlmo1Model, MockGptNeoxModel])
def test_dense_gate0_parity_and_ablation(model_cls):
    torch.manual_seed(11)
    model = model_cls(vocab=48, d_model=16, d_mlp=32, n_layers=2).eval()
    adapter = MLPAdapter.from_model(model)
    ids = torch.randint(0, 48, (4, 12), dtype=torch.long)
    g0 = adapter.gate0_parity_check(ids, layers=[0, 1], fold_pre_ln=True, tol=1e-4)
    assert g0["max_rel_err"] < 1e-4

    res_c = run_dense_ablation_zero_and_mean_fp32(
        adapter, ids.numpy(), layers=[0, 1], q_levels=(0.50, 0.922),
        batch_size=2, seed=42, device=torch.device("cpu"),
    )
    assert "zero_ablation" in res_c and "mean_ablation" in res_c
    assert res_c["rho_mean_all_mean"] >= 0.0
    assert "q_0.922" in res_c["zero_ablation"]["targets"]["all_2_layers"]["by_q"]
    assert "q_0.922" in res_c["mean_ablation"]["targets"]["all_2_layers"]["by_q"]


@pytest.mark.parametrize("fused", [True, False])
def test_moe_gate0_parity_f1_init_and_ablation(fused):
    torch.manual_seed(21)
    model = MockOlmoeModel(vocab=48, d_model=16, d_exp=16, num_experts=4, top_k=2, n_layers=2, fused=fused).eval()
    adapter = OlmoeAdapter.from_model(model)
    assert adapter.is_fused is fused
    assert adapter.num_experts == 4 and adapter.top_k == 2 and adapter.d_total == 64

    ids = torch.randint(0, 48, (6, 12), dtype=torch.long)
    g0 = adapter.gate0_parity_check(ids, layers=[0, 1], tol=1e-4)
    assert g0["max_rel_err"] < 1e-4

    # Measurement B: MoE total_routed vs intra_expert F1_trained / F1_init
    io = adapter.capture_moe_io_fp32(ids, layers=[0])
    h_flat = io[0]["h_in"].reshape(-1, adapter.d_model)
    res_b = compute_moe_f1_trained_vs_init_fp32(
        adapter, layer=0, h_in=h_flat, n_dirs=12, n_init_seeds=2, n_experts_intra=4, seed=42
    )
    assert res_b["routed_hard_zero_frac"] == pytest.approx(0.5, abs=1e-6)
    for scope in ("total_routed", "intra_expert"):
        for b in ("top_1pct", "top_7.8pct", "bot_92.2pct"):
            entry = res_b[scope]["bins"][b]
            assert np.isfinite(entry["F1_trained"]) and entry["F1_trained"] >= 0.0
            assert np.isfinite(entry["F1_init"]) and entry["F1_init"] >= 0.0

    # Measurement C: MoE intra_expert AND layer_wide, zero AND mean ablation
    res_c = run_moe_ablation_zero_and_mean_fp32(
        adapter, ids.numpy(), layers=[0, 1], q_levels=(0.50, 0.922),
        batch_size=3, seed=42, device=torch.device("cpu"),
    )
    for scope in ("intra_expert", "layer_wide"):
        for mode in ("zero_ablation", "mean_ablation"):
            q922 = res_c[scope][mode]["targets"]["all_2_layers"]["by_q"]["q_0.922"]
            assert np.isfinite(q922["kl_native"]) and q922["kl_native"] >= 0.0
            assert np.isfinite(q922["kl_rot"]) and q922["kl_rot"] >= 0.0
            assert np.isfinite(q922["kl_ratio_rot_over_native"])
