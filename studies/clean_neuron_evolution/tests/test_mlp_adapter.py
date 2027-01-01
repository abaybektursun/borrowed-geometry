"""Unit tests for studies/clean_neuron_evolution/lib/mlp_adapter.py.

Uses tiny synthetic PyTorch nn.Module mocks (plus real tiny HF Qwen2/Llama configs
when transformers is installed) for OLMo-3/OLMo-2 (SwiGLU, post-norm), OLMo-1,
Qwen2/2.5 (Pre-LN RMSNorm, SwiGLU, GQA + QKV biases), Llama-3 (Pre-LN RMSNorm,
SwiGLU, GQA), GPT-NeoX/Pythia (biased GELU, parallel residual, LayerNorm), and
OLMoE MoE fail-loud check — all with zero network downloads and zero scipy dependency.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from studies.clean_neuron_evolution.lib.decomposition import eval_activation_fp32
except ModuleNotFoundError:
    def eval_activation_fp32(weights, h_in: np.ndarray, gelu_approx: str = "none") -> np.ndarray:
        """Pure-PyTorch fallback when scipy is not installed."""
        h_t = torch.as_tensor(h_in, dtype=torch.float32)
        if weights.arch == "gelu_bias":
            w_t = torch.as_tensor(weights.w_in, dtype=torch.float32)
            z = torch.matmul(h_t, w_t) + float(weights.b_in)
            return F.gelu(z, approximate=gelu_approx).numpy().astype(np.float32)
        w_g = torch.as_tensor(weights.w_g, dtype=torch.float32)
        w_u = torch.as_tensor(weights.w_u, dtype=torch.float32)
        return (F.silu(torch.matmul(h_t, w_g)) * torch.matmul(h_t, w_u)).numpy().astype(np.float32)

from studies.clean_neuron_evolution.lib.mlp_adapter import (
    MLPAdapter,
    make_random_rotation_basis,
)

try:
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
    HAS_HF_QWEN_LLAMA = True
except (ModuleNotFoundError, ImportError):
    HAS_HF_QWEN_LLAMA = False


# ---------------------------------------------------------------------------
# Tiny synthetic model mocks (zero downloads)
# ---------------------------------------------------------------------------
class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * inv_rms).to(x.dtype) * self.weight


class _CausalSelfAttn(nn.Module):
    """Minimal causal self-attention so causal leakage tests are realistic."""

    def __init__(self, d_model: int):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-1, -2)) / (d ** 0.5)
        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        return self.o_proj(torch.matmul(attn, v))


class _SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(a)


class _OlmoLayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.self_attn = _CausalSelfAttn(d_model)
        self.post_attention_layernorm = _RMSNorm(d_model)
        self.mlp = _SwiGLUMLP(d_model, d_mlp)
        self.post_feedforward_layernorm = _RMSNorm(d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.post_attention_layernorm(self.self_attn(h))
        h = h + self.post_feedforward_layernorm(self.mlp(h))
        return h


class _MockOlmoModel(nn.Module):
    def __init__(
        self,
        model_type: str = "olmo3",
        vocab_size: int = 32,
        d_model: int = 16,
        d_mlp: int = 24,
        n_layers: int = 3,
    ):
        super().__init__()
        self.config = SimpleNamespace(
            model_type=model_type,
            hidden_size=d_model,
            num_hidden_layers=n_layers,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList([_OlmoLayer(d_model, d_mlp) for _ in range(n_layers)])
        self.model.norm = _RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        logits = self.lm_head(self.model.norm(h))
        return SimpleNamespace(logits=logits)


class _GPTNeoXMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int, gelu_approx: str = "none"):
        super().__init__()
        self.dense_h_to_4h = nn.Linear(d_model, d_mlp, bias=True)
        self.act = nn.GELU(approximate=gelu_approx)
        self.dense_4h_to_h = nn.Linear(d_mlp, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.act(self.dense_h_to_4h(x))
        return self.dense_4h_to_h(a)


class _GPTNeoXLayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int, gelu_approx: str = "none"):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d_model, eps=1e-5)
        self.post_attention_layernorm = nn.LayerNorm(d_model, eps=1e-5)
        # Non-trivial learned gamma/beta to test Pre-LN folding thoroughly
        with torch.no_grad():
            self.post_attention_layernorm.weight.uniform_(0.5, 2.0)
            self.post_attention_layernorm.bias.normal_(0.0, 0.5)
        self.attention = _CausalSelfAttn(d_model)
        self.mlp = _GPTNeoXMLP(d_model, d_mlp, gelu_approx=gelu_approx)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # Parallel residual (Pythia default)
        attn_out = self.attention(self.input_layernorm(h))
        mlp_out = self.mlp(self.post_attention_layernorm(h))
        return h + attn_out + mlp_out


class _MockGPTNeoXModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 32,
        d_model: int = 16,
        d_mlp: int = 32,
        n_layers: int = 3,
        gelu_approx: str = "none",
    ):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="gpt_neox",
            hidden_size=d_model,
            num_hidden_layers=n_layers,
            hidden_act="gelu" if gelu_approx == "none" else "gelu_new",
        )
        self.gpt_neox = nn.Module()
        self.gpt_neox.embed_in = nn.Embedding(vocab_size, d_model)
        self.gpt_neox.layers = nn.ModuleList(
            [_GPTNeoXLayer(d_model, d_mlp, gelu_approx=gelu_approx) for _ in range(n_layers)]
        )
        self.gpt_neox.final_layer_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.embed_out = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None):
        h = self.gpt_neox.embed_in(input_ids)
        for layer in self.gpt_neox.layers:
            h = layer(h)
        logits = self.embed_out(self.gpt_neox.final_layer_norm(h))
        return SimpleNamespace(logits=logits)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model_type", ["olmo3", "olmo2"])
def test_olmo_auto_detect_and_gate0_parity(model_type: str):
    torch.manual_seed(0)
    model = _MockOlmoModel(model_type=model_type).eval()
    adapter = MLPAdapter.from_model(model)

    assert adapter.model_family == model_type
    assert adapter.arch == "swiglu"
    assert adapter.n_layers == 3
    assert adapter.d_model == 16
    assert adapter.d_mlp == 24

    input_ids = torch.randint(0, 32, (2, 7))
    errs = adapter.gate0_parity_check(input_ids, layers=[0, 1, 2], tol=1e-5)
    assert errs["max_rel_err"] < 1e-5

    # Single-neuron extraction + eval_activation_fp32 matches captured a
    io = adapter.capture_mlp_io_fp32(input_ids, layers=[1], token_positions=[2, 5])
    assert io[1]["h_in"].shape == (2, 2, 16)
    assert io[1]["a"].shape == (2, 2, 24)
    w_n = adapter.extract_neuron_weights_fp32(layer=1, neuron=5)
    a_recomp = eval_activation_fp32(w_n, io[1]["h_in"].numpy())
    a_true = io[1]["a"][..., 5].numpy()
    assert np.max(np.abs(a_recomp - a_true)) < 1e-5


@pytest.mark.parametrize("gelu_approx", ["none", "tanh"])
@pytest.mark.parametrize("fold_pre_ln", [True, False])
def test_gpt_neox_auto_detect_preln_fold_and_gate0_parity(gelu_approx: str, fold_pre_ln: bool):
    torch.manual_seed(1)
    model = _MockGPTNeoXModel(gelu_approx=gelu_approx).eval()
    adapter = MLPAdapter.from_model(model)

    assert adapter.model_family == "gpt_neox"
    assert adapter.arch == "gelu_bias"
    assert adapter.gelu_approx == gelu_approx
    assert adapter.d_model == 16
    assert adapter.d_mlp == 32

    input_ids = torch.randint(0, 32, (2, 8))
    errs = adapter.gate0_parity_check(
        input_ids,
        layers=[0, 1, 2],
        fold_pre_ln=fold_pre_ln,
        tol=1e-5,
    )
    assert errs["max_rel_err"] < 1e-5

    # Verify h_in is unit-RMS centered when fold_pre_ln=True
    io = adapter.capture_mlp_io_fp32(input_ids, layers=[2], fold_pre_ln=fold_pre_ln)
    if fold_pre_ln:
        h_in = io[2]["h_in"]
        assert torch.max(torch.abs(h_in.mean(dim=-1))).item() < 1e-5
        assert torch.max(torch.abs(h_in.pow(2).mean(dim=-1) - 1.0)).item() < 1e-3

    # Verify single-neuron weights + eval_activation_fp32 matches captured a
    w_n = adapter.extract_neuron_weights_fp32(layer=2, neuron=11, fold_pre_ln=fold_pre_ln)
    a_recomp = eval_activation_fp32(w_n, io[2]["h_in"].numpy(), gelu_approx=gelu_approx)
    a_true = io[2]["a"][..., 11].numpy()
    assert np.max(np.abs(a_recomp - a_true)) < 1e-5


def test_gate0_parity_fails_loudly_on_mismatch():
    torch.manual_seed(2)
    model = _MockGPTNeoXModel(gelu_approx="none").eval()
    adapter = MLPAdapter.from_model(model)
    # Force wrong GELU approximation and tight tolerance -> must raise AssertionError
    adapter.gelu_approx = "tanh"
    input_ids = torch.randint(0, 32, (2, 6))
    with pytest.raises(AssertionError, match="Gate-0 parity check FAILED"):
        adapter.gate0_parity_check(input_ids, layers=[0], tol=1e-6)


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_gate0_parity_rejects_nan_and_inf(bad_val: float):
    torch.manual_seed(22)
    model = _MockPreLNSwiGLUModel(model_type="qwen2", qkv_bias=True).eval()
    adapter = MLPAdapter.from_model(model)
    input_ids = torch.randint(0, 32, (2, 6))
    with torch.no_grad():
        model.model.layers[0].mlp.gate_proj.weight[0, 0] = bad_val
    with pytest.raises(AssertionError, match="Gate-0 parity check FAILED"):
        adapter.gate0_parity_check(input_ids, layers=[0], tol=1e-2)


@pytest.mark.parametrize("arch_kind", ["olmo3", "gpt_neox"])
@pytest.mark.parametrize("mode", ["zero", "mean"])
def test_ablate_marked_tokens_leaves_unmarked_positions_bit_exact(arch_kind: str, mode: str):
    torch.manual_seed(3)
    model = _MockOlmoModel("olmo3").eval() if arch_kind == "olmo3" else _MockGPTNeoXModel().eval()
    adapter = MLPAdapter.from_model(model)
    input_ids = torch.randint(0, 32, (2, 9))

    with torch.inference_mode():
        clean_logits = model(input_ids=input_ids).logits.float()

    # Capture clean activation at layer 1
    clean_io = adapter.capture_mlp_io_fp32(input_ids, layers=[1])
    clean_a = clean_io[1]["a"]

    # Ablate ONLY token position 5 (leaving positions 0..4 and 6..8 untouched in layer 1)
    marked_positions = [5]
    neurons = [2, 7]
    mean_vals = [0.25, -0.5] if mode == "mean" else None

    # Register a forward hook (runs after pre-hooks) to verify a itself is bit-exact on unmarked positions
    observed_a = []
    down_mod = adapter._down_proj_module(1)
    obs_handle = down_mod.register_forward_hook(lambda _m, inp, _out: observed_a.append(inp[0].detach().clone()))
    try:
        abl_logits = adapter.ablate_marked_tokens_fp32(
            input_ids=input_ids,
            layer=1,
            neuron_indices=neurons,
            token_positions=marked_positions,
            mode=mode,
            mean_vals=mean_vals,
        )
    finally:
        obs_handle.remove()

    assert len(observed_a) == 1
    a_after = observed_a[0].float()
    unmarked_pos = [p for p in range(9) if p != 5]
    unselected_neurons = [j for j in range(adapter.d_mlp) if j not in neurons]
    # Unmarked token positions are bit-exact across ALL neurons
    assert torch.equal(a_after[:, unmarked_pos, :], clean_a[:, unmarked_pos, :])
    # Marked token position is bit-exact on all unselected neurons
    assert torch.equal(a_after[:, 5, unselected_neurons], clean_a[:, 5, unselected_neurons])
    # Marked token position on selected neurons matches exact ablation target
    expected_val = torch.zeros(len(neurons)) if mode == "zero" else torch.tensor(mean_vals, dtype=torch.float32)
    assert torch.allclose(a_after[:, 5, neurons], expected_val.unsqueeze(0).expand(2, -1), atol=1e-6)

    assert abl_logits.dtype == torch.float32
    assert abl_logits.shape == clean_logits.shape
    # Causal positions strictly before t*=5 must be bit-exact identical
    assert torch.equal(abl_logits[:, :5, :], clean_logits[:, :5, :])
    # Marked position t*=5 must change
    assert not torch.equal(abl_logits[:, 5, :], clean_logits[:, 5, :])

    # Test explicit (batch_idx, seq_idx) pairs: ablate only (b=1, t=4)
    abl_pair = adapter.ablate_marked_tokens_fp32(
        input_ids=input_ids,
        layer=1,
        neuron_indices=neurons,
        token_positions=([1], [4]),
        mode=mode,
        mean_vals=mean_vals,
    )
    # Batch 0 is completely unmarked -> entire sequence bit-exact!
    assert torch.equal(abl_pair[0], clean_logits[0])
    # Batch 1 before t=4 is bit-exact, at t=4 changes
    assert torch.equal(abl_pair[1, :4], clean_logits[1, :4])
    assert not torch.equal(abl_pair[1, 4], clean_logits[1, 4])

    # Test boolean mask matching the exact same (b=1, t=4) coordinate -> bit-exact match with pairs
    mask = torch.zeros((2, 9), dtype=torch.bool)
    mask[1, 4] = True
    abl_mask = adapter.ablate_marked_tokens_fp32(
        input_ids=input_ids,
        layer=1,
        neuron_indices=neurons,
        token_positions=mask,
        mode=mode,
        mean_vals=mean_vals,
    )
    assert torch.equal(abl_mask, abl_pair)

    # Confirm clean model pass still works with no leaked hooks
    with torch.inference_mode():
        post_clean = model(input_ids=input_ids).logits.float()
    assert torch.equal(post_clean, clean_logits)
    assert clean_a.shape == (2, 9, adapter.d_mlp)


def test_make_random_rotation_basis_orthogonal_fp64():
    r1 = make_random_rotation_basis(32, seed=42)
    r2 = make_random_rotation_basis(32, seed=42)
    r3 = make_random_rotation_basis(32, seed=43)

    assert r1.dtype == np.float64
    assert r1.shape == (32, 32)
    assert np.array_equal(r1, r2)
    assert not np.allclose(r1, r3)

    eye = np.eye(32, dtype=np.float64)
    assert np.max(np.abs(r1.T @ r1 - eye)) < 1e-13
    assert np.max(np.abs(r1 @ r1.T - eye)) < 1e-13


# ---------------------------------------------------------------------------
# Pre-LN SwiGLU Mocks for Qwen2 (QKV biases + GQA), Llama (GQA), OLMo-1 & OLMoE
# ---------------------------------------------------------------------------
class _HFStyleRMSNorm(nn.Module):
    """Matches Qwen2RMSNorm / LlamaRMSNorm using `variance_epsilon` attribute."""

    def __init__(self, d: int, variance_epsilon: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.variance_epsilon = variance_epsilon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x.float() * inv_rms).to(x.dtype) * self.weight


class _GQACausalAttn(nn.Module):
    """Minimal GQA causal attention supporting optional QKV biases (Qwen2 vs Llama)."""

    def __init__(self, d_model: int, n_heads: int = 4, n_kv_heads: int = 2, qkv_bias: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)
        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
        return self.o_proj(out)


class _PreLNSwiGLULayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int, qkv_bias: bool = False):
        super().__init__()
        self.input_layernorm = _HFStyleRMSNorm(d_model, variance_epsilon=1e-6)
        self.self_attn = _GQACausalAttn(d_model, n_heads=4, n_kv_heads=2, qkv_bias=qkv_bias)
        self.post_attention_layernorm = _HFStyleRMSNorm(d_model, variance_epsilon=1e-6)
        # Non-trivial learned gamma to rigorously verify _pre_mlp_norm folding!
        with torch.no_grad():
            self.post_attention_layernorm.weight.uniform_(0.3, 2.5)
        self.mlp = _SwiGLUMLP(d_model, d_mlp)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.self_attn(self.input_layernorm(h))
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class _MockPreLNSwiGLUModel(nn.Module):
    def __init__(
        self,
        model_type: str,
        vocab_size: int = 32,
        d_model: int = 16,
        d_mlp: int = 24,
        n_layers: int = 3,
        qkv_bias: bool = False,
    ):
        super().__init__()
        self.config = SimpleNamespace(
            model_type=model_type,
            hidden_size=d_model,
            num_hidden_layers=n_layers,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList(
            [_PreLNSwiGLULayer(d_model, d_mlp, qkv_bias=qkv_bias) for _ in range(n_layers)]
        )
        self.model.norm = _HFStyleRMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(h)))


class _MockOLMoEModel(nn.Module):
    """Minimal MoE model mock verifying MLPAdapter fails loudly rather than misclassifying MoE."""

    def __init__(self, d_model: int = 16, n_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(model_type="olmoe", hidden_size=d_model, num_hidden_layers=n_layers)
        self.model = nn.Module()
        layers = []
        for _ in range(n_layers):
            lyr = nn.Module()
            lyr.mlp = nn.Module()
            lyr.mlp.gate = nn.Linear(d_model, 4, bias=False)
            lyr.mlp.experts = nn.ModuleList([_SwiGLUMLP(d_model, 8) for _ in range(4)])
            layers.append(lyr)
        self.model.layers = nn.ModuleList(layers)


@pytest.mark.parametrize("model_type,qkv_bias", [("qwen2", True), ("llama", False), ("olmo1", False)])
@pytest.mark.parametrize("fold_pre_ln", [True, False])
def test_qwen2_llama_olmo1_preln_adapter_and_pre_mlp_norm_folding(
    model_type: str,
    qkv_bias: bool,
    fold_pre_ln: bool,
):
    torch.manual_seed(10)
    model = _MockPreLNSwiGLUModel(model_type=model_type, qkv_bias=qkv_bias).eval()
    adapter = MLPAdapter.from_model(model)

    assert adapter.model_family == model_type
    assert adapter.arch == "swiglu"
    assert adapter.n_layers == 3
    assert adapter.d_model == 16
    assert adapter.d_mlp == 24
    # CRITICAL Gate 0 check (Claude P1 #6): _pre_mlp_norm MUST resolve post_attention_layernorm!
    for l in range(3):
        assert adapter._pre_mlp_norm(l) is model.model.layers[l].post_attention_layernorm
        assert adapter._post_mlp_norm(l) is None

    input_ids = torch.randint(0, 32, (2, 7))
    errs = adapter.gate0_parity_check(input_ids, layers=[0, 1, 2], fold_pre_ln=fold_pre_ln, tol=1e-5)
    assert errs["max_rel_err"] < 1e-5

    io = adapter.capture_mlp_io_fp32(input_ids, layers=[1], fold_pre_ln=fold_pre_ln)
    w_folded = adapter.extract_neuron_weights_fp32(layer=1, neuron=4, fold_pre_ln=True)
    w_unfolded = adapter.extract_neuron_weights_fp32(layer=1, neuron=4, fold_pre_ln=False)
    gamma = model.model.layers[1].post_attention_layernorm.weight.detach().numpy()
    # Non-trivial gamma proves folding actually occurred (not silently skipped!)
    assert not np.allclose(w_folded.w_g, w_unfolded.w_g)
    assert np.allclose(w_folded.w_g, w_unfolded.w_g * gamma, atol=1e-6)
    assert np.allclose(w_folded.w_u, w_unfolded.w_u * gamma, atol=1e-6)

    if fold_pre_ln:
        # Unit-RMS check on captured h_in before RMSNorm
        rms = torch.sqrt(io[1]["h_in"].pow(2).mean(dim=-1))
        assert torch.max(torch.abs(rms - 1.0)).item() < 1e-3

    w_n = w_folded if fold_pre_ln else w_unfolded
    a_recomp = eval_activation_fp32(w_n, io[1]["h_in"].numpy())
    a_true = io[1]["a"][..., 4].numpy()
    assert np.max(np.abs(a_recomp - a_true)) < 1e-5


@pytest.mark.skipif(not HAS_HF_QWEN_LLAMA, reason="transformers Qwen2/Llama classes unavailable")
@pytest.mark.parametrize("family", ["qwen2", "llama"])
def test_real_hf_tiny_qwen2_and_llama_adapter_and_folding(family: str):
    torch.manual_seed(17)
    if family == "qwen2":
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = Qwen2ForCausalLM(cfg).eval()
    else:
        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = LlamaForCausalLM(cfg).eval()

    # Give post_attention_layernorm non-unit weights so folding is genuinely exercised
    with torch.no_grad():
        for lyr in model.model.layers:
            lyr.post_attention_layernorm.weight.uniform_(0.4, 2.2)

    adapter = MLPAdapter.from_model(model)
    assert adapter.model_family == family
    assert adapter.arch == "swiglu"
    for l in range(2):
        assert adapter._pre_mlp_norm(l) is model.model.layers[l].post_attention_layernorm
        assert adapter._post_mlp_norm(l) is None

    input_ids = torch.randint(0, 64, (2, 8))
    errs_fold = adapter.gate0_parity_check(input_ids, layers=[0, 1], fold_pre_ln=True, tol=1e-5)
    errs_raw = adapter.gate0_parity_check(input_ids, layers=[0, 1], fold_pre_ln=False, tol=1e-5)
    assert errs_fold["max_rel_err"] < 1e-5
    assert errs_raw["max_rel_err"] < 1e-5


def test_olmoe_moe_rejected_loudly_by_dense_adapter():
    moe = _MockOLMoEModel()
    with pytest.raises(ValueError, match="Unable to auto-detect supported architecture"):
        MLPAdapter.from_model(moe)
