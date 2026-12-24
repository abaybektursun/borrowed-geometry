"""Unit tests for Exp 11A ("The Pure-Attention Crystal: Dense vs. MoE Factorization & Memory Boundary")."""
from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    OlmoeConfig,
    OlmoeForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, _ZeroMLP
from studies.borrowed_geometry.lib.exp11_attn_crystal import (
    benchmark_b1_latency,
    evaluate_symmetric_slice_wikitext_ppl,
    evaluate_zero_shot_mlp_ablation,
    strip_mlps_inplace,
)
from studies.borrowed_geometry.lib.tasks import AssociativeRecallTask
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


# ---------------------------------------------------------------------------
# Synthetic v4.x-style MoE decoder layer whose layer.mlp returns a 2-tuple
# ---------------------------------------------------------------------------

class _TupleReturningMoEMLP(nn.Module):
    def __init__(self, hidden_dim: int, inter_dim: int, num_experts: int = 4):
        super().__init__()
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)
        self.experts = nn.ModuleList([nn.Linear(hidden_dim, inter_dim, bias=False) for _ in range(num_experts)])
        self.down = nn.ModuleList([nn.Linear(inter_dim, hidden_dim, bias=False) for _ in range(num_experts)])

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        router_logits = self.gate(hidden_states)
        probs = F.softmax(router_logits, dim=-1)
        out = torch.zeros_like(hidden_states)
        for e, (up, dn) in enumerate(zip(self.experts, self.down)):
            out = out + probs[..., e : e + 1] * dn(F.silu(up(hidden_states)))
        return out, router_logits


class _SyntheticTupleMoELayer(nn.Module):
    def __init__(self, hidden_dim: int = 32, inter_dim: int = 64, num_experts: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = _TupleReturningMoEMLP(hidden_dim, inter_dim, num_experts=num_experts)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = self.norm1(hidden_states)
        q = self.self_attn.q_proj(h)
        k = self.self_attn.k_proj(h)
        v = self.self_attn.v_proj(h)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        hidden_states = hidden_states + self.self_attn.o_proj(attn_out)
        # Unpacks 2-tuple directly (v4.x MoE decoder layer style!)
        mlp_out, _router_logits = self.mlp(self.norm2(hidden_states))
        hidden_states = hidden_states + mlp_out
        return hidden_states


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_zero_mlp_dense_llama_and_selective_load(tmp_path):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = LlamaForCausalLM(cfg).eval()
    orig_mlp_params = sum(p.numel() for p in model.model.layers[1].mlp.parameters())
    assert orig_mlp_params > 0

    sl_intact = FrozenHFSlice.from_hf_model(model, start=1, end=2, compute_dtype=torch.float32)
    sl_zero = FrozenHFSlice.from_hf_model(
        model, start=1, end=2, compute_dtype=torch.float32, zero_mlp=True
    )

    # Caller's original model must NOT be mutated
    assert not isinstance(model.model.layers[1].mlp, _ZeroMLP)
    assert sum(p.numel() for p in model.model.layers[1].mlp.parameters()) == orig_mlp_params

    # Every layer in sl_zero has _ZeroMLP with 0 MLP parameters
    for lyr in sl_zero.layers:
        assert isinstance(lyr.mlp, _ZeroMLP)
        assert sum(p.numel() for p in lyr.mlp.parameters()) == 0

    intact_params = sum(p.numel() for p in sl_intact.parameters())
    zero_params = sum(p.numel() for p in sl_zero.parameters())
    assert intact_params - zero_params == 2 * orig_mlp_params

    # Forward + backward through frozen Attn-Only slice into fp32 input
    x = torch.randn(2, 10, 32, requires_grad=True)
    y = sl_zero(x)
    assert y.shape == (2, 10, 32) and y.dtype == torch.float32 and torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Selective load from safetensors with zero_mlp=True must skip MLP tensors and match bit-for-bit
    save_dir = tmp_path / "llama_tiny"
    model.save_pretrained(save_dir, safe_serialization=True)
    sl_sel = FrozenHFSlice.from_pretrained_selective(
        save_dir, start=1, end=2, compute_dtype=torch.float32, zero_mlp=True
    )
    assert sum(p.numel() for p in sl_sel.parameters()) == zero_params
    with torch.no_grad():
        x_det = torch.randn(2, 10, 32)
        assert torch.allclose(sl_zero(x_det), sl_sel(x_det), atol=1e-6)


def test_zero_mlp_gpt2_conv1d_zero_bias_leakage():
    torch.manual_seed(1)
    cfg = GPT2Config(
        vocab_size=64,
        n_embd=32,
        n_layer=3,
        n_head=4,
        n_inner=96,
        n_positions=64,
    )
    model = GPT2LMHeadModel(cfg).eval()
    # Inject huge non-zero c_proj.bias on every MLP to verify ZERO bias leakage!
    with torch.no_grad():
        for blk in model.transformer.h:
            blk.mlp.c_proj.bias.fill_(100.0)
            # Zero out attention output so any MLP bias leakage is immediately obvious
            blk.attn.c_proj.weight.zero_()
            blk.attn.c_proj.bias.zero_()

    sl_intact = FrozenHFSlice.from_hf_model(model, start=0, end=2, compute_dtype=torch.float32)
    sl_zero = FrozenHFSlice.from_hf_model(
        model, start=0, end=2, compute_dtype=torch.float32, zero_mlp=True
    )

    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        y_intact = sl_intact(x)
        y_zero = sl_zero(x)

    # Intact leaks +300 from c_proj.bias; _ZeroMLP must be an exact identity when attn=0!
    assert (y_intact - x).abs().max().item() > 100.0
    assert (y_zero - x).abs().max().item() < 1e-6

    # Physical parameter count: 0 MLP params remaining
    for blk in sl_zero.layers:
        assert isinstance(blk.mlp, _ZeroMLP)
        assert sum(p.numel() for p in blk.mlp.parameters()) == 0


def test_zero_mlp_moe_tensor_and_tuple_return(tmp_path):
    torch.manual_seed(2)
    # 1. Real transformers v5.x Qwen3MoE & OLMoE (tensor-return layer.mlp)
    moe_specs = [
        (
            Qwen3MoeForCausalLM,
            Qwen3MoeConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                moe_intermediate_size=16,
                num_hidden_layers=3,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_experts=4,
                num_experts_per_tok=2,
                decoder_sparse_step=1,
                max_position_embeddings=64,
            ),
        ),
        (
            OlmoeForCausalLM,
            OlmoeConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=16,
                num_hidden_layers=3,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_experts=4,
                num_experts_per_tok=2,
                max_position_embeddings=64,
            ),
        ),
    ]
    x = torch.randn(2, 8, 32)
    for mdl_cls, cfg in moe_specs:
        mdl = mdl_cls(cfg).eval()
        sl_intact = FrozenHFSlice.from_hf_model(mdl, start=0, end=2, compute_dtype=torch.float32)
        sl_zero = FrozenHFSlice.from_hf_model(
            mdl, start=0, end=2, compute_dtype=torch.float32, zero_mlp=True
        )
        assert sum(p.numel() for p in sl_zero.parameters()) < sum(p.numel() for p in sl_intact.parameters())
        for lyr in sl_zero.layers:
            assert isinstance(lyr.mlp, _ZeroMLP)
            assert lyr.mlp.return_tuple is False
            assert sum(p.numel() for p in lyr.mlp.parameters()) == 0
        with torch.no_grad():
            y = sl_zero(x)
        assert y.shape == (2, 8, 32) and torch.isfinite(y).all()

        # Selective safetensors load with zero_mlp=True skips MoE experts completely
        save_dir = tmp_path / f"{mdl_cls.__name__}_tiny"
        mdl.save_pretrained(save_dir, safe_serialization=True)
        sl_sel = FrozenHFSlice.from_pretrained_selective(
            save_dir, start=0, end=2, compute_dtype=torch.float32, zero_mlp=True
        )
        with torch.no_grad():
            assert torch.allclose(sl_zero(x), sl_sel(x), atol=1e-6)

    # 2. Synthetic v4.x tuple-return MoE layer: mlp_out, router_logits = self.mlp(h)
    tuple_layers = nn.ModuleList([_SyntheticTupleMoELayer(32, 64, 4) for _ in range(2)])
    sl_tuple_intact = FrozenHFSlice(
        layers=copy.deepcopy(tuple_layers),
        rotary_emb=None,
        hidden_dim=32,
        layer_indices=[0, 1],
        layer_types=[None, None],
        compute_dtype=torch.float32,
        zero_mlp=False,
    )
    sl_tuple_zero = FrozenHFSlice(
        layers=copy.deepcopy(tuple_layers),
        rotary_emb=None,
        hidden_dim=32,
        layer_indices=[0, 1],
        layer_types=[None, None],
        compute_dtype=torch.float32,
        zero_mlp=True,
    )
    for lyr in sl_tuple_zero.layers:
        assert isinstance(lyr.mlp, _ZeroMLP)
        assert lyr.mlp.return_tuple is True
        assert sum(p.numel() for p in lyr.mlp.parameters()) == 0
    assert sum(p.numel() for p in sl_tuple_zero.parameters()) < sum(
        p.numel() for p in sl_tuple_intact.parameters()
    )
    with torch.no_grad():
        y_t = sl_tuple_zero(x)
    assert y_t.shape == (2, 8, 32) and torch.isfinite(y_t).all()


def test_row_shuffle_attn_only_and_strip_mlps_inplace():
    torch.manual_seed(3)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(cfg).eval()
    sl_attn = FrozenHFSlice.from_hf_model(
        model, start=0, end=2, compute_dtype=torch.float32, zero_mlp=True
    )
    sl_attn_shuf = FrozenHFSlice.from_hf_model(
        model, start=0, end=2, compute_dtype=torch.float32, mode="row_shuffle", shuffle_seed=19, zero_mlp=True
    )

    # Attention projections must be genuinely permuted (different tensor, identical Frobenius norm)
    for i in range(3):
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            w0 = getattr(sl_attn.layers[i].self_attn, pname).weight
            w1 = getattr(sl_attn_shuf.layers[i].self_attn, pname).weight
            assert not torch.equal(w0, w1)
            assert abs(w0.norm().item() - w1.norm().item()) < 1e-5
        assert isinstance(sl_attn_shuf.layers[i].mlp, _ZeroMLP)

    # strip_mlps_inplace on an intact slice must match zero_mlp=True parameter counts & outputs
    sl_intact = FrozenHFSlice.from_hf_model(model, start=0, end=2, compute_dtype=torch.float32)
    before = sum(p.numel() for p in sl_intact.parameters())
    stats = strip_mlps_inplace(sl_intact)
    after = sum(p.numel() for p in sl_intact.parameters())
    assert stats["removed_params"] == before - after
    assert stats["remaining_params"] == after
    assert stats["compression_ratio"] == pytest.approx(before / after)
    assert stats["removed_params"] > 0 and stats["compression_ratio"] > 2.0
    assert sl_intact.zero_mlp is True

    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        assert torch.allclose(sl_intact(x), sl_attn(x), atol=1e-6)


def test_evaluate_zero_shot_mlp_ablation_and_benchmark_b1_latency():
    torch.manual_seed(4)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    hf_model = LlamaForCausalLM(cfg).eval()
    sl_intact = FrozenHFSlice.from_hf_model(hf_model, start=0, end=1, compute_dtype=torch.float32)
    task = AssociativeRecallTask(num_bits=4, unique_keys=True)
    ltm = LinearTransferModel(sl_intact, input_dim=task.input_dim, output_dim=task.output_dim, init_seed=7)

    # Zero-shot ablation must NOT mutate ltm or retrain (W_in, W_out)
    w_in_before = ltm.input_enc.weight.detach().clone()
    w_out_before = ltm.decoder.weight.detach().clone()
    orig_mlp_0 = ltm.backbone.layers[0].mlp

    res = evaluate_zero_shot_mlp_ablation(
        ltm,
        eval_task=task,
        lengths=(4, 6),
        n_eval_episodes=16,
        device="cpu",
        eval_batch_size=8,
    )
    assert set(res["intact"].keys()) == {"4", "6"}
    assert set(res["zero_shot_mlp_ablated"].keys()) == {"4", "6"}
    assert set(res["delta"].keys()) == {"4", "6"}
    assert torch.equal(ltm.input_enc.weight, w_in_before)
    assert torch.equal(ltm.decoder.weight, w_out_before)
    assert ltm.backbone.layers[0].mlp is orig_mlp_0

    # Benchmark B=1 latency & serialized state_dict MB on both intact and stripped
    bench_intact = benchmark_b1_latency(ltm, seq_len=16, device="cpu", n_warmup=2, n_iters=5)
    assert bench_intact["latency_ms_mean"] > 0.0
    assert bench_intact["throughput_hz"] > 0.0
    assert bench_intact["state_dict_mb"] > 0.0

    strip_mlps_inplace(ltm.backbone)
    bench_attn = benchmark_b1_latency(ltm, seq_len=16, device="cpu", n_warmup=2, n_iters=5)
    assert bench_attn["state_dict_mb"] < bench_intact["state_dict_mb"]
    assert bench_attn["param_count"] < bench_intact["param_count"]

    # Also test benchmark_b1_latency directly on FrozenHFSlice
    bench_slice = benchmark_b1_latency(ltm.backbone, seq_len=16, device="cpu", n_warmup=2, n_iters=5)
    assert bench_slice["input_dim"] == 32 and bench_slice["latency_ms_mean"] > 0.0


def test_evaluate_symmetric_slice_wikitext_ppl(tmp_path):
    torch.manual_seed(5)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(cfg).eval()
    save_dir = tmp_path / "llama_ppl_tiny"
    model.save_pretrained(save_dir, safe_serialization=True)

    token_seqs = [torch.randint(0, 64, (20,), dtype=torch.long) for _ in range(3)]
    ppl_res = evaluate_symmetric_slice_wikitext_ppl(
        model_id_or_dir=save_dir,
        start_layer=1,
        end_layer=3,
        texts=token_seqs,
        device="cpu",
        dtype=torch.float32,
        max_tokens=48,
        max_seq_len=32,
    )
    assert ppl_res["ablated_layer_indices"] == [1, 2]
    assert ppl_res["num_layers_total"] == 4
    assert ppl_res["num_eval_tokens"] == 48
    assert ppl_res["removed_mlp_params"] > 0
    assert ppl_res["intact_ppl"] > 1.0 and ppl_res["ablated_ppl"] > 1.0
    assert ppl_res["intact_nll"] != ppl_res["ablated_nll"]
