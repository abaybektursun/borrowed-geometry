"""Unit tests for Exp 10A ("The Algorithmic Crystal") library & MoE backbone patches."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    RMSNorm,
    _SafetensorsCheckpoint,
    _load_single_layer,
)
from studies.borrowed_geometry.lib.exp10_crystal import (
    CachedRoutingContext,
    apply_moe_carving,
    capture_moe_layer_io,
    get_moe_adapter,
    jaccard_overlap,
    score_moe_neurons,
)


# ---------------------------------------------------------------------------
# Tiny synthetic pure-PyTorch MoE layers (both unfused v4.x and fused v5.x)
# ---------------------------------------------------------------------------

class _TinyAttention(nn.Module):
    def __init__(self, hidden_dim: int, n_heads: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.is_causal = True
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        B, T, H = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, H)
        return self.o_proj(out)


class _TinyExpertMLP(nn.Module):
    def __init__(self, hidden_dim: int, intermediate_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)
        self.act_fn = F.silu

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyUnfusedSparseMoeBlock(nn.Module):
    """v4.x style MoE block with nn.Linear gate and nn.ModuleList experts."""

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_experts: int,
        top_k: int = 2,
        norm_topk_prob: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [_TinyExpertMLP(hidden_dim, intermediate_dim) for _ in range(num_experts)]
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        B, T, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)
        router_logits = self.gate(x)
        probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        routing_weights, selected_experts = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(x.dtype)

        final = torch.zeros_like(x)
        for e in range(self.num_experts):
            tok_idx, k_pos = torch.where(selected_experts == e)
            if tok_idx.numel() == 0:
                continue
            y_e = self.experts[e](x[tok_idx]) * routing_weights[tok_idx, k_pos].unsqueeze(-1)
            final.index_add_(0, tok_idx, y_e.to(final.dtype))
        return final.reshape(B, T, H)


class _TinyTopKRouter(nn.Module):
    """Exact mirror of transformers v5.x Qwen3MoeTopKRouter / OlmoeTopKRouter."""

    def __init__(self, hidden_dim: int, num_experts: int, top_k: int = 2, norm_topk_prob: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_dim))

    def forward(self, hidden_states: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(x, self.weight)
        probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_vals, top_idx = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True)
        return router_logits, top_vals.to(router_logits.dtype), top_idx


class _TinyFusedExperts(nn.Module):
    """Exact mirror of transformers v5.x Qwen3MoeExperts / OlmoeExperts."""

    def __init__(self, hidden_dim: int, intermediate_dim: int, num_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * intermediate_dim, hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden_dim, intermediate_dim))
        self.act_fn = F.silu

    def forward(self, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor) -> Tensor:
        final = torch.zeros_like(hidden_states)
        for e in range(self.num_experts):
            tok_idx, k_pos = torch.where(top_k_index == e)
            if tok_idx.numel() == 0:
                continue
            gate, up = F.linear(hidden_states[tok_idx], self.gate_up_proj[e]).chunk(2, dim=-1)
            h_e = self.act_fn(gate) * up
            y_e = F.linear(h_e, self.down_proj[e]) * top_k_weights[tok_idx, k_pos].unsqueeze(-1)
            final.index_add_(0, tok_idx, y_e.to(final.dtype))
        return final


class _TinyFusedSparseMoeBlock(nn.Module):
    """v5.x style MoE block with TopKRouter and 3D fused Parameter experts."""

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_experts: int,
        top_k: int = 2,
        norm_topk_prob: bool = True,
    ):
        super().__init__()
        self.gate = _TinyTopKRouter(hidden_dim, num_experts, top_k=top_k, norm_topk_prob=norm_topk_prob)
        self.experts = _TinyFusedExperts(hidden_dim, intermediate_dim, num_experts)

    def forward(self, hidden_states: Tensor) -> Tensor:
        B, T, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)
        _, routing_weights, selected_experts = self.gate(x)
        return self.experts(x, selected_experts, routing_weights).reshape(B, T, H)


class _TinyMoEDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_experts: int,
        top_k: int = 2,
        fused: bool = False,
    ):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_dim)
        self.self_attn = _TinyAttention(hidden_dim)
        self.post_attention_layernorm = RMSNorm(hidden_dim)
        if fused:
            self.mlp = _TinyFusedSparseMoeBlock(hidden_dim, intermediate_dim, num_experts, top_k=top_k)
        else:
            self.mlp = _TinyUnfusedSparseMoeBlock(hidden_dim, intermediate_dim, num_experts, top_k=top_k)

    def forward(self, hidden_states: Tensor, **kwargs) -> Tensor:
        hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


def _make_paired_slices(
    hidden_dim: int = 16,
    intermediate_dim: int = 12,
    num_experts: int = 4,
    num_layers: int = 2,
    top_k: int = 2,
    seed: int = 123,
) -> tuple[FrozenHFSlice, FrozenHFSlice]:
    """Construct an unfused slice and a weight-identical fused 3D slice."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    unfused_layers = nn.ModuleList()
    fused_layers = nn.ModuleList()

    for _ in range(num_layers):
        lu = _TinyMoEDecoderLayer(hidden_dim, intermediate_dim, num_experts, top_k=top_k, fused=False)
        lf = _TinyMoEDecoderLayer(hidden_dim, intermediate_dim, num_experts, top_k=top_k, fused=True)
        with torch.no_grad():
            for p in lu.parameters():
                if p.ndim >= 2:
                    p.copy_(torch.randn(p.shape, generator=gen) * 0.2)
                else:
                    p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=gen))
            # Copy identical weights into fused layer
            lf.input_layernorm.weight.copy_(lu.input_layernorm.weight)
            lf.post_attention_layernorm.weight.copy_(lu.post_attention_layernorm.weight)
            lf.self_attn.load_state_dict(lu.self_attn.state_dict())
            lf.mlp.gate.weight.copy_(lu.mlp.gate.weight)
            lf.mlp.experts.gate_up_proj.copy_(
                torch.stack(
                    [
                        torch.cat([e.gate_proj.weight, e.up_proj.weight], dim=0)
                        for e in lu.mlp.experts
                    ],
                    dim=0,
                )
            )
            lf.mlp.experts.down_proj.copy_(
                torch.stack([e.down_proj.weight for e in lu.mlp.experts], dim=0)
            )
        unfused_layers.append(lu)
        fused_layers.append(lf)

    common_kw = dict(
        rotary_emb=None,
        hidden_dim=hidden_dim,
        layer_indices=list(range(num_layers)),
        layer_types=[None] * num_layers,
        compute_dtype=torch.float32,
        mode="pretrained",
    )
    return FrozenHFSlice(layers=unfused_layers, **common_kw), FrozenHFSlice(layers=fused_layers, **common_kw)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_fused_vs_unfused_scoring_and_masking_parity():
    """Fused 3D and unfused ModuleList variants must produce identical scores & carved outputs."""
    unfused_slice, fused_slice = _make_paired_slices(seed=11)
    gen = torch.Generator().manual_seed(99)
    fit_batches = [torch.randn(2, 12, 16, generator=gen) for _ in range(3)]
    val_batches = [torch.randn(2, 12, 16, generator=gen) for _ in range(2)]
    x_test = torch.randn(2, 10, 16, generator=gen)

    # Intact forward parity
    assert torch.allclose(unfused_slice(x_test), fused_slice(x_test), atol=1e-5)

    io_fit_u = capture_moe_layer_io(unfused_slice, fit_batches)
    io_fit_f = capture_moe_layer_io(fused_slice, fit_batches)
    io_val_u = capture_moe_layer_io(unfused_slice, val_batches)
    io_val_f = capture_moe_layer_io(fused_slice, val_batches)

    scores_u = score_moe_neurons(unfused_slice, io_fit_u)
    scores_f = score_moe_neurons(fused_slice, io_fit_f)

    for idx in (0, 1):
        assert torch.allclose(scores_u[idx].scores_pull, scores_f[idx].scores_pull, atol=1e-5, rtol=1e-5)
        assert torch.allclose(scores_u[idx].scores_l2, scores_f[idx].scores_l2, atol=1e-5, rtol=1e-5)
        assert torch.allclose(scores_u[idx].scores_top_norm, scores_f[idx].scores_top_norm, atol=1e-5, rtol=1e-5)
        assert abs(scores_u[idx].gram_trace - 16.0) < 1e-6
        assert abs(scores_f[idx].gram_trace - 16.0) < 1e-6

    for mode in ("core_raw", "core_chol", "complement", "random_raw", "random_chol", "top_norm", "attn_only"):
        res_u = apply_moe_carving(
            unfused_slice, mode=mode, keep_frac=0.25, scores=scores_u, io_fit=io_fit_u, io_val=io_val_u, seed=7
        )
        res_f = apply_moe_carving(
            fused_slice, mode=mode, keep_frac=0.25, scores=scores_f, io_fit=io_fit_f, io_val=io_val_f, seed=7
        )
        for idx in (0, 1):
            assert torch.equal(res_u.masks[idx], res_f.masks[idx]), f"Mask mismatch in mode={mode}"
        y_u = res_u.slice_model(x_test)
        y_f = res_f.slice_model(x_test)
        assert torch.allclose(y_u, y_f, atol=1e-5), f"Forward mismatch in mode={mode}: {(y_u - y_f).abs().max()}"


@pytest.mark.parametrize("fused", [False, True])
def test_attn_only_zeroes_routed_moe_and_preserves_attention(fused: bool):
    """attn_only zeroes routed MoE output while preserving Attention + RMSNorm identically."""
    u_slice, f_slice = _make_paired_slices(seed=21)
    base_slice = f_slice if fused else u_slice
    orig_snapshot = copy.deepcopy(base_slice.state_dict())

    res = apply_moe_carving(base_slice, mode="attn_only", clone=True)
    attn_slice = res.slice_model

    # Caller's original slice must not be mutated
    for k, v in orig_snapshot.items():
        assert torch.equal(base_slice.state_dict()[k], v)

    gen = torch.Generator().manual_seed(55)
    x = torch.randn(2, 8, 16, generator=gen)
    y_attn_only = attn_slice(x)

    # Manually compute pure Attention + RMSNorm residual path (zero MLP)
    h = x.clone()
    for layer in base_slice.layers:
        h = h + layer.self_attn(layer.input_layernorm(h))

    assert torch.allclose(y_attn_only, h, atol=1e-6)
    # Confirm intact output differs from attn_only (MoE actually contributes when intact)
    assert (base_slice(x) - y_attn_only).abs().max().item() > 1e-3


@pytest.mark.parametrize("fused", [False, True])
def test_core_chol_exact_low_rank_and_val_improvement(fused: bool):
    """core_chol achieves rel_chol < 1e-5 on exact low-rank synthetic data and beats core_raw on D_val."""
    hidden_dim = 12
    intermediate_dim = 16
    num_experts = 4
    rank = 4  # exact 25% of neurons span the entire expert output!

    u_slice, f_slice = _make_paired_slices(
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_experts=num_experts,
        num_layers=1,
        top_k=2,
        seed=33,
    )
    slc = f_slice if fused else u_slice

    # Construct exact low-rank expert structure:
    # Neurons 0..rank-1 have large down_proj weights (so they are selected as top-25% core),
    # while neurons rank..intermediate_dim-1 have identical gate/up rows as linear combinations
    # of neurons 0..rank-1 (exact low-rank span in activation space) with non-zero down_proj
    # so core_raw drops a real contribution that core_chol can recover to < 1e-5!
    gen = torch.Generator().manual_seed(77)
    adapter = get_moe_adapter(slc.layers[0])
    with torch.no_grad():
        for e in range(num_experts):
            # Make gate and up for neurons [rank:] exact copies of neurons [:rank] (cycled),
            # so h[:, rank + j] == h[:, j % rank] identically for every input x!
            w_g = adapter.get_gate_weight(e).clone()
            w_u = adapter.get_up_weight(e).clone()
            w_d = adapter.get_down_weight(e).clone()
            for j in range(rank, intermediate_dim):
                src = j % rank
                w_g[j] = w_g[src]
                w_u[j] = w_u[src]
            # Make first `rank` columns strongly larger so global top-25% selects exactly 0..rank-1
            # in every expert, while dropped columns still carry a clear non-zero residual.
            w_d[:, :rank] = F.normalize(torch.randn((hidden_dim, rank), generator=gen), dim=0) * 5.0
            w_d[:, rank:] = F.normalize(
                torch.randn((hidden_dim, intermediate_dim - rank), generator=gen), dim=0
            ) * 0.4

            if adapter.is_fused:
                adapter.experts.gate_up_proj.data[e] = torch.cat([w_g, w_u], dim=0)
                adapter.experts.down_proj.data[e] = w_d
            else:
                adapter.experts[e].gate_proj.weight.data.copy_(w_g)
                adapter.experts[e].up_proj.weight.data.copy_(w_u)
                adapter.experts[e].down_proj.weight.data.copy_(w_d)

    fit_batches = [torch.randn(4, 16, hidden_dim, generator=gen) for _ in range(6)]
    val_batches = [torch.randn(4, 16, hidden_dim, generator=gen) for _ in range(3)]

    io_fit = capture_moe_layer_io(slc, fit_batches)
    io_val = capture_moe_layer_io(slc, val_batches)
    scores = score_moe_neurons(slc, io_fit)

    res_raw = apply_moe_carving(slc, mode="core_raw", keep_frac=0.25, scores=scores)
    res_chol = apply_moe_carving(
        slc, mode="core_chol", keep_frac=0.25, scores=scores, io_fit=io_fit, io_val=io_val
    )

    stats = res_chol.layer_stats[0]
    assert stats["rel_chol"] < 1e-5, f"Expected rel_chol < 1e-5, got {stats['rel_chol']}"
    assert stats["rel_raw"] > 1e-2, f"Expected non-trivial rel_raw, got {stats['rel_raw']}"
    assert stats["rel_chol"] < stats["rel_raw"]
    assert stats["chol_solve_res"] < 1e-10

    # Also verify live forward output on D_val matches intact much closer than core_raw
    x_val = val_batches[0]
    y_intact = slc(x_val)
    err_raw = (res_raw.slice_model(x_val) - y_intact).norm().item()
    err_chol = (res_chol.slice_model(x_val) - y_intact).norm().item()
    assert err_chol < err_raw * 1e-3


def test_complement_and_core_raw_exact_disjoint_partition():
    """complement and core_raw masks must be exact disjoint partitions summing to 100%."""
    _, fused_slice = _make_paired_slices(seed=41)
    gen = torch.Generator().manual_seed(42)
    batches = [torch.randn(2, 10, 16, generator=gen) for _ in range(2)]
    io = capture_moe_layer_io(fused_slice, batches)
    scores = score_moe_neurons(fused_slice, io)

    res_core = apply_moe_carving(fused_slice, mode="core_raw", keep_frac=0.25, scores=scores)
    res_comp = apply_moe_carving(fused_slice, mode="complement", keep_frac=0.25, scores=scores)

    assert jaccard_overlap(res_core.masks, res_comp.masks) == 0.0
    assert jaccard_overlap(res_core.masks, res_core.masks) == 1.0

    for idx in res_core.masks:
        m_core = res_core.masks[idx]
        m_comp = res_comp.masks[idx]
        assert not (m_core & m_comp).any()
        assert (m_core | m_comp).all()
        assert int(m_core.sum().item()) + int(m_comp.sum().item()) == m_core.numel()


@pytest.mark.parametrize("fused", [False, True])
def test_cached_routing_context_replays_intact_decisions_under_perturbation(fused: bool):
    """CachedRoutingContext replays intact router decisions identically even when MoE/router weights change."""
    u_slice, f_slice = _make_paired_slices(num_layers=2, seed=51)
    intact = f_slice if fused else u_slice
    gen = torch.Generator().manual_seed(52)
    x = torch.randn(2, 10, 16, generator=gen)

    # Perturb layer 0 heavily (complement + corrupted layer 1 router weights!) so live routing at layer 1
    # would definitely drift without CachedRoutingContext.
    perturbed = copy.deepcopy(intact)
    with torch.no_grad():
        get_moe_adapter(perturbed.layers[0]).zero_routed_experts()
        gate1 = get_moe_adapter(perturbed.layers[1]).gate
        gate1.weight.data.mul_(-3.0)

    # Confirm live routing at layer 1 actually differs without replay
    ctx_intact = CachedRoutingContext()
    with ctx_intact.record(intact):
        _ = intact(x)

    ctx_live_perturbed = CachedRoutingContext()
    with ctx_live_perturbed.record(perturbed):
        _ = perturbed(x)

    intact_idx_l1, intact_w_l1 = ctx_intact.cached_routing[1]
    pert_idx_l1, _ = ctx_live_perturbed.cached_routing[1]
    assert not torch.equal(intact_idx_l1, pert_idx_l1), "Perturbed layer 1 routing should drift without replay"

    # Now replay intact routing onto perturbed slice and verify exact routing seen by layer 1 experts!
    observed: dict[int, tuple[Tensor, Tensor]] = {}
    adapter1 = get_moe_adapter(perturbed.layers[1])

    if fused:
        def _exp_pre_hook(_mod, args):
            # args = (hidden_states, top_k_index, top_k_weights)
            observed[1] = (args[1].detach().long().cpu(), args[2].detach().float().cpu())

        h = adapter1.experts.register_forward_pre_hook(_exp_pre_hook)
    else:
        def _gate_check_hook(_mod, _args, out):
            probs = F.softmax(out, dim=-1, dtype=torch.float32)
            w, idx = torch.topk(probs, adapter1.top_k, dim=-1)
            if adapter1.norm_topk_prob:
                w = w / w.sum(dim=-1, keepdim=True)
            observed[1] = (idx.detach().long().cpu(), w.detach().float().cpu())

        h = None

    try:
        with ctx_intact.replay(perturbed):
            if not fused:
                # Register after replay hook so we observe the replayed gate output!
                h = adapter1.gate.register_forward_hook(_gate_check_hook)
            _ = perturbed(x)
    finally:
        if h is not None:
            h.remove()

    obs_idx_l1, obs_w_l1 = observed[1]
    assert torch.equal(obs_idx_l1, intact_idx_l1)
    assert torch.allclose(obs_w_l1, intact_w_l1, atol=1e-6)


def test_row_shuffle_permutes_3d_fused_expert_parameters():
    """FrozenHFSlice._apply_row_shuffle must genuinely permute 3D fused gate_up_proj and down_proj."""
    _, fused_slice = _make_paired_slices(hidden_dim=16, intermediate_dim=12, num_experts=4, num_layers=2, seed=61)
    orig_gu = fused_slice.layers[0].mlp.experts.gate_up_proj.detach().clone()
    orig_dn = fused_slice.layers[0].mlp.experts.down_proj.detach().clone()

    shuffled = FrozenHFSlice(
        layers=copy.deepcopy(fused_slice.layers),
        rotary_emb=None,
        hidden_dim=16,
        layer_indices=[0, 1],
        layer_types=[None, None],
        compute_dtype=torch.float32,
        mode="row_shuffle",
        shuffle_seed=17,
    )
    new_gu = shuffled.layers[0].mlp.experts.gate_up_proj.detach()
    new_dn = shuffled.layers[0].mlp.experts.down_proj.detach()

    # Must actually change (not silently skipped)
    assert not torch.equal(orig_gu, new_gu)
    assert not torch.equal(orig_dn, new_dn)

    # Exact per-expert Frobenius norms & row multisets preserved
    for e in range(4):
        assert torch.allclose(orig_gu[e].norm(), new_gu[e].norm(), atol=1e-6)
        assert torch.allclose(orig_dn[e].norm(), new_dn[e].norm(), atol=1e-6)
        assert torch.allclose(orig_gu[e].sort(dim=0).values, new_gu[e].sort(dim=0).values, atol=1e-6)
        assert torch.allclose(orig_dn[e].sort(dim=0).values, new_dn[e].sort(dim=0).values, atol=1e-6)


def test_load_single_layer_fuses_unfused_safetensors_into_3d_v5_layer(tmp_path: Path):
    """_load_single_layer must fuse unfused mlp.experts.{e}.{gate,up,down}_proj.weight into 3D v5 params."""
    from safetensors.torch import save_file

    class _Cfg:
        hidden_size = 8
        intermediate_size = 6
        num_experts = 3
        top_k = 2

    class _FusedMetaLayer(_TinyMoEDecoderLayer):
        def __init__(self, cfg: _Cfg, layer_idx: int = 0):
            super().__init__(
                hidden_dim=cfg.hidden_size,
                intermediate_dim=cfg.intermediate_size,
                num_experts=cfg.num_experts,
                top_k=cfg.top_k,
                fused=True,
            )

    # Build an unfused layer and save its weights as safetensors under model.layers.0.*
    src_unfused = _TinyMoEDecoderLayer(8, 6, 3, top_k=2, fused=False)
    gen = torch.Generator().manual_seed(88)
    with torch.no_grad():
        for p in src_unfused.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.25)

    sd = {f"model.layers.0.{k}": v.detach().cpu() for k, v in src_unfused.state_dict().items()}
    save_file(sd, str(tmp_path / "model.safetensors"))

    with _SafetensorsCheckpoint(tmp_path) as ckpt:
        loaded = _load_single_layer(ckpt, _Cfg(), _FusedMetaLayer, layer_idx=0, compute_dtype=torch.float32)

    # Verify exact numerical equality between fused loaded layer and source unfused layer
    x = torch.randn(2, 5, 8, generator=gen)
    assert torch.allclose(loaded(x), src_unfused(x), atol=1e-6)
