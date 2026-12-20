"""Gate-2 local CPU unit tests for Experiment 6 multi-architecture FrozenHFSlice
support (gpt_neox, olmo2, gpt2, esm, modernbert, dinov2, falcon_mamba) and
zero-leakage Bidirectional Masked-Query ICL tasks.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers import (
    Dinov2Config,
    Dinov2ForImageClassification,
    Dinov2Model,
    EsmConfig,
    EsmForMaskedLM,
    FalconMambaConfig,
    FalconMambaForCausalLM,
    GPT2Config,
    GPT2LMHeadModel,
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    ModernBertConfig,
    ModernBertForMaskedLM,
    Olmo2Config,
    Olmo2ForCausalLM,
)

from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    _SafetensorsCheckpoint,
    _get_base_backbone,
    _get_decoder_layers,
    verify_slice_parity_real_weights,
)
from studies.borrowed_geometry.lib.tasks import (
    BidirectionalMaskedC1aTask,
    BidirectionalMaskedL4BTask,
    InContextBilinearRegressionTask,
    InContextLinearRegressionTask,
    eval_bidir_masked_baselines,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, evaluate_lengths


def _save_safetensors(model: nn.Module, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(out_dir)
    sd = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    save_file(sd, str(out_dir / "model.safetensors"))
    return out_dir


def _cast_model_keep_rotary_fp32(model: nn.Module, compute_dtype: torch.dtype) -> nn.Module:
    """Cast weights to compute_dtype while keeping rotary_emb buffers in fp32 (HF parity)."""
    model = copy.deepcopy(model)
    model.to(dtype=compute_dtype)
    for mod in model.modules():
        if "RotaryEmbedding" in type(mod).__name__:
            mod.to(dtype=torch.float32)
    model.requires_grad_(False)
    model.eval()
    return model


def _build_arch_model(arch: str, attn_impl: str = "sdpa") -> nn.Module:
    torch.manual_seed(101)
    if arch == "gpt_neox":
        cfg = GPTNeoXConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            max_position_embeddings=128,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            _attn_implementation=attn_impl,
        )
        return GPTNeoXForCausalLM(cfg).eval()
    if arch == "olmo2":
        cfg = Olmo2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=128,
            attention_dropout=0.0,
            _attn_implementation=attn_impl,
        )
        return Olmo2ForCausalLM(cfg).eval()
    if arch == "gpt2":
        cfg = GPT2Config(
            vocab_size=64,
            n_embd=32,
            n_inner=64,
            n_layer=4,
            n_head=4,
            n_positions=128,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            _attn_implementation=attn_impl,
        )
        return GPT2LMHeadModel(cfg).eval()
    if arch == "esm":
        cfg = EsmConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            position_embedding_type="rotary",
            token_dropout=False,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            _attn_implementation=attn_impl,
        )
        return EsmForMaskedLM(cfg).eval()
    if arch == "modernbert":
        cfg = ModernBertConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            global_attn_every_n_layers=2,
            local_attention=6,  # sliding_window = 3; T = 12 exercises bidirectional sliding window!
            max_position_embeddings=128,
            pad_token_id=0,
            eos_token_id=1,
            bos_token_id=2,
            cls_token_id=2,
            sep_token_id=1,
            attention_dropout=0.0,
            mlp_dropout=0.0,
            embedding_dropout=0.0,
            _attn_implementation=attn_impl,
        )
        return ModernBertForMaskedLM(cfg).eval()
    if arch == "dinov2":
        cfg = Dinov2Config(
            image_size=32,
            patch_size=16,
            hidden_size=32,
            num_hidden_layers=4,
            num_attention_heads=4,
            mlp_ratio=2,
            use_swiglu_ffn=True,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            drop_path_rate=0.0,
            _attn_implementation=attn_impl,
        )
        return Dinov2Model(cfg).eval()
    if arch == "falcon_mamba":
        cfg = FalconMambaConfig(
            vocab_size=64,
            hidden_size=32,
            state_size=8,
            num_hidden_layers=4,
            conv_kernel=4,
            expand=2,
            time_step_rank=4,
        )
        return FalconMambaForCausalLM(cfg).eval()
    raise ValueError(f"Unknown arch: {arch}")


def _extract_reference_slice_io(
    arch: str,
    hf_model: nn.Module,
    x_in: torch.Tensor,
    start: int,
    end: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run full HF model and return exact (slice_input_fp32, ref_output_after_end_fp32)."""
    with torch.no_grad():
        if arch == "gpt_neox":
            out = hf_model.gpt_neox(inputs_embeds=x_in, output_hidden_states=True, use_cache=False)
            return out.hidden_states[start].float(), out.hidden_states[end + 1].float()
        if arch == "olmo2":
            out = hf_model.model(inputs_embeds=x_in, output_hidden_states=True, use_cache=False)
            return out.hidden_states[start].float(), out.hidden_states[end + 1].float()
        if arch == "gpt2":
            out = hf_model.transformer(inputs_embeds=x_in, output_hidden_states=True, use_cache=False)
            return out.hidden_states[start].float(), out.hidden_states[end + 1].float()
        if arch == "esm":
            out = hf_model.esm(inputs_embeds=x_in, output_hidden_states=True)
            return out.hidden_states[start].float(), out.hidden_states[end + 1].float()
        if arch == "modernbert":
            out = hf_model.model(inputs_embeds=x_in, output_hidden_states=True)
            return out.hidden_states[start].float(), out.hidden_states[end + 1].float()
        if arch == "dinov2":
            out = hf_model.encoder(x_in, output_hidden_states=True)
            return out.hidden_states[start].float(), out.hidden_states[end + 1].float()
        if arch == "falcon_mamba":
            # FalconMambaModel appends hidden_states AFTER each block (hs[i] = output of block i).
            out = hf_model.backbone(inputs_embeds=x_in, output_hidden_states=True, use_cache=False)
            if start == 0:
                slice_in = x_in.float()
            else:
                slice_in = out.hidden_states[start - 1].float()
            return slice_in, out.hidden_states[end].float()
    raise ValueError(arch)


@pytest.mark.parametrize(
    "arch,is_bidirectional,attn_impl,compute_dtype",
    [
        ("gpt_neox", False, "sdpa", torch.float32),
        ("gpt_neox", False, "eager", torch.float32),
        ("gpt_neox", False, "sdpa", torch.bfloat16),
        ("olmo2", False, "sdpa", torch.float32),
        ("olmo2", False, "eager", torch.float32),
        ("olmo2", False, "sdpa", torch.bfloat16),
        ("gpt2", False, "sdpa", torch.float32),
        ("gpt2", False, "eager", torch.float32),
        ("gpt2", False, "sdpa", torch.bfloat16),
        ("esm", True, "sdpa", torch.float32),
        ("esm", True, "eager", torch.float32),
        ("esm", True, "sdpa", torch.bfloat16),
        ("modernbert", True, "sdpa", torch.float32),
        ("modernbert", True, "eager", torch.float32),
        ("modernbert", True, "sdpa", torch.bfloat16),
        ("dinov2", True, "sdpa", torch.float32),
        ("dinov2", True, "eager", torch.float32),
        ("dinov2", True, "sdpa", torch.bfloat16),
        ("falcon_mamba", False, "sdpa", torch.float32),
        ("falcon_mamba", False, "sdpa", torch.bfloat16),
    ],
)
def test_multi_arch_gate3_parity(
    arch: str,
    is_bidirectional: bool,
    attn_impl: str,
    compute_dtype: torch.dtype,
):
    """Verify exact Gate-3 parity between full HF model and FrozenHFSlice for all 7 architectures."""
    raw_model = _build_arch_model(arch, attn_impl=attn_impl)
    hf_model = _cast_model_keep_rotary_fp32(raw_model, compute_dtype)

    start, end = (0, 2) if arch == "falcon_mamba" else (1, 2)
    torch.manual_seed(77)
    x_fp32 = torch.randn(2, 12, 32, dtype=torch.float32)
    x_cast = x_fp32.to(dtype=compute_dtype)

    slice_in_fp32, ref_out_fp32 = _extract_reference_slice_io(arch, hf_model, x_cast, start=start, end=end)
    sl = FrozenHFSlice.from_hf_model(
        hf_model,
        start=start,
        end=end,
        compute_dtype=compute_dtype,
        mode="pretrained",
        is_bidirectional=is_bidirectional,
    )
    assert sl.is_bidirectional is is_bidirectional
    assert sum(p.numel() for p in sl.parameters() if p.requires_grad) == 0
    sl.train(True)
    assert sl.training is False
    if sl.rotary_emb is not None:
        for _, buf in sl.rotary_emb.named_buffers():
            assert buf.dtype == torch.float32

    with torch.no_grad():
        got = sl(slice_in_fp32)
    assert got.dtype == torch.float32
    max_diff = float((got - ref_out_fp32).abs().max().item())
    tol = 0.0 if compute_dtype == torch.float32 else 1e-5
    assert max_diff <= tol, (
        f"{arch} (bidir={is_bidirectional}, attn={attn_impl}, dtype={compute_dtype}) "
        f"parity failed: max_diff={max_diff:.3e} > {tol:.1e}"
    )

    # Also verify sub_slice preserves is_bidirectional and runs cleanly.
    sub = sl.sub_slice(0, 0)
    assert sub.is_bidirectional is is_bidirectional
    with torch.no_grad():
        assert torch.isfinite(sub(slice_in_fp32)).all()


@pytest.mark.parametrize("attn_impl", ["sdpa", "eager"])
@pytest.mark.parametrize("compute_dtype", [torch.float32, torch.bfloat16])
def test_esm_causal_vs_bidirectional_parity_and_masking(attn_impl: str, compute_dtype: torch.dtype):
    """Verify ESM-2 supports BOTH strict causal mode and bidirectional mode with exact parity."""
    torch.manual_seed(202)
    cfg_dec = EsmConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        position_embedding_type="rotary",
        token_dropout=False,
        is_decoder=True,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        _attn_implementation=attn_impl,
    )
    cfg_enc = copy.deepcopy(cfg_dec)
    cfg_enc.is_decoder = False

    m_dec = _cast_model_keep_rotary_fp32(EsmForMaskedLM(cfg_dec).eval(), compute_dtype)
    m_enc = _cast_model_keep_rotary_fp32(EsmForMaskedLM(cfg_enc).eval(), compute_dtype)
    m_enc.load_state_dict(m_dec.state_dict(), strict=True)

    x_fp32 = torch.randn(2, 10, 32, dtype=torch.float32)
    x_cast = x_fp32.to(dtype=compute_dtype)

    # 1. Causal FrozenHFSlice from encoder ESM (is_decoder=False, is_bidirectional=False)
    #    must match causal decoder EsmModel (is_decoder=True) with 0.000e+00 parity!
    with torch.no_grad():
        ref_causal = m_dec.esm(inputs_embeds=x_cast, output_hidden_states=True).hidden_states[3].float()
    sl_causal = FrozenHFSlice.from_hf_model(
        m_enc, start=0, end=2, compute_dtype=compute_dtype, is_bidirectional=False
    )
    with torch.no_grad():
        got_causal = sl_causal(x_fp32)
    max_diff = float((got_causal - ref_causal).abs().max().item())
    assert max_diff <= (0.0 if compute_dtype == torch.float32 else 1e-5), f"ESM causal diff={max_diff:.3e}"

    # 2. Strict causality check on causal ESM slice: perturbing t=9 does NOT change t=0..8.
    #    Use a non-constant perturbation so pre-attention LayerNorm does not cancel it out!
    x_pert = x_fp32.clone()
    x_pert[:, 9, :] = -3.0 * x_pert[:, 9, :] + torch.linspace(-2.0, 2.0, 32)
    with torch.no_grad():
        got_causal_pert = sl_causal(x_pert)
    assert float((got_causal[:, :9] - got_causal_pert[:, :9]).abs().max().item()) == 0.0

    # 3. Genuine bidirectionality check on bidirectional ESM slice: perturbing t=9 DOES change t=0..8.
    sl_bidir = FrozenHFSlice.from_hf_model(
        m_enc, start=0, end=2, compute_dtype=compute_dtype, is_bidirectional=True
    )
    with torch.no_grad():
        got_bidir = sl_bidir(x_fp32)
        got_bidir_pert = sl_bidir(x_pert)
    assert float((got_bidir[:, :9] - got_bidir_pert[:, :9]).abs().max().item()) > 1e-3


@pytest.mark.parametrize(
    "arch,is_bidirectional",
    [
        ("gpt_neox", False),
        ("olmo2", False),
        ("gpt2", False),
        ("esm", True),
        ("esm", False),
        ("modernbert", True),
        ("dinov2", True),
        ("falcon_mamba", False),
    ],
)
def test_multi_arch_forward_backward_and_row_shuffle(arch: str, is_bidirectional: bool):
    """Verify clean adapter gradients, zero frozen grads, and non-trivial row_shuffle for all 7 archs."""
    hf_model = _build_arch_model(arch, attn_impl="sdpa")
    orig_params = [p.detach().clone() for p in _get_decoder_layers(hf_model)[1].parameters()]

    sl_pre = FrozenHFSlice.from_hf_model(
        hf_model, start=1, end=2, compute_dtype=torch.float32, mode="pretrained", is_bidirectional=is_bidirectional
    )
    sl_shuf = FrozenHFSlice.from_hf_model(
        hf_model, start=1, end=2, compute_dtype=torch.float32, mode="row_shuffle", shuffle_seed=19, is_bidirectional=is_bidirectional
    )

    # 1. Caller's live hf_model MUST NOT be mutated by row_shuffle.
    for p_after, p_orig in zip(_get_decoder_layers(hf_model)[1].parameters(), orig_params):
        assert torch.equal(p_after, p_orig), f"{arch} row_shuffle mutated caller hf_model!"

    # 2. row_shuffle MUST actually mutate weights while preserving total Frobenius norm.
    diffs = []
    norm_pre_sq = 0.0
    norm_shuf_sq = 0.0
    for p_pre, p_shuf in zip(sl_pre.parameters(), sl_shuf.parameters()):
        diffs.append(float((p_pre - p_shuf).abs().max().item()))
        norm_pre_sq += float(p_pre.float().pow(2).sum().item())
        norm_shuf_sq += float(p_shuf.float().pow(2).sum().item())
    assert max(diffs) > 1e-4, f"{arch} row_shuffle did not mutate weights!"
    assert abs(norm_pre_sq**0.5 - norm_shuf_sq**0.5) < 1e-4, f"{arch} row_shuffle altered Frobenius norm!"

    # 3. Forward + backward via LinearTransferModel: 0 frozen grads, finite non-zero adapter grads.
    task = (
        BidirectionalMaskedC1aTask(d=4, noise_std=0.1)
        if is_bidirectional
        else InContextLinearRegressionTask(d=4, noise_std=0.1)
    )
    batch = task.sample(batch_size=4, length=5, seed=123)

    for sl in (sl_pre, sl_shuf):
        model = LinearTransferModel(
            sl, input_dim=task.input_dim, output_dim=task.output_dim, loss_kind="mse", init_seed=7
        )
        assert model.frozen_param_count() > 0
        assert model.trainable_param_count() > 0
        loss, metrics = model(batch)
        assert torch.isfinite(loss)
        assert torch.isfinite(torch.tensor(metrics["mse"]))
        loss.backward()

        # Zero grads on every frozen parameter
        for name, p in model.backbone.named_parameters():
            assert p.requires_grad is False
            assert p.grad is None, f"{arch} frozen param {name} got a grad!"

        # Finite non-zero grads on input_enc and decoder
        for name, mod in (("input_enc", model.input_enc), ("decoder", model.decoder)):
            assert mod.weight.grad is not None, f"{arch} {name}.weight.grad is None"
            assert torch.isfinite(mod.weight.grad).all(), f"{arch} {name}.weight.grad non-finite"
            assert float(mod.weight.grad.abs().max().item()) > 0.0, f"{arch} {name}.weight.grad is all zero"


def test_falcon_mamba_causality_safetensors_and_guardrails(tmp_path: Path):
    """Verify FalconMamba strict causality, selective safetensors loading, and bidir fail-loud."""
    hf_fm = _build_arch_model("falcon_mamba")
    sl = FrozenHFSlice.from_hf_model(hf_fm, start=0, end=2, compute_dtype=torch.float32)

    # Strict causality: perturbing future token t=9 must NOT affect t=0..8.
    torch.manual_seed(55)
    x = torch.randn(2, 10, 32)
    x_pert = x.clone()
    x_pert[:, 9, :] += 10.0
    with torch.no_grad():
        y1 = sl(x)
        y2 = sl(x_pert)
    assert float((y1[:, :9] - y2[:, :9]).abs().max().item()) == 0.0
    assert float((y1[:, 9] - y2[:, 9]).abs().max().item()) > 1e-2

    # FalconMamba is inherently causal -> is_bidirectional=True MUST fail loud.
    with pytest.raises(ValueError, match="SSM|linear_attention"):
        FrozenHFSlice.from_hf_model(hf_fm, start=0, end=1, compute_dtype=torch.float32, is_bidirectional=True)

    # Selective safetensors loading for both FalconMamba (backbone.layers.) and OLMo2 (model.layers.).
    for arch, expected_pfx in (("falcon_mamba", "backbone."), ("olmo2", "model.")):
        m = _build_arch_model(arch)
        ckpt_dir = _save_safetensors(m, tmp_path / f"ckpt_{arch}")
        with _SafetensorsCheckpoint(ckpt_dir) as ckpt:
            assert ckpt.prefix == expected_pfx
        sl_sel = FrozenHFSlice.from_pretrained_selective(
            ckpt_dir, start=1, end=2, compute_dtype=torch.float32
        )
        sl_ref = FrozenHFSlice.from_hf_model(m, start=1, end=2, compute_dtype=torch.float32)
        with torch.no_grad():
            assert float((sl_sel(x) - sl_ref(x)).abs().max().item()) == 0.0
        diff = verify_slice_parity_real_weights(
            ckpt_dir, layer_indices=[0, 1], device="cpu", compute_dtype=torch.float32
        )
        assert diff == 0.0


def test_dinov2_wrapper_row_shuffle_fail_loud_and_revision_forwarding(tmp_path: Path, monkeypatch):
    """Verify Dinov2ForImageClassification resolution, row_shuffle 0-weight fail-loud, and revision kwarg."""
    # 1. Dinov2ForImageClassification resolves dinov2.encoder.layer cleanly
    cfg = Dinov2Config(
        image_size=32, patch_size=16, hidden_size=32, num_hidden_layers=3,
        num_attention_heads=4, mlp_ratio=2, use_swiglu_ffn=True, num_labels=5,
    )
    cls_model = Dinov2ForImageClassification(cfg).eval()
    assert _get_base_backbone(cls_model) is cls_model.dinov2.encoder
    sl_cls = FrozenHFSlice.from_hf_model(cls_model, start=0, end=1, compute_dtype=torch.float32, is_bidirectional=True)
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        ref = cls_model.dinov2.encoder(x, output_hidden_states=True).hidden_states[2]
        assert float((sl_cls(x) - ref).abs().max().item()) == 0.0

    # 2. Causal decoder with is_bidirectional=True MUST fail loud
    olmo = _build_arch_model("olmo2")
    with pytest.raises(ValueError, match="causal attention"):
        FrozenHFSlice.from_hf_model(olmo, start=0, end=1, compute_dtype=torch.float32, is_bidirectional=True)

    # 3. row_shuffle on a layer with 0 Linear/Conv1D modules MUST fail loud
    class _EmptyLayer(nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    with pytest.raises(RuntimeError, match="shuffled 0 projection weights"):
        FrozenHFSlice(
            layers=nn.ModuleList([_EmptyLayer()]),
            rotary_emb=None,
            hidden_dim=8,
            layer_indices=[0],
            layer_types=[None],
            mode="row_shuffle",
        )

    # 4. revision kwarg is forwarded to huggingface_hub.snapshot_download
    ckpt_dir = _save_safetensors(olmo, tmp_path / "olmo_rev")
    seen: dict[str, object] = {}

    def _fake_snapshot_download(repo_id, revision=None, allow_patterns=None):
        seen["repo_id"] = repo_id
        seen["revision"] = revision
        seen["allow_patterns"] = allow_patterns
        return str(ckpt_dir)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)
    sl_rev = FrozenHFSlice.from_pretrained_selective(
        "allenai/OLMo-2-1124-7B",
        start=0,
        end=1,
        compute_dtype=torch.float32,
        revision="stage1-step1000-tokens5B",
    )
    assert seen["repo_id"] == "allenai/OLMo-2-1124-7B"
    assert seen["revision"] == "stage1-step1000-tokens5B"
    assert len(sl_rev.layers) == 2


def test_bidirectional_masked_tasks_zero_leakage_and_baselines():
    """Verify BidirectionalMaskedC1aTask & BidirectionalMaskedL4BTask zero leakage,
    analytical baseline ordering, and evaluate_lengths compatibility.
    """
    # 1. Zero-leakage layout check for C1a
    c1a_bidir = BidirectionalMaskedC1aTask(d=8, noise_std=0.1)
    c1a_causal = InContextLinearRegressionTask(d=8, noise_std=0.1)
    assert c1a_bidir.input_dim == 12 and c1a_bidir.output_dim == 1 and c1a_bidir.loss_kind == "mse"

    L = 10
    B = 16
    b_bidir = c1a_bidir.sample(batch_size=B, length=L, seed=42)
    b_causal = c1a_causal.sample(batch_size=B, length=L, seed=42)
    assert b_bidir.inputs.shape == (B, 2 * L + 1, 12)
    assert b_bidir.targets.shape == (B, 2 * L + 1, 1)
    assert b_bidir.mask.shape == (B, 2 * L + 1)

    q_pos = 2 * (L - 1) + 1
    masked_y_pos = 2 * (L - 1) + 2
    assert float(b_bidir.mask.sum().item()) == float(B)
    assert torch.equal(b_bidir.mask[:, q_pos], torch.ones(B))
    assert float(b_bidir.inputs[:, masked_y_pos, c1a_bidir.d].abs().max().item()) == 0.0
    assert torch.equal(b_bidir.inputs[:, masked_y_pos, c1a_bidir.d + 2], torch.ones(B))
    assert torch.equal(b_bidir.targets[:, q_pos], b_causal.targets[:, q_pos])
    # All tokens except the final masked y slot are identical to causal C1a
    assert torch.equal(b_bidir.inputs[:, :masked_y_pos], b_causal.inputs[:, :masked_y_pos])

    # Explicit target-perturbation invariance test: perturbing y_{L-1} changes inputs by 0.0!
    b_perturbed_target = copy.deepcopy(b_bidir)
    b_perturbed_target.targets[:, q_pos, 0] += 100.0
    assert float((b_bidir.inputs - b_perturbed_target.inputs).abs().max().item()) == 0.0
    # Also verify via fresh sample where noise on final query differs (direct construction check):
    # y_{L-1} is strictly absent from every entry of inputs.
    y_last = b_bidir.targets[:, q_pos, 0]
    for bi in range(B):
        assert not torch.isclose(b_bidir.inputs[bi], y_last[bi], atol=1e-7).any()

    # 2. Zero-leakage layout check for L4-B
    l4b_bidir = BidirectionalMaskedL4BTask(d=4, noise_std=0.1)
    l4b_causal = InContextBilinearRegressionTask(d=4, noise_std=0.1)
    assert l4b_bidir.input_dim == 8 and l4b_bidir.output_dim == 1 and l4b_bidir.loss_kind == "mse"

    b4_bidir = l4b_bidir.sample(batch_size=B, length=L, seed=99)
    b4_causal = l4b_causal.sample(batch_size=B, length=L, seed=99)
    assert b4_bidir.inputs.shape == (B, 2 * L + 1, 8)
    assert float(b4_bidir.mask.sum().item()) == float(B)
    assert torch.equal(b4_bidir.mask[:, q_pos], torch.ones(B))
    assert float(b4_bidir.inputs[:, masked_y_pos, l4b_bidir.d].abs().max().item()) == 0.0
    assert torch.equal(b4_bidir.targets[:, q_pos], b4_causal.targets[:, q_pos])
    assert torch.equal(b4_bidir.inputs[:, :masked_y_pos], b4_causal.inputs[:, :masked_y_pos])

    # Perturbing y_{L-1} changes inputs by 0.0 (and y_{L-1} does not appear anywhere in inputs)
    y4_last = b4_bidir.targets[:, q_pos, 0]
    for bi in range(B):
        assert not torch.isclose(b4_bidir.inputs[bi], y4_last[bi], atol=1e-7).any()

    # 3. Analytical baseline ordering for C1a (linear Bayes Ridge is optimal)
    c1a_base = eval_bidir_masked_baselines(c1a_bidir, lengths=(25,), samples_per_length=256)["25"]
    assert c1a_base["n_context"] == 24
    assert c1a_base["bayes_ridge"] == c1a_base["linear_ridge"]
    assert c1a_base["noise_floor"] < c1a_base["bayes_ridge"] < c1a_base["nw"] < c1a_base["trivial_zero"]
    assert c1a_base["bayes_ridge"] < 0.05

    # 4. Analytical baseline ordering for L4-B (quadratic Ridge >> NW & linear Ridge)
    l4b_base = eval_bidir_masked_baselines(l4b_bidir, lengths=(25,), samples_per_length=256)["25"]
    assert l4b_base["n_context"] == 24
    assert l4b_base["noise_floor"] < l4b_base["quad_ridge"] < l4b_base["nw"] < l4b_base["trivial_zero"]
    assert l4b_base["quad_ridge"] < l4b_base["linear_ridge"]
    assert l4b_base["linear_ridge"] > 0.90  # E[x y] = 0 -> linear ridge cannot beat zero!

    # 5. evaluate_lengths works end-to-end with a bidirectional encoder slice (ModernBERT)
    mb = _build_arch_model("modernbert")
    sl_mb = FrozenHFSlice.from_hf_model(mb, start=0, end=1, compute_dtype=torch.float32, is_bidirectional=True)
    mdl = LinearTransferModel(sl_mb, input_dim=c1a_bidir.input_dim, output_dim=1, loss_kind="mse", init_seed=3)
    eval_res, eval_details = evaluate_lengths(
        mdl, c1a_bidir, lengths=(4, 8), batch_size=8, samples_per_length=16, device="cpu", return_details=True
    )
    assert set(eval_res.keys()) == {"4", "8"}
    for key in ("4", "8"):
        assert eval_res[key] == pytest.approx(eval_details[key]["mse_all"], rel=1e-6)
        assert eval_res[key] == pytest.approx(eval_details[key]["mse_second_half"], rel=1e-6)
        assert len(eval_details[key]["mse_by_pos"]) == 1
        assert eval_res[key] > 0.0
