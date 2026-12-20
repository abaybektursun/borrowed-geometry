"""Fast CPU unit tests for Gemma 4 / Gemma 4 Unified zero-copy streaming,
heterogeneous head_dim ablations, circuit slice selection, top-k overlap,
and frozen orthonormal Q-proj adapters.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import (
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
    Gemma4UnifiedConfig,
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedTextConfig,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    _SafetensorsCheckpoint,
    calibrate_layer_stats,
    calibrate_layer_stats_streamed,
    evict_hf_model_cache,
    verify_slice_parity_real_weights,
)
from studies.borrowed_geometry.lib.mechanistic import (
    probe_continuous_task_attention,
    probe_english_heads,
    probe_english_heads_streamed,
    probe_task_attention_alignment,
    run_causal_head_ablation,
    select_circuit_slice,
    top_k_overlap,
)
from studies.borrowed_geometry.lib.tasks import AssociativeRecallTask, InContextLinearRegressionTask
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, TaskBatch


class _DummyTokenizer:
    """Deterministic word-hash tokenizer compatible with probe_english_heads & calibration."""

    def __init__(self, vocab_size: int = 128, bos_token_id: int = 2, eos_token_id: int = 1):
        self.vocab_size = vocab_size
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = [3 + (sum(ord(c) for c in w) % (self.vocab_size - 4)) for w in text.split()]
        if add_special_tokens:
            return [self.bos_token_id] + toks
        return toks

    def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = True):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        assert return_tensors == "pt"
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def _save_hf_safetensors(model: torch.nn.Module, out_dir: Path, n_shards: int = 1) -> Path:
    """Save config.json + single-file or sharded safetensors (cloning tied weights)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(out_dir)
    # Clone tensors to avoid shared-memory errors on tied embed_tokens / lm_head.
    sd = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    keys = sorted(sd.keys())
    if n_shards == 1:
        save_file(sd, str(out_dir / "model.safetensors"))
    else:
        weight_map: dict[str, str] = {}
        chunk = max(1, (len(keys) + n_shards - 1) // n_shards)
        for si in range(n_shards):
            part_keys = keys[si * chunk : (si + 1) * chunk]
            if not part_keys:
                continue
            fname = f"model-{si + 1:05d}-of-{n_shards:05d}.safetensors"
            save_file({k: sd[k] for k in part_keys}, str(out_dir / fname))
            for k in part_keys:
                weight_map[k] = fname
        with open(out_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
            json.dump({"metadata": {"total_size": 0}, "weight_map": weight_map}, f)
    return out_dir


def _make_gemma4(seed: int = 11) -> Gemma4ForConditionalGeneration:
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
        sliding_window=4,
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
    m = Gemma4ForConditionalGeneration(cfg)
    # Give layer_scalar non-trivial values to verify buffer loading & scaling parity!
    with torch.no_grad():
        for i, lyr in enumerate(m.model.language_model.layers):
            lyr.layer_scalar.fill_(0.8 + 0.05 * i)
    m.eval()
    return m


def _make_gemma4_unified(seed: int = 22) -> Gemma4UnifiedForConditionalGeneration:
    torch.manual_seed(seed)
    tcfg = Gemma4UnifiedTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        sliding_window=4,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
    )
    cfg = Gemma4UnifiedConfig(text_config=tcfg, vision_config=None, audio_config=None)
    m = Gemma4UnifiedForConditionalGeneration(cfg)
    with torch.no_grad():
        for i, lyr in enumerate(m.model.language_model.layers):
            lyr.layer_scalar.fill_(0.85 + 0.04 * i)
    m.eval()
    return m


def _make_qwen2(seed: int = 33) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=4,
        use_sliding_window=True,
        max_window_layers=2,
    )
    m = Qwen2ForCausalLM(cfg)
    m.eval()
    return m


@pytest.mark.parametrize(
    "model_kind,n_shards,compute_dtype",
    [
        ("gemma4", 2, torch.float32),
        ("gemma4", 2, torch.bfloat16),
        ("gemma4_unified", 1, torch.float32),
        ("gemma4_unified", 1, torch.bfloat16),
        ("qwen2", 2, torch.float32),
        ("qwen2", 2, torch.bfloat16),
    ],
)
def test_zero_copy_streaming_exact_parity(
    tmp_path: Path, model_kind: str, n_shards: int, compute_dtype: torch.dtype
):
    if model_kind == "gemma4":
        hf_model = _make_gemma4()
        expected_prefix = "model.language_model."
    elif model_kind == "gemma4_unified":
        hf_model = _make_gemma4_unified()
        expected_prefix = "model.language_model."
    else:
        hf_model = _make_qwen2()
        expected_prefix = "model."

    # Cast full HF model weights to compute_dtype while keeping rotary_emb inv_freq in fp32
    # (exact match to AutoModel.from_pretrained(..., dtype=compute_dtype)).
    base = hf_model.model.language_model if hasattr(hf_model.model, "language_model") else hf_model.model
    rotary_cls = type(base.rotary_emb)
    hf_model.to(dtype=compute_dtype)
    base.rotary_emb = rotary_cls(base.config)
    if hasattr(base.embed_tokens, "scalar_embed_scale"):
        base.embed_tokens.embed_scale = torch.nn.Buffer(
            torch.tensor(base.embed_tokens.scalar_embed_scale, dtype=torch.float32),
            persistent=False,
        )
    hf_model.eval()

    ckpt_dir = _save_hf_safetensors(hf_model, tmp_path / f"{model_kind}_{compute_dtype}", n_shards=n_shards)

    with _SafetensorsCheckpoint(ckpt_dir) as ckpt:
        assert ckpt.prefix == expected_prefix

    # 1. verify_slice_parity_real_weights (tests T=16 > sliding_window=4 in sdpa AND eager)
    layer_indices = [1, 2, 3, 4]
    diff_sdpa = verify_slice_parity_real_weights(
        ckpt_dir, layer_indices=layer_indices, device="cpu", compute_dtype=compute_dtype, attn_impl="sdpa"
    )
    diff_eager = verify_slice_parity_real_weights(
        ckpt_dir, layer_indices=layer_indices, device="cpu", compute_dtype=compute_dtype, attn_impl="eager"
    )
    assert diff_sdpa == 0.0, f"{model_kind} ({compute_dtype}) sdpa diff={diff_sdpa}"
    assert diff_eager == 0.0, f"{model_kind} ({compute_dtype}) eager diff={diff_eager}"

    # 2. from_pretrained_selective vs from_hf_model exact 0.0 parity
    sl_sel = FrozenHFSlice.from_pretrained_selective(
        ckpt_dir, start=1, end=4, compute_dtype=compute_dtype, mode="pretrained", attn_impl="sdpa"
    )
    sl_ref = FrozenHFSlice.from_hf_model(
        hf_model, start=1, end=4, compute_dtype=compute_dtype, mode="pretrained"
    )
    x = torch.randn(2, 16, 64, dtype=torch.float32)
    with torch.no_grad():
        y_sel = sl_sel(x)
        y_ref = sl_ref(x)
    assert (y_sel - y_ref).abs().max().item() == 0.0

    # Verify rotary_emb stayed fp32 even when compute_dtype is bfloat16
    for _, buf in sl_sel.rotary_emb.named_buffers():
        assert buf.dtype == torch.float32

    # 3. calibrate_layer_stats_streamed vs calibrate_layer_stats exact 0.0 parity
    tok = _DummyTokenizer(vocab_size=128)
    sample_texts = [
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda",
        "one two three four five six seven eight nine ten eleven twelve",
        "quick brown fox jumps over the lazy dog near the quiet river",
    ]
    ids_list = [tok(t, return_tensors="pt", add_special_tokens=True)["input_ids"] for t in sample_texts]
    mean_ref, std_ref = calibrate_layer_stats(hf_model, ids_list, layer_idx=3, device="cpu", skip_bos=True)
    mean_str, std_str = calibrate_layer_stats_streamed(
        ckpt_dir, tok, layer_idx=3, device="cpu", compute_dtype=compute_dtype, texts=sample_texts, skip_bos=True
    )
    assert (mean_ref - mean_str).abs().max().item() == 0.0
    assert (std_ref - std_str).abs().max().item() == 0.0

    # 4. probe_english_heads_streamed vs probe_english_heads exact 0.0 parity
    probe_layers = [1, 2, 4]
    ref_probe = probe_english_heads(
        hf_model, tok, layer_indices=probe_layers, device="cpu", n_passages=8, repeat_len=12
    )
    str_probe = probe_english_heads_streamed(
        ckpt_dir,
        tok,
        layer_indices=probe_layers,
        device="cpu",
        compute_dtype=compute_dtype,
        n_passages=8,
        repeat_len=12,
    )
    assert set(ref_probe.keys()) == set(str_probe.keys())
    for k in ("anchor_id", "n_passages_used", "repeat_len", "layer_indices", "n_heads"):
        assert ref_probe[k] == str_probe[k]
    assert len(ref_probe["heads"]) == len(str_probe["heads"])
    for r_h, s_h in zip(ref_probe["heads"], str_probe["heads"]):
        assert r_h["layer"] == s_h["layer"] and r_h["head"] == s_h["head"]
        for metric in ("induction", "prev_token", "dup_token", "entropy"):
            assert abs(r_h[metric] - s_h[metric]) == 0.0, (
                f"{model_kind} ({compute_dtype}) L{r_h['layer']}H{r_h['head']} {metric}: "
                f"ref={r_h[metric]} vs streamed={s_h[metric]}"
            )


def test_gemma4_constraints_random_init_and_cache_eviction(tmp_path: Path, monkeypatch):
    # 1. Fail loud on use_bidirectional_attention="all" (is_causal=False)
    tcfg_bidir = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        hidden_size_per_layer_input=0,
        use_bidirectional_attention="all",
        layer_types=["sliding_attention", "full_attention"],
    )
    m_bidir = Gemma4ForConditionalGeneration(Gemma4Config(text_config=tcfg_bidir, vision_config=None, audio_config=None))
    with pytest.raises(ValueError, match="non-causal"):
        FrozenHFSlice.from_hf_model(m_bidir, start=0, end=1, compute_dtype=torch.float32)

    # 2. Fail loud on PLE (hidden_size_per_layer_input > 0)
    tcfg_ple = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        hidden_size_per_layer_input=16,
        layer_types=["sliding_attention", "full_attention"],
    )
    m_ple = Gemma4ForConditionalGeneration(Gemma4Config(text_config=tcfg_ple, vision_config=None, audio_config=None))
    with pytest.raises(ValueError, match="per_layer_input"):
        FrozenHFSlice.from_hf_model(m_ple, start=0, end=1, compute_dtype=torch.float32)

    # 3. mode="random_init" via from_pretrained_selective is deterministic and differs from pretrained
    m_ok = _make_gemma4()
    ckpt_dir = _save_hf_safetensors(m_ok, tmp_path / "gemma4_rand", n_shards=1)
    sl_pre = FrozenHFSlice.from_pretrained_selective(ckpt_dir, 0, 2, compute_dtype=torch.float32, mode="pretrained")
    sl_r1 = FrozenHFSlice.from_pretrained_selective(ckpt_dir, 0, 2, compute_dtype=torch.float32, mode="random_init", shuffle_seed=99)
    sl_r2 = FrozenHFSlice.from_pretrained_selective(ckpt_dir, 0, 2, compute_dtype=torch.float32, mode="random_init", shuffle_seed=99)
    x = torch.randn(2, 8, 64)
    with torch.no_grad():
        assert (sl_r1(x) - sl_r2(x)).abs().max().item() == 0.0
        assert (sl_r1(x) - sl_pre(x)).abs().max().item() > 1e-3
    assert all(not p.requires_grad for p in sl_r1.parameters())

    # 4. evict_hf_model_cache removes repo cache & xet dir cleanly
    fake_home = tmp_path / "hf_home"
    repo_dir = fake_home / "hub" / "models--google--gemma-4-12B"
    xet_dir = fake_home / "xet"
    repo_dir.mkdir(parents=True)
    xet_dir.mkdir(parents=True)
    (repo_dir / "dummy.bin").write_bytes(b"1234")
    (xet_dir / "chunk.bin").write_bytes(b"5678")
    monkeypatch.setenv("HF_HOME", str(fake_home))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    free_gb = evict_hf_model_cache("google/gemma-4-12B")
    assert not repo_dir.exists()
    assert not xet_dir.exists()
    assert free_gb > 0.0


def test_heterogeneous_head_dim_ablation_and_top_k_overlap(tmp_path: Path):
    m = _make_gemma4()
    ckpt_dir = _save_hf_safetensors(m, tmp_path / "gemma4_het", n_shards=1)
    tok = _DummyTokenizer(vocab_size=128)
    # Slice [1, 4] has layer_types = [sliding(16), full(32), sliding(16), sliding(16)] -> heterogeneous head_dim!
    sl = FrozenHFSlice.from_pretrained_selective(ckpt_dir, start=1, end=4, compute_dtype=torch.float32)
    eng = probe_english_heads_streamed(
        ckpt_dir, tok, layer_indices=[1, 2, 3, 4], device="cpu", compute_dtype=torch.float32, n_passages=8, repeat_len=10
    )

    task_ar = AssociativeRecallTask(num_bits=4)
    mdl_ar = LinearTransferModel(sl, input_dim=task_ar.input_dim, output_dim=task_ar.output_dim, init_seed=7)

    ab = run_causal_head_ablation(
        model=mdl_ar,
        task=task_ar,
        english_probe=eng,
        eval_lengths=[4],
        device="cpu",
        ks=(1, 4),
        n_rand_draws=2,
        eval_samples=8,
        eval_batch_size=4,
        ablation_modes=("zero", "mean"),
        seed=42,
    )
    assert ab["head_dim"] is None
    assert ab["head_dims_per_layer"] == [16, 32, 16, 16]
    assert ab["n_heads_per_layer"] == 4
    assert ab["baseline"]["4"] >= 0.0
    assert ab["all_heads"]["zero"]["4"] >= 0.0
    assert ab["all_heads"]["mean"]["4"] >= 0.0

    # Verify top_k_overlap in both discrete and continuous probes
    align_ar = probe_task_attention_alignment(mdl_ar, task_ar, eng, device="cpu", length=6, n_samples=8, seed=11)
    assert "top_k_overlap" in align_ar
    ov_ind = align_ar["top_k_overlap"]["induction_vs_val_retrieval"]
    assert set(ov_ind.keys()) == {"4", "8", "16"}
    for k_str, stats in ov_ind.items():
        assert 0 <= stats["overlap"] <= int(k_str)
        assert 0.0 <= stats["p_value"] <= 1.0

    task_c1 = InContextLinearRegressionTask(d=4)
    mdl_c1 = LinearTransferModel(sl, input_dim=task_c1.input_dim, output_dim=task_c1.output_dim, init_seed=9, loss_kind="mse")
    align_c1 = probe_continuous_task_attention(
        mdl_c1, task_c1, eng, device="cpu", task_kind="c1_linear", length=6, n_samples=8, batch_size=4, seed=13
    )
    assert "top_k_overlap" in align_c1
    assert "english_induction_vs_y_slot_raw_awcos" in align_c1["top_k_overlap"]

    # Direct top_k_overlap sanity check: identical rankings -> overlap==k, minimal p-value
    synth = [{"layer": i // 4, "head": i % 4, "en": float(i), "tk": float(i)} for i in range(16)]
    ov_exact = top_k_overlap(synth, synth, "en", "tk", ks=(4, 8))
    assert ov_exact["4"]["overlap"] == 4
    assert ov_exact["4"]["jaccard"] == 1.0
    assert ov_exact["4"]["p_value"] < 1e-3


def test_select_circuit_slice_exact():
    # 20 layers x 4 heads; plant strong prev_token at L=6 (head 2) and top-2 induction at L=9 (heads 1, 3).
    # Allowed window for min_frac=0.15, max_frac=0.75 on L=20 is [3, 15].
    # Also plant an even stronger decoy at L=1, L=2 (outside min_frac=0.15) to verify bounds!
    heads = []
    for L in range(20):
        for h in range(4):
            prev_v = 0.05
            ind_v = 0.05
            if L == 1 and h == 0:
                prev_v = 0.99
            if L == 2 and h in (0, 1):
                ind_v = 0.99
            if L == 6 and h == 2:
                prev_v = 0.80
            if L == 9 and h in (1, 3):
                ind_v = 0.70
            heads.append({"layer": L, "head": h, "prev_token": prev_v, "induction": ind_v, "dup_token": 0.0, "entropy": 1.0})

    probe = {"layer_indices": list(range(20)), "n_heads": 4, "heads": heads}
    # 1. Explicit zero margins: centered window [5, 10] around Lp=6 and Li=9 inside [3, 15].
    sel_zero = select_circuit_slice(
        probe, slice_len=6, min_frac=0.15, max_frac=0.75, post_margin=0, pre_margin=0
    )
    assert sel_zero["start"] == 5
    assert sel_zero["end"] == 10
    assert sel_zero["slice_len"] == 6
    assert sel_zero["best_prev_layer"] == 6
    assert sel_zero["best_prev_head"] == 2
    assert sel_zero["best_ind_layer"] == 9
    assert sel_zero["best_ind_heads"] == [1, 3]
    assert abs(sel_zero["circuit_score"] - (0.80 * 1.40)) < 1e-12

    # 2. Default margins (pre_margin=1, post_margin=2) on slice_len=8: centered window [4, 11]
    # satisfies s + 1 <= Lp=6 < Li=9 <= e - 2 while ignoring the decoy at L=1, L=2.
    sel_margin = select_circuit_slice(probe, slice_len=8, min_frac=0.15, max_frac=0.75)
    assert sel_margin["start"] == 4
    assert sel_margin["end"] == 11
    assert sel_margin["slice_len"] == 8
    assert sel_margin["best_prev_layer"] == 6
    assert sel_margin["best_prev_head"] == 2
    assert sel_margin["best_ind_layer"] == 9
    assert sel_margin["best_ind_heads"] == [1, 3]
    assert abs(sel_margin["circuit_score"] - (0.80 * 1.40)) < 1e-12


def test_linear_transfer_model_frozen_q_proj():
    m = _make_qwen2()
    sl = FrozenHFSlice.from_hf_model(m, start=1, end=2, compute_dtype=torch.float32)
    task = AssociativeRecallTask(num_bits=4)
    batch = task.sample(batch_size=4, length=4, seed=7)

    # 1. proj_dim=None preserves legacy behavior
    mdl_full = LinearTransferModel(sl, input_dim=task.input_dim, output_dim=task.output_dim, init_seed=5, proj_dim=None)
    assert mdl_full.proj_in is None and mdl_full.proj_out is None
    assert mdl_full.input_enc.out_features == 64 and mdl_full.decoder.in_features == 64

    # 2. proj_dim=16 uses deterministic Mezzadri-QR orthonormal frozen buffers
    mdl_q1 = LinearTransferModel(
        sl, input_dim=task.input_dim, output_dim=task.output_dim, init_seed=5, proj_dim=16, proj_seed=12345
    )
    mdl_q2 = LinearTransferModel(
        sl, input_dim=task.input_dim, output_dim=task.output_dim, init_seed=5, proj_dim=16, proj_seed=12345
    )
    assert mdl_q1.proj_in.shape == (16, 64)
    assert mdl_q1.proj_out.shape == (64, 16)
    assert (mdl_q1.proj_in - mdl_q2.proj_in).abs().max().item() == 0.0
    assert (mdl_q1.proj_out - mdl_q2.proj_out).abs().max().item() == 0.0

    eye = torch.eye(16, dtype=torch.float32)
    assert (mdl_q1.proj_in @ mdl_q1.proj_in.T - eye).abs().max().item() < 1e-5
    assert (mdl_q1.proj_out.T @ mdl_q1.proj_out - eye).abs().max().item() < 1e-5

    expected_trainable = (task.input_dim + 1) * 16 + (16 + 1) * task.output_dim
    assert mdl_q1.trainable_param_count() == expected_trainable

    # Gradient flow to input_enc & decoder, none to backbone or buffers
    loss, metrics = mdl_q1(batch)
    loss.backward()
    assert mdl_q1.input_enc.weight.grad is not None and mdl_q1.input_enc.weight.grad.abs().max().item() > 0
    assert mdl_q1.decoder.weight.grad is not None and mdl_q1.decoder.weight.grad.abs().max().item() > 0
    assert all(p.grad is None for p in mdl_q1.backbone.parameters())

    # trainable_state_dict / load_trainable_state_dict round-trip exact parity
    with torch.no_grad():
        mdl_q1.input_enc.weight.add_(0.25)
        mdl_q1.decoder.weight.sub_(0.15)
        l1, _ = mdl_q1(batch)
    sd = mdl_q1.trainable_state_dict()
    assert set(sd.keys()) == {"input_enc.weight", "input_enc.bias", "decoder.weight", "decoder.bias"}
    mdl_q2.load_trainable_state_dict(sd)
    with torch.no_grad():
        l2, _ = mdl_q2(batch)
    assert (l1 - l2).abs().item() == 0.0

    # Invalid proj_dim fails loud
    with pytest.raises(ValueError, match="proj_dim"):
        LinearTransferModel(sl, input_dim=task.input_dim, output_dim=task.output_dim, proj_dim=64)
