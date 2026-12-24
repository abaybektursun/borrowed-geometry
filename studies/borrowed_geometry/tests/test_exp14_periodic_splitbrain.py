"""Unit & end-to-end --dry smoke tests for Experiment 14 (Periodic Table, MoE Purification,
Seeded Epitaxy, Crystal Symbiosis, 2x2 Language CPU/ROM Dissociation, Split-Brain Domain Graft).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch
import torch.nn as nn

from studies.borrowed_geometry.experiments.exp14_periodic_splitbrain import (
    main as exp14_main,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, _ZeroMLP
from studies.borrowed_geometry.lib.exp9_compiler import (
    CompilerConfig,
    FrozenCompilerSlice,
    TinyCompilerLM,
)
from studies.borrowed_geometry.lib.exp14_periodic_splitbrain import (
    CURATED_ROM_TRIVIA_50,
    SplitBrainDomainGraftModel,
    TinyMoECompilerLM,
    evaluate_crystal_symbiosis,
    evaluate_language_cpu_rom_2x2,
    implant_stage2_heads,
    strip_compiler_ffns_inplace,
    unified_4primitive_stream,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
)


# ---------------------------------------------------------------------------
# 1. TinyMoECompilerLM & Frozen Random-Router Control
# ---------------------------------------------------------------------------

def test_tiny_moe_compiler_frozen_vs_learned_router() -> None:
    torch.manual_seed(0)
    x = torch.randint(0, 63, (2, 16), dtype=torch.long)

    # Frozen router arm: router weights must stay bit-exact across optimizer steps
    moe_frozen = TinyMoECompilerLM(
        d_model=32, n_layers=2, n_heads=4, vocab_size=64,
        n_experts=4, top_k=2, freeze_router=True, max_seq_len=32, init_seed=7,
    )
    router_snaps = [blk.mlp.router.weight.detach().clone() for blk in moe_frozen.layers]
    expert_snap = moe_frozen.layers[0].mlp.experts[0].down_proj.weight.detach().clone()

    for blk in moe_frozen.layers:
        assert not blk.mlp.router.weight.requires_grad

    opt_f = torch.optim.AdamW([p for p in moe_frozen.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        opt_f.zero_grad()
        logits = moe_frozen(x)
        assert logits.shape == (2, 16, 64)
        loss = logits[:, :-1].reshape(-1, 64).pow(2).mean()
        loss.backward()
        for blk in moe_frozen.layers:
            assert blk.mlp.router.weight.grad is None
        opt_f.step()

    for snap, blk in zip(router_snaps, moe_frozen.layers):
        assert torch.equal(snap, blk.mlp.router.weight.detach()), "Frozen router mutated!"
    assert not torch.equal(expert_snap, moe_frozen.layers[0].mlp.experts[0].down_proj.weight.detach())

    # Learned router arm: router weights must update
    moe_learned = TinyMoECompilerLM(
        d_model=32, n_layers=2, n_heads=4, vocab_size=64,
        n_experts=4, top_k=2, freeze_router=False, max_seq_len=32, init_seed=7,
    )
    learned_snap = moe_learned.layers[0].mlp.router.weight.detach().clone()
    opt_l = torch.optim.AdamW(moe_learned.parameters(), lr=1e-2)
    opt_l.zero_grad()
    logits_l = moe_learned(x)
    aux = moe_learned.collect_aux_loss()
    assert aux is not None and torch.isfinite(aux)
    loss_l = logits_l.pow(2).mean() + 0.01 * aux
    loss_l.backward()
    assert moe_learned.layers[0].mlp.router.weight.grad is not None
    opt_l.step()
    assert not torch.equal(learned_snap, moe_learned.layers[0].mlp.router.weight.detach())


def test_strip_compiler_ffns_inplace_dense_and_moe() -> None:
    cfg = CompilerConfig(
        n_layers=2, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
        vocab_size=64, max_seq_len=32,
    )
    dense = TinyCompilerLM(cfg, init_seed=1)
    moe = TinyMoECompilerLM(
        d_model=32, n_layers=2, n_heads=4, vocab_size=64,
        n_experts=4, top_k=2, freeze_router=False, ffn_size=64, max_seq_len=32, init_seed=1,
    )

    x = torch.randn(2, 12, 32)
    for lm in (dense, moe):
        sl = FrozenCompilerSlice(lm, start=0, end=2, compute_dtype=torch.float32)
        stats = strip_compiler_ffns_inplace(sl)
        assert stats["removed_params"] > 0
        assert stats["compression_ratio"] > 1.0
        y = sl(x)
        assert y.shape == (2, 12, 32) and torch.isfinite(y).all()


# ---------------------------------------------------------------------------
# 2. Unified 4-Primitive Pure-Integer Stream
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("batch_size", [1, 4, 16])
def test_unified_4primitive_stream_shapes_and_ranges(batch_size: int) -> None:
    seq_len = 64
    vocab_size = 256
    t1 = unified_4primitive_stream(batch_size, seq_len, seed=1234, vocab_size=vocab_size)
    t2 = unified_4primitive_stream(batch_size, seq_len, seed=1234, vocab_size=vocab_size)
    t3 = unified_4primitive_stream(batch_size, seq_len, seed=5678, vocab_size=vocab_size)

    assert t1.shape == (batch_size, seq_len)
    assert t1.dtype == torch.long
    assert int(t1.min().item()) >= 0
    assert int(t1.max().item()) <= vocab_size - 2  # strictly in 0..254
    assert torch.equal(t1, t2)
    assert not torch.equal(t1, t3)


# ---------------------------------------------------------------------------
# 3. Seeded Epitaxy (512 -> 1024 exact weight copy + orthogonal zero-pad + frozen mask)
# ---------------------------------------------------------------------------

def test_implant_stage2_heads_512_to_1024_and_frozen_mask() -> None:
    # Exact 512 -> 1024 shape & orthogonal zero-pad verification (2 layers for speed)
    cfg_512 = CompilerConfig(
        n_layers=2, hidden_size=512, n_heads=8, head_dim=64, ffn_size=512,
        vocab_size=256, max_seq_len=64,
    )
    cfg_1024 = CompilerConfig(
        n_layers=2, hidden_size=1024, n_heads=16, head_dim=64, ffn_size=1024,
        vocab_size=256, max_seq_len=64,
    )
    src = TinyCompilerLM(cfg_512, init_seed=11)
    tgt = TinyCompilerLM(cfg_1024, init_seed=22)

    heads = [(1, 0), (1, 3)]
    guard = implant_stage2_heads(tgt, src, heads, freeze_implanted=True)
    assert len(guard.implanted_spec) == 2

    hd = 64
    for _, h_idx in heads:
        s0, s1 = h_idx * hd, (h_idx + 1) * hd
        for pname in ("q_proj", "k_proj", "v_proj"):
            src_w = getattr(src.layers[1], pname).weight.data
            tgt_w = getattr(tgt.layers[1], pname).weight.data
            assert torch.equal(tgt_w[s0:s1, :512], src_w[s0:s1, :512])
            assert torch.all(tgt_w[s0:s1, 512:] == 0.0)
        src_ow = src.layers[1].o_proj.weight.data
        tgt_ow = tgt.layers[1].o_proj.weight.data
        assert torch.equal(tgt_ow[:512, s0:s1], src_ow[:512, s0:s1])
        assert torch.all(tgt_ow[512:, s0:s1] == 0.0)

    # Verify frozen mask + enforce_frozen preserves implanted slices bit-exact under AdamW(wd=0.1)
    # while non-implanted head (head 2) updates!
    non_imp_snap = tgt.layers[1].q_proj.weight.data[2 * hd : 3 * hd, :].clone()
    imp_q_snap = tgt.layers[1].q_proj.weight.data[0:hd, :].clone()
    imp_o_snap = tgt.layers[1].o_proj.weight.data[:, 0:hd].clone()

    opt = torch.optim.AdamW(tgt.parameters(), lr=1e-2, weight_decay=0.1)
    x = torch.randint(0, 255, (2, 16), dtype=torch.long)
    for _ in range(2):
        opt.zero_grad()
        loss = tgt(x).pow(2).mean()
        loss.backward()
        # Gradient on implanted head slices must be strictly 0
        assert torch.all(tgt.layers[1].q_proj.weight.grad[0:hd, :] == 0.0)
        assert torch.all(tgt.layers[1].o_proj.weight.grad[:, 0:hd] == 0.0)
        opt.step()
        guard.enforce_frozen()

    assert torch.equal(tgt.layers[1].q_proj.weight.data[0:hd, :], imp_q_snap)
    assert torch.equal(tgt.layers[1].o_proj.weight.data[:, 0:hd], imp_o_snap)
    assert not torch.equal(tgt.layers[1].q_proj.weight.data[2 * hd : 3 * hd, :], non_imp_snap)
    guard.remove()


# ---------------------------------------------------------------------------
# 4. Crystal Symbiosis
# ---------------------------------------------------------------------------

def test_evaluate_crystal_symbiosis() -> None:
    cfg = CompilerConfig(
        n_layers=2, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
        vocab_size=64, max_seq_len=32,
    )
    sl_a = FrozenCompilerSlice(TinyCompilerLM(cfg, init_seed=3), start=0, end=2)
    sl_b = FrozenCompilerSlice(TinyCompilerLM(cfg, init_seed=4), start=0, end=2)
    tasks = {
        "c1a": InContextLinearRegressionTask(d=4, noise_std=0.1),
        "c2": InContextLDSTask(d=4, rho=0.95),
    }
    res = evaluate_crystal_symbiosis(sl_a, sl_b, tasks, device="cpu", dry=True)
    for tk in ("c1a", "c2"):
        assert set(res[tk].keys()) >= {"standalone_a", "standalone_b", "symbiosis_ab", "row_shuffle_ab"}
        assert "symbiosis_gain_pct" in res[tk]


# ---------------------------------------------------------------------------
# 5. SplitBrainDomainGraftModel (Exact Identity at Init & Zero Attention Gradients)
# ---------------------------------------------------------------------------

def test_split_brain_domain_graft_identity_and_zero_attn_grad() -> None:
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(55)
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64,
    )
    hf = LlamaForCausalLM(cfg).eval()
    attn_slice = FrozenHFSlice.from_hf_model(
        hf, start=0, end=2, compute_dtype=torch.float32, zero_mlp=True
    )

    task = InContextLinearRegressionTask(d=4, noise_std=0.1)
    graft = SplitBrainDomainGraftModel(
        attn_slice,
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        loss_kind="mse",
        d_ff=16,
        init_seed=123,
    )

    # 1. Exact identity at step 0 vs pure-attention backbone
    x_emb = torch.randn(2, 10, 32)
    with torch.no_grad():
        y_pure = attn_slice(x_emb).float()
        y_graft = graft.forward_backbone_with_graft(x_emb).float()
    max_diff = float((y_pure - y_graft).abs().max().item())
    assert max_diff < 1e-6, f"Expected step-0 identity, got max_abs_diff={max_diff}"

    # 2. Zero gradients on attention backbone, non-zero on graft & adapters
    batch = task.sample(batch_size=2, length=6, seed=99)
    loss, _ = graft(batch)
    loss.backward()

    for name, p in graft.backbone.named_parameters():
        assert not p.requires_grad, f"Backbone param {name} unexpectedly trainable!"
        assert p.grad is None, f"Backbone param {name} received gradient!"

    # down_proj gets non-zero gradient immediately at step 1
    assert any(
        mlp.down_proj.weight.grad is not None and mlp.down_proj.weight.grad.abs().sum().item() > 0.0
        for mlp in graft.domain_mlps
    )


# ---------------------------------------------------------------------------
# 6. 2x2 Language CPU/ROM Dissociation Evaluator on Dummy LM
# ---------------------------------------------------------------------------

def test_evaluate_language_cpu_rom_2x2_dummy_lm() -> None:
    from transformers import LlamaConfig, LlamaForCausalLM

    assert len(CURATED_ROM_TRIVIA_50) == 50
    for _prompt, ans in CURATED_ROM_TRIVIA_50:
        assert ans.strip().isalpha(), f"Expected alphabetic single-word answer, got {ans!r}"

    torch.manual_seed(77)
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128,
    )
    hf = LlamaForCausalLM(cfg).eval()
    orig_mlp_types = [type(lyr.mlp) for lyr in hf.model.layers]

    res = evaluate_language_cpu_rom_2x2(
        hf,
        tokenizer=None,
        device="cpu",
        attn_only_layer_range=(1, 2),
        n_cpu_items=4,
        seed=14042,
    )

    # Verify original MLPs are cleanly restored (no permanent mutation)
    for lyr, orig_t in zip(hf.model.layers, orig_mlp_types):
        assert type(lyr.mlp) is orig_t
        assert not isinstance(lyr.mlp, _ZeroMLP)

    assert res["layer_range_stripped"] == [1, 2]
    assert res["n_layers_stripped"] == 2
    for arm in ("intact", "attn_only"):
        assert "wikitext_ppl" in res[arm]["rom"]
        assert res[arm]["rom"]["wikitext_ppl"] > 0.0
        assert "top1_acc" in res[arm]["rom"]["trivia"]
        for ck in ("assoc_copy", "sub_cipher", "two_hop_syllogism"):
            assert ck in res[arm]["cpu"]
            assert 0.0 <= res[arm]["cpu"][ck]["top1_acc"] <= 1.0
    assert "ppl_explosion_ratio" in res["dissociation"]


# ---------------------------------------------------------------------------
# 7. End-to-End --dry Smoke Test of exp14_periodic_splitbrain.py
# ---------------------------------------------------------------------------

def test_exp14_cli_dry_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp14_dry_out"
    rc = exp14_main(
        [
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--phases",
            "14a",
            "14b",
            "--dry",
            "--no-evict",
        ]
    )
    assert rc == 0

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["experiment"] == "exp14_periodic_splitbrain"
    assert summary["dry"] is True

    r14a = summary["results"]["14a"]
    assert set(r14a["four_primitive"].keys()) == {
        "dense_4prim",
        "moe_learned_4prim",
        "moe_frozen_router_4prim",
    }
    assert "ar_assoc_d1024_unseeded" in r14a["seeded_epitaxy"]
    assert "ar_assoc_d1024_seeded" in r14a["seeded_epitaxy"]
    assert set(r14a["crystal_symbiosis"].keys()) == {"c1a", "c2", "p2"}

    r14b = summary["results"]["14b"]
    assert set(r14b["language_cpu_rom_2x2"].keys()) == {"olmoe_1b_7b", "qwen25_7b"}
    assert set(r14b["split_brain_graft"].keys()) == {"p2", "t1_billiards", "t2_friction"}

    # Verify --resume reloads dense_4prim & moe_learned_4prim ckpts when crystal_symbiosis.json is missing
    symb_file = out_dir / "phase14a" / "crystal_symbiosis.json"
    assert symb_file.is_file()
    symb_file.unlink()
    rc2 = exp14_main(
        [
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--phases",
            "14a",
            "--resume",
            "--dry",
            "--no-evict",
        ]
    )
    assert rc2 == 0
    assert symb_file.is_file()
