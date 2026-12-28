"""Gate-2 CPU unit tests for Exp 17G (Qwen3-30B-A3B L36..39 Arithmetic ALU Surgery)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from studies.borrowed_geometry.experiments.exp17g_moe_alu_surgery import (
    DryMoeBlock,
    SurgicalExpertMaskMoeWrapper,
    main,
)


def test_surgical_expert_mask_wrapper_exact_intact_zero_and_subset():
    torch.manual_seed(0)
    moe = DryMoeBlock(hidden_size=32, ffn_size=16, num_experts=8, top_k=2).eval()
    x = torch.randn(2, 6, 32)
    ref = moe(x)

    w = SurgicalExpertMaskMoeWrapper(moe, num_experts=8, top_k=2).eval()
    # Intact mode must be bit-exact
    assert torch.allclose(w(x), ref, atol=1e-6)

    # Zero-all mode must be exact zeros
    w.set_mode(zero_all=True)
    assert torch.equal(w(x), torch.zeros_like(x))

    # Subset mask keeping all experts == intact; keeping disjoint subsets sums to intact!
    w.set_mode(zero_all=False, keep_indices=[0, 1, 2, 3])
    y_a = w(x)
    w.set_mode(zero_all=False, keep_indices=[4, 5, 6, 7])
    y_b = w(x)
    assert torch.allclose(y_a + y_b, ref, atol=1e-5), "Post-routing expert masking failed linearity!"

    # Router tomography recording on tail tokens
    w.set_mode(zero_all=False, keep_indices=None)
    w.reset_stats()
    w.record_stats = True
    w.record_tail_tokens = 2
    _ = w(x)
    assert w.n_recorded_tokens == 4  # B=2 x tail=2
    assert abs(float(w.gate_mass.sum().item()) - 4.0) < 1e-4  # normalized top-k weights sum to 1/token


def test_surgical_wrapper_parity_on_real_hf_qwen3_moe_block():
    from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

    torch.manual_seed(1)
    cfg = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        norm_topk_prob=True,
    )
    blk = Qwen3MoeSparseMoeBlock(cfg).eval()
    # Initialize fused expert weights non-zero (HF initializes some to 0 before pretrain)
    with torch.no_grad():
        for p in blk.parameters():
            p.normal_(0.0, 0.1)
    x = torch.randn(2, 5, 32)
    ref = blk(x)
    if isinstance(ref, tuple):
        ref = ref[0]

    w = SurgicalExpertMaskMoeWrapper(blk, num_experts=8, top_k=2).eval()
    assert torch.allclose(w(x), ref, atol=1e-5), "HF Qwen3Moe intact parity failed!"
    w.set_mode(zero_all=False, keep_indices=[0, 1, 2, 3])
    ya = w(x)
    w.set_mode(zero_all=False, keep_indices=[4, 5, 6, 7])
    yb = w(x)
    assert torch.allclose(ya + yb, ref, atol=1e-5), "HF Qwen3Moe subset linearity failed!"


def test_exp17g_dry_end_to_end_all_4_parts(tmp_path: Path):
    out_dir = tmp_path / "exp17g_dry"
    rc = main(["--out-dir", str(out_dir), "--dry", "--device", "cpu"])
    assert rc == 0
    s = json.loads((out_dir / "summary.json").read_text())
    assert len(s["part1_logit_lens"]["arith_add3_multicarry"]["p_gold_by_layer"]) == 8
    assert "2" in s["part2_surgical_lobotomy"]["arith_excess"]
    assert "4" in s["part3_core_restoration"]["arith_excess"]
    assert "4" in s["part3_core_restoration"]["arith_mass"]
    assert s["part4_alu_cartridge"]["unplugged_max_abs_logit_diff"] == 0.0
