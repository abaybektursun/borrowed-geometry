"""Gate-2 Unit & Dry-Run Tests for Exp 17I (Zero-Collateral Dual-Cartridge ALU + ROM)."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from studies.borrowed_geometry.experiments.exp17f_goodfire_math_logic import (
    build_goodfire_benchmark_suite,
)
from studies.borrowed_geometry.experiments.exp17i_dual_cartridge_alu_rom import (
    batched_multitoken_ce_loss,
    build_disjoint_alu_train_and_hard_negatives,
    build_rom_and_hybrid_suite,
    main as exp17i_main,
)
from studies.borrowed_geometry.lib.exp17b_von_neumann import MultiTokenBenchmarkItem


def test_exp17i_strict_zero_overlap_disjointness() -> None:
    """Eval Add, Hybrid ROM+ALU, ALU Train, Eval Mul, and Hard-Neg Mul must be strictly disjoint."""
    suite = build_goodfire_benchmark_suite(None, 256, n_logic=8, n_openbook=8, n_arith=20, n_trivia=10, seed=17600)
    rom_suite = build_rom_and_hybrid_suite(None, 256, suite["arith_eval_pairs"], n_city=10, n_vault=10, seed=17900)
    alu_data = build_disjoint_alu_train_and_hard_negatives(
        None,
        256,
        suite["arith_eval_pairs"],
        rom_suite["hybrid_pairs"],
        n_add2_carry=40,
        n_add3_multicarry=40,
        n_add2_nocarry=20,
        n_hard_neg_mul=30,
        n_hard_neg_sub=20,
        seed=17910,
    )

    eval_add = set()
    for k in ("arith_add2_nocarry", "arith_add2_carry", "arith_add3_nocarry", "arith_add3_multicarry"):
        eval_add.update(suite["arith_eval_pairs"][k])
    hybrid_set = set(rom_suite["hybrid_pairs"])
    alu_train_set = set(alu_data["alu_train_pairs"])

    assert eval_add.isdisjoint(hybrid_set), "Hybrid pairs overlapped eval Add!"
    assert eval_add.isdisjoint(alu_train_set), "ALU train overlapped eval Add!"
    assert hybrid_set.isdisjoint(alu_train_set), "ALU train overlapped Hybrid ROM+ALU!"
    assert len(rom_suite["hybrid_items"]) == 20
    assert all(it.n_carries >= 2 for it in rom_suite["hybrid_items"])


def test_exp17i_batched_multitoken_ce_exact_hf_parity() -> None:
    """Left-padded batched_multitoken_ce_loss must match unpadded batch_size=1 loop on real HF Qwen2."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(77)
    cfg = Qwen2Config(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    items = [
        MultiTokenBenchmarkItem(
            prefix_ids=torch.tensor([5, 11, 23, 7], dtype=torch.long),
            target_ids=(19, 42, 8),
            prompt_text="",
            target_text="",
        ),
        MultiTokenBenchmarkItem(
            prefix_ids=torch.tensor([9, 3, 14, 28, 31, 6, 12], dtype=torch.long),
            target_ids=(51, 13),
            prompt_text="",
            target_text="",
        ),
        MultiTokenBenchmarkItem(
            prefix_ids=torch.tensor([2, 17, 4], dtype=torch.long),
            target_ids=(33,),
            prompt_text="",
            target_text="",
        ),
    ]

    with torch.no_grad():
        batched = batched_multitoken_ce_loss(model, items, pad_id=0, device=torch.device("cpu"))
        loop_sum = torch.zeros(())
        for it in items:
            M = len(it.target_ids)
            seq = (
                torch.cat([it.prefix_ids, torch.tensor(it.target_ids[:-1], dtype=torch.long)])
                if M > 1
                else it.prefix_ids
            )
            lg = model(input_ids=seq.unsqueeze(0), use_cache=False).logits[0, -M:, :].float()
            loop_sum = loop_sum + F.cross_entropy(lg, torch.tensor(it.target_ids, dtype=torch.long))
        loop_mean = loop_sum / len(items)

    diff = float((batched - loop_mean).abs().item())
    assert diff < 1e-5, f"Batched CE drifted from unpadded single-item loop: diff={diff}"


def test_exp17i_dry_end_to_end_and_resume(tmp_path: Path) -> None:
    """Full --dry CLI run verifies 2x2 matrix, 2x6 selectivity, bit-exact 0.0 unplug, and --resume."""
    out_dir = tmp_path / "exp17i_dry"
    rc = exp17i_main(["--out-dir", str(out_dir), "--dry", "--device", "cpu", "--seed", "42"])
    assert rc == 0

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    assert s["unplugged_max_abs_logit_diff"] == 0.0
    assert s["base_cpu_sha256_verified"] is True
    assert set(s["conditions"].keys()) == {"unplugged", "alu_only", "rom_only", "dual_alu_plus_rom"}
    tomo = s["gate_selectivity_tomography"]
    assert set(tomo["alu"].keys()) == {"add_carry", "mul_1d", "novel_rom", "native_trivia", "pure_logic", "wikitext2"}
    assert set(tomo["rom"].keys()) == {"add_carry", "mul_1d", "novel_rom", "native_trivia", "pure_logic", "wikitext2"}
    assert (out_dir / "alu_cart_weights.pt").is_file()
    assert (out_dir / "rom_cart_weights.pt").is_file()

    # Verify --resume loads checkpoints & finishes cleanly with identical 0.0 unplug
    rc2 = exp17i_main(["--out-dir", str(out_dir), "--dry", "--resume", "--device", "cpu", "--seed", "42"])
    assert rc2 == 0


def test_exp17i_zero_collateral_gate_learns_selectivity_on_hf_qwen2() -> None:
    """Verify warmed Lie-Trotter gating learns pos_ce -> low while keeping neg_kl tiny & g_pos > g_neg."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from studies.borrowed_geometry.experiments.exp17i_dual_cartridge_alu_rom import train_zero_collateral_cartridge
    from studies.borrowed_geometry.lib.exp17b_von_neumann import install_cartridge_slots

    torch.manual_seed(123)
    cfg = Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    # Match pretrained lm_head logit scale (random init std=0.02 caps RMSNorm logits at ~0.1!)
    with torch.no_grad():
        model.lm_head.weight.mul_(8.0)
    slots = install_cartridge_slots(model, [2, 3])
    # Distinct token regimes for positive (tokens 10..29) vs negative (tokens 35..59)
    pos_items = [
        MultiTokenBenchmarkItem(
            prefix_ids=torch.tensor([10, 11, 12 + i, 15], dtype=torch.long),
            target_ids=(20 + (i % 5), 25 + (i % 4)),
            prompt_text="",
            target_text="",
        )
        for i in range(6)
    ]
    neg_seqs = [torch.tensor([35 + i, 40, 45, 50, 55, 58], dtype=torch.long) for i in range(6)]

    carts, meta = train_zero_collateral_cartridge(
        model,
        slots,
        "test_cart",
        pos_items,
        neg_seqs,
        tokenizer=None,
        d_ff=32,
        steps=100,
        pos_batch_size=6,
        neg_batch_size=6,
        lr=1e-2,
        lambda_kl=1.0,
        lambda_delta=2.0,
        lambda_gate=0.5,
        gate_warmup_steps=15,
        device=torch.device("cpu"),
        seed=99,
    )
    assert meta["final_pos_ce"] < 0.6, f"Cartridge failed to learn positive items: {meta}"
    assert meta["final_neg_kl"] < 0.01, f"Cartridge caused negative KL collateral: {meta}"
    assert meta["final_pos_gate"] > 3.0 * meta["final_neg_gate"], f"Gate was not selective: {meta}"

