"""Gate-2 CPU unit tests for Exp 17F (Goodfire Math vs Logic 0%-MLP Dissociation & Carry Cartridge)."""
from __future__ import annotations

import json
from pathlib import Path

from studies.borrowed_geometry.experiments.exp17f_goodfire_math_logic import (
    _DEMO_ADD2,
    _DEMO_ADD3,
    _DEMO_MUL1,
    _count_base10_carries,
    _score_item_logits,
    build_disjoint_carry_cartridge_train_items,
    build_goodfire_benchmark_suite,
    main,
)


def test_score_item_logits_with_real_tokenizer_interface():
    import torch

    class _StubTok:
        def decode(self, ids, skip_special_tokens=False):
            return {0: " Paris", 1: " __", 2: "42"}[int(ids[0])]

    logits_blank = torch.tensor([[-5.0, 10.0, -5.0]])
    exact, first_ok, _, is_blank = _score_item_logits(logits_blank, (0,), _StubTok())
    assert not exact and not first_ok and is_blank is True

    logits_ok = torch.tensor([[10.0, -5.0, -5.0]])
    exact2, first_ok2, _, is_blank2 = _score_item_logits(logits_ok, (0,), _StubTok())
    assert exact2 and first_ok2 and is_blank2 is False


def test_arithmetic_carry_stratification_and_zero_overlap():
    suite = build_goodfire_benchmark_suite(None, 256, n_logic=8, n_openbook=8, n_arith=50, n_trivia=20, seed=17600)
    ap = suite["arith_eval_pairs"]

    # Output length matching + exact carry counts
    for a, b in ap["arith_add2_nocarry"]:
        assert 10 <= a + b <= 99 and _count_base10_carries(a, b) == 0
        assert (a, b) not in set(_DEMO_ADD2)
    for a, b in ap["arith_add2_carry"]:
        assert 10 <= a + b <= 99 and _count_base10_carries(a, b) == 1
        assert (a, b) not in set(_DEMO_ADD2)
    for a, b in ap["arith_add3_nocarry"]:
        assert 100 <= a + b <= 999 and _count_base10_carries(a, b) == 0
        assert (a, b) not in set(_DEMO_ADD3)
    for a, b in ap["arith_add3_multicarry"]:
        assert 100 <= a + b <= 999 and _count_base10_carries(a, b) >= 2
        assert (a, b) not in set(_DEMO_ADD3)
    for a, b in ap["arith_mul_1d_table"]:
        assert 2 <= a <= 9 and 2 <= b <= 9 and (a, b) not in set(_DEMO_MUL1)

    # Zero overlap between eval items and carry cartridge training items
    train_items = build_disjoint_carry_cartridge_train_items(None, 256, ap, n_add2_carry=40, n_add3_multicarry=40, n_add2_nocarry=20)
    eval_prompts = {
        it.prompt_text
        for k in ("arith_add2_nocarry", "arith_add2_carry", "arith_add3_nocarry", "arith_add3_multicarry")
        for it in suite["benchmarks"][k]
    }
    train_prompts = {it.prompt_text for it in train_items}
    assert eval_prompts.isdisjoint(train_prompts), "Carry cartridge training leaked into eval!"


def test_exp17f_dry_both_phases_and_exact_zero_unplug(tmp_path: Path):
    out_dir = tmp_path / "exp17f_dry"
    rc = main(["--out-dir", str(out_dir), "--dry", "--device", "cpu"])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text())
    assert "qwen25_goodfire" in summary["phases"]
    assert "qwen3_30b_goodfire" in summary["phases"]

    q25 = summary["phases"]["qwen25_goodfire"]["configs"]
    for k in (
        "intact",
        "L10_17_raw",
        "L10_17_rung1_rmsnorm",
        "L10_17_rung2_bias",
        "L10_17_carry_cartridge_plugged",
        "L10_17_carry_cartridge_unplugged",
        "L10_17_rowshuffle",
    ):
        assert k in q25
    assert q25["L10_17_carry_cartridge_unplugged"]["exact_zero_diff"] is True
    assert q25["L10_17_carry_cartridge_unplugged"]["max_abs_logit_diff"] == 0.0

    # Verify all 6 regime keys present
    reg = q25["intact"]["regime_summary"]
    for rk in ("pure_logic", "open_book_qa", "arith_no_carry", "arith_with_carry", "arith_mul_table", "closed_book_trivia"):
        assert rk in reg

    q30 = summary["phases"]["qwen3_30b_goodfire"]["configs"]
    assert "K0_intact" in q30 and q30["K0_intact"]["streamed"] is True
    assert "K32_sym" in q30 and "row_shuffle_K24" in q30
