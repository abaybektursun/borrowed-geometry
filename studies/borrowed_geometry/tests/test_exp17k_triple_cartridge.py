"""Gate-2 unit tests for Exp 17K (3-Cartridge Composable Computer + O(1) Counterfactual Hot-Swap)."""
from __future__ import annotations

import json
from pathlib import Path

from studies.borrowed_geometry.experiments.exp17f_goodfire_math_logic import (
    build_goodfire_benchmark_suite,
)
from studies.borrowed_geometry.experiments.exp17i_dual_cartridge_alu_rom import (
    build_disjoint_alu_train_and_hard_negatives,
    build_rom_and_hybrid_suite,
)
from studies.borrowed_geometry.experiments.exp17k_triple_cartridge_hotswap import (
    _count_base10_borrows,
    build_disjoint_sub_suite,
    build_rom_v2_and_hybrids,
    main,
)


def test_borrow_counter_and_zero_leakage_suites() -> None:
    assert _count_base10_borrows(58, 23) == 0
    assert _count_base10_borrows(74, 19) == 1
    assert _count_base10_borrows(813, 267) == 2
    assert _count_base10_borrows(500, 123) == 2

    suite = build_goodfire_benchmark_suite(None, 256, n_logic=6, n_openbook=6, n_arith=20, n_trivia=10, seed=142)
    rom_v1 = build_rom_and_hybrid_suite(None, 256, suite["arith_eval_pairs"], n_city=25, n_vault=25, seed=17900)
    alu_add = build_disjoint_alu_train_and_hard_negatives(
        None, 256, suite["arith_eval_pairs"], rom_v1["hybrid_pairs"], seed=17910
    )
    forb_add = set(tuple(p) for p in alu_add["alu_train_pairs"])
    for k in ("arith_add2_nocarry", "arith_add2_carry", "arith_add3_nocarry", "arith_add3_multicarry"):
        forb_add.update(suite["arith_eval_pairs"].get(k, []))

    rom_v2 = build_rom_v2_and_hybrids(None, 256, rom_v1, forb_add, seed=17940)
    sub_data = build_disjoint_sub_suite(
        None, 256, rom_v2["all_hybrid_sub_pairs"], alu_add["alu_train_items"], suite["arith_eval_pairs"], seed=17930
    )

    # Zero overlap across v1/v2 cities, codes, add train/eval/hybrid, and sub train/eval/hybrid!
    assert {c for _, c in rom_v1["city_facts"]}.isdisjoint({c for _, c in rom_v2["city_facts_v2"]})
    assert {c for _, c in rom_v1["vault_facts"]}.isdisjoint({c for _, c in rom_v2["vault_facts_v2"]})
    assert set(tuple(p) for p in rom_v2["hybrid_v2_add_pairs"]).isdisjoint(forb_add)
    assert set(tuple(p) for p in sub_data["sub_train_pairs"]).isdisjoint(set(tuple(p) for p in sub_data["sub_eval_pairs"]))
    assert set(tuple(p) for p in sub_data["sub_train_pairs"]).isdisjoint(rom_v2["all_hybrid_sub_pairs"])
    assert len(rom_v2["hybrid_v1_sub"]) == 50
    assert len(rom_v2["hybrid_v2_add"]) == 50
    assert len(rom_v2["hybrid_v2_sub"]) == 50


def test_exp17k_dry_end_to_end_and_bit_exact_unplug(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp17k_dry"
    rc = main(["--out-dir", str(out_dir), "--dry", "--device", "cpu"])
    assert rc == 0
    s = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert s["unplugged_max_abs_logit_diff"] == 0.0
    assert s["base_cpu_sha256_verified"] is True
    assert set(s["conditions"].keys()) == {
        "cond0_unplugged",
        "cond1_sub_only",
        "cond2_dual_alu",
        "cond3_triple_v1",
        "cond4_triple_v2_hotswap",
    }
    assert set(s["triple_tomography"].keys()) >= {"alu_sub", "rom_v2", "alu_add", "selectivity_summary"}
    # Resume check
    rc2 = main(["--out-dir", str(out_dir), "--dry", "--device", "cpu", "--resume"])
    assert rc2 == 0
