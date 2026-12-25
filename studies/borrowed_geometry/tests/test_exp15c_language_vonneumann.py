"""Unit & smoke tests for Experiment 15C (Zero-Knowledge Calibration Ladder & von Neumann ROM Cartridge)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch
import torch.nn as nn

from studies.borrowed_geometry.experiments.exp15c_language_vonneumann import (
    _DryCausalLM,
    main as exp15c_cli_main,
)
from studies.borrowed_geometry.lib.exp14_periodic_splitbrain import CURATED_ROM_TRIVIA_50
from studies.borrowed_geometry.lib.exp15c_language_vonneumann import (
    HotSwappableCartridgeSlot,
    StrictlyLinearBridgeMLP,
    SwiGLURomCartridge,
    _build_novel_rom_facts_and_hybrid_2hop,
    _train_on_items,
    build_bpe_clean_cpu_suite,
    extract_bpe_clean_symbol_pools,
    run_calibration_ladder,
    run_von_neumann_rom_cartridge,
)


# ---------------------------------------------------------------------------
# Mock BPE Tokenizer (includes intentional BPE boundary-merge traps)
# ---------------------------------------------------------------------------

class _MockBPETokenizer:
    """Minimal deterministic tokenizer simulating space-prefixed BPE words + boundary traps."""

    def __init__(self, n_clean_words: int = 120):
        self.bos_token_id = 0
        self.eos_token_id = 1
        self.pad_token_id = 2
        self.unk_token_id = 3
        self.all_special_ids = [0, 1, 2, 3]

        self.id_to_str: dict[int, str] = {
            0: "<bos>",
            1: "<eos>",
            2: "<pad>",
            3: "<unk>",
            4: " ->",
            5: " =>",
            6: "\n",
            7: "maps to",
            8: "Rule:",
            9: "Answer:",
            10: " Yes",
            11: " No",
            12: " implies",
            13: " Fact:",
            14: " is",
            15: " true.",
            16: " false.",
            17: " Contradiction?",
            18: "Fact:",
            19: ".",
            20: " Answer:",
            21: " maps to",
            # Intentional traps:
            22: " Paris",       # trivia answer -> must be excluded
            23: "nospace",     # no leading space -> must be excluded
            24: " mergeword",  # boundary-merge trap after " ->" -> must be excluded
            25: " -> mergeword",  # merged token
            26: "\n ",          # byte-level BPE ĊĠ merge trap!
        }
        self.newline_space_merge_id = 26
        nxt = 27
        for i in range(n_clean_words):
            # Pure ASCII alphabetic 5-letter nonce words: aaaaa, aaaab, ...
            w = []
            v = i
            for _ in range(5):
                w.append(chr(ord("a") + (v % 26)))
                v //= 26
            word = " " + "".join(reversed(w))
            self.id_to_str[nxt] = word
            nxt += 1

        self.str_to_id: dict[str, int] = {s: i for i, s in self.id_to_str.items()}
        self._sorted_strs = sorted(self.str_to_id.keys(), key=len, reverse=True)

    def __len__(self) -> int:
        return len(self.id_to_str)

    def decode(self, ids: list[int], clean_up_tokenization_spaces: bool = False) -> str:
        del clean_up_tokenization_spaces
        return "".join(self.id_to_str.get(int(i), "") for i in ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = [self.bos_token_id] if add_special_tokens else []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for s in self._sorted_strs:
                if s and text.startswith(s, i):
                    out.append(self.str_to_id[s])
                    i += len(s)
                    matched = True
                    break
            if not matched:
                out.append(self.unk_token_id)
                i += 1
        return out

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        add_special_tokens: bool = True,
    ) -> dict[str, Any]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_bpe_clean_pool_disjointness_and_boundary_filter() -> None:
    tok = _MockBPETokenizer(n_clean_words=120)
    pools = extract_bpe_clean_symbol_pools(
        tok, vocab_size=len(tok), n_cal=30, n_eval=30, n_cartridge=36, seed=15042
    )
    assert pools["bpe_verified"] is True
    cal_set = set(pools["cal_ids"])
    eval_set = set(pools["eval_ids"])
    cart_set = set(pools["cartridge_ids"])

    assert len(cal_set) == 30
    assert len(eval_set) == 30
    assert len(cart_set) == 36
    assert cal_set.isdisjoint(eval_set)
    assert cal_set.isdisjoint(cart_set)
    assert eval_set.isdisjoint(cart_set)

    # Verify traps were strictly rejected
    all_selected = cal_set | eval_set | cart_set
    for trap_id in (10, 11, 22, 23, 24, 25, 26):
        assert trap_id not in all_selected

    # Verify every accepted token roundtrips cleanly after all task prefixes
    arrow = tok.encode(" ->", add_special_tokens=False)
    darrow = tok.encode(" =>", add_special_tokens=False)
    rule = tok.encode("Rule:", add_special_tokens=False)
    fact = tok.encode("Fact:", add_special_tokens=False)
    for word, tid in pools["cal_pool"] + pools["eval_pool"] + pools["cartridge_pool"]:
        assert tok.decode([tid]) == " " + word
        assert tok.encode(" -> " + word, add_special_tokens=False) == [*arrow, tid]
        assert tok.encode(" => " + word, add_special_tokens=False) == [*darrow, tid]
        assert tok.encode("Rule: " + word, add_special_tokens=False) == [*rule, tid]
        assert tok.encode("Fact: " + word, add_special_tokens=False) == [*fact, tid]
        assert tok.encode(f"Rule: {word} {word}", add_special_tokens=False) == [*rule, tid, tid]

    # Also test tokenizer-free fallback disjointness
    pools_none = extract_bpe_clean_symbol_pools(
        None, vocab_size=128, n_cal=24, n_eval=24, n_cartridge=30, seed=15042
    )
    assert pools_none["bpe_verified"] is False
    assert set(pools_none["cal_ids"]).isdisjoint(pools_none["eval_ids"])
    assert set(pools_none["cal_ids"]).isdisjoint(pools_none["cartridge_ids"])
    assert set(pools_none["eval_ids"]).isdisjoint(pools_none["cartridge_ids"])


def test_cpu_suite_tasks_and_trivia_finiteness() -> None:
    tok = _MockBPETokenizer(n_clean_words=120)
    suite = build_bpe_clean_cpu_suite(
        tok,
        vocab_size=len(tok),
        n_items=12,
        n_cal_pool=30,
        n_eval_pool=30,
        n_cartridge_pool=36,
        seed=15042,
    )
    expected_tasks = {"assoc_copy", "sub_cipher", "two_hop_syllogism", "in_context_contradiction"}
    assert set(suite["cal_tasks"].keys()) == expected_tasks
    assert set(suite["eval_tasks"].keys()) == expected_tasks

    for split in ("cal_tasks", "eval_tasks"):
        for tname in expected_tasks:
            items = suite[split][tname]
            assert len(items) == 12
            for it in items:
                assert it.prefix_ids.ndim == 1 and it.prefix_ids.numel() >= 4
                assert 0 <= it.target_id < len(tok)
                assert it.target_id in it.candidate_ids

    # Contradiction task must be balanced 50/50 Yes vs No
    yes_id = suite["pools"]["yes_id"]
    no_id = suite["pools"]["no_id"]
    eval_contra = suite["eval_tasks"]["in_context_contradiction"]
    n_yes = sum(1 for it in eval_contra if it.target_id == yes_id)
    n_no = sum(1 for it in eval_contra if it.target_id == no_id)
    assert n_yes == 6 and n_no == 6

    # Disjointness of targets between cal_tasks and eval_tasks on the 3 nonce-symbol tasks
    for tname in ("assoc_copy", "sub_cipher", "two_hop_syllogism"):
        cal_targets = {it.target_id for it in suite["cal_tasks"][tname]}
        eval_targets = {it.target_id for it in suite["eval_tasks"][tname]}
        assert cal_targets.isdisjoint(eval_targets)

    # CURATED_ROM_TRIVIA_50 should be tokenized cleanly
    assert len(suite["rom_trivia"]) == len(CURATED_ROM_TRIVIA_50)
    assert len(suite["ppl_chunks"]) >= 1


def test_multiline_prompt_no_newline_space_bpe_merge() -> None:
    """Verify byte-level BPE '\\n ' (ĊĠ) merge NEVER fires and token IDs match across all lines."""
    tok = _MockBPETokenizer(n_clean_words=120)
    suite = build_bpe_clean_cpu_suite(
        tok,
        vocab_size=len(tok),
        n_items=8,
        n_cal_pool=30,
        n_eval_pool=30,
        n_cartridge_pool=36,
        seed=15042,
    )
    vn_data = _build_novel_rom_facts_and_hybrid_2hop(
        suite["pools"]["cartridge_pool"], tok, n_facts=8, seed=15300
    )

    merge_id = tok.newline_space_merge_id
    unk_id = tok.unk_token_id
    eval_id_set = set(suite["pools"]["eval_ids"])

    # Check all 4 CPU tasks: zero '\n ' merges, zero <unk>, and every line's symbols match pool IDs
    for tname in ("assoc_copy", "sub_cipher", "two_hop_syllogism", "in_context_contradiction"):
        for it in suite["eval_tasks"][tname]:
            ids = it.prefix_ids.tolist()
            assert merge_id not in ids, f"Found merged '\\n ' token in {tname}"
            assert unk_id not in ids, f"Found <unk> token in {tname}"
            if tname in ("assoc_copy", "sub_cipher", "two_hop_syllogism"):
                # Every candidate symbol must appear intact in the prompt token IDs
                # (for sub_cipher / two_hop / assoc_copy, all in-context symbols are in eval_id_set)
                present_syms = [x for x in ids if x in eval_id_set]
                assert len(present_syms) >= 4
                # Specifically verify the target symbol (which appears on an earlier line) matches its exact ID
                assert it.target_id in ids, f"Target ID {it.target_id} missing from multi-line prompt in {tname}"
                # Verify query line (last line after final '\n') also contains exact pool symbol IDs
                last_nl = len(ids) - 1 - ids[::-1].index(tok.str_to_id["\n"])
                query_line_ids = ids[last_nl + 1 :]
                assert any(x in eval_id_set for x in query_line_ids), (
                    f"Query line in {tname} lost symbol token IDs after '\\n'"
                )

    # Check hybrid_2hop and hybrid_2hop_fact_cued
    cart_id_set = set(suite["pools"]["cartridge_ids"])
    for key in ("hybrid_2hop_items", "hybrid_2hop_fact_cued_items"):
        for it in vn_data[key]:
            ids = it.prefix_ids.tolist()
            assert merge_id not in ids, f"Found merged '\\n ' token in {key}"
            assert unk_id not in ids, f"Found <unk> token in {key}"
            assert it.target_id in ids, f"Target C_q ID missing from {key} multi-line prompt"
            last_nl = len(ids) - 1 - ids[::-1].index(tok.str_to_id["\n"])
            query_line_ids = ids[last_nl + 1 :]
            assert any(x in cart_id_set for x in query_line_ids), (
                f"Query line in {key} lost A_q token ID after '\\n'"
            )


def test_bf16_rmsnorm_updates_under_train_on_items() -> None:
    """Verify bfloat16 RMSNorm weights (ULP=0.0078 at 1.0) actually update at lr=3e-3 via fp32 master weights."""
    torch.manual_seed(15042)
    model = _DryCausalLM(vocab_size=64, hidden_size=32, n_layers=2, ffn_size=64).to(dtype=torch.bfloat16)
    for p in model.parameters():
        p.requires_grad_(False)

    # Unfreeze ONLY final RMSNorm weight (bf16, initialized to 1.0)
    norm_w = model.model.norm.weight
    assert norm_w.dtype == torch.bfloat16
    assert torch.all(norm_w == 1.0)
    norm_w.requires_grad_(True)
    before = norm_w.detach().clone()

    suite = build_bpe_clean_cpu_suite(None, vocab_size=64, n_items=4, n_cal_pool=12, n_eval_pool=12, n_cartridge_pool=12, seed=15042)
    _train_on_items(
        model,
        [norm_w],
        suite["cal_tasks"]["assoc_copy"],
        device=torch.device("cpu"),
        steps=10,
        batch_size=2,
        lr=3e-3,
        weight_decay=0.0,
        seed=15042,
    )

    assert norm_w.dtype == torch.bfloat16
    max_delta = float((norm_w.float() - before.float()).abs().max().item())
    assert max_delta > 0.0, "bf16 RMSNorm weight underflowed to zero update at lr=3e-3!"


def test_calibration_ladder_freezing_and_rungs() -> None:
    torch.manual_seed(15042)
    model = _DryCausalLM(vocab_size=128, hidden_size=32, n_layers=4, ffn_size=64)
    suite = build_bpe_clean_cpu_suite(
        None,
        vocab_size=128,
        n_items=6,
        n_cal_pool=24,
        n_eval_pool=24,
        n_cartridge_pool=30,
        seed=15042,
    )

    # Snapshot every parameter BEFORE ladder
    before_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    res = run_calibration_ladder(
        model,
        None,
        suite,
        device="cpu",
        layer_range=(0, 3),
        steps=4,
        batch_size=2,
        lr=1e-2,
        rank=4,
        seed=15042,
        return_rung3_state=True,
    )

    assert res["frozen_core_verified"] is True
    assert res["rung0_zero_param_cosine"]["trainable_params"] == 0
    assert res["rung1_rmsnorm_bias"]["trainable_params"] > 0
    assert res["rung2_readout_bridge"]["trainable_params"] > res["rung1_rmsnorm_bias"]["trainable_params"]
    assert res["rung3_linear_bridges"]["trainable_params"] > 0
    assert res["rung4a_row_shuffle_kill_switch"]["n_attn_linears_shuffled"] == 4 * 4  # 4 layers x (q,k,v,o)
    assert res["rung4b_keep_l0_mlp_control"]["kept_mlp_layer"] == 0
    assert "_rung3_state" in res

    # Verify StrictlyLinearBridgeMLP has no nonlinearity submodules
    br = StrictlyLinearBridgeMLP(32, rank=4)
    for mod in br.modules():
        assert not isinstance(mod, (nn.SiLU, nn.GELU, nn.ReLU))

    # Verify ALL metrics are finite
    for key in (
        "intact",
        "raw_attn_only",
    ):
        assert math.isfinite(res[key]["cpu"]["mean_top1_acc"])
        assert math.isfinite(res[key]["rom"]["wikitext_ppl"])
    for rkey in (
        "rung1_rmsnorm_bias",
        "rung2_readout_bridge",
        "rung3_linear_bridges",
        "rung4a_row_shuffle_kill_switch",
        "rung4b_keep_l0_mlp_control",
    ):
        assert math.isfinite(res[rkey]["eval"]["cpu"]["mean_top1_acc"])
        assert math.isfinite(res[rkey]["eval"]["rom"]["trivia"]["mean_nll"])
        assert math.isfinite(res[rkey]["eval"]["rom"]["wikitext_ppl"])

    # Verify exact bit-identical restoration of ENTIRE model (attention, W_E, W_U, MLPs, norms)
    after_sd = model.state_dict()
    assert set(before_sd.keys()) == set(after_sd.keys())
    for k in before_sd:
        assert torch.equal(before_sd[k], after_sd[k]), f"Parameter {k} was not restored bit-identically"
    for p in model.parameters():
        assert p.grad is None


def test_von_neumann_cartridge_exact_unplug_and_freezing() -> None:
    torch.manual_seed(15300)
    model = _DryCausalLM(vocab_size=128, hidden_size=32, n_layers=4, ffn_size=64)
    suite = build_bpe_clean_cpu_suite(
        None,
        vocab_size=128,
        n_items=6,
        n_cal_pool=24,
        n_eval_pool=24,
        n_cartridge_pool=30,
        seed=15300,
    )

    ladder_res = run_calibration_ladder(
        model,
        None,
        suite,
        device="cpu",
        layer_range=(0, 3),
        steps=3,
        batch_size=2,
        lr=1e-2,
        rank=4,
        seed=15300,
        return_rung3_state=True,
    )
    rung3_state = ladder_res["_rung3_state"]
    before_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    vn_res = run_von_neumann_rom_cartridge(
        model,
        None,
        suite,
        rung3_state,
        device="cpu",
        cartridge_layers=(1, 2),
        d_ff=32,
        n_facts=6,
        steps=25,
        batch_size=6,
        lr=2e-2,
        seed=15300,
    )

    assert vn_res["frozen_cpu_verified"] is True
    assert vn_res["exact_bit_identical_unplug"] is True
    assert vn_res["unplug_max_abs_logit_diff"] == 0.0
    assert vn_res["deltas"]["cpu_forgetting_after_unplug"] == 0.0
    assert vn_res["train"]["loss_last"] < vn_res["train"]["loss_first"]

    # Verify HotSwappableCartridgeSlot zero-init identity at step 0
    base_br = StrictlyLinearBridgeMLP(32, rank=4)
    slot = HotSwappableCartridgeSlot(base_br, cartridge=SwiGLURomCartridge(32, d_ff=16))
    x = torch.randn(1, 5, 32)
    assert torch.allclose(slot(x), base_br(x), atol=0.0, rtol=0.0)

    # Verify exact restoration of original intact model
    after_sd = model.state_dict()
    for k in before_sd:
        assert torch.equal(before_sd[k], after_sd[k]), f"Parameter {k} mutated after von_neumann"


def test_exp15c_cli_dry_end_to_end(tmp_path: Path) -> None:
    rc = exp15c_cli_main(
        [
            "--out-dir",
            str(tmp_path),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--dry",
        ]
    )
    assert rc == 0

    for fname in (
        "olmoe_ladder.json",
        "qwen_ladder.json",
        "von_neumann.json",
        "summary.json",
        "olmoe_rung3_state.pt",
    ):
        assert (tmp_path / fname).is_file(), f"Missing expected output {fname}"

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["experiment"] == "exp15c_language_vonneumann"
    assert set(summary["phases"].keys()) == {"olmoe_ladder", "qwen_ladder", "von_neumann"}
    assert summary["phases"]["von_neumann"]["von_neumann"]["exact_bit_identical_unplug"] is True

    # Verify --resume skips completed phases cleanly
    rc_resume = exp15c_cli_main(
        [
            "--out-dir",
            str(tmp_path),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--dry",
            "--resume",
        ]
    )
    assert rc_resume == 0
