"""Gate-2 unit tests for the Compression & Alignment Circuit Health Card (`lib/circuit_health.py`)."""
from __future__ import annotations

import copy

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from studies.borrowed_geometry.lib.circuit_health import (
    render_health_card_markdown,
    stage0_weight_audit,
    stage1_live_operator_battery,
)


class _DummyWordTokenizer:
    """Minimal deterministic tokenizer for fast CPU unit tests (0 network required)."""

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = int(vocab_size)
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.all_special_ids = [0, 1, 2]
        self._words = {i: f"w{i:03d}" for i in range(3, vocab_size)}
        self._rev = {v: k for k, v in self._words.items()}

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        out = []
        for i in ids:
            if skip_special_tokens and int(i) in self.all_special_ids:
                continue
            out.append(self._words.get(int(i), "x"))
        return " ".join(out)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        toks = [self.bos_token_id] if add_special_tokens else []
        for w in text.strip().split():
            if w in self._rev:
                toks.append(self._rev[w])
            else:
                toks.append(3 + (abs(hash(w)) % (self.vocab_size - 3)))
        return toks

    def __len__(self) -> int:
        return self.vocab_size


def test_stage0_zero_drift_on_identical_and_positive_drift_on_perturbed() -> None:
    cfg = LlamaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    torch.manual_seed(19901)
    base = LlamaForCausalLM(cfg).eval()
    child_same = copy.deepcopy(base).eval()
    child_noisy = copy.deepcopy(base).eval()
    with torch.no_grad():
        child_noisy.model.layers[0].self_attn.o_proj.weight.add_(0.05)

    a0_same = stage0_weight_audit(child_same, parent_model=base)
    assert a0_same["parent_diff"]["mean_rel_qk_drift"] < 1e-6
    assert a0_same["parent_diff"]["mean_rel_ov_drift"] < 1e-6

    a0_noisy = stage0_weight_audit(child_noisy, parent_model=base)
    assert a0_noisy["parent_diff"]["mean_rel_ov_drift"] > 1e-3
    assert a0_noisy["parent_diff"]["mean_rel_qk_drift"] < 1e-6


def test_stage1_live_operator_battery_and_markdown_card() -> None:
    cfg = LlamaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    torch.manual_seed(19902)
    model = LlamaForCausalLM(cfg).eval()
    tok = _DummyWordTokenizer(vocab_size=256)

    s0 = stage0_weight_audit(model, parent_model=model)
    s1 = stage1_live_operator_battery(
        model, tok, device=torch.device("cpu"),
        audit_seed=42, lags=(8, 16), n_seqs_per_lag=2, n_items_per_probe=4,
    )
    assert 0.0 <= s1["circuit_health_index_100"] <= 100.0
    for key in ("induction_lag_margin", "multihop_pointer_chasing", "icl_rule_override", "trace_termination_integrity"):
        assert key in s1

    md = render_health_card_markdown("tiny-llama-test", s0, s1, wikitext_ppl=12.34, parent_stage1=s1)
    assert "## Circuit Health Card — `tiny-llama-test`" in md
    assert "Induction-Lag Margin" in md
    assert "Stage-0 Operator Drift" in md
