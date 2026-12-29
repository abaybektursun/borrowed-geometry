"""Unit tests for E3 Phase 3 Markdown-normalized answer parser sensitivity rescoring."""
from __future__ import annotations

from studies.clean_neuron_evolution.v5_physics.v5_2_e3_pass1_markdown_sensitivity import (
    extract_gsm8k_answer_markdown_normalized,
)


def test_markdown_bold_dollar_answer_parsed() -> None:
    text = "Step 1: 40 * 31.2 = 1248.\n\n**Answer:** $1248"
    res = extract_gsm8k_answer_markdown_normalized(text, allow_inline=False)
    assert res["pred"] == 1248.0
    assert res["source"] == "markdown_answer_line"
    assert res["normalized_changed"] is True


def test_markdown_bold_colon_outside_parsed() -> None:
    text = "Therefore,\n**Answer**: 4,400."
    res = extract_gsm8k_answer_markdown_normalized(text, allow_inline=False)
    assert res["pred"] == 4400.0
    assert res["source"] == "markdown_answer_line"


def test_inline_answer_gated_by_flag() -> None:
    text = "So we get the final value (Answer: 32) at the end."
    r_line = extract_gsm8k_answer_markdown_normalized(text, allow_inline=False)
    assert r_line["pred"] is None
    r_inl = extract_gsm8k_answer_markdown_normalized(text, allow_inline=True)
    assert r_inl["pred"] == 32.0
    assert r_inl["source"] == "inline_answer"


def test_strict_answer_preserved_without_override() -> None:
    text = "Work...\nAnswer: 227"
    res = extract_gsm8k_answer_markdown_normalized(text, allow_inline=False)
    assert res["pred"] == 227.0
    assert res["source"] == "answer_line"
    assert res["normalized_changed"] is False
