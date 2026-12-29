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

    text_dot = "So the answer should be $324.Answer: $324<|endoftext|>"
    assert extract_gsm8k_answer_markdown_normalized(text_dot, allow_inline=False)["pred"] is None
    r_dot = extract_gsm8k_answer_markdown_normalized(text_dot, allow_inline=True)
    assert r_dot["pred"] == 324.0
    assert r_dot["source"] == "inline_answer"


def test_strict_answer_preserved_without_override() -> None:
    text = "Work...\nAnswer: 227"
    res = extract_gsm8k_answer_markdown_normalized(text, allow_inline=False)
    assert res["pred"] == 227.0
    assert res["source"] == "answer_line"
    assert res["normalized_changed"] is False


def test_dev_pilot_records_rescored(tmp_path) -> None:
    import json
    from studies.clean_neuron_evolution.v5_physics.v5_2_e3_pass1_markdown_sensitivity import (
        run_rescore_report,
    )

    rec_ok = {
        "problem_id": "p0",
        "gold": 1248.0,
        "raw_text": "Done.\n\n**Answer:** $1248<|endoftext|>",
        "pred": None,
        "parse_source": "none",
        "correct": False,
        "finish_reason": "eos",
    }
    rec_base = {
        "problem_id": "p0",
        "gold": 1248.0,
        "raw_text": "Done.\nAnswer: 1248<|endoftext|>",
        "pred": 1248.0,
        "parse_source": "answer_line",
        "correct": True,
        "finish_reason": "eos",
    }
    fake = {
        "dev_pilot": {"rl_records": [rec_ok], "base_records": [rec_base]},
        "pass1_eval": {
            "arms": {
                k: {"records": [rec_ok if k != "base" else rec_base]}
                for k in (
                    "rl_zero_math",
                    "base",
                    "full_mlp_weight_swap",
                    "non_mlp_only",
                    "zone1_top7.8",
                    "zone2_all92.2",
                )
            }
        },
    }
    in_p = tmp_path / "e3.json"
    out_p = tmp_path / "sens.json"
    in_p.write_text(json.dumps(fake), encoding="utf-8")
    out = run_rescore_report(in_p, out_p, n_boot=50, seed=0)
    dp = out["modes"]["markdown_line_only"]["dev_pilot"]
    assert dp["rl_zero_math"]["strict_n_correct"] == 0
    assert dp["rl_zero_math"]["rescored_n_correct"] == 1
    assert dp["base"]["rescored_n_correct"] == 1
