"""Gate-2 CPU unit & end-to-end tests for Experiment 17B-Pivot (4-Shell Anatomist)."""
from __future__ import annotations

import copy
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
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

import studies.borrowed_geometry.experiments.exp17b_shell_pivot as pivot_mod
import studies.borrowed_geometry.run_exp17b_pivot_aws as aws_wrapper_mod
from studies.borrowed_geometry.experiments.exp17b_shell_pivot import (
    ASYMMETRIC_CARVE_SPECS,
    TRIVIA_2SHOT_EXAMPLES,
    TRIVIA_2SHOT_PREFIX,
    VALID_PHASES,
    cache_intact_teacher_targets_streaming,
    compute_logit_lens_trivia,
    compute_logit_lens_trivia_streaming,
    evaluate_anti_confound_streaming,
    evaluate_stem_cloze_and_mcq,
    evaluate_trivia_0shot_and_2shot,
    is_blank_prediction,
    main as pivot_main,
    select_representative_trivia_items,
    summarize_induction_shell_anatomy,
)
from studies.borrowed_geometry.lib.backbones import _replace_layer_mlp_with_zero
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, validate_exp17_payload
from studies.borrowed_geometry.lib.exp17b_von_neumann import (
    CURATED_ROM_TRIVIA_100,
    STEM_MCQ_60,
    DryCausalLM,
    apply_calibration_state,
    cache_intact_teacher_targets,
    calibrate_carved_cpu_task_agnostic,
)


# ---------------------------------------------------------------------------
# Helpers: Sharded Safetensors Saver & Deterministic Word-Level Mock Tokenizer
# ---------------------------------------------------------------------------

def _save_sharded_hf_ckpt(model: nn.Module, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(out_dir)
    sd = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    weight_map: dict[str, str] = {}
    if "lm_head.weight" in sd:
        lm_w = sd.pop("lm_head.weight")
        lm_shard = "model-00003-of-00003.safetensors"
        save_file({"lm_head.weight": lm_w}, str(out_dir / lm_shard))
        weight_map["lm_head.weight"] = lm_shard
        keys = sorted(sd.keys())
        mid = len(keys) // 2
        for si, part in enumerate((keys[:mid], keys[mid:])):
            fname = f"model-{si + 1:05d}-of-00003.safetensors"
            save_file({k: sd[k] for k in part}, str(out_dir / fname))
            for k in part:
                weight_map[k] = fname
    else:
        keys = sorted(sd.keys())
        mid = len(keys) // 2
        for si, part in enumerate((keys[:mid], keys[mid:])):
            fname = f"model-{si + 1:05d}-of-00002.safetensors"
            save_file({k: sd[k] for k in part}, str(out_dir / fname))
            for k in part:
                weight_map[k] = fname
    with (out_dir / "model.safetensors.index.json").open("w", encoding="utf-8") as fh:
        json.dump({"metadata": {"total_size": 0}, "weight_map": weight_map}, fh)
    return out_dir


class _MockPivotTokenizer:
    """Compact deterministic tokenizer supporting trivia prompts, ' __' blanks, and STEM options."""

    def __init__(self, extra_tokens: list[str] | None = None):
        self.bos_token_id = 0
        self.eos_token_id = 1
        self.pad_token_id = 2
        self.unk_token_id = 3

        vocab: list[str] = [
            "<bos>",
            "<eos>",
            "<pad>",
            "<unk>",
            " __",
            " ___",
            " _",
            "_",
            "__",
            " A",
            " B",
            " C",
            " D",
            "A",
            "B",
            "C",
            "D",
            "Answer:",
            "Question:",
            "A)",
            "B)",
            "C)",
            "D)",
            "\n",
            ".",
            "?",
            " ",
            "The capital of China is Beijing.",
            "The capital of Russia is Moscow.",
        ]
        if extra_tokens:
            for t in extra_tokens:
                if t not in vocab:
                    vocab.append(t)

        # Register all words from trivia prompts/answers and STEM questions/choices cleanly
        words_to_add: list[str] = []
        for p, a in CURATED_ROM_TRIVIA_100:
            words_to_add.append(a)
            for w in p.split():
                words_to_add.append(" " + w)
                words_to_add.append(w)
        for spec in STEM_MCQ_60:
            for w in spec["question"].split():
                words_to_add.append(" " + w)
                words_to_add.append(w)
            for ch_txt in spec["choices"].values():
                for w in ch_txt.split():
                    words_to_add.append(" " + w)
                    words_to_add.append(w)

        seen = set(vocab)
        for tok_s in words_to_add:
            if tok_s and tok_s not in seen:
                seen.add(tok_s)
                vocab.append(tok_s)

        self.id_to_str: dict[int, str] = {i: s for i, s in enumerate(vocab)}
        self.str_to_id: dict[str, int] = {s: i for i, s in enumerate(vocab)}
        self._sorted_strs = sorted(self.str_to_id.keys(), key=len, reverse=True)
        self.blank_id = self.str_to_id[" __"]
        self.two_shot_marker_id = self.str_to_id["The capital of China is Beijing."]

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


# ---------------------------------------------------------------------------
# Test 1: 2-Shot Trivia Zero-Overlap Invariant + ' __' Blank-Token Detector
# ---------------------------------------------------------------------------

def test_trivia_2shot_zero_overlap_and_blank_detector() -> None:
    # 1A. Verify ZERO overlap between TRIVIA_2SHOT_EXAMPLES / PREFIX and ALL 100 CURATED_ROM_TRIVIA_100 items
    prompts_100 = {p.strip().lower() for p, _ in CURATED_ROM_TRIVIA_100}
    answers_100 = {a.strip().lower() for _, a in CURATED_ROM_TRIVIA_100}
    full_blob = " ".join(f"{p} {a}" for p, a in CURATED_ROM_TRIVIA_100).lower()

    assert len(TRIVIA_2SHOT_EXAMPLES) == 2
    for ex_prompt, ex_ans in TRIVIA_2SHOT_EXAMPLES:
        assert ex_prompt.strip().lower() not in prompts_100
        assert ex_ans.strip().lower() not in answers_100
        assert ex_ans.strip().lower() not in full_blob
    for forbidden_entity in ("china", "beijing", "russia", "moscow"):
        assert forbidden_entity in TRIVIA_2SHOT_PREFIX.lower()
        assert forbidden_entity not in full_blob

    # 1B. Verify is_blank_prediction catches all underscore / whitespace+underscore variants cleanly
    for positive in (" __", " ___", " ____", " _", "_", "__", "\t__", "  _"):
        assert is_blank_prediction(positive) is True, f"Missed blank token: {positive!r}"
    for negative in (" Tokyo", " Paris", " A", " \n", "", "   ", "foo_bar", " -"):
        assert is_blank_prediction(negative) is False, f"False positive blank token: {negative!r}"

    # 1C. End-to-end mock model test over ALL 100 items of CURATED_ROM_TRIVIA_100:
    # outputs ' __' on 0-shot, outputs exact multi-token gold answer on 2-shot!
    tok = _MockPivotTokenizer()
    vocab_size = len(tok)

    # Map full 2-shot prefix -> exact gold answer token sequence for all 100 items
    two_shot_prefix_to_gold: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for p, a in CURATED_ROM_TRIVIA_100:
        full_p = TRIVIA_2SHOT_PREFIX + p
        p_ids = tok.encode(full_p, add_special_tokens=True)
        full_ids = tok.encode(full_p + a, add_special_tokens=True)
        ans_ids = tuple(full_ids[len(p_ids) :])
        assert len(ans_ids) >= 1
        two_shot_prefix_to_gold.append((tuple(p_ids), ans_ids))

    class _BlankOnZeroShotModel(nn.Module):
        def __init__(self, v_size: int):
            super().__init__()
            self.config = SimpleNamespace(vocab_size=v_size)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False, logits_to_keep: int = 0):
            del use_cache
            B, T = input_ids.shape
            logits = torch.full((B, T, self.config.vocab_size), -6.0, dtype=torch.float32)
            seq = input_ids[0].tolist()
            is_two_shot = tok.two_shot_marker_id in seq
            if not is_two_shot:
                logits[:, -1, tok.blank_id] = 8.0
            else:
                for p_tup, gold in two_shot_prefix_to_gold:
                    plen = len(p_tup)
                    if len(seq) >= plen and tuple(seq[:plen]) == p_tup:
                        for k, gid in enumerate(gold):
                            pos = plen - 1 + k
                            if pos < T:
                                logits[:, pos, gid] = 8.0
                        break
            if logits_to_keep > 0:
                logits = logits[:, -logits_to_keep:, :]
            return SimpleNamespace(logits=logits)

    res = evaluate_trivia_0shot_and_2shot(
        _BlankOnZeroShotModel(vocab_size), tok, device="cpu", trivia_items=CURATED_ROM_TRIVIA_100
    )
    assert res["zero_shot"]["n_items"] == 100
    assert res["two_shot"]["n_items"] == 100
    assert res["zero_shot"]["top1_acc"] == 0.0
    assert res["zero_shot"]["blank_token_rate"] == 1.0
    assert res["zero_shot"]["blank_count"] == 100
    assert res["zero_shot"]["mean_blank_prob"] > 0.90
    assert res["two_shot"]["top1_acc"] == 1.0
    assert res["two_shot"]["blank_token_rate"] == 0.0
    assert res["two_shot"]["mean_target_prob"] > 0.90
    assert abs(res["delta_2shot_minus_0shot_acc"] - 1.0) < 1e-6
    assert abs(res["delta_2shot_minus_0shot_blank_rate"] - (-1.0)) < 1e-6
    assert res["zero_shot"]["samples"]["blank"] is not None
    assert res["two_shot"]["samples"]["correct"] is not None


# ---------------------------------------------------------------------------
# Test 2: Format-Free Cloze STEM Full-Option Length-Normalized Scorer
# ---------------------------------------------------------------------------

def test_stem_cloze_full_option_scorer_neutralizes_mcq_format_confound() -> None:
    # Run over ALL 60 items of STEM_MCQ_60!
    tok = _MockPivotTokenizer()
    vocab_size = len(tok)

    mcq_prefix_to_wrong: list[tuple[tuple[int, ...], str]] = []
    stem_prefix_to_gold: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    wrong_letter_map = {"A": "B", "B": "C", "C": "D", "D": "A"}

    for spec in STEM_MCQ_60:
        q_mcq_ids = tuple(tok.encode(f"Question: {spec['question']}\n", add_special_tokens=True))
        mcq_prefix_to_wrong.append((q_mcq_ids, wrong_letter_map[spec["answer"]]))

        stem = f"{spec['question']} Answer:"
        stem_ids = tok.encode(stem, add_special_tokens=True)
        gold_txt = spec["choices"][spec["answer"]]
        full_ids = tok.encode(f"{stem} {gold_txt}", add_special_tokens=True)
        opt_ids = tuple(full_ids[len(stem_ids) :])
        assert len(opt_ids) >= 1
        stem_prefix_to_gold.append((tuple(stem_ids), opt_ids))

    letter_toks = {L: tok.str_to_id[f" {L}"] for L in ("A", "B", "C", "D")}
    mcq_marker = tok.str_to_id["A)"]

    class _FormatBlindStemModel(nn.Module):
        def __init__(self, v_size: int):
            super().__init__()
            self.config = SimpleNamespace(vocab_size=v_size)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False, logits_to_keep: int = 0):
            del use_cache
            B, T = input_ids.shape
            seq = input_ids[0].tolist()
            logits = torch.zeros((B, T, self.config.vocab_size), dtype=torch.float32)

            if mcq_marker in seq:
                for q_tup, wl in mcq_prefix_to_wrong:
                    qlen = len(q_tup)
                    if len(seq) >= qlen and tuple(seq[:qlen]) == q_tup:
                        logits[:, -1, letter_toks[wl]] = 8.0
                        break
            else:
                for s_tup, gold_opt in stem_prefix_to_gold:
                    p_len = len(s_tup)
                    if len(seq) >= p_len and tuple(seq[:p_len]) == s_tup:
                        for k, gid in enumerate(gold_opt):
                            pos = p_len - 1 + k
                            if pos < T:
                                logits[:, pos, gid] = 8.0
                        break

            if logits_to_keep > 0:
                logits = logits[:, -logits_to_keep:, :]
            return SimpleNamespace(logits=logits)

    res = evaluate_stem_cloze_and_mcq(
        _FormatBlindStemModel(vocab_size), tok, device="cpu", mcq_specs=STEM_MCQ_60
    )
    assert res["mcq"]["n_items"] == 60
    assert res["cloze"]["n_items"] == 60
    assert res["stem_mcq_acc"] == 0.0, "Mock model should score 0% on MCQ letter format"
    assert res["stem_cloze_acc"] == 1.0, "Cloze full-option scorer should recover 100%"
    assert abs(res["delta_cloze_minus_mcq"] - 1.0) < 1e-6
    assert res["cloze"]["mean_gold_margin"] > 0.0
    assert set(res["cloze"]["by_domain"].keys()) == {"biology", "chemistry", "physics", "cs"}

    # 2B. Explicit length-normalization verification:
    # Gold option has 4 tokens with per-token log-prob ~ -0.5 (sum = -2.0, mean = -0.5).
    # Short distractor has 1 token with per-token log-prob ~ -1.2 (sum = -1.2 > -2.0, mean = -1.2 < -0.5).
    # Length-normalized stem_cloze_acc MUST pick Gold (1.0), whereas unnormalized picks Distractor (0.0)!
    len_spec = {
        "domain": "chemistry",
        "question": "What is the effect of a catalyst on a chemical reaction?",
        "choices": {
            "A": "It lowers the activation energy",  # long gold (multi-token)
            "B": "Solid",                            # short distractor (1 token)
            "C": "Gas",
            "D": "Plasma",
        },
        "answer": "A",
    }
    stem_l = f"{len_spec['question']} Answer:"
    stem_l_ids = tok.encode(stem_l, add_special_tokens=True)
    gold_l_ids = tuple(tok.encode(f"{stem_l} {len_spec['choices']['A']}", add_special_tokens=True)[len(stem_l_ids) :])
    short_b_ids = tuple(tok.encode(f"{stem_l} {len_spec['choices']['B']}", add_special_tokens=True)[len(stem_l_ids) :])
    assert len(gold_l_ids) >= 3 and len(short_b_ids) == 1

    # Choose exact logit offsets in a V-token softmax so:
    #   gold token prob ~ 0.60 (log p ~ -0.51) -> sum ~ -2.55, mean ~ -0.51
    #   short distractor prob ~ 0.30 (log p ~ -1.20) -> sum ~ -1.20, mean ~ -1.20
    # Solve exp(z) / (exp(z) + V - 1) = p => z = log(p * (V - 1) / (1 - p))
    z_gold = math.log(0.60 * (vocab_size - 1) / 0.40)
    z_short = math.log(0.30 * (vocab_size - 1) / 0.70)

    class _LengthNormCheckModel(nn.Module):
        def __init__(self, v_size: int):
            super().__init__()
            self.config = SimpleNamespace(vocab_size=v_size)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False, logits_to_keep: int = 0):
            del use_cache
            B, T = input_ids.shape
            seq = input_ids[0].tolist()
            logits = torch.zeros((B, T, self.config.vocab_size), dtype=torch.float32)
            p_len = len(stem_l_ids)
            if len(seq) >= p_len and tuple(seq[:p_len]) == tuple(stem_l_ids):
                logits[:, p_len - 1, short_b_ids[0]] = z_short
                for k, gid in enumerate(gold_l_ids):
                    pos = p_len - 1 + k
                    if pos < T:
                        logits[:, pos, gid] = z_gold
            if logits_to_keep > 0:
                logits = logits[:, -logits_to_keep:, :]
            return SimpleNamespace(logits=logits)

    res_ln = evaluate_stem_cloze_and_mcq(
        _LengthNormCheckModel(vocab_size), tok, device="cpu", mcq_specs=[len_spec]
    )
    assert res_ln["cloze"]["stem_cloze_acc"] == 1.0
    assert res_ln["cloze"]["stem_cloze_unnorm_acc"] == 0.0


# ---------------------------------------------------------------------------
# Test 3: Streaming Teacher Cache & Streaming Eval Parity (< 1e-4)
# ---------------------------------------------------------------------------

def test_streaming_teacher_cache_parity_dry_and_qwen3_moe(tmp_path: Path) -> None:
    # 3A. DryCausalLM in-memory vs streaming teacher cache parity
    torch.manual_seed(1711)
    dry_model = DryCausalLM(vocab_size=96, hidden_size=32, n_layers=4, ffn_size=64, n_heads=4)
    dry_model.eval()
    chunks = torch.randint(0, 96, (6, 16), dtype=torch.int32)

    dir_ref = tmp_path / "tc_dry_ref"
    dir_str = tmp_path / "tc_dry_stream"
    meta_ref = cache_intact_teacher_targets(
        dry_model, chunks, exit_layers=[1, 2], out_dir=dir_ref, top_k=32, batch_size=3, chunk_t=4, device="cpu"
    )
    meta_str = cache_intact_teacher_targets_streaming(
        dry_model, chunks, exit_layers=[1, 2], out_dir=dir_str, top_k=32, batch_size=3, chunk_t=4, device="cpu"
    )

    sp_ref = torch.load(dir_ref / meta_ref["sparse_logits_path"], map_location="cpu", weights_only=True)
    sp_str = torch.load(dir_str / meta_str["sparse_logits_path"], map_location="cpu", weights_only=True)
    assert torch.equal(sp_ref["topk_ids"], sp_str["topk_ids"])
    assert float((sp_ref["topk_logprobs"].float() - sp_str["topk_logprobs"].float()).abs().max().item()) < 1e-4
    assert float((sp_ref["tail_prob"].float() - sp_str["tail_prob"].float()).abs().max().item()) < 1e-4
    for li in (1, 2):
        h_ref = torch.load(dir_ref / f"exit_hidden_L{li}.pt", map_location="cpu", weights_only=True)
        h_str = torch.load(dir_str / f"exit_hidden_L{li}.pt", map_location="cpu", weights_only=True)
        assert float((h_ref.float() - h_str.float()).abs().max().item()) < 1e-4

    # 3B. Real sharded Qwen3MoeForCausalLM on disk vs in-memory teacher cache parity!
    torch.manual_seed(1712)
    q3_cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        tie_word_embeddings=False,
        output_router_logits=False,
    )
    q3_model = Qwen3MoeForCausalLM(q3_cfg).eval()
    q3_dir = _save_sharded_hf_ckpt(q3_model, tmp_path / "q3_moe_ckpt")
    chunks_q3 = torch.randint(0, 128, (4, 12), dtype=torch.int32)

    q3_ref_dir = tmp_path / "tc_q3_ref"
    q3_str_dir = tmp_path / "tc_q3_stream"
    m_q3_ref = cache_intact_teacher_targets(
        q3_model, chunks_q3, exit_layers=[2], out_dir=q3_ref_dir, top_k=32, batch_size=2, chunk_t=6, device="cpu"
    )
    m_q3_str = cache_intact_teacher_targets_streaming(
        q3_dir,
        chunks_q3,
        exit_layers=[2],
        out_dir=q3_str_dir,
        top_k=32,
        batch_size=2,
        chunk_t=6,
        device="cpu",
        compute_dtype=torch.float32,
    )

    sp_q3_ref = torch.load(q3_ref_dir / m_q3_ref["sparse_logits_path"], map_location="cpu", weights_only=True)
    sp_q3_str = torch.load(q3_str_dir / m_q3_str["sparse_logits_path"], map_location="cpu", weights_only=True)
    assert torch.equal(sp_q3_ref["topk_ids"], sp_q3_str["topk_ids"])
    assert float((sp_q3_ref["topk_logprobs"].float() - sp_q3_str["topk_logprobs"].float()).abs().max().item()) < 1e-4
    assert float((sp_q3_ref["tail_prob"].float() - sp_q3_str["tail_prob"].float()).abs().max().item()) < 1e-4
    h_q3_ref = torch.load(q3_ref_dir / "exit_hidden_L2.pt", map_location="cpu", weights_only=True)
    h_q3_str = torch.load(q3_str_dir / "exit_hidden_L2.pt", map_location="cpu", weights_only=True)
    assert float((h_q3_ref.float() - h_q3_str.float()).abs().max().item()) < 1e-4

    # 3C. Streaming anti-confound eval WITH saved cal_state applied per-layer matches in-memory carved model!
    q3_carved = copy.deepcopy(q3_model)
    _replace_layer_mlp_with_zero(q3_carved.model.layers[1])
    _replace_layer_mlp_with_zero(q3_carved.model.layers[2])
    cal_state, _ = calibrate_carved_cpu_task_agnostic(
        q3_carved,
        m_q3_ref,
        strip_layer_range=(1, 2),
        cal_mode="bias_only",
        steps=4,
        batch_size=2,
        micro_batch=2,
        lr=1e-2,
        device="cpu",
        seed=1712,
    )
    q3_carved2 = copy.deepcopy(q3_model)
    _replace_layer_mlp_with_zero(q3_carved2.model.layers[1])
    _replace_layer_mlp_with_zero(q3_carved2.model.layers[2])
    apply_calibration_state(q3_carved2, cal_state, device="cpu")

    tr_mem = evaluate_trivia_0shot_and_2shot(q3_carved2, None, device="cpu")
    st_mem = evaluate_stem_cloze_and_mcq(q3_carved2, None, device="cpu")
    tr_str, st_str = evaluate_anti_confound_streaming(
        q3_dir, None, device="cpu", compute_dtype=torch.float32, cal_state=cal_state
    )
    assert abs(tr_mem["zero_shot"]["mean_nll"] - tr_str["zero_shot"]["mean_nll"]) < 1e-4
    assert abs(tr_mem["two_shot"]["mean_nll"] - tr_str["two_shot"]["mean_nll"]) < 1e-4
    assert abs(st_mem["cloze"]["mean_gold_len_norm_lp"] - st_str["cloze"]["mean_gold_len_norm_lp"]) < 1e-4
    assert st_mem["stem_mcq_acc"] == st_str["stem_mcq_acc"]
    assert st_mem["stem_cloze_acc"] == st_str["stem_cloze_acc"]


# ---------------------------------------------------------------------------
# Test 4: Logit-Lens Trajectory Shape, Finiteness, & Streaming Parity
# ---------------------------------------------------------------------------

def test_logit_lens_trajectory_shape_finiteness_and_streaming_parity(tmp_path: Path) -> None:
    torch.manual_seed(1714)
    n_layers = 6
    dry_model = DryCausalLM(vocab_size=96, hidden_size=32, n_layers=n_layers, ffn_size=64, n_heads=4).eval()

    traj_mem = compute_logit_lens_trivia(dry_model, None, device="cpu", n_items=8, seed=1714)
    traj_str = compute_logit_lens_trivia_streaming(
        dry_model, None, device="cpu", n_items=8, compute_dtype=torch.float32, seed=1714
    )

    assert traj_mem["n_layers"] == n_layers
    assert traj_str["n_layers"] == n_layers
    assert traj_mem["streamed"] is False
    assert traj_str["streamed"] is True

    for mode in ("zero_shot", "two_shot"):
        m_d = traj_mem[mode]
        s_d = traj_str[mode]
        for key in ("mean_p_gold", "mean_p_blank", "mean_p_blank_any", "top1_gold_acc", "top1_blank_rate", "mean_gold_rank", "mean_entropy"):
            assert len(m_d[key]) == n_layers
            assert len(s_d[key]) == n_layers
            for li in range(n_layers):
                assert math.isfinite(m_d[key][li])
                assert math.isfinite(s_d[key][li])
                assert abs(m_d[key][li] - s_d[key][li]) < 1e-5
                if key in ("mean_p_gold", "mean_p_blank", "mean_p_blank_any", "top1_gold_acc", "top1_blank_rate"):
                    assert 0.0 <= m_d[key][li] <= 1.0

    # Also test disk-streamed Qwen3MoeForCausalLM logit-lens parity + final-layer exactness!
    torch.manual_seed(1715)
    q3_cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        tie_word_embeddings=False,
        output_router_logits=False,
    )
    q3_model = Qwen3MoeForCausalLM(q3_cfg).eval()
    q3_dir = _save_sharded_hf_ckpt(q3_model, tmp_path / "q3_ll_ckpt")

    ll_mem = compute_logit_lens_trivia(q3_model, None, device="cpu", n_items=6, seed=1715)
    ll_str = compute_logit_lens_trivia_streaming(
        q3_dir, None, device="cpu", n_items=6, compute_dtype=torch.float32, seed=1715
    )
    assert ll_mem["n_layers"] == 4
    for mode in ("zero_shot", "two_shot"):
        for key in ("mean_p_gold", "top1_gold_acc", "mean_entropy"):
            diffs = [abs(a - b) for a, b in zip(ll_mem[mode][key], ll_str[mode][key])]
            assert max(diffs) < 1e-4

    # Representative selector returns strictly unique, stratified indices covering full 0..99 range
    rep40 = select_representative_trivia_items(40)
    assert len(rep40) == 40
    idxs = [r[0] for r in rep40]
    assert len(set(idxs)) == 40
    assert idxs[0] == 0 and idxs[-1] >= 95


# ---------------------------------------------------------------------------
# Test 5: Induction Shell Anatomy Summary (Outer 25%/25% vs Middle 50%)
# ---------------------------------------------------------------------------

def test_summarize_induction_shell_anatomy() -> None:
    # 48-layer synthetic probe: 6 of top-8 in outer shells (L0..11 or L36..47), 2 in middle (L12..35)
    heads = []
    for li in range(48):
        for h in range(4):
            heads.append({"layer": li, "head": h, "induction": 0.05})
    top_specs = [
        (42, 0, 0.98),
        (4, 1, 0.91),
        (37, 2, 0.85),
        (2, 0, 0.80),
        (44, 3, 0.75),
        (11, 1, 0.70),
        (20, 2, 0.65),  # middle 50%
        (28, 0, 0.60),  # middle 50%
    ]
    for li, hi, val in top_specs:
        heads[li * 4 + hi]["induction"] = val

    probe = {
        "n_layers": 48,
        "l_ind_peak": 24,
        "top8_induction_heads": [{"layer": li, "head": hi, "induction": val} for li, hi, val in top_specs],
        "heads": heads,
    }
    s = summarize_induction_shell_anatomy(probe, model_id="mock-48L", arch_family="sparse_moe")
    assert s["n_layers"] == 48
    assert s["first_25pct_range"] == [0, 11]
    assert s["middle_50pct_range"] == [12, 35]
    assert s["last_25pct_range"] == [36, 47]
    assert abs(s["outer_shell_fraction"] - 0.75) < 1e-6
    assert abs(s["middle_50pct_fraction"] - 0.25) < 1e-6
    assert abs(s["max_ind_middle_50pct"] - 0.65) < 1e-6
    assert abs(s["max_ind_overall"] - 0.98) < 1e-6
    assert len(s["per_layer_max_ind"]) == 48

    # Verify against real Stage-0B-2 Qwen3-30B-A3B probe JSON if present in repo
    real_probe = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "exp17b_stage0_q3"
        / "stage0b_qwen3"
        / "qwen3_30b_english_probe.json"
    )
    if real_probe.is_file():
        raw = json.loads(real_probe.read_text(encoding="utf-8"))
        rs = summarize_induction_shell_anatomy(raw, model_id="Qwen/Qwen3-30B-A3B-Base")
        assert rs["n_layers"] == 48
        assert rs["outer_shell_fraction"] == 1.0


# ---------------------------------------------------------------------------
# Test 6: End-to-End --dry CLI Run (All 4 Phases) + --resume + AWS Wrapper
# ---------------------------------------------------------------------------

def test_end_to_end_dry_cli_all_4_phases_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "pivot_dry_out"
    rc = pivot_main(
        [
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--dry",
            "--seed",
            "17042",
        ]
    )
    assert rc == 0

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    validate_exp17_payload(summary, "exp17b_shell_pivot")
    assert summary["schema_version"] == SCHEMA_VERSION
    assert summary["dry"] is True
    assert set(summary["phases"].keys()) == set(VALID_PHASES)

    # Phase 1 checks
    p1 = summary["phases"]["arch_induction_probes"]
    assert set(p1["models"].keys()) == {"qwen3_8b", "qwen3_14b", "olmoe_1b_7b", "qwen3_30b_a3b"}
    for tag, mrec in p1["models"].items():
        assert (out_dir / "arch_induction_probes" / f"{tag}.json").is_file()
        assert 0.0 <= mrec["outer_shell_fraction"] <= 1.0
        assert math.isfinite(mrec["max_ind_middle_50pct"])

    # Phase 2 checks
    p2 = summary["phases"]["anti_confound_sym"]
    assert set(p2["results_by_k"].keys()) == {"0", "2", "4"}
    for k_str in ("0", "2", "4"):
        assert (out_dir / "anti_confound_sym" / f"sym_K{k_str}.json").is_file()
        s2 = p2["results_by_k"][k_str]["summary"]
        for key in (
            "trivia_0shot_acc",
            "trivia_0shot_blank_rate",
            "trivia_2shot_acc",
            "trivia_2shot_blank_rate",
            "stem_mcq_acc",
            "stem_cloze_acc",
        ):
            assert 0.0 <= s2[key] <= 1.0

    # Phase 3 checks (all 6 asymmetric carves + row_shuffle_K24 + teacher_cache + saved cal_states)
    p3 = summary["phases"]["asymmetric_carves"]
    assert (out_dir / "teacher_cache" / "teacher_cache_meta.json").is_file()
    expected_specs = [s.name for s in ASYMMETRIC_CARVE_SPECS]
    assert list(p3["carves"].keys()) == expected_specs
    for spec in ASYMMETRIC_CARVE_SPECS:
        assert (out_dir / "asymmetric_carves" / f"{spec.name}.json").is_file()
        if not spec.row_shuffle:
            assert (out_dir / "asymmetric_carves" / f"cal_state_{spec.name}_bias_only.pt").is_file()
        crec = p3["carves"][spec.name]
        assert crec["calibration_metrics"]["frozen_core_sha256_ok"] is True
        assert math.isfinite(crec["carving_row"]["rom_wikitext_ppl"])

    # Phase 4 checks (all 4 logit-lens models)
    p4 = summary["phases"]["logit_lens_trivia"]
    assert set(p4["models"].keys()) == {"intact_K0", "sym_K32", "asym_L4_39", "asym_L8_43"}
    for tag in ("intact_K0", "sym_K32", "asym_L4_39", "asym_L8_43"):
        assert (out_dir / "logit_lens_trivia" / f"logit_lens_{tag}.json").is_file()
        traj = p4["models"][tag]["trajectory"]
        assert len(traj["zero_shot"]["mean_p_gold"]) == traj["n_layers"]
        assert len(traj["two_shot"]["mean_p_gold"]) == traj["n_layers"]

    # Strict --resume test: verify ZERO model loads happen when re-running completed out_dir!
    def _forbid_load(*args: Any, **kwargs: Any):
        raise AssertionError("Resume failed: attempted to reload model on completed phases!")

    monkeypatch.setattr(pivot_mod, "_load_model_and_tokenizer", _forbid_load)
    rc_resume = pivot_main(
        [
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--dry",
            "--resume",
        ]
    )
    monkeypatch.undo()
    assert rc_resume == 0

    # AWS wrapper smoke test (dry CPU, single phase, --s3-cal-prefix none)
    aws_out = tmp_path / "aws_wrapper_out"
    rc_aws = aws_wrapper_mod.main(
        [
            "--out",
            str(aws_out),
            "--max-minutes",
            "30",
            "--s3-cal-prefix",
            "none",
            "--phases",
            "arch_induction_probes",
            "--resume",
            "--dry",
            "--device",
            "cpu",
            "--dtype",
            "float32",
        ]
    )
    assert rc_aws == 0
    assert (aws_out / "arch_induction_probes.json").is_file()
    assert (aws_out / "summary.json").is_file()
