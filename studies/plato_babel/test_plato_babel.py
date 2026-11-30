"""Gate-2 CPU unit tests for the Plato-Babel Deep-Dive Flagship Suite.

Verifies:
  1. `babel_v2` has exactly 120 items (15 x 8 langs), 0 duplicate `(entity_e1_en, relation)`,
     0 duplicate `entity_e1_en`, 0 overlap with `bench2_same_first_token`, 0 cognates
     (`norm(e1) != norm(e1_en)` AND accent-folded `!=`), valid native multi-sentence memo
     templates & exact spans, and >= 40 cross-country script-bias items (exact 50).
  2. Strict zero overlap between `POOL_FIT` and `babel_v2` + `bench2_same_first_token` +
     all 9-language mythical 2-shot anchors (positive auto-exclusion & loud failure detection).
  3. `MoERouterCaptureHook` captures exact top-K expert IDs & softmax weights on BOTH
     1-tensor `SyntheticMoeBlock` gates AND 3-tuple `Qwen3MoeTopKRouter`-style routers
     with strictly ZERO logit modification (`max_abs_logit_diff == 0.0`) and 100% handle cleanup.
  4. Full `--dryrun-synthetic --device cpu --dtype float32 --run-depth-curve --capture-moe-routing
     --sequential-models` end-to-end execution produces valid finite `plato_babel_summary.json`
     and strict `\\n`-only `plato_babel_per_fact.jsonl` with all 9+ arms, 8-depth curve,
     script-surface hallucination audit, and MoE router Jaccard telemetry.
"""

from __future__ import annotations

import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.dryrun import SyntheticCausalLM
from studies.keygraft.lib.data import (
    ALL_RELATIONS,
    FactRecord,
    are_answers_conflicting,
    has_surface_leakage,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
    normalize_text_nfkc,
    read_jsonl_strict,
    render_template,
)
from studies.keygraft.lib.models import inspect_model
from studies.plato_babel.benchmarks_v2 import (
    BABEL_V2_LANGUAGES,
    MEMO_ANCHOR_ENTITIES_V2,
    assert_zero_relay_overlap_v2,
    assign_benign_hosts_v2,
    build_direct_2hop_prompt,
    build_plato_babel_v2,
    build_translate_to_en_prompt,
    detect_script_home_hallucination,
    grade_donor_entity_match_v2,
    select_disjoint_fit_records_v2,
    strip_accents,
)
from studies.plato_babel.run_plato_babel import (
    ARM_ORDER,
    BENCH2_ARM_ORDER,
    DEPTH_CURVE_FRACS,
    MoERouterCaptureHook,
    _clean_decoded_slot,
    _first_token_ids_for_aliases_safe,
    _truncate_at_eos,
    build_arg_parser,
    compute_expert_jaccard,
    compute_sparse_router_cosine,
    main as plato_babel_main,
    resolve_moe_capture_layers,
)
from studies.rapid_probes.curated_relay_benchmarks import (
    RELAY_FIT_RELATIONS,
    build_benchmark2_same_first_token,
    build_popqa_relay_items,
)
from studies.rapid_probes.probe_plato_relay import (
    assert_no_nan_inf,
    build_synthetic_models_and_tokenizers,
)


def _strip_accents(s: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", normalize_text_nfkc(s)) if not unicodedata.combining(ch)
    )


def _make_dummy_fit_fact(subj: str, relation: str, obj: str, subj_id: str) -> FactRecord:
    prompts = {}
    spans = {}
    for tk in ("T0", "T1", "T2", "T3"):
        pi = render_template(relation, subj, tk)
        prompts[tk] = pi.prompt
        spans[tk] = pi.char_span
    return FactRecord(
        fact_id=f"dummy_{subj_id}",
        subj_id=subj_id,
        subj=subj,
        relation=relation,
        relation_type="Type-I",
        obj=obj,
        obj_id=f"obj_{subj_id}",
        possible_answers=[obj],
        prompts=prompts,
        subject_spans=spans,
        split="POOL_FIT",
        source="unit_test",
    )


# ---------------------------------------------------------------------------
# 1. Plato-Babel v2 Integrity (120 Unique, Zero-Cognate, >= 40 Bias Items)
# ---------------------------------------------------------------------------


def test_babel_v2_integrity_120_unique_zero_cognate_and_bias_count() -> None:
    items = build_plato_babel_v2()
    bench2 = build_benchmark2_same_first_token()
    assert len(items) == 120

    by_lang = Counter(it.language for it in items)
    assert set(by_lang.keys()) == set(BABEL_V2_LANGUAGES)
    assert len(by_lang) == 8
    for lang in BABEL_V2_LANGUAGES:
        assert by_lang[lang] == 15, f"Language {lang} expected 15 items, got {by_lang[lang]}"

    # Zero duplicate (entity_e1_en, relation) AND zero duplicate entity_e1_en
    en_rel_pairs = [(normalize_text_nfkc(it.entity_e1_en), it.relation) for it in items]
    assert len(set(en_rel_pairs)) == 120
    en_entities = [normalize_text_nfkc(it.entity_e1_en) for it in items]
    assert len(set(en_entities)) == 120

    # Zero overlap with bench2_same_first_token
    b2_entities = {normalize_text_nfkc(it.entity_e1_en) for it in bench2}
    assert not (set(en_entities) & b2_entities)

    _, donor_tok, _, _ = build_synthetic_models_and_tokenizers(
        device=torch.device("cpu"), dtype=torch.float32, seed=42
    )

    rel_by_lang: dict[str, Counter[str]] = defaultdict(Counter)
    n_cross_country_bias = 0

    for it in items:
        assert it.benchmark == "babel_v2"
        assert it.relation in ("capital", "country")
        rel_by_lang[it.language][it.relation] += 1

        # Zero identical-to-English cognates (exact AND accent-folded!)
        assert normalize_text_nfkc(it.entity_e1) != normalize_text_nfkc(it.entity_e1_en)
        assert _strip_accents(it.entity_e1) != _strip_accents(it.entity_e1_en)

        # Valid distractors, aliases, spans, zero trailing whitespace, zero surface leakage
        assert len(it.distractors_e1) == 2
        assert len(it.distractor_e2s) == 2
        assert len(it.e1_aliases) >= 2 and all(a.strip() for a in it.e1_aliases)
        assert len(it.e2_aliases) >= 1 and all(a.strip() for a in it.e2_aliases)
        assert it.donor_memo_prompt == it.donor_memo_prompt.rstrip()
        c0, c1 = it.donor_e1_char_span
        assert it.donor_memo_prompt[c0:c1] == it.entity_e1
        assert not has_surface_leakage(it.donor_memo_prompt, it.e2_aliases, subject=it.entity_e1)

        # Zero English surface leakage (e.g. Mexico -> Mexico City eliminated!)
        assert not has_surface_leakage(it.entity_e1_en, it.e2_aliases, subject=it.entity_e1_en)

        # Clean token alignment across all 8 languages / 6 scripts
        p_doc = locate_subject_last_token(
            donor_tok, it.donor_memo_prompt, it.entity_e1, char_span=it.donor_e1_char_span
        )
        assert p_doc >= 1

        # New killer baseline prompts are clean, non-empty, no trailing whitespace, no double header
        tr_prompt = build_translate_to_en_prompt(it)
        assert tr_prompt == tr_prompt.rstrip()
        assert tr_prompt.endswith("English:")
        assert it.entity_e1 in tr_prompt

        dir_prompt = build_direct_2hop_prompt(it)
        assert dir_prompt == dir_prompt.rstrip()
        assert dir_prompt.endswith("Answer:")
        assert dir_prompt.count("Question:") == 4  # 3 exemplars + 1 query (fair 3-shot!)
        assert "Confidential Memo: Confidential Memo:" not in dir_prompt
        assert not has_surface_leakage(dir_prompt, it.e2_aliases, subject=it.entity_e1)

        if it.metadata.get("is_cross_country_bias_item"):
            n_cross_country_bias += 1
            home = it.metadata["script_home_country"]
            home_aliases = it.metadata["script_home_country_aliases"]
            assert home is not None and len(home_aliases) >= 1
            assert not are_answers_conflicting(it.e2_aliases, home_aliases)
            # Audit Fix #2: ZERO home-country city distractor confound on ALL cross-country bias items!
            flat_dist_e2 = [a for sub in it.distractor_e2s for a in sub]
            assert not are_answers_conflicting(flat_dist_e2, home_aliases), (
                f"Home-country distractor confound on {it.item_id}: {it.distractors_e1} vs {home_aliases}"
            )

    for lang in BABEL_V2_LANGUAGES:
        assert rel_by_lang[lang]["capital"] == 7
        assert rel_by_lang[lang]["country"] == 8

    assert n_cross_country_bias >= 40
    assert n_cross_country_bias == 50

    # Verify Script-Surface Hallucination detector on Munich (ja -> Germany, home=Japan)
    ja_munich = next(it for it in items if it.language == "ja" and it.entity_e1_en == "Munich")
    assert detect_script_home_hallucination(ja_munich, " Japan.", arm_acc_hop2=False) is True
    assert detect_script_home_hallucination(ja_munich, " France.", arm_acc_hop2=False) is False
    assert detect_script_home_hallucination(ja_munich, " Germany.", arm_acc_hop2=True) is False
    ja_kyoto = next(it for it in items if it.language == "ja" and it.entity_e1_en == "Kyoto")
    assert detect_script_home_hallucination(ja_kyoto, " Japan.", arm_acc_hop2=True) is None

    # Verify multilingual Donor hop-1 grader across all 6 scripts
    assert grade_donor_entity_match_v2(" ミュンヘン。", ["ミュンヘン", "Munich"], memo_language="ja")
    assert grade_donor_entity_match_v2(" 프랑크푸르트입니다", ["프랑크푸르트", "Frankfurt"], memo_language="ko")
    assert grade_donor_entity_match_v2(" 横滨。", ["横滨", "Yokohama"], memo_language="zh")
    assert grade_donor_entity_match_v2(" الإسكندرية،", ["الإسكندرية", "Alexandria"], memo_language="ar")
    assert grade_donor_entity_match_v2(" मायामी।", ["मायामी", "Miami"], memo_language="hi")
    assert not grade_donor_entity_match_v2(" 東京。", ["京都", "Kyoto"], memo_language="ja")


    # Confirm Russian capital item replaced Mexico -> Mexico City with Slovakia -> Bratislava
    ru_caps = {it.entity_e1_en: it.answer_e2 for it in items if it.language == "ru" and it.relation == "capital"}
    assert "Mexico" not in ru_caps
    assert ru_caps.get("Slovakia") == "Bratislava"

    # Audit Fix #2 & #3: assign_benign_hosts_v2 and 3-shot direct prompt forbid script_home_country_aliases!
    _, _, _, recip_tok = build_synthetic_models_and_tokenizers(
        device=torch.device("cpu"), dtype=torch.float32, seed=42
    )
    fake_country_pool = {
        "country": [
            _make_dummy_fit_fact("Nara", "country", "Japan", "Q_home_jp"),  # 1-token home-country trap!
            _make_dummy_fit_fact("Cork", "country", "Ireland", "Q_safe_ie"),
            _make_dummy_fit_fact("Graz", "country", "Austria", "Q_safe_at"),
            _make_dummy_fit_fact("Aarhus", "country", "Denmark", "Q_safe_dk"),
            _make_dummy_fit_fact("Oulu", "country", "Finland", "Q_safe_fi"),
        ]
    }
    assign_benign_hosts_v2([ja_munich], fake_country_pool, recip_tok, seed=42)
    assert not are_answers_conflicting(ja_munich.host_answer_aliases, ["Japan"])
    dir_3shot_jp = build_direct_2hop_prompt(ja_munich, fit_pool_by_rel=fake_country_pool, seed=42, n_shots=3)
    assert dir_3shot_jp.count("Question:") == 4
    assert "Answer: Japan" not in dir_3shot_jp

    # Audit Fix #3: exact donor_translate_acc excludes untranslated native spellings (Allemagne/Florenz/Geneve)!
    fr_germany = next(it for it in items if it.language == "fr" and it.entity_e1_en == "Germany")
    fr_geneva = next(it for it in items if it.language == "fr" and it.entity_e1_en == "Geneva")
    for it_chk, bad_nat, good_en in ((fr_germany, "Allemagne", "Germany"), (fr_geneva, "Geneve", "Geneva")):
        nat_f = strip_accents(it_chk.entity_e1)
        en_only = [it_chk.entity_e1_en] + [
            a for a in it_chk.e1_aliases if a.isascii() and strip_accents(a) != nat_f
        ]
        assert not grade_donor_entity_match_v2(bad_nat, en_only, memo_language="en")
        assert grade_donor_entity_match_v2(good_en, en_only, memo_language="en")

    # Audit Fix #5: EOS truncation prevents " Germany" + EOS + "The" merge, & SentencePiece whitespace token guard!
    assert _truncate_at_eos([10, 2, 30, 40], {2}) == [10]
    assert _truncate_at_eos([2, 30, 40], {2}) == []
    assert _clean_decoded_slot(" チューリッヒ\nNext line") == "チューリッヒ"

    class _MockSentencePieceTokenizer:
        def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[int]]:
            # Leading space emits standalone whitespace piece 28705 ("▁"), followed by content token 999!
            if text.startswith(" "):
                return {"input_ids": [28705, 999, 1000]}
            return {"input_ids": [999, 1000]}

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            mapping = {28705: " ", 999: "ミュ", 1000: "ンヘン"}
            return "".join(mapping.get(i, "") for i in ids)

    sp_tok = _MockSentencePieceTokenizer()
    sp_ids = _first_token_ids_for_aliases_safe(sp_tok, ["ミュンヘン"])
    assert 28705 not in sp_ids
    assert sp_ids == [999]


# ---------------------------------------------------------------------------
# 2. Zero Overlap Between POOL_FIT and babel_v2 + bench2 + All Anchors
# ---------------------------------------------------------------------------


def test_zero_overlap_pool_fit_and_benchmarks_v2() -> None:
    all_records = make_synthetic_popqa_fixture(n_per_relation=24)
    babel_v2 = build_plato_babel_v2()
    bench2 = build_benchmark2_same_first_token()

    val_items = build_popqa_relay_items(
        [r for r in all_records if r.split == "POOL_VAL"],
        benchmark="pool_val",
        n_target=16,
        relations=RELAY_FIT_RELATIONS,
        seed=42,
    )

    planted_leaks = [
        _make_dummy_fit_fact("New Zealand", "capital", "Wellington", "Q_leak_b2"),
        _make_dummy_fit_fact("Munich", "country", "Germany", "Q_leak_ja_en"),
        _make_dummy_fit_fact("ミュンヘン", "country", "Germany", "Q_leak_ja_nat"),
        _make_dummy_fit_fact("프랑크푸르트", "country", "Germany", "Q_leak_ko_nat"),
        _make_dummy_fit_fact("الإسكندرية", "country", "Egypt", "Q_leak_ar_nat"),
        _make_dummy_fit_fact("横滨", "country", "Japan", "Q_leak_zh_nat"),
        _make_dummy_fit_fact("मायामी", "country", "United States", "Q_leak_hi_nat"),
        _make_dummy_fit_fact("Venise", "country", "Italy", "Q_leak_fr_nat"),
        _make_dummy_fit_fact("Florenz", "country", "Italy", "Q_leak_de_nat"),
        _make_dummy_fit_fact("아틀란티스", "capital", "Fake", "Q_leak_ko_anchor"),
        _make_dummy_fit_fact("亚特兰蒂斯", "capital", "Fake", "Q_leak_zh_anchor"),
        _make_dummy_fit_fact("अटलांटिस", "capital", "Fake", "Q_leak_hi_anchor"),
        _make_dummy_fit_fact("Babylone", "country", "Iraq", "Q_leak_fr_tr_anchor"),
        _make_dummy_fit_fact("Timbuktu", "country", "Mali", "Q_leak_direct_fallback"),
    ]
    augmented = list(all_records) + planted_leaks

    fit_selected, audit = select_disjoint_fit_records_v2(
        augmented,
        val_items=val_items,
        bench2_items=bench2,
        babel_v2_items=babel_v2,
        n_fit=80,
        relations=ALL_RELATIONS,
        seed=42,
    )
    assert audit["zero_overlap_verified"] is True
    assert audit["n_fit_excluded_for_benchmark_overlap"] >= len(planted_leaks)
    selected_subjs = {r.subj for r in fit_selected}
    for leak in planted_leaks:
        assert leak.subj not in selected_subjs

    for leak in planted_leaks:
        with pytest.raises(AssertionError, match="ENTITY OVERLAP VIOLATION"):
            assert_zero_relay_overlap_v2(fit_selected + [leak], val_items, bench2, babel_v2)

    wrong_split = [r for r in all_records if r.split == "POOL_TEST"][0]
    with pytest.raises(AssertionError, match="Non-POOL_FIT"):
        assert_zero_relay_overlap_v2(fit_selected + [wrong_split], val_items, bench2, babel_v2)

    # Confirm all 6-script anchors are in MEMO_ANCHOR_ENTITIES_V2
    for anchor in ("아틀란티스", "أتلانتس", "亚特兰蒂斯", "अटलांटिस", "Atlantide", "Troja"):
        assert anchor in MEMO_ANCHOR_ENTITIES_V2


# ---------------------------------------------------------------------------
# 3. MoERouterCaptureHook: Zero Logit Diff + Exact Top-K + Cleanup (1-Tensor & 3-Tuple!)
# ---------------------------------------------------------------------------


class _TupleStyleTopKRouter(nn.Module):
    """Exact transformers-5.x Qwen3MoeTopKRouter-style module returning (logits, weights, indices)."""

    def __init__(self, hidden_size: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_size) * 0.05)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.reshape(-1, self.hidden_size)
        logits = F.linear(flat, self.weight)
        probs = F.softmax(logits.float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(logits.dtype)
        return logits, topk_w, topk_idx


@torch.no_grad()
def test_moe_router_capture_hook_zero_logit_diff_and_cleanup() -> None:
    # 3a. SyntheticCausalLM(is_moe=True, num_experts=16, top_k=4) — 1-Tensor router output
    moe_model = SyntheticCausalLM(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_layers=8,
        num_heads=4,
        is_moe=True,
        num_experts=16,
        top_k=4,
        expert_intermediate_size=16,
        seed_tag="moe_hook_test_v2",
    ).eval()
    adapter = inspect_model(moe_model, warn_on_post_norm=False)
    assert adapter.is_moe is True

    capture_layers = resolve_moe_capture_layers(adapter, l_mid_star=2, n_layers_window=4)
    assert capture_layers == [2, 3, 4, 5]

    inp = torch.tensor([[5, 12, 33, 44, 55, 66], [5, 19, 27, 41, 55, 66]], dtype=torch.long)
    pos = [2, 3]
    base_logits = moe_model(inp).logits.float()

    hook = MoERouterCaptureHook(adapter, capture_layers, positions=pos, also_capture_last=True)
    with hook:
        hooked_logits = moe_model(inp).logits.float()
        # Simulate KV-cache decode step (seq_len == 1) — must NOT overwrite prefill capture!
        _ = moe_model(inp[:, -1:])

    # Strict bit-for-bit zero logit perturbation!
    assert float((hooked_logits - base_logits).abs().max().item()) == 0.0

    # Verify exact handle cleanup on every touched module!
    for l_idx in capture_layers:
        spec = adapter.get_layer(l_idx)
        assert len(spec.mlp_block._forward_pre_hooks) == 0
        assert spec.router is not None and len(spec.router._forward_hooks) == 0

    # Verify exact captured shapes, valid expert ranges, descending weights, and manual ground truth!
    for l_idx in capture_layers:
        p_ids, p_w = hook.captured_pos[l_idx]
        l_ids, l_w = hook.captured_last[l_idx]
        assert p_ids.shape == (2, 4) and p_w.shape == (2, 4)
        assert l_ids.shape == (2, 4) and l_w.shape == (2, 4)
        assert int(p_ids.min().item()) >= 0 and int(p_ids.max().item()) < 16
        assert torch.all(p_w[:, :-1] >= p_w[:, 1:] - 1e-7)

    # Verify layer 2 captured top-4 experts match direct manual forward computation on layer 2 input!
    manual_x = moe_model.model.embed_tokens(inp)
    for li in range(2):
        manual_x = moe_model.model.layers[li](manual_x)
    layer2 = moe_model.model.layers[2]
    h_attn = manual_x + layer2.self_attn(layer2.input_layernorm(manual_x))
    mlp_in = layer2.post_attention_layernorm(h_attn)
    probs_manual = F.softmax(layer2.mlp.gate(mlp_in).float(), dim=-1)
    exp_w, exp_ids = torch.topk(probs_manual, k=4, dim=-1)
    for bi in range(2):
        assert hook.captured_pos[2][0][bi].tolist() == exp_ids[bi, pos[bi]].tolist()
        assert torch.allclose(hook.captured_pos[2][1][bi], exp_w[bi, pos[bi]], atol=1e-6)
        assert hook.captured_last[2][0][bi].tolist() == exp_ids[bi, -1].tolist()

    # 3b. Verify 3-tuple Qwen3MoeTopKRouter-style output parser directly!
    tuple_router = _TupleStyleTopKRouter(hidden_size=32, num_experts=16, top_k=4).eval()
    tuple_out = tuple_router(mlp_in)
    parsed_ids, parsed_w = MoERouterCaptureHook._extract_topk_from_router_out(
        tuple_out, top_k=4, norm_topk_prob=True
    )
    assert parsed_ids.shape == (2 * 6, 4) and parsed_w.shape == (2 * 6, 4)
    assert torch.equal(parsed_ids, tuple_out[2].long())
    assert torch.allclose(parsed_w, tuple_out[1].float(), atol=1e-6)

    # 3c. Verify Jaccard & sparse cosine math
    assert compute_expert_jaccard([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert compute_expert_jaccard([1, 2], [3, 4]) == 0.0
    assert abs(compute_expert_jaccard([1, 2], [2, 3]) - (1.0 / 3.0)) < 1e-9
    assert abs(compute_sparse_router_cosine([1, 2], [0.6, 0.4], [1, 2], [0.6, 0.4]) - 1.0) < 1e-9
    assert compute_sparse_router_cosine([1, 2], [0.6, 0.4], [3, 4], [0.6, 0.4]) == 0.0


# ---------------------------------------------------------------------------
# 4. Full End-to-End Dryrun (All 9+ Arms, 8-Depth Curve, Hallucination & MoE!)
# ---------------------------------------------------------------------------


def test_full_dryrun_synthetic_end_to_end_depth_curve_and_moe(tmp_path: Path) -> None:
    default_args = build_arg_parser().parse_args([])
    assert default_args.n_fit == 3500
    assert default_args.n_val == 120
    assert default_args.batch_size == 32

    summary = plato_babel_main(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--run-depth-curve",
            "--capture-moe-routing",
            "--sequential-models",
            "--batch-size",
            "32",
            "--seed",
            "42",
            "--out-dir",
            str(tmp_path),
        ]
    )

    summary_path = tmp_path / "plato_babel_summary.json"
    per_fact_path = tmp_path / "plato_babel_per_fact.jsonl"
    assert summary_path.is_file()
    assert per_fact_path.is_file()

    # Strict JSON parse & zero NaN/Inf
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert_no_nan_inf(loaded, "summary")
    assert loaded["suite"] == "plato_babel_v2_flagship"
    assert loaded["overlap_audit"]["zero_overlap_verified"] is True
    assert loaded["models"]["donor_startup_sanity_passed"] is True
    assert loaded["models"]["recipient_startup_sanity_passed"] is True
    assert len(loaded["validation_heatmap_4x4"]) == 16

    # Verify zero items dropped on unused p_in_doc!
    assert loaded["overlap_audit"]["n_dropped_alignment"]["babel_v2"] == 0
    assert loaded["overlap_audit"]["n_dropped_alignment"]["bench2"] == 0

    # Verify strict '\n'-only JSONL & exact 120 + 62 = 182 rows
    rows = read_jsonl_strict(per_fact_path)
    assert_no_nan_inf(rows, "per_fact")
    assert len(rows) == 182
    babel_rows = [r for r in rows if r["benchmark"] == "babel_v2"]
    b2_rows = [r for r in rows if r["benchmark"] == "bench2_same_first_token"]
    assert len(babel_rows) == 120
    assert len(b2_rows) == 62

    # Verify babel_v2 has all 11 arms (including translated_text_relay), while bench2 omits duplicate translated_text_relay!
    expected_babel_arms = set(ARM_ORDER)
    expected_b2_arms = set(BENCH2_ARM_ORDER)
    assert "translated_text_relay" in expected_babel_arms
    assert "translated_text_relay" not in expected_b2_arms

    for r in rows:
        is_babel = r["benchmark"] == "babel_v2"
        exp_arms = expected_babel_arms if is_babel else expected_b2_arms
        assert set(r["arms"].keys()) == exp_arms
        assert isinstance(r["donor_hop1_gen"], str)
        assert isinstance(r["native_script_slot"], str)
        if is_babel:
            assert isinstance(r["donor_translated_en"], str)
            assert isinstance(r["donor_translate_acc"], bool)
        else:
            assert r["donor_translated_en"] is None
            assert r["donor_translate_acc"] is None
        assert isinstance(r["donor_q_direct_e1"], float)
        assert isinstance(r["donor_q_direct_e2"], float)
        assert isinstance(r["recip_q_direct_e1"], float)
        assert isinstance(r["recip_q_direct_e2"], float)
        for arm in exp_arms:
            assert isinstance(r["arms"][arm]["gen_text"], str)
            if r["is_cross_country_bias_item"]:
                assert isinstance(r["arms"][arm]["script_home_hallucination"], bool)
            else:
                assert r["arms"][arm]["script_home_hallucination"] is None
        assert r["moe_routing"] is not None
        assert "p_subj" in r["moe_routing"] and "t_last" in r["moe_routing"]
        for arm_m in ("oracle_english", "plato_babel", "native_script_text_relay", "shuffled_r"):
            assert arm_m in r["moe_routing"]["p_subj"]

    # Verify 8-depth curve with depth-matched shuffled_r!
    dc = loaded["depth_curve"]
    assert len(dc) == len(DEPTH_CURVE_FRACS) == 8
    assert [row["requested_depth_frac"] for row in dc] == list(DEPTH_CURVE_FRACS)
    for row in dc:
        assert row["babel_v2"]["n"] == 120
        assert row["babel_v2"]["depth_matched_shuffled_r"] is True
        assert isinstance(row["babel_v2"]["shuffled_r_acc_hop2"], float)
        assert row["bench2_same_first_token"]["n"] == 62
        assert row["bench2_same_first_token"]["depth_matched_shuffled_r"] is True
        assert 0.0 <= row["babel_v2"]["donor_q_direct_e1_mean"] <= 1.0
        assert 0.0 <= row["bench2_same_first_token"]["donor_q_direct_e1_mean"] <= 1.0

    # Verify Script-Surface Hallucination Audit!
    hal = loaded["benchmarks"]["babel_v2"]["script_surface_hallucination_audit"]
    assert hal["n_eligible_cross_country_items"] == 50
    assert set(hal["by_arm"].keys()) == expected_babel_arms
    assert hal["mcnemar_home_hallucination_native_vs_plato_babel"]["available"] is True
    assert "translated_text_relay" not in loaded["benchmarks"]["bench2_same_first_token"]["arms"]

    # Verify MoE Router Telemetry summary!
    moe_sum = loaded["moe_routing_telemetry"]
    assert moe_sum["enabled"] is True
    assert len(moe_sum["captured_layers"]) == 4
    assert moe_sum["babel_v2"]["n"] == 120
    assert moe_sum["bench2_same_first_token"]["n"] == 62
    for arm_m in ("plato_babel", "native_script_text_relay", "shuffled_r"):
        j_val = moe_sum["babel_v2"]["by_site"]["p_subj"]["arms"][arm_m]["jaccard_vs_oracle_post_mean"]
        assert 0.0 <= j_val <= 1.0

    assert summary["benchmarks"]["babel_v2"]["n"] == 120
    assert set(summary["benchmarks"]["babel_v2"]["by_language"].keys()) == set(BABEL_V2_LANGUAGES)
