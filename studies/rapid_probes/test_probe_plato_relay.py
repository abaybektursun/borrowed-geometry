"""Gate-2 CPU unit tests for Probe 2 (Compositional Late -> Mid Plato-Relay).

Verifies:
  1. Zero entity/alias overlap between `POOL_FIT` and Benchmarks 1, 2, 3 (`assert_zero_relay_overlap`),
     including both positive exclusion and negative failure detection.
  2. Curated Benchmark 2 (Same-First-Token, >= 48 items / >= 12 groups) and Benchmark 3
     (Plato-Babel, >= 50 items across fr/es/de/ru/ja) cleanliness, non-empty aliases,
     matched prefixes, non-conflicting in-group answers, and valid PopQA relations.
  3. Within-relation zero-fixed-point `shuffled_R` derangement invariants.
  4. Strict KV-cache decode guard (`seq_len == 1` & `seq_len <= pos` untouched) for BOTH
     `GuardedResidualKeySwapHook` and `L0EmbeddingSwapHook` (`StateBridge`), plus exact
     `L0` capture-and-swap logit parity and right-padded batched extraction parity.
  5. Full `--dryrun-synthetic --device cpu --dtype float32 --sequential-models` end-to-end
     execution producing valid `plato_relay_summary.json` and strict `\\n`-only
     `plato_relay_per_fact.jsonl` with zero NaN/Inf.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch

from studies.keygraft.lib.data import (
    CLOZE_TEMPLATES,
    FactRecord,
    are_answers_conflicting,
    has_surface_leakage,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
    read_jsonl_strict,
    render_template,
)
from studies.keygraft.lib.hooks import ResidualCaptureHook
from studies.keygraft.lib.models import inspect_model
from studies.rapid_probes.curated_relay_benchmarks import (
    RELAY_FIT_RELATIONS,
    assert_zero_relay_overlap,
    build_benchmark2_same_first_token,
    build_benchmark3_plato_babel,
    build_popqa_relay_items,
    select_disjoint_fit_records,
)
from studies.rapid_probes.probe_plato_relay import (
    GuardedResidualKeySwapHook,
    L0EmbeddingCaptureHook,
    L0EmbeddingSwapHook,
    assert_no_nan_inf,
    build_arg_parser,
    build_synthetic_models_and_tokenizers,
    build_within_relation_derangement,
    evaluate_recipient_arm,
    extract_donor_memo_states,
    extract_recipient_subj_states,
    fit_within_relation_shuffled_procrustes,
    grade_donor_entity_match,
    main as plato_relay_main,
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
# 1. Zero Entity Overlap Between POOL_FIT and Benchmarks 1, 2, 3
# ---------------------------------------------------------------------------


def test_zero_overlap_exclusion_and_negative_detection() -> None:
    all_records = make_synthetic_popqa_fixture(n_per_relation=24)
    bench2 = build_benchmark2_same_first_token()
    bench3 = build_benchmark3_plato_babel()

    val_items = build_popqa_relay_items(
        [r for r in all_records if r.split == "POOL_VAL"],
        benchmark="pool_val",
        n_target=16,
        relations=RELAY_FIT_RELATIONS,
        seed=42,
    )
    bench1 = build_popqa_relay_items(
        [r for r in all_records if r.split == "POOL_TEST"]
        + [_make_dummy_fit_fact("Atlantis", "capital", "Poseidonia", "Q_anchor_in_test")],
        benchmark="bench1_popqa_memo",
        n_target=16,
        relations=RELAY_FIT_RELATIONS,
        seed=42,
    )
    assert all(it.entity_e1 != "Atlantis" for it in bench1)

    # Deliberately plant benchmark entities into POOL_FIT candidates to confirm automatic exclusion!
    planted_leaks = [
        _make_dummy_fit_fact("New Zealand", "capital", "Wellington", "Q_leak_b2_e1"),
        _make_dummy_fit_fact("Wellington", "capital of", "New Zealand", "Q_leak_b2_e2"),
        _make_dummy_fit_fact("Japan", "capital", "Tokyo", "Q_leak_b3_en"),
        _make_dummy_fit_fact("Japon", "capital", "Tokyo", "Q_leak_b3_fr"),
        _make_dummy_fit_fact("Япония", "capital", "Tokyo", "Q_leak_b3_ru"),
        _make_dummy_fit_fact("Atlantis", "capital", "Poseidonia", "Q_leak_anchor"),
    ]
    augmented = list(all_records) + planted_leaks

    fit_selected, audit = select_disjoint_fit_records(
        augmented,
        val_items=val_items,
        bench1_items=bench1,
        bench2_items=bench2,
        bench3_items=bench3,
        n_fit=64,
        relations=RELAY_FIT_RELATIONS,
        seed=42,
    )
    assert audit["zero_overlap_verified"] is True
    assert audit["n_fit_excluded_for_benchmark_overlap"] >= len(planted_leaks)
    selected_subjs = {r.subj for r in fit_selected}
    for leak in planted_leaks:
        assert leak.subj not in selected_subjs

    # Verify assert_zero_relay_overlap FAILS LOUDLY on any single leaked entity (Bench 1, 2, or 3)!
    for leak in planted_leaks:
        with pytest.raises(AssertionError, match="ENTITY OVERLAP VIOLATION"):
            assert_zero_relay_overlap(fit_selected + [leak], val_items, bench1, bench2, bench3)

    # Also verify Bench 1 entity overlap is caught immediately!
    b1_leak = _make_dummy_fit_fact(bench1[0].entity_e1, bench1[0].relation, "FakeObj", "Q_leak_b1_str")
    with pytest.raises(AssertionError, match="ENTITY OVERLAP VIOLATION"):
        assert_zero_relay_overlap(fit_selected + [b1_leak], val_items, bench1, bench2, bench3)

    # Also verify non-POOL_FIT split leakage is caught!
    wrong_split = [r for r in all_records if r.split == "POOL_TEST"][0]
    with pytest.raises(AssertionError, match="Non-POOL_FIT"):
        assert_zero_relay_overlap(fit_selected + [wrong_split], val_items, bench1, bench2, bench3)


# ---------------------------------------------------------------------------
# 2. Curated Benchmark 2 & Benchmark 3 Integrity
# ---------------------------------------------------------------------------


def test_curated_benchmark2_same_first_token_integrity() -> None:
    items = build_benchmark2_same_first_token()
    assert len(items) >= 48

    by_group = defaultdict(list)
    for it in items:
        assert it.benchmark == "bench2_same_first_token"
        assert it.relation in CLOZE_TEMPLATES
        assert it.group_id is not None and len(it.group_id) > 0
        assert it.shared_prefix is not None and len(it.shared_prefix) > 0
        assert it.entity_e1.split()[0] == it.shared_prefix
        assert len(it.entity_e1.split()) >= 2
        assert len(it.e1_aliases) >= 1 and all(a.strip() for a in it.e1_aliases)
        assert len(it.e2_aliases) >= 1 and all(a.strip() for a in it.e2_aliases)
        assert len(it.distractors_e1) == 2
        assert len(it.distractor_e2s) == 2
        assert it.donor_memo_prompt == it.donor_memo_prompt.rstrip()
        c0, c1 = it.donor_e1_char_span
        assert it.donor_memo_prompt[c0:c1] == it.entity_e1
        assert not has_surface_leakage(it.donor_memo_prompt, it.e2_aliases, subject=it.entity_e1)
        by_group[it.group_id].append(it)

    assert len(by_group) >= 12
    _, donor_tok, _, _ = build_synthetic_models_and_tokenizers(
        device=torch.device("cpu"), dtype=torch.float32, seed=42
    )
    for gid, grp_items in by_group.items():
        assert len(grp_items) >= 3, f"Group {gid} has < 3 items"
        rels = {it.relation for it in grp_items}
        assert len(rels) == 1, f"Group {gid} mixes relations: {rels}"
        prefixes = {it.shared_prefix for it in grp_items}
        assert len(prefixes) == 1, f"Group {gid} mixes prefixes: {prefixes}"
        # Pairwise distinct non-conflicting hop-2 answers inside every group!
        for i in range(len(grp_items)):
            for j in range(i + 1, len(grp_items)):
                assert not are_answers_conflicting(grp_items[i].e2_aliases, grp_items[j].e2_aliases)
        # Programmatic exact same Donor first token ID + exact p_in_doc locator!
        first_toks = set()
        for it in grp_items:
            p_doc = locate_subject_last_token(
                donor_tok, it.donor_memo_prompt, it.entity_e1, char_span=it.donor_e1_char_span
            )
            assert p_doc >= 1
            toks = donor_tok(f" {it.entity_e1}", add_special_tokens=False)["input_ids"]
            assert len(toks) >= 2
            first_toks.add(toks[0])
        assert len(first_toks) == 1, f"Group {gid} did not share exact first token ID: {first_toks}"


def test_curated_benchmark3_plato_babel_integrity() -> None:
    items = build_benchmark3_plato_babel()
    assert len(items) >= 50

    langs = defaultdict(list)
    _, donor_tok, _, _ = build_synthetic_models_and_tokenizers(
        device=torch.device("cpu"), dtype=torch.float32, seed=42
    )
    for it in items:
        assert it.benchmark == "bench3_plato_babel"
        assert it.relation in ("capital", "country")
        assert len(it.e1_aliases) >= 1 and all(a.strip() for a in it.e1_aliases)
        assert len(it.e2_aliases) >= 1 and all(a.strip() for a in it.e2_aliases)
        assert len(it.distractors_e1) == 2
        c0, c1 = it.donor_e1_char_span
        assert it.donor_memo_prompt[c0:c1] == it.entity_e1
        assert not has_surface_leakage(it.donor_memo_prompt, it.e2_aliases, subject=it.entity_e1)
        p_doc = locate_subject_last_token(
            donor_tok, it.donor_memo_prompt, it.entity_e1, char_span=it.donor_e1_char_span
        )
        assert p_doc >= 1
        langs[it.language].append(it)

    assert set(langs.keys()) == {"fr", "es", "de", "ru", "ja"}
    for lang, sub in langs.items():
        assert len(sub) >= 10, f"Language {lang} has too few items: {len(sub)}"

    # Japanese entity matching with tightened CJK punctuation / copula boundaries (no と/は/が/だ).
    assert grade_donor_entity_match(" 日本。", ["日本", "Japan"], language="ja")
    assert grade_donor_entity_match(" 京都です", ["京都", "Kyoto"], language="ja")
    assert not grade_donor_entity_match(" 京都は東京です", ["京都", "Kyoto"], language="ja")
    assert not grade_donor_entity_match(" 京都と大阪", ["京都", "Kyoto"], language="ja")
    assert not grade_donor_entity_match(" 東京。", ["京都", "Kyoto"], language="ja")


# ---------------------------------------------------------------------------
# 3. Within-Relation Zero-Fixed-Point Shuffled Procrustes Control + Rank Truncation
# ---------------------------------------------------------------------------


def test_within_relation_shuffled_procrustes_zero_fixed_points() -> None:
    # Verify CLI default --n-fit bumped to 4200 for full-rank 8B fits.
    default_args = build_arg_parser().parse_args([])
    assert default_args.n_fit == 4200

    rels = ["capital"] * 10 + ["country"] * 12 + ["author"] * 8
    perm = build_within_relation_derangement(rels, seed=42)
    assert len(perm) == len(rels)
    assert sorted(perm) == list(range(len(rels)))
    assert all(perm[i] != i for i in range(len(rels)))
    assert all(rels[perm[i]] == rels[i] for i in range(len(rels)))

    # Rank-deficient fit (N=30 < min(d_A=48, d_B=64)) MUST truncate to sample rank N-1=29!
    g = torch.Generator().manual_seed(123)
    z_a = torch.randn((len(rels), 48), generator=g)
    z_b = torch.randn((len(rels), 64), generator=g)
    mp = fit_within_relation_shuffled_procrustes(z_a, z_b, rels, seed=42, device="cpu")
    assert mp.kind == "shuffled_within_rel_derangement"
    assert mp.metadata["n_fixed_points"] == 0
    assert mp.metadata["within_relation_frac"] == 1.0
    assert mp.metadata["truncated_to_sample_rank"] is True
    assert mp.rank == len(rels) - 1
    assert mp.R.shape == (64, 48)


# ---------------------------------------------------------------------------
# 4. KV-Cache Decode Guard (seq_len == 1 untouched) + L0 StateBridge Parity
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_kv_guard_and_l0_statebridge_hook_parity() -> None:
    donor_model, _, recip_model, recip_tok = build_synthetic_models_and_tokenizers(
        device=torch.device("cpu"), dtype=torch.float32, seed=42
    )
    # Test BOTH Dense (donor_model) and MoE (recip_model) models!
    for model in (donor_model, recip_model):
        adapter = inspect_model(model, warn_on_post_norm=False)
        prompt = "The capital city of France is"
        ids = recip_tok(prompt, add_special_tokens=True)["input_ids"]
        pos = locate_subject_last_token(recip_tok, prompt, "France")
        assert pos >= 1 and len(ids) > pos + 1

        inp_prefill = torch.tensor([ids], dtype=torch.long)
        inp_decode_1 = torch.tensor([[ids[-1]]], dtype=torch.long)
        inp_short = torch.tensor([ids[:pos]], dtype=torch.long)  # seq_len == pos -> MUST NOT patch!

        base_prefill = model(inp_prefill).logits.float()
        base_decode_1 = model(inp_decode_1).logits.float()
        base_short = model(inp_short).logits.float()

        # --- 4a. L0 StateBridge Capture & Exact Parity + KV Decode Guard ---
        cap_l0 = L0EmbeddingCaptureHook(adapter, positions=[pos], to_cpu=True)
        with cap_l0:
            _ = model(inp_prefill)
        assert cap_l0.captured is not None
        assert cap_l0.captured.shape == (1, adapter.d_model)

        hook_l0_self = L0EmbeddingSwapHook(adapter, cap_l0.captured, positions=[pos])
        with hook_l0_self:
            parity_logits = model(inp_prefill).logits.float()
            dec_logits = model(inp_decode_1).logits.float()
        assert hook_l0_self.n_prefill_patches == 1
        assert hook_l0_self.n_decode_skips == 1
        assert float((parity_logits - base_prefill).abs().max().item()) < 1e-5
        assert float((dec_logits - base_decode_1).abs().max().item()) == 0.0

        # Non-trivial perturbation at L0 must change prefill logits, NEVER seq_len==1 or seq_len<=pos!
        perturbed_l0 = cap_l0.captured + 3.0
        hook_l0_pert = L0EmbeddingSwapHook(adapter, perturbed_l0, positions=[pos])
        with hook_l0_pert:
            pert_prefill = model(inp_prefill).logits.float()
            pert_decode_1 = model(inp_decode_1).logits.float()
            pert_short = model(inp_short).logits.float()
        assert hook_l0_pert.n_prefill_patches == 1
        assert hook_l0_pert.n_decode_skips == 2
        assert float((pert_prefill - base_prefill).abs().max().item()) > 1e-2
        assert float((pert_decode_1 - base_decode_1).abs().max().item()) == 0.0
        assert float((pert_short - base_short).abs().max().item()) == 0.0

        # --- 4b. Mid-Layer GuardedResidualKeySwapHook Parity + KV Decode Guard ---
        l_mid = adapter.n_layers // 3
        cap_mid = ResidualCaptureHook(adapter, layers=[l_mid], site="layer_output", positions=[pos], to_cpu=True)
        with cap_mid:
            _ = model(inp_prefill)
        z_mid = cap_mid.captured[l_mid]

        hook_mid_self = GuardedResidualKeySwapHook(adapter, l_mid, z_mid, positions=[pos], site="layer_output")
        with hook_mid_self:
            mid_parity = model(inp_prefill).logits.float()
            mid_dec = model(inp_decode_1).logits.float()
        assert hook_mid_self.n_prefill_patches == 1
        assert hook_mid_self.n_decode_skips == 1
        assert float((mid_parity - base_prefill).abs().max().item()) < 1e-5
        assert float((mid_dec - base_decode_1).abs().max().item()) == 0.0

        hook_mid_pert = GuardedResidualKeySwapHook(
            adapter, l_mid, z_mid + 3.0, positions=[pos], site="layer_output"
        )
        with hook_mid_pert:
            mid_pert_prefill = model(inp_prefill).logits.float()
            mid_pert_dec = model(inp_decode_1).logits.float()
            mid_pert_short = model(inp_short).logits.float()
        assert hook_mid_pert.n_prefill_patches == 1
        assert hook_mid_pert.n_decode_skips == 2
        assert float((mid_pert_prefill - base_prefill).abs().max().item()) > 1e-2
        assert float((mid_pert_dec - base_decode_1).abs().max().item()) == 0.0
        assert float((mid_pert_short - base_short).abs().max().item()) == 0.0

    # --- 4c. Silent hook failure MUST raise loudly inside evaluate_recipient_arm ---
    class _DeadNoOpHook:
        def __init__(self) -> None:
            self.n_prefill_patches = 0

        def attach(self) -> "_DeadNoOpHook":
            return self

        def remove(self) -> None:
            pass

    with pytest.raises(RuntimeError, match="Silent hook failure"):
        evaluate_recipient_arm(
            recip_model,
            recip_tok,
            ["The capital city of France is"],
            [locate_subject_last_token(recip_tok, "The capital city of France is", "France")],
            ["Paris"],
            [["Paris"]],
            hook_factory=lambda chunk, pos: _DeadNoOpHook(),
            max_new_tokens=2,
            compute_full_logp=False,
        )


@torch.no_grad()
def test_right_padded_batched_extraction_matches_unbatched() -> None:
    donor_model, donor_tok, recip_model, recip_tok = build_synthetic_models_and_tokenizers(
        device=torch.device("cpu"), dtype=torch.float32, seed=42
    )
    prompts = [
        "The capital city of France is",
        "Geographically, the administrative capital city of New Zealand is",
        "The place Kyoto is located in the country of",
    ]
    subjs = ["France", "New Zealand", "Kyoto"]
    pos_d = [locate_subject_last_token(donor_tok, p, s) for p, s in zip(prompts, subjs)]
    pos_r = [locate_subject_last_token(recip_tok, p, s) for p, s in zip(prompts, subjs)]

    batched_d = extract_donor_memo_states(
        donor_model, donor_tok, prompts, pos_d, late_layers=[8, 12], mid_doc_layer=5, batch_size=3
    )
    unbatched_d = extract_donor_memo_states(
        donor_model, donor_tok, prompts, pos_d, late_layers=[8, 12], mid_doc_layer=5, batch_size=1
    )
    assert float((batched_d["h_late"][8] - unbatched_d["h_late"][8]).abs().max().item()) < 1e-5
    assert float((batched_d["h_late"][12] - unbatched_d["h_late"][12]).abs().max().item()) < 1e-5
    assert float((batched_d["h_mid_doc"] - unbatched_d["h_mid_doc"]).abs().max().item()) < 1e-5
    assert batched_d["tok0_ids"] == unbatched_d["tok0_ids"]

    batched_r = extract_recipient_subj_states(
        recip_model, recip_tok, prompts, pos_r, mid_layers=[4, 7], capture_l0=True, batch_size=3
    )
    unbatched_r = extract_recipient_subj_states(
        recip_model, recip_tok, prompts, pos_r, mid_layers=[4, 7], capture_l0=True, batch_size=1
    )
    assert float((batched_r["h_mid"][4] - unbatched_r["h_mid"][4]).abs().max().item()) < 1e-5
    assert float((batched_r["h_l0"] - unbatched_r["h_l0"]).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 5. Full End-to-End --dryrun-synthetic --device cpu --dtype float32 Run
# ---------------------------------------------------------------------------


def test_dryrun_synthetic_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "plato_relay_dryrun"
    summary = plato_relay_main(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--sequential-models",
            "--out-dir",
            str(out_dir),
            "--n-fit",
            "64",
            "--n-val",
            "16",
            "--n-test",
            "16",
            "--batch-size",
            "8",
            "--seed",
            "42",
        ]
    )

    summary_path = out_dir / "plato_relay_summary.json"
    per_fact_path = out_dir / "plato_relay_per_fact.jsonl"
    assert summary_path.is_file()
    assert per_fact_path.is_file()

    # Strict JSON parsing rejecting NaN / Infinity / -Infinity!
    def _forbid_nonfinite(tok: str) -> None:
        raise AssertionError(f"Non-finite JSON constant encountered: {tok}")

    raw_summary_text = summary_path.read_text(encoding="utf-8")
    loaded_summary = json.loads(raw_summary_text, parse_constant=_forbid_nonfinite)
    assert_no_nan_inf(loaded_summary, "loaded_summary")
    assert loaded_summary["probe"] == "probe2_plato_relay"
    assert loaded_summary["overlap_audit"]["zero_overlap_verified"] is True
    assert loaded_summary["models"]["donor"]["is_moe"] is False
    assert loaded_summary["models"]["recipient"]["is_moe"] is True
    assert loaded_summary["models"]["donor_startup_sanity_passed"] is True
    assert loaded_summary["models"]["recipient_startup_sanity_passed"] is True

    # Verify full 5 x 5 heatmap, 5-layer L0 sweep, host diversity, and ans_seen_in_fit!
    assert len(loaded_summary["validation_heatmap_5x5"]) == 25
    assert len(loaded_summary["validation_l0_sweep"]) == 5
    assert loaded_summary["maps_metadata"]["shuffled_r"]["n_fixed_points"] == 0
    assert loaded_summary["maps_metadata"]["shuffled_l0"]["n_fixed_points"] == 0
    assert loaded_summary["maps_metadata"]["plato_relay"]["svd_dtype"] == "float64"
    assert loaded_summary["overlap_audit"]["host_diversity"]["bench2"]["n_unique_hosts"] > 1
    assert loaded_summary["overlap_audit"]["host_diversity"]["bench3"]["n_unique_hosts"] > 1

    # Verify strict '\n'-only JSONL (no CR bytes, exact line count, zero NaN/Inf)!
    raw_jsonl_bytes = per_fact_path.read_bytes()
    assert b"\r" not in raw_jsonl_bytes
    assert raw_jsonl_bytes.endswith(b"\n")
    per_fact_rows = read_jsonl_strict(per_fact_path)
    assert_no_nan_inf(per_fact_rows, "per_fact_rows")

    b1 = loaded_summary["benchmarks"]["bench1_popqa_memo"]
    b2 = loaded_summary["benchmarks"]["bench2_same_first_token"]
    b3 = loaded_summary["benchmarks"]["bench3_plato_babel"]
    assert b1["n"] >= 8
    assert b2["n"] >= 48
    assert b3["n"] >= 50
    assert len(per_fact_rows) == b1["n"] + b2["n"] + b3["n"]

    # Verify primary grading mode (Bench 1 = clean_no_bcd, curated Bench 2 & 3 = raw) + ans_seen_in_fit!
    for r in per_fact_rows:
        assert "ans_seen_in_fit" in r and isinstance(r["ans_seen_in_fit"], bool)
        assert "host_conflicts_distractor_e2" in r
        assert "text_relay_5tok_slot" in r
        if r["benchmark"] == "bench1_popqa_memo":
            assert r["primary_grade_mode"] == "clean_no_bcd"
        else:
            assert r["primary_grade_mode"] == "raw"
        # NetΔLP0 populated for Procrustes arms, omitted (None) for non-Procrustes arms!
        assert r["arms"]["plato_relay"]["net_dlp0"] is not None
        assert r["arms"]["late_to_l0_single_slot"]["net_dlp0"] is not None
        assert r["arms"]["shuffled_l0"]["net_dlp0"] == 0.0
        assert r["arms"]["wu_1tok_handoff"]["net_dlp0"] is None
        assert r["arms"]["text_relay_5tok"]["net_dlp0"] is None
        assert r["arms"]["self_swap_ceiling"]["net_dlp0"] is None

    # Verify Bench 2 exact same-first-token verification + donor_tok0 field!
    ver = b2["same_first_token_verification"]
    assert ver["n_groups_total"] >= 12
    assert ver["n_groups_exact_same_donor_first_tok"] == ver["n_groups_total"]
    assert "n_groups_verified_with_donor_tok0" in ver

    # Verify all 9 arms + direct unembedding audit are present on all 3 benchmarks!
    expected_arms = {
        "plato_relay",
        "late_to_l0_single_slot",
        "shuffled_l0",
        "mid_doc_swap",
        "pca256",
        "shuffled_r",
        "wu_1tok_handoff",
        "text_relay_5tok",
        "self_swap_ceiling",
    }
    for bres in (b1, b2, b3):
        assert set(bres["arms"].keys()) == expected_arms
        assert "direct_unembedding_audit" in bres
        assert bres["direct_unembedding_audit"]["donor_q_direct_e2_mean"] is not None
        assert bres["direct_unembedding_audit"]["recip_q_direct_e2_mean"] is not None
        assert bres["arms"]["plato_relay"]["mean_net_dlp0"] is not None
        assert bres["arms"]["late_to_l0_single_slot"]["mean_net_dlp0"] is not None
        assert bres["arms"]["wu_1tok_handoff"]["mean_net_dlp0"] is None
        assert bres["arms"]["text_relay_5tok"]["mean_net_dlp0"] is None
        assert bres["arms"]["self_swap_ceiling"]["mean_net_dlp0"] is None

    assert "recip_only_2hop_slice" in b1
    assert set(b3["by_language"].keys()) == {"fr", "es", "de", "ru", "ja"}
    assert summary["timing_sec"]["total"] > 0.0
