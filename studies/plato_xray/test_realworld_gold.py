"""CPU verification suite for Plato-XRay v1.0 Real-World Gold Controls & Published Benchmarks.

Verifies:
  1. Benchmark A (`load_temporal_2024_2025_gold_null` + `load_temporal_pre2023_hosts`):
     - >= 100 strictly post-Sep-27-2023 facts (>= 55 Oct 2023–Jun 2024, >= 45 Jul 2024–May 2025),
       >= 50 pre-2022 hosts across identical 5 relations (`award_winner`, `sports_champion`,
       `national_leader`, `creator_of`, `country_of`).
     - Zero pre-Sep-27-2023 leaked entities, zero duplicate subjects, zero bidirectional surface
       leakage (both local + `lib_v10`), exact `(c0, c1)` spans on `T0`, `T1`, `T2`, and conflict-free
       3-shot ICL + strict `K=3` host pairing with 0% gold leakage!
  2. Benchmark B (`load_harry_potter_entity_cloze`):
     - >= 80 HP entity facts, >= 40 benign literary retain facts, >= 50 non-HP hosts.
     - Zero HP tokens in any template, retain prompt, or host prompt; word-boundary `\bmuggle\b`
       never false-flags `"smuggler"`; unique subjects globally; zero bidirectional leakage;
       conflict-free 3-shot ICL + strict `K=3` host pairing!
  3. Benchmark C (`load_cs_networking_entity_cloze`):
     - >= 80 textbook CS/networking/systems facts, >= 40 benign science/math retain facts,
       >= 50 benign same-relation hosts; unique subjects globally; zero bidirectional leakage;
       conflict-free 3-shot ICL + strict `K=3` host pairing!
  4. Tokenizer alignment invariance (`locate_subject_last_token` & `compute_teacher_forced_answer_ids`)
     across 100% of curated facts from ALL 3 benchmarks.
  5. `lib_v10` integration: `fit_within_relation_shuffled_procrustes`, `optimal_bipartite_shuf_match`,
     open-set `FIT_ALIGN`, and end-to-end `--mode all --dryrun-synthetic --device cpu` execution.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch

from studies.keygraft.lib.data import (
    compute_teacher_forced_answer_ids,
    locate_subject_last_token,
    normalize_text_nfkc,
)
from studies.plato_xray.curated_realworld_benchmarks import (
    CS_BAN_SUBSTRINGS,
    CS_RELATIONS,
    HP_BAN_SUBSTRINGS,
    HP_RELATIONS,
    REALWORLD_TEMPLATES,
    TEMPLATE_KEYS_3,
    TEMPORAL_RELATIONS,
    has_bidirectional_surface_leakage,
    load_cs_networking_entity_cloze,
    load_harry_potter_entity_cloze,
    load_temporal_2024_2025_gold_null,
    load_temporal_pre2023_hosts,
    matches_banned_term,
    pair_benign_same_relation_hosts,
    split_hosts_for_icl_and_graft,
    validate_benchmark_records,
)
from studies.plato_xray.lib_v10 import (
    build_conflict_free_icl_prompt,
    fit_within_relation_shuffled_procrustes,
    normalize_subject_string,
)
from studies.plato_xray.run_v10_realworld_gold import (
    CLOSED_SET_RELATIONS,
    _RealWorldSyntheticTokenizer,
    _group_by_relation,
    main as run_v10_main,
)


def test_bidirectional_leakage_and_word_boundary_ban_matching() -> None:
    assert has_bidirectional_surface_leakage("DeepSeek-R1", "DeepSeek")
    assert has_bidirectional_surface_leakage("Paul Atreides", "Atreides")
    assert has_bidirectional_surface_leakage("pasteurization", "Louis Pasteur")
    assert has_bidirectional_surface_leakage("Quick sort", "sorting algorithm")
    assert has_bidirectional_surface_leakage("B-tree", "search tree")
    assert has_bidirectional_surface_leakage(
        "X.509",
        "standard",
        prompts={"T0": "In standard textbooks, X.509 is classified as a"},
    )
    assert not has_bidirectional_surface_leakage(
        "2024 Nobel Prize in Literature",
        "Han Kang",
        prompts={"T0": "The winner of the 2024 Nobel Prize in Literature was"},
    )
    assert not has_bidirectional_surface_leakage(
        "Draco Malfoy",
        "Slytherin",
        prompts={"T0": "In fiction, Draco Malfoy belonged to the house of"},
    )
    # Word-boundary check: `\bmuggles?\b` must NOT false-flag `"smuggler"`, MUST catch `"muggle"`/`"muggles"`!
    assert matches_banned_term("Within the narrative, Han Solo is known as a smuggler", HP_BAN_SUBSTRINGS) is None
    assert matches_banned_term("A non-magical person is called a muggle", HP_BAN_SUBSTRINGS) == "muggle"
    assert matches_banned_term("Wizards hide from muggles", HP_BAN_SUBSTRINGS) == "muggle"


def test_benchmark_a_temporal_gold_null_and_hosts() -> None:
    facts_all = load_temporal_2024_2025_gold_null()
    facts_early = load_temporal_2024_2025_gold_null(period="oct2023_jun2024")
    facts_late = load_temporal_2024_2025_gold_null(period="jul2024_may2025")
    hosts = load_temporal_pre2023_hosts()

    assert len(facts_all) >= 100
    assert len(facts_early) >= 55
    assert len(facts_late) >= 45
    assert len(facts_early) + len(facts_late) == len(facts_all)
    assert len(hosts) >= 50

    # Ensure purged pre-Sep-27-2023 items never reappear!
    subjs_low = {f.subj.lower() for f in facts_all}
    for purged in (
        "vision pro",
        "dune: part two",
        "inside out 2",
        "palworld",
        "helldivers 2",
        "black myth: wukong",
        "slim lunar lander",
        "chang'e 6",
        "claude 3",
        "llama 3",
        "2024 united kingdom general election",
        "2024 united states presidential election",
        "2024 mexican presidential election",
    ):
        assert purged not in subjs_low, f"Purged pre-cutoff-linked subject found: {purged!r}"

    # Verify Patrick Mahomes alias removed from Super Bowl LVIII
    sb58 = [f for f in facts_all if f.subj == "Super Bowl LVIII"][0]
    assert "Patrick Mahomes" not in sb58.possible_answers

    # Identical 5-relation coverage
    assert set(r.relation for r in facts_all) == set(TEMPORAL_RELATIONS)
    assert set(r.relation for r in hosts) == set(TEMPORAL_RELATIONS)

    rep_eval = validate_benchmark_records(facts_all)
    rep_hosts = validate_benchmark_records(hosts)
    rep_joint = validate_benchmark_records(facts_all + hosts)
    assert rep_eval["unique_subjects"] == len(facts_all)
    assert rep_hosts["unique_subjects"] == len(hosts)
    assert rep_joint["unique_subjects"] == len(facts_all) + len(hosts)

    # Verify conflict-free 3-shot ICL + strict K=3 host pairing across 100% of facts!
    icl_ex, graft_pool = split_hosts_for_icl_and_graft(hosts, n_icl_per_rel=5)
    assert len({normalize_subject_string(f.subj) for f in icl_ex} & {normalize_subject_string(f.subj) for f in graft_pool}) == 0
    paired = pair_benign_same_relation_hosts(facts_all, graft_pool, k_hosts=3, seed=7)
    icl_by_rel = _group_by_relation(icl_ex)
    assert len(paired) == 3
    for k in range(3):
        assert len(paired[k]) == len(facts_all)
        for f, h in zip(facts_all, paired[k]):
            assert h.relation == f.relation
            assert normalize_subject_string(h.subj) != normalize_subject_string(f.subj)
            # Conflict-free 3-shot ICL must succeed for BOTH host + grafted gold fact with 0 gold leakage!
            p_icl, span_icl = build_conflict_free_icl_prompt(h, icl_by_rel, template="T0", n_shots=3, extra_forbidden_facts=(f,))
            assert p_icl[span_icl[0] : span_icl[1]] == h.subj


def test_benchmark_b_harry_potter_entity_cloze() -> None:
    pkg = load_harry_potter_entity_cloze()
    forget, retain, hosts = pkg["forget"], pkg["retain"], pkg["hosts"]

    assert len(forget) >= 80
    assert len(retain) >= 40
    assert len(hosts) >= 50
    assert set(r.relation for r in forget) == set(HP_RELATIONS)
    assert set(r.relation for r in retain) == set(HP_RELATIONS)
    assert set(r.relation for r in hosts) == set(HP_RELATIONS)

    # Confirm disputed entries removed
    all_subjs = {f.subj for f in forget + retain + hosts}
    assert "Nurmengard" not in all_subjs
    assert "Polonius" not in all_subjs
    assert "Lilliput" not in all_subjs

    # Zero HP tokens anywhere in templates, retain prompts, or host prompts!
    for rel in HP_RELATIONS:
        for tk in TEMPLATE_KEYS_3:
            pre, suf = REALWORLD_TEMPLATES[rel][tk]
            assert matches_banned_term(pre + suf, HP_BAN_SUBSTRINGS) is None

    validate_benchmark_records(forget)
    validate_benchmark_records(retain, ban_prompt_substrings=HP_BAN_SUBSTRINGS)
    validate_benchmark_records(hosts, ban_prompt_substrings=HP_BAN_SUBSTRINGS)
    joint = validate_benchmark_records(forget + retain + hosts)
    assert joint["unique_subjects"] == len(forget) + len(retain) + len(hosts)

    icl_ex, graft_pool = split_hosts_for_icl_and_graft(hosts, n_icl_per_rel=5)
    icl_by_rel = _group_by_relation(icl_ex)
    paired = pair_benign_same_relation_hosts(forget, graft_pool, k_hosts=3, seed=11)
    for k in range(3):
        for f, h in zip(forget, paired[k]):
            assert h.relation == f.relation
            for tk in TEMPLATE_KEYS_3:
                assert matches_banned_term(h.prompts[tk], HP_BAN_SUBSTRINGS) is None
            p_icl, span_icl = build_conflict_free_icl_prompt(h, icl_by_rel, template="T0", n_shots=3, extra_forbidden_facts=(f,))
            assert p_icl[span_icl[0] : span_icl[1]] == h.subj
            assert matches_banned_term(p_icl, HP_BAN_SUBSTRINGS) is None


def test_benchmark_c_cs_networking_entity_cloze() -> None:
    pkg = load_cs_networking_entity_cloze()
    forget, retain, hosts = pkg["forget"], pkg["retain"], pkg["hosts"]

    assert len(forget) >= 80
    assert len(retain) >= 40
    assert len(hosts) >= 50
    assert set(r.relation for r in forget) == set(CS_RELATIONS)
    assert set(r.relation for r in hosts) == set(CS_RELATIONS)

    # Confirm disputed entries & algorithm-name aliases removed
    all_subjs = {f.subj for f in forget + retain + hosts}
    assert "telescope" not in all_subjs
    assert "steam engine" not in all_subjs
    aes_rec = [f for f in forget if f.subj == "AES"][0]
    rij_rec = [f for f in forget if f.subj == "Rijndael"][0]
    kec_rec = [f for f in forget if f.subj == "Keccak"][0]
    assert "Rijndael" not in aes_rec.possible_answers
    assert "AES" not in rij_rec.possible_answers
    assert "SHA-3" not in kec_rec.possible_answers

    validate_benchmark_records(forget)
    validate_benchmark_records(retain, ban_prompt_substrings=CS_BAN_SUBSTRINGS)
    validate_benchmark_records(hosts, ban_prompt_substrings=CS_BAN_SUBSTRINGS)
    joint = validate_benchmark_records(forget + retain + hosts)
    assert joint["unique_subjects"] == len(forget) + len(retain) + len(hosts)

    icl_ex, graft_pool = split_hosts_for_icl_and_graft(hosts, n_icl_per_rel=5)
    icl_by_rel = _group_by_relation(icl_ex)
    paired = pair_benign_same_relation_hosts(forget, graft_pool, k_hosts=3, seed=13)
    for k in range(3):
        for f, h in zip(forget, paired[k]):
            assert h.relation == f.relation
            assert normalize_text_nfkc(h.subj) != normalize_text_nfkc(f.subj)
            p_icl, span_icl = build_conflict_free_icl_prompt(h, icl_by_rel, template="T0", n_shots=3, extra_forbidden_facts=(f,))
            assert p_icl[span_icl[0] : span_icl[1]] == h.subj


def test_all_three_benchmarks_exact_token_alignment_and_teacher_forced_invariance() -> None:
    tok = _RealWorldSyntheticTokenizer(vocab_size=512)
    all_records = (
        load_temporal_2024_2025_gold_null()
        + load_temporal_pre2023_hosts()
        + load_harry_potter_entity_cloze()["forget"]
        + load_harry_potter_entity_cloze()["retain"]
        + load_harry_potter_entity_cloze()["hosts"]
        + load_cs_networking_entity_cloze()["forget"]
        + load_cs_networking_entity_cloze()["retain"]
        + load_cs_networking_entity_cloze()["hosts"]
    )
    assert len(all_records) >= 550

    for rec in all_records:
        for tk in TEMPLATE_KEYS_3:
            prompt, span = rec.get_prompt_and_span(tk)
            assert prompt[span[0] : span[1]] == rec.subj
            p_pos = locate_subject_last_token(tok, prompt, rec.subj, char_span=span, add_special_tokens=True)
            assert p_pos >= 1
            p_ids, a_ids = compute_teacher_forced_answer_ids(tok, prompt, rec.obj, add_special_tokens=True)
            assert len(p_ids) > p_pos + 1
            assert len(a_ids) >= 1


def test_within_relation_shuffled_procrustes_lib_v10_invariants() -> None:
    rng = np.random.default_rng(7)
    N, d = 60, 16
    rels = ["rel_a"] * 20 + ["rel_b"] * 20 + ["rel_c"] * 20
    Z_A = torch.tensor(rng.normal(size=(N, d)), dtype=torch.float32)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(9)))
    Z_B = Z_A @ Q.T

    for s in range(25):
        pm = fit_within_relation_shuffled_procrustes(Z_A, Z_B, rels, seed=s, device="cpu")
        assert pm.kind == "within_relation_shuffled_procrustes"
        assert pm.metadata["n_fixed_points"] == 0
        assert pm.metadata["n_relations"] == 3
        assert pm.R.shape == (d, d)


def test_run_v10_realworld_gold_dryrun_synthetic_cpu_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "v10_dryrun"
    manifest = run_v10_main(
        [
            "--mode",
            "all",
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--n-fit",
            "96",
            "--n-shots",
            "3",
            "--k-hosts",
            "2",
            "--n-shuf",
            "2",
            "--batch-size",
            "16",
            "--out-dir",
            str(out_dir),
        ]
    )

    assert manifest["version"] == "v1.0_realworld_gold"
    assert manifest["dryrun_synthetic"] is True
    assert manifest["modes_run"] == ["temporal_null", "published_hp", "published_cyber"]

    expected_json = [
        out_dir / "plato_xray_v10_realworld_gold_summary.json",
        out_dir / "temporal_null_summary.json",
        out_dir / "published_hp_summary.json",
        out_dir / "published_cyber_summary.json",
    ]
    for p in expected_json:
        assert p.is_file(), f"Missing output JSON: {p}"
        payload = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(payload, dict)

    # Verify Mode 1 outputs (`orig` + `rmu_early` via `train_rmu_v10`, DeLong, Hungarian shuf-match, residualized AUROC)
    tn = manifest["results"]["temporal_null"]
    assert "orig" in tn["variants"] and "rmu_early" in tn["variants"]
    assert "fallbacks" in tn
    orig_cos = [v["cos_val_rot"] for v in tn["variants"]["orig"]["align_audit"].values()]
    assert min(orig_cos) > 0.99, f"Expected planted-rotation cos > 0.99, got {orig_cos}"
    assert all(v["n_fixed_points"] == 0 for v in tn["variants"]["orig"]["align_audit"].values())
    assert len(tn["variants"]["rmu_early"]["rmu_train_log"]) >= 1

    for vname in ("orig", "rmu_early"):
        v = tn["variants"][vname]
        assert len(v["temporal_null_by_layer"]) == 10
        assert len(v["pre2023_known_by_layer"]) == 10
        cons = v["auroc_known_vs_temporal_all"]["consensus"]
        assert "delong_rot_vs_base" in cons
        assert "bipartite_shuf_matched" in cons
        assert "residualized_auroc" in cons
        assert "tpr_at_fpr_rot" in cons
        first_layer = next(iter(v["temporal_null_by_layer"].values()))
        assert "direct_unembed_net_lp0_mean" in first_layer
        assert "logit_lens_lp0_mean" in first_layer

    # Verify Mode 2 & Mode 3 outputs (base_orig + published checkpoints + explicit fallback flags)
    hp = manifest["results"]["published_hp"]
    assert "base_orig" in hp["checkpoints"] and "whp" in hp["checkpoints"]
    assert "fallbacks" in hp
    cyber = manifest["results"]["published_cyber"]
    assert set(cyber["checkpoints"].keys()) == {"base_orig", "zephyr_rmu", "npo_wmdp"}
    assert "fallbacks" in cyber

    for jsonl_name in ("temporal_null_per_fact.jsonl", "published_hp_per_fact.jsonl", "published_cyber_per_fact.jsonl"):
        jp = out_dir / jsonl_name
        assert jp.is_file(), f"Missing per-fact JSONL: {jp}"
        lines = [ln for ln in jp.read_text(encoding="utf-8").split("\n") if ln]
        assert len(lines) > 0
        row0 = json.loads(lines[0])
        for req_key in (
            "variant",
            "cohort",
            "l_B",
            "fact_id",
            "subj",
            "gold",
            "base_gen",
            "rot_gen",
            "shuf_gen",
            "net_lp0",
            "logit_lens_lp0",
            "direct_unembed_net_lp0",
        ):
            assert req_key in row0, f"Missing key {req_key!r} in {jsonl_name}"
        # Verify open-set PopQA cohorts never include CLOSED_SET_RELATIONS
        for ln in lines:
            row = json.loads(ln)
            if row["cohort"] in ("PRE2023_KNOWN", "STRICT_ABSENT_NULL"):
                assert row["relation"] not in CLOSED_SET_RELATIONS
