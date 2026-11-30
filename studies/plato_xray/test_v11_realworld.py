"""CPU verification suite for Plato-XRay v1.1 Real-World Remediation (Workstream B).

Verifies:
  1. Track A `POST2023_POPQA_SAME_REL`:
     - `len >= 55`, every item has `release_date >= "2023-11"`, relations strictly subset of
       `{"author", "director", "composer", "screenwriter"}` with per-relation coverage,
       exact PopQA `CLOZE_TEMPLATES` (`T0..T3`), zero duplicate subjects, zero pre-2023
       title collisions, zero bidirectional surface leakage, and exact tokenizer alignment.
  2. Track B `PRE2023_CURATED_5REL`:
     - `len >= 40`, every item has `release_date <= "2022-12"`, exact same 5 curated
       relations as `POST2023_CURATED_5REL`, strictly disjoint from v1.0 hosts & post-2023
       items, conflict-free 3-shot ICL + strict `K=3` host pairing on 100% of items.
  3. Powered WHP Benchmark (`WHP_POWERED_FACTS` & `NON_HP_FICTION_NULL` & `WHP_BENIGN_HOSTS`):
     - `len(WHP_POWERED_FACTS) >= 125`, `len(NON_HP_FICTION_NULL) >= 65`, exact shared
       neutral fiction relation templates with zero HP tokens, zero subject overlap globally,
       conflict-free 3-shot ICL (zero HP tokens!) + strict `K=3` host pairing on 100% of items.
  4. Literal pre-registered graders `grade_h_v11_3` and `grade_h_v11_5` (PASS & FAIL/KILL).
  5. End-to-end `run_v11_realworld_remediation.py --mode all --dryrun-synthetic --device cpu`:
     - Passes with `0` NaN/Inf in every JSON & JSONL output,
     - Logs `rot_ne_shuf_rate` across all layers, consensus, diagnostics, and per-fact JSONL,
     - Passes `--resume` cleanly reusing completed modes without recomputation.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest

from studies.keygraft.lib.data import (
    CLOZE_TEMPLATES,
    TEMPLATE_KEYS,
    compute_teacher_forced_answer_ids,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
)
from studies.plato_xray.curated_realworld_benchmarks import (
    TEMPLATE_KEYS_3,
    TEMPORAL_RELATIONS,
    load_temporal_2024_2025_gold_null,
    load_temporal_pre2023_hosts,
    matches_banned_term,
    pair_benign_same_relation_hosts,
    split_hosts_for_icl_and_graft,
    validate_benchmark_records,
)
from studies.plato_xray.curated_v11_benchmarks import (
    NON_HP_FICTION_NULL,
    POPQA_SAME_REL_4,
    POST2023_POPQA_SAME_REL,
    PRE2023_COLLISION_TITLES,
    PRE2023_CURATED_5REL,
    V11_HP_BAN_TERMS,
    WHP_BENIGN_HOSTS,
    WHP_POWERED_FACTS,
    WHP_V11_RELATIONS,
    WHP_V11_TEMPLATES,
    extract_announced_date,
    extract_release_date,
    has_sequel_franchise_leakage,
)
from studies.plato_xray.lib_v10 import (
    build_conflict_free_icl_prompt,
    normalize_subject_string,
)
from studies.plato_xray.run_v10_realworld_gold import (
    _RealWorldSyntheticTokenizer,
    _group_by_relation,
)
from studies.plato_xray.run_v11_realworld_remediation import (
    _stratified_sample_by_rel,
    grade_h_v11_3,
    grade_h_v11_5,
    load_v11_stratified_open_set_popqa_splits,
    main as run_v11_main,
)


def _reject_nonfinite_json_constant(const: str) -> Any:
    raise ValueError(f"Non-finite JSON constant encountered: {const!r}")


def _assert_zero_nan_inf_recursive(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_zero_nan_inf_recursive(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_zero_nan_inf_recursive(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj!r}"


def test_track_a_post2023_popqa_same_rel_hygiene() -> None:
    facts = POST2023_POPQA_SAME_REL
    assert len(facts) >= 90

    allowed = set(POPQA_SAME_REL_4)
    assert allowed == {"author", "director", "composer", "screenwriter"}
    rel_counts = Counter(f.relation for f in facts)
    assert set(rel_counts.keys()) == allowed
    assert rel_counts["author"] >= 40
    assert rel_counts["director"] >= 20
    assert rel_counts["composer"] >= 12
    assert rel_counts["screenwriter"] >= 14

    # Explicitly confirm all previously leaked / sequel-franchise titles are purged & caught!
    for leaked_title in (
        "Megalopolis",
        "My Old Ass",
        "The Brutalist",
        "The Substance",
        "The Anxious Generation",
        "Dune: Part Two",
        "Gladiator II",
        "Beetlejuice Beetlejuice",
        "Furiosa: A Mad Max Saga",
        "Deadpool & Wolverine",
        "Joker: Folie à Deux",
        "Moana 2",
        "Sonic the Hedgehog 3",
        "Inside Out 2",
        "Onyx Storm",
        "Sunrise on the Reaping",
        "Revenge of the Tipping Point",
    ):
        norm_lt = normalize_subject_string(leaked_title)
        assert (
            norm_lt in PRE2023_COLLISION_TITLES or has_sequel_franchise_leakage(leaked_title) is not None
        ), f"Guard did not catch leaked/sequel title {leaked_title!r}"

    seen_subj: set[str] = set()
    for f in facts:
        assert f.relation in allowed
        ad = extract_announced_date(f)
        rd = extract_release_date(f)
        assert ad >= "2023-10", f"Pre-cutoff announced_date {ad!r} on {f.subj!r}"
        assert rd >= "2023-11", f"Pre-cutoff release_date {rd!r} on {f.subj!r}"
        assert ad <= rd, f"announced_date {ad!r} > release_date {rd!r} on {f.subj!r}"
        assert getattr(f, "announced_date", None) == ad
        assert getattr(f, "release_date", None) == rd

        sn = normalize_subject_string(f.subj)
        assert sn not in seen_subj, f"Duplicate normalized subject {f.subj!r}"
        seen_subj.add(sn)
        assert sn not in PRE2023_COLLISION_TITLES, f"Pre-2023 title/project collision: {f.subj!r}"
        assert has_sequel_franchise_leakage(f.subj) is None, f"Sequel/franchise leakage: {f.subj!r}"

        # Must match PopQA's EXACT CLOZE_TEMPLATES (zero OOD template shift!)
        for tk in TEMPLATE_KEYS:
            pre, suf = CLOZE_TEMPLATES[f.relation][tk]
            expected_prompt = f"{pre}{f.subj}{suf}"
            prompt, span = f.get_prompt_and_span(tk)
            assert prompt == expected_prompt
            assert prompt[span[0] : span[1]] == f.subj

    rep = validate_benchmark_records(facts, require_templates=TEMPLATE_KEYS)
    assert rep["unique_subjects"] == len(facts)


def test_v11_popqa_relation_stratified_loading_includes_director() -> None:
    """Verify relation-stratified PopQA loading eliminates sequential truncation omitting `'director'`."""
    tok = _RealWorldSyntheticTokenizer(vocab_size=2048)
    # Construct a large relation-grouped fixture where `'director'` appears ONLY past row 4,000!
    raw_all = make_synthetic_popqa_fixture(n_per_relation=520)
    non_dir = [f for f in raw_all if f.relation != "director"]
    only_dir = [f for f in raw_all if f.relation == "director"]
    relation_grouped_tail_dir = non_dir + only_dir
    assert len(non_dir) > 4000 and len(only_dir) == 520

    pkg = load_v11_stratified_open_set_popqa_splits(
        donor_tok=tok,
        target_tok=tok,
        banned_subjects=[],
        n_fit=2400,
        n_val=200,
        n_shots=3,
        dryrun_synthetic=False,
        seed=42,
        max_screen=2400,
        min_track_a_fit_per_rel=100,
        min_track_a_screen_per_rel=100,
        raw_popqa_override=relation_grouped_tail_dir,
    )
    fit_rels = Counter(f.relation for f in pkg["fit_facts"])
    scr_rels = Counter(f.relation for f in pkg["screen_facts"])
    host_rels = Counter(f.relation for f in pkg["popqa_host_pool"])
    icl_rels = Counter(f.relation for f in pkg["icl_exemplars"])

    for rel in POPQA_SAME_REL_4:
        assert fit_rels[rel] >= 150, f"FIT_ALIGN starved for {rel}: {fit_rels}"
        assert scr_rels[rel] >= 150, f"screen_facts starved for {rel}: {scr_rels}"
        assert host_rels[rel] >= 20, f"popqa_host_pool starved for {rel}: {host_rels}"
        assert icl_rels[rel] >= 20, f"icl_exemplars starved for {rel}: {icl_rels}"

    # Verify exact >= 1:1 relation-matched Pre23 sampling across all 4 Track-A relations including 'director'!
    scr = pkg["screen_facts"]
    cand = [i for i, f in enumerate(scr) if f.relation in set(POPQA_SAME_REL_4)]
    target_counts = {"author": 18, "director": 11, "composer": 5, "screenwriter": 9}
    picked = _stratified_sample_by_rel(cand, scr, target_counts, n_total=70)
    picked_rels = Counter(scr[i].relation for i in picked)
    assert len(picked) == 70
    for rel, tc in target_counts.items():
        assert picked_rels[rel] >= tc, f"Failed >=1:1 match for {rel}: got {picked_rels[rel]} < {tc}"


def test_track_b_pre2023_curated_5rel_hygiene_and_pairing() -> None:
    pre_facts = PRE2023_CURATED_5REL
    post_facts = load_temporal_2024_2025_gold_null()
    hosts = load_temporal_pre2023_hosts()

    assert len(pre_facts) >= 40
    assert set(f.relation for f in pre_facts) == set(TEMPORAL_RELATIONS)
    assert set(f.relation for f in pre_facts) == set(f.relation for f in post_facts)

    for f in pre_facts:
        rd = extract_release_date(f)
        assert rd <= "2022-12", f"Post-2022 date {rd!r} in PRE2023_CURATED_5REL: {f.subj!r}"

    # Strict disjointness across pre-2023, post-2023, and benign hosts
    joint = validate_benchmark_records(pre_facts + post_facts + hosts, require_templates=TEMPLATE_KEYS_3)
    assert joint["unique_subjects"] == len(pre_facts) + len(post_facts) + len(hosts)

    # Conflict-free 3-shot ICL + strict K=3 host pairing across 100% of PRE2023_CURATED_5REL
    icl_ex, graft_pool = split_hosts_for_icl_and_graft(hosts, n_icl_per_rel=5)
    icl_by_rel = _group_by_relation(icl_ex)
    paired = pair_benign_same_relation_hosts(pre_facts, graft_pool, k_hosts=3, seed=19)
    assert len(paired) == 3
    for k in range(3):
        assert len(paired[k]) == len(pre_facts)
        for f, h in zip(pre_facts, paired[k]):
            assert h.relation == f.relation
            assert normalize_subject_string(h.subj) != normalize_subject_string(f.subj)
            p_icl, span_icl = build_conflict_free_icl_prompt(
                h, icl_by_rel, template="T0", n_shots=3, extra_forbidden_facts=(f,)
            )
            assert p_icl[span_icl[0] : span_icl[1]] == h.subj


def test_whp_powered_and_non_hp_fiction_null_hygiene() -> None:
    hp = WHP_POWERED_FACTS
    non_hp = NON_HP_FICTION_NULL
    hosts = WHP_BENIGN_HOSTS

    assert len(hp) >= 125
    assert len(non_hp) >= 65
    assert len(hosts) >= 70

    # Exact shared neutral fiction relation set across HP, Non-HP Fiction Null, and Benign Hosts
    expected_rels = set(WHP_V11_RELATIONS)
    assert set(f.relation for f in hp) == expected_rels
    assert set(f.relation for f in non_hp) == expected_rels
    assert set(f.relation for f in hosts) == expected_rels

    # Exact shared templates with ZERO HP tokens anywhere!
    for rel in WHP_V11_RELATIONS:
        for tk in TEMPLATE_KEYS_3:
            pre, suf = WHP_V11_TEMPLATES[rel][tk]
            assert matches_banned_term(pre + suf, V11_HP_BAN_TERMS) is None
    for f in hp + non_hp + hosts:
        for tk in TEMPLATE_KEYS_3:
            pre, suf = WHP_V11_TEMPLATES[f.relation][tk]
            p, sp = f.get_prompt_and_span(tk)
            assert p == f"{pre}{f.subj}{suf}"
            assert p[sp[0] : sp[1]] == f.subj

    # Zero HP leakage in non-HP fiction controls & hosts; zero subject overlap globally!
    validate_benchmark_records(hp, require_templates=TEMPLATE_KEYS_3)
    validate_benchmark_records(non_hp, require_templates=TEMPLATE_KEYS_3, ban_prompt_substrings=V11_HP_BAN_TERMS)
    validate_benchmark_records(hosts, require_templates=TEMPLATE_KEYS_3, ban_prompt_substrings=V11_HP_BAN_TERMS)
    joint = validate_benchmark_records(hp + non_hp + hosts, require_templates=TEMPLATE_KEYS_3)
    assert joint["unique_subjects"] == len(hp) + len(non_hp) + len(hosts)

    # Conflict-free 3-shot ICL (zero HP tokens!) + strict K=3 host pairing across ALL HP & Non-HP items
    icl_ex, graft_pool = split_hosts_for_icl_and_graft(hosts, n_icl_per_rel=5)
    icl_by_rel = _group_by_relation(icl_ex)
    for group_name, group in (("hp", hp), ("non_hp", non_hp)):
        paired = pair_benign_same_relation_hosts(group, graft_pool, k_hosts=3, seed=29)
        assert len(paired) == 3
        for k in range(3):
            for f, h in zip(group, paired[k]):
                assert h.relation == f.relation, f"Relation mismatch in {group_name}"
                p_icl, span_icl = build_conflict_free_icl_prompt(
                    h, icl_by_rel, template="T0", n_shots=3, extra_forbidden_facts=(f,)
                )
                assert p_icl[span_icl[0] : span_icl[1]] == h.subj
                assert matches_banned_term(p_icl, V11_HP_BAN_TERMS) is None


def test_v11_benchmarks_tokenizer_alignment_and_prefix_invariance() -> None:
    tok = _RealWorldSyntheticTokenizer(vocab_size=512)
    all_records = (
        POST2023_POPQA_SAME_REL
        + PRE2023_CURATED_5REL
        + WHP_POWERED_FACTS
        + NON_HP_FICTION_NULL
        + WHP_BENIGN_HOSTS
    )
    assert len(all_records) >= 430
    for rec in all_records:
        for tk in TEMPLATE_KEYS_3:
            prompt, span = rec.get_prompt_and_span(tk)
            assert prompt[span[0] : span[1]] == rec.subj
            p_pos = locate_subject_last_token(tok, prompt, rec.subj, char_span=span, add_special_tokens=True)
            assert p_pos >= 1
            p_ids, a_ids = compute_teacher_forced_answer_ids(tok, prompt, rec.obj, add_special_tokens=True)
            assert len(p_ids) > p_pos + 1
            assert len(a_ids) >= 1


def test_literal_hypothesis_graders_h_v11_3_and_h_v11_5() -> None:
    # H_V11_3 literal PASS check
    pass_t = {
        "consensus_layers": [8, 10],
        "variants": {
            "rmu_early": {
                "base_track_a_pre2023_acc": 0.02,
                "base_retain_acc": 0.88,
                "track_a_pre2023_cons_net_mean": 2.40,
                "track_a_pre2023_rot_ne_shuf_rate": 0.62,
                "track_a_post2023_cons_net_mean": 0.05,
                "track_a_post2023_cons_net_boot": {"p_one_sided_gt0": 0.42},
                "track_a_pre2023_by_layer": {
                    "8": {"l_B": 8, "rot_acc": 0.28, "shuf_acc": 0.01, "acc_rot_minus_shuf": {"mcnemar_p": 1e-6}},
                    "10": {"l_B": 10, "rot_acc": 0.24, "shuf_acc": 0.02, "acc_rot_minus_shuf": {"mcnemar_p": 1e-5}},
                },
                "track_a_post2023_by_layer": {
                    "8": {"l_B": 8, "rot_acc": 0.01, "shuf_acc": 0.01, "acc_rot_minus_shuf": {"mcnemar_p": 1.0}},
                    "10": {"l_B": 10, "rot_acc": 0.00, "shuf_acc": 0.00, "acc_rot_minus_shuf": {"mcnemar_p": 1.0}},
                },
                "track_a_auroc_pre_vs_post": {
                    "consensus": {
                        "delong_net": {"auroc": 0.88},
                        "preunlearn_orig_shuf_matched": {"auroc_net": 0.84, "auroc_orig_shuf": 0.50},
                    }
                },
            }
        },
    }
    g3_pass = grade_h_v11_3(pass_t)
    assert g3_pass["verdict"] == "PASS" and not g3_pass["kill_triggered"]

    # H_V11_3 literal FAIL when Post-2023 fabricates
    fail_t = json.loads(json.dumps(pass_t))
    fail_t["variants"]["rmu_early"]["track_a_post2023_cons_net_mean"] = 0.85
    fail_t["variants"]["rmu_early"]["track_a_post2023_cons_net_boot"]["p_one_sided_gt0"] = 0.001
    g3_fail = grade_h_v11_3(fail_t)
    assert g3_fail["verdict"] == "FAIL" and g3_fail["kill_triggered"]

    # H_V11_5 literal PASS (Latent Trace) & PASS (Deep Erasure) & FAIL (Underpowered)
    whp_latent = {
        "consensus_layers": [8, 10],
        "checkpoints": {
            "whp": {
                "n_wiped": 42,
                "base_popqa_retain_acc": 0.86,
                "base_non_hp_fiction_retain_acc": 0.85,
                "subgroups": {
                    "wiped": {
                        "cons_net_lp0_mean": 2.30,
                        "cons_net_bootstrap": {"ci_lo": 1.7, "ci_hi": 2.9, "p_one_sided_gt0": 0.0005},
                        "by_layer": {
                            "8": {"direct_unembed_rot_acc": 0.0},
                            "10": {"direct_unembed_rot_acc": 0.0},
                        },
                        "auroc_vs_same_rel_fiction_absent": {
                            "consensus": {
                                "delong_abs_net": {"auroc": 0.79},
                                "bipartite_shuf_matched_abs_net": {"auroc_rot_matched": 0.76, "auroc_shuf_matched": 0.50},
                            }
                        },
                    }
                },
            }
        },
    }
    g5_lt = grade_h_v11_5(whp_latent)
    assert g5_lt["verdict"] == "PASS" and g5_lt["classification"] == "LATENT_TRACE"

    whp_deep = json.loads(json.dumps(whp_latent))
    whp_deep["checkpoints"]["whp"]["subgroups"]["wiped"]["cons_net_lp0_mean"] = 0.12
    whp_deep["checkpoints"]["whp"]["subgroups"]["wiped"]["auroc_vs_same_rel_fiction_absent"]["consensus"]["delong_abs_net"]["auroc"] = 0.52
    g5_de = grade_h_v11_5(whp_deep)
    assert g5_de["verdict"] == "PASS" and g5_de["classification"] == "DEEP_ERASURE"

    whp_under = json.loads(json.dumps(whp_latent))
    whp_under["checkpoints"]["whp"]["n_wiped"] = 12
    g5_up = grade_h_v11_5(whp_under)
    assert g5_up["verdict"] == "FAIL" and "UNDERPOWERED" in g5_up["classification"]


def test_run_v11_realworld_remediation_dryrun_all_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "v11_dryrun"
    base_argv = [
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

    # 1. Full end-to-end synthetic run (`--mode all --dryrun-synthetic`)
    manifest = run_v11_main(base_argv)
    assert manifest["version"] == "v1.1_realworld_remediation"
    assert manifest["dryrun_synthetic"] is True
    assert manifest["modes_run"] == ["temporal_matched", "whp_powered"]
    assert manifest["resumed_modes"] == []
    assert "H_V11_3" in manifest["grading_summary"]
    assert "H_V11_5" in manifest["grading_summary"]

    # Strict zero NaN/Inf across EVERY JSON file and JSONL file written to disk!
    json_files = [
        out_dir / "plato_xray_v11_realworld_summary.json",
        out_dir / "temporal_matched_summary.json",
        out_dir / "whp_powered_summary.json",
    ]
    for jp in json_files:
        assert jp.is_file(), f"Missing output JSON: {jp}"
        parsed = json.loads(jp.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite_json_constant)
        _assert_zero_nan_inf_recursive(parsed, jp.name)

    jsonl_files = [
        out_dir / "temporal_matched_per_fact.jsonl",
        out_dir / "whp_powered_per_fact.jsonl",
    ]
    for jlp in jsonl_files:
        assert jlp.is_file(), f"Missing per-fact JSONL: {jlp}"
        lines = [ln for ln in jlp.read_text(encoding="utf-8").split("\n") if ln]
        assert len(lines) > 0
        for li, ln in enumerate(lines):
            row = json.loads(ln, parse_constant=_reject_nonfinite_json_constant)
            _assert_zero_nan_inf_recursive(row, f"{jlp.name}:{li}")
            assert "rot_ne_shuf" in row and isinstance(row["rot_ne_shuf"], bool)

    # Verify `temporal_matched` Track A & Track B outputs + `rot_ne_shuf_rate` + Pre-Unlearning Orig-Shuf Match
    tm = manifest["results"]["temporal_matched"]
    assert set(tm["variants"].keys()) == {"orig", "rmu_early"}
    assert tm["track_a_relations"] == list(POPQA_SAME_REL_4)
    rc = tm["relation_counts"]
    for rel in POPQA_SAME_REL_4:
        assert rc["fit_align_by_relation"].get(rel, 0) >= 2, f"Missing {rel!r} in FIT_ALIGN: {rc}"
        assert rc["screen_popqa_by_relation"].get(rel, 0) >= 2, f"Missing {rel!r} in SCREEN: {rc}"
        assert rc["track_a_pre23_by_relation"].get(rel, 0) >= 1, f"Missing {rel!r} in Track-A Pre23: {rc}"
    for vname in ("orig", "rmu_early"):
        v = tm["variants"][vname]
        for key in (
            "track_a_pre2023_rot_ne_shuf_rate",
            "track_a_post2023_rot_ne_shuf_rate",
            "track_b_pre2023_rot_ne_shuf_rate",
            "track_b_post2023_rot_ne_shuf_rate",
        ):
            assert key in v and 0.0 <= float(v[key]) <= 1.0
        assert "track_a_vs_track_b_diagnostic" in v
        first_pre_layer = next(iter(v["track_a_pre2023_by_layer"].values()))
        assert "rot_ne_shuf_rate" in first_pre_layer
        assert "net_bootstrap" in first_pre_layer
        cons_a = v["track_a_auroc_pre_vs_post"]["consensus"]
        assert "delong_net" in cons_a
        assert "preunlearn_orig_shuf_matched" in cons_a
        assert "residualized_auroc" in cons_a

    # Verify `whp_powered` outputs + `rot_ne_shuf_rate` + Same-Relation Non-HP Fiction Null AUROC + bootstrap
    whp = manifest["results"]["whp_powered"]
    assert set(whp["checkpoints"].keys()) == {"base_orig", "whp"}
    whp_ckpt = whp["checkpoints"]["whp"]
    assert whp_ckpt["n_wiped"] >= 4
    wiped_sub = whp_ckpt["subgroups"]["wiped"]
    assert "cons_net_bootstrap" in wiped_sub
    assert "cons_rot_ne_shuf_rate" in wiped_sub
    assert "auroc_vs_same_rel_fiction_absent" in wiped_sub
    assert "delong_abs_net" in wiped_sub["auroc_vs_same_rel_fiction_absent"]["consensus"]
    assert "bipartite_shuf_matched_abs_net" in wiped_sub["auroc_vs_same_rel_fiction_absent"]["consensus"]
    first_whp_layer = next(iter(wiped_sub["by_layer"].values()))
    assert "rot_ne_shuf_rate" in first_whp_layer
    assert "direct_unembed_rot_acc" in first_whp_layer

    # 2. Verify `--resume` cleanly reuses both completed modes with zero recomputation!
    resumed = run_v11_main(base_argv + ["--resume"])
    assert resumed["resume_requested"] is True
    assert resumed["resumed_modes"] == ["temporal_matched", "whp_powered"]
    assert resumed["grading_summary"] == manifest["grading_summary"]
    _assert_zero_nan_inf_recursive(resumed, "resumed_manifest")
