"""Plato-Babel Deep-Dive Flagship Suite: Compositional Late -> Mid Cross-Lingual Concept Teleport."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from studies.plato_babel.benchmarks_v2 import (
    BABEL_V2_LANGUAGES,
    MEMO_ANCHOR_ENTITIES_V2,
    MEMO_LANGUAGES_V2,
    SCRIPT_FAMILY_BY_LANG,
    SCRIPT_HOME_COUNTRY,
    assert_zero_relay_overlap_v2,
    assign_benign_hosts_v2,
    build_direct_2hop_prompt,
    build_native_memo_prompt_v2,
    build_plato_babel_v2,
    build_translate_to_en_prompt,
    detect_script_home_hallucination,
    grade_donor_entity_match_v2,
    select_disjoint_fit_records_v2,
    strip_accents,
)

__all__ = [
    "BABEL_V2_LANGUAGES",
    "MEMO_ANCHOR_ENTITIES_V2",
    "MEMO_LANGUAGES_V2",
    "SCRIPT_FAMILY_BY_LANG",
    "SCRIPT_HOME_COUNTRY",
    "assert_zero_relay_overlap_v2",
    "assign_benign_hosts_v2",
    "build_direct_2hop_prompt",
    "build_native_memo_prompt_v2",
    "build_plato_babel_v2",
    "build_translate_to_en_prompt",
    "detect_script_home_hallucination",
    "grade_donor_entity_match_v2",
    "select_disjoint_fit_records_v2",
    "strip_accents",
]
