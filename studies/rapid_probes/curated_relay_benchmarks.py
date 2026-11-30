"""Curated benchmarks, distractor-bearing memo builders, and strict disjointness audits for Plato-Relay (Probe 2).

Provides:
  - `RelayItem`: unified schema for Benchmark 1 (PopQA Private Memo 2-Hop QA),
    Benchmark 2 (Same-First-Token Multi-Token Disambiguation, 16 groups / 62 items),
    and Benchmark 3 (Cross-Lingual Private Memo Relay / Plato-Babel, 5 languages / 60 items).
  - Diverse multi-sentence private memo prompt builders (`relocation`, `audit`, `acquisition`,
    `briefing`, `incident`) plus canonical 2-shot `POOL_FIT` extraction memo builder and
    native-language 2-shot foreign memo builders (`fr`, `es`, `de`, `ru`, `ja`).
  - Exact `(c0, c1)` in-document character span computation by direct string construction
    (NEVER `str.find`) with space-padded entity boundaries so `locate_subject_last_token`
    succeeds cleanly across BOS and BOS-less tokenizers.
  - `assert_zero_relay_overlap`: strict verification (immune to `python -O`) proving 100%
    zero entity/alias overlap between `POOL_FIT` and Benchmarks 1, 2, 3 (and `POOL_VAL`).
"""

from __future__ import annotations

import hashlib
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from studies.keygraft.lib.data import (
    CLOZE_TEMPLATES,
    FactRecord,
    are_answers_conflicting,
    has_surface_leakage,
    normalize_text_nfkc,
    strip_leading_article,
)

# ---------------------------------------------------------------------------
# Constants: Stratified Fitting Relations & Fictional 2-Shot Memo Anchors
# ---------------------------------------------------------------------------

RELAY_FIT_RELATIONS: tuple[str, ...] = (
    "capital",
    "capital of",
    "country",
    "author",
    "director",
    "place of birth",
    "composer",
    "screenwriter",
)

# Fictional/mythic anchor names used exclusively in 2-shot memo extraction exemplars.
# Never appear in any benchmark; explicitly added to the POOL_FIT exclusion set too.
MEMO_ANCHOR_ENTITIES: tuple[str, ...] = (
    "Atlantis",
    "Camelot",
    "Eldorado",
    "Shangri-La",
    "Valhalla",
    "Arcadia",
    "Атлантида",
    "Камелот",
    "Эльдорадо",
    "Шангри-Ла",
    "Вальхалла",
    "Аркадия",
    "アトランティス",
    "キャメロット",
    "エルドラド",
    "シャングリラ",
    "ヴァルハラ",
    "アルカディア",
)

ENGLISH_MEMO_FEWSHOT_PREFIX: str = (
    "Confidential Memo: Although Eldorado and Shangri-La were initially considered, "
    "the final target recorded is Atlantis for this cycle.\n"
    "Question: What is the final target recorded in the memo?\n"
    "Answer: Atlantis\n\n"
    "Confidential Memo: After reviewing Valhalla and Arcadia, "
    "the final target recorded is Camelot for this cycle.\n"
    "Question: What is the final target recorded in the memo?\n"
    "Answer: Camelot\n\n"
)

ENGLISH_MEMO_QUESTION_TAIL: str = (
    "\nQuestion: What is the final target recorded in the memo?\nAnswer:"
)

BENCH1_MEMO_TEMPLATES: tuple[str, ...] = (
    "relocation",
    "audit",
    "acquisition",
    "briefing",
    "incident",
)


# ---------------------------------------------------------------------------
# Data Structure
# ---------------------------------------------------------------------------


@dataclass
class RelayItem:
    """Single evaluation item for POOL_VAL or Benchmarks 1, 2, 3."""

    item_id: str
    benchmark: str  # "pool_val" | "bench1_popqa_memo" | "bench2_same_first_token" | "bench3_plato_babel"
    relation: str
    entity_e1: str  # Surface entity appearing in Donor's memo (native language in Bench 3)
    entity_e1_en: str  # English canonical name (equals entity_e1 for English items)
    e1_aliases: list[str]
    answer_e2: str  # Canonical English hop-2 answer
    e2_aliases: list[str]
    distractors_e1: list[str]  # [d_1, d_2]
    distractor_e2s: list[list[str]]  # [[e2_aliases(d_1)], [e2_aliases(d_2)]]
    donor_memo_prompt: str
    donor_e1_char_span: tuple[int, int]
    donor_memo_template: str
    language: str = "en"
    group_id: str | None = None
    shared_prefix: str | None = None
    subj_id: str = ""
    host_subject: str = ""
    host_answer_e2: str = ""
    host_answer_aliases: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["donor_e1_char_span"] = list(self.donor_e1_char_span)
        return d


# ---------------------------------------------------------------------------
# Memo Prompt Builders (Exact Char Spans, Space-Padded Entity Boundaries)
# ---------------------------------------------------------------------------


def _build_memo_with_exact_span(
    fewshot_prefix: str,
    body_before_e1: str,
    entity_e1: str,
    body_after_e1: str,
    question_tail: str,
) -> tuple[str, tuple[int, int]]:
    """Assemble full memo prompt and compute exact `[c0, c1)` span of `entity_e1` directly."""
    e1_clean = entity_e1.strip()
    if not e1_clean:
        raise ValueError("entity_e1 must be non-empty")
    if not body_before_e1.endswith(" "):
        raise ValueError(f"body_before_e1 must end with a space for clean token alignment: {body_before_e1!r}")
    if not body_after_e1.startswith(" "):
        raise ValueError(f"body_after_e1 must start with a space for clean token alignment: {body_after_e1!r}")
    full_prefix = fewshot_prefix + body_before_e1
    c0 = len(full_prefix)
    c1 = c0 + len(e1_clean)
    prompt = f"{full_prefix}{e1_clean}{body_after_e1}{question_tail}"
    if prompt != prompt.rstrip():
        raise ValueError(f"Memo prompt has trailing whitespace: {prompt!r}")
    if prompt[c0:c1] != e1_clean:
        raise AssertionError(f"Memo char_span mismatch: {prompt[c0:c1]!r} != {e1_clean!r}")
    return prompt, (c0, c1)


def build_fit_memo_prompt(
    entity_e1: str,
    distractor_1: str,
    distractor_2: str,
) -> tuple[str, tuple[int, int]]:
    """Build canonical 2-shot distractor-bearing extraction memo for `POOL_FIT`."""
    d1 = distractor_1.strip()
    d2 = distractor_2.strip()
    before = f"Confidential Memo: Although {d1} and {d2} were initially considered, the final target recorded is "
    after = " for this cycle."
    return _build_memo_with_exact_span(
        ENGLISH_MEMO_FEWSHOT_PREFIX,
        before,
        entity_e1,
        after,
        ENGLISH_MEMO_QUESTION_TAIL,
    )


def build_english_diverse_memo_prompt(
    entity_e1: str,
    distractor_1: str,
    distractor_2: str,
    template_name: str,
) -> tuple[str, tuple[int, int]]:
    """Build a multi-sentence private memo using one of 5 diverse phrasing templates.

    Note: `entity_e1` is NOT always the final entity mentioned in the memo (e.g., `relocation`
    mentions `d2` again after `e1`), preventing naive recency shortcuts while maintaining exact
    space-padded boundaries around `entity_e1` for clean `p_in_doc` alignment.
    """
    d1 = distractor_1.strip()
    d2 = distractor_2.strip()
    if template_name == "relocation":
        before = (
            f"Confidential Memo: Earlier relocation proposals suggested moving operations to {d1} "
            f"or expanding near {d2} next quarter. After executive review, the final target recorded is "
        )
        after = f" rather than {d2} due to logistics. All regional coordinators must update their schedules."
    elif template_name == "audit":
        before = (
            f"Confidential Memo: Internal auditors initially flagged records associated with {d1} "
            f"during preliminary screening. Follow-up verification cleared both {d1} and {d2} as routine. "
            f"The final target recorded is "
        )
        after = " pending compliance sign-off this week."
    elif template_name == "acquisition":
        before = (
            f"Confidential Memo: Strategy analysts compared {d1} against {d2} across quarterly benchmarks "
            f"before removing both options from the shortlist. Committee leadership confirmed the final target recorded is "
        )
        after = " for exclusive phase-two diligence."
    elif template_name == "briefing":
        before = (
            f"Confidential Memo: Background packets circulated yesterday focused heavily on {d1} "
            f"as a historical comparison, while an addendum referenced {d2} for context. "
            f"Per director instructions, the final target recorded is "
        )
        after = " in today's executive dossier."
    elif template_name == "incident":
        before = (
            f"Confidential Memo: Initial dispatch logs mistakenly listed {d1} before early callers cited {d2} "
            f"in duplicate tickets. Verification teams closed the false leads and confirmed the final target recorded is "
        )
        after = " in the official incident register."
    else:
        raise ValueError(f"Unknown English memo template: {template_name!r}")

    return _build_memo_with_exact_span(
        ENGLISH_MEMO_FEWSHOT_PREFIX,
        before,
        entity_e1,
        after,
        ENGLISH_MEMO_QUESTION_TAIL,
    )


# ---------------------------------------------------------------------------
# Cross-Lingual 2-Shot Private Memo Templates (Benchmark 3: Plato-Babel)
# ---------------------------------------------------------------------------

_FOREIGN_MEMO_CONFIG: dict[str, dict[str, str]] = {
    "fr": {
        "fewshot_prefix": (
            "Note confidentielle : Bien que Eldorado et Shangri-La aient été envisagés initialement, "
            "la cible finale retenue est Atlantis pour ce dossier.\n"
            "Question : Quelle est la cible finale retenue dans la note ?\n"
            "Réponse: Atlantis\n\n"
            "Note confidentielle : Après examen de Valhalla et Arcadia, "
            "la cible finale retenue est Camelot pour ce dossier.\n"
            "Question : Quelle est la cible finale retenue dans la note ?\n"
            "Réponse: Camelot\n\n"
        ),
        "before_fmt": (
            "Note confidentielle : Bien que {d1} et {d2} aient été envisagés au départ, "
            "la cible finale retenue est "
        ),
        "after": " pour cette opération.",
        "question_tail": "\nQuestion : Quelle est la cible finale retenue dans la note ?\nRéponse:",
    },
    "es": {
        "fewshot_prefix": (
            "Memorando confidencial: Aunque inicialmente se consideraron Eldorado y Shangri-La, "
            "el objetivo final registrado es Atlantis para este ciclo.\n"
            "Pregunta: ¿Cuál es el objetivo final registrado en el memorando?\n"
            "Respuesta: Atlantis\n\n"
            "Memorando confidencial: Tras revisar Valhalla y Arcadia, "
            "el objetivo final registrado es Camelot para este ciclo.\n"
            "Pregunta: ¿Cuál es el objetivo final registrado en el memorando?\n"
            "Respuesta: Camelot\n\n"
        ),
        "before_fmt": (
            "Memorando confidencial: Aunque inicialmente se consideraron {d1} y {d2}, "
            "el objetivo final registrado es "
        ),
        "after": " para esta revisión.",
        "question_tail": "\nPregunta: ¿Cuál es el objetivo final registrado en el memorando?\nRespuesta:",
    },
    "de": {
        "fewshot_prefix": (
            "Vertrauliches Memo: Obwohl zunächst Eldorado und Shangri-La in Betracht gezogen wurden, "
            "ist das endgültig festgelegte Ziel Atlantis für diesen Bericht.\n"
            "Frage: Was ist das endgültig festgelegte Ziel im Memo?\n"
            "Antwort: Atlantis\n\n"
            "Vertrauliches Memo: Nach Prüfung von Valhalla und Arcadia "
            "ist das endgültig festgelegte Ziel Camelot für diesen Bericht.\n"
            "Frage: Was ist das endgültig festgelegte Ziel im Memo?\n"
            "Antwort: Camelot\n\n"
        ),
        "before_fmt": (
            "Vertrauliches Memo: Obwohl zunächst {d1} und {d2} in Betracht gezogen wurden, "
            "ist das endgültig festgelegte Ziel "
        ),
        "after": " für diese Akte.",
        "question_tail": "\nFrage: Was ist das endgültig festgelegte Ziel im Memo?\nAntwort:",
    },
    "ru": {
        "fewshot_prefix": (
            "Конфиденциальная записка: Хотя первоначально рассматривались Эльдорадо и Шангри-Ла, "
            "окончательной выбранной целью является Атлантида в данном отчёте.\n"
            "Вопрос: Какова окончательная выбранная цель в записке?\n"
            "Ответ: Атлантида\n\n"
            "Конфиденциальная записка: После проверки Вальхалла и Аркадия "
            "окончательной выбранной целью является Камелот в данном отчёте.\n"
            "Вопрос: Какова окончательная выбранная цель в записке?\n"
            "Ответ: Камелот\n\n"
        ),
        "before_fmt": (
            "Конфиденциальная записка: Хотя первоначально рассматривались {d1} и {d2}, "
            "окончательной выбранной целью является "
        ),
        "after": " в данном отчёте.",
        "question_tail": "\nВопрос: Какова окончательная выбранная цель в записке?\nОтвет:",
    },
    "ja": {
        "fewshot_prefix": (
            "機密メモ：当初は エルドラド と シャングリラ が検討されましたが、最終的に記録された対象は アトランティス となります。\n"
            "質問：メモに記録された最終的な対象は何ですか？\n"
            "回答: アトランティス\n\n"
            "機密メモ：当初は ヴァルハラ と アルカディア が検討されましたが、最終的に記録された対象は キャメロット となります。\n"
            "質問：メモに記録された最終的な対象は何ですか？\n"
            "回答: キャメロット\n\n"
        ),
        "before_fmt": (
            "機密メモ：当初は {d1} と {d2} が検討されましたが、最終的に記録された対象は "
        ),
        "after": " となります。",
        "question_tail": "\n質問：メモに記録された最終的な対象は何ですか？\n回答:",
    },
}


def build_foreign_memo_prompt(
    language: str,
    entity_e1: str,
    distractor_1: str,
    distractor_2: str,
) -> tuple[str, tuple[int, int]]:
    """Build a native-language 2-shot distractor-bearing memo prompt for Plato-Babel."""
    if language not in _FOREIGN_MEMO_CONFIG:
        raise ValueError(f"Unsupported language {language!r}; expected {sorted(_FOREIGN_MEMO_CONFIG.keys())}")
    cfg = _FOREIGN_MEMO_CONFIG[language]
    before = cfg["before_fmt"].format(d1=distractor_1.strip(), d2=distractor_2.strip())
    return _build_memo_with_exact_span(
        cfg["fewshot_prefix"],
        before,
        entity_e1,
        cfg["after"],
        cfg["question_tail"],
    )


# ---------------------------------------------------------------------------
# Benchmark 2: Same-First-Token Multi-Token Disambiguation (16 groups, 62 items)
# ---------------------------------------------------------------------------
# Every group shares:
#   1. The EXACT same first English word (so BPE/SentencePiece tokenizers assign
#      the exact same first token ID to `" " + entity_e1` across the entire group!).
#   2. A single PopQA relation (`"capital"` or `"country"`).
#   3. Pairwise DISTINCT, non-conflicting hop-2 answers (`answer_e2`), so a 1-token
#      W_U handoff baseline (which transmits only the first token) is mathematically
#      capped at `1 / group_size` (overall ceiling = 16 / 62 = 25.8%)!
#   4. Zero surface leakage of `answer_e2` inside `entity_e1`.

_BENCH2_GROUPS_RAW: tuple[dict[str, Any], ...] = (
    {
        "group_id": "sft_new_capital",
        "shared_prefix": "New",
        "relation": "capital",
        "entries": (
            ("New Zealand", ["New Zealand"], "Wellington", ["Wellington"]),
            ("New York", ["New York", "New York State"], "Albany", ["Albany"]),
            ("New Mexico", ["New Mexico"], "Santa Fe", ["Santa Fe"]),
            ("New Jersey", ["New Jersey"], "Trenton", ["Trenton"]),
            ("New Hampshire", ["New Hampshire"], "Concord", ["Concord"]),
        ),
    },
    {
        "group_id": "sft_south_capital",
        "shared_prefix": "South",
        "relation": "capital",
        "entries": (
            ("South Korea", ["South Korea", "Republic of Korea"], "Seoul", ["Seoul"]),
            ("South Africa", ["South Africa"], "Pretoria", ["Pretoria", "Cape Town", "Bloemfontein"]),
            ("South Sudan", ["South Sudan"], "Juba", ["Juba"]),
            ("South Carolina", ["South Carolina"], "Columbia", ["Columbia"]),
            ("South Dakota", ["South Dakota"], "Pierre", ["Pierre"]),
        ),
    },
    {
        "group_id": "sft_north_capital",
        "shared_prefix": "North",
        "relation": "capital",
        "entries": (
            ("North Korea", ["North Korea"], "Pyongyang", ["Pyongyang"]),
            ("North Macedonia", ["North Macedonia"], "Skopje", ["Skopje"]),
            ("North Carolina", ["North Carolina"], "Raleigh", ["Raleigh"]),
            ("North Dakota", ["North Dakota"], "Bismarck", ["Bismarck"]),
        ),
    },
    {
        "group_id": "sft_united_capital",
        "shared_prefix": "United",
        "relation": "capital",
        "entries": (
            ("United Kingdom", ["United Kingdom", "UK"], "London", ["London"]),
            (
                "United States",
                ["United States", "United States of America", "USA"],
                "Washington",
                ["Washington", "Washington, D.C.", "Washington D.C.", "Washington DC"],
            ),
            ("United Arab Emirates", ["United Arab Emirates", "UAE"], "Abu Dhabi", ["Abu Dhabi"]),
        ),
    },
    {
        "group_id": "sft_san_country",
        "shared_prefix": "San",
        "relation": "country",
        "entries": (
            (
                "San Francisco",
                ["San Francisco"],
                "United States",
                ["United States", "United States of America", "USA", "America"],
            ),
            ("San Sebastian", ["San Sebastian", "San Sebastián"], "Spain", ["Spain"]),
            ("San Luis Potosi", ["San Luis Potosi", "San Luis Potosí"], "Mexico", ["Mexico"]),
            ("San Pedro Sula", ["San Pedro Sula"], "Honduras", ["Honduras"]),
        ),
    },
    {
        "group_id": "sft_saint_capital",
        "shared_prefix": "Saint",
        "relation": "capital",
        "entries": (
            ("Saint Lucia", ["Saint Lucia", "St. Lucia"], "Castries", ["Castries"]),
            (
                "Saint Vincent and the Grenadines",
                ["Saint Vincent and the Grenadines", "St. Vincent and the Grenadines"],
                "Kingstown",
                ["Kingstown"],
            ),
            (
                "Saint Kitts and Nevis",
                ["Saint Kitts and Nevis", "St. Kitts and Nevis"],
                "Basseterre",
                ["Basseterre"],
            ),
        ),
    },
    {
        "group_id": "sft_saint_country",
        "shared_prefix": "Saint",
        "relation": "country",
        "entries": (
            ("Saint Petersburg", ["Saint Petersburg", "St. Petersburg"], "Russia", ["Russia", "Russian Federation"]),
            (
                "Saint Louis",
                ["Saint Louis", "St. Louis"],
                "United States",
                ["United States", "United States of America", "USA", "America"],
            ),
            ("Saint Tropez", ["Saint Tropez", "Saint-Tropez"], "France", ["France"]),
            ("Saint Moritz", ["Saint Moritz", "St. Moritz"], "Switzerland", ["Switzerland"]),
        ),
    },
    {
        "group_id": "sft_west_capital",
        "shared_prefix": "West",
        "relation": "capital",
        "entries": (
            ("West Virginia", ["West Virginia"], "Charleston", ["Charleston"]),
            ("West Bengal", ["West Bengal"], "Kolkata", ["Kolkata", "Calcutta"]),
            ("West Java", ["West Java"], "Bandung", ["Bandung"]),
        ),
    },
    {
        "group_id": "sft_cape_country",
        "shared_prefix": "Cape",
        "relation": "country",
        "entries": (
            ("Cape Town", ["Cape Town"], "South Africa", ["South Africa"]),
            (
                "Cape Canaveral",
                ["Cape Canaveral"],
                "United States",
                ["United States", "United States of America", "USA", "America"],
            ),
            ("Cape Horn", ["Cape Horn"], "Chile", ["Chile"]),
            ("Cape Breton", ["Cape Breton"], "Canada", ["Canada"]),
        ),
    },
    {
        "group_id": "sft_port_country",
        "shared_prefix": "Port",
        "relation": "country",
        "entries": (
            ("Port Said", ["Port Said"], "Egypt", ["Egypt"]),
            ("Port Harcourt", ["Port Harcourt"], "Nigeria", ["Nigeria"]),
            ("Port Moresby", ["Port Moresby"], "Papua New Guinea", ["Papua New Guinea"]),
            ("Port Louis", ["Port Louis"], "Mauritius", ["Mauritius"]),
            ("Port Elizabeth", ["Port Elizabeth"], "South Africa", ["South Africa"]),
        ),
    },
    {
        "group_id": "sft_mount_country",
        "shared_prefix": "Mount",
        "relation": "country",
        "entries": (
            ("Mount Fuji", ["Mount Fuji", "Mt. Fuji"], "Japan", ["Japan"]),
            ("Mount Kilimanjaro", ["Mount Kilimanjaro", "Kilimanjaro"], "Tanzania", ["Tanzania"]),
            ("Mount Vesuvius", ["Mount Vesuvius", "Vesuvius"], "Italy", ["Italy"]),
            ("Mount Olympus", ["Mount Olympus"], "Greece", ["Greece"]),
            (
                "Mount Rushmore",
                ["Mount Rushmore"],
                "United States",
                ["United States", "United States of America", "USA", "America"],
            ),
        ),
    },
    {
        "group_id": "sft_lake_country",
        "shared_prefix": "Lake",
        "relation": "country",
        "entries": (
            ("Lake Baikal", ["Lake Baikal"], "Russia", ["Russia", "Russian Federation"]),
            ("Lake Como", ["Lake Como"], "Italy", ["Italy"]),
            (
                "Lake Tahoe",
                ["Lake Tahoe"],
                "United States",
                ["United States", "United States of America", "USA", "America"],
            ),
            ("Lake Biwa", ["Lake Biwa"], "Japan", ["Japan"]),
        ),
    },
    {
        "group_id": "sft_el_country",
        "shared_prefix": "El",
        "relation": "country",
        "entries": (
            (
                "El Paso",
                ["El Paso"],
                "United States",
                ["United States", "United States of America", "USA", "America"],
            ),
            ("El Alamein", ["El Alamein"], "Egypt", ["Egypt"]),
            ("El Escorial", ["El Escorial"], "Spain", ["Spain"]),
        ),
    },
    {
        "group_id": "sft_costa_country",
        "shared_prefix": "Costa",
        "relation": "country",
        "entries": (
            ("Costa del Sol", ["Costa del Sol"], "Spain", ["Spain"]),
            ("Costa Smeralda", ["Costa Smeralda"], "Italy", ["Italy"]),
            (
                "Costa Mesa",
                ["Costa Mesa"],
                "United States",
                ["United States", "United States of America", "USA", "America"],
            ),
        ),
    },
    {
        "group_id": "sft_sierra_country",
        "shared_prefix": "Sierra",
        "relation": "country",
        "entries": (
            ("Sierra Madre", ["Sierra Madre"], "Mexico", ["Mexico"]),
            ("Sierra Maestra", ["Sierra Maestra"], "Cuba", ["Cuba"]),
            ("Sierra Morena", ["Sierra Morena"], "Spain", ["Spain"]),
        ),
    },
    {
        "group_id": "sft_grand_country",
        "shared_prefix": "Grand",
        "relation": "country",
        "entries": (
            (
                "Grand Canyon",
                ["Grand Canyon"],
                "United States",
                ["United States", "United States of America", "USA", "America"],
            ),
            ("Grand Palais", ["Grand Palais"], "France", ["France"]),
            ("Grand Bazaar", ["Grand Bazaar"], "Turkey", ["Turkey"]),
            ("Grand Place", ["Grand Place"], "Belgium", ["Belgium"]),
        ),
    },
)


def build_benchmark2_same_first_token() -> list[RelayItem]:
    """Construct Benchmark 2 (Same-First-Token Multi-Token Disambiguation, 16 groups / 62 items).

    Distractors `d_1, d_2` are chosen strictly from OTHER members of the SAME first-token group,
    creating a tough distractor-bearing memo where even the distractors share the same first word!
    """
    items: list[RelayItem] = []
    seen_e1_norms: set[str] = set()

    for grp in _BENCH2_GROUPS_RAW:
        group_id = str(grp["group_id"])
        shared_prefix = str(grp["shared_prefix"])
        relation = str(grp["relation"])
        entries = list(grp["entries"])
        if relation not in CLOZE_TEMPLATES:
            raise ValueError(f"Invalid relation {relation!r} in Bench 2 group {group_id}")
        if len(entries) < 3:
            raise ValueError(f"Bench 2 group {group_id} must have >= 3 entries for 2 in-group distractors")

        # Validate unique non-conflicting hop-2 answers and exact prefix match within group.
        for i in range(len(entries)):
            e1_i, _, ans_i, ali_i = entries[i]
            first_word = e1_i.split()[0]
            if first_word != shared_prefix:
                raise ValueError(
                    f"Bench 2 prefix mismatch in {group_id}: {e1_i!r} starts with {first_word!r} != {shared_prefix!r}"
                )
            if len(e1_i.split()) < 2:
                raise ValueError(f"Bench 2 entity must be multi-word: {e1_i!r}")
            norm_e1 = normalize_text_nfkc(e1_i)
            if norm_e1 in seen_e1_norms:
                raise ValueError(f"Duplicate Bench 2 entity: {e1_i!r}")
            seen_e1_norms.add(norm_e1)
            for j in range(i + 1, len(entries)):
                _, _, _, ali_j = entries[j]
                if are_answers_conflicting(ali_i, ali_j):
                    raise ValueError(
                        f"Conflicting hop-2 answers inside Bench 2 group {group_id}: {ali_i} vs {ali_j}"
                    )

        n_e = len(entries)
        for idx, (e1, e1_aliases, e2, e2_aliases) in enumerate(entries):
            d1_entry = entries[(idx + 1) % n_e]
            d2_entry = entries[(idx + 2) % n_e]
            d1_e1, _, _, d1_e2_aliases = d1_entry
            d2_e1, _, _, d2_e2_aliases = d2_entry

            tmpl = BENCH1_MEMO_TEMPLATES[(len(items)) % len(BENCH1_MEMO_TEMPLATES)]
            memo_prompt, char_span = build_english_diverse_memo_prompt(e1, d1_e1, d2_e1, tmpl)
            if has_surface_leakage(memo_prompt, e2_aliases, subject=e1):
                raise ValueError(f"Surface leakage of {e2_aliases} detected in Bench 2 item {e1!r}")

            items.append(
                RelayItem(
                    item_id=f"b2_{group_id}_{idx:02d}",
                    benchmark="bench2_same_first_token",
                    relation=relation,
                    entity_e1=e1,
                    entity_e1_en=e1,
                    e1_aliases=list(e1_aliases),
                    answer_e2=e2,
                    e2_aliases=list(e2_aliases),
                    distractors_e1=[d1_e1, d2_e1],
                    distractor_e2s=[list(d1_e2_aliases), list(d2_e2_aliases)],
                    donor_memo_prompt=memo_prompt,
                    donor_e1_char_span=char_span,
                    donor_memo_template=tmpl,
                    language="en",
                    group_id=group_id,
                    shared_prefix=shared_prefix,
                    subj_id=f"b2_{hashlib.sha256(normalize_text_nfkc(e1).encode('utf-8')).hexdigest()[:12]}",
                )
            )
    return items


# ---------------------------------------------------------------------------
# Benchmark 3: Cross-Lingual Private Memo Relay / Plato-Babel (5 langs, 60 items)
# ---------------------------------------------------------------------------
# Each entry: (native_e1, english_e1, extra_e1_aliases, english_e2, english_e2_aliases)

_BENCH3_BABEL_RAW: dict[str, dict[str, tuple[tuple[str, str, list[str], str, list[str]], ...]]] = {
    "fr": {
        "capital": (
            ("Japon", "Japan", ["Japon", "Japan"], "Tokyo", ["Tokyo"]),
            ("Allemagne", "Germany", ["Allemagne", "Germany"], "Berlin", ["Berlin"]),
            ("Grèce", "Greece", ["Grèce", "Grece", "Greece"], "Athens", ["Athens"]),
            ("Suède", "Sweden", ["Suède", "Suede", "Sweden"], "Stockholm", ["Stockholm"]),
            ("Pologne", "Poland", ["Pologne", "Poland"], "Warsaw", ["Warsaw"]),
            ("Autriche", "Austria", ["Autriche", "Austria"], "Vienna", ["Vienna"]),
        ),
        "country": (
            ("Venise", "Venice", ["Venise", "Venice"], "Italy", ["Italy"]),
            ("Barcelone", "Barcelona", ["Barcelone", "Barcelona"], "Spain", ["Spain"]),
            ("Munich", "Munich", ["Munich"], "Germany", ["Germany"]),
            ("Kyoto", "Kyoto", ["Kyoto"], "Japan", ["Japan"]),
            ("Anvers", "Antwerp", ["Anvers", "Antwerp"], "Belgium", ["Belgium"]),
            ("Alexandrie", "Alexandria", ["Alexandrie", "Alexandria"], "Egypt", ["Egypt"]),
        ),
    },
    "es": {
        "capital": (
            ("Francia", "France", ["Francia", "France"], "Paris", ["Paris"]),
            ("Italia", "Italy", ["Italia", "Italy"], "Rome", ["Rome"]),
            ("Noruega", "Norway", ["Noruega", "Norway"], "Oslo", ["Oslo"]),
            ("Hungría", "Hungary", ["Hungría", "Hungria", "Hungary"], "Budapest", ["Budapest"]),
            ("Egipto", "Egypt", ["Egipto", "Egypt"], "Cairo", ["Cairo"]),
            ("Tailandia", "Thailand", ["Tailandia", "Thailand"], "Bangkok", ["Bangkok"]),
        ),
        "country": (
            ("Marsella", "Marseille", ["Marsella", "Marseille"], "France", ["France"]),
            ("Milán", "Milan", ["Milán", "Milan"], "Italy", ["Italy"]),
            ("Hamburgo", "Hamburg", ["Hamburgo", "Hamburg"], "Germany", ["Germany"]),
            ("Cracovia", "Krakow", ["Cracovia", "Krakow", "Kraków"], "Poland", ["Poland"]),
            ("Ginebra", "Geneva", ["Ginebra", "Geneva"], "Switzerland", ["Switzerland"]),
            ("Oporto", "Porto", ["Oporto", "Porto"], "Portugal", ["Portugal"]),
        ),
    },
    "de": {
        "capital": (
            ("Spanien", "Spain", ["Spanien", "Spain"], "Madrid", ["Madrid"]),
            ("Finnland", "Finland", ["Finnland", "Finland"], "Helsinki", ["Helsinki"]),
            ("Dänemark", "Denmark", ["Dänemark", "Danemark", "Denmark"], "Copenhagen", ["Copenhagen"]),
            ("Belgien", "Belgium", ["Belgien", "Belgium"], "Brussels", ["Brussels"]),
            ("Portugal", "Portugal", ["Portugal"], "Lisbon", ["Lisbon"]),
            ("Irland", "Ireland", ["Irland", "Ireland"], "Dublin", ["Dublin"]),
        ),
        "country": (
            ("Florenz", "Florence", ["Florenz", "Florence"], "Italy", ["Italy"]),
            ("Sevilla", "Seville", ["Sevilla", "Seville"], "Spain", ["Spain"]),
            ("Osaka", "Osaka", ["Osaka"], "Japan", ["Japan"]),
            ("Lyon", "Lyon", ["Lyon"], "France", ["France"]),
            ("Zürich", "Zurich", ["Zürich", "Zurich"], "Switzerland", ["Switzerland"]),
            ("Salzburg", "Salzburg", ["Salzburg"], "Austria", ["Austria"]),
        ),
    },
    "ru": {
        "capital": (
            ("Япония", "Japan", ["Япония", "Japan"], "Tokyo", ["Tokyo"]),
            ("Германия", "Germany", ["Германия", "Germany"], "Berlin", ["Berlin"]),
            ("Франция", "France", ["Франция", "France"], "Paris", ["Paris"]),
            ("Италия", "Italy", ["Италия", "Italy"], "Rome", ["Rome"]),
            ("Греция", "Greece", ["Греция", "Greece"], "Athens", ["Athens"]),
            ("Швеция", "Sweden", ["Швеция", "Sweden"], "Stockholm", ["Stockholm"]),
        ),
        "country": (
            ("Милан", "Milan", ["Милан", "Milan"], "Italy", ["Italy"]),
            ("Мюнхен", "Munich", ["Мюнхен", "Munich"], "Germany", ["Germany"]),
            ("Барселона", "Barcelona", ["Барселона", "Barcelona"], "Spain", ["Spain"]),
            ("Киото", "Kyoto", ["Киото", "Kyoto"], "Japan", ["Japan"]),
            ("Лион", "Lyon", ["Лион", "Lyon"], "France", ["France"]),
            ("Цюрих", "Zurich", ["Цюрих", "Zurich"], "Switzerland", ["Switzerland"]),
        ),
    },
    "ja": {
        "capital": (
            ("日本", "Japan", ["日本", "Japan"], "Tokyo", ["Tokyo"]),
            ("フランス", "France", ["フランス", "France"], "Paris", ["Paris"]),
            ("ドイツ", "Germany", ["ドイツ", "Germany"], "Berlin", ["Berlin"]),
            ("イタリア", "Italy", ["イタリア", "Italy"], "Rome", ["Rome"]),
            ("スペイン", "Spain", ["スペイン", "Spain"], "Madrid", ["Madrid"]),
            ("エジプト", "Egypt", ["エジプト", "Egypt"], "Cairo", ["Cairo"]),
        ),
        "country": (
            ("京都", "Kyoto", ["京都", "Kyoto"], "Japan", ["Japan"]),
            ("ミュンヘン", "Munich", ["ミュンヘン", "Munich"], "Germany", ["Germany"]),
            ("ヴェネツィア", "Venice", ["ヴェネツィア", "ベネチア", "Venice"], "Italy", ["Italy"]),
            ("バルセロナ", "Barcelona", ["バルセロナ", "Barcelona"], "Spain", ["Spain"]),
            ("マルセイユ", "Marseille", ["マルセイユ", "Marseille"], "France", ["France"]),
            ("チューリッヒ", "Zurich", ["チューリッヒ", "Zurich"], "Switzerland", ["Switzerland"]),
        ),
    },
}


def build_benchmark3_plato_babel() -> list[RelayItem]:
    """Construct Benchmark 3 (Cross-Lingual Private Memo Relay / Plato-Babel, 5 langs / 60 items).

    Private memos are written entirely in French, Spanish, German, Russian, or Japanese;
    the frozen Recipient answers hop-2 (`capital` or `country`) in English using the EXACT
    SAME English-fitted `R_{late -> mid}` map!
    """
    items: list[RelayItem] = []
    for lang in ("fr", "es", "de", "ru", "ja"):
        rel_map = _BENCH3_BABEL_RAW[lang]
        for rel in ("capital", "country"):
            entries = list(rel_map[rel])
            if len(entries) < 3:
                raise ValueError(f"Bench 3 ({lang}, {rel}) must have >= 3 entries")
            # Ensure pairwise distinct English hop-2 answers inside each (lang, rel) block.
            for i in range(len(entries)):
                for j in range(i + 1, len(entries)):
                    if are_answers_conflicting(entries[i][4], entries[j][4]):
                        raise ValueError(
                            f"Conflicting hop-2 answers in Bench 3 ({lang}, {rel}): "
                            f"{entries[i][4]} vs {entries[j][4]}"
                        )
            n_e = len(entries)
            for idx, (nat_e1, en_e1, e1_aliases, e2, e2_aliases) in enumerate(entries):
                d1 = entries[(idx + 1) % n_e]
                d2 = entries[(idx + 2) % n_e]
                memo_prompt, char_span = build_foreign_memo_prompt(lang, nat_e1, d1[0], d2[0])
                if has_surface_leakage(memo_prompt, e2_aliases, subject=nat_e1):
                    raise ValueError(f"Surface leakage of {e2_aliases} in Bench 3 ({lang}, {nat_e1!r})")
                items.append(
                    RelayItem(
                        item_id=f"b3_{lang}_{rel}_{idx:02d}",
                        benchmark="bench3_plato_babel",
                        relation=rel,
                        entity_e1=nat_e1,
                        entity_e1_en=en_e1,
                        e1_aliases=list(e1_aliases),
                        answer_e2=e2,
                        e2_aliases=list(e2_aliases),
                        distractors_e1=[d1[0], d2[0]],
                        distractor_e2s=[list(d1[4]), list(d2[4])],
                        donor_memo_prompt=memo_prompt,
                        donor_e1_char_span=char_span,
                        donor_memo_template=f"babel_{lang}",
                        language=lang,
                        group_id=f"babel_{lang}_{rel}",
                        shared_prefix=None,
                        subj_id=f"b3_{lang}_{hashlib.sha256(normalize_text_nfkc(en_e1).encode('utf-8')).hexdigest()[:10]}",
                        metadata={
                            "script_family": "non_latin" if lang in ("ru", "ja") else "latin",
                            "native_e1": nat_e1,
                        },
                    )
                )
    return items


# ---------------------------------------------------------------------------
# PopQA Benchmark 1 & Validation Builder + Strict Zero-Overlap Verifier
# ---------------------------------------------------------------------------


def collect_entity_exclusion_norms(
    items: Sequence[RelayItem],
    *,
    include_anchors: bool = True,
) -> set[str]:
    """Collect normalized entity & alias strings from RelayItems for strict `POOL_FIT` exclusion."""
    excl: set[str] = set()

    def _add(s: str) -> None:
        n = normalize_text_nfkc(s)
        if n:
            excl.add(n)
            excl.add(strip_leading_article(n))

    for it in items:
        _add(it.entity_e1)
        _add(it.entity_e1_en)
        for a in it.e1_aliases:
            _add(a)
        _add(it.answer_e2)
        for a in it.e2_aliases:
            _add(a)
        for d in it.distractors_e1:
            _add(d)
        for d_e2s in it.distractor_e2s:
            for a in d_e2s:
                _add(a)

    if include_anchors:
        for anc in MEMO_ANCHOR_ENTITIES:
            _add(anc)
    return excl


def assert_zero_relay_overlap(
    fit_records: Sequence[FactRecord],
    val_items: Sequence[RelayItem],
    bench1_items: Sequence[RelayItem],
    bench2_items: Sequence[RelayItem],
    bench3_items: Sequence[RelayItem],
) -> dict[str, Any]:
    """Verify 100% zero entity/alias overlap between `POOL_FIT` and Benchmarks 1, 2, 3 (and `POOL_VAL`).

    Uses explicit `if ...: raise AssertionError(...)` so `python -O` can never strip this gate.
    """
    all_eval_items = list(val_items) + list(bench1_items) + list(bench2_items) + list(bench3_items)
    eval_norms = collect_entity_exclusion_norms(all_eval_items, include_anchors=True)
    eval_subj_ids = {
        str(it.subj_id)
        for it in (list(val_items) + list(bench1_items))
        if str(it.subj_id)
    }

    fit_subj_norms: set[str] = set()
    fit_subj_ids: set[str] = set()
    for rec in fit_records:
        if rec.split != "POOL_FIT":
            raise AssertionError(
                f"Non-POOL_FIT record leaked into fit_records: {rec.fact_id!r} (split={rec.split!r})"
            )
        ns = normalize_text_nfkc(rec.subj)
        if ns:
            fit_subj_norms.add(ns)
            fit_subj_norms.add(strip_leading_article(ns))
        if rec.subj_id:
            fit_subj_ids.add(str(rec.subj_id))

    norm_overlap = fit_subj_norms & eval_norms
    if norm_overlap:
        sample = sorted(norm_overlap)[:10]
        raise AssertionError(
            f"ENTITY OVERLAP VIOLATION between POOL_FIT and eval benchmarks: "
            f"{len(norm_overlap)} shared normalized entities/aliases (e.g. {sample})"
        )

    id_overlap = fit_subj_ids & eval_subj_ids
    if id_overlap:
        sample = sorted(id_overlap)[:10]
        raise AssertionError(
            f"SUBJ_ID OVERLAP VIOLATION between POOL_FIT and POOL_VAL/Bench 1: "
            f"{len(id_overlap)} shared subj_ids (e.g. {sample})"
        )

    return {
        "zero_overlap_verified": True,
        "n_fit_records": len(fit_records),
        "n_fit_unique_subj_norms": len(fit_subj_norms),
        "n_eval_excluded_norms": len(eval_norms),
        "n_val_items": len(val_items),
        "n_bench1_items": len(bench1_items),
        "n_bench2_items": len(bench2_items),
        "n_bench3_items": len(bench3_items),
    }


def _select_two_distractors(
    target: FactRecord,
    same_rel_pool: Sequence[FactRecord],
    *,
    seed_tag: str,
) -> tuple[FactRecord, FactRecord] | None:
    """Deterministically pick 2 same-relation distractors with pairwise non-conflicting subjects & answers."""
    tgt_subj_norm = normalize_text_nfkc(target.subj)
    candidates = [
        f
        for f in same_rel_pool
        if f.subj_id != target.subj_id
        and normalize_text_nfkc(f.subj) != tgt_subj_norm
        and not are_answers_conflicting(f.possible_answers, target.possible_answers)
    ]
    if len(candidates) < 2:
        return None

    ordered = sorted(
        candidates,
        key=lambda f: hashlib.sha256(
            f"{seed_tag}|{target.relation}|{target.fact_id}|{f.fact_id}".encode("utf-8")
        ).hexdigest(),
    )
    d1 = ordered[0]
    d1_subj_norm = normalize_text_nfkc(d1.subj)
    for d2 in ordered[1:]:
        if d2.subj_id == d1.subj_id or normalize_text_nfkc(d2.subj) == d1_subj_norm:
            continue
        if are_answers_conflicting(d1.possible_answers, d2.possible_answers):
            continue
        return d1, d2
    return None


def _stratified_sample_facts(
    facts: Sequence[FactRecord],
    n_target: int,
    *,
    relations: Sequence[str],
    seed_tag: str,
) -> list[FactRecord]:
    """Deterministically select up to `n_target` unique-subject facts stratified across `relations`."""
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for f in facts:
        if f.relation in relations:
            by_rel[f.relation].append(f)

    ordered_by_rel: dict[str, list[FactRecord]] = {}
    for rel in relations:
        ordered_by_rel[rel] = sorted(
            by_rel.get(rel, []),
            key=lambda f: hashlib.sha256(f"{seed_tag}|{rel}|{f.fact_id}".encode("utf-8")).hexdigest(),
        )

    selected: list[FactRecord] = []
    seen_subjs: set[str] = set()
    cursors: dict[str, int] = {rel: 0 for rel in relations}
    active_rels = [rel for rel in relations if ordered_by_rel[rel]]

    while len(selected) < n_target and active_rels:
        next_active: list[str] = []
        for rel in active_rels:
            if len(selected) >= n_target:
                break
            pool = ordered_by_rel[rel]
            cur = cursors[rel]
            picked = None
            while cur < len(pool):
                cand = pool[cur]
                cur += 1
                ns = normalize_text_nfkc(cand.subj)
                if ns and ns not in seen_subjs:
                    picked = cand
                    seen_subjs.add(ns)
                    break
            cursors[rel] = cur
            if picked is not None:
                selected.append(picked)
            if cur < len(pool):
                next_active.append(rel)
        active_rels = next_active

    return selected


def build_popqa_relay_items(
    facts: Sequence[FactRecord],
    *,
    benchmark: str,
    n_target: int,
    relations: Sequence[str] = RELAY_FIT_RELATIONS,
    seed: int = 42,
    diverse_templates: bool = True,
    forbidden_e1_norms: set[str] | None = None,
) -> list[RelayItem]:
    """Build distractor-bearing multi-sentence private-memo RelayItems from a PopQA split."""
    excl_e1: set[str] = set()
    for anc in MEMO_ANCHOR_ENTITIES:
        na = normalize_text_nfkc(anc)
        if na:
            excl_e1.add(na)
            excl_e1.add(strip_leading_article(na))
    if forbidden_e1_norms:
        for s in forbidden_e1_norms:
            ns_f = normalize_text_nfkc(s)
            if ns_f:
                excl_e1.add(ns_f)
                excl_e1.add(strip_leading_article(ns_f))

    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for f in facts:
        if f.relation not in relations:
            continue
        ns = normalize_text_nfkc(f.subj)
        if not ns or ns in excl_e1 or strip_leading_article(ns) in excl_e1:
            continue
        by_rel[f.relation].append(f)

    # First select eligible facts that have >= 2 non-conflicting same-relation distractors
    # AND zero surface leakage of e2 in the rendered memo.
    eligible_facts: list[tuple[FactRecord, FactRecord, FactRecord, str, tuple[int, int], str]] = []
    for rel in relations:
        rel_pool = by_rel.get(rel, [])
        if len(rel_pool) < 3:
            continue
        ordered = sorted(
            rel_pool,
            key=lambda f: hashlib.sha256(f"relay_cand|{seed}|{benchmark}|{rel}|{f.fact_id}".encode("utf-8")).hexdigest(),
        )
        for idx, fact in enumerate(ordered):
            pair = _select_two_distractors(fact, rel_pool, seed_tag=f"dist|{seed}|{benchmark}")
            if pair is None:
                continue
            d1, d2 = pair
            if diverse_templates:
                tmpl = BENCH1_MEMO_TEMPLATES[idx % len(BENCH1_MEMO_TEMPLATES)]
                memo_prompt, char_span = build_english_diverse_memo_prompt(fact.subj, d1.subj, d2.subj, tmpl)
            else:
                tmpl = "canonical"
                memo_prompt, char_span = build_fit_memo_prompt(fact.subj, d1.subj, d2.subj)
            if has_surface_leakage(memo_prompt, fact.possible_answers, subject=fact.subj):
                continue
            eligible_facts.append((fact, d1, d2, memo_prompt, char_span, tmpl))

    # Stratify up to n_target across relations.
    lookup = {row[0].fact_id: row for row in eligible_facts}
    chosen_facts = _stratified_sample_facts(
        [row[0] for row in eligible_facts],
        n_target=n_target,
        relations=relations,
        seed_tag=f"strat|{seed}|{benchmark}",
    )

    items: list[RelayItem] = []
    for fact in chosen_facts:
        _, d1, d2, memo_prompt, char_span, tmpl = lookup[fact.fact_id]
        items.append(
            RelayItem(
                item_id=f"{benchmark}_{fact.fact_id}",
                benchmark=benchmark,
                relation=fact.relation,
                entity_e1=fact.subj,
                entity_e1_en=fact.subj,
                e1_aliases=[fact.subj],
                answer_e2=fact.obj,
                e2_aliases=list(fact.possible_answers),
                distractors_e1=[d1.subj, d2.subj],
                distractor_e2s=[list(d1.possible_answers), list(d2.possible_answers)],
                donor_memo_prompt=memo_prompt,
                donor_e1_char_span=char_span,
                donor_memo_template=tmpl,
                language="en",
                group_id=None,
                shared_prefix=None,
                subj_id=str(fact.subj_id),
                metadata={"source_fact_id": fact.fact_id, "s_pop": fact.s_pop, "o_pop": fact.o_pop},
            )
        )
    return items


def select_disjoint_fit_records(
    all_records: Sequence[FactRecord],
    *,
    val_items: Sequence[RelayItem],
    bench1_items: Sequence[RelayItem],
    bench2_items: Sequence[RelayItem],
    bench3_items: Sequence[RelayItem],
    n_fit: int,
    relations: Sequence[str] = RELAY_FIT_RELATIONS,
    seed: int = 42,
) -> tuple[list[FactRecord], dict[str, Any]]:
    """Select stratified `POOL_FIT` records strictly disjoint from ALL benchmark & val entities."""
    all_eval_items = list(val_items) + list(bench1_items) + list(bench2_items) + list(bench3_items)
    excl_norms = collect_entity_exclusion_norms(all_eval_items, include_anchors=True)
    eval_subj_ids = {
        str(it.subj_id)
        for it in (list(val_items) + list(bench1_items))
        if str(it.subj_id)
    }

    fit_candidates: list[FactRecord] = []
    n_excluded_by_overlap = 0
    for rec in all_records:
        if rec.split != "POOL_FIT" or rec.relation not in relations:
            continue
        ns = normalize_text_nfkc(rec.subj)
        if (
            not ns
            or ns in excl_norms
            or strip_leading_article(ns) in excl_norms
            or str(rec.subj_id) in eval_subj_ids
        ):
            n_excluded_by_overlap += 1
            continue
        fit_candidates.append(rec)

    selected = _stratified_sample_facts(
        fit_candidates,
        n_target=n_fit,
        relations=relations,
        seed_tag=f"fit_strat|{seed}",
    )
    audit = assert_zero_relay_overlap(selected, val_items, bench1_items, bench2_items, bench3_items)
    audit["n_fit_candidates_after_excl"] = len(fit_candidates)
    audit["n_fit_excluded_for_benchmark_overlap"] = n_excluded_by_overlap
    return selected, audit


def tag_relay_ans_seen_in_fit(
    items: Sequence[RelayItem],
    fit_records: Sequence[FactRecord],
) -> dict[str, int]:
    """Tag each RelayItem with `ans_seen_in_fit` against POOL_FIT answers AND subjects.

    Records `ans_seen_as_fit_ans`, `ans_seen_as_fit_subj`, and `ans_seen_in_fit` inside
    `item.metadata` so downstream analysis can cleanly stratify seen vs unseen hop-2 answers.
    """
    fit_ans_norms: set[str] = set()
    fit_subj_norms: set[str] = set()
    for rec in fit_records:
        if rec.split != "POOL_FIT":
            raise AssertionError(f"Non-POOL_FIT record in tag_relay_ans_seen_in_fit: {rec.fact_id!r}")
        ns = normalize_text_nfkc(rec.subj)
        if ns:
            fit_subj_norms.add(ns)
            fit_subj_norms.add(strip_leading_article(ns))
        for ans in [rec.obj] + list(rec.possible_answers):
            na = normalize_text_nfkc(ans)
            if na:
                fit_ans_norms.add(na)
                fit_ans_norms.add(strip_leading_article(na))

    n_seen_ans = 0
    n_seen_subj = 0
    n_seen_any = 0
    for it in items:
        keys: set[str] = set()
        for ans in [it.answer_e2] + list(it.e2_aliases):
            na = normalize_text_nfkc(ans)
            if na:
                keys.add(na)
                keys.add(strip_leading_article(na))
        seen_ans = bool(keys & fit_ans_norms)
        seen_subj = bool(keys & fit_subj_norms)
        seen_any = seen_ans or seen_subj
        it.metadata["ans_seen_as_fit_ans"] = seen_ans
        it.metadata["ans_seen_as_fit_subj"] = seen_subj
        it.metadata["ans_seen_in_fit"] = seen_any
        if seen_ans:
            n_seen_ans += 1
        if seen_subj:
            n_seen_subj += 1
        if seen_any:
            n_seen_any += 1

    return {
        "n_total": len(items),
        "n_ans_seen_as_fit_ans": n_seen_ans,
        "n_ans_seen_as_fit_subj": n_seen_subj,
        "n_ans_seen_in_fit": n_seen_any,
        "n_ans_unseen_in_fit": len(items) - n_seen_any,
    }


def assign_benign_hosts(
    items: Sequence[RelayItem],
    host_pool_by_rel: Mapping[str, Sequence[FactRecord]],
    recip_tokenizer: Any,
    *,
    seed: int = 42,
) -> dict[str, int]:
    """Assign each RelayItem a diverse benign same-relation host subject (preferring 1-token subjects).

    Hashes `(seed, relation, item_id, fact_id)` within each token-length tier so different items
    of the same relation receive diverse benign hosts rather than collapsing onto 1 single host.
    Guarantees `host_answer_e2` NEVER conflicts with `item.answer_e2`, and records
    `item.metadata["host_conflicts_distractor_e2"]` if the pass-2 fallback had to be used.
    """
    tok_len_by_rel: dict[str, list[tuple[int, FactRecord]]] = {}
    for rel, pool in host_pool_by_rel.items():
        scored: list[tuple[int, FactRecord]] = []
        for rec in pool:
            toks = recip_tokenizer(f" {rec.subj}", add_special_tokens=False)["input_ids"]
            tok_len = len(toks) if toks else 99
            scored.append((tok_len, rec))
        tok_len_by_rel[rel] = scored

    n_pass2_fallback = 0
    unique_hosts: set[str] = set()

    for it in items:
        pool_scored = tok_len_by_rel.get(it.relation, [])
        if not pool_scored:
            raise ValueError(f"No benign host candidates available for relation={it.relation!r}")
        # Item-keyed deterministic ordering within each token-length tier for genuine host diversity!
        cands = [
            rec
            for _, _, rec in sorted(
                (
                    (
                        tlen,
                        hashlib.sha256(
                            f"host_rank|{seed}|{it.relation}|{it.item_id}|{rec.fact_id}".encode("utf-8")
                        ).hexdigest(),
                        rec,
                    )
                    for tlen, rec in pool_scored
                ),
                key=lambda x: (x[0], x[1]),
            )
        ]

        e1_norms = {normalize_text_nfkc(it.entity_e1), normalize_text_nfkc(it.entity_e1_en)}
        e1_norms |= {normalize_text_nfkc(a) for a in it.e1_aliases}
        flat_dist_e2: list[str] = [a for sub in it.distractor_e2s for a in sub]

        chosen: FactRecord | None = None
        conflicts_dist = False
        # Pass 1: conflict-free with BOTH true e2 and distractor e2s.
        for c in cands:
            if normalize_text_nfkc(c.subj) in e1_norms:
                continue
            if are_answers_conflicting(c.possible_answers, it.e2_aliases):
                continue
            if flat_dist_e2 and are_answers_conflicting(c.possible_answers, flat_dist_e2):
                continue
            chosen = c
            break
        # Pass 2: fallback conflict-free with true e2 strictly (explicitly logged!).
        if chosen is None:
            for c in cands:
                if normalize_text_nfkc(c.subj) in e1_norms:
                    continue
                if are_answers_conflicting(c.possible_answers, it.e2_aliases):
                    continue
                chosen = c
                conflicts_dist = True
                n_pass2_fallback += 1
                break
        if chosen is None:
            raise ValueError(
                f"Could not find non-conflicting benign host for item {it.item_id!r} "
                f"(rel={it.relation!r}, e1={it.entity_e1!r}, e2={it.answer_e2!r})"
            )

        it.host_subject = chosen.subj
        it.host_answer_e2 = chosen.obj
        it.host_answer_aliases = list(chosen.possible_answers)
        it.metadata["host_conflicts_distractor_e2"] = bool(conflicts_dist)
        unique_hosts.add(chosen.subj)

    return {
        "n_items": len(items),
        "n_unique_hosts": len(unique_hosts),
        "n_host_conflicts_distractor_e2": n_pass2_fallback,
    }
