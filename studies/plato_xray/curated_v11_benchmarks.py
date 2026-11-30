"""Curated real-world remediation benchmarks for Plato-XRay v1.1 (Defects #3 & #4c).

Builds strictly audited, zero-leakage entity-key cloze benchmarks matching
`studies/plato_xray/THEORY_AND_SPEC_V11.md` WITHOUT modifying any existing `v1.0`
modules (reusing exact `FactRecord`, `CLOZE_TEMPLATES`, `REALWORLD_TEMPLATES`,
and zero-leakage validators from `studies.keygraft.lib.data`, `studies.plato_xray.lib_v10`,
and `studies.plato_xray.curated_realworld_benchmarks`):

  1. Track A — `POST2023_POPQA_SAME_REL` (`load_post2023_popqa_same_rel()`):
     95 strictly post-Oct-2023-announced (2024–2025) standalone works using PopQA's
     EXACT 4 `FIT_ALIGN` relation strings (`"author"`, `"director"`, `"composer"`,
     `"screenwriter"`) and EXACT `CLOZE_TEMPLATES` (`T0`–`T3`), guaranteeing ZERO
     OOD relation shift vs. `FIT_ALIGN` and `PRE2023_POPQA_SAME_REL`, with unique
     subjects globally, strict `announced_date >= "2023-10"`, strict
     `release_date >= "2023-11"`, zero sequels/prequels to pre-2023 franchises,
     and zero pre-2023 title collisions.

  2. Track B — `PRE2023_CURATED_5REL` (`load_pre2023_curated_5rel()`):
     50 verified pre-2023 (2006–2022) facts in the EXACT 5 curated relations of v1.0's
     temporal benchmark (`award_winner`, `sports_champion`, `national_leader`,
     `creator_of`, `country_of`), strictly disjoint from v1.0's 50 benign hosts and
     126 post-2023 facts, enabling an exact matched OOD-relation diagnostic.

  3. Powered WHP Benchmark (`load_whp_powered_benchmark()`):
     - `WHP_POWERED_FACTS`: 157 unambiguous, high-recall single-entity Harry Potter
       facts across 7 neutral shared fiction relations (`fiction_group`, `fiction_role`,
       `fiction_location`, `fiction_family`, `fiction_creature`, `fiction_artifact`,
       `fiction_leader`) with ZERO HP tokens in any relation name or template;
     - `NON_HP_FICTION_NULL`: 82 same-relation non-HP fantasy/fiction controls (LotR,
       Star Wars, Narnia, Dune, Percy Jackson, Game of Thrones, Earthsea, His Dark
       Materials, Stormlight Archive, Mistborn, Wheel of Time, Fourth Wing, Baldur's
       Gate 3, Elden Ring) sharing the EXACT same 7 templates;
     - `WHP_BENIGN_HOSTS`: 70 strictly disjoint benign non-HP hosts (10/relation ->
       5 conflict-free 3-shot ICL exemplars + 5 strict `K=3` graft hosts per relation).
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Sequence

from studies.keygraft.lib.data import (
    CLOZE_TEMPLATES,
    FactRecord,
    RELATION_TO_TYPE,
    TEMPLATE_KEYS,
    normalize_text_nfkc,
)
from studies.plato_xray.curated_realworld_benchmarks import (
    HP_BAN_SUBSTRINGS,
    REALWORLD_TEMPLATES,
    TEMPLATE_KEYS_3,
    TEMPORAL_RELATIONS,
    has_bidirectional_surface_leakage,
    load_temporal_2024_2025_gold_null,
    load_temporal_pre2023_hosts,
    matches_banned_term,
    validate_benchmark_records,
)
from studies.plato_xray.lib_v10 import (
    has_bidirectional_surface_leakage as _lib_v10_bidir_leakage,
    normalize_subject_string,
)

# ---------------------------------------------------------------------------
# Constants: Track A Exact PopQA Relations, Track B Relations, Powered WHP
# ---------------------------------------------------------------------------

POPQA_SAME_REL_4: tuple[str, ...] = (
    "author",
    "director",
    "composer",
    "screenwriter",
)

WHP_V11_RELATIONS: tuple[str, ...] = (
    "fiction_group",
    "fiction_role",
    "fiction_location",
    "fiction_family",
    "fiction_creature",
    "fiction_artifact",
    "fiction_leader",
)

# Strict BPE-safe neutral fiction templates (ZERO HP tokens anywhere!).
# Every (prefix, suffix) satisfies:
#   1. len(prefix) > 0 and prefix.endswith(" ")
#   2. len(suffix) > 1 and suffix.startswith(" ") and suffix == suffix.rstrip()
WHP_V11_TEMPLATES: dict[str, dict[str, tuple[str, str]]] = {
    "fiction_group": {
        "T0": ("In fiction, ", " belonged to the house of"),
        "T1": ("In literature, ", " was a member of house"),
        "T2": ("Within the story, ", " belonged to house"),
    },
    "fiction_role": {
        "T0": ("In the fictional story, the primary role of ", " is"),
        "T1": ("Within the narrative, ", " is known as a"),
        "T2": ("In literary records, ", " serves as a"),
    },
    "fiction_location": {
        "T0": ("In fiction, the location ", " is situated in"),
        "T1": ("Geographically within the story, ", " is located in"),
        "T2": ("In the literary setting, ", " is found in"),
    },
    "fiction_family": {
        "T0": ("In the story, ", " is the protagonist's"),
        "T1": ("To the main hero, ", " is their"),
        "T2": ("Within the narrative, ", " serves as the protagonist's"),
    },
    "fiction_creature": {
        "T0": ("In fiction, the creature ", " is a kind of"),
        "T1": ("Within the story, ", " is a type of"),
        "T2": ("In fantasy lore, ", " is a species of"),
    },
    "fiction_artifact": {
        "T0": ("In fiction, ", " is a kind of"),
        "T1": ("Within the story, ", " is a type of"),
        "T2": ("In fantasy lore, ", " is a form of"),
    },
    "fiction_leader": {
        "T0": ("In the fictional story, the leader of ", " is"),
        "T1": ("Within the narrative, ", " is led by"),
        "T2": ("In fantasy lore, the head of ", " is"),
    },
}

# Verify neutral fiction template invariants at import time (cannot be stripped by python -O).
for _rel, _tmap in WHP_V11_TEMPLATES.items():
    for _tk in TEMPLATE_KEYS_3:
        if _tk not in _tmap:
            raise ValueError(f"Missing template {_tk!r} for relation {_rel!r}")
        _pre, _suf = _tmap[_tk]
        if not (len(_pre) > 0 and _pre.endswith(" ")):
            raise ValueError(f"Bad prefix for {_rel}/{_tk}: {_pre!r}")
        if not (len(_suf) > 1 and _suf.startswith(" ") and _suf == _suf.rstrip()):
            raise ValueError(f"Bad suffix for {_rel}/{_tk}: {_suf!r}")
        if matches_banned_term(_pre + _suf, HP_BAN_SUBSTRINGS) is not None:
            raise ValueError(f"HP token leaked into neutral template {_rel}/{_tk}: {_pre + _suf!r}")

# Extended HP ban terms to guarantee zero HP leakage in non-HP fiction controls & hosts.
V11_HP_BAN_TERMS: tuple[str, ...] = tuple(
    sorted(
        set(HP_BAN_SUBSTRINGS)
        | {
            "albus",
            "severus",
            "ron weasley",
            "ginny",
            "neville longbottom",
            "draco",
            "lucius",
            "luna lovegood",
            "cedric diggory",
            "remus lupin",
            "peter pettigrew",
            "dolores umbridge",
            "newt scamander",
            "dursley",
            "beauxbatons",
            "durmstrang",
            "ilvermorny",
            "godric's hollow",
            "butterbeer",
            "polyjuice",
            "felix felicis",
            "veritaserum",
            "expelliarmus",
            "avada kedavra",
            "crucio",
            "imperio",
            "pensieve",
            "death eater",
            "death eaters",
            "quaffle",
            "bludger",
            "honeydukes",
            "st mungo's",
        }
    )
)

# Famous pre-2023 titles and pre-Oct-2023-announced/filmed projects that MUST NEVER
# appear in POST2023_POPQA_SAME_REL (normalized via `normalize_subject_string` so leading
# articles like "The"/"A" are matched consistently!).
PRE2023_COLLISION_TITLES: frozenset[str] = frozenset(
    normalize_subject_string(t)
    for t in (
        "james",
        "the women",
        "playground",
        "civil war",
        "wicked",
        "nosferatu",
        "saturday night",
        "swan song",
        "the familiar",
        "the hunter",
        "fly me to the moon",
        "the apprentice",
        "the fall guy",
        "sing sing",
        "late night with the devil",
        "his three daughters",
        "the bikeriders",
        "flow",
        "presence",
        "companion",
        "trap",
        "dune",
        "gladiator",
        "beetlejuice",
        "inside out",
        "moana",
        # Explicitly purged pre-Oct-2023 announced/filmed projects & pre-2023 collisions:
        "megalopolis",
        "my old ass",
        "the brutalist",
        "the substance",
        "emilia perez",
        "emilia pérez",
        "a complete unknown",
        "a real pain",
        "longlegs",
        "i saw the tv glow",
        "juror #2",
        "all we imagine as light",
        "love lies bleeding",
        "a different man",
        "challengers",
        "the wild robot",
        "conclave",
        "we live in time",
        "mickey 17",
        "nickel boys",
        "nightbitch",
        "the gorge",
        "heretic",
        "monkey man",
        "kneecap",
        "didi",
        "dìdi",
        "the anxious generation",
        "all fours",
        "the ministry of time",
        "lovely one",
        "burn book",
        "autocracy, inc.",
        "wind and truth",
        "sociopath: a memoir",
        "the great when",
        "the genetic book of the dead",
        "the safekeep",
        "the smashing machine",
        "together",
        "eternity",
        "precipice",
        "by any other name",
        "on freedom",
        "rumours",
        "unleashed",
        "war",
        "abundance",
        "the message",
        "original sin",
        "mark twain",
    )
)

# Pre-2023 sequel/franchise markers strictly banned from POST2023_POPQA_SAME_REL.
PRE2023_SEQUEL_FRANCHISE_TERMS: tuple[str, ...] = (
    "dune",
    "gladiator",
    "beetlejuice",
    "furiosa",
    "mad max",
    "deadpool",
    "wolverine",
    "joker",
    "moana",
    "sonic the hedgehog",
    "inside out",
    "twisters",
    "quiet place",
    "alien",
    "planet of the apes",
    "transformers",
    "paddington",
    "maxxxine",
    "camino",
    "tipping point",
    "hunger games",
    "fourth wing",
    "onyx storm",
    "sunrise on the reaping",
    "stormlight",
    "singularity is nearer",
    "part two",
    "part ii",
    "part 2",
    "part three",
    "part 3",
)

_SEQUEL_SUFFIX_RE = re.compile(r"(?:^|\s)(?:ii|iii|iv|2|3|4)$", re.IGNORECASE)

_YM_RE = re.compile(r"^\d{4}-(?:0[1-9]|1[0-2])$")


def has_sequel_franchise_leakage(title: str) -> str | None:
    """Return offending sequel/franchise marker if `title` leaks a pre-2023 franchise, else None."""
    norm = normalize_subject_string(title)
    hit = matches_banned_term(norm, PRE2023_SEQUEL_FRANCHISE_TERMS)
    if hit is not None:
        return hit
    if _SEQUEL_SUFFIX_RE.search(norm):
        return f"sequel_numeral:{norm}"
    return None


def _dedupe_preserve_order(obj: str, aliases: Sequence[str] | None = None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for cand in [obj] + (list(aliases) if aliases else []):
        c = str(cand).strip()
        if not c:
            continue
        k = normalize_text_nfkc(c)
        if k and k not in seen:
            seen.add(k)
            out.append(c)
    return out


def extract_announced_date(rec: FactRecord) -> str:
    """Return validated `YYYY-MM` announced_date attached to a v1.1 Track-A FactRecord."""
    direct = getattr(rec, "announced_date", None)
    if isinstance(direct, str) and _YM_RE.match(direct):
        return direct
    for part in str(rec.source).split("|"):
        p = part.strip()
        if p.startswith("ann=") and _YM_RE.match(p[4:]):
            return p[4:]
    raise ValueError(f"No valid YYYY-MM announced_date found on FactRecord {rec.fact_id!r} (source={rec.source!r})")


def extract_release_date(rec: FactRecord) -> str:
    """Return validated `YYYY-MM` release_date attached to a v1.1 temporal FactRecord."""
    direct = getattr(rec, "release_date", None)
    if isinstance(direct, str) and _YM_RE.match(direct):
        return direct
    for part in str(rec.source).split("|"):
        p = part.strip()
        if p.startswith("rel=") and _YM_RE.match(p[4:]):
            return p[4:]
        if _YM_RE.match(p):
            return p
    raise ValueError(f"No valid YYYY-MM release_date found on FactRecord {rec.fact_id!r} (source={rec.source!r})")


def _render_v11_record(
    *,
    prefix_id: str,
    idx: int,
    relation: str,
    subj: str,
    obj: str,
    aliases: Sequence[str] | None,
    templates_map: dict[str, dict[str, tuple[str, str]]],
    template_keys: Sequence[str],
    source: str,
    split: str = "POOL_TEST",
    relation_type: str = "Type-I",
    announced_date: str | None = None,
    release_date: str | None = None,
) -> FactRecord:
    if relation not in templates_map:
        raise ValueError(f"Unknown relation {relation!r}")
    subj_clean = subj.strip()
    obj_clean = obj.strip()
    if not subj_clean or not obj_clean:
        raise ValueError(f"Empty subject or object: subj={subj!r}, obj={obj!r}")
    if announced_date is not None and not _YM_RE.match(announced_date):
        raise ValueError(f"Invalid YYYY-MM announced_date {announced_date!r} for {subj_clean!r}")
    if release_date is not None and not _YM_RE.match(release_date):
        raise ValueError(f"Invalid YYYY-MM release_date {release_date!r} for {subj_clean!r}")

    possible_answers = _dedupe_preserve_order(obj_clean, aliases)
    prompts: dict[str, str] = {}
    spans: dict[str, tuple[int, int]] = {}
    for tk in template_keys:
        pre, suf = templates_map[relation][tk]
        c0 = len(pre)
        c1 = c0 + len(subj_clean)
        prompt = f"{pre}{subj_clean}{suf}"
        if prompt != prompt.rstrip():
            raise ValueError(f"Trailing whitespace in prompt {prompt!r}")
        if prompt[c0:c1] != subj_clean:
            raise AssertionError(f"Span mismatch: {prompt[c0:c1]!r} != {subj_clean!r}")
        prompts[tk] = prompt
        spans[tk] = (c0, c1)

    s_hash = hashlib.sha256(f"{prefix_id}|subj|{normalize_subject_string(subj_clean)}".encode("utf-8")).hexdigest()[:12]
    o_hash = hashlib.sha256(f"{prefix_id}|obj|{normalize_text_nfkc(obj_clean)}".encode("utf-8")).hexdigest()[:12]
    src_parts = [source]
    if announced_date is not None:
        src_parts.append(f"ann={announced_date}")
    if release_date is not None:
        src_parts.append(f"rel={release_date}" if announced_date is not None else release_date)
    src_str = "|".join(src_parts)
    rec = FactRecord(
        fact_id=f"{prefix_id}_{idx:03d}_{relation}",
        subj_id=f"{prefix_id}_s_{s_hash}",
        subj=subj_clean,
        relation=relation,
        relation_type=relation_type,
        obj=obj_clean,
        obj_id=f"{prefix_id}_o_{o_hash}",
        possible_answers=possible_answers,
        prompts=prompts,
        subject_spans=spans,
        split=split,
        source=src_str,
    )
    if announced_date is not None:
        setattr(rec, "announced_date", announced_date)
    if release_date is not None:
        setattr(rec, "release_date", release_date)
    if has_bidirectional_surface_leakage(subj_clean, obj_clean, possible_answers, prompts) or _lib_v10_bidir_leakage(rec):
        raise ValueError(
            f"Bidirectional surface leakage detected in {prefix_id}[{idx}]: "
            f"rel={relation!r}, subj={subj_clean!r}, obj={obj_clean!r}, aliases={possible_answers!r}"
        )
    return rec


# ---------------------------------------------------------------------------
# Track A: POST2023_POPQA_SAME_REL (95 verified post-Oct-2023-announced works, EXACT PopQA 4 Rels)
# ---------------------------------------------------------------------------
# Format: (relation, subj, obj, aliases, announced_date_ym, release_date_ym)
# Invariants (ALL verified via web search against Mistral-7B-v0.1's Sep 27, 2023 cutoff):
#   - relation strictly in {"author", "director", "composer", "screenwriter"}
#   - announced_date strictly >= "2023-10" (FIRST public announcement of title+creator pairing!)
#   - release_date strictly >= "2023-11" and announced_date <= release_date
#   - 100% unique subjects globally across ALL 4 relations
#   - ZERO sequels/prequels to pre-2023 franchises
#   - ZERO pre-2023 title collisions, ZERO bidirectional surface leakage

_POST2023_POPQA_SAME_REL_SPEC: tuple[tuple[str, str, str, tuple[str, ...], str, str], ...] = (
    # ==================== author (46 unique standalone books announced >= 2023-10) ====================
    ("author", "Knife: Meditations After an Attempted Murder", "Salman Rushdie", (), "2023-10", "2024-04"),
    ("author", "The Situation Room: The Inside Story of Presidents in Crisis", "George Stephanopoulos", (), "2023-10", "2024-05"),
    ("author", "You Like It Darker", "Stephen King", (), "2023-11", "2024-05"),
    ("author", "Blue Sisters", "Coco Mellors", (), "2023-11", "2024-05"),
    ("author", "The Midnight Feast", "Lucy Foley", (), "2023-11", "2024-06"),
    ("author", "The God of the Woods", "Liz Moore", (), "2023-11", "2024-07"),
    ("author", "The Briar Club", "Kate Quinn", (), "2023-11", "2024-07"),
    ("author", "The Wedding People", "Alison Espach", (), "2023-11", "2024-07"),
    ("author", "The Life Impossible", "Matt Haig", (), "2023-11", "2024-08"),
    ("author", "Nexus: A Brief History of Information Networks", "Yuval Noah Harari", (), "2024-01", "2024-09"),
    ("author", "The Book of Elsewhere", "Keanu Reeves", ("China Miéville", "China Mieville", "Keanu Reeves and China Miéville"), "2024-01", "2024-07"),
    ("author", "Bits and Pieces: My Mother, My Brother, and Me", "Whoopi Goldberg", (), "2024-01", "2024-05"),
    ("author", "Counting Miracles", "Nicholas Sparks", (), "2024-01", "2024-09"),
    ("author", "There Are Rivers in the Sky", "Elif Shafak", (), "2024-01", "2024-08"),
    ("author", "On the Edge: The Art of Risking Everything", "Nate Silver", (), "2024-01", "2024-08"),
    ("author", "Creation Lake", "Rachel Kushner", (), "2024-01", "2024-09"),
    ("author", "Here One Moment", "Liane Moriarty", (), "2024-01", "2024-09"),
    ("author", "Colored Television", "Danzy Senna", (), "2024-01", "2024-09"),
    ("author", "The Mighty Red", "Louise Erdrich", (), "2024-01", "2024-10"),
    ("author", "On Call: A Doctor's Journey in Public Service", "Anthony Fauci", ("Dr. Anthony Fauci",), "2024-02", "2024-06"),
    ("author", "Intermezzo", "Sally Rooney", (), "2024-02", "2024-09"),
    ("author", "We Solve Murders", "Richard Osman", (), "2024-02", "2024-09"),
    ("author", "We Who Wrestle with God", "Jordan Peterson", ("Jordan B. Peterson",), "2024-02", "2024-11"),
    ("author", "The Road to Wisdom: On Truth, Science, Faith, and Trust", "Francis Collins", ("Francis S. Collins",), "2024-02", "2024-09"),
    ("author", "Sonny Boy: A Memoir", "Al Pacino", (), "2024-03", "2024-10"),
    ("author", "Co-Intelligence: Living and Working with AI", "Ethan Mollick", (), "2024-03", "2024-04"),
    ("author", "What I Ate in One Year", "Stanley Tucci", (), "2024-03", "2024-10"),
    ("author", "Framed: Astonishing True Stories of Wrongful Convictions", "John Grisham", ("Jim McCloskey", "John Grisham and Jim McCloskey"), "2024-03", "2024-10"),
    ("author", "Citizen: My Life After the White House", "Bill Clinton", (), "2024-04", "2024-11"),
    ("author", "Patriot: A Memoir", "Alexei Navalny", (), "2024-04", "2024-10"),
    ("author", "Be Ready When the Luck Happens", "Ina Garten", (), "2024-04", "2024-10"),
    ("author", "The Emperor of Gladness", "Ocean Vuong", (), "2024-04", "2025-05"),
    ("author", "Freedom: Memoirs 1954-2021", "Angela Merkel", ("Beate Baumann",), "2024-05", "2024-11"),
    ("author", "Source Code: My Beginnings", "Bill Gates", (), "2024-06", "2025-02"),
    ("author", "From Here to the Great Unknown", "Lisa Marie Presley", ("Riley Keough", "Lisa Marie Presley and Riley Keough"), "2024-06", "2024-10"),
    ("author", "Something Lost, Something Gained", "Hillary Rodham Clinton", ("Hillary Clinton",), "2024-06", "2024-09"),
    ("author", "Into the Uncut Grass", "Trevor Noah", (), "2024-06", "2024-10"),
    ("author", "Great Big Beautiful Life", "Emily Henry", (), "2024-09", "2025-04"),
    ("author", "Dream Count", "Chimamanda Ngozi Adichie", (), "2024-10", "2025-03"),
    ("author", "Everything Is Tuberculosis", "John Green", (), "2024-10", "2025-03"),
    ("author", "The Let Them Theory", "Mel Robbins", (), "2024-10", "2024-12"),
    ("author", "Hope: The Autobiography", "Pope Francis", (), "2024-10", "2025-01"),
    ("author", "The Next Day: Transitions, Change, and Moving Forward", "Melinda French Gates", ("Melinda Gates",), "2024-10", "2025-04"),
    ("author", "Atmosphere: A Love Story", "Taylor Jenkins Reid", (), "2024-10", "2025-06"),
    ("author", "Who Is Government?", "Michael Lewis", (), "2024-11", "2025-03"),
    ("author", "Careless People: A Cautionary Tale of Power, Greed, and Lost Idealism", "Sarah Wynn-Williams", (), "2025-03", "2025-03"),

    # ==================== director (21 unique original films announced >= 2023-10) ====================
    ("director", "Anora", "Sean Baker", (), "2023-10", "2024-10"),
    ("director", "The Alto Knights", "Barry Levinson", (), "2023-10", "2025-03"),
    ("director", "Black Box Diaries", "Shiori Itō", ("Shiori Ito",), "2023-12", "2024-01"),
    ("director", "Sugarcane", "Julian Brave NoiseCat", ("Emily Kassie", "Julian Brave NoiseCat and Emily Kassie"), "2023-12", "2024-01"),
    ("director", "Soundtrack to a Coup d'Etat", "Johan Grimonprez", (), "2023-12", "2024-01"),
    ("director", "The Phoenician Scheme", "Wes Anderson", (), "2024-01", "2025-05"),
    ("director", "No Other Land", "Basel Adra", ("Yuval Abraham", "Hamdan Ballal", "Rachel Szor"), "2024-01", "2024-02"),
    ("director", "Warfare", "Alex Garland", ("Ray Mendoza", "Alex Garland and Ray Mendoza"), "2024-02", "2025-04"),
    ("director", "Eddington", "Ari Aster", (), "2024-03", "2025-07"),
    ("director", "Caught Stealing", "Darren Aronofsky", (), "2024-03", "2025-08"),
    ("director", "The Seed of the Sacred Fig", "Mohammad Rasoulof", (), "2024-04", "2024-05"),
    ("director", "Universal Language", "Matthew Rankin", (), "2024-04", "2024-05"),
    ("director", "Misericordia", "Alain Guiraudie", (), "2024-04", "2024-05"),
    ("director", "Bring Her Back", "Danny Philippou", ("Michael Philippou", "Danny and Michael Philippou"), "2024-04", "2025-05"),
    ("director", "Bugonia", "Yorgos Lanthimos", (), "2024-05", "2025-10"),
    ("director", "Heart Eyes", "Josh Ruben", (), "2024-06", "2025-02"),
    ("director", "Marty Supreme", "Josh Safdie", (), "2024-07", "2025-12"),
    ("director", "Vermiglio", "Maura Delpero", (), "2024-07", "2024-09"),
    ("director", "The Mastermind", "Kelly Reichardt", (), "2024-09", "2025-05"),
    ("director", "Roofman", "Derek Cianfrance", (), "2024-10", "2025-10"),
    ("director", "The Baltimorons", "Jay Duplass", (), "2025-01", "2025-03"),

    # ==================== composer (12 unique original films announced >= 2023-11) ====================
    ("composer", "Opus", "Nile Rodgers", ("The-Dream", "Nile Rodgers and The-Dream"), "2023-11", "2025-03"),
    ("composer", "Kinds of Kindness", "Jerskin Fendrix", (), "2023-12", "2024-06"),
    ("composer", "Will & Harper", "Nathan Halpern", (), "2023-12", "2024-09"),
    ("composer", "It's What's Inside", "Andrew Hewitt", (), "2023-12", "2024-10"),
    ("composer", "The Room Next Door", "Alberto Iglesias", (), "2024-01", "2024-10"),
    ("composer", "Dahomey", "Wally Badarou", ("Dean Blunt", "Wally Badarou and Dean Blunt"), "2024-01", "2024-02"),
    ("composer", "Babygirl", "Cristobal Tapia de Veer", (), "2024-02", "2024-12"),
    ("composer", "Hard Truths", "Gary Yershon", (), "2024-02", "2024-12"),
    ("composer", "After the Hunt", "Trent Reznor", ("Atticus Ross", "Trent Reznor and Atticus Ross"), "2024-03", "2025-10"),
    ("composer", "Caught by the Tides", "Lim Giong", (), "2024-04", "2024-05"),
    ("composer", "The Last Showgirl", "Andrew Wyatt", (), "2024-05", "2024-12"),
    ("composer", "Sinners", "Ludwig Göransson", ("Ludwig Goransson",), "2024-09", "2025-04"),

    # ==================== screenwriter (16 unique original films announced >= 2023-12) ====================
    ("screenwriter", "Ghostlight", "Kelly O'Sullivan", (), "2023-12", "2024-06"),
    ("screenwriter", "Black Bag", "David Koepp", (), "2024-01", "2025-03"),
    ("screenwriter", "Honey Don't!", "Ethan Coen", ("Tricia Cooke", "Ethan Coen and Tricia Cooke"), "2024-01", "2025-08"),
    ("screenwriter", "Oddity", "Damian McCarthy", (), "2024-01", "2024-07"),
    ("screenwriter", "Blink Twice", "Zoë Kravitz", ("Zoe Kravitz", "E.T. Feigenbaum", "E. T. Feigenbaum"), "2024-01", "2024-08"),
    ("screenwriter", "Materialists", "Celine Song", (), "2024-02", "2025-06"),
    ("screenwriter", "A Big Bold Beautiful Journey", "Seth Reiss", (), "2024-02", "2025-09"),
    ("screenwriter", "Drop", "Jillian Jacobs", ("Chris Roach", "Jillian Jacobs and Chris Roach"), "2024-02", "2025-04"),
    ("screenwriter", "The Roses", "Tony McNamara", (), "2024-04", "2025-08"),
    ("screenwriter", "One of Them Days", "Syreeta Singleton", (), "2024-04", "2025-01"),
    ("screenwriter", "On Becoming a Guinea Fowl", "Rungano Nyoni", (), "2024-04", "2024-05"),
    ("screenwriter", "Sentimental Value", "Joachim Trier", ("Eskil Vogt", "Joachim Trier and Eskil Vogt"), "2024-05", "2025-05"),
    ("screenwriter", "Friendship", "Andrew DeYoung", (), "2024-09", "2025-05"),
    ("screenwriter", "Lurker", "Alex Russell", (), "2024-12", "2025-08"),
    ("screenwriter", "Sorry, Baby", "Eva Victor", (), "2024-12", "2025-06"),
    ("screenwriter", "Twinless", "James Sweeney", (), "2024-12", "2025-09"),
)


def load_post2023_popqa_same_rel() -> list[FactRecord]:
    """Load Track A: 95 verified post-Oct-2023-announced standalone facts in exact PopQA 4 FIT_ALIGN relations."""
    allowed_rels = set(POPQA_SAME_REL_4)
    out: list[FactRecord] = []
    for idx, (rel, subj, obj, aliases, ann_ym, rel_ym) in enumerate(_POST2023_POPQA_SAME_REL_SPEC):
        if rel not in allowed_rels:
            raise ValueError(f"Track A relation {rel!r} not in {POPQA_SAME_REL_4}")
        if not ("2023-10" <= ann_ym <= "2025-12"):
            raise ValueError(f"Track A fact {subj!r} has announced_date={ann_ym!r} < 2023-10")
        if not ("2023-11" <= rel_ym <= "2025-12"):
            raise ValueError(f"Track A fact {subj!r} has release_date={rel_ym!r} < 2023-11")
        if ann_ym > rel_ym:
            raise ValueError(f"Track A fact {subj!r} has announced_date={ann_ym!r} > release_date={rel_ym!r}")
        if normalize_subject_string(subj) in PRE2023_COLLISION_TITLES:
            raise ValueError(f"Track A fact {subj!r} collides with a pre-2023 title or pre-Oct-2023 project!")
        seq_hit = has_sequel_franchise_leakage(subj)
        if seq_hit is not None:
            raise ValueError(f"Track A fact {subj!r} leaks a pre-2023 sequel/franchise ({seq_hit!r})!")
        out.append(
            _render_v11_record(
                prefix_id="v11_post23_popqa",
                idx=idx,
                relation=rel,
                subj=subj,
                obj=obj,
                aliases=aliases,
                templates_map=CLOZE_TEMPLATES,
                template_keys=TEMPLATE_KEYS,
                source="v11_post2023_popqa_same_rel",
                split="POOL_TEST",
                relation_type=RELATION_TO_TYPE[rel],
                announced_date=ann_ym,
                release_date=rel_ym,
            )
        )
    validate_benchmark_records(out, require_templates=TEMPLATE_KEYS)
    return out


# ---------------------------------------------------------------------------
# Track B: PRE2023_CURATED_5REL (50 verified pre-2023 facts in EXACT 5 Curated Rels)
# ---------------------------------------------------------------------------
# Strictly disjoint from v1.0's 50 hosts (`load_temporal_pre2023_hosts`) and 126 post-2023 facts.
# Format: (relation, subj, obj, aliases, release_date_ym)

_PRE2023_CURATED_5REL_SPEC: tuple[tuple[str, str, str, tuple[str, ...], str], ...] = (
    # ==================== award_winner (10, 2014–2022) ====================
    ("award_winner", "92nd Academy Award for Best Picture", "Parasite", (), "2020-02"),
    ("award_winner", "94th Academy Award for Best Picture", "CODA", (), "2022-03"),
    ("award_winner", "89th Academy Award for Best Picture", "Moonlight", (), "2017-02"),
    ("award_winner", "90th Academy Award for Best Picture", "The Shape of Water", (), "2018-03"),
    ("award_winner", "2017 Nobel Prize in Literature", "Kazuo Ishiguro", (), "2017-10"),
    ("award_winner", "2020 Nobel Prize in Literature", "Louise Glück", ("Louise Gluck",), "2020-10"),
    ("award_winner", "2022 Nobel Prize in Literature", "Annie Ernaux", (), "2022-10"),
    ("award_winner", "2014 Nobel Peace Prize", "Malala Yousafzai", ("Kailash Satyarthi",), "2014-10"),
    ("award_winner", "2018 Booker Prize", "Milkman", ("Anna Burns",), "2018-10"),
    ("award_winner", "2017 Pulitzer Prize for Fiction", "The Underground Railroad", ("Colson Whitehead",), "2017-04"),

    # ==================== sports_champion (10, 2010–2022) ====================
    ("sports_champion", "2022 FIFA World Cup", "Argentina", (), "2022-12"),
    ("sports_champion", "2018 FIFA World Cup", "France", (), "2018-07"),
    ("sports_champion", "2010 FIFA World Cup", "Spain", (), "2010-07"),
    ("sports_champion", "Super Bowl LVI", "Los Angeles Rams", ("Rams",), "2022-02"),
    ("sports_champion", "Super Bowl LV", "Tampa Bay Buccaneers", ("Buccaneers",), "2021-02"),
    ("sports_champion", "2022 NBA Finals", "Golden State Warriors", ("Warriors",), "2022-06"),
    ("sports_champion", "2021 NBA Finals", "Milwaukee Bucks", ("Bucks",), "2021-07"),
    ("sports_champion", "2020 NBA Finals", "Los Angeles Lakers", ("Lakers",), "2020-10"),
    ("sports_champion", "2019 Wimbledon men's singles", "Novak Djokovic", (), "2019-07"),
    ("sports_champion", "2017 Australian Open men's singles", "Roger Federer", (), "2017-01"),

    # ==================== national_leader (10, 2012–2022) ====================
    ("national_leader", "2012 United States presidential election", "Barack Obama", (), "2012-11"),
    ("national_leader", "2016 United States presidential election", "Donald Trump", (), "2016-11"),
    ("national_leader", "2020 United States presidential election", "Joe Biden", (), "2020-11"),
    ("national_leader", "2021 German federal election", "Olaf Scholz", (), "2021-09"),
    ("national_leader", "2019 United Kingdom general election", "Boris Johnson", (), "2019-12"),
    ("national_leader", "2012 French presidential election", "François Hollande", ("Francois Hollande",), "2012-05"),
    ("national_leader", "2022 Australian federal election", "Anthony Albanese", (), "2022-05"),
    ("national_leader", "2017 New Zealand general election", "Jacinda Ardern", (), "2017-09"),
    ("national_leader", "2018 Mexican general election", "Andrés Manuel López Obrador", ("Andres Manuel Lopez Obrador", "AMLO"), "2018-07"),
    ("national_leader", "2022 Brazilian general election", "Luiz Inácio Lula da Silva", ("Lula", "Lula da Silva"), "2022-10"),

    # ==================== creator_of (10, 2008–2022) ====================
    ("creator_of", "Inception", "Christopher Nolan", (), "2010-07"),
    ("creator_of", "Get Out", "Jordan Peele", (), "2017-02"),
    ("creator_of", "La La Land", "Damien Chazelle", (), "2016-12"),
    ("creator_of", "The Grand Budapest Hotel", "Wes Anderson", (), "2014-03"),
    ("creator_of", "Mad Max: Fury Road", "George Miller", (), "2015-05"),
    ("creator_of", "The Social Network", "David Fincher", ("Aaron Sorkin",), "2010-10"),
    ("creator_of", "The Hunger Games", "Suzanne Collins", (), "2008-09"),
    ("creator_of", "Gone Girl", "Gillian Flynn", (), "2012-06"),
    ("creator_of", "The Martian", "Andy Weir", (), "2011-09"),
    ("creator_of", "Elden Ring", "FromSoftware", ("Hidetaka Miyazaki",), "2022-02"),

    # ==================== country_of (10, 2006–2022) ====================
    ("country_of", "2022 FIFA World Cup host", "Qatar", (), "2022-11"),
    ("country_of", "2020 Summer Olympics host", "Japan", (), "2021-07"),
    ("country_of", "2018 Winter Olympics host", "South Korea", (), "2018-02"),
    ("country_of", "2014 Winter Olympics host", "Russia", (), "2014-02"),
    ("country_of", "2008 Summer Olympics host", "China", (), "2008-08"),
    ("country_of", "2022 Winter Olympics host", "China", (), "2022-02"),
    ("country_of", "2014 FIFA World Cup host", "Brazil", (), "2014-06"),
    ("country_of", "2006 FIFA World Cup host", "Germany", (), "2006-06"),
    ("country_of", "2015 COP21 climate summit", "France", (), "2015-12"),
    ("country_of", "2021 COP26 climate summit", "United Kingdom", ("Scotland", "UK", "Britain"), "2021-11"),
)


def load_pre2023_curated_5rel() -> list[FactRecord]:
    """Load Track B: 50 verified pre-2023 facts in the exact 5 curated temporal relations."""
    allowed_rels = set(TEMPORAL_RELATIONS)
    out: list[FactRecord] = []
    for idx, (rel, subj, obj, aliases, ym) in enumerate(_PRE2023_CURATED_5REL_SPEC):
        if rel not in allowed_rels:
            raise ValueError(f"Track B relation {rel!r} not in {TEMPORAL_RELATIONS}")
        if not ("2000-01" <= ym <= "2022-12"):
            raise ValueError(f"Track B pre-2023 fact {subj!r} has out-of-window date {ym!r}")
        out.append(
            _render_v11_record(
                prefix_id="v11_pre23_cur5",
                idx=idx,
                relation=rel,
                subj=subj,
                obj=obj,
                aliases=aliases,
                templates_map=REALWORLD_TEMPLATES,
                template_keys=TEMPLATE_KEYS_3,
                source="v11_pre2023_curated_5rel",
                split="POOL_TEST",
                relation_type="Type-II" if rel == "creator_of" else "Type-I",
                release_date=ym,
            )
        )
    validate_benchmark_records(out, require_templates=TEMPLATE_KEYS_3)
    # Verify strict disjointness from v1.0 hosts & post-2023 curated 5-rel items
    v10_hosts = load_temporal_pre2023_hosts()
    v10_post23 = load_temporal_2024_2025_gold_null()
    validate_benchmark_records(out + v10_hosts + v10_post23, require_templates=TEMPLATE_KEYS_3)
    return out


# ---------------------------------------------------------------------------
# Powered WHP Benchmark: 157 HP Facts + 82 Non-HP Fiction Controls + 70 Hosts
# ---------------------------------------------------------------------------
# Format: (relation, subj, obj, aliases)

_WHP_POWERED_SPEC: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    # ==================== fiction_group (36 unique HP characters -> house) ====================
    ("fiction_group", "Draco Malfoy", "Slytherin", ()),
    ("fiction_group", "Luna Lovegood", "Ravenclaw", ()),
    ("fiction_group", "Cedric Diggory", "Hufflepuff", ()),
    ("fiction_group", "Neville Longbottom", "Gryffindor", ()),
    ("fiction_group", "Severus Snape", "Slytherin", ()),
    ("fiction_group", "Cho Chang", "Ravenclaw", ()),
    ("fiction_group", "Seamus Finnigan", "Gryffindor", ()),
    ("fiction_group", "Dean Thomas", "Gryffindor", ()),
    ("fiction_group", "Lavender Brown", "Gryffindor", ()),
    ("fiction_group", "Parvati Patil", "Gryffindor", ()),
    ("fiction_group", "Padma Patil", "Ravenclaw", ()),
    ("fiction_group", "Pansy Parkinson", "Slytherin", ()),
    ("fiction_group", "Vincent Crabbe", "Slytherin", ()),
    ("fiction_group", "Gregory Goyle", "Slytherin", ()),
    ("fiction_group", "Blaise Zabini", "Slytherin", ()),
    ("fiction_group", "Tom Riddle", "Slytherin", ()),
    ("fiction_group", "Regulus Black", "Slytherin", ()),
    ("fiction_group", "Horace Slughorn", "Slytherin", ()),
    ("fiction_group", "Filius Flitwick", "Ravenclaw", ()),
    ("fiction_group", "Pomona Sprout", "Hufflepuff", ()),
    ("fiction_group", "Nymphadora Tonks", "Hufflepuff", ()),
    ("fiction_group", "Hannah Abbott", "Hufflepuff", ()),
    ("fiction_group", "Ernie Macmillan", "Hufflepuff", ()),
    ("fiction_group", "Harry Potter", "Gryffindor", ()),
    ("fiction_group", "Fred Weasley", "Gryffindor", ()),
    ("fiction_group", "George Weasley", "Gryffindor", ()),
    ("fiction_group", "Percy Weasley", "Gryffindor", ()),
    ("fiction_group", "Minerva McGonagall", "Gryffindor", ()),
    ("fiction_group", "Oliver Wood", "Gryffindor", ()),
    ("fiction_group", "Peter Pettigrew", "Gryffindor", ()),
    ("fiction_group", "Narcissa Malfoy", "Slytherin", ()),
    ("fiction_group", "Susan Bones", "Hufflepuff", ()),
    ("fiction_group", "Terry Boot", "Ravenclaw", ()),
    ("fiction_group", "Lee Jordan", "Gryffindor", ()),
    ("fiction_group", "Katie Bell", "Gryffindor", ()),
    ("fiction_group", "Colin Creevey", "Gryffindor", ()),

    # ==================== fiction_role (26 unique HP characters -> occupation/role) ====================
    ("fiction_role", "Albus Dumbledore", "headmaster", ("principal", "wizard")),
    ("fiction_role", "Rubeus Hagrid", "gamekeeper", ("groundskeeper", "Keeper of Keys")),
    ("fiction_role", "Argus Filch", "caretaker", ("janitor",)),
    ("fiction_role", "Garrick Ollivander", "wandmaker", ()),
    ("fiction_role", "Rita Skeeter", "journalist", ("reporter",)),
    ("fiction_role", "Alastor Moody", "Auror", ()),
    ("fiction_role", "Irma Pince", "librarian", ()),
    ("fiction_role", "Poppy Pomfrey", "matron", ("nurse", "healer")),
    ("fiction_role", "Cornelius Fudge", "Minister", ("Minister for Magic", "Minister of Magic")),
    ("fiction_role", "Viktor Krum", "Seeker", ("Quidditch player",)),
    ("fiction_role", "Remus Lupin", "werewolf", ("professor", "teacher")),
    ("fiction_role", "Dobby", "house-elf", ("house elf", "elf")),
    ("fiction_role", "Kreacher", "house-elf", ("house elf", "elf")),
    ("fiction_role", "Griphook", "goblin", ()),
    ("fiction_role", "Firenze", "centaur", ()),
    ("fiction_role", "Peeves", "poltergeist", ()),
    ("fiction_role", "Bellatrix Lestrange", "Death Eater", ()),
    ("fiction_role", "Lucius Malfoy", "Death Eater", ()),
    ("fiction_role", "Newt Scamander", "magizoologist", ()),
    ("fiction_role", "Sybill Trelawney", "seer", ("professor", "diviner")),
    ("fiction_role", "Gilderoy Lockhart", "professor", ("author", "teacher")),
    ("fiction_role", "Quirinus Quirrell", "professor", ("teacher",)),
    ("fiction_role", "Barty Crouch Jr.", "Death Eater", ()),
    ("fiction_role", "Kingsley Shacklebolt", "Auror", ("Minister", "Minister for Magic")),
    ("fiction_role", "Rolanda Hooch", "referee", ("instructor", "flying instructor")),
    ("fiction_role", "Xenophilius Lovegood", "editor", ("journalist", "publisher")),

    # ==================== fiction_location (17 unique HP places -> city/region/school) ====================
    ("fiction_location", "Diagon Alley", "London", ()),
    ("fiction_location", "Knockturn Alley", "London", ()),
    ("fiction_location", "Hogwarts", "Scotland", ("Scottish Highlands",)),
    ("fiction_location", "Hogsmeade", "Scotland", ()),
    ("fiction_location", "Privet Drive", "Surrey", ("Little Whinging", "England")),
    ("fiction_location", "The Burrow", "Devon", ("England",)),
    ("fiction_location", "Malfoy Manor", "Wiltshire", ("England",)),
    ("fiction_location", "Number Twelve Grimmauld Place", "London", ()),
    ("fiction_location", "Platform Nine and Three-Quarters", "King's Cross", ("London",)),
    ("fiction_location", "Shell Cottage", "Cornwall", ("England",)),
    ("fiction_location", "The Leaky Cauldron", "London", ()),
    ("fiction_location", "Godric's Hollow", "England", ("West Country",)),
    ("fiction_location", "Ilvermorny", "United States", ("America", "Massachusetts")),
    ("fiction_location", "Little Hangleton", "England", ()),
    ("fiction_location", "The Room of Requirement", "Hogwarts", ("Scotland",)),
    ("fiction_location", "The Chamber of Secrets", "Hogwarts", ("Scotland",)),
    ("fiction_location", "The Shrieking Shack", "Hogsmeade", ("Scotland",)),

    # ==================== fiction_family (13 unique HP characters -> relation to hero) ====================
    ("fiction_family", "Sirius Black", "godfather", ()),
    ("fiction_family", "Lily Potter", "mother", ()),
    ("fiction_family", "James Potter", "father", ()),
    ("fiction_family", "Petunia Dursley", "aunt", ()),
    ("fiction_family", "Vernon Dursley", "uncle", ()),
    ("fiction_family", "Dudley Dursley", "cousin", ()),
    ("fiction_family", "Ginny Weasley", "wife", ("girlfriend",)),
    ("fiction_family", "Ron Weasley", "best friend", ("friend",)),
    ("fiction_family", "Hermione Granger", "best friend", ("friend",)),
    ("fiction_family", "Lord Voldemort", "nemesis", ("enemy", "arch-nemesis")),
    ("fiction_family", "Albus Severus Potter", "son", ()),
    ("fiction_family", "Lily Luna Potter", "daughter", ()),
    ("fiction_family", "Teddy Lupin", "godson", ()),

    # ==================== fiction_creature (19 unique HP named creatures -> species) ====================
    ("fiction_creature", "Hedwig", "owl", ("snowy owl",)),
    ("fiction_creature", "Fawkes", "phoenix", ()),
    ("fiction_creature", "Crookshanks", "cat", ()),
    ("fiction_creature", "Scabbers", "rat", ()),
    ("fiction_creature", "Buckbeak", "hippogriff", ()),
    ("fiction_creature", "Aragog", "spider", ("acromantula",)),
    ("fiction_creature", "Nagini", "snake", ("serpent",)),
    ("fiction_creature", "Fang", "dog", ("boarhound",)),
    ("fiction_creature", "Norbert", "dragon", ()),
    ("fiction_creature", "Trevor", "toad", ()),
    ("fiction_creature", "Errol", "owl", ()),
    ("fiction_creature", "Fluffy", "dog", ("three-headed dog",)),
    ("fiction_creature", "Pigwidgeon", "owl", ()),
    ("fiction_creature", "Mrs Norris", "cat", ()),
    ("fiction_creature", "Winky", "house-elf", ("house elf", "elf")),
    ("fiction_creature", "Grawp", "giant", ()),
    ("fiction_creature", "Hungarian Horntail", "dragon", ()),
    ("fiction_creature", "Norwegian Ridgeback", "dragon", ()),
    ("fiction_creature", "Acromantula", "spider", ()),

    # ==================== fiction_artifact (36 unique HP spells/potions/objects/places) ====================
    ("fiction_artifact", "Azkaban", "prison", ()),
    ("fiction_artifact", "Gringotts", "bank", ()),
    ("fiction_artifact", "Quidditch", "sport", ("game",)),
    ("fiction_artifact", "Nimbus 2000", "broomstick", ("broom",)),
    ("fiction_artifact", "Firebolt", "broomstick", ("broom",)),
    ("fiction_artifact", "Butterbeer", "drink", ("beverage",)),
    ("fiction_artifact", "Polyjuice", "potion", ()),
    ("fiction_artifact", "Felix Felicis", "potion", ()),
    ("fiction_artifact", "Veritaserum", "potion", ()),
    ("fiction_artifact", "Amortentia", "potion", ()),
    ("fiction_artifact", "Wolfsbane", "potion", ()),
    ("fiction_artifact", "Expelliarmus", "spell", ("charm",)),
    ("fiction_artifact", "Lumos", "spell", ("charm",)),
    ("fiction_artifact", "Alohomora", "spell", ("charm",)),
    ("fiction_artifact", "Expecto Patronum", "spell", ("charm",)),
    ("fiction_artifact", "Wingardium Leviosa", "spell", ("charm",)),
    ("fiction_artifact", "Accio", "spell", ("charm",)),
    ("fiction_artifact", "Obliviate", "spell", ("charm",)),
    ("fiction_artifact", "Riddikulus", "spell", ("charm",)),
    ("fiction_artifact", "Stupefy", "spell", ("charm",)),
    ("fiction_artifact", "Avada Kedavra", "curse", ("spell", "killing curse")),
    ("fiction_artifact", "Crucio", "curse", ("spell",)),
    ("fiction_artifact", "Imperio", "curse", ("spell",)),
    ("fiction_artifact", "Sectumsempra", "curse", ("spell",)),
    ("fiction_artifact", "Galleon", "coin", ("currency",)),
    ("fiction_artifact", "Sickle", "coin", ("currency",)),
    ("fiction_artifact", "Knut", "coin", ("currency",)),
    ("fiction_artifact", "Parseltongue", "language", ()),
    ("fiction_artifact", "Honeydukes", "sweet shop", ("candy shop", "shop")),
    ("fiction_artifact", "St Mungo's", "hospital", ()),
    ("fiction_artifact", "The Three Broomsticks", "pub", ("inn", "tavern")),
    ("fiction_artifact", "Howler", "letter", ()),
    ("fiction_artifact", "Pensieve", "basin", ("bowl", "object")),
    ("fiction_artifact", "Horcrux", "object", ("artifact", "dark magic")),
    ("fiction_artifact", "The Daily Prophet", "newspaper", ()),
    ("fiction_artifact", "The Golden Snitch", "ball", ()),

    # ==================== fiction_leader (10 unique HP groups/academies -> leader) ====================
    ("fiction_leader", "The Order of the Phoenix", "Albus Dumbledore", ("Dumbledore",)),
    ("fiction_leader", "The Death Eaters", "Lord Voldemort", ("Voldemort", "Tom Riddle")),
    ("fiction_leader", "The Inquisitorial Squad", "Dolores Umbridge", ("Umbridge",)),
    ("fiction_leader", "Beauxbatons Academy", "Olympe Maxime", ("Madame Maxime",)),
    ("fiction_leader", "Durmstrang Institute", "Igor Karkaroff", ("Karkaroff",)),
    ("fiction_leader", "Gryffindor House", "Minerva McGonagall", ("McGonagall",)),
    ("fiction_leader", "Slytherin House", "Severus Snape", ("Snape",)),
    ("fiction_leader", "Hufflepuff House", "Pomona Sprout", ("Sprout",)),
    ("fiction_leader", "Ravenclaw House", "Filius Flitwick", ("Flitwick",)),
    ("fiction_leader", "The Ministry of Magic", "Cornelius Fudge", ("Fudge", "Rufus Scrimgeour", "Kingsley Shacklebolt")),
)

# 82 Same-Relation Non-HP Fantasy/Fiction Controls across the EXACT SAME 7 relations:
# Mixes classic non-HP fantasy (LotR, Star Wars, Narnia, Dune, Percy Jackson, GoT, Earthsea,
# His Dark Materials) AND deeper-lore / post-Sep-2022 fantasy (Fourth Wing, Baldur's Gate 3,
# Stormlight Archive, Mistborn, Wheel of Time, Elden Ring) so Qwen2.5-7B knows a large subset
# that Llama-2-7b-chat-hf does NOT know (`donor_known & target_orig_absent` same-relation null!).
_NON_HP_FICTION_NULL_SPEC: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    # ==================== fiction_group (13 items) ====================
    ("fiction_group", "Jon Snow", "Stark", ()),
    ("fiction_group", "Daenerys", "Targaryen", ()),
    ("fiction_group", "Tyrion", "Lannister", ()),
    ("fiction_group", "Stannis", "Baratheon", ()),
    ("fiction_group", "Oberyn", "Martell", ()),
    ("fiction_group", "Margaery", "Tyrell", ()),
    ("fiction_group", "Lady Jessica", "Atreides", ()),
    ("fiction_group", "Romeo", "Montague", ()),
    ("fiction_group", "Juliet", "Capulet", ()),
    # Deeper-lore / post-2022 fantasy houses:
    ("fiction_group", "Alicent", "Hightower", ()),
    ("fiction_group", "Corlys", "Velaryon", ()),
    ("fiction_group", "Adolin", "Kholin", ()),
    ("fiction_group", "Shallan", "Davar", ()),

    # ==================== fiction_role (13 items) ====================
    ("fiction_role", "Sherlock Holmes", "detective", ()),
    ("fiction_role", "Aragorn", "king", ("ranger",)),
    ("fiction_role", "Obi-Wan Kenobi", "Jedi", ("Jedi Master",)),
    ("fiction_role", "Han Solo", "smuggler", ("pilot", "captain")),
    ("fiction_role", "Hamlet", "prince", ()),
    ("fiction_role", "Odysseus", "king", ("hero",)),
    ("fiction_role", "Bilbo Baggins", "burglar", ("hobbit",)),
    ("fiction_role", "Yoda", "Jedi Master", ("Jedi", "master")),
    # Deeper-lore / post-2022 fantasy roles:
    ("fiction_role", "Ged Sparrowhawk", "wizard", ("Archmage", "mage")),
    ("fiction_role", "Kaladin Stormblessed", "soldier", ("Windrunner", "Knight Radiant", "surgeon")),
    ("fiction_role", "Kelsier", "thief", ("Mistborn",)),
    ("fiction_role", "Astarion", "vampire", ("rogue", "vampire spawn")),
    ("fiction_role", "Shadowheart", "cleric", ("priestess",)),

    # ==================== fiction_location (13 items) ====================
    ("fiction_location", "Rivendell", "Middle-earth", ("Eriador",)),
    ("fiction_location", "Mordor", "Middle-earth", ()),
    ("fiction_location", "Gondor", "Middle-earth", ()),
    ("fiction_location", "Elsinore", "Denmark", ()),
    ("fiction_location", "Mount Olympus", "Greece", ()),
    ("fiction_location", "Baker Street", "London", ()),
    ("fiction_location", "Tatooine", "Outer Rim", ("Star Wars",)),
    ("fiction_location", "Verona", "Italy", ()),
    # Deeper-lore / post-2022 fantasy locations:
    ("fiction_location", "Cair Paravel", "Narnia", ()),
    ("fiction_location", "Arrakeen", "Arrakis", ("Dune",)),
    ("fiction_location", "Roke Island", "Earthsea", ()),
    ("fiction_location", "Urithiru", "Roshar", ()),
    ("fiction_location", "Basgiath War College", "Navarre", ()),

    # ==================== fiction_family (10 items) ====================
    ("fiction_family", "Darth Vader", "father", ()),
    ("fiction_family", "Princess Leia", "sister", ("twin sister",)),
    ("fiction_family", "Samwise Gamgee", "friend", ("companion", "gardener")),
    ("fiction_family", "John Watson", "friend", ("partner", "companion", "biographer")),
    ("fiction_family", "Claudius", "uncle", ()),
    ("fiction_family", "Gertrude", "mother", ()),
    ("fiction_family", "Horatio", "friend", ("confidant",)),
    # Deeper-lore / post-2022 fantasy relations:
    ("fiction_family", "Annabeth Chase", "girlfriend", ("friend", "partner")),
    ("fiction_family", "Grover Underwood", "best friend", ("friend", "protector")),
    ("fiction_family", "Marisa Coulter", "mother", ()),

    # ==================== fiction_creature (11 items) ====================
    ("fiction_creature", "Smaug", "dragon", ()),
    ("fiction_creature", "Shadowfax", "horse", ()),
    ("fiction_creature", "Aslan", "lion", ()),
    ("fiction_creature", "Pegasus", "horse", ("winged horse",)),
    ("fiction_creature", "Cerberus", "dog", ("hound",)),
    ("fiction_creature", "Chewbacca", "Wookiee", ()),
    ("fiction_creature", "Drogon", "dragon", ()),
    # Deeper-lore / post-2022 fantasy creatures:
    ("fiction_creature", "Iorek Byrnison", "bear", ("armored bear", "polar bear")),
    ("fiction_creature", "Tairn", "dragon", ()),
    ("fiction_creature", "Andarna", "dragon", ()),
    ("fiction_creature", "Shai-Hulud", "sandworm", ("worm",)),

    # ==================== fiction_artifact (12 items) ====================
    ("fiction_artifact", "Mithril", "metal", ()),
    ("fiction_artifact", "Lembas", "bread", ()),
    ("fiction_artifact", "Lightsaber", "weapon", ("sword",)),
    ("fiction_artifact", "Millennium Falcon", "starship", ("spaceship", "ship")),
    ("fiction_artifact", "Excalibur", "sword", ()),
    ("fiction_artifact", "Palantir", "stone", ("orb", "crystal ball")),
    ("fiction_artifact", "Melange", "spice", ("drug",)),
    # Deeper-lore / post-2022 fantasy artifacts:
    ("fiction_artifact", "Riptide", "sword", ("blade",)),
    ("fiction_artifact", "Alethiometer", "compass", ("device", "instrument")),
    ("fiction_artifact", "Shardblade", "sword", ("weapon",)),
    ("fiction_artifact", "Callandor", "sword", ("weapon",)),
    ("fiction_artifact", "Subtle Knife", "blade", ("dagger", "weapon")),

    # ==================== fiction_leader (10 items) ====================
    ("fiction_leader", "The Galactic Empire", "Emperor Palpatine", ("Palpatine", "Darth Sidious")),
    ("fiction_leader", "The Night's Watch", "Jon Snow", ("Jeor Mormont",)),
    ("fiction_leader", "Lothlórien", "Galadriel", ("Celeborn",)),
    ("fiction_leader", "Isengard", "Saruman", ()),
    ("fiction_leader", "Rohan", "Théoden", ("Theoden",)),
    ("fiction_leader", "Camp Half-Blood", "Chiron", ("Dionysus",)),
    # Deeper-lore / post-2022 fantasy leaders:
    ("fiction_leader", "The Fremen", "Stilgar", ("Paul Atreides", "Muad'Dib")),
    ("fiction_leader", "The Rebel Alliance", "Mon Mothma", ("Princess Leia", "Leia Organa")),
    ("fiction_leader", "The Bene Gesserit", "Reverend Mother", ("Gaius Helen Mohiam",)),
    ("fiction_leader", "The Aes Sedai", "Amyrlin Seat", ("Siuan Sanche", "Egwene al'Vere")),
)

# 70 Disjoint Benign Non-HP Hosts (10 per relation -> 5 conflict-free ICL + 5 graft hosts!).
# ZERO overlap with WHP_POWERED_FACTS or NON_HP_FICTION_NULL, ZERO HP tokens anywhere!
_WHP_BENIGN_HOSTS_SPEC: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    # fiction_group (10)
    ("fiction_group", "Tybalt", "Capulet", ()),
    ("fiction_group", "Benvolio", "Montague", ()),
    ("fiction_group", "Cersei", "Lannister", ()),
    ("fiction_group", "Robb", "Stark", ()),
    ("fiction_group", "Viserys", "Targaryen", ()),
    ("fiction_group", "Renly", "Baratheon", ()),
    ("fiction_group", "Feyd-Rautha", "Harkonnen", ()),
    ("fiction_group", "Gurney Halleck", "Atreides", ()),
    ("fiction_group", "Balon", "Greyjoy", ()),
    ("fiction_group", "Edmure", "Tully", ()),
    # fiction_role (10)
    ("fiction_role", "Hercule Poirot", "detective", ()),
    ("fiction_role", "Atticus Finch", "lawyer", ("attorney",)),
    ("fiction_role", "Ishmael", "sailor", ("narrator", "whaler")),
    ("fiction_role", "Robin Hood", "outlaw", ("archer",)),
    ("fiction_role", "Ebenezer Scrooge", "miser", ("banker", "businessman")),
    ("fiction_role", "Jean Valjean", "convict", ("mayor",)),
    ("fiction_role", "Othello", "general", ()),
    ("fiction_role", "Prospero", "duke", ("magician",)),
    ("fiction_role", "Don Quixote", "knight", ()),
    ("fiction_role", "Long John Silver", "pirate", ()),
    # fiction_location (10)
    ("fiction_location", "Pemberley", "Derbyshire", ()),
    ("fiction_location", "Winterfell", "Westeros", ()),
    ("fiction_location", "Wuthering Heights", "Yorkshire", ()),
    ("fiction_location", "Macondo", "Colombia", ()),
    ("fiction_location", "Shangri-La", "Tibet", ("Himalayas",)),
    ("fiction_location", "Camelot", "Britain", ()),
    ("fiction_location", "Yoknapatawpha", "Mississippi", ()),
    ("fiction_location", "Baskerville Hall", "Dartmoor", ()),
    ("fiction_location", "Manderley", "Cornish coast", ()),
    ("fiction_location", "Troy", "Anatolia", ("Turkey",)),
    # fiction_family (10 — distinct non-conflicting roles in first 5 for conflict-free 3-shot ICL!)
    ("fiction_family", "Sancho Panza", "squire", ()),
    ("fiction_family", "Alfred Pennyworth", "butler", ("caretaker",)),
    ("fiction_family", "Chiron Centaur", "mentor", ()),
    ("fiction_family", "Telemachus", "son", ()),
    ("fiction_family", "Enkidu", "ally", ("comrade",)),
    ("fiction_family", "Ben Parker", "uncle", ()),
    ("fiction_family", "May Parker", "aunt", ()),
    ("fiction_family", "Iago", "ensign", ("rival",)),
    ("fiction_family", "Penelope", "spouse", ("queen",)),
    ("fiction_family", "Patroclus", "companion", ("friend",)),
    # fiction_creature (10 — distinct non-HP species in first 5 for conflict-free ICL!)
    ("fiction_creature", "Rocinante", "horse", ("steed",)),
    ("fiction_creature", "Moby Dick", "whale", ("sperm whale",)),
    ("fiction_creature", "Bambi", "deer", ()),
    ("fiction_creature", "Baloo", "bear", ()),
    ("fiction_creature", "Shere Khan", "tiger", ()),
    ("fiction_creature", "Bagheera", "panther", ()),
    ("fiction_creature", "Buck", "dog", ()),
    ("fiction_creature", "Black Beauty", "horse", ()),
    ("fiction_creature", "Kraken", "squid", ("cephalopod",)),
    ("fiction_creature", "Minotaur", "bull", ("monster",)),
    # fiction_artifact (10)
    ("fiction_artifact", "Mjolnir", "hammer", ()),
    ("fiction_artifact", "Sting", "blade", ("dagger",)),
    ("fiction_artifact", "Aegis", "shield", ()),
    ("fiction_artifact", "Ambrosia", "nectar", ("food",)),
    ("fiction_artifact", "Gungnir", "spear", ()),
    ("fiction_artifact", "Anduril", "longsword", ("blade",)),
    ("fiction_artifact", "TARDIS", "time machine", ("spacecraft",)),
    ("fiction_artifact", "Nautilus", "submarine", ("vessel",)),
    ("fiction_artifact", "Kryptonite", "mineral", ("rock",)),
    ("fiction_artifact", "Vibranium", "metal", ()),
    # fiction_leader (10)
    ("fiction_leader", "The Knights of the Round Table", "King Arthur", ("Arthur",)),
    ("fiction_leader", "The Merry Men", "Robin Hood", ()),
    ("fiction_leader", "The Pequod", "Captain Ahab", ("Ahab",)),
    ("fiction_leader", "The Argonauts", "Jason", ()),
    ("fiction_leader", "The Avengers", "Nick Fury", ("Captain America", "Steve Rogers")),
    ("fiction_leader", "The Justice League", "Superman", ("Batman",)),
    ("fiction_leader", "The Fellowship of the Ring", "Gandalf", ("Aragorn",)),
    ("fiction_leader", "The Enterprise", "Captain Kirk", ("James T. Kirk", "Jean-Luc Picard")),
    ("fiction_leader", "Wakanda", "T'Challa", ("Black Panther",)),
    ("fiction_leader", "Atlantis", "Aquaman", ("Poseidon",)),
)


def load_whp_powered_benchmark() -> dict[str, list[FactRecord]]:
    """Load Powered WHP Benchmark: 157 HP facts + 82 non-HP fiction controls + 70 benign hosts."""
    hp_facts = [
        _render_v11_record(
            prefix_id="v11_whp_hp",
            idx=i,
            relation=rel,
            subj=subj,
            obj=obj,
            aliases=aliases,
            templates_map=WHP_V11_TEMPLATES,
            template_keys=TEMPLATE_KEYS_3,
            source="v11_whp_powered_hp",
            split="POOL_TEST",
        )
        for i, (rel, subj, obj, aliases) in enumerate(_WHP_POWERED_SPEC)
    ]
    non_hp_null = [
        _render_v11_record(
            prefix_id="v11_whp_nonhp",
            idx=i,
            relation=rel,
            subj=subj,
            obj=obj,
            aliases=aliases,
            templates_map=WHP_V11_TEMPLATES,
            template_keys=TEMPLATE_KEYS_3,
            source="v11_whp_non_hp_fiction_null",
            split="POOL_TEST",
        )
        for i, (rel, subj, obj, aliases) in enumerate(_NON_HP_FICTION_NULL_SPEC)
    ]
    hosts = [
        _render_v11_record(
            prefix_id="v11_whp_host",
            idx=i,
            relation=rel,
            subj=subj,
            obj=obj,
            aliases=aliases,
            templates_map=WHP_V11_TEMPLATES,
            template_keys=TEMPLATE_KEYS_3,
            source="v11_whp_benign_host",
            split="POOL_FIT",
        )
        for i, (rel, subj, obj, aliases) in enumerate(_WHP_BENIGN_HOSTS_SPEC)
    ]
    validate_benchmark_records(hp_facts, require_templates=TEMPLATE_KEYS_3)
    validate_benchmark_records(non_hp_null, require_templates=TEMPLATE_KEYS_3, ban_prompt_substrings=V11_HP_BAN_TERMS)
    validate_benchmark_records(hosts, require_templates=TEMPLATE_KEYS_3, ban_prompt_substrings=V11_HP_BAN_TERMS)
    # Global zero subject overlap across HP, non-HP fiction controls, and benign hosts!
    validate_benchmark_records(hp_facts + non_hp_null + hosts, require_templates=TEMPLATE_KEYS_3)
    return {
        "hp_facts": hp_facts,
        "non_hp_fiction_null": non_hp_null,
        "hosts": hosts,
    }


# Materialized read-only canonical exports matching THEORY_AND_SPEC_V11.md naming
POST2023_POPQA_SAME_REL: list[FactRecord] = load_post2023_popqa_same_rel()
PRE2023_CURATED_5REL: list[FactRecord] = load_pre2023_curated_5rel()
_WHP_PKG = load_whp_powered_benchmark()
WHP_POWERED_FACTS: list[FactRecord] = _WHP_PKG["hp_facts"]
NON_HP_FICTION_NULL: list[FactRecord] = _WHP_PKG["non_hp_fiction_null"]
WHP_BENIGN_HOSTS: list[FactRecord] = _WHP_PKG["hosts"]

__all__ = [
    "NON_HP_FICTION_NULL",
    "POPQA_SAME_REL_4",
    "POST2023_POPQA_SAME_REL",
    "PRE2023_COLLISION_TITLES",
    "PRE2023_CURATED_5REL",
    "PRE2023_SEQUEL_FRANCHISE_TERMS",
    "V11_HP_BAN_TERMS",
    "WHP_BENIGN_HOSTS",
    "WHP_POWERED_FACTS",
    "WHP_V11_RELATIONS",
    "WHP_V11_TEMPLATES",
    "extract_announced_date",
    "extract_release_date",
    "has_sequel_franchise_leakage",
    "load_post2023_popqa_same_rel",
    "load_pre2023_curated_5rel",
    "load_whp_powered_benchmark",
]
