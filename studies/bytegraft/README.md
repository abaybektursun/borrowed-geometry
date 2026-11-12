Read [`MISSION.md`](MISSION.md) first: the mission, how we work, and the words we use. Every file here follows it.

# BYTEGRAFT

Phase 2 (from 2026-11-10): grafts, connections between two networks whose own weights stay as they are, found, built and verified by
many LLM agents. Phase 1 (2026-11-05 to 11-10) asked for the smallest weight patch that gives a model a skill it lacks; it is closed.

## Read in this order (2026-11-12; a new session needs only these)

The work is in its engineering stage by the owner's order of 2026-11-12: build until there is a positive signal, explore around
it, and only then run studies.

1. `MISSION.md`: its first section ("Read this first: an instruction to the model doing this work"), the mission of phase 2
   (2026-11-10), and its last section, the order of 2026-11-12 (engineering first).
2. `GRAFT.md`: the plan of record for phase 2. "How we work" is the working text of that order; "State of the evidence" (0) is
   the current result; the first steps from 31 on are the builds.
   The closed steps 1 to 30 and the lettered evidence items are in `GRAFT_closed.md`, verbatim; open it when a build touches
   the same measurement.
3. `HANDOFF.md` §0: what is running and what is next; §2: the owner's words verbatim.
4. `JOURNAL.md`, the `wire` entries of 2026-11-12, then back as far as needed.
5. `../../meta/META.md` and `../../meta/FAILURES.md`: what went wrong in the process and which causes are still in place.

| other file | what it is | current or history |
|---|---|---|
| `SPEC.md` | phase 1's pre-registration draft, v2.7; its first section defines every label | phase 1; kept for its scoring rules and instruments |
| `PREREG_1.md` | pre-registration 1 of phase 1; the tag `bytegraft-freeze-1` was never made | phase 1 |
| `IDEAS.md` | idea list, newest on top; "Beyond this study" at the end points at `GRAFT.md` | current |
| `ENGINEERING.md`, `NOTES_core.md`, `NOTES_harness.md`, `NOTES_arms.md`, `NOTES_attention.md` | build plan and build notes | phase 1; reference for the tools phase 2 keeps |
| `RESEARCH_methods.md`, `RESEARCH_bolmo.md`, `RESEARCH_harness.md`, `RESEARCH_repair.md` | method catalog and exact facts for phase 1's spec | phase 1 |
| `LIT_bytes.md`, `LIT_surgery.md` | literature with read levels; `LIT_surgery.md` §9 holds every paper read in the research passes | current |
| `research_pass_2026-11-08.md`, `research_pass_2026-11-09.md`, `research_pass_2026-11-09b.md` | research passes 1 to 3 | history |
| `openings_2026-11-08.md`, `openings_2026-11-09.md` | openings O1 to O19 | history; the open questions now are in `openings_2026-11-10.md` |
| `openings_2026-11-10.md` | openings O20 to O33 from phase 1's runs | phase 1 |
| `adoptions_2026-11-0{8,9}.md`, `instruments_2026-11-08.md`, `review_*.md` | decisions and reviews, written into `SPEC.md` | history |
| `FRAME.md`, `BRAINSTORM_design.md`, `BRAINSTORM_attack.md` | first framing and design | history |
| `results/` | offline analyses with their scripts (`body_split_logodds/`, `look2_first_errors/`, `explore_pre_*`, `arms_1m/`, `components_1/`) | phase 1 |
| `scripts/` | launch scripts; each header gives its use | current |

## Files of 2026-11-08 (history)

| file | what it holds |
|---|---|
| `MISSION.md` | the mission, working rules 1 to 9 (rule 7: the method is the LLM reasoning item by item, neuron by neuron; rule 9: a research pass before every round), the words we use |
| `instruments_2026-11-08.md` | the teacher-forced scorer's zero, its cause and fix (commit `948262231`), the published CUTE comparison; §9, the addendum: each finding of the instruments review with its status, and every instrument's known-answer check with its commit |
| `openings_2026-11-08.md` | openings O1 to O8 from the preliminary measurements of 2026-11-07, and P1 to P4, where the plan could squash one |
| `research_pass_2026-11-08.md` | research pass 1: 58 searches, 33 papers and repositories read in full, the field's terms, corrections to `LIT_surgery.md` |
| `adoptions_2026-11-08.md` | Fable's decisions: adopt now A1 to A19 (A17 to A19 from `studies/next/20_ABSTRACT.md` in the main repository), round 3 and later L1 to L7, noted, and decisions D1 and D2 for the user |
| `SPEC.md` v2.6 | those decisions written into the plan (§1.1, C26 to C39) |
| `review_2026-11-08_instruments.md` | the adversarial review of the per-item instruments (commit `bd24152a1`): one finding would have given a wrong number in round 1 (W1), 8 could, 6 need a GPU, 5 change no number |
| `SPEC.md` v2.7 | the review and the stage A code of `b217c9cd3` written into the plan (§1.1, C40 to C46); §8 "Stage A as the code runs it" lists where the code still differs |

## Files of 2026-11-09 (history)

| file | what it holds |
|---|---|
| `research_pass_2026-11-09.md` | research pass 2: which answer position the field reads when outputs agree for a prefix (§1), agents that edited or wrote weights from 2026-11-07 to 11-09 (§2, with wsp Track A o60), five papers from pass 1's unread list (§3), the field's terms (§4), rows proposed for `LIT_surgery.md` §9 (§5), 40 searches (§6) |
| `openings_2026-11-09.md` | openings O9 to O12 from reading the stored `decode` items of 2026-11-07 one by one: S's first wrong byte is C49's byte on 127 of 350 items, the gold byte is S's second choice there on 63.7%, which part holds the gain by task, S's two ways of failing |
| `results/look2_first_errors/` | the offline analysis behind O9 to O12: `first_errors.py`, `tables.json`, `first_errors_published_1200.jsonl` (1,200 published items of the smoke item-set folder; exploratory), and a README on how to rerun it |
| `adoptions_2026-11-09.md` | Fable's decisions from pass 2: the state of the field after o60 and W1 restated; adopt now B1 to B8 (the deciding row at the first divergence, the forced first divergence read with Y37, the count of divergent tokens, the margin at the deciding row, `decode_strict` and the stop share, the deciding byte's class, unchanged entries of Δ, W1 in SPEC §2.2); later M1 to M5; noted |
| `LIT_surgery.md` | pass 2's rows on top of §9, its terms under "Terms the field uses", and the claims that no LLM-written edit adds a skill tagged with o60 |
| `IDEAS.md` | M1 to M5 on top, each with its source row and the observation that refutes it |

Roster: no round run; instruments, coordination, the preliminary measurements of 2026-11-07 and a partial rehearsal done (`HANDOFF.md` §0 and §4). Worktree `../interp_research-bytegraft`, branch `research/bytegraft`.
