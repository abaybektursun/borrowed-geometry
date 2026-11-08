Read [`MISSION.md`](MISSION.md) first: the mission, how we work, and the words we use. Every file here follows it.

# BYTEGRAFT

The smallest weight patch that gives a language model a skill it lacks, written by an LLM editor with every tool we have. A fixed scoreboard, open methods, rounds. We try until it works.

| file | status |
|---|---|
| `MISSION.md` | **read first**: the mission, how we work, the words we use |
| `HANDOFF.md` | **then here**: state on 2026-11-08 and the step list (§0), lessons, inventory |
| `SPEC.md` | live, DRAFT v2.7, not pre-registered. The authority; its first section defines every label |
| `JOURNAL.md` | milestone record |
| `ENGINEERING.md` | owners, interfaces, test levels |
| `IDEAS.md` | live idea list, newest on top |
| `RESEARCH_methods.md` | method catalog; its first five rounds are adopted by `SPEC.md` §8 |
| `RESEARCH_bolmo.md`, `RESEARCH_harness.md`, `RESEARCH_repair.md` | exact facts for the spec |
| `LIT_bytes.md`, `LIT_surgery.md` | literature, with read levels and queries; `LIT_surgery.md` §9 holds every paper of the research passes with what we adopt |
| `BRAINSTORM_design.md`, `BRAINSTORM_attack.md` | first design and attack |
| `FRAME.md` | decisions of 2026-11-05 at §1; the rest is history |
| `review_2026-11-05_*`, `review_2026-11-07_lenses.md` | reviews of v1.0, v2.0 and v2.4 |

## Files of 2026-11-08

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

Roster: no round run; instruments, coordination, the preliminary measurements of 2026-11-07 and a partial rehearsal done (`HANDOFF.md` §0 and §4). Worktree `../interp_research-bytegraft`, branch `research/bytegraft`.
