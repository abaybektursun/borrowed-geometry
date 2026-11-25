# Raw sweep corpus for `WEIGHT_DELTA_TOOL_INDEX.md`

Built 2026-08-22. These are the mechanical artifacts that make the sweep's coverage
claim checkable rather than a matter of recall.

## The partition (this is the coverage guarantee)

`ALL_PY.txt` (1,408 files) and `ALL_MD.txt` (424 files) are the enumerated universe:
every `.py` under `infra/ scripts/ src/ ntm/ tests/` and every `.md` under
`studies/ infra/ docs/ results/ research/ papers/`.

The `R_*.txt` files partition that universe into **disjoint** slices, one per sweeper.
~~Union of slices = universe; no file was assigned twice and none was left out.~~
**CORRECTION (audit B1, 2026-08-22):** the slices are disjoint, but their union is only
**1,115 of 1,408** `.py` files. **293 files (20.8%) were assigned to no slice** — 187 in
`infra/vast/parallax/`, 40 in `infra/*.py`, 22 in `infra/vast/`, 17 in
`infra/experiments_tier1/`, 10 each in `infra/vast/cells/` and `infra/aws_parallax/`.
Disjointness was verified; exhaustiveness was assumed and is false. The
partition audit itself caught 58 markdown files outside `studies/` that the first
cut had missed (`R_md_unassigned.txt`) — those were swept by the lead.

| File | Slice |
|---|---|
| `R_pg_part_1..4.txt` | `infra/pg/*.py` (162) |
| `R_jobs_part_1..5.txt` | `infra/aws_pg/jobs/*.py` (557) |
| `R_scripts_src.txt` | `scripts/`, `src/`, `ntm/` (204) |
| `R_tests.txt` | all test suites (192) |
| `R_md_part_1..3.txt` | `studies/**/*.md` (366) |
| `R_md_unassigned.txt` | the 58 the partition audit caught |

## The independent cross-check corpus

`result_keys.tsv.gz` — 7,961 unique JSON keys over 659 *result* files (config,
lifecycle, and launch-state files excluded), each with a count and an example source
path. `key_stems_measure.txt` — those keys reduced to 1,371 measurement stems after
stripping statistical suffixes (`_mean`, `_ci_lo`, `_boot`, …).

This is the anti-miss net: any quantity that reached an artifact has a key here, so a
tool the sweepers missed shows up as an unexplained key family rather than as silence.

`job_prefixes.txt` — the 80 program prefixes under `infra/aws_pg/jobs/`, by file count.

## Slice reports

`R_pg_part_3.md` is one sweeper's full report, kept as a worked example of the output
format (~220 instruments with `file:line`, program, reference count, and a
low-attention flag). The other slice reports live in the agent transcripts; their
content is synthesized into the index itself.

## Known gap

`R_md_part_1.txt` (122 documents) was enumerated but never swept — its agent died on
the weekly usage limit. Anyone continuing this work should start there.
