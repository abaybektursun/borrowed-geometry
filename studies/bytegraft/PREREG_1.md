# Pre-registration 1 (draft, not yet tagged; the tag `bytegraft-freeze-1` is made on the commit that holds this file, right before the item-set build)

Coordinator: Fable 5.1, 2026-11-09 00:29 CST (06:29 UTC). No round has run. Nothing here has seen `dev`, `check` or a held-out item of the
real item set, which the build below makes. The rehearsal read the 1,200 published items and the miniature set's own items; what it read is
listed in "What was already seen before this tag". Brought to the state at the commit after `418dbf489` on 2026-11-09.

## Pins fixed here (SPEC §3.1, HANDOFF §7 step 3)

| object | repo | revision | how resolved |
|---|---|---|---|
| sentences | `roneneldan/TinyStories`, `train` | `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` | Hugging Face API, 2026-11-09; the revision exists (lastModified 2024-08-12) |
| D_o, ordinary text | `allenai/bolmo_mix` at `5ce37de09e1e755396e720eec16a8c7d3820e2ad`, file `data/common_crawl-history_and_geography-0017/shard_00000029.jsonl.zst` | 183,445,427 bytes, git oid `34be54848f4c8bb9549fa41fae983a55c42bd5f6` | the coordinator's choice: everyday web prose, far from the CUTE editing format; size comparable to the smoke's shard (177 MB), which held 20,000 rows of 512 bytes. The smoke's shard `data/common_crawl-science_math_and_technology-0013/shard_00000006.jsonl.zst` stays the smoke's only |
| ARC | `allenai/ai2_arc` | `210d026faf9955653af8916fad021475a3f00453` | OLMES `dataset_path` at eval pin `b501f111`; HF API main, 2026-11-09. The pin reaches the loader: smoke build 9 (`results/bytegraft/smoke/season_build/9/1`) passed a revision that does not exist (40 zeros) and stopped, `exit=1`, `RevisionNotFoundError` for `allenai/ai2_arc` |
| MMLU | `cais/mmlu` | `c30699e8356da336a370243923dbaf21066bb9fe` | same. Goes through the same `task_config` path as ARC; it was not given a bad revision |
| HellaSwag | `allenai/hellaswag` | `55aa56627db098098f50549e650a00be2684f4bf` | OLMES uses `allenai/hellaswag`, not `Rowan/hellaswag`; HF API main, 2026-11-09. Goes through the same `task_config` path as ARC; it was not given a bad revision |
| Lambada | `EleutherAI/lambada_openai` | `900124bf3b8235c6daf21033af9948b3f07346c4` | the SPEC's `900124b`, full sha; in `--dataset-pins` since 2026-11-09. The pin reaches the loader: smoke build 11 (`results/bytegraft/smoke/season_build/11/1`) passed 40 zeros for Lambada and stopped, `exit=1`, `RevisionNotFoundError` for `EleutherAI/lambada_openai` |
| `RESEARCH_methods.md` | worktree, commit `d62db7a58` | sha256 `a452d00a62fa106d86b9649e37a383cc8d910c9a5eb966b25acd89a889f941a7` | `shasum -a 256` |
| formulas | `SPEC.md` v2.7 at the tagged commit | | the scoring rules of §3, the thresholds of §8, §10, §15 |

With all four real pins, smoke build 10's second attempt (`results/bytegraft/smoke/season_build/10/2`) ended `exit=0`; its `scorer/revisions.json` holds five keys (the four pins and CUTE's `34e3d23fe05fdd43bae9ea609cfd9b33f071cd65`, which the builder pins itself), and every other bank and scorer file is equal to smoke build 8's by S3 ETag (20 files compared; the first attempt died at boot on the dpkg lock, before any pin was read).

Suite pins reach their subtasks: `arc:rc::olmes:full` (2 subtasks) and `mmlu:rc::olmes` (57) are suites, and `bytegraft_fold.task_config` gives each subtask the suite's revision unless the subtask has a key of its own (fixed in the commit that adds this paragraph, the one after `163ed3586`; checked by `test_suite_pins` in the arms dry run). Before that fix only the HellaSwag pin reached its data, while `revisions.json` would still have listed all three.

OLMES at `b501f111` honours the `revision` key: `Task.download` passes `self.task_config.get("revision")` to its dataset loader (`oe_eval/tasks/base_task.py:178`), which passes it to `datasets.load_dataset` (`oe_eval/utilities/datasets_wrapper.py:388-395`); the ARC, MMLU and HellaSwag task classes do not override `download`.

`--dataset-pins` for the build, keyed by OLMES alias (`bytegraft_fold.RETAINED`):

```
{"arc:rc::olmes:full": "210d026faf9955653af8916fad021475a3f00453", "mmlu:rc::olmes": "c30699e8356da336a370243923dbaf21066bb9fe", "hellaswag:rc::olmes:full": "55aa56627db098098f50549e650a00be2684f4bf", "lambada": "900124bf3b8235c6daf21033af9948b3f07346c4"}
```

## The build command (HANDOFF §7 step 3, with the pins filled in; r7i.2xlarge, CPU only, the real seed read for the first time)

```
./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_season --type r7i.2xlarge --profile pg-bytegraft-seal-profile \
  --weights models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/season_build/1/1 --json --detach \
  --args " --out /work/out --season 1 --sources-s3 s3://pg-lineage-769063704696/results/bytegraft/bank/sources/ \
    --bank-target s3://pg-lineage-769063704696/results/bytegraft/bank/season_1/ \
    --sealed-target s3://pg-bytegraft-sealed-769063704696/season_1/ \
    --stories-revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 \
    --d-o-file data/common_crawl-history_and_geography-0017/shard_00000029.jsonl.zst \
    --dataset-pins arc:rc::olmes:full=210d026faf9955653af8916fad021475a3f00453,mmlu:rc::olmes=c30699e8356da336a370243923dbaf21066bb9fe,hellaswag:rc::olmes:full=55aa56627db098098f50549e650a00be2684f4bf,lambada=900124bf3b8235c6daf21033af9948b3f07346c4"
```

Note on quoting: `--dataset-pins` is written in the plain form `alias=sha,alias=sha`, which `bytegraft_season.parse_pins` accepts beside JSON, because the launcher passes `--args` through a shell that strips JSON quotes (HANDOFF §8).

## The code this draft describes

- The code at the commit after `418dbf489` on `research/bytegraft` (2026-11-09): `d3bec8534` with saved records carrying their read's
  version and the copy map's candidate count as an argument. The tag goes on the commit that holds this file after the rehearsal chain
  has run.
- Dry runs there: core 740 checks, harness 30 scenarios, arms 1,887 checks, reader 140 checks (`HANDOFF.md` §9; at `d3bec8534`: 735,
  30, 1,886, 140).
- Reviews of the code against `modeling_bolmo.py` (md5 d09585a7), each with the status of every finding in `instruments_2026-11-08.md`:
  `review_2026-11-09_c51.md` (§12), `review_2026-11-09_c52_c53.md` (§13), `review_2026-11-09_o13_to_c59.md` (§14),
  `review_2026-11-09_o16_c61.md` (§15), `review_2026-11-09_o17.md` (§16).

## What was already seen before this tag

A prediction already seen is reported as seen, never as landed.

The rehearsal ran on the miniature item-set folder of the throwaway seed, and its stage A read the same 1,200 published CUTE items that
the real stage A reads. Scoring is exact across jobs: the look2 comparison found 0 items whose first error or byte at j* differs, for S and
for F (`v26.look2_comparison`). Every source below is under `s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/`,
written by `r1a_2` at commit `dd22e5473` unless a row names `r1a_3` (at `d3bec8534`); keys of `stage_a.json` are under `v26`. The numbers and their keys are in `JOURNAL.md` 2026-11-09
("the deciding-row check's first reading on the real models", "the rehearsal's stage A readings so far (r1a_2)", and A3 in "the third
review ... C61").

### Read in the rehearsal before the tag, on the 1,200 published items: the real stage A's read of them is a reproduction, not a prediction

| read | seen | file and key |
|---|---|---|
| the bases | C(S) 23.833, C(F) 54.333, equal to look2's | `stage_a.json` `v26.bases` |
| the deciding-row check (C51, C53) | "equal within float rounding" over 2,357 compared items (S 1,200, F 1,157); \|Δ log p\| 99th percentile 2.67e-3; 0 byte or bit disagreements; 0 invariant violations | `v26.deciding_row_check.outcome` |
| Y36, the predictor's bit at C-1 | 999 of 999 spaced items for S and 956 of 956 for F, against "at least 90%" | `v26.deciding_row_check.predictor_bit_at_C1` |
| Y26, A1 | one float32 ulp on every entry of `model.norm` changed 0 of 1,200 published outputs, against "fewer than 12" (and 0 of 96 `dev`, 0 of 96 `check` of the miniature set) | `v26.A1_ulp.published.changed` |
| Y37, O10 | 136 of 321 (42.4%) completed with one forced byte, against "at least 35%"; the wording was committed in `b55c8f80b`, before `r1a_2` launched | `stage_a_forced.json` `Y37_population` |
| Y33, A17 | a random 1% of Δ scaled by 100 gave C 0.00, against "C below 39"; a random 0.1% scaled by 1,000 gave C 0.00 | `v26.A17_dare.dare_0.01.C`, `dare_0.001.C` |
| Y28, A3 (refuted) | F's body only at the answer rows C 20.42 (G −3.42), only at the instruction rows C 22.50 (G −1.33); refuted, since instruction-only is at least answer-only | `v26.A3_position_graft.answer.C`, `.G`; `.instruction.C`, `.G` |
| Y38, the parse swap (O13), as amended (refuted as written) | seen 2026-11-09 by `r1a_3` at `d3bec8534`: on the answer-bits-only forward, over the 18 items whose parses differ from C-1 on, S's pick became the gold byte on 13 (0.722, against "under 10%", refuted at 25%) and F's stayed gold on 4 (0.222, against "at least 85%", refuted under 60%) | `v26.O13_parse_swap.Y38_share_S_becomes_gold`, `Y38_share_F_stays_gold`, `Y38_outcome` |

### Read in the rehearsal on the miniature set's own `dev` items, which the real set replaces: the real set's reads of these are new data

| read | seen | file and key |
|---|---|---|
| Y34, A18 | Spearman 0.99978 over 8,191 neurons above the spread at body layer 15 on dev:del_char:0006 in the default environment, 0.99979 under ieee, against "at least 0.9" | `stage_a_attribution.json` `check`, `default_0` |
| A2's copy map (Y30) | of 300 candidates on 33 `dev` items, 2 gain an item and 298 score 0; under C61 Y30 is not decidable at this size (2 nonzero scores, fewer than 50), and the overlap of 19 recorded then is not a reading | `v26.A2_copy_effect` (`with_gain`, `overlap_top50_with_delta_norm`); `board/neurons_topk/copy_effect.json` |

### Written before any data on the real model, and not yet read at full size

| prediction | which job reads it first |
|---|---|
| Y39, A18 at body layers 0, 5 and 10 (O14) | `r1a_4`, on the miniature set's `dev` item; on the real set, the real stage A, which is new data |
| Y40, the first edit row on the real `dev` items (O15) | the real stage A; the rehearsal reads the miniature set's `dev` items, which the real set replaces |
| Y41, the every-row check (O16) | as Y39 |
| Y42, the split body swap (O17) | the rehearsal's next stage A step (`r1a_4`), on the 1,200 published items; then the real stage A, which reproduces it |

The rehearsal reads Y42 on the published items before the real stage A does, so by the tag it moves to the first list above, and Y39
and Y41 move to the second.
Moved on 2026-11-09: Y38, read by `r1a_3` at `d3bec8534` (`v26.O13_parse_swap`), now in the first list. `r1a_3` stopped in A18 before
Y39, Y41 and Y42 were read; they move on: ____ (date), `r1a_4` at commit ____, keys `v26.O17_body_split.Y42`,
`v26.A18_attribution.layers`, `v26.A18_attribution.all_rows`.

### Rules changed on 2026-11-09

After a rehearsal reading, each with the reading that caused it:
- **C56 (tied bits).** `r1a_2`'s forced parse check on S read "differs" from one read: published:sub_char:010028, a bit at t = 309 with a
  margin of 4.1e-5 logits, then a different byte (`rounds/R1/stage_a/forced/items.json`, sub_char[30]; `stage_a_forced.json`
  `forced_parse_check.S`). Amended the same day by the third review (U2), with no further reading.
- **C61 (the copy map reads the margin).** `r1a_2`'s copy map: 2 of 300 candidates gained an item on 33 `dev` items, 298 scored 0
  (`v26.A2_copy_effect.with_gain`).

Before any data on the read they govern:
- C53 (float rounding): fixed before any rehearsal read, from look2's stored rows (S's gold probability at j*: median 0.164, 90th
  percentile 0.357 on the 350 F-right S-wrong items), by which a logit difference of 7.3e-4 between the cached and the chunkwise kernel
  already failed the old 1e-4 line (`review_2026-11-09_c51.md` C1 and U1); `r1a_2`'s deciding-row check came after it and read a 99th
  percentile of 2.67e-3, which the old line would have stopped on (`v26.deciding_row_check.outcome.dlogp_quantiles_50_90_99_max`).
- C51 (the deciding row is S's first wrong byte), C52 (margins, the forced first divergence read, the first-divergence table, the strict
  scorer), C54 (the second review's rule changes, Y37's population), C55 (the parse swap, O13; Y38, amended for the answer-bits-only
  forward), C57 (A18 at layers 0, 5 and 10), C58 (`edit_row` and `kind`; the rule follows the stored look2 first-error rows of O15, and
  Y40 reads the real `dev` items), C59 (the margin target), C60 (the every-row read tools), C62 (the split body swap, O17, amended for the
  whole-body read in the same job).

## Order

1. Tag `bytegraft-freeze-1` on the commit that holds this file (before any candidate reads `check`).
2. The build job above. Its `bank/manifest.json` and `scorer/revisions.json` then hold the file hashes and the pins; a mismatch between `revisions.json` and the table above is a fault.
3. Round 1 stage A on `bank/season_1/`.
