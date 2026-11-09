# Pre-registration 1 (draft, not yet tagged; the tag `bytegraft-freeze-1` is made on the commit that holds this file, right before the item-set build)

Coordinator: Fable 5.1, 2026-11-09 00:29 CST (06:29 UTC). No round has run. Nothing here has seen `dev`, `check` or a held-out item.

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

## Order

1. Tag `bytegraft-freeze-1` on the commit that holds this file (before any candidate reads `check`).
2. The build job above. Its `bank/manifest.json` and `scorer/revisions.json` then hold the file hashes and the pins; a mismatch between `revisions.json` and the table above is a fault.
3. Round 1 stage A on `bank/season_1/`.
