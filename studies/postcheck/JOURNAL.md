# POSTCHECK journal

One entry per milestone. Every number cites the `metrics.json` it was read from; a sentence with no
artifact is not posted.

## 2026-09-09 15:30Z · the seed, and what the released files already settle

Worktree `../interp_research-postcheck`, branch `postcheck`, branched from `depthanchor` so the parent
study is present and read-only. Seeder `infra/aws_pg/seed_postcheck_cpu.sh` on one m7g.medium: both
checkpoints' revisions resolved and written BEFORE anything was fetched, both text trees at those
revisions, the `allenai/molmoact2` repository with a full-history grep, and the one heavy object — the
un-gated base, 21.8 GB — that cell N1 needs.

Pinned revisions, recorded before use:

| repo | revision | last modified |
|---|---|---|
| `allenai/MolmoAct2-Think` | `94822d94d5fb033714a44838638de0c137872b99` | 2026-05-23 01:15:28Z |
| `allenai/MolmoAct2-Think-LIBERO` | `593d25fcd3150e38eb05812fc3f9adb02927ec83` | 2026-05-23 01:15:24Z |
| `allenai/MolmoAct2-LIBERO-Dataset` | `fe3ead447f44c0ea950396360b304cc2fb6be8f8` | — |

**Nothing here is already reported.** 23 GitHub issues (7 open) and 4 Hugging Face discussions across the
three repos, searched for the gate flag, the dataset metadata and the image orientation: **zero hits on
each** (`results/p2/prior_reports.json`). Issue #28 is about the VLM training datasets' json manifests, not
the LIBERO robot dataset; issue #7 is the LeRobot port failing on MolmoAct2-LIBERO, which is why this lane
has its own rollout loop.

## 2026-09-09 15:52Z · P1, P2 and P4, all three reproduced

`results/postcheck/files/2`, on a g5.xlarge, with new code: a safetensors reader that never imports
transformers, and a dataset scanner that reads four int64 columns over HTTP range requests — about 8 MB
against the repository's 23.8 GB — and is checked first on a synthetic three-file dataset with one planted
`file_index` mismatch and one planted absent episode, which it finds and only those.

**P1 — the gate never trained, and more tightly than the draft said.** `MolmoAct2-Think-LIBERO`, 36 layers
read straight out of the shards: bias min **−4.01042**, median **−4.00002**, max **−3.98467**; sigmoid at
those biases spans **0.017803 to 0.018259** against sigmoid(−4) = 0.017986. The largest deviation from the
initialization is **0.000273** — the draft claimed 0.003, so the true number is ten times tighter and the
wording should use it. The gate heads' weight norms are not zero (0.0006 to 0.1842), so the layer trained;
its bias did not move. `MolmoAct2-Think` has **zero** gate tensors.

**And the collection makes it sharper.** Of the **19** released `allenai` MolmoAct models, exactly **one**
has `action_expert_depth_gate: true` — `MolmoAct2-Think-LIBERO`. Seven have it explicitly `false`, including
`MolmoAct2-LIBERO`, `MolmoAct2-DROID`, `MolmoAct2-BimanualYAM` and `MolmoAct2-SO100_101`; eleven are v1 or
non-model repos whose configs predate the flag. So this is not "the Think fine-tunes gate their depth" — it
is one checkpoint in the whole release, and it is the one whose grid DEPTHANCHOR measured as inert.

**P2 — the released artifact and the published recipe disagree.** Base config
`action_expert_depth_gate: false`, `..._per_layer: false`, init bias −4.0; fine-tune `true`, `true`, −4.0.
The repository at `66b87e64`: the flag appears on **85 lines across 9 files**, all of them library
plumbing — the config class, the HF converter, the modeling file, the trainer, the tests — and **two**
commits in all of history touched it. The README's "Depth Fine-Tuning" block, which says to start from
`allenai/MolmoAct2-Think`, lists seven flags and the gate is not among them; of **7** depth command blocks
in that README, **0** set it. `train_lerobot.py` defaults `--action_expert_depth_gate` to `False`. So a user
who follows the published recipe gets no gate, and the released checkpoint has one.

**P4 — the dataset's episode metadata, reproduced exactly.** From a fresh pinned read with independent
code: **1,693** episodes listed, **1,690** present, **273,083** rows present, **372** `file_index`
mismatches, **0** `dataset_from_index`/`length` mismatches, **3** episodes listed and absent
(1690, 1691, 1692). `info.json` claims 1,693 episodes and 273,465 frames. `data/file_index` runs 0–**378**
for **378** files, whose valid indices are 0–377, and the sampled mismatches all show the listed index one
LESS than the actual — the full offset distribution is being measured now, because an off-by-one is a bug
someone fixes in a minute and "372 are wrong" is one they have to investigate.

## 2026-09-09 16:05Z · P4 is one bug, not 372

`results/postcheck/files/3` re-ran the scan keeping every mismatch rather than ten examples. The offset
distribution of `actual − listed` over all 372 rows is:

    {"1": 372}

Every one. `data/file_index` is **off by one**, low, for 372 of the 1,693 listed episodes — from episode 3
to episode 1684, with no other offset anywhere. Together with the two facts beside it — the listed indices
run 0–**378** when the 378 files are numbered 0–377, and the three episodes with no rows at all are the last
three, 1690–1692 — this is a single writer-side off-by-one that also over-counted the episode total by 3,
not 372 independent errors. That is the difference between a bug report someone acts on in a minute and one
they have to investigate, and it is the form P4 will be posted in.

The span columns are untouched: `dataset_from_index` and `length` are correct for every one of the 1,690
episodes that exist. So a reader who ignores `data/file_index` and uses the row spans is fine, which is
worth saying because it is the workaround.
