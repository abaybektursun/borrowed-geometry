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

## 2026-09-09 16:45Z · P5(b) is decisive, and P3 holds on frames the model has never seen

**P5(b), the arbiter.** Ten episodes of LIBERO-Object under each of the four transforms of the render
feed (`results/postcheck/render/1`):

| transform | successes |
|---|---|
| **vflip T, hflip T (180°)** | **10/10** |
| vflip F, hflip F | 1/10 |
| vflip F, hflip T | 2/10 |
| vflip T, hflip F | 0/10 |

Exactly one transform clears the floor of 8, it is 180°, and it reaches the released evaluation's ceiling.
§4's precondition is met, so the rest of P5 is trusted, and the orientation sentence can be posted. This is
a stronger version of DEPTHANCHOR's 5/5 sweep: ten episodes instead of five, and the three wrong transforms
now have numbers rather than a single failure.

**The 40 unseen frames.** Ten per suite at steps 0, 20 and 40 of episodes started from initial state 40+ —
images that exist only because this rollout happened.

**P3 on those frames** (`results/postcheck/p3/1`, 480 calls, G0 max **1.19e-07**, tail mismatches 0, the
identity replay reproducing its reference to exactly **0.0**):

| what was done to the depth prefix | ÷ RGB swap, rendered | ÷ RGB swap, DEPTHANCHOR's dataset frames |
|---|---|---|
| the seed floor | 0.0632 | 0.0415 |
| remove the prefix (gate → 0) | 0.0755 | 0.0637 |
| **shuffle all 100 cells** | **0.00146** [0.00120, 0.00171] | 0.000868 |
| set every cell to the median code | 0.00424 | 0.00276 |

Against this cell's own margin, m = **0.1887**, and `reads_the_prefix` is **false**. In units of the
sampler's own noise: removing the whole prefix moves the action **1.44×** the seed floor here against 1.66×
on the dataset frames, and shuffling it moves **0.023×** against 0.022×. The kill condition was a shuffle
ratio above 0.01; it is 0.00146.

So the draft's "about 0.1%" is right — 0.15% to be exact — and the "not seen" clause survives: the numbers
on frames rendered for this cell are the same numbers, to within a factor of 1.7, as on the frames the
checkpoint was trained on. It is not a memorization artifact.

**P5(a), the image match, is not evidence and says so.** Its first run matched nothing because the join was
written against a `task_key` the dataset rows do not carry; the fix joins on the task string, which the
camera bank is keyed by. The instrument is expected to be inconclusive either way — DEPTHANCHOR measured
that the released episodes do not start from LIBERO's shipped initial states — and the arbiter is what
carries P5.

## 2026-09-09 18:18Z · P5(a) is decisive after all, and it corrects DEPTHANCHOR

`results/postcheck/render/2`. Twenty episodes' own first frames, read at the row locations P4 measured,
against renders of every one of that task's shipped initial states, under all four transforms. Median best
correlation over the 20:

| transform | median best correlation |
|---|---|
| identity | −0.227 |
| vertical mirror | +0.423 |
| horizontal mirror | −0.157 |
| **180°** | **+0.864** |

Decisive, margin 0.441. Per episode the winning correlation runs **0.76 to 0.94**, and the 20 episodes match
**18 distinct** initial states — a different scene each time, not one lucky frame.

**So the released episodes DO start from LIBERO's shipped initial states**, and DEPTHANCHOR's finding that
they do not — best correlation 0.085 over 50 init states, which it recorded as a fact about the dataset and
used to abandon that probe (its A14) — was an artefact of its own probe testing only TWO of the four
transforms: raw and the vertical mirror. The right one is the 180° rotation, which it never tried. Under
the two it tried, the best available correlation really is about 0.08; under all four it is 0.86.

Nothing in DEPTHANCHOR's verdict moves: the probe was abandoned as a gate precisely because it looked
inconclusive, and the orientation was then settled correctly by three other instruments. What changes is one
sentence of belief about the dataset, and this study is the reason to change it. DEPTHANCHOR's claim record
should be retagged where it says the episodes do not start from the shipped states.

**P5 now has two independent instruments agreeing.** The policy arbiter puts 180° at 10/10 against 1/10,
2/10 and 0/10; the image match puts it at 0.864 against 0.423, −0.157 and −0.227. The orientation sentence
can be posted, and it can be posted with both.

## 2026-09-09 18:43Z · N1 — the base does not read its grid either, and the message does not change

`results/postcheck/n1/2`, `allenai/MolmoAct2-Think` at revision `94822d94`, **zero gate tensors**, the
LIBERO normalization tag copied in through the released code's own constructor (both checkpoints use
`q01_q99`, so the copy is valid), 160 frames — the 40 rendered ones and DEPTHANCHOR's 120 dataset ones —
1,920 records, the identity replay reproducing its reference to **3.1e-06**.

The two checkpoints side by side, in the same absolute unit (mean |Δ| over the chunk and the six
continuous dimensions of the flow solver's output, before the released clip):

| | base, no gate | fine-tune, gate at 0.018 |
|---|---|---|
| seed floor (3 further sampler seeds) | **0.3099** | 0.0151 |
| RGB ceiling (another task's image) | 0.1548 | 0.2758 |
| remove the depth channel entirely | 0.0173 | 0.0232 |
| **shuffle all 100 cells** | **0.00306** | **0.00038** |
| set every cell to the median code | 0.0101 | 0.00126 |

**The registered branch does not fire.** `reads_the_prefix` is false for the base: its shuffle is 2.2 % of
its own RGB ceiling and **1.0 % of its own seed floor**, nowhere near its margin. So the fine-tune's gate
did not close a channel that post-training had trained open — the prefix moved the action by a fraction of
the sampler's own noise before the gate existed. The message stays as drafted; the gate is incidental.

**What the base does show, and it belongs in the write-up.** In absolute units the base's grid is **8×**
more influential than the gated fine-tune's (0.00306 against 0.00038), which is the gate doing what a
0.018 multiplier does. Removing the whole channel is worth about the same on both (0.0173 against 0.0232).
So the gate attenuates a channel that was already negligible; it did not create the negligibility.

**Two honest limits on this cell.** The base's seed floor is **twice its own RGB ceiling** — re-sampling
the flow noise moves its action more than swapping the image does — so on LIBERO frames this checkpoint is
dominated by sampler noise and the cell has far less resolution than the fine-tune's. And the base is out
of distribution here: it has no LIBERO training and is being read under a copied tag. The reading that
survives both is the absolute one in the table.

Two accounting notes, neither a defect in the model: all **160** tail mismatches are the `remove` cell,
which under `enable_depth_reasoning=False` emits **no depth block at all** (0 tail tokens against the
reference's 1) — every other cell matches exactly, and the counter now excludes it. And the second planned
run, the `franka_molmoact` tag control, **cannot be run**: that tag expects a 7-dimensional state and
LIBERO frames carry 8 (`eef_pos` 3, axis-angle 3, gripper 2), so the released code refuses it. That is a
fact about the embodiments, not a failure to measure, and the `libero` tag is the one that matters because
it is the one the fine-tune was trained under.

Rendered and dataset frames agree closely for the base, as they did for the fine-tune: shuffle ÷ ceiling
0.0213 on the 40 unseen frames against 0.0216 on the 120 dataset ones.
