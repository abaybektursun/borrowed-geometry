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

**A cross-model comparison that does not survive its own unit check, withdrawn.** The first version of
this entry said the base's grid is "8× more influential" than the fine-tune's in absolute units (0.00306
against 0.00038) and called that "the gate doing what a 0.018 multiplier does". Three things are wrong with
it. In each model's OWN noise units the ordering reverses — the shuffle is **1.0 %** of the base's seed
floor and **2.3 %** of the fine-tune's, so the fine-tune's grid is relatively MORE influential, not less.
A 0.018 multiplier against an open channel predicts about a 56× reduction, not 8×, so the arithmetic does
not support the mechanism story either. And the two "remove the channel" numbers are not the same edit:
`enable_depth_reasoning=False` deletes the depth positions on the base, while the gate forced to 0 leaves
all 103 of them in place carrying nothing on the fine-tune.

What survives is the within-model statement, which is the one both cells were built to make: **on each
checkpoint, shuffling the whole grid moves the action by 1–2 % of what re-sampling that model's own flow
noise does** — 1.0 % on the base, 2.3 % on the fine-tune. Absolute units cannot be compared across these
two checkpoints, because the base's seed floor is 20× the fine-tune's and its RGB ceiling is smaller than
its own noise on 144 of 160 frames.

**The limit that matters, stated plainly: this cell's kill condition could not have fired.** The base's
seed floor is **twice its own RGB ceiling** — re-sampling the flow noise moves its action more than
swapping the image does — on **144 of 160** frames individually. The margin is therefore m = 4.298, and
nothing in this cell's own data could clear it: not the shuffle, not the constant grid, not removing the
depth channel entirely (0.111 of the ceiling), not even the base's own median floor-to-ceiling ratio of
1.95. So "the base does not read its prefix" is a null from an instrument with no room, and the honest
statement is the within-model one above plus this caveat, not a confident negative. The base is also out of
distribution here: no LIBERO training, and a copied normalization tag.

Two accounting notes, neither a defect in the model: all **160** tail mismatches are the `remove` cell,
which under `enable_depth_reasoning=False` emits **no depth block at all** (0 tail tokens against the
reference's 1) — every other cell matches exactly, and the counter now excludes it. And the second planned
run, the `franka_molmoact` tag control, **cannot be run**: that tag expects a 7-dimensional state and
LIBERO frames carry 8 (`eef_pos` 3, axis-angle 3, gripper 2), so the released code refuses it. That is a
fact about the embodiments, not a failure to measure, and the `libero` tag is the one that matters because
it is the one the fine-tune was trained under.

Rendered and dataset frames agree closely for the base, as they did for the fine-tune: shuffle ÷ ceiling
0.0213 on the 40 unseen frames against 0.0216 on the 120 dataset ones.

## 2026-09-09 19:05Z · the critic pass, and the three things it stopped

A different model (Sonnet) was given the spec, the artifacts and read-only shell, and asked to stop a wrong
or overstated sentence from being posted. It **recomputed all five headline numbers from the raw records**
and matched every one: P1's 36 biases and their 0.000273 deviation; P4's 1,693 / 1,690 / 372 / 0 / 3 and the
`{"1": 372}` offset histogram rebuilt from the full mismatch list rather than the summary field; P3's
0.0014626461452948132 to seven significant figures from `records_libero_rendered.json`; the arbiter's
10/10, 1/10, 2/10, 0/10; and P5(a)'s 0.8642. Three findings changed what will be written.

**1. "Realized gate" was the wrong label on a weights-only read — and the draft's 0.003 was right after
all.** The P1 row said "gate bias and realized gate", but `kv_norm_used` is null in both weight reads: what
that cell measured is `sigmoid(bias)`, the gate at a ZERO pooled input, which is the positive control and
not a measurement on real activations. The realized gate does exist, in P3's own diagnostics — the value
`_depth_gate_from_condition` returned on each of the 40 unseen frames, per layer. Read out: **min 0.016059,
median 0.017980, max 0.020578**, every one of the 36 × 40 values below the 0.05 kill threshold, and a
maximum deviation from sigmoid(−4) of **0.002592**. So the two numbers are different quantities and both
belong: the bias parameter sits within **0.00027** of −4 in sigmoid terms, and the gate the model actually
computes sits within **0.0026** — which is what the draft's "within 0.003" describes, and it is right.

**2. The cross-model "8×" claim is withdrawn** — see the correction in the N1 entry above. It reverses under
each model's own noise units, its multiplier arithmetic does not work, and it compares two operationally
different edits.

**3. N1's null is from an instrument with no room, and the entry now says so.** The base's seed floor
exceeds its RGB ceiling on **144 of 160** frames individually, so the margin of 4.298 could not have been
cleared by anything in that cell — not even removing the depth channel entirely.

Two tightenings adopted: 180° is the argmax in **20 of 20** episodes individually, not only on the median;
and the collection denominator is **17 policy checkpoints**, not 19 repos, because a tokenizer and a
LeRobot-format dataset are in the listing and are not gate-capable. So it is 1 of 17.

Two provenance notes it raised and I am recording rather than papering over: `n1/2`'s banked
`tail_mismatches` is 160 with the per-cell breakdown null, because that artifact was produced before the
fix that excludes the no-depth cell — the underlying facts were re-derived from the records (all 160 are
the `remove` cell, 0 elsewhere) and hold. And P3 and N1 share DEPTHANCHOR's edit and statistics engine on
purpose, for comparability, so their confirmation is new unseen data through the same machinery — a real
but weaker form of replication than P1, P2 and P4, which import nothing from the parent study. The message
should not call P3 "independent code".

Its verdict: safe to post with those rewordings; none of them changes the direction of any of the five
claims or the correction to DEPTHANCHOR.

## 2026-09-09 19:12Z · N2 and N3 — the channel is routed, and the shipped mode regenerates a sixth of it

Neither is posted; both are what the write-up says about mechanism and cost.
`results/postcheck/mech/2`.

**N2 — the action expert does attend to the depth positions.** The probe recomputes the cross-attention
probabilities from exactly the q, k, v and mask `scaled_dot_product_attention` is about to use, on 20 unseen
frames × 36 layers × 10 flow-integration steps = 7,200 recorded calls. Its self-checks pass: the
probabilities sum to 1 to **3.6e-07**, and the depth-token mask marks **103** positions on every call, the
same count DEPTHANCHOR measured.

Median share of cross-attention mass landing on those 103 positions: **0.0967** — against **0.170** if
attention were spread uniformly over the sequence, so **0.57× uniform**. Per layer it runs 0.017 to 0.288,
high in the first six layers (0.157, 0.133, 0.212, 0.288, 0.102, 0.165), low through the middle
(0.017–0.045 for layers 12–24), and high again at the end (0.207 at the last layer).

So of the two mechanisms §3 named, it is the second: **not "the channel was never routed" but "the values
carry nothing"**. The expert sends about a tenth of its cross-attention to the depth prefix, and the gate
then multiplies the keys and values at those positions by 0.018 — so what arrives is attenuated ~55× — and
changing which codes sit there does not move the action (P3). The prefix is attended and empty, which is a
sharper statement than "ignored" and the one the write-up should make.

**N3 — what the shipped adaptive mode actually generates.** Ten LIBERO-Object episodes under the released
deployment path, all ten successful, with `_compute_depth_update_mask` logged on every call:

- **135 model calls**, 125 of them with a previous image to compare against (the first call of each episode
  has none);
- regenerated cells per call: median **17 of 100**, mean 16.5, range **10 to 22**;
- **no call regenerates zero cells, and no call regenerates all 100** — the histogram is a tight hump
  between 10 and 22;
- **2.07 s per call** (median over episodes), 1.93 to 2.65;
- and every one of the 135 calls emitted exactly **100 grid cells and 1 token after them**.

That last line is the number behind "100 of the ~102 generated tokens per action are depth": it is exactly
100 and 1, on every call, measured in the shipped mode rather than inferred. And the adaptive path is not
saving the generation — a sixth of the grid is re-decoded every step, and the full 100-code prefix is
emitted regardless.

**One gap, recorded rather than hidden.** `n2_base` measured nothing (0 calls): on a checkpoint with no gate
`_depth_gate_from_condition` returns before it ever calls the mask helper the probe was hooked to, so no
depth mask was captured. The hook now sits on the gate entry point, which both checkpoints call, but the
base's attention share has not been re-measured — and N2 is not posted, so nothing waits on it.

---

## 2026-09-09 — the message is drafted, every number checked back, nothing sent

§6 is filled (13 rows in `results/RESULTS.md`, each read from the `metrics.json` its provenance block names),
the critic pass is done and its three findings are adopted, and `MESSAGE.md` is written. §5's order was kept:
fill §6 → a different model reads the artifacts → then the post is written from §6.

The draft carries five claims in §7's order — P1 and P2 first because a reader can check them in a minute,
then P4 and P5 because they cost nothing to fix, then P3 with its scope stated, then the link. §7's
exclusions are honoured: no closed-loop episode counts, no claim that the depth monitor is useless, no
generalization past this checkpoint and LIBERO, and no arithmetic on the paper's table (P6 is not posted).

Then every number in the message was checked back against the artifact it came from — 17 checks, all pass:

| in the message | artifact value |
|---|---|
| bias within 0.00027 of sigmoid(−4) | 0.00027273821486738237 |
| gate head ‖w‖₂ 0.0006 to 0.184 | 0.00056623…, 0.18418712… |
| 17 policy checkpoints, 1 with the gate | `['allenai/MolmoAct2-Think-LIBERO']` |
| 372 off by exactly one | histogram `{"1": 372}` |
| episodes 3 through 1684 | min 3, max 1684 |
| listed indices 0–378 | `[0, 378]` |
| 1690, 1691, 1692 absent; 133+140+109 = 382 | sum 382 |
| the gap 273,465 − 273,083 | 382 |
| image match 0.864, argmax 20 of 20 | both |
| arbiter 10/10 against 1, 2, 0 | both |
| shuffle 0.15% of an image swap | 0.0014626461452948132 |
| shuffle 2% of the sampler's noise | 0.023368417387424886 |
| const 0.4% of an image swap | 0.004243000086271759 |
| remove 7.5% of an image swap, 1.4× the noise | both |
| ~10% attention mass against 17% uniform | 0.09674…, 0.16996… |
| grid 0.966 against DA2, −0.97 against metric truth | both |

**Nothing has been sent.** The file says so in its own header. Posting is the repository owner's decision;
this study's job was to make sure that every sentence in it would survive being checked, and it does.

One gap stands, recorded in the row above and in the message's absence of any claim about it: `n2_base` was
never re-measured after the hook was fixed. N2 is a write-up-only cell, so nothing in the message waits on
it.

---

## 2026-09-09 (later) — P4 retagged: the scan stopped one file short of the dataset

Found while DEPTHOPEN was reading the same dataset's layout for its training subset. `infra/aws_pg/jobs/
postcheck_files.py:38` carries `N_DATA_FILES = 378` as a **hard-coded constant**, and the P4 child scanned
`range(378)`, i.e. `file-000` … `file-377`.

Three independent numbers say that list is one file short:

| source | number |
|---|---|
| Hub `dataset_info(files_metadata=True)`, same revision `fe3ead44` | **379** entries under `data/chunk-000` |
| dataset viewer `/size` | **273,465** rows, `num_bytes_parquet_files` 34,934,782,797 |
| the recon listing's `bytes_by_top_dir["data"]` | 34,934,782,797 — the same bytes, so the viewer read every file |
| POSTCHECK's own scan | 273,083 rows |

273,465 − 273,083 = **382**, which is exactly the listed length of episodes 1690 + 1691 + 1692. So
`file-378.parquet` exists, holds those three episodes, and was never opened.

**Withdrawn:** "3 listed episodes are absent from the data files", the 382-frame gap against `info.json`,
"the files are numbered 0–377", and "1,690 episodes present". Those were instrument artifacts.

**Still standing:** the off-by-one itself. An unopened LAST file cannot change which file holds an episode
that lives in files 0–377, and the 372 mismatches are episodes 3–1684 with `actual = listed + 1` in every
one. It is re-measured anyway, over an ENUMERATED file list, in DEPTHOPEN's first job, which needs the true
episode-to-file map to build its training subset. `MESSAGE.md` now carries the withdrawal at the top and at
the claim; it was already unsent, and it must not be posted until the re-measure lands.

**The lesson, in the register the repo keeps them:** a hand-typed count is the same defect class as a
hand-typed weight list, which `CLAUDE.md` already bans for exactly this reason. The scanner took `n_files`
as an argument and no caller ever checked it against the repository listing — and the shape of the error was
a clean, plausible story (3 absent episodes whose lengths sum to the frame gap) rather than a crash.

**Re-measure landed the same day.** DEPTHOPEN's first job enumerated the data files from the Hub listing
(379: `file-000` … `file-378`) and re-ran this scanner over all of them. `results/depthopen/data/1/out/
p4_recheck.json`:

| count | POSTCHECK (378 files) | re-measured (379 files) |
|---|---|---|
| episodes listed | 1,693 | 1,693 |
| episodes present | 1,690 | **1,693** |
| rows present | 273,083 | **273,465**, exactly `info.json` |
| `data/file_index` mismatches | 372 | **373**, every one off by +1 |
| `dataset_from_index` / `length` mismatches | 0 | 0 |
| episodes listed but absent | 3 | **0** |

The mismatching episodes run 3 to 1690, the first being episode 3 (listed file 0, actual file 1). So the
released metadata has exactly one bug, not two, and it is one episode larger than first reported.
`MESSAGE.md` now carries the corrected sentence in place of the withdrawal, and the RESULTS row records
both the retag and the re-measure. Still unsent.
