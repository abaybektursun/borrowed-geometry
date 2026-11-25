# Arms notes, 2026-11-05

Branch `bg/arms`. Nothing here has run on a model, an instance, or AWS. The dry run covers the logic and the shape of every job on a fake with Bolmo's module names. It does not show what Bolmo does. Section 1 needs a decision. Section 6 lists what only a cloud run can settle.

## Files

| file | what it holds |
|---|---|
| `infra/pg/bytegraft_arms.py` | every recipe of rounds 1 and 2 and the class N continuations. Its git blob is the recipe hash of §4.2 |
| `infra/pg/bytegraft_routes.py` | gap, forced parse, S50, k, T and the outcome tables, as pure functions |
| `infra/pg/bytegraft_fold.py` | `fold` by document index on OLMES tasks, NOTES_core P5 |
| `infra/aws_pg/jobs/bytegraft_bank.py` | `Job` and `bank`: one way to read an entry and write §6 inside the loop |
| `infra/aws_pg/jobs/bytegraft_round1.py`, `_round2.py` | the rounds, one command each |
| `infra/aws_pg/jobs/bytegraft_continue.py` | class N runs on the editor's scorer and meter, `default_replay`, `prune`, `reduce` |
| `infra/aws_pg/jobs/bytegraft_reads.py` | run, chain, value, rescore, closing, references, mount, deep, budget |
| `infra/aws_pg/jobs/bytegraft_season.py`, `_seal.py`, `_hnetroom.py` | item-set build, held-out read, H-Net headroom test |
| `infra/aws_pg/jobs/bytegraft_dryrun_arms.py` | prints `BYTEGRAFT_DRYRUN_ARMS_OK`. `--only unit` runs the logic alone |

## 1. Spec problems

| # | where | problem | what the code does | who decides |
|---|---|---|---|---|
| A1 | §3.6 "read on entries that reach `check`" and §16 | Round 1 saves 92 entries. Guards on each cost about 0.058 GPU-h × f: 1,200 `fold` documents and 1,300 `decode` items. So round 1 reads about 17.7 GPU-h × f against its 11.5 (table below) | `--guards all` is the default, as written. `--guards picks` leaves the 37 entries of the curve of accuracy against Δ kept, F's repeat and the shuffled patches of the 5 swaps unread, and saves about 2.5 | Coordinator, before launch. Next lever: `scalar`'s 120 `dev` reads take 2.4 GPU-h × f, and on 400 stratified items 0.8 |
| A2 | §5.4 `SE = k·100·√(d/n)` | k is measured on F against S, a pair with a large D and discordant items that point one way. `√(d/n)` is above the true item-level SE there, by up to 30% at d = 0.5, so k would read low and §3.4's 25% test would rarely fire | `clustered_k` divides by `100·√((d − D²)/n)`. At small D, as in challenger pairs, the two agree, so §5.4's formula stands where it is used | Settled by this reading |
| A3 | §3.5 `row` | "about 4,096 values each" can mean one arm per byte or one fit on all four | One fit on the 8 rows together, N = 16,384. It is the strongest form of the answer-format shortcut, and that is what a reference must bound | Settled by this reading |
| A4 | §8 stage B | "the 2 patch sizes around stage A's S50" | S50 and the patch size below it, since a fit above S50 teaches little about a smaller cap | Settled by this reading |
| A5 | §3.5 `scalar` | "3 doses" has no unit | 1, 3, 10 × the tensor's std. A tensor of equal values takes its value as the unit | Settled, marked [I] |
| A18 | §10 `LLM adds`, `specific` | "All rows hold" does not say what a row with no read does | `specific` on a patch whose shuffled patch equals it reads n/a, per NOTES_core P4, and does not fail W1. `LLM adds` with no `default_replay` at a cap reads False | Settled by this reading |
| A6 | RESEARCH round 2 | Gain arms add stored numbers to a P0 already at its cap | N grows by the gains, the entry prints `over_cap`, and it cannot be that cap's winner. At 10⁵ that costs up to 65% more numbers, so a gain arm may read best and still not be P0 | Read after round 2 |
| A7 | §5 `kl_line` | "its pre-registered line" has no value | KL(S ‖ F) on 32 D_o rows, in nats, fixed at stage A: a fit past F's own distance has left the anchor | Settled, marked [I] |
| A8 | RESEARCH round 1 | "sparse", "dense", "near α 0.2", "only near α 1" have no numbers | `bytegraft_routes.py`, marked [I]: share of positions 10%, rank 5, G at half the gap at α 0.2 and at α 0.8 | Pre-registration 2 |
| A9 | RESEARCH round 2 | "Shuffled support" on a neuron patch. A random entry mask loses the structure, and CLAUDE.md Instruments 3 asks for a structured control | One random permutation of neurons per layer moves rows and columns together, and the realized change moves with them, so count and energy match. Outside the `mlp`, random entries of the same tensor | Settled by this reading |
| A10 | §10 | Guards for every pick would pass the 3 GPU-h × f reserve | The held-out guards read S, F and the L pick at each cap. The N pick gets `sealed` only | Coordinator |
| A11 | §5.5 | "top 3 per class" compares `G_check` read on different `check` sets | The last `G_check` of each entry ranks them, and the closing `check` decides among those 3 | Settled by this reading |
| A12 | §4.2 recipe hash | A recipe spans `bytegraft_arms.py` and the job that orders it. One hash fits on a results-table row | All recipes live in `bytegraft_arms.py` and its blob is the hash. A change to a job file after the tag does not change a class. `nonllm_<season>.json` must list every `recipe_blob` in the results table from rounds 1 and 2, or those entries read `R` once it exists | Coordinator, at the tag |
| A13 | §6 `in_fit` | "among the data ids of a `fit` call" compares a word with document ids | 1 when the word is a quoted string of a D_c document the lineage's fits read. L entries read `null` for now: `calls_backward` sits in `cells.parquet`, and no job joins it | Arms, later |
| A14 | §9.2 `commit` | The spec's field is `reason`. It is `evidence` now, per NOTES_harness S3. The goal text never named the field, so its hash is unchanged | §9.2 and §6 need the word changed at the next spec edit | Coordinator |
| A15 | §3.3 `decode_strict` | Saved beside `decode` on every read would add a whole pass | `decode_both` reads both from one generate, about 2 bytes longer per item. The dry run asserts it equals `decode` field by field | Settled |
| A17 | §3.5 "top 5 per family" | Shuffled patch, random-mask fit and dose on the top 5 of each family are in no round's list and no budget. At about 0.25 GPU-h × f per entry and 10 families, that is 12 GPU-h × f | `bytegraft_reads --mode references --top <n>` runs them when called. No job calls it. §10's shuffled-patch read stays in `seal` | Coordinator: which rounds, and what top |
| A16 | §13.1 and S1 | The scorer's path to the seed is gone, as asked. §9.1 still says "reads the `check` seed from its own SSM parameter" | Prepared file only. Editor takes `--check-s3`, and the scorer holds no SSM call | Coordinator: spec text |

## 2. Assumptions

| # | assumption | why it matters |
|---|---|---|
| B1 | D_o rows are windows of the first 2,048 bytes of each document, at most 20,000 rows. Pages can run to MB, and one long row sets a batch's padded length | `fit` batches and GPU memory |
| B2 | The probe draws from the item-set seed of the first set of rounds, and `probe_spent.json` sits in the held-out bucket | The second set of rounds reads `season_1/probe.jsonl` and that file |
| B3 | S's 12-task `fold` on published words comes from the subset reader, in process, on the live model, not from `oe_eval.launch`. OLMES's own `native_id` gives each document's task. Rows meet `ffold` rows by order within a task | This also closes NOTES_core's open check: `fold_agree_S` and `fold_agree_F` in `stage_a.json` |
| B4 | The retained read is micro over documents. The permutation is stratified by subtask, so a prefix holds subtasks in proportion | `mmlu:rc::olmes` reports macro in OLMES |
| B5 | The unconditioned copy of each MC request is dropped. Only `acc_uncond` reads it, and no retained task's primary metric is that | Halves the requests |
| B6 | `fit_swap` and `drop_grow`: 200 steps a segment, 10% of each sparse op moved per change, gradient on 4 D_c batches, `dev` search on 400 stratified items. A `lowrank` start has no entries to swap, so it keeps fitting factors | Fixed by the tag. [I] |
| B7 | A continuation stops when the seconds left would not hold one more step and a commit (`COMMIT_ROOM` 3.5 search reads), or at `--budget-min` less 15 | "same seconds each" holds to one step |
| B8 | A class N run reads `check` 3 times, ladder on, and the leader is the largest shown value, then `dev` | §8 |
| B9 | `default_replay` repeats fit, prune, gains from its last result, a new seed each pass, while its 3 × f GPU-h last, and commits the best by `dev`. One pass takes about 0.33 GPU-h. `gains` takes layers whose variance ratio leaves [0.9, 1.1], worst first, as many as the room under the cap holds | A single pass would leave nine tenths of the row unspent and weaken `LLM adds`. §10 can be read as one pass |
| B10 | `reduce` runs `prune` with tol 0.5, doubling, 6 passes, then keeps the atoms with the most squared change per stored number | Round 5's start must reach S50/10 |
| B11 | η takes one item's width when a pair has no discordant item, since the Ladder needs η above 0 | Only at ties |
| B12 | The closed form uses 64 D_c rows, 2 passes, ridge 1e-3, F's outputs as targets on the working model's parse | A4, K11 |
| B13 | Perturbed text swaps 5% of byte pairs (0, 1), (2, 3), ... of D_o at seed 20261105. Chinese comes from `opencsg/Fineweb-Edu-Chinese-V2.1` | §11.3 asks for a named source and seed. `--chinese-file`, `--chinese-rev`, `--code-file` are named at pre-registration 1 |
| B14 | H-Net code at `3673fe1`, the HEAD read in `LIT_bytes.md`. Package pins from its `pyproject.toml`, with `torch==2.8.*` | §3.1 says "fixed at pre-registration 1" |

## 3. Cost per job, in reads

Item counts come from the code. GPU-h are H100 rates × f, from `RESEARCH_methods.md`: `decode` 60,000 items per GPU-h (`check` is 0.04), forward 250 MB per GPU-h, a 5M-token fit 0.05. Nothing here was measured. `rates` in `stage_a.json` replaces these at round 1.

An entry is one `dev` (1,200 items), one `check` (2,400), and with guards 1,200 `fold` documents (about 4,400 requests), 300 Lambada, 500 EXECUTE and 500 `_rand` by `decode`. With guards it costs about 0.116 GPU-h, and 0.06 without.

| job | reads | GPU-h × f, guards all | with `--guards picks` | budget |
|---|---|---|---|---|
| `round1 --stage A` | 77 entries: 3 references, 16 swaps, 18 α, `scalar`, `row`, gains, 37 Keep. Plus 120 `dev` for `scalar`, 6 `dev` in 2 fits, 36,000 published items for each of S and F, 4 forced parse pairs on `dev` and published | 13.0 | 10.5 | |
| `round1 --stage B` | 15 entries, 12 fits with 3 `dev` each, F′ | 3.2 | 3.2 | |
| `hnetroom` | 5 classes × 2 recipients, 8 H reads, 10 MB each | 1.5 | 1.5 | |
| round 1 total | | 17.7 | 15.2 | 11.5 |
| `round2` | 46 entries (22 per cap, S, F), 32 fits with 3 `dev` each | 9.3 | 8.0 | 7 |
| `continue`, one run | 7,200 × f kernel seconds by the meter. 400 `dev` items per 200-step segment, 3 `check`, 1 commit | by the meter | | |
| `continue --method default_replay` | 10,800 × f seconds per cap. About 40 reads of 400 items a pass, 0.33 GPU-h | by the meter | | |
| `reads --mode run` | one entry per run, plus S and F | 0.116 each | | |
| `reads --mode chain` | one entry per run and one `check` per start | 0.16 each | | |
| `reads --mode rescore` | S, F, best and 3 challengers on `check` | 0.4 | | |
| `reads --mode closing` | up to 9 `check` reads per cap, plus S and F | 0.8 | | |
| `reads --mode deep` | one forward of `dev`, 96 `probe` forwards | 0.01 | | |
| `season` | no GPU | none | | |
| `seal` | 12 `sealed` reads (6,000 items), guards on 4 states (2,000 `fold` documents per task, 3,000 `decode` items), 2^c `check` reads per L pick, 2 replays | 3.2 | | 3 |

## 4. What changed outside my files

| file | change | why |
|---|---|---|
| `bytegraft_venv.py` | `ensure()` returns at once with no `/opt/pg` | Commit 6536bf61d made both older dry runs call `aws s3 cp` on the laptop and fail. I ran that once before I saw it: the call failed, with nothing changed. It is fixed, and no later run reached AWS |
| `bytegraft_lib.py` `rank_delta` | `delta(s, f)`, it was `delta(f, s)` | **Bug.** Core's `delta(a, b)` is b − a, so the delta was S − F and `rank_delta("grad")` ranked the wrong sign on real core. The harness's fake had `a − b`, which hid it. Both are fixed, and a test takes a step down the gradient as donor and needs scores above 0 |
| `bytegraft_lib.py` `prune` | Atoms go in runs past 4,096 | At 10⁸ a python list of atoms costs 10 GB. At or under 4,096 atoms the search is the same as before |
| `bytegraft_lib.py` | labels on helpers, `gnorm`, `donor=`, `_use` takes a state, `F_rank_in_S` in `disagree` | items 1, 9 |
| `bytegraft_models.py` | `Patch.tools`, `op_tools`, `select`, `ROOM_PINS` | items 8, 9 |
| `bytegraft_fit.py` | `noise`, labels on the patch | the flat-noise arm |
| `bytegraft_score.py` | `decode_both` | A15 |
| `bytegraft_board.py` | `taught` and `next` columns, `rollback_subsets`, `n_seconds`, `format_route` | §0, §8, §10 |
| `bytegraft_scorer.py`, `bytegraft_loop.py`, `bytegraft_editor.py`, `bytegraft_sandbox.py` | items 6, 9, 10, 11 | NOTES_harness S1, S3, S4, S6 |

## 5. How far the dry run goes

`python -m infra.aws_pg.jobs.bytegraft_dryrun_arms` runs every job as a real process on `ArmsBolmo`, through real core, on a tiny item-set folder, and the item-set build job on real sizes. Each outcome row of §8's gap and forced parse tables, §3.7's S50 rules and §10's failing inputs has a test on synthetic reads.

A green dry run says little unless it can fail, so each rule was broken on purpose, in a scratch copy, one at a time: 126 faults, of which 1 did not apply after a later edit. The first pass caught 94 of 125. Of the 31 survivors, 28 were real gaps and each now has a test, and 3 were equivalent lines, which I removed. Each of the 122 faults that remain fails the dry run. One of them, a meter with no limit, hangs in place of failing, and I stopped it by hand. The real gaps included `W1` ignoring its rows, the shuffled patch reading the pick's own rows, and `check` rows swapped for `dev` rows in a pair. The script is `/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/a9cc7caa-2b50-4aac-a13f-263acd1bbf87/scratchpad/arms/mut/mutate.py`, not committed.

Bugs the dry run or review found in my own code, each fixed with a test where it could recur: a ranking read the working state a fit had left; `beats` took D = 0 at SE = 0 as a pass, which the identical-patch failing input caught; an EXECUTE row could return in a later set of rounds, since the pool got its rows after `spend`; overlapping byte swaps lost bytes in the perturbed class; η read 0 on a tie; `id(patch)` could reuse a freed patch's score.

What the dry run does not show: anything about `oe_eval` beyond the row logic, since a fake stands in for `HFLM_Bolmo_Verbose` and the task classes; `hub_inputs`; H-Net's model and venv; S3 and SSM calls; `Job.pull` and `push`.

## 6. What only a cloud run can settle

| check | where it shows |
|---|---|
| `HFLM_Bolmo_Verbose(pretrained=<live model>, tokenizer=AutoTokenizer...)` runs and takes `max_length`. Read from `lm_eval` 0.4.3 text only. The tokenizer must pass its `PreTrainedTokenizer` check | first guard read. Loud |
| `oe_eval.run_eval.load_task` imports with the fork's packages, and `mmlu_<subject>:rc::olmes` is in `TASK_CONFIGS` | first guard read. Loud |
| OLMES order within a task equals `published_items` order | `fold_agree_S` in `stage_a.json`, which should sit near 1 |
| `greedy_acc` through the reader on the 12 tasks against the published 14-category number | `fold_F` beside J0b's 57.2 |
| `model(ids, boundary_mask=mask, use_cache=False)` takes F's forward on S's parse, and `mlp.down_proj` is called with positional input | `linear_io`, `neuron_means`. Loud |
| Local encoder and decoder `down_proj` inputs have a batch by patch, so `reshape(-1, I)` averages right | `neurons.npz` shapes |
| Dense Adam on F32 plus one model fits 48 GB with F and S off the GPU | `R1.fprime` |
| SVD of `subword_embedding` [100278, 2048] on the L40S | stage A's curve of accuracy against Δ kept, svd |
| Rates against A1's estimates | `rates` in `stage_a.json` |
| A fit at N = 10⁸: `fit` holds index tensors on the GPU | stage B when no patch size reaches half |
| Short SHAs in §3.1 resolve on the hub for H-Net and `Bolmo-7B-Stage1` | `snapshots`, `b_terms` |
| `flash_attn==2.8.0.post2`, `mamba_ssm` and `causal_conv1d` build against `torch==2.8.*` on the AMI | `ensure_hnet`, about 15 minutes |
| `hnet_2stage_XL*` hold one `.pt` or `.bin` file each | `load_hnet` asserts |
| `model(ids)` in packed mode, batch 8, in `bfloat16` | `hnet_logp` |
| `pg-bytegraft-seal-profile` reads `/pg-lineage/bytegraft/season-seed` and `/pg-lineage/hf-token`, writes the held-out bucket, and writes `results/bytegraft/bank/` | item-set build job, first run |
| D_c holds `Answer: "` in every document | `d_c_rows` asserts. 2,849,928 documents, about 4 GB as rows in the job's RAM |
| `benjamin/execute` config `eng` at `8b1170d` has rows with `split`, `prompt`, `answer` | `hub_inputs`. Each split of the config is read |

## 7. Follow-ups outside this task

- §6's `analysis/` loader that joins all entries by id is not built. The data it joins is saved.
- §4.4's frontier, one slot per family, is not built. `board.jsonl` holds what it reads.
- `lessons.jsonl` rows are a person's or an LLM's to write. `LESSONS.md` of each job holds the outcome rows that fired, and `validate_lessons` stays the check.
- `ENGINEERING.md`'s file table lacks `bytegraft_bank.py`, `_routes.py`, `_fold.py`, `_continue.py`, `_reads.py`, `_season.py`.
- `rounds/R1/hnetroom.json` lands only with `--board-s3`. Without it the grid's Y16 reads `not read`.
