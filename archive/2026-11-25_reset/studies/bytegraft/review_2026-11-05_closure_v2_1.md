# BYTEGRAFT closure check, SPEC.md v2.1, 2026-11-05

Reviewer: Opus 5.5, final reviewer. Nothing was launched. `SPEC.md` was not edited. No git commit.
Read: `SPEC.md` v2.1 in full, `review_2026-11-05_critic_v2.md`, `review_2026-11-05_verify_v2.md`, the adopted sections of `RESEARCH_methods.md`, the pinned `modeling_bolmo.py` saved in the scratchpad, read as text.
Tags: [code] read in the pinned copy, not run. [C] computed here. c is GPU-h for one `check` read; 0.04 and 0.08 are the critic's two assumptions.

## Answer in 3 lines

1. v2.1 closes 35 of the 51 items, partly closes 15, and leaves 1 open (row 10.12, "at most 6.4" in C1). Every remaining item is a text edit at 0 GPU-h.
2. New: 9 BLOCKS, 28 NOTES. The chain, which is the program's highest-leverage change, cannot run as written: its start rule conflicts with §5.4, no run is assigned to S50/10, and its value read needs runs that do not exist. `LLM adds` has no defined replay for free-form runs, and `BOARD.md` in the editor's data folder shows editors exact `check` and guard numbers.
3. With these edits the spec can serve as the pre-registered plan once substrate is approved. `repeat` and the level 0.025/2^k both work, with small additions. All sums in the header, §8 and §16 hold.

## Closure table

### Critic BLOCKS: 8 CLOSED, 10 PARTLY, 0 OPEN

| ID | status | section | what remains, with exact text |
|---|---|---|---|
| B1 word pool | CLOSED | §3.4 | The first set of rounds builds. The count for later sets of rounds is M3 |
| B2 `retained` | CLOSED | §3.6, §10 | Keys, stratified draw, 2,000 items and F control are in. Draw order is M7 |
| B3 classes | PARTLY | §4.2 | Rule is in. Add under the class table: "Each script entry stores its recipe's git blob hash. A script whose hash is in the tag and whose ancestors are all class `N` reads `N`. Any other script with no LLM ancestor reads `R`. Rounds 1 and 2 run before the tag, and their recipes enter its tree. Failing input: a fixed recipe with an `R` parent reads `R`." Without this, an `N` child of an `R` patch passes, and rounds 1 and 2 have no tag to read |
| B4 `decode` outcomes | PARTLY | §3.3, §7 | Stop rule, `stop`, prompt and `token_decode` are in. The added mask breaks G-DECODE: X7 |
| B5 patch | PARTLY | §3.2, §3.5, §7 | Five inputs, dose, shuffled patch and `apply` are in. `repeat` needs M27 |
| B6 editor | PARTLY | §9.1 to §9.3, §7 | Pipe, handoff, fallback, kernel pause, accounting step and J0c are in. Add to §9.1: "Kernel scratch and `outbox/` sit under a 200 GB quota. `cells.parquet` adds CPU and GPU utilization, and `N` continuations report the same. The scorer reads the `check` seed from its own SSM parameter." Add to §13.1: "\| `check` seed \| new SSM parameter, one IAM statement, read by the scorer only \|" |
| B7 `METHOD` | CLOSED | §8, §10, G-DRY | 2/70 = 0.029 at 4 against 4 [C] |
| B8 `broad`, comparisons | PARTLY | §3.5, §10 | T, adjusted score, F control and `scalar` are in. `row` lost two parts of the fix. Replace the `row` line's definition with: "for `Y`, `N`, space and `"`, the class row and its boundary form, about 4,096 values each, fit by `fit` defaults on that support" |
| B9 cap | PARTLY | §3.7, §10 | Patch sizes, step-down, two caps and rule for sets of rounds are in. No run works at S50/10: X3 |
| B10 carry | CLOSED | §4.3 | `repeat` case is in M27 |
| B11 `fit` data | CLOSED | §9.1, §9.2, §3.6 | "D_c's words" needs a name: M8 |
| B12 budget | PARTLY | §8, §16, §3.5, §5.3, T16 | Billed hours, two stages and projection are in. Parity has no slack: X4. Reserve is short at c above 0.04: M15 |
| B13 loop | PARTLY | §5.1, §5.2, §6, §9.2 | Schema, validator, evidence and mount are in. The validator cannot test an undefined group. Add to §5.2: "A shortfall is an entry whose `PLAN.md` prediction missed. A shortfall group is the shortfalls of one family." |
| B14 Ladder | CLOSED | §5.4 | Promotion, η pair and rounding are in. Its limit on the chain is X2. Clustering is M14 |
| B15 W1 claim | PARTLY | §2.1, §10 | W1 text, `SKILL` and `METHOD` are in. `LLM adds` cannot be computed: X1 |
| B16 gap table | CLOSED | §8 | Like-for-like reads, order and else row are in |
| B17 parse | CLOSED | §3.6, §10, §6 | `generation` row works as a separate row. F control is M23 |
| B18 executor list | PARTLY | various | 15 of 16 closed. Item 14 is not: "filled mechanically" has no formula. Add to §1: "KL line: the smallest KL(S ‖ θ) on D_o among round 1 entries whose mean retained score falls more than 3 points below S. If none does, KL(S ‖ F) on D_o." |

### Critic NOTES: 11 CLOSED, 3 PARTLY, 0 OPEN

| ID | status | section | what remains, with exact text |
|---|---|---|---|
| N1 totals | CLOSED | header, §8, §16 | 69.5 everywhere |
| N2 held-out SE | CLOSED | §10 | |
| N3 closing quote | CLOSED | §3.3 | |
| N4 `dev` | PARTLY | §9.2 | `gen_items` is in. The first stage of 400 items is not. Add to §8's conflicts line: "Halving in `RESEARCH_methods.md` D starts at 400 `dev` items, stratified by task, not 133." |
| N5 sets of rounds | CLOSED | §10 | Level judged below, M28 |
| N6 early close | PARTLY | §5.5 | Pooled rule is named, but a held-out value is not paired with a `check` read: M2 |
| N7 one `check` | CLOSED | §5.5 | |
| N8 adopted conflicts | PARTLY | §1, §8 | The 5 are settled. 5 more exist. Add to the conflicts line: "'size cap halved' becomes round 5's S50/10. 'at most 5 patches' becomes §5.5's shortlist. Rule 3 of `RESEARCH_methods.md` D gives way to §5.4's pooled rule. 'Tighten floors' in round 1's scalar row becomes: that reference's gain prints beside every entry. The share columns of that table give way to §8's blocks." |
| N9 pins | CLOSED | §3.1, §3.3 | `hnetroom` pins are X9 |
| N10 kernel env | CLOSED | §9.1 | |
| N11 run budget | CLOSED | §9.3 | Wall limit is M20 |
| N12 quota, date | CLOSED | §13.1, §13.2 | |
| N13 goal text | CLOSED | §9.2, §9.5 | |
| N14 mindset | CLOSED | §9.5, §5.2, §11.3, §10, header | New items are M25, M26, M16 |

### Verifier WRONG rows: 16 CLOSED, 2 PARTLY, 1 OPEN

| rank | row | status | section | what remains, with exact text |
|---|---|---|---|---|
| 1 | 2.11 pool rounds | CLOSED | §3.4 | M3 |
| 2 | 1.16 G-GRAD | PARTLY | §7, T12 | `fit` is covered. Other gradient reads and the finite-difference read are not: X8 |
| 3 | 6.16 `--no-weights` | CLOSED | §13.1 | |
| 4 | 1.7 exactly L bytes | PARTLY | §3.3, §7 | "L or a recorded stop" is in. The mask conflicts with the check: X7 |
| 5 | 8.14 round 3 | CLOSED | §8 | 10 + 8 + 2 = 20 |
| 6 | 8.15 idle hours | CLOSED | §16 | |
| 7 | 3.11 `_rand` | CLOSED | §3.6 | |
| 8 | 3.9 EXECUTE | CLOSED | §3.6 | |
| 9 | 8.11 held-out SE | CLOSED | §10 | |
| 10 | 8.10 `METHOD` | CLOSED | §8, §10 | |
| 11 | 6.12 usage rows | CLOSED | §9.4 | `Retryable` import is M19 |
| 12 | 6.24 J3a | CLOSED | §7, §9.1 | |
| 13 | 3.5 300 items | CLOSED | §3.6 | |
| 14 | 1.15 oracle reads | CLOSED | §3.3 | `ffold` |
| 15 | 8.16 `hnetroom` cost | CLOSED | §11.3, §16 | |
| 16 | 10.11 round 2 shares | CLOSED | §5.3 | The new wording has its own conflict: M18 |
| 17 | 10.12 "at most 6.4" | OPEN | §1.1 C1 | Replace with: "31-point room against about 6.4" |
| 18 | 4.4 GLUE | CLOSED | §2.2, §16.2 | |
| 19 | 4.7 KL-LoRA | CLOSED | §16.2 | |

Totals: 35 CLOSED, 15 PARTLY, 1 OPEN.

### The named checks

| check | result |
|---|---|
| cross-references | All resolve, except `J0b's successor` in §3.2 (M27) |
| job names | J0a, J0b, J0c, `hnetroom`, `bytegraft_dryrun` agree. 5 checks have no job: M12 |
| check names | 8 checks, used consistently in §10 and §12 |
| budget, §8, §16, header | 69.5 GPU-h × `f`, 11 runs, $154, 20 to 32 h, every row of the `f` table and $650 recompute [C] |
| Round 3 block, §9.3, quota | 18 + 2 = 20. 9 jobs in waves of 4 is 3 waves, at most 24 h. If another session holds 16 vCPU, 5 waves, at most 40 h. A `g6e.4xlarge` fallback takes 16 vCPU: M20 |
| class `N` parity | Does not fit: X4 |
| `check` counts | 3 in §3.4, §9.2, §9.3, §9.5. 5 draws in the first set of rounds. `N` side has no rule: M17 |
| pre-registration order | §1 and §13.2 agree. Pre-registration 2 lacks 2 values (M14), and §8 makes it wait on a side job (X9) |
| set sizes | 1,200, 2,400, 6,000 and 96 hold. The word count of a set of rounds does not: M3 |
| §5.5 wording | M2 |
| fit padding, `fit`, T10 | X8, M10 |
| `LLM adds` on free-form cells | Not computable: X1 |
| editor's data folder carrying `check` | Yes, three ways: X6 |
| `guard_proxy` overlap | Excluded by rule, but no draw order enforces it: M7 |
| `in_fit` computable | From `fit` calls only, and constant on fresh words for class `N`: M8 |

## New findings, BLOCKS

A BLOCKS finding stops a run, misleads a number, or leaves a rule no executor can apply. Each fix costs 0 GPU-h.

### X1. `LLM adds` has no defined replay. §10, §4.1

"Each LLM decision set by the default script" needs typed decisions. §9.1 gives editors free `python` cells, so none exist, and no default script is named. A chained pick has several LLM runs in its lineage. The row also reads on `check`, where the pick was chosen, which favours the pick.

Replace the row with:

> | LLM adds | the pick beats `default_replay` at its cap by 2 paired SE, both read on `sealed` | a run that only calls `fit` from P0 with defaults |

Add under the table:

> `default_replay` is a class `N` recipe, fixed at `bytegraft-nonllm-<season>`. From P0 at the cap it runs `fit` with defaults on P0's support, then `prune`, then `gains`, with 3 × `f` GPU-h per cap from the `N` share of rounds 4 and 5. No decision is parsed from `python` cells: the row replaces all LLM steps at once, so it is defined for free-form runs and chained lineages. `default_replay` joins the shortlist at each cap.

The named failing input fails by construction, since the replay's first step is that run. Added cost: 2 more patches on `sealed`.

### X2. The chain's start rule conflicts with §5.4. §8

"Each starting from the best `L` patch so far". Under §5.4 a new best needs a read on a later fresh `check`, and "the selection-round read does not count". Three runs share one round's `check`, so no patch can become best inside a round. The chain then repeats one start. Fix: the block under X5.

### X3. No run works at S50/10. §3.7, §8, §10

W1 reads two caps, and Holm spends error on both. Round 3 says "same cap". Round 4's "size cap halved" is not a patch size. So an executor must ask which of the 11 runs and which `N` seconds go to S50/10. If all go to S50, the tight cap has no `L` entry.

- Round 3 block: replace "4 LLM runs from P0, against" with "4 LLM runs from P0 at S50, against".
- §3.7: replace "After round 2, P0 is that round's winner at the cap." with "After round 2, each cap has its own P0: that round's winner at that cap."
- Rounds 4 and 5: the block under X5.

### X4. Class `N` parity leaves no compute for anything else. §8, §16

From round 3 on, `L` is 11 × 2 = 22 GPU-h × `f`. Round 3 gives `N` 8, so `N` needs 14 more. Rounds 4 and 5 hold (14 − 6) + (15 − 6 − 3) = 14 [C]. That leaves 0 for editor `check` calls, which charge no seconds, for reference rescoring, and for steps on `L` parents. Those need 0.6 to 1.2 GPU-h × `f` per round at c = 0.04 to 0.08 [C]. "Total for the set of rounds" also does not say whether rounds 1 and 2 count.

Totals need no change. Place this table after the block under X5, whose last paragraph holds the parity sentence:

| round | `L` editors | `N` | reads and steps on `L` parents | reserve | total |
|---|---|---|---|---|---|
| 3 | 10 | 8 | 2 | | 20 |
| 4 | 6 | 6.5 | 1.5 | | 14 |
| 5 | 6 | 5.5 | 0.5 | 3 | 15 |

### X5. The chain's value read needs runs that do not exist. §8, Y12

"A chained run against a fresh P0 run ... over 3 pairs". Rounds 4 and 5 hold 6 chained runs and no fresh P0 run. 3 more would cost $42 and 6 GPU-h × `f`, outside §16.

Replace the paragraph "Rounds 4 and 5, chained editors" with:

> **Rounds 4 and 5, chained editors.** 6 runs in sequence, 3 per round. Round 4's runs work at S50, and the first starts from the round 3 run that leads on round 4's `check`. Round 5's runs work at S50/10, and the first starts from the best round 4 patch reduced to S50/10 by `prune`. After each run the scorer reads that run's last commit and its start patch on the round's `check`, outside the run's 3 calls. The next run starts from the last commit if it leads by η, else from the same start. This start rule does not change the current best, which §5.4 sets. Each run has the notes of the run before and the editor's data folder, except run 2 of each round, which keeps notes withheld and has no editor's data folder.
>
> The chain's value is a read with no extra runs: the gain of each of round 4's 3 runs over its start, against the gain of one round 3 P0 run over P0, both on round 5's fresh `check`. Pairs match on notes: runs 1 and 3 with the 2 round 3 runs that had notes, run 2 with a notes-withheld run.
>
> Class `N` recipes get GPU-s from round 3 on equal to the kernel seconds of the 10 P0-lineage editor runs, split by round as below and half at each cap in rounds 4 and 5. `board.jsonl` computes both sums. The exploratory run from S is outside this count, and a pick whose lineage holds it says so. Scripted steps on `L` parents come from the reads column.

### X6. The editor's data folder shows editors what §3.6 and §5.4 keep from them. §9.2, §4.3

A mount can carry `check` content in three ways:

1. `BOARD.md` holds exact G on `check`, per-task gains, retained, Lambada, EXECUTE, `_rand` and parse (§4.3). §5.4 item 3 rounds these for editors, and §3.6 says guards stay held out. A chained run sees exact numbers on the same `check` it is reading.
2. `lessons.jsonl` has a free-text `claim` and `evidence` keys. The coordinator writes them after reading `items.parquet`, so a row can quote a `check` word.
3. `tensors.parquet` gradient norms name no data set.

Replace the first sentence of the paragraph on the editor's data folder in §9.2 with:

> **The editor's data folder, read-only:** `BOARD_editor.md`, `lessons.jsonl`, archive patches, `tensors.parquet`, `neurons.npz`, swap map, SVDs of Δ, `deep/`. `BOARD_editor.md` is generated from `board.jsonl` with `check` values rounded by §5.4 and all guard columns removed. The round-boundary script builds the mount from this list and searches each text file for every drawn `check` word and sentence, and a hit raises. Its failing input is a lessons row that quotes a `check` word. Gradient norms in `tensors.parquet` are computed on `dev`.

### X7. The mask in §3.3 breaks G-DECODE in §7

§3.3 masks classes 3 and 263. G-DECODE requires "head patches forcing class 3 ... score wrong with no raise". With the mask, argmax takes the next class, so a patch that only raises class 3 scores as the model without that row. The check then fails on a correct scorer. The spec merged two fixes that do the same job: the verifier's mask and the critic's stop.

The stop alone is enough [code]. `stopping_criteria[i]` runs at `:1463`, at the end of the loop, on the folded list. Class 263 is folded to 3 first, so `finished` is set before the assert at `:1349` and before `expand_byte_ids`. Custom criteria are kept: `_get_stopping_criteria` merges them, and `generate` builds one list per item.

In §3.3, replace "Classes 3 and 263 are masked by a logits processor, so the assert at `modeling_bolmo.py:1349` is not reached." with:

> The stop runs at the end of each loop, on folded ids, so classes 0, 2, 3 and their boundary forms end the item before the next forward. The asserts at `modeling_bolmo.py:1349` and `tokenization_bolmo.py:235` are not reached.

### X8. The padding rule covers `fit` only. §7, §3.5, §5.2, §8, §9.2

G-GRAD pads `fit`. These also take gradients on unpadded items, and read a partial gradient at answer bytes with no error: `scalar` (§3.5), the gradient-Δ selector (§8 step 7), `rank_delta`, `gains`, the on-support and off-support norms (§5.2, §6), gradient share by part (§6), and any editor cell. So round 1's selectors and two cause tags can be wrong in silence. G-GRAD's train-against-eval comparison also has no pass rule, and the verifier's finite-difference read was not adopted.

In G-GRAD, replace "So `fit` pads to a multiple of 64 in `train()`, and answer positions are never in the tail." with:

> So every gradient read pads to a multiple of 64 in `train()`, through one helper, `grad_pass`. `fit`, `rank_delta`, `gains`, `scalar`, the gradient-Δ selector and the on-support and off-support reads use it. The kernel help text says an unpadded `backward()` in `eval()` returns a partial gradient at the tail.

Replace "Scores from `train()` and `eval()` kernels are compared on 300 items." with:

> Scores from `train()` and `eval()` kernels agree within 2 paired SE on 300 items. At one answer byte, a finite difference on one mLSTM weight agrees with autograd within 10%.

### X9. `hnetroom` cannot run as written. §3.1, §8, §11, §11.3, §13.1

It runs in round 1, but it has no pins, no seed or venv row, and no text sources, and §11 says each question "gets its own plan when its turn comes". H-Net needs `mamba_ssm`, built from source (verifier). §8 also orders pre-registration 2 after it, so a side job can hold up S50. Substrate should be approved once, so this belongs in the first request.

- §3.1, add rows:

> | H-Net models | `cartesia-ai/hnet_2stage_XL`, `_chinese`, `_code` | `c56e23e0`, `01db28db`, `3787f873` |
> | 7B recipient | `allenai/Bolmo-7B-Stage1` | `36da4529` |
> | H-Net code | `goombalab/hnet` | fixed at pre-registration 1 |
> | core code | `allenai/bolmo-core` | `2d8178b` |

- §13.1, add row: "\| `hnetroom` \| its own job venv with `mamba_ssm` built from source. `.pt` files and `Bolmo-7B-Stage1` are pulled at the pins through `hf_online_setup`, with no S3 seed \|"
- §8 stage B: replace "`hnetroom`, §11.3. Then pre-registration 2." with "`hnetroom`, §11.3, runs beside stage B. Pre-registration 2 does not wait for it."
- §11 opening: replace with "Each gets its own plan when its turn comes, except `hnetroom`, whose plan is §11.3."
- §11.3, add: "Sources are named at pre-registration 1. Ordinary web is D_o, CUTE-style is D_c, code is one StackEdu shard of `bolmo_mix`, and Chinese and perturbed text each have a named source and seed. H's byte y maps to B's id y + 4, and P_H of a B special is 0."

## New findings, NOTES

| ID | § | finding | exact text |
|---|---|---|---|
| M1 | 8 | "with its notes and the editor's data folder" contradicts "at least one run per round keeps notes withheld, including in rounds 4 and 5" | Fixed by the block under X5 |
| M2 | 5.5 | "round's end rescores" is garbled. The first set of rounds has no last held-out value. A held-out value and a `check` read are not paired, so §5.4's rule cannot apply | Replace with: "It closes after 5 rounds. From the second set of rounds on it closes sooner when a challenger passes the last held-out pick by §5.4's pooled rule, with that pick rescored on each fresh `check`." and "At close, the last round's `check` rescores the top 3 per class at each cap." |
| M3 | 3.4 | §3.4 and §5.5 draw `dev` once per set of rounds, so a later set of rounds is 1,600 words, not 1,500. 8,000 words at 12% need 960 of length 4, against 915 [C] | Replace with: "Each set of rounds uses 1,600 words, since `dev` is redrawn. Four sets of rounds use 6,400 and fit at these shares. A fifth lacks 45 length-4 words and takes them from the stated extension." |
| M4 | 10 | v2.1 added tool class "structure", so 5 classes give 32 subsets, not 16 | Replace "16 subsets" with "2^c subsets, c = tool classes in the pick's lineage" |
| M5 | 2.3 | "S50 above 50% of values" cannot be read: the list of patch sizes stops at 10⁸, 6.8% of values | Replace with: "no patch size up to 10⁸ reaches half the gap: Δ does not compress in these bases yet, so lead with masked fit" |
| M6 | 8 | Stage B runs "around stage A's S50". A curve of accuracy against Δ kept may reach half at no patch size, and then no patch sizes are named | Add: "If no patch size of stage A reaches half, stage B runs at 3.16 × 10⁷ and 10⁸." |
| M7 | 3.6 | "Apart from the guard items" names no order. All four tasks hold over 2,100 items, so "or all" never applies | Replace with: "One permutation per task from seed 20261105, stratified by subtask. The first 300 are the round read, the first 2,000 the held-out read, the next 100 `guard_proxy`." Delete "or all" |
| M8 | 6, 9.2 | D_c targets are disjoint from the pool by assert, so `in_fit` is 0 for every `N` entry on fresh words. It can be 1 only through `gen_items`. A training loop in a `python` cell logs no data ids. "Public words" and "D_c's words" are unnamed. An assert on all D_c text may raise on word-task sentences | §6: "`in_fit`: 1 if the item's word is among the data ids of a `fit` call in the entry's lineage, 0 if not, `null` if a `python` cell in the lineage calls `backward` outside `fit`." §9.2: "`gen_items` takes `train_words`, `train_rand_words` and `dev` words, and refuses others." Replace "D_c's words" with "`train_words`" |
| M9 | 3.3, 7 | `generate` frees caches only at its start (`:1281-1282`). A later plain `forward` meets `assert pad_state is not None` at `:710` [code]. So `joint` after `decode`, or `fit` after its own `dev` read, stops loud | §3.3: "`decode` ends with `free_inference_cache()` on the local encoder and decoder." G-IDENT, add: "`joint` after `decode` in one process equals `joint` in a fresh process." |
| M10 | 7, 12 | Patch counts differ across θ, F and S, and pad bytes form patches, so "equal patch counts" has no single meaning. If `fit` falls to batch 1, its rate drops, and `f` as read may not price it | T10: "Fit batches are batch 1, or equal patch counts for θ, F and S at once, counted after padding." J0b: "Training bytes per second are measured through `fit`, with its padding and batch rule." |
| M11 | 3.3 | `fold` is "reproduction only", while §3.6 reads the retained battery by `fold` | Replace the use cell with: "reproduction and the retained battery" |
| M12 | 7 | G-IDENT, G-CUTE, G-DECODE, G-GRAD and G-APPLY name no job | Add: "J0a runs G-BODY. J0b runs G-IDENT, G-CUTE, G-DECODE, G-GRAD and G-APPLY. J0c runs G-SEAL. G-DRY runs locally before J0a." |
| M13 | 3.6, 10 | "Fresh 500 items" on every entry cannot hold. `_rand` has no word tasks and no split. `prompts.py` gives `"alphabet"` where published rows use `" alphabet "` | Add: "One fixed 500 each for round reads, and a second unread 500 each for the held-out job. EXECUTE uses split `eng`, 12 tasks evenly. `_rand` uses the 7 character tasks evenly, with few-shot blocks from `leukas/cute` rows." |
| M14 | 5.4, 1, 3.4 | SE = 100·√(d/2400) ignores the word sharing of §3.4 and assumes 2,400 items, so η and pooled z read too small. Raising `check` to 250 lowers SE by only 11%, and pre-registration 2 does not list it | §5.4: "SE = k·100·√(d/n), with n items in `check` and k the clustered over plain SE from round 1. Pooled z uses the same k." §1: pre-registration 2 is "S50, T, k, `check` size, η's first value and the KL line" |
| M15 | 16, 8 | The reserve holds 20 `check` reads (18 top-3 patches, S, F), 16 patches on `sealed`, and 8 on guards. That is 3.5 GPU-h × `f` at c = 0.04, and 6.3 at c = 0.08 [C], against 3 | Add: "The reserve is computed after J0b at measured rates. Any excess over 3 is written in round 3's `PLAN.md`, with what it cuts." |
| M16 | 16 | $14 is the 180-turn run. §9.3 allows 250, about $19 (verifier 7.15). 11 runs at 250 cost about $209, above the $200 ceiling and key 1's $189.40. This is the low end stated alone | Replace with: "An LLM run is about $14 at 180 turns and about $19 at 250." The user sets the ceiling knowing $209 |
| M17 | 8, 9.3 | An `N` continuation has no "last commit" and no `check` rule, so the two sides differ in selection reads | Add: "An `N` continuation commits by recipe. It reads its top 3 by `dev` through 3 `check` calls under the same rounding, and commits the leader." |
| M18 | 5.3, 5.2 | "These shares start at round 3" conflicts with §8: round 3 is 90% block. Doubling long shots names no source | Replace with: "These shares start at round 6. Rounds 1 to 5 follow §8 and `RESEARCH_methods.md`." §5.2: "doubles the long-shot share, taken from exploit" |
| M19 | 13.1 | Verifier items not carried: seeder must keep `*.py` (6.5). A 429 ends the run without `Retryable` (6.10). The loop builds its own request (6.11). Thinking text is empty by default. The scheduled stop counts from launch | Weights row: "keeps `*.py`". Opus row: "imports `Retryable` too, builds its own request, and sends `output_config.effort` and thinking `display: \"summarized\"`". Job form: "`--budget-min` includes weight sync, since the scheduled stop counts from launch" |
| M20 | 13.1, 9.3 | §9.1 says `g6e.2xlarge`, and the job form allows `g6e.4xlarge`: 16 vCPU, a higher rate, and 2 jobs fill the quota. 8 h wall is fixed while kernel seconds scale with `f` | "Editor and `N` continuation jobs use `--type g6e.2xlarge` alone." §9.3: replace "8 h wall" with "wall of 3 h + 7,200 × `f` s" |
| M21 | 3.2 | `idx` must sit in `patch.json`, which is about 1 GB of text at 10⁸ [C] | "`idx` may be an integer array in `patch.safetensors`. It does not count in N." Replace "the numbers, F32 only" with "values F32, indices integer" |
| M22 | 12 | T16's "validated" has no rule | "validated: agreement with `decode` at least 99.5% on `dev`, speedup at least 3×" |
| M23 | 10 | T can be small, and `broad` then says little. `generation` has no positive control | `broad`: "If T holds under 6 tasks, the headline says how many." `generation`: "F must pass" |
| M24 | 9.1 | No path is stated for `dev`, `probe`, `guard_proxy`, D_c and D_o | "These sit at `results/bytegraft/bank/season_<k>/`, hashed in `bank/manifest.json`. The loop copies them in before `bwrap` starts." |
| M25 | 15 | Y13 reads as a planned loss, unlike every other row where we want a yes | Replace with: "\| Y13 \| W1 in the first set of rounds \| yes \| 0.25 \|". The chance stays exact |
| M26 | 11.3 | "give their edge elsewhere" claims more than a flat read shows, in H-Net's favour. The mix also charges B's boundary bits at every w, which reads low for H (verifier 9.6) | Replace with: "no edge measured on these classes, by a mix that charges B's boundary bits at every w, so it reads low for H" |
| M27 | 3.2 | `repeat`, judged below | Text below |
| M28 | 10 | Level, judged below | Text below |

## Deliberate changes, judged

**`repeat` as an op: the choice works.** N = 2 is an honest count, and it keeps CH13 legal for round 5. Deferring it costs nothing. Four things are undefined. `apply` changes no tensor, so the hash reads S, and G-APPLY cannot see it. Dose and shuffled patch have no delta, so `specific` can never pass on a pure `repeat`. Carry divides by zero. A layer run twice shares one cache slot under `generate`, which only a smoke run can settle. "J0b's successor" names no job.

Replace the row's meaning cell with:

> run body layer i again after body layer j, tool class "structure". `apply` returns the weights plus a `layer_order` list, and the hash covers both. Accepted after job J5a `repeat`: `decode` and `joint` run with a separate cache slot for the second pass, and with that pass skipped they equal S by logits. In a patch with `repeat`, dose scales the numeric ops only, the shuffled patch draws (i, j) at random, and carry reads `n/a`.

**One-sided 0.025/2^k: the choice works.** It sums to 0.025 over any number of sets of rounds. The Holm steps of the first set of rounds are 0.00625 and 0.0125, z 2.50 and 2.24. At held-out SE 0.61 with k = 1.25 (assumed), D must exceed 1.9 points at the first step, against room of 5 to 15 points at gap 31 [C]. Two gaps remain. `lower(D)` names no level. And 10,000 draws leave 8 tail draws at the first step of the fourth set of rounds, and 2 at the sixth [C].

Add to §10 under the first paragraph:

> p is (1 + draws with D ≤ 0) / (draws + 1). `beats search` holds when p is at or under the level of its Holm step. Draws are 10,000 or 100 / level, whichever is larger.

**Others.** The `generation` row in place of a fifth retained row works. P0 as round 2's winner works, with X3's per-cap wording. The stop and mask merge does not: X7. `LLM adds` as written does not: X1.

## Mindset

No "not possible" phrasing was found. §2.3, §3.7, §5.2, §10 and §13.5 send every outcome to a next move. Three small items: Y13 (M25), one lesson that claims more than its read (M26), and one cost stated at its low end (M16). No control or threshold is shaded. C15 labels its toy model and its assumption.

## Readiness

**Not as v2.1. Yes as v2.2 after the edits above**, once the user approves substrate. These steps are not yet listed anywhere in the spec:

1. Apply X1 to X9 and the M rows, and mark v2.2. A diff read of the changed lines is enough.
2. Commit `studies/bytegraft/`, on the user's word. 0 files are tracked and no tag exists, so `bytegraft-r0` and pre-registration 1 would hold nothing. The sha256 of `RESEARCH_methods.md` also needs a committed file.
3. Send one substrate request with the §13.1 rows added here: `check` seed, `hnetroom` venv and pulls, seeder `*.py`, `Retryable`. Target date is 2026-11-08.
4. List the class `N` recipes before pre-registration 1: round 3's 2 methods, `default_replay`, and the scripted entries of rounds 4 and 5, with seeds and their share of X4's split. X1 and X4 depend on this list, even though the tag comes later.
5. Write what pre-registration 1 holds as a file list: each formula, each failing input, and the unfilled values. Add the new failing inputs to `bytegraft_dryrun`: `R` parent, lessons row with a `check` word, `grad_pass` tail, `joint` after `decode`.
6. Fill the live reads for pre-registration 1: D_o shard, TinyStories pin, ARC, MMLU and HellaSwag shas, `goombalab/hnet` pin, `hnetroom` sources.
7. Create empty `CLAIMS.md` and `REGISTRY.md`, and the generators for `BOARD.md` and `BOARD_editor.md`.

Already listed, and still needed from the user: substrate approvals (§13.1), spending ceiling for the first set of rounds with M16's $209 in view (§16), key 2's status (§13.2).
