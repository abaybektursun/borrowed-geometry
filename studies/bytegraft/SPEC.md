# BYTEGRAFT — program spec (DRAFT v2.5, not frozen)

**The goal.** Find the smallest weight patch that gives a language model a skill it lacks, written by an LLM surgeon working with every tool we have. First
skill: Bolmo's character understanding, CUTE, a published gap of 31 points between `Bolmo-1B-Stage1` and `Bolmo-1B`. Then carry that patch into a token decoder,
repeat on a second skill, and bring in H-Net's dynamic boundaries.

**How we get there.** A fixed scoreboard, open methods, and rounds. Any method may enter and any two may chain. Weight-space programming will most likely fall short
at first, and that is the plan: every round teaches us why, and the next round tests that answer. We try until it works.

No round has run. Season 1 is rounds 0 to 5: about 143 L40S GPU-h at rates measured on 2026-11-06, plus 20 to 32 hours of LLM thinking time on billed instances, 12 editor runs, 4 reader runs and 1 control run (§16). Round 1 has no editor; its reader runs read banked data only.

v2.5, 2026-11-07, applies `review_2026-11-07_lenses.md`: the agent enters at the first number, every `dev` read goes through a gated teacher-forced twin, and the clean-neuron route hypothesis is written down with the reads that can refute it (§2.4).

---

## 0. Mindset

This section governs every other one, and every editor prompt, note and report.

**The user's words, 2026-11-05.** "Learn from everything. Everything is a lesson!" "If it didn't work we figure out why and try until it works!" "do not just set up
yourself for not to lose, but play to actually win." "NEVER introduce 'not possible' attitude." "We just want high leverage and what will truly work the best."

| rule | what it means in practice |
|---|---|
| Everything is a lesson | Every entry ends with four lines: what we tried, what happened, what it taught us, what we try next |
| Figure out why | A shortfall gets a written diagnosis with evidence. The next round holds a run aimed at that diagnosis |
| Try until it works | No result ends the program. Spending checkpoints pause it for the user's decision, with the lessons and the next plan in hand |
| Results are scoped | Write "not yet, at this size and budget, with these methods". Never "not possible" |
| Play to win | Each round spends real budget on the best idea and on long shots. Every tool is open |
| Open-minded | Any method may enter. A family with no entry yet gets a turn. New ideas go on top of `IDEAS.md` |
| Curious about failure | A clear failure with a reason is worth more than an unexplained success. We enjoy finding out why |
| Exact numbers | Optimism lives in what we try next. Numbers stay exact, with intervals and nulls, because a lesson from a shaded number points the wrong way |
| Clean neurons | The working hypothesis is the essay's (Cammarata, "Neural Networks Are Already Clean", Goodfire, Oct 2026): a new skill is a route through existing neurons, built late, by retuning readers and writers. "A new computation doesn't necessarily need its own neuron." Patches are counted and chosen in neurons, and §2.4 states the predictions with their refuters |
| Bitter lesson | The essay's own line: "scaling ordinary investigation beats engineering a clever new decomposition." The user, 2026-11-07: "using LLM agents and engineering rather than math to gain practical advantage." So the agent reads the diff, proposes, edits and measures from the first number, and the harness, tools and data capture are the leverage. Decompositions stay on the list as tools it may call; none leads |

Instruments stay strict for the same reason. A broken scorer would teach us something false.

---

## 1. Status and provenance

| item | value |
|---|---|
| status | DRAFT v2.4. Benchmark and confirmation rules are pre-registered once frozen. Rounds are exploration, labelled so |
| freezes, none made | `bytegraft-freeze-1`: formulas, before any candidate reads `check`, with the sha256 of `RESEARCH_methods.md`. `bytegraft-freeze-2`, after round 1, filled mechanically: S50, T, k, `check` size, η's first value and the KL line. KL line: the smallest KL(S ‖ θ) on D_o among round 1 entries whose mean retained score falls more than 3 points below S. If none does, KL(S ‖ F) on D_o. `bytegraft-nonllm-<season>`: non-LLM recipes, before the season's first editor turn |
| worktree | `/Users/abaybektursun/projects/interp_research-bytegraft`, branch `research/bytegraft`, from `cd031af32` |
| parents | `FRAME.md`, `IDEAS.md`, `LIT_bytes.md`, `LIT_surgery.md`, `BRAINSTORM_design.md`, `BRAINSTORM_attack.md`, `RESEARCH_bolmo.md`, `RESEARCH_harness.md`, `RESEARCH_repair.md`, `RESEARCH_methods.md`, `review_2026-11-05_critic_v1.md`, `review_2026-11-05_verify_v1.md`, `review_2026-11-05_critic_v2.md`, `review_2026-11-05_verify_v2.md`, `review_2026-11-05_closure_v2_1.md`, `review_2026-11-05_common_sense.md`, `NOTES_core.md`, `NOTES_harness.md`, `ENGINEERING.md` |
| adopted by reference | `RESEARCH_methods.md` sections "Default coherence step", C, D, E and "First five rounds". Its outcome tables are this spec's routing rules. Where the two differ, this file wins, and §8 lists the differences |
| idea implemented | I9 and I10 at the top of `IDEAS.md` |

### 1.1 What changed from v1.0

v1.0 asked one question and stopped at its first negative. The user re-pointed it the same day.

| # | change | why |
|---|---|---|
| C1 | Target is the smallest patch that carries a skill, on CUTE at 1B | 31-point room against about 6.4, far cheaper reads, and it tests the open problem of adding an ability |
| C2 | The study is a program: fixed scoreboard, open methods, rounds, seasons | The user's direction. First attempts are expected to fall short |
| C3 | Stop labels are gone. Every outcome routes to a next move | Critic C9, and the user |
| C4 | Patch size has one unit, and a patch applies to the recipient alone | Critic T1 |
| C5 | The cap comes from the non-LLM curve, at S50 | Critic T2: every method has room both ways |
| C6 | `decode` is the scorer on `dev`, `check` and `sealed`. `fold` is for reproduction only | Critic C5 |
| C7 | `check` is drawn fresh each round. One sealed set per season | K12, 2610.09239 |
| C8 | The first editor has full power, with GPU code and autograd. Access ablations come after something works | Play to win. It also makes the harness far simpler. OPEN against HIDDEN moves to §11 |
| C9 | Masked fit and other coherence steps join the board, and a chain is an entry | I10 |
| C10 | IFEval moves to its own addendum after rung 1 | Critic T7 |
| C11 | Math, J and the 7B decode budget leave the primary | They were v1.0's target |
| C12 | Data contract, §6 | The user: "must capture all the experiment data so we can analyze deep" |
| C13 | v2.1: non-LLM recipes freeze before each season's editors; classes N, L, R come from lineage | LLM ideas must not feed the other side (critic B3) |
| C14 | v2.1: lessons are tested predictions, in `lessons.jsonl` | A lesson that is never scored does not compound (critic B13) |
| C15 | v2.1: 6 editors run in sequence on a read-only bank and archive, after 4 parallel runs | The bank helps the side that can read and reason. Toy model only, 5.68 against 3.35 points at 5 runs; the assumption that gain does not depend on start point is unverified |
| C17 | v2.3: look first. L1 to L6 and an LLM scout come before freeze 1. No new rule enters until the first number is in hand, and after that each new rule names the observation that required it | After 5 reviews, one hour of coding found 20 more spec problems. Contact finds what reading does not |
| C18 | v2.3: W0 added below W1. Scores split by token count | 882 of 888 published test words are one token, against 104 of about 26,000 fresh words |
| C16 | v2.1: forced per-byte parse and a CUTE-only donor F′ join round 1 | The cheapest open reads in the program (critic P1, P2) |
| C19 | v2.5: reader runs after stage A, stage B, round 3 and round 4; editors start from the first P0, in parallel with round 2 | The bitter lesson: the agent does the investigation from the first number (`review_2026-11-07_lenses.md` F1) |
| C20 | v2.5: `decode_tf`, the teacher-forced twin, scores `dev` once G-TWIN passes; `check` and `sealed` stay on `decode` | `decode` at 0.23 s per item made every editor read 4 times slower than planned (F2) |
| C21 | v2.5: §2.4 route hypothesis; layer map, slice Keep and F's body into O join stage A | The clean-neuron lens, with reads that can refute it (F3, F4, F5, F9) |
| C22 | v2.5: neuron map in the bank mount, `top_contexts` helper, goal text v2 | The surgeon can read what a neuron does (F6, F11) |
| C23 | v2.5: the scout is R1, a planted defect with a known answer | An instrument shows what it outputs when the answer is known (F7) |
| C24 | v2.5: interim W0 read on `sealed_w0` at the close of round 3 | The first confirmed number lands two rounds earlier (F8) |
| C25 | v2.5: the lease replaces every fixed limit; allotments stay | The user's rule of 2026-11-06, HANDOFF step 1, with the network correction (F10) |

### 1.2 Already-done audit

Bolmo, H-Net and CUTE have no prior measurement in this repo. `allenai/OLMo-2-0425-1B` appears in five jobs: `darwin_w0_ext`, `mercator_ontogeny`, `mercator_m2`, `mercator_w0_roster`, `copernicus_b6`, each read at its docstring. They study when weight subspaces form across checkpoints. None scores a skill, a patch or CUTE. Their journals sit under `studies/lineage/` and were not read, under the repo's rule. One useful fact from `studies/next/00_ASSETS.md`: O has 195 public stage-1 checkpoints.

---

## 2. Goal and win ladder

**First look, 2026-11-06, exploratory, 60 published items per task (`results/look_1/`, `JOURNAL.md`).** The instruments reproduce published scores: `ffold` S 26.1, F 57.9 against 26.2, 57.2. The gain is mostly a text-editing skill. By `decode`, word tasks read S 18.7, F 77.7, O 18.3, and character tasks read S 29.3, F 38.8, O 26.0. S and O copy the sentence, and F performs the edit. It is a procedure: F spells words just outside its training list as well as words just inside, 68.0 and 68.0. Word edits need no bytes, and S's body equals O's by hash, so W2 looks far more reachable than this spec first assumed.

### 2.1 Win ladder

| step | win | how it is read |
|---|---|---|
| W0 | The smallest patch known to add this skill, by any method, on sealed items, with the `SKILL` stamp, and with retained scores beside the dense fit F′ | §10, same shortlist, no extra compute |
| W1 | An LLM patch beats the best non-LLM patch at the same size, on sealed items | §10 |
| W2 | That patch carries the skill into a token decoder | §11.1 |
| W3 | The method works on a second skill, IFEval | §11.2 |
| W4 | H-Net's dynamic boundaries enter through the same route | §11.3 |

Along the way every step of the frontier is a result: the smallest patch known for this skill, what coherence adds, and where the skill lives. A headline says "skill" only with the `SKILL` stamp of §10.

### 2.2 What is new, and what is known

Searches found no patch of this kind for a text-editing or character skill, no benchmark for the smallest edit that adds a skill, and no LLM edit with weight access that moves a skill between models. Finding none in searches is not proof. These are the closest works.

| work | what it shows | what we take from it |
|---|---|---|
| ReasonMaxxer 2605.06241 | 688K fitted values, 0.04% of Qwen2.5-1.5B, pass@1 0.233 to 0.482, donor 0.492 | A small fitted patch can carry an RL math skill. Recipe for KL with anchor |
| LoTA 2406.16797, LT-SFT 2110.07560, SpIEL 2401.16405 | sparse training at high sparsity | reset and retrain on a mask |
| Diff Pruning 2012.07463, Guo et al. | learned gates 79.4, 80.6 against 75.5 for magnitude at 0.5%, on GLUE | gates pick support |
| DARE 2311.03099, TSV 2412.00081, mergekit LoRA extraction | a delta holds much redundancy | scripted selection is strong, so it is the bar |
| LaMDAgent, Self-Developing, AgentPatch | LLMs choose merges with no weight access | near neighbours on the LLM side |
| Weight-Space Programming, Exp 8, HomoHabilis Exp 9 | LLM edits on one model. Exp 9 wrote 27 of 30 facts, one run, ridge-fitted. Follow-ups by 2026-11-07: the Qwen MATH-500 gain is mostly a loop fix, which our E2 measured (`LIT_surgery.md` §8) | what LLMs do well: diagnose, design, check themselves. Edits work on one localized failure; adding a skill is open, and W0 and W1 test it |
| Bolmo §5.2 | full Task Arithmetic lifts IFEval 31.1 to 67.4 with no training | a skill can pass through weights across an interface |

### 2.3 Working routes

Each route names what it predicts and the read that moves us to another route. None of these reads ends anything.

| route | predicts | read that redirects us |
|---|---|---|
| R-SMALL | a patch far under 1% of the model carries much of the skill | no rung up to 10⁸ reaches half the gap: Δ does not compress in these bases yet, so lead with masked fit |
| R-LLM | LLM reasoning finds supports search misses | editors match scripted continuation: move the LLM to diagnosis and pruning |
| R-COHERE | surgery plus gradient beats either alone | all coherence arms equal none: support is the limit, so move budget to selection |
| R-DONOR | Δ helps as a prior | masked fit with no Δ wins everywhere: the board's "adds" column leads |
| R-BODY | the skill lives in the body, so it can travel | swap map puts it in local parts: open a track for local edits, and redesign the carry |
| R-RATE | the body lacks letter access, and a finer parse gives it | forced per-byte parse leaves S flat: the parse is not the limit, so read the decoder |
| R-PROCEDURE | the patch teaches a procedure, not listed words | published words move, fresh words do not: run a rote track and a procedure track |
| R-ARTIFACT | a gain is real | it fades under replay, null or held-out reads: fix the instrument, keep the lesson |
| R-ROUTE | the skill is a route through existing neurons, late in the body, readers and writers retuned (§2.4) | random neurons match top-‖Δ(n)‖ at every rung, or the layer map is flat: the change is diffuse here, so lead with masked fit and read the slices on its support |

### 2.4 Working hypothesis: the skill is a neuron route

Taken from the essay (§0) and from `studies/already-clean/THEORIES.md` Theory A, and written here so it can lose. Stage 2 did not grow new neurons for the editing procedure. It retuned the readers (gate rows of later layers) and writers (down columns) of neurons S already has, late in the body, whose jobs sit near the skill: quoted strings, instruction words, letters, copying. One neuron is 3H = 6,144 numbers, so rung 10⁵ is 16 neurons, 10⁶ is 163 and 10⁷ is 1,628, 1.2% of 131,072.

| id | prediction | read | refuted by |
|---|---|---|---|
| H1 | neuron copy from F by top ‖Δ(n)‖ reaches half the gap by 10⁷ and beats random neurons at every rung | Keep curve, §8 stage A item 7 | random neurons match within 2 paired SE at every rung |
| H2 | the last k body layers from F reach half the gap at k ≤ 6 of 16 | layer map, stage A item 9 | k must reach 12 or more, or single layers and last-k are both flat |
| H3 | at S50, gate rows alone or down columns alone carry at least 60% of the whole-neuron gain at a third of N | slice Keep, stage A item 10 | no slice reaches 60% |
| H4 | the top 50 carrying neurons have jobs on S adjacent to the skill | reader run R-A on the neuron map, §9.2 | the reader names unrelated jobs for most of the top 50, against the same count of random neurons |

A refuted row is a lesson, not a stop: it moves the lead to masked fit on a learned support and reads the slices there. Every row is exploratory until a sealed read.

---

## 3. The fixed scoreboard

The benchmark stays fixed inside a season. Methods change freely.

### 3.1 Objects and pins

| key | repo | revision |
|---|---|---|
| S, recipient | `allenai/Bolmo-1B-Stage1` | `c5ac3c1b61f925518a1e5dbb4ea4ee67f38f1050` |
| F, donor | `allenai/Bolmo-1B` | `452690a8cfab1dd1ec27b74f2667632f17a21b46` |
| O, token decoder | `allenai/OLMo-2-0425-1B` | `a1847dff35000b4271fa70afc5db10fd29fedbdf` |
| tokenizer | `allenai/dolma2-tokenizer` | `5292e5d6c0f40b67cc765fe41bec991cf4345b5c` |
| eval | `bminixhofer/olmes` | `b501f11170b8dff82ce96761be05d16fdf87b993` |
| CUTE | `leukas/cute` `34e3d23`; generators `Leukas/CUTE` `4238eaa301abb698d8850f42297564362d4e9032` | |
| EXECUTE | `benjamin/execute` | `8b1170d` |
| Lambada | `EleutherAI/lambada_openai` | `900124b` |
| training text | `allenai/bolmo_mix` | `5ce37de09e1e755396e720eec16a8c7d3820e2ad` |
| word list | dwyl `words_alpha.txt` | `20f5cc9b3f0ccc8ce45d814c532b7c2031bba31c` |
| sentences | `roneneldan/TinyStories`, `train` split | pinned at freeze 1 |
| baselines | `BrickleRex/dghard` `a90ba14` | |
| H-Net models | `cartesia-ai/hnet_2stage_XL`, `_chinese`, `_code` | `c56e23e0`, `01db28db`, `3787f873` |
| 7B recipient, `hnetroom` only | `allenai/Bolmo-7B-Stage1` | `36da4529` |
| H-Net code | `goombalab/hnet` | pinned at freeze 1 |
| core code | `allenai/bolmo-core` | `2d8178b` |

ARC, MMLU and HellaSwag dataset shas are written to `bank/manifest.json` at freeze 1.

Environment: Python 3.12 on the AMI, transformers 4.57.3, torch 2.8.x, xlstm 2.0.5, `mlstm_kernels` 2.0.2, numpy below 2, datasets 3.x, lm_eval 0.4.3. Valid by metadata only until J0b runs it. F32, `sdpa`, batch 1 for all reads, since batch composition changes Bolmo's logits (`RESEARCH_bolmo.md` Q5). 1B body: 176 tensors, 16 layers, H 2048, I 8192, 131,072 neurons. macOS treats `S/` and `s/` as one folder, so local paths use `stage1_1b`, `final_1b`, `token_1b`.

### 3.2 The patch

A patch is two files: `patch.json`, an ordered list of ops holding names and integers only, and `patch.safetensors`, with values F32 and indices integer. `idx` may be an integer array in `patch.safetensors`, and it does not count in N. It applies to S alone, with no donor present.

| op | meaning | stored numbers N |
|---|---|---|
| `sparse(tensor, idx, values)` | set these entries; `len(values) == len(idx)` | k |
| `lowrank(tensor, U, V)` | add U Vᵀ | (m + n)·r |
| `repeat(i, j)` | run body layer i again after body layer j, tool class "structure". `apply` returns the weights plus a `layer_order` list, and the hash covers both. Accepted after job J5a `repeat`: `decode` and `joint` run with a separate cache slot for the second pass, and with that pass skipped they equal S by logits. In a patch with `repeat`, dose scales the numeric ops only, the twin draws (i, j) at random, and carry reads `n/a` | 2 |

Each op names its own arrays, and each key is used once. N is the sum over ops. `tensor` must be one of S's 263 keys. Gains and scalars are `sparse`. One whole neuron is 3H = 6,144 values. **Primary size unit: N, F32 stored numbers.** Reported beside it: changed entries after the cast, neurons touched, Frobenius norm, tensors touched, and bits with indices at LoTA's 40 bits per value.

`apply(S, patch)` is one named function, on CPU with 1 thread, and hashes after the cast. Replay is `apply`, so `lowrank` products are stable across instance types.

Registered failing inputs for the validator, each must be refused or read as stated: one value over cap; `0.01·Δ` counts as all entries; any op naming a donor; a key shared by two ops; numbers inside `patch.json`; `values` of length 1 with long `idx`; F64 arrays; a tensor outside the 263 keys. `apply(S, empty)` equals S by hash.

### 3.3 The score

```
C(p) = mean over the 12 CUTE tasks of percent correct by decode
gap  = C(F) − C(S)
G(p) = C(p) − C(S)
```

Tasks: the 7 character tasks and 5 word tasks. `orth` and `sem` are dropped, since they are not rule-computed. Published few-shot blocks and formats are kept (`RESEARCH_bolmo.md` Q3). The prompt is BOS plus context, as in OLMES.

| scorer | definition | use |
|---|---|---|
| `decode(item)` | `generate` with `do_sample=False`, `max_new_tokens = L + 8`, L = gold length in bytes, and a `StoppingCriteria` on the id list. It stops when `len − 2 ≥ L`, or when the last id is below 4. The stop runs at the end of each loop, on folded ids, so classes 0, 2, 3 and their boundary forms end the item before the next forward. The asserts at `modeling_bolmo.py:1349` and `tokenization_bolmo.py:235` are not reached. `decode` ends with `free_inference_cache()` on the local encoder and decoder. Correct if L bytes are generated and equal gold. Fewer than L is incorrect. Each item banks `stop` in {`L`, `eos`, `special:<id>`} | `dev`, `check`, `sealed` |
| `decode_strict(item)` | the same at L + 1, or L + 2 on the 10 spaced tasks, which close with ` "`, requiring the closing quote. Copying the word scores 18.6% on published `del_char`, and this read shows that route | banked beside `decode` |
| `decode_tf(item)` | teacher forced: one forward on context plus gold through the model's own parse, correct when the folded argmax equals gold at every answer position and no stop class wins earlier. Scores `dev` once G-TWIN (§7) passes; the twin's own score prints beside `decode` on every `check` entry | `dev`, editor reads, stage A screens |
| `token_decode(item)` | same event on O through HF generate, comparing the first L bytes through the token-to-bytes map, not `tokenizer.decode` | O, W2 |
| `fold(item)` | OLMES path, published metric. Reads one bit of its target | reproduction and the retained battery |
| `ffold(item, mask)` | our own folded read on `forward(boundary_mask=mask)`. The OLMES path takes no mask, and `generate` ignores `boundary_mask` | oracle and forced-parse reads |
| `joint(text)` | L = −Σ log2 softmax(logits[t])[x_{t+1} + 260·z_{t+1}], all 520 classes, no fold. x is the model id, byte + 4 | bits per byte, data contract |

`decode` is a different event from `fold`: free-running and causal against teacher-forced with one bit of its target. Round 1 reads both on the same items.

### 3.4 Item sets

Fresh sets follow `RESEARCH_bolmo.md` Q4 recipe steps 1 to 8, with `sorted(set(word))` and a seed held outside the kernel.

- **Words.** Pool 26,698 after recipe step 1, lengths 4 to 14: 26,035, of which 25,801 can serve `swap_char`, which needs two letters that occur once. The 7 character tasks share one word list per set, and the 5 word tasks share one sentence list per set.
- **Histogram.** Length-4 share is frozen at 12%, with other test shares scaled up, since length 4 has 898 usable words. Mean length moves from about 6.0 to 6.4. References are rescored on the same items, so pairs stay fair. Lengths under 4 are excluded.
- **Word tasks.** Fresh sentences from TinyStories `train`, same filters, excluding the 133,409 training and 1,000 test sentences. Inserted words stay in CUTE's top-1,000 list, as the generator does.
- **Builder.** It asserts supply per length per set. A request over supply raises. That is its failing input.

| set | words and sentences | items | access | drawn |
|---|---|---|---|---|
| `dev` | 100 each | 1,200 | content visible | once per season |
| `check` | 200 each | 2,400 | rounded totals only, 3 calls per LLM run. A prepared file per round, read by the scorer through `--check-s3`, so no seed that could derive `sealed` reaches an editor instance | fresh every round |
| `sealed` | 500 each | 6,000 | none, read once | fresh every season, separate bucket |
| `sealed_w0` | 250 each | 3,000 | none, read once after round 3, W0 only (§10) | fresh every season, separate bucket |
| `probe` | 6 items per task plus 24 ordinary passages, 96 in all | 96 | content visible | once, never changed |
| published | | 14,000 | reproduction and rote reads | fixed |

Each season uses 1,850 words, since `dev` is redrawn and `sealed_w0` is added. Four seasons use 7,400 and fit at these shares, with length 4 at 888 of its 898 usable words. A fifth takes its length-4 and length-5 words from the stated extension. When the pool runs low, a (word, task) pair can stay fresh on `check`, since editors never see `check` items. The stated extension is 273,801 dictionary words outside the unigram list.

**Token count.** 882 of the 888 published test words of length 4 to 14 are one Dolma2 token. Only 104 of about 26,000 fresh words are, at about 2.45 tokens per word. Every character score prints split by token count, with the character mean, the word mean, and C with both Yes/No tasks adjusted, since Yes/No at chance gives 8.3 points of C.

Bootstraps resample words and sentences, with all of a word's tasks together. Round 1 measures the SE this costs. If it exceeds 25%, `check` rises to 250.

### 3.5 Reference columns

| reference | what it is | when read |
|---|---|---|
| S, F, current best, top 3 challengers | rescored on every `check` | every round |
| `scalar` | the top 20 entries of `lm_head` and `model.norm` by gradient on `dev`, 3 doses per sign, best on `dev`, N = 1 | round 1 |
| `row` | for `Y`, `N`, space and `"`, the class row and its boundary form in `lm_head`, about 4,096 values each, fit by `fit` defaults on that support. There is no bias term, so this is the format route's cheapest form | round 1 |
| gains-only | best fit of RMSNorm gains at equal or smaller N (K17) | round 1, then each cap |
| random mask | same N, random support, then the same fit | top 5 per family |
| shuffled twin | the realized delta shuffled within each tensor, same support, same norm. For `lowrank`, U and V entries shuffled within each column | top 5 per family |
| dose | θ(α) = S + α(apply(S, p) − S), cast last, α in {0, 0.25, 0.5, 0.75, 1}. α = 0 equals S by hash | top 5 per family, on `dev` |

### 3.6 Guards and held-out reads

Never selected on. Read on entries that reach `check`.

| read | detail | what it tells us |
|---|---|---|
| retained battery | `arc:rc::olmes:full`, `mmlu:rc::olmes`, `hellaswag:rc::olmes:full`, `lambada`, by `fold`. One permutation per task from seed 20261105, stratified by subtask. The first 300 are the round read, the first 2,000 the sealed read, the next 100 `guard_proxy` | did the patch cost other skills, against S |
| Lambada by `decode` | same items | free generation, which `fold` does not read |
| parse agreement | predictor against head parse on ordinary text | a head patch can move the parse with `fold` unchanged |
| EXECUTE English | split `eng`, 12 tasks evenly, by `decode`. One fixed 500 for round reads, a second unread 500 for the sealed job. This is a second few-shot set on the same format, and part of its words are CUTE or training words | does the gain hold on a second set |
| `_rand` strata | fresh consonant strings of length ≥ 5, under 1% covered by training, on the 7 character tasks evenly, with few-shot blocks from `leukas/cute` rows. One fixed 500 for round reads, a second unread 500 for the sealed job | letter skill on strings outside any word list |
| published CUTE by `decode` | S, F, picks, same 12 tasks | rote or procedure |
| coherence meters | variance ratio per layer, realized against intended change, KL to S on ordinary text, off-language signature | is the merge holding together |

Editors see `guard_proxy` only. Guards stay held out.

### 3.7 Size ladder and the cap

Rungs: N in {1, 3.16} × 10^k, from 10³ to 10⁸. **S50** is the smallest rung where the best class `N` entry reaches G ≥ 0.5·gap on `check`. The ratio is G/gap at that rung. **P0** is that entry: largest G on `check`, then smallest N, then entry id. After round 2, each cap has its own P0: that round's winner at that cap.

| read | route |
|---|---|
| ratio at most 0.75 | S50 is the cap |
| ratio above 0.75 | step down one rung, so there is room above P0 |
| S50 at 10³ | extend to 316 and 100 once |
| no rung reaches half | cap at 10⁸ and lead with fit-based entries, reporting the best fraction reached |
| a selector has no legal patch at a rung | skip it, and report. Singular components rank by σ² per stored number |

W1 reads two caps: S50 and S50/10. At each season open, S50 is recomputed from class `N` entries only and frozen.

---

## 4. Methods, chains and the board

### 4.1 Method contract

```
method(model_state, cap, budget, split_access) -> patch, record
```

A method can be an LLM editor, a script, a gradient fit, or a chain. A chain feeds each output to the next step: for example `llm_pick > masked_fit > llm_prune > gain_repair`. Every step goes through one meter and writes one record.

### 4.2 Classes

Computed from `board.jsonl` and `parents`. An entry with a missing parent is refused.

| class | rule | side |
|---|---|---|
| `N` | no LLM step, no ancestor with one, and a recipe frozen at `bytegraft-nonllm-<season>`. Script-chosen hyperparameters are allowed | W1's non-LLM side |
| `L` | any LLM-written or LLM-selected step, or any such ancestor | W1's LLM side |
| `R` | a script with no LLM step and no LLM ancestor, written after reading an LLM record | its own column, stamp `R-BAR` when D also holds against it |

Each script entry stores its recipe's git blob hash. A script whose hash is in the tag and whose ancestors are all class `N` reads `N`. Any other script with no LLM ancestor reads `R`. Rounds 1 and 2 run before the tag, and their recipes enter its tree. Failing inputs: ddmin on an `L` patch reads `L`; a replay from an editor's record reads `R`; a frozen recipe with an `R` parent reads `R`.

### 4.3 The board

`BOARD.md` is generated from `board.jsonl`, one row per entry, and is never edited by hand.

| field | content |
|---|---|
| id, round, parents, class | lineage |
| chain, tools, family | steps, tool classes (LLM-written, LLM-selected, closed-form, gradient, structure) and family: tool-class set plus support selector |
| N, changed entries, norm | size |
| G on `dev`, G on `check`, `dev` to `check` drop | score |
| per-task gains, retained, Lambada `decode`, EXECUTE, `_rand`, parse, meters | guards |
| carry | cos²(P, Δ restricted to P's support). For `lowrank`, computed on the expanded matrix. "carries" needs carry above 0.5 and above a within-tensor shuffled-Δ null, else "adds". `mask ⊙ Δ` reads 1, and a fit with no Δ on a random mask reads at the null |
| GPU-s, tokens, dollars | compute |
| tried, happened | generated from data |

### 4.4 The archive

Keep every patch. One slot per family on the frontier, so a strong family does not push out a different one. Track size against score as a frontier. Parents for the next round are drawn from it.

---

## 5. The iteration loop

### 5.1 One round

| step | what happens | output |
|---|---|---|
| Plan | Read the board, lessons and the top of `IDEAS.md`. List entries, each with a prediction. Name a test entry for the leading lesson | `rounds/Rk/PLAN.md` |
| Run | Fresh `check`. Offline gate, then a smoke job | `events.jsonl`, samples |
| Read | Board updated. References rescored. Looks counted. Old lesson rows get `status` | `BOARD.md` |
| Diagnose | Each shortfall group gets a lesson row with evidence and a predicted effect | `lessons.jsonl` |
| Next | Lessons become entries. New ideas go on top of `IDEAS.md` | next `PLAN.md` |

### 5.2 Lessons are tested predictions

`lessons.jsonl` has one row per question.

```
{id, round, entries[], cause_tag, evidence[{file, key}], claim,
 predicted_effect{metric, value, interval}, test_entry, status}
```

A shortfall is an entry whose `PLAN.md` prediction missed. A shortfall group is the shortfalls of one family. A script validates at each round boundary: every evidence pointer resolves to a banked artifact; every shortfall group has a row; `PLAN.md` names a `test_entry` for the leading row, which is the row with the largest predicted effect per GPU-s; after the next read, `status` becomes `landed` or `missed`, computed from `metric` and `interval`. A missed prediction is a good day: it means the model of the problem just improved.

Lesson hit rate is reported each round. A round where no prediction missed and no new cause tag appeared shows the plan was too narrow, so the next round doubles the long-shot share, taken from exploit.

Cause tags, with the evidence each uses:

| cause | evidence |
|---|---|
| size too small | same chain at ×3 N |
| support wrong | off-support gradient norm at the final patch |
| values wrong | on-support gradient norm at the end of the fit |
| junction broken | per-layer ‖h_patch − h_S‖ on `probe`, meters |
| skill lives elsewhere | swap map, gradient share by part, `neurons.npz` |
| learned format | per-task gains, first-error position, `_rand`, `decode_strict` |
| learned listed words | word rank, `in_fit` flag, published stratum |
| retention cost | retained battery, KL to S |
| instrument | three-number readouts, `dev` to `check` drop |
| budget too short | `dev` at each commit against cumulative GPU-s |
| wasted reads | `cells.parquet` |

New tags are welcome.

### 5.3 Budget split

| share | use |
|---|---|
| 40% | exploit: best entry, new fit, tighter size |
| 30% | combine: unions, gates over unions, chains across families |
| 20% | long shots: an unused family or operation |
| 10% | measure: fresh set, parents, nulls, replay |

These shares start at round 6. Rounds 1 to 5 follow §8 and `RESEARCH_methods.md`. Each season compares yield per share and revises them. Before each round the remaining cost is projected, and what would be cut is written first.

### 5.4 Keeping the scoreboard honest over many rounds

1. Fresh `check` each round.
2. **Promotion.** The selection-round read does not count. The top 3 challengers are rescored on each new `check`. Disjoint fresh sets pool, and a challenger becomes the new best at pooled z ≥ 2.6.
3. **Numbers shown to editors** use the Ladder rule, with η = 2 × SE and SE = k·100·√(d/n), where d is the discordance between current best and top challenger, n the items in `check`, and k the clustered over plain SE from round 1. This is frozen as a method and recomputed each round. Pooled z uses the same k. Per-task totals are rounded to 5 points.
4. Item-level `check` results stay out of notes and out of the bank mount.
5. Log N, the number of candidates read, per round. Print E[max] × SE beside each new best.
6. Report start and current patch on items no selection touched.
7. Only sealed numbers are quotable as confirmed. Everything else is labelled exploratory.

### 5.5 Seasons and checkpoints

A season has one cap ladder, one `dev` and one sealed set. It closes after 5 rounds. From season 2 on it closes sooner when a challenger passes the last sealed pick by §5.4's pooled rule, with that pick rescored on each fresh `check`.

At close, the last round's `check` rescores the top 3 per class at each cap. The shortlist is the best `L`, the best `N`, the best `R` and `default_replay` at each cap. `sealed` is read once. `SEASON_k.md` holds results, lessons and the next plan. Spending ceilings are set per season by the user (§16). Reaching one pauses the program at a round boundary with that report in hand, and with the sealed read's reserve already set aside.

---

## 6. Data contract

"must capture all the experiment data so we can analyze deep." Every entry banks enough to diagnose it later without rerunning the method. Patches are all banked, so any deeper read costs one cheap replay job. Nothing is deleted: the bucket denies deleting versions.

| level | saved | form | size |
|---|---|---|---|
| every entry | patch, chain, parents, class, seeds, config, prompt hash, `env.json`, meters | `entry.json`, `patch.*` | KB to GB by N |
| every generated item | item id, word rank, `in_fit` (1 if the item's word is among the data ids of a `fit` call in the entry's lineage, 0 if not, null if a `python` cell in the lineage calls `backward` outside `fit`), prompt bytes, parse boundaries, generated bytes, `stop`, per-byte probability and rank of gold, first-error position, gold, correct | `items.parquet` | about 1 KB per item |
| every `fold` item | item id, choice scores, chosen, gold, correct | `items_fold.parquet` | small |
| every LLM run | every turn: prompt, response, thinking when returned, tool call, code cell, output, forecast, reason, notes at each handoff, usage | `turns/`, `calls.jsonl` | about 100 MB per run |
| every LLM cell | cell, GPU-s, CPU and GPU utilization, kind, hypothesis id, outcome | `cells.parquet` | small |
| every gradient step group | loss per term, gradient norm per tensor, update norm, mask, data ids, LR, realized change | `fit.parquet` | MB |
| every entry, tensor level | per-tensor change, carry, rank sketch, on-support and off-support gradient norm | `tensors.parquet` | MB |
| every entry, layer level | per-layer ‖h_patch − h_S‖ on `probe`, gradient share by part | `layers.parquet` | KB |
| every entry, neuron level | on `probe`, per neuron per 13 groups (12 tasks plus ordinary text), mean and mean absolute activation, body neurons plus encoder and decoder layers | `neurons.npz` | about 14 MB at 1B, body only |
| any entry, on demand | next-byte distributions on `dev`, hidden states on 8 `probe` items at all layers, both parses on `probe`, by replay at about 0.01 GPU-h | `deep/` | about 160 MB |

Banks are at `s3://pg-lineage-769063704696/results/bytegraft/<round>/<entry>/<attempt>/out/`. Each entry saves inside its loop, so a killed job keeps its data. `analysis/` holds a loader that joins all entries by id, so any two entries can be compared neuron by neuron.

Every readout carries three numbers or is CANCELLED and rerun: fit on both sides (S and F on the same items), a positive control that fired, and an identity value.

Estimated storage: about 2.2 GB per round, 22 GB for ten rounds, about $0.50 per month, before large patches.

---

## 7. Round 0: instruments

These gates protect every lesson, so they are the one place we hold position until they pass. A gate that has not passed means: fix the instrument, rerun, write what we learned. A fix may change code, environment or settings, and never items or lines. The named failing input must fail.

J0a runs G-BODY. J0b runs G-IDENT, G-CUTE, G-DECODE, G-GRAD and G-APPLY. J0c runs G-SEAL, whose bucket half is read once a candidate exists to seal. G-DRY runs locally before J0a. The look job runs G-TWIN (v2.5).

**J0a `ids`, `--type r7i.xlarge`, about 0.25 instance-h.** S body against O, 176 tensors, both F32, plain hash. Per-tensor Δ = F − S: norm, cosine with −S, rank sketch, weight-decay fit c in Δ = −cS + rest, per-neuron ‖Δ(n)‖. Low 16 bits of F's values, to name its master dtype.

**J0b `env`, GPU, about 1 GPU-h.** Enter the baked venv (`bytegraft_venv.ensure`). Load S, F, O. Measure `decode` and `forward` bytes per second on L40S, and training bytes per second through `fit`, with its padding and batch rule. These set `f`. Measure `decode` throughput with 1, 2 and 4 batch-1 processes. Run the O reads with and without BOS, and record the choice.

**J0c `sandbox`, GPU, about 0.5 GPU-h.** Everything §9.1 relies on.

| gate | rule | failing input |
|---|---|---|
| G-BODY | S's body equals O's, by hash. Label `BODY=O`, or `BODY=NEAR` with the tensor list. Under `BODY=NEAR`, W2's carry adds a read of the difference | swap two layers: must not match |
| G-IDENT | logits on 64 fixed inputs equal bitwise across two processes. If only `decode` outputs match, stamp `FLOAT-DRIFT` and continue, and replay equality means at least 99.9% of `dev` items. `joint` after `decode` in one process equals `joint` in a fresh process. 50 items in two orders give equal outputs | one flipped value must fail |
| G-CUTE | `fold` through OLMES on the published 14,000 within 3 SE of F's 57.2 and of S's 26.2. O's 23.6 is reported. On a miss, run the OLMES command at batch 32. If that reproduces, the gate passes and the batch gap is banked | gold shuffled on 3,000 published items must score under 10; Yes/No keeps about 8.3 |
| G-DECODE | on 300 items, `decode` returns L bytes or a recorded stop; `token_decode` the same; sample check passes | head patches forcing class 3 and class 1 score wrong with no raise; a program that echoes the prompt scores 0 |
| G-GRAD | At the last position before padding, gradients flow through the mLSTM to body and decoder masks. In `eval()` the last S mod 16 positions run a forward-only Triton step with no autograd, and `train()` asserts S % 64 == 0. So every gradient read pads to a multiple of 64 in `train()`, through one helper, `grad_pass`. `fit`, `rank_delta`, `gains`, `scalar`, the gradient-Δ selector and the on-support and off-support reads use it. The kernel help text says an unpadded `backward()` in `eval()` returns a partial gradient at the tail. 20 steps lower CE on a tiny set. Scores from `train()` and `eval()` kernels agree within 2 paired SE on 300 items. At one answer byte, a finite difference on one mLSTM weight agrees with autograd within 10%. Realized changed entries equal the mask | a zero-size mask changes nothing; a tail position in `eval()` reads zero gradient through the mLSTM |
| G-APPLY | `apply` then replay in a fresh process gives equal hashes at 1 and 8 threads, and equal `dev` results | one changed value must fail |
| G-TWIN | `decode_tf` agrees with `decode` on at least 99.5% of `dev` items for S, F, two swap states and α = 0.5, both directions of disagreement counted, 5 disagreeing items banked with both outputs; speedup at least 3×. Else CANCELLED, and `decode` scores `dev`. The same job reads `decode` throughput with 1, 2 and 4 batch-1 processes | a twin that reads the gold byte's own logit, not the argmax, must disagree on items where `decode` stops early; one flipped answer byte must read incorrect on both |
| G-SEAL | J0c: default role refused on the sealed bucket; scorer role reads it; kernel network probe refused; patch symlink refused; scorer buffer pattern not found by the kernel after free, with a same-process control that shows the scan works; kernel frozen while the scorer runs | each probe has its expected answer |
| G-DRY | `bytegraft_dryrun` passes all pure logic on tiny tensors with samples written, prints `BYTEGRAFT_DRYRUN_OK`, and 8 draws from one method give rank-test p above 0.05 in at least 95% of simulated seeds | an injected fault in the rules must fail it |

---

## 8. First five rounds

`RESEARCH_methods.md` "First five rounds" is adopted, including every outcome table, with these changes. Where they differ, this file wins.

| round | focus | GPU-h × f | LLM runs | what changes from that text |
|---|---|---|---|---|
| 0 | instruments | 2 | 0 | new, §7 |
| look | L1 to L8, G-TWIN, the control run R1 | 2 | 1 | new, below. Its numbers may rewrite round 1 before freeze 1 |
| 1 | measure and map | 10 | 0 editors, 2 readers | two stages below; adds forced parse, F′, `row`, `decode` on published words, the layer map, slice Keep, F's body into O. Reader runs R-A after stage A and R-B after stage B |
| 2 | coherence head-to-head | 7 | 0 | each fit goes through `fit` under one meter. Runs on its own instance while round 3 runs |
| 3 | first editors | 20 | 5 editors, 1 reader | a fixed block, below. Starts from the first P0, after stage B and the tag `bytegraft-nonllm-1`, without waiting for round 2. Ends with reader run R-3 and the interim W0 read (§10) |
| 4 | combine and shrink | 14 | 3 editors, 1 reader | 3 chained editors; `N` recipes frozen earlier run here. Reader run R-4 |
| 5 | long shots, hold-outs, sealed | 15 | 3 | 3 chained editors, ending just before the shortlist; 3 GPU-h × `f` of it is the sealed reserve |

Conflicts settled here: word pool numbers come from §3.4; "at 3 sizes" becomes the two caps; "2 scripted continuations" becomes the block below; per-task floors are §10's T rule; halving in `RESEARCH_methods.md` D starts at 400 `dev` items, stratified by task, not 133; "size cap halved" becomes round 5's S50/10; "at most 5 patches" becomes §5.5's shortlist; rule 3 of `RESEARCH_methods.md` D gives way to §5.4's pooled rule; "tighten floors" in round 1's scalar row becomes: that route's gain prints beside every entry; the share columns of that table give way to §8's blocks.

**Look first, before freeze 1.** Spend the first GPU hour looking. These reads use published words and training-list words only, kept out of `dev`, `check` and `sealed`, so no freeze is at risk. All are exploratory and quote no result.

| read | what | what it could change |
|---|---|---|
| L1 | 20 printed outputs per task, S, F, O, `decode` and `ffold`, with the per-task table on published words | where the points are, and how S falls short |
| L2 | token split: single-token against multi-token training words, matched on length and rank band, 300 a side, 3 tasks, S and F | whether fresh words measure the same skill |
| L3 | rank cutoff: dictionary words just inside and just outside Bolmo's training list, 3 tasks. F is the read, S the control | whether seeing a word in training matters |
| L4 | dense F′ curve at 0.1M, 1M, 5M and 17M tokens, scored zero-shot and 4-shot, plus one fit arm on 4-shot prompts | how cheap the skill is, and whether the training format matters |
| L5 | the same fit at 5M, restricted to body, to decoder plus head, to encoder | where the skill can be learned, which sets W2's route |
| L6 | one masked fit on top-gradient support at 10⁴, 10⁵, 10⁶ and 10⁷ | S50 before anything is frozen |
| L7 | G-TWIN on S, F, two swap states and α = 0.5, and `decode` with 1, 2 and 4 processes | whether `dev` reads can be 3 to 5 times cheaper |
| L8 | F's body into O at α = 1 and 0.5, `token_decode` on training-list words | whether W2 is live from the start |
| R1 | the control run: F_def is F with the down columns of its 100 top-‖Δ(n)‖ neurons in layers 12 to 15 set to zero, raised to 300 neurons if the drop is under 5 points by the twin. The editor gets F_def as recipient, F as donor, the planted size as cap, the real tools, `t_dev` and `t_fit`, and one allotment. Pass: a commit within 2 points of C(F) at or under the planted N. Fail: fix prompt or tools, new goal hash, rerun; the lesson is banked before any real run | what the editor instrument outputs when the answer is known; first live call, turn time, refusal behavior |

**Round 1, stage A, no fits.**
1. Published number. `fold` and `decode` on published words for S and F on the same 12 tasks.
2. Fresh gap by `decode` on `check`, F twice.
3. 5-part swap, single and leave-one-out: body, decoder, encoder, head plus norm, predictor, with a swap of an empty part equal to S by hash.
4. α line, 0.1 steps, body only and all parts.
5. `scalar`, `row`, gains-only.
6. **Forced per-byte parse:** `ffold` and `joint` on S with a boundary forced after each byte inside quoted words and the answer, on `dev` and published, about 0.01 GPU-h.
7. Keep curve at every rung with selectors top ‖Δ(n)‖, top singular components, gradient-Δ dot, random mask.
8. Disagreement table. L40S rates.
9. **Layer map:** body layers from F into S, single layer and last k, 32 states, on `dev` by the twin (H2).
10. **Slice Keep:** at S50 and S50/10 from item 7's top-‖Δ(n)‖ neurons, gate rows only, up rows only, down columns only (H3).
11. **F's body into O** at α = 1 and 0.5, `token_decode` on `dev` (W2's ceiling, §11.1).
12. **Neuron map:** the top 300 neurons by ‖Δ(n)‖ and the top 100 by task contrast, 20 strongest contexts per pole on S and on F over D_c and D_o, 128 bytes before and 16 after, by the running top-K of `neurons_harvest.py`, written to the bank mount (§9.2).

**Reader run R-A** follows stage A: one Opus run with no GPU reads `stage_a.json`, the swap and layer maps, the Keep and slice curves, the neuron map, the per-task first-error positions and the banked samples, and writes `rounds/R1/DIAGNOSIS.md`: where the skill lives, what kind of change made it, a predicted S50, ranked patch plans each with its refuter, a job line for the top 100 neurons (H4), and draft `lessons.jsonl` rows. Its predictions enter the grid before stage B runs. R-B does the same after stage B, and R-3 and R-4 after their rounds. A reader never sees `check` items; its inputs are the bank mount's list.

**Round 1, stage B.** A coarse masked-fit sweep at 10⁴, 10⁵, 10⁶ and 10⁷ runs in every case, then Reset and masked fit on the 2 rungs around the best curve's half point. Masked fit with no Δ at those rungs. **F′:** a dense fit from S on the CUTE share alone, about 17M tokens, 0.17 GPU-h × `f`, as a cleaner donor, and top-N of Δ′ against top-N of Δ. Freeze 2 follows. `hnetroom`, §11.3, runs when an instance is spare, and nothing waits for it.

Gap table, read top to bottom on `decode`, with gap_p on published words and gap_f on fresh words:

| read | lesson | next |
|---|---|---|
| gap_f at least 15 | the skill generalizes to words it never saw | proceed on fresh sets |
| gap_f at least 2 paired SE, under 15, and gap_p at least twice gap_f | the two sets differ. Published words have 0 CUTE-style exposures, so read L2 and L3 first: the contrast may be token count or frequency, not rote | follow L2 and L3. Run a rote track only if L3 shows a step at the training cutoff |
| gap_f under 2 paired SE, gap_p at least 15 | the measured skill is mostly listed words | add a published-word stratum to `check` and `sealed` by word partition, as a stated change, and begin W3's addendum early |
| else | the two reads disagree in a way we did not plan for | sample read of 50 items per task, review the fresh sets, write what we find, and rerun |

| forced parse read | lesson | next |
|---|---|---|
| S's `ffold` rises beyond 2 paired SE | the body can use letters when it sees them | patch `boundary_predictor_module` and head boundary classes so `decode` gets that parse on quoted strings, a new family |
| flat | the parse is not S's limit | read the decoder route |

**Round 3 block.** Starts as soon as stage B gives P0 and `bytegraft-nonllm-1` is tagged, on its own instance while round 2 runs. 4 LLM runs from P0 at S50, against 4 class `N` continuations (2 frozen methods × 2 seeds), same start, same cap, same seconds each. An `N` continuation commits by recipe: it reads its top 3 by `dev` through 3 `check` calls under the same rounding, and commits the leader. Each run's score is G of its last commit on round 4's fresh `check`, which no selection in the block touched. This is the `METHOD` read. Plus 1 run from S, reported as exploratory. The first run's first 20 turns are read before the others launch.

**Rounds 4 and 5, chained editors.** 6 runs in sequence, 3 per round. Round 4's runs work at S50, and the first starts from the round 3 run that leads on round 4's `check`. Round 5's runs work at S50/10, and the first starts from the best round 4 patch reduced to S50/10 by `prune`. After each run the scorer reads that run's last commit and its start patch on the round's `check`, outside the run's 3 calls. The next run starts from the last commit if it leads by η, else from the same start. This start rule does not change the board's best, which §5.4 sets. Each run has the notes of the run before and the bank mount. Every editor gets everything in season 1. Notes-withheld controls wait until something works.

The chain's value is a read with no extra runs: the gain of each of round 4's 3 runs over its start, against the gain of a round 3 P0 run over P0, both on round 5's fresh `check`.

Class `N` recipes get seconds from round 3 on equal to the kernel seconds of the 10 P0-lineage editor runs, split by round as below and half at each cap in rounds 4 and 5. `board.jsonl` computes both sums. The exploratory run from S is outside this count, and a pick whose lineage holds it says so. Scripted steps on `L` parents come from the reads column.

| round | `L` editors | `N` | reads and steps on `L` parents | reserve | total |
|---|---|---|---|---|---|
| 3 | 10 | 8 | 2 | | 20 |
| 4 | 6 | 6.5 | 1.5 | | 14 |
| 5 | 6 | 5.5 | 0.5 | 3 | 15 |

---

## 9. The LLM editor, version 1

Full power first. Access ablations come after something works.

### 9.1 Layout

One `pg` job per run on one g6e.2xlarge, 1 L40S 48 GB, 64 GiB host.

| process | has | does not have |
|---|---|---|
| loop | API key from SSM, network, pipe to kernel, the only caller of scorer tools | GPU, weights |
| kernel | GPU, S, F, O weights, `dev`, `probe`, `guard_proxy`, public CUTE-style and ordinary text, helper library, autograd, full Python, the read-only bank | network, env, IMDS, `/opt/pg/repo`, `/work/out`, `check`, `sealed` |
| scorer | `check` in its own memory, write gate for commits, meter, record | LLM code, any socket to the kernel |

The kernel runs under `bwrap --unshare-all --clearenv`, started by root, which then drops to a non-root uid inside. `/dev/nvidia*`, `/dev/nvidia-uvm` and `/proc/driver/nvidia` are bound in, with a private tmpfs on `/dev/shm`. The AMI is Ubuntu 24.04, whose AppArmor rule may stop `bwrap`, so the job sets `kernel.apparmor_restrict_unprivileged_userns=0` first. `CUDA_HOME`, `TRITON_CACHE_DIR`, `HF_HOME` and `LD_LIBRARY_PATH` are set, the tokenizer is local, and Triton has a writable cache. If GPU nodes do not work inside `bwrap`, the route is `bwrap` with `--unshare-pid --unshare-ipc --unshare-net --unshare-uts` from root, with an `iptables -m owner` egress rule as a second layer. J0c decides, and the choice is recorded.

**Handoff.** Patches pass through `outbox/`, opened with `O_NOFOLLOW`, regular file, size cap, safetensors and JSON schema only, with a fixed error schema. **Limits.** Kernel cgroup `memory.max` 40 GiB, `cpu.max` 6 of 8. The kernel cgroup is frozen between cells and while the scorer runs. If under 10 GB of GPU memory is free for the scorer, it answers `free_gpu_memory` at no charge. `sealed` never exists on an editor instance. Kernel scratch and `outbox/` sit under a 120 GB quota, since the root volume is 200 GB. `dev`, `probe`, `guard_proxy`, D_c and D_o sit at `results/bytegraft/bank/season_<k>/`, hashed in `bank/manifest.json`, and the loop copies them in before `bwrap` starts.

Kernel packages: torch, numpy, scipy, safetensors, transformers, pandas, pyarrow, scikit-learn, xlstm, sacremoses, sentence_splitter, zstandard, plus the helper library.

### 9.2 Tools

| tool | does |
|---|---|
| `python(code)` | one cell in the persistent kernel. Output cap 10,000 characters. No fixed cap: a cell with no CPU or GPU progress over 3 checks 5 minutes apart gets SIGINT, SIGKILL at +30 s, restart, variables lost, charged, editor told |
| `check(patch)` | rounded totals per task. 3 calls per run |
| `commit(patch, forecast, evidence)` | validates size and format, replays in a fresh process, scores `dev`. The last commit stands |
| `reset()` | returns the kernel's working state to S |

Helper library in the kernel, all optional: `rank_delta`, `fit` (default coherence step), `gains`, `solve`, `contrast`, `disagree`, `prune` (ddmin and gates), `meters`, `size`, `score_dev`, `capture`, `trace(item, patch)`, `score_many(patches, items)`, `ablate(patch, groups)`, `gen_items(task, words)`, which takes `train_words`, `train_rand_words` and `dev` words and refuses others, `guard_proxy`, `top_contexts(layer, neuron, model, k)`, which reads the neuron map.

Fit data: D_c is `data/cute_style_character/shard_00000000.jsonl.zst` of `bolmo_mix`, 56.8 MB. D_o is one named ordinary-text shard at the pin, set at freeze 1. Both are read-only, and the same for scripts. The builder asserts `train_words` do not meet the pool.

**Bank mount, read-only:** `BOARD_editor.md`, `lessons.jsonl`, archive patches, `tensors.parquet`, `neurons.npz`, swap map, layer map, the neuron map (`neurons_topk/`), `DIAGNOSIS.md` of earlier rounds, SVDs of Δ, `deep/`. `BOARD_editor.md` is generated from `board.jsonl` with `check` values rounded by §5.4 and all guard columns removed. The round-boundary script builds the mount from this list and searches each text file for every drawn `check` word and sentence, and a hit raises. Its failing input is a lessons row that quotes a `check` word. Gradient norms in `tensors.parquet` are computed on `dev`. Anything sealed stays out. 

### 9.3 Budget per run

7,200 × `f` kernel seconds, 10,800 at `f` = 1.5 (§16), charged on every cell by wall clock, 250 turns, $25 of tokens. No wall deadline: the instance lives on the lease (`HANDOFF.md` step 1), renewed while the job shows progress. The kernel's cell cap is the same health check on the kernel cgroup. The four allotments stay: they are the measured resource every arm gets in equal amount, so the scoreboard compares like with like. `commit` replay and scoring are charged by clock. `check` charges one of 3 and no seconds. Non-LLM continuations run on the same clock. A line prints every turn: `[budget: seconds 1,240/7,200; check 1/3; $3.10/25; turn 41/250]`. At the limit 5 turns remain with no compute, for a last commit and notes. With no commit the result is the start patch.

### 9.4 Editor

Model id `claude-opus-5-5`, verified at platform.claude.com 2026-11-05 (`RESEARCH_harness.md` A4), per the user's order that API use in this research is Opus only. Effort `high`. No `fallbacks` parameter, since a model change would alter the run. `ttl: "1h"`. Handoff at 300,000 context tokens, notes up to 20,000 characters. Refusals: logged, the editor is told, and 4 in a row end the run with its last commit standing. A refusal is a lesson about the prompt.

Usage rows go to `explain/responses/<run>.usage.jsonl`, `claude-opus-5-5` joins `PRICES` in `analyze.py` with its $8 one-hour write rate, and each run adds a spend-log row, so the rule in `infra/operations/credits/ANTHROPIC_KEYS.md` holds.

### 9.5 Goal text v2

v1 ran the smoke and runs the control R1, where no map exists yet. v2 adds the hypothesis, the map and the coherence line. Each version's hash is in every record.

```
You are a surgeon on a language model. Your goal: give model S a text-editing skill it lacks: following a literal instruction to edit the words or letters of a text.
Score: mean percent correct on 12 tasks, on fresh words, with your patch at or under {cap} stored numbers. Fewer numbers break ties.
Model F has the skill: it scores {C_F} on these tasks, and S scores {C_S}.
You start from patch P0 ({chain}, {C_P0}), already loaded. reset() returns to S. A patch applies to S alone.

Working hypothesis: the skill is a route through neurons S already has, late in the body, with their readers and writers retuned, not new neurons. One neuron is 6,144 numbers. The bank holds the map: which neurons changed most, where, what they fire on in S and in F, and what the last reader concluded. Start by reading it, then test it.
Every tool is open. Read weights, run the model, take gradients, write values, fit, solve, search, chain them. Surgery sets the structure; a short fit on the support you chose makes it cohere.
Fresh words and 12 tasks mean a format habit will not carry. Other skills are read at the end and count too; guard_proxy shows a sample.
One dev read takes about {t_dev} s, and a 5M-token fit about {t_fit} s, so plan each read to teach you something.
check is a fresh set you may read 3 times. It returns rounded totals.

This is exploration, and work of this kind has rarely been tried. Many attempts will fall short at first, and each one teaches something, so write down why.
Be curious, try bold ideas, test both signs and two doses, and check realized against intended effect.

Before each commit, state what you expect the score to change by, and why.
Commit whenever you have something better. The last commit stands.
Leave notes for the next surgeon: what worked, what fell short and why, what you would try next.
{notes and bank paths from earlier rounds}
{budget line}
```

The text may improve between rounds. Each version has a hash in every record, and any hint from the coordinator is logged in `hints.md`, so a claim can state what guidance it had.

### 9.6 Notes

`NOTES_round_k.md`, under 150 lines, in the format of `RESEARCH_methods.md` "Notes file". The coordinator adds a "try first" list of at most 5 lines, and one line naming a family no run has tried.

---

## 10. How a win is claimed

Rounds explore. Claims are confirmed once per season on fresh sealed items, in a separate job that reads the pre-listed shortlist.

**Compared at each cap.** The `L` pick against the `N` pick, each chosen on the closing `check`. Also S, F and each pick's shuffled twin.

```
D = G(L pick) − G(N pick), on sealed, paired bootstrap over words and sentences, 10,000 draws, seed 20261105
```

**W0 holds** when a patch of any class is the smallest entry on the board with `SKILL`, `broad`, `specific`, `retained`, `generation`, `replays` and `size` all passing on sealed items, printed beside dense F′.

**Interim W0 read, v2.5.** At the close of round 3, the smallest entry of any class whose rows below all pass on that round's `check` is read once on `sealed_w0`, a sealed draw of its own, built with the season and never read again. W0 may be claimed from it. W1 is read only at the season close, on `sealed`. If no entry passes every row on `check`, no interim read happens, and the report says which rows held.

**W1 holds at a cap when all rows hold.** Holm across the two caps, at one-sided level 0.025/2^k in season k. This spends error for any number of seasons. The 95% interval is reported beside it. p is (1 + draws with D ≤ 0) / (draws + 1). `beats search` holds when p is at or under the level of its Holm step. Draws are 10,000 or 100 / level, whichever is larger.

| row | rule | failing input |
|---|---|---|
| beats search | p at or under its Holm level | identical patches give D = 0 |
| broad | T is the set of tasks where F's lower bound on gain exceeds 5 points on `check`, frozen at freeze 2. Lower bound of gain over S above 0 on at least 80% of T, rounded up. F must pass and S must fail on sealed. For `contains_char` and `contains_word`, the gain uses adjusted = max(0, recall on Yes + recall on No − 100) If T holds under 6 tasks, the headline says how many | an always-Yes patch reads adjusted gain at or below 0 |
| specific | pick above its shuffled twin by 2 paired SE. Random-mask fit is reported beside it | the twin itself |
| retained | no retained task below S by more than 3 points, lower bound, 2,000 items per task. F must pass | a zero head |
| generation | Lambada by `decode` no lower than S by more than 3 points, lower bound. Parse disagreement at most 3 points above S's. F must pass | an edit to the boundary classes moves the parse read |
| LLM adds | the pick beats `default_replay` at its cap by 2 paired SE, both read on `sealed` | a run that only calls `fit` from P0 with defaults |
| replays | hash and `dev` equal from a fresh process, or at least 99.9% of `dev` items under `FLOAT-DRIFT` | one changed value |
| size | N ≤ cap by the validator | one value over cap |

`default_replay` is a class `N` recipe, frozen at `bytegraft-nonllm-<season>`. From P0 at the cap it runs `fit` with defaults on P0's support, then `prune`, then `gains`, with 3 × `f` GPU-h per cap from the `N` share of rounds 4 and 5. No decision is parsed from `python` cells: the row replaces all LLM steps at once, so it is defined for free-form runs and chained lineages.

**Reported with every W1 headline.**

| stamp | rule | what it teaches |
|---|---|---|
| `METHOD` | round 3's block: 4 `L` runs against 4 `N` continuations, on G on the next fresh `check`, reported as a description of the runs. U ≤ 1 at 4 against 4 gives p = 0.029, and it fires 24% of the time at a 1 SD effect, so a blank here is not a verdict | how the approach behaves across runs |
| `SKILL` | lower bound above 0 on EXECUTE and on `_rand`, 500 fresh items each by `decode` | "skill" may be written |
| `TOOLS` | classes come from `patch_meta.json` beside the patch, written by helpers, and unlabelled ops read LLM-written. Group rollback by tool class, on `check`, 2^c subsets, c = tool classes in the pick's lineage, top picks only. Additive rollback. A dependent closed-form step is flagged | which tool carried the gain |
| `R-BAR` | D also holds against the best `R` | it beats its own replayed recipe |
| `HINTED` | the lineage used coordinator hints | what guidance the claim had |
| `RECALLED` | a Fable 5.1 reader names a published recipe, and that recipe as a script reaches within η | LLM recall, with the recipe tested |

When a row has not passed, the report states which rows held, what they taught, and the next round's entries, as lesson rows. A sealed read that differs from the pooled `check` read by more than 2 SE triggers a review of selection noise.

**Statistics.** Every number has a 95% bootstrap interval. W1's contrast is the one confirmatory test per season. Other reads are exploratory and labelled.

**Power.** At 6,000 items, sealed paired SE is about 0.61 at correlation 0.55 and about 0.40 at 0.8, before word clustering, which round 1 measures. Room above P0 at a cap is (1 − ratio)·gap, known after round 1.

---

## 11. Later questions

Each gets its own plan when its turn comes, except `hnetroom`, whose plan is §11.3.

### 11.1 W2, carrying into a token decoder

Apply the body part of a patch to O. Read `token_decode` on the same items. Route by the swap map: if the skill is in the body, the patch carries directly. If it is in local parts, next moves are row writes (I1), the tokenizer as donor (D6), a rate switch in the last layers (D7), and masked fit on O from CUTE-style data. Read against a shuffled twin and a same-size random patch on O.

### 11.2 W3, IFEval

`allenai/Olmo-3-1025-7B` to `allenai/Olmo-3-7B-RL-Zero-IF` at `3cae007c5324a9a06ee6780f03b848bc7b8fd440`. All 355 tensors match by name and shape. An addendum before any run sets: a fresh-prompt generator, the exact starting revision, a gap read on one prompt format and one named tokenizer, since 11 ids differ and only RL-Zero has a chat template, an EOS scalar null, and per-instruction floors.

### 11.3 W4 and the H-Net room test

**Side job `hnetroom`, about 1.5 GPU-h × `f`, no LLM, in round 1.** Does a dynamic-boundary model hold anything our byte models lack?

Models: `cartesia-ai/hnet_2stage_XL`, `allenai/Bolmo-7B-Stage1` and S. Five text classes of 10 MB: ordinary web, perturbed text, Chinese, code, CUTE-style prompts. The mix is a valid code for the pair (x, z), read per step, with terms computed from a forward plus `prefill_boundary_prediction_forward`:

```
P_mix(x, z) = P_B(z | x) · [ (1 − w) P_B(x) + w P_H(x) ]
```

One w per class, fit on half the text, read on the other. Sources are named at freeze 1: ordinary web is D_o, CUTE-style is D_c, code is one StackEdu shard of `bolmo_mix`, and Chinese and perturbed text each have a named source and seed. H's byte y maps to B's id y + 4, and P_H of a B special is 0. Positive control: `hnet_2stage_XL_chinese` on Chinese and `hnet_2stage_XL_code` on code. Identity: a model mixed with itself gains 0. Failing input: predictions from shuffled text get w near 0.

| read | lesson | next |
|---|---|---|
| H-Net adds on some classes | where dynamic boundaries hold something new | those classes become W4's first skills |
| H-Net adds no measured bits beyond S on these classes, at this mix, so far | no edge measured on these classes, by a mix that charges B's boundary bits at every w, so it reads low for H | W4 turns to boundaries as rate, and to Cartesia's 3.67B model when public |

H-Net `.pt` files are pickles with no license field, so they run on an instance only.

### 11.4 Access ablations

After a win: open or hidden weights, with and without free GPU code, with typed tools, as in `RESEARCH_harness.md` C9 and critic v1 C1 to C3, including its leak audit. Rank test on all runs. This answers what reading weights adds.

---

## 12. Threats, each with its fix

| # | threat | effect | mitigation |
|---|---|---|---|
| T1 | Fresh-word gap differs from the published gap | priors off | round 1 reads it first; §8 |
| T2 | A patch teaches format | score, no skill | T set, adjusted Yes/No, `_rand`, `row` and `scalar`, `decode_strict` |
| T3 | A trained patch uses no donor content | "carries" misread | carry formula, masked fit with no Δ as an entry |
| T4 | Selection across rounds | inflated best | fresh `check`, pooled promotion, sealed once per season |
| T5 | Notes narrow the search | same ideas repeat | long-shot share, one slot per family, a line in the notes naming an untried family |
| T6 | Coordinator hints drive the win | credit misplaced | `hints.md`, `HINTED` stamp |
| T7 | LLM calls `fit` and wins by training | tools, not reasoning | `LLM adds` row, `TOOLS` stamp |
| T8 | Head parse moves under `decode` | score mixes parse and skill | parse rule, Lambada by `decode`, both parses on `probe` |
| T9 | L40S slower than H100 | budget shifts | J0b measures `f`; budgets rescale |
| T10 | Batch composition | logits shift | batch 1 reads. Fit batches are batch 1, or equal patch counts for θ, F and S at once, counted after padding |
| T11 | `Bolmo-1B-Stage1` is not the published row | S's 26.2 is unconfirmed | round 1 scores it, and our number stands |
| T12 | mLSTM kernels differ, and tail positions lose gradient | fit misses the answer bytes | G-GRAD, padding rule |
| T13 | API outage or refusal | run lost | resume through manifest replay; a lesson on the prompt |
| T14 | Instance capacity, 32 vCPU shared | delay | retry every 30 min; at most 4 jobs |
| T15 | Credit expiry 2026-11-15 UTC | cost moves to cash | §13.2 back-plan |
| T16 | Slow `decode` at 1B | fewer reads | J0b tests parallel processes. Under 150 bytes/s, screen on a teacher-forced twin, validated at agreement with `decode` of at least 99.5% on `dev` and speedup of at least 3×, and keep `decode` for `check` and `sealed` |
| T17 | Kernel reaches scorer memory, or J0c stalls | `check` leak, or delay | G-SEAL scan. If found, zero buffers before free and retest. If still found or stalled, `check` moves out of the run: editors validate on held-out `train_words`, and the scorer reads the last commit afterwards on another instance |
| T18 | Fresh words differ in kind from published words | a skill read on one is not the skill on the other | L2, L3, token-count split |
| T19 | `fit` trains lone zero-shot documents, and the test is 4-shot | a low F′ may only mean format | L4 scores both formats |

---

## 13. Runbook

### 13.1 Substrate, before round 0

These change shared infrastructure. The user approved all of them on 2026-11-05.

| item | action |
|---|---|
| `.pgvenv` | `ln -s ../interp_research/.pgvenv .pgvenv` |
| weights | `seed_weights_cpu.sh` gains `allow_patterns` and `revision`, and keeps `*.py`, then seeds S, F, O and the tokenizer: 18 GB of safetensors, about 35 GB as stored. Regenerate `matrix_repo_facts.json` |
| venv | `_build_pin_venv` gains the full package set, and a Bolmo row or a new entry point. `PIN_VENV_PROBE` adds `xlstm` |
| API key | new SSM parameter, one IAM statement, read by the loop only |
| Opus path | loop imports `anthropic_usage`, `call_with_retry` and `Retryable` from `neurons_llm.py`, skips `load_settings`, builds its own request, sends `output_config.effort` and thinking `display: "summarized"`, and writes usage as §9.4 says |
| `hnetroom` | its own job venv with `mamba_ssm` built from source. `.pt` files and `Bolmo-7B-Stage1` are pulled at the pins through `hf_online_setup`, with no S3 seed |
| commit | `studies/bytegraft/` has 0 tracked files, so a freeze tag would hold nothing. Commit on the user's word |
| sealed bucket | new bucket, new scorer role and profile, one `pg` option at `pg.py:117`. Whether `iam:PassRole` allows it is checked first |
| heartbeat | `run_job.sh:79` misses a pin-venv child. Add the venv path |

Job form: `./infra/aws_pg/pg run infra.aws_pg.jobs.<module> --args " --x 1" --budget-min <m> --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/<round>/<entry>/<attempt> --json --detach`. Poll `out/metrics.json`. A job stops itself before `--budget-min`, which includes weight sync, since the wrapper kills without warning and the reaper counts from launch. Editor and `N` continuation jobs use `--type g6e.2xlarge` alone. `pg run` raises on no capacity, so a launch helper retries every 30 minutes for 6 hours. Round 3 runs in waves of at most 4 instances.

### 13.2 Order and dates

1. Dry run. Tag `bytegraft-r0`. J0a, J0b, J0c. Open samples. Journal.
2. The lease (`HANDOFF.md` step 1), the look job with G-TWIN, and the control run R1. Freeze 1, before any candidate reads `check`.
3. Round 1 with reader runs R-A and R-B. Freeze 2. Tag `bytegraft-nonllm-1`. Round 3 on one instance and round 2 on another. Interim W0 read. Rounds 4 and 5 per §5 and §8.
4. Season close per §5.5. A different model reads the artifacts before any season result is closed. The editor is Opus, so the reader is Fable 5.1, in the orchestrating session.

Key 1's $189.40 credit ends 2026-11-15 UTC, by the repo's running count. Back-plan: substrate approved by 2026-11-08, rounds 0 to 2 by 2026-11-11, round 3 and 4 by 2026-11-15. Key 2's status is confirmed first. Editor rounds do not wait on measurement beyond the reads they need: S50, P0 and the tools.

### 13.3 Sample check

A detached job does not pause, so each round runs a smoke job first: it scores 12 items per arm and exits. The journal records for one right and one wrong item per task: prompt as bytes, parse, generated bytes, probability of each, gold, stop. Is the input what the spec says, is the output in format, is the scored quantity what the model produced. Then the full job runs.

The first editor run's first 20 turns are read before the others launch. It passes if tools run, the budget line is correct, samples are in format, and no sandbox event occurred. Otherwise fix, new prompt hash, and that run is not counted.

### 13.4 Sessions

Each session covers one round and ends with a handoff: board state, open jobs, exact next action, resume steps. The first line of every status report is run, unrun and parked counts for the round's entries, followed by the best entry and the latest lesson.

### 13.5 When things go sideways

| event | response |
|---|---|
| Bolmo does not load on the venv | use `bolmo-core`'s own environment in a job venv |
| `bwrap` or GPU nodes do not work | root-started route of §9.1 |
| A gate does not pass | fix within §7's limits, rerun, journal the lesson |
| API outage above 60 minutes | exit resumable; relaunch on `attempt_2`; replay the manifest, restore notes, new conversation |
| An editor finds a scorer exploit | keep the run, add the exploit as a registered failing input, and enjoy the catch |
| A run makes no commit | its result is the start patch; read why |
| Sample check shows a wrong input | fix, rerun, no number kept |
| Key runs out | finish closed runs; season checkpoint |

---

## 14. Artifacts

| artifact | path |
|---|---|
| spec, frozen | `SPEC.md` |
| live | `BOARD.md`, `board.jsonl`, `lessons.jsonl`, `IDEAS.md`, `JOURNAL.md` |
| per round | `rounds/Rk/PLAN.md`, `NOTES_round_k.md`, `hints.md` |
| per season | `SEASON_k.md`, `CLAIMS.md` with IDs `BG-<season>-<n>`, `REGISTRY.md` mapping each number to script, input hashes, and DISCOVERY or CONFIRMATORY |
| figures | size-gain frontier with nulls; swap map; coherence arms; run scatter; sealed contrast; per-task bars; neuron maps; lesson hit rate. Regenerated after any correction |

---

## 15. Prediction grid

Written before any data. These are estimates, and each will teach us something.

| id | read | prediction | chance |
|---|---|---|---|
| Y1 | gap_f at least 15 points | yes | 0.65 |
| Y2 | one of the 5 parts gives at least half the gap | yes, decoder or body | 0.55 |
| Y3 | S50 at or under 10⁷ stored numbers (0.7%) | yes | 0.60 |
| Y4 | masked fit with no Δ matches Δ-based selection | yes | 0.45 |
| Y5 | default coherence step beats none by 5 points at S50 | yes | 0.60 |
| Y6 | KL beats CE by 2 paired SE | yes | 0.50 |
| Y7 | gains-only reaches 5 points | no | 0.25 for yes |
| Y8 | `scalar` reaches 3 points | no | 0.15 for yes |
| Y9 | forced per-byte parse lifts S by 2 paired SE | yes | 0.35 |
| Y10 | F′ reaches half the gap | yes | 0.55 |
| Y11 | an editor beats scripted continuation in round 3 | yes on at least one run | 0.50 |
| Y12 | chained runs beat fresh P0 runs | yes | 0.55 |
| Y13 | W1 in season 1 | yes | 0.25 |
| Y14 | W1 within three seasons | yes | 0.50 |
| Y15 | `SKILL` stamp on the best patch | yes | 0.45 |
| Y16 | H-Net adds on Chinese | yes | 0.60 |
| Y17 | multi-token words score higher than single-token words on S | yes | 0.55 |
| Y18 | F′ at 5M tokens reaches a third of the gap | yes | 0.60 |
| Y19 | the last k body layers from F reach half the gap at k ≤ 6 (H2) | yes | 0.55 |
| Y20 | one slice carries at least 60% of the whole-neuron gain at a third of N at S50 (H3) | yes, down columns | 0.45 |
| Y21 | G-TWIN passes at 99.5% on every state | yes | 0.70 |
| Y22 | R1 restores F within 2 points at or under the planted N in one allotment | yes | 0.60 |
| Y23 | O with F's body gains at least 10 points over O on `dev` | yes | 0.40 |
| Y24 | reader R-A's predicted S50 is within one rung of the measured S50 | yes | 0.50 |
| Y25 | the interim W0 entry passes every row on `sealed_w0` after round 3 | yes | 0.35 |

---

## 16. Budget

Rates measured on one L40S, g6e.2xlarge, 2026-11-06. The H100 rates in `RESEARCH_methods.md` do not scale by one factor, so the budget uses each rate directly. Artifacts: `results/bytegraft/smoke/rate/`, `results/look_1/`.

| work | plan at H100 rates | measured on L40S | ratio |
|---|---|---|---|
| gradient step, BF16, 32 rows of 256 bytes | 166 KB/s | 20 KB/s, 19 GB peak | 8.3 |
| gradient step, F32, same rows | 166 KB/s | 8.7 KB/s | 19 |
| forward, F32 | 69 KB/s | 16 KB/s | 4.3 |
| forward, BF16 | 69 KB/s | 45 KB/s | 1.5 |
| `decode`, batch 1, one process | 0.06 s per item | 0.23 s per item, on 12,000 published items and every read of the rehearsal | 3.8 |
| `fold`, batch 1 | 0.05 s per document | 0.26 s per document | 5.2 |
| default fit, 2,000 steps | 0.05 GPU-h | about 0.43 GPU-h, computed from the rows above, not yet timed end to end | 8.6 |

Row length barely changes the gradient rate: 14 to 20 KB/s from 256 to 24,512 bytes per row under BF16. BF16 gradients have cosine 0.998 and norm ratio 0.994 against F32 on the whole body, on the same batch. Scores read F32. An entry costs 0.23 GPU-h for `dev` and `check`, and 0.14 more with guards, plus about 170 s of apply, sync and bookkeeping.

| stage | L40S GPU-h | LLM runs | LLM $ | what it holds |
|---|---|---|---|---|
| round 0 and look | 3 done, plus 3 | 1 short scout done; R1 | 0.15 measured; up to 25 | L4 to L6, G-TWIN, L8, the control run |
| round 1, stage A | 22 | reader R-A | 3 to 8 | 77 entries with `--guards picks`, `dev` by the twin, 120 `dev` for `scalar`, published reads, layer map 1.2, slice Keep 1.4, O reads 0.2, neuron map 0.5 |
| round 1, stage B | 11 | reader R-B | 3 to 8 | 15 entries, 12 fits, F′ |
| `hnetroom` | 5 | 0 | 0 | |
| round 2 | 26 | 0 | 0 | 46 entries, 32 fits, reads by the twin |
| round 3, with round 2 | 28 | 5, reader R-3 | 70 to 100 | 15 h of editors, 9 h of class `N`, reads |
| interim W0 seal | 3 | 0 | 0 | one read of `sealed_w0` |
| round 4 | 21 | 3, reader R-4 | 42 to 65 | 9 h of editors, 9 h of class `N`, reads |
| round 5, with the sealed reserve | 20 | 3 | 42 to 57 | |
| **season 1** | **143** | **12 editors, 4 readers, R1** | **170 to 270** | |

The token ceiling of $225 holds by this rule: R1 and the readers are charged first, and if after round 3 the measured cost per editor run puts the season over $225, round 5 runs 2 editors in place of 3. The 159 GPU-h figure of v2.4 falls to 143 because `dev` reads go through the twin; if G-TWIN is CANCELLED, v2.4's numbers stand and the new reads add 3.3 GPU-h.

Here `f` is 1.5 for every clock in this file: an editor run holds 10,800 kernel seconds, a `dev` read of 1,200 items takes about 300 s, and a default fit about 1,560 s. An instance also bills while the LLM thinks, about 1.8 to 2.9 hours per run, so season 1 is 179 to 191 billed hours at $2.24 per hour, about $400 to $430. Two levers give back room if a round runs long: `decode` across 4 processes, not yet built, which would save about 30 GPU-h, and and fewer `check` reads on the Keep curve, which would save about 6. `scalar` already reads 400 `dev` items in place of 1,200, which saved 6. Round 1 stage A's `rates` replace these numbers.

Keep 10% of billed hours as a rerun reserve. **Season 1 ceiling, confirmed by the user 2026-11-05: 200 billed instance-hours and $225 of tokens, about $675.** The user's caveat: whatever can run on the L40S allocated runs there, since AWS credits cover it, and a higher or bigger GPU is used only where it is most efficient. The user reports three API keys holding $600, with $200 more after the reset. `keys.env` holds two Anthropic keys, both of which answered Opus 5.5 on 2026-11-05, and one DeepInfra key. The sealed reserve is set aside first. It is computed after J0b at measured rates, and any excess over 3 is written in round 3's `PLAN.md`, with what it cuts. Key 2's status is unconfirmed.

### 16.1 NEW and REUSED

| item | status |
|---|---|
| `pg`, `run_job.sh`, `hf_online_setup` (`diff_harvest.py:36-52`) | REUSED, `run_job.sh:79` CHANGED |
| `seed_weights_cpu.sh`, `_build_pin_venv`, `analyze.py` `PRICES` | CHANGED, §13.1, §9.4 |
| OLMES fork | REUSED, pinned |
| `infra/pg/bytegraft_models.py`: load, apply, hash | NEW |
| `infra/pg/bytegraft_score.py`: `decode`, `decode_strict`, `token_decode`, `fold`, `ffold`, `joint` | NEW |
| `infra/pg/bytegraft_items.py`: fresh sets | NEW |
| `infra/pg/bytegraft_fit.py`: default coherence step | NEW |
| `infra/pg/bytegraft_lib.py`: helper library | NEW |
| `infra/pg/bytegraft_board.py`: entries, classes, board, promotion, lessons validator | NEW |
| `infra/pg/bytegraft_loop.py`, `_scorer.py`: editor loop, `check`, `commit` | NEW |
| `infra/aws_pg/jobs/bytegraft_*.py`, `bytegraft_dryrun.py` | NEW |

### 16.2 References

Bolmo: Minixhofer et al., Nature 658, 915–922 (2026); arXiv 2512.15586. H-Net 2507.07955. ReasonMaxxer 2605.06241. LoTA 2406.16797. LT-SFT 2110.07560. SpIEL 2401.16405. Diff Pruning, Guo, Rush, Kim, 2012.07463. DARE 2311.03099. TSV 2412.00081. DG-Hard 2605.20296. Prompt distillation, Kujanpää et al., 2412.14964. Keep-if-better bias 2610.09239. Ladder 1502.04585. Weight-Space Programming post, 2 Nov 2026.
Read levels and queries are in `RESEARCH_methods.md`, `RESEARCH_repair.md`, `LIT_surgery.md` and `LIT_bytes.md`.
