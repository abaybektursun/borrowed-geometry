# BYTEGRAFT critic, SPEC.md v2.0, 2026-11-05

Reviewer: Opus 5.5, independent critic. Nothing was launched. `SPEC.md` was not edited. No git commit.
Scope: `SPEC.md` v2.0 in full, the v1.0 critic and verifier, `RESEARCH_methods.md` sections adopted by reference, `RESEARCH_bolmo.md`, `RESEARCH_harness.md`, repo rules, research-spec skill.
Written in the spirit of §0: each finding ends in a fix or a better approach. Nothing here argues that the goal is out of reach.

Tags: [code] read as text in the saved pinned copies, not run. [C] computed here. [I] my inference. [web] web search, sources at the end.

Limits. Simulations are normal approximations in `/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/a9cc7caa-2b50-4aac-a13f-263acd1bbf87/scratchpad/critic2_bg/` (`pool.py`, `sim.py`, `route.py`, `budget.py`, output `sim_out.txt`). Run SD, discordance d (share of items where two patches differ in correctness), `f` and 1B `decode` rate are assumptions, named where used. Only 2 rows per CUTE split are saved, so word-task gold lengths are crude. Per-task S and F scores were not found in any saved source.

## Answer in 5 lines

1. v2.0 is a far stronger program than v1.0: of the 21 critic BLOCKS, 7 are closed, 14 partly and 0 open; of the 8 verifier carry-overs, 7 are closed and 1 partly.
2. It should not be pre-registered yet: 18 BLOCKS, 14 NOTES. Most fixes cost 0 GPU-h and one or two sentences.
3. The first item build cannot run: histogram-matched draws hold 3,677 words and the first set of rounds needs 11,200 (§3.4). W1's `retained` row passes a patch with zero true change only 2% to 17% of the time (§10). The plan also turns LLM results into non-LLM entries, so W1 can be lost by construction (§10, rounds 3 to 5).
4. Rounds will compound only weakly as written: the four-line rule checks that text exists, the saved `deep/` data never reaches an editor, and the first set of rounds has one step of editor-to-editor learning.
5. Highest-leverage change: after 4 parallel runs for `METHOD`, chain 6 editors in sequence on a read-only data folder and archive, about $56 more tokens and 8 GPU-h × `f`. Most promising missing entry: a forced per-byte parse read on S, about 0.01 GPU-h.

## Closure table

### v1.0 critic BLOCKS

| ID | status | where in v2.0 | what remains |
|---|---|---|---|
| T1 unit | CLOSED | §3.2 | Unit, S alone, failing inputs all stated. New holes are in B5 |
| T2 cap | PARTLY | §3.7 | Rule and outcome rows exist. Room both ways fails on patch sizes a factor of 10 apart. W1's cap is not named. No rule for later sets of rounds (B9) |
| T3 best comparison | PARTLY | §4.2, §8, §12 | Masked fit with no Δ is on the ladder. The "carries" column cannot differ between entries (B10) |
| T4 gap | CLOSED | §8 | Round 1 reads it, F twice. Row logic needs work (B16) |
| T5 cheap shortcut | PARTLY | §3.5, §3.6, §10 | Floors and held-out reads exist. Chance adjustment undefined, F untested, scalar comparison has no patch form (B8) |
| T6 local parts | CLOSED | §8 | 5-part swap, single and leave-one-out |
| T7 step 2 | CLOSED | §11.2 | Moved to its own addendum, with the listed items |
| T8 search and audit | PARTLY | §2.2, `RESEARCH_methods.md` Queries | Search done and logged. No already-done audit exists in any study file (B18) |
| C1 arm-level claim | PARTLY | §10 | `METHOD` exists but cannot be computed as written. W1 still reads as a method claim (B7, B15) |
| C2 unmetered CPU, shared host | PARTLY | §9.1, §11.4 | OPEN against HIDDEN moved out, so the confound moved to LLM against non-LLM. No package list, no CPU meter, no host limits (B6) |
| C3 hidden leaks | CLOSED | §11.4 | Deferred with the arm. Must return when §11.4 opens |
| C4 equal compute | PARTLY | §4.1, §8, §9.3 | One meter is stated. It is not defined for `check`, `commit` or CPU, and round 3 does not fit its line (B6, B12) |
| C5 scorers | PARTLY | §3.3, §7 | One scorer on all three sets, oracle reads fixed, G-CUTE checks F only. Stop rule omits EOS and specials (B4) |
| C6 scope | PARTLY | §3.6, §12 T8 | Scope open by design, one rule for all. The parse meter has no failing input and no rule reads it (B17) |
| C7 pick and value | CLOSED | §5.4, §10 | Pick on `check`, value on the held-out set. S50 still uses one read, which only sets a cap (B9) |
| C8 `check` coherence | PARTLY | §9.2, §9.3, §9.5 | Count and "last commit stands" fixed. "charged" has no unit, goal text does not name `check`, final reads have no budget line (B6, B12, N13) |
| C9 negative exit | CLOSED | §2.3, §5.5, §10 | All outcomes lead to a next move |
| C10 stamps | PARTLY | §10 | W1 conditions decide, each with a failing input. Stamps have none. `SKILL` does not control a "real skill" claim (B15) |
| C11 no room | PARTLY | §7, §10 | Old lines gone. `retained` has the same defect in a new place. No second pre-registration for values set in round 1 (B2, B18) |
| C12 stops | PARTLY | §13.3, §13.5 | Smoke job and pilot added. J3a does not exist, pilot has no pass rule, "fix" for a check is unbounded, held-out read has no reserve (B12, B18) |
| C13 tools | PARTLY | §7, §9.2, §12 | G-GRAD, T10 and the 55-minute cap closed. `fit` data, `capture` sites, packages, signatures remain (B11, B18) |

Counts: 7 CLOSED, 14 PARTLY, 0 OPEN.

### Verifier carry-over WRONG items

| row | status | where | note |
|---|---|---|---|
| C28 `.pgvenv` | CLOSED | §13.1 | Target exists. The link is not made yet, which is correct before approval |
| C23 pin venv | CLOSED | §13.1, §16.1 | Marked CHANGED |
| C11 `boundary_mask` on `decode` | CLOSED | §3.3 | Stated exactly |
| S19 length 3 | CLOSED | §3.4 | 58 recounted as 49 + 9. The fix itself tightens length 4 (B1) |
| C27 seeder | CLOSED | §13.1, §16.1 | Marked CHANGED |
| A19 30.6 GB | CLOSED | R1 removed | Dense F32 Adam at 1B is 23.5 GB and fits |
| S18 26,713 | PARTLY | §3.4 | 26,698 recounts here. It is still before CUTE `*_rand` strings, so "after all exclusions" is loose, and adopted `RESEARCH_methods.md` D rule 1 still says 26,713 |
| S24 wikitext | CLOSED | removed | "Ordinary text" still has no pin (B11) |

Counts: 7 CLOSED, 1 PARTLY, 0 OPEN.

## Ranked findings

| ID | rank | finding | where | cost of fix |
|---|---|---|---|---|
| B1 | BLOCKS | Word pool holds 3,677 histogram-matched words, the first set of rounds needs 11,200 | §3.4 | 0 |
| B2 | BLOCKS | `retained` row fails a patch with no true change; 300 items has no meaning on a suite | §3.6, §10 | 0.5 GPU-h × `f` per held-out read |
| B3 | BLOCKS | "LLM-involved" and "non-LLM pick" undefined; the plan feeds LLM output to the non-LLM side | §4.2, §10, rounds 3 to 5 | 0 |
| B4 | BLOCKS | `decode` has undefined outcomes: 2 classes stop it, 4 raise, G-DECODE fails on a healthy scorer | §3.3, §7 | 0 |
| B5 | BLOCKS | Patch: shared arrays, inline numbers, dtype, `set` breaks dose and shuffled patch, `lowrank` replay, structure ops | §3.2, §3.5, §7 | 0 |
| B6 | BLOCKS | Kernel, scorer and meter: channel unstated, fallback loses the table, background work unmetered, no host limits | §9.1 to §9.3 | 1 small job |
| B7 | BLOCKS | `METHOD` cannot be computed: 2 continuations give minimum p 0.067 at n = 4 | §8, §10 | 8 GPU-h × `f`, inside round 3 |
| B8 | BLOCKS | `broad` is untested on F, chance adjustment undefined, scalar comparison has no patch form | §3.5, §10 | 0 |
| B9 | BLOCKS | Cap: patch sizes a factor of 10 apart leave S50 at 0.63 to 0.84 of the gap; W1's cap unnamed; later sets of rounds unruled | §3.7, §5.5, §10 | 0 |
| B10 | BLOCKS | "carries" against "adds" reads the same on every entry, since Δ's span is the whole space | §4.2 | 0 |
| B11 | BLOCKS | `fit` has no named data and the kernel has none; editors cannot see what W1 depends on | §3.6, §9.1 | 0 |
| B12 | BLOCKS | Round 1's named reads are 8 to 33 GPU-h × `f` against 9; round 3 is 20 against 16; idle hours and a held-out reserve are missing | §8, §16 | 0 |
| B13 | BLOCKS | The lesson rule checks that text exists; no lesson is tested; the saved data never reaches an editor | §5.1, §5.2, §6 | 0 to 1 GPU-h per set of rounds |
| B14 | BLOCKS | Ladder: false new best 0.38 at 100 reads, small real gains never register, η's pair unnamed | §5.4 | 3 reads per round |
| B15 | BLOCKS | W1 says "method", tests two patches, has no floor on LLM content, and "real skill" does not need `SKILL` | §2.1, §10 | 2 reads |
| B16 | BLOCKS | Round 1 gap table compares `decode` on 12 tasks to `fold` on 14, rows overlap, no else | §8 | 2 reads |
| B17 | BLOCKS | Head parse can move with no guard reading it; `retained` by `fold` cannot read it | §3.3, §3.6, §12 T8 | 1 read per entry |
| B18 | BLOCKS | Rules an executor cannot follow without a question (16 items) | listed | 0 |
| N1 | NOTE | 58, 59 and 60 GPU-h; `hnetroom` counted twice and under-costed | header, §8, §13.2, §16 | |
| N2 | NOTE | Held-out paired SE 0.49 is a p = 0.8 figure; at 1B it is 0.61 | §10 | |
| N3 | NOTE | Closing quote unscored: copying the word scores 18.6% on published `del_char` | §3.3 | |
| N4 | NOTE | `dev` at 1,200 is adequate for halving; a first stage of 400 is slightly better; editors cannot see gains under about 2.2 points | §3.4, adopted D | |
| N5 | NOTE | 99% rule assumes 5 sets of rounds; "try until it works" sets no limit | §10 | |
| N6 | NOTE | Early close of a set of rounds spends a held-out set on a selected read | §5.5 | |
| N7 | NOTE | LLM pick and non-LLM pick are not on one `check` | §5.4, §10 | |
| N8 | NOTE | Adopted text conflicts with v2.0 in 5 places | §1, §8 | |
| N9 | NOTE | Missing pins and a word source for inserted words | §3.1, §3.4 | |
| N10 | NOTE | Kernel environment items: tokenizer path, Triton cache, HF modules | §9.1 | |
| N11 | NOTE | 7,200 GPU-s is fixed while T9 says budgets rescale | §9.3, §12 | |
| N12 | NOTE | Round 3 exceeds quota; the credit date sets the order of work | §12, §16 | |
| N13 | NOTE | Goal text states two objectives and omits costs, `check` and guards | §9.5 | |
| N14 | NOTE | Mindset wording, 3 phrases, and 6 places where optimism touches a number or a control | listed | |

## Details

### B1. The word pool cannot supply the sets. BLOCKS

**Input.** Recount from the saved lists with the recipe's exclusions gives 26,698, matching the verifier. By length [C]:

| length | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pool | 915 | 2,193 | 3,060 | 3,786 | 3,982 | 3,743 | 2,966 | 2,330 | 1,503 | 972 | 585 |
| test share, lengths 4 to 14 | 24.9% | 23.3% | 16.3% | 14.9% | 10.5% | 5.1% | 2.8% | 1.2% | 0.6% | 0.3% | 0.1% |
| words that length allows | 3,677 | 9,408 | 18,740 | 25,469 | 38,022 | 73,862 | 105,352 | 188,095 | 266,933 | 287,712 | 519,480 |

Pool mean length is 8.42, test mean is 5.68. Short words are what runs out.

**Effect.**
- "All sets use lengths 4 to 14, with the test histogram renormalized" allows 3,677 words in all.
- `dev` 700 + `check` 1,400 + `sealed` 3,500 is 5,600, and takes 1,394 length-4 words from a supply of 915. The first build cannot finish, or it changes the histogram with no record.
- The first set of rounds needs 11,200 words. "About 19 rounds" counts `check` only.
- The stated extension adds 1,334 length-4 words such as `dush`, `tume`, `bowk`, `yaje` [C]. That gives 9,030 words of a different difficulty, still under one set of rounds.
- Recipe step 4 takes inserted words from the same list. That adds 600 words per round for `ins_word`, `sub_word`, `contains_word`.

**Fix, 0 GPU-h.**
1. Use one word list per set, shared by the 7 character tasks: `dev` 100, `check` 200, `sealed` 500 words. The first set of rounds needs 1,600 words, a later set of rounds 1,500, five sets of rounds 7,600.
2. Fix the length-4 share at 12% and scale the other shares up. Five sets of rounds then fit. Mean length moves from 6.0 to 6.4 [C]. References are rescored, so pairs stay fair.
3. Bootstrap over words with all of a word's tasks together. §10's "over words within task" becomes "over words". Round 1 measures the SE cost. If it exceeds 25%, raise `check` to 250 per task.
4. Keep inserted words from CUTE's top-1,000 list, as the generator does, so word tasks use no pool.
5. The builder asserts supply per length per set, and a request over supply raises. That is the failing input.

When the pool runs low, a pair (word, task) can stay fresh on `check` alone, since editors never see `check` items. That is a further factor of up to 7.

### B2. `retained` has no room to pass. BLOCKS

**Input.** A patch with true change 0 on all four tasks, 300 items each, rule "lower bound above −3" on all four [C]:

| n per task | d = 0.02 | d = 0.05 | d = 0.10 | d = 0.15 |
|---|---|---|---|---|
| 300 | 0.84 | 0.17 | 0.02 | 0.005 |
| 1,000 | 1.00 | 0.96 | 0.52 | 0.22 |
| 2,000 | 1.00 | 1.00 | 0.96 | 0.76 |
| 5,000 | 1.00 | 1.00 | 1.00 | 1.00 |

**Effect.** W1 is refused for a patch that costs nothing. This is CLAUDE.md Instruments 5 in reverse: the rule has no room to pass. It alone multiplies P(W1) by 0.02 to 0.17 at d of 0.05 to 0.10.

**Exact keys, all in `bolmo1b` at `task_suites.py:980` [code].**

| §3.6 name | key | what it is |
|---|---|---|
| ARC | `arc:rc::olmes:full` | a suite: `arc_easy:rc::olmes:full`, `arc_challenge:rc::olmes:full`, limit removed at `tasks.py:7813` |
| MMLU | `mmlu:rc::olmes` | a suite of 57: `mmlu_{sub}:rc::olmes` |
| HellaSwag | `hellaswag:rc::olmes:full` | one task, validation split, limit removed |
| Lambada | `lambada` | one task, test, 5,153 items, `greedy_acc` |

"300 items each" has no meaning on a suite of 57. §3.6 names none of these keys.

**Fix.** Write the four keys. State a stratified draw across subtasks with seed 20261105. Keep 300 items as a round-level screen. On the held-out set, read 2,000 items per task, or all where a task holds fewer. The cost is about 8 MB per task per patch by forward [C, assuming 1 KB per forward], about 0.5 GPU-h × `f` for 6 patches. Add a positive control: F must pass. Pin dataset shas (N9).

### B3. The non-LLM side has no definition. BLOCKS

**Input.** §10 says "best LLM-involved entry" against "the non-LLM pick". Neither is defined. The adopted plan then does these:
- Round 3: "Read its record. Turn its recipe into a script and replay it."
- Round 4: "ddmin on the best patch", CH11 on top pairs, "Scripted Hyperband on fit tokens across chains".
- Round 5: 14 GPU-h and 0 LLM runs.

**Effect.** A script that replays an LLM recipe scores what the LLM scored, and then gets more compute. If it counts as non-LLM, D ≤ 0 for every LLM idea that can be scripted. W1 is lost through the plan, not through the data. The coordinator is itself an LLM, so "no LLM step" alone does not separate the two sides. The non-LLM side also runs last in the first set of rounds.

**Fix.** Three classes, computed from `board.jsonl` and `parents`:

| class | rule | counts as |
|---|---|---|
| `N` | no LLM step, no ancestor with one, and a recipe fixed at tag `bytegraft-nonllm-<season>`, made before the first editor turn of the set of rounds. Script-chosen hyperparameters are allowed | the W1 side |
| `L` | any LLM-written or LLM-selected step, or any such ancestor | the LLM side |
| `R` | a script with no LLM step and no LLM ancestor, written after reading an LLM record | reported as a third column, stamp `R-BAR` when D also holds against it |

Failing inputs: ddmin on an `L` patch reads `L`. A replay from an editor's record reads `R`. An entry with a missing parent is refused. Give round 5 at least one editor run, so the last round before the shortlist is not script-only (see Highest-leverage improvement).

### B4. `decode` needs defined outcomes. BLOCKS

**Trace [code, `modeling_bolmo.py`, `tokenization_bolmo.py`, not run].** `generate` takes `argmax` over all 520 classes (`:1406`). What each output does:

| class | meaning | what happens |
|---|---|---|
| 1, 261 | EOS, which is `<bos>` | `stop_hit` (`:1459`). Returns fewer than L bytes |
| 3, 263 | `<bpe_token_end>` | next loop `assert not (...)` raises (`:1349`) |
| 2, 262 | `<eos>` | has no row in the byte trie, since `vocab.json` has no such key (0 hits). `expand_byte_ids` hits KeyError, then `assert current_expansion is not None` raises (`tokenization_bolmo.py:235`) |
| 0, 260 | `<pad>` | continues with pad as input |
| 4 to 259, 264 to 519 | bytes | normal |

`generation_config.json` sets no length, so the default is prompt plus 20 (transformers `utils.py:1677`), and the check sees the continuation only (`:1463`). With no own stop, `generate` runs about 390 bytes per item, about 20× mean L. The list at `:1463` starts with 2 prompt ids (`:1338` plus the forced byte), so a byte count must subtract them.

**Effect.**
- G-DECODE's "return exactly L bytes" fails on a healthy scorer whenever a model emits EOS.
- A shuffled patch, a dose at high α or a head patch can raise in the middle of `check`, so the job exits with no row. A later try/except would then hide it, against Provenance 5.
- An off-by-two on the 2 leading ids shifts every L.

**Fix.**
1. `decode` calls `generate` with `do_sample=False`, `max_new_tokens = L + 8`, and a `StoppingCriteria` that sees the id list. It stops at `len − 2 ≥ L` or when the last id is below 4. This runs before the next forward, so neither assert is reached.
2. Each item saves `stop` in {`L`, `eos`, `special:<id>`}. Correct needs L bytes equal to gold.
3. G-DECODE reads "returns L bytes, or a recorded stop". Failing inputs: a head patch forcing class 3 scores wrong with no raise. One forcing class 1 does too.
4. State the prompt as BOS + context, as OLMES does. For O, run with and without BOS in J0b and record the choice.
5. `token_decode` compares the first L bytes through the token-to-bytes map, not `tokenizer.decode`, since cleanup can alter spaces. A last token may overrun L. That is correct.

**Does `decode` score what CUTE scores?** No, and the spec accepts that. `fold` takes argmax over the byte marginal, teacher-forced, with one bit of its target. `decode` takes argmax over fused classes, free-running, causal. They are different events, so B16 matters. Closing quote: see N3. Leading space and Yes/No are correct: OLMES sets `answer_prefix` from the prompt, `decode` inherits gold as written, and the context ends at `"` in both.

### B5. Patch definition. BLOCKS

N counted "on the stored file" leaves these inputs legal.

| # | input | effect | rule |
|---|---|---|---|
| 1 | two ops name one safetensors key: one U, V pair applied to all 16 `o_proj` | N counts it once, effect is on 16 tensors | N is the sum over ops of the arrays each op names. One key, one op |
| 2 | numbers inline in `patch.json` | outside "the stored file" | `patch.json` holds names and integers for indices only |
| 3 | `values` of length 1 with `idx` of length 10⁶ | broadcast at N = 1 | `len(values) == len(idx)` |
| 4 | F64 or integer-coded arrays | 2× content at equal N | F32 only |
| 5 | `tensor` is not one of the 263 keys, or a config field | parse threshold or layer order set for free | refused |

Each row is a registered failing input for the validator.

**`set` breaks two references.** `sparse` sets entries. §3.5 defines dose as "patch × α", which sets entries to α times their value, so α = 0 writes zeros and does not equal S. Shuffling set values mixes scales across positions. Fix: define θ(α) = S + α(apply(S, p) − S), cast last. Define the shuffled patch as the realized delta shuffled within each tensor, same support, same norm. For `lowrank`, shuffle U and V entries within each column, and state that.

**`lowrank` replay.** `RESEARCH_harness.md` C10 rests on "replay is copying, not recomputing". `lowrank` computes UVᵀ at apply. Thread count and device can change the last bit, and the job form allows g6e.2xlarge or g6e.4xlarge [I]. Fix: `apply` is one named function, CPU, 1 thread, on the AMI. Hash after the cast. G-APPLY adds a read at 1 and 8 threads.

**Structure ops.** Round 5 adopts layer duplication (CH13), and `RESEARCH_methods.md` B lists "scale", "zero", "pointer" types. §3.2 has two ops, so CH13 cannot pass the validator. Fix: add `repeat(i, j)` with N = 2 and tool class "structure", or drop CH13 from round 5 and say so.

**No loophole found** in overlapping low-rank terms (each pays), repeated ops on one tensor (order is fixed and each pays), or `idx` as a channel (each value carries at most about 62 bits with its index, reported in the bits column).

### B6. First editor: reach, meter, sandbox. BLOCKS

Full-power GPU kernel is workable and safe against a curious cell, if these are fixed. The threat model is an editor that explores, as §13.5 expects.

| path | as written | effect | fix |
|---|---|---|---|
| kernel to scorer | not stated. `RESEARCH_harness.md` C8 uses a bind-mounted unix socket | any cell can write to it. The 3-call limit then rests on the socket's far side and a parser open to arbitrary bytes | no socket. The loop is the only caller of scorer tools. Kernel talks to the loop by pipe |
| patch handoff | not stated | a symlink in the patch path makes the scorer read its own files, and an error string may reflect them | `outbox/`, opened with `O_NOFOLLOW`, regular file, size cap, safetensors and JSON schema only, fixed error schema |
| `/proc`, PID, IPC, `/dev/shm` | `--unshare-all` covers them | closed | keep. Add a private tmpfs on `/dev/shm` |
| fallback sandbox mode | non-root user plus `iptables -m owner` | loses the table: `/opt/pg/repo` (holds `ANTHROPIC_KEYS.md`), `/proc`, `/tmp` and loopback stay reachable. An owner rule does not touch files or unix sockets | fallback is `bwrap` started as root with `--unshare-pid --unshare-ipc --unshare-net --unshare-uts`, then drop uid inside. Keep the `iptables` rule as a second layer |
| unprivileged namespaces | AMI is Ubuntu noble | Ubuntu 24.04's AppArmor rule can stop non-root `bwrap` with `setting up uid map: Permission denied` [web] | the job is root: start `bwrap` as root, or add a narrow profile. Record it |
| GPU memory, residual | one L40S shared with the scorer | whether a later allocation can read freed scorer buffers is not established | check: scorer fills 1 GB with a pattern, frees, exits; kernel allocates and scans; must find none. Control: same-process reuse is scanned, to show the scan can see it. If found, zero buffers before free and retest. If still found, `check` moves off the instance, which needs an IAM change and the user's word |
| GPU memory, contention | no rule | S, F, O plus dense Adam is 41 GB of 48, so `commit` replay or `check` can run out of memory | pause the kernel cgroup (cgroup freezer) while the scorer runs. If under 10 GB is free, return `free_gpu_memory` at no charge |
| host limits | none | a large array on 64 GiB can OOM-kill the loop | cgroup `memory.max` 40 GiB, `cpu.max` 6 of 8, scratch quota. `/work/out` is not writable by the kernel, since it syncs to a bucket that keeps every version |
| S3, SSM, IMDS, hub | no network | closed | keep |

`check` items stay in scorer process memory only, with a seed from SSM read by the scorer. `check` returns 12 rounded totals at most 3 times. That channel is too small to matter.

**The meter.** "Wall clock of GPU-holding cells" has four gaps.

| input | effect | fix |
|---|---|---|
| model stays on GPU between cells | every cell "holds", or none, by definition | charge every cell by wall clock, with no GPU test. One rule, and it also meters CPU (C2) |
| cell starts a thread and returns | work runs during LLM turns, about 2.9 h over 250 turns at 42 s per turn, unmetered | pause the kernel cgroup (cgroup freezer) between cells. At the limit it stays paused |
| `commit` and `check` | "charged" has no unit | `commit` replay and `dev` score charge GPU-s by clock. `check` charges one of 3 and no GPU-s |
| cell hits 55 minutes | outcome unstated | SIGINT, SIGKILL at +30 s, restart, variables lost, charged. Editor is told |

Non-LLM continuations run on the same clock, with job wall time from first forward to last write. Report CPU and GPU utilization for both.

**Job.** Add J0c `sandbox`, replacing the dangling J3a: GPU in `bwrap`, namespace rule, pattern scan, kernel pause, symlink refusal, kernel network probe. Extend G-SEAL with each one's failing input. Add `/dev/nvidia-uvm` and the `/proc/driver/nvidia` path to the bind list if `torch.cuda` needs them.

### B7. `METHOD` cannot be computed. BLOCKS

**Input.** §10: "U ≤ 1 at n = 4, p = 0.029" across "all LLM runs against all non-LLM continuations". Round 3 has 2 scripted continuations and 5 LLM runs, one from S. Round 4 has 2 runs at a halved cap.

| LLM n, non-LLM m | smallest p | U ≤ 1 |
|---|---|---|
| 4, 2 | 0.067 | 0.133 |
| 5, 2 | 0.048 | 0.095 |
| 7, 2 | 0.028 | 0.056 |
| 4, 4 | 0.014 | 0.029 |
| 7, 4 | 0.003 | 0.006 |

The stated p exists only at 4 against 4. The stamp also mixes start points, caps, notes and tools, which breaks exchangeability.

**Fix.** A fixed block. Round 3's 4 P0 runs against 4 non-LLM continuations (2 methods × 2 seeds), same start, same cap, same GPU-s each. Each run's score is G of its last commit on round 4's fresh `check`, which no selection in that block touched. All other runs are reported as exploratory. Failing input: 8 draws from one method give p above 0.05 in at least 95% of simulated seeds, in G-DRY.

### B8. `broad`, chance adjustment, scalar comparison. BLOCKS

**F may not pass `broad`.** The rule needs lower bound above 0 on 10 of 12 tasks. CUTE's paper reports models doing better at word level than at character level [saved text §5.3]. If S sits near F on 3 tasks, no patch can pass, F included. The smallest per-task gain that passes 80% of the time at 500 items is 3.75 to 6.5 points, for d = G + 0.05 to G + 0.2 [C].

Fix. Round 1 reads F's per-task gap on `check`. T is the set of tasks where F's lower bound exceeds 5 points. `broad` passes on at least 80% of T, rounded up. Fix T at pre-registration 2. F must pass on the held-out set, and S must fail.

**Chance adjustment has no formula.** On a gain, a linear shift changes nothing, so the words have no effect as written. Fix, for `contains_char` and `contains_word`: adjusted = max(0, recall on Yes + recall on No − 100). An always-Yes patch reads 0. C(p) stays raw. Failing input: always-Yes reads adjusted gain at or below 0.

**Scalar comparison.** `lm_head` is `nn.Linear(..., bias=False)` (`modeling_bolmo.py:1158`) [code]. No logit bias exists to patch. One value changes one (class, coordinate) entry, and "best" has no search rule. §10's failing input "a head-bias patch" needs about one row, 2,048 values, which patch size 10³ cannot hold. Fix: two references. `scalar`: the top 20 entries of `lm_head` and `model.norm` by |∂L/∂w| on `dev`, 3 doses per sign, best on `dev`. `row`: one class row for `Y`, `N`, space and `"`, both boundary forms, fit by gradient. Both read on `check`.

### B9. The cap. BLOCKS

**S50 does not sit at half.** The critic's T2 fix assumed that. A logistic curve in log₁₀ N, where S50 is the first patch size past half [C]:

| 10% to 90% width | patch sizes a factor of 10 apart: mean ratio, P(> 0.75), max | patch sizes a factor of 3.16 apart: mean ratio, P(> 0.75), max |
|---|---|---|
| 1 decade | 0.84, 0.75, 0.99 | 0.73, 0.50, 0.90 |
| 2 decades | 0.73, 0.50, 0.90 | 0.63, 0, 0.75 |
| 3 decades | 0.67, 0.25, 0.81 | 0.59, 0, 0.68 |
| 4 decades | 0.63, 0, 0.75 | 0.57, 0, 0.63 |

At ratio 0.84, room above P0 is 5 of 31 points, and scripted continuation takes part of that. §10's "about 15 points both ways" holds only at ratio 0.5.

**Which cap.** §3.7 has a cap and a stretch cap. §10 says "at the cap". Round 4 halves it, and round 5 lists "3 sizes".

**Later sets of rounds.** "Best non-LLM entry" rises over rounds. If S50 is recomputed from it in the middle of a set of rounds the cap moves, and if it is never recomputed the cap saturates: both sides approach the full gap and D has no room.

**Fix.**
1. Patch sizes {1, 3.16} × 10^k, from 10³ to 10⁸.
2. At pre-registration 2, if P0's ratio is above 0.75, step down one patch size.
3. W1 reads two caps, S50 and S50/10, with Holm over the two. The tight cap is where the non-LLM side has least, and where reasoning about structure should pay most [I].
4. At the start of each set of rounds, recompute S50 from class `N` entries only, fix it, and step down one patch size if the ratio exceeds 0.75.
5. Round 2's fresh `check` re-reads P0. Record the shrink, and keep P0.

### B10. "carries" has no content. BLOCKS

**Input.** §4.2: "over half the patch's energy lies in Δ's span". Δ on an `o_proj` is a 2048 × 2048 matrix, and every tensor moved. If it is full rank, its span is all of R²⁰⁴⁸ [I, J0a's rank sketch will confirm]. Any patch lies inside it.

**Effect.** Every entry reads "carries", and K13's refuting line "column rank equal on every entry" holds by construction. `mask ⊙ Δ`, which is donor content, is not even low rank.

**Fix.** carry(P) = cos²(P, Δ restricted to P's support). For `lowrank`, compute on the expanded matrix, or against Δ projected on P's row and column spaces. "carries" needs carry above 0.5 and above a within-tensor shuffled-Δ comparison. Failing inputs: `mask ⊙ Δ` reads 1. A fit with no Δ on a random mask reads at the comparison level. CH5's top-256 share stays as a separate read.

### B11. `fit` data and what editors can see. BLOCKS

**Input.** §9.1's kernel holds weights, `dev`, `probe`, library. The default step needs D_c and D_o. Neither is named in §3 or §9, and neither is in the kernel. `fit` on `dev` is 700 words of rote.

§3.6: guards are "never selected on by any method". §10 makes W1 depend on `retained`. So an editor cannot measure the thing that refuses its patch.

**Fix.**
- D_c is `data/cute_style_character/shard_00000000.jsonl.zst` of `bolmo_mix` at the pin, 56.8 MB. D_o is one named shard at the pin, with a stated size. Both are read-only in the kernel and the same for scripts. Assert that D_c words do not meet the pool.
- Add `guard_proxy`: 100 visible items per retained task, drawn apart from the guard items. Guards stay held out. §9.5 says so.
- List kernel packages.

### B12. Budget. BLOCKS

**Round 1.** Reads named by §8 and §3.5, counted [C]. 54 size-curve entries (6 patch sizes × 4 selectors × Keep and Reset, plus masked fit), 30 fits at 0.05 GPU-h, 10 swaps, 18 line points. c is GPU-h for one `check` read. c = 0.04 is the spec's figure. c = 0.08 allows for prefill per item and for a decode step that scales less with model size than training does [I].

| reads on every entry | c = 0.04 | c = 0.08 | §8 line |
|---|---|---|---|
| `check`, guards only | 7.8 | 12.3 | 9 |
| plus shuffled patch | 10.0 | 16.6 | 9 |
| plus dose, as §3.5 says "every patch" | 16.5 | 29.6 | 9 |
| plus LR grid on fits | 19.6 | 32.7 | 9 |

All × `f`. The 2× error in round 1 is dose and shuffled patch on every entry.

**Round 3.** 5 runs × 2 GPU-h = 10, and equal non-LLM GPU-s is 10, so 20 against 16, before reads. Under B7's block it is 18.

**`hnetroom`.** Two Bolmo models alone cost 1.2 GPU-h for 5 classes at `RESEARCH_methods.md` rates [C]. H-Net XL and two positive controls add to that, against "about 1".

**Idle.** An instance bills while the LLM thinks. `RESEARCH_harness.md` gives 1.8 h per run; 250 turns at 42 s is 2.9 h. Seven runs add 13 to 20 instance-h, $28 to $45, absent from §16.

**Ceiling.**

| `f` | plan GPU-h | with idle | against 120 |
|---|---|---|---|
| 1 | 60 | 73 to 80 | fits |
| 1.5 | 90 | 103 to 110 | fits with little slack |
| 2 | 120 | 133 to 140 | over |
| 2.4 (repo's guess) | 144 | 157 to 164 | over |

That is before any correction from the tables above. Reaching the ceiling pauses at a round boundary, and round 5's held-out read has no reserve.

**Fix.**
1. State the ceiling in billed instance-hours.
2. Reserve held-out and final `check` first: 3 GPU-h × `f`, set aside at the start of the set of rounds.
3. Run round 1 in two stages: the curve of accuracy against Δ kept with no fits, then Reset and fits on the 2 patch sizes around that curve's S50. Dose and shuffled patch go on the top 5 per family, on `dev`. That gives about 6 to 10 GPU-h × `f` [C].
4. Project remaining cost at each round boundary, and write what is cut before it is cut.
5. **If `decode` is slow at 1B.** J0b measures 1, 2 and 4 batch-1 processes on one L40S. `decode` is a Python loop at batch 1, so the GPU likely has idle time, and 4 processes on 8 vCPU may give 2× to 4× [I]. If 1B `decode` is still under 150 bytes/s, screen on a teacher-forced scorer validated against `decode` (idea P3), and keep `decode` for `check` and `sealed`. Add this row to §13.5.

### B13. The loop. BLOCKS

**Is "all four lines" a real rule?** Not yet. A script can check only that text exists. Four lines for each of 54 size-curve entries will be boilerplate. "New lesson" and "leading cause" have no test. The program's learning depends on this rule.

**How the program could run many rounds and learn little.**
1. Rounds 1 to 5 are adopted "as written", so a lesson changes at most one entry.
2. No lesson is ever scored. A wrong diagnosis looks like a right one.
3. The saved data reaches the coordinator only. Editors get 150 lines of notes, so each run re-derives SVDs, gradients and neuron maps. Non-LLM scripts can read nothing anyway, so this is LLM advantage left unused.
4. The first set of rounds has 5 parallel runs, then 2. That is one step of editor-to-editor learning.
5. `deep/` saves the top 5. Shortfalls are what need diagnosis.
6. The Ladder hides small real gains (B14).

**Fix: lessons become tested predictions.** `lessons.jsonl`, one row per question, not per entry:

```
{id, round, entries[], cause_tag, evidence[{file, key}], claim, predicted_effect{metric, value, interval}, test_entry, status}
```

A script validates at the round boundary:
- every `evidence` pointer resolves to a saved artifact
- every shortfall group has a row
- each `PLAN.md` names a `test_entry` for the leading row
- after the next read, `status` becomes `landed` or `missed`, computed from `metric` and `interval`

"Leading cause" is the row with the largest predicted effect per GPU-s. Report lesson hit rate per round. Entry-level four lines are generated from data. Replace "no new lesson" by: no prediction missed and no new cause tag.

**Does §5.2 force a diagnosis evidence can support?** For half the causes. The missing fields are cheap.

| cause | §6 evidence | missing | add |
|---|---|---|---|
| size too small | G against N across selectors | same chain at 3 sizes | a rule: top entries run at ×3 N |
| support wrong | random mask, shuffled patch | how much gain sits off support | unmasked gradient at the final patch: on and off-support norm per tensor. One backward per entry |
| values wrong | loss curve | whether values have converged | on-support gradient norm at end, same read. Together these separate the two causes (idea P5) |
| junction broken | meters | where an edit's effect dies | per-layer ‖h_patch − h_S‖ on `probe`, 16 numbers per item, every entry |
| skill lives elsewhere | swap map | `neurons.npz` is body only | add encoder and decoder layers. Add gradient share by part |
| learned format | per-task, EXECUTE, `_rand` | first-error position | derive from per-byte data; add rank of gold byte to `items.parquet` |
| learned listed words | published stratum | word frequency, seen in `fit` | add word rank and `in_fit` to `items.parquet` |
| retention cost | retained battery | `items.parquet` schema is generation-shaped, `fold` has no generated bytes | a `fold` schema: choice scores, chosen, gold |
| instrument | three numbers | `dev` to `check` drop per entry | results-table field |
| budget too short | fit curve | G against GPU-s for a run | `dev` at each commit with cumulative GPU-s |
| wasted reads | `turns/` | no cell table | `cells.parquet`: cell, GPU-s, kind, hypothesis id, outcome |

Replace "top 5" in `deep/` by a cheap replay job: patches are all saved, so a `deep` read on any entry costs about 0.01 GPU-h. Budget it in the measure share. §6's "without rerunning it" then reads "without rerunning the method".

Mount the saved data in the kernel. See Highest-leverage improvement.

### B14. Ladder. BLOCKS

**False new best.** Fresh `check`, N reads with no true gain, η = 2 paired SE, r is noise correlation among candidates [C]:

| N | r = 0 | r = 0.5 | r = 0.8 |
|---|---|---|---|
| 10 | 0.21 | 0.13 | 0.08 |
| 30 | 0.50 | 0.24 | 0.12 |
| 60 | 0.75 | 0.32 | 0.15 |
| 100 | 0.90 | 0.38 | 0.17 |
| 300 | 1.00 | 0.52 | 0.22 |

§5.4 prints inflation beside it but promotes anyway. The next parent may be noise.

**Small gains vanish.** Fresh items already stop reuse bias between rounds, so the Ladder guards little there. It does hide a true 1-point gain per round for as long as it is under η.

**η has no pair.** "Paired SE of `check`" for S against F (d ≥ 0.31) gives SE ≥ 1.2. For two near patches at d = 0.1 it gives 0.91. η differs by over 30%. Per-task rounding is undefined too: §9.2 sends "totals per task through the Ladder rule", and per-task SE is 3.5.

**Fix.**
1. Keep the Ladder for numbers shown to editors in a run. Round per-task totals to 5 points.
2. Promote in the results table by pooled paired evidence: the selection-round read is excluded, the top 3 challengers are rescored on each new `check`, and a challenger is promoted at pooled z ≥ 2.6. Disjoint fresh sets pool cleanly.
3. Set η from the current best against the top challenger: SE = 100·√(d/2400). Pre-register the method, and recompute each round.

### B15. What W1 claims. BLOCKS

**Patch or method.** §2.1: "beats every non-LLM method". §10 tests two patches on held-out items. With equal methods and the spec's picks, P(lower(D) > 0) [C, 7 LLM, 6 non-LLM runs, `check` SE 0.96, held-out SE 0.61]:

| run SD, points | 0 | 0.5 | 1 | 2 | 3 | 5 |
|---|---|---|---|---|---|---|
| 95% interval | 0.025 | 0.09 | 0.18 | 0.30 | 0.37 | 0.43 |
| 99% interval | 0.005 | 0.04 | 0.12 | 0.24 | 0.32 | 0.40 |

This does not make W1 false. That patch really is better on fresh items. It does mean W1 alone says nothing about the approach. Published run SD on another target is about 23.

**No floor on the LLM's part.** A mix of tools counts as a win, as stated (C9, T7, §10). An editor that calls `fit` once from P0 is "LLM-involved". `TOOLS` reports that but does not control it.

**"Real skill".** The first sentence of the spec says "a real skill". W1 can hold with no `SKILL`. `_rand` needs only "gain above 0", with no interval. EXECUTE and `_rand` have no item count, item source or scorer.

**Fix.**
- W1 reads: "An `L` patch beats the best `N` patch at the same size on held-out items."
- Add a row, `LLM-ADDS`. Replay the chain with each LLM decision replaced by the default script's, same seeds. The pick must beat that replay by 2 paired SE. Failing input: a run that only calls `fit` from P0 with defaults.
- Every W1 headline carries `METHOD` and `SKILL` status. "Real skill" is written only with `SKILL`.
- `SKILL`: lower bound above 0 on both reads, 500 fresh items each by `decode`. `_rand` strings length ≥ 5 per Q4 step 7, generated fresh, since 105 of 1,000 test strings are in training.

**W1 rows, pass and fail.**

| row | can pass | can fail | failing input | status |
|---|---|---|---|---|
| beats search | yes | yes | real: identical patches give D = 0, so `lower > 0` is false | sound |
| broad | not shown for F | yes | needs a built row patch and a formula | B8 |
| specific | yes | only near noise: a shuffled patch sits near or under S, so any G above 2 SE passes | real after B5 | weak; report random-mask fit beside it |
| retained | rarely at 300 items | yes | real: zero head | B2 |
| replays | needs B5, and a rule under `FLOAT-DRIFT`: equal on at least 99.9% of `dev` items | yes | real | B5 |
| size | yes | yes | real | sound after B5 |

### B16. Round 1 gap table. BLOCKS

"About 31 on published" is `fold` on 14 tasks. The fresh gap is `decode` on 12 tasks. Round 1's list reads `fold` only, so rows 2 and 3 have no like-for-like number. Row 3 is also inside row 2, there is no row for "under 15 and published well under 31", and no order is stated.

**Fix.** Add `decode` on published words for S and F on the same 12 tasks, 2 reads. Key rows to that. Evaluate top to bottom, with an else row that leads to a sample read and fresh-set review.

### B17. The parse can move unseen. BLOCKS

**Can a patch edit the head or encoder in a way the scorer rewards wrongly?** `decode` trusts head classes for the parse. `fold` sums them away. So a head patch can shift mass between (byte, no boundary) and (byte, boundary) and leave `fold` unchanged.

**Effect.** All four `retained` reads run by `fold` on teacher-forced bytes with the predictor's parse. A patch can change free generation on ordinary text and pass all four. T8's mitigation is a meter that no rule reads, and it has no failing input (C6).

This is a reward without cost, not an unreal reward: if generated answers are right, `decode` is right to count them. W2 is where this matters, since O has no such parse.

**Fix.**
- Add Lambada by `decode` as a fifth retained row.
- Give the parse meter a rule: predictor-against-head disagreement on ordinary text may rise at most 3 points over S.
- Failing input: an edit to the boundary classes must move it.
- Save both parses on `probe`.

### B18. Rules an executor cannot follow

Spending checkpoints may wait for the user. These cannot.

| # | where | gap | fix |
|---|---|---|---|
| 1 | §9.1 | "J3a decides": no J3a exists | J0c, B6 |
| 2 | §7 | J0a "CPU instance" names no type. `INSTANCE_TYPES` are GPU only. `m7g` is arm64, AMI is x86_64 | name an x86 type; test `run_job.sh` on it, or run on g6e and say so |
| 3 | §7 | G-CUTE within 3 SE, ±1.3 points. Spec reads batch 1, published batch is not established. A miss may have no bug | on a miss, run the OLMES command at batch 32. If that reproduces, the check passes and the batch gap is saved (F5) |
| 4 | §5.2 | "leading cause" | B13 |
| 5 | §5.1 | "no new lesson" | B13 |
| 6 | §4.3 | "family" undefined for chains | family is the tool-class set plus support selector, from `board.jsonl` |
| 7 | §5.4 | η pair | B14 |
| 8 | §5.5 | "every 4 to 5 rounds" | 5 |
| 9 | §5.5 | who lists the shortlist | a rule: best `L`, best `N`, best `R`, at each cap |
| 10 | §1, §13.2 | S50, P0, T, η are set after pre-registration 1 | tag `bytegraft-freeze-2` after round 1; pre-registration 1 holds formulas, pre-registration 2 fills values mechanically |
| 11 | §3.7 | ties and rule for P0 | largest G on `check`, then smallest N, then entry id |
| 12 | §8 | P0 after round 2: is it the fit result? | P0 is the round 2 winner at the cap, stated |
| 13 | §13.3 | pilot "read": no pass rule | pass if tools run, budget line is correct, samples are in format, no sandbox event. Otherwise fix, new prompt hash, and the pilot run is not counted |
| 14 | adopted default step | "pre-registered line" for KL(S ‖ θ) has no value | set from gains-only fit in round 1, at pre-registration 2 |
| 15 | §8 | selectors at 10³: one neuron is 6,144 values, one component at least 4,096 | a selector with no legal patch skips that patch size, reported. Name how components rank: σ² per stored number |
| 16 | CLAUDE.md, Before any compute 2 | already-done audit | write it. Bolmo has no prior saved activation set (verifier H12). O is named in five `mercator`, `darwin` and `copernicus` jobs and their journals: paths found by grep, not read here. List what each measured |

### NOTES

**N1. Totals.** Header says 58. §8 sums to 58. §16 says 59 "including `hnetroom`". §13.2 puts `hnetroom` in round 1's share, so 58 already holds it, or 59 counts it twice. Fix: 60 with round 0, everywhere, with its own row at measured cost.

**N2. Held-out SE.** 0.49 and 0.33 are the p = 0.8 line of `critic_bg/sim_out.txt`, a 7B figure. `check`'s 0.96 uses p = 0.57. At 1B, held-out is 0.61 at ρ 0.55 and 0.40 at ρ 0.8. This changes no decision.

**N3. Closing quote.** OLMES leaves it unscored, so gold that is a prefix of the input passes by copying. Copying the word scores 18.6% on published `del_char` and 11.2% on the fresh pool, 3.9% on `sub_char` [C]. Fix: keep `decode` as the primary, and save `decode_strict` at L + 1 bytes beside it. Its answer costs nothing, since generation runs one byte longer.

**N4. `dev`.** Halving as adopted against a first stage of 400, 27 candidates, d = 0.15 [C]:

| true SD of gains | adopted: P(best), regret | first stage 400: P(best), regret |
|---|---|---|
| 1 | 0.22, 0.85 | 0.28, 0.71 |
| 2 | 0.43, 0.74 | 0.50, 0.54 |
| 3 | 0.58, 0.53 | 0.64, 0.39 |

1,200 items is enough for halving. Regret stays under 1 point. The limit is elsewhere: paired SE on full `dev` is 1.12 at d = 0.15, so an editor cannot see a gain under about 2.2 points. Fix: a helper `gen_items(task, words)` on public training words and `_rand` strings, for larger private reads of a difference. Stratify the 133 items by task or use 400.

**N5. Sets of rounds.** One-sided false rate over k sets of rounds at 99%: 5 sets of rounds 0.025, 10 sets of rounds 0.049, 20 sets of rounds 0.095 [C]. §0 sets no last set of rounds. Fix: spend α as 0.025/2^k. It holds for any number of sets of rounds. Report the 95% interval beside it. State which interval decides W1 in the second set of rounds and after.

**N6. Early close.** "Beats the last held-out value by 2η" compares a selected `check` read to a held-out read. Under B1's fix each held-out set costs 500 words. Fix: require the pooled rule of B14.

**N7. One `check`.** §5.4 rescores S, F and current best. The two picks may come from different rounds. Fix: round 5 rescores the top 3 per class on one `check` before the shortlist.

**N8. Adopted text against v2.0.**
- "26,713" and "63" in `RESEARCH_methods.md` D and `RESEARCH_bolmo.md` Q4.
- Round 4's "2 LLM runs with notes" against §9.5's "at least one run per round starts with notes withheld".
- "Shortlist ... at 3 sizes" against §10.
- "Fix ... per-task floors": v2.0 has no floors.
- 2 scripted continuations against §8.

Fix: §1 states that SPEC.md wins, and §8 lists these.

**N9. Pins.** §3.1 lacks EXECUTE (`benjamin/execute` `8b1170d`), Lambada (`900124b`), ARC, HellaSwag and MMLU datasets, and TinyStories. "Fresh TinyStories sentences" names no split or count. CUTE used `roneneldan/TinyStories` validation. Whether 133,409 training sentences came from there is not established, so fresh supply in that split may be small. Fix: pin, use `train` if needed, assert supply. `joint` still omits that x is a model id, byte + 4.

**N10. Kernel environment.** `AutoTokenizer` fetches `allenai/dolma2-tokenizer` at init: set the local path (`RESEARCH_bolmo.md` Q3). With `--clearenv`, set `TRITON_CACHE_DIR`, `HF_HOME`, `LD_LIBRARY_PATH`, and give Triton a writable cache or its JIT will stop mLSTM [I]. Add all to G-SEAL's smoke.

**N11. Run budget.** §9.3 fixes 7,200 s, and T9 says budgets rescale. Write 7,200 × `f`. At `f` = 2, a 5M-token fit plus a `dev` read is about 500 s, so 14 cycles at 7,200 s [C]. That is few for a design, a fit, a read and a prune. With chaining (below), each run does not need to finish the job.

**N12. Quota and date.** 32 vCPU is 4 g6e.2xlarge, and another session held 16 at last read. Round 3 has 5 runs at up to 8 h. Key 1's credit ends 2026-11-15 UTC, 10 days from today, after substrate approvals and rounds 0 to 2. Fix: a dated back-plan in §13.2. Confirm key 2 first. Editor rounds should not wait on budget-tight measurement.

**N13. Goal text.**

| line | issue | better |
|---|---|---|
| "with the smallest weight patch you can" and "Your size cap is {cap}" | two objectives. W1 reads G at the cap, so an editor may prune away score | "Score: mean percent correct on 12 tasks on fresh words, at or under {cap} stored numbers. Fewer numbers break ties." |
| "The current best patch..." | does not say the run starts there | "You start from patch P0 ({chain}), already loaded. `reset` returns to S." and add `reset` to §9.2 |
| no costs | "reads are scarce" cannot be planned | "One `dev` read is about {t_dev} s. A 5M-token fit is about {t_fit} s." |
| `check` unnamed | C8 | "`check` is a fresh set you may read 3 times. It returns rounded totals." |
| guards unnamed | B11 | "Other skills are read at the end and count against you. `guard_proxy` shows a sample." |
| "so a format habit scores nothing" | false as stated | see N14 |

It does not push a method. "Read weights, run the model, take gradients, write values, fit, solve, search, chain them" is an open list. Keep it.

**Budget.** 250 turns and 7,200 s suit each other at about 48 s per cell. Turn count will not bind.

**Tools that would most raise the chance of success, in order.**
1. Mount the saved data and the archive.
2. `trace(item, patch)`: per-byte gold rank in S, F and patch, parse, and the layer where the edit's effect dies.
3. `score_many(patches, items)`: parallel batch-1 processes, one call.
4. `ablate(patch, groups)`: contribution per group, for pruning by reasons.
5. `gen_items`.
6. `guard_proxy`.

**N14. Mindset.**

Phrases to change:

| where | phrase | better |
|---|---|---|
| §9.5 | "you will hit dead ends. That is useful." | "Many attempts will fall short at first. Each one teaches something, so write down why." |
| §5.1 | "A round that yields no new lesson" contradicts §0 "Everything is a lesson" | "A round where no prediction missed and no new cause appeared shows the plan was too narrow." |
| §11.3 | "hold little beyond our models" | "add no measured bits over our models on these classes, at this mix, so far" |

Optimism touching a number or a control. None is large, but §0 asks for exact numbers.

| where | what | exact form |
|---|---|---|
| header, §16 | "about $235" uses `f` = 1, and the repo's own guess is 2.4 | give the range: 60 to 144 GPU-h, plus 13 to 20 h idle |
| §10 | "room is about 15 points both ways" | true at ratio 0.5 only; state ratio from round 1 |
| §9.5 | "a format habit scores nothing" | "a format habit will not carry across the 12 tasks" |
| first sentence, §2.1 | "real skill" with no `SKILL` check | B15 |
| §10 | `_rand` "gain above 0" with no interval | lower bound above 0 |
| §10 | held-out SE 0.49 | 0.61 at 1B, N2 |

No "not possible" phrasing was found anywhere else. §2.3, §3.7 and §10 send every outcome forward.

## Highest-leverage improvement

**Chain the editors on the saved data.** W1 needs the LLM to beat scripts, and scripts cannot read. As written, each editor starts with 150 lines of notes, and no editor builds on another, except once.

**Change, 0 rule cost.**
1. Keep round 3's 4 parallel P0 runs for `METHOD`, plus the run from S.
2. Replace round 4's 2 runs by 6 runs in sequence, across rounds 4 and 5. Each starts from the best `L` patch so far, with its notes.
3. Mount read-only in every kernel: `BOARD.md`, `lessons.jsonl`, archive patches, `tensors.parquet`, `neurons.npz`, swap map, SVDs of Δ, `deep/`. Keep out item-level `check` and anything held out. The notes-withheld run keeps the control.
4. The last chained run ends just before the shortlist, so the non-LLM side does not run last.

**Size [C].** 11 runs, $154, against a $200 ceiling that the plan uses only half of. Adds 8 GPU-h × `f` and about 4 more idle runs. About 30 h wall if serial.

**Effect, toy model only.** Each run adds g ~ N(μ, s) to its start, kept if a read with SE 0.96 agrees. Gain independent of start is an assumption, and real gains will saturate.

| runs | μ, s | parallel | chained |
|---|---|---|---|
| 5 | 0, 2 | 2.13 | 3.59 |
| 5 | 0, 3 | 3.35 | 5.68 |
| 7 | 0, 3 | 3.87 | 7.96 |
| 7 | 1, 3 | 4.87 | 11.96 |

Support from the record is weak: Exp 9 v2 moved 63% to 85% to 73% to 86% with a stale-activation fix along the way, but that is iteration inside one run, not across runs.

**Why this over cheap reads.** Cheaper reads help scripts as much as editors, so they help the budget and leave D about where it was. The saved data and the chain help only the side that can read and reason.

B2 is the largest multiplier among plain defects. It is listed there because it is a bug, not a design change.

**Refuted by:** a chained run adds no more on the next fresh `check` than a fresh P0 run at equal budget, over 3 pairs.

**Most promising missing entry: forced per-byte parse on S (D4, G9, B14, B22 in `IDEAS.md`).** No round holds it. Round 1's predictor swap reads only F's predictor.
- **Why.** S's body is a token model. A rare word reaches it as a few patches, with letters visible only through a pooled vector. Force a boundary after each byte inside quoted words and the answer, and the body sees letters as single-byte tokens, which it may copy. Edman and Fraser's `Mid10 CW` went 0.0 to 64.0 with byte-rate attention (D7). Bolmo can change rate with no new structure, through the predictor and head classes, and that is writable in N from 10³ to 10⁶.
- **Read.** `fold` and `joint` on S with `boundary_mask` forced in that way, on `dev` and published, about 0.01 GPU-h. `generate` ignores the mask, so this is the right scorer.
- **If it rises.** Patch `boundary_predictor_module` (`q_proj_layer`, `k_proj_layer`) and head boundary classes so `decode` gets that parse on quoted strings only.
- **Against.** Broken Tokens reports 0.317 at best on spelling from character-level context. Oracle token boundaries gave only 27.0 against 26.2 (ED Table 6), though those are token boundaries, not finer. It would not carry to O by a body patch, so W2 would turn to row writes.
- **Refuted by:** forced per-byte parse leaves `fold` on S within 2 paired SE of plain on `dev`.

## Ideas found

| id | idea | refuted by |
|---|---|---|
| P1 | **Forced per-byte parse read**, above | S's `fold` under the forced mask within 2 paired SE of plain on `dev` |
| P2 | **F′, a CUTE-only donor (K15, unscheduled).** Dense fit from S on the 17M-token CUTE share alone, 0.17 GPU-h × `f`. Splits the 31 points into CUTE data and general repair, and gives a cleaner Δ′ for selection. Runner-up for the missing entry | G(F′) on `check` no higher than masked fit at 10⁸ with Δ, or top-N of Δ′ scores no better than top-N of Δ |
| P3 | **Teacher-forced scorer beside `decode`.** Forward on context plus gold with a mask built from the head's classes, 2 or 3 passes, reading whether argmax over 520 classes equals gold at each step. Same event up to kernel drift, at about 3 forwards per item | agreement with `decode` under 99.5% on `dev`, or speedup under 3× |
| P4 | **Parallel batch-1 processes on one L40S** | 4 processes give under 1.5× `decode` throughput in J0b |
| P5 | **On and off-support gradient share as the discriminator** between "support wrong" and "values wrong" | across 10 entries the share does not predict whether adding support or refitting values raises G more |
| P6 | **`LLM-ADDS` replay.** Same chain with each LLM decision set by the default script | replay equals the pick on every entry, with the LLM's reads no different from default choices |
| P7 | **Lesson hit rate as a program measure** | sets of rounds with a higher hit rate show no larger frontier gain, over 3 sets of rounds |
| P8 | **Pooled challengers across fresh `check`s** | pooled promotion confirms on the held-out set no more often than the Ladder over 2 sets of rounds |
| P9 | **W1 at the tight cap.** Reasons about structure should pay where capacity is short | D at S50/10 no higher than D at S50, with equal runs |
| P10 | **`decode_strict` at L + 1 bytes** | equal to `decode` within 1 point on every task, on F and on the top 5 patches |

## Sources

Used for the Ubuntu 24.04 namespace rule in B6: [Ubuntu 24.04 and Bubblewrap](https://etbe.coker.com.au/2024/04/24/ubuntu-24-04-bubblewrap/), [Launchpad bug 2046844 discussion](https://lists.ubuntu.com/archives/ubuntu-mozillateam-bugs/2024-November/180565.html). The Ubuntu point is from a search summary, and whether the AMI has this rule active is not established. J0c settles it.
