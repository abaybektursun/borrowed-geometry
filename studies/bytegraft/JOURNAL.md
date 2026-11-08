# BYTEGRAFT journal

One entry per milestone. Never backfilled. Numbers point to their artifact. Everything here is exploratory until a sealed read.

## 2026-11-05, build and first contact

**What changed.** User approved all substrate. Built core, harness and arms: 14,191 lines, dry runs 397 checks, 29 scenarios, 1,277 checks. Created roles `pg-bytegraft-editor-role`, `pg-bytegraft-seal-role`, bucket `pg-bytegraft-sealed-769063704696`, SSM `/pg-lineage/bytegraft/*`. Seeded S, F, O and the tokenizer at the pins. Baked `bake/bytegraft-venv-v1.tgz`, 4.28 GB, after 7 attempts, each naming one defect: hidden stderr, `CUDA_HOME` read by xlstm's unused sLSTM extension, pyarrow against numpy below 2, offline tokenizer, Python.h for Triton, apt update. GPU quota raise to 96 vCPU requested, case open.

**Smoke, `results/bytegraft/smoke/env/1`, `results/smoke_env_1/`.** All steps pass on real models: decode, G-IDENT `BITWISE`, G-APPLY at 1 and 8 threads, G-GRAD with `eval_tail_gradient` 0.0 as the code reading predicted, finite difference −0.260 against autograd −0.239, equal-patch batch gap 0.0019. Samples opened: inputs are as specified, outputs in format, scored quantity is what the model wrote.

**J0a, `results/smoke_ids_1/`.** `BODY=O`: S's body equals O's by hash on all 176 tensors. All three models have F32 masters. ‖Δ‖ 522. Median neuron ‖Δ(n)‖ 0.68, max 1.58.

**Speed.** `f` read 31 on the first measure, against an expected 1 to 2.4. Profile: expansion is not the cause. `decode` is about 230 module calls per byte, 80 bytes/s, CPU-bound. Forward rises from 3 KB/s at batch 1 to 22 KB/s at batch 64 on short rows. Stage 2's 166 KB/s used rows of 24,576 bytes. Long-row profile queued. A real `dev` read is about 3 minutes, which is close to plan. `fit` on short rows is the slow path.

**First look, `results/bytegraft/smoke/look/2`, `results/look_1/`, 60 items per task on published words.** Reproduction: `ffold` S 26.1, F 57.9 against published 26.2, 57.2 (14 tasks). `decode` S 24.9, F 55.0, O 22.8.

The gain is not where the name says. Word tasks: S 18.7, F 77.7, O 18.3. Character tasks: S 29.3, F 38.8, O 26.0. `contains_char`, `ins_char` and `swap_char` show no gain. Samples opened and matched across S, F, O: S and O copy the sentence, F performs the edit. `Tom was scared.` delete `was`: S ` Tom was sca`, O ` Tom was scared`, F ` Tom scared.`

**Lesson.** The skill is following a literal edit instruction on text. Calling it a character skill was wrong. It is a procedure: F spells words just outside its training list as well as words just inside, 68.0 and 68.0 (L3). Stage 1's 26 is close to O's 23, so the interface is not what S lacks.

**What this suggests next.** The skill sits at word level and needs no bytes, and S's body is O's, so W2 is far more reachable than assumed. Patch search should expect body or decoder. L2: multi-token words spell better than one-token words, S 26.7 against 14.7, F 64.7 against 50.0, so fresh-word scores will differ from published scores, as the common-sense review warned. S's bits per byte 1.25 against F's 1.05 on 24 Lambada passages: Stage 2 also repaired general language modelling, so Δ holds much more than this skill.

## 2026-11-06, coordination and rates

**Coordination.** J0c passes 20 of 20 at `results/bytegraft/smoke/sandbox/3`: route `userns`, with GPU, no network, no IMDS. T3 with the `script` backend passes at `results/bytegraft/smoke/t3/script_3`: real models, real sandbox, 10 turns, 1 `check`, 1 `commit`, replay and ladder through to `result.json`. Three bugs fell on the way, each fixed: `/sbin` missing for Triton, the tokenizer probe going online, no ordinary passages in the throwaway probe.

**First live Opus editor, `results/bytegraft/smoke/t3/llm_1`, smoke words only.** 9 turns, $0.147 on key 1, thinking blocks and cache hits work, turns took 1.3 to 13 s. It ran `rank_delta('grad', k=60)` in 259 s and spent its last 941 s of a 1,200 s limit on one fit, so it never committed. Its closing text states that plainly. Lessons: `import bytegraft_lib` failed, now fixed; `gradient` copied to CPU each item, now fixed; a real run needs real `t_dev` and `t_fit` in the goal text.

**Rates, `results/bytegraft/smoke/rate/{1,3}`.** A row at 49 KB/s with gradient checkpointing looked too good, since training matched forward. It was false: reentrant checkpointing dropped the gradient, so backward never ran. The rerun asserts 176 of 176 tensors receive a gradient, and gradient agreement against F32 is 1.0 for non-reentrant checkpointing and 0.998 for BF16. True rates: BF16 20 KB/s, F32 8.7 KB/s, row length barely matters. `fit` and teachers now run under BF16, D_o windows are 512 bytes, and §16 is rebuilt from measured rates. One `f` could not hold this: reads run 4.2 times slower than planned, and fits 8.6 times.

**Data path.** The season build had never met real hub data. Six things surfaced: the launcher syncs the whole weight cache with no `--weights`; `datasets` read the offline flag at import; `benjamin/execute` holds English as a split, not a config; `oe_eval.run_eval` imports every model backend; OLMES needs eight packages `--no-deps` left out; `pytrec_eval` needs Python headers before it builds. All five OLMES task sets build at `results/bytegraft/smoke/deps/4`: CUTE 14,000, ARC 3,548, MMLU 14,042, HellaSwag 10,042, Lambada 5,153.

## 2026-11-07, rehearsal and the no-limits rule

**Rehearsal of round 1 stage A on real models, `results/bytegraft/smoke/rehearsal_1/`, miniature bank, throwaway seed.** Published CUTE through OLMES reads `fold` F 58.05 and S 25.76, against 57.2 and 26.2 published, and OLMES agrees with our own reader on 100% of items. ARC needed `acc_uncond`, now in `bytegraft_fold`. The job was killed at its 7-hour budget and again at 200 minutes, both times healthy. The forced-parse read alone takes 4,740 s for 48,384 items. Published and forced reads now survive a relaunch, and `scalar` searches on 400 `dev` items.

**User rule, 2026-11-06:** "Setting limits is a lazy and bad design choice. It's significantly better to have no limits, but instead interval checks that make sure the jobs are healthy and working properly." The two kills above show why. The renewal lease that replaces fixed budgets is step 1 of `HANDOFF.md`.

**Handoff.** This session ran with transcript saving off. `HANDOFF.md` holds the state, the next steps and the lessons.

## 2026-11-07, the two-lens review, SPEC v2.5

**What changed.** The user's direction: "we must embrace the clean neuron hypothesis as well as bitter lesson of interpretability: using LLM agents and engineering rather than math to gain practical advantage. Make sure everything is optimistic, ambitious, correct, efficient." `review_2026-11-07_lenses.md` reads the plan under both lenses, and `SPEC.md` v2.5 applies it (§1.1 C19 to C25). The essay was read in full by an Opus reader: "scaling ordinary investigation beats engineering a clever new decomposition"; in the umbrella-to-bee experiment the change sat "nearly all of it in the last three blocks". WeightLoop, arXiv 2611.07319, was read: a fixed LLM-written editor on 16 readout weights of a 3.6M-parameter gene predictor, no language model, no skill, no non-LLM baseline. It does not pre-empt W1.

**Decisions.** Reader runs after every data read. Editors from the first P0, in parallel with round 2. `decode_tf` scores `dev` behind G-TWIN. The route hypothesis in §2.4 with H1 to H4 and their refuters. Layer map, slice Keep, F's body into O and the neuron map in stage A. R1 as the scout. Interim W0 read on `sealed_w0`. The lease with the network correction. Season 1: about 143 GPU-h, 12 editors, 4 readers, R1, under the 200-hour and $225 ceilings.

**Assumption, for the user.** The editor's per-run allotments (kernel seconds, turns, dollars, 3 `check` calls) stay as the measured resource, and the cell cap and wall deadline become health checks. This is the HANDOFF §7 recommendation, taken as the working rule until the user says otherwise.

**Nothing ran.** Three `pg-pipeline` instances of other sessions held 24 of the 32 vCPU quota at the time of writing.

## 2026-11-07, the lease and the v2.5 instruments, commit `4549da086`

**The lease works, `results/bytegraft/lease/1/{sleep,compute,killloop}/`.** Three t3.large tests, launched 20:35 UTC. `sleep`: one renewal from the dataset sync (567 MB received), then three idle checks, no renewal, instance ended by the reaper at 21:00:28Z, 20 minutes after its last progress and 25.7 minutes after launch; no STATUS. `compute`: five renewals on CPU alone (about 300 s of CPU per 5-minute window), 25 minutes of work past a 10-minute `--budget-min`, `STATUS exit=0`. `killloop`: renewal loop killed at 20:42:50Z after one renewal, instance ended at that lease, 21:00:36Z, 17.8 minutes after the kill; no STATUS. The three failing inputs of HANDOFF step 1 each fired as registered. Network alone does not count (the streamer's uploads move it every 30 s); a download of 1 MB or more does. Cost about $0.11.

**What else was built, all through the offline gates.** `decode_tf`, the teacher-forced twin, under both bit conventions, since `head_parse` reads the head's boundary bit as the current position's and `joint` and `fit` read it as the next position's; G-TWIN decides on the real model. `graft_body` for F's body into O. `dense_fit(parts)` for L5. `slice_support` and `compose_layers` for slice Keep and the layer map. The neuron map (`bytegraft_neuronmap.py`, running top-20 contexts per pole over 2,000 D_c and 2,000 D_o documents for the top 300 neurons by ‖Δ(n)‖ and the top 100 by task contrast) and `top_contexts` in the kernel. `bytegraft_look2.py` with parts `twin` (G-TWIN on S, F, the body swap, the decoder swap and α = 0.5; `decode` with 1, 2 and 4 processes; L8; R1's defect; the per-layer count of the top 300 neurons) and `fits` (L4 at 0.1M, 1M, 5M, 17M tokens and a 4-shot arm; L5 body, decoder plus head, encoder; L6 masked fits at 10⁴ to 10⁷). Round 1 stage A items 9 to 12 and `--dev-scorer`. The editor: no wall deadline, no cell cap, `Health` (3 idle checks 5 minutes apart), `out/loop_alive`, goal text v2 with hashes by version, `--s-override` for R1. Dry runs: harness 29 scenarios, core 411 checks, arms 1,313 checks, and both look2 parts on the fake core.

**Lesson.** The fake's `generate` does not mirror its `forward`, so the twin's agreement is not an offline question; the offline gate holds the fields, the stop rule and determinism, and the cloud holds the 99.5%. The fake's body sees bytes and the real body sees patches, so the neuron map measures which it met (`body_rows_are`) rather than assuming.

**Capacity.** Four `pg-pipeline` instances of other sessions fill the 32-vCPU G quota; the look2 twin launch retries every 2 minutes for 6 hours (`scripts/launch_look2.sh`).


## 2026-11-08, MISSION.md carried through the documents and the code text

**What changed.** `MISSION.md` (the mission, how we work, the words we use) now governs every file of the study. Its words table was applied to the study's documents, the editor messages, the comments, docstrings and printed strings of `infra/pg/bytegraft_*.py` and `infra/aws_pg/jobs/bytegraft_*.py`, and the renewal comments of `run_job.sh` and `pg.py`. Code identifiers, file names, S3 paths, metrics keys and git tags keep their names. Past entries of this journal were not rewritten. `SPEC.md` opens with "Labels used in this document", which defines every label before its first use, and every assumed number in it carries "(measured: <file>, <key>)" or "(assumed; measured by <job>)". `scripts/READER_BRIEF.md` has a required "Openings" output; `SPEC.md` §8 sends an unexpected observation worth one job to that job in the same round, journalled as an exploratory deviation, with its lesson line in `lessons.jsonl`; `HANDOFF.md` §2 holds the two paragraphs of "The words that bind" and the Fable rule; `README.md` points to `MISSION.md` on its first line.

**Goal text v2 reworded before any run used it.** `GOAL_V2` in `infra/pg/bytegraft_loop.py` now says editor, circuit and data folder, and adds one line: write down anything unexpected in the notes before going on. Its sha256 moved from `319c2b28a813ccb284cafb326fa62b170277579bd2fdb2504bb7f0de54488e9e` to `8006971dce83241d08e72a314913ef61475251e6da66f2e3ad4f01eb8738f233`; `SPEC.md` §9.5 matches it byte for byte. No run had used v2, so no record carries the old hash. `GOAL_V1`, which ran the smoke and runs R1, is unchanged.

**Numbers marked from the preliminary measurements** (`s3://pg-lineage-769063704696/results/bytegraft/look2/1/twin/out/metrics.json`, keys under `steps`). C(S) 23.83 and C(F) 54.33 on 1,200 published items (100 per task) of the smoke item-set folder, not on `dev`. `decode` 0.22 s per item on one process, 8.69 items per second with four processes. The teacher-forced scorer read 0 on every task on every state and the agreement check failed (lowest agreement 0.457, speedup 1.6 to 1.8), so by its rule `decode_tf` is cancelled and `decode` scores everything; `instruments_2026-11-08.md` (commit `948262231`) traced the zero to a parse bug and fixed it, and the fixed scorer has not been rerun. R1's defect drops C(F) by 3.58 points at 100 neurons and 5.42 at 300, so F_def uses 300. `t_dev` is now marked against the measurement (267 s on one process); `t_fit` 1,560 s stays assumed until the `look2` `fits` job times it.

**Dry runs.** Core 415 checks, harness 29 scenarios, arms 1,313 checks, all green; the `look2` twin part on the fake core ends `BYTEGRAFT_LOOK2_TWIN_OK`.
