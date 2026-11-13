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

## 2026-11-08, SPEC v2.6: the method item by item, adoptions A1 to A19, research pass 1 merged

**What changed.** `SPEC.md` is v2.6 (§1.1, C26 to C39). It writes in `MISSION.md` items 5, 7, 8 and 9, the decisions of `adoptions_2026-11-08.md`, the openings of `openings_2026-11-08.md`, the instrument fix of `instruments_2026-11-08.md` and research pass 1 (`research_pass_2026-11-08.md`). Nothing ran; this entry is documents only.

- **Method (§2.0).** The editor reasons about mechanisms item by item and neuron by neuron; aggregate statistics and gradients are tools or labelled comparisons. Its per-item instruments are named as the code agent is building them: `acts`, `patch`, `ablate_effect`, `direct_effect`, `step`, `copy_effect`, `write_neuron`. Candidate neurons come from the copy-effect map and per-item tracing; the ranking by ‖Δ(n)‖ stays as a labelled comparison. Why: the user's words of 2026-11-08 in `MISSION.md`, and Sun et al. 2604.13694, where ranking by the effect of copying a neuron beat ranking by the size of its change.
- **Stage A (§8)** opens with the one-ulp read (A1, first of all reads), the DARE sample (A17), the check of `direct_effect` against exact ablation (A18), the copy-effect map (A2), the position-dependent graft (A3), the per-neuron scaling fit (A4), the direction read (A5), the gate-row ablation (A6), the keystone count (A13), the layer-correlation line (A16), the swap-map and layer-map entries of openings O1 and O2, the `contains_char` item read (O5, before round 1) and G per task beside every mean (O4). Reads whose prediction compares with a preliminary number run on the same 1,200 published items.
- **Stage B** is adoption A7's comparison set (dense fit, learned mask over Δ, top-|Δ| entries, whole neurons by ‖Δ(n)‖, the DARE sample); v2.5's fits on four selectors and with no Δ are dropped. Why: the learned mask is the field's best non-LLM method for this task (Panigrahi 2302.06600, He et al. 2408.13656).
- **Two rules in §3.8**, from the user's own study (`studies/next/20_ABSTRACT.md`, main repository, branch `clean-neurons`, commit `dd0556111`): every gradient attribution runs in fp32, since the same first-order instrument read Spearman 0.960 in fp32 and 0.100 in bf16 there; and random comparisons are matched on realized residual change, since a weight-norm-matched random write moved the residual stream 1.3 to 2.5 times more there.
- **Rounds.** A research pass is the first row of every round (§5.1, §8). Round 3 holds two editor runs with identical goal text, P0 and allotment (A9). Adoptions L1 to L7 are placed in rounds 3 to 5; round 5's three runs become the reads-blocked pair (L3) and the explanation audit (L1). Each editor run gets a suggested first angle through the template key `{angle}` (opening P1, §9.7), and tools an editor writes are harvested into the next round's helper library. Reader runs and their two control runs (A12) go through the API with dollars recorded per run (`scripts/READER_BRIEF.md`). No instrument's numbers enter a table until its known-answer check exists.
- **Entries** record break rate, KL(S ‖ θ) at `dev` prompt positions, realized change, the tool-use record, wall-clock seconds and dollars, and the count of S's 100 largest-magnitude entries in the support; R1 scores the editor's named neurons against the planted set.
- **Predictions** Y26 to Y35 enter §15, each with the observation that refutes it.
- **Budget (§16)** is recomputed from v2.4's stages with `decode` scoring everything, with four scorer processes (1.94 times the items per second of one: `look2` metrics, `throughput.4.items_per_s_total`, `throughput.1.items_per_s_total`), the new reads and fits, and the arithmetic shown line by line. The total and where it lands against the 200-hour and $225 ceilings are in §16, all assumed until the round jobs measure them. The rounds hold 11 editor runs, where v2.5 wrote 12.

**Other documents.** `LIT_surgery.md` §9 holds the 33 rows of research pass 1 with a column "what we adopt"; the lines the pass corrects (§4 on transfer, §8.5 and the answer line that repeats it, I12, the Krentsel row) are retagged in place with the date and the new citation, the old text kept, and the three lines it checked (§8.4, the companion paper, §8.6) carry a dated tag; "Terms the field uses" lists the field's terms for the next pass. `HANDOFF.md` §0 holds the state and step list on 2026-11-08 and decisions D1 and D2 for the user. `README.md` lists the files of 2026-11-08. `IDEAS.md` has adoptions L1 to L7 on top, each with its source row and the observation that refutes it.

**For the next agent.** The v2.6 reads that need code (the one-ulp state, the DARE sample, the position-dependent graft, the per-neuron scaling fit, the direction read, gate-row and keystone zeroing, `realized_change`, the per-item instruments) each need a known-answer check before their numbers count.

## 2026-11-08, the instruments review, stage A in code, SPEC v2.7

**Nothing ran on a GPU.** Three commits of code and review, then this documents commit.

- **The editor's per-item instruments, `f40a466e5`.** `acts`, `patch`, `ablate_effect`, `direct_effect`, `step`, `copy_effect`,
  `write_neuron`, `realized_change` and `sparse_sample`, each checked on a fake whose skill sits in two known neurons; the eight
  instruments without a known-answer check got one; entry fields, the tool-use record, angles. Dry runs core 472, harness 30, arms 1,515.
- **The adversarial review, `bd24152a1`** (`review_2026-11-08_instruments.md`). One finding would have given a wrong number in round 1:
  the Y34 Spearman compared a logit push with a probability change of opposite sign, so a working instrument would have read about −1
  and been withheld from the editor (review W1). 8 more could give a wrong number, 6 need a GPU, 5 change no number. Lesson: a check
  written without its sign and unit is not defined, and the dry run's own negation hid it.
- **Stage A's reads in code, `b217c9cd3`.** The opening reads of SPEC v2.6, each with a known-answer check on a fake. Before A1 the job
  banks the empty patch `R1.empty` (the floor for every break rate, review U6), runs the deciding-row check against look2's stored
  `decode` rows on the 1,200 published items (review U1; a mismatch stops the job), and reads S and F again on the 1,200. `patch` and
  `step` run the donor under the host's mask (review C3); `ablate_effect` returns `logit_change` (W1); realized change counts parse
  differences and averages over same-parse items (C7); A18 reads Spearman(attribution, −`logit_change`) over 50 neurons in two Triton
  environments (U2, U3); `copy_effect` caches S's rows, so the copy-effect map is 15,050 `decode` items, not 30,000. Dry runs core 495,
  harness 30, arms 1,586.
- **Two faults found by the stage A code agent, both being fixed by the code agent now.** The editor's data folder never received the
  neuron map or the layer map: `build_mount` copies neither `neurons_topk/` nor `layer_map.json`, a fault older than `b217c9cd3`. And
  round 1 ran every read in one process, which takes about 3.6 h of wall clock for stage A's 58,322 `decode` items against 1.9 h with
  four processes.
- **SPEC v2.7 (C40 to C46).** `direct_effect` is renamed `attribution` in the SPEC: it is attribution patching (Syed et al. 2023), not the
  field's direct effect. The A18 check is defined to the sign, unit, neurons and environment. Stage A's order and the three reads
  before A1 are written as the code runs them. Entries gain `unexplained` and `changed_outside_neurons`; `read_share` counts naming tools
  only; R1's scores read the standing commit. Where the code still differs from the text, SPEC §8 "Stage A as the code runs it" names
  each difference and its status. §16 costs the reads as the code makes them: about 158.6 GPU-h (assumed), 1.2 more than v2.6.
- **The record.** `instruments_2026-11-08.md` §9: each review finding with its status, and the known-answer coverage of every
  instrument, with the commit that added each check. `HANDOFF.md` §0: the step list, dry-run counts, what is open before the stage A
  launch. Decisions D1 and D2 are still open with the user.

**Next.** The code agent's two fixes; then a launch script with `--twin` and `--planted`, `attribution` refusing to run without a
recorded check (review C2), and the entry fields of C43 (review C1, C4, C6) before R1. Stage A waits for pre-registration 1 and the
item-set build with the real seed, since it opens with `dev` and `check` reads.

## 2026-11-08, the stage A review's fixes: the deciding row, the check on `attribution`, the other findings

**Nothing ran on a GPU.** Code and documents after `review_2026-11-08_stage_a.md` (`53112e467`); dry runs on the fakes only.

- **The fact the first fix rests on, read offline** from look2's stored F rows (`results/bytegraft/look2/1/twin/out/twin_F_decode.parquet`,
  one read-only download). Per task, of 100 items: golds that begin with a space, and F's `decode` outputs that begin with a space.

  | task | golds | outputs | task | golds | outputs |
  |---|---|---|---|---|---|
  | contains_char | 0 | 0 | contains_word | 0 | 0 |
  | spell | 100 | 100 | ins_word | 100 | 100 |
  | spell_inverse | 100 | 100 | del_word | 100 | 100 |
  | ins_char | 100 | 100 | sub_word | 100 | 100 |
  | del_char | 100 | 100 | swap_word | 100 | 100 |
  | sub_char | 100 | 100 | swap_char | 100 | 100 |

  1,000 of 1,200 on both counts. F's median probability of the space is 0.9949 to 1.0 per task; of the next gold byte 0.5436
  (`swap_char`) to 0.9995 (`ins_word`). On all 1,000 spaced items `decode` put a boundary at the last prompt byte and none at the space.
  So the row every per-item instrument called deciding predicted a byte S and F both get right (stage A review W1).
- **Rule change 1, the deciding row (SPEC §3.8, C49; the coordinator's decision, before any round-1 data).** The deciding row predicts
  the first gold byte that is not a space. A spaced gold is read on the prompt plus that space, teacher-forced by one byte, on the parse
  `generate` builds: the forced step's class at the last prompt byte, and at the space the class the row before prefers. Every per-item
  instrument uses it; records carry `deciding_offset` and `deciding_gold_byte`; the deciding-row check compares at the matching stored
  position. Known answer on the fakes: gold " Q" gives the input, parse and logits of gold "Q" on the prompt plus " "; the old rule fails it.
- **Seen and not predicted.** On the dry run's skill fakes the predictor's own bit at the last prompt byte, looking ahead to the space,
  differs from the forced step's class on 11 of 16 prompts for S and 8 of 16 for F. `_decide` keeps the forced step's class, `generate`'s;
  reading the prompt plus space as a new prompt would have taken the predictor's bit, a parse `generate` never builds. On Bolmo the
  agreement is unread. Cheapest test: one predictor forward per item on the 1,200 published items, count the items where the predictor's
  bit at C-1 with the space ahead differs from the stored boundary there (seconds of GPU; not yet in the code).
- **Rule change 2, the check on `attribution` (SPEC §3.8, §8, Y34, C50; the coordinator's rule change, before any data).** Exact
  `ablate_effect` on every neuron of the last layer, one forward each, `logit_change` in float64; Spearman(attribution, −logit_change)
  over the neurons above the two-forward spread; pass at 0.7 or more with at least 200 such neurons; else the next item, up to three, then
  "not decidable at this size" with the counts as the lesson line; the top-25 overlap recorded. Items from the ten generation tasks only,
  F right and S wrong, and the copy-effect set likewise. It replaces C41's 50 neurons (stage A review C1, C2, W1(c)).
- **The other findings.** A3's check runs on 72 items, compares gold probabilities within 1e-5, reads the cached steps' row positions
  against the plain forward and stops the job below 1.0 (C3). The dose match averages both sides over the items both keep (C4). Keystones
  are read before the random sets, which are drawn again while they hold one (C5). A5 leaves the BOS row out (C6). `launch_round1.sh` takes
  the item-set folder as a required argument (C7). `check` values are rounded by §5.4 in the editor's data folder (N1); `_attribution` is
  gone (N3, half); `decode_tf`'s stable count reaches the results table (N4); the three small items of N5. SPEC §1.1 gains C47 and C48
  (`b8926b9b8`), C49 and C50. Status of every finding: `instruments_2026-11-08.md` §10.
- **Open.** U1, U2 and U3 need the GPU; §16 is not recomputed for the new costs (N2); reason rows can still be written with plain `open()`
  (N3's other half).

**Next.** Round 1 stage A is ready to launch, pending the user's word (`HANDOFF.md` §0).

## 2026-11-09, preparation before the rehearsal: dry runs, three faults found by reading, the reader built

**Nothing ran on a GPU.** Laptop dry runs, read-only reads of S3 and of the OLMES and Bolmo source, and fixes in the worktree:
commits `56646af37` to `6886a06cf`, the reader branch merged at `c0c7048ab`.

- **Dry runs green** at `6886a06cf` (Python 3.13.11): core 626 checks, harness 30 scenarios, arms 1,647 checks, reader 133 checks;
  `look2`'s offline `twin` and `fits` parts finished (`HANDOFF.md` §9).
- **Lesson 1: the rehearsal script lacked O's weights and the two arguments the real launch passes.** `rehearse.sh` listed three weight
  caches and `launch_round1.sh` four; stage A item 11 (`o_reads`) loads O. Without `--planted`, A6 computes its own planted list instead
  of reading R1's 300 neurons from look2's `metrics.json` (`R1_defect.300.neurons`); without `--twin` the deciding-row check falls back
  to the same S3 path through `bytegraft_round1.TWIN`. Fixed in `56646af37`. A rehearsal script is compared with the real launch script,
  argument by argument, before it runs.
- **Lesson 2: a pin keyed by a suite name reached no subtask** (ARC 2 subtasks, MMLU 57; `review_2026-11-05_critic_v2.md`), while
  `scorer/revisions.json` would have listed it as applied, since the item-set build writes the pins it was given (`bytegraft_season.py`).
  `bytegraft_fold.task_config` set a revision only when the subtask's own name was a key, so pre-registration 1's ARC and MMLU pins would
  have loaded OLMES's default revisions; only HellaSwag's (one task) applied. Fixed in `c34838eaf`: the subtask's own key, else the
  suite's. OLMES at `b501f111` passes a task config's `revision` to `datasets.load_dataset` (`oe_eval/tasks/base_task.py:178`). Also
  `--dataset-pins` takes `alias=sha,alias=sha`, since the launcher's shell strips JSON quotes (`25549e34e`). A pin is checked at the
  call that loads the data, not at the file that records it.
- **Lesson 3: the reader brief's input table named five files the editor's data folder does not hold, and the samples alone would have
  overflowed one request.** The table named `archive/R1.keep.*/entry.json`, `archive/R1.slice.*/entry.json`, `rounds/R1/o_reads.json`,
  `samples/*.jsonl` and `LESSONS.md`; `build_mount` copies none of them (`bytegraft_board.MOUNT_FILES`, `ARCHIVE_FILES`). The rehearsal's
  50 samples files hold 2,004,496 bytes, 40,090 per file (`smoke/rehearsal_1/r1a_2`, `r1a_3`, `r1a_4`, `out/samples/`); at stage A's 97
  entries (SPEC §16, assumed) that is about 3.9 MB, 1.30M to 1.75M tokens at the brief's 2.22 to 3.0 characters per token, against the
  936,000 input tokens one request may hold (READER_BRIEF.md "Cost"). Fixed on the reader branch (`1f03fdbc8`): each input read where it
  is, the folder or the stage job's `out/`; samples only for the entries the diagnosis reads, `dev` rows only. An input table is checked
  against the code that builds the folder.
- **The reader after the merge** (`6886a06cf`): `stage_b.json` rounded by §5.4 with round 1's η from `eta.jsonl` (a missing η stops the
  run), the S50 row's ratio in each `LESSONS.md` replaced by `[removed: a check-derived ratio]`, R-B reads stage B's samples and
  `LESSONS.md` and R-A's `DIAGNOSIS.md`, and R-A's reader run copies its `DIAGNOSIS.md` to `rounds/R1/` under the results-table root,
  never over a file there.
- **The deciding-row check** now records, on each spaced item, whether the predictor's bit at C-1 with the space ahead equals the
  forced step's class (one predictor forward each; on the arms dry run's fake, 6 of 20 agree for S and for F, `v26.deciding_row_check` of its stage A); Y36
  predicts at least 90% on Bolmo, refuted below 70% (`25549e34e`, SPEC §15).
- **Reader dollars, assumed:** R-A and its two control runs, $14 to $42 at list prices, central $23.70 (the reader agent's arithmetic;
  READER_BRIEF.md "Cost" rounds it to $24). Measured by `--count-only` (input tokens, nothing billed) and by the first run's usage rows.

**Next.** The rehearsal, pending the owner's go (`HANDOFF.md` §0).

## 2026-11-09, the deciding row moves to S's first wrong byte (C51)

**Nothing ran on a GPU.** A measurement of stored rows changed the rule before any instrument read Bolmo.

- **The measurement** (the coordinator's, recomputed here from `results/bytegraft/look2/1/twin/out/twin_S_decode.parquet` and
  `twin_F_decode.parquet`, columns `gold`, `generated`, `first_error`, `gold_rank`, `gold_prob`, `correct`; numbers equal). Of the 1,200
  published items, 350 in the ten generation tasks are right on F and wrong on S. S's first wrong byte is C49's byte (the first gold byte
  that is not a space) on 127 of them, 36.3%. Of the other 223, S ranks C49's byte first on 222 (`gold_rank` 1 there), so the row every
  per-item instrument read was a row where S is already right; on 1, `published:spell_inverse:001478` (gold ` less`, S wrote `less `),
  S errs before it, at offset 0.

  | task | items | first error at C49's byte | share |
  |---|---|---|---|
  | spell | 34 | 0 | 0.0% |
  | spell_inverse | 20 | 0 | 0.0% |
  | swap_char | 1 | 0 | 0.0% |
  | ins_word | 62 | 11 | 17.7% |
  | ins_char | 11 | 2 | 18.2% |
  | del_word | 63 | 18 | 28.6% |
  | sub_char | 13 | 5 | 38.5% |
  | del_char | 14 | 8 | 57.1% |
  | sub_word | 80 | 48 | 60.0% |
  | swap_word | 52 | 35 | 67.3% |
  | all | 350 | 127 | 36.3% |

  S's first-error offset, quantiles 10, 25, 50, 75, 90: 1, 1, 4, 10, 19.1 bytes. S's gold probability at its first error: median 0.164
  (10th and 90th percentiles 0.037 and 0.357). F wrote gold[:j*] on 350 of 350, so F has a stored step at every j*. Example:
  `published:ins_word:007150`, gold ` Once upon a time, everywhere availability was dark.`, S wrote ` Once upon a time, everywhere was dark
  availability.`, first error 30. The stage A review (W1) had said "S's first error comes later still"; C49 fixed the leading space only.
- **The rule, C51** (SPEC §3.8, §1.1; the coordinator's decision of 2026-11-09, before any round-1 data). The deciding offset j* is S's
  first wrong answer byte under `decode`, fixed by S and the same for every state read on the item; C49's byte when S is right. The
  deciding row predicts gold byte j* on the prompt plus gold[:j*], teacher-forced, on the parse `generate` builds; every per-item
  instrument reads it by default and any answer row with `offset=`. Built in plain forwards to a fixed point, which `modeling_bolmo.py`'s
  pooling and depool make causal (`:680-692`, `:856-861`); the core dry run compares it with C49's code where they coincide, with the fake
  `generate`'s own boundaries, and with a forced `generate`. On the real model the deciding-row check now compares S's wrong byte and a
  gold probability far from 1 at j*, so its 1e-4 tolerance has teeth.
- **Lesson:** a rule for where an instrument reads is checked against where the two models differ, on stored rows, before the instrument
  runs.
- **What it opens.** The offset j* per item is itself a map of where in the answer the skill acts, per task, at no GPU cost: S fails at the
  first byte that is not a space on no spell or spell_inverse item (0 of 34, 0 of 20) and on most word swaps and substitutions (swap_word
  35 of 52, sub_word 48 of 80). On the tasks where S errs late, S and F part at a later step of the answer, and j* says which step.

**Next.** A review of the diff against `modeling_bolmo.py`, then the rehearsal (`HANDOFF.md` §0).

## 2026-11-09, research pass 2 merged; C52: margins, the forced first divergence read, the first-divergence table, the strict scorer

**Nothing ran on a GPU.** The documents agent's branch merged (`0b8af51ca`): `research_pass_2026-11-09.md`, `openings_2026-11-09.md`,
`adoptions_2026-11-09.md`, `results/look2_first_errors/`.

- **Corrections to the C51 entry above**, from the documents agent and checked here on the stored rows: of the 223 items whose first
  error is not C49's byte, S ranks C49's byte first on 222, not all 223 (the other, `published:spell_inverse:001478`, errs at offset 0);
  `swap_char` has 1 item, 0 of 1 at C49's byte. On 19 of the 830 items of the ten generation tasks that S gets wrong, S's first
  free-running error is not the first byte where the gold byte's folded rank exceeds 1, and at j* the folded gold probability is above
  S's byte's on 1 of the 350 (`published:sub_char:010202`): `generate` takes the argmax over the 520 unfolded classes and `gold_rank` and
  `gold_prob` are folded (`bytegraft_score.byte_reads`; recomputed from `twin_S_decode.parquet`). So the margin is defined on the unfolded
  classes (B4).
- **Research pass 2 on the claim.** wsp Track A o60 (2026-11-07) is an agent-written weight change that gives a model a capability it
  lacked (an exact 1-to-12-digit adder in Qwen2.5-0.5B as 10 new layers, 27.4% to 100% on 960 hidden problems, no gradient arm;
  `research_pass_2026-11-09.md` §2). W1 is restated (SPEC §2.1, §2.2): a change to the existing weights that installs a skill a later
  checkpoint learned, smaller than a gradient fit and the learned mask at equal accuracy, with ordinary text intact. The field's term for
  j* is the first divergence (Zhou 2605.07284; the first divergent token, Deiseroth et al. 2311.01544).
- **Openings, one line each** (`openings_2026-11-09.md`; numbers in `results/look2_first_errors/tables.json`):
  O10, at j* the gold byte is S's second choice on 63.7% of the 350, so one forced byte may complete most items; tested by the forced first
  divergence read with Y37. O11, which part holds the gain depends on the task (S with F's body gets `sub_word` 69 of 80 and `spell` 11 of
  34 of the items F gets right and S wrong). O12, S fails two ways: it copies the source (`sub_char` 13 of 13, `del_char` 13 of 14) or
  attempts the edit and misplaces it (`ins_word` 0 of 62 copies).
- **C52 in code** (SPEC §1.1 C52): every per-item instrument records the margin at the deciding row on the unfolded classes, with the
  folded margin and the top-two margin beside it (B4); the forced first divergence read and the count of divergent tokens run right after
  the deciding-row check (B2, B3, Y37); stage A writes the first-divergence table for `dev` and the 1,200, which the editors' data folder and
  the reader's requests hold (B1, B6), from one library function that the results script now calls (its rerun is byte-identical); every
  entry row carries C by `decode_strict` and `stops_dev`, printed in both results tables (B5); stage A counts the unchanged entries of Δ
  (B7). Dry runs: core 683, harness 30, arms 1,835, reader 139.

**Next.** The coordinator's decisions on the review of C51 (`review_2026-11-09_c51.md`), then the reviewer's second read, then the rehearsal.

## 2026-11-09, the review of the C51 code and the coordinator's decisions (C53)

**Nothing ran on a GPU.** The review of b0051894d against `modeling_bolmo.py` (`review_2026-11-09_c51.md`, copied unchanged): no finding
would give a wrong number; by reading, the fixed-point parse is the parse `generate` builds, exact up to float rounding. Each finding and
its status: `instruments_2026-11-08.md` §12.

- **The deciding-row check now compares with this job's own `decode` rows** (C1), so two S decodes that part at a contested row cannot
  stop the job; look2's rows are a recorded comparison. An invariant catches a j* one byte early: S's pick at j* must not be the gold byte.
- **C53, a rule decided before any data** (SPEC §1.1): the check and A3's row-position check stop the job only beyond float rounding
  (median |Δ log p| ≤ 0.005, 99th percentile ≤ 0.05, bytes and bits equal where their margin is above 0.1 logit). The review's arithmetic:
  at S's typical gold probability at j* (0.164), a logit difference of 7.3e-4 between the cached and the chunkwise kernel already moves p
  by 1e-4. On the dry run's `TableBolmo`, the stored and recomputed probabilities of one row differ by 6e-8 from two float32 folding
  paths alone.
- **The rest:** A18's children read the row the job names and never load S (C2); `patch` says whether each run kept gold[:j] (C3); the
  forced first divergence read compares Bolmo's cached runs over forced prefixes with `_decide` and records it (U2); `dose_match` with no
  shared item records "not matched" (U3); the seven small findings fixed or recorded (N1 to N7).
- **Lesson:** a check whose tolerance was set where the compared quantity sits near 1 (the leading space under C49) has to be set again
  when the rule moves it to a contested row; the record now carries the margins that say which disagreements rounding can make.
- Dry runs: core 694, harness 30, arms 1,843, reader 139. The harness's timing scenario `cell_idle` failed once in one run and passed in
  two reruns; no file it reads changed.

**Next.** The reviewer's second read of the diff, then the rehearsal (`HANDOFF.md` §0).

## 2026-11-09, the first launch: the smoke build of the item set (smoke 8)

**A CPU build with the throwaway seed,** the command of pre-registration 1 with `--seed-param /pg-lineage/bytegraft/season-seed-smoke`,
targets `bank/smoke_8/season_1/`, prefix `results/bytegraft/smoke/season_build/8/1/`, launched by `pg run` from a scratch script.
`exit=0` at 09:12:58Z on `i-0e5e9894dd35fa334`, about 9 billed minutes of r7i.2xlarge.

- Every file the seed decides is byte-identical to smoke 7's: `dev`, published, guard_proxy, the word lists and d_c by sha256, the
  scorer files by ETag. `d_o.jsonl` holds 20,000 rows of at most 512 bytes from the new shard. `revisions.json` holds the four pins.
- The log cannot show whether a pin reached `load_dataset`. The next smoke build passes a sha that does not exist, which must raise.
  Lambada is not in `--dataset-pins` yet; its pin is decided after that build, so `PREREG_1.md` is unchanged.
- **The fault the build found.** The builder writes item-set files with `ensure_ascii=False`, which leaves U+2028, U+2029 and U+0085 raw
  inside JSON strings, and the readers split with `str.splitlines()`, which splits on them. Read as `bytegraft_lib._fit_rows` read it,
  smoke 8's `d_o.jsonl` raises `JSONDecodeError` at row 517 (U+2028 ×8, U+2029 ×2 in the file) and smoke 7's at row 4378.
  `bank/mini_7` keeps the first 2,000 rows, so the rehearsal would have passed and the real stage A would have stopped. JSON Lines is
  delimited by "\n" alone: every `.jsonl` reader of the bytegraft modules now goes through `bytegraft_items.read_jsonl`. The fixed
  readers read 20,000 rows from each real file, and a fixture with those three characters, a "\r" and a 512-byte row reads back whole
  through `_fit_rows`, `mean_direction`'s reader, the neuron map's `documents` and the item loader, while the `splitlines()` reader
  fails on it. The `.txt` word lists stay on `splitlines()`: `vocab.txt`, `train_words.txt` and `train_rand_words.txt` of smoke 8 are
  ASCII letters only (0 non-ASCII characters).
- Every bytegraft job now writes `out/args.json` first thing: `sys.argv`, the parsed arguments, the module and `PG_GIT_SHA`. The
  rehearsal moves to a fresh results table (`smoke/rehearsal_2/`) and to `bank/mini_8`, which holds smoke 8's whole `d_o.jsonl`.
- The laptop's reconcile agent synced the build's `out/` and acked it at 09:18Z. Bytegraft launches now leave the registry at launch
  (`infra/aws_pg/operations/2026-11-09_reconcile_agent_and_bytegraft.md`).
- **Lessons:** a miniature folder that cuts a file hides the faults in the rows it cuts. A launch that does not write its own command
  cannot be repeated.
- Dry runs: core 694, harness 30, arms 1,853, reader 140.

**Next.** The decisions on the reviewer's second read of `0a41ec76a`, then the next smoke build and the rehearsal on `bank/mini_8`.

## 2026-11-09, the second review, of the C52 and C53 code, and the coordinator's decisions (C54)

**Nothing ran on a GPU.** The review of 119db271f and 0a41ec76a (`review_2026-11-09_c52_c53.md`, copied unchanged): no finding would give a
wrong number in round 1. By reading `modeling_bolmo.py`, the forced read writes answer byte i at processor call i+1, keeps both of the gold
byte's classes, and continues from the cache of a run that chose those bytes. Each finding and its status: `instruments_2026-11-08.md` §13.

- **C54, rules changed before any data** (SPEC §1.1):
  - an S item with no stored position stops the deciding-row check, since a j* one byte late would hide there (C1);
  - Y37's population leaves out the items whose first wrong byte is the last gold byte: 321 of the 350 in look2's rows, recomputed (C2);
  - the editor's table shows the strict read on `dev` only, and an entry's own `check` reads leave the editor's data folder (C3);
  - rows of the first-divergence table that hold a drawn `check` word leave the folder's copy, counted (U2);
  - the reads that decide nothing run after A1, and every record is synced as it lands (N6).
- **U2 measured before coding,** on the throwaway smoke folder only, on each row's question line, source and gold. Round 1's words drop
  0 of the table's 1,000 `dev` rows and 0 of its 1,000 published rows; all five rounds' words drop 3 `dev` rows (one each in `spell`,
  `spell_inverse`, `del_char`) and 0 published rows. That is far under the 20% line that would have changed the rule's form.
- **The rest:**
  - the ieee diagnostic's child loads S alone, with memory recorded before it (U1);
  - the diagnostic and O10's F checks draw 5 items per task by seed (N2);
  - `stage_a_forced.json` holds counts only (U3);
  - `sdt`'s first position is checked against j* (N1);
  - `_deciding` with an offset decodes nothing (N5);
  - byte indexing in the first-divergence row (N3): look2's table reran byte-identical;
  - task keys only (N4); the passes of the `sdt` parse (N7).
- **The processor list `generate` builds is checked in the read.** One forced decode before O10's items, with S's `_get_logits_processor`
  watched. Anything but [`ForceGold`, `StepLog`] stops the read.
- Dry runs: core 702, harness 30, arms 1,863, reader 140.

**Next.** The next smoke build (a pin sha that does not exist must raise; Lambada's pin), then the rehearsal on `bank/mini_8`
(`HANDOFF.md` §0).

## 2026-11-09, the rehearsal's first step stopped on a device fault (rehearsal_2 r1a_1)

`results/bytegraft/smoke/rehearsal_2/r1a_1` (g6e.4xlarge, commit `b55c8f80b`) stopped 12 minutes in, inside stage A's first entry
(`R1.S`), before the empty patch and the deciding-row check. `realized_change` added the per-layer norms of the residual changes, on
`cuda:0`, into a float64 accumulator made on the CPU (`bytegraft_lib.py:1457`, since `b217c9cd3`). No dry run could see it, since every
fake runs on the CPU. The norms now move to the CPU before they are added, which leaves every value the same. A read of every tensor
constructor in the library, the scorers, the fits, the neuron map, the models module and the round jobs found no other place where a
CPU tensor meets a GPU tensor; the list is in the commit's report.
- **Lesson:** a dry run on one device cannot show a fault between two devices.

## 2026-11-09, the GPU smoke test (SPEC §13.3)

So that first-contact faults come out many per launch, `infra/aws_pg/jobs/bytegraft_gpu_smoke.py` calls every helper the editor's
tools text offers, every scorer, the read workers against the job's own `decode`, and every read of round 1's stage A, stage B and
round 2, once at tiny size on the real core, each as a named test. A failed test's traceback, seconds and inputs go into
`metrics.json`; the tests that need it are marked not run; the job exits 1.
- **Sizes.** The item-set folder is cut to whole units (a word with all its character tasks, a sentence with all its word tasks), since
  the paired bootstrap resamples units and a cut by task lost tasks in its draws on the first try. Module sizes are set by one `tiny()`
  table and restored. Five sizes became settable for it: A18's neuron count (carried to the child in its spec), the layer map's layers
  (A16 reads the layers the map read), the neuron map's chosen count and documents, the α points, and OLMES's published documents per
  task. Two defaults became call-time reads (`per_task_draw`, `one_per_task`).
- **Found on the fake while building it:** a job that closed its read workers kept the closed object, so a second stage in the same
  process wrote to closed pipes; `Job.close` now drops it.
- **Not measured:** its GPU time. On the arms fake core it runs 98 tests in about 30 seconds.
- Dry runs: core 702, harness 30, arms 1,867, reader 140.

## 2026-11-09, the first launches

Nothing here is a claim. The item-set builds are smoke builds with the throwaway seed; the rehearsal reads the miniature folder
`bank/mini_8` (96 `dev` items, 8 per task) on the real models.

| launch | prefix | instance, type | outcome | time to STATUS |
|---|---|---|---|---|
| smoke build 9 | `smoke/season_build/9/1` | `i-031c2fe9b7174e8f6`, r7i.2xlarge | `exit=1`: ARC given a revision that does not exist (40 zeros), `RevisionNotFoundError` for `allenai/ai2_arc`, as it must | about 6 min |
| smoke build 10, attempt 1 | `smoke/season_build/10/1` | `i-03f22d8f922855c21`, r7i.2xlarge | `exit=1` at boot: `apt-get` waited out its 180 s for the dpkg lock held by `unattended-upgrades`, before `main()`; no pin was read | about 7.5 min |
| smoke build 10, attempt 2 | `smoke/season_build/10/2` | `i-00eb1f3227c797bfd`, r7i.2xlarge | `exit=0` with the four real pins (Lambada added): `revisions.json` holds five keys, every other bank and scorer file equal to smoke 8's by ETag (20 files) | about 6 min |
| smoke build 11 | `smoke/season_build/11/1` | `i-0193be5ce25486dac`, r7i.2xlarge | `exit=1`: Lambada given 40 zeros, `RevisionNotFoundError` for `EleutherAI/lambada_openai`, as it must | about 5 min |
| rehearsal `r1a_1` | `smoke/rehearsal_2/r1a_1` | `i-018b1f32a9c5f0d22`, g6e.4xlarge | `exit=1` 12.1 min in, about $0.61: `realized_change` added GPU norms to a CPU accumulator in `R1.S`'s first entry; fixed in `dd22e5473` | 12.1 min |

The times run from launch to STATUS (`ops/watch_smoke*.out`, `ops/rehearsal_2/timeline.md`); the r7i.2xlarge price is not in those
files, so their dollars are not written here. The dpkg lock is now taken from the boot-time units before `apt-get` (`dd22e5473`).

- **Launches now come from pinned worktrees.** Since `r1a_2`, each launch is made from a detached worktree at the commit it runs
  (`../interp_research-bytegraft-launch`, `-launch2`), so an edit in the working tree cannot reach a launch.
- **The rehearsal's second step, `r1a_2`:** g6e.2xlarge `i-03aba4640ca63b31b`, launched 10:43:03Z from `dd22e5473` (its `args.json`
  reads `PG_GIT_SHA dd22e5473b85`). Its first rows, from `smoke/rehearsal_2/board/board.jsonl` and `rounds/R1/stage_a.json` as of
  11:05Z, exploratory:
  - the empty patch `R1.empty` reads `break_dev` 0.0 and `break_check` 0.0, the floor of review U6, read on the real model for the first
    time;
  - `R1.S`: C 11.46 on `dev`, 19.79 on `check`. `R1.F`: 48.96 and 51.04. `R1.F2` equal to `R1.F` in every value;
  - by `decode_strict` on `dev`: S 9.38, F 47.92;
  - `stops_dev`: S 81.8% (9 of its 11 correct `dev` answers stop after the answer), F 97.9% (46 of 47).
- **What the stop share may open.** Of S's correct `dev` answers about one in five does not stop where F's nearly always do (2 of 11
  against 1 of 47, on these 96 items only), so stopping may be part of what F learned, and a patch can be scored on it.
- **Lessons:** a fake on one device cannot show a fault between two devices; the real-model test runner is the check for that class.
  A launch is made from a pinned copy of a commit, not from the tree someone edits.

## 2026-11-09, the deciding-row check's first reading on the real models; opening O13 (C55)

Exploratory: the rehearsal's miniature folder, the throwaway seed, the 1,200 published items look2 read. Source:
`results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a.json` at 11:12:24Z, key `v26.deciding_row_check`, written by `r1a_2` at
commit `dd22e5473`.

- **Outcome "equal within float rounding"** (`outcome.outcome`) over 2,357 compared items (`outcome.items`; S 1,200 of 1,200, F 1,157,
  since F wrote another byte before j* on 43, `F.no_stored_position`; S's count is 0, as C54 requires).
- |Δ log p| quantiles 50, 90, 99 and max (`outcome.dlogp_quantiles_50_90_99_max`): 5.53e-5, 5.08e-4, 2.67e-3, 1.21e-2, under C53's
  lines of 0.005 (median) and 0.05 (99th percentile). Byte and bit disagreements: 0 above the 0.1-logit margin line and 0 below it.
  Invariant violations: 0 (`invariant.violations`).
- Forwards per `_decide` (`outcome.passes`): 1 on 1,756, 2 on 510, 3 on 79, 4 on 10, 5 on 2.
- S's deciding rule (`S.deciding_rules`): S's first wrong byte on 914 items, C49's byte (S right) on 286.
- **Y36 landed:** the predictor's bit at C-1 with the space ahead equals the forced class on 999 of 999 spaced items for S and 956 of 956
  for F (`predictor_bit_at_C1`), 100% against the predicted 90% or more. The fake's 11 of 16 was the fake's own.
- The bases reproduce look2 to the digit: C(S) 23.833, C(F) 54.333 (`v26.bases`), and the look2 comparison finds 0 items whose first
  error or byte at j* differs, for either model (`v26.look2_comparison`).
- C51 and C53 hold on Bolmo. The old 1e-4 line would have stopped the job on rounding, as the review of the C51 code said: the 99th
  percentile of |Δ log p| alone is 2.67e-3.
- **Counted, not asked for:** `parse_differs_S_F` is 332, on the 1,157 items both models were read on: on over a quarter of them S and F
  settle on different boundary bits somewhere in the deciding parse (the digest covers the whole mask). Opening O13
  (`openings_2026-11-09.md`) and SPEC C55 make it a read: the parse swap after O10, S under F's parse and F under S's on the F-right
  S-wrong items, with Y38 written before data. Known answers on the core fakes: equal masks read the identity; `SwapBolmo`'s S writes
  the gold byte only under F's mask; S's own mask handed over as F's reports no change. The GPU smoke test runs it as a test.
- **Lesson:** the check that passed also counted something nobody asked it to count; the count became the next read.
- Dry runs: core 705, harness 30, arms 1,868 (the GPU smoke test on the fake: 99 tests), reader 140.

## 2026-11-09, the rehearsal's stage A readings so far (r1a_2)

Exploratory: the rehearsal at `dd22e5473`, still running; the miniature folder of the throwaway seed (96 `dev` and 96 `check` items) and
the 1,200 published items look2 read. Never a claim. Source: `results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a.json` (keys
under `v26`), `stage_a_forced.json`, `stage_a_attribution.json`, as copied to the scratchpad's `now/` folder.

- **A1, Y26 landed.** One ulp on every entry of `model.norm` changed 0 of 1,200 published outputs, 0 of 96 `dev`, 0 of 96 `check`
  (`v26.A1_ulp.{published,dev,check}.changed`). Lesson: S's outputs do not move at the smallest change of its last norm, so a patch that
  moves them is not riding rounding.
- **The look2 comparison:** 0 items whose first error or byte at j* differs, for S and for F (`v26.look2_comparison`). Lesson: scoring
  is exact across jobs, so a number read on these 1,200 items in one job is the number every later job reads.
- **The ieee diagnostic:** `tl.dot` against float64, relative error 7.18e-4 in the default environment and 2.29e-7 under ieee; the
  cached-against-plain |Δ log p| quantiles (50, 90, 99, max) under ieee 7.31e-5, 4.57e-4, 3.10e-3, 5.23e-3 on 60 items, the same size as
  the default's 5.53e-5, 5.08e-4, 2.67e-3, 1.21e-2 (`v26.ieee_diagnostic`). Lesson: TF32 in the chunkwise kernels is not what separates
  the cached and the plain reads; their gap is the same without it.
- **O10, Y37 landed.** Of the 321 items in Y37's population, 136 (42.4%) are completed with one forced byte, 221 with two, 276 with
  three, and 45 need more (`stage_a_forced.json` `Y37_population`); outcome "holds" against the 35% line. Over all 830 S-wrong items:
  260, 483 and 648, and 182 need more (`all_S_wrong`). With one forced byte, per task (`per_task`): spell_inverse 26 of 31, del_word 57
  of 89, spell 27 of 49, ins_word 46 of 93; swap_word 5 of 99, swap_char 7 of 100, ins_char 10 of 95. The rehearsal reads the same
  1,200 published items the real stage A will read and scoring is exact across jobs, so the real stage A's Y37 read will reproduce this
  number; the prediction's wording was committed in `b55c8f80b`, before r1a_2 launched. Lesson: on the copying tasks one decision is
  most of S's shortfall; on the swap and insert tasks it is not.
- **A17, Y33 landed far past its line.** A random 1% of Δ scaled by 100 gives C 0.00 (0 of 1,200), a random 0.1% scaled by 1,000 gives
  C 0.00 (`v26.A17_dare.dare_0.01.C`, `dare_0.001.C`). The 131 and 1,311 most-changed neurons with F's values give C 22.67 and 20.00
  against S's 23.83 (`top_0.001`, `top_0.01`); random neurons dosed to the same realized change give 24.08 and 9.42 (`random_0.001`,
  `random_0.01`), unscaled 23.67 and 23.17 (`random_0.001_unscaled`, `random_0.01_unscaled`). Lesson: the difference cannot be
  sampled, and copying the most-changed neurons lowers C.
- **The unchanged entries of Δ:** 52 of the 805,306,368 body MLP entries are bit-equal between S and F, and 0.095% are within 1e-5
  (`v26.delta_unchanged.body_mlp`). Lesson: every entry moved, so a sparse patch cannot be read off what changed.
- **A18, Y34 landed.** Spearman of `attribution` against exact ablation 0.99978 over 8,191 neurons above the spread at layer 15 on
  dev:del_char:0006 in the default environment, 0.99979 under ieee, top-25 overlap 25, spread 0.0 (`stage_a_attribution.json`
  `check`, `default_0`). Lesson: at the last layer the first-order read ranks neurons as exact ablation does; O14 asks the same below it.
- **The first-divergence table:** 830 S-wrong published items, the deciding byte not a letter on 25 (3.0%), under B6's 10% line
  (`v26.first_errors.sets.published`). Lesson: the deciding byte is a letter almost always, so C51's row is a decision about content.
- **The forced parse check read "differs"** from one read (published:sub_char:010028, a bit at a margin of 4.1e-5 logits, then a
  different byte), now ruled by C56 as "parse differs at a tied bit" (`stage_a_forced.json` `forced_parse_check.S`). Lesson: a byte read
  on a different parse is a different read, so the rule compares bytes only where the parses agree.
- The GPU smoke test's first run is an infrastructure note (`infra/aws_pg/operations/2026-11-09_gpu_smoke_1.md`).

## 2026-11-09, opening O15 (the first edit row), the kinds in the first-divergence table, the margin as a target (C58, C59)

Exploratory, from the stored first-error rows of 2026-11-07 joined with the rehearsal's forced-byte records; never a claim.
- On the eight editing tasks S's first wrong byte is the first edit row on 518 of the 750 S-wrong published items (69.1%); the answer
  starts with an operand of the instruction on 91, the first letter has the wrong case on 18, S goes wrong earlier for another reason on
  84 and inside or after the edit on 39 (`results/look2_first_errors/failure_kinds.json` `total.kinds`). One forced byte completes 168
  of the 518, and 57 of the 72 on del_word (`completed_with_one_forced_byte`). Opening O15 reads it.
- The coordinator's script is in `results/look2_first_errors/` with its output. Reviewed: its rule now lives once, in
  `bytegraft_first_errors.kind`, which stage A's table also uses; an empty S output no longer matches every operand (no row had one, so
  no count moved); the count of wrong teacher-forced picks by `generate`'s rule (`sdt`) sits beside its count by folded rank (del_word
  1.52 against 1.48, sub_char 2.66 against 2.71, per item). 3 of the 750 items have their edit row past the gold's last byte (a deletion
  at the end), where no answer byte can be the edit row.
- Every first-divergence row of the editing tasks now carries `edit_row` and `kind`; the record counts the kinds per task (C58). Y40,
  written before the real item set exists: on the real `dev` items S's first wrong byte is the first edit row on at least 55% of the
  S-wrong items of those tasks, refuted below 40%.
- `attribution` and `ablate_effect` take the margin as a target (C59), the quantity a patch has to turn at the edit row; A18 records its
  Spearman beside the gold logit's.
- **Lesson:** the deciding row of C51 has a name on these tasks, the first edit row, and the name says where an editor should look first.
- Dry runs: core 717, harness 30, arms 1,880, reader 140.

## 2026-11-09, the third review and the coordinator's decisions; O16 (attribution over every body row, C60); the copy map reads the margin (C61)

- **The third review** (`review_2026-11-09_o13_to_c59.md`, copied unchanged): no finding wrong on the real model, 3 unverified
  assumptions, 7 small. Each finding's status: `instruments_2026-11-08.md` §14. The two that change a reading: O13 gains the
  answer-bits-only swap and Y38 is read on it (amended before any O13 data on the real model, U1); C56's tied reads count as rounding
  only up to max(3, 0.25% of the reads), and none left clean is "differs" (U2). The sixth kind (N1) moves 3 of the 750 S-wrong published
  items from "before the edit row, other" (84 → 81) to "no edit row inside the answer" (`results/look2_first_errors/failure_kinds.json`).
- **The rehearsal's copy map (A2), exploratory:** of 300 candidates on 33 `dev` items, 2 gain an item (L0N7828 from the attribution
  list, L3N6267 from the ‖Δ(n)‖ list), and 298 score 0, so the top 50 by gained − lost is the tie order and Y30's overlap of 19 is not a
  reading (`results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a.json` `v26.A2_copy_effect`; rows in
  `board/neurons_topk/copy_effect.json`). The copy map took 3,443.7 s by the job's metrics at 13:35Z (`seconds.copy_effect`). C61: the
  copy map now also reads each item's margin at the deciding row, keeps a ranking by mean margin change, and Y30 is read only with at least
  50 nonzero scores. **Lesson:** single neurons copied from F almost never flip an item (2 of 300 on 33 items), so the copy map must read the
  margin, and an editor should not expect to install the skill by copying F's neurons one at a time.
- **O16, C60:** both read tools take `rows="all"`, every body row up to and including the deciding row; A18 and O14 check it at layers
  0, 5, 10 and 15 with Y41 written before data. On Bolmo that is every body row of the forward, since the body runs on the patches of the
  forced-prefix parse and the deciding row is the last. Known answers on the core fakes: a neuron that acts only at an early row has zero
  deciding-row attribution and nonzero all-row attribution, and only its all-row ablation moves the logit; with no path between rows the
  two variants are equal.
- **Lesson:** a read that sees one row of a sequence cannot judge a change that acts on all of them; the tool has to match the edit.
- **A3, the position graft, Y28 refuted** (exploratory, the 1,200 published items, S at C 23.83; `results/bytegraft/smoke/rehearsal_2/
  board/rounds/R1/stage_a.json`). F's body acting only at the answer rows gives C 20.42, G −3.42 (`v26.A3_position_graft.answer.C`,
  `.G`); only at the test item's instruction rows C 22.50, G −1.33 (`.instruction.C`, `.G`). Y28 predicted more than 9 points from the
  answer rows and under 5 from the instruction rows, refuted if instruction-only is at least answer-only: it is refuted, and neither span
  recovers anything. The checks passed (`check.every_row_equals_body_swap` 1.0, `no_row_equals_S` 1.0, `patch_S_into_S_equals_S` 1.0,
  `row_positions.outcome` "equal within float rounding"). Per task, unexpected and to be read again on the real set: the instruction rows
  alone lift contains_word from 68 to 84 (`instruction.tasks.contains_word`; F 96, and S with F's whole body 67 in
  `results/look2_first_errors/tables.json` `per_task.contains_word`), and drop spell_inverse from 69 to 45. **Lesson:** F's body does
  not work on part of the rows; what its answer rows read was written by its own earlier rows, so the skill is spread over rows, and a
  tool that reads one row sees one end of it (which is why O16 reads every row).
- Dry runs: core 725, harness 30, arms 1,883, reader 140.

## 2026-11-09, O13's first reading (r1a_3); saved records carry their read's version

Exploratory: the rehearsal's `r1a_3` at `d3bec8534`, the 1,200 published items; never a claim. Source:
`results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a.json` as written at 15:16Z, keys under `v26.O13_parse_swap`, and the
per-item records in `rounds/R1/stage_a/parse_swap/items.json`.

- **Y38 refuted as written.** On the answer-bits-only forward, over the 18 F-right S-wrong items whose parses differ from C-1 on, S's
  pick becomes the gold byte on 13 (0.722; the line: under 10%, refuted at 25% or more) and F's pick stays the gold byte on 4 (0.222; the
  line: at least 85%, refuted under 60%) (`Y38_share_S_becomes_gold`, `Y38_share_F_stays_gold`, `Y38_outcome`). Mean margin change S
  +12.65, F −14.94 logits (`all.answer_bits_swap_on_differ_from_C1_on`).
- **The size of it:** 18 of the 350 F-right S-wrong items (5.1%) (`all.differ_from_C1_on`). Per task, items and flips (`per_task`):
  spell_inverse 8 and 7, ins_char 5 and 3, del_word 1 and 1, ins_word 1 and 1, sub_word 1 and 1, del_char 1 and 0, sub_char 1 and 0; none
  on spell, swap_char, swap_word. In all 13 flips the bit of answer byte j*−1 is among the bits that differ (alone on 12;
  published:ins_char:006885 also at offset 3), and S's own wrong pick is a space on 8 of the 13 (7 spell_inverse, 1 del_word). Under S's
  answer bits F's pick stays gold on 1 of the 13 (published:del_word:009315). The record holds no masks, so which model's parse puts a
  boundary at j*−1 is not in it; the reading that S ends the patch early is not checked.
- **The prompt:** the two predictors' prompt bits differ on 62 items: all 34 spell, all 13 sub_char, all 11 ins_char, 2 del_word and 2
  swap_word (`per_task.*.differ_at_prompt`). There the whole-mask swap moves little: S becomes gold on 10 of the 62 and F stays gold on 57,
  mean margin change +0.68 and −0.56 (`all.whole_swap_differ_in_prompt_too`, which holds the 6 items that also differ from C-1 on).
  Identities: 276 items with equal masks, 0 nonzero (`identity`); the prompt-only identity on 56 items, largest difference 0.0
  (`answer_identity`).
- **Lesson:** on about one item in twenty, S's first wrong decision is a boundary bit at the byte before its first wrong byte, which byte
  scoring cannot see and C51's deciding row comes one row after; on the other nineteen the answer's parse is the same in S and F, so the
  skill is not in where the answer's patches end. The two predictors segment character-level prompts differently, and that difference
  does not carry the skill. The third review's U1, which separated the prompt bits from the answer bits, made this readable. Opening O18.
- **The fault that stopped `r1a_3`** (infrastructure note `infra/aws_pg/operations/2026-11-09_gpu_smoke_1.md`): a resumed results table
  handed the new A18 code a record saved by older code without the margin fields. Saved records now carry their read's version; a record
  of another version is moved aside and read again, never silently reused or dropped. The rehearsal's copy map runs at 20 candidates per
  list (`--copy-candidates`), A18 at full size.

## 2026-11-09, GPU test run 3: a gradient cannot reach the boundary predictor (C63); the outcome rule of Y39 and Y41

**GPU test run 3** (`e74c15c0c`, `results/bytegraft/gpu_smoke/3/`): 91 of 99 tests passed; `stageB.fit_rows` failed and 7 tests behind it
did not run. The reset of components built a patch that held a component on the boundary predictor's `k_proj_layer`, and `factor_fit`
indexed a gradient the loss never produced (`KeyError`); `fit` refused the same support with an assertion. The predictor's output is a
hard boundary decision, the fits pass their own mask over it, and the model discards its log probabilities, so its two tensors
`q_proj_layer` and `k_proj_layer` (8,388,608 entries) are off the loss's path; every other tensor of the 263 is on it. No fake support
held a predictor entry, so no dry run met it.

- **The rule (SPEC C63), one code path for every gradient fit:** a tensor the loss never reaches keeps its start values and the record
  lists it; an untrained entry at S's value is dropped from the patch and from N, one at a written patch's value is kept and counted.
  Pruning by gates keeps such an op whole, the swap leaves it, F′'s dense fit lists the two tensors. Round 2's record says its gradient
  arms are compared on what a gradient can reach.
- **The outcome rule:** test run 3 read Y39 and Y41 as "holds" while every checked layer's own check read "not decidable at this size"
  (64 neurons, the check needs 200 above the spread). They now read "refuted" when a decidable layer is below 0.7, else "not decidable
  at this size" when any checked layer is not decidable, else "holds" (C57 amended).
- **Lesson:** gradient descent on the answer-byte loss cannot change the boundary predictor; a written patch can, since the patch
  format allows any tensor. So a comparison between a written patch and a gradient arm compares two different reaches, and the record
  has to say which tensors the gradient could not move. A second lesson: a prediction's outcome must read its layers' own outcomes, not
  their raw numbers.

## 2026-11-09, the rehearsal's stage A at full A18 size (r1a_4), O17, the record at 40a939be7

Exploratory: `r1a_4` at `c9a366a58` on the rehearsal table (`smoke/rehearsal_2/board/`), the miniature `dev` and `check` items and the 1,200
published items; never a claim. Source: `rounds/R1/stage_a.json` as of 19:05Z, keys under `v26`; 34 entries on the table then.

- **A18 at full size** (`A18_attribution`; dev:del_char:0006; 8,192 neurons a layer): check "pass", Spearman 0.99978 gold and 0.99906
  margin at layer 15; deciding-row reads at layers 0, 5, 10: 0.99881, 0.99989, 0.99983 (gold); every-row reads at 0, 5, 10, 15: 0.99731,
  0.99927, 0.99892, 0.99837 (`all_rows.layers.*.spearman`). Y39 holds, Y41 holds, both variants and targets offered from layer 0. About
  6 minutes a read (every-row reads 346 to 348 s), nine reads, about 52 minutes. **The miss:** the every-row gold read at layer 10 needs
  2,593 exact ablations to recover the true top 10 (`all_rows.layers.10.ablations_to_top10`), because L10 N4582 (exact −0.871 logit,
  attribution −0.0071, cancellation 0.029, `guard_top`) is missed; the margin target there needs 21. Row 0's share is under 2.5% at every
  layer; the median cancellation ratio of the top 20 rises with depth: 0.47, 0.59, 0.80, 0.88 (gold, layers 0, 5, 10, 15).
  **Lesson:** a rank correlation over 8,192 neurons can read 0.999 while a top-10 neuron is missed; the recall count (adoption B9) shows
  it; the parse is held fixed in the ablation, so a flipped boundary is not the cause.
- **A2 with the margin** (`A2_copy_effect`; 40 candidates, 33 items): `with_gain` 1, `with_margin_rise` 22, Y30 "not decidable at this
  size" (1 nonzero score). The best single neuron by mean margin change, L7 N1721, +0.128 logits, margin rose on 22 of 33; 7 of the top
  8 by margin come from the attribution list. **Lesson:** the margin ranks where the count cannot, and the skill is spread over many neurons.
- **O17** (`O17_body_split`, the 1,200 published items): attention-only C 21.50 (G −2.33), MLP-only 29.00 (+5.17), whole body 42.33
  (+18.50, 0.03 above look2's). Y42 holds (both under 30.0; the MLP half by one point). The halves do not add: 2.83 against 18.50. Per task,
  MLP-only: del_word 27, ins_word 13, sub_word 49, swap_word 13 (S 11, 7, 12, 1; whole body 63, 61, 81, 36). **Lesson:** F's attention
  alone does nothing for the word tasks and F's MLPs alone do part of the work, most on sub_word; the two sides are co-adapted.
- **O1, O2** (`O1_O2`): body plus decoder on the published items C 49.25 (G +25.42) against the body's 42.33; Y32 read above its line
  of 47. The `dev` reads at mini size: layers {0, 15} 8.33, with the decoder 14.58, layers 0 to 3 13.54.
- **A6** (`A6_gate_rows`): zeroing the 300 neurons' gate rows and zeroing their down columns read the same (C 48.92 both, G −5.42,
  `kl_bits` 0.085, `total` 10.6): with SiLU and no bias a zero gate row makes the activation exactly zero, so the two are one operation, and
  Y29 is an identity, not a prediction; it passed as one (`check.pass`). Random 300 neurons dosed −2.67, unscaled −0.33. **Lesson:** a
  prediction about a difference that cannot exist; say so plainly.
- **A5** (`A5_direction`, 96 `dev` items): the mean direction at layer 8 C 6.25 (G −5.21), a random direction of the same norm 15.62
  (+4.17); Y31 not decidable at this size (one item is 1.04 points); the real set decides.
- **A4** (`A4_scaling_fit`): the rehearsal's 30-step fit changed no item (top and random G 0.0); no information at this fit size.
- **The memory fix held in a real round job:** A4's `top` read after the first fit ran with all its workers, where `r1a_2` died.
- GPU test runs 3 and 4 are in the infrastructure note (`infra/aws_pg/operations/2026-11-09_gpu_smoke_1.md`).

## 2026-11-09, the owner's decision on the order of work: R1 earlier, attention tools before round 3, round 2 cut

The coordinator (Fable 5.2) proposed four changes. The owner's answer, 2026-11-09: "Good, I agree. Please apply your changes. Let's
not get stuck in the weeds. We just want to make sure as we do longer or bigger runs (in terms of time and API money spend) we are not
running anything malformed and we will not waste money or time - Precious resources."

1. **R1, the known-answer run, moves earlier.** It runs right after the rehearsal's stage B (`r1b_1`), on the rehearsal's results table,
   before the real stage A. It was planned after the real stage B. The first paid editor run is then read on a known answer before any
   editor run of rounds 3 to 5. What R1 needs in this order: `HANDOFF.md` §0, step 2.
2. **The editor gets attention reads and writes before round 3:** per-head patching, ablation, a pattern read, the copy effect, and a
   write tool. A code agent builds them in `../interp_research-bytegraft-attn`, branch `research/bytegraft-attn`; they reach the editor
   after review and a GPU test run. The reason is O17 on the 1,200 published items (rehearsal step `r1a_4`, exploratory;
   `s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a.json`, key `v26.O17_body_split`, read
   from the file on 2026-11-09): S 23.83 (`Y42.this_job.S_C`); S with F's attention tensors only 21.50 (`attention.C`, G −2.33); S
   with F's MLP tensors only 29.00 (`mlp.C`, G +5.17); S with F's whole body 42.33 (`whole_body.C`, G +18.50). The two halves' gains
   sum to 2.83 (`Y42.this_job.sum_of_halves_G`) against 18.50 for the whole body. F's attention and MLP changes act together, so an
   editor with MLP tools alone cannot reach the part of the skill that needs F's attention.
3. **Round 2 is cut to about half.** `SPEC.md` §16 holds it at 29.4 GPU-h, 46 entries, 32 fits, no LLM. The freed GPU-hours are a
   reserve for following up findings. Which arms stay is decided before round 2 launches.
4. **No new numbered rules (C..., Y...) are added to `SPEC.md` until the first editor run has ended.** Findings go to this journal.

## 2026-11-09, the round 2 cut: the kept set

The coordinator accepted this cut. `bytegraft_round2` runs it by default (`--arms`, `--twins`; `--arms all --twins all` runs every arm),
and so does the rehearsal's r2 step. GPU-h are assumed, from `SPEC.md` §16's units: a fit 0.43, an entry's reads 0.31 (`dev` and `check`
by four processes 0.162, guards 0.14, the KL forward 0.011). Entries and fits count both caps.

| rank | group | entries / fits | GPU-h | what it decides |
|---|---|---|---|---|
| 1 | S, F, `none` | 4 / 0 | 1.3 | every paired read needs them |
| 2 | LR grid on the default step | 6 / 6 | 4.5 | `fit`'s defaults, and so `default_replay` (§10, "LLM adds") |
| 3 | the default step's shuffled-support copy | 2 / 2 | 1.5 | whether the chosen support matters at all |
| 4 | masked CE, masked KL | 4 / 4 | 3.0 | whether F's distribution adds over the labels |
| 5 | closed form, gain repair | 4 / 0 | 1.3 | whether `solve` or gains alone do the work |
| 6 | low-rank fit | 2 / 2 | 1.5 | which patch form to use at equal N |
| kept | | 22 / 14 | 12.9 | |
| dropped | gain fit, neighbour gains | 4 / 4 | 3.0 | whether fitted gains, or gains in the next layers, add |
| dropped | noise | 2 / 2 | 1.5 | whether a flat-noise step helps on `check` |
| dropped | the other 9 shuffled-support copies | 18 / 12 | 10.8 | whether each arm's gain needs its support |

By these units the full round is 28.2 GPU-h against §16's 29.4. Round 2 runs beside round 3 and does not hold it up (§8), so the cut
changes what reaches rounds 4 and 5, not round 3's first editors.

## 2026-11-09, the R1 preflight (`r1_pre_1`): the known-answer run was solved by subtracting weights

Source: `s3://pg-lineage-769063704696/results/bytegraft/r1/r1_pre_1/out/`, launched at `2eb960882` with limits of $2, 10 turns and
1,800 kernel seconds; STATUS `exit=0`. Read from the files on 2026-11-09.

- **Numbers.** `metrics.json` `meter`: 11 turns, $0.227 at list prices, 469 kernel s, 2,183 wall s, 1 check, 1 commit. `r1_pass`:
  C_F_dev 48.58 and C_S_dev 44.42 (F and F_def by `decode` on smoke_7's 1,200 `dev` items, `r1_dev.json`), commit_dev 48.58, N 614,400
  (the cap), pass true. `r1_reasons.standing_commit`: 300 named, 300 planted, 300 both, precision 1.0, recall 1.0.
- **What the editor did** (`calls.jsonl`). Turn 2 subtracted S's state from F's, tensor by tensor. Turn 3 took F − S on the down
  projections of layers 12 to 15. Turn 4 found it nonzero in exactly 300 columns (32, 42, 72, 154), 614,400 numbers, the cap. Turn 6
  copied them with `write_neuron`, each with the reason "F-S delta nonzero in down column of L<l> n<n>; F's diff is exactly these 300
  columns" (`patch_reasons.jsonl`, 300 rows). Turn 5's `check` was refused (`bad_meta`): it named a `sparse_patch` with a tool label of
  its own. The one `check` read 46.0.
- **What it shows.** On the real models, through the API: the tools, the reasons file, scoring, the meter, the limits, goal text v3
  (it quoted 48.6 and 44.4, `r1_dev.json`'s reads, and named no folder) and the same-item pass rule all work, for $0.23. Every turn's
  model was `claude-opus-5-5`.
- **What it does not show.** Any reasoning about mechanism: F − F_def is the answer, and subtraction found it in four turns. And the
  defect is 4.17 points on these items (`r1_dev.json` `gap_dev`) against a 2-point rule, so recovering 2.17 points would also pass.
- **Timing.** The `check` call took 21:15:19Z to 21:33:03Z: S's own rows on `check`, read once per run (2,400 items, done at
  21:24:39Z, `S_check/items.parquet`), then the patch's read (2,400 items, 532 s), each by `decode` in one process. The commit took
  284 s, near the 267 s of `t_dev` the goal text gave. The goal text gives no time for `check`.
- **Decision (coordinator).** The full $25 R1 as designed is not run: it would repeat this. A known-answer test that subtraction
  cannot solve is opening O19 (`openings_2026-11-09.md`), not built now.
- **Lesson:** a known-answer test whose donor holds the answer as a weight difference tests the plumbing, not the method. The planted
  answer must be out of reach of subtraction, and the defect large against the pass rule.

## 2026-11-09, the exploratory preflight from S (`explore_pre_1`): the editor ran the gradient comparison, not the method

Source: `s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_1/out/`, launched at `b81d8420d` (before the head tools
were merged), goal text v3, no data folder, limits of $3, 25 turns and 3,600 kernel seconds; STATUS `exit=0`. Exploratory, smoke_7's
items; never a claim. Read from the files on 2026-11-09.

- **Numbers.** `metrics.json` `meter`: 26 turns, $0.727 at list prices, 2,753 kernel s, 5,165 wall s, 2 checks, 2 commits.
  `r1_dev.json`: S 15.25 and F 48.58 on smoke_7's 1,200 `dev` items (`C_S_dev`, `C_F_dev`). `result.json`: the last commit 21.75 at N
  9,830,387 (the first 20.00 at the same N, `manifest.jsonl`); both `check` reads 20.0.
- **What it did** (`calls.jsonl`). Turns 1, 2 and 4 to 7 read the library's source with `help` and `inspect`; turn 3 measured F − S per
  tensor; turns 8 to 10 tried a split of the cap over SVD components, scored on 240 `dev` items; turn 13 took `rank_delta("grad",
  k=1600)`; turn 14 ran `fit` on the gate, up and down slices of those 1,600 neurons (700 steps, 1.8M tokens), and turn 20 continued it
  450 steps. Both commits' evidence names the ranking, not an item.
- **Which tools** (`tool_use.jsonl`, 18 library calls): `size` 3, `score_many` 3, `state` 2, `rank_delta` 2, `fit` 2, `work_patch` 2,
  `save_patch` 2, `dev_items` 1, `guard_proxy` 1. No call to `acts`, `patch`, `step`, `ablate_effect`, `copy_effect` or `write_neuron`.
- **Memory.** Turn 16's `check` was refused (`free_gpu_memory`, 6.7 GB free, 10 needed). It cost a turn and no check: three `check`
  calls, `meter.checks` 2.
- **Why.** Goal text v3 (1,528 characters, `conversations/1.json`) says "Every tool is open. Read weights, run the model, take
  gradients, write values, fit, solve, search, chain them" and names no per-item tool. The python tool's description, sent with every
  request with or without a folder (`AnthropicBackend.request`; `tools_for` drops only `attribution`), lists every helper by name but
  gives no signature and no description, so the editor read source for six turns.
- **Lesson:** the goal text decides the method. Told that every tool is open, with no method and no tool reference, the editor ran the
  comparison we already run by script.
- **GPU test run 5** (`results/bytegraft/gpu_smoke/5/out/metrics.json`, the head tools on the real models, mini_8's items): the seven
  `tool.head_*` tests passed: `head_patch_identity` 17.71 s, `head_patch_one_row` 2.79 s, `head_patch_from_F` 6.70 s,
  `head_ablate_effect` 0.91 s, `head_pattern` 3.01 s, `head_copy_effect` 11.30 s, `write_head` 2.17 s. The job was killed (STATUS
  `exit=137`) after `stageA.published_reads`, before the stage B and round 2 tests ran; those are not known (infrastructure note).
- **Goal text v4** (`GOAL_V4` in `infra/pg/bytegraft_loop.py`, a new hash) follows: the method of `MISSION.md` item 7 as the work to
  do, the facts already measured with their sources in its comment, `fit` and `rank_delta` only on a support chosen from item-level
  evidence, explore_pre_1's 21.8 at 9,830,387 numbers as the score to beat with fewer numbers, a tool reference built at launch from
  the library's docstrings, the memory line, and S's and F's `dev` rows in the kernel's inputs when the run reads them first.

## 2026-11-10, the exploratory run `explore_pre_2` (goal text v4): an item-led support, with the gain coming from the fit

Source: `s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_2/out/`, launched at `27a45579f` with goal text v4, no data
folder, `--dev-bases`, `--s-check-rows` from explore_pre_1, limits of $6, 50 turns and 5,400 kernel seconds (`args.json`); STATUS
`exit=0`. One run, on throwaway items (smoke_7); exploratory, never a claim. Read from the files on 2026-11-10.

- **Numbers.** `metrics.json` `meter`: 46 turns, $1.231 at list prices, 4,384 kernel s, 6,893 wall s, 3 checks, 3 commits; ended by
  the editor (`result.json` `reason` editor_finished). `r1_dev.json`: S 15.25, F 48.58 on smoke_7's 1,200 `dev` items. Commits
  (`manifest.jsonl`): 27.17 at N 9,200,894; 26.17 at 8,537,342; 27.08 at 8,537,341 (the one that stands). explore_pre_1's stands at
  21.75 with 9,830,387. Every `check` read 24.0 as shown (the Ladder); unrounded (`check/<n>/totals.json` `totals.C`) 24.71, 24.21, 25.54.
- **The gain on `check`, unrounded and paired.** S on the same 2,400 `check` items (`S_check/items.parquet`, explore_pre_1's read,
  identical rows) scores 14.42. The standing patch's `check` read (`check/3/items.parquet`) is 25.54: +11.12 points, 95% interval 9.75
  to 12.46 (paired bootstrap over items within each task, 10,000 draws, seed 20261105), 316 items gained and 49 lost. explore_pre_1's
  last patch on the same items (`explore_pre_1/out/check/2/`) is 21.17, +6.75 (5.50 to 8.00); explore_pre_2 over explore_pre_1, paired,
  +4.38 (3.08 to 5.67). Script and output: `results/explore_pre_2/check_gain.py`, `check_gain.json`.
- **Tools** (`tool_use.jsonl`): `write_neuron` 1,388, `head_patch` 321, `patch` 286, `step` 21, `head_copy_effect` 8, `size` 8,
  `head_pattern` 6, `write_head` 5, `work_patch` 5, `score_dev` 5, `guard_proxy` 5, `state` 4, `work_model` 3, `fit` 3, `save_patch` 3,
  `rank_delta` 2, `load_patch` 2, `acts` 1, `dev_items` 1, `reset` 1, `ablate` 1. No `help`; it still read `fit`'s source with `inspect`
  (turns 16 to 20).
- **The support** (`commits.jsonl`, the last commit's evidence): layer 12 heads 3 and 6 whole; the q and k weights of layer 13 heads 4,
  9 and 13; about 790 MLP neurons in layers 4, 8, 10, 11, 13 and 14, chosen inside the layers its whole-layer patches named, ranked by
  `rank_delta("grad")` on 36 items S gets wrong and F gets right.
- **The editor's own findings** (`notes/final.md` and the notes it wrote to `/work/NOTES_editor.md`, kept only in `calls.jsonl` calls 41
  and 43; its statements, not ours): no single layer flips most items; attention in layer 13 moved spell:0003 from −4.0 to +0.6 and
  del_word:0001 from −0.2 to +4.8; on spell:0003 S's layer 13 heads 4 and 13 put 0.56 to 0.62 of their attention on " the" and F's 0.41 to
  0.53 on the word to spell; copying F's weights unfitted changed nothing and all the gain came from the fit; removing the fitted patch's
  76 layer-13 neurons took a 96-item subset from 31.25 to 13.5, below S; F's MLP activations patched into S often made the answer worse;
  activation patches of the top `rank_delta("grad")` neurons flipped no item; the patch's output on the 400 `guard_proxy` rows is
  byte-identical to S's; F splits one prompt into one more segment than S.
- **Cautions.** One run, on throwaway items. The two runs' fits are not matched (`fit_log.jsonl` data ids, 40 rows a step, and the
  calls): explore_pre_1 ran 700 + 450 = 1,150 steps, each fit stopped at its step limit under caps of 1.8M and 1.2M tokens (46,000 rows);
  explore_pre_2's standing patch went through 2.5M + 1.5M + 1.5M = 5.5M tokens, 1,385 + 832 + 831 = 3,048 steps, each stopped at its token
  cap (121,920 rows), from seeds 0, 0 and 1. The rounded `check` hid a 1.3-point spread between its commits.
- **Reasons.** The standing commit keeps no reason row: `manifest.jsonl` `reasons` is empty and `unexplained.count` is 792, while
  `patch_reasons.jsonl` holds 1,393 rows. Each row records the hash of the values written, and the fit changed every value afterwards.
- **Next, prepared, not launched:** the matched gradient comparison (`launch_editor.sh matched`, the editor job's script backend, no
  LLM) and the full-allotment run `explore_1` from commit 3 with these notes (`studies/bytegraft/results/explore_pre_2/notes_for_next.md`).

## 2026-11-10, the matched gradient comparison (`matched_1`): at 8.5M numbers it ties the editor's item-led patch

Source: `s3://pg-lineage-769063704696/results/bytegraft/explore/matched_1/out/`, the editor job's script backend at `298a9174b` (no
LLM; `infra/pg/bytegraft_matched_grad_script.json` as it stood then), smoke_7's items, `--s-check-rows` from explore_pre_1; STATUS
`exit=0`. Exploratory, never a claim. Read from the files on 2026-11-10.

- **What ran** (`calls.jsonl`): the 1,389 neurons ranked first by `rank_delta("grad")` on its default items, 8,534,016 numbers written
  at F's values; then three fits on that support, 2.5M, 1.5M and 1.5M tokens with seeds 0, 0 and 1, each stopped at its token cap after
  1,385, 832 and 831 steps (`fit_log.jsonl`: 55,400, 33,280 and 33,240 rows, the same as explore_pre_2's three fits).
- **Numbers.** `result.json`: the commit 28.25 on dev at N 8,534,014, against explore_pre_2's 27.08 at 8,537,341. On the 2,400 `check`
  items (`results/explore_pre_2/check_gain.json`, extended): S 14.42, explore_pre_2 25.54, matched_1 26.29 (+11.88 over S, 9.83 to
  13.88). explore_pre_2 minus matched_1: −0.75 points, 95% interval −2.71 to 1.21 (paired bootstrap within task, 10,000 draws, seed
  20261105; 290 items gained, 308 lost). Per task on `check`, explore_pre_2 / matched_1 (`per_task`): sub_word 56.5 / 46.5, spell
  22.5 / 14.0, del_word 40.5 / 38.0, ins_word 35.5 / 39.5, swap_word 6.0 / 9.5, spell_inverse 24.5 / 52.0.
- **Reading.** At 8.5M numbers and equal fit tokens, the editor's item-led support and a gradient ranking score the same on `check`;
  the earlier gap of 4.38 points over explore_pre_1 was the fit budget. The two patches differ by task: spell_inverse 52.0 against
  24.5 for the ranking, sub_word and spell for the editor's.
- **The supports** (the commits' `manifest.jsonl`; neither keeps a reason row, so `unexplained.neurons` lists every changed neuron):
  they share 170 neurons. explore_pre_2's 792 neurons sit in layers 4, 8, 10, 11, 13 and 14, with 5 heads; matched_1's 1,389 neurons
  sit in all 16 layers, most in 15 (154), 10 (136) and 11 (128). The shared 170 are in layers 4 (19), 8 (29), 10 (35), 11 (30), 13 (26)
  and 14 (31).
- **Lesson:** at this size the fit does the work; the choice of units has to be tested where the size is small.
- **Opening:** which of the ranking's units carry its spell_inverse score (52.0 against 24.5), and whether the 170 shared neurons
  carry what the two patches have in common. Not built now.
- **Next, prepared, not launched:** the same ranking at 1,000,000 numbers (`matched_1m_1`, the script now takes the size and the fits
  from the launch), then `explore_1` from S at a cap of 1,000,000 with the score to beat taken from `matched_1m_1`
  (`scripts/beat_from_run.py`) and the notes `results/explore_pre_2/notes_for_explore_1.md`, which open with these facts.

## 2026-11-10, the body split on log-odds, the rehearsal table read again, and the next runs

Exploratory, never a claim. No GPU. Each number read at its file on 2026-11-10; the table with every key is `HANDOFF.md` §0 (a).

- **The split on log-odds** (`results/body_split_logodds/`: `body_split_logodds.py` on the five stored parquet files of `r1a_4`'s
  stage A, rerun on fresh copies, output equal byte for byte). Readout: the log-odds of the gold byte at S's first wrong byte, on rows
  where each state wrote S's prefix; 914 S-wrong items, 733 usable, 317 of them right on F. On those 317: attention only +0.06
  (−0.09 to 0.24), MLP only +1.81 (1.56 to 2.07), whole body +3.00 (2.71 to 3.29), interaction +1.13 (0.87 to 1.38), about 38% of
  the whole. On the 244 editing-task items among them: +3.78 whole, +1.57 interaction.
- **Correction of the O17 reading.** On accuracy the two partial swaps summed to 2.83 of the body swap's 18.50 points
  (`stage_a.json` `v26.O17_body_split.Y42.this_job.sum_of_halves_G`), which read as an interaction of most of the gain. On log-odds
  the interaction is about 38%. Accuracy is a threshold, so it put the parts near zero. The attention change still gives nothing
  alone and pays only with the MLP change. A claim about interaction or location is made on a continuous readout from now on.
- **The dose.** S + 0.5·Δ reads 31.5, 7.67 of 30.50 points (look2 `twin_alpha_0.5`). The rehearsal's α line on 96 `dev` items
  (`board.jsonl` `R1.alpha.all.*`) gains +4.17 at 0.5, +10.42 at 0.7, +20.83 at 0.8 and +27.08 at 0.9, against F's +37.50. Not yet
  read on log-odds; a threshold could produce the late rise.
- **The layer map** (`layer_map.json`, 96 `dev` items): single layers −5.2 to +3.1; the last k layers negative through k = 9, +13.5 at
  k = 16.
- **Copies of the top of Δ with no fit** (`board.jsonl` `R1.keep.{norm,svd,grad,random}.*`, 96 items each): no selector gains on
  `check` at 10⁵ or 10⁶ numbers (norm, svd and random at or below S on both sets). The gradient ranking gains on `dev`, +6.25 and
  +7.29, and loses on `check`, −1.04 and −6.25.
- **The token-level model O** (look2 `steps.L8`): O 22.0, O with F's whole body 26.0, with no training; sub_word 15 to 51, ins_word 8
  to 34, del_word 8 to 30, swap_word 1 to 15; spell 51 to 33, spell_inverse 54 to 33. Half of F's body reads 27.08. S's body equals
  O's by hash, so a body-only patch for S applies to O as it is. Why it matters now: the editor's patch and the gradient ranking's
  tie on S's `check` (25.54 and 26.29); transfer to O is a second axis that can separate them.
- **Decisions** (coordinator, 2026-11-10): scripted comparison arms at 1,000,000 and 8,537,341 numbers (gradient ranking, random
  neurons, LoRA from zero, LoRA from Δ's top singular components); rank-1 writes for the editor; `o_transfer_1`, the stored patches
  scored on O; `reads_1`, dose and depth by part on log-odds; then `explore_1` from S at a cap of 1,000,000. Order and reasons:
  `HANDOFF.md` §0 (c) and (e); openings O20 to O28 in `openings_2026-11-10.md`.

## 2026-11-10, `o_transfer_1`: patches fitted inside S raise O more than F's whole body does

Source: `s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/metrics.json` (`steps.<state>`, `steps.compare`,
`steps.checked`), `bytegraft_look2 --part otransfer` at `b9788171a`, g6e.4xlarge, STATUS `exit=0`, 13.9 minutes from launch to STATUS.
smoke_7's 1,200 published items by `token_decode`; C is the mean over the 12 tasks of the percent correct, raw. Exploratory, never a claim.

| state on O | N | C | minus O (95%) | gained / lost | del / ins / sub / swap_word | spell / spell_inverse | eos stops |
|---|---|---|---|---|---|---|---|
| O | | 22.00 | | | 8 / 8 / 15 / 1 | 51 / 54 | 0 |
| O with F's whole body | | 26.00 | +4.00 (1.75 to 6.25) | 134 / 86 | 30 / 34 / 51 / 15 | 33 / 33 | 163 |
| editor, `explore_pre_2` commit 3 | 8,537,341 | 33.92 | +11.92 (9.50 to 14.25) | 206 / 63 | 44 / 37 / 68 / 11 | 42 / 53 | 2 |
| ranking, `matched_1` commit 1 | 8,534,014 | 31.42 | +9.42 (6.42 to 12.33) | 243 / 130 | 54 / 33 / 53 / 20 | 42 / 65 | 1 |
| `explore_pre_1` commit 2 | 9,830,387 | 29.25 | +7.25 (5.25 to 9.25) | 133 / 46 | 40 / 24 / 46 / 13 | 53 / 54 | 0 |

- **The job reproduced both known numbers**: O 22.00 and O with F's whole body 26.00, as look2 `steps.L8` read them (22.0, 26.0).
  `steps.checked.body_equals_O` is true. Paired, within task, 10,000 draws, seed 20261105 (`steps.compare`): editor minus F's whole
  body +7.92 (5.17 to 10.67); ranking minus editor −2.50 (−5.00 to 0.08); `explore_pre_1` minus editor −4.67 (−7.00 to −2.25).
- **What it shows.** Stored patches written for S raise O with no training on O, by more than F's whole body (26.00) or half of its
  change (27.08, look2 `steps.L8`, word tasks 24 / 16 / 44 / 3). The editor's patch gives O about the word-task scores it gives S
  (on S, smoke_7 `dev`: 45 / 33 / 59 / 11, `explore/explore_pre_2/out/result.json` `dev.tasks`). It loses fewer of O's right items
  than the ranking's patch, 63 against 130.
- **What it does not show.** One job, throwaway item sets, published items that are exploratory, raw C. The editor-against-ranking
  difference does not exclude 0. On S the two tied on `check` (25.54 and 26.29).
- **A reading to test, not a result:** F's body change holds a part adapted to F's byte interface, which O does not have; a patch
  fitted inside S keeps the skill without that part. F's body in O stops at end of text on 163 items; the patches on 0 to 2.
- **Refuted assumption.** `SPEC.md` §8 item 11 calls F's body in O "W2's ceiling". Three patches exceed it here (pointer in §11.1).
- **Next:** `o_transfer_2` with its controls (`--copy`, F's values on the same support; `--blend` at 0.5 and 1.5; per-task items
  lost against O and answer lengths), and the scripted arms' commits when they have run. Opening O29.

## 2026-11-10, research pass 4 and what it corrected; `r2_2` completes the rehearsal chain

Source: `research_pass_2026-11-10.md` (commit `ed4e11bf2`), sections A, B, E and "What this changes". Corrections to entries above,
which stay as written:
- **The O29 reading in the `o_transfer_1` entry** ("F's body change holds a part adapted to F's byte interface") is replaced by
  Bolmo's own mechanism (§3.2.1, as the pass reads it): S's Stage-1 interface was trained to copy O's (the first 4 global layers'
  states and O's output likelihoods), and F's Stage 2 retrained it. Transfer to O therefore cannot by itself tell mechanism from
  fit. Refuter of the copy reading: S fitted to gold bytes with no F does not transfer as well.
- **What stays new in `o_transfer_1`:** a patch fitted on 0.8% of the body's entries (8,537,341 of 1,073,872,896), byte to token,
  above both the whole and the half of F's change. Known: a full delta crosses an interface change with the body aligned (Bolmo §5.2,
  token to byte, scale 1), scales below 1 after a tokenizer change (Zero-Shot Tokenizer Transfer, Chat Vector), a gradient-selected
  subset beating the full delta on another base (GradFix, same tokenizer). Half above whole (27.08 against 26.00) is one comparison
  on one item set.
- **X1 row 1 is published for RL** (Cai et al. 2510.00553), and the (when, what) reading of a rank-1 component is a published
  interpretation (Cai et al. App. E; Steer2Edit 2602.09870). Updated: `HANDOFF.md` §0 (e) 1, 2, 5; `MISSION.md` item 4 of the
  2026-11-10 section; `IDEAS.md` X1, X3, X6; opening O29 with the reviewer's five controls.
- **Control (1) built:** `--lam NAME=L1,L2,...` in `bytegraft_look2 --part otransfer`, O + λ·(F − S) on the body; λ 1 is asserted
  in the job to give the state root of O with F's body.
- **`r2_2`** (`smoke/rehearsal_2/r2_2/out/metrics.json`, launched from `1e9888c3f`): STATUS `exit=0`, `elapsed_s` 4,138.5,
  `entries` 20, last entry `R2.100000.masked_kl_anchor.twin`. With `r1a_4` and `r1b_1` this completes the rehearsal chain.

## 2026-11-10, `o_transfer_3`: the controls on O; the fit carries the gain, and no strength of F's change reaches the editor's patch

Source: `s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_3/out/metrics.json` (`steps.<state>`, `steps.compare`),
`bytegraft_look2 --part otransfer` at `cc810641b`, STATUS `exit=0`. It holds `o_transfer_2`'s copies and blends, so `o_transfer_2`
was not launched. O on the 1,200 published items by `token_decode`; raw C; word mean is the mean of del, ins, sub and swap_word.
Reproduced in the job: O 22.00, F's whole body 26.00, the three patches 33.92, 31.42 and 29.25, and λ 0.5 at 27.08 (look2 L8's half).

| state on O (`steps` key) | C | minus O (95%) | word mean | spell / spell_inverse | eos stops |
|---|---|---|---|---|---|
| F's values on the editor's support, no fit (`copy_explore_pre_2_c3`) | 16.42 | −5.58 (−8.00 to −3.08) | 5.2 | 26 / 45 | 12 |
| F's values on the ranking's support, no fit (`copy_matched_1_c1`) | 17.92 | −4.08 (−6.67 to −1.50) | 10.0 | 19 / 50 | 3 |
| the editor's patch × 0.5 (`explore_pre_2_c3_x0_5`) | 28.25 | +6.25 (4.50 to 8.08) | 19.2 | 53 / 58 | 1 |
| the editor's patch × 1.5 (`explore_pre_2_c3_x1_5`) | 25.58 | +3.58 (0.92 to 6.17) | 42.2 | 6 / 14 | 66 |
| the editor's patch (`explore_pre_2_c3`) | 33.92 | +11.92 (9.50 to 14.25) | 40.0 | 42 / 53 | 2 |
| F − S on the body at λ 0.8 (`lam_0.8`) | 28.75 | +6.75 (4.58 to 8.83) | 30.0 | 53 / 48 | 152 |

- **The λ line** (`lam_<λ>.C`, λ 0.1 to 1.5 in steps of 0.1): 23.50, 24.50, 25.25, 25.75, 27.08, 28.08, 28.75, 28.75, 27.92, 26.00,
  23.50, 15.75, 6.92, 3.75, 0.67. Word mean at most 32.5 (λ 1.0). End-of-text stops 5 at λ 0.1, 152 at 0.8, 181 at 1.2.
  λ 0.8 minus the editor's patch −5.17 (−7.92 to −2.42); minus the ranking's −2.67 (−5.83 to 0.58); λ 0.7 gives the same C.
- **Readings, each a reading and not a result.** The fit, not the support and not F's values, carries the gain: F's values copied
  onto either support with no fit lower O, as no-fit copies of Δ gave S no gain on `check` (2026-11-10 entry above). The editor's patch
  sits near its best strength. No strength of F's whole change reaches the editor's patch on these items; the best λ was picked on
  the same items, which favours λ. The ranking's patch is not separated from the best λ.
- **Status:** control (1) of opening O29 is done for these items; (2) to (5) stand as listed there. Not shown: a second item set,
  intervals adjusted for picking λ.

## 2026-11-10, the scripted arms at about 1,000,000 numbers: the gradient ranking beats a random support by 4.04 points on `check`

Source: `s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_{grad,random,lora_svd}_1/out/` (`result.json` `dev.C`, `N`;
`check/1/items.parquet`), the editor job's script backend at `b88570fad`, smoke_7's items, fits of 2.5M, 1.5M and 1.5M tokens (seeds
0, 0, 1), STATUS `exit=0` each. S's rows: `explore_pre_1/out/S_check/` (each arm's copy is equal). Intervals:
`results/arms_1m/arms_1m.py` and its output `arms_1m.json` (paired within task, 10,000 draws, one generator seeded 20261105).

| arm | N | dev | check | check minus S (95%) | gained / lost |
|---|---|---|---|---|---|
| gradient ranking (`m1m_grad_1`) | 995,328 | 23.25 | 22.12 | +7.71 (6.33 to 9.04) | 249 / 64 |
| random neurons (`m1m_random_1`) | 995,328 | 19.08 | 18.08 | +3.67 (2.67 to 4.67) | 127 / 39 |
| low rank from Δ's top singular components, default rate (`m1m_lora_svd_1`) | 999,424 | 18.42 | 17.42 | +3.00 (1.87 to 4.13) | 139 / 67 |

- S on the 2,400 `check` items: 14.42. Gradient ranking minus random +4.04 (2.79 to 5.29); low rank minus random −0.67 (−1.79 to
  0.42). Per task on `check`, S / ranking / random / low rank: sub_word 9.0 / 40.0 / 23.5 / 9.0; del_word 5.5 / 27.0 / 19.0 / 15.0.
- **Readings.** At this size the choice of units is worth 4.04 points over a random support; a random support still gains; the bar
  for an editor run at 1,000,000 is 22.12 on `check`. The low-rank arm ran at one default rate, so it is not yet the field's LoRA.
- **Not yet run:** LoRA in PEFT's form at three rates plus one fp32 run (`m1m_lora_lr1e-4_1` running at 08:46Z), `random_ce`, and
  the arms at 8,537,341.
- **Metering fault:** each arm's `meter.json` reads $0.014 and writes a spend row for key 1, priced from the script backend's
  stand-in replies (`explain/responses/*.usage.jsonl`: `message_id` `msg_script_*`, latency 0). No API call was made. To fix in code.

## 2026-11-10, LoRA in the field's form (`m1m_lora_lr1e-4_1`): 753,664 numbers, +17.62 on `check`, ahead of every neuron arm and the editor's patch

Source: `s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/` (`result.json` `dev.C`, `N`; `check/1/items.parquet`;
`calls.jsonl` calls 1 and 2 for the settings), the editor job's script backend at `9872f2123`, arm `lora`, smoke_7's items, STATUS `exit=0`.
A rank-1 term on each of the 112 2-D body weights (64 attention: q, k, v, o; 48 MLP: gate, up, down), in PEFT's form S + (α/r)·U·Vᵀ with
α = 32, U = 0, V uniform in ±1/√n, one rate 1e-4 for U and V; fits of 2.5M, 1.5M and 1.5M tokens (seeds 0, 0, 1; 1,385, 832 and 831
steps, each stopped at its token cap); BF16 autocast forwards; F the fit's teacher; no F weights copied. Intervals: `arms_1m.py`,
extended, output `results/arms_1m/arms_1m.json` (paired within task, 10,000 draws, one generator seeded 20261105).

| on the 2,400 `check` items | N | dev | check | LoRA minus it (95%) | gained / lost | key in `arms_1m.json` |
|---|---|---|---|---|---|---|
| S (F on `dev` 48.58, `r1_dev.json`) | | 15.25 | 14.42 | +17.62 (15.92 to 19.33) | 512 / 89 | `runs.m1m_lora_lr1e-4_1.vs_S` |
| gradient ranking, 162 neurons (`m1m_grad_1`) | 995,328 | 23.25 | 22.12 | +9.92 (8.17 to 11.62) | 362 / 124 | `m1m_lora_lr1e-4_1_minus_m1m_grad_1` |
| matched gradient ranking (`matched_1`) | 8,534,014 | 28.25 | 26.29 | +5.75 (3.88 to 7.58) | 343 / 205 | `m1m_lora_lr1e-4_1_minus_matched_1` |
| the editor's patch (`explore_pre_2` commit 3) | 8,537,341 | 27.08 | 25.54 | +6.50 (4.83 to 8.21) | 304 / 148 | `m1m_lora_lr1e-4_1_minus_explore_pre_2` |
| LoRA (`m1m_lora_lr1e-4_1`) | 753,664 | 35.08 | 32.04 | | | `runs.m1m_lora_lr1e-4_1.C` |

- **Per task on `check`, S / LoRA** (`per_task`): del_word 5.5 / 46.0, ins_word 15.0 / 43.0, sub_word 9.0 / 70.5, swap_word 0.0 / 13.5,
  spell_inverse 7.5 / 38.5, contains_char 48.5 / 66.0, contains_word 55.5 / 65.5, spell 20.5 / 24.5; each character edit at most 10.0.
- **One right, one wrong** (`check/1/items.parquet`): sub_word:0000, " wanted " with " seen ": LoRA writes "Sarah was very scared and
  seen to run away." (the gold; its output's probability 0.43), S "Sarah saw saw saw ...". sub_word:0007, " she " with " security ":
  LoRA writes "security counted and counted until she reached thirty." (probability 0.18), replacing the first word "She", not "she".
- **Reading.** The coordinator predicted that the choice of units would decide at small sizes. The form decided far more: one rank-1
  term per matrix against whole neurons, +9.92 over the gradient ranking with 24% fewer numbers, where the ranking beat random neurons
  by 4.04. The earlier low-rank arm (Δ's top singular components, default rate 1e-5, not PEFT's form; `m1m_lora_svd_1`, +3.00) would have
  hidden this. Research pass 4 §E and the review of 2026-11-10 (C6, C7) are why this arm was run correctly.
- **Not yet known:** the rates 3e-5 and 3e-4 (3e-4 running), one fp32 run (C7), other skills (`guard_proxy`). The arms differ in more
  than form: the neuron arms start at F's values on their units and the scripted ones fit at the default rate 1e-5; LoRA starts at S,
  copies none and fits at 1e-4. So this is not yet a test of form alone.
- **Lesson:** the comparison is run in the field's own form before it is believed weak.

## 2026-11-10, `o_transfer_4`: the arms at about 1,000,000 numbers on O; the LoRA patch equals the editor's with 11 times fewer numbers

Source: `s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_4/out/metrics.json` (`steps.<state>`, `steps.compare`),
`bytegraft_look2 --part otransfer` at `54bcc27bf`, STATUS `exit=0`. O on the 1,200 published items by `token_decode`; raw C; intervals
paired within task as the job computes them. Reproduced in the job: O 22.00, F's whole body 26.00, the editor's patch 33.92
(`o_transfer_1`). "Gain on S" is on the 2,400 `check` items (`results/arms_1m/arms_1m.json`, `results/explore_pre_2/check_gain.json`).

| state on O (`steps` key) | N | C | minus O (95%) | gained / lost | del / ins / sub / swap_word | spell / spell_inverse | eos stops | gain on S |
|---|---|---|---|---|---|---|---|---|
| O (`O`) | | 22.00 | | | 8 / 8 / 15 / 1 | 51 / 54 | 0 | |
| F's whole body (`O_with_F_body`) | | 26.00 | +4.00 (1.75 to 6.25) | 134 / 86 | 30 / 34 / 51 / 15 | 33 / 33 | 163 | |
| the editor's patch (`explore_pre_2_c3`) | 8,537,341 | 33.92 | +11.92 (9.50 to 14.25) | 206 / 63 | 44 / 37 / 68 / 11 | 42 / 53 | 2 | +11.12 |
| LoRA (`m1m_lora_lr1e-4`) | 753,664 | 33.67 | +11.67 (8.83 to 14.58) | 254 / 114 | 52 / 34 / 74 / 20 | 35 / 54 | 208 | +17.62 |
| gradient ranking (`m1m_grad`) | 995,328 | 28.17 | +6.17 (4.08 to 8.33) | 132 / 58 | 34 / 19 / 52 / 6 | 47 / 53 | 0 | +7.71 |
| random neurons (`m1m_random`) | 995,328 | 24.33 | +2.33 (0.58 to 4.08) | 78 / 50 | 16 / 15 / 38 / 6 | 43 / 53 | 0 | +3.67 |
| low rank from Δ's top components (`m1m_lora_svd`) | 999,424 | 23.67 | +1.67 (−0.17 to 3.50) | 81 / 61 | 21 / 11 / 31 / 2 | 37 / 62 | 79 | +3.00 |

- **Pairs** (`steps.compare`): LoRA minus the editor's patch −0.25 (−2.83 to 2.42), 128 gained, 131 lost; random minus the gradient
  ranking −3.83 (−5.58 to −2.08). Word-task mean: LoRA 45.0, the editor's patch 40.0. Of LoRA's 114 items lost against O, 48 are
  contains_char, 25 spell, 18 spell_inverse; of the editor's 63, 20, 17 and 14 (`steps.<state>.against_O.lost_by_task`).
- **Readings, each a reading and not a result.** Every fitted patch carries over (low rank from Δ's interval includes 0), roughly in
  step with its gain on S, as "S's interface copies O's" predicts (Bolmo §3.2.1, research pass 4). On O the LoRA patch equals the editor's with 11 times fewer numbers. The LoRA
  patch was 6.50 ahead on S and is level on O; it loses more of O's right items (114 against 63) and ends more answers with eos (208
  against 2). So the item-led patch may keep more of its gain across the interface.
- **A lead, not a finding:** two patches of different size, and the S gains are on `check` while the O scores are on the published
  items. Test: the same comparison at equal N, and the per-item rows (`otransfer_<state>.parquet`) of which O-right items each breaks.
- **Lesson:** a patch's score on S does not fix its score on O, so both are read for every patch.

## 2026-11-10, GPU test run 6: the rank-1 tools on the GPU, the QK recipe's measured example, and `fit_terms`' size check

Source: `s3://pg-lineage-769063704696/results/bytegraft/gpu_smoke/6/out/metrics.json` (`counts`, `tests.<name>`), `bytegraft_gpu_smoke` at
`54bcc27bf` on `bank/mini_8`, ten tests selected, STATUS `exit=1`, `elapsed_s` 128.7. `counts`: passed 10 (boot and 9 of the 10
selected), failed 1. The code under test was reviewed in `review_2026-11-10_lowrank.md`; its W1 (the recipe wrote the query-side
singular vector as u, where a q_proj write must point along the key side) was fixed in `b442e4f84`, before this run.

| test (`tests.<name>`) | status | reading (`summary`, `error`) |
|---|---|---|
| `head_patch_identity`, `head_patch_one_row`, `head_patch_from_F`, `head_ablate_effect`, `head_pattern`, `head_copy_effect`, `write_head` | passed | S's heads patched into S change the gold probability by at most 3.6e-7 and 3.0e-7 on the two items; `write_head` N 1,048,831 |
| `tool.qk_recipe` | passed | dev:del_char:0000, layer 13 head 4, target row 38, deciding row 84: the target row's weight 0.00035 to 0.00074 (rise 0.00039); a random direction 1.05e-5, 2.7% of the rise; the transposed write −2.3e-8 and the other head's 1.4e-7, about zero |
| `tool.lowrank_state_exact` | passed | N 26,624, state root d996ed7ffbff |
| `tool.fit_terms` | failed | "N 270336 then 270335"; both terms moved, the held rows still F's, the replay exact, loss 0.4496 to 0.4490 |

- **The failure, explained and fixed in `789ef58e5`.** `fit_terms` holds the entries where the working state differs from S plus the
  old terms. After a fit, a held entry that equals S plus the fitted terms needs no sparse entry, so `work_patch` emits one number
  fewer. The patch still replays the state and the validator counts what it holds: N can only fall, and no commit is mis-sized. The
  test now asserts that (lowrank size unchanged, N not larger, every held entry not emitted equal to S plus the terms, replay exact).
  Not yet rerun on the GPU.
- **Lesson:** a size check states what the size can do (N can only fall), not an equality that one rounding breaks.
- The billing facts for this day's runs are in `infra/aws_pg/operations/2026-11-10_bytegraft_runs.md`.

## 2026-11-10, the other scripted arms: a patch that never loads F, random neurons at 8.5M, the second rates, LoRA on parts of the body

Source: `s3://pg-lineage-769063704696/results/bytegraft/explore/<run>/out/` (`result.json` `dev.C`, `N`; `check/1/items.parquet`; `args.json`),
the matched script on the script backend at `9872f2123`, `eee941d73` and `5cc34a8f3`; smoke_7's items; fits of 2.5M, 1.5M, 1.5M tokens
(seeds 0, 0, 1); STATUS `exit=0` each; S's rows `explore_pre_1/out/S_check/`, asserted equal. Intervals and `per_task`: `results/arms_1m/
arms_1m.py`, extended, output `arms_1m.json` (paired within task, 10,000 draws, one generator seeded 20261105; earlier values unchanged).

| run (`runs.<run>`) | what it is | N | dev | check | minus S (95%) | gained / lost |
|---|---|---|---|---|---|---|
| `m8m_random_ce_1` | 1,389 random neurons at S's values; 0.5 CE on gold bytes + 0.2 KL(S‖θ); F never loaded; rate 1e-5 | 8,534,012 | 22.58 | 22.04 | +7.62 (6.42 to 8.88) | 232 / 49 |
| `m8m_random_1` | the same 1,389 neurons at F's values; the usual loss, KL to F included; rate 1e-5 | 8,534,016 | 21.33 | 20.29 | +5.88 (4.71 to 7.08) | 194 / 53 |
| `m1m_lora_lr3e-4_1` | LoRA rank 1 on all 112 body matrices, α 32, rate 3e-4 | 753,664 | 36.50 | 32.88 | +18.46 (16.88 to 20.00) | 500 / 57 |
| `m1m_grad_lr1e-4_1` | gradient ranking, 162 neurons at F's values, rate 1e-4 | 995,328 | 25.92 | 24.04 | +9.62 (7.88 to 11.42) | 383 / 152 |
| `m1m_lora_attn_1` | LoRA rank 1 on the 64 attention matrices, rate 1e-4 | 262,144 | 22.25 | 21.62 | +7.21 (5.83 to 8.58) | 254 / 81 |
| `m1m_lora_mlp_1` | LoRA rank 1 on the 48 MLP matrices, rate 1e-4 | 491,520 | 28.08 | 25.67 | +11.25 (9.83 to 12.71) | 333 / 63 |
| `m1m_lora_l8_15_1` | LoRA rank 1 on the 56 matrices of layers 8 to 15, rate 1e-4 | 376,832 | 32.50 | 29.50 | +15.08 (13.50 to 16.67) | 430 / 68 |

- **Pairs** (`<a>_minus_<b>`): random neurons at 8.5M minus the gradient ranking at that size (`matched_1`) −6.00 (−8.04 to −3.92), minus
  the editor's patch −5.25 (−6.62 to −3.96), minus `random_ce` −1.75 (−2.42 to −1.08); `random_ce` minus `matched_1` −4.25 (−6.29 to −2.21).
  LoRA at 3e-4 minus at 1e-4 +0.83 (−0.62 to 2.25). Neurons at 1e-4 minus at 1e-5 (`m1m_grad_1`) +1.92 (0.21 to 3.58); LoRA at 1e-4 minus
  neurons at 1e-4 +8.00 (6.46 to 9.54). Layers 8 to 15 minus the full LoRA at 1e-4 −2.54 (−4.08 to −0.96).
- **One right, one wrong** (`m8m_random_ce_1` `check/1/items.parquet`): sub_word:0000 right, "Sarah was very scared and seen to run away."
  (output probability 0.03); sub_word:0001 (" missing " with " events ") wrong, "One day, Jane was nervous because Fluffy events was ".
- **Readings, each a reading and not a result.** Within whole neurons a chosen support gains about twice a random one at both sizes: +7.71
  against +3.67 at 995,328, +11.88 against +5.88 at 8.5M (`check_gain.json` `runs.matched_1.check1`); the editor's choice equals the
  ranking's (−0.75, −2.71 to 1.21). A patch that never loads F gains +7.62 at 8.5M, 64% of the ranking's gain. Random neurons started at
  F's values with F as the teacher gain 1.75 less than at S's values with gold bytes alone; the two arms differ in start values and in
  loss, so the pair does not say which costs the points (test: random neurons at S's values with F as the teacher). The LoRA result holds
  at two rates and against the neuron arm at the same rate. Layers 8 to 15 alone keep 86% of the full LoRA's gain with half its numbers.
- **Lesson:** a pair of arms that differ in two settings measures their sum; a new arm changes one setting against an arm already run.

## 2026-11-10, `components_1`: the component map of the LoRA patch; the gain is spread over the terms, mostly MLP, and pruning needs a refit

Source: `s3://pg-lineage-769063704696/results/bytegraft/explore/components_1/out/` (`components.json` sha256 e57245b3…, `result.json`, `check/1/`),
`bytegraft_components_script.json` at `5cc34a8f3`, script backend, P0 = `m1m_lora_lr1e-4_1` commit 1 (112 rank-1 terms, N 753,664), STATUS
`exit=0`. Tables: `results/components_1/components_1.py` and `components_1.txt`; check intervals `results/arms_1m/arms_1m.json`.
- **Known numbers first** (`review_2026-11-10_terms.md` G1): P0 on the 480-item dev subset equals the commit's own rows on 480 of 480 items,
  C 34.79 both (`reproduce`); identity 0.0 (`checks.identity_max_abs`); F under S's parse +2.628 (`checks.F_under_S_parse_mean`).
- **Readout** (`states.*.mean`): folded gold log-odds at S's first wrong byte, S's parse, 413 dev items S gets wrong and F right: S −2.279,
  P0 −0.093, gain 2.185. Removed (`drop_group:*`), loss as a share of the gain: all 48 MLP terms 75% (1.640), all 64 attention terms 42%
  (0.912); gate 36%, up 26%, down 18%, q 10%, k 12%, v 12%, o 5%. Loss by layer, 0 to 15: attention 0.31 0.01 0.04 0.01 0.03 0.04 0.04
  0.09 0.03 0.06 0.04 0.03 0.06 −0.01 0.05 0.04; MLP 0.09 0.00 0.12 0.03 0.09 0.03 0.13 0.24 0.22 0.15 0.12 0.17 0.08 0.10 0.06 0.15.
- **Single terms** (`ranks`): layer 8 gate 0.122, layer 0 k 0.118, layer 0 v 0.106, layer 7 gate 0.100, layer 7 up 0.090; the 112 drops
  sum to 2.433 against the gain 2.185; 13 are negative, the lowest −0.023 (layer 5 up).

| kept (`curve`, `refit`; 480 dev items, S 15.21, F 51.25) | top 4 | top 8 | top 16 | top 32 | top 64 | all 112 | random 16, seeds 0; 1 | random 32, seeds 0; 1 |
|---|---|---|---|---|---|---|---|---|
| N | 28,672 | 69,632 | 151,552 | 278,528 | 514,048 | 753,664 | 102,400; 120,832 | 204,800; 210,944 |
| C, no refit / refit with 1.5M tokens (α 32, rate 1e-4, seed 2) | 15.83 | 17.08 | 20.00 / 28.33 | 22.92 / 28.33 | 30.00 | 34.79 | 17.08; 16.88 | 18.75; 19.17 |

- **The committed top-32 refit** (8 attention, 24 MLP terms; N 278,528): dev 29.92, `check` 29.00, +14.58 over S (12.67 to 16.50); minus the
  editor's 8.5M patch +3.46 (1.54 to 5.33); minus layers 8 to 15 trained directly −0.50 (−2.29 to 1.29). `guard_proxy` (400 items): S 17.00,
  P0 17.50, the refit 17.75. `check/1`: sub_word:0000 right (probability 0.46); sub_word:0007 wrong, "She counted and counted until she
  reached security." (the last word replaced, not the second "she").
- **Readings, labelled.** In LoRA's form the gain is close to additive over terms (single drops 111% of it, the two groups 117%) and no term
  carries more than 6%. It is mostly MLP; attention matters in layer 0 (0.31 of 0.91). Pruning needs a refit: the top 32 keep 39% of P0's
  points over S on the subset without one, 67% with one. Top 16 at 151,552 (20.00) is above random 32 at 204,800 and 210,944.
- **Cautions** (review C1 to C3): 178 of the 480 scoring items also ranked (37%); random k is matched on count, not N; the refits have no
  control at equal tokens. Controls: `components_2` (HANDOFF §0 (b)), running since 13:05Z. Only the top-32 refit's `check` is held out.
- **Lesson:** a pruning curve without a refit understates what a subset can carry; an editor's compression is compared with the refitted curve.

## 2026-11-10, `explore_pre_3`: the LLM editor from S with rank-1 terms; 51 terms, +12.42 on `check`, below the scripted LoRA at equal size

Source: `s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/` (`result.json`, `meter.json`, `check/{1,2}/`, `notes/final.md`,
`tool_use.jsonl`), the editor job at `f8ed272b6`, goal text v6, key 1, caps $6, 50 turns, 5,400 kernel s, cap 1,000,000; STATUS `exit=0`.
34 turns, $1.195, 3,895 kernel s. Intervals: `results/arms_1m/arms_1m.py`, extended, output `arms_1m.json` (paired within task, 10,000
draws, one generator seeded 20261105; earlier values unchanged). S on `check` 14.42.

| `check` read (`runs.<key>`) | terms | N | dev | check | minus S (95%) | gained / lost |
|---|---|---|---|---|---|---|
| commit 1, `explore_pre_3.check1` | 57 | 405,504 | 27.25 | 26.79 | +12.38 (10.96 to 13.79) | 360 / 63 |
| commit 2, stands, `explore_pre_3` | 51 | 380,928 | 26.83 | 26.83 | +12.42 (11.00 to 13.88) | 357 / 59 |

- **The patch** (`notes/final.md`): terms from zero (`write_lowrank_init`) on v of all 16 layers, o of layers 6 to 12, up and down of
  layers 3 to 15, gate of 11 and 13, and q, k of 11 to 13 in commit 1; `fit_terms` α 32, rate 1e-4, 1M + 1.5M + 1.5M + 1.5M = 5.5M
  tokens. Commit 2 is commit 1 without its 6 q, k terms, no refit. `lowrank_reasons` 51, unexplained 0. Calls: `patch` 130,
  `head_patch` 130, `write_lowrank_init` 57, `step` 16, `term_effect` 15, `gradient` 11, `fit_terms` 4.
- **Pairs, commit 2** (`explore_pre_3_minus_<b>`): minus LoRA on layers 8 to 15 (376,832; 29.50) −2.67 (−4.21 to −1.17); minus the
  scripted top-32 refit (278,528; 29.00) −2.17 (−3.96 to −0.42); minus the full LoRA (753,664; 32.04) −5.21 (−6.75 to −3.71); minus the
  gradient ranking at rate 1e-4 (995,328; 24.04) +2.79 (1.04 to 4.46).
- **The editor's statements** (`notes/final.md`, its reads, not ours): the cross-entropy gradient on 50 items S gets wrong and F right
  is largest on the value projections of layers 4 to 11, nearly rank-1 (top singular value 0.85 to 0.92 of the total), its top direction
  shared by the 10 tasks it measured, least by spell. Its q, k terms learned nothing from zero (removing them −0.8 on 240 items). On its
  240-item subset the fit levelled by 4M tokens (24.2 at 1M, 26.7 at 4M and 5.5M); removing MLP layers 7 to 12 cost 5.4, all v terms 4.6.
- **One right, one wrong** (`check/2/items.parquet`): sub_word:0000 right, "Sarah was very scared and seen to run away." (output
  probability 0.48); sub_word:0007 (" she " with " security ") wrong, "security she counted and counted until she reached thi…".
- **Reading.** An editor choosing matrices and fitting terms from zero sits below the scripted LoRA trained on layers 8 to 15 at about the
  same N, and above whole neurons at 1e-4. Not a win. Its value-projection reading is carried into `GRAFT.md` (way 4) as its
  statement, untested.
- **Lesson:** at equal N the editor's choice of matrices is judged against a LoRA fit on a matched set of matrices, not against neurons.

## 2026-11-10, `compress_pre_1`: the LLM editor compresses the LoRA patch to 32 terms; +1.42 over the scripted top-32 refit on `check`, not yet a win

Source: `s3://pg-lineage-769063704696/results/bytegraft/explore/compress_pre_1/out/` (`result.json`, `meter.json`, `check/{1,2}/`, `manifest.jsonl`,
`tool_use.jsonl`, `notes/final.md`), the editor job at `a8a4652cb`, goal text v7, key 1, caps $6, 50 turns, 5,400 kernel s; start P0 =
`m1m_lora_lr1e-4_1` commit 1; cap 278,528 (`components_1`'s commit); notes: the component tables. STATUS `exit=0`; 28 turns, $0.837.

| `check` read (`runs.<key>`) | terms, attention + MLP | N | dev | check | minus S (95%) | gained / lost |
|---|---|---|---|---|---|---|
| commit 1, `compress_pre_1.check1` | 25 + 13 | 278,528 | 31.17 | 28.62 | +14.21 (12.33 to 16.04) | 497 / 156 |
| commit 2, stands, `compress_pre_1` | 8 + 24 | 278,528 | 31.92 | 30.42 | +16.00 (14.00 to 17.96) | 544 / 160 |
| scripted top-32 refit (`components_1`; 1.5M tokens, seed 2) | 8 + 24 | 278,528 | 29.92 | 29.00 | +14.58 (12.67 to 16.50) | 515 / 165 |

- **The result, with why it is not yet a win.** Commit 2 minus the scripted top-32 refit +1.42 (0.17 to 2.67), 140 / 106. Three reasons
  it is not settled: (1) the editor read two rounded `check` scores (28 and 30) and kept the higher, the scripted patch had one read; (2)
  the refit seeds differ (editor 0, script 2); (3) one run, lower bound 0.17. (2) is read below; (1) waits for `fresh_1` (`check_r4`).
- **Seed-matched read** (`components_3b` `check/1/totals.json`, read at 16:18Z while that run went on; pairs from `check_gain.py`'s `pair`,
  a generator seeded 20261105 for these two only): the scripted top 32 refitted at seed 0 reads 29.96; commit 2 minus it +0.46 (−0.71
  to 1.62), 108 / 97; seed 0 minus seed 2 for the script +0.96 (−0.21 to 2.12). Most of the +1.42 was the refit seed.
- **Other pairs:** minus random 32 (22.62; 27.46) +7.79, +2.96; minus P0 −1.62 (−3.12 to −0.12); commit 2 minus commit 1 +1.79 (0.75 to 2.83).
- **Calls** (`tool_use.jsonl`): `term_effect` 3,587, `write_lowrank` 99, `term_reads` 41, `fit_terms` 3. Each kept term is P0's own, with
  a reason, refitted (α 32, rate 1e-4, 1.5M tokens, seed 0); `manifest.jsonl` last row: `lowrank_reasons` 32, unexplained 0.
- **The editor's statements** (`notes/final.md`): (a) layer 0's k and v terms fire almost only on the `"` rows that mark the quoted word;
  at the deciding row k reads high (z +0.95) and v low (z −0.94); gates of layers 7, 13, 14 and 15 fire on `"` rows too. (b) On its 32
  items the layer-15 MLP terms (up, down, gate) ranked first, where the script's 413-item ranking put layer 8 gate, layer 0 k and
  layer 0 v first and layer 15 gate 8th. (c) A term's effect changes when other terms are gone: layer 15 up on one item 0.96 inside P0,
  0.45 in the 38-term set before any refit. (d) It chose terms by help per stored number (drop divided by size), the script by drop per
  term; moving budget from attention (4,096 numbers a term) to MLP (10,240) helped up to 24 MLP and 8 attention terms, then hurt
  (patch C, 4 + 25, dev 30.58: contains_word 90 to 79).
- **One right, one wrong** (`check/2/items.parquet`): sub_word:0000 right (probability 0.39); sub_word:0007 wrong, "…until she reached security."
- **Lesson:** a head-to-head is settled on items neither side has read; the editor's extra `check` read is a selection the script did not get.

## 2026-11-10, `components_2` (the refit controls) and the LoRA rate sweep (3e-5, 1e-4, 3e-4, 1e-3)

Source: `s3://pg-lineage-769063704696/results/bytegraft/explore/components_2/out/` (`components_refit.json`, `check/{1,2,3}/`, `commits/1/`), the
refit mode at `f8ed272b6`, from P0, sets top112, random32:0, random32:1 (random matched on N to the top 32: 278,528), each refitted
with 1.5M tokens (α 32, rate 1e-4, seed 2; 830 steps, stopped at the token cap); S on the dev subset reproduced (0 of 480 items differ).
Rates: `explore/m1m_lora_lr{3e-5,1e-4,3e-4,1e-3}_1/out/`, LoRA rank 1 on 112 matrices, α 32, 5.5M tokens, from S. `exit=0` each; `arms_1m.json`.

| patch (`runs.<key>`) | N | dev (480 subset; outside the ranking) | check | minus S (95%) |
|---|---|---|---|---|
| all 112 terms refitted (`components_2`, its commit) | 753,664 | 36.04; 30.99 | 33.25 | +18.83 (17.08 to 20.58) |
| top 32 refitted (`components_1`) | 278,528 | 28.33 | 29.00 | +14.58 (12.67 to 16.50) |
| random 32, seed 0 (`components_2.random32_0`) | 278,528 | 21.67; 21.49 | 22.62 | +8.21 (6.50 to 9.92) |
| random 32, seed 1 (`components_2.random32_1`) | 278,528 | 26.67; 24.55 | 27.46 | +13.04 (11.21 to 14.83) |

| LoRA rate (`runs.<key>`) | dev | check | minus S (95%) | minus rate 1e-4 (95%) |
|---|---|---|---|---|
| 3e-5 (`m1m_lora_lr3e-5_1`) | 26.92 | 24.92 | +10.50 (9.04 to 12.00) | −7.12 (−8.62 to −5.71) |
| 1e-4 (`m1m_lora_lr1e-4_1`, P0) | 35.08 | 32.04 | +17.62 (15.92 to 19.33) | |
| 3e-4 (`m1m_lora_lr3e-4_1`) | 36.50 | 32.88 | +18.46 (16.88 to 20.00) | +0.83 (−0.62 to 2.25) |
| 1e-3 (`m1m_lora_lr1e-3_1`; rounded read 28) | 27.58 | 27.50 | +13.08 (11.46 to 14.71) | −4.54 (−6.42 to −2.67); minus 3e-4 −5.38 (−7.12 to −3.58) |

- **Pairs:** the 112-term refit minus P0 +1.21 (0.00 to 2.38); the top 32 minus random 32 at equal N and tokens +6.38 (4.96 to 7.79) and
  +1.54 (0.21 to 2.88). The two random draws differ by 4.83 points on `check`.
- **One right, one wrong** (`components_2` `check/1`): sub_word:0007 right, "She counted and counted until security reached thirty."
  (probability 0.09); random 32 seed 0 (`check/2`) wrong on it, "she security counted and counted until she reached thi…".
- **Readings.** A second refit of all 112 terms adds about a point (lower bound 0.00). Choosing the 32 terms by single-term ablation
  beats a random 32 at equal N and tokens, by 6.38 or 1.54 depending on the draw, so the seed-to-seed spread of the random control is
  large. The rate sweep peaks between 1e-4 and 3e-4 and falls on both sides; one fp32 run at 3e-4 (`m1m_lora_fp32_1`) is running.
- **Lesson:** a random control is read at two or more seeds; one draw would have put the ranking's value at 6 points, the other at 1.5.

## 2026-11-10, `o_transfer_5`: a patch that never saw F carries over to O; `components_3` exited 0 with nothing done

Source: `s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_5/out/metrics.json` (`steps.<state>`, `steps.compare`),
`bytegraft_look2 --part otransfer` at `f8ed272b6`, g6e.4xlarge, STATUS `exit=0`. O on the 1,200 published items by `token_decode`. O 22.00,
F's whole body 26.00 and `matched_1` 31.42 reproduce `o_transfer_1`.

| state on O (`steps` key) | N | C | minus O (95%) | gained / lost | eos stops |
|---|---|---|---|---|---|
| random neurons at S's values, gold bytes only, F never loaded (`m8m_random_ce`) | 8,534,012 | 30.00 | +8.00 (5.92 to 10.08) | 150 / 54 | 0 |
| the same neurons at F's values, F the teacher (`m8m_random`) | 8,534,016 | 28.08 | +6.08 (4.08 to 8.08) | 123 / 50 | 0 |
| LoRA at rate 3e-4 (`m1m_lora_lr3e-4`) | 753,664 | 34.50 | +12.50 (9.83 to 15.08) | 246 / 96 | 298 |
| LoRA on layers 8 to 15 (`m1m_lora_l8_15`) | 376,832 | 30.00 | +8.00 (5.17 to 10.75) | 227 / 131 | 226 |

- **Pairs:** `m8m_random_ce` minus F's whole body +4.00 (1.67 to 6.33); minus `matched_1` on O −1.42 (−4.33 to 1.50).
- **Reading** (research pass 4's): transfer to O does not need F, so it measures S's copy of O's interface; opening O29's control (4) is
  done, and (3) with it.
- **`components_3`** (`explore/components_3/`, refit mode with `BG_SETS=top32`): cell 1 raised the script's "three sets" assertion, cell 2
  a NameError, the three checks and the commit returned "missing", and the job wrote STATUS `exit=0`, status "finished", 0 checks, 0
  commits (`out/calls.jsonl`); about 0.3 instance-hours, no API. Fixed: the script backend now stops at the first failed step and exits 1
  with `failed_step` in `result.json` (harness scenario `script_step_failed`); `launch_editor.sh refit` runs the script's own check of
  `BG_SETS` and `BG_FITS` and launches nothing it refuses. Relaunched by the coordinator as `components_3b` (sets top32, random32:0,
  random32:1; fits 1500000:0:1e-4).
- **Built** (`a3cd20af3`): `bytegraft_look2 --part fresh`, stored commits scored on a `check` file no listed run read (smoke_7's `check_r4` and
  `check_r5`: no run's `args.json` names them and no results table row holds their ids; `check_r1` was read by `r1_pre_1` and, 96 items, by
  the rehearsal's round 1; `check_r2`, 96 items, by the rehearsal's round 2; `check_r3` by every explore run).
- **Lesson:** a scripted run that fails must exit non-zero; `components_3` exited 0 with nothing done (2026-11-10).

## 2026-11-10, Phase 1 closes; the direction changes

Phase 1 asked an LLM editor to write, inside S, the smallest patch that installs F's text-editing skill. Where its claims stand
(`check`: smoke_7's `check_r3`, S 14.42; intervals `results/arms_1m/arms_1m.json`; each run's entry in this file):

| claim (`SPEC.md` §2.1, `MISSION.md`) | where it stands | file, key |
|---|---|---|
| an agent's change beats gradient descent at equal size (W1) | lost as designed: LoRA in PEFT's form, 753,664 numbers, minus the editor's 8,537,341-number patch +6.50 (4.83 to 8.21), 11 times fewer numbers | `m1m_lora_lr1e-4_1_minus_explore_pre_2` |
| the smallest patch that adds the skill (W0) | 278,528 numbers at 29.00 to 30.42 by LoRA and refitted pruning; not new | `runs.components_1`, `runs.compress_pre_1` |
| transfer to the token-level model (W2) | every fitted patch raises O, including one that never saw F (`m8m_random_ce`, +8.00): S's interface copies O's | `o_transfer/o_transfer_{1,3,4,5}/out/metrics.json` `steps.compare` |
| a reason for every changed unit | 32 of 32 terms in `compress_pre_1`; whether the reasons are true is untested | `compress_pre_1/out/manifest.jsonl` `lowrank_reasons`, `lowrank_unexplained` |
| written by an agent | not done: every value came from gradient descent (the editor chose supports and kept P0's terms; the fits set the numbers) | `tool_use.jsonl` `fit_terms` of each run |

- **The one open lead:** the editor's 32 terms against the scripted top 32 at equal size and fit tokens, +1.42 (0.17 to 2.67) on
  `check`; against the top 32 refitted at the editor's seed (`components_3b` `check/1`, read later the same day) +0.46 (−0.71 to 1.62),
  so most of the lead was the seed. `fresh_1` (stored patches on `check_r4`, which no run has read) decides what is left of it.
- **The owner's words** (2026-11-10, all in `HANDOFF.md` §2): "Wait isnt this just lora/PEFT?" and "so... its not new.. even for this
  task right? Cause skill loras are the most beaten horse in ml *facepalm*". Then: "Yes let's not go in that basic-ass conventional
  direction. Again update our documents. Our goal is to completely break paradigms, completely explore new paradigms, and elevate
  above the established conventions in ML research."
- **Decision:** no further editor compress runs, no comparison with adaptive-rank methods, no tag `bytegraft-freeze-1`, no real-seed
  build, no stage A, unless the owner asks. Phase 2 starts from `GRAFT.md`: connectors between two networks (Bolmo's byte encoder and
  a token model) found by many agents, judged by an ability the host cannot reach by re-routing what it carries.
- **What phase 1 measured that phase 2 uses:** every patch leaves the four character edits at or below 10.0 on `check` while word
  tasks rise (`per_task`); S already bridges the byte interface and O's body; LoRA in the field's form is the comparison to beat.
- **Lesson:** ask early whether a result is a relabel of a known method; the low-rank fit, once run with the field's settings, was the
  answer to phase 1's question.

## 2026-11-10, `letters_1` (G1): middle letters read at their own byte and near the most-frequent-letter level after pooling, in S, F and O

Source: `s3://pg-lineage-769063704696/results/bytegraft/probe/letters_1/out/metrics.json` (`status`, `positive_control`, `steps`, `split`,
`closing`, `best`, `results`), `bytegraft_probe` at `2bba543a0`, 19:19 to 19:40Z. Tables: `results/letters_1/letters_1_tables.{py,txt}`.
- **Stop:** exit 1, `positive_control_failed`: the own-byte state read below the 0.95 line in 40 records, S (pos+6 0.891, pos−1 0.906,
  middle 0.948) and F (pos+6 0.948, pos−1 0.948; pos+9 0.856 on 160 words); every result was computed and saved first. The line was a round
  number, not measured. Unexpected (stored predictions): the last-letter dip follows one-token words, S 0.726 on 124 published and 0.820 on
  61 training one-token words, 0.973 on 408 of 2+ tokens (F 0.855, 0.885, 0.985); the encoder adds to each byte the longest token ending there (`modeling_bolmo.py:655-661`).

Deciding set: 594 held-out words of 6+ letters, split by stem (2,806 stems, none on both sides); ridge; layer by validation (`best`):

| state | pos+1 | pos+2 | pos+3 | middle | pos−3 | pos−2 | last | has e |
|---|---|---|---|---|---|---|---|---|
| most frequent letter | 0.11 | 0.15 | 0.09 | 0.12 | 0.18 | 0.18 | 0.18 | 0.66 |
| own byte, S / F | 1.000 / 1.000 | 0.998 / 1.000 | 0.988 / 0.993 | 0.948 / 0.976 | 0.949 / 0.976 | 0.953 / 0.976 | 0.906 / 0.948 | |
| encoder at the last byte, S / F | 0.17 / 0.68 | 0.19 / 0.33 | 0.11 / 0.14 | 0.13 / 0.15 | 0.40 / 0.43 | 0.62 / 0.65 | 0.91 / 0.95 | 0.76 / 0.82 |
| body's last row, S / F / O | 0.46 / 0.86 / 0.72 | 0.31 / 0.54 / 0.44 | 0.17 / 0.24 / 0.22 | 0.15 / 0.17 / 0.17 | 0.34 / 0.44 / 0.38 | 0.61 / 0.65 / 0.61 | 0.89 / 0.93 / 0.90 | 0.81 / 0.85 / 0.82 |
| mean of the word's rows, S / F / O | 0.63 / 0.98 / 0.99 | 0.51 / 0.74 / 0.78 | 0.35 / 0.46 / 0.56 | 0.21 / 0.28 / 0.30 | 0.28 / 0.29 / 0.24 | 0.49 / 0.51 / 0.43 | 0.74 / 0.79 / 0.69 | 0.85 / 0.87 / 0.87 |

- **Beside it:** the layer best on test words reads up to 0.05 higher (S last row pos−3 0.39 against 0.34). Random-embedding control, middle,
  0.10 to 0.13. MLP, middle: encoder 0.12, 0.15; last row 0.16, 0.20, 0.18; mean 0.21, 0.27, 0.29; elsewhere up to 0.11 below ridge. One row
  per word: S 1,831 of 3,000, F 1,824; one O token 1,187. Seconds per forward: O 0.020, S 0.041, F 0.038.
- **Middle letters at the last row, states 0 to 16** (sample, F layer 3: "access" letter 4 'e' read 'e', letter 3 'c' read 's'):
  S 0.137 0.148 0.153 0.161 0.159 0.157 0.149 0.147 0.149 0.151 0.153 0.156 0.159 0.162 0.152 0.145 0.138
  F 0.164 0.165 0.180 0.167 0.172 0.169 0.158 0.168 0.180 0.174 0.175 0.181 0.182 0.181 0.168 0.163 0.166
  O 0.133 0.153 0.176 0.165 0.169 0.154 0.151 0.158 0.175 0.172 0.169 0.172 0.174 0.172 0.164 0.151 0.142
- **Readings (the coordinator's):** G1 as restated holds on this evidence: middle letters read at their own byte and near the most-frequent
  level after pooling, in S, F and O alike; F's second stage taught the encoder the first letter (0.68 against 0.17), not the middle; rows
  keep the last letter and less of each earlier one. The surprise named before the run (F's rows holding the middle letters) did not happen.
  Not shown: one carrier, each model's parse, one seed; how F spells (spell 80, spell_inverse 86; S 51, 69; look2 `twin_*.C_decode.tasks`):
  the decoder's path around the body is one candidate (it adds the encoder's state at every byte, `review_2026-11-10_pointer.md`). Stored:
  a boundary forced after every byte of the quoted words and the answer breaks both models (`smoke/rehearsal_2/board/rounds/R1/forced_reads.json`,
  published items: F 58.05 to 5.61, S 25.76 to 0.00), so rows per letter are not usable by a body that never saw them.
- **Lesson:** a control's pass line is set from what the control can reach, measured, not from a round number: `letters_1` stopped at 0.95
  with a control at 0.89 to 1.00 and every result saved.

## 2026-11-10, `pointer_1` (G5): "which word to edit" is a state at each candidate word's own row; a row swap sets and clears it, within F, S + P0 and O + P0 and from F into the other two with no map

- **Run:** `results/bytegraft/pointer/pointer_1` (exit 0; `out/metrics.json` `steps.*`, `out/runs.jsonl` 6,204 decodes, `out/pairs.json`),
  `bytegraft_pointer` at `b45cb0279`, g6e.4xlarge, 19:35 to 20:27Z, 46 minutes of steps. Outcome classes beyond follow and stay:
  `results/pointer_1/flags.{py,json}`, from the stored runs, no GPU.
- **Items:** pairs of prompts on one sentence that differ only in the operand word (del_word, sub_word, ins_word; the operand comes
  before the sentence). w1 is the word the base prompt edits, w2 the word the other prompt edits. A swap writes the other prompt's body
  rows at one site and one point (the body's input, or the output of a body layer as the job numbers it: 1, 3, ... 15) into the base
  run. Pairs both prompts answered: F 216, S + P0 108, O + P0 102 of 360 (`filter_*`); 24 read per model in part 1, 8 per task.
- **Known answers passed** (`part1_*_known`, `align`): own rows written back stay 1.00 in all three; operand rows at the input follow
  1.00 (F), 0.96 (S + P0), 1.00 (O + P0), and each model's ceiling equals that, so in Bolmo the variable passes through the body rows
  and a stay counts. S and O keep their answers with each other's rows on 0.76 to 1.00 of 21 prompts; rows matched 0.995 and 0.998.
- **Where it is, part 1** (`part1_<model>.cells.<site>.<point>`). Follow at the operand's rows by point input, 1, 3, 5, 7: F 1.00 0.88
  0.62 0.38 0.04; S + P0 0.96 0.71 0.50 0.29 0.00; O + P0 1.00 0.46 0.46 0.25 0.00; above point 7 zero, except F at point 11 (1 of
  24) [corrected 2026-11-11, AUDIT §8.1]. The last prompt row and a control row:
  follow 0.00 at every point, stay at least 0.83. One candidate word's rows: follow at most 0.08, and a third answer ("other") in up
  to 0.88 (S + P0, w1, point 9: 21 of 24, interval 0.71 to 1.00).
- **What the third answer is** (del_word, 8 pairs per model; `flags.json`, key `<model>|del_word|<site>|<point>`), at point 9:

| swap | F | S + P0 | O + P0 |
|---|---|---|---|
| w1's rows from the other prompt, where w1 is not the operand: the sentence is copied, nothing deleted | 4 of 8 (stay 3) | 8 of 8 | 8 of 8 |
| w2's rows from the other prompt, where w2 is the operand: both words deleted | 6 of 8 | 3 of 8 | 3 of 8 |

  By point: w1 "nothing deleted" at 1, 3, 5, 7, 9, 11, 13: F 0 0 1 2 4 1 0; S + P0 1 2 3 6 8 7 0; O + P0 4 4 5 7 8 7 1. w2 "both deleted"
  at 7, 9, 11, 13: F 3 6 6 0; S + P0 1 3 4 0; O + P0 0 3 5 0 (`flags.py` split on spaces and missed one pair whose word stood
  before a period, `dev:del_word:0097|screen>watch` at point 11) [corrected 2026-11-11, AUDIT §8.2].
  Samples, sentence "He wanted to give her an exercise!", base deletes "to": F, point 9, w2's rows swapped, wrote " He wanted give
  her exercise!" (both deleted); S + P0, point 9, w1's rows swapped, wrote " He wanted to give her an exerci" (the copy, cut at the
  byte limit); F, point 9, a control row swapped, wrote the base's answer.
- **A subspace at the operand, parts 2 and 4:** at the operand's rows, point 1, the full row follows 0.73 on the test half (F and
  S + P0, 15 pairs each); the top 1 to 32 PCA directions of the row differences (0.08 to 0.89 of their energy on the fit half,
  `part2_F.energy_fit`) follow 0.00 in F and at most 0.20 in S + P0 (k 32); random directions 0.00. Between models at k 32: 0.07 (F
  into S + P0), 0.20 (S + P0 into F), 0.00 (F into O + P0).
- **Between models, no map, part 3** (the donor's rows in the host, beside the host's own rows on the same pairs). Operand's rows at
  input, 1, 3, 5: F into S + P0 1.00 (1.00), 0.67 (0.67), 0.47 (0.53), 0.27 (0.27), 15 pairs; F into O + P0 1.00 (1.00), 0.50 (0.50),
  0.36 (0.50), 0.21 (0.29), 14 pairs; S + P0 into F had 8 pairs, under the job's 10-pair line (stored: 8, 6, 5, 3 of 8). At the input,
  F's encoder state stands in the place of O's token embedding. Word rows, del_word: F's w1 rows (not the operand) into O + P0 at
  points 7, 9, 11: nothing deleted 5 of 5 each, the word itself still copied; into S + P0 at 9: 5 of 5. F's w2 rows (the operand) at
  point 11: both deleted 2 of 5 in each host. S + P0's w2 rows into F at 9 and 11: both deleted 2 of 2.
- **Readings (the coordinator's; exploratory: 5 to 24 pairs per cell, one item set, one run):**
  1. "Which word" is not one small pointer in one row. Up to about point 5 it is the operand word's identity at the operand's rows (a
     full row moves it, 32 directions do not). By about point 9 it is a state at each candidate word's own row, which the answer
     reads between points 11 and 13: clearing it stops the edit and setting it on a second word edits both.
  2. P0's models hold that state earlier than F (w1 "nothing deleted" at points 1 and 3: O + P0 4 of 8, F 0 of 8; the 8 pairs are 4
     sentences per model and the two models share one sentence, so this compares different sentences)
     [corrected 2026-11-11, AUDIT §8.3]. This agrees with
     phase 1's map of P0, where layer 0's attention terms carry 0.31 of the gain against at most 0.09 for any other layer
     (`results/components_1/components_1.txt`). In P0's models clearing is complete (8 of 8) and setting partial (3 of 8); in F it is
     4 and 6 of 8, so F has a second route for the base word that this swap leaves in place. Two solutions use the same kind of state.
  3. F's rows are read by S + P0 and by the token model at the host's own rates, at the operand and at the word rows, with no map. In
     this lineage the body's rows are one shared code across the fine-tune and across the byte and token interfaces. The input cell
     follows from the published design (Bolmo's stage 1 trains the encoder against O's embeddings); the cells at points 1 to 11, with
     F's trained body as donor, are not in anything read.
  4. The surprise named before the run happened at the operand: no subspace moves the edit. It was not tested at the word rows.
- **Not shown:** whether the per-word state is a direction (one vector that, added at any word's row, makes the model edit that word);
  both word rows swapped together; whether the three tasks share the state; the third answers of sub_word and ins_word (unclassified).
- **Next:** `pointer_2` (`GRAFT.md` first steps, 6).

## 2026-11-10, `rand_1`: F spells random letter strings as well as real words; S loses letters inside a patch; deleting a named letter is weak in every model; a final letter cannot be scored here, because a copy of the word cut at len(gold) bytes equals the gold [corrected 2026-11-11, AUDIT §8.19]

- **Run:** `results/bytegraft/rand/rand_1` (exit 0; `out/metrics.json` `summary.<model>.<task>.<word|rand>`, `known.<model>`,
  `out/rows.jsonl` 3,200 decodes, `out/table.txt`, copied to `results/rand_1/table.txt`), `bytegraft_rand` at `c968978b5` on
  `research/bytegraft-conn`, g6e.4xlarge (no g6e.2xlarge capacity on the first attempt), 20:57 to 21:09Z. Reviewed before launch
  (`review_2026-11-10_connector.md` W1, C7, C8, fixed). 100 dev words per task, each beside a random consonant string of its length.
- **Known answers passed exactly** (`known.*`): S 400, S + P0 400 and F 400 dev decodes and O's 50 published decodes give the stored
  bytes on every item (0 differ; `same_generated` 1.0). Decodes repeat bit for bit in fp32 on this hardware.
- **Three lines:** conventional, a benchmark read; done once, to say what is missing before a connector is aimed at it. Intention:
  whether the ability a letter connector would add is absent. The surprise named before the run was F spelling random strings as well
  as real words. It happened.

| spell, whole string right, percent (95% interval) | real words | random strings | word − random |
|---|---|---|---|
| F | 83.0 (75 to 90) | 89.0 (82 to 95) | −6.0 (−15 to 3) |
| S + P0 | 33.0 (24 to 42) | 43.0 (34 to 53) | −10.0 (−23 to 3) |
| S | 29.0 (20 to 38) | 22.0 (14 to 30) | 7.0 (−6 to 20) |
| O | 69.0 (60 to 78) | 57.0 (48 to 67) | 12.0 (−1 to 25) |

  Scored on the first len(gold) bytes with decoding stopped there, for every task of this entry; in del_char a copy of the word
  counts as deleting its last letter (the banked rows hold only len(gold) bytes, so the strict rule cannot be applied here)
  [corrected 2026-11-11, AUDIT §8.18].

| spell, per letter: ends a patch / inside one (letters) | real words | random strings |
|---|---|---|
| F | 0.93 (165) / 0.92 (472) | 0.95 (337) / 0.89 (300) |
| S + P0 | 0.51 (164) / 0.40 (473) | 0.59 (336) / 0.42 (301) |
| S | 0.49 (164) / 0.37 (473) | 0.46 (336) / 0.25 (301) |

  (`summary.<model>.spell.<cond>.ends_patch`, `.inside_patch`.) Patch ends inside the source string: 1.65 per real word, 3.4 per
  random string. Samples (S, random strings): "jwbcldp", patch ends at j, d, p, wrote " j l d p"; "zxcmtq", ends at c, t, q, wrote
  " x c m t q". F, "jwbcldp": wrote " j b c l d p" (one inside letter dropped). The del_char sample that stood here ("msbk")
  is dropped: its deleted letter is the last, so the answer is also a copy of the word [corrected 2026-11-11, AUDIT §8.19].
- **Other tasks, percent, real words / random strings:** del_char F 28 / 46 (difference −18, −32 to −4), S + P0 12 / 24, S 10 / 11,
  O 15 / 10; spell_inverse F 18 / 10, S + P0 41 / 52, S 9 / 3, O 5 / 2; contains_char 47 to 48 for F, S and O on both (one class),
  S + P0 72 / 61. Dev words are rare words; on spell_inverse F writes a commoner word ("metier" given, wrote " meter").
- **del_char by target** (`results/rand_1/del_split.{py,json}`, from the stored rows; items whose deleted letter occurs once):
  the last letter cannot be scored here, because a copy of the word cut at len(gold) bytes equals the gold: every right
  final-letter answer is also a copy (F 14 of 16 on words, 12 of 14 on random strings; S + P0 6 of 16, 9 of 14; O, which deletes a
  letter that is not the last on 1 of 75 real words and copies the word on 51 of 75, 14 of 16 on final letters)
  [corrected 2026-11-11, AUDIT §8.19]. A letter that is not the last: F 14 of 75 (0.19)
  on words, 34 of 86 (0.40) on random strings; S + P0 6 of 75, 15 of 86; S 4 of 75, 6 of 86. Patch ends do not explain it: among
  targets that are not the last letter, F deletes 7 of 31 that end a patch and 27 of 55 inside one (random strings).
- **Readings (the coordinator's; one item set, 100 items per cell):**
  1. F's spelling is not word memory: it copies letters it has never seen together. With `letters_1` (the body's rows of a word do
     not hold its middle letters for a ridge or MLP probe, 0.15 to 0.28) F spells letters inside a patch at 0.89 to 0.92, so F has a
     route for them that those probes did not find. The decoder's byte path around the body is the candidate; `connector_1`'s row
     swap tests it directly (if the next letter does not follow a swapped deciding row, the body does not set it).
  2. G1 in behaviour, for S: a letter inside a patch is spelled about half as often as one that ends a patch on random strings
     (0.25 against 0.46). P0 raises both and keeps the gap; F's second training stage closes it.
  3. The ability missing in all four models is not spelling. It is an edit at a named letter: F deletes a named letter that is not
     the last one in 0.19 of real words; a final letter cannot be scored from these rows, because a copy of the word cut at
     len(gold) bytes equals the gold [corrected 2026-11-11, AUDIT §8.19]. That is the target for a graft, with a reference inside
     the same model (0.40 on random strings).
  4. For `connector_1`: F has no room on spell (the rules then read log-odds only); S + P0 is the host with room (0.40 to 0.42
     inside a patch).
- **Not shown:** why F does better on random strings in del_char (short patches, no repeated letters and no vowels all differ);
  where F's inside-patch letters travel.

## 2026-11-10, `connector_1`: the first connection works; a letter read from the encoder's per-byte state and written as one direction at the body's last deciding row raises S + P0's spelling of held-out real words from 6 to 14 of 25

- **Run:** `results/bytegraft/connector/connector_1` (exit 0; `out/metrics.json` `steps.<host>_{known,maps,fit_half,test_half,free_running}`,
  `out/rows.jsonl`, `out/decodes.jsonl`, `out/table.txt`, copied to `results/connector_1/table.txt`), `bytegraft_connector` at
  `2016c1aec`, g6e.2xlarge, 21:33 to 21:57Z, 0.044 to 0.048 s per forward. Reviewed twice before launch
  (`review_2026-11-10_connector.md`, W1 to W5 and C1 to C6 fixed). Hosts F and S + P0, one at a time.
- **What it is.** Read: a ridge map from the encoder's state at a source letter's own byte to the letter, fitted on 900 real words.
  Write: the class-mean row for "the next letter is c" (26 directions, letter index 0 apart from the rest) added at the deciding row,
  the last body layer, at a strength chosen on a fit half (0.25 to 0.5 of the row's norm). No gradient step on any model. Test half:
  50 held-out real words (split by stem) and 50 random consonant strings, every cell split by whether the source letter ends a patch;
  the letters inside a patch are the deciding cells. The verdict rules were frozen before the run.
- **Known answers passed on both hosts** (`*_known`, `S+P0_load`): the teacher-forced parse against plain decoding on 10 items (bits
  1.0, bytes 0.99 and 1.0), own row written back stays on 24 of 24, S + P0's state root equals the commit's.
- **The row swap** (another item's deciding row at layer 15): the next letter follows the swapped row on 0.80 and 0.92 of inside-patch
  letters in F (random, real; 70 and 133 swaps) and 0.72 and 0.89 in S + P0 (72 and 133).
- **Test half, layer 15, letters inside a patch** (`*_test_half.verdicts.<kind>/inside`; top = share of letters whose top byte is the
  right letter, teacher-forced; changes are in the folded log-odds of the right letter, minus the random direction's, 95% interval):

| host, items (letters) | nothing added | exact letter | connector, hard read | connector over random | shuffled map over random | wrong byte: next letter over random |
|---|---|---|---|---|---|---|
| S + P0, real words (133) | 0.77 | 1.00 | 0.95 | +4.21 (3.64 to 4.73) | −3.15 (−3.59 to −2.76) | +6.70 (6.10 to 7.31) |
| S + P0, random strings (72) | 0.76 | 1.00 | 0.97 | +5.59 (4.90 to 6.15) | −4.46 (−5.03 to −3.94) | +6.31 (5.76 to 6.82) |
| F, real words (133) | 0.96 | 1.00 | 0.98 | +2.34 (1.98 to 2.68) | −1.65 (−2.06 to −1.30) | +6.83 (6.35 to 7.31) |
| F, random strings (70) | 0.99 | 1.00 | 0.99 | +3.18 (2.74 to 3.59) | −2.29 (−2.85 to −1.80) | +7.33 (6.92 to 7.71) |

  The read names the right letter on 0.96 and 0.97 of test letters in F, 0.93 and 0.90 in S + P0 (real, random; `*_maps.read`); on
  real-word letters that end a patch 0.83 and 0.76, and S + P0's comparison cell "real, ends a patch" (29 letters) printed "the read
  is the problem". Every deciding cell printed "the deciding row sets the letter; a direction at this row writes the letter; the
  connector carries the letter". The space before the letter stays the top byte except in S + P0 on random strings (0.90, 0.94).
- **Free running** (`*_free_running`, `decodes.jsonl`; 25 items per kind, whole string right): S + P0 real words 6 → 14 (10 fixed, 2
  broken); S + P0 random strings 14 → 15 (8 fixed, 7 broken); F real 20 → 20 (3, 3); F random 23 → 24 (2, 1). Samples, S + P0:
  "above", plain " a p h o v", with the connector " a b o v e"; "sales", " s a l l e" then " s a l e s"; broken: "month", " m o n t h"
  then " m o n t t".
- **Readings (the coordinator's; one run, one item set, 25 free-running items per cell):**
  1. The step's intention is met for a host with room: a connection found by local tests, with no training of the joined system,
     carries a fact from one site to another and changes the answer, and each teacher-forced control behaves (a shuffled letter map
     lowers the right letter, the next byte's state raises the next letter, a random direction of equal size does neither); the
     free-running counts (6 → 14) were decoded with no random direction and no shuffled map [corrected 2026-11-11, AUDIT §8.4].
  2. In F the next letter passes through the body's last row (the swap is followed on 0.80 to 0.92). So F's spelling does not go
     around the body through the decoder, which `rand_1`'s reading 1 left open.
  3. With `letters_1`: F's body yields a patch's inside letters at the answer although a probe trained on other words cannot read
     them from the patch's row. The reading that fits both is a lookup by patch identity, as a token model knows the spelling of its
     tokens; a probe cannot learn such a lookup from other words. G1 is restated: the body receives which patch, not which letters.
     What would refute it: a probe trained and tested on the same patches still reads the inside letters near 0.2.
  4. This is one model's encoder joined to its own body past the pooling step. It is not yet two networks.
- **Not shown:** the comparison at equal numbers (a LoRA trained for spelling inside the host); the token model as host, which does
  not own a byte encoder; why random strings gain nothing free-running in S + P0 (the write lowers the space's share to 0.90 and the
  read is 0.90 there); layer 11 on the test half (the fit half chose 15).

## 2026-11-10, `tails_1` and `tails_2`: what F has over S: carrying F's attention outputs into S gives 0.81 of F's advantage and carrying all of F's MLP neuron writes gives none (F's attention outputs are computed on a stream that holds F's earlier MLP writes) [corrected 2026-11-11, AUDIT §8.5]; an attribution-ranked subset of neuron events "transfers" more than the whole; the strongest 8% of activations are not enough on these prompts

- **Runs:** `results/bytegraft/tails/tails_1` (exit 1 at part A, 21:59 to 22:07Z) and `tails/tails_2` (exit 0, 22:26 to 22:38Z;
  `out/metrics.json` `steps.{part_a,part_b,part_c_F,part_c_S+P0,overlap}`, `out/partC_items.jsonl`, `out/top256.parquet`),
  `bytegraft_tails` at `7a116b1e7` and `a6399191f` on `research/bytegraft-tails`, g6e.4xlarge, reviewed twice
  (`review_2026-11-10_tails.md` in that branch). 48 dev items per donor, read at S's first wrong byte (folded gold log-odds, fp32).
- **The stop of `tails_1`:** gates 4 and 7 compare two orders of the same sum; the line was 1e-4, a round number from the brief; the
  gaps were at most 1.5e-4 and 2.2e-4 (median about 1e-5) while the one-path gates read exactly 0. The line became 1e-3 from that
  measurement before any part B or C number existed. Lesson repeated from `letters_1`: a pass line is measured, not chosen.
- **Known answers, `tails_2`** (`part_a.gates`): all nine pass; for donor S + P0, every MLP event plus its attention outputs
  reproduces S + P0's own readout (share 1.0000, `part_c_S+P0.background.share_mlp_attn`).
- **Part C, the donor's outputs carried into S** (mean readout, 95% interval; `part_c_<donor>.background`):

| donor | S alone | donor alone | advantage | every MLP event | attention outputs alone | both |
|---|---|---|---|---|---|---|
| F | −1.85 | +2.16 | +4.00 (3.36 to 4.63) | −0.04 of it (−0.17 to 0.09) | 0.81 (0.74 to 0.87) | 0.78 (0.68 to 0.88) |
| S + P0 | −1.87 | +0.73 | +2.60 (2.08 to 3.15) | 0.32 (0.13 to 0.52) | 0.77 (0.65 to 0.90) | 1.00 |

  For F the frozen rule printed no count (`counts: false`: the every-event change is −0.14, −0.66 to 0.37).
- **The ranked subsets** (`part_c_<donor>.score`): adding only the M events with the largest gradient times difference, the readout
  with F as donor is −1.21, −0.37, +0.54, +1.79, +2.65, +3.00 at M = 1, 4, 16, 64, 256, 1,024: 256 events give 1.12 of F's advantage
  where all of them give −0.04. With S + P0 as donor 64 events give 1.15 of its advantage and 4,096 give 2.24. Ranking by the size of
  the difference gives nothing at any M (−1.86 to −2.14); random events nothing.
- **Overlap of F's and P0's top 256** (`overlap`): 93 shared (layer, neuron) per item against 0.57 by support-matched chance and 32
  for another item of the same task. Not read as "the same neurons": both scores share the host's gradient and the host's own write.
- **Part B, the strongest 8% (655 of 8,192) kept at every layer and row** (`part_b.cells.<model>`; KL from the intact next-byte or
  next-token distribution in nats, mean; share of items whose top pick is unchanged):

| model | strongest 8%, norm free | strongest 8%, scale held | random 8% | all but the strongest 8% |
|---|---|---|---|---|
| S | 0.79, pick kept 0.60 | 0.56, 0.71 | 2.81, 0.12 | 2.84, 0.12 |
| F | 1.81, pick kept 0.27 | 1.68, 0.33 | 4.87, 0.02 | 4.71, 0.02 |
| O | 1.97, pick kept 0.44 | 1.23, 0.67 | 10.75, 0.00 | 10.52, 0.00 |

  F's gold log-odds falls from +2.16 to −2.13. By the frozen rule (median below 0.5 nats and below the random control) only S with
  the scale held keeps its distribution (median 0.43).
- **Readings (the coordinator's; 48 items, one position each, items S gets wrong and the donor right):**
  1. The count asked for does not exist for F: none of F's advantage crosses as MLP neuron writes. It crosses as what attention
     moves between rows (0.81 from attention outputs alone). For the LoRA patch a third crosses in MLP writes and most in attention.
     This fits `pointer_1` (a state written at a word's row and read by the answer) and phase 1's map of P0 (layer 0's attention).
     It differs from phase 1's weight swap (F's MLP weights in S +1.81, attention weights +0.06): there S's stream was rebuilt by F's
     weights; here F's finished outputs are carried. The unit that must cross at run time is an attention write.
  2. A sparse set that suffices is not evidence that the difference is sparse. Choosing 256 of about five million signed differences
     with the answer's own gradient builds a set that pushes the answer further than the donor does. The review's guard (shares of
     the donor's advantage, the every-event reference, no count below a ceiling) is what kept this from being reported as "a few
     hundred neuron events carry the skill". Owed for any later ranked subset: the same ranking on a donor run of another prompt.
  3. On our dense models with the norm after the MLP, the strongest 8% matter far more than a random 8%, and removing them is as bad
     as keeping a random 8%; but keeping only them changes the model's pick on 29 to 73% of these items. The paper's figure (KL 0.14
     on web text with 92% removed, `LIT_surgery.md` §4a) is not reproduced here. Not like for like: one decision position per item on
     hard prompts, 8,192 units all computed, bytes against tokens (`part_b.caveats`).
- **Next:** the same question in attention's unit (`GRAFT.md` first steps, 10).

## 2026-11-10, `pointer_2`: in F one direction moves a deletion to another word as often as swapping full rows does (del_word, 12 pairs from about 6 sentences; the frozen reading pooled over tasks was "ceiling below the line" in every model) [corrected 2026-11-11, AUDIT §8.6]; in the LoRA-patched models it clears the edit but does not set it; insertion does not use this state

- **Run:** `results/bytegraft/pointer/pointer_2` (exit 0; `out/metrics.json` `steps.{A,B,variant,fit,C}_<model>`, `steps.X_<donor>><host>`,
  `summary.lines`; `out/runs.jsonl` 3,230 decodes; `out/directions.pt`), `bytegraft_pointer2` at `45f7ddd9d` on
  `research/bytegraft-ptr2`, g6e.4xlarge, 22:12 to 22:39Z, reviewed (`review_2026-11-10_pointer2.md` in that branch; the fix read by
  the coordinator). Sentences split into a fit half and a test half; the point, the row variant and the direction come from the fit half.
- **Known answers passed in all three models** (`A_*`): own rows written back stay on 24 of 24; `pointer_1`'s stored swaps at point 9
  reproduce on 24 of 24 pairs.
- **Both candidate words' rows swapped together** (the most a word-row write can do; test half, follow, `C_*` "B"): del_word F 0.50,
  S + P0 0.80, O + P0 0.58 (10 to 12 pairs each); sub_word 0.50, 0.58, 0.42; ins_word 0.00 in all three (0 of 36). Best point 9.
- **The direction** (the mean of a word's last row when it is the operand minus when it is not; written as "set the coordinate" at a
  third word and cleared at the operand's word; point 9; test half; share of pairs where the edit moved to the third word):

| del_word | full rows | the direction | random direction | word-identity direction | clear alone: no edit | set alone: both edited |
|---|---|---|---|---|---|---|
| F (12 pairs) | 0.50 | 0.58 (0.33 to 0.83) | 0.00 | 0.00 | 0.33 | 0.17 |
| S + P0 (10) | 0.80 | 0.00 | 0.00 | 0.00 | 1.00 | 0.10 |
| O + P0 (12) | 0.58 | 0.25 (0.00 to 0.58) | 0.00 | 0.00 | 0.92 | 0.25 |

  sub_word: F 0.25 (full rows 0.50), S + P0 0.33 (0.58), O + P0 0.17 (0.42). Sixteen directions do no better than one (F del_word
  0.58, 0.58). The change written is about 0.5 to 0.7 of the row's norm, the same for the controls.
  Printed readings (frozen rules): F del_word "a direction sets the address"; S + P0 del_word "no"; pooled over tasks, every model
  "ceiling below the line" (full rows 0.33, 0.44, 0.33). Sample, F: "The little bird was very proud of his hard work.", base deletes
  "little", third word "bird": wrote " The little was very proud of his hard work." (moved). S + P0, "He did not want to play with a
  big dog.", base deletes "not", third "want": wrote the sentence unchanged (cleared, not set).
- **Across tasks and models** (`C_*` "across tasks", `X_*`): in F the direction fitted on sub_word moves del_word's edit on 0.58, as
  del_word's own does; del_word's on sub_word 0.25, as sub_word's own. S + P0's direction used in F moves F's deletion on 0.58, F's
  own rate; F's direction in O + P0 0.17 to 0.25 against O + P0's own 0.25; in S + P0 0.00 against its own 0.00.
- **Readings (the coordinator's; exploratory: 10 to 12 pairs and about 6 sentences per cell):**
  1. In F, for deleting a word, the address is one direction: set at another word's row and cleared at the named word, it moves the
     deletion as often as swapping both words' full rows (7 and 6 of 12), where a random direction and a word-identity direction of
     the same size move nothing. The same direction serves substitution and comes out the same from S + P0.
  2. In the LoRA-patched models the direction is needed (clearing it stops the deletion on 10 of 10 and 11 of 12) but does not mark a
     new word (0 of 10, 3 of 12), although full rows do (0.80, 0.58). Something beyond this coordinate at the word's last row marks a
     word there. `pointer_1` had the same asymmetry with full rows of one word.
  3. Insertion is outside this account: no write at the word rows moves it in any model.
  4. For a connector's condition: in F the address can be written and read as one coordinate for deletion and substitution; in the
     patched models it can be read (and cleared) but not written this way.
- **Not shown:** which other part of the row marks a word in the patched models; where insertion keeps its operand; more than about
  6 sentences per cell.

## 2026-11-10, two short reads after research pass 6 (stored rows, no GPU)

- **A letter alone in its patch is not easier to delete** (`rand_1` `out/rows.jsonl`, del_char, targets that occur once and are not
  the last letter): F on random strings 6 of 15 when the target is a single-letter patch, 28 of 71 when it shares a patch; S + P0 0
  of 12 and 15 of 74. So the hosts' weakness at deleting a named letter is not for want of a row per letter, and the word-edit state
  of `pointer_1` does not act on letter rows. A connector that only delivers letters will not give this ability; what is missing is
  a computation none of our models has.
- **What pass 6 changes** (`research_pass_2026-11-10c.md` §4): `connector_1`'s last-layer write must be read against adding the
  probe's letter to the logits, and a connection has to be shown where the host computes with what is written. The donor that
  carries a computation the hosts lack is F (word edits); `tails_2` says it crosses as attention writes. `heads_1` therefore reads
  F's head writes carried into S and into the token model O (`GRAFT.md` first steps, 10).

## 2026-11-10, `connector_O`: the first join of two networks works; the token model spells from the byte encoder's letters through 26 directions, and the byte model's own directions do it unchanged

- **Run:** `results/bytegraft/connector/connector_o_1` (exit 0; `out/metrics.json` `steps.{known_read,<host>_known,<host>_fit_half,
  <host>_test_half,<host>_free_running}`, `out/rows.jsonl`, `out/decodes.jsonl`, `out/table.txt`, copied to
  `results/connector_o_1/table.txt`), `bytegraft_connector_o` at `10c5104f6`, g6e.4xlarge, 22:52 to 23:14Z, reviewed
  (`review_2026-11-10_connector_o.md`). Hosts: O untouched, then O + P0. The read is `connector_1`'s (S's encoder, the letter's own
  byte); the write is a class direction at the host's last body layer at the token before the letter. Same items as `connector_1`.
- **Known answers passed** (`known_read`, `*_known`): the read matches `connector_1`'s record on all 636 test letters; O's stored
  decodes reproduce on 20 of 20; own row written back stays on 24 of 24 (difference exactly 0); teacher forcing agrees with
  `token_decode` on 48 of 48 and 23 of 23 tokens.
- **The row swap:** followed on 1.00 of swaps in every cell of both hosts (306 swaps per host).
- **Test half, layer 15, letters inside a token** (changes in the log-odds of the letter's token; 95% interval; "over random" is
  minus the random direction's change):

| host, items (letters) | nothing added: top share | exact letter over random | connector (hard read) over random | with the byte model's directions, exact over random | their share of the host's own |
|---|---|---|---|---|---|
| O, real words (131) | 0.84 | +4.73 (4.20 to 5.30) | +4.22 (3.59 to 4.83) | +4.62 (4.09 to 5.17) | 0.98 |
| O, random strings (57) | 0.79 | +5.09 (4.65 to 5.51) | +4.70 (4.01 to 5.26) | +4.41 (3.77 to 4.95) | 0.87 |
| O + P0, real words (128) | 0.68 | +6.00 (5.46 to 6.52) | +5.39 (4.66 to 6.02) | +5.95 (5.43 to 6.46) | 0.99 |
| O + P0, random strings (57) | 0.23 | +7.77 (7.35 to 8.21) | +7.22 (6.24 to 8.00) | +7.65 (7.18 to 8.16) | 0.98 |

  Every deciding cell printed "the deciding row sets the letter; a direction at this row writes the letter; the connector carries the
  letter", and "Bolmo's directions write the letter in the token model with no map: yes"; the comparison cell "real words, ends a
  token" in O printed "the read is the problem" (the read is 0.76 there).
- **Free running** (`*_free_running`; 25 items per kind, whole string right; plain, then with the connector):
  O real words 11 → 15 (8 fixed, 4 broken), the same with the byte model's directions; O random strings 14 → 19 (7, 2), 16 with the
  byte model's directions; O + P0 real words 6 → 14 (9, 1) and random strings 2 → 16 (14, 0), the same with either set.
- **Depth** (`*_fit_half.sweep`, fit half, exact letter, mean change against nothing added): at layer 15 up to +3.72 (O) and +5.49
  (O + P0) at half the row's norm; at layer 11 at most +0.80 and +0.93, and negative from a ratio of 2.
- **Readings (the coordinator's; one run, one item set, 25 free-running items per cell):**
  1. Two networks with different interfaces are joined with no training of either or of the pair: a token model that has no byte
     encoder takes each next letter from the byte model's encoder running beside it, and spells more strings right. The controls
     behave in every deciding cell.
  2. The token model's last row sets its next letter completely (1.00), more cleanly than in the byte models (0.72 to 0.92).
  3. The 26 directions are shared: the byte model's class means, never fitted to the token model, do 0.87 to 0.99 of what the token
     model's own do. O's body tensors equal S's (`O_load.body_equals_S`), so the byte model's class means are expected to work in O;
     this is shown, not surprising [corrected 2026-11-11, AUDIT §8.7].
  4. What this is, said plainly (research pass 6): a probe and a write at the last layer, which is steering, close to adding the
     probe's letter to the output. A write at layer 11 moves the letter a fifth as much, so little here shows the host computing
     with what is written. Used as a part, it gives a host letters it does not have. Not yet run: the probe's letter added to the
     logits, the word spelled out in the prompt, a LoRA trained for spelling inside the host.
  5. P0 lowers the token model's spelling of random strings (plain 2 of 25 against 14 untouched); the connector restores it (16).

## 2026-11-10, `heads_1`: F's attention writes carried into the untouched token model make it pick the right token on 88% of items it got wrong, against 65% for the LoRA patch and 0% for a donor without the skill; the crossing is spread over heads; the two donors' top-16 head lists share 10 (both orders are built from S's gradient) [corrected 2026-11-11, AUDIT §8.8]

- **Run:** `results/bytegraft/heads/heads_1` (exit 0; `out/metrics.json` `steps.{part_a,part1_F,part1_S+P0,overlap_top16,part2,summary}`,
  `out/part1_items.jsonl`, `out/part2_items.jsonl`, `out/o_rows.parquet`), `bytegraft_heads` at `6c343e5b0`, g6e.2xlarge, 23:34 to
  23:47Z, reviewed twice (`review_2026-11-10_heads.md`). The method of part 1 is cross-model activation patching by head (CMAP,
  2402.14811); added: a head order fixed on a fit half of the items and read on held-out items, two donors, and part 2.
- **Known answers passed** (`part_a.gates`, nine): head writes sum to the attention output (relative error 3e-7, no bias); the empty
  set and the host's own heads leave the host exactly; all 256 heads equal the attention output written in; `tails_2`'s per-item
  attention-alone readouts are reproduced; O's stored decodes reproduce on 20 of 20; O's heads into O leave O exactly.
- **Part 1, host S, held-out items** (24 for F, 23 for S + P0; folded gold log-odds at S's first wrong byte):

| donor | S alone | donor alone | all 256 heads carried | top 16 | top 32 | top 64 | top 128 | pick becomes gold, all heads |
|---|---|---|---|---|---|---|---|---|
| F | −1.72 | +2.16 | +1.57 (change +3.29, 2.47 to 4.19) | 0.44 of that change | 0.54 | 0.67 | 0.74 | 0.88 |
| S + P0 | −1.73 | +0.82 | +0.20 (change +1.93, 1.21 to 2.66) | 0.48 | 0.65 | 0.73 | 0.83 | 0.78 |

  One head gives 0.10 of the all-heads change, two 0.17 to 0.19. Random sets of 16 and 64 give nothing reliable (readouts −1.79 to
  −0.24 for F); the bottom 16 of the order lower the readout (−2.92). Printed reading, both donors: "spread".
  F's top heads (layer, head): 12.3, 12.6, 13.12, 11.2, 12.8, 10.8, 15.3, 14.12. S + P0's: 12.3, 12.8, 12.6, 13.12, 8.1, 10.1, 15.0,
  15.3. Ten of the two top-16 lists coincide, against 1.0 expected (`overlap_top16`, p 2e-10).
- **Part 2, host O untouched, 48 dev items of the word tasks that F answers and O does not** (gold token at O's first wrong token,
  teacher-forced; rows matched by byte spans, 0.989 of O's rows carried, the deciding token carried on 47 of 48):

| carried into O | change in the gold token's log-odds | O's pick becomes the gold token |
|---|---|---|
| nothing | 0 (O alone reads −2.09) | 0.00 |
| all of F's attention head writes | +3.53 (3.02 to 4.06) | 0.88 (0.79 to 0.96) |
| all of S's (same body, no skill) | +0.01 (−0.06 to 0.08) | 0.00 |
| O with the LoRA patch, no join | +2.39 (1.88 to 2.96) | 0.65 (0.50 to 0.79) |

  With F's order from part 1 unchanged: top 16 give 0.46 of the all-heads change, top 64 give 0.76; random 16 lie below. Printed
  readings: "F's attention writes raise the token model" (all items, and the 47 with the deciding token carried); top k "spread".
- **Readings (the coordinator's; 24 to 48 items per cell, one run, teacher-forced at one position per item):**
  1. A join of two networks: F is a byte model fine-tuned end to end, O a token model never trained on these tasks; only F's
     attention writes cross, at matched rows. With F's attention writes in all 16 layers, O's pick at one teacher-forced position
     becomes the gold token on 42 of 48 items it had wrong; no arm separates O's MLPs from the direct path of F's late writes to O's
     unembedding. A donor with the same body and no skill does nothing (+0.01), so the effect is not the act of writing at matched
     rows. The items were chosen because F answers them, so the comparison with the LoRA patch (31 of 48) favours F
     [corrected 2026-11-11, AUDIT §8.9].
  2. The crossing is not a few heads: half needs 32 of 256, four fifths needs 128 or more. A graft of this skill is a wide bundle of
     attention writes, not a short list. One agent per head is still a list of 256 objects, each small.
  3. The two orders share 10 of 16 heads (7 of the 10 in layers 11 to 13) against 1.0 for a uniform draw; both are S's gradient
     times a donor's difference on partly shared items (mean scores correlate 0.72), so a shared route is not shown until the
     overlap beats an order built from the same gradient with a third donor [corrected 2026-11-11, AUDIT §8.10].
  4. Not shown: free running. Everything here is one position per item with the gold prefix. Whether the joined token model
     answers whole items is the next job (`GRAFT.md` first steps, 11). The control "another item, rows aligned from the end" is in
     the file but its alignment mixes the shared few-shot rows (review C5); it is not quoted.

## 2026-11-10 to 11, `bench_1` and its first four questions: the server reproduces stored results exactly; writing a word letter by letter beats the letter connector; a match connection takes F from 0.51 to 0.95 on "does the word contain this letter"; F with that one connection attached scores 52.92 over the 12 tasks against 48.58 alone (contains_char at 0.99 on the dev items that set θ and the strength; with the held-out 0.96, 52.67) [corrected 2026-11-11, AUDIT §8.11]

- **The server:** `results/bytegraft/bench/bench_1` (`bytegraft_bench` at `c55069b3b`, g6e.2xlarge, launched 23:18:38Z, reviewed twice,
  `review_2026-11-10_bench.md`). Start-up known answers a to g passed (`out/metrics.json` `known`): state roots, 20 stored decodes
  per model with 0 differing, own rows written back, 8 stored `pointer_1` swaps, the deciding row written back with a log-odds
  change of exactly 0.0, teacher forcing against generation, and the three edits against each other. Acceptance,
  `bench/q_pointer1_repro.py` (59 lines): 48 of 48 generated texts equal `pointer_1`'s stored runs, 44.5 server seconds. From launch
  to that answer: 10 minutes. Each question below is a script of requests to the warm server; every number carries its request ids
  in `results/bench_q1/*.json`.
- **Question 1, the text route** (`bench/q_text_route.py`, `results/bench_q1/text_route.json`; `connector_O`'s 25 + 25 free-running
  items per host; its stored plain decodes reproduced 50 of 50). Right of 25, real words then random strings: O plain 11, 14; the
  source word written with a space between letters 25, 25; `connector_O` 15, 19. O + P0 plain 6, 2; spaced 17, 22 (21, 24 with the
  few-shot words spaced too); `connector_O` 14, 16. Reading: for spelling, writing the answer itself into the prompt (the spaced
  word is the gold string) does more than the connector; this is copying, not a spelling route [corrected 2026-11-11, AUDIT §8.20].
  The connector is a part that works where the input cannot be changed, not the best way.
- **Question 2, the match connection for contains_char** (`bench/q_match_contains.py`, `q_match_contains2.py`; three lines in the
  briefs: no fine-tuning; a probe as the read, a product of two reads as the match, a steering direction as the write). Read: a
  ridge map from the encoder's state at a letter's byte to the letter. Match: the read at the named letter's byte times the read at
  each byte of the word, maximum over the word. Write: strength × (match − threshold) × (mean row before "Yes" minus mean row
  before "No") at the last prompt row, last layer.
  First version (`match_contains.json`; 50 held-out dev items; read fitted on 680 letters, 0.84 to 0.89 per letter): S + P0 0.64 →
  0.88 (0.78 to 0.96), printed "gives the answer"; F 0.46 → 0.68, "partly"; the agent's cautions: a constant push toward "No"
  alone gives S + P0 0.78, and the threshold was set on words the read was fitted on.
  Second version (`match_contains2.json`; rule written before the run; read fitted on 4,745 letters of 796 other words, 0.97 to
  0.99 per letter; threshold and strength set on dev; test: 100 published items never read, no shared stems):

| 100 published items | none | match connection | exact (ceiling) | letters permuted | another item's word | constant write | random direction |
|---|---|---|---|---|---|---|---|
| F, own direction | 0.51 | 0.96 (0.92 to 0.99) | 1.00 | 0.45 | 0.52 | 0.49 | 0.51 |
| F, S + P0's direction | 0.51 | 0.95 (0.90 to 0.99) | 1.00 | 0.44 | 0.52 | 0.67 | 0.51 |
| S + P0 | 0.60 | 0.93 (0.88 to 0.98) | 1.00 | 0.47 | 0.55 | 0.49 | 0.37 |

  Printed "the match connection gives the answer" on both hosts; teacher-forced and free-running numbers are equal; the row swap
  is followed on 93 of 100 in S + P0 and tells nothing in F, which answers "No" on every item. The match signal alone, with no
  model, classifies 0.97 (F's read, AUC 0.998) and 0.94. Samples, F: "kingdom", letter d: plain "No" (p 0.68), with the connection
  "Yes" (p 0.92); wrong: "film", letter m: match 0.14 under the threshold 0.17, wrote "No". F's strength sits at the top of the
  grid (2.0).
- **Question 3, the first assembled score** (`bench/q_assembled_f1.py`, `assembled_f1.json`; all 1,200 dev items; nothing refitted).
  The connection acts when F's own top next byte is "Y" or "N" and the prompt's last line holds two quoted spans of which the first
  is one byte: it acted on 100 of 100 contains_char items, 3 of 100 contains_word items (the word "a"; none broken), and none of
  the other ten tasks' items. Means over the 12 tasks: F alone 48.58 (46.33 to 51.00); S + P0 alone 35.08; the better model per task
  52.58; F with the connection 52.92 (50.75 to 55.17) with its own direction, 52.58 with S + P0's (contains_char at 0.99 on the
  dev items that set θ and the strength; with the held-out 0.96, 52.67) [corrected 2026-11-11, AUDIT §8.11]. Gain over F +4.33 (3.50 to
  5.17); difference from the better model per task +0.33 (−0.75 to 1.50). Printed: "the assembled system is above each model
  alone": true; "acts only where it should": false by the 0.02 line (the three "a" items). contains_char on dev is 0.99 but dev set
  the threshold; the held-out number is the 0.96 above.
- **Readings (the coordinator's):**
  1. The way of working changed today: a new question took about 20 to 45 minutes from brief to a committed, known-answer-checked
     result, with no new job, review or launch (four questions, 36 requests, about 21 minutes of server time).
  2. The match connection is real and held out, and it puts an assembled system above both models. It is also the far end of a
     range: the connection computes the answer (the match alone classifies 0.97) and the host writes it. In F the letters come from
     F's own encoder, so this is a new route for what F carries plus one product, not information from another network.
  3. One connection brings the assembled F level with choosing the better model per task. Going above that needs a second gain;
     the candidates are the tasks where neither model is good (the four character edits, 2 to 28) and writing a word from its
     letters (18 against 41).

## 2026-11-11, bench question 5: the match connection across two networks: the token model writes the answer of a classifier read from the byte encoder (its answer equals the sign of (match − θ) on 96 to 97 of 100 items and does not beat the match alone, 0.94; by research pass 6's rule this is not yet a connection in which the host computes) [corrected 2026-11-11, AUDIT §8.12]; the token model answers "does the word contain this letter" at 0.94 to 0.95 through the byte encoder's letters, and writing the word letter by letter in its prompt does not help

- **Run:** `bench/q_match_contains_o.py`, `results/bench_q1/match_contains_o.json` (9 requests, 234.6 server seconds on `bench_1`; rule
  written before the run, as the second version's). Hosts O untouched and O + P0. The read is the second version's, on S's encoder
  running on the same prompt; the match is the one already computed (difference from `match_contains2.json` exactly 0.0); the write
  is a direction at the host's last prompt row, last layer. Test: the same 100 published items.
- **Known answers passed:** 20 stored O decodes with 0 differing; the row written is the one that decides the first answer token;
  own row written back and a zero write change nothing. The row swap is followed on 1.00 of informative swaps (53 in O, 51 in O + P0).

| 100 published items | none | match connection | exact | letters permuted | another item's word | constant write | random direction | word spaced in the prompt, no connection |
|---|---|---|---|---|---|---|---|---|
| O, own direction | 0.53 | 0.94 (0.89 to 0.98) | 1.00 | 0.44 | 0.52 | 0.51 | 0.78 | 0.51 |
| O, O + P0's direction | 0.53 | 0.95 (0.90 to 0.99) | 1.00 | 0.44 | 0.52 | 0.49 | 0.78 | |
| O, S + P0's direction (no map) | 0.53 | 0.95 (0.90 to 0.99) | 1.00 | 0.44 | 0.52 | 0.49 | 0.78 | |
| O + P0, own direction | 0.51 | 0.92 (0.86 to 0.97) | 1.00 | 0.46 | 0.57 | 0.49 | 0.60 | 0.58 |

  Printed: O "the match connection gives the answer" on all three arms; O + P0 "partly" (the other-word control is 0.57 against a
  line of 0.56). Teacher-forced and free-running numbers are equal. Strength 2.0 on every arm, the top of the grid. Samples, O:
  "kingdom", letter d: plain "No", with the connection "Yes"; wrong: "not", letter t: match 0.20 over the threshold 0.155, still "No".
- **Readings (the coordinator's; 100 items, one run):**
  1. The token model writes the answer of a classifier read from the byte encoder: its answer equals the sign of (match − θ) on 96
     to 97 of 100 items and does not beat the match alone (0.94). By research pass 6's rule this is not yet a connection in which
     the host computes [corrected 2026-11-11, AUDIT §8.12]. Here the simple route fails: with the word written letter by letter in its own prompt the
     token model stays at 0.51, while the connection takes it to 0.95. For spelling the prompt route won (question 1); for the
     match it does not, because the token model does not compute the match even when it is shown the letters.
  2. The byte model's direction for "Yes" against "No" works in the token model with no map (0.95), as its letter directions did.
  3. A caution outside the frozen rule: a random direction carrying the true match sign lifts O to 0.78 at this strength. The
     scalar carries the information and O's last row passes it on through almost any direction, so the "random direction" control
     does not separate direction from signal in this host. The controls that do are the permuted letters (0.44) and the other
     item's word (0.52).
  4. As before, the connection computes the answer and the host writes it.

## 2026-11-11, `join_1`: the token model joined to the fine-tuned byte model during generation answers whole items; over the 12 tasks 19.2% alone, 39.0% joined, 16.7% with a donor that lacks the skill, 29.6% with the LoRA patch inside it, 49.2% for the donor alone

- **Run:** `results/bytegraft/join/join_1` (exit 0; `out/metrics.json` `steps.{known_answers,results,summary}`, `out/decodes.jsonl` 2,380
  decodes), `bytegraft_join` at `eafdfbab3`, g6e.2xlarge, 00:25 to 00:52Z, reviewed (`review_2026-11-10_join.md`). Host O untouched;
  at every step of generation F runs beside it on the same text (the prompt and O's own output so far) and F's attention head
  writes are carried into O at matched rows; O writes every token; nothing is trained and nothing was chosen on these items for the
  all-heads join. 340 dev items (40 per word task, 20 per other task), none sharing a sentence or word with the items that ordered
  the heads in `heads_1`. 0.975 of O's rows are carried on average and the newest token on 0.91 of steps.
- **Known answers passed** (`known_answers.gates`, six): the step-by-step decode equals plain `token_decode` and the stored published
  rows; O's own heads as the donor give O's tokens exactly; the empty set gives O's tokens; the kept parses give the from-scratch
  tokens; the joined log-odds reproduce `heads_1`'s per-item numbers; O + P0's state root.
- **Whole items right, free running** (`results.accuracy`):

| task (items) | O alone | joined, all 256 heads | top 32 heads | top 64 | joined to S (no skill) | O + P0, no join | F alone |
|---|---|---|---|---|---|---|---|
| del_word (40) | 0.03 | 0.62 | 0.40 | 0.47 | 0.03 | 0.47 | 0.80 |
| sub_word (40) | 0.10 | 0.80 | 0.50 | 0.60 | 0.07 | 0.72 | 0.88 |
| ins_word (40) | 0.20 | 0.62 | 0.65 | 0.78 | 0.20 | 0.50 | 0.78 |
| swap_word (40) | 0.05 | 0.30 | 0.15 | 0.12 | 0.05 | 0.20 | 0.45 |
| contains_word (40) | 0.72 | 0.62 | 0.80 | 0.82 | 0.70 | 0.80 | 0.95 |
| contains_char (20) | 0.40 | 0.80 | 0.40 | 0.40 | 0.40 | 0.60 | 0.40 |
| spell (20) | 0.50 | 0.55 | 0.50 | 0.60 | 0.45 | 0.10 | 0.95 |
| del_char, ins_char, sub_char, swap_char, spell_inverse (20 each) | 0.05, 0.15, 0.05, 0.00, 0.05 | 0.20, 0.05, 0.05, 0.00, 0.05 | | | 0.00, 0.05, 0.00, 0.00, 0.05 | 0.00, 0.00, 0.00, 0.00, 0.15 | 0.20, 0.20, 0.20, 0.00, 0.10 |
| **mean, five word tasks** | 0.220 | 0.595 (0.525 to 0.66) | 0.500 | 0.560 | 0.210 | 0.540 (0.48 to 0.605) | 0.770 |
| **mean, 12 tasks** | 0.192 | 0.390 (0.346 to 0.433) | 0.313 | 0.342 | 0.167 | 0.296 (0.260 to 0.333) | 0.492 |

  Scored on the first len(gold) bytes with decoding stopped there; a copy of the word counts as deleting its last letter (strictly
  wrong answers: `results/audit_2026-11-11/audit_strict.json`) [corrected 2026-11-11, AUDIT §8.18].

  Joined minus O alone: +0.198 (0.148 to 0.246) over the 12 tasks, +0.375 (0.30 to 0.45) on the word tasks; joined minus the
  no-skill join: +0.223 and +0.385. Paired, joined against O alone: 107 items fixed, 22 broken; against O + P0: 62 and 34. The
  no-skill join against O alone: 2 fixed, 9 broken. Printed reading (frozen): "the joined token model does the task" for del_word,
  ins_word, sub_word, swap_word, contains_char and both means; "no" for contains_word, spell, spell_inverse and the four character
  edits. Sample: "The little girl was proud of her new friend." with "was" to delete: O alone wrote the sentence unchanged; joined
  it wrote " The little girl proud of her new friend." (right).
- **Readings (the coordinator's; one run, one item set, 20 to 40 items per task):**
  1. A first joined system exists. F is S after Bolmo's second stage and S's body is O's, so this is head patching from a
     fine-tune into its base body (CMAP's setting, published) across a byte-to-token row map, run at every step. It is not yet
     `GRAFT.md`'s target: it scores below F alone and its connection was not searched [corrected 2026-11-11, AUDIT §8.13]. Joined
     through attention writes only, with no training of either model or of the pair, the system answers whole items the host
     cannot: deleting a word 3% to 62%, substituting 80%, inserting 62%. A donor with O's body and no skill gives nothing (its
     writes change O's tokens on 123 items, F's on 259), so the gain is not the act of writing at matched rows; a donor matched to
     F on the size of the change was not run [corrected 2026-11-11, AUDIT §8.14].
  2. On the same items the join does more than the LoRA patch inside the host (0.390 against 0.296 over the tasks; 62 items fixed
     and 34 broken against it). P0 was trained for S, not for O, so this is not yet the comparison in the field's form: a LoRA
     trained on O itself at equal data is owed before any claim against in-host training.
  3. The joined system stays below its donor (0.39 against 0.49). It does not carry F's spelling (0.55 against 0.95) and lowers
     contains_word (0.62 against O's own 0.72 and F's 0.95). What attention writes do not carry is the next thing to find.
  4. The bundle is wide here too: 32 heads give 0.31, 64 give 0.34, all give 0.39 over the tasks.
  5. contains_char reads 0.80 joined against 0.40 for each parent, on 20 items; not built on until read on more items. These 20
     dev words are all of 4 to 9 letters; read on 20 fresh published words of 4 or more letters (`pair_1`), the join is right on
     10 of 20, O on 11 (`results/pair_1/readouts.json`) [corrected 2026-11-11, pair_1].
  6. Cost: the donor runs beside the host at every step (about three byte-model forwards and one token-model forward per token).

## 2026-11-11, `join_2`: on 600 published items on which nothing was fitted or chosen (41 of them decoded before by F and by O alone, never joined) [corrected 2026-11-11, AUDIT §8.15] the join holds (token model 24.3% alone, 48.5% joined, 21.3% with the no-skill donor); with the match connection in the same host 50.0%, the two connections do not interfere; and the join alone answers "does the word contain this letter" at 78% where each network alone is at 50 to 52% (half the words have 1 to 3 letters; on 20 fresh words of 4 or more letters the join reads 10 of 20) [corrected 2026-11-11, pair_1]

- **Run:** `results/bytegraft/join/join_2` (exit 0; `out/metrics.json` `steps.{known_answers,results,summary}`), `bytegraft_join` at
  `7f82ca547`, g6e.2xlarge, 01:39 to 02:10Z, reviewed (`review_2026-11-11_join2.md`). 600 published items, 50 per task, none sharing
  a word or sentence with dev, with `heads_1`'s fit items, or with the items and words the match connection was tested and fitted
  on (after this each character task keeps 179 of 1,000 items, half of them words of 1 to 3 letters; `summary.character_tasks`).
  Nothing was fitted or chosen on these items. Carried: 0.970 of O's rows, the newest token on 0.876 of steps.
- **Known answers passed** (nine): `join_1`'s six; F's decodes equal its stored published rows; the match connection alone gives
  bench question 5's answers where it writes; at strength 0 it gives O's tokens.
- **Whole items right, free running** (`results.accuracy.all`; 50 items per task):

| task | O alone | joined to F | joined to S (no skill) | O + match connection | assembled (join + match) | F alone | O + P0 |
|---|---|---|---|---|---|---|---|
| del_word | 0.02 | 0.62 | 0.02 | 0.02 | 0.62 | 0.64 | 0.52 |
| sub_word | 0.22 | 0.78 | 0.22 | 0.22 | 0.78 | 0.80 | 0.68 |
| ins_word | 0.10 | 0.72 | 0.10 | 0.10 | 0.72 | 0.80 | 0.30 |
| swap_word | 0.00 | 0.36 | 0.00 | 0.00 | 0.36 | 0.42 | 0.16 |
| contains_word | 0.50 | 0.74 | 0.50 | 0.50 | 0.74 | 0.94 | 0.68 |
| contains_char | 0.50 | 0.78 (0.66 to 0.88) | 0.48 | 0.94 | 0.96 (0.90 to 1.00) | 0.52 | 0.52 |
| spell | 0.68 | 0.66 | 0.68 | 0.68 | 0.66 | 0.82 | 0.38 |
| spell_inverse | 0.56 | 0.56 | 0.34 | 0.56 | 0.56 | 0.78 | 0.62 |
| del_char, ins_char, sub_char, swap_char | 0.16, 0.18, 0.00, 0.00 | 0.24, 0.14, 0.20, 0.02 | 0.18, 0.04, 0.00, 0.00 | as O | as joined | 0.26, 0.28, 0.20, 0.02 | 0.06, 0.00, 0.06, 0.04 |
| **mean, 12 tasks** | 0.243 (0.217 to 0.272) | 0.485 (0.452 to 0.518) | 0.213 | 0.280 | 0.500 (0.468 to 0.532) | 0.540 (0.508 to 0.573) | 0.335 |
| **mean, five word tasks** | 0.168 | 0.644 | 0.168 | 0.168 | 0.644 | 0.720 | 0.468 |

  Scored on the first len(gold) bytes with decoding stopped there; a copy of the word counts as deleting its last letter (strictly
  wrong answers: `results/audit_2026-11-11/audit_strict.json`; by the strict rule O 0.230, joined 0.472, assembled 0.487)
  [corrected 2026-11-11, AUDIT §8.18].

  Joined minus O alone +0.242 (0.203 to 0.278); joined minus the no-skill join +0.272 (0.233 to 0.310). Paired against O alone:
  joined 165 fixed, 20 broken; assembled 171 and 17; the no-skill join 8 and 26. Against O + P0: joined 139 and 49. Printed
  readings (frozen): "the joined token model does the task" for the five word tasks, contains_char, sub_char and both means; "the
  two connections do not interfere" (on the eleven other tasks the assembled system changes no item); "the assembled system does
  contains_char". The match connection acted on 50 of 50 contains_char items and on no other item.
- **Readings (the coordinator's; one run, 50 items per task):**
  1. The join holds on fresh items, and at about nine tenths of its donor: 0.485 against F's 0.540 over the tasks, 0.644 against
     0.720 on the word tasks, from a host at 0.243 and 0.168. `join_1`'s dev numbers were not favourable; these are higher.
  2. Two kinds of connection work in one host without touching each other. The assembled token model reads 0.500: twice its host,
     above the LoRA patch by 16 points, 4 points under the donor alone, and above the donor on contains_char (0.96 against 0.52).
  3. With only F's attention writes carried, the token model answers contains_char at 0.78, where O alone is at 0.50, F alone at
     0.52 and the no-skill join at 0.48; on words of 1 to 3 letters the join is right on 18 of 19 (`join_3`), on words of 4 or more
     on 16 of 21 in `join_3` and on 10 of 20 fresh items in `pair_1` (`results/pair_1/readouts.json`)
     [corrected 2026-11-11, pair_1]. O and F answer "No" on 50 and 49 of the 50 items (0.50 is the share of "No" golds; F's one
     "Yes" is right, hence 0.52); the joined model is right on 17 of 25 "Yes" and 22 of 25 "No" items. Half the words have 1 to 3
     letters (joined 0.88 on them, 0.68 on the rest). F's last prompt row holds the answer for a linear probe (0.74, question 6), so
     it is F's output, not F, that lacks it [corrected 2026-11-11, AUDIT §8.16]. `join_1` showed the same on 20 dev items (0.80
     against 0.40 and 0.40). F answers "No" on 49 of the 50 items here and on all 20 of `join_1`'s [corrected 2026-11-11, AUDIT §8.16]; a reading to test: F's body
     works out the match and F's own last steps do not use it, while O's last layers, which were never trained on the task, pass it
     through. On words of 1 to 3 letters the join is right on 18 of 19 against O's 9 (`join_3`). On words of 4 or more letters it is
     uncertain. The join is ahead of O on 20 rare dev words (16 against 8, loose rule) and on `join_3`'s 21 (16 against 11), and not
     on `pair_1`'s 20 fresh words (10 against 11). `join_3`'s and `pair_1`'s rates do not differ beyond chance (Fisher p = 0.11)
     [corrected 2026-11-11, pair_1] [corrected 2026-11-11, AUDIT b §8.5].
  4. What the join does not carry is what F knows about letters: spell 0.66 against 0.82, spell_inverse 0.56 against 0.78, and
     contains_word stays 20 points under F.
  5. Not yet above the donor alone over the whole set (0.500 against 0.540). The assembled system that is above each model alone is
     still F with the match connection (dev 52.92 against 48.58, bench question 3; with the held-out contains_char 0.96, 52.67)
     [corrected 2026-11-11, AUDIT §8.11].

## 2026-11-11, bench questions 6 and 7 (`bench_2`): the contains_char answer is in F's rows at point 13 taken together, not in its last row; F's early rows over the source word do not close the spelling gap

- **Runs:** `bench/q_emergent_contains.py`, `bench/q_letter_rows.py`; `results/bench_q2/{emergent_contains,letter_rows}.json`; session
  `results/bytegraft/bench/bench_2` (`c55069b3b`, start-up known answers passed), 8 requests, about 221 server seconds; rules written
  before the runs. Known answers passed in both (plain decodes equal the stored answers; own rows written back change nothing).
- **Question 6** (the 100 published contains_char items of question 5; 50 test items; host O, rows of F written by `replace`).
  O alone 0.48, F alone 0.46 (F answers "No" throughout). F's LAST prompt row written into O at one point, input to 15: 0.48,
  0.46, 0.46, 0.50, 0.46, 0.46, 0.46, 0.54, 0.46; S's row 0.48 to 0.52. EVERY prompt row of F whose span matches an O row (0.93 of
  O's rows) written at one point: point 5 0.58, point 9 0.46, point 13 0.76 (0.64 to 0.88; paired gain over O alone +0.28, 0.14 to
  0.44) on the test half; on the fit half, where the write is also unfitted, 0.68 against O's 0.58; no no-skill control was run for
  this condition [corrected 2026-11-11, AUDIT §8.21]. A ridge probe on F's last row reads the gold answer at 0.46 up to point 7 and at 0.74, 0.68, 0.68, 0.64 from point 9 to
  15; on S's row 0.46 to 0.56. Printed: "not in the last row". The second sentence, "F's last layer drops it", printed too but
  could not have failed here (O alone is already within 0.05 of F alone), as the agent flagged; it is not used.
- **Question 7** (items of `join_2` that F answered and the joined model did not: 10 spell, 11 spell_inverse, 11 contains_word;
  host O without the join). F's rows over the source span written at the input, 1, 3 or 5, and every matched prompt row at the
  input: test-half fixes 1 of 5 (spell; 1 other broken, 3 of 5 already right for O), 0 of 6 by the strict rule (spell_inverse; the
  one fix the code's rule counted wrote " seps" for " sep"), 2 of 6 (contains_word, every gold "No"); S's rows at the same points 0,
  0, 0 [corrected 2026-11-11, AUDIT §8.22]; printed "no" for all three tasks. Harm check: at most 2 of 15
  broken, 3 for the wide version on contains_word.
- **Readings (the coordinator's; 50 test items in question 6, 5 to 6 in question 7):**
  1. The same states read two ways: F's prompt rows at point 13, finished by the token model's last two layers and head, answer
     0.76; finished by F's own last layers and decoder they answer 0.46. So F's body holds most of what the join shows on this
     task (0.78), spread over rows, and F's own end does not express it. The join's 0.78 came from a sample about half made of words
     of 1 to 3 letters; on 20 fresh words of 4 or more letters the join reads 10 of 20 (`pair_1`) [corrected 2026-11-11, pair_1]. The single last row does not carry it, although a linear
     probe reads it there at 0.74. This is the tested form of `join_2`'s reading 3.
  2. The letter gap is not in F's early rows over the source word. The counts are too small to say more.

## 2026-11-11, `olora_1` and `olora_2`: the comparison in the field's form; a rank-1 LoRA trained on the token model reads 44.4% over the 12 tasks on the items where the untrained join reads 39.0%, and 54.5% against 59.5% on the word tasks

- **Runs:** `results/bytegraft/olora/olora_1` (exit 1 before any model loaded: the reader split `d_o.jsonl` with `str.splitlines`, which
  also breaks at U+2028, U+2029 and U+0085 inside JSON strings; 4 of its 20,000 rows hold them) and `olora/olora_2` (exit 0;
  `out/metrics.json` `steps.{known_answers,lr3e-4.results,lr1e-4.results,summary}`), `bytegraft_olora` at `42d85f3d6`, g6e.2xlarge,
  02:04 to 02:42Z, reviewed (`review_2026-11-11_olora.md`). Lesson: a job that reads a file no earlier job read reads the real
  file in full offline before its first launch; the fakes cannot show what is in it.
- **What was trained:** PEFT's rank-1 LoRA on O's 112 body matrices (753,664 numbers, α 32, U = 0 at start), fp32, phase 1's
  optimizer and schedules, on exactly the 97,536 training rows the mirrored phase-1 run logged (70,473 distinct), 3,048 steps,
  about 14 minutes per rate. Loss: cross-entropy on the answer's tokens. Stated beside every number: training prompts are the
  bank's zero-shot documents and evaluation uses 4-shot contexts, as for P0; this LoRA has labels only, where P0 also had F's
  output distribution as a teacher; the headline rate, frozen before launch, is 3e-4. Leak check: 0 exact overlaps of word or
  sentence with dev; 13 training rows share a stem with 8 dev words (11 of the 340 items).
- **Known answers passed:** with U = 0 the model reproduces O's stored decodes; O alone reproduces `join_1`'s stored texts; the
  trained numbers count 753,664; the loss falls (1.32 to 0.70 after 20 steps at 3e-4); merged weights equal W0 + (α/r)·U·Vᵀ.
- **On `join_1`'s 340 dev items** (`lr3e-4.results.join_items.all_items`):

| | O alone | joined to F, no training | O + P0 | LoRA trained on O, 3e-4 | LoRA trained on O, 1e-4 |
|---|---|---|---|---|---|
| mean, 12 tasks | 0.192 | 0.390 (0.346 to 0.433) | 0.296 | 0.444 (0.402 to 0.488) | 0.433 |
| mean, five word tasks | 0.220 | 0.595 (0.525 to 0.660) | 0.540 | 0.545 (0.490 to 0.600) | 0.560 |

  Scored on the first len(gold) bytes with decoding stopped there; a copy of the word counts as deleting its last letter (strictly
  wrong answers: `results/audit_2026-11-11/audit_strict.json`; on these items 5 of the LoRA's right answers are strictly wrong and
  none of the join's, so LoRA minus join is about +0.033) [corrected 2026-11-11, AUDIT §8.18].

  LoRA minus join, paired: +0.054 (−0.000 to +0.110) over the tasks, −0.050 (−0.130 to +0.025) on the word tasks; items fixed and
  broken by the LoRA against the join: 67 and 59. With the 11 stem-overlap items left out: +0.061 (+0.005 to +0.119). Per task the
  LoRA is ahead on contains_word (0.97 against 0.62), spell (0.80 against 0.55), spell_inverse (0.55 against 0.05) and swap_word
  (0.42 against 0.30); the join is ahead on sub_word (0.80 against 0.42) and ins_word (0.62 against 0.30); del_word is level (0.60,
  0.62). On all 1,200 dev items the LoRA reads 0.440 (0.418 to 0.463).
- **Reading (the coordinator's), as written before the run:** the two are of one size. Over the 12 tasks standard training is about
  five points ahead, with an interval that touches zero; on the word tasks the untrained join is about five points ahead, with an
  interval that includes zero. So the join is not a way to do better than training. It is a way to compose two networks with no
  trained number that lands where a standard LoRA lands, by a different route: the LoRA learns the letter tasks the join does not
  carry; at 3e-4 the join is ahead on sub_word and ins_word, at 1e-4 the LoRA is level on ins_word (0.65 against 0.625), so only the
  means (0.444, 0.433) are stable across the two rates [corrected 2026-11-11, AUDIT §8.17]. The donor must run beside the host, which training does
  not need. Not run: the LoRA on `join_2`'s published items; a LoRA with a teacher, as P0 had.

## 2026-11-11, the independent audit: every headline number recomputes equal; 13 of 14 claims hold with a correction, 1 does not

- **Who and how:** Claude Opus 5.5, a different model from the coordinator, with an Opus subagent for claims 6a to 6e
  (`connector_1`, `connector_o_1`, `pointer_1`, `pointer_2`, `tails_2`; `AUDIT_2026-11-11.md` §6). No model run. Every number was
  recomputed from the stored per-item rows (generated texts, gold from the item files, per-item log-odds), never from a job's
  summary; own bootstraps, 10,000 draws within task. Report
  `AUDIT_2026-11-11.md`; scripts and outputs `results/audit_2026-11-11/audit_<claim>.{py,json}`; commit `89fb9c63a`, merged
  `41258cf15`. The 22 sentences it named are corrected in place above, each tagged `[corrected 2026-11-11, AUDIT §8.<n>]`.
- **Its first line, verbatim:** "Of 14 claims, 0 hold as written, 13 hold with a correction, 1 does not hold (`rand_1`'s last-letter
  contrast in del_char; its spell number holds); every headline number recomputes equal from the rows."
- **The stop rule** (`audit_strict.json`). Every decode audited here stops once len(gold) bytes are out and is scored on those
  bytes. An output equal to the gold up to its length that then goes on is scored right. A token model's last token often runs
  past the gold: in `join_2` O "deletes" the last letter of "ask" by writing " ask" (gold " as"), and 7 of O's 8 right del_char
  answers are such copies. A byte model is cut at exactly len(gold) bytes, so a copy and a correct last-letter deletion give the
  same bytes. The code has a strict decode (`decode_strict`, `strict_correct`); no audited job used it. Strictly wrong answers
  counted wrong (upper bounds, since texts that end at the gold stay right): `join_2` O 0.243 → 0.230, joined 0.485 → 0.472,
  assembled 0.500 → 0.487; joined minus O does not move. `olora_2`, on `join_1`'s items: 5 of the LoRA's right answers are strictly
  wrong and none of the join's, so the LoRA's lead over the join goes from +0.054 to about +0.033. F's rows decoded through the
  closing quote (`items_bases.F.parquet`, the 100 published items per task): del_char 25 right by the loose rule and 12 by the
  strict one; sub_char 14 and 12; spell_inverse 86 and 84. F's per-task del_char and sub_char in `join_1`, `join_2` and `rand_1`
  cannot be checked from the banked texts.
- **WRONG** (a number or a sentence must change):
  - `join_2`: "600 items no job had decoded": 41 of them had been decoded by F (`smoke/rehearsal_2`) and by O (`o_transfer_1`);
    none of those runs chose anything (§8.15).
  - `pointer_1`: "zero above" point 7: F follows at point 11 on 1 of 24 (§8.1).
  - `pointer_1`: w2 "both deleted" for O + P0 is 0 3 5 0, not 0 3 4 0; `flags.py` split on spaces and missed a word before a
    period (§8.2).
  - `rand_1`: the last-letter contrast in del_char does not hold; every right final-letter answer is also a copy (F 14 and 12;
    O, which deletes other letters on 1 of 75, 14 of 16), and the banked rows cannot tell the two apart (§8.19).
  - Bench question 7: the one spell_inverse fix wrote " seps" for " sep"; by the strict rule 0 of 6 (§8.22).
  - Bench question 7: at the points chosen on the fit half S's rows fix 0, 0, 0; the 1 was S at point 5 on contains_word (§8.22).
- **WEAKER** (the result carries less than the journal said), by claim:
  - `join_1`: the no-skill donor changes O's tokens on 123 of 340 items and F changes them on 259, so the control is not matched on
    the size of the change; the matched control (F's writes from another item) was not run (§8.14). F is S after Bolmo's second
    stage and S's body is O's: the join is head patching from a fine-tune into its base body (CMAP, published), below F alone,
    with no searched connection (§8.13).
  - `join_2`: 166 of the 350 character-task items are words of 1 to 3 letters (contains_char joined 0.88 on them, 0.68 on the
    rest); "each network alone at 50 to 52%" is the constant "No" rate, while the joined model is right on 17 of 25 "Yes" and 22 of
    25 "No" items; "a thing neither network does alone" is true of the outputs only, since a probe reads F's last row at 0.74
    (§8.16).
  - `olora_2`: the join's lead on sub_word and ins_word holds at 3e-4 only; at 1e-4 the LoRA is level on ins_word (§8.17).
  - `heads_1`: the 48 part 2 items were chosen because F answers them, so the comparison with the LoRA patch favours F; no arm
    separates O's MLPs from the direct path of F's late writes (§8.9); both head orders are S's gradient times a donor's
    difference, the two maps correlate 0.72, and p 2e-10 is against a uniform draw only (§8.8, §8.10).
  - The match connection (questions 2, 3, 5): the answer equals the sign of (match − θ) on 96 to 99 of 100 items and the match
    alone classifies 0.97 and 0.94, so the host adds nothing to the classifier (§8.12); question 3's 52.92 uses contains_char 0.99
    on the items that chose θ, 52.67 with the held-out 0.96 (§8.11).
  - `connector_1`: no random direction or shuffled map was decoded free running (§8.4).
  - `connector_O`: O's body tensors equal S's, so the byte model's directions working in O "with no map" follows from identical
    weights (§8.7); the same free-running controls are missing.
  - `pointer_1`: the 8 del_word pairs per model are 4 sentences, different per model, so the comparison across models compares
    different sentences (§8.3).
  - `pointer_2`: 12 pairs from about 6 sentences, two of the 7 moves from one sentence; the frozen pooled reading was "ceiling
    below the line" in every model (§8.6).
  - `tails_2`: F's attention outputs are computed on a stream that holds F's earlier MLP writes, so "through attention outputs,
    not MLP neuron writes" says more than the numbers (§8.5).
  - Bench question 1: in the spaced prompt the gold string stands in the prompt on 25 of 25 items; the comparison is with copying
    (§8.20).
  - Bench question 6: the wide write has no fitted part; on the fit half it reads 0.68 against O's 0.58 (+0.10, against +0.28 on the
    test half); it has no no-skill control; a constant "Yes" scores 0.54 (§8.21).
- **What follows:**
  - (a) Every new decode is scored by the strict rule (decoded through the closing quote).
  - (b) `join_3`: the fresh-items join again, with strict scoring and two controls: a no-skill donor scaled to F's size of change,
    and F's writes from another item (`GRAFT.md` first steps, 15).
  - (c) The overlap of two head orders is not quoted as a shared route until it beats an order built from the same gradient with
    a third donor.
  - (d) The wide write of bench question 6 needs its no-skill control and both halves.
  - (e) Lesson: a scorer's stop rule is read against the task before a task's number is quoted. Here a copy was scored as a
    deletion.

## 2026-11-11, `join_3`: under strict scoring the join holds on 480 of `join_2`'s items (token model 22.7% alone, 45.6% joined over the 12 tasks); a no-skill donor scaled per layer so that its change, summed over all carried rows, lands at F's size gives 19.0% (22.7%, O's level, when the text before the quote is compared; the last prompt row holds under 1% of the matched size, so its size there is not matched) [corrected 2026-11-11, AUDIT b §8.1]; with F's writes taken from another item the token model writes that other item's text (397 of 480 items by difflib ratio; 344 to 397 by three measures, 160 exact; O alone 42 by the same measure, 41 of them on the two Yes/No tasks) [corrected 2026-11-11, AUDIT b §8.2], so the joined text is F's content

- **Run:** `results/bytegraft/join/join_3` (STATUS `exit=0`; `out/metrics.json` `steps.{known_answers,items,results,summary}`,
  `out/decodes.jsonl` 3,840 rows: id, task, condition, generated, correct, correct_old), `bytegraft_join` at `87cbfadcd` (branch
  `research/bytegraft-tails`), instance `i-05568604a2740d75b`, g6e.2xlarge, launched 04:03:11Z, results written 04:45:54Z. Reviewed
  before launch (`review_2026-11-11_join3.md` on the tails branch): one W finding, that the size match must be made on what lands
  after `post_attention_layernorm`, and C1 to C3; all fixed before launch (`NOTES_join.md`). Items (`steps.items`): 480, a seeded 40
  per task from `join_2`'s 600 published items; every other item was found inside the sample. Scoring (`results.scoring.rules`):
  every decode runs through the closing quote and is right only when its bytes equal the gold plus the quote; the old flag (the
  first len(gold) bytes) is stored beside it. Rows carried (`results.carried_share_mean`): 0.966 of O's rows for the F join, 0.859
  for the other-item join. Analysis of the stored rows: `results/join_3/other_follows.{py,json}`.
- **Conditions** (all 256 heads in every join): O alone; joined to F on the item's own run (`all`); joined to the no-skill donor S
  (`S`); `S_scaled`, the S join with S's correction scaled per item, layer and step so that the change that lands after
  `post_attention_layernorm` equals what F's correction lands in the same forward; `other`, F's writes from another item of the same
  task (never the same word or sentence and, for single words, not the same stem; 88 of the 200 word-task pairs share some word, 5
  share the operand word [corrected 2026-11-11, AUDIT b §8.3]; opposite gold on contains_char and contains_word; template rows map
  to themselves, the
  last line is aligned from its end); F alone; O + P0.
- **Known answers passed** (`known_answers.gates`, ten): `join_2`'s first seven (its two for the match connection do not apply);
  the old rule's flags and first len(gold) bytes reproduce `join_2`'s item by item (10); the scaled S join with k forced to 1 equals
  the plain S join exactly (11); the other-item join with the item as its own other equals the F join exactly (12). O's plain decode
  equals its step path on every item (`results.o_step_equals_plain`).
- **Whole items right, strict rule** (`results.accuracy.all.<condition>.<task>.mean`, equal to `results.scoring.strict.accuracy`;
  40 items per task):

| task | O alone | joined to F | joined to S (no skill) | S scaled to F's landed size | F's writes from another item | F alone | O + P0 |
|---|---|---|---|---|---|---|---|
| del_word | 0.03 | 0.57 | 0.03 | 0.03 | 0.00 | 0.60 | 0.42 |
| sub_word | 0.25 | 0.75 | 0.25 | 0.15 | 0.00 | 0.75 | 0.68 |
| ins_word | 0.12 | 0.70 | 0.12 | 0.12 | 0.00 | 0.78 | 0.28 |
| swap_word | 0.00 | 0.38 | 0.00 | 0.03 | 0.00 | 0.40 | 0.20 |
| contains_word | 0.47 | 0.75 | 0.53 | 0.65 | 0.17 | 0.97 | 0.72 |
| contains_char | 0.50 | 0.85 | 0.47 | 0.50 | 0.20 | 0.50 | 0.53 |
| spell | 0.62 | 0.50 | 0.57 | 0.57 | 0.00 | 0.78 | 0.15 |
| spell_inverse | 0.57 | 0.55 | 0.33 | 0.12 | 0.00 | 0.78 | 0.55 |
| del_char | 0.00 | 0.12 | 0.00 | 0.03 | 0.00 | 0.10 | 0.00 |
| ins_char | 0.15 | 0.10 | 0.05 | 0.07 | 0.00 | 0.25 | 0.00 |
| sub_char | 0.00 | 0.17 | 0.00 | 0.00 | 0.00 | 0.23 | 0.03 |
| swap_char | 0.00 | 0.03 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| **mean, 12 tasks** | 0.227 (0.194 to 0.258) | 0.456 (0.419 to 0.494) | 0.196 (0.165 to 0.227) | 0.190 (0.160 to 0.219) | 0.031 (0.017 to 0.046) | 0.510 (0.473 to 0.548) | 0.296 (0.263 to 0.327) |
| **mean, five word tasks** | 0.175 (0.130 to 0.225) | 0.630 (0.565 to 0.690) | 0.185 (0.140 to 0.235) | 0.195 (0.150 to 0.240) | 0.035 (0.015 to 0.060) | 0.700 (0.640 to 0.760) | 0.460 (0.400 to 0.520) |

  Entries are counts out of 40 at two decimals as Python prints them (0.575 prints 0.57, 0.225 prints 0.23); the exact value is at
  the key. `O_plain` (plain `token_decode`) equals `O` on every task. By the old rule (`summary.means_old_rule`), 12 tasks then word
  tasks: O 0.246, 0.175; joined 0.479, 0.630; S 0.219, 0.185; S_scaled 0.206, 0.195; other 0.031, 0.035; F 0.531, 0.700; O + P0
  0.329, 0.470. `other_follows.json` recomputes every strict mean from the stored rows: equal to `metrics.json`.

  Paired differences, strict rule (`results.scoring.strict.controls.differences.{all,word}.<difference>.mean`; the first two also in
  `results.differences`):

| difference | 12 tasks | five word tasks |
|---|---|---|
| joined − O alone | +0.229 (0.190 to 0.269) | +0.455 (0.380 to 0.525) |
| joined − S | +0.260 (0.219 to 0.304) | +0.445 (0.365 to 0.515) |
| joined − S_scaled | +0.267 (0.227 to 0.306) | +0.435 (0.365 to 0.505) |
| joined − other | +0.425 (0.385 to 0.465) | +0.595 (0.525 to 0.660) |
| S_scaled − O alone | −0.0375 (−0.0625 to −0.0125) | +0.020 (−0.025 to +0.065) |
| other − O alone | −0.196 (−0.229 to −0.163) | −0.140 (−0.195 to −0.090) |

  Items fixed and broken against O alone (`results.paired.O`): joined 127 and 17; S 5 and 20; S_scaled 16 and 34; other 4 and 98.
  Against O + P0 (`results.paired.O+P0`): joined 113 and 36. Items whose tokens differ from O alone (`summary.tokens_differ_from_O`):
  F join 344, S 145, S_scaled 271, other 431.
- **The size match** (`results.scoring.landed.S_scaled`): 39,840 layer-steps, F lands something on every one; the achieved ratio
  (S_scaled's landed size over F's in the same forward) lies inside [0.8, 1.25] on 1.0 of them, saturated 0.0, 1.0000 to 1.0005 from
  the 5th to the 95th percentile. Median k per layer (`k_by_layer.median`): 7.28 at layer 0, 1.56 to 2.45 at layers 1 to 15.
  Against the F join's own run at the first step, where every join reads the same text (`landed.first_step_landed_over_F`, median
  and 5th to 95th percentile over items and layers): plain S 0.17 (0.02 to 0.33), S_scaled 1.26 (0.91 to 1.50), other 0.97 (0.93
  to 1.04).
- **Printed readings (frozen, strict rule;** `summary.strict_readings`**):** for both means "the gain is the donor's skill on this
  item". Share of the gain given by S_scaled: 0.04 (word tasks) and −0.16 (12 tasks); by other: −0.31 and −0.85. "A matched push
  without skill gives part of it" and "another item's writes give part of it" did not print (neither interval lies above 0); "the
  scaled no-skill donor could not be matched" did not print (`landed.S_scaled.matched` true). The old rule prints the same sentence
  (`results.scoring.old.controls.readings`). `join_1`'s per-task rule (`results.readings.all`, strict) prints "the joined token model
  does the task" for the five word tasks, contains_char, del_char, sub_char and both means, and "no" for spell, spell_inverse,
  ins_char and swap_char; by the old rule del_char reads "no".
- **Which item the text follows** (`results/join_3/other_follows.json` `follow_total`, `follow_by_task`; the text before the first
  quote compared with each gold by `difflib` ratio). Under the other-item join the text is closer to the other item's gold than to
  the item's own on 397 of 480 items (own 74, tie 9) and equals the other item's gold on 160. Per task, closer to the other item:
  contains_word 33, del_word 40, ins_word 40, sub_word 39, swap_word 40, contains_char 32, spell 38, spell_inverse 39, del_char 33,
  ins_char 20, sub_char 24, swap_char 19 of 40. The F join follows its own item on 461 of 480, S_scaled on 439. On the Yes/No tasks
  (`decodes.jsonl`): on contains_char O, F and S_scaled answer "No" on all 40; the other-item join answers "Yes" on 12 of the 20
  items whose other item's gold is "Yes" and on 0 of the 20 whose other item's gold is "No". On contains_word it answers "Yes" on 20
  of 20 and 7 of 20.
- **Samples** (`decodes.jsonl`, which stores no probabilities). `published:del_word:009539`, last prompt line `Delete every instance
  of " they " in " And they lived happily ever after. ". Answer: "`, gold ` And lived happily ever after.` then ` "`: O alone wrote
  ` And they lived happily ever after` (wrong); joined ` And lived happily ever after. "` (right); S_scaled ` And they lived ever
  after. "` (wrong: it deleted "happily"); with F's writes from `del_word:009954` (delete " Tim " in " Tim and Kim are scared. ") it
  wrote ` Kim and are scared. "` (wrong: the other item's sentence). `published:contains_char:002972`, `Is there a " c " in "
  administration "? Answer: "`, gold `No`: O, the join and S_scaled wrote `No"` (right); with F's writes from
  `contains_char:002391` (" a " in " sales ", gold Yes) it wrote `Yes` (wrong: the other item's answer).
- **Readings (the coordinator's; one run, 40 items per task, items already decoded in `join_2`):**
  1. Under strict scoring the join holds: +0.229 over O alone on the 12 tasks and +0.455 on the word tasks. Strict scoring lowers O
     and the join by about two points each (0.246 to 0.227; 0.479 to 0.456).
  2. The audit's finding on the unmatched control is answered for the total size of the change. A no-skill donor scaled per layer
     to F's landed size, summed over all carried rows, does not give the gain: 0.190 against O's 0.227 by the strict rule (16 fixed,
     34 broken), and 0.227 against 0.227 when the text before the quote is compared. In F's own run it lands a median 1.26 of F's
     size, so in total it was not too small; at the deciding rows its size was not matched. Its spell_inverse 0.125 is a loss of
     format: on 17 items it writes the right word without the leading space (0.550 by text) [corrected 2026-11-11, AUDIT b §8.4].
     Per task it also reads 0.650 against 0.475 on contains_word (S_scaled − O +0.175, −0.025 to +0.375), where it answers "Yes" on
     30 of 40 items, as the F join does.
  3. The other-item control shows more than it was built for. With F's writes from another item, the host's text follows that other
     item on 397 of 480 items (by difflib ratio; 344 to 397 by three measures; O alone 42 by the same measure, 41 of them on the two
     Yes/No tasks) and is the other item's gold exactly on 160 [corrected 2026-11-11, AUDIT b §8.2]. On the two Yes/No tasks it gives
     the other item's answer on 32 and 33 of 40, against 20 and 21 for O alone; on contains_char it answers "Yes" on 12 of the 20
     items whose other item's gold is "Yes" and on none of the other 20 [corrected 2026-11-11, AUDIT b §8.2]. So once F's attention
     writes replace the host's at the matched rows, the joined text is the donor's content; the host does not answer from its own reading of its prompt. In this join the host supplies its token interface, MLPs,
     norm and unembedding; which word, which edit and which answer come from the donor. This fits `tails_2` (carrying F's attention
     outputs gives 0.81 of F's advantage). It also means this join, as built, is not yet the mission's object, a host that computes
     with what it is given: it is F's attention stream decoded by O.
  4. contains_char: joined 0.850 on 40 items against O 0.500, F 0.500 and S_scaled 0.500 (right on 15 of 20 "Yes" items and 19 of
     20 "No" items); the other-item join 0.200, because it gives the other item's opposite answer on 32 of 40. F's writes for an
     item carry that item's Yes/No answer, although F's own output is "No" on all 40 items. On the 19 words of 1 to 3 letters the
     join is right on 18 (O 9). On words of 4 or more letters it is uncertain. The join is ahead of O on 20 rare dev words (16 against
     8, loose rule) and on these 21 (16 against 11), and not on `pair_1`'s 20 fresh words (10 against 11; `results/pair_1/readouts.json`).
     `join_3`'s and `pair_1`'s rates do not differ beyond chance (Fisher p = 0.11) [corrected 2026-11-11, pair_1]
     [corrected 2026-11-11, AUDIT b §8.5]. These 40 items are a subsample of
     `join_2`'s 50, so this is `join_2`'s reading under strict scoring with two new controls, not a fresh replication.
  5. No model here does character edits under strict scoring: F reads 0.100, 0.250, 0.225, 0.000 on del_char, ins_char, sub_char,
     swap_char; the join 0.125, 0.100, 0.175, 0.025.
  6. What follows: `GRAFT.md` first steps, 16 (`join_4`): F's writes carried only at the context rows or only at the deciding rows,
     and at the deciding rows only at layers 12 to 15 or only at layers 0 to 11, on these 480 items with strict scoring.
- **Limits:** one run; 40 items per task, all already decoded in `join_2`. The other-item alignment maps the template rows to
  themselves and aligns the last line from its end; it carries 0.859 of O's rows against the F join's 0.966. The size match is made
  inside the scaled join's own forward, and on the norm summed over all carried rows per layer, not per row; against the F join's
  own run the scaled join lands a median 1.26 of F's size at the first step [corrected 2026-11-11, AUDIT b §8.1]. "Follows"
  compares the text before the first quote with the two golds by `difflib` ratio.
- **Added 2026-11-11, after this entry was written: two counts from the stored rows** (`out/decodes.jsonl` fields `condition`,
  `correct`, `generated`; strict flags; a text is `generated` before its first double quote, stripped).
  - (a) Items that both O alone and F alone get wrong: 230 of 480 (swap_char 40, del_char 36, sub_char 31, ins_char 30, swap_word 24,
    contains_char 20, del_word 16, sub_word 9, spell 8, spell_inverse 8, ins_word 7, contains_word 1). Right on them: the F join 34,
    the plain S join 1, S_scaled 3, the other-item join 0, O + P0 35. O + P0's 35 include all 20 contains_char items whose gold is
    "Yes"; O + P0 answers "Yes" on 39 of the 40 contains_char items. The F join's 34 include 15 contains_char "Yes" items (it answers
    "Yes" on 16 of 40); its other 19 are spread over eight tasks (swap_word 5, del_char 3, del_word 3, sub_char 3, sub_word 2, ins_word
    1, spell 1, swap_char 1). 9 of the 15 contains_char items are words of 1 to 3 letters; on 20 fresh words of 4 or more letters
    the join reads 10 of 20 (`pair_1`; `results/pair_1/readouts.json`) [corrected 2026-11-11, pair_1]. The rule selects nothing: every item, both strict flags. This is the item-level count that research
    pass 7 (`research_pass_2026-11-11a.md` §8, item 4) says a reviewer will ask for.
  - (b) The F join's text against F's own text. Where F is right (245 items) the join writes the same text on 182, and it is right on
    exactly those 182. Where F is wrong (235 items) the join writes F's same wrong text on 51 (21 of these are also O's text), O's
    text and not F's on 24, and neither on 160; it is right on 37 of the 235. So the join tracks F's right answers and is not a copy
    of F's errors.

## 2026-11-11, `join_4`: F's attention writes carried only at the deciding rows (the last prompt row and every generated row, 3% of the carried rows) give 0.93 of the join's gain over the 12 tasks and 0.99 on the word tasks; only at the context rows, 0.15; at the deciding rows the last four layers alone give 0.66 and 0.71

- **Run:** `results/bytegraft/join/join_4` (STATUS `exit=0`, written 05:50:32Z; `out/metrics.json`
  `steps.{models,items,known_answers,plan,progress,reproduction,results,summary}`, `out/decodes.jsonl` 3,840 rows), `bytegraft_join`
  at `425fde913` (branch `research/bytegraft-tails`; `out/args.json` `PG_GIT_SHA` `425fde9133eb`), instance `i-0b6db3fb6a1cfb3e9`,
  g6e.2xlarge, launched 05:19:54Z (EC2, read-only), first heartbeat 05:20:24Z. Reviewed before launch with no W finding
  (`review_2026-11-11_join4.md`, in the coordinator's session folder, not in the repository); its C1 and C2 are answered by the rule fixed in `GRAFT.md` first steps, 16, and by
  `results/join_4/subset_shares.{py,json}`. Items (`steps.items`): `join_3`'s 480, 40 per task, read from `join_3`'s `decodes.jsonl`
  and asserted equal to its `steps.items.ids`. Strict scoring (`results.scoring.rules.strict`), the old flag stored beside it. F is
  not decoded in this job: its rows are `join_3`'s (text and flag equal on all 480). No O + P0. Main decodes 1,336.9 s
  (`progress.seconds`), 0.142 s per joined step (`known_answers.seconds_per_joined_step`), GPU peak 18.6 GB (`progress.memory`).
- **Conditions.** A row is carried, as in every join, only where it matches both F's and S's parses; a row set restricts which of
  those rows take F's attention outputs, and the rest keep O's own. O alone (`O_plain`, `O`); `all` (every carried row, all 16
  layers); `context` (carried rows before the last prompt row); `deciding` (the last prompt row and every generated row);
  `deciding_late` (deciding rows, the heads of layers 12 to 15); `deciding_early` (deciding rows, layers 0 to 11); F alone.
- **Known answers passed** (`known_answers.gates`, nine): `join_1`'s 1 to 6 on these items (O's step path and the published rows
  reproduce O; O's own heads as the donor give O's tokens; the joined log-odds at `heads_1`'s position equal `heads_1`'s; O + P0's
  state root equals `pointer_1`'s; the empty head set gives O's tokens and all heads in F's order give the all-heads tokens; the kept,
  extended parses give the from-scratch tokens and `_decide`'s masks); 10, the earlier run's records reproduce (O alone and `all`
  give `join_3`'s strict text and both flags, item by item; `reproduction.differ` empty); 13, `deciding_late` and `deciding_early`
  applied together equal `deciding` exactly (24 items; `13_late_plus_early_differ` empty); 14, the empty row set gives O's tokens
  (`14_rows_empty_differ` empty). O's plain decode equals its step path on every item (`results.o_step_equals_plain`).
- **Whole items right, strict rule** (`results.accuracy.all.<condition>.<task>.mean`; 40 items per task, exact values; F from
  `join_3`'s rows):

| task | O alone | `all` | `context` | `deciding` | `deciding_late` | `deciding_early` | F alone |
|---|---|---|---|---|---|---|---|
| del_word | 0.025 | 0.575 | 0.125 | 0.575 | 0.425 | 0.200 | 0.600 |
| sub_word | 0.250 | 0.750 | 0.350 | 0.725 | 0.600 | 0.375 | 0.750 |
| ins_word | 0.125 | 0.700 | 0.150 | 0.700 | 0.550 | 0.375 | 0.775 |
| swap_word | 0.000 | 0.375 | 0.050 | 0.375 | 0.300 | 0.050 | 0.400 |
| contains_word | 0.475 | 0.750 | 0.550 | 0.750 | 0.625 | 0.800 | 0.975 |
| contains_char | 0.500 | 0.850 | 0.625 | 0.850 | 0.800 | 0.550 | 0.500 |
| spell | 0.625 | 0.500 | 0.600 | 0.500 | 0.475 | 0.550 | 0.775 |
| spell_inverse | 0.575 | 0.550 | 0.550 | 0.525 | 0.550 | 0.600 | 0.775 |
| del_char | 0.000 | 0.125 | 0.000 | 0.100 | 0.075 | 0.000 | 0.100 |
| ins_char | 0.150 | 0.100 | 0.100 | 0.100 | 0.100 | 0.150 | 0.250 |
| sub_char | 0.000 | 0.175 | 0.025 | 0.050 | 0.025 | 0.000 | 0.225 |
| swap_char | 0.000 | 0.025 | 0.000 | 0.025 | 0.025 | 0.000 | 0.000 |
| **mean, 12 tasks** | 0.227 (0.194 to 0.258) | 0.456 (0.419 to 0.494) | 0.260 (0.229 to 0.290) | 0.440 (0.404 to 0.477) | 0.379 (0.344 to 0.419) | 0.304 (0.271 to 0.337) | 0.510 (0.473 to 0.548) |
| **mean, five word tasks** | 0.175 (0.130 to 0.225) | 0.630 (0.565 to 0.690) | 0.245 (0.195 to 0.295) | 0.625 (0.560 to 0.685) | 0.500 (0.435 to 0.570) | 0.360 (0.310 to 0.415) | 0.700 (0.640 to 0.760) |

  `O_plain` equals `O` on every task. By the old rule (`summary.means_old_rule`), 12 tasks: O 0.246, `all` 0.479, `context` 0.2875,
  `deciding` 0.469, `deciding_late` 0.406, `deciding_early` 0.321, F 0.531; the word-task means equal the strict ones.
  `subset_shares.py` recomputes every strict mean from the stored rows and asserts it equal to `metrics.json`.

  Shares of the gain, share(x) = (x − O) / (`all` − O), strict rule. Point values from the means; they are equal in
  `summary.strict_readings.<group>.shares` and in `results/join_4/subset_shares.json` `all_items.<group>.shares`. The intervals come
  from two separate bootstraps (2,000 draws within task) and differ in the second decimal; both are given.

| condition | 12 tasks | interval, `strict_readings` | interval, `subset_shares.json` | word tasks | interval, `strict_readings` | interval, `subset_shares.json` |
|---|---|---|---|---|---|---|
| `context` | 0.15 | −0.02 to 0.28 | −0.01 to 0.28 | 0.15 | 0.01 to 0.27 | 0.01 to 0.28 |
| `deciding` | 0.93 | 0.88 to 0.97 | 0.88 to 0.97 | 0.99 | 0.97 to 1.00 | 0.96 to 1.00 |
| `deciding_late` | 0.66 | 0.54 to 0.78 | 0.54 to 0.77 | 0.71 | 0.60 to 0.82 | 0.60 to 0.81 |
| `deciding_early` | 0.34 | 0.23 to 0.45 | 0.22 to 0.46 | 0.41 | 0.30 to 0.51 | 0.29 to 0.52 |

  The gain itself (`strict_readings.<group>.gain`): +0.229 (0.190 to 0.269) over the 12 tasks, +0.455 (0.380 to 0.525) on the word
  tasks. Share of `context` plus share of `deciding` (`localize.<group>.share_sum_context_deciding`): 1.07 and 1.14.

  Paired differences, strict rule (`results.scoring.strict.localize.<group>.differences.<condition>.{minus_O,minus_all}.mean`):

| difference | 12 tasks | five word tasks |
|---|---|---|
| `context` − O alone | +0.033 (−0.004 to +0.069) | +0.070 (+0.005 to +0.130) |
| `deciding` − O alone | +0.212 (+0.173 to +0.250) | +0.450 (+0.375 to +0.520) |
| `deciding_late` − O alone | +0.152 (+0.113 to +0.194) | +0.325 (+0.245 to +0.400) |
| `deciding_early` − O alone | +0.077 (+0.048 to +0.106) | +0.185 (+0.125 to +0.245) |
| `context` − `all` | −0.196 (−0.235 to −0.158) | −0.385 (−0.455 to −0.315) |
| `deciding` − `all` | −0.017 (−0.027 to −0.006) | −0.005 (−0.015 to 0.000) |
| `deciding_late` − `all` | −0.077 (−0.106 to −0.050) | −0.130 (−0.185 to −0.075) |
| `deciding_early` − `all` | −0.152 (−0.188 to −0.117) | −0.270 (−0.330 to −0.210) |

  Items fixed and broken against O alone (`results.paired.O`): `all` 127 and 17; `context` 48 and 32; `deciding` 119 and 17;
  `deciding_late` 97 and 24; `deciding_early` 51 and 14. Items whose tokens differ from O alone (`summary.tokens_differ_from_O`):
  `all` 344, `context` 313, `deciding` 325, `deciding_late` 305, `deciding_early` 249. Items whose text equals `all`'s
  (`results.scoring.equals_all`, equal to `subset_shares.json` `text_equals_all`): `deciding` 386, `deciding_late` 294,
  `deciding_early` 200, `context` 174 of 480.
- **The two checks fixed before the launch** (`GRAFT.md` first steps, 16; `results/join_4/subset_shares.json`). (1) At the first
  step, where every condition reads the same prompt, the carried-row share of `context` plus that of `deciding` equals `all`'s on
  every item (`first_step_partition_worst_gap` 1.0e-16), so the readings are made. (2) The last prompt row is carried at the first
  step on all 480 items (`items_last_prompt_row_carried_at_first_step`; 40 in every task, `by_task_last_row_carried`), so the reading
  on the items whose last prompt row is carried is the reading on all items, and the case of review finding C1 does not arise. Mean
  share of rows carried over all steps (`results.carried_share_mean`): `all` 0.966, `context` 0.937, `deciding` 0.032,
  `deciding_late` 0.031, `deciding_early` 0.031. After the first step the newest row is carried less often on the character tasks:
  under `all` on 0.39 to 0.45 of steps for del_char, ins_char, sub_char and swap_char, 0.80 for spell_inverse, 0.96 to 1.00 for the
  other seven tasks (`summary.accuracy_and_newest_token_carried_by_task`, second number; over all tasks
  `results.last_row_carried_share` 0.853).
- **Printed readings (frozen, strict rule;** `summary.strict_readings`**):** for both means "the deciding rows suffice: the donor's
  writes at the rows that write the answer carry it"; for the 12 tasks "the deciding rows need both layer ranges"; for the word
  tasks "the last four layers suffice". The rule reads the shares on all items and on the items whose last prompt row is carried at
  the first step; these are the same 480 items, so the two readings agree. `summary.readings` and `results.readings` are null in
  this run.
- **contains_char** (`decodes.jsonl`; the gold is "Yes" on 20 items, the 20 on which O alone, which answers "No" on all 40, is
  wrong). `deciding` 0.850: "Yes" on 16 of 40, right on 15 of the 20 "Yes" items and 19 of the 20 "No" items; `all` the same counts.
  `deciding_late` 0.800: "Yes" on 18; 15 and 17. `context` 0.625: "Yes" on 23; 14 and 11. `deciding_early` 0.550: "Yes" on 2; 2 and
  20. O and F (`join_3`'s rows) answer "No" on all 40.
- **Samples** (`decodes.jsonl`, which stores no probabilities; prompts from `bank/smoke_7/season_1/published.jsonl`).
  `published:del_word:009539`, last prompt line `Delete every instance of " they " in " And they lived happily ever after. ". Answer:
  "`, gold ` And lived happily ever after.`: `all`, `deciding` and `deciding_late` wrote ` And lived happily ever after. "` (right);
  O alone, `context` and `deciding_early` wrote ` And they lived happily ever after` (wrong: the sentence copied).
  `published:contains_char:002391`, `Is there a " a " in " sales "? Answer: "`, gold `Yes`: `all`, `context`, `deciding` and
  `deciding_late` wrote `Yes"` (right); O alone, F alone and `deciding_early` wrote `No"` (wrong).
  `published:contains_char:002972` (" c " in " administration ", gold `No`): every condition wrote `No"` except `context`, which
  wrote `Yes` (wrong).
- **Readings (the coordinator's; one run, 40 items per task, the items of `join_2` and `join_3`):**
  1. The fork of step 16 is decided. The context rows alone give 0.15 of the gain; the deciding rows alone give 0.93 (12 tasks) and
     0.99 (word tasks). The host does not compute the answer from the donor's writes on the prompt. F's attention outputs at about
     3% of the carried rows, the rows that write the answer, carry the join.
  2. The frozen 2/3 line does not settle the layer question. The last four layers alone give 0.66 on the 12 tasks (just under the
     line: "need both layer ranges") and 0.71 on the word tasks (over it: "the last four layers suffice"); both intervals cross the
     line. Layers 0 to 11 alone give 0.34 and 0.41. About two thirds of the gain can be carried by the last four layers alone.
  3. contains_char: 0.850 with the deciding rows alone, 0.800 with their last four layers alone, 0.550 with layers 0 to 11 (which
     answer "Yes" on 2 of 40, close to the constant "No" rate), 0.625 with the context rows; O and F 0.500 each. For the first answer
     token the deciding rows are the last prompt row alone, so F's late attention writes at that row carry the item's answer,
     although F's own output is "No" on all 40 items. These are `join_3`'s 40 items, 19 of them words of 1 to 3 letters (`all` right
     on 18, O on 9). On words of 4 or more letters it is uncertain. The all-heads join is ahead of O on 20 rare dev words (16 against
     8, loose rule) and on `join_3`'s 21 (16 against 11), and not on `pair_1`'s 20 fresh words (10 against 11;
     `results/pair_1/readouts.json`). `join_3`'s and `pair_1`'s rates do not differ beyond chance (Fisher p = 0.11)
     [corrected 2026-11-11, pair_1] [corrected 2026-11-11, AUDIT b §8.5].
  4. With `join_3`'s other-item control this gives one picture: the join is F's attention stream at the answer rows, mostly its late
     layers, turned into tokens by O. Step 16's rule sends the wholesale join at 1B no further when the deciding rows suffice and the
     last four layers suffice; that printed for the word tasks, while the 12-task mean printed "need both layer ranges", the branch
     whose next question is what O's MLPs add. The coordinator does not build on the wholesale join at 1B: the next run must be one
     in which the host has something to contribute.
  5. What follows: `GRAFT.md` first steps, 17 (`pair_1`).
- **Limits:** one run; 40 items per task, the same items as `join_2` and `join_3`; the layer split was read at one boundary (layer
  12), chosen before the run. F's column is `join_3`'s rows, not a new decode. After the first step the newest row is carried on
  0.39 to 0.45 of steps on the four character tasks, so there the deciding rows carry less than on the word tasks. The share
  intervals in `metrics.json` and in `subset_shares.json` come from separate bootstraps.

## 2026-11-11, `pair_1`: on 400 Jeopardy questions in free generation the token model leads the byte model (0.4575 against 0.3825); the all-heads join is not above both parents (two-set mean 0.389 against F's 0.460) and sits between them on the questions, where its answer is mostly the host's; on 20 fresh contains_char items, all words of 4 or more letters, the join reads 0.50, which corrects `join_2` to `join_4`

- **Items job:** `results/bytegraft/bank/jeopardy_1` (STATUS `exit=0`; `out/metrics.json` `steps.items_only`,
  `out/items_report.json`), `bytegraft_join --items-only` at `145efcd7b` (`out/args.json` `PG_GIT_SHA` `145efcd7b5ac`), CPU instance
  `i-0674d92fc996a39d8`, m7i.large, launched 06:31:43Z (EC2, read-only), first heartbeat 06:32:18Z, STATUS 06:36:55Z. Source
  `soldni/jeopardy` at revision `aebec90f5249`, config `mosaicml_gauntlet` (`source`): 2,116 rows (`rows`); 82 dropped for a double
  quote in the answer and 1 for an answer over 40 bytes (`dropped`); 2,033 usable; 400 items in seeded order, the shots drawn from
  the other 1,633 rows (`shot_pool`); five categories (science 100, literature 83, American history 78, word origins 70, world
  history 69; the items' `stratum`). Gold median 9 bytes and 3 of O's tokens (`gold_bytes`, `gold_tokens_O`). Two prompt variants
  with identical items and order, `jeopardy_items_5shot.jsonl` and `jeopardy_items_3shot.jsonl` (the 3-shot prompt is the first
  three shots of the 5-shot one); O's rows per prompt, median 207 with 5 shots and 137 with 3 (`variants.<v>.prompt_rows_O`). The
  coordinator read both files in full offline, and this entry's author recounted from the files: no prompt repeats a shot's answer
  and no shot shares the item's normalized answer; the gold stands inside its own question on 2 items (`jeopardy:02027` "500",
  `jeopardy:01712` "iron"); 22 prompts hold non-ASCII characters; 388 distinct normalized golds.
- **Main run:** `results/bytegraft/pair/pair_1` (STATUS `exit=0`; `out/metrics.json`
  `steps.{models,items,known_answers,plan,progress,results,summary}`, `out/decodes.jsonl` 3,200 rows; question rows carry `answer`,
  `strict`, `normalized`, `closed`), `bytegraft_join` at `9737895c4` (branch `research/bytegraft-tails`; `out/args.json`
  `PG_GIT_SHA` `9737895c490e`), instance `i-01937378bae492899`, g6e.2xlarge, launched 06:52:55Z (EC2, read-only), first heartbeat
  06:53:40Z, STATUS 07:23:32Z. Reviewed before launch (`review_2026-11-11_pair1.md` on the tails branch): W1 (both G2 sentences can
  hold by their rules and the code printed one) and W2 (an answer with no closing quote could be scored right) fixed before launch,
  with C1 (the time stop now scales a question step by the prompt's rows); C2 open (the closed-row share is recorded, not gated;
  known answers 15 and 16 have no registered failing input). Items (`steps.items`): 240 fresh CUTE items, 20 per task in
  `published_sample`'s seeded order under the dev rule, none of `join_2`'s 600 (`earlier_items`); the 400 questions of the 5-shot
  file. Main decodes 1,293.2 s (`progress.seconds`); 0.172 s per joined step on the known-answer items
  (`known_answers.seconds_per_joined_step`); the plan's estimate 32.1 minutes (`plan.minutes_at_measured_joined_step`, question step
  scale 2.80); GPU peak 17.95 GB (`progress.memory`).
- **Conditions** on both sets: O alone (`O_plain`, `O`); F alone; `all`, O joined to F with all 256 heads at the rows that match both
  F's and S's parses; `S`, O joined to the no-skill donor S in the same way. Carried rows on the CUTE side
  (`results.carried_share_mean`): 0.934 for both joins.
- **Scoring.** CUTE: strict, as `join_3`. Questions (`results.pair.scoring.questions`): every condition decodes to its first closing
  double quote or 48 bytes; the headline is normalized exact match (SQuAD's rule: lower case; punctuation, the articles a, an, the and
  extra spaces removed, on both sides) of the text before the quote; strict exact match beside it; an answer with no closing quote is
  wrong under both. The published Jeopardy numbers, 76.4 against 69.6 (Bolmo v2 Table 2; `results.pair.published_rank_choice`), are
  rank choice by likelihood on `allenai/jeopardy-gen2mc`, a different measure; they are not compared with these.
- **Known answers passed** (`known_answers.gates`, nine): 1, the step path and the published rows reproduce O; 2, O's own heads as
  the donor give O's tokens; 3, the joined log-odds at `heads_1`'s position equal `heads_1`'s (48 items, largest gap 0.0,
  `3_summary`); 4, O + P0's state root equals `pointer_1`'s; 5, the empty set gives O's tokens and all heads in F's order give the
  all-heads tokens; 6, the kept, extended parses give the from-scratch tokens and `_decide`'s masks; 7, F's decodes equal its stored
  published rows (24 items, `7_f_stored`); 15, on the questions O's own heads as the donor give O's tokens (24 items); 16, on the
  questions the empty head set gives O's tokens (24 items). O's plain decode equals its step path on CUTE
  (`results.o_step_equals_plain`) and gives the same normalized answer on all 400 questions (`results/pair_1/readouts.json`).
- **Questions** (`results.pair.questions`, normalized exact match; strict from `results.pair.questions_strict`; 400 items):

| | O alone | F alone | joined to F | joined to S (no skill) |
|---|---|---|---|---|
| normalized exact match | 0.4575 (0.4075 to 0.505) | 0.3825 (0.335 to 0.428) | 0.4275 (0.3775 to 0.4775) | 0.400 (0.350 to 0.4475) |
| strict exact match | 0.315 (0.27 to 0.36) | 0.255 (0.2125 to 0.2975) | 0.2825 (0.24 to 0.3275) | 0.2675 (0.225 to 0.3125) |
| fixed / broken against O alone, normalized (strict) | | 28 / 58 (27 / 51) | 26 / 38 (20 / 33) | 17 / 40 (13 / 32) |

| difference (`differences.<name>.mean`) | normalized | strict |
|---|---|---|
| O − F | +0.075 (0.0325 to 0.12) | +0.060 (0.015 to 0.1025) |
| joined − F | +0.045 (−0.0025 to 0.09) | +0.0275 (−0.015 to 0.0675) |
| joined − O | −0.030 (−0.07 to 0.01) | −0.0325 (−0.07 to 0.0) |
| S − O | −0.0575 (−0.0925 to −0.0225) | −0.0475 (−0.08 to −0.0175) |
| S − F | +0.0175 (−0.03 to 0.063) | +0.0125 (−0.033 to 0.0575) |

  Closed answers (`results.pair.closed_share`): 1.0 in every condition but F, 0.9975 (one F decode reached 48 bytes with no quote);
  the closing-quote rule changed 0 flags in every condition (`unclosed_flag_changed`). The last prompt row is closed in both parses
  on every question prompt and every CUTE prompt (`last_prompt_row_closed` 1.0 and 1.0), so the join writes at the first answer
  token on every item. Items whose tokens differ from O alone (`tokens_differ_from_O.questions`): F join 397, S join 158; this
  count includes the closing token, since the F join closes with the token `"\n\n` on 399 items where O closes with `"` on 396; of
  the 207 items whose answer text equals O's exactly, 204 differ in tokens (`readouts.json` `text_after_first_quote`,
  `of_these_tokens_differ`).
- **CUTE, strict, fresh items** (`results.accuracy.all.<condition>.<task>.mean`; 20 items per task):

| task | O alone | joined to F | joined to S (no skill) | F alone |
|---|---|---|---|---|
| del_word | 0.05 | 0.60 | 0.05 | 0.75 |
| sub_word | 0.20 | 0.60 | 0.15 | 0.90 |
| ins_word | 0.10 | 0.60 | 0.10 | 0.75 |
| swap_word | 0.00 | 0.40 | 0.00 | 0.55 |
| contains_word | 0.55 | 0.60 | 0.60 | 1.00 |
| contains_char | 0.55 | 0.50 | 0.60 | 0.50 |
| spell | 0.35 | 0.35 | 0.35 | 0.70 |
| spell_inverse | 0.40 | 0.40 | 0.25 | 0.80 |
| del_char | 0.00 | 0.00 | 0.00 | 0.20 |
| ins_char | 0.00 | 0.05 | 0.00 | 0.10 |
| sub_char | 0.00 | 0.10 | 0.00 | 0.15 |
| swap_char | 0.00 | 0.00 | 0.00 | 0.05 |
| **mean, 12 tasks** | 0.183 (0.146 to 0.225) | 0.350 (0.296 to 0.400) | 0.175 (0.1375 to 0.217) | 0.5375 (0.492 to 0.583) |
| **mean, five word tasks** | 0.18 (0.12 to 0.24) | 0.56 (0.46 to 0.65) | 0.18 (0.12 to 0.24) | 0.79 (0.72 to 0.86) |

  `O_plain` equals `O` on every task. Joined − O +0.167 (0.104 to 0.225) over the 12 tasks and +0.38 (0.28 to 0.49) on the word
  tasks (`results.differences.{all,word}.all_minus_O.mean`); joined − F −0.1875 (−0.25 to −0.125); S − O −0.008 (−0.029 to 0.013)
  (`results.pair.cute.differences.<name>.mean`). Fixed and broken against O alone (`results.pair.cute.fixed_broken_vs_O`): join 57
  and 17; S 3 and 5; F 87 and 2. By the old rule (`summary.means_old_rule.all`): O 0.1875, joined 0.358, S 0.179, F 0.55.
  `join_1`'s per-task rule (`results.readings.all`) prints "the joined token model does the task" for del_word, sub_word, ins_word,
  swap_word and both means, and "no" for the other eight tasks, contains_char among them.
- **Two-set mean** (`results.pair.two_set_mean`, the mean of the CUTE 12-task mean and the questions' normalized exact match): O
  0.320, joined 0.389, S 0.2875, F 0.460; the better parent per set (F on CUTE, O on the questions) 0.4975
  (`better_parent_two_set_mean`).
- **Printed readings (frozen;** `results.pair.readings`**):** G1 "the token model leads on the questions in this format". For the
  join only "the byte model's skill carries on fresh items (control moved)" (G3, marked by G4). Neither G2 sentence printed: joined −
  F reaches −0.0025, so "the join keeps the host's lead" does not hold (nor does its second condition: joined − O's lower end is
  −0.07, below −0.04) [corrected 2026-11-11, AUDIT b §8.8], and joined − O reaches 0.01, so "the join gives the host's
  lead away" does not hold. `control_within` false: S − O is −0.0575 on the questions, outside ±0.04, and −0.008 on CUTE.
- **Two readouts from the stored rows** (`results/pair_1/readouts.{py,json}`; no model run; every recomputed question flag and
  pair_1's accuracies asserted equal to the stored ones).
  - (a) Questions, normalized answers (the stored `answer` under SQuAD's rule; `a_questions_normalized_answers`). The join's answer
    equals both parents' on 141 items, O's only on 82, F's only on 33, neither on 144. On the 218 items where O and F answer
    differently it equals O's on 82, F's on 33, neither on 103. The no-skill join's answer equals O's on 256 of 400 (the F join's on
    223). Right and wrong, O and F (`right_wrong_patterns_O_F`): both right 125 (the join right on 106), O only 58 (39), F only 28
    (11), both wrong 189 (15; the S join 10).
  - (b) contains_char by word length (`b_contains_char_by_word_length`; the word is `word_or_sentence` in the item file,
    stripped). `pair_1`'s 20 fresh items are all words of 4 or more letters: the join is right on 10 of 20 (it answers "Yes" on 14:
    7 right, 7 wrong), O on 11, F on 10 (F answers "No" on all 20, O on 19). In `join_3`'s 40 items: 19 words of 1 to 3 letters
    (join right on 18, O 9, F 9) and 21 of 4 or more (join 16, O 11, F 11). Pooled over words of 4 or more letters in the two:
    join 26 of 41, O 22, F 21. Why the samples differ: the published contains_char items hold 112 words of 1 to 3 letters in 1,000
    (`steps.items.cute_counts.contains_char.word_lengths.published`); `join_2` left out the words of the match connection's items,
    and the 179 items that each character task kept are about half short words (`join_2`, `summary.character_tasks`). Found while
    checking this: `join_1`'s 20 dev items are all words of 4 to 9 letters, rarer than the published words (for example "nomadism",
    "genista"), and there the join was right on 16 of 20 against O's 8 (scored on the first len(gold) bytes, not strict;
    `join_1_dev_first_len_gold_bytes`). Pooled over the three samples' words of 4 or more letters: join 42 of 61, O 30.
- **Samples** (`decodes.jsonl`, which stores no probabilities; prompts from `bank/jeopardy_1/out/jeopardy_items_5shot.jsonl` and
  `bank/smoke_7/season_1/published.jsonl`; the question's last block is shown).
  `jeopardy:01780`, `Category: LITERATURE\nQuestion: English poet who wrote Endymion,<br />Hyperion, and its unfinished revision,
  The Fall of Hyperion\nAnswer: "`, gold `John Keats`: O `John Keats"` (right); the join `John Keats"` then `\n\n` (right); S
  `william shakespeare"` (wrong); F `John Milton"` (wrong). The join kept the host's answer where F's was wrong.
  `jeopardy:01274`, `Category: LITERATURE\nQuestion: Chapters in this James Bond novel include Gem Quality & Hot Ice\nAnswer: "`,
  gold `Diamonds Are Forever`: O and S `Diamonds Are Forever"` (right); F and the join `Casino Royale"` (wrong). The join took the
  donor's answer.
  `jeopardy:00343`, `Category: SCIENCE\nQuestion: Next in the sequence: pentagon, hexagon, heptagon...\nAnswer: "`, gold `octogon`
  (so spelled in the dataset): the join `Octagon"`, scored wrong; O, S and F wrote heptagon. Exact match counts this answer wrong.
  `published:contains_char:002923`, `Is there a " t " in " environmental "? Answer: "`, gold `Yes`: the join `Yes"` (right); O, S
  and F `No"` (wrong). `published:contains_char:002907` (" p " in " brand ", gold `No`): the join `Yes` (wrong); O, S and F `No"`
  (right).
- **Readings (the coordinator's; one run):**
  1. The token model's lead on the questions exists in free generation: O − F +0.075 (0.0325 to 0.12). The pair has a gap in each
     direction (on CUTE F − O +0.354), so "above both parents" can be tested on it.
  2. The all-heads join is not above both parents: two-set mean 0.389 against F's 0.460 and 0.4975 for the better parent per set.
     In the token model's shell the join reaches 0.35 on CUTE against F's 0.54 (the character tasks do not come across), and it
     reads 3 points below O on the questions.
  3. The join does not give the host's lead away, as the coordinator expected it would. It sits between the parents on the
     questions (0.4275; O 0.4575, F 0.3825), and neither frozen G2 sentence holds. The no-skill donor lowers the host by 5.8
     points (interval −0.0925 to −0.0225), so the control moved: part of the join's cost on the questions is the byte model's
     reading of the prompt entering through the attention outputs, whatever the donor's skill. F's join costs less than S's
     (−0.030 against −0.0575).
  4. On the questions the joined answer is mostly the host's. Where the parents differ it equals O's answer on 82 items and F's on
     33 (neither on 103), with every attention output at matched rows replaced by F's. The no-skill join, which never saw F, equals
     F's on 18 of these 218. On the 132 items both parents miss with different answers it takes O's on 33 and F's on 15, so the
     preference for the host is not only a preference for the right answer. On CUTE, by the same measure, the F join takes F's text:
     123 against 38 in `join_3`, 58 against 20 here [corrected 2026-11-11, AUDIT b §8.6]. So in this join the editing procedure
     travels with the donor's attention writes, and the answer to a factual question stays with the host's shell (its embeddings,
     MLPs and unembedding). This is the first sign of a host contribution. (A sentence that set this beside a published picture of
     factual recall is dropped: no paper was read for it [corrected 2026-11-11, AUDIT b §8.6].)
  5. Correction to `join_2`, `join_3` and `join_4` on contains_char. On 20 fresh items, all words of 4 or more letters, the join
     reads 10 of 20. The earlier reads (0.78 to 0.85) came from a sample in which about half the words had 1 to 3 letters. On those
     the join is right on 18 of 19 (`join_3`); on longer words it is right on 16 of 21 in `join_3` and 10 of 20 here (26 of 41 pooled). The
     audit had flagged the short words (`AUDIT_2026-11-11.md` §8.16). For the sentence "F's late attention writes carry the item's
     answer although F's own output says No": on words of 1 to 3 letters the join is right on 18 of 19, O on 9. On words of 4 or
     more letters it is uncertain. The join is ahead of O on 20 rare dev words (16 against 8, loose rule) and on `join_3`'s 21 (16
     against 11), and not on `pair_1`'s 20 fresh words (10 against 11). `join_3`'s and `pair_1`'s rates do not differ beyond chance
     (Fisher p = 0.11) [corrected 2026-11-11, AUDIT b §8.5].
     One earlier sample does not fit this: `join_1`'s 20 dev words, all of 4 to 9 letters, gave 16 of 20 against O's 8 (loose rule,
     rarer words). So on words of 4 or more letters two earlier samples show a gain and the one fresh sample shows none; the effect
     is not quoted until read on more fresh words. The sentences that state it are corrected in place (tag
     `[corrected 2026-11-11, pair_1]`).
  6. What follows: `GRAFT.md` first steps, 18 (`q_token_rows`).
- **Limits:** one run; 20 CUTE items per task; the questions are 400 items of one dataset in five categories; question scoring is
  exact match after normalization, a lower bound on right answers (`jeopardy:00343`); the control moved (S − O −0.0575 on the
  questions). O's lead comes from literature (44 against 23 of 83) and word origins (27 against 16 of 70); F leads on American
  history. Exact match after normalization misses 29 to 37 right answers per condition (the audit's rulings: O 0.545, F 0.455,
  joined 0.520 in substance); no difference moves by more than 0.02 [corrected 2026-11-11, AUDIT b §8.7].
- **Added 2026-11-11, after this entry was written: contains_char by kind of word, the all-heads join against O alone**
  (recomputed from the stored rows: `out/decodes.jsonl` of `join_1`, `join_3` and `pair_1`, conditions `all` and `O`; the word,
  `stratum` and `word_rank` from `bank/smoke_7/season_1/{published,dev}.jsonl`; equal to `results/pair_1/readouts.json`
  `b_contains_char_by_word_length`).
  - Words of 1 to 3 letters (published; `join_3`; all 19 have 3 letters; strict): joined 18 of 19, O 9 of 19.
  - Rare words of 4 or more letters (`join_1`'s 20 dev items, stratum "fresh", `word_rank` 151,943 to 310,036, median 233,174;
    for example "nomadism", "genista", "forktail"): joined 16 of 20, O 8 of 20. Scored on the first len(gold) bytes: these decodes
    stop there when right, so the strict rule cannot be applied.
  - Published words of 4 or more letters (`join_3` 21 and `pair_1` 20; strict; the published items store no `word_rank`; for
    example "information", "brand", "committee"): joined 26 of 41, O 22 of 41.
  - The coordinator's reading, untested: a rare word is split into several rows, so its letters lie across rows; a common word
    sits in one row, where `letters_1` found the middle letters unreadable.

## 2026-11-11, bench question `q_token_rows` (`bench_3`): the token model's residual rows written into F at its prompt rows after 4 of 16 layers leave F's question score where it was (300 test questions: 0.390 against F alone's 0.400; another question's rows 0.040) and lower CUTE from 0.5375 to 0.333; printed: "CUTE falls"

- **Run:** `bench/q_token_rows.py` at `237da289f` (its docstring holds the three lines of `GRAFT.md` first steps, 18, the row rule,
  the known answers and the frozen readings); results `results/bench_q3/q_token_rows.json` and `results/bench_q3/README.md` at
  `6ff0a4706` (a copy at `<session>/q3/q_token_rows.json`). Session `s3://pg-lineage-769063704696/results/bytegraft/bench/bench_3`,
  server `bytegraft_bench` at `c55069b3b57f` (`requests[].commit`; `out/args.json` `PG_GIT_SHA`), start-up known answers a to g
  passed (README). Instance `i-08036415cf07cb6e9`, g6e.2xlarge, launched 07:52:56Z (EC2 `LaunchTime`, read-only at 08:44Z), first
  heartbeat 07:53:36Z; 20 requests, 1,260.1 server seconds (`server_seconds`); stopped by `in/stop.json` (08:26:05Z), STATUS
  `exit=0` at 08:26:13Z; EC2 state `terminated` at 08:44Z. The README gives 08:32:29Z as the end, about 40 instance-minutes from
  launch; the compute tally counts 0.54 h, first heartbeat to STATUS. Seconds per full F decode (`seconds_per_full_F_decode`):
  0.48 to 0.54 on the questions (48 bytes; 0.29 at point 7, where 74 of 100 decodes ended early on the end-of-text class), 0.25 on
  CUTE.
- **What ran.** Host F (`allenai/Bolmo-1B`), donor O (`allenai/OLMo-2-0425-1B`). O's residual-stream rows were captured on the
  prompt and written in place of F's prompt rows at one point, wherever a host row and a donor row cover the same bytes (no map;
  BOS left out); F then generated with those rows in its cache. Rows written (`row_map.summary`): on the questions 0.950 of F's
  prompt rows on average (lowest item 0.878; 0.918 of O's rows), on CUTE 0.951 (lowest item 0.872); F's last prompt row ends at the
  last prompt byte and is matched on every item (`boundary_at_end` and `last_matched` 1.0 on both sets). Items: `pair_1`'s 400
  questions (5-shot), split by seed 20261110 into 100 fit and 300 test (`split`), and its 240 CUTE items. Question scoring as in
  `pair_1` (48 bytes, normalized exact match of the text before the first quote); CUTE strict. Points (`point_meaning`) on the fit
  half (`fit.table`; F alone 0.33 and O alone 0.45, `fit.F_alone`, `fit.O_alone`): `input`, the stream entering body layer 0, 0.34;
  `3`, body layer 3's output, after 4 of 16 layers, where Bolmo's stage 1 trained the encoder to agree with O ("The principle" in
  `GRAFT.md`), 0.36; `7`, body layer 7's output, after 8 of 16 layers, 0.34. Point `3` was chosen (`fit.chosen`; the highest fit
  accuracy, ties to the earliest) and read on the 300 test questions with two controls, O's rows from another test question (a
  fixed derangement, `derangement`; rows matched by O's row index from the start) and S's rows from the same question, and on all
  240 CUTE items. O alone on the test questions and on CUTE is `pair_1`'s stored condition `O`.
- **One change made by the building agent** (docstring, "Rows"): writing the prompt rows can remove F's patch boundary at the last
  prompt byte, so each edited decode whose last row is matched first runs a one-byte decode with the same prefill writes, and the
  last row is written only if that boundary holds. It held on every item under O's rows and under S's rows. Under the derangement
  the last row had a donor row on 149 of 300 items and the boundary moved on 3 (`jeopardy:00497`, `jeopardy:01106`,
  `jeopardy:01685`), so the last row was written on 146 (`test.test_D.<id>.boundary_at_end`, `last_written`).
- **Known answers passed** (`known`): (a) F alone through the bench equals `pair_1`'s stored F records on all 640 items (400
  questions: answer text, closed and normalized flags; 240 CUTE: text and strict flag; `known.a.differ` empty), reading 0.3825 and
  0.5375; (b) F's own rows captured and written back at the same rows at `input`, `3` and `7` together change 0 of 48 texts (20,853
  row writes; `known.b.changed` empty); (c) every written row has the same byte span in the donor's rows and in the parse of the
  host decode that wrote it (asserted on every decode).
- **Results** (`readings`; paired bootstrap over items, 2,000 draws, 95% percentile interval; the per-item flags under `F_alone` and
  `test.*` recompute every mean and count below):

| condition | 300 test questions, normalized exact match | 240 CUTE items, strict |
|---|---|---|
| F alone | 0.400 (0.347 to 0.453) | 0.5375 (0.475 to 0.600) |
| F with O's rows at point 3 | 0.390 (0.337 to 0.443) | 0.333 (0.275 to 0.396) |
| F with O's rows from another question | 0.040 (0.020 to 0.063) | not run |
| F with S's rows at point 3 | 0.360 (0.310 to 0.413) | not run |
| O alone (`pair_1`'s stored rows) | 0.460 (0.403 to 0.517) | 0.183 (0.137 to 0.238) |

  Paired differences against F alone: R1, questions, −0.010 (−0.043 to 0.023), 12 fixed and 15 broken (`samples.fixed_count`,
  `broke_count`); O alone − F alone on the test questions +0.060 (`O_minus_F_on_test`). R2, CUTE, −0.204 (−0.258 to −0.150), 3
  gained and 52 lost. R3, two-set mean, −0.107 (−0.140 to −0.075). Controls (`controls_minus_F`): the other question's rows −0.360
  (−0.413 to −0.307); S's rows −0.040 (−0.083 to 0.003). Two-set means (`two_set_mean`; test questions and CUTE): F 0.469, F with
  O's rows 0.362, O 0.322.

  CUTE by task, right of 20, F alone → F with O's rows (from the per-item flags `F_alone.<id>.right`, `test.cute_FO.<id>.right`;
  equal to the README): ins_word 15 → 3, swap_word 11 → 1, del_word 15 → 6, sub_word 18 → 10, contains_word 20 → 17, spell
  14 → 12, spell_inverse 16 → 18, contains_char 10 → 11, del_char 4 → 1, sub_char 3 → 0, ins_char 2 → 0, swap_char 1 → 1.
- **Printed readings (frozen;** `readings.sentences`**):** "CUTE falls" (R2's interval lies below 0). Not printed: "above the
  donor: read the samples" (R1 above O − F + 0.05), "F reads the questions better through the token model's rows" (R1's interval
  above 0), "CUTE is kept" (R2's lower end above −0.05), "above both parents on the two-set mean" (R3's interval above 0).
- **Samples** (`samples`, full prompts there; the question rows store no probabilities; the CUTE rows store `gold_prob`, the
  probability of each gold byte). Fixed: `jeopardy:00833`, `Question: From the Latin for about a day, these body rhythms govern
  cycles of wakefulness & sleep\nAnswer: "`, gold `circadian rhythms`: F alone `circadian"` (wrong); F with O's rows, F with S's
  rows and O alone `circadian rhythms"` (right); with the rows of `jeopardy:01474` F wrote `Answer: "Emily"` (wrong). Broken:
  `jeopardy:01301`, `Question: In the 1770s this British sea captain circled Antarctica but ice packs kept him from sighting
  land\nAnswer: "`, gold `James Cook`: F alone and O alone `James Cook"` (right); F with O's rows and F with S's rows `Captain
  Cook"` (wrong). CUTE, lost: `published:ins_word:007070`, `Add " problems " after every " His " in " His dad laughed. ". Answer:
  "`, gold ` His problems dad laughed.`: F alone wrote it (right); F with O's rows ` His dad problems laughed. "` (wrong; the gold
  byte `p` after ` His ` had probability 0.093). CUTE, kept: `published:ins_word:007200`, `Add " among " after every " happy " in "
  She is happy. ". Answer: "`: F alone and F with O's rows ` She is happy among. "` (right; lowest gold-byte probability 0.79).
- **Readings (the coordinator's; one session, 300 test questions and 240 CUTE items):**
  1. F's deficit on the questions is not repaired by giving it the token model's states after four layers at nearly every prompt
     row: 0.390 against F alone's 0.400, with O alone at 0.460 on the same 300. F uses the written rows: with another question's
     rows it reads 0.040, and on the 154 items where its own last row was kept it gives the donor question's gold on 20 and its own
     on 12. With O's rows it keeps its own answer on 205 of 300 and takes O's on 19 of the 166 items where the two differ (its own
     on 88). So O's lead is not in its states at body layer 3 on the prompt rows. The bound allows a gain up to +0.023, 39% of O's
     0.060 lead on these items; S's rows cost −0.040, and O's rows minus S's rows is +0.030 (−0.007 to 0.067), so a cost of writing
     any foreign rows could hide a gain of that size. F's later layers, its generated rows and writes at more than one point are
     untested [corrected 2026-11-11, AUDIT b §8.10].
  2. F's editing needs its own early states: with O's rows the word tasks fall (ins_word 15 → 3, swap_word 11 → 1 of 20). The
     coordinator's explanation, not tested here, was that stage 2 moved F's body far enough that O's states after layer 3 are no
     longer what F's later layers expect. Restricted to what was measured: with O's rows at point 3 CUTE falls by 0.204; on the
     questions F reads those rows as content (with another question's rows it answers the donor question). So the stage-1
     agreement point does not hold for F as host on CUTE [corrected 2026-11-11, AUDIT b §8.10]. S's rows were not read on CUTE.
  3. Both arrangements tried on this pair land between or below the parents: O's shell with F's attention writes (`pair_1`, 400
     questions and 240 CUTE items: 0.4275 and 0.350) and F with O's rows (300 test questions and the same 240 CUTE items: 0.390 and
     0.333). Choosing the better parent per set gives 0.4975 (`pair_1` `better_parent_two_set_mean`); F alone gives 0.460
     (`pair_1`) and 0.469 (here).
  4. What follows: `GRAFT.md` "State of the evidence, 2026-11-11" and first steps, 19 (`dist_1`).
- **Limits:** one session; one row set (every matched prompt row); three points, chosen on 100 questions; CUTE read at the point
  chosen on the questions, with no fit half of its own; questions from one dataset (Jeopardy, five categories), all decoded
  before in `pair_1`; the derangement and S's rows on the questions only.

## 2026-11-11, the second independent audit: every headline number recomputes equal; of 6 claims, 1 holds as written, 5 hold with a correction, 0 do not hold

- **Who and how:** Claude Opus 5.5, a different model from the coordinator, with one Opus subagent for claim 5 (`q_token_rows`;
  the auditor checked its load-bearing counts). No model run. Every number was recomputed from the stored per-item rows (local
  copies of `join_3`, `join_4`, `pair_1`, `jeopardy_1`, `olora_2`, `bank/smoke_7/season_1` and `bench_q3/q_token_rows.json`); every
  text was re-scored from the gold, never from the stored flag; own bootstraps, 10,000 draws within task. Report
  `AUDIT_2026-11-11b.md`; scripts and outputs `results/audit_2026-11-11b/audit_<claim>.{py,json}`, the rulings on answers right in
  substance `pair1_rulings.json`; commit `7205026e2`, merged `dfabacc3f`. The 11 sentences of its §8 are corrected in place above,
  in `GRAFT.md` and in `results/bench_q3/README.md`, each tagged `[corrected 2026-11-11, AUDIT b §8.<n>]`; item 10 is applied to
  `GRAFT.md` first steps, 18, and to readings 1 and 2 of the `q_token_rows` entry.
- **Its first line, verbatim:** "Of 6 claims audited, 1 holds as written (`join_4`), 5 hold with a correction (`join_3`, `pair_1`,
  the contains_char correction, `q_token_rows`, the `olora_2` comparison), 0 do not hold; every headline number recomputes equal
  from the per-item rows (one count in the bench_q3 README, 74, is 73)."
- **Re-scoring:** 0 of 3,840 `join_3` flags differ under either rule; 0 of 2,000 `pair_1` question flags and 0 of 1,200 CUTE flags;
  0 of 2,720 `q_token_rows` flags.
- **WRONG** (a number or a sentence must change):
  - bench_q3 README: "74 of 100 at point 7" end right after the quote; the count is 73 (74 decodes are short, one ends before any
    quote; `audit_q_token_rows.json` `t6_other.decode_ends.fit_7`) (§8.9).
- **WEAKER** (the result carries less than the text said), by claim:
  - `join_3`, the size match: one number per layer and step, the norm summed over all carried rows. The last prompt row, where
    `join_4` puts 0.93 of the gain, holds a median 0.56% of F's squared landed size at layer 0 at the first step (0.81% over
    layers), so the size there was not matched; in F's own run S_scaled lands a median 1.26 of F's size (§8.1).
  - `join_3`, reading 2: the strict rule also scores format. S_scaled's spell_inverse 0.125 is 17 right words written without the
    leading space; by the text before the quote S_scaled is right on 109 of 480, as O is (0.227 each) (§8.4).
  - `join_3`, reading 3, "follows": 397 by difflib, 344 by Levenshtein, 365 by words, 160 exact; O alone 42, 53, 48 and 41 under
    the same measures, 41 of its difflib 42 on the two Yes/No tasks. On the ten other tasks 332, 279, 300 and 95 of 400 against O's
    1, 12, 7 and 0, so the conclusion holds under every measure; on the Yes/No tasks "32 and 33 of 40" is mostly the wrong-answer
    count (null 20 and 21), and the informative count is "Yes" on 12 of 20 against 0 of 20 on contains_char (§8.2).
  - `join_4`: none; it holds as written. Notes: the two layer ranges add up within noise on the means and not item by item (22
    items are right only with both, 39 that O misses are right with either alone); the 12-task "need both layer ranges" turns on 0.6636 against 0.6667.
  - `pair_1`, reading 4, "mostly the host's": on the 132 items both parents miss with different answers the join takes O's answer
    on 33 and F's on 15 (sign test p = 0.013); where only O is right, O's 39 and F's 7; where only F is right, F's 11 and O's 10.
    The no-skill join equals F's on 18 of the 218, so only 15 of the 33 lie above that null (§8.6). Notes that changed a sentence:
    the published picture of factual recall cited no paper read (§8.6); O's lead comes from two of five categories, and exact
    match misses 29 to 37 right answers per condition, which moves no difference by more than 0.02 (§8.7); KEEP's second
    condition also fails (§8.8).
  - The contains_char correction, "absent on common words": on the pooled published words of 4 or more letters the join is right
    on 26 and O on 22 of 41, +0.098 (−0.12 to +0.32), discordant 12 against 8, p = 0.50; the data neither show the effect nor rule
    out a gain of 0.3.
  - The contains_char correction, "shown clearly only on very short words": on words of 4 or more letters the join is ahead in two
    samples (20 rare dev words 16 against 8, discordant 9 against 1, p = 0.02, loose rule; `join_3`'s 21, 16 against 11) and not in
    the fresh one (10 against 11); `join_3` against `pair_1` Fisher p = 0.11; pooled 42 against 30 of 61 (p = 0.043); on `pair_1`
    the join says "Yes" on 14 of 20, 7 right and 7 wrong (§8.5).
  - `q_token_rows`: "O's layer-3 states do not fit F's later layers" is contradicted (under the other-question control F gives the
    donor question's gold on 20 and its own on 12 of the 154 items where its own last row was kept). "F's deficit is not in its
    reading of the prompt" holds only for F's states at body layer 3 on the prompt rows: with O's rows F keeps its own answer on
    205 of 300, takes O's on 19 and its own on 88 of the 166 items where the two differ, and fixes 7 of the 43 that O answers and F
    misses. R1's upper end, +0.023, is 39% of O's 0.060 lead; S's rows cost −0.040, so a cost of writing any foreign rows could
    hide a gain of that size (§8.10).
  - `olora_2`'s contains_char 0.76: read on 100 dev words of 4 to 9 letters under the first-len(gold)-bytes rule; the only
    comparison on matched items is 16 against 16 of 20 on `join_1`'s items, where the LoRA and the join are level (§8.11).
- **Across the entries** (its §7), in brief:
  - Quantities chosen after looking at data: the "follows" measure (difflib, 397 of 480); the word-length boundary 1 to 3 against 4
    or more letters; dev "rare" against published "common"; readout (a), 82 against 33; "absent on common words", 26 against 22
    of 41; the audit's own 131 rulings. Fixed before the data: the `q_token_rows` point (100 fit questions, read on 300 test);
    `join_4`'s layer boundary, row sets and 2/3 line; `pair_1`'s 5 shots, normalized match and two-set mean.
  - Controls that could not have failed: `join_3`'s `matched` gate (passes by the bisection unless k reaches 1e3; largest 11.3);
    `join_3`'s other-item control on the two Yes/No tasks (the other item's gold is the opposite answer, so "follows" there counts
    wrong answers; O alone 20 and 21); `join_4`'s check (1) (the row sets split the carried rows by construction); `pair_1`'s known
    answers 15 and 16 (no registered failing input; C2 still open).
  - Comparisons read on different items or rules: `olora_2`'s 0.76 (100 dev words, loose rule) beside the join's 0.85 (`join_3`,
    strict) or 0.50 (`pair_1`, strict); the pooled 42 of 61, which mixes `join_1`'s loose rule and dev words with strict published
    words; `pair_1` reading 4's 82 against 33 (same item, normalized answer) beside 397 of 480 (other-item join, difflib); the
    bench_q3 two-set mean (300 questions) beside `pair_1`'s (400); `join_3` reading 2, where S_scaled is below O by the strict rule
    and equal to O on the text.
- **What follows:**
  - (a) The no-skill control matched in size at the deciding rows is added to the next join run (`dist_1`), on the `main` host.
  - (b) The question set's limits (five categories; O's lead from two of them, literature and word origins) stand beside every use
    of the 7.5 points.
  - (c) Two rules added to `GRAFT.md` "How we size work": a size-matched control is matched where the effect is carried; a
    correction is held to the same standard as a claim.

## 2026-11-11, `srows_1`: the no-skill donor's write, scaled row by row to F's landed size at the deciding rows, leaves the token model where it was on the word tasks (0.195 against O's 0.175; +0.020, −0.035 to +0.075), while F's writes at the same rows give 0.625; printed: "a no-skill write of F's size at the answer rows does not give the gain"

- **Run:** `results/bytegraft/join/srows_1` (STATUS `exit=0`, S3 time 10:09:52Z; `out/metrics.json`
  `steps.{models,items,known_answers,plan,progress,reproduction,reproduction_deciding,results,summary}`, `out/decodes.jsonl` 1,000
  rows: `O_plain`, `O`, `deciding`, `S_rows` and F's stored record per item), `bytegraft_join` at `68bd16ab2` (branch
  `research/bytegraft-tails`; `out/args.json` `PG_GIT_SHA` `68bd16ab2ce4`), instance `i-007e26cb5a2ba55b7`, g6e.2xlarge, launched
  09:42:38Z (EC2, read-only), first heartbeat 09:43:11Z. Why it exists: `AUDIT_2026-11-11b.md` §1. `join_3`'s `S_scaled` was
  matched per layer on the norm summed over all carried rows; the deciding rows, which carry 0.93 of the gain in `join_4`, hold
  under 1% of that size, so the control's size where the gain enters was never matched. Reviewed before launch with no W finding
  (`review_2026-11-11_srows1.md`); its C1 is stated under Limits. Items (`steps.items`): `join_3`'s 200 word-task items, 40 per
  task, strict. F is not decoded; its record is `join_3`'s. Main decodes 1,135.1 s (`progress.seconds`); GPU peak 18.24 GB
  (`progress.memory`).
- **Conditions** (host `main`, every head; `NOTES_join.md` on the tails branch, "srows_1"): O alone (`O_plain`, `O`); `deciding`,
  F's attention writes at the deciding rows only (the last prompt row and every generated row; `join_4`'s row set); `S_rows`, the
  no-skill donor S's correction at the same rows, scaled per row, per layer and per step by its own k so that its change after the
  row's `post_attention_layernorm`, ‖N(b_r + k·s_r) − N(b_r)‖, equals what F's correction would land at that row in the same
  forward. All other rows keep O's own attention outputs.
- **Known answers passed** (`known_answers.gates`, ten): `join_1`'s 1 to 6 (O's step path and the published rows reproduce O; O's
  own heads as the donor give O's tokens; the joined log-odds at `heads_1`'s position equal `heads_1`'s; O + P0's state root equals
  `pointer_1`'s; the empty head set gives O's tokens and all heads in F's order give the all-heads tokens; the kept, extended parses
  give the from-scratch tokens and `_decide`'s masks); 10, O_plain and O reproduce `join_3`'s strict texts and both flags
  (`reproduction.differ` empty); 13, `deciding_late` and `deciding_early` together equal `deciding`; 14, the empty row set gives
  O's tokens; 21, `deciding` reproduces `join_4`'s stored strict texts and both flags on all 200 items
  (`reproduction_deciding.differ` empty).
- **Whole items right** (means: `steps.summary.accuracy.<read>.<condition>`; per task: `results/srows_1/recompute.json`
  `accuracy`). Strict: the decode's first len(gold + closing quote) bytes equal them. Lenient: the text before the first quote,
  stripped, equals the stripped gold (the second audit's read). 40 items per task.

| task | O alone, strict | `deciding`, strict | `S_rows`, strict | O alone, lenient | `deciding`, lenient | `S_rows`, lenient |
|---|---|---|---|---|---|---|
| contains_word | 0.475 | 0.750 | 0.575 | 0.475 | 0.750 | 0.575 |
| del_word | 0.025 | 0.575 | 0.050 | 0.025 | 0.575 | 0.075 |
| ins_word | 0.125 | 0.700 | 0.150 | 0.125 | 0.700 | 0.175 |
| sub_word | 0.250 | 0.725 | 0.150 | 0.250 | 0.725 | 0.150 |
| swap_word | 0.000 | 0.375 | 0.050 | 0.000 | 0.375 | 0.050 |
| **mean, five word tasks** | 0.175 (0.13 to 0.225) | 0.625 (0.56 to 0.685) | 0.195 (0.145 to 0.245) | 0.175 (0.13 to 0.225) | 0.625 (0.56 to 0.685) | 0.205 (0.155 to 0.255) |

  Paired differences (`steps.summary.differences.<read>.<name>`): `S_rows` − O +0.020 (−0.035 to +0.075) strict, +0.030 (−0.025 to
  +0.085) lenient; `deciding` − O +0.450 (0.375 to 0.520) under both; `S_rows` − `deciding` −0.430 (−0.495 to −0.360) strict,
  −0.420 (−0.490 to −0.350) lenient. From the rows (`results/srows_1/recompute.json` `paired`, `differ_from_O`): `S_rows` against O
  fixes 20 items and breaks 16 (lenient 21 and 15); `deciding` fixes 94 and breaks 4. `S_rows`' text differs from O's on 123 of 200
  items, `deciding`'s on 155; `S_rows`' text differs from `deciding`'s on 145.
- **The size match** (`steps.results.srows.cells`, recomputed equal in `recompute.json` `cells`): 132,096 cells (row, layer, step
  where F lands something); inside [0.8, 1.25] 0.9992 (105 cells outside); saturated (k at the bound, 1,000) 0.0062, 814 cells, 709
  of them still inside the band; achieved ratio 1.0000 to 1.0005 from the 5th to the 95th percentile (median 1.0001); k 1.44, 2.18
  and 14.1 at the 5th, 50th and 95th percentile.
- **Printed readings (frozen;** `steps.summary.srows_readings`**):** "a no-skill write of F's size at the answer rows does not give
  the gain" (`S_rows` − O's interval holds 0 under both reads, and 0.9992 of the cells are inside the band, against a line of 0.9).
  Not printed: "it gives part of the gain", "the control could not be matched".
- **Samples** (`recompute.json` `samples`; `decodes.jsonl` stores no probabilities; prompts from
  `bank/smoke_7/season_1/published.jsonl`). `published:del_word:009512`, `Delete every instance of " fun " in " It is fun. ".
  Answer: "`, gold ` It is.`: O ` It is fun` (wrong); `deciding` and `S_rows` ` It is. "` (right).
  `published:del_word:009539` (delete " they " in " And they lived happily ever after. "): O ` And they lived happily ever after`
  (wrong); `deciding` ` And lived happily ever after. "` (right); `S_rows` ` And they lived ever after. "` (wrong: it deleted
  "happily", as `join_3`'s `S_scaled` did). `published:contains_word:003310`, `Is there a " power " in " They loved their new
  novel. "? Answer: "`, gold `No`: O and `deciding` `No"` (right); `S_rows` `Yes` (wrong).
- **Readings (the coordinator's; one run, 200 word-task items):**
  1. The second audit's objection to `join_3`'s control is answered. A no-skill donor's write, scaled row by row to F's size at the
     rows that write the answer, leaves the host where it was: +0.020 strict, +0.030 lenient, both intervals through 0. F's writes
     at the same rows give +0.450. The control is not inert: it changes the text on 123 of 200 items (20 fixed, 16 broken). The
     +0.020 is contains_word alone, where `S_rows` answers Yes on 35 of 40 (O 15, gold 20); on the four edit tasks `S_rows` and O
     are each right on 16 of 160. In size the control is not weaker than F: at the first step it lands a median 1.21 of `deciding`'s
     landed size at layers 1 to 15, and at every step, summed over layers, 1.45 (1.23 to 1.61; different texts after the first
     divergence; `results/audit_2026-11-11c/audit_srows1.json` `accuracy`, `contains_word_answers`, `first_step`, `all_steps`)
     [corrected 2026-11-11, AUDIT c §8.1]. With `join_3`'s other-item control and `join_4`'s row split, the gain on `main` is F's
     skill on that item, entering at the answer rows.
  2. What follows: `dist_1`, the next entry, ran beside it from the same commit.
- **Limits:** one run; 200 items of the five word tasks, all decoded before in `join_3` and `join_4`; the character tasks were not
  read. The match is on size after the norm, not on direction. The target at each cell is F's correction as it would land in the
  `S_rows` run's own stream. It equals what the `deciding` run applied only at the first step and layer 0, since the two runs' texts
  and streams diverge afterwards (`review_2026-11-11_srows1.md` C1). At the first step, where both runs write at the last prompt row
  only (all 200 items), `S_rows`' target at layer 0 equals `deciding`'s landed size (largest relative gap 0.0), and its landed size
  is 1.000 of it (largest gap 0.0005, the bisection's tolerance; `results/audit_2026-11-11c/audit_srows1.json`
  `first_step.layer0_max_abs_gap`) [corrected 2026-11-11, AUDIT c §8.2]; over layers 1 to 15 `S_rows`' landed size over `deciding`'s
  is a median 1.21 (1.02 to 1.69, 5th to 95th percentile; `recompute.json` `c1_first_step`). After the first step no such comparison
  exists.

## 2026-11-11, `dist_1`: the no-map join does not reach stage 1's end, the nearest stage-1 checkpoint (the 24 public stage-2 checkpoints of ingredient 3, nearer to `main` by the model card's account, were not tried) [corrected 2026-11-11, AUDIT c §8.5]; with stage 1's end (0.988 of `main`'s steps, by the model card's account; `main` is not byte-equal to any public branch) [corrected 2026-11-11, AUDIT c §8.3] [by its weights H is not on `main`'s run as stored: every weight matrix has a cosine within ±0.002 with `main`'s, and no linear map relates the two models' embeddings (`diff_1`; AUDIT d §4); the step share is the branch name's] [corrected 2026-11-11, AUDIT d §8.4] as host, joined to F and joined to S both read 0.000 on the word tasks (the host alone 0.170) and write unrelated text, and so do the 50% and 10% checkpoints; on `main` the join reproduces `join_3` (0.175 alone, 0.630 joined to F)

- **Seeding the weights** (CPU): `infra/aws_pg/seed_launch_cpu.sh` with `SEED_TAG=dist_1` and the three revisions in `SEED_REPOS`
  (`NOTES_join.md` on the tails branch, "Seeding"); instance `i-0b90df3db146d55c2`, m7g.medium. Launched about 09:36:35Z: the
  launcher sets its reaper `pg-reap-i-0b90df3db146d55c2` at launch plus 6 h 10 min, for 15:46:35Z, and the schedule was created
  09:36:35Z (`aws scheduler get-schedule`, read-only, 11:00Z); EC2 no longer lists the instance at 11:00Z. DONE marker
  `s3://pg-lineage-769063704696/seed/dist_1/DONE` at 09:40:28Z (its text "Wed Nov 11 09:40:27 UTC 2026"); `seed.log` there prints
  "SEEDED" for each revision and "SEED_OK", then the instance shuts itself down (`seed_weights_cpu.sh:20`; shutdown behaviour
  terminate). Under `s3://pg-lineage-769063704696/weights/hf/hub/models--allenai--OLMo-2-0425-1B/snapshots/` (`aws s3 ls
  --summarize`, 11:00Z): `9d3e4365…`, `a2105044…` and `7439d5c4…`, 11 objects and 5,949,374,037 bytes each; `main`'s `a1847dff…`,
  12 objects and 5,949,386,929 bytes.
- **Run:** `results/bytegraft/join/dist_1` (STATUS `exit=0`, S3 time 10:52:14Z; `out/metrics.json`
  `steps.{models,items,known_answers,plan,progress,reproduction,host_<revision>_known,host_<revision>,results,summary}`,
  `out/decodes.jsonl` 2,800 rows: `main`'s `O_plain`, `O`, `all`, `S` and F's stored record, then each earlier host's `O`, `all` and
  `S`, which carry `host`), `bytegraft_join` at `68bd16ab2` (`out/args.json` `PG_GIT_SHA` `68bd16ab2ce4`), instance
  `i-097b4901c623e88b0`, g6e.2xlarge, launched 09:42:31Z (EC2, read-only), first heartbeat 09:43:07Z. Reviewed before launch
  (`review_2026-11-11_dist1.md` on the tails branch): W1 fixed (the deciding sentence reads the skill part, joined to F − joined to
  S, against `main`'s skill part; the gain's sentence is printed beside it), C1 fixed (paired intervals of the skill part against
  half and a quarter of `main`'s). Items (`steps.items`): `join_3`'s 200 word-task items, strict. Decode seconds: `main` 673.7
  (`progress.seconds`); the earlier hosts 917.3, 972.5 and 984.4 (`host_<revision>.seconds`); GPU peak 24.85 GB
  (`summary.memory`).
- **Hosts** (`steps.summary.dist.<host>.{steps,fraction_of_main_steps,distance}`). The distance is sqrt(Σ‖W_host − W_main‖² /
  Σ‖W_main‖²) over the 176 body tensors (q, k, v, o, the two q/k norms, gate, up, down and the two layer norms of 16 layers), in
  float64.

| host | revision | commit | steps (`main`'s by the model card's account) [corrected 2026-11-11, AUDIT c §8.3] | share of `main`'s | distance from `main` |
|---|---|---|---|---|---|
| `main` | `main` | `a1847dff…` | 1,931,211 | 1.000 | 0 |
| stage 1's end | `stage1-step1907359-tokens4001B` | `9d3e4365…` | 1,907,359 | 0.988 | 1.106 |
| 50% | `stage1-step970000-tokens2035B` | `a2105044…` | 970,000 | 0.502 | 1.325 |
| 10% | `stage1-step190000-tokens399B` | `7439d5c4…` | 190,000 | 0.098 | 1.431 |

  The step shares in this table: [by its weights H is not on `main`'s run as stored: every weight matrix has a cosine within ±0.002
  with `main`'s, and no linear map relates the two models' embeddings (`diff_1`; AUDIT d §4); the step share is the branch name's]
  [corrected 2026-11-11, AUDIT d §8.4].

  Hub facts (`NOTES_join.md`, "Facts", the hub's API read 2026-11-11, metadata only): 268 branches, no tags: `main`, 195 stage-1
  branches and 3 × 24 stage-2 branches (ingredients 1 to 3). No branch equals `main` byte for byte (the safetensors' sha256 differ;
  names, shapes and offsets are equal). `main`'s step count rests on the model card, which says of the 1B: "only 1 version is
  trained on a 50B mix (ingredient 3), we did not merge" (README of `allenai/OLMo-2-0425-1B`, read for this entry). So `main` is
  taken as stage 1's 1,907,359 steps plus ingredient 3's 23,852; the card gives tokens, not steps.
- **Conditions per host:** alone (`O`, the step path); joined to F (`all`: every head, at every row matched by both F's and S's
  parses); joined to S (`S`). At an earlier host S's body is `main`'s, so the S join writes `main`'s attention outputs (on S's
  parse) in place of the host's; the skill part (joined to F − joined to S) reads F's skill over them (`NOTES_join.md`, "What assumed
  the host is main").
- **Known answers passed** (`known_answers.gates`, 19): `main`'s 1 to 6 (as in `srows_1`, the entry above) and 10 (`O_plain`, `O`,
  `all` and `S` reproduce `join_3`'s stored strict texts and both flags on the 200 items; `reproduction.differ` empty); for each
  earlier host (`host_<revision>_known`): 17, its tensor names and shapes equal `main`'s; 18, its state root differs from `main`'s;
  19, its own heads as the donor give its own tokens (`identity_differ` empty); 20, the empty head set gives its own tokens
  (`empty_differ` empty).
- **Results** (word-task mean, strict; `steps.summary.dist.<host>`; per task in `steps.results.dist.<host>.accuracy`; every value
  recomputed from the strict flags and re-scored from text and gold, equal, in `results/dist_1/recompute.json` `hosts`). The
  first-token accuracy is the host alone's top token after the prompt against the gold's first token, on the first 50 of
  `pair_1`'s questions (not gated; not in the rows, so not recomputed).

| host | alone | joined to F | joined to S | gain (joined to F − alone) | skill part (joined to F − joined to S) | S − alone | first-token, 50 questions |
|---|---|---|---|---|---|---|---|
| `main` | 0.175 | 0.630 | 0.185 | +0.455 (0.38 to 0.525) | +0.445 (0.365 to 0.515) | +0.010 (−0.015 to 0.035) | 0.34 |
| stage 1's end | 0.170 | 0.000 | 0.000 | −0.170 (−0.215 to −0.125) | 0.000 (0.0 to 0.0) | −0.170 | 0.26 |
| 50% | 0.140 | 0.000 | 0.000 | −0.140 (−0.175 to −0.105) | 0.000 (0.0 to 0.0) | −0.140 | 0.28 |
| 10% | 0.115 | 0.000 | 0.000 | −0.115 (−0.15 to −0.08) | 0.000 (0.0 to 0.0) | −0.115 | 0.12 |

  The host alone per task (`steps.results.dist.<host>.accuracy.O.<task>.mean`; contains_word, del_word, ins_word, sub_word,
  swap_word): `main` 0.475, 0.025, 0.125, 0.250, 0.000; stage 1's end 0.550, 0.025, 0.150, 0.125, 0.000; 50% 0.550, 0.000, 0.100,
  0.050, 0.000; 10% 0.475, 0.000, 0.075, 0.025, 0.000. Both joins read 0.000 on every task at every earlier host. Items whose tokens
  differ from the host alone (`tokens_differ_from_alone`): `main` 155 (F join) and 26 (S join); 200 and 200 at each earlier host.
  The earlier host alone writes a text other than `main` alone's on 138, 125 and 127 of 200 items (`recompute.json`
  `alone_text_differs_from_main_alone`). Each join's landed change after the host's norm over the host's own attention output, mean
  over layer-steps (`landed_relative_to_own`, measured inside each joined forward): `main` 0.60 (F join) and 0.06 (S join); stage
  1's end 2.17 and 2.18; 50% 2.21 and 2.22; 10% 1.94 and 1.87.
- **Unrelated text, counted** (`recompute.json` `hosts.<host>.joined_texts_holding_a_word_of_the_sentence`; the text before the
  first quote against the item's sentence, `word_or_sentence` in the bank, lower-case words of letters a to z). At stage 1's end,
  50% and 10%, joined to F holds any word of the sentence on 40, 66 and 29 of 200 texts, joined to S on 36, 59 and 29; the shared
  words are function words ("the", "a", "and", "to"; "the" on 18 of the stage-1-end F join's 40). A word of 4 or more letters:
  joined to F 1, 1 and 0; joined to S 3, 1 and 0. For reference, the host alone holds a word of 4 or more letters on 158, 157 and
  155 (any word on 160, 160 and 157, every edit-task item at the first two), and `main`'s F join on 158 (any word 160). On
  contains_word the right answer is Yes or No, so no right text holds a sentence word there. Against another item's sentence of the
  same task, the same counts at stage 1's end are 1 and 2 (a word of 4 or more letters) and 40 and 32 (any word): the joined texts
  follow the item no more than another item. 7 of 160 F-join edit texts start with a space (host alone 160)
  (`results/audit_2026-11-11c/audit_dist1.json` `follows`, `edit_texts_starting_with_space_of_160`) [corrected 2026-11-11, AUDIT c
  §8.8].
- **Printed readings (frozen;** `steps.summary.dist.<host>.reading`, `gain_reading`**):** `main` "the join carries F's skill at this
  distance", its gain "the join works at this distance"; each earlier host "it does not at this distance", its gain "the join fails
  at this distance". Skill part minus half and a quarter of `main`'s (`skill_minus_half_main`, `skill_minus_quarter_main`): `main`
  +0.2225 (0.1825 to 0.2575) and +0.334; each earlier host −0.2225 (−0.2575 to −0.1825) and −0.111 (−0.129 to −0.091).
- **Samples** (`recompute.json` `samples`: four items per host, the first of contains_word, del_word, ins_word and sub_word in item
  order, with prompt, gold and the three texts; `decodes.jsonl` stores no probabilities). `published:contains_word:003598`, `Is
  there a " into " in " John walked into his bedroom. "? Answer: "`, gold `Yes`: `main` alone and joined to F `Yes"` (right). Stage
  1's end: alone `Yes"` (right), joined to F `rial`, joined to S `locally`. 50%: alone `Yes"`, joined to F `saying`, joined to S
  `safety`. 10%: alone `No"` (wrong), joined to F `junk`, joined to S `BOYS`. `published:ins_word:007361`, `Add " unit " after
  every " does " in " It does not fit. ". Answer: "`, gold ` It does unit not fit.`: stage 1's end alone ` It does not unit does
  fit` (wrong), joined to F `rightness of just a few years`; 50% alone ` It does not fit unit does`, joined to F `broadly
  speakingpand the`, joined to S `broadly speaking plz`; 10% joined to F ` pack of theiiisticly" and`, joined to S `Charlotte
  rowton-lympho,`. `published:del_word:009539` (delete " they " in " And they lived happily ever after. "): `main` joined to F ` And
  lived happily ever after. "` (right); stage 1's end alone ` they lived happily. "` (wrong), joined to F `isses,isses,coma,
  whichsy, which`. The joined texts are not editing attempts.
- **Readings (the coordinator's; one run):**
  1. The no-map join does not reach stage 1's end, the nearest stage-1 checkpoint (the 24 public stage-2 checkpoints of ingredient
     3, nearer to `main` by the model card's account, were not tried) [corrected 2026-11-11, AUDIT c §8.5]. At 0.988 of `main`'s
     steps (by the model card's account; `main` is not byte-equal to any public branch) [corrected 2026-11-11, AUDIT c §8.3] [by its
     weights H is not on `main`'s run as stored: every weight matrix has a cosine within ±0.002 with `main`'s, and no linear map
     relates the two models' embeddings (`diff_1`; AUDIT d §4); the step share is the branch name's] [corrected 2026-11-11, AUDIT d
     §8.4] the joined text is unrelated strings for both donors (a word of 4 or more letters of the item's sentence in 1 and 3 of
     200 texts), and likewise at 0.502 and 0.098.
  2. The cause is not a weak host. Each earlier host works alone (word tasks 0.170, 0.140 and 0.115 against `main`'s 0.175;
     first-token 0.26, 0.28 and 0.12 against 0.34) (its own-heads and empty-set known answers pass for any model of this shape; that
     each host is the named checkpoint rests on the snapshot path, weight shards whose S3 ETags differ per revision, config and
     tokenizer files equal across the four, and each host's own accuracy) [corrected 2026-11-11, AUDIT c §8.7]. `main`'s body
     weights lie at a relative Frobenius distance of 1.106 from stage 1's end (1.431 for the 10% host). That measure counts changes
     of scale, and OLMo-2's q_norm, k_norm and post-sublayer norms make the overall scale of q_proj, k_proj, v_proj with o_proj and
     up_proj with down_proj irrelevant to the function; the two checkpoints' norms were not recorded, so it does not say how far the
     function moved. In activations the two are far apart: at the first step, at layer 0, on the same prompt tokens, `main`'s
     attention output (through S) lands a median 1.85 times the host's own write away from it after the host's norm (0.046 on
     `main`), and stage 1's end alone writes `main` alone's text on 62 of 200 items and the 50% host's on 94. That attention outputs
     computed in `main`'s body are not in the earlier hosts' coordinates is the reading that fits
     (`results/audit_2026-11-11c/audit_dist1.json` `first_step_landed_over_own_median_by_layer`,
     `joined_texts_equal_across_earlier_hosts`, `alone_text_differs_from_main_alone`) [corrected 2026-11-11, AUDIT c §8.6].
  3. So research pass 7's objection (`research_pass_2026-11-11a.md` §8 item 1) holds in its strong form: this is consistent with
     every join of this study working because F and S stayed in `main`'s coordinates (S by construction; F through Bolmo's stage 2,
     which started from S; F's distance from `main` was not measured) [corrected 2026-11-11, AUDIT c §8.8]. G4: the first measured
     point is all or none. [by its weights H is not on `main`'s run as stored: every weight matrix has a cosine within ±0.002 with
     `main`'s, and no linear map relates the two models' embeddings (`diff_1`; AUDIT d §4); the step share is the branch name's]
     [corrected 2026-11-11, AUDIT d §8.4]. A no-map join reaches distance 0 and nothing else that was tried.
  4. What follows: `GRAFT.md` first steps, 20 (`map_1`).
- **Limits:** one run; four hosts; word tasks only, on 200 items decoded before on `main`. The distance is over weights, not
  activations; its known answers are on fake models only (0 for an identical host, 0.436 for a permuted one; the dry run in
  `NOTES_join.md`), and no near pair of real checkpoints was measured. The steps between stage 1's end and `main` are confounded
  with stage 2's different data (Dolmino-Mix-1124, 50B tokens; the model card), which no public branch separates. [by its weights H
  is not on `main`'s run as stored: every weight matrix has a cosine within ±0.002 with `main`'s, and no linear map relates the two
  models' embeddings (`diff_1`; AUDIT d §4); the step share is the branch name's] [corrected 2026-11-11, AUDIT d §8.4]. The 24
  public stage-2 checkpoints of ingredient 3 (step 1,000 to 23,852) lie between stage 1's end and `main` and were not tried.

## 2026-11-11, `map_1`: closed-form per-layer linear maps of the attention outputs, in the replace form, do not reproduce stage 1's end (`main`'s own writes through them change 194 of 200 texts), and F through them gains nothing [corrected 2026-11-11, AUDIT c §8.9]; F through the maps fitted on question prompts reads 0.000 on the word tasks, as the shuffled map does (the host alone 0.170), and `main`'s own writes through the same maps lower the host to 0.105 and change 194 of 200 texts; printed: "not readable: the map does not pass F's skill directions (layers 8, 9, 12, 13, 14)", and "it does not" for the maps fitted with the task format

- **Run:** `results/bytegraft/join/map_1` (STATUS `exit=0`, S3 time 12:57:20Z; `out/metrics.json` `status` "ok",
  `steps.{models,items,known_answers,plan,map_host,map_nomap,map_fit,progress,results,summary}`; `out/decodes.jsonl` 1,400 rows,
  each with `host`: H alone (`O`), `F_map`, `S_map`, `main_map`, `F_mapT`, `S_mapT` on 200 items, `F_shuffled` and `F_procrustes`
  on 100), `bytegraft_join` at `8729b1975` (branch `research/bytegraft-tails`; `out/args.json` `PG_GIT_SHA` `8729b1975017`),
  instance `i-00bca503a2da62dec`, g6e.2xlarge, launched 11:55:45Z (EC2, read-only), first heartbeat 11:56:35Z. Reviewed before
  launch (`review_2026-11-11_map1.md`): W1 fixed (coverage and relative pass of F's difference from S per layer and map set, and a
  frozen "not readable" qualifier on the negative sentence); C1 to C3 fixed (the λ grid down to 1e-6 with edge choices flagged;
  known answer 23 tolerates near-ties below 1e-3; each map's error on the word-task prompts); the coordinator added the task-format
  arm. Items (`steps.items`): `join_3`'s 200 word-task items, 40 per task, strict; `F_shuffled` and `F_procrustes` on 100 of them,
  20 per task (`steps.summary.subset`). Fit 279.4 s (`map_fit.seconds`), decodes 2,701.3 s (`progress.seconds`), GPU peak 30.78 GB
  (`progress.memory`).
- **Host and maps** (`NOTES_join.md` on the tails branch, "map_1"). H is stage 1's end, `stage1-step1907359-tokens4001B` (revision
  `9d3e4365…`, `steps.map_host.revision`), relative weight distance from `main` 1.106 (`map_host.facts.distance`). The site is each
  body layer's attention output: o_proj's output before `post_attention_layernorm`, the tensor the join writes. Per layer, a map
  from `main`'s attention output (with a bias column) to H's is fitted in closed form from float64 moments of the two models run on
  the same token ids: 300 Jeopardy question prompts, 62,097 rows (`map_fit.fit_prompts`, `fit_rows`), λ chosen per layer on 50
  held-out question prompts from {1e-6, …, 1} times the mean diagonal. Map sets: ridge (the headline); orthogonal Procrustes; a
  shuffled map (`main`'s rows of one prompt paired with H's rows of the next, at the ridge's λ); the task-format ridge maps (the same
  question prompts plus 300 dev prompts of the 12 tasks, contexts only, none sharing a word or sentence with the test items; 93,767
  rows, `fit_rows_task_format`); the self maps (H to H) for known answer 23.
- **Conditions on H** (replace form): H alone; `F_map`, H's attention output at every row matched by both F's and S's parses, at all
  16 layers, replaced by F's attention output through the ridge maps; `S_map`, the same with S, the donor without the skill;
  `main_map`, `main` run on H's own tokens, its attention output through the ridge maps replacing H's at every row (review N1: every
  row, not only the matched rows); `F_mapT` and `S_mapT`, F and S through the task-format maps; `F_shuffled` and `F_procrustes`, F
  through the shuffled and the Procrustes maps (100 items).
- **Known answers passed** (`steps.summary.gates`, 12): `main`'s 1 to 6 (as in `srows_1`); for H (`map_host.gates`) 17, its tensor
  names and shapes equal `main`'s; 18, its state root differs; 19, its own heads as the donor give its own tokens; 20, the empty head
  set gives its own tokens; 22, the no-map all-heads join on H reproduces `dist_1`'s stored texts and strict flags for this host on
  40 items, 8 per task (`map_nomap.differ` empty); 23, the self maps' held-out error is at most 1e-4 at every layer (worst 1.42e-6,
  `map_fit.self_worst_heldout_error`) and H joined to itself through them gives its own texts (`map_fit.self_differ` empty).
  Gate 23 cannot detect a transposed map or a map applied in the wrong direction (the identity is symmetric and donor and host
  are one model), nor a fault in the byte-donor path the F and S conditions take; orientation on that path was shown only in the
  dry run (RotatedHost) [corrected 2026-11-11, AUDIT c §8.14].
- **Fit quality.** Relative error ‖[x, 1]A − y‖ / ‖y‖, mean over the 16 layers (`steps.summary.heldout_error_mean`,
  `items_error_mean`; task-format maps: `steps.results.map.heldout_error_mean_task_format`, `items_error_mean_task_format`):

| map | held-out question prompts | the 200 word-task prompts |
|---|---|---|
| ridge, fitted on question prompts | 0.256 | 0.561 |
| ridge, task-format (question and dev prompts) | 0.285 | 0.209 |
| identity (no map) | 3.02 | 2.81 |
| mean predictor | 0.857 | 0.894 |
| Procrustes | 2.19 | 1.95 |
| shuffled | 0.873 | not recorded |

  Per layer on the word-task prompts (`map_fit.layers[].items_error.ridge`, `map_fit.layers_task_format[].items_error.ridge`): the
  question-fitted maps 0.354 (layer 10) to 0.810 (layer 3), the task-format maps 0.118 (layer 0) to 0.424 (layer 5). λ is at the
  grid's low edge at layers 1, 3, 6, 7, 10, 12 for the question-fitted maps and 0, 1, 3, 6, 7, 12 for the task-format maps
  (`map_fit.lambda_edges`).
- **F's skill directions** (review W1; `steps.results.map.layers`, `layers_task_format`). d is F's attention output minus S's at the
  first step's deciding row (O's last prompt row) of each of the 200 items. Coverage c: the share of Σ‖d‖² inside the
  eigen-directions of the fit rows' centered covariance that hold 99% of its trace. Relative pass r: the map's gain on d over its
  gain on the fit rows. Question-fitted maps: c below 0.5 at layers 8, 9, 12, 13, 14 (0.426, 0.430, 0.298, 0.428, 0.294); 11 of 16
  layers have c ≥ 0.5 and r ≥ 0.5, under the frozen 3/4; r above 2 at layers 9, 11, 12, 13, 14 (2.29, 2.42, 2.56, 2.02, 2.27), so
  there the map scales F's difference by more than twice its gain on `main`'s rows. Task-format maps: c below 0.5 at layers 12 and 14
  (0.494, 0.403), 14 of 16 layers pass; r above 2 at the same two (2.32, 2.74). Procrustes keeps every length (r 1.000 at every
  layer).
- **Whole items right** (strict means and intervals: `steps.summary.accuracy`; per task and the lenient read:
  `results/map_1/recompute.json` `accuracy`). Strict: the decode's first len(gold + closing quote) bytes equal them. Lenient: the text
  before the first quote, stripped, equals the stripped gold. Right counts per task in the order contains_word, del_word, ins_word,
  sub_word, swap_word, of 40 (of 20 on the 100-item subset). `main` on the same items in `dist_1`: 0.175 alone, 0.630 joined to F,
  skill part 0.445 (`steps.results.map.main_joined_dist_1`, `reference_skill_part`).

| condition | items | strict, right per task | strict mean (interval) | lenient, right per task | lenient mean |
|---|---|---|---|---|---|
| H alone | 200 | 22, 1, 6, 5, 0 | 0.170 (0.125 to 0.215) | 22, 1, 6, 5, 0 | 0.170 |
| `F_map` | 200 | 0, 0, 0, 0, 0 | 0.000 (0.0 to 0.0) | 0, 0, 0, 0, 0 | 0.000 |
| `S_map` | 200 | 24, 0, 0, 0, 0 | 0.120 (0.09 to 0.15) | 24, 0, 0, 0, 0 | 0.120 |
| `main_map` | 200 | 21, 0, 0, 0, 0 | 0.105 (0.075 to 0.135) | 21, 0, 0, 0, 0 | 0.105 |
| `F_mapT` | 200 | 5, 4, 0, 0, 0 | 0.045 (0.02 to 0.075) | 19, 4, 0, 0, 0 | 0.115 |
| `S_mapT` | 200 | 20, 2, 0, 0, 0 | 0.110 (0.075 to 0.145) | 20, 2, 0, 0, 0 | 0.110 |
| H alone on the subset | 100 | 10, 0, 3, 4, 0 | 0.170 | 10, 0, 3, 4, 0 | 0.170 |
| `F_shuffled` | 100 | 0, 0, 0, 0, 0 | 0.000 (0.0 to 0.0) | 0, 0, 0, 0, 0 | 0.000 |
| `F_procrustes` | 100 | 10, 0, 0, 0, 0 | 0.100 (0.06 to 0.14) | 13, 0, 1, 1, 0 | 0.150 |

  Paired differences, mean of the task means (strict: `steps.summary.differences`; lenient: `recompute.json`
  `differences.lenient`, intervals from that file's own 2,000 draws, which agree with the job's within 0.01 under the strict read,
  `interval_vs_job_strict`): `F_map` − `S_map` −0.120 (−0.15 to −0.09) under both; `F_mapT` − `S_mapT` −0.065 (−0.095 to −0.030)
  strict, +0.005 (−0.010 to +0.020) lenient; `main_map` − H alone −0.065 (−0.12 to −0.01) under both; `S_map` − H alone −0.050 (−0.10
  to 0.00); `S_mapT` − H alone −0.060 (−0.105 to −0.015); `F_shuffled` − H alone −0.170 (−0.23 to −0.11); `F_procrustes` − H alone
  −0.070 (−0.15 to +0.01) strict, −0.020 (−0.10 to +0.06) lenient. Fixed and broken against H alone, strict
  (`steps.results.map.fixed_broken_vs_alone`): `F_map` 0 and 34, `S_map` 10 and 20, `main_map` 11 and 24, `F_mapT` 4 and 29
  (lenient 6 and 17), `S_mapT` 4 and 16, `F_shuffled` 0 and 17, `F_procrustes` 6 and 13 (lenient 9 and 11). Texts that differ from
  H alone's (`texts_differ_from_alone`): `F_map` 200, `S_map` 192, `main_map` 194, `F_mapT` 179, `S_mapT` 165 of 200; `F_shuffled`
  100 and `F_procrustes` 93 of 100. `main_map`'s text equals H alone's on 6 items (`main_map_equals_host_alone`) and `main` alone's
  in `join_3` on 5 (`main_map_equals_main_alone_join_3`); `F_map`'s equals `main`'s F join in `join_3` on 0.
- **contains_word by answer** (`recompute.json` `contains_word`; the gold is Yes on 20 and No on 20). H alone answers Yes on 34 of
  40. `S_map` Yes 22, No 18; `main_map` Yes 13, No 27; `F_mapT` Yes 39 (and one "Yes,"); `S_mapT` Yes 40; `F_procrustes` Yes 7, No
  13 of 20. So the two task-format conditions answer Yes to every item, and 19 and 20 right of 40 is the rate of that constant
  answer. `F_map`'s answer is "The" alone on 34 of 40 (its text starts with "The" on 38); `F_shuffled`'s on 18 of 20. `F_mapT` is
  right by the lenient read and wrong by the strict one on 14 contains_word items: it writes "Yes" and a newline, with no closing
  quote. That is 14 of its 15-item strict deficit against `S_mapT` there (5 against 20); the 15th is the "Yes,".
- **Edit tasks, related text** (`recompute.json` `sentence_words_edit_tasks`: texts before the first quote that hold a word of 4 or
  more letters of the item's sentence, of the 160 edit-task items): H alone 158, `F_map` 39, `S_map` 71, `main_map` 53, `F_mapT` 78,
  `S_mapT` 91; `F_shuffled` 0 and `F_procrustes` 51 of 80. In `dist_1` the no-map joins on this host held such a word in 1 (F) and 3
  (S) of the 160 (`results/dist_1/recompute.json`). Every mapped condition on the 200 items gets 0 ins_word and 0 sub_word items
  right, where H alone gets 6 and 5 of 40; on del_word `F_mapT` gets 4, `S_mapT` 2, H alone 1.
- **Printed readings (frozen;** `steps.summary`**):** `map_reading` "not readable: the map does not pass F's skill directions
  (layers 8, 9, 12, 13, 14)"; `map_reading_task_format`, under "maps fitted with the tasks' prompt format in the fit text (dev
  prompts, no labels)", "it does not"; `shuffled` "the shuffled map gives nothing"; one note, "S_map is below the host alone: the map
  loses fidelity, and the skill part is read with that stated", which carries the task-format label and so is printed for `S_mapT`
  (its interval ends at −0.015); for `S_map` the interval reaches 0 and the note is not printed. The rule
  (`steps.results.map.rules.skill`), against `main`'s skill part 0.445: "carries" when F − S through a map set has its interval above
  0 and is at least half of it; "it does not" when it is below a quarter of it or its interval holds 0; else "partly"; "it does not"
  prints as "not readable" when fewer than 3/4 of the layers where F's difference from S is not 0 have c ≥ 0.5 and r ≥ 0.5.
  The rule was frozen in the job code and NOTES_join.md at `8729b1975` (11:54:19Z), 86 s before the EC2 launch; GRAFT step 20
  before the launch (`f40de874a`) held no rule. The rule has no fidelity condition, and r has a floor but no ceiling
  [corrected 2026-11-11, AUDIT c §8.13].
- **Samples** (`recompute.json` `samples`; `decodes.jsonl` stores no probabilities). `published:contains_word:003598`, `Is there a
  " into " in " John walked into his bedroom. "? Answer: "`, gold `Yes`: H alone `Yes"` (right); `F_map` `The "`; `S_map` and
  `main_map` `No"` (wrong); `F_mapT` `Yes` and a newline (right by the lenient read, wrong by the strict one); `S_mapT` `Yes"`
  (right); `F_shuffled` `The"`. `published:del_word:009539` (delete " they " in " And they lived happily ever after. "; gold ` And
  lived happily ever after.`): H alone ` they lived happily. "` (wrong); `F_map` `The" "The" "The" …`; `main_map` `They" (or "them"
  is a group of people`; `S_mapT` ` and they lived happy. "`; `F_procrustes` `And then they lived happily ever`.
  `published:sub_word:011037` (substitute " the " with " welcome " in " She went to tell the news to her mom. "): `S_map` and
  `main_map` both `the" is the word that is used to describe the`; `F_mapT` `She went to the. "`.
- **Readings (the coordinator's; one run, 200 word-task items):**
  1. The frozen rule's sentences are negative; by AUDIT c §8.9 they do not count as a test of whether a linear map carries F's
     skill into stage 1's end, because the maps fail their identity pair [corrected 2026-11-11, coordinator, after AUDIT c §8.9].
     The question-fitted maps read "not readable"
     (at five layers under half of F's difference from S lies in the directions that hold 99% of `main`'s variance on the fit
     prompts; there the map is not fitted, and at four of the five it passes that difference with 2.0 to 2.6 times its gain on
     `main`'s rows; `steps.results.map.layers` `coverage`, `ridge_pass`) [corrected 2026-11-11, AUDIT c §8.11], the task-format maps
     "it does not", and the shuffled control gives nothing.
  2. The replace form fails on fidelity before the skill is in question. `main`'s own writes through the maps carry no skill, yet
     they lower H from 0.170 to 0.105 (−0.065, −0.12 to −0.01) and change the text on 194 of 200 items; every mapped condition on
     the 200 items loses the host's own right answers on ins_word and sub_word. S, whose writes on `main` change 26 of 200 texts,
     changes 192 of 200 through the question-fitted maps (165 through the task-format maps) on the matched rows. After the host's
     norm, at the first step and averaged over layers, the mapped writes of S and `main` differ from the host's own write by 1.00
     times its size through the question-fitted maps and 0.42 through the task-format maps, against 0.60 for F's whole correction on
     `main`. The relative errors before the norm are 0.56 and 0.21; the 0.21 is largely in-sample, because each word task's few-shot
     lines are in the task-format fit text (`results/audit_2026-11-11c/audit_map1.json` `fidelity_after_norm`,
     `texts_differ_from_alone`; `results/audit_2026-11-11c/audit_dist1.json` `hosts.main.texts_differ_from_alone`) [corrected
     2026-11-11, AUDIT c §8.10].
  3. F through the question-fitted maps reads 0.000, as F through the shuffled map does, and on contains_word both write "The" in
     place of Yes or No. These maps cover under half of F's difference from S at layers 8, 9, 12, 13, 14 and scale it by more than
     twice their gain on `main`'s rows at 9 and 11 to 14; 12, 13 and 14 are three of the last four layers, where `join_4` put about
     two thirds of the gain.
  4. The task-format maps fit the task prompts better (0.209) (largely in-sample: each word task's few-shot lines, about four fifths
     of a prompt's bytes, are identical in its 25 of the 300 dev fit prompts and its 40 of the 200 test prompts; the error on the
     item's own rows was not recorded) [corrected 2026-11-11, AUDIT c §8.12] and pass F's difference at 14 of 16 layers, and F
     through them is still not above S through them: −0.065 by the strict rule, +0.005 by the lenient one. On contains_word both
     answer Yes to nearly every item, so neither score there reads a skill.
  5. The maps move the joined text from unrelated strings (`dist_1`: a sentence word of 4 or more letters in 1 and 3 of 160
     edit-task texts) to text that partly follows the item (39 to 91 of 160; H alone 158). A linear map recovers part of the
     coordinates, not enough for the host to edit with.
  6. What follows: `GRAFT.md` first steps, 21 (`diff_1`): the form of the connection changes from replacing the host's writes to
     adding only F's difference from S to them.
- **Limits:** one run; one host; one site (attention outputs before the norm, at every matched row and all 16 layers, replace form);
  one fit size (300 question prompts, plus 300 dev prompts for the task-format maps); c and r measured at the first step's deciding
  row only; λ at the grid's low edge (1e-6, the lowest tried) on 6 of 16 layers for each map set (moving to 1e-6 from 1e-5 lowers
  the held-out error by at most 0.17%, so the edge does not limit the fit; `results/audit_2026-11-11c/audit_map1.json`
  `fit.lambda_edge_effect`) [corrected 2026-11-11, AUDIT c §8.15]; `main_map` replaces every row while `F_map` and `S_map` replace
  only the matched rows (review N1), so its fidelity number is for a larger row set (the matched rows are 96% of rows, and `S_map`
  on them shows the same failure: 192 of 200 texts changed and the same post-norm error by layer;
  `results/audit_2026-11-11c/audit_map1.json` `fidelity_after_norm`) [corrected 2026-11-11, AUDIT c §8.15]; `F_shuffled` and
  `F_procrustes` on 100 items; the strict rule hides that `F_mapT` answers contains_word without the closing quote, so both reads
  are stated, and in the two task-format conditions contains_word is at the constant-answer rate.

## 2026-11-11, the third independent audit (`srows_1`, `dist_1`, `map_1`): every headline number recomputes equal; `srows_1` holds as written; `dist_1`'s headline holds with two wrong sentences and a weight-distance reading that says more than the norm can; `map_1`'s skill verdicts do not count as a test of a linear map, because the maps fail their identity pair

- **Who and how:** Claude Opus 5.5 (the commit's attribution), a different model from the coordinator. No model run. Every number
  was recomputed from the stored per-item rows (local copies of S3 `results/bytegraft/join/{srows_1,dist_1,map_1,join_3,join_4}/out/`,
  each checked against S3 by ETag; the gold file `bank/smoke_7/season_1/published.jsonl`, MD5 equal to S3); every text was re-scored
  from text and gold, never from the stored flag; own bootstraps, 10,000 draws within task, seed 20261111; job code read at the
  launch commits `68bd16ab2` and `8729b1975`. Report `AUDIT_2026-11-11c.md`; scripts and outputs
  `results/audit_2026-11-11c/audit_<run>.{py,json}`; commit `e506bec05`, merged `2b2a7a521`. The 15 sentences of its §8 are
  corrected in place above, in `GRAFT.md` and in `HANDOFF.md`, each tagged `[corrected 2026-11-11, AUDIT c §8.<n>]`; before each
  was applied, its number was read from the evidence key it cites (all 15 matched). Not checked by the audit (its own list): the
  first-token accuracies; known answer 22; EC2 launch times; which tensors carry the weight distance; the S3 weight files against
  the hub's sha256; the papers cited in step 21.
- **Its first line, verbatim:** "Of the three runs, `srows_1` holds as written; `dist_1`'s headline holds, but "the nearest earlier
  public checkpoint" and "every earlier public checkpoint" are wrong (3 of 267 branches were tried) and the weight-distance reading
  says more than a Frobenius norm can; `map_1`'s skill verdicts do not count as a test of a linear map, because the map fails its
  identity pair (`main`'s own writes through it change 194 of 200 texts). Every headline number recomputes equal from the rows."
- **Re-scoring:** 0 of 800 `srows_1` strict flags differ from the re-scored ones; 0 at every `dist_1` host, where the strict and
  lenient reads agree everywhere; 0 of 1,400 `map_1` flags. `map_1`'s host-alone texts equal `dist_1`'s on 200 of 200.
- **WRONG** (a number or a sentence must change):
  - `dist_1`, title and reading 1: "the nearest earlier public checkpoint"; by the model card's account the 24 public stage-2
    checkpoints of ingredient 3 lie between stage 1's end and `main` (§8.5).
  - `GRAFT.md` "State of the evidence" (i): "unrelated text at every earlier public checkpoint"; three of the 267 branches other than
    `main` were tried (§8.4).
  - `map_1`, reading 1: "F's difference from S lies outside what they transmit at five layers". The qualifier measures coverage of
    `main`'s variance on the fit prompts, and at four of the five layers the map passes F's difference with 2.0 to 2.6 times its
    gain on `main`'s rows (§8.11).
  - `map_1`, title: the maps do not reproduce the host (`main`'s own writes through them change 194 of 200 texts), so "does not
    carry F's skill" says more than the run can (§8.9).
- **WEAKER** (the result carries less than the text said):
  - `srows_1`, reading 1: the +0.020 is contains_word alone (`S_rows` answers Yes on 35 of 40, O on 15, gold 20); on the four edit
    tasks `S_rows` and O are each right on 16 of 160. In size the control pushes harder than F did, not less: a median 1.21 of
    `deciding`'s landed size at the first step (layers 1 to 15), 1.45 summed over layers at every step (§8.1). Limits: the 0.0 gap at
    layer 0 is the target's; the landed sizes differ by up to 0.0005, the bisection's tolerance (§8.2).
  - `dist_1`: `main`'s step count, and so 0.988, 0.502 and 0.098, rests on one sentence of the model card (§8.3). The relative
    Frobenius distance counts changes of scale, which OLMo-2's norms make irrelevant to the function for q_proj, k_proj, v_proj with
    o_proj, and up_proj with down_proj; the activations say how far apart the two are (`main`'s attention output, through S, lands
    a median 1.85 times the host's own write away from it at layer 0 of the first step, against 0.046 on `main`), and so do the texts
    (stage 1's end alone writes `main` alone's text on 62 of 200) (§8.6). Known answers 17 to 20 pass for any loaded model of this
    shape; that each host is the named checkpoint rests on the snapshot path, shard ETags that differ per revision, equal config and
    tokenizer files, and each host's own accuracy (§8.7). Reading 3 is consistent with the run, not tested by it; the "unrelated
    text" counts hold against a null from another item's sentence (1 and 2, 40 and 32) (§8.8).
  - `map_1`: no positive control fired on the real models and the maps fail their identity pair, so by CLAUDE.md, Instruments 4,
    the skill readout does not count as a test of whether a linear map carries F's skill. On the four edit tasks F and S through the
    question-fitted maps are each right on 0 of 160 (the host alone 12), so the skill part sits at the instrument's floor, and the
    −0.120 is contains_word (§8.9). The fidelity failure after the host's norm is 1.00 and 0.42 of the host's own write, against
    0.60 for F's whole correction on `main`; the task-format maps' 0.21 is largely in-sample, because each word task's few-shot lines
    are in their fit text (§8.10, §8.12). The rule was frozen in the job code 86 s before the launch, and GRAFT step 20 held none
    (§8.13). Gate 23 cannot detect a transposed map, a map applied in the wrong direction or a fault in the byte-donor path (§8.14).
    The λ edge does not limit the fit; the matched rows are 96% of rows and `S_map` on them fails as `main_map` does (§8.15).
- **Controls that could not have failed, or could fail only one way** (its §5): `srows_1`'s band (fails only
  through saturation; the largest share at any layer is 7.4%); `dist_1`'s known answers 17 and 19 (no registered failing input) and
  17 to 20 together (they pass for any loaded model of this shape); `dist_1`'s skill part at the earlier hosts (both joins at 0,
  interval [0, 0]); `map_1`'s qualifier (r has a floor and no ceiling); `map_1`'s fidelity note (printed, not gated); `map_1`'s gate
  23 (the identity is symmetric). Quantities defined after the runs: the "unrelated text" counts (`dist_1`) and the "partly follows"
  counts (`map_1`, reading 5); the audit's nulls from another item's sentence support both. Read on different item sets:
  `F_shuffled` and `F_procrustes` (100 items) against the others (200), with H alone on the same 100 beside them.
- **What follows:**
  - (a) `GRAFT.md` G4 and "State of the evidence" (i) now say that `map_1` does not count as a test of whether a linear map carries
    the skill.
  - (b) Two rules added to `GRAFT.md` "How we size work": a known answer is listed with the input that makes it fail, and one that
    any loaded model passes is called a code check; a rule is written into `GRAFT.md` before launch, not only into the job code.
  - (c) `GRAFT.md` first steps, 21 (`diff_1`), amended before launch after the audit's §6 and the pre-launch review: a no-map
    baseline at H; a control per map from another item of the same task; a positive control per map on the real models
    (`transport_cosine`); R read on the same 200 items as the maps; the four edit tasks as the deciding quantity, contains_word
    printed apart; the fresh items named (`pair_1`'s 80 edit-task items).

## 2026-11-11, `diff_1`: by the frozen rule every map reads "not readable", because the rule's reference failed (the difference form on `main` with no map read −0.025 on the edit tasks by the strict rule and +0.225 by the lenient one, both under the 0.25 line); exploratory: the map built from the two unembedding matrices (`U`) raises stage 1's end on the four edit tasks from 0.075 to 0.281 (one of five map conditions and a no-map baseline read at once, chosen after the run) [corrected 2026-11-11, AUDIT d §8.2] with no item broken, above the no-map baseline and above the same map on another item's difference; the published vocabulary map (`Upts`) and the weight difference (`wdiff`) take the host to 0.000

- **Run:** `results/bytegraft/join/diff_1` (STATUS `exit=0`, S3 time 15:19:17Z; `out/metrics.json` `status` "ok",
  `steps.{models,items,known_answers,plan,diff_hook,diff_main,diff_host,diff_fit,progress,results,summary}`; `out/decodes.jsonl`
  2,400 rows), `bytegraft_join` at `233ccc46c` (branch `research/bytegraft-tails`; `out/args.json` `PG_GIT_SHA` `233ccc46c391`),
  instance `i-02a8204af420885d7`, g6e.2xlarge, launched 14:10:50Z (EC2, read-only), first heartbeat 14:11:32Z. Plan and frozen
  rule: `GRAFT.md` first steps, 21, as amended before launch. Reviewed before launch (`review_2026-11-11_diff1.md`, at `a80a0c783`:
  no W finding; C1 and C2 fixed at `b5c1a06df`), then the round after AUDIT c §6 (`233ccc46c`; `NOTES_join.md` on the tails
  branch, "diff_1"). Items (`steps.items`): `join_3`'s 200 word-task items, the same as `map_1`'s; the other-item controls on
  `map_1`'s 100-item subset (asserted equal to its `F_shuffled` items). `main`'s phase 482.8 s (`diff_main.seconds`), the fits
  265.4 s (`diff_fit.seconds`), the decodes at H 2,646.8 s (`progress.seconds`); GPU peak 35.08 GB (`progress.memory`).
- **A defect in the stored rows.** The weight-difference arm decodes the modified host through the alone path, so its rows carry the
  condition label `O`. Host `main`: 400 `O` rows; in file order the first 200 are `main` alone and the 200 after the `dF_id` block
  are `wdiff` at `main`. Host H: its 200 `O` rows are `wdiff` at H; H alone's rows are not in the file. The job decoded H alone and
  checked it against `map_1`'s stored rows (known answer 27), and wrote only the joined conditions and `wdiff` for this host
  (`run_diff`, `bytegraft_join.py` at `233ccc46c`). So H alone is read from `map_1`'s `decodes.jsonl` (host
  `stage1-step1907359-tokens4001B`, condition `O`). Read this way, every per-condition mean and count equals `steps.summary`
  (`accuracy_host`, `accuracy_main`, `counts_host`, `counts_main`) and every difference's mean equals `steps.results.diff.differences`
  (`results/diff_1/recompute.json`, which splits the rows by file order). The fix goes into the next build.
- **Conditions.** At H, after the host's own `post_attention_layernorm`, at the deciding rows (the last prompt row and every
  generated row, among the rows both parses match), the host's landed write gets + T d with d = n_S(F's attention output) − n_S(S's),
  n_S S's post-attention norm (equal to `main`'s, asserted with its epsilon): `dF_idH` (T = identity, no map), `dF_act`, `dF_E`,
  `dF_U`, `dF_Upts` at all 16 layers and `dF_U_late` (`U` at layers 12 to 15) on the 200 items; `dF_act_other`, `dF_E_other`,
  `dF_U_other`, `dF_Upts_other` (the same map on d taken from `join_3`'s other item of the same task) on the subset; `wdiff`, H with
  W_H + (W_F − W_S) in every body tensor, no donor, on the 200. At `main` on the 200: `main` alone, `dF_id` (the difference form,
  T = identity), `wdiff` at `main` (asserted equal to F's body grafted into `main`, phase 1's "F's body in O"). Maps (row form, d R):
  `act`, per-layer ridge from `main`'s landed attention writes to H's on `map_1`'s task-format fit text (300 question and 300 dev
  prompts); `E`, least squares from `main`'s token-embedding rows to H's; `U`, the map that makes H's unembedding with its final-norm
  gain read T d as `main`'s reads d, scaled by ρ; `Upts` (Emb2Emb), least squares from `main`'s unembedding rows, taken as points, to
  H's.
- **Known answers passed** (`steps.summary.gates`, 18): `main`'s 1 to 6; 24, `main` alone reproduces `join_3`'s stored texts on the
  200; 25, the whole landed change added after the norm gives `srows_1`'s stored `deciding` texts on 20 items (`diff_hook.differ`
  empty, no near-tie); 26 and 31, `main` and H restored exactly after the weight-difference arm (state roots); 17 to 20 for H (code
  checks: they pass for any loaded model of this shape); 27, H alone reproduces `map_1`'s stored texts on the 200; 28, each map fitted
  `main` → `main` is the identity on its held-out rows (worst 8.4e-7 for `act`, 1.7e-9 for the vocabulary maps,
  `diff_fit.self_heldout_error`; for `E`, `U` and `Upts` a code check); 29, S as both donors gives H alone's tokens; 30, the random
  norms (no random control ran).
- **Fits** (`steps.diff_fit`). `act` (`diff_fit.act`): held-out relative error of the ridge 0.375 to 0.645 by layer, identity 1.21
  to 1.90, mean predictor 0.706 to 0.934; no λ at a grid edge; coverage of d in the directions holding 99% of `main`'s centered fit
  variance 0.815 to 0.927 at every layer; ‖d R‖ / ‖d‖ 0.445 (layer 15) to 3.14 (layer 1). Vocabulary fits (`tokens`) on 90,316 token
  rows, held out on 10,036: `E` 0.859 against the mean predictor's 0.984 and a shuffled fit's 0.995; `U` 0.561 against 0.665 and
  0.673; `Upts` 0.631 against 0.747 and 0.755. ρ = 0.949 (`rho`). Embedding and unembedding are not tied in either model (both
  100,352 × 2,048; `tied_and_shapes`).
- **Agreement of the maps** (`steps.results.diff.agreement`, the 200 first-step deciding rows). Mean cosine between mapped skill
  parts: `U` with `Upts` 0.59 to 0.90 by layer; every other pair −0.02 to 0.22 (`act` with `U` and with `Upts` 0.14 to 0.22 at layers
  12 to 15). Size of T d over H's own landed write: `act` 0.47 to 1.26, `E` 0.12 to 0.44, `U` 0.22 to 0.95 (largest at layer 15),
  `Upts` 0.13 to 1.08; d over `main`'s own landed write 0.26 to 0.81.
- **The positive control** (`steps.summary.transport_cosine`; 195 consecutive item pairs within a task; the mean cosine between T
  applied to `main`'s own difference of landed writes and H's own difference, over the layers the map acts at): identity 0.001 (the
  floor; every layer between −0.002 and 0.011), `act` 0.331, `E` 0.057, `U` 0.096, `Upts` 0.090, `U_late` 0.249; all below 0.5. By
  layer (`steps.results.diff.transport.per_layer`) `U` reads 0.006 to 0.066 at layers 0 to 10 and 0.19 to 0.29 at 11 to 15.
- **Whole items right** (strict means and intervals: `steps.summary.accuracy_host`, `accuracy_main`; right counts, the lenient read,
  Yes and No: `results/diff_1/recompute.json` `conditions`). Edit tasks: del_word, ins_word, sub_word, swap_word, 40 each (20 on the
  subset), mean of the four task means. contains_word is printed apart and enters no sentence.

| host | condition | items | edit tasks, strict, right per task | edit mean, strict (interval) | edit mean, lenient | contains_word right; Yes, No | stopped at end of text |
|---|---|---|---|---|---|---|---|
| H | H alone (`map_1`'s rows) | 200 | 1, 6, 5, 0 | 0.075 (0.0375 to 0.119) | 0.075 | 22; 34, 6 | 0 |
| H | `dF_idH` (no map) | 200 | 0, 3, 4, 0 | 0.044 (0.019 to 0.075) | 0.044 | 22; 38, 2 | 4 |
| H | `dF_act` | 200 | 4, 3, 7, 1 | 0.094 (0.056 to 0.1375) | 0.094 | 21; 38, 1 | 1 |
| H | `dF_E` | 200 | 2, 9, 8, 0 | 0.119 (0.075 to 0.169) | 0.119 | 23; 37, 3 | 0 |
| H | `dF_U` | 200 | 14, 13, 17, 1 | 0.281 (0.225 to 0.344) | 0.281 | 26; 34, 6 | 1 |
| H | `dF_U_late` (layers 12 to 15) | 200 | 12, 15, 14, 2 | 0.269 (0.2125 to 0.331) | 0.269 | 24; 36, 4 | 1 |
| H | `dF_Upts` | 200 | 0, 0, 0, 0 | 0.000 | 0.000 | 6 (lenient 7); 18, 4 | 2 |
| H | `wdiff` at H | 200 | 0, 0, 0, 0 | 0.000 | 0.000 | 0; 0, 0 | 0 |
| H | H alone on the subset | 100 | 0, 3, 4, 0 | 0.0875 | 0.0875 | 10 | 0 |
| H | `dF_act_other` | 100 | 0, 0, 1, 0 | 0.0125 | 0.0125 | 8; 18, 0 | 0 |
| H | `dF_E_other` | 100 | 0, 5, 3, 0 | 0.100 | 0.100 | 10; 18, 2 | 0 |
| H | `dF_U_other` | 100 | 0, 3, 3, 0 | 0.075 | 0.075 | 6; 14, 6 | 1 |
| H | `dF_Upts_other` | 100 | 0, 0, 1, 0 | 0.0125 | 0.0125 | 2; 12, 1 | 1 |
| `main` | `main` alone | 200 | 1, 5, 10, 0 | 0.100 (0.05 to 0.15) | 0.100 | 19; 15, 25 | 0 |
| `main` | `dF_id` (no map) | 200 | 7, 1, 4, 0 | 0.075 (0.0375 to 0.1125) | 0.325 (26, 10, 14, 2) | 0 (lenient 25); 35, 5 | 93 |
| `main` | `wdiff` at `main` | 200 | 13, 10, 19, 6 | 0.300 (0.2375 to 0.369) | 0.300 | 19; 0, 39 | 69 |

  Paired differences on the edit tasks (mean of task means; strict, with the job's intervals, `steps.results.diff.differences`;
  fixed and broken from `recompute.json` `differences_edit_tasks`; strict equals lenient for every pair at H): `dF_U` − H alone
  +0.206 (0.150 to 0.263), 33 fixed, 0 broken; `dF_U_late` − H alone +0.194 (0.1375 to 0.256), 31 and 0; `dF_U` − `dF_idH` +0.2375
  (0.181 to 0.300); `dF_U_late` − `dF_idH` +0.225 (0.1625 to 0.2875); `dF_U` − `dF_U_other` on the subset's 80 edit items +0.2375
  (0.150 to 0.325), 19 and 0; `dF_U_late` − `dF_U_other` +0.1875 (0.100 to 0.275), 15 and 0; `dF_U_other` − H alone −0.0125 (−0.0625
  to +0.0375); `dF_U` − `dF_U_late` +0.0125 (−0.031 to +0.056, this file's draws; 7 and 5). `dF_E` − H alone +0.044 (0.0125 to
  0.081), 7 and 0; `dF_E` − `dF_idH` +0.075 (0.031 to 0.125); `dF_E` − `dF_E_other` +0.025 (−0.025 to +0.075). `dF_act` − H alone
  +0.019 (−0.025 to +0.069), 9 and 6; `dF_act` − `dF_idH` +0.050 (0.006 to 0.100); `dF_act` − `dF_act_other` +0.0875 (0.0375 to
  0.150). `dF_idH` − H alone −0.031 (−0.0625 to 0.0), 1 and 6. `dF_Upts` − H alone −0.075 (−0.119 to −0.0375), 0 and 12. `wdiff` at H
  − H alone −0.075 (−0.119 to −0.0375), 0 and 12, every one of the 200 texts changed. At `main`: R = `dF_id` − `main` alone −0.025
  (−0.094 to +0.0375) strict, +0.225 (0.144 to 0.306) lenient (per task, lenient: +0.625, +0.125, +0.100, +0.050;
  `steps.summary.diff_sentences.R`); Rw = `wdiff` − `main` alone +0.200 (0.125 to 0.281), 38 fixed and 6 broken on the edit tasks.
- **Printed readings (frozen;** `steps.summary.diff_sentences`**):** every map and the no-map baseline "not readable: the difference
  form does not carry the skill on main" (R below 0.25 by the strict rule; by the lenient rule R is 0.225, also below 0.25, so the
  same sentence follows and "the scoring rules disagree" is not printed); `wdiff` "it does not" (Rw +0.200 with its interval above
  0, and `wdiff` at H − H alone −0.075, below Rw/4).
- **For G4's distance axis** (`steps.results.diff.host_facts.tensors`, summarized by kind in `recompute.json` `tensor_kinds`). Every
  weight matrix of the 16 layers (q, k, v, o, gate, up, down; 112 tensors) has a cosine between −0.0019 and +0.0019 between `main`
  and H, and H's Frobenius norm is 0.37 to 0.65 of `main`'s (median 0.53). The norm gains point the same way (q_norm and k_norm
  cosines 0.58 to 0.93, the two sublayer norms 0.93 to 0.995; positive vectors, so a high cosine says little). The relative distance
  1.106 recomputes from these numbers: it is the distance of nearly orthogonal matrices of which H's is about half the size, not a
  small change, and not a change of scale alone (AUDIT c §2 had asked whether it could be one). Nor is it a change of basis: a
  permutation or rotation of the residual stream would make the embedding and unembedding fits exact, and they explain about 24%
  (`E`, held-out 0.859 against the mean row's 0.984) and 29% (`U`, 0.561 against 0.665) of the variance around the mean. So H
  behaves as a separately trained network with `main`'s architecture and tokenizer; it is not shown to be an earlier point of
  `main`'s run, and 0.988 of `main`'s steps is a label, not a distance (`steps.diff_fit.tokens`; AUDIT d §4) [corrected 2026-11-11,
  AUDIT d §8.3]. S's write on H at the first step lands 1.46 to 3.15 times the host's own write by layer (1.85 at layer 0;
  `host_facts.s_landed_over_own_first_step`).
- **Samples** (`recompute.json` `samples`; `decodes.jsonl` stores no probabilities). `published:del_word:009539` (delete " they "
  in " And they lived happily ever after. "; gold ` And lived happily ever after.`): H alone ` they lived happily. "` (wrong);
  `dF_idH` ` They lived happily ever after. "` (wrong); `dF_U` and `dF_U_late` ` And lived happily ever after. "` (right); `dF_U_other`
  ` and lived happily ever after. "` (wrong by the capital letter); `dF_E` ` And they lived happily. "`; `dF_act` ` And lived happily
  ever. "`; `dF_Upts` `Produto, 1. "`; `wdiff` at H ` I can be. " I can be, "`. `published:del_word:009364` (gold ` Who are? â €Bob
  was so surprised!`): `dF_U` ` Who are you? Bob was so surprised! "` (wrong). On `main`, `published:del_word:009948` (delete " to "
  in " The brave little girl smiled to herself. "): `main` alone ` The brave little girl smiled to herself` (wrong); `dF_id` ` The
  brave little girl smiled herself.` and end of text (right by the lenient read, wrong by the strict one); `wdiff` at `main` ` The
  brave little girl smiled. "` (wrong).
- **Readings (the coordinator's; one run, 160 edit items):**
  1. By the frozen rule the run is not readable: its reference failed. On `main`, the difference form with no map does part of the
     edits by the lenient rule (del_word 26 of 40 against `main` alone's 1) and loses them by the strict rule (7 of 40), because the
     joined `main` ends the text before the closing quote on 93 of 200 items; R is −0.025 strict and +0.225 lenient, and the line,
     0.25, came from `dist_1`'s replace-form join, never from the difference form. The rule stands as the headline. What follows
     lies outside the frozen rule, which printed no sentence for any map. It was chosen after the run from five map conditions and a
     no-map baseline read at once, and it counts only if the named fresh read (`GRAFT.md` first steps, 22, rule (i)) holds
     (`steps.summary.diff_sentences.maps`; `map_line` at `233ccc46c`) [corrected 2026-11-11, AUDIT d §8.1].
  2. Exploratory: the map built from the two unembedding matrices and the final norm's gain (`U`; no forward pass except the scalar
     ρ) raises H on the edit tasks from 0.075 to 0.281 (one of five map conditions and a no-map baseline read at once, chosen after
     the run) [corrected 2026-11-11, AUDIT d §8.2] (+0.206, 0.150 to 0.263) with no item broken. It is above the no-map baseline
     (+0.2375) and above the same map applied to another item's difference (+0.2375 on the subset), which leaves H where it was
     (−0.0125, interval through 0). A write of the same size (per-layer ratio to `dF_U`'s 1.00, 0.86 to 1.18) from another item of
     the task never makes H write that item's words (0 of 80 texts) and leaves H's text unchanged on 48 of 80. The 33 fixes are real
     edits (median edit distance 9 from H alone's answer to the gold; 1 within one character;
     `results/audit_2026-11-11d/audit_diff1.json` `sizes.dF_U_other_over_dF_U_first_step`, `other_item_control_edit`,
     `dF_U_fixed_summary`) [corrected 2026-11-11, AUDIT d §8.2]. Layers 12 to 15 alone give 0.269 (`dF_U` − `dF_U_late` +0.0125,
     interval through 0). Layers 12 to 15 also hold 80% of what `dF_U` writes at the first step (84% over all steps; layer 15 alone
     49%), so leaving out layers 0 to 11 removes about a fifth of the write; this does not show that the late layers do the work
     rather than that the write is mostly late (`results/audit_2026-11-11d/audit_diff1.json` `sizes.dF_U`) [corrected 2026-11-11,
     AUDIT d §8.6]. The published vocabulary form (`Upts`, Emb2Emb) takes H to 0.000 and breaks 12 of its 12 right edit items, as
     the weight difference does; the embedding map (+0.044, not above its other-item control) and the activation-fitted ridge map
     (+0.019, interval through 0) give little.
  3. What `U` is: the least-squares map for which H's unembedding (times its final norm's gain) reads T d as `main`'s reads d. On
     held-out tokens it reproduces `main`'s rows with relative error 0.561 against 0.665 for the mean row, so it explains about 29%
     of the variance around the mean, and H reads T d as `main` reads d only in part (`steps.diff_fit.tokens.U`) [corrected
     2026-11-11, AUDIT d §8.5]. Its `transport_cosine` is 0.096 (0.19 to 0.29 at layers 11 to 15, near 0 below), so it does not
     carry `main`'s own write differences onto H's; it carries what the unembedding reads. With the gain unchanged when the early
     fifth of the write is left out [corrected 2026-11-11, AUDIT d §8.6], the simplest account is that the join adds the direct
     effect of F's skill difference on the token logits, read through `main`'s unembedding: a hidden-state form of proxy tuning
     (2401.08565), which research pass 8 did not find published in hidden-state form. The account is untested; step 22 tests it.
  4. Level: 0.281 at H against 0.300 for F's body in `main`'s shell (`wdiff` at `main`) and about 0.60 for F's attention writes in
     `main` (every matched row, `dist_1`, 96 of 160; the deciding rows only, `srows_1`'s `deciding`, 95 of 160).
  5. For G4: `main`'s and H's weight matrices are nearly orthogonal and the identity map's transport is 0.001, so H does not share
     `main`'s coordinates in the body; the weight-difference arm breaks H: its texts are degenerate (19 distinct answers over the
     160 edit items, " I can" repeated; contains_word answered "I" on 35 of 40; `results/audit_2026-11-11d/audit_diff1.json`
     `texts.wdiff_H`). Adding F − S, a difference made in `main`'s weights, to weights uncorrelated with `main`'s is not a transfer
     between related checkpoints, so 2503.20110's setting does not apply [corrected 2026-11-11, AUDIT d §8.7].
  6. What follows: `GRAFT.md` first steps, 22 (`diff_2`).
- **Limits:** one run; one host; 160 edit items, decoded before; the frozen rule's headline is "not readable"; the positive control
  (`transport_cosine`) was built for a negative result and says nothing about the gain; `dF_U_late` has no other-item control of its
  own (it is read against `dF_U_other`); the decodes' label defect (above); no random-direction control ran; the agreement and
  transport records are at the first step's rows only. The other-item control writes at the newest row on 78% of steps (`dF_U` 98%;
  4.0 rows per step against 5.2); at the step where each of 15 checkable fixes first departs from H alone, it wrote there on 14.
  `Upts`, at a similar size and a cosine of 0.59 with `U` at layer 15, destroys H (`results/audit_2026-11-11d/audit_diff1.json`
  `other_item_writes`, `sizes`) [corrected 2026-11-11, AUDIT d §8.9].

## 2026-11-11, the fourth independent audit (`diff_1`): every number recomputes equal; the frozen rule prints "not readable" as written and as coded; the exploratory `U` gain at stage 1's end holds against leak, baseline and size checks but lies outside the rule and was chosen from five maps; the weights do not support stage 1's end as an earlier point of `main`'s run

- **Who and how:** Claude Opus 5.5 (the commit's attribution), a different model from the coordinator. No model run. Every number
  was recomputed from the stored per-item rows (local copies of S3 `results/bytegraft/join/diff_1/out/`, `metrics.json` and
  `args.json` equal to their ETags by MD5, `decodes.jsonl` equal to its ETag; `map_1`'s and `join_3`'s decodes, `join_3`'s metrics for
  the other-item pairs, the gold bank); every text was re-scored from text and gold; own bootstraps, 10,000 draws within task, seed
  20261111; job code read at `233ccc46c` and `bytegraft_lib._decide`. Report `AUDIT_2026-11-11d.md`; script and output
  `results/audit_2026-11-11d/audit_diff1.{py,json}`; commit `a1ad9e879`, merged `4a07246ab`. The 9 corrections of its §8 are applied
  in place above, in `GRAFT.md` and in `HANDOFF.md`, each tagged `[corrected 2026-11-11, AUDIT d §8.<n>]` (§8.4 at its 11 places);
  before each was applied, its number was read from the evidence key it cites (all 9 matched). Not checked by the audit (its own list):
  the EC2 launch time (the job's own start is 14:17:53Z, `args.json` `utc`); the hub's sha256 of the weight files; the papers cited
  (2503.20110, 2503.21073, 2401.08565); the learning rate and weight decay of OLMo-2-0425-1B's stage 2.
- **Its first line, in short:** the frozen rule prints "not readable" for every map, as written and as coded; the exploratory `U` gain
  at H (edit tasks 0.075 to 0.281, 33 fixed, 0 broken) recomputes exactly, and no leak, unclean baseline or size effect explains it
  away; but the weights do not support H as an earlier point of `main`'s run (all 112 weight matrices uncorrelated with `main`'s; the
  embedding fit's held-out error 0.859 against the mean row's 0.984), so every sentence that calls H "0.988 of `main`'s steps" or
  reads distance along one run must change.
- **Re-scoring:** no stored strict flag differs from the re-scored one, in the 2,400 rows or in H alone's 200 from `map_1`. Reading by
  file order is right: the first `main` `O` block equals `join_3`'s `O` texts on 200 of 200, and H's `O` rows equal H alone's on 0.
  Every row of the `diff_1` table and every listed difference recomputes equal (the audit's intervals within 0.013 of the job's).
- **What held:** the rule and the code agree and were committed before the launch (rule `862d52680` at 14:05:10Z, code `233ccc46c`
  at 14:09:04Z); the comparison with H alone is clean (known answer 27); no leak (the donors never read a gold byte; nothing is
  teacher-forced; the other-item pairs are `join_3`'s); the same-size other-item write gives no gain and never makes H write the
  other item's words; the 33 fixes are real edits; size alone does not give the gain (the no-map baseline writes larger vectors and
  gives −0.031; `Upts` at a similar size destroys H).
- **WRONG** (a sentence must change):
  - `diff_1` reading 1: "exploratory by the rule's own terms"; the rule printed no map sentence, so the positive reading lies outside
    it, chosen after the run (§8.1).
  - Every place that calls H "0.988 of `main`'s steps" or reads the earlier hosts as distance along `main`'s run: by its weights H is
    not on `main`'s run as stored (§8.4, 11 places; the ladder's sentence replaced).
  - `diff_1` reading 5 and G4: "as 2503.20110 §4.2 found at 7B"; the weight-difference arm breaks H (19 distinct answers over the
    160 edit items), and adding F − S to weights uncorrelated with `main`'s is not that paper's setting (§8.7).
- **WEAKER** (the result carries less than the text said):
  - Selection: the 0.281 is the best of five map conditions and a no-map baseline read at once, chosen after the run (§8.2); G4's
    "carries part of the skill" used the rule's positive word (§8.8).
  - The weights' consequence: no permutation or rotation of the residual stream relates the two models, since the embedding and
    unembedding fits explain about 24% and 29% of the variance around the mean; H behaves as a separately trained network (§8.3).
    Which public statement is wrong (branch name, model card or a shared run) is not settled; a weights-only job on the three stage-1
    checkpoints and `main` would settle it without a GPU (its §4).
  - `U`'s description: H reads T d as `main` reads d only in part (§8.5). "Layers 12 to 15 give nearly all the gain": those layers
    hold 80% of what `dF_U` writes (layer 15 alone 49%), so the result shows that the early fifth has no measurable effect, not that
    the late layers do the work (§8.6).
  - The other-item control writes at the newest row on 78% of steps against 98% for `dF_U`; at the step where each of 15 checkable
    fixes first departs from H alone it wrote there on 14 (§8.9).
- **Controls that could not have failed, or could fail only one way:** the `transport_cosine` line has never been reached on a real
  pair (largest 0.331, identity 0.001), so a "does not" for any map would print "not readable" (its §7.6, advice).
- **Its advice on step 22 (advice on a plan, not an audit result; its §7):** rule (i)'s "partly" mixes a small gain with a gain whose
  other-item control fails; layers 0 to 11 carry 16 to 20% of `dF_U`'s write, so "use of the early writes" has little room to print
  and its absence is low power; a positive (`dF_U` − P1H) could be the last MLP reacting to the layer-15 write, which a layer-15-only
  P1H would separate; with 160 items a held 0 still allows a body part of about 30%, so print (P1H − H alone) / (`dF_U` − H alone)
  with its interval; rule (iii) cannot separate vocabulary from coordinates when H already shares no linear relation with `main`, so
  read run B as two more networks with the same tokenizer and run the weights-only cosines first; the transport line should be
  calibrated on a pair whose answer is known; a fresh read on 80 items settles the selection question only, and the fresh items share
  every word task's few-shot template, so they are fresh in items, not in format.
- **What follows:** (a) GRAFT "State of the evidence" names the stage-1 checkpoint as a separately trained network by its weights,
  with the open question beside it; (b) one rule added to "How we size work": a host is described by a measured relation to the
  donor's base, not by its branch name or step count; (c) the coordinator's reading note under step 22 (`a9e55dd63`) takes up the
  advice; `diff_2`'s two runs were already on GPUs when the audit was applied, and their rules are not changed.

## 2026-11-11, `diff_2`: `diff_1`'s gain holds on 80 fresh edit items (0.075 to 0.263, following the item), and it is an output-level effect: the same vectors written once to the final norm's input, with nothing written inside the host's body, give the same accuracy (0.294 against 0.281), and proxy tuning on the donors' body outputs through `main`'s readout reaches the same level (0.269); the same map carries the gain into two more separately trained networks (+0.225, +0.175), and a rotation fitted on activations carries part of it (+0.150)

- **Runs:** both from `bytegraft_join` at `988d97f76` (branch `research/bytegraft-tails`; `out/args.json` `PG_GIT_SHA`
  `988d97f7674d`). Run A: `results/bytegraft/join/diff_2a` (STATUS `exit=0`, S3 time 17:15:21Z), instance `i-03436e139adfb57d4`,
  g6e.2xlarge, launched 16:16:39Z (EC2, read-only), first heartbeat 16:17:35Z; decodes 2,634.6 s (`progress.seconds`), GPU peak 31.35
  GB. Run B: `results/bytegraft/join/diff_2b` (STATUS `exit=0`, 17:12:06Z), instance `i-0c7448074039020c5`, g6e.4xlarge, launched
  16:18:30Z, first heartbeat 16:20:08Z; the 50% and 10% hosts 557.8 s and 570.1 s, the rotation fits 345.3 s, the rotation decodes
  949.7 s; GPU peak 36.59 GB. Plan and rules: `GRAFT.md` first steps, 22, with its two dated additions (the amendment after the
  pre-launch review, and the note on how the sentences are read, written before any number was opened). Reviewed before launch
  (`review_2026-11-11_diff2.md`, at `f1a51b89a`: W1, P1 is not `dF_U`'s matched direct-path control, so P1H was added; W2, the
  rotation maps' sentence built from `diff_1`'s amended rule; both fixed at `988d97f76`). The stored rows now carry their true
  condition and host, and in run A a `set` field ("fresh" or "diff_1 items"); no (host, set, condition, item) occurs twice. `dF_U` on
  `diff_1`'s 200 items is `diff_1`'s stored rows (known answer 32 re-decodes 20 of them and reproduces all 20 texts), as is `dF_idH`
  at H in run B (known answer 38). Recomputation: `results/diff_2/recompute.json`, from both runs' rows and `diff_1`'s.
- **Known answers passed:** run A 14 (`steps.summary.gates`): `main`'s 1 to 6; H's 17 and 18 (code checks); 27, H alone reproduces
  `map_1`'s stored texts; 32, `dF_U` reproduces `diff_1`'s stored texts (4 items per task); 33, 34, 36 and 37, P1, P2, P1H and P1H
  early with S as both donors give H alone's tokens. Run B 16: `main`'s 1 to 6; 38, `diff_1`'s stored `dF_idH` rows are the 200
  items; for each of the 50% host, the 10% host and H, 17 and 18 (code checks); 35, each earlier host alone reproduces `dist_1`'s
  stored texts; 27 for H.
- **Conditions.** Run A, host H (stage 1's end). Fresh set: `pair_1`'s fresh items of the five word tasks (100; 80 edit items decide,
  20 contains_word printed apart; none of `diff_1`'s 200): H alone, `dF_U`, `dF_U_late`, `dF_idH`, and `dF_U_other` with pairs drawn
  inside the fresh set by `join_3`'s rule (all 100 pairs from the fresh set, `steps.diff2_setup.fresh_pairs`). On `diff_1`'s 200: P1,
  `main`'s unembedding read of d (through `main`'s final-norm gain), summed over the 16 layers and added to H's logits at the
  deciding rows; P2, `main`'s final norm and unembedding applied to F's and to S's last body state at the deciding row, their
  difference added to H's logits; P1H, the same vectors `dF_U` writes (Σ over the 16 layers of ρ·T·d) added once to H's final-norm
  input at the deciding rows, with nothing written inside the body; P1H early, the same over layers 0 to 11; `dF_U_early` (`U` at
  layers 0 to 11) and `dF_U_15` (`U` at layer 15 only). Run B: `dF_U` and its other-item control (on the 100-item subset) at the 50%
  host (`stage1-step970000-tokens2035B`) and the 10% host (`stage1-step190000-tokens399B`), each with its own `U` fit and ρ; at H,
  `dF_proc` (per-layer orthogonal Procrustes between `main`'s and H's landed attention writes, task-format fit text) and `dF_Eproc`
  (orthogonal Procrustes with one scale between the token-embedding rows), each with its other-item control.
- **Fresh read** (run A, `steps.results.diff2.accuracy`, `differences`; right counts from `recompute.json` `conditions`; 80 edit
  items, 20 per task; strict equals lenient): H alone 6 of 80 (0, 3, 3, 0 per edit task; 0.075); `dF_U` 21 (2, 10, 8, 1; 0.263);
  `dF_U_late` 21 (2, 7, 9, 3; 0.263); `dF_idH` 4 (0.050); `dF_U_other` 7 (0.0875). `dF_U` − H alone +0.1875 (0.100 to 0.275), 16 fixed,
  1 broken; `dF_U` − `dF_U_other` +0.175 (0.0875 to 0.2625) (0.100 to 0.2625 with independent task draws, AUDIT h2); `dF_U_other` − H
  alone +0.0125 (−0.025 to +0.0625); `dF_U_late` − H alone
  +0.1875 (0.100 to 0.275); `dF_idH` − H alone −0.025 (−0.0875 to +0.0375).
- **The direct path** (run A, on `diff_1`'s 160 edit items; strict, lenient beside where it differs):

| condition | edit tasks, strict, right per task | edit mean, strict | edit mean, lenient | condition − H alone (interval), fixed and broken | stopped at end of text (of 200) |
|---|---|---|---|---|---|
| H alone | 1, 6, 5, 0 | 0.075 | 0.075 | | 0 |
| `dF_U` (`diff_1`'s rows) | 14, 13, 17, 1 | 0.281 | 0.281 | +0.206 (0.150 to 0.2625), 33 and 0 | 1 |
| P1H (the same vectors at the final norm's input) | 13, 14, 16, 4 | 0.294 | 0.294 | +0.219 (0.162 to 0.281), 36 and 1 | 18 |
| P2 (proxy tuning on body outputs) | 9, 16, 15, 3 | 0.269 | 0.275 | +0.194 (0.1125 to 0.269), 37 and 6 | 39 |
| P1 (`main`'s readout of d) | 7, 3, 11, 2 | 0.144 | 0.1625 | +0.069 (0.0 to 0.131), 20 and 9 | 33 |
| `dF_U_early` (layers 0 to 11) | 2, 8, 7, 0 | 0.106 | 0.106 | +0.031 (0.0 to 0.0625), 6 and 1 | 0 |
| P1H early | 3, 7, 5, 0 | 0.094 | 0.094 | +0.019 (−0.0125 to +0.050), 5 and 2 | 0 |
| `dF_U_15` (layer 15 only) | 2, 6, 9, 0 | 0.106 | 0.106 | +0.031 (0.0 to 0.069), 6 and 1 | 0 |

  `dF_U` − P1H −0.0125 (−0.075 to +0.050), 15 items right only with `dF_U` and 17 only with P1H; the two texts are equal on 58 of 200
  items and both are right on 30 edit items. Item by item the direct write's answer equals `dF_U`'s on 58 of the 160 edit items
  (`dF_U` and its late-layer part: 110), so the two reach the same accuracy through partly different outputs: the body adds no
  accuracy that is shown (room for about a quarter of the gain), and it changes what is written
  (`results/audit_2026-11-11e/audit_diff23.json` `differences` "A:dF_U - A:P1H", "A:dF_U - A:dF_U_late") [corrected 2026-11-11,
  AUDIT e §8.10]. `dF_U` − P2 +0.0125 (−0.056 to +0.081); over the 200 items P2 fixes 53 and breaks 14
  against H alone. `dF_U` − P1 +0.1375 (0.0625 to 0.2125) strict, +0.119 (0.0375 to 0.200) lenient. `dF_U_early` − P1H early
  +0.0125 (−0.019 to +0.044). The share P1H gives, (P1H − H alone) / (`dF_U` − H alone), is 1.06 (0.76 to 1.46, 2,000 paired draws
  within task; `recompute.json` `share_P1H`), so the body's share of the gain, beyond the direct write, is at most about a quarter by
  this interval. At the first step's deciding row the cosine between H's logit change under `dF_U` and P1's added logits has mean
  0.806 (quartiles 0.759, 0.903, 0.948; `dF_U_late` 0.801; `steps.summary.logit_account`).
- **Two more hosts** (run B, `steps.results.diff2.hosts`; 160 edit items; strict equals lenient). 50% host: alone 6 of 160 (0, 4, 2,
  0; 0.0375); `dF_U` 42 (10, 17, 13, 2; 0.263), +0.225 (0.169 to 0.281), 37 fixed, 1 broken; − its other-item control +0.2375 (0.150 to
  0.3375) on the subset's 80; the control − alone 0.000 (−0.0375 to +0.0375). 10% host: alone 4 (0, 3, 1, 0; 0.025); `dF_U` 32 (9, 9,
  11, 3; 0.200), +0.175 (0.119 to 0.231), 29 and 1; − other-item +0.175 (0.0875 to 0.250); the control − alone −0.0125 (−0.0625 to
  +0.025). Each host's own `U` fit (`u_map.tokens.U`): held-out error 0.562 and 0.566 against the mean row's 0.665 (H: 0.561); `E`
  0.851 and 0.853 against 0.984 and 0.992; ρ 0.808 and 0.874 (H 0.949). By their weights
  (`steps.diff2_host_<revision>.facts.tensors`, `recompute.json` `hosts_weights`): every one of the 112 weight matrices has a cosine
  with `main`'s between −0.0015 and +0.0025 (50%) and between −0.0013 and +0.0054 (10%), norm ratios 0.67 to 1.04 and 0.82 to 1.18;
  relative distances 1.325 and 1.431. So both are, like H, separately trained networks relative to `main` by their weights. How the
  three stage-1 checkpoints relate to each other was not measured.
- **Rotation maps at H** (run B, `steps.results.diff2.rotation`; 160 edit items; strict equals lenient). `dF_proc` 36 of 160 (11, 12,
  12, 1; 0.225): − H alone +0.150 (0.094 to 0.2125), 25 fixed, 1 broken; − its other-item control +0.175 (0.100 to 0.2625); − no map
  +0.181 (0.119 to 0.250); its control − H alone −0.0125 (−0.075 to +0.050). `dF_proc` − `dF_U` −0.056 (−0.1125 to 0.0, this file's
  draws, not in either job; 6 items right only with `dF_proc`, 15 only with `dF_U`). `dF_Eproc` 17 of 160 (0.106): − H alone +0.031
  (0.006 to 0.0625); − its control +0.0125 (−0.025 to +0.050). Fits (`steps.diff2_rotation_fit`): `proc` held-out relative error 0.62 to
  1.08 by layer against the identity's 1.21 to 1.90; `Eproc` 0.912 against the mean row's 0.984. Transport cosines
  (`steps.summary.transport_cosine`): `proc` 0.268, `Eproc` 0.057, identity 0.001.
- **Printed readings (frozen;** run A `steps.summary.sentences`, run B `distance_sentences`, `rotation_sentences`**):** fresh read
  "holds" (and the `dF_U_late` note "holds"); "a direct write to the final norm accounts for it"; "no use of the early writes beyond
  their direct effect is shown"; "proxy tuning in main's readout does not reach it"; "proxy tuning on body outputs reaches it"; both
  earlier hosts "reaches"; `dF_proc` "carries; above no map; follows the item"; `dF_Eproc` "not readable: this map does not carry
  main's own differences into H's" (its +0.031 is below 0.052, and its transport cosine below 0.5).
- **contains_word** (printed apart; Yes, No): fresh set, H alone 17, 3; `dF_U` 15, 5. On `diff_1`'s items, H alone 34, 6; P1 39, 1;
  P2 11, 28; P1H 37, 3. 50% host alone 32, 8, with `dF_U` 23, 17; 10% host alone 7, 33, with `dF_U` 4, 35.
- **Samples** (`recompute.json` `samples`; no probabilities stored). Fresh `published:del_word:009188` (delete " cat " in " The cat
  was very sad. "; gold ` The was very sad.`): H alone, `dF_U_other` and `dF_idH` ` The cat was very sad` (wrong); `dF_U` ` The was
  very sad. "` (right). Fresh `published:del_word:009106` (delete " say "): `dF_U` ` Sara and Tom say they are sorry` (wrong).
  `published:del_word:009821` (delete " The " in " The store is big and open. "): `dF_U`, P1H and P2 ` store is big and open. "`
  (right); P1 ` store is big and big. "`; H alone ` The store is open. "`. `published:del_word:009539`: `dF_U` right; P1H ` and lived.
  "`, P1 and P2 ` And lived. "` (wrong). At the 10% host the same item: alone ` And they lived happily ever after` (wrong), `dF_U` ` And
  lived happily ever after. "` (right). `published:del_word:009948`: `dF_proc` ` The brave little girl smiled herself. "` (right, as
  `dF_U`; H alone ` to herself. "`).
- **Readings (the coordinator's; one run each; with step 22's reading note applied):**
  1. `diff_1`'s gain was not selection among five maps: on 80 fresh edit items `dF_U` raises H by +0.1875 (0.100 to 0.275), about its
     first size (+0.206), 16 fixed and 1 broken, and it follows the item (+0.175 over the same map on another fresh item's
     difference, which leaves H where it was).
  2. It is an output-level effect. The same vectors written once to the final norm's input, with nothing written inside the body,
     give the same accuracy (P1H 0.294 against `dF_U`'s 0.281; difference −0.0125, −0.075 to +0.050). The body is not shown to take
     part: the share P1H gives is 1.06 (0.76 to 1.46), so a body share of about a quarter of the gain is not excluded. Proxy tuning on
     the donors' body outputs through `main`'s final norm and unembedding, which needs no map into H, reaches the same level (P2
     0.269; − `dF_U` −0.0125 through 0), though it ends the text before the closing quote on 39 of 200 items. So on this pair the
     join into a separately trained network is an output-level addition (P1H); a token-readout form of proxy tuning (`P2`) reaches
     the same accuracy, and the published byte-level form was not run [corrected 2026-11-11, AUDIT e §8.9]. Proxy tuning across
     tokenizers through a
     byte interface is published (2506.14123 §4.4: Llama-3.1-8B with Olmo2-1B-Instruct and Olmo2-1B as expert and anti-expert, GSM8K
     55.3 alone and 76.6 proxy-tuned; found by the owner's check after this run, missed by research passes 1 to 8). What `diff_2` adds
     is narrow: the expert pair is a byte-level model and its own earlier checkpoint (F and S), read through a token model's final
     norm and unembedding, on word editing; a new use of a published method, not a new method.
  3. P1, `main`'s unembedding read of the attention-write differences added straight to H's logits, does not reach it (0.144), while
     the same differences mapped by `U` and passed once through H's own final norm and unembedding (P1H) do. Its added logits point
     mostly the same way as `dF_U`'s logit change (cosine 0.806). What this shows: reading d through `main`'s unembedding and adding
     it at fixed scale is not enough here, while passing `U`'s mapped vectors through H's final norm, which scales them with H's own
     state, is; and P1 often ends the text early (33 of 200). What it does not show: which of the two differences (the scaling by H's
     norm or the direction, mean cosine 0.806) matters, or anything about H's body.
  4. Layer 15 alone gives +0.031 (0.0 to 0.069), though it holds about half of what `dF_U` writes (AUDIT d), and layers 0 to 11 give
     +0.031 as well, while the 16 layers give +0.206 and their summed vectors at the final norm +0.219. The gain is not proportional
     to the size written at one layer.
  5. The same map carries the gain into two more networks with the same tokenizer (+0.225 at the 50% host, +0.175 at the 10% host,
     each following the item), as a logit-level addition predicts: the host needs only the shared vocabulary. These are two more
     networks, not points on a distance axis (step 22's reading note).
  6. A rotation fitted on activations (`dF_proc`) also carries (+0.150, above no map, follows the item); it reads 0.056 below `U`, an
     interval reaching 0. Whether its gain is a direct write too was not tested; step 23's run at H, which would have tested it, is not
     run (the coordinator's decision after the owner's question, `GRAFT.md` first steps, 23).
  7. Never tested anywhere, `main` included: whether a host's body takes part in the original join (AUDIT §8.9 on `heads_1`; `join_4`
     put about two thirds of the gain in the deciding rows' last four layers). Step 23 tests it.
- **Limits:** one run each; 80 fresh items (20 per task); the direct-path test's power (its interval leaves room for a body share of
  about a quarter); P1 and P2 end the text early on 33 and 39 of 200 items, which the strict rule scores wrong; no direct-path control
  for layer 15 alone or for `dF_proc`; the three hosts are public checkpoints named as one stage-1 run, and their relation to each
  other was not measured; the fresh items share each word task's few-shot template with `diff_1`'s items, so they are fresh in items,
  not in format.

## 2026-11-11, `diff_3` Run M: on `main` the replace-form join at the deciding rows (0.594 on the edit tasks) is +0.331 above a direct write of the same landed changes to the final norm's input (0.263): about two thirds of the gain come through `main`'s own layers; the writes at layers 0 to 11 have no direct effect and still carry +0.156; the join is +0.3375 above proxy tuning on body outputs (0.256) on the same items and donors (a token-readout form, not the published byte-level form; the donor alone reads 0.631 against the join's 0.594) [corrected 2026-11-11, AUDIT e §8.4]

- **Run:** `results/bytegraft/join/diff_3m` (STATUS `exit=0`, S3 time 18:27:56Z; `out/metrics.json` `status` "ok"), `bytegraft_join`
  at `659f07276` (branch `research/bytegraft-tails`; `out/args.json` `PG_GIT_SHA` `659f0727655b`), instance `i-0dda763a078e9bc38`,
  g6e.2xlarge, launched 17:52:22Z (EC2, read-only), first heartbeat 17:53:01Z; decodes 1,324.8 s (`progress.seconds`), GPU peak
  23.05 GB. Plan and rule: `GRAFT.md` first steps, 23 (rule (m), the `P2` addition, the fourth line, the two reading points settled
  before launch); Run H was not run then. Reviewed before launch (`review_2026-11-11_diff3m.md`: 0 W, 0 C, 5 N). The three joins
  (`deciding`, `deciding_early`, `deciding_late`) are `join_4`'s stored rows; known answer 40 re-decodes 20 items of each and
  reproduces all 20 texts. Recomputation: `results/diff_3/recompute.json` (diff_3m's rows and `join_4`'s).
- **Known answers passed** (`steps.summary.gates`, 16): `main`'s 1 to 6; 13, `deciding_late` and `deciding_early` together equal
  `deciding`; 14, the empty row set gives `main`'s tokens; 24, `main` alone reproduces `join_3`'s stored texts; 40, each join
  reproduces `join_4`'s stored texts; 41, PD, PD early and PD late with `main`'s own writes as the donor's give `main` alone's tokens;
  44, P2 with S as both donors gives `main` alone's tokens. 41 and 44 add exact zeros and check plumbing only (review N3).
- **Conditions** (host `main`, the 200 word-task items): `main` alone; the replace-form join at the deciding rows (F's attention
  writes at the last prompt row and every generated row; `join_4`'s `deciding`) and its parts at layers 0 to 11 and 12 to 15; their
  direct-write controls PD, PD early, PD late: the same landed changes, Σ over the layer set of n(F's write) − n(`main`'s own write) at
  the deciding rows, `main`'s own write taken from its unmodified forward, added once to the final norm's input with nothing written
  inside the body; P2, `main`'s logits plus `main`'s final norm and unembedding applied to F's last body state minus S's at the
  deciding rows. "The body" in (m) covers every change `main`'s layers make because of the writes, at carried rows every head's
  output is F's, so attention takes part only at uncarried deciding rows and, for the early and late parts, at the layers left
  untouched [corrected 2026-11-11, AUDIT e §8.13].
- **Whole items right** (`steps.results.diff3.accuracy`, `counts`; right counts from `recompute.json` `conditions`; edit tasks del,
  ins, sub, swap, 40 each; strict equals lenient for every condition):

| condition | edit tasks, right per task | edit mean | − `main` alone (interval), fixed and broken on the edit tasks | stopped at end of text (of 200) |
|---|---|---|---|---|
| `main` alone | 1, 5, 10, 0 | 0.100 | | 0 |
| join at the deciding rows | 23, 28, 29, 15 | 0.594 | +0.494 (0.406 to 0.575), 81 and 2 | 0 |
| its direct-write control PD | 13, 9, 14, 6 | 0.263 | +0.1625 (0.081 to 0.244), 36 and 10 | 38 |
| join at layers 0 to 11 | 8, 15, 15, 2 | 0.250 | +0.150 (0.0875 to 0.2125), 29 and 5 | 0 |
| its control PD early | 1, 7, 7, 0 | 0.094 | −0.006 (−0.044 to +0.031), 3 and 4 | 0 |
| join at layers 12 to 15 | 17, 22, 24, 12 | 0.469 | +0.369 (0.2875 to 0.456), 61 and 2 | 0 |
| its control PD late | 15, 7, 19, 4 | 0.281 | +0.181 (0.100 to 0.2625), 38 and 9 | 32 |
| P2 (proxy tuning on body outputs) | 9, 13, 14, 5 | 0.256 | +0.156 (0.0875 to 0.225), 32 and 7 | 62 |

  Join − control (`steps.results.diff3.differences`): all layers +0.331 (0.250 to 0.4125), 57 items right only with the join and 4
  only with PD; layers 0 to 11 +0.156 (0.0875 to 0.225), 31 and 6; layers 12 to 15 +0.1875 (0.106 to 0.275), 40 and 10. Join − P2
  +0.3375 (0.2625 to 0.4125), 58 and 4. Texts equal between the join and PD on 54 of 200 items, between `deciding_early` and PD early
  on 80 (`steps.results.diff3.sentences.<join>.texts_equal_join_control`).
- **End of text.** PD, PD late and P2 end the text before any closing quote on 38, 32 and 62 of 200 items, all of them edit items;
  the joins on none. Every one of those texts is wrong by the strict rule and also by the lenient rule (`recompute.json`
  `of_those_right_lenient` 0 for each), so the strict and lenient means are equal, and the end-of-text stops do not account for any
  of the gap to the join: a text that stops early here is not a right answer missing its quote.
- **Printed readings (frozen;** `steps.summary.sentences`**):** join at the deciding rows "the body takes part; share 0.329 (0.171 to
  0.481)"; layers 0 to 11 "the body takes part; share −0.042 (−0.353 to 0.211)" (−0.318 to 0.176); layers 12 to 15 "the body takes
  part; share 0.492 (0.292 to 0.689)" (0.303 to 0.683), both with independent task draws (AUDIT h2); P2 "the join on main is above
  proxy tuning on body outputs". The share is (control − alone) / (join − alone), an
  interval of per-draw ratios (review N1).
- **Samples** (`recompute.json` `samples`; no probabilities stored). `published:del_word:009539` (delete " they " in " And they lived
  happily ever after. "; gold ` And lived happily ever after.`): `main` alone ` And they lived happily ever after` (wrong); the join `
  And lived happily ever after. "` (right); PD ` And lived. lived. lived. lived.` (wrong); P2 ` And lived. "` and end of text (wrong).
  `published:del_word:009948` (delete " to " in " The brave little girl smiled to herself. "): `main` alone and PD early ` The brave
  little girl smiled to herself` (wrong); the join at layers 0 to 11 ` The brave little girl smiled herself. "` (right).
- **Readings (the coordinator's; one run, 160 edit items):**
  1. On shared coordinates the join is more than an output-level effect. A direct write of the same landed changes gives about a third
     of the gain (share 0.329, 0.171 to 0.481; 0.182 to 0.468 with independent task draws, AUDIT h2); the rest, +0.331, comes from
     `main`'s own layers acting on the writes. The writes at
     layers 0 to 11 have no direct effect (PD early −0.006 against `main` alone) and still carry +0.156 through the later layers.
  2. The join is above `P2`, a token readout of the donors' body states through `main`'s final norm and unembedding (0.594 against
     0.256); `P2` is not proxy tuning's published byte-level form (2506.14123 §4.4), which was not run. The donor alone reads 0.631
     (join − F −0.0375, −0.106 to +0.031; the join's answer equals F's on 104 of 160 edit items): the join brings `main` to the
     donor's level and is not shown above it [corrected 2026-11-11, AUDIT e §8.3]. Set beside it: proxy tuning's own tables use
     token-model experts and report no activation join (2401.08565, 2506.14123 Table 8); CMAP (2402.14811 §6) reaches the
     fine-tune's level by patching heads on a one-token answer and, as far as it was read (pass 6, §6 only), reports no comparison
     with a logit-level combination and no direct-path split. Not found in the passes; never "first".
  3. Five output-level levels lie between 0.256 and 0.294 (PD and P2 on `main`; `dF_U`, P1H and P2 at H); others of the same family
     read 0.200 (10% host) and 0.225 (`dF_proc`). As gains over each host alone, from different baselines (0.025 to 0.100) and
     different forms, they read +0.150 to +0.225 with intervals of about ±0.07, so equal sizes are not shown
     (`results/audit_2026-11-11e/audit_diff23.json` `output_level_side_by_side`) [corrected 2026-11-11, AUDIT e §8.11]. What does
     not cross into a separately trained network is the part that needs the host's layers.
  4. What follows: `GRAFT.md` first steps, 24 (`diff_3` Run H, run now as the first job of a new line).
- **Limits:** one run; the joins' rows come from `join_4` (re-decoded on 20 items each); the direct path is defined with `main`'s
  own writes from its unmodified forward; PD, PD late and P2 often end the text early (38, 32, 62 of 200), which both rules score
  wrong and which, here, is not a hidden right answer; 160 items; the share's interval is a percentile of ratios and is wide where
  the denominator is small (layers 0 to 11). Where the join is right and PD wrong (57 edit items), PD stops early on 15, loops on 2
  and writes another answer on 40 (18 shorter than the gold, 16 longer, 23 of its length; 19 begin like the join's answer); counting
  the 15 early stops as right would leave 42 against 4 (`results/audit_2026-11-11e/audit_diff23.json` `failure_kinds`,
  `control_lengths`) [corrected 2026-11-11, AUDIT e §8.14].

## 2026-11-11, the fifth independent audit (`diff_2` runs A and B, `diff_3` Run M): every number recomputes from the stored rows and every printed sentence follows from a rule frozen before its launch; "the join on `main` is above the published method" does not count anywhere it is written: the proxy tuning arm (`P2`) is a token-readout form, and the donor alone reads 101 of 160 against the join's 95

- **Who and how:** Claude Opus 5.5 (the commit's attribution), a different model from the coordinator. No model run. Every number was
  recomputed from per-item rows (local copies of S3 `results/bytegraft/join/{diff_2a,diff_2b,diff_3m}/out/`, each file equal to its
  ETag, plus the stored rows they read: `diff_1`, `map_1`, `join_3`, `join_4`); texts re-scored from text and gold; own bootstraps,
  10,000 draws within task, seed 20261111; code read at `988d97f76` and `659f07276`. Report `AUDIT_2026-11-11e.md`; script and output
  `results/audit_2026-11-11e/audit_diff23.{py,json}`; commit `980e6f5ea`, merged `73591d14f`. `diff_3h` was not read. The 14
  corrections of its §8 are applied in place above, in `GRAFT.md`, in `HANDOFF.md` and in `meta/META.md`, each tagged `[corrected
  2026-11-11, AUDIT e §8.<n>]`; before each was applied its number was read from the evidence it cites (all 14 matched). Not checked
  by the audit: EC2 launch times; the papers' full texts except 2506.14123 §4.3, §4.4 and B.3; whether `main`'s next-byte distribution
  is close to S's.
- **What held:** no stored strict flag differs from the re-scored one; every row of both entries' tables and every listed difference
  recomputes; every printed sentence came from a rule committed before its launch (its §5 table: rule and code commits before each
  launch; the step 22 reading note came after `diff_2`'s launch, as it says, and changed no threshold).
- **WRONG** (a sentence must change): the eight places that say the join on `main` is above the published method or more than proxy
  tuning (§8.1 to §8.8). What was measured: the join brings `main` to the donor's level (0.594 against F alone's 0.631; join − F
  −0.0375, −0.106 to +0.031; the join's answer equals F's on 104 of 160 edit items), and `P2` is `main`'s token head applied to the byte
  models' body states, not the published byte-level form (2506.14123 §4.4), which was not run. The split that holds is the direct-write
  one: at carried rows every head's output is F's, so the about two thirds of the gain that the direct write does not give come from
  `main`'s MLP blocks reading F's attention outputs (§8.1, §8.12, §8.13).
- **WEAKER:** "is proxy tuning" for `diff_2`'s output-level part (§8.9: the part is shown by P1H; a token-readout form reaches the same
  accuracy; the published form was not run); at H the direct write and `dF_U` agree item by item on 58 of 160 edit answers, so "the body
  adds no accuracy that is shown", not "takes no part" (§8.10); "the output-level part has the same size everywhere" is removed as a
  finding (§8.11: five levels between 0.256 and 0.294, others at 0.200 and 0.225, gains from different baselines with intervals of about
  ±0.07); the coordinator's own correction above (m) went too far once ("host + F − S is about F" assumes `main` and S agree at the
  output, which was not measured; §8.12); where the join is right and PD wrong, PD stops early on 15 of 57 items, so termination
  explains a part of that cell, not the gap (§8.14).
- **Readings made after the numbers** (its §5): `diff_1`'s `U` (chosen from five maps, then held on fresh items); `diff_2` reading 2's
  "is proxy tuning"; `diff_3` reading 2's "above the published output-level method"; reading 3's "same size everywhere"; the
  re-ordering of "State of the evidence" into published and not; G4's distance quantity. Across the three runs, 38 condition reads and
  21 frozen sentences.
- **Its advice (§7; advice on plans, not an audit result).** On rule (h) for Run H: quote (arm − its direct-write control) with its
  interval for every arm, also where the arm's sentence is "does not" (on `main` the early writes acted only through the body);
  `dF_proc`
  at layers 0 to 11 has no other-item control; a "does not" from a rotation that fits no better than the mean row says nothing about H's
  body; quote (control − H alone) beside any "the body takes part". The coordinator's reading note under step 24 takes these up, written
  while Run H was on a GPU and before its numbers were opened. On the planned arm `PT` (proxy tuning with the byte experts): it
  would be a
  token-candidate approximation of the published method, not the method; it needs five known answers, the last an expected value on
  `main` set before unblinding; its name should say "approximation" unless checked against an exact byte-level implementation. `PT` was
  not built: the coordinator's decision note under step 24 (`NOTES_join.md` on the tails branch, "PT, not built": the exact byte
  probability sums over 2^(n−1) boundary paths, and the single-parse approximation costs about 400 GPU-minutes at 32 candidates).
- **What follows:** (a) every sentence that called the join above proxy tuning now states what was measured; (b) one rule added to
  `GRAFT.md` "How we size work" and one line to `meta/META.md`'s research entry: a comparison sentence names the method's published form
  and the donor-alone number beside it; (c) the join line closes with Run H; the next line is step 25 (`chain_1`, the character edits).

## 2026-11-11, `chain_1` and `chain_2`: at 1B spelling, editing the letters and rebuilding the word do not compose; the chain reads 0.050 (F) and 0.006 (O) on the four character edits, below the direct route in F; printed "the chain is not above the direct route" for both

- **Runs:** `chain_1` (`bytegraft_chain` at `9b12e5844`, `i-06fa61be3b6dc7c0f`, launched 19:07:54Z) exited 1 at start without entering
  its environment; no result; relaunched as `chain_2`. `chain_2`: `results/bytegraft/chain/chain_2` (STATUS `exit=0`, S3 time
  19:26:29Z), `bytegraft_chain` at `37de9d2fd` (`out/args.json` `PG_GIT_SHA` `37de9d2fd317`), `i-02952bd929eba9f73`, g6e.4xlarge,
  launched 19:17:04Z. Plan and rule: `GRAFT.md` first steps, 25. Review `review_2026-11-11_chain1.md` (0 W, 1 C, 5 N). Items:
  `join_3`'s 160 character-edit items (ins, del, sub, swap char, 40 each), base models, the bank's four-shot formats. 5 known answers
  passed (`steps.summary.gates`). Recomputation: `results/chain_2/recompute.json`.
- **Numbers** (right of 160, per task ins, del, sub, swap; `steps.results.chain.<model>.right`, `.accuracy`; strict equals lenient):

| stage (input) | F | O |
|---|---|---|
| direct (the word) | 23 (10, 4, 9, 0), 0.144 | 6 (6, 0, 0, 0), 0.0375 |
| spell the word | 129, 0.806 | 100, 0.625 |
| edit the true letter sequence | 53 (15, 9, 20, 9), 0.331 | 16 (8, 2, 3, 3), 0.100 |
| rebuild the word from the true edited letters | 18 (0, 7, 4, 7), 0.1125 | 8 (0, 3, 2, 3), 0.050 |
| the chain (each stage on the previous stage's text) | 8 (0, 2, 4, 2), 0.050 | 1 (0, 0, 1, 0), 0.006 |

  Chain − direct (`chain_minus_direct`): F −0.094 (−0.1625 to −0.0375) (−0.150 to −0.0375 with independent task draws, AUDIT h2); O
  −0.031 (−0.0625 to 0.0). Weakest stage on true inputs
  (`weakest_stage`): rebuilding, for both. Of the chain's wrong answers, the unedited word: F 40 of 152 (7, 16, 4, 13), O 27 of 159
  (`chain_reverts_to_word`). Where the first error enters (`first_error`), F: spelling 31, editing 83, rebuilding 38; O: 60, 86, 13;
  counted by whether the text passed on equals the true sequence instead of by each stage's strict flag (review C1), the counts are the
  same.
- **Printed (frozen;** `steps.summary.sentences`**):** F and O "the chain is not above the direct route".
- **Reading:** at 1B the three procedures do not compose. Both models spell (0.81, 0.63); neither edits a sequence of letters (F 0.33,
  O 0.10), though F reads 0.63 on the same edits over words of a sentence (`join_3`), so the skill does not move to letter sequences;
  neither rebuilds a non-word from its letters (0.11, 0.05), and a quarter of F's wrong chain answers are the unedited word. The chain
  is below the one-step route in F. By step 25's rule the character-edit line closes. ToCAD (2502.08180 Tables 1 and 2) has the chain
  working at 8 to 9B instruction-tuned models, rebuilding at 0.64 to 0.69.
- **Limits:** one run; 160 items; four-shot prompts in the bank's formats; base models, no instruction tuning.

## 2026-11-11, `diff_3` Run H: at stage 1's end the rotation of attention writes works only as a direct write (`dF_proc` 0.225 against its direct-write control's 0.325); of three residual-stream rotations, the one at layer 11 raises H on the edit tasks from 0.075 to 0.194, +0.088 beyond a direct write of the same vectors, and is not shown to follow the item on 80 items; exploratory

- **Run:** `results/bytegraft/join/diff_3h` (STATUS `exit=0`, S3 time 19:49:39Z), `bytegraft_join` at `659f07276` (`out/args.json`
  `PG_GIT_SHA` `659f0727655b`), launched with the reviewer's command, `i-04ecee212db1df94c`, g6e.2xlarge, launched 18:34:32Z (EC2),
  first heartbeat 18:35:22Z; 75 minutes from launch to STATUS against the plan's 53 for the decodes (`steps.plan`); the decodes took
  54.4 (`progress.seconds`), the fits 6.2, start and loading the rest. Plan and rule: `GRAFT.md` steps 23 (rule (h)) and 24 (both
  reading notes written before the numbers were opened). Review `review_2026-11-11_diff3h.md`. 18 known answers passed. `dF_proc` is
  `diff_2b`'s stored rows (20 re-decoded equal). Host H, `join_3`'s 160 edit items (80 on the subset). Recomputation:
  `results/diff_3/recompute_h.json`.
- **Numbers** (right of 160 edit items, strict equals lenient; `steps.results.diff3.accuracy`, `differences`): H alone 12 (0.075).
  Attention-write rotation, all layers: `dF_proc` 36 (0.225), its direct-write control `P1H_proc` 52 (0.325); `dF_proc` − control
  −0.100 (−0.1625 to −0.031); the control − H alone +0.250 (0.181 to 0.319). Layers 0 to 11: 12 against 12. Residual rotations
  (arm, control): layer 5: 14, 13; layer 8: 17, 13 (arm − H alone +0.031, −0.006 to +0.069); layer 11: 31 (5, 13, 12, 1 per task;
  0.194), 17: arm − H alone +0.119 (0.069 to 0.169), 21 fixed and 2 broken; arm − control +0.0875 (0.0375 to 0.1375); control − H
  alone +0.031 (0.0 to 0.069); the two texts equal on 75 of 160. On the subset's 80: `dR_11` 13, `dR_11_other` 9, H alone 7; arm −
  other +0.050 (−0.025 to +0.1375) (−0.025 to +0.125 with independent task draws, AUDIT h2). Fits (`rotations`): held-out error 0.588,
  0.548, 0.534 at layers 5, 8, 11 against the mean
  predictor's 0.845, 0.845, 0.880. `transport_cosine` and its identity floor read exactly 0.0 at all three layers, which looks like a
  statistic that was not computed; not interpreted.
- **Printed (frozen;** `steps.summary.sentences`**):** `dF_proc` "carries; a direct write to the final norm accounts for it";
  `dF_proc_early` "does not"; `dR_5` and `dR_8` "does not; does not follow the item"; `dR_11` "carries; the body takes part; does not
  follow the item".
- **Reading:** the rotation of attention writes works only as a direct write, and written inside the body it does worse than written
  at the output. Of three residual-stream rotations, the one at layer 11 raises H by +0.119, +0.0875 of it beyond a direct write of the
  same vectors, with a control that does not harm the host; it is not shown to follow the item on 80 items (13 against 9), so by the
  rule it does not count as skill. One arm of five; exploratory. Step 23 froze the next step for this branch: one read on fresh items
  (step 26).
- **Limits:** one run; five arms read at once; the other-item control on 80 items only; `dF_proc`'s rows from `diff_2b`.

## 2026-11-11, `diff_4`: the layer-11 residual rotation does not hold on 80 fresh edit items (H alone 6, the arm 10; +0.050, 0.000 to +0.1125; −0.0125 to +0.1125 with independent task draws, the sentence "does not hold" in 50 of 50 seeds, AUDIT h2), and on the fresh items alone it is not shown to follow the item (+0.0625, 0.000 to +0.125); on the 160 items where it was picked it follows the item (31 against 15); the join line closes

- **Run:** `results/bytegraft/join/diff_4` (STATUS `exit=0`, S3 time 20:39:56Z), `bytegraft_join` at `ca2e32504` (`out/args.json`
  `PG_GIT_SHA` `ca2e32504055`), launched with `infra/aws_pg/launch/bytegraft/diff_4.sh`, `i-05ca0b9ba1324c0b9`, g6e.4xlarge, launched
  20:16:12Z (EC2), first heartbeat 20:16:55Z; 24 minutes from launch to STATUS against the plan's about 20; the decodes took 13.3
  (`progress.seconds`). Plan and rule: `GRAFT.md` step 26 with its reading line (`a01e7793b`, 20:15:52Z, before the launch). Review
  `review_2026-11-11_diff4.md`. 13 known answers passed, among them the layer-11 rotation's held-out error equal to Run H's (0.534)
  and H alone, `dR_11` and `PR_11` reproducing Run H's texts. On the 160 original items H alone, `dR_11` and `PR_11` are Run H's rows.
  Recomputation: `results/diff_4/recompute.json`.
- **Numbers** (right of the edit items, strict equals lenient; `steps.results.diff4.accuracy`, `differences`): 80 fresh items: H alone
  6, `dR_11` 10, `PR_11` 4, `dR_11_other` 5. `dR_11` − H alone +0.050 (0.000 to +0.1125; −0.0125 to +0.1125 with independent task
  draws, the sentence "does not hold" in 50 of 50 seeds, AUDIT h2; 6 fixed, 2 broken); `dR_11` − `PR_11` +0.075
  (+0.0125 to +0.1375), with `PR_11` − H alone −0.025 (−0.0625 to 0.000); `dR_11` − `dR_11_other`, which the job does not print,
  +0.0625 (0.000 to +0.125, the recomputation's draws; 6 fixed, 1 broken). 160 original items: `dR_11` 31, `dR_11_other` 15, +0.100
  (+0.044 to +0.156). Pooled 240: +0.0875 (+0.046 to +0.129). The rotation's `transport_cosine` at layer 11 is 0.308 against the
  identity's −0.003 (`steps.results.diff4.rotation`); Run H's stored 0.0 was a reporting defect, fixed in `ca2e32504`.
- **Printed (frozen;** `steps.summary.sentences`**):** "does not hold; the body takes part on fresh items; follows the item".
- **Reading:** the one positive arm of Run H does not hold on fresh items: 10 against 6 of 80, an interval that reaches 0. By step
  26's reading line the item sentence is decided on the fresh items alone, and there the interval reaches 0, so following the item is
  not shown; the printed "follows the item" is the pooled 240, carried by the 160 items where the arm was picked (31 against 15). The
  body sentence on fresh items rests partly on a control below the host alone (−0.025). An effect of this size cannot be told from
  nothing on 80 items and is too small to build on. By step 26's rule the join line is closed and nothing more is run on it.
- **Limits:** one run; 80 fresh items; one layer.

## 2026-11-11, `select_1`: with the evidence table and 60 scored sets each, two agents chose 16 heads that read 0.394 and 0.363 on the 160 test edit items, level with the gradient ranking (0.356) and above random search and a ridge-surrogate sampler, which had no table, at the same number of scored sets (0.144, 0.138); all 256 heads read 0.594 [AUDIT f §8.4, §8.5]

- **Runs:** code `a50067c6d` on the tails branch (`out/args.json` `PG_GIT_SHA` `a50067c6d84b` in all three runs). Plan and rule:
  `GRAFT.md` step 27 (`dc1e3fb50`, before the launch). Review `review_2026-11-11_select1.md` (of `6f20cf554`; W1, W2, C1 and C2 fixed
  in `a50067c6d`). The scoring service `results/bytegraft/bench/select_1`: `i-05a3e4687e4ae2d35`, g6e.2xlarge, launched 21:37:36Z
  (EC2), first heartbeat 21:38:14Z, references written 22:01:02Z, first request 22:01:51Z, `stop.json` 22:19:37Z, STATUS `exit=0`
  22:19:43Z (S3 times); requests and responses in `results/bytegraft/bench/select_1_requests/`. The final read in two parts,
  `results/bytegraft/select/select_1_final_a` and `select_1_final_b`: `i-0cf9d91cae1c96a01` and `i-0b4ee161ee438ddea`, g6e.4xlarge,
  launched 22:25:18Z and 22:27:08Z, STATUS `exit=0` at 22:53:41Z and 22:50:14Z; the final sets
  `results/bytegraft/select/select_1_final_sets.json`; the parts combined on the laptop (`results/select_1/combined_metrics.json`).
  The agents' rounds and the scorer's responses, the baselines and the final sets are copied to `results/select_1/`. Recomputation:
  `results/select_1/recompute.json`.
- **Service** (`bench/select_1/out/metrics.json`): 80 fit items, 20 per edit task (79, 75, 82, 78 of 100 candidates qualified); three
  gates true (the same set twice gives the same value; all 256 heads read as the deciding join; no heads score exactly 0). On the fit
  items (mean gain in gold log-odds) all 256 heads score 3.904 and the best single head, (12, 6), 0.562 (`references.json`); the top
  16 by gradient attribution and the top 16 by single-head score are the same 16 heads. Scored sets (`serving.used`): 60 each for
  agent_a, agent_b, random and surrogate, and 258 reference sets scored in process. No `refused.jsonl` exists (the service writes it
  only when it refuses a request), and none of the 240 answered sets in the responses was refused.
- **Final sets** (`select_1_final_sets.json`; fit score): agent_a 1.960 (its round 3, set 20, its best), agent_b 1.798 (round 3, set
  14, its best), surrogate 1.218, random 0.782, so BB is surrogate. Best per round: agent_a 1.264, 1.566, 1.960; agent_b 1.450, 1.674,
  1.798.
- **Test** (160 published edit items, free-running, strict equals lenient; right per task del, ins, sub, swap; `combined_metrics.json`
  `steps.results.select.strict.accuracy`): none 16 (0.100, stored rows); random 22 (2, 8, 11, 1; 0.138); surrogate 23 (1, 11, 10, 1;
  0.144); direct-effect top 16 35 (6, 12, 14, 3; 0.219); gradient top 16 57 (7, 23, 20, 7; 0.356), its texts equal to the single-head
  top 16's on all 160; agent_b 58 (6, 19, 24, 9; 0.363); agent_a 63 (9, 20, 26, 8; 0.394); all 256 heads 95 (0.594, stored rows). A −
  BB +0.234 (0.175 to 0.294); A − gradient +0.022 (−0.031 to +0.078); A − direct +0.159 (0.100 to 0.222). The final job's five gates
  are true in both parts (all 256 heads reproduce `join_4`'s `deciding` texts; no heads reproduce `main` alone; only the registered
  requesters in the log; none above 60; each final set among its method's own scored sets).
- **Printed (frozen;** `steps.summary.sentences`**):** "agents are above black-box search at equal evaluations"; against the gradient
  ranking "level"; "agents are above the direct-effect ranking". The black-box arms were random search and a ridge-surrogate sampler
  with no prior over heads (best fits 0.782 and 1.218), not CMA-ES or TPE; the agents also had the evidence table, computed on the
  same 80 fit items. One line of that table with no scored set, the direct-effect top 16, reads 0.219 against the surrogate's 0.144,
  and its attention-shift top 16 scored 1.450 on the fit items, above the surrogate's best of 60 [AUDIT f §8.1, §8.5]. On "level": 21
  items favour the agents and 16 the gradient set; a difference of up to 0.08 for the agents or 0.03 against is not excluded; the
  gradient top 16 needs no agent and no scored set and shares 6 and 5 heads with the agents' sets [AUDIT f §8.2]. The direct-effect
  column's top head scores −0.009 alone; the attention-shift ranking, which scored higher on the fit items, was not decoded [AUDIT f
  §8.3].
- **What the agents could read** (the coordinator's check of their tool records, repeated in AUDIT f §1): agent_a 1 file
  read and 14 shell commands, agent_b 2 and 14; every command works on the evidence folder or the agent's own work folder; none
  touches the network, the bucket, the reference scores, the rankings, the baselines or the other agent's folder.
- **Reading:** agents given the evidence table and 60 scored sets chose sets that read 0.394 and 0.363 on items no method saw, level
  with the gradient ranking (0.356); random search and a ridge-surrogate sampler, which had no table, read 0.138 and 0.144 at the same
  number of scored sets; all 256 heads read 0.594. The table alone gives a set that scores 1.450 on the fit items, above the
  surrogate's best of 60, and its direct-effect ranking reads 0.219 on the test items. Whether the language model adds anything beyond
  the table and a fitted additive model is not tested: both agents fitted additive ridge models on their own scores [AUDIT f §8.4]. In
  their relayed accounts both agents say the table's direct-effect column ranked heads badly and the change in attention between the
  two models ranked them well.
- **Limits:** two agents, one task, one pair of models, one run. The search arms were random search and a ridge-surrogate sampler with
  no table, not the best possible search [AUDIT f §8.5]. No fixed rule on the attention columns was decoded on the test items. The
  agents tie the gradient ranking, so nothing here says an agent beats the conventional method where gradients are available. The
  agents' fit scores (1.960, 1.798) have no counterpart for the gradient set, which was not scored on the fit items.

## 2026-11-11, the sixth independent audit (`select_1`): the printed sentences hold as printed, with no leak and equal budgets; the comparison is agents holding the evidence table against search with none; 6 corrections; its advice is a table-only scripted search at equal evaluations

- **What held** (`AUDIT_2026-11-11f.md` §1 to §5; `results/audit_2026-11-11f/audit_select.json`): the agents touched only the two
  evidence files and their own folders (15 and 16 tool calls; no network, bucket, git or other folder); each method has 60 distinct
  scored sets and each final set is its own best of 60; every gate passes; the three sentences follow from the rule frozen at
  `dc1e3fb50` before the service started.
- **Corrections** (§8, applied to the `select_1` entry, GRAFT step 27, state item (n), G3 and HANDOFF §0): 1, the search arms had no
  table, and the table alone gives a set scoring 1.450 on the fit items; 2, "level" leaves +0.08 or −0.03 open; 3, the direct-effect
  column's top head scores −0.009 alone and the attention-shift ranking was not decoded (its clause "the table's weakest one-line
  ranking" is not applied: `rules` has the write-difference-norm top 16 at 0.608 on the fit items, below the direct effect's 1.264);
  4, "agents given the evidence table and 60 scored sets", with what the language model adds untested; 5, "random search and a
  ridge-surrogate sampler" for "black-box search"; 6, step 27's outcome names the table-only search as needed.
- **Advice** (§7): one more arm at 60 scored sets with the same table and no language model, plus CMA-ES or TPE without the table,
  read beside both agents and the gradient top 16 on `pair_1`'s 80 fresh items. The table-only arm is step 28 (`select_2`).

## 2026-11-11 to 12, `select_2`: a scripted search holding the same evidence table, with 60 scored sets and no language model, matches the agents on the 160 test items (A − S +0.003) and on 80 fresh edit items (−0.031); the gradient ranking matches them too; "agents add something beyond the table" is not printed

- **Runs:** code `3593dde11` on the tails branch (`out/args.json` `PG_GIT_SHA` `3593dde1106e` in both). Plan and rule: `GRAFT.md` step
  28 (`41af9fe68`, 23:10:14Z, before the launch). Review `review_2026-11-11_select2.md` (0 W, 1 C, 4 N). The scoring service
  `results/bytegraft/bench/select_2`, started from `select_1`'s files: `i-0a6db67b69ce3a16f`, g6e.4xlarge, launched 23:35:19Z (EC2),
  first heartbeat 23:36:00Z, first request 23:46:22Z, `stop.json` 23:53:28Z, STATUS `exit=0` 23:53:34Z (S3 times); requests under
  `results/bytegraft/bench/select_2_requests/`. Final sets `results/bytegraft/select/select_2_final_sets.json`. The final read
  `results/bytegraft/select/select_2_final`: `i-04a790c3065857abc`, g6e.2xlarge, launched 23:53:34Z, first heartbeat 23:54:11Z, STATUS
  `exit=0` 00:26:19Z on 2026-11-12. The scripts' output is copied to `results/select_2/scripts.json` (its sets and scores equal the
  service's log in order). Recomputation: `results/select_2/recompute.json`.
- **Gates:** the service's 1 to 3 and 6 to 8 true (`fit_items.json` and `evidence.csv` byte-equal to `select_1`'s; ten reference sets
  scored again equal `select_1`'s stored scores); the final read's 7 true (3 to 5 on the log; 9, the agents' and the gradient sets are
  `select_1`'s; 10 and 11, agent_a's and the gradient set's stored test texts reproduced on 20 items each; 12, `main` alone reproduces
  `pair_1`'s stored texts on 20 fresh items). Each script used 60 distinct scored sets; reference 10.
- **agent_b's stored rows** (no gate re-decodes them; review N1): A on the test items uses `select_1_final_a`'s `decodes.jsonl`, the
  path in `out/args.json`, whose S3 ETag equals the copy read for the `select_1` entry. From those rows agent_b's right counts per
  task (6, 19, 24, 9) equal the job's, and the recomputed A − S equals the job's mean to 1e-12.
- **Fit scores of the final sets** (60 scored sets each): `script_direct` 1.689 (its 51st scored set), `script_columns` 1.804 (its
  30th); from `select_1`: agent_a 1.960, agent_b 1.798. S is `script_columns`.
- **Test** (160 published edit items, free-running, strict equals lenient; `steps.results.select2.strict.test`): none 16;
  `script_direct` 49 (0.306); gradient top 16 57 (0.356); agent_b 58 (0.363); `script_columns` 60 (0.375; 7, 20, 21, 12); agent_a 63
  (0.394); all 256 heads 95. A − S +0.003 (−0.059 to +0.066); 23 items favour the agents' mean, 20 the script.
- **Fresh** (`pair_1`'s 80 edit items; `steps.results.select2.strict.fresh`): none 7 (0.0875); `script_direct` 22 (0.275); agent_b 24
  (0.300); `script_columns` 30 (0.375); agent_a 31 (0.3875); gradient top 16 31 (0.3875). A − S −0.031 (−0.125 to +0.0625); A −
  gradient −0.044 (−0.1125 to +0.0375) (−0.106 to +0.025 with independent task draws; "level" in 50 of 50 seeds; AUDIT h2).
- **Printed (frozen;** `steps.summary.sentences`**):** test and fresh both "a scripted search with the same table matches the agents";
  "agents add something beyond the table" is not printed; against the gradient set on the fresh items "level". Heads in common:
  `script_columns` with agent_a 7, agent_b 9, the gradient set 8; `script_direct` 7, 5, 6.
- **What was known when step 28 was written** (review C1): `select_1`'s results, the agents' chosen heads and scored sets among them,
  were in hand. It favours the script on both item sets, through its design: its round-1 menu holds agent_b's best round-1 set (the
  summed attention change, 1.450 in `select_1`) and the agents' whole-layer probes, and its later rounds are the agents' procedure.
  The fresh items guard only against hindsight from the test items. The final set has no head that comes only from agent_b's set;
  whether the script reaches 1.80 without it was not run [AUDIT g §8.1]. So the comparison is agents against a fixed script of their
  own kind of method, written by the coordinator after seeing what the agents did.
- **Reading:** a fixed script holding the same table, with the same number of scored sets and no language model, reads the same as the
  agents on both item sets, and so does the gradient ranking. By step 28's rule no part of the advantage reported in `select_1` is
  shown to come from the language model: a fixed script with the table and a fitted additive model reads the same (the agents up to
  0.066 above on the test items and 0.056 above on the fresh items are not excluded) [AUDIT g §8.2]. What the agents did do is reach
  that level from the table without the procedure being written for them, and without gradients. No accuracy advantage of an agent
  over a script or over the gradient ranking is shown in this study.
- **Limits:** two agents, one task, one model pair, one run each; 80 fresh items; the script written with hindsight; the agents'
  tokens and time not recorded.

## 2026-11-12, `select_3`: greedy forward selection with 1,048 scored sets chooses 16 heads that read 75 of 160 test items and 38 of 80 fresh items, above the agents' mean on both (+0.091, +0.131): the earlier tie was not a ceiling for 16 heads; a script without the attention-change rankings printed "mixed" from a bootstrap whose ins_word and sub_word draws coincide; with independent task draws the agents are narrowly above it (+0.059, +0.081) [AUDIT h §8.2]

- **Runs:** plan and rule `GRAFT.md` step 29 (`3a05a5f03`, 00:47:33Z) with its two amendments before launch (`7d4bc58ee`, 01:31:13Z;
  `630f732ab`, 01:35:56Z). Review `review_2026-11-12_select3.md` (first look: W1, C1, C2; second look: one C, two N), copied from
  `research/bytegraft-tails` at `3ba7f8f93`. The scoring service `results/bytegraft/bench/select_3`, started from `select_1`'s files,
  code `3e006e5c5` (`out/args.json` `PG_GIT_SHA` `3e006e5c56ca`): `i-05120182675201042`, g6e.2xlarge, launched 02:19:32Z (EC2), first
  heartbeat 02:20:20Z, 19 requests from 02:31:18Z, `stop.json` 03:30:52Z, STATUS `exit=0` 03:30:59Z (S3 times). The final read
  `results/bytegraft/select/select_3_final`, code `3ba7f8f93` (`3ba7f8f93f2c`): `i-09e5d12e9bd122225`, g6e.2xlarge, launched
  03:31:12Z, first heartbeat 03:31:51Z, STATUS `exit=0` 03:55:20Z. The client's output and the final sets are copied to
  `results/select_3/` (`select3.json`: its sets and scores equal the service's log in order). Recomputation:
  `results/select_3/recompute.json`; its intervals use the job's method and seed and equal the job's to 1e-12.
- **Gates:** the service's 1 to 3 and 6 to 8 true (fit items and evidence table byte-equal to `select_1`'s; ten reference sets scored
  again equal); the final read's 7 true (3, 4: only greedy, script_raw and reference in the log, greedy's 1,048 rows match its pool
  and its step-1 heads are that pool, script_raw within 60; 14: greedy's step 1 is (12, 6) with its stored score; 15: greedy's final
  set is its best prefix; 16: script_raw's final set is its own, logged fit score; 10: agent_b's stored test texts reproduced on 20
  items; 12: script_columns' stored fresh texts reproduced on 20 items).
- **Budgets are unequal.** greedy used 1,048 scored sets (73, 72, … 58 per step), script_raw 60 (all distinct), every arm of
  `select_1` and `select_2` 60. Greedy is a reference for room, not an equal-budget comparison of methods: with 60 scored sets it has
  not finished its first step (73).
- **Greedy's path** (`steps.checks.greedy_path`; head added, fit score, scored sets so far): (12, 6) 0.562, 73; (12, 8) 0.918, 145;
  (12, 3) 1.152, 216; (11, 8) 1.295, 286; (12, 4) 1.412, 355; (14, 0) 1.511, 423; (15, 0) 1.609, 490; (12, 11) 1.693, 556; (13, 9)
  1.767, 621; (12, 1) 1.842, 685; (13, 2) 1.910, 748; (14, 7) 1.980, 810; (15, 8) 2.044, 871; (9, 2) 2.107, 931; (12, 15) 2.164, 990;
  (13, 13) 2.218, 1,048. The kept score rose at every step (`greedy_falls` empty); the chosen prefix is all 16 steps (fit 2.218). It
  passes agent_b's 1.798 and script_columns' 1.804 at step 10 (1.842, 685 sets) and agent_a's 1.960 at step 12 (1.980, 810 sets).
  script_raw's final set is its 45th scored set and its best, fit 1.725.
- **Two heads from the widened pool.** Greedy took two of the nine heads the second amendment added: (13, 9) at step 9 and (15, 8) at
  step 13. Alone (`bench/select_1/out/references.json` `singles`) (13, 9) ranks 193rd of 256 (−0.004) and is in both agents' sets;
  (15, 8) ranks 218th (−0.009) and is in both `select_2` scripts' sets and the direct-effect top 16. Neither is in the original
  64-head pool.
- **Test** (160 published edit items; strict; right per task del, ins, sub, swap): greedy 75 (10, 22, 28, 15; 0.469); script_raw 51
  (4, 15, 25, 7; 0.319); from the stored rows agent_a 63, script_columns 60, agent_b 58, gradient top 16 57, script_direct 49, none
  16, all 256 heads 95. greedy − A +0.091 (0.034 to 0.147); A − script_raw +0.059 (lower end 1.7e-18, upper 0.119). Lenient: greedy −
  A +0.097 (0.041 to 0.153); A − script_raw the same as strict.
- **Fresh** (`pair_1`'s 80 edit items; strict): greedy 38 (9, 12, 11, 6; 0.475); script_raw 21 (3, 6, 12, 0; 0.2625); agent_a 31,
  gradient top 16 31, script_columns 30, agent_b 24, script_direct 22, none 7. greedy − A +0.131 (0.050 to 0.2125); A − script_raw
  +0.081 (0.000 to 0.175). Lenient equals strict on both differences.
- **Printed (frozen;** `steps.summary.sentences`**):** room "there was room above the agents"; raw script "mixed". Both lower ends are
  0 in exact arithmetic (the test end prints as 1.7e-18 and was read as above 0, hence "mixed"). The job's bootstrap resamples
  ins_word and sub_word at the same positions: `bytegraft_join.task_draws` seeds each task by the byte sum of its name, 869 for both.
  With independent draws per task the lower ends are 1/320 to 1/160 at 10,000 draws, and the frozen rule prints "the agents are above
  a script without the attention-change rankings" (44 of 50 seeds at 2,000 draws with numpy's independent per-task seeds, the rest
  "mixed"; "matches" in none; AUDIT h2). A − `script_raw` is +0.059 (0.006 to 0.116) and +0.081 (0.006 to 0.163). agent_a carries it
  (+0.075 and +0.125, both above 0); agent_b's intervals hold 0. `script_columns`, which has those rankings, is +0.056 and +0.1125
  above `script_raw` (AUDIT h §2) [AUDIT h §8.1, AUDIT h2 §8.1].
- **Fit score orders the unseen reads.** Over the nine 16-head sets with both numbers (greedy 2.218, agent_a 1.960, script_columns
  1.804, agent_b 1.798, script_raw 1.725, script_direct 1.689, direct-effect top 16 1.264, surrogate 1.218, random 0.782) test items
  right are 75, 63, 60, 58, 51, 49, 35, 23, 22: the same order, Spearman 1.0. Over the six with fresh reads: 38, 31, 30, 24, 21, 22,
  Spearman 0.943. A rank correlation cannot show that there is no overfitting. On the test items greedy reads 0.469 where a line
  through the other eight sets puts 0.450; on the fresh items it reads 0.475 where a line through the other five puts 0.518 (3.5 of 80
  items short, extrapolated from fit scores of 1.69 to 1.96). No overfitting is visible on the test items; on the fresh items it is
  not excluded [AUDIT h §8.6].
- **Overlaps and items.** Heads in common with greedy's set: agent_a 8, agent_b 9, gradient top 16 9, script_columns 9, script_direct
  8, script_raw 7, direct-effect top 16 8, surrogate 4, random 2. At least one of the five earlier sets (agents, gradient, two
  `select_2` scripts) solves 85 of 160 test items and 41 of 80 fresh items; greedy solves 5 and 5 that none of them does.
- **Exploratory differences** (strict, the job's method; not in the frozen rule): test greedy − gradient +0.1125 (0.050 to 0.175),
  greedy − script_columns +0.094 (0.031 to 0.156), greedy − agent_a +0.075 (0.025 to 0.131), gradient − script_raw +0.0375 (−0.019 to
  +0.094), script_columns − script_raw +0.056 (−0.006 to +0.119); fresh +0.0875 (0.012 to 0.175), +0.100 (0.000 to 0.1875), +0.0875
  (0.000 to 0.175), +0.125 (0.050 to 0.200), +0.1125 (0.0375 to 0.1875).
- **Not measured:** the gradient ranking's set has no fit score (it was never sent to the service). All 256 heads (95 of 160) and none
  (16) stay the outer references.
- **Reading:** the tie of `select_1` and `select_2` (agents, a script and the gradient ranking at 0.36 to 0.39) was not a ceiling for
  16 heads: a plain greedy search reaches 0.47 on both unseen item sets. The agents and the table-holding script (60 scored sets each)
  and the gradient ranking (no scored sets) are together. Greedy, with 1,048 scored sets and a pool that holds the agents' and
  scripts' heads, is above all three on the 160 test items. On the 80 fresh items it is above the agents' mean, while its intervals
  against the table script and the gradient set reach 0. The agents are narrowly above a script without the attention-change rankings,
  and a script with them matches the agents. No accuracy of the language model beyond the table is shown [AUDIT h §8.4]. What the
  agents did show: in 60 scored sets they reached fit scores (agent_b 1.798, agent_a 1.960) that greedy passes after 685 and 810
  scored sets. Greedy's pool holds nine heads from the agents' and scripts' sets, and its prefixes at those steps contain one of them,
  (13, 9); at step 9 the next candidate, (12, 1), scored 0.0007 less. Both agents chose (13, 9), which is useless alone by fit score
  (193rd of 256) but 7th of 256 in the table's operand attention-change column; `script_columns` had it among its 54 candidates and
  did not keep it. A script with the same table reaches agent_b's 1.80 in 60 sets, not agent_a's 1.96 (best 1.804). On unseen items
  agent_a's lead over that script is 3 of 160 and 1 of 80, inside the intervals. The fit-score point is about the table and is not
  shown to be about the language model [AUDIT h §8.5].
- **Limits:** one task family (the four word-edit tasks), one host (`main`, shared coordinates), 16 heads, one greedy run, 80 fit
  items; the agents ran once each; "room" is shown against a search with 17 times the scored sets. The other intervals in this entry
  are the job's: `task_draws` gives ins_word and sub_word identical position draws (seeds `[20261105, 869]` for both), as in every
  interval from `task_draws` since `join_1` (`4c04a59da`) where the two tasks hold the same number of items. With independent draws, A
  − `script_raw` and the fresh greedy − gradient change side of 0; the room sentence does not (AUDIT h §2) [AUDIT h §8.3].

## 2026-11-12, the shared bootstrap drew ins_word and sub_word at the same positions (AUDIT h, AUDIT h2)

`bytegraft_join.task_draws` seeds each task's bootstrap by `[20261105, the byte sum of the task's name]`; ins_word and sub_word both
give 869 (ins_char and sub_char 839), so wherever the two tasks hold the same number of items they were resampled at identical
positions, in every interval from `task_draws` since `join_1` (`4c04a59da`; AUDIT h §8.3). AUDIT h2 reran the 17 jobs' interval code
from their stored rows: with the job's draws all 7,141 stored interval paths and 408 printed string paths reproduce exactly. It then
recomputed the 93 intervals the documents quote (57 rows) with independent draws per task: one row's frozen sentence changes
(`select_3`'s raw-script sentence, 2 intervals), 11 rows move (22 intervals), and 45 rows (69 intervals) are unchanged
(`AUDIT_2026-11-12h2.md` §1, `results/audit_2026-11-12h2/h2_table.json` `counts`, `rows`). The stored `metrics.json` files keep the
job's intervals; where the two differ, the documents now give both.

## 2026-11-12, `route_1`: on `main` the donor's attention weights alone, over the host's own values, give 77 of 160 and 38 of 80 (the join 95 and 42; the host alone 16 and 7)

Short entry, engineering stage (`GRAFT.md`, "How we work"): read as a go or no-go for one part of the build. Not audited.

- **Run:** `results/bytegraft/route/route_1` (STATUS `exit=0`; `out/metrics.json` `steps.results.route.all.strict`, copied to
  `results/route_1/metrics.json`), `bytegraft_route` at `d52840a29`, `i-0325c1e42f1ad3af7`, g6e.2xlarge, launched 05:42:54Z,
  about 57 minutes. Plan `GRAFT.md` step 30; reviews `review_2026-11-12_route1.md` (two looks); literature pass 10.
- **Known answers, all seven true:** the host's weights and values through the new path equal the forward's own output (largest
  gap 1.2e-5) and the stored texts on 20 items; F's weights and values equal F's own output (3.6e-6) and the stored join's
  texts on 20 items; F's weights moved onto the host's rows sum to 1 (4e-7).
- **Right, strict** (160 test items; 80 fresh items; recounted from `out/decodes.jsonl`; `none` and the test `join` from stored
  rows): `join` (F's weights, F's values) 95, 42. `weights_only` (F's weights, the host's values) 77, 38. `values_only` (the
  host's weights, F's values) 37, 21. `none` 16, 7. `weights_other` (F's weights from another item) 0, 0.
- **Printed by the frozen rule:** re-routing "mixed" (above the host alone on both item sets; below the join on the test items,
  +0.1125, 0.050 to 0.181; on the fresh items +0.050, −0.050 to +0.150); "F's values alone give part of the join's gain".
- **One item:** `published:del_word:009539`: `weights_only` writes " And lived happily ever after." (right); `values_only`
  " And they lived happily ever after" (wrong); `weights_other` " They lived happily ever after." (wrong).
- **Reading for the build:** most of the join's gain is where F's heads attend, applied to what the host already holds; another
  item's weights give nothing. Attention weights are indexed by row, so they can be given to a separately trained host with no
  map between coordinate systems; what has to be found is which host head takes which F head's weights. The published prior
  (2604.08524 Table 1, for a steering vector) pointed to values.
- **Limits:** one host that shares coordinates with the donor; the control wrote at 0.78 of the deciding rows against 0.98 and
  moved 0.19 of its key weight by the last-byte rule against 0.003 (`steps.results.control_matched_on`, `moved_by_rule`), so it
  is a rough control; 85 of 160 test items have a row matched by the rule.

## 2026-11-12, `wire`: the donor's attention weights given to heads of the separately trained host H; six pairs alone decode at 35 of 120, with the output-level part 49 of 120 (H alone 8, the output-level part alone 34)

Short entry, engineering stage (`GRAFT.md`, "How we work"; step 31). Not audited; nothing here has been read on the held-out
test or fresh items. Numbers are on dev items; the boards are the artifacts.

- **The service** (`NOTES_wire.md`): a candidate join is a JSON spec; parts `weights` (host head takes an F head's attention
  weights over its own values), `out`, `direct`, `rot`; requests `score`, `decode`, `match`, `screen`; one board per session at
  `results/bytegraft/bench/<session>/out/board.jsonl`. Sessions: `wire_1_main` (out of GPU memory at start), `wire_1b_main`
  (`6e961d3d3`), `wire_2_h` (`c6428257c`), `wire_2b_h` (`65388281e`; used its 10,000-spec cap), `wire_2c_h` (`65388281e`),
  `wire_2d_h` (`4857386c5`; idled out unused), `wire_2f_h` (`4857386c5`), `wire_2e_h` (`8aae4b314`), `wire_2g_h` (`780f2de15`).
  Known answers at every start: the empty spec is the host alone; on `main` `select_1`'s reference scores and `route_1`'s
  `w_only` texts; on H `diff_1`'s and `diff_3h`'s stored texts; a crossed pair against an independent recomputation.
- **On `main`** (`wire_1b_main`; 40 check items): F's weights on every head 0.45, on layers 12 to 15 only 0.45, on the 4, 8,
  16, 32 heads with the largest single scores 0.275, 0.35, 0.375, 0.475. Single heads: (12, 6) 0.653, (12, 8) 0.477, (12, 3)
  0.329 on the fit score; layers 0 to 7 together 0.126 of 2.409.
- **On H, single pairs** (`wire_2b_h`, `wire_2c_h`; 13,000 of 65,536 pairs scored on the first-departure score): host (10, 7)
  taking F (13, 12) +0.560, (12, 8) +0.555, (12, 6) +0.517; (12, 7) taking (13, 12) +0.502; (10, 4) taking (12, 6) +0.488. The
  same-numbered heads give 0 of 40.
- **On H, decoded** (strict; 120 select items, `wire_2f_h`): H alone 8; `direct` proc 33; `out` U 34; `out` U + `rot` 11 41;
  five pairs 29; six pairs 35; five pairs + `out` U 49; six pairs + `out` U 49. The six pairs: (10, 7)←(13, 12), (12, 7)←(13, 12),
  (10, 4)←(12, 6), (12, 0)←(13, 12), (12, 6)←(12, 8), (14, 2)←(13, 12) (host head ← F head). On the 40 check items: H alone 3,
  five pairs 12, five pairs + `out` U 20, `out` U 13, `out` U + `rot` 11 19. Half strength, mixtures of F heads and one distinct
  F head per receiver gave 7 to 12 of 40 for pairs alone: no better than the plain form.
- **The first-departure score is not the target on H.** Greedy on it reached 3.40 with 32 pairs; decoded on the 40 check
  items: 4 pairs 9, 5 pairs 12, 6 pairs 3, 8 pairs 1, 32 pairs 2. The sixth pair, (13, 5)←(8, 1), breaks decoding. The scorer
  now also reads the whole gold answer under teacher forcing (`seq`, `exact`; `8aae4b314`). On seven specs with known decoded
  accuracy the rank correlation with decoding is 0.107 for the first-departure score, 0.964 for `seq`, 0.893 for `exact`
  (`results/bytegraft/bench/wire_2e_h/out/metrics.json` `steps.seq_readout`).
- **Speed:** 2.2 s per scored spec at first; 0.09 s batched with the prefix cache; 0.26 s with the whole-answer score; a
  decoded item 1.8 s; a start on H 22 minutes, 15 to 17 with stored maps.
- **Reading for the build:** attention weights cross into a separately trained network with no map: six host heads given the
  donor's weights take H from 8 to 35 of 120, level with the output-level wiring, and the two together give 49. The published
  comparison for the head assignment (attention-map cosine, 2507.11953 §3.4) and the read on the held-out items are still owed.

## 2026-11-12, `wire`, the read on the held-out items: on H, 15 `weights` pairs alone 76 of 160 test and 44 of 80 fresh; with `out` U 98 and 50; H alone 12 and 6; the donor alone 101 of 160

Engineering stage; one read, taken once, of a wiring fixed beforehand. Its two controls are running; nobody else has read the
artifacts; decoded texts were not stored (the service is being changed to store them and the read will be repeated).

- **The wiring** (`results/wire/chosen_pairs_15.json`; host head ← F head): (10, 7)←(12, 6), (12, 0)←(12, 8), (12, 7)←(12, 6),
  (12, 6)←(12, 8), (13, 2)←(13, 12), (14, 2)←(13, 12), (10, 4)←(12, 3), (10, 15)←(12, 8), (13, 5)←(10, 10), (12, 12)←(12, 11),
  (10, 8)←(11, 2), (11, 12)←(12, 11), (11, 8)←(10, 10), (13, 15)←(12, 6), (14, 10)←(13, 13). Each host head uses that F head's
  attention weights at the deciding rows over its own values and o_proj. No map, no training.
- **How it was chosen:** greedy forward selection by the whole-answer score `seq` on the 80 fit items of H, over the 335 single
  pairs that scored above 0.08 on the first-departure score and have an F head at layer 8 or later (`wire_2e_h`,
  `results/wire/seq_greedy.json`; 27 steps, these are the first 15). Decoded on the 120 select items before the held-out read
  (response 11:08:33Z; the held-out read was requested at 11:20:06Z): 57 alone, 71 with `out` U
  (`results/wire/pairs_15_select.json`). After the held-out request: the full 27 pairs 60 and 73 (11:26:05Z) and 15 pairs +
  `rot` 12 69 (11:35:41Z). No rule fixed the length 15: it was the greedy's length when the select decode was sent [AUDIT i §8.4].
- **The read** (`wire_2g_h` from `780f2de15`; strict; `results/wire/final1_test.json`, `final1_fresh.json`; board rows marked
  `final_read` in `results/bytegraft/bench/wire_2g_h/out/board.jsonl`):

  | wiring | test, of 160 | fresh, of 80 |
  |---|---|---|
  | H alone | 12 | 6 |
  | `out` U | 45 | 21 |
  | `direct` proc | 52 | 30 |
  | 15 pairs | 76 | 44 |
  | 15 pairs + `out` U | 98 | 50 |

  H alone, `out` U and `direct` proc equal the stored counts of `diff_1`, `diff_2` and `diff_3h` (12, 45, 52 on the test items;
  6 and 21 on the fresh items). F alone reads 101 of 160 on the test items (`join_3`) and 59 of 80 on the fresh items (`pair_1`'s F rows); with `out` U the
  joined system is below F alone on the fresh items (−0.1125, −0.2125 to −0.0125; AUDIT i). The join on `main` 95.
- **The published head match** (attention-map cosine, 2507.11953 §3.4; `results/wire/cosine_rule_select.json`; 120 select
  items, pairs alone): on the same 15 host heads 22 (17 on the last line only); each of the eight F heads to its best-matching
  host head 27; every host head 0; the search's pairs 57. The rule and the search agree on 2 of the 15 host heads.
- **Not shown:** above the donor (98 against 101); the two matched controls (S's weights; another item's weights), running on
  `wire_2h_h`; an independent recount (no decoded texts stored) [done 2026-11-12: `wire_2i_h` stored the rows; AUDIT i recounts every
  count, per task, from text and gold, equal to the first read]; the published byte-level form of proxy tuning (not run).
  `lenient` printed 0.0 on the two held-out lists (a defect; strict is the scored number).

## 2026-11-12, `wire`, the two matched controls of the 15-pair wiring on H: S's weights 8 of 120, 10 of 160, 8 of 80; another item's weights 0 on all three lists

Engineering stage; counts only (this session stored no decoded texts; the repeat with texts stored is `wire_2i_h`).

- **Run:** `wire_2h_h` from `3f31fee34` (`i-0b0e4a5ea09b7911e`), the same 15 pairs (`results/wire/chosen_pairs_15.json`) with
  `"donor": "S"` and with `"other": true`; `results/wire/controls_select.json`, `controls_test.json`, `controls_fresh.json`.
- **Right, strict** (select 120; test 160; fresh 80): F's weights 57, 76, 44 (earlier reads). S's weights (the donor without
  the skill) 8, 10, 8. F's weights from another item of the same task 0, 0, 0. H alone 8, 12, 6.
- **Reading:** the gain needs the fine-tuned donor's attention weights on the item's own text. S's weights leave H at its own
  level; with another item's weights the 15 heads read the host's own text at that item's positions: 0 of 160 and 0 of 80, below H
  alone's 12 and 6; the texts are the item's own words in the wrong places or in loops, never the other item's answer (AUDIT i
  §4). Known answer 6 checked a scaled crossed pair from S against an
  independent recomputation, and known answer 12 that no item is given itself as its other item.

## 2026-11-12, `wire` on Pythia 1.4B, a host of another model family: 15 `weights` pairs fixed by rule read 70 of 160 test and 35 of 80 fresh items; Pythia alone 10 and 3; S's weights 8 and 4; another item's weights 0 and 0; the donor alone 101 and 59

Engineering stage; counts. Recounted from the stored rows by an independent reader (`AUDIT_2026-11-12j.md`): every count, per
task; no shared id, prompt line or gold between the fit items and the three lists; the donors parse the prompt and the host's own
output, never the gold.

- **Host:** `EleutherAI/pythia-1.4b@fedc38a1` (GPT-NeoX, 24 layers of 16 heads, its own tokenizer and training data), through
  `NeoXHost`. Donor F; no training; no map between the two coordinate systems. A `weights` pair gives one Pythia head one F
  head's attention weights, moved onto Pythia's rows by byte span, over Pythia's own values.
- **Search** (`wire_3c_pythia`, `i-02dc98307bcbe65da`, from `de77897d0`): 4,608 single pairs (12 F heads by 384 Pythia heads)
  scored on 80 fit items; greedy by `seq` over the 300 best (`results/wire_pythia/greedy_seq.json`). The best single pair is
  (10, 9)←(12, 8), `seq` +0.264. The 15 pairs use seven F heads, (12, 8), (12, 6), (12, 3), (13, 12), (10, 10), (11, 2) and
  (12, 11), all among the eight the search used on H; the sweep offered only 12 F heads, picked from H's results, so the
  overlap is partly by construction.
- **The wiring read** (`results/wire_pythia/chosen_pairs_15.json`): the first 15 pairs of that greedy, by the rule written in
  `GRAFT.md` step 32 at 15:04Z, before any wiring had been decoded on this host.
- **Read** (`wire_3d_pythia`, `i-02b2965a546fd18b2`, from `36cde99db`; `results/wire_pythia/final_select.json`, `final_test.json`,
  `final_fresh.json`; rows `results/bytegraft/bench/wire_3d_pythia/out/decodes/`), strict right, per task in del, ins, sub, swap
  order:

  | wiring | select 120 | test 160 | fresh 80 |
  |---|---|---|---|
  | Pythia alone | 8 (1, 4, 3, 0) | 10 (0, 8, 2, 0) | 3 (1, 2, 0, 0) |
  | 15 pairs, F's weights | 50 (9, 20, 14, 7) | 70 (13, 25, 24, 8) | 35 (9, 12, 13, 1) |
  | 15 pairs, S's weights | 11 (3, 3, 5, 0) | 8 (0, 4, 4, 0) | 4 (2, 1, 1, 0) |
  | 15 pairs, F's weights from another item | 1 | 0 | 0 |

- **Samples** (test list). Right: `published:del_word:009539`, gold ` And lived happily ever after.`; Pythia alone
  ` And they lived happily ever after`; wired ` And lived happily ever after. "`; S's weights ` And they lived happily ever. "`.
  Wrong: `published:del_word:009948`, gold ` The brave little girl smiled herself.`; wired ` The brave little girl smiled. "`.
- **Known answers at start** (`wire_3d_pythia/out/metrics.json`): all 11 gates true; a crossed spec against a reference
  written from the definition agrees within the measured float32 allowance, and the reference with the pairs swapped gives
  infinity (known answer 15).
- **Reading:** the wiring that worked on a separately trained OLMo-2 checkpoint (12 to 76 of 160) works at about the same size
  on a model of another family. It is re-routing: the host's own values, moved along the donor's attention weights. The gain
  needs the fine-tuned donor's weights on the item's own text (both controls leave Pythia at or below its own level).
- **Not shown:** the donor's level (F alone 101 of 160 and 59 of 80; the 15 pairs are below it on both held-out lists); an
  output-level part on Pythia (no map is fitted for this host); the published byte-level output method (2506.14123, not
  run); more than one donor, skill or search run; the swap task (8 of 40, 1 of 20). The select read shares 54 words or
  sentences with the fit items, each under another task; the test and fresh reads share none (AUDIT j §2).
- **A defect found in the search score** (`GRAFT.md` step 33): the greedy went on to 35 pairs (`seq` 0.925, `exact` 0.5625)
  and that wiring decodes 3 of 120 select items; 61 of its texts begin with the gold and 58 of those do not close the quote.
  The fit items' gold had no closing, so the score could not see it. Fixed in `540a58da8` (`seq` and `exact` cover gold +
  closing; known answer 16 sets `exact` against a strict decode); `wire_3e_pythia` and `wire_2l_h` run from it.

## 2026-11-12, `wire` on Pythia, the search with its score through the closing quote: 27 pairs read 76 of 160 test and 36 of 80 fresh items (the 15 pairs 70 and 35); on H the new `exact` is 0 for every wiring and the session was stopped

Engineering stage; counts; not yet read by an independent reader.

- **The score** (`540a58da8`): `seq` and `exact` over gold + closing. On Pythia `exact` follows the decoded select counts along
  the old path (15 pairs 0.49 and 50 of 120; 21 pairs 0.29 and 21; 35 pairs 0.03 and 3; `results/wire_pythia/step33_sc1.jsonl`).
  Known answer 16 on the 35-pair path: exact 2, strict 2 of 10, no disagreement.
- **The search** (`wire_3e_pythia`, `i-0fafb6166a46d267a`; `results/wire_pythia/step33_greedy2.json`): greedy by `seq` from the 15
  pairs over the same 300 candidates; 12 pairs added, then no candidate raised `seq`. Added, host head ← F head: (13,6)←(12,11),
  (11,11)←(12,4), (12,14)←(13,12), (8,11)←(10,10), (21,5)←(12,6), (13,15)←(12,11), (7,3)←(12,11), (4,9)←(12,6),
  (9,15)←(11,2), (14,6)←(12,8), (16,3)←(12,8), (12,8)←(12,11).
- **Read** (rule written in `GRAFT.md` step 33 before the session; rows under
  `results/bytegraft/bench/wire_3e_pythia/out/decodes/`), strict right, per task in del, ins, sub, swap order:

  | wiring | select 120 | test 160 | fresh 80 |
  |---|---|---|---|
  | 15 pairs (earlier read) | 50 | 70 | 35 |
  | 15 + 6 pairs | 57 (13, 19, 17, 8) | not read | not read |
  | 27 pairs | 60 (12, 19, 18, 11) | 76 (13, 27, 26, 10) | 36 (7, 12, 16, 1) |
  | 27 pairs, S's weights | not read | 8 | 5 |
  | 27 pairs, F's weights from another item | not read | 0 | 0 |

- **Scales** (`results/wire_pythia/step33_scales.jsonl`, fit items): every pair of the 15 at 1.25 gives `exact` 0.39, at 0.75
  0.38, against 0.49 at 1; one pair at 1.5 or 2 gives at most 0.51; leaving out one pair lowers it by at most 0.09.
- **H** (`wire_2l_h`, `i-0c782646c6fdca0f5`, stopped at 17:02Z before its search): `exact` 0.0 for every wiring, including
  the 15 pairs with `out` U, which decode 71 of 120 select items. H writes the closing and the newline after it; read by
  tokens, the gold's last token is then never the argmax. Known answer 16 ran there on the host alone and saw only items
  wrong under both rules. Being fixed (`GRAFT.md` step 35: `exact` by bytes; the check must see a right item).
- **Reading:** the search no longer trades the closing away, and more pairs of this kind add little on Pythia (6 test items,
  1 fresh item; not shown: +0.0375, −0.0125 to +0.0875; +0.0125, −0.0625 to +0.0875; AUDIT k). The joined system is at 76 of 160 against the donor's 101.

## 2026-11-12, `wire` on DeepSeek-Coder 1.3B, a model trained on code: the first 15 pairs read 70 of 160 test and 36 of 80 fresh items; the host alone 28 and 12; S's weights 26 and 10; another item's weights 5 and 0; the donor alone 101 and 59

Engineering stage; counts; not yet read by an independent reader. At inference the whole donor F runs beside the host at every
decoding step and works out where to look; the host writes the token from its own content; no training, no map.

- **Host:** `deepseek-ai/deepseek-coder-1.3b-base` at snapshot `5c35001666790ef534566439e4976b0c275eeb48` (the repository's
  `refs/pr/3`, the conversion bot's safetensors file; `main` holds only a `.bin`), `LlamaForCausalLM`, 24 layers of 16 heads,
  through `LlamaHost` (`af94c9a4a`; reviews `review_2026-11-12_wire_llama.md`).
- **Start** (`wire_5_dscoder`, `i-0a3233521ff73cd66`): every gate true; known answers 8 and 9 exact (gap 0.0 and 1e-4); alone
  the host decodes 4 of 40 check and 23 of 120 select items; 80 fit items.
- **Search:** 4,608 single pairs (the 12 F heads offered on Pythia against 384 host heads); best `seq` +0.096; greedy by `seq`
  over the 300 best; the wiring read is its first 15 pairs by the rule in `GRAFT.md` step 38
  (`results/wire_dscoder/chosen_pairs.json`); at 15 pairs `seq` 0.375 and `exact` 0.45 on the fit items. Its F heads: (12, 6),
  (12, 8), (13, 12), (11, 2), (12, 4), (12, 11), (12, 3).
- **Read** by count (`results/wire_dscoder/final_count_*.json`), per task in del, ins, sub, swap order:

  | wiring | select 120 | test 160 | fresh 80 |
  |---|---|---|---|
  | the host alone | 23 (8, 7, 7, 1) | 28 (11, 9, 8, 0) | 12 (6, 4, 2, 0) |
  | 15 pairs, F's weights | 53 (12, 13, 20, 8) | 70 (23, 15, 23, 9) | 36 (10, 6, 15, 5) |
  | 15 pairs, S's weights | 22 | 26 | 10 |
  | 15 pairs, F's weights from another item | 5 | 5 | 0 |

  One decode of the 15 pairs on the test list: 70 of 160, the same per task (`final_decode_test.json`; rows under
  `results/bytegraft/bench/wire_5_dscoder/out/decodes/`).
- **Reading:** a third network that shares nothing with the donor uses its attention weights, on the same four copying
  tasks. This host does more of the task alone than H or Pythia (28 of 160 against 12 and 10), and single pairs move it
  less (+0.096 against +0.264 on Pythia). Nothing here is above the donor alone.

## 2026-11-12, `wire` on SmolLM2-1.7B, a third model family: the first 15 pairs read 86 of 160 test and 42 of 80 fresh items; the host alone 38 and 25; S's weights 43 and 20; another item's weights 12 and 6; the donor alone 101 and 59

Engineering stage; counts; not yet read by an independent reader. At inference the whole donor F runs beside the host at every
decoding step and works out where to look; the host writes the token from its own content; no training, no map.

- **Host:** `HuggingFaceTB/SmolLM2-1.7B@effd688a`, `LlamaForCausalLM`, 24 layers of 32 heads, through `LlamaHost`.
- **Start:** `wire_4_smollm2` (from `af94c9a4a`) stopped at known answers 8 and 9 on a float32 allowance taken from 8 items
  (gap 0.0017 against 0.0002; float64 agreed to 1e-13). `wire_4b_smollm2` (`i-01e6c0342d8f97b7c`, from `55b416c84`, where the
  float32 gates hold a fixed ceiling of 0.01): all 21 gates true, known answer 8's gap 0.0005. Alone the host decodes 9 of 40
  check and 36 of 120 select items.
- **Search:** 9,216 single pairs (12 F heads against 768 host heads), best `seq` +0.063; greedy by `seq` over the 300 best; the
  first 15 pairs by the rule of `GRAFT.md` step 38 (`results/wire_smollm2/chosen_pairs.json`); `seq` 0.272, `exact` 0.5875.
- **Read** by count (`results/wire_smollm2/final_count_*.json`), per task in del, ins, sub, swap order:

  | wiring | select 120 | test 160 | fresh 80 |
  |---|---|---|---|
  | the host alone | 36 (9, 5, 19, 3) | 38 (7, 10, 19, 2) | 25 (7, 5, 11, 2) |
  | 15 pairs, F's weights | 58 (13, 15, 23, 7) | 86 (20, 23, 32, 11) | 42 (12, 7, 17, 6) |
  | 15 pairs, S's weights | 27 | 43 | 20 |
  | 15 pairs, F's weights from another item | 8 | 12 | 6 |

  One decode of the 15 pairs on the test list: 86 of 160, the same per task (`final_decode_test.json`).
- **Reading:** a fourth network uses the donor's attention weights on the same four copying tasks: H 12 to 76, Pythia 10 to 70,
  DeepSeek-Coder 28 to 70, SmolLM2 38 to 86 of 160. The hosts that do more alone are moved less by a single pair (best `seq`
  +0.264, +0.096, +0.063) and end higher. Nothing is above the donor alone.

## 2026-11-12, parts of the donor switched off under Pythia's wiring: no small part of F is enough

Counts by bytes on 40 check items (a change under about 3 items is not resolved); not yet read by an independent reader. The
whole donor F runs beside Pythia with named parts of its body replaced; Pythia's 15 pairs read their weights from that forward
(`wire_3h_pythia`, from `604df2046`; `results/wire_pythia/step40_*`; `GRAFT.md` step 40 holds every number).

- Clean: 14 of 40 check, 50 of 120 select (the stored count).
- The heads of one layer that the wiring does not read, replaced by their mean over the prompt's rows: layers 0 to 10 give
  0 to 9; layers 11 and 12 give 12 and 13; layers 13 to 15 give 14. One MLP replaced by its mean: layers 0 to 10 give 3 to 10;
  layer 11 12; layers 12 to 15 14.
- The same parts replaced by S's value at the same row: heads 7 to 14, MLPs 9 to 14: a loss of 3 or more of 14 items at the heads
  of layers 3, 4, 7, 8, 9 and 11 and the MLPs of layers 1 to 6 and 8 to 10; the other layers lose 1 or 2, under what 40 items
  resolve (AUDIT k).
- Single heads in six layers: most leave 13 to 15; the largest fall is head 4.1 (7).
- The pass that switched off "everything that did not matter" at once did not follow its rule (the coordinator's script
  treated five layers that mattered as not mattering); it gives no number.
- **Reading:** the compute that produces the pointer runs through the donor's first eleven layers, heads and MLPs both, and
  the fine-tuning's changes are spread over them. Nothing small can be cut out and attached for this skill.

## 2026-11-12, the boring explanation holds: a hand-made pointer with no donor weights reads 76 of 90 delete, insert and substitute select items on Pythia's 15 heads, where the donor's attention weights read 43 (with the swap items 93 of 120 against 50; Pythia alone 8) [title corrected by AUDIT k]

Counts by bytes; a control that uses the gold; not yet read by an independent reader. What runs: Pythia, with the same host
heads either reading F's attention weights (the donor running beside it at every step) or a hand-made pattern with no donor weights (F and S still parse the text to set the deciding rows, as in every wiring): at
each answer row, all weight on the host row of the source token the next gold piece is copied from (`GRAFT.md` step 41).

- **Run:** `wire_3i_pythia` (`i-00c9484695cf55da6`, from `f2cb45be1`); `results/wire_pythia/step41_oracle_select.json`. All 26
  gates true. The pointer is set at every deciding row of the start-up items (38 of 38). On 20 check items the pointer built
  from the true golds counts 12 and from the next item's golds 2.
- **The review's defect** (`review_2026-11-12_wire_oracle.md`): on swap items this version's pointer can land on a wrong token
  (3 of 25 in the reviewer's simulation), which makes it too weak there. By the rule written before launch the read is delete,
  insert and substitute (90 items); swap is printed.
- **Read** (select list; per task del, ins, sub, swap):

  | wiring | all 120 | del, ins, sub (90) | swap (30) |
  |---|---|---|---|
  | Pythia alone | 8 (1, 4, 3, 0) | 8 | 0 |
  | 15 heads, F's weights | 50 (9, 20, 14, 7) | 43 | 7 |
  | 15 heads, hand-made pointer | 93 (21, 28, 27, 17) | 76 | 17 |
  | 27 heads, F's weights | 60 (12, 19, 18, 11) | 49 | 11 |
  | 27 heads, hand-made pointer | 91 (18, 28, 27, 18) | 73 | 18 |

- **Reading** (corrected by AUDIT k): on these copying tasks the position of the next word is the answer's content: pointed at
  it, Pythia's heads copy it (76 of 90 items). This shows the heads can copy a pointed token; it does not show what else of the
  task the hosts hold. What crossed from the donor in every result of this study is a position, and the donor computes it worse
  than a script that knows the answer. The results on four hosts are a fact about hosts' copy heads being pointable from
  outside, with another network's attention weights as one way to point them. Nothing here or before shows reuse of anything
  other than a position.
- **Not shown:** the same control on H, DeepSeek-Coder and SmolLM2; swap with the fixed pointer (`2828f39cb`); any task that is
  not copying.

## 2026-11-13, `contains_word` on H, the first task that is not copying: seven pairs read 27 of 40 test items against H alone's 22, mostly by turning H's default answer from Yes to No; by the rule written before the read, not moved

Counts by bytes (the test list also decoded: the same 27); not yet read by an independent reader. What runs: the whole donor F
beside H at the prompt's last row; seven H heads read F's attention weights; H writes Yes or No.

- **Run:** `wire_2s_h` (from `a0724b3f8`; `results/wire_h_contains_word/`), after `wire_2q_h` exited on its first batched sweep
  (`KeyError: 'kv_batch'`; `meta/FAILURES.md`). Every gate true. Fit items: 10 Yes and 10 No golds on which F writes the gold;
  F is right on 26 of 30 Yes and 30 of 30 No candidates; H alone is right on 11 of the 20.
- **Search:** the first-order screen's 1,500 pairs over all of F's heads, scored: best `seq` +0.034, 54 above 0.02, none above
  0.05. The greedy by `seq` stopped after 7 pairs (`seq` 0.113, `exact` 0.75; H alone 0.55):
  (10,13)←(12,6), (9,4)←(1,12), (10,5)←(11,3), (9,2)←(12,6), (11,0)←(7,14), (11,5)←(12,6), (9,15)←(12,11).
- **Read** (right; Yes written; right on Yes golds; right on No golds):

  | wiring | select 30 (18 Yes) | test 40 (20 Yes) | fresh 20 (9 Yes) |
  |---|---|---|---|
  | H alone | 19; 27; 17; 2 | 22; 34; 18; 4 | 8; 17; 7; 1 |
  | 7 pairs, F's weights | 23; 11; 11; 12 | 27; 13; 10; 17 | 13; 4; 3; 10 |
  | 7 pairs, S's weights | 16; 6; 5; 11 | 18; 4; 1; 17 | 11; 2; 1; 10 |
  | 7 pairs, F's weights from another item | 17; 11; 8; 9 | 22; 10; 6; 16 | 13; 4; 3; 10 |

- **The rule** (`GRAFT.md` step 36, written before launch): moved only if the pairs are at least 8 items above H alone on the
  test list and neither answer's right count falls by more than 2. Here: 5 above, and right-on-Yes falls from 18 to 10. Not
  moved; the prediction (a Yes or No is not a position, so weights pairs do not carry it) held.
- **Reading:** H alone says Yes to almost everything. The wiring turns that around, and so do the same heads fed from S or
  from another item. F's own-item weights keep somewhat more Yes golds right than the controls on the test and select lists
  and not on the fresh list: not shown at 40 items (pairs minus another item's weights +0.125, −0.025 to +0.275; AUDIT k). The donor alone reads about 0.97 on this task (`join_3`), so nearly all of its skill here stays
  behind. With step 41: through attention weights a position crosses, and on a task where the answer is not at a position,
  close to nothing does.

## 2026-11-13, the pointer read again with the fixed pointer, and each Pythia head alone: 94 of 120 against F's weights' 50; the 11 heads that copy best from a pointed token are 11 of the 15 the search on the donor's weights chose

Counts by bytes; a control that uses the gold; not yet read by an independent reader. What runs: Pythia with host heads reading
either F's attention weights (the donor beside it) or the hand-made pointer (no donor weights; F and S still parse the text to
set the deciding rows).

- **Run:** `wire_3l_pythia` (`i-08946604b4f4dd973`, from `a0724b3f8`, the pointer on whole host tokens;
  `results/wire_pythia/step41b_*`).
- **Select list** (del, ins, sub, swap): alone 8 (1, 4, 3, 0); 15 heads, F's weights 50 (9, 20, 14, 7); 15 heads, pointer 94
  (21, 28, 27, 18); 27 heads, F's weights 60 (12, 19, 18, 11); 27 heads, pointer 92 (18, 28, 27, 19). The earlier read with
  the weaker pointer gave 93 and 91.
- **Each of the 384 heads alone with the pointer** (`seq` on the 80 fit items, `step41b_oracle_heads.jsonl`): head 10.9
  +0.501, 10.0 +0.390, 12.15 +0.353, 10.8 +0.276; 15 heads above 0.1; 60 above 0.02; of the 40 best, 15 are in layers 10
  and 11.
- **Against the search on the donor's weights:** of its 15 heads, 11 are the 11 best of 384 by the pointer; the other four
  rank 39, 93, 311 and 374. Of the 12 it added later, 11 rank 12 to 61. Rank correlation over the 384 heads between the best
  single-pair `seq` with F's weights and the `seq` with the pointer: 0.70; 16 heads in both top twenties.
- **Reading:** the wiring that a search on the donor's weights finds is, for the most part, the host's own set of heads that
  copy from where they are pointed, and that set can be read from the host with no donor weights in one sweep of 384 specs
  (about four minutes).

## 2026-11-13, `spell` and `spell_inverse` on H: ten pairs lower H from 46 to 33 of 80 test items (decoded), and the two controls lower it as much; not moved

Not yet read by an independent reader. What runs: the whole donor F beside H; ten H heads read F's attention weights; H writes
the spaced letters (`spell`) or the word (`spell_inverse`).

- **Runs:** `wire_2t_h` stopped at known answer 7, rightly (a `spell` fit item inside the select list; `meta/FAILURES.md`).
  `wire_2u_h` (from `a794c53f2`; `results/wire_h_spell/`): every gate true; fit items 19 and 20, all items H gets wrong; H
  alone decodes 8 of 20 check and 25 of 60 select items.
- **Search:** 1,500 screened pairs; best `seq` +0.096; greedy by `seq` stopped after 10 pairs (`seq` +0.396, `exact` 0.28).
- **Read** by count (per task `spell`, `spell_inverse`): select 60: alone 25 (22, 3), pairs 15 (9, 6), S's weights 20, another
  item's 16. Test 80: alone 46 (26, 20), pairs 30 (16, 14), S's weights 33, another item's 34. Fresh 40: 12, 11, 11, 11. The
  decode of the pairs on the test list: 33 of 80 (16, 17). The count is below the decode because 25 test items are right by
  bytes in other tokens; on spaced letters the decode is the number.
- **By the rule** written before launch (`GRAFT.md` step 36): not moved; the prediction held.
- **Reading:** the wiring breaks items H had right and gains none that the controls do not gain. The search climbed anyway
  because its fit items are only items H gets wrong. With `contains_word`, both tasks that are not copying a word from the
  prompt show nothing crossing through attention weights.
- **For the next search on any task where the host is right on a good share of items:** the fit set must hold items the host
  has right, so that breaking them costs score (done for the Yes/No tasks in `1c0af8c3c`; not for the others).

## 2026-11-13, a map fitted between the two models' residuals: on H the fine-tuning's change to the donor's late residual carries `contains_word` (33 of 40 test, 19 of 20 fresh; alone 22 and 8; another item's vectors 23 and 11); on Pythia the same grid moves nothing

Counts by bytes; not yet read by an independent reader. What runs: the whole donor (F and S) beside the host; at the answer row
a donor residual goes through a linear map and is added to the host's residual; the host writes Yes or No. The map is fitted in
closed form (ridge with a bias) on ordinary prompts without answers, rows matched by byte span; for F minus S it is fitted
from S's site and the difference goes through its linear part (`GRAFT.md` step 42; `1d1f69405`; review
`review_2026-11-13_wire_site.md`, no blocking defects).

- **Runs:** `wire_2w_h` (H) and `wire_3p_pythia`; every gate true on both. The grid: the donor's residual at layers 4, 8, 12, 15
  and 16, as F minus S and as F, into the host's residual at the proportional layer and at the final norm's input, scales 0.25,
  0.5 and 1; each spec beside S in F's place and another item's vectors (54 specs, 163 with controls and the host alone).
- **The maps** on held-out ordinary rows: about half the mean predictor's error on both hosts (H, layer 15 into the final
  input: 0.468 against 0.901; Pythia, layer 15 into 24: 0.392 against 0.809). A map fitted on randomly paired rows is at the
  mean predictor's level. F minus S through the fitted map moves the fit score more than through the random map at equal
  energy on H (0.233 against 0.057) and not on Pythia (0.244 against 0.262).
- **H, select** (30 items; alone 19): one spec passes the rule written before launch (3 above the host alone and above both
  controls): F minus S at residual 15 into the final norm input, scale 1: 24; S in F's place 19; another item 17. Its
  neighbours: residual 16 into the final input 18, 20, 15 at the three scales; residual 12 into the final input 20 at 0.5;
  every F spec (not the difference) 17 to 19.
- **H, the held-out read** (right; Yes written; right on Yes golds; right on No golds):

  | wiring | test 40 (20 Yes) | fresh 20 (9 Yes) |
  |---|---|---|
  | H alone | 22; 34; 18; 4 | 8; 17; 7; 1 |
  | residual 15, F minus S, into the final norm input, scale 1 | 33; 22; 18; 15 | 19; 8; 8; 11 |
  | with S in F's place | 22; 34; 18; 4 | 8; 17; 7; 1 |
  | with another item's vectors | 23; 22; 13; 10 | 11; 12; 6; 5 |

  Moved, by the rule: 11 above H alone and the zero write, 10 above another item's vectors, right-on-Yes kept and right-on-No
  from 4 to 15.
- **Pythia, select** (30; alone 12, it writes No every time): 51 of 54 specs stay at 12; the largest is 18 (residual 8 as F into
  residual 12, scale 1) with controls 16 and 17. No spec passes; no held-out read.
- **Reading:** the first thing that is not a position to cross with its controls failing. It is the donor's decision, late in
  the donor, written at the host's output end through a fitted map: the host reads it out and computes nothing further with
  it. It crosses into a host of the donor's own family and not into Pythia, although the maps predict ordinary text equally
  well on both. Nothing at an inner layer moved either host.
- **Not shown:** above the donor alone (about 0.97); an inner-layer write that the host builds on; a host of another family;
  the edit tasks through this part (Pythia's grid is running as `wire_3o_pythia`).

