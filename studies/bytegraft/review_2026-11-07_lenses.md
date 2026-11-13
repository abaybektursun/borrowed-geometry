# Review of the plan under two lenses, 2026-11-07

**Answer.** The plan is sound and already counts patches in neurons; two changes make it reach a real result sooner and make it the test the user wants. First, the LLM agent enters at the first number instead of at round 3: a reader run after every data read, editors from the first P0 in parallel with round 2, and a planted-defect control with a known answer as the known-answer run. Second, every `dev` read goes through a teacher-forced scorer beside `decode`, checked at 99.5% agreement, so each editor run learns 3 to 5 times more per kernel-second. The clean-neuron hypothesis enters as a written working hypothesis with four predictions and their refuters, two cheap reads that test it (reader and writer slices of a neuron; the last k body layers), and a neuron map in the editor's data folder. The first set of rounds stays under its ceiling: about 143 L40S GPU-h against 159 before, 12 editor runs plus 4 reader runs and 1 control run inside the $225 of tokens. Nothing new was run; every number below names its artifact.

Lenses, in the user's words (2026-11-07): "we must embrace the clean neuron hypothesis as well as bitter lesson of interpretability: using LLM agents and engineering rather than math to gain practical advantage. Make sure everything is optimistic, ambitious, correct, efficient."

## 1. The two lenses, in the sources' own words

Source: Cammarata, "Neural Networks Are Already Clean", Goodfire, Oct 2026, `essay.md` read in full on 2026-11-07 by an Opus reader (quotes verbatim, each under 125 characters).

| lens | the essay says | what it means here |
|---|---|---|
| clean neurons | "A new computation doesn't necessarily need its own neuron." "It can begin as a local extension or composition of existing machinery, like the umbrella's off-ramp to 'bee'". On the 7.06M ConvNeXt taught that an umbrella is a bee: "The umbrella neurons faded and existing bee neurons came on, nearly all of it in the last three blocks", and "swap just those into the original model, and it says 'bee.'" | The skill F has and S lacks is predicted to be a circuit through existing neurons, late in the body, with readers and writers retuned rather than new neurons grown. Patches are neuron-indexed, and the first question is which neurons |
| clean neurons, precision | "Remove the eight neurons with a Santa negative side and Santa falls from near-certain to 6%" | Tens of neurons can carry a behavior. A patch of 10⁵ numbers is 16 neurons here |
| clean neurons, hand edits | "neurons aren't really for copying; they're for computing distinctions". "Gradient descent is a much better fine-tuner than we are" | The essay's own hand-built code into InceptionV1 "often never worked". Direct editing sets the structure and a short gradient pass on the support makes it cohere: I10, the user's idea, is the answer to this |
| bitter lesson | "Maybe there's a bitter lesson for interpretability too": "scaling ordinary investigation beats engineering a clever new decomposition." "Capable agents were built for other work, and modern architectures were chosen because they learn well." "So maybe all we have to do is plug one into the other." | The agent reads the diff, proposes, edits and measures, at scale. Harness, tools and data capture are the leverage. Decompositions (SVD frames, whitening, Gauss-Newton, Procrustes: K9, M6, M13, A4) stay on the list as tools the agent may call. None leads |

Our own record on neurons: `studies/already-clean/results/RESULTS.md`, one-job fractions 0.597 (Q4B), 0.563 (G4), 0.518 (O7) under strict thresholds, UNK 0.32 to 0.41 and UNREL at most 0.013. The neuron basis is legible enough to work in, and the UNK share belongs to the observer. The explain pipeline that produced it exists at `infra/pg/neurons_harvest.py` and `neurons_explain.py`.

Sizes, from `SPEC.md` §3.1 and §3.2: 16 body layers, H 2048, I 8192, 131,072 neurons, one neuron 3H = 6,144 stored numbers. So a patch of 10⁴ numbers is 1.6 neurons, 10⁵ is 16, 10⁶ is 163, 10⁷ is 1,628 (1.2% of neurons), 10⁸ is 16,276 (12%).

## 2. What the plan already does right

- Patch size is counted in stored numbers and a neuron is the natural unit (§3.2). `rank_delta` ranks neurons by ‖Δ(n)‖, by gradient-Δ dot and by gradient norm; `ablate` and `prune` work on neuron groups; `neurons.npz` saves per-neuron activation per task group for every entry (§6). The curve of accuracy against neurons kept, with the top-‖Δ(n)‖ selector is already the clean-neuron prediction A2 of `studies/already-clean/THEORIES.md` (restore the few changed neurons, against an equal-count random set). It was not named as such.
- The editor has full power (C8): weights, autograd, GPU code, `fit`, `solve`, `prune`. That is the bitter-lesson design.
- The scoreboard is strict where it must be: fresh `check` per round, held-out set scored once, paired bootstrap, shuffled patches, random masks, three-number readouts, registered failing inputs.
- The gap is mostly a text-editing procedure, not letters (`JOURNAL.md` 2026-11-05: word tasks S 18.7, F 77.7, O 18.3), S's body equals O's by hash, and O lacks the skill too. So W2, carrying the patch into the token decoder on the same neuron indices, is a clean test of the circuit hypothesis and a result of its own.

## 3. Findings and amendments

Each row: what was found, what changes, what it costs, and the observation that would show the change was wrong. Amendments are applied in `SPEC.md` v2.5; the changelog is §1.1 there.

| # | finding | amendment | cost | refuted by |
|---|---|---|---|---|
| F1 | The LLM enters at round 3, after about 90 GPU-h of scripted reads, and has no role in diagnosis. Under the bitter lesson the agent should do the ordinary investigation from the first number | **Reader runs.** After stage A, stage B, round 3 and round 4, one Opus run with no GPU reads the saved data (swap map, layer map, curves of accuracy against Δ kept and with one slice kept, neuron map, per-task first-error positions, samples) and writes `rounds/Rk/DIAGNOSIS.md`: where the skill lives, what kind of change, a predicted S50, and ranked patch plans each with its refuter. It also drafts the `lessons.jsonl` rows. **Editors start from the first P0**, after stage B, on a second instance while round 2 runs. `bytegraft-nonllm-1` is tagged on the recipes as coded before the first editor turn; script-chosen hyperparameters stay allowed (§4.2) | about $3 to $8 of tokens per reader run, no GPU | the reader's predicted S50 and part are no closer to the measured ones than the grid's defaults (Y2, Y3) over two rounds; editors that start before round 2 commit no better than the scripted continuation at the same seconds |
| F2 | `decode` runs at 0.23 s per item (`results/bytegraft/smoke/rehearsal_1/`), so one `dev` read is about 280 s and the harness charges by clock. Every editor read is 4 times slower than planned | **`decode_tf`, the teacher-forced scorer, as the `dev` scorer**, idea Q3. One forward on context plus gold through the model's own parse; an item is correct when the folded argmax equals gold at every answer position and no stop class wins earlier. Agreement check G-TWIN: agreement with `decode` at least 99.5% on `dev` for S, F, two swap states and α = 0.5, with both directions of disagreement counted and 5 disagreeing items saved; speedup at least 3×. Else CANCELLED and `decode` stays. `check` and `sealed` stay on `decode`. J0b's 1, 2 and 4-process `decode` read runs in the same job | 0.3 GPU-h for the check | agreement under 99.5% on any state, or a patch whose teacher-forced score and `decode` scores differ by more than 1 point |
| F3 | No written hypothesis says where the skill should be or what kind of change made it | **§2.4, the circuit hypothesis**, with predictions: (a) top-‖Δ(n)‖ neuron copy reaches half the gap by 10⁷ and beats random neurons at every patch size; (b) the last k body layers from F reach half the gap at k ≤ 6 of 16; (c) at S50 one slice of each neuron, gate-projection rows or down-projection columns, gives at least 60% of the whole-neuron gain at a third of N; (d) the carrying neurons' jobs on S are adjacent to the skill: quotes, instruction words, letters, copying | none | (a) random neurons match at every patch size; (b) k must reach 12 or more; (c) no slice beats a third; (d) the reader names unrelated jobs for most of the top 50 |
| F4 | The 5-part swap has no depth resolution, and the essay's one experiment was decided by depth | **Layer map** in stage A: body layers from F into S, single layer (16 reads) and last k (16 reads), on `dev` by the teacher-forced scorer | 1.2 GPU-h with the teacher-forced scorer, 2.5 without | both maps flat within 2 paired SE |
| F5 | The curve of accuracy against neurons kept treats a neuron as all or nothing. The essay's unit of change is an input row (gate projection) or an output column (down projection) | **Accuracy with one slice kept** at S50 and S50/10: the same top neurons, gate-projection rows only, up-projection rows only, down-projection columns only; 6 entries | 1.4 GPU-h | no slice reaches 60% of the whole-neuron gain |
| F6 | The editor's data folder holds activation means per task group but no contexts, so the editor cannot read what a neuron does | **Neuron map** in the editor's data folder: for the top 300 neurons by ‖Δ(n)‖ and the top 100 by task contrast, the 20 strongest contexts per sign on S and on F over D_c and D_o (byte windows, 128 before and 16 after), built once with the running top-K pattern of `neurons_harvest.py`; helper `top_contexts(layer, neuron, model, k)`. The reader run writes a job line for the top 100 from these contexts; explanations are labelled exploratory and no claim rests on them | about 0.5 GPU-h once per set of rounds | the editor's turns never read it, or picks made with it score no higher than picks made from `rank_delta` alone |
| F7 | The live editor test run has no known answer, so it cannot show what the editor instrument outputs when the answer is known | **R1 as the known-answer run.** F_def: zero the down columns of the 100 top-‖Δ(n)‖ neurons in F's layers 12 to 15, measured first by the teacher-forced scorer, with the set raised to 300 neurons if the drop is under 5 points. The editor gets F_def as its recipient, F as the donor, the planted size as its cap, and the same tools and allotment. Pass: a commit within 2 points of C(F) at or under the planted N. Fail: fix prompt or tools, new goal hash, rerun, and the lesson is saved before any real run | 1 run, about 0.5 GPU-h and at most $25 | the editor restores within 2 points, then the real runs commit nothing at the same allotment; this would mean the control was too easy, and R1 moves to a 1,000-neuron defect |
| F8 | The first confirmed number lands after round 5, about 159 GPU-h | **Interim W0 read** at the close of round 3: the smallest entry of any class whose §10 rows all pass on `check`, read once on its own held-out draw `sealed_w0` (250 words and sentences per task set, 3,000 items), W0 only. W1 keeps the close of the set of rounds. Supply: 1,850 words per set of rounds, four sets of rounds at 7,400 with length 4 at 888 of 898 (§3.4) | about 1.5 GPU-h | none; it is a schedule, not a claim |
| F9 | W2 has no early read, and the body is shared with O by hash | **F's body into O** at α = 1 and 0.5, `token_decode` on `dev`, in stage A | 0.2 GPU-h | O with F's body scores no higher than O; then the transfer needs the encoder or decoder, and §11.1's next moves apply |
| F10 | Four fixed limits kill healthy jobs (`JOURNAL.md` 2026-11-07, two kills of a healthy rehearsal). The user's rule: interval checks, no limits | **The renewal** (HANDOFF step 1), with one design correction: the streamer's own S3 uploads every 30 s move the network counters, so network cannot be evidence by itself. Progress in a 5-minute window is any of: CPU seconds of any Python in the job's tree moved; GPU use above 0 in any `dmon` sample; a file under `out/` other than `dmon.log` changed; `net_rx_bytes` grew by at least 1 MB (a download). The loop touches `out/loop_alive` on every request and stream event, so an editor waiting on Opus counts. Initial scheduled stop at 25 minutes, renewed to now + 20 on progress, and after 3 idle checks it is not renewed. The kernel's 55-minute cell cap and the editor's wall deadline become the same health check on the kernel cgroup. The kernel-seconds, turns, dollars and 3-`check` allotments stay: they are the measured resource every arm gets in equal amount, so the scoreboard compares like with like (the recommendation in HANDOFF §7, taken as the working assumption until the user says otherwise) | 3 tests on a cheap instance | a sleeping job survives 25 minutes; a computing job past twice the old budget is killed; a killed renewal loop leaves an instance alive past the last renewal plus 20 minutes |
| F11 | The goal text names no hypothesis and no map | **Goal text v2** adds three lines: the circuit hypothesis, where the map is, and that `fit` on a chosen support is the coherence tool. New hash, logged | none | editors with v2 commit no better than the known-answer run R1 did with v1 |
| F12 | HANDOFF §12: WeightLoop was not found | Read 2026-11-07 (HTML, by the same reader): a fixed LLM-written editor on a 3.6M-parameter gene-effect predictor edits 16 of 128 readout weights from assay feedback, gains of +0.0003 to +0.021 in a normalized ranking utility, no language model, no skill, no non-LLM editor and no gradient baseline. In form it is `default_replay`, a script written once and run on feedback; in substance it is readout tuning. Our class `N` recipes are not new as an idea. W1's contrast is still untested anywhere. Recorded in `LIT_surgery.md` §8 | none | |

## 4. Correctness checks on the existing plan

| check | result |
|---|---|
| Ladder SE, §5.4: SE = k·100·√(d/n), d the discordance | right for a paired binary read; k from round 1 |
| S50 and P0 chosen on `check`, round 3 block scored on round 4's fresh `check` | selection and scoring are on disjoint draws |
| C(p) with Yes/No tasks at chance giving 8.3 points | adjusted score in `broad`, printed beside C |
| `classify_heartbeats` reads the last two samples, 30 s apart | fine for `pg kill`'s guard; the renewal reads the window's first and last sample, so one slow cell cannot read as idle |
| `pg watch` reads a fixed `deadline_utc` | must read the schedule each poll under the renewal; the laptop reconciler is read for the same assumption before step 1 is tested |
| the rate table counts `dev` at 0.077 GPU-h and `check` at 0.15 | with the teacher-forced scorer `dev` falls to about 0.02; `check` stays |
| tokens for the first set of rounds: 12 editor runs at up to $25 | the smoke run cost $0.147 for 9 turns; 4 reader runs and R1 come from the same $225. If the measured cost of a full run exceeds $15, round 5 runs 2 editors |

## 5. Revised budget for the first set of rounds

| stage | L40S GPU-h before | after | why |
|---|---|---|---|
| preliminary measurements, with the agreement check, R1 | 1 | 3 | agreement check 0.3, L4 to L6 about 2, R1 0.5 |
| round 1 stage A | 35 | 22 | `dev` reads by the teacher-forced scorer; plus layer map 1.2, accuracy with one slice kept 1.4, O reads 0.2, neuron map 0.5 |
| round 1 stage B | 13 | 11 | fits dominate and are unchanged |
| `hnetroom` | 5 | 5 | |
| round 2 | 34 | 26 | 32 fits unchanged, reads by the teacher-forced scorer |
| round 3, in parallel with round 2 | 28 | 28 | 5 editors, 4 class `N` continuations, reads |
| interim W0 held-out read | 0 | 3 | |
| round 4 | 21 | 21 | |
| round 5 with the reserve for the held-out read | 20 | 20 | |
| **first set of rounds** | **159** | **143** | |

Wall clock falls more than GPU-h: round 3 no longer waits for round 2, and the first confirmed number is W0 after round 3.

## 6. Order of work

1. Step 1, the renewal, with its three tests on a cheap instance.
2. Preliminary-measurement job: L4, L5, L6, G-TWIN, the process read, F's body into O. Then R1 as the known-answer run.
3. Pre-registration 1. Item-set build with the real seed. Neuron map.
4. Round 1 stage A with the layer map and accuracy with one slice kept; reader run R-A. Stage B; reader run R-B. Tag `bytegraft-nonllm-1`.
5. Round 3 editors from P0 on one instance, round 2 on another. Reader run R-3. Interim W0 held-out read.
6. Rounds 4 and 5 as §8. Close of the set of rounds.
