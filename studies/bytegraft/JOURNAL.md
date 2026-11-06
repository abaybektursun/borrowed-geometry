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
