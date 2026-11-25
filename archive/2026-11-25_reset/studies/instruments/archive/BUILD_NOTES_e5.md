# BUILD_NOTES_e5 (builder-E5, branch research/inst-e5, 2026-11-04)

## What was built
- `infra/pg/instruments_e5.py`. (a) T1 `held_input`: forward pre-hooks on q_proj, k_proj, v_proj, gate_proj and up_proj of every given layer. `record()` stores the clean rms per layer, reader, batch and position. `hold(layers)` rescales each window position's reader input to that rms; positions before start and zero inputs (padding with a zero embedding) are left alone. `shift=1` and `fill=inf` are the failing inputs, and non-finite reader calls are counted per layer. The selfcheck shows the held clean forward is the clean forward bit for bit, and a probe sees the clean rms. (b) T2 `replaced_at` and `readout_marked`: E1's write at the marked token only. The post-hook asserts that down_proj got the clean input with only (row, marked position, idx) replaced. (c) T5 `layer_scales`, `residual_rms`, `column_norms`, `member_writes`, `abar_check`. `selfcheck()` covers all three parts.
- `infra/aws_pg/jobs/instruments_e5.py`, three stages:
  - `t12` subclasses E1's Job, so known, ā, X, B_t and the sets run E1's code. Pass 1 reads before, identity and free own/cross under u/e, which gives the known number first. Pass 2 reads before2 (recorded), heldclean, heldclean1 and heldclean_shift (heldclean_inf on the first pair only), then held, held1 and marked for each of the four sets. It also banks Olmo's T5 data.
  - `t4` runs `instruments_e1b.Job` unchanged with model key o7.
  - `t5` (`run_t5`) runs on gemma and Qwen from the weight cache.
- `infra/aws_pg/jobs/instruments_dryrun_e5.py` and `infra/aws_pg/steps/instruments_e5.json` (steps t12, t4, t5).
- `studies/instruments/scripts/`: `build_items_e5.py` (`inputs/e5_items.json`, sha256 `4a0ee5bf…`, manifest with every source sha256), `verdict_e5.py` and `figures_e5.py`. Dry-run artifacts are in `results/e5/dryrun/` (stdout, constructed grid, `figures/fig_e5.{png,svg}`).

## Dry run (`PYTHONPATH=. <harvest venv python> -m infra.aws_pg.jobs.instruments_dryrun_e5 --out <dir>`; full stdout `results/e5/dryrun/dryrun_e5_stdout.txt`), lines verbatim:
```
REAL INPUTS: E1's 56 pairs; e5_items o7 56 pairs (18/20/18) and 30 singles at revision 373bad25 (stage1-step1413814); T5 members g4 189, q4b 61
SIZE t12: 1233 readouts (617 under the hold or marked) = 14796 forwards + 1992 captures, 3.9 M tokens; units 5.0 min (held readouts x 1.5), wall 10.1 min
SIZE t4: at most 6366 readouts = 76392 forwards, 18.8 M tokens; units 19.7 min, wall 22.3 min
SIZE t5: 400 forwards, 0.10 M tokens, two loads; wall 2.8 min
ESTIMATE: at E1's measured L40S rate 15905 tokens/s, with 5 min of instance start and weight sync: 40 min, 0.67 GPU-h (spec 0.75; budget 120 min)
TINY t12 (6-layer bf16 Olmo 3, batch 8): 6 pairs, 121 arms banked, readouts 133; held clean = clean 0.0 (shifted scales 3.33e-01); inf fill non-finite 1.0; held readers' input rms = clean rms to 2.2e-03 (probe); the marked write changed 204 entries, all at (row, marked position, idx); free arms = an independent readout of the banked sets; pass 2's clean a_P = pass 1's; T5 capture mean = ā to 0.0e+00; 21 sample lines
TINY t4 (E1b's job, model key o7, 9-layer jittered Olmo 3): readouts 450 + 185 cached = the arm plan 635; identity 0.0, resample known 0.0, known ratio 0.0e+00, completeness 1.2e-03; 2 pairs with a member; E1b's check_tiny passes
TINY t5: o7 3 members, median write 0.905, ā check 0.0e+00; g4 10 members, median write 0.447, ā check 0.0e+00; q4b 10 members, median write 0.088, ā check 0.0e+00; ||d_k|| = the weights' column norm; residual rms vs output_hidden_states olmo3 2.3e-03 (without the MLP terms 0.31), gemma3 1.6e-03 (without the MLP terms 0.43), qwen3 1.9e-03 (without the MLP terms 0.08)
  tiny VERDICT_E5 exit 0
   RULE T1: C 0.0650 [0.0610, 0.0690] n 6 lines 0.05 / 0.025 -> cause 1 refuted
   RULE T2: C 0.0125 [0.0105, 0.0145] n 6 lines 0.05 / 0.025 -> the channel is the other positions (holds)
   RULE T4: N_T4 0.0880 [0.0880, 0.0907] n 6 lines 0.10 / 0.05 / 0.03 -> not separated
EXITS: {"green": 0, "t4_high": 0, "t4_low": 0, "t1_low": 0, "t1_mid": 0, "incomplete": 5, "known_off": 3, "failing_input_does_not_fail": 1, "room_T1_0.1": 4, "hold_shifted": 4, "known_excluded": 3, "nonfinite_inf": 4, "room_t1_identity": 4, "room_t2_identity": 4, "samples_missing": 4, "t4_completeness_wrong_layer": 3, "t4_identity_one": 4, "t4_known_wrong": 3, "t4_own_other": 4, "t4_planted_same_layer": 4, "t4_random_is_own": 4, "t4_resample_2abar": 4, "t4_samples_missing": 4, "t5_abar_half": 3}
INSTRUMENTS_DRYRUN_E5_OK
```
The three RULE lines are from the constructed bank (planted a_P values), not from a model. All 22 GATE lines on the tiny bank pass, and each gate's failing input fails.

## Estimate
About 93,600 forwards: t12 has 14,796 plus 1,992 captures, t4 at most 76,392, t5 400. That is about 23 M tokens. At E1's measured rate of 15,905 tokens/s on an L40S, the run takes about 40 min, or 0.67 GPU-h, against the spec's 0.6 + 0.15 = 0.75. The budget is 120 min. Held readouts are costed at 1.5 times a free readout; that overhead is assumed, not measured.

## Deviations and readings of the spec
1. T1's rule "≥ 0.05 with its interval above" is read as point ≥ 0.05 and lower end > 0.025, as T4's wording does with its lines. T2 uses the same rule ("the same lines"); the spec's T2 sentence names only the point.
2. Own-fall gates. room_T1 makes the held own fall ≥ 0.3 a gate that cancels T1; the spec says "Reported". room_T2 (marked own fall ≥ 0.10) is a builder addition, so that a T2 "holds" reading cannot come from a write that does nothing. Each gate's failing input is the identity arm.
3. Known-number tolerance: 0.005 on cross_u (0.0741) and 0.02 on own_u (0.4737). The failing input is the excluded construction's medians. The job records the known number and the verdict decides it, as in E1.
4. T4's high-background gate is reported and does not cancel T4. Erratum E1b-f measured it at 0.387 on Olmo, under its 0.5 line; applied as a gate it would cancel T4 by construction. All of E1b's other gates and failing inputs are read and carry the prefix t4_.
5. T5 details:
   - Members are the B_t members of side J's unexcluded cross sets (Olmo 34, gemma 189, Qwen 61, as OLMO_DIFFERENCES counts them).
   - The write is |ā| ‖γ_post ⊙ W_down[:,k]‖ s_l / rms(h_l), with h_l the residual after layer l, rebuilt as emb + Σ(attn + mlp). The rebuild matches hidden_states to 2e-3 on all three tiny architectures.
   - Each model is measured at the 200 positions that define its ā: E1's e1 positions for Olmo, E1b's for gemma and Qwen. The capture mean is asserted equal to the banked ā (exit 3).
6. Samples:
   - t12's `samples/e5.jsonl` holds 18 T1/T2 lines and min(3, members) Olmo T5 lines.
   - t5's `samples/e5.jsonl` holds the gemma and Qwen T5 lines.
   - T4's samples are E1b's `samples/e1b_o7.jsonl` (54 lines).
7. Olmo is downloaded once in t12 and kept for t4, which deletes it at the end. The steps use E1's corpus path for t12 and E1b's for t4 and t5; the two objects are copies of each other.

## Open questions
1. Holding q_proj and k_proj inputs is nearly a no-op, because Olmo's q_norm and k_norm divide out a per-position scale (up to eps). T1 effectively tests v, gate and up. Should the spec say so?
2. Only side J is read in t12, which is what the known numbers and the question use. Side O, random arms and members-alone arms were not built.
3. The coordinator uploads `inputs/e5_items.json` to `results/instruments/e5/inputs/` and the steps file to `results/instruments/e5/1/steps.json` before launch. E1's items are already at `results/instruments/inputs/e1_items.json`.
