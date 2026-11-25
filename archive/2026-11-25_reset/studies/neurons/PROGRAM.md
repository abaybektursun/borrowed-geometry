# The clean-neuron program

Written 2026-11-04 (consolidation phase 0). Names follow `GLOSSARY.md`; banks are in `BANKS.md`; the claims register is `CLAIMS.md` and the queue is `NEXT.md`. Every standing result below is a sentence copied from a study's RESULTS file, with its label and the artifact it resolves to.

## The question

Do single MLP neurons of open language models compute one thing, and when a neuron's strongest passages fall into several clusters, are those clusters wired through the same main inputs? The model is `allenai/Olmo-3-1025-7B` at 16 training checkpoints (T_0 to T_15) unless named; two more models (`Qwen/Qwen3-4B-Base`, `google/gemma-3-4b-pt`) and `Qwen3.5-0.8B` enter where stated.

## The chain of studies, in date order

1. **already-clean (D1), 17 to 25 October.** Harvested every neuron's strongest passages at 16 checkpoints, had a model explain and cluster them, and tested whether later-born clusters are related to the oldest one (`studies/already-clean/results/RESULTS.md`).
2. **neuronoff, 25 October.** Zeroed single poles in Q4B and G4 and compared the NLL increase of explained and unexplained poles; the per-pole positive control failed, so the labels were cancelled (`studies/neuronoff/CLOSEOUT.md`).
3. **neuronrw, 26 October.** Asked whether a pole writes what it reads; no headline under the frozen rules (`studies/neuronrw/RESULTS.md`).
4. **neuronshow, from 26 October.** A demonstration study of steering single neurons (`studies/neuronshow/RESEARCH.md`; its re-runs of posted recipes, `COMBO_RESULTS.md` among them, moved to `studies/reproductions/neuronshow_recipes/` on 2026-11-04); no frozen rule decides.
5. **unite, 31 October to 1 November.** Asked whether a pole's later-born clusters share main inputs, against fake two-neuron poles and two halves of one cluster (`studies/unite/results/RESULTS.md`); not closed.
6. **reuse, 1 to 3 November.** Replaced one cluster's main inputs and read the pole on another cluster, at birth and at T_15, through SPEC to SPEC12 (`studies/reuse/results/RESULTS.md`).
7. **alwayson, 2 to 3 November.** Asked whether the 128 loop-writing neurons of a released Qwen3.5-0.8B edit are always-on neurons, then applied the edit to the always-on columns (`studies/reproductions/alwayson/results/RESULTS.md`).
8. **instruments, 3 to 4 November.** Tested the program's three instruments: the written value, the attribution ranking and the clusterer's partition (`studies/instruments/results/RESULTS.md`); E6b, unblinded on 5 November, was read the same night (errata E6b-a to h) and the study is closed.
9. **mechanics, 4 November.** Screened every OLMo-3 neuron's response to repeated random-token sequences for computations that are not about the text's meaning (`studies/mechanics/results/RESULTS.md`).

Replications and checks of other people's published claims (EVILQWEN, ALWAYSON, INSTRUMENTS E2, NEURONSHOW's re-runs of posted recipes, field notes) are kept apart from this chain in `studies/reproductions/` (`studies/reproductions/README.md`); ALWAYSON keeps its place above by date.

## Standing results

**already-clean** (artifact: `S3:results/neurons/w5/verdict/metrics.json`, sha256 a95bfa57…; not on local disk)
- Frozen: "Q1: under explanations that pass §6.1, one-job fractions are 0.597 (Q4B), 0.563 (G4) and 0.518 (O7), with UNK 0.32–0.41 and UNREL at most 0.013; cross-model label kappa 0.07–0.18."
- Frozen: "The unrelated share of late-born clusters is p_u = 0.265 [0.211, 0.321], lower bound above the 0.20 rule, from A = 0.812 over 1,238 late-born clusters against a_ctrl = 0.924 on S's own 600 controls (judge anthropic/claude-sonnet-5-5, prompt 11b5fd81…, validity gate pass); with clusters born at the device boundaries T_7 or T_15 left out it is 0.275 [0.220, 0.332] (labelled sensitivity, checker F2)."

**unite** (artifact: `studies/unite/results/j4/verdict_gradient.json`; awaiting a different model's review)
- Frozen: "On the primary gradient readout, late-born clusters on O7 have median T 0.356 [0.307, 0.384] at birth, above the fake-pole median 0.159 [0.105, 0.216], so H_grown is not refuted, and no shared input also holds, p 0.578 [0.522, 0.632]."

**reuse**
- Frozen (SPEC4, `studies/reuse/results/birth/verdict_birth.json`): "Over 91 live fresh cases on 58 neurons, s′ 0.120 [0.080, 0.160] against the s null′'s 95th percentile 0.060."
- Frozen (SPEC4, same verdict): "I′ 0.207 [0.156, 0.291] over 149 live cases against null′ 0.012 [0.002, 0.024]."
- Frozen (SPEC9, `studies/reuse/results/sameweights/verdict_sameweights.json`): "H_weights refuted on both sets: a pole's two clusters share their main inputs (s_O 0.140 and 0.160 at T_15) far beyond what other neurons' contexts read through the same pole share with either, on contexts where the pole is silent (s_swap 0.013)."
- Frozen (SPEC10, `studies/reuse/results/sharedinputs/verdict_sharedinputs.json`): "On the 43 fresh cases (17 neurons) I_O is 0.255 [0.156, 0.363] and I_K 0.332 [0.168, 0.433], d −0.046 [−0.091, 0.030] (the upper end 0.030 at every seed 0 to 9), the interval below 0.05 (X1f); I_O exceeds I_K in 44% of cases."
- Frozen (SPEC11, `studies/reuse/results/sharedbirth/verdict_sharedbirth.json`): "H_old-at-birth refuted on both sets: at the newer cluster's birth checkpoint its dependence on the older cluster's main inputs is not larger, by the 0.05 line, than its dependence on the main inputs of another cluster of the same pole that exists at that checkpoint."
- Frozen (SPEC8, `studies/reuse/results/birthobject/verdict_birthobject.json`): "E1 not separated: the threshold-free break of J/O* lands within one grid step of UNITE's birth in 0.307 [0.225, 0.395] of cases, a point above the shuffled-births 95th percentile of 0.283 with an interval that spans it."
- Frozen (SPEC12, `studies/reuse/results/lowlayer/verdict_lowlayer.json`): "E1 not separated: the break of log J/O* lands within one step of the birth in 0.440 [0.329, 0.545] of the 84 cases (37), and the within-set shuffled-births null's 95th percentile is 0.405."
- Cancelled (SPEC B, `studies/reuse/results/ab_primary/verdict_heads.json`): "SPEC B is an instrument artifact under its §2: the room gate fails, and the instrument cannot separate same-cluster reads from the fake-pole null at h 10."

**alwayson**
- Frozen (`studies/reproductions/alwayson/results/verdict/verdict.json`): "H_on refuted: 117 of the 128 loop-writing neurons are outside their block's top 1 percent by |ā|; 11 are inside, against a line of 32."
- Exploratory (`studies/reproductions/alwayson/results/edit/verdict_edit.json`): "Exploratory: the always-on edit lowers the repetition share by 0.090 [0.000, 0.175], 0.30 of the editor's reduction, and the amendment's E1 does not separate the hypotheses: ρ^rep = R_2^rep/R_1^rep = 0.295 [0.000, 0.532] contains the 0.5 line (seed 1: [0.018, 0.533]; no draw dropped)."

**instruments**
- Frozen (E1, `studies/instruments/results/e1/verdict_e1.json`): "On the excluded sets the reuse score is 0.293 [0.216, 0.356] under zero and 0.300 [0.233, 0.360] under the median against 0.294 under the mean (R3 −0.003 and +0.008), and 0.362 [0.318, 0.427] under resample (+0.068 [0.036, 0.119]); exclusion and resampling are not two routes to one number (R2 0.128 [0.079, 0.177], the routes do not agree)."
- Frozen (E1b, `studies/instruments/results/e1b/verdict_e1b.json`): "Neither model shows Olmo-3's median null; R5 reads "no term to remove" on both and H_model is refuted."
- Cancelled (E2, `studies/reproductions/instruments_e2/results/verdict_e2.json`): "The pilot's cut share 0.96 fails the gate's cut clause (unreachable at any cap: the editor's own 32,768-token eval cuts 93 percent of base answers); every other gate passes with its failing input failing, and the positive control reads 0.317 [0.247, 0.383] against 0.15."
- Exploratory (E4, `studies/instruments/results/e4/verdict_e4.json`): "r(I_zero, s_proxy) = 0.808 [0.759, 0.849] over 277 cases (bootstrap over 234 neurons; prediction 0.5 [0.25, 0.7]) and r(I_zero, s_true) = 0.868 [0.841, 0.895]; the fit I = 0.040 [0.016, 0.062] + 1.553 [1.453, 1.671] s_true under zero, where R2's slope clause flips with the seed (seed 1 [1.449, 1.679]); under the mean value, the value the program's fit used, the slope's and intercept's intervals contain 1.45 and 0.08 on three seeds, so the program's fit generalizes there."
- Frozen (E5, `studies/instruments/results/e5/verdict_e5.json`): "Writing the value at the measured token alone leaves a cross fall of 0.005 [0.002, 0.010] against 0.074 [0.053, 0.102] when every position is written; the own fall at the marked token alone is still 0.38."
- Frozen (E6c, `studies/instruments/results/e6/verdict_e6c.json`): "E6c: the program's reuse result survives the marked-token-only instrument."
- Frozen, read with qualifications (E6b, `studies/instruments/results/e6/verdict_e6b.json`; errata E6b-a to h): "E6b: the term is in OLMo-2 too; it belongs to a bundle of properties the two OLMo models share, not to Olmo-3's training run."

**mechanics** (artifact: `studies/mechanics/results/screen/1/verdict_mechanics.json`)
- Frozen: "R1 holds: 1,336 neurons rise on the second pass of a repeated random-token sequence by a fifth or more of their natural scale, against a null of 0; 1,237 fall by as much, so the repeat changes about 2,600 neurons, half each way (erratum O-a)."
- Frozen: "R2 refuted on its point value: removing the top 8 induction heads leaves 0.771 [0.706, 0.839] of the top 100 neurons' excess (line 0.75); 8 random heads leave 0.980 [0.957, 0.994] and the 8 prefix-matching heads with negative copying 0.990 [0.981, 1]."
- Frozen: "R3 holds: the top 100 induction neurons' strongest corpus passages carry a repeated-sequence continuation at the marked token in 0.16 [0.11, 0.24] of cases against 0.02 [0.02, 0.04] for layer-matched random neurons, a ratio of 8 [4, 12] (line 2)."
- Cancelled: "R4 cancelled: the rule had no room."

## Open items

- instruments E6b (OLMo-2) was unblinded on 2026-11-05 01:25Z (Result 34) and read at 02:05Z (errata E6b-a to h); the study is closed.
- The instruments science sanity read (`studies/instruments/results/reads/sanity/SANITY_science_instruments.md`) has no errata yet: the zero value halves the deep third's reuse score (0.218 to 0.112), E1's resample is a per-neuron constant, and E2's arm differences belong to the 10-gram flag rather than to terminal loops.
- unite awaits its different-model review.
- mechanics NEXT item 0 (the control forward) is the next measurement, and the first to be written on the library.
- The already-clean numbers resolve only to a bank on S3; they cannot be checked offline.
- No instruments GPU run carries a dollar figure.

## Where the work lives (added 2026-11-05)

- The program's main line is the branch `clean-neurons`, worktree `/Users/abaybektursun/projects/interp_research-clean-neurons`, created 2026-11-05 from `main` at `cd031af32`. Its first four commits merge every clean-neuron branch open at that time: `consolidation/docs` (which already carried `docs/consolidation`, `docs/walkthrough-2026-11-02`, `fix/instruments-results-errata`, `research/inst-sanity`, `research/mechanics` and `research/mechanics-sanity`), `consolidation/lib`, `science/public-check` and `walkthrough-slider`. The older clean-neuron branches (`research/reuse`, `research/sharedbirth`, `science/realizednull`, `neurons/explore`, `neurons/show`, `drafts/already-clean`, `research/neuronlineage`, `loopanswer`, `whichcols`, `neuronslider`) were already inside `main`.
- New clean-neuron work branches from `clean-neurons` in its own worktree and merges back into `clean-neurons`, not into `main`. When `main` moves, `clean-neurons` merges `main`.
- At the first commit of this line, every check passes: `tools/check_results.py` on the six results files (1,167 references, 0 disagreements), `tests/neurons/test_reproduce.py` (40 of 40 lines match), the four job dry runs (`neurons_capture`, `neurons_ablation`, `neurons_screen`, `neurons_edit`) and the control-forward dry run (`NEXT0_DRYRUN_OK`).
- The public copy of the audit is the separate repository `/Users/abaybektursun/projects/already-clean-audit-public` (GitHub `abaybektursun/already-clean-audit`). `scripts/check_neuron_public.py` and `infra/aws_pg/jobs/check_neuron_public.py` test its public checker on the real OLMo 3 checkpoints (branch `science/public-check`, not yet launched).
- Banks that are not in git stay where `BANKS.md` says; nothing was copied.

## Costs by study

| study | GPU | API | source |
|---|---|---|---|
| already-clean | 38.2 forward-pass GPU-h before W5 plus a 2.31 h center probe; vast spend $30.27 of $36 | about $237 plus $18.38 at list prices (the $250 limit was reached), the rest on Claude Code subagents | already-clean RESULTS, Cost |
| neuronoff | 2.794 instance-h, $6.44 | not stated here | `neuronoff/handoff/2026-10-25_run.md` §6 |
| neuronrw | 5.99 instance-h over 13 instances | judge $31.19, re-explain $93.04 | `neuronrw/CLOSEOUT.md` |
| unite | 10.90 GPU-h against a 24 cap | not stated here | unite RESULTS §7 |
| reuse | 11.655 GPU-h against a 5.0 cap | $4.04 on key 2 | reuse README |
| alwayson | 0.146 and 1.463 GPU-h (about $0.32 and $3.3) | $0 | alwayson RESULTS headers |
| instruments | about 18.0 GPU-h against a 12 cap (12.1 for the original stages, E5 0.6, E6c 0.2, E6b 5.0) | $5.19 on key 2 | instruments README, `results/reads/sanity/SANITY_process_instruments.md` item 7 |
| mechanics | 0.18 h billed (about $0.54) | $0.68 on key 2 | mechanics README |
