# What the work says together, and the next study

Proposal, 2026-10-31. Nothing here has been run on a model. Worktree list: `INVENTORY.md`. Independent review: `CRITIC_2026-10-31.md`.
Literature: `LITERATURE_2026-10-31.md`. Offline check: `route_sim.py`.

**The answer.** The next study should ask whether a new job on a neuron arrives through inputs the neuron already uses, measured
on 1,049 dated late-born jobs in OLMo 3 7B. The jobs come from D1's LLM clusterer, but no LLM judges the overlap. This is the essay's
own test of recursive generalization against packing: "you can watch a neuron grow and see which one happens." Muhammed Eliwat
ran the first input-side test in October on Pythia-410m: 40 neurons per run, GeLU, no sign of shared inputs, low power by the author's own
account (corrected 2026-10-31, §8). Nobody found has run it on a SwiGLU model, or with planted units in the input test. We have
16 checkpoints on a 7B model, so this study is a larger, calibrated extension of that test. A
second arm asks the same question of fine-tuning: does MolmoAct2's text loss sit in a few neurons, and on their input or output side?
Total: about 12–16 GPU-hours, not counting the robot evaluation.

My first design, READBACK, read later neurons instead. It failed independent review and is set aside (§6).

Paths starting with `-` are worktrees named `interp_research-…`. Q4B is `Qwen/Qwen3-4B-Base`, G4 `google/gemma-3-4b-pt`, O7
`allenai/Olmo-3-1025-7B`. A pole is one sign of one MLP neuron. A job is one cluster of a pole's top-50 contexts.

## 1. The record read together

| object | numbers | artifact |
|---|---|---|
| Depth grid: readable, nearly unused | Shuffle moves the action by 0.00087 of an image swap. Not generating it: 195 of 200 episodes against 194 of 200 | branch `depthanchor`, `results/contrast/1/out/aggregate.json`; branch `depthoff`, `results/verdict.json` |
| Low-gain band: high energy, weakly read | About 24% of layer energy. Reader gain 0.13×, 0.26×, 0.72×. 2.90× cheaper to delete than its energy-matched twin, with a recorded caveat that this may be a dimension-count effect | `papers/highenergy-lowgain/DRAFT.md`; `studies/lineage/STATE_2026-09-04.md:79-85` |
| Pole label against the pole's top output tokens | D_w literal 0.553, 0.618, 0.556 (n 19, 17, 18); non-literal 0.086, 0.096, 0.030 (O7 interval crosses 0). Exploratory | `-neuronrw/studies/neuronrw/results/literal_split_<M>.json` |
| One pole removed | Median 0.0026–0.0093 nats on its own contexts. Headline cancelled by the positive control | `-neuronoff/studies/neuronoff/CLOSEOUT.md` N2, N13 |
| One pole pushed far above natural range | Evil-Qwen hostility +2.46 at coherence 2.29. Code constructs not written, 6 of 6, exploratory | `-evilqwen/.../REPORT.md`; `-realprompt/.../REPORT.md` |
| New jobs on a neuron, by judge | p_u 0.265 [0.211, 0.321], H_SP. Main job oldest: b 0.476 against a null 97.5th percentile of 0.449 | `-neurons-explain/bank/w5/verdict/metrics.json` |
| Text loss after a robot fine-tune | Parent residual across layers 12–31: 0.629 at LIBERO, 0.431 at DROID. Logit bias: −0.008, 0.378. DROID's magnitude clauses are cancelled because its G4 gate failed. That band is the only one patched, so this does not locate the loss | `studies/sinkpatch/results/verdict/verdict.json` |

Two conclusions.

1. What we can read and what the network uses separate. Labels, depth maps and large pushes each gave a clean story that a test of
   use did not support. So the next study should not depend on a label or on a push far above natural range.
2. Two lines of work never met. The neuron line dated new jobs but could only judge them by reading text. The lineage line measured
   a real loss but never used the neuron basis. Both are about one event: training gives a neuron something new.

## 2. Where the essay and our record conflict

| essay claim | evidence | state |
|---|---|---|
| About 90% of poles have one job on Qwen3-32B; 2–4% not understood | Ours on 4–7B models: one job 0.597, 0.563, 0.518; not understood 0.320, 0.365, 0.415; kappa 0.180, 0.167, 0.070. IRSI on Goodfire's own write-ups: 78.3% | Not comparable. Model size, thresholds and explainers differ |
| Neurons do not pack unrelated jobs | p_u 0.265, H_SP. With a token-overlap-matched ceiling p_u is 0.206 [0.132, 0.271]. Inside one neuron a later job is not judged less related (299 pairs against 309) | Open. The result depends on the judge. **Arm 1** |
| New mappings sit close to the output: umbrella→bee, "nearly all of it in the last three blocks" | No block swap on any decoder LM with a measured loss | Not tested, and the essay's example is one wrong label in a 7M image model. **Arm 2** |
| Group removal is specific: 8 Santa negative-pole neurons give P 0.059, 20 labelled ones give 0.76 | Single label-chosen poles: 0 of 7 special | Not comparable. The essay's null is count-matched, with no held-out prompts. Candidate B |
| Removing the double-negative regime "ups most benchmarks, but lowers some reasoning ones"; about 4% of neurons dominated | IRSI on Qwen3-32B: 7 of 7 benchmarks down, perplexity ×8.5, 5.41% dominated. Ours, IRSI's rule: Q4B 4.71%, G4 0.30%, O7 0.42% | The removal claim has one failed outside test. Our new fact: the count is about ten times higher in the Qwen family than in Gemma or OLMo. Candidate D |

## 3. The unifying question

**When training gives a neuron something new, does it come through inputs the neuron already uses?**

| line of work | what it contributes |
|---|---|
| ALREADY-CLEAN D1 | 16 checkpoints, 2,465 jobs, birth dates, and an honest record of why the judge cannot decide |
| STAGEDIFF, SINKPATCH, NOMIX | A released fine-tune chain with a measured loss, known baselines and refuted mechanisms |
| NEURONRW | A neuron's read side and write side differ, so Arm 2 restores them separately |
| NEURONOFF | Single-pole removal is near the noise, so Arm 1 uses a first-order decomposition, and Arm 2 removes groups |
| EVILQWEN, REALPROMPT, NEURONSHOW | Pushes far above natural range are not a usable instrument here. None is used |
| DEPTH studies | A readable object can be unused. A test of use is required before any story |
| Report G, harvest | Gate and value at every top context, so the decomposition can carry each context's gate state |

This framing is unifying, so it gets more scrutiny. It is wrong if both arms come back at their packed or diffuse reference. That
result would be reported as such.

## 4. Arm 1: the route at birth

**Hypotheses, each with what refutes it.**

- **H_grown.** A late-born job's inputs at birth overlap the inputs of the pole's older jobs. *Refuted* if the median overlap lies
  inside the band of planted packed poles.
- **H_packed.** A substantial share of late-born jobs have no such overlap. This is the mechanism reading of D1's H_SP. *Refuted* if
  the estimated share has an upper bound below 0.10. It holds if the lower bound is above 0.20. Between them it is mixed. These are
  D1's §6.3 lines, so the two instruments can be compared.
- **H_context.** The overlap is the same under another pole's input weights, so the contexts are alike in general and this neuron's
  wiring adds nothing. Reported as its own outcome. It does not support H_grown.
- **H_own-route.** Overlap is at the packed band at birth and stays there. This contradicts the essay's growth "easy to follow
  locally". Low overlap only at the end of training does not contradict it, because the essay's Cesium job "arrives by its own route".

**Measurement.**

- **Model and items.** O7 on L40S. Each late-born job with at least 3 contexts, paired with the pole's other jobs present at
  `t_before` that have at least 3 contexts and share no marked token with it: **1,049 jobs, 108 of them flagged, on 451 poles and 278
  neurons**, counted from `q2_clusters.jsonl` and `positions.npz`. Primary set: born at or before T_13, **841 jobs, 77 flagged**,
  because T_14 sits in the gap from 560k to 1M steps and a T_15 birth needs only one present checkpoint.
- **Decomposition.** One clean forward, no intervention. At context x and checkpoint t, for each earlier neuron k in layer L′ < L:
  `A_k(x) = a_k(x) · [c_g(x) G·d_k + c_u(x) U·d_k] · s_L′(x)`. G and U are the pole's gate and up rows. d_k is neuron k's post-norm
  output column. c_g and c_u are the pole's gate and value coefficients at x. s is the norm scale at x. Attention paths are absent from
  this primary readout. A secondary gradient-times-activation readout includes them.
- **Statistic.** Pairwise with self-pairs excluded and two independent centring sets, from the critic's Finding 11:
  `T = X(J,O) / sqrt(W(J) W(O))`. X is the mean cross-product and W the mean within-job product. T does not depend on context counts. A
  pair with W inside a measured noise level is cancelled and counted. X, W(J) and W(O) are reported in absolute units beside T.
- **Reference values, all absolute, all on real data.**
  - *Ceiling*: a token-disjoint and document-disjoint split of one older job.
  - *Packed band*: a planted pole, the sum of two random neurons in one layer with matched activation size. Its top contexts come from a
    scan on the sum, so selection acts on one row as it does for a real pole. This is ground truth for "unrelated things share a unit".
    Count-matched and energy-matched versions, because `STATE_2026-09-04.md:82-85` requires both.
  - *T_foreign*: the same contexts under another pole's rows in that layer, matched on load.
- **Readouts.** Median T at birth, bootstrap over neurons, 95% interval. Share of jobs inside the packed band, with an interval and a
  false-positive correction from the ceiling splits. Secondary: T for the same pair from birth to T_15; flagged against unflagged,
  corrected for the flag's error rate (the critic's Finding 13 puts the contrast scale near 0.58); depth terciles, descriptive.

**Offline result, no model.** `route_sim.py` plants ground truth with selection on firing:

| scenario | T_own, 13 and 7 contexts | T_own, 7 and 3 contexts | T_foreign |
|---|---|---|---|
| Packed: disjoint input sets | 0.07 | 0.07 | 0.04, 0.10 |
| 10% shared inputs | 0.39 | 0.41 | 0.08, 0.09 |
| 30% shared inputs | 0.67 | 0.68 | 0.40, 0.22 |
| 60% shared inputs | 0.87 | 0.87 | 0.82, 0.45 |
| No jobs, selection only | unstable, W near 0 | unstable | — |

So T separates the planted cases and does not move with context counts, and selection does not inflate the packed case. The last row is
why the W rule exists. T_foreign rises with shared inputs because the contexts really are alike. The simulation assumes additive inputs
and sparse topics, and 12 runs per row. It shows the statistic can work, not that it will on O7.

**Gates. Each has a failing input; a failed gate cancels the verdict.**

| gate | passes when | failing input |
|---|---|---|
| known number | Banked activations reproduced, fp32 recomputation on both sides | Wrong checkpoint |
| completeness | Attributions plus attention and embedding terms sum to the pole's g and u | A column from the wrong layer |
| real identity | Identical prefixes of at least 64 tokens in different documents give T near 1 | Pairs from two poles |
| room | Median ceiling minus packed band exceeds a margin set on half the gate poles, read on the other half | Job labels shuffled within a pole |
| window | Activation distribution at 256 tokens matches 2,048 on gate poles; otherwise full windows | Truncation to 16 tokens |
| MLP share | Upstream MLP terms carry a minimum share of a job's rise over background, set on half the gate poles and read on the other half. Otherwise attention terms enter the primary readout, or that readout is cancelled | Pythia-410m layer 12, where Eliwat's median MLP share at the final checkpoint is 0.25 and attention's is 0.77 |

One pair scored as shared and one scored as not shared are banked per group, with the prompt, top input neurons and their activations.

**Confounds.**

| confound | control |
|---|---|
| Token identity. The ceiling used to share tokens where the items did not | Items and ceiling are both token-disjoint |
| Selection on the pole's own row | Planted poles are selected the same way |
| Generic similarity of contexts | T_foreign |
| Neuron turnover over training | Overlap is computed within one checkpoint |
| Gate state varies by context | Coefficients are in A_k; repeated with fixed coefficients |
| Birth rule is a low bar, and the grid has gaps | Primary set ≤ T_13; a labelled sensitivity excludes the device-boundary births |
| Shallow poles have few earlier layers | Report by layer; L under 3 reported apart |
| Clusterer noise | Repeat on sample 1. Job counts agree within one on 67.8% of poles, which is count agreement only |
| Top-50 only. Median main-job activation is 3.7× q99.9 (critic) | Every claim says top-50 activation |
| Corpus concentration | Document-disjoint splits; report documents per job |

**What it will refuse to conclude.** Whether a job matters: that needs magnitude. Whether a shared input is itself clean: that is one
level down. Anything about routes through attention from the primary readout. Anything about weak activations.

**Dimensions.** Predictive: the frozen rule on 841 jobs. Novel: the question is not new (Eliwat, §8). New here: SwiGLU with gate and up separated, planted units in the input test, 841 jobs against 68 and 144 pairs. Practical: a judge-free statistic. IRSI
reports that LLM labelers call 39.6% of planted two-job mixtures one job. If T separates the same mixtures, that is a measured win against
that baseline. We would run our D1 clusterer and judge on the same planted poles to measure it.

## 5. Arm 2: forgetting in the neuron basis

Parent and child share neuron indices, so a fine-tune can be diffed with no crosscoder. D2 proposed this on 2026-10-19 and it was never run.
Pairs: MolmoAct2→LIBERO, MolmoAct2→DROID, the insulated hop. Sibling Molmo2-4B against Molmo2-ER as the floor on change size. Readout:
absolute wikitext NLL on the 54 SINKPATCH windows, then recovery as a secondary.

| cell | what | registered prediction | refuted when | cost |
|---|---|---|---|---|
| F1 | Child with the parent's last k blocks, then first k, k in 1, 3, 6, 12, 24, 36. Head-only and final-norm-only arms. Reverse direction, the essay's direction: parent with the child's last k, scored by agreement with the child on robot instruction prompts | From banks, if effects add: restoring layers 32–35 and head recovers 0.37 at LIBERO, 0.57 at DROID, 0.77 at the insulated hop. Essay's form: the child's last 3 blocks transfer most of the gained behaviour | The interval for each hop excludes its prediction; each hop reported on its own | about 0.5 GPU-h, about 60 evaluations |
| F2 | Restore the top-k most-changed neurons against the long tail at matched ‖ΔW‖², k in 10, 100, 1,000, 10,000. Input rows, output column, both. Singular-value control at matched mass. All-MLP and all-attention ceiling arms | Sparse repurposing: top-k recovers most. Diffuse erosion (Locate-then-Merge): the tail matters. Published evidence on the split conflicts: gate and up carry a gained behaviour (2604.13694), forgetting tracks training `down` (2510.08564) | Tail at least equal to top-k at matched mass, per k, only where a ceiling arm shows room and the mass check from weights passes | about 1 GPU-h, about 70 evaluations |
| F3 | LIBERO success for any arm beating a frozen absolute NLL bar: 200 paired episodes, DEPTHOFF's 5-point rule. The evaluation must first reproduce the published rate on `MolmoAct2-LIBERO` | Text recovered at no robot cost | Success below the margin | about 1.5 GPU-h per arm |

**Baselines.** The parent itself, which recovers everything if you may send text to it. Logit bias. Band residual. Spectral Unforgetting and
TIES at matched mass.

**Contrary evidence to state now.** At matched Frobenius mass in the coordinate basis, TIES did worse than uniform shrink on two tasks
(2605.20296 App. I.3, read through a summarizer, to re-read at source). Mosbach 2020 already did the top-k swap on BERT with WikiText-2, so
F1's method is not new. What is new is a decoder model, a released robot fine-tune, head arms and registered predictions.

**Dimensions.** Practical if an arm beats the logit bias and keeps LIBERO success, and we state plainly that it needs the parent's weights
but no old data. Novel: sparse against tail in the neuron basis was not found. Predictive: F1's predictions come from banks.

## 6. Other candidates and what is set aside

| rank | candidate | cost | refuted when | note |
|---|---|---|---|---|
| B | Rerun the essay's group removal on a 4B model with attribution, label, count-matched and energy-matched sets, on held-out prompts | about 2 GPU-h; shares Arm 1's attribution code | The group's effect does not exceed both nulls, or vanishes on held-out prompts | The bridge between our small single-pole effects and the essay's large group effects. Run after Arm 1's pilot |
| C | Offline first look at Goodfire's public reports: `routes`, `clusters` and per-group `ablation.rows` for 1,000 neurons on Qwen3-32B | no GPU; about 2.3 GB of HTML, on an instance | Report data cannot express the statistic | Gives an early reading at 32B, on their own data. Their rows hold only top-5 token changes at the peak |
| D | Double-negative removal on Q4B, G4, O7, all entries and dominated neurons, with two nulls | about 1.5 GPU-h | A frozen majority of benchmarks does not rise beyond both nulls; reasoning subset apart | IRSI already failed the claim on Qwen3-32B. Only the family difference is ours |
| E | Optimizer against legibility (D3) | training runs | Within seed noise | Needs an audit instrument better than kappa 0.07–0.18 |

**Set aside, with reasons.**

- **READBACK, my first design** (zero one neuron per job; compare later-neuron responses). It fails because of the critic's Findings 1–5 and 8.
  To first order the response is a fixed vector times clean gate states, so it reads gate overlap. Packed and generalized features can each give
  high or low values. With no job structure the cosine came out near the ceiling (0.82 against 0.83) in the critic's estimate from banked
  histograms. The floor is positive by construction. A narrower question survives: do this write's readers stay open across two jobs? It
  should not be run before Arm 1 and needs the critic's weights-only load check first. I also overstated "decides this without a judge": its
  contrast was defined by the judge's flag. SAE work on the nearby question found stable downstream directions rare (2607.24645).
- **Co-occurrence of a neuron's jobs against chance.** Theory gives no single predicted sign, so no observation would refute it.
- **Reader gain against removal cost (R0).** Wrong models, a noisy outcome, and activation-times-gain repeats Taylor and AtP criteria.
- **More persona and steering atlases.** Doses outside the natural range and selection effects, per `FIELD_TRACKER.md`.

## 7. Already-done audit

| cell | prior measurement | path | why it does not answer the question |
|---|---|---|---|
| O7 jobs and judge | D1 Q2 | `-neurons-explain/bank/w5/verdict/samples/q2_clusters.jsonl` | Reads text; no inputs |
| Skeptic checks of Q2 | Report E | `-drafts/studies/already-clean/writeup/stories/E_skeptic.md` §3 | Shows the label depends on the ceiling |
| Blind maximum over checkpoints | D1 center probe | `metrics.json → q2.center_birth_curve` | A text's score; no inputs; noisy, 1% non-decreasing |
| Gate and value at top contexts | Harvest | `-neurons-harvest/bank/neurons/w1/*/topk/` | Inputs to Arm 1; no upstream neurons |
| Removal effects | NEURONOFF | `-neuronoff/bank/off/` | Q4B and G4 only; not O7; output side |
| Read against write | NEURONRW Arm 0 | `-neuronrw/.../verdict_arm0_<M>.json` | Direct path to logits |
| Forgetting location | STAGEDIFF, SINKPATCH | `studies/{stagediff,sinkpatch}/results/verdict/verdict.json` | Residual patches; one band; no neuron basis; no block swap |
| Parent-child neuron diff | none | D2 absent from the D1 journal | — |

## 8. Literature status

55 queries, 2026-10-31; full record in `LITERATURE_2026-10-31.md`. Its numbers passed through a summarizer unless marked direct. I re-read at
source the IRSI verdict table, the FEGA abstract findings and Gao's proposed test.

| measurement | status | closest work |
|---|---|---|
| Arm 1, upstream overlap at a job's birth | **Taken on a small GeLU model. Open on SwiGLU (correction below)** | AMX07: new against old contexts on TinyStories, lexical only. The essay clusters upstream routes on finished models. Of huge language models it says "we don't have the checkpoints to watch it happen. Testing this rigorously across a whole model isn't our priority right now, but we don't think it would be very hard" (essay.md line 817) |
| F2, sparse against tail, neuron basis | Partly taken | 2605.20296 App. I.3: matched rollback in coordinate and singular bases, no largest-against-smallest arm. 2604.13694: gate, up, down split for a gained behaviour |
| F1, block swap | Done on encoders | 2006.04884, 2010.02616: BERT and RoBERTa with WikiText-2. On decoders, first, middle, last 20% only (2604.11838) |
| READBACK | Partly taken | 2607.24645: SAE features, logit readout; at most 1.2% are directed rays |

**Correction, 2026-10-31.** This table first said nobody had run the test on a language model. That was wrong.

- *Input side.* Muhammed Eliwat's recgen-checkpoints (created 2026-10-18, rules committed before data) asks whether two facets of a neuron share
  top-100 upstream MLP drivers during formation, against other neurons' facets read through this neuron's weights. Pythia-410m layer 12, 14
  checkpoints, 40 neurons per run. v4: 0 of 68 unrelated pairs adjacent, 3.1 expected; related pairs 17 of 18. v13, network-derived facets: 10 of
  144, 6.4 expected; related pairs 26 of 55. I recounted v4 from `classification_v4.json` and read v13's summary field. The author reads both as
  low-powered and not as evidence against the essay.
- *Dating new jobs, no inputs.* Yongzhong Xu's neuron-lineage (410m and 1.4b, 11 checkpoints, random-direction baseline): role-adjacent 10.4% vs
  6.5% and 10.1% vs 5.5%, recomputed from its artifacts. Gao, Zhang and Chen (160M, 40 checkpoints, LLM labels). dongerbot's clean-nets (70m, 5
  checkpoints).
- *Next targets.* Xu and Gao et al. both name OLMo, and Gao et al. report a paper in progress.

**Second correction, 2026-10-31.** I listed "jobs dated at birth" as a difference from Eliwat. That was wrong. D1's clusters are made from T_15 top-50
contexts and dated backward (`SPEC_D1.md` §2.4), as Eliwat's facets are, so Arm 1 has the same limit. I had also read only v1, v2, v4 and v13 of the repo's 24
versions. The others include planted two-neuron units and random text for LLM readers (v7, v9, v16, v21, v24) and the input test by peak activation (v23). I found
no planted units in the input tests of v4, v13 or v23.

Any write-up must credit Eliwat for the first input-side test. Detail:
`research_notes/Recent independent AI research projects/checkpoint_priority_check.md`.

**Risk.** The Goodfire companion paper is not out. A secondary source reports "maybe a few weeks" and the essay says "There's a lot more detail in
the other paper." It could cover Arm 1 on a finished model; it is unlikely to cover a checkpoint series. Leo Gao's reply proposes downstream KL
after replacing a neuron with simulated activations and has no measurements yet. That would be a useful later readout for H_grown jobs.

## 9. Order, cost, disclosures

| step | what | GPU-hours |
|---|---|---|
| 0 | Calibration on Pythia-410m layer 12: compute T on Eliwat's v4 and v13 pairs and compare with their labels, reproducing 0 of 68 and 10 of 144 first | about 1, estimate |
| 1 | Arm 1 pilot: gate poles, 3 birth checkpoints and T_15, planted poles. Reproduces a known number first. The room gate decides whether Arm 1 continues | about 1.5 |
| 2 | F1 | about 0.5 |
| 3 | Arm 1 on S: 35,089 contexts across 12 birth checkpoints, plus T_15. 12 checkpoint loads dominate. The window gate picks 256 tokens or full windows | 6–10 |
| 4 | F2, mass check first | about 1 |
| 5 | Candidate B on the same attribution code | about 2 |
| 6 | F3, only for an arm that clears the bar | about 1.5 per arm |

O7 checkpoints are not in `infra/pg/matrix_repo_facts.json`, so they are Hub downloads on the instance, as in D1.

**Disclosures for the freeze.** The pre-registration must record three looks at S with the flags. I counted token, document and activation overlap
by flag (`room*.py`, `birthcount.py`, in the session scratchpad). The critic's Finding 37 computed a later-pole co-firing proxy: flagged 0.0040,
unflagged 0.0044. Neither is an upstream readout. No outcome of Arm 1 has been seen. It must also record that I read the Pythia results of Eliwat, Xu and
Gao et al. before any freeze.

**Next document.** A frozen pre-registration of Arm 1 and F1 with the `research-spec` skill, then the offline gate, then step 1. No compute has
been spent.
