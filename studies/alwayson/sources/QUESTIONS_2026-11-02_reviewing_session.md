# High-leverage questions after the weight-space-programming post (2 November 2026)

Status: analysis of saved data and literature only. Nothing was run on a GPU. Every number below was recomputed
from the named file by me or by an Opus agent whose numbers I re-derived; literature claims were checked in the
papers' full text. Supporting files, all in this directory: NOTE_2026-11-02_weightspace.md (the post and its logs),
QWEN_INDEX_2026-11-02.md (the edited Qwen neurons), LIT_2026-11-02.md (repetition neurons, direction removal,
always-on neurons, attribution concentration), LIT2_training_2026-11-02.md (outliers over pretraining),
olmo_alwayson/REPORT.md with fig/ and scripts/ (our checkpoints).

## A. What is now established

A1. The Qwen edit selected large-activation neurons by construction. The 64 neurons per layer were the top 64 by
(projection of the output column on the loop direction) x (activation difference between looping and productive
text), a rule in raw activation units. In the released logs, every ranking in raw units is full of low-index
neurons (17 of the top 25 at index <= 100 in run p25c; chance 0.7) and every ranking by a t statistic is not
(0 of 36 and 1 of 39 in layers 15 and 19). Low-index neurons have ordinary output-column norms (median 0.262
against 0.236) and about 2.6 times larger activations (0.034 against 0.013). No Qwen source says how the model was
built, so index ordering by construction is neither claimed nor excluded. (QWEN_INDEX, sections 1 and 2b.)

A2. In Olmo-3 7B the "top 1% by mean activation" is a moving population. Over nine checkpoints, 13,551 neurons
enter it at least once and 117 are in it at all nine. At steps 12k to 35k a group in layers 17 to 30 has mean
activation in the hundreds to thousands (L22N1840: 2,258 at 12k, 2.88 at the end; L30N1605: 3,491 at 20k). The
model-wide median falls 400-fold (1.18 to 0.003) and is still falling between step 560k and the end (ratio 0.44).
At the end, the neurons that recur in the switch-off sets are a late-formed mid-layer group (layers 7 to 15) whose
mean activation held between 0.30 and 0.58 from step 100k on while the 1% cut fell from 0.75 to 0.24. Three of
them sit in 93, 70 and 61 of the 300 sets. The studied neurons ("jobs") are never in this population (0 of 99 at
the end; 1 of 150 cases at birth). Olmo shows no neuron-index structure (chi-square p 0.42 to 0.93).
(olmo_alwayson/REPORT.md, tables 1 to 8; my recomputation in the session.)

A3. The mean activation is an average over 200 random text positions per checkpoint (window position >= 1, seed
1000 + checkpoint index; infra/pg/unite_route.py lines 42-49, infra/pg/reuse_ablate.py line 7). The per-token spread
is not saved. A neuron in the top 1% at exactly one checkpoint (5,283 cases) has a median value 1.6 times the larger
of its two neighbours, which one extreme token among 200 could produce. Claims about early checkpoints carry this
uncertainty; the end-of-training recurring neurons do not, since they hold their value across six checkpoints.

A4. The formation of the final top-1% set and the birth of the catalogued jobs happen in the same training
interval. Share of the final top-1% set already present: 13% at step 12k, 25% at 100k, 57% at 180k, 73% at 320k,
80% at 560k. Cumulative share of the 2,454 catalogued clusters born: 6.5% by step 12k, 34% by 100k, 48% by 180k,
67% by 320k, 87% by 560k. (abar.npz per load; bank/w5/verdict/samples/q2_clusters.jsonl, field birth_pct.)

A5. Literature, checked in full text:
- Gradient-based importance "accumulates on high-activation channels by construction" (He et al. 2026, arXiv
  2606.05538, appendix B; rank correlation 0.91 with mean activation).
- Fixing loops by editing a few down_proj columns is published (Lazaridis et al. 2026, arXiv 2606.13705): neurons
  ranked by gradient times activation; detected loops 46 to 12 of 384 on Gemma 4; "attribution is not stable across
  looping rollouts". The post's new elements are the direction subtraction on selected columns and the LLM as the
  searcher.
- Behaviour-edit pipelines exclude always-firing neurons as a nuisance (Herring et al. 2026, arXiv 2605.12290,
  section 3.2: top 0.1% on >= 80% of prompts) and do not say what they do.
- Repetition neurons are picked by the activation change at loop onset, sit mostly in the last layer with a second
  peak mid-depth, and switching them off removes at most a quarter of repetitive samples (Hiraoka and Inui 2024,
  arXiv 2410.13497).
- Attention sinks form in the first few thousand steps and stay (Xu 2026; Gu et al. 2025). Residual-stream massive
  activations are absent at initialisation, peak within about 60k steps in Pythia, then fall (Gallego-Feliciano et
  al. 2025, arXiv 2508.03616). Last-layer outlier dimensions, "constantly predicting frequent words", settle late
  (Macocco et al. 2025, arXiv 2503.21718). SwiGLU outlier channels active on about 99% of tokens appear after
  roughly 200B of 2T tokens (Fishman et al. 2025, arXiv 2409.12517).
- Not reported anywhere: a neuron class defined by mean activation on ordinary text; its link to loops; per-neuron
  mean activation tracked across checkpoints; early MLP neurons large on all tokens that decay a thousandfold; a
  late-formed always-on class.

## B. The questions

Each question names the decision it settles, the observation that refutes the leading reading, and the cheapest
measurement that decides it.

Q1. How much of the REUSE switch-off effect is a property of the attribution rule rather than of the wiring?
- Decision: whether the REUSE headline (I = 0.226 at birth) is restated with the top-1% neurons excluded, and how
  SPEC4's exclusion arms (M1, M2, R1c) are read.
- Leading reading: attribution is activation times weight, so neurons with large activations hold a large share
  whatever their role (A1, A5). The foreign-set share of 0.62 to 0.67 is then expected, not a finding.
- Refuting observation: a control set of random neurons matched to the set members on mean activation size and
  layer holds a foreign-set share far below 0.62.
- Measurement: SPEC4's banked arms first (no cost; the other session is computing the verdict). If they do not
  contain a size-matched control, one forward per case at the final checkpoint with a size-matched random set:
  about 0.5 GPU-hours.

Q2. What are the always-on neurons? On every token, or on a few token types?
- Decision: if they are on everywhere with a near-constant output direction, they are bias terms and the
  cross-job dependence that runs through them is a bias effect; if they fire on token types (newline,
  punctuation, numbers), the dependence is on those features and is interpretable.
- Refuting observation for "on every token": at the final checkpoint the recurring neurons (L10N8458, L07N9578,
  L08N1033 and the rest of table 7) have |activation| > 0.1 on fewer than half of tokens.
- Measurement: one forward of the final checkpoint over about 1M tokens, saving per-token activations of 200
  neurons (the 20 recurring at the end, the 20 recurring at birth, 117 persistent, a sample of late-formed) plus
  the logit lens of their output columns and a token-type breakdown. Under 0.5 GPU-hours. Adding the step-12k and
  step-35k checkpoints answers whether a mean of 2,258 comes from every token or from a few: about 1 GPU-hour
  more, dominated by checkpoint downloads.

Q3. Is the 400-fold fall of the typical neuron's mean activation real, or a change in sign balance?
- For a neuron with zero true mean and per-token spread s, the expected 200-position mean is about 0.056 s. The
  fall could be in the spread, in the mean, or in sign balance (A3).
- Refuting observation for "the model goes quiet": at the final checkpoint the per-token root-mean-square
  activation of the median neuron is within 3 times its step-12k value.
- Measurement: the same job as Q2 (per-token capture at three checkpoints gives mean, spread and fraction active
  for all neurons at once if saved as summaries).

Q4. Are the 128 loop-writing neurons of Qwen3.5-0.8B large-activation neurons on ordinary text?
- Decision: whether the top-1% class is a usable target list for behaviour edits found without an LLM editor
  (the program's practical dimension).
- Refuting observation: fewer than 32 of the 128 are in the top 1% by mean |activation| over 1M tokens (chance
  1.3); and Spearman(index, mean |activation|) over all 3,584 neurons of layers 15 and 19 near zero.
- Measurement: one forward of Qwen3.5-0.8B (public, revision 2fc0636) over 1M tokens on the cheapest card, the 128
  indices from frozen_weights_manifest.json; also down_proj column norm against index. Under 0.5 GPU-hours.

Q5. Do the final always-on set and the catalogued jobs form in the same training phase for the same reason?
- A4 shows both curves jump between steps 100k and 560k (25% to 80%; 34% to 87%). Candidates: the learning-rate
  schedule, a data-mix change, or the general sparsification (A2).
- Refuting observation for a shared cause: with checkpoints at 1,000-step spacing between 100k and 560k (1,421
  stage-1 checkpoints exist), the two curves rise at different steps.
- Measurement: the OLMo 3 report's stage-1 schedule (free); then eight intermediate loads with the 200-position
  mean and the birth probe: about 2 GPU-hours, download-dominated.

Q6. Does a magnitude-normalised selection rule pick different neurons, and do they matter?
- The Qwen log shows the raw rule and the t rule disagree (A1). Our sets use the raw rule (direct attribution top
  50).
- Refuting observation for "the normalised rule is better": the top-50 set under a t-statistic or
  activation-normalised attribution, when switched off, lowers the child's activation less than the raw set does.
- Measurement: recompute both rankings from the banked per-token set_A (free for the ranking); one forward per case
  for the switch-off of the new set: about 0.5 GPU-hours.

## C. What not to do

- Do not stop or re-plan SPEC4 on account of the post; it has no measurement on training checkpoints.
- Do not replace the activation-based explainer with an LLM reading weights; the post's own behavioural test at
  270M failed on weights alone.
- Do not call the class "always-on" in any write-up until Q2 is run; the data show a large 200-position mean,
  not activity on every token.

## D. Order and cost

1. Read SPEC4's verdict when the other session posts it (no cost). Q1 may be answered there.
2. One GPU job, Olmo-3: per-token capture at the final checkpoint plus steps 12k and 35k, 200 named neurons and
   model-wide summaries, logit lens of their output columns (Q2, Q3). About 1.5 GPU-hours, about $1.2 on vast.ai.
3. One GPU job, Qwen3.5-0.8B: mean |activation| and column norms for all neurons of layers 15 and 19, the 128
   edited indices marked (Q4). Under 0.5 GPU-hours.
4. Q6 ranking from banked data (free), then its switch-off arm if the rankings differ.
5. Q5 only if 1 to 4 leave it standing.
