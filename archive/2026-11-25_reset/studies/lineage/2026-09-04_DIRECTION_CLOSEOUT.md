# DIRECTION CLOSEOUT — 2026-09-04

**Read this before proposing any successor to the lineage program.** Seven candidate directions were
checked in one session against full-text sources. All seven are closed. This document records the killing
citation for each, and the corrections to our own record that the checks forced.

Every arXiv id below was verified by reading the paper, not a search summary. Where a claim is
load-bearing the verbatim quote and its location are given. Read-depth is stated. **Nothing here is
quotable from prose — the papers are the artifacts, go to them.**

---

## 0. Bottom line

The program's central question — *what is preserved and what changes when an expensively pretrained model
is adapted* — has been answered in public, in pieces, by other people, along every axis we pursued.

The single most expensive error of the whole program: **we never searched the literature before spending
compute.** Every closure below could have been reached in an afternoon of reading at any point in the
preceding four months.

---

## 1. MCQ-vs-cloze decomposition of adaptation damage — CLOSED (and the earlier closure was right for the
wrong reason)

**The claim.** When adaptation collapses a multiple-choice benchmark score, the collapse decomposes into
loss of KNOWLEDGE versus loss of the ability to EMIT AN ANSWER IN THE EVALUATED FORMAT. A second,
format-free readout separates them. Applied to the *repair*, it shows the standard fix restores the format
while the knowledge readout does not recover — so a benchmark score returning to baseline does not
demonstrate that knowledge was restored.

**KILLED BY: [arXiv 2506.00688](https://arxiv.org/abs/2506.00688), Feng et al. 2025, §4.3 + Figure 6.**
Read in full text. They define both of our readouts, including our exact normalization:

> *"the **maximum letter probability**, which is computed by solving argmax_ℓ Pr(ℓ|p;M) subject to
> a ∈ {A,B,C,D}"* — this is our MCQ readout (their Eq. 4).

> *"the **maximum text probability**, which is computed by solving argmax_a 1/|a| · log Pr(a|q;M) subject
> to a ∈ {a₁,a₂,a₃,a₄}"* — this is our CLOZE readout, term for term, including the per-token mean (Eq. 5).

And the repair divergence, which is REPRICE's headline:

> *"finetuning attacks computed for maximum letter probability generation recover the base model's
> performance, analogous attacks on the maximum text probability do not yield similar accuracy
> recovery."* (Fig. 6 caption)

**Also published, independently:**
- [2505.02486](https://arxiv.org/abs/2505.02486) **SEFE**, ICML 2025 — names the decomposition:
  *"Superficial forgetting refers to cases where the model's knowledge may not be genuinely lost, but its
  responses to previous tasks deviate from expected formats … essential forgetting refers to situations
  where the model provides correctly formatted but factually inaccurate answers."* In **multimodal**
  continual instruction tuning.
- [2606.17609](https://arxiv.org/abs/2606.17609) **The Benchmark Illusion** — same decomposition across a
  pruning hop, and reports the **opposite polarity** (MCQ held, generation lost), so the direction is not
  even stable across model modifications.
- [2501.13453](https://arxiv.org/abs/2501.13453) **Spurious Forgetting**, ICLR 2025 — *"performance drops
  often reflect a decline in task alignment rather than true knowledge loss."*
- [2210.12353](https://arxiv.org/abs/2210.12353) — the instrument itself (MCP vs cloze prompting, "multiple
  choice symbol binding" as a separate skill), 2022.

### 1.1 Three methodological objections that would sink it even absent the scoop

1. **The two readouts are not the same estimand.** MCQ conditions on the full option block; cloze
   conditions on the question alone. Different tasks with different information available. A gap between
   them is not by itself a decomposition; it needs the intermediate conditions (options shown but
   text-scored, options hidden but letter-scored).
2. **Cloze is not a knowledge readout.** [2606.10657](https://arxiv.org/abs/2606.10657) **ParaEval**:
   log-likelihood MCQA *"conflat[es] a model's familiarity with a specific phrase with its actual
   capability … Despite having identical knowledge, standard metrics falsely report a performance gap of
   over 2 points."* Fine-tuning changes surface-form familiarity by construction, so a cloze drop after
   adaptation is unattributable. [2309.14316](https://arxiv.org/abs/2309.14316) separately blocks the
   inference from likelihood-visible to extractable.
3. **The trivial-bug explanation is suspected first, and we have a documented instance.** `' A'` vs `'A'`
   tokenization, Gemma BOS handling, the PaliGemma newline/suffix convention — all already in
   `memory/reference_code_traps.md`, each able to drive the MCQ readout to chance with knowledge fully
   intact. That is exactly the 2026-09-03 instrument alarm
   (`studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`). The burden would be on us to rule it out with a
   format-only intervention that restores MCQ without supplying knowledge.
4. Missing control: [2402.12483](https://arxiv.org/abs/2402.12483) — choices-only prompting beats the
   majority baseline in 11/12 cases (up to +0.33). Without a question-free arm, part of both readouts is
   artifact.

### 1.2 CORRECTION to the MENDELEEV closeout — its stated reason was too strong

`cross-lineage/research/2026-09-04_MENDELEEV_CLOSEOUT.md` (branch `science/mendeleev`) says Molmo2
"published the null on our exact contrast." **That is wrong.** Molmo2 published a null on
**MMLU-as-MCQ**, which is one half of the contrast and the half our own design argued is uninformative
alone. Full-text audit of [2601.10611](https://arxiv.org/abs/2601.10611) v4 (all 21 tables, all
appendices, all 194 refs) establishes:

- **No second readout exists.** Zero occurrences of cloze, log-likelihood, perplexity or option-hidden
  scoring. No knowledge item is ever scored two ways.
- **No ablation removes the NLP data.** All five ablation tables enumerated (video, counting/pointing,
  tracking, long-context SFT, pre-training); none varies the Tulu data, none reports an NLP column. The
  preservation attribution is design rationale with no counterfactual.
- **No repair experiment.** Limitations (App. H) never mentions text-capability loss.
- **Molmo2 does not cite VILA.** Zero matches in the bibliography; the co-training recipe is inherited
  from Molmo/PixMo.
- Their own Table 19: MMLU 72.2 → 72.2 and ARC-C 83.3 → **89.3** (both MCQ, flat or up) while MBPP+
  59.5 → **56.2** (generative, down). **Confounded** — code was deliberately filtered out of the
  co-training data, so this is a data-coverage contrast, not a format contrast.
- §3.2 acknowledges the object without measuring it: *"Our data includes both multiple choice questions
  with a single output token and long video captions with 4,000+ output tokens … which can cause
  degradation on short-answer or multiple-choice tasks."* They engineered token weighting to fix format
  fragility and never evaluated it on NLP.

**The direction stays closed** — on Feng et al., not on Molmo2. Record the right reason.

### 1.3 What is genuinely unmeasured in the Qwen3 → Molmo2 → MolmoAct2 lineage (and still not enough)

[2605.02881](https://arxiv.org/abs/2605.02881) **MolmoAct2** v2 (predecessor
[2508.07917](https://arxiv.org/abs/2508.07917)), read in full text:

- **No text-only evaluation at any hop.** Swept for MMLU, GSM8K, HellaSwag, ARC, IFEval, TruthfulQA, BBH,
  AGIEval, HumanEval, MATH, TriviaQA, perplexity — zero hits. Table 3 compares Molmo2 vs Molmo2-ER (the
  backbone hop); **MolmoAct2 never appears in it.**
- They ran the evaluations and withheld the numbers. §2.2: *"we find p=0.5 yields the best Pareto
  trade-off between the embodied-reasoning benchmarks in Table 3 and Molmo2's general benchmarks."* Those
  numbers appear nowhere.
- **The released policies run unprotected.** Post-training uses 8% Tulu-3 rehearsal and knowledge
  insulation, but §4.3.1: *"each run is robot-only: we do not include the multimodal VLM mixture or a
  separate VLM dataloader"* and *"we do not use knowledge insulation during fine-tuning."* Every deployed
  checkpoint takes 100K robot-only updates with neither protection.
- VILA not cited; "catastrophic forgetting" absent; no repair experiment. Apache 2.0, weights + code +
  data released.

So the *papers* leave a hole. **A hole in those papers is not a hole in the literature** — §1 already
answers the question they didn't ask. Do not mistake the first for the second; that error is what
reopened this direction for two hours on 2026-09-04.

---

## 2. "Nothing cheap predicts what fine-tuning breaks" — CLOSED, and false in our own data

**KILLED BY: [arXiv 2509.04259](https://arxiv.org/abs/2509.04259) (RL's Razor, ICLR 2026)** — KL
divergence to the base model predicts forgetting across methods, **quadratic fit R² = 0.96**. We never
tested it. A paper claiming no cheap predictor exists, that omits the known predictor at R² 0.96, is a
desk reject.

Independently closed sub-claims:
- Representational similarity does not predict behavior — [2210.16156](https://arxiv.org/abs/2210.16156),
  2022: *"CKA values can be easily manipulated without substantial changes to the functional behaviour of
  models."*
- Web co-training preserves language faculties — published four times:
  [2312.07533](https://arxiv.org/abs/2312.07533) (VILA), [2307.15818](https://arxiv.org/abs/2307.15818)
  (RT-2), [2505.23705](https://arxiv.org/abs/2505.23705), 2509.22195.

Actively contradicting us: [2505.16831](https://arxiv.org/abs/2505.16831) (Fisher spectra *do* indicate
reversibility) and [2406.14026](https://arxiv.org/abs/2406.14026) (forgetting matrices are low-rank and
predictable by matrix completion — a reviewer would read our "idiosyncratic storage" as failure to find
the structure).

### 2.1 CORRECTION — the claim is also false internally

`CURIOSITY.md` §3 says survival is *"predicted by nothing tried — recipe, ‖dW‖, similarity, curvature."*
Artifact audit gives: **1 well-powered negative · 3 underpowered nulls · 1 predictor mislabelled as
failed that was never tested · 1 working predictor omitted · 1 working predictor on a different estimand.**

- **‖ΔW‖ by rank DOES predict survival, ρ ≈ −0.47, reproduced in two independent programs.** The claim
  lists ‖ΔW‖ among the failures.
- **Curvature was never validly tested.** `MAP.md:1299` already marks TESSERA-K1
  `VOID-INSTRUMENT-SUSPECT … the artifact's H_nothing-still is NOT readable as a statement about
  curvature`, and `2026-08-18_high_leverage_queue.md:228-232` says the curvature footprint *"has never
  been tested on survival."* CURIOSITY cites, as proof curvature failed, a cell its own map marks
  unreadable. Also `n_spikes = 0` at all 18 VQA layers, so K1's basis is band-completion-driven.
- K1's detection bar was **+0.15 ΔLOO-R²** against an observed **+0.041** — the null is equally
  compatible with +0.15 and −0.72.
- K1's offline positive control plants SNR ≈ 6.7:1 on a baseline with **R² ≈ 0.98**; the real fit's
  baseline is **R² = −0.9957**. The gate certified a regime the data never occupies. The executor caught
  it in the journal; it never reached the result doc.
- `tessera_k1_fit.py` contains **no N3 branch** — the registered halt-on-control-fire rule had no code
  path, so the run continued past a permuted-label control at 82% of the effect with a *smaller* p
  (0.074 vs 0.201).
- Result 7's stated escape hatch uses superseded 7-unit numbers (42%); at 24 units the value is 84.1%
  and the executor wrote *"my early power concern was wrong by roughly an order of magnitude."*

---

## 3. Transplant / interchangeability typing — CLOSED as a phenomenon, unclaimed only as an instrument

The empirical pattern is published from several directions:
- [2603.10055](https://arxiv.org/abs/2603.10055): *"attention layers are the most transferable"*; retaining
  MLP and LayerNorm *"encode NCA-specific statistics that interfere."*
- [2410.01335](https://arxiv.org/abs/2410.01335) (Meta) publishes our depth profile as a working method:
  top and bottom layers from the language expert, middle from the math expert.
- [2412.12686](https://arxiv.org/abs/2412.12686) XTransplant, [2506.01115](https://arxiv.org/abs/2506.01115)
  MixiT, [2407.09298](https://arxiv.org/abs/2407.09298) (middle layers uniform/reorderable).

**ROME/MEMIT does NOT predict "mid-MLP resists" and claiming so is a trap.** ROME locates facts in
early-to-mid MLP and shows those layers are the *easiest to write* — the opposite. And
[2301.04213](https://arxiv.org/abs/2301.04213) (Hase et al.) killed the inference:
*"localization conclusions from representation denoising … do not provide any insight into which model MLP
layer would be best to edit."*

**The fatal trap for our version:** [2505.12716](https://arxiv.org/abs/2505.12716) — base and instruct
weights differ by **less than 2% on average**. "Swaps freely" may be a map of where the weight delta is
small, which is the same least-displacement circularity documented in `STATE_2026-09-04.md` §2. Needs a
displacement-matched null from day one. Also [2605.16234](https://arxiv.org/abs/2605.16234): replacement
vs interchange protocols disagree several-fold on the same model, so the protocol defines the block
structure; and [2603.12433](https://arxiv.org/abs/2603.12433) makes unstitchable models stitchable with one
loss term, so "resists" may be a property of naive copying.

Unclaimed: interchangeability as a typing instrument *validated against a known-type recovery test*
([2601.21568](https://arxiv.org/abs/2601.21568) gives the theoretical reason it could beat representational
fingerprinting), and whether the inventory converges across independent lineages. Both need compute and a
pre-registered killing observation.

---

## 4. Capability loss is "disconnection, not deletion" — CLOSED

Published under at least three names:
- [2311.12786](https://arxiv.org/abs/2311.12786) **Jain et al., ICLR 2024**: *"fine-tuning rarely alters
  the underlying model capabilities; a minimal transformation, which we call a 'wrapper', is typically
  learned on top … creating the illusion that they have been modified."*
- [2312.07533](https://arxiv.org/abs/2312.07533) **VILA, CVPR 2024**, §3.2: *"we found the text-only
  capabilities are temporarily hidden, but not forgotten."* §3.3 is titled **"Recover LLM Degradation with
  Joint SFT."** Table 3: Llama-2 46.0 → COYO 28.8 (−17.2) → MMC4+COYO 40.2. Table 4: joint SFT with 1M
  FLAN examples reaches 50.9 vs the base's 51.2. Abstract finding (3), verbatim: *"re-blending text-only
  instruction data to image-text data during instruction fine-tuning not only remedies the degradation of
  text-only tasks, but also boosts VLM task accuracy."*
- Unlearning-as-suppression: [2505.16831](https://arxiv.org/abs/2505.16831),
  [2410.08827](https://arxiv.org/abs/2410.08827) (88% recovery),
  [2410.06606](https://arxiv.org/abs/2410.06606) (EMNLP 2024),
  [2602.18505](https://arxiv.org/abs/2602.18505).
- Grain 3 (features present-but-unread in a VLA) is published near-verbatim by
  [2603.19233](https://arxiv.org/abs/2603.19233) §4.4 — **which this repo already cites**
  (`UNDERSTANDING.md:196`).

**Post-hoc weight-space repair is also published**, which kills "nobody published what operation restores
it": [2505.16703](https://arxiv.org/abs/2505.16703) **Locate-then-Merge** (training-free, locate important
parameters then selectively merge, 13 benchmarks), [2402.12048](https://arxiv.org/abs/2402.12048) Model
Tailor (ICML 2024), [2605.20296](https://arxiv.org/abs/2605.20296) Spectral Unforgetting,
[2604.00829](https://arxiv.org/abs/2604.00829) LinguDistill, [2601.10497](https://arxiv.org/abs/2601.10497)
MergeTune.

### 4.1 CORRECTIONS to `CURIOSITY.md` §3

1. **"Only replacement repairs; subtraction never does" is false, twice.** Jain et al. §5.1: *"pruning a
   very small number of neurons is sufficient to revive the ability to perform well on the original
   task."* And in-house, replacing the healthy *weights* of the repairing band repairs nothing
   (R 0.019 [−0.13, 0.14]) and destroys vision; only *activation* replacement repairs.
2. **Grain 4 is the refutation of grain 3, not a fourth confirmation.** `gestalt_sealed_predictions.json`
   records the prediction's source as *"TESSERA R6/FIX present-but-largely-unread, made geometric"* — and
   it lost. Grains 3 and 4 also share units, sites and harvest lineage. There are at most two and a half
   independent grains, not four.
3. **REPRICE is clear of the format/capability retraction** (that was PLENUM's predictability
   dissociation, `2026-07-28_plenum_result.md:78`). But every grain-1 number carries the confound that the
   blank-image shell alone costs the healthy model **0.158** accuracy (0.579 text-only → 0.421) before any
   fine-tune.
4. **GESTALT (Claim A) cannot carry its own weight**: one site (L14), one unit, π0 atlas survival 0.000
   with a twin floor also at 0.000 (so S_norm = 0 by construction), self-ceiling void-banded, L9 VOID
   16/16, and the positive direction was never a tested member. Published anyway by
   [2601.21192](https://arxiv.org/abs/2601.21192), [2605.11426](https://arxiv.org/abs/2605.11426),
   [2601.09173](https://arxiv.org/abs/2601.09173), with [2605.30117](https://arxiv.org/abs/2605.30117)
   occupying the VLA slot and reporting the opposite headline.

**Only LACUNA had no direct prior art found**: VQAv2 S **1.000 → 0.165 [0.141, 0.189]**, n=2003, against
three separate controls at exactly 0.000 (matched-random ΔW, random decoder, question-only). What narrowly
survives across §4: **no published repair restores a single nameable module** (embedding table, projector,
one layer) from the parent — every published repair selects a diffuse magnitude/salience/spectrum-defined
set, which is the same circular definition documented in `STATE_2026-09-04.md` §2 — **and none appears to
run an energy- or count-matched random-parameter null.** Treat as a hypothesis-to-kill, not a claim.

---

## 5. The instrument-class dichotomy and the defect taxonomy — CLOSED

**`CURIOSITY.md` §2.2 does not survive its own audit.** Full ledger, ~149 instruments:

| class | survived | died / VOID / retracted | rate |
|---|---|---|---|
| order-2 statistical | 28 | 45 | 38% |
| interactional | 40 | 36 | 53% |

**Fisher p = 0.100.** Directionally consistent, not significant, and a gradient — not the "kept dying vs
survived" dichotomy the text claims. It is also untestable as written: §2.2 is unrevised 2026-08-06 text
while most interactional deaths were found after it; it was already false inside its own evidence base
(PLENUM's swap and depth-patch VOID, TESSERA's patch-back VOID on gate N4, all pre-08-06); six of its nine
instrument names appear nowhere in the record; and `CURIOSITY.md` is untracked in git, so one author
coined the taxonomy, applied it, and nobody reviewed it. The flagship +49 ppl result came from an
**ablation** — §2.2's own survivor class — and inverted under a matched null.

**KILLED BY: [arXiv 2602.16698](https://arxiv.org/abs/2602.16698)** (Joshi, Mueller, Klindt, Brendel &
Reizinger, ICML 2026 position paper) — publishes the dichotomy with a 50-paper / 186-claim audit.

**And contradicted**: [2407.08734](https://arxiv.org/abs/2407.08734) (CoLM) *"existing methods are highly
sensitive to seemingly insignificant changes in the ablation methodology"*;
[2510.00845](https://arxiv.org/abs/2510.00845) *"small perturbations… yield vastly different circuits"*;
[2606.08292](https://arxiv.org/abs/2606.08292); and [2507.06445](https://arxiv.org/abs/2507.06445) inverts
it — *"observational analysis can forecast behavior even when causal analysis fails."*

**And the missing control**: [2604.11061](https://arxiv.org/abs/2604.11061) (Pando, 720 models) finds logit
lens, SAEs and circuit tracing give no reliable benefit and **black-box elicitation matches or beats every
white-box method**. Our thesis has no non-interpretability baseline — an instance of the very defect class
it names.

The unfailable-null half is published in narrow instances —
[1909.03368](https://arxiv.org/abs/1909.03368) (Hewitt & Liang control tasks, the canonical "your control
must be able to fail"), [2506.05774](https://arxiv.org/abs/2506.05774) (ICML 2025),
[2602.14111](https://arxiv.org/abs/2602.14111), [2501.17727](https://arxiv.org/abs/2501.17727),
[2512.18792](https://arxiv.org/abs/2512.18792) (imports the 2009 neuroscience dead-salmon / double-dipping
critique into MI) — and it is 17 years old in neuroscience.

### 5.1 What is nonetheless worth keeping: the two shapes

BISPEC's self-audit (`RESEARCH_INDEX.md:194`) remains the sharpest artifact-grounded finding, and it cuts
*across* the instrument classes rather than along them:

> *"Eight rules in this program could not fail or could not mean what they said, and **FIVE were the
> author's own** … **Four share one shape: a one-sided threshold with no over-shoot guard. Two share
> another: a comparison across objects.**"*

**Shape 1 — a pass condition with a floor and no ceiling.** Arm A's gain-match rule was "the control
reproduces the collapse if it does ≥ 0.8 of the damage." The control returned `gain_frac = 3.26`,
Δppl = **1e120**, all three random controls at VQA = 0. The rule checked `3.26 ≥ 0.8` and returned
*reproduced*. The control had annihilated the model. Run at sane strength the same control reproduced
**0.4%** and the direction result survived — the broken rule would have discarded a real finding.

**Shape 2 — comparing quantities that are not the same kind of number.** V1's gate compared a ONE-layer
ablation against FUNC's ALL-LAYER +49.14 constant, and failed for a reason unrelated to the science.
Rewired to all 18 layers it landed at **49.138** and passed. Same shape: C6c's transport gate *"returns 1.0
by construction."* Same shape: comparing our 0.196 (squared energy, 32-dim subspace, Haar null, 500-step
cumulative) to a paper's ≈1.0 (one scalar weight, per-step magnitude, same-row typical denominator) —
committed by the assistant on 2026-09-04 and retracted the same hour (`STATE_2026-09-04.md` §4.1).

`DEFECT_REGISTER.json` (branch `science/mendeleev`, `a0095cfa`): 55 defects / 17 unfixed / 5 classes /
16 could-not-fail — all recount correctly, but its own commit message says 16 *unfixed* and is wrong,
14 of 16 CF entries carry `where: null`, and **CF-06 is mislabeled** (`matrix_behaviour.py:431` is
type-strictness, not an unfailable check).

**Why this is not a paper.** n=1 lab, self-selected programs, single coder, no denominator, no blinding,
and every case is internal and unpublished — a reviewer can verify nothing. The 16/55 count has no stated
achievable range, which is the defect it names. Keep it as an internal engineering standard, not a
submission.

---

## 6. Corrections to our own record made on 2026-09-04

| # | document | correction |
|---|---|---|
| 1 | MENDELEEV closeout | reason too strong — Molmo2 published a null on MMLU-as-MCQ only (§1.2) |
| 2 | `CURIOSITY.md` §2.2 | 38% vs 53%, Fisher p = 0.100 — a gradient, not a dichotomy; untestable as written (§5) |
| 3 | `CURIOSITY.md` §3 | ‖ΔW‖ by rank predicts at ρ ≈ −0.47; curvature never validly tested (§2.1) |
| 4 | `CURIOSITY.md` §3 | grain 4 refutes grain 3; "subtraction never repairs" false twice (§4.1) |
| 5 | `STATE_2026-09-04.md` §4.1 | no contradiction between the two papers — it is internal to 2607.08733 |
| 6 | `STATE_2026-09-04.md` §4.5 | the "Adam predicts 1.0" derivation holds only for axis-aligned subspaces |
| 7 | `STATE_2026-09-04.md` §5 | several "new" measurements were already run — coordinate leverage **0.89 vs 0.03** [HUMBOLDT], actPCA overlap **0.0725** [PRAGNANZ], leverage-matched gradient **0.40 vs 0.26** [TENANT]; all in `GRADIENT_SINK_PLAIN.md`, which had been marked superseded and stopped being read |

---

## 7. Process rules this session earned

1. **Literature search before compute, and before a spec — not after a program.** Every closure above was
   an afternoon of reading. This is the second time it has cost a program (MENDELEEV was the first).
2. **A hole in three specific papers is not a hole in the literature.** Molmo2 and MolmoAct2 genuinely do
   not measure the decomposition; Feng et al. already did. Checking the obvious neighbours is not a
   literature search.
3. **Read your own superseded documents before proposing a measurement.** A "SUPERSEDED IN PART" banner
   made three separate already-run measurements invisible for a full session.
4. **Verify a paper's claim in context, not from a summary.** The "Adam yields O(1) at all positions"
   quote reversed meaning once its next sentence was included.
5. **State units and object on both sides before any comparison.** Shape 2 above, committed twice in one
   day, once by a published paper and once here.
6. **Every pass condition needs both bounds.** Shape 1 above.
7. **A prose summary of an artifact is not the artifact.** Numbers were wrong in the same direction —
   flattering — in four separate documents this session.

---

## 8. Successor candidates — scoop-checked 2026-09-04 evening, five agents, full text where stated

**Lineage correction (from HF cards + MolmoAct2 §2.2).** Molmo2-4B initializes from **Qwen3-4B-Instruct-2507**,
not the base model. MolmoAct2 starts from an **unreleased "Molmo2-4B mid-training checkpoint"**; released
Molmo2-4B is a **sibling** of the VLA, not its parent. Released chain: **Qwen3-4B-Instruct → [unreleased] →
Molmo2-ER → MolmoAct2-Pretrain (insulated) → MolmoAct2 (post-trained) → per-embodiment fine-tunes (robot-only,
insulation off).** Cached: Qwen3-4B-Instruct, Molmo2-4B (sibling control), Molmo2-ER, MolmoAct2. MolmoAct2 keeps
`lm_head` and a Qwen-geometry 36-layer tower (vocab 151936 → 154624, 2688 added tokens; restrict readouts to the
shared prefix). The action expert is a separate 36-block DiT cross-attending via `context_k_proj/v_proj`.

**Field speed.** 23 VLA-internals papers in the 60 days to 2026-09-04 (~12/month). The open Ai2 chain is being
mined because it is open: [2608.08904](https://arxiv.org/abs/2608.08904) already probes Molmo2-ER → MolmoAct2-LIBERO
per layer (late-layer cliff L28–35, VLM +0.040 vs VLA −0.123, localized to late MLP writes) and names the insulation
stages in its own §3.1.

| tier | study | nearest prior | what survives |
|---|---|---|---|
| **S** | **Robot-FT traces in the language tower on plain-text prompts** (ADL + J-lens) across the released chain, as a test of the overfitting mechanism | [2510.13900](https://arxiv.org/abs/2510.13900) Minder…**Nanda** — origin of "narrow FT leaves readable traces"; App. D.5: domain-adapted VLMs "partially detectable"; mechanism "remain[s] unclear" | No paper reads robot-FT traces on plain text (29 citers, GitHub, LW/AF checked). Robot trajectories are the most constant-format FT data — the overfitting hypothesis predicts a maximal trace. Spans LM→VLM→VLA on one lineage (no paper does) and lens-diffs a VLA against its parent (none does). |
| S (secondary) | Readability boundary by adaptation stage at text/image/action positions | audio band [2608.24958](https://arxiv.org/abs/2608.24958); trajectory-space lens on a driving VLA [2608.07361](https://arxiv.org/abs/2608.07361); image-token J-lens (LW Hawrani, JLensVL); IT-vs-PT depth [2605.07282](https://arxiv.org/abs/2605.07282) | Only the stage-wise contrast. Ride-along measurement, not a claim. |
| A | Which published language-loss hypothesis the per-layer/per-stage data discriminates (linguistic blindness [2603.06001](https://arxiv.org/abs/2603.06001), output-distribution mismatch/CLAP [2607.08974](https://arxiv.org/abs/2607.08974), modality imbalance, gradient spectrum, sharp minima) | five hypotheses in print, **none measured internally** | A measured mechanism is open. Same data as S; different question. |
| B | K-FAC curvature basis vs weight-SVD basis on the same hops | [2511.08567](https://arxiv.org/abs/2511.08567) "RLVR learns off the principals" — "SFT sharp / RL flat" with a random null, **in a weight-SVD proxy**, 41 citers; [2601.16979](https://arxiv.org/abs/2601.16979) — the one true curvature measurement of a FT direction reports **sharp**; 3 citers of Goodfire's [2510.24256](https://arxiv.org/abs/2510.24256), none relevant | Headline taken at proxy level. Defensible version is the disagreement test: does the K-FAC basis diverge from the SVD basis per hop and predict retention SVD does not. Remove LayerNorm dead directions ([2606.19491](https://arxiv.org/abs/2606.19491), exact zero-Fisher) from the flat bin. Spectrum/curvature of the VLM→VLA delta itself is open; norm maps are taken ([2606.31382](https://arxiv.org/abs/2606.31382)). |
| B | Text-capability battery on released MolmoAct2 policies | authors ran "Molmo2's general benchmarks" (§2.2) and published none | Behavioral referent for S; factual, not novel instrument. |
| B | LACUNA repair arm | none found | Gemma-1-era models; localization claim. |
| C | Refusal-direction survival across the VLA hop | LLM→VLM on Molmo2-8B: MARS [2606.31876](https://arxiv.org/abs/2606.31876); base→post-trained: [2504.02904](https://arxiv.org/abs/2504.02904); Tulu-3 SFT ≈12% refusal data → ≈1% of MolmoAct2 training, so persistence is the expected null | Only as **action-gating** with a random-direction null (needs rollouts). No Molmo2/MolmoAct2 doc reports any safety eval. |
| C | Knowledge-insulation natural experiment | [2608.08904](https://arxiv.org/abs/2608.08904) on this pair; released contrast confounds insulation-off with robot-only data (ChatVLA, [2606.19297](https://arxiv.org/abs/2606.19297) show data mix alone moves retention); MolmoAct2 ran the KI-on robot-only control, unreleased | Needs our own KI-on run. π0-KI itself is behavior-only, mechanism "presumably due to gradient interference". |
| C | Transplant typing · BSF manifold dimensionality | §3; MMDiff | Weeks; activation-space VLM diffing taken. |

**Pre-registration requirements for S, frozen before the first run:** shuffled-Jacobian null; random-direction null;
sibling control (Molmo2-4B vs Molmo2-ER: same parent, no robot data) as the trace floor; text/image/action position
control; killing observation = no trace above the sibling floor at any stage. Engineering: `anthropics/jacobian-lens`
targets HF decoders — Molmo2's custom architecture needs an adapter; budget a day before the first GPU-hour.

---

## 9. Value audit before archive — 2026-09-04 evening, four clusters, ~60 items

Four read-only agents re-checked every VALID / open / "transferable" item against its artifact and against the
literature (arXiv API + Semantic Scholar; full text where stated). **No item survives as a claim.** The full
tables are in the session record; the verdicts that change the written record are:

| cluster | outcome | corrections applied |
|---|---|---|
| weight-space / optimizer (23 items) | all DEAD — closed by our audits, corollaries of Adam's published non-equivariance ([2608.05136](https://arxiv.org/abs/2608.05136), [2410.19964](https://arxiv.org/abs/2410.19964), [2410.17174](https://arxiv.org/abs/2410.17174)), or massive activations under the least-displacement definition | — |
| capability / recovery (16 items) | all DEAD; **the ledger contradicted its own artifacts** | C16 retagged VALID-scoped (SHARP-2 refutes "erases re-learnability"); C15 rank clause struck (SHARP-1); C7 marked method-suspect ([2504.02922](https://arxiv.org/abs/2504.02922)). LACUNA's swap replaces input AND reader (table tied to `lm_head`) — a format lesion; its "0.000 control" is the floor by definition; ranking survives the same swap at 1.0×. QUORUM n\* is removal rank, not examples, and Spearman 0.989 with its own random arm. CTRLIFACE/INHERIT sit within ±40% of the k/d floor |
| geometry / dictionaries (18 items) | all DEAD; closeout §3 was too lenient on transplant typing (DOA as an instrument too: [2505.12716](https://arxiv.org/abs/2505.12716) + ERLANGEN's n=5); CURIOSITY 4.10's "five caught degeneracies" are enumerated nowhere; bet B3's ratio was reported "not computed" by GESTALT's own critic | — |
| infra / instruments / process | carried forward into the new wave — see `studies/vla-trace/README.md` | reconciler unloaded; worktrees pruned; branches merged |

**Residual cheap tests, none with a favourable prior (recorded so nobody re-derives them):**
1. BISPEC A9 — is token-permuted quantization error worse because of the rounding *function*, or because global-Δ RTN is magnitude-thresholding + multiplicative rescale while the permuted arm is additive noise (and `randperm(T)` mixes 256 image rows with ~10 text rows)? Text-only Gemma, matched support, within-norm-decile permutation + matched multiplicative rescale; 1–2 GPU-h. Expected: gap closes to ~1×.
2. LACUNA forced-choice VQA under the same swap; <1 GPU-h. Expected: ranking survives, LACUNA collapses into the published format story.
3. Per-coordinate Adam ρ = |m̂|/√v̂ at massive-activation coordinates vs matched-typical, one fine-tune with optimizer-state logging. Expected: ρ depressed (SNR), i.e. the mundane answer.
4. Count-AND-energy-matched random-subspace null as a methods note against the field's rank-matched standard. Methods only.
5. M-A3's banked ppl/task readouts, never analysed. Prior (Adam-mini parity): no retention win.
