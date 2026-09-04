---
name: paper-evaluation
description: Evaluate ML/AI papers into four tiers (enduring / solid / mediocre / bad) using the deep attributes that predict whether a result survives adversarial re-analysis and becomes load-bearing for the field. Use when the user asks to evaluate, review, rank, triage, or compare papers, judge a literature sweep, assess novelty/quality of external work, or decide whether a paper's claim can be trusted or built on. Produces a tier verdict + per-dimension scores + the single observation that would change the tier.
---

# Paper evaluation

**The one law behind everything here:** *a paper's worth is what survives adversarial
re-analysis, times what comes to depend on it.* Every attribute below is one of those two
factors made checkable. Citation counts measure fashion; dependency measures load. Venue
measures fashion; survival measures truth.

**Three quantities that must never be conflated:**
- **Quality** — evidence discipline; would the result survive the strongest skeptic with the authors' own data?
- **Impact** — what changed downstream (can be large for bad papers: physiognomy classifiers made headlines).
- **Endurance** — will anyone depend on the *content* in 5 years, rather than citing it as related-work filler?

This skill scores quality directly, forecasts endurance, and treats realized impact as
evidence, never as ground truth.

**Grade against the knowledge of the paper's publication date**, not today's. A 2015 paper
is not mediocre for missing a 2020 control — but it IS bad if it missed a control its own
contemporaries ran.

---

## Part 1 — The deep attributes of great papers

Nine attributes. Each opens with its law — one sentence you can quote without this file —
followed by how to check it. These are the *meta*; Part 2 turns them into a scorable rubric.

### A1. Load-bearingness (the dependency test)
*Great papers are things other work sits on; good papers are bricks; mediocre papers are paint.*
The ultimate retrospective measure of a paper is whether later work **depends** on it — uses
its artifact, assumes its law, studies its named phenomenon — rather than merely citing it.
Prospectively, ask: **"what specifically would someone build on top of this?"** If the honest
answer is "nothing — they'd cite it in a related-work paragraph," the ceiling is mediocre.
Attention (primitive), Chinchilla (law), GPT-3's in-context learning (named phenomenon),
LoRA (tool): four different ways to be load-bearing.

### A2. The claims/evidence ratio
*The single fastest read on quality: are the claims exactly as large as the evidence?*
Great papers routinely UNDER-claim (ResNet claimed image classification and delivered a
universal primitive). Bad papers' claims live in the abstract and die in the tables.
CHECK: rewrite the abstract's central claim in one sentence, then find the single table/figure
that must support it. Measure the gap. An abstract saying "understands," "emergent,"
"solves," or "general" backed by one benchmark at one scale is a ratio ≫ 1.

### A3. Could it have failed? (falsifiability-in-practice)
*A paper whose every possible outcome supports its headline is an advertisement.*
Ask: given this exact design, what result would the authors have had to report as a failure —
and would that result have been publishable to them? If no reported experiment could have
falsified the central claim, evidence discipline is absent no matter how many experiments ran.
The strongest positive signal: the paper reports an experiment that *partially went against
them* and keeps it. (House form: every claim enters with the observation that would kill it.)

### A4. The achievable-null discipline
*"Better than zero" is not evidence; "better than the best cheap alternative" is.*
The modal mediocre paper beats an untuned baseline, an old number quoted from another paper's
table, or chance. The solid paper beats: the tuned baseline at matched compute/data, the
matched-random control (same size/energy/structure, random content), the shuffle, and the
simplest method that could possibly work. Lucic ("Are GANs Created Equal?") and Henderson
("Deep RL that Matters") exist because whole subfields skipped this.
CHECK: find the sentence describing how baselines were tuned and what they cost. If it does
not exist, assume the delta is tuning artifact until proven otherwise. Check seed variance:
a delta inside the seed band is zero.

### A5. Intervention over correlation (mechanism honesty)
*A probe is a hypothesis; an ablation with dose-response is a result.*
Mechanism claims ("the model uses X," "X causes Y," "X is encoded and drives behavior") need
an intervention — ablate, patch, steer, swap — that moves the outcome past a matched-random
control, ideally monotonically in dose. Probing/correlation/attention-map papers narrated as
mechanism are the largest mediocre genre in interpretability (probe AUROC measures probe
capacity — control-task and knowledge–action-gap results both show internal decodability
does not imply behavioral use).
CHECK: for every mechanistic sentence, find the intervention. None → the claim is descriptive;
re-score the paper as if the mechanistic language were deleted.

### A6. Separate the artifact from its story
*The field forgives a wrong theory attached to a working artifact; it never forgives a right
theory with no artifact.*
Adam's convergence proof was wrong; batch norm's "internal covariate shift" was debunked;
both endure because the artifact was real and separately verified. So grade the ARTIFACT
(does the thing work, under honest controls?) and the EXPLANATION (is the mechanism story
demonstrated or narrated?) as two different objects. Papers that honestly mark that boundary
("we show it works; we conjecture why") age best of all. Papers whose *only* contribution is
the story inherit the story's full risk.

### A7. Compression (simplicity as evidence)
*If the contribution survives being stated in one sentence, and the ablations isolate that
one thing, the paper is probably real.*
Great papers are almost embarrassingly simple in retrospect: one move (identity shortcut,
scaled dot-product attention, low-rank delta) against one named failure. Complexity is a
tell: a method with six coupled components and no ablation isolating each is indistinguishable
from noise fit to a benchmark — and usually is (the X-former genre).
CHECK: state the contribution in one sentence. If you cannot, either you haven't understood
it or the paper doesn't have one. Then count: does each added component have an ablation?

### A8. Honest scope (tested vs claimed)
*One setting is an anecdote; the claim's population must be the tested population.*
Measure the gap between the scope of the claim ("LLMs do X") and the scope of the evidence
(one model family, one scale, one metric, one seed). Great papers either test across regimes
(scales, families, metrics) or scope the claim exactly and say what was not tested. Watch for
scale-fragility specifically: results that erode when scale changes (lottery-ticket strong
form) or exist only below/above a scale threshold — a paper unaware of its own regime is
scoped wrong even if honest.

### A9. Information (surprise to the calibrated reader)
*A paper's information content is how far it moves the field's predictive distribution.*
Confirming consensus with more decimal places is useful, low-info work. Naming something real
that nobody had compressed into a handle (grokking, double descent, attention sinks, in-context
learning) is high-info even with modest experiments — IF the phenomenon replicates. And the
Bayesian tax is symmetric: a surprising claim requires proportionally stronger evidence, so
high surprise with thin evidence is a red flag, not a virtue.
CHECK: "before reading, what would a well-calibrated expert have predicted? After believing
this paper, what changes in their predictions or their next experiment?" If nothing changes,
low info, whatever the production values.

---

## Part 2 — The scoring rubric

### The claim-type key (read before scoring — it governs what D3–D5 demand)

A paper is scored against the discipline its CLAIM TYPE requires. Demanding a null of an
existence proof, or excusing one on a comparison, are both category errors — and the first
of the two is how conservative rubrics under-rate exactly the demonstration-class papers
that most often become enduring.

- **Existence** ("X is possible" — AlexNet, GPT-3, AlphaGo): needs NO baseline-beating null;
  n=1 legitimately proves existence. What it needs: a leak-free demonstration, a stated
  selection protocol (no cherry-picking), and re-derivability. The null question becomes
  "could a trivial or known method also do this?"
- **Comparison** ("X beats Y"): the full achievable-null discipline — tuning parity, matched
  compute/data, seed bands. D3 bites hardest here; most mediocre papers are comparisons.
- **Mechanism** ("X works because Z"): interventions with dose-response against matched-random
  controls (D5 primary). Correlation evidence scores as descriptive, whatever the prose says.
- **Law** ("Y scales as f(X)"): out-of-sample prediction in a held-out regime. A law fit and
  evaluated on the same range is a curve, not a law.
- **Phenomenon** ("X happens; here is its name"): replication across seeds/models/scales, and
  the boring-explanation sweep run FIRST (metric artifact, contamination, threshold effect).
- **Resource** (dataset / benchmark / tool): construction validity, contamination hygiene,
  discriminative headroom (does it spread current methods?), documentation completeness.

Multi-claim papers are scored per claim. A claim of one type sold on evidence of another —
a comparison narrated as a mechanism, a curve narrated as a law — is a D2 hit, not a D3 one.

**Non-empirical papers, briefly:** theory papers — score D3/D7 as "do the theorem's
assumptions make contact with any setting the experiments (anyone's) inhabit?"; surveys —
coverage honesty and compression value (D8); position papers — do they make a falsifiable
prediction, or only a vocabulary? If only a vocabulary, ceiling MEDIOCRE.

### The dimensions

Eight dimensions, scored 0–3 each. Score every dimension with a one-line justification —
a score without the observation behind it is decoration.

| # | Dimension | 3 (enduring-grade) | 2 (solid) | 1 (mediocre) | 0 (bad) |
|---|---|---|---|---|---|
| D1 | **Question** | decision-relevant; BOTH outcomes interesting; the field needed the answer | real question, honest niche | interchangeable with 50 neighbors; only one answer was publishable | question is broken or ethically confounded by construction |
| D2 | **Claims discipline** (A2, A8) | claims ≤ evidence; scope stated exactly; limitations are real, not ritual | minor abstract-inflation, correct in body | abstract claims materially exceed tables | claims decoupled from evidence |
| D3 | **Null & controls** (A4) | beats the best achievable null; tuning parity; seed variance shown; contamination checked | credible baselines, some gaps disclosed | beats zero / untuned / quoted-from-elsewhere baselines only | control could not fail, or the confound IS the result |
| D4 | **Falsifiability** (A3) | kill conditions visible; adverse results reported and kept | design permits failure; authors probed some weaknesses | no experiment could have falsified the headline | self-adjudication (model grades itself, authors grade their own defense) |
| D5 | **Mechanism honesty** (A5, A6) | interventions with dose-response OR artifact/story boundary explicitly marked | mostly interventional; some narration flagged as conjecture | correlation/probing narrated as mechanism | mechanism story contradicted by their own data |
| D6 | **Artifact & reproducibility** | ships a primitive/law/dataset/named phenomenon; stranger can re-derive from the paper | code+data real; recipe complete; load-bearing details in the paper | key details missing; hand-tuning hidden; "available upon request" | irreproducible in principle (leaked eval, private data, undisclosed selection) |
| D7 | **Robustness of scope** (A8) | survives scale/family/metric changes, or regime-boundary mapped | robust within stated scope | single model, single scale, single metric, claims beyond | result exists only inside its own confound |
| D8 | **Information** (A9) | moves expert predictions; names something real | genuine increment; the field is better for it | more decimal places on consensus | moves predictions in the WRONG direction |

**Retrospective dimensions** (only for papers old enough to have a record — weigh heavily
when available, they are the ground truth the rubric approximates):
- **R1 Dependency realized**: does later work build ON it (use the artifact, assume the law) vs cite it as wallpaper?
- **R2 Survival record**: what happened when someone attacked it? Survived (great), scoped-down (solid), superseded silently (mediocre), debunked (bad). A paper nobody bothered to attack is unpriced, not proven.

### Hard gates (caps that no other virtue lifts)

1. **Unfailable-control gate** → BAD. Self-grading (the model/method evaluates itself), leaked
   or contaminated eval, defense tested only against attacks that cannot see it, confound
   perfectly aligned with the label (scanner tags, photo provenance). One instance caps the
   paper at BAD regardless of everything else.
2. **Null-less-delta gate** → at most MEDIOCRE. Headline is a benchmark delta and no
   achievable null / tuning-parity / seed-variance evidence exists anywhere in the paper.
3. **Claims-inflation gate** → at most MEDIOCRE. The abstract's claim is not supported by any
   single table in the paper (the claim lives only in prose).
4. **Broken-question gate** → BAD. The question itself encodes the confound or an unethical
   premise (inferring protected traits from proxies the dataset construction guarantees).

### Tier assignment

- **ENDURING (great)** — D-total ≥ 20 with no dimension below 2, AND the A1 dependency test
  passes at primitive / law / named-phenomenon / tool grade — a concrete artifact someone will
  build ON, not just cite. The A1 test is the binding constraint, not the sum: a corrective or
  synthesis that clears the arithmetic but ships no such artifact stays SOLID (anchor-consistent:
  Lucic/Henderson/control-tasks are SOLID; Chinchilla is ENDURING because it replaced the law it
  broke). For old papers: R1 strong + R2 survived.
- **SOLID (good)** — no gate tripped, **no dimension at 0**, D-total ≥ 14, evidence honest and
  controlled; the field is better for it. Most genuinely good papers live here and never
  leave — that is a fine place to be. (A 0 on any dimension that does not trip a gate caps
  the paper at MEDIOCRE: one dead dimension is a hole, not a discount.)
- **MEDIOCRE** — a null-less delta, an interchangeable method, a probe narrated as mechanism,
  a confirmation with production values. Not wrong; weightless. Nothing will depend on it.
- **BAD** — any hard gate tripped, or R2 = debunked. Negative dependency: the field must
  spend effort cleaning up after it.

**Boundary cases to handle deliberately** (these calibrate more than the clean cases):
- *Wrong story, real artifact* (Adam, batch norm): ENDURING — score the artifact; note the story.
- *Real phenomenon, eroded strong form* (lottery ticket): SOLID — the discovery stands, the strongest claim did not.
- *A correction that became a law* (Chinchilla): ENDURING — corrections rarely reach here; it must replace what it broke, not just break it.
- *The corrective genre* (Are GANs Created Equal?, Deep RL that Matters, obfuscated-gradients, emergence-mirage): usually SOLID. Hold correctives to the same bar — a debunking with an unfailable gate is also BAD.
- *High-impact bad* (physiognomy, MIT-curriculum): BAD. Press coverage is not a dimension.
- *Toy-scale versions of true theses*: SOLID at best, usually MEDIOCRE — being early at toy
  scale earns priority for the *name*, not for the *result*.

---

## Part 3 — The evaluation procedure

### Phase 0 — Triage (10 minutes; most papers end here)

1. Rewrite the central claim in one sentence (A7 check comes free).
2. Jump to the main results table. Find the baseline rows. Ask: *who tuned these, at what
   budget, and where does it say so?* (D3)
3. Look for seed variance / CIs. A delta without a band is a claim without evidence.
4. Ask the killer question: *what result would have counted as failure here?* (D4)
5. Check eval provenance: is the test set public+old (contamination risk), scored by the
   method's own family (self-adjudication), or clean?
6. Verdict: gate-tripped (→ BAD, stop), obviously null-less delta (→ MEDIOCRE unless the deep
   read finds hidden controls), or worth a deep read.

### Phase 1 — Adversarial deep read

Adopt the strongest skeptic's stance: *you have the authors' data; what is the first thing
you try to make the result disappear?* Then check whether they tried it.

- List the three cheapest artifact-explanations for the headline (tuning delta, contamination,
  confound, metric threshold effect, seed luck, capacity mismatch). For each: did the paper
  run the check? Score D3/D4 from this, not from the rhetoric.
- **Read the appendix.** Bodies are buried there: the ablation that didn't work, the second
  dataset where the effect halves, the "we found this sensitive to" sentence.
- Verify internal consistency on 2–3 numbers: does the text's number match the table? Does the
  figure match both? (Transcription drift inside a paper predicts deeper carelessness.)
- For every mechanistic sentence, find the intervention (A5). Delete unearned mechanism
  language and re-read the claim — does anything remain?
- Check the strongest competitor's treatment: is it run at matched conditions or quoted from
  its own paper under different conditions?

### Phase 2 — The record (for papers with history; forecast for new ones)

- Search: replications, failed replications, rebuttals, "X considered harmful," follow-ups
  that silently drop the method. Score R1/R2.
- For new papers, forecast instead: name what would someone build on this (A1), and the single
  most likely way this dies. Tag the forecast as a forecast.
- Verify the paper actually says what you are about to claim it says — quote-level, from the
  paper, never from a summary, a tweet, or an abstract of an abstract. (Provenance discipline:
  a claim about a paper is verified at the paper.)

### Phase 3 — Report

Output format, always:

```
TIER: ENDURING | SOLID | MEDIOCRE | BAD
DEPTH: triage | deep-read   CLAIM TYPE: existence | comparison | mechanism | law | phenomenon | resource
CLAIM (one sentence, yours not theirs): ...
GATES: none tripped | <gate + the observation>
SCORES: D1..D8 with one-line justifications  [+ R1/R2 if applicable]
THE SWING OBSERVATION: the single new fact that would change the tier
  (e.g., "if baselines were tuned at matched budget this rises to SOLID";
   "if the eval predates the training cutoff this falls to BAD")
WHAT TO STEAL: the reusable thing regardless of tier — an instrument, a control,
  a named failure mode, a dataset. Bad papers teach controls; say which.
```

Never output a tier without the swing observation — a verdict that names what would
change it is falsifiable; one that doesn't is vibes.

---

## Part 4 — Evaluator failure modes (score yourself before scoring the paper)

- **Venue/big-lab halo.** NeurIPS orals and famous-lab tech reports fail gates at the same
  rate the rubric says, not the rate the brand implies. Score blind to affiliation first.
- **Math intimidation.** Density of notation is not evidence. A theorem about a setting the
  experiments don't inhabit supports nothing (check the assumptions against the actual runs).
- **Demo halo.** A striking demo is a sample, not a distribution. Ask for the base rate.
- **Citation-count proxy.** Fashion, not load. Use dependency (R1), which requires actually
  looking at HOW citing papers use it.
- **Novel-vocabulary conflation.** A new name for a known thing is not a new thing. Check
  whether the renamed object has a pre-2-years-ago literature.
- **Effort sympathy.** 10,000 GPU-hours spent on a null-less design is 10,000 GPU-hours of
  noise. Scale of effort never substitutes for a control.
- **Contrarian bias.** Debunking feels smart; hold correctives to the identical bar.
- **Interested-party evals.** Closed weights + internal benchmark + the evaluating party sells
  the result = a claim, not evidence. Score what an outsider can verify; the rest is D6 ≤ 1.
- **Hindsight.** Old papers are graded against their contemporaries' available controls.
- **Recency hype / recency dismissal.** This-week papers are neither revolutionary nor noise
  by default; they are unpriced. Say "unpriced," score what is checkable, forecast the rest.
- **Agreement bias (the house one).** A paper that flatters your program's thesis gets the
  *harder* read, not the softer one — elegance and convergence with your own beliefs is a
  reason for more scrutiny, not less.

---

## Part 5 — Calibration anchors

Fixed reference points; recalibrate an evaluation by checking it against these.

**ENDURING:** Attention Is All You Need (primitive); ResNet (one move, one named failure,
clean ablation); AlexNet (the demonstration that reset priors); Adam + batch norm (real
artifacts that outlived their wrong stories — score artifact and story separately);
Chinchilla (predictive law; the rare correction that replaced what it broke); GPT-3 (named
in-context learning); LoRA, word2vec, DDPM (tools the field runs on).

**SOLID:** double descent, grokking (named, replicable phenomena); induction heads / toy-model
superposition (careful groundwork, endurance still being priced); StreamingLLM / massive
activations (honest phenomenon-naming); Are GANs Created Equal?, Deep RL that Matters,
control tasks for probes, the emergence-mirage paper, the BN-debunking paper (the corrective
genre at its best); lottery ticket (real discovery, eroded strong form — the canonical
boundary case).

**MEDIOCRE (genres — the instances are interchangeable, which is the point):** the X-former
explosion (+0.3, untuned baselines, didn't transfer); benchmark deltas without seed bands;
probing-without-intervention narrated as mechanism; steering/SAE application papers that skip
the elicitation baseline and the random-perturbation control; prompt papers with n=1 model.

**BAD:** the ICLR-2018 adversarial-defense cohort (controls that could not fail — broken
within weeks by obfuscated-gradients analysis); "GPT-4 passes MIT at 100%" (leaked prompts +
self-grading); the COVID imaging wave (62 models, zero usable — shortcut confounds);
physiognomy revivals (broken question + confound as classifier); strong LLM theory-of-mind
claims that flipped under trivial perturbation.

---

## Part 6 — Batch mode (literature sweeps)

When evaluating many papers (a sweep, a related-work audit, an agent memo of findings):

1. Triage-only first pass on everything; deep-read only what survives or what a decision
   depends on. State explicitly which papers got which depth — a triage verdict presented
   as a deep-read verdict is a provenance violation.
2. Verify existence and claims AT THE PAPER for every load-bearing entry (search + fetch);
   an agent's summary of a paper is a claim about the paper, not the paper.
3. Report as a ranked table: tier, one-line claim, swing observation, what-to-steal. Separate
   VERIFIED (read at source) from REPORTED (relayed, unverified) in the table itself.
4. For the sweep's purpose (prior-art, novelty threat, method import), end with the decision
   the sweep was run to inform — a sweep that ends in a list instead of a decision is unfinished.
