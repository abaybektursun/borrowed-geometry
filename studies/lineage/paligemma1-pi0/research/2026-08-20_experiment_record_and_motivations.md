# The experimental record, categorized, with motivations (2026-08-20)

Built from four parallel artifact-verified inventories covering every program in the corpus.
Each lineage is written as a CHAIN OF QUESTIONS, because that is what it is: almost no experiment
here was chosen freely. Each was forced by the previous one's result, or by a defect found in the
previous one's instrument. The motivation is the point of this document; the numbers are the
receipts.

Verification note: DARWIN and MERCATOR rows are agent-verified at S3 artifacts. ERLANGEN, GESTALT,
PRAGNANZ, TENANT, REFEREE and HUMBOLDT were read from result docs only. Everything else was
recomputed locally.

---

## LINEAGE 1 — What does fine-tuning remove, and can it be located, removed, restored, or predicted?

**Founding observation.** A fine-tuned model sat at chance on multiple-choice MMLU while every
geometry and feature instrument read "preserved." That dissociation is the object the whole
program was built on.

1. *Can the change be isolated in weights?* — No, five separate ways: the update is full-rank,
   largely out of the activation span (f_perp 0.81), entangled with forgetting, and matching the
   teacher's output distribution does not restore the capability (the KL-closure cliff).
2. *Is the zero even real?* — Real as accuracy, but metric-induced. The margin is dispersion, not
   retained signal, and zero-gradient probes do not resurrect it.
3. *Is it gone or latent?* — Latent. The capability re-learns cheaply (+0.642). Two later programs
   then closed this arm's confounds: a rank-floor claim of 512 collapsed to ≤64 once an α-scale
   confound was removed, and a fair-baseline control showed a from-scratch model fits the data
   *harder* (CE 1.700 → 0.115) and still recovers only chance — so the effect is reachability,
   not compute.
4. *What exactly is gone?* — Recognition is ~85% retained while multiple-choice sits at chance.
   The loss is a readout collapse, not erasure.
5. *Where is it?* — A causal mid-stack locus (ΔRF 0.365), confirmed by cross-model residual patching.
6. *Is that locus removable?* — No. It is a near-rank-1 constant shift entangled with the readout;
   projecting it out at any rank recovers nothing. Replacement restores, subtraction does not.
7. *Does the model's own feature basis localize it better?* — No. Its sparse-autoencoder features
   localize no better than a linear basis.
8. *Is the answer present but masked?* — No. It is not linearly present at any depth.
9. *What does the pretrained backbone still contribute?* — Reachability without content: real
   in-lineage (+0.745 [0.64, 0.86] vs scratch), destroyed by robot training (−0.765 vs its parent,
   and a *powered* null vs scratch), and **holistic** — no component carries it. Attention 0.05,
   MLP −0.01, early −0.03, and the conserved subspace's own span −0.027 [−0.11, +0.06],
   indistinguishable from random.

**What this lineage settled:** the loss is a readout collapse over retained content; it has a
causal locus that is not removable by projection; no cheap weight-read predicts recovery beyond
‖ΔW‖ (correlation −0.987 with weight distance); protection-based reuse is the wrong shape because
the carrier cannot be localized.

---

## LINEAGE 2 — There is a subspace no fine-tune writes. What is it?

**Founding observation.** Across 24 fine-tunes of one base model, the bottom eigenspace of the
consensus Gram of their updates is shared. Nobody writes there.

1. *Is it dead weight?* — No. Ablating it costs +49.1 perplexity against +2.1 for a
   dimension-matched random subspace (23.8×).
2. *Is it where fine-tuning forgets?* — No. Fine-tuning does catastrophically forget general
   language modelling, but the loss is in the complement. A protection method aimed here is not
   motivated.
3. *What does it compute?* — Position and addressing, under an energy-controlled double
   dissociation. Frozen verdict H_generic: the label is under-determined.
4. *Is that the attention sink?* — No. Concentrating attention on **any** single token craters
   position decodability; a matched-mass non-BOS control does 107% of the damage. Not sink-specific.
5. *Where did it come from?* — Pretraining. Ablating it in the base model costs ~52× a matched
   random subspace, so the multimodal install walked around structure that already existed.
6. *Why is it avoided?* — The optimizer. Gradient enters at 16.1–16.5× the matched-random rate
   while displacement leaves at 0.19–0.20×; run from the same snapshot under convergence-gated SGD
   and displacement rises to 16.3–22.3×, i.e. to the gradient ratio. Only the update rule changed.
7. *Is it q/k-specific?* — No, and the author's prediction that MLP cores would not exist was
   refuted in the direction of greater generality: the construction clears its null at every
   projection site, and the **MLP cores are the strongest** (gate z −919, up −842, vs q ≈ −400).
8. *Is it the reusable value?* — No. It does not carry reachability (Lineage 1, step 9).
9. *Is the gradient-capture claim itself controlled?* — Only against Haar. Against a
   coordinate-leverage-matched control the subspace captures **less** than the control
   (0.263 vs 0.401), and the 16.25× figure is q_proj-only with a 5th–95th percentile range of
   [0.001, 25.56].

---

## LINEAGE 3 — Does any of this survive better controls, other models, and its own theory?

This lineage exists because the answers in Lineage 2 were all measured against random subspaces of
matched *dimension*, and the objects being tested carry anomalous *energy*.

1. *Does the object exist outside one model family?* — Yes. The same construction, run
   independently on four base models with each model's own controls at its own width, finds a
   consensus-avoided, coordinate-concentrated band at every one. The pre-registered refuter — "no
   such subspace exists outside the Gemma family" — did not fire. Caveat carried: the per-base
   effect statistics are Haar-priced, and no object crosses between bases.
2. *Does it survive an energy-matched control?* — No, and it inverts. At matched removed energy the
   random twin costs 4.96× more on a 14B census core, 5.03× under a spectrum-matched control, and
   2.90× [2.74, 3.08] on the paper's primary object, cheaper in 98 of 98 paired windows.
3. *Is the suppression predicted by closed-form theory?* — Partly. The pinning horizon T* = σ²/μ²
   is internally sound under audit, with a regime rider; but membership predicts banked reality at
   0.046 against an activation-energy incumbent at 0.394, so the theory has no measurement reach.
4. *Does the subspace transport along a real lineage?* — Partly. Priced against a traffic null, the
   two robot hops clear it (+0.053, +0.024) while the multimodal install does **not** (−0.135).
   The two clearing hops correlate at r = 0.86. The hop designed to break the remaining circularity
   was specified and never run.
5. *Is the paper's chain one object?* — No. Two constructions on the same base model overlap at
   median Jaccard 0.059 against a rotation-null floor of 0.008 — 7× chance — while two disjoint
   halves of the *same* family reproduce each other at 0.307. So distinctness is an object
   difference, and the same-object ceiling at n=12 is itself a result: a consensus subspace
   reproduces itself only about a third of the way.
6. *Does low reader gain explain the inversion?* — Directionally. The energy-matched twin reads
   2.23× the band against a cost ratio of 2.90, about 75% of the gap in logs. Frozen verdict
   MECHANISM-DIRECTIONAL, not MECHANISM-EXPLAINS. The two-factor law returned CURVE through a
   degenerate-arm guard, so it is neither established nor cleanly tested.

---

## LINEAGE 4 — What survives the hops of a real production lineage?

**Founding question.** The base model has multimodal descendants and those have robot-policy
descendants. What survives each hop, and do our instruments still work there?

1. *Is faculty loss recipe-dependent?* — Yes, and faculty-selective. One policy consumed the
   multimodal faculty, another largely retained it; the shell is exonerated.
2. *Does anything in the frozen feature set predict per-faculty survival?* — No.
3. *What does the deployed controller read from its backbone?* — A direction-specific but
   distributed subspace. Ablation craters robot success monotonically while an energy-matched
   control leaves it intact, but no small rank floors control, so there is no freezable handle.
4. *Where did that read come from?* — Pretraining, and it is **distinct** from the conserved
   subspace of Lineage 2 (overlap at or below its matched-random null; robot training also
   conserves that subspace while writing freely elsewhere).
5. *Do the readouts work at the far hop?* — Mostly not, and this is the lineage's largest result
   class. 135 of 155 voided cells fail one statistical-power gate. Four readout×faculty
   combinations have a ceiling sitting inside its own band. Perplexity at the robot policy reads
   1.8e13 against the parent's 24. A frozen text probe's full-stream ceiling on the policies is
   **negative**. A design with one probe per faculty would have emitted 135 confident labels
   describing its own instruments.

---

## THE CROSS-CUTTING PATTERN — and why it is the paper

Across all four lineages, the same event recurs. A claim clears a null matched on **dimension
count**, or on **chance**, or on **uniformity**. A later control matched on the quantity the object
actually has — removed activation energy, coordinate leverage, attention mass, spectral placement,
magnitude profile — then absorbs, inverts, or scopes it.

An audit found **24 landed instances**, 13 of them activation-side. A partial list of what got
re-priced by a better control: the subspace's load-bearing reading (inverts ~5×); its induction
content (sign reverses in the same artifact); its gradient capture (a leverage-matched control
captures more); its language-variance anomaly (its complement varies more); a rank floor of 512
(collapses to ≤64); a "distinct backbone" (a projection artifact, split-half stability 0.83 → 0.264);
a timing claim of 470× (an artifact; true ratio 2.5); a per-unit-energy drift claim (outside its
band on the **low** side); a dictionary-atom causal handle (an energy gap); a late-layer
concentration of 25–42× (3.8–9.4× once a weight-profile floor is excluded).

Several of these controls were built only because an earlier instrument was found to be unable to
fail: a bottom-k eigenspace's energy share is bounded by k/m for any positive semi-definite matrix,
so every avoidance-ratio row is spectrum decay; a base-matrix control showed the model's own
untrained weights sit below the same band; a gate compared zero objects and still emitted a verdict.

**This is why the paper is a methods paper and not a discovery paper.** The single result that
survives its own protocol at full strength is the energy-matched inversion, replicated on two
substrates and 98 of 98 paired windows. Everything around it was either scoped by a better control
or is still open. A paper that reported the inversion alone would be one more claim in the class
this record shows to be unreliable. A paper that reports the protocol, demonstrates it on its own
flagship object, and publishes what it destroyed, is making the claim the record actually supports.

---

## THE PAPER SUMMARY, built on this record

> Take a pretrained transformer and 24 fine-tuned copies of it. In one attention layer, find the
> 32 input directions whose weights none of the 24 fine-tunes changed. Ablate them: project the
> layer's input onto the orthogonal complement of those directions, then measure how much
> next-token loss rises on held-out text. Against the same ablation using 32 random directions,
> the loss rise is 23× larger. That is the standard evidence that a subspace is doing work. But
> those 32 directions hold 24% of the input's squared norm, averaged over tokens, and 32 random
> directions hold 1.5%. So the comparison is mostly measuring how much signal each ablation
> removed. Redraw the random directions to remove the same 24%, and ablating the conserved
> directions now costs 2.9× **less** than ablating the control, in 98 of 98 text windows. Ablating
> the 32 highest-energy coordinates instead raises perplexity by more than 10,000, so carrying a
> lot of signal does not by itself make a direction cheap to remove. The result is about the
> control, not about the subspace. An audit of our own record finds 24 further claims where a
> control matched on the right quantity later absorbed or reversed the finding.

**Why this is the summary.** Every abstract term is a named object at first use: the directions are
input directions to one attention layer; "ablate" is projection onto the orthogonal complement;
the loss is next-token loss on held-out text; the control is 32 random directions; "size" is the
dimension count, which is the wrong thing to hold fixed, and 24% of the input's squared norm is the
right thing. It states the measurement, the reversal, the guard against the opposite misreading,
and the base rate of the failure mode. Every clause is a measured quantity with an artifact behind
it. Nothing in it is a metaphor.
