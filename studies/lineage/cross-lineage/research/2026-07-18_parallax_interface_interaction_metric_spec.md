# PARALLAX token-prior-invariant interface metric

Status: **frozen for future held-out use; existing PG2 replay is discovery-only**  
Metric: `token_prior_invariant_association_v1`  
Paid action: **OFF**

## Why the old aggregate is not enough

The equal-token PG2 control removed answer-length weighting, but its negative class followed output
token B around all three cyclic mappings. A raw probability gain can therefore rise because the
model changes its global preference for A, B, or C rather than because a held-out image becomes more
diagnostic of the correct semantic class. Counterbalancing and averaging do not remove a
token-by-codebook interaction when one rotation itself fails.

This metric asks the narrower question we actually need: **after removing global output-token
preference, does training increase the association between held-out image class and its mapped
output token?**

## Frozen estimand

For each codebook and checkpoint, construct a 3×3 matrix

`M[c,t] = mean held-out summed log likelihood of candidate token t for images in semantic class c`.

Double-center that matrix:

`I[c,t] = M[c,t] - rowmean[c] - colmean[t] + grandmean`.

For registered semantic-to-token mapping `m`, score the mapped cells:

`S = mean_c I[c,m(c)]`.

The codebook effect is `ΔS = S(final) - S(base)`. The program-level effect is the mean `ΔS` over
the three frozen cyclic codebooks.

The algebra removes three nuisance components:

1. additive semantic-class difficulty is removed by row centering;
2. additive global A/B/C preference is removed by column centering;
3. fixed base prompt/codebook affinity is removed by final-minus-base differencing.

It deliberately does **not** remove semantic×token or codebook×training interactions. Those are the
interface nonuniformities the control must expose rather than average away.

## Gates and null

Before scoring, every snapshot must contain the same balanced held-out item set, one complete A/B/C
candidate triplet per item, finite summed log likelihoods, a bijective frozen mapping, and one equal,
stable processor-labeled suffix count. A failure is `VOID`, not zero evidence.

The provisional range branch requires all of the following:

- the mapping-marginalized `ΔS` is positive;
- the lower endpoint of a deterministic 95% paired, semantic-stratified bootstrap interval is
  strictly positive (`10,000` draws; seed `20260718`);
- a shared balanced semantic-label permutation null rejects at one-sided `p ≤ 0.05` (`9,999`
  permutations; seed `20260719`);
- every codebook has strictly positive `ΔS`;
- every semantic class has strictly positive interaction gain after mapping marginalization.

The balanced permutation holds the exact images, candidate scores, codebooks, and class counts fixed
while breaking the image-to-semantic assignment. It is the direct null for the phrase
“image-conditioned.” A positive average cannot hide one harmful codebook or one harmful semantic
class.

Any green result remains provisional and nonpromotional. It establishes range only for the exact
lineage, task, recipe, and interface population under test.

## Registration boundary

The PG2 V3 result, its raw candidate rows, and an exploratory token-centering diagnostic were seen
before this instrument was frozen. Therefore replaying V3 can test implementation, reveal mechanism,
and determine whether the already-registered red remains coherent, but it can never become a
confirmation or rescue the registered verdict.

Confirmatory use requires a fresh source contract frozen after this document, an unseen held-out item
population and interface assignment, the exact implementation and planted-test hashes, a separate
one-shot launch identity, and the ordinary no-create/confound gates. PG2 remains a supporting lineage;
it cannot rewrite valid PG1 within-lineage evidence or create a single PG1→PG2 causal chain.

## Adversarial plants

The implementation must prove before any paid run that:

- a true mapped image-class interaction passes;
- pure output-token shifts and pure class-difficulty shifts produce exactly zero gain;
- combined row and column shifts leave the statistic invariant;
- one negative codebook and one negative semantic class remain red despite positive aggregates;
- unequal suffix lengths, incomplete candidate cubes, item drift, mapping drift, and nonfinite values
  void before adjudication.

