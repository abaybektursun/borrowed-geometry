# Lens 5 — REBASING (user's idea, 2026-08-12): rotate the model so the core = actual coordinates

Origin: user asked "what if we rebase the model? assign the core subspaces to be the actual
dimensions?" Checked: LEGAL as an exact gauge transformation.

## The mechanics (verified reasoning, not yet code)
- Orthogonal R on the residual stream: readers absorb WRᵀ, writers absorb Rᵀ on output side,
  residual addition commutes, attention = inner products = invariant.
- One obstruction: RMSNorm's per-coordinate gain γ. Fix: fold γ into adjacent matrices first,
  then the norm is pure normalization -> commutes with R. Function EXACTLY preserved.
- Machinery is battle-tested in the literature: QuaRot / SpinQuant rotate production LLM
  residual streams for quantization. They rotate to SMEAR outlier coordinates; we rotate to
  CONCENTRATE (core -> coords 1..32) — same tool, opposite sign.
- Open obstruction: core measured per-layer (18 subspaces), stream basis is global. Need
  cross-LAYER core principal angles (NOT in atlas; A1 only did cross-type within layer).
  FREE to compute from banked .npy on S3. High leverage-overlap (~100 shared coords, max
  proj 0.72–0.95 every layer) suggests substantial agreement. Partial overlap -> rebase to
  the shared part.

## Use 1 — engineering collapse
After rebasing, every invention in 01–04 becomes tensor slicing: protected lane = x[:32].
Context-burning bias = bias on a slice. Quantization protection = per-block dtype. Gradient
freezing = zeroing a slice. Two-lane architecture = literal block structure.

## Use 2 — canonical checkpoint format
"Basis cards" (04/4.5) upgraded: ship the model already rotated; conserved structure is part
of the layout. Cross-model comparison = compare slices.

## Use 3 — THE STANDOUT: gauge intervention on Adam's implicit bias
Adam is per-coordinate -> NOT rotation-invariant (SGD is). Worked 2D example: constant
g=(10,1): Adam steps η(1,1); in a 45°-rotated basis the same gradient steps η(√2,0) in
original coordinates. What counts as "a coordinate" is part of Adam's algorithm.
TENANT's suppression grips the core BECAUSE the core is concentrated in ~100 identifiable
coordinates (huge per-coordinate denominators exactly there).

Two opposite interventions, both function-preserving:
  (a) ALIGN (core -> axes): suppression aligns perfectly with the core. Prediction: avoidance
      as strong or stronger.
  (b) SMEAR (Hadamard-rotate the core across all 2048 coords): no coordinate is core-specific
      -> per-coordinate denominators see blends -> Adam LOSES the lever. Prediction: core
      moves ~like SGD (16–22x) under plain Adam.
Because the rotated model computes the IDENTICAL function (same outputs, same loss landscape),
any change in core motion has exactly one possible cause: Adam's basis-dependence. Cleanest
causal test of the TENANT mechanism conceivable — no optimizer swap, no architecture change,
no data change. Also doubles as a no-code "let-it-breathe" (01/1.2): if (b) releases motion
in the helpful low-dose regime, rotation alone is the regularizer.

## First tests, in order
1. FREE: cross-layer core principal angles from existing banks (also feeds the global-R
   feasibility question).
2. ~0 GPU: γ-fold + rotate gemma-2b, verify bit-level function preservation on a logit batch
   (the QuaRot check).
3. ~3 GPU-h: fine-tune rotated vs unrotated on one task from the 24 (same recipe), measure
   core motion ratio. This is the causal experiment.

## Failure modes to name in any spec
- fp16 numerics: rotation mixes magnitudes; axis-concentration INCREASES outlier peaks
  (opposite of QuaRot's goal) — activation dynamic range may suffer; run fp32 or bf16 first.
- Tied embeddings and the vision-tower projection also read/write the stream — must absorb R.
- If cross-layer agreement is weak, a global R only partially aligns; report the captured
  fraction per layer, don't pretend.
