# SAV-B — representation overlap predicts latent relearnability: result (DISCOVERY)

> **Status: RESULT v1 + same-pass critic fold (the critic checks below ran before this
> doc was written; verdict path reproduced bit-identically from the banked units block).**
> Prereg `2026-06-12_sav_b_prereg.md`, frozen `sav-b-pred-prereg` @ `2aa27a3` (analysis
> plan frozen before any outcome–predictor join; one wikitext repo-id fix post-freeze,
> mechanical, `49e440d`). Artifacts: `results/savb/savb_metrics.json`; S3
> `savb_exec_a2` / `savb_exec_b2` (the aborted `savb_exec_a` ran 0 science steps).
> **DISCOVERY-grade by §7 pre-commitment (n = 13 units, single seed, lenient p < 0.10).**

## Verdict (frozen rule, mechanical)

# **H_repr-predicts-latent SUPPORTED (DISCOVERY) — with the scope cut to BETWEEN-REGIME separation.** Layer-9 subspace overlap adds out-of-sample power over weight-space baselines: ΔLOO-R² = +0.808 (base −0.303 → +0.505), perm p = 0.012 on S(16k); secondary S(1k) agrees (Δ = +3.43, p = 0.002). Sensitivity analysis localizes ALL of the gain to the three low-overlap units (π0, π0.5, refcoco-seg): within the tight near-task family the predictor has no detectable resolution.

| primary S(16k) | ρ (Spearman) | CI95 |
|---|---|---|
| **overlap (repr)** | **+0.610** | [0.000, +0.967] |
| L2-to-base | −0.522 | [−0.885, +0.214] |
| LMC barrier | +0.478 | [−0.187, +0.857] |
| a64 (cached, 2/13 imputed) | −0.407 | [−0.775, +0.236] |
| rhoL (cached, 2/13 imputed) | +0.368 | [−0.209, +0.786] |

LOO family (frozen rule): {L2, LMC} R² = **−0.303** (worse than the mean predictor — the
linear weight-space model is useless here) → +overlap **+0.505**, Δ = **+0.808**,
permutation p = **0.012** < 0.10 ⇒ SUPPORTED.

## The 13-unit map (units sorted by overlap)

| unit | overlap | S(16k) | S(1k) | L2 | note |
|---|---|---|---|---|---|
| tallyqa | 0.841 | 0.869 | 0.588 | 340.1 | |
| okvqa | 0.839 | 0.849 | 0.539 | 340.0 | |
| science-qa | 0.838 | 0.838 | 0.099 | 340.1 | only positive LMC (+2.68) |
| gqa | 0.836 | 0.738 | 0.240 | 340.4 | |
| rsvqa-lr | 0.836 | 0.816 | 0.370 | 340.0 | |
| nlvr2 | 0.835 | 0.829 | 0.538 | 340.1 | |
| **PG1 (chain)** | 0.834 | 0.809 | 0.245 | 340.0 | SAV-A frozen cells, seed-mean |
| stvqa | 0.829 | 0.902 | 0.418 | 340.1 | |
| coco35l | 0.824 | 0.861 | 0.522 | 341.2 | |
| cococap | 0.821 | 0.811 | 0.477 | 340.2 | |
| **refcoco-seg** | **0.615** | **0.592** | **0.014** | 352.7 | the one "distant" N5C task |
| **π0 (chain)** | **0.505** | **0.149** | 0.052 | 630.6 | consumed (SAV-A) |
| **π0.5 (chain)** | **0.488** | **0.068** | 0.036 | 1127.2 | consumed (SAV-A) |

Texture: every near-task fine-tune sits in a four-thousandths-wide L2 band (340.0–341.2
— Frobenius distance is SATURATED and carries no within-family information), while
overlap spreads 0.82–0.84 in-family and collapses to 0.49–0.61 exactly where recovery
collapses. The three regimes the program established (recoverable PG1-like / floor-at-1k
refcoco / consumed robot-policy) are ordered by overlap with zero inversions on S(16k)
regime membership.

## Critic fold (same-pass; all checks run before belief)

1. **[reproduced]** Verdict path re-executed from the banked units block:
   Δ = +0.8083, p = 0.0120 — bit-identical to the banked values.
2. **[MAJOR, folded into scope]** Drop-cluster sensitivity: excluding {π0, π0.5} →
   Δ = −0.664, p = 0.17; excluding only refcoco-seg → Δ = −1.011, p = 0.85; N5C-only
   ρ(overlap, S16) = +0.394, CI [−0.345, +0.964]. **The LOO gain lives entirely in the
   three low-overlap units.** Headline scoped to between-regime separation; no
   within-family claim is made.
3. **[noted]** The baselines' R² is negative — "adds power over L2/LMC" is partly
   "the linear weight-space model fails outright" (L2's monotone signal, ρ = −0.52, is
   real but grossly nonlinear: 340 → S 0.8, 631 → 0.15, 1127 → 0.07). The frozen rule
   compared LOO-R²; Spearman is reported alongside so the reader sees both.
4. **[noted]** Cached a64 also clears the LOO bar descriptively (Δ = +1.06, p = 0.003)
   — but 2/13 of its values are median-imputed (PG1, π0.5), and the imputation itself
   carries cluster information; descriptive family only, per prereg.
5. **[disclosed]** Single adapter seed; chain outcomes are 3-seed means while N5C are
   1-seed (heteroscedastic units; SAV-A 16k seed spreads ≤ 0.05 bound the noise);
   recipe E selected on BASE, uniform across units; refcoco-seg is both the lone
   "distant" task_distance unit and the lone intermediate point — one unit carries the
   within-Gemma-1 dose-response (that is what DISCOVERY-grade means here).

## Reading (program synthesis hook)

The §1 grid's missing row now has its answer: **representation overlap is the readable
correlate of latent preservation across regimes** — recoverable units cluster at
overlap ≈ 0.83, consumed units at ≈ 0.50, and the lone intermediate task sits between
on both axes. Weight-space magnitude (L2/Frobenius) saturates within one fine-tuning
generation and only separates generations; the cheap one-forward-pass representation
read tracks what the expensive gradient probe (SAV-A trainings) measures. As a
PRACTICAL instrument: a screening read for "is the capability still latent?" before
paying ~4 GPU-h of relearning probe per checkpoint — at DISCOVERY confidence, pending
a within-regime replication with more intermediate-distance units.

## Compute

13 units' predictors + 20 trainings + 26 confirmation evals across 2 pipelines:
A2 6.5 h + B2 6.3 h ≈ **12.8 GPU-h** (under the 24–28 estimate — L40S trained the 16k
cells ~2× faster than budgeted) + ≈0.8 wasted on the aborted first wave (wikitext
repo-id, both instances). Program cumulative ≈ **85 GPU-h** of the 75–110 envelope.
