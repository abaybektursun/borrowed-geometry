# Invariant-core probe — what do all PaliGemma-1 fine-tunes refuse to touch? (DISCOVERY, exploratory)

> GEOMETRY-ONLY. Weight-space projection of ΔW; no function/behavior claim. Gemma-1-2B / 18L.
> Exploratory discovery-grade (no pre-reg). Branch `science/invariant-core`.

## Question
Across many fine-tunes of ONE base, is there a weight subspace essentially NONE of them write to —
an invariant core — larger / more coherent than a matched-random (rotation) null predicts?

## Object (reuses the N5c cloud)
- **base** `google/paligemma-3b-pt-224` language_model decoder (the init all 24 ft share); sha `35e4f464`.
- **24 fine-tunes** `google/paligemma-3b-ft-{task}-224` — full-parameter FTs of the identical init
  (the N5c cloud; `2026-06-02_n5c_cloud.json` lists them).
- **ΔW_i** = ft_i.LM_decoder − pt-224.LM_decoder, per decoder weight matrix (18 layers × 7 types).
  NB: this is the FINE-TUNE step, distinct from N5c's ΔW₁ = pt-224 − gemma-2b (the PG1 creation step).
- Load/key-align/ΔW recipe copied verbatim from `infra/aws_pg/jobs/n5c_ft_cloud.py` (fp32 load,
  `_norm_keys`, 18×7 matched, MQA preflight). CPU, fp64, fail-loud.

## Estimand (per (type,layer) matrix M, shape m×n; untouched INPUT dirs live in ℝⁿ)
Normalise each fine-tune to unit Frobenius (so scicap/refcoco, 30–75× bigger, don't dominate the
"across ALL" intersection). Consensus Gram of the SAME matrix across the N=24 fine-tunes:
  G_M = Σ_i ΔWᵢᵀΔWᵢ / ‖ΔWᵢ‖²_F   (n×n, trace = N).
core_k(M) = mean of the k SMALLEST eigvals of G_M  — the jointly-untouched k-subspace (small ⇒ a
direction every normalised fine-tune leaves alone). Swept k ∈ {8,32,128}. Per-matrix (NOT
layer-pooled — layers have different input semantics).

## Matched-random null (rotation-invariance, W12/N5c reduction)
Replace each ΔWᵢ by a random matrix of the SAME shape and SAME singular spectrum: Vᵢ → Haar Rᵢ.
Âᵢ^null = Rᵢ diag(pᵢ) Rᵢᵀ, pᵢ = σ²/Σσ² (REAL normalised squared spectrum). G_null = Σᵢ Âᵢ^null;
read core_k(G_null) over draws → null band. No reuse of the W12 `null_band`/N5c `haar_null`
verbatim (those answer a pairwise-projection estimand in reduced r-space; the joint bottom-subspace
of a SUM of Grams is an n×n object), but the SAME rotation-invariance principle.

## Verdict rule (hardened on the offline gate)
Per matrix×k: z = (real − null_mean)/null_std (NEGATIVE ⇒ core below null ⇒ more coherent than chance).
BEYOND_NULL_below iff real < null-p2.5 AND z ≤ −3 (the z≥3 margin stops a 2.5%-edge graze being
claimed; an iid-random control grazed p2.5 at bottom-8 with z=−2.1). Aggregate: Stouffer z over the
per-matrix z's, per-type and overall; + counts of BEYOND_NULL_below / ABOVE_NULL matrices.

## Validation done before GPU spend
- py_compile OK; AST OK.
- Offline numerics gate: planted k0=40 invariant core → core_8/32 = exactly 0, z≈−400 (pooled) /
  −1300 (single matrix) BEYOND_NULL_below; iid-random control → AT_NULL at all k (after hardening).
- Live SMOKE on AWS (vqav2, q_proj): trace(G)=1.0000 exact, remote load/diff path binds, base+ft
  shas match N5c. (Single-ft real==null by construction — N=1 IS one rotation draw.)

## Runs
- `results/invcore_full` — 6 input-2048 types (q/k/v/o/gate/up), 24 ft, --n-null 40. r7i.4xlarge.
  THE HEADLINE (covers all decoder input-side geometry except down_proj).
- `results/invcore_down` — down_proj (n=16384 input, the eig cost driver), reduced --n-null 10.
  Deferred behind the full arm (Standard vCPU quota serialises r7i jobs).

## Cost note
down_proj's n=16384 consensus Gram makes its null eig ~1.5 min/draw — why it is a separate
reduced arm, not in the headline. The 6 input-2048 types' null is a 2048² eig per draw (tractable).

## Result
(pending — appended on completion with the real numbers + overall verdict.)
