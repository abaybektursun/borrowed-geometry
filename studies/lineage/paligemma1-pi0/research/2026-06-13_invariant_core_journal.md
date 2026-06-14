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

## Result (q_proj CONFIRMED; full 6-type in progress)

**q_proj has a large consensus-untouched INPUT subspace — an invariant core FAR beyond null.**
Per-matrix, across all 24 fine-tunes, the bottom-k eigenvalue of the per-ft-unit-Frobenius consensus
Gram is far BELOW the matched-random rotation null at every k:

| q_proj (3 layers) | real bottom-k | null mean | z range | verdict |
|---|---|---|---|---|
| k=8  | 9.2e-6 … 5.0e-4 | 1.5e-3 … 3.2e-3 | −485 … −544 | 3/3 BEYOND_NULL_below |
| k=32 | 1.1e-5 … 9.7e-4 | 1.6e-3 … 3.3e-3 | … | 3/3 BEYOND_NULL_below |
| k=128| 2.0e-5 … 1.4e-3 | 1.7e-3 … 3.5e-3 | up to −1850 | 3/3 BEYOND_NULL_below |

real/null median ratio 0.14 at k=8 (most extreme L0: 0.006, ~165× below null). The effect GROWS
with k (z −511→−1068 mean) ⇒ not a tiny core: a LARGE (≥128 of 2048) consensus-untouched input
subspace. The matched-random null controls for each ΔW's spectrum, so this is real shared structure
in WHERE the fine-tunes write — an input subspace all 24 same-init fine-tunes leave essentially
alone, vastly more coherent than chance.

Reproducibility: re-run at n_null=20 gives BIT-IDENTICAL real values (the Gram is deterministic);
z=−412/−419 (vs −505/−486 at n_null=40 — fewer draws, marginally larger std, same verdict). The
signal is robust to draw count.

Two runs at n_null=40 (`invcore_full`, killed for pace after q_proj L0-2) and n_null=20
(`invcore_full2`, all 6 input-2048 types, RUNNING; r7i.4xlarge ~5 min/full-rank matrix). down_proj
(n=16384) deferred to a reduced arm. Data: `2026-06-13_invariant_core_metrics.json`,
`2026-06-13_invariant_core_qproj_confirm.json`.

### Cross-type — the invariant core GENERALISES (not q-specific) [03:39Z]
q_proj COMPLETE: **18/18 layers BEYOND_NULL_below at every k** (mean_z −470 / −621 / −824 at
k=8/32/128; Stouffer −1992 / −2635 / −3495). k_proj: **2/2 BEYOND_NULL** (L0 z=−212, L1 z=−121).
So the shared-untouched INPUT subspace is at least attention-wide (q AND k), not a single-matrix
artifact. k_proj's effect (mean_z −166) is smaller than q's (−470) but unambiguous (k_proj is rank-256
MQA so its null scale differs — verdict robust to that). v/o/gate/up via full2; down via the MLP arm.

OPEN (the scrutiny the elegant result demands): (1) breadth across ALL types — in progress (q,k
BEYOND_NULL; v/o/gate/up/down pending). (2) is the untouched subspace a fine-tuning invariant or a
structural property of the input space (dead/constant input dims, e.g. RoPE/embedding structure)? —
the null says the SHARED directions are real structure (random rotations with the SAME spectrum do
NOT leave a common subspace this untouched), but SEMANTIC vs TRIVIAL is a follow-up. (3) the effect
GROWS with k (q mean_z −470→−824) ⇒ the untouched subspace is LARGE (≥128 of 2048 input dims), not a
thin core.

### Open-Q#2 RESOLVED — TRIVIALITY TEST: not dead-weight, not striking; a per-layer q/k-shared low-σ residual

> Branch `science/invariant-core-triv`; job `infra/aws_pg/jobs/invariant_core_triv.py` (reuses
> invariant_core load+diff path VERBATIM). q_proj + k_proj, all 18 layers, k∈{8,32,128}. 24 ft, same
> base sha `35e4f464`. CPU fp64 fail-loud, g6e.2xlarge (G-quota; Standard quota was full = the
> `invcore_full2` run, NOT touched). STATUS exit=0. Offline numerics gate passed first (random
> k-subspaces overlap = k/n to 0.1%; planted-trivial U_unt=base-bottom ⇒ overlap=1.0; σ-readout
> cleanly separates small-σ end 0.035× from large-σ end 1.95×). Data:
> `2026-06-13_invariant_core_triv_metrics.json` (slim) + S3 `results/invcore_triv/out/`.

The untouched subspace U_unt(M,k) = span of G_M's k SMALLEST eigenvectors. We SVD the BASE weight
W0 = pt-224's q/k matrices; its input directions are the right-singular vectors V (top-σ = most-used,
bottom-σ = barely-used). Squared-cosine subspace overlap of U_unt with base-top / base-bottom vs the
random baseline k/n (n=2048), plus σ̄_unt/σ̄_global = energy-weighted mean base σ INSIDE U_unt over the
global mean (≪1 ⇒ trivial/small-σ land; ≈1 ⇒ directions the base actively uses).

**TEST A — kills BOTH extremes.**
- *Not striking (not the most-used directions):* base-TOP overlap is BELOW random in **28/36** matrices
  at k=8 (27/36 @k32, 30/36 @k128); mean TOP/rand ≈ 0.8×. U_unt has essentially ZERO enrichment in the
  base's heavily-used input directions. So MEANINGFUL-in-the-strong-sense (used dirs every ft preserves)
  is FALSE.
- *Not pure dead-weight either:* σ̄_unt/σ̄_global (all 36) = **0.65 @k8 → 0.82 @k32 → 0.91 @k128** — NOT
  ≈0. If U_unt were the base's barely-used null space the ratio would be ≈0; instead it spans MID-σ
  directions the base actively uses (k_proj ratios 0.65–1.18 @k8; one q_proj L0 outlier at 0.057 is the
  only near-dead matrix). base-BOTTOM overlap is only mildly above random for q (k=8 mean 0.026 vs 0.0039
  ≈7×; shrinks to ~1.8× by k=128) and AT/below random for k_proj.

**TEST B — the actual structure: a per-LAYER subspace SHARED across q and k.**
- q_proj-vs-k_proj at the SAME layer share their untouched subspace massively: mean overlap **0.45 @k8 =
  114× random** (every layer 0.18–0.63), 21× @k32, 5× @k128.
- cross-LAYER q-vs-q is at random: L0–vs–L1/L9/L17 overlap ≈ **0.001 (= random 0.0039)**. So U_unt is
  layer-LOCAL, not one global residual subspace. (Only adjacent late layers share weakly: L9–L17 ≈ 0.19.)

**VERDICT (one line): NEITHER trivial dead-weight NOR a striking preserved-used-subspace — the shared-
untouched subspace is a PER-LAYER, q/k-SHARED, moderately-low-σ residual subspace** (σ̄_unt/σ̄_global
0.65→0.91, zero overlap with base-TOP, 114× shared between q and k within a layer, random across layers).
Decisive number: σ̄_unt/σ̄_global = 0.65/0.82/0.91 at k=8/32/128 — well above the ~0 a dead-weight artifact
would give, well below the ≫1 a most-used-directions story needs. The original "invariant core" is real
weight-space structure but is NOT the base's unused directions and NOT its most-used ones; it is a
mid-spectrum, layer-local, attention-shared band. This is a diagnostic geometry result (does not by
itself meet predictive∧novel∧practical); the natural next probe is whether ablating U_unt at a layer is
behaviorally inert (it should be, if these directions carry little function despite mid-σ) — an
activation test, not a weight-space one.
