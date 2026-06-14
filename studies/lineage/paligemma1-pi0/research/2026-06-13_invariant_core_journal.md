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

### Cross-type — the invariant core is the ENTIRE ATTENTION SUBLAYER [04:23Z]
All 4 attention types BEYOND_NULL_below at every k — 58/58 matrices (q 18/18, k 18/18, v 18/18,
o 4/4 so far):

| type | mean_z @k8 | @k32 | @k128 | n | verdict |
|---|---|---|---|---|---|
| q_proj | −470 | −621 | −824 | 18/18 | all BEYOND_NULL |
| o_proj | −468 | −741 | −1276 | 4/4 | all BEYOND_NULL (strongest; L0 real bottom-8 = **1.5e-08**, near-perfect) |
| v_proj | −184 | −241 | −340 | 18/18 | all BEYOND_NULL |
| k_proj | −167 | −225 | −335 | 18/18 | all BEYOND_NULL |

So the shared-untouched INPUT subspace is the entire attention sublayer — not q-specific, not a
single-matrix artifact. q/o strongest, k/v weaker but unambiguous (k_proj is rank-256 MQA so its null
scale differs — verdict robust). Effect GROWS with k in every type ⇒ the untouched subspace is LARGE
(≥128 of 2048 input dims). gate/up via full2 (running, MLP open question); down via the MLP arm.

OPEN (the scrutiny the elegant result demands): (1) breadth across ALL types — attention DONE (q/k/v/o
all BEYOND_NULL); MLP (gate/up/down) pending — the load-bearing test, since W1 showed the MLP carries
the LARGEST ΔW (rel-frob 0.45 vs attention 0.25), so the MLP is where fine-tuning writes MOST. If the
core holds there too it is a whole-decoder property; if not it is attention-specific. (2) is the
untouched subspace a fine-tuning invariant or a structural property of the input space (dead/constant
input dims, e.g. RoPE/embedding structure)? — the null says the SHARED directions are real structure
(random rotations with the SAME spectrum do NOT leave a common subspace this untouched), but SEMANTIC
vs TRIVIAL is a follow-up. **Another agent is running `invariant_core_triv` (same base/24-ft/q+k) — a
direct probe of exactly this triviality question; independent, not managed here.** (3) the effect GROWS
with k in every attention type ⇒ the untouched subspace is LARGE (≥128 of 2048 input dims), not a thin
core.
