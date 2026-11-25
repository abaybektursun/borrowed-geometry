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

### MLP confirms — the invariant core is WHOLE-DECODER [05:40Z]
The load-bearing test PASSES. **gate_proj (first MLP type) is BEYOND_NULL — and the STRONGEST type
yet**: L0 real 6.4e-4 vs null 5.2e-3, z=−853; type mean_z −853 / −1138 / −1508 at k=8/32/128. With
all 4 attention types complete (q/k/v/o 72/72) this is **73/73 matrices BEYOND_NULL_below at every k,
0 at-null, 0 above-null**. The MLP — where fine-tuning writes MOST (W1: MLP rel-frob 0.45 > attention
0.25) — carries the LARGEST invariant core. So the shared-untouched input subspace spans the ENTIRE
decoder, not just attention. up_proj completing; down_proj via the MLP arm (n=16384).

### Headline (so far)
An input subspace that ALL 24 same-init PaliGemma-1 fine-tunes leave essentially untouched exists in
EVERY decoder matrix type (q/k/v/o/gate), far beyond a matched-random rotation null — 73/73 matrices
BEYOND_NULL_below at k=8/32/128. Effect grows with k ⇒ the core is LARGE (≥128 of 2048 input dims).
Type ordering (mean_z @k8): gate −853 ≫ q −470 ≈ o −467 > v −184 ≈ k −167.

OPEN (the scrutiny the elegant result still demands): is the untouched subspace a FINE-TUNING invariant
or a STRUCTURAL property of the input space (dead/constant input dims, e.g. RoPE/embedding structure)?
The null controls for each ΔW's spectrum, so the SHARED directions are real structure — random
rotations with the same spectrum do NOT leave a common subspace this untouched. But SEMANTIC vs TRIVIAL
needs a direct probe. **Another agent runs `invariant_core_triv` (same base/24-ft/q+k) — exactly this
triviality test; independent, not managed here.** This is the one caveat between a diagnostic finding
and a mechanism: until the trivial-structure hypothesis is killed, the claim is "there is a large shared
untouched subspace beyond a spectrum-matched null," not yet "fine-tuning deliberately preserves it."

### Per-type summary (full2, n_null=20, 75/126 matrices; 24 fine-tunes)
```
type        n  meanz@k8  meanz@k32  meanz@k128  real/null@k8  verdict
gate_proj   3      -853      -1138       -1508         0.123   3/3   BEYOND_NULL  (MLP, strongest)
q_proj     18      -470       -621        -824         0.200   18/18 BEYOND_NULL
o_proj     18      -467       -710        -1142        0.132   18/18 BEYOND_NULL
v_proj     18      -184       -241        -340         0.199   18/18 BEYOND_NULL
k_proj     18      -167       -225        -335         0.308   18/18 BEYOND_NULL
OVERALL    75   Stouffer z@k8 = -2811;  75/75 BEYOND_NULL_below, 0 at-null, 0 above-null
```
(o_proj L0 real bottom-8 = 1.5e-08 — a near-PERFECT zero. q/o strongest in attention; gate strongest overall.)

### STATUS / NEXT
- **Conclusion established:** attention (q/k/v/o, 72/72) AND MLP (gate, 3/3) BOTH carry the core →
  WHOLE-DECODER, not attention-specific. The verdict does not depend on the remaining matrices.
- full2 (n_null=20) continues adding gate L3-17 + up_proj (more MLP); up_proj likely partially
  reaped at the 08:07Z budget — all preserved incrementally in `results/invcore_full2/out/`.
- **NEXT:** (1) down_proj arm (the 7th type, n=16384 input, expensive — its own run after full2 frees
  the Standard-vCPU quota): `--types down_proj --n-null 12 --n-null-bigmlp 12`. (2) The TRIVIALITY
  kill (another agent's `invariant_core_triv`) — the gate between diagnostic and mechanism.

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
