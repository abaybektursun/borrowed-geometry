# HANDLE — result: the map is a map, not a handle (and four hunts around it)

**Spec:** `2026-07-13_handle_spec.md`, frozen sha256 `501fe64c…`, commit `c5875f7`, branch
`science/handle`. **Executed** 2026-07-13/14 on AWS pg (PaliGemma-1 `google/paligemma-3b-pt-224`,
eager, bf16; PG2 `paligemma2-3b-pt-224` for Arm X). All numbers below are recomputed from the
banked `metrics.json` on `s3://pg-lineage-769063704696/results/handle_*`; the frozen decision
rules are in `handle_core.py`; the blow-by-blow is in `2026-07-13_handle_journal.md`.

## Question

CARRY established a **map**: fine-tuning's direction-specific "write" is carried in a
679-dimensional stiff subspace (top-679 eigvectors of the SPECTER stiffness metric Q at 50 % of
tr Q) that holds only *chance-level* write energy but the *gain* (median gain_frac ≈ 0.76). A
679-dim subspace is a map, not a tool. HANDLE asked the question that decides whether it becomes a
**handle**: does a much smaller core (k ≤ 50) inside the stiff space carry most of the skill, and
is the Q-eigenvalue *ordering* load-bearing — and around that MDE, four open hunts (the benignity
mechanism, the two unnamed objects, the witness set, a second-model replication).

## Setup

The primary statistic is **null-referenced by construction** (the CARRY R-C lesson made law):
`excess_k = gain_frac(core_k) − band_k`, where `core_k` = swap-shell install of ΔW projected onto
the top-k Q eigvectors, and TWO matched-random bands separate the hypotheses — `band_k` (random
k of all 2048 eigvectors) and `band_k^stiff` (random k *within* the 679 stiff space, the control
that distinguishes "top-of-ordering matters" from "any stiff directions suffice"). Ladder rungs
k ∈ {5,10,20,50,150,350,679}. Population: the 12 CARRY-scored sealed fine-tunes on their assigned
tasks. Validation before any GPU: a 27-test D-suite (every §6 branch + degenerate completions +
historical replays) and a real-data offline gate that reproduced CARRY's banked stiff-cell energy
to **rel_err 7e-9**. Gate-0 reproduced a banked CARRY sealed cell's score **bit-for-bit**
(`preflight_delta = 0.0`).

## Results

**R1 (the MDE headline — `H_ordered-broad`).** On the 12 sealed FTs (12/12 range-passed, 0 VOID),
the compact core is **not** a handle. Median **k_half = 350** (CI [350, 679]) — the gain reaches
half its final value only near the top of the ladder (H_compact's pre-registered killer,
k_half > 150, fires cleanly). Small cores carry almost nothing: median `excess_k` vs band rises
+0.005 (k=5) → +0.033 (k=50) → +0.130 (k=350) → **+0.143 (k=679)**. So the stiff *map* is real and
carries the write (excess_679 vs band clears, CI [0.094, 0.187]), and its **eigenvalue ordering is
functionally real** — top-k beats random-within-stiff (`band^stiff`) at 3 rungs (k=20/50/350) — but
the skill is stored **broadly and graded** across the 679 directions, not in a compact core. *The
map is a map, not a handle.* `[results/handle_h_sealed]`

**R2 (discovery ≠ sealed, and why).** The discovery-6 rehearsal landed `H_carry-fails-to-redetect`
(excess_679 vs band straddles 0; band^stiff never cleared). The sealed-12 — CARRY's strong
stiff-beats-band 12/12 set — landed `H_ordered-broad`. The signal lives where CARRY put it; the
weaker discovery FTs do not reproduce it. The frozen rule was rehearsed on discovery and applied
verbatim to sealed (no threshold moved). `[handle_h_disc vs handle_h_sealed]`

**R3 (benignity escapes all four candidates — `H_none-ranks`).** Which property predicts why a
structured activation error is behaviourally benign, given the global operator cannot (CARRY R9,
ρ=0.238)? Over ≥12 error families (CARRY's 8, reproduced bit-for-bit + a 5-rung δ-mixture ladder),
no property reaches |ρ|≥0.7 with damage: dependence_fraction −0.454, feature_alignment −0.399,
massive_coord +0.107, incoherence +0.033. The δ-dependence ladder shows a **clean monotone-negative
dose-response** (Kendall τ = −1.0; more error-token dependence → less damage) — a real factor — but
the **rotated twin is not broken** (it too is monotone), so the trend rides partly energy/coherence
magnitude, not purely the token-dependence direction. Benignity is quadruply-instrumented and still
unnamed. (Disclosed one-sided-threshold: the frozen race `ρ≥0.7` is positive-only and cannot detect
a benignity-predictor's negative ρ; it did not bite — no |ρ|≥0.7 either way.) `[results/handle_q]`

**R4 (a latent structure NAMED — `H_carrier-named`).** The coherent-spread carrier — the object
behind the 110× draw-to-draw damage spread of coherent activation corruptions, *unnamed after four
programs* — is the **top-8-spike-subspace energy** (`spike_p8`): τ = +0.611, exact-permutation
p = 0.012, BH-pass, the sole candidate clearing τ≥0.6. Held to the bar with scrutiny: the margin is
thin — the naming rests on the **n=9** g-sweep family, τ only 0.011 over the 0.6 bar; n_eff_interaction
τ=0.556 is a close, also-significant 2nd; and the literal banked regressor on the SEPARATE SPECTER
c1_rows continuity set (**n=6**) is borderline (p=0.068). A named structure that clears the frozen null —
reported as a hypothesis-to-confirm on a larger draw set, not an over-unification. `[handle_n_carrier]`

**R5 (a genuinely new object — `H_spikes-new-object`).** The 8 L0 spikes match *nothing* in the
SigLIP-side library (image-mean, patch-position harmonics, projector rowspace, embedding PCA,
massive coords) at ≥3× Haar — closest is image_mean at 2.97× (a near-miss). Combined with CARRY's
weight-side null, the spikes escape **both** libraries: the strongest "genuinely new object"
certificate. Arm N's asymmetry: the *carrier* of the coherent spread is named (the spikes' energy),
yet *what the spikes are* stays open. `[handle_n_spikes]`

**R6 (the worst cases are scatter — `H_scattered`).** SPECTER's adversarial witness directions are
**direction-idiosyncratic** (mean smallest principal angle 0.959 rad = 0.62× the Haar band 1.553 —
moderately clustered but ABOVE the ≪-Haar compact-surface bar of 0.5×), not a compact low-dim control
surface — bounding every compact-boundary story. Install-tracking: install success
**anti**-correlates with witness alignment (ρ = −0.764; yes-rate 0.235→0 as probes align with the
witnesses) — installability avoids the worst-case structure, it does not ride it. (Disclosed: with
only 4 SPECTER witnesses, the d_eff clause is non-binding; the angle clause carries the verdict.)
`[results/handle_b]`

**R7 (first cross-model scope boundary + an instrument boundary — Arm X).** On PG2 (Gemma-2), the
**two-regime energy law lands-elsewhere** (PG1 H_two_regime → PG2 H_flat) — the first measured
cross-model scope boundary, which no amount of PG1 work could supply. The three *operator* laws
(ordering, kernel theorems, mid-stack spike depletion) are an **honest, richly-diagnosed VOID**: the
SPECTER analytic-operator instrument (validated on Gemma-1) does not certify on Gemma-2 — the
**finite-difference is ~10⁴× the analytic** vᵀHv (fp32: analytic 2.09e-6 vs FD 0.0216; ~6.6e8× in
bf16, where the bf16 FD is itself an artifact) across four ruled-out hypotheses (KV-cache,
soft-capping, bf16 precision, a residual scaling mismatch); the first-order gradient connects and
even the fp32 scalar second-derivative connects (~9 % off), but the operator's v-projection
quadratic form does not certify — the failure is localized to the operator wiring, not an absence
of curvature. The operator laws' PG2 replication remains open (a Gemma-2-native
operator instrument is the named next step). Write-side = VOID (no PG2 per-task FT adapters exist).
`[results/handle_x]`

**R8 (Arm T — the demonstration: `H_shared-substrate`).** With K* = 20 (frozen from R1), the cores
are **one shared object, not portable task-specific modules**. Own-core beats other-core on the own
task in only **1 of 30** ordered discovery pairs (p_diag = 1.0 — the opposite of module structure);
deletion is **non-selective on 0/6** FTs (removing the K*=20 core drops the own-task gain a trivial
0.002–0.019 while dropping ppl 0.5–1.6 — the small core is not what carries the task, it is a
high-stiffness backbone). The core census: pairwise cross-FT overlap **0.831 ≫ Haar 0.027** (the 6
cores are nearly the *same* subspace), yet that shared object overlaps COMWRITE's consensus write
**U_wr only 0.037** and the conserved core **U_unt 0.035** — so it is **neither** U_wr **nor** U_unt,
but a distinct shared top-stiff substrate every adaptation writes to. This reinforces R1: with skill
stored broadly, the small "core" is a shared backbone, not a handle. *(Disclosed confound: the
0.831 cross-overlap is partly construction-driven — every K*=20 core is projected onto the SAME top-20
Q eigvectors, so the cores share that 20-dim subspace by definition, and the within-679-stiff Haar
null understates the chance floor; the ROBUST, confound-free R-T evidence is the diagonal dominance
1/30 and deletion 0/6, both of which cannot be inflated by the shared projection.)* `[results/handle_t]`

## §11 prediction grid (filled 1:1 at unblind)

| # | quantity | prediction | result |
|---|---|---|---|
| P1 | R-H sealed | H_compact 0.45 (author) / H_set-property 0.50 (rehearsal-informed) | **H_ordered-broad** — MISS on both top priors (a genuine lands-elsewhere) |
| P2 | CARRY re-detect | excess_679 clears vs band ≥10/12 | **HIT** (median +0.143, 12/12 range-passed) |
| P3 | R-T modules | H_modules (conditional on H_compact) | **MISS** → H_shared-substrate (diag 1/30; cores not modules) |
| P4 | R-T census | cores overlap U_wr above Haar, not identical | **MISS** — cores overlap U_wr only 0.037 (≈Haar); a distinct shared object, not U_wr slices |
| P5 | R-Q race | H_dependence-mechanism (med-high) | **MISS** → H_none-ranks (benignity escapes all four) |
| P6 | R-Q δ-ladder | monotone-neg, twin broken | **PARTIAL**: monotone-neg τ=−1.0 (hit) but twin NOT broken (miss) |
| P7 | R-N-a carrier | banked spike regressor orders the draws (low-med; all-miss 0.35) | **HIT** on the g-sweep (spike_p8 named) / borderline on the literal c1_rows set |
| P8 | R-N-b spikes | identify with patch harmonics (low-med) | **MISS** → new object (nothing ≥3× Haar) |
| P9 | R-B | H_low-dim-surface, d_eff≤10 (med) | **MISS** → H_scattered (angles ≈ Haar) |
| P10 | R-B install | install tracks witness alignment (med-low) | **MISS** (anti-tracks, ρ=−0.764) |
| P11 | R-X | replicate + ≥1 lands-elsewhere (med) | **PARTIAL**: ≥1 lands-elsewhere HIT; replicate not shown (operators VOID) |
| P12 | program | ≥1 standing claim re-scoped by these controls | **HIT** (H_compact killed; several priors corrected) |

Misses dominate — as pre-registered ("the lineage's most productive rows have been its misses").
Each miss is a correction banked, not a loss.

## Mission-bar assessment (predictive ∧ novel ∧ practical)

The MDE's bar-clearing world was **H_compact** (a portable handle → all three legs at once). It is
**killed**. So HANDLE does not deliver the handle. What it delivers instead:
- **Predictive + novel:** a clean characterization of *how fine-tuning stores skill in the stiff
  map* — the ordering is real (not a set property) but the skill is distributed and graded, not
  compact (R1); a latent structure named after four programs (R4, spike-subspace energy = the
  coherent-spread carrier); a genuinely-new object certified against both libraries (R5); the
  worst-case set shown to be generic scatter, not a control surface (R6); the first cross-model
  scope boundary (R7).
- **Practical:** the honest answer to "can we compress the adaptation to a compact core" is **no,
  not on the Q-spectrum** — which redirects protection/merging/deletion successors away from a
  compact-core strategy and toward the graded profile (what sets its shape). R4's named carrier is
  a candidate compression-benignity screen to test. This is a mechanism result, not a
  bar-clearing handle; reported as such.

## What we do not know

1. **What sets the gain-vs-k profile's shape** (R1) — the ordering is real but broad; the shape is
   the successor's object, and it is not the Q-eigenvalue magnitude (random-within-stiff nearly
   matches top-k). 2. **Whether `spike_p8` survives** a larger coherent-draw set (R4 is n=9, thin).
3. **What the L0 spikes are** (R5, unidentified against both libraries). 4. **Whether the operator
   laws replicate on PG2** (R7 operator VOID — needs a Gemma-2-native instrument or a resolved
   scaling). 5. **What names the benignity carrier** (R3, escapes all four candidates).

## Provenance / reproducibility

Frozen spec + 9 per-arm tags (`handle-freeze-<arm>-2026-07-13`) verify `FREEZE_OK`. Every job
asserts the spec sha256 pre-launch. Wiring bugs fixed during execution (all driver-level, spec
unchanged, R-W2): Xet-download (PG2 cache-hit), a CPU/CUDA device mismatch in rotate_offtoken, a
d_eff expm1 overflow, and the PG2 operator instrument (unresolved → honest VOID). Figures:
`handle_figures.py` (15-figure suite, regenerated post-critic). Registries updated: `RESEARCH_INDEX.md`,
`studies/lineage/README.md`.
