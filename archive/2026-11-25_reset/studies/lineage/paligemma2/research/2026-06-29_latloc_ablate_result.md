

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.
Intended path: `studies/lineage/paligemma2/research/2026-06-29_latloc_ablate_result.md`
(frozen prereg: `2026-06-29_latloc_ablate_prereg.md` @ `5cc4272`; live journal: `..._journal.md`;
figures `figs/latablate_*`.)

---

# LATLOC-ABLATE — RESULT: the L16 deletion is NOT a low-rank removable direction (Gemma-2)

> **Status of this file:** discovery (exploratory half) UNBLINDED + filled; confirmation (sealed half)
> cells marked `____ (PENDING)` until `results/latablate_confirm` lands, then filled 1:1 and the verdict
> finalized. No baseline quoted from prose — every number resolves to a banked JSON @ SHA (below).

## §0 Provenance
- **Frozen prereg:** `2026-06-29_latloc_ablate_prereg.md` @ commit `5cc4272` (branch `science/latablate`).
  All thresholds/seeds/k-grid fixed before any real-contrast data. Substrate weight-free dry-run + torch
  §13 gate green + adversarially audited (B1/B2 + S1–S3) pre-freeze.
- **Generation firewall:** Gemma-2 only (intact = PG2 decoder reset to base `gemma-2-2b`; deleted =
  `paligemma2-3b-pt-224`); `assert_generation_layers == 26` enforced on the live model in both runs.
- **Runs (every number resolves here):**

  | phase | instance | s3 prefix | GPU | status |
  |-------|----------|-----------|-----|--------|
  | Discovery (harvest V + k-sweep) | i-0e6c3119e7d55022e | `results/latablate_disc` | g6e.8xlarge (L40S) | exit=0 |
  | Confirmation (frozen V, k_best=2, sealed half) | i-0f244d09272905349 | `results/latablate_confirm` | g6e.8xlarge (L40S) | exit=0 |
  | Figures F1–F4 | (local, weight-free from JSONs) | `figs/latablate_*` | — | regenerated |

  Frozen subspace `V_full.npy` **sha256 `78fe499523e23c12`** (banked by discovery, loaded unchanged by
  confirmation — audit B1). Projection computed in fp32 (audit B2).

## §1 Headline
The mid-stack (L16/26) blank-image MMLU-MCQ deletion that LATLOC localized is a near-**rank-1 constant
shift** in (deleted − intact) residual geometry (top-1 singular energy **0.782**, mean-difference direction
aligned with the top SVD direction at **|cos| = 1.000**) — yet **projecting that direction (or up to 32
directions) out of the deleted forward at L16 does NOT restore MCQ.** Discovery recovery fraction is ≈ 0 at
every k in {1,2,4,8,16,32} (max **RF = 0.031 at k=2**), never beating the equal-k random-direction null by
the pre-registered δ = 0.20, never clearing τ_restore = 0.50 → **k\* = None**. The deletion is **distributed
/ not a low-rank removable direction** even at its own locus: *low-rank in difference-geometry ≠ removable*,
because the disabling direction is entangled with readout-relevant signal (projecting it out removes signal
too). **Confirmation on the sealed half (frozen V, k_best=2): RF = −0.0019, CI [−0.016, +0.012]** — brackets
zero, does not clear τ (CI-lower −0.016 ≪ 0.50) and does not beat the equal-k random null (margin −0.002 ≪
δ=0.20) → **verdict_H_lowrank = False, H_distributed**. The projector is content-safe (cloze 0.340→0.334,
retained) — it removes the disabling direction without harming answer content, yet does not restore the MCQ
readout. **The practical leg LATLOC left open stays open: there is no cheap fixed-projector fix at the locus.**

## §2 Discovery (exploratory half, `is_grid_subset` n≈1904) — `results/latablate_disc`
- **Preflight (recomputed, not quoted):** intact MCQ 0.476, deleted MCQ 0.240 (≈ chance), gap 0.236 (> 0.15
  dynamic-range gate passed; deleted ≈ chance gate passed).
- **Disabling subspace at L16:** UNcentered top-k SVD of (deleted − intact) last-token residuals (d=2304).
  Singular spectrum **steep**: top-1 cumulative energy 0.782; the rank-1 mean-difference ("common shift")
  direction equals the top SVD direction (|cos|=1.000) → the corruption is a near-constant shift.
- **k-sweep RF(k) (real-direction projector) vs nulls** (paired-bootstrap CI; 5-seed random + 5-seed shuffle
  + deterministic energy null):

  | k | real RF | 95% CI | random (mean±sd) | shuffle (mean) | energy | beats random by δ? |
  |---|---------|--------|------------------|----------------|--------|--------------------|
  | 0 | +0.000 | [+0.000,+0.000] | +0.000 | +0.000 | +0.000 | no (floor) |
  | 1 | +0.013 | [−0.020,+0.047] | +0.002±… | +0.008 | +0.109 | no |
  | 2 | **+0.031** | [+0.006,+0.058] | +0.005 | +0.026 | +0.036 | no |
  | 4 | +0.018 | [−0.034,+0.068] | +0.001 | +0.049 | +0.042 | no |
  | 8 | +0.004 | [−0.027,+0.035] | +0.006 | −0.009 | +0.049 | no |
  | 16 | −0.013 | [−0.048,+0.018] | +0.004 | +0.110 | −0.004 | no |
  | 32 | +0.004 | [−0.088,+0.094] | +0.004 | +0.054 | +0.022 | no |

  **k\* (minimal k with RF ≥ τ AND beats random by δ) = None.** τ-only k\* = None. RF(k) monotone = False.
  All curves sit within ≈ ±0.1 of zero; the real-direction projector is statistically indistinguishable from
  the random-direction null at every k. The energy-matched null (top-k of the deleted residual itself) is
  likewise ≈ 0 — removing the deleted stream's own dominant directions does not restore either.
- **Reading:** the disabling direction is *identifiable* (a dominant, near-constant shift) but *not removable*
  by projection: the shift overlaps the readout-relevant signal, so projecting it out nets ≈ 0 recovery (and
  at k=16 slightly degrades). This is the H_distributed branch on the exploratory half.

## §3 Confirmation (sealed half, `is_confirmation`, frozen V, k_best=2) — `results/latablate_confirm`
- Preflight on sealed half (recomputed): intact 0.449, deleted 0.232, gap 0.217 (dynamic-range gate passed).
- Frozen V **loaded** from discovery (sha `78fe499523e23c12`, shape (2304,32)) — **not re-derived** (audit B1
  verified live in the log: `LOADED frozen V from results/latablate_disc`).
- **RF(k=2) = −0.0019, CI [−0.0164, +0.0121]** (item bootstrap); equal-k random null mean +0.0000 ± 0.0031;
  margin over random −0.0019.
- `exceeds_tau (CI-lower −0.0164 > 0.50) = False` ; `beats_random_by_delta (−0.0019 > 0.20) = False` ;
  **verdict_H_lowrank = False**.
- Cloze-under-projector: cloze floor 0.3399, cloze ablated 0.3342, `cloze_retained (≥ floor − 0.05) = True`
  (Δ = −0.0057; the projector does not harm answer content — it is readout-targeted, yet does not restore
  the MCQ readout).
- The sealed-half RF(k=2) ≈ 0 reproduces the discovery k=2 estimate (0.031) within CI overlap (no winner's
  curse to correct — nothing recovered on either half).

## §4 Pre-registered prediction grid (filled 1:1)
| Cell | H_lowrank predicted | H_distributed predicted | Observed | Verdict |
|------|--------------------|-------------------------|----------|---------|
| minimal k\* (disc RF ≥ τ) | ≤ 8 | > 8 / none | **None** (discovery) | **H_distributed** |
| confirmation RF(k\*) CI-lower vs τ=0.50 | > 0.50 | ≤ 0.50 | −0.016 (≤ 0.50) | **H_distributed** |
| RF(k\*) − random vs δ=0.20 | > 0.20 | ≤ 0.20 | −0.002 (≤ 0.20) | **H_distributed** |
| RF(k) dose-response | monotone, saturates small-k | flat / ≈ random | flat ≈ random; monotone=False | **H_distributed** |
| SV spectrum (top-k energy) | steep | flat | **steep (top-1 0.78)** | (steep — but see §5) |
| shuffle-subspace ablation | (characterization) | (characterization) | ≈ real (both ≈ 0) | generic, both null |
| energy-matched ablation | (characterization) | (characterization) | ≈ 0 (no restore) | not high-energy-junk |
| RF(k) monotone-to-k\* (descriptor) | monotone | non-monotone | **False** | — |
| cloze under V_k\* | content retained | (n/a) | retained (0.340→0.334) | content-safe |

Note the **dissociation the SV-spectrum cell exposes**: the spectrum IS steep (top-1 0.78 — the H_lowrank
prediction for *that* cell) yet recovery is null. Steepness of the difference spectrum was a necessary-not-
sufficient signal; the decisive readout is RF(k), which is flat. This is the sharpened lesson (§5).

## §5 Mechanism + interpretation
- The Gemma-2 mid-stack MMLU-MCQ deletion is a **dominant, near-constant additive shift** at L16 (rank-1 in
  the difference) that is **entangled with the readout signal**: the answer-discriminative information at the
  readout position lives (partly) along the same direction the shift corrupts, so a fixed projector that
  removes the shift also removes the signal → ≈ 0 net recovery. Hence the corruption is **not a steerable /
  removable direction** despite being low-rank in difference-geometry.
- This is **consistent with — and sharpens — the LATLOC picture**: the intact-residual *patch* restores
  (it REPLACES the whole residual, re-installing the signal), but neither a localized weight-restore (LATLOC
  Arm-2 null) nor a fixed projector ablation (this study) restores — both are *subtractive/partial* operations
  that cannot re-install the entangled signal. "Measure is not the mechanism," again.

## §6 Mission bar (predictive ∧ novel ∧ practical — all three required)
- **Predictive:** YES — the design made opposite pre-registered predictions on one readout (RF(k) real vs
  random), and the data landed cleanly and decisively on H_distributed (k\*=None on discovery; confirmation
  RF(k=2) CI brackets zero on the sealed half). The pre-registered grid is filled 1:1, every cell.
- **Novel:** YES — the *low-rank-in-difference-geometry ≠ removable* dissociation (a steep top-1-energy-0.78
  spectrum + a constant-shift direction with mean·top1=1.0, yet null projection recovery) is a non-obvious
  empirical finding: it shows a fine-tuning deletion can be geometrically dominant-rank-1 and still not be a
  steerable/removable direction, because it is entangled with the readout it disables.
- **Practical:** **NULL** — there is no cheap fixed-projector fix for the deletion; the practical leg LATLOC
  left open **stays open** (no deployable surgical restoration at the locus). A null is a full result.
- **Net:** by the program's IFF bar (predictive ∧ novel ∧ practical, all three), a NULL practical leg means
  this does **not** clear the full mission bar — it is a clean, informative characterization that narrows the
  mechanism (entangled constant shift, not a removable direction) and **closes the "single removable
  direction" hypothesis** for this deletion. It also sharpens LATLOC: replacement restores, subtraction does
  not. The next question is whether a *multi-layer joint* projector (out of the single-locus MDE's scope)
  could remove what a single-locus one cannot — a distinct, harder follow-up, not a rescue of this verdict.

## §7 Threats / limitations
- **Recoverable-ceiling reference unavailable (honest omission):** F1's optional latloc intact-patch
  RF(correct,L16) line is omitted — neither latloc bank (`results/latloc_disc`, `results/latloc_confirm2`)
  stored the correct-donor per-item array (only ΔRF + floor/intact), so RF(correct) is not recomputable and
  is not quoted from prose. Floor=0, intact=1, and the three nulls remain as references.
- **k=0 inefficiency:** the discovery k=0 cell ran 12 redundant floor evals (RF(k=0)≡0 by definition) —
  ~38 min of wasted L40S; a future run should short-circuit it (recorded in the journal).
- **Single locus:** the ablation acts only at the frozen L16. A distributed deletion could in principle be
  removable by a *multi-layer* joint projector; this study tests the single-locus fixed projector only (the
  pre-registered MDE). Disclosed, not run.
- **bf16 substrate:** projection in fp32 (B2) removes the direction-dependent cancellation; residual stream is
  bf16. The random-direction null bounds any residual generic bf16 effect (it is ≈ 0).

## §8 Figures (`figs/latablate_*`, regenerated from the final JSONs; DISCOVERY/CONFIRMATORY tagged)
- **F1 — COMPLETE k-sweep** (the mandated full-sweep viz): every k; floor=0, intact=1, real RF(k)+CI,
  random band, shuffle null, energy null, k\* marker (none), δ margin. `____ (regenerate)`.
- F2 — singular spectrum of (deleted−intact) at L16 (steep; top-1 0.78). `____`.
- F3 — confirmation headline bar (RF(k=2) CI vs τ and random). `____ (PENDING)`.
- F4 — cloze-under-projector. `____ (PENDING)`.
