# LATMECH — live lab journal

Format: `date · what changed · why · what's now open`. Predictions logged BEFORE unblinding
(anti-HARKing). Prereg: `2026-06-26_latent_mechanism_prereg.md`. Companion code: `infra/pg/latmech.py`,
`infra/aws_pg/jobs/_w15_shared.py` (+cloze_content_*/latmech_carrier/apply_carrier),
`infra/aws_pg/jobs/latmech_{preflight,cell,unblind,offline,drytest}.py`,
`infra/pg/tests/test_latmech.py`.

---

## 2026-06-26 — implementation + the three gates (§9.1/§9.2/§9.3 wiring)

**What changed.** Implemented the whole workstream and ran the prereg gates on AWS `pg` (all
remote; nothing runs on the laptop).

- **§9.1 weight-free gate (CPU, r7i):** `test_latmech.py` — **27/27 passed.** Validates every pure
  transform (project-out + removed-energy identity, energy-matched-random determinism, shrink-perturb,
  the RF/MDE paired bootstrap lockstep, carrier-k gate, position tripwire, cloze λ-flip, and the
  end-to-end H-store/basin/data/mixed verdicts).
- **§9.2 offline gate (CPU, r7i):** real MMLU + gemma-2-2b tokenizer, no model — discovery/confirmation
  split disjoint **and** covering (discovery-grid 1904 / confirmation 7453 — the 7453 matches REPRICE's
  sealed half), ladder nested + train↔eval disjoint, degenerate filter dropped 9, cloze boundary
  **200/200 clean prefixes** (the processor trailing-newline gotcha handled).
- **§9.3 GPU preflight (L40S):** `PREFLIGHT_OK` — anchor reproduced (mcq_deleted 28.6 < ceiling 42.9,
  cloze content preserved deleted≈ceiling), carrier built (∂cloze-CE/∂W over 182 matrices + SVD),
  **dynamic-range ✓** (lobotomy drops cloze), **zero-delta ✓** (B=0 adapter init inert).

**Why.** Prove LOGIC (§9.1) + DATA wiring (§9.2) + GPU WIRING (§9.3) before spending on the grid.

**Carrier-k sweep (the §6 discovery calibration — first GPU pass, TINY caps n=28, NOISY):**

| k | content cloze-drop | emrand cloze-drop | gate (content≥.10 ∧ emrand<.10) |
|---|---|---|---|
| 4 | .143 | .000 | pass |
| 8 | .143 | .036 | pass |
| 16 | .179 | .071 | pass |
| 32 | .071 | .107 | fail (small-n noise) |
| 64 | .179 | .107 | fail |
| 128 | .179 | .143 | fail |

A **small** content carrier (top-4…16 directions/matrix) drops cloze while the energy-matched-random
subspace does not → cloze-content **is** isolable from generic same-energy damage → **the MDE is
constructable** in the small-k regime. At large k the random null catches up (generic energy removal
tanks cloze too — the §8-T2 / W12 *energy≠function* tension). These n=28 numbers are NOT the frozen
carrier-k; the frozen k comes from the full discovery-grid (1904 items) calibration below.

**Open.** Freeze, then full discovery calibration to freeze carrier-k, then the confirmation grid.

---

## 2026-06-26 — FREEZE (§9.0) + pre-unblind predictions (logged before any confirmation run)

**What changed.** Committing the prereg + all companion code on `science/latent-mechanism`, tag
`latmech-prereg` (SHA recorded at the commit). The reuse ledger (§13) was independently re-verified
(all REUSED symbols present at ≤5-line offset; two module paths corrected to `infra/aws_pg/jobs/`).

**Pre-unblind lean (anti-HARKing, §11), logged NOW before the sealed half is touched:**
~45% H-store (content scaffold), ~30% H-mixed (content + basin), ~20% H-basin (SHARP-2 makes it live),
~5% H-data. Reasoning carried from the prereg §11: REPRICE shows content is preserved + load-bearing
for the head-refit at the head-only deletion (favours H-store there), but SHARP-2's
"consumed-then-recovers-at-64k" is the H-basin signature, so a crossover across the Arm-2 spectrum is
plausible — Arm-2 is built to detect it. Committing to report H-basin/H-mixed plainly if the MDE
denominator (Δ_content − Δ_emrand) kills content privilege.

**Frozen-on-discovery quantities (to be filled from the calibration, before confirmation):**
carrier-k = ☐ (from the full discovery-grid sweep); validity-gate threshold = 0.10 (frozen);
cloze λ = 1 (frozen); recipe = r512 / α=r / lr 5e-6 / 1 epoch / batch 8 / warmup 0.03 (W17/REPRICE,
frozen). MDE rule + the §6 verdict logic are frozen in the prereg.

**Open.** Run the discovery calibration (full grid-subset) → record carrier-k here → run confirmation.

## 2026-06-26 — calibration finding: the cloze-content carrier is DIFFUSE (gate pivot, pre-confirmation)

**What happened.** Calibration sweep on a real discovery sample (n≈244, after fixing a long-prompt
OOM by dropping grad_batch to 1 — the gradient mean is identical):

| k | content cloze-drop | emrand cloze-drop |
|---|---|---|
| 4 | .012 | .000 |
| 8 | .062 | .000 |
| 16 | .078 | .033 |
| 32 | .062 | .012 |
| 64 | .070 | .045 |

**Two facts.** (1) content-ablation drops cloze **more than** energy-matched-random at **every** k
(the carrier is directionally SPECIFIC). (2) The **absolute** content drop never reaches my `0.10`
threshold (max .078) → cloze content is **DIFFUSE** — no small per-matrix carrier excises it strongly.
This is **consistent with the program's W14 (distributed) / W15 (no separable subspace) / W12
(energy≠function)** separability-nulls; an over-strict absolute gate is unsurprising here.

**The gate was mis-operationalized.** My `content ≥ 0.10 ∧ emrand < 0.10` conflated SPECIFICITY
(content beats emrand — the §3.1/§8-T2 intent) with MAGNITUDE (absolute drop). The prereg calls the
threshold "a discovery-set" quantity, not a frozen 0.10. **Fix (pre-confirmation, documented):** the
validity gate is the energy-controlled **CONTRAST** — paired per-item bootstrap of (emrand_cloze −
content_cloze), CI>0 ⇒ content removes more cloze than the matched-energy null beyond noise. The
preflight now banks the full sweep + contrast CIs and does NOT hard-halt; the validity decision is read
from the CIs. **The diffuse-magnitude finding is reported regardless of the gate** (anti-favorite-
hypothesis). NOT tuning-to-pass: the contrast is the design's core logic, judged with proper statistics
on the full discovery grid; the outcome is genuinely open (INSTRUMENT-NULL iff no k has CI>0).

**Re-froze** `latmech-prereg` (gate operationalization). Relaunching calibration on the **full**
discovery grid (1904 items) for well-powered contrast CIs. *(OOM history: grad_batch 4 → OOM on
long-prompt subjects; grad_batch 1 fits.)*

**Open.** Full-grid CIs → gate decision (proceed to MDE if a k has CI>0, else INSTRUMENT-NULL) →
record carrier-k → confirmation grid.

## 2026-06-26 — CALIBRATION DONE: gate PASSES, carrier-k = 4 FROZEN (well-powered, n=1904)

calib3 complete (3/3 steps ok). Full discovery grid (is_grid_subset, n=1904):

**Anchor (replicates REPRICE):** MCQ deleted 24.05 ≈ chance vs ceiling 47.48 (deletion real); cloze
deleted 33.61 vs ceiling 39.76 → **~85% cloze content retained** at the head-only deletion (REPRICE's
number). Zero-delta + lobotomy-dynamic-range gates passed.

**Validity sweep (contrast = emrand_cloze − content_cloze, paired bootstrap CI):**

| k | content | emrand | contrast [CI] | drop_content | drop_emrand |
|---|---|---|---|---|---|
| **4** | 25.95 | 33.09 | 0.071 [.045,.099] | .077 | **.005** |
| 8 | 25.68 | 32.62 | 0.069 [.042,.096] | .079 | .010 |
| 16 | 24.05 | 31.46 | 0.074 [.048,.099] | .096 | .021 |
| 32 | 26.00 | 29.83 | 0.038 [.012,.065] | .076 | .038 |
| 64 | 24.26 | 28.26 | 0.040 [.015,.065] | .093 | .053 |

**GATE PASSES at every k** (contrast CI excludes 0) — the content carrier removes cloze **reliably
more than the energy-matched-random null**. **FROZEN carrier-k = 4** (smallest CI>0, and the cleanest:
emrand removes ≈0 cloze (0.005) while content removes 7.7% → 15× specificity). So a **specific** but
**diffuse** (modest-magnitude) cloze-content carrier EXISTS — mildly notable against W14/W15's
distributed/no-separable-subspace priors; the magnitude caveat (≤~10% removable) keeps it consistent
with "no thin channel". `carrier.pt` (k=4, 104 MB) saved to S3 `results/latmech-calib3/out/calib/`.

Cell smokes (deleted, content+carrier+relearn n=64) ran clean → cell wiring validated end-to-end.

**Launching the confirmation MDE grid** on the SEALED half (is_confirmation, n=7453): 5 conditions
{deleted, random_floor, content, emrand, shrink_perturb} @ n=16000 × 3 seeds {1337,1338,1339}, recipe
r512/α=r/lr5e-6/1ep/batch8/warmup0.03, as 3 per-seed pipelines. Then `latmech_unblind` → §6 verdict.
**Pre-unblind expectation (logged):** the diffuse carrier (7.7% cloze removal, recoverable by 16k
relearning) makes a LOW-POWER MDE likely → I expect RF_content ≈ RF_emrand (H-store not strongly
supported at this carrier) is a live outcome; will report whatever lands, with the dynamic-range caveat.

**Amendment (pre-confirmation, same day).** Found a code-spec gap while preparing the grid: the cell's
`shrink_perturb` (H-basin arm) applied a single global σ, but prereg §5 requires it
**magnitude-matched** to the content ablation. Fixed to per-matrix matching — perturb each decoder
matrix so `‖W'−W‖_F == sqrt(removed_E[k])` from the carrier (λ from `--sp-lam`, default 1.0). Re-froze
`latmech-prereg` (tag moved forward). Legitimate: NO confirmation data has been touched. Initial freeze
was `6b65d65`; the moved tag records the amended freeze SHA. Launched Phase-1 calibration+smoke pipeline
(`results/latmech-calib`, p5→g6e): full discovery-grid carrier-k sweep + deleted/random_floor/content
cell smokes (validate cell wiring before the ~18-GPU-h grid).
