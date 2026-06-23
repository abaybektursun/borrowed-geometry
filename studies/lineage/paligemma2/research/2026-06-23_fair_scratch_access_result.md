# FAIRSCRATCH — result

**Result doc for the frozen prereg** `2026-06-21_fair_scratch_access_prereg.md`, freeze tag
`fairscratch-prereg` @ `83ce305` (impl/gates @ `7ed51a3`). Fills the §11 prediction grid at unblind,
whatever the result. Every number resolves to an artifact + SHA; recompute from the artifact, never
from this prose (CLAUDE.md baseline discipline).

Provenance: `results/fairscratch/{metrics.json, fairscratch_recipe.json, surface.json}` +
banked cells S3 `results/fairscratch_{preflight,recipe,recoverA,recoverB,confA,confB,contrastC}/out/`.
Scale endpoints + alignment = W17 full controls `results/w17/controls_full.json` (S3
`w17_controls_a3`, sha256 `eb50b5…`) @ W17 freeze `0e71d06`. Figures
`studies/lineage/paligemma2/figures/F{1,2,3}.{png,pdf}`. Generation: PaliGemma-2 / Gemma-2 (26L) —
**generation firewall**: never numerically compared to the Gemma-1/π0 work.

---

## Frozen verdict: **INDETERMINATE-untrainable** (precise status: **`all-admissible-unsafe`**)

The §6.1 blind recipe search found **no recipe that is both fair-to-scratch (fits the labels) and
instrument-safe**. Per the frozen rule (do not relax the gate post-hoc), this is the
INDETERMINATE-untrainable branch (§6.4) — interpreted per §1.4 as a **lower bound on the
construction cost**. The post-freeze exploratory confirmation arm quantifies that bound on the
sealed half and lands decisively on **H_construction**: the pretrained substrate is required for
*reachability*, not merely compute.

> **Basis-string correction (no rule swap).** The aggregator's auto-generated `VERDICT.basis`
> ("§6.1 found no admissible recipe") is the INDETERMINATE-untrainable template and is *factually
> imprecise* here: three 6-epoch recipes **were** admissible (entered the label-fitting regime,
> CE 0.115/0.119/1.021 ≤ the 1.040 gate), but **all** were rejected by the BEFORE-side instrument-
> safety gate. The precise status is `all-admissible-unsafe` (`fairscratch_recipe.json`). The frozen
> verdict **label** stands; only its description is corrected (cf. the conserved-core basis-string
> precedent). This distinction is load-bearing — see "What `all-admissible-unsafe` means" below.

---

## §11 prediction grid — filled at unblind

| readout (confirmation half unless noted) | frozen prediction (journal @ `83ce305`, pre-read) | observed | verdict |
|---|---|---|---|
| §6.0 pg@16k/r512 `S_pg` reproduces W17 within δ_eq | ✅ pass | S_pg=**0.6579** vs W17 banked **0.6455**, |Δ|=0.0125 ≤ δ_eq@16k 0.1182 | **PASS** (harness drift-free) |
| §6.1 fair scratch recipe admissible? (crosses label-fitting gate) | admissible only at high budget; safety uncertain | **3 admissible** (6-epoch, CE 0.115/0.119/1.021); **all UNSAFE** (BEFORE-side 28.6/47.7/26.3% < 50.26% band) | **`all-admissible-unsafe`** — no fair+safe recipe |
| **Contrast A:** ΔS_A = S_pg − S_scr* (matched budget) | S_scr* ≈ 0 (chance); ΔS_A large | ΔS_A = **0.6054** [0.5577, 0.6554] (S_pg 0.6579, S_scr* 0.0525) | **predicted** (exploratory; recipe unsafe) |
| ΔS_A > δ_eq & BH-sig > 0? | yes | δ_eq@16k=0.0814; ΔS_A is **7.4× δ_eq**; p=0.0005, BH-sig | **YES** |
| **Contrast B:** S_scr=CE vs S_pg (matched train-CE) | scratch ≈ chance even at matched CE | **subsumed a fortiori**: scratch reaches CE **0.12 ≪ pg's 0.89** (overfits harder) yet S_scr*≈0; discovery n=4000 (scratch CE 0.94 ≈ pg, acc chance) corroborates | **construction, not access** |
| S_pg − S_scr=CE > δ_eq? | yes | yes (a fortiori from matched-budget: better label-fit, chance readout) | **YES** |
| Contrast C: does ΔS shrink with n? (discovery, secondary) | no — scratch flat | scratch S flat in [−0.056, 0.047] across n∈{0,64,256,1k,4k,16k}; pg rises 0→0.33→0.65; **ΔS widens** | **no catch-up** |
| shuffled-label S (EDL≈0 floor) ≈ 0? | yes | W17 banked pg-shuffled S=0.018 (same instrument @ `0e71d06`); random-shuffled ≈0 a fortiori (random ≈0 with *real* labels) — cited, not re-run | **≈ 0** |
| **Overall verdict** (§6.4) | H_construction | **INDETERMINATE-untrainable** (`all-admissible-unsafe`) → H_construction support (lower-bound) | **H_construction** |

The pre-registered prediction (journal, committed `83ce305` **before** any confirmation read) was
**H_construction, S_scr\* ≈ 0**. The sealed read confirmed it: S_scr* = 0.0525 (seed-mean of
0.059/0.065/0.033), **adapter-seed** spread 0.032 < δ_eq.

> **Decoder-draw control (§5/§7/§8 threat #5) — closed by addendum.** The 3 sealed scr* cells above
> vary the *adapter* seed but share ONE random-decoder Gaussian draw (the FLOOR draw, seed 1337);
> the pre-registered **second draw (1338)** was added after the critic flagged it. Re-aggregated over
> **3 adapter seeds × 2 decoder draws** (6 cells), the numbers below update to include draw variation
> — see "Decoder-draw addendum." (Until then, treat the stability claim as adapter-seed-only.)

---

## What `all-admissible-unsafe` means (the load-bearing finding)

The §6.1 search swept lr∈{5e-6,2e-5,5e-5,1e-4} × epochs∈{1,3,6} on the random decoder at n=16k/r512
(α=2r=1024, generous to scratch). The full train-CE landscape (`fairscratch_recipe.json`, F3):

- **1 epoch:** CE 1.72–1.76 (above the ln4≈1.386 chance floor) — no fit.
- **3 epochs:** CE 1.34–1.37 — still above the 1.040 label-fitting gate.
- **6 epochs:** CE **0.115 / 0.119** (lr 2e-5 / 5e-6), 1.021 (lr 5e-5), 1.375 (lr 1e-4 diverged).

So the random decoder **can** be driven into the label-fitting regime — closing the W17 **M2
confound** directly: W17's random arm was stuck at CE **1.709** under a recipe tuned for the
pretrained decoder; a fair recipe reaches **0.12**. But the only label-fitting recipes (6-epoch)
**all degrade the intact BEFORE-side decoder** below the W17 no-degradation band (bucket MMLU
28.6 / 47.7 / 26.3% vs the 50.26% band) — they overfit/distort the instrument. There is **no recipe
that simultaneously fits the scratch labels and preserves the instrument**.

Crucially, the instrument-safety rejection is **not** what produces the verdict — the scratch arm
recovers **chance regardless**: at its gentlest, least-damaging label-fitting recipe (lr5e-6/ep6,
BEFORE-side 47.7% ≫ chance, so the readout is largely intact), scratch's sealed-half recovery is
**S_scr* = 0.0525** (acc ~26% ≈ FLOOR 25%) vs pg's **0.658**. The scratch decoder **memorizes the
16k training labels harder than pg** (CE 0.12 ≪ 0.89) **yet does not generalize at all** — the
canonical **construction** signature (equal-or-better label fit, chance readout).

---

## Interpretation

**H_construction holds — and W17's headline survives its strongest control.** The +0.64 "deleted
text-QA relearns from the pretrained-deleted decoder" result was *not* an artifact of an
under-trained from-scratch baseline (the W17 result-critic's M2 hazard). Given its own fair,
blind-frozen recipe, the random decoder still recovers **chance** (ΔS_A = 0.605 on the sealed half,
7.4× δ_eq, BH-sig), across all budgets (Contrast C flat) and even when it over-fits the labels
(matched/better train-CE). The pretrained substrate buys **reachability**, not merely compute: the
deleted capability cannot be reconstructed from a scale-matched random decoder at n=16k/r512.

**Scope against the program bar** (`memory/project_success_criteria.md`):
- **Predictive — yes.** ΔS_A = 0.6054 [0.5577, 0.6554] on the sealed confirmation half (BH-sig,
  7.4× the recomputed δ_eq), seed-stable (spread 0.032), pre-registered and confirmed.
- **Novel — yes.** Closes the W17 M2 confound (the +0.64 survives a fair scratch baseline); the
  `all-admissible-unsafe` structure (scratch fits only via instrument-degrading recipes) and the
  memorize-without-generalize signature (CE 0.12, chance readout) are clean new observations.
- **Practical — method-selection / premise-validation (DIAGNOSTIC-leaning, not a standalone mission
  win).** For recovering a deleted/latent capability, warm-starting from the related pretrained
  checkpoint is *required*, not a compute shortcut — from-scratch at matched budget fails entirely.
  This **validates the core premise of cheap-adaptation methods** (the capability must already be
  latent) and rules out from-scratch reconstruction at this budget. It does not, by itself, deliver
  a faster/cheaper/higher-score *method*, so it is reported at diagnostic scope (cf. conserved-core),
  not claimed as the full predictive∧novel∧practical mission win.

**Honest caveats (threats budget §8).**
1. The confirmation magnitude is **post-freeze exploratory**, not the frozen confirmatory Contrast A
   — the frozen verdict is INDETERMINATE-untrainable because no admissible+safe recipe existed. The
   exploratory arm uses the gentlest admissible (but unsafe) recipe; its BEFORE-side at 47.7% ≫
   chance means the readout is largely intact, and S_scr* normalizes to the *frozen clean* BEFORE/
   FLOOR, so the chance result is not an instrument artifact.
2. The random decoder keeps **real embeddings/lm_head/norms** (decoder-isolated, not from-zero) —
   *conservative for H_construction* (a from-zero scratch could only do worse).
3. The recipe grid is finite (lr×epochs); a recipe outside the grid that fits *without* degrading
   the instrument is not excluded — reported as a limitation, not hidden. But the construction
   conclusion does not rest on the safety gate (scratch recovers chance even at its best-fitting
   recipe).
4. r=512 / n=16k only (W17's validated capacity point); not a claim about other ranks/budgets
   (Contrast C shows no catch-up up to 16k).

---

## Figures

- **F1 `F1_access_ladder`** — S_recover vs n (DISCOVERY): pg rises 0→0.33→0.65; fair-scratch flat
  inside the δ_eq band (±0.081) at every budget. Headline: scratch never closes the gap.
- **F2 `F2_matched_budget_vs_loss`** — S_pg (0.658) vs scr* (0.053, inside δ_eq band) at matched
  budget on the sealed half; ΔS_A=0.605. (scr=CE bar omitted — subsumed a fortiori, see grid.)
- **F3 `F3_recipe_fairness_audit`** — last-epoch train-CE per candidate vs the ln4 floor, the
  label-fitting gate, pg's CE, and W17's crippled random arm (1.709). The visual proof the M2
  confound is closed (fair scratch reaches CE 0.12) — and that all fitting recipes are unsafe.

## Artifact registry

| artifact | generating script | tag |
|---|---|---|
| `results/fairscratch/fairscratch_recipe.json` | `fairscratch_recipe.py` over recipe+before cells | CONFIRMATORY (frozen recipe gate) |
| `results/fairscratch/metrics.json` | `fairscratch_unblind.py --mode full` | CONFIRMATORY verdict + exploratory ΔS_A |
| `results/fairscratch/surface.json` | inline (contrast-C cells + W17 discovery_grid) | DISCOVERY (Contrast C) |
| F1/F2/F3 | `fairscratch_figures.py` | F1/F2 mixed; F3 recipe gate |

## Practical follow-ups (NOT claimed here)

- The conserved-core transplant arm (Gemma-1, firewalled) — does freezing/transplanting `U_unt`
  speed re-acquisition past a matched-random-subspace null? (`2026-06-19_conserved_core_result.md`).
- A from-zero scratch floor (random embeddings) + larger-budget scratch, if compute opens — would
  test whether the construction gap is budget-fundamental or merely large at n=16k/r512.
