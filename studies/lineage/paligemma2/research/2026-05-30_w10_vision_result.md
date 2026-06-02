# RESULT — W10 / Vision-tower mechanism: what does "translation" mean?

**Verdict (one line): a controlled NULL on the *mechanism* of vision reuse, positive only on
*preservation*.** PaliGemma2 vision-language fine-tuning installs **no detectable new sparse
visual feature directions** beyond the SigLIP-base span, and the projector produces **no
measurable increase** in vision↔LM-text alignment. H_vision-repurposed and H_bridge-installs are
**rejected**; H_already-readable is **unresolved**; the *why-is-vision-reusable* mechanism is **not
identified**. Enrichment only — NO confirmatory weight (parent §2.5); cannot overturn/anchor A1/A2.

- **Status:** §9.5–9.7 deliverable for W10, written **after** the adversarial critic
  ([`2026-05-30_w10_critic_synthesis.md`](2026-05-30_w10_critic_synthesis.md)) adjudicated the
  numbers. The critic forced every framing correction below; the strong narrative was withdrawn.
- **Provenance (frozen):** prereg `2026-05-30_w10_vision_mechanism_prereg.md` (τ-amended,
  vla-plan `682e754`); freeze-of-record tag **`w10-vision-prereg` @ `e57447d`** (UTC
  2026-05-30T22:41Z). Preflight PASSED on AWS (SigLIP-init match; vision ΔW recompute == S3 ref
  0.041838 bit-exact; split). All numbers below are read from the on-disk artifacts, not prose:
  - controls: [`2026-05-30_w10_controls.json`](2026-05-30_w10_controls.json) (`s3://pg-lineage-769063704696/results/w10_controls/`)
  - ρ_novel^vis: [`2026-05-30_w10_unblind_metrics.json`](2026-05-30_w10_unblind_metrics.json) (`results/w10_unblind/`)
  - Λ + τ: [`2026-05-30_w10_locus_metrics.json`](2026-05-30_w10_locus_metrics.json) (`results/w10_locus/`)
- **Compute:** AWS `pg` launcher. Preflight + controls on p4d.24xlarge (only GPU with capacity at
  launch — cheap G/p5 dry; "don't-wait, launch-on-available"); unblind + locus on g5.2xlarge.
- **Instrument trinity PASSED** (control data only): positive_recovered_subspace **0.997** (gate
  ≥0.8), N4 frac_above_floor **0.0037** (gate ≤0.15), SAE fvu 0.09–0.11 / 0 dead. So the
  ρ_novel^vis **null is trustworthy as a null.**

---

## 1. What was measured

Three readouts on the RefCOCO+TextVQA probe (768 unique images / 196,608 patches for ρ_novel^vis;
3,000 box↔phrase pairs for Λ/τ), all with the discovery↔confirmation firewall via the tested
`enforce_split`. The prereg's **headline τ via vision-only USAE was withdrawn pre-freeze** as a
category error (USAE "text-aware" = OCR-shape vision concepts, not cross-modal LM alignment); τ was
rebuilt as a DINOv2-anchored post-hoc text probe and **demoted to enrichment**, with **Λ the sole
decisive cut**.

## 2. Results (significance/power caveats baked in — no naive labels)

- **ρ_novel^vis (saev; H_vision-repurposed test).** x16 seed-mean **0.000109** (CI .000054–.000163),
  x32 **0.000072** (CI .000027–.000136); 1–5 cross-check survivors / 256 candidates; width- and
  seed-stable. → **essentially zero at the N3 floor.** **Licenses only "PG installs no new
  *sparse-codeable* vision directions."** Caveats (critic): FVU 0.18–0.22 (2–4× W9) leaves 18–22%
  of Δa_vis — any **dense** spectral re-weighting — unobserved; **no R_KL behavioural bound**; N3
  floor (0.39) ~half W9's; survivors 1–5 are **indistinguishable from the BH-FDR null ceiling
  (~0–5)**. NOT "vision tower unchanged."

- **Λ locus (HEADLINE cut) — INCONCLUSIVE / UNDERPOWERED.** pre-projector lift **0.0653** (CI
  .0564–.0748), post **0.0708** (CI .0613–.0806); jump **0.0055** sits inside **heavily
  overlapping CIs** with no permutation test → **no detectable projector jump**. The job's
  `jump>0 → "bridge-installs"` label is a **coding artifact and is repudiated.** Both lifts are
  weak (matched cosine ~0.28); the bag-of-tokens `embed_tokens` anchor is misspecified for the
  in-context geometry the projector targets, **flooring the measurement** — Λ **cannot adjudicate**
  H_already-readable vs H_bridge-installs here.

- **τ (enrichment, NOT headline) — CONFOUNDED, supports neither sense.** SigLIP−DINOv2 differential
  **−0.0379** (DINOv2 lift 0.096 > SigLIP 0.058). Three confounds **all deflate SigLIP**:
  ambient-dim SNR dilution (1152 vs 768 ≈ 0.04 by geometry alone), divergent image processors
  (C1), and DINOv2 being a **non-neutral** floor (Platonic over-alignment). → τ<0 is consistent
  with "SigLIP at least as text-aligned as DINOv2"; it is **NOT** evidence about SigLIP's born-in
  linguistic structure in **either** direction. Reported as a caveated differential only.

## 3. Pre-registered grid (§11), filled

| signal | observed | favors |
|---|---|---|
| ρ_novel^vis vs N3 floor | ≈0 (0.0001), width+seed-stable | **H_vision-repurposed REJECTED** |
| Λ pre-projector alignment | 0.065, weak (cos 0.28) | does not support "high pre" |
| Λ jump at projector | 0.0055, overlapping CIs, no null test | **H_bridge-installs REJECTED** |
| τ SigLIP vs DINOv2 floor | −0.0379, confounded | **inconclusive** (premise of H_already-readable not supported, but confounded) |
| mechanism | — | **H_null** — vision preserved (sparse sense); reuse mechanism **not identified** |

## 4. What this DOES and DOES NOT license

**Licensed:** the vision tower's feature set is **structurally preserved in the sparse-novelty
sense** — fine-tuning does not overwrite SigLIP's features with new sparse directions (coherent
with W1 ΔW 0.042, A1 S̄_A 0.93, W9 LM emergent=0). This is the lineage story's **fourth independent
"re-weighting not augmentation"** data point, now on the vision side.

**NOT licensed:** "vision tower unchanged" (dense change untested); "SigLIP born half-linguistic"
(τ confounded); "the projector bridges vision↔language" (Λ jump non-significant);
"H_already-readable confirmed"; and — the mission target — **"we understand *why* vision is ~93%
reusable."** Preservation is necessary but **not sufficient** for reuse; the mechanism is a
ruled-out-hypotheses result, not a positive identification.

## 5. Deferred (logged, not silently dropped)

A genuinely cross-modal, properly-powered Λ/τ would need: (a) a **contextual** text anchor (LM
mid-layer phrase rep, not `embed_tokens`); (b) a **PCA-to-common-dimension** Procrustes to remove
the SNR-dilution confound; (c) the **N3 random-init encoder** as the τ floor instead of DINOv2; (d)
a paired permutation test on the Λ jump. The κ (VISTA coherence) leg and the §10.2 figure suite
were not run (descriptive / low-stakes given a null headline). These are the natural W10-v2 if the
vision mechanism is pursued; VL-SAE (2510.21323) is the cleaner τ instrument.

## 6. Fold into W7

W7 gains: **vision-side preservation confirmed (sparse sense)** — the lineage map's
"re-weighting, not augmentation" now holds on BOTH towers (LM via W4/W9; vision via W10
ρ_novel^vis). But W7 must record that the **vision "translation" mechanism remains unidentified**:
W10 rules out new-feature-installation and projector-installed-alignment at the measured
resolution, and leaves the *why-reusable* question open (the F6 locus sharpening the prereg hoped
for did not materialise — Λ was underpowered). Reported DISCOVERY/NULL, no confirmatory weight.
