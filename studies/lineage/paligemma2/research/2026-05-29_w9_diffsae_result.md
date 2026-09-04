# W9 Diff-SAE — RESULT (§9.6 report-to-human)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**Prereg.** [`2026-05-28_w9_diffsae_prereg.md`](2026-05-28_w9_diffsae_prereg.md) (`prereg-v10`).
**Freeze of record.** `w9-diffsae-prereg` @ `3d682da` (UTC 2026-05-29T10:19:15Z), branch
`infra/aws-pg` of `ntm-frozen-gemma`. Reproduced crosscoder FVU@L20=0.0645 vs Modal reference
0.0644 (|Δ|=6.8e-5) at §9.1 preflight.
**Critic.** [`2026-05-29_w9_critic_synthesis.md`](2026-05-29_w9_critic_synthesis.md) (raw: [`critic.json`](2026-05-29_w9_critic.json)).
**Compute.** AWS `pg` launcher → ephemeral g6e.8xlarge (1×L40S 48GB), self-terminating,
results versioned in `s3://pg-lineage-769063704696/`. The `pg-lineage` Modal `pg-results`
volume's W4 reference was pulled to `reference/w4_crosscoder/` at session start.
**Scope.** W9 carries **NO confirmatory weight** (prereg §2 hierarchy) — it can only
enrich/qualify the W7 mechanism synthesis. The verdict here is reported under that ceiling.

---

## TL;DR

- **Cross-instrument confirmation of W4 re-weighting (H_reweight): QUALIFIED YES — enrichment only.**
  An independent BatchTopK SAE trained directly on Δa = a(PG2-LM) − a(base gemma-2-2b) agrees
  with the crosscoder that the change essentially lies within the span of pre-existing features.
- **Out-of-sample ρ_novel ≈ 0 at all three layers** (sealed confirmation half, n=3 seeds × 2
  widths). L20: exactly **0** every cell (CI [0, 0]). L5/L12: a tiny image-token-only survivor
  tail at the wide dictionary (ρ ≈ 2e-4 at x32, four orders below the N3 floor ~0.73) — and the
  **text-stratified cross-check is exactly 0 at every layer/width/seed**. So on the
  behaviourally-relevant text-token population the novel fraction is zero everywhere; the small
  image-token tail is exactly what the amplification-upper-bound (C4) + image-domination (C5)
  caveats predict, and ρ stays four orders below the floor.
- **Crosscoder is NOT residual-blind** (the prereg's R_KL crux): at L20, cc_recon R_KL =
  **0.973 [0.970, 0.976]** vs cc_error = **0.033 [0.030, 0.038]** — a 29× separation. cc_recon
  + cc_error ≈ 1.006 (a clean behavioural partition). The W4 emergent_frac=0 finding STANDS as
  KL-faithful (behaviorally faithful on the KL divergence axis, not capability-faithful: R_KL
  matches the output distribution, not downstream task capability), not an instrument artifact.
- **Diff-SAE earns the faithful branch at x32, the "with faithfulness caveat" branch at x16.**
  diffsae_x32 R_KL = 0.975 [0.972, 0.978] (matches cc_recon); diffsae_x16 = 0.965 [0.961, 0.969]
  (~0.8pp below cc_recon — non-overlapping CIs, real but tiny faithfulness gap).
- **Limits worth your eye.** The probe is 96.4% image tokens (only 1872 text tokens in the
  sealed half at L20); R_KL is text-only on-distribution; both instruments are sparse k=100, so
  shared blindness to a dense, behaviourally-flat novel change is bounded only by R_KL itself.
  Full caveats: [critic synthesis](2026-05-29_w9_critic_synthesis.md).

---

## 1. Question + Method (terse recap)

Same paired before/after harvest as the W4 Delta-Crosscoder (so the two instruments are
directly comparable): **AFTER** = PG2-3b-pt LM residual at layer L; **BEFORE** = a second PG2
with the 26 decoder layers + final norm reset to base gemma-2-2b (vision tower + projector +
extended-vocab embeddings KEPT, leak-gated). Same multimodal forward; only the decoder weights
differ. N=203,952 paired tokens at each of L5/L12/L20 from a fixed RefCOCO-testA + TextVQA
probe (the W4 MM_PROBES, 384 images each), bf16/sdpa, image_fraction 0.964.

Δa = a_after − a_before. Train a **BatchTopK SAE** (Bussmann 2412.06410, jkminder/dictionary_learning,
**k=100**, **steps=4000**, lr 1e-4, **dict expansions 16× and 32×** of d=2304, seeds {0,1,2})
**directly on Δa**. b_dec = geometric_median centers; no activation_mean/std (the standard
recipe — passing them mismatched b_dec scale vs normalized encoder and starved the SAE; see
commit `ad061a3`).

**Two pre-registered readouts** (prereg §6):

- **ρ_novel.** Fraction of Diff-SAE decoder directions whose out-of-span energy (1 − ‖U^T d‖²,
  U = top-PCA of BEFORE acts, var_threshold 0.95, max_r 512) exceeds the frozen N3 random-delta
  95th-percentile floor AND survives the §2.2 direct-activation cross-check (random-unit-dir
  null, BH-FDR q=0.05, capped at 256 candidates per cell). Sealed-half: candidates ranked on
  the discovery half, cross-check on the **confirmation half** only.
- **R_KL.** Patch the reconstruction back through the after-model at L (residual write hook at
  kept positions); KL(P_true ‖ P_patched) over kept text positions; R_KL = 1 − recovered/baseline,
  with **paired text-position bootstrap CI** (1000 boots). Variants: diffsae_x16, diffsae_x32,
  crosscoder_recon, crosscoder_error (=a_before+(a_after−recon_after)). Baseline = patch a_before;
  ceiling = patch a_after (=0 expected → hook identity check). 200 probe examples.

Pre-registered §6 rule: if cc_recon ≫ cc_error → crosscoder behaviourally faithful, emergent=0
stands; else → re-weighting WITH faithfulness caveat.

**Controls** (run BEFORE unblinding, control data only). N3 floor per width measured from a
random-decoder PG2 (Δa_random); N4 shuffle collapse and a planted positive-direction recovery
gate the instrument. All three layers passed: N3 FVU 0.04–0.06, dead-latent 0.0, positive
recovery max|cos| 0.887–0.996 (≥0.8 gate), N4 collapse 0.050–0.131 (≤0.15 gate). Frozen
**N3 out-of-span 95th-pct floors**: L5 {0.728, 0.733}, L12 {0.748, 0.748}, L20 {0.757, 0.758}
(x16, x32).

## 2. v1 (in-sample) — the original run + what the critic found

v1 trained the Diff-SAE + ran the §2.2 cross-check on the FULL Δa harvest. Results (`s3://…/results/w9_unblind/`):

| layer | ρ_novel x16 / x32 (mean over seeds) | R_KL diffsae / cc_recon / **cc_error** |
|---|---|---|
| L5 | 2e-5 / 1.6e-4 | 0.946 / 0.986 / **0.016** |
| L12 | 1.5e-4 / 2.6e-4 | 0.936 / 0.973 / **0.013** |
| L20 | 1.8e-5 / 0.0 | 0.967 / 0.973 / **0.033** |

A handful of FDR survivors at x32 (9–28 per seed at L12, 9–15 at L5). Direction supports
H_reweight, but the four-lens adversarial critic returned two MUST-FIX items:

1. **CRITICAL (in-sample circularity).** The pre-registered discovery↔confirmation split was
   **harvested but never used** (`held` tensor captured then discarded in both `w9_unblind.py`
   and `w9_controls.py`). The SAE trained on, and the cross-check ran against, the same Δa
   rows. v1 ρ_novel was an in-sample claim.
2. **MAJOR (no CIs on the two crux numbers).** Single point estimates only. Prereg §7
   discipline ("every reported number gets a CI") violated.

Plus disclose-and-proceed: ρ_novel is an **upper bound** (re-weighting that amplifies a
pre-existing low-variance axis double-passes both gates — synthetic test, 10/10 amplified-only
axes flagged "novel"; the bias inflates n_novel → H_reweight conclusion is **conservative**);
the **probe is 96.4% image tokens** while R_KL is text-only (population mismatch); the
random-Gaussian N3 floor was high enough that the cross-check is the binding gate; the 256
candidate cap saturates at L12×32 in v1 (28/256, 12/256, 17/256).

## 3. v2 corrections (sealed-half, CIs, text stratum) — what changed

Commit `e515553`. Original freeze (`3d682da`) stays as record; this is the prereg-faithful
correction (the held-split is what §4 prescribed):

- **Sealed-half firewall (closes C1).** Diff-SAE training + before-PCA fit run on
  `held==False` (~75% discovery half); §2.2 cross-check on `held==True` (~25% confirmation
  half) ONLY. ρ_novel is therefore out-of-sample. Numbers per layer: see §4.
- **Text stratum (addresses C5).** Cross-check additionally reported on `held==True & ~is_img`
  (text-only confirmation tokens — the behaviourally-relevant population).
- **R_KL bootstrap CI (closes C7-R_KL).** `_rkl_pass` returns per-text-position KL per
  variant; `r_kl_bootstrap_ci` resamples positions jointly (paired baseline/recovered) ×1000.
- **Diff-SAE R_KL at both widths (closes C2/C6 scope-of-faithfulness).** The crux is now
  measured for the W9 instrument at x16 AND x32.
- **ρ_novel across-seed bootstrap CI (closes C7-ρ).**

## 4. Results (v2 — sealed half is primary)

### L20 ✓ (run `i-0b9e4e4513a96a2f1`, `s3://…/results/w9_unblind_v2/L20/`)

Disc / Conf / Conf-text token counts: **149,600 / 54,352 / 1,872**.

| cell | ρ_novel (conf) | cc_conf survive | cc_text survive | FVU |
|---|---|---|---|---|
| x16 s0 | 0.0 | 0/20 | 0/20 | 0.093 |
| x16 s1 | 0.0 | 0/11 | 0/11 | 0.092 |
| x16 s2 | 0.0 | 0/12 | 0/12 | 0.092 |
| x32 s0 | 0.0 | 0/179 | 0/179 | 0.045 |
| x32 s1 | 0.0 | 0/164 | 0/164 | 0.045 |
| x32 s2 | 0.0 | 0/179 | 0/179 | 0.045 |
| **across-seed bootstrap CI** | x16: **[0.0, 0.0]** · x32: **[0.0, 0.0]** | | | |

R_KL (n_text_pos = 1347, baseline_gap = 4.294 nats, ceiling = 0.000):

| variant | point | bootstrap CI |
|---|---|---|
| crosscoder_recon | **0.973** | [0.970, 0.976] |
| crosscoder_error | **0.033** | [0.030, 0.038] |
| diffsae_x16 | **0.965** | [0.961, 0.969] |
| diffsae_x32 | **0.975** | [0.972, 0.978] |

**Reading.** Out-of-sample ρ_novel is exactly 0 at L20 — the few v1 in-sample survivors don't
replicate on the sealed half. cc_recon ≫ cc_error (29× separation, non-overlapping CIs) → at
L20 the **crosscoder is KL-faithful (behaviorally faithful on the KL divergence axis, not capability-faithful: R_KL matches the output distribution, not downstream task capability)**, emergent=0 stands. The **Diff-SAE x32 R_KL
matches cc_recon** at L20 (the CI [0.972, 0.978] overlaps cc_recon CI [0.970, 0.976]); **x16 sits
~0.8pp below** with non-overlapping CIs (a real but tiny faithfulness gap at the narrower width).

### L5, L12 ✓ (run `i-0766729679ef489d8`, `s3://…/results/w9_unblind_v2/L5_12/`)

Disc / Conf / Conf-text counts for both: **149,600 / 54,352 / 1,872**.

**ρ_novel (sealed confirmation half), per width (seed mean + across-seed bootstrap CI), with
the per-seed confirmation-half cross-check survivors and the text-stratified survivors:**

| layer | width | ρ_novel mean | CI | cc_conf survive (s0/s1/s2) | cc_TEXT survive |
|---|---|---|---|---|---|
| L5 | x16 | 0.00002 | [0.00000, 0.00005] | 2 / 0 / 0 | **0 / 0 / 0** |
| L5 | x32 | 0.00024 | [0.00014, 0.00030] | 10 / 22 / 21 | **0 / 0 / 0** |
| L12 | x16 | 0.00015 | [0.00008, 0.00019] | 3 / 7 / 7 | **0 / 0 / 0** |
| L12 | x32 | 0.00029 | [0.00022, 0.00037] | 27 / 21 / 16 | **0 / 0 / 0** |

**R_KL (n_text_pos = 1347, ceiling = 0.000 both layers):**

| layer | variant | point | CI |
|---|---|---|---|
| L5 | crosscoder_recon | **0.986** | [0.984, 0.988] |
| L5 | crosscoder_error | **0.016** | [0.014, 0.018] |
| L5 | diffsae_x16 | 0.938 | [0.927, 0.946] |
| L5 | diffsae_x32 | 0.955 | [0.946, 0.961] |
| L12 | crosscoder_recon | **0.973** | [0.969, 0.976] |
| L12 | crosscoder_error | **0.013** | [0.011, 0.016] |
| L12 | diffsae_x16 | 0.926 | [0.916, 0.936] |
| L12 | diffsae_x32 | 0.949 | [0.941, 0.957] |

**Reading.** Unlike L20 (exactly 0), L5/L12 show a **small image-token-driven survivor tail** at
the wide x32 dictionary: 10–27 of ~35–256 candidates clear the sealed cross-check, ρ ≈ 2–3e-4.
But the **text-stratified cross-check is 0 at every cell** — none of those survivors are present on
the behaviourally-relevant text-token population (the probe is 96.4% image tokens; only 1,872
text tokens in the sealed half). The tail is therefore image-token structure, exactly what C4
(amplified pre-existing axes count as novel → ρ is a conservative upper bound) and C5
(image-token domination of the cross-check) anticipated; ρ stays four orders below the N3 floor.

R_KL is decisive and consistent with L20: **cc_recon ≫ cc_error** at both layers (0.986 vs 0.016
at L5; 0.973 vs 0.013 at L12 — 60–75× separations, non-overlapping CIs) → the **crosscoder is
KL-faithful at every layer (behaviorally faithful on the KL divergence axis, not capability-faithful: R_KL matches the output distribution, not downstream task capability)**, emergent=0 stands. The **Diff-SAE itself sits below
cc_recon** at L5/L12 (x32 0.955/0.949 vs cc_recon 0.986/0.973 — ~3pp, non-overlapping CI; x16
lower still), i.e. the Diff-SAE belongs in the **"re-weighting WITH faithfulness caveat"** branch
at L5/L12, the clean branch only at L20-x32. The ~1–5% gap is the dense, non-sparse-codeable part
of Δa the sparse Diff-SAE leaves unmodelled — and crucially, cc_error bounds the behavioural
weight of anything outside the crosscoder's reconstruction to ≤ ~1.6% on-distribution.

## 5. Figures

All five rendered from the **v2 sealed-half merged metrics** (all 3 layers). PNG + PDF,
LFS-tracked, in [`../figures/w9_figures/`](../figures/w9_figures/). Per the prereg §10.2, every
figure backs a claim with a number + CI + null overlay; provenance footer on each.

| key | figure | claim |
|---|---|---|
| 1 | `fig_w9_novel_spectrum.{png,pdf}` | the headline re-weighting-vs-new chart (out-of-span energy histogram + N3 floor + novel-tail annotation, L20 x16 s0) |
| 2 | `fig_w9_kl_faithfulness.{png,pdf}` | the crux — per-layer R_KL bars diffsae / cc_recon / **cc_error** with bootstrap CI |
| 3 | `fig_w9_fve_vs_faithfulness.{png,pdf}` | the lesson plot — FVE ≠ R_KL (fit quality ≠ behavioural faithfulness) |
| 4 | `fig_w9_stability.{png,pdf}` | ρ_novel heatmap across layer × width (C4 width-stability) |
| 5 | `fig_w9_controls.{png,pdf}` | the instrument-works panel (positive recovery + N4 collapse + N3 floors) |

**Deferred** (per the figure script's explicit log, not silently dropped): `cross_instrument`
(per-feature Diff-SAE↔crosscoder matching across distinct dictionaries — needs cross-dict
feature alignment); `delta_map` (per-feature image-token mass — not harvested this pass). The
agreement claim in §1 therefore rests on coincident scalars (W4 emergent_frac=0 + W9
ρ_novel≈0), NOT a feature-level match.

## 6. Caveats (must read before W7)

Selected; full enumeration in [`2026-05-29_w9_critic_synthesis.md`](2026-05-29_w9_critic_synthesis.md).

- **C1 closed.** Sealed-half re-run done; v2 L20 ρ_novel out-of-sample = 0.
- **C2 (shared sparse blindness) bounded only by R_KL.** Both W4 and W9 are BatchTopK k=100
  sparse dictionaries; a genuinely-new but dense/distributed change could in principle be
  invisible to BOTH ρ_novel readouts. The one defense that does NOT depend on sparse
  interpretability is R_KL, which patches `decode(encode(Δa))` through the after-model and
  measures behavioural KL. R_KL bounds the worst-case dense-novelty to ≤ cc_error R_KL =
  ~3% on-distribution at L20 (CI [0.030, 0.038]). This is the load-bearing bound.
- **C4 disclosure (strengthens, not threatens).** ρ_novel is an UPPER BOUND on genuine new
  content (amplified pre-existing axes count as novel). Observed ~0 is therefore conservative
  for H_reweight.
- **C5.** 96.4% image tokens; R_KL text-only; cross-check stratified on text reported (also 0
  at L20). Behavioural claim is text-only and on-distribution.
- **C7 mostly closed.** R_KL bootstrap CIs reported per term; ρ_novel across-seed CI reported.
  The N3 floor itself remains a single random-init seed (C8) — the 4-order discovery-side margin
  keeps the result conservative under any plausible floor jitter.
- **C9 (PCA r=512 cap).** Caps at L5/L12/L20 binds (expl_var 0.835/0.924/0.898 ≤ 0.95). 8–17%
  of before-variance is discarded → inflates out-of-span energy → cuts AGAINST H_reweight =
  conservative. Shared by the N3 floor so partially absorbed.
- **C10 (positive control exercises sparse case only).** Doesn't rule out a dense blindness;
  only R_KL does, behaviourally + on-distribution.
- **C11 (cc_error is a consistency check, not an independent test).** cc_recon + cc_error ≈ 1
  by construction (with cc FVU ~0.06 the error buffer approaches a_before). The genuinely
  informative comparison is **cc_recon vs diffsae** R_KL.
- **C12 framing fixes applied.** ρ_novel ≤ N3 floor → reported as a per-direction-energy gate
  baked into the numerator; meaningful null for ρ_novel post-cross-check is ~0 (BH gives 0
  rejections on ~256 candidates under N3/N4 simulation; observed survivors 9–28 in v1 were
  **real after-selective structure**, not FDR noise — the verdict does NOT rest on "survivors
  are noise" but on their tiny FRACTION + the R_KL bound). Method (ii) max-cos-to-base is
  stored as a descriptive scalar only — does NOT enter the novel criterion (prereg "both
  reported" is half-satisfied; recommendation in the critic synthesis is to either downgrade
  the prereg language or sweep ≥2 L0 bands; W9 currently excludes method (ii) from any W7 claim).

## 7. W7-fold guidance (the load-bearing phrasing)

Enter W9 as **enrichment/qualification, carrying no confirmatory weight**, with this exact
framing:

> A second, independent sparse instrument (Diff-SAE) trained directly on Δa **independently
> reports near-zero novel-direction fraction** out-of-sample on the sealed confirmation half:
> ρ = 0 at L20 every cell, and ≈ 2–3e-4 (four orders below the N3 floor) at L5/L12 with a
> small image-token-only tail at the wide dictionary — **the text-stratified cross-check is
> exactly 0 at every layer/width/seed**, so the novel fraction is zero on the
> behaviourally-relevant text-token population. Conservative under an amplification upper-bound.
> The crosscoder is shown **KL-faithful at every layer (behaviorally faithful on the KL divergence axis, not capability-faithful: R_KL matches the output distribution, not downstream task capability)** (cc_recon R_KL
> 0.973–0.986 vs cc_error 0.013–0.033 — 29–75× separations, non-overlapping CIs), i.e. **not
> residual-blind**: the sparse-codeable part carries ≥97% of the on-probe behavioural delta and
> any dense residual is bounded to ≤ ~3% on-distribution. The Diff-SAE itself earns the clean
> faithful branch only at L20-x32; at L5/L12 it sits ~3pp below cc_recon (non-overlapping CI) —
> the "re-weighting WITH faithfulness caveat" branch — leaving a 1–5% dense residual ρ_novel
> cannot see but cc_error bounds behaviourally. Behaviourally near-moot novel-direction question
> on this probe.

Do **NOT** write "no new features, confirmed" or "independent confirmation of emergent=0."
The deferred `cross_instrument` figure means agreement is at scalar level, not feature-level.

## 8. Reproduction

- **Branch (code).** `infra/aws-pg` of `ntm-frozen-gemma`, freeze tag `w9-diffsae-prereg` @
  `3d682da` (annotated). Post-critic correction commit `e515553`.
- **Branch (docs).** `vla-plan` of `ntm-frozen-gemma`: this document + critic synthesis + raw
  critic + 5 figures (LFS-tracked).
- **AWS infra.** `aws-pg` launcher, `g6e.8xlarge` (1×L40S 48GB), us-east-1, fuelos profile.
  Bucket `pg-lineage-769063704696` (versioned + deny-delete + access via instance-role).
- **S3 prefixes.**
  - `reference/w4_crosscoder/` — Modal W4 delta_crosscoder.json (preflight comparison anchor)
  - `results/w9_preflight/` — §9.1 preflight gate, exit=0
  - `results/w9_controls/` — frozen N3 floors + N4/positive gates, exit=0
  - `results/w9_unblind/L20/`, `results/w9_unblind/L5_12/` — v1 (in-sample), exit=0
  - `results/w9_unblind_v2/L20/`, `results/w9_unblind_v2/L5_12/` — v2 sealed-half, both exit=0
  - `results/w9_figures/` — 5 figures PNG+PDF
  - `results/w9_unblind/metrics_merged.json` — v1 3-layer merge
  - `results/w9_critic/critic.json` — adversarial critique (raw)
- **Gates that fired.** Preflight FVU@L20 reproduction within tol 0.05 (|Δ|=6.8e-5).
  Controls instrument-works gates: positive_recovers=True, n4_collapses=True. No HALT.
- **Realised compute.** ~12 GPU-hours on a single g6e.8xlarge (≈ \$0 idle between jobs;
  serialized by the 32-vCPU G-quota). Re-run cost (v2) ~5 GPU-hours on top.

## 9. What was NOT done (transparent)

Per the critic's ACCEPTABLE-for-enrichment list, the following are disclosed and explicitly
left as either future work or out-of-scope for a NO-confirmatory-weight enrichment:

- N3 floor seed variance (1 random-init seed; no floor CI).
- PCA r=512-vs-full-rank sensitivity (cap binds, but shared by floor).
- Dense positive control (the planted-direction control exercises the sparse case only).
- Off-distribution R_KL (matched-norm random patch, etc.).
- Method (ii) max-cos-to-base sweep over ≥2 L0 bands (single L0 per layer in this run).
- `cross_instrument` per-feature matching figure (W4-emergent ↔ W9-novel set overlap).
- `delta_map` per-feature image-token mass (not harvested).
- A 3rd 10B-seed for §2.5 external validity (separate journal queue item, not W9).

Any future W9 round that promotes the verdict toward confirmatory weight (which the prereg
forbids in this round) would need to close at least: dense positive control, full sealed-half
re-run with feature-level cross-instrument matching, and N3 floor seed CI.
