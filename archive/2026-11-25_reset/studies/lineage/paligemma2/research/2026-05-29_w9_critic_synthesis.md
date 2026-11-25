# W9 Diff-SAE — adversarial critic synthesis (pre-report)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**Provenance.** Workflow `w9-critic` (4 parallel skeptic lenses + lead-scientist synthesis), run 2026-05-29 against the v1 in-sample unblind (freeze `3d682da`). Lenses were instructed to try to BREAK the H_reweight verdict (the prereg §10 "critic on a different base model" requirement). Raw structured findings: [`2026-05-29_w9_critic.json`](2026-05-29_w9_critic.json). This document captures the load-bearing critique that drove the v2 corrections and the final report's framing.

## Lens verdicts

| Lens | Verdict | Conf | crit | maj |
|---|---|---|---|---|
| statistical validity | supports_H_reweight | 0.82 | 0 | 2 |
| HARNESS CORRECTNESS | supports_H_reweight | 0.74 | 0 | 2 |
| OVERCLAIM / CONFOUND | supports_H_reweight | 0.68 | 0 | 2 |
| COMPLETENESS / WHAT IS MISSING | inconclusive | 0.78 | 1 | 4 |

## Headline findings (critical + major, by lens)

### statistical validity

**[MAJOR] The premise that the 9-28 cross-check survivors might be 'the expected BH-FDR false-positive rate at 256 candidates' is statistically incorrect, but the correct framing is even more pointed: BH-FDR under a true global null does NOT reject ~5% of candidates — it rejects almost none. They ARE real after-selective structure, not FDR slippage. This means the verdict does not rest on 'survivors are noise.'**

_Evidence._ Simulated _bh_fdr (exact reproduction from delta_crosscoder.py) on discrete-uniform p-values (n_perm=1000 granularity) under the global null: for n_cand=256, E[rejections]=0.25, P(>=1)=0.22, and across 20,000 trials the MAX rejections was 4-5; P(>=9)=0.0000. Observed survivors (9,15,12,28,17,...) are far above the null ceiling. A planted-signal sim showed genuine after-selective dirs get absence_ratio~0.2 and survive 5/5 while random dirs (median ratio 0.77, matching reported rand_ratio_median~0.775) survive 1/50.

_Recommendation._ Reframe the W9 report: do NOT claim survivors are FDR false positives. State they are real after-selective directions whose NUMBER is tiny (rho~1e-4 to 4e-4) and whose BEHAVIORAL relevance is bounded by R_KL. The reweight verdict rests on the tiny FRACTION and the R_KL bound, not on the survivors being noise.

**[MAJOR] 'After-selective + out-of-span' does not cleanly equal 'novel content'. A pure re-weighting that AMPLIFIES a pre-existing low-variance before-axis in the after model produces a direction that double-passes both gates (out-of-span energy high because it is outside before's top-95% PCA; absence_ratio low because before_energy<<after_energy after amplification). Such directions are flagged NOVEL while being exactly H_reweight. This is an operationalization confound, not a code bug.**

_Evidence._ Synthetic test (before with 1/k spectrum; after = same axes with bottom-10 axes scaled 5x, NO new directions): the amplified pre-existing axes had out_of_span_energy 0.957-0.976 (>floor) AND absence_ratio 0.039-0.041 with permutation p=0 — all 10 survive the crosscheck and would be counted as novel. Yet they are pre-existing axes merely up-weighted. Critically, this bias INFLATES n_novel.

_Recommendation._ Acknowledge in the report that the novel-direction estimator is an UPPER BOUND on genuine new content (reweight-amplification leaks in). Since the bias inflates n_novel and observed rho_novel is still ~1e-4, the H_reweight conclusion is conservative under this confound. Optionally add a discriminator: check whether each survivor's direction already has nonzero (even if small) before_energy concentrated in a single pre-existing low-variance eigvec vs a genuinely before-null direction.

### HARNESS CORRECTNESS

**[MAJOR] Pre-registered discovery<->validation held-out split is harvested but never used; the Diff-SAE is trained on the same Delta-a rows that ALL readouts are then evaluated on (out-of-span energy, cross-check absence-ratio, R_KL). The prereg explicitly flagged 'feature discovery<->validation leakage' and specified a content-hash held-out split as the mitigation.**

_Evidence._ diff_harvest.harvest_paired_layer returns `held` and build_mm_batch computes is_held (sha1 nibble<4 ~25%), but in BOTH w9_unblind.py (line 163) and w9_controls.py (line 80) the `held` tensor is captured and then discarded. train_diff_sae(delta, ...) consumes the full delta; crosscheck_directions and _rkl_pass re-use the same acts_before/acts_after (or a 20k subsample of them). The frozen_rules dict records the criterion but no train/eval split.

_Recommendation._ Re-run with the dictionary trained on the ~75% non-held tokens and out-of-span / cross-check / R_KL evaluated on the held-out ~25%. If rho_novel and R_KL are unchanged, the leakage was benign and the result is strengthened. Because the binding gate (permutation cross-check) and the N3 floor are calibrated on independent control data, this is unlikely to flip the verdict, but the prereg's own mitigation must be honoured for the result to be defensible.

**[MAJOR] 96.4% of the paired tokens are image tokens, so the Diff-SAE dictionary, the direct-activation cross-check, and the absence-ratio null are all image-dominated, while the behavioural readout (R_KL) is text-only. A NEW direction that is localized to the ~3.6% text tokens would have its after-energy diluted ~27x by image tokens in the cross-check, sharply reducing power to detect it as after-selective.**

_Evidence._ img_frac=0.964; N=203952 => ~7342 text-token deltas. crosscheck_directions subsamples 20000 tokens (~98% image) and computes after_energy = mean((after_acts@dir)^2) over that image-dominated stream (delta_crosscoder.direct_activation_crosscheck lines 315-317). R_KL measures KL at is_text_keep positions only (w9_unblind _rkl_pass line 85, 92).

_Recommendation._ Report rho_novel and the cross-check restricted to text-token deltas as a sensitivity analysis, or stratify the absence-ratio energy by token type. This makes the conclusion conservative (under-detects text-novelty) rather than wrong, but it is a real power gap that should be disclosed alongside the headline, since the behavioural claim is about text.

### OVERCLAIM / CONFOUND

**[MAJOR] Shared-blindness worry is the central threat, and it is only PARTIALLY closed. Both instruments are BatchTopK k=100 sparse dicts, so a genuinely-new but DENSE/distributed change could in principle be invisible to BOTH rho_novel readouts (shared blindness, not confirmation). The defense is R_KL, which does NOT depend on the dictionary finding interpretable features — it patches decode(encode(Δa)) back through the after-model and measures behavioral KL. diffsae R_KL = 0.946/0.936/0.967 bounds the behaviorally-relevant part missed by the SPARSE reconstruction at <=5.4%/6.4%/3.3%. That genuinely guards against the worst form of shared blindness. BUT it is incomplete: diffsae R_KL is computed at ONE width (x16) + ONE seed (0) + only 200 examples on a refcoco/textvqa probe (img_frac 0.964). It bounds the magnitude of any dense missed feature ON THIS DISTRIBUTION only. A dense novel direction that matters off-distribution would not show.**

_Evidence._ w9_unblind.py R_KL block trains ae_d at expansion=widths[0]=16, seed=0, rkl-examples default 200; KL measured at is_text_keep positions only. diffsae R_KL {0.946,0.936,0.967} vs cc_recon {0.986,0.973,0.973}.

_Recommendation._ State the conclusion as 're-weighting on the probe distribution', not unconditionally. Report R_KL across all 3 widths/seeds (not just x16/s0) so the faithfulness floor has a band; and acknowledge R_KL bounds behavior only on the refcoco/textvqa probe.

**[MAJOR] The Diff-SAE's own R_KL is materially below the crosscoder's at 2/3 layers (0.946 vs 0.986 at L5; 0.936 vs 0.973 at L12). That ~4% gap IS the behaviorally-relevant part of Δa the SPARSE Diff-SAE leaves unmodelled — exactly the place a dense/non-sparse-codeable novel change would hide from rho_novel. Per the prereg's own success criterion, the Diff-SAE readout therefore qualifies for the 'reweighting WITH faithfulness caveat' branch, not the clean 'emergent=0 stands' branch. The crosscoder (cc_recon>>cc_error: 0.986>>0.016) earns the faithful branch; the Diff-SAE does not, quite, at L5/L12.**

_Evidence._ R_KL_diffsae {0.946,0.936,0.967} < R_KL_crosscoder_recon {0.986,0.973,0.973} at L5/L12; cc_error R_KL {0.016,0.013,0.033} (residual carries ~no behavior). Prereg: 'if cc_recon>>cc_error ... emergent=0 stands; if cc_error approx cc_recon ... WITH faithfulness caveat.'

_Recommendation._ Report per-instrument: crosscoder is behaviorally faithful (emergent=0 stands); the Diff-SAE leaves a 3-6% behavioral residual whose novelty is NOT directly tested by rho_novel (rho_novel only sees dictionary directions, not the reconstruction residual). Do not let the strong cc_recon number paper over the weaker diffsae number when the Diff-SAE is the W9 instrument.

### COMPLETENESS / WHAT IS MISSING

**[CRITICAL] The pre-registered discovery -> sealed-confirmation-half promotion test was NOT run for ANY novel direction. The result shows only the discovery-half rho_novel; there is no out-of-sample confirmation.**

_Evidence._ infra/pg/diff_harvest.py:233 build_mm_batch explicitly builds held_out (sha1(image_bytes) first nibble < 4 ~= 25%) and the comment literally calls it 'the prereg §4.confirmation half'. But the held mask is destructured-and-discarded in BOTH w9_controls.py:86 ('acts_before, acts_after, is_img, held = ...') and w9_unblind.py:163, and never referenced again anywhere (grep for 'held' returns only the discarded bindings). Consequently: the Diff-SAE trains on the FULL merged delta (w9_unblind.py:201 trains on all of `delta`), out-of-span energy is computed on all decoder dirs (line 204), candidate selection + the §2.2 cross-check run on a random 20k subsample of ALL tokens (lines 213-217), and R_KL patches all kept positions. There is zero train/select vs confirm separation. The non-zero rho_novel cells (e.g. L12 x32 n_novel=28; L5 x32 n_novel=9/15/12) were discovered and validated on the same data, so the 'survives FDR cross-check' step shares its tokens with discovery. The headline 'rho_novel <= N3 floor => cross-instrument confirmation of re-weighting' is therefore an in-sample statement; no sealed-half promotion gate was applied to the surviving dirs.

_Recommendation._ Before W9 enters W7: re-run unblind so that SAE training + candidate ranking use only discovery tokens (held_out==False) and the §2.2 direct-activation cross-check + FDR promotion run on the sealed held_out==True tokens. Report rho_novel on the confirmation half. If the engineering intent was that rho_novel is so far below the N3 floor (~0.73-0.76 vs observed ~1e-4) that a split is moot, state that explicitly as a deviation from the prereg with the margin argument; do not leave a built-but-unused confirmation split silently dropped.

**[MAJOR] The prereg's 'out-of-span energy operationalised TWO ways (both reported)' is only half-satisfied: method (ii) max-cosine-to-base never enters the novel criterion and has no floor or per-feature agreement check.**

_Evidence._ diff_metrics.py docstring lines 6-8 promise methods (i) projection-onto-before-PCA and (ii) max-cos-to-Gemma-Scope-base, 'both reported'. But the FROZEN rule (w9_controls.py:76 frozen_rules.novel_criterion) is 'out_of_span_energy(method_i) > N3_pct95_floor AND survives §2.2 cross-check' — method (i) ONLY. novel_flags (diff_metrics.py:74-83) consumes only out_energy method-i + cross-check mask. Method (ii) is computed (max_cosine_to_base, line 61) and stored merely as the scalar method_ii_maxcos_mean (w9_unblind.py:245); it has no floor, no per-feature flag, and no test of whether method-(i)-novel dirs are also method-(ii)-novel. So 'both reported' is satisfied only as a stored mean, not as an adjudicating cross-check; the two operationalisations are never reconciled.

_Recommendation._ Either (a) report a per-feature method-(ii) novelty distribution with its own N3-style floor and show method (i) and method (ii) agree on the novel set, or (b) explicitly downgrade the prereg language to 'method (i) is the criterion; method (ii) reported as a descriptive scalar' and justify why method (ii) cannot adjudicate (it depends on the base-dict completeness / L0 choice).

**[MAJOR] Method (ii) rests on a SINGLE Gemma-Scope base dictionary per layer at one L0, sometimes from a non-exact layer — an unhedged completeness assumption.**

_Evidence._ _pick_layer_sae (w9_controls.py:24-37, reused in unblind via import at line 172) selects ONE residual SAE per layer, nearest L0 to target_l0=70, width '16k'; if the exact layer has no SAE it silently falls to the nearest layer (returns is_exact=False). Only one such dict is loaded (JumpReLUSAE.from_repo(choice)). A direction the base dict 'cannot point at' is called novel, but a single fixed-L0 dictionary does not span the base model's feature space, and a wrong-layer dict makes max-cos systematically lower. base_info records exact_layer but no sweep over L0 or width is done.

_Recommendation._ If method (ii) is to carry any weight, sweep >=2 L0 bands / widths and report whether exact_layer was true at L5/L12/L20; otherwise label method (ii) results provisional and exclude them from any W7 claim.

**[MAJOR] The N3 floor — the single threshold the entire re-weighting verdict is compared against — was estimated from ONE random-init seed, with no floor CI or floor seed-variance.**

_Evidence._ w9_controls.py:106 builds pg_random with seed=args.seed (default 1337), harvests one random-decoder delta, trains one Diff-SAE per width, and takes the 95th percentile of its decoder out-of-span energy as the frozen floor (n3_floor_pct95, diff_metrics.py:86). There is exactly one random-decoder realization. The reported floors (L5~0.728/0.733, L12~0.748, L20~0.757/0.758) thus have no sampling uncertainty. The prereg discipline (§7) demands bootstrap CIs on every reported number, but the floor itself — the comparison anchor — has none.

_Recommendation._ Recompute the N3 floor over >=3 random-decoder seeds and report the floor distribution (or at least bootstrap the per-feature energies). Given the ~4-order-of-magnitude gap between observed rho (~1e-4) and the floor (~0.73), the verdict is unlikely to flip, but the missing floor CI must be acknowledged.

**[MAJOR] R_KL — the explicitly named 'crux' faithfulness metric — was run at only n=200 examples, a single width, a single seed, and a single crosscoder seed, with no CI and no seed/width spread.**

_Evidence._ w9_unblind.py: rkl-examples default 200 used as min(max_examples, B_total) where the pool is 768 examples (2 probes x 384, diff_harvest.py:62-64) — so ~74% of examples are unused for R_KL. R_KL trains the Diff-SAE only at widths[0] (x16, line 256) seed 0, and the crosscoder recon for R_KL is trained once at seed=0 (line 181). No bootstrap CI is computed on any R_KL value (the bootstrap_ci helper is applied only to out-of-span energy, line 239). The crux conclusion (cc_recon 0.973-0.986 >> cc_error 0.013-0.033 => crosscoder behaviourally faithful) is a point estimate at one config.

_Recommendation._ Add a bootstrap CI over text positions for each R_KL term, run R_KL at >=2 widths and >=2 SAE/crosscoder seeds, and use the full example pool (or justify n=200 with a convergence check). Without a CI the cc_recon vs cc_error separation cannot be called significant.

---

## Lead-scientist synthesis (verbatim)

I have all the materials I need to synthesize this verdict directly. No tools required — this is a reasoning-and-synthesis task over the prereg, results, and four lens critiques. Let me work through it carefully against the prereg's own frozen success criteria.

=== W9 DIFF-SAE FINAL VERDICT (lead-scientist synthesis) ===

## VERDICT

**(a) Cross-instrument confirmation of re-weighting (H_reweight): QUALIFIED YES — enrichment only, NOT confirmation.**

An independent sparse dictionary trained directly on Δa agrees that the change lies essentially within the span of pre-existing features: ρ_novel is ~1e-4 to ~4e-4 at every layer/width/seed cell, four orders of magnitude below the N3 floor and far above what BH-FDR would reject under a true null. The direction of the evidence supports re-weighting. BUT two structural facts forbid promoting this to "confirmation":

1. The prereg itself assigns W9 **NO confirmatory weight** — it can only enrich/qualify the W7 synthesis. This is a hard rule, not a judgment call.
2. The pre-registered discovery→sealed-confirmation-half split was **built and then silently discarded**. Every readout (SAE training, candidate ranking, FDR cross-check, R_KL) ran in-sample on the full Δa. The headline "ρ_novel ≤ floor ⇒ cross-instrument confirmation" is therefore an **in-sample** statement; no out-of-sample promotion gate was applied to the surviving directions. This is a direct, documented deviation from the prereg's own named leakage mitigation.

So the honest framing is: *a second sparse instrument agrees with re-weighting on the probe distribution, in-sample, with the dense-change blind spot bounded behaviorally.* Not "confirmed, no new features."

**(b) Crosscoder shown NOT residual-blind (R_KL): YES for the crosscoder; PARTIAL for the Diff-SAE.**

- **Crosscoder earns the faithful branch.** cc_recon R_KL = {0.986, 0.973, 0.973} >> cc_error R_KL = {0.016, 0.013, 0.033} (30–75× separation). The crosscoder reconstruction behaviorally partitions the gap; its residual carries only ~1–3% of the behavioral KL. Per the prereg's R_KL rule (cc_recon >> cc_error ⇒ behaviorally faithful, emergent=0 stands), the crosscoder is **not residual-blind**. This is the load-bearing result and it holds.
- **The Diff-SAE (the actual W9 instrument) does NOT cleanly earn that branch.** diffsae R_KL = {0.946, 0.936, 0.967} sits materially below cc_recon at L5/L12 (a ~4% gap). That residual is exactly where a dense, non-sparse-codeable novel change would hide from ρ_novel — and ρ_novel only sees dictionary directions, never the reconstruction residual. Per the prereg's own criterion, the Diff-SAE readout belongs in the **"re-weighting WITH faithfulness caveat"** branch at L5/L12, not the clean branch.

One important consistency note that strengthens (b): cc_recon + cc_error ≈ 1.0 at every layer (1.002 / 0.986 / 1.006), and ceiling KL = 0 confirms the hook identity. The behavioral gap is cleanly accounted for; the flagged novel directions live in the ~1–3% cc_error residual, making the novel-direction question behaviorally near-moot **on this probe**.

## LOAD-BEARING CAVEATS (honest limits)

**C1 — In-sample / no sealed-half promotion (the dominant caveat; circularity).** The surviving novel directions (e.g. L12×32 n=28; L5×32 n=9/15/12) were discovered AND validated on the same tokens. The FDR cross-check shares its tokens with discovery. A confirmation half existed in code (`held`, sha1 nibble<4, ~25%) and was destructured-and-dropped in both `w9_controls.py` and `w9_unblind.py`. Until the cross-check runs on the sealed half, "survives FDR" is not an out-of-sample claim.

**C2 — Shared sparse-instrument blindness, only partially closed.** Both W4 (crosscoder) and W9 (Diff-SAE) are BatchTopK k=100 sparse dicts. A genuinely-new but DENSE/distributed change could be invisible to BOTH ρ_novel readouts — that would be shared blindness, not agreement. The one defense that does NOT depend on sparse interpretability is R_KL (it patches decode(encode(Δa)) through the after-model and measures behavioral KL). R_KL genuinely guards against the worst form — but it is computed at ONE width (x16), ONE seed (0), n=200 examples, TEXT positions only, on the refcoco/textvqa probe. So the blind spot is bounded **only behaviorally and only on-distribution**. A dense novel direction mattering off-distribution would not show.

**C3 — The FDR survivors are REAL after-selective structure, not FDR-tail noise — and the verdict must NOT rest on calling them noise.** This corrects a tempting mis-framing. Under a true global null, BH-FDR rejects ~none (simulated max 4–5 rejections at n=256 across 20k trials; P(≥9)=0). Observed survivors (9–28) are far above the null ceiling — they are genuine after-selective directions. The reweight verdict therefore rests on (i) their tiny FRACTION (ρ~1e-4) and (ii) the R_KL behavioral bound — NOT on them being false positives.

**C4 — "After-selective + out-of-span" ≠ "novel content" (operationalization confound — but conservative).** A pure re-weighting that amplifies a pre-existing low-variance before-axis double-passes both gates (synthetic test: 10 amplified-only axes all flagged "novel"). This means ρ_novel is an **UPPER BOUND** on genuine new content. Since the bias inflates n_novel and observed ρ is still ~1e-4, the H_reweight conclusion is **conservative** under this confound. Reassuring, not threatening — but must be stated, not hidden.

**C5 — Image/text population mismatch.** 96.4% of paired tokens are image tokens, so ρ_novel and the cross-check are image-dominated (~7300 text deltas of 203952), while R_KL is text-only. A novel direction localized to text tokens has its after-energy diluted ~27× in the cross-check (reduced detection power) AND only ~4% training mass in the dictionary fit — yet text is exactly what the behavioral claim is about. Makes the conclusion conservative (under-detects text-novelty) rather than wrong, but the readouts concern different token populations.

**C6 — Diff-SAE R_KL gap (L5/L12) is the place dense novelty hides.** Restating from (b): the ~4% diffsae-vs-cc_recon gap is the behaviorally-relevant part of Δa the sparse Diff-SAE leaves unmodelled, and ρ_novel cannot see it (it scores dictionary directions, not the residual). This is why the Diff-SAE qualifies for the faithfulness-caveat branch.

**C7 — Discipline gaps (prereg §7 "every number gets a CI" violated for the two crux numbers).** No bootstrap/jackknife CI on ρ_novel (n=3 seeds, CV~0.35 at L12×32) and **no CI on any R_KL term** (single seed/width, n=200, ~74% of the 768-example pool unused). The separations are large (R_KL 30–75×; ρ four orders below floor) so signs will not flip, but the diffsae-0.946-vs-cc-0.986 gap that drives the faithfulness-caveat call has no error band, so its significance is currently unassessable.

**C8 — N3 floor from a single random-init seed, no floor CI.** The floor (~0.728–0.758) — the comparison anchor — has zero sampling uncertainty (one random-decoder realization, seed 1337). The ~4-order gap makes a flip unlikely, but the anchor itself violates §7.

**C9 — Floor does little independent work; cross-check is the binding gate.** The random-Gaussian-decoder N3 floor is conservatively HIGH (~0.73–0.76), so the out-of-span leg passes almost trivially and ρ_novel is gated primarily by the permutation cross-check. Plus the before-PCA span is truncated (max_r=512; expl_var 0.835/0.924/0.898 — cap binds at all three layers), so 8–16% of before-variance is discarded, which INFLATES ρ_novel (cuts against H_reweight → conservative), but the floor shares the same truncated basis, so it's partly absorbed rather than a clean margin.

**C10 — Positive control validates only the un-doubted case.** The planted direction is a single high-norm maximally-sparse novel feature (max|cos| 0.887–0.996, PASS). It proves the instrument finds SPARSE novel directions; it does NOT exercise the actual worry — a dense, low-per-direction-norm distributed change. Controls do not independently rule out dense blindness; only R_KL does, behaviorally and on-distribution.

**C11 — cc_error R_KL is near-tautological with cc_recon.** error buffer = a_before + (a_after − cc_recon_after); with cc FVU~0.06 this approaches the a_before baseline by construction, forcing cc_error→0 regardless of residual behavioral meaning. So cc_error is a faithfulness *consistency check*, not an independent test of new content. The genuinely informative comparison is cc_recon (0.973–0.986) vs diffsae (0.936–0.967).

**C12 — Minor framing/precision items.** (i) "ρ_novel ≤ N3 floor" is a literal unit mismatch (fraction ~1e-4 vs per-direction energy ~0.73); the correct null for ρ post-cross-check is ~0, so ρ is effectively compared to near-zero, not 0.73 — fix the wording. (ii) 256-candidate cap saturates at L12×32 (all seeds X/256), injecting seed-dependent truncation noise into n_novel there. (iii) bf16 forward — ceiling=0 validates the hook identity but does not bound precision sensitivity (expected no-op given 3–4 nat gap >> bf16 noise). (iv) Method (ii) max-cos-to-base never enters the novel criterion (stored as a descriptive scalar only) and rests on a single Gemma-Scope dict per layer at one L0, sometimes a non-exact layer — so "out-of-span operationalized two ways, both reported" is only half-satisfied. (v) The cross_instrument per-feature agreement figure is DEFERRED — "agreement" currently rests on two scalars (W4 emergent_frac=0, W9 ρ_novel≈0) both being near zero, with no feature-level matching between Diff-SAE novel dirs and crosscoder emergent latents.

## RANKED ACTION LIST

### MUST FIX/ADD before W9 enters the W7 synthesis

1. **[CRITICAL] Run the sealed-half promotion gate (closes C1, the circularity).** Re-run so SAE training + candidate ranking use only held_out==False tokens, and the §2.2 direct-activation cross-check + FDR promotion run on the sealed held_out==True tokens. Report ρ_novel on the confirmation half. If unchanged, the leakage was benign and the result is strengthened. If a split is deemed moot given the 4-order margin, that must be stated as an **explicit, documented prereg deviation with the margin argument** — not a silently dropped split. This is the single thing that converts an in-sample claim into a defensible one.

2. **[MAJOR] Report R_KL across all 3 seeds and ≥2 widths with a bootstrap CI over text positions (closes C2 scope, C6, and C7-for-R_KL).** The crux faithfulness conclusion is currently a single point estimate (x16/seed0/n=200, ~74% of pool unused). Specifically: bootstrap each R_KL term over the 200 (ideally full ~768) examples, run the Diff-SAE at ≥2 seeds/widths, and report the cc_recon-vs-cc_error and diffsae-vs-cc_recon separations as bands. Only then can the diffsae faithfulness-caveat call be stated with significance. This is mandatory because R_KL is the only non-sparse defense against shared blindness AND the prereg names it the crux.

3. **[MAJOR] Report ρ_novel and the cross-check stratified by token type (text vs image), or restricted to text deltas (closes C5).** The behavioral claim is text-only while the novelty readout is 96% image. At minimum report the text-token sub-readout so the novelty claim is not silently image-only.

4. **[MAJOR] Adopt the correct per-instrument R_KL framing in the write-up (closes C6/C11; no compute needed).** State explicitly: the **crosscoder** is behaviorally faithful (cc_recon >> cc_error ⇒ emergent=0 stands); the **Diff-SAE** leaves a 3–6% behavioral residual at L5/L12 whose novelty is NOT directly tested by ρ_novel. Do not let the strong cc_recon number paper over the weaker diffsae number when the Diff-SAE is the W9 instrument. Report cc_error as a consistency check, not an independent test.

### ACCEPTABLE for a NO-confirmatory-weight enrichment (disclose, do not block)

5. **[MAJOR→disclose] N3-floor seed variance and PCA-truncation sensitivity (C8, C9).** Recompute the floor over ≥3 random-decoder seeds and report a one-line r=512-vs-full-rank ρ_novel sensitivity. Both are conservative for the conclusion given the 4-order gap; acknowledge the missing floor CI rather than block on it.

6. **[disclose] ρ_novel is an upper bound under the amplification confound (C4).** One sentence: the estimator counts amplified pre-existing axes as novel, so ρ~1e-4 is conservative for H_reweight. Optionally add the before_energy-concentration discriminator as future work.

7. **[disclose] Method (ii) status (C12-iv).** Either downgrade prereg language to "method (i) is the criterion; method (ii) reported as a descriptive scalar," or (if it is to carry weight) sweep ≥2 L0 bands/widths and report exact_layer per layer. Currently exclude method (ii) from any W7 claim.

8. **[disclose / future work] Dense positive control (C10) and off-distribution R_KL guards (norm sanity + matched-norm random patch).** Important for a clean shared-blindness claim, but the on-distribution R_KL bound is sufficient for enrichment-level use. State they are not yet done.

9. **[minor / acceptable] cross_instrument feature-matching figure (C12-v).** Currently deferred; "agreement" rests on coincident scalars. A numeric Diff-SAE-novel ↔ crosscoder-emergent set-overlap score would materially strengthen the *agreement* word in (a). Acceptable to defer for enrichment, but then the W7 text must say "two instruments independently report near-zero novelty" rather than "the instruments agree at the feature level." delta_map can stay deferred.

10. **[minor] Wording/precision (C12-i,ii,iii).** Fix the ρ-vs-floor unit-mismatch phrasing (compare ρ to ~0, not 0.73); note L12×32 cap saturation as extra seed noise; keep ceiling=0 as a hook identity check and optionally re-run one layer in fp32.

## BOTTOM LINE FOR W7

Enter W9 as **enrichment/qualification, carrying no confirmatory weight**, phrased exactly as: *"A second, independent sparse instrument (Diff-SAE) trained directly on Δa independently reports near-zero novel-direction fraction (ρ ~1e-4, four orders below the N3 floor, conservative under an amplification upper-bound), consistent with re-weighting on the probe distribution. The crosscoder is shown behaviorally faithful (cc_recon 0.973–0.986 >> cc_error 0.013–0.033), i.e. not residual-blind; the sparse-codeable part carries ≥94% of the on-probe behavioral delta and any dense residual is bounded to ≤6% on-distribution."* Do NOT write "no new features, confirmed" or "independent confirmation of emergent=0." The in-sample/sealed-half deviation (action 1) and the R_KL single-config gap (action 2) are the two items I would require closed before even this qualified enrichment is locked into W7; everything else is disclose-and-proceed.

---

## Disposition (what was done in response)

Items 1–2 of the synthesis's MUST-FIX list were closed in code+re-run before this document was committed (see `2026-05-29_w9_diffsae_result.md`):

- **C1 (sealed-half).** w9_unblind now trains the Diff-SAE + fits the before-PCA on the ~75% discovery half; the §2.2 direct-activation cross-check runs on the SEALED ~25% confirmation half (the harvested `held` mask, sha1-bucketed per image). ρ_novel is reported out-of-sample. v2 run prefix `s3://pg-lineage-769063704696/results/w9_unblind_v2/`.
- **R_KL CIs + multi-config (closes C7-R_KL, partial C2/C6).** R_KL is bootstrap-CI'd over text positions (per-position resample) for every term; Diff-SAE R_KL reported at BOTH widths.
- **C5 text stratum.** Cross-check additionally reported on confirmation-half text tokens only (the behaviourally-relevant population — 96.4% of paired tokens are image).
- **C7-ρ.** ρ_novel reported with across-seed bootstrap CI.

Disclosed (not re-run): C4 (ρ_novel is an upper bound — strengthens H_reweight, not a threat); C8 (N3 floor from one seed, the 4-order margin keeps it conservative); C9 (PCA r=512 cap binds, shared by floor → partial cancellation); C10 (positive control exercises the sparse case only); C11 (cc_error is a consistency check, not an independent test); C12-iv (method (ii) max-cos descriptive only); cross_instrument + delta_map figures deferred (need per-feature cross-dict matching / per-feature image-mass not harvested).
