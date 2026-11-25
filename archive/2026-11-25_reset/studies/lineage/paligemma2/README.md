# PaliGemma 2 lineage study

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> **Identity:** PaliGemma **2** · Gemma-**2** LM · base `google/gemma-2-2b` · **26 decoder layers** ·
> after = `google/paligemma2-3b-pt-224` (+`-mix-224`, `10b`). **Different generation** from the sibling
> [`../paligemma1-pi0/`](../paligemma1-pi0/) (Gemma-1, 18L) — never diff weights/features across them.

PaliGemma 2 (3B + 10B) was built by Google as `PG = bridge(SigLIP) ⊕ fine-tune(Gemma 2)` for
multimodal VQA / RefCOCO / TextVQA. This study isolates which components carry the lift, what
the fine-tune actually changed inside the LM, and what was preserved in the vision tower —
across weight-space, geometry, sparse-feature, and behavioural lenses.

## Headline finding (so far)

- **Vision (SigLIP):** *translated, not rewritten.* Per-tower swap finds `S_A ≥ 0.90` — the
  pretrained vision tower can be kept frozen and merely re-pointed at language-addressable
  space via a learned bridge. Reusable as-is. (A1, P3 at 10B.)
- **Language (Gemma 2):** *re-written, not augmented.* Per-tower swap finds `S_B < 0.20`. Two
  independent sparse instruments (Delta-Crosscoder W4; Diff-SAE W9) agree the change is
  **re-weighting of pre-existing features**, not the installation of new ones. The crosscoder
  is shown behaviourally faithful by an R_KL patching test; the Diff-SAE confirms with
  out-of-sample ρ_novel = 0 on the sealed confirmation half at L20.
- **Weight-space (W1):** the LM `ΔW` is uniform across all 26 decoder layers, substantially
  full-rank (effective rank ≫ projector rank), and not adapter-shaped. The information ENTERS
  at the lower/mid LM functionally (W5 patching), but the WEIGHT change is depth-uniform.

## What is in this folder

```
research/      preregs + results + critic synthesis + journal + engineering plan
  2026-05-26_paligemma_before_after_interp_spec.md    master spec (frozen, prereg-v10)
  2026-05-26_lineage_journal.md                       running lab journal (read-only via agents)
  2026-05-26_pg_engineering_plan.md                   compute + infra plan
  2026-05-26_w5_causal_prereg.md                      W5 causal test of W4 hypothesis
  2026-05-28_w9_diffsae_prereg.md                     W9 Diff-SAE cross-instrument prereg
  2026-05-29_w9_diffsae_result.md                     W9 §9.6 result (this round's deliverable)
  2026-05-29_w9_critic_synthesis.md                   adversarial critic + the v1→v2 corrections
  2026-05-29_w9_critic.json                           raw critic output (4 lenses + synthesis)
  2026-05-26_autonomous_queue.md                      overnight queue (Q1/Q2/Q4/Q5)
  2026-05-26_gf_freeze_proposal.md                    GF-recipe freeze proposal
  2026-05-30_w6_ptmix_{prereg,result}.md + w6_critic{,_synthesis}   W6 / Q4 PT→Mix
  2026-05-30_w7_lineage_map_synthesis.md              W7 two-tower lineage map
  2026-05-30_w10_vision_{mechanism_prereg,result}.md + w10_*.json   W10 vision-tower mechanism
  2026-05-31_w11_behavioral_closure_result.md         W11 MMLU forgetting + bridge locus  (prereg frozen on branch vla-plan)
  2026-05-31_w12_gain_routing_result.md + w12_result_critic.json    W12 gain vs routing  (prereg frozen on branch vla-plan)
figures/       figure suites, LFS-tracked
  w6_figures/                            W6 PT→Mix
  w8_figures/ w8_figures_extra/ w8_analysis_figs/   W8 reconciliation (primary + extras + analysis)
  w9_figures/                            W9 Diff-SAE (5 figures + a deferred-figures log in the result doc)
  w11_figures/ w12_figures/              W11 behavioral closure + W12 gain/routing  (no w10_figures yet)
```

> **Latest:** **W13** (sparse-parameter decomposition — APD/SPD) is the most recent workstream;
> its prereg + jobs (`infra/aws_pg/jobs/w13_*`) are on `main`. The W11/W12 preregs are on `main`
> too (consolidated 2026-06-02), so every result doc's prereg link resolves.

## Code locations (kept at canonical Python-package paths)

The science modules (pure, importable) and the run-orchestration apps live under `infra/`
because Python imports them as `infra.pg.*` and `infra.modal_pg_*`. They are part of this study
even though they sit at the repo's top-level infra/ tree.

```
infra/pg/                          PG-lineage science (pure modules, no Modal/AWS deps)
  entities.py                          PG/Gemma/Gemma-Scope/PG-mix/PG-10b/Gemma-9b resolver
  contrast_a1.py, contrast_a1_10b.py   per-tower swap engine (A1, P3 at 10B)
  transfer_a1.py                       VQA soft-acc / RefCOCO scorers
  battery_tasks.py                     the 5-task battery (Q1)
  weight_diff.py                       W1 weight-diff (ΔW SVD, eff-rank, depth profile)
  gemma_scope.py                       Gemma Scope JumpReLU SAE loader + residual harvest
  lm_feature_drift.py                  W4 frozen-SAE lens (classify_latents)
  delta_crosscoder.py                  W4 Delta-Crosscoder (jkminder lib wrapper)
  decoder_alignment.py                 W3 cross-modal alignment + Platonic floor
  lm_steering.py, lm_patching.py       W5 bidirectional steering + activation patching
  head_patching.py                     Q2 per-head patching
  diff_harvest.py                      W9 paired harvest port + N3 random-after
  diff_sae.py                          W9 BatchTopK SAE on Δa
  diff_metrics.py                      W9 ρ_novel + R_KL (PCA via eigh, bootstrap CI)
  eval_p1.py                           P1 evaluator (advertised benchmark sanity)
  w5_verdict.py, q1_verdict.py, p2_verdict.py    per-workstream adjudicators
  w8_*.py                              W8 reconciliation analysis + figures
  p3_scaling_fig.py                    P3 10B scaling figure
  text_eval.py                         W11 Leg-A behavioural text eval (MMLU 5-shot + wikitext ppl)
  vision_harvest.py                    W10 vision-tower activation harvest
  projector_ablation.py                W11 Leg-B connector SVD ablation
infra/modal_pg_*.py                Modal apps (LEGACY: pre-2026-05-29; credits exhausted — W10+ run on AWS)
  modal_pg.py                          shared image + secrets + volumes
  modal_pg_a1.py + a1_battery + a1_budget + a1_contrast    A1 anchor
  modal_pg_p1.py + p2.py + p3_scaling_fig.py + p3_10b      P-series
  modal_pg_w1.py + w1_real.py                              W1 ΔW
  modal_pg_w3.py                       W3 geometry
  modal_pg_w4.py + w4_crosscoder.py    W4 lens + adjudicator
  modal_pg_w5.py                       W5 causal
  modal_pg_w8.py + w8_figs.py + w8_figs_extra.py           W8 reconciliation
  modal_pg_q1.py + q2.py               Q-series
  modal_pg_c5.py                       C5 Gemma Scope dependency
infra/aws_pg/                      AWS execution path (ACTIVE; Modal credits exhausted 2026-05-29)
  jobs/w9_{preflight,controls,unblind,figures}.py        W9 §9 gated runbook
  jobs/w10_{preflight,harvest,locus,controls,unblind}.py W10 vision-tower mechanism
  jobs/w11_{preflight,legA_*,legB_*,figures}.py          W11 behavioural closure (MMLU + bridge locus)
  jobs/w12_{preflight,causal,controls,unblind,figures}.py W12 gain vs routing
  jobs/e4_{capability,capability_answerkl,compress_curve,compare_figure,figures}.py  E4 / GraftLM no-retrain SVD graft
  jobs/eq1_trained_adapter.py + eq2_continuous_rescore.py (+ *_figure.py)  EQ1/EQ2 rank ladder + rescore
  pg, pg.py, run_job.sh, config.py    the stateless `pg` launcher
.claude/skills/aws-pg/SKILL.md     operator skill for the AWS launcher (16 gotchas)
```

## Compute + reproduction

- **Modal** (pre-2026-05-29): ran W1–W5 + W8 + Q1–Q2 + P1–P3 on B200/H200. Volumes: `pg-jit`,
  `pg-results`, `pg-activations`, `pg-hf-cache`. Reference artifacts (`w4_crosscoder/`,
  `w8_*/`) pulled to S3 for the AWS path's preflight comparisons.
- **AWS** (2026-05-29 onward): W9 — then **W6, W10, W11, W12** and **E4/GraftLM + EQ1/EQ2** —
  ran end-to-end on the `aws-pg` launcher; bucket `pg-lineage-769063704696` (versioned +
  deny-delete); L40S/A10G self-terminating instances; W9 preflight reproduced Modal crosscoder
  FVU@L20 within |Δ| = 6.8e-5 of tol 0.05.
- **Freeze tags:** `w9-diffsae-prereg`@`3d682da`, `w6-ptmix-prereg`@`44737fb`,
  `w11-behavioral-prereg`@`3374082`, `w12-gain-routing-prereg`@`0f4d81b` record the pre-unblind
  pipelines. (W6/W11/W12 prereg docs + the W13 arm are now on `main`, consolidated 2026-06-02.)

## Status

| workstream | state | document |
|---|---|---|
| A1 per-tower anchor (3B + 10B) | DONE | journal §2.5 + spec §11 prediction grid |
| W1 ΔW depth-uniform full-rank | DONE | journal §W1 |
| W3 geometry / Platonic floor | DONE | journal §W3 (CORRECTS the SAE depth story) |
| W4 Delta-Crosscoder (emergent = 0) | DONE + bulletproofed | journal §W4 |
| W5 causal test (gain-control) | DONE | `2026-05-26_w5_causal_prereg.md` + journal §W5 |
| W8 reconciliation (text/image split) | DONE (descriptive, no confirmatory weight) | journal §W8 |
| **W9 Diff-SAE cross-instrument** | **DONE (qualified)** — H_reweight enrichment | [`2026-05-29_w9_diffsae_result.md`](research/2026-05-29_w9_diffsae_result.md) |
| Q2 head-level patching | PARTIAL | journal §Q2 |
| **Q4 / W6 PT→Mix** | **DONE (qualified, enrichment-only)** — re-weighting on the RefCOCO/TextVQA probe; cross-stage generalization NOT established (critic-hedged) | [`2026-05-30_w6_ptmix_result.md`](research/2026-05-30_w6_ptmix_result.md) |
| **W10 vision-tower mechanism** | **DONE (controlled NULL on mechanism; enrichment-only)** — vision **preserved** (ρ_novel^vis≈0, sparse sense); H_vision-repurposed + H_bridge-installs REJECTED; "translation" mechanism NOT identified (Λ underpowered, τ confounded). Critic-hedged. | [`2026-05-30_w10_vision_result.md`](research/2026-05-30_w10_vision_result.md) |
| **W11 behavioral closure** | **DONE (DISCOVERY, enrichment-only)** — Leg A: LM **forgets free-standing text** (PG2-pt MMLU 5-shot chance 23.9% in-dist vs base 53%; genuine NOT OOD per blank-image diagnostic; features≠capability). Leg B: connector is a **diffuse re-basis** (knee ~256/1152, bottom-128 inert) → leans **H_already-readable** (PG2-mix; pt drift 0.327). Critic-adjudicated (OOD rejected). Freeze `w11-behavioral-prereg`@`3374082`. | [`2026-05-31_w11_behavioral_closure_result.md`](research/2026-05-31_w11_behavioral_closure_result.md) |
| **W12 gain vs routing** | **DONE (DISCOVERY, enrichment-only)** — form of the LM re-weighting (base→pt, 182 decoder matrices, vs matched-random null): **MIXED, gain-enrichment-dominated** (E_gain **18×**, 182/182; C_route **1.37×**; out-of-span at the dimension-counting null = **¬H_new**, consistent w/ W8) but gain is only ~0.5% of absolute energy. §6C causal: **enrichment ≠ energy ≠ function** — forgetting **routing-carried** (R_cap 0.98 vs gain 0.30), install **needs out-of-span** (in-span recon 0/300 RefCOCO vs 0.33). pt→mix secondary: same form, gain 4.2× / route 1.57×. Harness+result critics (sonnet). Freeze `w12-gain-routing-prereg`@`0f4d81b`. | [`2026-05-31_w12_gain_routing_result.md`](research/2026-05-31_w12_gain_routing_result.md) |
| **W13 sparse decomposition (APD/SPD)** | **PREREG frozen** (exploratory, no confirmatory weight) — does a sparse/overcomplete basis of ΔW beat low-rank where low-rank can't reach ceiling? Jobs `infra/aws_pg/jobs/w13_*`; figures on S3, verdict **INCONCLUSIVE** per branch history (no result doc yet). | [`2026-06-01_w13_apd_spd_prereg.md`](research/2026-06-01_w13_apd_spd_prereg.md) |
| **W16 dispositional audit** | **DONE (confirmatory; result-critic folded 0F/2M/10m)** — Arm A: **`metric-induced (graded)`** (margin diff AFTER−FLOOR +1.70 nats BH-sig; rank-AUC ns; post-critic: dispersion-dominated — AFTER letter logits 5.5× tighter than FLOOR, Brier≈uniform, no item-level retained signal detected). Arm B/C: **`H_deletion stands`** — int8/int4 + 4σ×3-seed noise do NOT resurrect (int4 screening spike killed on the sealed half, ΔS −0.013 p 0.98). Downstream re-scope gate FIRED (continuous readout → W17/SAV). Freeze `w16-dispositional-audit-prereg`@`a01a369`; ≈2.2 GPU-h. | [`2026-06-09_w16_result.md`](research/2026-06-09_w16_result.md) |
| **W17 recovery surface** | **DONE (confirmatory; result-critic folded 0F/5M/9m, verdicts reproduced bit-exact)** — **H_savings SUPPORTED @ 16k**: cap−random ΔS **+0.642** [0.60, 0.69] p_adj 8e-4 on the sealed half (matched-budget, matched-recipe contrast; random arm never exits the ln4 training floor — scope sentence in result). H_displacement + H_format KILLED (+0.60/+0.63); AUC secondaries all sig (re-acquisition, not calibration). DISCOVERY: only r=512 exits the training floor; n_half ≈ 8.4–10.4k [6.1k–13.3k]. Recipe frozen by documented search (lr 5e-6/1ep/α=r) after the eq1 point degraded the intact side −8..−16 pts. Freeze `w17-recovery-surface-prereg`@`0e71d06`; ≈24.5 GPU-h. **[2026-06-13 SHARP (corrected v2): r-floor claim OVERTURNED + de-confounded — at α=r/scale-1, r64/r128/r256 ALL recover (BH-sig, flat to r512); gate ≤ 64. W17's "r64 dead" was a scale-8 artifact (rank sweep held α=512 fixed). q.v. [`2026-06-13_sharpen_result.md`](research/2026-06-13_sharpen_result.md).]** | [`2026-06-10_w17_result.md`](research/2026-06-10_w17_result.md) |
| **W18 cross-regime depth audit** | **DONE (confirmatory; result-critic folded 0F/3M/7m, verdict path reproduced bit-identically)** — **H_deeper-than-engineered SUPPORTED**: engineered (Zephyr-7B RMU) crosses S≥0.5 on its own scale at **n*=375 / r=512 (S=0.932)** and **r=64 (S=1.140)**, both BH-sig, 3 seeds, 242 held-out items; incidental side: confirmation-grade S(1k)=0.019 ⇒ n_half >1,000 (>2.7×; DISCOVERY interpolation 8.4–10.4k), no recovery below r=512. Probe corner NOT promoted (power-limited screening, ≈18× sensitivity gap — disclosed). W14 "no cheap repair" stands UNREVISED. Freeze `w18-depth-audit-prereg`@`71ebb86`; ≈4.4 GPU-h. **[2026-06-13 SHARP (corrected v2): rank-axis depth contrast COLLAPSES — at α=r/scale-1 the incidental side recovers at r64, same rank as engineered, so the rank gap is ~1×. H_deeper-than-engineered now stands on the DATA axis ONLY (375 vs >10³ examples); verdict direction unchanged, support surface narrowed. Caveats: recipes unmatched across sides, sub-64 floors unpinned.]** | [`2026-06-12_w18_result.md`](research/2026-06-12_w18_result.md) |
| **SHARP (post-program sharpeners)** | **DONE (frozen rules, single read, critic folded; SHARP-1 corrected v2)** — **(1) rank gate ≤ 64** (α=r/scale-1): r64/r128/r256 ALL recover (S 0.62/0.65/0.66, BH-sig, flat to r512) — storage channel ≤64 not ~512; W17's "r64 dead" was a scale-8 artifact (fixed-α sweep). *v1 reported "(64,128]" at α=2r/scale-2 — an α-convention defect caught by self-audit + external review; clean re-run `sharpfix-prereg`@`98faf28`, sub-64 floor open.* **(2) π0 asymptote SLOWER-NOT-TERMINAL**: π0 64k S=0.360, +0.238 vs random@64k (paired BH-sig) + train-CE 1.229→0.913 — SAV-A "consumed-to-floor" re-scoped to re-priced ~55× (n_half >64k, finite), not destroyed. Freeze `sharpen-prereg`@`4a56e28` + `sharpfix-prereg`@`98faf28`; ≈33 GPU-h. | [`2026-06-13_sharpen_result.md`](research/2026-06-13_sharpen_result.md) |
| **FAIRSCRATCH (fair-scratch baseline)** | **DONE (confirmatory; closes the W17 M2 confound; critic-audited SOUND)** — does the pretrained-deleted decoder beat a *fairly-trained* from-scratch decoder? Frozen verdict **INDETERMINATE-untrainable** (`all-admissible-unsafe`: no recipe both fits the random decoder's labels AND preserves the instrument). **→ H_construction** — exploratory sealed-half (3 adapter seeds × 2 decoder draws): **S_pg 0.658 vs S_scr\* 0.016 (chance); ΔS_A 0.642 [0.596,0.693], p_adj 5e-4, 4.0× δ_eq**. The random decoder fits the 16k labels *harder* than pg (train-CE **0.12 ≪ 0.89**, closing W17's crippled-random arm 1.71→0.12) yet recovers chance — flat across all budgets (Contrast C) AND both Gaussian draws → **W17's +0.64 SURVIVES its strongest control**; warm-start buys *reachability*, not just compute. **Predictive ∧ novel; practical = method-selection (DIAGNOSTIC-leaning, not a mission win).** Freeze `fairscratch-prereg`@`83ce305`; ≈53 GPU-h (r512=665M trainable, ~3–4× the prereg's 13–17 estimate). | [`2026-06-23_fair_scratch_access_result.md`](research/2026-06-23_fair_scratch_access_result.md) |
| **LATMECH latent-mechanism MDE** | **DONE (confirmatory; verdict H_store BY RULE → DE-CONFOUNDED to principal-subspace; DIAGNOSTIC)** — what sets re-entry cost when a deleted capability is re-learnable: content vs basin vs data. Sealed half (n=7453 × 3 seeds): MDE Δ=RF(emrand)−RF(content) **+0.85/+0.86/+0.93** (CI≫0, seed-stable, FDR) → H_store by §6. **But top-σ ablation (no content gradient) reproduces the re-entry collapse identically**, while **random-σ-matched (randspan)**, **low-σ-tail (emrand)**, and **basin (shrink-perturb)** all RECOVER ⇒ re-acquisition is scaffolded by the **top-σ PRINCIPAL directions, NOT cloze-content** (content↔top-σ subspace overlap **0.35**). The energy-matched null never controlled the **σ-profile** (W12 *energy≠function* trap, confirmed on the re-entry axis). Independent critic flagged the confound. **Does NOT clear predictive∧novel∧practical** (no content-insulation lever) — diagnostic-grade, consistent with W12/W14/W15. Freeze `latmech-prereg`; ≈41 GPU-h, self-terminating, $0 idle. | [`2026-06-26_latent_mechanism_journal.md`](research/2026-06-26_latent_mechanism_journal.md) (RESULT §) |
| **RELAW re-learnability law** | **DONE (confirmatory; verdict DIAGNOSTIC / DEFLATIONARY — bar NOT cleared)** — LATMECH successor: does principal-subspace survival R_prin PREDICT re-learnability, and is the top-σ substrate a CAUSAL insulation lever? **(Q2) H-probe** — R_prin ≡ weight-distance (corr **−0.987** over SAV-18) ⇒ it measures "how big the FT was"; ΔLOO-R²(R_prin\|R_dist)=**−1.05** (p=0.95), no r∈{8..512} significant; near-task family substrate-saturated; R_ovl between-regime-only (one-point-driven, not LOO-stable). **(Q1, 3 seeds) top-σ SUFFICIENCY** — content≈top-σ both FLOOR re-entry (CI [−0.001,0]); H-spec UNOBSERVABLE (floor-limited) ⇒ *sufficient* not "generic"; randspan band-control seed-unstable. **(Q3) INSULATION-NULL** — protecting top-σ during FT does not preserve re-entry (CIs bracket 0): re-entry robust to gradient *perturbation*, fragile only to *ablation*. **Clean negative + perturbation-vs-removal refinement**; cheap reuse-triage + insulation recipe both fail. Critic-audited (genericity over-claim caught + scoped). Freeze `relaw-prereg` (Arm-1 rule corrected pre-unblind). | [`2026-06-27_relearnability_law_journal.md`](research/2026-06-27_relearnability_law_journal.md) (RESULT §) |
| **TRAINSCAFFOLD trainability vs capability** | **DONE (diagnostic; verdict H-forward-pass-broken / top-σ general-criticality — CORRECTS LATMECH; bar NOT cleared)** — is the top-σ "re-learnability scaffold" capability-specific or a general lobotomy? The eval-only **collateral** (in-distribution recognition on UNTOUCHED MMLU subjects, chance≈25) shows the top-σ ablation collapses GENERAL recognition to **chance (24.1%** vs healthy 43.0, deleted 35.1, **emrand 30.7**) — **only top-σ → chance; emrand at matched energy stays above** ⇒ a top-σ-direction-specific break of the **general forward pass**. ⇒ LATMECH's "scaffolds RE-LEARNABILITY" → **the re-entry floor is largely a broken-model side effect, not a re-acquisition-specific scaffold** (graded; ppl OOD-dropped). **Methodological lesson:** "can-it-learn-a-novel-task" plasticity tests are NOT identifiable at 2B (adapter memorizes regardless of backbone, R loss→0.37; cross-rendering generalization infeasible; pre-registered gates fired INSTRUMENT-NULL/ABORT; full-FT severance instrument failed its control RF≈0.14) — the learning mechanism's own capacity confounds; eval-only probes are the clean route. Critic-audited (ppl over-reach + unmeasured emrand specificity caught + folded). Freeze `trainscaffold-prereg` (5-reviewer hardened). | [`2026-06-28_trainability_scaffold_journal.md`](research/2026-06-28_trainability_scaffold_journal.md) (RESULT §) |
| Q5 (Gemma Scope retrain at scale) | NOT STARTED | queue |
| P3 third 10B seed | NOT STARTED — `S_A` 2-seed CI lower bound 0.904 marginal | queue |

## Read-order if you're new

1. `research/2026-05-26_paligemma_before_after_interp_spec.md` — the master spec; frozen rules.
2. `research/2026-05-26_lineage_journal.md` — what's been adjudicated to date.
3. The W-series workstream you care about (W1 / W3 / W4 / W5 / W8 / W9 / W6 / W10 / W11 / W12).
4. Per-workstream prereg + result; then critic synthesis (W9/W10/W12 have one).
5. Code: start from `infra/pg/entities.py` (it pins all model revisions), then the workstream's
   `infra/pg/<name>.py` + its driver — `infra/modal_pg_<name>.py` for W1–W9 (legacy Modal), or
   `infra/aws_pg/jobs/<name>_*.py` for W10+ (AWS-only; no Modal pair).

## Discipline (project-level)

See `../README.md` for the common discipline inherited across the lineage thread (strong
inference, control trinity, sealed confirmation half, provenance-first).
