

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.
Intended path: `studies/lineage/paligemma2/research/2026-06-29_functional_lens_prereg.md`
(sibling live journal: `2026-06-29_functional_lens_journal.md`; figures `figs/flens_*`; workstream slug
`flens`. Successor to LATLOC → LATABLATE; the FUNCTIONAL-lens turn of the program.)

---

# FLENS — Is the fine-tuning rewrite structured in the network's OWN (feature) basis, or only invisible to our LINEAR one? (Gemma-2)

## §0 Status + provenance
- **Status:** FROZEN pre-registration (frozen 2026-06-29 for execution; freeze commit SHA recorded in the
  journal). Mechanism-DISCOVERY with a confirmatory MDE. No real-contrast data seen at freeze. All thresholds
  (τ_restore, K_small, **δ_lens**, δ_rand, SAE-faithfulness), seeds, the k-grid, and the frozen SAE choice are
  fixed numerically here before the confirmation patch is scored. Discovery/confirmation split inherited from
  LATLOC/LATABLATE. Substrate implemented + weight-free pure-logic dry-run + torch §13 gate green (on-box CPU,
  i-00ff0c00565c0c630) + **adversarially audited pre-freeze (1 BLOCKER + 3 SHOULD-FIX folded)**: the lens claim
  is now gated by a **paired margin CI vs BOTH a raw and a massive-activation-robust whitened SVD control**
  (audit B1), not a bare point compare; the matched-random null is re-billed as a descriptor (S3); confirmation
  VERIFIES the frozen-S sha + SAE path (S2); the cross-study linear baseline is the IN-STUDY last-token SVD
  patch, not LATABLATE's all-position number (S1).
- **AMENDMENT 2026-06-30 (SAE-faithfulness gate re-specified on CONTROL data, pre-contrast — labeled, not
  silent).** The frozen `EV ≥ 0.70` faithfulness gate ABORTED the first discovery run (intact L16 EV = −1.17)
  while the behavioral round-trip MCQ was preserved. A diagnostic (`flens_faith_diag.py`, instances
  i-058…/i-0e58…) verified the cause: the text-trained Gemma Scope SAE is **partially OOD on the PG2
  blank-image MULTIMODAL forward** — on its in-distribution text gemma-2-2b L16 it reconstructs at **EV=+0.55,
  L0≈80** (so the SAE + code are CORRECT, no bug), but the multimodal L16 residual is mean-dominated/OOD-in-
  magnitude → **EV<0 (−0.31 all-pos, −0.99 last-tok)** WHILE the recon stays **directionally faithful
  (cosine 0.85–0.90)** and **preserves the MCQ readout**. EV (variance-normalized) is therefore the WRONG gate
  here. RE-SPECIFIED (no confirmation contrast seen): the gate is **behavioral round-trip MCQ ≥ intact−0.05
  AND directional cosine(intact,recon) ≥ 0.50** (study-aligned + robust); EV is **reported only**. The verdict
  rules (H_sparse/…) are UNCHANGED. **New prominent limitation (§8):** the SAE is OOD on this forward, so a
  POSITIVE (feature-sparse) is informative-by-behavior, but a NULL is ambiguous (un-localizable vs OOD-lens) —
  this bounds the interpretation. Re-frozen at the SHA recorded in the journal.
- **AMENDMENT 2026-06-30b (eval-loop≡mmlu_blankimg gate — near-tie tolerance, pre-confirmation-contrast).**
  The confirmation aborted at the K=0 gate's EXACT per-item equality: the per-item eval loop batches the flat
  sorted-subject list, mmlu_blankimg batches per-subject, so a few NEAR-TIE argmaxes flip at subject
  boundaries on the larger sealed set (it passed EXACTLY on discovery, 0 flips). Relaxed to tolerate ≤2%
  disagreement + ≤0.01 acc-diff AND report the actual counts (a real loop bug flips a large fraction → still
  ABORTS). The patch accuracies + the lens MARGIN are eval-loop-internal → verdict unaffected; floor anchor
  unchanged. A preflight wiring fix, not a verdict-rule change.
- **Truth-first framing (governs this spec).** This study is not aimed at a goal (a reuse win); it aims at the
  most important *true* thing we don't understand, chosen because it can BREAK our own central claim. We do NOT
  assume the mechanism we name ("sparse feature suppression / routing") exists — we test whether ANY current
  functional decomposition localizes the rewrite, and we name, in advance, the outcome where **none does** (a
  mechanism not yet defined in the field). No mission-bar grading; the bar gates only what we finally ASSERT
  (`feedback_truth_is_the_win`).
- **The crack we are attacking (in our OWN edifice).** Every instrument the program (and the field) has used is
  LINEAR — rank (W1), span/energy (W12), top-σ (LATMECH), projection (LATABLATE), R_prin (RELAW), f_perp (W15).
  We ran the Gemma-2 MMLU-MCQ deletion through all of them, found no removable structure, and concluded
  *full-rank · out-of-span · instruments-blind · irreducible · cheap-reuse-dead*. But a transformer computes in
  FEATURES, not subspaces. "No LINEAR structure" may not mean "no structure" — it may mean we have been doing
  linear algebra on a nonlinear machine and reading the residual as a law. This spec puts the linear lens itself
  on trial.
- **Generation firewall:** Gemma-2 ONLY (intact = PG2 decoder reset to base `google/gemma-2-2b`; deleted =
  `google/paligemma2-3b-pt-224`; `diff_harvest.build_before_after`). Gemma Scope SAEs are trained on
  `gemma-2-2b` → this lens is Gemma-2-native; the π0 (Gemma-1) version is Arm C, STAGED (no SAEs there). The
  `assert_generation_layers(...) == 26` gate is reused.
- **Provenance rule:** every number cites run id + S3 path + SHA + the pinned SAE `SAEChoice`. Floor (deleted
  MCQ), intact ceiling, and the LATLOC all-patch recoverable ceiling are recomputed on the SAME items at
  analysis time — never quoted from prose. No local GPU; all compute via `pg`.

---

## §1 Mission tie-in, question, competing hypotheses, falsification table

### 1.1 Mission tie-in
Program mission: understand what fine-tuning preserves vs changes, and the **mechanism**. We have a tidy
unifying model (representation preserved / computation rewritten / rewrite is full-rank-out-of-span /
instruments-blind / reuse irreducible). Per the creed, a unification earns the HARDEST scrutiny, not a victory
lap (premature unification is this house's named failure mode). This study is the hardest available attack on
its load-bearing leg (instruments-blind → irreducible), by swapping ONLY the lens — linear subspaces → the SAE
feature basis the network actually uses — and asking whether the rewrite that is structureless under the first
is structured under the second.

### 1.2 The question
At the LATLOC locus (L16/26), under a Gemma Scope SAE (the network's own learned feature basis): is the
(deleted − intact) change **sparse / structured** — i.e. does setting a SMALL set of SAE features to their
intact values restore MMLU-MCQ — where the equal-budget LINEAR (SVD-direction) intervention did not (LATABLATE:
RF≈0 at every k≤32; sealed RF(k=2)=−0.002)? And which mechanism does the answer reveal: **feature
SUPPRESSION** (the deletion silenced a sparse set of present-in-base features), **feature CORRUPTION** (it added
a sparse set of disabling features), **feature OVERWRITE** (the features are gone), or **functional
irreducibility** (features present, yet no sparse feature account restores — a change no current decomposition
localizes)?

### 1.3 Why this is the diamond (true · unanswered · mission-central · answerable-by-us)
- TRUE-or-false-decidably: a sparse feature patch either restores or it doesn't — behavior is the arbiter.
- UNANSWERED: our W4/W9 established "no NEW features" (emergent_frac=0; diff-SAE KL-faithful) — the dictionary
  is preserved — but whether the DELETION is sparse WITHIN that preserved dictionary, or un-feature-localizable,
  is open (and, as far as we will verify at the claim level, §12, open in the field for a real fine-tuning
  deletion).
- MISSION-CENTRAL: it directly adjudicates "instruments-blind → irreducible." If sparse-in-features, that claim
  was lens-dependent; if not, irreducibility deepens from "linear tools fail" to "the network's own basis fails
  too" — a stronger, stranger fact.
- ANSWERABLE-BY-US: the SAE lens already exists and is validated (`infra/pg/gemma_scope.py`, used by W4/W9/C5);
  the patch/RF/k-sweep/discovery-confirmation machinery is LATABLATE's, reused wholesale.

### 1.4 Competing hypotheses (mutually exclusive on the primary readout)
- **H_sparse (the lens was blind):** ∃ small K (≤ K_small) at which setting the top-K (intact−deleted)-differing
  SAE features to intact at L16 gives confirmation RF(K) CI-lower > τ_restore AND beats BOTH the raw and the
  massive-activation-robust (whitened) equal-K SVD-component patch by δ_lens, each with a paired item-bootstrap
  CI-lower > δ_lens. ⇒ the rewrite IS structured in the feature basis AND the advantage is not a high-variance-dim
  artifact; "irreducible" was lens-dependent. Sub-mechanism named by the direction of the differing features
  (suppression if intact>deleted; corruption if deleted>intact).
- **H_overwrite (feature-level erasure):** the top-K differing features are LOST in the deleted model
  (f_deleted ≈ 0 where f_intact large); restoration appears only near full-K (≈ the LATLOC all-patch ceiling),
  small-K fails like LATABLATE. ⇒ the deletion erased features; irreducibility is real at the feature level.
- **H_irreducible (mechanism not yet nameable):** the differing features are PRESENT (not lost) yet no small-K
  feature patch beats random AND the SAE-feature patch ≈ the SVD-component patch at every K. ⇒ neither the
  linear nor the single-feature decomposition localizes the change; it lives in higher-order feature interaction
  / a structure current tools do not name. A novel functional-irreducibility claim — the outcome where the
  mechanism does not yet exist in our vocabulary.
- **H_artifact (boring):** apparent restoration is an SAE artifact (forced basis, reconstruction error, OOD
  steering). Excluded by: the matched-random-K null, the SAE-faithfulness gate (round-trip preserves intact
  MCQ), and behavior-not-reconstruction as the readout (the SVD-patch bridge isolates basis from operation).

### 1.5 Falsification table

| # | Hypothesis | Prediction on the SAE feature-patch RF(K) | Killer (named in advance) |
|---|------------|--------------------------------------------|----------------------------|
| H_sparse | structured in features | ∃ K ≤ K_small: RF(K) CI-lo > τ AND paired CI-lo(RF_feat − RF_svd) > δ_lens for BOTH raw & whitened SVD | margin CI-lo ≤ δ_lens vs EITHER control (incl. the whitened one) at all small K |
| H_overwrite | feature erasure | differing features LOST; RF only near full-K | a small-K patch restores, OR features present-and-sufficient |
| H_irreducible | not nameable | features PRESENT, RF_feat ≈ RF_svd_raw ≈ RF_svd_white at every K | a small-K feature patch beats BOTH SVD controls by δ_lens |
| H_sandbag-only | massive-activation artifact (B1) | RF_feat beats RAW-SVD but NOT whitened-SVD by δ_lens | real beats the WHITENED control too (a robust win) |
| H_artifact | SAE artifact | random-K restores as much as real-K; faithfulness fails | real-K beats random-K under a faithful SAE |

Crucial experiment excluding ≥1: the **SAE-feature patch k-sweep paired against TWO SVD-component patch
k-sweeps (raw + massive-activation-robust whitened)**, on one behavioral readout (MCQ RF) — excludes H_sparse
(if no margin) or excludes H_overwrite/H_irreducible (if a margin over BOTH controls). Pairing SAE vs SVD
isolates *basis* (the lens) from *operation* (patch-to-intact); the whitened control removes the one way a raw
SVD ordering could fake a lens win (a readout-irrelevant high-variance dim), so a surviving margin is the lens.

---

## §2 Estimand (ICH E9) + exact instrument

**Population.** Blank-image MMLU items (gray=128, 224², 5-shot), Gemma-2 PG2 deleted model, last-token (readout)
position at L16. DISCOVERY = `w16_probes.is_grid_subset`; sealed CONFIRMATION = `is_confirmation` (the LATLOC/
LATABLATE split; disjoint).

**Contrast (primary).** MCQ **RF(K) = (acc_patch(K) − floor)/(intact − floor)**, where `acc_patch(K)` = deleted
MMLU-MCQ accuracy with a live last-token L16 intervention that sets the top-K (intact−deleted)-differing SAE
features to their intact per-item values: residual ← x_del + (f_int[S] − f_del[S]) · W_dec[S], |S|=K. S and K
frozen on discovery (the LATABLATE bank/load-frozen pattern, audit B1/S2). The LENS adjudicator: the paired
item-bootstrap CI of **RF_feature(K) − RF_svd(K)** against TWO **SVD-component patch** controls — RAW (top-K SVD
of (deleted−intact)→intact) AND **WHITENED** (per-dim-standardized SVD; massive-activation-robust, audit B1) —
both the SAME patch-to-intact operation, differing only in basis. Descriptor contrast: the matched-random-K
feature null (gates "any-K-features" in the distributed regime only, audit S3). Floor = deleted MCQ (K=0);
intact = intact MCQ; K=full = the SAE-representable recoverable ceiling; all recomputed on the SAME items, paired.

**Variable.** `mmlu_blankimg` accuracy under the live feature-patch hook at L16; RF over the frozen K-grid; the
minimal restoring K*; the per-feature **survival/direction** statistic (suppressed: f_int>f_del vs corrupting:
f_del>f_int); the SAE fidelity (explained_variance, round-trip MCQ).

**Intercurrent events & handling.**
- *SAE reconstruction error* → the SAE-faithfulness preflight gate (intact round-trip preserves MCQ); the patch
  changes only the K representable features and keeps the deleted model's own residual error term (no double
  counting).
- *Steering OOD* → matched-random-K null bounds any generic OOD effect.
- *Discovery→confirmation leakage* → S, K* frozen on discovery; loaded unchanged on the sealed half.
- *Lens vs operation confound* → the SVD-component patch (same operation, different basis) isolates the lens.

**Summary measure (with CI).** Confirmation RF(K*) with item-bootstrap 95% CI + margin over matched-random; the
full RF(K) curve (real + random-band + shuffle + SVD-patch + ceiling); K*; the suppressed/corrupting fraction;
the SAE fidelity numbers.

**Exact instrument (NEW vs REUSED).**
- **REUSED — SAE lens:** `infra/pg/gemma_scope.py` (verified 2026-06-29) — `JumpReLUSAE` (`encode`/`decode`,
  `from_repo`), `SAEChoice`/`list_residual_saes`/`pick_mid_residual_sae`, `ResidualHarvest` (post-block residual
  hook = the SAE site = the LATLOC/LATABLATE locus), `explained_variance`/`fvu`/`mean_l0`. The pinned SAE is the
  L16 width-16k residual SAE (canonical L0); the exact `SAEChoice` is resolved by `list_residual_saes` and
  frozen at preflight (provenance).
- **REUSED — loader / firewall / eval / split / RF:** `build_before_after(attn_impl="eager")`;
  `latloc_cell.assert_generation_layers(.,26)` + `_capture`; `text_eval.mmlu_blankimg`; `w16_probes.is_grid_subset`/
  `is_confirmation`; `latablate.rf`/`bootstrap_rf`/`is_orthonormal`; the LATABLATE harvest-pair +
  k-sweep + bank/load-frozen-operator + discovery/confirmation driver structure.
- **NEW — `FeaturePatchHook`:** a forward hook at L16 that ADDS the decoder-space delta of K frozen features at
  the last token: `h[:,-1] ← h[:,-1] + (f_int[S]−f_del[S]) @ W_dec[S]` (per item, precomputed). The additive,
  feature-defined cousin of `AblateHook`'s projection; shape-checked, fail-loud; fp32 then cast (audit B2).
- **NEW — feature-difference attribution:** top-K SAE features by mean |f_int − f_del| over discovery (the
  feature analog of LATABLATE's top-K SVD of (deleted−intact)); the suppressed/corrupting split.
- **NEW — SVD-component patch** (basis control) + matched-random-K / shuffle nulls + the driver
  (`infra/aws_pg/jobs/flens_cell.py`) + the complete-sweep figure (§10).

---

## §3 Design (the MDE; what each piece adds; the staged arms)

### 3.1 Arm A — the functional-lens MDE (confirmatory; one person; reused infra)
1. **Preflight gates:** `build_before_after` (eager) + firewall 26; reproduce deleted/intact MCQ floor/ceiling
   on the pinned bucket; **SAE-faithfulness:** SAE round-trip of the intact L16 residual preserves MCQ within
   tol AND explained_variance ≥ EV_min (else ABORT — the lens is too lossy at this locus to trust).
2. **Harvest (discovery):** `_capture` L16 last-token residual from BOTH models on discovery items (row-aligned);
   `JumpReLUSAE.encode` → f_int, f_del per item. Bank.
3. **Attribute + freeze:** S = top-K_max features by mean |f_int − f_del|; record the suppressed/corrupting split;
   bank S (the LATABLATE B1 freeze). 
4. **k-sweep (discovery):** for K in the grid, RF(K) for: real top-K patch, matched-random-K (5 seeds), shuffle
   (5 seeds), and the SVD-component patch (basis control). Pick the minimal K* with discovery RF ≥ τ_restore AND
   beats random by δ_rand. Freeze S, K*.
5. **Confirmation (once):** load frozen S, K*; RF(K*) CI on the sealed half = headline; equal-K random null;
   the suppressed/corrupting fraction on the sealed half.

What each piece adds: the real RF(K) curve tests sparsity-in-features; matched-random-K excludes "any K features
restore"; the SVD-component patch isolates *lens* from *operation* (the LATABLATE↔LATLOC bridge); the
suppressed/corrupting split NAMES the mechanism; the SAE-faithfulness gate keeps the lens honest. Opposite
predictions on one readout: small-K-restores-beating-random-and-SVD (H_sparse) vs no-small-K / ≈random / ≈SVD
(H_overwrite / H_irreducible).

### 3.2 Arm B — is reuse-death a property of fine-tuning, or of FULL fine-tuning? (STAGED, parallel)
Run our OWN controlled MMLU deletion via **full-FT vs LoRA** at matched deletion strength (the W17/SHARP/
`relearn` infra), then apply the Arm-A feature-lens + the LATABLATE projector to each. MDE: does a LoRA-induced
deletion become **sparse/removable** (in features and/or linearly) where the matched full-FT one is not? If yes,
"irreducible" is a TRAINING CHOICE, not a property of fine-tuning — the field's pessimism is self-inflicted.
Staged AFTER Arm A validates the feature-lens method (own MDE, own freeze; not scored here).

### 3.3 Arm C — the deployed VLA: overwritten, or unaddressed? (STAGED, harder)
RFP showed π0's text faculty is totally gone (reading + recall together). Is the knowledge physically
overwritten or present-but-unaddressed? The feature-lens on the policy backbone. BLOCKED on Gemma-1 having no
Gemma Scope SAEs → requires either a π0-native SAE (train/borrow) or a non-SAE functional probe; STAGED as a
follow-on once Arm A's method is validated. Firewall: Gemma-1, verdict-level comparison to Arm A only.

> Simplicity (CLAUDE.md): the **MDE is Arm A**; B and C are corroboration/extension with their own future
> freezes. Nothing here runs B or C.

---

## §4 Data — split, parity, contamination
- **Manifest.** MMLU 5-shot blank-image (gray=128, 224²) MCQ (`mmlu_blankimg`); item universe = LATLOC's
  (`is_grid_subset` discovery; `is_confirmation` sealed), reproduced at preflight. The pinned SAE `SAEChoice`
  (repo `google/gemma-scope-2b-pt-res`, layer 16, width 16k, canonical L0) + the full-manifest `sha256` banked
  to `results/flens/metrics.json` at preflight.
- **Split.** S, K* estimated/frozen on DISCOVERY; tested ONCE on sealed CONFIRMATION (disjoint by construction).
- **Forward parity.** Both models PaliGemma2, bf16, **eager**, `.eval()`, blank-image, identical 5-shot order;
  decoder-only difference. The SAE is the SAME params applied to both residuals (the survival test is precisely
  whether base-trained feature detectors fire on the fine-tuned model).
- **Contamination.** RF on held-out confirmation; random/shuffle seeds disjoint from any split seed.

---

## §5 Controls (each gating a specific claim)

> **The control trinity, post-audit (B1/S3).** The LENS claim ("feature basis beats the linear basis")
> is gated by the **paired margin CI of RF_feature − RF_svd against BOTH a raw and a massive-activation-
> robust (whitened) SVD control** — never a bare point comparison. The matched-random null is re-billed:
> it gates "any-K-features" only in the distributed regime (in the sparse regime it is near-vacuous,
> since random active features barely differ → ~0 patch). So the random null is a **reported descriptor**,
> and the two SVD-margin CIs are the lens adjudicator.

| Control | Gates which claim | Construction |
|---------|-------------------|--------------|
| **SVD-component patch — RAW (linear basis control)** | "the LENS matters, not the operation" | top-K SVD of (deleted−intact) set to intact, SAME patch-to-intact op; lens gate is RF_feat − RF_svd_raw CI-lo > δ_lens |
| **SVD-component patch — WHITENED (massive-activation-robust)** | "the lens win is not a high-variance-dim artifact" | per-dim-standardize the residual before the SVD (downweights massive-activation dims); lens gate is RF_feat − RF_svd_white CI-lo > δ_lens too |
| **SAE-faithfulness gate** | "the feature basis is trustworthy at L16" | intact round-trip preserves MCQ within tol AND explained_variance ≥ EV_min; else ABORT |
| Matched-random-K feature null (DESCRIPTOR) | "any-K-features" — gates only the distributed regime | patch K random active (∖S) features to intact, 5 seeds; reported, NOT the lens gate (S3) |
| Positive control (intact) | "the chosen features are causal at all" | in the INTACT model, zeroing the top-K differing features must DROP MCQ |
| Shuffle-item null | generic-vs-item-specific characterization (NOT a gate) | a different item's delta (cyclic-shift derangement); restores iff generic |
| Deleted floor (K=0) / intact ceiling | RF anchors 0 / 1 | unpatched deleted / intact MCQ |
| K=full recoverable ceiling | the SAE-representable restoration ceiling | all features → intact ((f_int−f_del)@W_dec) |
| Suppressed-vs-corrupting split | NAMES the mechanism | sign of (f_int − f_del) over S |
| Sealed confirmation + frozen-S sha/SAE-path verify (B1) | restoration is generalization; freeze integrity | sealed half; confirmation asserts loaded S sha + SAE rel_path == discovery |

---

## §6 Metrics + frozen decision rules (numeric, fixed here)
- **Primary:** RF(K) = (acc_patch(K) − floor)/(intact − floor), sealed, blank-image MCQ; floor/intact recomputed @ SHA.
- **Frozen thresholds:**
  - **τ_restore = 0.50** (recover ≥ half the deleted→intact gap; = LATABLATE, for comparability).
  - **K_small = 64** — the "sparse in the feature basis" claim requires K* ≤ 64 ≪ d_sae = 16384 (≈ the per-token
    active-feature count; a handful of features, not a fraction of the dictionary).
  - **δ_lens = 0.20 (THE LENS GATE, audit B1)** — the paired item-bootstrap CI-lower of RF_feature(K*) − RF_svd(K*)
    must exceed this, for BOTH the raw AND the whitened SVD control. This is the only conjunct isolating
    "feature basis beats linear basis," so it carries a margin + CI, not a bare point compare.
  - **δ_rand = 0.20** — real RF(K*) − matched-random null; a REPORTED descriptor (gates only the distributed
    regime; near-vacuous in the sparse regime), NOT the lens gate (audit S3).
  - **K-grid (frozen):** {0,1,2,4,8,16,32,64,128,256,full}. **n_seeds = 5** random {301–305}, shuffle {401–405};
    bootstrap_seed 7; 10⁴ item bootstraps (paired resample for the margin CI).
  - **SAE-faithfulness (GATE, amended 2026-06-30 — see §0):** intact round-trip MCQ ≥ intact_MCQ − 0.05
    AND directional cosine(intact_last, SAE-recon) ≥ 0.50. (Was `EV ≥ 0.70`; EV is OOD-sensitive on the
    multimodal forward → demoted to a REPORTED diagnostic. Both gates are robust + study-aligned.)
  - **Pinned SAE:** L16, width 16k, canonical L0 — exact `SAEChoice` from `list_residual_saes`, banked at preflight;
    confirmation VERIFIES the loaded S sha + SAE rel_path == discovery (B1 freeze integrity, not re-derivation).
- **Discovery vs confirmation:** S, K*, the curves, the suppressed/corrupting split are DISCOVERY descriptors;
  the headline is the single confirmation RF(K*) CI + the two lens-margin CIs (vs raw + whitened SVD).
- **Verdicts:**
  - **H_sparse (lens beats the linear basis):** confirmation RF(K*) CI-lo > 0.50 AND K* ≤ 64 AND the paired
    CI-lo of (RF_feature(K*) − RF_svd_raw(K*)) > 0.20 AND the paired CI-lo of (RF_feature(K*) − RF_svd_white(K*))
    > 0.20. → the rewrite is sparse in the feature basis AND the advantage is not a high-variance-dim artifact;
    name suppression vs corruption from the split. (The behavioral arbiter — restoration — does not depend on the
    SAE being a "correct" basis, only on the patch moving MCQ MORE than the best linear patch.)
  - **H_overwrite:** S features LOST (f_del ≈ 0) and RF crosses τ only near K=full. → feature-level erasure.
  - **H_irreducible:** S features PRESENT and RF_feature ≈ RF_svd_raw ≈ RF_svd_white across the grid (no lens
    margin) AND no K ≤ 64 reaches τ beating random. → no current decomposition (feature OR linear) localizes it —
    a novel functional-irreducibility (report as the headline if it lands).
  - **H_sandbag-only (NEW, audit B1):** RF_feature > RF_svd_raw by δ_lens BUT NOT > RF_svd_white → the apparent
    lens win was a massive-activation artifact the robust control catches; report as "no genuine lens advantage."
  - **H_artifact / uninterpretable** reported as a full result if random ≈ real or the faithfulness gate fails.
- **Headline = confirmation RF(K*) CI on sealed items + the two lens-margin CIs (raw + whitened) + the named mechanism.**

---

## §7 Statistical analysis plan
- **Bootstrap CIs:** item-level (10⁴, seed 7) for RF(K) at every K and the real−random margin.
- **Effect-vs-null:** restoration is RF(K) vs the descriptor random null at matched K (never RF vs zero); the
  LENS claim is the **paired item-bootstrap CI of RF_feature(K) − RF_svd(K) > δ_lens for BOTH the raw and the
  whitened control** — a paired margin with a CI, not a point compare (audit B1).
- **Dose-response:** RF(K) monotonicity across the grid (a single dip is a flag, not a result — a DISCOVERY
  descriptor for §11, not a hard verdict conjunct, per the LATABLATE S1 correction).
- **Multiplicity:** feature attribution is on discovery; one promoted K* tested once on confirmation; FDR over
  the per-feature causal tests in the positive control.
- **Stability:** random/shuffle nulls over 5 seeds (mean ± sd); RF(K*) stability across discovery subsamples;
  robustness to a second SAE width / L0 (reported, not gating).
- **Report:** value ± stat (bootstrap CI) ± syst (seed sd of the null + SAE-choice sensitivity).

---

## §8 Threats-to-validity budget

| # | Threat | Effect | Mitigation |
|---|--------|--------|------------|
| 1 | SAE is a FORCED basis (imposes structure that isn't the model's) | false H_sparse / false H_irreducible | behavior is the arbiter (patch must move MCQ); matched-random-K null; SVD-patch basis control; SAE-faithfulness gate |
| 2 | SAE too lossy at L16 (reconstruction error swamps the signal) | uninterpretable | faithfulness gate = round-trip MCQ + cosine≥0.50 (amended 2026-06-30, §0); ABORT if failed; report EV + cosine |
| 2b | **SAE OOD on the PG2 MULTIMODAL forward (VERIFIED, amended §0)** — text-trained Gemma Scope SAE: in-dist text EV=+0.55 → blank-image multimodal EV<0 (mean-dominated) though cosine≈0.85-0.90 + readout preserved | a NULL is ambiguous: un-localizable vs OOD-lens | **PROMINENT LIMITATION**: a POSITIVE (feature-sparse beating both SVD controls) is informative-by-behavior; a NULL is reported WITH the OOD bound, not as clean "irreducible". Text-native re-lens is a STAGED follow-on |
| 3 | Base-trained SAE is OOD on the fine-tuned (deleted) model | mis-encoded f_del | this OOD IS the survival measurement; report f_del activity + deleted-side EV; cf. the multimodal OOD (2b) which affects BOTH sides equally |
| 4 | Patch sets only representable features (error term carried) → ceiling < intact | RF<1 even if sparse | K=full ≈ LATLOC patch is the recoverable ceiling; RF judged vs τ + random + SVD, not vs 1 |
| 5 | Item-specific patch needs the intact model → NOT a deployable fix | over-read as "reuse win" | this is a DIAGNOSTIC (LATLOC-class), not a deployable fix (LATABLATE-class); input-independence is a separate follow-on, not claimed here |
| 6 | Lens vs operation confound (patch-to-intact ≠ project-out) | mis-attribute to the lens | the SVD-component patch uses the SAME operation; the lens claim is the paired CI of RF_SAE − RF_SVD at matched K |
| 6b | **Massive-activation SANDBAG (audit B1)** — a readout-irrelevant high-variance Gemma-2 dim dominates the SVD of (deleted−intact), so RAW-SVD wastes its budget → a SPURIOUS lens win | false H_sparse | the WHITENED SVD control (per-dim std before the SVD) is robust to it; H_sparse requires beating the whitened control too, by δ_lens with a paired CI |
| 6c | **Cross-study basis mismatch (audit S1)** — LATABLATE's null was ALL-position; FLENS patches LAST-token only | over-read as "overturning LATABLATE" | the operative linear baseline is the IN-STUDY last-token SVD patch (matched to the feature patch); LATABLATE is motivation/context, not the gate |
| 7 | Discovery→confirmation leakage | inflated RF | S, K* frozen on discovery; confirmation VERIFIES the loaded S sha + SAE rel_path == discovery (B1/S2), not just shape |
| 8 | bf16 cancellation in the decoder-space add | biased real−svd | fp32 patch arithmetic, cast back (B2) |
| 9 | Baked baselines / bucket drift | floor/ceiling flip RF | recompute floor/intact/recoverable-ceiling on the SAME items @ SHA |
| 10 | "no current mechanism" is unfalsifiable hand-waving | empty H_irreducible | H_irreducible is only declared when features are PRESENT (positive control fires) AND RF_feature ≈ RF_svd_raw ≈ RF_svd_white across the whole grid — a concrete, pre-named pattern, not a residual |

---

## §9 Blind protocol + execution runbook
Outcome-blind: the §11 grid is filled BEFORE confirmation; thresholds + SAE choice frozen here; confirmation
unblinded ONCE; no post-unblind rule swap (`feedback_no_post_unblind_rule_swap`); the independence firewall
(never import a cross-study number as a threshold).

Runbook (own worktree `../ntm-frozen-gemma-flens`; preflight first):
1. **Fail-fast preflight:** eager loader + firewall 26; reproduce deleted/intact MCQ floor/ceiling; pin + bank
   the SAE `SAEChoice`; **SAE-faithfulness gate** (intact round-trip MCQ + EV_min) — ABORT on failure.
2. **Weight-free dry-run (§13)** green (SAE encode/decode + feature-patch algebra on tiny tensors).
3. **Discovery:** harvest L16 last-token residuals (both models) → SAE-encode → f_int,f_del; attribute S; bank
   S; k-sweep real + random(5) + shuffle(5) + SVD-patch → RF(K); pick K*; freeze.
4. **Confirmation (once):** load frozen S, K*; feature-patch on the sealed half → RF(K*) CI = headline; equal-K
   random null; suppressed/corrupting split.
5. Unblind, fill the grid, regenerate figures from final JSONs.

Launch (two SEQUENTIAL single-GPU pg runs; G-quota serial; distinct `--s3-prefix`): discovery
`pg run infra.aws_pg.jobs.flens_cell --s3-prefix results/flens_disc --args="--eval-split discovery"
--type p5.4xlarge,g6e.8xlarge`; then confirmation `--s3-prefix results/flens_confirm
--args="--eval-split confirmation --headline-k <K*> --frozen-s-prefix results/flens_disc"`. Fail-loud; fp32
patch (B2); confirmation LOADS the frozen S (B1).

---

## §10 Artifacts, logs, figure suite
All under `studies/lineage/paligemma2/research/`; figs `figs/flens_*`; live journal
`2026-06-29_functional_lens_journal.md`; results JSON `results/flens/`.

| Figure | Backs | Number + CI + null |
|--------|-------|--------------------|
| **F1 — COMPLETE K-SWEEP (mandated full-sweep viz, `feedback_complete_sweep_visualization`)** | feature-sparsity vs the linear basis | **every K**: deleted-floor (RF=0), intact ceiling (RF=1), K=full recoverable ceiling, **real SAE-feature RF(K) + CI**, **matched-random-K band (5-seed mean±sd)**, **shuffle null**, **BOTH SVD-component-patch curves (raw + whitened — the linear basis controls)**, K* marker, δ_lens margin. No K hidden, no component dropped. |
| F2 — SAE fidelity at L16 | the lens is trustworthy | explained_variance + intact round-trip MCQ vs the gate; deleted-side EV |
| F3 — feature survival / direction | the mechanism | per-feature (f_int, f_del) for the top-K: suppressed (int>del) vs corrupting (del>int); fraction split |
| F4 — confirmation headline (2-panel) | the verdict | LEFT: RF(K*) for feature vs raw-SVD vs whitened-SVD vs random; RIGHT: the LENS GATE — paired CI of RF_feat − RF_svd (both controls) vs δ_lens |

Each caption: run id · S3 path · SHA · pinned `SAEChoice` · DISCOVERY/CONFIRMATORY tag. PNG (review) + PDF
(paper), colourblind-safe, `bbox_inches="tight"`.

---

## §11 Pre-registered prediction grid (fill before unblinding)

| Cell | H_sparse | H_overwrite | H_irreducible | H_sandbag-only | Observed | Verdict |
|------|----------|-------------|---------------|----------------|----------|---------|
| minimal K* (disc RF ≥ τ) | ≤ 64 | > 64 / only full | none | (≤64, but…) | _____ | _____ |
| confirmation RF(K*) CI-lo vs τ=0.50 | > 0.50 | ≤ 0.50 (until full) | ≤ 0.50 | > 0.50 | _____ | _____ |
| **lens margin vs RAW-SVD: paired CI-lo vs δ_lens=0.20** | > 0.20 | ≤ 0.20 | ≤ 0.20 | > 0.20 | _____ | _____ |
| **lens margin vs WHITENED-SVD: paired CI-lo vs δ_lens=0.20** | > 0.20 | ≤ 0.20 | ≤ 0.20 | **≤ 0.20** | _____ | _____ |
| top-K feature survival | present (mostly suppressed or corrupting) | LOST (f_del≈0) | present | present | _____ | _____ |
| RF(K) − random (descriptor) vs δ_rand | > 0.20 | ≤ 0.20 | ≤ 0.20 | > 0.20 | _____ | _____ |
| RF(K) dose-response (descriptor) | monotone, saturates small-K | rises only near full | flat ≈ both SVD | monotone | _____ | _____ |
| SAE faithfulness GATE (round-trip MCQ + cosine; EV reported, §0 amend) | ≥ gate | ≥ gate | ≥ gate | ≥ gate | _____ | pass/ABORT |

---

## §12 Compute budget + references
- **Compute:** one L16 last-token harvest (both models, discovery) + SAE-encode (CPU-cheap) + a K-grid
  (~11 points) × (real + 5 random + 5 shuffle + SVD-patch) `mmlu_blankimg` evals on discovery, then a single
  confirmation eval at K* + the random null + the split. Single-GPU (`p5.4xlarge` H100 first, `g6e.8xlarge` L40S
  fallback). The SAE forward is a couple of matmuls; the cost is the eval k-sweep (LATABLATE-class). GPU-h only.
- **References — INTERNAL (recompute, don't quote):** LATLOC `2026-06-28_latent_locus_result.md` (the L16 locus
  + the all-patch ceiling); LATABLATE `2026-06-29_latloc_ablate_result.md` (the linear-lens null this attacks);
  W4/W9 (`2026-05-30_w6_ptmix_result.md` neighbourhood / `2026-05-29_w9_diffsae_result.md`: no-new-features —
  the dictionary is preserved). Infra: `infra/pg/gemma_scope.py`, `infra/aws_pg/jobs/latablate_cell.py`,
  `infra/pg/{latablate,text_eval,w16_probes,diff_harvest}.py`.
- **References — EXTERNAL (cite-verify GATE, `feedback_cite_verify_gate`):** before asserting novelty, verify at
  the CLAIM level (not just arXiv-id) the landscape we are distinct from — Gemma Scope (the SAE suite we use);
  the dictionary-learning / SAE feature literature; knowledge-editing (ROME/MEMIT); feature-steering; and the
  "fine-tuning is elicitation / superficial alignment" debate. Tag each predicted-by vs consistent-with; record
  the supporting quote. No external citation enters the result doc unverified. (As of freeze: the specific
  causal sparse-feature-patch dissociation of a real fine-tuning deletion is, pending that pass, treated as
  OPEN — not asserted novel until verified.)

---

## §13 Reuse ledger (NEW vs REUSED) + weight-free dry-run

**REUSED (verified against the tree 2026-06-29 — line-checked at freeze):**
- `infra/pg/gemma_scope.py`: `JumpReLUSAE.encode`/`decode`/`from_repo`, `SAEChoice`/`list_residual_saes`/
  `pick_mid_residual_sae`, `explained_variance`/`fvu`/`mean_l0`, `resolve_gemma2_layers` (L16 width-16k SAE
  confirmed present: `layer_16/width_16k/average_l0_78`).
- `build_before_after(attn_impl="eager")`; `assert_generation_layers` + `_capture` + `build_confirmation_items`
  (`latloc_cell.py`); `harvest_pair` + `_paired` (`latablate_cell.py`).
- `mmlu_blankimg` (`text_eval.py`); `is_grid_subset`/`is_confirmation` (`w16_probes.py`).
- `rf`/`rf_from_items`/`bootstrap_rf`/`minimal_k`/`real_beats_random`/`is_monotone_nondecreasing`/
  `estimate_disabling_subspace`/`is_orthonormal` (`latablate.py`); the LATABLATE bank/load-frozen-operator +
  k-sweep + discovery/confirmation driver structure (`latablate_cell.py`).

**NEW (built + validated):**
- **`FeaturePatchHook`** (`flens_cell.py`) — per-item last-token L16 hook adding the decoder-space delta of K
  frozen features: `h[:,-1] += (f_int[S]−f_del[S]) @ W_dec[S]`; fp32 then cast (B2); shape-checked; RAISES.
- **`eval_letter_under_patch`** (`flens_cell.py`) — per-item-patched MCQ eval; gated to reproduce `mmlu_blankimg`
  at K=0 (the eval-loop ≡ canonical-readout preflight equality assert).
- **`feature_difference_attribution`** + `direction_split` (suppressed/corrupting) + `active_feature_pool`.
- **Delta builders** (`flens.py`): `feature_patch_delta`, `full_patch_delta`, `svd_patch_delta(...,scale=)` (raw
  + **WHITENED massive-activation-robust control**, audit B1), `shuffle_deltas` (cyclic-shift derangement, N2).
- **`bootstrap_rf_difference`** (`flens.py`) — the paired item-bootstrap CI of RF_feature − RF_svd (the LENS
  GATE vs δ_lens, audit B1).
- **`sae_faithfulness`** gate (EV + round-trip MCQ; deleted-side EV, N4); **B1/S2** confirmation verifies frozen-S
  sha + SAE rel_path == discovery; the discovery/confirmation driver in `infra/aws_pg/jobs/flens_cell.py`.
- **Figures** (`flens_figures.py`): F1 complete sweep (both SVD controls) + F2 fidelity + F3 survival + F4 2-panel
  headline (the lens-gate CIs).

**Weight-free dry-run (no model/GPU; before freeze):**
1. **SAE algebra on a tiny synthetic JumpReLU:** encode→decode round-trips; the feature patch sets EXACTLY the K
   target features (decode(f with S replaced) − decode(f) == (Δf[S]) @ W_dec[S]); the error term is carried
   (patch changes only representable features); K=0 is identity (floor); K=full reproduces the intact
   reconstruction. Shape-mismatch RAISES.
2. **Sparsity separation on a planted synthetic:** where the (intact−deleted) difference lives in r planted
   features, RF jumps at K=r for the real top-K and stays ~0 for matched-random-K; a difference spread across
   many features gives no small-K restore (real ≈ random) — calibrating that the design separates H_sparse from
   H_overwrite/H_irreducible.
3. **Nulls + the SANDBAG (audit B1):** matched-random-K and the cyclic-shift shuffle return valid feature sets;
   on the planted **sandbag** synthetic (a disabling feature + a high-variance readout-irrelevant axis-aligned
   junk coordinate) the RAW SVD-patch is FOOLED (fails) while the **WHITENED** SVD-patch CATCHES it (restores) —
   so the lens verdict (beat BOTH controls by δ_lens) correctly does NOT fire on a massive-activation artifact.
4. **RF math + the lens-margin CI:** `rf` returns 0 at floor, 1 at intact; `bootstrap_rf` CI brackets;
   `bootstrap_rf_difference` brackets a known RF_feature − RF_svd margin and its CI-lo gates δ_lens correctly
   (a genuine 0.5 margin clears δ_lens; equal arms → CI includes 0). **All 9 checks pass (local + on-box torch).**

---

## Definition of done (self-check)
Decision named (which mechanism the deletion is, including "none currently nameable") with distinct readings
(§1.2, §6); hypotheses make OPPOSITE predictions on ONE behavioral readout — RF_SAE small-K vs random vs SVD
(§1.4–1.5); the boring H_artifact named + closed by random-K + SVD-patch + faithfulness gate (§5, §8); simple
MDE named (Arm A k-sweep, §3) with B/C STAGED, NEW glue honestly tagged (§2, §13); pre-mortem folded (§8);
estimand 5 attrs + CI (§2); falsification table (§1.5); ALL thresholds numeric + frozen — τ_restore=0.50,
K_small=64, δ_rand=0.20, K-grid, seeds, SAE faithfulness, the pinned SAEChoice (§6); discovery/confirmation
split, S & K* frozen on discovery + LOADED on confirmation (§4, §6, B1); outcome-blind grid (§11); each claim
has its null + ceiling (§5); full-manifest + SAE seal (§4); no baked baselines — floor/intact/LATLOC-ceiling
recomputed @ SHA (§0, §5); novelty gated by the cite-verify pass, not asserted unverified (§12); behavior is the
arbiter so the SAE-as-forced-basis threat cannot manufacture a result (§8 row 1); causal claim gated by
matched-random + monotone dose-response (§7); code surface verified — SAE lens REUSED, FeaturePatchHook NEW,
ledger line-verified (§2, §13); **weight-free dry-run proves the SAE/patch algebra before freeze (§13)**; the
COMPLETE k-sweep visualization is a first-class mandated figure (§10 F1); own worktree + preflight-first runbook
(§9); generation firewall Gemma-2-only, π0 STAGED (§0, §3.3); recompute-don't-snapshot (§0); truth-first — the
question attacks our own unification, the bar gates only the final claim, and "no nameable mechanism" is a
pre-named, falsifiable outcome, not a consolation (§0, §1, §8 row 10).
