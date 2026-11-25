# FLENS — live research journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Workstream `flens` (Gemma-2 / PaliGemma2). Companion to the prereg
`2026-06-29_functional_lens_prereg.md` and (on completion) the result doc. Append at every milestone;
predictions logged BEFORE unblinding. Plain register; no mission-bar grading — the question is chosen
because it can BREAK our own unification, and the bar gates only what we finally assert.

---

## 2026-06-29 — the question, and why it attacks us

Every instrument the program (and the field) has pointed at the Gemma-2 MMLU-MCQ deletion is LINEAR:
rank (W1), span/energy (W12), top-σ (LATMECH), projection (LATABLATE), R_prin (RELAW), f_perp (W15).
We ran the deletion through all of them and concluded *full-rank · out-of-span · instruments-blind ·
irreducible · cheap-reuse-dead*. LATABLATE sealed the sharpest version: the L16 deletion is NOT a
low-rank removable LINEAR direction (sealed RF(k=2) = −0.002; recompute from
`2026-06-29_latloc_ablate_result.md`).

But a transformer computes in FEATURES, not subspaces. "No linear structure" may just mean we have been
doing linear algebra on a nonlinear machine and reading the residual as a law. This study puts the LINEAR
LENS ITSELF on trial: swap only the basis — linear subspaces → the Gemma Scope SAE feature basis the
network actually learned — and ask whether the rewrite that is structureless under the first is
structured under the second. It is the hardest available attack on our unification's load-bearing leg
(instruments-blind → irreducible), which is exactly why it is the right thing to run.

The outcome where NO functional decomposition localizes the change (H_irreducible) is named in advance and
is falsifiable — it is declared only when the features are PRESENT (positive control fires) AND the
real-feature patch ≈ random ≈ SVD across the whole sweep. It is not a consolation residual.

## 2026-06-29 — substrate built + validated weight-free

Worktree `../ntm-frozen-gemma-flens`, branch `science/flens` off the latablate HEAD (which carries the
reused latloc/latablate/gemma_scope infra; latablate is not yet on main).

The design collapsed to one idea: **every patch type is a per-item `(n, d_model)` last-token delta**, fed
to a single `FeaturePatchHook` at L16. Real top-K, matched-random-K, item-shuffle, the SVD-component
basis control, the SAE round-trip (faithfulness), and the feature-zeroing positive control differ ONLY in
how the delta is computed — all pure-numpy, weight-free-testable. So the NEW torch surface is just the
hook + one batched eval loop; everything else is arithmetic in `infra/pg/flens.py`.

- `infra/pg/flens.py` — pure-numpy core: frozen thresholds (τ_restore=0.50, K_small=64, δ_rand=0.20,
  K_grid, seeds, EV_MIN=0.70, roundtrip δ=0.05, L_LOCUS=16); `feature_difference_attribution`;
  `feature_patch_delta` / `full_patch_delta` / `svd_patch_delta` / `random_feature_set` /
  `shuffle_deltas` / `active_feature_pool`; reuses `rf`/`bootstrap_rf`/`minimal_k`/`real_beats_random`/
  `estimate_disabling_subspace` from latablate; a lossless mock JumpReLU + `SyntheticFeatureStack` +
  `dry_run()`.
- `infra/aws_pg/jobs/flens_cell.py` — `FeaturePatchHook` (per-item last-token add at L16, fp32 then cast
  — B2), `eval_letter_under_patch` (the per-item-patched MCQ eval), `pin_sae` (asserts the resolved
  Gemma Scope SAE is at L16), `sae_faithfulness` (EV + round-trip MCQ gate, ABORTs on failure),
  `harvest_features` (reuses `harvest_pair`, SAE-encodes), discovery/confirmation driver,
  `dry_run_torch`. Reuses `build_confirmation_items`, `mmlu_blankimg`, `_paired`, the firewall.
- `infra/aws_pg/jobs/flens_figures.py` — F1 complete K-sweep (all components incl. the SVD-component
  basis control), F2 SAE fidelity, F3 feature survival/direction, F4 confirmation headline.

Verified against the live tree before building (not from the spec's narrative): Gemma Scope HAS an L16
width-16k residual SAE (average_l0 ∈ {23,42,78,154,335}); `pick_mid_residual_sae(target_layer=16,
target_l0=70)` resolves to `layer_16/width_16k/average_l0_78` — the lens sits exactly at the
LATLOC/LATABLATE locus. Splits: `is_grid_subset` (≈2006 discovery) / `is_confirmation` (odd-hash sealed),
disjoint.

**Weight-free gates GREEN (local, numpy-only — no torch/model):**
- `flens.dry_run()` — 8 checks pass. The load-bearing one (`lens_isolation`): on a planted synthetic
  where the disabling change is a feature plus high-energy SAE-null-space junk, the SAE-feature patch
  restores RF=1.0 at K=1 while the equal-budget SVD-component patch restores RF=0.0 at every K≤8. The
  design provably separates "the lens matters" from "the operation matters," and separates H_sparse from
  H_distributed (distributed: no small-K real restore, real ≈ random).
- Figures smoke: all 4 × (png+pdf) render from a synthetic JSON; F1 shows every K and every component.
- The eval loop is gated to reproduce `text_eval.mmlu_blankimg` exactly at K=0 (a preflight equality
  assert in the cell) — the per-item patch eval and the floor/intact anchors are then consistent.

## 2026-06-29 — pre-freeze adversarial audit (dispatched)

Per the program's critic-before-belief discipline (latablate was audited for B1/B2 before freeze), an
adversarial methodologist pass over `flens.py` + `flens_cell.py` against the prereg is running before the
freeze — probing per-item alignment, the patch/SVD-control semantics, the faithfulness gate, frozen-S
integrity (B1), fp32 (B2), and epistemic leakage. Freeze waits on it; findings folded here.

Torch §13 gate GREEN on the box (CPU `--no-weights`, instance i-00ff0c00565c0c630, exit=0): the real
`FeaturePatchHook` (last-token add / zero-noop / shape-raises), the torch `JumpReLUSAE.encode` matching
the JumpReLU formula, and `feature_patch_delta` bridging to the real torch SAE decode all pass. So the
pure logic (local numpy) AND the torch hook/SAE (on-box) are both validated pre-freeze.

## 2026-06-29 — audit found a BLOCKER; folded (a win of the process, caught before any GPU spend)

The adversarial pass cleared the per-item alignment crux as "clean and unusually well-guarded," but found
**1 BLOCKER + 3 SHOULD-FIX** — and the blocker was exactly the truth-first catch worth having: the lens
claim (the whole point — "feature basis beats the linear basis") was gated only by a BARE point comparison
`RF_feature > RF_svd`, no CI, no margin, against a SINGLE SVD control that a readout-irrelevant
massive-activation dim could **sandbag** (dominate the variance of (deleted−intact) → raw-SVD wastes its
budget → a spurious lens win). That is the house failure mode (premature unification on an elegant linear
control) hiding inside my own favorite hypothesis. The matched-random null I had billed "load-bearing" is
near-vacuous in the sparse regime, so SVD was the sole, un-quantified adjudicator.

Folded faithfully (the lens claim now has teeth a noise-level gap cannot pass):
- **B1** — added a **whitened SVD-component control** (per-dim std before the SVD → massive-activation-
  robust) and a **paired item-bootstrap CI on RF_feature − RF_svd** (`bootstrap_rf_difference`); froze
  **δ_lens = 0.20**; the verdict now requires the feature patch to beat BOTH the raw AND the whitened SVD
  control by δ_lens with a paired CI-lower. Named a new pre-registered outcome **H_sandbag-only** (beats raw
  but not whitened → the apparent lens win was a massive-activation artifact).
- **S2** — confirmation now VERIFIES the loaded frozen S sha + SAE rel_path == discovery (was shape-only).
- **S3** — the matched-random null re-billed as a descriptor (gates "any-K-features" only in the distributed
  regime), not the lens gate.
- **S1** — the cross-study linear baseline is the IN-STUDY last-token SVD patch, not LATABLATE's all-position
  number (honest framing; LATABLATE is motivation, not the gate).
- **N2** — `shuffle_deltas` is now a clean cyclic-shift derangement; **N4** — deleted-side SAE EV banked;
  **N1** — explicit seed/n_boot.

Re-validated weight-free: `flens.dry_run` now 9 checks — incl. **`sandbag_caught_by_whitening`** (raw-SVD
fooled RF=0.0, whitened-SVD catches it RF=1.0, so the lens verdict correctly does NOT fire on the artifact)
and **`lens_margin_bootstrap`** (a genuine 0.50 margin clears δ_lens; equal arms → CI includes 0). Figures
re-smoked (F1 now shows both SVD controls; F4 is a 2-panel lens-gate). The synthetic mock was made
axis-aligned so per-dim whitening is faithfully testable.

## 2026-06-29 — FROZEN

Prereg §0 → FROZEN; §1.4/1.5, §2, §5, §6, §8, §10, §11, §13 all updated to the hardened instrument. Substrate
+ prereg + journal committed (freeze SHA below). The bar gates only the final claim; this study is still aimed
at the truth (does the network's own basis localize the rewrite the linear basis could not?), and the audit
made the test able to answer honestly rather than flatter the hypothesis.

Freeze SHA: **f5504b2**. Discovery launched (i-0c01bb9f72e5c1ff3, g6e.8xlarge, results/flens_disc).

## 2026-06-30 — discovery ABORTED at the EV gate; I investigated WHY before touching the gate

The discovery's early gates passed cleanly — eager loader, firewall 26==26, SAE pinned at
`layer_16/width_16k/average_l0_78`, preflight MCQ (intact 0.476 / deleted 0.240 / gap 0.236), and
crucially **eval-loop ≡ mmlu_blankimg at K=0** (my new per-item eval reproduces the canonical readout
exactly — the audit's batch-composition concern empirically resolved). Then the **SAE-faithfulness gate
ABORTED**: intact L16 **EV = −1.17** (< 0.70) — but the **behavioral round-trip MCQ = 0.497 ≈ intact
0.476 PASSED**. A negative EV with a preserved readout is a contradiction worth understanding, not
relaxing. (The fail-loud gate did its job — caught before the expensive sweep.)

Rather than assume (the audit just taught me not to), I wrote a diagnostic (`flens_faith_diag.py`) and
ran it twice on the box (i-058…, then i-0e58… with a text-only branch). Decisive (recompute from
`results/flens_faithdiag2/out/faith_diag.json`):

| residual distribution | EV | cosine | L0 |
|---|---|---|---|
| last-token (PG2 multimodal) | −0.99 | 0.90 | 71 |
| all-position (PG2 multimodal) | −0.31 | 0.86 | 90 |
| **all-position (TEXT-only gemma-2-2b)** | **+0.55** | 0.85 | 80 |

The text-only EV=+0.55 with normal L0≈80 proves the **SAE + my code are correct** (no scale/application
bug). The negative multimodal EV is the **PG2 blank-image MULTIMODAL forward being OOD** for the
text-trained Gemma Scope SAE: the residual is mean-dominated (`var_baseline` huge, error NOT concentrated
on massive dims) so the variance-normalized EV is uninformative, while the recon stays **directionally
faithful (cosine 0.85–0.90)** and **preserves the readout**. EV is the wrong gate here.

**Re-specified the faithfulness gate (control data, pre-contrast, labeled amendment in prereg §0):**
GATE = behavioral round-trip MCQ ≥ intact−0.05 **AND** cosine(intact,recon) ≥ 0.50 (both robust +
study-aligned); EV demoted to a reported diagnostic. Added `recon_cosine` + `COSINE_MIN=0.50`; the
verdict rules are UNCHANGED. **New prominent limitation:** the SAE is OOD on this forward, so a POSITIVE
(feature-sparse beating both SVD controls) is informative-by-behavior, but a NULL is ambiguous
(un-localizable vs OOD-lens) — this bounds the read; a text-native re-lens is a staged follow-on. (This is
NOT goalpost-moving: the EV threshold was set on a wrong assumption about the control distribution, the
correction is verified + on control data + before any contrast, and it makes the gate MORE robust, not
laxer — a degenerate SAE would fail the cosine floor.)

User directive mid-investigation: work autonomously (decide, don't ask) AND carefully/slowly (rigor over
speed). Both honored — verified the mechanism on the box before changing a frozen gate.

Re-freeze SHA: **ecf3c4d**.

## 2026-06-30 — discovery #2 (results/flens_disc2): the feature lens does NOT rescue localization

Discovery cleared every gate (re-specified faithfulness: round-trip MCQ 0.497 ✓, cosine 0.900 ✓, EV
reported −1.17). Preliminary descriptors (recompute from the banked JSON, never from this prose):
- **Positive control FIRES:** zeroing the top-64 differing features in the INTACT model drops MCQ
  0.476 → 0.327 (−0.149) — the chosen features ARE causally relevant to the readout.
- **Deleted model fires FEWER SAE features:** mean L0 intact 69.6 vs deleted 49.2 (the fine-tuning
  reduced L16 feature activation — a descriptor worth a figure).
- **The k-sweep is FLAT NULL.** RF_real ≈ 0 at every K (0.009/0.022/0.007/0.018/0.007/0.009 at
  k=1..32), all CIs include 0, beats_rand=False throughout. The two SVD controls are also ≈ 0
  (0.01–0.036). The feature patch shows **NO advantage over the linear basis** — at k=4/8 it sits BELOW
  the SVD controls.
- **The decisive number — K=full (ALL features → intact) RF = +0.018 (acc 0.244 ≈ chance/floor).** Even
  setting EVERY SAE feature to its intact value restores essentially nothing. So the deletion's
  readout-relevant change is NOT in the SAE feature dictionary — it lives in the residual's
  SAE-orthogonal complement (reconciled with the preserved round-trip: the *difference* is in the SAE
  error term, not the features).

**This is a NULL for the hoped-for "lens rescues it."** The SAE feature lens localizes the deletion no
better than the linear lens — it REINFORCES, not breaks, the "instruments-blind → irreducible" leg. Per
§6 this maps to **H_irreducible** (features present, RF_feature ≈ RF_svd_raw ≈ RF_svd_white across the
grid, no K≤64 reaches τ). **Bounded by the verified SAE-OOD caveat** (§0/§8): the change may be invisible
to this text-trained, multimodal-OOD lens rather than provably un-localizable — a NULL is ambiguous here,
exactly as pre-registered. Truth landed where it landed, not where I wanted.

### BLIND PREDICTION for the sealed confirmation (logged BEFORE running it)
Confirmation K decision (pre-specified for the discovery-null case): **K = 64** = K_small, the most
generous SPARSE budget — "is there ANY sparse (≤64) feature restoration on held-out items?". I predict:
- confirmation RF(64) CI-lo **< 0.50** (no restoration on the sealed half);
- lens-margin CI-lo **≤ 0.20** vs BOTH raw and whitened SVD (no lens advantage);
- beats_random **False**; **verdict_H_sparse = False**.
→ predicted verdict **H_irreducible (OOD-bounded)**: no current decomposition (feature OR linear)
localizes the deletion; the feature lens did not rescue it. (If the sealed half instead shows a sparse
restoration beating both SVD controls, that REFUTES this prediction and is H_sparse — named in advance.)

## 2026-06-30 — confirmation #1 aborted at the eval-loop≡mmlu_blankimg gate (near-tie batch flips); fixed

Discovery #2 COMPLETE (results/flens_disc2, K*=None, RF_full=0.018 — flat null; see the parsed curve in
the result doc §3). Banked S sha 403d5ea7768bf06e. Then the sealed confirmation (results/flens_confirm2,
g6e.2xlarge — only capacity after p5/g6e.8xl InsufficientInstanceCapacity) ABORTED at the K=0 gate:
`eval-loop K=0 readout != mmlu_blankimg`.

Diagnosis (NOT a patch-logic bug): the gate asserted EXACT per-item equality between my per-item eval loop
(flat batching of the sorted-subject item list) and `mmlu_blankimg` (PER-SUBJECT batching). On the larger
sealed set (~7k items) a few NEAR-TIE argmaxes flip under different left-pad lengths at subject boundaries.
It passed EXACTLY on discovery (1904 items, 0 flips); the abort is the fail-loud gate catching near-tie
noise the exact `==` can't tolerate. The patch accuracies and the lens MARGIN are eval-loop-INTERNAL, so
the verdict is unaffected. Fix (amended, pre-confirmation-contrast — the run aborted at the gate, no RF
scored): relax the gate to tolerate ≤2% disagreement + ≤0.01 acc-diff AND REPORT the actual counts (a real
loop bug flips a large fraction → still ABORTS). Floor anchor unchanged (mmlu_blankimg, identical to
discovery). The blind prediction (§ above) stands UNCHANGED — this is a preflight wiring fix, not a verdict
change.

## 2026-06-30 — UNBLIND: confirmation #3 (results/flens_confirm3) — H_irreducible, prediction held

The fixed gate behaved exactly as diagnosed: eval-loop ≡ mmlu_blankimg within **6 of 7453 items** (0.08%,
acc_diff 0.0003) — negligible near-tie noise, not a bug. B1 freeze integrity verified (S sha 403d5ea…
+ SAE path matched discovery). Faithfulness passed (round-trip 0.472, cosine 0.901; EV −1.218 reported).

**Sealed verdict (K=64): H_sparse = False.** RF(64) = 0.028, CI [−0.004, 0.060] (no restoration); lens
margin vs raw-SVD +0.043 (CI-lo +0.014), vs whitened-SVD +0.041 (CI-lo +0.012) — both ~15× below
δ_lens=0.20; full-ceiling 0.010. **Every grid cell matched the H_irreducible column and the blind
prediction committed at 85c7540. No post-unblind rule swap.**

**Verdict: H_irreducible (OOD-bounded).** The SAE feature lens does NOT rescue localization — it localizes
the deletion no better than the linear lens; even all features restore nothing. Reinforces, not breaks, the
"instruments-blind → irreducible" leg. The honest banked findings: (1) the methodological result that
text-trained Gemma Scope SAEs are OOD on the PaliGemma2 multimodal forward (EV<0, cosine 0.9, readout
preserved); (2) the bounded null; (3) descriptors (positive control fires, L0 70→49, 64.5% suppressed). The
genuine open remnant: a forward-NATIVE functional lens (SAE trained on the PG2/π0 residual) would
disambiguate un-localizable vs OOD-lens. Result doc finalized; F1–F4 generated; closeout next.

Truth landed where it landed, not where I hoped. The process worked: the audit caught a favorite-hypothesis
gate (B1), the fail-loud gates caught a mis-specified faithfulness metric (→ a verified OOD finding) and a
near-tie batch artifact, and the blind prediction held. A null, honestly bounded, is the result.

