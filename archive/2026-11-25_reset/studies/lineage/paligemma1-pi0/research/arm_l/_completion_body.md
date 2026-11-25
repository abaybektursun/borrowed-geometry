## F. Verification completion (Arm L) — status, votes, corrections

**Method.** Each of the 25 build-time sources (S0–S24) was fetched at full text (arXiv HTML /
ar5iv / PDF; LessWrong for S14; OpenReview forum for S24), its identity confirmed against the
header, every block quote checked verbatim under unicode/whitespace normalization, and each
claim adversarially voted (a refutation is a win). The 4 pending papers were claim-extracted as
S25–S28 with the same verbatim-quote gate. The 48 banked digest votes were joined to their
(source, claim) targets (3-per-claim over 17 claims of S11/S16/S17/S20/S22/S23/S24). A second
independent transfer-scope round re-voted the 9 arm-anchor claims.

**Headline: 25/25 identities confirmed; ~120 claim-level votes + 48 joined + 9 transfer-scope;
0 refutations.** Every load-bearing citation the CARRY arms rest on is verified at the claim
level, not merely by arXiv ID.

### Per-entry status

| entry | identity | quotes verbatim | votes (refuted) | status |
|---|---|---|---|---|
| S0–S7, S10–S16, S19, S20, S22 | confirmed | all | ≥1 (0) | **verified-complete** |
| S8 | confirmed | 3/5 (2 unmarked elisions, content faithful) | 5 (0) | verified-complete + note |
| S9 | confirmed | 3/5 (2 rewordings; numbers exact) | 5 (0) | verified-complete + title fix |
| S17 | confirmed | 5/7 (2 unmarked trims) | 9 (0) | **verified-complete** (W2 anchor) |
| S18 | confirmed | 4/6 (2 unmarked trims) | 9 (0) | **verified-complete** (W2/A4 anchor) |
| S21 | confirmed | 5/5 | ≥1 (0) | verified-complete + subtitle fix |
| S23 | confirmed | 5/5 | 9 (0) | verified-complete (see independence flag) |
| S24 | submission confirmed; **header title wrong** | 5/5 (forum) | 6 (0) | verified-complete + title fix; PDF gated |
| S25–S28 | confirmed | all (21/21) | pending 2nd/3rd | quote-extracted, votes-pending |

### Anchor confirmations that matter downstream

- **S17 (Arm W2 anchor) — the mean-substitution null replicates digit-for-digit.** Sun et al.
  overwrite the massive activations with their empirical means at the emergence layer; WikiText
  ppl 5.47→5.47 and zero-shot 68.95%→68.94% (7B), while zeroing → inf ppl / 36.75%. The source
  ALSO already contains a median-magnitude-matched zeroing control (no drop) — a second free
  control for R-W2. CARRY's R-W2 `H_constant-bias` rule reproduces exactly this pattern.
- **S18 (Arm W2 / amendment A4 anchor) — the invariance precondition is verbatim.** QuaRot §3.4:
  *"so long as no re-scaling happens in the RMSNorm block (and in practice, we absorb any
  re-scaling into adjacent weight matrices first)."* This VALIDATES amendment A4: the Hadamard
  gauge is function-preserving on Gemma's (1+γ) RMSNorm ONLY after folding (1+γ) into adjacent
  weights — which is exactly what `carry_core.fold_gemma_norm` + the W2 rotation stage do, and
  what the D-suite `gemma_gamma_hadamard_invariance` check proves (including the designed-to-fail
  unfolded-rotation leg).
- **S10 (CARRY primary-hypothesis anchor).** Dom-SGD (projection onto the top-k weight-Hessian
  eigenvectors, k=#classes) halts and slowly increases training loss despite χ_k≈1 — verified
  verbatim; the paper's regime is per-step SGD on small from-scratch models (VGG11/ResNet8,
  CIFAR10-5k), so its transfer to CARRY's ACCUMULATED fine-tune deltas is the open question
  CARRY tests (disclosed in §1, §8). Not refuted; correctly scoped.
- **S13 (Arm N anchor).** Theorem 1 (`train MSE ≤ σ²−ε ⇒ Lip(f) ≥ Ω̃((ε/σ)√(nd/p))`) and the
  c-isoperimetry premise verified; the below-noise-interpolation binding condition (S13.C3) means
  the √d line is a `consistent-with` null for our witnesses, not a `predicted-by` theorem for a
  frozen non-interpolating VLM — R-N(b) tests the premise itself (isoperimetry diagnostics).

### Corrections (dated 2026-07-12; claim text frozen, these are append-only notes)

1. **S24 header title is wrong.** Actual: *"Cracking the Hessian: Closed-Form Hessian Spectra
   for Fundamental Neural Networks"* (OpenReview XfO8npR1fb). Cite S24 by this title. PDF stays
   gated (bot challenge); S24's paper-internal facts are verified only as far as the forum
   reviews/rebuttals + abstract state — treat as hypothesis-to-kill (already the registry's tag).
2. **S23 ⟂ S24 are NOT independent sources** (authors overlap 2-of-3: Ormaniec/Singh). Any
   result doc leaning on both must say so; do not count them as two independent confirmations of
   the Hessian-structure reading Arm N(c)/(d) use.
3. **S9 header title is the METHOD name** ("Targeted Latent Adversarial Training"); the arXiv
   title is *"Latent Adversarial Training Improves Robustness to Persistent Harmful Behaviors in
   LLMs"* (Sheshadri et al.). Cite by the arXiv title.
4. **S2 is single-author** (Rossolini); drop "et al." in the header.
5. **Subtitle omissions** (cosmetic; cite full titles): S11 *"…Outlier-Driven Rescaling is
   Essential for Transformer Training"*; S16 *"…: An Empirical View"*; S21 *"…: Massive
   Activations as Gradient Regulators in Transformers"*.
6. **Unmarked quote elisions/rewordings — re-excerpt before quoting as verbatim:** S8.C0
   (theorem-preamble elision), S8.C3 ("shown in Figure 1" elision + "has distance" paraphrase),
   S9.C3 ("Empirically, we found" reorder), S9.C4 (tail-clause elision), S12.C2 (unbracketed
   "Heimersheim and Mendel" interpolation before "[6]'s"), S13.C4 ("smooth"→"robust" substitution
   + unmarked joins — the sharpest, fix first), S17.C0 (drops "Further,"), S17.C3b (truncates "of
   massive activations"), S18.C3/C4a (leading-word trims). Every one is content-faithful; the fix
   is quotation hygiene, not a claim change.
7. **S15 section labels:** S15.C1 is §4.1 (not §2.3); the "16M latents / 40B tokens" line is the
   Abstract (not §1).
8. **S18 precondition annotation:** S18.C0's description should carry the γ-folding precondition
   (item above) explicitly — it is load-bearing for A4 and now recorded here.

### Vote ledger

The 48 digest votes joined (all `refuted:false`, high confidence): S11 C0×3 C1×3 C2×3; S16 C0×2
C1×1; S17 C0×3 C1×3 C2×3; S20 C0×3 C1×3; S22 C0×3 C1×3; S23 C0×3 C1×3 C2×3; S24 C0×3 C1×3.
Wave-1 added one adversarial claim-vote to every S0–S24 claim (0 refutations). The nine anchor
claims (S6.C0, S8.C0, S10.C0/C3, S13.C0/C1, S14.C0, S18.C0, S21.C0) — which carried zero digest
votes — received a wave-1 vote plus an independent transfer-scope round, ≥2 each. Raw votes:
`arm_l/identity_S*.json`, `arm_l/votes_join.json`, `arm_l/anchor_votes_transfer.json`,
`arm_l/pending_extractions.json`.
