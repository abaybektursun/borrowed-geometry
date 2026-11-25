# LATLOC-ABLATE — live journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Workstream `latablate`. Prereg: `2026-06-29_latloc_ablate_prereg.md` (FROZEN at `5cc4272`). Follow-up to
LATLOC (`2026-06-28_latent_locus_result.md`). Append at every milestone; never backfill in batch.

Question: is the latloc L16 generic/saturating MMLU-MCQ deletion a LOW-RANK removable DIRECTION — a fixed
rank-k projector at one layer that restores MCQ in the deleted forward, input-independent, no intact model,
no retraining? This is the one test that would close the practical leg latloc left open.

---

## 2026-06-29 · spec authored (DRAFT)
Design: estimate V_k = top-k right singular vectors of the (deleted − intact) L16 residual differences;
ablate span(V_k) from the deleted forward at L16; sweep k ∈ {0,1,2,4,8,16,32}; RF(k) vs equal-k
random-direction null (artifact gate) + shuffle-subspace null (characterization). Frozen: τ_restore=0.50,
K_small=8, δ_rand=0.20, seeds. Built with the research-spec skill (§0–§13 + DoD).

## 2026-06-29 · pure core implemented + weight-free dry-run PASSED
`infra/pg/latablate.py` (pure numpy, reuses `latloc.rf`). `python -m infra.pg.latablate` passes all checks:
- **projector algebra** exact — top-k SVD recovers a planted rank-r subspace; projecting span(U) out of
  deleted == out of intact (Δ removed); idempotent; orthonormal; never-zero; under-rank leaves Δ.
- **separation**: on a planted GENERIC rank-1 shift, real-direction k=1 RF = **1.0**, equal-k random
  RF = **0.0** (the load-bearing separation); distributed/entangled Δ → no clean small-k recovery (real ≲ τ
  ≈ random). RF math + item bootstrap correct.
- **LOAD-BEARING FINDING (folded into the spec):** the SHUFFLE null **also** recovers (RF≈1.0) on a generic
  constant shift, because a constant shift survives the item-shuffle. So shuffle is a *generic-vs-item-specific
  characterization*, NOT the artifact gate — the **random-direction null** carries the artifact exclusion
  alone. Spec §1.4/§1.5/§5/§8/§11/§13 corrected accordingly. (This is exactly the kind of confound the dry-run
  is meant to catch before freeze.)

## 2026-06-29 · driver + AblateHook + figures
- `infra/aws_pg/jobs/latablate_cell.py`: **NEW `AblateHook`** — a post-`forward_hook` projecting span(V) out of
  the decoder layer's OUTPUT residual `output[0]` (the latloc deletion locus). Distinct from the existing
  `invariant_core_func._InputProject` / `conserved_core._InputProjectSided`, which are `forward_PRE_hook`s on
  q/k-proj INPUT (a different locus) — verified against the tree; reuse ledger updated to share only the
  ALGEBRA, not the locus. `harvest_pair` (last-token L16 residuals, both models, row-aligned, left-pad → pos
  −1 = readout token), `eval_under_projector` (mmlu_blankimg with the hook live), discovery/confirmation main
  mirroring latloc_cell's `--headline-layer` pattern (`--headline-k`).
- Design simplification vs latloc: the projector is input-independent, so **no length-bucketing** is needed for
  the k-sweep (bucketing was only for latloc's donor swap) — `mmlu_blankimg` runs directly under the hook.
- `infra/aws_pg/jobs/latablate_figures.py`: **F1 = the MANDATED complete k-sweep** (every k; floor, intact
  ceiling, latloc recoverable ceiling, real RF(k)+CI, 5-seed random band, shuffle null, k* marker, δ margin) +
  F2 spectrum, F3 headline, F4 cloze-under-projector. Render-tested locally against synthetic JSONs (all four
  PNG/PDF render; legend moved outside the axes so no k/curve is occluded).
- py_compile clean on all three. Banked-JSON ↔ figure field names cross-checked.

## 2026-06-29 · PRE-REGISTERED PREDICTIONS (before ANY real-contrast data)
Logged before unblinding (anti-HARKing). My genuine, falsifiable expectation:
- **The disabling direction IS identifiable** (real RF(k) beats the equal-k random null by ≥ δ at small k) —
  high confidence, because latloc found the corruption is GENERIC + SATURATING, i.e. close to a constant shift
  (a near-rank-1 direction). I expect a STEEP singular spectrum (top-1 energy large) and the mean-difference
  "common shift" direction to align with the top SVD direction.
- **Whether it clears τ_restore=0.50 cleanly is the genuinely open question.** The same generic/saturating
  property + the latloc weight-restore NULL hint the disabling direction may be partly ENTANGLED with
  readout-relevant signal, so projecting it out could also remove signal → RF rises at small k but may
  plateau BELOW the intact ceiling (and possibly below τ). I lean ~55/45 that a small k* (≤ K_small) clears τ
  AND beats random — i.e. a weak-to-moderate H_lowrank — but I would not be surprised by a sub-τ plateau
  (H_distributed at the locus). I do NOT have a favorite; a null here is a full result that keeps the practical
  leg open and is itself informative (distributed even at the locus).
- **Cloze under the projector**: content should be largely retained (the deletion is readout-specific per
  latloc Arm-4), so I expect cloze ≈ unchanged whether or not MCQ restores.

## 2026-06-29 · adversarial audit dispatched
Critic agent (adversarial methodologist) reviewing the pure core, driver, figures, and the DRAFT spec for
confounds / wrong assumptions / projection-algebra bugs / firewall leaks / reuse-ledger accuracy before any
GPU spend. Outcome to be appended here.

## 2026-06-29 · torch §13 gate ran (CPU pg --no-weights) — caught a test-harness dtype bug
`latablate_cell --dry-run` on `i-06b6a664...` (r7i.2xlarge, self-terminated). **check A passed on real torch**
— the live `AblateHook` output equals the numpy `project_out` core to 1e-5, so the hook computes h−(hV)Vᵀ
correctly on a real decoder-layer-style module. **check B raised** `RuntimeError: Float did not match Double`:
`project_out` returns numpy float64 → `torch.tensor(...)` is Double → `torch.allclose(float32, Double)` RAISES
(numpy.allclose had silently upcast locally). This is a bug in the TEST comparison, NOT in `AblateHook`; fixed
by casting `intact_proj` to `out.dtype`. The torch gate earned its keep — a float32/float64 strictness that the
local numpy dry-run could not surface.

## 2026-06-29 · adversarial audit RETURNED — 2 blockers + 3 should-fix, all folded
The critic confirmed the load-bearing machinery (SVD convention, item-pairing, discovery/confirmation
disjointness, firewall, AblateHook locus, the `_InputProject` distinction, last-token/left-pad, orientation,
the shuffle-null reframe, k* non-circularity, CLAUDE.md discipline) and found two REAL blockers I had missed:
- **B1 — frozen V was re-derived, not banked/loaded.** The confirmation run re-ran `harvest_pair`+SVD; with the
  two pg runs able to land on DIFFERENT GPUs, bf16 residuals differ → a different V than k* was nominated on
  (the same ~0.004-drift class that has flipped verdicts before). **Fix:** discovery banks `V_full.npy` to S3;
  confirmation LOADS it (`--frozen-v-prefix`), asserts shape+orthonormality, never re-SVDs. Restructured `main`.
- **B2 — bf16 projection is DIRECTION-dependent.** Gemma-2 massive-activation dims (~1e3–1e4) make `h−(hV)Vᵀ`
  catastrophically cancel in bf16 when V aligns with a massive dim — but a random direction does not align, so
  the precision noise BIASES the exact real−random headline. **Fix:** project in fp32, cast back (one line).
  Same lesson as `reference_w12_weightspace_infra` / `modal_b200_ogbench_gotchas`. This is the sharpest catch.
- **S1** monotonicity moved out of the §6 hard verdict → a banked discovery descriptor (`rf_monotone`) for the
  §11 grid (matches §7 "a dip is a flag, not a result"). **S2** cloze "no collapse" frozen numerically
  (`cloze_acc_ablated ≥ floor − 0.05`, banked `cloze_retained`). **S3** added the **energy-matched null** (top-k
  of the deleted residual itself) — closes "restoration = removing ANY high-energy direction"; banked + drawn in
  F1. Nits (paths, all-positions wording) fixed. Spec §1/§2/§5/§6/§8/§9/§10/§11/§13 + all three code files +
  F1 updated; numpy dry-run + py_compile green; torch gate re-dispatched on the final code (`i-07692b...`).

## 2026-06-29 · torch §13 gate GREEN on the final audited code — substrate validated
`latablate_cell --dry-run` (re-dispatched on the post-audit code, `i-07692b...`, CPU r7i.2xlarge,
self-terminated): `hook_matches_numpy_core: pass · delta_removed: pass · idempotent_never_zero: pass ·
shape_raises: pass · k0_noop: pass` + pure-logic all-green → "WEIGHT-FREE DRY-RUN PASSED". The fp32 `AblateHook`
(B2) matches the numpy core on real torch and `delta_removed` (the dtype-bug check) now passes. Both CPU
instances terminated, no stragglers (cost hygiene clean). Substrate is implementation-complete + validated +
adversarially audited. The prereg is a REFINED DRAFT (still unfrozen). **Next gate = explicit go for the real
two-run discovery→confirmation GPU experiment** (sequential single-GPU; discovery banks `V_full.npy`,
confirmation loads it). No real-contrast data seen; the predictions logged above stand.

## 2026-06-29 · FROZEN at 5cc4272 — execution begun
Prereg + substrate frozen at commit `5cc4272` (branch `science/latablate`) before any real-contrast data. Discovery GPU run dispatched (`i-0e6c3119...`, g6e.8xlarge L40S — p5/H100 unavailable; s3 `results/latablate_disc`; budget 360min). Two-run sequential execution (G-quota): discovery banks V_full.npy + k-sweep → nominate k* → confirmation loads frozen V at k*. No corners.

## 2026-06-29 · recoverable-ceiling reference — UNAVAILABLE from banked artifacts (honest omission)
F1's optional latloc-recoverable-ceiling line = RF(correct-donor, L16). Checked both latloc banks (`results/latloc_disc`, `results/latloc_confirm2`): only ΔRF(L16) (0.365 conf / 0.419 disc), floor (0.232), and intact (0.452) were banked — NOT the correct-donor per-item array, and RF(wrong) isn't banked either, so RF(correct)=ΔRF+RF(wrong) is not recomputable. Per baseline discipline (recompute, never quote prose), F1 will OMIT --recoverable-ceiling (pass None); the load-bearing references (floor=0, intact=1, the three nulls) remain. Documented in the result doc.

## 2026-06-29 · discovery IN PROGRESS — interim (exploratory half; confirmation untouched)
Preflight: intact=0.476 deleted=0.240 gap=0.236 (clean). Harvest: 1904 residuals d=2304, V_full.npy sha=78fe4995. **Spectrum STEEP**: top-1 energy=0.782, mean·top1=1.000 → the (deleted−intact) difference is a near-rank-1 CONSTANT SHIFT (confirms the predicted 'common shift' / latloc generic finding in residual geometry). **But projecting it out barely restores MCQ**: real RF=+0.013/+0.031/+0.018 at k=1/2/4, rand≈0.002, beats_rand=False — the disabling direction is identifiable yet appears ENTANGLED with readout signal (projecting removes signal too). Leaning H_distributed (no low-rank fix), pending k=8/16/32. NO verdict yet; confirmation on the sealed half not run. Monitoring note: long background watches get reaped ~10-15min → re-launching per cycle.

## 2026-06-29 · DISCOVERY COMPLETE (exit=0) — clean H_distributed; k*=None
Full k-sweep RF_real (is_grid_subset n≈1904), V_full.npy sha=78fe4995, spectrum top-1 energy=0.782 mean·top1=1.000: k=1 +0.013[-0.020,+0.047] · k=2 +0.031[+0.006,+0.058] · k=4 +0.018 · k=8 +0.004 · k=16 -0.013 · k=32 +0.004. random≈0.00-0.01, shuffle≈0.01-0.11 (noise), energy≈0.02-0.11 — ALL small; beats_random=False at EVERY k; monotone=False. **k*=None (τ+random) and τ-only=None.** The (deleted−intact) difference is a near-rank-1 CONSTANT SHIFT (top-1 energy 0.78, mean·top1=1.0) yet projecting it out at ANY k≤32 does NOT restore MCQ (max RF 0.031 at k=2) → clean H_distributed: low-rank-in-difference-geometry ≠ removable; the disabling direction is entangled with readout signal. Confirmation will run at k_best=2 (discovery argmax) on the sealed half (held-out null + cloze). NOTE inefficiency for next time: k=0 ran 12 redundant floor evals (~38min wasted) — should short-circuit RF(k=0)≡0.

## 2026-06-29 · CONFIRMATION COMPLETE (exit=0) — VERDICT: H_distributed (no low-rank fix)
Sealed half (is_confirmation), frozen V loaded sha=78fe4995 (B1 verified, matches discovery), k_best=2: **RF(k=2)=-0.0019 CI[-0.0164,+0.0121]** — CI brackets 0; random null +0.000, margin=-0.0019; exceeds_tau=False (CI-lo -0.016 ≪ τ=0.50), beats_random_by_delta=False (margin ≪ δ=0.20) → **verdict_H_lowrank=False**. Cloze under the projector: floor=0.340 ablated=0.334 retained=True (Δ=-0.006, content NOT harmed — the projector is readout-targeted but does not restore MCQ). Preflight sealed: intact=0.449 deleted=0.232 gap=0.217. **FINAL VERDICT: H_distributed — the mid-stack L16 deletion is a near-rank-1 constant shift entangled with readout signal, NOT a removable direction; no cheap fixed-projector fix; practical leg stays open. Predicted∧Novel cleared; Practical=NULL. A clean full result.** Both GPU instances self-terminated; cost hygiene clean.

## 2026-06-29 · CLOSED OUT — committed b93eb37; execution complete end-to-end
Result doc filled (§11 grid 1:1), figures F1-F4 regenerated from final JSONs (F1 = complete k-sweep, flat-near-0 real curve confirming H_distributed) + committed via LFS, lineage README ledger updated. FINAL: predictive∧novel cleared, practical=NULL → does not clear the full IFF mission bar, but a clean informative result closing the single-removable-direction hypothesis (low-rank-in-difference ≠ removable; entangled constant shift). Both GPU instances self-terminated; cost hygiene clean. Freeze 5cc4272 → result b93eb37 on branch science/latablate. Open follow-up (out of this MDE's scope): a multi-layer joint projector.
