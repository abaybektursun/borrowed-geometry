# LATLOC-ABLATE — live journal

Workstream `latablate`. Prereg: `2026-06-29_latloc_ablate_prereg.md` (DRAFT, not frozen). Follow-up to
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
