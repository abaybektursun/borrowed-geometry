# HANDLE — execution journal (live from day one)

Spec: `2026-07-13_handle_spec.md`. Branch `science/handle` off `science/carry` @ e544b86.
Worktree `../ntm-frozen-gemma-handle`. Status: PRE-FREEZE (implementing + validating).

This journal is appended at every milestone (dispositional-journals-always-on). Predictions are
journaled before every unblind (§9.3). Every load-bearing parent number is recomputed from its
artifact at run time; nothing here is a snapshot to be quoted later.

---

## 2026-07-13 — reconnaissance + feasibility (DONE)

**Feasibility GATE PASSED.** All parents banked on `s3://pg-lineage-769063704696/results/`:
`carry_scope` (Q eigendecomposition), `carry_c_assign`/`carry_c_sealed` (roster + sealed rows),
`carry_e` (error families), `carry_b2`, `carry_n_ab`/`carry_n_cd`, `specter_h`/`specter_s`/
`specter_o` (witness/spike/library banks), `bispec_sigma`/`bispec_cohalign`, `grain_t2`
(SAE m=1 L0 dict). Infra code (`comwrite_surgery`, `inherit_pg1`, `carry_core`, `_carry_shared`,
the aws-pg launcher) present on `science/carry`. AWS `fuelos` S3 reachable.

**PG1 provisioning:** PG1 (`google/paligemma-3b-pt-224`) is NOT in the S3 weight cache and does
not need to be — the CARRY stack loads PG1 + each FT from **HuggingFace online** (`hf_online_setup`,
`--no-weights`, `HF_HUB_DISABLE_XET=1`), one FT snapshot on disk at a time. HANDLE inherits this.

**§0.5 executor checklist — verified against artifacts** (parent-facts sweep, cached
`/tmp/handle_facts/`):
1. Q eigvec reuse — `carry_q_bank.pt` keys {metric_key "L0/dc/ppl", evals fp64 (2048,) desc,
   evecs fp32 (2048,2048), k_stiff=679, sha_ingredients}; trace_share@679=0.5001; fidelity ρ=0.927.
2. Ladder projector algebra — nested top-k slices of the descending `evecs`; P_679 ≡ CARRY stiff
   projector by construction. Asserted at Gate-0 (`handle_core.assert_nesting`).
3. CARRY FT roster — recomputed mechanically (`_handle_shared.load_carry_fts`): discovery(6) =
   science-qa, widgetcap, aokvqa-mc, ai2d, tallyqa, gqa; sealed-scored(12) = aokvqa-da, coco35l,
   cococap, docvqa, infovqa, ocrvqa, okvqa, stvqa, textcaps, textvqa, vizwizvqa, vqav2; sealed-VOID(6)
   = nlvr2, refcoco-seg, rsvqa-hr, rsvqa-lr, scicap, screen2words. Assigned tasks: all textvqa
   except science-qa→vqav2 and coco35l/cococap→coco_captions. FTs = `google/paligemma-3b-ft-<slug>-224`.
4. Second-model inventory (Arm X) — PG2-3b-pt-224 base IS seeded (`weights/hf/hub/...`). PG2 FT
   adapters for the write-side bonus: TBD at Arm X build (disclose if absent, per §3.2 fallback).
5. SigLIP-side library (Arm N-b) — vision tower + patch grid readable from PG1 (16×16→256); harmonic
   basis built at Arm N build.
6. SAE m=1 L0 dict — `grain_t2/.../dict_primary_m1_s0.pt` (268MB) exists; decoder.weight (2048,16384),
   16384 unit-normed atoms; v2 gate in `grain_t3diag`.
7. D-suite — in progress.

**Parent verdict reconciliation (load-bearing):** CARRY Arm-C frozen verdict was **`H_partial`**
(a mixed landing), the pattern underneath being **stiff-carries-specifically**: median gf_stiff=0.758,
gf_flat=0.890, but stiff beats its matched-rank band 12/12 while flat fails 12/12 (Δcarry(flat−stiff)
=+0.113, CI [0.086,0.161]). So the *direction-specific* carrying lives in the 679-dim stiff space
(which holds only chance-level ENERGY, ~0.352 vs floor 0.332). HANDLE's H_carry-fails-to-redetect
branch expects excess_679 vs band to CLEAR (not straddle) — consistent with the artifact.

---

## 2026-07-13 — §0.5 pre-freeze amendments (dated; folded into the frozen spec copy)

The spec is authored, not frozen; §0 permits dated §0.5 amendments until the first tag. Every
degenerate-input completion or spec-vs-artifact reconciliation is decided here, documented, and
executed (autonomous-research-specs discipline).

- **H-A1 (k_half degenerate completion).** `k_half(FT)` is undefined when gain_frac(core_{k_stiff})
  ≤ 0 (the stiff install does not carry on that FT) — there is no positive final gain to reach half
  of. Completion: k_half := None for that FT; R-H medians over the FTs with a defined k_half and
  counts the None's (`n_khalf_void`) separately, never imputing a value that would bias the
  compact/broad call. (`handle_core.k_half`.)
- **H-A2 (handle| salt firewall operationalization).** §4.1's "zero overlap of new sealed items
  with any prior program's sealed exposures" is operationalized as SPLIT-INDEPENDENCE: the handle|
  sealed mask must agree with each prior salt's (carry|, comwrite|, grain|) sealed mask at
  0.4–0.6 (chance), asserted per task at Gate-0. Identical item POOLS are reused across programs by
  design (same public eval splits); the firewall that matters is that HANDLE's split is independent
  of every prior split, so no systematic contamination rides in. (`handle_gate0` items stage.)
- **H-A3 (Gate-0 swap-shell positive control).** §5's "reproduce one banked CARRY sealed cell at
  delta 0.0" is realized as BOTH (a) identity-cell bitwise-base inertness (delta 0.0) AND (b)
  reproducing one banked CARRY sealed `stiff` cell's greedy-decode SCORE (= core_{k_stiff}, the
  ladder's top rung) to PREFLIGHT_TOL=0.01 on CARRY's own sealed items — cross-hardware bf16 makes
  exact bit-for-bit unrealistic; a tolerance is the honest control. Reproduction FT = the
  alphabetically-first scored-sealed FT (aokvqa-da), stiff cell, its assigned task (textvqa).
- **H-A4 (corpus-task gain SE).** For the two coco_captions FTs, the range-guard/gain SE uses the
  carry_c CI-combination of the cell/base resampled CIs (the exact CARRY sealed-cell convention),
  not `cider_paired_gain` — HANDLE reproduces CARRY's sealed instrument verbatim.
- **H-A5 (Arm T core-census object + null).** Each discovery FT's "core directions" = the top-r
  (r=min(16,K*)) left-singular vectors of its projected core ΔW at the primary site (0, o_proj);
  the matched-rank Haar null is drawn WITHIN the K*-dim stiff/Q subspace (random r-frames from the
  679 stiff eigvecs), NOT full 2048-space — all cores trivially share span(U_stiff), so the
  informative question (mirroring band^stiff in Arm H) is whether they concentrate on the SAME
  directions within it beyond chance. Overlaps vs U_wr_o_proj / U_unt_residual (specter_o library)
  at matched rank r. (`handle_t.py`.)
- **H-A6 (Arm T task-diversity limitation).** 5 of the 6 discovery FTs share task=textvqa
  (only science-qa=vqav2), so the module-matrix columns ∈ {vqav2, textvqa}; diagonal dominance
  tests whether each FT's core beats other FTs' cores on its own task DESPITE the shared eval task.
  This is a demonstration at n=6 (spec §8), disclosed; mitigated by the Haar-core floor row + the
  same-column per-ordered-pair judging.
- **H-A7 (Arm Q the 4 benignity-race properties, defined zero-forward on the error bank).**
  dependence_fraction = mean_t cos²(e[t], token's own quant residual) (δ-ladder: ≈ δ);
  feature_alignment (S3) = mean_t energy fraction of e[t] on the token's top-K=32 active SAE
  decoder atoms; massive_coord (S17) = mean_t energy fraction on the L0 massive coords
  (recomputed from carry_gate0); incoherence (S18) = mean_t max_c|e[t,c]|/rms(e[t]). The ≥12
  families = CARRY's 8 (reconstructed bit-for-bit) + the 5 δ-mixture rungs. The δ-mixture off-token
  component = the token's quant residual permuted across tokens, per-token energy-matched
  (HC.delta_mix); the rotated twin Haar-rotates it. (`handle_q.py`.)
- **Arm B amendments (RATIFIED 2026-07-13).** B-1: witness direction set = 8 (2 coherent unit
  vectors + 2 field × top-3 right-singular directions). B-1b: the angle spectrum fed to R-B uses
  the 4 top-directions (one per banked witness — the field-SVD directions are orthogonal by
  construction and would inject artificial 90° scatter); |D|=8 spectrum banked separately. B-2c
  (lead override): d_eff = the 4-witness family (the spec's "d_eff of W"), NOT the augmented
  dose-mixed family — and since SPECTER found only 4 witnesses, d_eff ≤ 4 always ⇒ the d_eff ≤ 10
  clause is NON-BINDING; the angle-vs-Haar clause carries H_low-dim-surface (disclosed). B-3: the
  "8 probe directions" for install-tracking = CARRY B2's κ-family ({0,.25,.5,1,2,4,8}√d ∪ {∞}),
  deliberately distinct from the witness set (probes=W would give degenerate alignment≈1);
  install-success = carry_b2._yes_fraction − base_rate (the 0.43-vs-0.22 instrument). B-4: census
  overlap = ‖EᵀW‖²_F/rank(W) (generalizes subspace_overlap to heterogeneous element ranks 1/4/8/
  128/679) vs matched-rank Haar. Residual limitation (spec §8): the witness set is one search
  procedure's output at n=4; Arm B is a demonstration of its structure, not a survey.
- **Arm N amendments (RATIFIED 2026-07-13).** HN-a1 (load-bearing, the object-conflation guard):
  the spec conflates TWO "9 coherent draws" — (A) the BISPEC cohalign mid-level g-sweep
  (g∈{all,256,64}×seeds 11/1011/2011) carrying the 110× damage spread, and (B) the SPECTER
  `c1_rows` re-measurement carrying `reg_p8` (all g=all). R-N-a's carrier regression runs on (A)
  — it has the spread the carrier exists to explain AND gives all 5 candidates range — with
  `spike_p8` RECOMPUTED on (A) as ‖P8ᵀd̄‖²·‖shift‖² (HN-a2); the literal banked `reg_p8` on (B)
  is reported separately as P7 continuity, outside the BH family. This is the `reference_fperp_two_objects`
  discipline applied. HN-a3: `n_eff_interaction` := mean_shift_norm_over_rms·|cos(d̄,e₁)|. Each
  draw's mean-shift direction is reconstructed deterministically from its seed and cross-checked
  bit-close (tol 0.02) against banked abs_cos_hbar/abs_cos_e1 (fail-loud reconstruction gate).
  Massive coords recomputed as the top-4-of-≥2-of-{L0,L9,L17} union = {738,674,604,2015}. SigLIP
  library (5 elements, all built): image_mean + patch_harmonics (rank-16, 2-D DCT lifted from
  captured L0 image-token residuals, 16×16→256 asserted), projector_rowspace (rank-16),
  embedding_pca (rank-16), massive_coords (rank-4). Census at rank-16 vs matched-rank Haar p95,
  identify ≥3×; causal cell = mean-ablate span(matched structure)→h̄ + remeasure the spike's own
  operator Rayleigh (specter_core.mode_quadform), bar ≥50%.
- **Arm X amendment** (PG2 FT availability + firewall) pending the delegated build's report.

## Build log (cont'd)
- handle_offline.py (r7i CPU D-suite + real-data ladder gate); test_handle_core.py (27 synthetic
  branch/degenerate/replay tests). First r7i run: caught a fragile test (H_shared-substrate M
  landed diag=19 in the partial-modules gap → made the shared/neither test matrices deterministic
  task-column-only). Second run: caught the fp32-eigvec nesting tolerance (2.55e-8 > 1e-8 →
  relaxed assert_nesting default tol to 1e-5 for fp32-banked eigvecs; genuine non-nesting is O(1)).
  D-suite 27/27 green; real-data ladder validating. Third run: caught the k-of-k band^stiff
  degeneracy at the top rung (random 679-of-679 hit random_eigsplit's strict k<d assert) → made
  band_basis return the full pool when k==pool-width (the only possible subset); D-suite gains a
  degenerate-top-rung case. All three confounds were surfaced by the offline gate BEFORE any GPU
  spend — the gate working as designed.
- handle_t.py (Arm T: module matrix + deletion + census). handle_q.py (Arm Q: race + δ-ladder).
  Both py_compile ✓.
- scripts/handle_check_freeze.py (control-plane freeze check). Freeze machinery finalized at M6.
- Arms N/B/X delegated (build agents running); ratify + integrate before freeze.

## 2026-07-13 — offline gate GREEN (M5 core complete)

`results/handle_offline` STATUS exit=0. D-suite 27/27. Real-data ladder built all 7 rungs on PG1
base + the vqav2 FT: core captured-energy fraction cap_frac = {5:.003, 10:.005, 20:.010, 50:.024,
150:.072, 350:.180, 679:.352} — monotone in k, and the top rung's 0.352 matches the chance-energy
floor 679/2048=0.332 (the stiff space holds ~chance-level ΔW energy, as CARRY found). Identity
inertness, vision-tower-leak, and nesting all pass. **stiff-energy reproduction: rel_err = 7.1e-9**
— core_{679} reproduces the CARRY sealed `stiff` cell's banked injected energy essentially
bit-for-bit, verifying the swap-shell + Q-bank + project_delta wiring end-to-end on real weights.
Three confounds caught + fixed by the gate before any GPU spend (fragile RT test; fp32 nesting
tol; k-of-k band degeneracy). Executor §0.5 checklist verified against artifacts (parent-facts
sweep). Remaining before freeze: ratify Arm X amendments.

## M7 GPU execution runbook (strict §9 order; each `pg run` from the handle worktree)

All artifact dependencies verified present on S3 (2026-07-13): carry_scope/carry_c_*/carry_e/
carry_gate0/carry_n_*, specter_o(library 35MB)/specter_h(witness 12.6MB)/specter_s/specter_c,
bispec_sigma(201MB)/bispec_cohalign, regrain_pipeA harvest(410MB), grain_t2 dict(268MB).

1. Gate-0 — `handle_gate0 --s3-prefix results/handle_gate0 --budget-min 150` (g6e.8xlarge,p5.4xlarge)
2. Arm H disc — `handle_h --args "--phase disc" --s3-prefix results/handle_h_disc --budget-min 300`
3. journal per-FT sealed predictions (§9.3) BEFORE any sealed rung
4. Arm H sealed — `handle_h --args "--phase sealed" --s3-prefix results/handle_h_sealed --budget-min 700`
   (all 12 scored FTs, snapshot cycling, inline R-H adjudication) → the MDE verdict
5. Arm T — `handle_t --args "--ladder-prefix results/handle_h_sealed" --s3-prefix results/handle_t --budget-min 420`
6. Arm Q — `handle_q --s3-prefix results/handle_q --budget-min 300` (property scores journaled pre-damage)
7. Arm N — `handle_n --args "--phase carrier"` (r7i CPU) then `--phase spikes` (GPU) 
8. Arm B — `handle_b --s3-prefix results/handle_b --budget-min 300`
9. Arm X — `handle_x --s3-prefix results/handle_x --budget-min 720` (independent; never blocks 1–8)

Each launched as a background `pg run` (watch re-invokes on completion → launch next). Est. ~50 GPU-h.
Stale-STATUS discipline: `aws s3 rm .../STATUS .../job.log` before any re-launch of a reused prefix.

---

## Build log

- handle_core.py — all §6 adjudicators (R-H/R-T/R-Q/R-N-a/R-N-b/R-B/R-X) + ladder statistics.
  Reuses carry_core (random_eigsplit, gains, rank stats), comwrite_surgery (project_delta/
  build_decoder), bispec_core (principal_angles/haar_frames), comwrite_core (subspace_overlap).
  py_compile ✓.
- _handle_shared.py — freeze mechanics, handle| salt, `load_carry_fts` roster recompute, ladder
  basis builder, parent pointers, HANDLE item source. py_compile ✓.
- handle_gate0.py — anchor / Q-algebra / items+salt-audit / swap-shell preflight / range recal.
  py_compile ✓.
- handle_h.py — the MDE ladder (disc/sealed/adjudicate phases). py_compile ✓.
- NEXT: D-suite (handle_offline + test_handle_core), freeze machinery, then validate on r7i CPU.
