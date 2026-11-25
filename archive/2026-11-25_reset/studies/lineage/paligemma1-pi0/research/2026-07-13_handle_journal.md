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

## 2026-07-13 — FROZEN (M6 complete)

All §0.5 amendments (H-A1..A7, B-1..B-4, HN-a1..a3, X-1..X-4) folded into the spec §0.5.1.
Frozen spec sha256 = `501fe64c9f45f4ef172bcb78fd9b197ec25472576affde40673ff87ffc887c86`; commit `c5875f7`
on `science/handle`. 9 per-arm tags `handle-freeze-{gate0,h_disc,h_sealed,h_adjudicate,t,q,n,b,x}-2026-07-13`.
`scripts/handle_check_freeze.py` verifies FREEZE_OK for all arms (tag ⇒ tagged-manifest ⇒ sha ⇒
tree==tagged ⇒ working-spec==sha). All 7 arm mains + the D-suite compile clean. **No retroactive
amendments past this tag** (§0). Executing §9 order next; Gate-0 launched (first GPU act).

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

**Instance-type lesson (2026-07-13).** Gate-0 landed on g6e.8xlarge, but the next launch hit
`InsufficientInstanceCapacity` on BOTH g6e.8xlarge and p5.4xlarge. Fix: PG1-3B jobs use the SMALLER
g6e types — `--type g6e.2xlarge,g6e.xlarge,g6e.4xlarge,g5.2xlarge,p5.4xlarge`. All g6e.* share ONE
L40S (identical GPU speed; only vCPU/RAM differ), so g6e.2xlarge (8 vCPU, 64 GB) has the SAME eval
throughput as 8xlarge with a quarter the vCPU-quota footprint and much better availability. Never
pipe `pg run` to `tail` (swallows the launch exit code — gotcha #17). Execution runs SEQUENTIALLY
per §9 (capacity is tight; the order is the firewall) — Arm X may parallelize later if capacity allows.

## 2026-07-13 — execution log
- Gate-0 GREEN: ppl 22.42582860877315 (= CARRY anchor), preflight_delta 0.0 (swap-shell reproduces
  the CARRY sealed stiff cell bit-for-bit on GPU), k_stiff 679. All wiring validated.
- Arm H disc launched (g6e.2xlarge, i-040adae492c22f817) after a capacity retry.

### Arm H DISCOVERY rehearsal — GREEN (5 scored FTs, 1 VOID; rule rehearsal only, NOT the verdict)
Rehearsal verdict = **H_carry-fails-to-redetect**. Key rehearsal statistics (frozen rule, unchanged):
- median k_half = **679** (CI [350, 679]) — gain concentrates at the very top rung; the small cores
  (k≤50) carry ~0 (excess 0.000 [0,0] at k=5/10/20). H_compact's named killer (median k_half > 150)
  is triggered on discovery.
- **n_rungs_stiff_cleared = 0** — band^stiff is NEVER beaten (per-rung excess vs band^stiff = 0.000
  at every k). The within-stiff ORDERING is not load-bearing — the H_set-property signature.
- excess vs band: 0 at k≤50 → +0.074 (k=350, CI [0.061,0.125], CLEARS) → +0.075 (k=679, CI [0.0,0.205],
  straddles). The stiff space beats random-rank at k=350 but the top-rung reproduction is marginal on
  the weaker discovery set (CARRY's own discovery half straddled too; sealed is CARRY's 12/12 set).
- per-FT k_half: widgetcap 350, aokvqa-mc 679, ai2d 679, tallyqa 350, gqa 679. science-qa VOID.

**Pre-sealed predictions (§9.3; journaled BEFORE the sealed unblind; rule NOT changed by discovery).**
The rehearsal REVISES the author's §11 P1 credences (H_compact killed on discovery): I now predict the
sealed 12 lands **H_set-property** (band^stiff never beaten, but excess_679 vs band clears on CARRY's
strong 12/12 set) or **H_carry-fails-to-redetect** (if the top-rung reproduction stays marginal).
  - P1 sealed credences: H_set-property 0.50, H_carry-fails-to-redetect 0.30, H_ordered-broad 0.15,
    H_compact 0.05. (Was: H_compact 0.45.) The truth is landing off favourite #1 — a clean kill of
    "the compact core is a handle", and if H_set-property confirms, a second "level-set not coordinates"
    law joining REGRAIN R1b.
  - P2 (CARRY re-detect, excess_679 clears vs band on ≥10/12): LOWERED to ~0.45 (the discovery top-rung
    straddled; the sealed 12 is stronger but the handle| salt may not fully reproduce carry|'s 12/12).
  - The gain-vs-k profile (small-k≈0, mass at k≥350) is itself the named object under H_ordered-broad/
    set-property — the successor question becomes what sets the profile's shape (off the Q-spectrum).

- Arm H **sealed** launched (g5.2xlarge/A10G — g6e exhausted; slower GPU, ~6-7h, banks per-FT so a
  reaper cutoff is recoverable via `--fts <remaining>` + `--phase adjudicate`). The MDE verdict.
- Arm X launched in parallel (independent), CRASHED fast: HF **Xet wedge** — PG2
  (`paligemma2-3b-pt-224`, a newer Xet-backed repo) 401'd on the Xet CDN during the `--no-weights`
  online download, despite `HF_HUB_DISABLE_XET=1` (the var did not suppress Xet for the Xet-backed
  repo in this hf_hub version). WIRING fix (not a methods change; freeze is on the spec, not the
  driver): PG2 base IS seeded in S3 (snapshot 96eeb174…, both shards) → relaunch X WITHOUT
  `--no-weights` so run_job.sh syncs the cache and PG2 loads from local cache (no download → no Xet).
  This surfaced early exactly because X was run first among the untested arms.
- Arm X (re-run, cache-hit): PG2 loaded (anchor_ok, ppl 23.34; arch 26L/2304d/GQA-4/softcapping-50).
  **Leg A two_regime_energy: pg1=H_two_regime → pg2=H_flat = "lands-elsewhere"** — the first
  cross-model scope boundary (the two-regime energy law does NOT replicate on PG2; it is flat).
  BUT the 3 OPERATOR legs (ordering, kernel_theorems, spike_depletion) VOIDed: the Gate-X FD
  wiring check found analytic q=2.1e-6 vs FD q_fd=1403 (rel_err ~1.0, operator_ok=False). A ~10^9
  mismatch with q≈0 is a WIRING BUG signature (the analytic Hessian-vector product returns ~0 on
  PG2 — likely a site/direction mismatch between the analytic and FD paths, or the injector hook
  not firing on the Gemma-2 stack), NOT a genuine scope boundary. The FD check CAUGHT it (honest
  VOID, no banked garbage — good epistemics), but a likely-bug behind a VOID must be fixed, not
  smoothed over (CLAUDE.md). Operator-wiring fix DELEGATED to the X-builder; re-run X after.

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

---

## Unblind log (results as arms land; predictions were journaled before each unblind)

### Arm X (partial) — banked
- **Leg A two_regime_energy: LANDS-ELSEWHERE** (pg1=H_two_regime → pg2=H_flat). The first measured
  cross-model scope boundary: the two-regime energy law does NOT replicate on PG2 (it is flat).
- Operator legs (ordering/kernel/spike-depletion): 3 debug rounds. Round 1 hypothesis (KV-cache
  dropping the jvp tangent) was WRONG — the use_cache=False fix left both func AND manual paths at
  q≈2.1e-6 (identical). **Real root cause = Gemma-2 LOGIT SOFT-CAPPING** (attn 50 / final 30):
  cap·tanh(logits/cap) whose tanh' saturates toward 0 for confident logits → flattens
  ∂logits/∂perturbation → the analytic operator's local quadratic form reads ≈0, while FD sees the
  raw non-smooth change. PG1 (Gemma-1) has NO soft-capping → SPECTER's operator certified there. This
  is a GENUINE cross-architecture instrument-scoping finding (the §0.5 X-4 breaker realized at the
  OPERATOR level, not just leg C), decisively localized by a first-order diagnostic (finite non-None
  coef grad + g_analytic≈0 = flat Jacobian, not a graph break). Fix: measure the PG2 operator
  UN-CAPPED — the fair cross-model comparison, since PG1's operator is inherently un-capped
  (disclosed instrument-scoping, self-calibrated on PG2, capped-VOID + first-order diagnostic banked).
  Re-running (~12h operator pass). **Reporting frame**: the operator legs get PG2 labels from the
  un-capped (comparable) operator; DISCLOSE that the REAL capped PG2 operator does not certify — a
  named scope boundary (the SPECTER analytic operator instrument does not transfer to soft-capped
  models). Write-side (leg E) = disclosed VOID (no PG2 per-task FT adapters exist).

### Arm Q — GREEN, verdict **H_none-ranks** (robust)
- CARRY's 8 error families reproduced closely (sae 1.351, quant 0.453, gaussian 8.15, … — validates
  the bit-for-bit field reconstruction). damage span 18×.
- Race ρ_S(property, damage) over 13 families: dependence_fraction −0.454 (borderline neg, one-sided
  p≈0.06), feature_alignment −0.399, massive_coord +0.107, incoherence +0.033. **No property reaches
  |ρ|≥0.7 in either direction** → H_none-ranks is robust to sign. The benignity carrier escapes all
  four named candidates (quadruply instrumented; consistent with CARRY R9's ρ=0.238 for the global
  operator).
- δ-ladder: **τ=−1.0, monotone-negative** (damage 1.266→0.453 as dependence δ 0→1) — dependence IS a
  real dose-response factor in the controlled probe. BUT the rotated twin is NOT broken (twin also
  monotone, 0.628→0.453) → the trend partly rides energy/coherence-magnitude, not purely the
  token-dependence direction; the A9 causal claim is bounded.
- **Disclosure (one-sided-threshold, feedback_one_sided_thresholds):** the frozen race `ρ ≥ 0.7`
  is positive-only and cannot detect a benignity-predictor's NEGATIVE ρ (dependence/feature_alignment).
  It did not bite here (no |ρ|≥0.7 either way), so the verdict is unaffected — but the latent flaw is
  named. The |ρ| supplement is reported alongside.
- Q device bug (fixed): handle_core.rotate_offtoken built the Haar rotation on CPU while the forward
  ran on CUDA → device mismatch at the first δ-twin; fixed with `.to(B.device)`. Re-ran to green.

### Arm N carrier (R-N-a) — GREEN, verdict **H_carrier-named: spike_p8** (with scrutiny)
- On the 9 BISPEC g-sweep coherent draws (the 110×-spread carrier object), the recomputed top-8
  spike-subspace energy **spike_p8: τ=+0.611, p=0.0124 (exact perm), BH-pass** → the SOLE candidate
  clearing τ≥0.6 → NAMES the carrier. Other candidates: n_eff_interaction τ=+0.556 (p=0.022, BH-pass
  but τ<0.6), gamma_overlap +0.278, hbar_overlap −0.111, massive_coord_frac −0.389.
- **The coherent-spread carrier — unnamed after four programs — is named: the top-8-spike-subspace
  energy.** A named latent structure (the mission's "name the unnamed" target).
- **Scrutiny (premature-unification guard, CLAUDE.md):** the naming is THIN — τ=0.611 barely clears
  0.6; n_eff_interaction (τ=0.556, also BH-significant) is a close 2nd (not clean single-factor);
  the LITERAL banked reg_p8 on specter_c c1_rows (P7 continuity, n=6, g=all) is borderline (τ=0.60,
  **p=0.068 — misses 0.05**); n=9 is small. It clears the frozen exact-permutation null (p=0.012),
  so H_carrier-named stands per the frozen rule — but it is a hypothesis-to-confirm on a larger draw
  set, reported with these caveats, NOT an over-claimed unification. P7 lands as a HIT on the g-sweep
  set (author credence was low-med) but only borderline on the literal c1_rows continuity set.
### Arm N spikes (R-N-b) — GREEN, verdict **H_spikes-new-object**
- The 8 L0 spikes vs the SigLIP-side library (max-overlap / Haar-p95 / ratio): image_mean 0.129/0.044/
  **2.97×** (near-miss, just below the 3× bar), patch_harmonics 1.31×, projector_rowspace 1.31×,
  embedding_pca 1.02×, massive_coords 0.87×. NO element reaches ≥3× → identified=[] → no causal cell.
- Combined with CARRY's weight-side null, **the L0 spikes escape BOTH the weight-side AND vision-side
  libraries** — the strongest "genuinely new object" certificate; the eigvec bank ships as a named
  successor target. Honest caveat: image_mean at 2.97× is a borderline near-miss (a weak hint of
  image-mean alignment, below the frozen 3× bar).
- **Arm N synthesis:** the coherent-spread CARRIER is named (spike-subspace energy) but the SPIKES
  themselves are unidentified — the carrier of the spread is the spikes' energy, yet what the spikes
  ARE stays open (a coherent, non-trivial asymmetry).

### Arm B — GREEN, verdict **H_scattered**
- Witness-set geometry: mean_min principal angle = 0.959 rad ≈ Haar → the 4 SPECTER witnesses are
  DIRECTION-IDIOSYNCRATIC, NOT a compact low-dim control surface. "Bounds every compact-boundary
  story" — the model's worst-case directions are generic scatter, not a named surface.
- Install-tracking: rho_S(install success, witness alignment) = **−0.764** (shuffle_p 1.0 for the
  positive test → install_tracks=false). The κ-probe sweep shows install success (yes-fraction 0.235→0)
  DROPS as probes align with the witnesses → installability ANTI-correlates with worst-case alignment
  (it avoids the witness directions, doesn't ride them). The negative tracking is itself informative.
- **d_eff correction (disclose):** d_eff = 537.6, NOT ≤4 as B-2c reasoned — d_eff=2/CV² is unbounded,
  and it is huge here because the 4 adversarial witnesses all cause SATURATED near-maximal damage
  (~1400–1600 log1p_dppl → tiny CV). d_eff reflects damage-saturation, not spatial dimensionality; it
  does NOT inform the verdict, which the ANGLE clause carries (as B-2c said it would, for the right
  reason). B d_eff overflow bug fixed (expm1 of ~10^3 log1p → OverflowError; compute d_eff on the log1p
  family directly).

### Arm X operator legs — diagnosis converged (3 hypotheses, first two wrong)
- Round 1 (KV-cache dropping the jvp tangent): WRONG — use_cache=False left q_analytic≈2.1e-6.
- Round 2 (Gemma-2 logit soft-capping flattening the analytic Jacobian): WRONG — un-capped operator
  ALSO gave q_analytic≈2.1e-6 (capped q_fd=1403, uncapped q_fd=1350; analytic ~0 both).
- **Round 3 (REAL root cause, confirmed by the first-order diagnostic): bf16 precision loss in the
  double-backprop.** The injection connects at first order (∂loss/∂coef finite, coef_grad_none=False,
  g_analytic ~7× g_fd same sign), but the analytic SECOND derivative ∂²loss/∂coef²=vᵀHv underflows in
  bf16 → h_analytic≈−1.2e-3 vs h_fd≈−0.52 (both soft-cap on/off). "Fine at 1st order, ≈0 at 2nd
  order" is the textbook bf16-double-backprop-underflow signature; PG1 certified in bf16 because its
  operator scale survived, PG2's underflows. Fix (final attempt): run the OPERATOR pass (FD check,
  Lanczos, mode_matvec/quadform, kernel fields) in fp32; ppl anchor + Leg A stay bf16; honest-VOID
  fallback if fp32 also underflows. Diagnostic banked at both precisions (first_order_bf16/fp32 +
  h_rel_err). Re-running. This corrects the round-2 soft-cap note above (soft-cap was NOT the cause;
  it was a bf16 precision issue) — a caught-error-is-a-win of the process, reported in full.
- **Round 3 fp32 result — DECISIVE, but toward an HONEST VOID.** fp32 did NOT certify either, yet it
  reframed everything: in fp32 q_fd DROPPED from 1403 (bf16) to **0.02157**, so the bf16 q_fd=1403 was
  itself a BF16 FINITE-DIFFERENCE ARTIFACT (not real curvature). Meanwhile q_analytic stayed pinned at
  ~2.09e-6 across BOTH bf16 and fp32 → NOT a precision issue. The analytic form is ~10^4× smaller than
  even the fp32 FD (0.0216) — a residual scaling mismatch, unmoved by disabling cache / soft-cap / bf16.
  **FINAL (per the pre-committed last-attempt rule): the operator legs are an HONEST, richly-diagnosed
  VOID.** The SPECTER analytic-operator instrument (validated on PG1/Gemma-1) does NOT transfer to
  PG2/Gemma-2: across 4 hypotheses the analytic vᵀHv ≠ the FD, the failure characterized (first-order
  connects, second-order mismatches; not cache/soft-cap/precision) but not fully resolved. Full
  diagnostic banked at both precisions. **Arm X FINAL: Leg A two_regime_energy LANDS-ELSEWHERE
  (pg1 H_two_regime → pg2 H_flat, the first measured cross-model scope boundary); operator_ordering /
  kernel_theorems / midstack_spike_depletion = honest instrument-scoping VOID; stiff_carries_writeside
  = VOID (no PG2 FT adapters). n_lands_elsewhere=1.** §11 P11: "≥1 law lands elsewhere" HIT; the
  "replicate" leg of P11 did not (two-regime landed elsewhere; operator legs VOID). The operator laws'
  PG2 replication remains OPEN — a successor with a Gemma-2-native operator instrument (or a resolved
  scaling of this one) is the named next step; the honest VOID is the truthful current state.

### ★ Arm H SEALED — the MDE headline — GREEN, verdict **H_ordered-broad** (12/12 scored, 0 VOID)
- **median k_half = 350** (CI [350, 679]) → H_compact's named killer (k_half > 150) FIRES cleanly.
  Small cores do NOT carry: median excess vs band is +0.005 (k=5) → +0.033 (k=50) → +0.130 (k=350)
  → +0.143 (k=679). Most of the gain lives at k ≥ 350.
- **band^stiff cleared at n=3 rungs** (k=20 [.007,.031], k=50 [.012,.019], k=350 [.026,.083]) → the
  Q-eigenvalue ORDERING is functionally REAL (top-k beats random-within-stiff) → NOT set-property.
- **excess_679 vs band = +0.143** (CI [0.094, 0.187], CLEARS) → CARRY re-detects on the sealed-12
  (H_carry-fails does NOT fire). The discovery-6 rehearsal landed H_carry-fails (weaker set); the
  sealed-12 is CARRY's strong 12/12 set where the substructure reproduces — the discovery↔sealed
  difference is itself informative and predicted (P2).
- per-FT k_half: 350 for 7 FTs, 679 for 5.

**THE HEADLINE FINDING.** The 679-dim stiff map is REAL and its eigenvalue-ordering MATTERS, but
fine-tuning's skill is stored BROADLY across it with a GRADED profile — **there is no compact handle.**
The map is a map, not a handle. The gain-vs-k profile (rising slowly, mass at k ≥ 350) is the named
object; the successor asks *what sets its shape* (off the Q-spectrum magnitude — even random-within-stiff
nearly matches top-k at most rungs).

**§11 unblind (predictions journaled before the read):**
- P1 (R-H sealed): author's original credence H_compact 0.45; my rehearsal-informed credence
  H_set-property 0.50 / H_carry-fails 0.30 / H_ordered-broad 0.15 / H_compact 0.05. **Result:
  H_ordered-broad** — a MISS on BOTH top priors, landing on the middle branch I gave 0.15. A genuine
  "lands elsewhere": the truth surprised the favourite (H_compact) AND the rehearsal-favourite
  (H_set-property). The most productive kind of row (feedback_truth_is_the_win).
- P2 (CARRY re-detect): **HIT** (median excess_679 +0.143, CI-lo 0.094 > 0; 12/12 range-passed).
- Mission third-leg ("the map becomes a handle"): NOT cleared — H_compact was the bar-clearing world
  and it is killed. But H_ordered-broad is a real MECHANISM fact (skill stored ordered-graded-distributed,
  not compact) — the mission's central question, reported neutrally-to-positively.
- Arm T launched with frozen K* = **20** (smallest rung clearing BOTH bands; H_ordered-broad path).

### Arm T (R-T) — GREEN, verdict **H_shared-substrate**
- diag_dominance **1/30** (p=1.0), deletion selective **0/6** → NOT portable modules (H_modules
  killed). own_drop 0.007–0.019 vs ppl_drop 0.5–1.6 → the small core is a high-stiffness backbone,
  not the task-carrier. Census: cross-FT core overlap **0.831 ≫ Haar 0.027** (the 6 cores are nearly
  the same subspace) but overlap U_wr only 0.037 / U_unt 0.035 → a distinct SHARED top-stiff object,
  neither the consensus write nor the conserved core. Coheres with R1: broad storage ⇒ the K*=20 core
  is a shared backbone, not a handle. P3 (H_modules) MISS, P4 (cores=U_wr slices) MISS.

## ★ CLOSEOUT (2026-07-14) — execution complete, all 8 arms verdicted

| arm | frozen verdict | one-line |
|---|---|---|
| Gate-0 | green | ppl 22.4258 = CARRY anchor; swap-shell reproduces a CARRY cell delta 0.0 |
| H disc | H_carry-fails (rehearsal) | rule rehearsal on the weaker 6; informs, not the verdict |
| **H sealed (MDE)** | **H_ordered-broad** | the map is real + ordered but skill is BROAD — no compact handle |
| T | H_shared-substrate | K*=20 cores = one shared backbone, not portable modules, not U_wr/U_unt |
| Q | H_none-ranks | benignity escapes all 4 candidates; δ dose-response real but not direction-pure |
| N-a | H_carrier-named | coherent-spread carrier = top-8-spike-subspace energy (named; thin) |
| N-b | H_spikes-new-object | L0 spikes escape both libraries — genuinely new |
| B | H_scattered | witnesses are generic scatter; install anti-tracks (ρ −0.764) |
| X | Leg-A lands-elsewhere; operators VOID | first cross-model boundary + honest operator-instrument VOID |

- **§11 grid:** P1 MISS (both priors), P2 HIT, P3 MISS, P4 MISS, P5 MISS, P6 PARTIAL, P7 HIT,
  P8 MISS, P9 MISS, P10 MISS, P11 PARTIAL, P12 HIT. Miss-dominated exactly as pre-registered.
- **IFF-bar:** predictive+novel across the board; the bar-clearing H_compact "handle" is KILLED ⇒
  practical leg is a redirection ⇒ DIAGNOSTIC on the strict handle bar, a genuine mechanism result.
- **Process:** D-suite 27/27 + offline gate (rel_err 7e-9) pre-GPU; 6 driver-level wiring bugs
  caught+fixed mid-run (Xet-download, CPU/CUDA device, d_eff expm1-overflow, PG2-operator-instrument,
  JSON int/str key; the frozen SPEC unchanged throughout — every fix R-W2-legal). Every result
  scrutinized against its frozen null; every miss reported as the correction it is.
- **Artifacts:** result `2026-07-14_handle_result.md`; 15-figure suite `results/handle_figures/out/figs`;
  banks `results/handle_{gate0,offline,h_disc,h_sealed,t,q,n_carrier,n_spikes,b,x}`; registries
  `RESEARCH_INDEX.md` (§5 item 15, §6 codes) + `studies/lineage/README.md` updated. Open remnant: what
  sets the gain-vs-k profile's shape; a Gemma-2-native operator instrument for Arm X's operator laws.

### Critic pass (§9.6 critic-before-belief) — DONE
Independent adversarial critic verified every headline number against the 10 banked `metrics.json`
and re-derived every §6 verdict from the frozen `handle_core.py`. Bottom line: **"unusually
disciplined" — every verdict is the frozen rule's output on the banked numbers; NO fabricated/
misquoted headline number; NO verdict flips; all four flagged confounds (R3 one-sided threshold,
R6 d_eff saturation, R8 census construction, R7 operator VOID) disclosed.** Post-critic fold (5
prose-precision corrections, all verdict-neutral, applied to the result doc + RESEARCH_INDEX):
(1) R7 ratio DIRECTION inverted — the FD is ~10⁴× the analytic vᵀHv (fp32), not the reverse (the
analytic is the smaller); (2) R4 disambiguate n — spike_p8 named on the n=9 g-sweep, c1_rows
continuity is n=6; (3) R6 "0.959 ≈ Haar" → "0.62× Haar, above the compact-surface bar" (witnesses
moderately clustered, just not enough to clear the ≪-Haar bar); (4) R8 own-drop low end 0.0017
(gqa), not 0.007; (5) R7 soften "2nd-order doesn't connect" — the fp32 scalar 2nd-derivative
connects to ~9%, only the operator quadratic form fails (localizes the failure to the wiring).
Critic named R4 the thinnest genuine result (already labeled hypothesis-to-confirm) — no
favourite-inflation, no premature unification. HANDLE execution + closeout COMPLETE.
