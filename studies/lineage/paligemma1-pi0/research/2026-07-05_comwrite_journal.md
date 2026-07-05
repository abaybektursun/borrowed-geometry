# COMWRITE — execution journal

Live from day one (journals-always-on). Spec: `2026-07-05_comwrite_spec.md`. Branch
`science/comwrite`, worktree `../ntm-frozen-gemma-comwrite`, base `b7b1c d4` (PR #95 merge —
the spec's required branch base). No arm is frozen yet; nothing here is a result.

## 2026-07-05 — entry 1: spec adopted; §3 ledger re-grepped; NEW surfaces implemented

- **Ledger re-grep (Gate-0 item, done mechanically + by hand).** Every §3 REUSED symbol
  verified present at `b7b1cd4`: `invariant_core.{_consensus_gram,_bottom_topk_eigs,_haar_gram,
  _null_band}`, `gauge_cs.{consensus_bases,coeffs}`, `gauge_tree.{gram_to_distance,
  ccc_with_nulls,…}`, `gauge_common.sha1_split` (the 12/12 FT split), `endow_transplant.
  {projector_from_basis,build_cell}`, `inherit_pg1.{load_pg1,eval_pg1,ppl_gate}`,
  `projector_ablation.build_tasks`, `xgen_install_fperp.build_before_after_pg1`,
  `reuse_estimators.{reuse_stats,haar_null}`, `pi0_port.{remap_backbone_lm,decoder_matrices,
  assert_18x7}`, `relaw.project_grad`, the `trainscaffold_reach` per-step projection pattern,
  `savb_unit`/`endow_r_r0` (Arm-C probe surfaces). `comwrite*` confirmed ABSENT before scoping
  (NEW-item check). `comwrite_gate0.py::LEDGER` re-asserts all of this at run time.
- **NEW code (committed `d6822fd`):**
  - `infra/pg/comwrite_core.py` — U_wr defined once: residual-facing consensus Gram
    (input side q/k/v/gate/up = invariant_core's matrix; output side o/down = the NEW variant),
    additive per-FT Gram terms (LOO = sum-minus-one, never a recompute), top-k extraction,
    energy capture (rho convention), A3 ladder + the frozen ≥90%-of-k128 k* selector,
    mean-direction cosine, subspace overlaps, and the Arm-C ONE-sided gradient projection
    (`project_grad_residual`, into+off partition).
  - `infra/pg/comwrite_surgery.py` — the §5 cell builder {identity, shared, residual, ft,
    em_random, random, shuffle}: fp32 on state-dicts → cast back, P_wr side convention,
    excluded-(L,t) rule (shared→0 / residual→ΔW, so shared+residual=ΔW globally), energy
    bookkeeping, exact 18×7 key/shape/dtype preservation with non-targets bitwise base.
  - `infra/pg/comwrite_adjudicate.py` — §5.3 predicates + frozen-precedence label map
    (H_entangled → H_damage_carrier → H_damage_entangled → H_shared_skill → H_interface →
    H_inert → H_mixed), capped-log₁₀ damage variable, interaction term, sealed `confirm`
    (no rule swap), ≥2-donor `family_label`.
    **Executor-resolved fork (disclosed):** §5.3's iff-conditions can co-occur (e.g.
    damage-carried ∧ ≥2 cross gains); the spec says labels are mutually exclusive as primaries
    but does not order them. Precedence frozen at authoring in the module docstring, full flag
    dict always reported so mixtures stay visible.
  - Jobs: `comwrite_dryrun.py` (the §10.1 gate, endow_dryrun pattern),
    `comwrite_gate0.py` (§10.0: mechanized ledger, roster+SHA live re-pin from the N5c
    artifact + GAUGE 12/12 split, FRESH salted item halves — `sha1('comwrite|'+hash)`, NOT
    inherit_core's unsalted split which would reproduce INHERIT's seals — ENDOW-R artifact
    read, π0 18×7, GPU ppl gate |Δ|≤0.5 vs invcore-FUNC, per-donor FT-vs-base dynamic range
    with non-overlapping CIs), `comwrite_a_anatomy.py` (Arm A: A1/A2/A3/A4/A5 in one CPU
    streaming job, invariant_core two-pass spill; every Gram 2048² regardless of type).
- **Tests:** `infra/pg/tests/test_comwrite_{core,surgery,adjudicate}.py` — planted-structure
  Gram recovery both sides, LOO exclusion actually excludes, projector idempotence,
  shared+residual≡ft additivity, em-random energy match, shuffle roll, excluded rule,
  18×7/dtype preservation, every §5.3 label reachable + precedence deterministic, Arm-C
  partition identity. Local = py_compile only (never-run-local); execution on r7i via
  `comwrite_dryrun`.
- **Dry-run job dispatched** to `results/comwrite_dryrun` (r7i.2xlarge, --no-weights).
  Freeze tags remain UNSET until it is green + Gate-0 passes + the §9 lit gate runs.

Open items before any freeze: dry-run green; Gate-0 run (needs GPU stage);
Arm-B cell-eval job + Arm-C probe driver (post-A3 — they consume k* and the banked bases);
§9 claim-level lit pass; §12 predictions re-affirmed at freeze.
