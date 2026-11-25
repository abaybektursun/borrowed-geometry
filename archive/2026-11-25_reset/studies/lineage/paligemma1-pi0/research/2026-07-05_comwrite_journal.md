# COMWRITE — execution journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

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

## 2026-07-05 — entry 2: dry-run green; Arm-A smoke green; B/C drivers; 5-finder review + fix pass

- **Dry-run gate (§10.1) GREEN** on r7i (`results/comwrite_dryrun`): 47/47 across the three
  suites (core 18, surgery 13, adjudicate 16). Module sha256s banked in `dryrun.json`.
- **Arm-A pipeline smoke GREEN** (`results/comwrite_a_smoke`, r7i.4xlarge; 3 FTs
  {vqav2,textvqa,cococap} × {q_proj,down_proj} × L0-1, --no-hop --no-origin-g2b): full
  PASS 1/2/3 executed, `metrics.json` complete (A1 verdicts, A2 both-null tree stats, A3
  ladder → k*, A4 origin rows), basis bank synced to S3. Numbers carry NO scientific
  weight (n=3); the wiring observation: the NEW output-side Gram runs, and A1 existence
  cleared its Haar band at every smoke cell.
- **Arm B/C drivers implemented** (`comwrite_b_cells.py`, `comwrite_c_probe.py`) — GPU
  compositions of the tested pure parts; they consume the anatomy artifact (roster, k*,
  excluded pairs, banked LOO/full bases) + the Gate-0 item bank. Runnable only post-A3,
  post-freeze.
- **Five-finder code review + fix pass** (commit `5b4bcbb`). Confirmed + fixed:
  (1) donor FT loaded UNPINNED in B → ΔW could silently desync from the banked LOO bases
  (now pinned to the anatomy sha; + a base-sha provenance assert vs the invcore-FUNC
  artifact); (2) gradient projection ran in bf16 → per-step in-span leak biasing the
  off-cell toward H_channel-not-necessary (projection now fp32-internal, tested at bf16);
  (3) cross-task NLL was never measured → H_interface (prediction C7's signature) could
  die by instrument omission (teacher-forced gold-answer NLL instrument added to B);
  (4) A1-excluded pairs were left unconstrained in C's into-cells → inflated
  channel-sufficiency (now zeroed); (5) `pycocoevalcap` absent from the AMI → every CIDEr
  eval would crash (SH.install_pg() added to B + Gate-0 GPU stage); (6) damage_carried
  fired on f_ppl≈0 or ppl improvements (FT-damage guard + one-sided rule added — a
  pre-freeze tightening of §5.3's literal text, journaled here); (7) one cross-task gain
  labeled H_interface (now requires zero gains; one gain = H_mixed); (8) A2 collapsed the
  beats-one-null middle case into the star branch (now three-way with AMBIGUOUS_ONE_NULL);
  (9) shuffle's injection support differed from shared under exclusions (source now rolls
  past excluded layers; excluded targets inject 0); (10) Gate-0's endow_r stage silently
  no-opped without --endow-r-s3 (now fail-loud); plus efficiency/reuse: rows streamed once
  per job (was per-cell ≈9×), single eigh per (L,t), no 256MB pairwise temporaries in
  PASS 3, SH.fetch/_seed_for/gauge_rmt.subspace_overlap deduplicated, kr KeyError on
  coarse grids fixed, item-half size asserts + realized-n disclosure added.
- **Declined findings** (with reasons): deleting `consensus_gram`/`topk_trace_share`
  (definitional, tested API; the job's term-sum is the LOO-required form); c_probe's
  d=2048 constant (architecture constant, guarded by the projection assert).
- **OPEN pre-freeze items:** (i) **Arm-C reference-band binding** — endow_r_r0's default
  artifact has NO pg1 init row and its statistic is an adapter-relearn on a swap-shell
  (not like-for-like with C's full-weight PG1 probe). Resolution at Gate-0: an ENDOW-R
  pg1 re-run, or re-basing the instrument gate on C's own unconstrained cell —
  whichever, journaled BEFORE the C freeze. The job now refuses to run without an
  explicit --recipe-binding disclosure. (ii) Gate-0 has no RefCOCO-seg evaluator
  compatibility check — acceptable only while the backup-roster pivot is unused; add
  before any donor swap. (iii) §9 lit gate + §12 re-affirmation still pending (freeze
  blockers by checklist).
- **Adjudicator precedence + damage-guard = executor-resolved §5.3 clarifications**, made
  pre-freeze and visible in module docstrings + tests; the full flag dict is always
  reported so mixtures stay visible.
- **Post-fix dry-run gate GREEN** (`results/comwrite_dryrun3`): 51/51 (core 19, surgery 14,
  adjudicate 18) — one intermediate red was the new bf16 test's own per-element atol (two
  independent bf16 roundings exceed 1e-2 on O(1) entries); re-bounded as relative
  Frobenius error at `2c5d52c`. Code state at this entry: `main..science/comwrite` =
  d6822fd…2c5d52c, all py_compile + remote suites green, fleet idle.

## 2026-07-05 — entry 3: §9 lit gate RUN (claim-level); pre-freeze re-scoping applied

Claim-level verification pass (web, method-section-level — never titles). All four §9-named
works are REAL: Damirchi et al. arXiv:2512.22511 ("Decomposing Task Vectors for Refined
Model Editing"); "Shared LoRA Subspaces for almost Strict Continual Learning"
arXiv:2602.06043; "Model Merging in the Essential Subspace" arXiv:2602.20208; "Fine-tuning
Happens in Tiny Subspaces" Zhang et al. ACL 2023 arXiv:2305.17446.

**Leg verdicts (frozen scoping, applied mechanically per §9):**
- Leg (a) causal identity adjudication — **CONSISTENT-WITH** (no relabel). Damirchi 2025
  substantially anticipates the shared/unique surgery design (shared-only / unique-only
  cells, cross-task + general-knowledge readouts, CLIP/Flux/LLaMA-2) and reads shared =
  transferable skill. **Mandatory pre-label: if Arm B lands H_shared-skill, that branch is
  predicted-by Damirchi** — the novel axes are damage-carrier / format-interface /
  entangled adjudication with the ppl-damage cell, on a 24-FT same-base VLM family with a
  consensus eigen-subspace + LOO discipline. Also cite: TALL-masks arXiv:2405.07813,
  SafeLoRA arXiv:2405.16833 (projection surgery separating damage from task — precedent for
  the H_damage-carrier branch's practical reading), Gueta arXiv:2302.04863.
- Leg (b) channel sufficiency — **CONSISTENT-WITH** (no relabel). No prior full-weight
  gradient projection into a FROZEN basis from other parties' fine-tuning deltas found; but
  qualitative sufficiency is anticipated in prompt space (IPT arXiv:2110.07867) and LoRA
  space (EigenLoRAx arXiv:2502.04700). **Mandatory pre-label: a positive C verdict is
  reported as an EXTENSION of IPT/EigenLoRAx-type sufficiency to full-weight frozen
  third-party consensus bases**, never as a new phenomenon. GaLore arXiv:2403.03507 =
  mechanics precedent only (self-derived subspace).
- Leg (c) paired anatomy (avoid-U_unt ∧ concentrate-U_wr, incl. the hop row) —
  **NOT-ADDRESSED** as the specific joint claim; the looser conserved-basis theme must cite
  "Pretraining Induces a Reusable Spectral Basis…" arXiv:2605.07302 and Subspace-Boosted
  Merging arXiv:2506.16506 (rank collapse of merged experts ↔ U_wr existence, already
  scoped not-novel).
- Three of the four named works are Dec 2025–Feb 2026 — concurrent-work framing is
  appropriate in the result doc, but they precede this freeze and are cited.

## 2026-07-05 — entry 4: ARM A FREEZE (comwrite-a-freeze-2026-07-05)

Checklist (spec freeze list, per arm): §3 ledger re-grepped ✓ (manual + gate0 26-symbol
mechanical, `results/comwrite_gate0_cpu2`); Gate-0 items needed by A ✓ (roster+SHAs
re-pinned from the GAUGE artifact `gauge_full/out/cs/gauge_cs.json`, LIVE HfApi cross-pin
clean, 12/12 split agrees; π0 sd 18×7 asserted @ sha 25c379b5, `results/comwrite_gate0_pi0`);
weight-free dry-runs green ✓ (51/51, `comwrite_dryrun3`); lit gate run + re-scoping applied ✓
(entry 3); journal open since entry 1 ✓.

**Frozen Arm-A analysis parameters** (recorded pre-run; all in `comwrite_a_anatomy.py` at
the tagged SHA): roster = the 24 GAUGE repos in sorted order; k_grid = 1,2,4,8,16,32,64,128;
A1 existence = top-k trace share > Haar-band p99.5 AND z ≥ 3 at k_ref = 16 (types failing →
excluded from surgery, listed); n_null = 64 Haar draws per (L,t); mean-direction cosine on
the top-1 eigvec; LOO stability at k_loo = 16 vs the k/d floor; A3 sealed ladder = mean
sealed-half energy capture in the discovery basis, k* = smallest k reaching ≥0.9 of the
k=128 pooled value; A2 = GAUGE-TREE CCC + triple on the LOO-residual family at k*,
n_null_tree = 200, three-way verdict (inside-both → star; beyond-both → structure;
beyond-one → AMBIGUOUS); A4 = overlap vs residual-side top-k* eigenspace of W_PG1 and
W_gemma-2b vs k/d floor; A5 = energy-fraction of the π0 hop into U_wr(k*) vs 8
matched-random spans, layer-bootstrap, EXPLORATORY (n=1 hop); seed = 1337.

**§12 re-affirmed before Arm-A unblind** (C0–C4 verbatim as authored in the spec): C0 yes
all types, MLP strongest; C1 residual CCC falls into the null band; C2 NOT rank-1,
saturation at k≈16–32; C3 origin overlap above floor but modest; C4 hop row ABOVE chance.

## 2026-07-05 — entry 5: Gate-0 COMPLETE (all stages green)

- CPU stages (`results/comwrite_gate0_cpu2`): ledger 26/26; roster 24 FTs live-pinned ==
  GAUGE artifact (zero drift), 12/12 split agrees; items 3×2048 streamed + FRESH salted
  halves banked (`items_{vqav2,textvqa,cococap}.json`); ENDOW-R n8k artifact banked
  (sha256 recorded). One re-run was needed: the first attempt died at 90-min budget INSIDE
  the π0 stage (items streaming consumed most of the budget) and an earlier attempt
  FileNotFound'd on the N5C roster path (`studies/` never ships in the pg code tarball) —
  fixed by re-pinning the roster from the GAUGE S3 artifact, which is what the spec said
  to do anyway.
- π0 stage (`results/comwrite_gate0_pi0`): remap + assert_18x7 ok @ sha 25c379b5.
- GPU stage (`results/comwrite_gate0_gpu`): **ppl gate delta 0.000** (22.4258 vs the
  invcore-FUNC artifact value — exact instrument reproduction, eager); donor dynamic
  range GREEN ×3 with non-overlapping 95% CIs (vqav2 base 0.564 → ft 0.936; textvqa 0.128
  → 0.829; cococap CIDEr 0.356 → 1.306). Source: gate0.json artifacts at the prefixes
  above. No backup-roster pivot fired.
- **Arm A launched** post-freeze-tag at `results/comwrite_a_anatomy` (r7i.8xlarge, full
  roster, n_null=64, hop + origin enabled).

## 2026-07-06 — entry 6: Arm-A run 1 budget-killed at 67/126; performance restart (freeze2)

- The first full Arm-A run (`results/comwrite_a_anatomy`) hit its 12 h budget mid-PASS-2
  (exit 137, 67/126 matrices; capacity fallback had landed it on r7i.4xlarge). Cost
  drivers, measured from the wall-clock: (i) the sequential Haar null band — 64 draws ×
  24 QRs of 2048² per (L,t) ≈ 10–15 min each; (ii) `mean_direction`'s full SVD of
  16384×2048 MLP matrices; (iii) full eigendecompositions where only top-128 eigvecs are
  needed.
- **Fixes (computational ONLY — every frozen statistical parameter unchanged: n_null=64,
  k-grid, z≥3+p99.5 rule, k* selector, seeds, roster):** process-parallel null draws
  (deterministic `SeedSequence(seed_m).spawn` per-draw seeds, single-threaded BLAS per
  worker, same `_haar_gram` construction); `mean_direction` via the residual-side Gram
  top-eigvec (mathematically identical to the SVD direction); `u_wr` via scipy
  subset-eigh (top-k only). The null RNG STREAM differs from run 1's sequential stream —
  disclosed; no verdict of run 1 was banked.
- **Disclosure:** run 1's partial PASS-2 output (67 cells' A1 shares/z, all beyond-band)
  was visible in logs before the restart. A1 is weight-space descriptive with frozen
  label rules; no §12 row was scored; no rule was changed in response.
- Re-tagged **comwrite-a-freeze2-2026-07-06** at the fixed SHA (GAUGE freeze2 precedent);
  dry-run gate re-run post-change; run 2 launched with a 24 h budget and a
  larger-instance preference list.

## 2026-07-06 — entry 7: post-A execution runbook (mechanical; frozen order §10)

Arm-A run 2 in flight (`results/comwrite_a_anatomy2`, i-0eea36b5cac15ecb4, 24 h budget).
On its GREEN metrics.json (k* = K, bases banked in `out/scratch/`), execute IN ORDER
(A2/A5 verdicts are read at closeout, never before the B/C freezes):

1. **B offline gate** (CPU): `pg run infra.aws_pg.jobs.comwrite_b_cells --type r7i.4xlarge
   --no-weights --s3-prefix results/comwrite_b_offline --budget-min 90 --args "--donor vqav2
   --half disc --offline --k K --cells identity,shared,residual,ft,em_random@0,em_random@1,em_random@2,random@0,shuffle@0
   --anatomy-s3 s3://pg-lineage-769063704696/results/comwrite_a_anatomy2/out
   --gate0-s3 s3://pg-lineage-769063704696/results/comwrite_gate0_cpu2/out"`.
2. **B freeze tag** `comwrite-b-freeze-<date>` after: offline gate green; δ recipe (in
   `comwrite_b_analysis.py` docstring, entry 6 above) re-affirmed; §12 C5–C8 re-affirmed.
3. **B discovery** (GPU, g6e.8xlarge,p5.4xlarge; ~3 jobs):
   - vqav2 (full ladder): cells `identity,ft,shared_k1,shared_k2,shared_k4,shared_k8,shared_k16,shared_k32,shared_k64,shared_k128,shared,residual,em_random@0,em_random@1,em_random@2,random@0,shuffle@0` (`shared` w/o suffix = k*), budget 420.
   - textvqa + cococap: cells `identity,ft,shared,residual,em_random@0,em_random@1,em_random@2`, budget 300 each.
   All with `--half disc` + the two artifact prefixes above.
4. **C instrument gate + cells** (GPU, any time post-A): cells `unconstrained@0` first
   (the gate), then `into@0,off@0,into_random@0,into_random@1,into_random@2`;
   `--k K --n-train 8000 --steps 2000 --lr 1e-4 --batch 4
   --endow-r-s3 s3://pg-lineage-769063704696/results/endow_r_r0_n8k/out/metrics.json
   --recipe-binding "budget n_train=8000 from endow_r_r0_n8k artifact; mechanics = trainscaffold_reach frozen defaults (steps 2000, lr 1e-4, batch 4, SGD m=0.9); gate = self-referenced unconstrained CI-lo>0 ∧ artifact pg1 S_recover CI-lo>0 (entry 3 binding)"`.
   C freeze tag `comwrite-c-freeze-<date>` before dispatch; C9 re-affirmed.
5. **Discovery adjudication** (`comwrite_b_analysis`, disc only) → promote ≤8 label-critical
   cells → **sealed pass once** per donor (`--half sealed`, promoted cells only) → re-run
   `comwrite_b_analysis` with both halves (BH within the promoted family, confirm()).
6. **Figures** (`comwrite_figures` with a/b/c prefixes), **closeout**: numbered Results doc
   (`2026-07-XX_comwrite_result.md`), §12 grid filled 1:1, critic audit + post-critic figure
   regeneration, RESEARCH_INDEX + both READMEs in the same commit.

## 2026-07-06 — entry 8: ARM A UNBLIND (run 2 GREEN, `results/comwrite_a_anatomy2`, exit 0)

All numbers from `out/metrics.json` at that prefix (126/126 cells; 24-FT roster; n_null=64).

- **A1 existence:** 126/126 (L,t) cells beyond the Haar band (z ≈ +300…+590) — the commons
  exists at EVERY type including the five never-verdicted ones (v/o/gate/up/down).
  Excluded set EMPTY. Mean share@16 by type: q .216, k .229, v .230, o .186, gate .155,
  up .166, down .130 — attention ≥ MLP. **C0: existence yes (hit); "MLP strongest" (miss —
  MLP is weakest).**
- **A3 / k*:** pooled sealed out-of-sample capture 0.034 (k=1) → 0.286 (k=128), chance
  k/2048; the frozen ≥0.9-of-k128 selector fires only at k=128 ⇒ **k* = 128**. Not rank-1
  (C2 hit) but NO saturation by k=128 (C2's "saturates at k≈16–32" miss) — the common
  write is high-dimensional/diffuse, though 4.6× chance out-of-sample at k=128. Per-cell
  top-1 mean-direction cosines are high (type means .64–.96), so the TOP direction is
  star-like while the energy beyond it keeps accumulating.
- **A2 star test:** intact CCC 0.8946 (beats cloud δ_UM .7063 AND perm δ_UM .1267 —
  GAUGE-R3's tree-likeness replicates); LOO-residual family CCC 0.9017 ALSO beats both ⇒
  **verdict: tree_structure_beyond_commons — H_star-topology KILLED (C1 miss).** The
  family's hierarchical geometry does NOT live in the star around U_wr; logged as the
  exploratory object the frozen rule names.
- **A4 origin:** overlap(U_wr(128), base top-128) ≈ .15–.21 vs floor .0625, and nearly
  identical for W_PG1 vs W_gemma-2b ⇒ above-floor-but-modest (**C3 hit**: geometry-funneled,
  not geometry-determined; the funnel predates VL alignment).
- **A5 hop row (EXPLORATORY, n=1):** π0-hop energy into U_wr(128) above the matched-random
  mean at EVERY type with non-overlapping CIs (e.g. q .147 [.115,.190] vs rand .0625;
  down .094 [.087,.100]) ⇒ **C4 hit** — the robot hop RIDES the commons while (ENDOW-J3)
  avoiding U_unt: the two-sided anatomy row lands.
- §12 rows C0–C4 scored at closeout exactly as above (2 hits, 2 halves, 1 miss on the
  A-side — critic-corrected tally; the grids keep working).
- **Downstream consequence:** k_C = k* = 128 for Arm C; B's k* cells run at k=128 (the
  banked bases carry exactly 128 columns); the vqav2 ladder's shared_k128 ≡ the k* shared
  cell (dispatched once as `shared`).

## 2026-07-06 — entry 9: ARM B + ARM C FREEZE (comwrite-b/c-freeze-2026-07-06)

**B freeze checklist:** ledger ✓; Gate-0 ✓ (items halves banked + hashed, donor ranges
green, ppl instrument exact); dry-runs green ✓ (51/51 + the b_analysis suite dispatched at
`comwrite_dryrun5`, gate: must be green before any SEALED adjudication runs); **offline
gate GREEN** (`results/comwrite_b_offline`: identity injects 0.0 bitwise; shared 423.64 +
residual 1051.40 = ft 1475.04 additivity; em draws ×3 all energy-matched at 423.64;
unscaled random 92.10 = ft·128/2048 exactly chance; shuffle 139.11; and shared/ft = 0.287
independently reproduces A3's sealed 0.286 capture at k*=128); δ/band recipe frozen (entry
6 + `comwrite_b_analysis.py` docstring: em-envelope bands, capped-log₁₀ ppl cap=1e4,
energy_ok rule, BH q=0.10 on sealed score legs); lit-gate re-scoping applied ✓ (entry 3:
H_shared-skill branch pre-labeled predicted-by Damirchi).
**§12 re-affirmed for B (C5–C8 verbatim):** C5 H_damage-entangled primary; C6 I non-zero
subadditive on score, ≈additive on damage; C7 no cross-score gains, NLL texture moves;
C8 damage strongest in v/o+MLP surgery. (C8's location sub-arm: DEFERRED-DISCLOSED — the
frozen budget prioritizes the primary four-cell contrast ×3 donors + ladder; the
attention/MLP/v-o partial surgeries run only if budget remains after the sealed pass, else
C8 scores UNRUN.)
**C freeze checklist:** instrument binding resolved (entry 3); k_C = k* = 128 (A3);
recipe = budget n_train=8000 from `endow_r_r0_n8k` + trainscaffold mechanics (steps 2000,
lr 1e-4, batch 4, SGD m=0.9); full-24 U_wr basis (probe task outside the family);
into-cells zero excluded pairs (none exist — excluded set is EMPTY); fp32 projections.
**§12 re-affirmed for C (C9 verbatim):** into-U_wr(k*) recovers ≥ half of unconstrained
savings and beats into-random; author confidence genuinely low.
Tags: `comwrite-b-freeze-2026-07-06`, `comwrite-c-freeze-2026-07-06`. Execution: two
server-side pipelines (NEVER-MISS orchestration) — B discovery (vqav2 ladder 16 cells +
textvqa 7 + cococap 7) on g6e.8xlarge; C (unconstrained + into + off + into-random×3) on
p5.4xlarge (P quota — concurrent with B's G quota).

## 2026-07-06 — entry 10: B DISCOVERY unblind + calibrated bands RECORDED (pre-sealed)

B discovery pipeline GREEN 3/3 (`results/comwrite_b_disc/out/{vqav2,textvqa,cococap}`).
Formal adjudication (`results/comwrite_b_verdicts_disc`, frozen rules, disc half only) —
**recorded BEFORE the sealed pass is read** (the sealed pipeline is running on a separate
instance; no sealed number has been fetched):

| donor | disc label | em score band | em ppl band | key numbers (disc) |
|---|---|---|---|---|
| vqav2 | **H_damage_carrier** | [.0842,.1546] | [−.0001,.0021] | gains ft .315 / sh .269 / re .178; dppl sh .248 / ft .360 (sh = 69% of FT damage); ncross=1 |
| textvqa | **H_shared_skill** | [.0324,.0932] | [−.0056,−.0052] | gains ft .614 / sh .512 / re .339; NO FT damage (f_ppl −.008); ncross=2 |
| cococap | **H_shared_skill** | [.0744,.1577] | [−.0072,−.0061] | gains ft .743 / sh .708 / re .461; no damage; ncross=2 |

Family label (≥2 rule): **H_shared_skill (robust)** — the branch the §9 lit gate
pre-labeled predicted-by Damirchi (entry 3); the novel texture is the DONOR-GRADED mixture:
the damage-carrier pattern appears exactly where the FT itself carries LM damage (vqav2),
and the em-random null is far from trivial (an energy-matched random 128-dim projection of
ΔW alone lifts the donor +.08–.15 — the band floor the real cells must clear, and do).
Interaction terms: SUPERadditive on donor score (vqav2 +.132, textvqa +.236, cococap
+.426 — shared and residual overlap in function; C6's "subadditive" sign is a miss),
≈additive-to-mildly-subadditive on damage (vqav2 −.078). vqav2 ladder: donor gain AND
damage grow monotonically with k (k=1 already gives +.165 score / ppl 28.3).
Promoted sealed set (≤8/donor, staged pre-unblind): identity, ft, shared, residual,
em_random×3 per donor. dryrun5 (incl. the BH suite) GREEN before any sealed adjudication.
F-A1/2/3 figures rendered from the A artifact (`results/comwrite_figs_a`).

## 2026-07-06 — entry 11: B SEALED CONFIRMATION + BH (the Arm-B result)

Sealed pass: vqav2+textvqa via the sealed pipeline (`results/comwrite_b_sealed/out/`);
cococap via a standalone relaunch (`results/comwrite_b_sealed_cococap/out`) after the
pipeline box's donor-FT HF download stalled ~45 min at 0% (box killed, journal-disclosed;
the fresh box fetched instantly — infra flake, no data touched). Adjudication:
`results/comwrite_b_verdicts_full/out/metrics.json` (both halves; BH q=0.10 over the
promoted sealed score legs; dryrun5's b_analysis suite was green first).

| donor | disc | sealed | stands | BH |
|---|---|---|---|---|
| vqav2 | H_damage_carrier | **H_damage_carrier** | **YES** | task_carried_score p=.0025 ✓ |
| textvqa | H_shared_skill | **H_mixed** | NO (ncross 2→1 on sealed) | — |
| cococap | H_shared_skill | **H_shared_skill** | **YES** | cross gains p=.0005/.0015 ✓✓ |

**Family label: NONE on sealed** (1-1-1; the frozen ≥2 rule withholds it — the discovery
family label H_shared_skill did NOT survive; per-donor labels are the result, and the
no-rule-swap clause makes textvqa's sealed H_mixed the reported label with its disc label
as exploratory texture). Sealed key numbers: vqav2 gains ft .324 / sh .260 / re .189,
dppl sh .248 vs ft .360; textvqa ncross fell to 1 (its vqav2-cross gain missed the band);
cococap sh .731 ≈ ft .742 with both cross gains standing.
**Reading (per-donor, all under the k*=128 LOO decomposition):** the common write carries
task-general VL capability (cococap, confirmed; textvqa, texture) and — exactly where the
fine-tune damages the LM — it carries that damage too, SEPARABLY from the task (vqav2
confirmed: base+residual keeps 58% of the task gain at 9% of the damage (critic-corrected from 59%)). The §5.3
practical flag fires: the subtract-the-commons surgery recipe earns a confirmatory
successor (flagged, NOT asserted — per spec).

## 2026-07-06 — entry 12: C pipeline LAUNCHED; C8 location sub-arm queued post-C

- Arm-C pipeline running (`results/comwrite_c_cells`, i-0f129789fc957c248, 6 cells
  {unconstrained, into, off, into_random×3}, 18 h budget).
- The DEFERRED C8 location sub-arm (entry 9) fits the frozen B GPU budget (~1 GPU-h; §13
  allows 20–35 for B, ~17 spent) → queued to run right after C frees the GPU: vqav2 disc,
  cells shared+residual, three type-groups via the new `--surgery-types`
  (q,k,v,o / gate,up,down / v,o) — the partial-surgery pairs ride the excluded-pairs rule
  (shared→0, residual→ΔW off-group), exactly §5.1's sub-arm.
- Result doc DRAFTED at `2026-07-06_comwrite_result.md` (A+B sections final incl. the §12
  grid rows C0–C8; R8/C9/C10 pending Arm C; draft-status line removed at closeout).

## 2026-07-06 — entry 13: ARM C — INSTRUMENT-NULL (the frozen §6 pivot fires)

The unconstrained reference cell completed
(`results/comwrite_c_cells/out/unconstrained/metrics.json`): held-out blank-image MMLU
step-0 26.10 (n=456; PG1's LM is near the 25% chance floor — forgetting_locus's damage,
re-observed), best-checkpoint 26.32 @ step 1500; **G = +0.22 pts, paired-item bootstrap CI
[−4.39, +5.04] → CI-lo ≤ 0 ⇒ gate condition (i) FAILS.** Train-CE fell 1.72 → 1.26 — the
probe learns its training set while held-out stays flat: the TRAINSCAFFOLD memorization
signature, disclosed as the identification reading. Condition (ii) — the ENDOW-R n8k pg1
premise — HOLDS (S_recover 0.775, boot CI [0.697, 0.857], recomputed from that artifact):
PG1 is relearnable under the REFERENCE instrument (adapter r512 on the text swap-shell);
it is C's full-weight-on-full-multimodal-MMLU instrument that lacks dynamic range at this
frozen recipe. **Verdict: INSTRUMENT-NULL — the arm reports and stops (§6); the write-
channel question (C9) is UNADJUDICABLE at this instrument; no H_channel-* label is
concluded in either direction; the origin axis takes NO evidence from C.** Per §13 the
remaining budget does not roll: the pipeline box was killed mid-into-cell (its partial
data is discarded as uninterpretable under a null instrument; ~1.5 GPU-h spent of the
25–40 budgeted). §12: C9 scores INSTRUMENT-NULL; C10's "practical surgery recipe does not
clear this round" is met in the letter (nothing cleared FROM C) while B's vqav2 carrier
result flags the surgery successor independently.

## 2026-07-06 — entry 14: location sub-arm (C8) + CLOSEOUT

- Location pipeline GREEN 3/3 (`results/comwrite_b_loc/out/{attn,mlp,vo}`; vqav2 disc,
  k*=128, shared+residual per group via `--surgery-types`). **The damage lives in the
  MLP-commons:** mlp-shared donor .785 @ ppl 30.19 (dppl .130 of the full-commons .248);
  attn-shared .695 @ 23.37 and vo-shared .658 @ 23.29 (~.02 each). Complement:
  base+(ΔW−MLP-commons) = donor .827 @ ppl 26.05 — 94% of the gain at a sixth of the FT's
  damage (disc-only, one donor, disclosed). §12-C8 = HALF (MLP yes, v/o no).
- Final figures rendered (`results/comwrite_figs_final`): F-A1/2/3, F-B1×3, F-B2, F-B3,
  F-C1.
- Result doc finalized (`2026-07-06_comwrite_result.md`, status CLOSED): R1–R9, §12 grid
  filled 1:1 (2 hits, 4 halves, 4 misses, 1 instrument-null), compute realized ≈15.5 GPU-h.
- RESEARCH_INDEX + studies/lineage/README updated in the closeout commit (same commit as
  this entry, per the registry-drift rule). Critic audit + post-critic figure regeneration
  follow as the last act before the workstream is called done.

**Arm-C reference-band binding RESOLVED (pre-freeze):** `endow_r_r0_n8k` (the powered run)
HAS the pg1 init row (inits base/random/pg1/pi0, n_train=8000). Frozen binding: budget
n_train=8000 read from that artifact; mechanics = trainscaffold_reach frozen defaults
(steps 2000, lr 1e-4, batch 4, momentum 0.9, SGD); instrument gate = (i) C's own
unconstrained cell shows G = best-ckpt − step-0 with CI-lo > 0 (self-reference per §6's
own full-FT-vs-adapter threat row) AND (ii) the artifact's pg1 S_recover CI-lo > 0
recomputed from `endow_r_r0_n8k/out/metrics.json` (the reference instrument's premise that
PG1 is relearnable). No cross-instrument number is imported as a threshold (firewall rule).

## 2026-07-06 — entry 15: CRITIC AUDIT + post-critic pass (closing act)

Adversarial critic verified EVERY load-bearing number in the result doc against its S3
artifact (R8's bootstrap CI reproduced bit-exact; all four freeze tags verified in git).
**All headline verdicts stand** (labels, BH passes, k*, INSTRUMENT-NULL, star-kill).
Seven prose/derived-number defects found + fixed in the doc and this journal: R1 z-range
was a stale carry-over (+300…+590 → +211…+1505); R4's percentages half-mixed (83→80%,
59→58% sealed); R5's "within their bands" replaced with the artifact-true one-sided-guard
wording (cococap f_ppl is marginally above its em band but fails the frozen damage guard);
R4's em-lift range widened to cover textvqa (+.06–.12); R2's null δ_UMs now quoted
per-family; compute-realized reconciled (C ≈ 1.5 GPU-h; B figures = instance-hours, entry
12's "~17" was a budget-minute sum); entry 8's A-side tally corrected (2 hits, 2 halves,
1 miss). Figures re-rendered post-critic (`results/comwrite_figs_final2`) per the
post-critic-regeneration rule — figure inputs are artifacts, not prose, so panels are
unchanged; re-render is the compliance act. WORKSTREAM CLOSED.
