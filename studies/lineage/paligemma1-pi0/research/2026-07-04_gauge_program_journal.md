# GAUGE — program journal (append-only; never backfilled)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Spec (entry one): `studies/lineage/paligemma1-pi0/research/2026-07-04_gauge_program_spec.md`.
Dispositional-journal rule: this journal is live from day one; every milestone appends here, with
UTC + SHA at each freeze. §11 predictions are re-affirmed/amended (timestamped) before each probe's
real statistic is computed. Numbers are recomputed from artifacts at read time, never quoted from
prose.

---

## 2026-07-04 — Gate-0 (program), authoring + implementation

**Worktree.** `science/gauge` branched from `science/latablate` tip (`25e6cf5`). All GAUGE code
lives here; the shared main worktree is never touched.

**Reuse ledger re-grep (§14) — verified present on `science/latablate`:**
- `infra/aws_pg/jobs/invariant_core.py` — `PG1_REPO`, `_load_decoder`, `_decoder_matrices`,
  `_ftype`, `_delete_cache`, `_consensus_gram`, `_haar_gram`, `_null_band`, two-pass streaming.
  ✓ (the GAUGE jobs import the loader/matcher/cache-delete helpers directly.)
- `infra/pg/reuse_estimators.py` — `haar_null` (:153), `haar_null_for` (:242), subspace overlap. ✓
- `infra/pg/weight_diff.py` — `compute_weight_diff` (:67), `_participation_ratio` (:48). ✓
- `infra/pg/relaw.py` — `select_predictor_r` (:181), `law_verdict` (:229), `bh_fdr` (:213),
  `loo_sign_stable` (:193). ✓ (P5 reuses verbatim.)
- `infra/aws_pg/jobs/relaw_reads.py` — banked SAV pool read surface. ✓
- `infra/pg/latablate.py::singular_spectrum` (:171) — pure ESD math (object retired, function
  reuse-allowed). ✓
- `infra/pg/savb.py` — `subspace_overlap` (:45), `loo_r2` (:126), `delta_loo_perm` (:134),
  `spearman`. ✓
- `infra/pg/w15_carrier.py::svd_fp64` (:66), `infra/pg/gain_routing.py::_svd_fp64` (:59). ✓

**GATE-0 DEFECT #1 (spec §14 / §2 / §12.0) — the 24-FT manifest source, FIXED.**
The spec repeatedly names `2026-06-13_invariant_core_metrics.json` as the file holding the 24-FT
repo+SHA manifest (`base_repo`/`base_sha`/`cloud_repos`/`cloud_shas`). It does **not**. That file is
the phase-1 SUMMARY: `object="invariant_core_phase1"`, and `fine_tunes` is the STRING
`"24 google/paligemma-3b-ft-*-224 (the N5c cloud)"` — there is no `cloud_repos`/`cloud_shas` list.
- **Resolution (SIMPLEST, reuses the proven pattern):** the GAUGE jobs enumerate the 24 `-224`
  fine-tunes **live via `HfApi`** and pin their SHAs at run time — exactly as
  `invariant_core.py::main` already does when `--ft-tasks` is empty. The run's own output JSON banks
  `cloud_repos`/`cloud_shas` (like `invariant_core.json`), so the roster+SHAs are frozen *per run*.
- The **roster** of 24 repo-ids is independently available (cross-check) in
  `2026-06-02_n5c_cloud.json::members` (24 dicts, each with `repo_id`).
- The **12/12 discovery/confirmation split** is a deterministic `sha1(repo_id)` in
  `gauge_common.sha1_split` — it needs only the repo-id strings, so no banked SHA list is required
  and the split is reproducible across runs.

**GATE-0 finding #2 — P4 task-cluster labels located.** `2026-06-02_n5c_cloud.json::members`
carries a `task_distance` field (values `near`/`far`) per `repo_id`. This is the frozen task-type
cluster-label source for P4's within-cluster control (§7.2). If the larger cluster is < 8 members
the control is reported UNTESTABLE (frozen rule), not skipped.

**GATE-0 note #3 — P4 read-family rows (S_action/S_vl draw banks on `science/inherit`).** Per §0
retirement compliance these are Gemma-1 objects, but they are not present in this worktree; P4's
ΔW-family row (the primary) is unaffected. The read-family rows are an optional `--draw-bank` path
that asserts-if-missing rather than blocking the probe.

**Implementation status (this session).**
- `infra/pg/gauge_common.py` + `tests/test_gauge_common.py` — shared spine (roster split,
  key parsing, firewall, Gini/participation-ratio). py_compile ✓.
- `infra/pg/gauge_cs.py` + `jobs/gauge_cs.py` + `tests/test_gauge_cs.py` — P1 (the MDE), the
  reference implementation. The load-bearing move: by rotation-invariance the spectrum-matched null
  concentration is **basis-independent** — one null band serves every fixed-basis class, and the
  random-K class sits in it by construction (that is what calibrates the incoherent floor).
  py_compile ✓.
- `infra/pg/gauge_{fix,rmt,tree,fun,dist}.py` + jobs + tests — P2–P6, implemented against the same
  house style. [status appended as each lands + is reviewed]
- `studies/.../2026-07-04_gauge_p0_coverage_audit.md` — P0 deliverable (blind; no measurements).

**NOT YET DONE (pre-freeze gates remain; nothing has been unblinded).** No probe has been frozen,
no `gauge-<probe>-freeze-<date>` tag exists, no real statistic has been computed, no GPU/CPU job has
been launched. The per-probe freeze sequence (Gate-0 → weight-free dry-run green → offline gate for
GPU probes → tag+SHA+UTC → null calibration → discovery/single-shot → promote → sealed) is pending.
The weight-free dry-run suites (`tests/test_gauge_*.py`) are authored to run on a remote `pg` CPU
box (torch/numpy are large libs — never run locally per repo policy); they are the §12.1 gate and
have not yet been executed.

**§11 predictions:** authored, unchanged; will be re-affirmed (timestamped) immediately before each
probe's null-calibration/unblind, per §12.

### 2026-07-04 ~22:42Z — weight-free dry-run gate (§12.1) GREEN

Ran `gauge_drytest` on r7i.4xlarge (CPU, `--no-weights`), py3.12 / numpy 2.4.6 / scipy 1.17.1.
**All 7 suites pass (111 tests).** The gate earned its keep across 3 iterations:
- **Real core bug caught:** `gauge_fix._block_col_cost` (a module-level fn) used `np.asarray` with no
  inner `import numpy` and no closure scope → `NameError: 'np'` in EVERY `mlp_align`/`attn_align`
  call (8 fix tests). This also broke the real P2 job. Fixed (commit after the gate's 2nd run). An
  AST closure-aware scan of all 13 modules confirmed no other missing-inner-import bugs (the other
  `np`-uses are closures over an enclosing `import numpy as np`, or explicit `np` parameters).
- **2 test-calibration fixes:** P3 planted spike 25→80 (25 sat at the MP/BBP bulk edge σ≈33; energy
  grazed 0.05); P6 adversarial power-iteration 60→300 steps, tol 1e-3→5e-3 (edge-gap convergence).
Nothing frozen or unblinded — this gate only proves the pure logic before any weight/GPU spend.

### 2026-07-04 ~23:00–01:00Z — real-weight WIRING smokes (3 FTs) + engineering fixes

Before committing to full 24-FT streams I smoke each probe's real-weight path on 3 FTs
(vqav2/ai2d/gqa). The smokes caught bugs the weight-free gate structurally cannot (job wiring,
memory, real-shape performance) — exactly their purpose:
- **`cs` `KeyError: 'p50'`** — the null band emitted `p50.0` (float pct) but the job read `p50`;
  the weight-free tests never referenced `p50`. Fixed (int pct key).
- **`fix` OOM (SIGKILL 137)** on r7i.4xlarge — the planted-gauge positive control ran a full
  16384-hidden Hungarian (2 GB cost matrix) even though real MLP is UNALIGNED at the default
  `max_hidden`. Guarded the control by `max_hidden` (teeth already proven weight-free); full runs use
  r7i.8xlarge. Real-arch catalogue dry-run + identity (attn γ=0.0) + MQA geometry (8/1/256) all
  validated at job startup.
- **`cs` performance** — the per-FT null band (48 Haar-QRs of 2048² per FT) projected to ~17 h at
  24 FTs. Re-reading §4.3, the null is specified **per (matrix-type, class) cell**, not per FT — so
  per-FT was both slower and over-granular. Replaced with `null_band_pooled` (draws cycle over the
  discovery FTs' real spectra, once per cell) + cached base-SVD / random-K bases (FT-independent).
  ~15× faster; weight-free tests added for both. Re-validated via the smoke pipeline.

**Compute-scope decision (full runs).** CPU is the constraint: an exact 16384-wide Hungarian (P2)
and 16384-wide `svdvals` × 24 FTs × perms (P3) are many-hour operations. Following the invariant_core
precedent (which staged q/k/v/o first, the MLP arm separately) and the spec's own §4.3/§5.4
budget-cap disclosures, the full runs scope P1/P3/P4/P2 to the **four attention types (q/k/v/o)** —
well-defined bases, affordable, the primary result. The 16384-wide MLP is a **disclosed staged
extension** (opt-in `--dim-cap 16384` / `--types …gate,up,down` / `--max-hidden 16384`), not a silent
omission. P2's MLP-hidden gauge is UNALIGNED by default regardless (§5.4).

**Orchestration.** The Standard On-Demand vCPU quota + 3–7 min instance drain make >1 concurrent
r7i flaky, so probes run as a **server-side pipeline** (one self-terminating instance, sequential
steps) per the aws-pg NEVER-MISS guidance — not laptop-tethered concurrent launches.

### 2026-07-05 02:32:57Z — FREEZE: P1–P4 weight-space battery

All four CPU probes' real-weight wiring validated on 3-FT smokes: **cs** (`GAUGE_CS_OK`; per-cell
q/k/v/o output, random-K correctly flat, consensus inflated-by-construction at n=3), **rmt**
(`GAUGE_RMT_OK`; MP bulk fit + fit-quality gate firing on the MLP types), **tree** (`GAUGE_TREE_OK`;
CCC + both nulls + task-cluster labels; at n=3 real≈null≈1 → detect=False, the null-cloud
calibration working), **fix** (`GAUGE_FIX_OK`; catalogue function-preserving on the real arch, MQA
geometry 8/1/256, identity γ_attn=0, planted-skip, `promoted=[]`). Pre-freeze engineering fixes (all
smoke-caught; **none touch the frozen decision rules or estimands**): cs `p50` key; cs per-cell
pooled null (`null_band_pooled`, ~15× faster and §4.3-correct — the band is per (matrix-type,class),
not per FT); fix planted-control guard + attention-only bundling (two r7i.4xlarge OOMs on the
16384-wide MLP); tree S3 cluster-metadata fetch (pg ships only `infra/`).

**FROZEN at SHA `cd96496966b5089a8d5546c3d4626c3bb2779711`, UTC `2026-07-05T02:32:57Z` — tags
`gauge-{cs,rmt,tree,fix}-freeze-2026-07-04`.**
- **Roster (frozen, explicit `--ft-tasks`):** the 24 `n5c_cloud.json` FTs
  (ai2d, aokvqa-da/mc, coco35l, cococap, docvqa, gqa, infovqa, nlvr2, ocrvqa, okvqa, refcoco-seg,
  rsvqa-hr/lr, scicap, science-qa, screen2words, stvqa, tallyqa, textcaps, textvqa, vizwizvqa,
  vqav2, widgetcap) — reproducible, identical across probes, no live-enumeration drift.
- **Split:** deterministic `sha1(repo_id)` 12/12 (`gauge_common.sha1_split`), computed at each job's
  Gate-0.
- **Scope (frozen):** attention types q/k/v/o (well-defined two-sided bases, affordable). The
  16384-wide MLP is a **disclosed staged extension** (opt-in `--dim-cap`/`--types`/`--max-hidden`),
  never silently omitted; P2's MLP-hidden gauge is UNALIGNED by default (§5.4).
- **Decision rules frozen in code before any real statistic:** δ_CS/δ_GF/δ_RMT/δ_UM formulas;
  discovery_clear/detection predicates; BH q=0.10; MP fit-quality abort gate; the pooled-null and
  cached-basis math.
- **§11 predictions re-affirmed, UNCHANGED:** G1 (P1 no-detection, base-SVD largest sub-threshold,
  random-K flat), G3 (P2 H_coordinates-physical), G5 (P3 DETECTION — a reproducible small-energy
  outlier family), G6 (P4 H_flat-family), G10 (program tally = 1, P3).

Full pipeline launching: `results/gauge_full` (cs→rmt→tree→fix, 24 FTs, attention scope).

### 2026-07-05 ~03:1xZ — full run in progress; SEALED-confirmation implementation gap found + fixed

The full run's **cs (P1) discovery result** (24 FTs, 12/12 split) landed:
- **random_k 0/72 cleared, median gini-excess CI-lo −0.003** (flat — the incoherent floor);
- **entry 0/72, −0.008** (flat);
- **base_svd 43/72 cleared, +0.016** (weak concentration in the base model's coordinates);
- **consensus 72/72, +0.24** (strong — but the family's OWN basis; leakage-suspect until the
  out-of-sample sealed test). Promotion took the top-3 consensus cells.

**Implementation gap (caught here, fixed).** The cs and rmt JOBS computed the discovery stage +
promotion but did **not** run the §4.4/§6.2 **sealed-half confirmation** — so their outputs were
"discovery texture," not detections (§2). This is a spec-required stage my job scaffolding omitted
(a corner I will not cut). **fix already runs its sealed pass; tree is single-shot (no sealed).** I
implemented the sealed confirmation in cs + rmt (reusing the in-run scratch — the consensus basis is
fit on the discovery 12 and the concentration re-measured on the held-out sealed 12, i.e. the direct
**leakage test**; detection = sealed CI-lo > δ under BH(q=.10) + the secondary/overlap gate).

**Integrity.** The change ADDS the missing implementation of an already-frozen rule; it does NOT
alter any decision threshold (δ_CS/δ_RMT), predicate, estimand, roster, or split. It was written
before any sealed statistic was seen (only the discovery stage was visible, and the discovery
results cannot tune the frozen sealed predicate). cs+rmt will be **re-run under a re-freeze tag**
`gauge-{cs,rmt}-freeze2-2026-07-04`; fix+tree stand from the first run. Disclosed, not smoothed.

### 2026-07-05 — EXECUTION COMPLETE (all 6 probes) + program adjudication

Full results + the §11 grid + the §10 tally are in `2026-07-05_gauge_results.md` (numbers recomputed
from artifacts under `s3://…/results/gauge_{full,cs_sealed,fun,dist}/out/`). Verdicts:
- **P1 GAUGE-CS** — **H_no-hidden-basis** (incoherent axis: random-K + entry FLAT). A real shared
  structure IS confirmed out-of-sample (consensus energy basis, sealed p=0.000), but it is
  energy-coherent (= invariant_core's), not a hidden incoherent basis.
- **P2 GAUGE-FIX** — **H_coordinates-physical** (γ=0 disc+sealed; no architecture-gauge component).
- **P3 GAUGE-RMT** — **H_non-MP** (MP fit rejects 100% → abort-to-descriptive; spectra are not a
  noise pile). Top subspaces reproducible beyond the Haar floor (the same shared component).
- **P4 GAUGE-TREE** — detection-grade ultrametricity (CCC 0.90 ≫ cloud-null 0.72) but exploratory-
  strong (n=24 single-shot, weak 23/24 cluster control) and most parsimoniously a **star topology**
  from the shared component (triple≈0). Excluded from the tally by design.
- **P5 GAUGE-FUN** — **H_deflation-deepens**: all 4 function-space metrics have large ΔLOO-R² but
  are LOO-UNSTABLE → no stable predictor; reachability not cheaply predictable in either space.
- **P6 GAUGE-DIST** — **H_no-premium**: adversarial ε* ≪ random (direction-specific) but the
  locality premium clears only 1/3 supports (< the ≥2 rule) → un-editability is not locality; the
  QEC frame is pruned.

**Program tally (§10) = 0 detections of a structure hidden from the current instruments →
H_intrinsic over the covered scope.** The weight-space "distributed/full-rank" reading is a property
of the object across {basis-incoherence, entry, architecture-gauge, RMT bulk/outlier, ultrametric
geometry, function-space divergence, edit-locality}; the one real structure (a shared low-index
heavy-tailed energy component) is confirmed out-of-sample but already instrument-visible. §11 grid:
G0/G1/G2/G3/G7/G8/G9 ✓, G5/G6/G10 ✗ (P3 not MP; P4 not flat; tally 0 not 1). No output asserted at
the predictive∧novel∧practical bar (explore arm by construction).

**Engineering bugs caught + fixed during execution (all disclosed, none altered a frozen rule).**
Weight-free gate: `_block_col_cost` missing `import numpy` (degenerate aligner). Real-weight smokes:
cs `p50` band key; cs per-FT→per-cell null (§4.3-correct + ~15×); fix planted-control OOM +
attention-only bundling (2× r7i.4xlarge OOM); tree S3 cluster-metadata (pg ships only `infra/`).
Job gaps: cs/rmt SEALED confirmation was unimplemented (added, reused scratch). GPU: P5
hf_online_setup-before-transformers ordering (wikitext offline 401); P6 full-graph→per-window
backward + full-D vector CPU-offload (44 GB OOM → ~14 GB, fits g6e). Adjudication: the cs secondary
(participation-ratio) sign check was **degenerate** (required PR-excess>0, but concentration lowers
PR) — corrected to PR-excess<0; the banked excesses are unchanged, the MDE conclusion is robust
either way (random-K flat). Data gaps: P5 `S_boot` (G noise band) unbanked → disclosed conservative
σ_G proxy (range intact at SNR 3.65 regardless).

**Scope disclosures (frozen).** Weight-space probes = attention types q/k/v/o (16384-MLP a staged
opt-in). P4 single-shot exploratory. P5 σ_G proxy + text-shell. P6 bf16-precision floor on small ε*,
single model. P4 read-family (S_action/S_vl) rows not run (not in worktree). All parked frames (§13)
stand; scale/coarse-graining remains the named uncovered axis (G0).

---

## 2026-07-04 (later) — probe implementations reviewed + compiled

- **P3 GAUGE-RMT** (`gauge_rmt.py` + job + test): MP bulk fit (aspect-ratio-correct edges, σ² fit on
  the central quantile range), entry-permutation edge-buffer + E_out null, outlier-subspace
  reproducibility vs a Haar floor (reuses `reuse_estimators.haar_null` ρ_L with a flat rank-k
  spectrum — a valid reduction: a random k-frame's projection energy onto a fixed k-frame IS the
  mean-sq principal-angle cosine), MP fit-quality abort-to-descriptive gate. Reviewed, py_compile ✓.
  Handles the wide MLP types natively (RMT needs only singular values, no full basis).
- **P4 GAUGE-TREE** (`gauge_tree.py` + job + test): pure-numpy UPGMA cophenetic + CCC + triple
  statistic, matched-Gaussian-cloud null (dimension-matched; the affine-invariance of CCC under
  average-linkage means only the cloud DIMENSION is load-bearing) + label-permutation null,
  testability-gated within-cluster control. Reviewed, py_compile ✓. Single-shot n=24 (disclosed
  exploratory-strong).
  - **DISCLOSURE (P4 cluster control is weak).** The frozen `task_distance` labels in
    `2026-06-02_n5c_cloud.json::members` are **`near` (23) / `distant` (1)** — not the `near`/`far`
    pair the spec brief assumed. The largest cluster (`near`, 23) IS testable (≥8) but is ~the whole
    24-FT family, so the within-cluster re-test has minimal power to adjudicate
    H_task-cluster-trivial. This is a **data property to disclose in the P4 result**, not a code
    defect (the label reader is value-generic); it weakens — does not invalidate — the control. An
    external FT family with balanced task types is the promotion path (already the §7.3 disclosure).
- **P1 reference hardening.** Defaulted `gauge_cs` job to the 4 attention types (max dim 2048, both
  singular bases fully defined + affordable); the 16384-wide MLP types are gated behind `--dim-cap`
  (a full orthogonal completion at 16384 is a 2 GB factor with an arbitrary large-side basis) —
  staged exactly like invariant_core did q/k/v/o then the MLP arm. P3/P4 are unaffected (they need
  only singular values / inner products, not full bases).
- **P5 GAUGE-FUN** (`gauge_fun.py` + job + test): 4 pure metric kernels (D_KL symmetrized-KL,
  D_rep 1−linear-CKA, D_fisher diagonal-Fisher-weighted distance, D_ntk top-r gradient-subspace
  principal-angle via `savb.subspace_overlap`), a range gate (banked-G SNR ≤ 1 → H_range-bound), and
  the menu→verdict wiring reusing `savb.delta_loo_perm` + `relaw.{bh_fdr,loo_sign_stable,law_verdict}`
  VERBATIM. D_ntk rank frozen at the RELAW rank-grid midpoint (no post-hoc `select_predictor_r`
  fishing). GPU eval-only job with a mandatory offline gate; forwards run the Gemma-1 decoder in a
  `gemma-2b` shell, text-only, `attn_implementation="eager"`, on the banked probe stream with
  `prompt_sha` asserted == banked. Reviewed, py_compile ✓ (verified `delta_loo_perm` returns
  `r2_base`/`r2_aug`/`delta`/`p_perm` — all consumed keys exist).
  - **GATE-0 DEFECT #4 (disclosed, handled fail-loud).** The range gate needs a per-unit G
    measurement-noise band σ_G, but the savc pool SUMMARY (`savc_metrics.json`) **drops** the banked
    SAV bootstrap `S_boot`; it lives in the per-unit `unit_*.json` artifacts
    (`outcomes.16000.S_boot`). The job takes `--unit-artifacts` and reads σ_G = (hi95−lo95)/(2·1.96),
    **failing loud if absent** (never fabricated); the offline gate discloses the dependency and only
    a clearly-labeled planted σ is used when artifacts aren't supplied (offline dry-run only).
- **P6 GAUGE-DIST** (`gauge_dist.py` + job + test): the bisection edit-search harness (frozen
  4-decade log grid, ≤6 interior forwards, floored/saturated → SUPPORT-UNRESOLVED disclosure),
  random + adversarial (power-iteration on P_S·H·P_S) support directions, premium ratio π(S),
  count-matched random-edit reference band, √(n_S/n_global) overlay, budget-doubling + 3-seed
  controls, frozen detection rule. Pure core is type-agnostic in the edit vector (a model-sized
  global edit stays a torch tensor, never forced through fp64 numpy). GPU job on `gemma-2b`
  (Gemma-1, 18L — firewall asserted), text-only eager NLL-shift readout, offline `--gate`. Reviewed,
  py_compile ✓.
  - **DISCLOSURE (P6 PG1 row).** §9.2 registers the PG1 row's readout as VQA discovery-half soft
    accuracy, which is **non-differentiable** and cannot drive adversarial gradient ascent. PG1 is
    wired as an EXPLORATORY next-token-NLL proxy (PG1 blank-image multimodal forward), with the
    soft-accuracy readout deferred to a successor (recorded in the job's `disclosure` field). The
    registered `gemma-2b` primary readout is fully wired and differentiable.
- **P2 GAUGE-FIX** (`gauge_fix.py` + job + test): the frozen Gemma-1 symmetry catalogue — MLP
  hidden-unit permutation, GQA-consistent attention-head permutation (query heads within kv-group,
  kv-groups with their query blocks), RMSNorm-gain ↔ positive-diagonal scale transfer, and the
  (optimizer-excluded) residual-channel permutation — each with a numerical function-equivalence
  check (`catalogue_dry_run`, asserted at job startup; attention checked with RoPE both on and off).
  Aligners: Hungarian (`scipy.optimize.linear_sum_assignment`, verified available via
  `lm_feature_drift.py`) for MLP + two-stage GQA, closed-form positive transfer for norm; every
  aligner clamps to the identity so γ∈[0,1] by construction. Overfit-null (spectrum-matched Δ) +
  planted-gauge positive + identity controls; δ_GF + discovery/sealed detection. Reviewed (each
  generator's equivariance algebra hand-verified), py_compile ✓.
  - **GQA geometry:** head/kv counts not verifiable from a checked-in config, so the generator is
    **parameterized** by (n_heads, n_kv, head_dim) and the job asserts `q_rows==n_heads·head_dim`,
    `k_rows==n_kv·head_dim` at load (Gemma-1 MQA = 8 heads / 1 kv / 256, consistent with
    invariant_core's kv-rows=256 preflight) — fail-loud, never guessed.
  - **Operational fix I applied:** lowered the job's `--max-hidden` default 16384 → **4096** so
    Gemma-1's 16384-hidden MLP is **UNALIGNED by default** (an exact Hungarian on 16384 units is a
    2 GB cost matrix + O(n³) per (layer,FT,null-draw) — an autonomous-run footgun). Attention + norm
    gauge always run; MLP-hidden gauge is an explicit opt-in (`--max-hidden 16384`) or a successor's
    approximate re-basin matcher. This IS the §5.4 budget-cap-mitigation, made safe-by-default.

**Implementation complete.** All 7 deliverables authored + reviewed + py_compile-clean: P0 audit
doc, program journal, `gauge_common` + P1–P6 (`gauge_{cs,fix,rmt,tree,fun,dist}`) each as core + job
+ weight-free test. Still PENDING (the execution phase, downstream + autonomous): per-probe freeze
tags, remote weight-free dry-run gate (`pytest`), GPU offline gates (P5/P6), null calibration, and
the discovery/sealed statistics. Nothing unblinded.
