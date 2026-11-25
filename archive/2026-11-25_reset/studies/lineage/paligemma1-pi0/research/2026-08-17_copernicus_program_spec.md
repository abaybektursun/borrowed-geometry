# COPERNICUS — the world-adjudication program (successor to MERCATOR)

**Spec version: v0.6 DRAFT — PRE-FREEZE.** Authored 2026-08-17 under the research-spec
skill. This document is a contract, not a to-do list. It is NOT yet frozen: the §14
freeze checklist (code-surface verification at the freeze SHA, weight-free dry-runs,
reuse-ledger line-checks, ⟦BIND-AT-FREEZE⟧ resolution) must pass first. The iterative
review record (§15) shows four passes folded: a code-surface verification sweep, two
independent different-model adversarial reviews (round 1), a round-2 verification
review of the fold, and a round-3 fold-convergence check — every disposition
recorded in §15.

---

## 0. Status + provenance

- Register: **ATLAS**; all rows tagged `COPERNICUS`. Verdict vocabulary: house standard
  (REFUTER-FIRED / REFUTER-DID-NOT-FIRE / VOID-INSTRUMENT / COVERAGE-IMPOSSIBLE /
  AMBIGUOUS — never "failed/kill/funnel/scorecard" in reports).
- Parent docs: `2026-08-14_queue_addendum_post_start.md` (items 13–89; the assignment),
  `2026-08-17_queue_breakdown_for_successor.md` (the decomposition this roster follows),
  `2026-08-14_director_mining_b1_rowside.md`, `2026-08-16_queue_vastai.md` (boundary:
  V1–V4 belong to SHACKLETON and are NOT re-run here).
- Freeze tag / SHA / UTC: `copernicus-freeze-v0.7` / see the journal's freeze entry (the tag
  points at the commit that carries this line) / 2026-08-17 UTC. Spec version at freeze: v0.7.
- Execution substrate: own worktree `../ntm-frozen-gemma-copernicus`, branch
  `science/copernicus`, created at freeze. Never the shared main worktree.
- Compute: **pg launcher (AWS) ONLY** (user directive 2026-08-17). No vast.ai, no Modal
  (no credits). Default instance g6e class; CPU-only jobs on r7i with `--no-weights`.
- Provenance rule (#6): every number in every result row points to run id + file path +
  commit SHA. **No anchor value in this spec is a baseline.** Where a prior number is
  quoted (e.g. "+49 ppl") it serves only to IDENTIFY the artifact to recompute from; the
  executor recomputes every anchor from its artifact at run time and cites path + SHA.
- Journal: `2026-08-17_copernicus_journal.md`, created at freeze, appended at every
  milestone, never backfilled. Predictions logged BEFORE each unblind (§9), in the
  journal AND in `copernicus_expectations.jsonl` (machine-readable, one row per gate,
  written before the gate's contrast cell is computed — the SHACKLETON pattern).

### 0.1 Executor mandate (verbatim house wording)

The executor cares ONLY about validity, correctness, organization, clarity of work,
quality of code, and lack of bugs. The science and the results belong to the research
director. The executor never interprets a result beyond recording whether pre-registered
gates fired; it never invents a threshold; it halts only on a blocker it cannot resolve,
documented in the journal first.

### 0.2 House rules inherited unchanged

Exact fp32 Adam on every optimizer-mechanics run (`darwin_train.ExactAdam`;
approximate Adam PROHIBITED on CO-A2/M2/M3/M5). TF32 OFF and asserted in every
measurement path. bf16 forward for measurement cells; quantized weights PROHIBITED in
any measurement path except where quantization IS the treatment (CO-V3/V5). Dual-basis
rows (`basis: coord` / `basis: random_ref`) wherever leverage/pinning is claimed.
Elementwise σ²/μ² — never column-summed (M-D18). Gauge function-preservation gates
score against the MEASURED reassociation floor, never an absolute tolerance (M-Q
lesson). `HF_HUB_DISABLE_XET=1` in every downloading job;
`HF_HUB_ENABLE_HF_TRANSFER=1`. `.pgvenv` symlinked per worktree before `pg run`.
Liveness by supervisor heartbeats (`pg liveness`: cpu_seconds/net_rx/io every 30s),
never by job stdout; `pg kill` never fires on advancing counters without `--force`;
poll `out/metrics.json`, never `job.log`. Every consumer takes its producer's S3 prefix
AS AN ARGUMENT and asserts on an empty dependency (M-D99). Fleet loops bind incremental
save before iterating.

## 1. Mission tie-in, question, hypotheses

### 1.1 Mission tie-in

Mission: what fine-tuning preserves/changes + mechanism (predictive ∧ novel ∧ practical).
MERCATOR closed with (a) the mechanism bedrock counted once (rotation/scalarization
releases core delivery; all other banks fall) carrying ONE named unseparated confound —
optimizer degradation (queue item 86); and (b) the payload question — does the sink
carry load-bearing cargo, or is it a parking lot? — explicitly undecided, with the prior
moved toward the deflationary reading by M-9b and the decisive cell named (item 27).
The confirmatory seal (item 19) cannot be authored until both are decided. COPERNICUS
decides them, closes the free/cheap debt tier, and grows the universality censuses.

### 1.2 The decision (Phase 0 #1)

- **CO-A1, all five branches mapped to actions:** SINK-SPECIFIC → the payload register
  opens; world-1/2 language permitted (scoped by family); items 32/34/35 unlock (ONLY
  this branch counts as "non-deflationary" for those unlocks); the public artifact may
  carry protocol-layer language. TRAFFIC → every payload claim demotes program-wide to
  "high-traffic coordinates carry the load"; seal ships mechanism-only; 32/34/35 stay
  closed. EXTREMES → deflationary-adjacent: payload register stays closed, the
  consensus-spectrum-extremes successor question (item 87) charters. ARTIFACT → the
  anchor is re-derived before anything else ships (and per §6.1.1 an anchor
  NON-reproduction is operator drift, not this branch). AMBIGUOUS → payload register
  stays open, item 27 stays queued with the shipped ordering as its prior.
- **CO-A2, all six branches:** MECHANISM-CLEAN → the release bedrock enters the
  mechanism seal. DEGRADATION-DRIVEN → release claims re-scope to "preconditioning
  damage releases delivery"; the seal keeps only the suppression side (Adam-vs-SGD
  motion, address predictability). SPLIT (net/path disagree) → bedrock scoped to the
  delivery definition that holds; the cancellation-geometry finding charters with
  CO-M4. COVERAGE-IMPOSSIBLE (ladders fail to bracket, or the PI precision floor is
  not met on any surviving ladder) → the confound stays OPEN and named; the bedrock
  cannot enter the seal; the dose curve ships as far as it goes.
  VOID-FOR-CONFOUND / AMBIGUOUS → the confound stays OPEN and named; the bedrock
  cannot enter the seal.

A null and a positive lead to different next actions in every branch of both
primaries → the experiment is worth running.

### 1.3 Hypothesis trees (Phase 0 #2–3)

**Payload (CO-A1).** Project rank-k subspaces out of the q/k READ PATH at every layer
of PG1 (the banked FUNC instrument — an activation-side routing ablation, NOT a weight
edit) and compare ΔNLL damage across the adjudicated banks {core, anti, topenergy},
on both equal-width and equal-removed-energy footings:

- **H-P1 (sink-specific load):** ΔNLL(core) exceeds ΔNLL(topenergy) and ΔNLL(anti) by
  the frozen margin, exits the matched-random band, AND the sink-specific component
  survives energy matching (core⊖topenergy exits its band; the equal-ENERGY contrast
  preserves the ordering).
- **H-P2 (traffic account):** damage tracks removed activation energy — at equal
  removed energy topenergy ≥ core, and core⊖topenergy carries no damage beyond random.
- **H-P3 (spectrum-extremes account):** the consensus-Gram extremes behave alike —
  ΔNLL(anti) ≈ ΔNLL(core) within the equivalence band, both above random (item 87).
- **H-P0 (norm/width artifact — the boring one):** every ADJUDICATED bank (core, anti,
  topenergy) sits inside the matched-random band at every unflagged k. (Honest
  register: the banked anchor already disfavors this at small k; §1.4.)

**Mechanism confound (CO-A2).** Fine-tune PG1 under degradation matched to the hadamard
arm's ppl cost WITHOUT touching Adam's denominator:

- **H-M1 (denominator mechanism):** the hadamard replicas sit ABOVE the degradation
  ladders' prediction intervals at their own ppl on the release signature S (core up,
  others not) — degradation dose does not explain the release; it requires
  uniformizing v̂.
- **H-M2 (degradation account):** the hadamard replicas sit INSIDE the ladders'
  prediction intervals on S — "release" was optimization damage wearing a mechanism
  name.
- **H-M3 (partial/undecided):** the regression is imprecise, the ladders fail to
  bracket, or net and path delivery disagree → AMBIGUOUS/SPLIT per §6.2; bedrock
  enters the seal at reduced scope with the attribution reported.

**Boundary (CO-B tier).** Two-source account: interior avoidance is optimizer-made
(basis-bound), boundary (L17) "avoidance" is the unlit complement of concentrated
function-side writes:
- **H-B1 (two-source):** L17 gate/up agreement survives leave-one-out; the output-shadow
  subspace aligns with the shared L17 avoided subspace far above Haar; M-Q release is
  depth-nonuniform (strong interior, weak L17).
- **H-B2 (contamination/artifact):** one repo carries the agreement (LOO breaks it).
- **H-B0 (no shadow):** shadow alignment at Haar; the concentration story stands without
  a function-side account.

Secondary trees (optimizer granularity, linear-path row account, R3 selection clause,
entanglement) are stated arm-locally in §3.

### 1.4 Falsification table (#1)

| Hypothesis | The observation that kills it |
|---|---|
| H-P1 sink-specific load | at the decisive k: the equal-ENERGY contrast shows core ≤ topenergy, or the set-difference cell core⊖topenergy sits inside the random band, or core's ΔNLL margin over {topenergy, anti} fails the frozen floor (§6.1) |
| H-P2 traffic | the equal-ENERGY contrast shows core damage exceeding topenergy's with the core⊖topenergy set-difference cell exiting the random band |
| H-P3 extremes | ΔNLL(anti) and ΔNLL(core) separate beyond the TOST band at the decisive k |
| H-P0 artifact | any adjudicated bank (core/anti/topenergy) exits the matched-random band at any non-saturated k. Honest register: the banked anchor already disfavors H-P0 (its core-vs-random contrast is banked); H-P0 survives only if the anchor fails to reproduce |
| H-M1 denominator mechanism | the hadamard point sits INSIDE the degradation ladder's prediction interval at its own ppl (release explained by degradation dose) |
| H-M2 degradation | the hadamard point sits ABOVE the ladder's prediction interval (release NOT explained by degradation) while every ladder arm's release signature stays flat |
| H-B1 two-source | LOO breaks L17 agreement, OR shadow cos² within Haar band, OR M-Q release depth-uniform |
| Linear-path row account (CO-X3) | mixed-input-corrected o_proj Spearman stays in the q/up band (addendum item 82's named killer: rises to the v/down band → survives; stays in the q/up band → dead) |
| R3 selection clause (CO-M1) | sign-consistency stage adds nothing over the energy filter on BOTH scorers' margins |
| Gauge-granularity law (CO-M2/M3) | converged-Muon cell shows Adam-strength coordinate pinning; or Lion cell shows NO sink (then grid-awareness insufficient — second moment specifically) — either way one branch of the law dies |
| Entanglement optimizer-made (CO-M5) | install/forget entanglement unchanged under BOTH ScalarDenomAdam and SGD |

If no branch of a tree could be falsified by an achievable observation, the arm does not
run — this table is checked per-arm at freeze.

### 1.5 Counting rule (item 19 wording rule, binding)

Within-family consensus over 24 fine-tunes is arithmetic, not 24 confirmations: for
mechanism claims n counts FAMILIES (and optimizer/basis combinations), never fine-tunes.
Every universality statement in COPERNICUS outputs carries its family-n.

## 2. Estimands (#4, #13)

### 2.1 Primary estimand E-A1 (payload)

- **Population:** PG1 (PaliGemma-3B mix-224); the 24-fine-tune delta cloud pinned as a
  frozen (repo, sha) manifest passed to the job as an argument with an exact-set
  assertion (the current instrument discovers the cloud from a live Hub query — that
  is NEW-fix territory, not acceptable at run time); readout corpus = the anchor's
  wikitext construction, byte-identical concatenation/windowing, split D/C by salted
  hash of contiguous window BLOCKS (there are no document ids in this instrument — a
  "document" split would change the windowing and break the anchor preflight;
  block-level is the leakage-safe granularity). Splitter rules, frozen: article
  marker = a raw wikitext row matching `^ = .+ = $` BEFORE the join; a block = the
  token span between consecutive markers; a window spanning a boundary belongs to the
  block of its FIRST token; windowing itself stays byte-identical to the anchor. The
  splitter is NEW code (§14.2, dry-run gated). `--n-ppl-seq` raised so D and C each
  hold ≥120 windows (feasibility checked at stage 1; shortfall → extend the corpus
  slice, journaled).
- **Treatment/contrast:** the banked FUNC operator — rank-k subspace projected OUT of
  the q/k INPUT at every layer (`x' = x − QQᵀx`), identical sites/forward to the anchor
  run. This ablates attention ROUTING only (v_proj/o_proj/MLP read the unmodified
  stream) — every payload sentence carries that site scope, and one SCOPE cell at the
  decisive k applies the same projection to the full residual stream (core + topenergy
  only) as the honest "load-bearing" test.
  **Adjudicated banks:** {core-k, anti-k, topenergy-k} (+ complement32 context row).
  **Instrument-control banks (never in verdict clauses):** topsigma-k (sensitivity
  ceiling / positive control), bottomsigma-k (operator floor: must sit at or below the
  random band, else VOID). **Nulls:** matched-random-k (≥5 draws, NESTED across k —
  one 128-dim draw per seed, first k columns — because the structured banks are nested
  by construction), energy-matched-random-k (≥3 draws, `conserved_core` pattern),
  coordinate-permutation twins of core and topenergy. **Energy cells:** per-bank
  `removed_energy_fraction` from an ACT Gram accumulated on the READOUT corpus D-half
  (NEW re-point, §14.2 — the instrument's stock ACT pass reads MMLU prompts, which is
  kept ONLY for the anchor-configuration preflight; the energy accounting, the
  topenergy bank, and k_b are all wikitext-D quantities, stated so the co-primary
  never divides a wikitext numerator by an MMLU denominator); an equal-ENERGY
  contrast (comparator width k_b chosen so removed D-half energy matches core's at
  the decisive k); set-difference banks core⊖topenergy and topenergy⊖core (project
  out, re-orthonormalize, truncate to common dim). k_b and the set-difference banks
  are STAGE-2 banks: generated and hashed after the D-half energy accounting, written
  into `thresholds.json` before any C-half job (§9.1b). k-grid extended DOWNWARD:
  {2, 4, 8, 16, 32, 64, 128} — the anchor shows the ceiling regime starts by k=8
  (recompute, not quote), so the informative dose region is small k; decisive k for
  the load-bearing contrast stays 128 for anchor continuity.
- **Variable:** ΔNLL = log ppl_ablated − log ppl_clean (nats/token; the per-window
  [nll_sum, n_tok] rows carry it natively) on the confirmation half, paired by window.
- **Intercurrent events:** saturation is GRACEFUL on the ΔNLL scale — cap_sat is a
  reporting flag, not an exclusion; decisive k = largest k at which every ADJUDICATED
  bank is below the flag. Job/loader defect → VOID-INSTRUMENT for affected cells only.
  A bank whose ΔNLL CI covers 0 is reported "no measurable damage" and never enters a
  contrast denominator.
- **Summary measures:** PRIMARY — per-bank ΔNLL with paired-bootstrap 95% CI over
  shared window resamples (`_paired_contrast_ci` extended); plus its
  energy-normalized CONTEXT row (ΔNLL per unit removed activation energy — no
  verdict clause reads it; the energy footing enters verdicts through the
  equal-energy and set-difference cells). Contrasts are additive in ΔNLL, never
  ratios of Δppl.
- **Instrument (verified in tree 2026-08-17):**
  `infra/aws_pg/jobs/invariant_core_func.py` (MERCATOR copy — `_processor_text_ids`
  fix), `--k-grid`-driven. **NEW code, dry-run gated (§14.2):** explicit `--bank-dir`
  + hash assertion (M-D99 rule — the decisive job currently builds the Gram in-job
  from ~300GB of live downloads); the battery extension (anti, topenergy, σ twins as
  loadable banks, energy-matched draws, permutation twins, set-difference banks, the
  SCOPE cell, the layer-group cells); the frozen delta manifest argument. **Instrument
  collisions neutralized (all three verified in source):** the internal
  `ACT_LIVE_RATIO=2.0` early-return gate is demoted to record-only (the battery always
  runs — otherwise the estimand is conditioned on a 2× energy screen); the
  `--cached-mmlu` preflight is replaced by the §6.1 clean-ppl anchor gate + a sane-ppl
  bound (§6.5.4); the script's own frozen `verdict` field is renamed so no tally
  script can pick up a rule this spec did not freeze. All bank derivations from the
  fp32 checkpoint path — never mixed bf16/fp32 (the current σ-bank path casts bf16).
  topenergy-k: one-hot top-k by post-LN input energy (`mercator_e2` construction),
  computed on the READOUT corpus D-half ONLY (an activation-derived bank built on the
  full corpus would leak C), hashed pre-contrast, with a γ-corrected twin banked
  beside it (γ = 1 + norm.weight; the post-LN site is γ-contaminated per item 74 —
  the twin decouples CO-A1's interpretation from CO-F1's outcome). Anchor artifact:
  `s3://pg-lineage-769063704696/results/invcore_func/out/invariant_core_func.json`
  (repo mirror `studies/lineage/paligemma1-pi0/results/invcore_func/`).
  Alignment key = (corpus content-hash, window-block id).
- **Bank-overlap matrix (mandatory, pre-run):** principal angles + mean cos² for every
  bank pair at every k, banked with hashes BEFORE any ablation. If mean cos²(core,
  comparator) exceeds the frozen c* = 0.25 at the decisive k, that equal-k contrast is
  declared NON-ADJUDICATING on the row and the set-difference cells decide.

### 2.2 Primary estimand E-A2 (mechanism confound)

- **Population:** PG1 fine-tuning runs under the M-Q/M-A3 recipe of record (same base
  SHA, same recipe scalars, the harness's OWN banked eight-bank battery — core32,
  anti32, topsigma32, bottomsigma32, complement32, haar×3 — same readout code path).
- **Treatment/contrast:** {unrotated replica ×3 seeds, hadamard replica ×3 seeds
  (anchor recompute), lr-scale ladder on BOTH sides of the reference lr (≥2 below, ≥2
  above — a too-small and a too-large lr can hit the same ppl with opposite
  cancellation regimes, and the design must see both), isotropic init-noise ladder (≥3
  magnitudes — weights perturbed once at init; update rule untouched, no displacement
  injected inside the measured ΔW)}. The ladders are the degradation dose axis; no
  exact ppl match is required (see summary measure).
  **EXCLUDED as controls, by design (each a stated reason, reviewed §15):**
  gradient-noise arms — additive iid noise lifts v̂ by σ² everywhere, compressing the
  ratio structure of 1/√v̂: a diluted dose of the treatment; weight-decay arms —
  decoupled wd adds a non-gradient displacement (−lr·λ·W per step, verified in
  `ExactAdam.step`) into the NET ΔW numerator with no counterpart in the gradient
  denominator, so its delivery reflects base-weight geometry, and at the λ needed to
  match hadamard's ppl cost in this short-recipe harness the wd displacement dominates
  ΔW — a control that cannot show release.
- **Variables:** (1) NET delivery: `delivery_ratio = motion_share / grad_share`
  (the banked identity; shares, so uniform motion rescaling cancels); (2) PATH
  delivery: Σ_t‖Δθ_t U‖² / Σ_t‖Δθ_t‖² accumulated per step (NEW banking — the net/path
  distinction is item 54's object and lr moves cancellation directly, so the verdict
  must hold on BOTH; disagreement is reported as a cancellation-geometry finding and
  feeds CO-M4 free); (3) the RELEASE SIGNATURE S = log delivery(core32) − median log
  delivery(other seven banks) — the bedrock finding is "core rises while the others
  fall", so S, not raw core delivery, is the outcome the confound test must explain;
  (4) final ppl + final task loss; (5) the v̂ statistics below. Per-layer per-bank
  grad/motion rows are banked for every arm (the CO-B3 rider — three-line change,
  zero extra GPU).
- **Intercurrent events:** ladder fails to BRACKET hadamard's ppl (all points on one
  side after one pre-specified bisection extension) → the regression contrast is
  COVERAGE-IMPOSSIBLE; report the dose curve as far as it goes — no rule swap. An arm
  that diverges (NaN/explodes) is dropped and logged.
- **Summary measure (regression, not matching):** fit log S (and log core delivery)
  linearly against final ppl (functional form frozen), SEPARATELY per ladder
  mechanism (lr, init-noise), on ADMISSIBLE arms only, all seeds as points; the test
  is whether the hadamard replicas sit ABOVE each ladder's 95% prediction interval at
  their own ppl. **Precision floor (VOID branch — a wide fit may not decide):** if a
  ladder's PI half-width at hadamard's ppl exceeds the recomputed hadamard-vs-
  unrotated release gap on log S, that ladder's contrast is COVERAGE-IMPOSSIBLE, not
  a verdict. Seed layer: exact 3-vs-3 permutation between hadamard and the
  nearest-ppl admissible arm (complete separation p = 1/C(6,3) = 0.05 is the
  achievable floor, pre-registered as the test). φ_low = 0.25 / φ_high = 0.75 on the
  log-scale release fraction are REPORTING bands only, never CI gates.
- **Run accounting (matches the harness's own assert):** one "run" = one mq2
  invocation at ≥3 seeds (`assert len(seeds) >= 3` in the harness; `--lr` is a
  scalar, so each ladder point is its own invocation). Roster: 1 unrotated + 1
  hadamard + 4 lr points + 3 init-noise points + ≤1 bisection extension = ≤10
  invocations ≈ 30 fine-tunes. A2's three-seeds-per-invocation is EXEMPT from §12's
  drop-seeds degradation order (dropping seeds would void the permutation test).
  Bisection rule (frozen, fork-free): the ONE extension belongs to the lr ladder
  (extend past the nearest endpoint by one log-step, ×2 in lr); a non-bracketing
  init-noise ladder is COVERAGE-IMPOSSIBLE without extension. After the extension,
  a still-non-bracketing lr ladder is COVERAGE-IMPOSSIBLE.
- **Instrument (verified in tree 2026-08-17):** `infra/aws_pg/jobs/mercator_mq2.py`
  (MERCATOR worktree) — flags `--gauges --seeds --steps --lr --n-train --n-eval`;
  scope q_proj × 18 layers; banks via `fetch_all_banks` + per-gauge transport
  `orth(R diag(g) U)` (`mercator_gauge.py` + `gauge_fix.py`); optimizer
  `darwin_train.ExactAdam`. The lr ladder is REUSED (`--lr` exists). **NEW code,
  dry-run gated: the init-noise arm; per-step path-share accumulation; per-layer
  banking; the v̂ statistics** (the surface EXISTS — `ExactAdam` holds `self.v` fp32 —
  it is simply never banked). Bank-identity caveat recorded: mq2's banks are
  γ-FOLDED and transported (`orth(gains·U)`), the A1 banks are raw at the post-LN
  site — same names, two objects; no output sentence equates them, and the per-layer
  folded-vs-raw mean cos² is banked (free). Anchors:
  `results/mercator_mq2/out/M-Q_stage2_result.json` (120 rows) and
  `results/mercator_a3s2/out/` (ScalarDenom leg). Alignment key = (arm, seed).
- **Control-validity gate (in-arm, measured at ≥3 checkpoints, not once):** a ladder
  arm is admissible iff three axis-aligned v̂ statistics match the unrotated
  reference: (i) Spearman of the per-input-coordinate column profile v_col_j = Σ_i
  v̂_ij ≥ ρ_min ⟦CAL: unrotated seed spread⟧; (ii) ELEMENTWISE σ²/μ² dispersion of v̂
  within each bank inside the unrotated band (never column-summed — M-D18); (iii)
  leverage-weighted bank share of v_col within band. **Positive control: the
  composite gate must FAIL on the hadamard arm** — a validity gate that cannot fail
  is a defect (§6.5, house rule).

### 2.3 Secondary estimands

Every VERDICT-BEARING secondary arm gets its estimand pinned by its §6.3 gate row —
the gate names the population (which banked artifact / which cells), the contrast, the
variable, the band and its construction, and the summary measure; §14's binding table
names its instrument. Arms without a §6.3 gate are CHARTER rows (F4, F7, F8, F9, F10,
X1-validation, X6-precondition): they produce described artifacts, never verdicts, and
appear in §11 as description rows. No secondary arm may decide a primary hypothesis.

## 3. Design — roster, MDE, what each piece adds (#11)

**MDE:** CO-A1 at k=128 with the full bank battery on the confirmation half. One
cached-weights job; its alternative outcomes force different conclusions program-wide.
Everything else is corroboration, debt closure, or census growth.

FIRST discipline: Tier F and Tier B (free/CPU) may run any time; GPU order is
CO-A1 → CO-A2 → everything else. No Tier-V job launches before both primary verdicts
are banked (they may change what Tier V means).

### Tier 0 — the decisive pair

- **CO-A1 (item 27 + item 87 mandate).** As E-A1. Adds: the single most important
  untested control in the interpretive stack, now founded on removed ENERGY, not just
  width — at equal k the traffic verdict is nearly arithmetic (core-128 already holds
  a large input-energy share and topenergy is the energy maximiser by construction),
  so the equal-energy and set-difference cells are the adjudicating contrasts.
  topsigma serves as instrument-sensitivity ceiling (TRAINSCAFFOLD precedent,
  recomputed not quoted), NEVER as a verdict rival. Battery per item 87: anti + both
  sigma twins banked and reported in every cell.
- **CO-A2 (item 86).** As E-A2. Adds: the last named confound on the bedrock. Prior
  evidence rows (TENANT SGD motion, SHACKLETON V2a task-loss leg) enter the report as
  connect-not-proof context only.

### Tier B — boundary program (CPU)

- **CO-B1 (item 22 + item 75 rider).** L17 contamination battery, three instruments in
  ONE re-stream: leave-one-out (jackknife influence), the subsample-stability curve
  (subsets of 4/8/12/18), and the disjoint half-split (two 12-repo consensuses) — LOO
  alone is underpowered at 1/24 mass and detects only a single dominant carrier. The
  SAME re-stream banks tr(G²), full spectra for widths ≤4096 (tr(G²) only above), and
  per-delta effective ranks for every wide-type cell. Positive control: planted
  shared-rowspace carrier AT the observed effect size, one repo, must be caught by the
  influence rule.
- **CO-B2 (item 23).** Output-shadow: bottom singular subspace of the effective output
  map (final-RMSNorm gains folded into lm_head) vs the shared L17 avoided subspace,
  residual side and hidden side. The on-distribution Jacobian leg is EXPLORATORY and
  runs only after all verdict-bearing W-F cells are banked (frozen rule, no executor
  fork). Killer named: cos² at Haar. Null battery: Haar band + within-spectrum
  rotation twin.
- **CO-B3 (item 24; RE-CHARTERED at binding verification 2026-08-17, then re-priced
  to FREE at review round 1).** The addendum's premise ("FREE from frozen data") is
  FALSE: all 397 rows of the banked mq2 atlas carry `layer=null` — per-layer
  grad/motion existed only transiently inside the module loop and were summed before
  banking (verified in `mercator_mq2.py` and the atlas). Re-charter: per-layer
  delivery banking is a three-line change to CO-A2's inner accumulation loops, so
  CO-B3 RIDES CO-A2's replicas at ZERO extra GPU. The prediction (release strong
  interior, weak at L17) is logged BEFORE the per-layer field first exists — the
  blind survives, and the price returned to free.
- **CO-B4 (item 25).** L0 analogue: embedding-geometry shadow (embed_tokens + multimodal
  projector structure) vs L0 writer bank. Same instrument as CO-B2.
- **CO-B5 (item 77; FREE).** PRAGNANZ rank-32 endpoint object vs the shared L17
  concentrated-write structure — prediction logged before comparison.
- **CO-B6 (item 61; curiosity reserve).** OLMo shadow-subspace content, step-0 vs final
  checkpoint. Adds: the "newborn tissue" question; rides CO-B2's machinery.

### Tier M — mechanism completion

- **CO-M1 (item 28).** Two-stage address predictor: stage 1 activation-energy filter,
  stage 2 gradient sign-consistency (σ²/μ²) split. Must beat BOTH banked M-8 scorers on
  sink-address overlap AND assign the highway correctly (both margins frozen in §6).
  Doubles as the contestedness-map instrument.
- **CO-M2 (item 31).** Converged-Muon fine-tune cell: own-lr pilot grid
  {3e-5, 1e-4, 3e-4, 1e-3} (the tenant_x construction, REUSED), convergence-gated per
  §6.3 before any sink statistic is read (the found Muon cell was unconverged at ppl
  93.8 — recompute, not quote). Battery: core motion fraction vs Haar band +
  coordinate pinning vs init twins + permutation twin.
- **CO-M3 (item 16).** Lion fine-tune cell, same harness/gates as CO-M2. Together
  M2+M3 give the optimizer-rule battery: {Adam, SGD (TENANT, banked), Muon, Lion} ×
  {sink motion, pinning}.
- **CO-M4 (item 54).** SGD core-motion decomposition: path length Σ‖step‖ vs net
  displacement ‖Σ step‖ over TENANT's banked PER-STEP in-core components —
  `results/tenant_x4/out/adamw_s0/lag_bank{,_rand}.npz` verified to exist (500 steps ×
  3 layers, matched-random reference banked beside it). ⟦VERIFY-AT-FREEZE: whether an
  SGD-arm lag_bank exists under any tenant_x prefix⟧; if absent, ONE instrumented run
  (`tenant_x.py --optimizer sgd`, its convergence gates are in-job asserts) — cap ≤1.
  Prediction: core motion under SGD substantially diffusive (net ≪ path), highway
  directed (net ≈ path). The item-63 seismograph is a logging rider, zero extra runs.
- **CO-M5 (item 78).** Entanglement revival: repeat the XGEN-FPERP install under
  ScalarDenomAdam and under SGD, M-A3 machinery verbatim; measure install/forget
  coupling. Kill: unchanged under both.

### Tier F — free audits & retrodictions (CPU, banked artifacts; predictions logged first)

- **CO-F1 (item 74).** Gamma retrofit WITH the floor metric from the start: (a) γ² vs
  sink coordinates and every banked activation-share cell; (b) γ² alone vs M-8's two
  scorers as address predictor; (d) per-reader-site γ profile OF the sink coordinates
  (pass-through vs read-hard) — feeds the payload worlds. Sub-item (c) is not here by
  design — it travels with item 30 to the SHACKLETON/V4 substrate (§13). Every
  corrected cell reports bottom-decile-γ flags (the mirror artifact). Instrument:
  SHACKLETON's
  `infra/vast/gamma_check.py` logic (byte-range safetensors fetch; lives in the
  shackleton worktree — copy, never import across worktrees), with the Gemma-family
  offset applied: γ = 1 + norm.weight (the gauge code's convention; γ² without the +1
  is wrong on this family). M-8 scorer anchors:
  `results/mercator_w0gpu4/out/M-8/atlas.jsonl` (432 rows, per-scorer
  `address_overlap_jaccard`).
- **CO-F2 (item 76).** QUORUM retrodiction: agreement vs pooled-run count against a
  noise model under the measured PR floor; REFUTER: agreement does not improve with
  pooling at the predicted rate.
- **CO-F3 (item 15).** Bits through the core: MI(sink energy; position, token class,
  language) vs twin channels on HUMBOLDT B1's banked per-token series
  (`s3://…/humboldt/humboldt_b1/vectors/`, 9.94 GiB, 3.53M tokens; token metadata in
  `humboldt/humboldt_figs/atlas.parquet`). The banked series are per-token e_U energy
  shares per bank — the 32-dim projection variant runs ONLY if such refs resolve
  (verify, never assume; else e_U-only, disclosed). REFUTER: MI(sink; position) ≤
  twin band.
- **CO-F4 (item 49, scoped).** The L9 dossier: the lone ultra-avoided direction
  (leverage, H3 overlap, activation energy, row-side counterpart) + the five-instrument
  convergence record. Banked artifacts only; charter output, not a verdict row.
- **CO-F5 (item 50).** Outlier-set drift vs fine-tuning intensity (overlap drop vs
  per-layer ‖ΔW‖, per-layer resolution).
- **CO-F6 (item 80).** PLENUM survival with M-C1's feature set; leave-one-out; null =
  predict-the-mean (mandatory, M-C2's lesson).
- **CO-F7 (item 43).** M-6 overshoot characterization from banked ladder artifacts;
  escalates to runs only in a successor. Precondition carried: M-6's recorded verdict
  is VOID-INSTRUMENT — this dossier characterizes the overshoot anomaly, it cannot
  rehabilitate the arm.
- **CO-F8 (item 62; curiosity reserve).** Biography of coordinate 1967 across banked
  programs.
- **CO-F9 (item 39).** W0-10 minority-recipe forensics on the five passing bases
  (metadata mining, no GPU).
- **CO-F10 (item 51 carry-forward).** M-9a's two eigenvector universals (cross-layer
  verticality + published-outlier-index): FIRST verify the recensus banked eigenvectors
  (the unlock condition — never assume), then compute both cells on banked data.

### Tier X — census & universality growth

- **CO-X1 (item 40).** smolVLA: per-repo key-aligned shape validation → census if ≥12
  survive → banks (adapter flags + rank rows mandatory — LoRA contamination). Gate to
  item 18's OpenVLA/Octo remainder (successor, not this program).
- **CO-X2 (item 53 + item 82 mandate).** Llama-3.2-3B row-Gram treatment, per-type from
  the start, every cell read against the SAME-SPECTRUM random-basis null (24
  random-basis deltas carrying the measured per-delta spectra); plus the free PG1 cell:
  row sink vs the global rank-32 basis (W1-R machinery). Positive control: planted
  rowspace (M-B1's, reused).
- **CO-X3 (item 82, discriminating cell).** The o_proj mixed-input census: estimate
  o_proj's TRUE input spectrum (attention-weighted v-mix) from forwards on the census
  corpus; re-correlate row-vs-input per the frozen SAME_OBJECT statistic. Decides the
  linear-path account (killer verbatim in §1.4).
- **CO-X4 (item 13).** Short-FT sufficiency: consensus banks from our own short-run S3
  deltas (W1-U / W2-A / W1-S arms) vs the official 24-FT banks — principal angles +
  spike-coordinate Jaccard + avoidance ratio, standard twin battery, PLUS effective-rank
  rows (item 75 standing rule). Deliverable: bank agreement vs (steps, N).
  REFUTER: agreement no better than chance.
- **CO-X5 (item 45).** pixelprose outlier re-run: artifact vs regime; one census job.
- **CO-X6 (item 51 carry-forward, M-C4 successor).** Fix the gemma-7b load path; the
  resonance-fingerprint instrument re-scores ONLY after its new non-constant positive
  control and sane-ppl bound pass (gate-design rule §6.5.4). One job.

### Tier V — behavioral & interface (GPU; launches only after CO-A1+A2 verdicts banked)

- **CO-V1 (item 14).** Clamped generation — the headline gap: no program has ever
  GENERATED text under sink manipulation (verified: `mercator_ab2.py` reads a single
  constrained position, never generates under the amplifier). NEW job composing the
  REUSED `ContextAmplifier` (`darwin_w1_icl.py`) with generation inside the
  intervention context (`grain_s_steer.py::captions_under` already runs
  `model.generate` inside a hook context — REUSED pattern). ≥200 tokens, sink
  amplified / attenuated / frozen-at-constant, dose ladder × twin subspaces; bank ALL
  texts; readouts: repetition statistics, coreference distance, positional coherence,
  clean-model ppl of continuations. REFUTER: sink-clamped indistinguishable from
  twin-clamped at every dose. (Item 64 sonification = demo rider on the banked runs;
  no science budget.)
- **CO-V2 (item 33).** Dyck-2 decomposition: ntm/ harness, heads reading sink-only /
  highway-only / complement / full stream. Baselines recomputed via
  `scripts/compute_baselines.py`, cited by commit — never from prose. Pre-registered:
  sink-heads disproportionately strong on structural vs semantic tasks. If it lands,
  item 79 unlocks as successor.
- **CO-V3 (item 37, reordered).** REPLICATE the PG1 INT4 protection win with none +
  random in the gate (M-7's lesson). Transfer test runs ONLY if the win reproduces.
- **CO-V4 (item 81).** W1-M matched-random control: remove an equal-norm random
  projection of the update; the inert-bytes claim survives only if the skill survives
  random removal and not highway removal.
- **CO-V5 (item 52).** M-E3 KV-quant integer-bulk re-run (M-D16's construction fix).
- **CO-V6 (item 20).** J-space × sink: arm (b) per-active-vector projection onto banks
  vs twins (chance 32/2048), mid-band layers, dry-run gate on synthetic cones; arm (a)
  Jacobian averaging ONLY after a Neuronpedia check (if hosted readouts exist, skip the
  compute). Composition hypothesis ("content-mobile, substrate-fixed") logged in the
  journal before any measurement; the 25-vs-32 numerology explicitly non-evidence.
- **CO-V7 (item 41).** M-G graded-signal successor: FRESH reader runs (new seeds), the
  structured-vs-random repair-fit ordering pre-registered this time (the banked
  observation was post-unblind and carries no confirmatory weight).

### Curiosity reserve

CO-B5, CO-B6, CO-F8, CO-V1's demo rider — funded, free-or-riding, inside the same
twin/null discipline. (House commitment 4; the joy line out-performed tier-1 favorites
last round.)

## 4. Data (#5)

- **Deltas:** the 24 PG1 fine-tune delta cloud, pinned as a frozen (repo, sha)
  manifest at freeze and passed to every consuming job as an argument with an
  exact-set assertion (the deltas STREAM from the HuggingFace Hub — there is no S3
  copy; a live roster query at run time is forbidden). Short-run deltas for CO-X4
  from the W1-U/W2-A/W1-S S3 prefixes ⟦BIND-AT-FREEZE⟧. Llama-3.2-3B recensus deltas
  for CO-X2 (recensus6 banks — explicit prefix, never the stale flag default).
- **Banks — the banked truth, not a paraphrase:** the standard battery of record is
  (core32, anti32, topsigma32, bottomsigma32, complement32, haar32_s0/s1/s2) —
  **topenergy is NOT among the banked eight and complement32 IS**; topenergy is
  CONSTRUCTED per arm (one-hot top-k input-energy coordinates, D-half corpus only,
  γ-corrected twin beside it — §2.1). The k∈{2,…,128} battery extensions are
  generated from the same generating objects (consensus-Gram eigenvectors, fp32 base
  SVD, activation energies) and banked with hashes BEFORE any ablation runs —
  stage 1; the stage-2 banks (k_b, set-differences) are hashed AFTER the D-half
  energy accounting, into `thresholds.json` (§9.1b). Every bank derivation runs on
  the fp32 checkpoint path (never mixed bf16/fp32).
- **Corpora:** readout corpus per arm = the corpus of its anchor artifact (identified
  at freeze, hash-manifested), construction byte-identical to the anchor. CO-A1
  splits D/C by salted hash of contiguous window BLOCKS at article granularity (§2.1;
  window-level splitting leaks adjacent context): thresholds and saturation flags on
  D only; headline numbers computed ONCE on C.
- **Contamination control:** CO-B1's LOO is the contamination instrument for the
  boundary claims; census arms (X-tier) carry adapter/rank-trap flags (LoRA
  contamination) as hard row-level flags.
- **Forward-condition parity:** all PG1 forwards eager-attention, text-only logits per
  the house recipe; identical between clean and ablated cells of the same contrast.

## 5. Controls (#3) — each gates a specific claim

| Claim | Positive control | Null / noise | Shuffle / twin | Width/dose | Seed |
|---|---|---|---|---|---|
| CO-A1 sink-specific damage | topsigma dynamic-range gate (instrument sensitivity; NOT a verdict rival) | matched-random ≥5 nested draws + energy-matched ≥3 | coordinate-PERMUTATION twins of core & topenergy; adjudicated rivals = anti + topenergy; set-difference cells | k∈{2,4,8,16,32,64,128}, decisive 128 | ≥5 random draws |
| CO-A2 no-release under matched degradation | hadamard replica releases (anchor recompute) AND the v̂ gate fails on hadamard | unrotated replica band | full 8-bank battery per arm; release SIGNATURE is the outcome | lr both-sides + init-noise ladders (wd + grad-noise excluded with reasons) | 3 seeds, exact permutation |
| CO-B1 L17 agreement structural | planted shared-rowspace collapses under LOO | Haar band | within-spectrum rotation twin | 24 folds | — |
| CO-B2 shadow alignment | planted aligned shadow (synthetic) detected | Haar band | spectrum-preserving rotation | residual + hidden side | — |
| CO-M1 predictor beats M-8 | recovers banked M-8 scores on its own inputs (preflight) | permuted-label scorer | energy-only stage-1 alone | — | bootstrap over units |
| CO-M2/M3 optimizer cells | Adam reference cell reproduces banked pinning | init twins | Haar band + coordinate-permutation twin | — | 2 seeds |
| CO-X2/X3 row-side account | planted rowspace | SAME-SPECTRUM random-basis null | per-type split (no pooling) | — | — |
| CO-V1 generation phenotype | amplifier positive cell (recompute M-AB effect) | twin-clamped at every dose | frozen-at-constant arm | dose ladder | 3 gen seeds |
| CO-V4 inert-bytes | highway-projection removal returns toward base (anchor recompute) | equal-norm matched-random removal ×3 | — | norm-matched | 3 seeds |

Standing rules bound into every cell: no maximum travels without its distribution
(item 48); every Gram cell banks effective rank tr²/tr(G²) (item 75); every one-sided
ratio clause is paired with a pre-registered range (TESSERA c3 pattern); every deciding
gate stores its quantities — bare-flag verdicts are a spec violation (item 89(i)).

## 6. Metrics + frozen decision rules (#2)

The blinding here is a DISCOVERY/CONFIRMATION construction, stated honestly: bands and
margins are calibrated on the discovery half and on control/null cells (the discovery
half may see structured cells — that is what discovery is for), then frozen to
`thresholds.json` (hash-enforced, §9.1b) BEFORE the confirmation half is computed; the
confirmation half is computed once and carries the headline. Numbers marked ⟦CAL⟧ are
set during that calibration step, never in this document — the spec freezes the RULES
and the calibration PROCEDURE, never data-derived values. In-run bands are constructed
from the run's own controls, never imported across runs.

### 6.1 CO-A1 rules (ΔNLL scale throughout; additive margins, never ratios of Δppl)

1. **Preflight A (wiring):** rerun the EXACT anchor configuration once (same corpus
   construction, same k-grid, same arms as the banked run); full-corpus clean ppl AND
   the core-k128 damage leg must reproduce the banked values within the anchor's own
   bootstrap CI ×3 (recomputed from the artifact, cited by path+SHA). Fail →
   VOID-INSTRUMENT, halt arm, journal — a damage mismatch is operator drift, NEVER an
   H-P0 verdict.
2. **Bands (from D):** matched-random band per k = the 2.5–97.5 quantile interval of
   ≥5 nested HAAR-orthonormal-subspace draws' ΔNLL (the instrument's
   `_random_subspace` distribution, named), plus its width w_rand(k) = band max −
   min. Energy-matched band likewise from its ≥3 draws. The coordinate-permutation
   twins get their OWN same-construction reference band (≥5 random coordinate-set
   draws for one-hot banks; ≥5 row-permuted-basis draws for dense banks) — an
   axis-aligned twin need not share a Haar band's distribution. **Stage-2 banks get
   their own bands:** every stage-2 bank (the k_b comparator, core⊖topenergy,
   topenergy⊖core) gets a matched-DIMENSION band from the same nested draws
   truncated to that bank's realized dimension, and takes its m_sup/m_eq from
   ΔNLL_D(core) at the grid k it derives from; these bands are banked with the
   stage-2 hashes in `thresholds.json`. Stage-2 banks are ADJUDICATING cells —
   subject to the same cap_sat flag and the decisive-k fallback as the grid banks.
   Band construction printed on every row (89(iii)).
3. **Margins (two scales — the null floor alone cannot express the claims; the
   anchor's w_rand is ~250× below the effect scale):** superiority margin
   m_sup(k) = max(w_rand(k), 0.10 × ΔNLL_D(core, k)); equivalence band
   m_eq(k) = max(2·w_rand(k), 0.25 × ΔNLL_D(core, k)). The fractions 0.10/0.25 are
   frozen HERE; the scales come from D and are written to `thresholds.json` (§9.1b).
   "CI-separated" everywhere means: the paired bootstrap over a SHARED window
   resample of [ΔNLL(a) − ΔNLL(b)] has its 95% one-sided lower bound > m_sup(k).
4. **Saturation + decisive k (one definition):** cap_sat = 10× clean is a REPORTING
   flag. **Decisive k ≡ 128; if any adjudicated bank is flagged at 128, the decisive
   k falls to the largest unflagged k and BOTH readings are journaled.** Instrument
   controls (topsigma) are expected to flag — that is their job.
5. **Verdicts on C (computed once). ALL branches are evaluated, then this precedence
   table applies, top row first:**
   | fired set | verdict |
   |---|---|
   | ARTIFACT (regardless of TRAFFIC — ARTIFACT outranks TRAFFIC, whose clauses do not require any band exit) | ARTIFACT |
   | SINK-SPECIFIC alone, or SINK-SPECIFIC + EXTREMES with core−anti CI-separated above m_eq (the effective sink-vs-anti bar is m_eq — stated plainly, not m_sup) | SINK-SPECIFIC |
   | TRAFFIC + EXTREMES | compound deflationary |
   | any single other branch | that branch |
   | any other multiple | AMBIGUOUS-MULTI, every fired branch listed |
   Branches:
   1. ARTIFACT: all three adjudicated banks inside the matched-random band at every
      unflagged k.
   2. SINK-SPECIFIC: at the decisive k, core is CI-separated (rule 3, margin m_sup)
      above BOTH topenergy and anti, AND core exits the random band by > m_sup, AND
      core⊖topenergy exits the random band by > m_sup, AND the equal-ENERGY
      contrast's CI lower bound for [core − topenergy] > 0.
   3. TRAFFIC (symmetric, with a precision requirement — an underpowered cell may
      NOT land here): the equal-ENERGY contrast's CI upper bound for
      [core − topenergy] < m_sup AND its half-width ≤ m_sup(k) (an absolute cap —
      the proportional margins loosen exactly where damage saturates, so width is
      bounded, not just position) AND core⊖topenergy sits inside the random band.
      A wider cell → AMBIGUOUS, not TRAFFIC.
   4. EXTREMES: TOST — the paired [ΔNLL(anti) − ΔNLL(core)] CI lies wholly inside
      ±m_eq AND both exit the random band.
   5. AMBIGUOUS: nothing fired, or an incompatible multiple — full ordering shipped
      with CIs; no rule swap.
   **Non-adjudicating fallback (the likely path if bank overlap trips c*):** when the
   equal-k core-vs-topenergy contrast is declared NON-ADJUDICATING (§2.1), ONLY the
   topenergy leg of branch 2's first conjunct and branch 3's equal-energy clause are
   REPLACED by the set-difference rules — the anti leg of branch 2 STANDS unless the
   (core, anti) pair itself trips c* (unlikely: they are orthogonal extremes of one
   Gram). Set-difference rules: SINK-SPECIFIC requires ΔNLL(core⊖topenergy) to exit
   its matched-dimension band by > m_sup AND exceed ΔNLL(topenergy⊖core) at CI
   separation; TRAFFIC requires core⊖topenergy inside its band AND topenergy⊖core
   outside its own.
   Every verdict sentence carries the site scope (q/k read-path) and cites the SCOPE
   cell's full-residual result beside it.
6. **Instrument gates (before any verdict may score):** topsigma ΔNLL exceeds the
   random band's upper edge by ≥ 10 × w_rand(128) (dynamic range; its removed-energy
   fraction is BANKED on the row as context, not gated — no banked prediction for it
   exists); bottomsigma sits at or below the random band's upper edge (floor); each
   permutation twin sits inside its OWN same-construction reference band (identity,
   not width, carries the effect); sane-ppl bound: clean ppl < 2× the anchor's clean
   value (recomputed). Any failure → VOID-INSTRUMENT. A structured bank other than
   topsigma being the row maximum is NOT a VOID condition (topenergy may legitimately
   exceed topsigma — they answer different questions).
7. **Context rows shipped with every verdict (item 48):** the full per-bank ΔNLL
   distribution, the removed-energy fractions, ΔNLL-per-unit-energy, the bank-overlap
   matrix, the layer-group cells (6 highest-ACT-ratio layers vs 6 lowest at the
   decisive k — discriminates "the band carries load" from "a few layers' high-energy
   directions carry it"), and the full k dose curve (the anchor's non-monotone dose
   is recomputed and reported as a finding; there is NO monotone-dose gate).
   **One SCORED small-k gate (so the §11 prediction has a verdict slot):**
   core⊖topenergy at k=8 exits its random band by > m_sup(8) — fires/does-not-fire,
   filled in the grid as the "residual sink-specific component at small k" row.

### 6.2 CO-A2 rules

1. Anchor recompute: unrotated and hadamard replicas reproduce banked delivery_ratio
   within seed-band (recomputed from `mercator_mq2`/a3 artifacts). Fail →
   VOID-INSTRUMENT, halt ARM (program continues), journal.
2. Ladder bracketing gate: the lr + init-noise ladders must produce final-ppl points on
   BOTH sides of the hadamard replicas' mean ppl (one bisection extension allowed);
   else the regression contrast is COVERAGE-IMPOSSIBLE (pre-named branch, §2.2).
3. Denominator-intactness (admissibility): the three-statistic v̂ gate of §2.2, at ≥3
   checkpoints, thresholds ⟦CAL⟧ from the unrotated replicas' seed spread, frozen in
   the journal before any ladder arm's delivery is read. The composite gate MUST fail
   on the hadamard arm (positive control) — if it does not, the gate is
   VOID-INSTRUMENT and no admissibility claim ships.
4. Verdicts (ALL branches evaluated, then precedence: VOID-FOR-CONFOUND rows are
   removed first; **if NO ladder survives branch 2, the A2 contrast is
   COVERAGE-IMPOSSIBLE overall — COVERAGE-IMPOSSIBLE outranks MECHANISM-CLEAN and
   DEGRADATION-DRIVEN, so the confirmatory positive can never rest on the
   permutation test alone**; SPLIT is checked BEFORE the clean/degradation branches;
   outcome variable = the release signature S on log scale, per-ladder fits per
   §2.2):
   1. VOID-FOR-CONFOUND: a ladder arm's entire eight-bank battery rises together
      (global-motion artifact — that arm is inadmissible, journaled).
   2. COVERAGE-IMPOSSIBLE (per ladder): bracketing fails after the one frozen
      extension, or the PI precision floor (§2.2) is not met.
   3. SPLIT: net and path delivery disagree on the above/inside call for either
      ladder — reported as a cancellation-geometry finding (feeds CO-M4); bedrock
      scoped to the delivery definition that holds.
   4. MECHANISM-CLEAN: hadamard replicas sit ABOVE BOTH surviving ladders' 95%
      prediction intervals at their own ppl on S, on net AND path delivery, AND the
      exact 3-vs-3 permutation vs the nearest-ppl admissible arm reaches complete
      separation (p = 0.05 floor).
   5. DEGRADATION-DRIVEN: hadamard replicas sit INSIDE either surviving ladder's
      prediction interval on S, on net AND path delivery agreeing.
   6. AMBIGUOUS: otherwise; φ_low/φ_high = 0.25/0.75 frame the REPORTING of the
      log-scale release fraction per arm; bedrock scoped down; no rule swap.
5. Ladder-shape row (mandatory, both-sided): S and raw core delivery vs ppl across ALL
   arms (admissible or not) ship as curves with the hadamard and ScalarDenom points
   marked — the confound's dose-response is reported whichever verdict lands.

### 6.3 Tier rules (every verdict-bearing arm has a gate here; charter arms are
### listed in §2.3 and carry none)

- CO-B1 (three instruments, LOO alone is underpowered at 1/24 mass): (i) jackknife
  influence — CONTAMINATION fires iff any single fold drops the agreement statistic by
  > 4 jackknife SDs below the 24-fold mean (names the repo); (ii) subsample-stability
  curve — consensus agreement over random subsets of size 4/8/12/18 (connects to
  CO-F2's pooling model; descriptive row, banked); (iii) disjoint half-split — two
  12-repo consensuses; STRUCTURAL requires half-split agreement CI-separated above the
  Haar band. Positive control: the planted shared-rowspace carrier is planted AT the
  observed effect size (cos² ≈ the banked L17 value, recomputed), carried by one repo,
  and must be caught by (i).
- CO-B2/B4: alignment verdict needs cos² above the Haar band AND above the
  spectrum-preserving rotation twin's band (twin band = 2.5–97.5 quantiles over ≥10
  rotation draws); below either → H-B0 branch.
- CO-B3 (rides CO-A2's per-layer rows) / B5 / F-tier retrodictions: prediction logged
  in journal + expectations.jsonl BEFORE the field is computed/opened; grid row filled
  whichever way. CO-B3's gate, quantities pinned: per-layer release = per-layer
  delivery_ratio(core32) in the hadamard arm minus the same layer's value in the
  unrotated arm; interior = L1–L16, boundary = {L0, L17}; DEPTH-NONUNIFORM fires iff
  ≥12 of the 16 interior layers show release above L17's in all 3 seeds (sign-test
  construction — no seed bootstrap at n=3); uniform or inverted → the two-source
  conjunct fails.
- CO-B5 (verdict-bearing, not charter): statistic = mean cos² + top-32 coordinate
  overlap between the PRAGNANZ rank-32 endpoint object and the shared L17
  concentrated-write top subspace; MATCH iff both exceed their Haar bands AND the
  spectrum-twin band; PARTIAL iff exactly one does; NO-MATCH otherwise. Prediction
  logged before the comparison is computed.
- CO-B6: step-0 vs final shadow-subspace alignment read against BOTH a Haar floor and
  the final-vs-final bootstrap self-band ceiling; SUBSTANTIALLY-UNCHANGED iff within
  the self-band; CHANGED iff at/below Haar; between → graded, reported.
- CO-M1: BEATS = exceeds both banked M-8 scorer values on sink-address overlap by
  ⟦CAL: the scorers' own bootstrap CI width over their 72 banked cells⟧ AND highway
  assignment accuracy above the energy-only stage-1 ablation by more than that same
  CI width. "Highway" is DEFINED for this arm as the measured top activation-energy
  coordinates minus the measured sink bank coordinates (frozen set, banked with hash
  before scoring). M-E2's learnability anomaly is the standing counterexample R3 does
  not absorb — carried on the row, not adjudicated here.
- CO-M2/M3: a cell scores ONLY if the convergence gate passes — the tenant_x
  construction REUSED verbatim: own-lr pilot grid {3e-5, 1e-4, 3e-4, 1e-3}, pilot
  loss within 50% of the Adam reference progress (else one pre-specified bisection,
  then COVERAGE-IMPOSSIBLE for that cell). Pinning verdicts vs init twins + Haar +
  coordinate-permutation twin (never Haar alone). THE LAW'S KILL (fixes the
  absorbs-both defect): the gauge-granularity law predicts the pinning ORDERING
  Adam > Lion > Muon (converged cells, same substrate/recipe class); inference unit =
  the 18 per-layer pinning statistics — the ordering must hold per adjacent pair in
  ≥14 of 18 layers (sign-test construction; no seed bootstrap at n=2); either
  inversion kills the law, not "one branch". Muon and Lion optimizer surfaces are NEW
  code (§14.2 — Muon exists in `darwin_train.py`, Lion is VERIFIED ABSENT from the
  tree); if the Lion cell cannot pass its convergence gate after the frozen
  bisection, the law verdict issues on Adam > Muon only, disclosed as two-point.
- CO-M4: diffusivity index D = ‖Σstep‖/Σ‖step‖ per bank from the per-step lag banks;
  DIFFUSIVE-CORE fires iff D_sgd(core) 95% CI (bootstrap over step-windows) sits
  below the SGD ARM'S OWN matched-random reference band (its `lag_bank_rand.npz` —
  never the adamw arm's; in-run bands are never imported across runs); refuted iff
  D(core) sits inside/above that band. If only the adamw-arm lag banks exist at
  freeze, the fallback run is mandatory for this gate to score. The highway comparison is a CONTEXT row, not a
  conjunct — no banked highway projection exists in the lag banks; if the fallback
  run happens, a highway-set projection (CO-M1's frozen highway definition) is added
  to its logging and the context row fills.
- CO-M5: coupling statistic = the XGEN-FPERP install/forget coupling measure
  (instrument identity bound at freeze from the XGEN artifacts); band = the BANKED
  Adam reference's seed spread (`results/mercator_a3s2` legs — no new Adam runs
  inside the 6-run cap). OPTIMIZER-MADE fires iff coupling under ScalarDenomAdam
  exits the Adam band toward decoupling at CI separation (SGD leg reported as the
  second observation); UNCHANGED under both → REFUTER-FIRED.
- CO-F1(b): γ² as address predictor BEATS/MATCHES = its sink-address Jaccard within or
  above the activation-magnitude scorer's bootstrap CI over the 72 banked cells.
- CO-F2: the noise model is a SIMULATION frozen before the real curve is drawn:
  synthetic run-ensembles with the banked per-delta spectra (parameters = measured
  spectra only, zero fitted parameters), pooling m of 24; envelope = the simulation's
  95% band. REFUTER fires iff the real agreement-vs-m curve exits the envelope on the
  low side at ≥2 pool sizes.
- CO-F3: MI on the scalar per-token e_U series (the banked object; the 32-dim variant
  only if refs resolve — verified-then-run, else disclosed); estimator-bias control =
  label-permutation null per cell (the twin channel controls dimension, not estimator
  bias); REFUTER: MI(sink; position) ≤ max(twin band, permutation null).
- CO-F5: Spearman(per-model outlier-overlap drop, per-layer ‖ΔW‖) with bootstrap CI
  over models×layers + a shuffled-pairing null; MONOTONE fires iff CI excludes 0 and
  exceeds the shuffle band.
- CO-F6: LOO ΔMAE vs predict-the-mean; BEATS iff the improvement's CI excludes 0
  (M-C2's null gate, mandatory).
- CO-X1 is TWO halves with two registers: X1a (shape validation) is CHARTER; X1b
  (the census, runs iff ≥12 survive) is VERDICT-BEARING and inherits the W0-3/M-9b
  census gates verbatim (existence + spikiness vs the twin battery, per cell,
  adapter/rank-trap flags hard); REFUTER per cell as in W0-3. X1b gets a §11 grid
  row (existence predicted, low confidence).
- CO-X6 is TWO halves: X6a (load fix + the two validity gates: non-constant
  resonance-profile positive control; gemma-7b base ppl < 100 — the frozen sane
  bound; the banked defect was ppl 1.85e7) is CHARTER; X6b (re-score) runs the M-C4
  frozen gates unchanged and is VERDICT-BEARING with a §11 description-plus-verdict
  row.
- CO-X2/X3: the SAME_OBJECT statistic and its 0.8 label are READ FROM
  `mercator_b1_types.json` AT RUN TIME (path + SHA cited; never retyped). TWO nulls:
  N1 = both-bases Haar-randomized per delta (bounds the pure construction pull), N2 =
  one-side randomized (keep each delta's V_i, randomize U_i — preserves the real
  input-side consensus, destroys only the row↔column linkage). ADJUDICATION on N2:
  verdict = (ρ − N2 median) against N2's 2.5–97.5 band, per type; 0.8 is a legacy
  label only. If a type's N2 band upper bound ≥ 0.8, that cell is VOID-INSTRUMENT for
  the legacy rule and ships null-relative only. Ambient dimension stated on every row
  (256-wide MQA cells never pool with 16384-wide cells). Verdict language: "escapes /
  follows the pull", never bare ρ.
- CO-X4: principal angles + spike-coordinate Jaccard against their own random-subspace
  nulls at matched dims (REGRAIN lesson: R² cannot rank); the avoidance-ratio column
  ships as a spectrum-shape descriptor only (item 75), never a gate; effective-rank
  row mandatory per cell.
- CO-X5: re-run pixelprose's census cell; ARTIFACT iff the re-run's sink_leak and
  highway values land inside the 23-FT pack band (2.5–97.5); REGIME iff either stays
  outside at CI separation; split → AMBIGUOUS, both values shipped.
- CO-V2 (verdict-bearing — the §11 prediction needs this gate): interaction contrast
  = [sink-head − complement-head accuracy on the STRUCTURAL task set] − [the same on
  the SEMANTIC set]; task sets enumerated at freeze from the ntm/ config registry
  (before any run); resampling unit = task items, bootstrap CI; FIRES iff the
  contrast's CI excludes 0 AND exceeds the same contrast computed with haar-32 heads
  (the twin interaction band). Baselines recomputed via scripts/compute_baselines.py,
  cited by commit.
- CO-V1: PRIMARY readout = repetition statistic (frozen: distinct-n and max-repeat-run
  on the banked texts); secondaries (coreference distance, positional coherence,
  clean-model ppl) under BH within the arm. Phenotype exists iff the PRIMARY separates
  sink-clamp from twin-clamp with monotone dose and CI separation at ≥2 doses; else
  REFUTER-FIRED (secondaries can flag, not decide). Decoding frozen: greedy,
  max_new_tokens ≥ 200, prompt corpus = frozen wikitext window blocks (hash in
  manifest), dose grid = gains {0.25, 0.5, 2, 4} + attenuation reciprocals +
  frozen-at-constant. Positive-control precondition: the M-AB amplifier twin band is
  REBUILT the burn leg's way (item 88(j)) before this arm's positive control gates.
- CO-V3: the win reproduces iff sink-protection beats none AND random AND outlier on
  the recomputed PG1 cell (the full 4-way gate, not the 2-way); "beats" = the ppl
  improvement's bootstrap CI over sequences excludes 0, per opponent.
- CO-V4: inert-bytes survives iff skill retention under matched-random removal is
  CI-separated ABOVE retention under highway removal; comparable damage → the claim
  was norm-accounting (REFUTER-FIRED).
- CO-V5: at integer-matched bulk (the M-D16 fix), DECIDED-FOR iff sink-image routing
  beats uniform at every context AND beats the top-magnitude incumbent at ≥2 of 3
  contexts — "beats" = the per-context ppl difference's bootstrap CI over sequences
  excludes 0; DECIDED-AGAINST (REFUTER-FIRED) iff it loses to uniform (CI excluding
  0 the other way) at any context; VOID iff the bits-matched gate fails again.
- CO-V6(b): per-layer distribution of active J-lens vector projections onto sink banks
  vs twins, layers L6–L15 (gemma-2b), chance 32/2048; POSITIVE iff the median
  projection exceeds the twin band ceiling at ≥2 layers; Neuronpedia/Jacobian
  unavailable → COVERAGE-IMPOSSIBLE (arm (a) runs only per its own budget row).
- CO-V7: fresh-seed reader runs; STRUCTURED-NOT-SPECIFIC iff {core, anti, topsigma}
  each beat the haar band at CI separation while core does NOT beat anti+topsigma by
  the ⟦CAL: twin-spread⟧ margin; CORE-SPECIFIC iff core additionally beats both
  structured banks; NO-SIGNAL iff nothing beats haar (feeds M-C9's continued block).

### 6.4 Intercurrent defaults (all arms)

Loader/shape mismatch → VOID-INSTRUMENT (cell), continue program. Missing banked input
(⟦VERIFY-AT-FREEZE⟧ row was wrong) → arm pivots to its named fallback or parks with
unlock; never improvise a new input. GPU pool dry → CPU tiers continue; GPU queue
resumes, no idle. Any verdict-relevant anomaly → journal first, then proceed.

### 6.5 Gate-design rules (inherited from the MERCATOR closeout propagation draft;
### BINDING on every gate in this program)

1. **Every cell of a multi-cell arm is in the verdict map** (M-D100). F-string gate
   names are enumerated explicitly in the arm's runbook block so no grep misses them.
2. **A selection-rule arm carries `none` and `random` in its own gate**, never only the
   rival rule (M-7 lesson; binds CO-V3 explicitly and any list-vs-list contrast).
3. **Adjudicate against the structured control, not only the Haar band** (binds every
   payload-adjacent cell; the Haar twin is big nowhere, so beating it is weak evidence).
4. **Validate the readout before scoring the gate; degenerate readouts fail loudly**
   (M-D104): every profile-comparison cell carries a non-constant positive control;
   every ppl-reading cell carries a sane-ppl bound on the base — both gate BEFORE
   scoring is allowed.
5. **A reproducibility check validates the pipeline, never the readout.** Determinism
   of a broken instrument is not corroboration; never spend it as such.
6. **Scope gate names to their cell** (M-D105): a job invoked once per type/layer/bank
   writes `gate__<cell>` names; arm-level claims are assembled deliberately by the
   tally script.
7. **Every gate states its own N and refuses to score at N=0** (M-D71/90/99 class; the
   `mercator_critic.C9` mechanical check runs over all banked gates at closeout — a
   measured number is evidence at any value, only containers must be non-empty).
8. **Every gate row stores its quantities** — the rollup inputs, both legs of any
   conjunction, the band and its construction (items 89(i)/(iii); no bare-flag verdict
   anywhere in this program).

## 7. Statistical analysis plan (#3, #5)

- Bootstrap 95% CIs on every reported number (windows for ppl cells, resampled as a
  SHARED resample for paired contrasts; units for overlap cells; step-windows for M4).
  BCa iff |bootstrap skew| > 0.5 (frozen rule, not discretion). Reporting convention:
  value ± stat ± syst, where syst is the spread across the stability probes below.
- **CI-separated (global definition):** the paired bootstrap over a shared resample of
  the contrast has its 95% interval excluding 0 (one-sided where the rule says so),
  with the additional floor stated by the arm's gate (e.g. w_rand for CO-A1).
- **Seed-layer inference at n=3 is NEVER bootstrap:** range separation or exact
  permutation (3-vs-3 complete separation, p = 0.05 floor), stated per gate.
- Multiplicity: families are defined by HYPOTHESIS TREE, not cost tier — payload
  (CO-A1 + its cells), mechanism (A2/M-tier), boundary (B-tier), interface/behavioral
  (V-tier), census (X-tier). Within a family, BH-FDR at q=0.10 over the gates that
  produce p-values (bootstrap tail probabilities against each gate's own null band);
  band-only rules are excluded from BH and ship their band construction on the row
  (89(iii)). **Both confirmatory primaries — the k = 2 of the promotion rule
  (CO-A1, CO-A2) — are EXEMPT from BH:** each is a single pre-specified decision
  procedure (A1's SINK-SPECIFIC conjunction is an intersection-union test,
  conservative by construction; A2's permutation floor p=0.05 would be mechanically
  unreachable under a shared-family correction, which would void a confirmatory arm
  by bookkeeping). The exemption covers ONLY the two primary decision procedures:
  the §6.1.7 small-k gate is a SECONDARY scored gate and carries the payload
  family's BH correction. Disjunctive rules (TRAFFIC/EXTREMES joint fire, CO-V1
  secondaries) carry the correction. Family memberships enumerated in
  `copernicus_expectations.jsonl` at freeze.
- Effect sizes always vs the achievable null band, never vs zero.
- Discovery/confirmation with the promotion rule stated: **k = 2 — exactly the two
  primary verdicts (CO-A1, CO-A2) are CONFIRMATORY in this program.** Everything else
  ships DISCOVERY-tagged and enters the item-19 seal as candidates, never as
  confirmations. F/B-tier retrodictions use journal-logged predictions as the blind;
  census arms are DISCOVERY by construction.
- Stability: every headline crossing a threshold reports its value under (a) the
  alternate k or fold, (b) seed re-draw, (c) the twin battery — instability is
  reported, not smoothed.
- Family-n counting per §1.5 in every universality statement.

## 8. Threats to validity (#8)

| Threat | Effect | Mitigation |
|---|---|---|
| Banked FUNC anchor irreproducible (code drift since June) | A1 uninterpretable | Preflight 6.1.1 gates the arm; harness pinned at freeze SHA |
| Saturation at k=128 flattens ordering | A1 verdict void at decisive k | dose ladder + saturation rule 6.1.4 |
| Bank generation for the 7-point k-grid + stage-2 banks (k_b, set-differences) differs from the k=32 path | subspace mismatch | same generating script, unit dry-run on tiny tensors, hashes banked pre-run (stage-2 via thresholds.json) |
| lr/init-noise ladders change v̂ structure indirectly | A2 control invalid | denominator-intactness gate 6.2.3 (measured, not assumed; must fail on hadamard) |
| Degradation ladders fail to bracket hadamard's ppl, or the regression fit is too wide | A2 contrast undecidable | bracketing + one frozen bisection step; PI precision floor → COVERAGE-IMPOSSIBLE branch (pre-named) |
| mercator_mq2 delivery code path drifted | A2 anchor mismatch | recompute anchors from banked artifacts with the SAME script SHA that banked them |
| L17 agreement carried by one repo | boundary story is contamination | CO-B1 LOO is the discriminator, planted positive control |
| γ-correction manufactures spikes at tiny γ | F1 false relocations | floor metric from the start; bottom-decile flags on every corrected cell |
| LoRA contamination in VLA census | X1 banks meaningless | adapter flags + rank rows hard-required; rank-trap flags per cell |
| PG1 forward gotchas (sdpa, token_type_ids, newline block) | silent wrong forwards | house recipe pinned; preflight reproduces banked clean values |
| Same-spectrum pull toward +1 in row-vs-input ρ | X2/X3 misread | same-spectrum random-basis null mandatory (item 82) |
| Generation readouts underpowered at 200 tokens | V1 false null | dose ladder + paired twin design; report power proxy (twin-vs-twin spread) |
| Executor summary drift | wrong numbers travel | item 48 rule: every summary recomputed from artifact; report generator per item 89 |

Residual limitations disclosed, not hidden: regime = 2–7B dense, Adam-family training,
one VLM lineage for payload claims (item 58 table ships with UNTESTED cells visible).
Carried caveats: item 88(k) — "q_proj-scoped" may be a KV-WIDTH statement (gemma-7b
true-MHA k/q contrast), so no COPERNICUS claim leans on q_proj-scoping without that
asterisk; item 75 catch-3 — MQA near-zero census cells carry the effective-rank
asterisk (bounded per-delta rank can under-span the column space).

## 9. Blind protocol + execution runbook (#2, #12)

Strict order; each step gates the next; the pack runs autonomously end-to-end (no
mid-run human decision; every fork resolved above; pivots per §6.4).

0. **Substrate:** create worktree/branch; pin env; `.pgvenv` symlink; offline gate —
   full pipeline minus forward on tiny tensors (weight-free dry-runs for every NEW
   instrument listed in §14) BEFORE any GPU job. `HF_HUB_DISABLE_XET=1` in every
   downloading job. Fleet jobs bind incremental save before loops.
1. **Preflights (fail-fast, per instrument):** reproduce one banked number per harness
   — A1: the EXACT anchor-configuration rerun (§6.1.1, clean ppl AND the core-k128
   damage leg); A2: unrotated + hadamard delivery; M1: M-8 scores; X2:
   planted-rowspace pass; V-tier anchors — each from its artifact, cited by path+SHA
   in the journal.
1b. **Threshold enforcement (mechanical, not promissory):** all frozen
   thresholds/margins — CO-A1's bands, m_sup/m_eq scales, stage-2 bank hashes, AND
   CO-A2's admissibility thresholds (ρ_min etc.; A2 has no D/C split, so this file is
   its blind) — are written to `thresholds.json`, content-hashed, and committed
   BEFORE the C-half job (A1) / before any ladder arm's delivery is read (A2); every
   scoring script takes the file's path + hash as arguments and asserts on mismatch
   (same M-D99 pattern as S3 prefixes).
1c. **V-tier anchor list (preflight artifacts, default tolerance = the anchor's own
   CI ×3):** V1 → the M-AB amplifier cell with its band REBUILT the burn leg's way
   (88(j)); V3 → the banked PG1 INT4 protection result ⟦BIND-AT-FREEZE⟧; V4 → the
   banked W1-M highway-removal result ⟦BIND-AT-FREEZE⟧; V5 → `results/mercator_e3`
   gates; V6 → the synthetic-cone dry-run (no banked anchor exists); V7 → the M-G
   reader anchors. §6.2.1's "seed-band" = the band over ALL banked seeds of the
   anchor rows (3 for mq2).
2. **Free tiers first:** Tier F + B5 predictions logged, then computed; CO-B3's
   prediction is LOGGED here but computed at step 4b. Tier B re-streams (B1) run on
   CPU fleet.
3. **CO-A1 (two-stage banking):** stage 1 — grid banks at k∈{2,4,8,16,32,64,128}
   generated + hashed pre-D; anchor-configuration rerun (§6.1.1) → D-half battery +
   ACT energy accounting → stage 2 — k_b and set-difference banks generated + hashed
   from D energies, margins m_sup/m_eq computed, ALL written to `thresholds.json`
   (§9.1b) → C computed ONCE by the scoring job that asserts the hash → verdict row +
   grid fill.
4. **CO-A2:** replicas (unrotated ×3 seeds, hadamard ×3 seeds) → ladder invocations
   (each ≥3 seeds, per the harness assert) → v̂-intactness gates (thresholds from the
   unrotated replicas, into `thresholds.json` before any ladder delivery is read) →
   nearest-ppl admissible arm identified → regression + permutation → verdict + grid.
4b. **CO-B3:** computed from CO-A2's banked per-layer rows (prediction already logged
   at step 2).
5. **Remaining tiers** in cost order (M, X, then V after both primary verdicts banked).
6. **Per-arm closeout:** grid row filled whatever the result; downstream artifacts
   regenerate on any verdict change (post-critic regeneration rule).
7. **Program closeout:** different-model critic packet (right-refuter / right-control /
   double-counting / naked-boolean audit) BEFORE any propagation; unblind-once
   discipline throughout; no post-unblind rule swap — a wrong rule is reported with
   both readings. **Independence firewall:** no comparison system's number is ever
   adopted as this program's threshold or cut (frozen values are read from this
   program's own artifacts or this document; cross-study values appear only as
   comparison rows), and within-lineage numbers never cross the lineage firewall as
   decision boundaries. **Reproducibility test:** the A1 headline is re-derived by a
   second process from the committed SHA + logged config before the result doc ships.

Monitoring: every monitor has a heartbeat + per-phase deadline (change-only watchers
are banned); poll `out/metrics.json`, never job logs.

## 10. Artifacts, logs, figures (#6)

- Per arm: `metrics.json` (every number figures cite), `controls.json`, per-unit tables
  (parquet/CSV), `gates.json` where verdict-bearing — with QUANTITIES on every gate row
  (rollup inputs stored; item 89(i)); journal-voided readouts get an outcome stamp in
  the same commit (89(ii)); band-construction named on every band row (89(iii));
  pivots applied by the tally script, not by hand (89(iv)).
- Registry: every figure/number → generating script + input hashes + DISCOVERY /
  CONFIRMATORY tag. Completion-report generator fixed per item 85(a) before first use.
- Figures: every sweep completely visualized (all points + all component curves); the
  WHOLE battery on every axis (M-D95: a core-only panel reads as a clean positive while
  anti32 sits above it); CI bands + null overlays on every panel; provenance footer
  (run id · SHA · input hash · tag); PNG + PDF; colorblind-safe.
- **Interior/boundary split (item 26, binding):** every universality/census table in
  this program reports interior and boundary (L0/L17-class) cells SEPARATELY, never
  pooled, with the stratum named on the row — pooling depth averages two mechanisms.
- Report-generator fixes before first use (item 85, all three): (a) the provenance
  string-strip defect; (b) a runbook step may not record `done:true` while a packet
  note records an outstanding half — the note is the record; (c) artifacts vs
  superseded field semantics enforced by the assembler.
- The program-wide avoidance-ratio RELABEL (item 75 catch 1) is a W-F docs task:
  every avoidance-ratio row in COPERNICUS outputs is captioned as a spectrum-shape
  descriptor, never as avoidance evidence; bottom-share claims require a
  matched-spectrum null or they do not ship.
- On-disk lineage: prereg (this file, frozen) → journal → result doc → figures, all
  under `studies/lineage/paligemma1-pi0/research/`; RESEARCH_INDEX.md + README ledger
  BOTH updated at open and close (they drift — update is part of the definition of
  done).
- Cite-verify: claim-level checks recorded for every external citation
  (predicted-by vs consistent-with, never inflated).

## 11. Pre-registered prediction grid (outcome-blind; filled at unblinding, 1:1)

Director's expected-pattern rows, logged now (2026-08-17), before any run:

| Arm | Prediction (direction) | Confidence | Filled at unblind |
|---|---|---|---|
| CO-A1 | One inequality per scale, on ΔNLL: at the decisive k=128, the equal-ENERGY contrast lands topenergy ≥ core (TRAFFIC direction); at k≤8, core⊖topenergy exits the random band (a residual sink-specific component at small k). If forced to one word at k=128: TRAFFIC | low-mid | |
| CO-A2 | Branch prediction: MECHANISM-CLEAN — hadamard sits above both ladders' prediction intervals on the release signature S (TENANT SGD and V2a already cut against pure degradation) | mid | |
| CO-B1 | agreement survives LOO (structural, not contamination) | mid-high | |
| CO-B2 | shadow alignment above Haar on residual side | mid | |
| CO-B3 | release strong interior, weak L17 | mid | |
| CO-B4 | L0 shadow weaker than L17's (embedding side messier) | low | |
| CO-B5 | partial match (same depth, different subspace) | low | |
| CO-B6 | shadow content substantially unchanged step-0→final | low-mid | |
| CO-M1 | consistency stage ADDS over energy (R3 survives stage-2) | low-mid | |
| CO-M2 | converged Muon: NO coordinate pinning at Adam strength | mid | |
| CO-M3 | Lion: sink present but weaker than Adam (grid-awareness contributes; second moment amplifies) | low | |
| CO-M4 | core: net ≪ path under SGD (scored); highway: net ≈ path (CONDITIONAL context — fillable only if the fallback run happens; §6.3) | mid | |
| CO-M5 | entanglement reduced under ScalarDenom (optimizer-made) | low-mid | |
| CO-F1 | γ² correlates with topenergy, not with sink coordinates; sink is tiny-γ at most reader sites (pass-through) | low-mid | |
| CO-F2 | agreement grows with pooling at the noise-model rate | mid | |
| CO-F3 | MI(sink; position) > twin band; MI(sink; language) ≈ twin | low-mid | |
| CO-F5 | overlap drop monotone in ‖ΔW‖ | mid | |
| CO-F6 | linter features beat predict-the-mean on survival | low | |
| CO-X2 | NEW prediction for Llama-3.2-3B (DISCOVERY — item 82's registered prediction is about PG1 and adjudicates on SHACKLETON V2, not here): v_proj and down_proj are the only types ≥ the same-object cut, gate_proj lowest in magnitude | low-mid | |
| CO-V2 | sink-heads beat complement-heads on the structural (Dyck) set by more than on the semantic set (positive interaction contrast) | low-mid | |
| CO-V5 | at integer-matched bulk, sink-image routing beats uniform at every context and beats the top-magnitude incumbent at ≥2 of 3 contexts | low | |
| CO-X3 | corrected o_proj RISES to the v/down band (linear-path account survives) | low-mid | |
| CO-X4 | short-FT banks agree far above chance (TENANT early-lock predicts it) | mid | |
| CO-V1 | a compounding phenotype exists (repetition or positional) at high dose, absent in twins | low-mid | |
| CO-V3 | the PG1 INT4 win does NOT reproduce against none/random (M-7 prior) | mid | |
| CO-V4 | inert-bytes survives the matched-random control | low-mid | |
| CO-V6 | J-lens active vectors project onto sink banks above twins at mid-band | low | |
| CO-V7 | repair-fit is structured-not-core-specific (anti ties core again) | low-mid | |

Additional scored rows: the CO-A1 small-k gate (core⊖topenergy at k=8, §6.1.7) fills
as fires/does-not-fire against the §11 CO-A1 prediction; CO-X1b carries a directional
prior (census existence predicted present, low confidence). Scored rows with NO
directional prior: CO-X6b (M-C4 gates re-run, either way); CO-X5's two-branch rule
(artifact vs regime). Rows with no prediction AND no gate (F4 dossier, F7, F8, F9,
F10, X1a, X6a) are charter rows — they fill with descriptions, not verdicts.

## 12. Compute budget + references

**pg (AWS) only** (user directive 2026-08-17): GPU on the g6e fleet, p5 only if a cell
provably cannot fit an L40S; CPU jobs on r7i `--no-weights`. g6e-default is a RECORDED
DECISION, not drift from the standing p5-first preference: every GPU cell here is
3B-class single-GPU work, the g6e quota shape gives 4 concurrent instances, and p5
buys nothing for these shapes. Accounting convention if p5 is ever used: 1 H100-h
counts as 2 L40S-h against the wave cap.

Execution is organized in WAVES (waves, not tiers, are the scheduling unit; tiers are
thematic). "Run" = one job invocation (an A2 invocation trains ≥3 seeds — the harness
asserts it). The wave cap binds on REALIZED L40S-h (`WaveBudget` pattern); per-arm
caps are ceilings, not estimates. Degradation order if realized spend approaches a
cap: drop seeds (EXEMPT: CO-A2's three-seeds-per-invocation — dropping them voids
its permutation test) → drop the largest cell → park the tier with unlock —
journaled either way.

| wave | arm (cap runs · cap L40S-h) | wave cap (L40S-h) |
|---|---|---|
| W-F (free/CPU, immediately) | Tier F, CO-B1/B2/B4/B5/B6, CO-M4 banked path, CO-X1 validation, CO-X2 (CPU streams), CO-X4, CO-F9, CO-V6b (CPU, once vectors exist), the item-75 relabel docs task | 0 GPU (r7i only) |
| W-0 (decisive pair) | CO-A1 (4 · 8: anchor rerun → D battery → stage-2 banks → C scoring incl. SCOPE/layer-group cells), CO-A2 (10 · 30: 2 replicas + 7 ladder points + 1 bisection, each invocation ≥3 seeds per the harness assert), CO-B3 (rides CO-A2 · 0) | 40 |
| W-1 (mechanism + census GPU) | CO-M1 (1 · 3), CO-M2 (3 · 8), CO-M3 (3 · 8), CO-M4-fallback (1 · 3), CO-M5 (6 · 10), CO-X1-census (1 · 3, only if CPU streaming is infeasible), CO-X3 (1 · 3), CO-X5 (1 · 3), CO-X6 (1 · 3) | 44 |
| W-2 (behavioral; after W-0 verdicts banked) | CO-V1 (2 · 4), CO-V2 (4 · 6), CO-V3 (1 · 2), CO-V4 (1 · 2), CO-V5 (1 · 2), CO-V6a (1 · 2, only if Neuronpedia lacks it), CO-V7 (8 · 8) | 26 |
| curiosity reserve | riders (B5/B6/F8/V1-demo) + one director wildcard | 10 |

CO-B3 rides CO-A2 at zero extra GPU (per-layer banking is in-harness); CO-A1's 8-h cap
covers the extended battery (energy cells, permutation twins, SCOPE and layer-group
cells).
Program ceiling: **120 L40S-h realized**. Oversubscription check at authoring: W-0
hours 8+30=38 ≤ 40 ✓; W-1 hours 3+8+8+3+10+3+3+3+3=44 ≤ 44 ✓; W-2 hours
4+6+2+2+2+2+8=26 ≤ 26 ✓ (the MERCATOR audit found its waves oversubscribed after the
fact; these sums are checked again at freeze). The ordering IS the budget policy —
W-F costs nothing and runs first; W-0 before all other GPU; stop-loss per wave.

References: claim-level-verified reads live in the addendum (item 20's two sources);
any new citation enters only through the cite-verify gate.

## 13. Coverage map — every queue item 13–89 accounted

IN: 13(X4), 14(V1), 15(F3), 16(M3), 20(V6), 22(B1), 23(B2), 24(B3), 25(B4), 27(A1),
28(M1), 31(M2), 33(V2), 37(V3), 39(F9), 40(X1), 41(V7), 43(F7), 45(X5), 49(F4), 50(F5),
51-carried: M-9a eigenvector universals(F10) + M-C4 successor(X6), 52(V5), 53(X2),
54(M4), 61(B6), 62(F8), 74(F1), 75-remainder(B1 rider + the program-wide
avoidance-ratio relabel, a W-F docs task closed before any COPERNICUS report ships),
76(F2), 77(B5), 78(M5), 80(F6), 81(V4), 82(X2/X3), 86(A2).
RIDERS (no budget rows): 63 rides CO-M4 ONLY if the fallback SGD run happens; if CO-M4
completes from banked deltas, 63 re-files as DEFERRED-with-unlock (unlock = any future
step-logged optimizer-swap run); 64 rides CO-V1's banked generations (demo; if V1 is
parked by the degradation order, 64 parks with it).
MOVED (SHACKLETON, consume-only): 29, 30, 55, 56-GPU, 57ab; item 82's PG1 forward
pre-registration adjudicates on SHACKLETON V2's fresh-seed deltas, NOT in this program
(CO-X2 is a different base — see §11); item 74(c) (γ instrumented from step one on the
substrate) travels with item 30 to the SHACKLETON/V4 substrate as a propagation note.
**SHACKLETON overlap, resolved in writing:** CO-A2's unrotated/hadamard replicas
intersect V2a's cell by design — CO-A2 computes its OWN replicas on pg (it cannot
serialize on a dollar-ordered program whose V2 may never land); SHACKLETON V2a is then
an independent-seed replication and the two are NEVER pooled. No COPERNICUS verdict
depends on any other program's unbanked output. Item 82's pre-registration is spent
ONLY on the SHACKLETON V2 delta artifact, never on CO-A2's fine-tunes. Propagation
notes to SHACKLETON: (a) bind V1's positive control to random-band exceedance, not to
the PG1 effect direction CO-A1 may overturn; (b) COPERNICUS builds and banks the
topenergy bank generator first — SHACKLETON consumes it.
DECIDED: 47, 51's decided members (M-9b, M-7, M-C4-as-run, M-B1); 75 catch-3 (the
input-side effective-rank audit EXECUTED 2026-08-16; the MQA effective-rank asterisk is
carried in §8's limitations).
GATED, with unlock restated: 17 (unlock = M-12 semantics/induction bridge lands);
21/K3 (unlock = its own extra-rigor mini-spec, frozen separately — user directive);
34 sink-keyed memory + 35 write-into-highway (unlock = CO-A1 lands a non-deflationary
world AND an engineering charter is opened); 42 stages iii/iv (unlock = a working
amplifier successor re-charters them); 44 (unlock = a substrate with ≥0.15 headroom on
BOTH discriminator arms); 60 public artifact (unlock = items 19 + 47 + 58 all
satisfied); 84/W1-T (unlock = the leak-corrected update-projection is built);
51's M-C9 repair-at-large (unlock = any reader beats twins; adjudicated by CO-V7).
PROCESS (folded into this pack): 19-registers+counting (§1.5, §9.7), 26 (§10
interior/boundary split rule), 48 (§5 standing rules), 58 (§13 regime registry),
85(a,b,c) (§10 report-generator fixes), 87 (binds CO-A1's battery), 88 (all errata
carried: (j) binds CO-V1's positive control — the amplifier twin band is rebuilt the
burn leg's way before it gates; (k) the q_proj-scoped/KV-width caveat sits in §8;
(m) feeds CO-V3's 4-way gate), 89 (§6.5.8, §10).
DEFERRED (named successor or director decision, with the reason): 18-remainder
(unlocks after CO-X1's roster survives), 32 probe-transfer + 36 v-seeding (director
decision: run after CO-A1/CO-A2 fix what the probes and the lever would mean — item 32
is world-dependent per item 19b; item 36's incumbent test is unaffected but rides the
same charter), 38 distillation-aux + 42 amplifier successors (director decision:
engineering-leaning; queue for the next round on their own merits), 46 (substrate
question, low urgency), 31 route (b) own-Muon-pretrain (unlock = SHACKLETON V4 banks a
spiking substrate), 56-CPU + 57cd (substrate program), 59 (each demo gated on its
parent arm), 63–73 joy-wing remainder (except riders above), 79 (unlocks if CO-V2
lands), 83 (director decision; default census-only stands), 81's M-B5 eval-composition
caveat (folds into item 57 dial-c's deferral, restated there when that program opens).
DEBTS (mining, not runs — visible, not queued): B1 9.9-GiB token series;
81 HUMBOLDT figures; half-life taxonomy.

Regime registry (item 58): every COPERNICUS claim ships tagged {scale: 2–7B dense;
optimizer: AdamW family unless the cell varies it; batch/β2: recipe-of-record;
architecture: dense pre-MoE (+ smolVLA census row when X1 lands)} with untested cells
visible in the closeout table.

## 14. Freeze checklist (all must pass before the tag is cut)

1. **Instrument binding table** — for every arm: script path, flags, forward condition,
   return schema, alignment key — each VERIFIED against the tree at freeze (grep/open,
   never memory). State after the 2026-08-17 code-surface sweep (a very-thorough
   read-only pass over both worktrees; RE-verify at freeze — code drifts):
   **VERIFIED (path + flags + return opened):**
   `infra/aws_pg/jobs/invariant_core_func.py` MERCATOR copy (A1 operator; hardcoded
   4-arm battery; `--k-grid 8,32,128`; cached-value preflight; anchor
   `results/invcore_func/out/invariant_core_func.json`);
   `infra/aws_pg/jobs/conserved_core.py` (A1 energy-matched-null precedent, N_EM_DRAWS);
   `infra/aws_pg/jobs/mercator_mq2.py` + `infra/pg/mercator_gauge.py` + `gauge_fix.py`
   (A2; `delivery_ratio = motion_share/grad_share`; `--lr` exists; anchor
   `results/mercator_mq2`, 120 rows);
   `infra/aws_pg/jobs/mercator_a3b.py` + `mercator_train.ScalarDenomAdam` +
   `darwin_train.ExactAdam` (A2/M5; anchor `results/mercator_a3s2`, 131 atlas rows);
   `infra/pg/mercator_predict.py` + `results/mercator_w0gpu4/out/M-8/atlas.jsonl`
   (M1/F1 scorer anchors, 432 rows);
   `infra/pg/mercator_rowgram.py` (X2: `stream_row_grams`, `build_row_banks`,
   `planted_rowspace_null` — positive control REUSED; deltas stream live from the Hub,
   `humboldt_weights.ft_cloud`, base `google/paligemma-3b-pt-224`);
   `infra/aws_pg/jobs/mercator_m7.py` (V3; `--banks-s3` default STALE by construction
   — pass explicit prefixes, e.g. the recensus6 banks the runs of record used);
   `infra/aws_pg/jobs/mercator_e3.py` (V5; `--bits --protect-frac --contexts`);
   `infra/aws_pg/jobs/tenant_x.py` + `results/tenant_x4/out/adamw_s0/lag_bank{,_rand}.npz`
   (M4; per-step, 500×3 layers);
   `infra/aws_pg/jobs/mercator_ontogeny.py` + `darwin_w0_ext.py` (B6 OLMo revisions);
   `darwin_w1_icl.py::ContextAmplifier` + `grain_s_steer.py::captions_under` pattern
   (V1 components); shackleton worktree `infra/vast/gamma_check.py` (F1 logic, copy);
   HUMBOLDT B1 series `humboldt/humboldt_b1/vectors/` 9.94 GiB + banks
   `humboldt/banks/` 900 objects (F3/bank library);
   `scripts/compute_baselines.py` in MAIN (V2 baselines);
   `pg` launcher + `run_job.sh` conventions (`--out /work/out` → `<prefix>/out/`);
   `mercator_critic.C9`, `mercator_assemble_wave`, `mercator_core.load_recensus_banks`.
   **STILL ⟦BIND-AT-FREEZE⟧:** SGD-arm lag_bank existence (M4); X4 short-run delta S3
   prefixes (W1-U/W2-A/W1-S); V4 W1-M projection code; B2 lm_head/final-norm loader
   surface; V6 J-lens availability on Neuronpedia; F3 32-dim projection refs; M5's
   coupling-statistic identity (from the XGEN-FPERP artifacts); the frozen 24-delta
   (repo, sha) manifest itself.
   **Two-objects register (f_perp lesson):** "core32" in CO-A1 (raw bank at the
   post-LN site) and "core32" in CO-A2 (γ-folded, gauge-transported) are DIFFERENT
   objects under one name — no output sentence equates them; the per-layer
   folded-vs-raw mean cos² is banked.
2. **Reuse ledger — NEW code (each weight-free dry-run gated on tiny tensors,
   planted-effect + null, BEFORE freeze; regenerated v0.5 from §2.1/§2.2):**
   (a) A1 battery extension of `invariant_core_func.py`: explicit `--bank-dir` + hash
   assertion; anti/topsigma/bottomsigma/topenergy/complement banks as loadable arms;
   energy-matched draws; permutation twins + their same-construction reference draws;
   set-difference banks; the SCOPE (full-residual) and layer-group cells; the frozen
   delta-manifest argument with exact-set assert; the ACT-pass re-point to the
   wikitext D-half; removed-energy accounting; the bank-overlap matrix; the three
   collision neutralizations (ACT_LIVE_RATIO demotion, cached-MMLU preflight →
   clean-ppl gate, internal `verdict` rename); the D/C window-block splitter.
   (b) A2: init-noise arm; per-step path-share accumulation; per-layer per-bank
   grad/motion banking (the B3 rider); v̂ statistics banked at ≥3 checkpoints from
   `ExactAdam.self.v`.
   (c) X2/X3 same-spectrum random-basis null generator (N1 both-sides, N2 one-side).
   (d) X3 mixed-input census job (attention-weighted v-mix input spectrum from
   forwards).
   (e) V1 clamped-generation job (compose ContextAmplifier + generate-under-hook).
   (f) M1 two-stage scorer added to `mercator_predict.py`.
   (g) M2/M3 optimizer surfaces: Muon wiring into the fine-tune harness (`Muon`
   exists in `darwin_train.py`); Lion implementation (VERIFIED ABSENT from the tree).
   (h) `scripts/copernicus_launch.sh` (adapt `mercator_launch.sh`: stamp, gate-check,
   refuse dirty tree, claim prefix, then `pg run --no-weights` where weights stream
   from the Hub). REUSED lines re-verified at freeze.
3. **Data manifest** — content hashes for deltas, banks, corpora; D/C salt fixed.
4. **Anchor list** — NO anchor is assumed local: every anchor row carries its S3 URI,
   checked, not trusted. (The mercator worktree's `.mercator_report_cache/` mirror is
   GITIGNORED and will not exist in the fresh `science/copernicus` worktree; only
   git-tracked anchors like `results/invcore_func/invariant_core_func.json` resolve
   as repo paths. The M-8 atlas, a3s2, e3, mq2, tenant_x4 URIs are bound at freeze.)
5. **Falsification check** — each arm's kill branch is achievable by an observation the
   design can produce.
6. **Index registration** — RESEARCH_INDEX.md + README ledger rows added.
7. **Review record (§15)** — at least one different-model adversarial pass + one
   methodological pass folded, with dispositions logged.

## 15. Iterative review record (live during authoring; frozen with the spec)

- v0.1 (2026-08-17): initial draft from the queue breakdown.
- v0.2 (2026-08-17): folded the MERCATOR propagation draft's successor-facing content —
  the eight gate-design rules (§6.5, binding), the executor mandate + inherited house
  rules (§0.1/0.2), expectations.jsonl pre-logging, wave-structured budget with the
  oversubscription check (§12), full-battery-per-axis figure rule, and the
  SHACKLETON-verified reuse candidates in §14. Sources read in full: propagation draft,
  coverage table, director mining note, SHACKLETON spec (boundary confirmed: V1–V4
  consume-only; this program is pg-only per user directive).
- v0.3 (2026-08-17): instrument-binding verification pass folded (very-thorough
  read-only sweep of both worktrees + the shackleton worktree). Material findings:
  (1) **item 24's "FREE reread" premise is FALSE** — the banked mq2 atlas has
  `layer=null` on all 397 rows; CO-B3 re-chartered as a small W-1 GPU cell with NEW
  per-layer banking (the blind survives: prediction logged before the field is first
  computed/read). (2) The FUNC harness has NO bank flag — the A1 battery extension is
  NEW code; native k-grid {8,32,128} adopted; the operator is an activation-side q/k
  read-path projection and E-A1 is scoped to that site. (3) `delivery_ratio` is
  share-normalized (motion_share/grad_share), which is what makes the lr ladder a
  meaningful matched-degradation control. (4) TENANT banked per-step lag components
  (adamw arm verified; SGD arm to verify) — CO-M4 is CPU-first with a ≤1-run fallback.
  (5) `--banks-s3` defaults are stale by construction — every invocation passes
  explicit producer prefixes (reinforces §0.2). (6) Energy-matched random null
  (conserved_core precedent) added to the A1 battery. (7) topenergy is NOT in the
  standard bank files — constructed in-job from the activation pass.
- v0.4 (2026-08-17): ROUND-1 REVIEW FOLDED. Two independent Opus-class adversarial
  passes (methodological, 41 defects; domain/statistics, 26 findings — the latter
  verified against instrument source AND the banked anchor artifact). All blockers
  accepted and fixed; headline dispositions:
  (1) topsigma's dual role (positive control AND verdict rival) made H-P1
  unconfirmable → adjudicated bank set = {core, anti, topenergy}; σ twins are
  instrument controls with a dynamic-range gate; ARTIFACT branch now reachable.
  (2) Equal-k contrasts nearly force TRAFFIC (core-128 already holds ~27.6% input
  energy — recomputed from the anchor; topenergy is the width-wise energy maximiser)
  → removed-energy fractions banked per cell, damage-per-unit-energy co-primary,
  equal-ENERGY contrast + set-difference banks (core⊖topenergy, topenergy⊖core)
  adjudicate, bank-overlap matrix mandatory with a non-adjudicating flag.
  (3) θ_struct = 1+2·CV_rand degenerate (anchor CVs 1.397/0.622/0.080; a negative
  draw at k=8) → ΔNLL scale, additive margins, w_rand = band width over ≥5 nested
  draws, paired bootstrap on shared window resamples.
  (4) ρ ignored the release SIGNATURE (core up, others down) → outcome = S = log
  delivery(core) − median log delivery(others), net AND path delivery co-checked;
  VOID-FOR-CONFOUND branch for whole-battery rises.
  (5) wd ladder = a control that cannot show release (decoupled wd injects −lr·λ·W
  into net ΔW, no gradient counterpart — verified in ExactAdam.step) → EXCLUDED with
  stated reason; init-noise ladder replaces it; lr ladder runs BOTH sides.
  (6) ppl-matching + 3-seed bootstrap → regression design (hadamard above/inside the
  ladder's prediction interval at its own ppl) + exact 3-vs-3 permutation.
  (7) v̂ gate ill-posed (banks are input-space, v̂ is elementwise) → three axis-aligned
  statistics at ≥3 checkpoints, with the composite gate REQUIRED to fail on hadamard.
  (8) D/C "document-id" key does not exist in the instrument → window-block split at
  article granularity, byte-identical windowing, thresholds.json hash enforcement.
  (9) CO-B3 rides CO-A2's per-layer banking at zero GPU (three-line harness change).
  (10) Instrument collisions neutralized (ACT_LIVE_RATIO early-return, cached-MMLU
  preflight, in-script verdict field); frozen delta manifest as argument; --bank-dir;
  fp32-path bank derivations; topenergy pinned (D-half, one-hot, γ-twin).
  (11) Every verdict-bearing arm now has a §6.3 gate (M4, M5, B6, F1b, F2 simulation
  envelope, F3 permutation null, F5, F6, X1-census, X5, X6, V5, V6b, V7); M2/M3 law
  kill = the pinning ORDERING Adam > Lion > Muon; V1 primary readout designated.
  (12) Multiplicity families by hypothesis tree; promotion rule k=2 stated; CI-
  separated defined; seed-layer inference never bootstrap at n=3; ±stat±syst.
  (13) Coverage repairs: item 26/85(b,c)/88(j,k) now carried in the body; GATED rows
  carry unlock text; 38/42 re-filed as director deferrals; 31(b), 74(c), 63-else,
  81-caveat, 51-single-row, 75-catch-3 rows added; X2 grid row re-labeled DISCOVERY
  (item 82's pre-reg spends only on SHACKLETON V2 deltas); SHACKLETON overlap
  resolved in writing (replicas never pooled; two propagation notes).
  (14) Budget in hours per arm; all waves sum ≤ cap at authoring; B1 upgraded to the
  three-instrument contamination battery with the plant at observed effect size.
  Explicitly NOT adopted: none — every accepted finding is in; three findings were
  adopted in modified form and recorded as such: C1-10's jackknife constant set to 4
  SD (the critic left it open), C2's k-grid extension adopted as {2,4,8,16,32,64,128}
  with decisive k kept at 128 for anchor continuity, and CO-M2's cap kept at 3 runs
  with an explicit COVERAGE-IMPOSSIBLE branch instead of a raise.
- v0.5 (2026-08-17): ROUND-2 VERIFICATION REVIEW FOLDED (fresh Opus-class pass over
  v0.4; verdict was NEEDS-ANOTHER-PASS, 36 findings — ~two-thirds v0.4 consistency
  debris, one-third real gaps; all accepted). Highlights of what changed:
  §9.3 now banks the 7-point grid in TWO stages (grid banks pre-D; k_b +
  set-difference banks post-D via thresholds.json — they are functions of D energy
  and could not exist at pre-D banking time); the ACT/energy corpus is stated
  (wikitext D-half re-point is NEW code; the stock MMLU ACT pass survives only in
  the anchor preflight — the co-primary never divides wikitext damage by MMLU
  energy); margins got a second scale (m_sup/m_eq = frozen fractions of D-half core
  ΔNLL, floored by w_rand — the anchor shows w_rand alone is ~250× below the effect
  scale, which made EXTREMES unfireable); TRAFFIC is now symmetric with a precision
  requirement (an underpowered equal-energy cell lands AMBIGUOUS, not the
  deflationary verdict); the NON-ADJUDICATING fallback branch is written out; both
  primaries evaluate ALL branches then apply a stated precedence (SPLIT before
  clean/degradation in A2); A2's regression is pinned (linear in ppl, per-ladder,
  admissible arms only, PI precision floor → COVERAGE-IMPOSSIBLE) and its run
  accounting now matches the harness's own ≥3-seed assert (10 invocations ≈ 30
  fine-tunes; seeds exempt from the drop-seeds degradation order); both k=2
  primaries are exempt from BH (stated with the reason); CO-V2 and CO-B5 got real
  gates; CO-M4's highway conjunct became a context row (nothing banked produces it)
  and "highway" got a frozen definition in CO-M1; M2/M3's ordering test got its
  inference unit (per-layer sign test, ≥14/18) and the Muon/Lion surfaces entered
  the NEW-code ledger (Lion VERIFIED ABSENT in the tree); the D/C splitter's rules
  are frozen (marker regex, first-token block assignment) and it is in the ledger;
  §1.2 maps all five branches of each primary to actions; §1.3 restated over the
  adjudicated set with the instrument correctly described; stale θ/ρ/matching/
  wd/3-k-grid text purged from §1.3/§8/§9/§11; X1/X6 split into charter + verdict
  halves with grid rows; the small-k prediction got a scored gate (§6.1.7); V-tier
  preflight anchors named with a default tolerance; §14.2 regenerated from the
  estimand sections; §14.4 requires S3 URIs (mq2/tenant_x4 are S3-only). Round-2's
  own overscope note adopted: ARTIFACT is realistically reachable only at small k —
  §15's v0.4 claim is rescoped accordingly.
- v0.6 (2026-08-17): ROUND-3 FOLD VERIFICATION FOLDED (fresh Opus-class pass over
  v0.5; confirmed all ten round-2 fix groups converged and all three sampled §14.1
  bindings accurate against the tree; 15 residuals, all accepted). The two rule
  holes closed: (F1) COVERAGE-IMPOSSIBLE now outranks MECHANISM-CLEAN /
  DEGRADATION-DRIVEN — A2's confirmatory positive can never rest on the permutation
  test alone when no ladder survives; (F2) stage-2 banks (k_b, set-differences) get
  matched-DIMENSION null bands from the same nested draws, and are adjudicating
  cells under cap_sat/decisive-k. Surgical fixes: the A1 precedence is now an actual
  table (ARTIFACT outranks TRAFFIC; the effective sink-vs-anti bar is m_eq, stated
  plainly); the fallback replaces only the topenergy leg (anti stands); TRAFFIC got
  an absolute CI half-width cap; §1.2 maps A2's sixth branch
  (COVERAGE-IMPOSSIBLE); the bisection extension is assigned to the lr ladder;
  ΔNLL-per-unit-energy relabeled a context row; M4 bands against the SGD arm's OWN
  random reference (never imported) with the highway grid clause marked
  conditional; the small-k gate's BH status stated (secondary, corrected); no
  anchor assumed local (the report cache is gitignored — S3 URIs at freeze);
  stale §/count/order references corrected.
- v0.7 (2026-08-17): **FREEZE PASS — §14 checklist executed against the tree.** Tag
  `copernicus-freeze-v0.7`, branch `science/copernicus`, worktree
  `../ntm-frozen-gemma-copernicus`. Every ⟦BIND-AT-FREEZE⟧ row resolved against S3/the
  tree, three of them changing the program:
  (B1) **SGD-arm lag banks EXIST** — `results/tenant_x4/out/sgd_s0/` and `sgd_s1/`, each
  with its matched `lag_bank_rand.npz`. CO-M4 therefore runs entirely from banked data on
  CPU; its ≤1 fallback GPU run is NOT needed, W-1 returns 3 L40S-h, and item 63 re-files
  as DEFERRED-with-unlock exactly as §13 specifies. The §6.3 highway comparison stays an
  unfilled context row (no banked highway projection), as §11's conditional anticipated.
  (B2) **CO-X4's input does NOT exist** — no DARWIN short-run prefix banks ΔW. Verified on
  `darwin_w1_u`: 241 atlas rows carrying `retention_ppl`/`task_loss`/`core_energy_gauge`,
  ZERO vector refs, no object >50 MB anywhere in the prefix. §6.4 governs: the arm PARKS
  with unlock (= any run that banks short-FT ΔW or per-layer Grams), and no substitute
  population is improvised. CO-A2's 30 fine-tunes are one recipe, not a task cloud, and
  are explicitly NOT a stand-in.
  (B3) V4's projection code resolves to `infra/aws_pg/jobs/darwin_w1_edit.py` (W1-M ran and
  is a mechanism report); its banked RESULT prefix is still unresolved and is re-listed as
  a W-2 precondition, not a W-0 blocker.
  Resolved and bound: A1 anchor `results/invcore_func/out/invariant_core_func.json`; A2
  anchors `results/mercator_mq2/out/M-Q_stage2_result.json` + `results/mercator_a3s2/`;
  V3 `results/mercator_m7/out/M-7_result.json`; V5 `results/mercator_e3/`; M5
  `results/xgen_fperp_pg1/out/xgen_install_fperp.json`; F3 `humboldt/humboldt_b1/`; the
  frozen 24-delta manifest is now `infra/pg/copernicus_delta_manifest.json`, sha256
  `ca2aa04b…`, extracted from the anchor's OWN resolved (repo, sha) pairs so the cloud is
  identical to the one the anchor ran on and no live Hub roster query survives.
  **Four instrument corrections, each found by reading source and each measured rather
  than assumed** (all four are pre-freeze amendments; none reinterprets a rule to flip a
  verdict):
  (i) `_processor_text_ids` is DEAD CODE inside `invariant_core_func.py` — defined there,
  imported only by `mercator_d2`/`mercator_e2`, while the file's own `_ppl_blankimg` still
  tokenises without the processor's appended newline. §2.1/§14.1 call this file "the
  `_processor_text_ids` fix", which is inaccurate. That path RAISES whenever the tokenizer
  merges the newline; the anchor's 120 windows happen not to trigger it and CO-A1 needs
  ≥240. The COPERNICUS job uses the corrected tokenisation and the preflight scores BOTH
  on the anchor's own windows, banking the gap as a measured systematic.
  (ii) The anchor projects in the MODEL's dtype (bf16). At k=128 the residue is large
  enough to add damage of its own, landing precisely on the bottomsigma FLOOR gate and the
  set-difference cells. COPERNICUS projects in fp32 and banks the bf16-vs-fp32 residual.
  (iii) The anchor's matched-random null is NOT nested (an independent QR per k; numpy
  fills row-major, so changing k changes every entry), while the structured banks ARE
  nested by construction. §2.1's nested rule is now implemented as one Haar draw per
  (seed, layer) sliced to every k.
  (iv) **§2.1's frozen splitter regex is wrong for its own stated intent.** `^ = .+ = $`
  also matches wikitext SECTION headings (' = = Gameplay = = '), so "article blocks" would
  have been section blocks and two consecutive sections of ONE article could straddle the
  D/C firewall — the adjacent-context leak the block split exists to prevent. Corrected to
  the single-'=' rule, keeping the frozen INTENT (article granularity). Demonstrated in the
  dry-run gate, which asserts the spec's regex matches the section heading.
  Also: the §6.1.5 and §6.2.4 decision procedures are implemented as PURE functions
  (`copernicus_core.a1_verdict` / `a2_verdict`) so every branch and both precedence tables
  are exercised against planted inputs before any GPU is held; CO-A1 is split into a banks
  PRODUCER and a scoring consumer (the `--bank-dir` + hash discipline §2.1 requires, ending
  the ~300 GB in-job rebuild); A2's admissibility thresholds are frozen to `thresholds.json`
  the moment the unrotated reference completes and BEFORE any ladder arm's delivery is read
  (§9.1b); A2 scoring is a separate CPU job so a scoring bug never costs GPU time. 58
  weight-free dry-run tests (planted effect + null on every routine) are wired into
  `scripts/copernicus_check.sh`, so no arm reaches a GPU unless they pass at the shipped sha.
  **Staged-execution deviation, stated plainly:** §14.2 asks for every NEW instrument's
  dry-run before the freeze tag. The freeze here covers the SPEC and the two primaries plus
  their riders; each later arm carries its own dry-run gate as a precondition of its own
  launch, enforced by `copernicus_check.sh`. The alternative — authoring 40 arms before any
  compute — would idle the whole budget for no epistemic gain. No arm runs ungated.
- Pending at freeze: the §14 checklist (bindings re-verified at the freeze SHA;
  dry-runs green; manifest hashes; index registration; the ⟦BIND-AT-FREEZE⟧ rows
  resolved — SGD lag_bank, X4 prefixes, V3/V4 anchors, W1-M code, B2 loader, V6
  Neuronpedia check, F3 32-dim refs, M5 coupling identity, the delta manifest, the
  S3 anchor URIs). Freeze itself (tag + SHA + UTC into §0) happens after the user's
  read of this draft.
