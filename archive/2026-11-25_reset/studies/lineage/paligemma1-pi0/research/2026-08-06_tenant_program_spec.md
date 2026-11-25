# TENANT — program pre-registration: the in-core placement anomaly, and why the core won't move

> **The successor object.** PRAGNANZ banked an exploratory anomaly that inverted its own
> registered prediction: rank-32 adapters confined **inside** the deadlocked core reached the
> highest endpoints on both seeds (S 0.939/0.918 vs ⊥ 0.803/0.798 and random 0.803/0.810) —
> on one task, two seeds, no structured controls. Simultaneously PRAGNANZ killed the deadlock's
> last two candidate mechanisms (stiffness was already dead; mean-cancellation died at p = 1.0),
> leaving a confirmed phenomenon with no explanation: ~9× gradient in, ~0.31× motion out, normal
> mean-to-variance, strongly aligned with DOME's nuisance object, mechanism unknown. TENANT runs
> both to decision: **Wing P** — does in-core placement survive its boring explanations and
> generalize (the program's live practical-leg candidate)? **Wing X** — which of three registered
> mechanisms freezes the core, and why does a tenant adapter convert the same signal the host
> weights never convert? The name: an adapter given exclusive tenancy of an avoided channel.

## 0. Status, provenance, and the executor's mandate

### 0.1 THE EXECUTOR'S SUCCESS METRIC (verbatim standing text; read first)

**The research outcome belongs to the research director. Your success is measured by exactly one
thing: the absence of bugs, wrong assumptions, and mistakes.** The anomaly dying under its
leverage control is a full win. The anomaly surviving is a full win. Every sealed prediction
reported as a loss is a success. What counts against you: a number matching no artifact; a null
or kill-condition without range or power; a claim wider than its measurement; a silent
deviation; results from uncommitted code. The bar: GESTALT 26/zero, PRAGNANZ 6-defects/
zero-wrong-banked. **Truth is the biggest win we can ask for; you are its custodian, not its
author.**

### 0.2 Mechanics

- **Type:** program pre-registration. **NOT YET FROZEN.**
- **Governance (all standing clauses + one NEW):** authoritative copy in the executor worktree
  (`../ntm-frozen-gemma-tenant`, branch `science/tenant` from current `main`); freeze
  sha-compares executor vs director copies, HALT on mismatch; `claimed-by` markers (one
  question, one owner — verify, never re-run); coverage enumeration at freeze; **NEW standing
  clause (the PRAGNANZ K=32 lesson, sixth null-without-range): at freeze, print a power/
  detectable-effect floor for EVERY kill-condition and primary contrast ("N2-power"), computed
  from banked variance sources — a primary whose max power against its registered effect size
  is < 50% may not freeze; redesign or re-scope first.**
- **Consume-at-freeze (verdicts + artifacts, recompute everything):** PRAGNANZ's banked M5 arms
  (the anomaly cells), core bases (q_proj scope per the resolved split), per-step gradient logs
  (M1 instrumented runs), anchor-gate table (which tasks have valid criteria — refcoco invalid,
  okvqa marginal per the FIX record; re-run the gate, do not quote it).
- **Parents (verdicts only):** PRAGNANZ (the anomaly; mean-cancel dead; DOME-alignment
  census-grade; ceiling 0.8%; the ladder power lesson) · ERLANGEN (H_repelled 9×/0.31×;
  stiffness refuted via top-σ moving 34×; core coordinate-localised — row-leverage ~57× Haar,
  **the source of Wing P's mandatory leverage control**) · invcore-FUNC (the core is
  load-bearing: ablating it +49 ppl — the source of Wing P's collateral tension) · STENCIL
  (verdict-level contrast: adapting into the *curvature* subspace reached LOWER competence —
  placement effects are subspace-specific, which is why structured controls are non-negotiable)
  · FULCRUM (training interventions act generically — random-matched arms everywhere) ·
  GESTALT/PRAGNANZ instruments as banked.
- **Literature gate at freeze:** the nearest neighbors are adapter-initialization/placement
  methods that align to structure of the SAME model (principal-direction inits, gradient-aligned
  inits). Our object differs — placement along the fine-tune FAMILY's avoidance structure,
  precomputed once per base model — but this novelty claim is **not to be written in any doc
  until a web + claim-level check at freeze confirms no prior work places adapters by
  family-consensus avoidance**. If prior art exists, the program proceeds unchanged (the
  science stands); only the novelty sentence dies.
- **House rules verbatim:** baseline discipline; firewall; eager; no-Modal; quota defaults;
  `HF_HUB_DISABLE_XET=1`; flags last; different-model critic before DONE with S3 access
  verified first (`AWS_PROFILE=fuelos`); registries + memory after the fold; complete-sweep
  figures, nulls overlaid, band widths and power floors printed.
- **Compute cap: 150 GPU-h.** §12 cut order.

## 1. Questions and hypotheses

### 1.0 The questions

| # | question | what changes on the answer |
|---|---|---|
| Q1 | Does in-core placement beat matched controls **out of task** and **across seeds/ranks**? | the practical leg lives or dies |
| Q2 | Is the win **core-specific** — or explained by coordinate-leverage, structured-subspace effects, or any-k=32-subspace? | separates a recipe from an artifact |
| Q3 | What is the **collateral** of tenanting a load-bearing channel (general-function cost/benefit)? | decides whether a win is a recipe or a trade |
| Q4 | Which registered mechanism freezes the core: optimizer suppression, q/k-paired cancellation, or take-and-revert dynamics? | the deadlock's explanation; also predicts *why* tenants convert |
| Q5 | Does the tenant's endpoint advantage track the in-core gradient signal it captures? | links the wings; the conversion story becomes measurable |

### 1.1 Wing P — placement (Q1–Q3)

Placement arms (constructions frozen; the adapter's input-side basis is confined to the named
subspace, PRAGNANZ M5 code REUSED):

| arm | subspace | kills which explanation |
|---|---|---|
| **in-core** | the inherited q_proj core (k=32) | — (the claim) |
| **leverage-matched random** | random k=32 with the core's row-leverage profile (NEW sampler) | "it's the coordinate spikiness, not the core" — **the most dangerous confound (row-leverage 57× Haar)** |
| rank-matched random (fresh draws per task/seed) | Haar k=32 | "any subspace constraint helps" |
| **top-σ** | leading right-singular subspace of the frozen W | "any *structured* subspace helps" |
| **other-layer core** | the core from a different layer, transported naively | "core-ness anywhere works" (specificity) |
| unconstrained LoRA | full input space | the practitioner baseline |

| id | hypothesis | killed by |
|---|---|---|
| **H_tenant** | in-core beats leverage-matched AND rank-matched controls on endpoint at matched budget, across ≥2 of 3 tasks, seed-stable | in-core inside the control band on ≥2 tasks (anomaly was task-specific or leverage-borne) — *registered prior: weak lean from the anomaly (2 seeds, 1 task is thin); the boring outcomes are written here first* |
| **H_leverage** (boring #1) | the leverage-matched arm matches in-core | in-core > leverage-matched beyond seed bands |
| **H_any-structure** (boring #2) | top-σ matches in-core | in-core > top-σ |
| **H_low-collateral** | tenancy of the avoided channel leaves general function intact (battery + wikitext ppl ≈ unconstrained arm) | collateral worse than unconstrained — then **H_high-collateral**: the channel is load-bearing (invcore-FUNC) and tenancy taxes it; *both registered, no favorite — this is a genuine two-sided tension between two banked results* |
| **H_rank-tracks-k** (secondary) | the advantage peaks near rank ≈ k=32 (the channel's capacity) | flat or monotone-in-rank advantage |

### 1.2 Wing X — mechanism (Q4–Q5)

Three registered mechanisms, each with a cheap discriminating measurement, none favored:

| id | mechanism | discriminator | killed by |
|---|---|---|---|
| **H_adam-suppression** | temporally-varying in-core gradient inflates Adam's second moment → tiny effective steps; fresh adapter state escapes | **SGD-vs-Adam replay**: short matched runs; if SGD moves the core where Adam didn't (in-core displacement ratio rises toward the gradient ratio), suppression is mechanical | SGD replicates the freeze |
| **H_qk-cancel** | the core is q/k-PAIRED (114× random, invcore-TRIV); attention reads the *product* W_qᵀW_k, so paired writes can cancel functionally — steps taken, product unmoved | project banked per-step g_q, g_k onto paired core directions; compute product-space displacement vs individual-matrix displacement (CPU, banked logs) | product-space motion ≈ individual motion (no pairing cancellation) |
| **H_take-revert** | steps into the core ARE taken and later reverted (orbit/limit-cycle) | lag-autocorrelation of the in-core step component across checkpoints (banked); strongly negative lag-1 = take-then-revert | autocorrelation ≈ matched-random directions' |
| **H_conversion (Q5)** | the tenant's advantage tracks captured in-core signal | log adapter-gradient norms during Wing-P runs (free rider); correlate endpoint advantage with captured-signal share across arms/tasks | no association (the advantage has another source — reported open) |

All three mechanisms can lose; "mechanism still open" is a legal terminal verdict (it already
survived two funerals — honesty over closure).

## 2. Estimands (population · contrast · variable · intercurrent · summary · instrument)

**P-grid.** *Population:* 3 tasks from the FT roster passing the re-run anchor gate (frozen at
freeze; refcoco excluded per its invalid anchor unless the gate now passes it), 6 arms × 3 seeds
× ranks {8, 32, 128} on the primary task, rank-32 only on tasks 2–3 (the H_rank-tracks-k sweep
is primary-task-only). Frozen SAV-class recipe; matched step budget; criterion from the anchor
machinery. *Contrast:* endpoint S per arm; steps-to-criterion secondary. *Variable:* task score;
collateral = battery + wikitext ppl (both directions registered). *Intercurrent:* an arm failing
criterion at max budget → censored, reported; an anchor-gate failure discovered mid-run → that
task VOID, never swapped silently. *Summary:* per-task arm contrasts with seed+item CIs;
the H_tenant verdict requires beating BOTH matched controls per §1.1. *Instrument:* PRAGNANZ M5
placement code (REUSED) + the leverage-matched sampler (NEW — algorithm frozen at dry-run,
weight-free-tested: sampled subspaces must reproduce the core's leverage profile within
tolerance AND be Haar-random conditional on it; both properties unit-tested).

**X-replay.** *Population:* the primary task, 2 optimizers (AdamW = house default, SGD+momentum)
× 2 seeds × 500-step instrumented runs (per-step in-core gradient and displacement logging,
`@no_grad` ports). *Contrast:* in-core displacement ratio under SGD vs Adam at matched loss
progress. *Summary:* ratio-of-ratios with run CIs. *Instrument:* ERLANGEN/PRAGNANZ
instrumented-run rider (REUSED).

**X-paired / X-orbit.** CPU analyses over banked PRAGNANZ per-step logs (sha-asserted): paired
q/k product-space displacement; lag-autocorrelation spectra in-core vs matched-random. If
per-step resolution is insufficient for lag analysis, one instrumented run is shared with
X-replay (no separate budget).

**Q5 rider.** Adapter-gradient norm logging inside every Wing-P run (free); post-hoc association
census, labeled exploratory.

## 3. Design — MDE, ordering

**Program MDE (~12 GPU-h): the anomaly's first out-of-task, controlled test** — task 2 ×
{in-core, leverage-matched, rank-matched random} × 2 seeds, rank 32. Three outcomes, all
pre-registered: in-core wins → Wing P proceeds to the full grid; leverage-matched ties in-core →
H_leverage (the anomaly was coordinate spikiness — a real finding about the core's *structure*,
Wing P closes); all tie → task-specificity (Wing P closes, anomaly scoped to its original task).
Wing X is independent and starts immediately (banked-log analyses are CPU; the replay is cheap).
Order: offline gate → consume-at-freeze + N2-power floors printed → MDE → {P-grid ∥ X-all} →
aggregate → critic → registries.

## 4. Data & units

Frozen manifests + anchor gate (re-run); PRAGNANZ banked cores, logs, M5 code; no new external
data. Every sampler seed logged; every new artifact hashed with per-cell provenance.

## 5. Controls (each with FAILURE signature)

| control | gates | FAILURE looks like |
|---|---|---|
| P1 leverage-sampler validity: matches the core's leverage profile within tolerance AND Haar-conditional (both unit-tested, weight-free) | the confound-killer arm | profile mismatch or hidden structure → arm VOID, H_leverage untestable, disclosed |
| P2 M5 anchor: the in-core and random arms reproduce PRAGNANZ's banked cells digit-level on the original task | harness continuity | drift → halt-fix |
| P3 placement-confinement check: the trained adapter's input span stays ⊂ its subspace (numerical tolerance, per checkpoint) | all placement arms | leakage → that run VOID |
| P4 SGD-replay sanity: Adam arm reproduces the banked in-core displacement ratio | X-replay | drift → halt-fix |
| P5 N2-power floors printed at freeze for every kill-condition (standing clause) | everything | a primary below 50% power freezing anyway → forbidden |
| P6 collateral instrument: ppl anchor digit-exact per load; battery on the unconstrained arm ≈ banked recipe values | Q3 | drift → collateral VOID |
| N1 band-range check on every null (standing) | all | zero-width or unreachable band → its test VOID |
| seeds ≥ 3 on the P-grid primary contrasts, ≥ 2 elsewhere; item-paired CIs | all | flips → unstable, no verdict |

## 6. Frozen rules

H_tenant requires beating BOTH matched controls (leverage + random) per task, ≥2 of 3 tasks,
seed-stable — mechanically checked. Collateral verdicts two-sided (H_low vs H_high), no
post-unblind reweighting. Mechanism verdicts per the §1.2 discriminators; disagreeing
discriminators → "mechanism open," reported as-is. No pooling across tasks without sign
agreement. No post-unblind rule swaps; superseded text labeled in place.

## 7. SAP

Families (BH q=0.05, m disclosed, VOID-adjusted): **F-placement** {in-core vs leverage (×3
tasks), in-core vs random (×3), collateral contrast} m=7 · **F-mechanism** {SGD-vs-Adam ratio,
qk product-space contrast, lag-autocorrelation contrast} m=3. Rank sweep and Q5: census.
Headlines from confirmation halves where item splits exist; run-level CIs elsewhere.

## 8. Threats

| threat | bound |
|---|---|
| the anomaly was leverage, not core-ness | the leverage-matched arm IS the program; P1 guarantees it's a real control |
| recipe/task-family narrowness | 3 anchor-valid tasks; scoped claim ("under the frozen recipe"); generalization beyond the family priced for a successor, not claimed |
| adapter-side gauge: "confined" adapters drifting off-subspace | P3 per-checkpoint confinement check |
| collateral tension misread (load-bearing vs avoided) | both hypotheses registered; ppl AND battery measured; no favorite |
| optimizer discriminator confounded by LR scale | SGD arm LR-matched by loss-progress, not nominal LR; both matchings reported |
| banked-log resolution insufficient for X-orbit | shared instrumented run pre-planned; no silent downgrade |
| novelty overclaim vs adapter-init literature | the §0.2 literature gate; the sentence dies before the science does |
| kill-conditions without power (the recurring defect) | N2-power standing clause; floors printed at freeze |

## 9. Runbook (autonomous; strict order)

1. Worktree + sync + sha-compare freeze + coverage enumeration + claimed-by + **N2-power floors
   printed**. 2. Offline gate: leverage sampler unit tests, confinement checker, product-space
   algebra, autocorrelation estimator on synthetics — each replaying a known event. 3. P1–P6.
4. **MDE** (journal the weak prior + all three pre-registered outcomes before unblinding).
5. Branch per §3; P-grid ∥ X-all. 6. Q5 rider logging throughout. 7. Aggregate → MAP cells
   (verdict + pointer) → figures (every arm × task × seed plotted; controls shaded; power floors
   annotated). 8. **Critic pass** (different model; S3 verified first) → fold/rebut → regenerate
   → registries + verdict memory + defect ledger (grid row). Pivots: instrument VOIDs terminal
   and clean; pool dry → house ladder; never idle; wings never block each other.

## 10. Prediction grid (filled at unblind, whatever lands)

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | MDE: in-core vs {leverage, random}, task 2 | tenant / leverage / task-specific | | |
| 2 | full grid: H_tenant (≥2/3 tasks, both controls) | lives / dies | | |
| 3 | top-σ and other-layer-core arms | specificity / any-structure | | |
| 4 | collateral (battery + ppl) | low / high / mixed | | |
| 5 | rank sweep | tracks k / flat | | |
| 6 | SGD-vs-Adam in-core displacement | suppression / not | | |
| 7 | q/k product-space cancellation | pairing-cancel / not | | |
| 8 | lag-autocorrelation | take-revert / not | | |
| 9 | Q5 association (census) | tracks signal / no association | | |
| 10 | power floors + gates + VOIDs | enumerated | | |
| 11 | defect ledger count + classes | reported | | |

## 11. Reuse ledger (verify at freeze on `science/tenant`)

REUSED: PRAGNANZ M5 placement code + banked arms + core bases + per-step logs · SAV recipe +
anchor machinery · instrumented-run rider (`@no_grad` ports) · battery/shell/manifests + ppl
anchors · matched-random infra (per-matrix seeds). NEW (weight-free-testable): leverage-matched
subspace sampler · confinement checker · q/k product-space analyzer · lag-autocorrelation
estimator · SGD-replay config. Verified-absent claims re-checked at freeze.

## 12. Budget + cut order

MDE ≈ 12 · P-grid ≈ 75 (6 arms × 3 seeds × primary + 3 arms × 2 tasks × 3 seeds + rank sweep +
collateral evals) · X-replay ≈ 10 · X-CPU ≈ 0 · riders free · **cap 150 GPU-h.** Cut order:
rank sweep → other-layer-core arm → task 3 (never below 2 tasks) → X-replay seed density. The
MDE, the leverage-matched arm, and the N2-power clause are never cut.

## 13. Self-audit vs the 13 principles

1 every hypothesis has its kill, incl. three registered boring explanations and a two-sided
collateral tension · 2 weak prior stated; three MDE outcomes pre-registered; N2-power floors
before freeze · 3 the leverage-matched arm is the achievable null for the headline; every band
range-checked · 4 six-attribute estimands; constructions frozen; confinement checked per
checkpoint · 5 discovery/confirmation splits where item-level; sealed journal predictions
before unblinds · 6 hashed artifacts, MAP pointers, consume-at-freeze recomputes · 7 placements
and replays are interventions; Q5 and rank sweep census · 8 §8 led by the leverage confound ·
9 different-model critic, access pre-verified · 10 "mechanism open" and "anomaly dies" are
first-class · 11 the MDE is one 3-arm contrast; the grid only follows a surviving MDE ·
12 P1–P6 replay known numbers before new contrasts · 13 ledger explicit; NEW modules
weight-free-testable; standing governance named, incl. the new power clause.
