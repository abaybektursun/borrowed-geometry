# PRAGNANZ — program pre-registration: which form does the network actually read, and what the deadlock is worth

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> **Where the program stands.** GESTALT ended with a dissociation nobody predicted: π0 keeps
> 93–98% of PG1's feature *directions* (crosscoder) but **zero** of its *arrangement* (splat
> correspondence 0.000, band-valid), while the behavior-keeping fine-tune keeps both (0.405) —
> arrangement tracks **behavioral survival, not lineage**. Separately, ERLANGEN left the
> deadlocked core (gradient ≈9× in, motion ≈0.31× out, stiffness refuted) with its mechanism
> unexplained and a literature-validated efficiency idea attached (DOME-adjacent, precomputable).
> PRAGNANZ is those two flagships run to decision. Named for the Gestalt law of Prägnanz —
> perception resolves to the form that carries the structure — because that is literally the
> question: **which level of structure do the readers consume?**

## 0. Status, provenance, and the executor's mandate

### 0.1 THE EXECUTOR'S SUCCESS METRIC (unchanged from GESTALT §0.1; read first)

**The research outcome belongs to the research director. Your success is measured by exactly one
thing: the absence of bugs, wrong assumptions, and mistakes.** Every outcome — arrangement
epiphenomenal, deadlock mundane, the A/B saving nothing — is a full win iff it is *true*:
validated instrument, nulls that could fire, every number traceable to its artifact. Sealed
predictions reported as losses are successes. The failure modes that count against you: a number
matching no artifact; a null without range (five programs, five catches — check EVERY null's
range before trusting it); a claim wider than its measurement; a silent deviation; results from
uncommitted code. The standing bar: GESTALT's 26-catalogued / zero-wrong. **Truth is the biggest
win we can ask for; you are its custodian, not its author.**

### 0.2 Mechanics

- **Type:** program pre-registration. **NOT YET FROZEN.**
- **Governance (all inherited clauses):** authoritative copy in the executor worktree
  (`../ntm-frozen-gemma-pragnanz`, branch `science/pragnanz` from current `main`); freeze
  **sha-compares** executor vs director copies and HALTS on mismatch; **`claimed-by`** markers
  (one question, one execution owner — verify-and-cross-reference, never re-run a claimed
  question); **coverage enumeration** at freeze (every probe family × every unit: measured /
  impossible / VOID-expected / pending).
- **Consume-at-freeze (verdicts, not numbers — recompute from artifacts):** the ERLANGEN-fix
  banked outcomes, specifically (a) the **q_proj/k_proj split** of the gradient/displacement
  ratios and (b) whatever CORE-PROVENANCE banked (its §5 record governs; do not re-run claimed
  legs). **Pre-registered branch on (a):** if the split shows the repelled signal lives in the
  healthy q_proj half → Wing M proceeds in full, q_proj-scoped; if it shows the signal was
  carried by the k_proj kernel → **M4/M5 are CANCELLED** (pre-registered, not a judgment call),
  Wing M reduces to M1–M3 as exploratory census, and the result doc says the deadlock claim did
  not survive its control. Wing R is independent of this branch entirely.
- **Parents (verdicts only):** GESTALT result (the dissociation; the splat instrument + atlases
  + correspondence bands; the twin-as-constructional-floor scope; splat-swap hook P3-validated) ·
  TESSERA/FIX (crosscoder feature survival; the seventh-pair band; N4 discipline) · ERLANGEN
  (H_repelled + the stiffness refutation; the intervention runner; quasi-metric costs) · LACUNA
  (shell, battery, manifests, replacement-not-subtraction) · FULCRUM (**training-time
  interventions act generically — every training intervention here carries a random-matched
  arm**) · DOME / GAF / GaLore (cite-verified at search level 2026-08-04; **claim-level read of
  DOME §2–3 required at freeze** — its centered-covariance estimator is M2's comparator).
- **House rules verbatim:** baseline discipline; firewall; eager; no-Modal; quota defaults;
  `HF_HUB_DISABLE_XET=1`; flags last; **critic pass (different model, S3 access verified before
  dispatch, `AWS_PROFILE=fuelos`) mandatory before DONE**; registries + verdict memory after the
  fold; complete-sweep figures with nulls overlaid.
- **Compute cap: 200 GPU-h.** §12 cut order.

## 1. The questions (each with its decision), then hypotheses

### 1.0 The six questions this program asks

| # | question | what changes on the answer |
|---|---|---|
| Q1 | Is the **arrangement** (the cloud's piecewise organization) causally read by the computation, or are **directions** sufficient? | decides what "preserved representation" must mean in every future map cell; adjudicates the GESTALT dissociation |
| Q2 | Can **restoring** π0's arrangement toward PG1's revive any behavior? | tests the replacement-asymmetry at the shape level; a revival would be a practical lead, a null completes the walls story |
| Q3 | Is the deadlock **mean-cancellation** (large per-batch variance, near-zero mean) as the tug-of-war story predicts? | the mechanism claim; also the theoretical basis for filtering |
| Q4 | Is our core **the same object** as DOME's nuisance subspace, or a different address with the same fingerprint? | same → we contribute the static/reusable version; different → two objects, both real, bigger story |
| Q5 | What **fraction of total gradient signal** is deadlocked (the savings ceiling)? | 1% → method-paper; large → training-efficiency result |
| Q6 | Does **filtering the deadlock pay** — fewer steps to criterion at equal endpoint, beyond a random-projector control? | the practical leg, live or dead by measurement |

### 1.1 Wing R (reading) — hypotheses

The instrument is a **4-rung resample ladder** at the fitted site, all rungs sharing the splat
machinery: (r0) unswapped forward; (r1) **arrangement-preserving resample** — redraw each
activation from its own splat component (structure kept, sample noise added); (r2)
**arrangement-scramble** — redraw with component assignments permuted across items under frozen
marginals (directions + second moments preserved, arrangement destroyed); (r3) moment-matched
twin resample (everything-but-moments destroyed — the floor). The causal contrast is **r2 − r1**:
identical machinery, identical marginals, arrangement is the only thing that differs.

| id | hypothesis | killed by |
|---|---|---|
| **H_arrangement-read** | behavior collapses at r2 while r1 ≈ r0 (readers consume the arrangement) — *registered lean, from GESTALT's correlation; weak prior, stated* | r2 ≈ r1 within paired CIs on both behavior-keeping units |
| **H_directions-suffice** | r2 ≈ r1 (the arrangement is epiphenomenal; directions carry the read) | r2 ≪ r1 beyond the paired band |
| **H_instrument** | r1 itself collapses (the resample machinery, not the scramble, kills behavior) → ladder VOID at that site/K | r1 within its GESTALT-P3-derived tolerance of r0 |
| **H_restore-null (Q2)** | transporting π0's cloud onto PG1's atlas revives nothing beyond matched-random transport (walls moved too — the LACUNA replacement lesson at shape level) — *registered* | any faculty rising beyond the random-transport band (a SHOCK; triple-checked before belief, per §5) |
| corroboration | the crosscoder-basis version of r2 (feature-marginal-preserving co-occurrence shuffle) agrees in sign with the splat version | disagreement → instrument-dependence reported, no pooled claim |

### 1.2 Wing M (deadlock) — hypotheses (conditional on the §0.2 branch)

| id | hypothesis | killed by |
|---|---|---|
| **H_mean-cancel (Q3)** | in-core per-batch gradient has variance ≫ mean² relative to matched-random directions (the deadlock is disagreement, not weak signal) | mean²/variance in-core ≈ matched-random (then the 9×/0.31× needs a different mechanism — reported open) |
| **H_same-object (Q4)** | principal angles between the core and the top centered-covariance eigenspace (DOME's estimator, reimplemented per its §3) are small vs the rotation null | angles ≈ Haar (different addresses; both reported) |
| **H_filter-pays (Q6)** | core-projected training reaches criterion in fewer steps than baseline, **beyond the rank-matched random-projector arm**, at equal endpoint capability and no worse collateral battery | savings ≤ random-projector arm (the FULCRUM generic-intervention outcome — the idea dies honestly) |
| **H_placement (adapter corollary)** | LoRA bases ⊥ core beat ∈-core bases rank-for-rank at matched budget | no ordering beyond seed bands |

Q5 (the ceiling) is a **census number, not a hypothesis**: the deadlocked fraction of total
gradient energy, computed from banked per-step logs before any new training run — if it is tiny,
M4/M5 proceed anyway (the method claim survives at small ceilings) but the result doc leads with
the ceiling.

## 2. Estimands (population · contrast · variable · intercurrent · summary · instrument)

**R-ladder (MDE).** *Population:* PG1 and ft-max (the two band-valid behavior-keeping units) at
the GESTALT-fitted site(s); frozen LACUNA manifests, discovery halves for any refitting,
confirmation halves for scored contrasts. *Contrast:* the 4-rung ladder; primary statistic
Δ(r2−r1) per unit, item-paired bootstrap. *Variable:* battery score (forced-choice primary).
*Intercurrent:* r1 tolerance failure → that (site, K) VOID; both sites VOID → H_instrument,
wing closes as VOID (a clean execution). *Summary:* Δ with 95% CI per unit; sign agreement with
the crosscoder-shuffle corroboration. *Instrument:* GESTALT's fitted atlases + splat-swap hook
(REUSED, P3-validated); NEW: the assignment-permutation sampler and the crosscoder co-occurrence
shuffler (both weight-free-testable; permutation seeds logged). π0 rung cells: `impossible`
(no behavior to kill) — enumerated at freeze.

**R-restore (Q2).** *Population:* π0-reshell, mm items. *Contrast:* transport π0's activations
by the frozen splat-correspondence map toward PG1's atlas vs (i) no transport, (ii)
matched-random transport of equal displacement. *Variable:* full battery + Δ_perception.
*Summary:* any-faculty revival vs the random band. *Instrument:* correspondence map (REUSED from
GESTALT Arm D) + transport hook (NEW). Registered prediction: null.

**M1 (Q3).** *Population:* banked per-step per-batch gradients from the ERLANGEN/fix runs
(sha-asserted); if per-batch resolution is not banked, one instrumented 500-step run per
destination (~4 GPU-h). *Contrast:* mean²-vs-variance decomposition of the in-core gradient
component vs matched-random directions (per-matrix seeds; q_proj scope per the §0.2 branch).
*Summary:* the ratio-of-ratios with run-level CIs.

**M2 (Q4).** DOME's centered-covariance top-eigenspace (streaming power method, reimplemented
from the paper at claim-level-read fidelity; k per its C² guidance) on the same runs; principal
angles to the core vs rotation null. Census + one confirmatory angle test.

**M3 (Q5).** Deadlocked fraction of total per-step gradient energy across ALL matrices
(banked logs; the census that prices everything).

**M4 (Q6).** *Population:* the SAV-recipe fine-tune (frozen: r512 recipe, one task, criterion
from P4-style anchors), 4 arms × 2 seeds: baseline · core-projector (precomputed, static) ·
**rank-matched random projector** (the FULCRUM control, non-negotiable) · DOME-style online
filter (the comparison the literature demands). *Variable:* steps-to-criterion; endpoint
capability; collateral battery. *Intercurrent:* an arm failing to reach criterion at max budget →
censored, reported. *Summary:* savings vs baseline with seed+item CIs; the claim requires
beating the random arm, not just baseline. *Instrument:* `sav_cell` family + a projector hook in
the optimizer step (NEW, `@no_grad`, weight-free-tested on synthetic updates).

**M5.** LoRA bases {⊥ core, random, ∈ core} × 2 seeds at matched rank/budget; steps-to-criterion
ordering. (Prior art caution folded: STENCIL/GATE3 found no *capability* advantage from
subspace-placed adapters — the claim here is *efficiency*, a different estimand; stated.)

## 3. Design — MDE, ordering

**Program MDE = the R-ladder on PG1, one site (~6 GPU-h).** One figure — four rungs, paired CIs
— answers Q1's core. Order: offline gate → consume-at-freeze verdicts + branch resolution →
MDE → R (unit 2 + corroboration + restore) ∥ M1–M3 (mostly banked/CPU) → M4 → M5 → riders →
aggregate → critic → registries. Wings are independent; neither blocks the other. Rider
(exploratory, priced, run if budget remains): the deadlock-boundary probe — do items with
opposing in-core gradient signs occupy different splat components (connects the wings; census).

## 4. Data & units

Frozen LACUNA manifests; GESTALT atlases + correspondence maps + bands (sha-asserted from S3);
banked gradient logs; the SAV recipe artifacts. Units: PG1, ft-max, π0-reshell (R); the M4/M5
training runs (fresh, seeded). No new external data. Every new artifact content-hashed with
per-cell provenance.

## 5. Controls (each with FAILURE signature)

| control | gates | FAILURE looks like |
|---|---|---|
| P1 r1 tolerance (arrangement-preserving resample ≈ splat-swap baseline, GESTALT-derived band) | the ladder's validity | r1 collapses → H_instrument, VOID |
| P2 permutation-sampler identity test: permuting with the identity permutation ≡ r1 bit-level | the scrambler | any delta → hook bug, halt |
| P3 crosscoder-shuffle self-test on a synthetic stream with planted co-occurrence | corroboration instrument | plant not destroyed / marginals not preserved → VOID |
| P4 M4 anchors: baseline arm reproduces the banked SAV curve within CI | the A/B harness | drift → halt-fix |
| P5 projector sanity: core-projector removes the intended component exactly (synthetic update test); random projector rank-matched, per-matrix seeds | M4/M5 | leakage → halt |
| P6 DOME reimplementation: reproduces its Fig-anchor behavior on a small synthetic (claim-level read first) | M2 | mismatch → M2 census-only |
| P7 restore-shock protocol: any Q2 revival is re-run on the confirmation half + a fresh seed BEFORE being reported (a positive here contradicts two programs — treble-check) | R-restore | — |
| N1 every band's range verified before use (the five-program lesson, now a named preflight: print each null's width; a zero-width or unreachable band VOIDs its test) | all | — |
| seeds ≥ 2 on every stochastic leg; item-paired CIs throughout | all | flips → unstable, no verdict |

## 6. Frozen rules

§1 tables applied mechanically; Δ(r2−r1) verdicts per unit, no pooling without sign agreement;
M4's claim conditional on beating the random arm; the §0.2 cancellation branch is mechanical;
no post-unblind rule swaps — superseded readings stay visible, labeled.

## 7. SAP

Families (BH q=0.05, m disclosed, VOID-adjusted with disclosure): **F-read** {Δ(r2−r1) PG1,
Δ(r2−r1) ft-max, crosscoder-corroboration sign test, restore-vs-random} m=4 · **F-deadlock**
{H_mean-cancel ratio, H_same-object angle, M4 savings-beyond-random, M5 ordering} m=4
(cancellation branch → F-deadlock m=2, disclosed). M3's ceiling and all riders: census.
Headlines from confirmation halves where a split exists.

## 8. Threats

| threat | bound |
|---|---|
| the scramble destroys more than arrangement (leaks into marginals) | P2/P3 verify marginal preservation mechanically; the r1-vs-r2 pairing isolates the permutation |
| K-dependence of the ladder (arrangement defined relative to the fitted K) | run at GESTALT's winning K + one half-K sensitivity rung, both reported |
| M4 savings are recipe-specific | scoped claim ("under the frozen recipe"); the random-projector arm bounds generic effects (FULCRUM) |
| the core object shifts under the §0.2 branch | branch pre-registered; q_proj-scoped throughout if taken |
| DOME comparison rides a misread of their method | claim-level read at freeze + P6 reproduction gate |
| a Q2 revival is too exciting to be true | P7 treble-check before any report |
| null-range failures (the recurring house defect) | N1 named preflight, every band, printed widths |
| executor outcome-attachment | §0.1; abstained/weak priors stated; both wings have registered kill-branches |

## 9. Runbook (autonomous; strict order)

1. Worktree + sync + sha-compare freeze + coverage enumeration + `claimed-by` markers.
2. Offline gate (weight-free): permutation sampler, shuffler, projector algebra, transport map,
   DOME estimator on synthetics — each replaying a known event; `py_compile` all.
3. Consume-at-freeze verdicts; resolve the §0.2 branch IN WRITING before any Wing-M compute.
4. P1–P6 preflights. 5. MDE (journal the weak prior + branch rules before unblinding).
6. Wing R completion ∥ M1–M3. 7. M4 (P4 first) → M5. 8. Riders if funded.
9. Aggregate → MAP cells (verdict + pointer) → complete-sweep figures (ladder rungs, arm curves,
   angle spectra — nulls always overlaid). 10. **Critic pass** (different model; S3 verified
   first) → fold/rebut → regenerate → registries + verdict memory + defect ledger (grid row).
   Pivots: any instrument VOID → its cells terminal (a VOIDed wing executed cleanly is a
   success); pool dry → house ladder; never idle; nothing waits on the other wing.

## 10. Prediction grid (filled at unblind, whatever lands)

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | Δ(r2−r1) PG1 / ft-max | arrangement-read / directions-suffice / VOID | | |
| 2 | crosscoder-shuffle sign agreement | agrees / instrument-dependent | | |
| 3 | Q2 restore vs random-transport | null (registered) / SHOCK (post-P7) | | |
| 4 | H_mean-cancel ratio-of-ratios | deadlock-confirmed / mechanism-open | | |
| 5 | core-vs-DOME principal angles | same-object / different-address | | |
| 6 | M3 ceiling (deadlocked fraction) | census number | | |
| 7 | M4 savings beyond random arm | pays / dies | | |
| 8 | M5 placement ordering | ⊥ wins / no ordering | | |
| 9 | §0.2 branch taken + gates/VOIDs fired | enumerated | | |
| 10 | defect ledger count + classes | reported | | |

## 11. Reuse ledger (verify at freeze on `science/pragnanz`)

REUSED: GESTALT atlases/correspondence/splat-swap + bands · lacuna shell/battery/manifests +
validity gates · sav_cell family + anchors · ERLANGEN intervention runner + banked gradient
logs · crosscoder banks (TESSERA/FIX) · matched-random/rotation null infra (per-matrix seeds).
NEW (each weight-free-testable): assignment-permutation sampler · crosscoder co-occurrence
shuffler · transport hook · optimizer projector hook (`@no_grad`) · DOME centered-covariance
estimator (post claim-level read). Verified-absent claims re-checked at freeze.

## 12. Budget + cut order

MDE ≈ 6 · R completion ≈ 30 (unit 2, corroboration, restore, sensitivity rung) · M1–M3 ≈ 12
(mostly banked/CPU) · M4 ≈ 80 (4 arms × 2 seeds + evals) · M5 ≈ 25 · riders ≤ 15 ·
**cap 200 GPU-h.** Cut order: riders → M5 → M4 seed-density (never below 2 on the
core-vs-random contrast) → R sensitivity rung. The MDE, the random-projector arm, and N1 are
never cut.

## 13. Self-audit vs the 13 principles

1 opposite predictions per table; both wings carry registered kill-branches incl. the §0.2
cancellation · 2 weak priors stated as priors; sealed rules before unblinds; branch resolved in
writing pre-compute · 3 r1-vs-r2 pairing = the achievable null; random-projector + random-
transport arms; N1 prints every band's range · 4 six-attribute estimands; instrument identity +
frozen permutation seeds · 5 discovery-half fitting, confirmation-half scoring; P7 for shocks ·
6 hashed artifacts; MAP cells are pointers; consume-at-freeze recomputes · 7 the ladder and the
A/B are interventions; M2/M3 censuses labeled · 8 §8 incl. the recurring null-range defect ·
9 different-model critic, access pre-verified · 10 VOID wings and dead practical legs are
first-class results · 11 the MDE is one figure; the expensive arm is last and cut first ·
12 P1–P6 preflights replay known events · 13 ledger explicit; every NEW module weight-free-
testable; governance clauses inherited and named.
