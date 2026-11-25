# REFEREE — program pre-registration: is Adam discarding signal or noise in the core?

> **The question, inherited from TENANT.** The deadlock is solved mechanically: the core's
> gradient is large but fluctuating, Adam's second-moment denominator inflates there, steps
> shrink ~mechanically; converged SGD moves the same core 16–22×, rising to the gradient ratio.
> What nobody knows: **should it move?** Three registered outcomes, all decision-relevant:
> **H_signal** — the motion Adam suppresses carries usable learning (a structured-preconditioner
> practical candidate: the whole field leaves it on the table); **H_noise-neutral** — the motion
> changes nothing (Adam is right; DOME's harmless-filtering evidence points here, and this is the
> **registered lean**); **H_guardian** — the motion actively HURTS, core-specifically (the freeze
> *protects* load-bearing machinery — which would finally explain the family's universal
> avoidance as an optimizer-borne protection mechanism, and reframe every "preserved core" cell
> in the map). The instrument is a **motion-dose ladder**: standard AdamW everywhere, except the
> in-core update component is replaced by a calibrated raw-gradient step at dose λ — with
> leverage-matched and Haar random-subspace dose arms as the generic-effect controls (FULCRUM,
> and TENANT's leverage-borne-capture lesson). Named REFEREE because that is the verdict being
> appealed: the referee shrinks steps in that direction — was the call correct?

## 0. Status, provenance, and the executor's mandate

### 0.1 THE EXECUTOR'S SUCCESS METRIC (standing text, verbatim; read first)

**The research outcome belongs to the research director. Your success is measured by exactly one
thing: the absence of bugs, wrong assumptions, and mistakes.** "Adam was right and nothing
happens" is a full win. Sealed predictions reported as losses are successes. What counts against
you: a number matching no artifact; a null or kill-condition without range or power **or with a
units error** (TENANT's N2 floor was mis-united — that exact defect is now a replayed known
event in the offline gate); a claim wider than its measurement; a silent deviation; results from
uncommitted code; **an intervention whose realized effect was never audited** (A-TENANT-1: a
projected gradient is not a projected update — every dose arm here carries a realized-motion
audit). The bar: the standing defect ledgers. **Truth is the biggest win we can ask for; you are
its custodian, not its author.**

### 0.2 Mechanics

- **Type:** program pre-registration. **NOT YET FROZEN.**
- **Governance (all standing clauses):** authoritative copy in `../ntm-frozen-gemma-referee`
  (branch `science/referee` from current `main`); sha-compare at freeze, HALT on mismatch;
  `claimed-by` markers; coverage enumeration at freeze; **N2-power floors printed at freeze for
  every kill-condition and primary contrast, computed in the SAME UNITS as the decision
  statistic and unit-checked by the offline gate replaying TENANT's units error**; a primary
  under 50% power against its registered effect size may not freeze.
- **Consume-at-freeze (verdicts + artifacts; recompute):** TENANT result (the 16–22× SGD
  sufficiency numbers + its X-replay optimizer configs, REUSED verbatim for the raw-step
  convention; the VOIDed necessity leg; A-TENANT-1; leverage-borne capture) · PRAGNANZ per-step
  logs + core bases (q_proj scope) · the anchor-gate table re-run (4/4 valid per TENANT incl.
  refcoco's pass — re-verify, do not quote).
- **Parents (verdicts only):** TENANT · PRAGNANZ (M4 seed-spread = the power source; ceiling
  0.8%) · ERLANGEN (9×/0.31×; leverage 57×) · invcore-FUNC (the core is load-bearing: +49 ppl on
  ablation — the mechanistic basis of H_guardian) · FULCRUM (interventions act generically →
  random-matched dose arms mandatory) · DOME (harmless-filtering → the registered lean; claim-
  level read already banked 2026-08-04).
- **House rules verbatim:** baseline discipline; firewall; eager; no-Modal; quota defaults;
  `HF_HUB_DISABLE_XET=1`; flags last; different-model critic before DONE, S3 access verified
  first (`AWS_PROFILE=fuelos`); registries + memory after the fold; complete-sweep figures with
  nulls, band widths, and power floors printed.
- **Compute cap: 100 GPU-h.** §12 cut order.

## 1. Hypotheses (three-way primary + the generic control; registered lean stated)

The intervention: standard AdamW fine-tune, except the update's in-core component is replaced by
a calibrated raw-gradient step at **dose λ** (§2 construction). Arms per task: baseline (λ=0) ·
in-core λ ∈ {1, 4, 16} · **leverage-matched random subspace at λ=16** (the sharper control,
after TENANT showed leverage carries gradient capture) · Haar random subspace at λ=16.

| id | hypothesis | prediction on the ladder | killed by |
|---|---|---|---|
| **H_signal** | the suppressed motion carries learning | task endpoint / steps-to-criterion improve with λ, monotone, beyond BOTH λ=16 control arms | in-core ≤ controls at every λ |
| **H_noise-neutral** (*registered lean*, from DOME) | the motion is inert | all readouts flat in λ within CIs, controls flat too | any significant dose effect |
| **H_guardian** | the motion damages load-bearing machinery, core-specifically | collateral (ppl and/or battery) degrades with λ, monotone, WORSE than both control arms; task may or may not degrade | harm absent, or harm ≈ control arms |
| **H_generic** (FULCRUM outcome) | any subspace granted raw steps behaves the same | in-core ≈ leverage-matched ≈ Haar at λ=16, all ≠ baseline | in-core separates from both controls |

Adjudication is mechanical over three readout axes (task, battery-collateral, wikitext ppl):
signals on the task axis → H_signal branch; on the collateral axes → H_guardian branch; nowhere
→ H_noise-neutral; everywhere-equal-to-controls → H_generic. Mixed outcomes are reported as
mixed (e.g., signal-on-task + harm-on-ppl = a measured trade, not forced into one bucket).
Monotone dose-response is required for any causal claim (#7); a non-monotone significant effect
is reported as anomalous, not promoted.

## 2. Estimands (population · contrast · variable · intercurrent · summary · instrument)

**The dose ladder.** *Population:* 2 anchor-valid tasks (frozen at freeze from the re-run gate;
task 1 = the TENANT/PRAGNANZ continuity task for P-anchor reuse), full-FT under the frozen
SAV-class recipe, 6 arms × 3 seeds per task (36 runs), matched step budget. *Contrast:* per-arm
endpoint task score and steps-to-criterion vs baseline and vs the λ=16 control arms.
*Variable:* task S; collateral battery (the LACUNA set); wikitext ppl (digit-anchored loads).
*Intercurrent:* a diverged run → one retry at halved η_c, then that cell VOID **and excluded
from its arm's summary with disclosure** (TENANT TN-E12: a diverged control read as a result
was a FATAL — never again); criterion never reached → censored, reported. *Summary:* per-task
dose-response curves with seed CIs; the §1 mechanical adjudication. *Instrument:* NEW optimizer
hook (`referee_hook.py`): u_total = u_AdamW + P_core(−η_c·λ·g_t − u_AdamW) — i.e. the in-core
component of the update is replaced, not added; η_c calibrated ONCE at freeze so the realized
in-core per-step RMS displacement at λ=1 equals the median out-of-core AdamW displacement
(computed from banked PRAGNANZ logs; calibration constant frozen with its provenance). Raw-step
convention (momentum, decay handling) copied verbatim from TENANT's X-replay config (REUSED) —
no new degrees of freedom. Weight decay untouched (uniform, noted).

**The realized-motion audit (the A-TENANT-1 clause, mandatory).** Every run logs realized
in-subspace and out-of-subspace displacement per checkpoint (`@no_grad`). An arm whose realized
in-core displacement is not monotone in λ, or whose control-subspace displacement drifts from
its in-core counterpart's magnitude, is VOID — the dose was not delivered; no verdict may be
read from an undelivered dose.

**Rider R1 (the TENANT VOID, redone):** the necessity leg — an Adam variant whose second-moment
accumulator is frozen only in-core (v_t held at its 100-step value there, standard elsewhere),
2 seeds, task 1. Properly gated this time: divergence → halved-η retry → VOID with disclosure.
Census unless clean, in which case it joins F-mech (m adjusted, disclosed).

**Rider R2 (census, free):** reconciliation notes — if H_noise-neutral or H_guardian lands, the
map's "universal avoidance" narrative gets its mechanical rewrite drafted (avoidance =
Adam-family mechanics; the inheritance question re-read accordingly); text-only, no compute.

## 3. Design — MDE, ordering

**Program MDE (~15 GPU-h): the top-dose screen.** Task 1, {baseline, in-core λ=16,
leverage-matched λ=16}, 3 seeds, all three readout axes. Registered branches: any in-core
separation from BOTH arms → the full ladder runs (dose-response + task 2 + Haar arm); nothing
at λ=16 on any axis → **H_noise-neutral at this scope, lower doses cancelled** (pre-registered
— if the maximum dose moves nothing, smaller doses cannot), program completes early and cheap;
in-core ≈ controls ≠ baseline → H_generic branch (full ladder on the control arm too, to
characterize the generic effect honestly). Order: offline gate (incl. the units-error replay) →
consume-at-freeze + N2-power floors → MDE → branch → riders → aggregate → critic → registries.

## 4. Data & units

Frozen manifests + anchor gate re-run; banked logs for calibration; no new external data; every
hook seed and calibration constant logged and hashed. Units: the 2 tasks × 6 arms × 3 seeds
grid, enumerated at freeze with per-cell status.

## 5. Controls (each with FAILURE signature)

| control | gates | FAILURE looks like |
|---|---|---|
| P1 hook algebra: on synthetic updates, the in-core replacement is exact, out-of-core untouched, λ=0 ≡ bit-identical AdamW | the instrument | any leakage → halt-fix |
| P2 continuity anchor: baseline arm reproduces banked recipe cells digit-level | harness | drift → halt-fix |
| P3 calibration audit: realized λ=1 in-core displacement matches the frozen target within tolerance on a smoke run | the dose's meaning | mismatch → recalibrate BEFORE freeze completes, never after |
| P4 realized-motion audit per run (mandatory, §2) | every arm | undelivered dose → cell VOID |
| P5 divergence protocol: retry-once-then-VOID-with-disclosure | every arm | a diverged cell appearing in any summary → forbidden (the TN-E12 replay) |
| P6 N2-power floors, unit-checked (offline gate replays TENANT's units error) | primaries | under-powered primary freezing → forbidden |
| N1 band-range check on every null (standing) | all | zero-width band → its test VOID |
| seeds 3 on all primary contrasts; ppl anchors digit-exact per load | all | flips → unstable, no verdict |

## 6. Frozen rules

The §1 adjudication is mechanical over the three axes; mixed outcomes reported mixed; monotone
dose-response required for causal language; the MDE's cancellation branch is mechanical; no
post-unblind rule swaps — superseded text labeled in place.

## 7. SAP

Family **F-referee** {in-core λ16 vs leverage-matched (task axis), same (ppl axis), same
(battery axis), in-core dose-trend, task-2 replication of the winning axis} m=5, BH q=0.05,
VOID-adjusted with disclosure; R1 joins only if clean (m→6, disclosed). Everything else census.
Seed-level CIs; item-paired where item-resolved.

## 8. Threats

| threat | bound |
|---|---|
| η_c calibration smuggles the conclusion (too-hot doses hurt anything) | calibration matched to Adam's own out-of-core motion scale; dose-response + control arms separate "raw steps hurt" from "core-motion hurts" |
| SGD-component convention (momentum/decay) drives effects | convention copied verbatim from the banked X-replay config; no new freedom; disclosed |
| generic raw-step effects misread as core effects | both control arms at top dose; H_generic is a first-class verdict |
| the effect is real but below our power | N2 floors printed in the decision statistic's units; the TENANT-derived seed spreads size the grid; underpowered → redesign before freeze, not after |
| collateral readout misses slow damage | both ppl AND battery, at endpoint AND mid-run checkpoint |
| divergence asymmetry biases arms | P5 protocol symmetric across arms; VOID cells enumerated per arm |
| the lean (noise) becomes a favorite | it is registered AS a lean, the grid carries all four verdicts, and H_signal/H_guardian have equal mechanical standing |

## 9. Runbook (autonomous; strict order)

1. Worktree + sync + sha-compare freeze + coverage + claimed-by + N2 floors (unit-checked).
2. Offline gate: hook algebra on synthetics, calibration arithmetic, the TENANT units-error
   replay, divergence-protocol logic — each a known event. 3. P1–P3 smokes. 4. **MDE** (journal
   the lean + branch rules before unblinding). 5. Branch per §3. 6. R1 rider (gated), R2 census.
7. Aggregate → MAP cells (verdict + pointer) → figures (dose curves per axis per arm, controls
   shaded, floors annotated). 8. **Critic pass** (different model; S3 verified first) →
   fold/rebut → regenerate → registries + verdict memory + defect ledger. Pivots: VOIDs
   terminal and clean; pool dry → house ladder; never idle.

## 10. Prediction grid (filled at unblind, whatever lands)

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | MDE: in-core λ16 vs both controls, three axes | signal / noise-neutral / guardian / generic | | |
| 2 | dose-response (if run) | monotone / flat / anomalous | | |
| 3 | task-2 replication (if run) | replicates / does not | | |
| 4 | R1 necessity leg | clean verdict / VOID again | | |
| 5 | realized-motion audits | all delivered / VOID cells enumerated | | |
| 6 | power floors + gates fired | enumerated | | |
| 7 | defect ledger count + classes | reported | | |

## 11. Reuse ledger (verify at freeze on `science/referee`)

REUSED: TENANT X-replay optimizer configs + instrumented-run rider · PRAGNANZ logs + core bases ·
SAV recipe + anchor machinery · battery/shell/manifests + ppl anchors · matched-random +
leverage-matched samplers (TENANT P1-validated). NEW (weight-free-testable): `referee_hook.py`
(update-replacement optimizer wrapper) · frozen-v accumulator variant (R1) · calibration script.
Verified-absent claims re-checked at freeze.

## 12. Budget + cut order

MDE ≈ 15 · full ladder ≈ 45 (remaining arms × seeds × task 1 + task 2 winning-axis replication)
· R1 ≈ 8 · evals ≈ 10 · **cap 100 GPU-h.** Cut order: R1 → Haar arm (leverage-matched is the
load-bearing control and is never cut) → task-2 breadth. The MDE, the leverage-matched arm, the
realized-motion audit, and the N2/units clause are never cut.

## 13. Self-audit vs the 13 principles

1 four verdicts with opposite predictions; the lean is registered as a lean · 2 branch rules
and adjudication frozen before the MDE unblinds · 3 leverage-matched + Haar dose arms are the
achievable nulls; every band range-checked; floors unit-checked · 4 six-attribute estimand; the
hook's algebra and calibration frozen with provenance · 5 discovery/confirmation splits where
item-resolved; sealed journal predictions · 6 hashed artifacts; MAP pointers; consume-at-freeze
recomputes · 7 the ladder is an intervention with mandatory dose-response and realized-dose
audits · 8 §8 led by the calibration threat · 9 different-model critic, access pre-verified ·
10 mixed outcomes reported mixed; early H_noise-neutral close is a success · 11 the MDE is one
three-arm screen at top dose; everything else only follows separation · 12 P1–P3 smokes +
known-event replays incl. TENANT's two FATALs · 13 ledger explicit; one NEW module doing one
thing; standing governance named.
