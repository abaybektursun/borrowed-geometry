# REFEREE — result (POST-CRITIC)

Status: POST-CRITIC. A different-model adversarial audit returned 15 findings + 4 notes
(2 FATAL); all are folded, the frozen §3 ladder branch was executed on corrected numbers
(24 additional runs incl. the protocol-mandated P5 retry chain), and the pre-critic verdict is **retracted in full**. Superseded text is
labeled in place. Prereg: `2026-08-06_referee_program_spec.md` (sha 7c43fb50, tag
`referee-freeze-2026-08-06`); journal `2026-08-06_referee_journal.md`; formal numbers
`results/referee_aggregate4/out/metrics.json` (v1/v2 pre-critic snapshots; v3 pre-retry); figures
`results/referee_figures3/out/` (f1–f8; f8 is the adjudicating panel).

## Question

Adam mechanically suppresses the inherited core's motion (TENANT). Should it? Is the
suppressed motion signal, noise (the registered lean), or hazard?

## Setup (one paragraph)

Motion-dose ladder on the TENANT full-FT replay recipe (P2: baseline s0 reproduces the banked
`tenant_x4/adamw_s0` last-5 losses **bit-identically**, distinct job): standard AdamW, with
the in-core update component replaced by a calibrated raw-gradient step at dose λ
(u_total = u_AdamW + P_sub(−η_c·λ·g − u_AdamW)). Grid: textvqa × {baseline, in-core λ∈{1,4,16},
leverage-matched λ16 (+ halved-η retries), Haar λ16} × 3 seeds, plus a vqav2 replication
triplet and the R1 frozen-v rider — 30 runs. Three readout axes (task fc, battery fc,
wikitext ppl) at mid-run and endpoint; delivered-dose (P4) and divergence (P5) audits read
before any endpoint.

## Results

**Result 1 (the dose ladder is real and delivers).** Horizon-matched delivered-dose ratios
(realized in-subspace motion ÷ λ × the seed-matched baseline's own out-of-core motion, both
at the audit's own checkpoint): in-core 1.07–1.12 (λ=1), 0.995–1.003 (λ=4), 1.25–1.48 (λ=16)
— i.e. **realized motion of ≈1.1×, 4.0×, 22× Adam's own out-of-core per-step displacement**.
The ladder spans a genuine 20× range of realized in-core motion. *Superseded pre-critic
reading (labeled): "the dose was never delivered; MDE VOID-instrument" — that verdict was an
artifact of dividing T=500 cumulative motion by a T=25-derived target (critic F1; RF-E2).*

**Result 2 (the registered lean is refuted; the effect is a measured trade).** The suppressed
motion is **not inert**. On the task axis the low-dose rungs are positive — mean Δ vs
seed-matched baseline **+0.023 (λ=1)** and **+0.021 (λ=4)**, with 3 of 6 seed-cells' CIs
excluding zero (best: +0.048 [+0.022, +0.075]) — while λ=16 is uniformly negative
(−0.058 to −0.100, 3/3 CIs excluding zero). On the collateral axis ppl rises monotonically
with dose: 25.2–25.6 (baseline) → 29–33 (λ=1) → 39–69 (λ=4) → 1256–3103 (λ=16).
**H_noise-neutral is refuted.** Per §1's mixed clause this is reported as a **measured
trade**, not promoted to H_signal: the registered H_signal requires improvement *monotone in
λ and beyond both λ=16 controls*, and the improvement instead peaks at low dose and reverses
(an inverted-U on the task axis against a monotone collateral cost). The gains are also
below the registered +0.05 effect the grid was powered for.

**Result 3 (H_guardian refuted; collateral damage follows a power law in REALIZED MOTION).**
The 15-cell motion-vs-damage census (`aggregate4.motion_damage_census`, post-hoc and labeled)
orders every live cell by realized in-subspace motion:

| motion units | arm (task) | ppl / baseline ppl |
|---|---|---|
| 1.07–1.12 | in-core λ1 (textvqa) | 1.2–1.3× |
| 3.98–4.01 | in-core λ4 (textvqa) | 1.5–2.7× |
| 8.47 | in-core retry (vqav2) | 7.1× |
| 9.90–11.94 | leverage retry (textvqa) | 8.2×, 12.7×, 14.5× |
| 10.20 | leverage retry (vqav2) | 43.0× |
| 19.9–23.7 | in-core λ16 (textvqa) | 49×, 66×, 123× |
| 24.6 | in-core λ16 (vqav2) | 135× |

The nine in-core textvqa cells fit a log-log power law of exponent **1.418**
(`figures/referee/f8`), spanning a ~100× range of damage over a ~20× range of motion. The
four leverage cells **bracket that curve** rather than departing from it in a consistent
direction: on textvqa they sit at **0.50×, 0.59×, 0.76×** of the core-fitted prediction
(i.e. slightly *less* damaging than the core at matched motion), and the single vqav2 cell
sits at **2.50×** above it. **Collateral damage is governed to first order by how much the
weights move — subspace identity is a second-order effect of magnitude ≤2.5× with no
consistent sign across the two tasks.** H_guardian's registered prediction (collateral
degradation *worse than both controls, core-specifically*) is refuted: the core is never
consistently the worse address. *Superseded pre-critic reading (labeled): "in-core forcing is
the least damaging place to put raw motion" — that comparison was made at unmatched delivered
dose. Also corrected in this document before publication: an earlier draft of this paragraph
quoted an exponent of ≈2.0 and a 14.6-vs-14.5 agreement, both hand-derived from two endpoints
rather than from the least-squares fit; the artifact values are the ones above.*

**Result 4 (the instrument finding: raw-gradient dosing is not dose-matched across
subspaces).** At *identical nominal λ=16* the delivered motion differs ~5× by subspace:
in-core 1.25–1.48, Haar 0.28–0.31 (VOID — undelivered, and honestly so: the Haar subspace's
gradient is small, so a raw-gradient step moves it little). Any FULCRUM-style
"matched-random control" for a gradient-scaled intervention must be matched on **realized**
motion, not nominal dose — the nominal-matched control is systematically under-dosed. This
also means the frozen §1 comparison (in-core λ16 vs controls at λ16) is confounded, and the
matched-realized-motion comparison the question actually needs is **not available in this
grid** (named gap, priced for the successor).

**Result 5 (stability, corrected).** Under P5 (final loss > 3× seed-matched baseline), all
in-core rungs converge (ratios 0.96–2.42); the leverage arm diverges at full η (3/3) and
converges on the protocol-mandated halved-η retry (3/3) — the retries the pre-critic pass
never ran (critic F3). *Superseded: "in-core absorbs forcing stably, leverage diverges" as a
subspace-stability claim — the leverage arm's divergence is a step-size effect that halving η
removes, and the in-core arm's "stability" coexists with a destroyed LM (ppl 1256–3103 at
λ=16).*

**Result 6 (R1: the suppression is established early, not continuously maintained).** The
gated in-core-frozen-v arm converged at both seeds and released **×1.45/×1.50 of
post-snapshot in-core motion** (the cumulative ×1.14/×1.15 in the pre-critic draft included
the 100 identical pre-snapshot steps — critic F10), against SGD's ×16–80. Task and ppl
endpoints are within noise of baseline (Δtask −0.0025/−0.0025 vs a paired CI half-width
≈0.037; ppl 25.18 vs 25.19, 25.61 vs 25.54). Continued second-moment tracking contributes
almost nothing; the suppression is set early. Disclosed: the bias-correction divisor uses the
live step count, making frozen-v progressively *more* permissive over the run — conservative
for this conclusion.

## Prediction grid (spec §10, POST-CRITIC; pre-critic cells struck)

| # | quantity | observed | verdict |
|---|---|---|---|
| 1 | MDE three axes | ladder delivered (1.1/4.0/22 motion-units); task +0.023/+0.021/−0.073; ppl 31/50/2014 | **effects on both axes → ladder ran** ~~VOID-instrument~~ |
| 2 | dose-response | task inverted-U (peak at λ≈1–4), collateral monotone increasing | **task non-monotone (anomalous per §1, not promoted); collateral monotone** |
| 3 | task-2 replication | vqav2 λ16: task −0.030 [−0.055, −0.005], ppl 3845 (base 28.5); retries all converged — in-core 8.5 units → ppl 209, task −0.005 (ns); leverage 10.2 units → ppl 1225, task −0.003 (ns) | **high-dose damage replicates; the motion-damage ordering replicates; low-dose rungs not run on task 2** |
| 4 | R1 necessity leg | ×1.45/×1.50 post-snapshot release; endpoints within noise | **suppression established early; continued v-tracking non-necessary** |
| 5 | realized-motion audits | horizon-matched; in-core 1.00–1.48 delivered at every rung, leverage retries 0.62–0.75, Haar 0.28–0.31 VOID, P5-failed cells N/A | **delivered on the in-core ladder; Haar under-dosed by construction** |
| 6 | power floors + gates | N2 unit-checked; P1 exact; P2 bit-identical; P3 fired→verified 1.029; P4 recomputed (RF-E2); P5 chain completed incl. retries | enumerated |
| 7 | defect ledger | RF-E1..E8 (below) | reported |

## Defect ledger

| id | defect | caught by | fix |
|---|---|---|---|
| RF-E1 | aggregate emitted a §3 branch despite 100% VOID coverage | self, pre-critic | VOID gate added |
| RF-E2 | **FATAL** — P4 divided T=500 cumulative motion by a T=25-derived target (cumulative/T is not horizon-invariant); produced a spurious VOID-instrument verdict | **critic F1** | horizon-matched P4 (seed-matched baseline, same checkpoint); ladder re-run |
| RF-E3 | P5 halved-η retries never executed; first-offence verdicts reported as divergence | **critic F3** | retry chain run (3 leverage + 3 task-2 cells) |
| RF-E4 | DOSE_BAND [0.5,2.0] and the P2 ±5% band authored post-data | **critic F4** | labeled post-unblind; P4 reported under both bands |
| RF-E5 | adjudicator was direction-blind (would have called damage "H_signal-flavored") | **critic F7** | sign conditions added before any ladder unblind |
| RF-E6 | offline-gate G2 was self-certifying (fixture built under the same accumulation convention it validates) | **critic F9** | named; a sqrt-accumulation plant + horizon-equality assert are the successor gates |
| RF-E7 | **FATAL** — "delivery collapses / cancellation grows with step size" was a T=30-vs-T=500 comparison; delivery is super-linear (35–50× at 16× nominal) | **critic F2** | retracted; replaced by the measured saturation law (in-subspace motion ∝ T^0.10) |
| RF-E8 | endpoints declared "unreadable" while banked and large | **critic F5** | all endpoints reported |
Also folded: compute restated from artifacts (F12), OR-void disclosure (F13), R1 null range
printed (F14), P2 trace comparison (F15), the no-lr-schedule replacement disclosed (N16).

## What we don't know

- **The referee's verdict at matched realized motion.** The comparison the question needs —
  in-core vs control subspace at *equal delivered motion* — is not in this grid (Result 4).
  The successor is a realized-motion-controlled dose design (feedback dosing), which this
  program's audits now make straightforward.
- Whether the low-dose task gain (+0.02) survives a powered test: it sits below the +0.05
  effect the N2 floors sized, so the grid can see it only as 3-of-6 CI-positive cells.
- Why the collateral cost is so steep relative to the task gain — the measured ppl ∝ motion^1.42
  law (exponent 1.42) says "any extra motion costs general function, super-linearly", which the low-dose rungs
  exploit (1.2× ppl cost buys +0.02 task) and the high-dose rungs destroy.
- Whether the subspace's second-order effect has a real sign: leverage sits *below* the
  core-fitted curve on textvqa (0.50–0.76×, 3 cells) and *above* it on vqav2 (2.50×, 1 cell).
  Two more vqav2 leverage seeds would decide whether that is task-dependence or noise.

## Compute

≈ 22.6 GPU-h artifact-summed (`elapsed_s` over all 30 runs + smokes + R1); CPU aggregates and
figures excluded. Under the 100 GPU-h cap.

## Artifact registry

`results/referee_{smoke_*,mde_s0..2,ladder_{L1..L4,T2a..T2c,T2r},r1,aggregate,aggregate2,
aggregate3,figures,figures2}/…`; freeze tag `referee-freeze-2026-08-06`; η_c provenance chain
in the journal; per-cell motion audits inside every metrics.json.
