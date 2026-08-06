# REFEREE — result (PRE-CRITIC DRAFT)

Status: draft awaiting the different-model critic. Prereg:
`2026-08-06_referee_program_spec.md` (frozen sha 7c43fb50, tag `referee-freeze-2026-08-06`);
journal `2026-08-06_referee_journal.md`; formal numbers
`results/referee_aggregate2/out/metrics.json` (v1 is the pre-RF-E1 snapshot); figures
`results/referee_figures/out/` (f1–f4).

## Question

Adam mechanically suppresses the inherited core's motion (TENANT). Should it? Is the
suppressed motion signal (take it), noise (inert — the registered lean), or hazard (the
freeze protects)?

## Setup (one paragraph)

A motion-dose ladder on the TENANT full-FT replay recipe (P2: baseline s0 reproduces the
banked `tenant_x4/adamw_s0` final loss to every digit): standard AdamW everywhere, with the
in-core update component replaced by a calibrated raw-gradient step at dose λ
(u_total = u_AdamW + P_core(−η_c·λ·g − u_AdamW); λ=0 is the unhooked baseline). η_c was
calibrated in two stages — banked-log arithmetic, then a P3 realized-motion audit that
caught the arithmetic 3.4× hot-side-off and recalibrated pre-freeze to a verified 1.03×
delivery at λ=1. MDE: textvqa × {baseline, in-core λ16, leverage-matched λ16} × 3 seeds,
three readout axes (task fc, battery fc, wikitext ppl), P4 delivered-dose and P5 divergence
audits read BEFORE any endpoint.

## Results

**Result 1 (the MDE is VOID-instrument — terminal per §9).** All six dose cells failed the
frozen audits, read before any endpoint: delivered-dose ratios at nominal λ=16 were
0.194–0.227 (in-core) and 0.295–0.597 (leverage) against the [0.5, 2.0] band, and all three
leverage cells diverged (P5) while all three in-core cells trained stably. No §1 verdict is
readable; the §3 branches did not fire. The three-way question (signal/noise/guardian) is
**unanswered at this scope** — and the reason it is unanswered is itself the finding.

**Result 2 (the dose ladder cannot deliver high doses — the deadlock resists forcing).**
Delivery collapses from 1.03× at λ=1 (the verified calibration) to 0.19–0.23× at λ=16:
sixteen-fold larger raw steps in the in-core gradient field produce only ~3.6× more realized
motion — step-to-step cancellation grows with step size. The suppressed direction is not
merely unvisited; **calibrated forcing into it self-cancels superlinearly**. Any successor
dose design needs per-λ delivered-dose calibration or realized-motion feedback control.

**Result 3 (stability asymmetry at equal nominal dose — census, no §1 verdict).** The same
nominal forcing that the in-core subspace absorbs stably (3/3 seeds) diverges training in
the leverage-matched subspace (3/3 seeds). Whatever the in-core motion would do to the
model, the *optimization process* tolerates raw in-core steps and does not tolerate
raw leverage-subspace steps — an asymmetry running OPPOSITE to "the core is the fragile
direction," banked census-grade for the successor.

**Result 4 (R1: continued second-moment tracking is not the suppressor — it is the
established state).** The gated in-core-frozen-v arm (v held at its step-100 value in-core,
standard elsewhere) converged cleanly at both seeds (P5 ok; final losses match baseline to
~3 digits) yet released only ×1.14/×1.15 additional in-core motion — nowhere near SGD's
×16–80 — with task and ppl endpoints indistinguishable from baseline. Scope: a step-100
snapshot is already post-inflation; the probe shows the suppression is **established early
and static thereafter** (continued v-adaptation contributes ~nothing). Early-freeze
necessity remains open. The tiny released dose changing nothing is a weak
consistent-with-noise-neutral census note, not a verdict.

## Prediction grid (spec §10, filled 1:1)

| # | quantity | observed | verdict |
|---|---|---|---|
| 1 | MDE three axes | 6/6 dose cells VOID (P4 0.19–0.60; P5 3/3 leverage diverged) | **VOID-instrument (terminal per §9)** |
| 2 | dose-response | not run (branches did not fire) | not adjudicated |
| 3 | task-2 replication | not run | not adjudicated |
| 4 | R1 necessity leg | clean, gated: motion ×1.14, endpoints unchanged | **suppression established-early/static; continued v-tracking non-necessary** (scoped) |
| 5 | realized-motion audits | ALL audited; 6 VOID cells enumerated per arm/seed | delivered only at λ=1 |
| 6 | power floors + gates | N2 unit-checked pass; P1 exact; P2 digit-exact; P3 fired then verified 1.029; P4/P5 fired as designed; N1 respected | enumerated |
| 7 | defect ledger | RF-E1 (below) | reported |

## Defect ledger

| id | defect | caught by | fix |
|---|---|---|---|
| RF-E1 | the aggregate computed a §3 branch despite 100% VOID dose coverage (the adjudication lacked the VOID gate) | reading the unblind against the frozen §2 clause | VOID-gate added; aggregate2 banks the corrected verdict; the v1 branch line superseded, labeled |

Pre-freeze corrections (not defects — the gates working): P3 caught the calibration
arithmetic 3.4× off and recalibrated BEFORE freeze (η_c v1 → v2, both journaled with
provenance); the offline gate replayed BOTH TENANT FATAL classes (units error; diverged
control) as known events, and P5's live firing on the leverage cells is the TN-E12 replay
doing its job in production.

## What we don't know

- The referee's verdict itself — signal vs noise vs guardian — remains open: the instrument
  cannot yet deliver a high dose. The named successor: per-λ calibration or feedback-
  controlled dosing (deliver a REALIZED multiple, not a nominal one), plus the early-freeze
  (pre-inflation) v variant for necessity.
- Why leverage-subspace forcing destabilizes optimization while in-core forcing does not —
  the sharpest new census fact; possibly the leverage rows' gradient capture (TENANT)
  couples them to the loss surface's stiff directions.
- Whether ~3.6× realized in-core motion (what λ16 actually delivered) already carries any
  effect — unreadable here because the delivered dose fell outside the frozen band; a
  successor with delivered-dose arms could read it.

## Compute

≈ 6.2 GPU-h summed from banked `elapsed_s` (smokes 3×~0.35; MDE 9 cells ≈ 3.6; R1 2 cells
≈ 0.9; CPU aggregates/figures excluded). Far under the 100 GPU-h cap — the §3 early-close
machinery priced the VOID cheaply.

## Artifact registry

`results/referee_{smoke_base,smoke_incore,smoke_incore2,mde_s0..2,r1,aggregate,aggregate2,
figures}/…`; freeze tag `referee-freeze-2026-08-06`; η_c provenance chain in the journal;
per-cell motion audits inside every metrics.json.
