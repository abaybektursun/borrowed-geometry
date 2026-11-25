# REFEREE — research journal (live)

## 2026-08-06 — setup + governance (pre-freeze)

**FR-1 (branch base):** `science/referee` from `science/tenant` tip `aa43d8f4` (TENANT close;
`main` is an ancestor, verified — the §11 reuse ledger requires TENANT's instruments).
**Spec copies:** director + executor sha256 both `7c43fb50…` — MATCH; re-compare at freeze.

**Priors registered NOW, before any implementation or data (spec §1 verbatim):**
- **Registered lean: H_noise-neutral** (from DOME's harmless-filtering evidence). It is a
  LEAN, not a favorite — H_signal and H_guardian have equal mechanical standing, and the
  grid carries all four verdicts (incl. H_generic, the FULCRUM outcome).
- The MDE's cancellation branch is mechanical: nothing at λ=16 on any axis →
  H_noise-neutral at this scope, lower doses cancelled, early close = full win.

**Design bindings resolved IN WRITING (pre-freeze):**
- **Task 1 = textvqa** (TENANT/PRAGNANZ continuity; P2 anchors on the banked
  `tenant_x4/out/adamw_s0` full-FT run, digit-level). Task 2 frozen from the anchor-gate
  re-verification (TENANT's 4/4 table re-checked, not quoted).
- **Recipe = the TENANT X-replay full-FT config REUSED verbatim**: fp32, LM 2-D weights
  (embed excluded), AdamW lr 2e-5 wd 0, cosine + 3% warmup, batch 4, 500 steps, textvqa
  items pool 4096, data order deterministic per seed. Readouts: endpoint fc (conf items,
  NaN-in-place), battery = the other anchor task's fc items + ppl (digit-anchored loads),
  mid-run checkpoint at step 250 (slow-damage clause, spec §8).
- **The §2 formula is implemented LITERALLY**: u_total = u_AdamW + P_core(−η_c·λ·g_t −
  u_AdamW); the replacement component uses the RAW per-step gradient g_t (no momentum
  buffer — the formula names g_t; "convention copied verbatim" binds decay handling: wd 0
  everywhere, as in the X-replay config; no new degrees of freedom).
- **η_c calibration (frozen with provenance BEFORE the MDE):** from the banked
  `tenant_x4/out/adamw_s0` per-step logs — η_c chosen so RMS(η_c · g_in-core) equals the
  median per-step out-of-core AdamW displacement RMS; the calibration script recomputes
  both from the banked artifact and P3 audits the realized motion on a smoke run.
- **P4 realized-motion audit** in every run: per-checkpoint in-subspace and out-of-subspace
  displacement; non-monotone-in-λ or drifting control-subspace magnitude → cell VOID
  (undelivered dose).
- **P5 divergence protocol** (symmetric, all arms): diverge → ONE retry at halved η_c →
  VOID with disclosure; a diverged cell in any summary is forbidden (TN-E12 replay).

Open pre-freeze: offline gate (hook algebra, calibration arithmetic, THE TENANT UNITS-ERROR
REPLAY, divergence logic) · anchor re-verification · N2 floors (same-units, unit-checked) ·
calibration constant frozen · P1–P3 smokes · coverage enumeration · freeze commit + tag.

## 2026-08-06 — offline gate GREEN; η_c FROZEN; N2 floors (unit-checked) printed

**Offline gate 4/4 first run** (`referee_offline`, laptop mirror): G1 hook algebra exact
(out-of-core untouched < 1e-12; in-core ≡ −η_c λ g_in < 1e-12; planted non-orthonormal hook
FLAGGED) · G2 calibration arithmetic recovers a planted ratio exactly · **G3 = the TENANT
units-error replay: the unit-checked power function REFUSES the S-vs-raw mismatched call and
lands the corrected value in the known 0.20–0.45 band** · G4 divergence protocol reproduces
retry→VOID on the TENANT diverged-arm fixture and 'ok' on the converged one.

**η_c = 0.008641497971432297, FROZEN** — provenance `tenant_x4/out/adamw_s0/metrics.json`:
target per-step out-of-core AdamW displacement 5.179e-3 (median over 18 matrices,
step-25 checkpoint, linear-accumulation convention disclosed) ÷ median in-core gradient norm
0.5993 (9000 samples). λ=1 ⇒ the in-core raw step moves at exactly Adam's own out-of-core
scale; λ=16 ⇒ 16× that. P3 audits realized motion on the smoke; mismatch → recalibrate
BEFORE freeze.

**N2 floors (same-units, computed through the unit-checked function):**
- task/battery axes (item-paired, n=400, achieved-paired SE 0.0101 raw — TENANT's
  conservative end): registered effect **+0.05 raw acc** → power 1.000 (α .05) / 0.996
  (BH m=5); even +0.03 → 0.91/0.74. PASS.
- ppl axis (seed-level, n=3/arm): registered effect **+5.0 ppl** (≈10% of invcore-FUNC's
  +49 full-ablation damage — the guardian-scale unit) → power 0.92 at σ=2, 0.65 at σ=3
  (TENANT's worst arm spread 3.0). PASS above 50% at both.
All primaries legal. λ=0-is-unhooked resolution journaled in the core's docstring and here.

## 2026-08-06 — P3 fired: η_c recalibrated (v2) BEFORE freeze

Smoke (`referee_smoke_incore`, λ=1): training stable (loss 1.36, evals sane, audit banked)
but realized per-step in-sub displacement = 0.00153 vs target 0.00518 — **0.30×**. Cause is
physical, not a bug: raw in-core gradient steps partially CANCEL step-to-step (the
deadlock's own fluctuation signature), so cumulative motion is sub-linear vs the banked-log
arithmetic. Per the frozen P3 clause: recalibrated BEFORE freeze —
**η_c v2 = 0.029192947184804106** (v1 × measured factor 3.3782; provenance = the v1
derivation ∘ the smoke's realized-motion audit). Verification smoke (incore2) queued: PASS
= realized/target ∈ [0.7, 1.4]; outside → iterate before freeze (never after).

## 2026-08-06 — FREEZE

All gates green: offline 4/4 (both TENANT-FATAL replays) · P1 algebra exact + live smokes
stable (baseline loss 1.30, incore λ=1 loss 1.45) · **P3 VERIFIED: realized/target = 1.029
with η_c v2** (band [0.7, 1.4], frozen before the verify smoke) · anchor table RE-VERIFIED
from banked per-item arrays (4/4 PASS recomputed: textvqa +0.3075, vqav2 +0.0675, cococap
+0.1266, refcoco +0.4775 — matches TENANT's gate) · N2 same-units floors legal · spec sha
re-match `7c43fb50` ×2.

**Coverage enumeration (frozen manifest):**
- **MDE** (top-dose screen): task 1 = textvqa (battery = cococap) × {baseline λ0,
  incore λ16, leverage λ16} × seeds {0, 1, 2} — 9 runs, 3 per-seed pipelines. P2 formal:
  baseline s0's loss trace vs banked `tenant_x4/out/adamw_s0` at matched steps.
- Branches (§3, mechanical): separation from BOTH arms → full ladder (λ∈{1,4} incore,
  Haar λ16, 3 seeds + task-2 winning-axis replication on vqav2) · nothing at λ=16 anywhere →
  H_noise-neutral at scope, lower doses CANCELLED, early close · in-core ≈ controls ≠
  baseline → H_generic branch (ladder on the control arm).
- R1 rider (gated): in-core-only frozen-v Adam, 2 seeds, task 1, P5 protocol.
- Aggregate → figures (dose curves per axis, controls shaded, floors annotated) → critic →
  registries + memory. Cut order per §12.
**MDE unblind rules (pre-registered here):** per-axis item-paired (task, battery) and
seed-level (ppl) contrasts of incore-λ16 vs EACH of {baseline, leverage-λ16}; separation =
CI excluding 0 in the worst pairing across seeds; the §1 adjudication applied mechanically;
P4 motion audits checked BEFORE any endpoint is read (undelivered dose → cell VOID);
P5 divergence verdicts computed from banked final losses vs the seed-matched baseline.

## 2026-08-06 — MDE UNBLIND: VOID-INSTRUMENT (terminal per §9); RF-E1 folded

**P2 continuity: PERFECT** — baseline s0 final loss ≡ the banked `tenant_x4/adamw_s0` value
to every digit (rel_diff 0.0; the harness is the TENANT harness exactly).

**The MDE is VOID-instrument — 6/6 dose cells VOID under the frozen audits, read BEFORE any
endpoint:** P4 delivered-dose ratios at nominal λ=16: incore 0.227/0.194/0.224, leverage
0.295–0.597 (band [0.5, 2.0]); P5: all three leverage cells DIVERGED (final loss > 3×
baseline) while all three incore cells trained stably. Per the frozen §2 clause ("no verdict
may be read from an undelivered dose") and §9 ("instrument VOIDs terminal and clean"), the
§3 branches may not fire. The frozen P3 clause forbids post-freeze recalibration — the
program does not iterate η_c after freeze; the VOID is the outcome.

**RF-E1 (defect, folded):** the aggregate computed a §3 branch ("H_noise-neutral") despite
100% VOID coverage — the adjudication lacked the VOID gate. Fixed (branch now
VOID-instrument when all dose cells are void); aggregate v2 rerun banks the corrected
verdict; the v1 branch line is SUPERSEDED, labeled here.

**Census observations banked with the VOID (no §1 verdicts read):**
- The dose-delivery physics is itself a finding: realized in-core motion is strongly
  SUB-LINEAR in λ (1.03× delivery at λ=1 → 0.21× at λ=16 ≈ 3.6× Adam-scale realized at 16×
  nominal): large raw steps in the fluctuating in-core gradient field cancel harder — the
  deadlock resists calibrated forcing too.
- A stability asymmetry at equal nominal dose: leverage-subspace forcing DIVERGES training
  (3/3), in-core forcing does not (3/3 stable) — the P5 channel separates the subspaces
  even though the endpoint channel is not readable. Census-grade, successor-relevant.

## 2026-08-06 — CRITIC FOLD (15 findings + 4 notes; 2 FATAL — the VOID was an ARTIFACT)

**F1 FATAL (folded → RF-E2, the units-class recurrence):** P4 divided T=500 cumulative
motion by a T=25-derived per-step target — cumulative/T is not horizon-invariant (the
target itself decays 6.5× across the run). Horizon-matched (T=500 target from the banked
tenant run OR the referee's own seed-matched baselines — they agree to 3 digits), the
in-core delivered-dose ratios are **1.483/1.266/1.463 — IN BAND. The in-core dose WAS
delivered; the VOID-instrument verdict is retracted.** Aggregate v3 recomputes P4
horizon-matched. The offline gate's G2 was self-certifying (fixture built under the same
convention — RF-E6); a sqrt-accumulation plant is the named successor gate.
**F2 FATAL (folded → RF-E7):** Result 2 inverted — comparing λ=1@T=30 to λ=16@T=500 made
super-linear delivery (35–50× realized at 16× nominal, T=25-matched) look sub-linear.
The true banked phenomenon: **in-core cumulative displacement saturates in ~25–50 steps at
every dose** (∝T^0.10). Result 2 retracted as written; the saturation claim replaces it.
**F3 MAJOR (folded → RF-E3):** the P5 halved-η retries were never run — "diverged 3/3" was
a first-offence verdict, not the protocol's output. **The three retries dispatch now.**
**F4 MAJOR (folded → RF-E4):** DOSE_BAND [0.5, 2.0] and the P2 ±5% band were authored
post-data (commit 3fd3b425, 12:06, after s0/s1 banked). Labeled post-unblind-authored in
place; P4 reported under BOTH bands (the only frozen numeric band is P3's [0.7, 1.4], under
which incore_s0's 1.483/1.463 pass and s0's horizon-matched 1.716 comparator exceeds —
disclosed, both shown).
**F5 MAJOR (folded → RF-E8):** the endpoints were banked and declared "unreadable":
in-core λ16 ppl +1230..+3078 (25–63× the +49 guardian unit), task −6..−10 pts, battery
−11..−17 — and in-core is FAR less damaged than leverage on every axis. **Under the frozen
§3 text ("any in-core separation from BOTH arms → the full ladder runs") the branch FIRES:
the full ladder + task-2 replication dispatch now.** The delivered magnitude (~20–27×
Adam's out-of-core step) is outside the designed regime — a scope caveat on any reading.
**F6/F7 (folded → RF-E5):** the adjudicator was direction-blind (would have called
damage "H_signal-flavored"); sign conditions added before any ladder unblind. Result 3
restated as a training-loss-gate statement with collateral attached.
**F8 (folded):** P4 = N/A for P5-failed cells (post-divergence weights).
**F10/F11 (folded):** R1 increment ×1.45/×1.50 (not ×1.14 cumulative); the live
bias-correction divisor makes frozen-v progressively permissive (conservative direction,
disclosed). **F12:** compute restated 3.97 GPU-h artifact-summed. **F13/F14/F15:** OR-void
disclosure; R1 null range printed (CI half-width ≈0.037 vs registered +0.05); P2 genuine
(bit-identical last-5 losses, distinct jobs) but narrower than promised — trace comparison
in aggregate v3. **N16:** the replacement carries no lr schedule (formula-literal,
disclosed, §8-relevant). **N17:** partial-VOID NaN path noted. **N18:** all four figures
regenerate post-fold. Ledger now RF-E1..E8.

## 2026-08-06 — CLOSEOUT

Full grid executed post-critic: MDE (9) + ladder L1/L2/L3/L4 (12) + task-2 T2a/b/c (9) +
the protocol-mandated retry chain T2r (3) + R1 (2) + 3 smokes = **38 runs**, ≈22.6 GPU-h of
the 100 cap. Aggregates v1→v4 (v1/v2 pre-critic snapshots retained), figures f1–f8
(f8 = the adjudicating motion-damage panel), result doc POST-CRITIC, registries (both) and
memory written.

**Self-caught before publication (RF-E9):** the first post-critic draft of Result 3 quoted a
power-law exponent of "≈2.0" and a "predicted 14.6× vs measured 14.5×" agreement — both
hand-derived from two endpoints. The least-squares fit over all nine in-core textvqa cells is
**1.418**, and the leverage cells sit at 0.50/0.59/0.76× (textvqa) and 2.50× (vqav2) of that
curve. Corrected in the result doc, both registries, and memory; the superseded numbers are
labeled in place. The finding is unchanged in direction (H_guardian refuted; motion dominates,
subspace second-order) but its magnitude claim is now the artifact's.

Final ledger: RF-E1 (VOID gate missing) · RF-E2 (FATAL, horizon-mismatched P4) · RF-E3 (retry
leg unexecuted) · RF-E4 (post-data band) · RF-E5 (direction-blind adjudicator) · RF-E6
(self-certifying gate fixture) · RF-E7 (FATAL, inverted delivery claim) · RF-E8 (endpoints
declared unreadable) · RF-E9 (hand-derived exponent, self-caught).
