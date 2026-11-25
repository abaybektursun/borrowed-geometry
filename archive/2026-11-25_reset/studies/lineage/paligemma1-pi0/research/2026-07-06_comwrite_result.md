# COMWRITE — what the common write carries (result)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Status: CLOSED 2026-07-06.** Spec: `2026-07-05_comwrite_spec.md`. Freeze tags: `comwrite-a-freeze-2026-07-05`,
`comwrite-a-freeze2-2026-07-06` (disclosed perf-only restart), `comwrite-b-freeze-2026-07-06`,
`comwrite-c-freeze-2026-07-06`. Journal: `2026-07-05_comwrite_journal.md`. Every number below
is recomputed from the named S3 artifact, never from prose.

## Question

Every PaliGemma-1 fine-tune writes into a shared ΔW subspace (GAUGE, out-of-sample). What
does that common write **carry** — damage, skill, format, nothing — and is it the base
model's preferred channel for new learning?

## Setup (one paragraph)

U_wr(L,t;k) = top-k eigenvectors of the per-FT-unit-Frobenius consensus Gram of
ΔW = W_ft − W_PG1 on the residual-facing d=2048 side (input side q/k/v/gate/up; output side
o/down), over the 24 public `google/paligemma-3b-ft-*-224` fine-tunes (SHAs pinned to the
GAUGE artifact). Leave-one-out discipline: no statistic interpreting donor i uses a basis
its ΔW entered. Arm A (CPU): structure/origin/hop anatomy vs matched Haar nulls. Arm B
(GPU): the four-cell weight surgery {base, base+P_wr(ΔW), base+(ΔW−P_wr(ΔW)), base+ΔW} on
the 18×7 decoder grid inside the full multimodal model, read on donor score, cross-task
score, cross-task gold-NLL, and blank-image wikitext ppl; fresh sha1-salted item halves;
decisive null = equal-k energy-matched random subspace ×3 draws; sealed-half confirmation
under BH-FDR q=0.10. Arm C (GPU): full-weight relearn probe with per-step gradient
projection {into, off} U_wr(k*) vs into-random. Artifacts:
`results/comwrite_{gate0_*,a_anatomy2,b_disc,b_sealed,b_sealed_cococap,b_verdicts_full,c_cells}`.

## Results (numbered; caveats follow each claim)

**R1 (existence, all 7 types).** The consensus top-k concentration clears its matched Haar
band at ALL 126 (L,t) cells (z from +211 to +1505 at k_ref=16; excluded set empty) —
including v/o/gate/up/down, which invariant_core had never verdicted. Attention types
concentrate hardest (share@16: q .216, k .229, v .230, o .186) and MLP least (gate .155,
up .166, down .130). Caveat: concentration is a weight-space descriptive; function is
adjudicated in R4–R6.

**R2 (the commons is high-dimensional; the star dies).** The frozen k* selector saturates
only at the grid maximum: sealed-half out-of-sample capture in the discovery basis grows
monotonically 0.034 (k=1) → 0.286 (k=128) — 4.6× the k/d chance floor with no plateau ⇒
**k\* = 128**. The rank-1 star hypothesis is dead twice over: (i) capture keeps growing past
every candidate knee; (ii) the GAUGE-R3 tree-likeness does NOT collapse when the commons is
removed — intact-family CCC 0.8946 beats both its nulls (cloud δ_UM .706, perm δ_UM .127)
and LOO-residual-family CCC 0.9017 beats both its own (cloud δ_UM .715, perm δ_UM .169) ⇒ the family's hierarchical geometry lives substantially
OUTSIDE U_wr (logged as a new exploratory object). Caveat: per-cell top-1 mean-direction
cosines are high (.64–.96 by type), so the single strongest direction IS near-common; it is
the tail beyond it that stays fat.

**R3 (origin: geometry-funneled, not geometry-determined — and the funnel predates VL).**
overlap(U_wr(128), residual-side top-128 eigenspace of the base weights) = .15–.21 across
types vs the .0625 floor — above chance, far from identity — and is the same for W_PG1 as
for raw W_gemma-2b (e.g. gate .210 vs .180). The write channel partially follows base
geometry that exists BEFORE any vision-language alignment.

**R4 (identity of the commons — per-donor, sealed, BH q=0.10).** The four-cell surgery at
k*=128 (LOO basis per donor):
- **vqav2 → H_damage_carrier, CONFIRMED sealed** (BH p=.0025). The vqav2 FT damages LM ppl
  (22.43→51.35, capped-log damage .360); base+shared reproduces 69% of that damage (.248)
  while carrying 80% of the donor gain; **base+residual keeps 58% of the task at 9% of the
  damage** (sealed: gains ft .324 / shared .260 / residual .189). Damage and task are
  SEPARABLE where damage exists.
- **cococap → H_shared_skill, CONFIRMED sealed** (cross gains BH p=.0005/.0015).
  base+shared ≈ the FT itself on CIDEr (sealed .731 vs .742 over base .284) and lifts BOTH
  other donors' tasks beyond the energy-matched band.
- **textvqa → H_mixed on sealed** (discovery said shared-skill; one of two cross gains
  missed its sealed band; the frozen no-rule-swap clause reports the sealed pattern).
- **No family label** — the sealed per-donor labels split 1-1-1 and the frozen ≥2 rule
  withholds one. Caveats: the H_shared_skill branch was pre-labeled predicted-by Damirchi
  (arXiv:2512.22511) at the lit gate; the energy-matched random null is itself strongly
  non-trivial (em cells lift the donor +.06–.12 and their band is what all claims clear);
  3 donors, this family, this base.

**R5 (the damage rides where damage exists).** Only the vqav2 FT of the three donors
carries LM-ppl damage at all (textvqa f_ppl −.008 is a ppl improvement; cococap +.011 is marginal — ppl 23.01 vs 22.43, slightly above its em band but failing the frozen one-sided damage guard, damage_carried = false); the
damage-carrier identity appears exactly and only there. The forgetting-locus complement is
donor-CONDITIONAL, not a family constant.

**R6 (interaction).** I = [S(shared)+S(residual)] − [S(base)+S(FT)] is POSITIVE on donor
score for all three donors (disc: +.132 / +.236 / +.426) — the parts are over-complete
(function overlaps), the opposite sign of the pre-registered subadditivity; ≈additive on
damage (vqav2 −.078).

**R7 (the hop row, exploratory n=1).** The π0 robot hop's ΔW concentrates in U_wr(128)
ABOVE the matched-random span at every type (e.g. q .147 [.115,.190] vs .0625; down .094
[.087,.100]) — while ENDOW-J3 showed the same hop writes into the conserved core U_unt
LESS than chance. One anatomy, two named subspaces, opposite hop behavior: avoid-the-core ∧
ride-the-commons.

**R8 (write-channel test — INSTRUMENT-NULL).** The frozen §6 gate failed at its first
condition: the unconstrained reference cell's held-out savings G = +0.22 MMLU points,
paired-item bootstrap CI [−4.39, +5.04] (n=456) — CI-lo ≤ 0. The reference premise holds
(ENDOW-R n8k pg1 S_recover 0.775, CI [0.697, 0.857], recomputed from
`endow_r_r0_n8k/out/metrics.json`), so the failure is C's own instrument: full-weight
letter-CE training on PG1's full multimodal forward learns its training set (CE 1.72→1.26)
without lifting PG1's near-chance held-out blank-image MMLU (26.10 → 26.32) — the
TRAINSCAFFOLD memorization signature on an LM the VL fine-tune had already damaged
(forgetting_locus). Per the frozen pivot the arm stopped (remaining cells killed, budget
not rolled, ~1.5 of the 25–40 budgeted GPU-h spent). **The write-channel question (is U_wr
the base's preferred channel for NEW learning?) is UNADJUDICABLE at this instrument — no
H_channel-* label is concluded in either direction.** Caveat: a successor needs a probe
with dynamic range on PG1 (e.g. the adapter-r512 swap-shell instrument that gave ENDOW-R
its range, wired to consensus-basis projection).

**R9 (where the damage lives in the commons — the location sub-arm; vqav2, discovery
half).** Splitting the k*=128 surgery by matrix-type group: the MLP-commons alone carries
donor 0.785 at ppl 30.19 (capped-log damage .130 — 52% of the full-commons .248), while
attention-only (0.695 @ 23.37) and v/o-only (0.658 @ 23.29) are nearly damage-free (~.02
each). The complements sharpen it: **base + (ΔW − MLP-commons) keeps 94% of the donor gain
at ppl 26.05** (vs the FT's 51.35) — removing just the MLP part of the common write removes
most of the collateral damage. Caveats: one donor, discovery half only, no sealed pass
(run inside the leftover frozen B budget, disclosed at entry 9/12); the §12-C8 prediction
("v/o+MLP") is HALF right — MLP yes, v/o no.

## What we do not know

- Whether subtract-the-commons surgery survives as a fine-tune-without-forgetting recipe on
  held-out FTs and other bases — R4 flags the confirmatory successor; it is NOT asserted.
- Why the family tree survives commons removal (the new exploratory object) — nothing here
  identifies what carries the hierarchy.
- Whether R9's MLP-damage localization survives a sealed pass and other donors (one-donor,
  discovery-only).
- A write-channel instrument with dynamic range on PG1 (R8's INSTRUMENT-NULL leaves C9's
  question fully open).
- Anything beyond this family/base: 24 same-recipe Google FTs of one 3B VLM (the
  recipe-or-base confound is named in §8; the hop row is the only cross-recipe evidence).

## §12 prediction grid (filled 1:1 at unblind; C9/C10 at C closeout)

| # | prediction (short) | result | verdict |
|---|---|---|---|
| C0 | A1 exists all types, MLP strongest | exists all 126 cells; MLP WEAKEST | **half** |
| C1 | star confirmed (residual CCC in band) | residual CCC 0.902 beats both nulls | **miss** |
| C2 | not rank-1; saturates k≈16–32 | not rank-1 ✓; NO saturation, k*=128 | **half** |
| C3 | origin above floor but modest | .15–.21 vs .0625, PG1≈gemma-2b | **hit** |
| C4 | hop row ABOVE chance | above at every type (CIs exclude rand) | **hit** |
| C5 | B primary = H_damage-entangled | vqav2 H_damage_CARRIER (separable); others no-damage | **miss** |
| C6 | I subadditive on score, ≈additive on damage | I POSITIVE on score; ≈additive damage | **half** |
| C7 | no cross-score gains; NLL texture moves | cococap cross gains CONFIRMED sealed | **miss** |
| C8 | damage strongest in v/o+MLP surgery | MLP-commons carries the damage (.130/.248); v/o ≈ damage-free | **half** |
| C9 | into-U_wr recovers ≥½ unconstrained, beats random | gate failed: G(uncon)=+0.22 [−4.4,+5.0] | **INSTRUMENT-NULL** |
| C10 | damage-entangled + recipe-or-base; surgery recipe does not clear | vqav2 sealed CARRIER (separable) — better than predicted; C contributed nothing (null instrument); recipe FLAGGED for successor | **miss(better)** |

Author's grid: 2 hits, 4 halves, 4 misses, 1 instrument-null — the misses are uniformly in
the direction of MORE structure and MORE separability than predicted.

## Compute realized

≈ 15.5 GPU-h (B discovery ≈ 5.5, B sealed ≈ 6.5 incl. the relaunch, location ≈ 1.5, C ≈
1.5 before the gate stopped it, Gate-0 GPU ≈ 0.3; B figures = instance-hours incl. boot/
weight-sync — eval wall-clock is lower; journal entry 12's "~17 spent" was the budget-minute
sum, corrected here) + ≈ 28 CPU-core-box-h (two anatomy runs,
gate0 stages, dry-runs, verdicts, figures) — inside the §13 envelope (45–75 GPU-h budgeted;
the C abort returned ~25 GPU-h per the no-roll rule). Figures:
`results/comwrite_figs_final/out/` (F-A1..3, F-B1×3, F-B2, F-B3, F-C1).

## Synthesis (hypothesis-to-kill, §8 row 1)

The tempting unification — "one grand anatomy: U_unt the conserved skeleton, U_wr the
universal adaptation channel, residual the task idiosyncrasy" — is NOT licensed by this
data and should be attacked first at its weakest joint: the A2 result shows the family's
hierarchical structure survives commons removal, so U_wr is not "the" family organizer;
and R4's identity is donor-graded, so the commons is not one functional thing. What IS
licensed: per-donor, sealed, against energy-matched nulls — the common write carries
transferable VL capability, and where the fine-tune damages the LM it carries that damage
separably. Scope: this family, this base.
