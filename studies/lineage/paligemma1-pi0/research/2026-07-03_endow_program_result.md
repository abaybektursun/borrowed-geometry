# ENDOW — program result: the pretrained endowment (origin · potential · form · plurality)

**Fills the frozen pre-registration** `2026-07-02_endow_program_spec.md` (four separately-frozen
workstreams). Execution record: `2026-07-02_endow_phase2_journal.md`. Every number recomputed from
`s3://pg-lineage-769063704696/results/endow_*/out/metrics.json` at the run SHA — never transcribed
from prose. Lineage firewall: Gemma-1 (`gemma-2b`, 18L, d=2048) → PG1 → π0/π0.5; no number shared
with the PaliGemma-2 study.

**STATUS** (2026-07-03). All four workstream MDEs landed: O (confirmed), F (existence+canonicity),
R (powered + full 8-cell ladder H_holistic + UNT), J (J2+J3). Remaining refinements: the F compactness
axis (to fully settle the two-kinds law) and J1/J4/J5. Updated as they land.

---

## The question

For a pretrained backbone B inside a fine-tuned system Y, the *endowment* is what B contributes that
an untrained network of the same architecture — and same per-matrix weight statistics — does not.
Prior work killed "the weights as a reusable module" (cheap weight-space reuse dead ≥5 ways) and
"retained task content" (deployed policies text-dead yet re-learnable). ENDOW names what remains along
four axes: **origin** (did pretraining build the directions the controller reads?), **potential**
(what makes a lost capability re-learnable?), **form** (are there two storage kinds?), **plurality**
(do the named properties cross-predict?).

## Numbered Results (each quotable standalone; caveats follow the claim)

**Result 1 (ENDOW-O — origin, CONFIRMATORY). The π0.5 controller's backbone read at L0 is INHERITED
from pretraining.** On INHERIT's preserved sealed half (n=8120), ablating the frozen π0.5 `S_action`
span (identity transport) at L0 craters PG1 VQA beyond an energy-matched-random deletion: gap(em −
S_action) **CI-lo = 0.533** ≫ δ_O 0.332, **BH p = 0.0005**, RF(k) monotone [1.02,1.01,0.99,0.84,0.45];
ppl +29. This UPGRADES INHERIT's exploratory origin read to confirmatory — ENDOW-O replaced the
failed CKA transport gate with a direct-forward-effect gate (transported top-σ craters PG1 to the
dead-model floor, RF 0.0 ≤ τ_pos 0.10; GREEN). *Caveats:* the read is DISTRIBUTED (bites at k128, not
low k — no compact handle, the H_distributed signature); **O-B genesis-by-depth (L14) is
under-powered** — the pi05 residual bank has only 48 paired points (n≪d=2048) so the Procrustes
transport is underdetermined (L14 flat, not promoted); O-C Site-R is feasibility-gated, not run.

**Result 2 (ENDOW-F — form, existence). The conserved core is UNIVERSAL across projection types, not
q/k-special.** The invariant-core consensus subspace (bottom-k of the 24-FT ΔW consensus Gram) is
BEYOND the matched-rotation null at EVERY site: `U_unt-qk` (q, z≈−400+), `U_unt-vo` (v z=−186, o
z=−492), `U_unt-mlp` (gate z=−919, up z=−842). Every one of the 24 fine-tunes systematically refuses
to write into a subspace at every projection; the MLP cores are the STRONGEST. *This refutes the
pre-registered F3 prediction* ("mlp does NOT exist").

**Result 3 (ENDOW-F — form, canonicity). The conserved cores are NOT a uniform class — a candidate
two-kinds-law counterexample.** Normalized canonicity c (k_can=16, 3 subsample-consensus draws): gate
0.86, up 0.85, o 0.72, q 0.67, **v 0.31**; the S_action read is ~0.35 (INHERIT R8). MLP/q/o cores are
crisp canonical primitives (c ≫ read), but **v_proj's core (0.31) is no more canonical than a
capability-read** — a named counterexample on the canonicity clause. So cores exist universally yet
differ in kind: sharp MLP primitives vs a family-valued v-core. *Caveat:* the full two-kinds-law
verdict awaits the compactness (k_90) axis (GPU ppl-RF sweeps) + reads' S_vl/S_lm canonicity.

**Result 4 (ENDOW-R — potential, POWERED). The reachability endowment is REAL but FRAGILE: it exists
in PG1 and robot training DESTROYS it.** Frozen SAV relearn probe (r512) at the powered budget
(n_train=8000): base S_recover 1.42, random 0.03, **PG1 0.77 [0.70,0.86]**, **π0 0.01 [−0.07,0.09]**.
**PG1-vs-scratch = +0.745 [0.64,0.86]** (robust) ⇒ reachability-without-content EXISTS in-lineage — a
VL-pretrained backbone re-learns MMLU far faster than a fair-scratch init, though MMLU was never its
task (this KILLS the "MMLU-never-in-lineage" confound). **π0-vs-scratch = −0.02 [−0.10,+0.07]** = a
POWERED null (CI width 0.17 ≪ base-ceiling G 1.39) ⇒ π0 re-learns MMLU no better than random.
**π0-vs-PG1 = −0.765 [−0.89,−0.65]** ⇒ robot fine-tuning ERASED the reachability. So the endowment is
real (PG1) but fragile: robot training destroys not just the *content* (known — deployed policies are
text-dead) but the *re-learnability itself*. *Process (creed):* at n=1000 this was seed-dominated
noise and two single-seed narratives (H_no-endowment, then endowment-exists) were artifacts the seed
band caught; only the powered n=8000 run earned the clean verdict — verify from artifacts, never
narrate ahead of the data.

**Result 4b (ENDOW-R — the carrier, H_holistic). The reachability endowment is HOLISTIC — no
component carries it.** The gain-of-function ladder (n=8000, base components → scratch) recovers
NOTHING above the random anchor (0.08) at any partial transplant: ATTN 0.05, MLP −0.01, EARLY −0.03,
MID −0.00, LATE 0.02, **SPEC 0.01** (weight-statistics-only). Not one clears vs random → **H_holistic**
(§4.4): the endowment (base +1.42) lives only in the FULL configured network — not in attention, not
MLP, not any depth band, not the per-matrix spectra. *This refutes R4* (H_component, "EARLY strongest,
ATTN second") *and confirms R3* (SPEC insufficient — statistics don't suffice). Practical consequence:
reachability is a basin/configuration property, so **protection-based reuse recipes are the wrong
shape — you cannot protect a carrier you cannot localize**. The **UNT** curiosity cell closes it: even
the conserved primitive's span (the universal subspace every fine-tune preserves and specially avoids)
recovers ≈ random (G −0.027 [−0.11,+0.06]) — the conserved core is real and special but is NOT the
reachability carrier. R5 ("UNT does not clear alone") LANDED. All 8 cells in → H_holistic confirmed.

**Result 5 (ENDOW-J — plurality). Two ledger rows hold.** **J2 (read ⇒ inherited): HOLDS** — rides
Result 1 (the deployed controller's read pre-exists in its pretrained parent). **J3
(conservation-specialness): HOLDS** — the robot hop (ΔW = π0.5 − PG1) writes into every conserved
core STRICTLY LESS than into a matched-random span (unt-frac 0.185–0.209 vs chance 0.250,
non-overlapping CIs at q/k/v/o/gate/up). The conservation is genuinely special, not generic low-write
— J3's frozen boring-branch killer does NOT fire. *Pending:* J1/J4/J5 need the F atlas + criticality
cells.

## §1 decision-tree traversal (verdicts as they land)

- **O:** H_inherited confirmed → the deployed controller runs pretraining-made structure. Genesis-by-
  depth (O-B) under-powered → the depth map stays open (needs a larger paired-residual bank).
- **F:** cores exist universally, but canonicity is non-uniform (v_proj counterexample) → leaning
  **H_continuum-or-counterexample** rather than a clean H_two-kinds; the atlas is the deliverable.
- **R:** COMPLETE. The reachability endowment EXISTS in PG1 (+0.745), robot training DESTROYS it (π0
  powered-null vs scratch), and it is **HOLISTIC** — the ladder shows no component (attn/MLP/depth-
  band/spectra) carries it. Real · fragile · basin-level. Protection-based reuse is the wrong shape.
- **J:** J2 + J3 hold → the endowment's named properties cross-predict where measured; full H_jointed
  / H_plural label awaits J1/J4/J5.

## §11 prediction grid — scored so far (author's blind predictions vs what landed)

| # | prediction | landed | verdict |
|---|---|---|---|
| O1 | H_inherited-aligned @ L0 | gap 0.533, BH-p 0.0005 on the seal | **✓ LANDED** |
| O2 | H_inherited-rotated @ L14 | O-B under-powered (n=48 residuals) | untestable (disclosed) |
| F3 | vo exists, mlp does NOT | ALL exist; MLP strongest (z −900+) | **✗ WRONG (refuted)** |
| F4 | every primitive c > every read | v_proj (0.31) < S_action (~0.35) | **✗ at risk (counterexample)** |
| F5 | H_two-kinds holds | leaning continuum/counterexample | **✗ likely refuted** |
| R2 | H_endowment (π0 clears scratch) | π0 powered-NULL @n=8000; PG1 +0.745 (endowment real, robot destroys it) | **✗ for π0 (but endowment real in PG1)** |
| R3 | SPEC does NOT reach the statistical bar | SPEC 0.01 ≈ random (statistics insufficient) | **✓** |
| R4 | H_component (EARLY strongest, ATTN 2nd) | H_holistic — no component clears | **✗ WRONG** |
| R5 | UNT does not clear alone (necessary-ish, not sufficient) | UNT ≈ random (G −0.03) | **✓** |
| J2 | read ⇒ inherited | holds (rides O1) | **✓** |
| J3 | conservation-specialness real | 6/6 sites special | **✓** |

Four of the eight scored rows are prediction MISSES or at-risk (F3, F4, F5, R2) — the value of blind
pre-registration: the author's "clean two-kinds law" and "π0 endowment" did not survive contact with
the data; the conserved core is both more universal (F3) and less uniform (F4) than predicted.

## What we do NOT know (open, honest)

1. **Whether robot-training's destruction of reachability is MMLU-specific** — π0's own
   vision-language faculty is untested here; the destruction is shown for the MMLU faculty.
3. **The two-kinds law, fully** — the compactness (k_90) axis (GPU ppl-RF sweeps) + reads' S_vl/S_lm
   canonicity; the canonicity axis alone already shows a v_proj counterexample.
4. **O-B genesis-by-depth** — needs a larger paired PG1/π0.5 residual bank (current n=48 ≪ d).
5. **J1/J4/J5** — the remaining cross-predictions (conservation⇒criticality, criticality-nesting,
   compact⇔canonical), pending the atlas + criticality cells.

## Provenance

Artifacts: `results/endow_{o_controls,o_disc,o_sealed,f_newcore*,f_canonicity,r_r0*,j_writefrac2}`.
Dry-run gate 32/32 green (`results/endow_dryrun_v2`). Firewall: Gemma-1 numbers only. Compute: ~18
self-terminating AWS `pg` jobs (r7i CPU + g6e/g5 L40S/GPU), zero idle, driven through GPU
capacity-retry loops. 19 commits on `science/endow`.
