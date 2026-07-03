# ENDOW — program result: the pretrained endowment (origin · potential · form · plurality)

**Fills the frozen pre-registration** `2026-07-02_endow_program_spec.md` (four separately-frozen
workstreams). Execution record: `2026-07-02_endow_phase2_journal.md`. Every number recomputed from
`s3://pg-lineage-769063704696/results/endow_*/out/metrics.json` at the run SHA — never transcribed
from prose. Lineage firewall: Gemma-1 (`gemma-2b`, 18L, d=2048) → PG1 → π0/π0.5; no number shared
with the PaliGemma-2 study.

**STATUS: INTERIM** (2026-07-03). O, F(existence+canonicity), J landed; R at n=1000 landed
(underpowered) with a powered n=8000 run in flight; the F compactness axis (two-kinds law) and the
R1 ladder are the remaining execution. This doc is updated as they land.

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

**Result 4 (ENDOW-R — potential, UNDERPOWERED). The reachability signal is seed-dominated at
n=1000.** Frozen SAV relearn probe (r512), 3-seed band: base S_recover [0.88,0.99,1.06]=0.98 (stable),
random [0.03,−0.03,0.07]=0.02 (stable), but **π0-vs-scratch per-seed [+0.05,+0.18,−0.13]** straddles
0 (worst CI-lo −0.22) → neither a powered null nor a clear positive → **UNDERPOWERED** (§4.4). *What
is robust:* base ≫ random (the probe works; pretraining DOES carry reachability), and π0 < PG1 in both
measured seeds (consistent-sign hint that robot training erodes reachability). *Process (creed):* two
single-seed narratives (H_no-endowment, then endowment-exists) were seed artifacts the band caught —
no favorite hypothesis survived. A powered n=8000 run is in flight; the MMLU-scope caveat (π0 came
from a weak-MMLU parent) is disclosed.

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
- **R:** n=1000 UNDERPOWERED; pretraining carries reachability (robust), π0 erodes it (hint) →
  awaiting the powered n=8000 verdict before adjudicating H_endowment / component / holistic.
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
| R2 | H_endowment (π0 clears scratch) | underpowered at n=1000 (seed-dominated) | premature / pending |
| J2 | read ⇒ inherited | holds (rides O1) | **✓** |
| J3 | conservation-specialness real | 6/6 sites special | **✓** |

Four of the eight scored rows are prediction MISSES or at-risk (F3, F4, F5, R2) — the value of blind
pre-registration: the author's "clean two-kinds law" and "π0 endowment" did not survive contact with
the data; the conserved core is both more universal (F3) and less uniform (F4) than predicted.

## What we do NOT know (open, honest)

1. **R at power** — whether π0's backbone re-learns MMLU faster than fair-scratch (n=8000 in flight;
   n=1000 underpowered).
2. **The R1 ladder** — which base component carries re-learnability (motivated by the robust base
   ceiling; run pending the powered R0).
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
