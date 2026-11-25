# CLEAVE — result: the map does not cleave a fine-tune, and its top-*r* is not a reproducible object

**Verdict: `H_diagnostic-only`** (frozen §6 rule, applied once, on the sealed ≥5-seed confirmation).
The susceptibility map Q does not tell you where to write an update **or** what to remove from one. Its
top-*r* directions are, at the ranks this lineage has been using, **not identifiable** — independent
measurements of the same operator on the same frozen model disagree about them.

Pre-registration: `2026-07-16_cleave_spec.md`. Execution journal: `2026-07-16_cleave_journal.md`
(E1–E19, including three retractions of the author's own claims). Every number recomputed from an
artifact on S3 (`pg-lineage-769063704696`); none quoted from prose. Branch `science/cleave`, base
`science/stencil` @ 7ec79af.

---

## 1. Question

STENCIL showed Q does not tell you *where to write*. But Q ranks residual directions by *damage per
unit norm*, so the move the two-regime law actually licenses is **protection**: write freely, then
project the update **off** `span(U_sus)` to keep the skill and shed the collateral. CLEAVE asks whether
Q **cleaves** a natural update into a task-carrying part and a forgetting-carrying part — the unifying
prediction being **"learning lives in energy, forgetting lives in susceptibility."** The spec registered
that unification as a **hypothesis-to-kill** precisely because it is elegant and would tie
SPECTER + CARRY + STENCIL in one bow.

## 2. Setup

PG1 (`paligemma-3b-pt-224`, 18 layers, d=2048), **eager**, bf16. Substrate = STENCIL's, held fixed so
only the *method* changes (A-CLEAVE-1). The natural update is an unconstrained full-FT of the
**126-matrix decoder grid** (1,981,808,640 params — trained on exactly what the surgery can rebuild,
A-CLEAVE-7). PROTECT installs `ΔW_off` via `comwrite_surgery.build_decoder("residual", …)` — a verbatim
reuse, that cell *is* `ΔW − proj_U ΔW` — swept by removal **strength** α∈[0,1] at a fixed certified rank
(A-CLEAVE-12). Q measured **≥3× independently per layer**; `CERT_TOL=0.90` frozen before any data.

**Every gate passed on real weights:**

| gate | result |
|---|---|
| ppl anchor (eager forward) | rel **2.6e-07** |
| identity cell = base (real 126-matrix grid) | **bitwise** |
| **wiring: swap-shell install ≡ natural fine-tune** | **Δgain = 0.0, Δforget = 0.0** (5 sealed cells) |
| weight rebuild fidelity | 0 keys > 1 bf16 ulp (max abs 7.3e-12) |
| dry-run logic gate | **44/44** |

## 3. The verdict

```
VERDICT: H_diagnostic-only            (results/cleave_verdict, green)
E_protect   = −0.0048   CI [−0.0104, 0.0000]   n=5   measured (not insufficient)
specificity = −0.0011   CI [−0.0084, +0.0060]  n=5
range: natural 0.0983 · min_off 0.0815 · removable 0.0167 > 0.005 ✓ · forget_range ✓
wiring Δ=0.0 ✓ · resolution r*=679 on 8 certified layers ✓ · null_saturates False
mechanism_confirms True · targeting_wins False (axis PRESENT, not absent)
```

`E_protect`'s floor is not cleared and `targeting_wins` is false ⇒ §6.3. **The map predicts damage and
prescribes nothing** — protectively or by targeting.

## 4. Results that survive

Each of these has **large n, a calibrated null, or a structural mechanism**. (§5 lists what did not, and
was retracted.)

### R1. The map's top-*r* is **under-defined**, not under-measured.

Three independent measurements (disjoint operator-item draws × Lanczos seeds × Hutchinson trace seeds):

| rank | mean pairwise overlap of `U_sus` (L0) | Haar floor | certified? |
|---|---|---|---|
| 5 | **0.395** | 0.002 | ✗ |
| **20** | **0.186** | 0.010 | ✗ |
| 350 | 0.914 | 0.171 | ✓ |
| 679 | 0.974 | 0.332 | ✓ |

At **r=20 — the exact rank STENCIL froze as r\*** — independent measurements agree on **18.6%**.
Stability *rises* with rank because `materialize_q` builds Q as *spikes + one bulk scalar per Σ
sub-band*: eigenvalues **within** a band are degenerate and their eigenvectors **exchangeable**. At r=5
the overlap is **0.395 ≈ 2/5** — exactly the 2 reproducible spikes out of 5 requested. Even `n_spikes`
varies across repeats (L15 → [3,5,7]; L9 → [0,0,0]).

**Across 18 layers: 8 certify at NO rank**; the strict intersection is **empty**; certified sets are
**sets, not intervals** (L2 → {20,350}; L17 → {50}). A fresh L0 Q agrees with the lineage's
authoritative `carry_q_bank` only **13.5% at r=20**.

**This bounds the lineage's own prior work**, including the study CLEAVE descends from: every low-rank
map arm (STENCIL's r\*=20, RATION's) was reading a partly-arbitrary slice of a degenerate band. It
*explains* STENCIL R2 rather than overturning it, and leaves its headline intact — an object you cannot
reproducibly identify cannot prescribe anything either.

### R2. Q ⊥ energy replicates **structurally**.

Mid-stack zeros essentially exact (L5 0.0001, L6 0.0000, L9 0.0000 vs STENCIL's ≈0.00); L1 0.778 vs
0.77, L2 0.958 vs 0.96, L3 0.096 vs 0.10 close; but **L14 0.685 vs 0.77, L17 0.694 vs 0.89** differ
materially. The *profile* is robust; the high-overlap end is noisy, and the noisiest layers are exactly
where Q sits closest to Σₓ. (This corrects an earlier "exact 10/10" overclaim of ours.)

### R3. PG1 MMLU fine-tuning **reliably damages and rarely teaches**.

18 subjects, STENCIL's frozen gentle recipe: **one learns** (`high_school_geography` +0.186); **six are
negative**, twice by >10 points (statistics −0.112, macroeconomics −0.108); pool mean **≈ −0.012**;
multimodal damage near-universal (1–14%).

**This corrects the lineage**: A-STENCIL-9 validated "the gentle recipe cleanly learns" on
`elementary_mathematics` **alone — n=1**. The exception is *predicted*: the only learners (geography;
elementary_mathematics, which CLEAVE **independently replicates** at +0.097 sealed) are the subjects
where the model already *has* the capability and fine-tuning need only fix the **answer format**.
Knowledge-bottlenecked subjects get worse. Step count is not the cause (professional_law: **576** steps
→ +0.024; elementary_mathematics: ~144 → +0.14).

### R4. The **task gradient lives in the energy directions** (measured, not inferred).

Gradient at the frozen base, censused per (layer, matrix-type), energy-weighted:

| rank | **energy** | **susceptibility** | random | Haar floor |
|---|---|---|---|---|
| **20** | **0.2560 (26.2×)** | 0.0612 (6.3×) | **0.0113 (1.16×)** | 0.0098 |
| 50 | 0.2962 (12.1×) | 0.0901 (3.7×) | 0.0268 (1.10×) | 0.0244 |
| 350 | 0.4411 (2.6×) | 0.2642 (1.5×) | 0.1721 (1.01×) | 0.1709 |
| 679 | 0.5409 (1.6×) | 0.3818 (1.2×) | 0.3334 (1.01×) | 0.3315 |

A **20-dim** energy subspace — 1% of the residual width — captures **25.6% of the task gradient, 26×
chance**; the same-sized susceptibility subspace captures 6.1% (**4.2× less**). **The random null tracks
the Haar floor to three decimals at every rank** — the statistic is calibrated, so the enrichment is
real. This turns STENCIL's *inferred* "sensitivity ≠ learnability" into a measurement, taken before a
single optimizer step.

### R5. **Gradient concentration ≠ solution concentration.** *(the most transferable finding)*

Deleting an **entire 679-dim subspace across 8 layers — including the energy subspace carrying 54% of
the gradient at that rank — leaves the task-gain intact.** Retention at α=1, across all three runs and
every policy: **1.00 / 1.14 / 0.89**. The one behavioural fact that reproduced everywhere.

The update *finds* the task through the high-variance directions and then stores it redundantly enough
that no residual subspace of that size holds it. **Concentration is a property of the search, not of the
destination** — a direct caution for every "adapt in / protect the top-k directions" proposal, **this
lineage's included**.

### R6. A-CLEAVE-6, vindicated by measurement.

`inspan_energy_removed` = **0.0503 mean / 0.0548 max over 6 cells** (tight, where the gains were noisy):
**AdamW re-acquires ~5% of the update's energy inside the very subspace the gradient hook projects out
of.** A projected *gradient* is not a projected *update* — so the spec's stated method would have left
the "trained in the complement" arm **not in the complement**. Added on principle; confirmed by number;
built to be able to report itself unnecessary.

## 5. What did NOT survive — three retractions

All three fitted the data in front of me, arrived with a ready mechanism, and pointed at a *unifying*
picture. All three were written on **n ≤ 2**.

| retracted | why it failed |
|---|---|
| **"removal never protects, it damages"** | **geography-specific.** On geography (natural forgetting 0.022) every removal *adds*; on the sealed cells (natural ~0.10) every removal *sheds*. The sign tracks how much the subject forgets, not the map. |
| **"the ordering inverts H_protective — energy is the subspace worth removing"** | **2 cells.** At α=1: energy is the *best* shedder at n=2 and *third* at n=5; susceptibility is *worst* at n=2 and *second-best* at n=5. The ordering reshuffles. |
| **"forbidding energy destroys 78% of learning"** | **1 seed.** s1337 +0.022, s2024 +0.070; the sus-vs-energy ordering flips between seeds; every trained contrast is `insufficient`. |

With SE(gain) ≈ 0.045 and 2 cells, an ordering of four policies separated by ~0.02 is **unidentifiable**.
The estimator said so (`insufficient`) and the author narrated around it. Recorded in full because a
caught error is a win of the process — and because the pattern, not the instances, is the lesson.

## 6. Caveats

- **The primary is weak by construction.** Discovery froze **ρ\*=1.0** on geography, whose retention
  never moved (the joint floor *was* 1.0). The sealed cells' retention **does** move (0.85–1.02), so
  interpolating to ρ\*=1.0 pins every arm back to α≈0 — where nothing has been removed and the policies
  coincide by definition. That is why |E_protect| = 0.005. The verdict's **direction** is unaffected
  (the floor is not cleared either way), but the freeze was taken on a subject that could not exercise
  the axis. **Not re-frozen post-hoc.** The successor must require the discovery subject to exhibit
  **both** ranges before ρ\* is frozen.
- **`MIN_GAIN_FULL = 0.08` is not SE-scaled** — 3.6σ at n≈767 but only **1.8σ** at
  `elementary_mathematics`' n≈189, so the admitted cells are ~2.2σ learners. Frozen before the screen
  and **not** changed: a per-subject bar would *admit more cells*, which is what would make moving it
  corrupt. The successor should pre-register an SE-scaled bar.
- **`U_sus` carries R1's caveat wherever it appears at low rank.** The *energy* basis does not (Σₓ's
  eigenbasis is a covariance eigendecomposition, not an operator estimate), so the load-bearing half of
  every energy-vs-sus contrast is solid — and an under-defined basis cannot *manufacture* a 4.2× deficit.
- **TARGET's arms span all 18 layers**, not PROTECT's 8-layer certified support (the job flags its own
  rank as uncertified). Its `sus_vs_energy` is `insufficient` (n=2); `targeting_wins=False` therefore
  rests on the conservative side — missing evidence cannot fire H_targeting — and is **not** a measured
  null. Per-seed direction was consistent (energy > sus in both).
- **The certification bounds operator noise, not Σ-harvest noise** (Σ is harvested once and shared).
- **Substrate scope.** PG1 + MMLU only, and R3 says this substrate is a poor one for studying "what
  fine-tuning preserves" — the modal fine-tune here does not learn. Real multimodal adaptation is a
  named successor, not a claim.

## 7. Against the mission bar

**predictive ∧ novel ∧ practical** — the practical leg is **not** earned, so CLEAVE is **DIAGNOSTIC /
boundary**, with a genuine mechanism.

- **Predictive + novel:** R1 (the map is under-*defined* at low rank — bounding every low-rank map arm
  in this lineage, STENCIL's and RATION's included); R4 (the gradient's home, measured, against a
  calibrated null); R5 (gradient ≠ solution concentration); R3 (damage without learning, correcting an
  n=1 premise).
- **Not practical:** the protective recipe buys nothing — `E_protect` CI [−0.0104, 0.0].

**The unifying prediction is half true and dead.** Its *learning* leg is measured **true** (R4: 26×
enrichment in energy). Its *forgetting* leg is **not supported**: the ordering claim that would have
carried it did not replicate (§5). Q — which by construction ranks directions by behavioural
damage-per-unit-norm — is not where a fine-tune's damage is stored, and is not where its skill is
either.

## 8. Provenance

- Base `science/stencil` @ 7ec79af; branch `science/cleave`; ~30 commits.
- Artifacts (S3 `pg-lineage-769063704696`): `cleave_qcert_{pilot,a,b,c,d}` · `cleave_banks2`
  (18-layer bank, sha `66d5be56…`) · `cleave_preflight6` · `cleave_screen` (14-subject range screen) ·
  `cleave_disc3` (freeze) · `cleave_conf` (n=2) · **`cleave_conf5`** (6 seeds, the sealed primary) ·
  `cleave_mech` · `cleave_target` · `cleave_trained` · **`cleave_verdict`** · `cleave_figs` (8/8) ·
  `cleave_offline{,2..5}` (44/44).
- New code: `infra/pg/cleave_core.py` (+44 dry-run tests), `infra/aws_pg/jobs/{_cleave_shared,
  cleave_offline,cleave_qcert,cleave_merge_banks,cleave_preflight,cleave_protect,cleave_mechanism,
  cleave_target,cleave_trained,cleave_adjudicate,cleave_figures}.py`.
- **14 pre-freeze amendments** (A-CLEAVE-1..14), each recorded before the number it touched. Notable:
  **A-5** (the ladder must reach d, or the spec's "retention spans [0,1] by construction" is *false*);
  **A-6** (AdamW's elementwise preconditioning does not preserve subspaces); **A-7** (train exactly what
  the surgery can rebuild); **A-12** (the support is rank-dependent ⇒ sweep removal *strength*, not rank).
- **Instrument events caught by fail-loud gates:** the ppl anchor's n_seq mismatch; the SigLIP vision
  tower leaking into the trainable grid (207 vs 126 — caught by a count assert); an `abs()` guard that
  admitted a −0.108 collapse as "learned"; and — the most dangerous — **the adjudicator manufacturing
  `H_diagnostic-only … airtight` from an E_protect that was never estimated** (fixed with
  `INSUFFICIENT-primary`; every branch had passed in isolation, the hole was in the composition).

*One sentence.* CLEAVE set out to test whether the susceptibility map cleaves a fine-tuning update into
a task-carrying and a forgetting-carrying part, and found that the map's top-*r* is not a reproducible
object at all at the ranks this lineage has used, that a fine-tune's search direction is 26×-concentrated
in the **energy** directions while its learned solution survives deleting that very subspace whole, and
that removing the map's directions protects nothing — so the elegant unification the spec registered as a
hypothesis-to-kill is half-true, unsupported on its other half, and the map remains a diagnostic.
