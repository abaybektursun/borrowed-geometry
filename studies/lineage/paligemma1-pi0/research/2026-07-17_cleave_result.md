# CLEAVE — result: the map is not where a fine-tune's damage lives; both learning and forgetting run through the energy directions

**DRAFT — the sealed primary (`E_protect` at ≥5 seeds) and the TARGET axis are still on the fleet.**
Every number below is recomputed from an artifact on S3 (`pg-lineage-769063704696`); nothing is quoted
from prose. Pre-registration: `2026-07-16_cleave_spec.md`. Execution journal:
`2026-07-16_cleave_journal.md` (entries 1–15). Branch `science/cleave`, base `science/stencil` @ 7ec79af.

---

## 1. Question

STENCIL established that the two-regime law's susceptibility map **Q** does not tell you *where to
write* a fine-tuning update. But Q ranks residual directions by *damage per unit norm*, so the move the
law actually licenses is **protection**: write freely, then project the update *off* `span(U_sus)` to
keep what you learned without the collateral. CLEAVE asks whether Q **cleaves** a natural update into a
task-carrying part and a forgetting-carrying part — the unifying prediction being
**"learning lives in energy, forgetting lives in susceptibility."**

The spec registered that unification as a **hypothesis-to-kill** precisely because it is elegant and
would tie SPECTER + CARRY + STENCIL together in one bow.

## 2. Setup (the frozen instrument)

- **Model** `google/paligemma-3b-pt-224` (PG1, Gemma-1, 18 layers, d=2048), **eager** attention, bf16.
- **Substrate** MMLU-subject adaptation via the PG1-correct blank-image forward, multimodal
  {VQAv2, COCO-CIDEr} collateral — STENCIL's validated substrate, held fixed so CLEAVE changes only
  the *method* (A-CLEAVE-1).
- **The natural update** an unconstrained full-FT of the **126-matrix decoder grid** (≈1.98B params,
  verified exactly). Trained on exactly what the surgery can rebuild (A-CLEAVE-7).
- **PROTECT install** `comwrite_surgery.build_decoder("residual", …)` — a verbatim reuse: that cell
  *is* `ΔW − proj_U ΔW`. Swept by removal **strength** α∈[0,1] at a fixed certified rank
  (A-CLEAVE-12), via `W_off(α) = W_ft − α·(W_shared − W_base)`.
- **Q** measured **≥3× independently per layer** (disjoint operator-item draws × Lanczos seeds ×
  Hutchinson trace seeds) and certified per rank; `CERT_TOL = 0.90` frozen before any data.

**Every gate that could invalidate the axis passed on real weights:**

| gate | result |
|---|---|
| ppl anchor (eager forward correct) | rel **2.6e-07** |
| identity cell = base, real 126-matrix grid | **bitwise** |
| **wiring: swap-shell install ≡ natural fine-tune** | **Δgain = 0.0, Δforget = 0.0** |
| weight-level rebuild fidelity | 0 keys exceed 1 bf16 ulp (max abs 7.3e-12) |
| dry-run logic gate | **42/42** |

## 3. Results

### R1. The susceptibility map's top-*r* is **under-defined**, not under-measured.

Three independent measurements of the same operator on the same frozen model, per layer:

| rank | mean pairwise overlap of `U_sus` (L0) | Haar floor | certified (≥0.90)? |
|---|---|---|---|
| 5 | 0.395 | 0.002 | ✗ |
| **20** | **0.186** | 0.010 | ✗ |
| 150 | 0.484 | 0.073 | ✗ |
| 350 | **0.914** | 0.171 | ✓ |
| 679 | **0.974** | 0.332 | ✓ |

At **r=20 — the exact rank STENCIL froze as r\*** — independent measurements agree on **18.6%** of the
subspace. Stability *rises* with rank, which is structural, not noisy: `carry_core.materialize_q` builds
Q as *a few Lanczos spikes + one bulk scalar per Σ sub-band*, so eigenvalues **within** a band are
degenerate and their eigenvectors **exchangeable**. At r=5 the overlap is **0.395 ≈ 2/5** — exactly the
2 reproducible spikes out of 5 requested. A fresh L0 Q agrees with the lineage's authoritative
`carry_q_bank` only **13.5% at r=20**.

**Across all 18 layers: 8 certify at NO rank** (L1, L4, L7, L8, L9, L10, L12, L16); the strict
whole-stack intersection is **empty**. Support: r=679 → 8 layers, r=350 → 3, r=50 → 1, r=20 → 1. The
certified sets are **sets, not intervals** (L2 → {20, 350}; L17 → {50}). Even `n_spikes` varies across
repeats of the same measurement (L15 → [3,5,7]; L9 → [0,0,0]).

**Consequence for the lineage:** "the top-20 Q directions" is not a well-defined object on PG1. This
*explains* STENCIL's R2 rather than overturning it (its arm was writing into an arbitrary slice of a
degenerate band) and leaves its headline intact — an object you cannot reproducibly identify cannot
prescribe anything either.

### R2. Q ⊥ energy replicates **structurally** (a correction to an earlier overclaim of ours).

Independent operator draw vs STENCIL R3: mid-stack zeros replicate essentially exactly (L5 0.0001,
L6 0.0000, L7 0.0007, L9 0.0000, L10 0.0008, L11 0.0030 vs ≈0.00), L1 (0.778 vs 0.77), L2 (0.958 vs
0.96), L3 (0.096 vs 0.10), L15 (0.611 vs 0.62) are close — but **L14 0.685 vs 0.77, L13 0.737 vs 0.84,
L17 0.694 vs 0.89** differ materially. The *profile* is robust; individual values at the high-overlap
end move by up to ~0.2, and the noisiest layers are exactly where Q sits closest to Σₓ.

### R3. On PG1, MMLU fine-tuning **reliably damages and rarely teaches**.

18 subjects fine-tuned with STENCIL's frozen gentle recipe. **One learns** (`high_school_geography`
+0.186); **six are outright negative**, twice by >10 points (`high_school_statistics` −0.112,
`high_school_macroeconomics` −0.108); pool mean **≈ −0.012**. Multimodal damage is near-universal
(1–14%).

**This corrects the lineage.** STENCIL's A-STENCIL-9 validated "the gentle recipe cleanly learns" on
`elementary_mathematics` **alone — n = 1**. The modal behaviour is damage on both axes at once.

**The exception is predicted, not excused.** The only learners — geography, and
`elementary_mathematics` (which CLEAVE **independently replicates**, +0.097 sealed) — are exactly the
subjects where the model already *has* the capability and fine-tuning need only fix the **answer
format**: factual lookup, computation. Knowledge-bottlenecked subjects (law, clinical, world history,
government) get *worse* — there is no knowledge to elicit, so the update only damages. Step count is
not the explanation: `professional_law` gets **576** optimizer steps and gains 0.024;
`elementary_mathematics` gets ~144 and gains 0.14.

### R4. **The task gradient lives in the ENERGY directions** (measured, not inferred).

Task gradient at the **frozen base model**, censused per (layer, matrix-type), energy-weighted:

| rank | **energy** | **susceptibility** | random | Haar floor | E − S |
|---|---|---|---|---|---|
| 20 | **0.2560 (26.2×)** | 0.0612 (6.3×) | 0.0113 (1.16×) | 0.0098 | **+0.195** |
| 50 | 0.2962 (12.1×) | 0.0901 (3.7×) | 0.0268 (1.10×) | 0.0244 | +0.206 |
| 350 | 0.4411 (2.6×) | 0.2642 (1.5×) | 0.1721 (1.01×) | 0.1709 | +0.177 |
| 679 | 0.5409 (1.6×) | 0.3818 (1.2×) | 0.3334 (1.01×) | 0.3315 | +0.159 |

A **20-dimensional** energy subspace — 1% of the residual width — captures **25.6% of the task
gradient, 26× chance**; the same-sized susceptibility subspace captures 6.1% (**4.2× less**). This is
STENCIL's *inferred* mechanism turned into a measurement, before a single optimizer step. **The
instrument is calibrated:** the random null tracks the Haar floor to three decimals at every rank.

### R5. **Gradient concentration ≠ solution concentration.**

Deleting an **entire 679-dim subspace across 8 layers — including the energy subspace that carries 54%
of the gradient at that rank — leaves the task-gain intact** (retention 0.89–1.17, i.e. 1.0
throughout, for *every* policy, at *every* α). The update *finds* the task through the high-variance
directions and then stores it redundantly enough that no residual subspace of that size holds it.

This is a direct caution for every "adapt in / protect the top-k directions" proposal — **this
lineage's included**.

### R6. The protective premise is **inverted**, and the unification dies on its second leg.

**Discovery** (`high_school_geography`, both seeds): the minimum forgetting anywhere on the null's
curve **is the untouched update**, so `removable = 0.000` exactly and the frozen range guard fires
VOID unaided. Forgetting *rises* 2–3× with removal for every policy.

**Sealed confirmation** (2 admitted cells, which *do* carry 8.7–14.3% collateral, so removal has real
room): at α=1 with retention ≈1.0 for all policies —

```
off-energy 0.075  <  off-random 0.092  ≈  off-shuffle 0.093  <  off-susceptibility 0.108  <  natural 0.115
```

- `E_protect = F(off-random) − F(off-sus) = −0.016` → the map protects **less than random**
- `specificity = F(off-energy) − F(off-sus) = −0.033` → **energy** is the subspace worth removing; the
  map's is the **worst of the four**

**The unifying prediction is half true and half false.** Its *learning* leg is measured **true** (R4:
gradient 26×-enriched in energy). Its *forgetting* leg is measured **false**: removing energy sheds
~35% of the collateral, removing susceptibility sheds ~6%. **Both what a fine-tune learns and what it
breaks run through the high-variance directions.** The susceptibility map — which by construction ranks
directions by behavioural damage-per-unit-norm — is **not where a fine-tune's actual damage is stored**.

## 4. Verdict

*(Pending the ≥5-seed sealed primary; the frozen §6 order will be applied ONCE via
`cleave_adjudicate`.)*

## 5. What we do not know / caveats

- **The sealed primary is underpowered.** At 3 seeds only **2 of 9** cells cleared the range control,
  so `E_protect` returned `insufficient` (n=2 < 3) — a point estimate without a CI. The ≥5-seed run
  the spec requires (§3) is what the verdict rests on.
- **`MIN_GAIN_FULL = 0.08` is not SE-scaled — a design flaw of this study.** It was derived from the
  large subjects (n≈767, SE≈0.022 ⇒ 3.6σ), but `elementary_mathematics` has ~189 eval items
  (SE≈0.045), so the bar is only **1.8σ** there and the admitted cell is a 2.2σ learner. It was frozen
  before the screen and **not** changed — a per-subject bar would *admit more cells*, which is exactly
  what would make moving it corrupt. The successor should pre-register an SE-scaled bar.
- **`U_sus` carries the certification caveat wherever it appears at low rank** (8/18 layers certify
  nowhere). The *energy* basis does not — Σₓ's eigenbasis is a covariance eigendecomposition, not an
  operator estimate — so the load-bearing half of every energy-vs-sus contrast is solid, and an
  under-defined basis cannot *manufacture* a 4.2× deficit.
- **TARGET's arms attach at all 18 layers**, not the 8-layer certified support PROTECT uses — an
  asymmetry between the axes; the job flags its own rank as uncertified under the strict rule.
- **Substrate scope.** PG1 + MMLU-subject adaptation only. R3 says this substrate is a poor one for
  studying "what fine-tuning preserves" — the modal fine-tune here does not learn. Real multimodal
  adaptation is a named successor, not a claim.
- **The certification bounds operator noise, not Σ-harvest noise** (the Σ eigenbasis is harvested once
  and shared across repeats). Stated, not folded in.

## 6. Provenance

- Base `science/stencil` @ 7ec79af; branch `science/cleave`.
- Artifacts (S3 `pg-lineage-769063704696`): `results/cleave_qcert_{pilot,a,b,c,d}` (Q ×3/layer),
  `results/cleave_banks2` (merged 18-layer bank, sha `66d5be56…`), `results/cleave_preflight6`
  (wiring Δ=0.0), `results/cleave_screen` (14-subject range screen), `results/cleave_disc3`
  (freeze r*=679, ρ*=1.0), `results/cleave_conf` (n=2 sealed), `results/cleave_conf5` (≥5 seeds),
  `results/cleave_mech`, `results/cleave_target`, `results/cleave_offline{,2..5}` (42/42).
- New code: `infra/pg/cleave_core.py` (+ 42 dry-run tests), `infra/aws_pg/jobs/{_cleave_shared,
  cleave_offline,cleave_qcert,cleave_merge_banks,cleave_preflight,cleave_protect,cleave_mechanism,
  cleave_target,cleave_trained,cleave_adjudicate,cleave_figures}.py`.
- 14 pre-freeze amendments (A-CLEAVE-1..14), each a data-driven correction recorded in the journal
  before the number it affects was read.

*One sentence.* CLEAVE set out to test whether the susceptibility map cleaves a fine-tuning update into
a task-carrying and a forgetting-carrying part, and found instead that the map's top-*r* is not a
reproducible object at all on PG1, that a fine-tune's learning **and** its damage both run through the
high-variance energy directions rather than the susceptible ones, and that the learned solution
survives deleting the very subspace its gradient was concentrated in — so the elegant unification the
spec registered as a hypothesis-to-kill died on exactly the leg it was registered to be killed on.
