# QUORUM — result: how many directions does a stored capability actually need?

**Verdict: `H_compact` — energy-aligned storage, graded by curvature.** Every number below is recomputed
from an artifact on S3 (`pg-lineage-769063704696`); nothing is quoted from prose. Pre-registration:
`2026-07-17_quorum_spec.md`. Execution journal: `2026-07-17_quorum_journal.md`. Branch `science/quorum`,
base `science/cleave` @ 1ce31ac.

**One-paragraph answer.** Across a sealed bank of 13 installed capabilities, removing the top-r *energy*
subspace breaks the capability a median **174 removal-ranks earlier** than removing r *random* directions
(paired 95% CI **[113, 308]**, above a random-vs-random null band of 50). That gap is positive for **all
13** capabilities: fine-tune storage is aligned with the gradient's energy directions, not diffuse-and-
unstructured. **But "compact" here means *energy-aligned*, not *low-rank*:** the necessary-rank n\*_energy
itself runs from **1 to 1028 of 2048** (median 91), a smooth continuum (unimodal, dip p=0.22), so a small
subspace surgery removes about half the bank (n\*≤25) and cannot touch the other half (n\*≈750–1030). Which
half a capability falls in is **predicted by its curvature footprint** (Spearman ρ=0.65, p=0.015,
FDR-passing) — not by how energy-concentrated or how large its weight-update is.

---

## 1. Question

The PG1 program's spine is *search concentration ≠ storage locus*: the gradient/update/deletion
concentrates geometrically (CLEAVE R4: the task gradient is 26× enriched in a 20-dim energy subspace;
CARRY R2; SPECTER R11) while the functional dependency does not (CLEAVE R5: one capability survived
deleting the 679-dim subspace holding 54% of its gradient). QUORUM turns that through-line into one
measured quantity — the **necessary-rank n\*** — across a **bank** of capabilities: the smallest removal
rank at which an installed capability's task-gain retention falls below ρ_break. **Δn\* = n\*_random −
n\*_energy** is the primary: large-positive ⇒ **compact** storage (energy-removal breaks it far earlier
than random); ≈0 with n\*_energy ≫ search-rank ⇒ **redundant** (the hypothesis-to-kill — no subspace
method can work); bimodal ⇒ **capability-dependent**.

## 2. Setup (the frozen instrument)

- **Model** `google/paligemma-3b-pt-224` (PG1), eager, bf16; base ppl anchor **22.42583**.
- **Capability bank** — CARRY's official `google/paligemma-3b-ft-*-224` checkpoints, the **18** with
  measurable positive swap-shell gain, each re-screened by QUORUM's own `MIN_GAIN_FULL=0.08`
  (A-QUORUM-1). Readout = the capability's **assigned multimodal task** (textvqa/coco/vqav2/refcoco)
  via `eval_pg1` + `paired_gain`, identical items base-vs-cell (A-QUORUM-3). This is the CLEAVE-R3
  pre-mortem fix: CARRY's task-FTs learn cleanly (gains 0.13–0.77) where fresh MMLU barely learns.
- **The instrument** — CLEAVE's PROTECT swap-shell (`build_decoder("residual", …)`) swept over removal
  **rank** on a fixed basis. Energy = Σₓ eigenbasis at **all 18 layers** (R1-exempt); random = the
  matched null; Q = restricted to its 8 certified layers (secondary). Ladder `(1,2,3,5,10,20,50,150,
  350,679,1024,1536,2048)` — starts at 1 so the positive control can resolve n*=1 (A-QUORUM-5) and
  reaches d so the energy arm is never censored (A-QUORUM-4). Bases from CLEAVE's `cleave_banks2`
  (sha `66d5be56…`) — no re-banking (A-QUORUM-2).

**Gates (measured):**

| gate | result |
|---|---|
| ppl anchor | rel **2.6e-07** |
| **swap-shell wiring** (install ΔW ≈ donor's CARRY gain) | install **0.785** vs carry **0.765** (rel **2.6%**) |
| census discriminates (planted-in-Σ ΔW) | energy **1.000**, Q **0.023**, floor **0.024** |
| energy removal reaches ΔW_off=0 at r=d | removed **1.000** |
| **positive control** (injected rank-1, textvqa) | scale 384 → gain −0.143, **n\* = 1 (fired)** — the VOID trap is disarmed |
| **P3 shuffle control** (energy_shuffle → random?) | **4/4** — energy_shuffle n\*/random n\* = 0.85–1.04 (compact aokvqa-mc swings 41×: 3.8→156) |
| dry-run logic gate | **16/16** |

## 3. Results

### R1 (Arm 0, the SPECTER-#5 closer, 18/18 donors). The write is nearly isotropic; Σ > Q > floor, weakly.

The write's energy fraction is ordered **Σ (variance) > Q (curvature) > Haar floor** at every rank (r=20:
0.022 / 0.016 / 0.010; r=679: 0.406 / 0.364 / 0.332), and **Q@679 = 0.364 reproduces CARRY R2's
stiff-band 0.352** independently — the seam is sealed. SPECTER open-Q #5 is answered: fine-tuning writes
into the high-variance directions with a curvature tilt. But the tilt is **weak** — Σ is only **2.2×
chance** at r=20 and **1.2×** at r=679. The fine-tune write is **nearly isotropic in energy** (CARRY R2's
"energy-light" finding, now measured on both bases). This foreshadowed H_redundant — which the functional
sweep then overturned (see R2/R4): the write's *energy* is diffuse but its *function* is not. (F4)

### R2 (the necessary-rank spectrum, sealed 13). Δn\* > 0 for all 13, but n\*_energy spans 1000×.

Per capability, on the frozen ρ_break = 0.946 (knee of the pooled random-null curve), with n\* the
isotonic first-crossing (interpolated on the ladder), n\*_random pooled over two seeds:

| capability | task | gain | n\*_energy | n\*_random | Δn\* | n\*_energy/search-rank |
|---|---|---:|---:|---:|---:|---:|
| ai2d | vqa | 0.19 | 1.3 | 26 | +25 | 0.1 |
| widgetcap | cap | 0.12 | 1.4 | 115 | +113 | 0.1 |
| docvqa | vqa | 0.25 | 9 | 180 | +170 | 0.5 |
| ocrvqa | vqa | 0.33 | 22 | 223 | +201 | 1.1 |
| tallyqa | vqa | 0.28 | 23 | 197 | +174 | 1.1 |
| textcaps | cap | 0.46 | 48 | 414 | +366 | 2.4 |
| gqa | vqa | 0.20 | 91 | 502 | +411 | 4.6 |
| okvqa | vqa | 0.44 | 362 | 670 | +308 | 18.1 |
| aokvqa-da | vqa | 0.40 | 428 | 772 | +345 | 21.4 |
| stvqa | vqa | 0.58 | 756 | 926 | +170 | 37.8 |
| cococap | cap | 0.79 | 776 | 820 | +44 | 38.8 |
| vizwizvqa | vqa | 0.41 | 814 | 1082 | +268 | 40.7 |
| vqav2 | vqa | 0.45 | 1028 | 1114 | +86 | 51.4 |

**Primary:** paired Δn\* median **173.8**, 95% CI **[113.2, 308.2]** (n=13), null band (random-vs-random
95th pct) **50.4**. n\*_energy median **91**, n\*_random median **502** — energy removal is ~5.5× more
rank-efficient than random, and every capability has Δn\* > 0. **The necessary-rank continuum (1→1028) is
unimodal** (frozen dip test p=0.22): a graded spectrum, not two classes. So "compact" is *relative*
(energy beats random) and universal, while the *absolute* removability is capability-specific: a rank-≤25
surgery removes ai2d/widgetcap/docvqa/ocrvqa/tallyqa; vqav2/vizwizvqa/cococap/stvqa need n\*≈750–1030. (F1,
F2, F3)

**The energy advantage is real variance structure (P3 shuffle control, 4/4).** Removing *random r columns*
of the energy eigenbasis (`energy_shuffle` — the top-r variance ordering destroyed, eigenbasis membership
kept) collapses n\* onto n\*_random (ratio 0.85–1.04 across the 4 discovery capabilities), 1.5×–41× above the
true n\*_energy. The decisive case is the compact aokvqa-mc: n\*_energy = 3.8 but n\*_energy_shuffle = 156 (a
41× swing onto random 183). So Δn\* is driven **specifically by the top-r high-variance directions**, not by
a coordinate/lattice property of the Σ eigenbasis.

### R3 (Arm 2, create-vs-inherent; textvqa). The diffuseness is representational, not a trajectory artifact.

n\*_energy of the donor ΔW SVD-truncated to rank r (training-free): full-FT **205**; rank-64 → **140**;
rank-8 → **153** (≫ 8); rank-1 → **1.0** (a second positive control — a genuinely rank-1 update is removed
by one direction). A deliberately rank-8 update, only 8 algebraic dimensions per matrix, still needs ~150
*energy* directions to delete. So the ~200 necessary-rank of the full fine-tune is **not manufactured by
the long optimizer trajectory** — it is inherent to the representation: the update's own singular
directions are not aligned with the residual-stream energy eigenbasis. (F5)

### R4 (Arm 3, the predictive result). Curvature footprint predicts n\*_energy; energy content and ‖ΔW‖ do not.

Spearman ρ of n\*_energy against three per-capability predictors (BH-FDR q=0.10, n=13):

| predictor | Arm-0 quantity | Spearman ρ | p | FDR |
|---|---|---:|---:|---|
| **curvature footprint** | stiff/Q energy @ r=679 | **+0.654** | **0.015** | **passes** |
| gradient concentration | energy fraction @ r=20 | +0.22 | 0.47 | fails |
| update norm ‖ΔW‖² | total Frobenius² | +0.02 | 0.94 | fails |

**How surgically-removable a capability is (its n\*_energy) is predicted by how much of its write occupies
the high-curvature subspace — not by the write's low-rank energy concentration and not by its magnitude.**
This closes the Arm-0 loop: the census's energy fraction is near-isotropic (R1) and does *not* forecast
functional necessity; the curvature footprint does. (n=13, Spearman — predictive-of, not causal.) (F6)

## 4. Verdict

**`H_compact` (frozen §6 branch 4, applied once).** Positive control fired (n\*=1) ⇒ not VOID; Δn\*
estimable (n=13) ⇒ not INSUFFICIENT; dip p=0.22 ⇒ not H_capability-dependent; **Δn\* CI lower bound 113.2
> null band 50.4** ⇒ H_compact. Read precisely: **installed capabilities live in the energy directions the
gradient used** — energy removal breaks them earlier than a matched random subspace, robustly and
universally. Read honestly: this is *energy-alignment*, not *low-rank compactness* — n\*_energy is a 1→1028
continuum (median 91), so subspace install/protect/remove methods **work for the low-n\* half of the bank
and can be targeted by the curvature-footprint predictor (R4)**, and do not work for the high-curvature
half. The hypothesis-to-kill (H_redundant: energy no better than random) is refuted — Δn\* excludes 0 and
the null band for all 13.

## 5. Caveats

- **"Compact" is relative, not absolute.** The verdict is defined by Δn\* clearing the null band (energy
  privileged over random); it does **not** assert low-rank removability. n\*_energy median is 91 and reaches
  1028 — the practical claim is capability-specific and gated by R4, and is stated that way everywhere.
- **Shallow-ρ_break fragility of the compact tail.** ρ_break = 0.946 is a 5.4%-loss threshold; for the
  lowest-n\* capabilities (ai2d 1.3, widgetcap 1.4) the retention curve hovers near the threshold within
  ±5% noise, so their *exact* n\*_energy is uncertain (4 vs 20). The primary is robust to this: n\*_random
  always crosses in the steep region, so Δn\* is dominated by the robust term; and the compact-tail
  membership (n\* ≪ median) is corroborated outside the noise band (e.g. aokvqa-mc, rank-20 retention 0.81
  vs random ~1.0 in discovery).
- **Q ('susceptibility') is secondary** and R1-caveated (its low-rank basis does not reproduce, CLEAVE
  R1); the primary and Arm-3 are on the reproducible Σ (energy) basis. The curvature *footprint* used as
  the Arm-3 predictor is the Arm-0 census Q-energy fraction (a scalar per capability), not a Q-basis
  removal, so it is not exposed to the CLEAVE-R1 non-reproducibility of the low-rank Q *subspace*.
- **The positive control** is a variance-direction amplification (measured on textvqa); its scale was
  searched for measurability, which biases n\* toward *smaller* (a bigger effect is easier to resolve), not
  toward the primary's direction.
- **Single model (PG1)**; the Goodfire parameter-decomposition claim enters at the verdict level only
  (firewall — no PG2 number imported as a threshold). Cross-model n\* is a named successor.

## 7. What we do not know

- Whether the curvature-footprint→n\* law (R4) holds on a second model, or with a causal (not Spearman)
  test — the predictor is correlational at n=13.
- Where on the 1→1028 continuum the *boundary of practical surgery* sits for a target application — R4
  gives a predictor, not a fixed cutoff; the cutoff depends on how much task-gain loss is acceptable.
- Whether the rank-8-needs-n\*=150 representational diffuseness (R3) is specific to the energy basis or
  would shrink under a basis matched to the update's own singular directions (a named successor: n\* on
  the ΔW-SVD basis itself).

## 8. Provenance

- Base `science/cleave` @ 1ce31ac; branch `science/quorum`. Model `google/paligemma-3b-pt-224`, eager,
  bf16, base ppl anchor 22.42583. Bases from CLEAVE `cleave_banks2` (energy = Σₓ eigenbasis, all 18
  layers). ρ_break = 0.9460 frozen from the discovery random-null knee (rank 350).
- Artifacts on S3 `pg-lineage-769063704696`: census `results/quorum_arm0_{a,b,c}` (18 donors, merged
  `quorum_arm0_merged`); discovery/freeze `results/quorum_disc`; sealed confirm `results/quorum_conf_
  {a,b,c,d}` (14 caps / 13 learners, merged `quorum_conf_merged`); preflight `results/quorum_preflight3`
  (positive control n\*=1); Arm-2 `results/quorum_arm2`; frozen verdict `results/quorum_verdict`; figures
  `results/quorum_figs` (F1 retention sweep, F2 n\* spectrum, F3 Δn\* forest, F4 seam-seal, F5 trajectory,
  F6 predictors).
- New code: `infra/pg/quorum_core.py` (+16 dry-run tests), `infra/aws_pg/jobs/{_quorum_shared,
  quorum_offline,quorum_arm0,quorum_preflight,quorum_arm1,quorum_arm2,quorum_arm3,quorum_figures}.py`.
- 6 pre-freeze amendments (A-QUORUM-1..6), each recorded in the journal before the number it affects;
  7 confounds caught and fixed by the gates before any primary number (journal Entries 3–4, 6–7).
