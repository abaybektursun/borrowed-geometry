# QUORUM — result: how many directions does a stored capability actually need?

**DRAFT — the sealed confirmation (Arm-1 confirm → the frozen verdict) is on the fleet.** Every number
below is recomputed from an artifact on S3 (`pg-lineage-769063704696`); nothing is quoted from prose.
Pre-registration: `2026-07-17_quorum_spec.md`. Execution journal: `2026-07-17_quorum_journal.md`. Branch
`science/quorum`, base `science/cleave` @ 1ce31ac.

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
| dry-run logic gate | **16/16** |

## 3. Results

_(Arm-0 census, Arm-1 discovery freeze, the sealed Δn\*, Arm-2, Arm-3 — pending on the fleet.)_

- **R1 (Arm 0, the SPECTER-#5 closer, 18/18 donors).** The write is ordered **Σ (variance) > Q
  (curvature) > Haar floor** at every rank (r=20: 0.022 / 0.016 / 0.010; r=679: 0.406 / 0.364 / 0.332),
  and **Q@679 = 0.364 reproduces CARRY R2's stiff-band 0.352** — the seam is sealed and SPECTER open-Q
  #5 is answered: fine-tuning writes into the high-variance directions with a curvature tilt. But the
  tilt is **weak** — Σ is only **2.2× chance** at r=20 and **1.2×** at r=679: **the fine-tune write is
  nearly isotropic** (CARRY R2's "energy-light" finding, now on both bases). This makes H_redundant the
  live favourite for the primary *unless function concentrates where energy does not* (CLEAVE-R5).
- **R2 (the necessary-rank spectrum).** _pending_ — n\*_energy / n\*_random per capability; Δn\*.
- **R3 (create-vs-inherent, Arm 2).** _pending_ — n\* for the full-FT donor vs its rank-r truncation.
- **R4 (Arm 3).** _pending_ — which predictor (gradient-concentration / curvature / ‖ΔW‖) separates n\*.

## 4. Verdict

_(frozen §6 order applied once via `quorum_arm3` — pending.)_

## 5. Caveats

- Q ('susceptibility') is secondary and R1-caveated (its low-rank basis does not reproduce, CLEAVE R1);
  the primary is on the reproducible Σ (energy) basis.
- The positive control is a variance-direction amplification (measured on textvqa); its scale was
  searched for measurability, which biases n* toward *smaller* (a bigger effect is easier to resolve),
  not toward the primary's direction.
- Single model (PG1); the Goodfire parameter-decomposition claim enters Arm-3 verdict-level only
  (firewall). Real cross-model n* is a named successor.

## 6. Provenance

- Base `science/cleave` @ 1ce31ac; branch `science/quorum`.
- New code: `infra/pg/quorum_core.py` (+16 dry-run tests), `infra/aws_pg/jobs/{_quorum_shared,
  quorum_offline,quorum_arm0,quorum_preflight,quorum_arm1,quorum_arm2,quorum_arm3,quorum_figures}.py`.
- 6 pre-freeze amendments (A-QUORUM-1..6), each recorded in the journal before the number it affects.
