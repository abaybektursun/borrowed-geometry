# Control-Subspace Decode: same computation or different? — REPORT

**Spec:** `research/2026-05-28_control_subspace_decode_spec.md`
**Run:** B200, torch 2.12.0/cu130. Branch `exp/control-decode`. **Forward-only** (no
rollouts, no backward, no training) — reuses the saved per-seed `U_s` from the
convergence probe. N=8000 shared cube states, top-k=5 control dims, 5 random
subspaces for chance.

## Verdict: **SHARED-COMPUTATION**

The per-seed 5-dim control subspaces **diverge in raw H-coordinates** (convergence
probe: overlap ≈ chance) but encode the **same information about the shared
task-state**. The H-divergence was **interface reparametrization**, not different
computation.

## Interface-invariant CCA (PRIMARY)

CCA between seeds' control-projections `z_s = H_s @ U_s[:,:5]` of the *same* states:

| | value |
|---|---|
| mean control CCA (HIGH pairs) | **0.94** |
| matched-rank random-subspace chance | 0.225 → **4.2× over chance** |
| state-shuffle null | **0.020** (≈0 — state-locked) |

Rule: control CCA (0.94) ≥ 2× chance ✓, shuffle ≈ 0 ✓, R²-profile Spearman 0.80 ≥
0.5 ✓ → **SHARED-COMPUTATION**. The full CCA matrix is uniformly **0.92–0.97 for
every pair — including LOW seeds**: all five frozen-substrate seeds read the same
control-relevant task-info, regardless of success.

## What the shared computation IS (named decode, F3)

R²(variable | control z), held-out, across the 17 cube task variables: exactly one
row is bright and **identical across all seeds — `joint_vel` (R² 0.83/0.86/0.86 |
0.88/0.87 for s42/1337/101 | s99/2024)**. Everything else (joint_pos, gripper pose,
all cube positions/orientations, gripper↔cube and cube↔goal distances) decodes at
**R² < 0.1**. Profile Spearman across HIGH pairs = **0.80** (same variable ranking).

→ The borrowed geometry, at the task level, is a **5-dim subspace in which the
frozen substrate renders proprioceptive joint-velocity linearly decodable**, and
every seed's control readout reads it. (Coherent: the action is velocity commands;
the policy is most sensitive to its own joint velocity.)

## Gate / anchors

cca(A,A)=1.0; shuffle 0.020 ≈ 0; chance 0.225 (>0: H is correlated across seeds —
same substrate, same states); positive control ✓ (joint_vel R² 0.85). PASS.

## Reconciliation with the prior probes

- destroy/head/horizon/fragility → control is **distributed, direction-specific,
  low-rank, not fragile**.
- convergence (probe 5) → per-seed subspaces validated (control_rank=5) but
  **DIVERGENT in raw H** (overlap ≈ chance).
- **this probe** → that divergence was a coordinate illusion from the trained
  interface `g_s`. Interface-invariantly, the subspaces encode the **same** thing.
  The borrowed geometry **is identifiable** at the task level (joint-velocity
  decodability), positively answering the mission "what" — *with caveats below*.

## Honest limits

- **The shared computation is joint_vel-dominated; cube/goal state is NOT linearly
  decodable from the top-5** (R²<0.1). Manipulation-relevant cube info is nonlinear,
  higher-rank, or carried outside this 5-dim control subspace. "SHARED" is about
  low-level proprioceptive control, not (linearly) about object state.
- **Shared across HIGH and LOW alike** (CCA 0.92–0.97 for every pair). This shared
  encoding is therefore **not the success discriminator** — it cannot by itself
  explain the 24–96% seed variance; that comes from how the policy *uses* the info,
  not whether it reads it.
- Linear CCA / linear R² (a curved shared manifold for cube state would be missed);
  5 seeds (3 high, 2 low); single task (cube-double) + layer (L26); k=5
  (control_rank). `U_s` loaded from the convergence probe's `extract.npz` (the
  saved subspaces; the committed `raw.npz` there omitted the 110MB U_all).

## Next program (pre-registered, §1 SHARED branch)

Named feature = proprioceptive joint-velocity decodability in a 5-dim substrate
subspace. → Test whether a **RANDOM substrate lacks** this low-rank decodability
(the +59pt frozen-vs-random transfer test). Separately: since the shared encoding
is success-independent, the variance driver is a distinct question.
