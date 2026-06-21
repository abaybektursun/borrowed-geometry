# Functional Head-Ablation Map — REPORT

**Spec:** `research/2026-05-27_head_ablation_map_spec.md`
**Run:** B200 (sm_100), torch 2.12.0/cu130. Forward-only (no backward/optimizer).
Branch `exp/head-ablation-map` (off `exp/destroy-direction`). n_states = 10,000.

## Verdict (pre-registered §1 rule, applied without reinterpretation)

**DECOUPLED** — the §4 supervised dual-measurement protocol does **not** capture
OGBench control structure. Negative result; redirects mechanism work.

Triggered by: cube named head **L26.28 not in top quartile** (rank 17/32) **and
Spearman ρ ≈ 0** vs the supervised binary-copy ranking (ρ = −0.055).

## Per-task (the contrast IS the result — not averaged)

| task | slice | PR | named L26.28 | ρ vs supervised (copy) | ρ vs rollout (m1a) | top heads |
|------|-------|-----|------|------|------|------|
| cube  | L26 | **29.96/32** (0.94) | z=0.04, rank 17 | **−0.055** | 0.36 | L26.1, L26.0, L26.18 |
| scene | L24 | **30.20/32** (0.94) | n/a (not in slice) | n/a | n/a | L24.16, L24.29, L24.4 |

- **Both tasks are diffuse** (PR ≈ 0.94 of n_heads). The hypothesized contrast
  (cube *crystallized* / scene *broader-manifold*) did **not** appear: OGBench
  single-step control is distributed across all 32 heads in **both**.
- The text-identified crystallized head **L26.28 is middling for control**
  (z = 0.04, rank 17/32) — it does not stand out (F1).
- Each task has exactly one *non-named* head just above +2σ (cube L26.1 z=2.58;
  scene L24.16 z=2.99) — a slight peak on an otherwise flat profile, not localization.

## Key dissociation (important caveat to the negative result)

L26.28 **crashes closed-loop rollout** success (fig17/m1a: 63% → 10% when
ablated) yet has **average single-step policy divergence** here (z=0.04). The
metric matters: this probe measures open-loop `||Δπ||` per step; rollout
importance compounds over 1000 steps. ρ_rollout = 0.36 (forward divergence
*partially* tracks closed-loop importance) vs ρ_supervised = −0.055 (text ranking
does not). So the decoupling is specifically **(forward single-step control) ↔
(supervised text ranking)** — not a claim that L26.28 is irrelevant to control.

## Norm-confound check (§6.5)

Spearman(imp, head-output-norm): cube 0.39, scene 0.09 — mild, not collinear.
Importance is not a pure output-norm artifact. (And DECOUPLED makes no
localization claim, so no positive result rests on this.)

## Gate / calibration status

- **GATE S1 (forward-only):** PASS — no backward/optimizer/training loop.
- **GATE S2 (PR/z/Spearman):** PASS — match hand-computed on the 2-head toy.
- **GATE S3 (HARD):** PASS both tasks — no-op imp = 0.0 (deterministic forward);
  ablate-all (cube 2.12, scene 2.15) ≫ max single head (cube 0.26, scene 0.28).

## Deviations from spec (documented)

- **Shared layer.** The spec assumes `common.py` + `modal_diagnostics.py`; the
  destroy-direction probe shipped as `destroy_direction.py` + `modal_destroy.py`.
  Created `src/diagnostics/common.py` (the intended shared layer, generalized
  over layer/checkpoint) and `infra/modal_diagnostics.py` reusing the SAME image
  (Modal reuses the cached build — no new image).
- **Analysis is local.** imp[h] computed on B200 → raw.npz; PR/z/Spearman/verdict
  computed locally (`scripts/plot_head_ablation.py`) because the §4 ranking files
  are local. Spearman sources: supervised = `results/head_ablation/copy_s42.json`
  (binary-copy bit-err @len120, L26); rollout = `results/m1a/` (fig17 L26).
- **Checkpoints:** cube = L26 s1337 (the m1a/fig17 ranking source, best 88%);
  scene = L24 s42 (SOTA scene). Single seed each — seed-stability (F5) not run.
- Only **L26.28** of the named heads {L26.28, L27.28, L27.2, L27.3} is in any
  tested slice (cube=L26 single-layer; L27 heads need an L27 checkpoint).

## Implication

The supervised-proxy head-identification (English/binary-copy) does **not**
localize OGBench control; control rides a **broad distributed manifold** in both
cube and scene. This corroborates the broader-manifold framing (paper §4.5) for
the control regime and complements the destroy-direction finding: not only does
the converged control gradient fight the geometry, the control-relevant structure
is not the crystallized text heads. Mechanism work should target distributed /
population structure, not single named heads, for control.

## Cost

Preflight + one cube smoke + one full (cube+scene, n=10k) on B200, each a few
minutes, image + OGBench data cached. Well under the $10 ceiling.
