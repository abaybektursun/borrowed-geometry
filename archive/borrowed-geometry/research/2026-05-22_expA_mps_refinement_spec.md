# Experiment A — MPS-regularized refinement of smolvla_libero (2026-05-22)

## One-line goal

Test whether Gram-matrix manifold preservation (MPS-Tuning, ICLR 2026) prevents the catastrophic forgetting that broke [E5b] LoRA refinement, by adding a preservation term that anchors the tuned policy to the frozen policy's representation geometry.

## Why this matters

[PIV-6] re-scoped away from competitive VLA because every fine-tune destroyed the baseline ([E5b] LoRA → 0%, [R49-R58] magnitude attenuation). Every one of those was "all sculpt, no preserve." MPS-Tuning is the missing preserve term. If MPS-regularized refinement preserves the ~60% baseline where plain LoRA broke it, then "refinement is dead" downgrades to "preserve-free refinement is dead" — a weaker, recoverable claim that reopens the main mission.

This is the single highest-leverage experiment available: ~$70 to decide whether [E5b]'s kill was real or a methodology artifact.

## Source method

**Paper**: Chen, Zhu, Li, Yu, Zhang, Wang. *Preserve and Sculpt: Manifold-Aligned Fine-tuning of Vision-Language Models for Few-Shot Learning*. arXiv:2508.12877, ICLR 2026.

**Code**: https://github.com/kaderxon/MPS-Tuning (GPL-3.0)
- `trainers/MPS_Tuning_raw.py` — original research implementation
- `trainers/MPS_Tuning_Claude_refined.py` — cleaned variant (authors' note: not comprehensively benchmarked)
- `trainers/supcon_wtext.py` — supervised-contrastive sculpt term (we DROP this)
- Built on CoOp framework + Dassl.pytorch. Requires a dual-view dataset patch (we DON'T need it — see below).

**License note (must decide before any release)**: the repo is GPL-3.0. We will NOT vendor their code. We reimplement the MAR loss from the published equations + our own architecture hooks. The mathematical method is not copyrightable; the specific code is. A clean-room reimplementation keeps our codebase license-independent. If we ever copy their files, our release must be GPL-3.0. Flag to user before publishing.

## What we keep from MPS, what we drop, and why

MPS-Tuning's total loss (their `MPS_Tuning_raw.py`):
```
loss = ce_loss + (similarity_loss + feat_sim_loss) * con_alpha + supcon_loss * 0.1
```

| MPS term | Role | Our decision |
|---|---|---|
| `ce_loss` (classification) | task / sculpt | REPLACE with smolvla's native BC action loss (flow-matching) |
| `similarity_loss` (token-level Gram L1) | preserve (local geometry) | KEEP — this is the anti-forgetting term |
| `feat_sim_loss` (batch-level Gram L1) | preserve (global geometry) | KEEP |
| `supcon_loss` (supervised contrastive) | sculpt for few-shot classes | DROP — classification-specific; our sculpt IS the BC loss |
| dual-view augmentation (`img`, `img1`) | feeds supcon | DROP — only needed for supcon |

Result — our adapted loss:
```
loss = bc_loss + lambda_preserve * (token_gram_l1 + batch_gram_l1)
```

This is a principled subset: keep the transferable half (manifold preservation, task-agnostic), drop the task-specific half (contrastive sculpt for image classes). The preservation term is exactly what addresses our forgetting problem.

## Exact loss math (from paper + verified against their code)

Features L2-normalized. Two Gram scales, each compared between **frozen** smolvla_libero and **LoRA-tuned** smolvla_libero on the **same** batch.

**Global (batch-level), Gram is [N, N]:**
```
z_i   = L2_normalize(pooled_feature_i)             # one vector per sample
S_ij  = <z_i, z_j>           (frozen)
S'_ij = <z'_i, z'_j>         (tuned)
L_global = (1/N^2) * sum_ij |S_ij - S'_ij|         # L1
```

**Local (token-level), Gram is [N, M, M]:**
```
t_ik  = L2_normalize(token_k of sample i)
Sin_i,kl  = <t_ik, t_il>     (frozen)
Sin'_i,kl = <t'_ik, t'_il>   (tuned)
L_local = (1/N) * sum_i (1/M^2) * sum_kl |Sin_i,kl - Sin'_i,kl|   # L1
```

**Total:**
```
L = L_BC + lambda_preserve * (L_global + L_local)
```

**Gromov-Wasserstein grounding (Theorem 1 in paper)**: `GW_p(mu,nu)^p <= (1/N^2) sum_ij |S_ij - S'_ij|^p`. The Gram-L1 preserve term is an upper bound on the p-order Gromov-Wasserstein distance between frozen and tuned manifolds. Minimizing it bounds geometric distortion. This is the theoretical reason it should prevent forgetting where unconstrained LoRA does not.

## Reference implementation (clean-room, our own code)

```python
import torch
import torch.nn.functional as F

def gram_global(z):
    # z: [N, d] pooled feature, one per sample
    z = F.normalize(z, dim=-1)
    return z @ z.transpose(0, 1)              # [N, N]

def gram_local(tok):
    # tok: [N, M, d] per-sample token features
    tok = F.normalize(tok, dim=-1)
    return torch.matmul(tok, tok.transpose(1, 2))   # [N, M, M]

def mar_preserve_loss(pooled_frozen, pooled_tuned, tok_frozen, tok_tuned):
    L_global = F.l1_loss(gram_global(pooled_frozen), gram_global(pooled_tuned))
    L_local  = F.l1_loss(gram_local(tok_frozen),     gram_local(tok_tuned))
    return L_global + L_local

# training step:
# frozen reference (no grad) — a second, frozen copy of smolvla_libero
with torch.no_grad():
    pooled_f, tok_f = extract_features(frozen_policy, batch)
# tuned (LoRA) — grad flows
pooled_t, tok_t = extract_features(tuned_policy, batch)

bc_loss = tuned_policy.action_loss(batch)            # smolvla native loss
preserve = mar_preserve_loss(pooled_f, pooled_t, tok_f, tok_t)
loss = bc_loss + lambda_preserve * preserve
```

`extract_features` returns the pooled feature (one per sample, for global Gram) and the token sequence (for local Gram) at the chosen layer. The frozen and tuned forwards run on the identical batch.

Memory: two ~450M-param copies in memory (frozen no-grad + tuned). ~900M params, fine on any modern GPU; frozen carries no optimizer state.

## PRE-FLIGHT (gate before any training)

**P0. Confirm smolvla architecture + Gram hook points.** Do NOT assume. Inspect the smolvla code and confirm:
- Where the VLM produces the pooled feature feeding the action expert (this is the global-Gram source — the layer where [E5]/[R51A] forgetting manifested at the action interface).
- The token sequence at that same layer (local-Gram source).
- That smolvla's native action loss is exposed cleanly (flow-matching; do NOT reimplement it — call theirs).
- Default Gram layer: action-expert input (pooled VLM output). If ambiguous, sweep {VLM penultimate, action-expert input} in a cheap pilot.

Output of P0: confirmed feature-extraction function `extract_features(policy, batch) -> (pooled[N,d], tokens[N,M,d])`.

## EXPERIMENT — 3 arms + λ sweep

All arms: LoRA on smolvla_libero, 2-cam adapter + baked stats (per [R47]), 18K-chunk cache, LIBERO-Spatial. Match [E5b]'s LoRA config exactly (r=16, lr per [E5b]) so Arm 1 reproduces the break.

| Arm | Loss | Expectation | Purpose |
|---|---|---|---|
| 0. Positive control | none (raw smolvla_libero) | ≥55% | [V34] harness validation |
| 1. Reproduce [E5b] | bc_loss only | broke before (0%) | confirm break reproduces |
| 2. MPS | bc_loss + λ·preserve | ≥55% if MPS works | the test |

Arm 2 λ sweep: `lambda_preserve ∈ {0.5, 2.0, 10.0}`. MPS paper uses 0.5-2.0; we add 10.0 because our forgetting is severe and may need a stronger anchor. Three sub-runs.

The ONLY difference between Arm 1 and Arm 2 is the preserve term. Clean ablation: any Arm2 > Arm1 gap is attributable to manifold preservation.

Eval: LIBERO-Spatial 10 tasks × 10 episodes = 100 episodes via the validated [R47] harness (`make_pre_post_processors` + 2-cam adapter, replan=5, settle=10).

## AUDITS (mandatory, in order)

**[V34] positive control FIRST.** Arm 0 must hit ≥55% before any treated arm is trusted. If raw smolvla_libero <55% through the harness, the harness is broken — fix before proceeding.

**[V19-P6] shuffle test on the preserve term BEFORE Arm 2 full run.** Critical — this is the check our entire painful history demands. Compute preserve loss normally, then shuffle the frozen features across the batch and recompute:
```python
perm = torch.randperm(N)
L_real = mar_preserve_loss(pooled_f,        pooled_t, tok_f,        tok_t)
L_shuf = mar_preserve_loss(pooled_f[perm],  pooled_t, tok_f[perm],  tok_t)
# PASS if L_shuf >> L_real (preserve term is structured, non-trivial)
# FAIL if L_shuf ≈ L_real (term is decorative — same failure class as [V35])
```
Expectation: PASS. The batch-level Gram `S_ij = <z_i, z_j>` encodes sample-to-sample correspondence; shuffling the frozen reference breaks it, so the tuned model cannot match → L_shuf should spike. If it doesn't, STOP — the preserve term is not doing what we think and Arm 2 is uninformative. Cost: $5, runs without training.

**[V19-P5] per-dim output range on Arm 1 and Arm 2.** This is the exact check that caught [E5] rotation-dim collapse. MPS should PREVENT the collapse — so this audit doubles as mechanism confirmation. Report per-dim std(output)/std(cache) for both arms. Hypothesis: Arm 1 shows rotation collapse (ratio <0.3), Arm 2 preserves it (ratio ≥0.7).

## PRE-REGISTERED DECISION MATRIX

```
Arm 0 (control):
  <55% → harness broken. Fix before anything. Do not interpret other arms.
  ≥55% → proceed.

Shuffle test (V19-P6):
  L_shuf ≈ L_real → preserve term trivial. STOP. Re-derive Gram hook (likely wrong layer / not normalized).
  L_shuf >> L_real → preserve term genuine. Proceed to Arm 2 full.

Arm 1 vs Arm 2 (best λ) on sim:
  Arm2 ≥55% AND Arm1 <40% → MPS PRESERVATION WORKS. Forgetting was the wall.
                             "Refinement dead" downgrades to "preserve-free refinement dead."
                             MISSION REOPENS. Scale up: bigger task delta, then improvement attempt.
  Arm2 ≈ Arm1 (both <40%)  → MPS does not rescue. Forgetting is not the (only) wall.
                             Likely the [E9] from-scratch cache barrier also applies to refinement.
                             Stay re-scoped; fold negative result into the post (mode #1 "fix" doesn't transfer to VLA).
  Arm2 >63% (beats baseline) → MPS not only preserves but improves. Strong result.
                             Immediate follow-up: does it generalize to held-out LIBERO suites?
  Arm1 ≥55% (no break)      → could NOT reproduce [E5b]. Confound between this run and [E5b]
                             (config drift). Diff the two configs before interpreting.

Per-dim audit (V19-P5):
  Arm2 preserves rotation std where Arm1 collapses it → mechanism confirmed (preservation acts on the
                             dims that forget). Strengthens whichever sim outcome above.
```

## COST

| Step | Cap |
|---|---:|
| P0 architecture confirmation | $0 (code reading) + $5 feature-extraction smoke |
| Arm 0 positive control | $5 (eval only, cached) |
| Shuffle test | $5 (no training) |
| Arm 1 reproduce [E5b] | $15 |
| Arm 2 MPS × 3 λ | $45 |
| **Total** | **~$75** |

Reserve untouched. If Arm 2 reopens the mission, the follow-up scale-up is separately budgeted.

## RISKS specific to the novelty

MPS-Tuning was designed for CLIP few-shot **image classification** (discrete classes, contrastive structure). We apply it to **VLA action regression** (continuous outputs, temporal structure). The transfer is plausible but unproven:

1. **The preserve term is task-agnostic** (it only constrains representation geometry, regardless of downstream task), so it SHOULD transfer. This is the principled bet.
2. **Temporal structure**: CLIP frames are i.i.d.; robot frames have temporal correlation. Per-frame Gram may miss the trajectory manifold. If Arm 2 partially works, a temporal extension (Gram over a window of frames) is the natural follow-up — but do NOT add it in the first test. One variable at a time.
3. **Over-constraint**: too-high λ may freeze the policy so it cannot adapt at all (pure preserve, no sculpt). The λ sweep covers this; if λ=10 freezes and λ=0.5 breaks, the useful regime is between.
4. **Wrong Gram layer**: if features are pooled at the wrong layer, preservation anchors the wrong manifold. P0 + the per-dim audit mitigate; a layer sweep is the fallback.
5. **[E9] confound**: refinement of an already-working policy (this experiment) is a DIFFERENT regime from from-scratch training ([E9] cache wall). This experiment is valid despite [E9] because smolvla_libero already encodes the policy; we're preventing its destruction, not learning it from 18K chunks. State this explicitly when interpreting.

## SEQUENCING

```
1. P0: confirm architecture + extract_features (code read + $5 smoke)
2. Arm 0: positive control ($5) — gate
3. Shuffle test ($5) — gate
4. Arm 1: reproduce [E5b] break ($15)
5. Arm 2: MPS λ-sweep ($45)
6. Per-dim audit on Arm 1 + best Arm 2
7. Interpret via decision matrix
```

Gates 2 and 3 must pass before spending on Arm 2. If either fails, stop and fix — do not burn the $45.

## PROCESS DISCIPLINE

- Clean-room reimplementation of MAR loss; do not vendor GPL-3.0 code.
- Modal/remote compute only; never local Mac.
- Commit specific files; never `git add -A`.
- No try/except hiding failures.
- Log to `research/2026-05-22_expA_log.md` (create on first run).
- Baselines via `docs/BASELINES.md` if quoted; cite commit SHA.

## OPEN QUESTION FOR USER

None blocking. P0 resolves the only architectural unknown by reading the smolvla code. Kick off when ready.
