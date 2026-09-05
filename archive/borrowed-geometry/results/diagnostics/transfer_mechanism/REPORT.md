# Transfer Mechanism: what does pretrained organize that random doesn't? — REPORT

**Spec:** `research/2026-05-28_transfer_mechanism_spec.md`
**Run:** B200, torch 2.12.0/cu130. Branch `exp/transfer-mechanism`. **Forward-only**,
**linear ridge probes** (λ=1000, held-out-selected). N=8000 shared cube states; 3
substrates through ONE fixed shared input projection P (Guardrail 4); + the 5
pretrained seed-checkpoints (own trained interface) for the variance leg.

## Verdict: **NULL**

The pretrained substrate does **not** make derived control quantities linearly
accessible beyond random/shuffled. The +59pt transfer is **not** explained by
linear value-organization.

## The double dissociation does NOT hold (F1)

`gap = R²(pretrained) − R²(random)`, with shuffled as the third reference:

| target (control) | pretrained | random | shuffled | **gap** |
|---|---|---|---|---|
| RTG *(primary)* | 0.04 | 0.03 | 0.04 | **+0.01** |
| steps_to_end | 0.11 | 0.09 | 0.11 | +0.01 |
| goal_n_in_place | 0.51 | 0.47 | 0.49 | +0.04 |
| goal_dist_sum | 0.70 | 0.66 | 0.68 | +0.04 |

| target (trivial) | pretrained | random | shuffled | gap |
|---|---|---|---|---|
| joint_vel | 0.98 | 0.98 | 0.98 | +0.00 |
| joint_pos | 0.98 | 0.98 | 0.98 | +0.00 |
| raw_cube_pos | 0.98 | 0.98 | 0.98 | +0.00 |

**Every control gap is < 0.1** (rule → NULL). RTG barely decodes from *any*
substrate (R²≈0.04 — even pretrained does not linearize return-to-go). The
goal-distance quantities decode moderately (0.66–0.70) but **equally from random
and shuffled**: any substrate's random nonlinearity exposes smooth functions of the
(passthrough) cube positions just as well — pretrained provides nothing special.

## Anchors (GATE S3) PASS

Trivial features decode from **all 3** substrates (joint_vel R²=0.98 each — the
probe-6 passthrough confirmation, F4); shuffle-state null = **−0.017 ≈ 0** (no
leakage). JL-256 local cross-check reproduces the no-advantage finding (e.g.
goal_n_in_place pretrained 0.36 vs random 0.38).

## Variance leg — control decodability does NOT track success (F3)

Per-seed control-quantity R² from each seed's **own trained interface**: flat or
*inverted* vs the 24–96% success. goal_dist_sum 0.88–0.90 across all seeds (lowest-
success s99 is highest, 0.90); goal_n_in_place ρ(R², success) = **−0.40**; RTG ≈ 0
for every seed. The borrowed-geometry-as-value-organization story fails the
variance test too — from the actual operating interfaces, not just the fixed P.

## Reconciling the 7-probe arc

1–4 (destroy/head/horizon/fragility): control is distributed, direction-specific,
low-rank, not fragile. 5 (convergence): per-seed subspaces DIVERGENT-in-H. 6
(decode): same task-info interface-invariantly, but it decodes **joint-velocity**
(a raw input feature). **This probe** shows that shared encoding is **trivial
passthrough** — joint_vel decodes equally from random and shuffled substrates — and
pretrained does **not** linearize the *derived* control quantities (RTG, goal-
reaching) that would require computation. So the borrowed geometry is **not** linear
value-organization, and the **+59pt transfer remains mechanistically open at the
linear level**.

## Next program (pre-registered, §1 NULL branch)

The mechanism is **not linearly-readable value structure**. Escalate to:
(a) **nonlinear / representational-geometry** tests with matched-capacity probes
across substrates (does pretrained organize control structure *nonlinearly* that
random can't?); and/or (b) the **dynamics/optimization** hypothesis — pretrained
weights may give a better *training* landscape (conditioning, features-as-init),
not a better linear *readout*. The +59pt may be an optimization effect, not a
representational one.

## Honest limits

- **Linear probe only** — by design (the hypothesis was that pretraining
  *linearizes* control structure; that is rejected). A nonlinear computation that
  is *not* linearized would be missed → exactly the §1 NULL→escalate path.
- **Fixed shared P + mean-pool** for the substrate comparison (Guardrail 4: the
  same interface for all three is what makes it fair). A skeptic could argue
  pretrained needs its *trained* interface — but the variance leg used the trained
  interfaces and still found control-R² flat/inverted vs success, corroborating NULL.
- Single layer (L26) + single task (cube-double); 5 seeds; RTG is noisy (data-policy
  return). NC1 `random` uses `attention_scaling=1.0` (near-one-hot attention caveat);
  `shuffled` is a cleaner null and agrees throughout.
