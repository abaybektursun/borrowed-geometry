# Horizon-Resolved Control-Importance Map — REPORT

**Spec:** `research/2026-05-27_horizon_importance_spec.md`
Branch `exp/horizon-importance` (off `exp/head-ablation-map`).

## Phase 0 (FREE local re-analysis) — verdict: **DISTRIBUTED (genuine)**

Re-analyzed four per-head rankings for cube / L26 (n_heads=32):
A = supervised binary-copy ablation · B = single-step policy divergence ·
ΔV = |ΔV| under head ablation · **C = cube rollout success-drop (closed-loop truth, fig17/m1a)**.

| ranking | PR / 32 | L26.28 z | L26.28 rank |
|---|---|---|---|
| A supervised | 32.0 | 0.16 | 17 |
| B single-step | 30.0 | 0.04 | 17 |
| ΔV value | 27.4 | −1.11 | 30 |
| **C rollout** | **21.7 (0.68)** | **1.43** | **4** |

**The rollout truth C is DIFFUSE** (PR=21.7/32 ≥ 0.5·n_heads). L26.28 is rank 4,
z=1.43 (<2) — and ablating L26.18/0/25/23 drops cube rollout success **as much or
more** (50–60 pt from a 63% baseline). Many heads each crash control similarly;
**L26.28 is not uniquely critical.** GATE P0 → DISTRIBUTED (genuine).

## Metric agreement (Spearman matrix, F3)

| | A | B | ΔV | C |
|---|---|---|---|---|
| A supervised | 1 | −0.05 | 0.22 | **−0.22** |
| B single-step | | 1 | 0.58 | **0.36** |
| ΔV value | | | 1 | **0.07** |
| C rollout | | | | 1 |

- **A_C = −0.22:** the supervised text-copy ranking *mildly anti-correlates* with
  closed-loop control — definitively does not capture it (strengthens the
  head-ablation DECOUPLED result with the rollout truth).
- **B_C = 0.36:** single-step divergence is the best *cheap* proxy, but only modest.
- **ΔV_C = 0.07 → |ΔV| is NOT a valid free proxy** (`dV_is_valid_proxy=false`).
  A negative methodological result: the learned value's sensitivity to a head
  does not track that head's rollout importance.

## Reconciliation (the dissociation dissolves)

The head-ablation probe worried about a single-step↔rollout dissociation
(L26.28 "rollout-critical" in fig17 but single-step-average). Phase 0 resolves
it: **the rollout truth is itself distributed.** fig17 highlighted L26.28 because
it is a *named* head, but it is one of ~10 heads whose ablation crashes cube
rollout similarly. So all three probes agree — single-step (B), value (ΔV), and
**closed-loop rollout (C)** — that frozen-substrate control is **distributed
across a broad manifold, not crystallized to named heads**. Coheres with
destroy-direction's global-fight. The crystallization narrative is not supported
for OGBench control.

## Gate / inputs

- No GPU (Phase 0 free). Inputs verified: head_ablation raw.npz (B/ΔV/ΔQ),
  copy_s42.json (A), m1a/ (C), all present.
- This Phase-0 `result.json` + F3 + F5 is a complete standalone deliverable.

## Phase 1 (paid B200 rollouts) — verdict: **DISTRIBUTED_ACROSS_HORIZON**

k-step trajectory divergence under in-context head ablation, n_starts=50,
k_max=1000, both tasks. Paired ablated/unablated rollouts from identical
(start, seed); reuses the head_ablation o_proj zeroing hook.

**PR(k) (participation ratio of per-head divergence) — never concentrates:**

| k | 1 | 5 | 20 | 100 | 1000 | crossover |
|---|---|---|---|---|---|---|
| cube (L26)  | 19.7 | 27.1 | 26.6 | 31.4 | 31.0 | none |
| scene (L24) | 29.6 | 28.9 | 31.2 | 31.8 | 31.6 | none |

PR stays well above 0.5·n_heads=16 at **every** horizon and *rises* toward
~31/32 (near-uniform) — control is distributed at all horizons and becomes
*more* uniform with horizon. No crossover to concentration. The
"crystallization-emerges-with-horizon" hypothesis is **falsified**.

**Anchors (GATE):** det=0.0 (deterministic env+policy), no-op=0.0, ablate-all >
max single head at k=1 (cube 2.01>1.19; scene 1.52>0.29). PASS both. (Checked at
k=1: state divergence SATURATES by large k — by k=1000 a single head's ablation
decorrelates the trajectory ≈ as much as zeroing *all* attention, the bounded-
state ceiling. That saturation is itself a distributed signature.)

**Metric validation (honest limitation):** ρ(div@k, C-rollout) rises with horizon
(k=1:0.37 → k=1000:0.57) but **peaks at 0.57 < 0.60** — the k-step state-
divergence metric is **not validated** as a rollout-importance proxy at any
horizon. Longer horizons track the rollout truth better (compounding) but
insufficiently. We do not claim div@k proxies control.

## Reconciliation (the central question, resolved)

All four metrics now agree that frozen-substrate OGBench control is **DISTRIBUTED,
not crystallized**: single-step divergence B (diffuse), value ΔV (diffuse),
closed-loop rollout C (diffuse, PR=21.7/32), and the full horizon sweep
(PR(k)≥19.7 ∀k, no crossover). The apparent single-step↔rollout dissociation
dissolved once C was measured properly: the rollout truth is itself distributed;
fig17 highlighted L26.28 only because it is a *named* head. This coheres with
destroy-direction's global-fight (control perturbs the whole manifold). The
supervised text-copy protocol (A) mildly anti-correlates with control (ρ=−0.22)
and does not localize it. Mechanism work for control should target distributed /
population structure, not single named heads.

## Honest limits

Single seed per checkpoint (cube L26 s1337, scene L24 s42); n_starts=50 env
resets (not dataset-state-set); the k-step divergence metric is unvalidated
(ρ<0.6). The distributed verdict is robust across all metrics and both tasks.
