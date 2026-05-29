# Pre-registration: OGBench IQL + frozen Gemma on cube-double-play

**Date**: 2026-04-28
**Branch**: `research/ogbench-april-2026`
**Worktree**: `../ntm-frozen-gemma-ogbench`
**Owner**: ab@abay.tech (Agent 4)
**Targets paper §**: Borrowed Geometry — beyond named attention circuits

---

## 1. Why this PR exists

Phase 1 (DT-MSE on antmaze-medium-navigate-singletask) failed cleanly: 0% success at iter 100K. Post-mortem dataset probe identified the cause: the OGBench navigate dataset is mostly unsuccessful expert demos (median trajectory RTG = -494 of -1000-step max). DT-MSE imitates that failure. Reference baselines that succeed (HIQL/CRL/GCIQL) all use *value bootstrap* + *goal relabeling* — exactly what DT lacks.

This PR applies the **right method** for the failure mode: **IQL** (value bootstrap + expectile regression + AWR). And it tests the **right paper question** for the Borrowed Geometry expansion: does frozen Gemma's *representational geometry* (beyond named attention circuits) carry inductive bias useful for offline value learning?

---

## 2. Pre-flight

**Reference baselines** (state-based, OGBench paper Table 2, arXiv:2410.20092v1):

cube-double-play-singletask state-based:

| method | success |
|---|---|
| GCBC | 1% |
| GCIVL | 36% |
| **GCIQL** | **40%** ← best non-hierarchical |
| QRL | 1% |
| CRL | 10% |
| HIQL | 6% |

GCIQL@40% is the headline target. Beating it = paper result.

**Dataset stats** (from `infra/dataset_probe.py` run earlier):

```
n_transitions   1,001,000     n_trajectories   2,000
state_dim       37            action_dim       5
reward          {-2, -1, 0}   reward_mean      -0.949
RTG q50         -970          RTG q90          -192
RTG q99         -18           RTG max          0
```

Heavy-tailed unsuccessful trajectories (q50 = -970), but successful ones do exist (q99 = -18). IQL's expectile regression is built for exactly this.

**Substrate**: 1L_24 (Gemma 4 31B layer 24, ~488M frozen) — winning compression slice from the parallel walker2d-compress work (1L_24 = 78.43 norm n=2 on Walker2d, +2.25 vs 6L baseline).

---

## 3. Method

**Architecture** (mirrors OGBench `gciql.py` reference impl, with frozen-Gemma encoder substituted for MLP encoder):

```
input              state[B,37]  goal[B,2]  action[B,5]
                     │            │           │
                     ▼            ▼           ▼
                   linear(37→H) linear(2→H) linear(5→H)        # H = Gemma hidden = 5376
                     │            │           │
                     └─── pos_embed + LN + InputStatsMatcher ──┐
                                                                ▼
                                            frozen Gemma L24 (488M, bf16, no grad)
                                                                │
                                                                ▼
                                                        last-token pool
                                                                │
                                                                ▼ φ ∈ R^5376
                                                                │
                          ┌─────────────────────────────────────┼─────────────┐
                          ▼                                     ▼             ▼
                    V_head MLP(φ→1)                    Q_head MLP(φ→1)   π_head MLP(φ→2A)
                                                       (×2 for double Q)  (Gaussian)
```

Three per-head encoders (V, Q, π) share the SAME frozen Gemma backbone but have independent linear projections + position embeddings + LayerNorms. This mirrors gciql.py's three GCEncoder instances. Per training step: 4 Gemma forwards (V on (s,g), Q on (s,a,g), Q_target on (s,a,g) for V_target, V on (s',g) for critic target). At ctx=2-3 tokens and B=1024 on B200, each forward ≈ 30-50ms.

**Losses**:
- `value_loss = mean(weight · (Q_target - V)²)`, `weight = expectile (if Q-V>0) else 1-expectile`. expectile = 0.9.
- `critic_loss = mean((Q1 - target)² + (Q2 - target)²)`, `target = r + γ · masks · V(s', g)`. γ = 0.99.
- `actor_loss = -mean(exp(α·(Q-V)) · log π(a|s,g))`. α = 3.0 (AWR temperature).
- soft target update for Q1/Q2 with τ = 0.005.

Standard IQL. The novel piece is ONLY the encoder.

---

## 4. Hypotheses (binding decision rules)

n=1 spike, s=42, 100K iters. Best-checkpoint protocol per `CLAUDE.md`.

- **H1a — Borrowed Geometry beats GCIQL**: best-success ≥ **45%** (GCIQL@40% + 5pts margin).
  - PASS: frozen Gemma representation + IQL beats SOTA non-hierarchical baseline. Paper claim: "frozen pretrained text representational geometry transfers to offline GCRL value learning beyond Walker2d-medium."
  - FAIL but ≥ 25%: clear positive transfer (well above GCBC@1%, GCIVL@36%-ish, CRL@10%); narrower paper claim.
  - 10-25%: partial signal; investigate failure modes.
  - <10%: substrate doesn't help offline GCRL value learning either; clean negative for the value-based half of the story.

- **H1b — beats DT-MSE Phase 1 floor**: best-success ≥ 5% (i.e. ANY non-trivial above the DT-MSE 0% floor).
  - PASS: confirms data quality is NOT the only failure — method matters.
  - FAIL: data quality dominates; value-based + frozen-Gemma still fails.

---

## 5. Execution

### Server

Modal `ntm-frozen-gemma-ogbench` deployed app. GPU fallback list `["B200", "H100", "H200", "A100-80GB"]`.

### Code

- `src/agents/gemma_iql.py` — IQL agent with shared frozen Gemma backbone + V/Q/π heads. ✅ written
- `src/tasks/ogbench_iql_dataset.py` — single-transition (s, a, r, s', g, mask) dataset. ✅ written
- `src/train_iql_ogbench.py` — training loop with eval rollouts. ✅ written
- `infra/modal_app.py` — add `train_iql` Modal function. PENDING
- `configs/phase1__E0_cube_double_iql_1L24__s42.yaml`. PENDING

### Cost estimate

100K iters × 4 Gemma forwards/step × ~40ms/forward ≈ 16,000s = 4.4h on B200.
Eval overhead 10 × 50 ep × ~400 steps ≈ ~30 min total.
Wall ≈ 5h. B200 at $6.25/hr ≈ **$31**. Removes self-cap per user direction.

### Logs

- `logs/ogbench/E0_cube_double_iql_1L24_s42.log` (Modal stdout)
- `runs/{run_id}/` artifacts (config, meta, metrics, best_eval, cost, ckpts, mechanism_snapshot)
- Append-only progress: `research/2026-04-28_ogbench_iql_cube_double_log.md`

---

## 6. Phase 2 conditional plan

If H1b PASSES (any non-trivial signal above DT floor):

- **Phase 2-iql**: ES circuit-ID over heads in L24 (32 heads → mask). Use the trained IQL adapter as the substrate. ES finds minimal head subset for >= 90% of full-encoder success rate. Connects to mechanism analysis (Borrowed Geometry: which sub-network of L24 carries the value-learning signal?).

If H1a PASSES (beats GCIQL@40% by ≥5pts):

- Phase 1b: n=3 multi-seed confirmation
- Phase 3: cross-task transfer — apply same IQL+Gemma to scene-play, antmaze-large

If H1b FAILS:

- Document; explore whether ES-as-training (user's expansion) gets a different result on the same task.

---

## 7. Out-of-scope (this PR)

- HER goal relabeling (not in scope; using fixed singletask goal)
- Pixel-based variants
- Multi-task (only task1)
- Random-init Gemma teacher control (deferred)
- Ablation of L24 specifically vs other layers (deferred to Phase 2 if PASS)
- ES-based training (deferred; the user wants this explored AFTER IQL result)

---

## 8. Pre-reg statement

This plan was registered before any IQL training run started. Decision rules in §4 are binding. Reporting follows best-checkpoint protocol per `CLAUDE.md`.

Failure of H1a/H1b is a paper outcome too: it would narrow the Borrowed Geometry claim to *attention-circuit-specific* (not encoder-level) transfer.

n=1 limitation acknowledged.

Author: ab@abay.tech (Agent 4), 2026-04-28.
