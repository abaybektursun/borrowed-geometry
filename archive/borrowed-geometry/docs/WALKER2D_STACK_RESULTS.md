# Walker2d AGT-stacking on frozen Gemma — results + scope-mistake disclosure

**Branch**: `exp/walker2d-stack`
**Pre-reg**: `research/2026-04-26_walker2d_stack_prereg.md`
**Baselines**: `docs/WALKER_BASELINES.md` (regen via `python scripts/compute_walker_baselines.py`)
**Status**: Round 2 terminated early — partial data captured.

---

## ⚠ Scope mistake (read first)

Two pre-reg plans were drafted on 2026-04-26:

- `research/2026-04-26_walker2d_sota_borrowed_geom.md` — **method-stacking** (test if AGT/IPD/LSDT compound with frozen Gemma substrate)
- `research/2026-04-26_walker2d_compression_plan.md` — **substrate-shrinking** (test if frozen 2.93B can be cut to ≤500M / distilled to ≤100M without losing parity)

This PR executes the **stacking plan**. The user clarified after Round 2 launch that the *intended* direction was the **compression plan** — directly addresses §12 limit 1 reviewer objection ("you smuggled 31B and called it borrowed"). Stacking does not.

Round 2 was terminated mid-flight (~30K of 100K iters per run). Partial data preserved here for transparency. Compression work is a separate follow-up PR.

**Takeaway for future**: when a research/ dir has multiple sibling plans on the same date, confirm with user which one to execute before launching ~30 GPU-hours.

---

## What this PR contributes

Useful side-result, supplementary at best:
- §11 related work: a 2026 DT-family method (AGT) stacks on frozen Gemma at n=1 — +3.5 normalized over the 6-layer Gemma-DT baseline.
- §9 walker2d table: optional row for Gemma-AGT (79.36) above current Gemma-DT (76.18).
- Negative control: extra trainable bottleneck (GDTExtra, 78.38) ≈ AGT (79.36) — capacity adds most of the lift, advantage signal a marginal +1.

Does **not** contribute to:
- §12 limit 1 (compression-defense). Both Gemma-AGT and GDTExtra still load full 2.93B frozen at inference.
- Mechanism (§3 head/circuit story).

---

## Code added

| file | role |
|---|---|
| `src/walker2d/value_baseline.py` | MC-regression V̂(s) on offline transitions (~70K params, frozen during DT train). Initial TD-bootstrap version diverged (deadly triad), switched to MC. |
| `src/models/agt_decision_transformer.py` | Subclass `GemmaDecisionTransformer`, adds `adv_embed: Linear(1, H)`. Train mode A=(RTG−V̂)/adv_scale; eval mode A=target_advantage/adv_scale (constant). |
| `src/models/gemma_dt_extra.py` | Subclass GemmaDT, adds residual bottleneck MLP `Linear(H, b) → GELU → Linear(b, H)` after Gemma. Capacity-control. |
| `src/train_d4rl.py` | Dispatch `agt_dt` and `gemma_dt_extra` backbone types. |
| `scripts/compute_walker_baselines.py` | Best-checkpoint walker2d baselines from `runs/*/metrics.json`. D4RL schema (mean_normalized) — separate from `compute_baselines.py` which handles `per_length_err`. |
| `scripts/walker2d_overnight_queue.sh` | Watcher: wait for Round 1 tmux to exit, auto-launch Round 2. |

## Configs

- `configs/GAGT_walker2d_medium_s42.yaml` (target_advantage=1500, Round 1)
- `configs/GAGT_walker2d_medium_targadv500_s42.yaml` (Round 2)
- `configs/GAGT_walker2d_medium_targadv2500_s42.yaml` (Round 2)
- `configs/GDTExtra_walker2d_medium_s42.yaml`

All inherit `GemmaDTFast_walker2d_medium_s42.yaml` hyperparameters: lr=1e-4, batch=64, 100K iter, eval every 10K, ctx=20, target_return=5000, 10 eval episodes, compile_backbone=true, quantize_nf4=false, gemma_start=24, gemma_end=29.

---

## Results (best-checkpoint, n=1, walker2d-medium-v2)

| arch | best-norm | best_iter | n_evals seen | Δ vs GemmaDTFast s42 (75.83) |
|---|---|---|---|---|
| GemmaDTFast_walker2d s42 (baseline) | 75.83 | 20000 | 10/10 | — |
| GemmaDTFast_walker2d s1337 (baseline) | 75.63 | 80000 | 10/10 | — |
| GemmaDTFast_walker2d s2024 (baseline) | 77.10 | 60000 | 10/10 | — |
| GemmaDTFast n=3 mean | 76.18 | — | — | — |
| **GAGT_walker2d s42 (target_adv=1500)** | **79.36** | 99999 | 10/10 | **+3.53** |
| **GDTExtra_walker2d s42** (bottleneck=12) | **78.38** | 80000 | 10/10 | **+2.55** |
| GAGT_walker2d_targadv500 s42 | 73.01 | 30000 | 3/10 (terminated) | -2.82 |
| GAGT_walker2d_targadv2500 s42 | 67.03 | 30000 | 3/10 (terminated) | -8.80 |

Hypothesis tests (n=1, GemmaDTFast s42 baseline):
- **H1a PASS**: GAGT > 75.83 by +3.53 (advantage stacks on Gemma).
- **H1b PASS**: GAGT ≥ 78 (above the +1σ threshold).
- **H4 PASS**: GAGT (79.36) > GDTExtra (78.38) by +0.98 — advantage signal load-bearing *beyond* raw extra capacity (margin small, within noise at n=1).

---

## Round 1 trajectories

**GAGT v2 (target_advantage=1500, adv_scale=1000)**, 10 evals:

| iter | norm | std | ep_len |
|---|---|---|---|
| 10000 | 58.0 | 10.6 | 777 |
| 20000 | 59.7 | 10.6 | 926 |
| 30000 | 62.9 | 18.8 | 888 |
| 40000 | 62.1 | 23.6 | 823 |
| 50000 | 55.3 | 27.3 | 728 |
| 60000 | 72.1 | 8.0 | 969 |
| 70000 | 60.7 | 27.3 | 792 |
| 80000 | 77.5 | 1.2 | 1000 |
| 90000 | 77.6 | 7.4 | 975 |
| **99999** | **79.4** | 6.2 | 977 |

Late-stage convergence — best is final eval. Mid-training plateau at ~60 was misleading; final 80-99K iters jumped to 77+.

**GDTExtra (bottleneck=12)**, 10 evals:

| iter | norm | std | ep_len |
|---|---|---|---|
| 10000 | 14.3 | 19.2 | — |
| 20000 | 73.1 | 1.7 | — |
| 30000 | 66.9 | 15.0 | — |
| 40000 | 72.0 | 12.3 | 935 |
| **50000** | **78.4** | 1.2 | 1000 |
| 60000 | 68.8 | 18.4 | — |
| 70000 | 70.2 | 11.1 | 905 |
| 80000 | 78.4 | 2.5 | 999 |
| 90000 | 71.1 | 9.3 | 904 |
| 99999 | 66.9 | 19.1 | 846 |

Best at iter 50000, ties at iter 80000, late-stage decline.

---

## Round 2 partial trajectories (terminated)

**GAGT_targadv500** (lower advantage hyperparam at eval), 3 of 10 evals:

| iter | norm | std | ep_len |
|---|---|---|---|
| 10000 | 67.3 | 12.7 | 888 |
| 20000 | 57.6 | 13.3 | 804 |
| **30000** | **73.0** | 4.5 | 978 |

Trajectory tracking Round 1 t1500 closely (t1500 iter 30K=62.9 vs t500=73.0 — actually leading at iter 30K). Plausibly would have reached 78+ by iter 99K. Terminated.

**GAGT_targadv2500** (higher advantage hyperparam), 3 of 10 evals:

| iter | norm | std | ep_len |
|---|---|---|---|
| 10000 | 2.9 | 0.4 | 250 |
| 20000 | 19.3 | 5.3 | 927 |
| **30000** | **67.0** | 15.7 | 949 |

Slow start (iter 10K dead) — at training, A_train ~ N(0,1), but eval target_advantage=2.5 (after /1000 scale) is +2.5σ from train mean, near edge of train distribution. Recovery at iter 30K shows model adapts but lags behind t500/t1500. Terminated.

---

## V̂ baseline implementation note

Initial TD-bootstrap (Bellman residual) diverged: `pred_mean 0 → 4.6M over 20K iters`, classic deadly triad (function approximator + bootstrap + off-policy).

Switched to **MC regression** on observed RTG (full trajectories already in offline data, no bootstrap needed). Converged: pred_mean 1716 ≈ target 1700, RMSE ~740 vs RTG std 1107 → V̂ explains ~half the variance. Frozen during DT training.

See `src/walker2d/value_baseline.py:_compute_rtg`.

---

## AGT scaling fix mid-Round-1

V1 of `AGTDecisionTransformer` computed `A_eval = RTG_eval - V̂(s)` directly. With `target_return=5000, V̂≈1700`, eval A ≈ 3300, far outside the train A distribution (A_train ~ N(0, σ≈1000)). Plus magnitude: A_eval=3000 vs state_embed=O(1) swamped the state token.

Result: GAGT v1 evals at iter 10K=−0.3, iter 20K=−0.3 (dead, ep_len=58).

Fix (committed in `64e7e17`): scale advantage by `adv_scale=1000`, branch on `self.training` to switch between `A=(RTG−V̂)/scale` (train) and `A=target_advantage/scale` (eval, fixed hyperparam).

GAGT v2 with fix → final 79.4 (iter 99999).

---

## Compute spent

- V̂ pretrain (×2: TD divergent + MC): ~30 min
- GAGT v1 (broken, advantage-swamped state): ~3.5 h
- Round 1 GAGT v2 + GDTExtra concurrent on L40S: ~17 h
- Round 2 GAGT_targadv500 + GAGT_targadv2500 concurrent (terminated at iter 30K): ~6 h

**Total: ~26 GPU-hours on L40S** (`ubuntu@54.210.7.55`).

---

## Recommendation for paper

- Optional appendix paragraph: "Method-advance check (n=1): we tested AGT-style advantage conditioning on top of frozen Gemma L24-29; result 79.4 normalized vs 76.18 baseline. A matched-capacity bottleneck control reached 78.4. Suggests the geometry is compatible with stacking advances but does not, by itself, address the §12 limit 1 reviewer concern (still 2.93B frozen at inference)."
- Skip §9 headline edit — preliminary numbers, n=1 is too thin for headline upgrade.
- Compression-direction follow-up (separate PR) is the load-bearing paper update.

---

## Open follow-ups (NOT in this PR)

- Compression Tier 1 (E0): layer-drop curve `L24-29 → L25-29 → L26-28 → L27 → L26`. Cheapest test of the substrate-shrinking thesis.
- Compression Tier 2 (E1): MOHAWK distill into 100M Mamba/Transformer student.
- Compression negative controls (NC1 random-teacher, NC3 from-scratch student) — non-negotiable for a defensible compression claim.
- n=3 confirmation of Round 1 GAGT/GDTExtra results if stacking sidebar is kept in paper.

These belong to `research/2026-04-26_walker2d_compression_plan.md`, not this PR.
