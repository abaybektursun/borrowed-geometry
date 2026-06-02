# OGBench borrowed-geometry arc — full synthesis (2026-04 → 2026-05)

**Question.** What does a frozen pretrained Gemma 4 31B L26 slice contribute to OGBench cube-double-play-singletask-task1-v0 (state-based IQL, thin trainable V/Q/π heads on top of the slice)?

**Headline gap.** pretrained L26 5-seed best-ckpt mean ≈ 60% (per-seed: s42=96, s1337=88, s101=60, s99=38, s2024=24); random-init NC1 L24 ≈ 1–4%. The **+59pt** advantage motivated the arc.

---

## 8 experiments

| # | Branch | Type | Verdict | One-line finding |
|---|---|---|---|---|
| 1 | `exp/destroy-direction` | forward-only | distributed | zero a single head direction in L24 → small drop; control not crystallized |
| 2 | `exp/head-ablation-map` | forward-only | direction-specific | per-head ablation L24–28 sliding (32×head_dim): drops head-specific but distributed |
| 3 | `exp/horizon-importance` | paid rollout | short-horizon | bounded-env state divergence saturates at large k; ablate-all > single-head only at k=1 |
| 4 | `exp/fragility-null` | paid rollout | distributed, not fragile | matched-norm random null; selectivity ratio degenerates when random doesn't hurt → guard + paired test; distributed control, not policy fragility |
| 5 | `exp/control-subspace` `4f7c5e9` | forward-only | DIVERGENT-in-H | per-seed π-Jacobian Gram top-k subspace, k≈5; cross-seed overlap ≈ chance in H-coords; each U_s validated (removing crashes rollouts, matched-rank random doesn't) |
| 6 | `exp/control-decode` `16f4cfa` | forward-only | SHARED_COMPUTATION | interface-invariant CCA on z_s = H_s @ U_s = **0.94** (4× chance), shuffle-null≈0; same task-info, different coords; BUT named-var R² → that shared info is **joint_velocity** (raw passthrough) |
| 7 | `exp/transfer-mechanism` `6b8a817` | forward-only | NULL | 3 substrates × 1 fixed shared P, linear ridge on derived control (RTG, steps_to_end, goal_n_in_place, goal_dist_sum). All gaps R²(pre)−R²(rand) **< 0.1**. Trivials (joint_vel/pos/cube_pos) R²=0.98 from ALL substrates. Per-seed control R² ρ(success) = **−0.40**. Pretrained does NOT linearize value structure. |
| 8 | `exp/shuffled-substrate-control` `00e6efd` | **training** | PARTIAL (n=1, non-decisive) | pretrained **86%** / shuffled **50%** / random **4%**; shuffled non-converged (22→50% at final eval) |

---

## What probes 1–7 collectively said

The +59pt advantage is **representationally invisible to static linear probes**: it is distributed (not crystallized), direction-specific, low-rank (per-seed control_rank ≈ 5), not fragility, per-seed divergent in H-coords, the cross-seed shared component decodes only the trivial **joint-velocity passthrough**, and pretrained does **NOT** linearize derived control quantities (RTG, goal-distance) beyond random/shuffled. After 7 NULL-style outcomes, two untested classes remained → drove experiment 8:

- Is the +59pt explained by the random-init `attention_scaling=1.0` near-one-hot **attention pathology** (random-init was the only "null"; never had a clean fixed-substrate control)?
- Does the answer live in **training dynamics**, by construction invisible to static probes?

## Experiment 8 — clean-control training closes the loop (within budget limits)

**Design.** 3 frozen substrates (pretrained / shuffled = per-param `randperm` of pretrained weights / random-init Gemma) × identical IQL config (Guardrail 2: substrate-only diff) × full 100k iters on cube-double. Best-ckpt success recomputed on-stack from each run's `metrics.json`.

**Gates passed.**
- **GATE S1 (anti-pathology).** Mean attention entropy (max=2.77 nats) **pretrained 1.48 ≈ shuffled 1.59 ≫ random 0.39**; per-matrix mean/std of shuffled vs pretrained match to **1.9e-6** (true permutation, scale exactly preserved → attention scaling intact → no near-one-hot pathology).
- **GATE S2 (smoke).** Training + eval rollout work on B200/H200 (after the EGL fix: real GemmaSlice load to CUDA **before** the OGBench EGL env; bare `torch.zeros(1,cuda)` is insufficient for closed-loop training, SIGSEGV otherwise).
- **GATE S6 (reproduction, canonical anchor).** pretrained re-run **86%** (s42), within cube's huge seed variance of canonical s42=96% → harness valid on torch-2.12/B200 stack (Guardrail 6 ✓).

**Final best-ckpt (s42, n=1).** pretrained **86%** / shuffled **50%** / random **4%**. Shuffled landed **intermediate** (+46pt over random, −36pt under pretrained), and was **still climbing at 100k** (22 → 50% on the final eval).

**Decomposition (lower-bound, provisional).**
- **Pathology component ≈ 46pt** (shuffled 50% − random 4%): random-init's near-zero was *mostly* the `attention_scaling=1.0` pathology, NOT "random weights useless."
- **Reservoir component ≈ 50pt absolute** (shuffled 50% with zero pretraining = generic fixed-nonlinear high-dim substrate works alone).
- **Pretraining-specific ≥ 36pt** (pretrained 86% − shuffled 50%).

**Verdict per §1 power rule.** PARTIAL, intermediate, **NOT decisive at n=1** — and shuffled hadn't converged, so the 36pt pretraining gap is a **lower bound**; with more iters shuffled may climb further → could resolve PARTIAL → RESERVOIR. The pre-registered response is **escalate seeds + iters**, not sharpen the claim.

---

## Synthesis: what the whole arc tells us

1. **The +59pt is real and survives a clean control.** It is not pure pathology — a non-pathological clean substrate still loses to pretrained by ≥36pt.
2. **Much of the gap is reservoir, not pretraining-special.** A fixed structure-destroyed substrate (no pretraining at all) gets 50% cube control. A large chunk of "borrowed geometry" is generic fixed-nonlinear high-dim expansion, available to any architecture with the right scale.
3. **The pretraining-specific part is NOT linearly-representational.** Probe 7 found shuffled ≡ pretrained under linear probes. Experiment 8 found shuffled trains to 50% while pretrained reaches 86%. Same linear representation, different outcome → the pretrained advantage lives in **training dynamics / optimization** (or in a nonlinear representational difference linear probes missed). Static measurements **cannot detect this** by construction — probes 1–7 are static.
4. **Random-init Gemma is a poor null.** The `attention_scaling=1.0` near-one-hot pathology contributes ≈46pt of its deficit. Future "borrowed geometry" claims should use a **clean shuffled substrate** as the floor, not random-init.

## What is NOT nailed (honest)

- **n=1** for the training experiment (s42 only). Budget ran out at $50; the 3 s1337 runs were killed at ~34k iters and the 3 s42 runs resumed from their ~20–30k checkpoints to 100k.
- **Shuffled non-converged** at 100k (climbing) → 50% is a floor → the 36pt pretraining-specific gap may shrink with longer shuffled training.
- **Mechanism untested.** Whether the residual pretraining advantage is dynamics, conditioning, feature-as-init, or nonlinear-representational is open.
- **Single layer (L26), single task (cube-double).** Probe 3 (horizon-importance) found generalization in horizon, but no other tasks or layers were tested in this arc.

## Pre-registered next program (PARTIAL branch + 7-probe NULLs)

1. **Escalate to ≥6 seeds** per substrate, AND **train shuffled to convergence** (>100k) to resolve pole-vs-intermediate and pin the decomposition.
2. **If a pretraining gap survives** → run the Phase-B dynamics battery (gradient SNR, feature-Gram condition number / effective rank over training, longitudinal destroy-direction df, seed-divergence-during-training) to characterize **how** pretrained's training trajectory differs from shuffled's at matched representational content.
3. **Cross-task, cross-layer**: replicate on scene-play (the other phase 1 task) and a non-L26 layer to test architecture-intrinsic vs L26-specific.

---

## Engineering arc (deliverables, reusable)

- **Stack modernized**: torch **2.12.0 / cu130** (Blackwell-ready) on **B200 / H200**; old `torch==2.5.1` / H100 image purged from `infra/modal_app.py`, `infra/gemma_smoke.py`. Live verification: every job ran on `cap=(10,0)` B200 or `cap=(9,0)` H200, `torch=2.12.0+cu130`.
- **EGL-before-CUDA fix evolved.** Forward-only probes need only a bare `torch.zeros(1,cuda)` before the OGBench EGL env. Closed-loop training (`train_iql_ogbench.train()`) builds the agent slice AFTER the dataset (EGL env), so a bare warmup is NOT enough — needs a full `GemmaSlice(L,L).to("cuda")` + one forward, THEN del, THEN call `train()`. Modal auto-respawns SIGSEGV'd containers even with `retries=0` → bad ordering burns money on a respawn loop; `modal app stop <id> --yes` to halt.
- **Shuffled substrate builder** in `src/backbone.py::GemmaSlice(shuffle=True, shuffle_seed=s)`: loads pretrained weights then per-parameter `randperm` (seeded, reproducible). Preserves each tensor's value multiset exactly → marginal stats + scale unchanged → attention scaling intact → no `attention_scaling=1.0` pathology. The cleanest random-baseline control for Gemma-4.
- **Checkpoint-resume** in `train_iql_ogbench.train(resume=True)`: loads `checkpoints/last.pt` (trainable params + optimizer + iter), re-seeds frozen q targets from heads, continues the `metrics.json` eval curve. Survives budget preemption — stop the app, relaunch the same out_dir tag with `resume=True`.
- **Periodic capture pattern**: a background bash loop `modal volume get metrics.json` every 3 min protects against account-loss data loss; `metrics.json` holds the full eval curve (committed each eval), so best-ckpt is recomputable locally without ever needing `best_eval.json`.
- **Budget triage**: when Modal $ runs low mid-run, capture all metrics locally first (cheap, no regret), then concentrate budget by killing extra seeds and resuming the keepers from their committed ckpts. Completing **n=1 at 100k** beats truncating **n=2 at 80k** when the decisive signal is at iter 70–100k.
- **`torch.compile` disabled** for B200+EGL training (`compile_backbone: false`) — one less post-EGL CUDA-heavy step; success-equivalent (compile only speeds the fwd, eval-rollout dominates wall-clock); kept uniform across substrates so substrate-only diff preserved.

## Provenance / commit map

- Probe 5: `exp/control-subspace` `4f7c5e9` (DIVERGENT-in-H)
- Probe 6: `exp/control-decode` `16f4cfa` (SHARED_COMPUTATION = joint-vel passthrough)
- Probe 7: `exp/transfer-mechanism` `6b8a817` (NULL — no linear value-organization)
- Experiment 8: `exp/shuffled-substrate-control` `00e6efd` (PARTIAL, n=1, non-decisive)
- Reports: `experiments/reports/2026-05-28-{control-subspace,control-decode,transfer-mechanism,shuffled-substrate-control}.md`
- Canonical training data on Modal volume `ntm-ogb-runs-data` at `runs/shuffled_substrate/{pretrained,shuffled,random}_cube_iql_s42/`.
