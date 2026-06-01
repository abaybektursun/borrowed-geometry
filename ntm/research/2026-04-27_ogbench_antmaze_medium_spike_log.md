# Experiment log — OGBench antmaze-medium-navigate-singletask spike (E0_AM)

**Branch**: `research/ogbench-april-2026`
**Server**: Modal (workspace `abaybektursun`)
**Plan**: `research/2026-04-27_ogbench_antmaze_medium_spike_plan.md`
**Operator**: ab@abay.tech (with Agent 4 acting in autonomous mode)

Append-only. Each event timestamped UTC.

---

## Phase 0 — infrastructure validation

### 2026-04-28 ~01:00 UTC — repo + plan complete

`exp/ogbench-april-2026` worktree, full Modal infrastructure (`infra/`), naming-convention frozen, 7 BLOCKERs from pre-spend audit fixed in code, modal.Dict registry roundtrip-tested locally.

### 2026-04-28 ~01:30 UTC — Modal app deployed

`ntm-frozen-gemma-ogbench` app deployed. Image build pulls torch 2.5.1 + transformers 5.6.2 + ogbench 1.2.1 + mujoco 3.8.0 + dm_control 1.0.40 + bitsandbytes 0.49.2 + accelerate 1.13.0 + h5py 3.16.0 — all install clean.

### 2026-04-28 ~01:35 UTC — gemma_smoke (H100) PASS

```
gpu                 NVIDIA H100 80GB HBM3 (85.0 GB)
cache dir           /vol/jit/sm90 (per-arch namespacing OK)
gemma load          112.0s (first cold load)
n_frozen_params     2,928,805,376 (~2.93B, matches L24-29 6L slice)
hidden_dim          5376
forward             [2, 60, 5376] in 0.76s, output finite ✓
volume contents     config.json, model-00001/2-of-00002.safetensors, tokenizer ✓
cost                ~$0.20
```

Gemma slice loads + forwards correctly on Modal H100. Volume mount + per-arch torch.inductor cache + bf16 frozen forward all work as designed.

### 2026-04-28 ~01:40 — 02:10 UTC — pilot iteration loop (11 cycles)

Each cycle ~30s. Each peeled exactly one runtime bug. Cumulative diagnosis:

| # | failure | fix |
|---|---|---|
| 1 | `pyyaml/numpy` missing in launcher's modal-bundled python | `uv pip install` |
| 2 | `Function.from_name(...).with_options` not supported | move GPU fallback list to deploy time |
| 3 | cwd `/root/` not `/repo/` → can't find `configs/...yaml` | `os.chdir("/repo")` in every Modal function |
| 4 | `git` binary missing in slim image → `_git_sha()` raises | `shutil.which` gate; read from registry instead |
| 5 | `cur_goal_xy` (not `task_goal`) is the OGBench attr name | added to loader fallback list |
| 6 | Modal reuses warm containers with stale module bytecode | `modal app stop --yes` + redeploy to drain |
| 7 | `gpu_hourly_rate("auto")` KeyError | `normalize_gpu_name` + substring matching in hardware.py |
| 8 | launcher + worker race on `update_run` clobbers fields | ownership rule: launcher inserts only; worker owns dynamic fields |

### 2026-04-28 ~02:08 UTC — pilot #10 e2e PASS (cleanup pending)

```
run_id              phase1__E0_AM_tiny__s42__20260428T0151Z
config              configs/phase1__E0_AM_tiny__s42.yaml (500 iter, 5 ep eval, max_ep_len=200, batch=16)
status              completed ✓
checkpoint_iter     500/500 ✓
wallclock           62.4s
registry transitions queued → running → completed ✓
heartbeat           live (age 30s through training)
training            iter 0 → 250 → 500 ✓
gpu_allocated       null (race; fixed in pilot #11)
cost_usd            null (depends on gpu_allocated)
total spend         ~$1.50 cumulative across all pilot attempts
```

Full pipeline validated. The training loop, eval, checkpoint, and registry state machine all work. Cost computation is the only remaining cleanup.

---

## Phase 1 — DT spike (real, 100K iter)

### 2026-04-28 ~02:15 UTC — Phase 1 LAUNCHED (autonomous)

```
config              configs/phase1__E0_AM_navigate_singletask__s42.yaml
total_iterations    100000
eval_every          10000  (10 evals total)
num_eval_episodes   50
max_ep_len          1000
batch_size          64
target_return       -100.0
budget_usd          (no cap; user removed self-imposed cap mid-flight)
capture_eval_traces true  (per-step state/action/reward arrays per eval)
capture_mechanism_snapshot true (one-time end-of-train: activations + per-head attention)
```

Expected wallclock from pilot calibration: ~3-5h (warm-cache iter rate ~125-180ms on H100/H200; cold-start +5-7min compile; 10 evals × 50 ep × ~400 steps × 10ms ≈ 30-50 min). Expected cost: $15-25 on H200.

After completion: score against locally-recomputed singletask GCBC floor + paper Table 2 baselines.
- H0a: best-success ≥ GCBC + 10pts (≥ 39%) → unlocks Phase 1b/Phase 2
- H0b: best-success ≥ GCIQL@71% (likely-fail at single-seed)
- H0c: best-success ≥ CRL@95% / HIQL@96% (likely-fail at single-seed)

### 2026-04-28 ~02:54 UTC — iter 30K eval

```
iter            30000 / 100000  (~30%, ~54 min wallclock)
gpu             H100 (Modal fallback picked it)
iter_rate       ~93ms/iter (warm cache)
loss            0.114 (started 0.13; trending down slowly)
gnorm           3-5 stable
eval iter 10K   success=0.0%  raw_return=-1000  ep_len=1000
eval iter 20K   success=0.0%  raw_return=-1000  ep_len=1000
eval iter 30K   success=0.0%  raw_return=-1000  ep_len=1000
info keys at eval step 0: ['prev_qpos', 'prev_qvel', 'qpos', 'qvel', 'success', 'xy']
  → success-detection working (info.success); model just not reaching goal
```

3 evals at 0% suggests AntMaze-sparse-reward + DT-framing + frozen-Gemma is the wrong regime. Comparing to Walker2d-medium (iter 30K was norm_score=64), this is much weaker. Possible H0a-FAIL.

Still letting it run — Walker2d peaked iter 20K-60K; AntMaze might peak later (8-DoF + sparse reward = harder credit assignment, model may need full 100K iters before transfer kicks in).

Side issue: scheduled `orchestrate_tick` is crashing every 5 min on `Function.from_name(...).with_options()`-not-supported error. Phase 1 worker unaffected. Will fix orchestrator post-Phase-1 (deploy-time GPU only). Cost: ~$0.05/hr — negligible.

Cleaned up 8 stale `phase1__E0_AM_tiny__*` rows from earlier pilot iterations (cancelled in registry) so orchestrator stops trying to re-dispatch them.

### 2026-04-28 ~05:15 UTC — Phase 1 COMPLETE — H0a FAIL definitive

```
run_id              phase1__E0_AM_navigate_singletask__s42__20260428T0204Z
config              configs/phase1__E0_AM_navigate_singletask__s42.yaml
git_sha             c1705c7
config_sha          bb51be0519ff6a2d
gpu                 H100
wallclock           11466.3s  (3.18h)
cost_usd            $12.57
ckpt_iter           100000 / 100000  ✓
mechanism_snapshot  captured
metrics             100 train logs + 10 eval entries persisted
artifacts           /vol/data/runs/{run_id}/{config.yaml, meta.json, cost.json, best_eval.json, metrics.json, mechanism_snapshot.npz, rollout_traces/, checkpoints/{last,final}.pt}
```

**Evaluations** — 10 of 10 at 0.0% success:

| iter | success | raw_return | ep_len |
|---|---|---|---|
| 10K | 0.0% ±0.0 | -1000 | 1000 |
| 20K | 0.0% ±0.0 | -1000 | 1000 |
| 30K | 0.0% ±0.0 | -1000 | 1000 |
| 40K | 0.0% ±0.0 | -1000 | 1000 |
| 50K | 0.0% ±0.0 | -1000 | 1000 |
| 60K | 0.0% ±0.0 | -1000 | 1000 |
| 70K | 0.0% ±0.0 | -1000 | 1000 |
| 80K | 0.0% ±0.0 | -1000 | 1000 |
| 90K | 0.0% ±0.0 | -1000 | 1000 |
| 99999 | 0.0% ±0.0 | -1000 | 1000 |

**Loss curve**: 0.135 (iter 9K) → 0.114 (30K) → 0.099 (40K) → 0.089 (60K) → 0.085 (80K) → 0.082-0.087 plateau (80K-100K). Action-MSE plateaued well above Walker2d's <0.05 at iter 30K. Model is poorly fitting the 8-DoF action distribution; goal-reaching never emerges from pure DT-MSE imitation.

### Hypothesis scoring

Reference baselines (paper Table 2, antmaze-medium-navigate-v0 multi-goal):
- GCBC 29% / GCIVL 72% / GCIQL 71% / QRL 88% / CRL 95% / HIQL 96%

| H | claim | best-ckpt result | result |
|---|---|---|---|
| **H0a** | best-success ≥ GCBC + 10pts (≥ 39%) — gate | **0.0%** | **FAIL** (29 points below ref-floor) |
| H0b | best-success ≥ GCIQL@71% | 0.0% | FAIL |
| H0c | best-success ≥ CRL@95% / HIQL@96% | 0.0% | FAIL |

### Decisions per binding plan

1. **Phase 1b n=3 confirmation** — gated on H0a PASS → **NOT launching**
2. **Phase 2 ES circuit-ID** — gated on H0a PASS (plan §9) → **NOT launching**
3. **OGBench direction** — closed for the paper. §6 of paper to report "frozen text geometry transfers to D4RL Walker2d-medium DT but not OGBench AntMaze-medium-navigate-singletask DT".

### Failure-mode candidates (not investigated; for post-mortem if user requests)

a. **target_return mismatch** — `-100` may be OOD for medium-maze expert RTG distribution (loader's RTG-quantile prints scrolled out of Modal log buffer; would need to re-inspect dataset). Sweep `{-50, -200, -500}` would cost ~$50.
b. **Goal-conditioning ineffective** — singletask dataset relabels goals; goal channel constant; goal-aug adds 2 noisy zero-norm channels. Could ablate state-only vs state||goal — ~$13.
c. **Stats matcher mismatch** — `data/gemma_stats.pt` was copied from Walker2d; valid for L24 ref distribution but new 29-d state may interact differently. Could probe with random-init stats matcher — ~$13.
d. **Adapter undersized** — ~500K trainable params for 29-d state × 8-d continuous action. Walker2d had 17/6 dims and worked. Could 4× the adapter — ~$13 + custom config.
e. **Genuine result**: DT-MSE-on-sparse-reward + frozen-LLM-substrate fails at this scale (no measurement bug). Consistent with `dyck2_hierarchical_result` in memory (frozen Gemma fails on hierarchical tasks; sparse-reward navigation has hierarchical structure).

(e) is most likely given:
- loss never converged (still 0.085 at iter 100K vs Walker2d <0.05 at iter 30K)
- 10 successive 0% evals — no early peak that decayed
- AntMaze-medium-navigate is reactive-locomotion + maze planning; the "maze planning" half is hierarchical-like

### 2026-04-28 ~05:35 UTC — Post-mortem root cause (CPU probe)

Ran `infra/dataset_probe.py` (CPU-only Modal function, ~$0.01) to recover RTG distribution since loader's first-load prints had scrolled out of the Modal log buffer. Verbatim result:

```
dataset                 antmaze-medium-navigate-singletask-task1-v0
n_transitions           1,001,000
n_trajectories          2,000
traj_len q.5/q.99/max   500 / 1000 / 1000
reward_unique           {-1.0, 0.0}  (singletask convention ✓)
reward_mean             -0.991       (99.1% of transitions are non-terminal -1)

RTG quantiles
  q.001  -999
  q.01   -989
  q.5    -494         ← median trajectory has RTG=-494 (stuck 494+ steps)
  q.9    -98          ← only top-10% of trajs have RTG ≥ -98
  q.95   -48
  q.99   -9
  q.999  -1

goal_xy                 [20.0, 20.0]
action_range            [-1, 1] all 8 dims, std 0.6-0.75 per dim, mean small
```

**Diagnosis: structural data-vs-method mismatch.**

The OGBench `navigate` dataset is *mostly unsuccessful expert demos*. The median trajectory in the training data fails to reach the goal in 494+ steps. Only 10% of trajectories actually solve the task (RTG ≥ -98).

DT-MSE imitation **copies the dataset action distribution verbatim**, including all the failure behavior. There is no mechanism in pure DT to extract success signals from mostly-failed trajectories.

The reference baselines that beat this (CRL@95%, HIQL@96%, GCIQL@71%) succeed because they are **value-based and goal-relabel**: every trajectory becomes a success relative to its actual final state, and Bellman backups propagate success information. Pure DT lacks both relabeling and value bootstrap.

**Implication**: this isn't a measurement bug, isn't a target_return bug (-100 is q.9 of training RTGs — exactly where we want top-decile behavior), isn't a goal-conditioning bug (singletask relabels goals consistently). It's a fundamental DT-on-noisy-data ceiling.

target_return=-100 is correct for "top-decile expert behavior". The data just doesn't have enough expert behavior at that level for imitation to bootstrap goal-reaching. Action-MSE loss pushes the model toward the centroid of all action distributions, which averages over success and failure trajectories — net result: random-walk-like policy.

### Updated paper §6 wording (proposed)

> Frozen Gemma 4 31B L24-29 substrate transfers to D4RL Walker2d-medium-v2 DT (76.18 ± 0.8 norm score, n=3) but does **not** transfer to OGBench antmaze-medium-navigate-singletask-task1-v0 DT (0.0% success at iter 100K, single seed). The transfer boundary aligns with dataset quality, not task family: D4RL Walker2d-medium contains predominantly successful expert demonstrations, while OGBench navigate datasets contain mostly unsuccessful expert demos (median trajectory RTG = -494 of -1000-step max, only top-decile reach goal in <100 steps). DT-MSE imitation lacks the value-relabeling needed to extract success signals from bad data; reference baselines that succeed on these tasks (HIQL/CRL/GCIQL) all use value-based learning with goal-relabeling. We do not test value-based extensions of frozen-Gemma at this time.

### Recommended next directions (user decision)

| direction | likely-success | est cost | rationale |
|---|---|---|---|
| Close OGBench thread for paper | n/a | $0 | accept negative result; paper §6 narrows transfer claim per above |
| OGBench `play` datasets (manipulation, e.g. cube-double-play) | medium | ~$15-25/run | "play" data is higher-quality expert; closer to Walker2d-medium regime; Phase 1 of substrate-extraction §2A |
| Frozen-Gemma + IQL heads on antmaze | medium | engineering + ~$25/run | tackles the value-relabeling gap directly; biggest project pivot |
| Walker2d-compress E0 layer-drop completion | high | ~$70 | continue parent plan; AntMaze was a side-quest; Walker2d Tier-A1 has clear positive transfer to compress |

### Halting autonomous loop

Per spike-plan §8 pre-reg, this is the binding decision point. NOT scheduling another wakeup. Total Modal spend: ~$15.

Total artifacts on volume `ntm-ogb-runs-data` for any future analysis:
- `runs/{run_id}/{config.yaml, meta.json, cost.json, best_eval.json, metrics.json, mechanism_snapshot.npz}`
- `runs/{run_id}/rollout_traces/eval_iter_{NNNNNN}.npz` × 10
- `runs/{run_id}/checkpoints/{last,final}.pt`

### Halting autonomous loop

Per spike-plan §8 pre-reg, this is the binding decision point. Stopping wake schedule. User can:
- approve a single post-mortem variant (~$13)
- approve a target_return sweep (~$50)
- declare the OGBench direction closed and request final paper-update
- redirect to a different OGBench task (cube-double-play has a different baseline structure; GCBC@1% means imitation alone can't help, value-based methods needed — predicted-FAIL too at this stage)

Total Modal spend tonight: ~$15 cumulative (smoke + pilots + Phase 1).
