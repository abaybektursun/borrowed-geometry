# Pre-registration: OGBench antmaze-medium-navigate-singletask spike (E0_AM) + Phase 2 ES circuit-ID

**Date**: 2026-04-27
**Branch**: `research/ogbench-april-2026`
**Worktree**: `../ntm-frozen-gemma-ogbench`
**Owner**: ab@abay.tech (Agent 4)
**Targets paper §**: §6 (cross-task transfer), §12 limit 2 (RL/robotics breadth)
**Parent plan**: `research/2026-04-26_substrate_extraction_plan.md` (substrate extraction across the offline-RL stack)
**Sister plan**: `research/2026-04-27_walker2d_compress_plan.md` (Walker2d compression Phase 1, in flight on L40S)

---

## 1. Why this spike exists

Walker2d-medium-v2 DT (76.18 ± 0.8) is a single-task, single-benchmark win for frozen Gemma. To support a paper claim of *general* offline-RL transfer (vs Walker2d-DT-only), substrate must transfer to a second offline RL benchmark with stronger baselines. OGBench is the current standard for offline goal-conditioned RL (ICLR 2025; cited by every 2025-26 GCRL follow-up).

This plan is **two phases**:

- **Phase 1 (E0_AM, §3-§7)**: DT gate. Cheapest possible test that GemmaDTFast (frozen L24-29) generalizes from D4RL-Walker to OGBench-AntMaze. PASS unlocks Phase 2 + cube-double IQL extension. FAIL narrows the paper claim to D4RL-locomotion-DT.
- **Phase 2 (E1_AM_ES, §9)**: ES circuit-ID. Gated on Phase 1 H0a PASS. Identifies the inner sub-network (layer subset + head mask) of frozen Gemma that carries the AntMaze signal. Tests universality vs Walker2d's `TxtCopy@L27.28` finding (`memory/mechanism_analysis.md`). Causal validator of gradient-attribution circuits (EAP-IG class) — every fitness measurement is a real ablation run, no linearization approximation.

Locomotion was chosen over manipulation for the gate because:
1. AntMaze is closest-kin to Walker2d (MuJoCo state-based + 8-DoF morphology).
2. State-based avoids the 2D-pixel encoding-mismatch failure mode (`gol_2d_result.md`, `minigrid_bc_result.md`).
3. `navigate` dataset = noisy expert, BC-fittable ⇒ DT framing matches.
4. `singletask-task1-v0` variant = single fixed goal, simplifies conditioning.

---

## 2. Pre-flight

**Reference baselines** (state-based, antmaze-medium-navigate-v0, source: OGBench paper Table 2, arXiv:2410.20092v1):

| method | success rate |
|---|---|
| GCBC | 29% ± 4 |
| GCIVL | 72% ± 8 |
| GCIQL | 71% ± 4 |
| QRL | 88% ± 3 |
| CRL | 95% ± 1 |
| HIQL | 96% ± 1 |

**Caveat**: paper Table 2 reports `antmaze-medium-navigate-v0` (multi-goal). Our target is `antmaze-medium-navigate-singletask-task1-v0` (single fixed goal). Numbers may shift by ±5 success-rate points depending on goal-distribution restriction. Before scoring H0, **run the reference GCBC implementation from OGBench repo** on the singletask variant locally to pin the floor. If GCBC singletask < 25% or > 35%, recalibrate H0a thresholds. Cite computed reference + OGBench commit SHA in the log alongside paper Table 2.

**Env spec** (from OGBench docs):
- agent: 8-DoF Ant (quadrupedal)
- max episode length: ~400 steps (medium maze)
- dataset trajectory length: 1000 transitions
- state obs: ~27-d (TBD-confirm via `env.observation_space`)
- goal obs: same shape as state (goal = state to reach)
- action: 8-d continuous, in `[-1, 1]`
- reward: sparse (`-1` until goal reached within tolerance, then `0`)

**Goal-conditioning**: concatenate state || goal → ~54-d effective input to the existing GemmaDTFast adapter. Singletask = goal fixed per env reset, so the goal vector is constant across an episode but varies per task index (we run task1 only).

**Stats matcher**: `InputStatsMatcher` operates on Gemma's hidden_dim (5376) *after* modality embeddings — not on raw state_dim. Therefore reusable across state-dim changes. The existing `data/gemma_stats.pt` artifact carries over from Walker2d.

**OGBench dataset structure** (per-step fields): not pinned without running. Common fields per OGBench v1.2.x: `observations`, `actions`, `rewards`, `terminals`, `valids` (replaces `timeouts`). For singletask variants, OGBench relabels goals to the task's fixed goal — separate goal field may not be needed at training, since goal is constant at eval. Defensive loader prints all dataset keys at first load and dispatches accordingly. Confirmed at smoke test (§5).

---

## 3. Variant table

| code | env_name | dataset variant | obs_aug | action | seed | iters |
|---|---|---|---|---|---|---|
| **E0_AM_navigate_s42** | antmaze-medium-navigate-singletask-task1-v0 | navigate (noisy expert) | state ‖ goal | 8-d | 42 | 100K |

n=1 spike. n=3 (s42, s1337, s2024) deferred to Phase 1b iff H0a passes.

**Hparams** (inherit `configs/GemmaDTFast_walker2d_medium_s42.yaml`, only changes listed):

```yaml
ablation: E0_AM_navigate
seed: 42
env:
  name: ogbench-antmaze
  dataset: antmaze-medium-navigate-singletask-task1-v0
  action_dim: 8
context_length: 20
target_return: 0.0   # sparse reward — best case is 0 cumulative
num_eval_episodes: 50   # OGBench convention; sparse-reward variance high
backbone:
  type: gemma_dt
  start: 24
  end: 29              # full 6L slice for the gate; layer-drop deferred
  model_dir: <gemma-4-31B path on allocated server>
stats_matcher:
  path: data/gemma_stats.pt
out_dir: runs/E0_AM_navigate_s42
train:
  batch_size: 64
  total_iterations: 100000
  eval_every: 10000
  log_every: 1000
  lr: 0.0001
  weight_decay: 0.0001
  warmup_iterations: 10000
  grad_clip: 0.25
  quantize_nf4: false
  compile_backbone: true
```

**Things that may need tuning on first launch (probe with smoke test, not in plan)**:
- `context_length`: 20 worked for Walker2d's dense-reward 1000-step trajectories; AntMaze sparse-reward + identical horizon may need 50 or 100. Probe smoke test loss curve.
- Goal-aug input dim: actual `state.shape[0] + goal.shape[0]` confirmed at smoke test.
- `target_return=0`: at eval, RTG starts at 0 and decrements with each `-1` step. If model degenerates (always outputs same action), try RTG-conditioning on negative target (e.g., `-50`) and document in log.

---

## 4. Hypotheses (binding decision rules)

All H0 evaluated against **best-checkpoint** success-rate per `CLAUDE.md` baseline discipline. n=1 caveat: directional only.

- **H0a — substrate transfers (gate)**: best-ckpt success-rate > GCBC reference + 10 points (≥ 39% if paper Table 2 holds; recalibrated against locally-computed singletask GCBC).
  - PASS: substrate generalizes from D4RL Walker to OGBench AntMaze. Invest in IQL-headed extension on cube-double-play.
  - FAIL: substrate is D4RL-Walker-specific. Pivot — either scene-play (sequential, more language-like) or drop OGBench direction; paper claim narrows to "frozen text geometry transfers to D4RL locomotion DT only".

- **H0b — non-hierarchical value-class match**: best-ckpt ≥ GCIQL@71%.
  - PASS: substrate matches dedicated non-hierarchical value-learner on locomotion. DT framing alone competitive without IQL heads.
  - FAIL but H0a passes: DT alone insufficient, IQL extension on AntMaze-medium itself becomes a Phase-2 candidate.

- **H0c — best-baseline match**: best-ckpt ≥ CRL@95% or HIQL@96%.
  - PASS: substrate competitive with hierarchical/contrastive locomotion specialists. Bullish paper claim.
  - FAIL: gap to specialists; expected for n=1 + plain DT framing; not blocking.

---

## 5. Execution

### Server choice

TBD — no GPU server allocated for this spike yet. Compute provisioning is a precondition for launch, not part of this plan. When provisioned, update this section + log with hostname, GPU model, and Gemma-weights path.

### Code changes (in this worktree)

- `src/tasks/ogbench_dataset.py` — new. Wraps `ogbench.make_env_and_datasets()`. Returns same trajectory format as `d4rl_dataset.py` (`observations`, `actions`, `returns_to_go`). For singletask variants, fixed goal from the env is concatenated to observations (state ‖ goal). Uses dataset terminal/valid flags to segment trajectories. Defensive: prints all dataset keys at first load.
- `src/train_ogbench.py` — sister script to `train_d4rl.py`. Same overall structure (config → dataset → model → train loop → eval → ckpt). Differences: (a) calls `ogbench_dataset.py` loader, (b) eval uses OGBench env directly (no gymnasium.make), (c) success-rate metric instead of normalized return. Keeps `train_d4rl.py` untouched so Walker2d path is unaffected.
- `configs/E0_AM_navigate_singletask_s42.yaml` — as above.
- No changes to `src/models/gemma_decision_transformer.py` — adapter input dim is set at instantiation from `dataset.state_dim`.

### RTG conditioning (sparse reward)

OGBench reward: `-1` per step until goal, `0` at goal step, episode terminates on success. RTG sequence ranges from `-T` (failed/long episode) to `0` (instant success).

- **Training**: per-trajectory cumulative-reverse RTG, computed from raw dataset rewards.
- **Eval**: `target_return = -100.0` (default, set from in-distribution analysis below). Source-confirmed via `ogbench/locomaze/maze.py`: singletask mode reward is `-1 / 0` (failure / success). Training RTG_t = sum of remaining `-1`s = lies in `[-(T-1), 0]`, all non-positive. With `target_return=0` and DT eval rule `rtg_{t+1} = rtg_t - reward_t`, after a `-1` step RTG goes to `+1` → **OUT of training distribution after the first step**. Correct prompt is a NEGATIVE target ≈ `-E[time-to-goal under expert]` for medium maze (~50–150 expert steps). Default `-100`. After first `-1` step: `rtg_1 = -100 - (-1) = -99` ∈ training dist.
- **Failure mode probe**: if iter-10K eval shows mode-collapse (constant action), sweep `target_return ∈ {-50, -100, -200, -400}` and document in log. NOT 0 — that's OOD by sign per analysis above.

### Smoke test (before launch)

Once a server is allocated:
```bash
pip install ogbench
python -c "
import ogbench
env, train, val = ogbench.make_env_and_datasets('antmaze-medium-navigate-singletask-task1-v0')
print('obs_space:', env.observation_space.shape)
print('act_space:', env.action_space.shape)
print('train_keys:', list(train.keys()))
print('train_obs:', train['observations'].shape)
print('train_act:', train['actions'].shape)
print('train_rew:', train['rewards'].shape)
print('train_term:', train['terminals'].shape)
"
```

Then a single-batch forward pass through GemmaDTFast with goal-aug obs to verify shapes + no NaN.

### Launch

```bash
tmux new-session -d -s ogb_antm_med \
  "source <venv>/bin/activate; cd <repo>; \
   PYTHONUNBUFFERED=1 python -u -m src.train_d4rl \
     --config configs/E0_AM_navigate_s42.yaml --device cuda \
     > logs/ogbench/E0_AM_navigate_s42.log 2>&1; \
   echo DONE >> logs/ogbench/E0_AM_navigate_s42.log"
```

### GPU training time

To be measured at launch and recorded in the spike log (Walker2d-medium DT 100K iter is the closest reference workload). No estimate pre-allocation.

### Logs

- Training stdout: `logs/ogbench/E0_AM_navigate_s42.log`
- Per-eval metrics: `runs/E0_AM_navigate_s42/metrics.json`
- Append-only progress notes: `research/2026-04-27_ogbench_antmaze_medium_spike_log.md`

---

## 6. Out-of-scope (Phase 1 only — Phase 2 covers some)

- IQL value heads (deferred — gated on H0a PASS, separate plan on cube-double)
- n=3 multi-seed (deferred — Phase 1b)
- Other singletask indices (task2-task5)
- `stitch` and `explore` dataset variants (DT framing mismatch)
- Pixel observations (encoding alignment failure mode)
- Multi-goal (non-singletask) variants
- Random-init Gemma teacher control (NC1 — deferred)
- Random head transplant (NC3 — deferred; Phase 2 ES generates the comparison data naturally)
- **Layer-drop / compression on AntMaze** — covered by Phase 2 §9 (ES sub-network search), gated on H0a PASS
- **Mechanism analysis on AntMaze** (EAP-IG / head ablation) — covered by Phase 2 §9 ES + EAP-IG comparison, gated on H0a PASS

---

## 7. Risk + mitigation

| risk | mitigation |
|---|---|
| sparse-reward RTG conditioning fails (model degenerates to constant action) | smoke test first 5K iter loss curve. If divergence, sweep `target_return ∈ {0, -50, -100, -200, -400}` at 10K-iter probe |
| ctx=20 insufficient for sparse-reward 400-step horizon (seq insight needed across full episode) | iter-10K eval gates this — if success-rate < 5% at 10K, double ctx to 50 in re-launch |
| OGBench dataset key/format differs from assumption (e.g., `valids` vs `timeouts`, goal-field naming) | loader prints all keys at first load; defensive code branches on present keys |
| OGBench env success-detection API differs (`info['success']` vs `terminated` only) | smoke test 1 episode rollout, log `info` and `terminated` flags; pick consistent metric |
| reward normalization: D4RL Walker has dense rewards, AntMaze sparse — RTG distribution very different | sparse rewards bounded in [-T, 0]; no normalization at this scale; loader logs RTG quantiles |
| paper-Table-2 uses multi-goal `-v0`, our target is `singletask-task1-v0` — reference baselines may not transfer | run OGBench reference GCBC on singletask-task1 locally; cite as the binding floor; gate-evaluation step, not pre-launch |
| best-checkpoint instability (Walker2d s42 collapsed iter 60K-99K) | best-ckpt protocol is mandatory per `CLAUDE.md`; eval every 10K |
| GPU server preemption | tmux + checkpoint-every-10K; resume from last ckpt |
| n=1 noise dominates (sparse-reward eval std typically 5-15%) | accept directional signal; H0a margin (10 pts above GCBC) chosen to exceed typical noise; n=3 deferred to Phase 1b |

---

## 8. Pre-reg statement

This plan was registered before any E0_AM_* training run started. Decision rules in §4 (Phase 1) and §9 (Phase 2) are binding. Reporting follows best-checkpoint protocol per `CLAUDE.md`. Reference-baseline source pinned to OGBench paper Table 2 + locally-computed GCBC singletask floor; both cited in the spike log alongside the OGBench repo commit SHA used.

Failure of H0a is a paper outcome too: §6 reports "frozen text geometry does not transfer beyond D4RL locomotion DT" and the OGBench-IQL-extension + Phase 2 ES direction are dropped from the paper.

Failure of H1a/H1b in Phase 2 is also a paper outcome: §9 reports "frozen-Gemma circuit for AntMaze does not match Walker2d's TxtCopy circuit — task-specific routing dominates" or "ES finds no minimal sub-network ≤ k heads, signal is irreducibly distributed at this scale".

n=1 limitation acknowledged: any H0/H1 PASS is directional pending n=3 replication.

Author: ab@abay.tech (Agent 4), 2026-04-27.

---

## 9. Phase 2 — ES circuit-ID (gated on H0a PASS)

### 9.1 Why

We claim frozen-Gemma geometry helps RL/robotics tasks. The mechanism story (`memory/mechanism_analysis.md`) says `TxtCopy@L27.28` is the universal head across copy / AR / Dyck-2 / CA. AntMaze success in Phase 1 raises a binary question: same circuit, or different?

- **Same circuit** ⇒ universality claim hardens to "frozen-text-pretrained TxtCopy primitive carries discrete-sequential AND continuous-control signal" — strong cross-domain mechanism finding.
- **Different circuit** ⇒ task-specific routing inside the slice — narrower but still novel mechanism finding.

Either result is paper-positive. Negative outcome (no minimal sub-network exists) is also reportable.

### 9.2 Why ES (vs EAP-IG / ACDC / hand search)

- **Causal**: every fitness measurement is a real ablation run. EAP-IG approximates via gradient attribution; ES does not approximate.
- **Joint effects**: ES population search detects head-A-and-B-together signal that greedy ablation (ACDC) and per-head attribution (EAP-IG) miss.
- **Gradient-free over structural choice**: no straight-through-estimator hack on the discrete mask.
- **Methodologically novel for our paper**: ES as causal validator of EAP-IG circuits is a fresh framing.
- **Right scale for vanilla ES**: D=192 (heads in L24-29). `N ≥ 4 + 3·ln(192) ≈ 20` minimum per ES literature; N=30-50 has 1.5-2.5× headroom. No need for hyperscale ES techniques (EGGROLL etc.) at this dim.

### 9.3 Tier S2 — head mask within fixed slice (primary)

**Search space**: keep/drop binary mask over heads in L24-29. Gemma 4 31B head count per layer ≈ 32 → 192 binary mask. Constrain to ≤k-of-192 sparsity, k ∈ {5, 10, 20, 40} (Pareto).

**Fitness**: trained DT adapter from Phase 1 best-checkpoint, masked-attention forward pass at inference, eval = success rate over 50 episodes.

**Adapter handling**: two regimes —
- **9.3a frozen adapter** (cheap, primary): use Phase 1 trained adapter as-is; ablate heads at inference. Risk: adapter learned to use heads ES will drop → fitness penalty inflated.
- **9.3b mask-aware adapter** (Pareto-correction): fine-tune Phase 1 adapter for 5K iters with random head dropout (p=0.5), then ES over the dropout-trained adapter. Adapter is robust to ablation → cleaner ES signal.

Run 9.3a first; if results suspicious (e.g., minimum mask size very large), run 9.3b on the top candidates.

**ES algorithm**: vanilla ES (Salimans 2017) with antithetic sampling on continuous mean `μ ∈ R^192` (one scalar per head). Mask at fitness time: `mask_h = sigmoid(μ_h + σ·ε_h) > 0.5`. Population N=30-50 (sufficient for 192-D per `N ≥ 4 + 3·ln(D)`). Generations G=30-50. Total fitness evals ≈ 900-2500.

**Why not EGGROLL** (arXiv 2511.16652): EGGROLL's rank-r perturbations apply to matrix-shaped weights `W ∈ R^{m×n}` via `δW = σ ε₂ ε₁ᵀ`. Our mask `α ∈ R^192` is a vector of scalars — not matrix-shaped. EGGROLL's arithmetic-intensity argument (perturbations as low-rank matmul) doesn't apply to scalar-per-head masks. Vanilla ES with antithetic sampling is the right tool at D=192. EGGROLL would only be relevant if we were perturbing billion-param full-LLM matrices (we are not — Gemma is frozen).

**Update rule** (vanilla ES with antithetic):
```
sample ε_1..ε_{N/2} ~ N(0, I_192)
fitness pairs: (μ + σ·ε_i), (μ - σ·ε_i)
F_centered = F - mean(F)
grad_est = (1/(N·σ)) · Σ_i F_centered[i] · ε_i
μ ← μ + lr · grad_est   # lr ~ 0.05, σ ~ 0.1
```

**Compute cost** (per fitness eval): 50 episodes × ~400 steps × forward only = ~20K env steps + ~20K Gemma forwards. With `compile_backbone` warmup amortized: ~3-5 min per fitness eval. Total: 2500 × 4 min ≈ ~165 GPU-h. Long. Mitigation:
- Cut to N=30, G=30 → 900 evals → ~60 GPU-h.
- Eval only 20 episodes per fitness (noisier; std ≈ 11pt vs 7pt for n=50) — final Pareto winners re-evaluated at n=50.

### 9.4 Hypotheses (Phase 2, binding)

- **H1a — universality with Walker2d**: best ES sub-network heads on AntMaze overlap `mechanism_analysis.md` Walker2d top-k (Jaccard ≥ 0.5 for matched k).
  - PASS: TxtCopy primitive carries continuous-control signal across two MuJoCo environments (Walker2d locomotion + AntMaze nav). Mechanism universality claim hardens.
  - FAIL: AntMaze circuit is distinct → narrower, task-specific routing finding.

- **H1b — minimal sub-network**: ES finds k ≤ 10 heads (out of 192) sufficient for ≥ 0.8 × Phase-1-full-slice success rate.
  - PASS: AntMaze signal is concentrated. §12 limit-1 reviewer objection ("smuggled 31B") shrinks dramatically — the actual load-bearing sub-network is ~5% of the slice's heads.
  - FAIL but H1a passes: signal is distributed across known heads.
  - FAIL on both: signal is irreducibly distributed at this scale (Dyck-2-class outcome on AntMaze).

- **H1c — ES vs EAP-IG agreement**: ES Pareto top-k vs EAP-IG attribution top-k (computed alongside in Phase 2). Jaccard ≥ 0.7.
  - PASS: gradient attribution reliable for our regime. Cheap method validated.
  - FAIL: ES finds heads EAP-IG missed (joint-effect candidates) — methodological contribution.

### 9.5 Tier S0 — layer subset ES (stretch, gated on S2 PASS H1b)

If S2 finds a small head set, S0 asks: which *layers* of the slice could be dropped entirely?

**Search space**: 6-bit mask over L24-29 (only 63 non-empty subsets) — exhaustive eval, no ES needed. Direct extension of `walker2d-compress` E0 layer-drop curve onto AntMaze.

**Fitness**: same as 9.3a.

Compute: 63 × 4 min ≈ 4 GPU-h. Cheap. Results compared against Walker2d E0 results.

### 9.6 Out-of-scope (Phase 2)

- Tier S1 (192-bit unrestricted head mask) — too expensive, only run if S2 fails to find sparse winner
- Tier S3 (non-contiguous slice over all 60 Gemma layers) — deferred
- Edge-level masks (~10^4 dim) — deferred to EAP-IG-only methods
- Mask-aware adapter from-scratch training — deferred
- Cross-task ES winners (does AntMaze ES winner help Walker2d?) — deferred to Phase 3

### 9.7 Out-of-scope but adjacent

- Phase 2 generates **NC3 (random-head transplant)** comparison data for free: random masks within ES population provide the random-head fitness baseline. Captures NC3 control without separate runs.
- Phase 2 does **not** generate NC1 (random-init teacher) — still deferred.

### 9.8 Phase 2 risk + mitigation

| risk | mitigation |
|---|---|
| ES inner-loop cost (~60-165 GPU-h) | start with S2-9.3a (cheaper); compute-budget gated decision before launch |
| frozen adapter biases ES toward adapter-learned heads | run 9.3b on top candidates as Pareto correction |
| ES rediscovers EAP-IG result at higher cost (no novelty) | H1c is an explicit comparison; rediscovery validates EAP-IG for our regime — useful negative result |
| eval noise dominates ES signal at n=20 ep/fitness | top candidates re-evaluated at n=50; Pareto frontier reported with confidence intervals |
| no minimal sub-network found (H1b FAIL) | reportable as "AntMaze signal irreducibly distributed at slice scale"; ends the compression direction for AntMaze |

### 9.9 Tasks created in advance (idle until Phase 1 PASS)

Phase 2 task list will be created at H0a-PASS gate-evaluation time, not pre-launch. Avoids stale state.

