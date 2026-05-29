# Pre-spend audit — OGBench spike + Modal infra

**Date**: 2026-04-27
**Trigger**: about to provision Modal account + spend on Phase 1/Phase 2.
**Reviewer**: ab@abay.tech (Agent 4) — self-audit.
**Verdict**: **DO NOT LAUNCH YET.** 7 BLOCKER + 5 HIGH-RISK issues found. Estimated cost of bugs landing in production without fixes: $700–$1000 wasted on the first spike.

Severity:
- **BLOCKER** — fix before launching any Modal job. Cost risk or correctness risk that invalidates the spike.
- **HIGH** — fix before Phase 2. Tolerable for Phase 1 but will break Phase 2.
- **MEDIUM** — known limitation; document and watch.

---

## BLOCKERS (fix before launch)

### B1. Default `target_return=0.0` is almost certainly OOD at eval

**Plan §5** sets `target_return=0.0` for sparse `-1/0` reward, claiming "best case = instant success".

**Problem**: at eval, the RTG decrement rule is `rtg_{t+1} = rtg_t - reward_t`. For reward=-1, this means RTG goes from 0 → +1 → +2 → ... after each step. **All training RTGs in the dataset are NEGATIVE** (cumulative `-1`s up to `0` at success). So at eval the model is conditioned on RTG values it never saw during training (positive), starting from t=1.

**Standard DT-on-D4RL-AntMaze recipe** (Chen et al. 2021) uses *shifted* reward (success → +1, otherwise 0) with `target_return=1.0`. RTG ranges `[0, 1]` in training, target=1 means "I expect to reach goal".

**OGBench's actual reward convention** is not pinned. From the WebFetch I had: "rewards are -1 if the goal is not reached, 0 once it is reached." If true → target_return=0 puts us in OOD-positive RTG territory at eval.

**Risk**: Phase 1 spike fails (model gets noise predictions), we score H0a FAIL, drop OGBench direction *based on a measurement bug*. Burned spike cost + wrong paper conclusion.

**Fix**:
1. Smoke test prints reward sign + RTG quantile distribution from real dataset (loader already does this — `_segment_trajectories`).
2. Set `target_return` to a value INSIDE the training RTG distribution. If RTG q99 is, say, `-50`, set target=-50.
3. Or shift reward sign at load time so RTG is non-negative.
4. Document the choice in spike log alongside the dataset reward stats.

---

### B2. `N_HEADS = 192` hardcoded magic number

**`infra/es_worker.py`** has `N_HEADS = 192   # 32 heads/layer × 6 layers`.

**Problem**: I do not know Gemma 4 31B's per-layer head count. Gemma 2 27B uses 16 heads; Gemma 1 used different. **Could be 32. Could be 16. Could be 24. Could be 48.**

If wrong:
- Mask shape mismatch → ES samples wrong-dim noise → silently wrong fitness landscape OR runtime shape error after compile.
- Population sizing rule `N ≥ 4 + 3·ln(D)` is computed against wrong D.

**Risk**: entire Phase 2 ES is meaningless if head count is wrong. ~$600 burn on noise.

**Fix**:
1. Locally read Gemma 4 31B config (e.g., `transformers.AutoConfig.from_pretrained(...)`) → confirm `num_attention_heads` per layer.
2. Make `N_HEADS` derived from the loaded backbone at parent ES run init time, persisted in `es_state.npz` alongside μ.
3. Smoke test prints attention block shapes per layer for verification.

---

### B3. Antithetic sampling logic in `es_worker.py` is wrong

**Current code**:
```python
def _mask_from_seed(mu, seed, antithetic_pair_idx):
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(mu.shape[0])
    sign = +1 if antithetic_pair_idx == 0 else -1
    alpha = mu + sign * ES_SIGMA * eps
    ...

# called with:
pair_idx = pop_idx % 2
mask_seed = (gen+1) * 1_000_003 + pop_idx
```

**Problem**: `mask_seed` includes `pop_idx`, so pop_idx=0 and pop_idx=1 derive **DIFFERENT ε** from different seeds. Antithetic sampling requires the SAME ε with opposite sign.

**Risk**: ES variance reduction broken. We'd run vanilla ES (no antithetic) thinking we have antithetic → noisier convergence, possibly more generations needed → more $.

**Fix**: pair `pop_idx` such that members of a pair share a seed:
```python
pair_id = pop_idx // 2          # 0..N/2-1
sign_id = pop_idx % 2           # 0 or 1
mask_seed = generation * 1_000_003 + pair_id
sign = +1 if sign_id == 0 else -1
```

Plus the gradient estimate in `advance_generation` must reconstruct ε once per pair (not per pop_idx) and aggregate fitnesses with correct signs.

---

### B4. Heartbeat thread not actually wired into `train_ogbench.py`

**Plan §6.1** says training worker spawns a heartbeat thread. **Implementation gap**: `src/train_ogbench.py` (already written) does NOT start a heartbeat thread. Task #15 (extend train_ogbench with resume+heartbeat) is still pending.

**Problem**: as wired today, a worker never updates `last_heartbeat` after `train_dt` initial write. Orchestrator marks `interrupted` after 5 min → re-queues → second worker also doesn't heartbeat → loop. With `max_retries=5`, the spike reaches `failed` after 5 × 5min + spawn overhead, having spent ~$10 on container churn.

Worse: if heartbeat IS missing but training IS actually running, we'd re-queue while the original is still running → multiple containers training same run → race conditions on checkpoints + double-billing.

**Risk**: $50–$100 in pointless container churn before someone notices.

**Fix**: complete task #15 — add `start_heartbeat(run_id)` call inside `train()` BEFORE the training loop. Stop event in finally block.

---

### B5. `out_dir` collision — two runs with same config overwrite each other

**`infra/resume.py:patch_config_paths`** sets:
```python
cfg["out_dir"] = str(Path(out_dir_root) / Path(cfg["out_dir"]).name)
```

Config's `out_dir: runs/E0_AM_navigate_singletask_s42` → patched to `/vol/data/runs/E0_AM_navigate_singletask_s42`.

**Problem**: every submit using the same config writes to the same volume path. Re-submit a run (after a fix, or for a new seed) → silently overwrites previous run's checkpoints, metrics, logs.

Even worse: Phase 1b n=3 (3 seeds) — if all configs share an out_dir basename, parallel writes corrupt each other.

**Risk**: lost results, ckpt corruption, paper-blocking data loss after $20+ spent.

**Fix**: use `run_id` (which is unique by construction — has timestamp) as the out_dir name:
```python
cfg["out_dir"] = str(Path(out_dir_root) / run_id)
```

Pass `run_id` into `patch_config_paths`.

---

### B6. SQLite on Modal Volume across concurrent containers — consistency model uncertain

**Plan §7** persists `registry.sqlite` on `runs-db` volume. Multiple containers (ES Phase 2 N=50 parallel + orchestrator scheduled tick) write to it concurrently.

**Problem**: Modal Volumes commit on volume `commit()` calls or container shutdown. Mid-container writes are container-local and may not be visible across containers immediately. SQLite WAL adds a separate `-wal` file that needs to sync atomically with the main file.

Failure modes:
- Worker writes heartbeat → not visible to orchestrator → spurious interrupt.
- ES worker A writes fitness for (gen=3, pop=7); ES worker B reads stale fitness → recomputes ES update with hole.
- Concurrent INSERT INTO es_evals from orchestrator while workers UPDATE → SQLite locking errors.
- Volume reload between workers loses uncommitted WAL.

**Risk**: state corruption, lost runs, wrong ES updates → catastrophic if it lands in production.

**Fix options** (pick one before launch):
1. **Use `modal.Dict`** for run state (key-value store with consistency guarantees). Refactor registry CRUD to dict ops. Loses SQL queries — ok, can list-and-filter in Python.
2. **Single writer**: orchestrator owns the registry; workers send heartbeats / completion via Modal queue / function-call return values. Big refactor.
3. **Hosted Postgres** (e.g., Neon, Supabase free tier): proper concurrent writes. ~5 min setup, env var with connection string.

Recommend (3) for production simplicity.

---

### B7. `score_mask()` is a placeholder returning NaN

**`infra/es_worker.py`**: the actual head-ablation forward pass is not implemented. `fitness = float("nan")  # placeholder`.

**Problem**: Phase 2 cannot run. If submitted, every fitness eval returns NaN, `advance_generation` fails on the NaN guard → parent run marked failed after one generation. Cost: ~$10 of wasted spawns before the failure.

Documented as "wire at gate-eval time" but **the plan §9 budget assumes `score_mask` works**. Phase 2 cost estimate ($400-1000) is fictional until the implementation lands.

**Fix**: write the real `score_mask` body. Requires:
- Load Phase 1 trained adapter checkpoint.
- Build a head-mask attention hook on `GemmaSlice` (per-head output gating).
- Run `evaluate_ogbench()`-style rollouts on N episodes.
- Return success rate.

This is real implementation work. Don't budget Phase 2 until done.

---

## HIGH-RISK (fix before Phase 2 launch)

### H1. OGBench dataset key + reward sign + goal shape — all unverified

**Loader** (`src/tasks/ogbench_dataset.py`) is defensive (prints all keys, fails loud on missing goal attribute). Good.

But:
- `valids` field semantics assumed (boundary marker) — could be different.
- Goal shape assumed to be ~27-d (full state) — could be 2-d (xy only) or other.
- Reward sign assumed `-1/0` — see B1.
- Stats matcher reusable across new state-dim — verified by code review (operates on hidden_dim 5376), low risk but worth confirming under real load.

**Fix**: free smoke test (no GPU, just `pip install ogbench` + load) on local laptop. Dump everything. ~10 minutes work, $0.

---

### H2. EAP-IG / Walker2d "top-k heads" reference for H1c is undefined

**Plan §9.4** H1c claims "ES Pareto top-k vs EAP-IG attribution top-k, Jaccard ≥ 0.7". 

**Problem**: We don't have EAP-IG attribution data for AntMaze yet. We have it for copy/AR/Dyck-2/CA per `mechanism_analysis.md`. Walker2d's specific ranking isn't even documented in our memory.

**Fix**: before scoring H1c, run EAP-IG on the trained DT adapter for AntMaze. ~$5 added cost. Plan should require this as a Phase 2 prerequisite.

---

### H3. Modal Volume for `gemma-weights` — 6 GB upload not yet planned

**Plan §7** assumes `gemma-weights` volume is uploaded with `create_if_missing=False`.

**Problem**: 6 GB of L24-29 shards must be uploaded once. No plan step covers this. First Phase 1 spike will fail with "volume not found" if not uploaded.

**Fix**: explicit pre-launch step: `modal volume create gemma-weights && modal volume put gemma-weights ./gemma-l24-29/`. Document in `infra/README.md` or a separate ops doc.

---

### H4. torch.compile cache shared across GPU architectures

**`modal_app.py`**: `TORCHINDUCTOR_CACHE_DIR=/vol/jit` shared across all workers regardless of GPU.

**Problem**: torch.inductor compiles per-GPU-arch. B200 (Blackwell, sm_100) and H100 (Hopper, sm_90) need different kernels. Sharing cache → cache miss on every cross-arch swap → 3-5 min recompile per worker × N workers.

**Cost impact at Phase 2 N=50**: if half the population lands on H100 (B200 fallback), 25 × 5 min = 125 min wasted. At $3.95/hr × 25 GPUs = ~$25 wasted per generation × 50 generations = $1250. **Could double the Phase 2 budget.**

**Fix**: namespace cache by GPU arch:
```python
import torch
arch = torch.cuda.get_device_capability()  # e.g. (9, 0) for H100, (10, 0) for B200
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/vol/jit/sm{arch[0]}{arch[1]}"
```

---

### H5. Modal API uncertainty in orchestrator

**`infra/orchestrator.py:_spawn_train_dt`** assumes `train_dt.with_options(gpu=gpu).spawn(...)` returns a call object with `.object_id`, raising `OutOfStockError` synchronously on capacity-fail.

**Problem**: I have not verified Modal's exact `.spawn()` semantics. Possible behaviors:
- Async: spawn returns immediately, capacity-fail surfaces later inside the worker.
- Sync: spawn raises before returning.
- Returns a future-like that yields error on `.get()`.

If async, my orchestrator never sees the capacity-fail directly — it shows up as worker-failed-without-heartbeat. The fallback algorithm needs to detect this case via the worker's error_msg, not synchronous spawn exception.

**Fix**: read Modal docs / test with a known-failing GPU type. Update `dispatch()` accordingly. Or wrap spawn in try/except that maps known Modal exceptions to fallback.

---

## MEDIUM (document, watch)

### M1. Goal-aug for singletask is constant → adds noisy zero channels after norm

For `singletask-task1`, goal is fixed. Joint normalization makes goal channels have std≈0, σ_norm = std + 1e-6 → effectively divides by epsilon, amplifying any tiny variation. Adapter sees noisy unit-norm-ish goal channels.

Practically: probably fine since adapter learns to ignore. But could hurt iter-10K convergence.

Watch: if iter-10K eval is at chance (10-20% success), try state-only obs.

### M2. `evaluate_ogbench()` runs 50 episodes serially per eval point

50 episodes × ~400 steps × 10 eval points = 200K Gemma forwards per Phase 1 run. At ~10ms per forward = ~30 min eval overhead in a 1.5h run. ~30% of training time burned on eval.

Watch: if Phase 1 wallclock is much higher than estimate, drop `num_eval_episodes` to 30 between final, run 50 only at last eval.

### M3. Per-heartbeat SQLite reconnect — not free

Heartbeat thread opens fresh SQLite connection every 30s. With 50 concurrent ES workers, that's 100 reconnects/min into a Modal-volume-backed SQLite. Cumulative load may degrade orchestrator queries.

If we move to `modal.Dict` (per B6 fix), this becomes a non-issue.

### M4. RNG state not yet saved with checkpoints

Plan §6.1 says save `torch.random.get_rng_state()` etc. with each ckpt. `infra/resume.py:save_rng_state()` exists but isn't called from `train_ogbench.py`. Resume after preemption will be non-deterministic.

Defer to task #15. Low-impact for n=1 spike (we're not claiming bit-determinism), real concern for n=3 Phase 1b.

### M5. No cost dashboard / runaway-detection

Worker checks `(now - started_at) * gpu_hourly_rate > budget_usd` every heartbeat. If heartbeat is broken (B4) or worker code crashes pre-budget-check, runaway is possible. Modal's own cost dashboard is the backstop, but human reaction time is hours.

Add: orchestrator `tick()` aggregates total active-run spend; if > project_total_budget_usd, refuses new spawns. Simple Python aggregate over `runs` table.

---

## Pre-launch checklist (every item must be ✓ before any submit)

- [ ] **B1** target_return verified against actual OGBench reward sign (smoke test output)
- [ ] **B2** N_HEADS confirmed via Gemma 4 31B config (local AutoConfig) + persisted in es_state
- [ ] **B3** antithetic sampling fixed (paired pop_idx logic)
- [ ] **B4** heartbeat thread wired into `train_ogbench.train()` (task #15)
- [ ] **B5** out_dir uses run_id, not config basename (`patch_config_paths`)
- [ ] **B6** SQLite-on-volume replaced by modal.Dict OR external DB OR single-writer-via-queue
- [ ] **B7** `score_mask()` body implemented + smoke-tested locally
- [ ] **H3** `gemma-weights` volume created + uploaded
- [ ] **H4** TORCHINDUCTOR_CACHE_DIR namespaced per GPU arch
- [ ] **H5** Modal `.spawn()` semantics verified; fallback algorithm tested with a known-fail GPU
- [ ] free smoke test on laptop: ogbench dataset shapes/keys, reward sign, goal shape, RTG quantiles
- [ ] **single-run pilot** ($10–$20 budget): submit ONE phase1 run, verify full state machine end-to-end (pending → queued → running → completed, ckpts written, metrics persisted, registry transitions correct) before any multi-run submission

---

## Cost ceiling proposal

Set hard caps in `runs.budget_usd` defaults:

| phase | per-run cap | aggregate cap |
|---|---|---|
| phase1 single-seed | $20 | $20 |
| phase1b n=3 | $20 | $60 |
| phase2_es parent | $1000 | $1000 |

With B1–B7 unfixed, do not raise caps above these. Worker-side budget enforcement (per M5) prevents single-run runaway.

---

## Recommended order of operations

1. Free smoke test on laptop: ogbench dataset structure (no GPU spend).
2. Verify Gemma 4 31B head count locally (no GPU spend).
3. Fix B1, B3, B4, B5 (code edits, no GPU spend).
4. Decide B6 strategy (architecture decision, no spend).
5. Implement B7 score_mask (code, can be tested locally with a CPU fake of head-ablation).
6. Set up Modal account + upload Gemma weights (H3, ~$0–5 for upload).
7. Single-run pilot Phase 1 ($10–$20 budget). Verify end-to-end.
8. If pilot OK → Phase 1b n=3 (~$60).
9. Score H0a/b/c.
10. If H0a PASS → fix H4, H5, then Phase 2 ES (with $1000 cap).

**Total spend before pilot success: $0–$5** (Modal volume upload only).
**Total spend at pilot success: $10–$25.**
**Total spend through Phase 1b: ~$80.**
**Phase 2 unlocked only after Phase 1b passes H0a.**

This is the proper sequence. Don't shortcut.

Author: ab@abay.tech (Agent 4), 2026-04-27.
