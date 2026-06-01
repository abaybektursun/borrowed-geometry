# Naming + organization standard — frozen on 2026-04-27

**Goal**: every artifact (checkpoint, mask, learning curve, log line) has exactly one canonical location and name. From any single file, you can recover: which run produced it, which phase, which seed, which config, which git SHA, which iteration.

**Status**: binding. All code that creates artifacts must conform. Anything that violates is a bug.

---

## 1. Run ID format

```
{phase}__{exp}__s{seed}__{iso_ts}
```

| field | content | example |
|---|---|---|
| `phase` | one of `phase1` / `phase1b` / `phase2_es` / `iql_cube_double` | `phase1` |
| `exp` | short experiment code, derived from config `ablation` field, no spaces, no slashes | `E0_AM_navigate_singletask` |
| `seed` | int from config | `s42` |
| `iso_ts` | UTC ISO compact: `YYYYMMDDTHHMMZ` (minutes precision; collision-free for humans) | `20260428T0900Z` |

**Full example**: `phase1__E0_AM_navigate_singletask__s42__20260428T0900Z`

**Phase 2 ES rule**: `phase2_es` runs do NOT encode the parent Phase 1 run in the run_id (would balloon the string). Instead, `parent_run_id` is a registry row field. ES IDs look like `phase2_es__E0_AM_navigate_singletask__s42__20260429T1100Z` and link via `parent_run_id` to a Phase 1 run.

**Why minutes precision**: a human submitting two runs back-to-back will see different timestamps. Collision risk only exists if a script submits two identical (phase, exp, seed) within the same minute — which is meaningful duplication and should fail loudly.

**Collision policy**: `insert_run` raises if the key already exists. Operator must change the seed or wait a minute.

---

## 2. Path layout

Every run owns exactly one directory:

```
/vol/data/runs/{run_id}/
  config.yaml                    ← config snapshot at submit time
  meta.json                      ← git_sha, started/ended UTC, gpu, params, dims, run_id, parent_run_id, phase
  cost.json                      ← per-run cost ledger (G6): {gpu, hours, rate_usd, cost_usd}
  metrics.json                   ← train + eval scalar series
  best_eval.json                 ← {best_iter, best_success_rate, best_ckpt_path}
  rollout_traces/                ← Phase 1 only — per-eval per-step arrays
    eval_iter_{iteration:06d}.npz   ← states, actions, rewards, dones (for that eval)
  mechanism_snapshot.npz         ← Phase 1 only, end-of-training. Single calibration batch:
                                    activations[layer, B, T, H], attention[layer, B, heads, T, T]
  checkpoints/
    last.pt                      ← atomic; self-describing (see §3)
    final.pt                     ← terminal; same dict shape as last.pt
  es_history/                    ← phase2_es only
    gen_{generation:04d}.npz     ← μ_t, fitness_t (per-eval array), wall_clock_at_gen
    pareto.json                  ← post-hoc top-k masks by fitness, computed at end
```

**Rule**: nothing belongs to a run lives outside `runs/{run_id}/`. No "shared" outputs. Only inputs (gemma-weights, gemma_stats.pt) live elsewhere.

---

## 3. Checkpoint dict — self-describing

Every `last.pt` / `final.pt` MUST contain at least these keys (else it is a bug):

```python
ckpt = {
    "run_id":         "phase1__E0_AM_navigate_singletask__s42__20260428T0900Z",
    "phase":          "phase1",
    "parent_run_id":  None,           # str for phase2_es, else None
    "git_sha":        "abc1234",
    "iteration":      40000,
    "created_at":     "2026-04-28T11:23:14Z",  # UTC isoformat

    "config":         {...},          # full config dict
    "trainable":      {...},          # name -> tensor
    "optimizer":      {...},          # opt.state_dict()
    "rng":            {...},          # torch + numpy + python RNG
    "state_mean":     ndarray,
    "state_std":      ndarray,
    "goal":           ndarray,
}
```

`torch.load(path)["run_id"]` must immediately identify which experiment produced any checkpoint without external lookup.

---

## 4. Registry keys (modal.Dict, per B6 decision)

```
run:{run_id}                       → JSON-serialized run dict
eseval:{run_id}:{gen:04d}:{pop:04d}→ JSON-serialized eval dict
lock:{run_id}                      → ephemeral, used for CAS at status transitions
```

---

## 5. Config file naming

Configs in `configs/` use the same format minus timestamp:

```
configs/{phase}__{exp}__s{seed}.yaml
```

Examples:
- `configs/phase1__E0_AM_navigate_singletask__s42.yaml`
- `configs/phase1b__E0_AM_navigate_singletask__s1337.yaml`
- `configs/phase1b__E0_AM_navigate_singletask__s2024.yaml`
- `configs/phase2_es__E0_AM_navigate__sigma_0p1__N50.yaml`

The current single config (`configs/E0_AM_navigate_singletask_s42.yaml`) is **renamed to `configs/phase1__E0_AM_navigate_singletask__s42.yaml`** as part of landing this standard. No backward-compat alias.

---

## 6. ES state files — Phase 2 only

Per-generation files in `runs/{es_run_id}/es_history/gen_{NNNN}.npz` carry:

```python
np.savez(path,
    run_id=es_run_id,                 # 0-d str array
    parent_run_id=parent_run_id,      # 0-d str array (Phase 1)
    generation=g,                     # int
    mu=mu_t,                          # [n_heads]
    sigma=sigma,                      # scalar
    lr=lr,                            # scalar
    fitness=fitness_array,            # [N] for completed gens; empty for in-flight
    wall_clock_utc=isoformat_string,  # 0-d str array
)
```

Reading any single `gen_NNNN.npz` tells you:
- which ES run (`run_id`)
- which Phase-1 adapter it was searching against (`parent_run_id`)
- generation number
- ES hyperparams in effect at that gen
- the fitness vector that produced this μ

---

## 7. Cost ledger (G6) — what gets recorded

Each completed run gets `runs/{run_id}/cost.json`:

```json
{
  "run_id": "phase1__E0_AM_navigate_singletask__s42__20260428T0900Z",
  "gpu_allocated": "H100",
  "gpu_hourly_rate_usd": 3.95,
  "started_at_utc": "2026-04-28T09:00:14Z",
  "completed_at_utc": "2026-04-28T10:33:42Z",
  "wall_clock_hours": 1.55,
  "cost_usd": 6.13
}
```

Same data is mirrored in the registry row (cost_usd field). Aggregation: `sum cost_usd` over runs filtered by phase.

---

## 8. Provenance from any single artifact

Pick any file under `/vol/data/runs/`:

| from | recover |
|---|---|
| `last.pt` | run_id, phase, iteration, git_sha, config, parent_run_id |
| `gen_0017.npz` | run_id, parent_run_id (Phase 1), generation, ES hyperparams |
| `eval_iter_050000.npz` | (path encodes run_id + iteration; sibling files in same dir give phase + config) |
| `mechanism_snapshot.npz` | (path encodes run_id; sibling `meta.json` gives full provenance) |
| `cost.json` | run_id, gpu, $ |

There is never ambiguity about which experiment a file belongs to.

---

## 9. Enforcement

- **CLI submit**: validates run_id format; refuses non-conformant.
- **train_ogbench**: writes `run_id` into checkpoint dict and `meta.json`; does not silently default.
- **es_worker**: writes `run_id` + `parent_run_id` into every `gen_NNNN.npz`.
- **Registry row insert**: rejects insert if run_id already exists.

If any artifact is found in `/vol/data/runs/` whose path or contents do not conform, that's a bug — fix the producing code, regenerate.

---

## 10. Out-of-scope (deferred)

- Cross-run aggregation directory (`/vol/data/artifacts/...`) — not needed until paper assembly phase
- Figure naming standard — paper-time concern
- W&B / TensorBoard integration — not adopted; metrics.json is sufficient

Author: ab@abay.tech (Agent 4), 2026-04-27. Binding.
