# Data Catalog System

All experiment results are indexed in `results/catalog.jsonl` — a single machine-readable file that catalogs every run across all agents, tasks, and ablations.

## Why

- 58 runs across 3 agents, 6 tasks, 7 backbone types
- Without the catalog, finding runs requires branch-hopping or scanning directories
- Research agents need programmatic access to compare runs for paper writing and visualization

## Python API

```python
from scripts.runs import load_catalog, query, load_metrics

catalog = load_catalog()

# Find runs by any field
ca_runs = query(catalog, task="ca_rule90")
a5_copy = query(catalog, task="copy", ablation="A5")
gemma_s42 = query(catalog, backbone="gemma", seed=42)

# Multiple values = OR
controls = query(catalog, task="ca_rule90", ablation=["CA_A0_r90", "CA_A5_r90", "CA_A0L_r90"])

# Inline summary — no file I/O needed
for r in controls:
    print(f"{r['ablation']} s{r['seed']}: L30={r['final_eval'].get('30')}")

# Full metrics.json when you need train curves or per-step eval history
m = load_metrics("CA_A5_r90/42")
steps = [e["step"] for e in m["eval"]]
l30 = [e["per_length_err"]["30"] for e in m["eval"]]
```

## CLI

```bash
# Rebuild catalog after adding new metrics.json
python -m scripts.build_catalog

# Quick queries with jq
cat results/catalog.jsonl | jq -c 'select(.task=="copy" and .ablation=="A5")'

# Count runs by task
cat results/catalog.jsonl | jq -s 'group_by(.task) | .[] | {task: .[0].task, count: length}'
```

## Catalog Fields

| Field | Type | Description |
|-------|------|-------------|
| `run_dir` | str | Path relative to `results/` (e.g. `"CA_A5_r90/42"`) |
| `task` | str | `"copy"`, `"assoc_recall"`, `"ca_rule90"`, `"addition"`, `"repeat_copy"`, `"game_of_life"` |
| `ablation` | str | From config (e.g. `"A0"`, `"CA_A5_r90"`, `"CA_FRT_r90"`) |
| `seed` | int | Random seed |
| `backbone` | str | `"lstm"`, `"gemma"`, `"identity"`, `"random_gemma"`, `"frozen_random_transformer"`, `"mini_transformer"`, `"mixed_layer"` |
| `layers` | [int,int] or null | Layer range for Gemma slices |
| `hidden_dim` | int | Backbone hidden dimension |
| `adapter` | bool | FiLM adapter enabled |
| `ntm` | bool | NTM enabled |
| `total_steps` | int | Planned training steps |
| `final_step` | int | Actual last eval step |
| `eval_lengths` | [int] | Evaluated sequence lengths |
| `final_eval` | {str: float} | Last eval per-length bit error rates |
| `best_l30` | float or null | Best L30 across all eval checkpoints |
| `best_l30_step` | int or null | Step where best L30 occurred |
| `train_loss_final` | float | Final training loss |
| `status` | str | `"complete"`, `"partial"`, `"empty"` |

## Running a New Experiment

### 1. Create a config

Copy an existing config from `configs/` and modify it. Naming convention:

```
configs/{TASK}_{ABLATION}_s{SEED}.yaml     # e.g. CA_A5_r90_s42.yaml
configs/{ABLATION}_s{SEED}.yaml            # e.g. A0_s1337.yaml (copy task, implicit)
configs/{ABLATION}_{TASK}.yaml             # e.g. A5_assoc_recall.yaml
```

Set `out_dir` to match the results directory structure:

```yaml
out_dir: results/{TASK}_{ABLATION}/{SEED}   # e.g. results/CA_A5_r90/42
```

For the default copy task, omit the task prefix:

```yaml
out_dir: results/{ABLATION}/{SEED}          # e.g. results/A5/42
```

### 2. Deploy and run on compute box

```bash
# Sync code to compute box
rsync -avz --exclude='.git' --exclude='results' --exclude='__pycache__' \
  /path/to/ntm-frozen-gemma/ ubuntu@HOST:~/ntm/repo/

# Run on GPU
ssh ubuntu@HOST "cd ~/ntm/repo && nohup python3 -m src.train \
  --config configs/YOUR_CONFIG.yaml --device cuda > /tmp/YOUR_RUN.log 2>&1 &"
```

### 3. Collect results

```bash
# rsync metrics.json back to local
rsync -avz ubuntu@HOST:~/ntm/repo/results/YOUR_RUN/SEED/metrics.json \
  results/YOUR_RUN/SEED/

# Optional: rsync instr.jsonl (stays gitignored, local-only backup)
rsync -avz ubuntu@HOST:~/ntm/repo/results/YOUR_RUN/SEED/instr.jsonl \
  results/YOUR_RUN/SEED/
```

### 4. Commit and update catalog

```bash
git add results/YOUR_RUN/SEED/metrics.json configs/YOUR_CONFIG.yaml
git commit -m "data: YOUR_RUN complete — brief description of result"

python -m scripts.build_catalog
git add results/catalog.jsonl
git commit -m "catalog: add YOUR_RUN"
```

### 5. Log your work

Write a log entry in `logs/agent-{N}/` with timestamp and findings:

```
logs/agent-2/2026-04-16T1430Z--short-description.md
```

For significant experiments, write a report in `experiments/reports/`:

```
experiments/reports/2026-04-16-experiment-name.md
```

## Merge Safety

The catalog uses JSONL format (one line per run, sorted by `run_dir`). `.gitattributes` sets `merge=union` so parallel agents adding different runs auto-merge without conflicts. If a conflict does occur, re-run `build_catalog.py` — the catalog is a regenerable cache.

## Files

| File | Purpose |
|------|---------|
| `results/catalog.jsonl` | The index (28KB, 58 runs, regenerable) |
| `scripts/build_catalog.py` | Regenerates catalog from `results/**/metrics.json` |
| `scripts/runs.py` | Python API: `load_catalog()`, `query()`, `load_metrics()` |
| `scripts/analyze.py` | CLI analysis tool (uses `**/metrics.json` glob) |
