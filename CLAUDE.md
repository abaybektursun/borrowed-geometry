# Project: ntm-frozen-gemma (Borrowed Geometry)

## Data Catalog System

All experiment results are indexed in `results/catalog.jsonl`. This is the single source of truth for finding and comparing runs.

### Quick start

```python
from scripts.runs import load_catalog, query, load_metrics

catalog = load_catalog()  # 58 runs

# Find runs by task, ablation, seed, backbone
ca_runs = query(catalog, task="ca_rule90")
a5_copy = query(catalog, task="copy", ablation="A5")
gemma_runs = query(catalog, backbone="gemma", seed=42)

# Multiple ablations (OR)
controls = query(catalog, task="ca_rule90", ablation=["CA_A0_r90", "CA_A5_r90", "CA_A0L_r90"])

# Access inline summary (no file I/O)
for r in controls:
    print(f"{r['ablation']} s{r['seed']}: L30={r['final_eval'].get('30')}")

# Load full metrics.json when you need train curves or per-step eval
m = load_metrics("CA_A5_r90/42")
steps = [e["step"] for e in m["eval"]]
l30 = [e["per_length_err"]["30"] for e in m["eval"]]
```

### CLI usage

```bash
# Rebuild catalog after adding new metrics.json
python -m scripts.build_catalog

# Quick queries with jq
cat results/catalog.jsonl | jq -c 'select(.task=="copy" and .ablation=="A5")'
```

### Catalog fields

| Field | Type | Description |
|-------|------|-------------|
| `run_dir` | str | Path relative to results/ (e.g. `"CA_A5_r90/42"`) |
| `task` | str | `"copy"`, `"assoc_recall"`, `"ca_rule90"`, `"addition"`, etc. |
| `ablation` | str | From config (e.g. `"A0"`, `"CA_A5_r90"`, `"CA_FRT_r90"`) |
| `seed` | int | Random seed |
| `backbone` | str | `"lstm"`, `"gemma"`, `"identity"`, `"random_gemma"`, `"frozen_random_transformer"` |
| `layers` | [int,int] | Layer range for Gemma slices (null for LSTM) |
| `hidden_dim` | int | Backbone hidden dimension |
| `final_eval` | {str:float} | Last eval per-length bit error rates |
| `best_l30` | float | Best L30 across all evals |
| `status` | str | `"complete"`, `"partial"`, `"empty"` |

### Adding a new run

1. Run training: `python -m src.train --config configs/NEW.yaml`
2. Commit metrics.json to the branch, merge to main
3. Rebuild catalog: `python -m scripts.build_catalog`
4. Commit updated catalog.jsonl

The catalog uses JSONL format with `.gitattributes merge=union` — parallel agents adding different runs will auto-merge cleanly.

## File layout

```
results/           # One dir per run: {ablation}/{seed}/metrics.json
  catalog.jsonl    # Machine-readable index (regenerable)
configs/           # YAML configs for each run
scripts/
  build_catalog.py # Regenerate catalog.jsonl
  runs.py          # Python loader API
  analyze.py       # CLI analysis tool
src/               # Training code
logs/              # Per-agent logs
  agent-1/
  agent-2/
  agent-3/
experiments/
  reports/         # Experiment write-ups
```

## Compute boxes

| Box | Host | GPU | Owner |
|-----|------|-----|-------|
| H100 | ubuntu@192.222.53.218 | 1x H100 80GB | agent-1 / primary |
| GH200-WA | ubuntu@192.222.50.71 | 1x GH200 480GB | agent-2 |
| GH200-2 | ubuntu@192.222.50.115 | 1x GH200 480GB | agent-3 |

## Rules

- Never use `git add -A`
- No try/catch — fail loud, trace visible
- Keep code simple — simplicity is a religious priority
- Never use default/assumed LLM model names — search online first
