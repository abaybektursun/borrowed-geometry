# Experiment manifest schema

Each experiment = one YAML file in `experiments/`. Filename must match `id`.

## Fields

```yaml
id: A5_copy_s42              # must equal filename stem
config: configs/A5.yaml      # path to training config (config carries seed + out_dir)
slot: heavy                  # light | heavy (determines which launcher claims it)
status: queued               # queued | running | done | failed
owner: null                  # set by `orch claim`
host: null                   # set by `orch claim` (h100 | gh200 | ...)
```

Note: `seed` and `out_dir` live in the referenced config yaml, not the manifest. To run the same ablation at a new seed, add a new config file (e.g. `configs/A5_s99.yaml`) and a new manifest entry pointing to it.

## Slot taxonomy

- `light`: A0 LSTM, A1 identity. Low VRAM (~2 GB). Any launcher slot.
- `heavy`: A2/A3/A4/A5 (frozen or random Gemma slice). ~12-18 GB per run.

## State machine

```
queued → running → done
          ↓
         failed → (human) → queued (via `orch release`)
```

Transitions happen only through `orch.py`. Never edit status by hand except via `orch release <id>` for stale recovery.

## Legacy runs

Runs that completed before this manifest system are marked:
- `status: done`
- `owner: legacy-primary` or `legacy-fork`
- `host: h100` or `gh200`

They were never "claimed"; they are historical. Do not touch.

## In-flight runs (active at migration time)

- `status: running`
- `owner: legacy-<agent>`
- `host: <box>`

Launcher will not claim `running` entries. When the legacy process finishes, run `python orch.py done <id>` to close, or `orch.py fail <id>` + `orch.py release <id>` to requeue.
