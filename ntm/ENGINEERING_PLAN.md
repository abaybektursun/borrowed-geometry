# Engineering Execution Plan (v3)

Scientific design: see `EXPERIMENT_PLAN.md`. This doc = engineering logistics only.

**Scope**: v1 minimum = 4 ablations × 1 task × 2 seeds = **8 runs**. Extend only if v1 wins.

**Assumption**: solo dev (flat file layout, no parallel-team scaffolding). If team ≥ 2, add back `src/interfaces.py` Protocol layer from v2 as a Sprint 0 interface freeze.

---

## Repo layout (one file per concern, flat)

```
ntm-frozen-gemma/
├── EXPERIMENT_PLAN.md
├── ENGINEERING_PLAN.md
├── pyproject.toml              # uv, torch, transformers, safetensors, huggingface_hub, omegaconf
├── src/
│   ├── constants.py            # fetched config.json values — hidden_dim, num_layers, head_dim, layer_types
│   ├── ntm.py                  # memory ops + read/write heads + NTMController
│   ├── backbone.py             # gemma_slice + random_slice + identity + lstm + input-stats matcher
│   ├── adapter.py              # FiLM adapter
│   ├── task.py                 # copy task (other tasks deferred)
│   ├── model.py                # Model: input_enc → stats_matcher → backbone → adapter → heads → NTM → output
│   └── train.py                # train loop + length-gen eval + CLI entry
├── configs/                    # OmegaConf yaml
│   ├── A0.yaml                 # LSTM baseline
│   ├── A1.yaml                 # identity backbone
│   ├── A2.yaml                 # random-init Gemma slice
│   └── A5.yaml                 # main: frozen Gemma L24-29
├── scripts/
│   ├── calibrate_stats.py      # one-time: collect Gemma text activation stats at L24 input
│   ├── download_gemma_slice.py # shard-selective HF download
│   └── scp_backup.sh           # post-checkpoint backup to local (mandatory)
├── data/
│   └── gemma_stats.pt          # mean_ref, std_ref for InputStatsMatcher
└── results/{ablation}/{seed}/
    ├── metrics.json            # per-step train loss, per-length eval error, attention entropy
    └── checkpoint.pt           # final weights only
```

~8 source files. No sub-directories. No `tests/` tree — smoke tests via `if __name__ == "__main__"` at module bottom.

---

## Sprint 0.5 — HARD GATE, do first

**Pull real Gemma 4 31B config.json** before writing any other code.

```python
# scripts/fetch_config.py
from huggingface_hub import hf_hub_download
import json
p = hf_hub_download("google/gemma-4-31B", "config.json")
cfg = json.load(open(p))
# Write src/constants.py with:
#   HIDDEN_DIM, NUM_LAYERS, NUM_KV_HEADS_SLIDING, NUM_KV_HEADS_GLOBAL,
#   HEAD_DIM_SLIDING, HEAD_DIM_GLOBAL, INTERMEDIATE_SIZE, LAYER_TYPES,
#   GEMMA_MODEL_ID (verify exact repo id casing)
```

Everything downstream imports from `constants.py`. No number is hardcoded outside this file.

Also verify HF class name is `Gemma4DecoderLayer` (or whatever transformers 5.5+ exposes) — one import test.

---

## Module contracts (flat, no Protocol)

```python
# src/ntm.py
class NTMController(nn.Module):
    def __init__(self, hidden_dim: int, N: int = 128, M: int = 20): ...
    def init_state(self, batch_size, device) -> NTMState: ...
    def step(self, h_t: Tensor, state: NTMState) -> tuple[Tensor, NTMState]: ...

# src/backbone.py
class GemmaSlice(nn.Module):      # frozen contiguous layers
    def __init__(self, start: int, end: int, dtype=torch.bfloat16): ...
    def forward(self, x: Tensor, state: BackboneState) -> tuple[Tensor, BackboneState]: ...

class IdentityBackbone(nn.Module):  # for A1
    def forward(self, x, state): return x, state

class RandomSlice(GemmaSlice):    # same path, random init, careful scale
    ...

class LSTMBackbone(nn.Module):    # for A0 — NOT forced through GemmaSlice interface
    def __init__(self, hidden_dim: int = 256): ...
    def forward(self, x, state): ...

class InputStatsMatcher(nn.Module):
    def __init__(self, mean_ref, std_ref): ...
    def forward(self, x): ...

# src/adapter.py
class FiLMAdapter(nn.Module):
    def __init__(self, dim: int, bottleneck: int = 512, cond_dim: int = 20):
        # FiLM between W1 and W2 (matches EXPERIMENT_PLAN order)
    def forward(self, x, cond): ...

# src/task.py
class CopyTask:
    input_dim = 10  # 8 payload + start + end
    output_dim = 8
    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch: ...

# src/model.py
class Model(nn.Module):
    """Owns all recurrent state. Single forward does T-step BPTT rollout + loss."""
    def __init__(self, config): ...
    def forward(self, batch: TaskBatch) -> tuple[Tensor, dict]:
        # init backbone state + ntm state
        # for t in T: encode → stats_match → backbone → adapter → heads → ntm.step → decode → accumulate loss
        # return (loss, metrics)
```

State ownership: `Model` owns `BackboneState` + `NTMState` internally. Training loop is trivial: `loss, metrics = model(batch); loss.backward()`.

No Protocol classes. Duck typing. If team grows past 1 engineer, add back `src/interfaces.py` from v2 at that point.

---

## Task list (ordered, solo dev)

Mark each complete before starting next. No parallelism.

### Phase 1 — Foundation

1. **Sprint 0.5**: fetch real Gemma 4 31B config, write `src/constants.py`. Verify HF class name. Hard gate.
2. **`src/ntm.py`**: memory ops (content/interp/shift/sharpen/read/write) + ReadHead + WriteHead + NTMController. Smoke test: overfit length-5 copy to <1e-4 in <1000 steps with hand-wired controller.
3. **`src/task.py`**: CopyTask. Smoke test: determinism, shape correctness, one sample printed.
4. **`src/backbone.py` (LSTM only)**: LSTMBackbone for A0. No Gemma yet.
5. **`src/adapter.py`**: FiLMAdapter. Smoke test: W2 zero-init → output = input.
6. **`src/model.py`**: full Model class with LSTM backbone path. Smoke test: 100-step dry run on CPU, loss decreases.
7. **`src/train.py`**: AdamW loop, grad clip 10, bf16 autocast, eval every 2000, checkpoint at end, JSON metrics log, CLI entry `python -m src.train --config configs/A0.yaml`.
8. **A0 run**: train LSTM baseline on T1 copy to completion. Establishes "NTM learns copy at all" bar.

**Gate**: A0 must converge on length-20 copy with <10% per-bit error. If not, NTM impl is broken — debug before touching Gemma.

### Phase 2 — Gemma integration

9. **`scripts/download_gemma_slice.py`**: read `model.safetensors.index.json`, filter weight_map to `layers.{24..29}.*`, download only matching shards via `hf_hub_download`. Measure actual download size.
10. **`src/backbone.py` GemmaSlice**: instantiate `Gemma4DecoderLayer × 6` bare, load target tensors, `requires_grad_(False)`, bf16. Smoke test: forward dummy batch on H100, assert no NaN, assert `requires_grad=False` on frozen params, print shapes.
11. **`scripts/calibrate_stats.py`**: forward Gemma 4 31B on 1000 tokens of text (any corpus), collect mean/std at L24 input, save to `data/gemma_stats.pt`. Runs once.
12. **`src/backbone.py` InputStatsMatcher**: load stats, affine normalization. Smoke test: identity stats → pass-through; real stats → output matches reference distribution.
13. **`src/backbone.py` IdentityBackbone + RandomSlice**: trivial. RandomSlice uses Gemma init scale, not N(0,1). Smoke test: RandomSlice forward produces finite outputs.
14. **`src/model.py`**: plug backbone + stats matcher + adapter into Model. CPU dry-run on LSTM still works (regression check), GPU path ready.

### Phase 3 — Stage 0 profile

15. **Profile run**: A5 config, batch=32, seq_len=40, 10 warmup + 10 measured steps. Print wall time/step, peak GPU memory, KV cache size per layer. **Gate**: step < 100ms AND memory < 60GB or cut batch/length.

### Phase 4 — Stage 1 v1 run

16. **Write 4 configs**: A0/A1/A2/A5. Same training HP. Differ only in backbone selection.
17. **Run sequence** (no parallelism — shared H100): A0→A1→A2→A5, seeds {42, 1337} each. 8 runs total. `scp_backup.sh` after each checkpoint.
18. **Analyze**: per-length error curves, sample efficiency, attention entropy. Gate: A5 beats {A0, A1, A2} cleanly.

### Phase 5 — Stage 2+ (only if Phase 4 wins)

Deferred. Add A3/A4 early/late, A6/A7 band width, A8/A9 stratified, multi-task, E2B scale — each as a separate ticket.

---

## What NOT to build (enforcement list)

Question every requirement. If it doesn't serve the 8-run v1, delete.

- ❌ `src/interfaces.py` Protocol layer (solo dev)
- ❌ Sprint 0 interface freeze ceremony (solo)
- ❌ `src/eval/` as separate module — inline in train.py
- ❌ `plots.py` — one-liner matplotlib post-hoc if needed
- ❌ `wandb` — stdout + metrics.json is enough
- ❌ Makefile — `uv run python -m src.train --config ...`
- ❌ CI workflow — `python -m src.train ... --dry-run` locally
- ❌ `tests/` tree — smoke tests inline in `if __name__ == "__main__"`
- ❌ ConcatAdapter (A10 variant) — A10 deferred
- ❌ Gemma 3 27B warmup validator — directly validate on 31B via shard-selective download
- ❌ Gemma 4 E2B fallback — different arch (MatFormer+PLE), wrong validator
- ❌ `BackboneWithAdapters` wrapper class — inline composition in `Model`
- ❌ Repeat-copy, assoc recall, priority sort tasks — T2/T3/T4 deferred
- ❌ `A_in` adapter — stats matcher does input alignment
- ❌ Per-ablation HP tuning
- ❌ Hydra (use OmegaConf, simpler)
- ❌ Multi-GPU / distributed — single H100 is enough
- ❌ Custom CUDA kernels — torch.compile handles fusion
- ❌ Fallback / try-except / "graceful degradation" — fail loud, trace
- ❌ Diagnostic metrics beyond per-length error + frozen attention entropy

---

## Risk register (load-bearing only)

| Risk | Mitigation |
|---|---|
| Gemma shard/class loading fails | Sprint 0.5 verifies repo id + class name before code |
| KV cache OOD collapse | InputStatsMatcher (core deliverable), monitor per-layer entropy |
| NTM gradient truncation | Clip 10, γ≈1 init, no in-place memory ops |
| A2 random-init NaN | Gemma init scale not N(0,1), verify finite forward before training |
| Stage 0 OOM / slow | Gate before Stage 1, cut batch/length if needed |
| H100 ephemeral data loss | `scp_backup.sh` after every checkpoint, mandatory |

Other risks (FiLM saturation, adapter collapse, shift degeneracy) — add to monitoring only if a specific run plateaus.

---

## Done-when

- **Phase 1**: A0 LSTM converges on length-20 copy, <10% per-bit error
- **Phase 2**: GemmaSlice loads real weights, forward on H100, no NaN, frozen params
- **Phase 3**: profile within budget (step < 100ms, memory < 60GB)
- **Phase 4**: 8 runs complete, metrics.json per run, length-gen curves plotted post-hoc
- **Gate**: A5 beats A0/A1/A2 on length-gen at lengths beyond training → Phase 5. Else stop.
