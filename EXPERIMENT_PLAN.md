# NTM on Frozen Gemma 4 — Experiment Plan

## v3 — The Algorithm pass (question every requirement, delete every step)

Cuts applied after asking "do we actually need this to test the hypothesis":

- **Ablations 12 → 4**: only {A0 LSTM, A1 identity, A2 random-init, A5 valley}. Extended set (A3/A4 early/late, A6/A7 band width, A8/A9 stratified, A10/A11 FiLM variants) deferred until v1 signal exists.
- **Tasks 4 → 1**: T1 copy only. T2/T3/T4 deferred.
- **Adapters 2 → 1**: dropped A_in (redundant with input-stats matcher which already aligns to frozen manifold). Only A_out after frozen stack.
- **FiLM cond 276 → 20**: r_{t-1} only, dropped w_read/w_write concat. Simpler, fewer params. Add back if adapter underfits.
- **Stages 4 → 2**: Stage 0 profile + Stage 1 v1 run. Stage 2+ deferred until v1 wins.
- **Seeds 3 → 2**: third seed only if v1 variance high.
- **Total steps 200k → 50k**: extend only if loss still decreasing.
- **Diagnostics trimmed**: per-length error + frozen attention entropy only. Memory norm / adapter ratio / shift entropy added only when debugging.
- **Directly on 31B**: no warmup model. Shard-selective download makes 31B iterable.
- **No wandb, no hydra, no matplotlib, no einops**: stdout + `metrics.json`, OmegaConf, post-hoc plot.
- **Repo layout flattened**: one file per concern in `src/`, no sub-directories. No separate `tests/` tree until v1 ships — smoke tests inline.
- **Trainable param count**: now ~8.8M (31B) after A_in drop and FiLM cond shrink, down from ~14.9M.

v1 total: **8 runs** (4 ablations × 2 seeds × 1 task). Everything else deferred to "if v1 wins".

## Audit changelog (v2)

Fixes applied after audit:
- **Gemma 4 E2B real config fetched** — 35 layers, hidden=1536, PLE enabled, num_kv_shared_layers=20, 4+1 layer pattern (globals at {4,9,14,19,24,29,34}). "Gemma 4 E2B 270M" was fabricated — E2B = ~2B effective via PLE offload, not 270M. Scale-specific valley band is now L14-L19.
- **Gemma 4 31B real config verified** — hidden=5376, 60 layers, head_dim 256 sliding / 512 global (NOT 128), 5+1 pattern, globals at {5,11,17,23,29,35,41,47,53,59}. L29 is a global layer ✓ (audit confirmed pattern alignment).
- **Trainable param count corrected** — was "~8M", now ~14.9M (31B config) / ~4.6M (E2B config). Itemized.
- **KV cache math corrected** — ~432MB not ~240MB (audit's "188MB with head_dim=128" was based on wrong head_dim). Gemma 4 uses head_dim 256/512, not 128.
- **A2 random-init added to first pass** — strongest pretraining control, skipping it risks fake-validating hypothesis. Plus careful-init protocol to prevent degenerate random outputs.
- **Stage 0 profiling gate added** — measure step time on E2B before committing Stage 1-4 schedule. Audit showed timing was 2-3× optimistic.
- **Stage timing rebudgeted** — 6-12 days total, not 3-5. Realistic per-step 20-40ms on frozen attention with BPTT.
- **Input-statistics matcher added** — addresses the biggest risk (frozen attention OOD collapse on binary inputs). Learned affine init from real Gemma text-forward activation statistics.
- **A1 capacity-matching** — identity backbone adapter width scaled up to match A5 trainable count, preventing "valley wins because more params".
- **Liu 2019 arxiv id added** (1903.08855).
- **No-HP-sweep boundary stated explicitly** — lr/clip/warmup/batch fixed across ablations.
- **scp backup added** — automated post-train backup to local, per ephemeral-H100 policy.
- **Per-length error logging** — every eval, not just average, to catch cliff failures.
- **Diagnostic logging expanded** — per-layer attention entropy, memory norm, adapter/residual ratio, shift entropy.
- **Paper claim param count updated** — 15M not 8M.

## Core hypothesis

Pretrained transformer **compression-valley** representations (mid-depth layers of large LMs) provide a useful geometric substrate for non-language algorithmic tasks. Specifically: a frozen slice of Gemma 4 31B layers 24-29, with trainable FiLM-conditioned adapters and NTM head projections, will learn Graves-style NTM copy/recall faster and generalize further than a from-scratch LSTM-controller NTM of matched trainable capacity.

**Falsifiable predictions**:
1. Frozen-valley backbone beats (a) identity backbone, (b) random-init same-architecture backbone, (c) pre-valley early layers, (d) post-valley late layers.
2. Benefit scales with model size (Gemma 4 E2B → 31B).
3. Benefit is maximal for tasks requiring generalization beyond training length.

**Literature support**:
- Valeriani et al. 2023 (arxiv 2302.00294) — intrinsic dim valley at mid-depth
- Skean et al. 2025 (arxiv 2502.02013) — intermediate layers > final for frozen transfer on 32 embedding tasks
- Liu et al. 2019 (arxiv 1903.08855) — middle layers most transferable for transformers
- Lu et al. 2021 FPT (arxiv 2103.05247) — frozen GPT-2 transfers to bit tasks

---

## Verified model configs (fetched from HF)

**Gemma 4 31B** (`google/gemma-4-31B/config.json`)

| Field | Value |
|---|---|
| hidden_size | 5376 |
| num_hidden_layers | 60 |
| num_attention_heads (Q) | 32 |
| num_key_value_heads (sliding) | 16 |
| num_global_key_value_heads | 4 |
| head_dim (sliding) | 256 |
| global_head_dim | 512 |
| intermediate_size | 21504 |
| hidden_activation | gelu_pytorch_tanh |
| sliding_window | 1024 |
| vocab_size | 262144 |
| PLE (hidden_size_per_layer_input) | 0 (disabled) |
| num_kv_shared_layers | 0 |
| attention_k_eq_v | true |
| Layer types | 5 sliding + 1 full, repeating. **Globals at 0-indexed {5, 11, 17, 23, 29, 35, 41, 47, 53, 59}** |

**Gemma 4 E2B** (`google/gemma-4-E2B/config.json`)

| Field | Value |
|---|---|
| hidden_size | **1536** |
| num_hidden_layers | **35** |
| num_attention_heads (Q) | 8 |
| num_key_value_heads | 1 (8:1 GQA) |
| head_dim (sliding) | 256 |
| global_head_dim | 512 |
| intermediate_size | 6144 (with `use_double_wide_mlp=true`) |
| sliding_window | 512 |
| PLE (hidden_size_per_layer_input) | **256 (enabled — must supply PLE input per layer)** |
| num_kv_shared_layers | **20 (KV sharing — MatFormer-adjacent)** |
| Layer types | 4 sliding + 1 full, repeating. **Globals at 0-indexed {4, 9, 14, 19, 24, 29, 34}** |
| Name note | "E2B" = **Effective 2B** active via PLE offload; raw params larger. Not Gemma 3 270M. |

**Implications for this project**:
- E2B has PLE enabled — loader must supply per-layer embedding input. Extra complexity vs 31B (which has PLE disabled).
- E2B has num_kv_shared_layers=20 — some layers share KV with earlier layers. Loader must respect sharing when slicing.
- Gemma 4 31B valley center at ~50% depth = layer 30, actual band **L24-L29** (frozen) taps at **L29 (global)**. Alignment of globals: L29 is a global layer ✓.
- Gemma 4 E2B valley center at ~50% depth = layer 17-18, actual band **L14-L19** taps at **L19 (global)**. Globals at E2B are at {4,9,14,19,24,29,34} → L19 is a global ✓, L14 is a global ✓.

---

## Architecture — Option A (single-tap, valley-centered)

```
Input encoder:
  x_t (8 binary + 2 delim)  →  concat with r_{t-1} (20)  →  [30-dim]
  W_in : 30 → 512 → 5376 (GeLU)

Input-stats matcher (trainable affine, init from real Gemma text stats):
  y = normalize(x) * std_ref + mean_ref                   # match frozen layer manifold
  y = γ_stat ⊙ y + β_stat                                 # learned correction

Frozen Gemma 4 31B stack: layers 24-29 (6 contiguous layers)
  layer_24 (sliding) → layer_25 (sliding) → layer_26 (sliding)
  → layer_27 (sliding) → layer_28 (sliding) → layer_29 (GLOBAL)
  each maintains KV cache across NTM timesteps
  no gradients through frozen params

Adapter A_out (single, FiLM-conditioned on r_{t-1}):
  h = GeLU(W1 @ x + b1)                                   # 5376 → 512
  γ, β = FiLM_proj(r_{t-1})                               # cond_dim=20
  h = γ · h + β
  out = W2 @ h + b2                                       # 512 → 5376
  return x + out                                          # residual
  output h_t ∈ R^5376

Head projections (single-tap from h_t):
  W_k_read  : 5376 → 20       (key vector M=20)
  W_β_read  : 5376 → 1        (softplus)
  W_g_read  : 5376 → 1        (sigmoid)
  W_s_read  : 5376 → 3        (softmax)
  W_γ_read  : 5376 → 1        (1 + softplus)

  W_k_write : 5376 → 20
  W_β_write : 5376 → 1        (softplus)
  W_g_write : 5376 → 1        (sigmoid)
  W_s_write : 5376 → 3        (softmax)
  W_γ_write : 5376 → 1        (1 + softplus)

  W_erase   : 5376 → 20       (sigmoid)
  W_add     : 5376 → 20       (linear)

  total head projections: ~494K params

NTM memory module (no trainable params):
  N=128 rows, M=20 word width, shift range {-1, 0, +1}
  content → interpolate → conv-shift → sharpen
  write: M_t = M_{t-1} ⊙ (1 - w_w ⊗ e) + w_w ⊗ a
  read:  r_t = Σ_i w_r[i] · M_t[i]

Output decoder:
  W_out : concat(h_t, r_t) ∈ R^5396 → 8                  # ~43K params

Total trainable (31B config): ~8.8M params
  - input encoder W_in (30→512→5376 + biases): 2.77M
  - Input-stats matcher (2 × 5376 affine): 0.01M
  - A_out adapter (5376→512→5376): 5.50M
  - FiLM projection (20→1024): 0.02M
  - Head projections: 0.49M
  - Output decoder (5396→8): 0.04M

Total trainable (E2B config, hidden=1536): ~2.5M params

Total frozen (31B, L24-29): ~2.87B params (6 Gemma layers, ~478M each)
```

**Input-statistics matcher** (addresses frozen-attention OOD failure mode):

Binary NTM inputs are far out-of-distribution for frozen layers whose KV cache was pretrained on text. Without correction, attention entropy likely saturates at log(seq_len) on step 1 and frozen layers become dead pass-throughs. Fix: learned affine rescaling after input encoder, init from real Gemma activation statistics.

```
Offline calibration (one-time):
  1. Run Gemma text forward on 1000 tokens
  2. Collect mean_ref, std_ref at L24 input (5376-dim)
  3. Save to data/gemma_stats.pt

Runtime (trainable):
  x_norm = (x - x.mean(-1)) / (x.std(-1) + 1e-6)
  x_ref  = x_norm * std_ref + mean_ref
  out    = γ_stat ⊙ x_ref + β_stat     # γ_stat init 1, β_stat init 0
```

Frozen attention softmax cannot distinguish "real Gemma hidden" from "calibrated adapter output" by first-order stats. Higher-order failure modes remain — monitor per-layer attention entropy to detect.

**Rationale for single-tap vs multi-tap**: within a 6-layer valley, tap-depth variation is too small to meaningfully stratify functional groups. Cleaner to test "does valley transfer work at all" before layering on stratification claims.

---

## Ablation matrix (v1 minimum)

Run directly on **Gemma 4 31B** (60 layers, hidden=5376, valley L24-L29, tap L29 global). No E2B intermediate — shard-selective download makes 31B cheap enough.

Four ablations only. Extension set (A3 early, A4 late, wider/narrower valley, stratification, FiLM variants) deferred until v1 shows signal.

All variants match trainable param count to within 10% of A5 (adapter bottleneck adjusted) — prevents "more params win" confound.

| ID | Name | Backbone | Purpose |
|----|------|----------|---------|
| **A0** | LSTM baseline | LSTM 256h + NTM memory | Classic Graves NTM — number to beat |
| **A1** | Identity backbone | `Identity` middle slot, full adapter + stats matcher around it | Frozen layers dead-weight test |
| **A2** | Random-init | random Gemma 31B slice L24-29, careful init | Pretraining matters test |
| **A5** | **Valley (main)** | **frozen Gemma 4 31B L24-29, tap L29** | **Core hypothesis** |

**A2 careful init**: match Gemma pretrained init scale (not N(0,1)). Verify no NaN on forward before training. If outputs degenerate, document as inconclusive on pretraining axis.

---

## Task (v1 scope)

**T1 Copy only** (Graves 2014). Multi-task extension (repeat-copy, assoc recall, priority sort) deferred until v1 signal.

| Task | Input | Description | Train len | Eval len |
|------|-------|-------------|-----------|----------|
| **T1 Copy** | 8-bit binary + 2 delim (10 dim) | Store T vectors, reproduce | T∈[1,20] | T∈[10,120] |

**Primary metric**: per-bit error averaged over 1000 test sequences, **logged per-length** at every eval (not averaged).
**Secondary**: sample efficiency at 10k/50k/200k steps.
**Diagnostic**: per-frozen-layer attention entropy (detects OOD collapse). Only add memory norm / adapter ratio / shift entropy if debugging a specific failure.

---

## Training config

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW, lr=3e-4 |
| Batch size | 32 |
| BPTT length | full sequence |
| Grad clip | 10.0 |
| Weight decay | 0.01 |
| Warmup | 500 steps |
| **Total steps** | **50k (v1 initial). Extend to 200k only if loss still decreasing.** |
| NTM init | γ≈1 soft, memory near-zero |
| Seeds | **2 seeds per config (42, 1337). Third seed only if v1 variance high.** |
| Loss | BCE on output bits |
| Eval | every 2000 steps |
| Precision | bf16 frozen, fp32 NTM + adapters |

**No HP sweeps**. No wandb — stdout + `metrics.json` per run. Plot post-hoc from JSON via one-liner.

---

## Stages — v1 minimum

**Stage 0 — profile**
- Build A5 on Gemma 4 31B slice (shard-selective download ~10-15GB)
- Single forward+backward, batch=32, seq_len=40
- Print wall time/step, peak GPU memory, KV cache size
- Gate: if step > 100ms or OOM, cut batch/length before Stage 1

**Stage 1 — v1 run**
- {A0, A1, A2, A5} × T1 copy × 2 seeds = **8 runs**
- Wall time budget depends on Stage 0 profile
- Gate: A5 must beat A0 on length-gen AND beat A1 AND beat A2. Else hypothesis dead.

**Stage 2+ deferred**. Multi-task (T2-T4), extended ablations (A3/A4 early/late, A6-A11), E2B scale-down — all added ONLY if Stage 1 wins. No schedule.

**Artifact backup**: `scripts/scp_backup.sh` invoked every checkpoint. Mandatory.

---

## Infrastructure

**Repo layout** (minimum):
```
ntm-frozen-gemma/
├── EXPERIMENT_PLAN.md
├── ENGINEERING_PLAN.md
├── pyproject.toml
├── src/
│   ├── ntm.py              # memory ops + heads + controller (single file)
│   ├── backbone.py         # gemma_slice + identity + random + lstm + stats matcher (single file)
│   ├── adapter.py          # FiLM adapter
│   ├── task.py             # copy task only
│   ├── model.py            # assembles backbone + adapter + NTM + heads
│   └── train.py            # train loop + eval + entry point
├── configs/
│   ├── A0.yaml
│   ├── A1.yaml
│   ├── A2.yaml
│   └── A5.yaml
├── scripts/
│   ├── calibrate_stats.py
│   ├── download_gemma_slice.py
│   └── scp_backup.sh
└── results/{ablation_id}/{seed}/metrics.json + checkpoint.pt
```

Sub-directories collapsed — one file per concern. Tests inline as `if __name__ == "__main__"` smoke runs, no separate tests/ tree until v1 ships.

**Weight loading**: read `model.safetensors.index.json`, filter weight_map to keys matching `layers.{24..29}.*`, download only matching shards via `hf_hub_download`, instantiate `Gemma4DecoderLayer × 6` bare, load target tensors, `requires_grad_(False)`, move to bf16 GPU.

**Memory budget** (31B, L24-29, to validate in Stage 0):
- Frozen 6 layers bf16: ~5.7GB
- Trainable ~8.8M fp32 + AdamW state: ~100MB
- KV cache (5 sliding + 1 global, batch 32, seq 120): ~432MB
- BPTT activations: ~2-4GB
- **Total estimate: ~10-12GB**, batch 32 safe. Confirm in Stage 0.

**Deps** (uv-managed):
```
torch >= 2.5
transformers >= 5.5
safetensors
huggingface_hub
omegaconf
```

No hydra, no wandb, no matplotlib, no einops — add only when actually needed.

**HF token**: `HF_TOKEN` env var (gated Gemma download).

---

## Failure modes (load-bearing only)

1. **KV cache OOD collapse** (biggest risk): mitigation = input-stats matcher. Monitor per-layer attention entropy. If ≈ log(seq_len) after step 100, frozen stack is dead.
2. **NTM gradient truncation** through `(1-w⊗e)`: grad clip 10, γ≈1 init.
3. **A2 random-init NaN**: careful init per matrix. If degenerate, mark inconclusive, don't silently treat as win.

Other failure modes (FiLM saturation, adapter identity collapse, shift degeneracy, length cliff) — added to monitoring only if debugging a specific loss plateau.

---

## Go/no-go gates

- **After Stage 0**: step > 100ms or OOM → cut batch/length.
- **After Stage 1**: A5 must beat {A0, A1, A2}. If A5 ≈ A1 ≈ A2, hypothesis dead, stop.

---

## What the paper claims if A5 wins

"Frozen middle-layer representations of large language models form a geometric substrate sufficient for differentiable memory operations. A 6-layer slice of Gemma 4 31B (layers 24-29, centered on the empirically-validated intrinsic-dimension valley), with ~15M trainable parameters, matches or exceeds a from-scratch LSTM NTM on Graves's benchmarks and generalizes further beyond training length. The result holds against identity-backbone (capacity-matched), random-init-same-arch, early-layer (L0-5), and late-layer (L50-55) controls, establishing that it is specifically the pretrained mid-depth geometry — not architecture, depth, or parameter count — that provides the transfer."

## What the paper claims if A5 loses

"Mid-depth LLM representations, despite their documented richness on linguistic benchmarks, do not transfer to differentiable algorithmic memory tasks. The FPT result (Lu 2021) on bit memory does not generalize to architectures requiring auto-regressive rollouts with out-of-distribution KV-cache accumulation. This suggests the usefulness of pretrained transformer geometry is more modality-bound than the Platonic Representation Hypothesis predicts."

Either outcome is publishable. Run the experiments.
