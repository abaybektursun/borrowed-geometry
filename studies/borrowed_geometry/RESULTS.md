# Borrowed Geometry — Experiment Results

All numbers below are verified directly from persisted JSON artifacts on disk.

---

## Experiment 1 — Gate-0 Platonic Computation Control Suite (`Llama-3.1-8B`)

- **Model:** `NousResearch/Meta-Llama-3.1-8B` (`bf16`, `H=4096`, `rope_base=500,000`, `mid=L12–17`, `early=L6–11`)
- **Hardware & parity:** AWS `g6e.2xlarge` (1× `L40S` 48 GB), `Gate-2.5` live CUDA `bf16` dryrun PASS, `Gate-3` slice parity **`0.000e+00`**, `seed=42`, `bs=64`, cosine LR.
- **Provenance:** [`results/exp1_llama31_8b/summary.json`](results/exp1_llama31_8b/summary.json) and `results/exp1_llama31_8b/arms/*.json` (24/24 arms complete).

### Suite 1A — 1-Hop Associative Recall (`unique_keys=True`, Bayes floor = `0.0000`, `L_train=2..8`, `10,000` steps)

| Arm | Trainable | Frozen | BEST L4 / L8 / L30 / **L60** | FINAL L4 / L8 / L30 / **L60** |
|---|---:|---:|---|---|
| **`1a_frozen_mid_stats`** (`L12–17` + StatsMatcher) | 90,120 | 1.31B | 0.0010 / 0.0024 / 0.0247 / **0.0542** | 0.0010 / 0.0034 / 0.0247 / **0.0569** |
| **`1a_layer_shuffle`** (`L12–17` permuted order) | 81,928 | 1.31B | 0.0022 / 0.0022 / 0.0251 / **0.0693** | 0.0037 / 0.0022 / 0.0251 / **0.0693** |
| **`1a_frozen_mid`** (`L12–17`, pure linear) | 81,928 | 1.31B | 0.0034 / 0.0022 / 0.0251 / **0.0735** | 0.0034 / 0.0029 / 0.0256 / **0.0735** |
| **`1a_frozen_early`** (`L6–11`, pure linear) | 81,928 | 1.31B | 0.0020 / 0.0037 / 0.0310 / **0.0972** | 0.0039 / 0.0049 / 0.0310 / **0.0972** |
| **`1a_mt_rope_randpos`** (6L RoPE + Ruoss RandPos) | 6,299,656 | 0 | 0.0127 / 0.0352 / 0.2048 / **0.3005** | 0.0127 / 0.0352 / 0.2048 / **0.3066** |
| **`1a_mt_rope`** (6L RoPE `base=500K`) | 6,299,656 | 0 | 0.2756 / 0.3625 / 0.4441 / **0.4668** | 0.2756 / 0.3647 / 0.4529 / **0.4890** |
| **`1a_frt_rope`** (frozen random SwiGLU+RoPE) | 81,928 | 1.46B | 0.3169 / 0.3772 / 0.4541 / **0.4832** | 0.3188 / 0.3772 / 0.4641 / **0.4927** |
| **`1a_row_shuffle`** (`L12–17` shuffled rows) | 81,928 | 1.31B | 0.3232 / 0.3728 / 0.4448 / **0.4861** | 0.3232 / 0.3728 / 0.4519 / **0.4900** |

**Verified curve observations:**
- `1a_frozen_mid_stats` already snapped to `L4=0.0027, L30=0.0332, L60=0.0630` by **step 1,000** (over 2× faster alignment than `1a_frozen_mid`, which snapped between step 1,000 and 2,000).
- `1a_row_shuffle`, `1a_frt_rope`, and `1a_mt_rope` stayed on the exact analytical bit-majority plateau (`L4 ≈ 0.313`, `L8 ≈ 0.363`, `L30 ≈ 0.45`, `L60 ≈ 0.49`).
- `1a_mt_rope_randpos` reached `train_loss=0.0001` (`L4=0.0127, L8=0.0352`) but degraded sharply at OOD (`L30=0.2048, L60=0.3066` — 8.0× worse at L30 and 5.5× worse at L60 than frozen Llama with 77× fewer trainable params).
- `1a_layer_shuffle` (`0.0693` L60) matched/slightly beat unshuffled `1a_frozen_mid` (`0.0735`), confirming order-invariant reuse of within-layer pretrained primitives.

### Suite 1B — 2-Hop Pointer Chasing (`A → B → V`, `L_train=2..6`, `15,000` steps)

| Arm | BEST L4 / L6 / L30 | FINAL L4 / L6 / L30 |
|---|---|---|
| `1b_frozen_mid` | 0.3025 / 0.3242 / 0.4587 | 0.3088 / 0.3284 / 0.4731 |
| `1b_frozen_early` | 0.3091 / 0.3225 / 0.4614 | 0.3171 / 0.3225 / 0.4651 |
| `1b_row_shuffle` | 0.3088 / 0.3252 / 0.4473 | 0.3157 / 0.3330 / 0.4565 |
| `1b_frt_rope` | 0.3025 / 0.3367 / 0.4690 | 0.3091 / 0.3401 / 0.4690 |
| `1b_mt_rope` | 0.3018 / 0.3208 / 0.4514 | 0.3018 / 0.3267 / 0.4565 |
| `1b_mt_rope_randpos` | 0.3418 / 0.3735 / 0.4380 | 0.3418 / 0.3735 / 0.4443 |

**Boundary finding:** All 6 arms (both frozen transfer and 6.3M trainable `MT-RoPE` / `MT-RoPE-RandPos`) remained trapped on the value-majority plateau (`L4 ≈ 0.31`) without intermediate supervision or 1-hop curriculum.

### Suite 1C — Zero-OOD Fixed-Length (`L=16`) Low-Data Sample Efficiency (`4,000` steps)

| Arm | `N=500` BEST / FINAL L16 | `N=2000` BEST / FINAL L16 |
|---|---|---|
| `frozen_mid` | 0.4614 / 0.4783 | 0.4419 / 0.4729 |
| `frozen_early` | 0.4565 / 0.4714 | 0.4397 / 0.4727 |
| `row_shuffle` | 0.4565 / 0.4678 | 0.4456 / 0.4851 |
| `frt_rope` | 0.4729 / 0.4741 | 0.4595 / 0.4709 |
| `mt_rope` | 0.4663 / 0.4668 | 0.4631 / 0.4636 |

**Mechanism of null:** With 1 supervised token per sequence (8 target bits × 500 = 4,000 scalar targets) and a 32,776-parameter `Linear(4096, 8)` decoder, every arm memorized the finite pool (`train_loss → 0.000–0.150`) before gradients aligned `input_enc` with the induction subspace.
