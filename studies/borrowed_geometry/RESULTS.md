# Borrowed Geometry — Experiment Results

All numbers below are verified directly from persisted JSON artifacts on disk.

---

## Experiment 1 — Gate-0 Control Suite (`Llama-3.1-8B`)

- **Model:** `NousResearch/Meta-Llama-3.1-8B` (`bf16`, `H=4096`, `rope_base=500,000`, `mid=L12–17`, `early=L6–11`)
- **Hardware & parity:** AWS `g6e.2xlarge` (1× `L40S` 48 GB), `Gate-2.5` live CUDA `bf16` dryrun PASS, `Gate-3` slice parity **`0.000e+00`**, `seed=42`, `bs=64`, cosine LR.
- **Provenance:** [`results/exp1_llama31_8b/summary.json`](results/exp1_llama31_8b/summary.json) and `results/exp1_llama31_8b/arms/*.json` (24/24 arms complete).

### Suite 1A — 1-Hop Associative Recall (`unique_keys=True`, Bayes floor = `0.0000`, `L_train=2..8`, `10,000` steps)

| Arm | Trainable | Frozen | BEST L4 / L8 / L30 / **L60** | FINAL L4 / L8 / L30 / **L60** |
|---|---:|---:|---|---|
| **`1a_frozen_mid_stats`** (`L12–17` + StatsMatcher) | 90,120 | 1.31B | 0.0010 / 0.0024 / 0.0247 / **0.0542** | 0.0010 / 0.0034 / 0.0247 / **0.0569** |
| **`1a_layer_shuffle`** (`[12,15,14,16,13,17]`, LIS=4/6) | 81,928 | 1.31B | 0.0022 / 0.0022 / 0.0251 / **0.0693** | 0.0037 / 0.0022 / 0.0251 / **0.0693** |
| **`1a_frozen_mid`** (`L12–17`, pure linear) | 81,928 | 1.31B | 0.0034 / 0.0022 / 0.0251 / **0.0735** | 0.0034 / 0.0029 / 0.0256 / **0.0735** |
| **`1a_frozen_early`** (`L6–11`, pure linear) | 81,928 | 1.31B | 0.0020 / 0.0037 / 0.0310 / **0.0972** | 0.0039 / 0.0049 / 0.0310 / **0.0972** |
| **`1a_mt_rope_randpos`** (6L RoPE + RandPos, `lr=3e-4`) | 6,299,656 | 0 | 0.0127 / 0.0352 / 0.2048 / **0.3005** | 0.0127 / 0.0352 / 0.2048 / **0.3066** |
| **`1a_mt_rope`** (6L RoPE `base=500K`, `lr=3e-4`) | 6,299,656 | 0 | 0.2756 / 0.3625 / 0.4441 / **0.4668** | 0.2756 / 0.3647 / 0.4529 / **0.4890** |
| **`1a_frt_rope`** (frozen random SwiGLU+RoPE) | 81,928 | 1.46B | 0.3169 / 0.3772 / 0.4541 / **0.4832** | 0.3188 / 0.3772 / 0.4641 / **0.4927** |
| **`1a_row_shuffle`** (`L12–17` shuffled rows) | 81,928 | 1.31B | 0.3232 / 0.3728 / 0.4448 / **0.4861** | 0.3232 / 0.3728 / 0.4519 / **0.4900** |

### Suite 1B (2-Hop Cold-Start) & Suite 1C (1-Token Low-Data `N=500/2000`) Boundaries
- **1B (cold-start `A→B→V`, 15k steps):** All 6 arms (including 6.3M trainable `MT-RoPE` / `MT-RoPE-RandPos`) stayed on the exact Bag-of-Values plateau (`L4 ≈ 0.31, L6 ≈ 0.33, L30 ≈ 0.45`). Resolved by joint curriculum in Exp 2.
- **1C (fixed `L=16`, 1 supervised token/seq):** `Linear(4096, 8)` (32,776 params) memorized the 500–2,000 fixed examples (`4,000–16,000` scalar target bits) before aligning `input_enc` (`L16 ≈ 0.44–0.48`). Resolved by dense per-token supervision in Exp 2 (`C1b`).

---

## Experiment 2 — Cross-Family Replication, Causal Circuit Proof & Continuous Non-Language Domains

- **Models:** `NousResearch/Meta-Llama-3.1-8B` (`mid=L12–17`, `early=L6–11`, `late=L24–29`, `rope_base=500K`, `std_mean=0.1021`) and `Qwen/Qwen2.5-7B` (`mid=L10–15`, `early=L4–9`, `late=L20–25`, `rope_base=1M`, `std_mean=2.3111`).
- **Hardware & parity:** AWS `g6e.2xlarge` (`L40S` 48 GB), Gate-2.5 CUDA `bf16` dryrun PASS (`95.7s`), Gate-3 slice parity **`0.000e+00`** on **both** Llama and Qwen, total wall-clock `~3h 13m`, verified `0` running GPU instances.
- **Provenance:** [`results/exp2_full/summary.json`](results/exp2_full/summary.json), `results/exp2_full/{arms,mech,probes,baselines}/*.json` (45 arms, 8 mech suites, 2 full-model English probes, 3 analytical baselines).

---

### 1. Cross-Family Associative Recall (`1a`), True Order Reversal (`LIS=1`), & Depth Band

| Model & Arm | Trainable | FINAL L4 / L8 / L30 / **L60** | BEST **L60** |
|---|---:|---|---:|
| `Llama` `mid_stats` (3 seeds: `42/43/44`, 6k) | 90,120 | `0.0576 / 0.0613 / 0.0662` (mean **`0.0617`**) | **`0.0554 / 0.0586 / 0.0640`** |
| `Llama` `mid` (no stats, 7k) | 81,928 | 0.0042 / 0.0024 / 0.0303 / **0.0933** | **0.0930** |
| `Llama` `layer_reverse` (`[17..12]`, `LIS=1`) | 81,928 | 0.0022 / 0.0032 / 0.0723 / **0.2085** | **0.2085** |
| `Llama` `late` (`L24–29`) | 81,928 | 0.0039 / 0.0010 / 0.0400 / **0.2734** | **0.2734** |
| **`Qwen2.5`** `mid` (`L10–15`, **no stats**, 7k) | 71,688 | 0.0037 / 0.0007 / 0.0293 / **0.0547** | **0.0537** |
| `Qwen2.5` `layer_reverse` (`[15..10]`, `LIS=1`) | 71,688 | 0.0056 / 0.0032 / 0.0310 / **0.0862** | **0.0764** |
| `Qwen2.5` `late` (`L20–25`) | 71,688 | 0.0039 / 0.0022 / 0.0410 / **0.2266** | **0.2148** |
| `Qwen2.5` `early` (`L4–9`) | 71,688 | 0.0122 / 0.0281 / 0.2249 / **0.3704** | **0.3704** |
| `Qwen2.5` `row_shuffle` / `frt_rope` | 71,688 | L60 = `0.4958` / `0.5017` | `0.4912` / `0.4915` |
| `Qwen2.5` `mid_stats` (3 seeds: `42/43/44`) | 78,856 | `0.2756 / 0.1067 / 0.4829` *(23× `std_mean=2.31` destabilizes `InputStatsMatcher`)* | `0.2756 / 0.1067 / 0.4829` |

**Bulletproof `MT-RoPE` sweep (`15,000` steps, `H=256`):**
- With `lr=1e-3` + Ruoss `RandPos` (`max=140`): `6L` (`6.3M` params) reaches **`0.0469` best / `0.0598` final L60** (`base=1M`: `0.0635`); `2L` (`2.1M`) reaches `0.0581 / 0.0601`; `4L` (`4.2M`) reaches `0.0671`.
- **Without `RandPos`:** even `2L lr=1e-3` fails completely (`L4=0.3284, L60=0.4844`).
- **Takeaway:** Strictly frozen Llama/Qwen mid-slices match a tuned 6.3M `MT-RoPE-RandPos` transformer at `7.5×` OOD (`~5.4–6.2%` L60) using **70–88× fewer trainable parameters**, **zero `RandPos`**, and **~10× faster convergence**.

---

### 2. Frozen Auto-Composability — Joint 1-Hop + 2-Hop Pointer Chasing (`A → B → V`)

| Arm (`8,000` steps, `L_train=2..6`) | Trainable | BEST `2hop` (L4 / L6 / L12 / L20 / L30) | FINAL `2hop` L30 (`1hop` L30) |
|---|---:|---|---|
| **`llama_2hop_joint_mid_stats`** | 90,120 | **`0.0000` / `0.0007` / `0.0183`** / `0.1011` / `0.2544` | `0.3169` (`1hop = 0.0508`) |
| `llama_2hop_joint_mt_rope_randpos` | 4,201,480 | `0.0100` / `0.0208` / `0.0366` / `0.0579` / `0.0828` | `0.0862` |

Under zero-mismatch joint supervision, frozen `Llama L12–17` solves 2-hop pointer chasing to **`0.0000` at L4** and **`0.0183` at L12 (2× OOD)** — proving hop-1's frozen output subspace composes directly into hop-2's query subspace with zero intermediate adapter (while degrading beyond `L20` relative to trainable 4.2M `MT-RoPE-RandPos`).

---

### 3. Unseen Continuous Non-Language Domains (`mse_second_half` — Apples-to-Apples, Lower Is Better)

#### C1a — In-Context Continuous Linear Regression ($y = w^\top x + \epsilon, d=8, \sigma=0.1$, `N_train=4..16 → L64`, noise floor `0.0100`)

| Method / Arm | Trainable | L8 | L16 | L32 | **L64 (4× OOD)** |
|---|---:|---:|---:|---:|---:|
| *Trivial Zero (`y_hat=0`)* | — | 1.0110 | 1.0561 | 0.9936 | 1.0553 |
| *Nadaraya-Watson RBF Kernel* | — | 1.0331 | 0.9480 | 0.8367 | 0.8624 |
| `c1a_llama_row_shuffle` | 57,345 | 0.6327 | 0.5339 | 0.5286 | 0.7685 |
| `c1a_llama_frt_rope` | 57,345 | 0.6385 | 0.5357 | 0.4991 | 0.7134 |
| `c1a_mt_rope` (4L, no RandPos) | 4,199,937 | 0.3978 | 0.0830 | 0.0352 | 0.3060 |
| **`c1a_llama_mid` (pure linear)** | **57,345** | 0.5135 | 0.3113 | 0.1697 | **0.1451** (best 0.1424) |
| **`c1a_llama_mid_stats`** | **65,537** | 0.5422 | 0.3367 | 0.1913 | **0.1428** |
| `c1a_mt_rope_randpos` (4L) | 4,199,937 | 0.4072 | 0.0997 | 0.0258 | 0.0178 |
| *Bayes-Optimal Ridge (`2nd half`)* | — | 0.3821 | 0.0538 | 0.0161 | 0.0121 |

- **C1b Zero-OOD Low-Data (`M=1,000` fixed `L=16` sequences = 16K targets):** `c1b_llama_mid_stats` reaches **BEST `L16 = 0.5793`** (step 500, beating `c1b_mt_rope` `0.6567` and `c1b_llama_row_shuffle` `0.9815`, before overfitting on longer training).

#### C1c — In-Context Nonlinear 2-Layer ReLU MLP Regression ($d=4, \sigma=0.1$, `N_train=4..16 → L64`)

| Method / Arm | Trainable | L8 | L16 | L32 | **L64 (4× OOD)** |
|---|---:|---:|---:|---:|---:|
| *Trivial Zero* / *Nadaraya-Watson* | — | 1.059 / 0.997 | 1.058 / 0.870 | 1.029 / 0.809 | 1.014 / 0.761 |
| `c1c_llama_row_shuffle` | 40,961 | — | — | — | 0.6238 |
| *Optimal Linear Bayes-Ridge (`2nd half`)* | — | 1.1048 | 0.5161 | 0.4070 | **0.3319** |
| **`c1c_llama_mid_stats`** | **49,153** | 0.5432 | 0.3819 | 0.2518 | **0.1811** (**1.83× better than Linear Ridge!**) |
| `c1c_mt_rope_randpos` (4L) | 4,199,425 | — | — | — | 0.1237 |

#### C2 — In-Context Stationary Haar-Orthogonal Dynamical System ID ($x_{t+1} = 0.98 Q x_t + \epsilon, d=6$, `T_train=16 → L64`, noise floor `0.0396`)

| Method / Arm | Trainable | L16 | L32 | **L64 (4× OOD)** |
|---|---:|---:|---:|---:|
| *Persistence (`x_hat = x_t`)* | — | 1.9385 | 2.0160 | 1.9701 |
| *Trivial Zero / Fixed AR(1)* | — | 0.9947 | 1.0284 | 0.9730 |
| *Nadaraya-Watson Transition Kernel* | — | 0.6546 | 0.6456 | 0.6283 |
| `c2_llama_row_shuffle` | 57,350 | 0.3580 | 0.4565 | 0.6410 |
| `c2_llama_frt_rope` | 57,350 | 0.3928 | 0.4324 | 0.5679 |
| `c2_mt_rope` (4L, no RandPos) | 4,199,942 | 0.0618 | 0.0787 | 0.2199 |
| **`c2_llama_mid` (pure linear)** | **57,350** | 0.1428 | 0.1210 | **0.1377** |
| **`c2_llama_mid_stats`** | **65,542** | **0.1048** | **0.1005** | **0.1329** |
| `c2_mt_rope_randpos` (4L) | 4,199,942 | 0.0664 | 0.0564 | 0.0519 |
| *Online RLS (`2nd half`)* | — | 0.0765 | 0.0547 | 0.0459 |

*(Note: `c1a_qwen_mid_stats` and `c2_qwen_mid_stats` stayed at ~1.0 MSE because Qwen2.5's `std_mean=2.31` broke `InputStatsMatcher` optimization; pure linear `c1a_qwen_mid` / `c2_qwen_mid` without `InputStatsMatcher` is the direct 10-minute follow-up.)*

---

### 4. Causal Cross-Domain Circuit Identity (Full-Model `L0 → L_end` English Probe + `Zero` & `Mean` Ablation)

**Full-model English head identification (64 repeated passages, `P=50`, excluding anchor & self-attention):**
- **`Llama-3.1-8B` (`L12–17`):** #1 PrevToken = **`L14H26` (`0.532`)**; top-4 Induction = **`L15H30 (0.919), L16H20 (0.468), L15H1 (0.398), L16H1 (0.357)`**.
  - English ↔ 8-bit AR attention alignment (`llama_1a_mid_stats`): PrevToken ↔ KeyBind **`ρ = +0.794 (p = 0.0005)`**, Induction ↔ ValRetrieval **`ρ = +0.554 (p = 0.0005)`**.
  - Uncalibrated `llama_1a_mid` drops Induction alignment to `ρ = +0.109 (p = 0.127)` and loses `L14H26` ablation sensitivity (`0.094 → 0.102`), proving `InputStatsMatcher` acts as a circuit-docking key on Llama.
- **`Qwen2.5-7B` (`L10–15`, explicit `<|endoftext|>` anchor):** #1 PrevToken = **`L13H13` (`0.717`)**; top-4 Induction = **`L14H6 (0.813), L14H0 (0.796), L14H2 (0.238), L14H4 (0.229)`**.
  - English ↔ 8-bit AR attention alignment (`qwen_1a_mid`): PrevToken ↔ KeyBind **`ρ = +0.579 (p = 0.0005)`**, Induction ↔ ValRetrieval **`ρ = +0.176 (p = 0.0305)`** (`qwen_1a_mid_stats`: `ρ = +0.870` / `+0.385`, both `p = 0.0005`).

**Causal Head Ablation Summary (all verified with `all_heads` collapse to chance `~0.50` / `~1.0`):**

| Model & Non-Language Task | Baseline | `k=1` Top English PrevToken (`zero` / `mean`) | `k=4` Top English Induction (`zero` / `mean`) | `k=8` Top English Induction (`zero` / `mean`) | Layer+Entropy-Matched Rand (`k=1` / `k=4`, `mean`, 10 draws) |
|---|---:|---|---|---|---|
| **Llama** 8-bit AR (`L60`, `mid_stats`) | `0.059` | **`0.429 / 0.421`** (`L14H26`) | `0.174 / 0.087` | `0.219 / 0.087` | `0.058±0.001` / `0.057±0.003` |
| **Qwen2.5** 8-bit AR (`L60`, `mid`) | `0.052` | **`0.434 / 0.392`** (`L13H13`) | **`0.373 / 0.204`** | `0.281 / 0.193` | `0.053±0.001` / `0.055±0.001` |
| **Llama** Continuous Linear Reg (`L64`) | `0.132` | **`0.876 / 0.873`** (`L14H26`) | **`0.937 / 0.627`** | **`1.064 / 0.919`** | `0.134±0.004` / `0.142±0.023` |
| **Llama** Haar-Orthogonal LDS (`L64`) | `0.130` | **`0.974 / 0.901`** (`L14H26`) | **`1.237 / 1.059`** | **`1.153 / 1.006`** | `0.125±0.011` / `0.151±0.062` |

*(Note: `bottom_induction[0]` on Llama is literally `L14H26`, and `bottom_induction[1]` on Qwen is literally `L13H13`, because pure previous-token heads place ~0.000 attention at lag `P-1` — which is why `bottom_induction` also triggers the exact same collapse at `k=1` on Llama and `k=2` on Qwen.)*

---

## Experiment 3 — Three Families, Pure-Linear Qwen2.5, Continuous Attention Geometry, & Real-World Tabular Transfer

- **Run:** AWS `g6e.2xlarge` (1× NVIDIA L40S 48 GB, `bf16`, `bs=64`, `--no-weights`, ~1h 40m total across `qwen_3a`, `mistral_3b`, `llama_3c`; instance terminated cleanly, `0` running GPU instances).
- **Models & Gate-3 Parity (`max_abs_diff = 0.000e+00` on all three families):**
  - `Qwen/Qwen2.5-7B` (`mid = L10–15`, `rope_base = 1,000,000`, `std_mean = 2.311` — pure linear, NO `InputStatsMatcher`)
  - `mistralai/Mistral-7B-v0.1` (`mid = L12–17`, `rope_base = 10,000`, `std_mean = 0.0478` — 3rd independent model family + 3rd RoPE base)
  - `NousResearch/Meta-Llama-3.1-8B` (`mid = L12–17`, `rope_base = 500,000`, `std_mean = 0.1021` — reusing Exp 2 checkpoints/probes cleanly from S3)
- **Artifacts:** [`results/exp3_full/`](results/exp3_full/) (`20` arms, `4` zero-shot tabular evals, `11` mech suites, `3` full-model English probes, `3` real-tabular analytical baselines, `summary.json`).

---

### 1. Cross-Family Transfer & The Two-Sided Residual-Scale Law (3 Families × 3 RoPE Bases)

| Model Family (`RoPE Base`, `std_mean`) | 1-Hop AR (`L60` bit err) | C1a LinReg (`L64` MSE) | C1c MLP (`L64` MSE) | C2 Haar-LDS (`L64` MSE) |
|---|---:|---:|---:|---:|
| **`Llama-3.1-8B`** (`500k`, `0.102`, `mid_stats`) | `0.0554` best / `0.0617` 3-seed | **`0.1428`** | **`0.1811`** | **`0.1329`** |
| **`Qwen2.5-7B`** (`1M`, `2.311`, **pure linear**) | `0.0547` (`s42`) / `0.0586` (`s43`) / `0.1572` (`s44`) | **`0.1505`** *(rs `0.7382`)* | **`0.2169`** *(1.53× < Ridge `0.3319`)* | **`0.1424`** *(rs `0.9650`)* |
| **`Mistral-7B-v0.1`** (`10k`, `0.048`, `mid_stats` AR / `mid` cont) | **`0.0532` best (`0.0598` final)** *(raw `0.4106`, rs `0.4856`)* | **`0.1470`** *(rs `1.0951`)* | — | **`0.3107`** *(rs `0.9255`)* |

- **Two-sided residual-scale law confirmed across 50× spread in natural residual scale:**
  - **Too small (`Mistral`, `std = 0.048`):** Raw `std=1.0` inputs (`20×` too large) fail OOD AR (`0.4106`, `ρ_ind = +0.123`, `ρ_prev = -0.162`); `InputStatsMatcher` restores exact English circuit alignment (`ρ_ind = +0.637`, `ρ_prev = +0.606`, `p = 0.0005`) and drops `L60` error to **`0.0532` best (`0.0598` final)**.
  - **Moderate (`Llama`, `std = 0.102`):** Raw routes via shadow heads (`0.0933`, `ρ_ind = +0.109`); `InputStatsMatcher` locks onto `L14H26 → L15–16` (`0.0554`, `ρ_ind = +0.554`).
  - **Too large (`Qwen2.5`, `std = 2.311` with massive activation outliers):** `InputStatsMatcher` destabilizes continuous optimization (`~1.0` MSE), whereas **pure linear** (`50K` params, zero stats matching) immediately unlocks **4.9×–6.8×** gains over `RowShuffle` across `C1a` (`0.1505`), `C1c` (`0.2169` vs `0.3319` linear Bayes-Ridge), and `C2` (`0.1424`).

---

### 2. Real-World Haar-Rotated Tabular Transfer (Zero-Shot from Synthetic C1a & In-Domain)

All three real datasets (`cal_housing` 20,640 rows from `gvlassis/california_housing`, `diabetes` 442 rows, `breast_cancer` 569 rows) use deterministic shuffled 80/20 splits (`seed=42`), strict train-only winsorization/standardization/SVD (`d=8`), and per-episode Haar-orthogonal feature rotation + target sign flip (making any static predictor collapse to `~1.04` MSE). All numbers below are **apples-to-apples `mse_second_half`** at `L64` (`4×` OOD from `L=16` training).

| Model / Eval Regime | Trainable | `cal_housing` (`L16/L32/L64`) | `diabetes` (`L16/L32/L64`) | `breast_cancer` (`L16/L32/L64`) |
|---|---:|---|---|---|
| *Trivial Zero (`2nd half`)* | — | 1.028 / 1.063 / `1.0364` | 1.120 / 1.107 / `1.0956` | 1.051 / 1.043 / `1.0497` |
| *Nadaraya-Watson RBF (`2nd half`)* | — | 0.956 / 0.955 / `0.9069` | 1.141 / 1.055 / `1.0147` | 0.989 / 0.920 / `0.8951` |
| *Bayes Ridge (`train-fit λ`, `2nd half`)* | — | 0.621 / 0.515 / **`0.4142`** | 0.869 / 0.724 / **`0.6384`** | 0.592 / 0.473 / **`0.4065`** |
| **Zero-shot `c1a_mistral_mid`** *(never saw real data)* | **57,345** | 0.704 / 0.613 / **`0.5432`** | 1.021 / 0.887 / **`0.7666`** | 0.672 / 0.560 / **`0.4855`** |
| **Zero-shot `c1a_qwen_mid`** *(never saw real data)* | **50,177** | 0.744 / 0.671 / **`0.5889`** | 1.017 / 0.866 / **`0.7600`** | 0.691 / 0.553 / **`0.4835`** |
| **Zero-shot `c1a_llama_mid_stats`** *(never saw real data)* | **65,537** | 0.767 / 0.696 / **`0.6126`** | 1.042 / 0.914 / `0.8168` | 0.754 / 0.616 / `0.5423` |
| Zero-shot `c1a_mt_rope_randpos` (4L) | 4,199,937 | 0.801 / 0.615 / `0.5080` | 1.513 / 1.055 / `0.7702` | 1.006 / 0.701 / `0.5079` |
| Zero-shot `c1a_qwen_row_shuffle` / `mistral_rs` | 50k / 57k | `0.8643` / `1.0774` | `0.9797` / `1.1454` | `0.8456` / `1.1161` |
| **In-domain `real_cal_llama_mid_stats`** | **65,537** | 0.682 / 0.596 / **`0.5053`** | 0.910 / 0.780 / **`0.7112`** | 0.608 / 0.490 / **`0.4274`** |
| In-domain `real_cal_mt_rope` (no RandPos, 4L) | 4,199,937 | 0.579 / 0.506 / `0.5510` | 0.923 / 0.773 / `0.7579` | 0.594 / 0.500 / `0.5354` |
| In-domain `real_cal_mt_rope_randpos` (4L) | 4,199,937 | 0.586 / 0.490 / `0.4215` | 0.888 / 0.743 / `0.6552` | 0.589 / 0.480 / `0.4512` |
| In-domain `real_cal_llama_row_shuffle` / `frt_rope` | 57,345 | `1.0285` / `1.0337` | `1.0918` / `1.1037` | `1.0319` / `1.0220` |

- **Zero-shot robustness:** Trained purely on synthetic Gaussian linear regression ($y = w^\top x$), pure-linear frozen **`c1a_qwen_mid` (50K)** and **`c1a_mistral_mid` (57K)** both **outperform the 4.2M-param scratch `c1a_mt_rope_randpos` transformer zero-shot on BOTH real `diabetes` (`0.7600 / 0.7666 vs 0.7702`) and real `breast_cancer` (`0.4835 / 0.4855 vs 0.5079`)** — with `73–84×` fewer trainable parameters!
- **In-domain & cross-dataset transfer:** Training 65K linear params on real California Housing (`real_cal_llama_mid_stats`) outperforms 4.2M `MT-RoPE` (no RandPos) on all three real datasets at `L64`, and **outperforms 4.2M `MT-RoPE-RandPos` cross-dataset on `breast_cancer` (`0.4274 vs 0.4512`)**, while `RowShuffle` and `FRT-RoPE` remain stuck at trivial zero (`~1.03`).

---

### 3. Direct Continuous Attention Geometry & Cross-Family Single-Head Knockout on Real Tabular Data

1. **Direct Continuous Attention Alignment (Llama-3.1-8B, all `p = 0.0005`):**
   - `C1a Linear Reg`: `prev_token ↔ y_to_x_bind` **`ρ = +0.754`**, `induction ↔ y_slot_raw_awcos` **`ρ = +0.739`**, `dup_token ↔ x_slot_raw_awcos` **`ρ = +0.677`** — top-2 continuous induction heads are literally **`L15H30, L15H1`** and `#1` bind head is **`L14H26`**.
   - **Real California Housing (`real_cal_llama_mid_stats`):** `prev_token ↔ y_to_x_bind` **`ρ = +0.708`**, `induction ↔ y_slot_dot_spearman` **`ρ = +0.726`**, `dup_token ↔ x_slot_raw_awcos` **`ρ = +0.731`** — top-2 heads are again **`L15H30, L15H1`** and `#1` bind head is **`L14H26`** (same zero-shot: `ρ_bind = +0.757`, `ρ_ind = +0.652`).
   - **Qwen2.5-7B (`C1a`, `C2`, Zero-Shot Housing):** Across ALL THREE continuous/real tasks, the top-3 bind heads are literally **`L13H13, L15H11, L11H1`** (exact `#1, #2, #3` English PrevToken heads!) and the top-4 induction heads on `C2` are literally **`L14H6, L14H0, L14H4, L14H2`** (100% 4/4 match to English Induction heads!).

2. **Causal Head Ablation on Pure-Linear Qwen2.5 & Real California Housing (`L64` MSE):**

| Model & Task | Intact (`L64`) | `k=1` Top English PrevToken (`mean` / `zero`) | `k=4` Top English Induction (`mean` / `zero`) | `k=8` Top English Induction (`mean` / `zero`) | Matched Rand (`k=1` / `k=8`, `mean`, 10 draws) |
|---|---:|---|---|---|---|
| **Llama** Real Cal Housing (`real_cal`) | `0.5089` | **`0.9914 / 1.0138`** (`L14H26`) | `0.7832 / 0.8084` | **`0.9939 / 1.0284`** | `0.5080±0.0010` / `0.5137±0.0042` |
| **Llama** Zero-Shot Cal Housing | `0.6362` | **`0.9749 / 0.9831`** (`L14H26`) | `0.8447 / 1.1360` | **`1.0439 / 1.2080`** | `0.6380±0.0093` / `0.6237±0.0429` |
| **Qwen2.5** Continuous LinReg (`C1a`) | `0.1419` | **`0.6522 / 0.7139`** (`L13H13`) | `0.3792 / 0.4170` | **`0.7960 / 0.9107`** | `0.1436±0.0029` / `0.1489±0.0037` |
| **Qwen2.5** Haar-Orthogonal LDS (`C2`) | `0.1365` | **`0.7852 / 0.8039`** (`L13H13`) | `0.5061 / 0.5620` | **`0.8311 / 0.8824`** | `0.1409±0.0092` / `0.1602±0.0063` |
| **Qwen2.5** Zero-Shot Cal Housing | `0.5926` | **`0.8371 / 0.8738`** (`k=2: 0.994`) | `0.7138 / 0.7908` | **`0.9474 / 1.0268`** | `0.5877±0.0120` / `0.5703±0.0084` |

3. **Natural Boundary-Condition Control on Mistral-7B-v0.1 (`L12–17`):**
   - Full-model `L0 → L31` English probing reveals that Mistral's two canonical English induction circuits **straddle the `L12–17` slice boundaries**: **`L11H17` (`0.659`) → `L12H7/H6` (`0.676/0.532`)** and **`L17H22` (`0.474`) → `L18H2/H0` (`0.816/0.657`)**.
   - Inside `L12–17`, the top English PrevToken head (`L17H22`) sits at the **exit layer** (where no later layer in the slice can read it) and the top English Induction heads (`L12H7/H6`) sit at the **entry layer** (before any prev-token head in the slice has run). Consequently, `k=1..8` targeted ablations stay near baseline (`0.0698 → 0.0703` on AR, `0.1409 → 0.1409` on C1a; even at `k=16` on AR, `0.1416` is indistinguishable from matched random `0.140 ± 0.075`), and uncalibrated `c1a_mistral_mid` routes through interior shadow heads (`L16H3`, `L14H9`, `L14H2`) rather than the cut boundary circuit.

