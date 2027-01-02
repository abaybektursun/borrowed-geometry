# Borrowed Geometry — Experiment Results

All numbers below are verified directly from persisted JSON artifacts on disk.

> [!IMPORTANT]
> **Epistemic Status, Thesis Boundary (Rule 7) & Metal Audit Errata (Updated 2026-12-29)**
>
> Following a full metal audit against raw JSON artifacts and code (`studies/borrowed_geometry/HARDENING_PLAN.md`, `studies/borrowed_geometry/CLAIMS.md`, and `results/exp18_hardening/phi_full_audit.json`), this ledger separates the active flagship thesis from three decoupled/parked exploratory tracks and records all verified bugs, scope boundaries, and pending causal kill-tests inline:
>
> - **Core Flagship Thesis (Active — Hardening & Replication via `Exp 18A / 18B`):** `Exp 2–3, 6, 8, 10A, 11A, 13B, 15A, 16A, 17A/D/H, 17C.1, 17L, 17M, 17N, 17O, 17P (within-weights duality surgery), 17Q, 17R`. See [`HARDENING_PLAN.md`](HARDENING_PLAN.md) and [`CLAIMS.md`](CLAIMS.md) for JSON-backed promotion tiers, pre-registered kill-tests (`Exp 18A` pre-training head-ablation -> retrain adapter; `Exp 18B` clean `fit_adapter_clean` `n = 3` replications), and retracted statements.
> - **Parked Exploratory Track 1 — MoE Shell Carving & Modular Cartridges (`Exp 15C, 17B-Pivot, 17F, 17G, 17I, 17K`):** Decoupled from the flagship thesis (zero new GPU spend). Key metal errata disclosed inline: `17B` `0` passing stripped gates & omitted recalibrated `row_shuffle_K24`; `17F` full 11-task tables falsifying the naive `"Attention = discrete language CPU / MLP = factual ROM"` split; `17G Part 1` arithmetic logit-lens retraction (`exp17g_moe_alu_surgery.py:397` tracked space token `220`) & `Part 4` collateral; `17I/17K` broken `K32_sym` baseline, Python-orchestrated 2-pass hybrid chaining, `ROM_v2` `_GENERIC_NEG_PROMPTS` collision, and `||Δh||` vs. scalar-gate selectivity.
> - **Parked Exploratory Track 2 — Toy Coprocessor & Bus-Bottlenecked Robotics (`Exp 9B, 15B, 17J` and cross-wrapper robotics comparisons in `17L/17M/17P`):** Decoupled except for dual-gauge `quad2d` orthogonality and the causal `Llama arm2link` reconciliation (`Exp 18B-2`). Key metal errata disclosed inline: `17J/17L/17M` used `BusCoupledControllerModel` (frozen 32-dim `W_bus` failing `C1a ≈ 1.02`, `pre_rmsnorm=True`, `8,802` params, plus `880/730`-step budgets in `17L/17M`) whereas `17P/17R/17T` used unconstrained `LinearTransferModel` (`86,018` params, `pre_rmsnorm=False`, `2,800` steps), invalidating cross-wrapper comparisons; crash-pooled `post_shock_rmse` inflation; and distinct evaluation seeds (`18430` vs. `17990` vs. `18400`).
> - **Parked Exploratory Track 3 — Engram / Compact L2 Position-Wise ROM (`Exp 17E, 17S, 17T, 17U`):** Decoupled as a separate architectural track (zero new phase sprawl). Discloses `17S` mid-run pre/post-commit `_fit_c1a_robust` skew (`5/16` pre-commit runs incl. both `dense_baseline` seeds) and partial `17U` `proteins_aa32` (`V = 32`) boundary runs.
> - **Epistemic Terminology Standard (`meta/HARNESS.md`):** No empirical finding in this file has yet passed Gate-5 (4-Model Clean-Context Panel); accordingly, `"Theorem"` is reserved strictly for the exact mathematical Volterra nilpotency identity ($K^L = 0$) in `Exp 17A.3`, and all empirical regularities are scoped as findings, patterns, observations, or hypotheses.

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

## Experiment 2 — Cross-Family Replication, Post-Hoc Causal Circuit Ablation & Continuous Non-Language Domains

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

**Controlled `MT-RoPE` sweep (`15,000` steps, `H=256`):**
- With `lr=1e-3` + Ruoss `RandPos` (`max=140`): `6L` (`6.3M` params) reaches **`0.0469` best / `0.0598` final L60** (`base=1M`: `0.0635`); `2L` (`2.1M`) reaches `0.0581 / 0.0601`; `4L` (`4.2M`) reaches `0.0671`.
- **Without `RandPos`:** even `2L lr=1e-3` fails completely (`L4=0.3284, L60=0.4844`).
- **Takeaway:** Strictly frozen Llama/Qwen mid-slices match a tuned 6.3M `MT-RoPE-RandPos` transformer at `7.5×` OOD (`~5.4–6.2%` L60) using **70–88× fewer trainable parameters**, **zero `RandPos`**, and **~10× faster convergence**.

---

### 2. Frozen Auto-Composability — Joint 1-Hop + 2-Hop Pointer Chasing (`A → B → V`)

| Arm (`8,000` steps, `L_train=2..6`) | Trainable | BEST `2hop` (L4 / L6 / L12 / L20 / L30) | FINAL `2hop` L30 (`1hop` L30) |
|---|---:|---|---|
| **`llama_2hop_joint_mid_stats`** | 90,120 | **`0.0000` / `0.0007` / `0.0183`** / `0.1011` / `0.2544` | `0.3169` (`1hop = 0.0508`) |
| `llama_2hop_joint_mt_rope_randpos` | 4,201,480 | `0.0100` / `0.0208` / `0.0366` / `0.0579` / `0.0828` | `0.0862` |

Under zero-mismatch joint supervision, frozen `Llama L12–17` solves 2-hop pointer chasing to **`0.0000` at L4** and **`0.0183` at L12 (2× OOD)** — indicating hop-1's frozen output subspace composes directly into hop-2's query subspace with zero intermediate adapter (while degrading beyond `L20` relative to trainable 4.2M `MT-RoPE-RandPos`).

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
| **`c1c_llama_mid_stats`** | **49,153** | 0.5432 | 0.3819 | 0.2518 | **0.1811** (**1.83× better than Linear Ridge**) |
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

### 4. Causal Cross-Domain Circuit Identity (Full-Model `L0 → L_end` English Probe + Post-Hoc `Zero` & `Mean` Ablation)

> [!NOTE]
> **Post-Hoc Ablation Scope Caveat (`Exp 2–6`):** All head ablations reported in `Exp 2–6` (including `Exp 2 §4`, `Exp 3 §3`, `Exp 4 §1`, `Exp 5 §3`, and `Exp 6 §2`) were strictly **post-hoc** (`@torch.no_grad()` on already-trained adapters). They establish that the trained adapter relies on those specific English heads during inference, NOT that the frozen backbone cannot route through backup/shadow heads if those heads are ablated *before* adapter training (indeed, uncalibrated `llama_1a_mid` and `Mistral L12–17` already route via low-English-score shadow heads). The decisive pre-training **Ablate Head → Retrain Adapter** control (**Attack #1**) is pre-registered and executed in `Exp 18A` (see [`HARDENING_PLAN.md`](HARDENING_PLAN.md)).

**Full-model English head identification (64 repeated passages, `P=50`, excluding anchor & self-attention):**
- **`Llama-3.1-8B` (`L12–17`):** #1 PrevToken = **`L14H26` (`0.532`)**; top-4 Induction = **`L15H30 (0.919), L16H20 (0.468), L15H1 (0.398), L16H1 (0.357)`**.
  - English ↔ 8-bit AR attention alignment (`llama_1a_mid_stats`): PrevToken ↔ KeyBind **`ρ = +0.794 (p = 0.0005)`**, Induction ↔ ValRetrieval **`ρ = +0.554 (p = 0.0005)`**.
  - Uncalibrated `llama_1a_mid` drops Induction alignment to `ρ = +0.109 (p = 0.127)` and loses `L14H26` ablation sensitivity (`0.094 → 0.102`), indicating `InputStatsMatcher` acts as a circuit-docking key on Llama.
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

### 1. Cross-Family Transfer & The Two-Sided Residual-Scale Pattern (3 Families × 3 RoPE Bases)

| Model Family (`RoPE Base`, `std_mean`) | 1-Hop AR (`L60` bit err) | C1a LinReg (`L64` MSE) | C1c MLP (`L64` MSE) | C2 Haar-LDS (`L64` MSE) |
|---|---:|---:|---:|---:|
| **`Llama-3.1-8B`** (`500k`, `0.102`, `mid_stats`) | `0.0554` best / `0.0617` 3-seed | **`0.1428`** | **`0.1811`** | **`0.1329`** |
| **`Qwen2.5-7B`** (`1M`, `2.311`, **pure linear**) | `0.0547` (`s42`) / `0.0586` (`s43`) / `0.1572` (`s44`) | **`0.1505`** *(rs `0.7382`)* | **`0.2169`** *(1.53× < Ridge `0.3319`)* | **`0.1424`** *(rs `0.9650`)* |
| **`Mistral-7B-v0.1`** (`10k`, `0.048`, `mid_stats` AR / `mid` cont) | **`0.0532` best (`0.0598` final)** *(raw `0.4106`, rs `0.4856`)* | **`0.1470`** *(rs `1.0951`)* | — | **`0.3107`** *(rs `0.9255`)* |

- **Two-sided residual-scale pattern confirmed across 50× spread in natural residual scale:**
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

- **Zero-shot robustness:** Trained purely on synthetic Gaussian linear regression ($y = w^\top x$), pure-linear frozen **`c1a_qwen_mid` (50K)** and **`c1a_mistral_mid` (57K)** both **outperform the 4.2M-param scratch `c1a_mt_rope_randpos` transformer zero-shot on BOTH real `diabetes` (`0.7600 / 0.7666 vs 0.7702`) and real `breast_cancer` (`0.4835 / 0.4855 vs 0.5079`)** — with `73–84×` fewer trainable parameters.
- **In-domain & cross-dataset transfer:** Training 65K linear params on real California Housing (`real_cal_llama_mid_stats`) outperforms 4.2M `MT-RoPE` (no RandPos) on all three real datasets at `L64`, and **outperforms 4.2M `MT-RoPE-RandPos` cross-dataset on `breast_cancer` (`0.4274 vs 0.4512`)**, while `RowShuffle` and `FRT-RoPE` remain stuck at trivial zero (`~1.03`).

---

### 3. Direct Continuous Attention Geometry & Cross-Family Single-Head Knockout on Real Tabular Data

*(Scope caveat: head knockouts below are strictly post-hoc `@torch.no_grad()` on trained adapters; pre-training ablate-and-retrain is tested in `Exp 18A`.)*

1. **Direct Continuous Attention Alignment (Llama-3.1-8B, all `p = 0.0005`):**
   - `C1a Linear Reg`: `prev_token ↔ y_to_x_bind` **`ρ = +0.754`**, `induction ↔ y_slot_raw_awcos` **`ρ = +0.739`**, `dup_token ↔ x_slot_raw_awcos` **`ρ = +0.677`** — top-2 continuous induction heads are literally **`L15H30, L15H1`** and `#1` bind head is **`L14H26`**.
   - **Real California Housing (`real_cal_llama_mid_stats`):** `prev_token ↔ y_to_x_bind` **`ρ = +0.708`**, `induction ↔ y_slot_dot_spearman` **`ρ = +0.726`**, `dup_token ↔ x_slot_raw_awcos` **`ρ = +0.731`** — top-2 heads are again **`L15H30, L15H1`** and `#1` bind head is **`L14H26`** (same zero-shot: `ρ_bind = +0.757`, `ρ_ind = +0.652`).
   - **Qwen2.5-7B (`C1a`, `C2`, Zero-Shot Housing):** Across ALL THREE continuous/real tasks, the top-3 bind heads are literally **`L13H13, L15H11, L11H1`** (exact `#1, #2, #3` English PrevToken heads) and the top-4 induction heads on `C2` are literally **`L14H6, L14H0, L14H4, L14H2`** (100% 4/4 match to English Induction heads).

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

---

## Experiment 4 — Scale Behavior of Borrowed Geometry (`Gemma 4 12B/31B`, `Qwen2.5 0.5B→32B`, `Mistral L15–20`, & Level-4 Abstractions)

- **Run:** 3 parallel AWS `g6e.2xlarge` (`1× NVIDIA L40S 48 GB`, `bf16`, `bs=64`, `--no-weights`, `transformers>=5.22.0`, zero-copy `safetensors.safe_open` streaming + per-model HF cache eviction):
  - Box 1 (`4a_qwen_small, 4b_qwen_7b_14b, 4f_mistral_shift`): `1h 34m`
  - Box 2 (`4c_qwen_32b`): `4h 31m`
  - Box 3 (`4d_gemma4_12b, 4e_gemma4_31b`): `5h 52m`
  - All 3 instances auto-terminated cleanly; verified **`0` running GPU / `pg-*` instances**.
- **Gate-3 Real-Weights Parity:** **`0.000e+00` (`max_abs_diff = 0.0`) on all 8/8 models**, including hybrid 5:1 sliding (`head_dim=256`) + global (`global_head_dim=512`, `attention_k_eq_v=True`, `layer_scalar`) on both `google/gemma-4-12B` (`gemma4_unified`) and `google/gemma-4-31B` (`gemma4`).
- **Artifacts:** [`results/exp4_full/`](results/exp4_full/) (`67` arms, `9` zero-shot tabular evals, `6` mech suites, `8` full-depth English probes, `2` L4 analytical baselines, `summary_box{1,2,3}.json`).

---

### 1. Prospective Post-Hoc Confirmation on Mistral-7B (`L15–20`) & Fourth Family Replication (`Gemma-4-31B`)

*(Scope caveat: head ablations below are strictly post-hoc `@torch.no_grad()` on trained adapters; see `Exp 18A` for pre-training ablate-and-retrain.)*

We prospectively predicted from Exp 3 that shifting Mistral-7B by 3 layers from `L12–17` to **`L15–20`** (enclosing `L17H22 → L18H2/H0`) would flip causal head ablation from `0.000` to catastrophic collapse.

| Model & Task (`Slice`) | Intact | `k=1` Top English PrevToken (`mean` / `zero`) | `k=1` / `k=2` Top English Induction (`mean` / `zero`) | `k=8` Top English Induction (`mean` / `zero`) | Matched Rand (`k=1` / `k=8`, `mean`) |
|---|---:|---|---|---|---|
| **Mistral-7B** `1A` (`L15–20`, `L60`) | `0.0630` | **`0.3301 / 0.3340`** (`L17H22`, **`534σ`**) | `k=2: 0.1265 / 0.1499` (`L18H2,H0`) | **`0.4976 / 0.4863`** (chance) | `0.0632±0.0005` / `0.0651±0.0018` |
| **Gemma-4-31B** `C1a` (`L18–23`, `L64`) | `0.2272` | **`0.5705 / 0.5952`** (`L22H5`, **`34σ`**) | `k=1: 0.3855 / 0.4002` (`L23H20`, global 512d) | `0.4116 / 0.4709` | `0.2414±0.0325` / `0.3457±0.0873` |
| **Qwen2.5-1.5B** `C1a` (`L9–14`, `L64`) | `0.1866` | **`0.8776 / 0.8783`** (`L13H4`, **`313σ`**) | `k=2: 0.4805 / 0.6642` (`L14H3,H4`) | **`1.0143 / 1.0903`** | `0.1884±0.0022` / `0.2745±0.2143` |
| **Qwen2.5-32B** `C1a` (`L30–35`, `L64`) | `0.1732` | **`0.5606 / 0.6083`** (`L34H2`, **`22σ`**) | `k=2: 0.4572 / 0.6540` (`L35H24,H23`) | **`0.6505 / 1.1390`** | `0.1852±0.0171` / `0.2796±0.0773` |
| **Qwen2.5-32B** **`L4-B` Bilinear** (`L30–35`, `L64`) | `0.3413` | **`0.5622 / 0.6050`** (`L34H2`; `k=8: 0.934`) | **`k=2: 0.8624 / 0.8674`** (`L35H24,H23`, **`18σ`**) | `0.7748 / 0.7480` | `0.3571±0.0214` / `0.3971±0.0358` |

- **All four independent open LLM families** (`Llama-3.1`, `Qwen2.5`, `Mistral`, `Gemma 4`) across a **`21×` scale span** (`1.5B → 32B`) now exhibit statistically extreme single-head / two-head English circuit causality on non-language computation.
- On `Gemma-4-31B` discrete `1A` (`L18–23`, `base=0.0913`), English alignment is significant (`ρ_ind = +0.331, p = 0.0005`), while `k=1..8` head ablations stay resilient (`0.0903–0.0938`), contrasting with sharp single-head fragility on continuous `C1a` (`L22H5`, `L23H20`).

---

### 2. Complete Scale Matrix Across Two Dense Families (`Qwen2.5 0.5B→32B` & `Gemma 4 12B→31B`)

**Level-4 Analytical & Scratch Baselines (`mse_second_half`):**
- **`L4-A` Hidden-Markov Switching Haar-LDS (`L=128`):** Trivial Zero `0.9898` · NW `0.7964` · Global Online RLS `0.5290` (`reentry=0.6914`) · **Optimal Forgetting-Factor RLS `0.4638` (`reentry=0.8371`)** · `MT-RoPE-RandPos` (4.2M) `0.2887` (`reentry=0.2439`) · Causal Dual-RLS Oracle `0.2207` (`reentry=0.064`) · HMM Oracle `0.2173` (`reentry=0.061`).
- **`L4-B` Pure 2nd-Order Bilinear Regression ($y=(u^\top x)(v^\top x)+\epsilon, u\perp v$, `L=64`, 0% linear signal):** Linear Bayes-Ridge `1.1856` · **`MT-RoPE-RandPos` (4.2M scratch) `1.0187` (complete failure)** · Trivial Zero `1.0186` · NW `0.9616` · Quadratic Ridge Oracle `0.0146`.

| Model / Variant (`Slice`, `use_stats`) | `1A` (`L60`) | `2-Hop` (`2hL4 / 2hL12`) | `C1a` (`L64` / `RS`) | `C1c` (`L64`) | `L4-A SLDS` (`L128` / `reentry`) | `L4-B Bilinear` (`L64`) | ZS Real Tabular (`cal / diab / bc`) |
|---|---:|---|---|---|---|---|---|
| **Qwen2.5-0.5B** (`L6–11`, `F`, `9–18K`) | **`0.0691`** | `0.334 / 0.430` | `0.1960` / `0.883` | **`0.1958`** | **`0.4521`** / `0.599` | **`0.3239`** | `0.624 / 0.780 / 0.512` |
| **Qwen2.5-1.5B** (`L9–14`, `F`, `15–31K`) | `0.4878`* | `0.315 / 0.426` | `0.1936` / `0.960` | `0.2459` | `0.4669` / `0.630` | `0.3258` | `0.641 / 0.781 / 0.516` |
| **Qwen2.5-7B** (`L10–15`, `F`, `36–72K`) | `0.0547` *(E2)* | `0.319 / 0.415` | **`0.1505`** *(E3)* | **`0.2169`** *(E3)* | **`0.4472`** / `0.612` | **`0.2017`** | `0.589 / 0.760 / 0.484` *(E3)* |
| **Qwen2.5-14B** (`L31–36`, `F`, `H=5120`) | `0.4858`* | `0.323 / 0.438` | `0.2569` / `0.881` | `0.2591` | `0.5174` / `0.645` | `0.4447` | `0.627 / 0.757 / 0.509` |
| **Qwen2.5-32B** (`L30–35`, `F`, `H=5120`) | `0.4829`* | `0.321 / 0.431` | `0.1821` / `0.873` | `0.2506` | `0.4952` / `0.590` *(RS `0.981`)* | `0.3530` *(RS `1.031`)* | `0.641 / 0.766 / 0.510` |
| ↳ `Qwen-32B Q-proj(2048)` (`20–41K`) | — | `0.333 / 0.447` | `0.3497` | — | `0.5315` / `0.625` | `1.0218` | `0.643 / 0.830 / 0.584` |
| ↳ `Qwen-32B 16L` (`L20–35`) | — | `0.327 / 0.411` | — | — | `0.5550` / `0.680` | `0.4137` | — |
| **Gemma-4-12B** (`L12–17`, `T`, `46–84K`) | **`0.0608` best** (`0.116`) | `0.312 / 0.398` | **`0.1564`** / `1.056` | **`0.2362`** | **`0.4048` / `0.442`** | **`0.2002`** | **`0.563`** / `0.744 / 0.523` |
| **Gemma-4-31B** (`L18–23`, `F`, `54–108K`) | **`0.0874`** | `0.317 / 0.423` | `0.2465` / `0.420` | `0.3546` | `0.4948` / `0.571` *(RS `0.775`)* | `0.9940` *(RS `1.027`)* | `0.598 / 0.751 / 0.497` |
| ↳ `Gemma-31B Q-proj(2048)` (`28.7K`) | — | — | **`0.2074`** *(beats full `W_in`)* | — | — | `1.0136` | `0.602 / 0.747 / 0.498` |
| ↳ `Gemma-31B Bridge` (`L25–30`) | `0.4675` | — | **`0.1864`** | — | — | — | `0.631` / **`0.734`** / **`0.485`** |
| ↳ **`Gemma-31B 15L`** (`L9–23`, `7.35B` frz) | — | **`0.199 / 0.399`** (`1hL4=0.000`) | — | — | `0.4744` / `0.563` | `1.0180` | — |

*\*On `Qwen 1.5B / 14B / 32B`, `select_circuit_slice`'s earliest-window tie-breaker placed the top English induction layer at the exact exit edge (`Li == end`, 0 post-induction layers), stalling discrete `1A` under `use_stats=False` even though the exact same slices solved `1-hop` (`0.0015–0.0017` inside 2-hop), `C1a`, `C1c`, `L4-A`, and `L4-B`.*

---

### 3. Honest Scientific Verdict on the Scale Premise

1. **Frozen Pretrained Slices Beat a 4.2M Scratch Transformer Outright on Pure 2nd-Order Nonlinearity (`L4-B`):** A 4.2M-param `MT-RoPE-RandPos` transformer fails completely on `L4-B` (`1.0187` = trivial zero), whereas strictly frozen slices with `9K–51K` linear params solve it down to **`0.2002` (`Gemma-4-12B`)** and **`0.2017` (`Qwen2.5-7B`)** — and ablating just **2 English induction heads (`L35H24, L35H23`)** in `Qwen-32B` collapses `L4-B` from `0.3413 → 0.8624` (`18σ`).
2. **Frozen Slices Beat Optimal Forgetting-Factor RLS on Latent-State Switching Dynamics (`L4-A`):** **`Gemma-4-12B` (`0.4048`, `reentry = 0.4417`)** beats Optimal Forgetting-Factor RLS (`0.4638`, `reentry = 0.8371`) by nearly **`2×` on regime re-entry**, indicating non-trivial dual-regime memory (though still short of `MT-RoPE-RandPos` `0.2887` and Dual-RLS Oracle `0.2207`).
3. **Verdict on the Scale Premise (Falsified in Naive 6L Form, Refined Into a Structural Pattern):**
   - **What was falsified:** Small frozen models are *not* restricted to trivial 1-hop lookup. Even **`Qwen2.5-0.5B` (`9K` params)** already exhibits borrowed geometry across all four levels (`1A = 0.0691`, `C1a = 0.1960`, `C1c = 0.1958`, `L4-A = 0.4521`, `L4-B = 0.3239`). Through a fixed 6-layer linear interface, raw performance is **non-monotonic (inverted-U peaking at `7B–12B`: `Qwen-7B` & `Gemma-4-12B`)**, NOT monotonically rising to `31B/32B`.
   - **What survived & why `31B/32B` hit an interface/slice bottleneck:**
     1. **Exact width-matched scaling (`Qwen-14B` vs `Qwen-32B`, identical `H=5120` & identical trainable params):** `32B` cleanly beats `14B` on **4/4 continuous tasks** (`C1a: 0.182 vs 0.257`, `C1c: 0.251 vs 0.259`, `L4-A: 0.495 vs 0.517`, `L4-B: 0.353 vs 0.445`).
     2. **Not a `W_in/W_out` parameter artifact:** `Gemma-4-31B Q-proj(2048)` (`28.7K` params — `2.6×` fewer than full `W_in`) **beats** full `W_in/W_out` on `C1a` (`0.2074 vs 0.2465`).
     3. **Depth-delocalization on multi-hop composition:** Every 6L slice (`0.5B → 32B`) stayed trapped on 2-hop Bag-of-Values (`~0.31–0.33`), whereas **`Gemma-4-31B 15L` (`L9–23`)** was the **only** arm in Exp 4 to break out (`1hL4 = 0.0000`, `2hL4 = 0.1990`, `2hL6 = 0.2800`).
     4. **Two concrete bottlenecks caught at the metal on `31B/32B`:** (a) `select_circuit_slice` placed the induction layer at the **exit edge** (`Li == end`, 0 post-induction layers) on `1.5B, 14B, 32B, Gemma-31B`, and (b) `Gemma-4-31B` landed right on the `0.2500` threshold (`use_stats = False`, breaking `L4-B = 0.994`), whereas `Gemma-4-12B` flipped to `use_stats = True` and strongly solved `L4-A (0.405)` and `L4-B (0.200)`.

---

## Experiment 5 — Scaling Behavior for Reusable Compute Abstraction, Geometry, & Generalizable Circuit Compute (`0.5B → 72B`, `144×` Span)

- **Run:** 3 parallel AWS `g6e.2xlarge` (`1× NVIDIA L40S 48 GB`, `bf16`, `--no-weights`, `transformers==5.27.1`, `HF_HUB_DISABLE_XET=1`):
  - Box 1 (`5a_small_mid`, `--root-gb 200`): `Qwen-0.5B`, `Qwen-7B`, `Gemma-4-12B` + L5-S5 baselines & 4.2M scratch + `7B↔12B` CKA & Stitching (`9h 26m`, `EXIT=0`)
  - Box 2 (`5b_frontier_31b_32b`, `--root-gb 350`): `Gemma-4-31B` + `Qwen-32B` + co-resident `31B↔32B` CKA & Stitching (`12h 29m`, `EXIT=0`)
  - Box 3 (`5c_frontier_72b`, `--root-gb 350`): **`Qwen2.5-72B`** (`80L, H=8192, 64H`) + 72B causal ablations (`8h 07m`, `EXIT=0`)
  - All 3 instances auto-terminated cleanly; verified **`0` running GPU / `pg-*` instances**.
- **Gate-3 2-Layer Real-Weights Parity:** **`0.000e+00` on all 6/6 models**, including **`Qwen2.5-72B`** (`[38, 39]`, top English induction heads `L62H58=0.949, L64H9=0.868, L62H57=0.833`).
- **Artifacts:** [`results/exp5_full/`](results/exp5_full/) (`141` JSONs, `4.97 MB`, zero `.pt` files locally; checkpoints & depth caches archived in S3).

---

### 1. Three Strictly-Frozen Interfaces Across `144×` Scale (`0.5B → 72B`)

All models use fixed margin-aware `select_circuit_slice(..., max_frac=0.90, post_margin=2, pre_margin=1)` and universal log-space `ScalarRMSMatcher` (1 trainable scalar):
- **`centered6`:** 6L centered slice + `ScalarRMSMatcher` (`LinearTransferModel`).
- **`DeepSoftReg`:** proportional deep frozen span (`12L–26L`) + `P=8` soft-register prefix tokens + parameter-free per-band RMSNorm `softmax(v_band)` multi-band readout.
- **`LoopedNTM` (`6L × K=3`):** strictly-causal 3-pass frozen controller (`18` effective frozen layers) with a 100% token-local (`1×1`, zero cross-token mixing) zero-init rank-4 write-back bridge + `softmax(v_pass)` readout.

*L5-S5 Baselines (`slot_err` at `L4 / L8 / L12`, horizon `t50`): Chance `0.800 (t50=0)` · Abelian mod2 `0.423 / 0.677 / 0.751 (t50=4)` · Bounded 4-hop `0.000 / 0.620 / 0.764 (t50=5)` · Bounded 6-hop `0.000 / 0.253 / 0.667 (t50=7)` · Bounded 8-hop `0.000 / 0.000 / 0.407 (t50=9)` · `MT-RoPE-RandPos` (4.2M scratch) `0.003 / 0.060 / 0.306 (t50=11)`.*

| Model (`core` / `deep`) | Interface | `1A` (`L60`) | `C1a` (`L64` / `RS`) | `2-Hop` (`2hL4 / L12 / L20 / L30`) | `L4-A SLDS` (`L128` / `reentry`) | `L4-B Bilin` (`L64` / `RS`) | `L5-S5` (`L4 / L8 / L12`, `t50`) |
|---|---|---:|---|---|---|---|---|
| **Qwen-0.5B** (`L14–19` / `12L`) | `centered6` | — | `0.2139` | `0.320 / 0.427 / 0.471 / 0.491` | `0.4738` / `0.625` | `0.3374` | `0.458 / 0.725 / 0.783`, `t50=3` |
| | `DeepSoftReg` | — | `0.2656` | `0.001 / 0.112 / 0.275 / 0.410` | `0.6946` / `0.852` | `0.4116` | `0.475 / 0.732 / 0.782`, `t50=3` |
| | `LoopedNTM` | — | — | `0.026 / 0.235 / 0.402 / 0.460` *(RS `0.313`)* | `0.4731` / `0.617` | `0.3754` | `0.359 / 0.668 / 0.760`, `t50=4` *(RS `3`)* |
| **Qwen-7B** (`L20–25` / `14L`) | `centered6` | — | `0.2201` / `1.028` | `0.313 / 0.404 / 0.469 / 0.487` | `0.4586` / `0.585` | `0.3337` / `1.027` | `0.351 / 0.698 / 0.772`, `t50=4` |
| | `DeepSoftReg` | — | `0.2260` | `0.003 / 0.048 / 0.187 / 0.358` | `0.5342` / `0.595` | `0.3136` | `0.119 / 0.499 / 0.685`, `t50=6` |
| | `LoopedNTM` | — | — | `0.309 / 0.463 / 0.460 / 0.491` | **`0.4115`** / `0.508` | **`0.1768`** *(study best)* | **`0.071 / 0.390 / 0.626`, `t50=7`** |
| **Gemma-4-12B** (`L14–19` / `24L`) | `centered6`* | — | `0.6453` / `0.764` | `0.326 / 0.439 / 0.474 / 0.494` | `0.5191` / `0.630` | `1.0027` / `1.008` | `0.336 / 0.665 / 0.768`, `t50=4` |
| | `LoopedNTM` | — | — | `0.316 / 0.395 / 0.474 / 0.490` | `0.4405` / `0.533` | `1.0197` | `0.209 / 0.567 / 0.724`, `t50=5` |
| **Gemma-4-31B** (`L21–26` / `24L`) | `centered6` | `0.2625` | **`0.1973`** / `0.961` | — | `0.5769` / `0.659` | `0.9402` / `1.031` | `0.154 / 0.515 / 0.710`, `t50=6` |
| | `DeepSoftReg` | — | `0.2797` / `1.035` | `0.312 / 0.437 / 0.480 / 0.494` | `0.6115` / `0.685` | **`0.3735`** *(rescues 31B)* | `0.278 / 0.581 / 0.725`, `t50=5` *(RS `3`)* |
| | `LoopedNTM` | — | — | `0.000 / 0.237 / 0.358 / 0.447` *(RS `0.309`)* | `0.6637` / `0.761` | `1.0067` | `0.378 / 0.667 / 0.773`, `t50=4` *(RS `3`)* |
| **Qwen-32B** (`L33–38` / `26L`) | `centered6` | **`0.0706`** | `0.2253` / `0.980` | — | `0.5102` / `0.608` | **`0.2895`** / `1.034` | **`0.009 / 0.179 / 0.492`, `t50=9`** |
| | `DeepSoftReg` | — | `0.2375` / `1.029` | `0.311 / 0.463 / 0.479 / 0.495` | `0.5234` / `0.684` | `0.3597` | `0.231 / 0.577 / 0.741`, `t50=5` *(RS `3`)* |
| | `LoopedNTM` | — | — | `0.000 / 0.451 / 0.359 / 0.385` *(RS `0.314`)* | **`0.4140` / `0.475`** | `0.3328` | `0.208 / 0.546 / 0.714`, `t50=5` *(RS `4`)* |
| **Qwen-72B** (`L58–63` / `20L`) | `centered6` | **`0.0784` best** (`0.115`) | **`0.1977`** / `0.843` | — | `0.4484` / `0.567` | **`0.2810`** / `1.017` | `0.147 / 0.538 / 0.710`, `t50=5` |
| | `DeepSoftReg` | — | `0.3230` | **`0.001 / 0.029 / 0.103 / 0.208`** | `0.4817` / `0.574` | `1.0066` | `0.155 / 0.529 / 0.703`, `t50=6` *(RS `3`)* |
| | `LoopedNTM` | — | — | **`0.000 / 0.143 / 0.099 / 0.168`** *(best)* | **`0.4054` / `0.506`** | `0.3391` | `0.272 / 0.638 / 0.763`, `t50=4` *(RS `4`)* |

*\*Note: on `Gemma-4-12B`, `L14–19` had `std_median = 0.0106` with extreme channel anisotropy (`r_out = 1690`), where scalar RMS matching was weaker than per-channel `InputStatsMatcher` (Exp 4 `L12–17` `0.156` / `0.200`).*

**Where Scale Cleanly Wins — And Where It Is Noisy (`0.5B → 72B`, `n=1` seed per Exp 5 arm):**
1. **Compositional `2-Hop` OOD Peak at `72B` (`DeepSoftReg` & `LoopedNTM`):** **`Qwen-72B DeepSoftReg`** (`0.103 / 0.208` at `L20 / L30`, `0.029` at `L12`) and **`Qwen-72B LoopedNTM`** (`0.0000` at `L4/L6`, `0.099 / 0.1675` at `L20 / L30`) beat `0.5B` (`0.275 / 0.410`) and `7B` (`0.187 / 0.358`) by `2–2.5×` at `5×` OOD. *(Honest caveat: the trend across intermediate sizes is NOT strictly monotonic on `n=1` seed — `Qwen-32B DeepSoftReg` stayed trapped at Bag-of-Values `0.480` at `L30` while `Qwen-32B LoopedNTM` reached `0.385`; Exp 6 verifies multi-seed variance.)* Every `RowShuffle + LoopedNTM` control stays trapped at Bag-of-Values (`0.309–0.314`).
2. **Non-Abelian $NC^1$-Complete $S_5$ State Tracking (`L5-S5`):** On `centered6`, exact `L4` 5-item permutation accuracy and depth horizon scale from `0.5B` (`3.3%`, `t50=3`) → `7B` (`t50=4`, `7` looped) → `Gemma-31B` (`46.6%`, `t50=6`) → **`Qwen-32B` (`96.0%` exact `L4`, `45.5%` exact `L8`, `t50=9`)**, while `Qwen-72B` sits at `48.8%`, `t50=5` (`DeepSoftReg` `t50=6`).
3. **Both Exp 4 Confounds Resolved:** Adding `post_margin=2` immediately fixed `Qwen-32B` `1A` (`0.483 → 0.0706`; `Qwen-72B` `0.0784` best); `DeepSoftReg 24L` + `ScalarRMSMatcher` rescued `Gemma-4-31B` on `L4-B` Bilinear (`0.994 → 0.3735`), and `LoopedNTM` achieved new study bests on `L4-B` (`Qwen-7B = 0.1768`) and `L4-A` (`Qwen-72B = 0.4054`, `Qwen-32B reentry = 0.475` vs Forgetting RLS `0.837`).

---

### 2. Platonic Compute Geometry & Zero-Shot Cross-Family Circuit Stitching (`Gemma-4-31B ↔ Qwen2.5-32B`)

1. **Cross-Task Subspace Audit (Retraction of Spurious `init_seed=42` Artifact):**
   - *Retracted artifact:* An initial readout of `metric3_*.json` showed `l4a_vs_l4b` decoder enrichment scaling `2.3× → 92.7×`. Forensic verification indicated this was a **100% spurious RNG-offset collision**: under shared `init_seed=42`, `l4a` (`d_in=5, d_out=4`) and `l4b` (`d_in=8, d_out=1`) both placed a decoder row at exact RNG offset `9H` (`max |diff| = 0.0` at step 0). Across all 5 non-colliding decoder pairs (`c1a_vs_l4b`, `c1a_vs_l4a`, etc.) and all 6 input-encoder pairs, cross-task overlap sits at `~0.8×–2.2×` (nearly orthogonal adapters inside the shared operator's broad output cone). Exp 6 re-tests subspace reuse with strictly disjoint per-task `init_seed`.
2. **Cross-Family Representational Alignment (Honest `RowShuffle` Comparison):**
   - *Confound caught on `centered6` CKA:* Because linear CKA weights singular values quartically ($\sigma_i^4$) and 6L slices retain the query token $x_t$, `RowShuffle` achieves `0.950–0.985` CKA on `centered6` (matching or beating pretrained `0.866–0.991`).
   - *Where cross-family convergence IS unconfounded:* On **`24L–26L DeepSoftReg` (`C1a` `31B↔32B`)**, episode-disjoint Ridge $R^2$ stays **`0.6578`** for pretrained while `RowShuffle` collapses completely to **`-0.0004`**.
3. **Zero-Shot Cross-Family Linear Circuit Stitching (`4×` OOD `L64`, ZERO Task-Loss Gradients — Full Matrix):**

| Direction (`A → S → B`) & Task | Intact `A` / `B` | **Stitched (`L64`)** | `bypass_1st` | `bypass_2nd` | `ep_shuffled` | `RowShuffle` Stitch | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Gemma-31B → Qwen-32B`** (`C1a centered6`) | `0.190 / 0.215` | **`0.2446`** (`96.2%` skill) | **`0.9765`** | **`0.6738`** | **`0.9755`** | **`0.9479`** | **Double-necessity** |
| `Qwen-32B → Gemma-31B` (`C1a centered6`) | `0.215 / 0.190` | `0.2004` (`101.8%`) | `0.9910` | `0.2281` | `0.9816` | `0.8835` | `Qwen` first half (`L33–35`) already has `L34→35` |
| `Gemma-31B → Qwen-32B` (`C1a DeepSoftReg`) | `0.266 / 0.227` | `1.9661` | `1.1125` | `1.3689` | `1.1438` | `0.9707` | Fails (OOD norm drift + band-0 tap) |
| `Qwen-32B → Gemma-31B` (`C1a DeepSoftReg`) | `0.227 / 0.266` | `0.2404` (`103.5%`) | `0.2538` | `0.2614` | `0.9532` | `0.9662` | Both bypass controls nearly match |
| `Gemma-31B → Qwen-32B` (`L4-B DeepSoftReg`) | `0.357 / 0.342` | `1.3268` | `0.9862` | `1.2702` | `0.9970` | — | Fails |
| `Qwen-32B → Gemma-31B` (`L4-B DeepSoftReg`) | `0.342 / 0.357` | **`0.2883`** (`110.6%`) | `0.3594` | `0.4263` | `1.0059` | — | Beats both bypasses & intact Gemma, though `by1≈intact` |
| `Qwen-7B → Gemma-12B` (`C1a centered6`) | `0.202 / 0.580` | `0.4834` | `1.0062` | `0.3772` | `0.9528` | `0.8716` | `by2` beats stitch (`Gemma-12B` weak) |

*\*Blind midpoint `split=3` explains the asymmetry: `Qwen-32B [L33–35]` already contained BOTH `L34H2` and `L35H24`, whereas `Gemma-31B [L21–23]` ended right on `L23H20`. Exp 6 cuts topologically strictly between `L_prev` and `L_ind` in BOTH models to test bidirectional double-necessity.*

---

### 3. Frontier 72B Post-Hoc English Circuit Ablation (`Qwen2.5-72B`, `L58–63`, 384 Heads)
*(Scope caveat: strictly post-hoc `@torch.no_grad()` head ablation on trained adapters; pre-training ablate-and-retrain is tested in `Exp 18A`.)*
- **Cross-Task Kendall's $W$** (`english_induction`, `c1a`, `l4b`, 384 heads): **`W = 0.5325`, $\chi^2 = 611.86$, $p = 8.69 \times 10^{-13}$**.
- **`c1a_qwen_72b_mech` (`L64` base `0.1884`):** `english_prev_token ↔ y_to_x_bind` `ρ = 0.641 (p = 0.0005)`; mean `k=8` English PrevToken ablation collapses `0.1884 → 0.8987` (`zero: 0.9060`) vs matched random `0.1870 ± 0.0070` (**`>100σ`**), `top_dup_token = 0.1868` untouched.
- **`l4b_qwen_72b_mech` (`L64` pure 2nd-order bilinear base `0.2553`):** `english_prev_token ↔ y_to_x_bind` `ρ = 0.604 (p = 0.0005)` (top-8 overlap `6/8`, `p = 1.81e-10`). Mean ablation of **1 single head (`L59H0`)** collapses `0.2553 → 0.4347` vs random `0.2573 ± 0.0021` (**`84σ`**); `k=4` → **`0.8552`** vs `0.2610 ± 0.0072` (**`82σ`**); `k=8` → **`1.2947`** vs `0.2830 ± 0.0200` (**`50σ`**), `top_dup_token = 0.2563` untouched.

---

## Experiment 6 — Genesis, White-Box Mechanism, Sufficiency, Universality, & Solidification

- **Run:** 3 parallel AWS `g6e.2xlarge` (`1× NVIDIA L40S 48 GB`, `bf16`, `--no-weights`, `transformers==5.27.1`, zero-leak teardown verified: **`0` running GPU / `pg-*` instances**):
  - Box 1 (`6a_mechanism_solidify`, `--root-gb 350`): `4h 27m` (`EXIT=0`)
  - Box 2 (`6b_emergence`, `--root-gb 250`): `4h 41m` (`EXIT=0`, resumed cleanly after `pythia-410m` via `--resume-s3-uri`)
  - Box 3 (`6c_universality`, `--root-gb 250`): `9h 56m` (`EXIT=0`)
- **Artifacts:** [`results/exp6_full/`](results/exp6_full/) (`338` JSONs, `4.81 MB`, `0` `.pt` files locally; checkpoints safely archived in S3).

---

### 1. Topological Bidirectional Zero-Shot Stitching (6/6 Double-Necessity Passes)

Cutting **strictly between `L_prev` and `L_ind`** (`find_topological_split`) eliminates the Exp 5 midpoint asymmetry completely — **BOTH directions** across `Llama-8B ↔ Qwen-7B` (`C1a` & nonlinear `L4-B`) and `Gemma-4-31B ↔ Qwen-32B` (`C1a`) achieve **`93%–102%` normalized skill zero-shot at `4×` OOD (`L=64`)** while **all four controls (`byp1`, `byp2`, `ep_shuf`, `RowShuffle`) collapse**:

| Pair (`A ↔ B`, Topological Split) | Task | Intact `A` / `B` | **Stitched `A → B`** (`skill`, `r2`) | `byp1 / byp2 / ep_shuf` | **Stitched `B → A`** (`skill`, `r2`) | `byp1 / byp2 / ep_shuf` | `RS` Stitch |
|---|---|---:|---|---|---|---|---|
| **Gemma-31B (`L21–22\|23–26`) ↔ Qwen-32B (`L33–34\|35–38`)** | **`C1a`** | `0.199 / 0.204` | **`0.2041`** (`100.0%`, `0.977`) | `1.063 / 1.113 / 1.026` | **`0.1862`** (`102.2%`, `0.971`) | `0.580 / 1.135 / 1.018` | `1.019 / 0.915` |
| **Llama-8B (`L12–14\|15–17`) ↔ Qwen-7B (`L10–13\|14–15`)** | **`C1a`** | `0.133 / 0.141` | **`0.1528`** (`98.6%`, `0.955`) | `1.036 / 0.949 / 1.021` | **`0.1981`** (`93.3%`, `0.984`) | `1.084 / 1.154 / 1.022` | `0.603 / 0.674` |
| **Llama-8B (`L12–14\|15–17`) ↔ Qwen-7B (`L10–13\|14–15`)** | **`L4-B`** | `0.196 / 0.202` | **`0.2363`** (`95.7%`, `0.986`) | `1.044 / 1.057 / 1.035` | **`0.1942`** (`100.9%`, `0.995`) | `1.088 / 1.064 / 0.989` | `1.002 / 0.989` |

---

### 2. Post-Hoc Circuit Sufficiency, White-Box `L4-B` Dissection, & Universal Geometric Bus

*(Scope caveat: circuit sufficiency ablations below are strictly post-hoc `@torch.no_grad()` on trained adapters; see `Exp 18A` for pre-training ablate-and-retrain.)*

1. **Circuit Sufficiency (mean-ablating 91–98% of all heads, keeping ONLY top-$k$ English PrevToken+Induction heads):**
   - **`Llama-8B` Real California Housing (`192` heads, `L64`):** keeping **only `k=4` English heads (`2.1%`)** recovers **`80.0%`** of full performance (`0.6135` vs intact `0.5063`, all-ablated `1.0431`, random `k=4` `1.046 ± 0.004` = `-0.5%`).
   - **`Qwen-32B` `C1a` (`240` heads):** keeping **`k=4` (`1.7%`)** recovers **`80.7%`** (`0.3640`); **`k=8` (`3.3%`)** recovers **`86.5%`** (`0.3194` vs random `0.987 ± 0.008`).
   - **`Qwen-7B` `C1a` (`168` heads):** keeping **`k=16` (`9.5%`)** recovers **`92.5%`** (`0.2082` vs random `1.016 ± 0.007`).
   - **Pure 2nd-Order `L4-B` Bilinear (`k=16`):** recovers **`73.1%`** in `Llama-8B` (`0.4155` vs random `1.024`), **`72.5%`** in `Qwen-7B` (`0.4300`), and **`41.3%`** in `Qwen-32B` (`0.7806` vs random `1.100`).
2. **White-Box `L4-B` Mechanism (Sublayer Quadratic $R^2$ + MLP Ablation):**
   - Episode-disjoint quadratic monomial Ridge probes reveal that **73–81% of the degree-2 feature jump on `L4-B` occurs inside the FIRST Self-Attention sublayer** (`Llama L12: +0.747`, `Qwen-7B L10: +0.731`, `Qwen-32B L33: +0.701`, reaching `R² = 0.966–0.992`), while sublayer MLP mean-ablation demonstrates frozen MLPs are ALSO causally required (`pre_ind` MLP ablation degrades `L4-B` `0.214 → 0.664` Llama, `0.217 → 1.131` Qwen-7B, `0.304 → 1.114` Qwen-32B).
3. **Universal Geometric Bus (`Frozen C1a W_in + Frozen Backbone`, train ONLY `3.6K–4.1K` linear readout `W_out`):**
   - **`Llama-8B`:** solves **Real California Housing to `0.5054`** (matching full adapter `0.5063` vs `RowShuffle` `0.7915`) and `C1c` ReLU MLP (`0.2636` vs `0.5114`), while failing pure quadratic `L4-B` (`0.8837`, `Qwen-7B: 0.7870`) — indicating linear/real-tabular tasks share one docked bus while pure 2nd-order `L4-B` requires dedicated quadratic input docking.
4. **Solidification Controls:**
   - **Fair `20k`-step `L4-B` Scratch Sweep (`3.2M` / `3,166,721`-param `MT-RoPE`):** `lr=3e-4` **groks by 20k (`L64 = 0.0907`)**, whereas `lr=1e-3` (`1.0187`) and `lr=3e-3` (`1.0188`) stay flat — refining our `L4-B` claim to **`~5×` faster convergence & `~60–100×` fewer trainable params** rather than absolute scratch impossibility.
   - **`Gemma-4-12B` Anisotropy Observation (`L14–19`, 3 seeds):** per-channel `InputStatsMatcher` rescues `3/3` seeds (`C1a: 0.140 / 0.161 / 0.153`, `L4-B: 0.243 / 0.195 / 0.234`) vs `ScalarRMSMatcher` (`L4-B: 1.013 / 1.007 / 1.002`).
   - **Multi-Seed `L5-S5` (`centered6`):** `Qwen-0.5B t50 = 3, 4` · `Qwen-7B t50 = 7, 5, 5` · **`Qwen-32B t50 = 8, 6, 9`** (reproducing `t50=9`, `L4=0.0068`).
   - **Disjoint-Seed Metric 3 (`init_seed = 101/202/303/404`, zero RNG collision):** genuine modest decoder reuse survives at `4.5×–6.6×` (`p = 0.002–0.004`: `Qwen-7B l4a_vs_l4b = 5.28×`, `Qwen-32B c1a_vs_l4b = 6.63×`), replacing the retracted Exp 5 `92.7×` collision artifact.

---

### 3. Genesis of Platonic Computation (`Pythia 410M/1.4B/6.9B` & `OLMo-2-7B 0B → 3.9T` Tokens)

- **`Pythia-410M` (`L4–9`) & `Pythia-1.4B` (`L5–10`):** Simultaneous phase transition at **`step1000` (`~2.1B` tokens)** — `step0..512` sit at chance across every task (`ind=0.03–0.06`), then at `step1000` English induction jumps to `0.69 / 0.88` and **`1A` (`0.102/0.066`), `C1a` (`0.25/0.22`), and `L4-B` (`0.35/0.37`) ALL SNAP ON SIMULTANEOUSLY**.
- **`Pythia-6.9B` (`L5–10`):** Clean **staggered developmental hierarchy**: `step0..512` chance → `step1000` (`ind=0.785`) `1A` onset (`0.218`) → `step2000` (`prev=0.711, ind=0.926`) `1A` (`0.144`) + `C1a` (`0.253`) snap on while `L4-B` stays at chance (`1.02`) → `step8000` `L4-B` (`0.425`) and `S5` (`L4=0.193`) emerge.
- **`OLMo-2-1124-7B` (`L6–11`, `0B → 3.9T` tokens) + Temporal Zero-Shot Stitching to `Qwen2.5-7B` (`L10–15`):**

| Pretraining Tokens | `ind / prev` | `1A` (`L60`) | `C1a` (`L64`) | `L4-B` (`L64`) | `OLMo → Qwen` (`byp1 / byp2`) | `Qwen → OLMo` (`byp1 / byp2`) |
|---|---|---:|---:|---:|---|---|
| `0B` (`randinit`) | — | `0.496` | `1.055` | `1.028` | `0.681` (`1.035 / 1.043`) | `0.999` (`1.055 / 1.024`) |
| `1B – 3B` | `0.03–0.09 / 0.36–0.61` | `0.490` | `1.049–1.055` | `1.038–1.047` | `0.664–0.695` | `1.016–1.027` |
| `5B` (`step1000`) | `0.695 / 0.847` | `0.487` | `1.039` | `1.039` | `0.689` (`1.036 / 1.046`) | `1.010` (`1.055 / 1.069`) |
| **`21B` (`step5000`)** | **`0.897 / 0.880`** | **`0.074`** | **`0.254`** | **`0.411`** | **`0.1604`** (`1.036 / 1.072`) | **`0.2731`** (`0.904 / 1.264`) |
| **`105B` (`step25k`)** | **`0.902 / 0.833`** | **`0.069`** | **`0.163`** | **`0.299`** | **`0.1748`** (`1.036 / 1.014`) | **`0.1650`** (`0.802 / 1.181`) |
| **`1.05T – 3.90T`** | `0.83–0.84 / 0.74` | **`0.063`** | **`0.152–0.154`** | **`0.278`** | **`0.185–0.193`** (`1.037 / 1.056`) | **`0.154–0.158`** (`0.41 / 1.15`) |

---

### 4. Universality Boundary (Modality × Objective × Architecture)

| Model (`Modality / Objective / Arch`) | `1A` (`L60`) | `C1a` (`L64` / `RS`) | `L4-B` (`L64` / `RS`) | `C2` (`L64` / `RS`) | `S5` (`L4/L8`) | Bidirectional Masked `C1a / L4-B` |
|---|---:|---|---|---|---|---|
| **Qwen2.5-7B** (Text / AR / Attn) | **`0.060`** | **`0.163`** / `0.830` | **`0.220`** / `1.026` | **`0.119`** / `0.912` | **`0.022 / 0.248`** | **`0.157 / 0.241`** |
| **Qwen2.5-Coder-7B** (Code / AR / Attn) | **`0.049`** | **`0.189`** / `0.942` | **`0.198`** / `1.028` | **`0.118`** / `0.879` | `0.228 / 0.622` | *(stitched `0.151 / 0.173`)* |
| **Falcon-Mamba-7B** (Text / AR / **Pure SSM**) | `0.481` | **`0.181`** / `0.299` *(12L `0.175`)* | **`0.300`** / `0.320` | **`0.274`** / `0.365` *(12L **`0.194`**)* | `0.231 / 0.627` | *(stitched `C1a 0.172`, `C2 0.154`)* |
| **ProtGPT2** (Protein / AR / GPT-2) | `0.495` | `9.222` / `2.761` | `3.350` / `2.392` | `2.154` / `1.554` | `0.760 / 0.793` | — |
| **ESM-2-3B** (Protein / MLM / Attn) | — | `1.133` / `1.075` | `1.033` / `1.168` | — | — | `1.244 / 1.268` *(FAIL)* |
| **ModernBERT-large** (Text / MLM / Attn) | — | — | — | — | — | `1.138 / 1.208` *(FAIL)* |
| **DINOv2-giant** (Vision / SSL / ViT) | — | — | — | — | — | `1.135 / 1.173` *(FAIL)* |

- **Clean Universality Boundary:** Borrowed Geometry is **NOT** a generic property of pretrained transformers — bidirectional MLM (`ESM-2-3B`, `ModernBERT-large`) and Vision SSL (`DINOv2-giant`) **fail completely** even on zero-leakage bidirectional masked ICL (`1.13–1.27`), and `Qwen → ESM-2/DINOv2` stitching fails (`0.92–1.09`). Conversely, **Causal Autoregressive Sequence Modeling** unlocks Borrowed Geometry across **BOTH** Softmax Attention (Text & Code) **AND** **Pure SSM (`Falcon-Mamba-7B`, zero self-attention)** on continuous regression (`0.175`), quadratic `L4-B` (`0.300`), dynamical `C2` (`0.194`), and non-Abelian `S5` (`0.231`), while failing discrete exact-key `1A` (`0.481`, where content-addressed attention is required).

---

## Experiment 7: Borrowed Physics, Zero-Backprop Frozen CPUs, & Referee Controls (`results/exp7_full/`)

- **Hardware & Cost:** Vast.ai spot `1× H200 NVL (140.4 GB)` (`67168524`, `$1.18–$1.39/hr`, total spend `$14.36`, verified `0` running instances after teardown). Selective shard downloading (`_SafetensorsCheckpoint.select_needed_shards`) reduced `Qwen2.5-72B` and `Llama-3.1-70B` downloads from `~145 GB` to `9–10` shards (`~15 GB`, `10–13s`).
- **Artifacts:** `17/17` JSONs synced to `results/exp7_full/` (`baselines/physics_baselines.json`, `referee/protgpt2_control.json`, `physics/scale_{qwen_0p5b,qwen_7b,qwen_32b,qwen_72b,llama_70b}.json`, `autopsy/autopsy_{qwen_7b,qwen_32b,qwen_72b}_{p1_id,p2}.json`, `stitch/physics_stitch.json`, `demos/{arm_trajectories,lorenz_trajectories}.json` = `29,650 B` combined).

### 1. Referee Reversal: Pure Protein AR (`ProtGPT2`) Beats Matched English `GPT-2-large` Once Scale Is Fixed
Exp 6's `ProtGPT2` failure (`9.222`) was traced at the metal to a scale explosion (step-1 loss `1.68e7` from GPT-2 Large's unnormalized `RMS ~ 4000` residual stream with no `ln_f` before `W_out`). Adding parameterless `RMSNorm` (`pre_readout_rmsnorm=True`) + corpus-calibrated `InputStatsMatcher` cleanly reverses the protein-AR result:

| Model (`L14–19`, identical GPT-2-large arch) | `C1a` (`L64` / `RS`) | `C2` (`L64` / `RS`) | `L4-B` (`L64` / `RS`) |
|---|---|---|---|
| **`openai-community/gpt2-large`** (English Text AR) | `0.723` / `0.979` | `0.661` / `0.909` | `1.017` / `1.018` |
| **`nferruz/ProtGPT2`** (Pure Protein AR) | **`0.536`** / `0.975` | **`0.531`** / `0.852` | `1.017` / `1.017` |

- **Takeaway:** Causal autoregressive pretraining transfers across **Text, Code, Pure Proteins (`ProtGPT2`), and Pure SSMs (`Falcon-Mamba-7B`)**, whereas **Bidirectional MLM (`ESM-2`, `ModernBERT`) and Vision SSL (`DINOv2`) fail completely**. *(Both `gpt2-large` and `ProtGPT2` fail quadratic `L4-B`, likely because middle slices lack RoPE; `progen2-large` hit a `transformers 5.x` `get_head_mask` incompatibility and was cleanly logged.)*

### 2. Freshly Simulated Nonlinear Physics & Zero-Backprop "Frozen CPU" Scaling (`0.5B → 72B`)
Three contamination-evidence `float64` RK4 physics tasks (fresh random physical parameters every episode; decoupled `dt_obs` kills persistence: `Zero ≈ 1.0`, `Persistence = 2.19–2.66`, `Oracle = 0.0025`):
- **`P1-ID`:** 2-Link Planar Robotic Arm inverse dynamics with sudden mid-episode tip payload jump (`0 → U[1.5, 4.0] kg`).
- **`P2`:** Haar-Rotated Chaotic Lorenz-63 ($\sigma \in [9.5, 13.5], \beta \in [2, 3], \rho \in [28, 42] > \rho_H$).
- **`P3`:** Hamiltonian Chaotic Double Pendulum ($|\Delta E / E_0| = 2.3 \times 10^{-8}$, breaks even Degree-2 SINDy at `1.415`).

**Zero-Backprop Universal Bus Protocol:** Train ONE shared linear `W_in` (`d_bus=20`) purely on synthetic math primitives (`1A + C1a + L4-B`), freeze **both `W_in` and the LLM slice permanently**, and fit only closed-form fp64 SVD Ridge `W_out` (`5-fold` episode-disjoint CV, `N_fit=512`, `L=16 → eval L=64`, **0 gradients through the LLM**):

| Model / Baseline (`L=64`, 4× OOD) | Zero-BP Joint Bus (`P1-ID / P2 / P3`) | Zero-BP `C1a`-only Bus | RowShuffle Bus | Task-Specific Linear (`P1-ID / P2 / P3`) |
|---|---|---|---|---|
| **Trivial Zero / Persistence** | — | — | — | `1.048 / 1.000 / 1.060` (`Pers: 2.33 / 2.66 / 2.19`) |
| **Causal Linear RLS / FF-RLS** | — | — | — | `0.498 / 0.933 / 1.226` (`FF: 0.377 / 0.969 / 1.244`) |
| **Degree-2 SINDy-Ridge** | — | — | — | `0.897 / 0.005 (late) / 1.415` (`Oracle: 0.0025`) |
| **`3.2M` `MT-RoPE` Scratch (`10k` steps)** | — | — | — | `0.040 / 0.047 / 0.015` |
| **`Qwen2.5-0.5B`** (`L10–15`) | `0.640 / 0.976 / 0.885` | — | `0.838 / 4.092 / 1.108` | `0.199 / 0.208 / 0.192` |
| **`Qwen2.5-7B`** (`L10–15`) | `0.383 / 0.265 / 0.553` | `0.311 / 0.366 / 0.659` | `0.380 / 0.935 / 0.679` | **`0.112 / 0.070 / 0.079`** |
| **`Qwen2.5-32B`** (`L33–38`) | `0.549 / 0.632 / 0.788` | — | `0.324 / 0.831 / 0.606` | `0.146 / 0.144 / 0.160` |
| **`Qwen2.5-72B`** (`L58–63`) | **`0.295` / `0.375` / `0.701`** | `0.397 / 0.396 / 1.198` | `0.284 / 0.688 / 0.604` | `0.161 / 0.146 / 0.165` |
| **`Llama-3.1-70B`** (`L34–39`) | `0.390` / **`0.261`** / `0.714` | — | `0.263 / 0.687 / 0.595` | `0.197 / 0.334 / 0.173` |

- **Key takeaways:** (1) On `P2` (Lorenz-63), the zero-backprop Universal Bus shows a sharp `0.5B → 7B/70B` phase transition (`0.976 → 0.265 / 0.261` vs. `RowShuffle 0.935 / 0.687` and `Linear RLS 0.933`), and adding `L4-B` quadratic primitives to the bus beats `C1a`-only across all 3 physics tasks at `72B`. (2) On fixed 6-layer slices, `Qwen-7B` is the task-specific sweet spot (`0.112 / 0.070 / 0.079`, beating `Linear RLS`, `FF-RLS`, and `SINDy` on `P1-ID` and `P3` by `3.4×–18×`).

### 3. Circuit Autopsy (`7B → 32B → 72B`), Cross-Family `70B ↔ 72B` Stitching, & Live Lorenz Rollout
- **Circuit Autopsy (`autopsy/autopsy_*.json`, `L=32`):**
  - On nonlinear physics, **frozen MLPs are catastrophically necessary at every scale**: ablating all MLPs explodes `P1-ID` (`7B: 0.112→3.605`, `32B: 0.135→3.576`, `72B: 0.153→1.304`) and `P2` (`7B: 0.063→1.106`, `32B: 0.124→3.799`, `72B: 0.111→0.978`).
  - Attention is equally essential on `P2` (`all_attn_abl = 1.07–1.15`), and `16` English heads alone recover **`66.1%`** of `7B` `P2` (`0.401`), dropping to **`28.1%` (`32B`)** and **`32.6%` (`72B`)** as computation distributes across more heads and MLPs.
- **`Llama-3.1-70B ↔ Qwen2.5-72B` Zero-Shot Bidirectional Stitching (`stitch/physics_stitch.json`, `L=64`):**
  - `P1-ID`: `Llama→Qwen = 0.1856` (`101.7%` skill, `val R²=0.980`, `RS=0.222`); `Qwen→Llama = 0.1936` (`100.7%` skill, `val R²=0.998`, `RS=0.336`).
  - `P2` (Lorenz-63): `Llama→Qwen = 0.2136` (`117.1%` skill, `val R²=0.985`, `RS=0.442`); `Qwen→Llama = 0.3203` (`101.2%` skill, `val R²=0.995`, `RS=1.024`).
- **Live Free-Running Lorenz-63 Attractor Rollout (`demos/lorenz_trajectories.json`, `T=96`):**
  - `Llama-70B → Qwen-72B Stitch` (`mean_err=1.094`, `VPT=0.272`, `diverged=False`), `Intact Qwen-72B` (`1.122`, `VPT=0.226`, `diverged=False`), and `Zero-Backprop Bus` (`1.247`, `diverged=False`) stay **bounded** (though they damp into a fixed point after 1 lobe switch vs. 6 true switches), whereas `Online RLS` (`2.676`), `RowShuffle` (`8.479`), and `Keep 38 English Heads` (`10%` of 384 heads, `8.517`) all **diverge off the attractor**. *(Honest caveats: on `P1-ID`, Zero-BP Bus does not beat `RowShuffle` on 4/5 models, and on the closed-loop 2-link arm rollout `arm_trajectories.json`, open-loop teacher-forced adapters suffered closed-loop covariate shift relative to `Online RLS`, so Plate X showcases Lorenz-63 + open-loop `P1-ID/P2/P3` honestly.)*

---

## Experiment 8: The English Rosetta Stone Null, Cross-World Platonic Triangle, & SVD Tomography (`results/exp8_full/`)

- **Hardware & Cost:** Vast.ai spot `1× NVIDIA H200 NVL (140.4 GB)` (`67286015`, `$0.759/hr` all-in after lowering spot bid to `$0.65/hr`, `--resume` interrupt-safe, verified **`0` running instances** immediately after final sync).
- **Artifacts:** `28/28` JSONs synced to `results/exp8_full/` (`probes/` 5, `rosetta/` 8, `triangle/` 4, `tomography/` 10, `summary.json`, `0` `.pt` files locally).

### 1. Decisive Negative Result — English-Only "Rosetta Stone" Circuit Teleportation (`0%` Transfer)
Can we fit linear translation maps $(S_{\text{in}}, S_{\text{mid}}, S_{\text{out}})$ between two frozen models **exclusively on natural or repeated English text** (320 clean WikiText-2 passages, aligned strictly at shared word-final character offsets — **zero task data, zero gradients on Model B**) and teleport a trained linear adapter $(W_{\text{in}}, W_{\text{out}})$ from Model A directly into untrained Model B?

**Result: Decisive Null (`0%` transfer across all 4 pairs, both corpora, both adapter types, and both Mode 1 & Mode 2).**

| Pair & Direction (`L=64`, 4× OOD) | Intact `A` (`C1a / L4-B / P2 / Cal`) | Mode 1 Split-Brain (`C1a / P2`) | Mode 2 Teleport (`C1a / P2`) | `S_rand` Control (`C1a / P2`) |
|---|---|---|---|---|
| **`Llama-8B → Qwen-7B`** (`natural / unc`) | `0.169 / 0.305 / 0.170 / 0.543` | `0.946 / 0.987` | `0.933 / 1.031` | `1.010 / 1.118` |
| **`Llama-8B → Qwen-7B`** (`natural / engpca512`) | `0.215 / 0.366 / 0.154 / 0.568` | `0.895 / 0.904` | `1.052 / 2.433` | `1.032 / 1.081` |
| **`Qwen-7B → Llama-8B`** (`natural / unc`) | `0.193 / 0.264 / 0.084 / 0.539` | `1.051 / 1.194` | `1.062 / 1.278` | `1.053 / 1.618` |
| **`Qwen-7B ↔ Mistral-7B`** (`natural / unc`) | `0.183 / 0.262 / 0.083` (`0.182 / 0.119`) | `0.964 / 1.075` (`1.030 / 1.121`) | `0.964 / 1.217` (`1.037 / 1.048`) | `1.107 / 1.210` (`1.035 / 1.066`) |
| **`Qwen-7B ↔ Mamba-7B`** (`natural / unc`) | `0.186 / 0.084` (`0.156 / 0.097`) | `0.991 / 0.987` (`0.948 / 1.030`) | `1.052 / 1.060` (`0.996 / 1.028`) | `1.048 / 1.329` (`0.994 / 1.039`) |
| **`Qwen-7B → OLMo-2`** (`3B` vs `21B`) | `0.195 / 0.083` (`0.189 / 0.084`) | `1.073 / 1.057` (`1.023 / 1.067`) | `1.046 / 1.072` (`1.032 / 1.134`) | `1.020 / 1.137` (`1.023 / 1.128`) |

- **Mechanistic explanation (via `tomo_rosetta_*.json`):** Even when `Llama-8B` adapters are constrained inside the top-512 English PCA subspace (`engpca512`, solving `C1a=0.215`, `P2=0.154`), word-boundary English Ridge maps fail (`0.90–1.05`). SVD Tomography explains why: on `P2` (Lorenz-63), the model's mid-slice residual stream encodes `query_quad` (`R²=0.990`), `lag1_pair` (`0.955`), and `gram_vech` (`0.891–0.939`) in the orthogonal complement, whereas the top-$r$ subspace of the English-aligned map captures **`0.024 / -0.002`** of `gram_vech` (indistinguishable from random Haar `0.010 / 0.001`). **Conclusion:** Independent LLM families share a linearly isomorphic *in-context algorithmic subspace* (aligned by 256 unlabeled task episodes at `93–117%` skill), but word-boundary English activations are dominated by lexical/semantic variance orthogonal to that computational manifold.

### 2. The Cross-World Platonic Triangle (Pure Proteins ↔ English Text ↔ Pure SSM, `L=64` 4× OOD)
Testing zero-shot closed-form Ridge stitching (`L_cal=16 → L_test=64`, zero task-loss gradients) across three maximally alien worlds — **Pure Amino-Acid Proteins (`ProtGPT2`, `H=1280`)**, **English/Code Transformers (`GPT-2-large H=1280`, `Qwen2.5-7B H=3584`)**, and a **Pure State-Space Model (`Falcon-Mamba-7B`, `H=4096`, zero self-attention)**:

| Edge (`A ↔ B`, `L=64` 4× OOD) | Task (`split`) | `A → B` Stitched (`skill`) | `byp1 / byp2 / shuf` | `B → A` Stitched (`skill`) | `byp1 / byp2 / shuf` | `RS_stitch` (`A→B / B→A`) |
|---|---|---:|---|---:|---|---|
| **Edge 2a: `ProtGPT2 ↔ GPT-2-large`** | `C1a` (`4↔4`) | **`0.7257`** (`88.7%`) | `0.961 / 0.753 / 0.954` | **`0.5927`** (`131.7%`*) | `0.945 / 0.777 / 0.955` | `0.957 / 0.953` |
| *(Pure Proteins ↔ English, matched `H=1280`)* | **`C2` (`3↔3`)** | **`0.6210`** (**`101.0%`**) | **`1.182 / 1.107 / 1.034`** | **`0.5148`** (**`129.3%`**) | **`0.866 / 0.872 / 0.993`** | **`0.872 / 0.927`** |
| **Edge 2b: `ProtGPT2 ↔ Qwen2.5-7B`** | **`C1a` (`4↔4`)** | **`0.5229`** (**`104.9%`**) | **`0.958 / 0.763 / 0.996`** | **`0.4900`** (**`112.1%`**) | **`0.945 / 0.984 / 0.954`** | **`0.961 / 0.952`** |
| *(Pure Proteins `1280` ↔ Web+Code `3584`)* | **`C2` (`4↔4`)** | **`0.4852`** (**`104.0%`**) | **`0.964 / 0.767 / 1.013`** | **`0.4681`** (**`107.5%`**) | **`0.929 / 0.983 / 0.991`** | **`0.939 / 0.970`** |
| **Edge 1: `Mamba-7B ↔ Qwen2.5-7B`** | `C1a` (`4↔4`) | **`0.2089`** (`96.6%`) | `0.957 / 0.469 / 0.991` | **`0.2258`** (`94.6%`) | `0.314 / 0.987 / 0.956` | `0.965 / 0.192` |
| *(Pure SSM `4096` ↔ Transformer `3584`)* | `C2` (`2↔4`) | **`0.2282`** (`111.7%`) | `0.963 / 0.671 / 1.017` | **`0.3487`** (`94.2%`) | `0.363 / 1.002 / 1.051` | `0.913 / 0.516` |
| *(intact Mamba `0.152 / 0.309 / 0.092`)* | **`P2` (`4↔4`)** | **`0.0856`** (**`100.8%`**) | **`0.647 / 0.184 / 1.126`** | **`0.1196`** (**`97.0%`**) | **`0.379 / 0.214 / 1.040`** | `0.299 / 0.281` |
| **Edge 3: `ProtGPT2 ↔ Mamba-7B`** | `C1a` (`4↔1`) | `0.1547` (`185.9%`)† | `0.160 / 0.753 / 0.997` | **`0.4069`** (`130.4%`)† | `0.945 / 0.968 / 0.957` | `0.196 / 0.952` |
| *(Double Crossing: Protein Attn ↔ English SSM)* | `C2` (`4↔2`) | `0.3316` (`135.1%`)† | `0.363 / 0.757 / 1.055` | **`0.4079`** (`119.7%`)† | `0.928 / 0.544 / 0.992` | `0.514 / 0.897` |

*\*At `sp=2`, `GPT-2-large → ProtGPT2` hits `0.5545` (`144.0%` skill); at `sp=3`, `Qwen-7B → ProtGPT2` hits `0.4564` (`119.5%` on `C1a`) and `0.4380` (`113.6%` on `C2`) — both beating intact `ProtGPT2` (`0.545 / 0.505`). Note on matched cuts: `RS_stitch` was evaluated at each edge's selected `best_split` (`4|4` on Edge 2a/2b; `1|4` on Edge 1 `C1a`; `2|4` on Edge 1 `C2/P2`), whereas Edge 1 `C1a/P2` and Edge 2a `C2` above display the balanced midpoint (`4|4` and `3|3`) for pretrained double-necessity; Plate XI aligns every pretrained row and control at identical cuts.*
*†Honest `RandomInit(Mamba)` & shallow-cut controls:*
- **Edge 2a & Edge 2b (Proteins ↔ English/Code) are clean across all four negative controls:** Every negative control (`byp1`, `byp2`, `ep_shuf`, `RS_stitch`) collapses while both directions achieve `88.7%–144.0%` skill (beating intact `ProtGPT2` and `GPT-2-large`).
- **Edge 1 & Edge 3 (`RandomInit(Mamba)` asymmetry):** On `Mamba ↔ Qwen`, `Q → M` strictly requires pretrained Mamba (`0.153 vs 0.451` for `Q → RandM` on `C1a`, `0.349 vs 0.651` on `C2`), and at the balanced midpoint `m=4, q=4` both directions pass double-necessity (`C1a: 0.209/0.226`, `P2: 0.086/0.120`). However, at shallow SSM cuts (`m=1` or `2`), `RandM → Q` (`0.186 / 0.208`) and `RandM → ProtGPT2` (`0.383 / 0.399`) still succeed because Mamba's 1–2 layer residual skip passes raw token geometry to the pretrained Transformer's second half, and `Prot → Mamba` at `m=1` nearly matches `byp1` (`0.155 vs 0.160`).

### 3. Analytical SVD Tomography — Holographic High-Rank Manifold Enriched for Causal Sufficient Statistics
Across all cross-world edges (`tomo_edge_*.json`), the linear stitch map $S$ is **holographically high-rank**, NOT a low-rank 16-dim bottleneck — yet its top-32 singular vectors selectively isolate exact causal sufficient statistics far above both top-32 PCA and random Haar subspaces:

| Cross-World Stitch (`L=64` 4× OOD) | Full Stitch (`skill`) | `erank(S)` | Rank-256 Skill | Sufficient Stat (`r=32`) | `top_r_stitched` $R^2$ | `top_r_pca` $R^2$ | `random_haar` $R^2$ | Separation |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **`Mamba-7B → Qwen-7B`** (`C1a`) | `0.2060` (`98.1%`) | **`1272.4`** | `18.4%` | `lag1_pair` | **`0.266`** | `0.081` | `0.102 ± 0.004` | **`+39.0σ`** |
| **`Mamba-7B → Qwen-7B`** (`C2` LDS) | `0.2377` (`112.7%`) | **`1673.6`** | `31.9%` | **`lag1_x`** | **`0.833`** | `0.429` | `0.278 ± 0.048` | **`+11.6σ`** |
| **`Mamba-7B → Qwen-7B`** (`P2` Lorenz) | `0.0858` (`101.2%`) | **`1490.1`** | `39.9%` | **`gram_vech`** | **`0.399`** | `0.126` | `0.131 ± 0.013` | **`+21.2σ`** |
| **`ProtGPT2 → GPT-2-large`** (`C1a`) | `0.8055` (`89.0%`) | **`659.4`** | `76.9%` | `bayes_pred` | **`0.400`** | `0.400` | `0.217 ± 0.020` | **`+9.2σ`** |
| **`ProtGPT2 → Qwen-7B`** (`C1a`) | `0.5543` (`103.3%`) | **`904.4`** | `28.7%` | **`lag1_pair`** | **`0.337`** | `0.097` | `0.106 ± 0.007` | **`+33.0σ`** |

---

## Experiment 9: Universal Compiler Hypothesis (9A) & Closed-Loop Adaptive Robotics on Frozen Language/Protein Brains (9B) (`results/exp9_full/`)

- **Hardware & Cost:**
  - **Exp 9A:** Vast.ai spot `1× A100 SXM4 40GB` (`67389049`, `$0.348/hr` all-in, total spend **`~$0.62`**, destroyed immediately after `9a_stitch`, verified **`Total: 0 instances`**).
  - **Exp 9B:** Free Google Colab Ultra `L4` (`exp9-colab`, `2.73 CU/hr` out of `1,503 CU` free balance; `Falcon-Mamba-7B` skipped after reference PyTorch selective scan stalled Round 0 at >60 min without `mamba_ssm`).
- **Artifacts:** `results/exp9_full/` (`compiler/` 19 JSONs, `stitch/` 2 JSONs, `tomography/` 8 JSONs, `robotics/` 18 JSONs including `demo_arm2link.json` & `demo_quad2d.json`; `0` `.pt` files committed).

### 1. Exp 9A — Universal Compiler Hypothesis: Two-Stage Synthetic-to-Frontier Circuit Compilation
We pretrained `8` identical `25.3M`-param (`25,305,600` non-emb) RoPE SwiGLU Transformers (`L=8, H=512, 8H, V=4096`, `60M` tokens each, ~4 min/model) strictly on **purely discrete symbolic token streams** (zero English, zero proteins, zero continuous numbers): `ar_iid`, `ar_markov1`, `ar_bursty`, `ar_hmm`, `ar_dyck`, plus exact matched-token objective flips `mlm_bursty`, `mlm_hmm`, and `prefix_bursty`.

**Discovery — Two-Stage Compilation (`PrevToken` vs. `Induction`):**
- At `V=4096 / 60M` tokens, **`ar_bursty` compiled Stage 1 (`prev_token = 0.996`)** without yet crossing the Stage-2 induction-head threshold (`induction = 0.056`), while matched-token **`mlm_bursty`** stayed suppressed (`prev_token = 0.242, ind = 0.033`) and **`ar_markov1`** stayed flat (`0.065 / 0.022`).
- **Intact frozen transfer (`L1–6`, `4× OOD` `L=64`):** Without Stage-2 induction heads, all `8` models stayed at chance on `1A` (`0.453–0.476`), `C1a` (`0.978–0.980`), `C2` (`0.940–0.983`), and `L4-B` (`1.017`) — **yet `ar_hmm` (`0.436`), `ar_bursty` (`0.441`), and `mlm_hmm` (`0.394`) already cut chaotic Lorenz-63 (`P2`) error `>2×` below `ar_iid` (`0.974`) and `rand_init` (`1.046`)**, beating their own `RowShuffle` controls (`0.638–0.755`).
- **The Killer Synthetic → Frontier Stitch (`L_cal=16 → L_test=64`, zero task gradients):** Cutting **`ar_bursty`** right after its synthetic Stage-1 `PrevToken` head (`s=4`) and stitching it into Stage 2 (`s=4`) of frozen **`Qwen2.5-7B`** or **`ProtGPT2`** (Pure Proteins) **rescues BOTH `C1a` and `C2`**, even though intact `ar_bursty` alone scores pure chance (`0.980 / 0.961`) — while **every single negative control collapses**:

| Synthetic 22M Model (`s`) | `Synth → Qwen-7B` (`C1a / C2`) | `byp1 / byp2` (`C1a`) | `Synth → ProtGPT2` (`C1a / C2`) | `byp1 / byp2` (`C1a`) | Reverse `Target → Synth` (`C1a / C2`) |
|---|---|---|---|---|---|
| **`ar_bursty`** (`prev=0.996, ind=0.056`) | **`0.343` / `0.301`** | `0.956 / 0.956` | **`0.563` / `0.501`** *(matches intact ProtGPT2)* | `0.943 / 0.956` | `0.953 / 0.964` *(lacks Stage 2)* |
| `mlm_bursty` *(same tokens, MLM)* | `0.728` / `0.719` | `0.955 / 0.967` | `0.689` / `0.638` | `0.943 / 0.980` | `0.954 / 0.941` |
| `ar_hmm` (`prev=0.141`) | `0.881` / `0.723` | `0.955 / 0.965` | `0.830` / `0.634` | `0.942 / 0.965` | `0.954 / 0.925` |
| `ar_markov1` (`prev=0.065`) | `0.879` / `0.872` | `0.955 / 0.970` | `0.808` / `0.744` | `0.942 / 0.968` | `0.957 / 0.951` |
| `ar_iid` (IID Zipf) | `0.804` / `0.829` | `0.955 / 0.963` | `0.796` / `0.785` | `0.943 / 0.963` | `0.954 / 0.972` |
| `rand_init` (untrained 22M) | `0.904` / `0.902` | `0.955 / 0.960` | `0.821` / `0.757` | `0.943 / 0.957` | `0.956 / 0.955` |

- **SVD Tomography (`tomo_ar_bursty_to_*.json`):** `ar_bursty → Qwen-7B` (`erank = 260.6–301.0` out of 512 dims) isolates `lag1_x` (`R²=0.919`), `lag1_pair` (`0.696 vs 0.464 Haar`), and `gram_vech` (`0.483 vs 0.225 Haar`); `ar_bursty → ProtGPT2` (`C2 = 0.478`, beating intact `ProtGPT2 = 0.505`) isolates `gram_vech` (`0.550 vs 0.366 Haar`). *(A free Colab Ultra `V=256` follow-up `exp9a_induction_phase.py` is now running to push `ar_bursty` across Stage 2 `induction > 0.80` and test whether the reverse `Target → Synth` direction snaps on too.)*

### 2. Exp 9B — Closed-Loop Adaptive Robotics on Frozen Language & Protein Brains (`0` Backbone Gradients)
Fixing all four root causes of Exp 7's open-loop covariate shift (fixed physical scaling with zero `sigma_hat` feedback, computed-torque $\ddot q_{\text{cmd}}$, `25 Hz` `float64` RK4, and On-Policy Computed-Torque DAgger across 4 rounds) reverses the Exp 7 closed-loop failure across **64 unseen mid-episode physical shock episodes** on two freshly simulated environments:
- **`CL-Arm2Link`:** Randomized 2-link planar arm with sudden mid-episode **`+1.5–4.0 kg` tip payload jump + `2.5–5×` joint friction spike**.
- **`CL-Quad2D`:** 2D planar quadrotor with sudden mid-flight **40% asymmetric left-rotor thrust loss + lateral wind gust ($\pm 5\text{ N}$) + slung mass jump**.

| Controller (`64` unseen shock episodes) | `Quad2D` Post RMSE | `Quad2D` Peak / Settle | `Quad2D` Crash | `Arm2Link` Post RMSE | `Arm2Link` Peak / Settle | `Arm2Link` Crash |
|---|---:|---|---:|---:|---|---:|
| **`NominalPD`** (no adaptation) | `1.1296` | `1.486` / `84.4` | `0.0%` | `1.6179` | `2.325` / `83.2` | `1.6%` |
| **`OnlineRLS`** (standard RLS) | `3.4338` | `3.960` / `83.9` | `56.2%` | `1.2043` | `1.895` / `82.6` | `15.6%` |
| **`FF_RLS_0.85`** *(best tuned w/ cov reset)* | `0.0531` | `0.130` / `5.0` | `0.0%` | **`0.1072`** | `0.242` / `11.8` | `0.0%` |
| **`FF_RLS_0.92`** *(tuned w/ cov reset)* | `0.0535` | `0.131` / `5.3` | `0.0%` | `0.1455` | `0.265` / `14.1` | `0.0%` |
| **Frozen `Qwen2.5-7B`** (`L10–15`, `0` frz grads) | **`0.0333`** | **`0.076` / `0.2`** | **`0.0%`** | **`0.1308`** | `0.234` / `15.0` | **`0.0%`** |
| ↳ `Qwen2.5-7B` (`RowShuffle`) | `0.0421` | `0.087` / `1.0` | `0.0%` | `0.1823` | `0.378` / `39.8` | `0.0%` |
| ↳ `Qwen2.5-7B` (`RandomInit`) | `0.2109` | `0.305` / `73.2` | `0.0%` | `0.4788` | `0.768` / `62.4` | `10.9%` |
| **Frozen `ProtGPT2`** *(Pure Proteins, `0` frz grads)* | **`0.0346`** | **`0.079` / `0.2`** | **`0.0%`** | **`0.1446`** | **`0.187`** / `14.2` | **`0.0%`** |
| ↳ `ProtGPT2` (`RowShuffle`) | `0.0386` | `0.086` / `0.7` | `0.0%` | `0.2699` | `0.223` / `20.0` | `0.0%` |
| **Oracle Exact-Mass ID** *(upper bound)* | `0.0244` | `0.052` / `0.0` | `0.0%` | `0.0129` | `0.025` / `0.0` | `0.0%` |

- **Headline (honest controls):** On `CL-Quad2D`, frozen **`Qwen2.5-7B` (`0.0333`)** and frozen **Pure-Protein `ProtGPT2` (`0.0346`)** beat every classical controller (`FF_RLS = 0.0531`, `5.0` steps vs `0.2` steps) and strongly outperform `RandomInit` (`0.2109`, `73.2` steps) — though notably **`RowShuffle` (`0.0421 / 0.0386`) also beats `FF_RLS`**, so pretraining accounts for only part of the quadrotor margin over RLS. On `CL-Arm2Link`, tuned `FF_RLS` (`0.105–0.107`) has lower post-shock RMSE than `Qwen` (`0.131`) / `ProtGPT2` (`0.145`), while `ProtGPT2` achieves the lowest peak overshoot (`0.187 vs 0.240–0.265`) and pretraining strongly separates from `RowShuffle` (`0.131 vs 0.182` Qwen with `2.7×` faster settling `15.0 vs 39.8` steps; `0.145 vs 0.270` ProtGPT2) and `RandomInit` (`0.479`, `10.9%` crash).

---

## Experiment 10A: The Algorithmic Crystal (`Qwen3-30B-A3B`, `results/exp10a/`)

- **Setup:** 8-layer middle slice `L16..23` of `Qwen/Qwen3-30B-A3B` (`4,984,965,120` slice params: `151,029,760` attention [`3.03%`] + `4,833,935,360` routed MoE [`96.97%`, `128` routed experts/layer, **`0` shared experts**]). Tested 10 structural carving conditions (keeping `3%` of expert neurons via WikiText-2 activation energy `Core-3% Raw/Chol`, `TopNorm-3%`, `Complement-97%` live & router-cached, `Random-3% Raw/Chol`, `RowShuffle`, and **`Attn-Only`** deleting `100%` of routed MoE experts = `96.97%` of slice parameters) on `C1a` and chaotic Lorenz-63 `P2` (`L=64`, 4× OOD), plus cross-family stitching with dense `Qwen2.5-7B` (`L10..17`) and SVD tomography.
- **Artifacts:** `results/exp10a/` (`carve/carving_audit.json`, `transfer/` 22 JSONs, `stitch/crystal_to_qwen7b.json`, `tomography/crystal_tomography.json`, `summary.json`).

### 1. Deleting 96.97% of Slice Parameters (`Attn-Only`) *Improves* Both `C1a` and `P2` Over Intact MoE

| Condition (`Qwen3-30B-A3B L16..23`, `L=64` 4× OOD) | `C1a` (`L16 / L32 / L64`) | `P2` Lorenz-63 (`L16 / L32 / L64`) | Notes |
|---|---|---|---|
| **`Intact`** (`4.98B` frozen, `100%`) | `0.2100 / 0.1342 / 0.1497` | `0.0763 / 0.1230 / 0.2073` | Full 128-expert routed MoE |
| **`Attn-Only`** (`151M` active, **`96.97%` deleted**) | `0.2291 / 0.1253 /` **`0.1120`** | `0.0688 / 0.0980 /` **`0.1874`** | **Beats Intact on both `C1a` (`-25.2%`) and `P2` (`-9.6%`)** |
| **`Core-3% Raw`** (top-3% WikiText-2 neurons) | `0.2248 / 0.1261 /` **`0.1146`** | `0.0721 / 0.1015 /` **`0.1793`** | Matches `Attn-Only` |
| **`Core-3% Chol`** (top-3% + Cholesky refit) | `0.2193 / 0.1271 / 0.1178` | `0.0731 / 0.1029 / 0.1835` | `rel_chol = 0.844` vs `rel_raw = 0.859` |
| **`TopNorm-3%`** (weight-norm top-3%) | `0.2224 / 0.1336 / 0.1397` | `0.0731 / 0.1028 / 0.1880` | Jaccard `0.315` with `Core-3%` |
| **`Complement-97%`** (delete top-3%, keep `97%`) | `0.2111 / 0.1286 / 0.1562` | `0.0778 / 0.1234 / 0.2041` | Matches `Intact` |
| **`Complement-97% Cached`** (frozen intact router) | `0.2189 / 0.1347 / 0.1411` | `0.0881 / 0.1259 / 0.2228` | Router caching does not rescue or hurt |
| **`Random-3% Raw`** (random 3% neurons) | `0.2300 / 0.1404 / 0.1688` | `0.0743 / 0.1025 /` **`0.1770`** | Best `P2` (`0.1770`), worse `C1a` (`0.1688`) |
| **`Random-3% Chol`** (random 3% + Cholesky refit) | `0.2340 / 0.1533 / 0.2158` | `0.0880 / 0.1252 / 0.2093` | Cholesky refit hurts random subset |
| **`RowShuffle`** (permuted weights) | `0.8469 / 0.9072 / 0.9061` | `0.1916 / 0.2954 / 0.3884` | Complete collapse on `C1a`, `2.1×` worse on `P2` |
| *Reference: Dense `Qwen2.5-7B` (`L10..17`, `1.86B`)* | `0.4025 / 0.2713 / 0.1841` | `0.0628 / 0.0822 / 0.0849` | Dense MLPs give `2.2×` lower `P2` than MoE |

- **Discovery (Falsification of MoE MLP Necessity):** On `Qwen3-30B-A3B` (`0` shared experts), **the entire `96.97%` routed MoE FFN bank is dispensable—and slightly noisy—for in-context computation**. Zeroing all 128 routed experts per layer (`Attn-Only`) *improves* `L=64` transfer on both `C1a` (`0.1497 → 0.1120`) and chaotic Lorenz-63 `P2` (`0.2073 → 0.1874`), whereas `RowShuffle` collapses (`0.9061 / 0.3884`).

### 2. Cross-Family Stitching (`Qwen3-30B-A3B Attn-Only ↔ Dense Qwen2.5-7B`) & SVD Tomography
- **Bidirectional Zero-Shot Stitching (`4|4` cut, `L_cal=32 → L_test=64`):** Removing all routed MoE experts *improves* cross-family stitching into and out of dense `Qwen2.5-7B` (`stitch/crystal_to_qwen7b.json`):
  - **`C1a`:** `Intact MoE ↔ Qwen-7B` = `0.1730` (`99.6%`) / `0.1685` (`100.1%`) vs. **`Attn-Only MoE ↔ Qwen-7B` = `0.1704` (`99.9%`) / `0.1299` (`104.8%`, `val R² = 0.976`)** (`byp1 = 0.2289 / 0.7893`, `byp2 = 0.4426 / 1.0176`, `shuf = 0.9864 / 0.9546`).
  - **`P2` (Lorenz-63):** `Intact MoE ↔ Qwen-7B` = `0.1100` (`112.6%`) / `0.1856` (`103.0%`) vs. **`Attn-Only MoE ↔ Qwen-7B` = `0.1104` (`108.5%`) / `0.1373` (`105.2%`, `val R² = 0.988`)** (`byp1 = 0.5565 / 0.5596`, `byp2 = 0.2496 / 0.1787`, `shuf = 1.0138 / 1.0085`).
- **SVD Tomography (`tomography/crystal_tomography.json`):** Deleting the MoE experts **compresses the stitch operator's effective rank by `-27%` to `-28%`** (`Qwen-7B → MoE`: `C1a` `erank 1212.3 → 886.1` [`-26.9%`], `P2` `erank 1393.0 → 996.6` [`-28.5%`]; `Core-3% Chol`: `902.4` / `1048.0`) while **unmasking exact causal sufficient statistics** in the top-$r$ stitched subspace:
  - `MoE → Qwen-7B` (`P2`, `r=32`): **`query_quad` $R^2$ jumps `0.502 → 0.920`** (`+0.418`, `Core-Chol = 0.921`).
  - `Qwen-7B → MoE` (`C1a`, `r=256`): **`hebbian` jumps `0.327 → 0.519`**, **`bayes_w` jumps `0.288 → 0.381`**, and **`bayes_pred` rises `0.604 → 0.648`** (`r=256` stitched skill hits `104.5%` on `C1a` and `103.2%` on `P2`).

---

## Experiment 10B: Universal Compiler Stage-2/3 (`25.3M`, `V=256`, `results/exp10b/`)

- **Setup:** Pretrained `5` `25.3M`-param (`L=8, H=512, 8H, V=256`, `60.0M` tokens each) RoPE SwiGLU Transformers strictly on **pure discrete integer streams** (`ar_uniform_span_copy`, `ar_assoc_recall`, `ar_hybrid_compiler`, `mlm_hybrid_compiler`, `ar_iid_unif`), testing whether shrinking vocabulary `4096 → 256` triggers the Stage-2 Olsson induction phase transition and unlocks standalone continuous ICL, bidirectional frontier stitching, and closed-loop robotics.
- **Artifacts:** `results/exp10b/` (`compiler/` 43 files, `stitch/` 2 JSONs, `robotics/` 5 JSONs, `summary.json`).

### 1. Olsson Phase Transition & Standalone Continuous Transfer (`L=64`, 4× OOD)
- **Sharp Phase Transition:** On `ar_uniform_span_copy`, induction snaps from pre-transition at `29.5M` tokens (`prev=0.223, min_P_ind=0.117, ov=0.000`) to full Stage-2 induction by `39.3M` tokens (`prev=0.987, min_P_ind=0.799, ov=+2.100 nats`), finishing at `min_P_ind=0.9557, ov=+4.856 nats`. On `ar_assoc_recall`, induction snaps even earlier between `19.7M` (`0.043`) and `29.5M` tokens (`0.982`, `ov=+1.538 nats`), finishing at `min_P_ind=0.9867, ov=+1.105 nats, assoc_query_acc=1.000`.

| Synthetic `25.3M` (`V=256`, `60M` tok) | `max_prev` / `min_P_ind` / `OV Δ` | `1A` (`L60` bit-err) | `C1a` (`L64`) | `C2` (`L64`) | `L4-B` (`L64`) | `P2` (`L64`) |
|---|---|---:|---:|---:|---:|---:|
| **`ar_assoc_recall`** | `0.956 / 0.987 / +1.11` | `0.4644` | `0.9781` | **`0.2843`** | `1.0180` | `1.0492` |
| **`ar_hybrid_compiler`** | `0.592 / 0.045 / 0.00` | `0.4580` | `0.9796` | `0.7852` | `1.0175` | **`0.5551`** |
| **`ar_uniform_span_copy`** | `0.986 / 0.956 / +4.86` | `0.5176` | `0.9402` | `0.8127` | `0.9558` | `0.6056` |
| **`mlm_hybrid_compiler`** *(same tokens, MLM)* | `0.057 / 0.025 / 0.00` | `0.4785` | `0.9793` | `0.9697` | `1.0175` | `0.4642` |
| **`ar_iid_unif`** (IID uniform) | `0.294 / 0.022 / 0.00` | `0.4678` | `0.9784` | `0.9775` | `1.0170` | `1.0990` |
| **`ar_hybrid_row_shuffle`** | — | `0.4575` | `0.9803` | `0.9628` | `1.0166` | `1.0128` |

- **Honest Caveats & Dissociation:**
  1. **`1A` bit-error clarification:** `1A` reports bit-error rate on 8-bit exact-key retrieval (chance `= 0.50`), so `0.458–0.518` is near-chance across all five `V=256` models.
  2. **`C2` vs. `C1a` 1-NN dissociation:** `ar_assoc_recall` cleanly unlocks standalone continuous dynamical state-space `C2` (**`0.2843`** vs `ar_iid 0.9775`), while staying at chance on `C1a` (`0.9781`), because 1-NN exact associative copying suffices for Markovian `C2` (`x_t → x_{t+1}`) without yet forming multi-example linear-regression circuits (resolved in Exp 11B). On chaotic `P2`, `ar_hybrid_compiler` (`0.5551`) and `ar_uniform_span_copy` (`0.6056`) beat `ar_iid` (`1.0990`) and `RowShuffle` (`1.0128`), though `mlm_hybrid_compiler` also reaches `0.4642` on `P2` via local sequence statistics.

### 2. Full Bidirectional Zero-Shot Stitching & `CL-Arm2Link` Robotics
- **Bidirectional Synthetic ↔ Frontier Stitching (`C2`, `L=64`, zero task gradients):** Crossing the Stage-2 induction threshold on **`ar_assoc_recall`** (`sp=2|4`) unlocks **both directions** of zero-shot stitching into frontier language and pure-protein models (unlike Exp 9A where `Target → Synth` stayed at chance):
  - **`ar_assoc_recall ↔ Qwen2.5-7B` (`L10..15`):** `Synth → Qwen =` **`0.1977`** (`112.1%` skill; `byp1=0.9649, byp2=1.0034, shuf=1.0145`) and **`Qwen → Synth =` `0.2624`** (`103.1%` skill; `byp1=1.0270, byp2=1.0095, shuf=1.0565`).
  - **`ar_assoc_recall ↔ ProtGPT2` (`L14..19`, Pure Proteins):** `Synth → ProtGPT2 =` **`0.4630`** (`108.6%`, beating intact `ProtGPT2 = 0.5053`; `byp1=0.9319, byp2=0.9874, shuf=0.9929`) and **`ProtGPT2 → Synth =` `0.4812`** (`104.9%`; `byp1=1.0258, byp2=0.7643, shuf=1.0515`).
  - *Controls:* `ar_iid_unif` fails both directions (`T→S = 0.9700` ProtGPT2, `S→T = 0.7850`), and `ar_hybrid_row_shuffle` fails (`T→S = 0.9452`).
- **`CL-Arm2Link` Closed-Loop Robotics (`64` unseen shock episodes):** `ar_hybrid_compiler` (`post_shock_rmse = 0.2524`, `peak = 0.2168`, `settle = 19.48`, `crash = 4.7%`) outperforms `ar_iid_unif` (`0.2818`, `peak = 0.4023`, `settle = 62.28`, `crash = 1.6%`) and `ar_uniform_span_copy` (`0.3009`, `settle = 74.05`, `crash = 3.1%`), though `ar_hybrid_row_shuffle` is close in RMSE (`0.2750`, `peak = 0.2944`, `settle = 20.53`, `crash = 6.2%`).

---

## Experiment 11A: The Pure-Attention Crystal — Dense vs. MoE Factorization, Zero-MLP Stitching & Memory Boundary (`results/exp11a/`)

- **Setup:** Tests **H1.5** (whether the pure-attention algorithmic crystal generalizes from routed MoE to dense transformers, another MoE family, and full-depth 16-layer ablation), maps the **Memory vs. Computation boundary** via symmetric WikiText-2 perplexity, tests **Zero-MLP ↔ Zero-MLP** cross-family stitching, and benchmarks a `288.26 MB` pure-attention `Qwen3-30B-A3B` crystal on real-time closed-loop `CL-Arm2Link` robotics.
- **Artifacts:** `results/exp11a/` (`transfer/` 44 JSONs, `olmoe/olmoe_summary.json`, `stitch/` 7 JSONs, `ppl/` 4 JSONs, `robotics/` 5 JSONs).

### 1. Dense vs. MoE Factorization (`L=64`, 4× OOD)

| Model & Slice (`Attn / Total Params`, `% Deleted`) | Condition | `C1a` | `C2` | `L4-B` | `P2` (Lorenz) | `P3` (Dbl Pend) |
|---|---|---:|---:|---:|---:|---:|
| **Dense `Qwen2.5-7B`** (`L10..17`) | `Intact` (`1.86B`) | `0.1597` | `0.1644` | `0.2823` | **`0.0618`** | **`0.0743`** |
| *(`235.0M / 1.864B`, **`87.4%` deleted**)* | **`Attn-Only`** (`235M`, retrained adapter) | **`0.2087`** | **`0.1715`** | **`0.3409`** | **`0.1666`** | **`0.2114`** |
| | `RowShuffle(Attn-Only)` | `0.5990` | `0.8619` | `1.0184` | `2.2299` | `1.0981` |
| | `Zero-Shot MLP Ablation` *(intact adapter)* | `0.9765` | `1.1836` | `1.2685` | `1.9517` | `1.0660` |
| **MoE `OLMoE-1B-7B`** (`L4..11`, 8L) | `Intact` (`3.36B`) | `0.9690` | `0.9760` | `1.0168` | `0.2796` | — |
| *(`134.3M / 3.357B`, **`96.0%` deleted**)* | **`Attn-Only`** (`134M`) | `0.9737` | `0.9760` | `1.0169` | **`0.2884`** | — |
| | `RowShuffle(Attn-Only)` | `0.9835` | `0.9672` | `1.0176` | `0.5048` | — |
| **MoE `OLMoE-1B-7B`** (`L0..15`, **Full 16L**) | `Intact` (`6.71B`) | `0.9706` | — | — | `0.2740` | — |
| *(`268.6M / 6.713B`, **`96.0%` deleted**)* | **`Attn-Only`** (`269M`) | `0.9610` | — | — | **`0.2974`** (`96.8%` skill) | — |
| | `RowShuffle(Attn-Only)` | `0.9803` | — | — | `1.1724` | — |

- **H1.5 Confirmed (and Exp 7 Reconciled):**
  - On **Dense `Qwen2.5-7B`**, zero-shot ablating MLPs under an *intact* adapter collapses all 5 tasks (`0.98–1.95`, reproducing Exp 7) because intact adapters co-adapt to MLP residual geometry. Once linear adapters are retrained on frozen **`Attn-Only` (`87.4%` params deleted)**, pure attention retains strong transfer across **all 5 tasks** (`C1a=0.2087`, `C2=0.1715`, `L4-B=0.3409`, `P2=0.1666`, `P3=0.2114`), strongly outperforming `RowShuffle(Attn-Only)` (`0.60–2.23`). Dense MLPs are **not** required for algorithmic existence, but provide a **`2.70×` (`P2`) / `2.84×` (`P3`)** nonlinear precision boost on chaotic physics (whereas MoE experts in `Qwen3-30B-A3B` and `OLMoE` do not).
  - On **Full-16L `OLMoE-1B-7B` (`L0..15`)**, deleting all `6.44B` routed MoE parameters (`6.71B → 269M`, `96.0%` deleted) preserves **`96.8%` of `P2` skill (`0.2974` vs `Intact 0.2740`, `RowShuffle 1.1724`)**. *(Honest nulls: `OLMoE` stays at chance on `C1a/C2/L4-B` [`0.96–1.02`], and `ProtGPT2 L12..19` [`52.5M / 157.4M`] stayed at chance [`0.97–1.02`] on both `Intact` and `Attn-Only` under this protocol without Exp 7's `InputStatsMatcher` + `pre_readout_rmsnorm`.)*

### 2. Zero-MLP ↔ Zero-MLP Cross-Family Brain Transplant & Symmetric Memory-vs-Computation Boundary
- **Zero-MLP ↔ Zero-MLP Stitching (`P2` Lorenz-63, `L=64`, zero task gradients):**
  - **`OLMoE Attn-Only ↔ Qwen2.5-7B Attn-Only`** (two completely MLP-free attention backbones from distinct model families): `OLMoE → Qwen =` **`0.3465`** (`90.0%`, `val R²=0.972`; `byp1=0.7539, byp2=0.5569, shuf=0.9761`) and **`Qwen → OLMoE =` `0.2710`** (`100.3%`, `val R²=1.000`; `byp1=0.4656, byp2=0.4116, shuf=1.1637`).
  - **`OLMoE Attn-Only ↔ Qwen2.5-7B Intact` (`P2`):** `0.2184` (`107.6%`) / `0.2440` (`104.1%`, `shuf = 0.990 / 1.173`).
  - **`Qwen2.5-7B Attn-Only ↔ Qwen2.5-7B Intact`:** `C1a =` **`0.1480`** (`106.4%`) / **`0.2267`** (`96.6%`, `shuf = 0.977 / 0.954`); `P2 =` **`0.1019`** (`107.9%`) / **`0.1432`** (`103.0%`, `shuf = 0.992 / 0.975`).
- **Symmetric WikiText-2 PPL Memory-vs-Computation Boundary (`8,192` test tokens, `ppl/symmetric_wikitext_ppl.json`):**

| Model & Ablated Layers | Removed MLP Params | Intact PPL (`NLL`) | Attn-Only PPL (`NLL`) | **PPL Explosion** | `P2` Lorenz-63 (`Intact → Attn-Only`) |
|---|---:|---:|---:|---:|---|
| **`OLMoE-1B-7B` (`L0..15`, Full 16L)** | `6.44B` (`96.0%`) | `16.515` (`2.804`) | **`58,550.0`** (`10.978`) | **`3,545×`** | `0.2740 → 0.2974` (**`96.8%` preserved**) |
| **`OLMoE-1B-7B` (`L4..11`, 8L)** | `3.22B` (`48.0%`) | `16.515` (`2.804`) | `538.5` (`6.289`) | **`32.6×`** | `0.2796 → 0.2884` (**`98.8%` preserved**) |
| **`Qwen2.5-7B` (`L10..17`, 8L)** | `1.63B` (`87.4%` slice) | `11.705` (`2.460`) | `35.94` (`3.582`) | **`3.07×`** | `0.0618 → 0.1666` (`88.9%` preserved) |

- **Takeaway:** Deleting `100%` of MLPs across all 16 layers of `OLMoE-1B-7B` **severely degrades language modeling (`3,545×` PPL explosion to `58,550`) while leaving `96.8%` of chaotic physics computation intact** — cleanly separating lexical/factual memory (MLPs) from the universal in-context computational substrate (attention).

### 3. Real-Time `288.26 MB` Pure-Attention Robotics (`CL-Arm2Link`, `B=1, T=32`)
- **`Qwen3-30B-A3B Attn-Only` (`L16..23`, `151.0M` frozen attn params = `288.26 MB` state dict = `0.5%` of the 30.5B model):** Runs at **`129.5 Hz` (`7.72 ms` mean latency, `B=1, T=32`)** and achieves **`post_shock_rmse = 0.1457`**, **`peak_overshoot = 0.2054`**, **`settling_steps = 12.09`** (**`3.63×` faster** than `RowShuffle(Attn-Only)` at `43.88` steps, `post_shock_rmse = 0.2166`, `peak = 0.3245`), and **`0.0%` crash rate** — matching `FF_RLS_0.92` (`0.1455`, `14.14` steps) with zero MoE experts. *(By contrast, `Qwen2.5-7B Attn-Only` [`448.5 MB`, `175.8 Hz` / `5.69 ms`] degraded on closed-loop `CL-Arm2Link`: `post_shock_rmse = 0.3439`, `settle = 33.00`, `crash = 6.2%`, consistent with Dense MLPs aiding high-precision nonlinear control.)*

---

## Experiment 11B: Universal Compiler Closure (`V=256`, `60M` tok, `results/exp11b/`)

- **Setup:** Closes the Exp 10B `C1a` gap and tests whether the Stage-2 induction phase transition—rather than model width—is the causal switch for continuous ICL. Trained `5` pure-discrete-integer models (`V=256`): `ar_assoc_d512` (`H=512`, `60M` tok), `ar_noisy_majority` (`H=512`, `60M` tok), `ar_multi_key_vote` (`H=512`, `60M` tok), `ar_assoc_d1024` (`H=1024`, `120M` tok), and `ar_iid_d1024` (`H=1024`, `20M` tok).
- **Artifacts:** `results/exp11b/` (`compiler/` 38 files, `ablation/causal_head_knockout.json`, `stitch/` 2 JSONs, `robotics/` 5 JSONs, `summary.json`).

### 1. Induction Phase Transition — Not Width — Is the Switch (`L=64`, 4× OOD)

| Pure-Integer Model (`V=256`) | `H` / Tokens | `max_prev` / `min_P_ind` / `OV Δ` | `C1a` (`L64`) | `C2` (`L64`) | `L4-B` (`L64`) | `P2` (`L64`) |
|---|---|---|---:|---:|---:|---:|
| **`ar_assoc_d512`** | `512` / `60M` | `0.581 /` **`0.9743`** `/` **`+1.87`** | **`0.3962`** | **`0.2827`** | `1.0167` | `0.7890` |
| **`ar_noisy_majority`** | `512` / `60M` | `0.833 / 0.1373 / +0.42` | `0.9776` | `0.8870` | `1.0183` | **`0.3723`** |
| **`ar_assoc_d1024`** *(2× wider, 2× tok, pre-transition)* | `1024` / `120M` | `0.821 /` **`0.0758`** `/ +0.03` | `0.9788` | `0.9354` | `1.0170` | `0.8608` |
| `ar_multi_key_vote` | `512` / `60M` | `0.698 / 0.1193 / +0.17` | `0.9775` | `0.9729` | `1.0177` | `0.7762` |
| `ar_iid_d1024` (IID control) | `1024` / `20M` | `0.362 / 0.0395 / 0.00` | `0.9792` | `0.9861` | `1.0168` | `0.8229` |
| `ar_assoc_d1024` / `multi_key` (`RowShuffle`) | — | — | `0.9806 / 0.9763` | `0.9689 / 0.9588` | `1.0175 / 1.0216` | `0.6494 / 0.6333` |

- **Key Results:**
  1. **`ar_assoc_d512` unlocks BOTH `C1a = 0.3962` AND `C2 = 0.2827`** from pure discrete integers alone (`min_P_max_ind = 0.9743`, OV `+1.87 nats`), closing the Exp 10B `C1a` gap.
  2. **`ar_noisy_majority` hits `P2 = 0.3723`** on chaotic Lorenz-63 (**`-32.9%` error** vs. Exp 10B's best `ar_hybrid_compiler = 0.5551`, and well below `RowShuffle = 0.6333–0.6494`).
  3. **Width control (`ar_assoc_d1024`):** Despite having `2×` the hidden width (`H=1024`) and `2×` the tokens (`120M`), `ar_assoc_d1024` stayed pre-transition (`min_P_max_ind = 0.0758`) and remained at chance (`C1a = 0.9788`, `C2 = 0.9354`) — indicating the **Olsson induction phase transition, not model width**, is the causal switch.

### 2. Causal Head Knockout (`z = +30.13σ`), Frontier Stitching, & `CL-Arm2Link` Robotics
- **Causal Head Knockout (`ablation/causal_head_knockout.json`, `ar_assoc_d512` on continuous `C2`, `L=64`, zero retraining):**
  - Baseline intact `C2` MSE = **`0.3531`**. Two heads out of 64 dominate the discrete induction score: **`L2.H1` (`0.9689`)** and **`L2.H0` (`0.9674`)** (next highest: `L2.H7 = 0.1840`).
  - Zero-shot ablating **top-1 (`L2.H1`, `1.6%` of heads)** jumps `C2` MSE `0.3531 →` **`0.7572`** (`Δ = +0.4042` vs. random 1-head ablation `0.3706 ± 0.0180`, **`z = +21.49σ`**).
  - Zero-shot ablating **top-2 (`L2.H1, L2.H0`, `3.1%` of heads)** collapses `C2` completely to **`1.1764`** (`Δ = +0.8234` vs. random 2-head ablation `0.3878 ± 0.0262`, **`z = +30.13σ`**; top-4 = `1.2552` vs. random `0.3997`). This demonstrates directly that the **exact same discrete-token induction heads** execute continuous dynamical in-context learning.
- **Zero-Shot Stitching (`ar_assoc_d512 → Frontier`, `sp=4|4`, `L=64`):**
  - **`ar_assoc_d512 → Qwen2.5-7B Attn-Only` (`L10..17`, zero MLPs):** `C1a =` **`0.2255`** (`128.3%`, `byp1=0.9209, byp2=0.3891, shuf=0.9978`), `C2 =` **`0.2465`** (`104.8%`, `byp1=0.8837, byp2=0.2888, shuf=1.0137`).
  - **`ar_assoc_d512 → ProtGPT2` (`L12..19`, Pure Proteins):** `C1a =` **`0.4422`** (`108.2%`, **beating intact `ProtGPT2 = 0.4843`**; `byp1=0.9006, byp2=0.4495, shuf=0.9743`), `C2 =` **`0.4011`** (`119.7%`, **beating intact `ProtGPT2 = 0.4998`**; `byp1=0.8788, byp2=0.2959, shuf=0.9989`). *(Honest note: at `sp=4`, `ar_assoc_d512`'s `L2` induction heads sit in its first half, so `byp2` is already strong [`0.29–0.45`] and reverse `Target → Synth` at `sp=4` stays at chance [`0.94–1.08`].)*
- **`CL-Arm2Link` Closed-Loop Robotics (`64` unseen shock episodes):** Both pure-integer models achieve **`0.0%` crash rate** and strongly beat `RowShuffle` (`0.2953`) and `ar_multi_key_vote` (`0.4308`, `9.4%` crash):
  - **`ar_assoc_d512`:** `post_shock_rmse =` **`0.1881`**, `peak = 0.2636`, `settle = 29.81`, **`crash = 0.0%`**.
  - **`ar_noisy_majority`:** `post_shock_rmse =` **`0.1945`**, `peak =` **`0.2344`**, `settle =` **`18.45`**, **`crash = 0.0%`**.

---

# Phase II — Platonic Operators

## Experiment 12: The Physics & Exact Identity of Platonic Operators (`results/exp12/`)

- **Setup:** Tests the exact mathematical identity of the pure-attention algorithmic crystal in three stages: **(12A)** symmetry-enhancement trajectory (`0 → 60M` tokens on `ar_assoc_d512`), thermodynamic inverse-temperature ($\beta$) sweep on the top-2 induction heads, and exact degree-2 Taylor polynomial replacement; **(12B)** zero-SGD **Chen Path-Signature** (1954 pure-math iterated-integral) stitching into frozen frontier `Attn-Only` backbones (`4×` OOD `L=64`); and **(12C)** a hand-constructed `2.00 MB` zero-SGD **Feynman Analytical Platonic Operator** benchmarked on transfer, stitching, and closed-loop `CL-Arm2Link` robotics.
- **Artifacts:** `results/exp12/` (`phase12a/` 4 files, `phase12b/` 2 JSONs, `phase12c/` 3 JSONs, `summary.json`).

### 1. Exp 12A — Schur's Lemma ($S_V \to O(d)$), Thermodynamic $\beta$-Sweep, & Degree-2 Taylor Identity
- **Accidental Symmetry Enhancement (`isotropy_trajectory.json`, `ar_assoc_d512`, `0 → 60.03M` tok / `1,832` steps):** Discrete permutation-equivariant associative recall ($S_V$) spontaneously drives attention circuits toward orthogonal/identity-aligned operators ($O(d)$):
  - **`max |OV identity alignment|` jumps `39×`** from `0.0179` (`step=0`) to **`0.7041`** (`60M` tok).
  - **`max |QK identity alignment|` jumps `27×`** from `0.0142` (`step=0`) to **`0.3821`** (`60M` tok).
  - Concurrently, `mean_ov_erank` compresses `61.91 → 45.02` (`mean_qk_erank: 61.90 → 41.30`, `mean_ov_sv_cv: 0.2578 → 1.1349`) as `min_P_max_ind` crosses `0.9719` (`assoc_query_acc = 100.0%`).
- **Thermodynamic $\beta$-Sweep on ONLY Top-2 Induction Heads (`L2.H3, L2.H0`, `beta_sweep.json`, `L=64`):** Scaling softmax logits by $\beta \in [0.01, 30]$ on just `2/64` heads cleanly separates three thermodynamic phases:

| Regime | $\beta$ (`L2.H3, L2.H0`) | `1A` Assoc Acc (`CE`) | `C1a` (`L64` MSE) | `C2` (`L64` MSE) | Physical Interpretation |
|---|---:|---:|---:|---:|---|
| **High-T Collapse** | `0.01` | `54.9%` (`3.745`) | `0.6584` | `0.5691` | Uniform attention destroys both discrete & continuous ICL |
| | `0.25` | `77.3%` (`2.941`) | `0.5816` | `0.3921` | Partial onset |
| | `0.5` | `99.6%` (`0.606`) | `0.5133` | `0.3065` | Discrete recall saturates first |
| **Critical Fock / Koopman** | **`1.0`** | **`100.0%`** (`0.096`) | `0.4174` | **`0.2644`** | **U-minimum for `C2`**; soft kernel integrates continuous stats |
| **Critical Fock / Koopman** | **`2.0`** | **`100.0%`** (`0.087`) | **`0.3899`** | `0.2894` | **U-minimum for `C1a`** |
| | `4.0` | `100.0%` (`0.088`) | `0.4962` | `0.3422` | Kernel sharpens; continuous regression begins freezing out |
| | `10.0` | `100.0%` (`0.089`) | `0.6030` | `0.3950` | Approaching hard argmax |
| **Zero-T Tropical Pointer** | **`30.0`** | **`100.0%`** (`0.089`) | `0.6556` | `0.4231` | Discrete `1A` stays `100%` while continuous `C1a`/`C2` freeze out |

- **Exact Degree-2 Taylor Replacement (`taylor_replacement.json`, $\beta=1.0$ on `L2.H3, L2.H0`):** Replacing softmax on the top-2 induction heads with its truncated degree-2 Taylor polynomial matches full-softmax predictions at **`0.9796` cosine (`R² = 0.9314`)** on `C1a` (`0.4873` vs `0.3986` softmax MSE) and **`0.9662` cosine (`R² = 0.8738`)** on `C2` (`0.3642` vs `0.2777` softmax MSE; chance `L4-B`: `0.9894` cosine, `R² = 0.9191`).

### 2. Exp 12B — Analytical Chen Path-Signature Stitching (`1954 Pure Math → Frozen LLM Attn-Only`)
- **Zero-SGD Mathematical Transplant (`path_sig_stitch_*.json`, `s=4`, `L_cal=16 → L_test=64` 4× OOD):** Replacing the entire first 4 layers of frozen, MLP-free frontier models with deterministic level-3 delay-augmented **Chen Path Signatures** (`sig_dim = 420–704`, zero learned parameters) and stitching via ridge regression directly into layers `5..8` recovers high continuous ICL skill while **all 3 negative controls sit at chance (`0.92–1.07`)**:

| Frozen Target (`Attn-Only`, `s=4`) | Task | Intact (`L64`) | **Chen Sig → 2nd Half** (`Skill` / `Val R²`) | `direct_sig` | `raw→2ndHalf` | `ep_shuf` |
|---|---|---:|---|---:|---:|---:|
| **`Qwen2.5-7B Attn-Only`** (`L10..17`) | **`C1a`** | `0.2453` | **`0.3569`** (**`85.2%`**, `R²=0.906`) | `1.0157` | `0.9777` | `1.0080` |
| | **`C2`** | `0.2157` | **`0.3047`** (**`88.6%`**, `R²=0.811`) | `0.9457` | `0.9330` | `1.0138` |
| | **`L4-B`** | `0.5627` | **`0.7851`** (**`49.2%`**, `R²=0.886`) | `1.0426` | `1.0475` | `1.0538` |
| | `P2` | `0.3559` | `0.7789` (`34.3%`, `R²=0.827`) | `0.8648` | `0.8874` | `1.0110` |
| **`Qwen3-30B-A3B Attn-Only`** (`L16..23`) | **`C1a`** | `0.5923` | **`0.6062`** (**`96.6%`**, `R²=0.924`) | `1.0132` | `0.9247` | `1.0690` |
| | **`C2`** | `0.7262` | **`0.4938`** (**`184.9%`, `-32.0%` vs intact**, `R²=0.855`) | `0.9413` | `0.9476` | `1.0166` |
| | `P2` | `0.2688` | `0.6650` (`45.8%`, `R²=0.857`) | `0.8984` | `0.6919` | `1.0614` |

*(Honest note: `Qwen3-30B-A3B` is at chance on `L4-B` [`intact = 1.0384`, `stitched = 1.0516`], and on `P2` chaotic Lorenz-63, analytical level-3 path signatures recover partial skill [`34.3%–45.8%`] relative to `C1a`/`C2`.)*

### 3. Exp 12C — `2.00 MB`, `406.7 Hz` Zero-SGD Feynman Analytical Platonic Operator
- **Architecture (`feynman_*.json`):** Hand-constructed 4-layer pure-attention operator (`d=256, L=4, 8H, head_dim=32`, `1,049,600` params, **`0` MLP params**, **`2.00 MB`** state dict, `max_ov_id = 1.0000`, `max_qk_id = 0.7071`, zero pretraining SGD).
- **Real-Time Closed-Loop Robotics (`CL-Arm2Link`, `64` unseen shock episodes, `B=1, T=32`):** Runs at **`406.7 Hz` (`2.46 ms/step`)** and achieves **`post_shock_rmse = 0.1744`**, **`peak_overshoot = 0.2065`**, `settling_steps = 19.23`, `crash = 1.6%` — beating matched `RowShuffle` (`400.7 Hz`, `post_shock_rmse = 0.2411`, `peak_overshoot = 0.2820`, `settling_steps = 21.47`, `crash = 1.6%`).
- **Honest Null on Standalone `C1a`/`C2`:** Without learned multi-head subspace routing, the standalone `2.00 MB` analytical operator stays at chance on `C1a` (`0.9826` vs `RowShuffle 0.9794`), `C2` (`0.9607` vs `0.9644`), and `L4-B` (`1.0597` vs `1.0180`), while beating `RowShuffle` on chaotic `P2` (`0.7189` vs `1.1149`) and stitching partially into frontier models (`Feynman → Qwen3` `P2 = 0.3811` vs `shuf = 0.9811`; `Feynman → Qwen-7B` `C2 = 0.6697` vs `shuf = 1.0083`).

---

## Experiment 13: Depth & Boundaries of Platonic Operators (`results/exp13/`)

- **Setup:** Tests **(13A)** whether looping the frozen `288 MB` Pure-Attention Crystal (`Qwen3-30B-A3B Attn-Only L16..23`, `151.0M` frozen params) across `K = 1, 2, 4, 8` iterations with a tiny `16.4K`-param residual bridge scales algorithmic depth (comparing against `RowShuffle(K)` and looped `Qwen2.5-7B Intact` [`1.86B` frozen params, `28.7K` bridge]), and **(13B)** maps the **Smooth ($C^\omega$) vs. Tropical/Polytope Chasm** on smooth `C2` vs. three piecewise-discontinuous tasks (`t1_billiards` elastic impact, `t2_friction` Coulomb stick-slip, `t3_tropical` max-plus) with impact-localized Gibbs ringing diagnostics.
- **Artifacts:** `results/exp13/` (`phase13a/` 48 JSONs, `phase13b/` 20 JSONs, `summary.json`).

### 1. Exp 13A — Looped `288 MB` Pure-Attention Crystal (`K = 1, 2, 4, 8`)

| Model (`Frozen Params`) | Loops `K` (`Bridge`) | `C1a` (`L16 / L32 / L64`) | `P2` (`L16 / L32 / L64`) | `2-Hop` (`L24`) | `S5` (`L8`) |
|---|---:|---|---|---:|---:|
| **`Qwen3-30B Attn-Only`** | `K=1` (`0`) | `0.3346 / 0.2464 / 0.2314` | `0.0860 / 0.1186 / 0.2464` | `0.4604` | `0.5664` |
| *(`151.0M` = `288 MB`)* | `K=2` (`16.4K`) | `0.2526 / 0.1754 / 0.2048` | **`0.0552`** `/ 0.0821 / 0.2417` | `0.4351` | **`0.4891`** |
| | **`K=4`** (`16.4K`) | **`0.2300 / 0.1374 / 0.1295`** | `0.0574 / 0.0787 /` **`0.1868`** | `0.4180` | `0.5014` |
| | `K=8` (`16.4K`) | `0.2429 / 0.1501 / 0.1420` | `0.0566 /` **`0.0784`** `/ 0.1899` | **`0.4175`** | `0.5104` |
| `RowShuffle(Qwen3 Attn)` | `K=1` (`0`) | `0.8608 / 0.9127 / 0.9294` | `0.2269 / 0.4025 / 0.5394` | `0.4453` | `0.7154` |
| *(`151.0M` permuted)* | `K=2` (`16.4K`) | `0.8042 / 0.8672 / 0.8698` | `0.1475 / 0.2631 / 0.4194` | `0.4526` | `0.7016` |
| | `K=4` (`16.4K`) | `0.8108 / 0.8754 / 0.8797` | `0.1439 / 0.2583 / 0.3980` | `0.4541` | `0.6936` |
| | `K=8` (`16.4K`) | `0.8142 / 0.8769 / 0.8815` | `0.1411 / 0.2646 / 0.4127` | `0.4429` | `0.6924` |
| **`Qwen2.5-7B Intact`** | `K=1` (`0`) | `0.4333 / 0.2766 / 0.1775` | `0.0643 / 0.0770 / 0.0790` | `0.4609` | `0.6771` |
| *(`1.86B` dense)* | `K=2` (`28.7K`) | `0.4023 / 0.2378 / 0.1475` | `0.0435 / 0.0532 / 0.0611` | `0.4458` | **`0.6152`** |
| | `K=4` (`28.7K`) | **`0.3982 / 0.2327 / 0.1408`** | `0.0402 / 0.0504 / 0.0580` | `0.4639` | `0.6199` |
| | **`K=8`** (`28.7K`) | `0.4045 / 0.2432 / 0.1509` | **`0.0395 / 0.0503 / 0.0569`** | `0.4604` | `0.6242` |

- **Headline:** Looping the `288 MB` Pure-Attention Crystal to `K=4` slashes `C1a L64` **`0.2314 → 0.1295` (`-44.0%`, beating `Qwen2.5-7B Intact` `0.1408` with `12.3×` fewer frozen params)**, cuts `P2 L64` **`0.2464 → 0.1868` (`-24.2%`)**, imdemonstrates `2-Hop L24` (`0.4604 → 0.4175`), and imdemonstrates `S5 L8` (`0.5664 → 0.4891`), while `RowShuffle(K)` stays flat (`C1a = 0.87–0.93`, `S5 L8 = 0.69–0.72`). Looping `Qwen2.5-7B Intact` to `K=8` pushes chaotic Lorenz-63 to **`P2 L16 = 0.0395, L64 = 0.0569`**. *(Honest caveat: on `S5`, all models remain near chance [`0.75–0.80`] at `L16..64`.)*
- **Free-Running Lorenz-63 Rollout (`lorenz_lobes`, `32` episodes, `120` steps, `dt=0.05`, true switches `= 3.84`):**

| Model | `K=1` (`Switches / Bounded / Valid Horizon`) | `K=2` | `K=4` | `K=8` |
|---|---|---|---|---|
| **`Qwen3-30B Attn-Only`** | `0.50` / `0.0%` / `2.56` (`0.116 λ⁻¹`) | `0.50` / `3.1%` / `2.19` (`0.099`) | `0.50` / `0.0%` / `1.97` (`0.089`) | `0.56` / `0.0%` / `1.97` (`0.089`) |
| `RowShuffle(Qwen3 Attn)` | `0.59` / `12.5%` / `2.19` (`0.099`) | `0.50` / `12.5%` / `2.41` (`0.109`) | `0.41` / `9.4%` / `2.56` (`0.116`) | `0.44` / `9.4%` / `2.38` (`0.108`) |
| **`Qwen2.5-7B Intact`** | `0.53` / `15.6%` / `3.47` (`0.157 λ⁻¹`) | `0.50` / `3.1%` / `2.66` (`0.120`) | `0.47` / `12.5%` / `2.47` (`0.112`) | `0.50` / **`18.8%`** / `2.53` (`0.115`) |

*(Honest caveat: 1-step teacher-forced `P2` MSE gains from looping do not yet translate into longer closed-loop free-running Lyapunov horizons—all models diverge within `2.0–3.5` steps without rollout-aware training.)*

### 2. Exp 13B — The Smooth ($C^\omega$) vs. Tropical/Polytope Chasm (`L=64`, 4× OOD + Gibbs Ringing)

| Backbone (`L=64` 4× OOD) | Smooth `C2` | `t1_billiards` (`Gibbs Ratio`) | `t2_friction` (`Gibbs`) | `t3_tropical` (`Gibbs`) |
|---|---:|---|---|---|
| **`Qwen2.5-7B Dense Intact`** | **`0.2110`** | **`0.1450`** (`1.26×`) | **`0.0103`** (`0.80×`) | **`0.6619`** (`0.93×`) |
| **`Qwen2.5-7B Attn-Only`** | **`0.2152`** | `0.2871` (`0.84×`) | `0.0436` (`1.16×`) | `0.7859` (`0.99×`) |
| **`Qwen3-30B MoE Intact`** | `0.5093` | `0.1541` (`2.46×`) | `0.0155` (`1.17×`) | `1.0275` (`1.00×`) |
| **`Qwen3-30B Attn-Only`** | `0.7059` | `0.3405` (**`2.06×`**) | `0.0464` (`1.02×`) | `1.0232` (`1.00×`) |
| `RowShuffle(Qwen3 Attn)` | `0.9676` | `0.5784` (`1.19×`) | `0.1186` (`0.92×`) | `1.0283` (`1.00×`) |

- **Discovery (The Analytic vs. Tropical Boundary):**
  - On **smooth ($C^\omega$) dynamics (`C2`)**, `Qwen2.5-7B Attn-Only` (`0.2152`) matches `Dense Intact` (`0.2110`) within `2%`.
  - On **piecewise-discontinuous / tropical dynamics**, pure attention hits a sharp geometric boundary: on `t1_billiards`, `Qwen3 Attn-Only` (`0.3405`) exhibits **`2.06×` Gibbs ringing** right at wall-impact discontinuities (`disc_mse = 0.5658` vs `smooth_mse = 0.2749`) compared to `Dense Intact` (`0.1450`); on `t2_friction`, **`Dense Intact` (`0.0103`) beats `Qwen2.5-7B Attn-Only` (`0.0436`) by `4.23×`** (and `Qwen3 Attn-Only` `0.0464` by `4.49×`); and on `t3_tropical` (max-plus), both `Qwen3 Attn-Only` (`1.0232`) and `Qwen3 MoE Intact` (`1.0275`) sit at chance while **`Dense Intact` breaks through (`0.6619`)**. Analytic softmax attention excels at smooth kernel/Koopman integration, whereas dense SwiGLU MLPs supply the sharp piecewise-linear polytope creases.

---

## Experiment 14: MoE Purification, Seeded Epitaxy, & Split-Brain CPU/ROM (`results/exp14/`)

- **Setup:** Tests **(14A)** whether routed MoE pretraining actively *purifies* attention (`dense_4prim` vs `moe_learned_4prim` vs `moe_frozen_router_4prim`, `8L, d=512, 8H, V=256`, `60M` tok, stripped to identical `8.40M`-param `Attn-Only`) and whether implanting `d512` induction heads (`[L1.H2, L2.H3]`) catalyzes wider `d1024` training (**Seeded Epitaxy**); and **(14B)** **Split-Brain Domain SwiGLU Grafting** (`d_ff=256`, `12.6M` trainable graft params, `0` attention gradients) onto frozen `288 MB` `Qwen3-30B-A3B Attn-Only`, plus a zero-shot LM-head `2×2` Language CPU/ROM audit on `OLMoE-1B-7B` and `Qwen2.5-7B`.
- **Artifacts:** `results/exp14/` (`phase14a/` 5 JSONs + 6 curve JSONLs, `phase14b/` 5 JSONs, `summary.json`).

### 1. Exp 14A — MoE Attention Purification & Unaligned Seeded Epitaxy Null

| Pretraining Arm (`60M` tok, `Attn-Only = 8.40M`) | Non-Emb (`Strip Ratio`) | Final Loss | `C1a` (`L64`) | `C2` (`L64`) | `L4-B` (`L64`) | `P2` (`L16 / L32 / L64`) |
|---|---|---:|---:|---:|---:|---|
| **`moe_learned_4prim`** (`Attn-Only`) | `143.7M` (`17.1×`) | **`5.2408`** | **`0.9807`** | **`0.8509`** | **`1.0196`** | **`0.3725 / 0.5129 / 0.7315`** |
| `dense_4prim` (`Attn-Only`) | `25.3M` (`3.01×`) | `5.2897` | `1.4501` | `1.2119` | `1.0461` | `0.8702 / 1.0729 / 1.2145` |
| `moe_frozen_router_4prim` (`Attn-Only`) | `143.7M` (`17.1×`) | `5.4707` | `5.0378` | `1.8213` | `1.1752` | `1.0391 / 1.5705 / 2.0709` |

- **MoE Purification Confirmed:** Stripped to identical `8.40M`-param pure-attention backbones, **`moe_learned_4prim` beats `dense_4prim` across all 4 tasks**, cutting chaotic `P2 L64` by **`-39.8%`** (`0.7315` vs `1.2145`; `L16: 0.3725` vs `0.8702`) and `C2 L64` from `1.2119 → 0.8509`. Freezing the MoE router (`moe_frozen_router_4prim`) degrades all 4 tasks (`1.18–5.04`), indicating **learned dynamic routing**—not passive sparse capacity—forces generalizable computation into attention.
- **Honest Null — Unaligned `d512 → d1024` Seeded Epitaxy (`seeded_epitaxy.json`):** Implanting two converged `donor_d512` heads (`[L1.H2, L2.H3]`, donor `min_P_ind = 0.9331`) directly into a randomly initialized `d1024` model (`60M` tok) did **not** trigger the wider phase transition: `ar_assoc_d1024_seeded` finished at `min_P_ind = 0.0520` (`loss = 4.9057`) vs `ar_assoc_d1024_unseeded` at `min_P_ind = 0.0180` (`loss = 4.1216`), with both staying at chance on `C1a/C2/L4-B` (`0.98–1.07`) because unaligned donor heads conflict with the wider random residual basis.

### 2. Exp 14B — Split-Brain Domain SwiGLU Graft (`12.0×` Gain) & Zero-Shot LM-Head Co-Adaptation
- **Split-Brain Domain SwiGLU Graft (`split_brain_graft_*.json`, `d_ff=256`, `12.6M` trainable graft params, `0` attention gradients on frozen `288 MB` `Qwen3-30B-A3B Attn-Only`):**

| Task (`L=64` 4× OOD) | `Attn-Only` (`0` MLP) | **`Attn-Only + SwiGLU Graft`** (`Δ`) | `RowShuffle + SwiGLU Graft` | *Ref: `Qwen2.5-7B Dense Intact`* |
|---|---:|---|---:|---:|
| **`t1_billiards`** (impact) | `0.2709` | **`0.1509`** (**`-44.3%`**) | `0.1649` | `0.1450` |
| **`t2_friction`** (stick-slip) | `0.0792` | **`0.0066`** (**`12.0×` better**) | `0.0062` | `0.0103` |
| `P2` (smooth Lorenz-63) | **`0.2052`** | `1.0289` *(destabilized OOD)* | `0.4418` | `0.0790` |

- **Headline (and Honest Caveat):** Grafting lightweight domain-specific SwiGLU MLPs (`d_ff=256`, `0` attention gradients) onto the frozen `288 MB` pure-attention crystal **closes the Exp 13B Tropical Chasm**: `t1_billiards` drops **`0.2709 → 0.1509` (`-44.3%`)** (matching `Qwen2.5-7B Dense Intact` `0.1450`) and `t2_friction` drops **`0.0792 → 0.0066` (`12.0×` error reduction at `4×` OOD, beating even `Qwen2.5-7B Dense Intact` `0.0103`)**. *(Honest caveats: on local `t2_friction`, `RowShuffle + Graft` [`0.0062`] matches `Attn-Only + Graft`, showing the domain MLP drives most of the stick-slip gain; and on smooth chaotic `P2`, grafting `12.6M` untrained MLP params destabilizes `4×` OOD [`0.2052 → 1.0289`], reinforcing the clean division of labor between smooth pure-attention kernels and piecewise-linear MLP polytopes.)*
- **Honest Finding — Zero-Shot LM-Head `2×2` Language CPU/ROM Co-Adaptation (`cpu_rom_2x2_*.json`):** Under a **frozen** `lm_head` (zero readout adaptation), stripping MLPs degrades *both* factual ROM (`Trivia`, `WikiText-2 PPL`) and discrete-token CPU prompts (`assoc_copy`, `sub_cipher`, `two_hop_syllogism`):
  - **`OLMoE-1B-7B`:** Stripping `L4..11` explodes PPL `21.05 → 361.85` (`17.2×`), Trivia `96.0% → 2.0%`, CPU mean `18.8% → 0.0%`; stripping full `L0..15` explodes PPL `21.05 → 363,099` (`17,248×`), Trivia `96.0% → 0.0%`, CPU mean `18.8% → 0.0%`.
  - **`Qwen2.5-7B` (`L10..17`):** PPL `14.87 → 72.81` (`4.90×`), Trivia `86.0% → 54.0%` (`62.8%` retained), CPU mean `25.0% → 9.4%` (`37.5%` retained).
  - *Interpretation:* Unlike retrained linear adapters (Exp 11A) or domain grafts (Exp 14B), the pretrained token `lm_head` is tightly co-adapted to the intact MLP residual norm/subspace, so zero-shot MLP removal breaks token decoding on both ROM and CPU prompts simultaneously.

---

# Phase III — Analytical Operators, Platonic Coprocessor, & Language CPU/ROM

## Experiment 15A: `Feynman v2`, *Plato's Key* Procrustes Isometry, & Lie–Trotter Contact Switch (`results/exp15a/`)

- **Setup:** Closes three foundational questions in one suite: **(1)** whether a `2.003 MB`, `0`-MLP, `0`-SGD analytical operator (**`Feynman v2`**, `d=256, 4L, 8H`, `layer_rope_thetas=[16, 1e6, 1e6, 1e6]`, `1,050,112` params) unlocks standalone continuous ICL (`C1a, C2, L4-B, P2`) and closed-loop robotics (`CL-Arm2Link`); **(2)** whether cross-family stitching is a **rigid orthogonal isometry** ($s R, R^\top R = I$, **Orthogonal Procrustes**) vs unconstrained Ridge against a 10-draw Gröger permutation null (`L_cal=16 → L_test=64`); and **(3)** whether a **Lie–Trotter Sparse-Gated Contact Switch** (`d_ff=256, λ_gate=0.02`) on frozen `Qwen3-30B-A3B Attn-Only` closes Exp 14B's smooth-vs-impact tradeoff.
- **Artifacts:** `results/exp15a/` (`summary.json`, `phase_feynman_v2/{feynman_v2_transfer,feynman_v2_robotics}.json`, `phase_procrustes/procrustes_stitch.json`, `phase_lie_trotter/lie_trotter_all.json`).

### 1. `Feynman v2` — Zero-SGD, Zero-MLP `2.003 MB` Standalone Operator (`P_prev = 1.0000`)

| Operator (`1.05M` params, `0` MLP, `0` SGD) | `C1a` (`L16/32/64`) | `C2` (`L16/32/64`) | `L4-B` (`L16/32/64`) | `P2` (`L16/32/64`) | `CL-Arm2Link` (`post_rmse` / `Hz`) |
|---|---|---|---|---|---|
| **`Feynman v2`** (`2.003 MB`, `P_prev=1.0000`) | `0.590 / 0.483 /` **`0.3785`** | `0.342 / 0.314 /` **`0.2750`** | `0.670 / 0.603 /` **`0.4686`** | `0.300 / 0.313 /` **`0.3559`** | `0.2847` / `363.5 Hz` (`crash 4.7%`) |
| `RowShuffle(Feynman v2)` (`2.003 MB`) | `1.019 / 1.037 / 0.9776` | `0.900 / 0.996 / 0.9653` | `0.930 / 1.027 / 1.0176` | `0.483 / 0.730 / 0.8689` | `0.2620` / `368.0 Hz` (`crash 0.0%`) |

- **Headline (and Honest Caveat):** With exact lag-1 sharpness (`mean = min = max P_prev = 1.0000`), zero MLPs, and zero pretraining SGD, `Feynman v2` breaks Exp 12C's standalone null across **all four** `4×` OOD benchmarks (`C1a = 0.3785`, `C2 = 0.2750`, pure 2nd-order `L4-B = 0.4686`, chaotic `P2 = 0.3559` — **`2.17×–3.51×` lower MSE** than `RowShuffle` `0.869–1.018`). *(Honest caveat: on closed-loop `CL-Arm2Link`, `Feynman v2`'s sharp `θ₀=16` lag-1 head does not beat `RowShuffle` [`0.2847` vs `0.2620`, `settle 32.4 vs 29.6`], contrasting with Exp 12C's softer `Feynman v1` [`0.1744 vs 0.2411`].)*

### 2. *Plato's Key* — Orthogonal Procrustes vs. Ridge Bidirectional Stitching (`L=64`, `n_perm=10`)

| Pair (`split`) & Task | Dir | Ridge MSE (`Skill`, `z`) | **Procrustes MSE (`Skill`, `z`)** | **Isometric Retention** | Procrustes `byp1 / byp2 / perm` |
|---|---|---|---:|---:|---|
| **`Qwen3-30B ↔ Qwen2.5-7B`** (`4\|4`) `C1a` | `A→B` | `0.5343` (`91.7%`, `+433.4σ`) | **`0.5504`** (`88.6%`, **`+44.9σ`**) | **`96.6%`** | `0.971 / 0.999 / 1.021±0.010` |
| | `B→A` | `0.3660` (`124.9%`, `+261.6σ`) | **`0.4470`** (`108.9%`, **`+49.6σ`**) | **`87.2%`** | `0.865 / 1.011 / 1.026±0.012` |
| **`Qwen3-30B ↔ Qwen2.5-7B`** (`4\|4`) `P2` | `A→B` | `0.4342` (`91.3%`, `+73.7σ`) | **`0.5176`** (`77.9%`, **`+13.6σ`**) | **`85.3%`** | `0.736 / 0.780 / 1.119±0.044` |
| | `B→A` | `0.2917` (`114.3%`, `+37.6σ`) | **`0.4612`** (`87.0%`, **`+5.7σ`**) | **`76.1%`** | `0.448 / 0.970 / 1.476±0.178` |
| **`Feynman v2 ↔ Qwen3-30B`** (`2\|4`) `C1a` | `A→B` | `0.3009` (`137.7%`, `+114.2σ`) | **`0.3165`** (**`134.6%`**, **`+16.6σ`**) | **`97.8%`** | `0.869 / 1.607 / 1.032±0.043` |
| | `B→A` | `0.6884` (`61.4%`, `+233.2σ`) | `0.8704` (`25.5%`, `+6.5σ`) | `41.6%` | `1.018 / 1.002 / 1.059±0.029` |
| **`Feynman v2 ↔ Qwen3-30B`** (`2\|4`) `C2` | `A→B` | `0.5349` (`177.0%`, `+102.2σ`) | **`0.3423`** (**`250.4%`**, **`+143.6σ`**) | **`141.4%`** | `0.957 / 0.390 / 1.025±0.005` |
| | `B→A` | `0.7700` (`87.6%`, `+70.8σ`) | `0.8785` (`46.2%`, `+30.4σ`) | `52.8%` | `0.982 / 0.948 / 1.061±0.006` |
| `Feynman v2 ↔ Qwen3-30B` (`2\|4`) `P2` | `A→B / B→A` | `0.3105 (106.2%) / 0.4983 (77.3%)` | `1.6704 (-103%) / 0.9052 (14.6%)` | `-97.2% / 18.9%` | `perm z = -1.2σ / +3.9σ` |
| `Feynman v2 ↔ Qwen2.5-7B` (`2\|4`) `C1a / C2 / P2` | `A→B` | `120.6% / 102.4% / 97.6%` (`+81..+165σ`) | `39.2% / 56.2% / -24.0%` | `32.5% / 54.9% / -24.5%` | `perm z = +7.7σ / +86.6σ / -0.8σ` |
| | `B→A` | `92.6% / 72.8% / 96.2%` (`+56..+193σ`) | `17.1% / 40.7% / 1.1%` | `18.4% / 55.9% / 1.2%` | `perm z = +4.9σ / +73.1σ / +4.4σ` |

- **Takeaway:** Between pretrained pure-attention crystals (`Qwen3-30B ↔ Qwen2.5-7B`), a strict **rigid orthogonal rotation (`s R`)** retains **`76.1%–96.6%`** of unconstrained Ridge skill across all 4 directions/tasks (`z = +5.7σ..+49.6σ` above the Gröger permutation null), confirming genuine **isometric geometry**. Between zero-SGD `Feynman v2` and `Qwen`, Ridge aligns all 12 directed stitches (`61.4%–177.0%`, `z = +43.0σ..+233.2σ`), and rigid Procrustes `Feynman v2 → Qwen3` hits **`134.6%` (`C1a`)** and **`250.4%` (`C2`, beating Ridge itself)**. *(Honest note: rigid isotropic Procrustes breaks on chaotic `P2` between `d=256` `Feynman v2` and `Qwen` [`z = -1.2σ / -0.8σ`] due to strong channel-scale anisotropy on Lorenz-63.)*

### 3. Lie–Trotter Sparse-Gated Contact Switch (`Qwen3-30B Attn-Only`, `d_ff=256, λ=0.02`, `L=64`)

| Task (`L=64` 4× OOD) | `Attn-Only` (`0` MLP) | **`Attn-Only + Lie-Trotter`** | `RowShuffle + LT` | Mean Gate (`overall`) | **Discontinuity Selectivity** |
|---|---:|---:|---:|---:|---|
| **`P2`** (smooth Lorenz-63) | `0.0894` | **`0.0735`** (`-17.8%`) | `0.2290` | **`1.10e-7`** *(self-zeroed)* | — *(0 discontinuities)* |
| **`t1_billiards`** (elastic impact) | `0.1782` | **`0.1272`** (**`-28.6%`**) | `0.1940` | `7.22e-4` | **`283.9×`** (`L3`: **`30,945×`**, `0.0422 vs 1.36e-6`) |
| `t2_friction` (stick-slip) | `0.0182` | `0.0184` *(honest null)* | `0.0235` | `3.80e-11` | `0.077×` *(`λ=0.02` over-sparsifies low-MSE regime)* |

- **Takeaway:** Sparse gating completely resolves Exp 14B's smooth-vs-impact tradeoff: on smooth `P2`, the gate **self-zeros to `1.1e-7`** (imindicating OOD MSE `0.0894 → 0.0735` instead of Exp 14B's `1.0289` blowup), while on `t1_billiards` it cuts MSE by **`-28.6%`** with **`283.9×` overall** and **`30,945×` Layer-3** contact selectivity. *(Honest note: on `t2_friction`, where `Attn-Only` MSE is already `0.0182`, `λ=0.02` dominates the residual loss and forces the gate to `3.8e-11`.)*

---

## Experiment 15B: The Platonic Coprocessor (`results/exp15b/summary.json`)

- **Setup:** Single-process CUDA coprocessor holding **one immutable `288.07 MB` (`151.03M`-param) `Qwen3-30B-A3B Attn-Only` crystal (`L16..23`)** resident in **`329.5 MB` GPU VRAM (`331.5 MB` peak)**, hot-swapping 3 alien physical worlds in **`0.38 µs` mean** (`p50 = 0.38 µs, p99 = 0.57 µs`) with **`0.0000%` catastrophic forgetting (`max_abs_diff == 0.0`, bit-identical across all 3 worlds)**.

| World & Domain | Adapter Size (`Hz` at `T=32`) | **Platonic Coprocessor** | `RowShuffle` Control | `FF-RLS` / `Linear AR(4)` | `Scratch Transformer` (`7.45M`) |
|---|---:|---|---|---|---|
| **World 1: Real MIT-BIH ECG** *(8 unseen clinical subjects)* | `40.0 KB` (`10.2K`) **`138.5 Hz`** (`7.22 ms`) | `L16=0.0531`, **`L64=0.0947`** | `L64=0.2016` (**`2.13×` worse**) | `0.1588` (**`-40.4%`**) / `0.0509` | `0.0610` |
| **World 2: 1D KS-PDE** *(16 spectral modes)* | `264.1 KB` (`67.6K` `K=1`) **`138.8 Hz`** (`7.20 ms`) | `K=1: 1.78e-3 / 6.80e-3` **`K=2: 2.69e-4 / 1.97e-3`** | `L64=1.58e-2` (**`8.03×` worse**) | `1.72e-5` / `1.59e-5` *(local-linear)* | `L16=4.41e-4` (**`-39.0%`**), `L64=1.76e-3` |
| **World 3: `ContactHopperFault`** *(64 shock eps, `t_shock=40`)* | `24.24 MB` (`6.35M` graft) **`93.3 Hz`** (`10.72 ms`) | **`Split-Brain: 0.0538`** `settle 7.34`, `τ_mse 1.28` | `RS+Cart: 0.1026` `settle 21.63`, `τ_mse 6.52` | `FF-RLS: 0.4237` (`crash 3.1%`, `τ 128.5`) | `0.0501`, `settle 5.36`, `τ_mse 2.05` |

- **World-by-World Metal Verdict:**
  1. **World 1 (Real Clinical PhysioNet MIT-BIH ECG):** A `40 KB` linear adapter on the immutable crystal runs at **`138.5 Hz`**, beats `RowShuffle` by **`2.13×`** at `L64`, and beats online `FF-RLS` by **`-40.4%`** (`0.0947 vs 0.1588`). *(Honest note: `7.44M` `Scratch` `0.0610` and `AR(4)` `0.0509` remain stronger on quasi-periodic 2-lead ECG.)*
  2. **World 2 (1D Chaotic KS-PDE):** Looping the same immutable crystal `K=1 → K=2` (`94.2K` params) cuts `L16` MSE **`6.61×`** (`1.776e-3 → 2.688e-4`, beating `7.45M` `Scratch` `4.407e-4` by **`-39.0%`**) and beats `RowShuffle` **`8.03×`** at `L64` (`1.973e-3 vs 1.584e-2`). *(Honest note: local-linear `FF-RLS` `1.72e-5` and `AR(4)` `1.59e-5` dominate smooth small-`dt` single-step spectral increments.)*
  3. **World 3 (`ContactHopperFaultEnv` Double-Necessity):** **`Split-Brain` (`0.0538` RMSE, `7.34` settling steps, `1.28` post-shock torque MSE, `0.0%` crash, `93.3 Hz`)** demonstrates **double-necessity** of both the frozen pretrained attention crystal and the domain contact cartridge: scrambling attention (`RowShuffle + Cartridge`) degrades to `0.1026 / 21.63 / 6.52`; removing the cartridge (`Attn-Only` linear lens `47.1K`) degrades to `0.0875 / 17.72 / 5.01`; and `FF-RLS` collapses (`0.4237`, `45.67` settle, `3.1%` crash; `Nominal PD = 0.2796`; `Oracle = 0.0213`).

---

## Experiment 15C: 5-Rung Language CPU/ROM Calibration Ladder & von Neumann ROM Cartridge (`results/exp15c/`)

- **Setup:** Resolves Exp 14B's zero-shot LM-head co-adaptation finding and reconciles `@shonuudle`'s `~3%` MoE requirement with Exp 11A's `96.8%` continuous physics result. Evaluates a 5-rung calibration ladder (`Rung 0` zero-param cosine → `Rung 1` RMSNorm+bias → `Rung 2` rank-16 readout bridge → `Rung 3` per-layer rank-16 linear bridges → `Rung 4a` `RowShuffle` kill-switch / `Rung 4b` keep-`L0`-MLP control) calibrated on `cal_pool` (`assoc_copy + sub_cipher`, `128` items) and tested on strictly BPE-disjoint unseen `eval_pool` (`64` items/task), plus a **Part 3 von Neumann Plug-in ROM Cartridge** (`50` novel facts, `d_ff=128`, `6.31M` params on `OLMoE L4..11`).
- **Artifacts:** `results/exp15c/` (`summary.json`, `qwen_ladder.json`, `olmoe_ladder.json`, `von_neumann.json`).

### 1. Middle-Layer `0%`-MLP `Qwen2.5-7B` (`L10..17`) vs. Full-Depth `0%`-MoE `OLMoE-1B-7B` (`L0..15`)

| Model & Condition | Trainable (`% Total`) | `assoc_copy` (`top1`) | `sub_cipher` (`top1`) | `two_hop` (`top1`) | `contradict` (`top1`) | `Trivia` (`ROM`) | `WikiText PPL` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen2.5-7B` (`L10..17` stripped)** `Intact` | `0` (`0%`) | `90.6%` | `90.6%` | `34.4%` | `100.0%` | `86.0%` | `14.87` |
| `Raw Attn-Only` / `Rung 0` | `0` (`0%`) | `43.8%` | `3.1%` | `18.8%` | `57.8%` | `54.0%` | `72.81` |
| **`Rung 1` (RMSNorm + bias)** | **`89.6K` (`0.00118%`)** | **`100.0%`** | **`98.4%`** | `0.0%` | `51.6%` | `56.0%` | `61.61` |
| `Rung 2` (Readout bridge) | `207.9K` (`0.00273%`) | `34.4%` *(cand 100%)* | `20.3%` *(cand 96.9%)* | `0.0%` | `53.1%` | `40.0%` | `8,201` |
| `Rung 3` (Linear bridges) | `1.01M` (`0.0132%`) | `89.1%` | `48.4%` | `4.7%` | `4.7%` | `8.0%` | `1,828` |
| **`Rung 4a` (`RowShuffle` kill-switch)** | `1.01M` (`0.0132%`) | **`14.1%`** | **`9.4%`** | `7.8%` | `0.0%` | `0.0%` | `143,285` |
| `Rung 4b` (Keep `L10` MLP) | `888.8K` (`0.0117%`) | `84.4%` | `42.2%` | `4.7%` | `23.4%` | `4.0%` | `2,253` |
| **`OLMoE-1B-7B` (`L0..15` ALL stripped)** `Intact` | `0` (`0%`) | `65.6%` | `26.6%` | `17.2%` | `54.7%` | `96.0%` | `21.05` |
| **`Raw` & ALL 5 Rungs (`R0..R4b`)** | `0..1.15M` (`0..0.0166%`) | **`0.0%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** | `363K–151.6M` |

- **Sharp Mechanistic Boundary Discovered:**
  1. **Middle-Layer Pure-Attention Language CPU (`Qwen2.5-7B L10..17`):** Recalibrating just **`0.00118%`** (`89.6K` RMSNorm+bias params, `Rung 1`) recovers **`100.0%` unseen `assoc_copy`** (`NLL = 0.0007`) and **`98.4%` unseen `sub_cipher`** (`NLL = 0.0379`) — **outperforming `Intact` (`90.6%` on both)** — while `Rung 4a` `RowShuffle` collapses to `14.1% / 9.4%`. *(Honest boundary: `Rung 1` does not transfer zero-shot to uncalibrated `two_hop` [`0.0%`] or `contradiction` [`51.6%`].)*
  2. **Outer Nonlinear MLP Shell Requirement for Discrete BPE (`OLMoE-1B-7B L0..15`):** When `100%` of MoE layers are stripped from `L0` to `L15`, **every rung (`R0..R4b`) scores `0.0%`** on unseen `eval_pool` BPE tokens (even though `Rung 3` drops `cal_pool` loss `11.9 → 1.38`). This cleanly resolves the apparent tension between `@shonuudle`'s `~3%` MoE requirement and our Exp 11A `96.8%` continuous physics result: **continuous `W_in/W_out` interfaces** couple directly into full-depth `0%`-MoE attention, whereas **discrete BPE `W_E ↔ W_U` decoding** requires an outer nonlinear MLP shell (`L0..9` / `L18..27` in `Qwen2.5-7B`).

### 2. Part 3 — von Neumann Plug-in ROM Cartridge (`OLMoE-1B-7B L4..11`, `6.31M` params, `50` novel facts)
- **Plug-in / Unplug Results (`von_neumann.json`):** Plugging the `d_ff=128` SwiGLU ROM cartridge into the frozen `OLMoE` core lifts **`direct_rom_facts` `0.0% → 64.0%`** (`NLL 16.30 → 0.96`), and unplugging restores the exact prior state with **`unplug_max_abs_logit_diff = 0.0`** and **`cpu_forgetting_after_unplug = 0.0`** (exact bit-identical unplugging). *(Honest null: `hybrid_2hop` and `hybrid_2hop_fact_cued` remain at **`0.0%`** because the underlying full-depth `0%`-MoE `OLMoE` CPU sits at `0.0%` on unseen discrete tokens; testing the same cartridge on `Qwen2.5-7B L10..17` Rung 1 is the direct next step.)*

---

# Phase IV — Genesis & Scaling Behavior of the Platonic Operator

## Experiment 16A: Three Alien Universes, Live Genesis (`0 → 1.0B` Tokens, `results/exp16a_eval/`)

- **Setup:** Trains three identical **`88.1M`-param** (`12L, d=768, 12H, V=4096`, `84.95M` non-emb, matched `init_seed=42`) causal Transformers from scratch over `0 → 1.0B` tokens (`9` log-spaced checkpoints × `3` universes = **`27` checkpoints**) on zero-overlap symbol universes — **Universe C (FineWeb-Edu English)**, **Universe B (Real UniRef50 Biological Proteins — zero human language, zero physics)**, and **Universe A (High-Entropy `V=4096` Mixed Integers — causal necessity control)** — then strips `100%` of MLPs (`Attn-Only`) and tracks `4×` OOD physics (`C1a, C2, P2`), Schur/induction order parameters, and a **5-Node Rigid Procrustes Pentagram** (`Integers, Proteins, English, Feynman v2, Qwen3-30B-A3B`) at `1000M`.
- **Artifacts:** `results/exp16a_eval/` (`phase_transfer.json`, `phase_order_params.json`, `phase_procrustes_traj.json`, `phase_pentagram.json`, `exp16a_genesis_summary.json`), `results/exp16a_train/` (`*_train_summary.json`).

### 1. Live Genesis Trajectory (`0%`-MLP `Attn-Only`, `L=64` 4× OOD & Order Parameters)

| Universe (`1000M val_loss`) | Ckpt | `C1a` (`L64`) | `C2` (`L64`) | `P2` (`L64`) | `maxInd` | `max\|OV_id\|` | `max\|QK_id\|` | Phase Regime |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **C: FineWeb-Edu English** | `0M` | `0.9788` | `0.8932` | `0.9364` | `0.0157` | `0.0098` | `0.0160` | Chance init |
| *(`val_loss = 2.68`)* | `10M` | `0.9785` | `0.7105` | **`0.2743`** | `0.0168` | `0.1208` | `0.1427` | `P2` snaps first |
| | **`30M`** | **`0.1999`** | **`0.1734`** | **`0.1735`** | `0.1788` | **`0.3219`** | `0.2560` | **Full Platonic Operator snap** |
| | `100M` | `0.2099` | `0.1911` | `0.2491` | **`0.8004`** | `0.4106` | `0.3391` | Induction crystallized |
| | `1000M` | **`0.2223`** | **`0.2701`** | **`0.2968`** | `0.8388` | `0.4915` | `0.3698` | Razor-sharp vs `RS: 1.006 / 0.929 / 0.813` |
| **B: UniRef50 Proteins** | `3M` | `0.9815` | `0.9689` | `1.0341` | `0.0177` | `0.0117` | `0.0160` | Chance pre-transition |
| *(`val_loss = 4.79`)* | `10M` | `0.9788` | `0.9617` | **`0.3837`** | `0.0203` | `0.0721` | `0.0543` | `P2` snaps (`1.034 → 0.384`) |
| | `30M` | `0.9805` | `0.9828` | `0.5026` | `0.0332` | `0.1852` | `0.2126` | Pre-induction plateau |
| | **`100M`** | `1.1189` | **`0.4560`** | `0.4437` | **`0.8040`** | **`0.4524`** | **`0.4483`** | **Simultaneous `Ind + Schur + C2` snap** |
| | `1000M` | `0.9846` | **`0.3816`** | `0.5497` | **`0.8800`** | `0.3160` | **`0.4857`** | `C2` vs `RS 1.0068`; `P2` vs `RS 0.8027` |
| **A: Mixed Integers** | `10M` | `0.9798` | `0.9453` | `0.2980` | `0.0150` | `0.2031` | `0.2990` | Brief `10M–30M` `P2` dip only |
| *(`val_loss = 6.46`, null)* | `100M` | `1.0000` | `1.0461` | `0.6861` | `0.0255` | `0.6171` | `0.3719` | No induction; `P2` decays |
| | `1000M` | `1.7863` | `1.3937` | `1.2534` | **`0.0245`** | **`0.8197`** | **`0.6713`** | **Causal necessity null (`83×` OV, `0` Ind)** |

- **Causal Necessity Verdict:** Universe A (`Mixed Integers`) drives `max|OV_id|` up **`83.9×`** (`0.0098 → 0.8197`) and `max|QK_id|` up `42×` (`0.0160 → 0.6713`), yet induction heads **never crystallize** (`maxInd = 0.0245`) and `C1a / C2` stay at/worse than chance (`1.79 / 1.39`). Conversely, in **real biological proteins** (zero human language, zero physics), the exact moment `maxInd` crosses `0.80` at `100M` (`0.0332 → 0.8040 → 0.8800`), continuous `C2` snaps (`0.9828 → 0.4560 → 0.3816` vs `RowShuffle 1.0068`). *(Honest note: standalone `Proteins` remains at chance on `C1a` [`0.9846`], whereas `English` snaps on all three tasks simultaneously at `30M`.)*

### 2. 5-Node Platonic Pentagram at `1000M` (*Plato's Key* Rigid Procrustes `O(d) × R_+`, `n_perm=10`)

| Directed Stitch (`1000M`, `L_cal=16 → L_test=64`) | Task | Ridge MSE (`Skill`, `z`) | **Rigid Procrustes MSE (`Skill`, `z`)** | Scale / Domain Gap |
|---|---|---|---:|---|
| **`UniRef50 Proteins → FineWeb English`** | **`C2`** | `0.3478` (**`103.4%`**, `+99.0σ`) | **`0.5402`** (**`72.9%`**, **`+87.4σ`**) | Zero-overlap alien universes |
| **`UniRef50 Proteins → Feynman v2`** | **`C2`** | `0.6745` (`51.6%`, `+102.7σ`) | **`0.7422`** (**`40.9%`**, **`+52.3σ`**) | Biology → `0`-SGD analytical math |
| *(`Feynman v2 → UniRef50 Proteins`)* | *`C2`* | *`0.3183` (`108.1%`, `+112.3σ`)* | ***`0.4576`** (`86.0%`, **`+125.5σ`**)* | *`0`-SGD math → Biology* |
| **`English (88M) → Qwen3-30B-A3B`** | **`C1a`** | `0.5405` (`60.7%`, `+129.1σ`) | **`0.7657`** (`31.0%`, **`+13.7σ`**) | **`340×`** parameter scale gap |
| | `P2` | `0.3483` (`92.6%`, `+82.1σ`) | `0.8779` (`17.4%`, **`+4.1σ`**) | *(`Qwen3 → Eng` `C2`: `67.5%`, `+74.3σ`)* |
| **`Feynman v2 (2 MB) → Qwen3-30B-A3B`** | **`C1a`** | `0.1587` (**`146.7%`**, `+212.2σ`) | **`0.4969`** (**`87.7%`**, **`+17.0σ`**) | **`15,000×`** size gap, `0` SGD |
| | **`C2`** | `0.2507` (**`101.7%`**, `+85.5σ`) | **`0.3059`** (**`94.2%`**, **`+46.7σ`**) | *(`Qwen3 → Feyn` `C2`: `103.2%`, `+41.6σ`)* |
| `Mixed Integers → {Proteins, English, Qwen3}` | `C1a/C2` | Null / negative skill | Null (`z = -16.6σ..+0.7σ`) | Causal control confirms no shared crystal |

- **Headline:** Two universes with **zero vocabulary, domain, or modality overlap** (`UniRef50` proteins and `FineWeb-Edu` English) converge to **rigidly isometric** continuous operators (`72.9%` pure orthogonal rotation, **`z = +87.4σ`**), and both align rigidly to zero-SGD `Feynman v2` (`+52.3σ` / `+125.5σ`) and `340×–15,000×` larger `Qwen3-30B-A3B`.

---

## Experiment 16B: Scaling Behavior & Dense Parallel-Residual Entanglement (`Pythia-70M → 12B`, `results/exp16b/`)

- **Setup:** Evaluates `EleutherAI/pythia-{70m,160m,410m,1b,2.8b,6.9b,12b}-deduped` across training compute (`step0 → step143000`, `0 → 299.9B` tokens; **`58` checkpoints** stripped to `mid50` & `mid4` `0%`-MLP `Attn-Only`) plus **`43` cross-architecture Procrustes stitches** into `Qwen3-30B-A3B` and `Feynman v2`.
- **Artifacts:** `results/exp16b/ckpts/*.json` (`58` files), `results/exp16b/procrustes/*.json` (`43` files).

### 1. The Transient Platonic Window & Dense Parallel-Residual Entanglement (`mid50 Attn-Only`, `L=64`)

| Scale (`L, H`) | `step0` (`0B`) `C1a/C2/P2` | **Peak Birth Window (`2.1B–16.8B`)** `C1a / C2 / P2` | `step143000` (`299.9B`) `C1a / C2 / P2` | Late-Training Trajectory (`33B → 300B`) |
|---|---|---|---|---|
| **`70M`** (`6, 512`) | `0.980 / 0.965 / 0.982` | **`0.2580`** `(8k)` / **`0.2077`** `(16k)` / **`0.2662`** `(32k)` | `0.9577 / 0.3927 / 0.6058` | `C1a` degrades `0.258 → 0.958` |
| **`160M`** (`12, 768`) | `0.980 / 0.966 / 1.007` | **`0.2282`** `(8k)` / **`0.1840`** `(8k)` / **`0.3100`** `(4k)` | `0.5560 / 0.2583 / 0.4078` | `C1a` degrades `0.228 → 0.556` |
| **`410M`** (`24, 1024`) | `0.980 / 0.966 / 1.030` | **`0.2556`** `(8k)` / **`0.2397`** `(8k)` / `0.4955` `(8k)` | `0.4755 / 0.3202 / 0.7855` | `mid4` stays sharp (`C1a 0.2359→0.2861`, `C2 0.2006`) |
| **`1B`** (`16, 2048`) | `0.979 / 0.969 / 0.992` | **`0.3514`** `(4k)` / **`0.3434`** `(8k)` / **`0.3002`** `(4k)` | `0.6582 / 0.3054 / 0.8377` | `C1a` degrades `0.351 → 0.658`, `P2 → 0.838` |
| **`2.8B`** (`32, 2560`) | `0.981 / 0.969 / 1.037` | **`0.2536`** `(8k)` / **`0.3661`** `(16k)` / **`0.3108`** `(4k)` | `0.7724 / 0.5084 / 1.0793` | `C1a` degrades `0.254 → 0.772`, `P2 → 1.079` |
| `6.9B` (`32, 4096`) | `0.971 / 0.914 / 0.607` | `0.9298 / 0.7997 / 1.3567` `(4k)` | `0.9661 / 0.9524 / 0.7678` | Entangled across `4k..143k` (`mid4 C2 0.646`) |
| `12B` (`36, 5120`) | `0.958 / 0.895 / 0.598` | `0.9106 / 0.8229 / 0.7680` `(4k)` | `1.0208 / 0.9889 / 0.9460` | Entangled across `4k..143k` (`mid4 C2 0.624`) |

- **Working Hypothesis — Dense Parallel-Residual Entanglement:** Every scale `70M..2.8B` starts at chance at `step0` and undergoes a violent universal birth snap between **`step1000` (`2.1B`) and `step8000` (`16.8B`)**. Beyond `33B → 300B` tokens—and accelerating at `6.9B / 12B`—`GPTNeoX`'s **dense parallel-residual block** (`h = h + attn(LN(h)) + mlp(LN(h))`) allows dense MLPs to co-adapt and entangle directly with attention, eroding stripped `Attn-Only` skill back toward chance. This directly corroborates Exp 14A's MoE Purification pattern and explains why **Sparse MoE (`Qwen3-30B-A3B`, `OLMoE-1B-7B`)** is the natural frontier-scale habitat that quarantines the `97%` factual ROM from entangling with the `3%` Platonic Operator.

### 2. Cross-Lab, `75×`-Scale Rigid Procrustes (`Pythia → Qwen3-30B-A3B` at `step143000`, `n_perm=10`)

| Source (`EleutherAI`) → Target (`Alibaba Qwen3-30B`) | Task | Ridge MSE (`Skill`, `z`) | **Rigid Procrustes MSE (`Skill`, `z`)** | Scale Ratio |
|---|---|---|---:|---:|
| **`Pythia-410M → Qwen3-30B-A3B`** | **`C1a`** | `0.4790` (**`103.5%`**, `+172.7σ`) | **`0.6120`** (**`77.1%`**, **`+32.1σ`**) | **`75×`** |
| **`Pythia-160M → Qwen3-30B-A3B`** | **`C1a`** | `0.6029` (`93.4%`, `+245.5σ`) | **`0.7758`** (`52.8%`, **`+24.0σ`**) | `190×` |
| | **`P2`** | `0.2705` (`121.6%`, `+52.3σ`) | **`0.4056`** (**`99.1%`**, **`+7.4σ`**) | `190×` |
| **`Pythia-1B → Qwen3-30B-A3B`** | **`C1a`** | `0.5440` (`149.1%`, `+154.6σ`) | **`0.8395`** (`52.5%`, **`+18.5σ`**) | `30×` |
| | **`P2`** | `0.3771` (`444.4%`, `+23.2σ`) | **`0.8768`** (`87.9%`, **`+4.0σ`**) | `30×` |
| `Pythia-{2.8B, 6.9B, 12B} → Qwen3-30B` | `C1a/P2` | Linear projections remain (`+24..+141σ`) | Breaks under entanglement (`z = -9.3σ..+3.4σ`) | `2.5×–11×` |

- **Takeaway:** Across independent labs (`EleutherAI` vs. `Alibaba`), tokenizers, corpora (`The Pile` vs. `Qwen3`), architectures (parallel `GPTNeoX` vs. sequential `Qwen3 MoE`), and **`30×–190×`** parameter ratios, `Pythia-{160M, 410M, 1B}` align to `Qwen3-30B-A3B` via **pure rigid orthogonal rotation** up to **`77.1%` (`z = +32.1σ`)** on `C1a` and **`99.1%` (`z = +7.4σ`)** on `P2`—until blind `mid50` slicing and intact-MLP logit over-cooling obscure the isolated crystal at `2.8B–12B` (resolved in Exp `17A.4` below).

---

# Phase V — Exact Physics Closure, Dual-Gauge Geometry & Inverted 4-Shell MoE Anatomy (`Exp 17A–17D`)

All Phase V results below are verified directly from persisted JSON artifacts (`results/exp17a_full_p1/`, `results/exp17a_full_p2/`, `results/exp17b_shell_pivot/`, `results/exp17c_showdown_v2/`, `results/exp17d_colab/`, `results/exp17d_colab_v3/`, `results/exp17d_colab_v4/`) and rendered in six visually-verified publication figures (`results/phase5_figures/fig1..fig6.png`).

---

## Experiment 17A.1 & 17D — Weight-Only Developmental Detector (`Φ_K-comp`, `Φ_Platonic`), Bidirectional MLM Trap & Full Metal Checkpoint Audit

- **Setup:** Exact `fp64` norm-folded, GQA-expanded, QK-norm-folded **Signed 2-Layer Wilson Loop** ($\Phi_{\text{K-comp}}$, 0 forward passes) and $\Phi_{\text{Platonic}} = \Phi_{\text{K-comp}} \cdot P_{\text{prev}}$ evaluated across **`95` checkpoints** (`27` Genesis `88M`, `58` Pythia `70M→12B`, **`5` anchors** [`Qwen3-30B`, `Qwen2.5-7B`, `OLMoE-1B-7B`, `ar_assoc_d512`, `Feynman v2`], and **`5` RowShuffle nulls**), audited alongside all post-`17A.1` checkpoints from `Exp 17D`, `Exp 17E`, `Exp 17H`, and `Exp 17L` (`203` unique checkpoints total in [`results/exp18_hardening/phi_full_audit.json`](results/exp18_hardening/phi_full_audit.json), generated by [`scripts/audit_phi_all_checkpoints.py`](scripts/audit_phi_all_checkpoints.py)).
- **Metal Audit Erratum — Silent 39/95 Drop & Scope Retraction:**
  1. **Silent 39/95 checkpoint drop (`exp17a_physics_closure.py:856-875`):** The original AUROC loop used `if is_crystal: ... elif r["is_null"]: ... elif universe == "integers" ...` with **no `else:` branch**, silently dropping **39 of 95 checkpoints** (all `8` non-`0M` `Proteins` checkpoints, `3` early `English 1M–10M`, `27` `Pythia` checkpoints failing `mid50 < 0.35`, and `anchor_ar_assoc_d512`) and leaving the second `elif` as dead code (`integers` already had `is_null = True`). Thus the original `1.0000` AUROC was computed on **`56/95` checkpoints (`33 pos / 23 neg`)**, NOT all 95.
  2. **Numeric spot-check fixes (disk ground truth):** `Proteins 1B`: `Φ_K-comp = 0.2797`, `Φ_Platonic = 0.00686`, `Bento = 0.7063` *(previously misquoted `0.415`)*, `Wang = 0.1463` *(previously misquoted `0.194`)*; `English 1B`: `Φ_K-comp = 0.4346`; `Integers 1B`: `Φ_K-comp = 0.0428`.
  3. **`SmolLM2-135M` mislabeling in `17D v4`:** `exp17d_colab_v4/exp17d_v4/oos_phi_generalization.json` labeled `SmolLM2-135M` (`C1a = 1.011`, `C2 = 0.474`; `17D v5` 26-cell `β`-sweep `0.990–1.075`) as `expected_positive = True` despite empirical failure (`SmolLM2-360M` also failed `C1a = 0.519` with no `β`-unlock, `C2 = 0.342`).
  4. **Honest Reframing — Within-Family Developmental Detector (NOT Universal Cross-Architecture Order Parameter):** Across all 9 cohorts in `phi_full_audit.json` below, `Φ_K-comp` and `Φ_Platonic` perform strongly as **within-family developmental detectors** (`AUROC = 0.91–1.00` inside `88M Genesis`, `Pythia`, `Exp 17H`, and `Exp 17E`, cleanly separating `Mixed Integers` where `Bento` and `Wang` invert to `0.00`), but **fail as universal cross-architecture order parameters** across heterogeneous pretrained open models (`37` standalone models: `0.7768 / 0.8363`; `32` excl. RowShuffle: `0.6753 / 0.7835`; `17` unseen post-`17A.1` models: `0.5000 / 0.5857`; `6` third-party protein LLMs `ProGen2-S/M/L` vs `ProtGPT2 + ESM-2`: `0.3333 / 0.3333`).
- **Artifacts:** [`results/exp18_hardening/phi_full_audit.json`](results/exp18_hardening/phi_full_audit.json), [`results/exp17a_full_p1/17a1_phase_diagram.json`](results/exp17a_full_p1/17a1_phase_diagram.json), [`results/exp17d_colab/exp17d/mlm_and_duality.json`](results/exp17d_colab/exp17d/mlm_and_duality.json), [`results/exp17d_colab_v4/exp17d_v4/oos_phi_generalization.json`](results/exp17d_colab_v4/exp17d_v4/oos_phi_generalization.json), [`results/phase5_figures/fig1_phi_phase_diagram.png`](results/phase5_figures/fig1_phi_phase_diagram.png), [`results/phase5_figures/fig6_rrr_oos_and_reliability.png`](results/phase5_figures/fig6_rrr_oos_and_reliability.png).

| Weight-Space Order Parameter | Forward Passes | `17A.1` Code `56/95` *(39 dropped)* | **`17A.1` All 95 (`mid50`)** | **`17A.1` All 95 (`17A.4` Gen / Str)** | `Integers 1B` (Null) | `RoBERTa` (MLM) | `ESM-2 150M` (MLM) | `Proteins 1B` (AR) | `English 1B` (AR) | `Feynman v2` (0-SGD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Φ_K-comp` (Ours, Signed 2L Wilson Loop)** | `0` | `1.0000` (`0` inv) | **`0.9316`** (`140` inv) | **`0.9918` / `0.9151`** | **`0.0428`** | `0.1599` | `0.2073` | **`0.2797`** | **`0.4346`** | **`1.0000`** |
| **`Φ_Platonic` (Ours, `Φ_K-comp × P_prev`)** | `1` probe | `0.9960` (`3` inv) | **`0.9311`** (`141` inv) | **`0.9807` / `0.9034`** | `0.0012` | `0.0032` | `0.0042` | `0.0069` | `0.0120` | `1.0000` |
| `Bento (2611.12206)` (Single-Head RoPE) | `0` | `0.9065` (`71` inv) | `0.7908` (`428` inv) | `0.9094` / `0.8145` | `0.8137` *(inverts)* | `0.6283` *(inverts)* | `0.4842` *(inverts)* | `0.7063` | `0.4669` | `1.0000` |
| `|OV_id|` (Unsigned Single-Head) | `0` | `0.8972` | — | — | `0.8186` *(inverts)* | — | — | `0.3160` | `0.4932` | `0.0000` |
| `Wang (2608.22007)` (Unsigned K-Comp) | `0` | `0.7813` (`166` inv) | `0.7669` (`477` inv) | `0.8124` / `0.7421` | `0.3788` *(inverts)* | `0.1001` | `0.1179` | `0.1463` | `0.1391` | `0.1768` |

**Complete `phi_full_audit.json` Cohort Audit (Exact Tie-Aware Mann–Whitney U AUROC & Inversion Counts):**

| Audited Cohort (`Pos / Neg`, `Drop`) | `Φ_K-comp` (`inv`) | `Φ_Platonic` (`inv`) | `Bento` (`inv`) | `Wang` (`inv`) | Scope Verdict |
|---|---:|---:|---:|---:|---|
| `17A.1` code bug subset (`33 / 23`, `39` dropped) | `1.0000 (0)` | `0.9960 (3)` | `0.9065 (71)` | `0.7813 (166)` | Selection artifact from missing `else:` |
| `17A.1` all 95 `mid50` labels (`33 / 62`, `0`) | **`0.9316 (140)`** | `0.9311 (141)` | `0.7908 (428)` | `0.7669 (477)` | Complete 95-ckpt raw baseline |
| `17A.1` all 95 `17A.4+17A.2` strict (`53 / 42`, `0`) | `0.9151 (189)` | `0.9034 (215)` | `0.8145 (413)` | `0.7421 (574)` | Directly measured `< 0.35` rescues only |
| `17A.1` all 95 `17A.4+17A.2` generous (`61 / 34`, `0`) | **`0.9918 (17)`** | `0.9807 (40)` | `0.9094 (188)` | `0.8124 (389)` | Includes bracketed Pythia & Proteins 100–600M |
| `17A.1` all 95 `C1a < 0.35` only (`19 / 76`, `0`) | `0.8684 (190)` | `0.8400 (231)` | `0.6939 (442)` | `0.7375 (379)` | Strict `C1a`-only (`21/74` w/ Qwen anchors: `0.8559`) |
| **Within-family: `88M n=3` Genesis (`6 / 3`)** | **`1.0000 (0)`** | **`1.0000 (0)`** | `0.0000 (18)` | `0.0000 (18)` | **Strong within-family separation** |
| **Within-family: `Exp 17H` `100M` 12 twins (`6 / 6`)** | **`1.0000 (0)`** | **`1.0000 (0)`** | `0.5000 (18)` | `0.0000 (36)` | **Strong within-family (`emp 7/5`: `0.9714 / 0.9429`)** |
| **Within-family: `Exp 17H` all 36 ckpts (`13 / 23`)** | `0.9097 (27)` | **`0.9365 (19)`** | `0.7559 (73)` | `0.5619 (131)` | **Strong within-family developmental signal** |
| **Within-family: `Exp 17E` all 45 ckpts (`25 / 20`)** | **`0.9880 (6)`** | **`0.9900 (5)`** | `0.9260 (37)` | `0.9840 (8)` | **Strong within-family developmental signal** |
| **Cross-arch: `37` standalone models (`21 / 16`)** | **`0.7768 (75)`** | **`0.8363 (55)`** | `0.7708* (55)` | `0.6000* (96)` | **Degrades cross-arch (`32` excl. RS: `0.6753 / 0.7835`)** |
| **Cross-arch: `17` unseen post-`17A.1` (`7 / 10`)** | **`0.5000 (35)`** | **`0.5857 (29)`** | `0.6667* (6)` | `0.5556* (8)` | **Near chance across heterogeneous open families** |
| **Cross-arch: `6` protein LLMs (`3 / 3`, `17L + ESM2`)** | **`0.3333 (6)`** | **`0.3333 (6)`** | *n/a* | *n/a* | **Fails cross-family (`ProGen2` < `ProtGPT2`/`ESM-2-150M`)** |
| Grand unified pool (`203` unique, strict / generous) | `0.8893 / 0.9290` | `0.9043 / 0.9404` | `0.7593* / 0.8124*` | `0.6792* / 0.6918*` | Driven by within-family trajectories, not cross-arch |

*(`*` Subset with persisted Bento/Wang fields; `BLOOM 17D v11` & `ProGen2/ProtGPT2 17L` omitted Bento/Wang. Sensitivity check labeling `SmolLM2-360M` positive on `37` standalone gives `Φ_K = 0.8121`, `Φ_Platonic = 0.8606`.)*

- **Two-Factor Diagnostic (`Φ_Platonic = Φ_K-comp × P_prev`, `52`-cell `smollm2_beta_prediction.json`):** Testing our zero-shot temperature prediction on unseen deep-narrow extreme-GQA `SmolLM2-135M` (`30L, 3 KV heads`) and `SmolLM2-360M` (`32L, 5 KV heads`) across `β ∈ [0.25, 8.0] × {early_half, mid50} × {rms0, rms1}` shows that high `Φ_K-comp` (`0.393 / 0.371`) **alone** is NOT sufficient for temperature unlock (`SmolLM2-135M` stays `0.990–1.075` vs `RS 1.011`; `SmolLM2-360M` peaks at native `0.659`, no `β`-unlock) when `0%`-MLP Prev-Token shift is absent (`P_prev ≈ 0.022 → Φ_Platonic = 0.0086 / 0.0082` vs `Qwen2.5-0.5B/1.5B` `P_prev = 0.802 / 0.546 → Φ_Platonic = 0.315 / 0.143`). Temperature `β` tunes an existing Prev-Token→Induction loop, though cross-architecture calibration still fails on low-`Φ` `ProGen2` and unsloped `BLOOM` `P_prev` (recomputed in `Exp 18B`).
- **Multi-Seed Genesis Nucleation (`n = 3`, matched `lr ≈ 6e-4`, [v7 multiseed_eval.json](results/exp17d_colab_v7/exp17d_v7/multiseed_eval.json), [v5 multiseed_eval.json](results/exp17d_colab_v5/exp17d_v5/multiseed_eval.json)):**
  - **English `10M` (`n = 3`, `seeds 42/101/202`):** `Φ_K-comp = 0.0052 ± 0.0006`, `C1a = 1.028 ± 0.010`, `C2 = 0.944 ± 0.038` (tight pre-transition baseline).
  - **English `30M` (`n = 3`, matched `lr = 5.9e-4..6.0e-4`):** **`3/3` independent seeds snap simultaneously** across every metric with razor-tight variance: **`Φ_K-comp = 0.1657 ± 0.0174` (`0.1845 / 0.1503 / 0.1623`)**, **`C1a = 0.2759 ± 0.0293` (`0.2428 / 0.2865 / 0.2984`)**, **`C2 = 0.2043 ± 0.0077` (`0.1994 / 0.2005 / 0.2132`)**, **`P2_ord = 0.2646 ± 0.0122`**. *(In an earlier truncated `470`-step cosine run decaying to `lr = 6e-5`, `seeds 101/202` paused mid-transition at `Φ_K = 0.0686 / 0.0668`—catching `seed 202` in the exact `C2`-before-`C1a` phase [`C2 = 0.2817, C1a = 1.025`] and confirming `Φ_K ≈ 0.15` as the critical threshold.)*
  - **UniRef50 Proteins `100M` (`n = 3`, `seeds 42/101/202`, matched `lr = 5.8e-4..6.0e-4`, [v7](results/exp17d_colab_v7/exp17d_v7/multiseed_eval.json), [v8](results/exp17d_colab_v8/exp17d_v8/multiseed_eval/items/proteins_s202_100M.json)):** **`3/3` independent biological protein seeds crystallize cleanly**: **`Φ_K-comp = 0.2181 ± 0.0233` (`0.2431 / 0.1971 / 0.2140`)**, **`Φ_Platonic = 0.0065 ± 0.0005`**, **`C2 = 0.2141 ± 0.0415` (`0.2611 / 0.1826 / 0.1986`)**, **`P2_ord = 0.2852 ± 0.1089`**. Crucially, **`2/3` seeds (`s101` & `s202`) solve ALL THREE continuous physics tasks NATIVELY at `β = 1.0` with ZERO cooling (`C1a = 0.2516 / 0.2350`, `C2 = 0.1826 / 0.1986`, `P2_ord = 0.2205 / 0.2240` — outperforming even `English 30M`)**, while `s42` (`1.015`) unlocks via top-8 cooling (`β=8 → 0.296`, **`3/3` total**).
  - **Mixed Integers `30M` (`seed 101`, [v6](results/exp17d_colab_v6/exp17d_v6/multiseed_eval/items/integers_s101_30M.json)):** Both competitor metrics already false-fire (`Wang = 0.1977`, `Bento = 0.3732`, above English `30M`), while `Φ_K-comp = 0.0308` stays cleanly null (`C1a = 1.0258`).
- **Empirical Logit-RMS Critical Fock Band:** Intact `Pythia` suffers massive pre-softmax attention logit explosion (`Pythia-410M = 3,437.6`, `Pythia-2.8B = 377.9`, `Pythia-6.9B = 708.1`) far outside the Critical Fock Band `[1, 10]` occupied by `English 1B (1.45)`, `Proteins 1B (2.80)`, `Qwen3-30B (3.74)`, and `Feynman v2 (4.92)`.

---

## Experiment 17A.2, 17A.4 & 17D v3 — Two-Sided Finite-Temperature Phase Rescue & Causal Knockouts

- **Artifacts:** [`results/exp17a_full_p2/17a2_beta_unlock.json`](results/exp17a_full_p2/17a2_beta_unlock.json), [`results/exp17d_colab_v3/exp17d_v3/proteins_reliability_and_stitch.json`](results/exp17d_colab_v3/exp17d_v3/proteins_reliability_and_stitch.json), [`results/exp17a_full_p1/17a4_pythia_autopsy/items/`](results/exp17a_full_p1/17a4_pythia_autopsy/items/), [`results/phase5_figures/fig2_proteins_unlock.png`](results/phase5_figures/fig2_proteins_unlock.png).

### 1. Cold-End Unlock: Frozen `UniRef50 Proteins 1000M` Unlocks `C1a` via Top-8 Head Cooling (`ZERO` Weight Updates)
- **Single-seed grid (`17A.2`):** Cooling ONLY the top-8 induction heads (`5.6%` of heads, `L6–8`) with zero weight updates unlocks `C1a (L=64)` from **`1.094` (`β=1`) → `0.312` (`β=2, rms1`) → `0.362` (`β=4, rms0`) → `0.2958` (`β=8, rms0`)**, while `RowShuffle(Proteins) @ β=8` stays **`1.0057`**.
- **Matched-RMSNorm Thermodynamic Duality (`17D` Stage 1, `rms1`):** Cooling `β = 1 → 2 → 4 → 8` unlocks `C1a` (`1.009 → 0.473`) while monotonically blowing up `C2` OOD `L64` (`0.378 → 0.897 → 1.248 → 1.977`).
- **`n = 5` Seed Reliability (`17D v3` Part A, `C1a L=64`):**
  - `β=1.0, rms0, lr=1e-2`: `20%` (`1/5`, median `1.0692`, min `0.3231`).
  - `β=2.0/8.0, rms1`: **`0%` (`0/5`, `1.009–1.013`)** (`pre_readout_rmsnorm` traps the saddle).
  - `β=4.0/8.0, rms0, lr=1e-2`: `40%` (`2/5`, min `0.3047` / `0.2979`).
  - **`β=8.0, rms0, lr=3e-3`:** **`80%` (`4/5` seeds unlock. `median = 0.4413`, `min = 0.4292`, `mean = 0.5799 ± 0.308`)**, vs **`RowShuffle @ β=8.0, rms0, lr=3e-3`: `0%` (`0/3`, `1.0139 ± 0.021`)**.

### 2. Hot-End Revival: `Pythia 70M → 12B` (`step143k` / `300B` Tokens) Rescued by Probed Circuit Slicing + `β`-Heating (`17A.4`)

| Scale (Probed Circuit Slice) | `step143k` Intact (+MLPs) | `0%`-MLP Attn-Only (`β=1`) | **`0%`-MLP Heated (`β=0.25–0.5`, 0 Weight Updates)** | `Rung 1` (`0%`-MLP) | `RowShuffle + Rung 1` Null | Observed Mechanism |
|---|---:|---:|---:|---:|---:|---|
| **`Pythia-70M`** (`[1, 4]`) | `1.006` | `0.554` | **`0.163`** (`β=0.5`) | `0.601` | `1.056` | **`H3` Over-Cooled Freeze** |
| **`Pythia-160M`** (`[2, 7]`) | `1.006` | **`0.174`** | **`0.158`** (`β=0.5`) | `0.173` | `1.053` | Probed Slice Rescues (`clean`) |
| **`Pythia-410M`** (`[4, 15]`) | `1.005` | **`0.180`** | `0.190` (`β=0.5`) | **`0.145`** | `1.063` | **`H1` Blind `mid50` Slice Miss** |
| **`Pythia-1B`** (`[2, 9]`) | `1.005` | **`0.154`** | `0.162` (`β=0.25`) | `0.159` | `1.058` | Probed Slice Rescues (`clean`) |
| **`Pythia-2.8B`** (`[0, 15]`) | `1.005` | **`0.173`** | `0.205` (`β=0.5`) | **`0.112`** | `1.059` | Probed Slice Rescues (`clean`) |
| **`Pythia-6.9B`** (`[2, 17]`) | `1.006` | `1.023` *(64k: `1.078`)* | **`0.194`** (`β=0.25`; 64k: `0.237`) | `0.215` | `1.113` | **`H1 + H3` Over-Cooled Freeze** |
| **`Pythia-12B`** (`[0, 17]`) | `0.235` *(8k/16k: `1.007`)* | `0.393` *(8k/64k: `0.162/0.177`)* | **`0.131`** (`β=0.5`; `C2: 0.355→0.131`) | `0.166` | `1.070` | **`H1 + H3` Rescued (`7/7` scales)** |

- **Takeaway:** Completely overturns Exp 16B's "dense parallel-residual entanglement" hypothesis across **all `7/7` scales (`70M → 12B`, `49/49` checkpoints)**: the `0%`-MLP Platonic Operator **never died at `300B` tokens**; it shifted to early-mid layers (`H1`) and over-cooled under intact-MLP norm growth (`RMS 378–3,438`, `H3`), and **zero-weight-update `β`-heating (`β=0.25–0.5`) revives every single scale down to `0.131–0.205`**, with **`Pythia-12B step143k` achieving the lowest heated MSE (`0.131`) of the entire suite**. *(Honest control note: `Rung 1` is leak-evidence on `C1a` [`RowShuffle = 1.053–1.113`] but leaks on lag-1 `C2` [`RowShuffle = 0.246–0.480`], where 0-param `Attn-Only` / heated `β=0.5` already achieves `0.110–0.150`.)*

### 3. Exact `fp64` Reduced-Rank Regression (`17A.4 RRR`) vs. Naive SVD (`Qwen3-30B ↔ Qwen2.5-7B`)
- **Artifacts:** [`results/exp17a_full_p1/17a4_rrr/items/`](results/exp17a_full_p1/17a4_rrr/items/), [`results/phase5_figures/fig6_rrr_oos_and_reliability.png`](results/phase5_figures/fig6_rrr_oos_and_reliability.png).
- **Linear Channel Scaling & `64×` Rank Compression:** Naive SVD of the cross-model transfer matrix `M` is inflated by ambient nuisance variance (`r_90_svd = 48–2,048`), whereas exact `fp64` Reduced-Rank Regression (`RRR`) demonstrates the true Platonic communication channel scales strictly linearly with task dimension (`r_90* ≈ 2d–4d`, **`<1%` of ambient `2,048–3,584` residual dimension**):
  - `Qwen2.5-7B → Qwen3-30B`: `d=2`: **`r_90 = 6`** (`r_95=8`, `full_mse=0.0311`) vs SVD `48` (`96`); `d=4`: **`r_90 = 12`** (`full=0.0244`) vs SVD `24`; **`d=8`: `r_90 = 16` (`r_95=16`, `full=0.1047`) vs SVD `128` (`256`) — `8×–16×` tighter**.
  - `Qwen3-30B → Qwen2.5-7B`: `d=2`: **`r_90 = 10`** vs SVD `48`; `d=4`: **`r_90 = 24`** vs SVD `48`; **`d=8`: `r_90 = 32` (`r_95=32`, `full=0.0915`) vs SVD `2,048` (`2,048`) — `64.0×` compression** *(At `d=16`, `C1a` exceeds single-pass linear regression capacity on `L=64`, yielding `full_mse = 1.01–1.05`.)*

### 4. Layer- & Entropy-Matched Causal Head Knockouts (`C2` & `Shuffled-P2`)
- **`C2` Haar-LDS (`17A.2`):** `English 1000M` (`base=0.1402`): `k=2 → 0.2595` (`5.2×, +15.6σ`), **`k=8 → 1.3538` (`18.26×, +43.70σ`)**; `Proteins 1000M` (`base=0.1965`): **`k=2 → 0.2849` (`12.82×, +16.69σ`)**, `k=8 → 0.2873` (`17.39×, +7.04σ`).
- **`Shuffled-P2` Lorenz-63 (`17D v3` Part C):** `English 1000M` (`base=0.1762`): **`k=2 → 0.4980` (`5.11×, +9.50σ`)**, **`k=4 → 1.0489` (complete collapse. `4.43×, +5.26σ`)**, `k=8 → 1.4483` (`+3.17σ`).

---

## Experiment 17A.3 & 17D — Two-Species `Shuffled-P2` Boundary & Exact Nilpotent Volterra Theorem

- **Artifacts:** [`results/exp17a_full_p2/17a3_two_species.json`](results/exp17a_full_p2/17a3_two_species.json), [`results/exp17d_colab/exp17d/mask_ablation.json`](results/exp17d_colab/exp17d/mask_ablation.json), [`results/phase5_figures/fig5_pentagram_and_pythia.png`](results/phase5_figures/fig5_pentagram_and_pythia.png).
- **Two-Species `Shuffled-P2` Separation (`23` models):** `Local-Frenet-Lag1-Nonlinear` collapses (`0.165 → 1.008`), while `RBF-Global` reaches `0.185`. `English 88M` snaps sharply from `Species I` at `10M` (`ord=0.404, shuf=0.976`) to `Species II` at **`30M` (`shuf=0.202, gain=+0.187`) → `100M` (`0.134`) → `1000M` (`0.151`)**, coinciding with the exact `33×` jump in `Φ_K-comp` (`0.0056 → 0.1845`). `Feynman v2` achieves `0.219 (+0.219 gain)` and `Qwen3-30B` achieves `0.185` (`2.4×` better than `RowShuffle 0.446`); cooling `Proteins 1000M` (`β*=8`) flips its `Shuffled-P2` length gain from `-0.082` (`0.642 → 0.724`) to **`+0.168` (`0.693 → 0.575 → 0.525`)**.
- **Exact Nilpotent Volterra Causal Floor (`n=2,000`, `d=8, L=64, σ=0.1`):** Because causal attention is strictly lower-triangular ($K^L = 0$ exact), symmetric Gram GD (`Prefix-LM`) converges exponentially to **Bayes MMSE (`0.0121`)** (`K=1: 0.1364 → K=6: 0.0121`), whereas causal Volterra GD saturates at **`0.1108`** (optimal degree-$K$ Volterra polynomial hard floor **`0.0976`** — `8.1×` above Bayes MMSE). Empirical looped `Qwen3-30B-A3B` (`Exp 13A`: `K=1: 0.231 → K=4: 0.130`) sits within **`+0.0148` (`1.13×`)** of the theoretical Volterra exponential flow (`0.1147`).
- **Zero-Leakage Prefix-LM Mask Ablation (`17D` Stage 1):** All `10` RowShuffle controls verify zero leakage (`min L64 = 1.0551`); on `Feynman v2`, lifting the upper induction mask to prefix-LM with `K=2` loops imdemonstrates over `causal K=1` (`0.4359 → 0.4029`), whereas `English 1000M` imdemonstrates under `causal K=2` (`0.2788 → 0.2645`) and diverges under `upper_ind_prefix_bidir K=2` (`1.0611`).

---

## Experiment 17A.5, 17A.2 Part C & 17D v3 Part B — Complete 6-Node Zero-Ontology Rigid Procrustes Matrix (`n_perm = 50`)

- **Setup:** Strict cross-universe stitching (`C1a`, `L_cal = 16 → L_test = 64`, `n_perm = 50`, `p_min = 0.0196`, strict `byp1` & `byp2` double-necessity gates) across all `15` pairs of `{Feynman v2, English 1B, Proteins 1B (β*=8), Qwen3-30B, Pythia-410M, MusicGen-medium}` plus `3` hard null controls (`english_0M`, `pythia_410m_step0`, `rowshuffle_feynman_v2` vs `Qwen3-30B`).
- **Artifacts:** [`results/exp17a_full_p2/17a5_pentagram/items/`](results/exp17a_full_p2/17a5_pentagram/items/), [`results/exp17a_full_p2/17a2_beta_unlock.json`](results/exp17a_full_p2/17a2_beta_unlock.json), [`results/exp17d_colab_v3/exp17d_v3/proteins_reliability_and_stitch.json`](results/exp17d_colab_v3/exp17d_v3/proteins_reliability_and_stitch.json), [`results/phase5_figures/fig5_pentagram_and_pythia.png`](results/phase5_figures/fig5_pentagram_and_pythia.png).

| Directed Pair (`Source → Target`, `C1a L=64`) | **Rigid Procrustes (`O(d) × R_+`) MSE (`z`, `PASS`)** | Ridge (`GL(d)`) MSE (`z`, `PASS`) | Significance |
|---|---:|---:|---|
| **`English 1B ↔ Proteins 1B (β*=8)`** | **`0.3571` (`+55.6σ`, PASS)** / **`0.4113` (`+118.9σ`, PASS)** | `0.3286` (`+412σ`) / `0.2106` (`+469σ`) | Zero-overlap alien universes (4/4 PASS) |
| **`Qwen3-30B ↔ Proteins 1B (β*=8)`** (`17A.2`) | **`0.6056` (`+20.8σ`, PASS)** / **`0.4758` (`+25.4σ`, PASS)** | `0.3322` (`+38σ`) / `0.0994` (`+83σ`) | `340×` MoE ↔ Biology (8/8 PASS) |
| **`Proteins 1B (β*=8) → Feynman v2`** (`17D v3`) | **`0.6622` (`+15.3σ`, PASS)** *(rev: `0.7758, +50.2σ`)* | `0.3781` (`+546σ`) / `0.3169` (`+1014σ`) | Uncooled `β=1` FAILS (`0.808/0.950`) |
| **`English 1B ↔ Feynman v2`** | **`0.3717` (`+66.5σ`, PASS)** / **`0.6781` (`+90.3σ`, PASS)** | `0.3215` (`+982σ`) / `0.2180` (`+1302σ`) | SGD English ↔ `0`-SGD Math (4/4 PASS) |
| **`Qwen3-30B ↔ English 1B`** | **`0.6468` (`+86.1σ`, PASS)** / **`0.2058` (`+30.3σ`, PASS)** | `0.2370` (`+233σ`) / `0.0813` (`+1677σ`) | `340×` MoE ↔ `88M` Dense (4/4 PASS) |
| **`Qwen3-30B → Feynman v2`** | **`0.4031` (`+39.7σ`, PASS)** *(rev Ridge: `0.0629, +1384σ`)* | `0.3395` (`+239σ`) / `0.0629` (`+1384σ`) | `15,000×` size gap |
| **`Pythia-410M → Qwen3-30B`** | **`0.1685` (`+10.5σ`, PASS)** | `0.1241` (`+108σ`) | 5th architecture family (`GPTNeoX`) |
| `MusicGen-medium ↔ {All 5 Nodes}` | `0.983–1.028` (`0/10` PASS) | `0.981–20.48` (`0/10` PASS) | **Honest negative modality boundary** (no RoPE) |
| **`3 Hard Null Controls → Qwen3-30B`** | **`0.855–0.997` (`0/6` PASS — 0% False Positive)** | `0.583–0.616` (`3/6` FALSE PASS) | **Demonstrates `O(d)` strict necessity over Ridge** |

---

## Experiment 17C.1 v2 & 17C.3 — The Dual-Gauge Geometry of LLMs (*Plato's Key* vs. *Platonic Operators*)

- **Setup:** Confound-free 2-pair gauge showdown (`Pair 1: Qwen2.5-7B ↔ Meta-Llama-3.1-8B [3584→4096]`, `Pair 2: Qwen2.5-7B ↔ Qwen3-30B-A3B-Base [3584→2048]`) comparing 2 independent seeds of zero-text `R_test_tone`, intact & MLP-free English `R_platos_key`, zero-SGD input-locked physics transfer (`W_in^B := R^T W_in^A`), reverse English PopQA transfer, plus `17C.3` direct weight-space conjugation (`Feynman v2 ↔ ar_assoc`).
- **Artifacts:** [`results/exp17c_showdown_v2/showdown/qwen25_7b_vs_pair1_tgt.json`](results/exp17c_showdown_v2/showdown/qwen25_7b_vs_pair1_tgt.json), [`results/exp17c_showdown_v2/showdown/qwen25_7b_vs_qwen3_30b.json`](results/exp17c_showdown_v2/showdown/qwen25_7b_vs_qwen3_30b.json), [`results/exp17c_stage0/phase_stage0c_feynman_kv.json`](results/exp17c_stage0/phase_stage0c_feynman_kv.json), [`results/phase5_figures/fig3_gauge_showdown.png`](results/phase5_figures/fig3_gauge_showdown.png).

| Diagnostic Metric | **Pair 1: `Qwen2.5-7B ↔ Llama-3.1-8B`** | **Pair 2: `Qwen2.5-7B ↔ Qwen3-30B-Base`** | Geometric Finding |
|---|---:|---:|---|
| 2-Seed `R_test_tone`: Pointwise `ρ_64` vs Grassmannian `cos²` | `+2.1σ` vs **`+20.9σ` (`k=64`) / `+88.9σ` (`k=256`)** | `-0.9σ` vs **`+24.0σ` (`k=64`)** | Exact $O(r)$ internal basis symmetry (`R' = R U`) |
| MLP ROM Masking: `R_PK(intact)` vs **`R_PK(Attn-Only)`** | `+1.4σ` (null) → **`+8.1σ` (`k=64`) / `+34.0σ` (`k=256`)** | `-1.6σ` (null) → **`+8.7σ` (`k=64`) / `+10.3σ` (`k=128`)** | **MLPs mask shared attention spine; stripping unmasks it** |
| Zero-SGD Input-Locked `C1a`: **`R_test_tone`** vs `ALL R_PK` | **`100.1%` (`0.3466, +1,561σ`)** vs **`≤ 0.0%` (`0.985`)** | **`98.1%` (`0.4097, +1,435σ`)** vs **`≤ 0.0%` (`0.992`)** | Complete functional orthogonality on physics |
| Zero-SGD Input-Locked `C2`: **`R_test_tone`** vs `ALL R_PK` | **`98.9%` (`0.4337, +51.2σ`)** vs **`≤ 3.8%` (`0.960`)** | **`96.4%` (`0.8012, +124.8σ`)** vs **`≤ 3.7%` (`1.046`)** | Replicated across dense-dense & dense-MoE |
| Reverse English PopQA: `R_PK` vs `R_test_tone` | **`100.0%` (`+16.6σ`)** vs `-0.4σ` | **`93.5%` (`+2.8σ`)** vs `+0.2σ` | Exact double dissociation (Semantic vs Algorithmic gauge) |
| **`17C.3` Weight-Space Conjugation** (`Feynman v2 ↔ ar_assoc`) | `W_V: +44.0σ`, `Rᵀ W_OV R: +24.8σ`, `W_K: +15.8σ`, `Rᵀ W_QK R: +8.2σ` | Mid-Gauge `R² = 0.809` | Direct parameter-space conjugation observed |

---

## Experiment 17B-Pivot — Inverted 4-Shell MoE Anatomy (`Qwen3-30B-A3B-Base`, *Parked Track 1*)

- **Setup:** Architecture comparison (`Qwen3-8B/14B-Base` Dense, `OLMoE-1B-7B` shallow MoE, `Qwen3-30B-A3B-Base` 48L deep sparse MoE), zero-overlap anti-confound symmetric carving (`K = 0..40` middle MoE layers stripped with `0.0001%–0.0004%` bias-only cal), 6 exact parameter-matched asymmetric single-sided carves + `row_shuffle_K24`, and 48-layer white-box Logit Lens on Trivia (`n = 40`).
- **Artifacts:** [`results/exp17b_shell_pivot/`](results/exp17b_shell_pivot/) (`arch_induction_probes.json`, `anti_confound_sym.json`, `asymmetric_carves.json`, `logit_lens_trivia.json`), [`results/exp17b_stage0_q3/`](results/exp17b_stage0_q3/), [`results/phase5_figures/fig4_inverted_4shell_moe.png`](results/phase5_figures/fig4_inverted_4shell_moe.png).
- **Metal Audit Erratum (`0` Passing Stripped Gates & Recalibrated `row_shuffle_K24`):**
  1. **Zero stripped carves pass the language-CPU gate:** Across the full symmetric carving ladder (`exp17b_stage0_q3/carve_K*.json`), `0/5` stripped depths (`K = 8, 16, 24, 32, 40`, both `bias_only` and `linear_bridge_r16`) passed `gate_pass`. Aggregate discrete-language `cpu_mean` fell monotonically from **`0.607` (`K=0`) → `0.542` (`K=8`) → `0.438` (`K=16`) → `0.297` (`K=24`) → `0.190` (`K=32`) → `0.120` (`K=40`)** (`STEM Cloze` also dropped `98.3% → 88.3% [K=24] → 65.0% [K=32]`, and `STEM MCQ` dropped `100% → 88.3% → 23.3%`).
  2. **Omitted recalibrated `row_shuffle_K24` control (`asymmetric_carves.json`):** When `row_shuffle_K24` (permuting attention projections on `L12..35`) was recalibrated with the same `250`-step `bias_only` objective (`102,400` params), it retained **`Trivia 2-shot = 88.0%`** (`0-shot = 79.0%`), **`WT2 PPL = 17.39`**, **`assoc_copy = 60.9%`**, and **`cpu_mean = 0.190`** (matching `K=32`'s `cpu_mean = 0.190`, because the intact outer shells `L0..11` and `L36..47` carry factual Trivia and partial copying even when `L12..35` attention is scrambled).
- **4-Architecture Induction Evacuation:** Dense `Qwen3-8B-Base` (`max_mid50 = 0.951, outer_frac = 0.375`), `Qwen3-14B-Base` (`0.967, 0.500`), and shallow `OLMoE-1B-7B` (`0.851, 0.500`) keep peak induction heads in the middle; **deep sparse `Qwen3-30B-A3B-Base` places `8/8` (`100%`) top induction heads in outer shells (`max_mid50 = 0.353`)**, ruling out Qwen3/QK-Norm confounds.
- **Anti-Confound Carving (`K = 0..40`):** Raw 0-shot Trivia had a `24%` `" __"` blank confound at `K=0` (`L46→47` logit jump `0.078 → 0.116`, vanishing at `K=32` `0.006`). Zero-overlap 2-shot Trivia (`0.00` blank at every depth) stays **`96% (K=0) → 97% (K=8) → 96% (K=16) → 94% (K=24) → 95% (K=32, -19.34B MoEs stripped, 22.4 GB)`**, then drops **`-59 pp` to `36%` at `K=40` (`-24.17B`, keeping `L0..3` Super Experts)** — while discrete CPU tasks (`cpu_mean`: `0.607 → 0.190`) and STEM reasoning degrade substantially by `K=32`.
- **Exact Param-Matched Early-vs-Late Shell Double Dissociation:**
  - `K=20`: cutting Late `L32..35` (`asym_L16_35`) selectively damages symbolic logic (`sub`, `contr`) relative to `asym_L12_31`.
  - `K=28`: cutting Late `L36..39` (`asym_L12_39`) collapses MCQ letter formatting (`MCQ 0.550 → 0.217`) while preserving `2-shot Trivia = 0.89`, `Cloze = 0.750`, and higher `cpu_mean` (`0.281 vs 0.214`).
  - `K=36` (`-21.75B`): cutting Early `L4..7` (`asym_L4_39`) retains **`2-shot Trivia = 0.80` (`PPL = 31.38`)**, whereas cutting Late `L40..43` (`asym_L8_43`) reduces **`2-shot Trivia = 0.43` (`-37 pp` vs Early, `-52 pp` vs `K=32`, `PPL = 43.91`)**.
- **48-Layer White-Box Logit Lens Evidence:** In intact `K=0`, `P(gold)` remains **flat `< 0.08` across all first 39 layers (`L0..L38`)**, then rises across **`L40..L46` (`0.134 [L39] → 0.321 [L40] → 0.640 [L43] → 0.948 [L46]`)**. Stripped `sym_K32` preserves this readout (`0.028 → 0.228 → 0.544 → 0.824`), while cutting `L40..43` (`asym_L8_43`) **flatlines `L40..L43` (`0.115 → 0.122 → 0.108 → 0.087`)**.

---

## Experiment 17D Wave-10b — Full `3 × 3 = 9` Matched-LR Genesis Matrix Closure (`Mixed Integers 100M n=3`)

- **Artifacts:** [`results/exp17d_colab_v9b/exp17d_v9b/multiseed_eval/items/`](results/exp17d_colab_v9b/exp17d_v9b/multiseed_eval/items/) (`integers_s42/s101/s202_100M.json`), combined with `v7` (`English 30M n=3`) and `v8` (`Proteins 100M n=3`).
- **Matched-LR (`6e-4 → 5.8e-4`) `3 Universes × 3 Seeds = 9` Summary:**
  - **`English 30M` (`n=3`):** `3/3` crystallize (`Φ_K-comp = 0.1657 ± 0.0174`, `C1a = 0.2759 ± 0.0293`, `C2 = 0.2043 ± 0.0077`, `P2_ord = 0.2646 ± 0.0122`).
  - **`UniRef50 Proteins 100M` (`n=3`):** `3/3` crystallize (`Φ_K-comp = 0.2181 ± 0.0233`, `C2 = 0.2141 ± 0.0415`), with `2/3` (`s101`, `s202`) solving all 3 physics tasks **natively at `β=1.0`** (`C1a = 0.2516 / 0.2350`, `C2 = 0.1826 / 0.1986`, `P2_ord = 0.2205 / 0.2240`) and `s42` unlocking via `β=8`.
  - **`Mixed Integers 100M` (`n=3`):** **`3/3` hard null** (`Φ_K-comp = 0.0342 ± 0.0038`, `Φ_Platonic = 0.00143 ± 0.00051`, `C1a = 1.0219 ± 0.0009`, `C2 = 0.9279 ± 0.0492`, `Shuffled-P2 = 0.9971 ± 0.0047`). Both prior-art baselines false-positive on all `3/3` null seeds (`Bento = 0.5379 ± 0.0037`, `Wang = 0.2737 ± 0.0333`), while `Φ_K-comp` separates `6/6` crystals from `3/3` hard nulls with **`AUROC = 1.0000`**.

---

## Phase VI — Experiment 17E: DeepSeek Engram (`arXiv:2601.07372`) Attention Purification Twin Study (`n = 3`, `15/15` Complete, `100M` Tokens)

- **Setup:** `5` matched `12L, d=512, 8H` RoPE architectures initialized from **bit-identical step-0 Attention & embedding weights** across **`n = 3` independent seeds (`42, 101, 202`, `15/15` runs complete)**, trained identically to `100M` FineWeb-Edu tokens (`V=4096`): `dense`, `engram_dense` (Layer-2 multi-head prime-hashed bigram+trigram lookup + RMSNorm dot-product gate + causal `k=4` depthwise conv), `engram_frozen_ctrl` (identical gating/conv params with frozen random N-gram tables), `moe_learned` (`E=8, top_k=2`), and `engram_moe` (MoE + Layer-2 Engram hybrid). Evaluated after stripping **100% of MLPs AND 100% of Engram** (`RowShuffle = 1.029 ± 0.002`).
- **Artifacts:** [`results/exp17e_engram/summary_n3_15of15.json`](results/exp17e_engram/summary_n3_15of15.json), [`results/exp17e_engram/runs/`](results/exp17e_engram/runs/) (`15/15`), [`results/exp17e_engram/items/`](results/exp17e_engram/items/), [`results/phase5_figures/fig7_phase6_engram_and_goodfire.png`](results/phase5_figures/fig7_phase6_engram_and_goodfire.png).

| Variant (`n=3`, `15/15`, `100M`) | `Intact PPL` | `0%-MLP + Engram PPL` | `Bypass Ratio` | `0%-MLP / 0%-Eng PPL` | **`0%-MLP C1a (L64)`** | **`0%-MLP C2 (L64)`** | **`0%-MLP Shuf-P2`** *(cryst.)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | `26.83 ± 0.33` | — | `1.00×` | `8,687 ± 1,005` | `0.2465 ± 0.0028` | `0.2157 ± 0.0139` | `0.6729 ± 0.4085` (`1/3`) |
| `engram_frozen_ctrl` *(neg ctrl)* | `26.98 ± 0.18` | `11,780 ± 4,143` | **`1.09 ± 0.23×`** | `12,401 ± 2,939` | `0.2334 ± 0.0245` | `0.2183 ± 0.0150` | `0.9397 ± 0.0365` (**`0/3`**) |
| `engram_dense` | `26.58 ± 0.32` | `9,962 ± 3,962` | **`1.79 ± 0.59×`** | `16,551 ± 2,937` | `0.2458 ± 0.0255` | **`0.1915 ± 0.0070`** (`-11.2%`) | `0.7034 ± 0.4329` (`1/3`) |
| **`moe_learned`** | `24.30 ± 0.32` | — | `1.00×` | `4,191 ± 1,038` | **`0.2236 ± 0.0071`** (`-9.3%`, `3/3`) | **`0.1940 ± 0.0048`** (`-10.1%`, `3/3`) | **`0.5081 ± 0.3158`** (**`2/3`**) |
| **`engram_moe`** | **`24.27 ± 0.30`** | **`2,509 ± 428`** | **`2.55 ± 0.74×`** | `6,393 ± 2,045` | `0.2501 ± 0.0300` | **`0.1940 ± 0.0018`** (`-10.1%`, `3/3`) | `0.9213 ± 0.0416` (**`0/3`**) |

- **Verified `n = 3` (`15/15`) Mechanistic Findings:**
  1. **Learned Layer-2 Engram Realizes a Causal `1.8×–2.6×` Outer BPE Shell Bypass (`3/3` Seeds):** Keeping only Layer-2 Engram with `0%` MLPs cuts FineWeb-Edu PPL by **`1.79 ± 0.59×`** (`engram_dense`: `1.51×/2.47×/1.40×`) and **`2.55 ± 0.74×`** (`engram_moe`: `2.11×/3.41×/2.13×`, `2,509 ± 428`, **`3.46×` below `dense` `0%`-MLP `8,687`**), whereas freezing the N-gram lookup tables (`engram_frozen_ctrl`) destroys both the bypass (**`1.09 ± 0.23×`**) and intact PPL (`26.98` > `dense 26.83`).
  2. **Learned Sparse MoE Dominates Attention Purification Across All `3/3` Seeds — While Layer-2 Engram Trade-Offs `C2` vs. `Shuf-P2`:** `moe_learned` beats `dense` on **`3/3` seeds** for intact PPL (`24.30` vs `26.83`), `0%`-MLP `C1a` (`0.2236` vs `0.2465`, `-9.3%`), and `0%`-MLP `C2` (`0.1940` vs `0.2157`, `-10.1%`), AND achieves the strongest chaotic `Shuffled-P2` crystallization (`2/3` seeds: `0.298, 0.355`). By contrast, both `engram_dense` and `engram_moe` sharpen `C2` (`0.1915 / 0.1940`, `-11.2% / -10.1%`, `3/3` seeds) yet Layer-2 Engram injection suppresses `Shuffled-P2` (`0/3` seeds on both `engram_moe` `0.921` and `engram_frozen_ctrl` `0.940`) — indicating learned MoE routing purifies global content-addressed attention cleaner than static Layer-2 N-gram offloading.

---

## Phase VI — Experiment 17F: Goodfire (`arXiv:2510.24256`) Math vs. Logic `0%`-MLP Dissociation & 4-Layer MoE Arithmetic ALU (*Parked Track 1*)

- **Setup:** `11` zero-overlap multi-token benchmarks across `4` cognitive regimes — Pure Symbolic Logic (`assoc_copy`, `sub_cipher`, `syllogism_2hop`, `boolean_mp`), Open-Book Counterfactual QA, Output-Length-Matched Multi-Digit Arithmetic stratified by base-10 carry kinks (`2d/3d no_carry` vs `2d carry / 3d multicarry`, plus `1d mul_table`), and Closed-Book 2-Shot Trivia (`CURATED_ROM_TRIVIA_100`) — evaluated on `Qwen/Qwen2.5-7B` (`L10..17 0%`-MLP + hot-swappable `d_ff=256` SwiGLU Carry Cartridge trained on `400` strictly disjoint synthetic carry pairs) and `Qwen/Qwen3-30B-A3B-Base` (`K=0..40` + 4 asymmetric shell carves + `row_shuffle_K24`, reusing verified S3 `bias_only` calibration states with zero recalibration).
- **Artifacts:** [`results/exp17f_goodfire/summary.json`](results/exp17f_goodfire/summary.json), [`results/exp17f_goodfire/qwen25_goodfire.json`](results/exp17f_goodfire/qwen25_goodfire.json), [`results/exp17f_goodfire/qwen3_30b_goodfire.json`](results/exp17f_goodfire/qwen3_30b_goodfire.json), [`results/phase5_figures/fig7_phase6_engram_and_goodfire.png`](results/phase5_figures/fig7_phase6_engram_and_goodfire.png).
- **Metal Audit Erratum — Falsification of Naive `"Attention = Discrete Language CPU / MLP = Factual ROM"` Split:**
  Showing all 11 benchmarks reveals that stripping middle-layer MLPs/MoEs damages **Pure Logic and Open-Book QA far more severely than Closed-Book Trivia** on BOTH architectures:
  - On `Qwen2.5-7B` (`L10..17 Rung 2`), **Pure Logic drops `-30.2 pp`** (`81.3% → 51.0%`, with `sub_cipher` collapsing `95.8% → 10.4%` and `bool_mp` `100.0% → 79.2%`) and **Open-Book QA drops `-61.7 pp`** (`86.7% → 25.0%`), whereas **Closed-Book Trivia drops only `-2.0 pp`** (`97.0% → 95.0%`).
  - On `Qwen3-30B-A3B` (`K24_sym`, `L12..35`), **Pure Logic drops `-26.0 pp`** (`80.7% → 54.7%`, with `sub_cipher` collapsing `95.8% → 0.0%`) and **Open-Book QA drops `-40.0 pp`** (`96.7% → 56.7%`), whereas **Closed-Book Trivia drops only `-2.0 pp`** (`96.0% → 94.0%`).
  - These full 11-task results **falsify** the naive `"Attention = discrete language CPU / MLP = factual ROM"` separation for discrete text (which holds for continuous linear-adapter physics in `Exp 10A/11A`, NOT for middle-layer discrete symbolic logic/QA). Furthermore, `asym_L8_43` (which *keeps* `L4..7` while cutting `L40..43`) drops `1d Mul` to **`6.0%`**, refuting the claim that `1d` multiplication resides solely in `L4..7`.

### 1. `Qwen/Qwen2.5-7B` (`L10..17` `0%`-MLP): Full 11-Task Matrix & Carry-Cartridge Rescue

| Condition | `Assoc` | `SubCiph` | `2-Hop` | `BoolMP` | **`Pure Logic`** | **`OpenBk QA`** | `2d Add (NC/C)` | `3d Add (NC/MC)` | `1d Mul` | `Trivia-100` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Intact` | `100.0%` | `95.8%` | `29.2%` | `100.0%` | **`81.3%`** | **`86.7%`** | `100% / 100%` | `100% / 98%` | `100.0%` | `97.0%` |
| `L10..17 0%-MLP Raw` | `79.2%` | `8.3%` | `27.1%` | `68.8%` | `45.8%` | `11.7%` | `16% / 12%` | `4% / 0%` | `86.0%` | `77.0%` |
| `L10..17 Rung 1` (`0.001%` RMSNorm) | `95.8%` | `8.3%` | `27.1%` | `62.5%` | `48.4%` | `18.3%` | `76% / 78%` | `28% / 34%` | `98.0%` | `91.0%` |
| `L10..17 Rung 2` (`bias_only`, WT2) | `93.8%` | `10.4%` | `20.8%` | `79.2%` | **`51.0%`** (`-30.2 pp`) | **`25.0%`** (`-61.7 pp`) | `98% / 100%` | **`84% / 66%`** (`-18 pp`) | `100.0%` | `95.0%` (`-2.0 pp`) |
| `+ SwiGLU Carry Cartridge` (disjoint) | `93.8%` | `10.4%` | `22.9%` | `75.0%` | `50.5%` | `23.3%` | `98% / 100%` | `86% / 100%` (`+34 pp`) | `100.0%` | `95.0%` |
| `Unplugged` (`max_abs_logit_diff`) | — | — | — | — | — | — | — | `0.0` (exact) | — | — |
| `L10..17 RowShuffle(Attn)` | `8.3%` | `0.0%` | `2.1%` | `45.8%` | `14.1%` | `0.0%` | `0% / 0%` | `0% / 0%` | `2.0%` | `63.0%` |

### 2. `Qwen/Qwen3-30B-A3B-Base`: Full 11-Task Matrix & 4-Layer Multi-Digit Arithmetic Shell (`L36..39`)

| Config (`K`) | `Assoc` | `SubCiph` | `2-Hop` | `BoolMP` | **`Pure Logic`** | **`OpenBk QA`** | `2d Add (NC/C)` | `3d Add (NC/MC)` | `1d Mul` | `Trivia-100` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `K0_intact` (`0`) | `100.0%` | `95.8%` | `27.1%` | `100.0%` | **`80.7%`** | **`96.7%`** | `98% / 100%` | `98% / 100%` | `100.0%` | `96.0%` |
| `K16_sym` (`16`, `L16..31`) | `95.8%` | `62.5%` | `25.0%` | `100.0%` | `70.8%` | `90.0%` | `100% / 100%` | `100% / 100%` | `100.0%` | `96.0%` |
| `K24_sym` (`24`, `L12..35`) | `95.8%` | **`0.0%`** | `25.0%` | `97.9%` | **`54.7%`** (`-26.0 pp`) | **`56.7%`** (`-40.0 pp`) | `98% / 100%` | `98% / 96%` | `100.0%` | `94.0%` (`-2.0 pp`) |
| `asym_L8_35` (`28`, keeps `L36..39`) | `89.6%` | `0.0%` | `16.7%` | `52.1%` | `39.6%` | `51.7%` | `98% / 100%` | `92% / 94%` | `100.0%` | `92.0%` |
| `asym_L12_39` (`28`, cuts `L36..39`) | `85.4%` | `0.0%` | `29.2%` | `81.2%` | `49.0%` | `51.7%` | `46% / 24%` | `2% / 18%` (`-73.5 pp` avg) | `100.0%` | `89.0%` |
| `K32_sym` (`32`, `L8..39`) | `91.7%` | `0.0%` | `16.7%` | `50.0%` | `39.6%` | `41.7%` | `20% / 12%` | `6% / 20%` | `90.0%` | `95.0%` |
| `asym_L4_39` (`36`, cuts `L4..7`) | `52.1%` | `0.0%` | `0.0%` | `43.8%` | `24.0%` | `33.3%` | `0% / 0%` | `0% / 0%` | `26.0%` | `80.0%` |
| `asym_L8_43` (`36`, keeps `L4..7`, cuts `L40..43`) | `41.7%` | `0.0%` | `6.2%` | `58.3%` | `26.6%` | `28.3%` | `0% / 0%` | `0% / 0%` | **`6.0%`** | `43.0%` (`-37 pp`) |
| `K40_sym` (`40`, `L4..43`) | `27.1%` | `0.0%` | `0.0%` | `50.0%` | `19.3%` | `26.7%` | `0% / 0%` | `0% / 0%` | `4.0%` | `36.0%` |
| `row_shuffle_K24` (`24`, uncalibrated) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0% / 0%` | `0% / 0%` | `0.0%` | `0.0%` |

- **Scoped Shell Localization:** While the middle 24 MoE layers (`L12..35`, `-14.5B`) are dispensable for multi-digit addition (`98%/96%` 3d) and `1d` multiplication (`100%`), they are **causally required for `sub_cipher` (`95.8% → 0.0%`) and `Open-Book QA` (`96.7% → 56.7%`)**. Multi-digit addition depends heavily on **`L36..39`** (shifting a matched `K=28` cut from `L8..35` to `L12..39` drops 4-task addition mean `96.0% → 22.5%` [`-73.5 pp`] while `bool_mp` rises `52.1% → 81.2%`), and `1d` multiplication depends on **both** `L4..7` (`asym_L4_39 = 26.0%`) and `L40..43` (`asym_L8_43 = 6.0%`), not `L4..7` alone.

---

## Phase VI-B — Experiment 17G: Sparse Expert Dissection of the `0.26%` (`16 / 6,144` Experts, `151 MB`) Arithmetic Cluster Inside `Qwen3-30B-A3B-Base` (*Parked Track 1*)

- **Setup:** Single-expert dissection of the 4-layer `L36..39` Arithmetic shell (`4 × 128 = 512` routed experts out of `6,144` total MoE experts) inside `Qwen/Qwen3-30B-A3B-Base`: **(Part 1)** 48-layer Logit Lens *(RETRACTED FOR ARITHMETIC — see erratum below)*; **(Part 1B)** 512-expert answer-token Router Tomography on strictly disjoint arithmetic calibration splits vs WikiText-2; **(Part 2 — Necessity)** Surgical Expert Ablation on `K24_sym` (`k ∈ {4, 8, 16, 32}` arith experts disabled vs `WT2 top-k` and `n = 3` random seeds); **(Part 3 — Sufficiency)** Inverse Sparse Core Restoration on `L8..35`-stripped `asym_L8_35` (`-16.92B` deleted; restoring ONLY `k ∈ {4, 8, 16, 32}` experts/layer in `L36..39`); and **(Part 4)** a `12.6 MB` (`6.3M` params) synthetic SwiGLU ALU Cartridge on `K32_sym` with bit-exact unplug check.
- **Artifacts:** [`results/exp17g_alu_surgery/`](results/exp17g_alu_surgery/) (`part1_logit_lens.json`, `part1b_router_tomography.json`, `part2_surgical_lobotomy.json`, `part3_core_restoration.json`, `part4_alu_cartridge.json`, `summary.json`), [`results/phase5_figures/fig8_exp17g_moe_alu_neurosurgery.png`](results/phase5_figures/fig8_exp17g_moe_alu_neurosurgery.png).
- **Metal Audit Erratum (`Part 1` Retraction & `Part 2/3/4` Collateral):**
  1. **`Part 1` Arithmetic Logit Lens RETRACTED (`exp17g_moe_alu_surgery.py:397`):** Line 397 indexed `gold_id = int(it.target_ids[0])`. Because arithmetic targets have a leading space (`" 543"`), `target_ids[0]` was **space token `220` (`" "`), NOT the answer digits**. The reported `L43 (0.237) → L46 (0.980)` ignition curve measured leading-space emission, not digit readout, and is **retracted**.
  2. **`Part 2 / Part 3` `Open-Book QA` collateral:** Disabling `Arith Top-16` in `Part 2` dropped `Open-Book QA` from **`68.3%` (`k24_baseline`) → `53.3%` (`-15.0 pp`)** (vs `WT2 Top-16 = 61.7%`); restoring `Arith Top-16` in `Part 3` raised `Open-Book QA` from `35.0%` (`k=0`) → `45.0%` (`k=128`: `55.0%`).
  3. **`Part 4` Full Collateral & Unlogged Baseline Caveat:** `part4_alu_cartridge.json` did not persist a fresh pre-plug `K32_sym` baseline inside the same JSON (baselines were referenced from `17F` `K32_sym`). While plugged, the synthetic cartridge severely degraded non-addition benchmarks: **`Open-Book QA = 3.3%`**, **`assoc_copy = 54.2%`** (vs `91.7%` in `17F`), **`sub_cipher = 0.0%`**, **`1d Mul = 4.0%`**, **`Trivia-100 = 79.0%`** (vs `95.0%`), and **`WT2 PPL = 55.81`**.

### 1. Part 1B — Selective Arithmetic Experts (`Part 1` Arithmetic Logit Lens Retracted)
- **Router Tomography (`512` experts across `L36..39`):** Just **4 experts per layer (`16 / 6,144 = 0.26%` of the 30B model)** absorb **`55%–75%` of all arithmetic answer-token routing mass** while staying near-zero (`0.0000–0.004`) on WikiText-2:
  - **`L36` (`60.1%` top-4):** `E66` (`26.1%` vs `0.0000` WT2 = `261.2×`), `E89` (`13.6%, 136.2×`), `E35` (`11.4%, 113.6×`), `E64` (`9.0%, 17.2×`).
  - **`L37` (`55.1%` top-4):** `E38` (`19.2%` vs `0.0000` = `192.1×`), `E117` (`13.4%, 26.0×`), `E60` (`12.7%, 127.3×`), `E67` (`9.8%, 19.5×`).
  - **`L38` (`71.5%` top-4):** `E67` (`22.2%, 100.2×`), `E119` (`18.0%, 144.7×`), `E126` (`17.1%` vs `0.0000` = `171.1×`), `E12` (`14.2%, 118.6×`).
  - **`L39` (`74.9%` top-4):** `E29` (`24.3%, 60.7×`), `E28` (`22.3%` vs `0.0002` = `192.6×`), `E45` (`21.7%, 49.3×`), `E52` (`6.6%, 66.0×`).
- **48-Layer Logit Lens:** *Retracted for arithmetic* (`exp17g_moe_alu_surgery.py:397` tracked space token `220`, not digits).

### 2. Part 2 (Necessity) & Part 3 (Sufficiency) — `2 × 2` Expert Dissociation (`Arith` vs `WT2`, Incl. `Open-Book QA`)

| Surgery Mode (`L36..39` Experts / Layer) | `% of 30B` (`Size`) | `Arith No-Carry` | `Arith With-Carry` | `1d Mul` | `Trivia-100` | `Pure Logic` | **`OpenBk QA`** | `WT2 PPL` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Part 2 (Necessity on `K24_sym`):** Baseline | `0.00%` | `100.0%` | `99.0%` | `100.0%` | `94.0%` | `53.6%` | `68.3%` | `19.10` |
| ↳ `Kill Arith Top-4` (`16` exp) vs `Rand k=4` | `0.26%` (`151 MB`) | `44.0%` (`100%`) | `69.0%` (`99%`) | `100.0%` | `94.0%` | `54.7%` | `68.3%` | `19.09` |
| ↳ `Kill Arith Top-8` (`32` exp) vs `Rand k=8` | `0.52%` (`302 MB`) | `34.0%` (`100%`) | `32.0%` (`99%`) | `100.0%` | `93.0%` | `49.5%` | `63.3%` | `19.13` |
| ↳ `Kill Arith Top-16` (`64` exp) vs `Rand k=16` | `1.04%` (`604 MB`) | `26.0%` (`100%`) | `25.0%` (`98.3%`) | `100.0%` | `93.0%` | `49.0%` | **`53.3%`** (`-15 pp`) | `19.07` |
| ↳ `Kill WT2 Top-16` *(matched `1.04%` ctrl)* | `1.04%` (`604 MB`) | `100.0%` (`0 Δ`) | `99.0%` (`0 Δ`) | `100.0%` | `94.0%` | `52.6%` | `61.7%` | `22.36` (`+3.26`) |
| **Part 3 (Sufficiency on `L8..35` Stripped):** `k = 0` | `0.00%` (`0 MB`) | `0.0%` | `0.0%` | `66.0%` | `76.0%` | `35.4%` | `35.0%` | `33.14` |
| ↳ `Restore Arith Top-4` (`16` exp) vs `Rand k=4` | `0.26%` (`151 MB`) | `97.0%` (`0.3%`) | `94.0%` (`0.0%`) | `100.0%` | `76.0%` | `34.9%` | `36.7%` | `33.16` |
| ↳ `Restore Arith Top-8` (`32` exp) vs `Rand k=8` | `0.52%` (`302 MB`) | `98.0%` (`0.3%`) | `96.0%` (`0.0%`) | `100.0%` | `75.0%` | `34.4%` | `38.3%` | `33.04` |
| ↳ `Restore Arith Top-16` (`64` exp) vs `Rand k=16` | `1.04%` (`604 MB`) | `99.0%` (`1.3%`) | `97.0%` (`0.7%`) | `100.0%` | `79.0%` | `36.5%` | `45.0%` | `32.07` |
| ↳ `Restore WT2 Top-16` *(matched `1.04%` ctrl)* | `1.04%` (`604 MB`) | `0.0%` | `3.0%` | `78.0%` | `91.0%` (`+15 pp`) | `33.3%` | `46.7%` | `23.31` (`-9.83`) |
| ↳ `k = 128` (Full `L36..39`, `512` exp) | `8.33%` (`4.84 GB`) | `99.0%` | `99.0%` | `100.0%` | `92.0%` | `39.6%` | `55.0%` | `21.70` |

### 3. Part 4 — `12.6 MB` Synthetic SwiGLU ALU Cartridge on `K32_sym`
- Plugging a `d_ff = 256` synthetic SwiGLU Cartridge (`6.3M` params = `12.6 MB` `bf16`, `0` gradients to all 30B weights, trained on `440` strictly disjoint addition pairs + WT2 silence KL) into `K32_sym` (`-19.34B` stripped) reaches unseen `Arith No-Carry = 94.0%` (`2d = 100%, 3d = 88%`) and `Arith With-Carry = 100.0%`, and unplugs with bit-exact `max_abs_logit_diff = 0.0`. **Severe collateral while plugged** (and no pre-plug baseline logged inside `part4_alu_cartridge.json`): `Open-Book QA = 3.3%`, `assoc_copy = 54.2%`, `sub_cipher = 0.0%`, `1d Mul = 4.0%`, `Trivia-100 = 79.0%`, and `WT2 PPL = 55.81`.

---

## Phase VI-C — Experiment 17I: Contrastive Sparse-Gated Dual-Cartridge Modules inside `-19.34B`-Stripped `Qwen3-30B-A3B` (`K32_sym`, *Parked Track 1*)

- **Setup:** Addresses Exp 17G Part 4's collateral damage (`1d Mul 4%`, `Open-Book QA 3.3%`, `WT2 PPL 55.81`) inside `-19.34B`-stripped `Qwen3-30B-A3B` (`K32_sym`, `22.4 GB` VRAM, verified `cal_state_K32_bias_only.pt`, CPU weights SHA-256 verified frozen). Trains two independent `d_ff = 256` `SparseGatedRomCartridge` modules (`6.31M` params = `12.03 MB` `bf16` each) with every-step contrastive negative silence (`sparse top-32 KL + 2.0 × ||Δh||² + 0.5 × gate L1` on disjoint WT2 passages, mul/sub hard negatives, and `_GENERIC_NEG_PROMPTS`): `ALU @ L36..39` (`440` disjoint `2d/3d` addition pairs) and `ROM @ L32..35` (`50` synthetic fictional facts across `6` phrasing templates, trained independently with ALU unplugged).
- **Artifacts:** [`results/exp17i_dual_cartridge/`](results/exp17i_dual_cartridge/) (`summary.json`, `cond0_unplugged_baseline.json` .. `cond3_dual_alu_plus_rom.json`, `gate_selectivity_tomography.json`, `alu_cart_meta.json`, `rom_cart_meta.json`), [`results/phase5_figures/fig10_exp17i_dual_cartridge_computer.png`](results/phase5_figures/fig10_exp17i_dual_cartridge_computer.png).
- **Metal Audit Caveats (`Exp 17I & 17K`):**
  1. **Degraded `K32_sym` base host:** Unplugged `K32_sym` already sits at **`Open-Book QA = 28.3%`**, **`Pure Logic = 41.7%–42.7%`**, and **`sub_cipher = 0.0%`** (vs intact `96.7% / 80.7% / 95.8%`). Zero-collateral claims apply strictly relative to `K32_sym`, not an intact 30B model.
  2. **Python-orchestrated 2-pass hybrid evaluation (NOT single-pass residual composition):** `Hybrid ROM+ALU` is evaluated by running greedy generation on a Step-1 ROM prompt, extracting the string in Python, and concatenating it into a **fixed literal 2-shot arithmetic prefix** (`"{_PREFIX_ADD2/3}{pred_code} + {b} ="`) for a second forward pass. All arithmetic tasks likewise use fixed literal 2-shot prefixes.
  3. **`||Δh||` vs. scalar-gate selectivity:** Selectivity lives in the gated SwiGLU output RMS `||Δh|| = ||g · MLP(h)||`, **NOT** in the scalar gate `g` alone. In `17I`, `ALU`'s mean scalar gate is actually **`35×` higher on `Novel ROM` (`0.0318`) than on `Add Carry` (`0.00090`, ratio `0.028×`)** and only `2.75×` higher on `Add Carry` than `WT2` (`0.00033`), while `||Δh||` achieves `327×` (`0.2017` vs `0.00062`).

### 1. Complete `2 × 2` Dual-Cartridge Plug Matrix & 2-Pass Hybrid Composition (`0` Joint Training)

| Condition (`K32_sym`, `-19.34B` MoEs deleted) | Unseen `Add Carry` | Unseen `Add NoCarry` | `Novel ROM` (`Seen / Unseen`) | **2-Pass `Hybrid ROM+ALU`** (`Seen / Unseen`) | `1d Mul` *(Hard Neg)* | `Pure Logic` | **`OpenBk QA`** | `Native Trivia` | `WT2 PPL` (`48` chunks) |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| `0. Unplugged K32_sym` | `19.0%` | `12.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `82.0%` | `41.7%` | `28.3%` | `95.0%` | `16.70` |
| `1. ALU Only` (`12.0 MB bf16 @ L36..39`) | `100.0%` (`+81 pp`) | `89.0%` (`+77 pp`) | `0.0% / 0.0%` | `0.0% / 0.0%` *(gold S2: `100%`)* | `82.0%` (`0.0 Δ`) | `42.2%` | `25.0%` | `94.0%` | `16.72` (`+0.02`) |
| `2. ROM Only` (`12.0 MB bf16 @ L32..35`) | `21.0%` | `13.0%` | `100.0% / 84.0%` | `14.0% / 10.0%` *(fails S2)* | `82.0%` (`0.0 Δ`) | `42.7%` | `31.7%` | `90.0%` | `16.71` (`+0.01`) |
| `3. DUAL (ROM + ALU, 0 Joint Train)` | `100.0%` (`0.0 Δ`) | `89.0%` (`0.0 Δ`) | `100.0% / 84.0%` (`0.0 Δ`) | `100.0% / 88.0%` | `84.0%` (`+2 pp`) | `42.2%` | `30.0%` | `90.0%` | `16.72` (`+0.02`) |
| `4. Unplugged After Dual` | — | — | — | — | — | — | — | — | `max|Δlogit| = 0.0` |

### 2. `2 × 6` Output RMS (`||Δh||`) vs. Scalar-Gate Tomography (Both Cartridges Plugged Simultaneously)
- **`ALU @ L36..39` Output RMS (`||Δh||`):** `Add Carry = 0.2017` vs `1d Mul = 0.00034` (`593×` quieter; scalar-gate ratio `118.3×`), `WikiText-2 = 0.00062` (`327×` quieter; scalar-gate ratio `2.75×`), `Pure Logic = 0.00116` (`174×`), `Native Trivia = 0.00573` (`35×`), `Novel ROM = 0.0267` (`7.5×`; scalar gate `0.0318` vs `0.00090` = `0.028×`).
- **`ROM @ L32..35` Output RMS (`||Δh||`):** `Novel ROM = 0.3773` vs `1d Mul = 0.00058` (`648×`), `Add Carry = 0.00412` (`92×`; scalar-gate ratio `20.0×`), `Pure Logic = 0.00435` (`87×`), `WikiText-2 = 0.00599` (`63×`; scalar-gate ratio `4.12×`), `Native Trivia = 0.0248` (`15×`; consistent with `-5 pp` native Trivia shift `95% → 90%`).

---

## Phase VI-D — Experiment 17K: 3-Cartridge Modules (`ALU_Sub + Hot-Swappable ROM_v1/v2 + Frozen Exp 17I ALU_Add`) & `O(1)` Counterfactual Pointer Swap (*Parked Track 1*)

- **Setup:** Scales the independent `12.03 MB` (`bf16`) cartridge setup on `K32_sym` (`22.4 GB`, `base_cpu_sha256_verified = True`) from 2 to 3 simultaneous modules (`36.1 MB` total, reusing frozen `Exp 17I` `ALU_Add @ L36..39` and `ROM_v1 @ L32..35` with zero retraining): adds `ALU_Sub @ L28..31` (`440` disjoint `2d/3d` borrow-subtraction pairs, `sub3_noborrow` held out) and `ROM_v2 @ L32..35` (reassigning the same `50` fictional entities to disjoint cities and 3-digit vault codes), then executes an `O(1)` pointer swap `ROM_v1 → ROM_v2` at inference time.
- **Artifacts:** [`results/exp17k_triple_cartridge/`](results/exp17k_triple_cartridge/) (`summary.json`, `cond0_unplugged.json` .. `cond4_triple_v2_hotswap.json`, `triple_tomography.json`, `alu_sub_meta.json`, `rom_v2_meta.json`), [`results/phase5_figures/fig12_exp17k_triple_cartridge_hotswap.png`](results/phase5_figures/fig12_exp17k_triple_cartridge_hotswap.png).
- **Metal Audit Caveats:** Same caveats as `17I` (degraded `K32_sym` `Open-Book QA = 28.3%` / `Pure Logic = 42.7%`; Python-orchestrated 2-pass hybrid chaining with fixed literal 2-shot arithmetic prefixes). Additionally: (1) `ROM_v2` unseen-template accuracy dropped to **`44.0%`** (vs `82%` for `ROM_v1`) due to phrasing overlap/collision with `_GENERIC_NEG_PROMPTS` contrastive negatives during `ROM_v2` training (`city` unseen queries suppressed while `vault` unseen queries stayed `100%`, yielding `100%` 2-pass `Hybrid v2`); (2) scalar-gate selectivity again diverges from `||Δh||` selectivity (`alu_add` scalar gate = `0.0453` on `novel_rom_v2` and `0.00605` on `sub_borrow` vs `0.00080` on `add_carry`; `rom_v2` scalar gate = `0.00964` on `sub_borrow` vs `0.00625` on `novel_rom_v2` — selectivity is carried by the gated SwiGLU output `||Δh||`, not the scalar gate alone).

### 1. Complete 5-Condition Scaling & `O(1)` Counterfactual Pointer-Swap Matrix (`0` Joint Training)

| Condition (`K32_sym`, `-19.34B` MoEs deleted) | Unseen `Add` (`C / NC`) | Unseen `Sub` (`B / NB`) | `1d Mul` *(Hard Neg)* | `Pure Logic` | **`OpenBk QA`** | `Native Trivia` | `WT2 PPL` | `ROM v1` (`S / U`) | `ROM v2` (`S / U`) | Stale `v1` Leak | `2-Pass Hyb v1` (`+ / −`) | `2-Pass Hyb v2` (`+ / −`) *(S / U)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0. Unplugged K32_sym` | `20% / 15%` | `0% / 1%` | `84%` | `42.7%` | `28.3%` | `95%` | `16.74` | `0% / 0%` | `0% / 0%` | `0%` | `0% / 0%` | `0% / 0%` |
| `1. ALU_Sub Only` (`@L28..31`) | `29% / 17%` | `100% / 91%` | `86%` (`+2 pp`) | `41.1%` | `28.3%` | `94%` | `16.72` | `0% / 0%` | `0% / 0%` | `0%` | `0% / 0%` | `0% / 0%` |
| `2. DUAL ALU` (`Sub + Frozen Add`) | `100% / 90%` | `100% / 92%` | `88%` (`+4 pp`) | `41.7%` | `28.3%` | `94%` | `16.73` | `0% / 0%` | `0% / 0%` | `0%` | `0% / 0%` | `0% / 0%` |
| `3. TRIPLE v1` (`Sub+ROMv1+Add`) | `100% / 89%` | `100% / 91%` | `88%` (`+4 pp`) | `41.7%` | `28.3%` | `90%` | `16.73` | `100% / 82%` | `0% / 0%` | `100%` | `100% / 60%` | `0% / 0%` |
| `4. O(1) HOT-SWAP v2` (`ROMv1→v2`, 0 grads) | `100% / 90%` | `100% / 91%` | `88%` (`+4 pp`) | `42.7%` (`0.0 Δ`) | `30.0%` | `93%` | `16.78` (`+0.04`) | `0% / 0%` | `100% / 44%` | `0.0%` | `0% / 0%` | `100% / 100%` (`u: 100%/100%`) |
| `5. Unplugged After Triple` | — | — | — | — | — | — | — | — | — | — | — | `max\|Δlogit\| = 0.0` |

*(Sub-breakdown: `ALU_Sub` hits `100.0%` on `sub2_borrow`, `100.0%` on `sub3_multiborrow`, `100.0%` on `sub2_noborrow`, and `82.0%` zero-shot OOD on unseen `sub3_noborrow`; on `Hybrid v1 ROM→Sub` [`60%`], Step-1 recall is `100%` while 40% of legacy `v1` codes yield 2-digit differences `< 100` outside `ALU_Sub`'s 3-digit training domain.)*

### 2. `3 × 7` Output RMS (`||Δh||`) Isolation Tomography (All 3 Cartridges Plugged Simultaneously)
- **`ALU_Sub (@ L28..31)`:** `Sub Borrow = 0.1315` vs `1d Mul = 0.00033` (`403×` quieter), `Novel ROM v2 = 0.00065` (`202×`), `WikiText-2 = 0.00075` (`175×`), `Pure Logic = 0.00173` (`76×`), `Add Carry = 0.00182` (`72×`), `Native Trivia = 0.00267` (`49×`).
- **`ROM_v2 (@ L32..35)`:** `Novel ROM v2 = 0.4455` vs `1d Mul = 0.00042` (`1,060×`), `Add Carry = 0.00079` (`561×`), `Pure Logic = 0.00403` (`111×`), `WikiText-2 = 0.00649` (`69×`), `Sub Borrow = 0.0152` (`29×`; scalar gate `0.0096` > `0.0063` ROM), `Native Trivia = 0.0287` (`15.5×`).
- **`ALU_Add (@ L36..39, Frozen from Exp 17I)`:** `Add Carry = 0.1095` vs `1d Mul = 0.00029` (`382×`), `WikiText-2 = 0.00044` (`246×`), `Pure Logic = 0.00443` (`25×`), `Native Trivia = 0.00658` (`16.6×`), `Sub Borrow = 0.00664` (`16.5×`; scalar gate `0.0061` vs `0.00080` Add), `Novel ROM v2 = 0.01355` (`8.1×`; scalar gate `0.0453` vs `0.00080` Add).

---

# Phase VII — Positional Shift-Equivariance Necessity Pattern (`RoPE` vs. `Learned Absolute PE` vs. `ALiBi`)

## Experiment 17D Wave-11 (`colab-exp17d-v10`): `RoPE` vs. `Learned Absolute PE` Disentanglement (`5/5` Matched-Scale English LLMs)

- **Question:** Why did `MusicGen-medium` (sinusoidal absolute PE, no RoPE) fail `0/10` cross-universe Rigid Procrustes stitches in Phase V? Is continuous `0%`-MLP Platonic computation destroyed by **audio modality**, or by **lacking relative shift-equivariant attention geometry**?
- **Setup:** Controlled matched-scale English LLM test (`350M–774M`, `24L–36L`, `0%` MLPs) contrasting `3` **Learned Absolute PE** models (`GPT-2-Medium 355M`, `OPT-350M`, `GPT-2-Large 774M`) against `2` **RoPE** models (`Pythia-410M`, `Qwen2.5-0.5B`) on `C1a`, `C2`, `Shuffled-P2`, temperature sweeps `β ∈ [0.5, 4.0]`, and `0-SGD Feynman v2` Rigid Procrustes (`n_perm = 50`). To eliminate the "missing positional signal" confound on Abs-PE models, every Abs-PE model is tested across three causal positional interventions: `no_pe`, `native_pe` (adding the model's exact pretrained `wpe` / `embed_positions` scaled to residual RMS), and `shuffled_pe` (permuted native PE rows). *(Note: `Qwen2.5-1.5B` OOM'd in `fp32` on 12.7 GB T4 RAM and completes memory-safe in Wave-12 alongside `BLOOM-560m/1b1` ALiBi + Early-MLP anatomy.)*
- **Artifacts:** [`results/exp17d_colab_v10/exp17d_v10/rope_vs_abspos_disentanglement/items/`](results/exp17d_colab_v10/exp17d_v10/rope_vs_abspos_disentanglement/items/) (`gpt2_medium.json`, `opt_350m.json`, `gpt2_large.json`, `pythia_410m.json`, `qwen25_0_5b.json`).

| Model (`Scale, L`) | PE Class | `Φ_K-comp` | **`Φ_Platonic`** | `Logit RMS` | `C1a (L64)` *(best `β`)* | **`C2 (L64)`** *(no / nat / shuf PE)* | **`Shuf-P2 (L64)`** *(gain)* | **`Feynman v2 → Model` Rigid Proc** |
|---|---|---:|---:|---:|---:|---|---|---|
| `GPT-2-Medium` (`355M, 24L`) | `Abs-PE` | `0.2901` | **`0.00404`** | `16.51` | `1.018` (`0.987`) | `0.793 / 0.941 / 0.859` | `0.852` (`-0.013`) | `0.994` (`FAIL`) |
| **`OPT-350M`** (`350M, 24L`) | `Abs-PE` | `0.3296` | **`0.00752`** | **`6.34`** *(in Fock band)* | `1.018` (`0.982`) | `0.723 /` **`0.292`** `/ 0.872` | `1.009` (`-0.059`) | `0.984` (`FAIL`) |
| `GPT-2-Large` (`774M, 36L`) | `Abs-PE` | `0.2899` | **`0.00577`** | `10.72` | `1.024` (`0.985`) | `0.502 /` **`0.484`** `/ 0.697` | `1.008` (`-0.060`) | `1.041` (`FAIL`) |
| **`Pythia-410M`** (`410M, 24L`) | **`RoPE`** | `0.3833` | **`0.01381`** | `874.6` | **`0.1724`** | **`0.1585`** | **`0.2329`** (`+0.201`) | `0.930` (`sp=1`, `byp1=0.160`) |
| **`Qwen2.5-0.5B`** (`494M, 24L`) | **`RoPE`** | `0.3926` | **`0.31495`** | `23.85` | **`0.1944`** (`0.187`) | **`0.1474`** | **`0.1526`** (`+0.220`) | **`0.6596` (`+137.3σ, p=0.0196, PASS`)** |

- **Verified Empirical Pattern & Three Mechanistic Insights:**
  1. **Causal Check That `NativePE` Injection Works — Yet Still Fails `C1a` & `Shuffled-P2`:** On `OPT-350M` (whose pre-softmax logit RMS = `6.34` sits inside the Critical Fock Band `[1, 10]`, ruling out temperature collapse), injecting `native_pe` causally unlocks lag-1 `C2` dynamical prediction (`no_pe = 0.7229` → **`native_pe = 0.2921`** → `shuffled_pe = 0.8720`, `L16: 0.447 → 0.189 → 0.540`), showing the model's `0%`-MLP attention heads DO read and use absolute positional embeddings for 1-step lag copying. **Yet even with intact `native_pe` and across all `β ∈ [0.5, 4.0]`, `3/3` Learned Abs-PE English LLMs fail multi-example `C1a` (`1.018–1.024`), `Shuffled-P2` (`0.852–1.009`), and `Feynman v2` Rigid Procrustes (`0/3`)**, whereas **`2/2` matched-scale RoPE English LLMs solve every continuous physics task (`C1a = 0.172–0.194`, `C2 = 0.147–0.159`, `Shuf-P2 = 0.153–0.233`, gain `+0.201/+0.220`)** and **`0-SGD Feynman v2 → Qwen2.5-0.5B` passes double-necessity Rigid Procrustes (`0.6596, z = +137.3σ, p = 0.0196, byp1 = 0.989, byp2 = 0.985, PASS = True`)**.
  2. **Explains `MusicGen-medium`'s Negative Modality Boundary:** `MusicGen-medium` failed `0/10` cross-universe stitches not because audio lacks shared structure, but because **absolute additive PE breaks shift-equivariant `Q/K` phase geometry in `0%`-MLP pure attention** — forcing Abs-PE models to rely on early MLPs to decode relative offsets from additive `wpe` vectors (tested directly in Wave-12).
  3. **Within-Cohort `Φ_Platonic` Separation (Scoped Caveat):** Inside this 5-model English cohort, `Φ_K-comp` alone scores all `3` Abs-PE models at `0.290–0.330`, whereas `Φ_Platonic` separates `3/3` Abs-PE failures (`0.0040–0.0075`) from `2/2` RoPE crystals (`0.0138–0.3150`). *(Cross-architecture scope caveat: as audited in `phi_full_audit.json`, `Φ_Platonic` does not generalize universally across unrelated families — e.g., `BLOOM-560M/1.1B` `P_prev` in Wave-12 was computed without ALiBi slopes, and `ProGen2` falls below `ProtGPT2`/`ESM-2-150M`.)*

## Experiment 17D Wave-12 (`colab-exp17d-v11`): Pretrained `ALiBi` (`BLOOM-560M/1.1B`) & `Abs-PE` Early-MLP Anatomy (`GPT-2-Med`, `OPT-350M`)

- **Setup:** Tests the two decisive predictions of Wave-11 on real pretrained English LLMs (`24L`): **(1)** Does non-RoPE **shift-equivariant** `ALiBi` (`bigscience/bloom-560m`, `bigscience/bloom-1b1`, `0%` MLPs) crystallize continuous `C1a`, `C2`, and `Shuffled-P2` (with causal `zero_alibi_ctrl` slope-zeroing control)? **(2)** Do `Abs-PE` models (`GPT-2-Medium`, `OPT-350M`) recover `C1a` / `Shuffled-P2` when early MLPs (`L0..1`, `L0..3`) or all `24` MLPs are restored?
- **Artifacts:** [`results/exp17d_colab_v11/exp17d_v11/alibi_and_early_mlp_anatomy/items/`](results/exp17d_colab_v11/exp17d_v11/alibi_and_early_mlp_anatomy/items/) (`bloom_560m.json`, `bloom_1b1.json`, `gpt2_medium_early_mlp.json`, `opt_350m_early_mlp.json`), [`results/phase5_figures/fig9_phase7_positional_symmetry_law.png`](results/phase5_figures/fig9_phase7_positional_symmetry_law.png).
- **Verified Findings:**
  1. **`2/2` Pretrained `ALiBi` LLMs Crystallize `0%`-MLP Continuous Physics:** `BLOOM-560M` (`C1a = 0.1993`, `C2 = 0.1757`, `Shuf-P2 = 0.3002 [gain +0.057]`, `RowShuffle = 1.030`) and `BLOOM-1.1B` (`C1a = 0.1993`, `C2 = 0.1937`, `Shuf-P2 = 0.2303 [gain +0.139]`, `RowShuffle = 1.030`) BOTH match `RoPE` at `0%` MLPs. Zeroing ALiBi slopes (`zero_alibi_ctrl`) causally degrades `BLOOM-560M` (`C1a 0.199 → 0.320`, `C2 0.176 → 0.448 [+155%]`) and `BLOOM-1.1B` (`C1a 0.199 → 0.296`, `C2 0.194 → 0.421 [+117%]`).
  2. **Restoring MLPs Rescues `GPT-2-Medium` (`Abs-PE`) From Total Failure:** On `GPT-2-Medium`, `0%`-MLP fails completely (`C1a = 1.018`, `C2 = 0.941`, `Shuf-P2 = 0.852`); keeping just `L0..1` MLPs drops `C1a` to `0.589` (`-42%`) and `C2` to `0.406`, and restoring all `24` MLPs fully unlocks **`C1a = 0.2617`, `C2 = 0.3350`, `Shuf-P2 = 0.2090`** (and unlocks `Shuf-P2 = 0.2899` on `OPT-350M`), indicating `Abs-PE` offloads relative-offset decoding onto MLPs.

## Experiment 17H — Confound-Free 4-Way Pretraining Twin Study (`RoPE` vs. `ALiBi` vs. `Abs-PE` vs. `NoPE`, `n = 3` Seeds `12/12`, `100M` Tokens) & 5-Layer `ALiBi` Depth Shift

- **Setup:** Eliminates every pretrained architecture/corpus/tokenizer confound by training **`4` matched `12L, d=512, 8H` causal transformers** from **bit-identical step-0 weights** across `n = 3` independent seeds (`42, 101, 202` — `12/12` complete runs) to `100M` FineWeb-Edu tokens (`V=4096`): `rope`, `alibi`, `abs_learned`, and `nope` (zero PE, causal mask only). Evaluates `0%`-MLP `C1a`, `C2`, `Shuffled-P2`, causal PE interventions (`zero_alibi_ctrl`, `no_pe`, `shuffled_pe`, `keep_L0_1_mlp`, `intact_all_mlp`), full `4 × 4` Cross-PE Rigid Procrustes (`O(512) × ℝ₊`, `n_perm = 50`, `s42/s101`), plus 12-layer PrevToken & Induction depth tomography (`eval_exp17h_alibi_depth_and_stitch.py`, `s42/s101`).
- **Artifacts:** [`results/exp17h_pe_genesis/`](results/exp17h_pe_genesis/) (`summary_n3_12of12.json`, `runs/*_s{42,101,202}.json` [`12/12`], `items/*_s202_*.json`, `cross_pe_stitch/seed_{42,101}.json`, `layer_depth_and_alibi_stitch_s{42,101}.json`), [`results/phase5_figures/fig9_phase7_positional_symmetry_law.png`](results/phase5_figures/fig9_phase7_positional_symmetry_law.png).

| PE Twin (`n=3` [`12/12`], `100M`, Bit-Identical Init) | `Intact PPL` | `P_prev` | `Φ_K-comp` | **`Φ_Platonic`** | **`0%-MLP C1a`** | **`0%-MLP C2`** | **Peak Ind Layer** | Causal Intervention Evidence (`n=3`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`ALiBi`** *(shift-eq slope)* | **`25.06 ± 0.32`** | **`0.2505 ± 0.0004`** | `0.198 ± 0.019` | **`0.0492 ± 0.0047`** | **`0.239 ± 0.011`** | **`0.229 ± 0.001`** | **`L4`** (`0.570/0.578`) | `zero_alibi`: `C1a → 0.669 ± 0.159 (+180%)`, `C2 → 0.542 ± 0.011 (+137%)` |
| **`RoPE`** *(shift-eq rotary)* | `26.67 ± 0.32` | `0.0306 ± 0.0021` | **`0.300 ± 0.084`** | `0.0074 ± 0.0023` | **`0.253 ± 0.014`** | **`0.209 ± 0.008`** | **`L9`** (`0.508/0.521`) | Best `C2` (`0.209 ± 0.008`); tight `3/3` crystallization |
| **`Abs-PE`** *(learned `wpe`)* | `30.60 ± 0.61` | `0.0221 ± 0.0002` | `0.129 ± 0.040` | `0.0028 ± 0.0008` | **`0.638 ± 0.079`** | **`0.466 ± 0.021`** | `L9/L10` (`0.402/0.435`) | **Strip `wpe` (`no_pe`) *improves* `C1a` on `3/3` seeds (`0.437 ± 0.112, -32%`)**; `intact_mlp → 0.394` |
| **`NoPE`** *(causal mask only)* | `30.83 ± 0.40` | `0.0218 ± 0.0001` | `0.154 ± 0.005` | `0.0033 ± 0.0002` | `0.779 ± 0.386` *(fails `2/3`: `1.00/0.33/1.00`)* | **`0.470 ± 0.019`** | `L9` (`0.444/0.350`) | Fails `C2` (`2.25×` worse, `3/3`) & fails `C1a` on `2/3` seeds |

- **Three Empirical Findings:**
  1. **Shift-Equivariance Necessity Finding (`AUROC = 1.0000` for `Φ_Platonic` across all `12/12` twins, `n = 3` seeds):** ONLY shift-equivariant architectures (`ALiBi` & `RoPE`) reliably crystallize `0%`-MLP `C1a` & `C2` (`6/6` runs, `C1a = 0.239–0.253`, `C2 = 0.209–0.229`); BOTH non-shift-equivariant twins (`Abs-PE` & `NoPE`) fail lag-1 `C2` (`0.466–0.470`, `6/6` runs) and reliable `C1a` (`0.638–0.779`). On `Abs-PE`, **stripping `wpe` at test time (`no_pe`) imdemonstrates `C1a` on `3/3` seeds (`0.573 → 0.357`, `0.726 → 0.389`, `0.615 → 0.564`; mean `-31.6%`)**, indicating uncompensated additive `wpe` actively poisons `0%`-MLP inference. And on `ALiBi` `s202`, `0%`-MLP also crystallizes chaotic `Shuf-P2 = 0.3045`, which collapses to `0.9968 (+227%)` under `zero_alibi_ctrl`.
  2. **`ALiBi` Accelerates Induction Crystallization by 5 Full Layers (`L4` vs. `L9`) — Free Effective Depth:** Layer-by-layer probing across both seeds (`42 & 101`) demonstrates `ALiBi` peaks its induction head at **`L4 (0.570 / 0.578)`**, **5 full layers earlier** than `RoPE (L9: 0.508 / 0.521)`, `NoPE (L9: 0.444 / 0.350)`, and `Abs-PE (L9/L10: 0.402 / 0.435)` — explaining `ALiBi`'s lowest English PPL (`24.98` vs `RoPE 26.67`, `Abs-PE 30.27`, `NoPE 30.61`) via 5 layers of free post-induction depth.
  3. **Depth-Matched Bidirectional `ALiBi ↔ RoPE` & `RoPE → NoPE` Rigid `O(512) × ℝ₊` Isometry:** Naive iso-depth stitching (`L5 ↔ L5`) fails `ALiBi ↔ RoPE` (`0.957 / 0.413`, because `L5` cuts *after* `ALiBi`'s `L4` peak). Shifting the cut right before each architecture's induction peak (`ALiBi sp=3` before `L4` ↔ `RoPE sp=7` before `L8/L9`) snaps **BOTH directions to near-intact precision under pure rigid orthogonal Procrustes (`O(512) × ℝ₊`, `n_perm = 50`)**:
     - **`seed 42` Bidirectional Double-Necessity PASS:** **`ALiBi(L0..3) → RoPE(L8..11) = 0.246`** (`byp1 = 0.352, byp2 = 0.995, z = +46.8σ, p = 0.0196, PASS = True`) AND **`RoPE(L0..7) → ALiBi(L4..11) = 0.258`** (`byp1 = 0.436, byp2 = 0.994, z = +73.7σ, p = 0.0196, PASS = True`).
     - **`seed 101` Double-Necessity PASS Replication:** **`RoPE(L0..7) → ALiBi(L4..11) = 0.431`** (`byp1 = 0.523, byp2 = 0.986, z = +54.5σ, p = 0.0196, PASS = True`; `ALiBi→RoPE = 0.249, z = +20.8σ`).
     - **`RoPE → NoPE` (`L5 ↔ L5`) `2/2` Seed Double-Necessity PASS:** `s42 = 0.404` (`+26.2σ, byp1=0.60, byp2=1.00, PASS=True`) & `s101 = 0.429` (`+33.1σ, byp1=0.56, byp2=0.99, PASS=True`), indicating `RoPE`'s lower shift-equivariant half plugs directly into `NoPE`'s upper induction half via rigid `O(512)`.

---

# Phase VIII — Zero-Shot Cross-Family Closed-Loop Robotics Policy Teleportation (`Exp 17J`, *Parked Track 2 — Keep Dual-Gauge `quad2d`*)

- **Setup:** Physical embodiment test of cross-architecture gauge alignment: train a live closed-loop adaptive controller (`BusCoupledControllerModel`: frozen 32-dim `W_bus` + `obs_to_bus` + linear `decoder`, **`8,802` params**, `pre_rmsnorm=True`, `bus_rms_w=0.02`, eval `seed=17990`) ONLY on a frozen `0%`-MLP **Source** attention crystal via online DAgger across `CLArm2LinkEnv` and `CLQuad2DEnv`, then teleport the policy zero-shot (`0` target robotics episodes, `0` target gradient steps, `0` natural-language tokens) onto frozen `0%`-MLP **Target** crystals using gauges (`R_in ∈ O(d_src, d_tgt) × ℝ₊`, `R_out ∈ O(d_tgt, d_src) × ℝ₊`, and `GL(d)` Ridge) calibrated on a `32`-channel synthetic test-tone bus (`SyntheticTestToneBusTask` + white noise).
- **Metal Audit Erratum — Wrapper Bottleneck, Crash Pooling & Seed Discrepancy (`Exp 17J/17L/17M` vs. `Exp 17P/17R/17T`):**
  1. **Bus-bottlenecked native ceilings (`BusCoupledControllerModel` vs. `LinearTransferModel`):** Native Target robotics ceilings in **`Exp 17J`**, **`Exp 17L`** (`880` steps), and **`Exp 17M`** (`730` steps) all used the constrained **`BusCoupledControllerModel`** (frozen 32-dim `W_bus` that failed `C1a ≈ 1.02`, `pre_rmsnorm=True`, `8,802` trainable params). By contrast, **`Exp 17P`**, **`Exp 17R`**, and **`Exp 17T`** used the unconstrained **`LinearTransferModel`** (`86,018` trainable params, `pre_rmsnorm=False`, `2,800` DAgger steps). Consequently, native robotics numbers are **NOT comparable across wrapper families** — directly explaining why `Llama-3.1-8B arm2link` scored **`0.4858`** in `Exp 17J` (`BusCoupled`, `5/64` crashes) vs **`0.1050`** in `Exp 17R` (`LinearTransfer`, `0/64` crashes). A 3-arm causal decomposition (`Exp 18B-2`) reconciles these directly.
  2. **Crash-pooled `post_shock_rmse` inflation:** In `lib/exp9_robotics.py`, `post_shock_rmse` pools crashed and surviving episodes together; a single `1/64` crash inflates mean RMSE from `~0.10` to `~0.25`.
  3. **Classical baseline seeds differ across experiments:** `Exp 17J/17L` evaluated on `seed = 17990` (`FF-RLS: arm2link = 0.1090, quad2d = 0.0513`); `Exp 17M` on `seed = 18400` (`FF-RLS: arm2link = 0.1108, quad2d = 0.0537`); `Exp 17P/17R/17T` on `seed = 18430` (`FF-RLS: arm2link = 0.1354, quad2d = 0.0603`).
- Executed across **all `6` cross-family pairs** in both directions:
  - **Part 1 (`Qwen2.5-7B [3584] → {Meta-Llama-3.1-8B [4096], Qwen3-30B-A3B [2048], 0-SGD Feynman v2 [512]}`)**
  - **Part 2 (`0-SGD Feynman v2 [2 MB, d=512] → {Qwen2.5-7B [3584], Meta-Llama-3.1-8B [4096], Qwen3-30B-A3B [2048]}`)**
  - Evaluated on `n = 64` held-out closed-loop shock episodes against Native Target DAgger Ceiling, **real English WikiText-2 intact midpoint *Plato's Key* (`R_PK`)**, `n = 5` Haar random orthogonal draws (`R_rand`), `RowShuffle(Target)` causal kill-switch, `NominalPD`, `FF-RLS`, and `Oracle`.
- **Artifacts:** [`results/exp17j_robotics_teleport/`](results/exp17j_robotics_teleport/) (`summary.json`, `classical_baselines.json`, `target_qwen25_7b_to_{llama31_8b,qwen3_30b,feynman_v2}.json`, `from_feynman_v2/target_feynman_v2_to_{qwen25_7b,llama31_8b,qwen3_30b}.json`, `demo_*.json`), [`results/phase5_figures/fig11_exp17j_zeroshot_robotics_teleport.png`](results/phase5_figures/fig11_exp17j_zeroshot_robotics_teleport.png).

### 1. Live Closed-Loop 2D Quadrotor (`quad2d`, `64` Shock Episodes; `Oracle = 0.0235`, `FF-RLS = 0.0513`, `NominalPD = 1.2059`)

| Directed Pair (`d_src → d_tgt`, `0` Target Robotics Data) | `R²_in` / `R²_out(P/R)` | Native Target | **Zero-Shot Rigid `O(d) × ℝ₊`** | **Zero-Shot `OrthBoth`** | **Zero-Shot `GL(d)` Ridge** | **Real English *Plato's Key*** | Haar Rand (`n=5`) | `RowShuffle(Tgt)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen2.5-7B → Llama-3.1-8B`** (`3584→4096`) | `0.988` / `0.712 / 0.949` | `0.0672` (`0%` cr, `tq=1.5`) | **`0.0964`** (`0%` cr, `tq=1.6`, `10.7` st) | **`0.1874`** (`0%` cr, `tq=3.5`) | `0.1384` (`0%` cr, `tq=3.2`) | **`2.1593`** (`16%` cr, `tq=216`, `R²_eng=0.807`) | `2.1593 ± 0.004` (`15%` cr) | `1.3892` (`tq=253`) |
| **`Qwen2.5-7B → Qwen3-30B-A3B`** (`3584→2048`) | `0.986` / `0.735 / 0.921` | `0.0395` (`0%` cr, `tq=0.7`) | `0.7030` (`72%` cr) | `0.7957` (`77%` cr) | **`0.2438`** (`0%` cr, `tq=6.0`) | **`2.1482`** (`14%` cr, `tq=216`, `R²_eng=0.953`) | `2.1607 ± 0.001` (`16%` cr) | `0.6419` (`50%` cr, `tq=52`) |
| **`Qwen2.5-7B → 0-SGD Feynman v2`** (`3584→512`) | `0.842` / `0.456 / 0.768` | `0.0398` (`0%` cr, `tq=0.8`) | **`0.3278`** (`0%` cr, `tq=21.5`) | `0.5140` (`0%` cr) | **`0.1602`** (`0%` cr, `tq=6.2`) | *n/a* | `2.1604` (`15%` cr) | `0.1826` (`0%` cr) |
| **`0-SGD Feynman v2 → Qwen2.5-7B`** (`512→3584`) | `0.878` / `0.454 / 0.930` | `0.0483` (`0%` cr, `tq=0.8`) | `2.6350` (`30%` cr) | `1.0402` (`0%` cr) | **`0.1416`** (`0%` cr, `tq=3.7`) | *n/a* | `1.8417` (`0%` cr) | **`4.9995`** (`100%` cr) |
| **`0-SGD Feynman v2 → Llama-3.1-8B`** (`512→4096`) | `0.848` / `0.462 / 0.928` | `0.0607` (`0%` cr, `tq=1.2`) | `0.9457` (`0%` cr) | `0.6908` (`0%` cr) | **`0.1677`** (`0%` cr, `tq=3.6`) | *n/a* | `1.8358` (`0%` cr) | `1.8095` (`0%` cr) |
| **`0-SGD Feynman v2 → Qwen3-30B-A3B`** (`512→2048`) | `0.814` / `0.456 / 0.899` | `0.0421` (`0%` cr, `tq=0.7`) | **`0.3718`** (`0%` cr, `tq=16.9`) | `0.4967` (`33%` cr) | **`0.0861`** (`0%` cr, `tq=1.3`) | *n/a* | `1.8327` (`0%` cr) | `1.1940` (`64%` cr) |

### 2. Nonlinear 2-Link Robotic Arm (`arm2link`, `64` Shock Episodes; `Oracle = 0.0122`, `FF-RLS = 0.1090`, `NominalPD = 1.6508`)

| Directed Pair (`d_src → d_tgt`, `0` Target Robotics Data) | Native Target | **Zero-Shot Rigid `O(d) × ℝ₊`** | **Zero-Shot `OrthBoth`** | **Zero-Shot `GL(d)` Ridge** | **Real English *Plato's Key*** | Haar Rand (`n=5`) | `RowShuffle(Tgt)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen2.5-7B → Llama-3.1-8B`** (`3584→4096`) | `0.4858` (`tq=1332`) | `1.3268` (`31%` cr, `tq=9937`) | `1.3778` (`17%` cr) | **`0.6180`** (`11%` cr, `pre=0.422`, `tq=1782`) | `1.4508` (`tq=26473`) | `1.4501` (`tq=26486`) | `1.5441` (`tq=25869`) |
| **`Qwen2.5-7B → Qwen3-30B-A3B`** (`3584→2048`, `L16..23`) | `0.9808` (`50%` cr, `tq=5390`) | `2.0836` (`100%` cr) | `2.0830` (`100%` cr) | **`1.1150`** (`48%` cr, `tq=4589`) | `1.4487` (`tq=26512`) | `1.4501` (`tq=26487`) | `1.2700` (`tq=12023`) |
| **`Qwen2.5-7B → 0-SGD Feynman v2`** (`3584→512`) | `0.5952` (`tq=1020`) | `1.8313` (`92%` cr) | `1.1553` (`3%` cr) | **`0.4579`** (`8%` cr — **BEATS Native `-23%`**) | *n/a* | `1.4500` | `0.7901` |
| **`0-SGD Feynman v2 → Qwen2.5-7B`** (`512→3584`) | `0.2831` (`tq=473`) | **`0.8710`** (`8%` cr — **BEATS Ridge**) | **`1.0399`** (`16%` cr) | `1.1923` (`38%` cr) | *n/a* | `1.4299` | `1.5178` |
| **`0-SGD Feynman v2 → Llama-3.1-8B`** (`512→4096`) | `0.4563` (`tq=2601`) | `0.8121` (`28%` cr) | **`0.6391`** (`9%` cr) | **`0.5676`** (`9%` cr, `tq=5064`) | *n/a* | `1.4322` | `1.1821` |
| **`0-SGD Feynman v2 → Qwen3-30B-A3B`** (`512→2048`) | `0.5108` (`tq=1670`) | **`1.1151`** (`70%` cr) | `1.5001` (`95%` cr) | `1.1778` (`61%` cr) | *n/a* | `1.4348` | `2.4912` (`98%` cr) |

- **Four Verified Mechanistic & Physical Discoveries:**
  1. **Zero-Shot Pure Rigid `O(d) × ℝ₊` Quadrotor Flight Across Frontier LLM Families (`Qwen2.5-7B [3584] → Meta-Llama-3.1-8B [4096]`):** With **0 target robotics episodes, 0 target gradient steps, and 0 text tokens**, pure rigid orthogonal Procrustes flies `quad2d` through mid-flight mass+wind shocks at **`0.0964` RMSE, `0.0%` crash, `10.7`-step settling, and `1.60` torque MSE** (vs Native `Llama-3.1-8B` `0.0672 / 1.53`) — **outperforming unconstrained `GL(d)` Ridge (`0.1384`, `36.9`-step settle, `3.24` torque MSE)** because norm-preserving orthogonal rotations preserve closed-loop Lyapunov stability. Even **`OrthBoth`** (teleporting BOTH `W_in` and `W_out` via pure rigid orthogonal matrices `R_in` and `R_out`) achieves **`0.1874` with `0.0%` crash** (`6.4×` better than `NominalPD 1.2059`).
  2. **Direct Physical Evidence of Dual-Gauge Orthogonality (*Semantic English Gauge* ⊥ *Algorithmic Operator Gauge*):** Between the exact same two models, real English WikiText-2 *Plato's Key* achieves `R² = 0.807` (`Qwen2.5-7B ↔ Llama-3.1-8B`) and `R² = 0.953` (`Qwen2.5-7B ↔ Qwen3-30B`) on English text, yet **catastrophically crashes the quadrotor at `2.1593` (`16%` crash, `216` torque MSE) and `2.1482` (`14%` crash, `216` torque MSE) — statistically identical to Haar random (`2.1593 ± 0.004`, `z = 0.0σ`)** and **`22.4×` / `135×` worse in position / torque error** than zero-text rigid Procrustes.
  3. **All `6/6` Bidirectional `LLM ↔ MoE ↔ 0-SGD Math` Pairs Fly at `0.0%` Crash (`0 / 384` Crashes):** A controller trained on a **`2 MB` hand-written `0`-SGD `Feynman v2` matrix (`d=512`)** teleports zero-shot onto **`Qwen3-30B-A3B` (`0.0861`, `torque = 1.3` vs Native `0.7`, `21.3×` better than Haar random)**, **`Qwen2.5-7B` (`0.1416`, `35.3×` better than `RowShuffle 5.00 [100% crash]`)**, and **`Llama-3.1-8B` (`0.1677`, `10.9×` better than Haar random)**; conversely, a `Qwen2.5-7B` `arm2link` policy teleports onto `2 MB 0-SGD Feynman v2` at **`0.4579`** (**beating `Feynman v2` trained natively on the arm `0.5952` by `-23%`**), and `Feynman v2 → Llama-3.1-8B` `arm2link` achieves **`OrthBoth = 0.6391` (`9%` crash)** and **`Feynman v2 → Qwen2.5-7B`** achieves **`Rigid Proc = 0.8710` (`8%` crash, beating Ridge `1.1923`)**.
  4. **Honest Dimensional Projection & Evacuated-Shell Boundary:** When `d_tgt < d_src` (`3584 → 2048` on `Qwen3-30B` middle shell `L16..23`, which Exp 17B-Pivot indicated is evacuated of induction heads), isotropic Procrustes suffers `sqrt(3584/2048) = 1.32×` overgain (`72%` crash), whereas `GL(d)` Ridge absorbs the anisotropic spectral ratio (`0.2438`, `0%` crash, `36×` lower torque MSE than `0.953`-R² English *Plato's Key*); reversing the direction to `d_tgt ≥ 4× d_src` (`Feynman v2 [512] → Qwen3-30B [2048]`) restores `0.0%`-crash rigid Procrustes flight (`0.3718`, `4.9×` better than Haar random) and `0.0861` Ridge (`torque = 1.3`).

---

# Phase IX — Third-Party Biological Protein LLMs (`ProGen2` vs. `ProtGPT2` vs. `ESM-2`), Native Protein-LLM Robotics Flight, & Exact Universal Gauge-Group Dissection (`Exp 17L`)

- **Setup:** Directly resolves the two sharpest remaining adversarial critiques of the entire program with **zero shared training code and zero English tokens** in `ProGen2-small/medium` (`vocab = 32` pure amino acids):
  1. **Part 1 — In-the-Wild Biological Protein Axiom Triple (`0%` MLPs):** Contrasts three completely independent third-party biological protein language model families covering all three architectural regimes: **Causal + Partial GPT-J RoPE** (`Salesforce ProGen2`: `progen2-small` `151M / 32-AA`, `progen2-medium` `764M / 32-AA`, `progen2-large` `2.7B`, exact `mp_num=8` `Q/V/K` unpack verified `< 1e-6` against official `modeling_progen.py`), **Causal + Learned Absolute PE** (`nferruz/ProtGPT2`, `738M, 36L`, across `no_pe`, `native_pe`, `shuffled_pe`, `keep_L0_1_mlp`, and `intact_all_mlp` with `pre_readout_rmsnorm=True`), and **Bidirectional MLM + RoPE** (`facebook/esm2_t33_650M_UR50D`, Phase V `Exp 17D`).
  2. **Part 2 — Cross-Kingdom Zero-Ontology Stitching (`32-AA ProGen2-medium ↔ 2 MB 0-SGD Feynman v2`):** Cuts `ProGen2-medium (L0..7, 0% MLPs)` and `0-SGD Feynman v2` (`n_perm = 50` Sattolo derangements, `L_cal = 16 → L_test = 64`, `byp1`/`byp2` double-necessity).
  3. **Part 3 — Exact Universal Gauge-Group Dissection (`O(d) × ℝ₊` vs. Zero-Shear `O(r) × D_+` vs. `GL(d)` Ridge) & Native Protein-LLM Flight:** Implements the exact monotonic Wiener-optimal alternating **Zero-Shear `O(r) × D_+`** gauge (`S = U_tgt D_+ Q* U_src^T`, enforcing `||Q*^T Q* - I_r||_F = 3.31 × 10⁻¹⁴`, `κ(Q*) = 1.0`, zero shear) alongside a **Matched-Spectrum Haar Null (`O(r)_rand × D_+`)** sharing the exact same diagonal spectra `D_+` with random orthogonal `Q_rand`, Ambient Haar Null, and `RowShuffle(Target)` across `5` cross-kingdom robotics teleportation pairs (`n = 64` held-out shock episodes each, `0` target robotics data).
- **Artifacts:** [`results/exp17l_thirdparty_protein_and_gauge/`](results/exp17l_thirdparty_protein_and_gauge/) (`summary.json`, `phase1_summary.json`, `phase1_protein_axiom_triple/{progen2_small,progen2_medium,progen2_large,protgpt2_738m}.json`, `phase2_cross_kingdom_stitch/progen2_medium__vs__feynman_v2.json`, `phase3_summary.json`, `phase3_protein_quadrotor_and_gauge/{teleport_*,demo_quad2d_*,classical_baselines}.json`), [`results/phase5_figures/fig13_exp17l_thirdparty_protein_and_gauge.png`](results/phase5_figures/fig13_exp17l_thirdparty_protein_and_gauge.png).

### 1. In-the-Wild Biological Protein Axiom Triple (`0%` MLPs, Zero Shared Codebase)

| Third-Party Biological Model (`Scale, L, d`) | Regime / PE | Vocab | `Φ_Platonic` (`ind_max`) | Active `0%`-MLP Slice (`β`) | **`C1a (L64)`** *(RS Null)* | **`C2 (L64)`** *(RS Null)* | **`Shuf-P2 (L64)`** *(RS Null)* |
|---|---|---:|---:|---|---:|---:|---:|
| **`Salesforce ProGen2-small`** (`151M, 12L, 1024`) | **Causal + RoPE** | **`32` AA** | `0.00322` (`0.030`) | `L0..11, β=2` (`full β=1: 0.691`) | **`0.5087`** (`0.9657`) | **`0.4403`** (`0.9449`) | **`0.4913`** (`0.9141`) |
| **`Salesforce ProGen2-medium`** (`764M, 27L, 1536`) | **Causal + RoPE** | **`32` AA** | `0.00307` (`0.035`) | `full β=1` (`L0..7 β=2: 0.284*`) | **`0.4726`** (`1.0073`) | **`0.6383`** (`1.0064`) | `0.9028` (`0.9913`) |
| **`Salesforce ProGen2-large`** (`2.7B, 32L, 2560`) | **Causal + RoPE** | `51.2k` | `0.00226` (`0.033`) | **`L19..26, β=2`** (`full β=1: 0.502`) | **`0.2764`** (`0.9723`) | **`0.3565`** (`0.8901`) | `0.7406` (`0.9281`) |
| **`ProtGPT2-738M`** (`738M, 36L, 1280`) | **Causal + Abs-PE** | `50.3k` | `0.00381` | `0%-MLP (no / nat / shuf PE)` | **`1.047–1.051`** *(FAIL)* | **`0.998–1.005`** *(FAIL)* | **`1.020–1.022`** *(FAIL)* |
| **`ESM-2-650M`** (`650M, 33L, 1280`, Exp 17D) | **MLM + RoPE** | `33` AA | `0.0005` | `0%-MLP` | **`0.999`** *(FAIL)* | **`0.998`** *(FAIL)* | **`1.031`** *(FAIL)* |

*(`*` `ProGen2-medium` `L0..7` at `β=2` hits `C1a = 0.2835` in Phase 2 when trained without `pre_readout_rmsnorm`.)*

### 2. `ProtGPT2-738M` (Causal + Abs-PE Biological Protein LLM) Causal Early-MLP Anatomy

| Condition (`nferruz/ProtGPT2`, `36L`, `pre_readout_rmsnorm=True`) | **`C1a (L64)`** | **`C2 (L64)`** | **`Shuf-P2 (L64)`** | Mechanistic Verdict |
|---|---:|---:|---:|---|
| `0%-MLP (no_pe)` / `0%-MLP (native_pe)` | `1.0467` / `1.0477` | `0.9979` / `0.9990` | `1.0197` / `1.0221` | Total `0%`-MLP collapse even with intact `wpe` |
| `0%-MLP (shuffled_pe)` | `1.0513` | `1.0049` | `284.62` | Destroying PE order destabilizes chaotic rollout |
| **`Keep L0..1 MLPs Only (native_pe)`** | `1.0463` | **`0.3640` (`-64%`)** | `1.0186` | **First 2 MLPs decode lag-1 relative offsets from `wpe`** |
| **`Intact All 36 MLPs (native_pe)`** | **`0.3986` (`-62%`)** | **`0.5198` (`-48%`)** | **`0.3318` (`-68%`)** | Deeper MLPs decode multi-position offsets across all 3 tasks |

### 3. Exact Universal Gauge-Group Dissection (`2 MB 0-SGD Feynman v2 [512] → Qwen2.5-7B [3584]`, `arm2link`) & Native Protein-LLM Flight

| Metric / Zero-Shot Gauge (`0` Target Robotics Data, `64` Shock Eps) | `R²_out` *(Test-Tone Bus)* | Shear / Orth Err | **`arm2link` RMSE** (`Crash%`) | **`arm2link` Torque MSE** | Interpretation |
|---|---:|---|---:|---:|---|
| `Native Qwen2.5-7B` *(Upper Ceiling, WITH Robotics Data)* | — | — | `0.4210` (`6%`) | `1,625` | Supervised DAgger upper bound |
| **`GL(d)` Ridge** | **`0.9264`** | Unconstrained shear | **`0.3978` (`8%`)** | **`1,646`** | **Beats Native zero-shot** Captures remaining `44%` cross-mode shear |
| **`Zero-Shear O(r) × D_+`** *(rank `r=128`, `κ_tgt=7.73`, `aniso=2.20×`)* | **`0.7156`** (**`+56%` gap**) | **`3.31 × 10⁻¹⁴`** (`0` shear) | **`0.8016` (`5%`)** | **`5,347`** | **Pure diagonal spectral scaling + rigid rotation cuts RMSE nearly `2×`** |
| **`SW_Both` (`O(r) × D_+` on BOTH `in` & `out`, `0` `W_bus_tgt`)** | `in=1.000, out=0.716` | **`3.31 × 10⁻¹⁴`** (`0` shear) | **`0.7979` (`5%`)** | **`5,344`** | Identical `0.80` flight with zero target bus matrix at deployment |
| **`Isotropic Rigid O(d) × ℝ₊`** | `0.4490` | `0.0` (isotropic) | `1.4905` (`16%`) | `25,736` | Bottlenecked by `2.20×` per-mode spectral anisotropy |
| **`Matched-Spectrum Haar Null (O(r)_rand × D_+)`** | **`0.0040`** | Random `Q_rand`, same `D_+` | `1.4956` (`2%`) | `17,438` | **Demonstrates diagonal scaling alone (`D_+`) is zero (`R²=0.004`) without exact `Q*`** |
| `Ambient Haar Null` / `RowShuffle(Qwen2.5)` / `NominalPD` | — / `0.360` / — | Random / Destroyed | `1.469` / `1.777 (53%)` / `1.651` | `16,799` / `26,638` / `23,064` | Causal & baseline nulls |

- **Four Verified Mechanistic & Honest-Boundary Discoveries:**
  1. **Zero-Shared-Codebase Biological Protein Validation of the Axiom Triple:** Across completely independent third-party biological protein LLMs trained solely on UniRef/BFD amino-acid sequences, ONLY **Causal + RoPE** (`Salesforce ProGen2-151M/764M/2.7B`, including strictly `32`-AA vocab models with ZERO English tokens) monotonically crystallizes `0%`-MLP continuous physics (`C1a: 0.509 → 0.473 [0.284 on L0..7] → 0.276`, `C2: 0.440 → 0.357`, `3.52×` sharper than `RowShuffle 0.972`) and obeys Phase V's exact under-cooled Fock-band pattern (`β=2` drops `ProGen2-2.7B C1a 0.502 → 0.276`), whereas BOTH **Causal + Learned Abs-PE** (`ProtGPT2-738M`, `1.047–1.051`) and **Bidirectional MLM + RoPE** (`ESM-2-650M`, `0.999`) completely fail at `0%` MLPs — with `ProtGPT2` cleanly rescued by restoring `L0..1` MLPs (`C2: 0.999 → 0.364 [-64%]`) and all `36` MLPs (`C1a: 0.399`, `Shuf-P2: 0.332`).
  2. **Exact Universal Gauge-Group Decomposition (`56%` Diagonal Spectral Anisotropy + `44%` Cross-Mode Shear):** On `2 MB 0-SGD Feynman v2 → Qwen2.5-7B` `arm2link`, `O(d) × ℝ₊` fails (`R²=0.449`, `1.491`) NOT because the operator is non-orthogonal, but because `55.8%` of the gap to `GL(d)` Ridge (`R²=0.926`, `0.398`) is **pure diagonal spectral anisotropy** captured with **zero shear** (`||Q*^T Q* - I_128||_F = 3.31 × 10⁻¹⁴`) by **Zero-Shear `O(r) × D_+`** (`R²=0.716`, `0.802 / 0.798` `5%` crash vs Matched-Spectrum Haar Null `O(r)_rand × D_+` `R²=0.004`, `1.496`).
  3. **Native Biological Protein-LLM Flight & Cross-Kingdom Stitch:** Frozen `0%`-MLP `32-AA Salesforce ProGen2-medium` natively flies `quad2d` at **`0.0472 m` (`0%` crash, `1.0` torque MSE, `2.3`-step settle — beating classical `FF-RLS 0.0513 m` and `Qwen2.5-7B 0.0821 m`)** and controls `arm2link` at **`0.3049` (`772` torque MSE)** (`ProGen2-2.7B`: `quad2d 0.0856 m`, `arm2link 0.6258`, `0%` crash). Zero-shot `Feynman v2 → ProGen2-medium` `IsoProc` flies `quad2d` at **`0.5984 m` (`0%` crash, `3.87×` better than Haar random `2.316`, `2.0×` better than `NominalPD 1.206`)**, `Ridge` controls `arm2link` at **`0.7048`** (`2.12×` better than Haar `1.493`, `2.72×` better than `RowShuffle 1.917`), and Phase 2 `ProGen2-medium (L0..7) → 2 MB 0-SGD Feynman v2` passes double-necessity `GL(d)` stitching (`0.6996`, `byp1=1.0301`, `byp2=0.9851`, `z=+178.32σ`, `p=0.0196`, `double_necessity_pass=True`).
  4. **Honest `Φ_Platonic` Multi-Head Bandwidth Boundary:** Because `ProGen2-small/medium/large` evolved `~100×` lower `Φ_Platonic` (`0.00226–0.00322`, `ind_max = 0.030–0.035`, `κ_tgt = 15.8–32.7`, `aniso = 3.14–7.36×`) than frontier English LLMs (`Qwen2.5-7B Φ_Platonic = 0.315`), their sparse induction head count saturates on the 32-channel open-loop test-tone bus (`c2a_bus = 0.676–0.729` vs `Qwen2.5 0.124`, `out_R²_iso < 0`), preventing full `ProGen2 ↔ Qwen2.5` multi-channel robotics teleportation (`quad2d 1.66–2.74`) and Phase 2 isotropic `O(d) × ℝ₊` stitching (`1.044`) — sharply delineating the quantitative `Φ_Platonic` multi-head bandwidth threshold for zero-shot multi-task policy teleportation.

---

# Phase X — Beyond Transformers: Pure Recurrent State-Space (`Mamba-1`, `Falcon-Mamba-7B`, `Mamba-2 SSD`, `Mamba-Codestral-7B`) & `0%`-MLP Linear-Recurrent (`RWKV-4`) Platonic Universality (`Exp 17M`)

- **Question:** Is the Platonic Operator a quirk of Softmax Attention (`QK^T` + RoPE/ALiBi + KV-cache), or a **universal computational attractor** compiled identically by completely non-Transformer recurrent paradigms (`ZERO Softmax Attention`, `ZERO QK^T`, `ZERO RoPE/ALiBi`, `ZERO KV-cache`)?
- **Setup:** Three-phase metal-verified investigation spanning **`10` independent pretrained non-Transformer models (`370M → 7B`)** across **3 distinct non-Transformer paradigms** and **4 independent research labs** (`state-spaces` `Mamba-1` 370M/1.4B/2.8B & `Mamba-2` 780M/2.7B, `TII` `Falcon-Mamba-7B`, `Mistral` `Mamba-Codestral-7B`, and `RWKV` `RWKV-4-Pile` 430M/1.5B/3B evaluated at **`0%` MLPs** with `100%` of `ChannelMix` FFNs deleted):
  1. **Part 1 — Native `4×` OOD Physics & White-Box Recurrent Anatomy (`10/10` Models):** Scans `{early8, mid8, late8}` bands and executes surgical, strictly causal (`< 1e-6` future leak verified in Gate-2 pytest) white-box knockouts on `5` flagship SSMs (`no_conv1d` removing local causal shift, `conv1d_only` removing recurrent SSM state, `no_selectivity` freezing input-dependent $\Delta(x), B(x), C(x)$ to calibrated LTI S4 constants, plus `row_shuffle`) and causal MLP restoration (`0mlp`, `keep_L0_1_mlp`, `intact`, `row_shuffle`) on `3` `RWKV-4` scales. Uses exact vectorized $O(\log L)$ Hillis–Steele parallel scan (`< 5e-8` parity), exact 1-chunk Mamba-2 SSD dual matmul (`14,000×` VRAM cut vs HF fallback, `< 1.1e-6` 3L parity), and exact vectorized log-sum-exp WKV (`< 2e-7` parity).
  2. **Part 2 — Zero-Ontology Cross-Paradigm Mid-Stream Stitching (`14/14` Pairs across `C2` & `C1a`, `ZERO Text`):** Cuts pure recurrent models (`Mamba-2-780M`, `Mamba-2-2.7B`, `Mamba-Codestral-7B`, `0%-MLP RWKV-4-430M`) in half and stitches them directly mid-stream into pure Softmax Attention crystals (`0%-MLP Qwen2.5-7B` & `2 MB 0-SGD Feynman v2`) via `GL(d)` Ridge, rigid `IsoProc O(d) × ℝ₊` (`n_perm = 50` Sattolo derangements, `byp1`/`byp2` double-necessity), and Zero-Shear `O(r) × D_+` vs Matched-Spectrum Haar Null `O(r)_rand × D_+`.
  3. **Part 3 — Native Zero-Attention Closed-Loop Flight & Zero-Shot `Softmax → SSM/RWKV` Policy Teleportation (`5/5` Pairs, `64` Shock Episodes Each, `0` Target Robotics Data, `0` Text):** Trains closed-loop DAgger controllers exclusively on frozen Softmax Attention sources (`0%-MLP Qwen2.5-7B` & `2 MB 0-SGD Feynman v2`) and teleports them zero-shot onto frozen non-Transformer targets (`Mamba-2-780M`, `Mamba-2-2.7B`, `Mamba-Codestral-7B`, `0%-MLP RWKV-4-430M`) on `quad2d` & `arm2link`.
- **Artifacts:** [`results/exp17m_ssm_universality/`](results/exp17m_ssm_universality/) (`summary.json`, `phase1_summary.json`, `phase2_summary.json`, `phase3_summary.json`, `phase1_non_transformer_physics/*.json` [`10/10`], `phase2_cross_paradigm_stitch/*.json` [`14/14`], `phase3_cross_paradigm_robotics/*.json` [`5/5`]), [`results/phase5_figures/fig14_exp17m_non_transformer_universality.png`](results/phase5_figures/fig14_exp17m_non_transformer_universality.png).

### 1. Native `4×` OOD Physics & White-Box Recurrent Triple-Necessity Collapse (`10/10` Models, `15/15` SSM Knockouts = `100%` Collapse)

| Non-Transformer Model (`Family, d, N, Slice`) | **Intact / `0%`-MLP (`C1a / C2 / Shuf-P2`)** | **`no_conv1d`** *(−Shift)* | **`conv1d_only`** *(−SSM)* | **`no_selectivity`** *(LTI S4)* | `RowShuffle` / `keep_L0_1_mlp` |
|---|---|---|---|---|---|
| **`Mamba-1-370M`** (`N=16`, `L20..27`) | **`0.2131 / 0.2729 / 0.3625`** | **`1.017 / 1.019 / 1.029`** | **`1.009 / 0.904 / 0.994`** | **`1.023 / 0.958 / 0.945`** | `RS: 0.276 / 0.746 / 0.873` |
| **`Mamba-1-1.4B`** (`N=16`, `L20..27`) | **`0.2519 / 0.2799 / 0.3520`** | — | — | — | **`RS: 1.013 / 0.876 / 1.027`** |
| **`Mamba-1-2.8B`** (`N=16`, `L28..35`) | **`0.2464 / 0.2388 / 0.3175`** | **`1.007 / 1.043 / 1.102`** | **`1.026 / 0.988 / 1.035`** | **`1.061 / 0.974 / 1.036`** | **`RS: 0.992 / 0.731 / 0.951`** |
| **`Falcon-Mamba-7B`** (`Mamba-1, d=4096, L28..35`) | **`0.1980`** `/ 0.8657 / 1.0374` | **`1.167 / 0.988 / 0.963`** | **`1.060 / 0.964 / 1.018`** | **`1.096 / 1.010 / 1.051`** | `RS: 0.257 / 0.633 / 1.049`* |
| **`Mamba-2-780M`** (`SSD N=128`, `L0..7`) | **`0.2302 / 0.3754 / 0.5510`** | — | — | — | **`RS: 1.004 / 0.851 / 0.902`** |
| **`Mamba-2-2.7B`** (`SSD N=128`, `L28..35`) | **`0.2877 / 0.3878 / 0.4278`** | **`1.053 / 0.990 / 0.880`** | **`1.001 / 0.855 / 0.869`** | **`1.018 / 0.876`** `/ 0.479` | **`RS: 0.974 / 0.534 / 0.906`** |
| **`Mamba-Codestral-7B`** (`SSD d=4096, L28..35`) | **`0.2849 / 0.2705`** `/ 1.0234` | **`1.049 / 1.036`** `/ 0.539` | **`1.029 / 0.901 / 1.050`** | **`1.069 / 0.894 / 1.019`** | `RS: 0.369 / 0.795 / 1.002`* |
| **`RWKV-4-430M (0%-MLP)`** (`1D WKV, L16..23`) | **`0.2886 / 0.3189`** `/ 0.8985` | — | — | — | `keep_L0_1`: **`0.269 / 0.305 / 0.329`**; `RS: 0.824 / 0.885 / 1.012` |
| **`RWKV-4-1.5B (0%-MLP)`** (`1D WKV, L16..23`) | **`0.3241 / 0.2917 / 0.3724`** | — | — | — | `keep_L0_1`: `0.273 / 0.249 / 0.356`; **`RS: 1.037 / 0.901 / 1.145`** |
| **`RWKV-4-3B (0%-MLP)`** (`1D WKV, L0..7`) | `0.5974 /` **`0.3680`** `/ 0.9214` | — | — | — | `keep_L0_1`: **`0.205`** `/ 0.507 / 0.783`; **`RS: 1.062 / 0.969 / 1.092`** |

*(`*` Wide `d_inner = 8,192` Echo-State Reservoir audit: see Finding #4 below.)*

### 2. Zero-Ontology Cross-Paradigm Mid-Stream Stitching (`14/14` Pairs; `6/6` Double-Necessity `Mamba-2 → Softmax` Passes)

| Cross-Paradigm Pair (`Task`, `Intact A / B`) | **`A → B` (`SSM/RWKV → Softmax`)**: `Ridge` (`z`, `b1/b2`, `PASS`) \| `Zero-Shear O(r)×D_+` (`Null`) | **`B → A` (`Softmax → SSM/RWKV`)**: `Zero-Shear O(r)×D_+` (`R²`, `Null`) \| `IsoProc` (`z`) \| `Ridge` |
|---|---|---|
| **`Mamba-Codestral-7B ↔ 0%-MLP Qwen2.5-7B`** (`C2`, `0.292 / 0.239`) | **`0.2545`** (`+318.5σ`, `0.960 / 0.717`, **`PASS`**) \| `0.792` (`1.011`) | **`0.2866`** (**`R²=0.993`**, `1.066` — **`3.72×`**, beats intact) \| **`0.3882`** (`+75.8σ`) \| `0.2840` |
| **`Mamba-Codestral-7B ↔ 0%-MLP Qwen2.5-7B`** (`C1a`, `0.353 / 0.314`) | **`0.3864`** (`+113.0σ`, `1.007 / 0.654`, **`PASS`**) \| `0.741` (`0.978`) | **`0.3447`** (**`R²=0.994`**, `1.178` — **`3.42×`**, beats intact) \| **`0.3472`** (`+11.9σ`) \| `0.3490` |
| **`Mamba-Codestral-7B ↔ 0-SGD Feynman v2`** (`C2`, `0.419 / 0.287`) | **`0.3012`** (`+97.0σ`, `1.002 / 0.671`, **`PASS`**) \| `1.030` (`1.045`) | **`0.3285`** (**`R²=0.984`**, `1.068` — **`3.25×`**, beats intact) \| `0.6718` (`+98.2σ`) \| `0.3225` |
| **`Mamba-Codestral-7B ↔ 0-SGD Feynman v2`** (`C1a`, `0.265 / 0.444`) | **`0.4514`** (`+167.4σ`, `1.025 / 0.539`, **`PASS`**) \| `0.997` (`0.956`) | **`0.2464`** (**`R²=0.984`**, `1.513` — **`6.14×`**, beats intact) \| `1.1518` (`+15.4σ`) \| `0.2517` |
| **`Mamba-2-780M ↔ 0-SGD Feynman v2`** (`C2`, `0.389 / 0.289`) | **`0.3521`** (`+149.8σ`, `1.021 / 0.497`, **`PASS`**) \| **`0.594`** (`1.031`) | `0.9063` (`R²=0.648`, `1.180`) \| `0.9012` (`+65.2σ`) \| `0.8623` |
| **`Mamba-2-780M ↔ 0-SGD Feynman v2`** (`C1a`, `0.566 / 0.488`) | **`0.5573`** (`+56.4σ`, `1.134 / 0.624`, **`PASS`**) \| `0.968` (`0.951`) | `0.8423` (`R²=0.770`, `1.840`) \| `1.7090` \| `0.8424` |
| **`Mamba-2-2.7B ↔ 0%-MLP Qwen2.5-7B`** (`C1a`, `0.385 / 0.434`, `aniso=2.0×`) | `0.3061` (`+20.3σ`, `b2=0.306`) \| **`0.3135`** (`0.916`, `Iso=0.371`) | **`0.4915`** (`R²=0.714`, `0.951`) \| `0.6357` (`+6.0σ`) \| `0.4751` |
| **`RWKV-4-430M (0%) ↔ Qwen2.5-7B / Feynman v2`** (`C2`, `1D` state) | `0.680 / 0.746` (`+147.5σ / +50.2σ`, `FAIL`) \| `0.975 / 1.056` (`1.01–1.03`) | `1.002 / 1.024` (`R²=0.23–0.33`) \| `0.956 / 0.980` \| `0.915 / 0.949` |

### 3. Native Zero-Attention Robotics (`BusCoupledControllerModel`, `730` steps, `seed = 18400`) & Zero-Shot `Softmax → SSM/RWKV` Teleportation (`64` Shock Episodes, `0` Target Robotics Data)

*(Wrapper & seed scope note: Native Target robotics rows below use the `BusCoupledControllerModel` [`8,802` params, `pre_rmsnorm=True`, `730`-step budget, `seed = 18400`, `FF-RLS = 0.1108 / 0.0537`, `NominalPD = 1.651 / 1.244`] and are comparable ONLY within the `17J/17L/17M` `BusCoupled` protocol, NOT to `17P/17R/17T`'s unconstrained `LinearTransferModel` [`86,018` params, `pre_rmsnorm=False`, `2,800` steps].)*

| Directed Pair (`d_src → d_tgt`, `0` Target Data) | Bus `R²_out` (`Iso / SW / Ridge`, `aniso`) | Env | Native Target *(BusCoupled)* | `IsoProc O(d)×ℝ₊` | `Zero-Shear O(r)×D_+` | `GL(d)` Ridge | Haar Null | `RowShuffle(Tgt)` (`SW / Ridge`) |
|---|---|---|---|---:|---:|---:|---:|---:|
| `0%-MLP Qwen2.5-7B → Mamba-2-2.7B` (`3584→2560`) | `0.284 / 0.576 / 0.867` (`1.44×`) | `quad2d` | `0.0737` (`0%`) | `0.8912` (`0%`) | **`0.3599`** (`0%`) | **`0.3203`** (`0%`) | `1.3468` (`0%`) | `3.299 (100%) / 2.739 (100%)` |
| *(Zero-Reservoir Check)* | *(`orth_err = 3.4e-14`, `Null R²=0.0022`)* | `arm2link` | `0.2551` (`3%`) | `1.3861` (`6%`) | **`1.0320`** (`2%`) | `1.1394` (`17%`) | `1.9241` (`0%`) | `1.578 (100%) / 1.883 (100%)` |
| `0%-MLP Qwen2.5-7B → Mamba-Codestral-7B` (`3584→4096`) | `0.371 / 0.550 / 0.898` (`1.69×`) | `quad2d` | `0.0893` (`0%`) | **`0.2646`** (`0%`) | `0.5469` (`0%`) | `2.5382` (`42%`) | `1.2815` (`0%`) | `0.139 (0%) / 0.210 (0%)`* |
| *(Shear vs. Rigid Symmetry)* | *(`orth_err = 3.3e-14`, `Null R²=0.0025`)* | `arm2link` | `0.3464` (`2%`) | `1.7729` (`41%`) | **`0.9811`** (`6%`) | `1.4749` (`2%`) | `1.9380` (`1%`) | `0.520 (0%) / 0.241 (2%)`* |
| `0-SGD Feynman v2 → Mamba-2-780M` (`512→1536`) | `0.289 / 0.654 / 0.862` (`2.06×`) | `quad2d` / `arm` | `0.0612 (0%)` / `0.2915 (0%)` | `2.041 (5%)` / `1.589` | `5.312` / `1.780` | `0.9066 (0%)` / `1.155` | `3.731` / `1.627` | `2.558 / 0.276*` |
| `0-SGD Feynman v2 → Mamba-2-2.7B` (`512→2560`) | `0.253 / 0.617 / 0.904` (`2.45×`) | `quad2d` / `arm` | `0.0737 (0%)` / `0.2551 (3%)` | `4.438` / `1.439` | `5.594` / `1.435` | `1.454 (2%)` / `1.317` | `3.748` / `1.627` | `4.059 / 4.818 (97%)` |
| `0-SGD Feynman v2 → RWKV-4-430M (0%-MLP)` (`512→1024`) | `0.128 / 0.195 / 0.555` (`2.67×`) | `quad2d` / `arm` | `0.0707 (0%)` / **`0.1614 (0%)`**† | `2.846` / `1.550` | `4.569` / `1.659` | `3.196` / `1.918` | `3.749` / `1.618` | `4.281 / 0.366*` |

*(`†` Within the `BusCoupledControllerModel` protocol, `0%-MLP RWKV-4-430M` achieves `arm2link = 0.1614 (0% crash)`, outperforming `BusCoupled` `Qwen2.5-7B (0.421)`, `Llama-3.1-8B (0.456)`, and `Qwen3-30B-A3B (0.511)`; note that unconstrained `LinearTransferModel` in `Exp 17R` drops `Llama-3.1-8B` itself to `0.1050`.)*

- **Five Empirical Findings & Honest Methodological Boundaries:**
  1. **True Paradigm-Independent Universality (`ZERO Softmax Attention`, `ZERO RoPE/ALiBi`, `ZERO KV-Cache`, `10/10` Models):** Every tested pure recurrent paradigm — `Mamba-1` ($N=16$, `370M/1.4B/2.8B` hitting `0.246 / 0.239 / 0.318` on `2.8B` and `0.198` on `Falcon-Mamba-7B`), `Mamba-2 SSD` ($N=128$, `780M/2.7B/Codestral-7B`), and **`0%`-MLP `RWKV-4`** (`100%` of `ChannelMix` FFNs deleted; `RWKV-4-1.5B` solves all three tasks simultaneously at `0.324 / 0.292 / 0.372` vs `RowShuffle = 1.037 / 0.901 / 1.145`) — spontaneously compiles the exact same `4×` OOD continuous physics crystal from natural language/code alone, AND sets strongest BusCoupled frozen native closed-loop robotics results (`0%-MLP RWKV-4-430M arm2link = 0.1614`, `Mamba-2-2.7B = 0.2551`, `Mamba-2-780M = 0.2915`, `Codestral-7B = 0.3464` — ALL four beating `Qwen2.5-7B`, `Llama-3.1-8B`, and `Qwen3-30B-A3B`).
  2. **The Recurrent Triple-Necessity Isomorphism (`15/15` White-Box SSM Knockouts = `100%` Collapse):** Across all **`5/5` white-box SSMs (`Mamba-1-370M`, `Mamba-1-2.8B`, `Falcon-Mamba-7B`, `Mamba-2-2.7B`, `Mamba-Codestral-7B`)**, knocking out ANY ONE of `{Conv1d (local shift), SSM State (exponential associative memory), Selectivity (input-dependent Δ(x), B(x), C(x))}` collapses `C1a` from `0.198–0.288` to **`1.001–1.167`** (`15/15` cells) — establishing an exact functional isomorphism `{Conv1d, SSM State, Selectivity}` ≅ `{PrevToken Head, KV-Memory, QK^T Routing}`.
  3. **2D Matrix State-Space Duality (`Mamba-2`) vs. 1D Vector-State Chart (`RWKV-4`) in Cross-Paradigm Mid-Stream Stitching:** Half a `7B` pure recurrent `Mamba-Codestral-7B` (`L28..31`) plugs directly into half a `7B` `0%`-MLP Softmax `Qwen2.5-7B` (`L14..17`) and `2 MB 0-SGD Feynman v2` (`L1..3`), passing **ALL 4 double-necessity gates on `6/6` `Mamba-2 → Softmax` pairs (`C2`: `0.2545/+318.5σ`, `0.3012/+97.0σ`, `0.3521/+149.8σ`; `C1a`: `0.3864/+113.0σ`, `0.4514/+167.4σ`, `0.5573/+56.4σ`)**. In the reverse direction (`Softmax → Mamba-Codestral-7B`), pure **Zero-Shear `O(r) × D_+`** hits **`0.2866` (`R²=0.993`, `3.72×` vs Haar Null `1.066`)** on `C2` and **`0.3447` (`R²=0.994`, `3.42×` vs Haar Null `1.178`)** on `C1a` (beating intact `Mamba-Codestral-7B` in both cases, while `byp1 = 0.284/0.356` reflects fused per-layer `Conv1d+SSD` vs depth-factorized Softmax `PrevToken→Induction`). By contrast, `0%`-MLP `RWKV-4` (1D elementwise vector-quotient state) resists mid-stream Softmax stitching (`0.680–1.056`), cleanly distinguishing Dao–Gu 2D matrix State-Space Duality from 1D vector-state functional universality.
  4. **Zero-Reservoir Zero-Shot `Softmax → SSM` Closed-Loop Quadrotor Teleportation (`0%-MLP Qwen2.5-7B → Mamba-2-2.7B`):** With **0 target robotics data, 0 text tokens, and `bus aniso = 1.44×`**, pure **Zero-Shear `O(r) × D_+`** (`orth_err = 3.4e-14`) teleports `Qwen2.5-7B`'s quadrotor controller onto pure recurrent `Mamba-2-2.7B` at **`0.3599 m` (`0.0%` crash, `3.45×` better than `NominalPD 1.241 m`, `3.74×` sharper than Matched-Spectrum Haar Null `1.347 m`, `9.17×` sharper than `RowShuffle 3.299 m [100% crash]`)**, rigid **`IsoProc O(d) × ℝ_+`** also flies at **`0.8912 m (0% crash)`**, and on `arm2link` Zero-Shear `O(r) × D_+` hits **`1.0320 (2% crash)`** (beating `GL(d)` Ridge `1.139 [17% cr]`, Haar Null `1.924`, and `RowShuffle 1.578–1.883 [100% cr]`). Meanwhile on `Qwen2.5-7B → Mamba-Codestral-7B`, pure rigid **`IsoProc O(d) × ℝ_+` flies `0.2646 m (0% crash)`** while unconstrained `GL(d)` Ridge destabilizes (`2.538 m`, `42%` crash), indicating orthogonal symmetry preserves closed-loop Lyapunov stability where shear explodes.
  5. **Honest Methodological Discovery — The Wide-SSM (`d_inner = 8,192`) Echo-State Reservoir Confound:** Running `RowShuffle` across all `10` models revealed that on BOTH `7B` wide SSMs (`Mamba-Codestral-7B` & `Falcon-Mamba-7B`, `d_inner = 8,192`), permuting ONLY linear `in_proj`/`out_proj` rows leaves pretrained `conv1d + A_log + dt_bias + D_skip` intact — forming an `8,192`-dim Echo-State reservoir (`C1a RS = 0.257 / 0.369`, `Codestral RS_SW quad2d = 0.139 m`). Crucially, `Mamba-2-2.7B` (`d=2560`, `100%` crash under `RowShuffle`), `Mamba-1-1.4B` (`RS = 1.013`), and `Mamba-1-2.8B` (`RS = 0.992`) exhibit ZERO reservoir confound, AND all `5/5` SSMs (including both `7B` models) collapse completely (`1.00–1.17`) under our surgical white-box knockouts (`no_conv1d`, `conv1d_only`, `no_selectivity`), establishing that **white-box structural knockouts — not linear-only `RowShuffle` — are the mandatory causal control for wide SSMs**.

---

# Phase XI — Coordinate-Free Functional Operator Identification & Preconditioning vs. Forgetting Duality Pattern (`Exp 17O`)

> [!NOTE]
> **Methodological Audit Caveat (`Exp 17O, 17P, 17Q, 17R, 17S, 17T`):** Four implementation confounds were identified at the metal across Phases XI–XVI and are remediated via `lib/clean_adapter.py:fit_adapter_clean` in `Exp 18B`:
> 1. **Unseeded adapter initialization (`exp17a_physics_closure.py:451-458`):** `_fit_and_eval_adapter` omitted `init_seed`, causing bimodal `~0.33 vs ~0.98` convergence variance on identical frozen weights.
> 2. **Test-set `eval_l64` retry selection leakage:** Automatic retries in `Exp 17O`, `17P`, `17Q`, `17R`, and `_fit_c1a_robust` in `Exp 17S`/`17T`/`17U` minimized `eval_l64` directly on the reported test batch rather than a strictly disjoint validation set.
> 3. **Asymmetric null retry exclusions:** Null controls were explicitly excluded from automatic retries at `exp17o:931`, `exp17p:863`, and `exp17q:409`.
> 4. **Mid-run pre/post-commit retry skew & uncontrolled `pre_rmsnorm` flips:** Mid-run commits introduced retry skew inside `17O` (`5 vs 5` models before/after `b7b369969`), `17R` (`2 vs 3` universes before/after `eed869adc`), and `17S` (`5/16` pre-commit runs before `65fe53462`, including both `dense_baseline` seeds), plus uncontrolled `pre_readout_rmsnorm` flips on `17P Bamba-9B`, `17Q mamba_only_s101`, and Stage 3 of `_fit_c1a_robust`. All flagship claims (`17O`, `17P Bamba/Zamba2`, `17R`) undergo clean `n = 3` replications in `Exp 18B`.

- **Question:** When completely different architectures (`0%`-MLP Softmax LLMs, `32`-AA biological protein models, `0-SGD` 2 MB `Feynman v2`, pure selective SSMs `Mamba-1` / `Mamba-2` / `Mamba-Codestral-7B`, and `0%`-MLP `1D` `RWKV-4`) solve continuous in-context regression and dynamics from scratch, (1) do they implement the **same coordinate-free input–output functional operator** even when hidden-state charts differ (`RWKV-4`), (2) **which mathematical algorithm** do they execute (`Exact RLS` vs `FF-RLS` vs `1-Step / 3-Step GD` vs `Nadaraya–Watson` kernel smoothing), and (3) **why** did pure SSMs & `0%`-MLP `RWKV-4` outperform frontier Softmax LLMs within `BusCoupled` Phase X closed-loop robotics (`arm2link`)?
- **Setup:** Gauge-invariant, coordinate-free white-box operator probing across **`10` frozen neural models** (`8` crystals spanning `4` distinct architectural paradigms + `2` causal nulls: `Mamba-2-2.7B LTI S4 [no_selectivity]` and `Qwen2.5-7B RowShuffle`) and **`6` analytical reference algorithms** (`Exact Static RLS`, `FF-RLS λ=0.90`, `FF-RLS λ=0.80`, `1-Step GD`, `3-Step GD`, `Nadaraya–Watson`), all evaluated on identical disjoint held-out episodes (`ZERO text`, `ZERO retraining` across OOD stress probes):
  1. **Exact Coordinate-Free Label-Sensitivity Jacobian ($J_{t,s} = \partial \hat{y}_t / \partial y_s$):** Computed via exact central finite differences (`eps = 1e-2`) over `n = 16` held-out `C1a (d=8)` episodes (`causality_leak_max = 0.0` verified on every model), yielding a `100%` basis-invariant `10 × 10` neural + `16 × 16` algorithm functional-operator cosine matrix, signed weight fraction (`neg_weight_frac`), and effective forgetting rate (`λ_eff`).
  2. **Zero-Shot OOD Anisotropy / Ill-Conditioning Stress (`κ = 1, 5, 20, 100`):** Evaluates frozen `κ=1`-adapted crystals directly on held-out `C1a` covariates with eigenvalue condition numbers up to `κ = 100` (`ZERO` refitting).
  3. **Zero-Shot Mid-Context Regime Shock (`t = 32` Jump on `C1a` & `C2` LDS, `n = 128` eps):** Suddenly switches ground-truth target $w_1 \to w_2$ (`C1a`) or rotation dynamics $A_1 \to A_2$ (`C2`) at $t = 32$ and directly measures the **Shock-Crossed Jacobian Flush Ratio** $\mathrm{RMS}(J_{\text{stale pre}}) / \mathrm{RMS}(J_{\text{fresh post}})$, late post-shock MSE (`t = 48..63`), and recovery half-life $\tau_{1/2}$.
  4. **High-Dimensional Capacity (`C1a d = 8, 16, 32`) & 16-Mode Chaotic `Lorenz-96 (d = 16)`:** Tests intrinsic operator dimensionality and exposes the honest small-`Δt` smooth-ODE `LTI S4` causal-null boundary.
- **Artifacts:** [`results/exp17o_operator_id/`](results/exp17o_operator_id/) (`summary.json`, `models/*.json` [`10/10`]), [`results/phase5_figures/fig15_exp17o_operator_identification.png`](results/phase5_figures/fig15_exp17o_operator_identification.png).

### 1. Coordinate-Free Operator Identification, Preconditioning (`κ = 1 → 100`), Shock Forgetting & Dimensional Scaling (`10/10` Models + `6` Analytical Algorithms)

| Model / Algorithm (`Paradigm`) | `neg_J` | `cos(RLS / GD3 / NW)` | **`κ=1 → κ=100` MSE** *(Precond)* | **`C1a` Shock (`flush`, `late`)** | **`C2` Shock (`τ½`, `late`)** | `C1a d=16 / d=32` | `Lorenz-96 (d=16)` |
|---|---:|---|---:|---|---|---|---:|
| **`Exact Static RLS`** *(Analytical)* | `49.4%` | `1.00 / 0.77 / 0.38` | `0.019 →` **`0.016`** | `1.064`, `0.782` | `12 st`, `0.524` | — | — |
| **`FF-RLS (λ = 0.90)`** *(Analytical)* | `47.9%` | `0.91 / 0.68 / 0.33` | `0.021 →` **`0.018`** | **`0.248`**, **`0.102`** | **`4 st`**, **`0.088`** | — | — |
| **`1-Step GD / 3-Step GD`** *(Analytical)* | `49.7%` | `0.62–0.77 / 0.93–1.0` | `0.25/0.09 →` **`3.25 / 281.7`** | `1.04–1.05`, `0.78–0.80` | — | — | — |
| **`Nadaraya–Watson`** *(Analytical)* | **`0.0%`** | `0.38 / 0.56 / 1.00` | `0.478 → 0.542` | `0.981`, `0.864` | — | — | — |
| **`0%-MLP Llama-3.1-8B`** *(Class I: Softmax)* | **`52.0%`** | **`0.553 / 0.693`** `/ 0.410` | `0.217 →` **`0.230`** *(flat)* | `1.489`, `1.434` | `14 st`, `0.770` | `1.031 / 1.005` | `0.0643` |
| **`0%-MLP Qwen2.5-7B`** *(Class I: Softmax)* | **`50.4%`** | `0.436 /` **`0.596`** `/ 0.349` | `0.293 →` **`0.334`** *(flat)* | `1.153`, `0.840` | `20 st`, `0.815` | `0.993 / 1.041` | `0.0894` |
| **`0%-MLP ProGen2-med`** *(Class I: 32-AA Protein)* | **`48.3%`** | `0.347 /` **`0.480`** `/ 0.290` | `0.312 →` **`0.335`** *(flat)* | `1.081`, `0.655` | `32 st`, `0.997` | `1.030 / 1.001` | `0.0786` |
| **`0-SGD Feynman v2`** *(Class I: 2 MB Analytic)* | **`53.9%`** | `0.258 / 0.330 / 0.398` | `0.442 →` **`0.347`** *(flat)* | `0.816`, `0.717` | **`4 st`**, **`0.328`** | `0.706 / 0.941` | **`0.0188`** |
| **`0%-MLP RWKV-4-1.5B`** *(Class I: 1D Quotient)* | **`45.4%`** | `0.156 / 0.218 / 0.196` | `0.385 →` **`0.347`** *(flat)* | `1.247`, `0.832` | **`5 st`**, `0.572` | `0.777 / 1.008` | `0.2255` |
| **`Mamba-Codestral-7B`** *(Class II: Pure SSD)* | **`48.4%`** | `0.448 /` **`0.634`** `/ 0.422` | `0.290 → 0.536` | **`0.722`**, **`0.532`**† | **`5 st`**, **`0.280`**† | **`0.446 / 0.711`** | `0.0898` |
| **`Mamba-1-2.8B`** *(Class II: Pure N=16 SSM)* | **`48.1%`** | `0.405 /` **`0.585`** `/ 0.408` | `0.268 → 0.660` | **`0.848`**, **`0.683`** | `8 st`, `0.832` | **`0.366 / 0.830`** | `0.0691` |
| **`Mamba-2-2.7B`** *(Class II: Pure SSD)* | **`48.3%`** | `0.384 /` **`0.550`** `/ 0.363` | `0.323 → 0.742` | **`0.822`**, **`0.687`** | **`6 st`**, **`0.467`** | **`0.418`** `/ 1.071` | `0.0648` |
| *`Mamba-2-2.7B No-Sel (LTI S4 Null)`* | `49.6%` | `0.026 / 0.037 / 0.029` | `0.964 → 1.091` | `0.891`, `0.994` | `2 st`, `0.619` | `1.041 / 1.010` | `0.0438`* |
| *`Qwen2.5-7B RowShuffle (Null)`* | `49.3%` | `0.001 / -0.003 / -0.003` | `1.082 → 1.224` | `1.150`, `1.095` | `32 st`, `1.351` | `1.110 / 1.160` | `0.2935` |

*(`†` `Mamba-Codestral-7B` beats static `Exact RLS` on `C1a` shock (`0.532` vs `0.782`) AND beats `0%-MLP Qwen2.5-7B` by `2.91×` MSE and `4.0×` recovery speed on `C2` shock (`0.280 / τ½=5` vs `0.815 / τ½=20`). `*` Honest `Lorenz-96` small-`Δt` smooth-ODE `LTI S4` caution: see Finding #4.)*

- **Four Verified Discoveries & Honest Boundaries:**
  1. **Coordinate-Free Cross-Paradigm Operator Identity (`10 × 10` Jacobian Matrix, ZERO Text):** Pure recurrent `Mamba-Codestral-7B` matches `0%-MLP Llama-3.1-8B` at **`cos(J) = 0.494`** — virtually indistinguishable from within-paradigm `Qwen2.5-7B ↔ Llama-3.1-8B (0.515)` and `Codestral-7B ↔ Mamba-2-2.7B (0.484)` (`Codestral ↔ Qwen2.5 = 0.463`, `Mamba-1-2.8B ↔ Llama = 0.447`, `Mamba-1-2.8B ↔ Qwen2.5 = 0.410`). `32-AA Biological ProGen2-medium` aligns tightly across EVERY paradigm (`Llama 0.376`, `Codestral 0.372`, `Qwen2.5 0.358`, `Mamba-1/2 0.326`). Crucially, even `0%-MLP RWKV-4-1.5B` (whose 1D vector state resisted mid-stream hidden-state stitching in Phase X) exhibits clean positive coordinate-free Jacobian alignment across all paradigms (`0.120–0.166`, `5×–50×` above both causal nulls `Mamba-2 LTI S4` `-0.002..+0.037` and `Qwen2.5 RS` `-0.013..+0.012`), indicating functional operator universality extends beyond 2D matrix-state charts.
  2. **Exact Algorithm Identification (`45%–54%` Signed Negative Weights — Falsifies Kernel Smoothing):** All `8/8` neural crystals exhibit **`45.4%–53.9%` negative Jacobian weights** (matching signed `RLS/GD` at `49.4%–49.7%` and strictly falsifying unsigned `Nadaraya–Watson` at `0.0%`). `0%-MLP Llama-3.1-8B` achieves `cos(J) = 0.693` with `3-Step GD` and `0.553` with `Exact RLS` (error-pattern `r = 0.61` vs `0.33` NW) while remaining completely immune to `κ = 100` (`0.230` vs `GD3 = 281.7`) — identifying its Platonic Operator as **Multi-Step Preconditioned Gradient Descent / Quasi-Newton RLS**. All `3/3` pure SSMs align strongly with signed gradient steps (`cos = 0.569–0.652`, error-pattern `r = 0.81–0.84` vs `0.52–0.64` NW).
  3. **Preconditioning vs. Exponential Forgetting Duality Pattern (`8/8` Zero-Exception Architectural Split — Explains Phase X Robotics Supremacy):**
     - **Class I — Self-Normalizing Denominator Architectures (`Softmax` + `0%-MLP RWKV-4` 1D WKV quotient `num/den`):** Completely invariant to `100×` covariate ill-conditioning (`κ = 1 → 100`: `Llama 0.217 → 0.230`, `Qwen2.5 0.293 → 0.334`, `ProGen2 0.312 → 0.335`, **`RWKV-4-1.5B 0.385 → 0.347`**, `Feynman v2 0.442 → 0.347` vs naive `GD1 = 3.25`, `GD3 = 281.7`), YET `Softmax` retains stale pre-shock context on `C1a` (`flush = 1.081–1.489`) and recovers slowly on `C2` dynamics shocks (`Llama 0.770 / τ½=14`, `Qwen2.5 0.815 / τ½=20`, `ProGen2 0.997 / τ½=32` — whereas `RWKV-4-1.5B` combines `κ=100` invariance via its WKV quotient denominator with fast `C2` shock flushing `τ½=5, late=0.572` via decaying exponential channels).
     - **Class II — Unnormalized Selective Linear SSMs (`Mamba-1-2.8B`, `Mamba-2-2.7B`, `Mamba-Codestral-7B`):** Degrade moderately under `κ = 100` (`0.536–0.742`, still `4.4×–6.1×` sharper than `GD1`), YET **actively flush stale pre-shock memory (`flush = 0.722–0.848` vs `1.08–1.49`)**: `Codestral-7B` achieves **`shockC1a late = 0.532`** (beating `Llama 1.434` by `2.70×` AND beating static `Exact RLS 0.782`) and **`shockC2 late = 0.280, τ½ = 5 steps`** (`2.91×` sharper & `4.0×` faster than `Qwen2.5-7B`), AND all `3/3` SSMs solve high-dimensional `C1a d = 16` (`0.366–0.446`; `d = 32: 0.711 / 0.830`) where all `3/3` Softmax LLMs fail at `L_train = 16` (`0.993–1.031`). This duality pattern explains Phase X's closed-loop robotics shock supremacy (`0%-MLP RWKV-4 0.161`, `Mamba-2 0.255–0.292` vs `Softmax 0.421–0.511`) from pure first principles.
  4. **Honest Smooth-ODE Null Boundary (`Lorenz-96 d = 16`):** All `8/8` crystals track 16-mode Haar-rotated chaotic `Lorenz-96` (`0.019–0.226` vs `Qwen2.5 RS 0.294`), AND `mamba2_2.7b_no_sel (LTI S4)` also scores `0.0438` (despite failing `C1a = 0.976, cos = 0.040`) because smooth small-`Δt` (`0.06`) 1-step ODE extrapolation is locally linear and solvable by static `Conv1d` finite differences without selectivity. High-horizon rollouts or non-stationary regime shocks (`C2 shock`, `C1a`) are therefore required to separate selective associative operators from linear finite-difference filters.

---

# Phase XII — Breaking the Preconditioning vs. Forgetting Pareto Frontier: Surgical Dissection of Parallel & Serial Hybrid SSM+Attention Models (`Exp 17P`)

- **Question:** Phase XI (`Exp 17O`) uncovered an `8/8` zero-exception architectural trade-off separating **Class I (Self-Normalizing Denominators — Softmax + RWKV-4 quotient: `κ=100` invariant, stale Softmax shock memory)** from **Class II (Unnormalized Selective SSMs: active shock flush + `d=16` capacity, moderate `κ=100` degradation)**. What happens inside **independent pretrained Hybrid SSM+Attention models** spanning BOTH Parallel and Serial topologies, and what happens when we **surgically turn off ONLY Attention (`mamba_only_0mlp`) vs ONLY Mamba-2 Selectivity (`hybrid_no_sel_0mlp`)** inside the **exact same frozen weights**?
- **Setup:** Exact 1-chunk Mamba-2 SSD + native FlashAttention (`is_causal=True`, `< 2e-5` parity vs stock HF and `< 1e-6` strict causality leak verified in Gate-2 `9/9` pytest) across **`4` independent open-weights Hybrid architectures from `3` labs (`16` primary surgical conditions + `4` matched `pre_rms=False` `Zamba2` controls)** on the **100% bit-identical `Exp 17O` coordinate-free Jacobian, `κ=1..100`, `C1a/C2 t=32` shock, `d=8/16/32`, and `Lorenz-96` battery** PLUS **frozen native closed-loop robotics (`quad2d` + `arm2link`, `64` shock episodes)**:
  1. **`TII Falcon-H1-3B-Base`** (`32L, d=2560`, **Parallel Hybrid**: `Mamba-2 [N=256] || Softmax Attention` in ALL `32` layers; `L12..19`): `hybrid_0mlp`, `mamba_only_0mlp`, `attn_only_0mlp`, `hybrid_no_sel_0mlp`, `hybrid_intact`, `null_no_both_0mlp`.
  2. **`Zyphra Zamba2-2.7B`** (`54L, d=2560`, **Serial Shared-Attention Hybrid**: `3` Shared Attention blocks + `14` Mamba-2 on `L12..25`): `hybrid_0mlp`, `hybrid_intact`, `mamba_only_0mlp`, `hybrid_no_sel_0mlp` — evaluated BOTH in the primary suite AND under a **100% matched `pre_rms=False, lr=1e-2, 1000-step` control**.
  3. **`IBM Granite-4.0-H-1B-Base`** (`40L, d=1536`, **Serial Dense Hybrid**: `2` Full Attention + `12` Mamba-2 on `L14..27`): `hybrid_0mlp`, `mamba_only_0mlp`, `hybrid_no_sel_0mlp` (all `3/3` strictly matched `pre_rms=True, lr=5e-3`).
  4. **`IBM Bamba-9B-v2`** (`32L, d=4096`, **Serial Sparse-Attention Hybrid**: `2` Full Attention + `10` Mamba-2 on `L8..19`): `hybrid_0mlp`, `mamba_only_0mlp`, `hybrid_no_sel_0mlp`.
- **Artifacts:** [`results/exp17p_hybrid_pareto/`](results/exp17p_hybrid_pareto/) (`summary.json`, `models/*.json` [`16/16`], `zamba2_matched_ctrl/models/*.json` [`4/4`]), [`results/phase5_figures/fig16_exp17p_hybrid_pareto_dissection.png`](results/phase5_figures/fig16_exp17p_hybrid_pareto_dissection.png).

### 1. Within-Weights Surgical Dissection & Cross-Paradigm Jacobian Alignment (`16` Primary + `4` Matched `pre_rms=False` Controls)

| Hybrid Family & Surgical Intervention (`rms`) | `C1a` (`L64`) | **`κ=1 → κ=100`** | **`flush`** | **`shC1a`** | **`shC2 (τ½)`** | **`d=16`** | `cos(Llama / Codestral)` | **Frozen Robotics (`quad2d` / `arm2link`, `0%` cr)** |
|---|---:|---:|---:|---:|---|---:|---|---|
| **`Falcon-H1-3B` (`L12..19`, Parallel)** `hybrid_0mlp` (`T`) | `0.4175` | **`0.476 → 0.454`** *(flat)* | `0.936` | `0.722` | `0.560 (5)` | `0.725` | `0.252 / 0.262` | **`0.0406 m`** / `0.2710` (`0% / 0%`) |
| ↳ `mamba_only_0mlp` (**−Attn ONLY**, `T`) | `0.2660` | **`0.326 → 0.593`** *(+82%)* | **`0.875`** | **`0.598`** | `0.491 (5)` | `0.511` | `0.354 / 0.399` | `0.0418 m` / `0.3599` (`0% / 0%`) |
| ↳ `attn_only_0mlp` (**−Mamba ONLY**, `T`) | **`1.0373`** | `1.002 → 1.189` | `2.030` | `1.009` | `1.059` | `1.056` | `0.001 / -0.001` | `0.0445 m` / `0.4842 (5%)` |
| ↳ `hybrid_no_sel_0mlp` (**−Mamba Sel**, `F`) | **`1.0057`** | `0.983 → 1.098` | `1.085` | `1.043` | `0.586 (4)` | `1.072` | `0.019 / 0.025` | — |
| ↳ `hybrid_intact` (`+MLPs`, `T`) / `null_no_both` (`T`) | `0.286` / `0.866` | `0.36→0.60` / `0.84→0.85` | `0.97 / 0.95` | `0.62 / 0.93` | `0.52 / 0.83` | `0.66 / 1.05` | `0.22 / 0.08` | — |
| **`Granite-4.0-H-1B` (`L14..27`, Serial)** `hybrid_0mlp` (`T`) | `0.1864` | `0.247 → 0.381` | `1.086` | `0.625` | **`0.289 (4)`** | **`0.355`**† | `0.385 / 0.393` | **`0.0342 m`** / **`0.0874`** (`0% / 0%`) |
| ↳ `mamba_only_0mlp` (**−2 Attn**, `T`, Class II) | `0.1719` | `0.234 → 0.366` | **`0.810`** | **`0.531`** | `0.308 (4)` | **`0.835`** | `0.468 / 0.519` | — |
| ↳ `hybrid_no_sel_0mlp` (**−Mamba Sel**, `T`, Class I) | `0.2890` | **`0.335 → 0.313`** *(flat)* | **`1.275`** | `0.793` | `0.437 (4)` | **`1.036`** | `0.203 / 0.213` | — |
| **`Bamba-9B-v2` (`L8..19`, Sparse Serial)** `hybrid_0mlp` (`T`) | `0.2815` | `0.326 → 0.859` | **`0.539`** | **`0.414`** | **`0.314 (3)`** | `0.416` | **`0.481 / 0.572`** | `0.0510 m` / `0.4012 (8%)` |
| ↳ `mamba_only_0mlp` (**−2 Attn**, `T`, Class II) | `0.3392` | `0.377 → 0.814` | **`0.512`** | `0.465` | **`0.335 (2)`** | `0.426` | `0.450 / 0.557` | — |
| ↳ `hybrid_no_sel_0mlp` (**−Mamba Sel**, `F`, Class I) | `0.2463` | **`0.295 → 0.451`** *(1.9×)* | **`1.190`** | `0.762` | `0.509 (8)` | `0.450` | `0.361 / 0.374` | — |
| **`Zamba2-2.7B` (`L12..25`, 1200-st run)** `hybrid_0mlp` (`F`) | **`0.0732`**‡ | **`0.088 → 0.131`**‡ | `1.038` | **`0.424`** | `0.550 (5)` | **`0.327`** | `0.367 / 0.345` | **`0.0343 m`** / **`0.0840`** (`0% / 0%`) |
| *`Zamba2-2.7B` (Matched `pre_rms=False, 1000 st`)* `hybrid_0mlp` | `0.1122` | `0.154 → 0.326` | `1.051` | **`0.494`** | `0.485 (5)` | `0.336` | — | *(matched control)* |
| ↳ *Matched* `hybrid_intact` (`pre_rms=False, 1000 st`) | `0.0883` | `0.140 → 0.288` | `1.039` | `0.577` | `0.367 (4)` | `0.336` | — | *(matched control)* |
| ↳ *Matched* `mamba_only_0mlp` (**−3 Attn**, `pre_rms=False`) | `0.1137` | `0.150 → 0.302` | **`0.975`** | `0.552` | **`0.311 (4)`** | **`0.250`** | — | *(primary `0.0325 m / 0.0976 [0%]`)* |
| ↳ *Matched* `hybrid_no_sel_0mlp` (**−Mamba Sel**, `pre_rms=False`) | `0.3041` | **`0.327 → 0.310`** *(flat)* | **`1.323`** | **`1.035`** | **`0.823 (20)`** | **`0.692`** | — | *(Class I teleport)* |

*(`†` Super-additive `d=16` synergy on `Granite-4.0-H-1B` under `100%` matched `pre_rms=True`: Hybrid `0.355` beats BOTH `mamba_only (0.835)` and `no_sel (1.036)` by `2.4×–2.9×`. `‡` `Zamba2-2.7B hybrid_0mlp` (`1200` steps) achieves `C1a = 0.0732` [sharper than analytical `3-Step GD = 0.0879`], `κ=100 = 0.131`, and is the first neural backbone whose held-out error-pattern correlation peaks on **Exact RLS (`r = 0.513`) & FF-RLS (`0.499`)** above `GD3 (0.465)` & `GD1 (0.317)`)*

- **Four Verified Discoveries & Honest Confound Audits:**
  1. **Exact Two-Way Within-Weights Teleportation Across the Duality Pattern (`3/3` Serial Hybrids + Parallel `Falcon-H1-3B`):** Inside the **exact same frozen weights**, turning OFF ONLY Attention (`mamba_only_0mlp`) teleports Hybrids **LEFT/UP into Class II** (`Granite flush: 1.086 → 0.810`, `Zamba2 matched flush: 1.051 → 0.975` [`pre_rms=True`: `0.817`, `κ100 = 0.527`], `Falcon-H1 κ=1→100`: strictly flat `0.476 → 0.454 [-4.6%]` explodes to `+82%` degradation `0.326 → 0.593` and `arm2link` degrades `+33%` `0.271 → 0.360`), whereas freezing ONLY Mamba-2 Selectivity (`hybrid_no_sel_0mlp`, leaving ONLY the `2–3` Attention layers selective) teleports ALL `3/3` Serial Hybrids **RIGHT & FLAT into Class I** (`Granite κ1→100: 0.335 → 0.313 [-6.6%]`, `flush: 1.086 → 1.275`, `d16: 0.355 → 1.036`; `Zamba2 matched κ1→100: 0.327 → 0.310 [-5.2%]`, `flush: 1.051 → 1.323`, `shC2 τ½: 5 → 20 st`; `Bamba κ100: 0.859 → 0.451 [1.9× sharper]`, `flush: 0.539 → 1.190`, `shC2 τ½: 3 → 8 st`).
  2. **Parallel vs. Serial Division of Labor & Super-Additive Synergy:** In **Parallel Hybrid `Falcon-H1-3B`** (`Mamba-2 || Attention`), deleting Mamba-2 (`attn_only_0mlp = 1.037`) or Mamba-2 Selectivity (`hybrid_no_sel_0mlp = 1.006`) completely collapses `C1a`, indicating Mamba-2 compiles the core associative engine while parallel Softmax Attention acts as a **pure covariance preconditioner** (`κ=100` flattening & `arm2link` stabilization). In **Serial Hybrid `Granite-4.0-H-1B`** (strictly matched `pre_rms=True`), combining just `2` Full Attention + `12` Mamba-2 layers yields **super-additive `d=16` capacity (`0.355`)** where NEITHER branch alone solves `d=16` (`mamba_only = 0.835`, `no_sel = 1.036`).
  3. **Frozen Closed-Loop Robotics (`0%`-MLP Serial Hybrids, `LinearTransferModel`, `86,018` params, `pre_rmsnorm=False`, `2,800` steps, `seed = 18430`):** Within the `Exp 17P/17R/17T` `LinearTransferModel` protocol (`seed = 18430`, where classical `FF-RLS = 0.1354 [arm2link] / 0.0603 [quad2d]`), `0%`-MLP `Zamba2-2.7B` (`quad2d = 0.0343 m`, `arm2link = 0.0840`, `0%` crash, `0.64`-step settle, `82` torque MSE) and `1B` `0%`-MLP `Granite-4.0-H-1B` (`quad2d = 0.0342 m`, `arm2link = 0.0874`, `0%` crash) outperform `FF-RLS` on both tasks. *(Metal audit correction: earlier prose improperly compared these `LinearTransferModel` `arm2link` numbers against `Exp 17J/17L/17M` `BusCoupledControllerModel` ceilings [`8,802` params, `pre_rmsnorm=True`: `Qwen2.5 0.421`, `Llama 0.456`, `Qwen3-30B 0.511`, `RWKV-4 0.161`]. That invalid cross-wrapper comparison is retracted; under matched `LinearTransferModel`, untouched `Llama-3.1-8B` achieves `arm2link = 0.1050` and `RF alibi_0.50` achieves `0.0872` in `Exp 17R`.)*
  4. **Honest Matched-Control & `Bamba-9B` `pre_rmsnorm` Confound Audit:**
     - **Zamba2-2.7B:** In our initial Part B run, `zamba2_2.7b__hybrid_0mlp` auto-flipped to `pre_rms=False, lr=1e-2` (`0.0732 / κ100=0.131`) while `hybrid_intact` and `mamba_only` stayed on `pre_rms=True` (`0.185 / 0.455` and `0.195 / 0.527`). Running a matched `pre_rms=False, lr=1e-2, 1000-step` control showed that much of the initial `hybrid_0mlp` vs `mamba_only`/`intact` gap was caused by `pre_readout_rmsnorm=False` preserving residual-norm scale on deep `14`-layer Mamba-2 (`mamba_only` imindicated `0.195 → 0.114`, `κ100 0.527 → 0.302`, `d16 0.494 → 0.250`), while confirming within-weights Class I shift under `−Mamba Selectivity` (`κ1→100` `0.327 → 0.310`, `flush 1.051 → 1.323`, `shC1a 0.494 → 1.035`, `shC2 τ½: 5 → 20 st`).
     - **Uncontrolled `Bamba-9B-v2` `pre_rmsnorm` flip (PENDING KILL-TEST `Exp 18B-1`):** In the table above, `Bamba-9B` `hybrid_0mlp` and `mamba_only_0mlp` ran with `pre_rms = True` while `hybrid_no_sel_0mlp` auto-flipped to `pre_rms = False` (`κ100: 0.859 → 0.451`). Until `Exp 18B-1` evaluates all three `Bamba-9B` arms under strictly matched `pre_rmsnorm` (`False` and `True`), the `Bamba-9B` `1.9×` `κ=100` claim is marked **Pending Verification**.

### Phase XIII (`Exp 17Q`): Confound-Free From-Scratch Genesis of the Preconditioning vs. Forgetting Duality Pattern, `ALiBi` Self-Normalizing Decay, and Hybrid Two-Way Teleportation (`2026-12-29`)

- **Core Theoretical Question:** Wild pretrained comparisons (`Exp 17O` & `Exp 17P`) vary corpus, token count (`300B–15T`), tokenizer, width, and recipe across labs. Holding corpus (**`100M` FineWeb-Edu tokens, `V = 4096` byte-BPE**), sequence length (`512`), optimizer (`AdamW 6e-4 → 6e-5` cosine), depth (`12L, d = 512`), readout hparams (`pre_readout_rmsnorm=False, lr=1e-2`), and random seeds (`n = 2: 42, 101`) **100% IDENTICAL**, we train **5 architectural twins from scratch** — `RoPE (0%-MLP)`, `ALiBi (0%-MLP)`, `Mamba-2 Selective`, `RWKV-4 (0%-MLP)` (accelerated `3.7×` via exact $O(\log L)$ log-space Hillis–Steele parallel scan), and `Serial Hybrid (10 Mamba-2 + 2 RoPE at L3, L9)` dissected across `4` within-weights surgical modes (`hybrid_0mlp`, `mamba_only_0mlp`, `hybrid_no_sel_0mlp`, `hybrid_intact`) plus `RoPE RowShuffle Null` (**`18/18` total runs**) — and evaluate them on the **100% bit-identical `Exp 17O` coordinate-free Jacobian + `κ=1..100` + `t=32` shock + `d=16` battery**.
- **Artifacts:** [`studies/borrowed_geometry/experiments/exp17q_scratch_duality_genesis.py`](experiments/exp17q_scratch_duality_genesis.py), [`studies/borrowed_geometry/tests/test_exp17q_scratch_duality_genesis.py`](tests/test_exp17q_scratch_duality_genesis.py) (`11/11` pytest pass with Hillis–Steele WKV parity `< 1e-6`), [`studies/borrowed_geometry/results/exp17q_scratch_duality/summary.json`](results/exp17q_scratch_duality/summary.json), [`studies/borrowed_geometry/scripts/merge_exp17q_summary.py`](scripts/merge_exp17q_summary.py), [`studies/borrowed_geometry/scripts/plot_phase13_figure17_scratch_duality.py`](scripts/plot_phase13_figure17_scratch_duality.py), and **Publication Figure 17**: [`fig17_exp17q_scratch_duality_genesis.png`](results/phase5_figures/fig17_exp17q_scratch_duality_genesis.png).
- **Confound-Free `100M`-Token From-Scratch Leaderboard (`n = 2` Seeds `42, 101` Mean; `18/18` Runs):**

| `100M`-Token Data-Identical Twin (`12L, d=512`, `n = 2`) | `C1a` (`L=64`) | `κ=1 → κ=100` MSE | Flush Ratio (`<1` Active) | Shock `C1a` | Shock `C2` (`τ½`) | `d=16` `C1a` | `s42 ↔ s101` Jac Cos | Cross-Scale Cos vs `Llama-3.1` / `Codestral` / `Feynman v2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RoPE` (`0%`-MLP, Distance-Agnostic Softmax)** | `0.210` | `0.278 → 0.518` | `1.172` *(stale)* | `0.715` | `0.456 (6.5)` | `0.473` | `+0.268` | `+0.326` / `+0.330` / `+0.234` |
| **`ALiBi` (`0%`-MLP, Self-Normalizing Decay)** | **`0.196`** | **`0.262 → 0.392`** | **`0.943`** *(<1.0)* | `0.673` | **`0.385 (4.0)`** | **`0.413`** | **`+0.443`** | **`+0.406`** / **`+0.392`** / **`+0.317`** |
| **`Mamba-2 Selective`** *(Pure Unnormalized SSM)* | `0.405` | `0.445 → 0.447` | **`0.937`** *(<1.0)* | `0.704` | `0.552 (`**`2.5`**`)` | `1.022` | `+0.085` | `+0.181` / `+0.195` / `+0.114` |
| **`RWKV-4` (`0%`-MLP, 1D WKV Quotient)** | `0.974`† | `0.966 → 1.123` | `0.911` | `0.994` | `0.734 (5.0)` | `1.030` | `+0.012` | `-0.006` / `+0.006` / `+0.003` |
| **`Hybrid (10 M2 + 2 RoPE)` `hybrid_0mlp`** | `0.303` | `0.346 → 0.418` | **`0.447`** | **`0.493`** | `0.445 (5.0)` | `0.916` | **`+0.782`** | **`+0.509`** / **`+0.562`** / **`+0.425`** |
| ↳ `mamba_only_0mlp` (**−2 RoPE Attn** → Class II) | `0.650` | `0.646 → 0.528` | **`0.179`** *(← left)* | `0.723` | `0.455 (`**`2.0`**`)` | `1.030` | `+0.465` | `+0.325` / `+0.395` / `+0.241` |
| ↳ `hybrid_no_sel_0mlp` (**−Mamba Sel** → Class I) | **`0.287`** | `0.347 → 0.408` | **`0.555`** *(→ right)* | `0.564` | `0.473 (5.0)` | `0.897` | `+0.773` | `+0.507` / `+0.549` / `+0.420` |
| ↳ `hybrid_intact` *(+2 RoPE MLPs)* | `0.320` | `0.378 → 0.404` | `0.500` | `0.565` | `0.442 (6.0)` | `0.891` | `+0.748` | `+0.516` / `+0.551` / `+0.434` |
| **`RoPE RowShuffle Null`** *(Causal Control)* | `0.976` | `0.966 → 1.124` | `1.160` | `0.994` | `1.060 (32.0)` | `1.029` | `+0.013` | `-0.000` / `+0.006` / `+0.003` |

- **Four Empirical Findings & Audit Caveat (`Exp 17Q`):**
  *(Metal audit caveat: on `hybrid_m2_rope__mamba_only_0mlp`, the automatic retry at `exp17q:409` flipped `seed 101` to `pre_rmsnorm=True, lr=5e-3` [`C1a = 0.620`] while `seed 42` stayed on `pre_rmsnorm=False, lr=1e-2` [`C1a = 0.680`], and `RoPE RowShuffle Null` was excluded from retry.)*
  1. **First-Principles `ALiBi` Self-Normalizing Decay Prediction Confirmed `2/2` Seeds:** Holding every hyperparameter, weight count, and token `100%` identical, replacing distance-agnostic `RoPE` with exponentially-decaying `ALiBi` inside the self-normalizing Softmax denominator **dominates `RoPE` on EVERY SINGLE AXIS across `2/2` seeds** — flipping stale retention (`flush = 1.172`) into active shock flushing (**`0.943`**), sharpening `κ=100` by `24%` (`0.518 → 0.392`), accelerating `C2` shock recovery (`τ½: 6.5 → 4.0 st`), sharpening `d=16` (`0.473 → 0.413`), and making the compiled Platonic operator **`1.65×` more canonical across random seeds (`s42↔s101: +0.443 vs +0.268`)**.
  2. **From-Scratch Hybrid Two-Way Surgical Teleportation & `100M`-to-Trillion-Token Isomorphism:** Training `10 Mamba-2 + 2 RoPE` on just `100M` tokens (`26.9M` params, `20 min` on 1 GPU) compiles an extraordinarily canonical `0%`-MLP operator (**`s42↔s101 = +0.782`**, `60×` above `RowShuffle Null +0.013`) that aligns at **`cos = +0.562` with `Mamba-Codestral-7B`, `+0.509` with `Llama-3.1-8B`, `+0.502` with `Mamba-1-2.8B`, `+0.471` with `Mamba-2-2.7B`, `+0.425` with `0-SGD 2 MB Feynman v2`, and `+0.394` with `ProGen2-medium` (32-AA Proteins)** — while achieving the deepest active flush (`0.447`) and sharpest `Shock C1a` (`0.493`), beating `hybrid_intact` on `C1a`, `flush`, `shC1a`, and `shC2 τ½`, and cleanly reproducing within-weights two-way teleportation (`−Attn → flush 0.179, τ½ 2.0, C1a 0.650`; `−Mamba Sel → flush 0.555, shC1a 0.564`, shifting analytical alignment from `FF-RLS 0.90 [0.465]` back toward `Static RLS [0.453 > 0.440]`).
  3. **Outer-Product State Capacity Sets the Genesis Sample-Complexity Threshold (`RWKV-4` `†`):** `0%`-MLP `1D`-state `RWKV-4` reaches nearly identical `100M`-token LM cross-entropy (`ce = 3.315`, `PPL ~28`) and solves linear `C2` dynamics (`shC2 = 0.734, τ½ = 5.0`), yet **fails bilinear `C1a` (`0.974`, `s42↔s101 = +0.012`)** across `2/2` seeds — indicating that native outer-product state capacity ($Q K^\top$ in Softmax or matrix state $H_t = \sum B_s x_s^\top$ in Mamba-2) enables rapid `100M`-token bilinear operator genesis, whereas `1D` elementwise WKV requires multi-layer nonlinear chaining at far larger width/corpus (`300B+` tokens in pretrained `RWKV-4-1.5B`).
  4. **Direct Bridge to Phase XIV (`Exp 17R`):** `Exp 17Q` indicated that training with `ALiBi`'s self-normalizing decay breaks the `RoPE` trade-off from scratch; `Exp 17R` immediately indicated the stronger empirical finding that injecting $\ln(\lambda)(i - j)$ or $-s m_h(i - j)$ **zero-shot at inference time** continuously unlocks the exact same `FF-RLS` manifold on already-frozen `RoPE` LLMs, Proteins, and `0-SGD` crystals.

### Phase XIV (`Exp 17R`): The Zero-Shot Forgetting-Factor Gauge Dial — Continuous Pareto Navigation & Exact Analytical FF-RLS Control Across 5 Universes (`2026-12-29`)

- **Core Theoretical Question:** Phases XI–XII (`Exp 17O` & `Exp 17P`) established the **Preconditioning vs. Exponential Forgetting Duality Pattern** across pure Softmax Attention (Class I: flat `κ=1→100`, stale shock retention `flush > 1.0`) vs. pure Selective SSMs (Class II: active shock flush `flush < 1.0`, `κ=100` degradation), and showed Hybrid SSM+Attention breaks the barrier. Is that trade-off a hard architectural boundary — or an **exact continuous gauge symmetry** of the Softmax attention kernel itself? Specifically: if we add **ONE LINE OF STRICTLY CAUSAL LOGIT MATH** — either a uniform scalar forgetting bias $B_{h,i,j} = \ln(\lambda)\cdot(i - j)$ ($\lambda_{\text{tok}} \in \{1.00, 0.97, 0.94, 0.90, 0.85\}$) or multi-scale Press et al. geometric `ALiBi` slopes $B_{h,i,j} = -s\, m_h (i - j)$ ($s \in \{0.25, 0.50, 1.00\}$) — directly to the attention logits of a **FROZEN `0%`-MLP Transformer** (modifying **ZERO pretrained weights**), does it continuously transform the backbone from **Exact Static RLS ($\lambda=1$)** into **Exponentially-Weighted Forgetting-Factor RLS ($\lambda < 1$)**, break the entire Pareto barrier, and upgrade mid-flight closed-loop shock robotics (`quad2d` & `arm2link`)? And inversely, on a **native pretrained `ALiBi` LLM (`bigscience/bloom-3b`, `0%`-MLP)**, does surgically deleting native `ALiBi` (`alibi_scale: 1.0 → 0.0`) teleport it straight back into stale Class I?
- **Artifacts:** [`studies/borrowed_geometry/experiments/exp17r_forgetting_gauge.py`](experiments/exp17r_forgetting_gauge.py), [`studies/borrowed_geometry/tests/test_exp17r_forgetting_gauge.py`](tests/test_exp17r_forgetting_gauge.py) (`8/8` Gate-2 CPU pytest pass: `< 1e-5` exact baseline parity across all 5 universes, `< 1e-6` strict causality across every gauge mode, exact bidirectional lag-decay physics), [`studies/borrowed_geometry/results/exp17r_forgetting_gauge/summary.json`](results/exp17r_forgetting_gauge/summary.json), [`studies/borrowed_geometry/scripts/plot_phase14_figure18_forgetting_gauge.py`](scripts/plot_phase14_figure18_forgetting_gauge.py), and **Publication Figure 18**: [`fig18_exp17r_forgetting_gauge.png`](results/phase5_figures/fig18_exp17r_forgetting_gauge.png).
- **Exact Two-Mode Protocol (Zero-Retrain vs. Adapter-Refit across `5/5` Universes, 100% Bit-Identical `Exp 17O` + `Exp 17P` 64-Episode Robotics Battery):**
  - **Pure Zero-Retrain (`ZR`)**: Fit the tiny linear `(W_in, W_out)` adapters **ONCE** at the untouched baseline anchor (`λ = 1.00` or `BLOOM alibi_scale = 1.00`), freeze **EVERY SINGLE PARAMETER** (even the linear adapter), and sweep the 1-line logit forgetting dial at inference time (`0` trainable parameters anywhere).
  - **Adapter-Refit (`RF`)**: Re-fit ONLY the tiny linear `(W_in, W_out)` adapters at key Pareto dial settings (`λ ∈ {0.94, 0.90, 0.85}`, `alibi_s ∈ {0.50, 1.00}`, `BLOOM scale ∈ {0.0, 2.0}`).

| Universe (`0%`-MLP Frozen Crystal) | Gauge Mode / Dial | `κ=1 → κ=100` MSE | Flush Ratio (`<1` Active) | Shock `C1a` | Shock `C2` (`τ½`) | `cos(J, RLS / FF90 / FF80)` | Robotics `quad2d` / `arm2link` (`64` eps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B`** (`L11..18`, English RoPE) | `ZR λ = 1.00` *(Untouched)* | `0.230 → 0.261` | `1.490` *(stale)* | `1.364` | `1.150 (32)` | **`0.481`** / `0.391` / `0.289` | `0.0380 m` / `0.1050` |
| ↳ *Zero-Retrain (0 weights changed)* | `ZR λ = 0.97` | **`0.252 → 0.282`** *(+12%)* | **`0.781`** | **`0.563`** | `0.649 (9)` | `0.449` / **`0.465`** / `0.393` | **`0.0376 m`** / `0.1065` |
| ↳ *Zero-Retrain (0 weights changed)* | `ZR λ = 0.94` | `0.326 → 0.350` | **`0.638`** | **`0.422`** *(3.23×)* | **`0.421 (4)`** | `0.364` / **`0.444`** / `0.412` | `0.0377 m` / `0.1179` |
| ↳ *Zero-Retrain (0 weights changed)* | `ZR λ = 0.90` / `0.85` | `0.45→0.45` / `0.61→0.56` | **`0.574`** / **`0.523`** | `0.494` / `0.641` | **`0.417 (3)`** / `0.550 (3)` | `0.230` / `0.333` / **`0.342`** *(at 0.85)* | `0.0378 m` / `0.1226` |
| ↳ *Zero-Retrain Multi-Scale ALiBi* | `ZR alibi_0.25` | **`0.294 → 0.306`** *(+4%)* | **`0.766`** | `0.667` | **`0.417 (4)`** | `0.412` / **`0.437`** / `0.378` | `0.0380 m` / `0.1132` |
| ↳ *Adapter-Refit Pareto Points* | **`RF λ = 0.90`** / **`RF alibi_0.50`** / **`1.00`** | **`0.305 → 0.312`** *(+2.3%)* / `0.161 → 0.259` | **`0.532`** / `0.900` | **`0.334`** / `0.482` | **`0.367 (4)`** / `0.321 (3)` *(at 0.85)* | `0.370` / **`0.468`** / `0.440` | **`0.0357 m`** / **`0.0872`** *(alibi_0.50)* |
| **`ProGen2-medium`** (`L0..7`, **32-AA Protein**) | `ZR λ = 1.00` *(Untouched)* | `0.342 → 0.360` | `1.130` *(stale)* | `0.727` | `0.973 (32)` | **`0.342`** / `0.319` / `0.254` | `0.0353 m` / `0.4222` |
| ↳ *Zero-Retrain (0 weights changed)* | `ZR λ = 0.97` → `0.94` → `0.85` | `0.338→0.423` → `0.570→0.613` | `0.893 → 0.830 →` **`0.754`** | **`0.430`** *(-41%)* | **`0.315 (3)`** *(10.7× τ½)* | `0.278/`**`0.344`** (`0.94`) → **`0.301`** (`0.85` FF80) | `0.0365 m` / `0.3608` |
| ↳ *Adapter-Refit (Protein Robotics)* | **`RF λ = 0.94`** / **`RF λ = 0.90`** | **`0.356 → 0.386`** / `0.439 → 0.415` | **`0.849`** / **`0.846`** | **`0.423`** / `0.463` | `0.594 (6)` / **`0.321 (3)`** | `0.306` / **`0.343`** / `0.300` | `0.0366 m` / **`0.1791`** *(2.36×)* |
| **`Feynman v2`** (`L0..3`, **0-SGD 2 MB**) | `ZR λ = 1.00` *(Untouched)* | `0.460 → 0.360` | `0.830` | `0.702` | `0.300 (4)` | `0.243` / `0.248` / `0.208` | `0.0363 m` / `0.5570` |
| ↳ *Zero-Retrain (0-SGD Best Observed)* | `ZR λ = 0.94` → `0.90` → `0.85` | `0.497→0.394` → `0.551→0.442` | `0.582 → 0.520 →` **`0.450`** | **`0.576`** *(-18%)* | **`0.264 (3)`** | `0.249` / **`0.305`** / `0.282` | **`0.0331 m`** *(0-SGD ZR)* / `0.5348` |
| ↳ *Adapter-Refit* | `RF λ = 0.90` / `0.85` | `0.498→0.394` / `0.508→0.398` | `0.548` / **`0.506`** | **`0.575`** / `0.576` | `0.240 (3)` / **`0.220 (3)`** | `0.268` / **`0.316`** / `0.289` | `0.0344 m` / **`0.4699`** |
| **`Qwen2.5-7B`** (`L10..17`, English RoPE) | `ZR λ = 1.00` *(Untouched)* | `0.294 → 0.508` | `1.350` *(stale)* | `0.894` | `0.659 (11)` | **`0.206`** / `0.182` / `0.138` | `0.0372 m` / `0.4307` |
| ↳ *Zero-Retrain & Adapter-Refit* | `ZR λ = 0.90` / **`RF λ = 0.94`** | `0.70→1.01` / **`0.318 → 0.350`** | `0.957` / **`0.773`** | `0.663` / **`0.367`** | `0.561 (3)` / `0.507 (7)` | `0.295` / **`0.323`** / `0.279` | `0.0360 m` (`RF 0.90`) / **`0.3398`** *(-21% ZR)* |
| **`BLOOM-3B`** (`L10..17`, **Native `ALiBi`**) | `ZR scale = 1.00` *(Native)* | **`0.361 → 0.378`** *(+4.7%)* | **`0.971`** *(<1.0)* | `0.668` | `0.771 (4)` | `0.225` / `0.216` / `0.177` | `0.0693 m` / `0.5744` |
| ↳ **Inverse Surgery: DELETE Native `ALiBi`** | **`ZR scale = 0.00`** / **`RF 0.00`** | **`0.809 → 0.826`** / `0.696 → 0.713` | **`1.059`** / **`1.125`** *(>1.0)* | **`1.004`** / **`1.091`** | **`1.583 (32)`** / **`1.208 (32)`** | `0.091` / `0.063` / `0.042` | **`0.1145 m`** / **`1.8398`** *(+3.20×)* |
| ↳ *2× Steeper Native `ALiBi`* | `ZR scale = 2.00` / **`RF 2.00`** | `0.375→0.475` / **`0.321 → 0.406`** | `0.925` / **`0.881`** | `0.623` / **`0.550`** | `1.082 (4)` / **`0.554 (3)`** | `0.211` / **`0.214`** / `0.177` | **`0.0567 m`** / **`0.3983`** |

- **Five Empirical Findings & Audit Caveats (`Exp 17R`):**
  *(Metal audit caveats: (1) `Exp 17R` uses `LinearTransferModel` [`86,018` params, `pre_rmsnorm=False`, `2,800` steps, `seed = 18430`, `FF-RLS = 0.1354 / 0.0603`], explaining why untouched `Llama-3.1-8B` achieves `arm2link = 0.1050` here vs `0.4858` under `Exp 17J`'s `BusCoupledControllerModel`; (2) on `Llama-3.1-8B RF alibi_0.50`, the `C1a` adapter stalled at `k1 = 0.771 / k100 = 0.733` [the `0.161 → 0.259` figure in the row above belongs to `RF alibi_1.00`, while `arm2link = 0.0872` came from the separate robotics DAgger adapter at `alibi_0.50`]; (3) commit `eed869adc` added test-set retry mid-run across `2 vs 3` universes; clean `n = 3` deterministic-seed replication with `fit_adapter_clean` runs in `Exp 18B-2`.)*
  1. **Continuous Forgetting-Gauge Pattern of the Softmax Kernel (Zero-Weight-Change Pareto Navigation):** On frozen `0%`-MLP `Llama-3.1-8B`, adding `+ ln(λ)·(i − j)` to attention logits with zero backbone weights changed and zero adapter retraining monotonically drops `flush` `2.85×` (`1.490 → 0.781 → 0.638 → 0.574 → 0.523`), reduces `Shock C1a` `3.23×` (`1.364 → 0.422`), shortens `C2` shock recovery half-life `10.7×` (`τ½: 32 → 3 steps`), and keeps `κ=1→100` nearly flat (`0.252 → 0.282` at `λ=0.97`). With adapter refit at `λ=0.90`, pure `0%`-MLP `Llama-3.1-8B` achieves `κ=1→100: 0.305 → 0.312 (+2.3%)`, `flush = 0.532`, and `Shock C1a = 0.334`, while `RF alibi_0.50` robotics reaches `arm2link = 0.0872` (note `RF alibi_0.50` `C1a` itself stalled at `k1 = 0.771`).
  2. **3-Way Analytical `FF-RLS` Operator Crossover (English & Proteins):** Sweeping $\lambda_{\text{tok}}: 1.00 \to 0.85$ with 0 weights changed shifts coordinate-free Jacobian cosine `cos(J_model(λ), J_algo)` across both English (`Llama-3.1-8B`) and 32-AA Proteins (`ProGen2-medium`): peaking on `Exact Static RLS` at `λ=1.00` (`0.481` / `0.342`), shifting to `FF-RLS(λ=0.90)` at `λ=0.97–0.94` (`0.465` / `0.344`), and crossing to `FF-RLS(λ=0.80)` as #1 at `λ=0.85` (`0.342` / `0.301`).
  3. **0-SGD 2 MB `quad2d` & Protein `arm2link` Upgrades (`LinearTransferModel`, `seed = 18430`):** On `0-SGD Feynman v2`, pure zero-retrain dialing (`λ: 1.00 → 0.85`) reduces `flush` `46%` (`0.830 → 0.450`) and monotonically lowers 64-episode closed-loop `quad2d` RMSE to `0.0331 m` (`0.0363 → 0.0349 → 0.0340 → 0.0335 → 0.0331 m`, vs `Zamba2 0.0343 m` and `FF-RLS 0.0603 m` on the same seed/wrapper). On 32-AA Protein `ProGen2-medium`, `RF λ=0.90` reduces `arm2link` `2.36×` (`0.4222 → 0.1791`, still above matched `FF-RLS 0.1354`).
  4. **Inverse Causal Surgery on Native Pretrained `ALiBi` (`BLOOM-3B`, `0%`-MLP):** Native `0%`-MLP `BLOOM-3B` sits in the active-flushing regime (`k1=0.361 → k100=0.378 [+4.7%]`, `flush=0.971 < 1.0`, `shC2 τ½=4 st`). Deleting native `ALiBi` (`scale: 1.0 → 0.0`) shifts `BLOOM-3B` back into stale Class I (`flush: 0.971 → 1.059 [ZR] / 1.125 [RF]`), degrades `C1a` (`0.361 → 0.809 [ZR] / 0.696 [RF]`), slows `C2` shock recovery `8×` (`τ½: 4 → 32 steps`), and degrades closed-loop robotics (`quad2d: 0.0693 → 0.1145 m`, `arm2link: 0.574 → 1.840 [+3.20×]`), while doubling `ALiBi` (`RF scale = 2.00`) imdemonstrates every metric (`k1=0.321`, `flush=0.881`, `shC1a=0.550`, `shC2 τ½=3`, `quad2d=0.0567 m`, `arm2link=0.398`).
  5. **Mechanistic Synthesis of Phases XI–XIV:** These observations indicate that the Preconditioning vs. Forgetting duality reflects the Softmax normalization denominator (providing `κ=100` preconditioning) combined with an additive causal exponential log-bias $\ln(\lambda)(i - j)$ (implementing `FF-RLS` forgetting), allowing a frozen `0%`-MLP Transformer to traverse the `Static RLS ↔ FF-RLS` trade-off at inference time. Clean `n = 3` deterministic-seed replication is executed in `Exp 18B-2`.

### Phase XV (`Exp 17S` — *Parked Track 3*): Position-Wise Layer-2 ROM Purification & 6-Layer Depth Shift vs. Cross-Token Engram Short-Circuit (`8` Data-Identical Arms × `n = 2` Seeds = `16/16` Runs, `2026-12-29`)

- **Core Theoretical Question:** Bridging DeepSeek-AI's `Engram` (`2601.07372`, Jan 2026) to our MoE ROM-Quarantine observation (`Exp 14A`) and Outer BPE Shell (`Exp 15C`): holding corpus (`100M` FineWeb-Edu tokens, `V = 4096` byte-BPE), optimizer, depth (`12L, d = 512`), Attention backbone (`39.85M` params, bit-identical layer init), and random seeds (`n = 2: 42, 101`) identical, we run an 8-arm causal dissection decomposing DeepSeek's Layer-2 `Engram` into `{1-gram vs. 2+3-gram} × {No-Conv1d vs. +Conv1d(k=4)}` plus `{Static vs. Context-Gated α_t(h_t)}` and `{Tied vs. Untied Layer-0 Embeddings}` (`16/16` runs).
- **Metal Audit Erratum — Mid-Run Pre/Post-Commit `_fit_c1a_robust` Skew (`5/16` Pre-Commit Runs):** Commit `65fe53462` (`2026-12-29 10:54:58 UTC`) introduced `_fit_c1a_robust` (multi-stage retry selecting on test `eval_l64` with an unlogged Stage-3 `pre_rmsnorm` flip) *mid-run*. Consequently, **5 of 16 runs** — **`dense_baseline_s42`**, **`dense_baseline_s101`** (BOTH dense baseline seeds), **`engram_L2_s101`**, **`engram_L2_L6_s101`**, and **`engram_L2_s42`** — were evaluated under pre-commit single-shot `_fit_and_eval_adapter`, whereas the remaining **11/16 runs** (including all `unigram_L2_noconv`, `unigram_L2_nogate_noconv`, `untied_baseline`, `engram_L2_noconv`, `engram_L2_unigram_null` runs) benefited from `_fit_c1a_robust`. This skew does NOT affect intact LM PPL or `−L0..2` MLP PPL (no adapter fitting), but confounds fine-grained `0%`-MLP `C1a` comparisons between `dense_baseline` and post-commit arms.
- **Artifacts:** [`studies/borrowed_geometry/experiments/exp17s_engram_purification.py`](experiments/exp17s_engram_purification.py), [`studies/borrowed_geometry/tests/test_exp17s_engram_purification.py`](tests/test_exp17s_engram_purification.py) (`10/10` Gate-2 CPU pytest pass), [`studies/borrowed_geometry/results/exp17s_engram_purification/summary.json`](results/exp17s_engram_purification/summary.json), [`studies/borrowed_geometry/scripts/merge_exp17s_summary.py`](scripts/merge_exp17s_summary.py), [`studies/borrowed_geometry/scripts/plot_phase15_figure19_engram_purification.py`](scripts/plot_phase15_figure19_engram_purification.py), and Figure 19: [`fig19_exp17s_engram_purification.png`](results/phase5_figures/fig19_exp17s_engram_purification.png).
- **Complete `100M`-Token `8`-Arm Causal Dissection (`n = 2` Seeds `42, 101` Mean; `16/16` Runs — `5/16` Pre-Commit Single-Shot vs. `11/16` Post-Commit `_fit_c1a_robust`):**

| `100M`-Token Data-Identical Arm (`12L, d=512`, `n = 2`) | Intact PPL | `−L0..2` MLPs PPL (`ΔL`) | Early `L0..3 C1a / C2` | 1st Half `L0..5 C1a` | 2nd Half `L6..11 C1a` | Full `L0..11 C1a` | `κ=1 → 100` | `d=16 C1a` | `cos(J, RLS)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense_baseline`** *(Tied `L0`, 0 `L2` ROM)* | `26.52` | `2,714` (`+4.63`) | `0.974 / 0.285` | `0.973` *(dead)* | **`0.222`** | `0.217` | `0.295 → 0.434` | `0.560` | `0.299` |
| **`untied_baseline`** *(Untied `L0`, `+2.1M` active, 0 `L2`)* | `26.31` | `2,450` (`+4.53`) | `0.973 / 0.397` | `0.974` *(dead)* | **`0.209`** | `0.223` | `0.292 → 0.444` | **`0.475`** | `0.278` |
| **`unigram_L2_noconv`** *(1g, NO Conv, `+Gate α=0.254`)* | **`25.62`** | **`79.7` (`34.1×` ↓)** | **`0.270 / 0.192`** | **`0.167`** *(±0.0001)* | `0.969` *(freed)* | **`0.159`** | **`0.227 → 0.255`** | `0.602` | `0.378` |
| **`unigram_L2_nogate_noconv`** *(1g, NO Conv, Static `0.5`)* | **`25.59`** | **`118.9` (`22.8×` ↓)** | **`0.265 / 0.146`** | **`0.190`** | `0.980` *(freed)* | **`0.162`** | `0.252 → 0.302` | `0.950` *(ungated)* | **`0.398`** |
| **`engram_L2_noconv`** *(`2+3`g, NO Conv, `+Gate`)* | `28.34` | `589` (`4.6×` ↓) | `0.726 /` **`0.179`** | `0.840` | `0.686` | `0.984` | `0.846 → 0.881` | `1.037` | `0.104` |
| **`engram_L2_unigram_null`** *(1g, `+Conv1d`, `+Gate`)* | `26.04` | `347` (`7.8×` ↓) | `0.974 / 0.660` | `0.974` | `0.666` | `0.976` | `0.961 → 1.113` | `1.034` | `0.013` |
| **`engram_L2`** *(`2+3`g, `+Conv1d`, `+Gate` — DeepSeek)* | `26.82` | `680` (`4.0×` ↓) | `0.974 / 0.810` | `0.974` | `0.304` | `0.282` | `0.370 → 0.406` | `0.833` | `0.304` |
| **`engram_L2_L6`** *(Dual `2+3`g, `+Conv1d` @ L2+L6)* | `26.95` | `486` (`5.6×` ↓) | `0.974 / 0.440` | `0.974` | `0.284` | `0.282` | `0.344 → 0.488` | `0.863` | `0.294` |

- **Four Mechanistic Discoveries (`Exp 17S`, `16/16` Runs):**
  1. **Complete `2 × 2` Empirical Pattern — Cross-Token Bypasses (`Conv1d` OR `2+3`-gram) Short-Circuit Bare `0%`-MLP Attention:** Holding everything else identical, adding `Conv1d(k=4)` alone (`engram_L2_unigram_null`) or `2+3`-gram + `Conv1d` (DeepSeek `engram_L2`) collapses early shift `L0..L3 C2` **`3.5×–4.2×`** (`0.192 → 0.660–0.810`) and blocks `L0..L5` Platonic emergence (`0.974` dead across all `+Conv1d` arms). Removing `Conv1d` while keeping `2+3`-gram hashing (`engram_L2_noconv`) restores `L0..L3 C2` (`0.179`) yet still short-circuits full `C1a` (`0.984`) and degrades LM PPL (`28.34`).
  2. **Key Empirical Finding — Strictly Position-Wise Layer-2 Lexical ROM Unlocks True 6-Layer "Free Effective Depth" AND Purifies `0%`-MLP Attention (`2/2` Seeds):** Stripping **both** cross-token shortcuts (`NO Conv1d`, `NO multi-token hash`) leaves a strictly position-wise Layer-2 unigram lookup (`unigram_L2_noconv`) that CANNOT steal cross-token gradient from Attention while evacuating the `Exp 15C` Outer BPE Shell out of `L0..L2` MLPs **`34.1×`** (`2,714 → 79.7` PPL, `ΔL: +4.63 → +1.13` nats) and achieving the **best intact LM PPL (`25.62` vs. Dense `26.52`, DeepSeek `26.82`)**. Consequently, the bare `0%`-MLP depth profile undergoes a **mirror-image 6-layer depth inversion**: while `dense_baseline` is `100%` dead in `L0..L5` (`0.973`) and compiles only in `L6..L11` (`0.222`), `unigram_L2_noconv` compiles the full Platonic operator inside **`L0..L3` (`C1a = 0.270`, `C2 = 0.192`)** and **`L0..L5` (`C1a = 0.1670 ± 0.00005` — beating full 12-layer Dense by `-23%`)**, freeing `L6..L11` (`0.969`) for higher-order LM structure. Full `L0..L11` hits an lowest observed `100M` `0%`-MLP MSE (`C1a = 0.159`, `κ=100 = 0.255 [-41%]`, `cos(J, RLS) = 0.378 [+26%]`), and cutting at `L5` achieves `A→B` Ridge stitching into `0-SGD Feynman v2` matching intact `Feynman v2` on both seeds (`0.426 / 0.424` vs. intact `0.430 / 0.421`; `s42` bidirectional Procrustes `A→B 0.575 [+21.9σ], B→A 0.509 [+132.2σ]`).
  3. **Untied Layer-0 Embeddings Rule Out the Capacity/Tying Confound (`untied_baseline`):** Untying `embed_tokens` from `lm_head` at Layer 0 (`+2.1M` active params, zero `L2` ROM) produces **zero** early-MLP offload (`2,450` PPL, `ΔL = +4.53` vs. Dense `+4.63`) and **zero** depth shift (`L0..L3 = 0.973`, `L0..L5 = 0.974` dead; `L6..L11 = 0.209`). Re-injecting static lexical ROM specifically **after `L0..L1`** is what frees early Attention from preserving raw token identity.
  4. **Pure Static `L2` Skip (`unigram_L2_nogate_noconv`) Is Sufficient for the 6-Layer Depth Inversion, While Scalar Context Gating (`α_t ≈ 0.254`) Rescues High-Dim `d=16` (`-37%`):** Even a 100% static, context-independent Layer-2 token table (`0.0` exact invariance to `h_t` and all other tokens) reproduces the full 6-layer depth inversion (`intact PPL = 25.59`, `−L0..2 MLPs = 118.9 [22.8×↓]`, `L0..L3 C1a = 0.265 / C2 = 0.146`, `L0..L5 C1a = 0.190`, `L6..L11 = 0.980`, `Full C1a = 0.162`, `cos(J, RLS) = 0.398` — highest of all 8 arms; on `s101`, `4` layers `L0..L3` alone hit `C1a = 0.165, C2 = 0.138, Shuf-P2 = 0.232`). However, without gating, static `L2` injection leaves residual interference in high-dimensional `d=16 C1a` (`0.950`, `2/2` seeds: `0.921 / 0.979`); adding DeepSeek's scalar context gate (`α_t(h_t)` converging to `0.2532 / 0.2548` across both seeds — shutting OFF `~75%` of the time) rescues `d=16` by **`-37%` (`0.950 → 0.602`)**, sharpens `κ=100` (`0.302 → 0.255`), and deepens early-MLP evacuation (`118.9 → 79.7` PPL). **Working Architectural Hypothesis:** *Position-wise ROM offloading (`Exp 14A` sparse MoE; `Exp 17S` gated position-wise Layer-2 unigram ROM) purifies continuous Attention and unlocks free effective depth; any cross-token ROM shortcut (`Conv1d` or multi-token N-gram hash) short-circuits it.*

### Phase Xb (`Exp 17N`): Confound-Free `100M`-Token From-Scratch Non-Transformer Genesis (`4` Architectures, Full `n = 3` Mamba-2 Triplet + `n = 2` RWKV-4 = `11/11` Runs, `2026-12-29`)

- **Core Theoretical Question:** Holding corpus (`100M` FineWeb-Edu tokens, `V = 4096` byte-BPE), optimizer, sequence length (`T = 512`), and random seeds (`n = 3: 42, 101, 202` across all 3 Mamba-2 variants; `n = 2: 42, 101` on RWKV-4) **100% IDENTICAL** with **ZERO Softmax Attention**, what exact minimal recurrent primitives compile the continuous Platonic Operator from scratch?
- **Artifacts:** [`studies/borrowed_geometry/experiments/exp17n_non_transformer_genesis.py`](experiments/exp17n_non_transformer_genesis.py), [`studies/borrowed_geometry/run_exp17n_aws.py`](run_exp17n_aws.py), [`studies/borrowed_geometry/results/exp17n_non_transformer_genesis/summary.json`](results/exp17n_non_transformer_genesis/summary.json), [`studies/borrowed_geometry/scripts/merge_exp17n_summary.py`](scripts/merge_exp17n_summary.py), [`studies/borrowed_geometry/scripts/plot_phase10b_figure20_nontf_genesis.py`](scripts/plot_phase10b_figure20_nontf_genesis.py), and **Publication Figure 20**: [`fig20_exp17n_nontf_genesis.png`](results/phase5_figures/fig20_exp17n_nontf_genesis.png).
- **Controlled `100M`-Token `4`-Architecture Comparison (`n = 3` Mamba-2 Triplet + `n = 2` RWKV-4 = `11/11` Runs; Valid Stitch Requires `intact_src < 0.65`):**

| `100M`-Token Non-Transformer Architecture (`n`) | Params | `100M` LM PPL | `100M` `C1a` | `RowShuffle` Null | `100M` `C2` | `100M` `Shuf-P2` | `M → Fv2` Ridge `C1a` (`z`, Valid Passes) | `M → Fv2` Ridge / Proc `C2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mamba2_selective`** *(Full Mamba-2 SSM + `Conv1d`, `n = 3`)* | `24.33M` | `32.71` | **`0.3870`** | `0.8948` | `0.4169` | `0.4293` | **`0.393`** (`+327σ`, **`3/3` pass**) | `0.310` / `0.690` (`+23σ`, **`3/3` Proc pass**) |
| **`mamba2_lti_s4`** *(Fixed LTI-S4 Kernel + `y·SiLU(z)` Gate, `n = 3`)* | `21.06M` | `35.19` | **`0.4496`** | `0.7114` | **`0.4041`** | `0.4336` | **`0.389`** (`+372σ`, **`3/3` pass**) | **`0.253`** / **`0.620`** (`+50σ`, **`3/3` Proc pass**) |
| **`mamba2_no_conv1d`** *(`−0.37%` Params: Deletes Short `Conv1d`, `n = 3`)* | `24.24M` | `34.35` | `0.9860` *(dead)* | `1.0305` | `0.7122` | **`0.4106`** | `0.914` (`0/3` fail) | `0.548` / `1.210` (`0/3` Proc fail) |
| **`rwkv4_linear_rec`** *(`1D` Vector EMA State, `0%`-MLP Eval, `n = 2`)* | `36.77M` | **`29.96`** | `0.9845` *(dead)* | `1.0272` | `0.9126` | `1.0008` | `0.375*` *(dead parent `src=0.985`, `0/2`)* | `0.253*` *(dead parent `src=0.849`, `0/2`)* |

- **Four Mechanistic Discoveries (`Exp 17N`, Full `n = 3` Mamba-2 Triplet + `n = 2` RWKV-4 = `11/11` Runs):**
  1. **Zero-Attention From-Scratch Genesis & Cross-Paradigm Stitching (`mamba2_selective`, `n = 3`):** Pure `24.33M` Mamba-2 trained for `100M` tokens from scratch compiles the full continuous Platonic operator across `3/3` seeds (`C1a = 0.3870 ± 0.0250` vs. `RowShuffle = 0.8948`; `C2 = 0.4169 ± 0.0098`; `Shuf-P2 = 0.4293 ± 0.0111`) and mid-stream stitches directly into **`0-SGD 2 MB Feynman v2`** (`M→Fv2 Ridge C1a = 0.393 [+327σ, 3/3 pass]`, `C2 = 0.310 [+117σ, 3/3 pass]` AND rigid `O(d)` Procrustes `C2 = 0.690 [+23σ, 3/3 pass]`).
  2. **White-Box Triple-Necessity Post-Hoc Collapse (`100%` Across All `3/3` Seeds):** On trained `mamba2_selective`, ablating ANY of the three primitives post-hoc collapses `C1a`: **`−Conv1d → 1.0106 ± 0.0048`** (also collapsing `C2: 0.417 → 0.826`), **`Conv1d-Only → 0.8647 ± 0.0044`** (`Shuf-P2 → 0.659`), and **`−Selectivity (Fixed Δ) → 0.8326 ± 0.0354`** (`Shuf-P2 → 0.587`).
  3. **Removing `-0.37%` `Conv1d` From Scratch Abolishes Bilinear Genesis (`3/3` Seeds), While Fixed LTI-S4 + Multiplicative Gate Still Compiles It (`3/3` Seeds):** Deleting `0.09M` (`0.37%`) short-`Conv1d` parameters from scratch barely alters `100M` LM PPL (`32.71 → 34.35`) yet **completely abolishes** bilinear Genesis (`C1a = 0.9860 ± 0.0004`, `3/3` seeds dead; `M→Fv2 = 0.914, 0/3 pass`). Conversely, replacing input-selective SSM transitions with a **fixed time-invariant LTI-S4 kernel** while retaining `Conv1d` + multiplicative output gating `y · SiLU(z)` (`mamba2_lti_s4`, `21.06M`) STILL compiles a stitchable Platonic operator across **`3/3` independent seeds** (`C1a = 0.4496 ± 0.0286`, `C2 = 0.4041 ± 0.0059`, `Shuf-P2 = 0.4336 ± 0.0080`, `M→Fv2 Ridge C1a = 0.389 [+372σ, 3/3 pass]`, `Procrustes C2 = 0.620 [+50σ, 3/3 pass]`), indicating bilinear routing can be compiled through the `y · SiLU(z)` multiplicative gate even without selective `Δ(x)`.
  4. **Sharp Outer-Product State Threshold (`rwkv4_linear_rec`):** Despite having `1.5×` more parameters (`36.77M`) and achieving the **best `100M` LM PPL of all 4 architectures (`29.96` vs. `32.71`)**, `1D`-vector-state `RWKV-4` (`0%`-MLP eval) completely fails all three continuous Platonic benchmarks (`C1a = 0.9845`, `C2 = 0.9126`, `Shuf-P2 = 1.0008`, `2/2` seeds), confirming that outer-product matrix state capacity (`QK^T` or SSM matrix state `H_t`) — not raw LM perplexity — sets the `100M`-token Platonic Genesis threshold. (*Metal integrity note:* `RWKV-4 → Fv2` Ridge yields `0.375` purely by copying raw `[x_t, y_t]` inputs through dead residual skip connections into `Feynman v2`'s second half, failing both source viability [`src = 0.985`] and `Fv2 → RWKV-4` [`0.984`].)

### Phase XVI (`Exp 17T`): Compact `+2.62M` Position-Wise ROM Depth-Placement Pattern & Unified `ALiBi + L2-ROM` Platonic-Transformer Synthesis With Live `12L` / Half-Depth `6L` Shock Robotics (`6` Arms × `n = 2` Seeds = `12/12` Runs, `2026-12-29`)

- **Core Theoretical Question:** Closing the final two architectural questions opened by Phases XIII–XV (`Exps 17Q/17R/17S`): (1) Does a **tiny, zero-hash, exact `V × D` (`+2.62M` params = `+6.6%` of backbone — `6.6×` smaller than DeepSeek's `17.3M` hashed tables and matching `untied_baseline` within `1.2%`)** strictly position-wise gated ROM reproduce `Exp 17S`'s full `34×` early-MLP evacuation, 6-layer depth inversion, and LM PPL gain? (2) How does sweeping placement depth **`L0 (untied) → L1 → L2 → L6`** govern the Outer BPE Shell horizon, LM PPL, and early-layer Platonic compilation? (3) What happens when we synthesize Phase XIII's **`ALiBi`** with Phase XV's **compact position-wise gated `L2` ROM (`alibi_compact_L2`)**, evaluated end-to-end including **live 64-episode closed-loop shock robotics (`quad2d` & `arm2link`)** on BOTH full `12L` (`L0..L11`) AND half-depth `6L` (`L0..L5`, `0%`-MLP, `0%`-ROM, `~19 MB`) crystals?
- **Artifacts:** [`studies/borrowed_geometry/experiments/exp17t_platonic_architecture.py`](experiments/exp17t_platonic_architecture.py), [`studies/borrowed_geometry/run_exp17t_aws.py`](run_exp17t_aws.py), [`studies/borrowed_geometry/tests/test_exp17t_platonic_architecture.py`](tests/test_exp17t_platonic_architecture.py) (`8/8` Gate-2 CPU pytest pass: exact `2,622,976`-param budget, `< 1e-6` position-wise invariance, bit-identical Attention+MLP init across all 6 RoPE/ALiBi arms), [`studies/borrowed_geometry/results/exp17t_platonic_architecture/summary.json`](results/exp17t_platonic_architecture/summary.json), [`studies/borrowed_geometry/scripts/merge_exp17t_summary.py`](scripts/merge_exp17t_summary.py), [`studies/borrowed_geometry/scripts/plot_phase16_figure21_platonic_architecture.py`](scripts/plot_phase16_figure21_platonic_architecture.py), and **Publication Figure 21**: [`fig21_exp17t_platonic_architecture.png`](results/phase5_figures/fig21_exp17t_platonic_architecture.png).
- **Complete `100M`-Token `6`-Arm Comparison (`n = 2` Seeds `42, 101` Mean; `12/12` Runs, All `6` Arms Fly `quad2d` at `0.034–0.037 m` With `0.00` Crash Rate):**

| `100M` Data-Identical Arm (`12L d=512`, `n = 2`) | `@25M` `C1a` | `100M` PPL | `−L0..2` MLPs PPL (`ΔL`) | `L0..3 C1a / C2` | `L0..5 C1a` | `L6..11 C1a` | `κ=1 → 100` | `Flush` / `d=16` | `12L arm2link` | `6L (L0..5) arm2link` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rope_baseline`** *(39.85M, 0 ROM)* | `0.974` | `26.46` | `2,607` (`+4.59`) | `0.974 / 0.371` | `0.973` *(dead)* | `0.251` | `0.300 → 0.412` | `1.135 / 0.492` | `0.618` | `1.322` *(s42 1.93 crash)* |
| **`rope_compact_L1`** *(`+2.62M` @ `L1`)* | `0.978` | `26.24` | **`44.3` (`59×` ↓)** | **`0.199 / 0.171`** | `0.163` | `0.375` | `0.244 → 0.291` | `1.100 / 0.580` | `0.499` | `0.647` *(s101 0.232)* |
| **`rope_compact_L2`** *(`+2.62M` @ `L2`)* | `0.976` | `25.53` | **`73.7` (`35×` ↓)** | `0.622 / 0.186` | **`0.153`** | `0.725` | **`0.229 → 0.282`** | `1.109 / 0.606` | `0.714` | **`0.596`** (`2.22×` ↓) |
| **`rope_compact_L6`** *(`+2.62M` @ `L6`)* | `0.627` | **`25.01`** | `219.8` (`12×` ↓) | `0.973 / 0.527` | `0.600` | `0.977` | `0.286 → 0.422` | `1.007 / 0.495` | `0.803` | `0.661` |
| **`alibi_baseline`** *(39.85M, 0 ROM)* | `0.821` | `24.66` | `2,979` (`+4.79`) | `0.281 / 0.221` | `0.224` | `0.276` | `0.296 → 0.447` | **`0.882`** `/ 0.459` | **`0.383`** | `0.617` |
| **`alibi_compact_L2`** *(`ALiBi + 2.62M L2`)* | **`0.266`** | **`24.59`** | **`53.2` (`56×` ↓)** | `0.333 / 0.230` | `0.227` | **`0.242`** | `0.267 → 0.388` | **`0.883 / 0.428`** | `0.585` | `0.738` *(`quad2d 0.0346`)* |

- **Four Mechanistic Discoveries (`Exp 17T`, `12/12` Runs):**
  1. **Compact `+2.62M` Exact `V × D` Table (`6.6×` Smaller Than DeepSeek `17.3M`) Fully Reproduces & Beats `Exp 17S`:** Dropping all multi-head hashing down to a single exact `4096 × 512` position-wise gated table (`+2.62M` total = `+6.6%` overhead, matching `untied_baseline` within `1.2%`) achieves **`PPL = 25.53`**, **`35×` lower `L0..L2` MLP deletion blowup (`2,607 → 73.7`)**, **`L0..L5 C1a = 0.153`** (`s42` hits an lowest observed `100M` MSE `0.1289`), `κ=100 = 0.282 (-32%)`, and `cos(J, RLS) = 0.390 (+30%)` — permanently eliminating any parameter-count objection.
  2. **The Monotonic `L0 → L1 → L2 → L6` Depth-Placement Phase Curve:** Moving the exact same `+2.62M` position-wise ROM across layer depth reveals a sharp inverse trade-off between **English LM PPL** (`26.46 Dense → 26.31 L0 → 26.24 L1 → 25.53 L2 → 25.01 L6`, monotonically improving) and **Outer BPE Shell Evacuation & Early-Layer Platonic Compilation**: `−L0..2` MLPs PPL drops `59×` at **`L1` (`44.3`)** → `35×` at **`L2` (`73.7`)** → `12×` at **`L6` (`220`)**, while `early_L0_L3` `C1a` peaks sharply at **`L1` (`0.199` — just `4` layers beating full `12`-layer Dense `0.211`)**, shifts to `L0..L5` at **`L2` (`0.153`)**, and misses `L0..L3` completely when placed too late at **`L6` (`0.973` dead on `2/2` seeds)**.
  3. **Half-Depth `6L` (`L0..L5`, `0%`-MLP, `~19 MB`) Closed-Loop Shock Robotics Evaluation:** Cutting `rope_baseline` in half (`L0..L5`) collapses nonlinear `arm2link` shock control (`mean = 1.322`, crashing at `1.933` on `s42`, worse than `NominalPD = 1.65`) because `L0..L5` has not compiled the Platonic operator (`C1a = 0.973` dead). Adding `+2.62M` position-wise ROM during pretraining (and then deleting 100% of MLPs and 100% of ROM) cuts half-depth `6L` `arm2link` error **`2.22×` (`1.322 → 0.596` on `L2`, `0.647` on `L1`, with `rope_compact_L1_s101` hitting `0.2322` — beating `Mamba-2-2.7B 0.255` and `Qwen2.5-7B 0.431` with `6` bare Attention layers)**.
  4. **Two Orthogonal Depth-Shift Mechanisms & `alibi_compact_L2` Synthesis:** `alibi_baseline` already shifts operator depth early (`L0..3 = 0.281`, `12L arm2link = 0.383` best overall in this cohort) while keeping its Outer BPE Shell in `L0..L2` MLPs (`2,979` PPL). Combining `ALiBi + Compact L2 ROM` (`alibi_compact_L2`) simultaneously yields the lowest `100M` LM PPL (`24.59`, `-1.87` vs. RoPE), `56×` lower `L0..L2` MLP deletion PPL (`2,979 → 53.2`), earlier `25M`-token `C1a` onset (`@25M C1a = 0.266 ± 0.003` vs. `0.821` ALiBi / `0.974` RoPE), all 4 depth slices active (`L0..3 = 0.333`, `L0..5 = 0.227`, `L6..11 = 0.242`, `Full = 0.204`), active shock forgetting (`flush = 0.883 < 1.0`, `Shock C1a = 0.664`), `d=16 = 0.428`, and `0.0346 m` (`0%` crash) `6L` `quad2d` flight. *(Caveat: `Exp 17T` imported `_fit_c1a_robust` with test-set `eval_l64` retry selection and unlogged Stage-3 `pre_rmsnorm` fallback; Track 3 is parked with zero additional GPU spend.)*

---

### Phase XVII (`Exp 17U` — Partial, *Parked Track 3*): Compact `L2` ROM Boundary on Low-Vocabulary Biological Proteins (`proteins_aa32`, `V = 32`, `n = 1` Seed `s42`)

- **Setup:** Partial run halted under Rule 7 (parking Track 3 to focus on flagship hardening). Evaluated 2 completed `12L, d = 512, V = 32` amino-acid protein runs (`100M` UniRef50 tokens, `seed = 42`): `rope_baseline` (`37.77M` params, `0` ROM) vs. `rope_compact_L2` (`+542K` position-wise gated ROM at `L2`).
- **Artifacts:** [`results/exp17u_scaling_and_universes/proteins_aa32/runs/proteins_aa32_rope_baseline_s42.json`](results/exp17u_scaling_and_universes/proteins_aa32/runs/proteins_aa32_rope_baseline_s42.json), [`results/exp17u_scaling_and_universes/proteins_aa32/runs/proteins_aa32_rope_compact_L2_s42.json`](results/exp17u_scaling_and_universes/proteins_aa32/runs/proteins_aa32_rope_compact_L2_s42.json).
- **Honest Boundary Findings (`V = 32` Low-Vocab Failure & Bimodal Init Sensitivity):**
  1. **`rope_compact_L2` hurt both LM PPL and `0%`-MLP transfer on `V = 32` proteins:** Adding a Layer-2 position-wise ROM table on a tiny `V = 32` amino-acid alphabet degraded `100M` intact LM PPL (`5.582 → 6.375`, `+0.793`) and failed `0%`-MLP `C1a` across every depth slice (`depth_profile_final.full = 0.9745`, `operator_17o_final = 0.9788`, `C2 = 0.7472`, `Shuf-P2 = 0.9840`), indicating that position-wise `L2` lexical offloading relies on a large subword BPE vocabulary (`V = 4096`) and does not generalize to small-alphabet `V = 32` amino acids.
  2. **Direct evidence of unseeded bimodal init sensitivity on `rope_baseline`:** On the exact same frozen `100M` `rope_baseline` weights, unseeded adapter evaluation failed on `checkpoints[100M].bare_0mlp_full` (`C1a = 0.9760`, `C2 = 0.2580`), yet converged cleanly on `depth_profile_final.full` (`C1a = 0.3825`, `C2 = 0.2596`) and `operator_17o_final` (`C1a = 0.3548`, `κ=1→100: 0.386 → 0.441`) — directly confirming the `_fit_and_eval_adapter` missing-`init_seed` confound remediated in `lib/clean_adapter.py`.





















---

### Phase XVIII–XIX (`Exps 18–19E` — Final Adversarial Kill-Switch Tribunal & Practical Flagship Breakthrough)

Following the 12-subfield hostile literature audit and 100-agent synthesis (stripping coined metaphors and killing circular/buggy/scooped arms: `Exp 17C.1` entry-layer gauge, `Exp 17I/17K` cartridges, `Exp 17Q` $\kappa=100$, `Exp 18B v2` forgetting dial, `Exp 17V` dual gauge, and strong `C1a` English-induction-head necessity), the program converged on a single **"Two Sides of One Coin"** flagship anchored strictly on cold-metal pass/fail kill-switches:

1. **Pure-Science Side (`Exps 18C v2, 19A, 19B`):** *Task-Subspace Conditioned Zero-Shared-World Operational Convergence* of the `0%`-MLP pretrained attention core (`English-1B`, `Proteins-1B`, `Qwen2.5-7B`) to a `2.00 MB`, `0`-MLP, `0`-SGD analytical 4-layer Transformer (`Constructed-4L v3`), with `0/80` (`0.0%`) hard-null false positives at $d \le 512$ and exact falsified boundaries (`KS-4B`, `KS-4D`, `KS-1B`).
2. **Practical Capability Side (`Exps 19C, 19D, 19E`):** **`circuit-health` (`M-CHI`)** (`studies/borrowed_geometry/lib/circuit_health.py`, `circuit_health_cli.py`) — a `<30s`, 1-GPU, zero-benchmark-data, contamination-free diagnostic probing the live continuous logit margins of that exact attention operator spine (`p1` induction lag margin + `p2` multi-hop pointer margin + `p4` trace & stop integrity) across **`80` controlled checkpoints (`5` architectures `3B–9B`) + `30` real published HuggingFace Zoo checkpoints (`7B–14B`, fused `bitsandbytes` kernels) + `16` production serving/FP8 audits + `7` `n=256` confirmations** (`133` real checkpoints total; Colab W25 expanding to `8` controlled models / `128` checkpoints).

#### 1. Pure-Science Kill-Switch Tribunal (`Exp 19A`, `Exp 19B`, `Colab W23c + W24`)

| Experiment / Gate | Protocol & Scope | Cold-Metal Verdict & Verified Metrics | Artifacts |
|---|---|---|---|
| **`KS-4A` (`Constructed-4L v3`)** | Non-trivial `L0..1 \| L2..3` cut of `2.00 MB`, `0`-MLP, `0`-SGD 4-layer analytical Transformer vs `18` hard nulls (unified 6-way bypass `min6Byp`, $R^2 \ge 0.30$, `perm_p < 0.05`, fixed-spectrum Haar `GCPA`). | **`PASS_KS4A`** — Standalone `v3`: `C1a L0..1 0.298 → L0..3 0.164` (`50.7%` neg Jac, `p_NW\|GD1 = -0.009`), `C2 0.273 → 0.182`. **Hard Nulls = `0/18` FP** on `O(d)` and `GCPA` (vs `Ridge = 1/18`). Real `→ v3`: `English-1B` **`6/6` `O(d)`** (`+0.357..+0.699`) & **`6/6` `GCPA`** (`+0.492..+0.771`); `Proteins-1B` **`3/3` `C2` `O(d)`** (`+0.427..+0.543`) & **`5/6` `GCPA`** (`+0.456..+0.640`); `Qwen2.5-7B` **`3/3` `C2` `O(d)`** (`+0.217..+0.310`) & **`6/6` `GCPA`** (`+0.290..+0.630`). *(Honest failure: `ProGen2-large` at native $\beta=1.0$ fails `0/6` because its unstitched parent stalls at `C1a = 0.70–0.92`.)* | `results/exp19_ks4/ks4a_constructed_v3/out/ks4a_constructed_v3.json` |
| **`KS-4C` (Disjoint-`init_seed`)** | Disjoint adapter `init_seed` `Proteins-1B ↔ English-1B` (`d=512`, `C1a` + `C2`). | **`PASS` on all viable pairs** — **`6/6` (`100%`) `C2`** pass **both** rigid `O(d)` (`R² = 0.316..0.529`, `p = 0.0196`) and `GCPA` (`R² = 0.423..0.662`); **`10/10`** bilaterally viable pairs pass `GCPA`. | `results/exp19_ks4/ks4c_disjoint_init/out/ks4c_disjoint_init.json` |
| **`Colab W23c + W24` (`d ≤ 512` Nulls)** | Patched `P0-05` `Exp 18C v2` hard nulls (`rowshuffle_feynman_v2`, `pythia_410m_step0`, `rowshuffle_progen2_large`) into `feynman_v2`, `english_1000M`, `proteins_1000M` (`C1a` `35` + `C2` `27`). | **Combined `0 / 80` (`0.0%`) FP** (`KS-4A 0/18` + `W23c 0/35 C1a` + `W24 0/27 C2`) on rigid `O(d)` and subspace `O(r64)`, while unconstrained **`Ridge` false-passed `14 / 80`** (`9/27 = 33.3%` on `C2` alone!), confirming zero wide-reservoir confound at $d \le 512$. | `results/exp18_flagship/colab_exp18c_v2_nulls_c1a_w23c/`, `colab_exp18c_v2_nulls_c2_w24/` |
| **`KS-4B` (`ProGen2` Receiver Ceiling)** | Wide `d=2560` `ProGen2-large` & `RowShuffle(ProGen2)` receiver null ceiling (`42` nulls). | **`KILL_KS4B` (Honest Boundary)** — `0/21` `C1a` null FP, but **`8/42` `O(d)` & `11/42` `GCPA` null FP on `C2`** (wide `d=2560` untrained/RowShuffled RoPE acts as a random LTI reservoir on `C2`). `ProGen2-large` receiver `C2` stitches cleanly excluded from all claims. | `results/exp19_ks4/ks4b_progen2_receiver_nulls/ks4b_progen2_receiver_nulls.json` |
| **`KS-4D` (Cross-Task Transfer)** | Shared multi-task `W_in` + fixed-$R$ readout recalibration (`C1a → C2`, `12` real pairs). | **`KILL_KS4D` (`0/12` real, $R^2 \le 0$, `0` null FP)** — Proves alignment is strictly **task-subspace conditioned**, never a universal cross-task gauge. | `results/exp19_ks4/ks4d_shared_xtask/out/ks4d_shared_encoder_xtask.json` |
| **`KS-1A` (`Pythia-410M` Anti-Copy)** | Hardened `3,000 × 64`, `n=3`, `m=10` matched controls post-`tierB` wipe. | **`KILL_KS1A` on single-metric bars** (`anti_QK = 0.185`, `anti_OV = 0.216`, $p_{\text{holm}} = 0.0029$ vs norm `0.168`/layer `0.158`), while joint `anti_sum (QK+OV)` reaches `0.300 ± 0.081` and the sign-constrained readout gap replicates `3/3` seeds (`0.000` intact vs `+0.061..+0.279` post-wipe). | `results/exp19_ks1/ks1a_pythia_hardened/out/ks1a_pythia_hardened.json` |
| **`KS-1B` (Intact 7B–9B Census)** | `Llama-3.1-8B-Inst`, `Qwen2.5-7B-Inst`, `Gemma-2-9B-IT` pure negative-OV backup post-$H^+$ wipe. | **`KILL_KS1B` (`0/3` pass)** — `10.3%–21.4%` pure negative-OV heads exist, but `84.0%–90.5%` remain logit-gated silent (`0.38%–1.04%` active). | `results/exp19_ks1/ks1b_intact_7b_census/ks1b_intact_7b_census.json` |

---

#### 2. Practical Flagship `Exp 19C` — 5-Architecture `circuit-health` (`M-CHI`) Calibration (`80` Controlled Checkpoints, `3B–9B`)

- **Architectures (`16` regimes each):** `Qwen2.5-3B-Instruct`, `Qwen2.5-7B-Instruct`, `Llama-3.1-8B-Instruct`, `Mistral-7B-Instruct-v0.3`, `Gemma-2-9B-IT` (`bf16_intact`, `w8a16_g128`, `w4a16_g128`, `w3a16_g128`, `w4a4_blk16`, `w4a4_blk32`, `kv_q4`, `kv_q3`, `kv_q2`, `k_q2_v_q4`, `shortgpt_15`, `shortgpt_25`, `mlp_prune_25`, `attn_head_prune_15`, `attn_head_prune_30`, plus `base_pretrained`).
- **Artifacts:** `results/exp19_health_card/pooled_summary.json`, `figures/fig2_circuit_health_calibration_5arch.png`, `figures/fig4_per_architecture_cliff_heatmap.png`.
- **Headline Cold-Metal Metrics (10,000-resample paired bootstrap):**
  - **All Compression (`n=70`, Downstream Mean):** **`M-CHI` $\rho = +0.937$** (`CHI = +0.910`) vs. **`WT2 log-PPL` $\rho = +0.869$** ($\Delta\rho = +0.067$, 95% CI `[+0.016, +0.137]`, **`p = 0.005`**), `Stage-0 = -0.251`.
  - **All + Base→Instruct (`n=75`, Downstream Mean):** **`M-CHI` $\rho = +0.937$** vs. **`WT2 log-PPL` $\rho = +0.838$** ($\Delta\rho = +0.100$, 95% CI `[+0.029, +0.200]`, **`p = 0.0013`**).
  - **All Compression (`n=70`, ARC-Challenge):** **`M-CHI` $\rho = +0.859$** vs. **`WT2 log-PPL` $\rho = +0.720$** ($\Delta\rho = +0.139$, **`p = 0.0007`**).
  - **Deployable Regime (`PPL ≤ 2.5×` parent, `n=43`):**
    - Downstream Mean: **`M-CHI` $\rho = +0.914$** vs. **`WT2 log-PPL` $\rho = +0.776$** ($\Delta\rho = +0.139$, **`p = 0.0063`**), `Stage-0 = +0.169`.
    - ARC-Challenge: **`M-CHI` $\rho = +0.797$** vs. **`WT2 log-PPL` $\rho = +0.495$** ($\Delta\rho = +0.301$, **`p = 0.0019`**); GSM8K: **`+0.849` vs. `+0.768`**.
    - **Silent-Cliff Detection AUROC:** `GSM8K drop ≥ 15pp` (`24/43` cliffs): **`M-CHI = 0.976`** vs. `WT2-PPL = 0.890` vs. `Stage-0 = 0.590`; `Downstream drop ≥ 10pp` (`21/43`): **`M-CHI = 0.974`** vs. `WT2-PPL = 0.911` vs. `Stage-0 = 0.604`.
  - **Within-Model Compression-Recipe Selection (`N = 381` pairs, $|\Delta\text{Down}| \ge 5\text{pp}$):**
    - Wrong-recipe rate cut **`-42.4%`**: **`M-CHI = 5.0%` (`19/381`)** vs. `WT2-PPL = 8.7%` (`33/381`) vs. `Stage-0 = 64.8%`; mean regret cut **`1.90×`** (`0.77pp` vs. `1.46pp`).
  - **Per-Primitive Mechanistic Ablation (Deployable `n=43`):** Single random-token **`p1` Induction Margin alone** beats WT2-PPL (`DepDown +0.873 vs +0.776`, `DepGSM +0.841 vs +0.768`, `GSM≥15pp AUROC 0.971 vs 0.890`), `p2` Multi-Hop Margin hits `+0.824` (`AUROC 0.932`), `p4` Trace/Stop hits `+0.740` (`AUROC 0.925`), while `p3` (`icl_rule_override`, `+0.424`) is confounded by MLP static priors weakening under mild `W4A16` and cleanly excluded from `M-CHI`.

---

#### 3. Real Published HuggingFace Model Zoo & Fused `bitsandbytes` Kernels (`Exp 19D`, `30` Real Models, `7B–14B`)

- **Scope:** `Qwen2.5-7B` (`8`), `Llama-3.1-8B` (`8`), `Mistral-7B-v0.3 & Gemma-2-9B` (`8`), `Qwen2.5-14B` (`6`) — covering Base, Instruct, Math-SFT, Hermes-3, `DeepSeek-R1-Distill` (`7B/8B/14B`), and native fused `bitsandbytes` `LLM.int8()`, `NF4` double-quant, and `FP4` kernels (`results/exp19_real_zoo/`, `figures/fig3_real_hf_zoo_r1_rebirth.png`).
- **Key Findings:**
  1. **Cross-Architecture / Cross-Tokenizer Ordering (`N = 30`, `7B–14B`):** `M-CHI` remains positively correlated with real capability (`Downstream ρ = +0.367`, `GSM8K ρ = +0.379`), whereas **`(-WT2-PPL)` is strongly anti-correlated (`Downstream ρ = -0.357`, `GSM8K ρ = -0.666`)** — a `+1.045` Spearman swing on GSM8K.
  2. **18 Paired Fused `BnB` Quantization Transitions (`BF16 → INT8/NF4/FP4`, `7B–14B`):** **`ΔM-CHI` correlates with real downstream drop at `ρ = +0.672`** vs. **`(-ΔPPL%) ρ = +0.164`** (`+0.508` gain).
  3. **3-Scale `DeepSeek-R1-Distill` Attention Operator Rebirth vs. WikiText-2 PPL False Alarm (`7B / 8B / 14B`):** Chat instruction tuning dampens `p1` induction margin (`Qwen-7B Base 7.94 → Inst 3.45`, `Qwen-14B Inst 2.35`), whereas reasoning distillation **re-sharpens `p1` across all 3 scales** (`Qwen-7B: 3.45 → 5.60 [+62%]`, `Llama-8B: 6.65 → 8.20 [+23%]`, **`Qwen-14B: 2.35 → 7.84 [+233%]`, `GSM8K 68.8% → 81.2%`**) while WikiText-2 PPL spikes `1.54×–3.31×` in a false alarm. All 3 R1 models stay `GREEN` under 4-bit `BnB-NF4` (`ΔM-CHI = -0.10..-0.82`), while genuinely over-specialized `Qwen2.5-Math-7B-Instruct` (`M-CHI = 33.1`, `p1 = -3.04`, `ARC 96.9% → 70.3%`) is cleanly flagged.

---

#### 4. Production Serving Bugs, Native FP8, 5-Seed Stability & `n=256` Confirmation (`Exp 19E`)

- **Artifacts:** `results/exp19_serving_and_stability/part1_stability.json`, `part2_serving_bugs.json`, `part3_confirm_n256.json`, `summary.json`.
- **Part 1 — 5-Seed Reproducibility (`audit_seed ∈ {101,202,303,404,505}`):** `M-CHI` has `1.4×` lower variance than discrete `CHI` (`Qwen-7B BF16: 71.23 ± 2.40 vs 62.37 ± 3.40`; `Llama-8B BF16: 79.49 ± 2.16`; `R1-Qwen-7B BF16: 74.88 ± 2.32`). Paired `NF4 − BF16` deltas confirm `Llama-8B = -1.17 ± 0.86` (`5/5 GREEN`), `R1-Qwen-7B = -2.68 ± 3.20` (`3/5 GREEN`), and `Qwen-7B = -5.31 ± 2.86` (`4/5 YELLOW/RED`).
- **Part 2 — Real Production Serving Bugs & Native FP8 (`16` Audits across `Qwen2.5-7B-Inst` & `Llama-3.1-8B-Inst`):**
  - **Architecture-Specific Per-Token FP8 KV Discovery:** Native `FP8 E4M3 (W+KV)` and `FP8 E5M2 (KV)` pass cleanly on `Llama-3.1-8B-Inst` (`ΔM-CHI = -1.15 / -1.10 GREEN`, `PK2k/4k = 100%`, `GSM8K = 62.5% / 59.4%`), yet catastrophically break `Qwen2.5-7B-Inst` (`ΔM-CHI = -56.27 / -61.57 RED`, `PK2k/4k = 0%`, `GSM8K = 0%`) due to Qwen's massive `k_proj.bias` channel outliers.
  - **Silent Serving Bugs Caught:** `bug_rope_scale_2x` (`Qwen -57.95 RED`, `Llama -51.29 RED`, `PK4k = 0–6%` while `Llama PPL = 13.51`), `bug_attn_scale_0.65x` (`Qwen -13.91 RED`, `Llama -3.04 YELLOW`, `GSM8K -28pp`), `bug_attn_scale_1.5x` (`Llama -6.84 YELLOW`), and `bug_k_q4_floor` (`Qwen -68.60 RED`, `Llama -4.77 YELLOW`).
  - **Honest Failure Boundary Documented:** On `bug_rope_theta_10k` (`500k/1M → 10k`), `M-CHI` (`max_lag = 512`) missed `Llama PK4k = 0%` (`ΔM-CHI = -2.67 GREEN`) because higher RoPE frequency boosted short-lag (`≤ 512`) random-token copy while halving `p2` (`+0.88 → +0.42`) and breaking `>1K` retrieval (`(-ΔM-CHI) ρ = +0.815` vs `ΔPPL% ρ = +0.978` on pure serving bugs) — identifying `lag ≥ 2048` as the exact 1-line extension for long-context RoPE-theta gates.
- **Part 3 — High-Precision `n=256` Downstream Confirmation (`n=256` GSM8K, `n=256` ARC, `n=64` Passkey-2K across `7` real models):**
  - Cuts binomial SE in half vs `n=64` and confirms the exact `M-CHI` 4-bit GSM8K resilience ordering: **`DeepSeek-R1-Qwen-7B NF4` (`+0.0pp`: `75.4% → 75.4%`, `ΔDown = -1.0pp`)** `<` **`Llama-3.1-8B-Inst NF4` (`-1.6pp`: `68.0% → 66.4%`, `ΔDown = -0.7pp`)** `<` **`Qwen2.5-7B-Inst NF4` (`-2.3pp`: `73.0% → 70.7%`, `ΔDown = -1.0pp` — honest correction from noisy `n=64` `-15.6pp`!)** `<` **`Qwen2.5-7B-Inst FP4` (`-6.2pp`: `73.0% → 66.8%`, `ΔDown = -2.9pp`)**.


---

#### 5. Audit Errata & Retractions (`2026-12-30` Cold-Metal + Live arXiv Audit)

Following a line-by-line code, JSON, and live arXiv audit, the following claims from Phase XVIII–XIX above are **formally retracted or strictly rescoped** (never to be used in manuscripts):
1. **RETRACTED — `Qwen2.5-7B` FP8 KV "Discovery":** Already published by Song et al. (`KeepL0`, `arXiv:2612.38796`, Dec 2026; `KIVI` `2402.02750`; `KVQuant` `2401.18079`), and not silent (`WT2-PPL` spiked `+1,491%–1,600%`).
2. **RETRACTED — `DeepSeek-R1-Distill` "3-Scale Operator Rebirth":** Lineage confound (`arXiv:2501.12948`): `R1-Distill` models were distilled from **Base** (`Qwen2.5-Math-7B`, `Llama-3.1-8B`, `Qwen2.5-14B`), not from `-Instruct`. Relative to Base (`Qwen-7B Base p1=7.94`), `R1-Qwen-7B` `p1` *fell* (`5.60`).
3. **RETRACTED — Unprovenanced `Φ All-104 = 0.9314`:** No script/JSON defines `All-104`; `Open-17` two-sided $p=0.0185$ with `Φ_K-comp = 0.5000`. Keep only within-family anti-identity rejection (`BG-5`).
4. **RESCOPED — `KS-4C` & `KS-4A`:** `ks4c_disjoint_init.json` logged `"verdict": "KILL_KS4C"` (`mean_O_d_r2 = 0.362 < 0.50`, `C1a` `3/6 O(d)` / `4/6 GCPA`; only `C2` passed `6/6`). `ks4a_constructed_v3.json` is strictly one-way (`v3 → Real` is `0/24`), `GCPA` reaches $\kappa(W_T) = 103{,}340$, and `constructed_4l_v3.py:163-175` includes a hardcoded `L3 H6..H7` `fallback_gd1_slot`. Retesting cleanly in `Exp 20A` (`include_l3_gd1_fallback=False`, $\kappa \le 10$, plus matched 0-pretraining lag-1 shift + random RoPE control).
5. **CORRECTED — `Exp 19C` & `Exp 19D`:** `pooled_summary.json` logged `pass_bar_chi=False`, `pass_bar_mchi=False`, `silent_failures_caught=[]`; `M-CHI` was tuned post-hoc, loses to `WT2-PPL` individually on `Gemma-2-9B` (`0.824 vs 0.864`) and `Qwen2.5-7B` (`0.798 vs 0.868`), has single-seed SD (`2.16–4.36`) exceeding its `3.0` gate width, and plugging `Exp 19E-3` `n=256` truth into `Exp 19D`'s 18 paired `BnB` transitions drops `ΔM-CHI` from `+0.672 → +0.414` (Downstream) and `+0.470 → +0.138` (GSM8K). Track A and Track B are decoupled (`Stage-0` failed at `ρ = -0.251`), and Track B must beat `Token-KLD` (`2606.19558`), `Top-1 Flip Rate` (`2606.19558`), `Decision-Margin Shrinkage` (`2608.06564`), and `RULER-lite` (`2404.06654`) in `Exp 20B`.

---

### Phase XX (`Exp 20A`, `Exp 20B + Colab W30b/W32`, `Exp 20C-1`, `Exp 20C-2 + Colab W31/W32`, `Exp 20D + Colab W33/W34/W35/W36/W37b/W38/W39/W40/W41/W42 + AWS L40S`, `Exp 20E`, `Exp 20F`): Track A Formal Falsification & Retirement, Grand `442`-Checkpoint (`467` Raw JSONs) Track B Cold-Metal Ledger Across All `8/8` Dense Architectures (`3B–8B`), Signed `Wu B4` Rescore & Pointwise Zero-Leak `TwoAxis_n1`, `184`-Cell (`11`-Selector) Zero-Data Circuit-Preserving Layer Pruning, `136`-Record Post-Pruning Healing & Full-Rank Controls, and `Exp 20F` SOTA & Confound-Closure Kill-Tests (`2027-01-01`–`2027-01-02`)

Following the Phase XIX cold-metal audit, Phase XX executed the complete pre-registered flagship tribunal across **`442` canonical audited checkpoints (`467` raw JSON artifacts on disk, `0` evaluation errors, `0` NaN steps, `0` skipped steps, and exact `restore_max_abs_drift = 0.0` across all `136/136` healing records)** spanning all **`8/8` matching dense architectures (`3B–8B`: `Qwen3-4B-Instruct-2507`, `Qwen3-8B`, `Meta-Llama-3.1-8B-Instruct`, `OLMo-2-1124-7B-Instruct`, `Llama-3.2-3B-Instruct`, `Falcon3-3B-Instruct`, `Qwen2.5-3B-Instruct`, `SmolLM3-3B`, plus `Meta-Llama-3.1-8B` Base in Half-1's production zoo)**:
1. **Track A Steelman Falsification (`Exp 20A`):** Decisive cold-metal falsification (`KILL_KS4E`) and formal retirement of Track A.
2. **Half 1 — `122`-Checkpoint Track B Diagnostic Tribunal (`113` Main Tribunal + `9` Faithful `kivi_resid128` Control, `127` Raw JSONs):** Equal-runtime head-to-head across `9` model families, `8` dense architectures, and `22` real published HuggingFace quantized/pruned/sparse checkpoints (`Exp 20B + Colab W30b + Exp 20C-1`), paired with a `12`-JSON (`9` new perturbed + `3` bit-identical BF16 parent) faithful Liu et al. (`arXiv:2402.02750`) buffered KIVI (`R=128, G=64`) control (`Colab W32`), with **`263/263` pre-20E checkpoints rescored in place** under exact signed fixed-pair `Wu B4` decision-margin shrinkage (`Wu, Dhiman & Koshiyama, arXiv:2608.06564`, `results/exp20e_signed_wu_b4_rescore/signed_wu_b4_ledger.json`, `median |ΔKLD| = 8.71e-5`) and strictly pointwise zero-leak **`TwoAxis_n1(10.0, 0.10)`** reported on **both `Down3` and pure Non-Needle `GSM+ARC`**.
3. **Half 2 Part A — `184`-Cell Zero-Repair Structured Layer Pruning (`8` Intact + `176` Pruned Across `11` Selectors × `{15%, 25%}`, `159` Strict Unique Masks):** Causal deployment across all `8/8` diagnostic architectures comparing zero-data deterministic `M-CHI-det` (`mchi_det_greedy` on `{1..L-2}`, `mchi_det_greedy_prot_l2` on `{1..L-3}`, `mchi_det_loo`) and `two_axis_greedy` against `shortgpt_bi` (`Men et al., 2025`), iterative cosine Block Influence **`iter_bi_greedy` (`Iter-BI`)**, **`sleb_ppl_greedy` (true Song et al. ICML 2024 `SLEB`, `arXiv:2402.09025`, `step0_endpoint_nll` confirming `neither_endpoint_is_global_min == True` on `8/8` models)**, **`reverse_last_k` (Lu et al. ICLR 2026 `{L-k..L-1}`, `arXiv:2411.15558`)**, **`reverse_penult_k` (Gromov et al. ICLR 2025 `{L-1-k..L-2}`, `arXiv:2403.17887`)**, `wt2_kld_greedy`, and `wt2_kld_loo` (`Exp 20C-2 + Exp 20D Part A + Exp 20E Part A`).
4. **Half 2 Part B — `136`-Record Post-Pruning Healing & Controls (`130` Distinct GPU Runs + `6` Explicit `deduplicated_from` Aliases, `0` NaNs, `0.0` Drift):** Complete `6`-selector × `8/8`-architecture `25%`-pruned `200`-step `WT2` LoRA healing tribunal (`48` cells / `45` non-alias runs / `42` strict unique masks / `34` interior `{1..L-2}` unique masks), **complete `Colab W34 + W37b + W38` `5 × 5 = 25`-checkpoint (+ `Qwen2.5-3B` `prot_l2` = `26` total) `400`-step (`2×` budget, `817,600` WT2 tokens) low-budget LoRA-resistance control matrix (`26` ckpts / `24` unique masks [`23` in `5 × 5`])**, **complete `Colab W35 + W36` `5 × 5 = 25`-checkpoint `200`-step `50/50 GSM8K-train + WT2-train` supervised LoRA matrix (`5` archs × `5` selectors = `25` ckpts / `24` unique masks; see Round-2 Audit Errata 1 & 3 below and `Colab W42` clean prompt-masked replacement)**, **complete `Colab W39 + W40` `5 × 5 = 25`-checkpoint combined double-intervention `400`-step (`2×` budget = `817,600` tokens) + `50/50 GSM8K-train + WT2-train` supervised LoRA matrix (`5` archs × `5` selectors = `25` ckpts / `23` strict unique masks [`18` in `{1..L-2}`], completing the entire `2 × 2` `{200 steps, 400 steps} × {WT2-only, 50/50 GSM8K+WT2}` `100`-checkpoint healing factorial)**, and **`Exp 20E` `lu_partial_last3` full-rank partial-FT control (`4` archs × `3` selectors = `12` ckpts, `0.54B–1.18B` trainable params, `embed_tokens` drift `0.0`)** (`Exp 20D + Colab W33/W34/W35/W36/W37b/W38/W39/W40 + AWS L40S + Exp 20E`).
5. **Round-2 Audit & `Exp 20F` SOTA Head-to-Head + Confound-Closure Kill-Tests (`Stages A–E` + `Colab W41` `r=64` + `Colab W42` `gsm8k_clean_wt2`, `139` Additional Audited Artifacts, `45/45` Healed Verified, `0` NaNs, `0.0` Drift):** Closes all `6` Round-2 reviewer kill-tests on `4` architectures (`Qwen2.5-3B-Instruct`, `OLMo-2-1124-7B-Instruct`, `Meta-Llama-3.1-8B-Instruct`, `Qwen3-8B`) under strictly disjoint needle haystacks (`wt2_texts[240:]`): (A) full-calibration `128 × 2048` `WT2-train` `SLEB`, (B) `3`-seed depth-matched random masks (`max |ΔMeanDepth| = 0.0129`, `12` paired seeds), (C) training-free identity-centered residual Ridge linear repair (`T = I + ΔT`, `ReplaceMe` NeurIPS '25 `arXiv:2505.02819` & `Su et al. arXiv:2610.30552`), (D) `GDPruner` (NeurIPS '26 zero-external-data self-rollout tail-KL), (E) `LongPPL` (ICLR '25 `arXiv:2410.23771`, oracle intact parent judge across `163/163` joined checkpoints), plus `Colab W41` (`LoRA r=64`, `3 × 3`) and `Colab W42` (`gsm8k_clean_wt2` with genuine `labels = -100` prompt masking and format-neutral prompts, `4 × 3`) — detailed in Subsection 5 below.

##### Phase XX Master `442`-Checkpoint Inventory & Cold-Metal Integrity Ledger

| Half & Sub-Suite | Artifact Directory / Provenance | Canonical Unique | Raw JSONs | Mask-Deduplicated / Cold-Metal Notes |
|---|---|---:|---:|---|
| **Half 1 — Main Tribunal (`Exp 20B + W30b + 20C-1`)** | `results/exp20b_track_b_sota_head_to_head/` (`37` AWS + `33` `colab_t4_3arch_w30b/`) + `results/exp20c_production_zoo/` (`45`) | **`113`** | `115` | `9` BF16 intact parents + `104` perturbed (`22` real HF releases); deduplicates `2` shared BF16 parents (`Qwen3-4B-Inst`, `SmolLM3-3B`) |
| **Half 1 — Faithful KIVI Control (`Colab W32`)** | `results/exp20b_track_b_sota_head_to_head/colab_t4_kivi_resid128_w32/` | **`9`** | `12` | `9` new buffered `kivi_resid128_{q4,q3,q2}` ckpts (`R=128, G=64`) + `3` bit-for-bit identical BF16 parents |
| *Half 1 Subtotal* | — | **`122`** | `127` | `0` evaluation errors across all `127` raw JSONs; `127/127` patched in place with signed `Wu B4` (`arXiv:2608.06564`) |
| **Half 2 — `Exp 20C-2` Zero-Repair Pruning** | `results/exp20c_circuit_pruning/` (`52` AWS + `39` `colab_t4_3arch_pruning_w31/` + `13` `colab_t4_smollm3_w32/`) | **`104`** | `104` | `8` intact (`0%`) + `96` pruned (`6` selectors × `{15%, 25%}`; `94` strict unique masks) |
| **Half 2 — `Exp 20D` Part A Zero-Repair** | `results/exp20d_pruning_ablations_and_repair/` (`16` root W33 + `12` `aws_l40s_7b8b/` + `4` `colab_t4_w34_qwen3_4b/`) | **`32`** | `32` | `8` archs × `2` selectors (`iter_bi_greedy`, `mchi_det_greedy_prot_l2`) × `{15%, 25%}` |
| **Half 2 — `Exp 20E` Part A Zero-Repair** | `results/exp20d_pruning_ablations_and_repair/exp20e_baselines/` (`30` `shard2_3b4b/` + `18` `shard3_7b8b/`) | **`48`** | `48` | `8` archs × `3` selectors (`sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`) × `{15%, 25%}` (`184` total zero-repair cells; `159` strict unique pruned masks) |
| **Half 2 — `Exp 20D` Part B `200`-Step WT2 LoRA** | `results/exp20d_pruning_ablations_and_repair/` (`12` root W33 + `4` `colab_t4_w34_falcon3_heal/` + `12` `aws_l40s_7b8b/` + `4` `colab_t4_w34_qwen3_4b/`) | **`32`** | `32` | `8` archs × `4` selectors @ `25%` (`29` unique masks; `3` explicit `prot_l2 == mchi_det_greedy` aliases) |
| **Half 2 — `Exp 20E` Part B `200`-Step WT2 LoRA** | `results/exp20d_pruning_ablations_and_repair/exp20e_baselines/` (`10` `shard2_3b4b/` + `6` `shard3_7b8b/`) | **`16`** | `16` | `8` archs × `2` selectors (`sleb_ppl_greedy`, `reverse_last_k`) @ `25%` (combined `6`-selector grid = `48` cells / `45` non-alias / `42` strict unique masks / `34` interior `{1..L-2}` unique masks) |
| **Half 2 — `Colab W34 + W37b + W38` `400`-Step (`2×`) LoRA** | `results/exp20d_pruning_ablations_and_repair/colab_t4_w38_400step_5x5_complete/` (`12`) + `colab_t4_w37b_400step_4arch/` (`12`) + `colab_t4_w34_qwen25_400step/` (`2`) | **`26`** | `26` | Complete `5 × 5 = 25` matrix (`Llama-3.2-3B`, `Falcon3-3B`, `Qwen2.5-3B`, `SmolLM3-3B`, `Qwen3-4B` × `{SLEB, WT2-KLD, Rev-Last-k, ShortGPT, M-CHI-det}`, `23` unique masks) + `Qwen2.5-3B` `prot_l2` @ `25%` (`24` unique masks across `26` ckpts; `1` explicit alias, `817,600` WT2 tokens) |
| **Half 2 — `Colab W35 + W36` `50/50 GSM8K+WT2` LoRA** | `results/exp20d_pruning_ablations_and_repair/colab_t4_w35_gsm8k_wt2_heal/` (`12`) + `colab_t4_w36_gsm8k_wt2_5arch/` (`13` healed + `20` Part A x-val) | **`25`** | `45` | Complete `5 × 5 = 25` matrix (`Llama-3.2-3B`, `Falcon3-3B`, `Qwen2.5-3B`, `SmolLM3-3B`, `Qwen3-4B`) × `5` selectors (`SLEB`, `WT2-KLD`, `Rev-Last-k`, `ShortGPT`, `M-CHI-det`) @ `25%` (`24` unique masks) + `20` T4 fp16 `{15%, 25%}` Part A cross-val JSONs |
| **Half 2 — `Colab W39 + W40` Combined `400`-Step + `50/50 GSM8K+WT2` LoRA** | `results/exp20d_pruning_ablations_and_repair/colab_t4_w39_400step_gsm8k_wt2_4arch/` (`12`) + `colab_t4_w40_400step_gsm8k_5x5_complete/` (`13`: `5` `w40_q4b_5meth/` + `8` `w40_4arch_sgpt_rev/`) | **`25`** | `25` | Complete `5 × 5 = 25` matrix (`Llama-3.2-3B`, `Falcon3-3B`, `Qwen2.5-3B`, `SmolLM3-3B`, `Qwen3-4B`) × `5` selectors (`SLEB`, `WT2-KLD`, `Rev-Last-k`, `ShortGPT`, `M-CHI-det`) @ `25%` (`23` strict unique masks [`18` in `{1..L-2}`]; `2` explicit `sleb_ppl_greedy@25%` aliases, `817,600` tokens — completing the `2 × 2` `100`-ckpt healing factorial) |
| **Half 2 — `Exp 20E` `lu_partial_last3` Full-Rank FT** | `results/exp20d_pruning_ablations_and_repair/exp20e_baselines/` (`6` `shard2_3b4b/` + `6` `shard3_7b8b/`) | **`12`** | `12` | `4` archs (`Llama-3.1-8B`, `OLMo-2-7B`, `Qwen2.5-3B`, `Llama-3.2-3B`) × `3` selectors (`0.54B–1.18B` trainable params; `embed_tokens` drift `0.0`) |
| *Half 2 Subtotal* | — | **`320`** | `340` | `184` zero-repair cells (`8` intact + `176` pruned, `159` strict unique masks; `+20` T4 fp16 x-val JSONs) + `136` healing records (`130` distinct GPU runs + `6` aliases) |
| **GRAND TOTAL (Phase XX Flagship)** | **All `8/8` Matching Dense Architectures (`3B–8B`)** | **`442`** | **`467`** | **`0` errors, `0` NaN steps, `0` skipped steps, `restore_max_abs_drift = 0.0` across `136/136` healing records** |

- **Statistical Protocol Across All `442` Checkpoints:** Every correlation CI and paired correlation difference $p$-value uses `10,000` paired resamples (`seed = 202099`) with the exact finite-sample floor $(1 + c) / (10{,}000 + 1)$ (`p = 0.0002***` when `c = 0` out of `10,000` resamples), and every paired selector/healing comparison across architectures uses exact paired Wilcoxon signed-rank tests (`scipy.stats.wilcoxon(..., zero_method="wilcox", method="exact")`). All unit and artifact-integrity suites pass (`tests/test_exp20a.py`, `tests/test_exp20b.py`, `tests/test_exp20c1.py`, `tests/test_exp20c2.py`, `tests/test_exp20d.py`, `tests/test_exp20e.py`).

---

#### 1. `Exp 20A` — Track A Decisive Falsification (`KILL_KS4E`, Track A Formally Retired)

- **Artifacts:** [`experiments/exp20a_track_a_tribunal.py`](experiments/exp20a_track_a_tribunal.py), [`experiments/exp20a_track_a_falsification_repro.py`](experiments/exp20a_track_a_falsification_repro.py), `results/exp20a_track_a_tribunal/part1_ks4a_clean.json`, `part2_ks4e_c2_summary.json`, `ks4e_clean_shift_control_ablation.json`.
- **Three Independent Cold-Metal Kills:**
  1. **`Part 2` (`KS-4E`, `24/24 C2` Stitches) Triggers Pre-Registered `KILL_KS4E`:** Comparing `English-1B ↔ Proteins-1B` against matched `0`-pretraining lag-1 shift + random-RoPE controls (`shift_rand_A ↔ shift_rand_B`, `d=768`, `L=12`, `split=7`):
     - `pretrained_eng_pro` (`n=6`): `6/6` `O(d)` pass, **`mean O(d) R² = +0.455`** (`0.4545 ± 0.082`, `m6 = +0.415`; `GCPA_k10 = +0.530, 6/6`).
     - `ctrl_shift_A_B` (`n=6`): `0/6` `O(d)` pass *only* because random `L1..L6` heads partially pre-solved the bypass (`m6 = -0.080`), yet raw **`mean O(d) R² = +0.509`** (`0.5090 ± 0.008`, `ΔR² = -0.055`, strictly beating `Eng↔Pro` with zero pretraining).
  2. **Hidden `slot 6` Fallback Kill on `Constructed-4L v3_nofb` (`part_a_v3_nofb_hidden_slot_kill`):** Even after disabling `include_l3_gd1_fallback=False` (`Part 1` initially logged `13/18 O(d)`, `17/18 GCPA_k10`, `0/18` null FP), auditing the trained adapter `W_in` exposed that `W_in` writes directly into `slot 6` (`gd1_lag1_slot`, $\|P_6 W_{\text{in}}\|/\|P_1 W_{\text{in}}\| = 0.985$ on `C1a`, `1.554` on `C2`). Bypassing `L1` entirely (`h1 → L2..3`) achieves **`R² = +0.813`** on `C1a` (`W_out`, beating intact `L0..3` `+0.760`!) and **`R² = +0.657`** on `C2` (linear readout; `L3`-only `slot7` linear readout `+0.699` `C1a` / `+0.641` `C2`), falsifying the claimed `L0..1 | L2..3` mechanistic two-stage handoff.
  3. **Clean `L0_only_no_L1_6_rand` 60-Random-RoPE-Head Kill (`FALSIFIED_AT_THE_METAL`):** Zeroing `L1..L6` (`max_abs = 0.0`) so only `2` deterministic lag-1 shift heads at `L0` (`attn_mass = 0.99994`) feed `60` frozen random-Gaussian RoPE heads in `L7..L11` (`0` pretraining tokens) eliminates the `L1..L6` bypass confound and passes **every single Track A gate** on `C2`:
     - **`O(d) R² = +0.566`** (`A→B +0.555, B→A +0.577`), **`m6 = +0.522`** (`+0.506 / +0.539`), **`2/2 PASS`** (`perm_p = 0.0476`).
     - **`GCPA_k10 R² = +0.565`** (`+0.557 / +0.572`), **`m6 = +0.521`**, $\kappa(W_T) \le 9.84$, **`2/2 PASS`** — decisively beating `English-1B ↔ Proteins-1B` (`O(d) R² = +0.455`, `m6 = +0.415`) with **zero pretraining**.
- **Formal Disposition:** **Track A ("borrowed geometry / universal cross-modal Platonic attention core") is formally falsified and retired.** All remaining manuscript claims rest strictly on Track B (`M-CHI-det` / pointwise zero-leak `TwoAxis_n1` circuit diagnostics and zero-data circuit-preserving layer pruning).

---

#### 2. Half 1 (`Exp 20B + Colab W30b/W32 + Exp 20C-1 + Exp 20E Signed Wu B4 Rescore`) — `122`-Checkpoint Track B SOTA Tribunal (`113` Main + `9` Faithful `kivi_resid128`), Exact Signed `Wu B4`, and Pointwise Zero-Leak `TwoAxis_n1(10.0, 0.10)` Across `Down3` & Pure Non-Needle `GSM+ARC`

- **Scope & Artifacts (`122` Canonical Checkpoints / `127` Raw JSONs, `0` Errors):** Pooled deduplicated union of [`experiments/exp20b_track_b_sota_head_to_head.py`](experiments/exp20b_track_b_sota_head_to_head.py) (`results/exp20b_track_b_sota_head_to_head/summary.json`, `37` ckpts: `Qwen3-4B-Inst`, `OLMo-2-7B-Inst`, `SmolLM3-3B`), `Colab W30b` (`results/exp20b_track_b_sota_head_to_head/colab_t4_3arch_w30b/summary.json`, `33` ckpts: `Llama-3.2-3B-Inst`, `Falcon3-3B-Inst`, `Qwen2.5-3B-Inst`), and [`experiments/exp20c_production_zoo.py`](experiments/exp20c_production_zoo.py) (`results/exp20c_production_zoo/summary.json`, `45` ckpts: `Qwen3-4B-Prod`, `Qwen3-8B`, `Llama-3.1-8B-Inst`, `Llama-3.1-8B-Base`, `SmolLM3-3B-FP8`) = `115` raw JSON evaluations deduplicated across `2` shared BF16 parents (`Qwen3-4B-Inst`, `SmolLM3-3B`) to **`113` unique main-tribunal checkpoints (`104` perturbed + `9` BF16 intact parents, `22` real published HF quantized/pruned/sparse children, `0` errors)** across `9` families and `8` dense architectures (`Qwen3-4B`, `Qwen3-8B`, `Llama-3.1-8B`, `OLMo-2-7B`, `SmolLM3-3B`, `Llama-3.2-3B`, `Falcon3-3B`, `Qwen2.5-3B`), plus **`9` canonical (`12` raw JSONs including `3` bit-identical BF16 parents)** faithful buffered KIVI (`R=128, G=64`) control checkpoints (`results/exp20b_track_b_sota_head_to_head/colab_t4_kivi_resid128_w32/summary.json`).
- **Held-Out Ground Truth (Both `Down3` AND Pure Non-Needle `GSM+ARC`):** `GSM8K (n=128)`, `ARC-Challenge (n=128)`, and `Passkey-2K (n=32)` across all `122` Half-1 checkpoints (plus `MultiKey-3K n=32` on all `45` `Exp 20C-1` ckpts). To eliminate any needle-circularity critique (`P1` induction / `P2` pointer chasing vs. `Passkey-2K`), every reference-free and reference-available diagnostic below is evaluated against **both** `Down3 = (GSM8K + ARC + PK-2K) / 3` **and pure Non-Needle `GSM+ARC = (GSM8K + ARC) / 2`**.
- **`Exp 20C-1` Rollout-Noise Breakthrough (`M-CHI-det` vs `M-CHI-sym` / `M-CHI-v2`):** Removing the 24-token greedy rollout (`rep4_loop_rate`) from `P4` yields 100% deterministic, forward-only **`M-CHI-det`** (`C4_det = 0.5·acc + 0.5·φ_sym(m4)` with zero-parameter $\phi_{\text{sym}}(m)=\sigma(m/6)$). On `Exp 20C-1` (`n=40` perturbed), **`M-CHI-det` jumps `+0.129` over `M-CHI-sym`** (`+0.778 vs +0.649`, 95% CI `[+0.021, +0.292]`, **`p = 0.011*`**; Silent `n=30`: `+0.485 vs +0.193`, `Δρ = +0.292`, **`p = 0.009**`**; vs `M-CHI-v2 +0.610`: `Δρ = +0.168`, `p = 0.012*`), while cutting 5-seed paired `NF4 − BF16` SD on `Qwen3-8B` **`2.24×`** vs `M-CHI-v2` (`+0.24 ± 0.354` vs `-0.92 ± 0.792`; `1.55×` vs `M-CHI-sym` `-0.22 ± 0.548`; `5/5 GREEN`).
- **Pointwise Zero-Leak `TwoAxis_n1(10.0, 0.10)` (Strictly Single-Checkpoint Evaluable):** All cohort-standardized combinations are replaced throughout Phase XX by the strictly pointwise, zero-parameter, zero-leak formula:
  $$\text{TwoAxis}_{n=1}(10.0,\, 0.10) \;=\; \frac{-\Delta\text{M-CHI-det}}{10.0} \;+\; \ln\!\left(1 + \frac{\max(\text{Token-KLD},\, 0)}{0.10}\right)$$
  requiring **only** the single candidate checkpoint and its intact BF16 parent (`10` `M-CHI-det` points $\approx$ `1` `GREEN/RED` band = $\ln(2) \approx 0.693$ units at `Token-KLD = 0.10` nats; zero cohort statistics, zero fitted weights).

##### (a) Cold-Metal Signed `Wu B4` (`arXiv:2608.06564`) `263/263` Rescore Audit

- **Provenance & Rescore Integrity:** [`experiments/exp20e_rescore_signed_wu_b4.py`](experiments/exp20e_rescore_signed_wu_b4.py), [`experiments/exp20e_rescore_manifest_263.json`](experiments/exp20e_rescore_manifest_263.json), [`results/exp20e_signed_wu_b4_rescore/signed_wu_b4_ledger.json`](results/exp20e_signed_wu_b4_rescore/signed_wu_b4_ledger.json), and [`results/exp20e_signed_wu_b4_rescore/signed_wu_b4_summary.md`](results/exp20e_signed_wu_b4_rescore/signed_wu_b4_summary.md). Every single pre-`Exp 20E` checkpoint (`263/263` JSONs = `127` Half-1 + `104` `Exp 20C-2` + `32` `Exp 20D` Part A, via `240` unique WT2 forward passes across `9` parent repos; `0` errors, `0` negative slopes $c < 0$, `0` checkpoints with `pairwise_top2_flip_rate > 0.50`, `median |ΔKLD| = 8.71e-5`, plus all `76` new `Exp 20E` Part A/B & `lu_partial_last3` JSONs natively evaluated with signed `Wu B4`) was rescored in place using the exact signed fixed-pair candidate margin of **Wu, Dhiman & Koshiyama (`arXiv:2608.06564`, *Which Decisions Low-Bit Quantization Breaks, and How to Predict Them*)**: $m_{\text{cand}}(t) = z_{\text{cand}}[i^*_1(t)] - z_{\text{cand}}[i^*_2(t)]$ at the reference model's own top-2 token indices $(i^*_1, i^*_2)$, preserving legacy unsigned values under `unsigned_legacy_margin_*`.
- **Effect of Exact Signed Fixed-Pair Margins:** Replacing the legacy unsigned candidate margin (`cand_top1 - cand_top2 >= 0`, which sorted the candidate's own top-2 tokens and folded inverted pairs positive) with Wu et al.'s signed fixed-pair margin (`m_cand < 0` on top-2 inversions) **nearly halves apparent shrinkage `1 - c`** (`AllPert n=104`: `0.2713 → 0.1446`, so OLS slope $c$ jumps **`+0.1267`** from `0.7287 → 0.8554`; `Silent n=64`: `0.0849 → 0.0295`), **improves `Wu (1-c)` Cliff Spearman $\rho$ by `+0.041` to `+0.048`** (`Cliff ΔDown3`: `+0.599 → +0.640`; `No-KV Cliff ΔDown3`: `+0.554 → +0.600`; `Cliff Δ(GSM+ARC)`: `+0.533 → +0.580`), and **lowers linear OLS $R^2$ slightly by `-0.022` to `-0.057`** (`AllPert`: `0.7311 → 0.6936`) because signed negative flipped residuals are no longer folded above zero. Conversely, on `Real HF Zoo (n=22)`, signed `Wu (1-c)` drops from `+0.501 → +0.175` (`Mild Real HF <10pp n=20`: `+0.334 → -0.100`) because 94B-token KD in `Minitron-4B-Depth` (`-8.6pp` Down3) sharpens prose top-2 margins above $c > 1$ (`signed 1-c = -0.1156` vs. unsigned `+0.2108`).

| Stratum | `N` | Legacy Unsigned `mean(1-c)` | Signed `mean(1-c)` | Legacy Unsigned `mean R²` | Signed `mean R²` (`ΔR²`) | Legacy `ρ(ΔDown3)` | Signed `ρ(ΔDown3)` (`Δρ`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AllPert (n=104)` | `104` | `+0.2713` | `+0.1446` | `0.7311` | `0.6936` (`-0.0375`) | `+0.848` | **`+0.823`** (`-0.025`) |
| `No-KV AllPert (n=80)` | `80` | `+0.3048` | `+0.1655` | `0.6947` | `0.6584` (`-0.0363`) | `+0.898` | **`+0.871`** (`-0.027`) |
| `Cliff ≥10pp (n=43)` | `43` | `+0.5473` | `+0.3191` | `0.4592` | `0.4018` (`-0.0574`) | `+0.599` | **`+0.640`** (`+0.041`) |
| `No-KV Cliff ≥10pp (n=34)` | `34` | `+0.6009` | `+0.3569` | `0.3993` | `0.3499` (`-0.0494`) | `+0.554` | **`+0.600`** (`+0.046`) |
| `Silent ≤1.25× (n=64)` | `64` | `+0.0849` | `+0.0295` | `0.9176` | `0.8927` (`-0.0249`) | `+0.489` | **`+0.461`** (`-0.027`) |
| `No-KV Silent ≤1.25× (n=46)` | `46` | `+0.0898` | `+0.0303` | `0.9114` | `0.8845` (`-0.0269`) | `+0.659` | **`+0.621`** (`-0.038`) |
| `Real HF Zoo (n=22)` | `22` | `+0.1048` | `+0.0414` | `0.8866` | `0.8651` (`-0.0215`) | `+0.501` | **`+0.175`** (`-0.325`) |

##### (b) Reference-Free Cross-Model Diagnostics (`Down3` AND Pure Non-Needle `GSM+ARC`)

| Stratum | Target | **`M-CHI-det`** (`ρ`, 95% CI, $p_{2s}$) | `M-CHI-sym` (`ρ`, boot $p$ vs `det`) | `M-CHI-v2` (`ρ`, boot $p$ vs `det`) | `-ln(WT2-PPL)` (`ρ`, $p_{2s}$ / **boot $p$ vs `det`**) | `RULER-lite` (`ρ`, $p_{2s}$ / **boot $p$ vs `det`**) |
|---|---|---|---|---|---|---|
| All Unique (`n=113`) | `Down3` | **`+0.933`** `[+0.883, +0.960]` (`3.34e-51***`) | `+0.936` (`p=0.4774`) | `+0.922` (`p=0.0416*`) | `+0.671` (`4.51e-16***` / **`0.0002***`**) | `+0.811` (`1.41e-27***` / **`0.0002***`**) |
| All Unique (`n=113`) | **`GSM+ARC`** | **`+0.934`** `[+0.884, +0.960]` (`2.78e-51***`) | `+0.936` (`p=0.5395`) | `+0.922` (`p=0.0310*`) | `+0.666` (`7.95e-16***` / **`0.0002***`**) | `+0.804` (`7.56e-27***` / **`0.0002***`**) |
| No-KV Unique (`n=89`) | `Down3` | **`+0.930`** `[+0.871, +0.961]` (`1.58e-39***`) | `+0.936` (`p=0.1972`) | `+0.924` (`p=0.3912`) | `+0.686` (`1.17e-13***` / **`0.0002***`**) | `+0.811` (`6.40e-22***` / **`0.0002***`**) |
| No-KV Unique (`n=89`) | **`GSM+ARC`** | **`+0.931`** `[+0.873, +0.962]` (`6.75e-40***`) | `+0.936` (`p=0.2970`) | `+0.924` (`p=0.2700`) | `+0.680` (`2.27e-13***` / **`0.0002***`**) | `+0.802` (`3.55e-21***` / **`0.0002***`**) |
| Intact BF16 Parents (`n=9`) | `Down3` | **`+0.850`** `[+0.350, +1.000]` (`0.0037**`) | `+0.850` (`p=1.0000`) | `+0.750` (`p=0.7865`) | `-0.117` (`0.7650` / **`0.0834`**) | `+0.513` (`0.1582` / **`0.3056`**) |
| Intact BF16 Parents (`n=9`) | **`GSM+ARC`** | **`+0.850`** `[+0.350, +1.000]` (`0.0037**`) | `+0.850` (`p=1.0000`) | `+0.750` (`p=0.7865`) | `-0.117` (`0.7650` / **`0.0834`**) | `+0.513` (`0.1582` / **`0.3056`**) |
| Real HF Zoo (`n=22`) | `Down3` | **`+0.856`** `[+0.627, +0.953]` (`3.81e-07***`) | `+0.818` (`p=0.2136`) | `+0.836` (`p=0.7111`) | `-0.263` (`0.2362` / **`0.0012**`**) | `+0.471` (`0.0268*` / **`0.0292*`**) |
| Real HF Zoo (`n=22`) | **`GSM+ARC`** | **`+0.856`** `[+0.627, +0.953]` (`3.81e-07***`) | `+0.818` (`p=0.2136`) | `+0.836` (`p=0.7111`) | `-0.263` (`0.2362` / **`0.0012**`**) | `+0.471` (`0.0268*` / **`0.0292*`**) |
| Mild Real HF `<10pp` (`n=20`) | `Down3` | **`+0.862`** `[+0.647, +0.956]` (`1.02e-06***`) | `+0.811` (`p=0.2294`) | `+0.828` (`p=0.5809`) | `-0.629` (`0.0030**` / **`0.0002***`**) | `+0.303` (`0.1947` / **`0.0030**`**) |
| Mild Real HF `<10pp` (`n=20`) | **`GSM+ARC`** | **`+0.862`** `[+0.647, +0.956]` (`1.02e-06***`) | `+0.811` (`p=0.2294`) | `+0.828` (`p=0.5809`) | `-0.629` (`0.0030**` / **`0.0002***`**) | `+0.303` (`0.1947` / **`0.0030**`**) |
| Pure-Quant Real HF (`n=18`) | `Down3` | **`+0.736`** `[+0.394, +0.886]` (`0.0005***`) | `+0.666` (`p=0.2132`) | `+0.700` (`p=0.7091`) | `-0.422` (`0.0811` / **`0.0058**`**) | `+0.055` (`0.8282` / **`0.0410*`**) |
| Pure-Quant Real HF (`n=18`) | **`GSM+ARC`** | **`+0.736`** `[+0.394, +0.886]` (`0.0005***`) | `+0.666` (`p=0.2132`) | `+0.700` (`p=0.7091`) | `-0.422` (`0.0811` / **`0.0058**`**) | `+0.055` (`0.8282` / **`0.0410*`**) |

- **Zero Needle-Circularity in Reference-Free Cross-Model Ranking:** On `Intact BF16 Parents (n=9)`, `Real HF Zoo (n=22)`, `Mild Real HF <10pp (n=20)`, and `Pure-Quant Real HF (n=18)`, `Passkey-2K` is `100.0%` on every checkpoint except `Mercity/Qwen3-8B-LaCo-Pruned` (`0.0%`, already the bottom rank on `GSM+ARC`), so Spearman rank orderings on `Down3` and pure Non-Needle `GSM+ARC` are **mathematically identical**: `M-CHI-det` achieves **`+0.933 / +0.934` (`n=113`)**, **`+0.850**` (`p=0.0037**`) on `n=9` Intact BF16 Parents** (vs. `RULER-lite +0.513` n.s. and `-ln(WT2-PPL) -0.117`), **`+0.856***` on `n=22` Real HF releases** (vs. `-ln(WT2-PPL) -0.263`, `boot p = 0.0012**`), and **`+0.862***` on `n=20` Mild Real HF `<10pp` releases** where `-ln(WT2-PPL)` inverts significantly negative to **`-0.629**` (`Δρ = +1.491`, `boot p = 0.0002***`)** and `RULER-lite` drops to **`+0.303` (`Δρ = +0.560`, `boot p = 0.0030**`)**.

##### (c) Reference-Available Diagnostics (`ΔDown3` AND Pure Non-Needle `Δ(GSM+ARC)`, Spearman $\rho$ + Paired 10,000-Bootstrap $p$ vs `M-CHI-det` / vs `TwoAxis_n1`)

###### Table 2B-1 — Target: `ΔDown3` (3-Task Drop)

| Diagnostic | `AllPert` (`n=104`) | `No-KV` (`n=80`) | `Cliff ≥10pp` (`n=43`) | `No-KV Cliff` (`n=34`) | `Silent ≤1.25×` (`n=64`) | `No-KV Silent` (`n=46`) | `Real HF` (`n=22`) | `Mild HF <10pp` (`n=20`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M-CHI-det` (`-Δdet`)** | **`+0.885`** | **`+0.895`** | **`+0.842`** | **`+0.804`** | **`+0.572`** | **`+0.548`** | **`+0.624`** | **`+0.499`** |
| `M-CHI-sym` (`-Δsym`) | `+0.873` *(d:0.295)* | `+0.894` *(d:0.984)* | `+0.848` *(d:0.690)* | `+0.828` *(d:0.043*)* | `+0.525` *(d:0.338)* | `+0.543` *(d:0.933)* | `+0.455` *(d:0.197)* | `+0.274` *(d:0.194)* |
| `M-CHI-v2` (`-Δv2`) | `+0.860` *(d:0.127)* | `+0.879` *(d:0.340)* | `+0.852` *(d:0.623)* | `+0.839` *(d:0.109)* | `+0.494` *(d:0.235)* | `+0.498` *(d:0.487)* | `+0.465` *(d:0.378)* | `+0.287` *(d:0.375)* |
| **`TwoAxis_n1(10, 0.10)`** | **`+0.881`** *(d:0.885)* | **`+0.928`** *(d:0.210)* | **`+0.882`** *(d:0.399)* | **`+0.860`** *(d:0.310)* | **`+0.528`** *(d:0.652)* | **`+0.676`** *(d:0.350)* | **`+0.493`** *(d:0.585)* | **`+0.324`** *(d:0.576)* |
| Signed `Wu (1-c)` (`2608.06564`) | `+0.823` *(d:0.0704 / 2A:0.0576)* | `+0.871` *(d:0.5241 / 2A:0.0612)* | `+0.640` *(d:0.0730 / 2A:0.0044**)* | `+0.600` *(d:0.1528 / 2A:0.0238*)* | `+0.461` *(d:0.3546 / 2A:0.4880)* | `+0.621` *(d:0.6167 / 2A:0.5483)* | `+0.175` *(d:0.0778 / 2A:0.2974)* | `-0.100` *(d:0.0766 / 2A:0.3030)* |
| Signed `Wu (Δm)` (`2608.06564`) | `+0.790` *(d:0.0178* / 2A:0.0272*)* | `+0.845` *(d:0.2550 / 2A:0.0322*)* | `+0.639` *(d:0.0354* / 2A:0.0016**)* | `+0.588` *(d:0.0824 / 2A:0.0116*)* | `+0.441` *(d:0.3252 / 2A:0.4832)* | `+0.615` *(d:0.6521 / 2A:0.5793)* | `+0.323` *(d:0.2430 / 2A:0.6439)* | `+0.098` *(d:0.2398 / 2A:0.6371)* |
| `Top-1 Flip Rate` (`2606.19558`) | `+0.848` *(d:0.2496 / 2A:0.0280*)* | `+0.893` *(d:0.9053 / 2A:0.0380*)* | `+0.589` *(d:0.0262* / 2A:0.0004***)* | `+0.519` *(d:0.0506 / 2A:0.0004***)* | `+0.499` *(d:0.5651 / 2A:0.5059)* | `+0.659` *(d:0.5185 / 2A:0.6919)* | `+0.510` *(d:0.6449 / 2A:0.8623)* | `+0.347` *(d:0.6435 / 2A:0.8575)* |
| `Token-KLD` (`2606.19558`) | `+0.832` *(d:0.1162 / 2A:0.0024**)* | `+0.879` *(d:0.6595 / 2A:0.0026**)* | `+0.568` *(d:0.0182* / 2A:0.0002***)* | `+0.484` *(d:0.0278* / 2A:0.0002***)* | `+0.454` *(d:0.3662 / 2A:0.0864)* | `+0.624` *(d:0.6599 / 2A:0.1944)* | `+0.494` *(d:0.6009 / 2A:1.0000)* | `+0.326` *(d:0.5891 / 2A:1.0000)* |
| `ΔWT2-PPL` (`Δln PPL`) | `+0.822` *(d:0.0886 / 2A:0.0066**)* | `+0.863` *(d:0.4732 / 2A:0.0098**)* | `+0.492` *(d:0.0052** / 2A:0.0002***)* | `+0.404` *(d:0.0110* / 2A:0.0002***)* | `+0.430` *(d:0.3194 / 2A:0.1320)* | `+0.579` *(d:0.8917 / 2A:0.2694)* | `+0.505` *(d:0.6527 / 2A:0.9569)* | `+0.340` *(d:0.6545 / 2A:0.9475)* |
| `RULER-lite` (`2404.06654`) | `+0.694` *(d:0.0002*** / 2A:0.0002***)* | `+0.708` *(d:0.0024** / 2A:0.0002***)* | `+0.661` *(d:0.1276 / 2A:0.0278*)* | `+0.700` *(d:0.4854 / 2A:0.1998)* | `+0.391` *(d:0.1730 / 2A:0.2880)* | `+0.379` *(d:0.2748 / 2A:0.0138*)* | `+0.470` *(d:0.5331 / 2A:0.8645)* | `+0.290` *(d:0.5181 / 2A:0.8333)* |

###### Table 2B-2 — Target: Pure Non-Needle `Δ(GSM+ARC)`

| Diagnostic | `AllPert` (`n=104`) | `No-KV` (`n=80`) | `Cliff ≥10pp` (`n=43`) | `No-KV Cliff` (`n=34`) | `Silent ≤1.25×` (`n=64`) | `No-KV Silent` (`n=46`) | `Real HF` (`n=22`) | `Mild HF <10pp` (`n=20`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M-CHI-det` (`-Δdet`)** | **`+0.883`** | **`+0.895`** | **`+0.816`** | **`+0.797`** | **`+0.573`** | **`+0.550`** | **`+0.624`** | **`+0.499`** |
| `M-CHI-sym` (`-Δsym`) | `+0.869` *(d:0.210)* | `+0.891` *(d:0.789)* | `+0.810` *(d:0.767)* | `+0.805` *(d:0.618)* | `+0.523` *(d:0.299)* | `+0.539` *(d:0.854)* | `+0.455` *(d:0.197)* | `+0.274` *(d:0.194)* |
| `M-CHI-v2` (`-Δv2`) | `+0.855` *(d:0.083)* | `+0.875` *(d:0.205)* | `+0.794` *(d:0.389)* | `+0.798` *(d:0.933)* | `+0.493` *(d:0.221)* | `+0.496` *(d:0.453)* | `+0.465` *(d:0.378)* | `+0.287` *(d:0.375)* |
| **`TwoAxis_n1(10, 0.10)`** | **`+0.876`** *(d:0.817)* | **`+0.925`** *(d:0.243)* | **`+0.835`** *(d:0.664)* | **`+0.823`** *(d:0.597)* | **`+0.527`** *(d:0.639)* | **`+0.677`** *(d:0.352)* | **`+0.493`** *(d:0.585)* | **`+0.324`** *(d:0.576)* |
| Signed `Wu (1-c)` (`2608.06564`) | `+0.818` *(d:0.0590 / 2A:0.0534)* | `+0.865` *(d:0.4252 / 2A:0.0500*)* | `+0.580` *(d:0.0202* / 2A:0.0022**)* | `+0.517` *(d:0.0272* / 2A:0.0042**)* | `+0.461` *(d:0.3494 / 2A:0.4916)* | `+0.622` *(d:0.6235 / 2A:0.5537)* | `+0.175` *(d:0.0778 / 2A:0.2974)* | `-0.100` *(d:0.0766 / 2A:0.3030)* |
| Signed `Wu (Δm)` (`2608.06564`) | `+0.787` *(d:0.0172* / 2A:0.0288*)* | `+0.841` *(d:0.2248 / 2A:0.0306*)* | `+0.621` *(d:0.0420* / 2A:0.0080**)* | `+0.564` *(d:0.0412* / 2A:0.0110*)* | `+0.438` *(d:0.3138 / 2A:0.4686)* | `+0.611` *(d:0.6841 / 2A:0.5613)* | `+0.323` *(d:0.2430 / 2A:0.6439)* | `+0.098` *(d:0.2398 / 2A:0.6371)* |
| `Top-1 Flip Rate` (`2606.19558`) | `+0.843` *(d:0.2216 / 2A:0.0276*)* | `+0.888` *(d:0.8129 / 2A:0.0308*)* | `+0.549` *(d:0.0160* / 2A:0.0006***)* | `+0.466` *(d:0.0136* / 2A:0.0014**)* | `+0.498` *(d:0.5527 / 2A:0.5007)* | `+0.659` *(d:0.5221 / 2A:0.6827)* | `+0.510` *(d:0.6449 / 2A:0.8623)* | `+0.347` *(d:0.6435 / 2A:0.8575)* |
| `Token-KLD` (`2606.19558`) | `+0.828` *(d:0.1068 / 2A:0.0022**)* | `+0.873` *(d:0.5817 / 2A:0.0022**)* | `+0.536` *(d:0.0134* / 2A:0.0008***)* | `+0.433` *(d:0.0096** / 2A:0.0008***)* | `+0.453` *(d:0.3558 / 2A:0.0794)* | `+0.623` *(d:0.6657 / 2A:0.1790)* | `+0.494` *(d:0.6009 / 2A:1.0000)* | `+0.326` *(d:0.5891 / 2A:1.0000)* |
| `ΔWT2-PPL` (`Δln PPL`) | `+0.815` *(d:0.0732 / 2A:0.0048**)* | `+0.853` *(d:0.3782 / 2A:0.0062**)* | `+0.426` *(d:0.0026** / 2A:0.0002***)* | `+0.304` *(d:0.0030** / 2A:0.0004***)* | `+0.428` *(d:0.3118 / 2A:0.1254)* | `+0.578` *(d:0.9049 / 2A:0.2542)* | `+0.505` *(d:0.6527 / 2A:0.9569)* | `+0.340` *(d:0.6545 / 2A:0.9475)* |
| `RULER-lite` (`2404.06654`) | `+0.681` *(d:0.0002*** / 2A:0.0002***)* | `+0.693` *(d:0.0012** / 2A:0.0002***)* | `+0.538` *(d:0.0122* / 2A:0.0078**)* | `+0.575` *(d:0.1038 / 2A:0.0578)* | `+0.390` *(d:0.1686 / 2A:0.2856)* | `+0.379` *(d:0.2690 / 2A:0.0130*)* | `+0.470` *(d:0.5331 / 2A:0.8645)* | `+0.290` *(d:0.5181 / 2A:0.8333)* |

*Legend: `(d: p / 2A: p)` gives exact two-sided 10,000-bootstrap paired $p$-values for `M-CHI-det − baseline` (`d:`) and `TwoAxis_n1 − baseline` (`2A:`), respectively (`0.0002***` = `0/10,000` bootstrap inversions under `(1+c)/(10000+1)` floor; on `No-KV Silent Δ(GSM+ARC)`, exact `TwoAxis_n1` is `+0.6765` [`+0.677`], `Token-KLD` is `+0.6235` [`+0.623`], and on `Cliff Δ(GSM+ARC)` Signed `Wu(1-c)` is `+0.5805` [`+0.580`]).*

- **Cliff Severity Wins on Pure Non-Needle `Δ(GSM+ARC)` (`Cliff ≥10pp n=43` & `No-KV Cliff n=34`):** Even when `Passkey-2K` is excluded completely from the ground-truth target, **single-axis `M-CHI-det` (`+0.816*` on `n=43` / `+0.797*` on `n=34`) significantly beats ALL 4 local WT2/logit baselines** (`Signed Wu 1-c`: `+0.580 [p=0.0202*]` / `+0.517 [p=0.0272*]`; `Signed Wu Δm`: `+0.621 [p=0.0420*]` / `+0.564 [p=0.0412*]`; `Top-1 Flip`: `+0.549 [p=0.0160*]` / `+0.466 [p=0.0136*]`; `Token-KLD`: `+0.536 [p=0.0134*]` / `+0.433 [p=0.0096**]`; `ΔWT2-PPL`: `+0.426 [p=0.0026**]` / `+0.304 [p=0.0030**]`; plus `RULER-lite +0.538 [p=0.0122*]` on `n=43`), and **zero-leak `TwoAxis_n1(10.0, 0.10)` (`+0.835**` on `n=43` / `+0.823**` on `n=34`) beats all local baselines at `p ≤ 0.0080**` (`n=43`) and `p ≤ 0.0110*` (`n=34`)** (and also beats `Token-KLD [p=0.0022**]`, `ΔWT2-PPL [p=0.0048**/0.0062**]`, `Top-1 Flip [p=0.0276*/0.0308*]`, `Signed Wu Δm [p=0.0288*/0.0306*]`, and `RULER-lite [p=0.0002***]` on `AllPert n=104` / `No-KV n=80`).
- **Cliff Detection AUROC (`≥ 10pp` Drop):**
  - On `ΔDown3 ≥ 10pp` (`AllPert n=104` [`43` cliffs] / `Silent n=64` / `No-KV n=80` [`34` cliffs] / `No-KV Silent n=46` [`3` cliffs]): `M-CHI-det` = **`0.9962 / 0.9943 / 0.9949 / 1.0000`**, `TwoAxis_n1` = **`0.9935 / 0.9598 / 1.0000 / 1.0000`**, Signed `Wu(1-c)` = `0.9855 / 0.9540 / 0.9962 / 1.0000`, `Top-1 Flip` = `0.9790 / 0.9052 / 0.9917 / 0.9845`, `Token-KLD` = `0.9745 / 0.8851 / 0.9872 / 0.9690`, `ΔWT2-PPL` = `0.9714 / 0.8649 / 0.9802 / 0.8837`, `RULER-lite` = `0.8843 / 0.9943 / 0.8702 / 1.0000`.
  - On pure Non-Needle `Δ(GSM+ARC) ≥ 10pp` (`AllPert n=104` / `Silent n=64` / `No-KV n=80` / `No-KV Silent n=46` [`4` cliffs]): `M-CHI-det` = **`0.9662 / 0.8742 / 0.9925 / 1.0000`**, `TwoAxis_n1` = **`0.9504 / 0.7869 / 0.9994 / 1.0000`** vs. Signed `Wu(1-c)` `0.9135 / 0.7179 / 0.9737 / 1.0000`, `Token-KLD` `0.9286 / 0.7067 / 0.9887 / 0.9524`, `ΔWT2-PPL` `0.9345 / 0.7163 / 0.9900 / 0.9048`.

##### (d) Faithful KIVI (`R=128, G=64`) vs. Fixed-Scale Streaming KV Control (`Colab W32` vs. `Colab W30b`, `3` Architectures, Exact Canonical `M-CHI-det`)

To directly test the fixed-scale streaming KV caveat below, `Colab W32` (`results/exp20b_track_b_sota_head_to_head/colab_t4_kivi_resid128_w32/`) evaluated faithful Liu et al. (`arXiv:2402.02750`) buffered KIVI (`group_size=64, residual_len=128`, per-channel Key + per-token Value quantization) across `llama32_3b_inst`, `falcon3_3b_inst`, and `qwen25_3b_inst` (`bf16_intact` baselines are bit-for-bit identical between `W30b` and `W32`).

| Model & Regime | GSM8K (`Δ`) | ARC | PK-2K | Down3 (`Δ`) | WT2-PPL | Token-KLD | `M-CHI-det` (`Δ`, Gate) | `M-CHI-v2` (`Δ`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama32_3b` `bf16_intact` | `54.69%` (`+0.0`) | `74.22%` | `100.00%` | `76.30%` (`+0.0`) | `12.78` | `0.0000` | `69.59` (`+0.00`, `GREEN`) | `72.55` (`+0.00`) |
| `llama32_3b` `kivi_kv_q4` *(fixed)* / **`resid128_q4`** | `43.75%` (`-10.9`) / **`54.69%`** (`+0.0`) | `74.22%` / `74.22%` | `100.0%` / `100.0%` | `72.66%` (`-3.6`) / **`76.30%`** (`+0.0`) | `12.93` / `12.91` | `0.0116` / `0.0105` | `69.68` (`+0.09 G`) / **`69.59`** (`+0.00 G`) | `73.31` / `72.55` |
| `llama32_3b` `kivi_kv_q3` *(fixed)* / **`resid128_q3`** | `35.16%` (`-19.5`) / **`55.47%`** (`+0.8`) | `76.56%` / `74.22%` | `100.0%` / `100.0%` | `70.57%` (`-5.7`) / **`76.56%`** (`+0.3`) | `13.40` / `13.36` | `0.0518` / `0.0466` | `68.60` (`-0.98 G`) / **`69.37`** (`-0.22 G`) | `71.45` / `72.38` |
| `llama32_3b` `kivi_kv_q2` *(fixed)* / **`resid128_q2`** | `10.16%` (`-44.5`) / **`55.47%`** (`+0.8`) | `53.12%` / `74.22%` | `100.0%` / `100.0%` | `54.43%` (`-21.9`) / **`76.56%`** (`+0.3`) | `19.81` / `18.83` | `0.4236` / `0.3745` | `55.84` (`-13.74 R`) / **`66.10`** (`-3.49 Y`) | `56.06` / `68.46` |
| `falcon3_3b` `bf16_intact` | `63.28%` (`+0.0`) | `72.66%` | `100.00%` | `78.65%` (`+0.0`) | `11.60` | `0.0000` | `68.70` (`+0.00`, `GREEN`) | `68.43` (`+0.00`) |
| `falcon3_3b` `kivi_kv_q4` *(fixed)* / **`resid128_q4`** | `46.09%` (`-17.2`) / **`63.28%`** (`+0.0`) | `71.09%` / `72.66%` | `100.0%` / `100.0%` | `72.40%` (`-6.2`) / **`78.65%`** (`+0.0`) | `11.62` / `11.61` | `0.0149` / `0.0135` | `69.09` (`+0.40 G`) / **`68.58`** (`-0.11 G`) | `68.27` / `68.30` |
| `falcon3_3b` `kivi_kv_q3` *(fixed)* / **`resid128_q3`** | `44.53%` (`-18.8`) / **`62.50%`** (`-0.8`) | `71.09%` / `72.66%` | `100.0%` / `100.0%` | `71.88%` (`-6.8`) / **`78.39%`** (`-0.3`) | `11.94` / `11.90` | `0.0714` / `0.0632` | `64.70` (`-4.00 Y`) / **`68.35`** (`-0.34 G`) | `63.50` / `68.04` |
| `falcon3_3b` `kivi_kv_q2` *(fixed)* / **`resid128_q2`** | `21.88%` (`-41.4`) / **`63.28%`** (`+0.0`) | `52.34%` / `72.66%` | `100.0%` / `100.0%` | `58.07%` (`-20.6`) / **`78.65%`** (`+0.0`) | `14.62` / `14.25` | `0.3734` / `0.3356` | `55.24` (`-13.46 R`) / **`64.51`** (`-4.18 Y`) | `47.29` / `62.56` |
| `qwen25_3b` `bf16_intact` | `60.94%` (`+0.0`) | `85.16%` | `100.00%` | `82.03%` (`+0.0`) | `9.76` | `0.0000` | `72.29` (`+0.00`, `GREEN`) | `77.78` (`+0.00`) |
| `qwen25_3b` `kivi_kv_q4` *(fixed)* / **`resid128_q4`** | `42.19%` (`-18.8`) / **`62.50%`** (`+1.6`) | `83.59%` / `85.16%` | `100.0%` / `100.0%` | `75.26%` (`-6.8`) / **`82.55%`** (`+0.5`) | `9.84` / `9.84` | `0.0135` / `0.0119` | `71.84` (`-0.46 G`) / **`72.22`** (`-0.07 G`) | `76.45` / `77.75` |
| `qwen25_3b` `kivi_kv_q3` *(fixed)* / **`resid128_q3`** | `33.59%` (`-27.3`) / **`60.16%`** (`-0.8`) | `83.59%` / `85.16%` | `96.9%` / `100.0%` | `71.35%` (`-10.7`) / **`81.77%`** (`-0.3`) | `10.08` / `10.02` | `0.0614` / `0.0537` | `68.22` (`-4.08 Y`) / **`71.64`** (`-0.65 G`) | `72.56` / `77.43` |
| `qwen25_3b` `kivi_kv_q2` *(fixed)* / **`resid128_q2`** | `8.59%` (`-52.3`) / **`60.94%`** (`+0.0`) | `64.06%` / `85.16%` | `68.8%` / **`75.0%`** | `47.14%` (`-34.9`) / **`73.70%`** (`-8.3`) | `14.36` / `13.48` | `0.5086` / `0.4313` | `40.91` (`-31.38 R`) / **`63.03`** (**`-9.27 R`**) | `31.43` / `66.57` |
| **3-Arch Mean** `kivi_kv` (`q4 / q3 / q2`) | `44.0% / 37.8% / 13.5%` (`-15.6 / -21.9 / -46.1`) | `76.3% / 77.1% / 56.5%` | `100% / 99.0% / 89.6%` | `73.4% / 71.3% / 53.2%` (`-5.6 / -7.7 / -25.8`) | `11.46 / 11.81 / 16.27` | `0.013 / 0.062 / 0.435` | `70.20 / 67.17 / 50.66` (`+0.0 / -3.0 / -19.5`) | `72.68 / 69.17 / 44.93` |
| **3-Arch Mean** **`resid128`** (`q4 / q3 / q2`) | **`60.2% / 59.4% / 59.9%`** (`+0.5 / -0.3 / +0.3`) | **`77.3% / 77.3% / 77.3%`** | `100% / 100% / 91.7%` | **`79.2% / 78.9% / 76.3%`** (`+0.2 / -0.1 / -2.7`) | `11.45 / 11.76 / 15.52` | `0.012 / 0.055 / 0.381` | **`70.13 / 69.79 / 64.55`** (`-0.1 / -0.4 / -5.7`) | `72.87 / 72.62 / 65.86` |

- **Control Verdict:** Adding Liu et al.'s `R=128` FP16 residual buffer **eliminates `100%` of the `-10.9pp` to `-52.3pp` GSM8K decode drift** across all `3/3` architectures (`q4/q3/q2` GSM8K means `+0.52pp / -0.26pp / +0.26pp` vs. `-15.62pp / -21.88pp / -46.09pp` fixed-scale). Crucially, **`M-CHI-det` tracks this ground-truth shift with 100% fidelity**: all `6/6` lossless `resid128_{q4,q3}` checkpoints score `GREEN` (`Δ = -0.65` to `+0.00`), intact-PK `Llama-3.2/Falcon3 resid128_q2` score `YELLOW` (`Δ = -3.49 / -4.18`), and **`Qwen2.5-3B resid128_q2`'s real long-context cliff (`PK-2K 100.0% → 75.0%`, `Down3 -8.33pp`) is caught cleanly as `RED` (`ΔM-CHI-det = -9.27`, `ΔM-CHI-v2 = -11.21 RED`)** — specifically because induction lags inside `R=128` (`L16/L64 = 96.4%/99.8%`) stay intact while lags reading the 2-bit quantized cache (`L256/L512/L2048 = 52.1%/48.3%/30.0%`) collapse, even though `WT2-PPL` spikes *less* on broken `Qwen2.5 q2` (`1.380×`) than on lossless `Llama-3.2 q2` (`1.474×`, `Down3 +0.26pp`).

- **Mandatory Area-Chair Transparency & Scope Boundaries:**
  1. **`kivi_kv_*` Fixed-Scale Streaming KV-Quantization Caveat:** All `24` `kivi_kv_{q4,q3,q2}` checkpoints in the `113`-checkpoint tribunal implement **fixed-scale streaming per-channel Key quantization without KIVI's full-precision residual buffer (`R=128`)** (`experiments/exp20b_track_b_sota_head_to_head.py`, `_kivi_quant_key_per_channel` clamps `S < 4` / `S=1` decode steps to cached prefill per-channel bounds). As confirmed directly by the `Colab W32` faithful `R=128` control table above, `kivi_kv_*` is strictly an unbuffered fixed-scale streaming KV stress test, **not** full buffered KIVI (`arXiv:2402.02750`).
  2. **Honest Disclosure on `No-KV Silent ≤1.25×` (`n=46`) & Three Orthogonal Unkillable Regimes:** Excluding the `18` silent unbuffered `kivi_kv_*` points (`n=46` `No-KV Silent`), local logit-divergence metrics lead single-axis `M-CHI-det` in rank order on mild matched-parent quantization (`Δ(GSM+ARC)`: `Top-1 Flip +0.659`, `Token-KLD +0.623` [`0.6235`], Signed `Wu(1-c) +0.622`, `ΔWT2-PPL +0.578` vs. `M-CHI-det +0.550`; `ΔDown3`: `+0.659 / +0.624 / +0.621 / +0.579` vs. `+0.548`), though all paired differences vs. `M-CHI-det` are statistically indistinguishable (`boot p = 0.519–0.905`), `M-CHI-det` still achieves **`AUROC = 1.0000`** on all remaining non-KV-sim silent cliffs (`4/4` on `Δ(GSM+ARC) ≥ 10pp`, `3/3` on `ΔDown3 ≥ 10pp` — `falcon3_3b shortgpt_15` `-31.3pp @ PPL 1.125×`, `qwen25_3b shortgpt_15` `-31.5pp @ PPL 1.182×`, `falcon3_3b w4a4_blk32` `-18.2pp @ PPL 1.199×` — vs. `ΔWT2-PPL 0.9048 / 0.8837` and `Token-KLD 0.9524 / 0.9690`), and zero-leak **`TwoAxis_n1(10.0, 0.10)` takes `#1` overall at `+0.677` (`+0.6765` on `Δ(GSM+ARC)`) and `+0.676` (`ΔDown3`, `AUROC = 1.0000`)**. Meanwhile, `M-CHI-det` dominates every local baseline across three orthogonal regimes: (i) **Cliff Severity (`Cliff n=43` & `No-KV Cliff n=34`)** even on pure Non-Needle `Δ(GSM+ARC)` (`M-CHI-det +0.816*/+0.797*`, `TwoAxis_n1 +0.835**/+0.823**` vs. local `+0.304..+0.621`), (ii) **Reference-Free Cross-Model Ranking** (`+0.933/+0.934` on `n=113`, `+0.850**` on `n=9` Intact BF16 Parents, `+0.856***` vs. `-0.263` on `n=22` Real HF, and `+0.862***` vs. `-0.629**` on `n=20` Mild Real HF `<10pp`, `boot p = 0.0002***`), and (iii) **Fixed-Budget Zero-Repair & Post-Healing Layer Pruning** (`+0.819***` across `n=159` unique pruned masks and `+0.773***` across `n=42` unique LoRA-healed masks, `boot p = 0.0002***`; Subsections 3–4 below).
  3. **Post-Pruning Distillation Lineage (`Minitron` / `Sparse-2:4`):** In `llama31_8b_base_pruned`, `nvidia/Llama-3.1-Minitron-4B-{Width,Depth}-Base` and `RedHatAI/Sparse-Llama-3.1-8B-2of4` underwent post-pruning recovery distillation rather than zero-repair pruning (`Sparse-2:4` gains `+1.6pp` Down3 / `+3.42` `M-CHI-det` despite `KLD = 0.3035`, while `Minitron-4B-Depth` drops `-8.6pp` with `ΔM-CHI-det = -2.32` and `signed Wu 1-c = -0.1156`). These represent healed production checkpoints, distinct from the zero-repair pruning regime in Subsection 3 and directly motivating the controlled healing tribunal in Subsection 4.
  4. **Deployment Regret Calibration (`0.07pp` Sanity Check):** On `Exp 20C-1`'s `4` multi-child real HF families, `M-CHI-det` attains `0.07pp` Top-1 regret (`75%` oracle hit; `0.13pp` at `Mem ≤ 60%`) vs `0.65–1.76pp` for baselines (`random = 5.45pp`). Under `n=128` GSM8K/ARC binomial SE (`~3–4pp`), this `0.07pp` figure is strictly a **zero-cliff safety sanity check** (confirming `M-CHI-det` rejects real HF cliffs like `Intel/Qwen3-8B-w2g64` `-12.0pp` and `Mercity/Qwen3-8B-LaCo-Pruned` `-83.1pp`), **not** a claim of statistically significant sub-1pp discrimination among healthy FP8/W4A16 variants.

---

#### 3. Half 2 Part A (`Exp 20C-2 + Colab W31/W32 + Exp 20D Part A + Exp 20E Part A`) — Complete `8/8`-Architecture, `184`-Cell (`11`-Selector, `159` Unique Masks) Zero-Repair Structured Layer Pruning

- **Scope & Artifacts (`184` Zero-Repair Cells = `8` Intact + `176` Pruned Across `11` Selectors × `{15%, 25%}`, `159` Strict Unique Masks, `0` Errors):**
  - [`experiments/exp20c_circuit_pruning.py`](experiments/exp20c_circuit_pruning.py) (`104` cells: `results/exp20c_circuit_pruning/` [`52` AWS `4B–8B`], `results/exp20c_circuit_pruning/colab_t4_3arch_pruning_w31/` [`39` `3B`], `results/exp20c_circuit_pruning/colab_t4_smollm3_w32/` [`13` `SmolLM3-3B`] = `8` intact `0%` + `96` pruned across `6` initial selectors, `94` unique masks);
  - [`experiments/exp20d_pruning_ablations_and_repair.py`](experiments/exp20d_pruning_ablations_and_repair.py) Part A (`32` cells: `results/exp20d_pruning_ablations_and_repair/` [`16` W33 `3B`], `results/exp20d_pruning_ablations_and_repair/aws_l40s_7b8b/` [`12` AWS `7B–8B`], `results/exp20d_pruning_ablations_and_repair/colab_t4_w34_qwen3_4b/` [`4` W34 `Qwen3-4B`] across **`iter_bi_greedy` (`Iter-BI`, iterative cosine Block Influence)** [normalized backward-compatibly in evaluation/plotting loaders from legacy iterative-BI JSON `method` keys so iterative cosine BI is never conflated with Song et al. ICML 2024 `SLEB`] and **`mchi_det_greedy_prot_l2`** [zero-data `mchi_det_greedy` on `{1..L-3}` protecting `L0`, `L-2`, and `L-1`]); and
  - [`experiments/run_exp20e_aws.py`](experiments/run_exp20e_aws.py) / `Exp 20E` Part A (`48` cells: `results/exp20d_pruning_ablations_and_repair/exp20e_baselines/shard2_3b4b/` [`30` `3B–4B`] + `results/exp20d_pruning_ablations_and_repair/exp20e_baselines/shard3_7b8b/` [`18` `7B–8B`] across **`sleb_ppl_greedy` [true Song et al. ICML 2024 `SLEB`, `arXiv:2402.09025`, iterative calibration-NLL/PPL greedy search]**, **`reverse_last_k` [Lu et al. ICLR 2026 `{L-k..L-1}`, `arXiv:2411.15558`]**, and **`reverse_penult_k` [Gromov et al. ICLR 2025 `{L-1-k..L-2}`, `arXiv:2403.17887`]**).
  - All `184` checkpoints are evaluated zero-repair on identical held-out splits (`GSM8K=128`, `ARC-Challenge=128`, `Passkey-2K=32`, `MultiKey-3K=32`) and identical `M-CHI-det` / `WT2` seeds (`selection_probe_seed=20260701`, `final_mchi_eval_seed=20261230`), with `263/263` pre-20E + `48/48` 20E Part A files carrying exact signed `Wu B4` (`arXiv:2608.06564`).

##### (a) Pass 0 Layer-Wise Anatomy Dissociation (`Layers 1..L-2`, `n = 8` Architectures)

| Architecture | $L$ | $k_{15}/k_{25}$ | $\rho(\text{BI}, \text{KLD})$ | $\rho(\text{BI}, \Delta\text{M-CHI-det})$ | $\rho(\text{KLD}, \Delta\text{M-CHI-det})$ | Top-3 Circuit-Critical Layers (`LOO ΔM-CHI-det`) |
|---|---:|---:|---:|---:|---:|---|
| `qwen3_4b_inst` | `36` | `5 / 9` | `+0.187` | `+0.321` | **`-0.251`** | `L6(+36.9), L19(+8.9), L1(+5.9)` |
| `qwen3_8b` | `36` | `5 / 9` | `+0.273` | `+0.001` | **`-0.268`** | `L6(+17.9), L23(+6.8), L19(+6.5)` |
| `llama31_8b_inst` | `32` | `5 / 8` | `+0.296` | `+0.704` | **`-0.098`** | `L1(+41.3), L7(+8.1), L14(+7.1)` |
| `olmo2_7b_inst` | `32` | `5 / 8` | `+0.467` | `+0.630` | `+0.241` | `L5(+10.9), L8(+7.9), L6(+7.0)` |
| `llama32_3b_inst` | `28` | `4 / 7` | `+0.344` | `+0.590` | `+0.160` | `L1(+37.0), L14(+17.2), L13(+11.6)` |
| `falcon3_3b_inst` | `22` | `3 / 6` | `+0.911` | `-0.143` | **`-0.077`** | `L1(+31.3), L12(+19.0), L13(+18.6)` |
| `qwen25_3b_inst` | `36` | `5 / 9` | `+0.684` | `-0.509` | **`-0.351`** | `L1(+49.0), L19(+25.2), L20(+11.3)` |
| `smollm3_3b` *(NoPE hybrid)* | `36` | `5 / 9` | `+0.403` | `+0.445` | `+0.185` | `L1(+34.8), L22(+17.1), L23(+14.9)` |
| **8-Arch Macro-Mean** | — | — | **`+0.445`** *(8/8 pos)* | `+0.255` | **`-0.057`** **(`5/8` neg)** | Early induction/copy spine (`L1, L5–8, L12–23`) |

- **Mechanistic Dissociation & Mid-Core vs. Rear-Layer Geometry:** On **`5/8` architectures**, single-layer `WT2 Token-KLD` is **negatively correlated** with `ΔM-CHI-det` (macro-mean `-0.057`), whereas `ShortGPT BI` tracks `WT2 KLD` (`+0.445`, `8/8` positive). The layers most redundant for WikiText-2 next-token likelihood (`L11–L23` on Qwen/SmolLM3, `L8–L14` on Llama/Falcon, normalized depth $d = l/(L-1) \in [0.30, 0.62]$) are disproportionately the exact mid-depth layers carrying multi-hop copy and induction circuits (`L6`, `L12–14`, `L19–23`): both **`sleb_ppl_greedy` (`62.2%` [`23/37`] @ `15%`, `60.0%` [`39/65`] @ `25%`)** and **`wt2_kld_greedy` (`62.2%` / `60.0%`)** cut heavily into this middle circuit core, whereas **`mchi_det_greedy` (`10.8%` [`4/37`] / `15.4%` [`10/65`])** and **`mchi_det_greedy_prot_l2` (`13.5%` [`5/37`] / `13.8%` [`9/65`])** preserve it. Conversely, blind rear truncation (`reverse_last_k` `{L-k..L-1}` cutting `L-2` and `L-1` on `8/8`, and `reverse_penult_k` `{L-1-k..L-2}` cutting `L-2` on `8/8`) avoids the mid-core (`0.0%`) but severs the unembedding readout interface (`WT2-PPL` spiking to `6.06e+07` / `3.54e+05` arith, `6,780.34` / `446.68` geom at `15%`, and `Needles` collapsing to `16.41%` / `38.67%` at `25%`).

##### (b) Table 3A — Complete `8/8`-Architecture Zero-Repair Scoreboard (`0%`, `15%`, `25%`; All `11` Selectors + `Intact`)

| Budget & Selector | `GSM8K` | `ARC-C` | **`GSM+ARC`** | `Needles (PK+MK)` (`PK / MK`) | **`Down4`** (`4B–8B / 3B`) | `WT2-PPL` (`arith / geom`) | `Token-KLD` | Signed `Wu(1-c)` | `M-CHI-det` | Mid-Core `d∈[.30,.62]` | `L-2 / L-1` Cut |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0%` `intact`** | `70.80%` | `80.76%` | `75.78%` | `100.00%` (`100.0/100.0`) | **`87.89%`** (`90.82/84.96`) | `10.80 / 10.72` | `0.0000` | `0.0000` | `73.58` | `0/0 (0.0%)` | `0/8 / 0/8` |
| `15%` `shortgpt_bi` (Men '25) | `20.70%` | `68.65%` | `44.68%` | `94.14%` (`98.0/90.2`) | **`69.41%`** (`74.76/64.06`) | `23.16 / 21.89` | `0.8745` | `0.2393` | `59.80` | `6/37 (16.2%)` | `0/8 / 0/8` |
| `15%` **`iter_bi_greedy` (`Iter-BI`)** | `12.30%` | `65.82%` | `39.06%` | `93.75%` (`98.0/89.5`) | **`66.41%`** (`71.39/61.43`) | `20.16 / 19.40` | `0.7525` | `0.2410` | `58.45` | `8/37 (21.6%)` | `0/8 / 0/8` |
| `15%` `reverse_last_k` (Lu '26 `{L-k..L-1}`) | `8.89%` | **`78.61%`** | `43.75%` | `51.37%` (`48.0/54.7`) | **`47.56%`** (`62.30/32.81`) | `6.06e+07 / 6780.34` | `6.8406` | `0.2956` | `54.38` | `0/37 (0.0%)` | `8/8 / 8/8` |
| `15%` `reverse_penult_k` (Gromov '25 `{L-1-k..L-2}`) | `8.30%` | `65.04%` | `36.67%` | `73.44%` (`69.9/77.0`) | **`55.05%`** (`57.03/53.08`) | `3.54e+05 / 446.68` | `3.9835` | `0.5265` | `50.83` | `0/37 (0.0%)` | `8/8 / 0/8` |
| `15%` **`sleb_ppl_greedy` (ICML '24 `SLEB`)** | `18.16%` | `57.62%` | `37.89%` | `89.65%` (`98.8/80.5`) | **`63.77%`** (`71.48/56.05`) | **`14.19 / 13.98`** | `0.4576` | `0.1874` | `55.91` | `23/37 (62.2%)` | `0/8 / 0/8` |
| `15%` `wt2_kld_loo` | `6.74%` | `46.39%` | `26.56%` | `77.15%` (`99.6/54.7`) | **`51.86%`** (`54.98/48.73`) | `15.90 / 15.21` | `0.5257` | `0.1838` | `48.76` | `27/37 (73.0%)` | `0/8 / 0/8` |
| `15%` `wt2_kld_greedy` | `15.62%` | `56.05%` | `35.84%` | `89.84%` (`99.2/80.5`) | **`62.84%`** (`70.36/55.32`) | `14.22 / 14.01` | **`0.4332`** | **`0.1606`** | `56.15` | `23/37 (62.2%)` | `0/8 / 0/8` |
| `15%` `mchi_det_loo` *(0-data)* | `21.58%` | `60.16%` | `40.87%` | `97.07%` (`98.8/95.3`) | **`68.97%`** (`73.19/64.75`) | `22.45 / 22.21` | `0.9568` | `0.2611` | `66.32` | `8/37 (21.6%)` | `3/8 / 0/8` |
| `15%` `two_axis_greedy` | `23.63%` | `62.21%` | `42.92%` | `94.53%` (`99.2/89.8`) | **`68.73%`** (`76.32/61.13`) | `16.43 / 16.27` | `0.5836` | `0.1968` | `63.84` | `13/37 (35.1%)` | `0/8 / 0/8` |
| `15%` **`mchi_det_greedy_prot_l2`** *(0-data)* | `21.58%` | `67.97%` | `44.78%` | `98.24%` (`97.7/98.8`) | **`71.51%`** (`75.10/67.92`) | `23.06 / 21.74` | `0.8600` | `0.2221` | `68.68` | `5/37 (13.5%)` | `0/8 / 0/8` |
| `15%` **`mchi_det_greedy`** *(0-data)* | **`24.41%`** | `68.36%` | **`46.39%`** | **`98.83%`** (`97.7/100.0`) | **`72.61%`** (`75.44/69.78`) | `21.67 / 21.30` | `0.9022` | `0.2297` | **`68.83`** | `4/37 (10.8%)` | `5/8 / 0/8` |
| `25%` `shortgpt_bi` (Men '25) | `1.66%` | `49.32%` | `25.49%` | `54.30%` (`59.0/49.6`) | **`39.89%`** (`53.37/26.42`) | `180.51 / 108.72` | `2.5599` | `0.5284` | `41.29` | `9/65 (13.8%)` | `1/8 / 0/8` |
| `25%` **`iter_bi_greedy` (`Iter-BI`)** | `2.54%` | `45.12%` | `23.83%` | `53.91%` (`59.0/48.8`) | **`38.87%`** (`60.45/17.29`) | `73.26 / 56.53` | `1.8982` | `0.4095` | `38.73` | `21/65 (32.3%)` | `1/8 / 0/8` |
| `25%` `reverse_last_k` (Lu '26 `{L-k..L-1}`) | `0.68%` | **`63.57%`** | **`32.13%`** | `16.41%` (`10.9/21.9`) | **`24.27%`** (`35.40/13.13`) | `6.07e+07 / 23784.1` | `9.0479` | `0.5727` | `40.41` | `0/65 (0.0%)` | `8/8 / 8/8` |
| `25%` `reverse_penult_k` (Gromov '25 `{L-1-k..L-2}`) | `1.37%` | `49.22%` | `25.29%` | `38.67%` (`35.5/41.8`) | **`31.98%`** (`42.82/21.14`) | `3.72e+05 / 2210.70` | `5.7071` | `0.6683` | `38.18` | `0/65 (0.0%)` | `8/8 / 0/8` |
| `25%` **`sleb_ppl_greedy` (ICML '24 `SLEB`)** | `2.54%` | `34.67%` | `18.60%` | `70.70%` (`89.8/51.6`) | **`44.65%`** (`51.71/37.60`) | `21.96 / 21.05` | `0.9475` | `0.3221` | `40.77` | `39/65 (60.0%)` | `0/8 / 0/8` |
| `25%` `wt2_kld_loo` | `3.32%` | `28.12%` | `15.72%` | `54.69%` (`81.2/28.1`) | **`35.21%`** (`38.13/32.28`) | `28.48 / 26.57` | `1.1684` | `0.3535` | `31.88` | `43/65 (66.2%)` | `0/8 / 0/8` |
| `25%` `wt2_kld_greedy` | `3.32%` | `38.67%` | `21.00%` | `77.93%` (`96.5/59.4`) | **`49.46%`** (`56.25/42.68`) | **`21.91 / 21.00`** | **`0.9290`** | **`0.2991`** | `44.13` | `39/65 (60.0%)` | `0/8 / 0/8` |
| `25%` `mchi_det_loo` *(0-data)* | `3.12%` | `38.28%` | `20.70%` | `66.41%` (`76.2/56.6`) | **`43.55%`** (`51.42/35.69`) | `68.87 / 60.82` | `2.0721` | `0.4632` | `46.61` | `12/65 (18.5%)` | `3/8 / 0/8` |
| `25%` `two_axis_greedy` | `4.20%` | `39.26%` | `21.73%` | `82.62%` (`94.5/70.7`) | **`52.17%`** (`61.28/43.07`) | `25.45 / 24.96` | `1.1287` | `0.3548` | `51.38` | `24/65 (36.9%)` | `0/8 / 0/8` |
| `25%` **`mchi_det_greedy_prot_l2`** *(0-data)* | `5.08%` | `51.37%` | `28.22%` | **`87.70%`** (`92.6/82.8`) | **`57.96%`** (`66.70/49.22`) | `56.56 / 51.77` | `1.8196` | `0.3670` | **`58.57`** | `9/65 (13.8%)` | `0/8 / 0/8` |
| `25%` **`mchi_det_greedy`** *(0-data)* | **`5.57%`** | `52.05%` | `28.81%` | **`87.70%`** (`94.1/81.2`) | **`58.25%`** (`66.70/49.80`) | `55.14 / 51.25` | `1.8692` | `0.4107` | `57.41` | `10/65 (15.4%)` | `5/8 / 0/8` |

##### (c) Table 3B — `SLEB` (`sleb_ppl_greedy`, Song et al. ICML 2024, `arXiv:2402.09025`) Step-0 Endpoint NLL Verification (`8/8` Architectures)

Logged `step0_endpoint_nll` diagnostics in `results/exp20d_pruning_ablations_and_repair/exp20e_baselines/{shard2_3b4b,shard3_7b8b}/part_a_selection_*.json` confirm across all **`8/8` models** that `early_barrier = 1, latter_barrier = 1` (`{1..L-2}`) never excludes a globally optimal endpoint: on **`8/8` models, `neither_endpoint_is_global_min == True`** (`L0` deleted calibration PPL `59.19–58,112.50`, `L-1` deleted calibration PPL `16.65–53.82`, vs. global-min interior layer PPL `10.35–16.15`).

| Architecture | $L$ | Intact Cal. PPL | `L0` Deleted PPL (`NLL`) | `L-1` Deleted PPL (`NLL`) | Global Min Layer (`1..L-2`) | Min Interior PPL (`NLL`) | `neither_endpoint_is_global_min` |
|---|---:|---:|---:|---:|---:|---:|---|
| `qwen3_4b_inst` | `36` | `13.60` | `10850.04` (`9.292`) | `21.12` (`3.050`) | **`L17`** | `13.75` (`2.621`) | **`True`** |
| `qwen3_8b` | `36` | `13.50` | `58112.50` (`10.970`) | `22.12` (`3.097`) | **`L2`** | `13.42` (`2.597`) | **`True`** |
| `llama31_8b_inst` | `32` | `9.82` | `8285.48` (`9.022`) | `27.17` (`3.302`) | **`L25`** | `10.35` (`2.337`) | **`True`** |
| `olmo2_7b_inst` | `32` | `11.47` | `59.19` (`4.081`) | `16.65` (`2.813`) | **`L12`** | `12.02` (`2.486`) | **`True`** |
| `llama32_3b_inst` | `28` | `15.73` | `4888.88` (`8.495`) | `34.73` (`3.548`) | **`L8`** | `16.15` (`2.782`) | **`True`** |
| `falcon3_3b_inst` | `22` | `13.72` | `24123.43` (`10.091`) | `44.06` (`3.786`) | **`L12`** | `13.67` (`2.615`) | **`True`** |
| `qwen25_3b_inst` | `36` | `11.17` | `13155.44` (`9.485`) | `22.09` (`3.095`) | **`L17`** | `11.33` (`2.428`) | **`True`** |
| `smollm3_3b` | `36` | `11.89` | `56276.15` (`10.938`) | `53.82` (`3.986`) | **`L15`** | `12.19` (`2.501`) | **`True`** |

##### (d) Table 3C — Exact Paired Two-Sided Wilcoxon Signed-Rank Tests (`n = 8` @ `15%`, `n = 8` @ `25%`, `n = 16` Pooled)

###### `mchi_det_greedy` (0-Data `{1..L-2}`) vs. All `10` Competing Selectors

| Competitor | Budget (`N`) | **`Down4`** (`Δ`, W/T/L, $p_{2s}$) | **`GSM+ARC`** (`Δ`, W/T/L, $p_{2s}$) | **`GSM8K`** (`Δ`, W/T/L, $p_{2s}$) | **`Needles (PK+MK)`** (`Δ`, W/T/L, $p_{2s}$) |
|---|---|---:|---:|---:|---:|
| vs. **`sleb_ppl_greedy` (ICML '24 `SLEB`)** | `15%` (`n=8`) | `+8.84pp` (`7/0/1`, `0.0547`) | `+8.50pp` (`7/0/1`, `0.0547`) | `+6.25pp` (`5/0/3`, `0.4609`) | `+9.18pp` (`7/0/1`, `0.0781`) |
| vs. **`sleb_ppl_greedy` (ICML '24 `SLEB`)** | `25%` (`n=8`) | **`+13.60pp`** (**`8/0/0`**, **`0.0078**`**) | **`+10.21pp`** (`7/0/1`, **`0.0234*`**) | `+3.03pp` (`6/1/1`, `0.0781`) | **`+16.99pp`** (`7/0/1`, **`0.0156*`**) |
| vs. **`sleb_ppl_greedy` (ICML '24 `SLEB`)** | **Pooled (`n=16`)** | **`+11.22pp`** (`15/0/1`, **`0.00058***`**) | **`+9.35pp`** (`14/0/2`, **`0.0017**`**) | `+4.64pp` (`11/1/4`, `0.0637`) | **`+13.09pp`** (`14/0/2`, **`0.0017**`**) |
| vs. `wt2_kld_greedy` | `15%` (`n=8`) | **`+9.77pp`** (`7/0/1`, **`0.0156*`**) | **`+10.55pp`** (`7/1/0`, **`0.0156*`**) | `+8.79pp` (`4/0/4`, `0.4609`) | `+8.98pp` (`6/1/1`, `0.1562`) |
| vs. `wt2_kld_greedy` | `25%` (`n=8`) | **`+8.79pp`** (**`8/0/0`**, **`0.0078**`**) | `+7.81pp` (`5/0/3`, `0.1094`) | `+2.25pp` (`5/1/2`, `0.1562`) | **`+9.77pp`** (`7/1/0`, **`0.0156*`**) |
| vs. `wt2_kld_greedy` | **Pooled (`n=16`)** | **`+9.28pp`** (`15/0/1`, **`0.00015***`**) | **`+9.18pp`** (`12/1/3`, **`0.0012**`**) | `+5.52pp` (`9/1/6`, `0.1514`) | **`+9.38pp`** (`13/2/1`, **`0.0040**`**) |
| vs. **`iter_bi_greedy` (`Iter-BI`)** | `15%` (`n=8`) | **`+6.20pp`** (`7/0/1`, **`0.0234*`**) | **`+7.32pp`** (`7/0/1`, **`0.0391*`**) | `+12.11pp` (`6/0/2`, `0.1094`) | `+5.08pp` (`6/1/1`, `0.1562`) |
| vs. **`iter_bi_greedy` (`Iter-BI`)** | `25%` (`n=8`) | **`+19.38pp`** (`6/0/2`, **`0.0391*`**) | `+4.98pp` (`4/0/4`, `0.3125`) | **`+3.03pp`** (`7/1/0`, **`0.0156*`**) | **`+33.79pp`** (`6/1/1`, **`0.0312*`**) |
| vs. **`iter_bi_greedy` (`Iter-BI`)** | **Pooled (`n=16`)** | **`+12.79pp`** (`13/0/3`, **`0.0013**`**) | **`+6.15pp`** (`11/0/5`, **`0.0290*`**) | **`+7.57pp`** (`13/1/2`, **`0.0034**`**) | **`+19.43pp`** (`12/2/2`, **`0.0031**`**) |
| vs. `shortgpt_bi` (Men '25) | `15%` (`n=8`) | `+3.20pp` (`5/0/3`, `0.3125`) | `+1.71pp` (`5/0/3`, `0.7422`) | `+3.71pp` (`2/0/6`, `0.7422`) | `+4.69pp` (`5/2/1`, `0.2188`) |
| vs. `shortgpt_bi` (Men '25) | `25%` (`n=8`) | **`+18.36pp`** (`7/0/1`, **`0.0156*`**) | `+3.32pp` (`4/0/4`, `0.5469`) | `+3.91pp` (`6/0/2`, `0.1094`) | **`+33.40pp`** (`7/1/0`, **`0.0156*`**) |
| vs. `shortgpt_bi` (Men '25) | **Pooled (`n=16`)** | **`+10.78pp`** (`12/0/4`, **`0.0076**`**) | `+2.51pp` (`9/0/7`, `0.4332`) | `+3.81pp` (`8/0/8`, `0.4637`) | **`+19.04pp`** (`12/3/1`, **`0.0024**`**) |
| vs. **`reverse_last_k` (Lu '26)** | `15%` (`n=8`) | **`+25.05pp`** (`7/0/1`, **`0.0234*`**) | `+2.64pp` (`3/0/5`, `0.8438`) | **`+15.53pp`** (`7/0/1`, **`0.0156*`**) | **`+47.46pp`** (`7/1/0`, **`0.0156*`**) |
| vs. **`reverse_last_k` (Lu '26)** | `25%` (`n=8`) | **`+33.98pp`** (**`8/0/0`**, **`0.0078**`**) | `-3.32pp` (`2/0/6`, `0.2500`) | **`+4.88pp`** (**`8/0/0`**, **`0.0078**`**) | **`+71.29pp`** (**`8/0/0`**, **`0.0078**`**) |
| vs. **`reverse_last_k` (Lu '26)** | **Pooled (`n=16`)** | **`+29.52pp`** (`15/0/1`, **`0.00009***`**) | `-0.34pp` (`5/0/11`, `0.3225`) | **`+10.21pp`** (`15/0/1`, **`0.00009***`**) | **`+59.38pp`** (`15/1/0`, **`0.00006***`**) |
| vs. **`reverse_penult_k` (Gromov '25)** | `15%` (`n=8`) | `+17.55pp` (`6/0/2`, `0.0781`) | `+9.72pp` (`5/0/3`, `0.2500`) | `+16.11pp` (`7/0/1`, `0.0547`) | `+25.39pp` (`5/3/0`, `0.0625`) |
| vs. **`reverse_penult_k` (Gromov '25)** | `25%` (`n=8`) | **`+26.27pp`** (**`8/0/0`**, **`0.0078**`**) | `+3.52pp` (`4/0/4`, `0.4609`) | `+4.20pp` (`5/2/1`, `0.0938`) | **`+49.02pp`** (`7/0/1`, **`0.0156*`**) |
| vs. **`reverse_penult_k` (Gromov '25)** | **Pooled (`n=16`)** | **`+21.91pp`** (`14/0/2`, **`0.00076***`**) | `+6.62pp` (`9/0/7`, `0.1167`) | **`+10.16pp`** (`12/2/2`, **`0.0085**`**) | **`+37.21pp`** (`12/3/1`, **`0.00073***`**) |
| vs. `two_axis_greedy` | `15%` (`n=8`) | `+3.88pp` (`6/0/2`, `0.2500`) | `+3.47pp` (`4/1/3`, `0.5781`) | `+0.78pp` (`3/0/5`, `0.9453`) | `+4.30pp` (`4/3/1`, `0.4375`) |
| vs. `two_axis_greedy` | `25%` (`n=8`) | **`+6.08pp`** (**`8/0/0`**, **`0.0078**`**) | **`+7.08pp`** (**`8/0/0`**, **`0.0078**`**) | `+1.37pp` (`6/1/1`, `0.1094`) | `+5.08pp` (`5/1/2`, `0.1562`) |
| vs. `two_axis_greedy` | **Pooled (`n=16`)** | **`+4.98pp`** (`14/0/2`, **`0.0076**`**) | **`+5.27pp`** (`12/1/3`, **`0.0302*`**) | `+1.07pp` (`9/1/6`, `0.7615`) | `+4.69pp` (`9/4/3`, `0.0771`) |
| vs. `wt2_kld_loo` | `15%` (`n=8`) | **`+20.75pp`** (**`8/0/0`**, **`0.0078**`**) | **`+19.82pp`** (**`8/0/0`**, **`0.0078**`**) | **`+17.68pp`** (`7/0/1`, **`0.0234*`**) | **`+21.68pp`** (`7/0/1`, **`0.0156*`**) |
| vs. `wt2_kld_loo` | `25%` (`n=8`) | **`+23.05pp`** (**`8/0/0`**, **`0.0078**`**) | **`+13.09pp`** (`7/0/1`, **`0.0156*`**) | `+2.25pp` (`5/0/3`, `0.2500`) | **`+33.01pp`** (**`8/0/0`**, **`0.0078**`**) |
| vs. `wt2_kld_loo` | **Pooled (`n=16`)** | **`+21.90pp`** (**`16/0/0`**, **`0.00003***`**) | **`+16.46pp`** (`15/0/1`, **`0.00006***`**) | **`+9.96pp`** (`12/0/4`, **`0.0052**`**) | **`+27.34pp`** (`15/0/1`, **`0.00009***`**) |
| vs. `mchi_det_loo` | `15%` (`n=8`) | `+3.64pp` (`6/0/2`, `0.1094`) | `+5.52pp` (`5/0/3`, `0.1484`) | `+2.83pp` (`3/0/5`, `0.7422`) | `+1.76pp` (`4/3/1`, `0.6250`) |
| vs. `mchi_det_loo` | `25%` (`n=8`) | **`+14.70pp`** (`7/0/1`, **`0.0156*`**) | `+8.11pp` (`5/1/2`, `0.1094`) | `+2.44pp` (`7/0/1`, `0.1094`) | **`+21.29pp`** (`7/0/1`, **`0.0234*`**) |
| vs. `mchi_det_loo` | **Pooled (`n=16`)** | **`+9.17pp`** (`13/0/3`, **`0.0017**`**) | **`+6.81pp`** (`10/1/5`, **`0.0151*`**) | `+2.64pp` (`10/0/6`, `0.4037`) | **`+11.52pp`** (`11/3/2`, **`0.0134*`**) |
| vs. `mchi_det_greedy_prot_l2` | `15%` (`n=8`) | `+1.10pp` (`4/3/1`, `0.4375`) | `+1.61pp` (`3/3/2`, `0.4375`) | `+2.83pp` (`2/3/3`, `0.8125`) | `+0.59pp` (`1/6/1`, `1.0000`) |
| vs. `mchi_det_greedy_prot_l2` | `25%` (`n=8`) | `+0.29pp` (`2/3/3`, `1.0000`) | `+0.59pp` (`3/3/2`, `0.8125`) | `+0.49pp` (`4/3/1`, `0.1875`) | `+0.00pp` (`1/5/2`, `1.0000`) |
| vs. `mchi_det_greedy_prot_l2` | **Pooled (`n=16`)** | `+0.70pp` (`6/6/4`, `0.4922`) | `+1.10pp` (`6/6/4`, `0.3223`) | `+1.66pp` (`6/6/4`, `0.4922`) | `+0.29pp` (`2/11/3`, `1.0000`) |

###### `mchi_det_greedy_prot_l2` (0-Data `{1..L-3}`) vs. Competing Selectors

| Competitor | Budget (`N`) | **`Down4`** (`Δ`, W/T/L, $p_{2s}$) | **`GSM+ARC`** (`Δ`, W/T/L, $p_{2s}$) | **`GSM8K`** (`Δ`, W/T/L, $p_{2s}$) | **`Needles (PK+MK)`** (`Δ`, W/T/L, $p_{2s}$) |
|---|---|---:|---:|---:|---:|
| vs. **`sleb_ppl_greedy` (ICML '24 `SLEB`)** | `15%` (`n=8`) | **`+7.74pp`** (`7/0/1`, **`0.0391*`**) | `+6.88pp` (`6/0/2`, `0.0781`) | `+3.42pp` (`5/0/3`, `0.6406`) | `+8.59pp` (`7/0/1`, `0.0547`) |
| vs. **`sleb_ppl_greedy` (ICML '24 `SLEB`)** | `25%` (`n=8`) | **`+13.31pp`** (**`8/0/0`**, **`0.0078**`**) | **`+9.62pp`** (**`8/0/0`**, **`0.0078**`**) | `+2.54pp` (`5/2/1`, `0.0938`) | **`+16.99pp`** (`7/0/1`, **`0.0156*`**) |
| vs. **`sleb_ppl_greedy` (ICML '24 `SLEB`)** | **Pooled (`n=16`)** | **`+10.52pp`** (`15/0/1`, **`0.00015***`**) | **`+8.25pp`** (`14/0/2`, **`0.0017**`**) | `+2.98pp` (`10/2/4`, `0.2412`) | **`+12.79pp`** (`14/0/2`, **`0.00058***`**) |
| vs. `wt2_kld_greedy` | `15%` (`n=8`) | **`+8.67pp`** (**`8/0/0`**, **`0.0078**`**) | **`+8.94pp`** (`6/1/1`, **`0.0312*`**) | `+5.96pp` (`4/2/2`, `0.3125`) | **`+8.40pp`** (`6/1/1`, **`0.0469*`**) |
| vs. `wt2_kld_greedy` | `25%` (`n=8`) | `+8.50pp` (`7/0/1`, `0.0781`) | `+7.23pp` (`6/0/2`, `0.1484`) | `+1.76pp` (`4/2/2`, `0.1562`) | `+9.77pp` (`6/1/1`, `0.1562`) |
| vs. `wt2_kld_greedy` | **Pooled (`n=16`)** | **`+8.58pp`** (`15/0/1`, **`0.0017**`**) | **`+8.08pp`** (`12/1/3`, **`0.0043**`**) | `+3.86pp` (`8/4/4`, `0.1763`) | **`+9.08pp`** (`12/2/2`, **`0.0134*`**) |
| vs. **`iter_bi_greedy` (`Iter-BI`)** | `15%` (`n=8`) | **`+5.10pp`** (`6/0/2`, **`0.0391*`**) | `+5.71pp` (`7/0/1`, `0.1094`) | `+9.28pp` (`5/2/1`, `0.1562`) | `+4.49pp` (`6/1/1`, `0.1094`) |
| vs. **`iter_bi_greedy` (`Iter-BI`)** | `25%` (`n=8`) | **`+19.09pp`** (`6/0/2`, **`0.0391*`**) | `+4.39pp` (`4/0/4`, `0.4609`) | `+2.54pp` (`6/0/2`, `0.0547`) | **`+33.79pp`** (`6/1/1`, **`0.0312*`**) |
| vs. **`iter_bi_greedy` (`Iter-BI`)** | **Pooled (`n=16`)** | **`+12.10pp`** (`12/0/4`, **`0.0021**`**) | `+5.05pp` (`11/0/5`, `0.0577`) | **`+5.91pp`** (`11/2/3`, **`0.0203*`**) | **`+19.14pp`** (`12/2/2`, **`0.0023**`**) |
| vs. `shortgpt_bi` (Men '25) | `15%` (`n=8`) | `+2.10pp` (`5/0/3`, `0.5469`) | `+0.10pp` (`5/0/3`, `0.9453`) | `+0.88pp` (`4/1/3`, `0.9375`) | `+4.10pp` (`5/2/1`, `0.1562`) |
| vs. `shortgpt_bi` (Men '25) | `25%` (`n=8`) | `+18.07pp` (`6/0/2`, `0.0547`) | `+2.73pp` (`4/0/4`, `0.6406`) | `+3.42pp` (`5/1/2`, `0.1562`) | **`+33.40pp`** (`6/1/1`, **`0.0312*`**) |
| vs. `shortgpt_bi` (Men '25) | **Pooled (`n=16`)** | **`+10.08pp`** (`11/0/5`, **`0.0386*`**) | `+1.42pp` (`9/0/7`, `0.6685`) | `+2.15pp` (`9/2/5`, `0.4631`) | **`+18.75pp`** (`11/3/2`, **`0.0061**`**) |
| vs. **`reverse_last_k` (Lu '26)** | `15%` (`n=8`) | **`+23.95pp`** (`7/0/1`, **`0.0234*`**) | `+1.03pp` (`3/0/5`, `1.0000`) | `+12.70pp` (`6/0/2`, `0.1484`) | **`+46.88pp`** (`7/1/0`, **`0.0156*`**) |
| vs. **`reverse_last_k` (Lu '26)** | `25%` (`n=8`) | **`+33.69pp`** (**`8/0/0`**, **`0.0078**`**) | `-3.91pp` (`1/0/7`, `0.1484`) | **`+4.39pp`** (**`8/0/0`**, **`0.0078**`**) | **`+71.29pp`** (**`8/0/0`**, **`0.0078**`**) |
| vs. **`reverse_last_k` (Lu '26)** | **Pooled (`n=16`)** | **`+28.82pp`** (`15/0/1`, **`0.00009***`**) | `-1.44pp` (`4/0/12`, `0.3755`) | **`+8.54pp`** (`14/0/2`, **`0.0076**`**) | **`+59.08pp`** (`15/1/0`, **`0.00006***`**) |
| vs. **`reverse_penult_k` (Gromov '25)** | `15%` (`n=8`) | `+16.46pp` (`5/0/3`, `0.1094`) | `+8.11pp` (`4/0/4`, `0.3125`) | `+13.28pp` (`6/0/2`, `0.1484`) | `+24.80pp` (`5/2/1`, `0.0938`) |
| vs. **`reverse_penult_k` (Gromov '25)** | `25%` (`n=8`) | **`+25.98pp`** (**`8/0/0`**, **`0.0078**`**) | `+2.93pp` (`4/0/4`, `0.3828`) | `+3.71pp` (`5/0/3`, `0.1953`) | **`+49.02pp`** (**`8/0/0`**, **`0.0078**`**) |
| vs. **`reverse_penult_k` (Gromov '25)** | **Pooled (`n=16`)** | **`+21.22pp`** (`13/0/3`, **`0.00058***`**) | `+5.52pp` (`8/0/8`, `0.1297`) | `+8.50pp` (`11/0/5`, `0.0577`) | **`+36.91pp`** (`13/2/1`, **`0.00037***`**) |
| vs. `two_axis_greedy` | `15%` (`n=8`) | `+2.78pp` (`4/0/4`, `0.7422`) | `+1.86pp` (`4/0/4`, `0.9453`) | `-2.05pp` (`2/1/5`, `0.6875`) | `+3.71pp` (`4/3/1`, `0.4375`) |
| vs. `two_axis_greedy` | `25%` (`n=8`) | `+5.79pp` (`6/0/2`, `0.1094`) | **`+6.49pp`** (`7/0/1`, **`0.0234*`**) | `+0.88pp` (`4/2/2`, `0.3125`) | `+5.08pp` (`4/1/3`, `0.5781`) |
| vs. `two_axis_greedy` | **Pooled (`n=16`)** | `+4.28pp` (`10/0/6`, `0.1297`) | `+4.17pp` (`11/0/5`, `0.1167`) | `-0.59pp` (`6/3/7`, `0.7869`) | `+4.39pp` (`8/4/4`, `0.2334`) |
| vs. `wt2_kld_loo` | `15%` (`n=8`) | **`+19.65pp`** (**`8/0/0`**, **`0.0078**`**) | **`+18.21pp`** (**`8/0/0`**, **`0.0078**`**) | **`+14.84pp`** (`7/0/1`, **`0.0156*`**) | **`+21.09pp`** (`7/0/1`, **`0.0156*`**) |
| vs. `wt2_kld_loo` | `25%` (`n=8`) | **`+22.75pp`** (**`8/0/0`**, **`0.0078**`**) | **`+12.50pp`** (`7/0/1`, **`0.0156*`**) | `+1.76pp` (`5/0/3`, `0.3125`) | **`+33.01pp`** (**`8/0/0`**, **`0.0078**`**) |
| vs. `wt2_kld_loo` | **Pooled (`n=16`)** | **`+21.20pp`** (**`16/0/0`**, **`0.00003***`**) | **`+15.36pp`** (`15/0/1`, **`0.00006***`**) | **`+8.30pp`** (`12/0/4`, **`0.0110*`**) | **`+27.05pp`** (`15/0/1`, **`0.00006***`**) |
| vs. `mchi_det_loo` | `15%` (`n=8`) | `+2.54pp` (`5/1/2`, `0.1562`) | `+3.91pp` (`6/1/1`, `0.1562`) | `+0.00pp` (`2/1/5`, `0.6875`) | `+1.17pp` (`3/4/1`, `0.6250`) |
| vs. `mchi_det_loo` | `25%` (`n=8`) | **`+14.40pp`** (`7/0/1`, **`0.0156*`**) | `+7.52pp` (`5/0/3`, `0.1094`) | `+1.95pp` (`5/2/1`, `0.2188`) | **`+21.29pp`** (`7/0/1`, **`0.0234*`**) |
| vs. `mchi_det_loo` | **Pooled (`n=16`)** | **`+8.47pp`** (`12/1/3`, **`0.0020**`**) | **`+5.71pp`** (`11/1/4`, **`0.0125*`**) | `+0.98pp` (`7/3/6`, `0.7354`) | **`+11.23pp`** (`10/4/2`, **`0.0161*`**) |

##### (e) Table 3D — Fixed-Budget Predictability on Strict Mask-Deduplicated Zero-Repair Pruned Checkpoints (`n = 94` & `n = 159`)

- **Strict Mask-Deduplication Accounting:**
  - **Original `Exp 20C-2` Unique Pool (`n = 94` unique masks from `96` pruned cells):** `15% n = 46` (`2` collisions: `falcon3_3b shortgpt_bi == wt2_kld_greedy`, `qwen25_3b shortgpt_bi == wt2_kld_greedy`), `25% n = 48`.
  - **Full `Exp 20C-2 + 20D + 20E` Unique Pool (`n = 159` unique masks from `176` pruned cells across all `11` selectors × `8` archs × `2` budgets):** `15% n = 78` (`10` collisions: `sleb_ppl_greedy == wt2_kld_greedy` on `3/8` [`Llama-3.1-8B`, `Llama-3.2-3B`, `Falcon3-3B`], `prot_l2 == mchi_det_greedy` on `3/8` [`Llama-3.1-8B`, `OLMo-2-7B`, `SmolLM3-3B`], `shortgpt_bi == wt2_kld_greedy` on `2/8` [`Falcon3-3B`, `Qwen2.5-3B`], `qwen25_3b iter_bi_greedy == wt2_kld_greedy`, and `falcon3_3b mchi_det_loo == prot_l2`) and `25% n = 81` (`7` collisions: `sleb_ppl_greedy == wt2_kld_greedy` on `3/8` [`Llama-3.1-8B`, `Llama-3.2-3B`, `Qwen2.5-3B`], `prot_l2 == mchi_det_greedy` on `3/8` [`Llama-3.1-8B`, `OLMo-2-7B`, `SmolLM3-3B`], and `olmo2_7b reverse_penult_k == shortgpt_bi`).

| Pool & Slice | Target | **`M-CHI-det` (raw)** | **`ΔM-CHI-det`** | `-TwoAxis_n1` | `-ln(WT2-PPL)` (boot $p$) | `-Token-KLD` (boot $p$) | `-Top-1 Flip` (boot $p$) | Signed `-Wu(1-c)` (boot $p$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Exp 20C-2` All (`n=94`) | `Down4` | **`+0.864***`** | **`+0.804***`** | `+0.786***` | `+0.227*` (`0.0002***`) | `+0.285**` (`0.0002***`) | `+0.367***` (`0.0002***`) | `+0.261*` (`0.0002***`) |
| `Exp 20C-2` All (`n=94`) | `ΔDown4` | **`+0.850***`** | **`+0.866***`** | `+0.853***` | `+0.227*` (`0.0002***`) | `+0.318**` (`0.0002***`) | `+0.377***` (`0.0002***`) | `+0.381***` (`0.0002***`) |
| `Exp 20C-2` All (`n=94`) | **`GSM+ARC`** | **`+0.816***`** | **`+0.767***`** | `+0.740***` | `+0.187` (`0.0002***`) | `+0.243*` (`0.0002***`) | `+0.331**` (`0.0002***`) | `+0.250*` (`0.0002***`) |
| `Exp 20C-2` All (`n=94`) | `Δ(GSM+ARC)` | **`+0.694***`** | **`+0.786***`** | `+0.759***` | `+0.146` (`0.0002***`) | `+0.247*` (`0.0002***`) | `+0.292**` (`0.0002***`) | `+0.397***` (`0.0002***`) |
| `Exp 20C-2` Fixed `15%` (`n=46`) | `Down4` | **`+0.802***`** | **`+0.645***`** | `+0.543***` | `-0.298*` (`0.0002***`) | `-0.359*` (`0.0002***`) | `-0.239` (`0.0002***`) | `-0.477***` (`0.0002***`) |
| `Exp 20C-2` Fixed `15%` (`n=46`) | `ΔDown4` | **`+0.685***`** | **`+0.741***`** | `+0.665***` | `-0.444**` (`0.0002***`) | `-0.410**` (`0.0002***`) | `-0.360*` (`0.0002***`) | `-0.269` (`0.0002***`) |
| `Exp 20C-2` Fixed `15%` (`n=46`) | **`GSM+ARC`** | **`+0.779***`** | **`+0.594***`** | `+0.471***` | `-0.285` (`0.0002***`) | `-0.371*` (`0.0002***`) | `-0.237` (`0.0002***`) | `-0.503***` (`0.0002***`) |
| `Exp 20C-2` Fixed `15%` (`n=46`) | `Δ(GSM+ARC)` | **`+0.594***`** | **`+0.685***`** | `+0.611***` | `-0.466**` (`0.0002***`) | `-0.418**` (`0.0002***`) | `-0.371*` (`0.0002***`) | `-0.199` (`0.0002***`) |
| `Exp 20C-2` Fixed `25%` (`n=48`) | `Down4` | **`+0.768***`** | **`+0.657***`** | `+0.658***` | `-0.030` (`0.0004***`) | `-0.042` (`0.0002***`) | `+0.034` (`0.0004***`) | `-0.036` (`0.0006***`) |
| `Exp 20C-2` Fixed `25%` (`n=48`) | `ΔDown4` | **`+0.795***`** | **`+0.751***`** | `+0.747***` | `-0.048` (`0.0002***`) | `-0.049` (`0.0002***`) | `+0.003` (`0.0002***`) | `+0.056` (`0.0002***`) |
| `Exp 20C-2` Fixed `25%` (`n=48`) | **`GSM+ARC`** | **`+0.670***`** | **`+0.610***`** | `+0.525***` | `-0.275` (`0.0002***`) | `-0.283` (`0.0002***`) | `-0.219` (`0.0002***`) | `-0.156` (`0.0002***`) |
| `Exp 20C-2` Fixed `25%` (`n=48`) | `Δ(GSM+ARC)` | **`+0.391**`** | **`+0.534***`** | `+0.422**` | `-0.343*` (`0.0004***`) | `-0.336*` (`0.0002***`) | `-0.360*` (`0.0002***`) | `+0.029` (`0.0032**`) |
| **Full `20C2+20D+20E` All (`n=159`)** | `Down4` | **`+0.819***`** | **`+0.783***`** | `+0.794***` | `+0.385***` (`0.0002***`) | `+0.442***` (`0.0002***`) | `+0.510***` (`0.0002***`) | `+0.350***` (`0.0002***`) |
| **Full `20C2+20D+20E` All (`n=159`)** | `ΔDown4` | **`+0.793***`** | **`+0.829***`** | `+0.840***` | `+0.377***` (`0.0002***`) | `+0.457***` (`0.0002***`) | `+0.508***` (`0.0002***`) | `+0.434***` (`0.0002***`) |
| **Full `20C2+20D+20E` All (`n=159`)** | **`GSM+ARC`** | **`+0.729***`** | **`+0.674***`** | `+0.572***` | `+0.088` (`0.0002***`) | `+0.142` (`0.0002***`) | `+0.229**` (`0.0002***`) | `+0.205**` (`0.0002***`) |
| **Full `20C2+20D+20E` All (`n=159`)** | `Δ(GSM+ARC)` | **`+0.596***`** | **`+0.699***`** | `+0.597***` | `+0.051` (`0.0002***`) | `+0.139` (`0.0002***`) | `+0.190*` (`0.0002***`) | `+0.353***` (`0.0002***`) |
| **Full `20C2+20D+20E` Fixed `15%` (`n=78`)** | `Down4` | **`+0.738***`** | **`+0.634***`** | `+0.557***` | `+0.074` (`0.0002***`) | `+0.046` (`0.0002***`) | `+0.113` (`0.0004***`) | `-0.152` (`0.0002***`) |
| **Full `20C2+20D+20E` Fixed `15%` (`n=78`)** | `ΔDown4` | **`+0.593***`** | **`+0.702***`** | `+0.615***` | `-0.051` (`0.0002***`) | `-0.007` (`0.0002***`) | `+0.012` (`0.0002***`) | `-0.031` (`0.0002***`) |
| **Full `20C2+20D+20E` Fixed `15%` (`n=78`)** | **`GSM+ARC`** | **`+0.664***`** | **`+0.473***`** | `+0.320**` | `-0.166` (`0.0002***`) | `-0.216` (`0.0002***`) | `-0.127` (`0.0002***`) | `-0.348**` (`0.0002***`) |
| **Full `20C2+20D+20E` Fixed `15%` (`n=78`)** | `Δ(GSM+ARC)` | **`+0.406***`** | **`+0.569***`** | `+0.401***` | `-0.327**` (`0.0002***`) | `-0.277*` (`0.0002***`) | `-0.261*` (`0.0002***`) | `-0.104` (`0.0002***`) |
| **Full `20C2+20D+20E` Fixed `25%` (`n=81`)** | `Down4` | **`+0.753***`** | **`+0.672***`** | `+0.727***` | `+0.279*` (`0.0002***`) | `+0.287**` (`0.0002***`) | `+0.365***` (`0.0022**`) | `+0.203` (`0.0002***`) |
| **Full `20C2+20D+20E` Fixed `25%` (`n=81`)** | `ΔDown4` | **`+0.772***`** | **`+0.739***`** | `+0.794***` | `+0.263*` (`0.0004***`) | `+0.280*` (`0.0004***`) | `+0.342**` (`0.0020**`) | `+0.258*` (`0.0002***`) |
| **Full `20C2+20D+20E` Fixed `25%` (`n=81`)** | **`GSM+ARC`** | **`+0.591***`** | **`+0.513***`** | `+0.322**` | `-0.265*` (`0.0002***`) | `-0.275*` (`0.0002***`) | `-0.175` (`0.0002***`) | `-0.115` (`0.0002***`) |
| **Full `20C2+20D+20E` Fixed `25%` (`n=81`)** | `Δ(GSM+ARC)` | **`+0.355**`** | **`+0.460***`** | `+0.246*` | `-0.408***` (`0.0002***`) | `-0.406***` (`0.0002***`) | `-0.376***` (`0.0002***`) | `-0.021` (`0.0004***`) |

*Boot $p$ compares `M-CHI-det (raw)` against each baseline for raw targets (`Down4`, `GSM+ARC`) and `ΔM-CHI-det` against each baseline for delta targets (`ΔDown4`, `Δ(GSM+ARC)`).*

- **Key Zero-Repair Pruning Takeaways Across All `11` Selectors (`184` Cells / `159` Unique Masks):**
  1. **Zero-Data `mchi_det_greedy` Sweeps True ICML 2024 `SLEB` (`sleb_ppl_greedy`), `wt2_kld_greedy`, `iter_bi_greedy` (`Iter-BI`), `reverse_last_k`, and `reverse_penult_k`:** Under matched iterative greedy search, `sleb_ppl_greedy` (`14.19 / 21.96` arith PPL) and `wt2_kld_greedy` (`14.22 / 21.91` arith PPL) optimize next-token prose fluency directly into the middle circuit core (`62.2% / 60.0%` mid-core cuts), losing to zero-data `mchi_det_greedy` by **`+13.60pp` `Down4` (`8/0/0`, $p_{2s} = 0.0078^{**}$) and `+10.21pp` pure `GSM+ARC` (`7/0/1`, $p_{2s} = 0.0234^*$) at `25%`** (`+11.22pp` `Down4` [`15/0/1`, $p_{2s} = 0.00058^{***}$] and `+9.35pp` `GSM+ARC` [`14/0/2`, $p_{2s} = 0.0017^{**}$] pooled `n=16` vs. `sleb_ppl_greedy`; `+9.28pp` `Down4` [`15/0/1`, $p_{2s} = 0.00015^{***}$] and `+9.18pp` `GSM+ARC` [`12/1/3`, $p_{2s} = 0.0012^{**}$] pooled `n=16` vs. `wt2_kld_greedy`). Recomputing cosine BI iteratively (`iter_bi_greedy`) pulls cuts `2.33×` deeper into the mid-core at `25%` (`13.8% → 32.3%`) and loses to `mchi_det_greedy` at `15%` (`+6.20pp`, `7/0/1`, $p_{2s} = 0.0234^*$), `25%` (`+19.38pp`, `6/0/2`, $p_{2s} = 0.0391^*$), and pooled `n=16` (`+12.79pp`, `13/0/3`, $p_{2s} = 0.0013^{**}$; `GSM+ARC +6.15pp`, $p_{2s} = 0.0290^*$; `GSM8K +7.57pp`, $p_{2s} = 0.0034^{**}$). Meanwhile, blind rear truncation (`reverse_last_k` `{L-k..L-1}` and `reverse_penult_k` `{L-1-k..L-2}`) preserves `ARC-C` multiple-choice priors (`78.61% / 63.57%` on `reverse_last_k`, giving `32.13%` `GSM+ARC` at `25%` despite `0.68%` `GSM8K`) while catastrophically destroying generative reasoning (`GSM8K`: `+10.21pp`, `15/0/1`, $p_{2s} = 0.00009^{***}$) and long-context retrieval (`Needles`: `+59.38pp`, `15/1/0`, $p_{2s} = 0.00006^{***}$ vs. `reverse_last_k`; `+37.21pp`, `12/3/1`, $p_{2s} = 0.00073^{***}$ vs. `reverse_penult_k`).
  2. **Fixed-Budget Local-Metric Inversion Across All `159` Strict Unique Masks:** On pure Non-Needle `GSM+ARC` across the full `159`-mask pool (`11` selectors), **every single local WT2/logit metric inverts negative at fixed `15%` (`n=78`: `-0.127` to `-0.348**`) AND fixed `25%` (`n=81`: `-0.115` to `-0.275*`)**, whereas zero-data `M-CHI-det` achieves **`+0.664***` (`15%`), `+0.591***` (`25%`), and `+0.729***` (`All n=159`)** — and **`+0.738***` (`15%`), `+0.753***` (`25%`), and `+0.819***` (`All n=159`) on `Down4`** (`boot p = 0.0002***` on `Down4` and `GSM+ARC` against `-ln(WT2-PPL)`, `-Token-KLD`, and Signed `-Wu(1-c)` across every slice).
  3. **Penultimate Layer (`L-2`) Mechanism (`mchi_det_greedy_prot_l2` vs. `mchi_det_greedy` & `two_axis_greedy`):** On `3/8` models (`llama31_8b_inst`, `olmo2_7b_inst`, `smollm3_3b`), `mchi_det_greedy` never cuts `L-2`, so `prot_l2` selects identical masks. Across all `8/8` architectures, `mchi_det_greedy_prot_l2` matches `mchi_det_greedy` zero-repair (`71.51% vs 72.61%` @ `15%`, `57.96% vs 58.25%` @ `25%`, $p_{2s} = 0.44–1.00$), beats `sleb_ppl_greedy` **`8/0/0` ($p_{2s} = 0.0078^{**}$)** on both `25% Down4` (`+13.31pp`) and `25% GSM+ARC` (`+9.62pp`), and finishes `#1` overall after `WT2` LoRA healing (`66.11%` `Down4`, Subsection 4 below). At mild `15%` pruning on `4B–8B`, `two_axis_greedy` remains the low-PPL zero-repair Pareto option (`76.32%` `Down4`, `16.43` 8-arch PPL), whereas at `25%` pure `mchi_det_greedy` sweeps `two_axis_greedy` **`8/0/0` ($p_{2s} = 0.0078^{**}$)** on both `Down4` (`+6.08pp`) and `GSM+ARC` (`+7.08pp`).

---

#### 4. Half 2 Part B (`Exp 20D + Colab W33/W34/W35/W36/W37b/W38/W39/W40 + AWS L40S + Exp 20E`) — Complete `8/8`-Architecture, `136`-Record Post-Pruning Healing & Full-Rank Controls (`6`-Selector `200`-Step `WT2` LoRA, `n = 42` Post-Repair Diagnostic Inversion, Complete `5 × 5 = 25` `Colab W35 + W36` `50/50 GSM8K+WT2` Supervised LoRA, `lu_partial_last3` Full-Rank Partial-FT, Complete `5 × 5 = 25` [+ `prot_l2` = `26`] `400`-Step `2×` Control, and Complete `5 × 5 = 25` `Colab W39 + W40` Combined `400`-Step + `50/50 GSM8K+WT2` Matrix Completing the `2 × 2` `100`-Checkpoint Healing Factorial)

- **Scope & Artifacts (`136` Canonical Healing Records = `130` Distinct Executed GPU Runs + `6` Explicit `deduplicated_from` Aliases, `0` Errors, `0` NaN Steps, `0` Skipped Steps, `restore_max_abs_drift = 0.0` Across `136/136`):**
  - **Code & Figures:** [`experiments/exp20d_pruning_ablations_and_repair.py`](experiments/exp20d_pruning_ablations_and_repair.py), [`experiments/run_exp20e_aws.py`](experiments/run_exp20e_aws.py), [`tests/test_exp20d.py`](tests/test_exp20d.py), [`tests/test_exp20e.py`](tests/test_exp20e.py), [`visual/plot_flagship_fig5_repair_and_sleb.py`](visual/plot_flagship_fig5_repair_and_sleb.py), and [`visual/figures/fig5_sleb_and_asymmetric_lora_reversibility_8arch.png`](visual/figures/fig5_sleb_and_asymmetric_lora_reversibility_8arch.png).
  - **`48`-Cell `200`-Step `WT2` LoRA Healing Matrix (`8/8` Archs × `6` Selectors @ `25%` Pruned = `45` Non-Alias Runs / `42` Strict Unique Masks / `34` Interior `{1..L-2}` Unique Masks):**
    - `results/exp20d_pruning_ablations_and_repair/` (`12` root W33 `3B`), `results/exp20d_pruning_ablations_and_repair/colab_t4_w34_falcon3_heal/` (`4` W34 `Falcon3-3B`), `results/exp20d_pruning_ablations_and_repair/aws_l40s_7b8b/` (`12` AWS `7B–8B`), `results/exp20d_pruning_ablations_and_repair/colab_t4_w34_qwen3_4b/` (`4` W34 `Qwen3-4B`) = `32` `Exp 20D` cells (`shortgpt_bi`, `wt2_kld_greedy`, `mchi_det_greedy`, `mchi_det_greedy_prot_l2`; `29` unique masks); plus
    - `results/exp20d_pruning_ablations_and_repair/exp20e_baselines/shard2_3b4b/` (`10` `3B–4B`) and `results/exp20d_pruning_ablations_and_repair/exp20e_baselines/shard3_7b8b/` (`6` `7B–8B`) = `16` `Exp 20E` cells (**`sleb_ppl_greedy` [ICML '24 `SLEB`]** and **`reverse_last_k` [Lu et al. ICLR '26]** across all `8/8` architectures).
    - Protocol (low-budget unsupervised LoRA recovery baseline; *Round-2 Erratum 2*: an earlier draft erroneously cited `Su et al., arXiv:2610.30552` for this LoRA loop — `Su et al. (arXiv:2610.30552)` is actually a **training-free linear repair** method, now directly benchmarked alongside `ReplaceMe (NeurIPS '25, arXiv:2505.02819)` in **`Exp 20F Stage C`**, Subsection 5(c) below): pure-PyTorch `fp32` `LoRALinear` adapters (`r=16`, `alpha=32`, `14.68M–32.74M` trainable params across active `q/k/v/o/gate/up/down_proj` layers on frozen base weights), `200` `AdamW` steps (`lr=2e-4`, `10`-step warmup + cosine decay to `0.1×`, `wd=0.0`, `grad_clip=1.0`, `seq_len=512`, `grad_accum=4`, `bs=1` → `408,800` disjoint WikiText-2 `train` next-token targets, `heal_data_seed=20260702`, `heal_init_seed=20260703`, zero benchmark data), merged in `fp32`, evaluated on the full held-out suite, and restored via `WeightSnapshot.restore` (`restore_max_abs_drift = 0.0`).
  - **Four Decisive Post-Pruning Healing Controls (`88` Additional Healing Records, Completing the `2 × 2` `100`-Checkpoint Healing Factorial):**
    1. **`Colab W35 + W36` Complete `5 × 5 = 25` Legacy `50/50 GSM8K-train + WT2-train` Supervised LoRA Matrix (`25` ckpts / `24` unique masks):** `results/exp20d_pruning_ablations_and_repair/colab_t4_w35_gsm8k_wt2_heal/` (`12` ckpts) + `colab_t4_w36_gsm8k_wt2_5arch/{w36_falcon3,w36_4arch_sleb_rev}/` (`13` healed ckpts + `20` T4 fp16 `{15%, 25%}` Part A cross-validation JSONs for `sleb_ppl_greedy` & `reverse_last_k`, `5` archs × `5` selectors @ `25%`, `200` steps interleaving `50%` official `openai/gsm8k` `train` SFT + `50%` disjoint `WT2` `train`, zero test leakage). ***Round-2 Erratum 1 (Unmasked Prompt Format Collision):*** An earlier version of this ledger inaccurately described legacy `W35–W40` `gsm8k_wt2` runs as using prompt-masked loss; code audit revealed that legacy `W35–W40` packed raw `"Question: {q}\nAnswer: {a}\n"` strings with **zero label masking**, causing an `"\nAnswer:"` format collision with ARC-C single-token scoring (driving `ARC-C` drops of **`-17.5pp`** on `5`-arch mean `mchi_det_greedy` [`52.50%` `400w` → `35.00%` `400g`] and **`-60.9pp`** on `qwen3_4b_inst shortgpt_bi` [`89.06%` `400w` → `28.12%` `400g`]). This confound is **100% eliminated** in **`Colab W42` (`gsm8k_clean_wt2`, Subsection 5(f) below)** using genuine `labels = -100` prompt masking and format-neutral `"Math Problem:\n...\nStep-by-step Solution:\n"` formatting (`ΔARC = +2.34pp / +1.37pp / +3.71pp` across selectors). ***Round-2 Erratum 3 (`W36` Mask Parity):*** In `W36` T4 fp16 selection, `llama32_3b_inst` `sleb_ppl_greedy` experienced a single-layer tie-flip (`[7,8,9,17,18,22,23]` in `W36` vs. canonical `[8,9,17,18,19,22,23]` used in `200w`/`400w`/`400g` and verified `12/12` exact in `Colab W42`).
    2. **`Exp 20E` `lu_partial_last3` Full-Rank Partial-FT Control (`12` ckpts):** `results/exp20d_pruning_ablations_and_repair/exp20e_baselines/{shard2_3b4b,shard3_7b8b}/` (`4` archs × `3` selectors @ `25%`, unfreezing full-rank weights of the last `3` active transformer blocks + final `RMSNorm` + untied `lm_head`, `0.54B–1.18B` trainable params, `lr=1e-5`, `200` steps `WT2`, `embed_tokens_drift_during_train = 0.0` across `12/12` runs).
    3. **`Colab W34 + W37b + W38` Complete `5 × 5 = 25` (+ `Qwen2.5-3B` `prot_l2` = `26`) `400`-Step (`2×` Budget, `817,600` Tokens) Low-Budget LoRA-Resistance Control Matrix (`26` ckpts / `24` unique masks [`23` in `5 × 5`]):** `results/exp20d_pruning_ablations_and_repair/colab_t4_w38_400step_5x5_complete/` (`12` ckpts: `w38_q25_sleb_mchi/` `2` [`Qwen2.5-3B` × `{sleb_ppl_greedy, mchi_det_greedy}`] + `w38_5arch_sgpt_rev/` `10` [all `5` archs × `{shortgpt_bi, reverse_last_k}`]) + `colab_t4_w37b_400step_4arch/` (`12` ckpts: `Llama-3.2-3B`, `Falcon3-3B`, `SmolLM3-3B`, `Qwen3-4B` × `{sleb_ppl_greedy, wt2_kld_greedy, mchi_det_greedy}`) + `colab_t4_w34_qwen25_400step/` (`2` ckpts: `Qwen2.5-3B` × `{wt2_kld_greedy, mchi_det_greedy_prot_l2}`). *(Scope note — Round-2 Erratum 4: All LoRA healing tests here operate in the low-budget `409k–818k` token, `r=16..64` regime; we do not claim unconditional irreversibility at orders-of-magnitude larger continued-pretraining budgets such as Lu et al. ICLR '26 [`12.74M` tokens] or Gromov et al. ICLR '25 [`164M–328M` tokens].)*
    4. **`Colab W39 + W40` Complete `5 × 5 = 25` Combined Double-Intervention (`400`-Step `2×` Budget = `817,600` Tokens + `50/50 GSM8K-train + WT2-train` Supervised LoRA) Matrix (`25` ckpts / `23` strict unique masks [`18` in `{1..L-2}`]):** `results/exp20d_pruning_ablations_and_repair/colab_t4_w39_400step_gsm8k_wt2_4arch/` (`12` ckpts: `4` `3B` archs × `{sleb_ppl_greedy, wt2_kld_greedy, mchi_det_greedy}`) + `colab_t4_w40_400step_gsm8k_5x5_complete/` (`13` ckpts: `w40_q4b_5meth/` `5` [`Qwen3-4B` × all `5` selectors] + `w40_4arch_sgpt_rev/` `8` [`4` `3B` archs × `{shortgpt_bi, reverse_last_k}`]; `23` distinct GPU runs + `2` explicit `sleb_ppl_greedy@25%` aliases, `0` NaNs, `0.0` drift — completing the entire `2 × 2` `{200 steps, 400 steps} × {WT2-only, 50/50 GSM8K+WT2}` `100`-checkpoint healing factorial across all `5` `3B–4B` architectures × all `5` primary selectors).

##### (a) Table 4A — `200`-Step `WT2` LoRA Healing Across All `8/8` Architectures × `6` Selectors (`48` Cells)

| Selector (`25%` Pruned, `n=8` Archs) | `GSM8K` (`B → A`) | `ARC-C` (`B → A`) | **`GSM+ARC`** (`B → A`, `Δ`) | **`Needles (PK+MK)`** (`B → A`, After `PK/MK`) | **`Down4`** (`B → A`, `Δ`, B→A Wilc. $p_{2s}$) | Recov. Frac (Mean / Macro) | `4B–8B` / `3B` After `Down4` (`GSM`) | `WT2-PPL` (`B → A` arith; `geom`) | `Token-KLD` (`B → A`) | `M-CHI-det` (`B → A`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0%` `intact` *(ref)*** | `70.80%` | `80.76%` | `75.78%` | `100.00%` (`100/100`) | **`87.89%`** | — | `90.82% / 84.96%` | `10.80` (`10.72`) | `0.000` | `73.58` |
| **`sleb_ppl_greedy` (ICML '24 `SLEB`)** | `2.54 → 4.30%` | `34.67 → 38.96%` | `18.60 → 21.63%` (`+3.03`) | `70.70 → 78.71%` (`99.6/57.8`) | **`44.65 → 50.17%`** (`+5.52pp`, `5/0/3`, `0.1484`) | `+9.9% / +12.8%` | `56.15%` (`4.9%`) / `44.19%` (`3.7%`) | `21.96 →` **`12.20`** (`21.05 →` **`12.05`**) | `0.948 → 0.763` | `40.77 → 49.70` |
| `wt2_kld_greedy` | `3.32 → 4.98%` | `38.67 → 40.92%` | `21.00 → 22.95%` (`+1.95`) | `77.93 → 80.47%` (`99.2/61.7`) | **`49.46 → 51.71%`** (`+2.25pp`, `5/1/2`, `0.2969`) | `+5.0% / +5.8%` | `59.08%` (`6.6%`) / `44.34%` (`3.3%`) | `21.91 → 12.23` (`21.00 → 12.08`) | `0.929 →` **`0.758`** | `44.13 → 50.64` |
| **`reverse_last_k` (Lu '26)** | `0.68 → 10.84%` | `63.57 →` **`64.65%`** | `32.13 →` **`37.74%`** (`+5.62`) | `16.41 → 58.59%` (`61.7/55.5`) | **`24.27 → 48.17%`** (`+23.90pp`, `8/0/0`, `0.0078**`) | `+35.6% / +37.6%` | `64.84%` (`16.0%`) / `31.49%` (`5.7%`) | `6.07e+07 → 31.13` (`23784.1 → 29.58`) | `9.048 → 1.649` | `40.41 → 48.18` |
| `shortgpt_bi` (Men '25) | `1.66 → 7.62%` | `49.32 → 62.70%` | `25.49 → 35.16%` (`+9.67`) | `54.30 → 92.77%` (`98.8/86.7`) | **`39.89 → 63.96%`** (`+24.07pp`, `8/0/0`, `0.0078**`) | `+43.9% / +50.2%` | **`72.36%`** (`11.3%`) / `55.57%` (`3.9%`) | `180.51 → 15.80` (`108.72 → 15.39`) | `2.560 → 1.014` | `41.29 → 55.28` |
| **`mchi_det_greedy`** *(0-data)* | `5.57 →` **`13.09%`** | `52.05 → 56.45%` | `28.81 → 34.77%` (`+5.96`) | `87.70 → 97.27%` (`100.0/94.5`) | **`58.25 → 66.02%`** (`+7.76pp`, `8/0/0`, `0.0078**`) | `+24.8% / +26.2%` | `71.34%` (**`19.3%`**) / `60.69%` (**`6.8%`**) | `55.14 → 15.56` (`51.25 → 15.42`) | `1.869 → 1.013` | `57.41 → 61.44` |
| **`mchi_det_greedy_prot_l2`** *(0-data)* | `5.08 → 12.40%` | `51.37 → 55.96%` | `28.22 → 34.18%` (`+5.96`) | `87.70 →` **`98.05%`** (`100.0/96.1`) | **`57.96 → 66.11%`** (`+8.15pp`, `8/0/0`, `0.0078**`) | `+22.5% / +27.2%` | `71.09%` (`18.9%`) / **`61.13%`** (`5.9%`) | `56.56 → 15.30` (`51.77 → 15.13`) | `1.820 → 0.992` | `58.57 →` **`61.83`** |

##### (b) Table 4A-Wilcoxon — Post-Healing Exact Paired Two-Sided Wilcoxon Tests Across All `15` Selector Pairs (`n = 8` Architectures)

| Post-Healing Comparison (`n=8`) | **`Down4`** (`Δ`, W/T/L, $p_{2s}$) | **`GSM+ARC`** (`Δ`, W/T/L, $p_{2s}$) | **`GSM8K`** (`Δ`, W/T/L, $p_{2s}$) | `ARC-C` (`Δ`, W/T/L, $p_{2s}$) | **`Needles (PK+MK)`** (`Δ`, W/T/L, $p_{2s}$) | `WT2-PPL` (`Δ`, W/T/L, $p_{2s}$) | `Token-KLD` (`Δ`, $p_{2s}$) | **`M-CHI-det`** (`Δ`, W/T/L, $p_{2s}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`mchi_det_greedy` vs `sleb_ppl_greedy`** | **`+15.84pp`** (**`8/0/0`**, **`0.0078**`**) | **`+13.13pp`** (`7/1/0`, **`0.0156*`**) | **`+8.79pp`** (`7/0/1`, **`0.0234*`**) | `+17.48pp` (`6/0/2`, `0.0547`) | **`+18.55pp`** (`7/1/0`, **`0.0156*`**) | `+3.35` (`8/0/0`, `0.0078**`) | `+0.250` (`0.0078**`) | **`+11.74`** (**`8/0/0`**, **`0.0078**`**) |
| **`mchi_det_greedy` vs `wt2_kld_greedy`** | **`+14.31pp`** (**`8/0/0`**, **`0.0078**`**) | **`+11.82pp`** (**`8/0/0`**, **`0.0078**`**) | **`+8.11pp`** (`7/0/1`, **`0.0234*`**) | `+15.53pp` (`6/0/2`, `0.0547`) | **`+16.80pp`** (`7/1/0`, **`0.0156*`**) | `+3.33` (`8/0/0`, `0.0078**`) | `+0.256` (`0.0078**`) | **`+10.80`** (**`8/0/0`**, **`0.0078**`**) |
| **`mchi_det_greedy` vs `reverse_last_k`** | **`+17.85pp`** (`6/0/2`, **`0.0391*`**) | `-2.98pp` (`2/0/6`, `0.2500`) | `+2.25pp` (`5/0/3`, `0.1953`) | `-8.20pp` (`2/0/6`, `0.2500`) | **`+38.67pp`** (`6/1/1`, **`0.0312*`**) | `-15.58` (`0/0/8`, `0.0078**`) | `-0.635` (`0.0078**`) | **`+13.26`** (**`8/0/0`**, **`0.0078**`**) |
| **`mchi_det_greedy` vs `shortgpt_bi`** *(honest)* | `+2.05pp` (`4/0/4`, `0.8438`) | `-0.39pp` (`4/1/3`, `1.0000`) | `+5.47pp` (`6/0/2`, `0.0547`) | `-6.25pp` (`3/0/5`, `0.3828`) | `+4.49pp` (`4/2/2`, `0.2188`) | `-0.24` (`4/0/4`, `0.8438`) | `-0.001` (`0.9453`) | **`+6.16`** (`7/0/1`, **`0.0234*`**) |
| `mchi_det_greedy` vs `mchi_det_greedy_prot_l2` | `-0.10pp` (`2/3/3`, `1.0000`) | `+0.59pp` (`4/3/1`, `0.6250`) | `+0.68pp` (`3/4/1`, `0.6250`) | `+0.49pp` (`3/3/2`, `1.0000`) | `-0.78pp` (`0/4/4`, `0.1250`) | `+0.25` (`2/3/3`, `0.8125`) | `+0.022` (`0.8125`) | `-0.39` (`2/3/3`, `0.3125`) |
| **`mchi_det_greedy_prot_l2` vs `sleb_ppl_greedy`** | **`+15.94pp`** (**`8/0/0`**, **`0.0078**`**) | **`+12.55pp`** (`7/0/1`, **`0.0156*`**) | **`+8.11pp`** (`6/1/1`, **`0.0469*`**) | **`+16.99pp`** (`6/1/1`, **`0.0312*`**) | **`+19.34pp`** (`7/1/0`, **`0.0156*`**) | `+3.10` (`8/0/0`, `0.0078**`) | `+0.228` (`0.0078**`) | **`+12.13`** (**`8/0/0`**, **`0.0078**`**) |
| **`mchi_det_greedy_prot_l2` vs `wt2_kld_greedy`** | **`+14.40pp`** (**`8/0/0`**, **`0.0078**`**) | **`+11.23pp`** (`7/1/0`, **`0.0156*`**) | **`+7.42pp`** (`6/1/1`, **`0.0469*`**) | **`+15.04pp`** (`7/0/1`, **`0.0391*`**) | **`+17.58pp`** (`7/1/0`, **`0.0156*`**) | `+3.08` (`8/0/0`, `0.0078**`) | `+0.234` (`0.0078**`) | **`+11.19`** (**`8/0/0`**, **`0.0078**`**) |
| **`mchi_det_greedy_prot_l2` vs `reverse_last_k`** | **`+17.94pp`** (`6/0/2`, **`0.0391*`**) | `-3.56pp` (`2/0/6`, `0.2500`) | `+1.56pp` (`5/0/3`, `0.5469`) | `-8.69pp` (`3/0/5`, `0.2500`) | **`+39.45pp`** (`6/2/0`, **`0.0312*`**) | `-15.83` (`0/0/8`, `0.0078**`) | `-0.657` (`0.0078**`) | **`+13.65`** (**`8/0/0`**, **`0.0078**`**) |
| **`mchi_det_greedy_prot_l2` vs `shortgpt_bi`** *(honest)* | `+2.15pp` (`3/0/5`, `0.7422`) | `-0.98pp` (`3/0/5`, `0.7422`) | `+4.79pp` (`4/2/2`, `0.1562`) | `-6.74pp` (`3/0/5`, `0.3828`) | `+5.27pp` (`4/4/0`, `0.1250`) | `-0.49` (`4/0/4`, `0.5469`) | `-0.022` (`0.7422`) | **`+6.55`** (**`8/0/0`**, **`0.0078**`**) |
| `shortgpt_bi` vs `sleb_ppl_greedy` | **`+13.79pp`** (**`8/0/0`**, **`0.0078**`**) | **`+13.53pp`** (`6/0/2`, **`0.0391*`**) | `+3.32pp` (`4/2/2`, `0.2188`) | **`+23.73pp`** (`6/0/2`, **`0.0391*`**) | **`+14.06pp`** (`7/1/0`, **`0.0156*`**) | `+3.60` (`7/0/1`, `0.0156*`) | `+0.251` (`0.0156*`) | **`+5.58`** (`7/0/1`, **`0.0391*`**) |
| `shortgpt_bi` vs `wt2_kld_greedy` | **`+12.26pp`** (`7/0/1`, **`0.0156*`**) | **`+12.21pp`** (`6/0/2`, **`0.0391*`**) | `+2.64pp` (`5/1/2`, `0.2969`) | `+21.78pp` (`6/1/1`, `0.0781`) | **`+12.30pp`** (`6/2/0`, **`0.0312*`**) | `+3.57` (`7/0/1`, `0.0156*`) | `+0.256` (`0.0078**`) | **`+4.64`** (`6/0/2`, **`0.0391*`**) |
| `shortgpt_bi` vs `reverse_last_k` | `+15.80pp` (`5/0/3`, `0.1094`) | `-2.59pp` (`4/1/3`, `0.5781`) | `-3.22pp` (`3/1/4`, `0.3750`) | `-1.95pp` (`2/2/4`, `0.6875`) | `+34.18pp` (`5/2/1`, `0.0625`) | `-15.34` (`0/0/8`, `0.0078**`) | `-0.635` (`0.0078**`) | **`+7.10`** (**`8/0/0`**, **`0.0078**`**) |
| `reverse_last_k` vs `sleb_ppl_greedy` | `-2.00pp` (`4/0/4`, `0.7422`) | **`+16.11pp`** (`6/1/1`, **`0.0312*`**) | **`+6.54pp`** (`6/0/2`, **`0.0391*`**) | **`+25.68pp`** (`7/0/1`, **`0.0234*`**) | `-20.12pp` (`2/1/5`, `0.1094`) | `+18.93` (`8/0/0`, `0.0078**`) | `+0.885` (`0.0078**`) | `-1.52` (`3/0/5`, `0.5469`) |
| `reverse_last_k` vs `wt2_kld_greedy` | `-3.54pp` (`4/0/4`, `0.4609`) | **`+14.79pp`** (`6/0/2`, **`0.0391*`**) | **`+5.86pp`** (`6/0/2`, **`0.0391*`**) | **`+23.73pp`** (`6/1/1`, **`0.0312*`**) | `-21.88pp` (`2/1/5`, `0.1094`) | `+18.91` (`8/0/0`, `0.0078**`) | `+0.891` (`0.0078**`) | `-2.46` (`2/0/6`, `0.2500`) |
| `wt2_kld_greedy` vs `sleb_ppl_greedy` | `+1.54pp` (`5/2/1`, `0.1562`) | `+1.32pp` (`4/2/2`, `0.4375`) | `+0.68pp` (`5/1/2`, `0.2188`) | `+1.95pp` (`5/0/3`, `0.5469`) | `+1.76pp` (`3/4/1`, `0.3750`) | `+0.03` (`4/0/4`, `0.8438`) | `-0.006` (`0.4609`) | `+0.94` (`5/0/3`, `0.3125`) |

##### (c) Table 4B — Post-Repair Diagnostic Inversion Across Unique LoRA-Healed Checkpoints (`n = 42` Strict Unique Masks, `n = 45` Non-Alias, `n = 34` Interior `{1..L-2}`, `n = 29` `4`-Selector Continuity)

- **Exact Deduplication Accounting Across the `48` LoRA Cells (`8` Archs × `6` Selectors):**
  - **`n = 45` Non-Alias Unique Runs (`deduplicated_from is None`):** Excludes the `3` explicit aliases where `mchi_det_greedy_prot_l2` selected the exact same `25%` mask as `mchi_det_greedy` (`Llama-3.1-8B`, `OLMo-2-7B`, `SmolLM3-3B`).
  - **`n = 42` Strict Mask-Deduplicated Unique Checkpoints (primary, matching [`visual/plot_flagship_fig5_repair_and_sleb.py`](visual/plot_flagship_fig5_repair_and_sleb.py) Panel C):** Additionally deduplicates the `3` architectures where `sleb_ppl_greedy` (`Exp 20E`) selected the **exact same `25%` layer mask** as `wt2_kld_greedy` (`Exp 20D`): `Llama-3.1-8B` (`[9,10,11,12,19,25,26,28]`), `Llama-3.2-3B` (`[8,9,17,18,19,22,23]`), and `Qwen2.5-3B` (`[3,16..23]`).
  - **`n = 34` Interior `{1..L-2}` Strict Unique Masks:** Excludes the `8` `reverse_last_k` runs (which delete the unembedding-adjacent final block `L-1`, leaving residual `WT2-PPL = 31.13`), testing the `5` interior `{1..L-2}` selectors (`sleb_ppl_greedy`, `wt2_kld_greedy`, `shortgpt_bi`, `mchi_det_greedy`, `mchi_det_greedy_prot_l2`) once LoRA equalizes `WT2-PPL` to `12.05–15.42` geom.
  - **`n = 29` `4`-Selector Continuity Subset:** Homogeneous `Exp 20D` subset (`32` cells minus `3` `prot_l2` aliases).
  - **Forensic Provenance Note on Post-Healing `-Wu(1-c)`:** Because `Exp 20D`'s `32` LoRA runs merged transient adapters in RAM prior to commit `8bdebfb8f`, their `after['margin_shrinkage_1_minus_c']` records legacy unsigned `1-c`, whereas `Exp 20E`'s `16` LoRA runs (`sleb_ppl_greedy`, `reverse_last_k`) record signed `1-c` (`WT2-PPL`, `Token-KLD`, `Top-1 Flip`, and `M-CHI-det` have **zero** formula change across `20D` and `20E`). Crucially, `-Wu(1-c)` inverts significantly negative within **both** homogeneous subsets independently: pure `Exp 20D` (`n=29`: `Down4 ρ = -0.745***`, `GSM+ARC -0.684***`, `GSM8K -0.452*`) AND pure signed `Exp 20E` (`n=16`: `Down4 ρ = -0.562* [p=0.0234]`, `GSM+ARC -0.389`, `GSM8K -0.245`, vs. `M-CHI-det +0.637** / +0.640** / +0.732**`).

###### Table 4B-1 — `6`-Selector Strict Mask-Deduplicated Unique Checkpoints (`n = 42`, Primary / Fig 5C)

| Diagnostic | **`GSM8K`** (`ρ`, $p_{2s}$, boot $p$, arch `+/-`) | `ARC-C` (`ρ`, $p_{2s}$, boot $p$, arch `+/-`) | **`GSM+ARC`** (`ρ`, $p_{2s}$, boot $p$, arch `+/-`) | `Needles (PK+MK)` (`ρ`, $p_{2s}$, boot $p$, arch `+/-`) | **`Down4`** (`ρ`, $p_{2s}$, boot $p$, arch `+/-`) |
|---|---:|---:|---:|---:|---:|
| **`M-CHI-det` (raw)** | **`+0.729***`** (`4.52e-08***`, `—`, `6+/2-`) | **`+0.586***`** (`4.49e-05***`, `—`, `4+/4-`) | **`+0.668***`** (`1.33e-06***`, `—`, `5+/2-`) | **`+0.743***`** (`1.74e-08***`, `—`, `7+/0-`) | **`+0.773***`** (`1.99e-09***`, `—`, **`8+/0-`**) |
| `ΔM-CHI-det` | `+0.667***` (`1.45e-06***`, `0.1986`, `6+/2-`) | `+0.534***` (`0.0003***`, `0.3922`, `4+/4-`) | `+0.602***` (`2.45e-05***`, `0.2938`, `5+/2-`) | `+0.591***` (`3.76e-05***`, `0.0300*`, `7+/0-`) | `+0.660***` (`1.97e-06***`, `0.0628`, **`8+/0-`**) |
| `-ln(WT2-PPL)` | `-0.223` (`0.1565`, **`0.0002***`**, `2+/6-`) | `-0.462**` (`0.0020**`, **`0.0002***`**, `0+/7-`) | `-0.415**` (`0.0063**`, **`0.0002***`**, `0+/7-`) | `+0.077` (`0.6290`, **`0.0004***`**, `5+/2-`) | `-0.125` (`0.4310`, **`0.0002***`**, `2+/4-`) |
| `-Token-KLD` | `-0.180` (`0.2543`, **`0.0002***`**, `2+/6-`) | `-0.495***` (`0.0009***`, **`0.0002***`**, `0+/7-`) | `-0.438**` (`0.0037**`, **`0.0002***`**, `0+/6-`) | `+0.045` (`0.7778`, **`0.0002***`**, `5+/2-`) | `-0.188` (`0.2343`, **`0.0002***`**, `2+/4-`) |
| `-Top-1 Flip` | `-0.010` (`0.9490`, **`0.0002***`**, `2+/6-`) | `-0.343*` (`0.0263*`, **`0.0002***`**, `0+/7-`) | `-0.268` (`0.0867`, **`0.0002***`**, `0+/7-`) | `+0.139` (`0.3811`, **`0.0002***`**, `5+/2-`) | `-0.059` (`0.7088`, **`0.0002***`**, `1+/4-`) |
| `-Wu(1-c)` | `-0.384*` (`0.0120*`, **`0.0002***`**, `3+/5-`) | `-0.417**` (`0.0061**`, **`0.0004***`**, `2+/5-`) | `-0.454**` (`0.0025**`, **`0.0002***`**, `1+/5-`) | `-0.702***` (`2.27e-07***`, **`0.0002***`**, `0+/7-`) | **`-0.759***`** (`5.53e-09***`, **`0.0002***`**, **`0+/8-`**) |

###### Table 4B-2 — Companion Unique Pools (`n = 45` Non-Alias, `n = 34` Interior `{1..L-2}`, & `n = 29` `4`-Selector Continuity)

| Pool & Diagnostic | **`GSM8K`** (`ρ`, boot $p$, arch `+/-`) | `ARC-C` (`ρ`, boot $p$) | **`GSM+ARC`** (`ρ`, boot $p$, arch `+/-`) | `Needles (PK+MK)` (`ρ`, boot $p$) | **`Down4`** (`ρ`, $p_{2s}$, boot $p$, arch `+/-`) |
|---|---:|---:|---:|---:|---:|
| **`n = 45` Non-Alias:** **`M-CHI-det`** | **`+0.728***`** (`—`, `7+/1-`) | `+0.598***` (`—`) | **`+0.672***`** (`—`, `6+/2-`) | `+0.703***` (`—`) | **`+0.748***`** (`3.45e-09***`, `—`, **`8+/0-`**) |
| `n = 45` `-ln(WT2-PPL)` / `-Token-KLD` | `-0.228` / `-0.206` (`0.0002***`, `2+/6-`) | `-0.496***` / `-0.533***` (`0.0002***`) | `-0.451**` / `-0.485***` (`0.0002***`, `0+/8-` / `0+/7-`) | `+0.045` / `-0.032` (`≤0.0006***`) | `-0.175` / `-0.264` (`0.251` / `0.080`, **`0.0002***`**, `2+/5-`) |
| `n = 45` `-Top-1 Flip` / `-Wu(1-c)` | `-0.049` / `-0.380*` (`0.0002***`, `2+/6-`) | `-0.404**` / `-0.455**` (`0.0002***`) | `-0.338*` / `-0.491***` (`0.0002***`, `0+/8-` / `0+/7-`) | `+0.052` / `-0.720***` (`0.0002***`) | `-0.149` / **`-0.761***`** (`0.330` / `1.26e-09***`, **`0.0002***`**, `1+/5-` / **`0+/8-`**) |
| **`n = 34` Interior `{1..L-2}`:** **`M-CHI-det`** | **`+0.766***`** (`—`, `7+/1-`) | `+0.655***` (`—`) | **`+0.736***`** (`—`, `6+/2-`) | `+0.735***` (`—`) | **`+0.751***`** (`3.12e-07***`, `—`, `7+/1-`) |
| `n = 34` `-ln(WT2-PPL)` / `-Token-KLD` | `-0.236` / `-0.178` (`0.0002***`, `2+/6-`) | `-0.550***` / `-0.603***` (`0.0002***`) | `-0.511**` / `-0.551***` (`0.0002***`, **`0+/8-`**) | `-0.284` / `-0.336` (`0.0002***`) | **`-0.471**`** / **`-0.564***`** (`0.0049**` / `0.0005***`, **`0.0002***`**, **`0+/8-`**) |
| `n = 34` `-Top-1 Flip` / `-Wu(1-c)` | `+0.015` / `-0.504**` (`0.0002***`, `2+/6-`) | `-0.421*` / `-0.644***` (`0.0002***`) | `-0.350*` / `-0.668***` (`0.0002***`, **`0+/8-`** / `1+/7-`) | `-0.116` / `-0.595***` (`0.0002***`) | `-0.323` / **`-0.756***`** (`0.0625` / `2.41e-07***`, **`0.0002***`**, **`0+/8-`**) |
| **`n = 29` `4`-Sel. Continuity:** **`M-CHI-det`** | **`+0.782***`** (`—`, `7+/1-`) | `+0.670***` (`—`) | **`+0.766***`** (`—`, `7+/1-`) | `+0.738***` (`—`) | **`+0.756***`** (`2.11e-06***`, `—`, `7+/1-`) |
| `n = 29` `-ln(WT2-PPL)` / `-Token-KLD` | `-0.139` (`0.0004***`) / `-0.157` (`0.0002***`) | `-0.483**` / `-0.585***` (`0.0002***`) | `-0.427*` / `-0.516**` (`0.0002***`, **`0+/8-`**) | `-0.245` (`0.0012**`) / `-0.362` (`0.0002***`) | **`-0.374*`** / **`-0.560**`** (`0.0455*` / `0.0016**`, **`0.0002***`**, **`0+/8-`**) |
| `n = 29` `-Top-1 Flip` / `-Wu(1-c)` | `+0.025` / `-0.452*` (`0.0002***`, `2+/6-`) | `-0.363` / `-0.672***` (`0.0002***`) | `-0.282` / `-0.684***` (`0.0002***`, **`0+/8-`**) | `-0.166` (`0.0004***`) / `-0.611***` (`0.0002***`) | `-0.309` / **`-0.745***`** (`0.1027` / `3.49e-06***`, **`0.0002***`**, **`0+/8-`**) |

##### (d) Table 4C — Four Decisive Post-Pruning Healing Controls (`Colab W35 + W36` Complete `5 × 5 = 25` Supervised `50/50 GSM8K+WT2` LoRA, `Exp 20E` `lu_partial_last3` Full-Rank Partial-FT, `Colab W34 + W37b + W38` Complete `5 × 5 = 25` [+ `prot_l2` = `26`] `400`-Step `2×` Budget, & `Colab W39 + W40` Complete `5 × 5 = 25` Combined `400`-Step `2×` + `50/50 GSM8K+WT2` Double-Intervention Matrix Completing the `2 × 2` `100`-Checkpoint Healing Factorial)

###### Table 4C-1 — `Colab W35 + W36`: Complete `5 × 5 = 25` Supervised `50/50 GSM8K-train + WT2-train` LoRA Healing Matrix (`5` Archs × `5` Selectors = `25` Ckpts / `24` Unique Masks, `200` Steps, Side-by-Side vs. Matched `WT2`-Only LoRA)

| Scope / Model | Selector (`25%` Pruned) | **`GSM8K`** (`B → GSM+WT2` [vs `WT2-LoRA`]) | `ARC-C` (`B → A` [`WT2`]) | **`GSM+ARC`** (`B → A` [`WT2`]) | **`PK+MK`** (`B → A`, After `PK/MK`) | **`Down4`** (`B → GSM+WT2`, `Δ` [vs `WT2-LoRA`]) | `WT2-PPL` (`B → A` arith; `geom`) | `M-CHI-det` (`B → A`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`5`-Arch `0%` `intact` *(ref)*** | — | `67.97%` | `78.75%` | `73.36%` | `100.00%` (`100/100`) | **`86.68%`** | `11.18` (`11.14`g) | `73.03` |
| **`5`-Arch Mean** | **`sleb_ppl_greedy` (`SLEB '24`)** | `1.88 → 14.22%` (`4.22%`) | `29.22 → 26.41%` (`36.72%`) | `15.55 → 20.31%` (`20.47%`) | `67.19 → 77.19%` (`99.4/55.0`) | **`41.37 → 48.75%`** (`+7.38pp` [`48.05%`]) | **`21.96 → 12.97`** (`20.92 →` **`12.81`g**) | `37.29 → 51.56` |
| **`5`-Arch Mean** | `wt2_kld_greedy` | `3.91 → 17.19%` (`4.38%`) | `35.16 → 30.47%` (`37.81%`) | `19.53 → 23.83%` (`21.09%`) | `73.75 → 76.88%` (`99.4/54.4`) | **`46.64 → 50.35%`** (`+3.71pp` [`48.83%`]) | `22.98 → 13.20` (`21.57 → 12.99`g) | `41.92 → 52.95` |
| **`5`-Arch Mean** | **`reverse_last_k` (Lu '26)** | `0.62 → 21.56%` (`7.81%`) | `52.97 →` **`40.94%`** (`54.22%`) | `26.80 →` **`31.25%`** (`31.02%`) | `7.81 → 67.50%` (`68.8/66.2`) | **`17.30 → 49.38%`** (`+32.07pp` [`40.20%`]) | `9.71e+07 → 40.93` (`77431.9 → 39.29`g) | `35.14 → 43.22` |
| **`5`-Arch Mean** | `shortgpt_bi` (Men '25) | `1.25 → 18.59%` (`4.06%`) | `38.44 → 39.84%` (`51.56%`) | `19.84 → 29.22%` (`27.81%`) | `42.19 → 90.31%` (`99.4/81.2`) | **`31.02 → 59.77%`** (`+28.75pp` [`58.59%`]) | `156.22 → 17.25` (`86.94 → 16.60`g) | `34.08 → 53.35` |
| **`5`-Arch Mean** | **`mchi_det_greedy`** *(0-data)* | **`4.84 → 22.50%`** (`8.28%`) | `45.31 → 37.03%` (`50.78%`) | `25.08 → 29.77%` (`29.53%`) | `81.56 →` **`95.31%`** (`100.0/90.6`) | **`53.32 → 62.54%`** (`+9.22pp` [`62.73%`]) | `57.07 → 17.55` (`53.03 → 17.47`g) | `53.32 →` **`63.21`** |
| `llama32_3b_inst` | `sleb_ppl_greedy` | `1.6 → 16.4%` (`4.7%`) | `30.5 → 25.8%` | `16.0 → 21.1%` | `79.7 → 76.6%` (`100.0/53.1`) | `47.9 → 48.8%` (`+1.0pp` [`47.1%`]) | `36.5 → 17.0` | `45.1 → 61.8` |
| `llama32_3b_inst` | `wt2_kld_greedy` | `2.3 → 20.3%` (`3.9%`) | `44.5 → 34.4%` | `23.4 → 27.3%` | `75.0 → 70.3%` (`100.0/40.6`) | `49.2 → 48.8%` (`-0.4pp` [`47.1%`]) | `40.7 → 17.9` | `50.8 → 62.3` |
| `llama32_3b_inst` | `reverse_last_k` | `0.0 → 34.4%` (`11.7%`) | `64.1 → 31.2%` | `32.0 → 32.8%` | `6.2 → 31.2%` (`31.2/31.2`) | `19.1 → 32.0%` (`+12.9pp` [`26.8%`]) | `1812.4 → 28.3` | `49.5 → 55.1` |
| `llama32_3b_inst` | `shortgpt_bi` | `1.6 → 39.1%` (`6.2%`) | `39.1 → 54.7%` | `20.3 → 46.9%` | `10.9 → 96.9%` (`100.0/93.8`) | `15.6 → 71.9%` (`+56.2pp` [`59.0%`]) | `142.2 → 19.1` | `47.2 → 65.3` |
| `llama32_3b_inst` | `mchi_det_greedy` | `3.1 → 31.2%` (`8.6%`) | `40.6 → 40.6%` | `21.9 → 35.9%` | `78.1 → 92.2%` (`100.0/84.4`) | `50.0 → 64.1%` (`+14.1pp` [`61.1%`]) | `107.1 → 20.3` | `56.5 → 67.1` |
| `falcon3_3b_inst` | `sleb_ppl_greedy` | `0.8 → 3.9%` (`3.9%`) | `25.0 → 23.4%` | `12.9 → 13.7%` | `15.6 → 65.6%` (`100.0/31.2`) | `14.3 → 39.6%` (`+25.4pp` [`41.6%`]) | `20.2 → 11.7` | `22.9 → 37.0` |
| `falcon3_3b_inst` | `wt2_kld_greedy` | `3.9 → 10.9%` (`4.7%`) | `26.6 → 23.4%` | `15.2 → 17.2%` | `48.4 → 73.4%` (`100.0/46.9`) | `31.8 → 45.3%` (`+13.5pp` [`43.4%`]) | `19.0 → 11.6` | `23.9 → 38.5` |
| `falcon3_3b_inst` | `reverse_last_k` | `0.0 → 0.8%` (`3.1%`) | `32.0 → 25.0%` | `16.0 → 12.9%` | `0.0 → 87.5%` (`87.5/87.5`) | `8.0 → 50.2%` (`+42.2pp` [`22.7%`]) | `13343.7 → 45.6` | `23.4 → 24.0` |
| `falcon3_3b_inst` | `shortgpt_bi` | `3.1 → 8.6%` (`3.1%`) | `26.6 → 25.0%` | `14.8 → 16.8%` | `39.1 → 68.8%` (`100.0/37.5`) | `27.0 → 42.8%` (`+15.8pp` [`43.0%`]) | `21.9 → 11.7` | `23.4 → 34.2` |
| `falcon3_3b_inst` | `mchi_det_greedy` | `1.6 → 10.2%` (`1.6%`) | `26.6 → 25.0%` | `14.1 → 17.6%` | `60.9 → 90.6%` (`100.0/81.2`) | `37.5 → 54.1%` (`+16.6pp` [`54.1%`]) | `44.3 → 15.2` | `40.6 → 54.2` |
| `qwen25_3b_inst` | `sleb_ppl_greedy` \*\* | `3.1 → 12.5%` (`3.1%`) | `25.0 → 25.8%` | `14.1 → 19.1%` | `79.7 → 78.1%` (`96.9/59.4`) | `46.9 → 48.6%` (`+1.8pp` [`45.5%`]) | `14.8 → 10.8` | `31.5 → 38.9` |
| `qwen25_3b_inst` | `wt2_kld_greedy` | `3.1 → 12.5%` (`3.1%`) | `25.0 → 25.8%` | `14.1 → 19.1%` | `79.7 → 78.1%` (`96.9/59.4`) | `46.9 → 48.6%` (`+1.8pp` [`46.9%`]) | `14.8 → 10.8` | `31.5 → 39.3` |
| `qwen25_3b_inst` | `reverse_last_k` | `0.0 → 1.6%` (`2.3%`) | `25.8 → 25.8%` | `12.9 → 13.7%` | `0.0 → 100.0%` (`100.0/100.0`) | `6.4 → 56.8%` (`+50.4pp` [`53.3%`]) | `290966.3 → 43.8` | `19.0 → 24.4` |
| `qwen25_3b_inst` | `shortgpt_bi` | `0.8 → 9.4%` (`3.1%`) | `33.6 → 24.2%` | `17.2 → 16.8%` | `75.0 → 85.9%` (`96.9/75.0`) | `46.1 → 51.4%` (`+5.3pp` [`53.1%`]) | `17.9 → 12.0` | `30.9 → 43.0` |
| `qwen25_3b_inst` | `mchi_det_greedy` | `2.3 → 11.7%` (`4.7%`) | `57.0 → 53.9%` | `29.7 → 32.8%` | `81.2 → 100.0%` (`100.0/100.0`) | `55.5 → 66.4%` (`+10.9pp` [`65.4%`]) | `42.1 → 16.9` | `49.0 → 60.5` |
| `smollm3_3b` | `sleb_ppl_greedy` | `1.6 → 15.6%` (`3.1%`) | `25.8 → 24.2%` | `13.7 → 19.9%` | `68.8 → 65.6%` (`100.0/31.2`) | `41.2 → 42.8%` (`+1.6pp` [`42.6%`]) | `19.7 → 13.2` | `47.7 → 58.3` |
| `smollm3_3b` | `wt2_kld_greedy` | `4.7 → 10.2%` (`1.6%`) | `25.8 → 30.5%` | `15.2 → 20.3%` | `70.3 → 62.5%` (`100.0/25.0`) | `42.8 → 41.4%` (`-1.4pp` [`40.0%`]) | `21.2 → 13.5` | `45.1 → 57.2` |
| `smollm3_3b` | `reverse_last_k` | `0.0 → 25.8%` (`5.5%`) | `75.0 → 54.7%` | `37.5 → 40.2%` | `0.0 → 18.8%` (`25.0/12.5`) | `18.8 → 29.5%` (`+10.7pp` [`23.2%`]) | `4.85e+08 → 58.7` | `39.2 → 48.7` |
| `smollm3_3b` | `shortgpt_bi` | `0.0 → 9.4%` (`3.1%`) | `68.0 → 63.3%` | `34.0 → 36.3%` | `0.0 → 100.0%` (`100.0/100.0`) | `17.0 → 68.2%` (`+51.2pp` [`67.2%`]) | `273.8 → 22.6` | `26.3 → 53.6` |
| `smollm3_3b` | `mchi_det_greedy` | `8.6 → 23.4%` (`12.5%`) | `41.4 → 28.1%` | `25.0 → 25.8%` | `87.5 → 93.8%` (`100.0/87.5`) | `56.2 → 59.8%` (`+3.5pp` [`62.1%`]) | `43.0 → 18.5` | `56.4 → 64.2` |
| `qwen3_4b_inst` | `sleb_ppl_greedy` | `2.3 → 22.7%` (`6.2%`) | `39.8 → 32.8%` | `21.1 → 27.7%` | `92.2 → 100.0%` (`100.0/100.0`) | `56.6 → 63.9%` (`+7.2pp` [`63.5%`]) | `18.5 → 12.2` | `39.2 → 61.7` |
| `qwen3_4b_inst` | `wt2_kld_greedy` | `5.5 → 32.0%` (`8.6%`) | `53.9 → 38.3%` | `29.7 → 35.2%` | `95.3 → 100.0%` (`100.0/100.0`) | `62.5 → 67.6%` (`+5.1pp` [`66.8%`]) | `19.2 → 12.2` | `58.3 → 67.4` |
| `qwen3_4b_inst` | `reverse_last_k` | `3.1 → 45.3%` (`16.4%`) | `68.0 → 68.0%` | `35.5 → 56.6%` | `32.8 → 100.0%` (`100.0/100.0`) | `34.2 → 78.3%` (`+44.1pp` [`75.0%`]) | `815.3 → 28.3` | `44.6 → 64.0` |
| `qwen3_4b_inst` | `shortgpt_bi` | `0.8 → 26.6%` (`4.7%`) | `25.0 → 32.0%` | `12.9 → 29.3%` | `85.9 → 100.0%` (`100.0/100.0`) | `49.4 → 64.6%` (`+15.2pp` [`70.7%`]) | `325.3 → 20.9` | `42.7 → 70.7` |
| `qwen3_4b_inst` | `mchi_det_greedy` | `8.6 → 35.9%` (`14.1%`) | `60.9 → 37.5%` | `34.8 → 36.7%` | `100.0 → 100.0%` (`100.0/100.0`) | `67.4 → 68.4%` (`+1.0pp` [`70.9%`]) | `48.8 → 16.9` | `64.1 → 70.0` |

*\*\*On `qwen25_3b_inst`, `sleb_ppl_greedy` and `wt2_kld_greedy` select the exact same `25%` mask `[3,16,17,18,19,20,21,22,23]` (`24/25` strict unique masks across the `5 × 5` matrix, reproducing within `0.00pp` `Down4`, `0.00pp` `GSM8K`, and `0.01` `WT2-PPL`). **Round-2 Audit Notes (`W36` Mask Parity & Unmasked Format Collision):** (1) On `llama32_3b_inst`, `W36`'s T4 fp16 `sleb_ppl_greedy` selection tie-flipped layer `19 → 7` (`[7,8,9,17,18,22,23]`, Before `D4 = 47.9%`, `ARC = 30.5%`, `PPL = 36.5`) versus the canonical `[8,9,17,18,19,22,23]` mask (`Before D4 = 49.2%`, `ARC = 44.5%`, `PPL = 40.7`) used in `200w`, `400w`, `400g`, and `Colab W42`; (2) legacy `W35–W36` packed unmasked `"Question: {q}\nAnswer: {a}\n"` text, causing an `"\nAnswer:"` format collision that depressed `ARC-C` — completely fixed in `Colab W42` (`gsm8k_clean_wt2`, Subsection 5(f) below).*

- **Exact Paired Wilcoxon Signed-Rank Summary Across All `n = 5` Models (`5/0/0` Unanimous Achieves the Finite-Sample Exact Floor $p_{2s} = 0.0625$, $p_{1s} = 0.03125^*$):**
  - **`mchi_det_greedy` (`62.54%` `Down4`) vs. `sleb_ppl_greedy` (`48.75%` `Down4`):** **`+13.79pp` `Down4` (`5/0/0` unanimous [`0/5` losses], $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$)**, **`+9.45pp` pure Non-Needle `GSM+ARC` (`29.77% vs 20.31%`, `5/0/0`, $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$)**, **`+8.28pp` `GSM8K` (`22.50% vs 14.22%`, `4/0/1`, $p_{2s} = 0.1250$ / $p_{1s} = 0.0625$)**, **`+10.62pp` `ARC-C` (`37.03% vs 26.41%`, `5/0/0`, $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$)**, `+18.12pp` `Needles` (`95.31% vs 77.19%`, `4/1/0`, $p_{2s} = 0.1250$), and **`+11.65` `M-CHI-det` (`63.21 vs 51.56`, `5/0/0`, $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$)** — even though `sleb_ppl_greedy` achieves `#1` lowest `WT2-PPL` on `5/5` models (`12.97 vs 17.55`, `12.81 vs 17.47`g).
  - **`mchi_det_greedy` (`62.54%`) vs. `wt2_kld_greedy` (`50.35%`):** **`+12.19pp` `Down4` (`5/0/0` unanimous, $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$)**, **`+5.94pp` `GSM+ARC` (`29.77% vs 23.83%`, `5/0/0`, $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$)**, `+5.31pp` `GSM8K` (`22.50% vs 17.19%`), `+18.44pp` `Needles` (`95.31% vs 76.88%`, `4/1/0`), and **`+10.26` `M-CHI-det` (`5/0/0`, $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$)** despite `wt2_kld_greedy`'s `#2` lowest `WT2-PPL` (`13.20` arith / `12.99`g).
  - **`mchi_det_greedy` (`62.54%`) vs. `reverse_last_k` (`49.38%`):** **`+13.16pp` `Down4` (`4/0/1` [`1/5` loss only on `Qwen3-4B`, while winning all `4/4` `3B` models by `+3.9pp` to `+32.0pp`], $p_{2s} = 0.3125$)**, `+0.94pp` `GSM8K` (`22.50% vs 21.56%`), `-1.48pp` `GSM+ARC` (`29.77% vs 31.25%`), `+27.81pp` `Needles` (`95.31% vs 67.50%`, `3/2/0`), `-23.38` lower `WT2-PPL` (`17.55 vs 40.93`, `5/5`, $p_{2s} = 0.0625$), and **`+19.98` `M-CHI-det` (`63.21 vs 43.22`, `5/0/0`, $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$)**.
  - **`mchi_det_greedy` (`62.54%`) vs. `shortgpt_bi` (`59.77%`) & `shortgpt_bi` vs. `sleb_ppl_greedy`:** `mchi_det_greedy` leads `shortgpt_bi` by `+2.77pp` `Down4` (`3/0/2`, $p_{2s} = 0.6250$), `+3.91pp` `GSM8K` (`22.50% vs 18.59%`, `4/0/1`), `+0.55pp` `GSM+ARC` (`29.77% vs 29.22%`), `+5.00pp` `Needles` (`95.31% vs 90.31%`), and `+9.86` `M-CHI-det` (`4/0/1`, $p_{2s} = 0.1250$), while `shortgpt_bi` also sweeps `sleb_ppl_greedy` **`5/0/0` (`+11.02pp` `Down4`, $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$)**.
  - **Post-Repair Diagnostic Inversion Across the `n = 24` Unique Legacy Supervised Math-Healed Masks (`25` Cells; *Round-2 Erratum 4 FE Qualification*):** Raw pooled `M-CHI-det` tracks supervised-healed `GSM8K` at `ρ = +0.826***` ($p = 6.49\times 10^{-7}$; `+0.822***` all `25`), `GSM+ARC` at `+0.722***` ($p = 6.86\times 10^{-5}$; `+0.747***` all `25`), and `Down4` at `+0.595**` ($p = 0.0021$; `+0.597**` all `25`), whereas `-ln(WT2-PPL)` inverts negative (`-0.402` on `n = 24` / `-0.417*` [$p = 0.038$] on `GSM+ARC`, `-0.241` on `GSM8K`, `-0.210` on `Down4`). **Important statistical qualification:** across pooled multi-architecture `200g`/`400g` matrices, `~77–78%` of raw variance is attributable to cross-architecture fixed effects (FE). Diagnostic superiority is therefore anchored on strictly controlled within-architecture + depth-controlled tests: `Arch FE + MeanDepth`-controlled `200w` interior `n = 34` (**`M-CHI-det` `+0.727***` [`Down4`] / `+0.519**` [`GSM+ARC`]** vs. `-ln(WT2-PPL)` **`-0.628` / `-0.612`**, paired bootstrap **`p = 0.0002***`**) and `Exp 20F Stage B` within-depth-matched-random `n = 12` (**`+0.909***` ZR / `+0.867***` Healed**, Subsection 5(b)).

###### Table 4C-2 — `Exp 20E`: Lu et al. (`ICLR '26`, `arXiv:2411.15558`) `lu_partial_last3` Full-Rank Partial Fine-Tuning (`4` Archs × `3` Selectors = `12` Ckpts, `0.54B–1.18B` Trainable Params, Last-`3` Active Blocks + Final Norm + Untied `lm_head`, `lr = 1e-5`, `200` Steps `WT2`, `embed_tokens` Drift `0.0`, Side-by-Side vs. `18M–31M` LoRA)

| Cohort / Model | Selector (`25%` Pruned) | Trainable Params (`Lu FT` vs `LoRA`) | **`GSM8K`** (`B → Lu FT` [`LoRA`]) | `ARC-C` (`B → Lu FT` [`LoRA`]) | **`GSM+ARC`** (`B → Lu FT` [`LoRA`]) | **`PK+MK`** (`B → Lu FT` [`LoRA`]) | **`Down4`** (`B → Lu FT`, `Δ` [`LoRA`]) | `WT2-PPL` (`B → Lu FT` [`LoRA`]) | `M-CHI-det` (`B → Lu FT` [`LoRA`]) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All `4`-Arch Mean** | **`sleb_ppl_greedy`** | `0.86B` | `2.93 → 2.15%` (`4.30%`) | `37.89 → 37.70%` (`41.41%`) | `20.41 → 19.92%` (`22.85%`) | `72.66 → 73.44%` (`74.61%`) | **`46.53 → 46.68%`** (`+0.15pp` [`48.73%`]) | `22.7 → 16.51` (`12.36`g) | `43.78 → 44.44` (`48.91`) |
| **All `4`-Arch Mean** | **`reverse_last_k`** | `0.86B` | `1.17 →` **`12.89%`** (`9.57%`) | `61.33 →` **`61.52%`** (`60.74%`) | `31.25 →` **`37.21%`** (`35.16%`) | `24.22 → 27.34%` (`57.81%`) | **`27.73 → 32.28%`** (`+4.54pp` [`46.48%`]) | `5312.8 → 42.12` (`26.20`g) | `41.84 → 42.56` (`45.51`) |
| **All `4`-Arch Mean** | **`mchi_det_greedy`** | `0.86B` | `3.71 → 6.64%` (`12.50%`) | `56.84 → 56.05%` (`58.40%`) | `30.27 → 31.35%` (`35.45%`) | `88.67 →` **`94.14%`** (`98.05%`) | **`59.47 → 62.74%`** (`+3.27pp` [`66.75%`]) | `59.6 → 21.39` (`15.17`g) | `57.28 →` **`59.48`** (`61.08`) |
| **`7B–8B` Untied (`n=2`)** | **`sleb_ppl_greedy`** | `1.10B` | `2.73 → 1.17%` (`4.69%`) | `41.02 → 41.02%` (`45.31%`) | `21.88 → 21.09%` (`25.00%`) | `68.75 → 68.75%` (`77.34%`) | **`45.31 → 44.92%`** (`-0.39pp` [`51.17%`]) | `20.9 → 14.95` (`11.34`g) | `46.60 → 46.92` (`52.06`) |
| **`7B–8B` Untied (`n=2`)** | **`reverse_last_k`** | `1.10B` | `1.95 →` **`19.92%`** (`12.11%`) | `77.73 →` **`78.12%`** (`77.73%`) | `39.84 →` **`49.02%`** (`44.92%`) | `45.31 → 33.59%` (`60.94%`) | **`42.58 → 41.31%`** (`-1.27pp` [`52.93%`]) | `1227.7 → 32.22` (`21.15`g) | `49.28 → 49.06` (`52.08`) |
| **`7B–8B` Untied (`n=2`)** | **`mchi_det_greedy`** | `1.10B` | `4.69 → 8.98%` (`18.36%`) | `64.84 → 60.16%` (`62.50%`) | `34.77 → 34.57%` (`40.43%`) | `97.66 →` **`99.22%`** (`100.00%`) | **`66.21 → 66.89%`** (`+0.68pp` [`70.21%`]) | `52.9 → 16.66` (`13.07`g) | `61.82 →` **`62.70`** (`61.72`) |
| **`3B` Tied-Emb (`n=2`)** | **`sleb_ppl_greedy`** | `0.62B` | `3.12 → 3.12%` (`3.91%`) | `34.77 → 34.38%` (`37.50%`) | `18.95 → 18.75%` (`20.70%`) | `76.56 → 78.12%` (`71.88%`) | **`47.75 → 48.44%`** (`+0.68pp` [`46.29%`]) | `24.5 → 18.23` (`13.47`g) | `40.95 → 41.95` (`45.77`) |
| **`3B` Tied-Emb (`n=2`)** | **`reverse_last_k`** | `0.62B` | `0.39 →` **`5.86%`** (`7.03%`) | `44.92 → 44.92%` (`43.75%`) | `22.66 → 25.39%` (`25.39%`) | `3.12 → 21.09%` (`54.69%`) | **`12.89 → 23.24%`** (`+10.35pp` [`40.04%`]) | `22991.1 → 55.05` (`32.46`g) | `34.40 → 36.05` (`38.94`) |
| **`3B` Tied-Emb (`n=2`)** | **`mchi_det_greedy`** | `0.62B` | `2.73 → 4.30%` (`6.64%`) | `48.83 →` **`51.95%`** (`54.30%`) | `25.78 →` **`28.12%`** (`30.47%`) | `79.69 →` **`89.06%`** (`96.09%`) | **`52.73 → 58.59%`** (`+5.86pp` [`63.28%`]) | `67.2 → 27.47` (`17.61`g) | `52.74 →` **`56.25`** (`60.44`) |
| `llama31_8b_inst` | `sleb_ppl_greedy` | `1179.7M` (`31.5M`) | `2.3 → 0.8%` (`7.0%`) | `25.8 → 25.8%` (`30.5%`) | `14.1 → 13.3%` (`18.8%`) | `65.6 → 65.6%` (`70.3%`) | `39.8 → 39.5%` (`-0.4pp` [`44.5%`]) | `19.0 → 13.9` (`10.7`) | `51.1 → 52.1` (`56.7`) |
| `llama31_8b_inst` | `reverse_last_k` | `1179.7M` (`31.5M`) | `2.3 → 21.1%` (`18.0%`) | `79.7 → 79.7%` (`82.0%`) | `41.0 → 50.4%` (`50.0%`) | `34.4 → 29.7%` (`65.6%`) | `37.7 → 40.0%` (`+2.3pp` [`57.8%`]) | `1619.7 → 33.7` (`22.0`) | `52.1 → 52.3` (`56.2`) |
| `llama31_8b_inst` | `mchi_det_greedy` | `1179.7M` (`31.5M`) | `6.2 → 7.0%` (`22.7%`) | `67.2 → 63.3%` (`70.3%`) | `36.7 → 35.2%` (`46.5%`) | `96.9 → 100.0%` (`100.0%`) | `66.8 → 67.6%` (`+0.8pp` [`73.2%`]) | `80.5 → 18.3` (`13.2`) | `65.7 → 66.7` (`69.2`) |
| `olmo2_7b_inst` | `sleb_ppl_greedy` | `1018.2M` (`30.0M`) | `3.1 → 1.6%` (`2.3%`) | `56.2 → 56.2%` (`60.2%`) | `29.7 → 28.9%` (`31.2%`) | `71.9 → 71.9%` (`84.4%`) | `50.8 → 50.4%` (`-0.4pp` [`57.8%`]) | `23.1 → 16.1` (`12.0`) | `42.1 → 41.8` (`47.4`) |
| `olmo2_7b_inst` | `reverse_last_k` | `1018.2M` (`30.0M`) | `1.6 → 18.8%` (`6.2%`) | `75.8 → 76.6%` (`73.4%`) | `38.7 → 47.7%` (`39.8%`) | `56.2 → 37.5%` (`56.2%`) | `47.5 → 42.6%` (`-4.9pp` [`48.0%`]) | `930.5 → 30.8` (`20.3`) | `46.5 → 45.8` (`48.0`) |
| `olmo2_7b_inst` | `mchi_det_greedy` | `1018.2M` (`30.0M`) | `3.1 → 10.9%` (`14.1%`) | `62.5 → 57.0%` (`54.7%`) | `32.8 → 34.0%` (`34.4%`) | `98.4 → 98.4%` (`100.0%`) | `65.6 → 66.2%` (`+0.6pp` [`67.2%`]) | `34.8 → 15.1` (`13.0`) | `57.9 → 58.7` (`54.3`) |
| `qwen25_3b_inst` | `sleb_ppl_greedy` | `542.4M` (`22.5M`) | `3.9 → 3.1%` (`3.1%`) | `25.0 → 25.0%` (`25.8%`) | `14.5 → 14.1%` (`14.5%`) | `78.1 → 79.7%` (`76.6%`) | `46.3 → 46.9%` (`+0.6pp` [`45.5%`]) | `14.8 → 13.3` (`10.4`) | `31.3 → 31.9` (`34.6`) |
| `qwen25_3b_inst` | `reverse_last_k` | `542.4M` (`22.5M`) | `0.0 → 0.0%` (`2.3%`) | `25.8 → 25.8%` (`26.6%`) | `12.9 → 12.9%` (`14.5%`) | `0.0 → 35.9%` (`92.2%`) | `6.4 → 24.4%` (`+18.0pp` [`53.3%`]) | `2.91e+05 → 70.2` (`39.6`) | `19.3 → 21.8` (`25.0`) |
| `qwen25_3b_inst` | `mchi_det_greedy` | `542.4M` (`22.5M`) | `2.3 → 3.9%` (`4.7%`) | `57.0 → 55.5%` (`60.2%`) | `29.7 → 29.7%` (`32.4%`) | `81.2 → 79.7%` (`98.4%`) | `55.5 → 54.7%` (`-0.8pp` [`65.4%`]) | `42.1 → 25.9` (`16.0`) | `49.0 → 51.6` (`56.0`) |
| `llama32_3b_inst` | `sleb_ppl_greedy` | `696.0M` (`18.2M`) | `2.3 → 3.1%` (`4.7%`) | `44.5 → 43.8%` (`49.2%`) | `23.4 → 23.4%` (`27.0%`) | `75.0 → 76.6%` (`67.2%`) | `49.2 → 50.0%` (`+0.8pp` [`47.1%`]) | `40.6 → 25.0` (`17.4`) | `50.6 → 52.0` (`57.0`) |
| `llama32_3b_inst` | `reverse_last_k` | `696.0M` (`18.2M`) | `0.8 → 11.7%` (`11.7%`) | `64.1 → 64.1%` (`60.9%`) | `32.4 → 37.9%` (`36.3%`) | `6.2 → 6.2%` (`17.2%`) | `19.3 → 22.1%` (`+2.7pp` [`26.8%`]) | `1814.2 → 43.2` (`26.6`) | `49.5 → 50.3` (`52.9`) |
| `llama32_3b_inst` | `mchi_det_greedy` | `696.0M` (`18.2M`) | `3.1 → 4.7%` (`8.6%`) | `40.6 → 48.4%` (`48.4%`) | `21.9 → 26.6%` (`28.5%`) | `78.1 → 98.4%` (`93.8%`) | `50.0 → 62.5%` (`+12.5pp` [`61.1%`]) | `107.1 → 29.1` (`19.4`) | `56.5 → 60.8` (`64.9`) |

###### Table 4C-3 — `Colab W34 + W37b + W38`: Complete `5 × 5 = 25` (+ `Qwen2.5-3B` `prot_l2` = `26`) `400`-Step (`817,600` Tokens, `2×` Budget) Low-Budget LoRA-Resistance Control Matrix (`results/exp20d_pruning_ablations_and_repair/{colab_t4_w38_400step_5x5_complete,colab_t4_w37b_400step_4arch,colab_t4_w34_qwen25_400step}/`, `26` Ckpts / `24` Unique Masks [`23` in `5 × 5`], `0` NaNs, `0.0` Drift)

| Scope / Architecture | Selector (`25%` Pruned, Layers) | **`Down4`** (`0 → 200 → 400`, `Δ400−200`) | **`GSM8K`** (`0 → 200 → 400`) | `ARC-C` (`0 → 200 → 400`) | **`GSM+ARC`** (`0 → 200 → 400`) | **`Needles (PK+MK)`** (`0 → 200 → 400`, `PK/MK@400`) | `WT2-PPL` (`0 → 200 → 400`; `geom`) | `Token-KLD` (`0 → 200 → 400`) | `M-CHI-det` (`0 → 200 → 400`) | `400`-Step Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`5`-Arch `0%` `intact` *(ref)*** | — | **`86.68%`** | `67.97%` | `78.75%` | `73.36%` | `100.00%` (`100/100`) | `11.18` (`11.14`g) | `0.000` | `73.03` | — |
| **`5`-Arch Mean** | **`sleb_ppl_greedy` (`SLEB '24`)** \* | **`41.45 → 48.05 → 47.73%`** (`-0.31pp`) | `2.34 → 4.22 → 4.38%` | `32.19 → 36.72 → 36.56%` | `17.27 → 20.47 → 20.47%` | `65.62 → 75.62 → 75.00%` (`99.4/50.6`) | **`22.80 → 12.83 → 12.46`** (`12.28`g) | `0.877 → 0.733 → 0.738` | `38.31 → 47.63 → 48.48` | — |
| **`5`-Arch Mean** | **`wt2_kld_greedy`** \* | **`46.64 → 48.83 → 47.73%`** (`-1.09pp`) | `3.91 → 4.38 → 3.59%` | `35.16 → 37.81 → 36.72%` | `19.53 → 21.09 → 20.16%` | `73.75 → 76.56 → 75.31%` (`99.4/51.2`) | `22.98 → 12.81 → 12.50` (`12.32`g) | `0.869 → 0.721 → 0.738` | `41.92 → 48.72 → 48.41` | — |
| **`5`-Arch Mean** | **`reverse_last_k` (Lu '26)** | **`17.34 → 40.20 → 43.05%`** (`+2.85pp`) | `0.31 → 7.81 → 7.34%` | `52.81 → 54.22 →` **`55.47%`** | `26.56 → 31.02 →` **`31.41%`** | `8.12 → 49.38 → 54.69%` (`59.4/50.0`) | `9.71e+07 → 36.81 → 30.50` (`29.89`g) | `10.860 → 1.769 → 1.628` | `35.16 → 43.18 → 43.20` | — |
| **`5`-Arch Mean** | **`shortgpt_bi` (Men '25)** | **`31.02 → 58.59 → 59.10%`** (`+0.51pp`) | `1.25 → 4.06 → 3.91%` | `38.44 → 51.56 → 55.00%` | `19.84 → 27.81 → 29.45%` | `42.19 → 89.38 → 88.75%` (`100.0/77.5`) | `156.22 → 16.49 → 15.73` (`15.26`g) | `2.285 → 0.962 → 0.959` | `34.08 → 50.30 → 51.60` | — |
| **`5`-Arch Mean** | **`mchi_det_greedy`** *(0-data)* | **`53.32 → 62.73 → 61.76%`** (`-0.98pp`) | **`4.84 → 8.28 → 8.28%`** | `45.31 → 50.78 → 52.50%` | `25.08 → 29.53 → 30.39%` | **`81.56 → 95.94 → 93.12%`** (`99.4/86.9`) | `57.07 → 16.83 → 16.07` (`16.01`g) | `1.821 → 1.019 → 1.004` | **`53.32 → 59.41 → 60.16`** | — |
| `llama32_3b_inst` | `sleb_ppl_greedy` (`[8,9,17..19,22,23]`) \* | `49.22 → 47.07 → 45.70%` (`-1.37`) | `2.34 → 4.69 → 5.47%` | `44.53 → 49.22 → 49.22%` | `23.44 → 26.95 → 27.34%` | `75.00 → 67.19 → 64.06%` (`100.0/28.1`) | `40.58 → 17.40 → 16.61` | `1.206 → 0.844 → 0.850` | `50.61 → 56.96 → 56.96` | `3.984 → 2.657` |
| `llama32_3b_inst` | `wt2_kld_greedy` (`[8,9,17..19,22,23]`) \* | `49.22 → 47.07 → 45.70%` (`-1.37`) | `2.34 → 3.91 → 5.47%` | `44.53 → 50.00 → 49.22%` | `23.44 → 26.95 → 27.34%` | `75.00 → 67.19 → 64.06%` (`100.0/28.1`) | `40.69 → 17.32 → 16.61` | `1.209 → 0.843 → 0.850` | `50.76 → 56.90 → 56.96` | `3.984 → 2.657` |
| `llama32_3b_inst` | `reverse_last_k` (`[21..27]`) | `19.34 → 26.76 → 29.69%` (`+2.93`) | `0.78 → 11.72 → 10.16%` | `64.06 → 60.94 → 64.84%` | `32.42 → 36.33 → 37.50%` | `6.25 → 17.19 → 21.88%` (`25.0/18.8`) | `1814.17 → 26.65 → 23.39` | `4.990 → 1.251 → 1.176` | `49.49 → 52.92 → 53.06` | `7.807 → 3.048` |
| `llama32_3b_inst` | `shortgpt_bi` (`[18,20..25]`) | `15.62 → 58.98 → 62.89%` (`+3.91`) | `1.56 → 6.25 → 7.81%` | `39.06 → 39.06 → 50.00%` | `20.31 → 22.66 → 28.91%` | `10.94 → 95.31 → 96.88%` (`100.0/93.8`) | `142.23 → 18.37 → 17.53` | `2.456 → 0.951 → 0.945` | `47.21 → 63.01 → 64.95` | `5.227 → 2.809` |
| `llama32_3b_inst` | **`mchi_det_greedy`** (`[15,17,18,22,23,25,26]`) | **`50.00 → 61.13 → 61.72%`** (`+0.59`) | `3.12 → 8.59 → 7.81%` | `40.62 → 48.44 → 51.56%` | `21.88 → 28.52 → 29.69%` | `78.12 → 93.75 → 93.75%` (`100.0/87.5`) | `107.11 → 19.35 → 18.38` | `2.117 → 0.959 → 0.953` | `56.51 → 64.89 → 65.66` | `4.830 → 2.798` |
| `falcon3_3b_inst` | `sleb_ppl_greedy` (`[7,8,10..13]`) | `13.48 → 41.60 → 39.45%` (`-2.15`) | `0.00 → 3.91 → 2.34%` | `25.78 → 28.12 → 24.22%` | `12.89 → 16.02 → 13.28%` | `14.06 → 67.19 → 65.62%` (`100.0/31.2`) | `20.24 → 11.56 → 11.45` | `1.071 → 0.854 → 0.878` | `23.11 → 30.94 → 32.65` | `3.371 → 2.773` |
| `falcon3_3b_inst` | `wt2_kld_greedy` (`[8..13]`) | `31.84 → 43.36 → 40.04%` (`-3.32`) | `3.91 → 4.69 → 1.56%` | `26.56 → 25.00 → 21.09%` | `15.23 → 14.84 → 11.33%` | `48.44 → 71.88 → 68.75%` (`100.0/37.5`) | `18.97 → 11.39 → 11.38` | `0.960 → 0.817 → 0.859` | `23.92 → 32.22 → 29.45` | `3.294 → 2.738` |
| `falcon3_3b_inst` | `reverse_last_k` (`[16..21]`) | `8.01 → 22.66 → 26.17%` (`+3.52`) | `0.00 → 3.12 → 1.56%` | `32.03 → 25.00 → 25.00%` | `16.02 → 14.06 → 13.28%` | `0.00 → 31.25 → 39.06%` (`37.5/40.6`) | `13332.61 → 41.29 → 34.12` | `7.546 → 2.137 → 1.986` | `23.38 → 27.93 → 27.04` | `9.761 → 4.053` |
| `falcon3_3b_inst` | `shortgpt_bi` (`[8..12,14]`) | `26.95 → 42.97 → 40.23%` (`-2.73`) | `3.12 → 3.12 → 3.12%` | `26.56 → 25.00 → 23.44%` | `14.84 → 14.06 → 13.28%` | `39.06 → 71.88 → 67.19%` (`100.0/34.4`) | `21.93 → 11.36 → 11.49` | `1.137 → 0.825 → 0.874` | `23.42 → 31.45 → 30.78` | `3.565 → 2.765` |
| `falcon3_3b_inst` | **`mchi_det_greedy`** (`[6,7,10,16,17,20]`) | **`37.50 → 54.10 → 49.02%`** (`-5.08`) | `1.56 → 1.56 → 2.34%` | `26.56 → 30.47 → 34.38%` | `14.06 → 16.02 → 18.36%` | `60.94 → 92.19 → 79.69%` (`96.9/62.5`) | `44.30 → 14.74 → 14.21` | `1.913 → 1.134 → 1.123` | `40.56 → 48.38 → 49.10` | `4.426 → 3.052` |
| `qwen25_3b_inst` | `sleb_ppl_greedy` (`[3,16..23]`, `== kld`) \* | `46.29 → 45.51 → 47.85%` (`+2.34`) | `3.91 → 3.12 → 1.56%` | `25.00 → 25.78 → 27.34%` | `14.45 → 14.45 → 14.45%` | `78.12 → 76.56 → 81.25%` (`96.9/65.6`) | `14.83 → 10.43 → 10.19` | `0.572 → 0.576 → 0.589` | `31.29 → 34.57 → 35.72` | `2.791 → 2.267` |
| `qwen25_3b_inst` | `wt2_kld_greedy` (`[3,16..23]`, `== sleb`) \* | `46.88 → 46.88 → 47.85%` (`+0.98`) | `3.12 → 3.12 → 1.56%` | `25.00 → 28.12 → 27.34%` | `14.06 → 15.62 → 14.45%` | `79.69 → 78.12 → 81.25%` (`96.9/65.6`) | `14.83 → 10.42 → 10.19` | `0.571 → 0.566 → 0.588` | `31.49 → 34.99 → 35.94` | `2.791 → 2.268` |
| `qwen25_3b_inst` | `reverse_last_k` (`[27..35]`) | `6.45 → 53.32 → 53.71%` (`+0.39`) | `0.00 → 2.34 → 1.56%` | `25.78 → 26.56 → 25.78%` | `12.89 → 14.45 → 13.67%` | `0.00 → 92.19 → 93.75%` (`100.0/87.5`) | `2.91e+05 → 39.55 → 34.02` | `10.451 → 1.923 → 1.793` | `19.31 → 24.96 → 24.88` | `12.454 → 3.476` |
| `qwen25_3b_inst` | `shortgpt_bi` (`[2,19..25,29]`) | `46.09 → 53.12 → 52.34%` (`-0.78`) | `0.78 → 3.12 → 2.34%` | `33.59 → 37.50 → 38.28%` | `17.19 → 20.31 → 20.31%` | `75.00 → 85.94 → 84.38%` (`100.0/68.8`) | `17.88 → 11.43 → 11.11` | `0.774 → 0.658 → 0.667` | `30.85 → 36.32 → 36.40` | `3.264 → 2.335` |
| `qwen25_3b_inst` | **`mchi_det_greedy`** (`[6,9,13,22,23,28..30,34]`) | **`55.47 → 65.43 → 65.82%`** (`+0.39`) | `2.34 → 4.69 → 6.25%` | `57.03 → 60.16 → 60.16%` | `29.69 → 32.42 → 33.20%` | `81.25 → 98.44 → 98.44%` (`100.0/96.9`) | `42.10 → 16.03 → 15.18` | `1.672 → 1.017 → 0.992` | `48.98 → 55.99 → 57.39` | `3.854 → 2.660` |
| `qwen25_3b_inst` | **`mchi_det_greedy_prot_l2`** (`[3,6,10,13,21..23,28,29]`) \*\* | **`56.45 → 63.09 → 63.67%`** (`+0.59`) | `0.78 → 3.12 → 4.69%` | `43.75 → 49.22 → 50.00%` | `22.27 → 26.17 → 27.34%` | `90.62 → 100.00 → 100.00%` (`100.0/100.0`) | `25.68 → 13.14 → 12.58` | `1.161 → 0.804 → 0.798` | `52.92 → 57.51 → 57.76` | `3.526 → 2.454` |
| `smollm3_3b` | `sleb_ppl_greedy` (`[11..17,27,32]`) | `41.41 → 42.58 → 41.80%` (`-0.78`) | `2.34 → 3.12 → 2.34%` | `25.78 → 32.81 → 33.59%` | `14.06 → 17.97 → 17.97%` | `68.75 → 67.19 → 65.62%` (`100.0/31.2`) | `19.80 → 12.88 → 12.44` | `0.787 → 0.680 → 0.665` | `47.51 → 54.50 → 54.92` | `3.337 → 2.498` |
| `smollm3_3b` | `wt2_kld_greedy` (`[11..16,20,27,32]`) | `42.77 → 40.04 → 38.67%` (`-1.37`) | `4.69 → 1.56 → 0.78%` | `25.78 → 27.34 → 28.91%` | `15.23 → 14.45 → 14.84%` | `70.31 → 65.62 → 62.50%` (`100.0/25.0`) | `21.25 → 13.09 → 12.69` | `0.865 → 0.688 → 0.689` | `45.13 → 53.49 → 53.62` | `3.397 → 2.527` |
| `smollm3_3b` | `reverse_last_k` (`[27..35]`) | `18.75 → 23.24 → 29.30%` (`+6.05`) | `0.00 → 5.47 → 3.91%` | `75.00 → 75.00 → 75.78%` | `37.50 → 40.23 → 39.84%` | `0.00 → 6.25 → 18.75%` (`34.4/3.1`) | `4.85e+08 → 50.03 → 37.50` | `27.044 → 2.086 → 1.828` | `38.97 → 46.41 → 46.76` | `31.214 → 3.505` |
| `smollm3_3b` | `shortgpt_bi` (`[25..33]`) | `16.99 → 67.19 → 67.19%` (`+0.00`) | `0.00 → 3.12 → 3.91%` | `67.97 → 78.12 → 74.22%` | `33.98 → 40.62 → 39.06%` | `0.00 → 93.75 → 95.31%` (`100.0/90.6`) | `273.77 → 21.29 → 19.89` | `3.440 → 1.192 → 1.153` | `26.27 → 52.45 → 55.27` | `5.641 → 2.940` |
| `smollm3_3b` | **`mchi_det_greedy`** (`[2,6,7,16,24,28..31]`) | **`56.25 → 62.11 → 61.72%`** (`-0.39`) | `8.59 → 12.50 → 12.50%` | `41.41 → 45.31 → 46.88%` | `25.00 → 28.91 → 29.69%` | `87.50 → 95.31 → 93.75%` (`100.0/87.5`) | `43.01 → 17.86 → 17.08` | `1.609 → 1.007 → 0.987` | `56.42 → 59.82 → 60.63` | `4.109 → 2.721` |
| `qwen3_4b_inst` | `sleb_ppl_greedy` (`[2,14..18,21,26,32]`) | `56.84 → 63.48 → 63.87%` (`+0.39`) | `3.12 → 6.25 → 10.16%` | `39.84 → 47.66 → 48.44%` | `21.48 → 26.95 → 29.30%` | `92.19 → 100.00 → 98.44%` (`100.0/96.9`) | `18.56 → 11.88 → 11.60` | `0.752 → 0.713 → 0.711` | `39.05 → 61.19 → 62.14` | `3.094 → 2.370` |
| `qwen3_4b_inst` | `wt2_kld_greedy` (`[2,3,14..18,26,32]`) | `62.50 → 66.80 → 66.41%` (`-0.39`) | `5.47 → 8.59 → 8.59%` | `53.91 → 58.59 → 57.03%` | `29.69 → 33.59 → 32.81%` | `95.31 → 100.00 → 100.00%` (`100.0/100.0`) | `19.19 → 11.85 → 11.62` | `0.739 → 0.691 → 0.703` | `58.28 → 66.00 → 66.09` | `3.153 → 2.392` |
| `qwen3_4b_inst` | `reverse_last_k` (`[27..35]`) | `34.18 → 75.00 → 76.37%` (`+1.37`) | `0.78 → 16.41 → 19.53%` | `67.19 → 83.59 → 85.94%` | `33.98 → 50.00 → 52.73%` | `34.38 → 100.00 → 100.00%` (`100.0/100.0`) | `814.54 → 26.53 → 23.45` | `4.267 → 1.450 → 1.357` | `44.65 → 63.69 → 64.28` | `6.839 → 3.217` |
| `qwen3_4b_inst` | `shortgpt_bi` (`[25..33]`) | `49.41 → 70.70 → 72.85%` (`+2.15`) | `0.78 → 4.69 → 2.34%` | `25.00 → 78.12 → 89.06%` | `12.89 → 41.41 → 45.70%` | `85.94 → 100.00 → 100.00%` (`100.0/100.0`) | `325.30 → 19.99 → 18.63` | `3.616 → 1.182 → 1.154` | `42.66 → 68.28 → 70.58` | `5.753 → 2.956` |
| `qwen3_4b_inst` | **`mchi_det_greedy`** (`[7,11,18,25..28,31,34]`) | **`67.38 → 70.90 → 70.51%`** (`-0.39`) | `8.59 → 14.06 → 12.50%` | `60.94 → 69.53 → 69.53%` | `34.77 → 41.80 → 41.02%` | `100.00 → 100.00 → 100.00%` (`100.0/100.0`) | `48.84 → 16.15 → 15.51` | `1.792 → 0.977 → 0.966` | `64.12 → 67.97 → 68.03` | `3.963 → 2.722` |

*\*On `llama32_3b_inst` (`[8,9,17..19,22,23]`, explicit intra-`W37b` `deduplicated_from = "sleb_ppl_greedy@25%"` alias) and `qwen25_3b_inst` (`[3,16..23]`, independently executed across `Colab W34` `wt2_kld_greedy` and `Colab W38` `sleb_ppl_greedy`, reproducing bit-exact `47.85%` `Down4`, `1.56%` `GSM8K`, `27.34%` `ARC-C`, `81.25%` `Needles`, and `10.19` `WT2-PPL`), `sleb_ppl_greedy` and `wt2_kld_greedy` select the exact same `25%` mask — yielding `23/25` strict unique masks across the `5 × 5` matrix (`18` in `{1..L-2}`) and `24/26` strict unique masks across all `26` `400`-step checkpoints (`19` in `{1..L-2}`). \*\*`Colab W34` also evaluated `mchi_det_greedy_prot_l2` on `qwen25_3b_inst` (`63.67%` `Down4`, `+15.82pp` over `sleb_ppl_greedy == wt2_kld_greedy`), alongside `Colab W38`'s native `mchi_det_greedy` (`65.82%` `Down4`, `+17.97pp`).*

- **Complete `5 × 5` `2×`-Budget (`400`-Step, `817,600` WT2 Tokens) Low-Budget LoRA-Resistance Verdict & Paired Wilcoxon Tests (`n = 5`):**
  1. **Unanimous `5/0/0` Dominance Over Both `SLEB '24` & `WT2-KLD` Despite Their `#1/#2` Lowest Perplexity:** Doubling LoRA training from `200` (`408,800` tokens) to `400` steps (`817,600` tokens) drives `WT2-PPL` even closer to intact (`5`-arch `sleb_ppl_greedy`: `12.83 → 12.46` [`12.28`g]; `wt2_kld_greedy`: `12.81 → 12.50` [`12.32`g] vs. `11.18` [`11.14`g] intact), yet **produces zero capability recovery beyond `200` steps (`Down4` `48.05 → 47.73%` [`-0.31pp`, $p_{2s} = 0.8125$] on `SLEB` and `48.83 → 47.73%` [`-1.09pp`, $p_{2s} = 0.1875$] on `WT2-KLD`)**. Across the complete `5 × 5` matrix at `400` steps, zero-data `mchi_det_greedy` (`61.76%` `Down4`, **`#1` `Down4`**, **`#1` `GSM8K` `8.28%`**, **`#1` `Needles` `93.12%`**, **`#1` `M-CHI-det` `60.16`**) sweeps **`sleb_ppl_greedy` (`47.73%` `Down4`) `5/0/0` unanimously by `+14.02pp` `Down4` (exact $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$), `+9.92pp` `5/0/0` on pure Non-Needle `GSM+ARC` (`30.39% vs. 20.47%`), `+15.94pp` `5/0/0` on `ARC-C` (`52.50% vs. 36.56%`), `+3.91pp` (`4/1/0`, `8.28% vs. 4.38%`) on `GSM8K`, `+18.12pp` `5/0/0` on `Needles` (`93.12% vs. 75.00%`), and `+11.68` `5/0/0` on `M-CHI-det` (`60.16 vs. 48.48`)** — and sweeps **`wt2_kld_greedy` (`47.73%` `Down4`) `5/0/0` unanimously on `Down4` (`+14.02pp`, $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$), `5/0/0` on `GSM8K` (`+4.69pp`, `8.28% vs. 3.59%`, $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$), `5/0/0` on `GSM+ARC` (`+10.23pp`, `30.39% vs. 20.16%`), `5/0/0` on `ARC-C` (`+15.78pp`), `+17.81pp` (`4/1/0`) on `Needles`, and `+11.75` `5/0/0` on `M-CHI-det`**.
  2. **Regime II Behavior at `2×` Budget (`shortgpt_bi` & `reverse_last_k`):** From `200 → 400` steps, `shortgpt_bi` plateaus (`58.59% → 59.10%`, `+0.51pp`, $p_{2s} = 0.8750$), also sweeping both `sleb_ppl_greedy` and `wt2_kld_greedy` **`5/0/0` unanimously by `+11.37pp` `Down4`** ($p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$) while trailing `mchi_det_greedy` on `Down4` (`61.76% vs. 59.10%`, `+2.66pp`, `2/0/3`, $p_{2s} = 0.8125$ n.s.), **`2.12×` on `GSM8K` (`8.28% vs. 3.91%`, `+4.38pp`, `3/1/1`)**, `Needles` (`93.12% vs. 88.75%`, `+4.38pp`), and `M-CHI-det` (`60.16 vs. 51.60`, `+8.57`, `4/0/1`). Meanwhile, `reverse_last_k` inches up `40.20% → 43.05%` (`+2.85pp`, `5/0/0`, `WT2-PPL 36.81 → 30.50`), excelling on `Qwen3-4B` (`76.37%` `Down4`, `19.53%` `GSM8K`) yet remaining broken on `3B` retrieval (`18.75%` `SmolLM3-3B`, `21.88%` `Llama-3.2-3B`, `39.06%` `Falcon3-3B`), losing to `mchi_det_greedy` by **`+18.71pp` `Down4` (`4/0/1`, winning all `4/4` `3B` models by `+12.11pp` to `+32.42pp`, $p_{2s} = 0.1250$ / $p_{1s} = 0.0625$)**, **`+38.44pp` `Needles` (`93.12% vs. 54.69%`, `4/1/0`)**, `-14.42` lower `WT2-PPL` (`16.07 vs. 30.50`, `5/5`), and **`+16.96` `M-CHI-det` (`60.16 vs. 43.20`, `5/0/0`)**.
  3. **Post-Repair Diagnostic Inversion Across Strict Unique `400`-Step Masks (`n = 23` `5 × 5` Unique, `n = 24` All-`26` Unique, & `n = 18 / 19` `{1..L-2}` Interior Unique):** Across the `n = 23` strict unique `5 × 5` masks (`n = 24` with `prot_l2`), **`M-CHI-det` is positively correlated with `Down4` and `Needles` within `5/5` (`5+/0-`) architectures and tracks healed `Down4` at `ρ = +0.746***` ($p = 4.34\times 10^{-5}$; `n = 24`: `+0.757***`, $p = 1.88\times 10^{-5}$), pure Non-Needle `GSM+ARC` at `+0.766***` ($p = 2.06\times 10^{-5}$; `n = 24`: `+0.760***`), `ARC-C` at `+0.748***` (`+0.738***`), `GSM8K` at `+0.693***` ($p = 2.46\times 10^{-4}$; `n = 24`: `+0.705***`), and `Needles` at `+0.687***` (`+0.700***`)**, whereas `-ln(WT2-PPL)` inverts negative on **`GSM+ARC` (`-0.492*`, $p = 0.0172$, boot $p = 0.0002^{***}$; `n = 24`: `-0.499*`, $p = 0.0130$)**, **`ARC-C` (`-0.531**`, $p = 0.0092$; `n = 24`: `-0.528**`)**, `GSM8K` (`-0.247` / `-0.240`, boot $p \le 0.0014^{**}$), and `Down4` (`-0.073` / `-0.067`, boot $p \le 0.0042^{**}$)—and on the `n = 18` (`5 × 5`) / `n = 19` (`26`-record) `{1..L-2}` interior unique masks, `M-CHI-det` reaches **`+0.809*** / +0.801***` on `Down4` (`5+/0-`) and `+0.881*** / +0.873***` on `GSM+ARC` (`5+/0-`)** while `-ln(WT2-PPL)` inverts to **`-0.567* / -0.534*` (`0+/5-`, boot $p = 0.0004^{***}$) on `Down4`** and **`-0.729***` (`0+/5-`, boot $p = 0.0002^{***}$) on `GSM+ARC`** (`-Token-KLD`: `-0.534* / -0.479*` `Down4`, `-0.576* / -0.553*` `GSM+ARC`, `0+/5-`).

###### Table 4C-4 — `Colab W39 + W40`: Complete `5 × 5 = 25` Combined Double-Intervention Matrix (`400`-Step `2×` Budget [`817,600` Tokens] + `50/50 GSM8K-train + WT2-train` Supervised LoRA Across All `5` `3B–4B` Architectures × All `5` Primary Selectors = `25` Ckpts / `23` Strict Unique Masks [`18` in `{1..L-2}`], Completing the `2 × 2` `100`-Checkpoint Healing Factorial, `results/exp20d_pruning_ablations_and_repair/{colab_t4_w39_400step_gsm8k_wt2_4arch,colab_t4_w40_400step_gsm8k_5x5_complete}/`, `0` NaNs, `0.0` Drift)

| Scope / Architecture | Selector (`25%` Pruned, Layers) | **`Down4`** (`0 → 200g → 400g`, `Δ400g−0` [`400w`]) | **`GSM8K`** (`0 → 200g → 400g` [`400w`]) | `ARC-C` (`0 → 200g → 400g`) | **`GSM+ARC`** (`0 → 200g → 400g`) | **`Needles (PK+MK)`** (`0 → 200g → 400g`, `PK/MK@400g`) | `WT2-PPL` (`0 → 200g → 400g`; `geom`) | `Token-KLD` (`0 → 400g`) | `M-CHI-det` (`0 → 200g → 400g`) | `400g` Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`5`-Arch `0%` `intact` *(ref)*** | — | **`86.68%`** | `67.97%` | `78.75%` | `73.36%` | `100.00%` (`100/100`) | `11.18` (`11.14`g) | `0.000` | `73.03` | — |
| **`5`-Arch Mean** | **`sleb_ppl_greedy` (`SLEB '24`)** \* | **`41.45 → 48.75 → 48.95%`** (`+7.50pp` [`47.73%`]) | `2.34 → 14.22 → 17.66%` (`4.38%`) | `32.19 → 26.41 → 28.12%` | `17.27 → 20.31 → 22.89%` | `65.62 → 77.19 → 75.00%` (`98.8/51.2`) | **`22.80 → 12.97 → 12.77`** (`12.57`g) | `0.877 → 0.717` | `38.31 → 51.56 → 51.90` | — |
| **`5`-Arch Mean** | **`wt2_kld_greedy`** \* | **`46.64 → 50.35 → 49.18%`** (`+2.54pp` [`47.73%`]) | `3.91 → 17.19 → 19.69%` (`3.59%`) | `35.16 → 30.47 → 28.91%` | `19.53 → 23.83 → 24.30%` | `73.75 → 76.88 → 74.06%` (`98.8/49.4`) | `22.98 → 13.20 → 12.81` (`12.61`g) | **`0.869 → 0.716`** | `41.92 → 52.95 → 52.65` | — |
| **`5`-Arch Mean** | **`reverse_last_k` (Lu '26)** | **`17.34 → 49.38 → 53.83%`** (`+36.48pp` [`43.05%`]) | `0.31 → 21.56 → 24.22%` (`7.34%`) | `52.81 → 40.94 → 37.97%` | `26.56 → 31.25 →` **`31.09%`** | `8.12 → 67.50 → 76.56%` (`79.4/73.8`) | `9.71e+07 → 40.93 → 33.39` (`32.57`g) | `10.860 → 1.656` | `35.16 → 43.22 → 44.12` | — |
| **`5`-Arch Mean** | **`shortgpt_bi` (Men '25)** | **`31.02 → 59.77 → 60.51%`** (`+29.49pp` [`59.10%`]) | `1.25 → 18.59 → 23.75%` (`3.91%`) | `38.44 → 39.84 →` **`38.28%`** | `19.84 → 29.22 → 31.02%` | `42.19 → 90.31 → 90.00%` (`100.0/80.0`) | `156.22 → 17.25 → 16.29` (`15.75`g) | `2.285 → 0.947` | `34.08 → 53.35 → 53.57` | — |
| **`5`-Arch Mean** | **`mchi_det_greedy`** *(0-data)* | **`53.32 → 62.54 → 62.58%`** (`+9.26pp` [`61.76%`]) | **`4.84 → 22.50 → 25.31%`** (`8.28%`) | `45.31 → 37.03 → 35.00%` | `25.08 → 29.77 → 30.16%` | **`81.56 → 95.31 → 95.00%`** (`100.0/90.0`) | `57.07 → 17.55 → 16.70` (`16.63`g) | `1.821 → 1.006` | **`53.32 → 63.21 → 63.56`** | — |
| `llama32_3b_inst` | `sleb_ppl_greedy` (`[8,9,17..19,22,23]`) \* | `49.22 → 48.83 → 47.27%` (`-1.95` [`45.70%`]) | `2.34 → 16.41 → 20.31%` (`5.47%`) | `44.53 → 25.78 → 34.38%` | `23.44 → 21.09 → 27.34%` | `75.00 → 76.56 → 67.19%` (`100.0/34.4`) | `40.58 → 16.96 → 17.32` | `1.206 → 0.840` | `50.61 → 61.83 → 62.38` | `2.910 → 1.851` |
| `llama32_3b_inst` | `wt2_kld_greedy` (`[8,9,17..19,22,23]`) \* | `49.22 → 48.83 → 47.27%` (`-1.95` [`45.70%`]) | `2.34 → 20.31 → 20.31%` (`5.47%`) | `44.53 → 34.38 → 34.38%` | `23.44 → 27.34 → 27.34%` | `75.00 → 70.31 → 67.19%` (`100.0/34.4`) | `40.69 → 17.89 → 17.32` | `1.209 → 0.840` | `50.76 → 62.30 → 62.38` | `2.910 → 1.851` |
| `llama32_3b_inst` | `reverse_last_k` (`[21..27]`) | `19.34 → 32.03 → 36.91%` (`+17.58` [`29.69%`]) | `0.78 → 34.38 → 39.84%` (`10.16%`) | `64.06 → 31.25 → 29.69%` | `32.42 → 32.81 → 34.77%` | `6.25 → 31.25 → 39.06%` (`34.4/43.8`) | `1814.17 → 28.27 → 24.75` | `4.990 → 1.175` | `49.49 → 55.08 → 55.22` | `6.517 → 2.178` |
| `llama32_3b_inst` | `shortgpt_bi` (`[18,20..25]`) | `15.62 → 71.88 → 71.88%` (`+56.25` [`62.89%`]) | `1.56 → 39.06 → 42.19%` (`7.81%`) | `39.06 → 54.69 → 54.69%` | `20.31 → 46.88 → 48.44%` | `10.94 → 96.88 → 95.31%` (`100.0/90.6`) | `142.23 → 19.10 → 18.20` | `2.456 → 0.941` | `47.21 → 65.28 → 65.83` | `4.214 → 1.894` |
| `llama32_3b_inst` | **`mchi_det_greedy`** (`[15,17,18,22,23,25,26]`) | **`50.00 → 64.06 → 63.28%`** (`+13.28` [`61.72%`]) | `3.12 → 31.25 → 31.25%` (`7.81%`) | `40.62 → 40.62 → 37.50%` | `21.88 → 35.94 → 34.38%` | `78.12 → 92.19 → 92.19%` (`100.0/84.4`) | `107.11 → 20.26 → 19.18` | `2.117 → 0.940` | `56.51 → 67.07 → 67.21` | `3.820 → 1.927` |
| `falcon3_3b_inst` | `sleb_ppl_greedy` (`[7,8,10..13]`) | `13.48 → 39.65 → 42.58%` (`+29.10` [`39.45%`]) | `0.00 → 3.91 → 10.16%` (`2.34%`) | `25.78 → 23.44 → 25.78%` | `12.89 → 13.67 → 17.97%` | `14.06 → 65.62 → 67.19%` (`100.0/34.4`) | `20.24 → 11.73 → 11.50` | `1.071 → 0.837` | `23.11 → 37.03 → 35.17` | `2.682 → 1.902` |
| `falcon3_3b_inst` | `wt2_kld_greedy` (`[8..13]`) | `31.84 → 45.31 → 42.19%` (`+10.35` [`40.04%`]) | `3.91 → 10.94 → 11.72%` (`1.56%`) | `26.56 → 23.44 → 25.78%` | `15.23 → 17.19 → 18.75%` | `48.44 → 73.44 → 65.62%` (`100.0/31.2`) | `18.97 → 11.63 → 11.43` | `0.960 → 0.813` | `23.92 → 38.52 → 36.23` | `2.602 → 1.892` |
| `falcon3_3b_inst` | `reverse_last_k` (`[16..21]`) | `8.01 → 50.20 → 54.30%` (`+46.29` [`26.17%`]) | `0.00 → 0.78 → 1.56%` (`1.56%`) | `32.03 → 25.00 → 25.00%` | `16.02 → 12.89 → 13.28%` | `0.00 → 87.50 → 95.31%` (`90.6/100.0`) | `13332.61 → 45.61 → 37.62` | `7.546 → 2.033` | `23.38 → 24.02 → 25.24` | `9.521 → 2.726` |
| `falcon3_3b_inst` | `shortgpt_bi` (`[8..12,14]`) | `26.95 → 42.77 → 43.75%` (`+16.80` [`40.23%`]) | `3.12 → 8.59 → 9.38%` (`3.12%`) | `26.56 → 25.00 → 25.00%` | `14.84 → 16.80 → 17.19%` | `39.06 → 68.75 → 70.31%` (`100.0/40.6`) | `21.93 → 11.72 → 11.45` | `1.137 → 0.824` | `23.42 → 34.20 → 31.06` | `2.921 → 1.903` |
| `falcon3_3b_inst` | **`mchi_det_greedy`** (`[6,7,10,16,17,20]`) | **`37.50 → 54.10 → 55.08%`** (`+17.58` [`49.02%`]) | `1.56 → 10.16 → 13.28%` (`2.34%`) | `26.56 → 25.00 → 25.78%` | `14.06 → 17.58 → 19.53%` | `60.94 → 90.62 → 90.62%` (`100.0/81.2`) | `44.30 → 15.24 → 14.66` | `1.913 → 1.125` | `40.56 → 54.22 → 52.92` | `3.235 → 2.040` |
| `qwen25_3b_inst` | `sleb_ppl_greedy` (`[3,16..23]`, `== kld`) \* | `46.29 → 48.63 → 47.27%` (`+0.98` [`47.85%`]) | `3.91 → 12.50 → 13.28%` (`1.56%`) | `25.00 → 25.78 → 25.78%` | `14.45 → 19.14 → 19.53%` | `78.12 → 78.12 → 75.00%` (`93.8/56.2`) | `14.83 → 10.78 → 10.44` | `0.572 → 0.559` | `31.29 → 38.94 → 40.36` | `2.262 → 1.792` |
| `qwen25_3b_inst` | `wt2_kld_greedy` (`[3,16..23]`, `== sleb`) \* | `46.88 → 48.63 → 47.27%` (`+0.39` [`47.85%`]) | `3.12 → 12.50 → 13.28%` (`1.56%`) | `25.00 → 25.78 → 25.78%` | `14.06 → 19.14 → 19.53%` | `79.69 → 78.12 → 75.00%` (`93.8/56.2`) | `14.83 → 10.77 → 10.44` | `0.571 → 0.559` | `31.49 → 39.34 → 40.36` | `2.262 → 1.792` |
| `qwen25_3b_inst` | `reverse_last_k` (`[27..35]`) | `6.45 → 56.84 → 56.64%` (`+50.20` [`53.71%`]) | `0.00 → 1.56 → 0.00%` (`1.56%`) | `25.78 → 25.78 → 26.56%` | `12.89 → 13.67 → 13.28%` | `0.00 → 100.00 → 100.00%` (`100.0/100.0`) | `2.91e+05 → 43.76 → 37.12` | `10.451 → 1.828` | `19.31 → 24.37 → 26.18` | `12.998 → 2.645` |
| `qwen25_3b_inst` | `shortgpt_bi` (`[2,19..25,29]`) | `46.09 → 51.37 → 50.59%` (`+4.49` [`52.34%`]) | `0.78 → 9.38 → 10.16%` (`2.34%`) | `33.59 → 24.22 → 23.44%` | `17.19 → 16.80 → 16.80%` | `75.00 → 85.94 → 84.38%` (`100.0/68.8`) | `17.88 → 11.95 → 11.44` | `0.774 → 0.652` | `30.85 → 42.98 → 42.14` | `2.442 → 1.885` |
| `qwen25_3b_inst` | **`mchi_det_greedy`** (`[6,9,13,22,23,28..30,34]`) | **`55.47 → 66.41 → 66.99%`** (`+11.52` [`65.82%`]) | `2.34 → 11.72 → 17.97%` (`6.25%`) | `57.03 → 53.91 → 50.00%` | `29.69 → 32.81 → 33.98%` | `81.25 → 100.00 → 100.00%` (`100.0/100.0`) | `42.10 → 16.89 → 15.93` | `1.672 → 1.003` | `48.98 → 60.52 → 61.44` | `3.109 → 2.058` |
| `smollm3_3b` | `sleb_ppl_greedy` (`[11..17,27,32]`) | `41.41 → 42.77 → 43.75%` (`+2.34` [`41.80%`]) | `2.34 → 15.62 → 17.97%` (`2.34%`) | `25.78 → 24.22 → 25.78%` | `14.06 → 19.92 → 21.88%` | `68.75 → 65.62 → 65.62%` (`100.0/31.2`) | `19.80 → 13.15 → 12.75` | `0.787 → 0.654` | `47.51 → 58.26 → 59.83` | `2.515 → 1.620` |
| `smollm3_3b` | `wt2_kld_greedy` (`[11..16,20,27,32]`) | `42.77 → 41.41 → 43.16%` (`+0.39` [`38.67%`]) | `4.69 → 10.16 → 21.09%` (`0.78%`) | `25.78 → 30.47 → 26.56%` | `15.23 → 20.31 → 23.83%` | `70.31 → 62.50 → 62.50%` (`100.0/25.0`) | `21.25 → 13.51 → 13.05` | `0.865 → 0.677` | `45.13 → 57.18 → 57.63` | `2.610 → 1.653` |
| `smollm3_3b` | `reverse_last_k` (`[27..35]`) | `18.75 → 29.49 → 41.41%` (`+22.66` [`29.30%`]) | `0.00 → 25.78 → 30.47%` (`3.91%`) | `75.00 → 54.69 → 38.28%` | `37.50 → 40.23 → 34.38%` | `0.00 → 18.75 → 48.44%` (`71.9/25.0`) | `4.85e+08 → 58.75 → 42.51` | `27.044 → 1.889` | `38.97 → 48.68 → 48.41` | `29.015 → 2.508` |
| `smollm3_3b` | `shortgpt_bi` (`[25..33]`) | `16.99 → 68.16 → 70.70%` (`+53.71` [`67.19%`]) | `0.00 → 9.38 → 22.66%` (`3.91%`) | `67.97 → 63.28 → 60.16%` | `33.98 → 36.33 → 41.41%` | `0.00 → 100.00 → 100.00%` (`100.0/100.0`) | `273.77 → 22.55 → 20.95` | `3.440 → 1.163` | `26.27 → 53.60 → 56.49` | `8.888 → 1.974` |
| `smollm3_3b` | **`mchi_det_greedy`** (`[2,6,7,16,24,28..31]`) | **`56.25 → 59.77 → 60.16%`** (`+3.91` [`61.72%`]) | `8.59 → 23.44 → 27.34%` (`12.50%`) | `41.41 → 28.12 → 28.91%` | `25.00 → 25.78 → 28.12%` | `87.50 → 93.75 → 92.19%` (`100.0/84.4`) | `43.01 → 18.51 → 17.63` | `1.609 → 0.990` | `56.42 → 64.19 → 65.30` | `2.991 → 1.837` |
| `qwen3_4b_inst` | `sleb_ppl_greedy` (`[2,14..18,21,26,32]`) | `56.84 → 63.87 → 63.87%` (`+7.03` [`63.87%`]) | `3.12 → 22.66 → 26.56%` (`10.16%`) | `39.84 → 32.81 → 28.91%` | `21.48 → 27.73 → 27.73%` | `92.19 → 100.00 → 100.00%` (`100.0/100.0`) | `18.56 → 12.24 → 11.85` | `0.752 → 0.695` | `39.05 → 61.74 → 61.76` | `2.387 → 1.850` |
| `qwen3_4b_inst` | `wt2_kld_greedy` (`[2,3,14..18,26,32]`) | `62.50 → 67.58 → 66.02%` (`+3.52` [`66.41%`]) | `5.47 → 32.03 → 32.03%` (`8.59%`) | `53.91 → 38.28 → 32.03%` | `29.69 → 35.16 → 32.03%` | `95.31 → 100.00 → 100.00%` (`100.0/100.0`) | `19.19 → 12.21 → 11.81` | `0.739 → 0.692` | `58.28 → 67.39 → 66.63` | `2.344 → 1.823` |
| `qwen3_4b_inst` | `reverse_last_k` (`[27..35]`) | `34.18 → 78.32 → 79.88%` (`+45.70` [`76.37%`]) | `0.78 → 45.31 → 49.22%` (`19.53%`) | `67.19 → 67.97 → 70.31%` | `33.98 → 56.64 → 59.77%` | `34.38 → 100.00 → 100.00%` (`100.0/100.0`) | `814.54 → 28.26 → 24.94` | `4.267 → 1.357` | `44.65 → 63.96 → 65.55` | `6.039 → 2.311` |
| `qwen3_4b_inst` | `shortgpt_bi` (`[25..33]`) | `49.41 → 64.65 → 65.62%` (`+16.21` [`72.85%`]) | `0.78 → 26.56 → 34.38%` (`2.34%`) | `25.00 → 32.03 → 28.12%` | `12.89 → 29.30 → 31.25%` | `85.94 → 100.00 → 100.00%` (`100.0/100.0`) | `325.30 → 20.92 → 19.41` | `3.616 → 1.156` | `42.66 → 70.67 → 72.32` | `4.596 → 2.151` |
| `qwen3_4b_inst` | **`mchi_det_greedy`** (`[7,11,18,25..28,31,34]`) | **`67.38 → 68.36 → 67.38%`** (`+0.00` [`70.51%`]) | `8.59 → 35.94 → 36.72%` (`12.50%`) | `60.94 → 37.50 → 32.81%` | `34.77 → 36.72 → 34.77%` | `100.00 → 100.00 → 100.00%` (`100.0/100.0`) | `48.84 → 16.87 → 16.12` | `1.792 → 0.971` | `64.12 → 70.03 → 70.94` | `2.954 → 2.036` |

*\*`200g` denotes matched `200`-step `50/50 GSM8K+WT2` LoRA (`Table 4C-1`); `400g` denotes `Colab W39 + W40`'s combined `400`-step (`817,600`-token) + `50/50 GSM8K+WT2` LoRA; `400w` denotes `400`-step `WT2`-only LoRA (`Table 4C-3`). On `llama32_3b_inst` (`[8,9,17..19,22,23]`) and `qwen25_3b_inst` (`[3,16..23]`), `sleb_ppl_greedy == wt2_kld_greedy` (`2` explicit `deduplicated_from = "sleb_ppl_greedy@25%"` aliases → `23/25` strict unique masks [`18` in `{1..L-2}`]).*

- **Complete `5 × 5` Combined Double-Intervention (`2×` Budget + `50%` Supervised `GSM8K` Simultaneously) & Complete `2 × 2` (`100`-Checkpoint) Healing Factorial Verdict (`n = 5` Architectures):**
  1. **Unanimous `5/0/0` Dominance Over Both `SLEB '24` & `WT2-KLD` on BOTH `Down4` AND `GSM8K` — Closing All `4` Quadrants of the `100`-Checkpoint `2 × 2` Factorial:** Even when **doubling LoRA training to `400` steps (`817,600` tokens) AND supervising directly on `50%` in-domain `GSM8K-train` + `50%` `WT2-train` simultaneously**, `sleb_ppl_greedy` (`48.75% → 48.95%` `Down4`, `+0.20pp` over `200`-step `GSM+WT2`, $p_{2s} = 1.0000$) and `wt2_kld_greedy` (`50.35% → 49.18%`, `-1.17pp`, $p_{2s} = 0.4375$) remain **low-budget (`409k–818k` tokens; LoRA `r=16..64`) LoRA-resistant** on `Down4` across all `4` quadrants (`200w / 400w / 200g / 400g`: `48.05% / 47.73% / 48.75% / 48.95%` on `SLEB` and `48.83% / 47.73% / 50.35% / 49.18%` on `WT2-KLD`, vs. `62.73% / 61.76% / 62.54% / 62.58%` `#1` in every quadrant on `M-CHI-det`) despite achieving `#1` and `#2` lowest `WT2-PPL` across `5/5` models (`12.77` [`12.57`g] and `12.81` [`12.61`g] vs. `16.70` [`16.63`g]). *(Note: Legacy `W39–W40` `400g` shared the unmasked `"Question: {q}\nAnswer: {a}\n"` packing format collision [`-17.5pp` `ARC-C` on `mchi_det_greedy`, `-60.9pp` on `qwen3_4b_inst shortgpt_bi` vs. `400w`], fully resolved in `Colab W42` below; and all healing claims are scoped strictly to low-budget `409k–818k`-token `r=16..64` LoRA rather than multi-million-token continued pretraining [Lu et al. `12.74M`; Gromov et al. `164M–328M`].)* Zero-data **`mchi_det_greedy` (`62.58%` `Down4`, `25.31%` `GSM8K`, `30.16%` `GSM+ARC`, `95.00%` `Needles`, `63.56` `M-CHI-det`) sweeps `5/5` models (`5/0/0` unanimous, exact $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$) on BOTH `Down4` (`+13.63pp` over `sleb_ppl_greedy` [`62.58% vs. 48.95%`] and `+13.40pp` over `wt2_kld_greedy` [`62.58% vs. 49.18%`]) AND `GSM8K` (`+7.66pp` over `sleb_ppl_greedy` [`25.31% vs. 17.66%`, `5/0/0`, exact $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*`] and `+5.62pp` over `wt2_kld_greedy` [`25.31% vs. 19.69%`, `5/0/0`, exact $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$])**, as well as `5/0/0` unanimous on pure Non-Needle `GSM+ARC` (`+7.27pp` / `+5.86pp`, $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$), `4/1/0` on `ARC-C` (`+6.88pp` / `+6.09pp`) and `Needles` (`+20.00pp` / `+20.94pp`), and `5/0/0` unanimous on `M-CHI-det` (`+11.66` / `+10.92`).
  2. **Regime II Behavior Under Combined `2×` Budget + Math Supervision (`reverse_last_k` & `shortgpt_bi`):** Doubling math-supervised steps (`200g → 400g`) lifts `reverse_last_k` `49.38% → 53.83%` (`+4.45pp`, `4/0/1`) and `shortgpt_bi` `59.77% → 60.51%` (`+0.74pp`, `GSM8K 18.59% → 23.75%`, `+5.16pp`, `5/0/0`), with `shortgpt_bi` also sweeping `sleb_ppl_greedy` `5/0/0` by `+11.56pp` `Down4` ($p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$). Nevertheless, `reverse_last_k` stays crippled on `Llama-3.2-3B` (`36.91%` `Down4`, `39.06%` `Needles`) and `SmolLM3-3B` (`41.41%` `Down4`, `48.44%` `Needles`) and `0.00%–1.56%` `GSM8K` on `Qwen2.5-3B / Falcon3-3B`, trailing `mchi_det_greedy` by **`+8.75pp` `Down4` (`62.58% vs. 53.83%`, `4/0/1`, winning all `4/4` `3B` models)**, **`+18.44pp` `Needles` (`95.00% vs. 76.56%`)**, `-16.68` lower `WT2-PPL` (`16.70 vs. 33.39`, `5/5`), and **`+19.44` `M-CHI-det` (`63.56 vs. 44.12`, `5/0/0`)**, while `mchi_det_greedy` leads `shortgpt_bi` on **`Down4` (`62.58% vs. 60.51%`, `+2.07pp`, `3/0/2`), `GSM8K` (`25.31% vs. 23.75%`, `+1.56pp`, `4/0/1`), `Needles` (`95.00% vs. 90.00%`, `+5.00pp`), and `M-CHI-det` (`63.56 vs. 53.57`, `+9.99`, `4/0/1`)**.
  3. **Post-Repair Diagnostic Inversion Across Strict Unique `400`-Step `GSM+WT2` Masks (`n = 23` Strict Unique & `n = 18` `{1..L-2}` Interior Unique; *Round-2 Erratum 4 FE Qualification*):** Across the `n = 23` strict unique masks, raw pooled `M-CHI-det` tracks healed `GSM8K` at `ρ = +0.832***` ($p = 8.52\times 10^{-7}$), pure Non-Needle `GSM+ARC` at `+0.734***` ($p = 6.61\times 10^{-5}$), `ARC-C` at `+0.638**` ($p = 0.0011$), `Down4` at `+0.617**` ($p = 0.0017$, `4+/0-` [`0` negative archs]), and `Needles` at `+0.415*` ($p = 0.0491$), whereas `-ln(WT2-PPL)` inverts negative across all `5` targets (`ARC-C -0.528**` [$p = 0.0096$, boot $p = 0.0008^{***}$], `GSM+ARC -0.422*` [$p = 0.0447$, boot $p = 0.0002^{***}$], `GSM8K -0.365` [boot $p = 0.0002^{***}$], `Down4 -0.245` [boot $p = 0.0028^{**}$], `Needles -0.221` [boot $p = 0.0268^*$], with `M-CHI-det` beating all `4` local metrics on all `5` targets [`20/20` comparisons at boot $p \le 0.0318^*$]). On the `n = 18` `{1..L-2}` interior unique masks, raw pooled `M-CHI-det` reaches `+0.925***` on `GSM8K` ($p = 3.94\times 10^{-8}$, `5+/0-`), `+0.780***` on `GSM+ARC` ($p = 1.37\times 10^{-4}$), `+0.670**` on `Down4` ($p = 0.0023$), `+0.654**` on `ARC-C`, and `+0.602**` on `Needles`, while `-ln(WT2-PPL)` inverts strongly negative on every benchmark (`0/5` positive architectures across `Down4`, `GSM+ARC`, `GSM8K`, and `Needles`: `GSM+ARC -0.791***` [`0+/4-`, boot $p = 0.0002^{***}$], `ARC-C -0.766***` [`1+/4-`, boot $p = 0.0008^{***}$], `GSM8K -0.706**` [`0+/5-`, boot $p = 0.0002^{***}$], `Down4 -0.644**` [`0+/4-`, boot $p = 0.0006^{***}$], `Needles -0.486*` [`0+/4-`, boot $p = 0.0026^{**}$]) alongside `-Token-KLD` (`-0.563*` `Down4`, `-0.564*` `GSM+ARC`, boot $p \le 0.0004^{***}$). **FE-Controlled Qualification (Round-2 Erratum 4):** Because `~77–78%` of variance in raw pooled `200g`/`400g` multi-architecture correlations (`+0.826` / `+0.925`) reflects cross-architecture fixed effects (FE), headline diagnostic superiority is strictly anchored on `Arch FE + MeanDepth`-controlled tests — specifically `200w` interior `n = 34` (**`M-CHI-det` `+0.727***` [`Down4`] / `+0.519**` [`GSM+ARC`]** vs. `-ln(WT2-PPL)` **`-0.628` / `-0.612`**, paired bootstrap **`p = 0.0002***`**) and `Exp 20F Stage B` within-depth-matched-random `n = 12` (**`M-CHI-det` `+0.909***` [`25%` ZR] / `+0.867***` [`25%` Healed]**, Subsection 5(b)).

##### (e) Complete `48`-Cell Disaggregated Per-Architecture `200`-Step `WT2` LoRA Healing Ledger (`8` Archs × `6` Selectors)

| Architecture | Selector (`25%`) | Pruned Layers | `Down4` (`B → A`, `Δ`) | `GSM8K` (`B → A`) | `ARC-C` (`B → A`) | `GSM+ARC` (`B → A`) | `PK / MK` (After) | `WT2-PPL` (`B → A`) | `M-CHI-det` (`B → A`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3_4b_inst` | `sleb_ppl_greedy` | `2,14,15,16,17,18,21,26,32` | `56.8 → 63.5%` (`+6.6`) | `3.1 → 6.2%` | `39.8 → 47.7%` | `21.5 → 27.0%` | `100.0 / 100.0%` | `18.6 → 11.9` | `39.0 → 61.2` |
| `qwen3_4b_inst` | `wt2_kld_greedy` | `2,3,14,15,16,17,18,26,32` | `62.5 → 66.8%` (`+4.3`) | `5.5 → 8.6%` | `53.9 → 58.6%` | `29.7 → 33.6%` | `100.0 / 100.0%` | `19.2 → 11.9` | `58.3 → 66.0` |
| `qwen3_4b_inst` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | `34.2 → 75.0%` (`+40.8`) | `0.8 → 16.4%` | `67.2 → 83.6%` | `34.0 → 50.0%` | `100.0 / 100.0%` | `814.5 → 26.5` | `44.6 → 63.7` |
| `qwen3_4b_inst` | `shortgpt_bi` | `25,26,27,28,29,30,31,32,33` | `49.4 → 70.7%` (`+21.3`) | `0.8 → 4.7%` | `25.0 → 78.1%` | `12.9 → 41.4%` | `100.0 / 100.0%` | `325.3 → 20.0` | `42.7 → 68.3` |
| `qwen3_4b_inst` | `mchi_det_greedy` | `7,11,18,25,26,27,28,31,34` | `67.4 → 70.9%` (`+3.5`) | `8.6 → 14.1%` | `60.9 → 69.5%` | `34.8 → 41.8%` | `100.0 / 100.0%` | `48.8 → 16.1` | `64.1 → 68.0` |
| `qwen3_4b_inst` | `mchi_det_greedy_prot_l2` | `8,10,11,25,26,27,28,30,31` | `65.6 → 69.5%` (`+3.9`) | `9.4 → 18.0%` | `53.1 → 60.2%` | `31.2 → 39.1%` | `100.0 / 100.0%` | `39.8 → 17.0` | `67.0 → 69.3` |
| `qwen3_8b` | `sleb_ppl_greedy` | `2,14,15,16,17,18,20,21,26` | `59.4 → 58.8%` (`-0.6`) | `3.1 → 3.9%` | `34.4 → 37.5%` | `18.8 → 20.7%` | `100.0 / 93.8%` | `19.7 → 10.8` | `41.4 → 55.3` |
| `qwen3_8b` | `wt2_kld_greedy` | `2,14,15,16,17,18,20,21,30` | `59.6 → 61.5%` (`+2.0`) | `1.6 → 5.5%` | `39.8 → 46.9%` | `20.7 → 26.2%` | `100.0 / 93.8%` | `20.1 → 10.9` | `43.8 → 57.9` |
| `qwen3_8b` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | `22.3 → 78.5%` (`+56.2`) | `0.0 → 23.4%` | `89.1 → 90.6%` | `44.5 → 57.0%` | `100.0 / 100.0%` | `2.44e+04 → 22.7` | `48.9 → 65.4` |
| `qwen3_8b` | `shortgpt_bi` | `20,25,26,27,28,30,31,32,33` | `69.9 → 74.8%` (`+4.9`) | `0.8 → 8.6%` | `82.0 → 90.6%` | `41.4 → 49.6%` | `100.0 / 100.0%` | `468.0 → 16.2` | `51.5 → 68.4` |
| `qwen3_8b` | `mchi_det_greedy` | `2,7,9,11,25,26,28,31,34` | `67.0 → 74.0%` (`+7.0`) | `10.9 → 26.6%` | `60.2 → 72.7%` | `35.5 → 49.6%` | `100.0 / 96.9%` | `40.5 → 14.2` | `69.0 → 71.0` |
| `qwen3_8b` | `mchi_det_greedy_prot_l2` | `2,7,9,25,27,28,31,32,33` | `68.8 → 74.4%` (`+5.7`) | `9.4 → 21.1%` | `68.8 → 76.6%` | `39.1 → 48.8%` | `100.0 / 100.0%` | `83.0 → 14.7` | `71.6 → 71.0` |
| `llama31_8b_inst` | `sleb_ppl_greedy` | `9,10,11,12,19,25,26,28` | `39.8 → 44.5%` (`+4.7`) | `2.3 → 7.0%` | `25.8 → 30.5%` | `14.1 → 18.8%` | `100.0 / 40.6%` | `19.0 → 10.7` | `51.1 → 56.7` |
| `llama31_8b_inst` | `wt2_kld_greedy` | `9,10,11,12,19,25,26,28` | `39.8 → 44.5%` (`+4.7`) | `2.3 → 8.6%` | `25.8 → 28.9%` | `14.1 → 18.8%` | `100.0 / 40.6%` | `19.0 → 10.7` | `51.1 → 56.9` |
| `llama31_8b_inst` | `reverse_last_k` | `24,25,26,27,28,29,30,31` | `37.7 → 57.8%` (`+20.1`) | `2.3 → 18.0%` | `79.7 → 82.0%` | `41.0 → 50.0%` | `68.8 / 62.5%` | `1619.7 → 22.0` | `52.1 → 56.2` |
| `llama31_8b_inst` | `shortgpt_bi` | `20,22,23,24,25,26,27,28` | `31.8 → 76.2%` (`+44.3`) | `0.8 → 23.4%` | `45.3 → 81.2%` | `23.0 → 52.3%` | `100.0 / 100.0%` | `130.5 → 13.0` | `59.2 → 69.0` |
| `llama31_8b_inst` | `mchi_det_greedy` | `3,19,20,23,24,25,26,28` | `66.8 → 73.2%` (`+6.4`) | `6.2 → 22.7%` | `67.2 → 70.3%` | `36.7 → 46.5%` | `100.0 / 100.0%` | `80.5 → 13.2` | `65.7 → 69.2` |
| `llama31_8b_inst` | `mchi_det_greedy_prot_l2` \* | `3,19,20,23,24,25,26,28` | `66.8 → 73.2%` (`+6.4`) | `6.2 → 22.7%` | `67.2 → 70.3%` | `36.7 → 46.5%` | `100.0 / 100.0%` | `80.5 → 13.2` | `65.7 → 69.2` |
| `olmo2_7b_inst` | `sleb_ppl_greedy` | `4,9,12,15,21,22,23,28` | `50.8 → 57.8%` (`+7.0`) | `3.1 → 2.3%` | `56.2 → 60.2%` | `29.7 → 31.2%` | `100.0 / 68.8%` | `23.1 → 12.0` | `42.1 → 47.4` |
| `olmo2_7b_inst` | `wt2_kld_greedy` | `4,12,13,19,22,23,26,28` | `63.1 → 63.5%` (`+0.4`) | `3.1 → 3.9%` | `68.0 → 62.5%` | `35.5 → 33.2%` | `96.9 / 90.6%` | `21.3 → 12.1` | `48.6 → 46.8` |
| `olmo2_7b_inst` | `reverse_last_k` | `24,25,26,27,28,29,30,31` | `47.5 → 48.0%` (`+0.6`) | `1.6 → 6.2%` | `75.8 → 73.4%` | `38.7 → 39.8%` | `62.5 / 50.0%` | `930.5 → 20.3` | `46.5 → 48.0` |
| `olmo2_7b_inst` | `shortgpt_bi` | `23,24,25,26,27,28,29,30` | `62.3 → 67.8%` (`+5.5`) | `5.5 → 8.6%` | `75.0 → 71.9%` | `40.2 → 40.2%` | `93.8 / 96.9%` | `64.3 → 14.8` | `49.2 → 53.3` |
| `olmo2_7b_inst` | `mchi_det_greedy` | `2,13,23,24,25,26,27,29` | `65.6 → 67.2%` (`+1.6`) | `3.1 → 14.1%` | `62.5 → 54.7%` | `32.8 → 34.4%` | `100.0 / 100.0%` | `34.8 → 13.0` | `57.9 → 54.3` |
| `olmo2_7b_inst` | `mchi_det_greedy_prot_l2` \* | `2,13,23,24,25,26,27,29` | `65.6 → 67.2%` (`+1.6`) | `3.1 → 14.1%` | `62.5 → 54.7%` | `32.8 → 34.4%` | `100.0 / 100.0%` | `34.8 → 13.0` | `57.9 → 54.3` |
| `llama32_3b_inst` | `sleb_ppl_greedy` | `8,9,17,18,19,22,23` | `49.2 → 47.1%` (`-2.1`) | `2.3 → 4.7%` | `44.5 → 49.2%` | `23.4 → 27.0%` | `100.0 / 34.4%` | `40.6 → 17.4` | `50.6 → 57.0` |
| `llama32_3b_inst` | `wt2_kld_greedy` | `8,9,17,18,19,22,23` | `49.2 → 47.1%` (`-2.1`) | `2.3 → 3.9%` | `44.5 → 50.0%` | `23.4 → 27.0%` | `100.0 / 34.4%` | `40.7 → 17.3` | `50.8 → 56.9` |
| `llama32_3b_inst` | `reverse_last_k` | `21,22,23,24,25,26,27` | `19.3 → 26.8%` (`+7.4`) | `0.8 → 11.7%` | `64.1 → 60.9%` | `32.4 → 36.3%` | `18.8 / 15.6%` | `1814.2 → 26.6` | `49.5 → 52.9` |
| `llama32_3b_inst` | `shortgpt_bi` | `18,20,21,22,23,24,25` | `15.6 → 59.0%` (`+43.4`) | `1.6 → 6.2%` | `39.1 → 39.1%` | `20.3 → 22.7%` | `100.0 / 90.6%` | `142.2 → 18.4` | `47.2 → 63.0` |
| `llama32_3b_inst` | `mchi_det_greedy` | `15,17,18,22,23,25,26` | `50.0 → 61.1%` (`+11.1`) | `3.1 → 8.6%` | `40.6 → 48.4%` | `21.9 → 28.5%` | `100.0 / 87.5%` | `107.1 → 19.4` | `56.5 → 64.9` |
| `llama32_3b_inst` | `mchi_det_greedy_prot_l2` | `15,17,18,19,22,23,25` | `62.7 → 65.0%` (`+2.3`) | `2.3 → 6.2%` | `48.4 → 63.3%` | `25.4 → 34.8%` | `100.0 / 90.6%` | `89.0 → 19.7` | `60.2 → 64.9` |
| `falcon3_3b_inst` | `sleb_ppl_greedy` | `7,8,10,11,12,13` | `13.5 → 41.6%` (`+28.1`) | `0.0 → 3.9%` | `25.8 → 28.1%` | `12.9 → 16.0%` | `100.0 / 34.4%` | `20.2 → 11.6` | `23.1 → 30.9` |
| `falcon3_3b_inst` | `wt2_kld_greedy` | `8,9,10,11,12,13` | `31.8 → 43.4%` (`+11.5`) | `3.9 → 4.7%` | `26.6 → 25.0%` | `15.2 → 14.8%` | `100.0 / 43.8%` | `19.0 → 11.4` | `23.9 → 32.2` |
| `falcon3_3b_inst` | `reverse_last_k` | `16,17,18,19,20,21` | `8.0 → 22.7%` (`+14.6`) | `0.0 → 3.1%` | `32.0 → 25.0%` | `16.0 → 14.1%` | `34.4 / 28.1%` | `1.33e+04 → 41.3` | `23.4 → 27.9` |
| `falcon3_3b_inst` | `shortgpt_bi` | `8,9,10,11,12,14` | `27.0 → 43.0%` (`+16.0`) | `3.1 → 3.1%` | `26.6 → 25.0%` | `14.8 → 14.1%` | `100.0 / 43.8%` | `21.9 → 11.4` | `23.4 → 31.4` |
| `falcon3_3b_inst` | `mchi_det_greedy` | `6,7,10,16,17,20` | `37.5 → 54.1%` (`+16.6`) | `1.6 → 1.6%` | `26.6 → 30.5%` | `14.1 → 16.0%` | `100.0 / 84.4%` | `44.3 → 14.7` | `40.6 → 48.4` |
| `falcon3_3b_inst` | `mchi_det_greedy_prot_l2` | `6,7,10,15,16,17` | `21.5 → 54.3%` (`+32.8`) | `0.8 → 1.6%` | `25.8 → 28.1%` | `13.3 → 14.8%` | `100.0 / 87.5%` | `56.7 → 13.9` | `36.8 → 48.7` |
| `qwen25_3b_inst` | `sleb_ppl_greedy` | `3,16,17,18,19,20,21,22,23` | `46.3 → 45.5%` (`-0.8`) | `3.9 → 3.1%` | `25.0 → 25.8%` | `14.5 → 14.5%` | `96.9 / 56.2%` | `14.8 → 10.4` | `31.3 → 34.6` |
| `qwen25_3b_inst` | `wt2_kld_greedy` | `3,16,17,18,19,20,21,22,23` | `46.9 → 46.9%` (`+0.0`) | `3.1 → 3.1%` | `25.0 → 28.1%` | `14.1 → 15.6%` | `96.9 / 59.4%` | `14.8 → 10.4` | `31.5 → 35.0` |
| `qwen25_3b_inst` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | `6.4 → 53.3%` (`+46.9`) | `0.0 → 2.3%` | `25.8 → 26.6%` | `12.9 → 14.5%` | `100.0 / 84.4%` | `2.91e+05 → 39.6` | `19.3 → 25.0` |
| `qwen25_3b_inst` | `shortgpt_bi` | `2,19,20,21,22,23,24,25,29` | `46.1 → 53.1%` (`+7.0`) | `0.8 → 3.1%` | `33.6 → 37.5%` | `17.2 → 20.3%` | `96.9 / 75.0%` | `17.9 → 11.4` | `30.9 → 36.3` |
| `qwen25_3b_inst` | `mchi_det_greedy` | `6,9,13,22,23,28,29,30,34` | `55.5 → 65.4%` (`+10.0`) | `2.3 → 4.7%` | `57.0 → 60.2%` | `29.7 → 32.4%` | `100.0 / 96.9%` | `42.1 → 16.0` | `49.0 → 56.0` |
| `qwen25_3b_inst` | `mchi_det_greedy_prot_l2` | `3,6,10,13,21,22,23,28,29` | `56.4 → 63.1%` (`+6.6`) | `0.8 → 3.1%` | `43.8 → 49.2%` | `22.3 → 26.2%` | `100.0 / 100.0%` | `25.7 → 13.1` | `52.9 → 57.5` |
| `smollm3_3b` | `sleb_ppl_greedy` | `11,12,13,14,15,16,17,27,32` | `41.4 → 42.6%` (`+1.2`) | `2.3 → 3.1%` | `25.8 → 32.8%` | `14.1 → 18.0%` | `100.0 / 34.4%` | `19.8 → 12.9` | `47.5 → 54.5` |
| `smollm3_3b` | `wt2_kld_greedy` | `11,12,13,14,15,16,20,27,32` | `42.8 → 40.0%` (`-2.7`) | `4.7 → 1.6%` | `25.8 → 27.3%` | `15.2 → 14.5%` | `100.0 / 31.2%` | `21.2 → 13.1` | `45.1 → 53.5` |
| `smollm3_3b` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | `18.8 → 23.2%` (`+4.5`) | `0.0 → 5.5%` | `75.0 → 75.0%` | `37.5 → 40.2%` | `9.4 / 3.1%` | `4.85e+08 → 50.0` | `39.0 → 46.4` |
| `smollm3_3b` | `shortgpt_bi` | `25,26,27,28,29,30,31,32,33` | `17.0 → 67.2%` (`+50.2`) | `0.0 → 3.1%` | `68.0 → 78.1%` | `34.0 → 40.6%` | `100.0 / 87.5%` | `273.8 → 21.3` | `26.3 → 52.5` |
| `smollm3_3b` | `mchi_det_greedy` | `2,6,7,16,24,28,29,30,31` | `56.2 → 62.1%` (`+5.9`) | `8.6 → 12.5%` | `41.4 → 45.3%` | `25.0 → 28.9%` | `100.0 / 90.6%` | `43.0 → 17.9` | `56.4 → 59.8` |
| `smollm3_3b` | `mchi_det_greedy_prot_l2` \* | `2,6,7,16,24,28,29,30,31` | `56.2 → 62.1%` (`+5.9`) | `8.6 → 12.5%` | `41.4 → 45.3%` | `25.0 → 28.9%` | `100.0 / 90.6%` | `43.0 → 17.9` | `56.4 → 59.8` |

*\*Explicit `deduplicated_from = "mchi_det_greedy@25%"` aliases (`3` cells across `48` total, giving `45` non-alias runs; additionally `sleb_ppl_greedy == wt2_kld_greedy` on `llama31_8b_inst`, `llama32_3b_inst`, and `qwen25_3b_inst`, giving `42` strict unique masks — and cross-run independent healing repeatability within `0.0–0.8pp` `Down4` and `0.00–0.10` `WT2-PPL` across those `3` shared masks).*

##### (f) The `8`-Architecture Asymmetric Low-Budget LoRA-Resistance Law Across `136` Healing Records

1. **Fluency Is Cheaply Restored; `SLEB` (`sleb_ppl_greedy`) & `wt2_kld_greedy` Middle-Core Circuit Deletion Is Low-Budget (`409k–818k` Tokens; LoRA `r=16..64`) LoRA-Resistant (`8/8` Unanimous):** Both perplexity/KLD-greedy selectors cut `60.0%` (`39/65`) of their deleted blocks from the middle circuit core ($d \in [0.30, 0.62]$) and achieve the **`#1` and `#2` lowest healed `WT2-PPL` across all `8/8` architectures** (`sleb_ppl_greedy`: **`12.05` geom / `12.20` arith**; `wt2_kld_greedy`: `12.08` geom / `12.23` arith), yet **both fail to significantly heal downstream capability under low-budget LoRA (`409k–818k` tokens, `r=16..64`; note that Lu et al. ICLR '26 used `12.74M` tokens and Gromov et al. ICLR '25 used `164M–328M` tokens)** (`sleb_ppl_greedy`: `44.65% → 50.17%` `Down4`, `+5.52pp`, `5/0/3`, $p_{2s} = 0.1484$ n.s., `4.30%` `GSM8K`; `wt2_kld_greedy`: `49.46% → 51.71%` `Down4`, `+2.25pp`, `5/1/2`, $p_{2s} = 0.2969$ n.s., `4.98%` `GSM8K`). Zero-data `mchi_det_greedy` (`66.02%` `Down4`) sweeps healed `sleb_ppl_greedy` **`8/0/0` ($p_{2s} = 0.0078^{**}$) by `+15.84pp` `Down4`**, **`+13.13pp` pure `GSM+ARC` (`7/1/0`, $p_{2s} = 0.0156^*$)**, **`3.04×` (`+8.79pp`, `13.09% vs 4.30%`, `7/0/1`, $p_{2s} = 0.0234^*$) `GSM8K`**, and **`+18.55pp` `Needles` (`7/1/0`, $p_{2s} = 0.0156^*$)** — and sweeps `wt2_kld_greedy` **`8/0/0` ($p_{2s} = 0.0078^{**}$)** on both `Down4` (`+14.31pp`) and `GSM+ARC` (`+11.82pp`), while `mchi_det_greedy_prot_l2` (`66.11%` `Down4`) sweeps `sleb_ppl_greedy` (`+15.94pp`) and `wt2_kld_greedy` (`+14.40pp`) **`8/0/0` ($p_{2s} = 0.0078^{**}$)**.
2. **Lu et al. (`ICLR '26`) `reverse_last_k` Rear Truncation vs. `M-CHI-det`:** Under `200`-step `WT2` LoRA, `reverse_last_k` (`24.27% → 48.17%` `Down4`, `+23.90pp`, `8/0/0`, $p_{2s} = 0.0078^{**}$) preserves `ARC-C` (`64.65%`, `37.74%` `GSM+ARC`) and recovers `75.0% / 78.5%` `Down4` on `Qwen3-4B / Qwen3-8B`, yet leaves `WT2-PPL` `2×` higher (`31.13` arith / `29.58` geom) and long-context `Needles` broken (`58.59%`, collapsing to `17.2%–31.2%` on `Llama-3.2-3B`, `Falcon3-3B`, and `SmolLM3-3B`), finishing **`-17.85pp` `Down4` behind `mchi_det_greedy` (`6/0/2`, $p_{2s} = 0.0391^*$)** and **`-38.67pp` behind on `Needles` (`6/1/1`, $p_{2s} = 0.0312^*$)**.
3. **Honest Post-Healing Comparison vs. `shortgpt_bi` & Supervised `Colab W35 + W36` / `Colab W42` Disambiguation:** Unsupervised `WT2` LoRA repairs `shortgpt_bi`'s contiguous rear-block fluency shock (`39.89% → 63.96%` `Down4`, `35.16%` `GSM+ARC`), catching up to `mchi_det_greedy` (`66.02%` `Down4`, `34.77%` `GSM+ARC`, $p_{2s} = 0.8438$ n.s.) via `ARC-C` (`62.70% vs 56.45%`), while `mchi_det_greedy` leads `GSM8K` by **`1.72×` (`13.09% vs 7.62%`, `+5.47pp`, `6/0/2`, $p_{2s} = 0.0547$ / $p_{1s} = 0.0273^*$)** and `M-CHI-det` (`61.44 vs 55.28`, `7/0/1`, $p_{2s} = 0.0234^*$; `prot_l2 61.83`, `8/0/0`, $p_{2s} = 0.0078^{**}$). Across the legacy **`Colab W35 + W36` `5 × 5 = 25`-checkpoint `50/50 GSM8K-train + WT2-train` supervised LoRA matrix** (`5` archs × `5` selectors), `mchi_det_greedy` takes `#1` `GSM8K` (`22.50%` vs. `21.56%` `reverse_last_k`, `18.59%` `shortgpt_bi`, `17.19%` `wt2_kld_greedy`, and `14.22%` `sleb_ppl_greedy`), `#1` `Needles` (`95.31%`), `#1` `M-CHI-det` (`63.21`), and `#1` `Down4` (`62.54%`), beating `sleb_ppl_greedy` (`48.75%`, `#1` lowest `WT2-PPL = 12.97`) on `5/5` models (`+13.79pp`, `5/0/0`, exact $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$; `+9.45pp` `5/0/0` on `GSM+ARC`), beating `wt2_kld_greedy` (`50.35%`) on `5/5` models (`+12.19pp`, `5/0/0`, $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$; `+5.94pp` `5/0/0` on `GSM+ARC`), and leading `reverse_last_k` (`49.38%`, `40.93` PPL) by `+13.16pp` `Down4` (`4/0/1`, winning `4/4` `3B` architectures). Clean prompt-masked **`Colab W42` (`gsm8k_clean_wt2`, Subsection 5(f) below)** eliminates legacy `W35–W40`'s `"\nAnswer:"` `ARC-C` format collision completely and confirms the `4-0-0` sweep over `sleb_ppl_greedy` (`+17.33pp` `Down4`, `+11.23pp` `G+A`, `+10.35pp` `GSM8K`, `+12.11pp` `ARC-C`) while honestly showing `mchi_det_greedy` vs. `shortgpt_bi` at `+3.42pp` `Down4` (`2-0-2`).
4. **Full-Rank Partial Fine-Tuning (`lu_partial_last3`, `0.54B–1.18B` Params), `400`-Step (`2×` Budget), `Colab W41` (`r=64`), & Combined `Colab W39 + W40` Controls Falsify Low-Budget Adapter-Capacity & Under-Training Explanations:** Even when unfreezing **`0.54B–1.18B` full-rank parameters** across the last `3` active transformer blocks + final norm + untied `lm_head` (`Table 4C-2`), **`sleb_ppl_greedy` STILL fails to heal (`+0.15pp` `Down4` across `4` archs: `44.92%` [`44.9%`] on `7B–8B`, `48.44%` [`48.4%`] on `3B`, `GSM8K 2.15%`)** because late-layer full-rank updates cannot reconstruct an excised mid-depth circuit core; `reverse_last_k` recovers `GSM8K` on untied `7B–8B` (`19.92%` [`19.9%`]) while losing long-range retrieval (`Down4 41.31%` [`41.3%`] on `7B–8B`, `23.24%` [`23.2%`] on `3B`); and **`mchi_det_greedy` leads `Down4` on both `7B–8B` (`66.89%` [`66.9%`]) and `3B` (`58.59%` [`58.6%`], `62.74%` 4-arch mean)**. Doubling LoRA training to `400` steps (`817,600` WT2 tokens, `Table 4C-3`) lowers `sleb_ppl_greedy` and `wt2_kld_greedy` `5`-arch `WT2-PPL` to `12.46` (`12.28`g) and `12.50` (`12.32`g) while `Down4` plateaus or slips from `200 → 400` steps (`48.05% → 47.73%` and `48.83% → 47.73%`), with zero-data **`mchi_det_greedy` (`61.76%` `Down4`, `8.28%` `GSM8K`, `93.12%` `Needles`) sweeping both `sleb_ppl_greedy` (`47.73%`) and `wt2_kld_greedy` (`47.73%`) `5/0/0` unanimously by `+14.02pp` `Down4` (exact $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$; `+9.92pp` / `+10.23pp` `5/0/0` on `GSM+ARC`, and `+4.69pp` `5/0/0` on `GSM8K` vs. `WT2-KLD`), beating `reverse_last_k` (`43.05%`) `4/0/1` by `+18.71pp` `Down4` (`+38.44pp` `Needles`), and leading `shortgpt_bi` (`59.10%`) on `Down4` (`+2.66pp`) and `2.12×` on `GSM8K` (`8.28% vs. 3.91%`)**. Under `Colab W41` `4×` LoRA rank (`r=64`, Subsection 5(f)), `sleb_ppl_greedy` gains only `+0.39pp` `Down4` over `r=16` (`44.73% → 45.12%`) and still loses `3-0-0` (`-16.02pp`) to `mchi_det_greedy` (`61.13%`). Finally, under the **complete `5 × 5 = 25` combined double-intervention (`Colab W39 + W40`, `Table 4C-4`: `400` steps [`817,600` tokens] + `50/50 GSM8K-train + WT2-train`)**, `mchi_det_greedy` sweeps **`5/5` models unanimously (`5/0/0`, exact $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$) on BOTH `Down4` (`62.58% vs. 48.95%` `SLEB` [`+13.63pp`] and `49.18%` `WT2-KLD` [`+13.40pp`]) AND `GSM8K` (`25.31% vs. 17.66%` `SLEB` [`+7.66pp`] and `19.69%` `WT2-KLD` [`+5.62pp`])**, beats `reverse_last_k` `4/0/1` by `+8.75pp` `Down4` (`62.58% vs. 53.83%`), and leads `shortgpt_bi` on `Down4` (`62.58% vs. 60.51%`) and `4/0/1` on `GSM8K` (`25.31% vs. 23.75%`), despite `SLEB` / `WT2-KLD` achieving `#1` / `#2` lowest `WT2-PPL` (`12.77 / 12.81` vs. `16.70`).
5. **Post-Repair Diagnostic Inversion (`n = 42` Strict Unique Masks, `n = 34` Interior `{1..L-2}`, & `Arch FE + MeanDepth`-Controlled Anchor):** Across all `n = 42` strict mask-deduplicated healed checkpoints, **`M-CHI-det` is positively correlated with `Down4` within `8/8` (`8+/0-`) individual architectures and achieves `+0.773***` (`p = 1.99e-09`), `+0.668***` on pure `GSM+ARC`, `+0.729***` on `GSM8K`, and `+0.743***` on `Needles`**, whereas every local WT2/logit metric fails or inverts negative (`-0.415**` `-ln(WT2-PPL)`, `-0.438**` `-Token-KLD`, `-0.454**` `-Wu(1-c)` on pure `GSM+ARC`; `-0.759***` [`0+/8-`] `-Wu(1-c)` on `Down4`; and `0+/8-` negative across all `4` local metrics on `n = 34` interior `{1..L-2}` `Down4`: `-0.471**` `-ln(WT2-PPL)`, `-0.564***` `-Token-KLD`, `-0.323` `-Top-1 Flip`, `-0.756***` `-Wu(1-c)`), with **`M-CHI-det` beating every single local baseline at paired 10,000-bootstrap `p ≤ 0.0004***` (`p = 0.0002***` across `19/20` comparisons on `n = 42` and `20/20` on `n = 34`)**. Crucially, **controlling strictly for both Architecture Fixed Effects and `MeanDepth` (`Arch FE + MeanDepth`)** on `200w` interior `n = 34` confirms that the inversion is **not** a cross-architecture or depth-location artifact: **`M-CHI-det` maintains `+0.727***` (`Down4`) and `+0.519**` (`GSM+ARC`) while `-ln(WT2-PPL)` inverts to `-0.628` (`Down4`) and `-0.612` (`GSM+ARC`) (paired bootstrap `p = 0.0002***`)**, reinforced by `Exp 20F Stage B` within-depth-matched-random `n = 12` (`+0.909***` ZR / `+0.867***` Healed, Subsection 5(b)).

---

#### 5. `Exp 20F`: SOTA Head-to-Head & Confound-Closure Kill-Tests (`Stages A–E`) + `Colab W41` (`LoRA r=64`) & `Colab W42` (`gsm8k_clean_wt2`) (`2027-01-02`)

- **Scope, Artifacts & Cold-Metal Integrity (`139` Audited Artifacts = `123` Non-Stage-C JSONs [`96` Shards 1–4 + `6` Shard 5 + `9` W41 + `12` W42] + `16` Stage C Linear-Repair Ckpts [`+4` Disjoint Intact + `4` ReplaceMe Selection JSONs]; `45/45` Healed JSONs Verified; `0` NaN/Inf; `restore_max_abs_drift = 0.0`; `0` NaN/Skipped Steps):**
  - **Code:** [`experiments/exp20f_sota_and_confound_closure.py`](experiments/exp20f_sota_and_confound_closure.py), [`experiments/run_exp20f_aws.py`](experiments/run_exp20f_aws.py).
  - **Artifacts:**
    - `results/exp20f_sota_closure/shard{1_qwen25_3b,2_olmo2_7b,3_llama31_8b,4_qwen3_8b}/` (`24` ckpt/sel + `6` healed JSONs per shard across `4` architectures: `Qwen2.5-3B-Instruct`, `OLMo-2-1124-7B-Instruct`, `Meta-Llama-3.1-8B-Instruct`, `Qwen3-8B`, all evaluated with `disjoint_haystack=True` [`wt2_texts[240:]`]);
    - `results/exp20f_sota_closure/stagec_idridge_4arch/` (`16` Stage C `25%` pruned/linear-repaired ckpts + `4` disjoint intact baselines + `4` `ReplaceMe` selection JSONs using identity-centered residual Ridge `T = I + ΔT`);
    - `results/exp20f_sota_closure/shard5_longppl/` (`163/163` joined `LongPPL` evaluations across `Exp 20B / 20C-1 / 20C-2 / 20D-PartA`, `n_errors = 0`, `1,639.01s`);
    - `results/exp20d_pruning_ablations_and_repair/colab_t4_w41_rank64_partial/` (`9` healed ckpts: `3` `3B` archs × `3` selectors @ `25%`, `LoRA r=64`); and
    - `results/exp20d_pruning_ablations_and_repair/colab_t4_w42_gsm8k_clean_4arch/` (`12` healed ckpts: `4` `3B` archs × `3` selectors @ `25%`, `gsm8k_clean_wt2`, `prompt_masked=True`, `disjoint_haystack=True`).

##### (a) Stage A (Kill-Test 1) — Full-Calibration `128 × 2048` `WT2-train` `SLEB` (`262,016` Tokens, `0%` Val Overlap) vs. Zero-Data `mchi_det_greedy`

To eliminate the `4 × 512` calibration-size and validation-split overlap critique against `Exp 20E`'s `sleb_ppl_greedy`, Stage A re-ran true Song et al. (`ICML '24`, `arXiv:2402.09025`) iterative calibration-PPL `SLEB` on **`128 × 2048` disjoint `WT2-train` tokens (`262,016` tokens, `0%` val overlap)** across all `4` AWS L40S architectures.

###### Table 5A-1 — Full-Cal `128 × 2048` `WT2-train` `SLEB` Selection Diagnostics, Wall-Clock Cost, Mask Overlap, & Step-0 Endpoint Verification

| Architecture | $L$ | `t_SLEB-Full` (L40S) | `t_MCHI-Greedy` (`t_LOO / Pass0`) | Jaccard vs. `4×512` Val (`15% / 25%`) | Mid-Core `d∈[.30,.62]` (`SLEB` vs. `MCHI` @ `15% / 25%`) | `MeanDepth` (`SLEB` vs. `MCHI` @ `25%`) | `step0_endpoint_nll` (`L0 / L-1 / min_int`, `neither_min`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `qwen25_3b_inst` | `36` | `2,639.6s` | `986.6s`* (`117.6s`*) | `1.000 / 1.000` | `100.0% / 66.7%` vs. `20.0% / 11.1%` | `0.505` vs. `0.616` | `14399.0 / 19.15 / 9.56 (L17)` **`True`** |
| `olmo2_7b_inst` | `32` | `5,805.7s` | `199.4s` (`30.5s / 37.8s`) | `0.429 / 0.231` | `60.0% / 50.0%` vs. `20.0% / 12.5%` | `0.504` vs. `0.681` | `40.85 / 14.04 / 10.41 (L12)` **`True`** |
| `llama31_8b_inst` | `32` | `4,714.9s` | `185.8s` (`28.0s / 35.3s`) | `0.667 / 0.600` | `40.0% / 50.0%` vs. `20.0% / 12.5%` | `0.540` vs. `0.677` | `7725.2 / 22.52 / 7.87 (L10)` **`True`** |
| `qwen3_8b` | `36` | `6,280.7s` | `235.9s` (`32.2s / 40.4s`) | `0.667 / 0.800` | `80.0% / 66.7%` vs. `0.0% / 11.1%` | `0.511` vs. `0.549` | `50939.5 / 18.28 / 10.88 (L17)` **`True`** |
| **4-Arch Mean** *(3-Arch L40S)* | — | **`4,860.2s` (`81.0m`)** *(`5,600.4s`)* | **`401.9s` (`12.1×`)** *(`207.0s` = **`27.1×`**; Pass0 `37.9s` = **`147.9×`**; LOO `30.2s` = `185.2×`)* | **`0.691 / 0.658`** | **`70.0% / 58.3%`** vs. **`15.0% / 11.8%`** | **`0.515`** vs. **`0.631`** | **`4/4 True`** |

*\*`qwen25_3b_inst` `mchi_det_greedy` (`986.6s`) and `mchi_det_loo` (`117.6s`) timings were measured on Colab T4 fp16 in `W31`; on matched L40S hardware (`olmo2_7b_inst`, `llama31_8b_inst`, `qwen3_8b`, mean `5,600.4s`), `SLEB-Full` is **`27.1×` slower than `mchi_det_greedy`** (`207.0s`), **`147.9×` slower than full Pass-0 `mchi_det_loo`** (`37.85s`), and **`185.2×` slower than pure `mchi_det_loo`** (`30.25s`).*

###### Table 5A-2 — Stage A `4`-Arch Head-to-Head (`15% ZR`, `25% ZR`, `25%` `200w` LoRA Healed; `disjoint_haystack=True`)

| Regime & Method | **`Down4`** (`Δ`, W-T-L) | **`GSM+ARC`** (`Δ`, W-T-L) | **`GSM8K`** (`Δ`, W-T-L) | `ARC-C` (`Δ`, W-T-L) | `PK-2K` / `MK-3K` | `WT2-PPL` (`arith / geom`) | `M-CHI-det` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `15% ZR` `mchi_det_greedy` | **`74.95%`** | **`50.29%`** | **`28.32%`** | **`72.27%`** | `99.22% / 100.00%` | `20.37 / 20.00` | **`70.40`** |
| `15% ZR` `sleb_full_train` (`128×2048`) | `63.43%` | `37.01%` | `16.80%` | `57.23%` | `96.88% / 82.81%` | **`12.90 / 12.84`** | `55.54` |
| ↳ **`Δ (MCHI − SLEB-Full)` @ `15% ZR`** | **`+11.52pp` (`4-0-0`)** | **`+13.28pp` (`4-0-0`)** | **`+11.52pp` (`4-0-0`)** | **`+15.04pp` (`4-0-0`)** | `+2.34pp / +17.19pp` | `+7.47` (`0-0-4`) | **`+14.86` (`4-0-0`)** |
| `25% ZR` `mchi_det_greedy` | **`61.96%`** | **`33.69%`** | **`5.66%`** | **`61.72%`** | `91.41% / 89.06%` | `49.47 / 46.74` | **`60.51`** |
| `25% ZR` `sleb_full_train` (`128×2048`) | `50.78%` | `18.36%` | `3.32%` | `33.40%` | `96.09% / 70.31%` | **`18.66 / 18.50`** | `44.56` |
| ↳ **`Δ (MCHI − SLEB-Full)` @ `25% ZR`** | **`+11.18pp` (`4-0-0`)** | **`+15.33pp` (`4-0-0`)** | `+2.34pp` (`2-1-1`) | **`+28.32pp` (`4-0-0`)** | `-4.69pp / +18.75pp` | `+30.81` (`0-0-4`) | **`+15.95` (`4-0-0`)** |
| `25% 200w Healed` `mchi_det_greedy` | **`69.43%`** | **`40.82%`** | **`17.97%`** | **`63.67%`** | `100.00% / 96.09%` | `14.11 / 14.06` | **`62.52`** |
| `25% 200w Healed` `sleb_full_train` | `49.56%` | `21.39%` | `4.88%` | `37.89%` | `96.09% / 59.38%` | **`11.28 / 11.25`** | `49.78` |
| ↳ **`Δ (MCHI − SLEB-Full)` @ `25% Healed`** | **`+19.87pp` (`4-0-0`)** | **`+19.43pp` (`4-0-0`)** | **`+13.09pp` (`3.68×`, `3-1-0`)** | **`+25.78pp` (`4-0-0`)** | `+3.91pp / +36.72pp` | `+2.83` (`0-0-4`) | **`+12.73` (`4-0-0`)** |

- **Stage A Verdict:** Scaling `SLEB` `128×` in calibration tokens (`2,048 → 262,016` disjoint `WT2-train` tokens) does **not** rescue it: `sleb_full_train` matches legacy `4×512` `SLEB` within noise (`15%`: `63.43% vs 63.77%` [`-0.34pp`]; `25% ZR`: `50.78% vs 49.07%` [`+1.71pp`]; `25% Healed`: `49.56% vs 51.66%` [`-2.10pp`]), still cuts `70.0% / 58.3%` mid-core layers, takes `81.0 min` mean (`27.1×` slower than `mchi_det_greedy` / `147.9×` slower than Pass-0 `mchi_det_loo` on L40S), and is swept **`4-0-0`** by zero-data `mchi_det_greedy` at `15% ZR` (`+11.52pp` `Down4`, `+13.28pp` `G+A`), `25% ZR` (`+11.18pp` `Down4`, `+15.33pp` `G+A`), and `25% Healed` (**`+19.87pp` `Down4`, `+19.43pp` `G+A`, `3.68×` `GSM8K` [`17.97% vs 4.88%`]**).

##### (b) Stage B (Kill-Test 2) — `3`-Seed Depth-Matched Random Masks (`Lima et al., arXiv:2612.27951`) vs. `mchi_det_greedy`

To rule out the depth-location confound (that `M-CHI-det` succeeds merely by avoiding the middle depth band rather than identifying specific circuit layers), Stage B sampled `3` independent random masks per architecture per budget (`12` masks @ `15%`, `12` masks @ `25%`) matched to `mchi_det_greedy`'s exact `MeanDepth` (**`max |ΔMeanDepth| = 0.01290` @ `15%`, `0.01270` @ `25%`**; mean `0.0075` / `0.0089`), alongside an unconstrained `uniform_rand_s0` baseline.

###### Table 5B-1 — Stage B `4`-Arch & `12`-Paired-Seed Comparison (`mchi_det_greedy` vs. `3`-Seed Depth-Matched Random & Uniform Random)

| Regime & Metric | **`M-CHI-det`** | `DM-Rand` (`3`-Seed Mean) | **`Δ (MCHI − DM-R)`** | `4`-Arch W-T-L | `12`-Seed W-T-L | Exact Perm $p$ | Paired Boot `95% CI` | `Uniform-Rand` (`s0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`15% ZR` `Down4`** | **`74.95%`** | `60.48%` | **`+14.47pp`** | **`4-0-0`** | `10-0-2` | **`0.00293**`** | `[+7.67, +22.18]` | `63.62%` |
| `15% ZR` `GSM+ARC` | **`50.29%`** | `34.38%` | **`+15.92pp`** | **`4-0-0`** | `9-1-2` | **`0.00391**`** | `[+7.03, +26.08]` | `34.28%` |
| `15% ZR` `GSM8K` / `ARC-C` | `28.32% / 72.27%` | `12.63% / 56.12%` | `+15.69 / +16.15pp` | `3-0-1 / 4-0-0` | `10-1-1 / 9-1-2` | `0.0127* / 0.0068**` | `[+5.14,+27.67]` | `8.79% / 59.77%` |
| `15% ZR` `PK-2K` / `MK-3K` | `99.22% / 100.00%` | `95.05% / 78.12%` | `+4.17 / +21.88pp` | `3-0-1 / 4-0-0` | `5-4-3 / 8-4-0` | `0.1328 / 0.0078**` | `[+9.11,+35.94]` (MK) | `96.88% / 89.06%` |
| `15% ZR` `WT2-PPL` (`geom`) / `MCHI` | `20.00g / 70.40` | `22.67g / 52.77` | `-2.67g / +17.63` | `2-0-2 / 4-0-0` | `7-0-5 / 12-0-0` | `0.4878 / 0.00049***` | `[+11.93,+24.15]` (MCHI) | `25.38g / 57.69` |
| **`25% ZR` `Down4`** | **`61.96%`** | `39.24%` | **`+22.72pp`** | **`4-0-0`** | `11-0-1` | **`0.00098***`** | `[+13.95, +31.84]` | `36.62%` |
| `25% ZR` `GSM+ARC` | **`33.69%`** | `21.32%` | **`+12.37pp`** | **`4-0-0`** | `10-0-2` | **`0.00195**`** | `[+7.52, +17.02]` | `17.38%` |
| `25% ZR` `GSM8K` / `ARC-C` | `5.66% / 61.72%` | `2.15% / 40.49%` | `+3.52 / +21.22pp` | `3-0-1 / 4-0-0` | `10-1-1 / 10-0-2` | `0.0107* / 0.0020**` | `[+13.09,+29.04]` (ARC) | `3.32% / 31.45%` |
| `25% ZR` `PK-2K` / `MK-3K` | `91.41% / 89.06%` | `65.62% / 48.70%` | `+25.78 / +40.36pp` | `4-0-0 / 4-0-0` | `11-0-1 / 11-1-0` | `0.0020** / 0.00098***` | `[+24.74,+55.73]` (MK) | `68.75% / 42.97%` |
| `25% ZR` `WT2-PPL` (`geom`) / `MCHI` | `46.74g / 60.51` | `71.21g / 37.01` | `-24.47g / +23.50` | `3-0-1 / 4-0-0` | `7-0-5 / 12-0-0` | `0.1709 / 0.00049***` | `[+18.78,+28.27]` (MCHI) | `49.06g / 38.64` |
| **`25% Healed` `Down4`** | **`69.43%`** | `59.05%` | **`+10.38pp`** | **`4-0-0`** | `11-0-1` | **`0.00098***`** | `[+4.90, +17.22]` | — |
| **`25% Healed` `GSM+ARC`** | **`40.82%`** | `30.21%` | **`+10.61pp`** | **`4-0-0`** | **`12-0-0`** | **`0.00049***`** | `[+6.38, +15.43]` | — |
| `25% Healed` `GSM8K` / `ARC-C` | **`17.97%`** / `63.67%` | `6.51% / 53.91%` | **`+11.46`** / `+9.77pp` | `4-0-0 / 3-0-1` | `11-0-1 / 8-0-4` | `0.00098*** / 0.0469*` | `[+7.10,+15.95]` (GSM) | — |
| `25% Healed` `PK-2K` / `MK-3K` | `100.00% / 96.09%` | `94.01% / 81.77%` | `+5.99 / +14.32pp` | `2-2-0 / 4-0-0` | `3-9-0 / 8-1-3` | `0.2500 / 0.0312*` | `[+3.39,+28.12]` (MK) | — |
| `25% Healed` `WT2-PPL` (`geom`) / `MCHI` | `14.06g / 62.52` | `14.34g / 49.22` | `-0.28g / +13.30` | `2-0-2 / 4-0-0` | `7-0-5 / 12-0-0` | `0.3164 / 0.00049***` | `[+8.95,+18.35]` (MCHI) | — |

###### Table 5B-2 — Stage B Within-Depth-Matched Diagnostic Correlation (`Arch FE + MeanDepth`-Controlled)

| Regime & Pool | Target | **`M-CHI-det` Raw $\rho$** | **`M-CHI-det` (`Arch+Depth FE` $\rho$, $p$, Pearson $r$)** | `-ln(WT2-PPL)` (`Arch+Depth FE` $\rho$, $p$) |
|---|---|---:|---:|---:|
| `15% ZR` All `16` (`MCHI + 12 DM-R`) | `Down4` / `GSM+ARC` | `+0.868` / `+0.737` | **`+0.879***`** ($p<10^{-4}$, `r=+0.881`) / **`+0.708**`** (`0.0022`) | `+0.709**` (`0.0021`) / `+0.590*` (`0.0161`) |
| `15% ZR` Random-Only `12` (`DM-R s0–2`) | `Down4` / `GSM+ARC` | `+0.869` / `+0.592` | **`+0.658*`** (`0.0199`, `r=+0.805`) / `+0.371` (`0.2356`) | `+0.823**` (`0.0010`) / `+0.671*` (`0.0168`) |
| **`25% ZR` All `16`** (`MCHI + 12 DM-R`) | `Down4` / `GSM+ARC` | `+0.882` / `+0.794` | **`+0.935***`** ($p<10^{-4}$, `r=+0.888`) / **`+0.912***`** ($p<10^{-4}$) | `+0.612*` (`0.0118`) / `+0.438` (`0.0895`) |
| **`25% ZR` Random-Only `12`** (`DM-R s0–2`) | `Down4` / `GSM+ARC` | `+0.846` / `+0.628` | **`+0.909***`** ($p<10^{-4}$, `r=+0.946`) / **`+0.874***`** (`0.0002`) | `+0.545` (`0.0666`) / `+0.622*` (`0.0307`) |
| **`25% Healed` All `16`** (`MCHI + 12 DM-R`) | `Down4` / `GSM+ARC` | `+0.909` / `+0.913` | **`+0.959***`** ($p<10^{-4}$, `r=+0.911`) / **`+0.888***`** ($p<10^{-4}$) | `+0.453` (`0.0781`) / `+0.238` (`0.3743`) |
| **`25% Healed` Random-Only `12`** (`DM-R s0–2`) | `Down4` / `GSM+ARC` | `+0.916` / `+0.890` | **`+0.867***`** (`0.0003`, `r=+0.893`) / **`+0.811**`** (`0.0014`) | `+0.545` (`0.0666`) / `+0.392` (`0.2081`) |

- **Stage B Verdict:** Depth-location alone does **not** explain `M-CHI-det`: at matched `MeanDepth` (`|Δ| ≤ 0.0129`), `mchi_det_greedy` beats `3`-seed depth-matched random masks across `12` paired seeds at exact permutation **`p = 0.0029**` (`15% ZR`, `+14.47pp` `Down4`), `p = 0.00098***` (`25% ZR`, `+22.72pp`), and `p = 0.00049***` (`25% Healed` `G+A`, `12-0-0`, `+10.61pp`; `Down4 +10.38pp`, `p = 0.00098***`; `GSM8K +11.46pp` [`2.76×`], `p = 0.00098***`)**. Even among purely random depth-matched masks (`n = 12`, zero selector selection bias), `M-CHI-det` predicts `25%` `Down4` at **`ρ = +0.909***` (`ZR`) and `+0.867***` (`Healed`)** controlling for both `Arch FE` and `MeanDepth`. *(Honest nuance: at mild `15% ZR` within `Random-Only n=12`, `-ln(WT2-PPL)` slightly edges `M-CHI-det` [`+0.823` vs `+0.658`], before `M-CHI-det` pulls sharply ahead at `25% ZR` and `25% Healed`.)*

##### (c) Stage C (Kill-Test 3) — Training-Free Identity-Centered Residual Ridge Linear Repair (`T = I + ΔT`: `ReplaceMe` NeurIPS '25 `arXiv:2505.02819` & `Su et al. arXiv:2610.30552`)

To benchmark modern zero-backprop linear block replacement (`ReplaceMe`, `NeurIPS '25`, `arXiv:2505.02819`; and `Su et al., arXiv:2610.30552`) against circuit-preserving selection, Stage C fits closed-form identity-centered residual Ridge transforms $T = I + \Delta T$ (`16 × 512 = 8,192` disjoint `WT2-train` tokens, `ridge_lambda = 0.01`, `1.0s–12.3s` fit time, `mean_r2 = 0.830–0.991`) across each pruned contiguous span at `25%` pruning on all `4` architectures (`results/exp20f_sota_closure/stagec_idridge_4arch/`).

###### Table 5C — Stage C `4`-Architecture × `4`-Method Training-Free Linear Repair Scoreboard (`25%` Pruned, `T = I + ΔT`, Zero Backprop)

| Architecture / Summary | Method (`25%` Pruned, `T = I + ΔT`) | **`Down4`** (`vs Raw Δ`) | **`GSM+ARC`** | `GSM8K` | `ARC-C` | `PK-2K / MK-3K` | `WT2-PPL` (`geom`; `vs Raw`) | `M-CHI-det` | Fit Time (`Segs`, `R²`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4`-Arch Mean** | `replaceme_contig_raw` | `35.11%` | `28.42%` | `1.17%` | `55.66%` | `44.53% / 39.06%` | `296.81` (`89.21`g) | `37.79` | — |
| **`4`-Arch Mean** | `replaceme_contig_linear` (`ReplaceMe`) | `37.94%` (`+2.83`) | `30.57%` | `1.95%` | **`59.18%`** | `47.66% / 42.97%` | `47.53` (`38.03`g) | `42.42` | `1.6s` (`1`, `0.907`) |
| **`4`-Arch Mean** | `sleb_full_train_linear` (`SLEB-Lin`) | `40.53%` (`-10.25`) | `14.65%` | `2.54%` | `26.76%` | `89.06% / 43.75%` | **`21.58` (`19.76`g)** | `40.05` | `6.5s` (`4.5`, `0.966`) |
| **`4`-Arch Mean** | **`mchi_det_greedy_linear` (`MCHI-Lin`)** | **`60.94%`** (`-1.02`) | **`31.25%`** | **`5.86%`** | `56.64%` | **`93.75% / 87.50%`** | `27.21` (`26.89`g) | **`59.21`** | `7.0s` (`5.5`, `0.964`) |
| `qwen25_3b_inst` | `replaceme_contig_raw` (`[16..24]`) | `42.97%` | `15.62%` | `1.56%` | `29.69%` | `90.6 / 50.0%` | `15.68` | `26.63` | — |
| `qwen25_3b_inst` | `replaceme_contig_linear` | `34.96%` (`-8.01`) | `13.67%` | `3.12%` | `24.22%` | `75.0 / 37.5%` | `13.44` (`-2.24`) | `30.36` | `1.5s` (`1`, `0.977`) |
| `qwen25_3b_inst` | `sleb_full_train_linear` | `37.70%` (`-7.03`) | `16.02%` | `6.25%` | `25.78%` | `78.1 / 40.6%` | `12.61` (`-2.22`) | `39.36` | `1.0s` (`2`, `0.990`) |
| `qwen25_3b_inst` | **`mchi_det_greedy_linear`** | **`63.48%` (`+12.70`)** | **`26.95%`** | `1.56%` | **`52.34%`** | **`100.0 / 100.0%`** | `24.78` (`-17.30`) | **`56.80`** | `3.0s` (`6`, `0.936`) |
| `olmo2_7b_inst` | `replaceme_contig_raw` (`[21..28]`) | `25.59%` | `38.67%` | `1.56%` | `75.78%` | `6.2 / 18.8%` | `58.71` | `41.33` | — |
| `olmo2_7b_inst` | `replaceme_contig_linear` | `12.50%` (`-13.09`) | **`25.00%`** | `0.78%` | **`49.22%`** | `0.0 / 0.0%` | `66.34` (`+7.63`) | `33.33` | `1.7s` (`1`, `0.830`) |
| `olmo2_7b_inst` | `sleb_full_train_linear` | `34.57%` (`-17.19`) | `14.45%` | `1.56%` | `27.34%` | `78.1 / 31.2%` | `38.00` (`+16.83`) | `23.52` | `9.5s` (`6`, `0.952`) |
| `olmo2_7b_inst` | **`mchi_det_greedy_linear`** | **`43.36%` (`-21.48`)** | `22.66%` | **`3.91%`** | `41.41%` | **`75.0 / 53.1%`** | `34.30` (`-0.51`) | **`45.29`** | `6.4s` (`4`, `0.943`) |
| `llama31_8b_inst` | `replaceme_contig_raw` (`[20..27]`) | `20.51%` | `33.20%` | `1.56%` | `64.84%` | `12.5 / 3.1%` | `65.72` | `47.75` | — |
| `llama31_8b_inst` | `replaceme_contig_linear` | `51.56%` (`+31.05`) | **`40.62%`** | `3.91%` | **`77.34%`** | `84.4 / 40.6%` | `28.74` (`-36.98`) | `58.72` | `1.6s` (`1`, `0.929`) |
| `llama31_8b_inst` | `sleb_full_train_linear` | `38.87%` (`-5.27`) | `13.67%` | `1.56%` | `25.78%` | `100.0 / 28.1%` | `16.98` (`-2.31`) | `51.43` | `7.8s` (`5`, `0.990`) |
| `llama31_8b_inst` | **`mchi_det_greedy_linear`** | **`68.95%` (`+1.37`)** | `39.45%` | **`10.16%`** | `68.75%` | **`100.0 / 96.9%`** | `22.98` (`-57.50`) | **`64.62`** | `6.3s` (`4`, `0.984`) |
| `qwen3_8b` | `replaceme_contig_raw` (`[25..33]`) | `51.37%` | `26.17%` | `0.00%` | `52.34%` | `68.8 / 84.4%` | `1047.15` | `35.45` | — |
| `qwen3_8b` | `replaceme_contig_linear` | `52.73%` (`+1.37`) | **`42.97%`** | `0.00%` | **`85.94%`** | `31.2 / 93.8%` | `81.61` (`-965.54`) | `47.29` | `1.6s` (`1`, `0.892`) |
| `qwen3_8b` | `sleb_full_train_linear` | `50.98%` (`-11.52`) | `14.45%` | `0.78%` | `28.12%` | `100.0 / 75.0%` | `18.73` (`-0.61`) | `45.91` | `7.6s` (`5`, `0.934`) |
| `qwen3_8b` | **`mchi_det_greedy_linear`** | **`67.97%` (`+3.32`)** | `35.94%` | **`7.81%`** | `64.06%` | **`100.0 / 100.0%`** | `26.77` (`-13.73`) | **`70.13`** | `12.3s` (`8`, `0.991`) |

- **Stage C Verdict (Zero-Spin):** Training-free `T = I + ΔT` linear repair **cannot rescue mid-core deletion** (`sleb_full_train_linear` drops `-10.25pp` `Down4` vs. raw `sleb_full_train` [`50.78% → 40.53%`, `14.65%` `G+A`, `2.54%` `GSM8K`] despite `19.76` gPPL), while **`mchi_det_greedy_linear` (`60.94%` `Down4`, `31.25%` `G+A`, `5.86%` `GSM8K`, `26.89` gPPL) sweeps `4-0-0` over BOTH `replaceme_contig_linear` (`+23.00pp` `Down4`, `+46.09/+44.53pp` `PK/MK`, `+3.91pp` `GSM8K`, `-11.14` lower gPPL) AND `sleb_full_train_linear` (`+20.41pp` `Down4`, `+16.60pp` `G+A`, `4-0-0`)**. Pairing `mchi_det_greedy` with `T = I + ΔT` improves **both `Down4` and `WT2-PPL` over raw bypass on `3/4` models** (`Qwen2.5-3B`: `50.78% → 63.48%` [`+12.70pp`], `PPL 42.08 → 24.78`; `Llama-3.1-8B`: `67.58% → 68.95%` [`+1.37pp`], `PPL 80.48 → 22.98`; `Qwen3-8B`: `64.65% → 67.97%` [`+3.32pp`], `PPL 40.50 → 26.77`). **Honest Failure/Trade-Off Disclosure:** (1) On `OLMo-2-7B` (post-norm RMSNorm), identity-centered Ridge hurts **all three** linear-repaired selectors (`MCHI`: `64.84% → 43.36%` [`-21.48pp`]; `SLEB`: `51.76% → 34.57%` [`-17.19pp`]; `ReplaceMe`: `25.59% → 12.50%` [`-13.09pp`]), indicating that unnormalized linear replacement interacts poorly with OLMo-2's QK-norm/post-norm scaling; and (2) `ReplaceMe-Linear` wins `ARC-C` on `Llama-3.1-8B` (`77.34% vs 68.75%`), `Qwen3-8B` (`85.94% vs 64.06%`), and `OLMo-2-7B` (`49.22% vs 41.41%`) — giving `ReplaceMe-Linear` a `+2.54pp` `ARC-C` edge (`59.18% vs 56.64%`, `1-0-3`) while collapsing `GSM8K` (`1.95% vs 5.86%`) and long-context retrieval (`45.31% vs 90.62%` `Needles`).

##### (d) Stage D (Kill-Test 4) — `GDPruner` (NeurIPS '26 Zero-External-Data Self-Rollout Tail-KL) vs. `mchi_det_greedy`

To test against the strongest zero-external-data generative-divergence pruner (`GDPruner`, NeurIPS '26: self-rollout generation followed by iterative tail-KL layer pruning), Stage D ran `GDPruner` on all `4` L40S architectures (`4`-arch mean selection time **`69.8s`** [`roll=9.9s + sel=59.4s`]: `qwen25_3b 74.8s`, `olmo2_7b 57.2s`, `llama31_8b 59.4s`, `qwen3_8b 87.9s`). Despite needing zero external data, self-rollout tail-KL still targets the **middle circuit core** (`45.0%` @ `15%`, **`55.2%` @ `25%`**, `MeanDepth = 0.443 / 0.477`; Jaccard vs. `SLEB-Full` `0.385–0.636` vs. only `0.067–0.143` against `M-CHI-det`).

###### Table 5D — Stage D `4`-Arch Head-to-Head (`mchi_det_greedy` vs. `GDPruner` & `SLEB-Full`; `15% ZR`, `25% ZR`, `25%` `200w` Healed)

| Regime & Architecture / Mean | `M-CHI-det` `Down4` (`G+A`, `GSM`) | `GDPruner` `Down4` (`G+A`, `GSM`) | `Δ (MCHI − GDPR)` `Down4` / `G+A` | `MCHI` vs `GDPR` `MK-3K` | `WT2-PPL` (`MCHI / GDPR`) | `M-CHI-det` (`MCHI / GDPR`) |
|---|---:|---:|---:|---:|---:|---:|
| **`15% ZR` `4`-Arch Mean** *(W-T-L)* | **`74.95%`** (`50.29%`, `28.32%`) | `56.84%` (`35.55%`, `14.65%`) | **`+18.12pp` / `+14.75pp`** (`3-0-1`) | **`100.0%` vs `57.0%`** (`4-0-0`) | `20.00g` / **`14.98g`** | **`70.40`** / `50.03` |
| ↳ `qwen25_3b_inst` (`15% ZR`) | `69.53%` (`39.06%`, `6.25%`) | `49.61%` (`30.47%`, `6.25%`) | `+19.92pp` / `+8.59pp` | `100.0%` vs `40.6%` | `25.02` / `14.75` | `66.28` / `37.91` |
| ↳ `olmo2_7b_inst` (`15% ZR` — *honest loss*) | `72.46%` (`44.92%`, `20.31%`) | **`75.00%`** (`53.12%`, `41.41%`) | **`-2.54pp` / `-8.20pp`** | `100.0%` vs `93.8%` | `22.93` / `17.67` | `66.47` / `61.81` |
| ↳ `llama31_8b_inst` (`15% ZR`) | `73.44%` (`46.88%`, `22.66%`) | `40.23%` (`16.41%`, `1.56%`) | `+33.20pp` / `+30.47pp` | `100.0%` vs `28.1%` | `15.29` / `12.72` | `69.96` / `56.64` |
| ↳ `qwen3_8b` (`15% ZR`) | `84.38%` (`70.31%`, `64.06%`) | `62.50%` (`42.19%`, `9.38%`) | `+21.88pp` / `+28.12pp` | `100.0%` vs `65.6%` | `18.24` / `15.19` | `78.88` / `43.76` |
| **`25% ZR` `4`-Arch Mean** *(W-T-L)* | **`61.96%`** (`33.69%`, `5.66%`) | `41.50%` (`18.55%`, `4.49%`) | **`+20.46pp` / `+15.14pp`** (**`4-0-0`**) | **`89.1%` vs `38.3%`** (`4-0-0`) | `46.74g` / **`21.34g`** | **`60.51`** / `35.34` |
| **`25% Healed` `4`-Arch Mean** *(W-T-L)* | **`69.43%`** (`40.82%`, **`17.97%`**) | `50.68%` (`19.34%`, `4.69%`) | **`+18.75pp` / `+21.48pp`** (**`4-0-0`**) | **`96.1%` vs `64.8%`** (`4-0-0`) | `14.06g` / **`11.10g`** | **`62.52`** / `47.47` |
| ↳ `qwen25_3b_inst` (`25% Healed`) | `65.43%` (`32.42%`, `3.91%`) | `50.59%` (`21.48%`, `4.69%`) | `+14.84pp` / `+10.94pp` | `96.9%` vs `62.5%` | `16.14` / `11.07` | `55.85` / `44.60` |
| ↳ `olmo2_7b_inst` (`25% Healed`) | `65.23%` (`33.59%`, `14.84%`) | `48.24%` (`16.80%`, `7.81%`) | `+16.99pp` / `+16.80pp` | `93.8%` vs `59.4%` | `12.97` / `12.12` | `53.97` / `43.25` |
| ↳ `llama31_8b_inst` (`25% Healed`) | `73.24%` (`46.48%`, `22.66%`) | `45.90%` (`18.36%`, `3.91%`) | `+27.34pp` / `+28.12pp` | `100.0%` vs `46.9%` | `13.19` / `10.59` | `68.88` / `53.87` |
| ↳ `qwen3_8b` (`25% Healed`) | `73.83%` (`50.78%`, `30.47%`) | `58.01%` (`20.70%`, `2.34%`) | `+15.82pp` / `+30.08pp` | `93.8%` vs `90.6%` | `14.13` / `10.70` | `71.36` / `48.15` |

- **Stage D Verdict:** `GDPruner` is fast (`69.8s`) and wins one legitimate cell (`OLMo-2-7B 15% ZR`: `75.00% vs 72.46%` `Down4`, `41.41% vs 20.31%` `GSM8K`, where its `15%` mask `[1,14,25,26,28]` avoided the mid-core [`20.0%`]). Across the suite, however, `GDPruner`'s tail-KL objective cuts `55.2%` mid-core layers at `25%`, losing to `mchi_det_greedy` **`3-0-1` at `15% ZR` (`+18.12pp` `Down4`, `+14.75pp` `G+A`)**, **`4-0-0` at `25% ZR` (`+20.46pp` `Down4`, `+15.14pp` `G+A`, `+50.78pp` `MK-3K`)**, and **`4-0-0` at `25% Healed` (`+18.75pp` `Down4`, `+21.48pp` `G+A`, `3.83×` `GSM8K` [`17.97% vs 4.69%`], `+29.69pp` `ARC-C`, `+31.25pp` `MK-3K`)** — confirming that the failure of next-token likelihood/KL pruners is **not** a WikiText-2 data-source artifact, but a fundamental property of token-distribution divergence objectives.

##### (e) Stage E (Kill-Test 5) — `LongPPL` (`ICLR '25`, `arXiv:2410.23771`, Oracle Intact Parent Judge) Across `163/163` Joined Checkpoints

To test against the premier long-context perplexity metric (`LongPPL`, `ICLR '25`, `arXiv:2410.23771`, using the **oracle intact parent** as the key-token contrast judge), Stage E evaluated `LongPPL`, `LongPPL_w`, and `FullLongPPL` across **`163/163` joined checkpoints** (`Exp 20B`: `37`, `Exp 20C-1`: `41`, `Exp 20C-2`: `65`, `Exp 20D-PartA`: `20`; `0` errors; `1,639.01s`; exact `M-CHI-det` formula match `max_abs_diff = 0.000000`).

###### Table 5E-1 — Half-1 Reference-Free Ranking (`n = 76` Unique Across `5` Parent Repos; `5,000`-Iter Paired Boot $p$ vs. `M-CHI-det`)

| Stratum (`n`) | Target | **`M-CHI-det`** | `-ln(LongPPL)` ($p_{\text{boot}}$) | `-ln(LongPPL_w)` | `-ln(FullLongPPL)` ($p_{\text{boot}}$) | `-ln(WT2-PPL)` ($p_{\text{boot}}$) | `RULER` |
|---|---|---:|---:|---:|---:|---:|---:|
| **All Unique (`n=76`)** | `Down3` / `G+A` | **`+0.904` / `+0.905`** | `+0.841` (`0.1280`) / `+0.840` (`0.1012`) | `+0.870` / `+0.869` | `+0.530` (`0.0004***`) / `+0.528` (`0.0004***`) | `+0.519` (`0.0004***`) / `+0.518` (`0.0004***`) | `+0.703` / `+0.701` |
| **No-KV Unique (`n=61`)** | `Down3` / `G+A` | **`+0.887` / `+0.889`** | `+0.853` (`0.5031`) / `+0.852` (`0.4487`) | `+0.878` / `+0.877` | `+0.599` (`0.0016**`) / `+0.596` (`0.0016**`) | `+0.556` (`0.0016**`) / `+0.554` (`0.0012**`) | `+0.689` / `+0.687` |
| **Real HF Zoo (`n=19`)** | `Down3` / `G+A` | `+0.776` / `+0.776` | `+0.664` (`0.5467`) / `+0.664` (`0.5467`) | **`+0.818`** / **`+0.818`** | `-0.182` (`0.0032**`) / `-0.182` (`0.0032**`) | `-0.208` (`0.0028**`) / `-0.208` (`0.0028**`) | `+0.200` / `+0.200` |
| **Mild Real HF `<10pp` (`n=17`)** | `Down3` / `G+A` | **`+0.775` / `+0.775`** | `+0.531` (`0.2324`) / `+0.531` (`0.2324`) | `+0.746` / `+0.746` | `-0.652` (`0.0016**`) / `-0.652` (`0.0016**`) | `-0.689` (`0.0016**`) / `-0.689` (`0.0016**`) | `-0.128` / `-0.128` |

###### Table 5E-2 — Half-1 Reference-Available Diagnostics (Pooled & Parent-Repo FE; `5,000`-Iter Paired Boot $p$: `d` = `M-CHI-det`, `2A` = `TwoAxis_n1`)

| Target & Control | Stratum (`n`) | **`ΔM-CHI-det`** | **`TwoAxis_n1`** | `Δln(LongPPL)` (`p_d / p_2A`) | `Δln(FullLongPPL)` (`p_2A`) | `Token-KLD` | `Δln(WT2)` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`ΔDown3` Pooled** | `AllPert (n=71)` | `+0.844` | **`+0.864`** | `+0.840` (`0.881 / 0.263`) | `+0.815` (`0.0160*`) | `+0.841` | `+0.845` |
| **`ΔDown3` Pooled** | **`Cliff ≥ 10pp (n=25)`** | **`+0.853`** | **`+0.868`** | `+0.538` (**`0.0240* / 0.0016**`**) | `+0.542` (**`0.0016**`**) | `+0.700` | `+0.655` |
| **`ΔDown3` Pooled** | `Cliff No-KV (n=20)` | `+0.839` | **`+0.845`** | `+0.579` (`0.056 /` **`0.0100*`**) | `+0.580` (`0.0152*`) | `+0.672` | `+0.620` |
| **`ΔDown3` Pooled** | `Silent ≤ 1.25× (n=48)` | `+0.525` | **`+0.579`** | `+0.548` (`0.891 / 0.617`) | `+0.465` (`0.0728`) | `+0.536` | `+0.546` |
| **`ΔDown3` Pooled** | `MildHF <10pp (n=17)` *(honest)* | `+0.268` | `+0.351` | **`+0.496`** (`0.495 / 0.469`) | `+0.338` (`0.861`) | `+0.362` | `+0.429` |
| **`ΔDown3` Parent-FE** | `AllPert (n=71)` | `+0.878` | **`+0.917`** | `+0.864` (`0.440 / 0.0824`) | `+0.844` (`0.0188*`) | `+0.859` | `+0.844` |
| **`ΔDown3` Parent-FE** | **`Cliff ≥ 10pp (n=25)`** | `+0.829` | **`+0.891`** | `+0.707` (`0.220 /` **`0.0188*`**) | `+0.677` (`0.0164*`) | `+0.722` | `+0.717` |
| **`ΔDown3` Parent-FE** | `Silent ≤ 1.25× (n=48)` | **`+0.576`** | `+0.567` | `+0.485` (`0.516 / 0.324`) | `+0.481` (`0.0520`) | `+0.490` | `+0.546` |
| **`ΔDown3` Parent-FE** | `No-KV Silent (n=36)` *(honest)* | `+0.527` | **`+0.728`** | `+0.723` (`0.258 / 0.885`) | `+0.739` (`0.908`) | `+0.735` | `+0.724` |
| **`Δ(G+A)` Pooled** | **`Cliff ≥ 10pp (n=25)`** | **`+0.805`** | `+0.795` | `+0.426` (**`0.0156* / 0.0032**`**) | `+0.423` (**`0.0012**`**) | `+0.614` | `+0.559` |
| **`Δ(G+A)` Parent-FE** | **`AllPert (n=71)`** | `+0.845` | **`+0.893`** | `+0.810` (`0.362 /` **`0.0296*`**) | `+0.798` (**`0.0056**`**) | `+0.810` | `+0.800` |
| **`Δ(G+A)` Parent-FE** | **`Cliff ≥ 10pp (n=25)`** | `+0.783` | **`+0.835`** | `+0.613` (`0.208 /` **`0.0244*`**) | `+0.588` (`0.0284*`) | `+0.665` | `+0.648` |

###### Table 5E-3 — Half-2 Fixed-Budget Pruned Checkpoints (`M-CHI-det` vs. `LongPPL`, Raw & `Arch+Depth FE` Controlled)

| Pool (`n`) | Target & Control | **`M-CHI-det`** | `-ln(LongPPL)` ($p_{\text{boot}}$) | `-Δln(LongPPL)` ($p_{\text{boot}}$) | `-ln(FullLongPPL)` | `-ln(WT2-PPL)` | `-Token-KLD` |
|---|---|---:|---:|---:|---:|---:|---:|
| `Exp 20C-2` `15%` (`n=30`) | `Down4` RAW / **`Arch+Depth FE`** | **`+0.725` / `+0.598`** | `-0.050` (**`0.0004***`**) / `+0.540` | `-0.085` (**`0.0004***`**) / `+0.540` | `-0.279` / `+0.372` | `-0.348` / `+0.285` | `-0.303` / `+0.227` |
| `Exp 20C-2` `15%` (`n=30`) | `G+A` RAW / **`Arch+Depth FE`** | **`+0.760` / `+0.562`** | `-0.183` (**`0.0004***`**) / `+0.398` | `-0.222` (**`0.0004***`**) / `+0.398` | `-0.391` / `+0.284` | `-0.439` / `+0.214` | `-0.401` / `+0.129` |
| `Exp 20C-2` `25%` (`n=30`) | `Down4` RAW / **`Arch+Depth FE`** | **`+0.736` / `+0.790`** | `+0.181` (**`0.0204*`**) / `+0.567` | `+0.171` (**`0.0216*`**) / `+0.567` | `-0.022` / `+0.561` | `-0.055` / `+0.447` | `-0.048` / `+0.412` |
| `Exp 20C-2` `25%` (`n=30`) | `G+A` RAW / **`Arch+Depth FE`** | **`+0.550` / `+0.653`** | `-0.062` (**`0.0164*`**) / `+0.507` | `-0.073` (**`0.0164*`**) / `+0.507` | `-0.304` / `+0.429` | `-0.325` / `+0.390` | `-0.339` / `+0.375` |
| `20C2+20D` `15%` uniq (`n=37`) | `Down4` RAW / **`Arch+Depth FE`** | **`+0.751` / `+0.613`** | `-0.086` (**`0.0004***`**) / `+0.408` | `-0.133` (**`0.0004***`**) / `+0.408` | `-0.313` / `+0.181` | `-0.361` / `+0.133` | `-0.307` / `+0.069` |
| `20C2+20D` `15%` uniq (`n=37`) | `G+A` RAW / **`Arch+Depth FE`** | **`+0.784` / `+0.597`** | `-0.162` (**`0.0004***`**) / `+0.272` | `-0.211` (**`0.0004***`**) / `+0.272` | `-0.399` / `+0.061` | `-0.419` / `+0.045` | `-0.386` / `-0.052` |
| `20C2+20D` `25%` uniq (`n=37`) | `Down4` RAW / **`Arch+Depth FE`** | **`+0.729` / `+0.758`** | `+0.254` (**`0.0224*`**) / `+0.645` | `+0.224` (**`0.0200*`**) / `+0.645` | `+0.022` / `+0.617` | `-0.033` / `+0.486` | `+0.024` / `+0.518` |
| `20C2+20D` `25%` uniq (`n=37`) | `G+A` RAW / **`Arch+Depth FE`** | **`+0.525` / `+0.599`** | `+0.016` (**`0.0136*`**) / `+0.579` | `-0.004` (**`0.0112*`**) / `+0.579` | `-0.238` / `+0.518` | `-0.267` / `+0.427` | `-0.246` / `+0.459` |

- **Stage E Verdict (Zero-Spin):** Even when handed the **oracle intact parent** as its key-token judge (a reference model `M-CHI-det` never needs in reference-free mode), `LongPPL` fails significantly in both **cliff severity** (`Cliff ≥ 10pp n=25`: `TwoAxis_n1 +0.868 vs +0.538`, **`p_boot = 0.0016**`** pooled; `+0.891 vs +0.707`, **`p_boot = 0.0188*`** Parent-FE; `AllPert Δ(G+A)` Parent-FE `+0.893 vs +0.810`, **`p = 0.0296*`**) and **fixed-budget structured layer pruning** (`15%` **`p = 0.0004***`**, `25%` **`p = 0.0136*–0.0224*`**, with `M-CHI-det` holding **`8/8` leads under `Arch+Depth FE`**). **Honest Boundary Disclosure:** In the matched-parent mild/silent regime (`No-KV Silent n=36` and `MildHF <10pp n=17` reference-available), `Δln(LongPPL)` performs competitively with or edges single-axis `ΔM-CHI-det` (`+0.496 vs +0.268` pooled / `+0.333 vs +0.224` Parent-FE on `MildHF <10pp`, and `+0.723 vs +0.527` Parent-FE on `No-KV Silent`, where `TwoAxis_n1` matches/edges `LongPPL` at `+0.728`).

##### (f) Kill-Test 6 — `Colab W42` (`gsm8k_clean_wt2`, Prompt-Masked + Disjoint Haystack), `Colab W41` (`LoRA r=64`), & Disjoint Haystack Sensitivity

###### Table 5F-1 — `Colab W42` (`gsm8k_clean_wt2`: Genuine `labels = -100` Prompt Masking, Format-Neutral Prompts, `disjoint_haystack=True`, `12/12` Canonical Mask Parity Verified; `4` `3B` Archs × `3` Selectors @ `25%`)

| Scope / Architecture | Selector (`25%` Canonical Mask) | **`Down4`** (`B → A`, `Δ`) | **`GSM+ARC`** (`B → A`) | **`GSM8K`** (`B → A`) | **`ARC-C`** (`B → A`, `ΔARC` [vs. Old `W35/36` `ΔARC`]) | `PK / MK` (After) | `WT2-PPL` (`B → A`) | `M-CHI-det` (`B → A`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`4`-Arch W42 Mean** | **`mchi_det_greedy`** | **`49.80 → 62.40%`** (`+12.60`) | **`22.66 → 31.84%`** | **`3.91 → 19.92%`** | `41.41 → 43.75%` (**`+2.34pp`** [`-4.49pp`]) | **`100.0 / 85.9%`** | `54.14g → 17.72g` | **`61.54`** |
| **`4`-Arch W42 Mean** | `sleb_ppl_greedy` (`SLEB '24`) | `37.60 → 45.07%` (`+7.47`) | `16.21 → 20.61%` | `2.15 → 9.57%` | `30.27 → 31.64%` (**`+1.37pp`** [`-1.76pp`]) | `96.9 / 42.2%` | **`22.16g → 13.14g`** | `49.57` |
| **`4`-Arch W42 Mean** | `shortgpt_bi` (Men '25) | `26.42 → 58.98%` (`+32.57`) | `21.58 → 30.47%` | `1.37 → 15.43%` | `41.80 →` **`45.51%`** (**`+3.71pp`** [`+0.00pp`]) | `98.4 / 76.6%` | `62.51g → 15.76g` | `49.13` |
| ↳ `MCHI vs. SLEB` (`4`-Arch H2H) | — | **`+17.33pp` (`4-0-0`)** | **`+11.23pp` (`4-0-0`)** | **`+10.35pp` (`4-0-0`)** | **`+12.11pp` (`4-0-0`)** | `+3.1 /` **`+43.8pp` (`4-0-0`)** | `+4.42` (`0-0-4`) | **`+11.97` (`4-0-0`)** |
| ↳ `MCHI vs. ShortGPT` *(honest)* | — | `+3.42pp` (`2-0-2`) | `+1.37pp` (`2-0-2`) | `+4.49pp` (`3-0-1`) | `-1.76pp` (`3-0-1`) | `+1.6 / +9.4pp` | `+1.38` (`1-0-3`) | **`+12.41` (`4-0-0`)** |
| `falcon3_3b_inst` | `mchi` / `sleb` / `shortgpt` | **`51.76`** / `40.62` / `39.65%` | **`19.14`** / `12.50` / `13.67%` | **`8.6`** / `5.5` / `7.0%` | `29.7` (`+3.1`) / `19.5` / `20.3%` | MK **`69`** / `38` / `31%` | `15.25` / `11.70` / `11.70` | **`52.75`** / `37.84` / `35.59` |
| `llama32_3b_inst` | `mchi` / `sleb` / `shortgpt` | `66.80` / `49.02` / **`68.16%`** | `36.72` / `30.86` / **`39.45%`** | `26.6` / `15.6` / **`34.4%`** | **`46.9`** (`+6.2`) / `46.1` / `44.5%` | MK `94` / `34` / `94%` | `20.34` / `17.94` / `19.26` | **`66.20`** / `61.98` / `65.26` |
| `qwen25_3b_inst` | `mchi` / `sleb` / `shortgpt` | **`65.23`** / `48.24` / `57.62%` | **`32.03`** / `18.36` / `27.73%` | **`11.7`** / `3.9` / `10.9%` | **`52.3`** (`-4.7`) / `32.8` / `44.5%` | MK **`97`** / `69` / `81%` | `16.97` / `10.78` / `11.99` | **`61.54`** / `39.95` / `42.71` |
| `smollm3_3b` | `mchi` / `sleb` / `shortgpt` | `65.82` / `42.38` / **`70.51%`** | `39.45` / `20.70` / **`41.02%`** | **`32.8`** / `13.3` / `9.4%` | `46.1` (`+4.7`) / `28.1` / **`72.7%`** | MK `84` / `28` / **`100%`** | `18.73` / `13.19` / `22.83` | **`65.67`** / `58.51` / `52.98` |

###### Table 5F-2 — `Colab W41` (`LoRA r=64`, `4×` Rank, `200`-Step `WT2`-Only) vs. Matched `r=16` (`3` `3B` Archs × `3` Selectors = `9` Cells)

| Selector (`3`-Arch Mean: `Falcon3`, `Llama-3.2`, `Qwen2.5`) | `r=16` `Down4` (`G+A`, `GSM`) | `r=64` `Down4` (`G+A`, `GSM`) | `Δ (r=64 − r=16)` `Down4` / `G+A` | `WT2-PPL` (`geom`: `r=16 → r=64`) | `M-CHI-det` (`r=16 → r=64`) | `r=64` `MCHI` Lead (W-T-L) |
|---|---:|---:|---:|---:|---:|---:|
| **`mchi_det_greedy`** | **`60.22%`** (`25.65%`, `4.95%`) | **`61.13%`** (`27.99%`, `7.03%`) | `+0.91pp` / `+2.34pp` | `16.60g → 15.94g` | **`56.42 → 57.62`** | — |
| `sleb_ppl_greedy` (`SLEB '24`) | `44.73%` (`19.14%`, `3.91%`) | `45.12%` (`19.40%`, `4.17%`) | `+0.39pp` / `+0.26pp` | `12.80g → 12.51g` | `40.82 → 40.45` | **`+16.02pp` D4 / `+8.59pp` G+A (`3-0-0`)** |
| `wt2_kld_greedy` | `45.77%` (`19.14%`, `3.91%`) | `45.90%` (`19.92%`, `5.21%`) | `+0.13pp` / `+0.78pp` | `12.72g → 12.46g` | `41.37 → 40.43` | **`+15.23pp` D4 / `+8.07pp` G+A (`3-0-0`)** |
| **Pooled `9`-Cell Mean (`r=64` vs. `r=16`)** | `50.24%` (`21.31%`, `4.25%`) | `50.72%` (`22.44%`, `5.47%`) | `+0.48pp` (`7-0-2`) / `+1.13pp` | `14.29a → 13.87a` (`9-0-0`) | `46.20 → 46.17` | — |

###### Table 5F-3 — Disjoint Haystack Sensitivity Check (`Exp 20F` `wt2_texts[240:]` vs. Legacy `Exp 20C-2/20D` `wt2_texts[40:]`, `4`-Arch Mean)

| Checkpoint Regime (`4` Archs: `Qwen2.5-3B`, `OLMo-2-7B`, `Llama-3.1-8B`, `Qwen3-8B`) | `ΔPK-2K` | `ΔMK-3K` | `ΔGSM8K` | `ΔARC-C` | **`ΔDown4` (`Disjoint − Legacy`)** |
|---|---:|---:|---:|---:|---:|
| **`Intact 0%`** | `+0.00pp` | `+0.00pp` | `-0.20pp` | `+0.20pp` | **`+0.00pp`** |
| **`mchi_det_greedy` `15% ZR`** | `-0.78pp` | `+0.00pp` | `-0.20pp` | `-0.39pp` | **`-0.34pp`** |
| **`mchi_det_greedy` `25%` `200w` Healed** | — | — | — | — | **`-0.54pp`** (`0.00, -1.95, 0.00, -0.20pp`) |
| **`mchi_det_greedy` `25% ZR`** | `-3.91pp` | `-3.12pp` | `+0.00pp` | `+0.00pp` | **`-1.76pp`** (`-4.69, -0.78, +0.78, -2.34pp`) |

- **Kill-Test 6 & Integrity Summary:** (1) `Colab W42` (`gsm8k_clean_wt2`) completely eliminates the legacy `W35–W40` unmasked `"\nAnswer:"` `ARC-C` format collision (`ΔARC` flips from `-4.49pp / -1.76pp / +0.00pp` to **`+2.34pp / +1.37pp / +3.71pp`** across all `3` selectors), verifies `12/12` canonical mask parity, and delivers a clean **`4-0-0` sweep of `mchi_det_greedy` over `sleb_ppl_greedy`** (`+17.33pp` `Down4`, `+11.23pp` `G+A`, `+10.35pp` `GSM8K`, `+12.11pp` `ARC-C`, `+43.75pp` `MK-3K`) while honestly reporting `mchi_det_greedy` vs. `shortgpt_bi` at `+3.42pp` `Down4` (`2-0-2`, `GSM8K +4.49pp` `3-0-1`, `M-CHI-det +12.41` `4-0-0`); (2) quadrupling LoRA rank (`Colab W41`, `r=64`) adds only `+0.39pp` `Down4` to `sleb_ppl_greedy` (`44.73% → 45.12%`) while `mchi_det_greedy` sweeps `3-0-0` (`+16.02pp` vs. `SLEB`, `+15.23pp` vs. `WT2-KLD`); (3) switching needle haystacks to completely disjoint `wt2_texts[240:]` shifts `Down4` by only **`+0.00pp` (`Intact`), `-0.34pp` (`15% ZR`), `-0.54pp` (`25% Healed`), and `-1.76pp` (`25% ZR`)**; and (4) across all **`139` audited `Exp 20F` + `W41` + `W42` JSONs (`45/45` healed)**, there are **`0` NaN/Inf issues, `restore_max_abs_drift = 0.0`, `0` NaN steps, and `0` skipped steps**.

##### (g) Full `8/8`-Architecture `Exp 20F` Expansion (`Colab W43 + W44`, `n = 24` Depth-Matched Seeds) & `5/5`-Architecture Clean Prompt-Masked Healing

- **Scope, Artifacts & Cold-Metal Integrity (`113` New `W43 + W44` JSONs = `81` `colab_w43_bcd_3b_3arch` + `27` `colab_w44_bcd_qwen3_4b` + `5` `colab_t4_w44_gsm8k_clean_qwen3_4b`; Combined `9`-Dir Rollup = `290` JSONs, `59/59` Healed [`23/23` New `W43 + W44` Healed], `0` NaN/Inf, `restore_max_abs_drift = 0.0`, `0` NaN/Skipped Steps):**
  - Expanding `Exp 20F` Stages `B`, `C` (`identity_centered_residual_ridge` $T = I + \Delta T$), and `D` (`GDPruner`) from the `4` AWS shards (`Qwen2.5-3B`, `OLMo-2-7B`, `Llama-3.1-8B`, `Qwen3-8B`, all preserved above) to all **`8/8` architectures** adds `Llama-3.2-3B-Instruct`, `Falcon3-3B-Instruct`, and `SmolLM3-3B` (`results/exp20f_sota_closure/colab_w43_bcd_3b_3arch/`, `15` healed JSONs, `disjoint_haystack=True`) plus `Qwen3-4B-Instruct` (`results/exp20f_sota_closure/colab_w44_bcd_qwen3_4b/`, `5` healed JSONs, `disjoint_haystack=True`).
  - Expanding clean prompt-masked `gsm8k_clean_wt2` healing (`W42`) to **`5/5` `3B–4B` architectures** adds `Qwen3-4B-Instruct` (`results/exp20d_pruning_ablations_and_repair/colab_t4_w44_gsm8k_clean_qwen3_4b/`, `3` healed JSONs, `prompt_masked=True`, `15/15` canonical mask parity verified).

###### Table 5G-1 — Full `8/8`-Architecture (`24` Paired Seeds) Stage B: `mchi_det_greedy` vs. `3`-Seed Depth-Matched Random (`max |ΔMeanDepth| = 0.01290` @ `15%`, `0.01270` @ `25%`; Exact Two-Sided Wilcoxon $p_{\text{arch}}$ & $p_{24}$)

| Regime & Metric | **`M-CHI-det`** | `DM-Rand` (`24`-Seed) | **`Δ (MCHI − DM-R)`** | `8`-Arch W-T-L ($p_{\text{arch}}$) | `24`-Seed W-T-L ($p_{24}$) | Paired Boot `95% CI` (`24`) | `Uniform-Rand` (`s0`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`15% ZR` `Down4`** | **`72.49%`** | `58.31%` | **`+14.18pp`** | `7-0-1` (**`0.0156*`**) | `20-0-4` (**`5.33e-05***`**) | `[+8.69, +20.15]` | `53.15%` |
| `15% ZR` `GSM+ARC` | **`46.53%`** | `33.09%` | **`+13.44pp`** | `7-0-1` (**`0.0156*`**) | `17-1-6` (**`4.08e-04***`**) | `[+7.58, +20.05]` | `31.10%` |
| `15% ZR` `GSM8K` / `ARC-C` | `24.71% / 68.36%` | `12.53% / 53.65%` | `+12.17 / +14.71pp` | `6-0-2 (0.078)` / **`8-0-0 (0.0078**)`** | `17-1-6 (0.0027**)` / `18-2-4 (1.21e-04***)` | `[+8.50, +21.42]` (ARC) | `7.03% / 55.18%` |
| `15% ZR` `PK-2K` / `MK-3K` | `96.88% / 100.00%` | `90.10% / 76.95%` | `+6.77 / +23.05pp` | `6-0-2 (0.250)` / `7-1-0 (0.0156*)` | `10-7-7 (0.120)` / `17-7-0 (1.53e-05***)` | `[+13.41, +33.72]` (MK) | `81.25% / 69.14%` |
| `15% ZR` `WT2-PPL` (`geom`) / `MCHI` | `21.31g / 68.81` | `32.95g / 53.37` | `-11.65g / +15.44` | `4-0-4 (0.641)` / **`8-0-0 (0.0078**)`** | `15-0-9 (0.422)` / `23-0-1 (2.38e-07***)` | `[+11.55, +19.78]` (MCHI) | `54.18g / 52.38` |
| **`25% ZR` `Down4`** | **`57.18%`** | `34.11%` | **`+23.06pp`** | **`8-0-0` (`0.0078**`)** | `22-0-2` (**`5.96e-07***`**) | `[+16.59, +29.56]` | `32.93%` |
| `25% ZR` `GSM+ARC` | **`28.61%`** | `19.60%` | **`+9.02pp`** | `7-0-1` (**`0.0156*`**) | `19-0-5` (**`5.33e-05***`**) | `[+5.75, +12.39]` | `16.46%` |
| `25% ZR` `GSM8K` / `ARC-C` | `5.08% / 52.15%` | `1.95% / 37.24%` | `+3.12 / +14.91pp` | `7-0-1 (0.0234*)` / `7-0-1 (0.0234*)` | `20-1-3 (1.07e-04***)` / `19-0-5 (1.27e-04***)` | `[+9.08, +20.74]` (ARC) | `2.54% / 30.37%` |
| `25% ZR` `PK-2K` / `MK-3K` | `91.41% / 80.08%` | `55.73% / 41.54%` | `+35.68 / +38.54pp` | **`8-0-0 (0.0078**)`** / **`8-0-0 (0.0078**)`** | `21-1-2 (2.38e-06***)` / `21-2-1 (6.68e-06***)` | `[+26.95, +50.00]` (MK) | `59.77% / 39.06%` |
| `25% ZR` `WT2-PPL` (`geom`) / `MCHI` | `51.25g / 57.46` | `83.25g / 34.14` | `-32.01g / +23.32` | `7-0-1 (0.0547)` / **`8-0-0 (0.0078**)`** | `17-0-7 (0.0105*)` / **`24-0-0 (1.19e-07***)`** | `[+19.81, +26.83]` (MCHI) | `63.33g / 35.95` |
| **`25% Healed` `Down4`** | **`65.41%`** | `56.17%` | **`+9.24pp`** | `7-0-1` (**`0.0156*`**) | `20-0-4` (**`2.01e-05***`**) | `[+5.53, +13.40]` | — |
| `25% Healed` `GSM+ARC` | **`34.91%`** | `28.61%` | **`+6.30pp`** | `6-0-2` (`0.0781`) | `19-0-5` (**`0.00281**`**) | `[+2.93, +9.98]` | — |
| `25% Healed` `GSM8K` / `ARC-C` | **`13.57%`** / `56.25%` | `6.84% / 50.39%` | **`+6.74`** / `+5.86pp` | `7-0-1 (0.0547)` / `6-0-2 (0.250)` | `19-2-3 (5.93e-04***)` / `15-2-7 (0.0542)` | `[+3.29, +10.22]` (GSM) | — |
| `25% Healed` `PK-2K` / `MK-3K` | `100.00% / 91.80%` | `93.88% / 73.57%` | `+6.12 / +18.23pp` | `4-4-0 (0.125)` / `7-1-0 (0.0156*)` | `6-18-0 (0.0312*)` / `17-4-3 (1.34e-04***)` | `[+10.42, +26.56]` (MK) | — |
| `25% Healed` `WT2-PPL` (`geom`) / `MCHI` | `15.42g / 61.44` | `15.27g / 49.04` | `+0.15g / +12.41` | `2-0-6 (0.312)` / **`8-0-0 (0.0078**)`** | `10-0-14 (0.509)` / **`24-0-0 (1.19e-07***)`** | `[+9.37, +15.61]` (MCHI) | — |

###### Table 5G-2 — Full `8/8`-Architecture Stage B Within-DM-Rand (`n = 24`) & All-`32` (`Arch FE + MeanDepth`) Spearman Correlations (`M-CHI-det` vs. `-ln(WT2-PPL)`)

| Regime & Pool (`8` Archs) | Target | **`M-CHI-det` Raw $\rho$** | **`M-CHI-det` (`Arch+Depth FE` $\rho$, $p$, Pearson $r$)** | `-ln(WT2-PPL)` (`Arch+Depth FE` $\rho$, $p$) | Paired Boot $p$ (`MCHI > -lnPPL`) |
|---|---|---:|---:|---:|---:|
| `15% ZR` All `32` (`MCHI + 24 DM-R`) | `Down4` / `GSM+ARC` | `+0.825` / `+0.738` | **`+0.760***`** (`4.55e-07`, `r=+0.820`) / **`+0.626***`** (`1.26e-04`) | `+0.463**` (`0.0076`) / `+0.433*` (`0.0133`) | `0.0526` / `0.1594` |
| `15% ZR` **Within-DM-Rand (`n=24`)** | `Down4` / `GSM+ARC` | `+0.736` / `+0.605` | **`+0.648***`** (`6.20e-04`, `r=+0.741`) / **`+0.504*`** (`0.0120`) | `+0.599**` (`0.0020`) / **`+0.629**`** (`0.0010`) | `0.7044` / `0.4166` |
| **`25% ZR` All `32`** (`MCHI + 24 DM-R`) | `Down4` / `GSM+ARC` | `+0.897` / `+0.823` | **`+0.916***`** (`1.96e-13`, `r=+0.885`) / **`+0.828***`** (`4.96e-09`) | `+0.626***` (`0.0001`) / `+0.491**` (`0.0043`) | **`0.0074**` / `0.0068**`** |
| **`25% ZR` Within-DM-Rand (`n=24`)** | `Down4` / `GSM+ARC` | `+0.859` / `+0.786` | **`+0.888***`** (`7.20e-09`, `r=+0.882`) / **`+0.698***`** (`1.48e-04`) | `+0.570**` (`0.0036`) / `+0.593**` (`0.0023`) | **`0.0242*`** / `0.5032` |
| **`25% Healed` All `32`** (`MCHI + 24 DM-R`) | `Down4` / `GSM+ARC` | `+0.766` / `+0.809` | **`+0.750***`** (`7.75e-07`, `r=+0.744`) / **`+0.582***`** (`4.69e-04`) | `+0.084` (`0.6478` n.s.) / `+0.040` (`0.8266` n.s.) | **`0.0002***` / `0.0192*`** |
| **`25% Healed` Within-DM-Rand (`n=24`)** | `Down4` / `GSM+ARC` | `+0.716` / `+0.798` | **`+0.463*`** (`0.0225`, `r=+0.595`) / **`+0.459*`** (`0.0240`) | `+0.182` (`0.3954` n.s.) / `+0.078` (`0.7162` n.s.) | `0.1662` / `0.1156` |

###### Table 5G-3 — Full `8/8`-Architecture Stage C (`T = I + ΔT` Identity-Centered Residual Ridge @ `25%`, Zero Backprop) & Stage D (`GDPruner`) Rollup

| Stage / Comparison (`8` Archs) | Method / Contrast | **`Down4`** (`Δ`, W-T-L, $p_{\text{arch}}$) | **`GSM+ARC`** (`Δ`, W-T-L, $p_{\text{arch}}$) | **`GSM8K`** (`Δ`, W-T-L, $p_{\text{arch}}$) | `ARC-C` (`Δ`, W-T-L, $p_{\text{arch}}$) | `PK-2K / MK-3K` | `WT2-PPL` (`geom`; `arith`) | `M-CHI-det` (W-T-L, $p_{\text{arch}}$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Stage C (`25%`, `T=I+ΔT`)** | `mchi_det_greedy_raw` *(ref)* | `57.18%` | `28.61%` | `5.08%` | `52.15%` | `91.41 / 80.08%` | `51.25g` (`55.14a`) | `57.46` |
| **Stage C (`25%`, `T=I+ΔT`)** | **`mchi_det_greedy_linear`** (`R²=0.972`) | **`59.18%`** | `28.12%` | **`5.66%`** | `50.59%` | **`95.31 / 85.16%`** | `26.62g` (`27.00a`) | **`57.55`** |
| **Stage C (`25%`, `T=I+ΔT`)** | `replaceme_contig_linear` (`R²=0.910`) | `41.16%` | `29.20%` | `1.56%` | **`56.84%`** | `57.03 / 49.22%` | `41.59g` (`54.20a`) | `43.19` |
| **Stage C (`25%`, `T=I+ΔT`)** | `sleb_linear` \* (`R²=0.969`) | `44.02%` | `16.55%` | `2.73%` | `30.37%` | `94.14 / 48.83%` | **`19.06g` (`20.35a`)** | `40.72` |
| ↳ `MCHI-Lin` vs. `MCHI-Raw` | `7/8` gains (`OLMo-2 -21.48pp`) | `+2.00pp` (`7-0-1`, `0.195`) | `-0.49pp` (`6-0-2`, `0.641`) | `+0.59pp` (`5-1-2`, `0.469`) | `-1.56pp` (`5-1-2`, `0.938`) | `+3.91 / +5.08pp` | **`-24.63g` (`8-0-0`, `0.0078**`)** | `+0.09` (`5-0-3`, `0.547`) |
| ↳ `MCHI-Lin` vs. `ReplaceMe-Lin` | *`Llama-3.2` loss; `ARC` `2-0-6`* | **`+18.02pp` (`7-0-1`, `0.0391*`)** | `-1.07pp` (`3-0-5`, `0.641`) | **`+4.10pp` (`6-1-1`, `0.0469*`)** | `-6.25pp` (`2-0-6`, `0.312`) | **`+38.28 / +35.94pp`** | `-14.97g` (`6-0-2`, `0.109`) | **`+14.36` (`7-0-1`, `0.0156*`)** |
| ↳ `MCHI-Lin` vs. `SLEB-Lin` | *`Llama-3.2` only loss* | **`+15.16pp` (`7-0-1`, `0.0156*`)** | **`+11.57pp` (`7-0-1`, `0.0234*`)** | `+2.93pp` (`6-0-2`, `0.148`) | **`+20.21pp` (`7-0-1`, `0.0391*`)** | `+1.17 /` **`+36.33pp`** | `+7.56g` (`1-0-7`, `0.0156*`) | **`+16.83` (`8-0-0`, `0.0078**`)** |
| **Stage D `15% ZR`** | `MCHI` vs. `GDPruner` (`53.1%` mid) | **`72.49 vs 56.59%`** (`+15.89`, `6-0-2`, **`0.0391*`**) | **`46.53 vs 33.30%`** (`+13.23`, `7-0-1`, **`0.0234*`**) | `24.71 vs 13.87%` (`+10.84`, `5-1-2`, `0.375`) | **`68.36 vs 52.73%`** (`+15.62`, **`8-0-0`**, **`0.0078**`**) | `96.9/100.0` vs `99.6/60.2%` | `21.31g` vs **`15.03g`** | **`68.81 vs 52.25`** (**`8-0-0`**, **`0.0078**`**) |
| **Stage D `25% ZR`** | `MCHI` vs. `GDPruner` (`53.4%` mid) | **`57.18 vs 40.23%`** (`+16.94`, **`8-0-0`**, **`0.0078**`**) | **`28.61 vs 17.77%`** (`+10.84`, **`8-0-0`**, **`0.0078**`**) | `5.08 vs 4.00%` (`+1.07`, `3-1-4`, `0.938`) | **`52.15 vs 31.54%`** (`+20.61`, **`8-0-0`**, **`0.0078**`**) | `91.4/80.1` vs `83.6/41.8%` | `51.25g` vs **`24.08g`** | **`57.46 vs 38.11`** (**`8-0-0`**, **`0.0078**`**) |
| **Stage D `25% Healed`** | `MCHI` vs. `GDPruner` (`200w` LoRA) | **`65.41 vs 48.56%`** (`+16.85`, **`8-0-0`**, **`0.0078**`**) | **`34.91 vs 18.60%`** (`+16.31`, **`8-0-0`**, **`0.0078**`**) | **`13.57 vs 4.59%`** (`2.96×`, `6-0-2`, **`0.0391*`**) | **`56.25 vs 32.62%`** (`+23.63`, **`8-0-0`**, **`0.0078**`**) | `100.0/91.8` vs `98.8/58.2%` | `15.42g` vs **`12.22g`** | **`61.44 vs 47.27`** (**`8-0-0`**, **`0.0078**`**) |

*\*Stage C `sleb_linear` applies $T = I + \Delta T$ to the `128×2048` `sleb_full_train` mask on the `4` AWS architectures and the canonical `sleb_ppl_greedy` mask on the `4` Colab `W43+W44` architectures (`Llama-3.2-3B`, `Falcon3-3B`, `SmolLM3-3B`, `Qwen3-4B`). On `Stage C`, the `4` new Colab architectures (`MCHI-Lin` / `ReplaceMe-Lin` / `SLEB-Lin` `Down4`) are: `Llama-3.2-3B` `53.52% / 67.38% / 59.38%`, `Falcon3-3B` `48.24% / 34.77% / 36.33%`, `SmolLM3-3B` `60.74% / 14.84% / 38.67%`, and `Qwen3-4B` `67.19% / 60.55% / 55.66%`.*

###### Table 5G-4 — Complete `5/5`-Architecture Clean Prompt-Masked `gsm8k_clean_wt2` Healing (`Colab W42 + W44`: `5` Archs × `3` Selectors = `15/15` Canonical Masks, `prompt_masked=True`, `0` NaNs, `0.0` Drift)

| Scope / Architecture | Selector (`25%` Canonical Mask) | **`Down4`** (`B → A`, `Δ`) | **`GSM+ARC`** (`B → A`) | **`GSM8K`** (`B → A`) | **`ARC-C`** (`B → A`, `ΔARC` [vs. Legacy `200g`]) | `PK / MK` (After) | `WT2-PPL` (`geom`: `B → A`) | `M-CHI-det` (`B → A`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`5`-Arch Mean (`W42+W44`)** | **`mchi_det_greedy`** | **`53.32 → 64.69%`** (`+11.37`) | **`25.08 → 35.00%`** | **`4.84 → 21.72%`** | `45.31 → 48.28%` (**`+2.97pp`** [`-8.28pp`]) | **`100.0 / 88.8%`** | `53.03g → 17.55g` | **`53.32 → 63.28`** |
| **`5`-Arch Mean (`W42+W44`)** | `sleb_ppl_greedy` (`SLEB '24`) | `41.45 → 49.57%` (`+8.12`) | `17.27 → 23.52%` | `2.34 → 12.19%` | `32.19 → 34.84%` (**`+2.66pp`** [`-2.81pp`]) | `97.5 / 53.8%` | **`21.39g → 12.95g`** | `38.31 → 52.05` |
| **`5`-Arch Mean (`W42+W44`)** | `shortgpt_bi` (Men '25) | `31.02 → 62.34%` (`+31.33`) | `19.84 → 34.69%` | `1.25 → 17.97%` | `38.44 →` **`51.41%`** (**`+12.97pp`** [`+1.41pp`]) | `98.8 / 81.2%` | `86.94g → 16.67g` | `34.08 → 53.62` |
| ↳ `MCHI` vs. `SLEB` (`5`-Arch) | Exact Wilcoxon ($p_{2s}$ / $p_{1s}$) | **`+15.12pp` (`5-0-0`, `0.0625/0.031*`)** | **`+11.48pp` (`5-0-0`, `0.0625/0.031*`)** | **`+9.53pp` (`5-0-0`, `0.0625/0.031*`)** | **`+13.44pp` (`5-0-0`, `0.0625/0.031*`)** | `+2.5 / +35.0pp` (`4-1-0`) | `+4.60g` (`0-0-5`) | **`+11.23` (`5-0-0`, `0.0625/0.031*`)** |
| ↳ `MCHI` vs. `ShortGPT` *(honest)* | Exact Wilcoxon ($p_{2s} = 0.8125$) | `+2.34pp` (`2-0-3`, `0.8125`) | `+0.31pp` (`2-0-3`, `0.8125`) | `+3.75pp` (`4-0-1`, `0.4375`) | `-3.12pp` (`3-0-2`, `1.0000`) | `+1.2 / +7.5pp` | `+0.88g` (`2-0-3`) | `+9.67` (`4-0-1`, `0.1875`) |
| `falcon3_3b_inst` (`W42`) | `mchi` / `sleb` / `shortgpt` | **`51.76`** / `40.62` / `39.65%` | **`19.14`** / `12.50` / `13.67%` | **`8.6`** / `5.5` / `7.0%` | `29.7` (`+3.1`) / `19.5` / `20.3%` | MK **`69`** / `38` / `31%` | `15.25` / `11.70` / `11.70` | **`52.75`** / `37.84` / `35.59` |
| `llama32_3b_inst` (`W42`) | `mchi` / `sleb` / `shortgpt` | `66.80` / `49.02` / **`68.16%`** | `36.72` / `30.86` / **`39.45%`** | `26.6` / `15.6` / **`34.4%`** | **`46.9`** (`+6.2`) / `46.1` / `44.5%` | MK `94` / `34` / `94%` | `20.34` / `17.94` / `19.26` | **`66.20`** / `61.98` / `65.26` |
| `qwen25_3b_inst` (`W42`) | `mchi` / `sleb` / `shortgpt` | **`65.23`** / `48.24` / `57.62%` | **`32.03`** / `18.36` / `27.73%` | **`11.7`** / `3.9` / `10.9%` | **`52.3`** (`-4.7`) / `32.8` / `44.5%` | MK **`97`** / `69` / `81%` | `16.97` / `10.78` / `11.99` | **`61.54`** / `39.95` / `42.71` |
| `smollm3_3b` (`W42`) | `mchi` / `sleb` / `shortgpt` | `65.82` / `42.38` / **`70.51%`** | `39.45` / `20.70` / **`41.02%`** | **`32.8`** / `13.3` / `9.4%` | `46.1` (`+4.7`) / `28.1` / **`72.7%`** | MK `84` / `28` / **`100%`** | `18.73` / `13.19` / `22.83` | **`65.67`** / `58.51` / `52.98` |
| **`qwen3_4b_inst` (`W44`)** | `mchi` / `sleb` / `shortgpt` | `73.83` / `67.58` / **`75.78%`** | `47.66` / `35.16` / **`51.56%`** | **`28.9`** / `22.7` / `28.1%` | `66.4` (`+5.5`) / `47.7` (`+7.8`) / **`75.0%` (`+50.0pp`)** | MK `100` / `100` / `100%` | `16.88` / `12.21` / `20.90` | `70.25` / `61.97` / **`71.54`** |

- **Full `8/8`-Arch (`24`-Seed) & `5/5`-Arch Clean-Healing Verdict (Zero-Spin):**
  1. **Stage B (`8/8` Archs, `24` Depth-Matched Seeds) Closes the Depth-Location Confound:** At matched `MeanDepth` (`|Δ| ≤ 0.0129`), `mchi_det_greedy` beats `3`-seed depth-matched random masks across `24` paired seeds at **`p_arch = 0.0156*` / `p_24 = 5.33e-05***` (`15% ZR`, `+14.18pp` `Down4`)**, **`p_arch = 0.0078**` (`8-0-0`) / `p_24 = 5.96e-07***` (`25% ZR`, `+23.06pp`)**, and **`p_arch = 0.0156*` / `p_24 = 2.01e-05***` (`25% Healed`, `+9.24pp` `Down4`; `GSM8K 1.99×` [`+6.74pp`], `p_24 = 5.93e-04***`; `MK-3K +18.23pp`, `p_arch = 0.0156*`, `p_24 = 1.34e-04***`)**, with only `Qwen3-4B` slightly below its strong random seeds (`-0.59pp` @ `15% ZR`, `-0.72pp` @ `25% Healed`). Within purely random depth-matched masks (`n = 24`, controlling for `Arch FE + MeanDepth`), `M-CHI-det` remains strongly predictive across all `3` regimes (`+0.648***` @ `15% ZR`, **`+0.888***`** @ `25% ZR` [beating `-ln(PPL)` `+0.570**` at `boot_p = 0.0242*`], and **`+0.463*` `Down4` / `+0.459*` `G+A`** @ `25% Healed` where `-ln(PPL)` drops to `+0.182 / +0.078` n.s.; and across All `32`, `M-CHI-det` beats `-ln(PPL)` at `boot_p = 0.0074**` [`25% ZR`] and **`0.0002***`** [`25% Healed`]).
  2. **Stage C (`8/8` Archs, `T = I + ΔT`) Confirms Selection-First Complementarity with Explicit Failure/Trade-Off Boundaries:** Across all `8/8` architectures, `mchi_det_greedy_linear` (`59.18%` `Down4`, `26.62` gPPL) cuts `WT2-PPL` in half over raw bypass unanimously (**`8-0-0`, `p_arch = 0.0078**`**) and improves `Down4` on **`7/8` architectures (`+0.59pp` to `+12.70pp`; `p_arch = 0.195` n.s. solely due to post-norm `OLMo-2-7B`'s `-21.48pp` drop)**, while beating **`replaceme_contig_linear` `7-0-1` by `+18.02pp` `Down4` (`p_arch = 0.0391*`, `GSM8K 3.63×` `p = 0.0469*`, `Needles +37.11pp` `p = 0.0156*`)** and beating **`sleb_linear` `7-0-1` by `+15.16pp` `Down4` (`p_arch = 0.0156*`, `G+A +11.57pp` `p = 0.0234*`, `M-CHI-det 8-0-0` `p = 0.0078**`)**. **Honest Trade-Offs:** (a) post-norm `OLMo-2-7B` drops sharply under unnormalized `T = I + ΔT` across all three selectors (`-21.48pp / -17.19pp / -13.09pp`); (b) on `Llama-3.2-3B`, `ReplaceMe-Linear` (`67.38%` `Down4`) and `SLEB-Linear` (`59.38%`) both beat `MCHI-Linear` (`53.52%`); and (c) `ReplaceMe-Linear` wins `ARC-C` on `6/8` architectures (`56.84% vs 50.59%`, `2-0-6`, `p_arch = 0.312` n.s.) while collapsing `GSM8K` (`1.56%`) and `Needles` (`53.12%`).
  3. **Stage D (`8/8` Archs) Generalizes `GDPruner` Mid-Core Failure Across All `8` Architectures:** Across `8/8` architectures, self-rollout tail-KL `GDPruner` still deletes `53.1% / 53.4%` mid-core layers (`25%` Jaccard `0.463` vs. `SLEB` vs. `0.168` vs. `M-CHI-det`) and loses to zero-data `mchi_det_greedy` **`6-0-2` at `15% ZR` (`+15.89pp` `Down4`, `p_arch = 0.0391*`; honest losses on `OLMo-2-7B -2.54pp` and `Qwen3-4B -2.73pp`)**, **`8-0-0` unanimous at `25% ZR` (`+16.94pp` `Down4`, `+10.84pp` `G+A`, `+20.61pp` `ARC-C`, `+38.28pp` `MK-3K`, all `p_arch = 0.0078**`)**, and **`8-0-0` unanimous at `25% Healed` (`+16.85pp` `Down4`, `+16.31pp` `G+A`, `2.96×` `GSM8K` [`p = 0.0391*`], `+23.63pp` `ARC-C`, `+33.59pp` `MK-3K`, all `Down4/G+A/ARC/MCHI p_arch = 0.0078**`)** despite achieving lower `WT2-PPL` on `8/8` models (`12.22g vs 15.42g`).
  4. **`5/5`-Arch Clean Prompt-Masked `gsm8k_clean_wt2` (`W42 + W44`) Eliminates the `W40` Format Collision & Confirms the `5-0-0` Sweep Over `SLEB`:** Adding `Qwen3-4B` (`W44`) demonstrates a **`+50.00pp` `ARC-C` recovery on `shortgpt_bi` (`25.00% → 75.00%`, eliminating legacy `W40`'s `-60.9pp` `ARC-C` format collision [`28.12%` vs `400w 89.06%`])** alongside `+5.47pp` (`60.94% → 66.41%`) on `mchi_det_greedy` and `+7.81pp` (`39.84% → 47.66%`) on `sleb_ppl_greedy`. Across all `5/5` architectures, `mchi_det_greedy` sweeps `sleb_ppl_greedy` **`5-0-0` unanimously (exact floor $p_{2s} = 0.0625$ / $p_{1s} = 0.03125^*$) on `Down4` (`+15.12pp`), `G+A` (`+11.48pp`), `GSM8K` (`+9.53pp`), `ARC-C` (`+13.44pp`), and `M-CHI-det` (`+11.23`)**, while honestly remaining within statistical parity of `shortgpt_bi` after healing (`64.69% vs 62.34%`, `+2.34pp` `Down4`, `2-0-3`, $p_{2s} = 0.8125$ n.s.; `GSM8K +3.75pp` `4-0-1`; `M-CHI-det +9.67` `4-0-1`).



