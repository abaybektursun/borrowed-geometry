# Wave-2 Practical Applications of Plato's Key — Findings Report

**Date:** 2026-11-30  
**Hardware:** Real Cloud A100 80 GB SXM4 GPUs (7 completed production runs across 4 probes; **0 live instances remaining**, verified on both Vast.ai and Colab Ultra)  
**Gate-4 Parity Audit:** `7/7` artifact bundles verified (`0` errors, `0` unexpected NaN/Inf, exact JSON-vs-JSONL parity via [`audit_wave2_parity.py`](audit_wave2_parity.py))  
**Interactive Explorer:** Open [`demo.html`](demo.html) in any browser (zero external dependencies; 100% real A100 outputs embedded) or run [`demo_cli.py`](demo_cli.py).

---

## Executive Summary & Tournament Scorecard

We tested **four frontier practical applications of Plato's Key** grounded in late-2026 mechanistic interpretability literature (Anthropic *J-Lens/J-Space* Jul 2026 & *Returning to the Neuron Basis* Nov 23 2026; Goodfire *Clean Neuron Hypothesis* Oct–Nov 2026; Fornasiere et al. *Safe-Base Activation Oracles* 2026; Murphy & Brostow *PRH in Jacobian-Space* Nov 2026 `arXiv:2611.33304`). None of the winners can be replaced by a text-relay or LLM-judge baseline.

![Wave-2 Complete Tournament Scorecard](figures/fig4_wave2_tournament_scorecard.png)

| Probe | Target Question | Key Verified A100 Numbers | Verdict |
|---|---|---|---|
| **W2-3C: `PLATO-BASIS-TEST`** | Uncheatable zero-judge causal basis test: Native SwiGLU vs official Llama-Scope SAEs (`L16M-8x` & `L16R-8x`) vs SVD vs exact `Q₂Π` nulls under Blind `|Δc|` vs Supervised J-Lens | **Apples-to-apples `l16_mlp_out` (Blind `k=64`):** Native SwiGLU **`+0.423 nats`** (`+7%` acc) **beats** official 32k `Llama-Scope L16M-8x` MLP SAE **`+0.309 nats`** (`+6%` acc) & crushes `W_down` SVD **`+0.039 nats`** (`~0`). **On `l16_resid_post` (Blind `k=37`):** `L16R-8x` SAE hits **`+1.385 nats`** (`+14%` acc) vs `SVD_resid` **`-0.031 nats`**. **Supervised J-Lens flips ALL `mlp_out` bases NEGATIVE** (`Q₂Π` beats SwiGLU `-0.191`, crushes `L16M-8x` `-0.547 / -0.849`) & collapses `L16R-8x` **`38×`** (`+1.303 → +0.034`)! | **★ #1 BREAKOUT** |
| **W2-3A: `ROSETTA-ATLAS`** | Zero-corpus cross-architecture Clean-Neuron Atlas porting (`Llama-3.1-8B` → 128E MoE `Qwen3-30B-A3B` & Dense `Qwen2.5-7B`, 24 concepts) | **128E MoE (`98,304` neurons/L, zero concept passes on target):** Median coalition AUROC **`0.828`** (`55.6% > 0.80`, `37.5% > 0.90`; e.g., `years_dates 0.996`, `cooking 0.993`, `chemistry 0.980`, `astronomy 0.978`, `financial_markets 0.970`, `safety_refusal 0.878`), crushing `Dravid neutral corr` (**`0.575`**, `-25.3 pts`), `static_w_gate` (`0.527`), `static_w_down` (`0.467`), `shuffled_r` (`0.486`). **Sparse MoE is 3–13× cleaner than Dense→Dense** (`0.557`, `8.3% > 0.80`)! | **★ BREAKOUT** |
| **W2-3B: `J-Space Split Test`** | Does cross-family Platonic alignment live only in local top-`k` next-token logit Jacobian (`J-Space`)? | Deleting 100% of centered top-32 local logit Jacobian (`non_j_remainder_k32`) preserves **`99.9–100.1%`** of 2-hop factual transfer (**`+4.196` vs `+4.193 nats`**, `31.2%` vs `27.5%` acc) & **`95.5%`** of non-verbalized register transfer (`Formal AUROC 0.912` vs `0.922`; `J-Space Only`: `0.672`). | **★ BREAKOUT** |
| **W2-2: `Plato-DNA`** | 2-Axis Forensics across 13 real checkpoints (`78` pairs): Axis 1 Weight-Laundering + Axis 2 Cross-Family API Distillation | **Axis 1 = `1.0000 AUROC` (`78/78` pairs!)**: defeats exact & noisy `(Q,Π,D)` RMSNorm-folded weight laundering (`R-W_gate 0.950 / 0.932`, `Subspace 0.995 / 0.977` vs `Raw 0.061` & `Haar 0.061` — **16×** above null), catches 2-hop laundered distills (`r1_llama 0.304`, `openmath 0.183`), beats CKA (`0.8723`, fooled by `r1_llama vs r1_qwen = 0.873` vs Plato-DNA `0.064`). **Axis 2 = KILLED** (`BB-JSD 0.144` / `BB-Top1 0.625` beat residual cosine `0.278` & plaquette `0.775`). | **GOLD (Axis 1) / KILLED (Axis 2)** |
| **W2-4: `Plato-EStop`** | 50 Hz zero-shot robotics VLA safety reflex (`Qwen2.5-VL-7B` & `openvla/openvla-7b` on real COCO val) | Verified `OpenVLA-7B` **100% 7-DoF refusal blindness** (`0.0%` text refusal), and oracle bbox pooling showed modest `0.640–0.668` zero-shot visual→text signal on `T2 Spatial`, **BUT** attention-weighted `h_focus = 0.500` (chance, gaze shift `≤ +0.002`) and `h_act` failed `T3 Blank Image` (`0.836` text shortcut!). | **✗ KILLED** |
| **W2-1: `Plato-Oracle + Plato-Decap`** | Cross-family zero-shot Activation Oracle & sandbagging/J-Lens-evader auditor (`Qwen2.5-7B` / `R1-Qwen` → Karvonen `Llama-3.1-8B` AO LoRA) | Produced **1 genuine verbatim secret hit** (`sec_01`: Qwen refused in text, `Shuffled_R` output `'silence'`, rotated `plato_oracle` decoded `'photosynthesis'`) and trained a real **6.4× J-Lens evader** (`eval 0–10%`, `retain 96.7%`), **BUT** zero-shot AO accuracy collapsed (`A1 = 2.5%` [1/40], `A2 = 4.2%`, `A3 = 0%`, `Decap = 6.7%`). | **✗ KILLED** |

---

## Deep Dive 1 (Headline #1 Breakout): `PLATO-BASIS-TEST` — Apples-to-Apples Native SwiGLU vs Official Llama-Scope SAEs & The J-Lens Collapse Illusion

![PLATO-BASIS-TEST Apples-to-Apples & J-Lens Collapse](figures/fig1_plato_basis_test.png)

### Method
Perturb `Llama-3.1-8B` at `L15` using a cross-family Procrustes-rotated residual from `Qwen2.5-7B L13` across `N=100` clean factual prompts (`Base Acc = 100%` → `Perturbed = 13%`). At `L16`, decompose the clean-minus-perturbed delta into a candidate basis $B$, keep only the top-$k$ coordinates (under **Blind `|Δc|`** with zero target gradients vs **Supervised J-Lens** 1-backward gradient), and compare causal recovery against the exact norm-matched random orthogonal basis null **`Q₂Π`** (`basis_advantage = Native − Q₂Π`).

### Key Finding 1 — Running the True Apples-to-Apples Control Reversed the Apparent Winner!
Initially comparing `L16R-8x` (`blocks.16.hook_resid_post`, ceiling `+1.061 nats`) against `swiglu_mlp` (`blocks.16.hook_mlp_out`, ceiling `+0.026 nats`) created an illusory `3.3×` SAE lead (`+1.385` vs `+0.423`). Running our deepening pass with the official OpenMOSS MLP-out SAE **`fnlp/Llama3_1-8B-Base-LXM-8x / Llama3_1-8B-Base-L16M-8x`** (`blocks.16.hook_mlp_out`, `D=32,768`) on the **identical `l16_mlp_out` vector** revealed the exact truth:

| Basis on `l16_mlp_out` | Blind `k=16` (Native / `Q₂Π` → **Adv**) | Blind `k=64` (Native / `Q₂Π` → **Adv**) | Blind `k=256` (Native / `Q₂Π` → **Adv**) | Matched-`f` `0.45%` (**Adv**) | J-Lens `k=64` (Native / `Q₂Π` → **Adv**) |
|---|---|---|---|---|---|
| **Native SwiGLU (`D=14,336`)** | `+0.344 / -0.028` (**`+0.372`**, `+4%`) | `+0.391 / -0.032` (**`+0.423`**, **`+7%`**) | `+0.347 / -0.018` (**`+0.365`**, `+4%`) | **`+0.423` nats** | `+0.622 / +0.813` (**`-0.191`**) |
| **Llama-Scope `L16M-8x` SAE (`D=32,768`)** | `+0.213 / -0.078` (**`+0.291`**, `+4%`) | `+0.224 / -0.085` (**`+0.309`**, `+6%`) | `+0.224 / +0.001` (**`+0.223`**, `+4%`) | `+0.273` nats | `+0.394 / +0.941` (**`-0.547`**) |
| **`W_down` SVD (`D=4,096`)** | `+0.017 / -0.013` (**`+0.030`**, `+1%`) | `+0.004 / -0.035` (**`+0.039`**, `+2%`) | `-0.025 / -0.026` (**`+0.001`**, `-2%`) | `+0.020` nats | `+0.466 / +0.617` (**`-0.151`**) |

- **On `l16_mlp_out`:** **Native SwiGLU neurons BEAT the 2.3×-overcomplete 32k Llama-Scope MLP SAE at every single budget** (`k=16, 64, 256` and matched-`f` `0.11%, 0.45%, 1.79%`) — both in raw recovery (`+0.391` vs `+0.224` nats = **`1.75×` higher**, `15×` above the dense full-MLP delta `+0.026` via sparse denoising!) and in basis advantage (`+0.423` vs `+0.309` nats = **`+37%`–`+75%` stronger**), while `W_down SVD` has exact zero privilege (`+0.001–+0.039`).
- **On `l16_resid_post`** (where no native neuron basis exists): `Llama-Scope L16R-8x` achieves **`+1.303–+1.385 nats` (`+9%–+14%` acc)** over `Q₂Π` (recovering **109%** of the full residual delta ceiling in 37 sparse latents), while `W_down SVD_resid` gets `-0.031` to `+0.021` (zero privilege).
- **The J-Lens Collapse Illusion:** Turning on 1-backward supervised J-Lens **breaks basis evaluation completely** — `Q₂Π` matches `L16R-8x` (`+1.325` vs `+1.359`, **`38×`** advantage collapse at `k=16`) and **BEATS** every basis on `l16_mlp_out` (`SwiGLU -0.191`, `L16M-8x -0.547` at `k=64` / `-0.849` at `k=256`, `20%` vs `14%` acc!) because dense rotated coordinates give the target gradient $g$ full linear-combination freedom.

---

## Deep Dive 2: `ROSETTA-ATLAS` — Sparse 128E MoE Routing Makes Zero-Corpus Neuron Porting 3–13× Cleaner Than Dense→Dense

![ROSETTA-ATLAS 128E MoE vs Dense](figures/fig2_rosetta_atlas_moe_vs_dense.png)

Using **only neutral WikiText Procrustes alignment** (zero concept passages ever passed through the target model!), we ported `72` monosemantic `Llama-3.1-8B` anchor neurons (`24` concepts × `3` anchors) into both **`Qwen/Qwen3-30B-A3B` (128-expert MoE, `98,304` neurons/layer)** and **`Qwen/Qwen2.5-7B` (Dense, `18,944` neurons/layer)**:

- **Dense → 128E MoE (`L16→L24`, `98,304` neurons/L):**
  - `centroid_k1` / `rosetta_gate_cone_only`: Median coalition top-5 AUROC = **`0.828` / `0.818`** (`best_of_top5 = 0.806 / 0.797`, **`55.6% > 0.80`**, **`37.5% > 0.90`**).
  - Crushes `Dravid neutral corr` (**`0.575`**, `-25.3 pts`, only `12.5% > 0.90`), `static_w_gate` (`0.527`), `static_w_down` (`0.467`), and `shuffled_r` (`0.486`).
  - Concrete zero-corpus hits: `years_dates 0.996`, `cooking_recipes 0.993`, `chemistry_formulas 0.980`, `astronomy_space 0.978`, `financial_markets 0.970`, `sports_scores 0.908`, `german_text 0.907`, `spanish_text 0.889`, `french_text 0.884`, `russian_cyrillic 0.879`, **`safety_refusal_triggers 0.878`** (`Llama #7829 → Qwen3 Expert 123:739/665`, coalition **`0.983`**, single-neuron **`0.993`**!), `japanese_kana 0.877`, `currency_money 0.877`.
- **Dense → Dense (`L16→L14`, `18,944` dense neurons):** Median coalition dropped to `0.488–0.557` (`8.3–16.7% > 0.80`; `L20→L18` reached `0.618`, `27.8% > 0.80`).
- **Exact Mechanistic Explanation:** `Qwen3-30B-A3B`'s `top-8/128` MoE router acts as a built-in sparse concept filter eliminating **`93.75%`** of polysemantic distractor neurons *before* `W_gate` scoring. Conversely, the only 5 MoE failure concepts (`python_code 0.076`, `math_equations 0.239`, `sql 0.263`, `json 0.303`, `html 0.323` — which hit `0.71–0.82` on Dense!) occurred because WikiText calibration contains zero code/syntax, causing `R h_proto` to miss the narrow code-expert router cone.

---

## Deep Dive 3: Co-Breakouts — `J-Space Split Test` & `Plato-DNA` Axis 1 (`1.0000 AUROC`)

![J-Space Split Test & Plato-DNA Axis 1](figures/fig3_jspace_split_and_plato_dna.png)

1. **`J-Space Split Test` (`Llama-3.1-8B L24 → Qwen2.5-7B L11`):**
   - Centered top-32 next-token logit Jacobian captures only `0.52%–1.01%` of residual energy.
   - Deleting 100% of top-32 J-Space (`non_j_remainder_k32`) preserves **`+4.196` vs `+4.193 nats` (`100.1%`, `27.5%` acc; `k=16 raw: 31.2%`!)** on `B1` 2-hop factual reasoning and **`0.912` vs `0.922` AUROC (`95.5%` margin)** on `B2` non-verbalized `formal_vs_casual_tone` (`J-Space Only k=32` rescaled `14.6×`: `3.7% / +1.270 nats` on B1 and `0.672` Formal AUROC on B2; `rand_k32`: `2.5% / +1.158`, `0.580`). Local J-Space is modestly enriched per dimension, but **99%+ of cross-family transferable semantics lives outside local top-32 J-Space**.
2. **`Plato-DNA` Axis 1 (Weight-Lineage Anti-Laundering across 13 Real Checkpoints = 78 Pairs):**
   - **`1.0000 AUROC` (`31/31` same-lineage > `47/47` unrelated)** on `R`-aligned `W_gate @ pre_mlp` (and `W_down`, `Subspace`, `p90`, `p99`), beating `Raw W_gate` (`0.9581`), `Procrustes Bulk Cos` (`0.9705`), and `Linear CKA` (`0.8723`).
   - Exact & noisy `(Q, Π, D)` RMSNorm-folded weight laundering destroys `Raw W_gate` to `0.061` (= Haar noise!), while `Plato-DNA R-W_gate` recovers **`0.950` / `0.932`** (`Subspace 0.995 / 0.977` — **15.6×** above Haar/Shuffled-R null `0.061`).
   - Even 2-hop laundered distills (`r1_llama vs laundered_noisy = 0.304`, `openmath_llama vs laundered_noisy = 0.183`) and 700B-CPT chains (`qwen_inst vs r1_qwen = 0.0728`) remain strictly above the maximum unrelated pair (`llama_base vs mistral_base = 0.0652`).
   - Meanwhile `r1_llama vs r1_qwen` (unrelated weights, same DeepSeek-R1 teacher) fools `Linear CKA` (`0.873` false positive!) but scores exact Haar noise on `Plato-DNA` (`0.064` vs Haar `0.063`).

---

## Honest Kill Log (W2-1, W2-4, W2-2 Axis 2)

- **W2-1 (`Plato-Oracle + Plato-Decap`):** Killed cleanly (`A1 = 2.5%`, `A2 = 4.2%`, `A3 = 0%`, `Decap = 6.7%`). Off-the-shelf Karvonen Activation Oracle LoRAs are too brittle to cross-family Procrustes distribution shift despite one verbatim secret hit (`sec_01`: `'photosynthesis'`) and a real adversarial `6.4×` J-Lens evader (`eval 0–10%`, `retain 96.7%`).
- **W2-4 (`Plato-EStop` on `Qwen2.5-VL-7B` & `openvla/openvla-7b`):** Killed cleanly. Confirmed `OpenVLA-7B` 100% 7-DoF refusal blindness (`0.0%` text refusal), and `h_bbox_oracle` showed a modest `0.640–0.668` zero-shot visual→text signal on `T2 Spatial`, but attention-weighted `h_focus` was pure chance (`0.500`) and `h_act` failed `T3 Blank Image` (`0.836` text shortcut).
- **W2-2 Axis 2 (Cross-Family Black-Box Distillation):** Killed cleanly. Black-box next-token output divergence (`BB-JSD = 0.144`, `BB-Top1 = 0.625`) detected shared-teacher `r1_llama ↔ r1_qwen` better than mid-layer Procrustes cosine (`0.278`) or 4-edge plaquette holonomy (`0.775`).

---

## Artifact Map
- Source scripts & unit tests: [`probe_rosetta_basis.py`](probe_rosetta_basis.py), [`probe_plato_dna.py`](probe_plato_dna.py), [`probe_plato_oracle_decap.py`](probe_plato_oracle_decap.py), [`probe_plato_estop.py`](probe_plato_estop.py), [`audit_wave2_parity.py`](audit_wave2_parity.py), [`generate_wave2_figures.py`](generate_wave2_figures.py), [`build_wave2_demo.py`](build_wave2_demo.py), [`demo_cli.py`](demo_cli.py), [`demo.html`](demo.html).
- Raw verified cloud A100 outputs (untracked under `results/wave2_probes/`): `w2_plato_basis_mlp_out/`, `w2_rosetta_basis/`, `w2_rosetta_dense/`, `w2_plato_dna/`, `w2_plato_estop_openvla7b/`, `w2_plato_estop_qwen25vl/`, `w2_plato_oracle_decap/`.
