# Wave-3 Frontier Results: Zero-Corpus MoE Neuron Porting, The J-Lens Sparsity Inversion Theorem, & The Dual-Family Two-Site Law

**Date:** `2026-11-30`  
**Verification:** Gate-4 Deterministic Parity Audit **PASSED** (`1,476 / 1,476` JSON-vs-JSONL checks, `0` errors, `0` warnings; [`audit_wave3_parity.py`](audit_wave3_parity.py)) · Unit Tests **`36 / 36` passing** · Gate-5 Clean-Context Two-Panelist Epistemic Audit completed and integrated verbatim into [`CLAIMS.md`](CLAIMS.md) and [`THEORY_SYNTHESIS.md`](THEORY_SYNTHESIS.md) (`v2.0`).  
**Interactive Artifacts:** Zero-dependency browser explorer [`demo.html`](demo.html) · CLI verifier [`demo_cli.py`](demo_cli.py) (`python3 studies/wave3_frontier/demo_cli.py --track all`).

---

## Executive Summary

Wave-3 tested three tightly coupled questions at the frontier of mechanistic interpretability (following the November 2026 *"Return to the Neuron Basis"* and *Jacobian/J-Lens* literature) under a pre-registered specification ([`SPEC_WAVE3.md`](SPEC_WAVE3.md)) across **5 model architectures** (`Meta-Llama-3.1-8B`, `Qwen2.5-7B`, `OLMoE-1B-7B-0924`, `Qwen3-30B-A3B`, `Gemma-2-9B`) and **26 official `Llama-Scope` & `Gemma-Scope` SAE cells**:

1. **Track B — Theorem 1 (Supervised 1-Backward J-Lens FGSM Leakage & Write-Norm-Matched Sparsity Inversion):**
   - Selecting sparse basis atoms with 1-backward supervised target gradients (`argmax (g · w_j) Δc_j`, matching RelP / J-Lens attribution) leaks target-label information via 1-step FGSM: **pure Gaussian noise `ε ~ N(0, I_D)` containing 0% factual signal** fabricates **`+0.71` to `+7.36 nats`** at write-norm-matched scale (`+0.10` to `+3.77 nats` **even raw without rescaling!**), matching or beating real `Δc` in `90 / 108` cells across both `Llama-3.1-8B` (SwiGLU) and `Gemma-2-9B` (GeGLU).
   - At write-norm-matched scale, supervised J-Lens systematically inverts sparse-basis rankings against denser rotated `Q_{2Π} ∈ O(D)` in **`81 / 84`** `mlp_out` cells and degrades `10 / 12` cross-family `resid_post` cells by `>5×`, deepening monotonically with sparsity `√(D/L₀)` on `Gemma-2-9B L20` (**`-0.639` [`16k, L0=68`] → `-0.851` [`131k, L0=68`] → `-0.956` [`131k, L0=30`]**). Label-free **Blind `|Δc|`** and sign-free **Unsupervised J-Lens (`J_top16`)** produce **`0` directional inversions** on all positive-ceiling cells.
2. **Track B — The De-Confounded Dual-Family Two-Site Law (`in_dist_cf`, `|ΔFVU| <= 0.046`):**
   - Eliminating the cross-family OOD-FVU confound (`|FVU_pert - FVU_clean| <= 0.046`) reveals a clean architectural split replicated across BOTH SwiGLU (`Llama-3.1-8B`) and GeGLU+Post-FFN-RMSNorm (`Gemma-2-9B`):
     - **At active factual-enrichment `mlp_out` sites:** Native MLP neurons beat official `8x/16k` MLP SAEs at `k=64` on **both** families — `Llama-3.1-8B L16` SwiGLU **`+0.799 nats`** (`adv_Qresid = +0.651`, `η_64 = 1.55`, exceeding full-MLP ceiling `+0.516` via sparse denoising!) beats BOTH `Llama-Scope 8x` (`+0.462`, `+0.313`) AND `131k`-wide `32x` (`+0.478`, `+0.324`, closing only `5%` of the gap despite `4×` width); `Gemma-2-9B L10` exact pre-norm GeGLU **`+0.317 nats`** (`+0.251`) and linearized post-norm GeGLU **`+0.287 nats`** (`+0.226`) both beat official `Gemma-Scope 16k` (`+0.230`, `+0.186`).
     - **At `resid_post` sites:** Official SAEs dominate the accumulated cross-layer stream (`Llama L16 32x`: **`+4.276 nats`**, `adv_Qr = +3.602`; `Gemma-2 L20 131k`: **`+9.628 nats`**, `adv_Qr = +8.756`), crushing `W_down SVD`.
3. **Track A — `ROSETTA-ATLAS v2` (Zero-Corpus Dense → Sparse MoE Correlational Porting & Unlabeled `60/20/20` Prose-Hub Rescue):**
   - Porting 72 monosemantic Llama-3.1-8B anchors across families with **zero concept passages ever shown to Target B** yields `+0.20` to `+0.32` higher median coalition AUROC on sparse MoEs (`OLMoE-64E`: `0.75–0.83`; `Qwen3-30B-A3B 128E`: `0.85–0.89`, `69.4% > 0.80`, `top1-in-top8 = 56.9%` = **`9.1×` over `6.25%` chance**) than Dense `Qwen2.5-7B` (`0.48–0.59`).
   - Adding unlabeled `20%` code + `20%` math tokens (`mixed_60_20_20`, strictly snippet-disjoint from evaluation) eliminates **`100%` (`0/5`)** of code/math inversions across all MoE layers (`Qwen3 L16->L24`: **`0.216 → 0.905`**; `L20->L30`: **`0.273 → 0.978`**; `OLMoE`: **`0.610/0.626 → 0.948/0.987`**) by collapsing misrouted prose-hub expert capture from **`82.7% → 0.0%`**.
   - **Honest Negative (`A-H3 = FAIL`):** Identical-batch single-layer zero-ablation (`k=64, 256`, bitwise parity `0.0`) passes in **`0 / 48`** cells (`margin <= 0.0075 nats`; even `oracle_b_native` fails in `20/24` cells due to multi-layer self-repair), establishing Track A strictly as **correlational neuron & routing alignment**, not verified single-layer causal intervention.
4. **Track C — `Workspace Dissociation v2` (Reconciling Per-Item Local $J_{\text{KL}}$ vs Global Multi-Prompt KL Fisher):**
   - Stripping 100% of per-item `m=256` local $J_{\text{KL}}$ (`k=256`, `2.7%` residual delta energy, `rescale == 1.0`) at `Llama L24 → Qwen2.5 L11` retains **`99.4%`** of B1 2-hop factual transfer and **`98.1%`** (`0.910`) of B2 Formal Tone transfer (passing literal `C-H1` on `L24`, narrowly missing `0.85` at `L20` with `0.8475`, and matching a random subspace of equal rank).
   - However, the **Global Multi-Prompt KL Fisher** (`k=1024`, `r_eff = 584–706`) **IS** strongly enriched for `Formal` tone (`j_space_only = 0.770 / 0.705` vs `0.548 / 0.512` random; stripping it drops `non_j_remainder` to `0.738 / 0.735` raw), reconciling with Murphy & Brostow (`arXiv:2611.33304`) and refuting total global workspace-vs-readout dissociation.

---

## Track A — `ROSETTA-ATLAS v2`: Zero-Corpus MoE Neuron Porting & Prose-Hub Rescue

![Track A: ROSETTA-ATLAS v2 MoE Sparsity Scaling, Code/Math Rescue, and Prose-Hub Collapse](figures/fig1_rosetta_moe_scaling_and_inversion.png)

### Complete Quantitative Summary (`Llama-3.1-8B` → 3 Targets, 72 Anchors / 24 Concepts, Gate-3 `max_abs_diff = 0.0`)

| Target Model B (`E`, `K_r`) | Calibration | Layer Pair | ROSETTA-k8 Anchor Med (Concept Med) | ROSETTA-z Anchor Med | `> 0.80` | Inv `<0.50` | CM5 Mean (`inv`) | CM5 Prose-Hub % | Dravid Med | Shuf-R Med | Causal `k=256` Margin (`Oracle`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-7B` (Dense, `E=1`) | `prose_only` | `L16→L14` | `0.477` (`0.484`) | `0.498` | `6.9%` | `15` | `0.538` (`2`) | — | `0.528` | `0.510` | `+0.0006` (`+0.0023`) |
| `Qwen2.5-7B` (Dense, `E=1`) | `mixed_60_20_20` | `L20→L18` | `0.587` (`0.598`) | `0.572` | `29.2%` | `8` | `0.958` (`0`) | — | `0.527` | `0.483` | `-0.0001` (`+0.0047`) |
| `OLMoE-1B-7B` (MoE, `64E`, `K=8`) | `prose_only` | `L16→L8` | `0.797` (`0.731`) | `0.797` | `48.6%` | `2` | `0.610` (`1`) | `13.3%` | `0.567` | `0.490` | `+0.0036` (`+0.0152`) |
| `OLMoE-1B-7B` (MoE, `64E`, `K=8`) | `mixed_60_20_20` | `L16→L8` | `0.780` (`0.747`) | `0.827` | `48.6%` | `5` | **`0.948`** (`0`) | `2.7%` | `0.742` | `0.506` | `+0.0052` (`+0.0152`) |
| `OLMoE-1B-7B` (MoE, `64E`, `K=8`) | `mixed_60_20_20` | `L20→L10` | `0.753` (`0.691`) | `0.733` | `40.3%` | `3` | **`0.987`** (`0`) | `2.7%` | `0.563` | `0.452` | `+0.0026` (`+0.0070`) |
| `Qwen3-30B-A3B` (MoE, `128E`, `K=8`) | `prose_only` | `L16→L24` | `0.798` (`0.794`) | `0.770` | `48.6%` | `7` | `0.216` (`5`) | `82.7%` | `0.578` | `0.508` | `-0.0010` (`-0.0038`) |
| `Qwen3-30B-A3B` (MoE, `128E`, `K=8`) | `prose_only` | `L20→L30` | `0.767` (`0.769`) | `0.795` | `43.1%` | `6` | `0.273` (`5`) | `82.7%` | `0.584` | `0.493` | `+0.0026` (`+0.0048`) |
| `Qwen3-30B-A3B` (MoE, `128E`, `K=8`) | `mixed_60_20_20` | `L16→L24` | **`0.853`** (`0.808`) | `0.842` | `56.9%` | `2` | **`0.905`** (`0`) | **`0.0%`** | `0.608` | `0.492` | `-0.0032` (`-0.0038`) |
| `Qwen3-30B-A3B` (MoE, `128E`, `K=8`) | `mixed_60_20_20` | `L20→L30` | **`0.875`** (`0.871`) | **`0.893`** | **`69.4%`** | **`1`** | **`0.978`** (`0`) | **`0.0%`** | `0.688` | `0.525` | `+0.0010` (`+0.0048`) |

- **Upfront Boundary Conditions (Gate-5):** (1) **A-H3 causal specificity FAILED (`0/48` cells at `p < 0.01`)** — all Track A AUROC gains are correlational readout/routing alignments; (2) the 3 targets span distinct model families/widths (`d_model=3584` vs `2048`, single seed `42`), so the `p_0` monotonicity law remains Tier 3; (3) `rosetta_z_standardized` did not rescue Dense (`0.553 vs 0.542`), and simpler `rosetta_gate_cone_only` (`0.867` on Qwen3 `L16`) & `centroid_k1` (`0.875` on Qwen3 `L20`) match `rosetta_atlas_k8`, while `dravid_neutral_corr` (`0.931–0.966`) & OLMoE `shuffled_r` (`0.789–0.818`) also benefit from mixed domain calibration on `CM5`.

---

## Track B — `PLATO-BASIS-TEST v2`: The Two-Site Law & Theorem 1 Proof

![Track B: Dual-Family Two-Site Law across Llama-3.1-8B & Gemma-2-9B](figures/fig2_plato_basis_dual_family_and_fvu.png)

![Track B Theorem 1: Supervised J-Lens Sparsity Inversion, Pure-Noise FGSM Proof & Remedies](figures/fig3_jlens_inversion_and_remedies.png)

### Key Apples-to-Apples Results (`in_dist_cf`, `n=100`, `k=64`, `|ΔFVU| <= 0.046`)

| Family & Cell | SAE `clean.fvu` (`L0`) | Native MLP Blind `Δlp0` (`adv_Qr`, `η_64`) | Official SAE Blind `Δlp0` (`adv_Qr`, `η_64`) | `W_down SVD` Blind `adv_Qr` | Supervised J-Lens SAE `adv_Q2` (`adv_Qr`) | Pure Noise `J-Lens` SAE (`raw` / `matched`) | Pure Noise `Unsup` SAE (`raw` / `matched`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Llama-3.1-8B L12 mlp_out 8x` | `0.839` (`39.0`) | **`+0.174`** (`+0.140`, `0.48`) | `+0.155` (`+0.096`, `0.62`) | `+0.014` | **`-1.099`** (`+0.043`) | `+0.391` / **`+1.662`** | `+0.002` / `+0.088` |
| `Llama-3.1-8B L16 mlp_out 8x` | `0.476` (`38.4`) | **`+0.799`** (`+0.651`, `1.55`) | `+0.462` (`+0.313`, `1.00`) | `-0.013` | **`-0.723`** (`+0.177`) | `+0.562` / **`+1.651`** | `+0.025` / `+0.148` |
| `Llama-3.1-8B L16 mlp_out 32x` | `0.424` (`36.9`) | **`+0.799`** (`+0.651`, `1.55`) | `+0.478` (`+0.324`, `0.99`) | `-0.013` | **`-0.691`** (`+0.145`) | `+0.415` / **`+1.553`** | `+0.016` / `+0.027` |
| `Llama-3.1-8B L16 resid_post 32x` | `0.335` (`49.8`) | `+0.799` (`+0.651`) | **`+4.276`** (**`+3.602`**, `1.00`) | `-0.530` | `+1.687` (`+3.285`) | `+1.078` / **`+2.038`** | `+0.098` / `+0.198` |
| `Gemma-2-9B L10 mlp_out 16k` | `0.422` (`54.0`) | **`+0.317`** (`+0.251`, `0.75`)* | `+0.230` (`+0.186`, `0.69`) | `+0.009` | **`-0.554`** (`-0.062`) | `+0.835` / **`+1.741`** | `+0.001` / `+0.056` |
| `Gemma-2-9B L20 mlp_out 16k` | `0.666` (`68.1`) | `+0.044` (`+0.048`, dead ceil) | `+0.011` (`-0.048`, dead ceil) | `-0.025` | **`-0.639`** (`-0.072`) | `+0.440` / **`+1.458`** | `-0.008` / `+0.088` |
| `Gemma-2-9B L20 mlp_out 131k (L0=68)` | `0.751` (`68.2`) | `+0.044` (`+0.048`, dead ceil) | `+0.046` (`-0.017`, dead ceil) | `-0.025` | **`-0.851`** (`-0.256`) | `+0.250` / **`+1.404`** | `-0.016` / `+0.101` |
| `Gemma-2-9B L20 mlp_out 131k (L0=30)` | `0.783` (`30.4`) | `+0.044` (`+0.048`, dead ceil) | `+0.022` (`-0.039`, dead ceil) | `-0.025` | **`-0.956`** (`-0.244`) | `+0.100` / **`+1.304`** | `-0.022` / `+0.072` |
| `Gemma-2-9B L20 resid_post 131k` | `0.386` (`52.4`) | `+0.044` (`+0.048`) | **`+9.628`** (**`+8.756`**, `1.00`) | `-0.074` | `+3.396` (`+6.576`) | `+2.655` / **`+6.805`** | `+0.109` / `+1.318`† |

*\*`Gemma-2-9B L10` linearized post-norm GeGLU also beats `Gemma-Scope 16k` (`+0.287`, `adv_Qr = +0.226`).*  
*†On `in_dist_cf resid_post`, injecting a huge norm-matched random vector (`L_nat`) disrupts the corrupt entity's competing peak (`+1.318` matched vs `+0.109` raw), causing B-H1 clause (b) (`pure_noise <= 0`) to fail under norm-matching.*

- **Upfront Boundary Conditions (Gate-5):** (1) **FP32 vs BF16 parity** verified across all `81` entries of `Llama L16 8x` & `32x` (`mean_abs_diff = 0.0064–0.0066 nats`, `max_abs = 0.0254–0.0417`); (2) **`131k` MLP SAE scaling is `N=1` (`Llama L16`)** because `Gemma-2 L20`, `Llama L20`, and `Gemma-2 L30` have near-zero MLP ceilings (`-0.009..+0.023`); (3) **`B-H3` (universal SVD zero-privilege) FAILED** outside `in_dist_cf mlp_out` (`w_down_svd_resid` spans `-0.609` to `+1.070`); (4) small-`k` `Q_{2Π}` sign inversion requires write-norm-matching (`median scale 4.32×`), though raw `pure_noise` independently proves FGSM leakage (`+0.10` to `+3.77 nats`).

---

## Track C — `Workspace Dissociation v2`: Exact $J_{\text{KL}}$ vs Global Fisher / Murphy-Brostow

![Track C: Workspace Dissociation v2 Exact J_KL & Global High-Rank Sweep](figures/fig4_workspace_dissociation_jkl.png)

| Donor → Host | Procrustes Rank (`B1 / B2`) | Per-Item `k*90` (`m=256` / `m=1024` audit) | Per-Item Non-J Rem: `B1` (`%`) / `B2 Formal` (`%`, `Rand Rem`) | Global Fisher `k=1024` (`r_eff`): `B2 Non-J Rem` vs `J-Only` (`Rand-k`) | Global MB `k=1024` (`r_eff`): `B2 Non-J Rem` (`%`) / `B1 Rem` (`%`) | Literal `C-H1` |
|---|---:|---:|---:|---:|---:|---|
| `Llama L20 → Qwen2.5 L11` | `2998 / 3584` | `k=128` (`0.925` / `0.874`) | `+5.055` (`98.2%`) / `0.8475` (`97.1%`, rand `0.8575`) | `r_eff=584`: `0.7375` vs **`0.7700`** (rand `0.5475`) | `r_eff=628`: `0.7725` (`88.5%`) / `91.0%` | **FAIL** (`0.8475 < 0.85`) |
| `Llama L24 → Qwen2.5 L11` | `2998 / 3584` | `k=256` (`1.000` / `0.899`) | `+5.389` (`99.4%`) / **`0.9100`** (`98.1%`, rand `0.9050`) | `r_eff=706`: `0.7350` vs **`0.7050`** (rand `0.5125`) | `r_eff=779`: **`0.8350`** (`90.0%`) / `91.8%` | **PASS** (per-item `m=256`) |

- **Upfront Boundary Conditions (Gate-5):** (1) Per-item sweep used `top_m_kl = 256` (`75.9%` mean / `43.8%` min mass) vs spec `m=1024` (`12`-item `m=1024` audit gives `0.874` / `0.899`); (2) per-item `J_KL` covers `<3.3%` of $\delta$ energy, so per-item retention equals random complement; (3) **Global KL Fisher `k=1024` IS strongly enriched** (`0.770 / 0.705` vs `0.548 / 0.512` random), refuting total global readout dissociation while leaving `79–90%` in the complement; (4) only `formal_vs_casual_tone` transfers strongly across families (`tense` `0.557–0.593`, `negation` `0.557–0.597`).

---

## Reproducing & Exploring Wave-3 Results

```bash
# 1. Verify all 36 unit tests + 1,476 Gate-4 JSON/JSONL parity checks
python3 -m pytest -q studies/wave3_frontier/
python3 studies/wave3_frontier/audit_wave3_parity.py

# 2. Regenerate all four 300-DPI figures + interactive HTML5 demo from disk JSONs
python3 studies/wave3_frontier/plot_wave3_figures.py
python3 studies/wave3_frontier/build_wave3_demo.py

# 3. Inspect every track in the terminal or open demo.html in any browser
python3 studies/wave3_frontier/demo_cli.py --track all
open studies/wave3_frontier/demo.html
```
