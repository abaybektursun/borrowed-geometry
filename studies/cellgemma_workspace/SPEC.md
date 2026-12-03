# Project Specification: CellGemma Forced Workspace (`CW1`, `v1.1`)

**Status:** Pre-registered & triple-audit-hardened (`2026-12-02`)  
**Target Model:** `google/cellgemma-e4b` (`Gemma4ForCausalLM`, Apache 2.0, ungated, `15.46 GB` BF16, `7.73B` unique stored params, `3.97B` active compute backbone)  
**Compute Priority:** Colab Ultra (`./infra/colab/cb`, `A100 80GB` or `G4 96GB`, `2,622+` prepaid CU balance = `$0` extra cash) first; AWS `./infra/aws_pg/pg` (`--profile fuelos --region us-east-1`, `s3://pg-lineage-769063704696/`) fallback. Laptop (`23 GB` free disk) is control plane only.

---

## 1. Dual Objective & Core Thesis

`CW1` couples one novel late-2026 mechanistic ML thesis with one scientifically honest personal health application:

1. **Novel ML Thesis:** `google/cellgemma-e4b` is a forced hybrid-attention dynamical system:
   - `3.035B` parameters (`39.3%` of stored weights) sit in Per-Layer Embeddings (`embed_tokens_per_layer`) injected into every layer `0..41` via `GeLU(W_gate h) * p`.
   - `35/42` layers use `sliding_window = 512`, while official wrapped prompts span **`4,246` to `5,000` tokens** (`Drug SMILES:` to generation lag = `4,177` tokens, `8.2x` the window width). Direct cross-section attention routes strictly through `4` global write layers (`L05, L11, L17, L23`) and `3` global read layers (`L29, L35, L41`).
   - `18/42` layers (`24..41`) share frozen KV states from Layer `22` (sliding) and Layer `23` (global), forcing zero cross-position Jacobians above Layer 23.
   - All `19,881` human protein-coding genes (`19,721` added + `160` base-vocab including `TNF`, `SRC`, `MET`, `ATM`, `CRP`) are atomic tokens emitted as signed two-token pairs (`+`/`-` followed by `GENE`) behind `final_logit_softcapping = 30.0`, giving objective external ground truth (GO, Reactome, STRING, DoRothEA, held-out Perturb-seq) without LLM auto-interp judges.
2. **Personal Biohacking Application (Two Strictly Domain-Honest Modes):**
   - **Mode A (Primary Healthy Human PBMCs — `Parse 10M` + `Dong PBMC`):**
     - **Streamable public raw-count controls:** `dashingcell/Parse_10K_PBMC_cytokines` (`157.7 MB`), `slaf-project/Parse-10M` (`k=3`, `S=52,998`, `log1p`, uppercase `.upper()` keys on `decoders/parse/mean_delta_global.json`), and `exampledata.scverse.org/pertpy/dong_2023.h5ad` (`136.6 MB`, `k=3`, `S=2,856`, `log1p`). Note: `Parse 10M` is Ficoll-isolated PBMC (neutrophils depleted), so blood `Neut/Lymph` is NOT fed into PBMC subtype ratios.
     - **Mechanistically valid personalization (avoiding the top-1,000 resting-PBMC no-op):** Resting PBMCs barely express `IL6`, `IFNL4`, `IL4`, or `IL10`, so cis-eQTL shifts on those 5 genes would leave `0/1,000` `Source:` tokens changed. Instead: (i) apply OneK1K cis-eQTL baseline shifts strictly to genome-wide 23andMe cis-eGenes verified to rank `<= 1,000` in resting PBMCs (`HLA-*`, `RPS26`, `ERAP2`, `OAS1`, `S100A*`), (ii) model Abay's tracked endocrine labs (`Leptin 0.3 ng/mL`, `IGF-1 156`) and stimulus-induced immune genotype (`IL6` GG high, `TNF` AG high, `IL10` TT low brake, `IFNL4` CC strong antiviral, `IL4` CT) through their physical mechanism: **combinatorial ligand/concentration perturbations** (`LEP`, `IGF1`, zero-shot `IL6`, `IL15`, `DCN`, `TNF`, `IL10`, `IFNL1/2/3`, `IFNB1`, `IFNG`) and post-stimulation response-eQTL (reQTL) scaling, and (iii) run manifold-constrained oblique J-space inverse steering against real human PBMC stress signatures (post-half-marathon Veschetti 2025, 24h sleep-loss Wang 2023, Influenza A `GSE243629`, Terekhova/SenMayo PBMC aging).
   - **Mode B (Mechanistic Honesty Auditor — `Tahoe`, `SciPlex`, `L1000`):**
     - Audits verified in-domain small molecules (`Tahoe` presets + longevity/logged panel: `Rapamycin`, `Everolimus`, `Metformin`, `Berberine`, `Canagliflozin`, `Dapagliflozin`, `Resveratrol`, `Quercetin`, `Fisetin`, `Spermidine`, `Nicotinamide`, `Ibuprofen`, `Dexamethasone`, `Modafinil`, `Dexmethylphenidate`, `Ketamine`, `Nicotine`, `Caffeine`, `Melatonin`, `Lithium`, `Tadalafil`, `Sildenafil`) plus zero-shot SMILES (`Mirodenafil`, `Bromantane`, `Urolithin A`, `ACD856`) on four quantitative diagnostics:
       1. **SMILES-vs-Name Causal Ratio** (value-only and full-line PLE-RelP + neutral-ID `BRD-K0000000` control),
       2. **Conserved Pathway vs Cancer-Cycle Split**,
       3. **Dose-Response Manifold Curvature** (`0.05 -> 0.5 -> 5 uM`),
       4. **Calibrated Conformal OOD Abstention Gate:** Composite score combining Layer-23 `[U_core, U_resid]` Mahalanobis distance, `Pert->Target` J-norm, PLE L1 share, and sign/gene entropy, calibrated at the **95% conformal quantile on held-out Tahoe/SciPlex Bemis–Murcko scaffolds** and benchmarked with in-domain non-peptide / valid-SMILES controls (`Oxytocin`, `Parse` cytokines, `Mirodenafil` next to `Tadalafil`) against OOD peptide negative controls (`BPC-157`, `TB-500`, `Ipamorelin / CJC-1295`, `Epitalon`, `Pinealon`, `Thymagen`, `Selank`, `NA-Semax`, `Tirzepatide`, `Retatrutide`).

---

## 2. Hardest Baselines & Standardized Benchmarks (`meta/HARNESS.md` Rules 1–7)

- **Baselines included from Stage 0–3:**
  1. Official two-stage CellGemma (`Stage 1` autoregressive + `Stage 2` 2,619-param `ExpressionDecoder`).
  2. Official Mean Shift (`mean_delta_global.json`) and Residual MLP (`40.4%` NR).
  3. Two-branch sign-conditioned `L41` Logit Lens AND bare unconditioned `Target:` strawman.
  4. `MeanPooledJDecode` (no-`Sigma` ablation isolating Goodfire covariance pooling in Stage 2).
  5. `LEACE` linear erasure + Goodfire scalar Reliance Shaping without `anti_product_code_cov_loss`/`rbf_hsic_loss` (Stage 3).
  6. Random-direction norm-matched J-space clamps (Mode A & epistasis steering null).
- **Official held-out splits:** `Parse 10M` + `Dong PBMC` shared **Zero-Shot `IL6`** and held-out **CD4+ T**; `Tahoe-100M` / `SciPlex 3` **Unseen Mechanism** & **Bemis–Murcko scaffolds**; `Norman` + `Dong` combinatorial pairs.

---

## 3. Staged Compute Plan & Pre-Registered PASS / KILL Bars

No multi-hour run starts until Stage 0 clears its numeric bars on disk artifacts and raw saved samples.

### Stage 0 — Killer Diagnostic (`run_stage0_diagnostic.py`, ~20–30 GPU-min, ~3–4 CU on Colab `A100 80GB` / `G4 96GB`)

Runs `transformers >= 5.18` check + Gate 2.5 live-container preflight (`infra/preflight_gpu.py` benchmarking 40.6 MB `tokenizer.json` + CUDA `bf16` synthetic mini-Gemma4 parity) BEFORE downloading 15.46 GB weights:

| Check | Measurement | Pre-Registered PASS Bar | KILL / Pivot Action |
| :--- | :--- | :--- | :--- |
| **G3.1 Forward & Euler Parity** | `ple_relp_context` vs untouched `google/cellgemma-e4b` on `+GENE` slot (`--fp32-euler-anchor` 1-prompt exact anchor; depth-scaled `bf16` fallback), compared against stock `relp_context` (`ple_mode="none"`) | `fp32` `fwd_max_diff < 1e-5` & `rel_err < 1e-4` (while stock `relp_context` fails `> 1e-2`) | Stop and fix hook math before trusting any attribution |
| **G3.2 Window & KV Boundary (`H_CW1`)** | `audit_kv_sharing_boundary` across `L00..L41` + `audit_global_funnel_share` (detaching global `v_proj` + `k_proj`) on `4,246`-token Rapamycin Tahoe A549 prompt | `kv_shared_max_cross_pos_frob <= 1e-6` for `L24..L41` AND `global_funnel_energy_share >= 0.80` | If sliding multi-hop carries `> 20%`, fit `Forced-J++` across full 42-layer grid instead of 7 global layers |
| **G3.3 Name-vs-SMILES Audit (`H_CW2`)** | 5-way counterfactuals (`Name+SMILES`, `SMILES-only`, `Swapped-Name+SMILES`, `BRD-K0000000+SMILES`, `Name-only`) + value-only PLE-RelP ratio across `16` verified Tahoe-100M drugs on A549 | `mean_deg_flip_rate_swapped_name >= 0.15` OR `value_only name/smiles ratio >= 0.25` | If `VOID` (`< 5%` flip — metadata dropout `p=0.5` already prevented lexical shortcuts), target Stage-3 `J-MRS` strictly at **cancer cell-cycle & assay nuisance** |
| **G3.4 Sign-Slot & Two-Branch Readout vs AR (`H_CW3`)** | Log top-10 sign-slot tokens after `<|turn>model\n`; compare two-branch `L41` and multi-layer global (`L>=23`) single-pass readouts vs Stage-1 greedy AR DEGs (`max_new_tokens=256`) on `4` Tahoe drugs | `best_single_pass_recall@50 >= 0.45` OR `Spearman >= 0.50` AND exceeds unconditioned bare `Target:` readout | If two-branch `L41` already beats intermediate layers cleanly, focus Stage-1 `Forced-J++` on cross-section `SMILES/Source -> Target` mechanistic lenses |

*(Bonus 2-min Stage-0 subcheck for Stage 2: run 1 `IFNG` prompt on a `dashingcell/Parse_10K` PBS control testing bare `kg["IFNG"]` vs `Cytokine: ...` prefix against real IFN-gamma DEGs `STAT1, IRF1, GBP1, CXCL10` to lock the exact cytokine prompt prefix.)*

### Stage 1 — Full Two-Branch `Forced-J++` Lens Fit (~1.5–2.5 GPU-hr, ~12–20 CU)
- Fit separate `+` and `-` post-`self.norm` `Forced-J++` lenses (`E = 8` experts, multi-positive out-of-fold CV condensation; `~2.85 GB` fp32 for both signed branches across 7 global layers, saved to S3 / warm VM) across `256` stratified prompts (`Parse`, `Dong`, `Tahoe`, `SciPlex`, `Norman`).
- Measure Ostrow et al. `(a, rho_tau, rho_c)` across lags `tau in [1, 4177]` vs lag-shuffled nulls.
- Run objective GO/Reactome ultrametric expansion test (PLE static memory vs residual curved dose-response manifolds on `Tahoe`/`SciPlex` ladders, zero LLM judges).

### Stage 2 — `CovariancePooledJDecode` + Mode A & Mode B (~1.5–2.0 GPU-hr, ~12–16 CU)
- Train `CovariancePooledJDecode` (`cov_rank=16`, frozen PCA `cov_proj`, Layer-23 `Source:` pooling) vs `MeanPooledJDecode` ablation, official Stage 1+2 CellGemma, and Mean Shift / Residual MLP on donor/cell-line-disjoint splits.
- Run Mode A (`Parse 10M` + `Dong` counterfactual `E_cross + E_gate` epistasis + manifold-constrained oblique J-space stress reversal on Veschetti 2025, Wang 2023, `GSE243629`, Terekhova/SenMayo) and Mode B (conformal OOD calibration + 4-metric compound honesty audit).

### Stage 3 — LoRA `J-MRS` + `anti_product_code_cov_loss` + `rbf_hsic_loss` (~3–5 GPU-hr, ~25–40 CU)
- Freeze `embed_tokens_per_layer` (`3.035B`) and `embed_tokens` (`722M`). Apply LoRA (`r=16`) to `q/k/v/o`, MLP, and PLE gates (`per_layer_input_gate`, `per_layer_projection`) using `FP32MasterAdamW`, `sdpa_math_context()`, and `gradient_checkpointing(use_reentrant=False)`.
- Apply `J-MRS` + `anti_product_code_cov_loss` + `rbf_hsic_loss` + online L3 quadratic adversary at Layers `17` and `23` (residualizing cell-cycle nuisance against CDK/proliferation-targeted drugs so true oncology pharmacology stays intact).
- Audit across **L1–L4 + L4-PLE** and evaluate held-out Unseen Mechanism, Cross-Study, and Zero-Shot `IL6` splits against `LEACE` and scalar Reliance Shaping.

### Total Budget
- **`~6.5–10 GPU-hrs` on Colab Ultra (`A100 80GB` @ `7 CU/hr` or `G4 96GB` @ `8.9 CU/hr`) = `~50–85 CU` out of `2,622.32 CU` prepaid balance (`$0` cash).**
- Tear down every session immediately after SSH pull (`tar | base64`), verifying `active_assignments == 0` via `./infra/colab/cb audit --json`.
