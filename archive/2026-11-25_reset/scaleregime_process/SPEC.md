# SCALEREGIME — Scale vs. Routing: Basis Privilege, Within-Expert Cleanliness, and Causal Isolation Across Dense and MoE Transformers

## 0. Status, Provenance, and Design Charter

- **Status:** `FROZEN v2.1` (2026-11-25 UTC, tag `scaleregime-freeze-1`). Calibrated strictly on Wave 0 `calib` split (`64` WikiText-2 validation windows; sealed `confirm` split and `Gemma 4` untouched). All confirmatory contrasts `C1–C5` and newly registered Wave 1 mechanistic laws (`H_MID_ANTI`, `H_RADIAL_FLIP`) are immutable after `scaleregime-freeze-1`.
- **Study folder:** `studies/scaleregime/` in worktree `../interp_research-scaleregime` (branch `research/scaleregime`, merged with `infra/colab`).
- **Companion documents:** [CLAUDE.md](../../CLAUDE.md), [LITERATURE.md](LITERATURE.md) (16 full-text papers audited), [THEORY_SYNTHESIS.md](THEORY_SYNTHESIS.md) (living physics/math thread), [CLAIMS_LEDGER.md](CLAIMS_LEDGER.md), [META_LOG.md](META_LOG.md).
- **Dual objective:**
  1. **Primary (Scale vs. Routing vs. Outlier/Basis Confounds):** Separate **parameter scale** ($d_{\text{tot}}$), **MoE conditional routing** ($d_{\text{tot}}/d_{\text{act}}$, split into **within-expert neuron cleanliness** `BPR_within` vs **inter-expert router skew** `BPR_inter`), **massive-activation outliers** (`BPR_bulk` + post-Super-Expert `layers 4..L-1`), and **basis-invariant norm concentration** across `Qwen3` (`0.6B–35B`) + `OLMoE-1B-7B`, and predict out-of-sample on a sealed second model family (`Gemma 4`).
  2. **Bridge to Reusable Modular Computations:** Measure whether scale or MoE routing yields genuine causal modularity (low off-target spillover $S_{\text{off}}$ after controlling for RMSNorm radial coupling, low per-expert conditional write rank, native-neuron probe/steering capture `NCR`) to direct Wave 4 modular computation/editing work.

---

## 1. Literature Audit, Prior Repo Measurements, and Sharpened Novelty

Full-text audit of 16 primary papers is recorded in [LITERATURE.md](LITERATURE.md) (2026-11-25). Key novelty boundaries established before spending GPU compute:
- **Raw magnitude sparsity ladders on dense models and MoEs are already published** by Szatkowski et al. (ICLR 2026, `2509.00454`) and Park et al. (`2605.08575`). We do **not** claim raw magnitude sparsity as novel.
- **Goodfire (Nov 2026)** tested all-layer `Qwen3.6-35B-A3B` Top-320 routed masking (`1.886 -> 1.940`, shared expert untouched) and single-layer KL recovery vs random/PCA directions (App Fig 19), but ran **no** all-layer rotated-basis loss (`BPR`), **no** dense scale ladder, **no** active- or total-width-matched dense-vs-MoE contrast, and **no** second family.
- **Three critical confounds discovered in full text and explicitly engineered into SCALEREGIME:**
  1. **Shared-expert confound** (Park et al. `2605.08575`): leaving `Qwen3.6-35B-A3B`'s 512-dim shared expert untouched inflates apparent routed sparsity; we measure BOTH `routed_only` (Goodfire preflight) and `full_mlp` (`R+S`) apples-to-apples.
  2. **Super-Expert massive-activation confound** (Su et al. `2507.23279v3`): `Qwen3-30B-A3B` has 3 Super Experts (`L1 E68, L2 E92, L3 E82`) driving attention sinks; we add BOTH static top-16 outlier-protected **`BPR_bulk(p; 16)`** AND **`layers 4..L-1` (post-SE)** masking.
  3. **Width-depth ratio confound (`d/L`)** (Luo et al. `2411.02335v4`): deeper/narrower models (`Qwen3-30B-A3B` `d/L=42.7` vs `1.7B` `73.1` vs `32B` `80.0`) are intrinsically sparser; we include `log(d/L)` in `C4` AND eliminate `d/L` completely via the **within-layer parallel dense-vs-MoE test** in `gemma-4-26B-A4B-it`.
- **Prior repo measurements** (per `CLAUDE.md` Pre-measurement #2): `already-clean` (judge kappa `0.07–0.18` -> objective causal metrics only), `neuronrw` (coherence gate failure), `instruments` E1b/E5/E6b (all-position vs marked-token spillover), `offtarget` (`Olmo-3-7B` late spillover rise `0.0206 -> 0.0874`; fresh pairs `0.068` vs random `0.037–0.038`), `helixscale` (6D curved manifold vs 1D linear steering), `rlneurons` (write-read re-pairing).

---

## 2. Competing Hypotheses and Refutation Table

### Primary hypotheses (Core)

| ID | Hypothesis | Primary Deciding Observation | Observation That REFUTES It |
|---|---|---|---|
| **H_ROUTING** | **MoE Routing Regime:** Conditional top-$K$ routing yields strictly higher basis privilege and lower masked loss than dense models matched on *both* active width (`1.7B`) and total capacity (`32B`), and inside `gemma-4-26B-A4B-it` the parallel MoE branch strictly beats the co-located dense branch. | `Qwen3-30B-A3B` beats both `1.7B` and `32B` on `BPR_bulk(0.90)` and `RelΔNLL(0.90)` (lower 95% CI > $\tau_{\text{route}}$); `gemma-4-26B-A4B-it` MoE beats parallel dense on `BPR^(b)` and `α_eq^(b)`. | `Qwen3-32B` matches or beats `30B-A3B` on `BPR_bulk` and `RelΔNLL`, OR `gemma-4-26B-A4B-it` MoE fails to beat its parallel dense branch. |
| **H_SCALE** | **Total Capacity / Width Scaling Regime:** Basis privilege and functional sparsity follow a smooth curve in $\log d_{\text{tot}}$ (controlling for `d/L`) across dense and MoE; `30B-A3B` behaves like `32B` dense, and the `Qwen3` fit predicts `Gemma 4` out-of-sample. | Dense `0.6B -> 32B` improves monotonically with $\log d_{\text{tot}}$ ($R^2 > 0.85$); `30B-A3B` lies within $\pm\tau_{\text{scale}}$ of the `32B` dense curve. | Dense ladder is flat/negative with scale (95% CI includes 0), OR `30B-A3B` deviates from the dense curve by $> 2\tau_{\text{scale}}$. |
| **H_ROTINV** | **Basis-Invariant Heavy-Tail Artifact (Boring Null):** Apparent 90%+ sparsity is basis-invariant norm concentration; masking in `Q_{2\Pi}` rotated coordinates matches native masking (`BPR ≈ 1`) and native top-$k$ probes match rotated top-$k$ probes. | `BPR(0.90) ∈ [0.85, 1.15]` on ≥5/8 discovery models AND `ΔAUROC_nat_rot(16)` 95% CI includes 0. | Lower 95% CI of `BPR_bulk(0.90) > 1.50` on ≥4 models AND native top-16 probe beats rotated by `> +0.05` AUROC (lower CI > 0). |
| **H_DECOUPLE** | **Sparsity vs. Causal Isolation Decoupling:** Static magnitude sparsity (`BPR`) improves with scale/MoE while causal off-target spillover (`S_off`) stays flat or worsens (e.g., driven by residual-stream packing $d_{\text{tot}}/d_{\text{model}}$ or RMSNorm radial gain coupling). | `BPR` rises with scale/MoE while `S_off` stays flat or increases (Spearman $\rho(\text{BPR}, -S_{\text{off}}) \le 0$ or `30B-A3B` has higher `BPR` AND higher `S_off` than `32B`). | `BPR` and causal isolation `-S_off` co-move tightly across both families (Spearman $\rho > 0.70$). |

### Mechanistic Sub-Hypotheses (Born from Theory Synthesis v1.0, tested at <5% extra compute)

| ID | Mechanistic Claim | Deciding Readout | Refutation Observation |
|---|---|---|---|
| **H_EXPERT_ONLY** vs **H_NEURON_CLEAN** | **Within-Expert Cleanliness vs. Router Skew:** `BPR_across = BPR_within × BPR_inter`. `H_EXPERT_ONLY`: MoE advantage is purely inter-expert (`BPR_inter > 1.5`, `BPR_within <= Qwen3-1.7B`). `H_NEURON_CLEAN`: routing shrinks $M_{\text{eff}}(e)/M < 1/K$, raising `BPR_within` strictly above `Qwen3-1.7B` under both global and per-expert masking. | `Q_within` vs `Q_across` on `30B-A3B`, `35B-A3B`, `OLMoE-1B-7B`, `gemma-4-26B-A4B-it`. | `H_EXPERT_ONLY` refuted if `BPR_within(0.90)` beats `Qwen3-1.7B` (lower 95% CI > 0) under per-expert masking; `H_NEURON_CLEAN` refuted otherwise. |
| **H_OUTLIER_BPR** | **Massive-Activation Outlier Confound:** $>50\%$ of excess `BPR(0.90) - 1` is caused by $m \le 16$ static massive-activation / Super-Expert neurons rather than broad sparse coding across the $d-m$ bulk. | `BPR_bulk(0.90; m=16)` and `layers 4..L-1` (post-SE). | Refuted if `BPR_bulk(0.90; 16) > 2.0` AND `(BPR_bulk - 1)/(BPR - 1) > 0.50` on ≥4 discovery models (and persists on `layers 4..L-1`). |
| **H_DEPTH_PHASE** | **U-Shaped Depth Phase Transition:** `BPR_bulk(l/L)` is U-shaped across depth (high early lexical & late output, superposition trough in middle layers `0.25–0.75`), and MoE routing specifically lifts the middle-layer trough. | 3-band masking (early/mid/late thirds) + per-layer $\eta_{\text{nat}}(\ell), N_{\text{eff}}(\ell)$. | Refuted if middle third is not strictly below `min(early, late)` OR MoE gain over dense is smaller in the middle third. |
| **H_PLE_ABSORB** | **Gemma 4 PLE Offloading:** Per-Layer Embeddings (`E2B-it`, `E4B-it`) offload static lexical features from the dense MLP, yielding negative `BPR_bulk` residuals vs `Qwen3` while non-PLE `gemma-4-31B-it` matches `Qwen3`. | Wave 3 sealed `Gemma 4` residuals (zero extra runs). | Refuted if `E2B-it`/`E4B-it` have `BPR_bulk >=` width-matched `Qwen3-1.7B`/`4B` or smaller residuals than `31B-it`. |
| **H_ROUTING_ENTROPY** | **Token-Level Router Entropy Coupling:** Per-token router energy entropy $\bar{H}_{\text{route}}(t)$ predicts higher $\Delta\text{NLL}_{\text{nat}}(t)$ and lower $\text{BPR}_{\text{inter}}(t)$ controlling for baseline token surprisal $\text{NLL}_0(t)$. | Per-token loss & $\bar{H}_{\text{route}}(t)$ logged in Wave 0/1 (zero extra passes). | Refuted if partial Spearman $|\rho(\bar{H}_{\text{route}}, \log \text{BPR}_{\text{inter}} \mid \text{NLL}_0)| < 0.15$ or positive on both `30B-A3B` and `35B-A3B`. |

---

## 3. Verified Model Roster & Instruments (`transformers 5.22.1`, `fp32` hook math)

### 3.1 Model Roster (All Verified Live on HF 2026-11-25, `gated=False`, Exact `bf16` Weights)

| Role | Model ID | Pinned SHA (10) | Type / Details | $L$ | $d$ | $d/L$ | $d_{\text{act}}$ / layer | $d_{\text{tot}}$ / layer | Size GiB | Hardware |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Preflight + MoE 32×** | `Qwen/Qwen3.6-35B-A3B` | `345d467b11` | `qwen3_5_moe` (256×512 top-8 + 512 gated shared; 3:1 DeltaNet) | 40 | 2048 | 51.2 | 4,096 (+512) | 131,072 (+512) | 66.97 | Colab `G4` 96G |
| **Dense 1** | `Qwen/Qwen3-0.6B` | `c1899de289` | Dense SwiGLU | 28 | 1024 | 36.6 | 3,072 | 3,072 | 1.40 | Colab `L4` 24G |
| **Dense 2 (Active Match)** | `Qwen/Qwen3-1.7B` | `70d244cc86` | Dense SwiGLU | 28 | **2048** | 73.1 | **6,144** | 6,144 | 3.78 | Colab `L4` 24G |
| **Dense 3** | `Qwen/Qwen3-4B` | `1cfa9a7208` | Dense SwiGLU (S3 cached) | 36 | 2560 | 71.1 | 9,728 | 9,728 | 7.49 | Colab `L4` / AWS `g6e` |
| **Dense 4** | `Qwen/Qwen3-8B` | `b968826d9c` | Dense SwiGLU | 36 | 4096 | 113.8 | 12,288 | 12,288 | 15.26 | Colab `L4` / `A100` |
| **Dense 5** | `Qwen/Qwen3-14B` | `40c069824f` | Dense SwiGLU | 40 | 5120 | 128.0 | 17,408 | 17,408 | 27.51 | Colab `A100` 80G |
| **Dense 6 (Total Match)** | `Qwen/Qwen3-32B` | `9216db5781` | Dense SwiGLU | 64 | 5120 | 80.0 | 25,600 | 25,600 | 61.02 | Colab `G4` 96G |
| **MoE 16× (Matched Both)** | `Qwen/Qwen3-30B-A3B` | `ad44e777bc` | `qwen3_moe` (128×768 top-8, no shared) | 48 | **2048** | 42.7 | **6,144** | 98,304 | 56.87 | Colab `G4` 96G |
| **MoE 8× (C4 3rd MoE)** | `allenai/OLMoE-1B-7B-0125-Instruct` | `b89a7c4bc2` | `olmoe` (64×1024 top-8, no shared) | 16 | 2048 | 128.0 | 8,192 | 65,536 | 12.89 | Colab `L4` 24G |
| **Base Control A** | `Qwen/Qwen3-4B-Base` | `906bfd4b4d` | Dense SwiGLU Base (S3 cached) | 36 | 2560 | 71.1 | 9,728 | 9,728 | 7.49 | Colab `L4` 24G |
| **Base Control B** | `Qwen/Qwen3-30B-A3B-Base` | `1b75feb79f` | `qwen3_moe` Base (128×768 top-8) | 48 | 2048 | 42.7 | 6,144 | 98,304 | 56.87 | Colab `G4` 96G |
| **Sealed Gemma 1** | `google/gemma-4-E2B-it` | `4adf15748d` | Dense IT (PLE=256; `double_wide`: L0–14 `6144`, L15–34 `12288`) | 35 | 1536 | 43.9 | 6,144 / 12,288 | 6,144 / 12,288 | 9.54 | Colab `L4` 24G |
| **Sealed Gemma 2** | `google/gemma-4-E4B-it` | `4ecc2ba63b` | Dense IT (PLE=256, uniform `10240`) | 42 | 2560 | 61.0 | 10,240 | 10,240 | 14.89 | Colab `L4` 24G |
| **Sealed Gemma 3 (Within-Layer)** | `google/gemma-4-26B-A4B-it` | `4d7ae4984b` | Parallel Dense (`2112`) + MoE (`128×704`, top-8 = `5632`, `16×`), separate post-FFN norms | 30 | 2816 | 93.9 | 2,112 + 5,632 | 2,112 + 90,112 | 48.07 | Colab `G4` 96G |
| **Sealed Gemma 4 (Total Match)** | `google/gemma-4-31B-it` | `842da3794e` | Dense IT (PLE=0) | 60 | 5376 | 89.6 | 21,504 | 21,504 | 58.25 | Colab `G4` 96G |

*Note on `transformers 5.22.1` fused 3D MoE weights:* All four MoE architectures (`Qwen3MoeExperts`, `Qwen3_5MoeExperts`, `Gemma4TextExperts`, `OlmoeExperts`) share the identical fused `forward(hidden_states, top_k_index, top_k_weights)` signature with 3D `gate_up_proj` and `down_proj` parameters. `studies/scaleregime/lib/hooks.py` wraps `experts.forward` directly.

### 3.2 Exact Instruments (`fp32` Residual & Activation Arithmetic)

1. **I1 — Dynamic Masking, `BPR_within` × `BPR_inter`, `BPR_bulk`, and Structured SVD Control:**
   - Primary orthogonal transform: exact 2-pass permuted signed orthonormal DCT-II `Q_{2Pi} = D_3 C Pi D_2 C D_1` (`O(d log d)`, `<0.5 MB`/layer, `<1e-6` orthogonality error, zero padding, zero 1-pass spike bias), validated once against exact QR Haar on `Qwen3-1.7B` in Wave 0.
   - Core ablation grid: `p ∈ {0.50, 0.75, 0.90, 0.921875, 0.95, 0.98}` (BOS excluded by default; BOS-included logged at `p=0.90, 0.921875`).
   - Core arms per model:
     - `identity` (`p=0`, `G_IDENT` check)
     - `native_global` (`|h|` or MoE `|g_r h^{(e_r)}|`), `native_per_expert` (MoE), `wnorm_global` (`|h_j| * ||W_down[:,j]||_2`)
     - `rot_within` (`Q_{2Pi}` inside each expert for MoE, or full MLP for dense, 3 seeds) and `rot_across` (MoE full active vector `K * d_exp`, 3 seeds)
     - `bulk_native` & `bulk_rot` (top-16 static corpus-mean-energy neurons kept unrotated & unmasked in BOTH arms -> `BPR_bulk(p; 16)`)
     - `post_se` sensitivity (`layers 4..L-1` at `p=0.90`)
     - `svd_within` (structured operator null: fixed right-singular basis of `down_proj` at `p=0.90`, `k < d_model`)
     - `depth_bands` (early / mid / late layer thirds at `p=0.90` for `H_DEPTH_PHASE`)
     - `full_mlp` (`R+S`) vs `routed_only` (`R`) on `Qwen3.6-35B-A3B`
     - `gemma-4-26B-A4B-it` parallel branch arms (`C3`): dense-only vs MoE-only masking, `p=1.0` (`FCL`), and uniform post-norm shrinkage `α_0 = 0.2` (`α_eq`).
   - Zero-extra-pass diagnostics logged on baseline pass: per-layer `eta_nat(p)`, `N_eff`, static vs dynamic top-16 energy share, write-norm Gini/kurtosis, `r_eff / d_model` (I4), and per-token router energy entropy `H_route(t)` (MoE).
2. **I2 — Native vs. Rotated & Full Readout Efficiency (`NCR`) + Causal Steering:**
   - 4 disjoint public binary domain suites (256 train / 256 held-out test, verified parquet HF datasets in `lib/probes.py`), L2 logistic probes at normalized depths `0.25, 0.50, 0.75` for top-$k$ (`k ∈ {1, 4, 16, 64}`) native vs `Q_{2Pi}` rotated (3 seeds) vs full MLP vs shuffled labels (`G_POS_I2`), plus norm-matched causal steering on 32 items/domain on key contrast models (`1.7B, 4B, 32B, 30B-A3B, Gemma 4`).
3. **I3 — Compositional Causal Isolation (`S_off`) & RMSNorm Radial Coupling:**
   - At 3 depths (`0.25, 0.50, 0.75`), 32–48 disjoint active target neuron pairs `(A, B)`, top-32 upstream drivers via layer-local/checkpointed `grad × act` (prevents 32B OOM on 96GB G4!), mean-ablating `own`, `cross`, and `rand_matched` (`±10%` on both summed `|ā|` AND summed write norm on ≥85% pairs, `G_MATCH_I3`). Logs both all-position and marked-token modes, plus residual-norm shift `δ||x||/||x||` (RMSNorm radial coupling) and `|U_A ∩ U_B|/m` hub overlap.
4. **I4 — Write-Space Effective Rank (`r_eff / d_model`) & Per-Expert Conditional Rank:**
   - Computed online in `fp32` via exact streaming `[d_model, d_model]` covariance during I1 (`0` extra forward passes!), plus per-expert conditional write rank vs pooled layer rank on MoEs.

---

## 4. Data, Splits, Gates, and Statistical Rules

- **Corpus (`lib/data.py`):** Exact raw UTF-8 strings from `Salesforce/wikitext` (`wikitext-2-raw-v1`: `validation` split = 64 calibration windows; `test` split = 128 sealed confirmatory windows, strictly disjoint documents, SHA-256 manifest committed before Wave 0). Reports BOTH `nats/token` (within-family / Goodfire preflight) and exact tokenizer-invariant `bits/UTF-8 byte (bpb)` (cross-family).
- **Seven Validity Gates (`lib/gates.py`):** `G_IDENT` (`< 1e-5` nats dense/fp32; `< 5e-4` nats `bf16` MoE for CUDA non-associative `index_add_`), `G_POS_I1` (`NLL_0 ∈ (0, 15.0)` AND `ΔNLL(0.99) ∈ (0.50, 50.0)` non-shared / `(0.25, 50.0)` shared-expert routed-only), `G_ORTHO` (`ortho_err < 1e-5` fp32 AND `|ΔNLL_rot(p=0)| < 5e-4` bf16), `G_PREFLIGHT` (`Qwen3.6-35B-A3B` Top-320 `RelΔNLL ∈ [0.015, 0.060]`, **PASSED at `0.0319`**), `G_POS_I2` (`AUROC_full ≥ 0.85` on ≥3/4 domains AND `AUROC_shuf ∈ [0.45, 0.55]`), `G_MATCH_I3` (`≥85%` pairs within `±10%` on both `|ā|` and write norm, `F_own ≥ 0.20`, identity `< 1e-5`), `G_SAMPLES` (strict `\n`-only JSONL, ≥1 low-loss correct + ≥1 high-loss wrong real sample per arm). Every gate fails loudly (`VOID`) on its registered failing input in `dryrun.py`.
- **Frozen Statistical Plan & Calibrated Thresholds (Frozen at `scaleregime-freeze-1` from Wave 0 `calib` SE `≈ 0.01` on `RelΔNLL`, `≈ 0.15` on `BPR`):**
  - 10,000-draw paired cluster bootstrap over windows (I1/I2/I4) or pairs (I3), SHA-256 deterministic seeds, BH FDR `q=0.05` on secondary cells.
  - **C1 (`H_ROTINV`):** Refuted if lower 95% CI of `BPR_bulk(0.90) > 1.50` on ≥4 models AND native beats rotated top-16 probe (`ΔAUROC > +0.05`, CI > 0).
  - **C2 (`H_ROUTING` vs `H_SCALE` vs `H_EXPERT_ONLY`/`H_NEURON_CLEAN`):** `H_ROUTING` wins if `30B-A3B` beats BOTH `1.7B` and `32B` by ≥25% relative reduction in `RelΔNLL(0.90)` (`RelΔ_MoE <= 0.75 * RelΔ_dense`, lower 95% CI > 0) AND exceeds both on `BPR_bulk(0.90)` by `> 0.50` (lower CI > 0). `H_SCALE` wins if dense `0.6B–32B` has monotonic log-linear `R^2 > 0.85` AND `30B-A3B` lies within `±25%` of the `32B` dense prediction. `H_EXPERT_ONLY` wins over `H_NEURON_CLEAN` if `BPR_within(0.90)` on `30B-A3B` and `OLMoE` does NOT exceed dense `1.7B` (95% CI upper bound fails to beat `1.7B`) while `BPR_inter(0.90) > 1.50` (lower 95% CI > 1.50) and scales monotonically with $E/K$.
  - **C3 (`gemma-4-26B-A4B-it` parallel):** Compare `BPR^(b)(0.90)`, `FCL^(b)(0.90)`, and quadratic `α_eq^(b)(0.90)` between dense (`2112`) and MoE (`128×704`, top-8) branches on identical tokens.
  - **C4 (Blind `Gemma 4` prediction):** Fit $\log\text{Rel}\Delta\text{NLL}_{\text{nat}}(0.90) = \beta_0 + \beta_1 \log d_{\text{tot}} + \beta_2 \log(d_{\text{tot}}/d_{\text{act}})$ (plus diagnostic `+ \beta_3 \log(d/L)`) strictly on discovery models (`Qwen3` 6 dense + `30B-A3B` `16×` + `35B-A3B` `32×` + `OLMoE-1B-7B` `8×`), commit predictions at `scaleregime-pred-gemma4` BEFORE touching `Gemma 4`, then evaluate out-of-sample `R^2 > 0.75` and `H_PLE_ABSORB` residual sign test on `gemma-4-{E2B-it, E4B-it, 26B-A4B-it, 31B-it}`.
  - **C5 (`H_DECOUPLE`):** Correlate `BPR_bulk(0.90)` against `S_off`, `ΔS_off`, and `r_eff / d_model` across `Qwen3-{0.6B, 1.7B, 4B, 8B, 14B, 32B, 30B-A3B}` and `Gemma 4`.
  - **C6 (`H_MID_ANTI` & `H_RADIAL_FLIP`, newly frozen pre-Wave 1):** On `split=confirm` (128 windows): (a) `H_MID_ANTI` holds if `BPR_mid < min(BPR_early, BPR_late)` AND `FPR_mid = BPR_mid / (0.5607/eta_mid) < 0.50` on ≥6/8 discovery models, with `BPR_mid <= 1.25` on deep MoEs (`30B-A3B`, `35B-A3B`, sealed `26B-A4B-it` MoE); (b) `H_RADIAL_FLIP` holds if `isotropic_shrink_matched(0.90) < 0.75 * native(0.90)` on narrow dense models (`0.6B–4B`) AND `svd_within / native` is strictly larger on MoEs (`> 1.50`) than on narrow dense models (`< 1.10`).

---

## 5. Parallel Execution Waves & Realistic Budget (Colab Ultra 3,051 CU Available)

| Wave | Scope & Parallel Workers | Hardware (Parallel) | Est. GPU-h (Wall-Clock) | Est. CU | Gate |
|---|---|---|---:|---:|---|
| **Wave -1 (Local)** | Full-text lit audit (done), HF/transformers introspection (done), `lib/` + `dryrun.py` 7/7 failing-input suite, manifests. | Laptop | `0` | `0` | `dryrun.py` 100% green |
| **Wave 0 (Preflight + Kill Test)** | Parallel: `G4 #1` runs `Qwen3.6-35B-A3B` (Goodfire Top-320 + `R+S` + `BPR_within/inter/bulk`); `G4 #2` runs `Qwen3-30B-A3B` (`BPR_within/inter/bulk` + post-SE); `L4 #1` runs `Qwen3-1.7B` (`BPR` + exact QR Haar equivalence check) + `OLMoE-1B-7B`. | 2× `G4` + 1× `L4` in parallel | `~2.0` GPU-h (`~45 min` wall) | `~16` CU | `G_PREFLIGHT`, `G_IDENT`, `G_ORTHO`, `G_SAMPLES` pass; open samples; **Meta-Gate M0**; freeze at **`scaleregime-freeze-1`** |
| **Wave 1 (Discovery Ladder)** | Parallel fan-out: `L4` runs `0.6B, 1.7B, 4B, 4B-Base, 8B, OLMoE-1B-7B`; `A100` runs `14B`; `G4` runs `32B, 30B-A3B, 30B-A3B-Base, 35B-A3B` on 128 confirmatory windows (I1+I2+I4). | 3–4 parallel Colab VMs (`L4`/`A100`/`G4`) | `~5.0–7.0` GPU-h (`~1.5–2.0 h` wall) | `~35–50` CU | All gates pass; samples audited; **Meta-Gate M1**; theory update; commit blind `Gemma 4` predictions **`scaleregime-pred-gemma4`** |
| **Wave 2 (Causal Isolation I3)** | Checkpointed `grad × act` + `±10%` energy/write-matched random spillover + RMSNorm coupling on `Qwen3-{1.7B, 4B, 32B, 30B-A3B}` (+ `OLMoE-1B-7B`). | 1× `L4` + 1× `G4` in parallel | `~2.5–3.5` GPU-h (`~1.5 h` wall) | `~18–25` CU | `G_MATCH_I3` passes; **Meta-Gate M2**; commit blind `S_off` predictions for `Gemma 4` |
| **Wave 3 (Unblind Sealed Gemma 4)** | Run I1–I4 + `C3` within-layer parallel dense-vs-MoE dissection on `gemma-4-{E2B-it, E4B-it, 26B-A4B-it, 31B-it}`. Fill Prediction Grid once. | 1× `L4` + 2× `G4` in parallel | `~3.5–4.5` GPU-h (`~1.5 h` wall) | `~28–36` CU | All gates pass; Prediction Grid filled; **Meta-Gate M3**; second-model `result-review` audit |
| **Wave 4 (Adaptive Opportunity Pivot)** | Follow the strongest unexpected discovery or modular-editing bridge discovered in Waves 0–3 (separate dated mini-freeze `SPEC_AMEND_W4.md`). | Parallel Colab | `~2.0–4.0` GPU-h | `~15–30` CU | Mini-freeze + independent audit |

**Realistic total core budget (Waves 0–3):** `~13–17` GPU-hours (`~97–127` Colab CU = `~$10–$13`, `<4.5%` of our `3,051 CU` balance), executing in `~5–6` hours wall-clock via parallel GPUs.

---

## 6. Filled Prediction Grid (Filled Once at Sealed Unblinding, 2026-11-25)

*Filled strictly once after Wave 3 sealed `Gemma 4` completion, `scaleregime-pred-gemma4` blinding verification, and independent second-model `result-review` audit. `†` denotes Wave 1 `bf16` MoE runs whose only failed gate was pre-calibration `G_IDENT` (`6.59e-4–1.05e-3` vs `5e-4` from `transformers 5.x` `grouped_mm` vs `F.linear` kernel order; all pass Wave 3's `2e-3` tolerance); `‡` denotes `I3` MoE runs failing strict `1e-5` identity due to the same `grouped_mm`/`F.linear` kernel mismatch while `G_MATCH_I3` matching (`96.9–97.9%`) and `F_own` (`0.35–0.46`) pass.*

| Model | Role | $\text{NLL}_0$ (bpb) | $\text{Rel}\Delta\text{NLL}_{\text{nat}}(0.90)$ | $\text{BPR}_{\text{within}}(0.90)$ | $\text{BPR}_{\text{inter}}(0.90)$ | $\text{BPR}_{\text{bulk}}(0.90;16)$ | $\text{NCR}(16)$ / $\Delta\text{AUROC}$ | $S_{\text{off}}$ / $\Delta S_{\text{off}}$ | $r_{\text{eff}}/d$ | Blind Pred (`bpb` $\text{Rel}\Delta$) | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3.6-35B-A3B` (`R` / `R+S`) | Preflight MoE 32× | `0.692` | `0.0364` / `0.0739` (`R`: `0.0472` at `92.2%`) | `2.71` / `8.89` | `4.09` / — | `1.78` / — | — | — | `0.180` | Goodfire `~0.029` (`R`, nats; `w0=0.0319`) | `VOID`† (`G_PREFLIGHT` PASS) |
| `Qwen3-0.6B` | Qwen Dense | `1.151` | `0.4301` | `3.87 [3.80, 3.94]` | `1.00` | `3.60 [3.53, 3.66]` | `1.047` / `+0.0537` | `0.0132` / `+0.0080` | `0.239` | — | `PASS` |
| `Qwen3-1.7B` | Qwen Dense (Active Match) | `1.047` | `0.3344` | `6.61 [6.41, 6.84]` | `1.00` | `5.88 [5.72, 6.06]` | `1.044` / `+0.0470` | `0.0168` / `+0.0081` | `0.204` | — | `PASS` |
| `Qwen3-4B` | Qwen Dense | `0.978` | `0.2800` | `6.11 [5.86, 6.41]` | `1.00` | `5.05 [4.85, 5.28]` | `1.065` / `+0.0567` | `0.0131` / `+0.0079` | `0.187` | — | `PASS` |
| `Qwen3-4B-Base` | Base Control | `0.771` | `0.3526` | `6.61 [6.43, 6.83]` | `1.00` | `4.50 [4.38, 4.64]` | — | `0.0041` / `+0.0020` | `0.182` | — | `PASS` |
| `Qwen3-8B` | Qwen Dense | `0.862` | `0.2340` | `8.82 [8.38, 9.37]` | `1.00` | `6.45 [6.17, 6.81]` | `1.098` / `+0.0643` | `0.0045` / `+0.0024` | `0.141` | — | `PASS` |
| `Qwen3-14B` | Qwen Dense | `0.821` | `0.1373` | `10.74 [10.20, 11.40]` | `1.00` | `8.22 [7.80, 8.70]` | `1.012` / `+0.0567` | `0.0057` / `+0.0036` | `0.136` | — | `PASS` |
| `Qwen3-32B` | Qwen Dense (Total Match) | `0.763` | `0.2910` | `5.72 [5.51, 5.95]` | `1.00` | `3.78 [3.63, 3.93]` | `1.252` / `+0.0934` | `0.0023` / `+0.0017` | `0.182` | — | `PASS` |
| `Qwen3-30B-A3B` | Qwen MoE 16× | `0.803` | `0.0828` | `3.22 [3.00, 3.49]` | `2.28 [2.22, 2.34]` | `1.96 [1.84, 2.09]` | `1.023` / `+0.0562` | `0.0056` / `+0.0050`‡ | `0.300` | — | `PASS` (`I1+I2`), `VOID`‡ (`I3`) |
| `Qwen3-30B-A3B-Base` | Base MoE Control | `0.680` | `0.0947` | `4.27 [3.97, 4.60]` | `2.16 [2.10, 2.21]` | `1.71 [1.60, 1.82]` | — | — | `0.337` | — | `VOID`† |
| `OLMoE-1B-7B-0125-Instruct` | MoE 8× (C4 point) | `0.856` | `0.1536` | `3.06 [2.93, 3.20]` | `1.65 [1.62, 1.68]` | `2.15 [2.05, 2.26]` | `1.010` / `+0.0702` | `0.0148` / `+0.0057`‡ (`v2`) | `0.372` | — | `VOID`† (`I1`), `VOID` (`I3` 83.3% match) |
| `gemma-4-E2B-it` | **Sealed** Dense PLE | `1.731` | `0.1071` | `9.10 [8.21, 10.34]` | `1.00` | `4.54 [4.10, 5.12]` | `0.971` / `+0.0072` | `0.0127` / `+0.0102` | `0.009` | `0.2721 [0.1047, 0.7073]` (Mod B: `0.4256`) | `PASS` (`I1+I2+I3+W4`) |
| `gemma-4-E4B-it` | **Sealed** Dense PLE | `1.445` | `0.1181` | `9.94 [9.24, 10.95]` | `1.00` | `7.15 [6.66, 7.91]` | `1.030` / `+0.0380` | `0.0264` / `+0.0133` | `0.010` | `0.2666 [0.1026, 0.6930]` (Mod B: `0.3272`) | `PASS` (`I1+I2+I3+W4`) |
| `gemma-4-26B-A4B-it` (Dense) | **Sealed** Within-Layer Dense | `3.240` | `+0.3545` (`FCL +0.190`) | `0.85 [0.76, 0.95]` | `1.00` | `1.25 [1.13, 1.36]` | `1.053` / `+0.0553` (model) | `0.1120` / `+0.0260` | `0.015` (model) | `0.4597 [0.1311, 1.6115]` (Mod B: `0.2235`) | `PASS` (`C3+I2+I3`) |
| `gemma-4-26B-A4B-it` (MoE) | **Sealed** Within-Layer MoE 16× | `3.240` | `-0.0502` (`FCL -0.052`; comb. `+0.2542`) | `-5.45` (`rot-nat +3.20` nats; comb. `2.22`) | `0.56` (comb. `0.73`) | `-0.81` (`rot-nat +0.88` nats) | `1.053` / `+0.0553` (model) | `0.0391` / `+0.0098`‡ | `0.015` (model) | `0.0853 [0.0244, 0.2981]` (Mod B: `0.0438`) | `PASS` (`C3+I2+Pre`), `VOID`‡ (`I3`) |
| `gemma-4-31B-it` | **Sealed** Dense Total Match | `2.625` | `0.4338` | `1.21 [1.14, 1.27]` | `1.00` | `2.72 [2.58, 2.85]` | `1.245` / `+0.0851` | `0.0316` / `+0.0152` | `0.003` | `0.2064 [0.0733, 0.5813]` (Mod B: `0.2438`) | `PASS` (`I1+I2+I3`) |

---

## 7. Meta-Improvement Gate (`META_LOG.md`) & Closeout Rules

After every wave (`M0, M1, M2, M3`), execute the 4-part Meta-Gate in [META_LOG.md](META_LOG.md) without modifying frozen confirmatory rules:
1. **Speed & workflow telemetry:** Record minutes to first GPU second, GPU util %, seconds/model, and remove the single slowest bottleneck in code immediately.
2. **Bayesian hypothesis update & fast-kill/pivot:** Update explicit probabilities over all hypotheses; apply Wave 0 fast-kill if `BPR_bulk < 1.15`, or expand winning leads cleanly.
3. **Theory synthesis upgrade:** Update [THEORY_SYNTHESIS.md](THEORY_SYNTHESIS.md) with new mechanisms/laws and commit one new falsifiable numerical prediction before launching the next wave.
4. **Hardening in code:** Promote any anomaly seen in `samples/*.jsonl` to a unit test in `dryrun.py` and failing input in `gates.py`.
5. **Independent closeout:** A separate critic subagent runs `result-review` directly on raw `metrics.json`, `controls.json`, and `samples/` before writing `RESULTS.md` and regenerating all figures.
