# KEYGRAFT Paper-Final Master Tables (Machine-Generated from All 28/28 `v4–v8` + `v8.1` Polish Persisted Disk JSONs)

> **Zero Hardcoded Prose Numbers:** Every numerical entry, confidence interval, exact McNemar $p$-value, Durkalski answer-clustered $p$-value, Dedup-O $p$-value, Holm–Bonferroni adjusted $q$-value, and analytical law residual in this document is computed programmatically by [`studies/keygraft/export_master_tables.py`](export_master_tables.py) directly from all **28/28** persisted `results/keygraft/v[45678]_*` summary JSONs, raw `samples/*.jsonl` artifacts, and all **4/4** `results/keygraft/v81_polish/` blocks (`A1, A2, B, C`).

### Persisted Artifact Manifest (`28/28` `v4–v8` + `v8.1` Polish Verified Summaries Loaded)

| Wave | Count | Loaded Persisted Directories / Blocks |
|---|---|---|
| `v4` | 7 | `v4_exp12_qwen25`, `v4_exp12_qwen3`, `v4_exp34_olmoe`, `v4_exp34_qwen25`, `v4_exp34_qwen3`, `v4_exp5_olmoe`, `v4_exp5_qwen3_30b_a3b` |
| `v5` | 5 | `v5_exp5b_llama_qwen3_30b_dual`, `v5_exp5b_mistral_qwen3_30b`, `v5_exp5b_qwen25_olmoe`, `v5_exp6_qwen25`, `v5_exp6_qwen3` |
| `v6` | 4 | `v6_exp7_olmoe`, `v6_exp7_qwen25`, `v6_exp7_qwen3`, `v6_exp7_qwen3_30b` |
| `v7` | 4 | `v7_exp7b_mistral_qwen25`, `v7_exp7b_qwen25_olmoe`, `v7_exp8_qwen25`, `v7_exp8_qwen3` |
| `v8` | 8 | `v8_exp9a_mistral_qwen25`, `v8_exp9a_qwen25_olmoe`, `v8_exp9a_llama_qwen3_8b`, `v8_exp9a_llama_qwen3_30b`, `v8_exp9b_llama_qwen25`, `v8_exp9b_mistral_qwen25`, `v8_exp9b_qwen25_olmoe`, `v8_exp9b_llama_qwen3_8b` |
| `v8.1` | 4 blocks | `v81_polish` (`v81_polish_summary.json`, `block_A1.done.json`, `block_A2.done.json`, `block_B.done.json`, `block_C.done.json`) |

---
## Table 1 — Complete 4-Tier Epistemic & Statistical Master Table (7 Proven Theorems + 7 Tier-4 Bounded Empirical Laws I–VII)

### Table 1A — Seven Proven Mathematical Theorems & Exact Metal Verification

| Theorem / Identity | Tier | Scope / Cells | Metal-Verified Precision / Agreement | Exact Assumptions | Disk Artifacts |
|---|---|---|---|---|---|
| T1: Lemma 1 (Haar Nullspace Leak) | Tier 4 (Math) | 15 cells (3 archs × 5 N_fit) | Max \|emp − pred\| = 0.0164 (11 underdet., 0.0000 at ρ_span=1) | Untruncated polar R_⊥ under isotropic held-out z_⊥ | `v4_exp34_{qwen25,qwen3,olmoe}` |
| T2: Lemma 2b / 3b (Bessel-K1 / Craig–Bessel) | Tier 4 (Math) | 6 EXP-4a cells + 4 J-Lens runs | Max \|emp − τ_k K_1(τ_k)\| = 0.0154 pp; bulk ρ_dv = 0.0029–0.0076 | Haar Q_{2Π} product-normal tail (D → ∞, ρ_dv ≈ 0) | `v4_exp34_{qwen25,qwen3}`, `v6/v7_exp7*` |
| T3: Lemma 3a + Exact Basu–Jensen Finite-D Chi-Tail | Tier 4 (Math) | 18 cells (6 pairs × 3 k, D ∈ {768..18944}) | Exact integral max \|err\| = 0.0050 pp (v6) / 0.0128 pp (18/18) vs asymp 0.1116 pp | Exact for every finite D ≥ 1 via Basu independence T(Z) ⊥ \|\|Z\|\|^2 | `v6_exp7_*`, `v7_exp7b_*` |
| T4: Pointwise Odd–Even SiLU & Flat-RMS Variance-Overshoot | Tier 4 (Math) | 2 EXP-8 + 4 EXP-9A pairs | fp32 parity ≤ 4.77e-07; R_mse(sign)=0.232..0.265, R_mse(flat)=-2.34..-0.57 | Distribution-free pointwise identity; flat-RMS R_mse^odd = 1 − (1−γ_1)/(1−ρ_g) | `v7_exp8_*`, `v8_exp9a_*` |
| T5: 2D Gauss–Hermite SwiGLU Null & Bilinear Contraction | Tier 4 (Math) | 6 EXP-7/7b pairs (3 donors × 4 recips) | Sym null Gate/Up = 1.02–1.03 vs bulk emp = 0.734–0.992 | Zero nonlinear odd Hermite modes in SiLU; causal >1.5× is learned geometry | `v6_exp7_*`, `v7_exp7b_*` |
| T6: 3-Stratum Plaquette Holonomy Partition of Unity | Tier 4 (Math) | 6 runs (2 EXP-8 + 4 EXP-9B, 8/8 sides) | All holonomy diagonals exact: min=1.000000, max=1.000000 | Exact identity on orthogonal plaquettes R_{l+1}^T R_l across Σ = Σ_top + Σ_tail + Σ_0 | `v7_exp8_*`, `v8_exp9b_*` |
| T7: Anisotropic Fisher Reversal & β^2-Homogeneity + Gate Convexity | Tier 4 (Math) | 12 cells (4 EXP-9B pairs × 3 fams) | blend ΔKL = +0.051..+0.813 (12/12 worse); add drop 8.3×–48.4× vs pred 1/r^2=7.9×–25.2× | Local quadratic O(α^3) Fisher pullback; γ_⊥ < 1 − (1+κ)^{-2} triggers blend reversal | `v8_exp9b_*` |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:theorems</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{Seven proven mathematical theorems and exact algebraic/statistical identities verified across persisted KEYGRAFT artifacts with zero fitted free parameters.}
\label{tab:theorems}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llp{3.0cm}p{5.5cm}p{4.0cm}l}
\toprule
\textbf{Theorem / Identity} & \textbf{Tier} & \textbf{Scope / Cells} & \textbf{Metal-Verified Precision / Agreement} & \textbf{Exact Assumptions} & \textbf{Disk Artifacts} \\
\midrule
T1: Lemma 1 (Haar Nullspace Leak) & Tier 4 (Math) & 15 cells (3 archs $\times$ 5 N\_fit) & Max |emp $-$ pred| = 0.0164 (11 underdet., 0.0000 at $\rho$\_span=1) & Untruncated polar R\_$\perp$ under isotropic held-out z\_$\perp$ & v4\_exp34\_\{qwen25,qwen3,olmoe\} \\
T2: Lemma 2b / 3b (Bessel-K1 / Craig--Bessel) & Tier 4 (Math) & 6 EXP-4a cells + 4 J-Lens runs & Max |emp $-$ $\tau$\_k K\_1($\tau$\_k)| = 0.0154 pp; bulk $\rho$\_dv = 0.0029--0.0076 & Haar Q\_\{2$\Pi$\} product-normal tail (D $\rightarrow$ $\infty$, $\rho$\_dv $\approx$ 0) & v4\_exp34\_\{qwen25,qwen3\}, v6/v7\_exp7* \\
T3: Lemma 3a + Exact Basu--Jensen Finite-D Chi-Tail & Tier 4 (Math) & 18 cells (6 pairs $\times$ 3 k, D $\in$ \{768..18944\}) & Exact integral max |err| = 0.0050 pp (v6) / 0.0128 pp (18/18) vs asymp 0.1116 pp & Exact for every finite D $\ge$ 1 via Basu independence T(Z) $\perp$ ||Z||\textasciicircum{}2 & v6\_exp7\_*, v7\_exp7b\_* \\
T4: Pointwise Odd--Even SiLU \& Flat-RMS Variance-Overshoot & Tier 4 (Math) & 2 EXP-8 + 4 EXP-9A pairs & fp32 parity $\le$ 4.77e-07; R\_mse(sign)=0.232..0.265, R\_mse(flat)=-2.34..-0.57 & Distribution-free pointwise identity; flat-RMS R\_mse\textasciicircum{}odd = 1 $-$ (1$-$$\gamma$\_1)/(1$-$$\rho$\_g) & v7\_exp8\_*, v8\_exp9a\_* \\
T5: 2D Gauss--Hermite SwiGLU Null \& Bilinear Contraction & Tier 4 (Math) & 6 EXP-7/7b pairs (3 donors $\times$ 4 recips) & Sym null Gate/Up = 1.02--1.03 vs bulk emp = 0.734--0.992 & Zero nonlinear odd Hermite modes in SiLU; causal >1.5$\times$ is learned geometry & v6\_exp7\_*, v7\_exp7b\_* \\
T6: 3-Stratum Plaquette Holonomy Partition of Unity & Tier 4 (Math) & 6 runs (2 EXP-8 + 4 EXP-9B, 8/8 sides) & All holonomy diagonals exact: min=1.000000, max=1.000000 & Exact identity on orthogonal plaquettes R\_\{l+1\}\textasciicircum{}T R\_l across $\Sigma$ = $\Sigma$\_top + $\Sigma$\_tail + $\Sigma$\_0 & v7\_exp8\_*, v8\_exp9b\_* \\
T7: Anisotropic Fisher Reversal \& $\beta$\textasciicircum{}2-Homogeneity + Gate Convexity & Tier 4 (Math) & 12 cells (4 EXP-9B pairs $\times$ 3 fams) & blend $\Delta$KL = +0.051..+0.813 (12/12 worse); add drop 8.3$\times$--48.4$\times$ vs pred 1/r\textasciicircum{}2=7.9$\times$--25.2$\times$ & Local quadratic O($\alpha$\textasciicircum{}3) Fisher pullback; $\gamma$\_$\perp$ < 1 $-$ (1+$\kappa$)\textasciicircum{}\{-2\} triggers blend reversal & v8\_exp9b\_* \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

### Table 1B — Seven Tier-4 Bounded Empirical Laws (I–VII) With Full Multi-Test & Clustered Statistical Support

| Tier-4 Bounded Law | Pairs (N_d × N_r) | Sample Size n | Headline Effect (Clean -[B+C+D] & ΔLogP / Geometry) | 95% Cluster CI | Exact McN / Perm p | Dedup-O / Durkalski p | Holm–Bonf. q | Disk Artifacts |
|---|---|---|---|---|---|---|---|---|
| Law I: Joint Subspace Embeddability (R_joint / R_full3) | 3 × 4 (6 pairs + 2 prefix) | n_test=1000 (6/6) | h_mid 96.6–98.0%, d_mlp 96.5–100.7%; d_attn 29.8–35.7% → 96.6–97.0% (R_full3) | Planted twins 1.000000; PA cos^2=0.061–0.086 | — (geom.) | — (geom.) | — (6/6 > 96.5%) | `v4_exp12_*`, `v4_exp5_*`, `v5_exp5b_*`, `v5_exp6_*` |
| Law II: Conditional MoE Within-Shared SwiGLU Dominance | 3 × 2 MoE (5+2 runs) | n=350 / run | C01−C00: +16.3..+28.9 pp (90.4–98.5% MoE gap; ΔLogP +0.98..+1.72); ov=78.6–81.9% | [+11.5, +34.0] pp | ≤ 7.24e-10 | O≤1.69e-09 / D≤8.25e-09 | ≤ 7.24e-10 | `v4_exp5_*`, `v5_exp5b_*`, `v8_exp9a_{qwen25_olmoe,llama_qwen3_30b}` |
| Law III: SwiGLU W_gate Micro-Router Double Dissociation | 3 × 4 (6 EXP-7 + 4 EXP-9A) | n=350 / run | G10−G01: +5.1..+23.4 pp (ΔLogP +0.38..+1.65); G10−G01_nm: +11.4..+24.0 pp (bulk < 1.00) | [+1.2, +28.6] pp | ≤ 0.0222 | D≤0.0747 (9A D≤1.31e-05) | ≤ 0.0222 (9A ≤3.20e-06) | `v6_exp7_*`, `v7_exp7b_*`, `v8_exp9a_*` |
| Law IV: Depth-Controlled W_up Directional Desynchronization | 3 × 4 (6 EXP-7 + 4 EXP-9A) | n=350 / run | Deep G01_nm−G00: -9.1..-3.1 pp (ΔLogP -1.16..-0.38) vs 10L OLMoE +2.3 pp; T-II R^2=0.970, L_crit=26.5 | Deep [-14.2, +1.1] pp | Deep≤0.1770; Sh=0.2559 | Deep D≤0.3054; Sh D=0.0023 | G01_nm≈G01 HB≥0.1543 (4/4 NS) | `v6_exp7_*`, `v7_exp7b_*`, `v8_exp9a_*` |
| Law V (Refined): Blind Forward-Sparsity \|Δm\| Native Privilege | 3 × 4 (6 EXP-7 + 4 EXP-9A) | n=350 / run | Full S_nat−Q2Π: +4.9..+16.3 pp (ΔLogP +0.38..+0.96); 5L Fwd +3.7..+11.7 pp (J-Lens ties 4/4 NS) | [+1.4, +20.9] pp | ≤ 0.0115 | D ≤ 0.0005 | ≤ 0.0460 (J-Lens HB≥0.1881) | `v4_exp34_*`, `v6_exp7_*`, `v7_exp7b_*`, `v8_exp9a_*` |
| Law VI: Bidirectional 4-Edge Plaquette Holonomy Time-Arrow | 3 × 3 (4 pairs × 2 sides = 8/8) | n_fit=2000, L=6..13 | h_mid Top-64 bwd−fwd: +0.049..+0.145 (8/8); d_mlp fwd/bwd: 2.32×–3.92× (8/8); 0-Var Null: 29.9×–235.3× (8/8) | Exact diag=1.0000 on 8/8 cells | — (exact sign 8/8, p=0.0078) | 8/8 monotone | 8/8 (all 3 strata) | `v7_exp8_*`, `v8_exp9b_*` |
| Law VII: OOF MMSE Shrinkage Double-Reversal (blend vs add) | 3 × 3 × 3 fams (12/12 cells) | n_known=100 / run | blend α=1 ΔKL: +0.051..+0.813 (12/12 worse); add α=1 KL drop 8.3×–48.4× (KL=0.0156..0.1367, Ret 82.7–97.0%) | add ΔKL [-1.82, -0.16] nats | add perm ≤ 1.00e-04 | blend perm ≤ 0.2609 | add HB ≤ 0.0012 | `v7_exp8_*`, `v8_exp9b_*` |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:master_laws</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{Master epistemic summary of KEYGRAFT's seven Tier-4 bounded empirical laws (I--VII) extracted programmatically from all 28 persisted JSON/JSONL artifacts.}
\label{tab:master_laws}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lllp{5.0cm}p{2.3cm}lll p{3.0cm}}
\toprule
\textbf{Tier-4 Bounded Law} & \textbf{Pairs (N\_d $\times$ N\_r)} & \textbf{Sample Size n} & \textbf{Headline Effect (Clean -[B+C+D] \& $\Delta$LogP / Geometry)} & \textbf{95\% Cluster CI} & \textbf{Exact McN / Perm p} & \textbf{Dedup-O / Durkalski p} & \textbf{Holm--Bonf. q} & \textbf{Disk Artifacts} \\
\midrule
Law I: Joint Subspace Embeddability (R\_joint / R\_full3) & 3 $\times$ 4 (6 pairs + 2 prefix) & n\_test=1000 (6/6) & h\_mid 96.6--98.0\%, d\_mlp 96.5--100.7\%; d\_attn 29.8--35.7\% $\rightarrow$ 96.6--97.0\% (R\_full3) & Planted twins 1.000000; PA cos\textasciicircum{}2=0.061--0.086 & -- (geom.) & -- (geom.) & -- (6/6 > 96.5\%) & v4\_exp12\_*, v4\_exp5\_*, v5\_exp5b\_*, v5\_exp6\_* \\
Law II: Conditional MoE Within-Shared SwiGLU Dominance & 3 $\times$ 2 MoE (5+2 runs) & n=350 / run & C01$-$C00: +16.3..+28.9 pp (90.4--98.5\% MoE gap; $\Delta$LogP +0.98..+1.72); ov=78.6--81.9\% & [+11.5, +34.0] pp & $\le$ 7.24e-10 & O$\le$1.69e-09 / D$\le$8.25e-09 & $\le$ 7.24e-10 & v4\_exp5\_*, v5\_exp5b\_*, v8\_exp9a\_\{qwen25\_olmoe,llama\_qwen3\_30b\} \\
Law III: SwiGLU W\_gate Micro-Router Double Dissociation & 3 $\times$ 4 (6 EXP-7 + 4 EXP-9A) & n=350 / run & G10$-$G01: +5.1..+23.4 pp ($\Delta$LogP +0.38..+1.65); G10$-$G01\_nm: +11.4..+24.0 pp (bulk < 1.00) & [+1.2, +28.6] pp & $\le$ 0.0222 & D$\le$0.0747 (9A D$\le$1.31e-05) & $\le$ 0.0222 (9A $\le$3.20e-06) & v6\_exp7\_*, v7\_exp7b\_*, v8\_exp9a\_* \\
Law IV: Depth-Controlled W\_up Directional Desynchronization & 3 $\times$ 4 (6 EXP-7 + 4 EXP-9A) & n=350 / run & Deep G01\_nm$-$G00: -9.1..-3.1 pp ($\Delta$LogP -1.16..-0.38) vs 10L OLMoE +2.3 pp; T-II R\textasciicircum{}2=0.970, L\_crit=26.5 & Deep [-14.2, +1.1] pp & Deep$\le$0.1770; Sh=0.2559 & Deep D$\le$0.3054; Sh D=0.0023 & G01\_nm$\approx$G01 HB$\ge$0.1543 (4/4 NS) & v6\_exp7\_*, v7\_exp7b\_*, v8\_exp9a\_* \\
Law V (Refined): Blind Forward-Sparsity |$\Delta$m| Native Privilege & 3 $\times$ 4 (6 EXP-7 + 4 EXP-9A) & n=350 / run & Full S\_nat$-$Q2$\Pi$: +4.9..+16.3 pp ($\Delta$LogP +0.38..+0.96); 5L Fwd +3.7..+11.7 pp (J-Lens ties 4/4 NS) & [+1.4, +20.9] pp & $\le$ 0.0115 & D $\le$ 0.0005 & $\le$ 0.0460 (J-Lens HB$\ge$0.1881) & v4\_exp34\_*, v6\_exp7\_*, v7\_exp7b\_*, v8\_exp9a\_* \\
Law VI: Bidirectional 4-Edge Plaquette Holonomy Time-Arrow & 3 $\times$ 3 (4 pairs $\times$ 2 sides = 8/8) & n\_fit=2000, L=6..13 & h\_mid Top-64 bwd$-$fwd: +0.049..+0.145 (8/8); d\_mlp fwd/bwd: 2.32$\times$--3.92$\times$ (8/8); 0-Var Null: 29.9$\times$--235.3$\times$ (8/8) & Exact diag=1.0000 on 8/8 cells & -- (exact sign 8/8, p=0.0078) & 8/8 monotone & 8/8 (all 3 strata) & v7\_exp8\_*, v8\_exp9b\_* \\
Law VII: OOF MMSE Shrinkage Double-Reversal (blend vs add) & 3 $\times$ 3 $\times$ 3 fams (12/12 cells) & n\_known=100 / run & blend $\alpha$=1 $\Delta$KL: +0.051..+0.813 (12/12 worse); add $\alpha$=1 KL drop 8.3$\times$--48.4$\times$ (KL=0.0156..0.1367, Ret 82.7--97.0\%) & add $\Delta$KL [-1.82, -0.16] nats & add perm $\le$ 1.00e-04 & blend perm $\le$ 0.2609 & add HB $\le$ 0.0012 & v7\_exp8\_*, v8\_exp9b\_* \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

### Table 1C — Per-Pair Disaggregated Statistics Across All 6/6 Cross-Family SwiGLU Pairs (Laws III–V, n=350 each)

| Pair (Donor → Recipient) | Bulk MSE G/U | G10−G01 Clean (ΔLogP) | G10−G01 95% CI | G10−G01 (McN / Durk / HB q) | T-I / T-II (G11−G10) | S_nat−Q2Π (k*) | S_nat−Q2Π (McN / Durk / HB q) | Artifact Dir |
|---|---|---|---|---|---|---|---|---|
| Llama-3.1 → OLMoE (10L MoE) | 0.738 | +5.14 pp (+0.38) | [+1.2 pp, +9.2 pp] | 0.0222 / 0.0747 / 0.0222 | -3.2 pp / +15.1 pp | +14.57 pp (k=8) | 4.64e-10 / 7.01e-10 / 2.32e-09 | `v6_exp7_olmoe` |
| Qwen2.5 → OLMoE (10L MoE) | 0.734 | +11.43 pp (+0.76) | [+7.1 pp, +16.2 pp] | 1.62e-07 / 3.46e-06 / 4.85e-07 | -1.6 pp / +7.7 pp | +10.86 pp (k=8) | 1.62e-09 / 1.23e-08 / 8.09e-09 | `v7_exp7b_qwen25_olmoe` |
| Llama-3.1 → Qwen2.5 (19L Dense) | 0.846 | +23.43 pp (+1.65) | [+18.3 pp, +28.6 pp] | 4.32e-21 / 6.32e-15 / 2.16e-20 | -9.5 pp / +6.4 pp | +16.29 pp (k=64) | 1.26e-12 / 4.25e-11 / 5.04e-12 | `v6_exp7_qwen25` |
| Mistral → Qwen2.5 (19L Dense) | 0.841 | +23.43 pp (+1.58) | [+18.7 pp, +28.3 pp] | 2.10e-20 / 3.19e-14 / 1.05e-19 | -8.3 pp / -6.5 pp | +15.14 pp (k=64) | 7.34e-11 / 4.25e-09 / 2.20e-10 | `v7_exp7b_mistral_qwen25` |
| Llama-3.1 → Qwen3-8B (23L Dense) | 0.840 | +14.00 pp (+1.34) | [+9.7 pp, +18.4 pp] | 5.38e-11 / 2.96e-08 / 2.69e-10 | -3.5 pp / +0.8 pp | +4.86 pp (k=64) | 0.0115 / 0.0005 / 0.0460 | `v6_exp7_qwen3` |
| Llama-3.1 → Qwen3-30B (35L MoE) | 0.992 | +18.29 pp (+1.29) | [+13.7 pp, +23.0 pp] | 6.31e-15 / 1.56e-11 / 3.79e-14 | -5.5 pp / -6.0 pp | +13.43 pp (k=8) | 5.52e-12 / 2.94e-09 / 2.76e-11 | `v6_exp7_qwen3_30b` |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:per_pair_exp7</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{Per-pair statistical breakdown across all six EXP-7/EXP-7b donor-recipient pairs (3 donor families $\times$ 4 recipient architectures, n=350 each).}
\label{tab:per_pair_exp7}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
\textbf{Pair (Donor $\rightarrow$ Recipient)} & \textbf{Bulk MSE G/U} & \textbf{G10$-$G01 Clean ($\Delta$LogP)} & \textbf{G10$-$G01 95\% CI} & \textbf{G10$-$G01 (McN / Durk / HB q)} & \textbf{T-I / T-II (G11$-$G10)} & \textbf{S\_nat$-$Q2$\Pi$ (k*)} & \textbf{S\_nat$-$Q2$\Pi$ (McN / Durk / HB q)} & \textbf{Artifact Dir} \\
\midrule
Llama-3.1 $\rightarrow$ OLMoE (10L MoE) & 0.738 & +5.14 pp (+0.38) & [+1.2 pp, +9.2 pp] & 0.0222 / 0.0747 / 0.0222 & -3.2 pp / +15.1 pp & +14.57 pp (k=8) & 4.64e-10 / 7.01e-10 / 2.32e-09 & v6\_exp7\_olmoe \\
Qwen2.5 $\rightarrow$ OLMoE (10L MoE) & 0.734 & +11.43 pp (+0.76) & [+7.1 pp, +16.2 pp] & 1.62e-07 / 3.46e-06 / 4.85e-07 & -1.6 pp / +7.7 pp & +10.86 pp (k=8) & 1.62e-09 / 1.23e-08 / 8.09e-09 & v7\_exp7b\_qwen25\_olmoe \\
Llama-3.1 $\rightarrow$ Qwen2.5 (19L Dense) & 0.846 & +23.43 pp (+1.65) & [+18.3 pp, +28.6 pp] & 4.32e-21 / 6.32e-15 / 2.16e-20 & -9.5 pp / +6.4 pp & +16.29 pp (k=64) & 1.26e-12 / 4.25e-11 / 5.04e-12 & v6\_exp7\_qwen25 \\
Mistral $\rightarrow$ Qwen2.5 (19L Dense) & 0.841 & +23.43 pp (+1.58) & [+18.7 pp, +28.3 pp] & 2.10e-20 / 3.19e-14 / 1.05e-19 & -8.3 pp / -6.5 pp & +15.14 pp (k=64) & 7.34e-11 / 4.25e-09 / 2.20e-10 & v7\_exp7b\_mistral\_qwen25 \\
Llama-3.1 $\rightarrow$ Qwen3-8B (23L Dense) & 0.840 & +14.00 pp (+1.34) & [+9.7 pp, +18.4 pp] & 5.38e-11 / 2.96e-08 / 2.69e-10 & -3.5 pp / +0.8 pp & +4.86 pp (k=64) & 0.0115 / 0.0005 / 0.0460 & v6\_exp7\_qwen3 \\
Llama-3.1 $\rightarrow$ Qwen3-30B (35L MoE) & 0.992 & +18.29 pp (+1.29) & [+13.7 pp, +23.0 pp] & 6.31e-15 / 1.56e-11 / 3.79e-14 & -5.5 pp / -6.0 pp & +13.43 pp (k=8) & 5.52e-12 / 2.94e-09 / 2.76e-11 & v6\_exp7\_qwen3\_30b \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

---

## Table 2 — `EXP-9A` Complete `MC-1..MC-10` Closure & Fiber-Width Phase Transition Matrix (`4` Pairs, `n = 350` each)

### Table 2A — EXP-9A Per-Arm Clean -[B+C+D] Accuracy (ΔLogP_0) & Write-Energy Audit Across Fiber Widths D ∈ {18944, 12288, 1024, 768}

| Arm / Audit Metric | P1: Mistral→Q2.5 (19L D, D=18944, k=64) | P4: Llama→Q3-8B (23L D, D=12288, k=64) | P2: Q2.5→OLMoE (10L MoE, D=1024, k=8) | P3: Llama→Q3-30B (35L MoE, D=768, k=8) |
|---|---|---|---|---|
| G00 (Unclamped Donor Swap) | 27.14% (+6.18) | 30.29% (+6.05) | 28.86% (+6.17) | 30.29% (+6.33) |
| G01 (+W_up) | 20.29% (+5.38) | 22.00% (+5.07) | 31.14% (+6.33) | 29.43% (+6.10) |
| G01_norm_matched (Law IV fp32) | 18.57% (+5.21) | 21.14% (+4.88) | 31.14% (+6.29) | 27.14% (+5.95) |
| G10 (+W_gate) | 42.57% (+6.93) | 38.86% (+6.44) | 42.57% (+7.09) | 46.29% (+7.35) |
| G10_sign_only (Full-D sgn·\|g_live\|) | 34.29% (+6.46) | 32.86% (+6.22) | 34.29% (+6.57) | 42.57% (+7.06) |
| G10_full_flat_rms (0-Amp sgn·rms) | 13.43% (+4.74) | 22.57% (+4.95) | 28.00% (+6.06) | 40.29% (+6.85) |
| G10_topk_sign_only (Top-k Sign) | 28.29% (+6.21) | 30.86% (+6.05) | 28.86% (+6.18) | 31.71% (+6.36) |
| G10_topk_mag_only (Top-k Mag) | 28.86% (+6.32) | 34.00% (+6.14) | 32.00% (+6.35) | 33.14% (+6.52) |
| S_nat_k (Full Post-Layers) | 43.43% (+6.96) | 36.00% (+6.40) | 42.57% (+7.04) | 45.43% (+7.34) |
| S_rand_write_matched_k (Rand Native) | 22.29% (+5.79) | 27.71% (+5.80) | 26.57% (+5.99) | 25.43% (+5.93) |
| S_nat_band_k (5L Blind Fwd) | 40.86% (+6.89) | 32.29% (+6.18) | 42.29% (+6.98) | 36.00% (+6.72) |
| S_q2pi_band_fwd_write_k (5L Fwd Q2Π) | 29.14% (+6.13) | 28.57% (+5.94) | 31.14% (+6.44) | 30.86% (+6.36) |
| S_jlens_band_k (5L Oracle J-Lens) | 68.00% (+8.69) | 69.43% (+8.39) | 69.43% (+8.82) | 64.86% (+8.30) |
| S_q2pi_band_jlens_write_k (5L J-Lens Q2Π) | 64.29% (+8.83) | 70.29% (+8.57) | 71.43% (+9.02) | 63.14% (+8.47) |
| C11_self_swap (Single-Pos Ceiling) | 51.14% (+7.07) | 48.29% (+6.76) | 52.00% (+7.40) | 53.43% (+7.44) |
| C11_self_swap_dual (MC-1 Dual Ceiling) | 51.71% (+7.22) | 56.86% (+7.09) | 53.14% (+7.50) | 55.43% (+7.51) |
| G10_dual (+W_gate Dual) | 66.29% (+8.33) | 59.43% (+7.65) | 58.29% (+7.99) | 65.43% (+8.44) |
| G10_ans_only (+W_gate t_ans +Key) | 58.29% (+8.22) | 54.00% (+7.52) | 47.14% (+7.54) | 57.71% (+8.21) |
| G10_ans_only_no_key (MC-3 No-Key) | 29.71% (+7.45) | 10.00% (+5.83) | 7.14% (+4.13) | 16.57% (+6.64) |
| C10_router_ans_only (MC-2 MoE) | — (Dense) | — (Dense) | 31.43% (+6.25) | 32.86% (+6.54) |
| C10_router_dual (MC-2 MoE) | — (Dense) | — (Dense) | 30.00% (+6.28) | 35.71% (+6.64) |
| Offline R_mse(flat) / R_mse(sign) | -2.34 / 0.232 | -1.68 / 0.235 | -0.61 / 0.247 | -0.57 / 0.265 |
| write_energy_audit max fp32 rel err (<1e-5) | 1.08e-06 (PASS) | 5.53e-07 (PASS) | 2.29e-07 (PASS) | 2.63e-07 (PASS) |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:exp9a_arms</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{EXP-9A complete MC-1..MC-10 arm accuracy (Clean -[B+C+D] \% with mean $\Delta$LogP\_0 in parentheses), offline odd-even flat-RMS scores, and fp32 write-energy audit across all four pairs ordered by decreasing fiber width D.}
\label{tab:exp9a_arms}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
\textbf{Arm / Audit Metric} & \textbf{P1: Mistral$\rightarrow$Q2.5 (19L D, D=18944, k=64)} & \textbf{P4: Llama$\rightarrow$Q3-8B (23L D, D=12288, k=64)} & \textbf{P2: Q2.5$\rightarrow$OLMoE (10L MoE, D=1024, k=8)} & \textbf{P3: Llama$\rightarrow$Q3-30B (35L MoE, D=768, k=8)} \\
\midrule
G00 (Unclamped Donor Swap) & 27.14\% (+6.18) & 30.29\% (+6.05) & 28.86\% (+6.17) & 30.29\% (+6.33) \\
G01 (+W\_up) & 20.29\% (+5.38) & 22.00\% (+5.07) & 31.14\% (+6.33) & 29.43\% (+6.10) \\
G01\_norm\_matched (Law IV fp32) & 18.57\% (+5.21) & 21.14\% (+4.88) & 31.14\% (+6.29) & 27.14\% (+5.95) \\
G10 (+W\_gate) & 42.57\% (+6.93) & 38.86\% (+6.44) & 42.57\% (+7.09) & 46.29\% (+7.35) \\
G10\_sign\_only (Full-D sgn$\cdot$|g\_live|) & 34.29\% (+6.46) & 32.86\% (+6.22) & 34.29\% (+6.57) & 42.57\% (+7.06) \\
G10\_full\_flat\_rms (0-Amp sgn$\cdot$rms) & 13.43\% (+4.74) & 22.57\% (+4.95) & 28.00\% (+6.06) & 40.29\% (+6.85) \\
G10\_topk\_sign\_only (Top-k Sign) & 28.29\% (+6.21) & 30.86\% (+6.05) & 28.86\% (+6.18) & 31.71\% (+6.36) \\
G10\_topk\_mag\_only (Top-k Mag) & 28.86\% (+6.32) & 34.00\% (+6.14) & 32.00\% (+6.35) & 33.14\% (+6.52) \\
S\_nat\_k (Full Post-Layers) & 43.43\% (+6.96) & 36.00\% (+6.40) & 42.57\% (+7.04) & 45.43\% (+7.34) \\
S\_rand\_write\_matched\_k (Rand Native) & 22.29\% (+5.79) & 27.71\% (+5.80) & 26.57\% (+5.99) & 25.43\% (+5.93) \\
S\_nat\_band\_k (5L Blind Fwd) & 40.86\% (+6.89) & 32.29\% (+6.18) & 42.29\% (+6.98) & 36.00\% (+6.72) \\
S\_q2pi\_band\_fwd\_write\_k (5L Fwd Q2$\Pi$) & 29.14\% (+6.13) & 28.57\% (+5.94) & 31.14\% (+6.44) & 30.86\% (+6.36) \\
S\_jlens\_band\_k (5L Oracle J-Lens) & 68.00\% (+8.69) & 69.43\% (+8.39) & 69.43\% (+8.82) & 64.86\% (+8.30) \\
S\_q2pi\_band\_jlens\_write\_k (5L J-Lens Q2$\Pi$) & 64.29\% (+8.83) & 70.29\% (+8.57) & 71.43\% (+9.02) & 63.14\% (+8.47) \\
C11\_self\_swap (Single-Pos Ceiling) & 51.14\% (+7.07) & 48.29\% (+6.76) & 52.00\% (+7.40) & 53.43\% (+7.44) \\
C11\_self\_swap\_dual (MC-1 Dual Ceiling) & 51.71\% (+7.22) & 56.86\% (+7.09) & 53.14\% (+7.50) & 55.43\% (+7.51) \\
G10\_dual (+W\_gate Dual) & 66.29\% (+8.33) & 59.43\% (+7.65) & 58.29\% (+7.99) & 65.43\% (+8.44) \\
G10\_ans\_only (+W\_gate t\_ans +Key) & 58.29\% (+8.22) & 54.00\% (+7.52) & 47.14\% (+7.54) & 57.71\% (+8.21) \\
G10\_ans\_only\_no\_key (MC-3 No-Key) & 29.71\% (+7.45) & 10.00\% (+5.83) & 7.14\% (+4.13) & 16.57\% (+6.64) \\
C10\_router\_ans\_only (MC-2 MoE) & -- (Dense) & -- (Dense) & 31.43\% (+6.25) & 32.86\% (+6.54) \\
C10\_router\_dual (MC-2 MoE) & -- (Dense) & -- (Dense) & 30.00\% (+6.28) & 35.71\% (+6.64) \\
Offline R\_mse(flat) / R\_mse(sign) & -2.34 / 0.232 & -1.68 / 0.235 & -0.61 / 0.247 & -0.57 / 0.265 \\
write\_energy\_audit max fp32 rel err (<1e-5) & 1.08e-06 (PASS) & 5.53e-07 (PASS) & 2.29e-07 (PASS) & 2.63e-07 (PASS) \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

### Table 2B — EXP-9A Paired Statistical Contrasts (Δ pp, Exact McNemar p, Durkalski Clustered p, Holm–Bonferroni q)

| Contrast | P1: Mistral→Q2.5 | P4: Llama→Q3-8B | P2: Q2.5→OLMoE | P3: Llama→Q3-30B |
|---|---|---|---|---|
| MC-10a: G10_full_flat_rms − G00 | -13.71 pp (McN 3.50e-11, D 8.82e-08, q=2.10e-10) | -7.71 pp (McN 0.0007, D 0.0022, q=0.0036) | -0.86 pp (McN 0.7359, D 0.3648, q=0.7359) | +10.00 pp (McN 5.13e-06, D 3.51e-05, q=2.56e-05) |
| MC-10b: G10_sign_only − G10_topk_sign_only | +6.00 pp (McN 0.0011, D 0.0031, q=0.0021) | +2.00 pp (McN 0.2810, D 0.1955, q=0.5621) | +5.43 pp (McN 0.0002, D 9.04e-05, q=0.0008) | +10.86 pp (McN 6.97e-08, D 2.72e-07, q=4.18e-07) |
| MC-10b: G10_full_flat_rms − G10_topk_mag_only | -15.43 pp (McN 2.73e-12, D 8.41e-09, q=1.91e-11) | -11.43 pp (McN 1.11e-06, D 8.12e-06, q=8.88e-06) | -4.00 pp (McN 0.0385, D 0.2750, q=0.1539) | +7.14 pp (McN 0.0006, D 0.0037, q=0.0025) |
| Law IV: G01_norm_matched − G00 | -8.57 pp (McN 0.0001, D 0.0027, q=0.0004) | -9.14 pp (McN 0.0003, D 0.0111, q=0.0019) | +2.29 pp (McN 0.2559, D 0.0023, q=0.5118) | -3.14 pp (McN 0.1770, D 0.3054, q=0.3540) |
| Law IV Inv.: G01_norm_matched − G01 | -1.71 pp (McN 0.1796, D 0.1017) | -0.86 pp (McN 0.5078, D 0.7307) | +0.00 pp (McN 1.0000, D 0.5447) | -2.29 pp (McN 0.0386, D 0.0306) |
| Law III: G10 − G01_norm_matched | +24.00 pp (McN 2.50e-20, D 6.87e-15, q=2.25e-19) | +17.71 pp (McN 2.14e-14, D 1.70e-10, q=1.93e-13) | +11.43 pp (McN 4.57e-07, D 1.31e-05, q=3.20e-06) | +19.14 pp (McN 1.00e-15, D 1.14e-11, q=8.00e-15) |
| MC-10c: S_nat_k − S_rand_write_matched_k | +21.14 pp (McN 1.38e-16, D 2.43e-13, q=1.11e-15) | +8.29 pp (McN 3.85e-05, D 5.81e-05, q=0.0003) | +16.00 pp (McN 7.36e-14, D 9.22e-13, q=8.84e-13) | +20.00 pp (McN 9.96e-18, D 3.12e-13, q=8.97e-17) |
| MC-10c (5L Fwd): S_nat_band − S_q2pi_fwd | +11.71 pp (McN 9.62e-08, D 5.04e-08, q=3.85e-07) | +3.71 pp (McN 0.0351, D 0.0132, q=0.1101) | +11.14 pp (McN 2.78e-09, D 6.58e-09, q=2.50e-08) | +5.14 pp (McN 0.0021, D 0.0029, q=0.0063) |
| MC-10c (5L J-Lens): S_jlens − S_q2pi_jlens | +3.71 pp (McN 0.0470, D 0.0129, q=0.0470) | -0.86 pp (McN 0.6476, D 0.8933, q=0.6476) | -2.00 pp (McN 0.1435, D 0.3668, q=0.4304) | +1.71 pp (McN 0.2863, D 0.5670, q=0.3540) |
| MC-1: C11_self_swap_dual − C11_self_swap | +0.57 pp (McN 0.8450, D 0.9202) | +8.57 pp (McN 2.27e-07, D 8.32e-06) | +1.14 pp (McN 0.4240, D 0.3456) | +2.00 pp (McN 0.2100, D 0.1836) |
| MC-3 Synergy: G10_ans_only − no_key | +28.57 pp (McN 1.98e-25, D 4.23e-18, q=1.98e-24) | +44.00 pp (McN 6.88e-44, D 8.17e-30, q=8.25e-43) | +40.00 pp (McN 1.11e-37, D 1.87e-26, q=1.55e-36) | +41.14 pp (McN 6.12e-38, D 3.00e-26, q=7.96e-37) |
| MC-9 Dual: G10_dual − G01_dual | +52.86 pp (McN 5.69e-48, D 2.71e-28, q=6.83e-47) | +46.57 pp (McN 2.10e-43, D 1.41e-28, q=2.31e-42) | +17.71 pp (McN 1.02e-12, D 5.50e-09, q=1.12e-11) | +44.00 pp (McN 9.70e-42, D 1.29e-26, q=1.36e-40) |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:exp9a_contrasts</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{EXP-9A paired Clean -[B+C+D] contrasts with exact McNemar p, Durkalski answer-clustered p, and within-pair Holm--Bonferroni adjusted q.}
\label{tab:exp9a_contrasts}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
\textbf{Contrast} & \textbf{P1: Mistral$\rightarrow$Q2.5} & \textbf{P4: Llama$\rightarrow$Q3-8B} & \textbf{P2: Q2.5$\rightarrow$OLMoE} & \textbf{P3: Llama$\rightarrow$Q3-30B} \\
\midrule
MC-10a: G10\_full\_flat\_rms $-$ G00 & -13.71 pp (McN 3.50e-11, D 8.82e-08, q=2.10e-10) & -7.71 pp (McN 0.0007, D 0.0022, q=0.0036) & -0.86 pp (McN 0.7359, D 0.3648, q=0.7359) & +10.00 pp (McN 5.13e-06, D 3.51e-05, q=2.56e-05) \\
MC-10b: G10\_sign\_only $-$ G10\_topk\_sign\_only & +6.00 pp (McN 0.0011, D 0.0031, q=0.0021) & +2.00 pp (McN 0.2810, D 0.1955, q=0.5621) & +5.43 pp (McN 0.0002, D 9.04e-05, q=0.0008) & +10.86 pp (McN 6.97e-08, D 2.72e-07, q=4.18e-07) \\
MC-10b: G10\_full\_flat\_rms $-$ G10\_topk\_mag\_only & -15.43 pp (McN 2.73e-12, D 8.41e-09, q=1.91e-11) & -11.43 pp (McN 1.11e-06, D 8.12e-06, q=8.88e-06) & -4.00 pp (McN 0.0385, D 0.2750, q=0.1539) & +7.14 pp (McN 0.0006, D 0.0037, q=0.0025) \\
Law IV: G01\_norm\_matched $-$ G00 & -8.57 pp (McN 0.0001, D 0.0027, q=0.0004) & -9.14 pp (McN 0.0003, D 0.0111, q=0.0019) & +2.29 pp (McN 0.2559, D 0.0023, q=0.5118) & -3.14 pp (McN 0.1770, D 0.3054, q=0.3540) \\
Law IV Inv.: G01\_norm\_matched $-$ G01 & -1.71 pp (McN 0.1796, D 0.1017) & -0.86 pp (McN 0.5078, D 0.7307) & +0.00 pp (McN 1.0000, D 0.5447) & -2.29 pp (McN 0.0386, D 0.0306) \\
Law III: G10 $-$ G01\_norm\_matched & +24.00 pp (McN 2.50e-20, D 6.87e-15, q=2.25e-19) & +17.71 pp (McN 2.14e-14, D 1.70e-10, q=1.93e-13) & +11.43 pp (McN 4.57e-07, D 1.31e-05, q=3.20e-06) & +19.14 pp (McN 1.00e-15, D 1.14e-11, q=8.00e-15) \\
MC-10c: S\_nat\_k $-$ S\_rand\_write\_matched\_k & +21.14 pp (McN 1.38e-16, D 2.43e-13, q=1.11e-15) & +8.29 pp (McN 3.85e-05, D 5.81e-05, q=0.0003) & +16.00 pp (McN 7.36e-14, D 9.22e-13, q=8.84e-13) & +20.00 pp (McN 9.96e-18, D 3.12e-13, q=8.97e-17) \\
MC-10c (5L Fwd): S\_nat\_band $-$ S\_q2pi\_fwd & +11.71 pp (McN 9.62e-08, D 5.04e-08, q=3.85e-07) & +3.71 pp (McN 0.0351, D 0.0132, q=0.1101) & +11.14 pp (McN 2.78e-09, D 6.58e-09, q=2.50e-08) & +5.14 pp (McN 0.0021, D 0.0029, q=0.0063) \\
MC-10c (5L J-Lens): S\_jlens $-$ S\_q2pi\_jlens & +3.71 pp (McN 0.0470, D 0.0129, q=0.0470) & -0.86 pp (McN 0.6476, D 0.8933, q=0.6476) & -2.00 pp (McN 0.1435, D 0.3668, q=0.4304) & +1.71 pp (McN 0.2863, D 0.5670, q=0.3540) \\
MC-1: C11\_self\_swap\_dual $-$ C11\_self\_swap & +0.57 pp (McN 0.8450, D 0.9202) & +8.57 pp (McN 2.27e-07, D 8.32e-06) & +1.14 pp (McN 0.4240, D 0.3456) & +2.00 pp (McN 0.2100, D 0.1836) \\
MC-3 Synergy: G10\_ans\_only $-$ no\_key & +28.57 pp (McN 1.98e-25, D 4.23e-18, q=1.98e-24) & +44.00 pp (McN 6.88e-44, D 8.17e-30, q=8.25e-43) & +40.00 pp (McN 1.11e-37, D 1.87e-26, q=1.55e-36) & +41.14 pp (McN 6.12e-38, D 3.00e-26, q=7.96e-37) \\
MC-9 Dual: G10\_dual $-$ G01\_dual & +52.86 pp (McN 5.69e-48, D 2.71e-28, q=6.83e-47) & +46.57 pp (McN 2.10e-43, D 1.41e-28, q=2.31e-42) & +17.71 pp (McN 1.02e-12, D 5.50e-09, q=1.12e-11) & +44.00 pp (McN 9.70e-42, D 1.29e-26, q=1.36e-40) \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

---

## Table 3 — `EXP-9B` Multi-Donor + MoE Bidirectional Holonomy Time-Arrow (`8/8`), OOF Shrinkage Double-Reversal (`12/12`) & `H_KG7` Pareto Matrix (`4` Pairs)

### Table 3A — 8/8 Bidirectional 4-Edge Plaquette Holonomy Time-Arrow (4 Pairs × Donor/Recipient Sides)

| Pair (Side) | Diag | Unw Fwd | h_mid E-wt (vs Unw) | h_mid Top-64 Fwd vs Bwd (B−F) | d_mlp Top-64 Fwd vs Bwd (F/B) | h_mid 0-Var Null Fwd vs Bwd (F/B) |
|---|---|---|---|---|---|---|
| P1: Llama-3.1 → Qwen2.5 (Donor) | 1.0000 | 0.2826 | 0.5793 (2.05×) | 0.7279 vs 0.8574 (+0.1295) | 0.3762 vs 0.1130 (3.33×) | d=2174: 0.1613 vs 0.0033 (48.7×) |
| P1: Llama-3.1 → Qwen2.5 (Recip) | 1.0000 | 0.2826 | 0.6362 (2.25×) | 0.7765 vs 0.8880 (+0.1115) | 0.4617 vs 0.1179 (3.92×) | d=1663: 0.1401 vs 0.0016 (87.5×) |
| P2: Mistral → Qwen2.5 (Donor) | 1.0000 | 0.2880 | 0.6243 (2.17×) | 0.7641 vs 0.8600 (+0.0960) | 0.4422 vs 0.1354 (3.27×) | d=2174: 0.1359 vs 0.0036 (37.5×) |
| P2: Mistral → Qwen2.5 (Recip) | 1.0000 | 0.2880 | 0.6460 (2.24×) | 0.7769 vs 0.8867 (+0.1097) | 0.4766 vs 0.1263 (3.77×) | d=1663: 0.1382 vs 0.0019 (70.9×) |
| P4: Llama-3.1 → Qwen3-8B (Donor) | 1.0000 | 0.2584 | 0.6110 (2.36×) | 0.7277 vs 0.8726 (+0.1449) | 0.3074 vs 0.1077 (2.86×) | d=2174: 0.1264 vs 0.0036 (35.3×) |
| P4: Llama-3.1 → Qwen3-8B (Recip) | 1.0000 | 0.2584 | 0.6648 (2.57×) | 0.8083 vs 0.9134 (+0.1051) | 0.3901 vs 0.1103 (3.54×) | d=2173: 0.1114 vs 0.0021 (53.7×) |
| P3: Qwen2.5 → OLMoE (Donor) | 1.0000 | 0.3316 | 0.6577 (1.98×) | 0.7955 vs 0.8441 (+0.0486) | 0.4043 vs 0.1090 (3.71×) | d=1663: 0.1639 vs 0.0007 (235.3×) |
| P3: Qwen2.5 → OLMoE (Recip) | 1.0000 | 0.3316 | 0.5583 (1.68×) | 0.7270 vs 0.8219 (+0.0948) | 0.3877 vs 0.1671 (2.32×) | d=127: 0.1811 vs 0.0061 (29.9×) |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:exp9b_holonomy</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{Bidirectional 4-edge inter-model plaquette holonomy time-arrow across all 8/8 (pair, side) cells spanning 3 donor families and Dense + MoE recipients.}
\label{tab:exp9b_holonomy}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
\textbf{Pair (Side)} & \textbf{Diag} & \textbf{Unw Fwd} & \textbf{h\_mid E-wt (vs Unw)} & \textbf{h\_mid Top-64 Fwd vs Bwd (B$-$F)} & \textbf{d\_mlp Top-64 Fwd vs Bwd (F/B)} & \textbf{h\_mid 0-Var Null Fwd vs Bwd (F/B)} \\
\midrule
P1: Llama-3.1 $\rightarrow$ Qwen2.5 (Donor) & 1.0000 & 0.2826 & 0.5793 (2.05$\times$) & 0.7279 vs 0.8574 (+0.1295) & 0.3762 vs 0.1130 (3.33$\times$) & d=2174: 0.1613 vs 0.0033 (48.7$\times$) \\
P1: Llama-3.1 $\rightarrow$ Qwen2.5 (Recip) & 1.0000 & 0.2826 & 0.6362 (2.25$\times$) & 0.7765 vs 0.8880 (+0.1115) & 0.4617 vs 0.1179 (3.92$\times$) & d=1663: 0.1401 vs 0.0016 (87.5$\times$) \\
P2: Mistral $\rightarrow$ Qwen2.5 (Donor) & 1.0000 & 0.2880 & 0.6243 (2.17$\times$) & 0.7641 vs 0.8600 (+0.0960) & 0.4422 vs 0.1354 (3.27$\times$) & d=2174: 0.1359 vs 0.0036 (37.5$\times$) \\
P2: Mistral $\rightarrow$ Qwen2.5 (Recip) & 1.0000 & 0.2880 & 0.6460 (2.24$\times$) & 0.7769 vs 0.8867 (+0.1097) & 0.4766 vs 0.1263 (3.77$\times$) & d=1663: 0.1382 vs 0.0019 (70.9$\times$) \\
P4: Llama-3.1 $\rightarrow$ Qwen3-8B (Donor) & 1.0000 & 0.2584 & 0.6110 (2.36$\times$) & 0.7277 vs 0.8726 (+0.1449) & 0.3074 vs 0.1077 (2.86$\times$) & d=2174: 0.1264 vs 0.0036 (35.3$\times$) \\
P4: Llama-3.1 $\rightarrow$ Qwen3-8B (Recip) & 1.0000 & 0.2584 & 0.6648 (2.57$\times$) & 0.8083 vs 0.9134 (+0.1051) & 0.3901 vs 0.1103 (3.54$\times$) & d=2173: 0.1114 vs 0.0021 (53.7$\times$) \\
P3: Qwen2.5 $\rightarrow$ OLMoE (Donor) & 1.0000 & 0.3316 & 0.6577 (1.98$\times$) & 0.7955 vs 0.8441 (+0.0486) & 0.4043 vs 0.1090 (3.71$\times$) & d=1663: 0.1639 vs 0.0007 (235.3$\times$) \\
P3: Qwen2.5 $\rightarrow$ OLMoE (Recip) & 1.0000 & 0.3316 & 0.5583 (1.68$\times$) & 0.7270 vs 0.8219 (+0.0948) & 0.3877 vs 0.1671 (2.32$\times$) & d=127: 0.1811 vs 0.0061 (29.9$\times$) \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

### Table 3B — 12/12 OOF MMSE Shrinkage Double-Reversal Between Overwrite (blend α=1) and Pure-Additive (add α=1)

| Pair | Family | s_sh / s_push | Pred 1/r^2 | blend(α=1) KL: push → shrink (Δ, perm p) | add(α=1) KL: push → shrink (Drop, perm p) | add(shrink) Ret (H_KG7) |
|---|---|---|---|---|---|---|
| P1: Llama-3.1 → Qwen2.5 | A0 | 0.2639 | 14.36× | 1.907 → 2.062 (+0.155, p=0.0052) | 1.380 → 0.0833 (16.57×, p=1.00e-04) | 88.0% (PASS) |
| P1: Llama-3.1 → Qwen2.5 | A1 | 0.2426 | 16.98× | 1.849 → 1.974 (+0.125, p=0.0177) | 1.145 → 0.0498 (23.01×, p=1.00e-04) | 86.0% (PASS) |
| P1: Llama-3.1 → Qwen2.5 | A3 | 0.2383 | 17.61× | 0.914 → 1.727 (+0.813, p=1.00e-04) | 0.588 → 0.0394 (14.92×, p=1.00e-04) | 89.0% (PASS) |
| P2: Mistral → Qwen2.5 | A0 | 0.2964 | 11.38× | 1.990 → 2.041 (+0.051, p=0.2609) | 1.154 → 0.0446 (25.86×, p=1.00e-04) | 94.0% (PASS) |
| P2: Mistral → Qwen2.5 | A1 | 0.2742 | 13.30× | 1.837 → 1.964 (+0.127, p=0.0175) | 0.867 → 0.0323 (26.89×, p=1.00e-04) | 93.0% (PASS) |
| P2: Mistral → Qwen2.5 | A3 | 0.2409 | 17.23× | 0.867 → 1.627 (+0.760, p=1.00e-04) | 0.527 → 0.0322 (16.39×, p=1.00e-04) | 89.0% (PASS) |
| P4: Llama-3.1 → Qwen3-8B | A0 | 0.2656 | 14.18× | 2.064 → 2.239 (+0.174, p=0.0158) | 1.585 → 0.1367 (11.60×, p=1.00e-04) | 82.7% (FAIL) |
| P4: Llama-3.1 → Qwen3-8B | A1 | 0.2451 | 16.65× | 1.770 → 2.111 (+0.340, p=1.00e-04) | 1.444 → 0.0924 (15.64×, p=1.00e-04) | 83.7% (FAIL) |
| P4: Llama-3.1 → Qwen3-8B | A3 | 0.2320 | 18.57× | 1.037 → 1.770 (+0.733, p=1.00e-04) | 0.676 → 0.0686 (9.85×, p=1.00e-04) | 91.8% (PASS) |
| P3: Qwen2.5 → OLMoE | A0 | 0.3568 | 7.85× | 2.286 → 2.348 (+0.061, p=0.0253) | 0.283 → 0.0340 (8.31×, p=1.00e-04) | 97.0% (PASS) |
| P3: Qwen2.5 → OLMoE | A1 | 0.2014 | 24.66× | 2.210 → 2.332 (+0.123, p=0.0060) | 0.511 → 0.0177 (28.85×, p=1.00e-04) | 96.0% (PASS) |
| P3: Qwen2.5 → OLMoE | A3 | 0.1991 | 25.23× | 1.994 → 2.237 (+0.242, p=1.00e-04) | 0.758 → 0.0156 (48.44×, p=1.00e-04) | 96.0% (PASS) |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:exp9b_double_reversal</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{OOF MMSE shrinkage double-reversal across all 12/12 (pair $\times$ family) cells: identical scalar shrinkage worsens KL\_known under blend (12/12) while slashing KL\_known 8.3$\times$--48.4$\times$ under pure-additive grafting closely tracking 1/(s\_sh/s\_push)\textasciicircum{}2.}
\label{tab:exp9b_double_reversal}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
\textbf{Pair} & \textbf{Family} & \textbf{s\_sh / s\_push} & \textbf{Pred 1/r\textasciicircum{}2} & \textbf{blend($\alpha$=1) KL: push $\rightarrow$ shrink ($\Delta$, perm p)} & \textbf{add($\alpha$=1) KL: push $\rightarrow$ shrink (Drop, perm p)} & \textbf{add(shrink) Ret (H\_KG7)} \\
\midrule
P1: Llama-3.1 $\rightarrow$ Qwen2.5 & A0 & 0.2639 & 14.36$\times$ & 1.907 $\rightarrow$ 2.062 (+0.155, p=0.0052) & 1.380 $\rightarrow$ 0.0833 (16.57$\times$, p=1.00e-04) & 88.0\% (PASS) \\
P1: Llama-3.1 $\rightarrow$ Qwen2.5 & A1 & 0.2426 & 16.98$\times$ & 1.849 $\rightarrow$ 1.974 (+0.125, p=0.0177) & 1.145 $\rightarrow$ 0.0498 (23.01$\times$, p=1.00e-04) & 86.0\% (PASS) \\
P1: Llama-3.1 $\rightarrow$ Qwen2.5 & A3 & 0.2383 & 17.61$\times$ & 0.914 $\rightarrow$ 1.727 (+0.813, p=1.00e-04) & 0.588 $\rightarrow$ 0.0394 (14.92$\times$, p=1.00e-04) & 89.0\% (PASS) \\
P2: Mistral $\rightarrow$ Qwen2.5 & A0 & 0.2964 & 11.38$\times$ & 1.990 $\rightarrow$ 2.041 (+0.051, p=0.2609) & 1.154 $\rightarrow$ 0.0446 (25.86$\times$, p=1.00e-04) & 94.0\% (PASS) \\
P2: Mistral $\rightarrow$ Qwen2.5 & A1 & 0.2742 & 13.30$\times$ & 1.837 $\rightarrow$ 1.964 (+0.127, p=0.0175) & 0.867 $\rightarrow$ 0.0323 (26.89$\times$, p=1.00e-04) & 93.0\% (PASS) \\
P2: Mistral $\rightarrow$ Qwen2.5 & A3 & 0.2409 & 17.23$\times$ & 0.867 $\rightarrow$ 1.627 (+0.760, p=1.00e-04) & 0.527 $\rightarrow$ 0.0322 (16.39$\times$, p=1.00e-04) & 89.0\% (PASS) \\
P4: Llama-3.1 $\rightarrow$ Qwen3-8B & A0 & 0.2656 & 14.18$\times$ & 2.064 $\rightarrow$ 2.239 (+0.174, p=0.0158) & 1.585 $\rightarrow$ 0.1367 (11.60$\times$, p=1.00e-04) & 82.7\% (FAIL) \\
P4: Llama-3.1 $\rightarrow$ Qwen3-8B & A1 & 0.2451 & 16.65$\times$ & 1.770 $\rightarrow$ 2.111 (+0.340, p=1.00e-04) & 1.444 $\rightarrow$ 0.0924 (15.64$\times$, p=1.00e-04) & 83.7\% (FAIL) \\
P4: Llama-3.1 $\rightarrow$ Qwen3-8B & A3 & 0.2320 & 18.57$\times$ & 1.037 $\rightarrow$ 1.770 (+0.733, p=1.00e-04) & 0.676 $\rightarrow$ 0.0686 (9.85$\times$, p=1.00e-04) & 91.8\% (PASS) \\
P3: Qwen2.5 $\rightarrow$ OLMoE & A0 & 0.3568 & 7.85$\times$ & 2.286 $\rightarrow$ 2.348 (+0.061, p=0.0253) & 0.283 $\rightarrow$ 0.0340 (8.31$\times$, p=1.00e-04) & 97.0\% (PASS) \\
P3: Qwen2.5 $\rightarrow$ OLMoE & A1 & 0.2014 & 24.66$\times$ & 2.210 $\rightarrow$ 2.332 (+0.123, p=0.0060) & 0.511 $\rightarrow$ 0.0177 (28.85$\times$, p=1.00e-04) & 96.0\% (PASS) \\
P3: Qwen2.5 $\rightarrow$ OLMoE & A3 & 0.1991 & 25.23$\times$ & 1.994 $\rightarrow$ 2.237 (+0.242, p=1.00e-04) & 0.758 $\rightarrow$ 0.0156 (48.44$\times$, p=1.00e-04) & 96.0\% (PASS) \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

### Table 3C — H_KG7 Soft-Additive & Entropy-Gated Pareto Matrix (Viability: KL ≤ 0.25, Ret ≥ 85%; n_absent=150 Dense / 26 OLMoE)

| Arm | P1: Llama-3.1 → Qwen2.5 | P2: Mistral → Qwen2.5 | P4: Llama-3.1 → Qwen3-8B | P3: Qwen2.5 → OLMoE |
|---|---|---|---|---|
| A0 blend (α=1.0, push) | KL=1.907, Ret=28% [✗]; T0=0.7% (-0.87), T1=1.3% (-0.75) | KL=1.990, Ret=32% [✗]; T0=1.3% (-0.85), T1=2.0% (-0.82) | KL=2.064, Ret=21% [✗]; T0=1.3% (-1.25), T1=0.7% (-1.34) | KL=2.286, Ret=35% [✗]; T0=3.8% (-0.46), T1=19.2% (-0.54) |
| A0 add (α=0.25, push) | KL=0.072, Ret=87% [✓]; T0=1.3% (-0.09), T1=2.0% (-0.08) | KL=0.033, Ret=95% [✓]; T0=2.7% (-0.06), T1=2.0% (-0.06) | KL=0.131, Ret=83% [✗]; T0=0.0% (-0.18), T1=4.7% (-0.18) | KL=0.021, Ret=95% [✓]; T0=0.0% (-0.01), T1=11.5% (-0.03) |
| A0 add (α=1.0, shrink) | KL=0.083, Ret=88% [✓]; T0=2.0% (-0.10), T1=2.0% (-0.10) | KL=0.045, Ret=94% [✓]; T0=2.0% (-0.09), T1=1.3% (-0.09) | KL=0.137, Ret=83% [✗]; T0=0.0% (-0.20), T1=4.7% (-0.20) | KL=0.034, Ret=97% [✓]; T0=0.0% (-0.06), T1=11.5% (-0.06) |
| A1 1-bit add (α=0.25) | KL=0.062, Ret=86% [✓]; T0=4.0% (-0.04), T1=2.0% (-0.04) | KL=0.029, Ret=93% [✓]; T0=0.7% (-0.06), T1=2.0% (-0.07) | KL=0.126, Ret=85% [✗]; T0=0.7% (-0.10), T1=5.3% (-0.08) | KL=0.029, Ret=96% [✓]; T0=7.7% (-0.02), T1=11.5% (-0.03) |
| A1 1-bit add (shrink) | KL=0.050, Ret=86% [✓]; T0=2.7% (-0.05), T1=2.0% (-0.06) | KL=0.032, Ret=93% [✓]; T0=0.0% (-0.08), T1=2.7% (-0.07) | KL=0.092, Ret=84% [✗]; T0=0.7% (-0.09), T1=6.0% (-0.08) | KL=0.018, Ret=96% [✓]; T0=3.8% (-0.03), T1=11.5% (-0.02) |
| A3 oracle blend (α=1.0) | KL=0.914, Ret=44% [✗]; T0=6.0% (-0.20), T1=2.0% (-0.10) | KL=0.867, Ret=56% [✗]; T0=4.0% (+0.06), T1=4.7% (+0.13) | KL=1.037, Ret=40% [✗]; T0=4.7% (-0.27), T1=8.7% (-0.22) | KL=1.994, Ret=41% [✗]; T0=0.0% (-0.40), T1=15.4% (-0.58) |
| A3 oracle add (α=0.25) | KL=0.044, Ret=87% [✓]; T0=4.0% (+0.10), T1=4.7% (+0.13) | KL=0.040, Ret=89% [✓]; T0=2.7% (+0.10), T1=4.0% (+0.12) | KL=0.085, Ret=92% [✓]; T0=3.3% (+0.06), T1=7.3% (+0.08) | KL=0.020, Ret=96% [✓]; T0=0.0% (+0.03), T1=7.7% (-0.02) |
| A3 oracle add (α=0.50) | KL=0.163, Ret=80% [✗]; T0=4.0% (+0.09), T1=3.3% (+0.15) | KL=0.146, Ret=85% [✓]; T0=4.0% (+0.11), T1=6.0% (+0.11) | KL=0.248, Ret=72% [✗]; T0=7.3% (+0.01), T1=7.3% (+0.05) | KL=0.075, Ret=94% [✓]; T0=11.5% (-0.01), T1=11.5% (-0.08) |
| A3 oracle add (shrink) | KL=0.039, Ret=89% [✓]; T0=2.7% (+0.08), T1=4.7% (+0.12) | KL=0.032, Ret=89% [✓]; T0=0.7% (+0.09), T1=3.3% (+0.10) | KL=0.069, Ret=92% [✓]; T0=2.7% (+0.04), T1=7.3% (+0.05) | KL=0.016, Ret=96% [✓]; T0=0.0% (-0.00), T1=7.7% (+0.01) |
| A3 gate_sel_ent (α=0.50) | KL=0.036, Ret=92% [✓]; T0=4.0% (+0.10), T1=3.3% (+0.16) | KL=0.039, Ret=93% [✓]; T0=4.0% (+0.10), T1=6.0% (+0.11) | KL=0.034, Ret=95% [✓]; T0=4.0% (+0.07), T1=3.3% (+0.10) | KL=0.009, Ret=96% [✓]; T0=3.8% (-0.17), T1=3.8% (-0.03) |
| A3 gate_sel_ent (α=1.0) | KL=0.147, Ret=85% [✓]; T0=4.0% (-0.14), T1=0.7% (-0.07) | KL=0.145, Ret=87% [✓]; T0=3.3% (+0.05), T1=4.0% (+0.14) | KL=0.079, Ret=92% [✓]; T0=2.0% (-0.06), T1=6.0% (+0.01) | KL=0.087, Ret=94% [✓]; T0=0.0% (-0.49), T1=3.8% (-0.11) |
| POOL_FIT Entropy Gate Selectivity (Absent / Known) | 86.7% / 21.0% (4.13×) | 86.0% / 23.0% (3.74×) | 67.3% / 17.0% (3.96×) | 34.6% / 8.0% (4.33×) |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:exp9b_pareto</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{H\_KG7 viability (KL\_known, Ret\_known) and absent-fact recovery (T0/T1 Clean -[B+C+D] \% and $\Delta$LogP) across all four EXP-9B pairs plus unsupervised POOL\_FIT entropy-gate selectivity.}
\label{tab:exp9b_pareto}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
\textbf{Arm} & \textbf{P1: Llama-3.1 $\rightarrow$ Qwen2.5} & \textbf{P2: Mistral $\rightarrow$ Qwen2.5} & \textbf{P4: Llama-3.1 $\rightarrow$ Qwen3-8B} & \textbf{P3: Qwen2.5 $\rightarrow$ OLMoE} \\
\midrule
A0 blend ($\alpha$=1.0, push) & KL=1.907, Ret=28\% [$\times$]; T0=0.7\% (-0.87), T1=1.3\% (-0.75) & KL=1.990, Ret=32\% [$\times$]; T0=1.3\% (-0.85), T1=2.0\% (-0.82) & KL=2.064, Ret=21\% [$\times$]; T0=1.3\% (-1.25), T1=0.7\% (-1.34) & KL=2.286, Ret=35\% [$\times$]; T0=3.8\% (-0.46), T1=19.2\% (-0.54) \\
A0 add ($\alpha$=0.25, push) & KL=0.072, Ret=87\% [\checkmark]; T0=1.3\% (-0.09), T1=2.0\% (-0.08) & KL=0.033, Ret=95\% [\checkmark]; T0=2.7\% (-0.06), T1=2.0\% (-0.06) & KL=0.131, Ret=83\% [$\times$]; T0=0.0\% (-0.18), T1=4.7\% (-0.18) & KL=0.021, Ret=95\% [\checkmark]; T0=0.0\% (-0.01), T1=11.5\% (-0.03) \\
A0 add ($\alpha$=1.0, shrink) & KL=0.083, Ret=88\% [\checkmark]; T0=2.0\% (-0.10), T1=2.0\% (-0.10) & KL=0.045, Ret=94\% [\checkmark]; T0=2.0\% (-0.09), T1=1.3\% (-0.09) & KL=0.137, Ret=83\% [$\times$]; T0=0.0\% (-0.20), T1=4.7\% (-0.20) & KL=0.034, Ret=97\% [\checkmark]; T0=0.0\% (-0.06), T1=11.5\% (-0.06) \\
A1 1-bit add ($\alpha$=0.25) & KL=0.062, Ret=86\% [\checkmark]; T0=4.0\% (-0.04), T1=2.0\% (-0.04) & KL=0.029, Ret=93\% [\checkmark]; T0=0.7\% (-0.06), T1=2.0\% (-0.07) & KL=0.126, Ret=85\% [$\times$]; T0=0.7\% (-0.10), T1=5.3\% (-0.08) & KL=0.029, Ret=96\% [\checkmark]; T0=7.7\% (-0.02), T1=11.5\% (-0.03) \\
A1 1-bit add (shrink) & KL=0.050, Ret=86\% [\checkmark]; T0=2.7\% (-0.05), T1=2.0\% (-0.06) & KL=0.032, Ret=93\% [\checkmark]; T0=0.0\% (-0.08), T1=2.7\% (-0.07) & KL=0.092, Ret=84\% [$\times$]; T0=0.7\% (-0.09), T1=6.0\% (-0.08) & KL=0.018, Ret=96\% [\checkmark]; T0=3.8\% (-0.03), T1=11.5\% (-0.02) \\
A3 oracle blend ($\alpha$=1.0) & KL=0.914, Ret=44\% [$\times$]; T0=6.0\% (-0.20), T1=2.0\% (-0.10) & KL=0.867, Ret=56\% [$\times$]; T0=4.0\% (+0.06), T1=4.7\% (+0.13) & KL=1.037, Ret=40\% [$\times$]; T0=4.7\% (-0.27), T1=8.7\% (-0.22) & KL=1.994, Ret=41\% [$\times$]; T0=0.0\% (-0.40), T1=15.4\% (-0.58) \\
A3 oracle add ($\alpha$=0.25) & KL=0.044, Ret=87\% [\checkmark]; T0=4.0\% (+0.10), T1=4.7\% (+0.13) & KL=0.040, Ret=89\% [\checkmark]; T0=2.7\% (+0.10), T1=4.0\% (+0.12) & KL=0.085, Ret=92\% [\checkmark]; T0=3.3\% (+0.06), T1=7.3\% (+0.08) & KL=0.020, Ret=96\% [\checkmark]; T0=0.0\% (+0.03), T1=7.7\% (-0.02) \\
A3 oracle add ($\alpha$=0.50) & KL=0.163, Ret=80\% [$\times$]; T0=4.0\% (+0.09), T1=3.3\% (+0.15) & KL=0.146, Ret=85\% [\checkmark]; T0=4.0\% (+0.11), T1=6.0\% (+0.11) & KL=0.248, Ret=72\% [$\times$]; T0=7.3\% (+0.01), T1=7.3\% (+0.05) & KL=0.075, Ret=94\% [\checkmark]; T0=11.5\% (-0.01), T1=11.5\% (-0.08) \\
A3 oracle add (shrink) & KL=0.039, Ret=89\% [\checkmark]; T0=2.7\% (+0.08), T1=4.7\% (+0.12) & KL=0.032, Ret=89\% [\checkmark]; T0=0.7\% (+0.09), T1=3.3\% (+0.10) & KL=0.069, Ret=92\% [\checkmark]; T0=2.7\% (+0.04), T1=7.3\% (+0.05) & KL=0.016, Ret=96\% [\checkmark]; T0=0.0\% (-0.00), T1=7.7\% (+0.01) \\
A3 gate\_sel\_ent ($\alpha$=0.50) & KL=0.036, Ret=92\% [\checkmark]; T0=4.0\% (+0.10), T1=3.3\% (+0.16) & KL=0.039, Ret=93\% [\checkmark]; T0=4.0\% (+0.10), T1=6.0\% (+0.11) & KL=0.034, Ret=95\% [\checkmark]; T0=4.0\% (+0.07), T1=3.3\% (+0.10) & KL=0.009, Ret=96\% [\checkmark]; T0=3.8\% (-0.17), T1=3.8\% (-0.03) \\
A3 gate\_sel\_ent ($\alpha$=1.0) & KL=0.147, Ret=85\% [\checkmark]; T0=4.0\% (-0.14), T1=0.7\% (-0.07) & KL=0.145, Ret=87\% [\checkmark]; T0=3.3\% (+0.05), T1=4.0\% (+0.14) & KL=0.079, Ret=92\% [\checkmark]; T0=2.0\% (-0.06), T1=6.0\% (+0.01) & KL=0.087, Ret=94\% [\checkmark]; T0=0.0\% (-0.49), T1=3.8\% (-0.11) \\
POOL\_FIT Entropy Gate Selectivity (Absent / Known) & 86.7\% / 21.0\% (4.13$\times$) & 86.0\% / 23.0\% (3.74$\times$) & 67.3\% / 17.0\% (3.96$\times$) & 34.6\% / 8.0\% (4.33$\times$) \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

---

## Table 4 — Transparent Pre-Registered Blind Kill & Discovery Ledger (`v4–v8`, All `28/28` Persisted Runs)

### Table 4 — Complete Pre-Registered Blind Kill & Discovery Ledger (Waves v4–v8)

| Wave & Hypothesis ID | Strict Verdict | Locked Pre-Execution Bar / Kill Criterion | Observed Metal Value (Disk JSONs) | Mechanistic Law / Refinement Uncovered |
|---|---|---|---|---|
| v4: P4_E15_DEMEAN (EXP-1a) | KILLED | Demeaning collapses ΔHung into [-0.0015, +0.0015] (Kill ≥ +0.0035, p<0.005) | Q2.5 +0.00526 (raw +0.00527), Q3 +0.01383 (p=0.0020) | Rotation-invariant bulk median + demean-invariant 5–15% sparse canonical right tail |
| v4: H_KG4 Spectral (EXP-1b) | KILLED | 2-BPE human S1 r_eff < S2 (father/mother) | 0/32 sig: rel_perm Q2.5 -0.359 (p=0.60), Q3 -0.238 (p=0.80) | Early-mid subject spectra track BPE length, not answer-set symmetry |
| v4: EXP-2 R_joint & K2 Null | CONFIRMED | Single R_joint retains ≥93% of both h_mid & d_mlp; single-layer K2 ≤5% | R_joint: Q2.5 96.6%/96.5%, Q3 96.7%/96.7%; K2=0.67%/1.33% | Eliminates Barrier-3 gauge conflict (Law I); isolates multi-layer prefix assembly |
| v4: H_SPAN Saturation (EXP-3) | PARTIAL | Lemma 1 matches emp_leak; scaling saturates at ρ_span=1 | Lemma 1 ≤0.0164; yet OLMoE at ρ_span=1 jumps 17.50% → 25.75% (+8.25 pp) | Two-regime scaling: Lemma 1 nullspace leak × finite-sample covariance variance |
| v4: EXP-4a/4c/4d | CONFIRMED | E1.4 nat > Q2Π write-matched (+10 pp); N=5k S1 dark_mem; copy-scissors | E1.4 k=16: +22.16 / +9.88 pp; S1 dark: +8.8..+10.4 pp; l_copy=20.79/23.80 | Exact Bessel-K1 Lemma 2b (≤0.015 pp) + relation-invariant copy-scissors depth |
| v4: E1.3 Mid-Window (EXP-4b) | KILLED | M1_neuron_ans_mid > M0_res_ans_mid by ΔAUROC ≥ +0.03 (Kill < +0.01) | Clean ΔAUROC: Q2.5 +0.0151 (p=0.0859), Q3 -0.0083 (p=0.4844) | Pre-copy t_ans carries zero swapped signal (explained by EXP-4d l_copy) |
| v4: H_KG2 MoE Router (EXP-5) | KILLED | C10−C00 ∈ [+6, +13.5] pp & super-additive synergy (Kill C10 < +2 pp) | C10−C00: +1.43 / +0.00 pp; C01−C00 = 95.3% / 93.4% | Uncovers Law II: conditional within-shared-expert SwiGLU bottleneck (90.4–98.5%) |
| v5: EXP-5b Multi-Donor MoE | PARTIAL | 3 donors × 2 MoEs C01 share [85%, 102%]; C10_dual ≤ +4.0 pp; C01_dual [76–97.5%] | C01 share 90.4–98.5%; Mistral C10_dual +5.14 pp (Dedup-O NS); C01_dual >100% single-pos ceiling | Promotes Law II to Tier 4; exposes MC-1/2/3 dual-pos ceiling control gap |
| v5: EXP-6 Live Cascade & H6_G2 | PARTIAL | R_global drops d_mlp [0.48, 0.80]; live M2a/M2b collapse (S1 <8.5%, KL [0.35, 3.0]) | R_global d_mlp=74.9%/69.6%; M2a T1=0.0%/0.0%, KL=1.73/1.96 vs oracle M2c/M3a | Piecewise-drifting backbone + SwiGLU bilinear contraction on α=1 live cascades |
| v6: H7_1 / H7_3 / H7_4 (EXP-7) | CONFIRMED | G10−G01 ≥ +4 pp; S_nat > Q2Π write ≥ +5 pp; Lemma 3a ≤ 0.50 pp | G10−G01 +5.1..+23.4 pp (4/4); S_nat +4.9..+16.3 pp; BJ ≤0.005 pp | Establishes Laws III & V + Exact Finite-D Basu–Jensen Lemma 3a Theorem |
| v6: H7_2 Top-k & §5.2.1 Q3-30B Up | KILLED | H7_2: topk_bin [40–75%] > sign_only [10–35%]; Q3-30B: G01>G00, T-II G11>G10, bulk≤0.98 | sign_only 38.7–60.0% > topk_bin 21.7–47.1% (4/4); Q3-30B G01−G00=-1.14 pp, T-II=-6.04 pp, bulk=0.992 | Uncovers Law IV Depth-Controlled W_up Trajectory-Desynchronization (L_crit=26.6, R^2=0.970) |
| v7: EXP-7b Non-Llama Tier-4 | CONFIRMED | Mistral→Q2.5 & Q2.5→OLMoE replicate Laws III–V + MC-8 Dense dual-pos | 0/3 hard kills; Mistral dual G10−G01=+53.71 pp (p=1.06e-49); Q2.5→OLMoE G10−G01=+11.43 pp | Clears N_donor=3 gate promoting Laws III, IV, V to Tier 4 |
| v7: H8_1 / H8_2 (EXP-8) | CONFIRMED | h_mid E-wt holonomy [0.54, 0.78] (≥1.8× unw); A1−A0 ΔLogP > +0.05 | h_mid E-wt=0.6362/0.6648; A1−A0 ΔLogP=+0.159/+0.174 nats (Holm p=0.006) | Resolves Option B into Cumulative Residual Highway vs rotating d_mlp fiber |
| v7: H8_3 Shrinkage Rescue (EXP-8) | KILLED | OOF MMSE shrinkage cuts KL_known ~60–70% and beats A3 | KL worsens on 6/6: Q2.5 1.886→2.028, Q3 2.027→2.219 | Derives Anisotropic Fisher KL-Reversal Identity (γ_⊥ < 1−(1+κ)^{-2}) & motivates add α≪1 |
| v7: H8_4 Rank-64 Adapter (EXP-8) | PARTIAL | OOF r64 lifts sign [+0.8, +4.5] pp yet fails standalone (<+4 pp) | POOL_TEST sign +0.03/+0.09 pp; A2−A0 ΔLogP=-0.003/-0.001 (NS) | Proves W_gate micro-routing is high-rank & entity-specific, not a low-rank template |
| v7: H8_5 A4 Sufficiency (EXP-8) | KILLED | R_full3 Attn + 1-bit gate beats A3 on M2+ & ≥40% of K4 | A4−A3=-0.592/-0.923 nats (p=0.001) despite R_full3 ρ_dattn=97.1% | Decomposes 74–92% to SwiGLU W_up/\|g_hat\| contraction + 8–26% live attn noise |
| v8: H9A_1 0-Amp 1-Bit Sign | KILLED | G10_full_flat_rms > G00 (≥3/4) retaining [60–120%] of sign_only | G10_full_flat_rms−G00: -13.71, -7.71, -0.86, +10.00 pp (D=18944→768) | Discovers Fiber-Width Phase Transition via Odd–Even Variance-Overshoot (R_mse^odd) |
| v8: H9A_2 Top-k Sign × Mag | KILLED | Bulk tail [60–96%]; flat_rms > topk_mag ≥+4 pp (Kill: mag > flat on ≥2/4) | Bulk tail 77.8–100% PASS; flat−mag: -15.43, -11.43, -4.00, +7.14 pp (Kill 3/4) | Localizes 1-bit sign routing to D−k bulk tail while showing amplitude dependence for D≥1024 |
| v8: H9A_3 Law IV Norm-Match | CONFIRMED | Deep 3/3 G01_nm ≤ +1 pp; shallow OLMoE positive; G10−G01_nm ≥ +12 pp | G10−G01_nm: +24.00, +11.43, +17.71, +19.14 pp (4/4 D≤1.3e-5); G01_nm≈G01 4/4 NS | Certifies Law IV write-norm invariance (fp32 err ≤1.08e-6) and Law III raw contrast |
| v8: H9A_4 Law V & 5L J-Lens | PARTIAL | S_nat > S_rand (+10 pp); 5L Fwd (+4 pp) & 5L J-Lens (+5 pp) > Q2Π | S_nat−S_rand +8.3..+21.1 pp (4/4); 5L Fwd +3.7..+11.7 pp (4/4); 5L J-Lens: +3.71, -2.00, -0.86, +1.71 pp (4/4 HB NS) | Refines Law V: native basis privilege is strictly forward-sparsity (\|Δm\|), not J-Lens capacity |
| v8: H9A_5 Dual Ceiling & MC-3 | PARTIAL | C11_dual brings G11_dual into [78–112%]; t_ans synergy ≥+12 pp; MoE router bound | Synergy +28.6..+44.0 pp (4/4, p≤4.2e-18); C11_dual NS on 3/4; no_key=7.1–29.7% | Closes MC-1/2/3/9; flags multi-layer super-ceiling & MC-3 no_key direct-readout caveat |
| v8: H9B_1 Holonomy Time-Arrow | CONFIRMED | h_mid Top-64 bwd>fwd (≥7/8); d_mlp fwd/bwd ≥2.0× (8/8); 0-Var Null ≥5× | 8/8 PASS all 3 strata (diag=1.0000): d_mlp 2.32×–3.92×, 0-Var 29.9×–235.3× | Promotes Law VI (Bidirectional 4-Edge Plaquette Holonomy Time-Arrow) to Tier 4 |
| v8: H9B_2 α^2 Add Dominance | PARTIAL | KL(add) ≤ 0.50 KL(blend); add(0.25) KL≤0.10, Ret≥92% | KL(add) < KL(blend) 12/12 (2.3×–13.5× at α=0.5, p≤1.00e-04); Ret≥92% missed on P1 (87%) & P4 (82.7%) | Confirms pure-additive Pareto dominance over overwrite blending across 12/12 cells |
| v8: H9B_3 Double-Reversal | CONFIRMED | blend(1.0) shrink worsens/flat KL; add(1.0) shrink ≤0.33× push KL | 12/12 double-reversal: blend 12/12 worse; add drops 8.3×–48.4× (all p=1.00e-04) | Promotes Law VII (OOF MMSE Shrinkage Double-Reversal & β^2-Homogeneity) to Tier 4 |
| v8: H9B_4 Oracle Viability Wall | PARTIAL | Inside KL≤0.25, Ret≥85%: A3 ΔLogP ∈ [+0.12, +0.60], Clean(S1) ∈ [3%, 15%] | Dense 3/3 viable T1 Clean=3.33–7.33% at KL=0.032–0.085, Ret=87–95% (T0 ΔLogP +0.04..+0.10; OLMoE n=26) | Breaks H_KG7 viability wall for oracle prefix MLPs via soft-additive / entropy gating |
| v8: H9B_5 Live A0 Wall & 1-Bit | PARTIAL | A0 viable T1 <5% (Serial Wall); A1>A0 across α; A3_gate_sel KL≤0.25 | Strict H_KG7 viable Dense A0 T1 ≤6.67% (P4 4.67% fails Ret=82.7%); 1-bit kill at α=0.25 T0 (2/4); ent sel 3.74×–4.33× | Tightens zero-donor live serial wall & demonstrates 3.7–4.3× zero-leakage entropy gating |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:kill_ledger</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{Complete pre-registered blind prediction, kill, and discovery ledger across KEYGRAFT Waves v4--v8 (28 persisted directories), demonstrating strict two-sided falsification discipline.}
\label{tab:kill_ledger}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llp{4.3cm}p{4.8cm}p{4.6cm}}
\toprule
\textbf{Wave \& Hypothesis ID} & \textbf{Strict Verdict} & \textbf{Locked Pre-Execution Bar / Kill Criterion} & \textbf{Observed Metal Value (Disk JSONs)} & \textbf{Mechanistic Law / Refinement Uncovered} \\
\midrule
v4: P4\_E15\_DEMEAN (EXP-1a) & KILLED & Demeaning collapses $\Delta$Hung into [-0.0015, +0.0015] (Kill $\ge$ +0.0035, p<0.005) & Q2.5 +0.00526 (raw +0.00527), Q3 +0.01383 (p=0.0020) & Rotation-invariant bulk median + demean-invariant 5--15\% sparse canonical right tail \\
v4: H\_KG4 Spectral (EXP-1b) & KILLED & 2-BPE human S1 r\_eff < S2 (father/mother) & 0/32 sig: rel\_perm Q2.5 -0.359 (p=0.60), Q3 -0.238 (p=0.80) & Early-mid subject spectra track BPE length, not answer-set symmetry \\
v4: EXP-2 R\_joint \& K2 Null & CONFIRMED & Single R\_joint retains $\ge$93\% of both h\_mid \& d\_mlp; single-layer K2 $\le$5\% & R\_joint: Q2.5 96.6\%/96.5\%, Q3 96.7\%/96.7\%; K2=0.67\%/1.33\% & Eliminates Barrier-3 gauge conflict (Law I); isolates multi-layer prefix assembly \\
v4: H\_SPAN Saturation (EXP-3) & PARTIAL & Lemma 1 matches emp\_leak; scaling saturates at $\rho$\_span=1 & Lemma 1 $\le$0.0164; yet OLMoE at $\rho$\_span=1 jumps 17.50\% $\rightarrow$ 25.75\% (+8.25 pp) & Two-regime scaling: Lemma 1 nullspace leak $\times$ finite-sample covariance variance \\
v4: EXP-4a/4c/4d & CONFIRMED & E1.4 nat > Q2$\Pi$ write-matched (+10 pp); N=5k S1 dark\_mem; copy-scissors & E1.4 k=16: +22.16 / +9.88 pp; S1 dark: +8.8..+10.4 pp; l\_copy=20.79/23.80 & Exact Bessel-K1 Lemma 2b ($\le$0.015 pp) + relation-invariant copy-scissors depth \\
v4: E1.3 Mid-Window (EXP-4b) & KILLED & M1\_neuron\_ans\_mid > M0\_res\_ans\_mid by $\Delta$AUROC $\ge$ +0.03 (Kill < +0.01) & Clean $\Delta$AUROC: Q2.5 +0.0151 (p=0.0859), Q3 -0.0083 (p=0.4844) & Pre-copy t\_ans carries zero swapped signal (explained by EXP-4d l\_copy) \\
v4: H\_KG2 MoE Router (EXP-5) & KILLED & C10$-$C00 $\in$ [+6, +13.5] pp \& super-additive synergy (Kill C10 < +2 pp) & C10$-$C00: +1.43 / +0.00 pp; C01$-$C00 = 95.3\% / 93.4\% & Uncovers Law II: conditional within-shared-expert SwiGLU bottleneck (90.4--98.5\%) \\
v5: EXP-5b Multi-Donor MoE & PARTIAL & 3 donors $\times$ 2 MoEs C01 share [85\%, 102\%]; C10\_dual $\le$ +4.0 pp; C01\_dual [76--97.5\%] & C01 share 90.4--98.5\%; Mistral C10\_dual +5.14 pp (Dedup-O NS); C01\_dual >100\% single-pos ceiling & Promotes Law II to Tier 4; exposes MC-1/2/3 dual-pos ceiling control gap \\
v5: EXP-6 Live Cascade \& H6\_G2 & PARTIAL & R\_global drops d\_mlp [0.48, 0.80]; live M2a/M2b collapse (S1 <8.5\%, KL [0.35, 3.0]) & R\_global d\_mlp=74.9\%/69.6\%; M2a T1=0.0\%/0.0\%, KL=1.73/1.96 vs oracle M2c/M3a & Piecewise-drifting backbone + SwiGLU bilinear contraction on $\alpha$=1 live cascades \\
v6: H7\_1 / H7\_3 / H7\_4 (EXP-7) & CONFIRMED & G10$-$G01 $\ge$ +4 pp; S\_nat > Q2$\Pi$ write $\ge$ +5 pp; Lemma 3a $\le$ 0.50 pp & G10$-$G01 +5.1..+23.4 pp (4/4); S\_nat +4.9..+16.3 pp; BJ $\le$0.005 pp & Establishes Laws III \& V + Exact Finite-D Basu--Jensen Lemma 3a Theorem \\
v6: H7\_2 Top-k \& \S{}5.2.1 Q3-30B Up & KILLED & H7\_2: topk\_bin [40--75\%] > sign\_only [10--35\%]; Q3-30B: G01>G00, T-II G11>G10, bulk$\le$0.98 & sign\_only 38.7--60.0\% > topk\_bin 21.7--47.1\% (4/4); Q3-30B G01$-$G00=-1.14 pp, T-II=-6.04 pp, bulk=0.992 & Uncovers Law IV Depth-Controlled W\_up Trajectory-Desynchronization (L\_crit=26.6, R\textasciicircum{}2=0.970) \\
v7: EXP-7b Non-Llama Tier-4 & CONFIRMED & Mistral$\rightarrow$Q2.5 \& Q2.5$\rightarrow$OLMoE replicate Laws III--V + MC-8 Dense dual-pos & 0/3 hard kills; Mistral dual G10$-$G01=+53.71 pp (p=1.06e-49); Q2.5$\rightarrow$OLMoE G10$-$G01=+11.43 pp & Clears N\_donor=3 gate promoting Laws III, IV, V to Tier 4 \\
v7: H8\_1 / H8\_2 (EXP-8) & CONFIRMED & h\_mid E-wt holonomy [0.54, 0.78] ($\ge$1.8$\times$ unw); A1$-$A0 $\Delta$LogP > +0.05 & h\_mid E-wt=0.6362/0.6648; A1$-$A0 $\Delta$LogP=+0.159/+0.174 nats (Holm p=0.006) & Resolves Option B into Cumulative Residual Highway vs rotating d\_mlp fiber \\
v7: H8\_3 Shrinkage Rescue (EXP-8) & KILLED & OOF MMSE shrinkage cuts KL\_known \textasciitilde{}60--70\% and beats A3 & KL worsens on 6/6: Q2.5 1.886$\rightarrow$2.028, Q3 2.027$\rightarrow$2.219 & Derives Anisotropic Fisher KL-Reversal Identity ($\gamma$\_$\perp$ < 1$-$(1+$\kappa$)\textasciicircum{}\{-2\}) \& motivates add $\alpha$$\ll$1 \\
v7: H8\_4 Rank-64 Adapter (EXP-8) & PARTIAL & OOF r64 lifts sign [+0.8, +4.5] pp yet fails standalone (<+4 pp) & POOL\_TEST sign +0.03/+0.09 pp; A2$-$A0 $\Delta$LogP=-0.003/-0.001 (NS) & Proves W\_gate micro-routing is high-rank \& entity-specific, not a low-rank template \\
v7: H8\_5 A4 Sufficiency (EXP-8) & KILLED & R\_full3 Attn + 1-bit gate beats A3 on M2+ \& $\ge$40\% of K4 & A4$-$A3=-0.592/-0.923 nats (p=0.001) despite R\_full3 $\rho$\_dattn=97.1\% & Decomposes 74--92\% to SwiGLU W\_up/|g\_hat| contraction + 8--26\% live attn noise \\
v8: H9A\_1 0-Amp 1-Bit Sign & KILLED & G10\_full\_flat\_rms > G00 ($\ge$3/4) retaining [60--120\%] of sign\_only & G10\_full\_flat\_rms$-$G00: -13.71, -7.71, -0.86, +10.00 pp (D=18944$\rightarrow$768) & Discovers Fiber-Width Phase Transition via Odd--Even Variance-Overshoot (R\_mse\textasciicircum{}odd) \\
v8: H9A\_2 Top-k Sign $\times$ Mag & KILLED & Bulk tail [60--96\%]; flat\_rms > topk\_mag $\ge$+4 pp (Kill: mag > flat on $\ge$2/4) & Bulk tail 77.8--100\% PASS; flat$-$mag: -15.43, -11.43, -4.00, +7.14 pp (Kill 3/4) & Localizes 1-bit sign routing to D$-$k bulk tail while showing amplitude dependence for D$\ge$1024 \\
v8: H9A\_3 Law IV Norm-Match & CONFIRMED & Deep 3/3 G01\_nm $\le$ +1 pp; shallow OLMoE positive; G10$-$G01\_nm $\ge$ +12 pp & G10$-$G01\_nm: +24.00, +11.43, +17.71, +19.14 pp (4/4 D$\le$1.3e-5); G01\_nm$\approx$G01 4/4 NS & Certifies Law IV write-norm invariance (fp32 err $\le$1.08e-6) and Law III raw contrast \\
v8: H9A\_4 Law V \& 5L J-Lens & PARTIAL & S\_nat > S\_rand (+10 pp); 5L Fwd (+4 pp) \& 5L J-Lens (+5 pp) > Q2$\Pi$ & S\_nat$-$S\_rand +8.3..+21.1 pp (4/4); 5L Fwd +3.7..+11.7 pp (4/4); 5L J-Lens: +3.71, -2.00, -0.86, +1.71 pp (4/4 HB NS) & Refines Law V: native basis privilege is strictly forward-sparsity (|$\Delta$m|), not J-Lens capacity \\
v8: H9A\_5 Dual Ceiling \& MC-3 & PARTIAL & C11\_dual brings G11\_dual into [78--112\%]; t\_ans synergy $\ge$+12 pp; MoE router bound & Synergy +28.6..+44.0 pp (4/4, p$\le$4.2e-18); C11\_dual NS on 3/4; no\_key=7.1--29.7\% & Closes MC-1/2/3/9; flags multi-layer super-ceiling \& MC-3 no\_key direct-readout caveat \\
v8: H9B\_1 Holonomy Time-Arrow & CONFIRMED & h\_mid Top-64 bwd>fwd ($\ge$7/8); d\_mlp fwd/bwd $\ge$2.0$\times$ (8/8); 0-Var Null $\ge$5$\times$ & 8/8 PASS all 3 strata (diag=1.0000): d\_mlp 2.32$\times$--3.92$\times$, 0-Var 29.9$\times$--235.3$\times$ & Promotes Law VI (Bidirectional 4-Edge Plaquette Holonomy Time-Arrow) to Tier 4 \\
v8: H9B\_2 $\alpha$\textasciicircum{}2 Add Dominance & PARTIAL & KL(add) $\le$ 0.50 KL(blend); add(0.25) KL$\le$0.10, Ret$\ge$92\% & KL(add) < KL(blend) 12/12 (2.3$\times$--13.5$\times$ at $\alpha$=0.5, p$\le$1.00e-04); Ret$\ge$92\% missed on P1 (87\%) \& P4 (82.7\%) & Confirms pure-additive Pareto dominance over overwrite blending across 12/12 cells \\
v8: H9B\_3 Double-Reversal & CONFIRMED & blend(1.0) shrink worsens/flat KL; add(1.0) shrink $\le$0.33$\times$ push KL & 12/12 double-reversal: blend 12/12 worse; add drops 8.3$\times$--48.4$\times$ (all p=1.00e-04) & Promotes Law VII (OOF MMSE Shrinkage Double-Reversal \& $\beta$\textasciicircum{}2-Homogeneity) to Tier 4 \\
v8: H9B\_4 Oracle Viability Wall & PARTIAL & Inside KL$\le$0.25, Ret$\ge$85\%: A3 $\Delta$LogP $\in$ [+0.12, +0.60], Clean(S1) $\in$ [3\%, 15\%] & Dense 3/3 viable T1 Clean=3.33--7.33\% at KL=0.032--0.085, Ret=87--95\% (T0 $\Delta$LogP +0.04..+0.10; OLMoE n=26) & Breaks H\_KG7 viability wall for oracle prefix MLPs via soft-additive / entropy gating \\
v8: H9B\_5 Live A0 Wall \& 1-Bit & PARTIAL & A0 viable T1 <5\% (Serial Wall); A1>A0 across $\alpha$; A3\_gate\_sel KL$\le$0.25 & Strict H\_KG7 viable Dense A0 T1 $\le$6.67\% (P4 4.67\% fails Ret=82.7\%); 1-bit kill at $\alpha$=0.25 T0 (2/4); ent sel 3.74$\times$--4.33$\times$ & Tightens zero-donor live serial wall \& demonstrates 3.7--4.3$\times$ zero-leakage entropy gating \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

---

## Table 11 — `v8.1` Block A1 & A2: Causal γ_1 Quantile-Bin Phase Transition & `MC-1` Super-Ceiling Decomposition

### Table 11A — Causal γ_1 Quantile-Bin Phase Transition on Dense D=18,944 (B ∈ {1,2,4,8,16,∞}) & 2nd-Donor Narrow MoE D_exp=768 (B ∈ {1,2,4,∞})

| Pair (Arch, D_fiber, G00 Baseline) | Bins B | Arm | γ_1 emp | γ_1 theory | ρ_g | Clean -[B+C+D] [95% CI] | Δ vs G00 | ΔLP_0 vs G00 (boot p) | Raw McN / Durk p | Holm McN / Durk q |
|---|---|---|---|---|---|---|---|---|---|---|
| Mistral-7B → Qwen2.5-7B (Dense, D=18,944) (n=250, G00=25.2%, LP0=+6.13) | 1 | `G10_full_flat_rms` | 0.8194 | 0.7966 | 0.8662 | 12.00% [8.2%, 16.1%] | -13.20 pp | -1.338 (p=0.0010) | 2.50e-07 / 1.17e-05 | 3.50e-06 / 0.0002 |
| Mistral-7B → Qwen2.5-7B (Dense, D=18,944) (n=250, G00=25.2%, LP0=+6.13) | 2 | `G10_qbin_B2` | 0.9328 | 0.9261 | 0.8662 | 26.40% [20.1%, 33.1%] | +1.20 pp | -0.043 (p=0.6497) | 0.6900 / 0.4484 | 1.0000 / 1.0000 |
| Mistral-7B → Qwen2.5-7B (Dense, D=18,944) (n=250, G00=25.2%, LP0=+6.13) | 4 | `G10_qbin_B4` | 0.9705 | 0.9710 | 0.8662 | 32.40% [26.3%, 39.0%] | +7.20 pp | +0.287 (p=0.0010) | 0.0029 / 0.0021 | 0.0264 / 0.0252 |
| Mistral-7B → Qwen2.5-7B (Dense, D=18,944) (n=250, G00=25.2%, LP0=+6.13) | 8 | `G10_qbin_B8` | 0.9849 | 0.9880 | 0.8662 | 31.60% [24.8%, 38.3%] | +6.40 pp | +0.345 (p=0.0010) | 0.0090 / 0.0060 | 0.0723 / 0.0483 |
| Mistral-7B → Qwen2.5-7B (Dense, D=18,944) (n=250, G00=25.2%, LP0=+6.13) | 16 | `G10_qbin_B16` | 0.9911 | 0.9948 | 0.8662 | 32.80% [26.4%, 39.0%] | +7.60 pp | +0.348 (p=0.0010) | 0.0009 / 0.0031 | 0.0103 / 0.0310 |
| Mistral-7B → Qwen2.5-7B (Dense, D=18,944) (n=250, G00=25.2%, LP0=+6.13) | ∞ | `G10_sign_only` | 1.0000 | 1.0000 | 0.8662 | 32.80% [26.4%, 39.3%] | +7.60 pp | +0.355 (p=0.0010) | 0.0009 / 0.0022 | 0.0103 / 0.0252 |
| Mistral-7B → Qwen3-30B-A3B (2nd-Donor MoE, D_exp=768) (n=250, G00=29.2%, LP0=+6.34) | 1 | `G10_full_flat_rms` | 0.8041 | 0.7920 | 0.8228 | 35.20% [29.1%, 41.6%] | +6.00 pp | +0.404 (p=0.0010) | 0.0489 / 0.0217 | 0.3421 / 0.1521 |
| Mistral-7B → Qwen3-30B-A3B (2nd-Donor MoE, D_exp=768) (n=250, G00=29.2%, LP0=+6.34) | 2 | `G10_qbin_B2` | 0.9280 | 0.9226 | 0.8228 | 36.00% [30.1%, 42.5%] | +6.80 pp | +0.514 (p=0.0010) | 0.0095 / 0.0017 | 0.0853 / 0.0135 |
| Mistral-7B → Qwen3-30B-A3B (2nd-Donor MoE, D_exp=768) (n=250, G00=29.2%, LP0=+6.34) | 4 | `G10_qbin_B4` | 0.9703 | 0.9688 | 0.8228 | 34.80% [29.0%, 40.8%] | +5.60 pp | +0.576 (p=0.0010) | 0.0161 / 0.0010 | 0.1290 / 0.0091 |
| Mistral-7B → Qwen3-30B-A3B (2nd-Donor MoE, D_exp=768) (n=250, G00=29.2%, LP0=+6.34) | ∞ | `G10_sign_only` | 1.0000 | 1.0000 | 0.8228 | 37.60% [31.0%, 44.0%] | +8.40 pp | +0.607 (p=0.0010) | 0.0008 / 0.0002 | 0.0075 / 0.0022 |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:v81_gamma1_phase</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{KEYGRAFT v8.1 Block A1/A2 causal quantile-bin amplitude-homogeneity sweep proving Law VIII: within Dense D=18,944, sweeping B from 1 to infinity crosses gamma\_1* \textasciitilde{} rho\_g (0.8662) from negative to positive lift; across architectures at B=1, 2nd-donor Narrow MoE D\_exp=768 flips positive despite similar gamma\_1(B=1) due to lower early-mid rho\_g and milder full-SiLU MSE overshoot (R\_full > 0 on 10/14 early-mid layers [10/35 total] vs 1/19 on Dense).}
\label{tab:v81_gamma1_phase}
\resizebox{\textwidth}{!}{%
\begin{tabular}{p{3.9cm}clcccccccc}
\toprule
\textbf{Pair (Arch, D\_fiber, G00 Baseline)} & \textbf{Bins B} & \textbf{Arm} & \textbf{$\gamma$\_1 emp} & \textbf{$\gamma$\_1 theory} & \textbf{$\rho$\_g} & \textbf{Clean -[B+C+D] [95\% CI]} & \textbf{$\Delta$ vs G00} & \textbf{$\Delta$LP\_0 vs G00 (boot p)} & \textbf{Raw McN / Durk p} & \textbf{Holm McN / Durk q} \\
\midrule
Mistral-7B $\rightarrow$ Qwen2.5-7B (Dense, D=18,944) (n=250, G00=25.2\%, LP0=+6.13) & 1 & G10\_full\_flat\_rms & 0.8194 & 0.7966 & 0.8662 & 12.00\% [8.2\%, 16.1\%] & -13.20 pp & -1.338 (p=0.0010) & 2.50e-07 / 1.17e-05 & 3.50e-06 / 0.0002 \\
Mistral-7B $\rightarrow$ Qwen2.5-7B (Dense, D=18,944) (n=250, G00=25.2\%, LP0=+6.13) & 2 & G10\_qbin\_B2 & 0.9328 & 0.9261 & 0.8662 & 26.40\% [20.1\%, 33.1\%] & +1.20 pp & -0.043 (p=0.6497) & 0.6900 / 0.4484 & 1.0000 / 1.0000 \\
Mistral-7B $\rightarrow$ Qwen2.5-7B (Dense, D=18,944) (n=250, G00=25.2\%, LP0=+6.13) & 4 & G10\_qbin\_B4 & 0.9705 & 0.9710 & 0.8662 & 32.40\% [26.3\%, 39.0\%] & +7.20 pp & +0.287 (p=0.0010) & 0.0029 / 0.0021 & 0.0264 / 0.0252 \\
Mistral-7B $\rightarrow$ Qwen2.5-7B (Dense, D=18,944) (n=250, G00=25.2\%, LP0=+6.13) & 8 & G10\_qbin\_B8 & 0.9849 & 0.9880 & 0.8662 & 31.60\% [24.8\%, 38.3\%] & +6.40 pp & +0.345 (p=0.0010) & 0.0090 / 0.0060 & 0.0723 / 0.0483 \\
Mistral-7B $\rightarrow$ Qwen2.5-7B (Dense, D=18,944) (n=250, G00=25.2\%, LP0=+6.13) & 16 & G10\_qbin\_B16 & 0.9911 & 0.9948 & 0.8662 & 32.80\% [26.4\%, 39.0\%] & +7.60 pp & +0.348 (p=0.0010) & 0.0009 / 0.0031 & 0.0103 / 0.0310 \\
Mistral-7B $\rightarrow$ Qwen2.5-7B (Dense, D=18,944) (n=250, G00=25.2\%, LP0=+6.13) & $\infty$ & G10\_sign\_only & 1.0000 & 1.0000 & 0.8662 & 32.80\% [26.4\%, 39.3\%] & +7.60 pp & +0.355 (p=0.0010) & 0.0009 / 0.0022 & 0.0103 / 0.0252 \\
Mistral-7B $\rightarrow$ Qwen3-30B-A3B (2nd-Donor MoE, D\_exp=768) (n=250, G00=29.2\%, LP0=+6.34) & 1 & G10\_full\_flat\_rms & 0.8041 & 0.7920 & 0.8228 & 35.20\% [29.1\%, 41.6\%] & +6.00 pp & +0.404 (p=0.0010) & 0.0489 / 0.0217 & 0.3421 / 0.1521 \\
Mistral-7B $\rightarrow$ Qwen3-30B-A3B (2nd-Donor MoE, D\_exp=768) (n=250, G00=29.2\%, LP0=+6.34) & 2 & G10\_qbin\_B2 & 0.9280 & 0.9226 & 0.8228 & 36.00\% [30.1\%, 42.5\%] & +6.80 pp & +0.514 (p=0.0010) & 0.0095 / 0.0017 & 0.0853 / 0.0135 \\
Mistral-7B $\rightarrow$ Qwen3-30B-A3B (2nd-Donor MoE, D\_exp=768) (n=250, G00=29.2\%, LP0=+6.34) & 4 & G10\_qbin\_B4 & 0.9703 & 0.9688 & 0.8228 & 34.80\% [29.0\%, 40.8\%] & +5.60 pp & +0.576 (p=0.0010) & 0.0161 / 0.0010 & 0.1290 / 0.0091 \\
Mistral-7B $\rightarrow$ Qwen3-30B-A3B (2nd-Donor MoE, D\_exp=768) (n=250, G00=29.2\%, LP0=+6.34) & $\infty$ & G10\_sign\_only & 1.0000 & 1.0000 & 0.8228 & 37.60\% [31.0\%, 44.0\%] & +8.40 pp & +0.607 (p=0.0010) & 0.0008 / 0.0002 & 0.0075 / 0.0022 \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

### Table 11B — MC-1 Super-Ceiling Decomposition: Matched G10_self_swap_dual Resolves 100% of the >100% Dual-Pos Paradox (Dense 7B & 30B MoE)

| Pair (Arch, Depth, n) | G00 | C11_self_dual | G10_self_dual | G10_dual | Host-Interf. Lift (G10_self − C11_self) | Naive Closure (vs C11) | Matched Closure (vs G10_self) | Cross-Model Gap (G10_dual − G10_self) |
|---|---|---|---|---|---|---|---|---|
| Mistral-7B → Qwen2.5-7B (Dense, 19L, D=18,944) (n=250) | 25.20% | 51.60% | 70.00% | 66.40% | +18.40 pp (McN 3.80e-11, D 6.46e-07) | 156.1% | 92.0% | -3.60 pp (McN 0.0490, D 0.0688, q_D 0.4127) |
| Mistral-7B → Qwen3-30B-A3B (MoE, 35L, D_exp=768) (n=250) | 29.20% | 54.40% | 68.40% | 67.60% | +14.00 pp (McN 3.11e-08, D 2.01e-06) | 152.4% | 98.0% | -0.80 pp (McN 0.8318, D 0.5678, q_D 1.0000) |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:v81_mc1_superceiling</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{MC-1 exact super-ceiling decomposition: clamping post-swap SwiGLU W\_gate on the same-model self-swap (G10\_self\_swap\_dual) eliminates residual host-prompt interference (+18.4 pp Dense / +14.0 pp MoE, p$\le$3.1e-8) and restores true cross-model closure below 100\% (92.0\% Dense, Holm D=0.413; 98.0\% MoE, Holm D=1.000).}
\label{tab:v81_mc1_superceiling}
\resizebox{\textwidth}{!}{%
\begin{tabular}{p{3.5cm}ccccp{3.0cm}ccp{3.3cm}}
\toprule
\textbf{Pair (Arch, Depth, n)} & \textbf{G00} & \textbf{C11\_self\_dual} & \textbf{G10\_self\_dual} & \textbf{G10\_dual} & \textbf{Host-Interf. Lift (G10\_self $-$ C11\_self)} & \textbf{Naive Closure (vs C11)} & \textbf{Matched Closure (vs G10\_self)} & \textbf{Cross-Model Gap (G10\_dual $-$ G10\_self)} \\
\midrule
Mistral-7B $\rightarrow$ Qwen2.5-7B (Dense, 19L, D=18,944) (n=250) & 25.20\% & 51.60\% & 70.00\% & 66.40\% & +18.40 pp (McN 3.80e-11, D 6.46e-07) & 156.1\% & 92.0\% & -3.60 pp (McN 0.0490, D 0.0688, q\_D 0.4127) \\
Mistral-7B $\rightarrow$ Qwen3-30B-A3B (MoE, 35L, D\_exp=768) (n=250) & 29.20\% & 54.40\% & 68.40\% & 67.60\% & +14.00 pp (McN 3.11e-08, D 2.01e-06) & 152.4\% & 98.0\% & -0.80 pp (McN 0.8318, D 0.5678, q\_D 1.0000) \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

---

## Table 12 — `v8.1` Block B: Zero-Shot Non-PopQA OOD Generalization (PopQA-Only `R_joint`, `n = 200` Pairs)

### Table 12A — Block B OOD Law I Geometry Retention & Per-Arm Clean -[B+C+D] Accuracy (ΔLP_0) (Llama-3.1-8B → Qwen2.5-7B, PopQA-Only R_joint n_fit=3,000)

| Law I Geometry / Causal Arm | All Non-PopQA OOD (n=200) | Builtin Non-Encyclopedic (n=100) | CounterFact Non-PopQA (n=100) |
|---|---|---|---|
| Law I: h_out Retention (R_joint / R_out) [n_geom] | 93.46% (0.288/0.308, n=1456) | 94.11% (0.289/0.307, n=205) | 93.35% (0.288/0.309, n=1251) |
| Law I: h_mid Retention (R_joint / R_mid) | 95.64% (0.272/0.285) | 94.78% (0.285/0.301) | 95.79% (0.270/0.282) |
| Law I: d_mlp Retention (R_joint / R_delta) | 97.16% (0.117/0.121) | 100.74% (0.071/0.071) | 96.84% (0.125/0.129) |
| Law I Shuffled Null: cos(h_out, R_shuffled) | -0.0104 | -0.0043 | -0.0114 |
| Arm: C_shuf (Shuffled Procrustes Null) | 5.00% [1.6%, 8.3%] (+2.57) | 1.00% [0.0%, 3.0%] (+2.46) | 9.00% [3.0%, 15.1%] (+2.68) |
| Arm: G00 (Unclamped Zero-Shot Swap) | 48.00% [41.5%, 54.9%] (+6.58) | 54.00% [45.9%, 61.9%] (+8.57) | 42.00% [30.8%, 53.3%] (+4.59) |
| Arm: G01_norm_matched (Law IV +W_up) | 34.50% [28.7%, 40.5%] (+5.75) | 35.00% [26.7%, 44.0%] (+7.44) | 34.00% [25.8%, 41.9%] (+4.06) |
| Arm: G10 (Law III +W_gate) | 74.50% [69.5%, 79.4%] (+7.73) | 84.00% [78.6%, 89.5%] (+9.79) | 65.00% [55.6%, 73.5%] (+5.68) |
| Arm: G11 (+W_gate & +W_up) | 72.00% [67.2%, 76.6%] (+7.54) | 84.00% [77.7%, 89.5%] (+9.71) | 60.00% [51.1%, 67.9%] (+5.36) |
| Arm: C11_self_swap (Same-Model Ceiling) | 87.00% [82.7%, 90.9%] (+8.04) | 97.00% [92.9%, 100.0%] (+10.30) | 77.00% [69.5%, 84.1%] (+5.78) |
| Arm: S_q2pi_fwd (5L Blind Fwd Q_2Π, k=64) | 50.00% [43.6%, 56.7%] (+6.63) | 54.00% [46.7%, 62.1%] (+8.56) | 46.00% [35.9%, 55.9%] (+4.70) |
| Arm: S_nat (5L Blind Fwd Native, k=64) | 76.50% [71.1%, 81.4%] (+7.78) | 85.00% [78.8%, 91.2%] (+9.84) | 68.00% [59.2%, 76.0%] (+5.72) |
| Arm: S_q2pi_jlens (5L J-Lens Q_2Π, k=64) | 93.00% [89.6%, 96.0%] (+8.92) | 93.00% [88.0%, 97.1%] (+10.73) | 93.00% [88.2%, 97.0%] (+7.12) |
| Arm: S_jlens (5L J-Lens Native, k=64) | 95.50% [92.5%, 98.0%] (+8.80) | 97.00% [93.8%, 100.0%] (+10.59) | 94.00% [89.0%, 98.0%] (+7.01) |
| Offline Bulk G/U MSE (vs Null) \| L3a Err \| fp32 Write Audit | G/U=0.7845 (null 1.0026) \| L3a=0.0058 pp \| max=3.28e-07 (PASS) | n_pairs=100 (uniq obj=94) | n_pairs=100 (uniq obj=46) |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:v81_ood_arms_geom</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{Zero-shot Non-PopQA OOD generalization using PopQA-only R\_joint (n\_fit=3,000, zero subject overlap, zero relation overlap): Law I geometry retention (1,456 OOD facts) and per-arm Clean -[B+C+D] \% with 95\% cluster CI and mean delta-logp\_0 in parentheses across 100 builtin non-encyclopedic and 100 CounterFact non-PopQA pairs.}
\label{tab:v81_ood_arms_geom}
\resizebox{\textwidth}{!}{%
\begin{tabular}{p{4.6cm}ccc}
\toprule
\textbf{Law I Geometry / Causal Arm} & \textbf{All Non-PopQA OOD (n=200)} & \textbf{Builtin Non-Encyclopedic (n=100)} & \textbf{CounterFact Non-PopQA (n=100)} \\
\midrule
Law I: h\_out Retention (R\_joint / R\_out) [n\_geom] & 93.46\% (0.288/0.308, n=1456) & 94.11\% (0.289/0.307, n=205) & 93.35\% (0.288/0.309, n=1251) \\
Law I: h\_mid Retention (R\_joint / R\_mid) & 95.64\% (0.272/0.285) & 94.78\% (0.285/0.301) & 95.79\% (0.270/0.282) \\
Law I: d\_mlp Retention (R\_joint / R\_delta) & 97.16\% (0.117/0.121) & 100.74\% (0.071/0.071) & 96.84\% (0.125/0.129) \\
Law I Shuffled Null: cos(h\_out, R\_shuffled) & -0.0104 & -0.0043 & -0.0114 \\
Arm: C\_shuf (Shuffled Procrustes Null) & 5.00\% [1.6\%, 8.3\%] (+2.57) & 1.00\% [0.0\%, 3.0\%] (+2.46) & 9.00\% [3.0\%, 15.1\%] (+2.68) \\
Arm: G00 (Unclamped Zero-Shot Swap) & 48.00\% [41.5\%, 54.9\%] (+6.58) & 54.00\% [45.9\%, 61.9\%] (+8.57) & 42.00\% [30.8\%, 53.3\%] (+4.59) \\
Arm: G01\_norm\_matched (Law IV +W\_up) & 34.50\% [28.7\%, 40.5\%] (+5.75) & 35.00\% [26.7\%, 44.0\%] (+7.44) & 34.00\% [25.8\%, 41.9\%] (+4.06) \\
Arm: G10 (Law III +W\_gate) & 74.50\% [69.5\%, 79.4\%] (+7.73) & 84.00\% [78.6\%, 89.5\%] (+9.79) & 65.00\% [55.6\%, 73.5\%] (+5.68) \\
Arm: G11 (+W\_gate \& +W\_up) & 72.00\% [67.2\%, 76.6\%] (+7.54) & 84.00\% [77.7\%, 89.5\%] (+9.71) & 60.00\% [51.1\%, 67.9\%] (+5.36) \\
Arm: C11\_self\_swap (Same-Model Ceiling) & 87.00\% [82.7\%, 90.9\%] (+8.04) & 97.00\% [92.9\%, 100.0\%] (+10.30) & 77.00\% [69.5\%, 84.1\%] (+5.78) \\
Arm: S\_q2pi\_fwd (5L Blind Fwd Q\_2$\Pi$, k=64) & 50.00\% [43.6\%, 56.7\%] (+6.63) & 54.00\% [46.7\%, 62.1\%] (+8.56) & 46.00\% [35.9\%, 55.9\%] (+4.70) \\
Arm: S\_nat (5L Blind Fwd Native, k=64) & 76.50\% [71.1\%, 81.4\%] (+7.78) & 85.00\% [78.8\%, 91.2\%] (+9.84) & 68.00\% [59.2\%, 76.0\%] (+5.72) \\
Arm: S\_q2pi\_jlens (5L J-Lens Q\_2$\Pi$, k=64) & 93.00\% [89.6\%, 96.0\%] (+8.92) & 93.00\% [88.0\%, 97.1\%] (+10.73) & 93.00\% [88.2\%, 97.0\%] (+7.12) \\
Arm: S\_jlens (5L J-Lens Native, k=64) & 95.50\% [92.5\%, 98.0\%] (+8.80) & 97.00\% [93.8\%, 100.0\%] (+10.59) & 94.00\% [89.0\%, 98.0\%] (+7.01) \\
Offline Bulk G/U MSE (vs Null) | L3a Err | fp32 Write Audit & G/U=0.7845 (null 1.0026) | L3a=0.0058 pp | max=3.28e-07 (PASS) & n\_pairs=100 (uniq obj=94) & n\_pairs=100 (uniq obj=46) \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

### Table 12B — Block B Non-PopQA OOD Law III, IV & Law V Double-Reversal Contrasts (Overall & Split by Builtin vs. CounterFact)

| Law Contrast | All Non-PopQA OOD (n=200) | Builtin Non-Encyclopedic (n=100) | CounterFact Non-PopQA (n=100) |
|---|---|---|---|
| Zero-Shot Procrustes: G00 − C_shuf | +43.00 pp (+4.01); McN 5.75e-25, D 2.24e-16 [q_D=1.79e-15] | +53.00 pp (+6.11); McN 2.22e-16, D 7.89e-13 [q_D=6.31e-12] | +33.00 pp (+1.90); McN 2.10e-09, D 5.51e-05 [q_D=0.0004] |
| Law III: G10 − G01_norm_matched | +40.00 pp (+1.98); McN 2.74e-21, D 6.33e-16 [q_D=4.43e-15] | +49.00 pp (+2.35); McN 3.55e-15, D 6.86e-12 [q_D=4.80e-11] | +31.00 pp (+1.61); McN 1.23e-07, D 1.82e-05 [q_D=0.0001] |
| Law III Marginal: G10 − G00 | +26.50 pp (+1.16); McN 4.96e-12, D 4.07e-10 [q_D=2.03e-09] | +30.00 pp (+1.22); McN 1.54e-08, D 1.31e-07 [q_D=6.56e-07] | +23.00 pp (+1.09); McN 6.62e-05, D 0.0008 [q_D=0.0032] |
| Law IV: G01_norm_matched − G00 | -13.50 pp (-0.83); McN 6.57e-05, D 8.67e-05 [q_D=0.0003] | -19.00 pp (-1.13); McN 0.0002, D 0.0004 [q_D=0.0015] | -8.00 pp (-0.52); McN 0.1153, D 0.0970 [q_D=0.2215] |
| Law IV Marginal: G11 − G10 | -2.50 pp (-0.19); McN 0.4421, D 0.2940 [q_D=0.3449] | +0.00 pp (-0.07); McN 1.0000, D 1.0000 [q_D=1.0000] | -5.00 pp (-0.31); McN 0.3593, D 0.0738 [q_D=0.2215] |
| Law V Blind Fwd: S_nat − S_q2pi_fwd | +26.50 pp (+1.15); McN 3.11e-15, D 3.93e-11 [q_D=2.36e-10] | +31.00 pp (+1.28); McN 9.31e-10, D 6.16e-08 [q_D=3.69e-07] | +22.00 pp (+1.02); McN 2.98e-06, D 0.0001 [q_D=0.0007] |
| Law V J-Lens Tie: S_jlens − S_q2pi_jlens | +2.50 pp (-0.12); McN 0.1797, D 0.1724 [q_D=0.3449] | +4.00 pp (-0.14); McN 0.1250, D 0.0455 [q_D=0.0910] | +1.00 pp (-0.11); McN 1.0000, D 0.8527 [q_D=0.8527] |
| Law V J-Lens Surge: S_jlens − S_nat | +19.00 pp (+1.02); McN 4.11e-10, D 2.86e-06 [q_D=1.14e-05] | +12.00 pp (+0.75); McN 0.0005, D 0.0015 [q_D=0.0044] | +26.00 pp (+1.30); McN 8.68e-07, D 0.0006 [q_D=0.0030] |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:v81_ood_contrasts</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{Paired Non-PopQA OOD contrasts showing Laws III, IV, and V (blind forward-sparsity privilege vs. J-Lens parity double-reversal) replicate zero-shot using PopQA-only R\_joint on both non-encyclopedic (antonyms, chemistry, translations, currencies, units, anatomy) and disjoint CounterFact facts.}
\label{tab:v81_ood_contrasts}
\resizebox{\textwidth}{!}{%
\begin{tabular}{p{4.1cm}p{4.0cm}p{4.0cm}p{4.0cm}}
\toprule
\textbf{Law Contrast} & \textbf{All Non-PopQA OOD (n=200)} & \textbf{Builtin Non-Encyclopedic (n=100)} & \textbf{CounterFact Non-PopQA (n=100)} \\
\midrule
Zero-Shot Procrustes: G00 $-$ C\_shuf & +43.00 pp (+4.01); McN 5.75e-25, D 2.24e-16 [q\_D=1.79e-15] & +53.00 pp (+6.11); McN 2.22e-16, D 7.89e-13 [q\_D=6.31e-12] & +33.00 pp (+1.90); McN 2.10e-09, D 5.51e-05 [q\_D=0.0004] \\
Law III: G10 $-$ G01\_norm\_matched & +40.00 pp (+1.98); McN 2.74e-21, D 6.33e-16 [q\_D=4.43e-15] & +49.00 pp (+2.35); McN 3.55e-15, D 6.86e-12 [q\_D=4.80e-11] & +31.00 pp (+1.61); McN 1.23e-07, D 1.82e-05 [q\_D=0.0001] \\
Law III Marginal: G10 $-$ G00 & +26.50 pp (+1.16); McN 4.96e-12, D 4.07e-10 [q\_D=2.03e-09] & +30.00 pp (+1.22); McN 1.54e-08, D 1.31e-07 [q\_D=6.56e-07] & +23.00 pp (+1.09); McN 6.62e-05, D 0.0008 [q\_D=0.0032] \\
Law IV: G01\_norm\_matched $-$ G00 & -13.50 pp (-0.83); McN 6.57e-05, D 8.67e-05 [q\_D=0.0003] & -19.00 pp (-1.13); McN 0.0002, D 0.0004 [q\_D=0.0015] & -8.00 pp (-0.52); McN 0.1153, D 0.0970 [q\_D=0.2215] \\
Law IV Marginal: G11 $-$ G10 & -2.50 pp (-0.19); McN 0.4421, D 0.2940 [q\_D=0.3449] & +0.00 pp (-0.07); McN 1.0000, D 1.0000 [q\_D=1.0000] & -5.00 pp (-0.31); McN 0.3593, D 0.0738 [q\_D=0.2215] \\
Law V Blind Fwd: S\_nat $-$ S\_q2pi\_fwd & +26.50 pp (+1.15); McN 3.11e-15, D 3.93e-11 [q\_D=2.36e-10] & +31.00 pp (+1.28); McN 9.31e-10, D 6.16e-08 [q\_D=3.69e-07] & +22.00 pp (+1.02); McN 2.98e-06, D 0.0001 [q\_D=0.0007] \\
Law V J-Lens Tie: S\_jlens $-$ S\_q2pi\_jlens & +2.50 pp (-0.12); McN 0.1797, D 0.1724 [q\_D=0.3449] & +4.00 pp (-0.14); McN 0.1250, D 0.0455 [q\_D=0.0910] & +1.00 pp (-0.11); McN 1.0000, D 0.8527 [q\_D=0.8527] \\
Law V J-Lens Surge: S\_jlens $-$ S\_nat & +19.00 pp (+1.02); McN 4.11e-10, D 2.86e-06 [q\_D=1.14e-05] & +12.00 pp (+0.75); McN 0.0005, D 0.0015 [q\_D=0.0044] & +26.00 pp (+1.30); McN 8.68e-07, D 0.0006 [q\_D=0.0030] \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

---

## Table 13 — `v8.1` Block C: Full-Rank Plaquette Holonomy at `n_fit = 5,000 > d_A = 4,096 > d_B = 3,584` (Closing Limitation #6)

### Table 13A — Full-Rank Adjacent Forward vs. Backward Plaquette Holonomy Across L0..L8 (Llama-3.1-8B d_A=4,096 → Qwen2.5-7B d_B=3,584, n_fit=5,000)

| Adjacent Transition | Unweighted Sym. (Fwd / Bwd) | h_mid Donor E-wt (Fwd / Bwd) | h_mid Recip E-wt (Fwd / Bwd) | d_mlp Donor E-wt (Fwd / Bwd) | d_mlp Recip E-wt (Fwd / Bwd) |
|---|---|---|---|---|---|
| L0 ↔ L1 | 0.3065 / 0.3065 | 0.4222 / 0.6452 | 0.5579 / 0.7240 | 0.5706 / 0.2057 (2.77×) | 0.6013 / 0.1784 (3.37×) |
| L1 ↔ L2 | 0.3100 / 0.3100 | 0.5935 / 0.6777 | 0.6900 / 0.7693 | 0.3610 / 0.2033 (1.78×) | 0.5087 / 0.2082 (2.44×) |
| L2 ↔ L3 | 0.3231 / 0.3231 | 0.5584 / 0.6736 | 0.6679 / 0.7217 | 0.4073 / 0.2047 (1.99×) | 0.4850 / 0.1893 (2.56×) |
| L3 ↔ L4 | 0.3331 / 0.3331 | 0.5851 / 0.6940 | 0.6518 / 0.7179 | 0.3256 / 0.2121 (1.54×) | 0.3799 / 0.2052 (1.85×) |
| L4 ↔ L5 | 0.3281 / 0.3281 | 0.5918 / 0.7012 | 0.6271 / 0.7133 | 0.2844 / 0.2085 (1.36×) | 0.3475 / 0.2093 (1.66×) |
| L5 ↔ L6 | 0.3004 / 0.3004 | 0.5927 / 0.6665 | 0.5941 / 0.6707 | 0.2335 / 0.1753 (1.33×) | 0.2932 / 0.1973 (1.49×) |
| L6 ↔ L7 | 0.2958 / 0.2958 | 0.5611 / 0.7138 | 0.5696 / 0.6859 | 0.2918 / 0.1737 (1.68×) | 0.3003 / 0.2151 (1.40×) |
| L7 ↔ L8 | 0.2907 / 0.2907 | 0.6089 / 0.7474 | 0.6095 / 0.7265 | 0.2542 / 0.1531 (1.66×) | 0.3013 / 0.1860 (1.62×) |
| Mean Adjacent (L0..L8) | 0.3110 / 0.3110 (1.0000×) | 0.5642 / 0.6899 (0.82×) | 0.6210 / 0.7162 (0.87×) | 0.3410 / 0.1920 (1.78×) | 0.4021 / 0.1986 (2.03×) |
| Diag Mean \| Sampled Rank \| Zero-Var Dim | 1.0000 \| r=3584 \| z=0 | 1.0000 \| r=4096 \| z=0 | 1.0000 \| r=3584 \| z=0 | 1.0000 \| r=4096 \| z=0 | 1.0000 \| r=3584 \| z=0 |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:v81_fullrank_layers</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{Full-rank plaquette holonomy across adjacent layers L0..L8 at n\_fit=5,000 > d\_A=4,096 > d\_B=3,584 (zero\_var\_dim=0 on every layer and stream): unweighted baseline is strictly symmetric (1.0000x), whereas energy-weighted d\_mlp preserves its \textasciitilde{}2x forward/backward asymmetry (1.78x donor, 2.03x recipient) opposite to h\_mid (0.82x / 0.87x).}
\label{tab:v81_fullrank_layers}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
\textbf{Adjacent Transition} & \textbf{Unweighted Sym. (Fwd / Bwd)} & \textbf{h\_mid Donor E-wt (Fwd / Bwd)} & \textbf{h\_mid Recip E-wt (Fwd / Bwd)} & \textbf{d\_mlp Donor E-wt (Fwd / Bwd)} & \textbf{d\_mlp Recip E-wt (Fwd / Bwd)} \\
\midrule
L0 $\leftrightarrow$ L1 & 0.3065 / 0.3065 & 0.4222 / 0.6452 & 0.5579 / 0.7240 & 0.5706 / 0.2057 (2.77$\times$) & 0.6013 / 0.1784 (3.37$\times$) \\
L1 $\leftrightarrow$ L2 & 0.3100 / 0.3100 & 0.5935 / 0.6777 & 0.6900 / 0.7693 & 0.3610 / 0.2033 (1.78$\times$) & 0.5087 / 0.2082 (2.44$\times$) \\
L2 $\leftrightarrow$ L3 & 0.3231 / 0.3231 & 0.5584 / 0.6736 & 0.6679 / 0.7217 & 0.4073 / 0.2047 (1.99$\times$) & 0.4850 / 0.1893 (2.56$\times$) \\
L3 $\leftrightarrow$ L4 & 0.3331 / 0.3331 & 0.5851 / 0.6940 & 0.6518 / 0.7179 & 0.3256 / 0.2121 (1.54$\times$) & 0.3799 / 0.2052 (1.85$\times$) \\
L4 $\leftrightarrow$ L5 & 0.3281 / 0.3281 & 0.5918 / 0.7012 & 0.6271 / 0.7133 & 0.2844 / 0.2085 (1.36$\times$) & 0.3475 / 0.2093 (1.66$\times$) \\
L5 $\leftrightarrow$ L6 & 0.3004 / 0.3004 & 0.5927 / 0.6665 & 0.5941 / 0.6707 & 0.2335 / 0.1753 (1.33$\times$) & 0.2932 / 0.1973 (1.49$\times$) \\
L6 $\leftrightarrow$ L7 & 0.2958 / 0.2958 & 0.5611 / 0.7138 & 0.5696 / 0.6859 & 0.2918 / 0.1737 (1.68$\times$) & 0.3003 / 0.2151 (1.40$\times$) \\
L7 $\leftrightarrow$ L8 & 0.2907 / 0.2907 & 0.6089 / 0.7474 & 0.6095 / 0.7265 & 0.2542 / 0.1531 (1.66$\times$) & 0.3013 / 0.1860 (1.62$\times$) \\
Mean Adjacent (L0..L8) & 0.3110 / 0.3110 (1.0000$\times$) & 0.5642 / 0.6899 (0.82$\times$) & 0.6210 / 0.7162 (0.87$\times$) & 0.3410 / 0.1920 (1.78$\times$) & 0.4021 / 0.1986 (2.03$\times$) \\
Diag Mean | Sampled Rank | Zero-Var Dim & 1.0000 | r=3584 | z=0 & 1.0000 | r=4096 | z=0 & 1.0000 | r=3584 | z=0 & 1.0000 | r=4096 | z=0 & 1.0000 | r=3584 | z=0 \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

### Table 13B — Full-Rank Spectral Strata Verification (top_64, top_256, tail, bottom_512_in_rank & bottom_512; zero_var_dim = 0 Everywhere)

| Stream — Side | Spectral Stratum (Ranks) | Dim | Var Expl. | Self-Tr | Unw Fwd | Unw Bwd | Unw F/B | E-wt Fwd / Bwd (F/B) |
|---|---|---|---|---|---|---|---|---|
| h_mid — Recip (d=3584, ker=0) | top_64 (1..64) | 64 | 34.64% | 1.0000 | 0.8067 | 0.9013 | 0.895× | 0.7845 / 0.8914 (0.88×) |
| h_mid — Recip (d=3584, ker=0) | mid_65_256 (65..256) | 192 | 24.53% | 1.0000 | 0.6897 | 0.8008 | 0.861× | 0.7051 / 0.8138 (0.87×) |
| h_mid — Recip (d=3584, ker=0) | top_256 (1..256, exact unw) | 256 | 59.17% | 1.0000 | 0.7190 | 0.8259 | 0.870× | exact unw (64+192) |
| h_mid — Recip (d=3584, ker=0) | tail_257_3072 (257..3072) | 2816 | 40.73% | 1.0000 | 0.3015 | 0.3179 | 0.949× | 0.4398 / 0.5270 (0.83×) |
| h_mid — Recip (d=3584, ker=0) | bottom_512_in_rank (3073..3584) | 512 | 0.11% | 1.0000 | 0.1589 | 0.0154 | 10.316× | 0.1604 / 0.0199 (8.05×) |
| h_mid — Recip (d=3584, ker=0) | bottom_512 (3073..3584) | 512 | 0.11% | 1.0000 | 0.1589 | 0.0154 | 10.316× | 0.1604 / 0.0199 (8.05×) |
| h_mid — Donor (d=4096) | top_64 (1..64) | 64 | 31.57% | 0.9990 | 0.7509 | 0.8648 | 0.868× | 0.7367 / 0.8642 (0.85×) |
| h_mid — Donor (d=4096) | mid_65_256 (65..256) | 192 | 20.84% | 0.9939 | 0.6445 | 0.7816 | 0.825× | 0.6550 / 0.7902 (0.83×) |
| h_mid — Donor (d=4096) | top_256 (1..256, exact unw) | 256 | 52.40% | 0.9952 | 0.6711 | 0.8024 | 0.836× | exact unw (64+192) |
| h_mid — Donor (d=4096) | tail_257_3072 (257..3072) | 2816 | 47.24% | 0.9018 | 0.3153 | 0.3512 | 0.898× | 0.4105 / 0.5193 (0.79×) |
| h_mid — Donor (d=4096) | bottom_512_in_rank (3073..3584) | 512 | 0.30% | 0.7809 | 0.1839 | 0.0348 | 5.282× | 0.1852 / 0.0398 (4.65×) |
| h_mid — Donor (d=4096) | bottom_512 (3585..4096) | 512 | 0.05% | 0.7618 | 0.1766 | 0.0078 | 22.581× | 0.1775 / 0.0097 (18.26×) |
| d_mlp — Recip (d=3584, ker=0) | top_64 (1..64) | 64 | 29.65% | 1.0000 | 0.4741 | 0.1441 | 3.291× | 0.4470 / 0.1311 (3.41×) |
| d_mlp — Recip (d=3584, ker=0) | mid_65_256 (65..256) | 192 | 24.74% | 1.0000 | 0.4316 | 0.1847 | 2.337× | 0.4362 / 0.1827 (2.39×) |
| d_mlp — Recip (d=3584, ker=0) | top_256 (1..256, exact unw) | 256 | 54.38% | 1.0000 | 0.4422 | 0.1746 | 2.533× | exact unw (64+192) |
| d_mlp — Recip (d=3584, ker=0) | tail_257_3072 (257..3072) | 2816 | 45.51% | 1.0000 | 0.3039 | 0.3105 | 0.979× | 0.3479 / 0.2477 (1.40×) |
| d_mlp — Recip (d=3584, ker=0) | bottom_512_in_rank (3073..3584) | 512 | 0.10% | 1.0000 | 0.2842 | 0.3819 | 0.744× | 0.2846 / 0.3817 (0.75×) |
| d_mlp — Recip (d=3584, ker=0) | bottom_512 (3073..3584) | 512 | 0.10% | 1.0000 | 0.2842 | 0.3819 | 0.744× | 0.2846 / 0.3817 (0.75×) |
| d_mlp — Donor (d=4096) | top_64 (1..64) | 64 | 27.02% | 0.9965 | 0.3947 | 0.1326 | 2.977× | 0.3874 / 0.1253 (3.09×) |
| d_mlp — Donor (d=4096) | mid_65_256 (65..256) | 192 | 20.99% | 0.9891 | 0.3564 | 0.1679 | 2.122× | 0.3593 / 0.1657 (2.17×) |
| d_mlp — Donor (d=4096) | top_256 (1..256, exact unw) | 256 | 48.01% | 0.9910 | 0.3660 | 0.1591 | 2.300× | exact unw (64+192) |
| d_mlp — Donor (d=4096) | tail_257_3072 (257..3072) | 2816 | 51.61% | 0.9020 | 0.2983 | 0.2907 | 1.026× | 0.3062 / 0.2379 (1.29×) |
| d_mlp — Donor (d=4096) | bottom_512_in_rank (3073..3584) | 512 | 0.33% | 0.7786 | 0.3253 | 0.4110 | 0.792× | 0.3240 / 0.4082 (0.79×) |
| d_mlp — Donor (d=4096) | bottom_512 (3585..4096) | 512 | 0.05% | 0.7650 | 0.3411 | 0.4378 | 0.779× | 0.3362 / 0.4301 (0.78×) |

<details>
<summary>LaTeX <code>booktabs</code> source (<code>tab:v81_fullrank_strata</code>)</summary>

```latex
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{Full-rank spectral-stratum holonomy decomposition closing Limitation \#6 (n\_fit=5,000 > d\_A=4,096 > d\_B=3,584, zero\_var\_dim=0): recipient bottom\_512 (exact self\_tr=1.0000, zero ker(R)) retains 10.316x h\_mid fwd/bwd and donor bottom\_512\_in\_rank retains 5.282x, whereas d\_mlp exhibits the exact opposite time-arrow inversion (top\_64 fwd>>bwd at 2.98x-3.29x vs bottom\_512\_in\_rank bwd>fwd at 0.744x recip / 0.792x donor).}
\label{tab:v81_fullrank_strata}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccccc}
\toprule
\textbf{Stream -- Side} & \textbf{Spectral Stratum (Ranks)} & \textbf{Dim} & \textbf{Var Expl.} & \textbf{Self-Tr} & \textbf{Unw Fwd} & \textbf{Unw Bwd} & \textbf{Unw F/B} & \textbf{E-wt Fwd / Bwd (F/B)} \\
\midrule
h\_mid -- Recip (d=3584, ker=0) & top\_64 (1..64) & 64 & 34.64\% & 1.0000 & 0.8067 & 0.9013 & 0.895$\times$ & 0.7845 / 0.8914 (0.88$\times$) \\
h\_mid -- Recip (d=3584, ker=0) & mid\_65\_256 (65..256) & 192 & 24.53\% & 1.0000 & 0.6897 & 0.8008 & 0.861$\times$ & 0.7051 / 0.8138 (0.87$\times$) \\
h\_mid -- Recip (d=3584, ker=0) & top\_256 (1..256, exact unw) & 256 & 59.17\% & 1.0000 & 0.7190 & 0.8259 & 0.870$\times$ & exact unw (64+192) \\
h\_mid -- Recip (d=3584, ker=0) & tail\_257\_3072 (257..3072) & 2816 & 40.73\% & 1.0000 & 0.3015 & 0.3179 & 0.949$\times$ & 0.4398 / 0.5270 (0.83$\times$) \\
h\_mid -- Recip (d=3584, ker=0) & bottom\_512\_in\_rank (3073..3584) & 512 & 0.11\% & 1.0000 & 0.1589 & 0.0154 & 10.316$\times$ & 0.1604 / 0.0199 (8.05$\times$) \\
h\_mid -- Recip (d=3584, ker=0) & bottom\_512 (3073..3584) & 512 & 0.11\% & 1.0000 & 0.1589 & 0.0154 & 10.316$\times$ & 0.1604 / 0.0199 (8.05$\times$) \\
h\_mid -- Donor (d=4096) & top\_64 (1..64) & 64 & 31.57\% & 0.9990 & 0.7509 & 0.8648 & 0.868$\times$ & 0.7367 / 0.8642 (0.85$\times$) \\
h\_mid -- Donor (d=4096) & mid\_65\_256 (65..256) & 192 & 20.84\% & 0.9939 & 0.6445 & 0.7816 & 0.825$\times$ & 0.6550 / 0.7902 (0.83$\times$) \\
h\_mid -- Donor (d=4096) & top\_256 (1..256, exact unw) & 256 & 52.40\% & 0.9952 & 0.6711 & 0.8024 & 0.836$\times$ & exact unw (64+192) \\
h\_mid -- Donor (d=4096) & tail\_257\_3072 (257..3072) & 2816 & 47.24\% & 0.9018 & 0.3153 & 0.3512 & 0.898$\times$ & 0.4105 / 0.5193 (0.79$\times$) \\
h\_mid -- Donor (d=4096) & bottom\_512\_in\_rank (3073..3584) & 512 & 0.30\% & 0.7809 & 0.1839 & 0.0348 & 5.282$\times$ & 0.1852 / 0.0398 (4.65$\times$) \\
h\_mid -- Donor (d=4096) & bottom\_512 (3585..4096) & 512 & 0.05\% & 0.7618 & 0.1766 & 0.0078 & 22.581$\times$ & 0.1775 / 0.0097 (18.26$\times$) \\
d\_mlp -- Recip (d=3584, ker=0) & top\_64 (1..64) & 64 & 29.65\% & 1.0000 & 0.4741 & 0.1441 & 3.291$\times$ & 0.4470 / 0.1311 (3.41$\times$) \\
d\_mlp -- Recip (d=3584, ker=0) & mid\_65\_256 (65..256) & 192 & 24.74\% & 1.0000 & 0.4316 & 0.1847 & 2.337$\times$ & 0.4362 / 0.1827 (2.39$\times$) \\
d\_mlp -- Recip (d=3584, ker=0) & top\_256 (1..256, exact unw) & 256 & 54.38\% & 1.0000 & 0.4422 & 0.1746 & 2.533$\times$ & exact unw (64+192) \\
d\_mlp -- Recip (d=3584, ker=0) & tail\_257\_3072 (257..3072) & 2816 & 45.51\% & 1.0000 & 0.3039 & 0.3105 & 0.979$\times$ & 0.3479 / 0.2477 (1.40$\times$) \\
d\_mlp -- Recip (d=3584, ker=0) & bottom\_512\_in\_rank (3073..3584) & 512 & 0.10\% & 1.0000 & 0.2842 & 0.3819 & 0.744$\times$ & 0.2846 / 0.3817 (0.75$\times$) \\
d\_mlp -- Recip (d=3584, ker=0) & bottom\_512 (3073..3584) & 512 & 0.10\% & 1.0000 & 0.2842 & 0.3819 & 0.744$\times$ & 0.2846 / 0.3817 (0.75$\times$) \\
d\_mlp -- Donor (d=4096) & top\_64 (1..64) & 64 & 27.02\% & 0.9965 & 0.3947 & 0.1326 & 2.977$\times$ & 0.3874 / 0.1253 (3.09$\times$) \\
d\_mlp -- Donor (d=4096) & mid\_65\_256 (65..256) & 192 & 20.99\% & 0.9891 & 0.3564 & 0.1679 & 2.122$\times$ & 0.3593 / 0.1657 (2.17$\times$) \\
d\_mlp -- Donor (d=4096) & top\_256 (1..256, exact unw) & 256 & 48.01\% & 0.9910 & 0.3660 & 0.1591 & 2.300$\times$ & exact unw (64+192) \\
d\_mlp -- Donor (d=4096) & tail\_257\_3072 (257..3072) & 2816 & 51.61\% & 0.9020 & 0.2983 & 0.2907 & 1.026$\times$ & 0.3062 / 0.2379 (1.29$\times$) \\
d\_mlp -- Donor (d=4096) & bottom\_512\_in\_rank (3073..3584) & 512 & 0.33\% & 0.7786 & 0.3253 & 0.4110 & 0.792$\times$ & 0.3240 / 0.4082 (0.79$\times$) \\
d\_mlp -- Donor (d=4096) & bottom\_512 (3585..4096) & 512 & 0.05\% & 0.7650 & 0.3411 & 0.4378 & 0.779$\times$ & 0.3362 / 0.4301 (0.78$\times$) \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

</details>

