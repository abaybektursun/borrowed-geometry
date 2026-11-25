# SCALEREGIME — Theory, Hypotheses, and Physics Synthesis (Living Thread)

This document is the evolving theoretical thread of `SCALEREGIME`. Every wave adds new hypotheses born from raw numbers and samples, marks refuted hypotheses `REFUTED` with their exact deciding artifact, and proposes tighter mathematical laws and mechanistic interventions.

---

## v1.0 (Pre-Wave 0, 2026-11-24) — First-Principles Geometry & Symmetry Breaking

### 1. Exact Tail-Energy Physics of Dynamic Masking and `BPR`

Let $h \in \mathbb{R}^d$ be the post-activation gated MLP vector immediately before `down_proj`, with squared norm $E_h = \|h\|_2^2$ and residual write $\Delta x = W_{\text{down}} h \in \mathbb{R}^{d_{\text{model}}}$.

For any $h \neq 0$ and Haar-random $Q \sim \text{Haar}(O(d))$, $u = Q h / \|h\|_2$ is uniform on $S^{d-1}$ regardless of the sparsity or kurtosis of $h$. Zeroing the smallest $\lfloor p d \rfloor$ coordinates of $|Q h|$ drops exact asymptotic squared $\ell_2$ energy fraction:
$$\eta_{\text{Gauss}}(p) = p - 2 \tau_p \phi(\tau_p), \qquad \tau_p = \Phi^{-1}\!\left(\frac{1+p}{2}\right)$$

| $p$ | $\tau_p$ | $\eta_{\text{Gauss}}(p)$ |
|---:|---:|---:|
| `0.50` | `0.6745` | `0.07133` |
| `0.75` | `1.1503` | `0.27639` |
| `0.85` | `1.4395` | `0.44245` |
| `0.90` | `1.6449` | `0.56071` |
| `0.921875` | `1.7617` | `0.62406` |
| `0.95` | `1.9600` | `0.72090` |
| `0.98` | `2.3263` | `0.85600` |

For any orthogonal projection mask $M$ in any orthonormal basis $Q$, $\delta_h = h - Q^\top M Q h$ satisfies $\langle \delta_h, h \rangle = \|\delta_h\|_2^2 = \eta \|h\|_2^2$ identically, decomposing into coherent shrinkage plus an orthogonal perturbation:
$$\delta_h = \eta\, h + \varepsilon_\perp, \qquad \langle \varepsilon_\perp, h \rangle = 0, \qquad \|\varepsilon_\perp\|_2^2 = \eta(1-\eta)\|h\|_2^2$$
Near a trained minimum, first-order loss terms vanish in expectation ($\mathbb{E}[g^\top \Delta x] = 0$), so:
$$\mathbb{E}_Q[\Delta\text{NLL}_{\text{rot}}] \approx \frac{1}{2}\eta_{\text{Gauss}}^2\, \Delta x^\top H_x \Delta x + \frac{1}{2}\eta_{\text{Gauss}}(1-\eta_{\text{Gauss}})\|h\|_2^2\,\frac{\text{Tr}(W_{\text{down}}^\top H_x W_{\text{down}})}{d}$$
Thus $\text{BPR}(p) = \Delta\text{NLL}_{\text{rot}}(p)/\Delta\text{NLL}_{\text{nat}}(p)$ scales between $\eta_{\text{Gauss}}/\eta_{\text{nat}}$ (isotropic curvature regime) and $(\eta_{\text{Gauss}}/\eta_{\text{nat}})^2$ (coherent shrinkage regime).

### 2. Three Confounds Separated by Exact Factorizations

1. **MoE Router-Skew vs. Within-Expert Cleanliness (`BPR_across = BPR_within × BPR_inter`):**
   Even when every expert has 100% i.i.d. Gaussian activations (zero within-expert privilege), skewed top-$K$ router weights $g_1 > \dots > g_K$ make $\tilde{h} = [g_1 h^{(e_1)}, \dots, g_K h^{(e_K)}]$ heteroscedastic. Applying full $Q_{\text{across}} \in O(K d_{\text{exp}})$ smears high-weight experts into low-weight experts, producing $\eta_{\text{across}}/\eta_{\text{nat}} = 2.05\times\text{--}4.81\times$ ($\text{BPR}_{\text{across}} \approx 4\text{--}20\times$) with zero neuron-level cleanliness.
   - **Exact factorization:** $\text{BPR}_{\text{within}} = \Delta\text{NLL}_{\text{rot-within}} / \Delta\text{NLL}_{\text{nat}}$ (block-diagonal $Q_{\text{within}} = \text{diag}(Q^{(e_1)},\dots,Q^{(e_K)})$) isolates **within-expert neuron cleanliness**; $\text{BPR}_{\text{inter}} = \Delta\text{NLL}_{\text{rot-across}} / \Delta\text{NLL}_{\text{rot-within}}$ isolates **inter-expert / router-skew privilege**.
   - **Superposition phase boundary:** Within-expert neurons beat active-matched dense neurons (`Qwen3-1.7B`) iff routing narrows each expert's conditional feature set by more than $K$: $M_{\text{eff}}(e)/M < 1/K$ (`<12.5%` for top-8 MoE).

2. **Massive-Activation Outlier Confound (`H_OUTLIER_BPR`):**
   If $m \le 16$ static corpus outlier neurons carry fraction $f_{\text{out}}$ of $\|h\|_2^2$ while the remaining $d - m$ bulk neurons are dense Gaussian noise, native masking keeps the $m$ outliers while Haar $Q$ smears them across $d$ coordinates, giving $\eta_{\text{rot}}/\eta_{\text{nat}} = (1 - f_{\text{out}})^{-1}$ ($10\times$ energy ratio at $f_{\text{out}} = 0.90$).
   - **Fix:** Static-Outlier-Protected Bulk Rotation (`BPR_bulk(p; m=16)`), keeping the top-$m$ corpus-mean-energy neuron indices unrotated and unmasked in BOTH native and rotated arms.

3. **Write-Space Low-Rank Structure vs. Overcomplete Coordinate Sparsity (`SVD top-k`):**
   At $p \ge 0.90$, kept count $k = (1-p)d_{\text{act}} < d_{\text{model}}$ for every model in the roster, so fixed SVD top-$k$ of $W_{\text{down}} = U\Sigma V^\top$ avoids the $d_{\text{act}} - d_{\text{model}}$ nullspace trap and serves as a structured operator-matched control (`CLAUDE.md` Instruments #3).

### 3. Fast Exact Orthogonal Transform (`Q_{2\Pi}`)

Dense Haar QR at $d_{\text{act}} = 25,600$ (`Qwen3-32B`) requires `2.62 GB` per layer (`168 GB` across 64 layers). Zero-padded SRHT distorts projection energy by $d / 2^{\lceil\log_2 d\rceil}$ (`0.781` at `25,600`). 1-pass signed DCT-II (`D_2 C D_1`) produces arcsine kurtosis (`1.50`) on sparse spikes and a `+43%` upward tail-energy bias (`0.8015` vs `0.5607`).

**2-pass permuted signed orthonormal DCT-II:**
$$Q_{2\Pi} = D_3 \, C \, \Pi \, D_2 \, C \, D_1$$
is exact orthogonal ($\|Q^\top Q x - x\|/\|x\| \approx 3.3 \times 10^{-7}$ in `fp32`), works for any integer $d$, requires `0.41 MB` per layer at $d=25,600$, matches Haar Gaussianization (`kurtosis = 3.006`, $\eta(0.90) = 0.5586$ on spikes and `0.5525` on Zipf), and is validated against exact QR Haar on `Qwen3-1.7B` in Wave 0.

### 4. Quadratic-Hessian Normalization for Parallel Dense vs. MoE (`C3`)

Near optimum, $\Delta\text{NLL}^{(b)} \propto \|\Delta x^{(b)}\|_2^2$, so linear norm normalization biases against the higher-norm branch. Also in `gemma-4-26B-A4B-it`, both branches pass through separate `post_feedforward_layernorm_{1,2}` before summation `h1 + h2`. Exact scale- and curvature-free readouts:
1. Within-branch $\text{BPR}^{(b)}(p)$ (norm and Hessian cancel identically).
2. Fractional Causal Loss $\text{FCL}^{(b)}(p) = \Delta\text{NLL}^{(b)}(p) / \Delta\text{NLL}^{(b)}(1.0)$.
3. Quadratic-regime equivalent shrinkage $\alpha_{\text{eq}}^{(b)}(p) = \alpha_0 \sqrt{\Delta\text{NLL}^{(b)}(p) / \Delta\text{NLL}_{\text{shrink}}^{(b)}(\alpha_0)}$ at $\alpha_0 = 0.2$ (applied after `post_feedforward_layernorm_{1,2}` at `h1` / `h2`).

### 5. Residual-Stream Bottleneck & RMSNorm Coupling (`H_DECOUPLE`)

Even when native coordinates are sparse, off-target spillover $S_{\text{off}}$ can remain high via:
- **Residual-stream packing ratio** $d_{\text{tot}}/d_{\text{model}}$ (`48.0` for `Qwen3-30B-A3B` vs `5.0` for `Qwen3-32B` — predicting `30B-A3B` could have HIGHER `BPR` yet HIGHER $S_{\text{off}}$ than `32B`!).
- **RMSNorm radial gain coupling:** $\delta u_A / u_A \approx -\delta \|x_{\ell_T}\|_2 / \|x_{\ell_T}\|_2$, creating spillover even at zero directional write-read overlap.

### 6. Living Hypothesis Registry (Pre-Wave 0)

| ID | Statement | Status | Deciding Test |
|---|---|---|---|
| `H_ROUTING` | MoE conditional routing yields higher basis privilege / lower masked loss than both active- and total-matched dense models | `OPEN` | Wave 0/1/3 (`C2`, `C3`) |
| `H_SCALE` | Native-neuron privilege scales smoothly with $\log d_{\text{tot}}$ across dense and MoE | `OPEN` | Wave 1/3 (`C2`, `C4`) |
| `H_ROTINV` | Apparent 90%+ sparsity is basis-invariant norm concentration ($\text{BPR} \approx 1$) | `OPEN` | Wave 0/1 (`C1`) |
| `H_DECOUPLE` | Static magnitude sparsity (`BPR`) decouples from causal off-target isolation ($S_{\text{off}}$) | `OPEN` | Wave 2/3 (`C5`) |
| `H_EXPERT_ONLY` | MoE `BPR` advantage is inter-expert (`BPR_inter > 1.5`), while within-expert `BPR_within <= Qwen3-1.7B` | `OPEN` | Wave 0/1 (`Q_within` vs `Q_across`) |
| `H_NEURON_CLEAN` | MoE routing narrows $M_{\text{eff}}(e)/M < 1/K$, raising `BPR_within` strictly above `Qwen3-1.7B` | `OPEN` | Wave 0/1 (`Q_within`, per-expert mask) |
| `H_OUTLIER_BPR` | $>50\%$ of excess `BPR - 1` comes from $m \le 16$ static massive-activation outliers | `OPEN` | Wave 0/1 (`BPR_bulk(0.90; 16)`) |
| `H_DEPTH_PHASE` | `BPR_bulk(l/L)` is U-shaped across depth; MoE lifts the middle-layer superposition trough | `OPEN` | Wave 0/1 (3-band masking + per-layer $\eta$) |
| `H_PLE_ABSORB` | Gemma 4 PLE (`E2B-it`, `E4B-it`) offloads static lexical features, giving negative `BPR_bulk` residuals vs `Qwen3`, while non-PLE `31B-it` matches `Qwen3` | `OPEN` | Wave 3 sealed unblind |
| `H_ROUTING_ENTROPY` | Per-token router energy entropy $\bar{H}_{\text{route}}(t)$ predicts higher $\Delta\text{NLL}_{\text{nat}}(t)$ and lower $\text{BPR}_{\text{inter}}(t)$ controlling for $\text{NLL}_0(t)$ | `OPEN` | Wave 0/1 (per-token log) |

---

## v2.0 (Post-Wave 0 Meta-Gate M0, 2026-11-25 UTC) — Four Unexpected Laws Born from Wave 0 Data

Wave 0 (`calib` split, 64 windows, 4 models: `Qwen3-1.7B`, `OLMoE-1B-7B`, `Qwen3-30B-A3B`, `Qwen3.6-35B-A3B`) + real-model `I3` calibration (`Qwen3-{0.6B, 1.7B, 4B, 8B, 14B}` + `OLMoE-1B-7B`) already refuted two naive assumptions and revealed four quantitative physical laws, pre-registered for Wave 1 (`split=confirm`, 128 windows) before unblinding:

### Law 1 — The MoE `BPR_inter` Routing Law vs. Flat Within-Expert Cleanliness (`H_EXPERT_ONLY` Leading!)
Across `1×` (dense `Qwen3-1.7B`), `8×` (`OLMoE-1B-7B`), `16×` (`Qwen3-30B-A3B`), and `32×` (`Qwen3.6-35B-A3B`, routed-only):
- **`BPR_within(0.90)`** stays flat and **LOWER** on MoEs (`3.18×`, `3.17×`, `3.64×`) than on exact active-width-matched dense `Qwen3-1.7B` (`6.42×`). Protecting top-16 static outliers (`BPR_bulk_within`) narrows all three MoEs to **`2.14×–2.65×`** vs dense `1.7B` **`5.42×`**.
- **`BPR_inter(0.90)`** scales monotonically with routing sparsity $E/K$: **`1.00× (1×) -> 1.61× (8×) -> 2.32× (16×) -> 3.93× (32×)`**, creating the entire apparent `BPR_across` advantage (`6.42× -> 5.13× -> 7.35× -> 14.29×`)!
- **Mechanism:** Top-$K$ MoE routing reduces per-token masked loss (`RelΔNLL`: `29.5% -> 11.8% -> 7.8% -> 6.9% R+S`) and increases write-space rank (`r_eff/d`: `0.190 -> 0.273 -> 0.279`), **NOT** by making individual neurons inside each expert cleaner than dense neurons, but by concentrating token energy across a subset of active experts (`BPR_inter`) and lowering per-layer perturbation sensitivity!

### Law 2 — Iso-Energy Curvature Factorization & Middle-Layer Anti-Privilege (`FPR_mid < 1`, `BPR_mid < 1`!)
Factorize $\text{BPR}(p) = (\eta_{\text{Gauss}}(p)/\eta_{\text{nat}}(p)) \times \text{FPR}(p)$, where $\text{FPR}$ is the **Functional Privilege Ratio** (loss per unit dropped squared energy in the rotated basis divided by loss per unit dropped squared energy in the native tail).
- In the **middle third (`L16–31`) of `Qwen3-30B-A3B`**, native masking drops `eta_nat = 0.1503` vs Haar `0.5607` (**`3.73×` geometric sparsity**), yet random orthogonal rotation causes **LESS** loss (`+0.0953` within, `+0.0990` across) than native magnitude masking (`+0.1085` nats): **`BPR_mid_within = 0.88 [0.72, 1.04]`**, **`BPR_mid_across = 0.91 [0.69, 1.14]`**, **`FPR_mid = 0.24`**!!
- **Physical meaning:** In the middle compositional layers, the low-magnitude 90% native tail carries **`~4.2×` higher loss curvature per unit squared energy** than an isotropic random basis, while all positive basis privilege lives in the early (`BPR_across = 110×`, `FPR = 4.8`) and late (`BPR_across = 10.0×`) thirds!
- **New falsifiable prediction (`H_MID_ANTI`) for Wave 1 & Wave 3:** On the confirmatory `test` split, `FPR_mid < 0.50` holds across the dense and MoE ladders, `BPR_mid` is strictly lower than `min(BPR_early, BPR_late)` on ≥6/8 discovery models, and `BPR_mid <= 1.25` persists on deep MoEs (`30B-A3B`, `35B-A3B`, and sealed `gemma-4-26B-A4B-it` MoE branch).

### Law 3 — Dense Radial-Shrinkage Dominance & SVD-vs-Native Flip (`H_RADIAL_FLIP`)
- On dense `Qwen3-1.7B` (`p=0.90`), `isotropic_shrink_matched` (`+0.451` nats) matches `rand_energy_matched` (`+0.445`) and causes **`2.2×` LESS loss** than `native_global` (`+0.984`) at identical `||δh||_2^2`, AND `svd_within` (`+0.827`) **beats** native (`0.85×`).
- On MoE `OLMoE-1B-7B`, **both flip**: native (`+0.363`) beats `isotropic_shrink_matched` (`+0.423`, `1.17×`) AND beats `svd_within` (`+0.707`, `1.97×`)! On `Qwen3-30B-A3B`, native beats `svd_within` (`1.77×`) while `rand_energy_matched` (`+0.130`) still beats native (`+0.208`).
- **Physical mechanism:** Removing `||δh||_2^2` radially `(1 - α) h` is partially absorbed by the next layer's RMSNorm; zeroing the small-magnitude native tail introduces an **orthogonal directional perturbation** that RMSNorm cannot cancel, which dominates in low-rank narrow dense MLPs (`r_eff/d = 0.190`) where fixed SVD captures the low-rank write subspace better than individual coordinates!
- **Prediction for Wave 1:** Test whether `svd_within / native` crosses from `< 1.0` to `> 1.0` as dense width scales `0.6B -> 32B` (or stays `< 1.0` across ALL dense models while staying `> 1.5` across ALL MoE models!).

### Law 4 — Shared-Expert Scaffold Concentration & Residual-Width Spillover Collapse
- On `Qwen3.6-35B-A3B`, masking `R+S` triples masked loss (`6.93%` vs `2.23%`) and multiplies rotated loss **`7.0×`** (`+1.315` vs `+0.189` nats): **86% of the rotated basis-privilege loss sits in the single 512-dim shared dense expert**, confirming it acts as the massive-activation / dense scaffold while routed experts carry low within-expert `BPR_within` (`3.64×`).
- Across `Qwen3` dense `I3` (`0.6B -> 14B`), causal spillover `S_off` and RMSNorm radial shift `δ||x||/||x||` collapse cleanly with residual width `d_model` (`0.0168` at `d=2048` -> `0.0057` at `d=5120`, and `0.0051` on `OLMoE`), supporting the residual-stream packing law (`THEORY_SYNTHESIS.md` §5) and setting up a sharp Wave 2 test: does `Qwen3-30B-A3B` (`d=2048, d_tot/d=48.0`) show **HIGHER** `S_off` than `Qwen3-32B` (`d=5120, d_tot/d=5.0`) despite lower `RelΔNLL`?!


---

## v3.0 (Post-Wave 1 Meta-Gate M1, Pre-Unblind `scaleregime-pred-gemma4`, 2026-11-25 UTC)

All 11 Wave 1 confirmatory discovery models (`Qwen3-{0.6B, 1.7B, 4B, 4B-Base, 8B, 14B, 32B, 30B-A3B, 30B-A3B-Base}`, `Qwen3.6-35B-A3B`, `OLMoE-1B-7B`) + 7 Wave 4 angular-vs-radial dissections (`0.6B–14B`, `4B-Base`, `OLMoE`) have completed on the 128 sealed confirmatory windows. Four major theoretical refinements emerge BEFORE unblinding `Gemma 4`:

### Law 5 — The `16×` Dense-vs-MoE Subspace Split & Write-Rank Inversion (`r_eff/d` + `SVD/Nat`)
- **Dense models are low-rank write-subspace-dominated:** Across `Qwen3-0.6B -> 14B`, fractional write-space effective rank `r_eff / d_model` shrinks monotonically (`0.239 -> 0.204 -> 0.187 -> 0.141 -> 0.136`, and `0.182` at `32B`), while fixed static SVD of `W_down` **beats** dynamic per-token native neuron selection on EVERY SINGLE dense model (`0.93× -> 0.86× -> 0.49× -> 0.67× -> 0.68× -> 0.11×` on `Qwen3-32B`!). At `Qwen3-32B`, keeping the top `2,560` fixed singular vectors (`50%` of `d_model = 5,120`) produces `RelΔNLL = 3.2%` (`9×` better than native `29.1%`, and `2.6×` better than `Qwen3-30B-A3B`'s native `8.3%`).
- **MoEs are coordinate- and expert-dominated:** MoEs have `2.2–2.7×` higher fractional write rank (`r_eff / d_model = 0.300` on `30B-A3B`, `0.337` on `30B-A3B-Base`, `0.372` on `OLMoE-1B-7B`), and fixed per-expert SVD **loses** to native neurons by nearly `2×` (`SVD/Nat = 1.77×` on `30B-A3B`, `2.01×` on `OLMoE`) — a **`16×` architectural separation** between matched-total-parameter `Qwen3-32B` (`0.11×`) and `Qwen3-30B-A3B` (`1.77×`)!
- **Simultaneous refutation of BOTH naive `C2` camps (`H_ROUTING` and `H_SCALE`):**
  - `H_ROUTING` is **REFUTED** on within-expert basis privilege (`BPR_bulk_within` is `2–4×` LOWER on MoEs `1.71–2.15×` than on dense models `3.60–8.22×`, including total-matched `32B = 3.78×` and active-matched `1.7B = 5.88×`) and on I2 linear readout (`32B` `NCR16 = 1.252, ΔAUROC = +0.093` beats `30B-A3B` `1.023, +0.056` and every other model, explaining Shone & Dunlap's Nov 2026 dense `Qwen3-32B` neuron readability!).
  - `H_SCALE` is **REFUTED** on raw native `RelΔNLL(0.90)` because dense `Qwen3-32B` (`0.291`) jumps sharply above `14B` (`0.137`) and loses `3.5×` to `30B-A3B` (`0.083`).
  - `H_EXPERT_ONLY` is **CONFIRMED**: `BPR_inter` scales strictly monotonically with routing ratio $E/K$: **`1.00 (1×) -> 1.65 (8×) -> 2.28 (16×) -> 4.09 (32×)`**, while `BPR_within` stays flat/lower (`2.71–3.22×`).

### Law 6 — Depth-Compounding Angular Distortion (`d/L` Flips Sign Under All-Layer Pruning)
- Adding `ln(d/L)` (Model B) raises C4 log-space $R^2$ from `0.790` -> **`0.918`** and cuts `Qwen3-32B`'s log-residual from `+0.404` -> `+0.082`, with `β3(ln d/L) = -0.805` (wider/shallower `14B` `d/L=128` has lower all-layer loss than deeper `32B` `L=64, d/L=80`!).
- **Causal proof from Wave 4 W4-A (`7/7` unanimous across `0.6B–14B`, `4B-Base`, `OLMoE`):** Removing 100% of radial norm loss from native masking (`band_mid_rescaled_native`) leaves **`89–107%`** of middle-band loss intact, while removing 100% of angular distortion at identical $\|\delta h\|_2^2$ (`band_mid_iso_shrink`) slashes middle-band loss to **`0.30×–0.82×`**. All-layer native pruning fails primarily by compounding **write-space angular distortion** across sequential layers; `U`-shaped depth privilege holds on **`11 / 11` (`100%`)** of discovery models (`BPR_mid = 1.00–2.11` vs early/late `3.1–∞`), and shifting just `±3–6%` of the exact same 90% pruning budget from early/late to mid (`W4-B mild 93-84-93`) monotonically improves dense NLL with scale (`+6.9%` at `1.7B` -> `-2.7%` at `4B` -> `-6.0%` at `4B-Base` -> `-10.5%` at `8B` -> `-15.4%` at `14B`), while reversing it (`80-95-80`) destroys loss by `+14.6%` to **`+251.7%`**.

### Zero-Parameter Blind Predictions Committed for Sealed `Gemma 4` (`scaleregime-pred-gemma4`, BEFORE Unblinding)
1. **C4 Primary (`c4_predictions.json`, Model A `n=7` / Model B `+ ln(d/L)`):**
   - `gemma-4-E2B-it`: `0.2721 [0.1047, 0.7073]` (Model B: `0.4256`)
   - `gemma-4-E4B-it`: `0.2666 [0.1026, 0.6930]` (Model B: `0.3272`)
   - `gemma-4-26B-A4B-it` (MoE): `0.0853 [0.0244, 0.2981]` (Model B: `0.0438`; Dense branch: `0.4597` / `0.2235`)
   - `gemma-4-31B-it`: `0.2064 [0.0733, 0.5813]` (Model B: `0.2438`)
2. **`P_GEMMA_RADIAL_INV` (Zero-Parameter Architectural Prediction):** Because `Gemma 4` places `post_feedforward_layernorm` (`RMSNorm`) immediately after every MLP/MoE write, pure radial shrinkage (`isotropic_shrink_matched_p0.9`) MUST yield **`|ΔNLL| < 5e-3` nats (`Iso/Nat ≈ 0.00`)** on ALL 4 `Gemma 4` models (unlike `Qwen3`'s `0.11×–0.90×`)!
3. **`P_GEMMA_C3_SPLIT` (Within-Layer Parallel Dense vs MoE in `gemma-4-26B-A4B-it`):** Inside the exact same 30 layers on identical tokens, the MoE branch (`128×704`, top-8, `16×`) will show **`BPR_inter > 1.50`**, **LOWER `FCL`/`α_eq`** (less relative damage at 90% native pruning), **HIGHER `SVD/Nat` (`> 1.2×`)** than the co-located `2112`-dim Dense branch (`SVD/Nat < 1.0×`), and **`BPR_within` NOT exceeding the Dense branch** (`H_EXPERT_ONLY`)!
4. **`P_GEMMA_MID_LOW`:** `BPR_mid < min(BPR_early, BPR_late)` holds across `Gemma 4` (`E2B-it`, `E4B-it`, `31B-it`).
5. **`P_GEMMA_PLE` (`H_PLE_ABSORB`):** PLE models (`E2B-it`, `E4B-it`) show negative `BPR_bulk` residuals relative to Model C (`5.24`, `5.29`), while non-PLE `31B-it` matches Model C (`5.82`) more closely.

---

## 7. v4.0 Final Post-Unblinding Synthesis (Wave 3 Sealed `Gemma 4` + Wave 4 Audited Closeout, 2026-11-25)

Unblinding all four sealed `Gemma 4` models (`E2B-it`, `E4B-it`, `26B-A4B-it`, `31B-it`) and auditing all 51 runs (`w0..w4`) cleanly separated **universal architectural laws** from **family-specific or post-training-specific effects**:

### What Held Across Both Model Families (`Qwen3`/`OLMoE` + Sealed `Gemma 4`)

1. **Basis Privilege Beyond Massive Outliers (`C1`, `H_ROTINV` REFUTED, `H_OUTLIER_BPR` REFUTED):**
   - Native MLP coordinates beat random orthogonal rotations (`BPR_bulk(0.90; 16) > 1.50`, lower 95% CI `> 1.50`) on **14/15** models (`3.60–8.22×` Qwen3 Dense, `1.71–2.15×` Qwen3/OLMoE MoEs, `4.54×` E2B, `7.15×` E4B, `2.72×` 31B), surviving post-SE (`layers 4..L-1`). On `gemma-4-26B-A4B-it` MoE, raw `BPR` is sign-inverted because native `p=0.90` *improves* loss (`-0.495` nats), yet rotated coordinates still degrade loss by `+2.700` nats (`+3.196` nats raw advantage of native over rotated).
   - Held-out domain linear probes (`I2`, `12/12` `G_POS_I2` PASS) confirm native top-16 dominance in both families, peaking on the two largest dense models (`Qwen3-32B`: `NCR=1.252, ΔAUROC=+0.0934`; `gemma-4-31B-it`: `NCR=1.245, ΔAUROC=+0.0851`).
2. **Exact Architectural Factorization of Routing vs. Scale (`C2`, `H_EXPERT_ONLY` CONFIRMED):**
   - MoE routing lowers raw `RelΔNLL(0.90)` sharply (`30B-A3B = 0.083` vs `1.7B = 0.334` and `32B = 0.291`; `35B-A3B = 0.036 R / 0.074 R+S`), **exclusively via inter-expert router skew (`BPR_inter`: `1.00 -> 1.65 -> 2.28 -> 4.09`)**, NOT via cleaner individual experts (`BPR_within` is `2–4×` *lower* on MoEs `2.71–3.22` than on dense `1.7B = 6.61` or `14B = 10.74`).
   - Both families exhibit a sharp **deep-dense `SVD << Native` phase transition**: at `60–64` layers, fixed right-singular truncation (`svd_within`) outperforms dynamic native magnitude pruning on BOTH `Qwen3-32B` (`SVD/Nat = 0.11×`, `ΔNLL +0.069` vs `+0.648`) AND `gemma-4-31B-it` (`ΔNLL -1.008` vs `+3.464`), whereas MoEs remain native-superior (`SVD/Nat = 1.77×` on `30B-A3B`, `2.01×` on `OLMoE`, `3.52×` on `26B-A4B` combined).
3. **Zero-Parameter Post-FFN Radial Invariance Law (`P_GEMMA_RADIAL_INV` CONFIRMED 4/4):**
   - Predicted strictly from module-graph inspection BEFORE downloading any `Gemma 4` weights: because `Gemma 4` places `post_feedforward_layernorm` (`_1`/`_2`/combined) immediately after `down_proj`, pure radial norm shrinkage (`isotropic_shrink_matched_p0.9`) is neutralized up to RMSNorm `eps` (`Iso/Nat = -0.00045` E2B, `-0.00067` E4B, `-0.00096` 31B, `-0.00793` 26B combined), compared to `0.11×–0.96×` on pre-norm `Qwen3`/`OLMoE`.
   - Wave 4-A confirms across **14/14** runs (`Qwen3`, `OLMoE`, `Gemma 4`) that **angular distortion** (write-vector direction error), not radial shrinkage, drives middle-band masking loss (`rescaled_native / native ∈ [0.89, 1.07]`).
4. **Sparsity vs. Causal Isolation Decoupling (`C5`, `H_DECOUPLE` CONFIRMED) + Two-Factor Spillover Law:**
   - Static `BPR_bulk` does NOT predict causal isolation `-S_off` (`Spearman ρ = -0.107` to `+0.371`, far below `0.70`).
   - Across models, wider residual streams (`d_model`) suppress spillover (`Qwen3` `0.6B -> 32B`: `S_off` drops `7.5×` from `0.0168 -> 0.0023`; `30B-A3B` at `d=2048` has `2.5×` higher `S_off` than `32B` at `d=5120`).
   - **New within-layer discovery (`C3` `I3`):** Holding `d_model = 2816` strictly fixed inside `gemma-4-26B-A4B-it`, the parallel MoE branch (`128×704`) achieves **`2.86×` lower `S_off` (`0.0391` vs `0.1120`) and `2.65×` lower `dS_off` (`0.0098` vs `0.0260`)** than its co-located narrow dense branch (`2112`). Thus causal spillover obeys a **two-factor geometric law**: residual-stream width `d_model` sets the cross-model floor, while conditional routing lowers spillover *at fixed `d_model`*.

### What Was Refuted or Revised by Sealed Unblinding (Killed Hypotheses)

1. **Cross-Family Power-Law Extrapolation (`C4` Model A/B OOS `R² > 0.75`) — REFUTED:**
   - While 3/3 dense sealed targets (`E2B`, `E4B`, `31B`) and `26B Dense` landed inside Model A's 95% PIs, out-of-sample `R²_log = -0.709` (`n=3` dense, `ρ = -1.000`; `n=4` incl. MoE `R²_lin = +0.033`).
   - **Physical cause:** Two unmodeled architectural/post-training forces invert the `Gemma 4` ordering relative to `Qwen3`: (a) `gemma-4-31B-it` (`L=60`) exhibits the same large-dense depth-compounding jump (`RelΔ = 0.434`) as `Qwen3-32B` (`L=64, 0.291`), and (b) `Gemma 4 -it` post-training creates severe raw-WikiText overconfidence (`NLL_0 = 4.40–9.86`, `high_loss` tokens at `47–50` nats), causing moderate pruning (`p=0.50–0.75` on `E2B`/`E4B`, `p=0.90` on `26B MoE`) to **denoise overconfident logits (`ΔNLL < 0`)**.
2. **`H_PLE_ABSORB` (PLE Negative `BPR_bulk` Residual) — REFUTED:**
   - `E4B-it` (`PLE=256`) showed a **positive** `BPR_bulk` log-residual (`+0.302`, `BPR_bulk = 7.15`), while non-PLE `31B-it` showed a **large negative** log-residual (`-0.763`, `BPR_bulk = 2.72`). PLE did reduce early-band `BPR` on `E4B` (`1.95` vs mid `5.76`), and `Gemma 4` `r_eff/d` (`0.0030–0.0149`) collapsed `15–50×` below `Qwen3` due to concentrated static write spikes (`stat16 = 23–45%`) prior to `post_feedforward_layernorm`.
3. **Strict `H_MID_ANTI` (`FPR_mid < 0.50`) & `P_W4B_WIN` (`>=20%` Adaptive Pruning Gain) — REFUTED on Frozen Thresholds:**
   - The U-shaped middle-layer trough holds on `11/11` `Qwen3`/`OLMoE` models and `gemma-4-31B-it` (reversing the schedule `80/95/80` degrades loss on `11/14` models by up to `+438%`), **but** `FPR_mid < 0.50` holds on only `4/9` discovery models (`1/6` PASS dense) and fails on `E4B`. In W4-B, exact-budget depth-adaptive schedules only beat the frozen `20%` bar on `gemma-4-E2B-it bell` (`-27.7%`; `Qwen3` peaks at `-15.4%` on `14B`, hurts `0.6B/1.7B/32B`, and is null on `30B-A3B`).
4. **`H_ROUTING_ENTROPY` (Per-Token Router Entropy Coupling) — REFUTED:**
   - Across all 6 MoE runs, partial Spearman `|ρ(H_route, log BPR_inter | NLL_0)| = 0.002–0.111 < 0.15`. Inter-expert privilege is governed by static/structural expert-norm skew rather than token-by-token router entropy fluctuations.
5. **Parallel `C3` Sub-Predictions (`P_GEMMA_C3_SPLIT`):**
   - Inside `gemma-4-26B-A4B-it`, the dense branch (`h1_norm² = 601,301`) carries `3.43×` the post-norm output energy of the MoE branch (`175,160`) and `1.92×` the full-ablation loss (`+18.40` vs `+9.58` nats). While MoE had lower `FCL` (`-0.052` vs `+0.190`) and lower `S_off` (`0.0391` vs `0.1120`), `BPR_inter` was `0.56` (`< 1.50`) and dense `SVD/Nat` was `1.37×` (`> 1.0`), refuting those two sub-predictions.
