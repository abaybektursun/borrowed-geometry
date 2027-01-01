# V7 Irrefutable Findings Program — Battle-Tested Experimental Plan (Post-Gate 0 Revision)

**Frame:** Forget papers and venues — every experiment below is designed to produce **airtight, scoped, irrefutable empirical findings** with explicit falsification matrices, pre-committed seeds, pure-`fp32`/`fp64` measurement (`allow_tf32=False`), and zero silent failure modes.  
**Gate 0 Audit Status:** Revised to resolve **all 13 Codex P0 blockers** ([v7_gate0_codex.md](file:///Users/abaybektursun/.gemini/antigravity-cli/brain/cbebb8f0-8557-45a4-95ba-96370588a0f8/scratch/v7_gate0_codex.md)) and **all 18 Claude Code P0 blockers** ([v7_gate0_claude.md](file:///Users/abaybektursun/.gemini/antigravity-cli/brain/cbebb8f0-8557-45a4-95ba-96370588a0f8/scratch/v7_gate0_claude.md)) before writing a single line of code.

---

## Priority Ranking & Program Architecture

| Priority | Suite | Core Empirical Question | Key Gate-0 Upgrades Locked In | Est. GPU-hrs (1× 80/96GB) |
|---|---|---|---|---:|
| **1 (Run First)** | **Kill-Test C** *(Full-Dose Localization, DARE & On-Policy Write on `OLMo-2` GSM8K)* | At full residual-write dose (`0.10212`), can any sparse/localized MLP subset or DARE match `Full-MLP Weight Swap` (`80.34%` / `72.0%` margin), and what is the behavior of `Non-MLP_only`? | Exact original batch order (`bs=64`, left-pad, `n=64` parity gate); `Zone-1/2` dose curve (`1×, 1.5×, 2×, full`) + **`Full-MLP` over-scale damage control**; matched unfiltered eligibility; canonical `DARE_weight_7.8` + write-matched `DARE_weight_wmatch` + `Static_Rand_Neuron_7.8` (**3 pre-committed seeds each**); true BF16-delivered post-norm on-policy replay audit; screen strictly on disjoint `dev` (never `kl=[0:128]`). | **~3.5–4.5 hr** (`~$5–$9` spot) |
| **2 (Run Second)** | **Kill-Test B** *(Mechanism of `<1.0×` Matched-Write Curvature + Cross-Family Dense & MoE)* | Why do converged dense 7B MLPs drop strictly `<1.0×` (`0.65–0.69×`) under residual-write matching while `OLMoE` stays `1.07–1.20×`, and does this hold on `Qwen2.5-7B` & `Qwen1.5-MoE-A2.7B`? | **Deleted invalid `OLMo-3` `1.003×` PerTok**; true quadratic check via **$\alpha \in \{0.05, 0.10, 0.25\}$ halving plateau** + single-token/token-sign cross-token coherence check; fixed-across-tokens + per-token isotropic controls; post-norm radial injection on OLMo; **active-coordinate sparsity `q_active` on `Qwen1.5-MoE`** (fixing the `93.33% > 92.2%` zero-ablation fatal trap!) + hard fail on `E_write == 0`. | **~3.0–4.0 hr** (`~$4–$8` spot) |
| **3 (Run Third)** | **Kill-Test A** *(Why RL vs. SFT Fisher Geometry Diverges + Cross-Family `Qwen2.5` / `Llama-3.1`)* | Does the `1,870×` RL/SFT `R_off` gap and `+0.13 vs -0.30` diagonal Fisher sign flip arise from step size, on-policy data, advantage weighting, or Adam preconditioning — and does it replicate outside OLMo? | **Split cleanly into A-CrossFamily (zero training, `~3 hr`) + A-Controlled (same-harness, `~8–10 hr`)**; deleted false "SGD stays positive" deduction (SGD also converges to $F^{-1}g$); added **pure score-noise null** (`top_p=1` unfiltered Base rollouts where $\mathbb{E}[\nabla \log p]=0$); prompt-reweighted correct on-policy vs. correct off-policy; **same-buffer NLL vs. Pos-Weighted vs. Signed-GRPO + live GRPO**; dual fixed-token-budget & matched-radius (`fp32` primary + `bf16` shadow) reporting with 2 LRs & 3 seeds; fixed Qwen/Llama EOS, probe layers, `Model D` dtype, and `_pre_mlp_norm`. | **A-CrossFam: ~3 hr** (`~$4–$6`)<br>**A-Controlled: ~8–10 hr** (`~$12–$20`) |

---

## Suite 1 — Kill-Test C: Full-Dose Localization, DARE & On-Policy Write (`OLMo-2-1124-7B SFT → Instruct`, GSM8K)

### C.1 Locked Hygiene & Split Rules (Fixing Gate 0 P0s C1–C5, Codex #10–#13)
1. **Zero batch-order drift:** Keep exact V6 dataset order and `bs=64` left-padded `bf16` batch composition (`v6_exp2` line 1089) so existing `n=1,287` Stage 2A shards remain 100% paired and comparable. Verify **full first batch (`n=64`)** bit-exact token parity against saved `full_mlp_weight_swap` (`0/64` diffs).
2. **Prospective screening strictly on disjoint `dev` (`n=32`, `[1287:1319]`):** NEVER use `kl=[0:128]` (which overlaps `pass=[0:1287]`) to select or prune arms. Use `n_dev=32` only for scale calibration + catastrophic-collapse check (`cap_hit > 15%` or `repetition_loop > 25%` or `KL_dev > 2× KL_dev(SFT)` on identical `dev` tokens); log `n_kl=128` strictly as a descriptive post-hoc diagnostic.
3. **Matched eligibility across arms:** Run `Zone-1` and `Zone-2` **unfiltered** (`Policy-2`, matching `Full-MLP Swap` and `DARE` which edit every token), AND include one `sym_excl` sensitivity check on `dev`/`kl` to bridge cleanly to V6.
4. **Live-mask calibration & RMSNorm infeasibility handling:** Calibrate scales directly under **live masks** (not frozen clean-parent masks!) using `solve_scale_nonmonotone` on `dev`, checking held-out per-layer write ratio `[0.97, 1.03]` (including overshoot). Any layer where RMSNorm hits its sphere ceiling (`no_bracket_in_search`) is stamped `dose_infeasible_unresolved` — never silently saturated or used to claim "irreducibly distributed."

### C.2 Arms & Controls (Exact Pre-Committed Design)
| Arm | Specification | Seeds / Dose | What It Tests |
|---|---|---|---|
| **0. `Full-MLP Weight Swap`** | Existing `n=1,287` shard (`80.34%` Tier-2 / `72.0%` margin) + `n=64` parity replay | `1.0×` | Reference full-dose target (`write = 0.10212`). |
| **1. `Non-MLP_only`** | Exhaustive complement of MLP weights (all attention + norms + embeddings + `lm_head` / final norm, respecting tied aliases), keeping SFT MLPs | `1.0×` (`n=1,287`) | Tests 2×2 behavioral additivity vs. redundancy (`SFT`, `MLP-only`, `Non-MLP-only`, `Instruct`). |
| **2. `DARE_weight_7.8` (canonical)** | Exact Yu et al. (`2311.03099`): entrywise i.i.d. $\text{Bern}(0.078)$ on `32×3` MLP $\Delta W$, scaled by $1/0.078$ in `fp32` → `bf16` (note: $\|\Delta W'\|_F \approx 3.58\times$) | **3 pre-committed seeds** (`n=1,287` seed 0; `n=256` fixed random index set [pre-selected before any sorting] for seeds 1–2, or all 3 at `n=1,287` if `<18 min/seed`) | Canonical parameter-retention baseline (tests parameter redundancy, distinct from write-matched localization). |
| **3. `DARE_weight_7.8_wmatch`** | Same `DARE_weight_7.8` mask, rescaled per layer to match `Full-MLP` post-RMSNorm write (`[0.97, 1.03]`) | **3 pre-committed seeds** | Fair write-matched comparison against `Full-MLP` and `Zone-1/2_full_dose`. |
| **4. `Static_Rand_Neuron_7.8`** | Static random `7.8%` neuron mask (`859/11,008`/layer) in additive post-SwiGLU output space, calibrated per layer to `Full-MLP` write | **3 pre-committed seeds** | Separates static neuron-subset sufficiency from dynamic `Zone-1` selection and elementwise `DARE_weight`. |
| **5. `Zone-1` Dose Curve + Full-Dose** | Dynamic `top 7.8%` (unfiltered, live mask) at `s ∈ {1.0×, 1.5×, 2.0×, full_write_match}` (`n_dev=32` curve + `n=1,287` for `full_write_match` & best non-collapsed intermediate) | `1` deterministic arm | Tests whether scaling `Zone-1` to full write recovers `Full-MLP` or degrades. |
| **6. `Zone-2` Full-Dose** | Dynamic `bottom 92.2%` (unfiltered, live mask), calibrated per layer to `Full-MLP` write (`s_l ≈ 1.19–1.45×`) | `1` deterministic arm (`n=1,287`) | Symmetry test: does the `92.2%` bulk alone recover `Full-MLP` at matched full write? |
| **7. `Full-MLP` Over-Scale Damage Control** | `Full-MLP` scaled by `{1.5×, 2.0×, 2.7×}` in the exact same post-SwiGLU hook path (`n_dev=32` + `n=256` fixed random subset) | Damage control | **Critical Gate 0 addition:** separates *RMSNorm/over-scaling damage* from *missing donor signal* if `Zone-1_full_dose` collapses! |

### C.3 True BF16-Delivered On-Policy Replay Audit & Pre-Registered 4-Tier Parser
- **Replay audit (`~1.5 min/arm` across ALL new AND all 7 existing Stage 2A shards):** Single prefill pass over `(prompt + arm_gen)` strictly on completion-predicting positions `[p-1 : p+g-1]` (excluding post-EOS pads), logging: (a) **actual BF16-cast post-RMSNorm output delivered to the residual stream** (fixing V6 line 2407 pre-cast logging!) alongside ideal FP32 write; (b) per-layer and per-problem write distributions (`median, IQR, p95`); (c) **local same-input counterfactual direction cosine** $\cos(\delta y_{\text{arm}}(x_{\text{arm}}), \delta y_{\text{full}}(x_{\text{arm}}))$ (explicitly descriptive, undefined on `sft_parent`). Gate replay fidelity on `n=16` long/near-threshold prompts checking **per-layer vector norms, live mask Jaccard `> 0.999`, and logit agreement**, not just aggregate `<1%`.
- **Pre-registered 4-Tier Parser & Decision Matrix:** Score all new & existing shards identically under `tier1_strict_anchored`, `tier2_inline_primary` *(note: explicitly mark comparisons against existing V6 shards as exploratory since `tier2` was designed after inspecting V6)*, `tier3_boxed_hash_inline`, and `tier4_last_number_sensitivity`.
  - **Pre-registered decision rules (Holm-corrected over focal contrasts, equivalence margin `±3.0 pp`):**
    - **Full-dose localized sufficiency:** `Arm − SFT > 0` ($p_{\text{Holm}} < 0.05$) AND `90% CI(Arm − Full-MLP) ⊆ [-3.0, +3.0] pp` with valid write match (`[0.97, 1.03]`).
    - **Full-dose localized failure (scope-limited to tested subsets):** `Full-MLP − Arm > 3.0 pp` ($p_{\text{Holm}} < 0.05$) while `Full-MLP` over-scale damage control remains intact (ruling out generic scaling blowup) AND write match is valid.
    - **Dose-infeasible / off-manifold / inconclusive:** RMSNorm saturation (`no_bracket`), scaling-damage collapse mirrored by `Full-MLP` over-scale, or CI straddling both `0` and `-3.0 pp`.

---

## Suite 2 — Kill-Test B: Mechanism of `<1.0×` Matched-Write Curvature + Cross-Family Dense & MoE

### B.1 Locked Gate-0 Corrections (Fixing Codex #6–#9, Claude B1–B6)
1. **Removed invalid `OLMo-3` `1.003×` PerTok aggregate:** Only valid `L28 = 1.042` exists for `OLMo-3` `cond_mean PerTok`; never cite or rank hypotheses using `1.003×`.
2. **True quadratic verification + cross-token coherence check:** Run $\alpha \in \{0.05, 0.10, 0.25, 0.50, 1.00\}$ and require `KL / α^2` to plateau within `±5%` across `0.05 → 0.10` before interpreting ratios as quadratic curvature. Add **random per-token sign flips** ($\epsilon_t \in \{\pm 1\}$ applied to $\delta \tilde{y}_t$) AND **single-token perturbations** (`32` sampled positions) to measure exact cross-token Hessian coupling $\sum_{t \ne s} \delta_t^\top F_{ts} \delta_s$ separately from same-token curvature! Report the algebraic split $R_{\text{global}} = (R_{\text{global}}/R_{\text{PerTok}}) \times R_{\text{PerTok}}$ strictly **per layer (RoM)**, not on pooled `MoL`.
3. **Cleanly identified diagnostic controls (all injected at exact post-norm residual-stream site, matched per-token to $\|\delta \tilde{y}_t^{\text{nat}}\|_2$):**
   - `ctrl_iso_pertok`: independent $\hat{u}_t \sim \text{Unif}(S^{d-1})$ per token (zero cross-token coherence).
   - `ctrl_iso_shared`: **one fixed $\hat{u} \sim \text{Unif}(S^{d-1})$ shared across all tokens** (controls for cross-token coherence of `nat`/`rot`!).
   - `ctrl_Wdown_pushforward`: normalized $W_{\text{down}} g_t$ ($g_t \sim \mathcal{N}(0, I_{d_{\text{mlp}}})$), explicitly distinguished from uniform subspace sampling.
   - `ctrl_rad_resid` & `ctrl_rad_mlp_post`: architecture-aware radial axes — residual stream $\hat{x}_t$ (and LayerNorm mean direction $\mathbf{1}/\sqrt{d}$ on Pre-LN Pythia) AND post-norm MLP write $\hat{\tilde{y}}_t$ injected **after** Post-RMSNorm on OLMo (never pre-RMSNorm where RMSNorm cancels radial shifts!).
   - `ctrl_tan`: rank-aware orthogonal projector onto the complement of $\text{span}(\hat{x}_t, \hat{\tilde{y}}_t)$ (flagging and excluding tokens with projected norm `< 1e-4` before renormalization).
   - `sign_flip` ($\text{KL}(+\delta\tilde{y}) / \text{KL}(-\delta\tilde{y})$ at $\alpha \in \{0.10, 1.00\}$): strictly a **finite-dose odd-term diagnostic** (plus polarization $\frac{1}{2}[\text{KL}(u+v)-\text{KL}(u)-\text{KL}(v)]$ to measure bulk–tail cross-terms directly!).
   - `direct_logit_lens`: explicitly labeled a direct-readout surrogate (omits suffix Jacobian).
   - Complete verdict table covering **all 6 orderings** of $(\kappa_{\text{nat}}, \kappa_{\text{rot}}, \kappa_{\text{iso}})$, including mixed/unresolved outcomes.
4. **Fatal `Qwen1.5-MoE-A2.7B` zero-ablation fix:** Because `top-4 / 60` produces **`93.33%` structural zeros > `92.2%`**, global bottom-`92.2%` native ablation on `Qwen1.5-MoE` zeroes **0 active coordinates** (`E_write = 0`, `KL = 0`, triggering a silent `0.0` ratio in V6 line 5042!).
   - **Mandatory fix:** Define sparsity strictly over **routed-active coordinates** (`q_active = 0.922` for both `IE` and active-support `LW`, PLUS optional global `q_global = 0.980` which touches `~70%` of active coords as a secondary router-denominator check) AND **fail loudly (`raise ValueError`) whenever native `E_write <= 1e-12` or `KL_nat <= 1e-12`!**
   - **Clean `LW_kron` & `shared_expert` engineering:** Verify interleaved Kronecker-Rademacher $U = (Q_E^{(2)} \otimes Q_d^{(2)}) D_2 (Q_E^{(1)} \otimes Q_d^{(1)}) D_1 \in O(84{,}480)$ (`K=3`) directly for orthogonality (`<1e-6`) and Gaussian-like coordinate kurtosis at `(60, 1408)` AND on small exact-Haar benchmarks; calibrate experts on `≥32,768` tokens requiring `min_tokens_per_expert ≥ 200` (excluding under-populated experts rather than falling back to zero mean); apply `sigmoid(shared_expert_gate(x))` exactly once before adding to residual stream; explicitly define "frozen other branch" in 4L as **unchanged weights (live recompute at perturbed input)** + 1L exact single-layer isolation; frame Routed vs. Shared as a **within-layer architectural contrast** (not claiming routing alone causes any difference since widths/weights/gates also differ).

### B.2 Execution Stages
- **Stage B0 (CPU, `<30s`):** 5-regime synthetic positive control with explicit generating equations, numeric pass tolerances (`±0.05` on `R1=1.00`), mixed-mechanism case (`R3a+R3b`), cross-token case, and zero-denominator fail-loudly unit test.
- **Stage B1 (`~25 min`, 1× 80/96GB GPU):** Full B1 diagnostic battery (`α ∈ {0.05, 0.10, 0.25, 1.00}`, token-sign randomization, single-token check, 7 controls, polarization) on converged `OLMo-3-7B`, `Pythia-6.9B`, and `OLMoE-1B-7B` (adding `PerTok` + active-support `LW` + `LW_kron` parity).
- **Stage B2 (`~2.5–3.0 hr`, 1× 80/96GB GPU):** Held-out pure-`fp32` tests on **`Qwen/Qwen2.5-7B`** (`Pre-LN + SwiGLU`, `30.4 GB`, `layers=[3,10,17,24]`) and **`Qwen/Qwen1.5-MoE-A2.7B`** (`57.2 GB`, `layers=[3,9,15,21]`, Routed-Only `IE_haar` + `LW_kron` vs. Shared-Only `Haar`, `1L` + `4L`, logging downstream top-4 router-flip Jaccard).

---

## Suite 3 — Kill-Test A: Disentangling RL vs. SFT Fisher Geometry + Cross-Family Replication

### A.1 Locked Gate-0 Corrections (Fixing Codex #1–#5, Claude A1–A7)
1. **Deleted false SGD diagnostic & ungrounded Gur-Ari claim:** Since even quadratic SGD converges to $F^{-1} g$ (inverting $\rho_{\text{diag}}$ negative at equilibrium!), H4 is tested directly by measuring **actual gradients $g$, Adam $(m,v)$, weight-decay displacement vector, and exact loss Hessian/curvature** alongside a **3-way optimizer contrast at matched horizons (up to radius `50`)**: `AdamW (λ=0.1)` vs. `AdamW (λ=0.0)` vs. `SGD + momentum β=0.9 (λ=0.0)` vs. `SGD (momentum=0, λ=0.0)` (separating first-moment averaging from second-moment $1/\sqrt{v}$ whitening and weight decay!). Report `R_off` accurately as **coordinate coherence relative to diagonal Fisher**, paired directly with absolute $\kappa_{\text{true}}(\hat{v})$ and finite-step secant curvature.
2. **Sealed the self-distillation zero-gradient trap (A1):** Unfiltered Base rollouts (`top_p=1`) have $\mathbb{E}[\nabla \log p] = 0$, so their gradient is pure score noise with covariance $F$! Therefore:
   - Keep `Arm 0 (Score-Noise Null: unfiltered Base rollouts at top_p=1)` explicitly as a **negative control / upper calibration anchor** showing what pure Fisher score noise produces.
   - Test **H2 (On-Policy vs. Off-Policy)** strictly by comparing **correct on-policy solutions** vs. **correct off-policy gold/teacher solutions** on the **EXACT same prompt subset**, matched for response length/token count and **reweighted so every prompt carries identical weight**!
3. **Sealed H3 (Advantage-Weighted RL vs. NLL) inside the SAME harness (A2):** Do NOT compare local RFT against external `RL-Zero-Math` to claim H3! Compare **4 arms inside the exact same training harness on the exact same prompt stream & token budget**:
   - `A_off_pos`: Off-policy correct math solutions (NLL).
   - `A_on_pos_reweighted`: On-policy correct Base solutions, prompt-reweighted (NLL).
   - `A_samebuf_grpo`: Signed centered group advantage $A_i = (r_i - \bar{r})/\sigma_r$ on the **exact same rollout buffer** (isolates signed advantage & zero-advantage cancellation from rollout refresh!).
   - `A_live_grpo`: Live on-policy GRPO ($\beta=0$, refreshing rollouts every $K$ steps) vs. `A_live_rft` (live-refreshed prompt-reweighted RFT) — cleanly isolating rollout refresh!
4. **Matched unique token budget + dual reporting (`fixed-budget` & `matched-radius`) + `fp32` primary norm matching:**
   - Use a large disjoint prompt pool (`≥16,384` GSM8K+MATH-train problems, zero overlap with eval, 1 epoch, zero repeats) with **identical unique response tokens per arm**, testing **2 learning rates** and **3 random seeds** at the primary matched radius `||ΔW_MLP||_F = 3.34` (measured in **exact `fp32`** as primary, with `bf16`-cast shadow geometry evaluated on EVERY arm/checkpoint!).
   - Specify host RAM explicitly (`≥192 GB` CPU RAM for 7B `fp32` master + Adam states + grads, verified on Vast instance filter), and validate end-to-end mixed-precision vs. pure-`fp32` multi-step gradient/update cosine on a full-depth short pilot (not just a 2-layer toy).
   - Evaluate on a **fresh held-out `n=64` GSM8K eval set** (strictly disjoint from V6's already-inspected 64 problems, PLUS reporting V6's 64 as a bridge!) with a **frozen single scoring support** across all arms (fixing V6 M1 per-arm truncation drift) and higher WikiText sampling (`M=512` tokens) so `r_SB >= 0.75` passes cleanly (or marks inconclusive).
5. **Cross-family porting hard gates (Part A-CrossFamily — runs FIRST, zero training, `~3 hr`):**
   - Parameterize EOS IDs, probe layers, BOS, prompt templates, tokenizer, and `lib/mlp_adapter.py:282` `_pre_mlp_norm` per family (`qwen2`, `llama`). Never union OLMo EOS IDs!
   - Fix `Model D` rounding in `v6_exp3:1581` so `SimpleRL-Zoo` (`BF16→F32`) runs continuous nulls natively + separate `bf16`-cast sensitivity.
   - Evaluate:
     1. `Qwen/Qwen2.5-7B` → `Open-Reasoner-Zero-7B` (PPO RL-Zero, `BF16→BF16`), `SimpleRL-Zoo` (GRPO RL-Zero, `BF16→F32`), and `Qwen2.5-7B-Instruct` (mixed post-training comparator — explicitly labeled mixed, not pure SFT!).
     2. `allenai/Llama-3.1-Tulu-3-8B-DPO` → `Llama-3.1-Tulu-3-8B` (RLVR, `BF16→BF16`, explicitly replicating `OLMo-2 DPO→RLVR` without claiming a same-anchor SFT contrast).

---

## Execution Order (Highest Signal-Per-Dollar First)

1. **Wave 1 (`~6.5–8.5 GPU-hr`, `~$9–$17` spot — ZERO training loops, fastest irrefutable answers):**
   - **Kill-Test C** (`OLMo-2` full-dose GSM8K + DARE + Non-MLP + on-policy BF16-delivered replay audit)
   - **Kill-Test B** (`B0` CPU synthetic + `B1` quadratic/cross-token/diagnostic battery + `B2` `Qwen2.5-7B` & `Qwen1.5-MoE-A2.7B` active-coordinate MoE)
   - **Kill-Test A-CrossFamily** (`Qwen2.5-7B` 3 transitions + `Llama-3.1-Tulu-3-8B` RLVR)
2. **Wave 2 (`~8–10 GPU-hr`, `~$12–$20` spot — Controlled Same-Harness Training):**
   - **Kill-Test A-Controlled** (`OLMo-3-7B Base` score-noise null, off-policy pos, on-policy reweighted pos, same-buffer GRPO, live GRPO vs live RFT, AdamW vs Adam-NoWD vs SGD+mom vs SGD, 3 seeds at `3.34` + fixed-budget/matched-radius trajectories)
3. **Every suite enforces:** Gate 1 (CPU unit tests + Codex/Claude code review before GPU) → Spot GPU execution with atomic shard caching → Immediate zero-leak teardown (`Active v7-* instances: 0`) → Gate 2 (metal audit + Codex/Claude raw-output review).
