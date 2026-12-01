# Pre-Registered Specification — Cross-Family Capability Transfer & Transplantation Tournament (`studies/xtransfer/`)

**Status:** LOCKED BEFORE WAVE-1 GPU BOOT (`2026-11-30`)  
**North Star:** Genuine, measurable **generative capability transfer, surgical diagnostic repair, and cross-family model merging** across completely different model architectures (`Qwen3 ↔ Gemma-3`, `Qwen2.5-Math / DeepSeek-R1-Distill ↔ Llama-3.1`, `Gemma-3 / Llama-3.1 → Qwen3.5-0.8B`) — with **zero gradient descent, zero task labels, and verified fluency preservation**.

---

## Core Design Principles (Grounded in `KEYGRAFT`, `Wave-3`, & Nov 2026 Literature)
1. **Differential Cancellation (`spec − base`):** Raw `MLP_A(R h_B)` fails (`KEYGRAFT KG-4`) because `J_base · ε` amplifies `cos(R) ≈ 0.65` error. Differential transfer `Δh_A = h_{A,spec} - h_{A,base}` cancels baseline translation mismatch to first order on general text.
2. **Native-Gate Preservation (`Wave-3 H2` + `KEYGRAFT KG-1`):** Target B's native `W_gate^B, W_up^B` partition contexts at 100% fidelity and beat 131k SAEs inside MLPs. Compiling Donor A's translated diff into Target B's linear write matrices (`W_down^B`, `W_o^B`) avoids feeding noisy translated vectors through foreign nonlinear gates.
3. **Unlabeled `60/20/20` Calibration (`Wave-3 A2`):** Never fit `R` on prose-only text (causes code/math nullspace inversions). Every `R_l` is fit on unlabeled mixed `60% prose + 20% code + 20% math`, strictly disjoint from all evaluation benchmarks.
4. **Exact Architecture Hygiene:** Exact `fp64` SVD routing (CPU on L40S/Blackwell, CUDA on A100/H100), exact `Gemma-3` `post_feedforward_layernorm` `(1+w)` pre-LN target inversion, BOS stripping where tokenizers differ, and `bf16` forward with `fp32` weight compilation.

---

## Wave-1 Parallel Tournament (3 Independent Probes)

### Probe 1 — `PLATO-COMPILE` + `PLATO-SOUL` + Cross-Family Negation (`probe1_plato_compile_soul.py`)
- **Primary Model Pairs (Symmetric `d=2560`, Warm in AWS S3):**
  1. **Alibaba → Google (`Qwen3 → Gemma-3-PT`):** Donor diff `Qwen/Qwen3-4B-Instruct-2507 − Qwen/Qwen3-4B-Base` (and `Qwen/Qwen3-4B` Thinking) compiled into raw pretrained **`google/gemma-3-4b-pt`** (`unsloth/gemma-3-4b-pt` on Colab).
  2. **Google → Alibaba (`Gemma-3 → Qwen3-Base`, Bidirectional Symmetry!):** Donor diff `google/gemma-3-4b-it − google/gemma-3-4b-pt` compiled into raw pretrained **`Qwen/Qwen3-4B-Base`**.
  3. **Cross-Family Signed Subtraction (`Sign Flip`):** Subtract compiled foreign instruct diff from an Instruct target (`Qwen3-4B-Instruct-2507 − α·Compile(Gemma-3-IT − Gemma-3-PT)` and `gemma-3-4b-it − α·Compile(Qwen3-IT − Qwen3-Base)`) to test bidirectional Task Arithmetic sign reversal on epistemic abstention & instruction style.
- **Arms Compared Head-to-Head:**
  1. `base_untouched` (lower bound)
  2. `shuffled_R_compile` (exact matched-norm random-map null!)
  3. `constant_xcaa` (`r=0` multi-layer constant mean-diff steering — tests blind steering vs input-conditioned weights!)
  4. `plato_compile_prompt_only` (Sequential layer-by-layer Woodbury closed-form LoRA into `W_down^B` + optional `W_o^B`, **0 generated tokens, 0 labels, 0 backprop!**)
  5. `plato_compile_plus_eos` (`+` single-row `<eos>` unembedding binding for clean assistant turn-stop!)
  6. `plato_compile_dagger_pass2` (10s on-policy Weight-Space DAgger Pass 2 on Model B1's own unlabeled rollouts!)
  7. `donor_spec_native` (upper-bound reference)
- **Evaluations (Strictly Disjoint Held-Out Sets, Deterministic Graders + Saved Raw Generations):**
  - **Selective Epistemic Boundary Compliance:** Unanswerable/Privacy Requests (`n=30`) abstention rate vs Benign Technical Questions (`n=30`) false-abstention rate, primary metric `selective_boundary = unanswerable_abstain − benign_false_abstain`.
  - **Verifiable Instruction Following:** `IFEval`-style deterministic constraint verifier (`n=36`) + `clean_eos_rate`.
  - **Generative Math:** `GSM8K` (`n=40–80` held-out test) exact numerical match.
  - **Fluency / Non-Forgetting:** Neutral prose PPL (`delta_ppl`) & `kl_vs_base`.
- **Win / Kill Bars:**
  - **WIN:** `plato_compile` beats BOTH `base_untouched` AND `shuffled_R` by `>= +20 pp` on Selective Boundary OR `>= +15 pp` on IFEval/GSM8K, beats `constant_xcaa` by `>= +10 pp` on Selective Boundary (lower benign false-abstention!), at `kl_vs_base <= 0.35`.
  - **KILL / PIVOT:** `< +5 pp` over `shuffled_R` across all alphas/ranks (`r ∈ {16, 32, 64}`, `η ∈ {0.2, 0.35, 0.5}`).

### Probe 2 — `PLATO-CORTEX` (2-Bridge Parallel Differential Bypass) vs `PLATO-TWIN` (CMRR Differential Twin SwiGLU) (`probe2_twin_and_cortex.py`)
- **Primary Model Pairs:**
  - **AWS `pg` (S3-cached `4B`):** `Qwen3-4B (Thinking) − Qwen3-4B-Base` → `gemma-3-4b-pt`, AND `Qwen3-4B-Instruct-2507 − Qwen3-4B-Base` → `gemma-3-4b-pt`.
  - **Colab CLI (`80–96 GB`):** `Qwen/Qwen2.5-Math-7B-Instruct − Qwen/Qwen2.5-Math-7B` (and `DeepSeek-R1-Distill-Qwen-7B − Qwen2.5-Math-7B`) → `NousResearch/Meta-Llama-3.1-8B-Instruct` & `Meta-Llama-3.1-8B` (Math GSM8K `n=100–200`).
- **Arms:** `base_untouched`, `keygraft_single_ended_A0` (historical baseline!), `plato_twin_cmrr` (top-`K=256/512` CMRR differential twins `(+spec, -base)` folded into native MLP), `plato_cortex_2bridge` (untouched `[25%→75%]` parallel `Cortex_spec − Cortex_base` with 2 bridges + native prefix sink tokens!), `shuffled_R_cortex`.
- **Win / Kill Bars:**
  - **WIN:** `plato_twin_cmrr` cuts `kl_vs_base` `>= 5×` vs single-ended `KEYGRAFT A0` AND `plato_cortex_2bridge` or `plato_twin_cmrr` delivers `>= +10 pp` generative GSM8K / Selective Safety / IFEval lift over `base` & `shuffled_R` at `kl_vs_base <= 0.25`.

### Probe 3 — `X-WSP` Cross-Family Brain MRI (`0.02%` Surgical `down_proj` Repair, Zero `A_base`!) (`probe3_xwsp_mri.py`)
- **Target Model B:** `Qwen/Qwen3.5-0.8B` (exact MIT CSAIL WSP benchmark model exhibiting severe thinking/repetition loops on GSM8K & IFEval!).
- **Foreign Healthy MRI Donors (Single Model, ZERO `A_base`, ZERO Labels!):** `unsloth/gemma-3-4b-it` (or `google/gemma-3-4b-it`) AND `NousResearch/Meta-Llama-3.1-8B-Instruct` (plus within-family `Qwen/Qwen3-4B` upper bound).
- **Algorithm:** Fit Mahalanobis whitening `Σ₀^{-1/2}` on benign cross-family residuals `r₀ = s Q h_A - h_B - μ₀`; run healthy foreign brain A and broken B on B's own unlabeled looping rollouts; identify top-2–4 pathological layers by squared Mahalanobis anomaly `A_l` and top-`k=64` (`0.016%` params!) toxic/deficit `down_proj` columns via whitened `ToxicScore(j)` minus prose hub baseline; surgically dampen/patch ONLY those `64` columns!
- **Controls:** `base_untouched`, `random_64_cols`, `shuffled_R_64_cols`, `unwhitened_raw_64_cols` (proves Mahalanobis whitening is essential!).
- **Win / Kill Bars:**
  - **WIN:** Foreign MRI `64`-column surgical edit boosts `Qwen3.5-0.8B` GSM8K or IFEval by `>= +15 pp` (and drops loop-exhaustion rate by `>= 20 pp`), strictly beating `random_64`, `shuffled_R`, and `unwhitened_raw` with `< 0.15` prose KL.

---

## Wave-2 Scaling Target (Triggered Immediately Upon Wave-1 Winner)
- **`PLATO-SOUP` Multi-Family Merging:** Merge **3 foreign specialists from 2 unrelated families** (`Qwen2.5-Math-7B-Instruct` + `Qwen2.5-Coder-7B-Instruct` + `Gemma-3-4B-IT`) simultaneously into ONE `Meta-Llama-3.1-8B` checkpoint via bi-orthogonal `W_down` subspaces + modular `15 MB` skill cartridges + live signed sliders (`+` merging and `-` cross-family negation)!
