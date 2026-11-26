# `KEYGRAFT` — Pre-Registered Experimental & Statistical Specification (v1.0)

**Study Directory:** `studies/keygraft/`  
**Date:** 2026-11-26  
**Scope:** One unified 3-phase study bridging *Plato's Key* (Hazy Research, Nov 25, 2026), *Returning to the Neuron Basis, Part 1* (Anthropic, Finding 3 & App. D), `SCALEREGIME` (`Q_{2\Pi}`, `BPR_within × BPR_inter`, `S_off`, write-rank physics), and `jmech` (Jacobian-lens signed attribution).  
**Total Compute Budget:** ~16–22 GPU-h (single 80–96 GB GPU; donor & recipient NEVER co-resident in VRAM — donor keys & sparse weight slices are exported to disk in Pass 1, then grafted into recipient in Pass 2).  
**Numerical Invariant:** Weights loaded in `bf16`; **all** Procrustes SVDs, centering/scaling, `Q_{2\Pi}` transforms, J-lens gradients, hook math, KL/NLL, and bootstrap statistics computed strictly in `fp32`.

---

## 1. Unified Mathematical Formulation

### 1.1 Residual-Stream Procrustes Map & Exact Semi-Orthogonal ($d_A \neq d_B$) Scaling

Let donor model $A$ (width $d_A$, depth $L_A$) and recipient model $B$ (width $d_B$, depth $L_B$) be evaluated on $N = |\mathcal{D}_{\text{train}}|$ strictly subject-disjoint training facts recalled by both models. At paired layers $(\ell_A, \ell_B)$ and a designated token position $t \in \{t_{\text{subj}}, t_{\text{ans}}\}$ (last token of the subject string in each model's own tokenizer, or final prompt token preceding the answer), let $z_A^{(i)} \in \mathbb{R}^{d_A}$ and $z_B^{(i)} \in \mathbb{R}^{d_B}$ be `fp32` residual-stream vectors. Define training means and centered matrices:
$$\mu_A = \frac{1}{N}\sum_{i=1}^N z_A^{(i)}, \qquad \mu_B = \frac{1}{N}\sum_{i=1}^N z_B^{(i)}, \qquad \tilde{Z}_A \in \mathbb{R}^{d_A \times N}, \qquad \tilde{Z}_B \in \mathbb{R}^{d_B \times N}$$

Compute the thin SVD of the cross-covariance matrix ($r = \min(d_A, d_B, N-1)$):
$$\tilde{Z}_B \tilde{Z}_A^\top = U \Sigma V^\top, \qquad U \in \mathbb{R}^{d_B \times r},\; V \in \mathbb{R}^{d_A \times r}, \qquad R = U V^\top \in \mathbb{R}^{d_B \times d_A}$$
Notice the exact semi-orthogonal projector geometry when $d_A \neq d_B$:
- If $d_B \le d_A$ (e.g., `Llama-3.1-8B` $4096 \to$ `Qwen2.5-7B` $3584$): $R R^\top = I_{d_B}$ ($R^\top$ is isometric), while $R^\top R = V V^\top = P_V$ projects out $d_A - d_B$ donor directions.
- If $d_B > d_A$ (e.g., `Qwen2.5-7B` $3584 \to$ `Llama-3.1-8B` $4096$): $R^\top R = I_{d_A}$ ($R$ is isometric), while $R R^\top = U U^\top = P_U$ projects out $d_B - d_A$ recipient directions.

**Two scaling regimes (both logged; exact role frozen):**
1. **Exact Plato's Key global scale (Phase 0 & Phase 1 exact parity):**
   $$s_{\text{PK}} = \frac{\|\tilde{Z}_B\|_F}{\|\tilde{Z}_A\|_F}, \qquad \hat{z}_B = \mu_B + s_{\text{PK}}\, R (z_A - \mu_A)$$
2. **Subspace-variance-matched pushforward & pullback scales (Phase 2 primary for $d_A \neq d_B$):**
   Because $R^\top$ projects $\tilde{Z}_B$ when $d_B > d_A$ and $R$ projects $\tilde{Z}_A$ when $d_B < d_A$, dividing by naive $s_{\text{PK}}$ under-scales pulled-back states relative to $\mu_A$ whenever $d_B > d_A$, distorting the donor's pre-MLP RMSNorm & SiLU gate. The exact spread-matched scales are:
   $$s_{\text{pull}} = \frac{\|\tilde{Z}_A\|_F}{\|R^\top \tilde{Z}_B\|_F}, \qquad s_{\text{push}} = \frac{\|\tilde{Z}_B\|_F}{\|R \tilde{Z}_A\|_F}$$
   *(Check: when $d_A = d_B$, $R \in O(d)$ is full orthogonal, so $\|R^\top \tilde{Z}_B\|_F = \|\tilde{Z}_B\|_F$ and $\|R \tilde{Z}_A\|_F = \|\tilde{Z}_A\|_F$, collapsing identically to $s_{\text{push}} = s_{\text{PK}}$ and $s_{\text{pull}} = 1/s_{\text{PK}}$. In Phase 2 we run $s_{\text{pull}}/s_{\text{push}}$ as primary and log naive $s_{\text{PK}}$ vs $1/s_{\text{PK}}$ as an explicit ablation.)*

### 1.2 Zero-Gradient Weight-Level Graft Equation (Single-Layer & Multi-Layer)

Let $x_B^{(\ell_B)} \in \mathbb{R}^{d_B}$ be the recipient's live pre-MLP residual stream at layer $\ell_B$ (immediately before recipient's `post_attention_layernorm` / MLP input). Fit $(R, s_{\text{pull}}, s_{\text{push}}, \mu_A, \mu_B)$ on pre-MLP residual states at $(\ell_A, \ell_B)$.

For a donor neuron subset $S \subseteq \{1, \dots, d_{\text{act}}^A\}$ of size $k = |S|$, define the donor's frozen SwiGLU activation function **including donor's exact frozen pre-MLP RMSNorm** $\text{Norm}_{\ell_A}^{(A)}$:
$$\hat{x}_A(x_B) = \mu_A + s_{\text{pull}}\, R^\top (x_B - \mu_B)$$
$$u_A(x_B) = \text{Norm}_{\ell_A}^{(A)}\!\left(\hat{x}_A(x_B)\right)$$
$$a_S\!\left(\hat{x}_A(x_B)\right) = \text{SiLU}\!\left(W_{\text{gate}}^{A}[S, :]\, u_A(x_B)\right) \odot \left(W_{\text{up}}^{A}[S, :]\, u_A(x_B)\right) \in \mathbb{R}^k$$
*(For donor architectures with GELU/GeGLU such as Gemma-2, substitute $\text{GELU}_{\text{tanh}}$ and post-MLP norm if present.)*

**Single-Layer Parallel Weight-Level Graft (Primary Phase 2 Operator):**
$$\Delta x_B^{(\ell_B)}(x_B) = s_{\text{push}}\, R\, W_{\text{down}}^{A}[:, S]\, a_S\!\left(\mu_A + s_{\text{pull}}\, R^\top (x_B - \mu_B)\right)$$
$$x_B^{(\ell_B + 1)} = x_B^{(\ell_B)} + \text{MLP}_B^{(\ell_B)}\!\left(x_B^{(\ell_B)}\right) + \Delta x_B^{(\ell_B)}\!\left(x_B^{(\ell_B)}\right)$$
**Crucial architectural property (true weight surgery, zero donor forward pass at inference):** Absorbing $R$ directly into the grafted weights yields a standalone $k$-neuron recipient MLP module of exactly $3 k d_B$ parameters (plus $d_A$ RMSNorm gains):
$$\tilde{W}_{\text{gate}} = W_{\text{gate}}^{A}[S, :] \in \mathbb{R}^{k \times d_A}, \quad \tilde{W}_{\text{up}} = W_{\text{up}}^{A}[S, :] \in \mathbb{R}^{k \times d_A}, \quad \tilde{W}_{\text{down}} = s_{\text{push}} R W_{\text{down}}^{A}[:, S] \in \mathbb{R}^{d_B \times k}$$
It runs at **every token position** (`all_pos` mode) with **zero cross-tokenizer alignment at inference**. (A `pos_gated` diagnostic restricting $\Delta x_B$ to $t_{\text{subj}}$ or $t_{\text{ans}}$ is logged separately to quantify off-target token interference, never substituted for the primary `all_pos` score.)

**Multi-Layer Composition (Cascade Mode M1, Motivated by Anthropic Part 1 Finding 3):**
Given $M$ monotonically ordered layer pairs $\mathcal{P} = \{(\ell_A^{(1)}, \ell_B^{(1)}), \dots, (\ell_A^{(M)}, \ell_B^{(M)})\}$ with independently fit per-layer Procrustes maps $\{(R^{(m)}, s_{\text{pull}}^{(m)}, s_{\text{push}}^{(m)}, \mu_A^{(m)}, \mu_B^{(m)})\}_{m=1}^M$ and per-layer selected donor sets $S^{(m)}$ (total budget $K_{\text{tot}} = \sum_{m=1}^M |S^{(m)}|$):
$$x_B^{(\ell_B^{(m)}+1)} = x_B^{(\ell_B^{(m)})} + \text{MLP}_B^{(\ell_B^{(m)})}\!\left(x_B^{(\ell_B^{(m)})}\right) + \Delta x_B^{(m)}\!\left(x_B^{(\ell_B^{(m)})}\right), \qquad m = 1, \dots, M$$
Because layer $m+1$ pulls back $B$'s live residual stream containing $\Delta x_B^{(m)}$, adjacent donor layers communicate through the inter-layer transition operator $s_{\text{pull}}^{(m+1)} s_{\text{push}}^{(m)} (R^{(m+1)})^\top R^{(m)}$, which stays near-identity by *Plato's Key*'s 99% chaining property and *Anthropic Part 1* Finding 2's fixed cross-layer basis.
We explicitly pre-register **three depth-band configurations**:
1. `single_best`: $M = 1$ at validation-optimal $(\ell_A^*, \ell_B^*)$.
2. `band_subj_mid`: $M = 4$ paired layers spanning 15%–45% depth (subject-enrichment band for Type-I facts).
3. `band_dual_stage`: $M = 6$ paired layers (3 in 15%–45% depth + 3 in 55%–88% depth, covering both Type-I subject enrichment and Type-II late answer-position computation from Anthropic App. D).

**Baseline-Centered Diagnostic (`delta_centered`):**
On validation split, we also test subtracting the donor's null-subject mean activation $\bar{a}_S^{\text{null}}$:
$$\Delta x_B^{\text{centered}}(x_B) = s_{\text{push}}\, R\, W_{\text{down}}^{A}[:, S]\, \left(a_S(\hat{x}_A(x_B)) - \bar{a}_S^{\text{null}}\right)$$
to diagnose whether constant non-zero baseline neuron firing drives WikiText KL or `Ret_known` degradation.

### 1.3 Fast Exact Orthogonal Basis Transform (`Q_{2\Pi}`)
Exact reuse from `SCALEREGIME` (`studies/scaleregime/lib/orth.py`):
$$Q_{2\Pi} = D_3\, C\, \Pi\, D_2\, C\, D_1 \in O(d_{\text{act}})$$
where $C$ is the orthonormal DCT-II, $D_{1,2,3} = \text{diag}(\pm 1)$ are deterministic Rademacher signs, and $\Pi$ is a deterministic permutation (`SHA256`-seeded per layer). Verified exact orthogonal ($\|Q_{2\Pi}^\top Q_{2\Pi} h - h\|_2 / \|h\|_2 < 10^{-6}$ in `fp32`) and Haar-Gaussianizing ($\kappa \approx 3.006$, $\eta(0.90) \approx 0.558$) at any integer $d_{\text{act}}$.

### 1.4 Jacobian-Lens (`J-lens` / `jmech`) Donor Neuron Attribution
For any donor fact $i$ with donor gold first-token $y^*$ and relation candidate set $\mathcal{Y}_{\text{rel}}$, define the deterministic within-relation donor logit margin:
$$\mathcal{M}_A(x) = \text{logit}_A(y^* \mid x) - \log \sum_{y' \in \mathcal{Y}_{\text{rel}} \setminus \{y^*\}} \exp\!\left(\text{logit}_A(y' \mid x)\right)$$
Compute the exact local residual-stream Jacobian gradient in `fp32` (frozen parameters, gradient-checkpointed early-exit engine):
$$g_{\ell_A, t}^{(i)} = \left.\frac{\partial \mathcal{M}_A}{\partial x_{\ell_A + 1, t}}\right|_{A, i} \in \mathbb{R}^{d_A}$$
Let $\bar{a}_j^{\text{null}}$ be neuron $j$'s mean activation at position $t$ across $N_{\text{null}} = 12$ made-up/distractor subjects of the same relation (following Anthropic App. D). The **J-lens signed counterfactual attribution** for neuron $j$ at $(\ell_A, t)$ is:
$$\text{attr}_{\text{jlens}}(j; i) = \left(a_j(x_A^{(i)}) - \bar{a}_j^{\text{null}}\right) \cdot \left\langle g_{\ell_A, t}^{(i)},\, W_{\text{down}}^{A}[:, j] \right\rangle$$
- **Primary `native_topk_jlens` selection:** top-$k$ neurons maximizing $\text{attr}_{\text{jlens}}(j; i)$ (positive push toward $y^*$; evaluated at $t_{\text{subj}}$ for `band_subj_mid` and at $\max_{t \in \{t_{\text{subj}}, t_{\text{ans}}\}}$ for `band_dual_stage`).
- **Strictly donor-only selection:** $S(i)$ uses **ONLY** donor $A$ on Canonical Prompt Template 1 — **zero** recipient activations, logits, or gradients ever touch $S(i)$.
- **Diagnostics:** log `jlens_abs` (top-$k$ by $|\text{attr}_{\text{jlens}}|$) and `direct_unembed` (replacing $g_{\ell_A, t}$ with $W_U^A[y^*] - \bar{W}_{U,\text{rel}}^A$) to quantify `jmech`-style indirect / sign-flipped upstream neuron gain.

---

## 2. Dataset Architecture & Strict Disjointness Rules

### 2.1 Factual Corpus & Relation Taxonomy (Resolving Plato's Key vs. Anthropic App. D)
If Hazy Research's exact 8,800-fact / 16-relation benchmark is publicly downloadable, use it for Phase 0 exact parity and augment it with long-tail Wikidata facts for Phase 2 power. Otherwise, construct a frozen, deterministic **32,000-fact, 16-relation benchmark** from Wikidata + LRE + PyPI packages (committed manifest with SHA-256 hash before any test run), explicitly stratified into two mechanistic relation classes:
- **Type-I (Subject-Enriched Early-Mid Relations, 10 relations):** `country→capital`, `city→country`, `landmark→city`, `athlete→sport`, `person→nationality`, `person→occupation`, `company→hq_city`, `element→symbol`, `country→official_language`, `country→currency`.
- **Type-II (Late Answer-Computed Associative Relations, 6 relations):** `book→author`, `film→director`, `album→artist`, `company→founder`, `invention→inventor`, `pip_package→import_name` (plus software→creator).

Every relation has **4 distinct prompt templates**:
- `T0` (canonical direct prompt, used for key extraction and donor selection),
- `T1, T2, T3` (3 syntactically distinct paraphrase prompts, NEVER used for Procrustes fitting or donor neuron selection; `T1` is the **primary held-out evaluation prompt** for Phase 2!).

### 2.2 Strictly Subject-Disjoint Entity Splits
Every fact is keyed by its canonical **subject entity ID** (`qid`, deduplicated across surface aliases via Wikidata QID + lowercased normalized string). Assign unique `qid`s deterministically via `SHA256("keygraft_v1|" + qid)` stratified by relation:
- **`POOL_FIT` (40% of subjects):** Used **exclusively** for fitting $(R, s, \mu_A, \mu_B)$ on `both_known` facts (subsampled/capped at $N_{\text{train}} \le 5{,}000$ to match Plato's Key) and supplying 3-shot ICL exemplars.
- **`POOL_VAL` (15% of subjects):** Used **exclusively** for selecting optimal layers $(\ell_A^*, \ell_B^*)$, depth-band schedule, and `full_mlp_graft_add` scale $\alpha$.
- **`POOL_TEST` (45% of subjects):** Frozen, untouched until all hyperparameters are locked. Partitioned by unperturbed base-model screening into 3 disjoint test subsets per ordered pair $(A \to B)$:
  1. **`TEST_BOTH_KNOWN`** ($n \ge 1{,}000$): Both $A$ and $B$ pass greedy exact match on `T0`.
  2. **`TEST_DARK_MEM`** ($n \ge 200$): $A$ passes `T0` & `T1`; $B$ fails `T0`, but $B$ passes **$\ge 1$ of Plato's Key's 3 checks**: (i) 3-shot ICL (`T0` with 3 exemplars from `POOL_FIT`), (ii) any paraphrase in `{T1, T2, T3}`, or (iii) rank-1 length-normalized log-prob among up to 50 candidate answers from the same relation.
  3. **`TEST_TRULY_ABSENT`** (**mandatory gate `G2_N_ABSENT`: $n \ge 300$ per direction!**): $A$ passes BOTH `T0` and `T1` (verified stable donor knowledge); $B$ **FAILS ALL FOUR CHECKS**:
     - Fails direct `T0` greedy match,
     - Fails 3-shot ICL greedy match,
     - Fails ALL THREE paraphrases `T1, T2, T3`,
     - Does **NOT** rank gold answer 1st among up to 50 same-relation candidates (with a pre-registered **ultra-pure sensitivity subgroup** `rank > 5`!).
     *(Power safeguard: Because equal-size 7B–8B pairs yield only ~1–2% truly absent facts on popular Wikidata subsets, our 32k pool deliberately includes regional/long-tail entities across English and East Asian/European corpora so `Llama-3.1-8B ↔ Qwen2.5-7B` clears `n >= 300` each way; if `< 300`, expand deterministic Wikidata long-tail harvest BEFORE running any Phase 2 graft. We also include an asymmetric pair `Qwen2.5-14B → Llama-3.2-3B` and MoE pair `Llama-3.1-8B → OLMoE-1B-7B` which naturally yield `n >= 500–1,000` truly absent facts.)*

**Mandatory Answer-Disjointness Subgroup Check:**
Every test table MUST report primary results stratified by `ans_unseen_in_fit` (gold answer entity $y^*$ NEVER appeared in `POOL_FIT`) vs `ans_seen_in_fit`, proving zero memorization of answer directions during Procrustes fitting.

### 2.3 Answer Evaluation Protocol (Cross-Tokenizer Exactness)
- **Primary accuracy (`Acc_multi`):** Greedy decode up to 8 tokens; normalize case, leading whitespace, articles, and trailing punctuation; exact match against gold answer string (or verified Wikidata aliases), matching Plato's Key.
- **Secondary accuracy (`Acc_top1`):** Argmax next-token equals recipient's first token of gold answer $y^*$.
- **Continuous score (`ΔLogP`):** Length-normalized gold-answer log-probability gain $\frac{1}{|y_B^*|}(\log p_B^{\text{graft}}(y_B^*) - \log p_B^{\text{base}}(y_B^*))$.

---

## 3. Model Roster

All **base** (non-instruct) models to match *Plato's Key* and prevent chat-template / overconfidence confounds (`SCALEREGIME` §4):
1. **Primary Dense Cross-Family Anchor (Bidirectional, Phases 0, 1, 2):** `meta-llama/Llama-3.1-8B` ($d=4096, L=32$) $\leftrightarrow$ `Qwen/Qwen2.5-7B` ($d=3584, L=28$).
2. **Secondary Dense Cross-Family Pair (Phase 1, post-FFN norm control):** `meta-llama/Llama-3.1-8B` $\to$ `google/gemma-2-9B` ($d=3584, L=42$; published Plato's Key `40%`, self-swap `56%`, tests `post_feedforward_layernorm` radial invariance!).
3. **Asymmetric Dense Pair (Phase 2 high-power absent-fact stress test):** `Qwen/Qwen2.5-14B` ($d=5120, L=48$) $\to$ `meta-llama/Llama-3.2-3B` ($d=3072, L=28$).
4. **MoE Cross-Family Pairs (Phase 1 & Phase 2):**
   - `meta-llama/Llama-3.1-8B` $\to$ `allenai/OLMoE-1B-7B-0924` ($d=2048, L=16, E=64, K=8$, Phases 1 & 2).
   - `meta-llama/Llama-3.1-8B` $\to$ `Qwen/Qwen3-30B-A3B-Base` ($d=2048, L=48, E=128, K=8$, Phase 1 MoE router anatomy).

---

## 4. Phase-by-Phase Protocol & Hard Gates

### Phase 0 — Calibration & Instrument Verification (~2 GPU-h)
**STOP-GATE:** Phase 1 and Phase 2 CANNOT begin until ALL THREE Phase 0 gates pass.

1. **`G0_REPRO` (Exact Plato's Key Anchor Reproduction):**
   - Pair: `Llama-3.1-8B → Qwen2.5-7B` on `TEST_BOTH_KNOWN` ($n \ge 1{,}000$), swap layers $(\ell_A^*, \ell_B^*)$ selected on `POOL_VAL`.
   - **Pass criteria:** Rotated key transfer `Acc_multi` $\in [28\%, 45\%]$ (published target: `35%`), self-swap $\in [45\%, 68\%]$ (published: `57%`), retention ratio $\text{rot}/\text{self} \ge 0.55$, and ALL three controls (`random_orth_R`, `shuffled_R` fit with permuted training pairs, `wrong_subject_same_rel`) $\le 3.0\%$ (target $\le 2.2\%$).
2. **`G0_IDENT` (Exact Identity Parity):**
   - Run `donor → donor` with $R = I, s = 1$ for BOTH (a) activation swap hook and (b) full-MLP replacement graft hook (`fp32` residual/hook math):
   - **Pass criteria:** Max absolute logit discrepancy $< 1 \times 10^{-5}$ on dense `Llama-3.1-8B` / `Qwen2.5-7B` (and on 3D-param MoEs `OLMoE` / `Qwen3-30B-A3B-Base`, $< 1 \times 10^{-5}$ against hooked-identity baseline and $< 2 \times 10^{-3}$ NLL vs unhooked `grouped_mm`, matching `SCALEREGIME` §1).
3. **`G0_PLANTED` (Exact Planted-Rotation Positive Control — Both Square $d_A = d_B$ & Semi-Orthogonal $d_A \neq d_B$):**
   - Construct exact gauge-rotated twin $B_{\text{twin}} = Q \cdot A$ from `Llama-3.1-8B` using a known Haar-random orthogonal matrix $Q \in O(d_A)$: absorb every RMSNorm gain $\gamma$ into the adjacent linear map ($\tilde{W}_{\text{in}} = W_{\text{in}}\text{diag}(\gamma)Q^\top$, $\gamma_{\text{twin}} = \mathbf{1}$), rotate all writes ($\tilde{E} = E Q^\top$, $\tilde{W}_O = Q W_O$, $\tilde{W}_{\text{down}} = Q W_{\text{down}}$, $\tilde{W}_U = W_U \text{diag}(\gamma_{\text{final}}) Q^\top$). Verify logit parity $\| \text{logits}_{B_{\text{twin}}} - \text{logits}_A \|_\infty < 10^{-4}$.
   - **Sub-test 0.3a (Procrustes Recovery):** Fit $(\hat{R}, \hat{s})$ on `POOL_FIT`; require subspace recovery $\|(\hat{R} - Q) V_{\text{span}}\|_F / \|V_{\text{span}}\|_F < 10^{-3}$ and $|\hat{s} - 1| < 10^{-3}$.
   - **Sub-test 0.3b (Planted Absent-Fact Weight Graft Ceiling):** On 100 test facts, zero-ablate the top-$64$ J-lens neurons inside $B_{\text{twin}}$ (verifying $B_{\text{twin}}$ drops to `0%` on these planted absent facts), then mount Phase 2's `native_topk_jlens` ($k=64$) graft from $A$ through $(\hat{R}, \hat{s})$:
     - **Pass criteria:** `native_topk_jlens` recovers **$\ge 90\%$** of planted absent facts, while wrong Haar rotation $Q'$ (`random_orth_R`) recovers **$\le 3\%$**.
   - **Sub-test 0.3c (Semi-Orthogonal $d_A \neq d_B$ Positive Control):** Repeat 0.3b embedding $A$ into $d_B = d_A + 512$ via isometric $Q_{\text{semi}} \in \mathbb{R}^{d_B \times d_A}$ ($Q_{\text{semi}}^\top Q_{\text{semi}} = I_{d_A}$) plus 512 orthogonal noise channels; require $\ge 90\%$ recovery under $s_{\text{pull}}/s_{\text{push}}$!

---

### Phase 1 — Inside Plato's Key: Neuron & MoE Router Anatomy (~6–8 GPU-h)
Evaluated across `Llama-3.1-8B ↔ Qwen2.5-7B`, `Llama-3.1-8B → Gemma-2-9B`, `Llama-3.1-8B → OLMoE-1B-7B`, and `Llama-3.1-8B → Qwen3-30B-A3B-Base`.

1. **E1.1 — Downstream Recipient MLP Neuron Alignment (`TEST_BOTH_KNOWN`):**
   - For each swap ("Germany" prompt receiving rotated donor key for "France" at $\ell_B$), record recipient MLP activations $a_B^{(\ell)}$ at $\ell \in [\ell_B, L_B - 1]$ at BOTH $t_{\text{subj}}$ and $t_{\text{ans}}$. Center by relation mean $\tilde{a} = a - \bar{a}_{\text{rel}}$ to eliminate generic template inflation.
   - Compute against recipient's own unswapped target ("France") $a_B^{\text{target}}$, host ("Germany") $a_B^{\text{orig}}$, self-swap ceiling $a_B^{\text{self}}$, and `shuffled_R` / `random_orth_R` nulls:
     - **Centered Cosine Similarity:** $\cos(\tilde{a}_B^{\text{swap}}, \tilde{a}_B^{\text{target}})$.
     - **Top-$k$ Jaccard ($k \in \{32, 128, 512\}$):** on write-weighted deltas $|\tilde{a}_j|\|W_{\text{down}}^B[:, j]\|_2$ (and raw $|\tilde{a}_j|$).
     - **Signed Weighted Activation Overlap (Generalized Jaccard):** $\text{WAO}(u, v) = \frac{\sum_j \mathbf{1}[\text{sgn}(u_j)=\text{sgn}(v_j)]\min(|u_j|, |v_j|)}{\sum_j \max(|u_j|, |v_j|)}$.
     - **Fact-Critical Neuron Recall (`FCNR@64`):** fraction of causal J-lens attribution mass of $B$'s top-64 target neurons recovered by the swapped key:
       $$\text{FCNR}@64(i) = \frac{\sum_{j \in S_B^*(i)} \text{attr}_B(j; i) \cdot \text{clip}\!\left(\tilde{a}_{B,j}^{\text{swap}} / \tilde{a}_{B,j}^{\text{target}},\, 0,\, 1\right)}{\sum_{j \in S_B^*(i)} \text{attr}_B(j; i)}$$

2. **E1.2 — MoE Router vs. Within-Expert Anatomy (`OLMoE-1B-7B`, `Qwen3-30B-A3B-Base`):**
   - At every post-swap MoE layer $\ell \ge \ell_B$, decompose alignment into:
     - **Inter-expert router overlap:** Top-$K$ expert Jaccard $J_{\text{exp}} = |E_K^{\text{swap}} \cap E_K^{\text{target}}| / |E_K^{\text{swap}} \cup E_K^{\text{target}}|$, Top-1 expert exact match rate, and router-distribution similarity $1 - \text{JSD}(p_{\text{route}}^{\text{swap}} \| p_{\text{route}}^{\text{target}})$.
     - **Within-shared-expert neuron overlap:** Centered cosine & `WAO` restricted to experts $e \in E_K^{\text{swap}} \cap E_K^{\text{target}}$.
   - Directly links to `SCALEREGIME` (`H_EXPERT_ONLY`): fits joint logistic regression predicting transfer success from `(J_exp, within_expert_WAO, residual_dist)` to test whether cross-model MoE transfer is **router-mediated** or **within-expert-neuron-mediated**.

3. **E1.3 — Predictive AUROC on Known Transfers & Dark Memories (`TEST_BOTH_KNOWN` & `TEST_DARK_MEM`):**
   - Primary test: Does neuron/router overlap predict binary transfer success (`Y ∈ {0, 1}`) **strictly above and beyond** Euclidean key-reconstruction error $d_{\text{res}}(i) = \|\hat{z}_B^{(i)} - z_B^{\text{target},(i)}\|_2 / \|z_B^{\text{target},(i)} - \mu_B\|_2$?
   - Fit nested logistic models (with relation fixed effects):
     - Model M0: $\text{logit}\, P(Y=1) = \beta_0 + \beta_1 d_{\text{res}} + \gamma_{\text{rel}}$
     - Model M1: $\text{logit}\, P(Y=1) = \beta_0 + \beta_1 d_{\text{res}} + \beta_2 \text{FCNR}@64 + \beta_3 \text{WAO} (+ \beta_4 J_{\text{exp}}\text{ for MoE}) + \gamma_{\text{rel}}$
   - Report out-of-fold / paired DeLong $\Delta\text{AUROC} = \text{AUROC}(\text{M1}) - \text{AUROC}(\text{M0})$ and likelihood-ratio $p$-value.
   - **Dark Memories (`TEST_DARK_MEM`):** Extract $B$'s unlocked reference neuron state $a_B^{\text{ICL}}$ (under the 3-shot ICL or paraphrase prompt that $B$ passes). Test whether rotated donor key $\hat{z}_B$ aligns with $a_B^{\text{ICL}}$ (above $a_B^{\text{direct}}$ and `shuffled_R`) and predicts binary dark-memory unlocking (`Y_unlock`) via the exact same M1 vs. M0 nested AUROC test.

4. **E1.4 — Causal Sufficiency: Missing-Neuron Restoration Rescue on Failed Swaps:**
   - Restrict to `TEST_BOTH_KNOWN` facts where self-swap **succeeded** but rotated donor key $\hat{z}_B$ **failed** ($n_{\text{fail}} \approx 200\text{–}400$ per pair).
   - Keeping $\hat{z}_B$ swapped at $\ell_B$, restore the top-$k$ missing recipient neurons ($k \in \{16, 64, 256\}$ across layers $[\ell_B, \ell_B + 4]$) ranked by target-minus-swap J-lens deficit $\Delta \text{attr}_j = (a_{B,j}^{\text{target}} - a_{B,j}^{\text{swap}}) \langle g_B, w_{B,j} \rangle$ (`restore_native_k`).
   - **Three mandatory controls (ALL energy-matched on $\|\delta a_B\|_2^2$):**
     1. `restore_rot_q2pi_k`: top-$k$ deficit coordinates in the $Q_{2\Pi}$-rotated recipient hidden basis, rescaled to exact $\|\delta a_B^{\text{native}}\|_2^2$.
     2. `restore_random_k`: $k$ random recipient neurons rescaled to exact $\|\delta a_B^{\text{native}}\|_2^2$.
     3. `restore_no_key_k`: identical native $k$-neuron patch applied **without** swapping $\hat{z}_B$ (measures standalone neuron effect vs. synergy with $\hat{z}_B$).

5. **E1.5 — Cross-Family `W_down` Dictionary Alignment Under $R$:**
   - Map unit-normalized donor write columns $\hat{u}_j^{(A \to B)} = R w_j^A / \|R w_j^A\|_2$ into recipient space and compare against recipient unit columns $u_m^B = w_m^B / \|w_m^B\|_2$ (across all neurons AND across top-512 fact-active J-lens neurons):
     - **Metric A:** Mean max absolute cosine $\frac{1}{|S|} \sum_{j \in S} \max_m |\langle \hat{u}_j^{(A \to B)}, u_m^B \rangle|$.
     - **Metric B:** Optimal 1-to-1 linear-sum-assignment (Hungarian) mean absolute cosine on the top-512 fact-active donor & recipient neurons.
   - **Exact Subspace-Preserving Null (`W_down_A @ Q_{2\Pi}^T`):** Applying $Q_{2\Pi}$ to donor's hidden index BEFORE $R$ preserves $100\%$ of the singular spectrum, Frobenius norm, and write-subspace geometry of $R W_{\text{down}}^A$, isolating pure **canonical neuron-axis convergence**; `random_orth_R @ W_down_A` isolates subspace alignment!

6. **E1.6 — Relation Disaggregation Resolving *Plato's Key* vs. *Anthropic Part 1 App. D*:**
   - Full $2 \times 2 \times 2$ factorial evaluation on `TEST_BOTH_KNOWN`:
     - **Relation Class:** Type-I (capitals/countries/athletes/people) vs. Type-II (`book→author`, `film→director`, `pip_package→import`).
     - **Swap Position:** `last_subj` ($t_{\text{subj}}$) vs. `ans_pos` ($t_{\text{ans}}$).
     - **Depth Window:** `early_mid` (15%–45% depth) vs. `late` (55%–88% depth).
   - Tests the exact interaction predicted by reconciling both papers: Type-I transfers at `(last_subj, early_mid)`; Type-II collapses at `(last_subj, >50% depth)` and shifts to `(ans_pos, late)` — testing whether *Plato's Key*'s `book→author` transfer at `last_subj` early-mid occurs via subject-key transport into $B$'s late MLPs, whereas *value* grafting (Phase 2) requires `late` layers at `ans_pos`!

---

### Phase 2 — Beyond Plato's Key: Zero-Gradient Weight-Level Cross-Family Transplantation (~8–12 GPU-h)
Evaluated strictly on **`TEST_TRULY_ABSENT`** (`G2_N_ABSENT`: **$n \ge 300$ verified truly absent facts per direction**; primary evaluation on **held-out paraphrase template `T1`**, with `T0` also logged).  
Directions: `Llama-3.1-8B → Qwen2.5-7B`, `Qwen2.5-7B → Llama-3.1-8B`, `Qwen2.5-14B → Llama-3.2-3B`, and `Llama-3.1-8B → OLMoE-1B-7B`.

#### 4.1 Two Deployment Regimes
- **Regime 2A (Per-Fact Weight Surgery, $m = 1$):** For each truly absent fact $i \in \{1, \dots, n\}$, select $S(i)$ from donor $A$ on `T0` only, mount static weights into $B$ (`all_pos`), evaluate fact $i$ on held-out `T1` (and `T0`), plus `Ret_known` ($N_{\text{ret}} = 200$: 100 same-rel + 100 other-rel) and `KL_wiki` (64 WikiText-103 windows).
- **Regime 2B (Multi-Fact Batch Subnetwork Transplant, $m \in \{10, 50\}$):** Select ONE unified static neuron set $S_{\text{batch}}$ (top-$K$ aggregated J-lens attribution across $m$ absent facts from donor `T0`, total budget $K \in \{64, 256, 1024\}$), mount that ONE static graft into $B$, and evaluate ALL $m$ absent facts simultaneously on `T1`, plus `Ret_known`, `KL_wiki`, and `S_off`.

#### 4.2 Exact Arms & Triple-Matching (Eliminating `SCALEREGIME`'s `svd_within` Confound!)
Sweep sparse budgets $k \in \{16, 64, 256, 1024\}$ per grafted layer (for `single_best`, `band_subj_mid`, and `band_dual_stage`).

| # | Arm Name | Exact Mathematical Operator in Recipient Space | Parameter / Rank-Share / Energy Matching |
|---|---|---|---|
| **1** | `native_topk_jlens` | $\Delta x_B = s_{\text{push}} R W_{\text{down}}^A[:, S_{\text{jlens}}] a_{S_{\text{jlens}}}(\hat{x}_A)$ | Reference arm: $k$ neurons ($P_{\text{graft}} = 3 k d_B$), neuron share $f = k / d_{\text{act}}^A$, reference write energy $E_{\text{ref}}(i) = \|\Delta x_B^{(\text{jlens})}(i)\|_2^2$. |
| **2** | `native_topk_act` | Same operator with $S_{\text{act}}$ = top-$k$ by $|a_j - \bar{a}_j^{\text{null}}|\|W_{\text{down}}^A[:, j]\|_2$ (blind to J-lens $g_{\ell_A}$) | Exact match on $k$, $P_{\text{graft}} = 3 k d_B$, $f = k/d_{\text{act}}^A$; run BOTH raw AND iso-energy matched ($\|\Delta x_B\|_2 = \sqrt{E_{\text{ref}}}$). |
| **3** | `rot_hidden_q2pi` | $s_{\text{push}} R W_{\text{down}}^A Q_{2\Pi}^\top M_{S_{\text{rot}}} Q_{2\Pi} a(\hat{x}_A)$, where $S_{\text{rot}}$ = top-$k$ J-lens coordinates in $Q_{2\Pi}$ basis | Exact match on kept write-basis count $k$ and fraction $f = k/d_{\text{act}}^A$ (strictly *more* read params than Arm 1, conservative against native!); run BOTH raw AND iso-energy matched. |
| **4a** | `svd_matched_rank_share` *(Primary SVD)* | $W_{\text{down}}^A = U_W \Sigma_W V_W^\top$ (rank $r = \min(d_A, d_{\text{act}}^A)$); keep $k_{\text{svd}}^{\text{share}} = \max(1, \lfloor \frac{k}{d_{\text{act}}^A} \cdot r \rfloor)$ singular components selected by J-lens attribution $\sigma_q \langle g, u_q \rangle (v_q^\top a)$ | **Eliminates `SCALEREGIME`'s `svd_within` confound:** exact match on **kept rank share** $k_{\text{svd}}^{\text{share}}/r = k/d_{\text{act}}^A$ (also logs effective-rank share $k_{\text{svd}}^{\text{eff}} = \lfloor \frac{k}{d_{\text{act}}^A} r_{\text{eff}} \rfloor$)! Run BOTH raw AND iso-energy matched. |
| **4b** | `svd_matched_k` *(Secondary SVD)* | Keep $k_{\text{svd}} = k$ singular components (strictly for $k \le r/4$, BOTH static top-$\sigma$ and J-lens-selected) | Exact match on write-rank $k$; plotted on Pareto frontier against BOTH $k_{\text{keep}}/r$ and total parameter count $P_{\text{total}}$. |
| **5a** | `full_mlp_graft_add` | Full donor MLP ($S = \{1,\dots,d_{\text{act}}^A\}$) added in parallel: $x_B + \text{MLP}_B(x_B) + \alpha \Delta x_B^{\text{full}}$ ($\alpha \in \{0.25, 0.5, 1.0\}$ calibrated on `POOL_VAL`) | Full-layer upper bound on additive cross-family MLP capacity. |
| **5b** | `full_mlp_graft_replace` | **Replaces** recipient MLP: $x_B + \Delta x_B^{\text{full}}$ | Clean zero-energy-doubling test of whether a frozen donor MLP can substitute for a recipient MLP under $R$. |
| **6a** | `random_k_neurons` | $k$ random donor neurons (matched to layer/norm bin) | Exact match on $k, P_{\text{graft}}$, AND iso-energy matched to $E_{\text{ref}}$. |
| **6b** | `wrong_subject_same_rel` | Mount $S(i')$ selected for a *different* absent fact $i' \neq i$ of the **same relation** | Catches constant-answer collapse & relation-prior inflation! |
| **6c** | `shuffled_R` | Exact Arm 1 (`native_topk_jlens`) using $R$ fit on randomly permuted `(subject_A, subject_B)` pairs | Destroys semantic correspondence while keeping training-data marginals. |
| **6d** | `random_orth_R` | Exact Arm 1 using Haar-random semi-orthogonal $R_{\text{rand}}$ ($R_{\text{rand}} R_{\text{rand}}^\top = I$ or $R_{\text{rand}}^\top R_{\text{rand}} = I$) | Exact geometric norm/isotropy null. |
| **6e** | `platos_key_act_swap` | Exact Plato's Key activation swap $\hat{z}_B$ evaluated on `TEST_TRULY_ABSENT` | **Mandatory reference ceiling check:** MUST score $\le 3\%$ on `TEST_TRULY_ABSENT` (proving these facts truly cannot be unlocked by key-swapping alone!). |

#### 4.3 Simultaneous 3-Axis Evaluation & Viability Constraints
Every Phase 2 arm MUST report all three axes jointly (and raw decoded strings saved in strict `\n`-only JSONL):
1. **Transplant Efficacy:** `Acc_multi(T1)` (primary held-out paraphrase), `Acc_multi(T0)`, `Acc_top1(T1)`, and `ΔLogP(T1)`.
2. **Known-Fact Retention (`Ret_known`):** $\text{Acc}_{\text{known}}^{\text{graft}} / \text{Acc}_{\text{known}}^{\text{base}}$ on $N_{\text{ret}} = 200$ disjoint `TEST_BOTH_KNOWN` facts (reported jointly AND split into `Ret_same_rel` [100] and `Ret_other_rel` [100]).
3. **Off-Target Spillover (`KL_wiki` & `S_off`):**
   - `KL_wiki`: mean token-level forward KL $D_{\text{KL}}(p_B^{\text{base}} \| p_B^{\text{graft}})$ across 64 sealed WikiText-103 windows (128 tokens each, `fp32` logits).
   - `S_off`: causal off-target spillover ratio matching `SCALEREGIME` I3:
     $$S_{\text{off}} = \frac{\mathbb{E}_{j \in \text{Known}}\!\left[|\Delta \log p_B(y_j \mid x_j)|\right]}{\max\!\left(\mathbb{E}_{i \in \text{Absent}}\!\left[\Delta \log p_B(y_i^* \mid x_i)\right],\, 10^{-4}\right)}$$
   - **Clean-Transplant Viability Floor:** An arm counts as a *clean* transplant only if $\text{Ret}_{\text{known}} \ge 0.90$, $\text{Ret}_{\text{same\_rel}} \ge 0.85$, AND $\text{KL}_{\text{wiki}} \le 0.15$ nats.

---

## 5. Statistical Inference Plan

1. **Clustered Bootstrap CIs (Accounting for Shared Answers/Relations):**
   - Facts sharing an answer entity $y^*$ (e.g., multiple books by the same author or athletes in the same sport) are correlated. All primary CIs use **10,000-draw stratified cluster bootstrap** (`SHA256`-seeded, percentile 95% CI), resampling **answer-entity clusters** within relation strata.
   - All pairwise arm differences ($\Delta\text{Acc}$, $\Delta\text{LogP}$, $\Delta\text{AUROC}$, $\Delta\text{WAO}$, $\Delta\text{cosine}$) use **paired** cluster resampling across identical fact sets.
2. **Hypothesis Testing & Multiple-Comparison Control:**
   - **Family-wise $\alpha = 0.05$ via Holm-Bonferroni correction** applied separately within each pre-registered confirmatory family:
     - *Family F1 (Phase 1 Neuron/Router Alignment & Prediction):* paired cluster-bootstrap + DeLong tests for M1 vs. M0 $\Delta\text{AUROC}$ (known & dark memories), `restore_native_k` vs. `{restore_rot_q2pi_k, restore_random_k, restore_no_key_k}`, and `R @ W_down_A` vs. `R @ W_down_A @ Q_{2\Pi}^T`.
     - *Family F2 (Phase 1 Relation Disaggregation):* cluster-robust logistic regression testing `Type (I vs II) × Position (subj vs ans) × Depth (early_mid vs late)` three-way interaction.
     - *Family F3 (Phase 2 Absent-Fact Transplantation):* paired cluster-bootstrap + exact McNemar's test (on subject-unique pairs) comparing `native_topk_jlens` against `{platos_key_act_swap, random_k_neurons, wrong_subject_same_rel, shuffled_R, random_orth_R}` (existence of transplant) and against `{native_topk_act, rot_hidden_q2pi, svd_matched_rank_share, full_mlp_graft}` (mechanistic specificity).
3. **Minimum Detectable Effect & Power ($n = 300$ per direction):**
   - Against a control ceiling of $\le 3\%$, $n = 300$ gives $> 99\%$ power ($\alpha_{\text{Holm}} = 0.005$, two-sided) to detect a $+7$ pp transplant gain ($10\%$ vs $3\%$), and $> 85\%$ power to detect a $+6$ pp mechanistic separation between paired arms (e.g., `native_topk_jlens` $20\%$ vs `rot_hidden_q2pi` $14\%$, assuming $\le 15\%$ discordant pairs).

---

## 6. Outcome A / B / C Decision & Falsification Table

| Outcome | Phase 0 Gates | Phase 1 (Inside Plato's Key) | Phase 2 (Absent-Fact Weight Graft, `n >= 300`) | Scientific Verdict & Next Action |
|---|---|---|---|---|
| **A1 — Sparse-Neuron Cross-Family Weight Transplantation** *(Strongest Positive)* | **ALL PASS** (`G0_REPRO`, `G0_IDENT`, `G0_PLANTED >= 90%`) | Neuron/router overlap $\ge 3\times$ null; M1 beats M0 ($\Delta\text{AUROC} \ge +0.03$, Holm $p<0.05$); `restore_native_k` rescues $\ge 30\%$ failed swaps & beats `restore_rot_q2pi_k` by $\ge +10$ pp; `R @ W_down_A` beats `Q_{2\Pi}` null (Holm $p<0.01$); Type-I vs Type-II interaction $p < 0.01$. | `platos_key_act_swap <= 3%`; `native_topk_jlens` hits **$\ge 15\%$ `Acc_multi(T1)`** (lower 95% CI $\ge 10\%$, $\ge 5\times$ all controls), clears viability floor ($\text{Ret}_{\text{known}} \ge 0.90$, $\text{KL}_{\text{wiki}} \le 0.15$), AND **beats `rot_hidden_q2pi` & `svd_matched_rank_share`** at matched energy/rank-share (Holm $p<0.05$). | **BREAKTHROUGH:** Proves cross-family Procrustes aligns not just keys but functional MLP neurons, enabling zero-gradient sparse weight-level knowledge grafting beyond Plato's Key. Proceed to Regime 2B scaling ($m=50$) & paper writeup. |
| **A2 — Subspace / Full-MLP Cross-Family Weight Transplantation** *(Positive, Basis-Agnostic)* | **ALL PASS** | Phase 1 shows strong transfer & relation disaggregation, but neuron-axis privilege is weak/mixed. | `platos_key_act_swap <= 3%`; `full_mlp_graft` or `svd_matched_rank_share` achieves **$\ge 15\%$ `Acc_multi(T1)`** cleanly ($\text{Ret} \ge 0.90$, $\text{KL} \le 0.15$) while `native_topk_jlens` ties or loses to `rot_hidden_q2pi`/`svd_matched_rank_share`. | **HIGH-IMPACT DISCOVERY:** Zero-gradient cross-family weight transplantation works at the **low-rank MLP subspace / full-module level**, NOT via privileged single neurons (consistent with `SCALEREGIME`'s dense `SVD << Native` regime!). |
| **B1 — Phase 1 Anatomy Confirmed; Partial / High-Spillover Phase 2 Graft** | **ALL PASS** | Decisive Phase 1 mechanistic anatomy (neuron/router overlap, causal rescue, and Plato's Key vs. Anthropic App. D resolution all confirmed). | Phase 2 yields significant $\Delta\text{LogP} > +1.0$ nat (Holm $p<0.01$) or $5\text{–}15\%$ `Acc_multi(T1)`, OR $>15\%$ only with viability breach ($\text{Ret} < 0.90$ or $\text{KL} > 0.15$), OR works on `TEST_DARK_MEM` but $<5\%$ on `TEST_TRULY_ABSENT`. | **PUBLISHABLE MECHANISTIC PAPER:** Complete anatomy of Plato's Key + exact characterization of the **key-alignment vs. value-write bottleneck** (quantifying why uncalibrated weight grafts leak `S_off` or fail absent-value readout). |
| **B2 — Phase 1 Anatomy Confirmed; Clean Negative on Cross-Family Absent-Fact Weight Graft** | **ALL PASS** *(Crucial: `G0_PLANTED >= 90%` rules out code bugs!)* | Decisive Phase 1 anatomy + E1.5 explains the failure (e.g., keys align while `W_down` value-writes/unembedding directions diverge across tokenizers). | ALL Phase 2 arms score **$< 5\%$ `Acc_multi(T1)`** and $\Delta\text{LogP} \le +0.5$ on `TEST_TRULY_ABSENT` (despite `G0_PLANTED >= 90%`). | **SHARP NEGATIVE DISCOVERY:** Proves a fundamental **Key–Value Asymmetry** in the Platonic Representation Hypothesis: keys are rotationally interchangeable across LLM families, but weight-level value writes are NOT transferable via residual Procrustes alone. |
| **C1 — Instrument / Calibration Failure** *(Hard Stop)* | **ANY FAIL** (`G0_REPRO`, `G0_IDENT`, or `G0_PLANTED`) | *Do not run.* | *Do not run.* | **HARD STOP:** Fix Procrustes solver, hook precision, tokenizer alignment, or planted-twin math before spending Phase 1/2 compute. |
| **C2 — Full Falsification of Cross-Family Neuron Convergence** | **ALL PASS** | Neuron/router overlap adds **no** predictive power over Euclidean distance ($\Delta\text{AUROC} < +0.01$, n.s.); `restore_native_k` fails to beat `restore_rot_q2pi_k`; `R @ W_down_A` fails to beat `R @ W_down_A @ Q_{2\Pi}^T`. | ALL Phase 2 arms $< 5\%$ (or `rot_hidden_q2pi` $\ge$ `native_topk_jlens`). | **CLEAN FALSIFICATION:** Refutes cross-family neuron-basis convergence; Plato's Key is strictly a basis-invariant residual-subspace geometry phenomenon. Pivot away from cross-family neuron grafting. |
