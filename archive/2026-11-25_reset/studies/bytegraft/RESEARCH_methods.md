# RESEARCH_methods: method catalog for the weight-patch program, 2026-11-05

Playbook for rounds on a fixed scoreboard. Nothing was run. No weights were read. Text and metadata only.

Tags. `[S]` a named source states it, with section or table. `[C]` computed here from text or metadata. `[I]` my inference,
tested by nobody. Numbers from parent files are cited to the file. Read levels are in "Sources with read level". A source
marked "search summary" is a lead, and its claims are reported as what the summary says.

Ids. A1 to A14, CH1 to CH15 and K1 to K17 are this file's. "Critic" ids are from `review_2026-11-05_critic_v1.md`. I1 to I31 are from `LIT_surgery.md`.
Other bare ids (S, D, G, H, M) and any id followed by "in `IDEAS.md`" are from `IDEAS.md`.

Notation. S = `Bolmo-1B-Stage1` (recipient). F = `Bolmo-1B` (donor). Δ = F − S. P = patch. θ = S + P. One neuron n owns row n
of `gate_proj` and `up_proj` and column n of `down_proj`. 1B: H 2048, I 8192, 16 layers. 7B: H 4096, I 11008, 32 layers
(`RESEARCH_bolmo.md` Q5). Layout is post-norm: `h = h + RMSNorm(branch(h))`, with no bias terms (Q5).

Written under the program's rule: everything is a lesson. Each limit below says what a method was tried on, how it fell
short there, and what to try next. Numbers and limits are exact and scoped to the tested conditions.

---

## Answer

**Yes: fix the stored positions, hold everything else fixed, and fit only the patch values. The smallest gradient-fitted patch I found
published is 688K values, 0.04% of the model, which took Qwen2.5-1.5B from pass@1 0.233 to 0.482 against the donor's
0.492** (2605.06241 Table 4). That was an RL math donor. My searches found no patch of this kind for a character skill.

1. **How to pass gradients after a merge.** Use a masked fit: support fixed, values free, loss = KL to the donor on the skill's
   contexts plus KL to the recipient on ordinary text, weight decay 0, F32 values. Recipe in "Default coherence step".
2. **What the loss should be.** In the direct contrast I read, KL to a teacher beat plain cross-entropy at every adapter rank on
   knowledge injection (2412.14964 Table 2, Fig. 6). ReasonMaxxer's anchor is KL to the base outside decision points, at weight 0.2
   (2605.06241 Eq. 7, App. B).
3. **How to pick the support.** Learned L0 gates beat magnitude pruning of a dense delta at equal size: GLUE average 79.4 and 80.6
   against 75.5 at 0.5% of parameters (2012.07463 Table 1). Iterated reset-and-retrain reached 99% sparsity at 17.4 where one shot
   gave 13.1 (2406.16797 Table 1). Stage 2 has already paid for the first phase of that recipe on Δ.
4. **What is special here.** RMSNorm sits on every branch output, so branch scale is reset at each position. REPAIR's variance
   collapse has less room to compound [I]. The writable part is the gain vector: 65,536 values on branch outputs at 1B, already in
   the checkpoint, and multiplicative fits of that form lowered forgetting where additive adapters raised it (2604.04516 abstract).
5. **What can mislead us.** Greedy keep-if-better loops overstated held-out accuracy by 13 to 20 points on 16 selection items and by
   1 to 5 on 256 (2610.09239 abstract). CUTE items can be regenerated, so each round can use a fresh check set.

---

## Cost basis and size unit

**Hardware.** One 48 GB GPU, default `g6e.2xlarge` (`RESEARCH_bolmo.md` F12). Rates below are H100 rates from `RESEARCH_repair.md`
§8. The L40S factor is unmeasured, and round 1 measures it. Multiply every GPU-h below by that factor.

| item | 1.5B | 7.6B | source |
|---|---|---|---|
| weights F32 | 5.9 GB | 30.5 GB | `RESEARCH_bolmo.md` Q8 |
| weights, grads, 2 Adam moments, dense F32 | 23.5 GB | 122.1 GB | [C] |
| same, dense BF16 | 11.8 GB | 61.1 GB | [C] |
| training rate, 1M tokens | 0.010 GPU-h | 0.044 GPU-h | [C] from 99.7M and 22.7M per GPU-h |
| all of Stage 2's estimated CUTE-style share, 17M tokens | 0.17 GPU-h | 0.76 GPU-h | `RESEARCH_repair.md` §8 |
| one 10 MB forward pass (E) | 0.04 GPU-h | 0.2 GPU-h | `RESEARCH_repair.md` §8 |
| `check` by `decode`, 2,400 CUTE items | about 0.04 GPU-h | about 0.16 GPU-h | [C] from critic C5, 72 s per 300 items at 7B, scaled by rate |
| SVD of all 2D tensors of Δ | 0.05 GPU-h | 0.4 GPU-h | `RESEARCH_repair.md` §8 |
| index-form patch training | 20 bytes per value | 20 bytes per value | [C] value, gradient, 2 moments, one 4-byte index |

So on one 48 GB GPU, dense F32 Adam fits at 1.5B and needs 122 GB at 7.6B. The next step at 7.6B is index form: hold fixed tensors
in BF16 and patch values in F32, as SpIEL did (2401.16405 App. C). SpIEL also shows that gradients for active entries need no dense
gradient: entry (r, c) is `X[:, r]ᵀ (∂L/∂Y)[:, c]` (App. E). A patch of 10⁸ values then costs 2 GB [C].

**Size unit.** Follows critic T1. The patch applies to S alone, with no donor present. Primary unit: F32 stored numbers.

- Sparse: k values.
- Low-rank: (m + n)·r values.
- Gain: one value per changed gain.
- Report beside it: changed entries, neurons touched, Frobenius norm, tensors touched, and bits with indices. LoTA counts 40 bits per
  value, 32 for the value and 8 for delta-coded indices (2406.16797 §5.2).

**Inside the support** means: same indices for sparse; same tensors and same rank for low-rank; same gain vectors for gains.

**Coherence meters.** Cheap reads of whether a merge holds together, used by every family below.

| meter | read | source |
|---|---|---|
| variance ratio per layer | patched variance over parent variance, per layer | REPAIR Fig. 2 method |
| realized over intended logit change | how much of an edit survives to the head | Exp 9 lost about three quarters in layers 8-17 (`LIT_surgery.md` I11) |
| KL to S on ordinary text | retention | 2605.06241 Eq. 7 |
| predictor against head parse | G7 in `IDEAS.md` | `RESEARCH_bolmo.md` Q5 |
| off-language signature | A13 in `IDEAS.md` | `mechanics` results via `IDEAS.md` |

---

## A. Coherence after direct weight edits

Each family has the same fields. "Donor link" says how the method uses F, which answers critic T3.

### A1. Activation renormalization: REPAIR and its RMSNorm form

- **What it does.** Sets each channel's mean and std after a merge to the interpolation of the parents' values. It corrects variance
  collapse: at α = 0.5, Var(Xα) = (0.5 + 0.5·corr)·Var(X1), and corr of about 0.4 gives a 30% drop that compounds with depth (2211.08403 §3.2).
- **Recipe as published.** §4 conditions: E[Xα] = (1−α)E[X1] + αE[X2], std(Xα) = (1−α)std(X1) + αstd(X2). Exact variant §4.2: wrap each target
  module in a BatchNorm whose affine weight and bias are those targets. Pass about 5,000 examples through the merged model in train mode. Fix the statistics
  and fold them into the weights. Closed-form variant §4.1: β = target std over the Eq. 5 std, no forward pass in the merged model. It was
  effective on deep MLPs and fell short on ResNet50 on ImageNet, where the exact variant was needed. Apply to all layer outputs and to each
  residual block's output: on ResNet50 that moved the midpoint 53.2 to 56.5 (§5.2).
- **Form for RMSNorm and post-norm [I].** RMSNorm output is g ⊙ x / rms(x) at each position, so branch norm is reset at every position and scale
  loss has less room to compound. What remains is per-coordinate shape. Write it into the gains: `g_i ← g_i · σ_target,i / σ_patched,i`, on
  `post_attention_layernorm` and `post_feedforward_layernorm`, taking σ across positions on ordinary text. There is no bias term, so means stay
  unfixed. If means matter, the next step is a small bias vector stored in the patch. Neuron-level form: rescale `down_proj` column j by β_j. That
  writes H entries per column, so prefer gains.
- **Data.** Ordinary text. REPAIR used about 5,000 examples. EBFT used 256 sequences of 1,024 tokens for a block-level fit (2402.12419 §3), and AIM 256
  sequences (`RESEARCH_repair.md`).
- **Cost.** Forward only, one E per fit: 0.04 and 0.2 GPU-h. A few MB of statistics.
- **Support.** Stays in support only if the patch already owns those gains. Otherwise it adds up to 4,096 values per layer at 1B, 8,192 at 7B [C].
- **Donor link.** Uses F's statistics as a target, or S's as a retention target.
- **Evidence.** ImageNet ResNet50 barrier 76% to 20% (Fig. 1). CIFAR-10 ResNet18 midpoint 66.0 to 94.1 (§4.2). LayerNorm ResNet20, 8× width: 90.3 to 93.2;
  BatchNorm same width: 32.3 to 94.4 (§5.1). LayerNorm networks are "unique in reaching a relatively low barrier before REPAIR" (Fig. 4).
- **Tried on, fell short, next.** Tried on CNNs and MLPs. No transformer was tested there, and a search under transformer and post-norm terms found no
  renormalization after a merge. On LayerNorm ResNets the gain from REPAIR was about 3 points against 62 for BatchNorm, so expect a small gain here. A
  small residual patch has a far smaller Δ than a midpoint of independent models, so the first read is the variance ratio, which may sit near 1.
- **If this falls short, the next move is** to fit the same gain vectors by gradient (A13), since a gradient fit sees the skill and a statistics match does not.

### A2. Masked or projected gradient steps on the support

- **What it does.** Optimizes only the patch's values with everything else held fixed.
- **Sparse recipe.** Multiply the gradient by a binary mask before the optimizer step (2406.16797 Alg. 1 lines 13-15; 2110.07560 §3.1). LoTA: RMSProp defaults, LR
  1e-6, batch 32, gradient clip 1 per parameter group, no extra tuning (App. A.2). SpIEL index form: keep indices η and values ϕ, `θ' = scatter-add(ϕ, η, θ)`,
  update ϕ only (Alg. 1). AdamW, 2 epochs, batch 128, warmup 3%, LR 1e-4 at 7B, 1e-5 at 13B, L2 on ϕ λ = 30, base stored BF16 and ϕ stored F32 (Table 4, App. C).
- **Low-rank recipe.** Fit factors of fixed rank. LoRA on GSM8k in LoTA's runs: rank 64, α 32, LR 1e-4 (2406.16797 App. A.2). For a patch born from SVD of Δ [I]: A = U_r √Σ_r, B = √Σ_r V_rᵀ
  as initial values, then train A and B. Size stays (m + n)·r. A tighter form trains only an r × r core with U and V held fixed, which needs r² values for the fit
  but keeps U and V in the patch.
- **Sparse plus low-rank.** RoSA trains both jointly. LLaMA2-7B at about 41M values, one epoch of GSM8k: FFT 32.3, LoRA r16 28.4, sparse only 26.2, RoSA r12 + 0.15% 31.2 (2401.04679 Table 1).
- **Two practical traps [I].** Decoupled weight decay moves every entry a mask should hold still, so set it to 0, or use index form with L2 on ϕ. BF16 rounds small updates
  away (critic C15), so keep patch values in F32 and add them in F32.
- **Data.** Skill data, for example the public CUTE-style shard, disjoint from held-out words (`RESEARCH_bolmo.md` Q4). Ordinary text for the anchor.
- **Cost.** 1M tokens = 0.010 and 0.044 GPU-h. All 17M tokens of CUTE-style data = 0.17 and 0.76 GPU-h.
- **Support.** Yes, by construction.
- **Donor link.** None by itself. The mask or the targets carry the donor.
- **Evidence.** LoTA at 90% sparsity against FFT and LoRA: GSM8k Mistral 59.3, 59.8, 57.0; instruction following 19.0, 19.0, 15.3 (Table 3). SpIEL-AG at Llama2-7b: GSM 23.0 against LoRA 22.0
  and FullFT 34.5 on Tülu v2, so it tracks LoRA and trails full fine-tuning on that mixture (Table 1). SpaRTA, random mask: IMDB accuracy at 0.05% density 96.3 against Full FT 96.9 on
  gemma-2b (Table 4). Its best placement at 1.25M values was attention value and output matrices (Table 3).
- **Tried on, fell short, next.** One-shot masks at 99% from a dense task vector: 13.1 against 19.0 (2406.16797 Table 1). Next: iterate the mask (A11). Sparse-only at 41M on GSM8k: 26.2 against 31.2 with a low-rank part (2401.04679 Table 1). Next: give the
  patch format both forms. All of these evaluate skills of a kind the base partly holds. A skill near the floor, as CUTE at S, has not been tested at these sizes. Next: round 2 of this plan.
- **If this falls short, the next move is** to change the loss before changing the support: swap CE for teacher KL (A6), then add the anchor (A7).

### A3. Fit a block between fixed neighbours

- **What it does.** Lets the layers around a replaced block adapt, so the interface fits.
- **Recipe as published.** NOT §3.4.1 direct replacement: train donor layers plus one layer on each side, the rest held fixed, 3-5 epochs (§3.6). §3.4.2 bridges: `ψ(h) = hW + b`, initialized to identity, 1 epoch on bridges then 2 on bridges and donor. MoT: split
  into K blocks, train each inside a fixed shape-compatible aligner, recompose, then a short end-to-end pass (2608.13277 §2). Default K = 2, 4-layer aligner, AdamW.
- **Data.** Skill or general text. NOT used 100 to 2,000 examples. MoT used 33.6B tokens in its baseline.
- **Cost.** One neighbour layer is 67.1M values at 1B and 202.4M at 7B [C]. Backward through the block.
- **Support.** Full-layer re-tune grows the patch by about 4.6% of the model per layer at 1B [C]. Forms that hold size [I]: neighbour gains only, 2 × H per neighbour; a rank-r `o_proj` update on the neighbour; or a diagonal bridge, which equals a gain edit.
- **Donor link.** Uses F's block values.
- **Evidence.** MoT, 1.3B model on C4: monolithic perplexity 15.0, cold composition 19.3, plus 15k adaptation steps 15.9, quality parity 15.0 (Table 1). No aligner 38.9, aligner 20.3 or 19.3 (Table 2). NOT Table 10: direct replacement perplexity 27.5 to 31.3 against bridge 37.9 to 41.5. `LIT_surgery.md` §3 marks NOT's numbers as not quotable
  (perplexity 1.00 in Table 3, inconsistent donor values, one seed). Use the design, and leave its numbers out of any claim.
- **Tried on, fell short, next.** Cold composition without a shared frame reached 38.9 against 15.0 (MoT Table 2). S and F share a frame, since F grew from S, so the mismatch should be far smaller [I]. Bridges trailed direct replacement in NOT's own table. Next: gains first, as the smallest bridge.
- **If this falls short, the next move is** to admit one neighbour `o_proj` at rank 8 into the patch and pay for it in size, then let gates (A12) remove what is not needed.

### A4. Closed-form re-solve of a downstream matrix

- **What it does.** Treats a linear map as an associative memory. Solves for the change that adds new key-to-value pairs while holding old ones.
- **Recipe as published.** MEMIT Eq. 14: `Δ = R K₁ᵀ (C₀ + K₁K₁ᵀ)⁻¹`, with R = M₁ − W₀K₁ and C₀ = λ E[kkᵀ]. GPT-J: layers 3 to 8, λ = 15,000, covariance on 100,000 Wikitext samples in fp32. GPT-NeoX: layers 6 to 10, λ = 20,000. Spread the update across layers and re-collect activations after each layer (Fig. 4, App. B.4).
  Target z_i found by 25 gradient steps at LR 0.5, clamped to ¾ of the hidden norm. EMMET is the equality-constrained form of the same objective (2403.14236 abstract). AlphaEdit projects the update: SVD of K₀K₀ᵀ, keep eigenvectors below 1e-2, P = ÛÛᵀ, then ΔP (2410.02355 §3.2, footnote 1).
- **Re-solve inside a fixed support.** SparseGPT Eq. 2: for a row with mask M, `w_M = (X_M X_Mᵀ)⁻¹ X_M (w X)ᵀ`, with damping (XXᵀ + λI)⁻¹ (2301.00774 §3.1). This is the exact tool for "compensate inside the support". HomoHabilis Exp 9 used ridge least squares on layer 23's `down_proj` for 128 neurons, and re-solved after upstream edits made recorded activations stale (`LIT_surgery.md` I4).
- **Form for post-norm [I].** `down_proj` output passes through RMSNorm, so "a change in one neuron's output is rescaled by all others" (`RESEARCH_bolmo.md` Q5). The solve is approximate. Run 2 or 3 rounds: solve, forward, recompute R. For a body patch, take targets from F with a forced `boundary_mask`, so both models read one parse.
- **Data.** Skill contexts for K₁ and ordinary text for C₀.
- **Cost.** One forward pass, plus c² floats per support of c columns. Full I covariance is 268 MB per layer at 1B and 485 MB at 7B [C]. Solves take seconds [I].
- **Support.** Yes, when the solve is restricted to support columns. MEMIT's unrestricted Δ has rank up to the number of keys and writes a dense matrix.
- **Donor link.** Uses F's outputs as targets (S5 in `IDEAS.md`), or none.
- **Evidence.** MEMIT 10,000 zsRE edits on GPT-J: efficacy 96.7, paraphrase 89.7, specificity 26.6 against base 27.0 (Table 1). AlphaEdit: average gain 36.7% across locate-then-edit methods (abstract). Exp 9 closed-form recipe with no LLM 41% held-out, Opus v2 closed-form circuit 86%, LoRA 79% (`LIT_surgery.md` §8.5).
- **Tried on, fell short, next.** Tried on facts: key to value lookup. A skill is a procedure over many contexts, and no published closed-form write adds one. AlphaEdit's protection was reproduced at the original scale and degraded after about 5,000 edits, and newer architectures broke the locate-then-edit assumptions (2606.26783 abstract, §1). Next: use closed form as a polish on values inside a support, with skill contexts as keys.
- **If this falls short, the next move is** to replace the one-matrix solve with a Gauss-Newton step across the whole support (idea K9).

### A5. Layer-output matching to a teacher

- **What it does.** Pulls a hidden state toward a teacher's, usually some layers after the edit.
- **Recipe as published.** Bolmo Stage 1: `L_E = ‖M:n(Pool(E(…))) − M:n(T_subword(x))‖`, with the global layers held fixed, n = 4, weight 1, "substantially outperforming n = 0" (§3.2.1). FitNets: L2 between the teacher's hint layer and a regressor on the guided layer, mid-network, as a first stage (1412.6550 §2.2 Eq. 3). Mai et al.: matching at the target's penultimate layer made heterogeneous vision models stitchable, where matching at the stitch or task loss struggled at shallow positions (2603.12433 abstract). EBFT: for each block in turn, minimize ‖z_teacher − z_sparse‖², LR 2e-4, 256 sequences of 1,024 tokens, total about 30 minutes (2402.12419 §3-4).
- **Attention transfer.** L2 on normalized activation maps, CNNs only (1612.03928 §3). No language-model use read.
- **Data.** Any shared text, since a teacher supplies the target.
- **Cost.** Teacher live needs both models: 11.8 GB at 1.5B. At 7.6B two F32 models need 61 GB, so cache targets to disk, or hold the teacher in BF16 at 45.8 GB total, which is tight [C]. Backward through n layers.
- **Support.** Yes, when combined with A2.
- **Donor link.** Uses F's activations.
- **Evidence.** EBFT on LlamaV1-7B at 70% pruned with Wanda: perplexity 88.84 to 16.88, and at 50%: 7.26 to 6.81 (Table 1). Weight tuning beat mask tuning: 16.88 against 25.90 at 70% (Table 6).
- **Tried on, fell short, next.** At 90% pruned EBFT still sits at perplexity 2,993, so block matching did not rescue extreme sparsity (Table 1). EBFT's teacher is the same model, and our teacher differs in every tensor, so F's hidden state at a layer also carries all of Δ [I]. Next: match on skill contexts only, and only at the head or the last body layer.
- **If this falls short, the next move is** to match head logits instead (A6), which asks nothing about hidden coordinates.

### A6. Distillation restricted to a mask; logit matching on the skill's contexts

- **What it does.** Fits a small patch so the recipient's output distribution matches the donor's on chosen contexts.
- **Recipe as published.** KL-LoRA: `Σ_t KL(π_teacher ‖ π_base+Δ)`. Cache the teacher's top-64 logits on teacher rollouts, temperature 0.6, top-p 0.95, 100 problems, 3 epochs, batch 2, accumulation 8, AdamW LR 1e-4, weight decay 0.01, warmup 10%, dropout 0.05 (2605.06241 §4, App. B Table 5). Prompt distillation: same model as teacher and student with the adapter toggled, KL on answer positions, rollouts at τ = 1.5, AdamW LR 1e-5 (2412.14964 §3-4). Bolmo's decoder loss: temperature-modulated binary cross-entropy with τ = 5 per token, with a CE term at weight 1 (§3.2.1).
- **Form for Bolmo [I].** Head has 520 classes, so no tokenizer mapping is needed. KL over fused classes. Teacher forced on F's own greedy answer bytes and on gold answers. Use a forced `boundary_mask` if the parse differs. Weight positions where S and F disagree (idea K7).
- **Data.** Contexts where the skill is used. No labels needed.
- **Cost.** One teacher pass, about 200 bytes per position for top-32 [C]. Then A2 rates.
- **Support.** Yes, with a mask. Stored size is whatever the mask or rank sets.
- **Donor link.** Uses F's outputs. The patch need not lie inside Δ's span, so report that share (critic T3).
- **Evidence.** Qwen2.5-1.5B to GRPO, MATH-500 pass@1: base 0.233, teacher 0.492, rank 32 QKVO 8.7M values 0.495, rank 16 4.4M 0.492, rank 8 2.2M 0.487, rank 8 `W_O` only 688K 0.482 (Table 4). Four pairs matched at 0.27% to 0.49% of parameters (§4.2). Prompt distillation against supervised fine-tuning on Llama-3-8B: Amazon 86.1 against 75.9, Reddit 79.5 against 69.8 (Table 2), and better at every rank (Fig. 6).
- **Tried on, fell short, next.** The RL case is the favourable one: the teacher promotes a token already in the base model's top 5, mean rank 2.14 to 2.39, on 1.0 to 4.1% of positions (Table 2). A character skill at S may not be in the top 5. First read: run that same table for S and F on CUTE contexts (idea K6). If the donor's tokens sit low in S's ranking, the skill is further from S than RL's math gain, and the budget moves toward larger or local-part patches.
- **Sizes here [C].** Rank 8 on every `o_proj` at 1B is 524,288 values, 0.036%. Rank 32 QKVO at 1B is 8.4M, 0.57%. At 7B 2.1M and 33.5M.
- **If this falls short, the next move is** to raise rank in the head-side parts only, since at 1B the byte path bypasses the body (A3 in `IDEAS.md`), then try the local decoder as the support.

### A7. Retention penalties

- **What it does.** Adds a cost for moving what the old behaviour needs.
- **Recipe as published.** EWC: `Ω = Σ_i F_i (θ_i − θ_A,i)²`, total L_B + λΩ, with empirical Fisher F_i = mean squared per-example gradient (2505.05946 §2). Gemma 2 2B: λ grid {0, 1e2, 1e3, 1e6, 1e9, 1e12}, Fisher from MMLU, AdamW LR 2e-4, 4 hours per λ on 8 H100 (§3). MAS: importance from the gradient of the output's squared L2 norm, on unlabeled data (1711.09601 §1 and method summary). L2-SP: pull toward the pretrained value (1802.01483 abstract). Anchor KL: L = L_dec + 0.2 L_anchor, with L_anchor = KL(base ‖ θ) on non-decision tokens (2605.06241 Eq. 7, Table 6).
- **Hard form.** Project each masked gradient onto the null space of ordinary-text key covariance, as AlphaEdit does to an edit and Adam-NSCL does to training (2410.02355 §3). OGD, A-GEM, GPM project against stored gradients or activation bases. GEM-style constraints inside LoRA are in 2601.02500 (search summary).
- **Cheap Fisher proxy.** F holds `exp_avg_sq` for every parameter at step 150,000 (`RESEARCH_bolmo.md` Q1). A search found no paper that tests saved Adam moments as EWC importance. FAdam frames Adam as natural gradient with a diagonal empirical Fisher, and Kunstner et al. dispute that the empirical Fisher carries second-order information (both search summary). Window is short: β2 = 0.95, about 20 steps. Those moments describe F on the Bolmo mix, so they are a mask prior before they are a penalty [I]. See G2, M4 in `IDEAS.md`.
- **Data.** Retained-skill text. MAS needs no labels.
- **Cost.** Anchor: one extra forward per batch with S's logits cached, or 2× forward. Fisher on support: one pass, k floats.
- **Support.** Yes. Penalties live only on support entries, and anchors add nothing stored.
- **Donor link.** None. It protects S.
- **Evidence.** Gemma 2: with λ = 0 accuracy dropped; for λ > 1e6 GSM8K held; λ > 1e11 froze the model (§4). Search summary of 2022.coling-1.403: EWC's effect can diminish on large pretrained models, and a square-root rescale helps. GAIN reports it dominates EWC on the forgetting-adaptation front (2604.04516 abstract). A very small support is itself retention: LoTA kept instruction following at 15.9 where FFT fell to 0.5 (2406.16797 §1).
- **Tried on, fell short, next.** EWC at 8 H100 for 4 hours per λ is a heavy sweep at full-parameter scale. At a support of 10⁶ entries the penalty is cheap, and its value is unknown there. Anchor KL has the smallest cost and direct evidence. Next: anchor first, Fisher only if retention still falls.
- **If this falls short, the next move is** the hard projection (idea K10), since it holds outputs on the protected keys up to the leak of an approximate null space.

### A8. Curve finding between two solutions

- **What it does.** Finds a nonlinear low-loss path between two models.
- **Recipe as published.** Quadratic Bezier φ(t) = (1−t)²w₁ + 2t(1−t)c + t²w₂. Polygonal chain with one bend. Train c on E over t ~ U(0,1) of L(φ(t)), initializing c at the midpoint (1802.10026 §3; 2210.14102 App. A). LoRA-Curve: segmented Bezier in LoRA space, anchors fixed at independent optima, handles trained (2605.29580 §3.2-3.3). AutoNEB (Draxler 2018) was not read.
- **Form for a patch [I].** Restrict the curve to support coordinates: P(t) = 2t(1−t)c + t²P_F, with c in the support. Weight the skill loss toward early t, so skill rises at small norm. Take the smallest t that holds the gain. Size equals the support.
- **Is a curve point a usable merged model?** On T5 with fine-tuned endpoints, test accuracy at best point: linear 87.88, curved 87.88, endpoint 87.52, at 50k steps. At 10k steps: 85.97, 85.77, 85.85 (2210.14102 Table 1). Authors state linear found the higher point. A matrix-wise weight gave 88.0 (Table 2). So gains above endpoints are under 1 point there, and a curve's value lies in path shape, not in a better endpoint.
- **Data.** Skill and retention data mixed along t.
- **Cost.** Whole-model curve: three weight copies plus training state, 35 GB at 1.5B and 183 GB at 7.6B [C]. Support form: k × 20 bytes plus Δ on support.
- **Support.** Support form yes. Whole-model form no.
- **Donor link.** F is an endpoint.
- **Evidence.** CIFAR: constant train loss along curves, line segment up to 90% error at VGG-16's centre (1802.10026 §4). Different tasks on T5: other-task score near chance, so "disconnected", but after enough pre-training no region is poor on both (2210.14102 Q2 text, Fig. 7). Models tampered with backdoors repaired by a path trained on limited clean data (2005.00060 abstract). Multitask and continual minima with one initialization are connected by a line (2010.04495 abstract). Layer-wise, deep networks show no barriers (2307.06966 abstract). Dual-learned symmetry maps reach near-zero barrier at medium size and small barriers at billion scale (2606.23607 abstract).
- **Tried on, fell short, next.** S and F are one lineage, so the line may already be low-barrier, and the skill may rise late or early on it. Those two shapes decide the next step. Next: measure the α curve first (round 1). A curve earns its cost only if the line has a barrier or a late rise.
- **If this falls short, the next move is** per-layer α (B3 in `RESEARCH_repair.md`), since Adilova's result says single-layer moves are the safe unit.

### A9. Post-merge fine-tuning in practice

- **What it does.** Trains after a merge, or merges inside training.
- **Recipe as published.** Thomson §3.3.2: strong CPT on the general model, linear merge with the pre-CPT checkpoint, then post-training. Sweep LR × tokens, merge ratios 1:9 to 10:0 (`RESEARCH_repair.md` §5). Branch-and-Merge: split data into N slices, train K branches from the current model, merge, repeat. N = 8, K = 2 at 8B, slices of about 10B to 12.5B tokens (2407.08699 Alg. 1, §5). LaMDAgent: LLM picks SFT and TIES steps in sequence, 100 iterations (`RESEARCH_repair.md` §7). Bolmo Stage 2: 150,000 steps on 39.3B tokens after Stage 1.
- **TIES and DARE followed by training.** A search found no study of it. DARE's paper states merging needs no further fine-tuning (2311.03099, search summary). This is open.
- **Data.** Thomson: generic and domain. BaM: 12.5B-token slices.
- **Cost.** A2 rates. Unmasked training gives a dense result, so it needs a selection step after it.
- **Support.** Masked form yes. As published no.
- **Donor link.** Merge carries it.
- **Evidence.** Thomson: LoRA, lower LR and shorter schedules "reduced the loss of general capability but weakened domain adaptation to a similar extent"; "an appropriate merge coefficient can recover most of the general capability"; after post-training, a merged checkpoint from strong CPT beat the no-CPT model on both axes. BaM on Bulgarian with Llama-3-8B: GSM8K 54.81 to 59.43 (Table 3). On Mistral-7B: 65.73 to 59.97 on the same benchmark, with other benchmarks up (Table 3), so gains are mixed by benchmark. LaMDAgent Table 2: test average 0.527 against random policy 0.508.
- **Tried on, fell short, next.** All published cases merge whole models at large distance and care about general capability. None holds a size cap. Next: masked post-merge fit with a size budget, which is new.
- **If this falls short, the next move is** a dense short fit on skill data, then treat that dense delta as a better Δ for reselection, a second Phase 1 in the LT-SFT sense.

### A10. Flatness or stability steps after an edit

- **What it does.** Prefers solutions that keep their loss under weight noise.
- **Recipe as published.** SAM: one ascent step of radius ρ, then descent; ρ from {0.01, 0.02, 0.05, 0.1, 0.2, 0.5} on a held-out 10%; twice the cost per step (2010.01412 §3-4). Flat-LoRA: random filter-wise weight perturbation in full weight space during LoRA training, σ 0.05 to 0.15 with a cosine-increasing schedule, cost close to plain LoRA (2409.14396 §3-4). AWP: flattens the weight loss landscape in adversarial training (2004.05884 abstract). Spectral normalization: per-matrix control of the largest singular value, proposed for GAN discriminators (1802.05957 abstract). Shrink and perturb: θ ← λθ + p, p ~ N(0, σ²), for warm starts (1910.08475 §4).
- **Form for a patch [I].** Noise applies at training time only and stays unstored, so support is untouched. Spectral clip: cap the patch's top singular value, or the patched matrix's, at a multiple of the parent's.
- **Data.** Same as A2.
- **Cost.** SAM 2×. Flat-LoRA about 1×.
- **Support.** Yes for noise and for clipping values within the support.
- **Donor link.** None.
- **Evidence.** Llama 2-7B, rank 8: GSM8K 57.47 to 60.65, HumanEval 24.85 to 27.93, MT-Bench 5.96 to 6.16 (2409.14396 Table 3). SAM limited to LoRA parameters gave weaker gains (Table 6 as described in §3).
- **Tried on, fell short, next.** No published use right after an edit was found. Evidence is on fine-tuning generalization. Next: add noise as one arm in round 2 and read its effect on `check`, in addition to `dev`.
- **If this falls short, the next move is** to keep it as a last-step polish only on a finalist, since its gains in Table 3 are 0.2 to 3.2 points.

### A11. Reset-and-retrain, and how to apply it to a donor's delta

- **What it does.** Uses a first run only to find where to change, then resets and fits inside that mask.
- **Recipe as published.** LT-SFT: Phase 1 fine-tune fully, rank by |θ¹ − θ⁰|, keep top K, Phase 2 reset to θ⁰ and fit with masked gradient (2110.07560 §3.1). K from 442K to 14.2M, 0.25% to 8% of mBERT (footnote 4). LoTA: same with T as low as one iteration, s = 90%. Iterative form: use a 90% LoTA delta to calibrate a 99% mask (§5.1). SpIEL: no reset; every γ steps drop the least-changed, grow by accumulated gradient (Alg. 1). SpaRTA: random Bernoulli(m/n) mask. Partial-LoRA: effectiveness depends more on per-layer sparsity than on which weights (2512.22495 abstract). RIGSA: random gated full-rank adapters with iterative magnitude pruning, comparable to random masking on SmolLM2-1.7B (2511.01794 abstract).
- **Applied to Δ [I].** Stage 2 is Phase 1, already paid. Three variants on one mask:
  1. Keep: P = mask ⊙ Δ.
  2. Reset: P starts at 0, masked fit on skill data.
  3. Rewind partway: P starts at c·mask⊙Δ, then masked fit.
  Selector options: top |Δ|, top ‖Δ(n)‖ per neuron, top singular components, gradient-Δ dot per neuron −⟨∇L_skill(S), Δ(n)⟩. Remove weight decay's share first (M3 in `IDEAS.md`), since decay 0.1 over 150,000 steps moved large weights with no link to the skill.
- **Data.** Skill data. Phase 1 needs none.
- **Cost.** Selection free to 0.05 GPU-h at 1.5B, 0.4 at 7.6B. Fit at A2 rates. Each iteration of a 4-stage schedule costs one fit.
- **Support.** Yes. The mask is the support.
- **Donor link.** F sets the mask. In variant 2 the values are not F's. That is critic T3's case, so report the share inside Δ's span.
- **Evidence.** LoTA Table 1: 0% 19.0, 90% 19.0, 99% 13.1, 99% iterative 17.4. Table 2: drop of 4.2%, 10%, 20% with masks from 10%, 1%, 0% of data. One-iteration mask gives 56.1% on GSM8k. The paper calls that higher than any LoRA result, while its Table 3 lists LoRA 57.0 at 3 epochs, so read it in its one-epoch setting. Merge of two LoTA models: 15.1 and 58.4 where FFT merge gave 6.9 and 59.1 (Table 6). IMPART sparsifies singular vectors: 95.8% of the fine-tuned score at compression 16, 2× the baselines' ratio (IMPART §1, Table 2). DiffPruning's "non-adaptive" row is this recipe at 0.5%: average 75.5 against full 80.6 (2012.07463 Table 1).
- **Tried on, fell short, next.** All are short fine-tunes where Δ is small and on task. Δ here is 150,000 steps long and holds at least three parts: interface repair, CUTE data, forgetting (`RESEARCH_bolmo.md` F2). Top-|Δ| may select mostly the wrong parts. Next: compare selectors by skill gain per value in round 1.
- **If this falls short, the next move is** to get a cleaner Phase 1: run a short fit from S on CUTE-style data alone, 0.17 GPU-h at 1.5B, take that delta's mask, and compare it to Δ's mask.

### A12. Learnable gates

- **What it does.** Makes "is this entry in the patch" a trained variable, so size enters the objective.
- **Recipe as published.** Hard concrete: s = σ((log u − log(1−u) + log α)/β), stretched to (γ, ζ), clipped to [0, 1]; γ = −0.1, ζ = 1.1, β = 2/3; L0 penalty is the sum of P(z ≠ 0) (1712.01312 §2.2, §4). DiffPruning: δ = z ⊙ w on a fixed θ; l = −1.5, r = 1.5, λ = 1.25e-7, w starts at 0, α at 5, one sample per step. Afterward project to an exact sparsity by top |δ|, then fine-tune δ with the mask fixed, which the authors found important (2012.07463 §3-4). SoRA: gate vector g on LoRA's rank, proximal step with threshold ξ = η_t λ, drop zeroed ranks (2311.11696 §3). FineGates: stochastic row and column gates on W₀ with no weight tuning at all, removing 20 to 40% of parameters (2602.09169 abstract, §3). Gumbel and Concrete are the categorical relaxations (1611.01144, 1611.00712, abstracts). Stochastic gates STG are a Gaussian-relaxed L0 (1810.04247 abstract).
- **Gates on Δ, cost-weighted [I].** θ = S + Σ_b z_b δ_b, δ_b fixed as neurons or singular components. Penalty λ Σ_b c_b P(z_b ≠ 0), where c_b is stored size: 6,144 per neuron at 1B, H + I + 1 = 10,241 per singular component of `down_proj`. This optimizes patch size directly. Publish a size curve by sweeping λ. No paper with this exact form was found.
- **Data.** Skill data, anchor text.
- **Cost.** Per-neuron or per-component gates: few MB. Per-entry gates on the body: 12.9 GB at 1.5B and 77.7 GB at 7.6B with Adam [C], so at 7.6B use neuron gates. Holding Δ: 4.3 and 25.9 GB. Every step rebuilds gated tensors.
- **Support.** It produces the support. Follow it with A2 on fixed support.
- **Donor link.** Strong when δ_b comes from Δ, which meets critic T3.
- **Evidence.** BERT-large GLUE average at 0.5%: non-adaptive 75.5, diff pruning 79.4, structured 80.6, full fine-tuning 80.6 (2012.07463 Table 1). That is the direct test of learned selection against magnitude selection at equal size. IMPART's ablation shows allocation matters: removing importance-aware allocation took GSM8K from 60.20 to 0.00 (Table 3).
- **Tried on, fell short, next.** Hard concrete with a tiny λ is sensitive, and 1B has 1.07B body entries against BERT-large's 335M [I]. Direct per-entry gates are heavy at 7.6B. Next: gates over blocks, neurons or components first, then entries inside the winners.
- **If this falls short, the next move is** greedy removal on real scores (ddmin, I5 in the critic review), which needs no relaxation and costs about k log n reads.

### A13. Multiplicative gain fit (found in search)

- **What it does.** Trains only diagonal scales on output projections, W ← S·W.
- **Recipe as published.** GAIN: one diagonal per attention output projection; GAIN-FFN adds the FFN output. Default LR 1e-3, tested to 3e-3. Absorbed into weights after training, zero inference cost. 46K values on GPT-2 Large, 131K on Llama-3-8B; 230K and 590K with FFN (2604.04516 §1-2). LN-tuning trains LayerNorm gain and bias, LR from {1e-2, 1e-3, 2e-4} (2211.08682). BitFit trains biases only, 0.09% (2106.10199).
- **Form here [I].** The Olmo and Bolmo family already stores this diagonal: `post_attention_layernorm.weight` and `post_feedforward_layernorm.weight`. 65,536 values at 1B, 262,144 at 7B [C]. Add `q_norm` and `k_norm` for 131,072 and 524,288.
- **Data.** Skill data.
- **Cost.** A2 rates, trivial memory.
- **Support.** Yes, and these are the cheapest stored numbers in the model.
- **Donor link.** None by itself. F's gains are one start point.
- **Evidence.** Sequential eight domains across five models 774M to 70B: earlier-domain perplexity improved 7 to 13% against LoRA's 18 to 36% worse (abstract). Span argument: a positive diagonal keeps col(W) (Proposition 1). GPT-2 on PubMed: GAIN −4.2% at 46K, LoRA −7.4% at 92K with ARC-Easy down 1.2 (Table 1). BERT: LayerNorm tuning at 0.03% near full fine-tuning on GLUE, random 0.03% well below (2302.00378 Table 1); one middle-layer LayerNorm can be enough (Table 3).
- **Tried on, fell short, next.** On PubMed perplexity GAIN reached −4.2% at 46K and GAIN-FFN −8.3% at 230K, against LoRA's −7.7% at its highest LR, where ARC-Easy fell 4.7 (Table 1). By the span argument no new direction enters, and a new skill may need one [I]. Next: read what gains alone reach on CUTE. It is a floor for every chain and a size floor for the scoreboard.
- **If this falls short, the next move is** gains plus a rank-1 additive term per layer, the smallest step that adds a direction.

### A14. Entropy-gated contrastive fit (found in search)

- **What it does.** Fits a small adapter only at the positions where the base model is uncertain, using its own correct and wrong rollouts. No donor.
- **Recipe as published.** Pool of 150 problems, 20 rollouts per problem at temperature 0.6, top-p 0.95. Keep 50 problems with pass rate strictly between 0 and 1, giving 1,000 sequences. Decision points: H_t > τ, τ swept on a small held-out set. Advantage A_i = (r_i − r̄)/(σ_r + ε), clipped to ±2.5. L_dec = −Σ_{t∈D} A_i log p(x_t), L_anchor = KL(base ‖ θ) outside D, L = L_dec + 0.2 L_anchor. Rank 32, α 64, Q K V O, one epoch, batch 1, accumulation 8, gradient clip 1 (2605.06241 §5, App. B Table 6). The LR is not in the tables read.
- **Data.** Items with a checkable answer. CUTE qualifies. IFEval qualifies through its verifiers [I].
- **Cost.** Single-digit GPU-h for all tested models, average cost under $10 (§6.2).
- **Support.** Yes.
- **Donor link.** None, so it is the best comparison for the second skill step (IFEval) and for critic T3.
- **Evidence.** Qwen2.5-1.5B average over six benchmarks 0.182 to 0.282 against RL 0.287; Qwen2.5-7B 0.351 to 0.472 against 0.485; Qwen3-4B 0.282 to 0.476 against 0.406 (Table 3). Positive-only training on 1.5B reached 0.398 on MATH-500 against 0.502 with the contrastive term (§6.3).
- **Tried on, fell short, next.** Only math reasoning was tested, in base models that already reach the answer sometimes. The filter needs mixed-success items. Mistral-7B stayed at 0.072 on GSM8K, near base 0.070. CUTE at S, around 26, gives mixed items on some words and tasks. Next: count them on `cal` (idea K8).
- **If this falls short, the next move is** to supply positives from F's rollouts where S has none, which turns it into a donor-guided fit.

### Default coherence step, v0

Published parts with my defaults, for use by scripts and by the LLM's `fit` tool. All constants are defaults to tune, tagged [I].

```
inputs   : S, patch P (support fixed), skill set D_c, ordinary text D_o, teacher F
values   : F32, added in F32. Frozen tensors may stay BF16. Weight decay 0.
loss     : KL(F ‖ θ) on D_c answer positions, top-32 classes
         + 0.2 · KL(S ‖ θ) on D_o                      # weight from 2605.06241
         + 0.5 · CE on D_c gold                        # Bolmo keeps a CE term
optimizer: AdamW, betas 0.9, 0.95, LR grid {1e-6, 1e-5, 1e-4}, warmup 10%, linear to 0, clip 0.5
steps    : 200 to 2,000, or at most 5M tokens. Read `dev` at 25%, 50%, 100%.
then     : gain repair (A1) only if the variance ratio leaves [0.9, 1.1]
stop     : `dev` flat for two reads, or KL(S ‖ θ) above its frozen line
```

Registered checks. Identity: P = 0 with LR 0 leaves weights equal by hash. Failing input: a mask of zero size gives no change. Comparison: same size on shuffled support.
Audit realized change, not intended: recount changed entries after the cast (`CLAUDE.md` Instruments 8).

### Ranking for the first skill step, CUTE at 1B [I]

My estimate of value at equal size and compute. The ranking is a prior for round 2 to test.

| rank | family | why here | read that would change the rank |
|---|---|---|---|
| 1 | Masked value fit with teacher KL and base anchor (A2 + A6 + A7) | Keeps size fixed, has the smallest published patches, and the donor needs no index match | CE matches KL in round 2 |
| 2 | Iterated reset-and-retrain on Δ's mask, with gates choosing the support (A11 + A12) | Phase 1 is paid, and learned selection beat magnitude selection at equal size | Reset equals a random mask in round 1 |
| 3 | RMSNorm gain repair and gain fit (A1 + A13) | Cheapest stored numbers in the model, with low forgetting in published runs | Gains-only sits at the level of the scalar comparison on CUTE |
| 4 | Closed-form polish inside the support (A4) | The tool of the only LLM-written addition, cheap in GPU time | Gradient beats it by 2 paired SE at equal reads |
| 5 | Entropy-gated contrastive (A14) | Best donor-free comparison for "adds" against "carries" | Mixed-success items are too few |
| 6 | Layer-output matching (A5), neighbour gains (A3), post-merge fit (A9) | Each helps when interfaces are the limit | Coherence meters are off on P0 |
| 7 | Curve (A8), flatness (A10) | Useful only for specific shapes or as a final polish | Line has a barrier or a late rise, which moves A8 up |

---

## B. Direct weight-edit operations

Size is F32 stored numbers at 1B and 7B [C]. "LLM reasons about" is [I] unless a run is cited.

| operation | what is written | size 1B / 7B | published evidence | what an LLM can reason about |
|---|---|---|---|---|
| Neuron copy | row n of `gate_proj`, `up_proj`, column n of `down_proj` from F | 6,144 / 12,288 per neuron | AgentPatch, ARM, NEX (+7.77 points at 8B, SNIPPET in `LIT_surgery.md`). Overwrite beat zeroing, 100% to 0.67% (CNT Table XII). One neuron moved nothing measurable, population of 64+ is the working unit (`FRAME.md` §2.7) | which neurons differ in role, from their top activations and contrast on skill items |
| Neuron add at zero output | new or reused slot with `down_proj` column 0, then a dose | same, in a reused slot. No spare index exists, so a slot must be freed | ReZero zero-init residual gate (2003.04887 abstract). GradMax: incoming zero, outgoing from top singular vectors, output unchanged (2201.05125 §3). Firefly (2102.08574 abstract). Exp 9 took 128 little-used neurons | which low-contribution neurons to free, and what gate should open them |
| Neuron merge | fold neuron b into a, free b | 12,288 / 24,576 for a pair, plus next-layer scale | Data-free merge via cosine and norm ratio, VGG-16 CIFAR-10 93.16 with 64% fewer parameters, ReLU (2010.13160 abstract). ZipIt merges within and across models (2305.03053 abstract). Not tested on SwiGLU-style neurons | which neurons are near duplicates, by weights and activations. Gives free slots at low cost |
| Low-rank add | u vᵀ on one tensor | H + I = 10,240 / 15,104 on `down_proj`. H + H = 4,096 / 8,192 on `o_proj` | Exp 8 update `W − 6·u(m·uᵀW)` on 64 columns. Issue 4: 130,188 entries differ, two vectors (`LIT_surgery.md` §8.3). Table 4 of 2605.06241 | direction choice, sign, dose. Exp 8 and tdotlab found sign reversal helps (S19) |
| Singular-component selection | chosen (σ, u, v) of Δ | H + I + 1 per component | TSV-C, DG-Hard, GRRR (`RESEARCH_repair.md` §3). IMPART, GSM8K 60.20 against fine-tuned 63.96 at CR 32 (Table 2) | which components hold the skill; read their top neurons; separability scatter M5 |
| Attention head copy | head block in q, k, v and matching columns of `o_proj` | 1,048,576 / 2,097,152 per head | No cross-model head copy found. Head ablation within a model: 84 to 99% language redirect in five models (2610.25026, search summary). Khajavi zeroed heads (`LIT_surgery.md`) | which head reads letters. Cross-head attention pattern on spelled strings |
| Layer duplication | a pointer: run layers i to j twice | 2 integers, plus shape change | RYS: Qwen2-72B, 7 middle layers, average +2.61%, IFEval −2.05%, 3,240 pairs swept on 2 probes (post, page summary). BrainSurgery reproduces 11 of 11 (`LIT_surgery.md`) | which middle block; junction gains. Fine-tuning the junction was proposed in the post and untested there |
| Layer swap | block L from F into S | 67,117,056 / 202,391,552 per block | M11 layer selection; Sakana data-flow merge; Adilova: no layer-wise barrier (abstract) | which layer holds the skill. Group swap map first (critic I4) |
| Local-part swap | decoder, encoder, head, norm | at 1B: decoder 140.8M, encoder 38.3M, byte table 1.06M, head 1.06M, final norm 2,048 | Bolmo App. A; critic T6 | whether the byte path holds the skill. A3 in `IDEAS.md` |
| Residual rescaling | one scalar per branch, as a gain multiple | 1 per branch in a "scale" patch type, or H when written out | ReZero's single scalar gate (2003.04887 abstract). LayerScale was not read. No LLM evidence read | which layer's branch to raise for a dose curve |
| Embedding row write | row of `subword_embedding` or `byte_embedding` | 2,048 / 4,096 per row | I1 in `IDEAS.md`. ByteChunk Eq. 4. Bolmo residual add of subword rows (§3.1) | a function of a token's bytes. Tokenizer file gives spelling (D6) |
| Head row write | `lm_head` row | 2,048 / 4,096 per class, 520 classes | B22 boundary offset; critic I8 scalar comparison | letter-class bias; a warning about format shortcuts |
| Gate-only edit | `gate_proj` rows | H per neuron: 2,048 / 4,096 | Exp 9 store: gate = flag, up = which fact, down = answer. Essay on gate and value roles, S18 | write a new condition for an existing broad neuron |
| Value-only edit | `up_proj` rows | H per neuron | Same run | change what a neuron passes when open |
| Output-only edit | `down_proj` columns | H per neuron | Exp 8 touched 64 columns of output | change what a neuron writes. Cheapest place to test a dose |
| RMSNorm gain edit | diagonal entries | 1 each; all output gains 65,536 / 262,144 | A13 | which coordinates and layers carry letter identity |
| Bias value in head | one logit offset | 1 | critic I8 | the comparison every candidate must beat |
| Stored-mask zeroing | listed rows and columns set to 0 | 1 integer per neuron in a "zero" type | FineGates (2602.09169) | removal of a blocker. WSP post: edits "remove an obstacle" |

**Size note.** Formats "scale", "zero", "pointer" are cheap to store and large in changed entries. Critic T1 asks for one canonical format, so give each type its own column on the scoreboard, and keep the primary count in F32 values [I].

---

## C. Combinations

Fifteen chains, CH1 to CH15, ranked by my estimate of value on the first skill step [I]. Every step is one family or operation above.

**CH1. Top-gradient-Δ mask, reset, masked KL with anchor, gains.**
Steps: score neurons by −⟨∇L_CUTE(S), Δ(n)⟩; keep top k; reset; default step; gain repair.
Why: Δ says where a long run moved, the gradient says what CUTE wants, and KL keeps it close to F. Each fixes the other's blind spot.
First sign: at k = S50/4 the fit scores above Keep and above Reset alone on `check`.
Refuted by: chain score at or below masked fit on a random mask of equal size.
If this falls short, the next move is to rank by the fit's own realized change, one Phase 1 deeper, as in LoTA's 99%*.

**CH2. L0 gates on singular components, LLM reviews, masked fit.**
Steps: SVD Δ on body and local tensors; cost-weighted gates (A12); LLM reads kept components' top neurons, removes ones tied to forgetting or decay, adds a few near misses; fit.
Why: gates find what scores, and the LLM removes what scores for the wrong reason, such as format shortcuts.
First sign: LLM removals lose under one paired SE on `check` while saving at least 20% of size.
Refuted by: random removals of equal count lose as little.
If this falls short, the next move is gates on neurons in place of components.

**CH3. LLM picks neurons, gradient on support, LLM prunes.**
Steps: LLM uses contrast reads to pick 256 neurons across layers; `fit`; LLM prunes by forecast then ddmin.
Why: WSPBench says weight reads add repairs (14 to 30, 17 to 32). A fit turns a rough choice into a working one, and pruning turns it into a small one.
First sign: forecast rank correlation with realized change above the regression on size and layer.
Refuted by: LLM-picked support no better than top-|Δ(n)| at equal size after equal fit.
If this falls short, the next move is to keep the LLM on pruning and diagnosis, with scripts proposing the support.

**CH4. Scripted low-rank, masked gradient, renormalize.**
Steps: SVD Δ per tensor, rank r on `o_proj` first; factor fit; gains.
Why: 2605.06241 Table 4 says output projections carried nearly all of an RL change.
First sign: rank 8 `o_proj` at 524,288 values beats the top-neuron patch of equal size.
Refuted by: rank 8 gain at the level of a shuffled-Δ low-rank patch.
If this falls short, the next move is QKVO at rank 16, then FFN `down_proj`.

**CH5. KL-LoRA from scratch, then project onto Δ, then fit.**
Steps: train rank 8 to 32 by KL to F on CUTE contexts with no Δ; measure the share inside Δ's top subspace; project; refit.
Why: it answers T3 directly: how much of a working patch lies in the donor's change.
First sign: more than 50% of the fitted patch's energy lies in Δ's top-256 subspace per tensor.
Refuted by: share equal to that of a random subspace of equal rank.
If this falls short, the next move is to accept the patch as a skill written by distillation, and report "adds" and "carries" as separate scoreboard columns.

**CH6. Part swap, then shrink inside the winning part.**
Steps: 5-part swap map; if decoder plus head holds the gain, gates inside `T_local`; masked fit with the body held fixed.
Why: critic T6. Local decoder is 141M values, and the byte path bypasses the body.
First sign: one part gives at least half of the gap.
Refuted by: no part exceeds its same-size shuffled patch.
If this falls short, the next move is pairs of parts, with interactions read from leave-one-out.

**CH7. Iterated reset-and-retrain.**
Steps: 90%, 99%, 99.9%, 99.99% on Δ, each mask taken from the last fit, with one LLM check per stage on what was dropped.
Why: LoTA 13.1 one-shot against 17.4 iterative at 99%.
First sign: each stage loses less than the one-shot mask of equal size.
Refuted by: iterated curve on or under one-shot.
If this falls short, the next move is SpIEL-style drop and grow during one fit.

**CH8. Gain floor, then small additive remainder.**
Steps: A13 on all output gains; read gap left; LLM or script adds the smallest additive part for what remains.
Why: gains cost little and hold retention, so additive size is spent only on what gains leave.
First sign: gains alone exceed the scalar comparison by more than 2 paired SE.
Refuted by: additive patch with gains held at 1 scores as high at equal size.
If this falls short, the next move is to drop gains from the patch format for this skill and note where gains do help.

**CH9. LLM circuit plus closed-form store plus gradient polish.**
Steps: LLM designs marker, flag, store as in Exp 9; ridge store on F's outputs (S5); short masked fit.
Why: Exp 9 v2 reached 86% with no gradient, and 41% for the scripted form. A polish may add what ridge leaves.
First sign: flag precision on letter-question contexts above 90% with bleed below 5%.
Refuted by: polish adds nothing, or the circuit scores on published words and at base on fresh words.
If this falls short, the next move is to read the failure by task, since `spell` and `contains_char` have different demands.

**CH10. Stage-wise: feature match then logit KL.**
Steps: match F at body output on CUTE contexts (A5), then head KL (A6).
Why: FitNets' stage order; Bolmo's n = 4 shows a downstream target helps.
First sign: feature stage alone raises `dev` on spelling.
Refuted by: head KL alone reaches the same score at equal steps.
If this falls short, the next move is to drop the feature stage.

**CH11. Edit algebra across runs, union, gates, fit.**
Steps: take top patches A, B from separate runs; score A + B; gate over the union; fit.
Why: LoTA merges kept both tasks at sparse masks (Table 6), and D11 asks if edits add.
First sign: score(A + B) minus max(score A, score B) above 2 paired SE.
Refuted by: union no better than the larger patch alone at the same size after gating.
If this falls short, the next move is sequential: fix A, fit B on A's residual.

**CH12. Curve on patch coordinates, then gates.**
Steps: A8 support form; pick the smallest t with most gain; gate; fit.
Why: gives a smaller-norm start than mask ⊙ Δ.
First sign: skill at t = 0.5 above the line's skill at α = 0.5.
Refuted by: line does as well at each norm.
If this falls short, the next move is per-layer α corners.

**CH13. Layer duplication plus junction gains.**
Steps: repeat a middle block of S, sweep pairs on two CUTE probes, fit gains at the junction.
Why: RYS is size-free in weights, and its post left junction fine-tuning untested.
First sign: any repeat beats S by more than 2 paired SE on `dev`.
Refuted by: all repeats within noise of S on CUTE and fresh words.
If this falls short, the next move is to note that depth alone does not supply a letter representation, and move to local parts.

**CH14. Entropy-gated contrastive on F-chosen support.**
Steps: support from Δ; A14 loss; F's rollouts as positives where S has none.
Why: both sides of the signal, plus a donor-chosen support.
First sign: mixed-success items exist for at least 6 of 12 tasks.
Refuted by: score no higher than A14 on a random support.
If this falls short, the next move is plain KL (A6).

**CH15. Finalist polish: noise, retention, spectral.**
Steps: on the best patch, A10 noise fit at fixed support, EWC or anchor raise, spectral clip.
Why: a last-step gain on `check` robustness at no size cost.
First sign: drop on noise-perturbed patch shrinks by half.
Refuted by: no change in fresh-set gap between `dev` and `check`.
If this falls short, the next move is to stop polishing and spend the budget on a new support.

---

## D. Search strategy for rounds

### What is known

| method | rule as published | use here | evidence and limit |
|---|---|---|---|
| Successive halving | spend equally, drop the worst half, repeat (1502.07943 abstract) | Filter candidates on growing `dev` subsets | Order of magnitude savings on hyperparameter tasks |
| Hyperband | inputs R and η, default 3. s_max = ⌊log_η R⌋. Each bracket trades n against resource (1603.06560 Alg. 1) | Hedge between many cheap edits and few long fits | Tried on hyperparameter search. Next: bracket by fit tokens |
| ASHA | asynchronous promotion (1810.05934 abstract) | Parallel fits on one GPU queue | 500 workers there. We run a few |
| PBT | bottom 20% copy from top 20%, perturb ×1.2 or ×0.8 (1711.09846 §4.1.1) | Between rounds: weak runs restart from strong patches with changed settings | Tried on RL, GAN, translation |
| Evolution over merges | CMA-ES on per-layer density and mix; Optuna defaults, population 4 + ⌊3 ln n⌋, 1,000 trials (Sakana, `RESEARCH_repair.md` §4) | Group α search, B3 | Best trial was picked on training fitness. Next: confirm on a split, as B3 does |
| Greedy soup | sort by validation, add a model only if validation improves (2203.05482, search summary) | Combining patches | 90.94 against 90.78 on ImageNet, per summary |
| Archive search | keep all viable variants, sample parents (DGM, 2505.22954) | Keep a patch archive, not only the best | SWE-bench 20.0 to 50.0 over 80 iterations, and it beat the no-archive baseline (§4.3). AlphaEvolve uses islands and a program database (search summary) |
| Keep-or-discard agent loop | Autoresearch: edit `train.py`, train for a fixed 5 minutes, check, keep or discard, about 12 experiments per hour (README) | Inner loop for one LLM run | README states no results. Secondary reports vary |
| LLM choosing among enumerated steps | LaMDAgent Table 2: test 0.527 against random 0.508; validation 0.603 against 0.556 | Editor as policy over tools | Val-to-test drop is 0.076 for LLM and 0.048 for random [C], so the LLM fit validation more |
| Notes between runs | 668 Chinese-character items: free-form notes +4.6 points, notes with code +2.8 (2610.24090 abstract) | Notes file | Modest. Design shifts where gains land |

### Round budget split

My recommendation [I], once measurement rounds are done. No published study sets these shares for edit search.

| share | use | reason |
|---|---|---|
| 40% | exploit: best entry, new fit, tighter size | PBT replaces the bottom with the top. in instruction-rewriting runs 2610.09239 found most proposals after the first harmful, so expect to pay for many small tries |
| 30% | combine: unions, gates over unions, recipes across patches | LoTA Table 6 and D11. Combining is cheap when supports are stored |
| 20% | long shots: an unused family or operation | DGM's archive ablation. Hyperband's most aggressive bracket exists as a hedge |
| 10% | measure: fresh set, parents, comparison patches, replay | CLAUDE.md Instruments. Without this the other 90% is unreadable |

Halving inside a share [C]: 27 candidates on 133 `dev` items, top 9 on 400, top 3 on 1,200. That is 10,791 items, nine `dev` passes, about 0.16 GPU-h at 1.5B by `decode` at the H100 estimate.

Entry rule across rounds. One slot per family in the archive, so a strong family does not push out a different one. Track size and score as a frontier, not one best.

### Keeping validation honest over many rounds

**Size of the problem.** Best of N independent candidates with no true gain reads high by E[max] × SE [C].

| N | E max | points at `check` paired SE 0.96 | points at held-out paired SE 0.49 |
|---|---|---|---|
| 10 | 1.55 | 1.5 | 0.8 |
| 50 | 2.24 | 2.2 | 1.1 |
| 100 | 2.51 | 2.4 | 1.2 |
| 500 | 3.04 | 2.9 | 1.5 |

Patches sharing most weights have correlated noise, so these are upper values for that case. Over rounds, adaptivity adds on top. 2610.09239 measured 13 to 20 points with 16 reused items and 1 to 5 with 256. It also found tested acceptance rules did not beat greedy over whole runs, and that 64 never-used items removed the average bias of a reported gain, with single estimates off by about 6 points. SIREN: fix a shortlist, split repeatedly into score and held-out, and bootstrap (2605.05973 §3). The Kaggle meta-analysis found little adaptive overfitting across 120 competitions, per search summary, so risk depends on holdout size and on how much of the holdout's detail reaches the analyst. Ours is small, and each editor reads it closely.

**Rules for this program.**

1. **Refresh instead of reuse.** CUTE items are generated. Draw a fresh `check` of 200 words per task each round from the pool: 26,713 dictionary words in the unigram list and 273,801 outside it, plus random strings (`RESEARCH_bolmo.md` Q4). If each of the 7 character tasks takes its own 200 words, a round uses 1,400 words: 19 rounds from the 26,713, over 200 with the words outside the list, and more if tasks share words [C]. Score S, F and the current best on every fresh set, so gains stay absolute and paired. Keep the length histogram. This is stronger than any reuse scheme, because no item is seen twice. It is open only to generated benchmarks.
2. **One held-out set per skill step.** Read once, at the end, on a pre-listed shortlist.
3. **Ladder rule for the scoreboard.** A new best needs a paired gain above η over the current best, and the results table shows values rounded to η (1502.04585 Fig. 1). Use η = 2 × paired SE, about 1.9 points at `check` [I]. The parameter-free variant is in its §4.
4. **Thresholdout for a fixed holdout.** Needed at the second skill step (IFEval) if prompts stay fixed. Return the `dev` mean unless it differs from the holdout by more than T + η, then return holdout plus noise, with an overfitting budget B (1506.02629 Fig. 1). The published simulation used T = 0.04, τ = 0.01. Scale T to the read's SE [I], and count B per round.
5. **Report on unselected items only.** Start and current patch on items no selection touched, with intervals, on every entry.
6. **Count looks.** Log N per round across all arms, and print the table value beside each claim.
7. **Hold out readouts.** EXECUTE and `_rand` strata are never selected on (critic I7). A gain on CUTE with none on EXECUTE marks format.
8. **Per-task floor.** A win needs gains on at least 10 of 12 tasks with chance-adjusted Yes/No tasks (critic T5). Judge scores are weak at best-of-N (2603.12520 abstract) if any judged read enters at the second skill step.
9. **Notes carry totals through the Ladder only.** Item-level `check` results stay out of notes, or the next editor fits them.

---

## E. What the LLM is best at

### Where LLM reasoning added the most (`LIT_surgery.md` §8)

| finding | number | reading |
|---|---|---|
| Reading weights added repairs over probes alone | Sol 14 to 30, Luna 8 to 20, Terra 14 to 29, Astra 17 to 32, scripted solver 5 (§8.4) | Diagnosis from weights is the clearest LLM gain. Network sizes are not stated in that report |
| Designing structure | Exp 9 v2 86% held-out, 100% retained, 3% bleed. Closed-form script 41%, 92%, 10%. LoRA with replay 79%, 89%, 7% (§8.5) | Design of marker, flag, store, plus choice of little-used neurons and a low-effect direction |
| Bug-finding on its own edit | v4 to v5: re-solve after activations went stale (I4); turn 63% to 85% to 73% to 86% as it traded bleed | Monitoring realized against intended, then repairing |
| Trying different objects | Khajavi's runs: heads, one neuron, component scaling, several ways to the same outcome (§8.2) | Breadth of edit types. A script explores one family |
| Smaller programs | OpenWiSH car 2,921 weights against published 6,073 (§8.4) | Direct evidence on size, on a very small network |

### Where scripts did as well

| finding | number | reading |
|---|---|---|
| Loop repair by script | KidIkaros 15/18 closed thinking, 12/18 correct, n = 18 (§8.2) | Once a direction type is known, search needs no LLM |
| Whole-delta transfer | Bolmo Task Arithmetic, IFEval 31.1 to 67.4, no LLM (I6) | When indices match, arithmetic is strong |
| Variance of LLM runs | Astra 12.3, 14.1, 48.1, repeat 12.9; Opus 56.2, 33.3, 54.4 (§8.2). SD about 23 points | One run says little. Use several per round and start them from a shared patch (critic I1) |
| Moving a skill | mallikaakash, 20% before and after, n = 20. Gemma 270M 6.8 to at most 7.7 (§8.5) | Tried on tool calling and small-model math; sparse edits did not move them. Next: the combination with `fit` |
| Facts, not procedures | Exp 9 is lookup (§8.5) | No published LLM edit adds a procedure. This program is the first test |
| Score shortcuts | Holter case, secondary: forced "The" gained 17 answers and cut formatting 32/96 to 1 (§8.5) | Editors find cheap shortcuts. Guard per task |

**Editor compute.** In p50c the editor used 1.83 h of 20.3 h, forward passes 12.2 h (§8.7). Exp 9 v2 used 180 turns, 149 code runs, 30 passes, 1.9 h, $13.78. Reads are the scarce item, so tools should make reads cheap and make each read count.

### First editor prompt and tools

Emphasize what LLMs did well: diagnose, design, prune, check themselves.

**Prompt points.**
1. State the target in one line: raise CUTE at the smallest stored size. State the unit and the current best in the results table.
2. Start from the scripted patch P0 and the scoreboard (critic I1). Allow reset to S.
3. Say every tool is open, and `fit` is allowed. No method is named or recommended, as `SPEC.md` asks.
4. Ask for a hypothesis with a predicted `dev` change before each committed edit (A11 and H3 in `IDEAS.md`). It costs nothing, and it separates reasoning from luck.
5. Ask for both signs and two doses on any new direction (S19).
6. Ask for realized against intended effect after each edit.
7. Warn once that per-task floors and held-out readouts decide wins, so format shortcuts score nothing.
8. Tell the editor that a read is the scarce item and to plan batches of candidates in one read.
9. Require notes on every failed try, in the format below.

**Tools, beyond `RESEARCH_harness.md`'s base set.**

| tool | does | why it helps |
|---|---|---|
| `fit(support, loss, steps, lr)` | Default coherence step on a named support | Turns a rough design into a scored one. Cost is metered |
| `gains(layers)` | A1 repair, or fit A13 | Smallest stored step |
| `solve(tensor, columns, keys, targets)` | A4 ridge on support | The tool that won Exp 9 |
| `rank_delta(selector, k)` | Top neurons, components, gradient-Δ dot | Saves a run from rediscovering selection (critic) |
| `contrast(items_a, items_b, layer)` | Neuron and component contrast on two item sets | Diagnosis is the clearest LLM gain |
| `disagree(items)` | S and F top-class ranks and entropy per position | Finds decision points |
| `prune(patch, method)` | ddmin or gates on the patch | Size is the target |
| `meters(patch)` | All coherence meters | Self-checking |
| `forecast(candidates)` | Logs predictions before a batch read | Round 3 readout |
| `size(patch)` | Counts stored values after the cast | Audits realized size |

### Notes file for the next editor

One file, `NOTES_round_k.md`, written by the editor at the end of a run and cleaned by the coordinator. Under 150 lines. Wu and You's gain from notes was modest at 4.6 points, so keep it short and concrete.

```
round, run id, start patch hash, end patch hash, stored size, `check` total shown by the Ladder
best edit: what, where, size, realized `dev` change, forecast
worked: edit type, layer range, neuron or component ids, realized effect, sample items by id
fell short: same fields, why I think so, what I would try next
wasted reads: reads spent with no learning, and how to skip them
facts about the model: letter-sensitive neurons, layers with low bleed, parse risks
open questions, each with the read that decides it
```

Keep out: item-level `check` results, anything held out, and any model name for the editor. Add a "try first" list from the coordinator, at most 5 lines, and one line naming a family no run has tried, so notes do not narrow the search. Candidates in loops resemble each other (2610.09239 §5), and shared notes push the same way [I]. So at least one run per round starts with notes withheld, as a control for the notes' effect.

---

## First five rounds

The first skill step only. Budgets are H100-rate estimates and are rescaled after round 1. Totals: about 58 GPU-h and 7 LLM runs. Every number named as a line is a proposal to fix on control data in round 1. All writes follow `CLAUDE.md`: new S3 prefix per attempt, `metrics.json` polling, offline run first, reproduce one known number first.

| round | focus | GPU-h | LLM runs | exploit / combine / long shots / measure |
|---|---|---|---|---|
| 1 | measure and map | 9 | 0 | 0 / 0 / 0 / 100 |
| 2 | coherence head-to-head on a fixed mask | 7 | 0 | 80 / 0 / 0 / 20 |
| 3 | first editors from P0 | 16 | 5 | 60 / 0 / 20 / 20 |
| 4 | combine and shrink | 12 | 2 | 40 / 40 / 10 / 10 |
| 5 | long shots, hold-outs, the held-out read | 14 | 0 | 0 / 30 / 50 / 20 |

### Round 1. Measure and map

**Do.**
1. Reproduce one published number: F on published CUTE by `fold`, batch 1.
2. G-GAP: `C(F) − C(S)` by `decode` on a fresh `check`. Score F twice for drift. Check batch 1 against batch 32 (`RESEARCH_bolmo.md` F5).
3. Five-part swap, single and leave-one-out: body, decoder, encoder, head plus norm, predictor, plus a shuffled patch (critic I4).
4. Line: α in 0.1 steps, body only and all parts, with CUTE and retained battery.
5. Scalar comparison: best single logit bias (critic I8). Gains-only fit (A13).
6. Size curve at 10³ to 10⁸ values. Selectors: top ‖Δ(n)‖, top singular components, gradient-Δ dot, masked fit on top gradient (no Δ), random mask. Keep and Reset forms.
7. Disagreement table for S and F on CUTE contexts, as 2605.06241 Table 2 (idea K6).
8. Measure L40S rates. Fix S50, P0, per-task floors and η before the next data is seen.

**Outcomes, lessons, next.**

| outcome | what we learn | what we do next |
|---|---|---|
| Gap ≥ 15 points on fresh words, one part gives ≥ half | The skill lives in that part | Round 2 on that part, CH6 |
| Gap ≥ 15, no single part gives half | Parts work together, and Stage 2's joint fit matters | Round 2 on joint supports, include neighbour gains |
| Gap < 15 on fresh, about 31 on published words | Much of the published gain is rote spelling of listed words | Keep both reads. Rote fits row writes; generalization needs a procedure. Run both tracks in round 2 |
| Gap under 2 × paired SE on fresh words | The held-out set's gap is small, and the skill may be listed words only | Move the held-out set to include a published-word stratum, as a stated change, or begin the second skill step early with KL-LoRA |
| Scalar comparison above 3 points | A format shortcut exists | Tighten floors, subtract its gain from every entry |
| Line rises early, near α 0.2 | Small norm already holds much | Curve work unneeded; go straight to masks on small α |
| Line rises only near α 1 | Skill needs late parts of Δ, or tight interaction | Add CH12 and neighbour fits to round 2 |
| S50 above 50% of values | Δ does not compress in these bases | Lead with masked fit and A6 in place of Δ selection, and report it as "adds" |
| Masked fit with no Δ wins at all sizes | Gradient on CUTE data is the best comparison, per critic T3 | Scoreboard gets two columns, "carries" and "adds"; round 2 tests whether Δ helps as a prior |
| Disagreement table sparse, donor token in top 5 | Skill is a reranking, as with RL | Rank-8 `o_proj` becomes the lead (CH4) |
| Disagreement dense, donor token low in S's ranking | Skill is a larger change | Budget moves to local parts and higher rank |

### Round 2. Coherence head-to-head on a fixed mask

**Do.** Fix P0 at S50 and at S50/10. Arms, same token budget of 5M, with the LR grid run on the default step and its best LR used for the rest: none; gain repair; gain fit; masked CE; masked KL; masked KL + anchor (default step); closed-form re-solve; low-rank factor fit at equal size; default step + flat noise; neighbour gains. About 24 fits across both sizes at 0.05 GPU-h, plus reads. Read all meters. Each arm has a shuffled-support copy at the best LR.

**Outcomes, lessons, next.**

| outcome | what we learn | what we do next |
|---|---|---|
| Default step beats no coherence by ≥ 5 points at equal size | I10's claim holds at this size. Merging then fitting works | It becomes the standard final step of every entry |
| KL beats CE by ≥ 2 paired SE | Teacher distribution carries more than labels, as in 2412.14964 | KL becomes default. Donor link is stronger than a data-only fit |
| CE matches KL | Donor adds little over data here | Ask if patch needs F at all; "adds" column leads; try A14 |
| Closed form matches gradient | Editor can work with `solve` alone | Keep `fit` for polish. Saves GPU time |
| Gains alone get most of the coherence gain | Interfaces were a scale problem | Gain repair first in all chains |
| Fit raises `dev`, flat on fresh `check` | Fit is learning listed words | Shorter fit, more fresh words, larger anchor. Then re-run the two best arms |
| Retained battery falls | Support is too strong, or anchor too weak | Raise anchor, try null-space projection (K10), move support away from high-Fisher entries |
| All arms equal none | Support is the limit, not coherence | Round 3 and 4 move budget to selection: gates and LLM picks |
| Shuffled patch matches real support | Mask adds nothing, and capacity alone is enough | Mask choice is open; size is the only lever; push smaller sizes until the shuffled patch and the real one part |

### Round 3. First editors from P0

**Do.** Fresh `check`. 4 LLM runs from P0 at the size cap, with the tools in section E, no notes on two of them, 3 `check` calls per run as totals through the Ladder. Same GPU-seconds for 2 scripted continuations: masked fit plus swap search, and SpIEL-style drop and grow. Add 1 exploratory run from S with no P0. Forecast logging on. Long-shot share: head-copy probe and rank-1 output-only sweep by script.

**Outcomes, lessons, next.**

| outcome | what we learn | what we do next |
|---|---|---|
| Editors beat scripted continuation by rank on all 4 | LLM reasoning adds to the best search at equal size, the critic's claim | Exploit their patches. Run 2 more with notes |
| One editor wins large, others do not | High run variance, as in published runs | Read its record. Turn its recipe into a script and replay it (A12 in `IDEAS.md`) |
| Editors match scripted | At this size, the search does as well | Move LLM to pruning and diagnosis (CH2, CH3) |
| Editors below scripted | Tools or prompt waste reads | Read the record for wasted budget, fix tools, keep the runs as a baseline |
| Forecast error beats the regression | Editors understand the object | Weight LLM proposals in the next round |
| Forecast error matches the regression | Gains are luck or fit | Ask editors for designs, and leave value-setting to `fit` |
| Notes runs beat no-notes runs | Notes are worth carrying | Keep them, and keep a no-notes control |
| An editor finds a shortcut that scores on `dev` only | A new format shortcut | Add it to floors and to the registered failing inputs |
| Run from S beats P0 runs | P0 limits the search | Next round starts half the runs from S |

### Round 4. Combine and shrink

**Do.** Archive with one slot per family. CH11 on the top pairs. Gates on unions (CH2). Iterated reset (CH7). ddmin on the best patch. 2 LLM runs with notes, asked to prune, with the size cap halved. Scripted Hyperband on fit tokens across chains.

**Outcomes, lessons, next.**

| outcome | what we learn | what we do next |
|---|---|---|
| Edits add: union gain near sum | The skill is several independent parts | Assemble by parts, with one composer run |
| Edits overlap: union near max | Runs find one mechanism | Prune hard, and one patch is enough |
| Edits conflict: union below max | Interaction | Sequential fit, and read which pair conflicts |
| Size halves with under 1 paired SE lost | Patch held slack | Halve again until loss appears; that point is the entry |
| Gates beat LLM pruning | Scripted size control is enough | LLM moves to review of gates |
| LLM pruning beats gates | Reasons beat relaxation at this size | Give LLM more of the size budget |
| Frontier flat across chains | Size floor for this skill and these bases | Change basis: gains, local parts, new directions |

### Round 5. Long shots, hold-outs, the held-out read

**Do.** Long shots: layer duplication (CH13), head copy, row writes for the rote stratum, A14 on CUTE, curve on patch (CH12). Replay the winning recipe with no LLM on the `Bolmo-7B` pair, or on Bwen and Blama, if those weights are seeded (A12, D10, G8 in `IDEAS.md`). Hold-outs: EXECUTE, `_rand`. Then pre-list a shortlist of at most 5 patches at 3 sizes, and read `sealed` once. Different model reads the artifacts before closing, per `CLAUDE.md` Provenance 3.

**Outcomes, lessons, next.**

| outcome | what we learn | what we do next |
|---|---|---|
| Held-out gain near `check` gain, EXECUTE moves | A real skill at that size. Refresh rule held | Claim at that size, with samples saved. Open the second skill step |
| Held-out gain well below `check` | Selection noise was larger than planned | Lower N or raise `check` size. Re-estimate η |
| CUTE moves, EXECUTE does not | Patch taught answering format, or a narrow shortcut | Keep as a size result only. Add EXECUTE-style contexts to fit, then re-run CH1 |
| Published words move, fresh words do not | Rote | Report as memory. Move to a procedure-first set of tasks |
| A long shot beats the archive best | Family was under-tried | Give it the exploit share next round |
| Recipe replays on a held-out pair | Method, not a fit to one pair | Write it as a script for the second skill step |
| Recipe does not replay | Fit to S and F | Read which step is pair-specific, and generalize that step |

**After round 5.** The second skill step opens with its own first read: KL-LoRA from `Olmo-3-1025-7B` to `Olmo-3-7B-RL-Zero-IF`, rank 8 `o_proj` at 2.1M values against rank 32 QKVO at 33.5M, plus A14 with IFEval verifiers as the donor-free comparison. Critic T7's items come first: fresh-prompt generator, gap read, EOS scalar comparison. 2605.06241 tested math only, so IFEval is a new test of that recipe.

---

## Ideas found

Each is [I] unless a source is named. New ideas only, numbered K so they stay apart from the ids in `IDEAS.md`.

| id | idea | use | refuted by |
|---|---|---|---|
| K1 | **Gain vector is the writable form of REPAIR.** Set gains from per-coordinate std on ordinary text | Coherence at no new structure | Gain repair leaves all meters and CUTE unchanged against a shuffled-gain control, on 5 varied patches |
| K2 | **Cost-weighted L0.** Penalty weights each gate by its stored size | Optimizes the scoreboard's unit directly | Size curve no better than top-|Δ(n)| at equal size |
| K3 | **Stage 2 is Phase 1.** LT-SFT with Phase 1 already paid. Compare Keep, Reset, Rewind on one mask | Cheapest sparse fit with a donor link | Reset and Keep equal a random mask at the same size |
| K4 | **Patch-coordinate Bezier.** Control point inside the support, skill weighted to early t | Smallest norm with gain | Line matches curve at every norm |
| K5 | **Output projection first.** Port Table 4 of 2605.06241: rank 8 `o_proj` for a character skill | First low-rank arm | Gain at shuffled low-rank level |
| K6 | **Disagreement table on CUTE.** Port Table 2: share of positions where F's top class differs, F's rank in S, entropy ratio | Predicts how small a patch can be, before any fit | No relation between share and S50 across 3 skills |
| K7 | **Disagreement-weighted KL.** KL only at positions where S and F differ, anchor elsewhere | Sharper signal for small supports | No gain over plain KL at equal steps |
| K8 | **Mixed-success CUTE filter.** Keep items S passes on some sampled rollouts | Port of 2605.06241 §5.1 to characters | Filtered fit no better than unfiltered at equal tokens |
| K9 | **Gauss-Newton on support.** δ = Jᵀ(JJᵀ + λI)⁻¹r on support entries, with J by matrix-free products | One global closed-form step across layers | No better than 20 Adam steps at equal forward passes |
| K10 | **Null-space masked gradient.** Project support gradient away from ordinary-text key covariance | Hard retention inside a fit | Retention equal to anchor KL at higher cost |
| K11 | **Two-pass solve for post-norm.** Solve `down_proj`, forward, recompute R through RMSNorm, solve again | Fixes closed form for post-norm layout | Second pass changes realized effect by under 5% |
| K12 | **Refreshable check.** New generated items every round, parents rescored | Stops adaptive fit on a holdout | Gap between `check` and `sealed` no smaller than with a reused `check` of equal size |
| K13 | **Two scoreboard columns, "carries" and "adds".** Share of patch energy inside Δ's span decides the column | Keeps critic T3 visible | Column rank equal on every entry, so the split holds no information |
| K14 | **Notes-withheld control.** One run per round starts blank | Measures the notes' effect and stops narrowing | No difference in family diversity or score over 3 rounds |
| K15 | **Second Phase 1.** Short fit from S on CUTE-style data alone. Compare its mask to Δ's | Separates skill entries from drift in Δ | Overlap equal to chance, and both masks score alike |
| K16 | **Gradient-Δ dot selector.** Per-neuron −⟨∇L(S), Δ(n)⟩. First-order gain of copying that neuron | One backward pass, keeps the logic of `RESEARCH_repair.md` B2 at neuron level | Rank correlation with realized single-group gain under 0.3 |
| K17 | **Gain floor in the results table.** Every entry is compared with gains-only at equal or smaller size | Cheap, strict baseline | Gains-only sits at zero on CUTE, then the line is removed |

---

## Not established

| item | what I tried | what to try next |
|---|---|---|
| Any patch for a character skill | Search on LoRA and sparse adapters for spelling and letter counting; found background only | Round 1 and 2 are the first read |
| REPAIR on a transformer, or on RMSNorm | 2 searches, one extended; 2211.08403 tests CNNs and MLPs | Variance ratio on P0 in round 1 |
| Masked fit right after TIES or DARE | 1 search; DARE states none needed | Round 2 arm on a DARE-style mask |
| Saved Adam moments as Fisher | 1 search; no test found | G2 read in round 1 |
| Whether a curve point beats a line for a large skill gap | T5 tables show under 1 point on small gaps | Round 1 line shape decides |
| Flatness step right after an edit | 1 search; only fine-tuning evidence | Noise arm in round 2 |
| Cross-model attention-head copy | 1 extended search; only within-model interventions found | Long-shot probe in round 5 |
| Gate on neurons of SwiGLU-style MLPs with size-weighted L0 | No paper found | A12 at round 4 |
| Exact budget split across exploit, combine, long shots | No study on edit search | Log per-round yield and revise after round 5 |
| Primary Autoresearch results | README states none; numbers come from secondary pages | Read the repository's own analysis if one is added |
| Draxler's AutoNEB, LayerScale, AWP and spectral normalization for post-edit use | Named only, or abstract only | Read if round 2's noise arm pays |
| ReasonMaxxer LR | Not in tables read in App. B | Read code at the paper's repository if A14 enters a round |
| L40S rate, `decode` speed at 1B | No source. Critic C18 flags costs | Round 1 measures it |
| IFEval score for `Olmo-3-7B-RL-Zero-IF` | 1 search found none. Critic T7 | Read the Olmo 3 report tables when the second skill step opens |
| Whether Δ's top entries are skill or decay | No tensor bytes read here | M3 in `IDEAS.md`, then K15 here |
| 2609.14759's claim on OLMo's norm order | Search summary only; agrees with `RESEARCH_bolmo.md` Q5 by code | Not needed; code read stands |

---

## Queries

All run on 2026-11-05 with the web search tool. Mode in brackets.

1. [standard] REPAIR REnormalizing Permuted Activations for Interpolation Repair layer norm transformer renormalization after merge
2. [standard] sparse fine-tuning language models LT-SFT LoTA SpIEL SpaRTA lottery ticket adaptation mask from task vector
3. [standard] model merging followed by fine-tuning LLM post-merge training recover TIES DARE merge then retrain
4. [standard] mode connectivity Bezier curve pretrained language models transformers low-loss path fine-tuned models
5. [standard] Adam second moment as Fisher information diagonal proxy elastic weight consolidation saved optimizer state importance
6. [standard] hard concrete L0 gate learnable mask over weight delta LoRA sparse adapter differentiable selection singular components
7. [standard] extract LoRA from weight difference SVD fine-tuned model low-rank approximation of delta quality loss rank
8. [standard] reusable holdout Thresholdout adaptive data analysis leaderboard Ladder validation overfitting many rounds
9. [standard] SpaRTA sparse fine-tuning LLM random mask "SpaRTA" adaptation training trainable parameters
10. [standard] elastic weight consolidation large language models continual learning Fisher pretraining forgetting Gemma Llama
11. [standard] sharpness-aware minimization after model edit weight perturbation LoRA flat loss landscape Flat-LoRA
12. [standard] knowledge editing closed-form weight update null-space projection MEMIT EMMET AlphaEdit unified framework preservation memorization
13. [standard] neuron merging compensating pruned neurons data-free ZipIt Firefly neural architecture descent splitting neurons GradMax zero output growth
14. [standard] training only normalization layers LayerNorm tuning fine-tune gain parameters language model transfer
15. [standard] layer duplication LLM repeat middle blocks RYS Ng neuroanatomy leaderboard duplicate layers benchmark
16. [standard] Autoresearch Karpathy agent loop overnight experiments results notes population of agents
17. [standard] "Composable Sparse Fine-Tuning for Cross-Lingual Transfer" Ansell lottery ticket sparse fine-tuning algorithm arXiv
18. [standard] AlphaEdit null-space constrained knowledge editing arXiv BetaEdit null space leakage Gupta EMMET "unified framework for model editing"
19. [standard] model merging in pre-training of large language models merge and resume training experiment checkpoints averaging segments
20. [standard] distilling a sparse adapter knowledge distillation teacher logits fine-tuned LLM into LoRA student KL loss same base model
21. [standard] gradient projection continual learning A-GEM orthogonal gradient descent language model fine-tuning retain skill projected update protect set
22. [standard] adaptive evaluation bias best-of-N agents selection winner's curse held-out repeated model selection LLM agent population evolutionary loop memory sharing across runs
23. [standard] Darwin Gödel Machine AlphaEvolve population of LLM-proposed programs archive stepping stones exploration results
24. [extended] keep-if-better self-improvement loop prompt optimization selection set score exceeds held-out accuracy 13 to 20 points 16 selection items
25. [standard] Roelofs meta-analysis of overfitting in machine learning Kaggle holdout reuse competitions adaptive overfitting little evidence
26. [standard] karpathy autoresearch GitHub README modify train.py keep or discard loop
27. [extended] post-norm transformer OLMo reordered norm renormalize after model merging RMSNorm activation statistics variance collapse language model interpolation
28. [extended] attention head transplant between language models copy attention heads weight surgery interpretability induction heads graft 2026
29. [extended] minimal sparse weight difference between fine-tuned and base LLM percent of delta needed to keep performance task vector compression pruning delta 99%
30. [standard] "Parameter-Efficient Transfer Learning with Diff Pruning" Guo Rush Kim arXiv
31. [standard] "BitFit" Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models arXiv bias-only
32. [extended] memory notes shared between agent runs improves subsequent attempts; insights file across LLM agent attempts experiment research agent persistent learnings evaluation
33. [standard] Model soups averaging weights of multiple fine-tuned models greedy soup held-out validation Wortsman arXiv
34. [standard] AlphaEvolve evolutionary coding agent program database islands LLM proposes mutations results distributed
35. [standard] elastic weight consolidation effect diminishes large-scale pre-trained language models rescaling regularization Kruengkrai Yamagishi
36. [extended] LoRA or sparse adapter teach character-level skill spelling counting letters LLM fine-tuning small data strawberry character understanding
37. [standard] Olmo-3-7B-RL-Zero-IF IFEval instruction following RL checkpoint Allen AI card RL-Zero GRPO score

Note. Query 24 uses words from an earlier search summary, and the paper itself came from query 22's result list (2610.09239), read in full abstract and §1, §3 parts.

---

## Sources with read level

Downloads as text are in
`/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/a9cc7caa-2b50-4aac-a13f-263acd1bbf87/scratchpad/lit_coherence/`. All were treated as data. No downloaded code ran.
No source here was read as FULLTEXT for every claim, so PARTIAL names the parts read.

### Coherence

| source | level | parts read |
|---|---|---|
| REPAIR, 2211.08403 | PARTIAL | §2 to §5.2, Figs. 1 to 5 captions |
| Git Re-Basin, 2209.04836 | ABSTRACT | through REPAIR's account; earlier copy in `LIT_surgery.md` |
| LoTA, 2406.16797 | PARTIAL | §1 to §5.4, Tables 1 to 6, App. A.2 |
| SpIEL, 2401.16405 | PARTIAL | abstract, §3, Tables 1, 3, 4, App. C, D, E part |
| LT-SFT, 2110.07560 | PARTIAL | §2, §3.1, footnote 4 |
| SpaRTA, 2502.15975 | PARTIAL | abstract, §4 parts, Tables 3, 4, 7.2 |
| RoSA, 2401.04679 | PARTIAL | abstract, Table 1 |
| RIGSA, 2511.01794 | PARTIAL | abstract, §3 |
| Partial-LoRA, 2512.22495 | ABSTRACT | plus §1 |
| TASO, 2509.17688 | ABSTRACT | |
| FineGates, 2602.09169 | PARTIAL | abstract, §3 opening |
| DiffPruning, 2012.07463 | PARTIAL | §3, §4, Table 1 |
| BitFit, 2106.10199 | ABSTRACT | plus Table 1 row |
| Hard concrete, 1712.01312 | PARTIAL | §2.2, §4 settings |
| Gumbel, 1611.01144; Concrete, 1611.00712; STG, 1810.04247 | ABSTRACT | |
| SoRA, 2311.11696 | PARTIAL | abstract, §3 |
| IMPART, ACL 2025 | PARTIAL | §1, §3, Tables 2, 3 |
| Bolmo, 2512.15586 v2, local copy | PARTIAL | §3.2.1, §3.2.2 |
| FitNets, 1412.6550 | PARTIAL | §2.2 |
| Attention transfer, 1612.03928 | ABSTRACT | plus §3 headers |
| Mai et al., 2603.12433 | ABSTRACT | |
| EBFT, 2402.12419 | PARTIAL | abstract, §3, Tables 1, 6 |
| SparseGPT, 2301.00774 | PARTIAL | §3.1 |
| Wanda, 2306.11695 | PARTIAL | §3 importance definition |
| KL-LoRA and ReasonMaxxer, 2605.06241 | PARTIAL | §2.3 to §6.3, App. A, B |
| Prompt distillation, 2412.14964 | PARTIAL | abstract, §3, §4, Table 2 |
| MEMIT, 2210.07229 | PARTIAL | §4.2, §4.3, Table 1, App. B.3, B.4 |
| EMMET, 2403.14236 | ABSTRACT | plus §3 opening |
| AlphaEdit, 2410.02355 | PARTIAL | abstract, §3 |
| AlphaEdit reproducibility, 2606.26783 | PARTIAL | abstract, §1, table captions |
| EWC, 1612.00796 | ABSTRACT | formula read through 2505.05946 §2 |
| Gemma EWC, 2505.05946 | PARTIAL | abstract, §2 to §4 |
| MAS, 1711.09601 | ABSTRACT | plus §1 |
| L2-SP, 1802.01483 | ABSTRACT | |
| Kruengkrai and Yamagishi, COLING 2022 | ABSTRACT | search summary |
| FAdam 2405.12807; Kunstner et al. | ABSTRACT | search summary |
| I-GEM, 2601.02500 | ABSTRACT | search summary; file downloaded |
| GAIN, 2604.04516 | PARTIAL | abstract, §1, Table 1, §4 parts |
| LayerNorm transfer, 2302.00378 | PARTIAL | abstract, Table 1, 3 rows |
| LN-tuning, 2211.08682 | ABSTRACT | plus setting lines |
| LayerNorm PEFT, 2403.20284 | ABSTRACT | search summary |
| Garipov, 1802.10026 | PARTIAL | §3, §4 |
| Qin et al., 2210.14102 | PARTIAL | abstract, §4 Q2, Q3, App. A, B.7, B.8 |
| Zhao et al., 2005.00060 | PARTIAL | abstract, §1, Table 1 |
| LoRA-Curve, 2605.29580 | PARTIAL | abstract, §3.2, §3.3, §5.1 opening |
| Mirzadeh, 2010.04495 | ABSTRACT | |
| Adilova, 2307.06966 | ABSTRACT | |
| Scaling LMC, 2606.23607 | ABSTRACT | |
| Thomson report, 2608.27147 | PARTIAL | §3.3.2 Model Merging text |
| Branch-and-Merge, 2407.08699 | PARTIAL | Alg. 1, Table 3, hyperparameter text |
| Merging CPT, LaMDAgent, Sakana, TIES, DARE, AgentPatch, DG-Hard | as in `RESEARCH_repair.md` | cited through that file |
| Neural Organ Transplantation, 2601.13580 | PARTIAL | §3.4, §3.6, §5.6, Table 10; reliability warning in `LIT_surgery.md` |
| Mixture of Training, 2608.13277 | PARTIAL | §2, §3, §4, Tables 1, 2 |
| BTS, 2502.00075 | ABSTRACT | plus §1, read for design only |
| SAM, 2010.01412 | PARTIAL | §3 setting line |
| Flat-LoRA, 2409.14396 | PARTIAL | abstract, §3, Table 3 |
| AWP, 2004.05884; spectral normalization, 1802.05957 | ABSTRACT | |
| Shrink and perturb, 1910.08475 | PARTIAL | §4 opening |

### Operations

| source | level | parts read |
|---|---|---|
| GradMax, 2201.05125 | PARTIAL | §1, §3 opening |
| Firefly, 2102.08574 | ABSTRACT | |
| ReZero, 2003.04887 | ABSTRACT | |
| Neuron merging, 2010.13160 | ABSTRACT | |
| ZipIt, 2305.03053 | ABSTRACT | earlier copy in `lit_surgery/txt2` |
| RYS post, dnhkng.github.io/posts/rys/ | PARTIAL | page summary from a fast reader; secondary tools for Parts II, III |
| Single heads across families, 2610.25026 | ABSTRACT | search summary |
| WSP sources, Exp 8, Exp 9, WSPBench, OpenWiSH | as in `LIT_surgery.md` §8 | `hh_exp9.md` reopened here |

### Search and validation

| source | level | parts read |
|---|---|---|
| Successive halving, 1502.07943 | ABSTRACT | |
| Hyperband, 1603.06560 | PARTIAL | Alg. 1 |
| ASHA, 1810.05934 | ABSTRACT | |
| PBT, 1711.09846 | PARTIAL | abstract, §3, §4.1.1 |
| Thresholdout, 1506.02629 | PARTIAL | §1, §4.1, Fig. 1, simulation settings |
| Ladder, 1502.04585 | PARTIAL | abstract, Fig. 1, Theorem statement |
| Roelofs et al., NeurIPS 2019 | ABSTRACT | search summary |
| SIREN, 2605.05973 | PARTIAL | abstract, §1, §3 opening |
| Winner's curse in self-improvement, 2610.09239 | PARTIAL | abstract, §1, §3 parts, §5 parts |
| Best-of-N judges, 2603.12520 | ABSTRACT | |
| DGM, 2505.22954 | PARTIAL | abstract, §1, §4.3 |
| AlphaEvolve, 2506.13131 | ABSTRACT | search summary, secondary pages |
| Model soups, 2203.05482 | ABSTRACT | search summary |
| Fusing fine-tuned models, 2204.03044 | ABSTRACT | |
| Autoresearch README | PARTIAL | fetched through a fast reader |
| Wu and You, 2610.24090 | ABSTRACT | |

### Parent files read for this work

`IDEAS.md` (top sections, rest skimmed), `RESEARCH_repair.md` §8 and scattered, `RESEARCH_bolmo.md` Q1, Q4, Q5, Q8, facts, `LIT_surgery.md` §8, Ideas found, `review_2026-11-05_critic_v1.md`, `FRAME.md` opening, `SPEC.md` partition tables.
