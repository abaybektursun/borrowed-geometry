# BYTEGRAFT: literature facts for the repair baseline set, 2026-11-05

Facts for a spec, not a spec. Nothing was run. No weights, training or inference.

Read levels are in "Sources with read level". Only 4 papers and one repo are FULLTEXT. The rest are PARTIAL with the sections named,
or ABSTRACT. The brief asked for full reads. The volume (4.2 MB of cleaned text across 52 PDFs) did not fit one reader, so I read the
sections that bear on each question and say so. A finding is stated only from text I read for that claim.

Tags: `[inference]` is mine, not a source. `[computed]` is arithmetic on source numbers. Anything else has a citation.

## Answer

- **Closest prior work:** SPEAR-MM (2511.08500). A 500B-token continued-pretraining run on LLaMA-3.1-8B, post-hoc selective
  restoration per parameter group with SLERP. GSM8K retention 97.5% against 69.5% for the full run, keeping 80% of the domain gain
  [computed from Table II]. No interface change, no intervals, one model.
- **Target status:** not done across an interface change. Selection on a long pair is done at parameter-group level, not below it.
- **LLM recipe choice:** yes, three times at recipe or evidence level. LaMDAgent (gpt-4o), Self-Developing (the seed LLM writes merge
  code), AgentPatch (gpt-5.5 picks behaviour spans that drive a neuron mask). None reads or writes weights. `FRAME.md` §2 item 1 needs
  narrowing.
- **The biggest open fact is not in the merging literature.** Stage 1's Math score is unpublished, and the delta starts at Stage 1, not
  at Olmo 3. On all nine 1B tasks with a published Stage 1 score, Stage 2 raised the score.

## Bolmo facts used below

Sources: Bolmo arXiv v2 §3.2.2, §4, App. A, App. C, App. F Tables 7 and 8; `olmo_core/config.json` on both model cards; checkpoint key
lists in the scratchpad `bolmo_research/`.

| fact | 7.6B (Bolmo 7B) | 1.5B (Bolmo 1B) |
|---|---|---|
| Stage 2 steps, batch | 150K, 64 | 150K, 64 |
| Optimizer | AdamW, β 0.9/0.95, ε 1e-8, grad norm 0.5 | same |
| Peak LR, body / local models | 1.83e-5 / 3.66e-5 | 2.6e-5 / 5.2e-5 |
| Schedule | linear warmup 10%, linear to 0 (`alpha_f` 0.0) | same |
| Weight decay | 0.1; 0.0 only on `local_encoder.embedding` and `expanded_embeddings` | same |
| Throughput per H100, Stage 2 (Table 8) | 6.3K tokens/s | 27.7K tokens/s |
| Tensors after dropping `model.teacher.*` and `optim.*` | 439 (352 body) | 263 (176 body) |
| 2D tensors with at least 1024 elements | 281 | 169 |
| Largest shapes | FFN 11008×4096, attn 4096×4096, table 100278×4096 | FFN 8192×2048, attn 2048×2048, table 100278×2048 |
| Sum of min²·max over 2D tensors [computed] | 3.11e13 | 2.98e12 |

- FFN form: `w2(silu(w1(x)) * w3(x))` (`bolmo-core/src/olmo_core/nn/bolmo/local_models.py:148`). So `w1` is the gate projection, `w3` the up projection, `w2` the down projection.
  That line is the local-model FFN. The body FFN has the same shapes and I assume the same form.
- Stage 1 and final share all `model.*` keys and shapes, except 3 `model.teacher.*` tensors present only in Stage 1 (1B headers checked).
- Checkpoint Adam state: `exp_avg`, `exp_avg_sq`, `step` exist for all 439 tensors at 7.6B final and for 87 tensors at Stage 1.
- CUTE-style data: about 75M tokens, about 0.04% of the mix (App. C). Stage 2 used 39.3B of about 172B tokens. Under uniform sampling
  that is about 17M CUTE-style tokens [computed; uniform sampling is an assumption].

Scores used (Tables 1, 2, 3, 4):

| | Olmo 3 7B | Olmo 3 continued | Bolmo 7B | Bolmo 7B Stage 1 |
|---|---|---|---|---|
| CUTE | 56.9 | 72.9 | 78.6 | not published |
| Math | 55.3 | 49.8 | 48.9 | **not published** |
| GSM8K | 73.1 | 67.6 | 68.0 | not published |
| MATH | 37.5 | 32.0 | 29.8 | not published |

| 1B suite | OLMo 2 1B | Stage 1, End NC(F), Table 3 | Bolmo 1B final, Table 2 |
|---|---|---|---|
| ARC | 61.4 | 56.2 | 59.0 |
| MMLU | 40.4 | 34.6 | 37.2 |
| CSQA | 66.0 | 61.9 | 64.2 |
| HellaSwag | 68.9 | 61.4 | 67.0 |
| WinoGrande | 65.2 | 65.0 | 65.7 |
| SocialIQA | 55.1 | 51.7 | 54.7 |
| PIQA | 76.4 | 71.9 | 74.9 |
| Basic Skills | 72.9 | 69.0 | 73.3 |
| CUTE | 27.5 | 28.8 | 60.0 |

Table 2's 23 tasks contain no GSM8K and no MATH. Table 3 also shows the boundary effect at Stage 1: boundary accuracy 96.0 gives core
average 42.5, 99.2 gives 55.6, oracle boundaries give 57.9.

---

## 1. Spectral Unforgetting, DG-Hard (2605.20296, FULLTEXT, repo read)

**Operator (Alg. 1, Eq. 4, 10, 11).** For each 2D delta Δ = W_ft − W_base of shape m×n: SVD Δ = U diag(s) Vᵀ. β = min(m,n)/max(m,n). Threshold
τ* = (ω(β)/μ_β)·median(s), where ω(β) = sqrt(2(β+1) + 8β/((β+1) + sqrt(β²+14β+1))) and μ_β is the median of the Marchenko-Pastur singular-value
law. Keep s_i only if s_i > τ*. Output W_base + Δ*. Square case: ω = 2.309, τ* ≈ 2.858·median(s).

**Notation conflict.** The paper's ω(β) (2.309 at β = 1) is Gavish-Donoho's λ*(β). In Gavish-Donoho, ω(β) means the unknown-σ coefficient (2.858 at
β = 1; §I, Eq. 4 and text after it). The repo's `dg_omega` follows the paper. A spec must name the formula, not the symbol.

- **Inputs:** two checkpoints. **Data:** none.
- **Hyperparameters:** none in the headline. Repo defaults `--scale 1.0 --sigma dg --min-numel 1024`.
- **Cost:** ≤ 3 minutes on one A100-80GB; peak GPU memory about 2× parameter footprint plus a buffer (App. B). Per matrix O(min²·max).
- **Shown on:** Qwen3.5-4B (thinking mode) and Llama-3.2-3B-Instruct, 7 tasks, 14 fine-tunes, 9 held-out benchmarks, 126 triples: 30 lost, 55 improved,
  41 unchanged at ±3 pp (§3.4). Training (Table 8): AdamW, peak LR 1e-5, warmup 3%, linear decay, **weight decay 0**, effective batch 64, **3 epochs**, seed 42
  only.
- **Main numbers (Table 1):**

| method | % healed | U-retention | % preserved | on-task ret. | Clean-up | Retention | Combined |
|---|---|---|---|---|---|---|---|
| DG-Hard | 80.9 | 85.4 | 73.1 | 97.3 | 83.1 | 83.5 | 83.3 |
| WiSE-FT α = 0.5 | 76.3 | 90.2 | 55.8 | 97.5 | 82.7 | 71.0 | 76.4 |
| FAPM | 86.9 | 97.6 | −6.2 | 77.8 | 91.9 | 0.0 | 0.0 |

- **Per cell (Tab. 10):** DG-Hard wins 7, WiSE-FT 4, ties 3. On Qwen 6 and 0. On Llama 1 and 4, ties 2. The win is a reasoning-model result.
- **Buckets (Tables 2, 3):** % preserved at gain 20-40 pp: 80.4 vs 55.4. % healed at loss 3-10 pp: 74.6 vs 65.1. At loss 20-40 pp WiSE-FT leads: 98.1 vs 86.3.
- **Worst cell:** Qwen/MedQA GSM8K 92.95 → 1.14; WiSE-FT returns 85.9, DG-Hard 81.6 (Table 14).

**App. A, signal-plus-noise evidence.**
- Signal side is cited, not measured: LoRA rank, intrinsic dimension, effective rank, sparsity.
- The direct check is **one tensor**: Llama-3.2-3B `mlp.up_proj` layer 14, 8192×3072. 30 singular values above τ*, 3042 at or below the bulk edge.
- MP-fit (Eq. 8, 1 minus KS distance to the MP CDF at σ̂): Δ 93.1%, kept part 1.0%, removed part 94.0%.
- σ̂ comes from the same spectrum's median. So the fit is not an independent test [inference].

**App. B.** Median rule assumes r ≪ p, so the median sits in the bulk. Scope: ndim ≥ 2 and ≥ 1024 elements; ndim > 2 reshaped to 2D; 1D left at fine-tuned values.

**App. C, metrics exact.** Partition from the fine-tuned model at ±3 pp, fixed across methods.
- % healed = mean over lost set of (s_M − s_F)/(s_B − s_F).
- % preserved = mean over improved set of (s_M − s_B)/(s_F − s_B).
- On-task ret. = mean s_M(task)/s_F(task).
- Non-damage (the paper's name; "U-retention" below) = share of unchanged triples with s_B − s_M < 3 pp.
- Clean-up = HM(% healed, U-retention). Retention = HM(% preserved, on-task ret.). Combined = HM(Clean-up, Retention). HM floored at 0; sub-statistics clipped to [0,100] in App. F.
- Per-cell scores use mean ratios because n ≈ 9 makes % statistics unstable.

**App. I.1.** Share of squared singular mass below the bulk edge, six pairs (Table 16): `up_proj` 0.93, `gate_proj` 0.93, `down_proj` 0.55, `v_proj` 0.41, `k_proj` 0.37,
`o_proj` 0.10, `embed_tokens` ≈ 1.00. `q_proj` 0.025 on Llama against 0.91 on Qwen, 36× (Table 17). The paper calls its explanation preliminary and untested.

**App. I.2, mask test.** Pairs Qwen+Winogrande and Llama+MedQA. Outside the mask the full delta is kept. `embed_tokens` and `lm_head` stay repaired in all four conditions.

| mask | Qwen GSM8K | Qwen task | r | Combined | Llama GSM8K | Llama task | r | Combined |
|---|---|---|---|---|---|---|---|---|
| ALL | 87.7 | 89.4 | 0.314 | 72.6 | 73.8 | 57.7 | 0.186 | 79.5 |
| mlp_only | 89.2 | 89.0 | 0.633 | 73.7 | 71.0 | 57.3 | 0.540 | 79.5 |
| attn_only | 58.5 | 89.7 | 0.966 | 0.0 | 70.4 | 57.7 | 0.874 | 82.9 |
| gate_up | 87.6 | 89.6 | 0.780 | 67.4 | 69.7 | 57.5 | 0.730 | 75.3 |

r is Frobenius retention of the delta. At canonical settings DG-Hard removes 69% to 81% of the delta norm [computed].

**App. I.3, element-wise baselines (Tables 20, 21).** Canonical: WiSE-FT 0.5 Combined 67.5 and 72.8; TIES k = 0.2, λ = 1, r = 1.000, 0.0 and 5.4; DARE p = 0.5 rescaled,
r = 1.155, 7.9 and 0.0; DG-Hard 72.6 and 79.5. Matched r = 0.5: WiSE-FT 67.5 and 72.8; TIES 21.3 and 47.4; DARE-Linear 22.0 and 42.5 (realized r 0.354); DG-Hard 81.5 and 90.4.
At canonical settings TIES and DARE barely move the model, because r ≈ 1 (both tables). Two pairs, one seed.

**How FAPM and WiSE-FT were configured (App. H.1).** WiSE-FT α = 0.5, called canonical. FAPM "published 90% reversion rate". TIES k = 0.2, λ = 1. DARE p = 0.5, rescaled.
None was tuned. Scope for all post-hoc methods is the same filter (App. D.5).

**Repo, `github.com/BrickleRex/dghard`, Apache-2.0, last push 2026-05-18, read as text, not run.**
- Entry point: `dghard repair --base DIR --ft DIR --out DIR [--scale 1.0] [--sigma dg|ours] [--min-numel 1024] [--device auto] [--report F] [--dry-run]`.
- Python: `dghard/repair/dg_hard.py`, class `DgHardRepair(sigma_estimator, scale, min_numel, device, layer_mask)`. `layer_mask` is a regex list and is **not** on the CLI.
- **Contains no FAPM, WiSE-FT, TIES or DARE code.** Only `repair/dg_hard.py`, `io.py`, `validate.py` and benchmarks. Baseline code behind Tables 1, 20, 21 is not public.
- Scope filter (`apply`, `_compute_deltas`), and four differences from the paper:
  1. `delta.ndim != 2 or numel < min_numel`: passed through at the fine-tuned value. The paper says ndim > 2 is reshaped. The repo does not reshape.
  2. The loop runs over `base_sd`. Keys present only in the fine-tuned checkpoint are **dropped silently**.
  3. Shape mismatch or `|Δ|max ≤ 1e-8`: **base value kept**, silently for shape.
  4. `RuntimeError` in SVD: warning, then full delta kept. This is a fallback that hides a failure.
- SVD in fp32, batched by shape on GPU, per-tensor fallback on out-of-memory. At 7.6B the `w1`, `w3` shape group is 64 tensors of 180 MB: 11.5 GB for the input and again for U, before workspace [computed]. On a 48 GB card the fallback may trigger.
- Safetensors only. `validate.py` fails on `model_type` or `architectures` mismatch. Output is one shard with config and tokenizer copied from base.

**Does DG-Hard assume a short fine-tune?** Not stated as an assumption. In practice yes: every experiment is 3 epochs at LR 1e-5 with weight decay 0. No continued-pretraining pair is tested. §5 names one failure:
"when the useful signal is spectrally diffuse". §3.1 attributes the noise to "thousands of mini-batch residuals". ReClor (about 4.6k train) gives about 216 steps [computed].

**The noise model under a 39B-token run. All inference, with the sources that bear on it.**

| quantity | DG-Hard fine-tune | Bolmo Stage 2, 7.6B |
|---|---|---|
| steps | about 216 (ReClor) | 150,000 |
| sum of LR over steps [computed] | about 1.1e-3 | 1.37 (body), 2.75 (local) |
| weight decay | 0 | 0.1 |
| shrink of weights from decay alone [computed] | 1.000 | body ×0.872, local ×0.760 (1.5B body ×0.823) |

1. **Δ has a term DG-Hard's model does not contain.** Under standard AdamW, Δ_body includes about −0.128·W_S1 at 7.6B. That term has the full spectrum of a trained weight matrix. It is neither low-rank nor IID.
   Its top directions would be kept as "signal" and its tail reverted as "noise", with no link to any skill. GRRR 2609.22146 §4.1 fits this: spectral cosine above 0.9999 on every post-training transition, near-uniform scale shift.
   This reading of decay as the cause is mine; GRRR does not test it.
2. **The noise is not IID in long or structured runs.** Spectral Edge 2603.15678, Property 1: noise eigenvalue variation exceeds the MP prediction by O(100×), from structured SGD noise. That is step windows on 51M and 124M models, not a whole-run delta.
3. **The median rule stops being a noise estimate.** If rank is a large share of p, the median sits inside the signal. The rule then keeps a fixed share set by spectral shape. For s_i ∝ i^(−a) on a square matrix, kept share is 0.5·2.858^(−1/a): 0.061 at a = 0.5, 0.175 at a = 1, 0.296 at a = 2 [computed]. It cannot report "no noise here".
4. **CUTE may be low-energy.** CUTE-style data is 0.04% of the mix. A hard cut keeps by energy, not by skill. This is the failure §5 names.
5. **Measurable offline before any eval:** per tensor, cos(Δ, −W_S1), ‖Δ + cW_S1‖/‖Δ‖, MP-fit, kept rank, r. A registered failing input is a synthetic Δ of equal shape with known rank plus IID noise.

Prediction with refutation [inference]: canonical DG-Hard keeps less than half of Stage 2's CUTE gain on 7.6B. Refuted if CUTE at DG-Hard is above the midpoint of Stage 1 and final.

**Fails when:** signal is diffuse (§5); attention noise is high and the mask excludes MLP (I.2); on the non-reasoning model WiSE-FT wins per cell (Tab. 10); severe single-benchmark losses, where WiSE-FT heals more (Table 3).

---

## 2. FAPM and other post-hoc methods

### FAPM (2509.08255, EMNLP 2025, FULLTEXT; code read)

- **Operator (Eq. 1, App. A):** per tensor, S = |Δ| − avg(|W_pre|)·|Δ|/|W_pre|. Keep top (1 − s) by S, zero the rest of Δ. Add to W_pre.
- **Inputs:** two checkpoints. **Data:** none. **Hyperparameter:** s = 0.9 for all models and datasets (App. B.1).
- **Cost:** sorting only. "A very short time" (§3).
- **Shown on:** Llama3-8B, Qwen2-7B, LR 1e-5, batch 64, 3 epochs, 8 tasks.
- **Metric:** downstream accuracy, mean of C-Eval, GSM8K, MMLU, HumanEval. **Main numbers:** "0.25% forgetting, 99.67% downstream" (abstract). On Llama3-8B general mean 0.6112 against pre-trained 0.6132 (§5.1, Table 1).
- **Code:** `secretflow/ACoLab/PaperCode/FAPM/FAPM.py`, Apache-2.0. Loops over every `state_dict` key in bfloat16; `embed` and `norm` skip is commented out; `k = int(numel*0.1)`; `argsort`. No ε, so W = 0 gives inf or NaN in S.
- **Fails when:** retained task or incidental gains matter. In DG-Hard Table 1: % preserved −6.2, on-task 77.8. In Table 14 FAPM's Qwen rows sit at Pre-trained scores (Results 0.4986 on WikiQA against Full-SFT 0.9651). FAPM's own setup has extreme forgetting (Full SFT GSM8K 0.075), an easy target.
  Downstream accuracy falls past 90% (App. D). Decay term under FAPM: |Δ|/|W| is constant, so S reduces to c(|W| − avg|W|) and keeps large weights [inference].

### WiSE-FT (2109.01903, PARTIAL: §3 operator, Fig. 1)

- **Operator:** (1−α)θ0 + αθ1, Eq. 1. α ∈ [0,1]. **Data:** none to compute; α needs a validation set unless fixed. **Default:** α = 0.5 in Dang, DG-Hard.
- **Shown on:** CLIP fine-tunes. **Metric:** ID accuracy and accuracy under shift. **Code:** `mlfoundations/wise-ft`, license field NOASSERTION.
- **Fails when:** DG-Hard Table 2: on large gains it loses about half. Same as Task Arithmetic for one delta (DG-Hard I.3).

### Task Arithmetic (2212.04089, PARTIAL: §2, §3 operator)

- **Operator:** θ_new = θ + λτ, λ set on held-out validation sets. Forgetting by negation. **Code:** `mlfoundations/task_vectors`, no license listed.
- **Evidence for:** In-the-wild 2511.21437: of six methods on 4 LLMs and 16 benchmarks, only Task Arithmetic reliably gains (abstract, §1). Gains are limited.

### TIES (2306.01708, PARTIAL: §3, Alg. 1)

- **Operator:** trim τ to top k% by magnitude; elect majority sign; average sign-aligned entries; θ_init + λτ_m. Defaults k = 20%. For one delta sign election is identity (DG-Hard §2).
- **Code:** `prateeky2806/ties-merging`, BSD-3-Clause; also in mergekit (LGPL-3.0). **Fails:** collapses HellaSwag at matched r (DG-Hard Tables 20, 21).

### DARE (2311.03099, PARTIAL: §1, §3)

- **Operator:** m ~ Bernoulli(p); δ̃ = (1−m)⊙δ; δ̂ = δ̃/(1−p). Tolerance of p grows with size; up to 99% at 70B. **Code:** `yule-BUAA/MergeLM`, no license listed; mergekit.
- **Note:** rescaling gives expected Frobenius ratio 1/sqrt(1−p), 1.414 at p = 0.5 [computed]. DG-Hard Tables 20, 21 report realized r = 1.155 on both pairs and blame single-seed mask variance. 1.155 is 1/sqrt(0.75), the value for p = 0.25 [computed]. Mask variance over billions of entries cannot give an 18% gap [inference]. Treat DG-Hard's DARE row as unverified; it may have run another drop rate.

### SLERP

- **Operator (Branch-and-Merge §2):** τ′ = sin((1−c)ϑ)/sin ϑ·τ1 + sin(cϑ)/sin ϑ·τ2, ϑ the angle. White 2016 (1609.04468) is metadata only.
- Applied per tensor in mergekit. On vectors of unequal norm the result's norm is not held fixed, despite SPEAR-MM's "norm preservation" [inference].
- **Fails:** Mapping 2510.17776 Tables 24, 26: on Qwen2.5 base with Coder, SLERP 0.2 and 0.8 show more forgetting than linear on several categories.

---

## 3. Selection and decomposition of a delta

### LATA (2502.20186, PARTIAL: §1-5.2 up to Table 5)

- **Operator:** three checkpoints. τ_instr = pre − base, τ_comp = ft − base. Per layer cos(τ_comp, τ_instr). Rank layers. Weight: Linear r_i/L, Log log_L(r_i), or Threshold σ. τ′ = weights·(ft − pre). Target + λτ′.
- **Data:** none. **Hyperparameters:** λ 0.5, 1.0, 1.5; σ. **Cost:** cosines only.
- **Shown on:** Gemma-2-9b, Llama-3-8B, public task fine-tunes. **Metric:** WikiText-2 perplexity, GSM8K, HumanEval, GPT-4 harm score.
- **Numbers (Table 3, Gemma):** UA + Math: perplexity 10.27 vs TA 11.46, GSM8K 0.8408 vs 0.8211. **Code:** no link in the PDF.
- **Fails when:** no third checkpoint exists. Bolmo's Stage 2 has no public counterpart. The closest reference vector is Olmo's own mid-training delta, see Ideas.

### TSV (2412.00081, CVPR 2025, PARTIAL: §1-4.1). Reached by search; `chatpaper.com/paper/87084` returned HTTP 500, and the search index labels that page TSV.

- **Operator:** per-layer SVD of Δ. TSV-C keeps top-k singular triples per task. TSV-M: concatenate kept U and V across tasks, whiten by Procrustes (U⊥ = PQᵀ where Û = PDQᵀ), recombine.
- **Data:** none. **Numbers:** 3% of components drops mean accuracy 1.5 points (ViT-B-32, 20 tasks, Fig. 2); compress 10× keeps 99% accuracy. **Code:** `AntoAndGar/task_singular_vectors`, Apache-2.0.
- **Scope:** vision only. Single-delta TSV-C is rank truncation, the same family as DG-Hard.

### Decomposing Task Vectors, DeVec (2512.22511, PARTIAL: §1-3.2, Tables 1, 2, §4.3 opening)

- **Operator:** P_i = U_iU_iᵀ. Chain P_1…P_k. Eigenvectors with eigenvalue > τ = 0.85 span shared subspace. Shared part = P_shared W_i. Unique part = W_i − shared. Recombine with separate coefficients.
- **Data:** none. **Cost:** SVD and eigendecomposition per layer. **Needs:** a pool of task vectors.
- **Numbers:** 47% less toxicity on ToxiGen on LLAMA-2-7B with general scores held; +5% on 8-task image merge. **Code:** no link found.

### Purifying Task Vectors, PAVE (2510.14697, EMNLP 2026, PARTIAL: §1-3)

- **Operator:** ΔW_PAVE = SVD_r(W_FT·C)·C⁻¹ − W_B, C = XXᵀ from layer input activations. Rank r set by greedy allocation on normalized activated pruning error.
- **Data:** a small sample of task training examples. **Numbers:** EMR on GLUE with RoBERTa 80.18 → 84.28. Also LLaMA-2-7B math and coding, ViT. **Code:** `ABgit111/purified_task_vector`, no license listed.
- **Relevance:** the only method here whose basis depends on a named skill's activations. **Fails when:** C is ill-conditioned [inference]; Theorem 1 assumes symmetric positive definite C.

### When Shared Knowledge Hurts, SVC (2602.05536, ICML 2026, PARTIAL: abstract, §1-3.2)

- **Operator:** on a merged task matrix, project each task's response onto the merged spectral basis; rescale singular values with coefficient above 1. **Data:** none. **Numbers:** improves TA by 13.0%. **Code:** `lyymuwu/SVC`, no license listed.
- **For one delta:** no over-counting to correct, so no effect expected [inference].

### LoX (2506.15606, COLM 2025, PARTIAL: abstract, §1, §3.2)

- **Operator:** extrapolate W + α·Proj_k(ΔW_align), Proj_k(M) = U_kU_kᵀM, U from SVD(ΔW_align). k tested 10, 100, 500, 2000.
- **Data:** none. **Metric:** attack success after fine-tuning; R_ft/R_align projection ratio. **Numbers:** ASR falls 11% to 54% in absolute terms (abstract). **Code:** `VITA-Group/LoX`, license not checked.
- **Relevance:** it protects an earlier skill's subspace rather than cutting the later delta. See Ideas.

---

## 4. Search-based recipes

### Evolutionary Optimization of Model Merging Recipes (2403.13187, PARTIAL: §2, §3 setup, Table 1)

- **Operator:** TIES with DARE, layer-wise density and mixing per transformer block and embedding layer. Also data-flow connections between models.
- **Search:** CMA-ES in Optuna, defaults; start 0.5, σ 1/6, population 4 + ⌊3 ln n⌋; 1000 trials. Fitness: accuracy on all 1069 training samples of MGSM-JA.
- **Selection:** best trial by the **same** training accuracy. Test set separate.
- **Numbers (Table 1):** Mistral 7B family. MGSM-JA 52.0 against sources 9.6, 18.4, 30.0; JP-LMEH 70.5 against 66.1. **Code:** `SakanaAI/evolutionary-model-merge`, Apache-2.0.

### SuperMerge (2412.10416, PARTIAL: abstract, §3, Eq. 4)

- **Operator:** θ_m(j) = θ_p(j) + Σ_i tanh(w(i,j))·τ(i,j). w trained by gradient descent on a small validation set. **Data:** validation sets of each task.
- **Numbers:** 5.8% mean accuracy gain, up to 49.4% per task over baselines. **Code:** no link found. LR and step count: not found in the text I read.

### Activation-Informed Merging, AIM (2502.02421, PARTIAL: §3, §4, §5 opening)

- **Operator:** θ_AIM = θ_pre + (1 − A_pre(1−ω))·Δ_merged. A_pre: diag(|x|)/max, mean activation per input channel on a calibration set. Gradient form uses G_pre = |∂L/∂θ|, Eq. 5.
- **Data:** 256 task-agnostic sequences, about 524K tokens; 8 to 32 reported enough by the compression work it cites. **Hyperparameter:** ω = 0.4 in Table 1.
- **Numbers:** mean change 13%; up to 40% on benchmark score. **Code:** `ahnobari/ActivationInformedMerging`, no license listed.

### ARM (2601.07309, EMNLP 2026, PARTIAL: abstract, §1, §3 opening)

- **Operator:** pool of merged backbones; select by Activation-Overlap Score; transplant role-salient neurons from an expert, protecting neurons important to other benchmarks. **Data:** small calibration set.
- **Numbers:** transplant sets about 2-3% (search summary). **Code:** no link found. Qwen3 and Qwen2.5 expert pools.

### Access Sets Matter, MergePipe (2605.29489, PARTIAL: §1-4)

- I/O budget layer, not a skill method. Access mask A, deterministic plans, replayable manifests. Up to 11× speedups; AVG, TIES, DARE supported; merges CPU-only. **Code:** `wyy-code/mergepipe`, no license listed.
- Useful only as a precedent for a replayable manifest of each candidate.

### Multi-task Code LLMs (2601.21115, PARTIAL: abstract, RQs, §3 method list, one weight analysis)

- Data mixing vs merging on Qwen Coder and DeepSeek Coder at 2B and 7B. Linear, DARE, TIES, DELLA. Merging is best at larger scale, 96% of specialist generation score, with summarization held (abstract).
- Data mixture produces the largest L2 shifts, 0.7-1.3; merges 0.3-0.8. **Code:** `zmzfpc/Model_Merging_Data_Mixture`, license not checked.

### Survey (2603.09938, PARTIAL: grep-targeted passages in evaluation and open problems)

- Retention ratio R_i = P_i^merged/P_i^ft, geometric mean across tasks. "Standardized evaluation protocols remain absent". Selection best practices absent. Confidence intervals advocated.

### Also found

- **Su and Geiping, 2502.04030 (PARTIAL):** multi-fidelity search over layer-wise and depth-wise spaces. 500 trials with 17% at full budget. GSM8K +4.24%, multi-objective +6.86%. `Guinan-Su/auto-merge-llm`, no license listed.
- **AP-BMM, formerly BAMBO and SIP-BMM, 2512.09972 (ABSTRACT):** layer-wise Bayesian multi-objective merge with a prior from parameter and activation discrepancy. Pareto set output.
- **SimMerge, 2601.09473 (ABSTRACT):** predicts merge outcome from similarity on unlabeled probes. A learned predictor, no LLM.
- **MM-MO, 2407.00487 (ABSTRACT):** multi-objective Bayesian optimization over merge configurations.
- **LiNeS, 2410.17146, ICLR 2025 (PARTIAL: §3, Eq. 1):** λ(ℓ) = α + β(ℓ−1)/(L−1); θ = θ0 + τ_LiNeS. α = β = 0 is pre-trained; α = 1, β = 0 is fine-tuned. One parameter often enough. Data only to pick values. `wang-kee/LiNeS`, MIT.

---

## 5. Forgetting in long training

### Dang et al., weight ensembling (2504.10478, COLM 2025, PARTIAL: §1-4 opening)

- **Operator:** w = δ·w0 + (1−δ)·wt, δ = 1/2, w0 an early SFT checkpoint.
- **Shown on:** Gemma-2-2B, Qwen-2.5-0.5B, 1710 SFT steps; Qwen2.5-7B on OpenThoughts114K. **Metric:** Pass@1, Pass@K, Best@K.
- **Finding (Fig. 2):** an interior δ range gives both higher Pass@1 than the last checkpoint and higher Pass@K than the early one. Two properties separated by a single scalar. The endpoints are from one short run.
- **Requires** an early checkpoint. **Bolmo publishes none within Stage 2** (533 files on `Bolmo-7B`, none with `step` or `stage` in the name).

### Temporal Sampling (2505.20196, PARTIAL: §1-2.2)

- Inference-time decoding across checkpoints, not a merge. P_Lost 6.1 to 16.0, mean 9.5 (Table 1). 6.4% to 56.1% of final errors were solved at some earlier checkpoint. Pass@k gains 4 to 19 points.
- **Evaluation fact:** per-item correctness oscillates between neighbouring checkpoints (Fig. 3). Single flips are weak evidence. **Code:** `uw-nsl/Temporal_Forgetting`, MIT.

### Recoverable but Not Stationary (2606.10929, PARTIAL: all but the activation-steering results of §5.3)

Setup: multitask train, then single-task continuation to forget, then recovery of 100 steps (synthetic) or 50 steps (LoRA) on the mixture. Recovery displacement Δ_GD = θ_rec − θ_forg.

| evidence | number | location |
|---|---|---|
| Recovery EM, full descent vs local plane vs pre-forgetting plane | 0.30, 0.10, 0.07 | Table 1 |
| Local plane overlap with itself, step 0 to 100 | 1.0 → 0.12-0.17 | Table 1 |
| Mass of Δ_GD in 10-step prefix, 20-step prefix, local plane, pre-forgetting plane | 77%, 90%, 15%, under 2% | Fig. 2, LoRA |
| Best-of-N, prefix r = 10 vs full r = 16 vs local plane | 0.165, 0.134, 0.023 | Table 4 |
| Worst other-task drop even with subspace overlap below 0.10 | 0.56-0.95 | Table 1 |

Claim on static subspaces: "static bases miss the recovery direction". Lemma 1: under constant Hessian the displacement lies in a Krylov span, so no fixed direction holds it.

What this does and does not say for BYTEGRAFT [inference]:
- The static planes tested are **top-r task-gradient subspaces**, not the delta. The paper never tests the reverse of the forgetting run (θ_mt − θ_forg) as a basis; "revert" and "interpolat" do not occur in its text.
- A selection inside Δ is a static object. If it works, it works by a mechanism the paper did not measure.
- The paper's limit 4: a trajectory basis needs the recovery run. That favours replay over pure selection.
- Evidence scale: 5·10⁵-parameter synthetic and LoRA adapters. At LLM scale gradient rank equals the sampling control on Qwen-7B (limit 2, Fig. 5).
- Its §5.2 aside: simultaneous schedules hold worst-task EM far above sequential ones (Table 5). Stage 2 is not task-sequential, it is a mix. So the forgetting mechanism may be weaker here.
- Theorem 1 is usable: best-of-N Gaussian gain grows as σ‖a‖sqrt(2 log N), independent of dimension, and an orthogonal direction does not move in expectation. It holds only in the linear regime, around σ = 1e-4 on Qwen2.5-0.5B.

### Data Mixing Agent (2507.15640, ABSTRACT)

RL agent re-weights domains during continual pretraining. Training-time. Not post-hoc.

### Branch-and-Merge (2407.08699, PARTIAL: §1-4 opening)

Alg. 1: train K models on data slices, merge (LINEAR, SLERP, MODEL STOCK) with coefficient c, repeat. Training-time. "Lower magnitude but higher quality" updates. Shows merge can sit inside a run, not after it. Bulgarian, German adaptation.

### Capital One SLERP paper: SPEAR-MM (2511.08500, FULLTEXT)

- **Operator:** SWCI(p) = ‖w_prop − w_0‖_F/(‖w_0‖_F + ε)·SNR(p). SVDR(p) = Σ_top-k[σ_i(w_0) − σ_i(w_prop)]/Σ_top-k σ_i(w_0). Score αSWCI + βSVDR, normalized. Group by MLP and Q, K, V, O projections. Rank within group. Restore top fraction by SLERP(W_prop, W_0, t_l). Policies, MLP/attention restored: Conservative 40/40, Balanced 50/60, Aggressive 60/95. Or Bayesian search over ratios (Alg. 1 line 9).
- **Inputs:** two checkpoints, plus evaluation on held-out domain and external benchmarks for config selection. **Cost:** 1.5 GPU-h per configuration, mainly evaluation (§III-D).
- **Shown on:** LLaMA-3.1-8B, **CPT on 500B tokens** plus optional SFT on 250K pairs.
- **Table I, retention % of baseline:** Full CPT mean 69.7, GSM8K 69.5, IFEval 53.1, MATH-HARD 33.8. CPT+LoRA 85.6. Random 50% of layers held fixed 80.6. Top-8 layers held fixed 86.1. SPEAR-MM 86.8, 88.7, 91.2; Aggressive GSM8K 97.5, MATH-HARD 67.0.
- **Table II, CloseQA gain:** Full CPT +64.9, Full SFT +57.8; SPEAR-MM +54.6, +53.3, +51.9. **Table III:** Random 80.6, SVDR 85.4, SWCI 86.9, SNR 87.2, combined 88.7.
- **Defects:** α, β, k, t_l and the SNR formula are not given. The abstract's "94% of domain gains" fits only 54.6/57.8, and +57.8 is the SFT row, not CPT. §III-B writes "84% of full CPT's CloseQA gains (+54.6 vs +57.8)"; 84% fits +64.9, not the +57.8 it quotes. Against CPT the kept share is 80% to 84% [computed]. No intervals. No code.

### Scaling Linear Mode Connectivity (2606.23607, PARTIAL: abstract, §1)

Dual learned symmetry transforms for independently trained models. Near-zero barrier at 160M parameters; "small" barriers at billion scale. Bolmo's pair shares one trajectory, so symmetry alignment is not needed [inference]. `VILA-Lab/Dual-Learned-Matching`, license not checked.

### Added: direct evidence on continued pretraining

- **Thomson (2608.27147, PARTIAL: §2.2, §3.3.2, Fig. 13 text).** CPT on post-trained Qwen-family models, sequences 8192, global batch 512. Sweep LR {2e-6, 5e-6, 1e-5, 2e-5} × tokens {20, 40, 100, 200}B; merge ratios 1:9 to 10:0 with the pre-CPT checkpoint.
  "An appropriate merge coefficient can recover most of the general capability lost." LoRA, lower LR and shorter runs each traded domain gain for retention "to a similar extent" and none beat a model without CPT after post-training. High-strength CPT plus a conservative merge sat on the Pareto front.
  Measured after a fixed post-training budget, in standardized units, so the raw merge effect is not reported. Global linear only. Bolmo's LR × tokens is 7.2e5 [computed], inside Thomson's range 4e4 to 4e6.
- **Merging CPT Models (2511.02451, FULLTEXT body).** Llama-3-8B with public CPT models. γ ∈ {0.1 … 0.9}. Base 24.88, Finance 35.89, Math 23.85. B+F TA λ 0.7: 36.50, Oracle Retention 1.00. B+M TA λ 0.6: 27.43, Macro-OG +1.80, Oracle Retention 1.07. F+M 38.92. Three-way merges fall. TA strongest but sensitive to λ; TIES more stable; DARE-TIES rarely helps. Macro-Gain correlates with L2 and cosine (p < 0.05); Macro-OG does not (p > 0.60); Macro-OG drops sharply at L2 > 120 or cosine < 0.978. Three runs, max variance 0.048. Finance suite only.
- **Mapping Post-Training Forgetting (2510.17776, PARTIAL: abstract, metric section, §merging, App. D, E.6-E.10).** LERP, SLERP at 0.2, 0.8. Qwen2.5-Coder-7B and OpenThinker3-7B degrade with even small mixes with base; OpenThinker3 output degenerates into repetition (Figures 8, 12). OpenThinker-7B gains a little. Authors' hypothesis: larger weight drift than the merging literature assumes.
- **Arcee (2406.14971, PARTIAL: §1, §2.4).** Llama-3-70B-Instruct CPT on SEC data, merges by Linear, SLERP, TIES, DARE. TIES recovers general ability "up to certain levels". Numbers not read.

---

## 6. Has anyone done this target?

Target: post-hoc selection of a delta that keeps a new skill and restores a forgotten one, on a long continued-training pair, or across an interface change.

| property | SPEAR-MM | Thomson | Merging CPT | DG-Hard | Bolmo §5.2 | BYTEGRAFT |
|---|---|---|---|---|---|---|
| Long run | 500B | 20-200B | public CPT | no, 3 epochs | n/a | 39.3B |
| Post-hoc | yes | yes | yes | yes | yes | yes |
| Selection below whole model | parameter group | no | sparsity | singular values | no | any |
| Keeps new, restores old, both measured | yes | yes, after post-training | partly | yes | adds only | required |
| Interface change | no | no | no | no | **yes** | yes |
| Intervals | no | no | 3 runs | ± in tables, 1 seed | no | required |

**Answer.** The non-interface half is done at parameter-group level by SPEAR-MM, with weak reporting. The interface half is not done.

- **Closest:** SPEAR-MM. Distance: same goal, same long-run class. It stops at parameter-group selection with SLERP, on one model, with undisclosed scoring constants and no intervals.
- **Closest on interface:** Bolmo §5.2 applies Task Arithmetic from post-trained Olmo 3 onto the byte model: IFEval 31.1 → 67.4 against 66.9 for post-trained Olmo 3, by adding, with no selection. A search for delta transfer across tokenizers found nothing else (query 18). Bolmo §5.2 and App. D warn that this needs embedding resettability, which holds for a fraction of models (Fig. 8).
- **Different direction:** BYTEGRAFT splits a delta that was produced across the interface change. No paper splits such a delta. And its base is not a clean donor, see below.

---

## 7. Has any LLM or agent chosen a merge recipe or a delta selection?

**Yes, at recipe or evidence level. Not by reading or writing weights in a merge.**

| work | what the LLM decides | LLM | scale | result | weight access |
|---|---|---|---|---|---|
| LaMDAgent 2505.21963 (PARTIAL §1-4.1) | Next action: type, then objects. TIES merge of two named models, or SFT. Merge weights fixed (0.5, 0.5), density 0.5 | gpt-4o-2024-08-06 | Gemma2 2B, 100 iterations, 100 validation examples | Test Avg 0.527 vs random policy 0.508; val 0.603 vs 0.556 (Table 2). LLM with TIES only: 0.398 | none |
| Self-Developing 2410.15639, NAACL 2025 (PARTIAL §1-3, Tables 1, 2) | Writes Python merge functions over task vectors. 100-300 executable per iteration. DPO on scores | the seed model itself, openchat-3.5-1210 | 7B models | GSM8K 76.1 vs TA 71.9, TIES 71.8, seed 70.1. MATH 8.5, tied with TA | code touches tensors; LLM does not see them |
| AgentPatch 2608.06699 (PARTIAL: §3, Tables 2, 3, App. A, B) | Diagnoser, Guardian, Compiler compare paired trajectories and output token spans. A script turns spans into neuron scores and a mask | gpt-5.5, temperature 0, strict JSON | Qwen2.5-VL-7B | Overall 54.5 → 56.2 scripted residual → 56.6 with LLM spans (Table 2) | none |

Related, not the same:
- Automated search papers (SimMerge, Su and Geiping, AP-BMM, Sakana) use predictors or optimizers, not LLMs.
- RL for Neural Model Editing 2606.13461 (ABSTRACT) trains an RL agent to scale or shift weights.
- Weight-Space Programming (2026) has an LLM edit one model's weights; `LIT_surgery.md` §8.5 covers it. Secondary coverage only here.
- Queries 2, 3, 12, 14, 15 found nothing that lets an LLM read weights and select a delta for a two-skill target.

**Correction needed.** `FRAME.md` §2 item 1 says no LLM-driven edit or merge across two models was found. These three are LLM-driven merges of homologous models. The novelty claim narrows to: an LLM with weight access selecting inside a delta for a two-skill target.

LaMDAgent's random baseline is a precedent for FRAME's A9. Its gap is small, 1.9 points on test with 100 validation examples, and the paper gives no interval.

---

## 8. The baseline set

### Scope, when the two models differ outside the body

- `T_all`: `model.*` keys present in both checkpoints. **Drop** `model.teacher.*` (Stage 1 only) and all `optim.*`. 439 at 7.6B, 263 at 1.5B.
- `T_pin`: `model.local_encoder.boundary_predictor_module.*`, 2 tensors. **Held at final in every arm.** Reason: Table 3, boundary accuracy 96.0 to 99.2 moves core average 42.5 to 55.6. Report boundary accuracy per candidate as a guard. Letting them move is one separate ablation [inference].
- `T_body`: `model.blocks.*`. `T_local`: `T_all` minus `T_body` minus `T_pin`, including `expanded_embeddings`, byte `embedding`, decoder and `lm_head`.
- **Primary scope:** `T_all` minus `T_pin`, moved together. **Registered second scope:** `T_body` only, with `T_local` at final. The two can give opposite answers, because Stage 1's local models were fit to the body held fixed and final's were fit to the final body [inference].
- 1D tensors: DG-Hard, FAPM and TIES leave them at final (paper rule for DG-Hard). LERP and SLERP move them.
- fp32 for all arithmetic. Bolmo tensors are F32.
- Identity pair per arm: S with S gives S; F with F gives F, by weight hash. Do not use the DG-Hard repo's silent paths: assert no key is dropped and no shape differs.

### Notation and selection rule

S = Stage 1. F = final. Δ_t = F_t − S_t. All data arms read only dev partitions. Three partitions, disjoint, fresh CUTE words in each: `cal` (activations, gradients, training), `sel` (candidate choice), `sealed` (FRAME §6, read once).
Three-way split follows Recoverable Fig. 9. AgentPatch App. A.2 is a precedent for fixed partitions.

Rule for picking one candidate on `sel`, in absolute points: minimize max(CUTE_F − CUTE_c, Math_S − Math_c), subject to the guard battery; ties go to the smaller ‖c − F‖. Report the Pareto set as well.
Consequence to decide at spec time: with gaps of 21.7 and 6.4 points, a points rule weights CUTE more than a fraction rule would. If Math_S is below Math_F this rule has no meaning; see "Facts" item 1.

### Cost basis

- E = one dev pass: 0.04 GPU-h at 1.5B, 0.2 GPU-h at 7.6B (`BRAINSTORM_attack.md` lines 227, 243: 10 MB pass). Generation on Math may cost more. FRAME §9 leaves pass size open, so every cost scales with E.
- SVD of all 2D tensors: at most about 1 minute at 1.5B and 10 minutes at 7.6B on an A100, from DG-Hard's ≤ 3 minutes and my estimate of 9.5e12 min²·max for Llama-3.2-3B. Budget 0.05 and 0.4 GPU-h with load and write [computed].
- Candidates are written to GPU memory, 10 s to 30 s each. Ignored.

### Ranked arms

Rank is expected strength on this target at equal compute, my judgment from the evidence named. All data arms are marked.

| # | arm | data | reads | candidates | GPU-h 1.5B | GPU-h 7.6B | main evidence |
|---|---|---|---|---|---|---|---|
| ref | Static: S, F, Olmo 3 main, X1, X2, run-time mix | no | none | 5 | 0.2 | 1.0 | FRAME §5 |
| 1 | R1 replay fine-tune from F | yes | `cal` train, `sel` | LR grid 3 | budget B | budget B | Thomson §3.3.2, LaMDAgent Table 1, Bolmo App. C |
| 2 | B1 gradient-fit group weights | yes | `cal`, `sel` | 3 seeds | 0.5 | 2.4 | SuperMerge Eq. 4 |
| 3 | B2 two-gradient LP on singular blocks | yes | `cal`, `sel` | 5 | 0.4 | 2.0 | unpublished; AIM Eq. 5 and TSV are the parts |
| 4 | B3 CMA-ES group α | yes | `sel` | 200 per seed | 8 | 40 | Sakana, Su and Geiping |
| 5 | B4 activation-scored masks | yes | `cal`, `sel` | 9 + 5 | 0.6 | 3.0 | AgentPatch stage 3, AIM |
| 6 | B5 SPEAR-MM restoration | yes, for config | `sel` | 12 | 0.5 | 2.8 | SPEAR-MM Tables I, II |
| 7 | B6 LiNeS a, b grid | yes, for config | `sel` | 25 | 1.0 | 5.0 | LiNeS Eq. 1 |
| 8 | B7 global LERP, SLERP | yes, for α | `sel` | 27 | 1.1 | 5.4 | Thomson, DG-Hard, Merging CPT |
| 9 | B8 DG-Hard canonical and grid | canonical no; grid yes | `sel` | 7 | 0.3 | 1.8 | DG-Hard Tables 1, 18-21 |
| 10 | B9 FAPM, TIES trim, DARE, GRRR parts | no | none | 7 | 0.3 | 1.8 | DG-Hard Tables 1, 20, 21; GRRR |
| comparison | Shuffled values in best mask; negated edit | no | none | 2 | 0.1 | 0.4 | FRAME §5 |

B7 is the reference every other arm must beat, and FRAME Read D already plans it. Why R1 and B1 rank above it: both can move skills in chosen directions, and B7 can only trade along one line.
Why B8 ranks low: long-run noise model (§1), CUTE energy. Why B9 ranks last: published tables.

### Exact recipes

**Static.** Score S, F, Olmo 3 main. X1 = S body with F local. X2 = F body with S local. Both keep `T_pin` at F. Logistic mix per FRAME A4.

**R1 replay.** Start at F. Optimizer as Stage 2 except LR. Peak LR grid {1, 0.3, 0.1} × Stage 2 peak, body and local kept at Stage 2's ratio. Warmup 10%, linear to 0, batch 64, grad norm 0.5, weight decay 0.1. Mix 50% Math worked solutions, 50% CUTE-style generated tasks with fresh words, both disjoint from `sealed`. Budget equals one LLM run's GPU-h. Pick LR on `sel`.
Rate on H100: 22.7M tokens per GPU-h at 7.6B, 99.7M at 1.5B [computed, Table 8]. The default `g6e.2xlarge` is slower. The whole estimated CUTE-style share of Stage 2, 17M tokens, is about 0.76 GPU-h at 7.6B and 0.17 at 1.5B [computed]. Second start R1b: from S.
Label it as training, not merging. It answers whether editing beats a short run at equal compute.

**B1.** One scalar w_g per group. θ_t = S_t + tanh(w_g)·Δ_t. Init w_g = atanh(0.5). Groups as in B3. Train w only. L = ½ CE on Math solutions + ½ CE on CUTE answers, from `cal`. Adam LR 0.01, batch 32, 200 steps [my defaults; SuperMerge's values not found]. Three seeds of batch order. Evaluate at steps 50, 100, 200 on `sel`. Cost about 4 E per seed.

**B2.** For each 2D tensor in scope, SVD Δ_t. Split indices into four blocks by rank: 1-8, 9-64, 65-512, 513 and up. Block b gives δ_b. At θ_mid = S + 0.5Δ, compute gradients of CE on `cal` for each skill. Effects e_C(b) = −g_C·δ_b, e_M(b) = −g_M·δ_b. Solve for m_b ∈ [0,1]: maximize Σm_b e_C subject to Σ m_b e_M ≥ q, for five values of q spanning the range. This is a fractional knapsack, sorted by ratio. Build θ = S + Σ m_b δ_b. Pick on `sel`. Also yields the separability read in §9.

**B3.** Groups: per block attention tensors, per block FFN tensors, then `T_local` encoder, decoder, `lm_head`. n = 67 at 7.6B, 35 at 1.5B (32 and 16 blocks). α_g ∈ [0,1], θ_t = S_t + α_gΔ_t. Optuna `CmaEsSampler`, start 0.5, σ 1/6, population 4 + ⌊3 ln n⌋ = 16 and 14. 200 trials. Fitness: the selection rule on half of `sel`. Confirm the top 3 on the other half. This fixes Sakana's selection on fitness data. One seed at 7.6B, three at 1.5B.

**B4a, AgentPatch stage 3 with no LLM.** Repair set: items in `cal` with S correct and F wrong on Math; if under 64, use all Math items. Protect set: CUTE items F solves. Teacher-force. For body FFN neuron j at layer ℓ: score = mean |z_j|·‖w2[:, j]‖. R = top q_r neurons on repair items, at S. P = top q_g on protect items, at F. M = R \ P. For j in M: all rows of `w1`, `w3` and the column of `w2` for j move to (1−a)F + aS. Grid a ∈ {0.1, 0.3, 0.5}, q_r ∈ {0.005, 0.02, 0.05}, q_g = 0.01. 9 candidates.
Whole-neuron write unit matches FRAME's working unit. AgentPatch uses a = 0.02, q_r 0.0025-0.0075, q_g 0.01 on a donor merge.

**B4b, AIM.** At S on 256 `cal` Math sequences, x = mean activation per input channel. A = diag(|x|)/max|x|. δ_t = (I − A(1−ω))Δ_t acting on the input side. ω ∈ {0, 0.2, 0.4, 0.6, 0.8}.

**B5.** SWCI and SVDR per tensor as in §5. Constants the paper omits, fixed here [my choice]: SNR = s_1/median(s) of Δ_t; k = 64; α = β = 0.5 after min-max within group. Groups: `w1`,`w2`,`w3` as MLP; `w_q`,`w_k`,`w_v`,`w_out` as attention, each separately. Restore the top-ranked share: 40/40, 50/60, 60/95. t ∈ {0.25, 0.5, 0.75, 1} toward S, by SLERP per tensor. 12 candidates. Pick on `sel`. Refer to Table III's random-selection row as the paper's own comparison.

**B6.** λ(ℓ) = a + b(ℓ−1)/(L−1) over body blocks, `T_local` at λ = 1. Grid a and a + b each over {0, 0.25, 0.5, 0.75, 1}. 25 candidates. Includes depth-decreasing schedules, which LiNeS does not use.

**B7.** α ∈ {0.1 … 0.9}. LERP on primary scope, SLERP on primary scope, LERP on `T_body`. 27 candidates. Thomson's 1:9 to 10:0 is the precedent. The α curve for each skill goes in the artifact.

**B8.** Use the Python API, on safetensors dirs: `DgHardRepair(sigma_estimator="dg", scale=1.0, min_numel=1024, layer_mask=None)`. Assert `last_stats` covers every 2D tensor. Report r, kept rank, MP-fit per tensor.
Candidates: canonical; masks `blocks\.\d+\.feed_forward\.` and `blocks\.\d+\.feed_forward\.w[13]`; scale ∈ {0.5, 0.75, 1.5, 2}. Pin `T_pin` by restoring it after the call. Canonical needs no data. The grid is picked on `sel` and reported as a tuned arm.

**B9.** FAPM s = 0.9 on 2D tensors, fp32, ε = 1e-12 in the denominator (added). TIES single delta k = 0.2, λ = 1. DARE p = 0.5 rescaled, fixed seed. Linear DARE with no rescale at p = 0.5. GRRR parts: in S's SVD frame, Δ = diagonal + off-diagonal + null-space part; S + (Δ minus diagonal), S + null-space part only, S + off-diagonal only.

**PAVE** is left out of the rank. Evidence is fine-tunes only, C⁻¹ needs care, and B4 covers activation-weighted selection. Add it if B4 leads.

---

## 9. What is the best achievable scripted result?

### Evidence that a two-skill trade can be separated

- Interior of a single line beats both ends on two properties: Dang Fig. 2; WiSE-FT Fig. 1.
- Long CPT, group selection: SPEAR-MM GSM8K 97.5% with 80% of domain gain.
- Long CPT, global line: Thomson recovers "most" general capability.
- Short runs: DG-Hard Table 1, 80.9 healed with 73.1 preserved and 97.3 on-task.
- Above best constituent: Merging CPT B+M Macro-OG +1.80.

### Evidence that it may not

- Mapping: small mixes with base degrade two of three pairs; one fails by repetition.
- Recoverable: low overlap does not prevent forgetting; static planes miss recovery.
- In-the-wild: subspace and interference methods mostly give no gain. Only Task Arithmetic is reliable, with limited gains.
- AgentPatch Fig. 4: β 0.15 gives 56.2, β 0.30 returns to backbone. Repair strength is not monotonic.
- Merging CPT: above a distance, Macro-OG drops sharply.
- Thomson: LoRA, low LR and short runs trade the two axes "to a similar extent".

### Theory

- Goldfarb et al. 2401.12617 (ABSTRACT), Lin et al. 2302.05836 and Evron et al. 2022 (search summary only): in overparameterized linear models, intermediate task similarity gives the most forgetting.
- These are linear, two-task results. They say nothing direct on separability after training. No theorem found states when a delta can be split post hoc.
- Recoverable Theorem 1 and Proposition 1: in the linear regime, selecting on a target direction leaves orthogonal directions unmoved in expectation, and search signal scales as ‖P_U a‖/sqrt(r).

### A checkable condition [inference]

Write Δ = Σδ_b for any basis. To first order, skill change under mask m is Σm_b e_C(b) and Σm_b e_M(b). If (e_C(b), e_M(b)) are collinear across b, every mask lies on one line and no selection in that basis beats global α. Separation requires spread off the line.
The upper boundary of the point cloud is the fractional-knapsack frontier, which is B2. So two gradients and a scatter give a ceiling estimate for any selection in that basis, an LLM's included. The estimate is first-order. Δ is far outside the linear regime Recoverable measured, so the frontier must be checked by scoring.

### Prior for the best scripted result, 7.6B. Transfer, not evidence

Applying DG-Hard's bucket rates (loss 3-10 pp healed 74.6; gain 20-40 pp preserved 80.4) gives Math 53.7, CUTE 74.3. WiSE-FT's rates give Math 53.1, CUTE 68.9 [computed].
Those rates are from 3-epoch fine-tunes and use Olmo 3 as the base value. They assume S carries Olmo 3's scores, which is unverified. Pre-register as a prediction, not a threshold. Refuted if best scripted Math on `sealed` is below 51 or CUTE below 66.

---

## 10. Evaluation lessons

**Against rewarding reversion to the base.**
- DG-Hard: partition by the fine-tuned model, score healing and preservation on separate sets, harmonic means so a one-sided method scores near 0. FAPM and V-SoftMask are its own demonstrations (Table 1).
- SPEAR-MM and Thomson: report both axes as a frontier.
- Merging CPT: Outperform Gap against the best constituent and Oracle Retention against the per-task best. A value above 1.0 needs a score above every constituent.
- Fixed donor return is already a FRAME arm.

**Which metric fits a two-skill target.** With two skills, partition logic is empty: one lost set of one, one gained set of one. So:
- **Primary:** absolute scores per skill, with Oracle Retention's reference (best parent per skill) stated. This obeys repo rule 9.
- **Item-level:** 1→0 and 0→1 counts from Mapping, paired against both parents. Chance adjustment for multiple choice: F_true = max(F − F_chance, 0), F_chance = (1−ā_pre)/(k−1)·(1−ā_post). CUTE and Math are not multiple choice, so k does not apply to them; use it on the guard battery.
- **Guard:** U-retention, the share of guard tasks within a pre-registered margin of the parent. Keep it as a guard, not in a mean.
- **Do not use as primary:** % healed and % preserved. Both are fractions of a margin, and Math's margin may be small or negative. Report them once as a secondary for comparison with DG-Hard.

**Thresholds in use.** DG-Hard ±3 pp, about 3× a ±1 pp drift. Thomson standardized units. Merging CPT none. Mapping ± over runs. None fixes its thresholds on control data.

**Noise between runs.**
- DG-Hard: greedy vLLM is not bit-deterministic, about ±1 pp per benchmark (App. H.2). Single seed. Small `sel` subsets carry about ±1.9 points at 200 items (`BRAINSTORM_design.md`).
- Math gap is 6.4, GSM8K 5.1, MATH 7.7. A 3 pp line would be half the signal.
- Merging CPT: three seeds, variance at most 0.048. LaMDAgent: temperature 0 to remove sampling noise. Dang: 100 traces per item.
- Temporal Sampling: items oscillate between neighbouring checkpoints. Neighbouring-checkpoint flip rate is the natural noise floor, and no intermediate Bolmo checkpoint exists. A replay run gives a substitute (R1 checkpoints).
- **Rule to carry:** paired item bootstrap on fixed items, same batch order, run each scored model twice to measure drift, and report drift beside the interval.

**Selection bias.** Sakana picks by the fitness data. SPEAR-MM evaluates configs on held-out sets and reports the same sets, as far as the text shows. LaMDAgent picks on 100 validation examples. The held-out, scored-once rule in FRAME §6 is stronger than all of these.

**Samples.** Mapping's failure was found by reading outputs (repetition). Save one right and one wrong per arm, as repo rule 6 says. Merged byte models can fail at boundaries [inference], so save prefix, boundaries and output.

---

## Facts that change the design

1. **The delta's base is not the donor of Math.** Target Math 55.3 belongs to Olmo 3 on tokens. The delta starts at S. S's Math is unpublished (arXiv v2, Nature tables, model cards). On all nine 1B tasks with a published S score, F > S, by 0.7 to 5.6 on eight of them and 31.2 on CUTE [computed].
   Bolmo App. A attributes S's remaining gap mostly to boundary errors. If S's Math is at or below F's, then no point on S→F restores Math, and "split Stage 2" has nothing to give back. The Math skill would then be in the S body, reachable only with F's or a corrected interface.
   **Measure S, X1, X2 on Math before any other read.** Cost 3 E, under 1 GPU-h at 7.6B. Refuting observation for the whole target framing: Math(S) − Math(F) within the drift floor. Failing input: score F twice under different labels.
2. **The 1B suite has no Math.** Table 2 has no GSM8K or MATH. FRAME's 1B rehearsal cannot use a published Math value. OLMo 2 1B's Math must be scored first, and the 1B pair may have no Math gap. Its published losses are DROP 52.7 → 43.1, SQuAD 87.4 → 83.4, Jeopardy 76.4 → 69.6, NaturalQs 46.8 → 40.9.
3. **A short replay run is a direct competitor.** All CUTE-style tokens in Stage 2 fit in under 1 GPU-h at 7.6B and under 0.2 at 1.5B. Replay must be a reference arm. LaMDAgent Table 1 favours training over merging: Fully Fine-Tuned 0.439 against TIES grid 0.363. Multi-task Code finds the reverse at larger scale. So the sign is open, and FRAME's "best no-LLM baseline" is not automatically a merge.
4. **Δ holds a weight-decay term.** About −12.8% of S on the 7.6B body, −24% on most local tensors, −17.7% on the 1.5B body [computed, assumes standard AdamW]. Any selection, LLM included, handles this first. Removing it is a cheap arm. GRRR says the diagonal usually does not carry gains.
5. **Long-run global interpolation has real support.** Thomson and SPEAR-MM's random 50% row (80.6 vs 69.7) make Read D's "no room" outcome likely enough to plan for. In both, simple arms close much of the gap.
6. **`T_pin` is needed.** Boundary accuracy dominates. An edit that moves it can score as a skill loss.
7. **FRAME §2 item 1 must narrow.** See §7.
8. **Adam state is in the checkpoints.** `exp_avg_sq` at the end of Stage 2 is free, per parameter, with an effective window of about 20 steps at β2 0.95 [computed], at LR near 0. It is a noisy gradient second moment on the mix, usable without data.
9. **DG-Hard repo needs a wrapper.** Silent drops and silent base values, no CLI mask, no baseline code. Paper and repo differ on ndim > 2. Bolmo's relevant tensors are 2D, so the difference does not apply here.
10. **Merges can fail by output degeneration.** Mapping. Add a repetition check to the guard.

---

## Not established

| item | what I tried |
|---|---|
| Math, GSM8K, MATH of Bolmo 7B Stage 1 | Bolmo v2 tables, Nature Extended Data tables text, both model cards. Not published |
| Whether released Stage 1 equals Table 3's row | FRAME §10 open. Not checkable from text |
| CUTE-style tokens actually seen in Stage 2 | Only mix share is published. 17M assumes uniform sampling |
| Exact AdamW update in `olmo_core` | Config class named; `optim/adamw.py` absent from the local clone. Decay figures assume standard decoupled form |
| Spectrum of Bolmo's Δ, cos(Δ, −S) | Needs weights. Instance job |
| Any test of DG-Hard on a long run | Queries 11, 17. None. No citing work found |
| Whole-run delta spectrum on any LLM | Query 17. Only step windows and pretrained-frame analyses |
| FAPM, WiSE-FT, TIES, DARE code as run in DG-Hard | Repo has none. App. H.1 only |
| SPEAR-MM's α, β, k, t_l, SNR formula; code | Not in the paper. No link |
| SuperMerge LR and steps | Not in the passages read |
| Thomson's merge effect in raw scores, and chosen ratio | Fig. 13 axes standardized; text gives no number |
| Source page for TSV at chatpaper 87084 | HTTP 500. Identified by search index only |
| Why DG-Hard's DARE r is 1.155, not 1.414 | Equals the p = 0.25 value. Repo has no DARE code to check |
| Whether any later paper cites DG-Hard | Query 11 found none |
| E for Bolmo on Math generation | Only scoring-pass anchors. Pilot needed |
| Primary text of Weight-Space Programming | Secondary pages only here; see `LIT_surgery.md` |
| Licenses of `VITA-Group/LoX`, `zmzfpc/Model_Merging_Data_Mixture`, `VILA-Lab/Dual-Learned-Matching` | Not checked |

---

## Queries

Web search, all recorded. 18 standard, 4 extended.

| # | mode | query |
|---|---|---|
| 1 | standard | Mitigating Catastrophic Forgetting in Large Language Models with Forgetting-aware Pruning FAPM |
| 2 | standard | LLM agent automatically selects model merging recipe language model weights |
| 3 | standard | agentic model merging LLM-driven hyperparameter search merge recipe large language model as optimizer |
| 4 | standard | Bayesian optimization model merging language models weight interpolation layer-wise coefficients skill retention |
| 5 | standard | chatpaper paper 87084 task vector TSV model merging |
| 6 | standard | Task Singular Vectors reducing task interference in model merging TSV-Merge TSV-Compress |
| 7 | standard | continued pretraining forgetting post-hoc weight merge recover lost capability checkpoint large language model restore math after domain pretraining |
| 8 | standard | "continual pre-training" OR "continued training" language model capability loss selective parameter restoration model merging |
| 9 | standard | interference between tasks in weight space language models separability two skills same parameters orthogonal task vectors shared subspace conflict |
| 10 | standard | Fisher information masked parameter restoration after fine-tuning LLM selective reversion layers forgotten task data calibration post-hoc |
| 11 | extended | post-hoc repair forgetting language model weight delta spectral citing "Spectral Unforgetting" DG-Hard 2026 |
| 12 | extended | LLM agent weight surgery autonomous model editing merge two neural networks agent chooses layers to transplant 2026 |
| 13 | standard | Can Large Language Models Invent Algorithms to Improve Themselves Ishibashi model merging algorithm generated by LLM |
| 14 | standard | LLM writes code for task vector merging algorithm self-improvement model merging strategy generated by language model |
| 15 | extended | weight-space programming LLM agent edits another model's weights neuron level post-training agent tool use forward pass budget |
| 16 | standard | layer-wise linear mode connectivity transformer interpolation barrier per-layer alpha language model checkpoints along training trajectory |
| 17 | standard | spectral structure of pretraining weight change long training language model weight delta singular values Marchenko-Pastur not low rank checkpoint difference |
| 18 | standard | merge weights across tokenizer change byte-level model subword model delta transfer interface change task arithmetic different embedding |
| 19 | standard | Domain Adaptation of Llama3-70B-Instruct through Continual Pre-Training and Model Merging comprehensive evaluation TIES merge general capability recovery |
| 20 | standard | task similarity catastrophic forgetting theory intermediate similarity worst teacher-student continual learning interference linear regression overlap subspace |
| 21 | standard | learned layer-wise mask over checkpoint delta selective interpolation trained on two task validation sets Pareto hypervolume language model forgetting AdaMerging |
| 22 | extended | Bolmo byteified Olmo forgetting continued training math loss weight merge follow-up 2026 |

Direct fetches: arXiv API metadata for all IDs, arXiv PDFs, GitHub API for licenses and trees. `chatpaper.com/paper/87084` failed with HTTP 500.

---

## Sources with read level

FULLTEXT means every section of the body was read. PARTIAL names what was read. ABSTRACT includes search summaries where marked.

| source | level | read |
|---|---|---|
| DG-Hard, 2605.20296 | FULLTEXT | body, all appendices |
| `BrickleRex/dghard` | FULLTEXT of repair code | `dg_hard.py`, `io.py`, part of `validate.py`, `cli.py`, README |
| FAPM, 2509.08255 | FULLTEXT | body, appendices; `FAPM.py` |
| SPEAR-MM, 2511.08500 | FULLTEXT | all |
| Merging CPT, 2511.02451 | FULLTEXT | body; appendices in part |
| Recoverable, 2606.10929 | PARTIAL | all but activation-steering results in §5.3 |
| Bolmo, 2512.15586 v2 | PARTIAL | §3.2.2, §4, Tables 1-4, 8, App. C; scratch copy |
| Bolmo, Nature | PARTIAL | grep of text, Extended Data tables |
| Thomson, 2608.27147 | PARTIAL | §2.2, §3.3.1 lessons, §3.3.2 |
| Mapping Forgetting, 2510.17776 | PARTIAL | abstract, metric, merge section, App. D, E.6-E.10 |
| LaMDAgent, 2505.21963 | PARTIAL | §1-4.1, Tables 1, 2 |
| Self-Developing, 2410.15639 | PARTIAL | §1-3, Tables 1, 2, limitations |
| AgentPatch, 2608.06699 | PARTIAL | abstract, §3, Table 2, App. A, B |
| Dang, 2504.10478 | PARTIAL | §1-4 opening |
| Temporal Sampling, 2505.20196 | PARTIAL | §1-2.2 |
| LATA, 2502.20186 | PARTIAL | §1-5.2 |
| TSV, 2412.00081 | PARTIAL | §1-4.1, interference step |
| DeVec, 2512.22511 | PARTIAL | §1-3.2, Tables 1, 2, §4.3 opening |
| PAVE, 2510.14697 | PARTIAL | abstract, §1, §3 opening, Theorem 1 |
| SVC, 2602.05536 | PARTIAL | abstract, §1-3.2 |
| LoX, 2506.15606 | PARTIAL | abstract, §1, §3.2 |
| Sakana, 2403.13187 | PARTIAL | abstract, §2, setup, Table 1 |
| SuperMerge, 2412.10416 | PARTIAL | abstract, §1-3, Eq. 4 |
| AIM, 2502.02421 | PARTIAL | abstract, §3-4, Table 1 text |
| ARM, 2601.07309 | PARTIAL | abstract, §1, §3 opening |
| Access Sets, 2605.29489 | PARTIAL | §1-4 |
| Multi-task Code, 2601.21115 | PARTIAL | abstract, RQs, methods, one analysis |
| Survey, 2603.09938 | PARTIAL | evaluation and open-problem passages |
| Branch-and-Merge, 2407.08699 | PARTIAL | §1-4 opening |
| LMC scaling, 2606.23607 | PARTIAL | abstract, §1 |
| LiNeS, 2410.17146 | PARTIAL | abstract, §3, Eq. 1 |
| Arcee, 2406.14971 | PARTIAL | §1, §2.4 |
| WiSE-FT, 2109.01903 | PARTIAL | operator, Fig. 1 |
| Task Arithmetic, 2212.04089 | PARTIAL | §2, §3 opening |
| TIES, 2306.01708 | PARTIAL | §3, Alg. 1 |
| DARE, 2311.03099 | PARTIAL | abstract, §3 |
| Gavish-Donoho, 1305.5870 | PARTIAL | abstract, §I |
| Spectral Edge, 2603.15678 | PARTIAL | abstract, §2, properties |
| GRRR, 2609.22146 | PARTIAL | abstract, §1, §3 opening, §4.1-4.2 |
| In-the-wild, 2511.21437 | PARTIAL | abstract, §1 claims |
| Su and Geiping, 2502.04030 | PARTIAL | abstract, contributions |
| Data Mixing Agent, 2507.15640 | ABSTRACT | |
| AP-BMM, 2512.09972 | ABSTRACT | |
| SimMerge, 2601.09473 | ABSTRACT | |
| MM-MO, 2407.00487 | ABSTRACT | |
| RL Model Editing, 2606.13461 | ABSTRACT | |
| Goldfarb, 2401.12617 | ABSTRACT | |
| He and Cao, 2509.17866 | ABSTRACT | plus GRRR's citation |
| Evron 2022, Lin 2302.05836, Foundations 2605.01580, OSRM 2505.22934, FGGM 2601.18261 | search summary | no claim here rests on them except the §9 theory line, marked |
| White 2016, 1609.04468 | metadata | |
| CapTrack, 2603.06610 | not read | cited through Thomson |
| Weight-Space Programming | secondary pages | see `LIT_surgery.md` |

Repo notes used: `FRAME.md`, `BRAINSTORM_attack.md`, `BRAINSTORM_design.md`, `RESEARCH_harness.md`, `LIT_bytes.md`, `LIT_surgery.md`, by grep.

---

## Ideas found

Each is a way to connect networks or skills, with the observation that refutes it. All [inference] unless a source is named.

| # | idea | source of the parts | refuted by |
|---|---|---|---|
| R1 | **Anti-alignment with Olmo's mid-training delta.** τ_mid = main − T_15, a run with 19% math data. Per layer, project τ_mid out of Δ, or add back the part of Δ opposite τ_mid | LATA reference vector; LoX Proj_k | cos(Δ, −τ_mid) per layer inside the shuffled-layer comparison; or Math unmoved at the best coefficient |
| R2 | **LoX on Math.** F + αProj_k(τ_mid), k ∈ {10, 100, 500}. Adds the earlier skill's subspace instead of cutting the later one | LoX | Math at best α not above Math at matched-norm random rank-k projection |
| R3 | **Remove decay first.** Fit c per tensor in Δ = −cS + rest. Score S + rest and F + cS | §1 | No score change beyond drift, in either direction, on any skill |
| R4 | **Adam-moment mask.** Weight Δ by exp_avg_sq at F. Data-free proxy for what the final mix used | Bolmo checkpoints; AIM Eq. 5 | Rank correlation with `cal` Math gradient magnitude no higher than for shuffled moments |
| R5 | **Separability scatter as a check.** (e_C, e_M) per block in three bases: entries, singular blocks, neurons. The ceiling for any selector in that basis | §9 | Scatter collinear in all three: selection cannot beat global α, and the LLM arm is not worth running |
| R6 | **Pretrained-frame split.** Diagonal, off-diagonal, null-space parts of Δ in S's SVD frame, each scored alone | GRRR | CUTE and Math move together in all parts |
| R7 | **Interface corners.** X1, X2. S body with F local may restore Math outright, with no selection | Bolmo App. A | Math(X1) not above Math(F) |
| R8 | **Interpolate along replay.** F and F + replay, δ = 1/2 and a line. Gives Dang's setting, since Stage 2 has no early checkpoints | Dang; R1 | No interior δ above both ends on the two skills |
| R9 | **Replay trajectory subspace.** First 10 replay steps as a basis, then best-of-N search in it | Recoverable Table 4, Theorem 1 | Best-of-N gain on `sel` gone on `sealed`; or no better than isotropic at matched norm |
| R10 | **Activation shadow instead of weights.** Push a Math-restoring δθ to a steering vector v_ℓ, add it as a fixed per-layer bias | Recoverable Eq. 1 | Shadow cosine with the Math contrast under 0.3, or no Math gain on reinjection |
| R11 | **Layer selection.** Compose S and F blocks per position, α_g ∈ {0, 1}. A corner subset of B3 that keeps each block's own trained weights | Sakana data-flow merge | No corner beats the best interior B3 point, and adjacent swaps collapse output |
| R12 | **Teacher-free Stage 2 rerun on a merge.** Short Stage 2 from the best B7 point. Thomson's order: merge, then post-train | Thomson §3.3.2 | Merge plus replay no better than replay alone at equal GPU-h |
| R13 | **Whitening Δ against τ_mid.** Procrustes on concatenated singular vectors, then recombine | TSV-M | STI-style overlap unchanged, or both skills fall |
| R14 | **Agent spans with no weights.** LLM picks items and spans, script builds the mask. Middle arm between replay policy and weights open, as in AgentPatch | AgentPatch | Spans give no gain over item lists chosen at random |
