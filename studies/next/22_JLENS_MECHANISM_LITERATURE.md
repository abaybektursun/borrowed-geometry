# 22 — Literature review: a mechanistic account of the Jacobian lens

Written 2026-11-12. Companion to [`01_JLENS.md`](01_JLENS.md) (the distillation of the paper itself).

**Answer.** None of the four questions below has been answered in the literature found. Each has close
neighbours, listed here. Three results change the design of any experiment: the relation may be carried by
the unperturbed state and not by the Jacobian (Rohweder et al., on Olmo-3-7B); a lens readout shift does not
track effect on the answer (Mazaheri); and part of a swap's effect is a direct change of the answer's own
lens coordinates (Tang).

This is a review, not a novelty claim. Its limits are in §7.

---

## 1. The idea under review

The Jacobian lens (Gurnee et al., arXiv 2607.15495) is one d × d matrix per layer: the Jacobian of a late-layer
residual stream with respect to the layer-ℓ residual stream, averaged over prompts and positions. The J-lens
vector of token w is `v_w = J_ℓᵀ u_w`.

The complaint: `J_ℓ` relates two endpoints and says nothing about what is between them. Precisely:

1. **No components.** `J_ℓ` is the sum of every path through every later head and neuron, unlabelled.
2. **No context.** It is an average, so what the model does with a direction in one specific prompt is absent.
3. **No link between layers.** `J_38` and `J_42` are fitted separately; neither measures layer 38 → layer 42.

The paper states the gap itself: "We have not characterized what causes a representation to enter it." (§9.1)

Four questions follow, one per reader:

| Lane | Question |
|---|---|
| 1 | Has anyone split `v_w` or `J_ℓ` into per-head, per-neuron or per-path contributions, or found what writes into the J-space? |
| 2 | Has anyone analysed the per-prompt Jacobian as the mechanism of the multi-function swap (§3.4), or measured how much of a swap is first-order? |
| 3 | Has anyone analysed gated MLPs (`down(act(gate·x) * up·x)`) in pretrained LLMs as gate × value bilinear forms, with one factor reading the argument and the other the context? |
| 4 | Has anyone derived J-lens vectors, or the mid-layer band, from weights alone? |

## 2. Method

- Four Opus readers, one per lane, 2026-11-12. Each ran its own searches (14 to 29 web queries, plus arXiv
  listing searches on "Jacobian lens", "J-lens", "J-space", plus direct fetches of LessWrong, Hugging Face,
  GitHub and transformer-circuits.pub pages) and read the texts it judged close.
- Read-status tags are the readers' own: **[full]**, **[partial]** (some sections), **[abstract]**.
- Numbers in §3–§6 are as the readers reported them from the cited location. I checked eleven deciding quotes
  against the downloaded source text; all eleven were present as quoted. They are marked ✓. Every other number
  here is a reader's report and has not been re-read by me.
- The readers' downloads were in the session scratchpad and are not kept. Re-fetch from the arXiv IDs and
  post IDs given.

## 3. Lane 1 — components of a J-lens vector

**Not done.** No source splits `J_ℓ` or `v_w` by later head, neuron or path. Nobody has re-identified the
paper's "broadcast heads" on an open model. MLP gain has only been re-measured as an aggregate.

| Work | Status | What it does | What it leaves |
|---|---|---|---|
| Mazaheri, "Gathered, Not Admitted", arXiv 2608.15022 | full | Qwen3.6-27B, component patching. A latent becomes lens-readable at the query position through attention at one mid-depth layer (L39: attention carries 85% of the stream effect; the MLP at L39 is negative). One head matches the whole block's effect (n = 60, one pairing). | ✓ "We do not claim a write circuit. What is localised is a gather". Path patching not run. |
| Merlo, Head-JLens, github.com/filippo-merlo/head_level_jlens (Oct 2026) | full | Llama-3.1-8B-Instruct. Lens fitted at each head's output, so every head has its own readout. Swap at 64 heads: 57/140 vs 0/140 for random heads. | Splits who writes, not what `v_w` is made of. Best site chosen with knowledge of the answer. |
| Jin et al., L2W, arXiv 2609.32434 | partial | Scores each head and MLP channel by the projection of its write onto a token's J-lens vector, then ablates the top set. | Projection ranking only. |
| Yan et al., arXiv 2608.25347 | full | Qwen3-8B. Splits `J_ℓ` by (source position, target position); a few pairs carry most of the energy. | By position, not component. |
| Ayonrinde & Lindsey, J++ (LessWrong nc9dHfcB22JdMzGbr) | full | One Jacobian per k-means cluster of source activations. | By cluster, not component. |
| Ostrow et al., arXiv 2610.31955 | partial | Theory: every J-lens direction is a mixture of right singular modes of `J`. | By singular mode; toy models only. |
| Wang & Reid, arXiv 2609.01924 | partial | Tests whether averaged maps compose: cos(J_{v→t}, J_{w→t}·J_{v→w}) is 0.69–0.95 on Qwen3.6-27B with the cut at L24 ✓. | Both factors fitted. This is complaint 3, measured once. |
| Gandelsman, Efros, Steinhardt, arXiv 2406.04341 (ICLR 2025) | partial | CLIP. Traces neuron → later heads → output paths. | Method precedent; not the J-lens, not an LLM. |
| Cairns et al. (LessWrong GeKveaNdruATcj2Fj) | partial | GPT-2 small: MLP gain on J-lens vectors is 1.2–1.4×, not ~10×. | Aggregate only. |

**Two cautions for any design.**

- **Readout is not effect.** Mazaheri: three components move the lens readout to within 12% of each other and
  differ 7.4× in effect on the answer ✓. A ranking of components by projection onto `v_w` needs a causal
  check, and readout and answer margin must be reported separately.
- **Different quantities, unresolved.** The paper reports MLPs amplify J-lens directions ~10× (output norm on
  an isolated unit vector, Claude). Mazaheri reports the MLP at the gathering layer opposes transport of the
  latent (patching, Qwen). These are not the same quantity or model.

## 4. Lane 2 — the per-prompt Jacobian

**Not done for the swap.** Per-input Jacobians have been computed. Nobody has compared them across prompts
that apply different functions to the same entity, split the difference into attention, MLP-gate and norm
terms, or compared the J-lens linear prediction with the actual swap effect.

| Work | Status | What it does | What it leaves |
|---|---|---|---|
| Rohweder et al., entity lens, arXiv 2610.27241 | full | **Olmo-3-7B**, layer 17. In the per-relation map `o ≈ βWs + b`: ✓ "The anchor captures the relation. A foreign subject term leaves the answer largely intact". With the largest-city subject term, the capital anchor `b` still names 12 capitals of 22, as many as with its own; `b` alone names none. | Done on the fitted relation operator, not on the J-lens swap delta. |
| Hernandez et al., LRE, arXiv 2308.09124 | partial | GPT-J. ✓ "the magnitude of change in F(s,c) is underestimated in our calculated W". Underestimate vs the exact path integral: 2.5× to 4.3× by relation (App. C, Table 5). | Subject-to-subject, not a swap. |
| Tang (LessWrong t5XkmebFK5jibQyek, 9 Nov 2026) | full | 8 open models, two-hop swaps. ✓ "The intermediate swap acts partly by changing the answer's J-lens coordinates directly": the answer-plane component alone gives 26% of the full swap's flips, the orthogonal component 12%; in 65% neither alone flips. | Two-hop only; not run on the §3.4 multi-function swap. |
| Golden, arXiv 2505.24293 | full | Qwen3, Gemma3, Llama3. Freezing norm, attention and gate terms gives an exact linear map per input (error < 1e-13), split by layer and by attention/MLP module. | From input embeddings; variation across contexts asserted, not measured. |
| Ostrow et al., arXiv 2610.31955 | partial | ✓ "An average Jacobian has no reason to behave like any of its elements." 768 individual Jacobians per model on 4 LLMs; a "context coherence" metric. | Context-specific modes tested on toy models only. |
| Ayonrinde & Lindsey, J++ | full | 8 cluster Jacobians; they disagree in early layers and largely agree later. | Scored on readout, not on which function is applied. |
| Chughtai et al., arXiv 2402.07321 | partial | Pythia-2.8B. Subject heads fire whatever the relation; relation heads do not depend on the subject; the contributions add. | Non-gated model; no Jacobian. |
| Young (LessWrong nnwLHsBbm2ZALezHR) | full | 8 small models. At steering strength 1, first-order attribution captures 23–47% of the actual effect. | Steering on loss, not swaps. |
| Paper's own data (§3.4) | — | Doubling the swap strength raises success from 76/192 to 101/192. | The only dose-response point. |

**What this changes.** Rohweder's result, on our model family, says the context may select the answer through
the constant term, with the entity change acting about the same in every context. If that holds for the swap,
the mechanism of "passed as an argument" is not in how the Jacobian varies across prompts. That is a direct
test of the lane-2 idea and of the lane-3 hypothesis, and it is cheap.

## 5. Lane 3 — gated MLPs as gate × value

**Not done on native pretrained weights.** Weight-based bilinear analysis exists only for MLPs trained with
the gate nonlinearity removed. No count across neurons of which factor reads what. No gate × value account of
relation lookup. No weights-only account of the ~10× gain.

| Work | Status | What it does | What it leaves |
|---|---|---|---|
| Pearce, Dooms et al., arXiv 2410.08417 (ICLR 2025) | full | Eigendecomposition of the third-order tensor for bilinear MLPs trained from scratch. TinyLlama converted to bilinear by fine-tuning, weights not analysed. | No pretrained SwiGLU model. |
| Goodfire, "Neurons as an Interpretable Basis" (10 Nov 2026) | partial | Qwen 3.6 35B-A3B. ✓ "Often, a reader neuron's up-projection receives input from n, while its gate projection receives" input from context-priming neurons (the reader's quote continues so; I checked the sentence up to "receives"). One worked neuron. | No count of how often; disambiguation, not relation lookup. |
| Liu et al., arXiv 2502.17355 | partial | Llama-2-7B. ✓ "deactivating up_proj neurons does not influence all relations much"; zeroing relation-selective gate_proj outputs does. | Ablation by matrix; no interaction mechanism. |
| Gerstner & Schütze, arXiv 2505.17936; superseded by arXiv 2609.18612 (EMNLP 2026) | partial | 12 gated LLMs incl. OLMo-7B, weights only: cosines among each neuron's gate, in and out vectors. "Conditional enrichment" neurons dominate early-middle layers. | ✓ The 2026 version withdraws the factual-recall reading: "two hypotheses (which turned out to be wrong, see Section 7)". Gain never measured. |
| Merullo et al. 2305.16130; Lv et al. 2403.19521; Chughtai et al. 2402.07321 | partial | GPT-2, Pythia. The MLP's function-application step is an added vector that barely depends on the argument. | Non-gated models. Evidence against the bilinear account being necessary. |
| Geva et al., arXiv 2304.14767 | partial | GPT-2 XL. Attribute extraction is done by attention in 68.2% of cases, by MLP in 31.3%. | Non-gated. |
| Fishman et al., arXiv 2409.12517 (ICLR 2025) | partial | With weight decay, gate and up vectors converge to ± each other, making a neuron quadratic. | Shown for outlier channels, not concept directions. |
| Belrose & Rigg, arXiv 2502.01032 | partial | Closed-form quadratic approximant of an MLP from Gaussian input moments. | MNIST only. |
| Sharkey 2305.03452; Dar (Substack, Sep 2025); Breslow 2606.22172 | partial/full | Theory of the bilinear form for gated layers. | Untested. |

**Standing of the hypothesis** (gate reads context, value reads argument, or the reverse). Partial support:
Liu's gate-only relation effect and Goodfire's one neuron. Against: the additive accounts on non-gated
models, and Rohweder (§4). It is a hypothesis of this review, not of any source.

## 6. Lane 4 — from weights alone

**Not done as posed.** No source derives `v_w` from weights, or from weights plus forward-pass statistics,
and compares it with a fitted `J`. No source builds a set of directions from weight criteria and tests it
against J-lens vectors.

| Work | Status | What it does | What it leaves |
|---|---|---|---|
| Wang & Reid; jeeva2812 (Hugging Face `olmo3-jlens-checkpoints`) | partial/full | Product of two fitted mean Jacobians vs the fitted end-to-end one: cosine 0.69–0.95 (Qwen3.6-27B); 0.968 (script default SmolLM2-135M). | Both factors fitted by backprop. |
| Fernando & Guitchounts, arXiv 2605.14258 | partial | Product of per-layer mean Jacobians on Llama-3.1-8B and OLMo-3. | Single-token context; never compared with the J-lens. |
| Paper §A.9.1 (template lens) | — | A forward-only whitened class mean, called an approximation to the J-lens under idealized assumptions. | Compared on readout and swap only. |
| Paper §A.19.2 | — | A rise in neuron–attention composition at the band onset, "computed from the network's weights alone" ✓. | No number in the text; not replicated on an open model. |
| He et al., Sparse Readout Prism, arXiv 2609.01936 | partial | Factors `W_U` only. | No per-layer directions. Does not cover this idea. |
| Ostrow et al.; Yan et al. | partial/full | Theory of which directions the averaged Jacobian selects (growth × coherence; least-squares slope). | In terms of dynamics and statistics, not weights. The two disagree on whether Stein's lemma applies. |
| Millidge & Black (2022); ROTATE (arXiv 2604.06005); Dar et al. (2209.02535) | partial | Weight-defined direction sets read through `W_U` or `W_E`. | All are the `J = I` case; none compared with J-lens vectors. |

**Three facts for any comparison.**

- **Refit ceiling on Olmo-3-7B.** A Hugging Face lens repository (mhough) reports per-layer refit cosines of
  0.884 at layer 0 rising to 1.000 at layer 30 ✓. A weights-derived candidate is scored against this and
  against `J = I`.
- **Gain may be partly one shared direction.** Cairns et al. (GPT-2 small): raw J-lens vectors have higher MLP
  gain than centered ones because they share a direction the MLPs amplify. Use centered vectors as a control.
- **Final-layer target.** Brauer (LessWrong Adb55vLqt33LEyBfz, DeepSeek-V3): one direction amplified ~12× by the
  last block holds 43% of `J`'s squared norm at layer 0. Fit to the penultimate layer as well.

## 7. Limits of this review

- A hole in four readers' searches is not a hole in the literature. OpenReview was not searched directly by
  any reader, and the arXiv API returned errors for one.
- Most rows are **[partial]**. A partial read can miss a section that contains the measurement.
- Not obtained: Dabir et al. (NeurIPS 2026 workshop, Pythia checkpoints), abstract only.
- Seen and not read: Logit Prisms (LessWrong TKRp7inbiLRmzNMFB); "Talking Heads" (arXiv 2406.09519);
  arXiv 2603.03459 (linearized MLPs in GPT-2); arXiv 2510.16927 (full transformer Hessians); arXiv 2609.14151;
  "Relation Also Knows" (2408.15091); arXiv 2509.24198 (negative gate pre-activations); Hänni et al.
  (2408.05451); Feng & Steinhardt (binding IDs).
- No audit of prior measurements in this repository on the same cells has been done for this idea.

## 8. Measurements that remain undone

Ordered by which one decides the most. None has a spec yet.

1. **Where the function is selected: unperturbed state or Jacobian.** On the §3.4 multi-function swap
   (capital-of, language-of, continent-of on one entity): predict the swap effect in one template using the
   per-prompt Jacobian taken from another template. If the transplanted Jacobian predicts as well as the
   template's own, the context acts through the base state (Rohweder's result carried over to the swap) and
   the per-prompt-Jacobian idea and the gate × value hypothesis both lose their main motivation.
   Controls: a matched-norm random edit; Tang's answer-plane split of the edit.
2. **First-order share of a swap.** Actual change in the target logit against three predictions: per-prompt
   Jacobian × edit, averaged `J` × edit, random edit of equal norm; at strengths 0.25, 0.5, 1, 2. The nearest
   existing number is the 2.5–4.3× underestimate for LRE on GPT-J.
3. **Per-component split of `v_w`.** One backward pass from `u_w` per prompt, keeping per-neuron and per-head
   terms. Report how many components carry 50% and 90%; in-band vs out-of-band layers; J-space tokens vs
   frequency-matched tokens. Identity check: the terms sum to the fitted `v_w`. Then ablate the top
   contributors against count- and norm-matched random components, reporting readout and answer margin
   separately.
4. **Factor-level patch in a gated MLP.** Patch only the gate inputs, or only the value inputs, of the top
   neurons from the France run into the China run; answer flip rate per relation against matched random
   neurons.
5. **Composition gap per layer on Olmo-3.** cos(J_{v→t}, J_{w→t}·J_{v→w}) for adjacent and distant layer
   pairs, against the refit ceiling. One number exists (Qwen, one cut).
6. **A weight-defined direction set against J-lens vectors.** Candidates: directions maximizing MLP output
   norm; top singular vectors of high-copying OV maps; clusters of gate rows. Compare by the paper's §A.8
   distance and by swap success. Controls: a rotated J-lens set, centered vectors, massive-activation
   directions removed.
7. **Broadcast heads on an open model**, and their overlap with the heads found by (3) and by patching.
