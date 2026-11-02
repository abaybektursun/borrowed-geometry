# Literature search before freeze 4: high-background neurons, their effect on ablation controls, and births over checkpoints

Date: 2026-11-01. Written for `studies/reuse/SPEC4_birth.md` §12 item 1 and §13. Read-only search; no model was run.

Method. Each paper was fetched as arXiv HTML (or ar5iv HTML, or the PDF through `pdftotext`) into the scratchpad, converted to text with `pandoc`, and read. The column "what was read" says which sections were read. "Abstract only" means the full text was fetched but only the abstract was read; those papers are listed for completeness and are cited only for what the abstract says. Quotes are copied from the converted text; math symbols may show conversion marks such as `h_(ℓ)`.

Short answers.
- (a) Partly known. A handful (1 to 7) of extreme units is a published object under the names massive activations, super activations / super weights, super neurons, outlier features / outlier dimensions, and rogue dimensions. The ones produced inside the MLP (super activations, super neurons, down-projection-input outliers) sit in one or two early layers and fire on the first token and on delimiters. A 1% set selected by mean activation magnitude is not a published object. The nearest published selection rule is "keystone neurons" (Ji et al. 2026): neurons that stay in the top activation magnitude across prompts, under 0.2% of all neurons.
- (b) Not found. No paper opened reports that attribution-ranked sets or mean-ablation controls read high because they contain massive-activation, super, outlier or keystone units, and none recommends excluding or matching on such units in an ablation control. Adjacent results exist (listed in §b).
- (c) Feature and circuit formation over checkpoints is well studied (Pythia mostly, some OLMo). No paper opened asks SPEC4's Part A question for an MLP neuron in a 7B model: whether the upstream inputs or the neuron's reading weights change first. The nearest results are from induction-head formation, in toy or small models, and they disagree with each other (§c).

## Papers opened

| # | citation | arXiv id | what was read | used in |
|---|---|---|---|---|
| 1 | Sun, Chen, Kolter, Liu 2024, Massive Activations in Large Language Models (COLM 2024) | 2402.17762 | full text: §1–§6 and appendix scanned | a, b |
| 2 | Yu, Wang, Shan, Reed, Wan 2024, The Super Weight in Large Language Models | 2411.07191 | full text: §1–§6, App. A | a |
| 3 | Xiao, Tian, Chen, Han, Lewis 2023, Efficient Streaming Language Models with Attention Sinks | 2309.17453 | full text: §1, §3.1–3.3, §4, concurrent work | a |
| 4 | Dettmers, Lewis, Belkada, Zettlemoyer 2022, LLM.int8() | 2208.07339 | full text (ar5iv): §1, §4, §5 | a |
| 5 | Kovaleva, Kulshreshtha, Rogers, Rumshisky 2021, BERT Busters | 2105.06990 | full text (ar5iv): §1–§7 | a, c |
| 6 | Timkey, van Schijndel 2021, All Bark and No Bite: Rogue Dimensions | 2109.04404 | full text (ar5iv): §1–§5 | a, b |
| 7 | Puccetti, Rogers, Drozd, Dell'Orletta 2022, Outlier Dimensions that Disrupt Transformers are Driven by Frequency | 2205.11380 | full text (ar5iv): §1–§5 | a, c |
| 8 | Oh, Shin, Oh 2024, House of Cards: Massive Weights in LLMs | 2410.01866 | §1, §2 | a |
| 9 | An et al. 2025, Systematic Outliers in Large Language Models | 2502.06415 | §1, §3, §4.2, §5.1 | a |
| 10 | S. Sun, Canziani, LeCun 2026, The Spike, the Sparse and the Sink | 2603.05498 | §1, §3.1–3.3, §4.1–4.2 | a |
| 11 | S. Li et al. 2026, The Structural Origin of Attention Sink: Variance Discrepancy, Super Neurons, and Dimension Disparity | 2605.06611 | abstract, §1, §4.2 | a |
| 12 | Shi et al. 2026, A Single Layer to Explain Them All (ME Layer) | 2605.08504 | abstract, §1, §3, App. A–B | a |
| 13 | Gu et al. 2024, When Attention Sink Emerges in Language Models | 2410.10781 | §1, §3, §4, §7, App. A | a, c |
| 14 | Gallego-Feliciano et al. 2025, Hidden Dynamics of Massive Activations in Transformer Training | 2508.03616 | Introduction, Preliminary, Results | a, c |
| 15 | Bondarenko, Nagel, Blankevoort 2023, Quantizable Transformers | 2306.12929 | §2, §3 | a |
| 16 | Kaul et al. 2024, From Attention to Activation | 2410.17174 | abstract, §4, §5.3 | a |
| 17 | Owen, Roy Chowdhury, Kumar, Güra 2025, A Refined Analysis of Massive Activations in LLMs | 2503.22329 | PDF: §1, §3.1, §4.1–4.2 | a, b |
| 18 | Vemula 2026, Massive Activations Are Architecturally Robust | 2606.20743 | abstract only | a |
| 19 | Gurnee et al. 2024, Universal Neurons in GPT2 Language Models | 2401.12181 | full text (ar5iv): §1, §4.2, §5, §6 | a |
| 20 | Stolfo, Wu, Gurnee, Belinkov, Song, Sachan, Nanda 2024, Confidence Regulation Neurons in Language Models | 2406.16254 | §1–§4 | a, b |
| 21 | Ji, Chen, Cai, Wang, Zhang, Chua 2026, Tiny Brains, Giant Impact: Keystone Neurons | 2605.24846 | §1–§3, appendix C and Table 11 | a, b |
| 22 | Qin et al. 2025, The Achilles' Heel of LLMs (critical neurons) | 2510.10238 | §1, §2, §4, App. A.9–A.10 | a, b |
| 23 | X. Sun, Stolfo et al. 2025, Dense SAE Latents Are Features, Not Bugs | 2506.15679 | abstract, §1, §3.1 | a |
| 24 | Lieberum et al. 2024, Gemma Scope | 2408.05147 | §3.1 (data collection) | b |
| 25 | M. Li, Janson 2024, Optimal Ablation for Interpretability | 2409.09951 | §2.1–2.2 | b |
| 26 | Kryvosheieva, de Varda, Fedorenko et al. 2025, Different types of syntactic agreement recruit the same units | 2512.03676 | §3.3, §4.1, App. F | b |
| 27 | Pochinkov, Pasero, Shibayama 2024, Investigating Neuron Ablation in Attention Heads: Peak Activation Centering | 2408.17322 | abstract, §1–§3 | b |
| 28 | Attention sink survey 2026, Attention Sink in Transformers: A Survey on Utilization, Interpretation, and Mitigation | 2604.10098 | full text searched for ablation, attribution, patching and confound statements; none relevant | b (negative) |
| 29 | Izadi et al. 2026, Causal Attribution via Activation Patching (ViT) | 2603.13652 | abstract, §1; not relevant | none |
| 30 | OLMo team 2024, 2 OLMo 2 Furious | 2501.00656 | §3.3.2 (reordered norm, QK-norm) | a |
| 31 | Olsson et al. 2022, In-context Learning and Induction Heads | 2209.11895 (read at transformer-circuits.pub) | Key Concepts, Argument 1, Argument 2, Looking at the Phase Change | c |
| 32 | Tigges, Hanna, Yu, Biderman 2024, LLM Circuit Analyses Are Consistent Across Training and Scale | 2407.10827 | §1–§5 | c |
| 33 | Bietti, Cabannes, Bouchacourt, Jégou, Bottou 2023, Birth of a Transformer: A Memory Viewpoint | 2306.00802 | full text (ar5iv): §1, §5, §6, App. B | c |
| 34 | Singh et al. 2024, What needs to go right for an induction head? | 2404.07129 | §1, §3, §4 | c |
| 35 | Ge, Shu, Wu, Zhou, He, Qiu 2025, Evolution of Concepts in Language Model Pre-Training | 2509.17196 | §1, §3, §4 | c |
| 36 | Stecher, Radovanović, Sikimić, Kahle 2026, Features have life history | 2605.18789 | §1, §2, §3 | c |
| 37 | Y. Xu, Wang, Huang, Wang 2024, Tracking the Feature Dynamics in LLM Training (SAE-Track) | 2412.17626 | §1, §3 | c |
| 38 | Bayazit, Mueller, Bosselut 2025, Crosscoding Through Time | 2509.05291 | §1, §3, §4 | c |
| 39 | Xu 2026, When Do Attention Circuits Form? (Pythia 1B, OLMo 1B, OLMoE) | 2606.02378 | abstract, §2, §4 | c |
| 40 | Dong 2026, The Kinetics of Training | 2607.27281 | abstract, §3, §10 | c |
| 41 | Hakimi, Modarressi, Wicke, Schütze 2025, Time Course MechInterp (OLMo-7B) | 2506.03434 | abstract only | c |
| 42 | Chen, Shwartz-Ziv, Cho, Leavitt, Saphra 2023, Sudden Drops in the Loss | 2309.07311 | abstract only | c |
| 43 | Aoyama, Wilcox et al. 2025, Predicting the Emergence of Induction Heads in Language Model Pretraining | 2511.16893 | abstract only | c |
| 44 | Sawmya, Adler, Shavit 2025, The Birth of Knowledge | 2505.19440 | abstract only | c |
| 45 | Nandan et al. 2025, Universal Neurons in GPT-2: Emergence, Persistence, and Functional Impact | 2508.00903 | abstract only | c |

Seen in search results but not opened, so not cited: Nanda's attribution-patching post; Zhang and Nanda 2023, "Towards Best Practices of Activation Patching" (2309.16042); Miller et al. 2024, circuit faithfulness metrics (2407.08734); 2310.17715 (outlier dimensions encode task-specific knowledge); 2603.00029; 2510.06477; 2506.21468; 2505.19548; 2511.01033; 2410.02984; 2603.06591; 2604.14722; the ACL 2026 attention-sink short paper.

## (a) Is a small set of extreme-background neurons a published object?

### Summary table

| object (paper) | residual dimension or MLP neuron | how many | layers | which tokens | intervention tested | result |
|---|---|---|---|---|---|---|
| massive activations (Sun 2024) | residual stream scalars | "at most four" per hidden state in LLaMA2-7B, in 2 feature dimensions | appear at layer 2 (LLaMA2-7B), persist to layer 30 | first token, first "." or "\n", some weak words | zero; set to mean | zero: perplexity to inf; mean: no change |
| super weight / super activation (Yu 2024) | the super activation is produced at the input of `mlp.down_proj`, i.e. one MLP intermediate neuron times one weight | "no more than three super weights" in most models, six at most | one early layer (OLMo-7B-0724: layer 1, `down_proj` [269, 7467]) | first token mostly | prune the weight; prune then restore the activation | pruning collapses zero-shot accuracy; restoring the activation recovers about 42% |
| massive weights (Oh 2024) | MLP intermediate state, rows of W_up, W_gate | top-5 | layer 2 of 32 (Llama-3-8B), 4 of 80, 6 of 126 | BOS | zero top-k rows; keep only top-k rows | zeroing 5 rows collapses; keeping only them does much less harm |
| down-projection-input outliers (An 2025) | MLP intermediate | "a limited set of feature dimensions" | "a few shallow and deep layers" | start and weak semantic tokens | (removal studied as architecture change) | |
| spike channels / high-gain channels (S. Sun 2026) | made by a few `W_down` entries on certain intermediate dimensions | few | "step-up" early blocks, "step-down" late blocks | position 0 for >98% of vocabulary | architecture ablations | QK-norm and sandwich norm suppress spikes |
| super neurons (S. Li 2026) | MLP neurons with large W_gate/W_up norm | named example, index 7890 | early FFN | first token only | | |
| outlier features (Dettmers 2022) | residual dimensions at the inputs of attention projections and FFN expansion | 6–7 dimensions | all layers after a scale/perplexity threshold | up to 75% of positions | zero | perplexity +600–1000%; random dims +0.1% |
| outlier dimensions (Kovaleva 2021; Puccetti 2022) | residual dimension set by LayerNorm γ, β | 1–2 per model | same dimension in most layers | up to 95% of tokens | zero γ, β | large MLM loss and GLUE drops; random dims no effect |
| rogue dimensions (Timkey 2021) | residual dimensions | 1–5 | late layers | position 0 and "." | zero | dominate cosine similarity; small effect on predictions in GPT-2 and XLNet |
| BOS neurons, high-frequency neurons (Gurnee 2024) | MLP neurons | "105 BOS neurons" in one GPT-2 medium | high-frequency ones "predominantly in the first quarter of network depth" | BOS | | |
| entropy neurons (Stolfo 2024; Gurnee 2024) | final-layer MLP neurons, high weight norm | a handful | last layer | | mean ablation with and without the LayerNorm scale frozen | effect mostly through the LayerNorm scale |
| keystone neurons (Ji 2026) | output channels of any linear projection (FFN up/down, attention Q/K/V/O) | "well below 0.2%" of neurons; "a few dozen" to "a few thousand" | spread over depth | all tokens, high mean, low coefficient of variation | zero; replace with mean | both collapse every benchmark |

### Massive activations (residual stream, a few scalars)

Sun et al. 2024 (2402.17762).
- Abstract: "very few activations exhibit significantly larger values than others (e.g., 100,000 times larger). We call them massive activations."
- §2 (setup): "Unless otherwise specified, our study of activations is on the hidden state h_(ℓ), i.e., the output of residual summations, not any intermediate states inside ℱ_(ℓ)." So the object is a residual-stream scalar, not an MLP neuron.
- §2 (Properties): "an activation qualifies as a massive activation if its magnitude surpasses 100 and is at least or around 1,000 times larger than the median magnitude of its hidden state."
- §2.1: "In LLaMA2-7B, massive activations first appear in layer 2 and remain nearly constant values until layer 30."
- §2.2: "In this model, massive activations are identified in two feature dimensions (1415 and 2533). Regarding sequence dimensions, we find that massive activations appear at: 1. the starting word token, 2. the token representing the first period (.) or newline token (\n) in the sequence."
- §2.3: "In practice, we find that massive activations do not overlap with outlier feature dimensions."
- §3, intervention at the layer where they first appear (Table 3, LLaMA2-7B): set to zero gives WikiText perplexity "inf"; set to mean gives 5.47 against 5.47 original. Text: "an equal number of activations—those with average magnitudes close to the median magnitude—are similarly set to zero. We find this leads to no performance drop." And: "We find that there are negligible changes in perplexity and zero-shot accuracy. This shows that their values are constants and input agnostic, i.e., functioning similarly to bias terms." The means here are "computed on 100 sequences from RedPajama" at the same positions where the massive activations occur.

Gallego-Feliciano et al. 2025 (2508.03616), Preliminary: "In this work, we focus exclusively on the scalar values in h_(ℓ), rather than weights, attention logits, or intermediate MLP states." Owen et al. 2025 (2503.22329) §4.1: "not all massive activations are detrimental"; §4.2: "when the BOS token is excluded, massive activations are not observed in Gemma-7B, Gemma-2-2B, and Gemma-2-9B." Vemula 2026 (2606.20743), abstract: massive activations are "a small number of hidden dimensions whose magnitude is far above the median and which concentrate on the sequence-start token", and with a split residual stream "the model rebuilds the canonical fixed-dimension, start-token outlier inside the protected channel." Kaul et al. 2024 (2410.17174), abstract: "we identify adaptive optimisers, e.g. Adam, as the primary contributor to the large outlier activations".

### Super weights, super activations, massive weights, super neurons (the MLP origin)

These papers locate the source of massive activations in one or a few MLP intermediate neurons of an early layer. This is the published object closest to SPEC4's "upstream MLP neuron with extreme activation".

Yu et al. 2024 (2411.07191).
- §1: "the super weight is always found in the mlp.down_proj weight, always in an early layer." "This super activation persists throughout the model at exactly the same magnitude and position regardless of the prompt, and we find this is uniquely enabled by skip connections."
- §3.1 (Super weights create super activations): "we find that before down projection, the Hadamard product of the gate and up projection creates a relatively large activation, which aligns with the findings of Yang et al. (2024). More importantly, the super weights further amplify it and create super activations."
- §3.1: "Most of the models we have examined have no more than three super weights. The model with the most super weights, i.e., Phi-3-mini-4k-instruct, contains six."
- §3.1, Table 2: OLMo-7B-0724-hf, layer 1, `mlp.down_proj`, coordinates [269, 7467]; OLMo-1B-0724-hf, layer 1, [1764, 1710]. These are OLMo 1-generation models, not OLMo 3.
- §3.2: removing the super weight and restoring the super activation "salvaged approximately 42% of the quality loss".
- App. A.5: "attention sinks persist even when super weights are removed from the model".

Oh, Shin, Oh 2024 (2410.01866).
- Abstract: "we identify that massive activations originate not from the hidden state but from the intermediate state of a feed-forward network module in an early layer."
- §2.2: "It is demonstrated that massive activations originate in the intermediate state of a FFN module in an early layer l."
- §2.3: "Llama-3-8B has its massive weights in layer 2 out of 32 layers, Llama-3-70B in layer 4 out of 80 layers, and Llama-3.1-405B in layer 6 out of 126 layers."

An et al. 2025 (2502.06415).
- §3.1: "For down-projection inputs, Figure 4 indicates that activation outliers are confined to a few shallow and deep layers. Similar to layer outputs, these outliers are linked to start tokens and weak semantic tokens and are concentrated in a limited set of feature dimensions."
- §4.2: "In the second layer of LLaMA2-7B's MLP, weight outliers in the up- and gate-projection matrices cause extreme neuron responses. These are amplified by the SiLU activation function (Elfwing et al., 2018) and GLU operation (Shazeer, 2020), resulting in activation outliers that are up to a thousand times the average magnitude."

S. Sun, Canziani, LeCun 2026 (2603.05498).
- §3.1.2: "for high-gain channels k, W_(down) contains anomalously large entries W_(down)^((k, i)) for certain intermediate dimensions i, and the corresponding rows W_(gate)^((i)) and W_(up)^((i)) are highly collinear".
- §3.1.3: "over 98% of vocabulary items manifest as spike tokens when placed at position 0, but rarely do so at subsequent indices."
- §4.2.2: "Sandwich normalization reduces spikes while preserving a sink ratio nearly identical to the baseline. Because the extra RMSNorm layer bounds the block output, it prevents the residual stream from accumulating the unbounded values necessary for massive outliers. Replacing the block-level norm with QKNorm almost entirely eliminates spikes".

S. Li et al. 2026 (2605.06611), §4.2: "specific neurons (e.g., index 7890) possess exceptionally large norms. We term these super neurons"; "the super neuron is selectively triggered by the initial outlier while remaining suppressed for the rest of the sequence."

Shi et al. 2026 (2605.08504), abstract: massive activations "first emerge" in one "Massive Emergence Layer" and "within the ME Layer both the RMSNorm and the FFN parameters jointly contribute".

### Outlier features, outlier dimensions, rogue dimensions (residual dimensions, dense over tokens)

Dettmers et al. 2022 (2208.07339).
- §1: "at the 6.7B scale, 150,000 outliers occur per sequence, but they are concentrated in only 6 feature dimensions across the entire transformer. Setting these outlier feature dimensions to zero decreases top-1 attention softmax probability mass by more than 20% and degrades validation perplexity by 600-1000% despite them only making up about 0.1% of all input features. In contrast, removing the same amount of random features decreases the probability by a maximum of 0.3% and degrades perplexity by about 0.1%."
- §4.1: "Since feature outliers only occur in attention projection (key/query/value/output) and the feedforward network expansion layer (first sub-layer), we ignore the attention function and the FFN contraction layer (second sub-layer) for this analysis." So these are residual dimensions at the input of projections; the MLP intermediate activation (input of the contraction layer) was not analysed.
- §4.2 (2): "the emergence of large magnitude features across all layers of the transformer can be seen as emerging smoothly according to an exponential function of decreasing perplexity".

Kovaleva et al. 2021 (2105.06990).
- Abstract: "The outliers are high-magnitude normalization parameters that emerge early in pre-training and show up consistently in the same dimensional position throughout the model."
- §3.3: "the vector representations of up to 95% of the input tokens from the WikiText corpus have abnormally high magnitudes at the dimensions corresponding to the outlier weights we identified."
- §4.1: "disabling an equal number of randomly selected non-outliers has almost no effect."

Puccetti et al. 2022 (2205.11380), abstract: "the magnitude of hidden state coefficients corresponding to outlier dimensions correlates with the frequency of encoded tokens in pre-training data, and it also contributes to the “vertical” self-attention pattern enabling the model to focus on the special tokens."

Timkey and van Schijndel 2021 (2109.04404).
- §1: "These dimensions, which we refer to as rogue dimensions are centered far from the origin and have disproportionately high variance. The presence of rogue dimensions can cause cosine similarity and Euclidean distance to rely on less than 1% of the embedding space."
- §4.4: "In the case of XLNet and GPT-2, removing dimensions which dominate cosine similarity leads to only vanishingly small changes to the behavior of the model."
- §4.5: "Rogue dimensions in all models are particularly sensitive to instances of the "." token and/or position 0 of the input."

Bondarenko et al. 2023 (2306.12929), §3: "the majority of outliers ( > 97%) correlate with the position of delimiter tokens – [SEP], “.”, and “,”." They link outliers to attention heads that learn a "no-op".

### Attention sinks (the attention-side object)

Xiao et al. 2023 (2309.17453).
- §1: "a surprisingly large amount of attention score is allocated to the initial tokens, irrespective of their relevance to the language modeling task, as visualized in Figure 2. We term these tokens “attention sinks". Despite their lack of semantic significance, they collect significant attention scores."
- §3.1: "This suggests that the absolute position of the starting tokens, rather than their semantic value, holds greater significance."
- The paper is about attention scores and KV caching. It does not discuss MLP neurons and does not report mean ablation.

Gu et al. 2024 (2410.10781), abstract: "attention sink acts more like key biases, storing extra attention scores, which could be non-informative and not contribute to the value computation."

### Neuron-level units with high norm or high, steady activation

Gurnee et al. 2024 (2401.12181).
- §5.2: "Because models are trained with weight decay (ℓ₂ regularization) we hypothesized that neurons with large weight norms would be more interesting or important because they come at a higher cost. While most turned out to be relatively uninteresting (mostly neurons which activate for the beginning of sequence token)".
- §6.1: "Almost all neurons with a very high activation frequency have input and output weights in almost opposite directions. These neurons are predominantly in the first quarter of network depth and have small excess correlation".
- §6.2 mentions "the 105 BOS neurons we observed" in one model.

Stolfo et al. 2024 (2406.16254), abstract: "Entropy neurons are characterized by an unusually high weight norm and influence the final layer normalization (LayerNorm) scale to effectively scale down the logits."

Ji et al. 2026 (2605.24846), keystone neurons. This is the closest published selection rule to B_t.
- Abstract: "a subset of neurons remains consistently highly activated during inference across tasks of multiple capability dimensions. By probing along the cross-task activation strength, an extremely sparse subset is isolated, whose removal causes a collapse in model behavior, which we term keystone neurons."
- §2.1: "each row (or column) of these matrices is referred to as a neuron" (matrices = FFN up/down and attention projections). So their neuron is an output channel of a linear map, measured "before any subsequent nonlinearity". It is not the SwiGLU product a_k = silu(g)·u that SPEC4 ablates.
- §2.2 Stage 1: "we define ā_(i)(p) as the average of |a_(i)(p, t)| over all generated tokens t." (mean of absolute values, ranked within each layer-module block, intersected over prompts.)
- §3.2: "their share of all neurons typically stays well below 0.2%"; "deactivating an equal number of randomly selected neurons typically preserves accuracy close to the base model".
- §3.4: "keystone neurons lie in the tail region characterized by relatively large mean activation and a small coefficient of variation".
- §3.5: "keystone neurons are largely established during pre-training" (base against instruct models, not training checkpoints).

Qin et al. 2025 (2510.10238), abstract: critical neurons "tend to concentrate in the outer layers, particularly within the MLP down_proj components".

X. Sun, Stolfo et al. 2025 (2506.15679), abstract: dense SAE latents "form antipodal pairs that reconstruct specific directions in the residual stream", and "high density features are an intrinsic property of the residual space."

### OLMo-specific facts found

- Yu et al. Table 2 gives super-weight coordinates for OLMo-1B-0724 and OLMo-7B-0724 (layer 1 in both). No paper opened reports massive activations, super weights or keystone neurons for OLMo 2 or OLMo 3.
- OLMo 2 (2501.00656, §3.3.2): "Reordered norm: We normalize the outputs to the attention and feedforward (MLP) layers within each transformer block, instead of the inputs." and "QK-norm: ... we normalize the key and query projections with RMSNorm before calculating attention."
- S. Sun et al. 2026 §4.2.2 (quoted above) report that sandwich normalization and QK-norm suppress residual-stream spikes in a 7B Llama-style model trained from scratch.
- I did not open the OLMo 3 report. The repository's own code (`infra/pg/unite_route.py`, line 6) uses `post_feedforward_layernorm`, with "s_l(x) = 1 / rms of post_feedforward_layernorm's input at x", so the model in SPEC4 has a norm on the MLP output. Given the two points above, the Sun et al. residual-stream massive activations may be weaker or absent in this model. Whether they are present is not established by any source read here.

### What (a) means

The literature has two kinds of extreme-activation sets. (1) A few units (1 to 7 dimensions, or one to five MLP neurons in one early layer) that fire on the first token and on delimiters and act as constant biases. (2) Keystone neurons: under 0.2% of all channels, high mean and low variation across prompts. B_t (1% of 341,248 MLP neurons, about 3,400, by |mean activation| over 200 corpus positions) is larger than either. If the corpus positions include position 0 or delimiter tokens, the top of B_t probably contains the super-activation neurons of the early layers; this is an inference from Yu §1, Oh §2.2 and S. Sun §3.1.3, not a measurement.

## (b) Has anyone reported their effect on attribution-ranked or mean-ablation experiments?

No paper opened reports that driver sets ranked by attribution, or random and foreign control sets under mean replacement, read high because they contain massive, super, outlier or keystone units. No paper opened recommends excluding them from, or matching on them in, ablation controls. The four specific searches (Queries 3, 8, 9, 10) and five reformulations found nothing on this. The adjacent results are:

1. Mean replacement of massive activations at their own positions does nothing. Sun et al. 2024 §3, Table 3: "Set to mean" gives the original WikiText perplexity (5.47 against 5.47 in LLaMA2-7B). The means were taken at the same token positions where the activations occur. This is the opposite of SPEC4's observation, and the difference is which positions the mean is taken over.

2. Mean replacement of keystone neurons collapses the model. Ji et al. 2026 §3.3: "Keystone neurons require precise inference-time activations rather than representative constant values. ... we replace the native keystone-neuron activations with representative nonzero values computed from the detection prompts: either the response-level mean activation or the activation at the first generated token. As shown in Table 3, both interventions cause complete capability collapse, matching the effect of direct deactivation." This is the closest published result to SPEC4's: mean-replacing high-mean, low-variation units is not a neutral intervention. The paper does not discuss attribution or ablation controls.

3. A mean-ablation effect can run through a normalization scale and be invisible to direct attribution. Stolfo et al. 2024 §3.2: "We carry out an ablation experiment where we intervene on the activation value of a specific neuron by fixing it to its mean value across a reference distribution while constraining the LayerNorm scaling coefficient to remain constant." "The results (Figure 2c) show that in the randomly selected neurons there is no significant difference between their total and direct effects. On the other hand, the difference between these two quantities is substantial for entropy neurons, and in some cases the direct effect represents only a small fraction of the total effect." And: "Such a mechanism could easily be overlooked by conventional analyses, which typically focus on direct logit attribution and fail to account for the normalization effects imposed by LayerNorm". This is about the final LayerNorm and final-layer neurons only.

4. Mean replacement can insert information. M. Li and Janson 2024 §2.1: "Spoofing. The replacement value a could “spoof” the downstream computation by inserting information about the input that either: causes the model to treat x like a different input x′; or causes the model to treat x in a way that it never treated any training input, if the new information is inconsistent with information about x derived from retained components." General; not about outlier units.

5. Mean ablation of random units can read high when means are far from zero. Kryvosheieva et al. 2025: zero ablation in §4.1 gives "7.61%, compared with 1.68% for random unit ablations"; mean ablation in App. F gives "an average performance drop of 7.88%, compared to an average drop of 5.82% obtained when applying mean ablation to random units." App. F: "The models with high correlations have near-zero mean activations (magnitudes on the order of 10⁻⁴–10⁻⁵), whereas GPT2’s mean activations are often significantly different from 0." Their mean is one value over all units in all layers, not a per-unit mean, so this is not the same intervention as SPEC4's.

6. Pochinkov et al. 2024 §3: "most neurons follow a roughly Gaussian or double-exponential distribution about zero, but note that there is a minority of neurons that are not distributed at zero. As most neurons are zero-centred and symmetric, it makes sense that zero and mean ablation work quite well."

7. A few dimensions can dominate a measure; the published fix is standardization. Timkey and van Schijndel 2021 §1 and §5.1 (quoted in §a): rogue dimensions make cosine similarity "rely on less than 1% of the embedding space"; standardization corrects it. This is the closest published "exclude or standardize the extreme units" recommendation, but it is for similarity measures, not ablation.

8. Practice that excludes the first token. Gemma Scope (Lieberum et al. 2024) §3.1: "For a given sequence we only collect activations from tokens which are neither BOS, EOS, nor padding." No reason is given there. Owen et al. 2025 §4.2 shows BOS presence decides whether massive activations appear in Gemma models.

9. Ranking by activation magnitude, then zeroing, does not by itself find the units that matter. Qin et al. 2025 §4.3: "The results show that even when masking up to 1,000 neurons, these alternative methods achieve only modest perplexity increases" (alternatives = activation-magnitude and gradient-magnitude ranking). Ji et al. 2026, appendix Table 11: "high-norm ablation degrades performance but does not reproduce the complete collapse caused by keystone-neuron ablation."

## (c) Feature and neuron formation across pretraining checkpoints

### Table

| paper | object tracked | model, checkpoints | what changes first, if stated |
|---|---|---|---|
| Olsson 2022 (2209.11895) | induction heads, in-context learning score | small attention-only and MLP models, large models with about 15 time points | supplying the upstream signal by architecture moves the downstream formation earlier |
| Bietti 2023 (2306.00802) | weight matrices as associative memories | 2-layer toy transformer, frozen embeddings | top-down: the second layer's output map, then its key-query map, then the first layer |
| Singh 2024 (2404.07129) | induction circuit subcircuits, clamped during training | small transformer, synthetic few-shot task | upstream and downstream subcircuits co-evolve; clamping the upstream head to its final pattern still leaves a phase change |
| Tigges 2024 (2407.10827) | circuits and head types (induction, name mover, copy suppression, successor) | Pythia 70M–2.8B, 154 checkpoints | heads emerge "during or just before" task behaviour; heads in a circuit change over training while the algorithm stays |
| Ge 2025 (2509.17196) | crosscoder features, decoder norms | Pythia-160M layer 6, Pythia-6.9B layer 16, 32 snapshots | previous-token features before induction features before context features |
| Stecher 2026 (2605.18789) | SAE features: firing identity and decoder direction | Pythia-160M, -410M, 7 checkpoints | a feature's firing identity settles before its decoder direction |
| Y. Xu 2024 (2412.17626) | SAE features via recurrent initialization | Pythia-410M and others, many checkpoints | token-level features present from the start; directions keep drifting after the feature has formed |
| Bayazit 2025 (2509.05291) | crosscoder features on linguistic tasks | Pythia, BLOOM, OLMo checkpoint triplets | token-specific features become more abstract |
| Xu 2026 (2606.02378) | induction, previous-token, BOS-attractor heads | Pythia 1B, OLMo 1B-0724, OLMoE, 10 revisions each | in OLMo 1B, induction at 23B tokens, BOS attractors at 264B |
| Dong 2026 (2607.27281) | induction and precursor heads; capability onset | Pythia and OLMo-1B public checkpoints, plus controlled runs | parts with their own gradient signal form first; the last parts align jointly |
| Kovaleva 2021; Puccetti 2022 | LayerNorm outlier dimensions | BERT-medium trained by the authors; MultiBERTs seed 1 | outliers diverge at about 50k steps; their effect grows to 10⁶ steps |
| Gallego-Feliciano 2025 (2508.03616) | top-1/median residual activation ratio per layer | Pythia 14M–12B, 154 checkpoints | middle layers rise logarithmically through all of training |
| Gu 2024 (2410.10781) | attention sink metric | own 20k-step runs | sink emerges between 1k and 2k steps and grows |
| Hakimi 2025 (2506.03434), abstract only | roles of heads and FFNs in factual recall | OLMo-7B checkpoints | general components first, then specialized ones |
| Chen 2023 (2309.07311), abstract only | syntactic attention structure | BERT runs | the structure forms, then grammatical capabilities follow |

### Quotes

Olsson et al. 2022.
- Argument 1: "Transformer language models undergo a “phase change” early in training, during which induction heads form and simultaneously in-context learning improves dramatically."
- Argument 1, caveats: "perhaps the phase change is really the point at which the model learns how to compose layers through the residual stream, enabling both induction heads and potentially many other mechanisms that also require composition of multiple heads".
- Argument 2 (smeared key, which hands each key the previous token's key by construction): "when we use the smeared-key architecture, in-context learning does indeed form for one-layer models (when it didn't before), and it forms earlier for two-layer and larger models."

Bietti et al. 2023.
- §1: "the model first finds the right output associations from the current token and from uniform attention patterns, then the attention heads learn to focus on the correct key-value pairs."
- §5: "training key-query matrices does not lead to any learning unless W_(O)² is learned first". "The two rightmost plots suggest that the second layer is learned before the first, in the sense that W_(K)² is easier to learn when W_(K)¹ is frozen compared to the reverse, yet learning them together seems beneficial, possibly due to helpful feedback loops".

Singh et al. 2024, §4.2.
- "We start by clamping Step 1 (PT-attend), the previous token head attention pattern (an oft-used progress measure for IH formation). We train a network where one of the Layer 1 heads is clamped from the start of training to a perfect PT-attend pattern. We see the loss dynamics still exhibit a phase change (orange), with a similar profile".
- "Given these results, we believe the phase change is primarily determined by three interacting subcircuits: Subcircuit A: Layer 1 Attending to previous token and copying it forward. ... Subcircuit B: IH QK Match ... Subcircuit C: Copy".

Tigges et al. 2024.
- §1: "although such components may be implemented by different attention heads over time, the overarching algorithm that they implement remains."
- §2.3: "Each model in the Pythia suite has 154 checkpoints"; footnote: "We exclude OLMo from our analysis due to missing checkpoints at the time of writing."
- §3.2: "the name-mover heads emerge at similar timesteps (2 - 8 × 10⁹ tokens) across models, with a very high strength, during or just before IOI behavior appears."

Ge et al. 2025.
- §4.1: "most features undergo drastic directional shifts around step 1,000, rendering pre- and post-step 1,000 directions nearly orthogonal".
- §4.3: "previous token features arise early (around steps 1,000–5,000), while induction and context-sensitive features appear later and over a wider range (mostly steps 10,000–100,000). This suggests a general emergence hierarchy, from previous token to induction to context-sensitive features, which aligns with their increasing complexity."

Stecher et al. 2026.
- §1: "A feature’s life history tracks two properties across training: what it responds to (its firing identity) and how it influences predictions (its decoder direction). These calibrate on very different timescales: firing identity stabilises early, anchored to training data that is fixed from the start; decoder direction continues to be worked out across the bulk of training."
- §3.3: "Firing identity is largely settled at step 1k while decoder direction has barely begun to calibrate".

Y. Xu et al. 2024, §1: feature directions "undergo significant, three-phase adjustments. Counter-intuitively, this drift persists even after features are semantically “formed”, with full stabilization only occurring late in training". §3: "Token-level features are typically present from initial checkpoints, while concept-level features emerge more gradually."

Bayazit et al. 2025, §1: "This architecture-agnostic framework—validated on Pythia, BLOOM, and OLMo—scales easily to billion-parameter models."

Xu 2026 (2606.02378), abstract: "(F2) The whole-model BOS-attractor fraction follows three distinct emergence shapes — a gradual ramp in Pythia 1B (Pile, dense), a sharp phase transition in OLMo 1B (DCLM, dense, jumping from 7% to 70% between adjacent checkpoints) ... (F3) In DCLM models, induction-circuit formation precedes BOS-attractor formation by 10–20× in tokens (OLMo: induction at 23B, BOS-50% at 264B".

Dong 2026 (2607.27281).
- Abstract: "A capability appears in a language model when the last parts of its circuit align in one stochastic attempt, and getting all but one right is worth nothing."
- §10: "Circuit stages with independent utility — parts that carry their own gradient signal — form first and fast: the mechanism precedes the behavior in 15/15 model–task pairs (§6)".

Formation of the extreme units themselves.
- Kovaleva et al. 2021 §5.2: "both scaling factors and biases begin to diverge from their initialization values quite early (after approximately 50k steps) in the training process."
- Puccetti et al. 2022 §5.1: "the impact of outliers on the model grows up steadily until step 10⁶."
- Gallego-Feliciano et al. 2025, Results: "Massive activations are learned throughout training, as they are not present at model initialization". "Log increase: Middle layers follow a smooth logarithmic climb with no apparent peak during the training window." "Early peak: Shallow and deep layers exhibit a rapid rise, reach a clear maximum early in training, then decay toward an asymptote."
- Gu et al. 2024 §4: "attention sink emerges after certain optimization steps, e.g., between 1k and 2k steps. With the progression of pre-training, attention sink becomes more obvious."

### What (c) means

Tracking features, heads and circuits over checkpoints is an established method; Pythia is the usual model, and OLMo 1B/7B appear in Bayazit 2025, Xu 2026 (2606.02378), Dong 2026 and Hakimi 2025. SPEC4 Part A asks a narrower question: for one MLP neuron P whose activation reaches a new region, at the checkpoint before, are J's driver neurons already active on J's contexts (inputs present), and are P's input rows already aligned with them (reading present). No paper opened measures this for MLP neurons, at the level of driver activity against reading weights, in a 7B model. The nearest results come from induction heads and point in different directions:
- Bietti 2023 (toy model): the reading side comes first ("top-down"); this resembles H_arrive's order (reading before inputs).
- Olsson 2022 smeared key: giving the downstream head its input by construction makes the circuit form earlier; this fits inputs being the limiting step.
- Ge 2025: upstream, simpler features appear before the features that compose them.
- Dong 2026: parts with their own gradient signal form first, and the last parts align together.
- Singh 2024: upstream and downstream subcircuits co-evolve, and a perfect upstream head from step 0 still leaves a sudden change; this resembles H_both or H_gate more than either single-order hypothesis.
- Stecher 2026: within one SAE feature, what it responds to settles before what it writes. That is a feature's input against its own output, not P's input rows against its upstream drivers.

On the extreme units over training: residual massive activations in middle layers keep growing through training in Pythia (Gallego-Feliciano 2025), LayerNorm outlier effects grow to 10⁶ steps in BERT (Puccetti 2022), and in OLMo 1B BOS-attractor heads form at about 264B tokens, an order of magnitude after induction heads (Xu 2026). This is consistent in direction with §0's table, where the high-background term is larger at T_15 than at birth. None of these measures MLP neurons ranked by background mean.

## What this means for SPEC4 §13

The high-background set is partly a known object. Its extreme top is very likely the published super-activation neuron set (Yu et al. 2024 "super weights / super activations"; Oh et al. 2024 "massive weights"; An et al. 2025 "down-projection-input outliers"; S. Li et al. 2026 "super neurons"), which is one to a few MLP intermediate neurons in an early layer that fire on the first token and on delimiters and feed the residual-stream "massive activations" of Sun et al. 2024. The full 1% set, ranked by background mean magnitude, is not a published object; the closest published rule is "keystone neurons" (Ji et al. 2026: top mean |activation| across prompts, under 0.2% of channels, high mean and low variation). The note should use those names and say which members of B_t are the early-layer, first-token units and which are not. I found no publication of the effect itself: no paper reports that attribution-ranked sets, foreign-set controls or random-pair nulls under mean replacement read high because they contain such units, and none recommends excluding or matching on them. The nearest published pieces are Ji et al. §3.3 (mean replacement of keystone neurons collapses the model), Stolfo et al. §3.2 (a mean-ablation effect that runs through a LayerNorm scale and is missed by direct attribution, with a control that freezes the scale), and Sun et al. §3 (mean replacement of massive activations at their own positions changes nothing). So the method note of §13 would be a new report on this model, not a confirmation of a published hub effect; it should cite those three as the closest prior results and Timkey and van Schijndel 2021 for the general case of a few dimensions dominating a measure. Two checks follow from the literature and cost no forward: whether UNITE's 200 background positions include position 0 or delimiter tokens (S. Sun et al. §3.1.3 report that more than 98% of tokens become spike tokens at position 0, which would inflate ā for the early-layer units), and whether the generic fall runs through `post_feedforward_layernorm`'s scale s_l, which mean-replacing a large-ā neuron changes for every neuron of its layer (inference from the repo's attribution formula and Stolfo et al. §3.2; testable by holding s_l at its clean value during the replacement). For births, the nearest prior work is the induction-head formation literature (Olsson 2022; Bietti 2023; Singh 2024), checkpoint studies of features and circuits in Pythia and OLMo (Tigges 2024; Ge 2025; Stecher 2026; Xu 2026; Dong 2026), and none of it measures, for an MLP neuron in a 7B model, whether the drivers' activity or the neuron's reading weights are in place first; Part A's question is open, and the toy-model results disagree on the order.

## Queries

All run with WebSearch, standard mode unless marked.

1. "massive activations" large language models Sun 2024
2. "super weight" "super activation" large language models Yu 2024
3. "massive activations" ablation confound mean ablation interpretability
4. attention sinks streaming language models Xiao 2023 initial tokens
5. "outlier dimensions" transformers frequency Puccetti 2022
6. "rogue dimensions" Timkey van Schijndel 2021 "BERT busters" Kovaleva outlier
7. "emergent outlier features" LLM.int8 Dettmers 2022 feature dimensions
8. "outlier neurons" MLP large language model ablation baseline
9. "super activations" mean ablation interpretability circuit
10. "attribution patching" "massive activations"
11. universal neurons GPT2 "attention deactivation" neurons entropy neurons high norm
12. feature formation during pretraining checkpoints sparse autoencoder crosscoder evolution
13. circuit emergence training dynamics Pythia checkpoints "consistent across training and scale"
14. neuron specialization over training language model checkpoints individual neurons emerge
15. OLMo checkpoints interpretability training dynamics features neurons
16. when do induction heads form Olsson 2022 phase change previous token head forms first
17. "Birth of a Transformer" memory viewpoint induction head learned top-down order weights
18. feature birth training checkpoints downstream neuron reads upstream feature before or after it forms "learning order" layers transformer
19. "Pythia" checkpoints interpretability feature emergence sparse autoencoders across training steps
20. massive activations pitfall mechanistic interpretability attribution patching ablation exclude outlier dimensions (extended mode)
21. "mean ablation" neurons high mean activation nonspecific effect downstream control confound language model
22. "attention sink" confound "activation patching" OR "circuit discovery" first token heads excluded
23. "activation times gradient" attribution biased toward high-magnitude activations neurons language model
24. OLMo massive activations outlier neurons first token OLMo-2 OLMo 3 super weight
25. "dense latents" OR "high-frequency features" dominate attribution graph circuit tracing transcoder confound
26. "bias neurons" OR "constant neurons" OR "always-on neurons" transformer MLP high mean activation interpretability
27. sparse autoencoder training exclude BOS token activations large norm Gemma Scope
28. neuron attribution "activation magnitude" confound random control matched on activation interpretability ablation "activation-matched"
29. "massive activations" interpretability "steering" OR "probing" OR "attribution" confound excluded first token mean activation contaminated
30. mean ablation reference distribution includes first token position massive activation mean dominated by BOS interpretability
31. Olmo 3 technical report arXiv architecture QK-norm reordered norm Olmo-3-1025-7B
