# Literature kill-search: four measurements on "Neural Networks Are Already Clean"

Date: 2026-10-31. No models were run. Nothing here supports the ideas; it records who got there first and what argues against them.

## Verdicts

| item | verdict | one line |
|---|---|---|
| M1 per-job ablation, downstream cosine | PARTLY TAKEN | Done on SAE features with a logit readout (arXiv 2607.24645). Not found on raw MLP neurons, not split by job, no later-layer readout, no floor or ceiling of your kind. |
| M2 reader gain predicts single-neuron ablation cost | PARTLY TAKEN | Done on CNN filters (1611.06440) and transcoder features (Ameisen 2025). A static read-row times write-column statistic exists (2610.02173) but predicts coupling, not ablation cost. The LM single-neuron contest against activation energy was not found. |
| M3 sparse versus tail at matched mass, neuron basis | PARTLY TAKEN | A matched Frobenius rollback exists in the coordinate and singular bases (2605.20296 App. I.3). No largest-versus-smallest arm and no neuron basis. A gate/up/down split exists for a gained behaviour (2604.13694), not for a lost one. |
| M3 block-swap curve | SCOOPED on encoders, open on decoder LMs | A last-k sweep with Wikitext-2 perplexity was published in 2020 for BERT-large (2006.04884), then RoBERTa-base and BERT-base-cased (2010.02616). On decoder LMs only first/middle/last 20% swaps were found (2604.11838 v2). |
| M4 upstream overlap at a neuron's new group | TAKEN on a small GeLU model, open on SwiGLU (corrected 2026-10-31; this search missed it) | recgen-checkpoints (Eliwat, 2026-10-18) measures upstream driver overlap between a neuron's facets at formation on Pythia-410m layer 12. The first half (new contexts versus old, no attribution) exists on TinyStories models (AMX07) and, also missed, on Pythia: neuron-lineage (Xu), neuron-evolution (Gao, Zhang, Chen), clean-nets (dongerbot). See `research_notes/Recent independent AI research projects/checkpoint_priority_check.md`. Upstream attribution clusters exist on finished models only (the essay). The essay says it has no LM checkpoints to test this. |
| Co-occurrence of a neuron's unrelated jobs | NOT FOUND | No test on a real LM. Theory is stated in several places and contested; the closest observation is on a crushed InceptionV1 layer (Gorton). |

Largest remaining risk: the Goodfire companion paper. It is not on the web as of this search. Line 373 of the essay says of offshoot importance, "There's a lot more detail in the other paper." It could take M1 or M4.

## How to read the "read level" column

- **FULL**: the page was fetched with WebFetch, which answers through a small summarizer model reading up to 100,000 characters per call. I note where a page was only partly covered. Numbers and quotes marked FULL have not been checked by eye. Re-read them at source before citing.
- **DIRECT**: raw text or JSON read by me with curl (essay lines, Toy Models section, Goodfire report data).
- **REPO**: read for this claim in an earlier repo record (`checks/literature_W5.md`, `LIT.md`, `LIT_steering.md`, `CHECKS.md`); not re-read here.
- **ABSTRACT**: abstract only.
- **SNIPPET**: a search-result summary only. Not quotable.

---

## M1. Zero one neuron per job group, compare the downstream effect vectors

**Verdict: PARTLY TAKEN.** The question "does one unit have one downstream effect across its contexts" was asked for SAE features three months ago, with a negative answer. Not found for raw MLP neurons.

| id | model | what was measured | numbers | read level | left open |
|---|---|---|---|---|---|
| **2607.24645** Hoang, Chatterjee, Chakraborty, Gurevych, Dutta, "The Downstream Geometry of Feature Effects" (27 Jul 2026) | Gemma-2-2B, residual SAEs post-layer-12, 65k features (ReLU, TopK, Matryoshka) | Zeroes a feature's code at natural activation in each active context; reads the final-position logit change; context-by-context cosine kernel; classes each feature's set of effects (directed ray, axis, mixture, k-dim span, unresolved, undefined). Capped at 64 contexts; at least 8 required. Causal check uses 20 random control sets matched on prevalence and magnitude. | Share of eligible value-like features that are directed rays: 0.06% (ReLU, n=7,715), 1.2% (TopK, n=1,167), 0.34% (Matryoshka, n=1,750). Undefined: 61.7%, 37.8%, 43.4%. Unresolved: 24.1%, 23.7%, 25.8%. Pointer-like: 239 selected, 159 undefined; of 80 mapped, 74 unresolved, 3 rays, 3 global 2D. Quote: "consistent one-dimensional effects are rare: few features behave like reusable directions." Quote: "downstream feature effects are substantially more context-dependent than a single-vector interpretation suggests." | FULL, 130k of 150k characters | Raw neurons (not tested). Groups defined by job (it clusters effects, not firings; no formal between-group comparison). Later-layer readout ("Applying FEGA at successive layers could reveal..."). No chance baseline for the cosine statistics, no positive control, no shuffle, no random-direction null, no split-half ceiling found in the text read. |
| **Goodfire public neuron reports** (1,000 reports at `already-clean.goodfire.com/neuron-scientist/<id>/`; Qwen3-32B, Qwen3.6-35B-A3B), plus essay lines 373, 375, 809 | Qwen3-32B dense (I sampled 14 reports) | Each report embeds `ablation.rows`: zero ablation per row, tagged `ladder:<name>`, `corpus:top/bottom`, or `group:<name>`, with KL, KL of 3 random same-layer neurons, top-6 tokens before and after, top-5 gains and losses. Also `clusters` (5 to 7 named jobs with share), `routes` (2 to 9 upstream attribution bundles), `family.downstream` (readers with weights), `logit_effect`. | Sample of 14: 63 to 76 rows per neuron. Median KL 0.00048 to 0.086; median control KL 3.8e-5 to 6.6e-4. L54/N16863 (read separately, not in the sample): median KL 0.00245 vs 8.5e-6 (n=72); leap-slot group KL 1.69; negative-pole rows KL at most 0.09. L33/N13890: 0.00088 vs 0.00066, close to its control. Essay line 375: offshoots are "both rarer and less important in their own context than the main activation is in its." | DIRECT (14 reports); essay DIRECT | Magnitude per group exists; a between-group direction comparison was not found. I searched the text sections of the 14 reports for cosine and "same/different effect" phrases. Hits in the 2 reports I inspected were corpus text, not comparisons; hits in the other reports were not inspected. Effect vectors stored are only top-5 token lists, at the neuron's peak position, next-token only. |
| 2604.06005 "Disentangling MLP Neuron Weights in Vocabulary Space" | Llama-3.1-8B-Instruct L18, L22; Gemma-2-2B-it L4, L18; 100 neurons per layer | Rotates w_gate and w_out into channels. Input-side channels are "selectively activated by different inputs"; states "output-side channels all contribute simultaneously when the neuron fires." | Patchscopes token-fraction change, self vs cross channel: −87 to −90% vs +14 to +24%. | FULL, 100k of 176k | No natural-activation downstream comparison by firing group. |
| 2402.15055 Neo, Cohen, Barez (EMNLP 2024) | GPT-2 Small/Medium/Large, Pythia 160M, 1.4B | Different heads activate one next-token neuron for different senses (number one vs passport number). Head ablation lowers the token's probability more where the head is active. | KS p 2.09e-23 (GPT-2 Large). Effects "relatively small." Explanation score 0.575 vs random neurons 0.558. | FULL | Upstream side only. The neuron itself is not ablated per context, and effect vectors are not compared. |
| 2609.18612 Gerstner, AlQuabeh, Inui, Schütze, "Weakening Neurons" | OLMo-7B, Llama-3.2-3B ablations; 12 GLU models weights | Conditional ablation split by sign of x_gate and x_in, class of 526 neurons vs random same-layer | Quadrants with x_in < 0 account for much of the entropy sharpening. | FULL, 100k of 207k | Sign regime, not job. Class level, not per neuron. |
| 2502.06809 NeuronLens | Llama-3.2-3B, BERT, GPT-2 | Masks a neuron only inside a concept's activation band | Llama AG-News general perplexity: 12.757 whole-neuron vs 8.022 band masking, base 7.007 | FULL, 100k of 168k | Accuracy per concept only; no logit or downstream direction comparison. |
| 2510.14936 Circuit Insights (CircuitLens) | Gemma-2-2B transcoders | Clusters a feature's activations by upstream attribution sets (Jaccard, DBSCAN) | Clusters per feature 1.05 (L0), 4.5 (L7), 2.8 (L12), 2.95 (L21). "Faithfulness is low across layers and methods." | FULL, 100k of 118k | Per-cluster downstream intervention not reported. Transcoder features, not neurons. |
| 2610.24521 Shabalin, Piotrowski (17 Oct 2026) | Gemma 3 1B to 27B, others | Neuron features in transcoders; a neuron's broader activations form sub-clusters | Late-layer neuron features 58% to 83% of activations | FULL, 100k of 254k; App. R not read | States the cluster link is not established; no per-cluster ablation. |
| 2310.02207 Gurnee, Tegmark App. B | Llama-2-7b, 4 neurons | Zero one neuron; lists top-10 contexts by loss increase | L20.7573 top 2.107 | FULL | Loss only; no vector comparison. |
| 2411.08166 Neuron embeddings | GPT2-small | Clusters a neuron's dataset examples (6 clusters for one L7 neuron) | Intra-cluster distance 0.31 to 0.21 | FULL | No ablation per cluster. |
| transluce.org/neuron-circuits (arXiv 2601.22594 per CHECKS) | Llama 3.1 8B | Steers clusters of neurons on tasks; RelP attribution | Texas circuit 23 neurons, six clusters | FULL, 100k of 115k | Does not analyze polysemanticity; no per-job ablation. |

**Reasons M1 may not work**

1. *The ceiling may sit on the floor.* FEGA found directed rays in at most 1.2% of eligible features. If a single job's split-half cosine is low on raw neurons too, the kill condition has no room to fire. Inference from SAE data; check on control data first.
2. *Single-neuron effects are small.* Ulto85 reports per-neuron KL of about 1e-6 to 1e-5 nats and says no numerical-noise control was run. Gao's post (footnote 6) says individual neuron effects are very small. Evidence Press medians are 0.000264 (weak rows) and 0.000582 (strong rows). In my 14-report sample one neuron was at about 1.3 times its control. Cosines of vectors at this scale need a noise check.
3. *The direct path is the same vector by construction.* Zeroing writes −a times W_down[:,i] in every context, so any between-group difference comes through later layers or the softmax. 2604.06005 states this for the output side. Your floor is built to catch this; it may sit high at next-layer readout. Inference.
4. *Word-form confound.* 2604.00443 (nine models, FULL): about 57% of activating input pairs for flagged neurons share a word form (polysemous inputs only). Groups split by context may be split by token.
5. *Self-repair.* 2610.02173 reports 52 of 68 downstream directions as standing counterweights, so a zeroing effect mixes the neuron's write with the response of its readers.

---

## M2. Reader gain predicts single-neuron ablation cost better than activation energy

**Verdict: PARTLY TAKEN.** The contest of activation against weight and gradient criteria is old on CNNs and exists on transcoder features. The LM raw-neuron version, on general text, with next-layer gate and value rows, was not found.

| id | model | what was measured | numbers | read level | left open |
|---|---|---|---|---|---|
| **1611.06440** Molchanov, Tyree, Karras, Aila, Kautz 2016/17, Table 1 | VGG-16 fine-tuned on Birds-200, per-layer ranking | Spearman of each criterion against oracle loss change on removing one feature map | Weight 0.27; activation mean 0.56; activation s.d. 0.57; APoZ 0.35; mutual information 0.28; OBD 0.59; Taylor 0.73 | FULL | CNN. Weights are the filter's own kernel, not the next layer's read. |
| 1906.10771 Molchanov et al. 2019 | ResNets, DenseNets, ImageNet | Taylor vs oracle | Greater than 93% (search summary) | SNIPPET | Same as above. |
| **Ameisen et al. 2025, Circuit Tracing**, "Validating Node-to-Logit Influence" | Transcoder features in Anthropic's graphs | Log-log Pearson of ablation KL against initial activation, direct logit edge weight, and influence | "node influence is most predictive of ablation effect, followed by direct edge weights." Values in a figure only. Feature pairs: Spearman 0.72, averaged over 20 prompts. | FULL, 200k of 207k | Features, not neurons. Prompt-specific, not static. |
| **2610.02173** Ahmad, Seth, Sankarapu, "Every Ablation Is a Dose" (1 Oct 2026) | Llama-3-8B-Instruct, Gemma-2-9B-it, Qwen2.5-7B-Instruct, Mistral-7B-Instruct; MLP neurons among four bases | Static wiring statistic: cosine between a core's write vector and a downstream direction's read rows, z-scored against 2,000 random readers. Correlated with that direction's coupling slope to the core. | Spearman 0.55 to 0.82 per family, pooled 0.73 (n=81); with clean effect 0.68 to 0.86. | FULL, 100k of 111k | Closest published read-row times write-vector statistic. Predicts a reader's coupling to one certified core on a factual-verdict task. Not a neuron's own ablation cost across neurons. No activation-energy baseline. |
| 2412.18053 Zhao et al., Neuron Empirical Gradient | BERT, Llama2-7B and 70B, Llama3.1-8B, Llama3.2-3B, Qwen2.5-7B | Slope of correct-token probability in one neuron's activation shift; estimate from gradient | Linear within ±2 for 96.59% (Llama2-7B), 65.49% (Qwen2.5-7B). |gradient| vs |slope| r 0.961. | FULL, 100k of 138k | Single-token factual prompts. "does not directly test" activation size against effect. No ablation cost on general text. |
| 2403.00745 Kramár et al., AtP* | Pythia 410M to 12B, NeuronNodes | Gradient estimate vs activation patching by rank | No correlation given for single neurons. "we do not present evidence about how closely the estimated effect magnitudes ... match the ground truth." False negatives from cancellation. | FULL, 100k of 188k | Task-pair prompts. No static or activation baseline. |
| 2605.24846 Ji et al., Keystone neurons | Qwen, Gemma, Llama, DeepSeek, Mixtral, 0.5B to 30B | Set picked by absolute activation across 4 prompts, vs random, vs high-norm control | Llama-3.1-8B-Instruct: 0.0072% of neurons off, C4 perplexity 11.78 to 522. Qwen2.5-7B-Instruct MATH500: 0.108 for high-norm off vs 0 for keystone off. | FULL | Set level. Evidence that activation beats weight norm at the top tail. |
| 2604.08881 Shi et al. | Llama-3.2-11B-Vision, LLaVA-OneVision, Qwen3-VL-8B | Score: norm of mean activation times W_down column, used to pick safety neurons | Masking ASR 30.71 to 51.23; random 26.11. | FULL, 100k of 119k | Does not isolate the W_down term, so no contest against activation alone. |
| 2512.00918 CAN | LLaVA-1.5, InstructBLIP | Activation plus gradient score | LLaVA collapses with 5 gate and 4 down neurons at activation-only weighting; InstructBLIP needs gradients | FULL | No output weights; no correlation across neurons. |
| 2505.17936, 2609.18612 Gerstner et al. | 12 GLU models | Weight cosine classes; weakening neurons (cos(w_in, w_out) near −1) have the largest set-level ablation effect vs random same-layer | Correlation of the cosine with gate-open frequency −0.54 to −0.91 | FULL, 100k of 110k and 207k | Own read and write of one neuron. "Later-layer reading" is not analysed. No activation-size comparison. |
| 2505.12822 Rare Token Neurons | Pythia-70M, 410M; GPT-2 | Per-neuron mean ablation on rare tokens, final layer only | Plateau 1.7% of neurons, power law about 10%, decay 87.4% | FULL | No predictor tested. |
| 2406.16254 Stolfo et al. | GPT-2, Pythia, others | Entropy neurons: high weight norm, little logit composition, large effect through LayerNorm | See W5 | REPO | A norm or W_U statistic misses this path. |
| qwen-neuron-lab (README) | Qwen3.5-4B, 4-bit | Virtual weights among 294,860 neurons; cuts predicted wires | Hunt 15: cutting predicted wires lowers the self slightly; Hunt 16: predicted wire no better than random on 20 selves | FULL (README) | Steering-pinned neurons; not an ablation-cost prediction. |
| "An Attempt at Top-down Interpretability" (Briggs, LessWrong 2026-10-24) | Gemma-4-31B-base | "Read gain" of residual coordinates from the pre-MLP RMSNorm diagonal | Quiet coordinates have high read gain; keeping them plus norm coordinates costs about 13 mnats at H22 | FULL | Residual coordinates, not neurons. |

**Reasons M2 may not work**

1. In the one published contest with a static weight criterion, weight was the worst listed (0.27) and activation beat it (0.56). Reader gain alone could lose. Reader gain times activation is close to the Taylor or AtP estimate, which is published (0.73 on the CNN). A win for the product would be a relabel unless it beats those.
2. Keystone neurons show activation magnitude alone selects a collapse set, with a weight-norm control doing less.
3. Stolfo's entropy neurons act through the final LayerNorm, so a statistic built from next-layer rows or W_U misses them. Gao's post and Ulto85 both say single-neuron effects are at a very small scale.
4. Cancellation: AtP* reports false negatives where positive and negative effects offset. A sum over reader weights has the same exposure. Inference.

---

## M3. Fine-tuning forgetting in the neuron basis

**Verdict: PARTLY TAKEN. Block-swap sub-part: SCOOPED on encoders.**

**Your direct question.** No paper read does the sparse-versus-tail contrast at matched mass in the neuron basis. The closest is App. I.3 of 2605.20296, in the coordinate and singular bases. It has no arm that restores the largest entries while keeping the smallest. On input versus output: 2604.13694 splits gate, up and down for restoring a gained behaviour; 2510.08564 splits them at training time; 2605.20296 has a gate_up mask and no down-only arm. None splits them for restoring a lost ability from the parent.

| id | model | restored object | sparse vs tail at matched mass? | input vs output split? | plain-text score? | numbers | read level |
|---|---|---|---|---|---|---|---|
| **2605.20296** Abro, Tahir, Spectral Unforgetting (19 May 2026) | Qwen3.5-4B, Llama-3.2-3B, 7 tasks | Delta truncated in singular values (DG-Hard) | **Nearest.** App. I.3 Part B: matched Frobenius rollback r=0.5, TIES (keep top-k \|Δ\|, roll back small) vs WiSE-FT (uniform) vs DARE-Linear (random) vs DG-Hard. No bottom-k arm. Realized r: DARE-Linear 0.354; DG-Hard 0.427 on Llama. | Partial. App. I.2 masks: ALL, mlp_only, attn_only, gate_up. No down-only. App. I.1 noise share: up 0.93, gate 0.93, down 0.55. | No perplexity. Benchmarks. | Qwen+Winogrande at r=0.5, WiSE / TIES / DARE-L / DG-Hard: MMLU 72.6 / 65.0 / 64.8 / 79.8; HellaSwag 60.9 / 47.3 / 47.3 / 87.1; Combined 67.5 / 21.3 / 22.0 / 81.5. Llama+MedQA Combined 72.8 / 47.4 / 42.5 / 90.4. Masks on Qwen, Combined: ALL 72.6, mlp_only 73.7, attn_only 0.0, gate_up 67.4. Two (model, task) pairs only. | FULL |
| **2604.13694** Sun et al., Weight Patching (Apr 2026) | Llama-3.2-3B, 3.1-8B, 2-13B | Base model plus one neuron's tuned gate, up, down slices | No. Top-k and top-5% vs activation-patching picks. A random baseline appears in a figure only. | **Yes**, for a gained behaviour: "down-only localization is markedly weaker"; "restoration is strongest when gate and up are combined, with up alone outperforming gate alone." | No. IFEval, gained instruction following. | Fig. 10 values not in text. | FULL, 220k of 273k |
| **2510.08564** Zhu et al., "How To Teach Large Multimodal Models New Skills?" | LLaVA-OneVision, others | Nothing restored; training-time freeze | No | **Yes**, at training time. Held-out forgetting: full MLP −15.7, MLP (Gate&Up) −2.1, with target learning +31.1 vs +30.5. | No | LLM −23.3, SA Proj. −0.6. Numeric-token bias vs forgetting Spearman 0.84. App. 0.E.2: "The last 4–5 transformer layers account for the vast majority of the shift." | FULL |
| 2505.16703 Locate-then-Merge | Llama3-8B and Mistral-7B into MLLMs | Keep top M% changed neurons' tuned delta; rest sparsified to K% | No. Names the hypothesis (small changes erode, large changes carry the skill) with no tail arm and no mass match. | No (neuron = up row + gate row + down column together) | Exact-match benchmarks, no perplexity | Llama3 language: base 62.91, tuned 57.14, Neu-P-TaskA 61.89. Mistral: 56.89, 55.40, 57.80. | FULL |
| 2402.12048 Model Tailor | InstructBLIP, LLaVA-1.5 | Non-masked parameters revert to parent; mask keeps ρ=10% | No | No | H-score | LLaVA-1.5 Flickr30k H: fine-tune 63.40, ours 66.94 | FULL |
| 2406.14144 Chen et al., safety neurons | Llama2-7B, Mistral-7B, Gemma-7B, Qwen2.5-3B | Activation patching (not weights) of top 5% by change score | Rank contrast: App. C.3 consecutive 5% blocks, effect "rapidly diminished" as score falls. No mass match. | No | Wikitext-2 perplexity as collateral only | Over 90% of DPO safety recovered | FULL, 100k of 125k |
| 2410.17146 LiNeS | CLIP, T5, LLaMA-2 7B | Delta scaled linearly with depth | No | No | No | CLIP control 48.3 pre, 38.0 tuned, 48.0 LiNeS; target 90.3 | FULL, 100k of 140k |
| 2603.08647 Adila et al., Grow | Gemma3-1B, Gemma-4B | Grows the MLP; old weights frozen | No | Variants differ; relies on prior work | WinoGrande | Text gives no main-figure numbers | FULL |
| 2605.24846 Keystone-only tuning | Llama-3.1-8B-Instruct | Training restricted to keystone neurons | No | Unclear rows vs columns | C4 perplexity for ablation only | MATH500 base 49.60, full FT 31.40, keystone-only 51.20 | FULL |
| 2609.05913 Neuron-Guided FT | Llama-3.1-8B-Instruct, Qwen2.5-7B, Mistral-7B | Gradient mask, no restore | No | No | MMLU, BBH, TyDiQA average | Selection 7 to 15% of neurons | FULL, 100k of 129k |
| 2605.12290 Herring et al. | 8 base/instruct pairs | None | No | No | No | "Only 8–29% of individual neurons survive the transition from base to instruct." | FULL |
| 2601.18699 Imanov | Listed: Llama 4, DeepSeek-V3.1, GPT-5.1, Claude Opus 4.5, Gemini 2.5 Pro | Zeroes 20% most-disrupted heads; not restored from parent | No | No | Unnamed | 47% restored | FULL. **Repo status DO NOT CITE stands.** Single author; claims internal statistics from closed APIs; layer counts and statistics conflict within the text. |

**Block-swap**

| id | model | swap | score | numbers | read level | left open |
|---|---|---|---|---|---|---|
| **2006.04884** Mosbach, Andriushchenko, Klakow 2020/21, §4.1 | BERT-large on RTE, 3 failed and 3 successful runs | Top-k layers from parent, k = 0 to 24 | Masked-LM perplexity on WikiText-2 | Forgetting "only the top layers, often about 10 of 24" (summarizer wording); successful runs same pattern with smaller increase. Figure only. | FULL | Encoder with MLM head. |
| **2010.02616** Mosbach, Khokhlova, Hedderich, Klakow 2020, §5.2, Fig. 4c,d | RoBERTa-base, BERT-base-cased on CoLA, SST-2 | "a number of last layers of the fine-tuned encoder are replaced" | Same | "the changes that lead to an increase in perplexity happen in the last layers." Figure only. No first-layer arm. | FULL | Same. |
| **2604.11838 v2** Zhao et al. 2026, §4.3, Fig. 6 | OLMo2-13B named; Mistral-7B, OLMo2 pairs elsewhere | Base↔SFT, both directions, first / middle / last 20% | MMLU, GSM8K, WikiText, HumanEval, MT-Bench, ToxiGen | OLMo2-13B MMLU: first 20% −0.001, last 20% −0.002, middle +0.003. No error bars. WikiText values only in Fig. 6, which I could not read. | FULL | No last-k sweep. Instruct tuning has little forgetting to recover. |
| 2602.06665 Zhang, Wang, Soh (6 Feb 2026) | Llama-3.1-8B, Qwen-2.5-7B, Gemma-2-9B | Contiguous interval to pre-trained; one SLR-Early and one SLR-Late arm per model | Diversity, judge quality, pass@k. No plain-text perplexity. | Llama open-ended QA, coverage-n: post 0.204, SLR 0.461, SLR-Late 0.274, SLR-Early 0.201. "restoring an arbitrary block can be ineffective" | FULL | Not scored on plain text; lists neuron-level as future work. |
| 2506.20746 Nief et al., Dynamic Weight Grafting | Llama 3.2 1B, Pythia 2.8B, GPT-2 XL, Gemma | Position and component grafts; "final quarter" | Relation completion, top-5 | Plain text not scored. | FULL, 100k of 123k | A gained fact, not a lost ability. |
| 2605.16234 Garcia, "No Free Swap" | Not determined | Layer swap with a Swap-KL distance | Not determined | Not read | Title and headings only | PDF unreadable through WebFetch. |

**Reasons M3 may not work**

1. At matched Frobenius mass in the coordinate basis, TIES (rolls back the small entries) did worse than uniform shrink on MMLU (65.0 vs 72.6) and on HellaSwag (47.3 vs 60.9). A simple "the tail erodes" reading has a published result against it in that basis, on one model and task. Inference from App. I.3.
2. Two published results point in opposite directions on the same split: the gained behaviour is carried by gate and up (2604.13694), while forgetting tracks training the down projection (2510.08564). The second is at training time on a multimodal model. An input-versus-output contrast may need both readouts to mean anything.
3. No room when forgetting is mild. 2604.11838 swaps move MMLU by at most 0.003. 2605.20296 calls its mild Llama case a negative result because the masks cluster. qwen-neuron-lab reports chat training left neurons at a median 99.7% alignment.
4. Matching mass is not automatic. 2605.20296 targeted r=0.5 and realized 0.354 for its random arm and 0.427 for DG-Hard on Llama.
5. If forgetting is largely an output-distribution shift (2510.08564), a last-layer restore may fix a bias, and neuron-level sparsity may then say little about stored ability. Inference.

---

## M4. Upstream attribution at the checkpoint where a neuron gains a new group

**Verdict: TAKEN on a small GeLU model, open on SwiGLU (corrected 2026-10-31).** This section first said no study computes upstream attribution for a new firing group across checkpoints on any LM. That was wrong: recgen-checkpoints (Eliwat) does so on Pythia-410m layer 12, for facets defined by final-checkpoint examples. The table below also misses three Pythia projects that date new jobs without inputs. All are in `research_notes/Recent independent AI research projects/checkpoint_priority_check.md`.

| id | model | what was measured | numbers | read level | left open |
|---|---|---|---|---|---|
| **AMX07 already-clean-replication, Exp. 3** | Self-trained 4-layer TinyStories, 10 checkpoints, 5k to 50k | Top-30 contexts per neuron per checkpoint. New contexts vs own previous contexts by TF-IDF of 24 tokens; nulls are another neuron and random. | L0 / L1 / L2 / L3: entrant vs own 0.38 / 0.27 / 0.22 / 0.20; entrant vs other 0.07 / 0.08 / 0.11 / 0.12; entrants below other-neuron median 24 / 23 / 20 / 23% (50% if unrelated). Overlap 5k vs 50k 0.23 / 0.10 / 0.07 / 0.05. | FULL (README) | No attribution. TF-IDF, not semantic. First checkpoint at 5k. Small model. |
| **Essay lines 147, 399, 805, 817, 821, and `routes` in the reports** | Qwen3-32B (finished); ConvNeXt, InceptionV1 (growth) | Clusters attribution flowing into a neuron into bundles and runs a blind maximum per bundle. Line 147: a planetary-geology neuron's code offshoot "arrives by its own route." | Line 817: "for something like a huge language model we don't have the checkpoints to watch it happen. Testing this rigorously across a whole model isn't our priority right now." No checkpoint numbers. | DIRECT | Finished model only for LMs. Companion paper may add. |
| 2311.00863 Quirke et al. | Pythia-70M, 229 German neurons, focal L3N669 | F1, trigram loss, ablation over checkpoints | F1 0.9 by checkpoint 13, 0.97 at 30. Ablation loss increase 0.4% at checkpoint 20, over 10% at 100. "the model first learned the trigram without utilizing the context neuron." | FULL | One neuron. Upstream groups not compared. |
| 2601.08383 | OLMo-7B, OLMoE-1B-7B | Top-1% neuron overlap by importance across checkpoints | OLMo Jaccard peaks 10.2% near 70K, 4.9% by 600K. | FULL; W5 partial | Importance on 906 facts. No firing groups, no upstream. |
| 2509.05291 Bayazit, Mueller, Bosselut | Pythia-1B, OLMo-1B, BLOOM-1B | Crosscoder features, causal effect by checkpoint | Top-100 per Fig. 4 | FULL, 100k of 164k | Features, one layer. Circuit tracing listed as future work. |
| 2509.17196 Ge et al. | Pythia-160M, 6.9B | Crosscoder, 32 snapshots; attribution by task over snapshots | Complexity vs peak time r 0.309 | FULL, 100k of 136k | Features. No systematic new versus old attribution comparison. |
| 2506.21468 Takahashi et al. | Own 24-layer TopK model | One index tracked; "work" neuron across layers and checkpoints | Token entropy 6 to 7 vs about 9.3 baseline | FULL | One token, one neuron. No upstream. |
| 2610.21025; 2606.02378 | Pythia, OLMo | Unembedding crosscoder; attention heads | See W5 | REPO | "neuron" and "MLP" occur 0 times in each. |
| 2407.10827 Tigges et al. | Pythia 70M to 12B | Circuits across 300B tokens; components change, algorithm holds | | SNIPPET | Task circuits, not neuron groups. |
| 2508.00903 Nandan et al. | GPT-2 Small | Over 80% of universal neurons stay universal across checkpoints | | SNIPPET here; other claims REPO | Universality, not new groups. |
| 2312.03096 Lecomte et al. | Toy | Incidental polysemanticity from initialization | | ABSTRACT | No real-LM test found. |
| 2404.06453 PURE, Dreyer et al. | Vision, finished models | K-means on upstream attributions splits a neuron into virtual neurons | | SNIPPET | Method precedent for grouping by upstream circuit, not over training. |

**Reasons M4 may not work**

1. *Identity turnover.* OLMo top-1% Jaccard falls to 4.9% by 600K, and AMX07 context overlap at 50k vs 5k is 0.05 to 0.23. "Older groups" may be gone by the time a new one is detected.
2. *Upstream units change too.* Overlap must be computed within one checkpoint's upstream neurons. Inference.
3. *The essay's own example has low overlap.* An offshoot that "arrives by its own route" means low upstream overlap does not contradict recursive generalization on its own. The refuting observation needs care before any freeze.
4. *Corpus concentration.* Evidence Press finds 13,264 of 20,000 extreme examples (66%) in the liusida run come from one Books3 document. A "new group" can be a corpus artifact.
5. *Early checkpoints are hard to read.* Bayazit states this. 2605.13329 notes its own onset is bounded by how fluently early checkpoints generate (REPO).

---

## Co-occurrence: do a neuron's unrelated jobs co-occur less than chance?

**Verdict: NOT FOUND on a real LM.**

**The premise needs a correction.** Toy Models says (DIRECT): "The model ideally represents correlated features orthogonally, in separate tegum factors ... When that fails, it prefers ... positive interference between correlated features over negative interference. Finally, when there isn't enough space ... it will collapse them and represent their principal component." And: "when features are anti-correlated, models prefer to have them interfere, especially with negative interference." This is about interference between feature directions in a hidden layer, not about sharing a neuron. Correlated features are not simply kept apart in every regime.

| id | model | what was measured | numbers | read level | left open |
|---|---|---|---|---|---|
| Gurnee et al. 2305.01610 §5.1, App. A.6 | Pythia 70M to 6.9B | Polysemantic neurons on unrelated n-grams. "n-grams are mutually-exclusive binary features with respect to the current token." "Mutually exclusive features like n-grams are an extreme case where simultaneous interference can never occur." "'social security' cannot co-occur with 'prime factors'." | No co-occurrence statistic. | FULL, 100k of 143k | Theory and case studies only; token level. |
| Gorton blog, livgorton.com/already-clean-thoughts | Crushed InceptionV1 mixed3b, 10 channels | "Neighbouring orientations fire together. Distant orientations almost never do." Also: anti-correlated features are preferentially superposed in some regimes, correlated ones in others. Quotes Zoom In: "as long as cars and dogs don't co-occur." | 61.78% top-1 vs essay's 58.35%; recovery table by dimension | FULL | Vision, one layer. Not a count against chance. |
| 2603.09972 Prieto et al. (ICLR 2026) | Bag-of-words autoencoder on WikiText-103; 2-layer toy transformer | Correlated words help reconstruct each other ("December" and "Christmas"). 4,073 words in non-linear superposition, the most frequent 522 in linear superposition, at m=800. | R² 0.98 for months | FULL, 100k of 123k | "no analysis of neurons in a real language model" per summarizer; no shared-neuron count. |
| 2609.06862 Shi et al. (survey) | | "Features that rarely co-activate can share opposite directions with little realized interference." "The outcome depends on the feature law and training objective, rather than on correlation alone." | | FULL, 100k of 296k | Reports no measurement in the part read. |
| 2604.00443 Ait Hou, Hwa | Nine models | Word-form identity inflates overlap metrics | 57% of flagged pairs share a form; 18 to 36% of SAE features are sense-blind | FULL | No co-occurrence test against chance. |
| 2505.11611 Gong et al. | GPT-2 Small, Pythia-70M | Interference defined by direction cosine, not co-activation | | REPO, SNIPPET | No co-activation rate. |
| IRSI replication | Qwen3-32B | Planted packing: summed two random neurons | Labelers call 40% of 50/50 mixtures one-job, 21% after rebuild; distant-concept texts fire them 1 to 2% | FULL | Shows that test cannot see packing. Not co-occurrence. |
| Yan et al. bioRxiv 2026.05.02.722435 | Human hippocampus, podcast listening | Multiple tuning peaks, isotropic geometry, "interference minimization" | | ABSTRACT; full text blocked (HTTP 429, then error 1015) | A search summary claimed a co-occurrence statement; I could not confirm it. Do not use. |
| Evidence Press | | Proposes a training study varying "how often they occur together" | Not run | FULL | |
| Essay line 811 | | "packed into a neuron because of the co-occurrence statistics of the whole network" | No test | DIRECT | |

**Reasons the test may not discriminate**

1. Theory does not give a single prediction (Gorton, Prieto, the 2609.06862 survey). If the expected sign depends on regime, either result fits. That fails the repo's rule that a hypothesis enters with the observation that would refute it.
2. At token level, mutual exclusivity is trivial. Any two tokens at one position cannot co-occur (Gurnee). Only document or window level has range.
3. Rare jobs co-occur rarely by chance. The null must match on each job's frequency. Topic structure in the corpus is a further confound. Inference.
4. Word-form identity contaminates "unrelated job" labels (2604.00443).

---

## Outside responses to the essay

None of these runs M1, M2, M3 or the co-occurrence test. Only AMX07 runs part of M4.

**Leo Gao's post: https://www.lesswrong.com/posts/Dkh7pXKjoNWkkxQDz/neural-networks-are-not-already-clean** (17 Oct 2026, 23 comments).

| source | model | numbers | touches |
|---|---|---|---|
| **Gao, LessWrong** (FULL) | None | No measurements. Test proposed: replace a neuron with its simulated activations and measure downstream KL on a large dataset. Footnote 4: guess that ablating small activations "quite substantially degrades model performance"; promises results. Footnote 6: single-neuron effects very small, compare relatively. In comments: Bradshaw on the Colorado neuron, 87% of activations above 50% of max Colorado-related, 4% code; Paulo reports largely unsuccessful attempts at KL-reward explainers on about 14B models. | M1 scale |
| **Batutin Substack** (FULL) | Qwen3-0.6B, 1.7B, CPU | 299 neurons. Simulation r 0.26 extreme top, 0.09 top 1%, 0.02 at 1 to 10%, 0.00 at 10 to 50%. 0 of 299 passed. Labeler says one job for 84% of random-init vs 52% of trained neurons. Kurtosis 27.5 vs 0.6. Ablate ×0 and amplify ×3 on 50 neurons: 0 of 50 moved their predicted tokens above matched control, median ratio 1.06. | None |
| **AMX07 repo** (FULL, README) | Own TinyStories, nanochat | Weakest 75% +0.037 loss, strongest 3.2% matched mass +2.030, random 75% +2.389. Top-2 share of flipped tokens 0.56. Exp. 3 above. L3/N590: "survives every test of what makes the neuron fire, and fails every test of what it does." | **M4 first half** |
| **physicsmonkey slow read** (FULL) | Smaller substitutes | Authors "Mostly Claude and Brian Swingle". Page says none of the essay's models or data are public. No relevant measurement. | None |
| **aiwiki aggregator** (FULL) | | Lists Nanda, Roon, The Decoder, StefanHex, Gibson, Wentworth. Does not list Gao. Cammarata on the paper: "maybe a few weeks?" | None |
| **Ulto85/neurons-kinda-clean** (FULL) | Qwen3-4B; 0.6B to 8B | 278 neurons. 11 of 278 score above 50% on the report's damage score (1 − KL substitute / KL mean ablation). Median simulation −1% on ordinary text, 15% where it fires. Per-neuron KL 1e-6 to 1e-5 nats, no noise control. Weakest 75% off changes top prediction on 59%, 43%, 33%, 30% of tokens, 0.6B to 8B. | M1 scale |
| **IRSI** (FULL), irsi.ai/notes/already-clean | Qwen3-32B | One job 78.3% [75.5, 81.1]; random neurons 64.6%; random directions 31.3%. Gap 26 points on 48 neurons, under the 30-point line. Text firing 83.8% vs near-miss 14.6%. Weak 75% cost 2.23 PopQA points. Double-negative off: perplexity 8.12 to 69.16, random matched control 23.02. | Co-occurrence (planted packing only) |
| **panaali/already-clean** (FULL, README) | Qwen3-0.6B | One job 65% vs 21% random directions; gap 44.6 [36.3, 52.9]. Larger rerun's control gate failed; inconclusive. | None |
| **Evidence Press** (FULL) | Reanalysis of Goodfire data | 86 of 100 and 83 of 100 poles clean. 355 of 500 dense gallery neurons from the second half of the model. 3,556 routed rows: median output change 0.000264 weak vs 0.000582 strong; strong larger in 41 of 50 neurons. Activations match in about 1 row in 8. | M1 (magnitude within a neuron) |
| **Gorton blog** (FULL) | InceptionV1 | Disputes 4e:55 as a V detector (about 25% of max on synthetic V). Mirror retention 97 to 99% for the "pose" readers vs 25 to 54% for true pose units. | Co-occurrence (theory, vision) |
| **ModelMapper** (FULL, README) | Qwen3-8B | One-at-a-time zero ablation per concept, log-odds drop. 46% of gates, about 31% of each up side pass a blind exam; fake neurons 1 to 4%. Role read from weights; no accuracy reported. | M2 (weights-only roles, untested) |
| **qwen-neuron-lab** (FULL, README) | Qwen3.5-4B | See M2. "Detecting, producing and being needed are separate questions." | M2 |
| **lyramakesmusic/neuron-explorer** (FULL, README) | Qwen3.5-4B | Steering sweep of every neuron with Δlogprob and KL at ±0.8; 24 direct-path links per neuron. No analysis of reader strength vs effect. | M2 data, no result |
| **Is GPT 2XL already clean?** Blank (FULL) | GPT-2 XL | 3 to 19% in TLDR, 8% in body. Simulation scoring. | None |
| **Suddenly, Unclean**, shoubidouwah (FULL) | None | Conceptual; no numbers. | None |
| **FibonaAI/OpenNNAAC**, **liusida** (FULL, README) | Qwen3-32B | No results in README; causal experiment "Planned". Evidence Press reports the liusida 66% concentration. | None |
| **TheoHLong/already-clean-check** | ImageNet | 0.70 pointed, 0.67 round; inconclusive by own range. Via Evidence Press only. | None |
| **Brangus on X** | Qwen3-32B | Tornado to Colorado 59% falls to 15% with the neuron off. Via Evidence Press and Zvi only; X not fetched. | None |
| **Nanda** | | "not a significant update to the big picture." Via aiwiki; X not fetched. | None |
| Bret Kerr, Rich Miller, Trilogy, IBTimes (FULL or SNIPPET) | | Commentary. No new measurement. | None |

**Essay revision.** Footnote 3 of the essay is dated October 30, 2026: an earlier version's "it's not a cat and car neuron, it's a V-shape neuron" is withdrawn as too strong. Quote the current text, not older coverage.

**Goodfire companion paper:** not found. Essay line 65 promises it, with nonlinearity regimes and circuit motifs at depth. Queries 22 and 24 below returned no listing. Zvi lists it as unreleased.

**Free data worth knowing about.** The Goodfire reports expose `ablation.rows`, `clusters`, `routes`, `family.downstream` and `distribution` per neuron for 1,000 neurons. Nothing I read correlates them across neurons. In my 14-report sample, 6 had an empty `family.downstream`, so reader coverage is partial. I ran no analysis on this. The rows carry only top-5 token changes at the peak position.

---

## Queries used, verbatim (WebSearch; mode in brackets)

1. `Leo Gao LessWrong "neural networks" not "already clean" response Cammarata Goodfire` [extended]
2. `same neuron different downstream effect depending on context language model ablation causal polysemanticity` [extended]
3. `"functional polysemanticity" OR "causal polysemanticity" neurons language model downstream effect intervention` [extended]
4. `"Neural networks are not already clean" LessWrong` [standard]
5. `"Suddenly, Unclean" LessWrong neurons Cammarata` [standard]
6. `polysemantic neuron activating contexts clusters ablate each cluster compare effect on output logits same or different downstream "neuron" language model 2026` [extended]
7. `output-centric neuron description input-output mismatch neuron effect varies across contexts context-dependent steering effect single neuron LLM arXiv` [extended]
8. `predict single neuron ablation effect from weights language model MLP neuron importance activation magnitude does not predict ablation impact loss change Spearman` [extended]
9. `"neuron" importance estimation pruning oracle ablation Spearman correlation activation mean versus Taylor gradient criterion Molchanov single neuron removal loss` [standard]
10. `replace last layers of fine-tuned language model with pretrained base weights layer-wise restoration recovers general ability forgetting which layers block swap` [extended]
11. `restore most changed neurons from pretrained model fine-tuning forgetting sparse versus diffuse parameter changes neuron basis restoration recover base model ability` [extended]
12. `forgetting after finetuning caused by many small weight changes not largest changes; top-k largest delta parameters reset versus small delta reset language model perplexity` [extended]
13. `freeze down_proj output weights train only gate up input weights MLP neurons reduces forgetting fine-tuning language model input side versus output side` [extended]
14. `polysemanticity emergence during training language model checkpoints neuron acquires new feature repurposed neuron training dynamics Pythia OLMo` [extended]
15. `"What Causes Polysemanticity" incidental polysemanticity Lecomte follow-up real language model test neurons coactivation initialization` [extended]
16. `anticorrelated features superposition test real language model neurons polysemantic features co-occur less than chance mutually exclusive contexts same neuron` [extended]
17. `SAE features sharing a neuron co-activation rate polysemantic neuron features rarely co-occur empirical test superposition interference anti-correlated features GPT-2 Gemma` [extended]
18. `PURE polysemantic neurons pure features relevant circuits upstream attribution clusters; polysemantic neuron different upstream circuits per concept language model` [extended]
19. `"conditional ablation" OR "context-conditional ablation" OR "selective ablation" neuron language model zero neuron only in specific contexts compare effects within one neuron` [extended]
20. `stochastic parameter decomposition language model neurons mechanisms attribution-based parameter decomposition LM 2026 results MLP neuron multiple components context` [extended]
21. `Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in Disguise` [standard]
22. `Curt Tigges Cammarata technical paper language model neurons regimes nonlinearities circuit motifs arXiv Goodfire companion "already clean" published` [extended]
23. `SAE feature ablation downstream effect consistency across contexts cosine similarity of logit effects between activating examples feature effect context-dependent` [extended]
24. `neuron replication "already clean" October 2026 ablating neuron different contexts downstream neurons effect "recursive generalization" test language model checkpoints` [extended]
25. `Evolution of concepts in language model pre-training crosscoder Ge 2026 features emerge which upstream; feature-level attribution across training checkpoints builds on earlier features` [extended]
26. `LLM circuit analyses consistent across training and scale Tigges Pythia checkpoints component swapping neuron circuit reuse new function built on existing components training` [standard]
27. `tracking individual neuron top activating examples across training checkpoints language model neuron drift interpretability during training new activation contexts appear` [extended]
28. `neuron output read by downstream layers read-write weights next layer gate up projection times down projection column neuron-to-neuron connectivity language model MLP virtual weights "read" residual stream importance` [extended]
29. `Suddenly, Unclean neurons Goodfire Cammarata response weak activations ablation` [extended; lesswrong.com, greaterwrong.com, alignmentforum.org]
30. `replicating already clean neurons weak activation ablation Qwen3 results github independent test simulation downstream KL October 2026` [extended]
31. `low activation neurons high impact: neuron ablation effect uncorrelated with activation variance GPT-2 Llama; output weight norm direct effect indirect effect neuron importance general text KL divergence` [extended]
32. `attribution patching node AtP* MLP neuron single neuron ablation effect approximate gradient times activation true effect correlation Pythia false negatives` [standard]
33. `polysemantic neuron unrelated topics document co-occurrence statistic "same document" neuron activates topics rarely together language model measurement superposition prediction correlated features kept apart` [extended]
34. `github already-clean replication neurons Goodfire essay test repo Qwen3 "already clean" reproduce ablation attribution` [extended; github.com, huggingface.co]
35. `hybrid model layers from base and fine-tuned language model early layers tuned last layers restored from parent curve perplexity plain text layerwise swap "pre-trained weights" interpolation per layer forgetting localization` [extended]
36. `restore down projection weights from base model after instruction tuning or fine-tuning, up gate versus down parameter patching recovers capability neuron-level weight patch base chat comparison 2026` [extended]
37. `"neuron" superposition semantic relatedness of polysemantic neuron's activating concepts measured Goodfire reply Liv Gorton mischaracterizes what superposition predicts co-occurrence correlated features` [extended]
38. `heterogeneous effect of single neuron ablation across inputs per-token effect clusters MLP neuron logit effect varies "neuron" nonlinear downstream gating language model 2026 effect direction consistency` [extended]
39. `Polysemanticity in human hippocampal neurons bioRxiv 2026 semantic features rarely co-occur same neural dimensions` [standard]
40. `IRSI replication Qwen3-32B neurons "Neural Networks Are Already Clean" results` [extended]
41. `"downstream effects" of a neuron language model ablation later-layer neuron activation change effect matrix neuron-to-neuron causal graph natural activation` [extended]
42. `feature splitting versus context: same neuron read out differently by downstream layers depending on context "read out" gated neuron context-dependent readout transformer MLP` [extended]
43. `"mechanistic faithfulness" neuron circuits language model neurons versus transcoder features downstream perturbation cosine 2026` [standard]
44. `"energy versus importance" OR "activation energy" neuron importance language model ablation "does not predict" Jacobian norm neuron sensitivity gain downstream` [extended]
45. `Circuits Updates May 2026 cross-layer transcoder latents similar top-activating examples and top unembeddings different causal effects transformer-circuits` [standard]
46. `OLMo neuron-level explanations across pretraining checkpoints "new" activating contexts neuron branching recursive generalization upstream circuit attribution test language model pretraining 2026` [extended]
47. `Prieto 2026 correlated features superposition constructive interference reconstruction clusters cyclic structures language models toy model` [standard]
48. `Sauers neuron overlap across features Qwen3-8B already clean polysemantic neurons co-occurrence features share neurons` [standard]
49. `neuron causal effect varies by context context-dependent ablation language model single MLP neuron` [extended]
50. `"read back out" OR "reads back" neuron language model MLP gated neuron context-dependent read out downstream layers universal neurons` [extended]
51. `activation magnitude does not predict importance neurons language model ablation output weight norm reader later layers gain` [extended]
52. `Locate-then-Merge follow-up 2026 neuron-level parameter restore forgetting long tail small parameter changes erode ability matched norm Frobenius rollback top-k versus remainder` [extended]
53. `transplant final layers from base model into fine-tuned LLM last k blocks recovers perplexity wikitext general language modelling sweep number of layers restored VLA vision language model text ability` [extended]
54. `replacing fine-tuned layers with pre-trained ones starting from the last hidden layer perplexity Wikitext-2 BERT RoBERTa fine-tuning changes last layers` [extended]
55. `Mosbach "catastrophic forgetting" top layers substitution perplexity fine-tuning replication GPT decoder language model replace top k layers pre-trained later work cited` [standard]

Also: LessWrong GraphQL listing of posts since 2026-10-14, filtered by title for clean, neuron, polysemant, superposition, monosemant, interpretab. That found "Suddenly, Unclean", "Is GPT 2XL already clean?", "An Attempt at Top-down Interpretability".

## What could not be read

- bioRxiv 2026.05.02.722435 full text: HTTP 429 three times, then Cloudflare error 1015. Abstract read through Europe PMC.
- 2604.11838 Figure 6 (WikiText swap values), 2006.04884 Fig. 2, 2010.02616 Fig. 4: numbers are in images only.
- 2605.16234 "No Free Swap": PDF unreadable through WebFetch; title and headings only.
- Transformer Circuits "May 2026 Circuits Updates" (a survey says latents with similar top examples can have different causal effects): page not located.
- "Sauers" on neuron overlap in Qwen3-8B (named by Zvi without a link): not located.
- X posts (Nanda, Brangus, Cammarata): not fetched; cited through secondary pages.
- `already-clean.goodfire.com/data/neurons_100m/*`: AccessDenied.
- transformer-circuits.pub/2026/workspace: read to 100k of 336k; nothing on neuron gain in that part.
- WebFetch cached five PDFs it could not parse under `~/.claude/projects/.../tool-results/` as a side effect (2609.18612, 2310.02207, 2026.acl-long.60, 2604.08881, 2605.16234). I wrote no other files.
