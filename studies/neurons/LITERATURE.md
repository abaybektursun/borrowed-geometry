# Literature of the clean-neuron line

Merged on 2026-11-04 (consolidation phase 1) from the three literature files, one section per question, copied unchanged; the query logs follow at the end. Names follow `GLOSSARY.md`. Literature files not merged here stay where they are: `studies/neuronoff/LIT.md`, `studies/neuronoff/LIT_steering.md`, `studies/already-clean/results/reads/literature_W5.md`, `studies/reuse/results/reads/review4/LIT_high_background.md`, `studies/reuse/archive/results/review6/LIT_dating.md`.

## Has anyone measured these four things on "Neural Networks Are Already Clean"? (UNITE, from `studies/unite/LITERATURE_2026-10-31.md`)

### Literature kill-search: four measurements on "Neural Networks Are Already Clean"

Date: 2026-10-31. No models were run. Nothing here supports the ideas; it records who got there first and what argues against them.

#### Verdicts

| item | verdict | one line |
|---|---|---|
| M1 per-job ablation, downstream cosine | PARTLY TAKEN | Done on SAE features with a logit readout (arXiv 2607.24645). Not found on raw MLP neurons, not split by job, no later-layer readout, no floor or ceiling of your kind. |
| M2 reader gain predicts single-neuron ablation cost | PARTLY TAKEN | Done on CNN filters (1611.06440) and transcoder features (Ameisen 2025). A static read-row times write-column statistic exists (2610.02173) but predicts coupling, not ablation cost. The LM single-neuron contest against activation energy was not found. |
| M3 sparse versus tail at matched mass, neuron basis | PARTLY TAKEN | A matched Frobenius rollback exists in the coordinate and singular bases (2605.20296 App. I.3). No largest-versus-smallest arm and no neuron basis. A gate/up/down split exists for a gained behaviour (2604.13694), not for a lost one. |
| M3 block-swap curve | SCOOPED on encoders, open on decoder LMs | A last-k sweep with Wikitext-2 perplexity was published in 2020 for BERT-large (2006.04884), then RoBERTa-base and BERT-base-cased (2010.02616). On decoder LMs only first/middle/last 20% swaps were found (2604.11838 v2). |
| M4 upstream overlap at a neuron's new group | TAKEN on a small GeLU model, open on SwiGLU (corrected 2026-10-31; this search missed it) | recgen-checkpoints (Eliwat, 2026-10-18) measures upstream driver overlap between a neuron's facets at formation on Pythia-410m layer 12. The first half (new contexts versus old, no attribution) exists on TinyStories models (AMX07) and, also missed, on Pythia: neuron-lineage (Xu), neuron-evolution (Gao, Zhang, Chen), clean-nets (dongerbot). See `studies/reproductions/field_notes/Recent independent AI research projects/checkpoint_priority_check.md`. Upstream attribution clusters exist on finished models only (the essay). The essay says it has no LM checkpoints to test this. |
| Co-occurrence of a neuron's unrelated jobs | NOT FOUND | No test on a real LM. Theory is stated in several places and contested; the closest observation is on a crushed InceptionV1 layer (Gorton). |

Largest remaining risk: the Goodfire companion paper. It is not on the web as of this search. Line 373 of the essay says of offshoot importance, "There's a lot more detail in the other paper." It could take M1 or M4.

#### How to read the "read level" column

- **FULL**: the page was fetched with WebFetch, which answers through a small summarizer model reading up to 100,000 characters per call. I note where a page was only partly covered. Numbers and quotes marked FULL have not been checked by eye. Re-read them at source before citing.
- **DIRECT**: raw text or JSON read by me with curl (essay lines, Toy Models section, Goodfire report data).
- **REPO**: read for this claim in an earlier repo record (`checks/literature_W5.md`, `LIT.md`, `LIT_steering.md`, `CHECKS.md`); not re-read here.
- **ABSTRACT**: abstract only.
- **SNIPPET**: a search-result summary only. Not quotable.

---

#### M1. Zero one neuron per job group, compare the downstream effect vectors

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

#### M2. Reader gain predicts single-neuron ablation cost better than activation energy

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

#### M3. Fine-tuning forgetting in the neuron basis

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

#### M4. Upstream attribution at the checkpoint where a neuron gains a new group

**Verdict: TAKEN on a small GeLU model, open on SwiGLU (corrected 2026-10-31).** This section first said no study computes upstream attribution for a new firing group across checkpoints on any LM. That was wrong: recgen-checkpoints (Eliwat) does so on Pythia-410m layer 12, for facets defined by final-checkpoint examples. The table below also misses three Pythia projects that date new jobs without inputs. All are in `studies/reproductions/field_notes/Recent independent AI research projects/checkpoint_priority_check.md`.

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

#### Co-occurrence: do a neuron's unrelated jobs co-occur less than chance?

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

#### Outside responses to the essay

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

#### What could not be read

- bioRxiv 2026.05.02.722435 full text: HTTP 429 three times, then Cloudflare error 1015. Abstract read through Europe PMC.
- 2604.11838 Figure 6 (WikiText swap values), 2006.04884 Fig. 2, 2010.02616 Fig. 4: numbers are in images only.
- 2605.16234 "No Free Swap": PDF unreadable through WebFetch; title and headings only.
- Transformer Circuits "May 2026 Circuits Updates" (a survey says latents with similar top examples can have different causal effects): page not located.
- "Sauers" on neuron overlap in Qwen3-8B (named by Zvi without a link): not located.
- X posts (Nanda, Brangus, Cammarata): not fetched; cited through secondary pages.
- `already-clean.goodfire.com/data/neurons_100m/*`: AccessDenied.
- transformer-circuits.pub/2026/workspace: read to 100k of 336k; nothing on neuron gain in that part.
- WebFetch cached five PDFs it could not parse under `~/.claude/projects/.../tool-results/` as a side effect (2609.18612, 2310.02207, 2026.acl-long.60, 2604.08881, 2605.16234). I wrote no other files.

## Is the written value, the attribution ranking and the clusterer's partition each a sound instrument? (INSTRUMENTS, from `studies/instruments/LIT.md`)

### INSTRUMENTS literature: papers read before the freeze (SPEC §13)

2026-11-03, searcher (Opus 5.5). Queries in `QUERIES.md`. Each entry: citation; what was read (full text fetched as arXiv HTML or PDF, converted, read in the sections named); the claim with a quote and its location; the relation to our prediction (**predicted by**, **consistent with**, or **against**); what it changes in the spec. The 45 papers of `studies/reuse/results/review4/LIT_high_background.md` are not repeated (massive activations, super weights, keystone neurons, Stolfo et al. 2024, and others).

#### E1: the written value; outliers in controls; first-order prediction

- **Li & Janson 2024, Optimal ablation for interpretability** (NeurIPS; arXiv 2409.09951; read §2.1–2.4, App. D–E.3). On GPT-2-small heads and MLP blocks (IOI): "Δ_(opt) accounts for only 11.1% of Δ_(zero), 33.0% of Δ_(mean), and 17.7% of Δ_(resample) for the median component" (§2.4, Table 1); mean single-component loss gap 0.0584 zero, 0.0405 mean, 0.0559 resample (App. E.3, Table 2); the excess over the optimal constant "is entirely caused by spoofing" (§2.3). Different object (whole components, loss) but **against** H_value's direction: resampling writes another input's information and read higher than the mean. Changes: a §7 threat (resample can raise own and cross falls); bank and report the per-draw falls and the median over the 4 draws beside their mean.
- **Pochinkov, Pasero, Shibayama 2024, Peak Activation Centering** (2408.17322; read §3–§5). Pruning attention neurons in OPT-1.3b and Mistral-7b: "Peak ablation has the most consistent pattern, causing the lowest amount of degradation, with mean ablation and zero ablation coming a close second and third, and Random resampling causes by far the most degradation" (§4.1; their resample uses random-token inputs). **Consistent with** the median arm as the floor; **against** resample being the low arm. Changes: read D1m (median) beside D1 in R1; the median arm is the cleaner test of H_value.
- **Miller, Chughtai, Saunders 2024, Circuit faithfulness metrics are not robust** (2407.08734; read §3–§6, App.). "using Resample Ablations from the ABC distribution ... results in a systematically lower faithfulness as compared with mean ablations" (§4.1); "The task cannot be separated from the ablation methodology." (§6). **Consistent with** E1's premise. Changes: A1 states each false-positive line as a property of the rule and the set construction.
- **McGrath et al. 2023, The Hydra effect** (2307.15771; read §2–§3, App. A). Resample "is probably the most principled, as every ablation is a naturally-occurring set of activations, and so is more likely to respect properties of network activations such as emergent outliers" (App. A); resample ablations "require a reasonably large sample size to prevent excessive noise" (§2.5.2). **Predicted by** (as an argument, not a measurement) H_value. Changes: R = 4 draws may be noisy; report the draw-to-draw SD per pair beside the common-sense check.
- **Zhang & Nanda 2024** (2309.16042; read §1–§3, §6) and **Heimersheim & Nanda 2024** (2404.15255; read §1–§2.5). Off-distribution concern "presents a challenge to any intervention techniques that introduce OOD inputs to the model or its internal layers, including ablations" (Zhang §6); mean ablation "is slightly more principled than zero ablating since there is no special meaning to activations being zero" (Heimersheim §2.5). **Consistent with**; neither compares values on neuron sets. Changes: nothing.
- **Han, Andreas, Fedorenko, de Varda 2026, Modular cognitive architecture** (2608.13567; PDF read §1.5 Methods, SI §5–6). Nearest design: top-0.1% attribution-ranked neurons of one task ablated on another task under counterfactual, mean and zero values (Qwen2.5-32B): "All three methods produce a consistent modular pattern" and "Counterfactual ablation produces the largest accuracy drop" (SI §6). No random-set control, no outlier analysis. **Consistent with** a value-robust cross contrast; does not test the generic term. Changes: cite as the nearest published cross-set ablation under several values.
- **Sun, Canziani, LeCun, Zhu 2026, Anatomy of massive activations and attention sinks** (2603.05498; re-read §4.2.2). "Sandwich normalization reduces spikes while preserving a sink ratio nearly identical to the baseline"; "Replacing the block-level norm with QKNorm almost entirely eliminates spikes" (§4.2.2, Table 5). Olmo 3, Gemma 3 and Qwen 3 all use QK-norm. Changes: E1b's contrast (post-feedforward norm or none) does not separate residual-spike regimes; the high-background members are within-layer MLP outliers, so H_model should not cite the massive-activation literature as the mechanism.
- **Kramár, Lieberum, Shah, Nanda 2024, AtP*** (2403.00745; read §2–§3, §5). "smaller components (e.g. MLP neurons or attention heads) are more numerous but more linear, likely yielding better results from gradient-based methods like AtP" (§5.4); false negatives from saturation and from direct/indirect cancellation (§3.1); set estimators assume "approximate node additivity" (§3.3). **Predicted by** for H_linear on single neurons. Changes: report r and slope on the members-alone arm and the own arm separately (R4 pools them); the 50-member sets test additivity.
- **Zhang & Wang 2026, When attribution patching lies** (2606.09899; read §1–§4, App. E.2). First-order relative error 4.3% for post-activation neurons against 35.2% pre-activation (Pythia-410M, App. E.2, Table 11); "gains on post-activation neurons are small (2–7%), consistent with the near-linearity of activations after the nonlinearity has already been applied" (§4.2). **Predicted by** H_linear for single-neuron writes at the post-activation, the site E1 writes. Changes: none; the set-level part is the open one.
- **Rezaei Jafari, Eberle, Khakzar, Nanda 2025, RelP** (2508.21258; read §1–§5, App. B). First-order (AtP) against activation patching on whole MLP outputs: Pearson 0.006 (GPT-2 large), 0.471 (Qwen2-7B), 0.910 (Gemma2-2B) (App. B, Table 5). **Against** a model-independent r. Changes: keep R4 reported, not a rule; E1's Δ_lin uses the direct coefficient c_k only, so its slope is the direct share, as R4 says.

#### E2: column-level projection edits for repetition

- **The editor's record** (Takehi, Teoh, Zhang, Khattab 2026; read `sources/exp8_math_README.md` and, from github.com/RikiyaT/lm_understand-logs, `exp8_math/runs/p50c/tool_calls.jsonl` line 62 and `work_notes/final_report.md`). Rule: score = (u·W[:, n]) × (mean activation over the last 24 tokens, repetitive minus productive) on 4 matched pairs (fwd_4), top 64 by argsort. Against 6 other pairs (fwd_24) the log prints "transfer rank correlation 0.666 top64 overlap 55" (block 15) and "transfer rank correlation 0.583 top64 overlap 36" (block 19), and "positive mass top8/32/64 [0.193, 0.389, 0.498]" and "[0.397, 0.498, 0.555]". Final: "W = W0 - 6*outer(u, mask64*(u@W0))"; "Norm-matched orthogonal random control gained1.56pp SE3.52" (by its name a random direction orthogonal to u, not random columns); at max 32,768 tokens "median_correct_tokens": 9171.5 edited against 5310.5 original. Changes: (a) the editor's own context-to-context recovery is 91 of 128, the reference for P64 ∩ E (prediction 70 [40, 110]); (b) E's correct answers have a median length above the 8,192 cap, so E's accuracy and cut flags at 8,192 understate its effect; keep the rep flag primary; (c) the README's "64 output columns ... that write it most" is not the rule; cite the code; (d) the program's "91% and 98%" share (`studies/reproductions/alwayson/sources/NOTE_2026-11-02_weightspace.md` §1) is not the printed 0.498 and 0.555; reconcile before quoting.
- **Lazaridis, Sharma, Bates, King, Lu, FitzGerald 2026, When can one neuron fix repetition loops in LLMs?** (2606.13705; read §1–§7). Closest published work. Down_proj columns ranked by gradient×activation on loop positions; "Within the same prompt, neuron-rank Spearman correlation and top-100 overlap average 0.056/0.097 for E4B and 0.122/0.205 for 31B" (§4); random controls use "the selected edit’s layer, operation, and unit count while excluding the selected units" (§4: count-matched); on Qwen3.5-4B "A 100-neuron L12 sign-inversion edit reduces positives from 181 to 104" (§6.2); a repetition penalty of 1.30 "breaks code generation" (§3). **Against** stable single-rollout rankings; no comparison of ranking factors, so E2 is not done. Changes: add a split-half stability check of P (rank correlation and top-64 overlap between two halves of the 200 base generations); note that s = 6 sets each column's u-component to −5 times its value, the sign-inversion family (their α < 0).
- **Hiraoka & Inui 2025, Repetition neurons** (2410.13497; read §2–§5, App.). Ranking A is theirs: mean activation 30 tokens after onset minus 30 before (§3.1). Detector: "the same 10-gram token sequence appeared three times at equal intervals within 100 tokens"; "The onset of repetition is defined as the point where the repeated sequence appears for the second time" (§2.2). Zeroing the top neurons "reduces the number of samples with repetition by up to 25% (and by as much as 35% with optimal hyperparameter settings" (§4.1). **Predicted by**: R_A > 0 and below R_E. Changes: the spec puts onset at the first occurrence; the source at the second; state the choice and keep the planted-onset gate (100) consistent with it.
- **Yang et al. 2025, How does DPO reduce toxicity?** (2411.06424; read §1–§5). Neurons chosen by direction alone (top 256 value vectors by cosine to the probe) "account for as little as 2.5% to 24% of the reduction in toxicity scores" (§4); per-neuron contribution is activation × (value · probe), "direct feature attribution" (§3). **Consistent with** H_direction refuted (R_D < R_E). Changes: none.
- **Arditi et al. 2024, Refusal is mediated by a single direction** (2406.11717; read §4.1, App. E, G.3). "W′_out ← W_out − r̂r̂ᵀW_out" on every matrix that writes the residual stream, equivalent to directional ablation (§4.1); collateral read as CE loss on the Pile and on the model's own completions (App. G.3). Changes: name E as column-restricted weight orthogonalization at strength 6; E2's Δloss and KL readouts match published practice.
- **Sun et al. 2026, Steer2Edit** (2602.09870; read §3–§4, App. E). Components ranked by g_i = cos(v_i, W_i μ_i) ("Importance weighting", §3); the raw dot product instead drops the combined score from 0.427 to 0.039 (App. E.1, Table 3); shorter reasoning on Qwen3-4B-Thinking at matched accuracy (§4). **Against** unnormalized products across layers; E2 ranks within one block, but P is a raw product. Changes: a threat line (P may be led by a few large-contrast neurons); report P's top-64 overlap with A.
- **Ferrara 2026, Open-weight masked introspection** (2608.20569; read §1–§3.4). "Norm matching alone systematically understates the control. A random direction in a high-dimensional residual space lands nearly orthogonal to the feature manifold, so it does less damage at the same norm" (§3.4); its control is calibrated to equal output divergence. **Predicted by** H_match, as a design argument, not a measured comparison. Changes: cite as the precedent for R_KL.
- **Qwen3.5-0.8B model card** (huggingface.co/Qwen/Qwen3.5-0.8B README, read 2026-11-03), **vLLM SamplingParams** docstring (`vllm/sampling_params.py`), **Pipis et al. 2025** (2512.12895; read §1–§2). Card, thinking mode for text: "temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5"; "Qwen3.5-0.8B is more prone to entering thinking loops compared to other Qwen3.5 models"; a higher penalty "may occasionally result in language mixing and a slight decrease in model performance". vLLM: presence_penalty "Penalizes new tokens based on whether they appear in the generated text so far." Pipis: looping "decreases as temperature increases" and smaller models loop more (§2). Changes: the spec's processor matches vLLM; its temperature 0.6 is the editor's, not the card's 1.0 (say so; rep_base depends on it); add a language-mixing count to the samples.

#### E3: partitions of a neuron's contexts by its inputs

- **Dreyer, Purelku, Vielhaben, Samek, Lapuschkin 2024, PURE** (2404.06453; read in full). For a neuron's top-n_ref samples, the lower-layer Gradient×Activation attribution vectors are clustered by k-means into "virtual neurons" (§3); "PURE leads to more disentangled representations than activation-based clustering, and is performance-wise close to DINOv2" and "PURE has higher alignment to CLIP compared to activations" (§4.2; ResNets on ImageNet, k = 2 to 5). E3's V is this method in a language model, with the clusterer in CLIP's place. **Consistent with** H_input. Changes: cite PURE as the method's origin; the novelty is the language-model test with a token control, a permutation null and a self-agreement ceiling.
- **Golimblevskaia et al. 2025, CircuitLens** (2510.14936; read §1–§5, App. E.4–E.5). Inputs of a Gemma-2-2B transcoder feature clustered by their contributing upstream features and heads (Jaccard, DBSCAN; §3.3); "Layer 0 shows almost no underlying circuit structure beyond its own attention heads, producing mainly token-based activations ... averaging only 1.05 clusters per feature"; layers 7, 12, 21 average 4.5, 2.8, 2.95 (§5). **Against** §5.5's detector prediction (0.6 flagged in layers 0–3, 0.4 deeper); **predicted by** for H_token in low layers. Changes: report R1, R2 and the detector by layer band; revisit the depth prediction before the freeze.
- **Shabalin, Piotrowski et al. 2026, Many transcoder features are neurons in disguise** (2610.24521; read §2.5, App. R.4–R.5). Cosine K-means (K = 16) on dense MLP activations gives clusters a Claude Sonnet judge separates at 0.933 ± 0.006 (App. R.5, Table 15), with "the eight globally densest neurons ... masked out so cluster weights are more interpretable" (App. R.5). **Consistent with** H_input (input-space clusters are readable). Changes: mask E1's high-background members out of v_x, or report both, since a few large members can dominate a cosine distance; this is also the only published exclusion of dense neurons found (in clustering, not ablation).
- **Cammarata 2026, Neural networks are already clean** (Goodfire essay, already-clean.goodfire.com, text read 2026-11-03). "we also cluster the attribution flowing into the neuron", giving "bundles of upstream neurons" (section "It beats anything we found"); in Qwen3-32B "roughly 90% of neuron poles have one main job ... another ~7% have two related jobs" ("The Short Version"); of the double-negative SwiGLU "echo": "for about 4% of neurons, it’s the whole top of the list" ("Neuron paper"). Same vocabulary as the program (poles, jobs, echo). **Against** the multi-job shares of §5.5 as a prior. Changes: a signed driver vector separates echo contexts by sign and can inflate ARI(V, C) through the clusterer's echo clusters; report R1 with echo clusters removed.
- **Kopf et al. 2025, PRISM** (2506.15538; read §3–§4). Sentence-embedding k-means (k = 5) on high-percentile contexts with one LLM label per cluster (§3); "polysemanticity scores show no consistent trend across layers" (§4.4). The published analogue of the W4 clusterer. Changes: none.
- **Cho, Roh, Kim 2026, Shared semantics, divergent mechanisms** (2606.08236; read §1–§4). Clustering continuations by a semantic embedding or by an attribution signature: "KM-S preserves semantic coherence but incurs high mechanistic distortion, whereas KM-A reduces mechanistic distortion at the cost of semantic coherence" (§4). **Consistent with** a low ARI(V, C). Changes: none.
- **Bricken et al. 2023, Towards monosemanticity** ("Feature Splitting"). "We see more of these features as we increase the total number of learned sparse features, a phenomenon we refer to as feature splitting"; "determining the 'correct number of features' for dictionary learning is less important than it might initially seem". Changes: V and C may cut one job at different granularities; the silhouette-k ARI the spec already reports is the check; read k_V = k_C agreement as a lower bound.
- **Romano, Vinh, Bailey, Verspoor 2016** (JMLR; arXiv 1512.01286; read §1–§6) and **Sundqvist, Chiquet, Rigaill 2022** (2011.08708; read abstract, §1–§3). "ARI might be used as external validation index when the reference clustering shows big equal sized clusters. AMI can be used when the reference clustering is unbalanced and there exist small clusters" (Romano §6); choosing among candidate partitions favours more clusters (§5.2); ARI's adjustment "forces the size of the clusters" and the ARI–MARI gap "can be large for small n" (Sundqvist, abstract). Changes: report AMI beside ARI (n = 50, unbalanced reference partitions); the per-pole permutation null with fixed sizes is the right chance line; the silhouette k carries selection bias.
- **Nagpal 2025, Generation length under a fixed context window** (Meta; chiragnagpal.github.io PDF, read §1–§2). Truncated generations are right-censored; "estimators that account for right-censoring result in more accurate and unbiased estimate" (abstract). **Consistent with** the spec's Kaplan–Meier onset; no paper found applies it to repetition onset. Changes: none.

#### Summary

1. E1 is not published: no paper among the 45 earlier and the 37 opened here reports within-layer outlier neurons driving ablation controls or nulls, or compares mean, zero, median and resample on attribution-ranked sets against a two-neuron null.
2. E1's main threat: two measurements read resample as more damaging than mean (Li & Janson 2024, loss gap 0.0559 against 0.0405; Pochinkov et al. 2024). The spoofing account lets resample raise falls, against H_value's direction; the median arm is the cleaner test.
3. E1 first order: single post-activation neurons are near-linear (4.3% error, Zhang & Wang 2026); whole-MLP first-order r spans 0.006 to 0.910 by model (RelP). Additivity for sets of about 50 neurons written at every window position was not found measured.
4. E2's nearest work, Lazaridis et al. 2026, edits down_proj columns to cut loops in Gemma 4 and Qwen3.5-4B. Its single-rollout rankings are unstable (Spearman 0.06 to 0.12), its random controls are count-matched, and it compares no ranking factors, so E2 is not done.
5. E2's own source: the editor's two context sets share 91 of 128 top-64 columns (Spearman 0.67, 0.58). At the 32,768 cap the edited model's correct answers have a median of 9,172 tokens, above E2's 8,192 cap.
6. E2 controls: selection by direction alone explained 2.5 to 24% in the DPO case (Yang et al. 2025), and divergence matching is argued to beat norm matching (Ferrara 2026). Both point the way the spec predicts; neither measures this edit.
7. E3's method is published: PURE (2024) in vision, where attribution-vector k-means beats activation clustering against CLIP; CircuitLens (2025) for transcoder features; Goodfire (2026) informally for Qwen3 neurons. A quantitative test against an LLM text clusterer, with a token control and a permutation null, was not found.
8. E3's main threat: CircuitLens finds about 1 circuit cluster per feature at layer 0 and 2.8 to 4.5 deeper, the opposite of §5.5's depth prediction for the detector. Goodfire's 90% one-job poles sits far below the predicted multi-job shares.
9. Lines for the spec: mask high-background members from v_x; report AMI with ARI; report E3 R1 without echo clusters; add a split-half stability check of P; state E2's onset definition and decoding temperature against their sources.
10. None of E1, E2 or E3 is already published as specified. E3's method is not new (PURE); its test is.

## Which neurons compute things that are not about the text's meaning? (MECHANICS, from `studies/mechanics/LIT.md`)

### MECHANICS literature: papers read before the freeze (SPEC §10)

2026-11-04, searcher (Opus 5.5). Queries in `QUERIES.md`. Each entry: citation; what was read (full text fetched as arXiv HTML or PDF, converted, read in the sections named); the claim with a quote and its location; the relation to a hypothesis or prediction of SPEC §1 and §5 (**predicted by**, **consistent with**, or **against**); what it changes in the spec. Claims already read in `studies/reuse/results/review4/LIT_high_background.md`, `studies/instruments/LIT.md` and `studies/neuronoff/LIT.md` are not repeated.

#### A. Induction heads, and neurons that read them

- **Olsson et al. 2022, In-context learning and induction heads** (arXiv 2209.11895; PDF read: "Key Concepts", Argument 4, "Unexplained Curiosities"). The definition has two parts, both on "a repeated random sequence of tokens": "Prefix matching: The head attends back to previous tokens that were followed by the current and/or recent tokens" and "Copying: The head's output increases the logit corresponding to the attended-to token" (Key Concepts). "Full-scale models above 16 layers start to show a small number of heads that score well on 'prefix search', but get a negative score on copying, which means they are not induction heads" (Unexplained Curiosities). **Against** the spec's head detector as written: §2 ranks heads by the attention part alone. Changes: rank by prefix score and require a positive copying score (direct logit effect of the head's output on the attended token, through `o_proj` and the unembedding); report the copying sign of each of the 8 heads.
- **McDougall, Conmy, Rushing, McGrath, Nanda 2023, Copy suppression** (2310.04625; read abstract, §1, App. A). Olsson's anti-copying heads are copy suppression: "Attention heads have been discovered in large models which identify repeating prefixes and suppressing the prediction of the token which followed the first instance of the prefix"; in GPT-2 Small "head L10H7 ... ranked higher than all other attention heads in both copy-suppression and negative induction score" (App. A). On a repeated random sequence such a head attends to position i + 1, the spec's target. **Against** the detector as written (same point as Olsson). Changes: as above; ablating a copy-suppression head would raise, not lower, a downstream induction signal, so an unsigned top 8 can push R2 toward 1 and read as "refuted".
- **Stolfo, Wu, Gurnee, Belinkov, Song, Sachan, Nanda 2024, Confidence regulation neurons** (NeurIPS; 2406.16254; read §6, App. D, H.1 to H.3, I.1 to I.3). On 100 C4 tokens duplicated (not uniform random ids), GPT-2 Small: "among final-layer neurons, entropy neurons exhibit the largest change in activation during induction" (§6.1). Setting the top 3 induction heads' attention to BOS lowers neuron 11.2378, "bringing 11.2378 close to its activation on the first 100 tokens" (§6.2). Replacing the top head's output by its mean over pass 2 instead: "small activation decrease from ∼9 to ∼8 ... BOS ablation of this same head causes mean activation to fall to roughly 4", read as a "generic induction signal, rather than token-specific information" (App. I.2). "the direct effect of induction heads is often opposite to the expected change in activation" (App. I.3). Neuron 11.2870 "fires strongly only on the first few tokens of induction and then decreases in activation" (App. H.1). Prefix scores used "1024 sequences of duplicated random tokens" (App. D). **Predicted by**: H_induction (for last-layer neurons) and H_reads-heads with a ratio well under 0.5 for 4 of 6 entropy neurons under BOS ablation. Changes: (a) zeroing the per-head slice before `o_proj` removes the generic signal as BOS ablation does, so R2 reads total dependence, not token-specific copying; say so; (b) E_k averages pass 2 over 128 positions and dilutes start-of-induction neurons; add a reported early window (pass-2 positions 128 to 135 against 0 to 7); (c) expect the final layer's entropy neurons in the induction set; flag them with the weight-side statistics (item B.4).
- **Hiraoka & Inui 2025, Repetition neurons** (NAACL short; 2410.13497; read §2.2, §3.2, §5, App. A, App. F). Inputs are the model's own looping generations; onset is "the point where the repeated sequence appears for the second time" (§2.2), as the spec's pass 2. "The last layer contains the largest number of repetition neurons in all models, while a secondary peak appears in the intermediate layers" (§3.2); "the repetition neurons of Gemma-7B are mainly located in the last layer" (App. F); for "Pythia and LLaMA ... we do not observe a strong alignment between repetition neurons and induction heads" (§5). Their Δ has no position control. **Predicted by** H_induction; **against** the spec's "concentrated after the first induction head's layer" as a test (true of any last-layer peak). Changes: report the E_k layer histogram with the last layer as its own bar; read "after the first head's layer" only beside a last-layer-excluded count.
- **Doan, Hiraoka, Inui 2025, Repetition neurons and induction heads in in-context learning** (IJCNLP; 2507.07810; read §3.3 to §3.4, §4.1, §5.2, Tables 2 and 6). Llama-3.1-8B. Heads by prefix score on 50 random tokens repeated four times, excluding "the 4% most and least frequent tokens" (§3.4). Ablating the top 3% induction heads changes the mean activation of the top-250 last-segment repetition neurons by −0.140 (Repetition task) against −0.035 for 3% random heads (Table 2; "Δ = (mean_ablated − mean_normal)/mean_normal at the last prompt token"). **Against** R2's predicted 0.4 if R2 were read on activations (a ratio of about 0.86); a different quantity (activation at an ICL prompt's last token, not the excess on random repeats). Changes: R2 is defined on the excess E_k; state it, and report the activation-level ratio beside it for comparison with this paper.
- **Foote, Nanda, Kran, Konstas, Cohen, Barez 2023, Neuron to Graph** (2305.19911; read §1, §3, §4.2). One SoLU model (6 layers): "we found what appears to be an in-context learning neuron ... this neuron responds to a wide variety of apparently unrelated tokens, as long as they are part of a repeating sequence such as 'ab…ab'" (§4.2, "In-context Learning"). **Predicted by** H_mixed-text, one neuron, no measurement. Changes: none.
- **Crosbie & Shutova 2025, Induction heads as an essential mechanism for pattern matching in ICL** (2407.07011; read §4.2, §5). Llama-3-8B (32 layers): heads with high prefix scores are "distributed across various layers. In the Llama-3-8B model, ~3% of the heads have a prefix matching score of 0.3 or higher ... some heads have high scores of up to 0.98" (§4.2). Random tokens exclude "the 4% most common and least common tokens" (§4.2). **Against** the §5 prediction "top induction heads' layers 2 to 8 of 32". Changes: widen that prediction or keep it as written and expect a miss; sample random ids without the rarest (under-trained) and most frequent ids, or state why uniform sampling is kept.
- **Feucht, Todd, Wallace, Bau 2025, The dual-route model of induction** (2504.03022; read abstract, §2, Appendix A list). Over Llama-2-7b, Llama-3-8b, OLMo-2-7b and Pythia-6.9b: "concept copier heads seem to be concentrated in mid-early layers, whereas token copier heads are more sporadic, and are more likely to appear at late layers" (§2.2); "token induction heads are vital for tasks that can only be done verbatim (like copying nonsense tokens)" (abstract). **Against** "layers 2 to 8 of 32" (same as above). Changes: random-token heads are the token route only; repeats of multi-token words in the corpus also run through concept heads, so R2 does not test those, and the repeat flag of R3 (token 2-gram) counts token-level repeats only. Say so in the threats.
- **Yona, Shumailov, Hayes, Barbero, Gandelsman 2025, The repeated token phenomenon** (ICML; 2503.08908; read abstract, §4.2 to §4.3). LLaMA-2 and others: "sink neurons" that write the first token's high norm "exhibit high activation levels in response to repeated tokens, similar to their response to the first token" (§4.3). **Consistent with** active-on-random-text neurons that carry no E, P, T or U signature. Changes: the "unexpected" family will hold first-token neurons; cross it with the bank's `stats/pos0_share` and with activation at the first position after BOS before naming it new.
- **Neo, Cohen, Barez 2024, Interpreting context look-ups in transformers** (EMNLP; 2402.15055; read §4, §5.6). GPT-2: heads that drive next-token neurons; "a class of attention heads that were active only when the prompt contained a repeated phrase ... GPT-4 fails to provide a good explanation for this pattern. Instead, it either offers an overly broad explanation, or attributes the activity to the longer length of the active prompts"; "for induction-style prompts each prompt has its own unique phrase" (§5.6). Head attribution is the head output dotted with the neuron's input weight (§4.3). **Predicted by** H_audit's mechanism (qualitative, heads, GPT-2). Changes: the head-to-neuron direct attribution is a cheap second readout for H_reads-heads beside ablation; optional.
- No paper was found that screens every MLP neuron of a model on repeated uniform-random sequences with a position null; queries A.6 and A.7 returned only the papers above.

#### B. Neuron families

- **Gurnee, Horsley, Guo, Kheirkhah, Sun, Hathaway, Nanda, Bertsimas 2024, Universal neurons in GPT2 language models** (TMLR; 2401.12181; read §4.2, §4.3, §5.1 to §5.3). Families found by variance reduction under binary labels (§4.3, Eq. 4). Previous-token neurons, found by rerunning the unigram tests "with the labels shifted by one", occur "most often in layers 4-6" (GPT2-medium, 24 layers); position neurons are "concentrated in layers 0-2" (§4.3). Prediction and suppression neurons are read from the moments of W_U w_out: "prediction neurons will have positive skew and suppression neurons will have negative skew" (§5.1). Entropy neuron L23.945 "had the lowest variance logit effect W_U w_out of any neuron in the model" with high norm (§5.2). Attention deactivation neurons scored by h_n = W_out^T W_Q^T k_BOS (§5.3). **Consistent with** the spec's T_k and U_k (an η² form of the same test). Changes: add the skew and kurtosis of W_U w_k to the weight side (no forward); report T and U layer histograms against these bands.
- **Lad, Lee, Gurnee, Tegmark 2024, Stages of inference** (2406.19384; read §4.3 to §4.4). "Across 16 models, prediction neurons begin to appear around the midpoint, increasing in density through the latter layers ... before being overtaken by suppression neurons" (§4.3). **Consistent with** the weight-side plan. Changes: as Gurnee 2024.
- **Voita, Ferrando, Nalmpantis 2024, Neurons in large language models: dead, n-gram, positional** (Findings ACL; 2309.04827; PDF read §5). OPT, ReLU, learned absolute positions, T = 2048; positional neurons by mutual information between "neuron is activated or not" and position (§5.1). Larger models "do not have oscillatory neurons and rely on more generic patterns" (§5.3); "the model without positional encoding also has many strong positional patterns" (§5.4); "activations of strong positional neurons are defined by position regardless of textual content, and the corresponding values do not seem to encode meaningful distributions over vocabulary" (§5.5). **Predicted by** P_k (OLMo-3 has RoPE, no absolute position embedding, and §5.4 says position neurons form without one). Changes: the spec's 8 bins of 32 over 256 positions see only ranges below 256; state the limit or score P on longer sequences; at 7B expect generic one-sided patterns, not oscillatory ones.
- **Sun, Stolfo, Engels, Wu, Rajamanoharan, Sachan, Tegmark 2025, Dense SAE latents are features, not bugs** (NeurIPS; 2506.15679v2; read §4.1 to §4.3, §6). Gemma 2 2B SAEs: position latents track position from BOS, from a paragraph start or from a sentence start; "sentence-tracking and paragraph-tracking latents are prominent before layer 10, while context-position tracking latents are present throughout the model" (§4.1). "nullspace-aligned latents are hard to interpret via their token-level activation patterns. Additionally, the tokens they promote are typically uninterpretable 'under-trained' tokens" (§4.3). "we have explained less than half of dense SAE features" (§6). **Consistent with** H_audit for one family (entropy or nullspace units are hard to read from contexts); SAE latents, not neurons. Changes: P_k on random ids measures BOS-relative position only; add a natural-text position statistic (position since the last sentence end or newline) on the 256 natural windows, or list sentence-relative position as untested.
- **Tighidet, Mogini, Ben-younes et al. 2025, Context copying modulation: entropy neurons** (Findings EMNLP; 2509.10663; read §4.2, §5). In SwiGLU models (Llama-3-8B, Mistral-7B) entropy neurons are selected by low LogitVar and high projection ρ onto W_U's effective null space, not by norm: "we do not use high weight norm as a selection criterion" (§4.2); ablating them shifts answers toward copying the context (§5). **Consistent with** entropy neurons sitting in the induction set. Changes: add ρ (the share of ‖w_k‖ in the bottom singular directions of W_U) beside the spec's std(W_U w_k)/‖w_k‖.

#### C. Polysemanticity and n-grams

- **Gurnee, Nanda, Pauly, Harvey, Troitskii, Bertsimas 2023, Finding neurons in a haystack** (TMLR; 2305.01610; PDF read §1, §5.1). "Many early layer neurons are in superposition ... polysemantic neurons, each of which activates for a large collection of unrelated n-grams and local patterns" (§1); the compound-word neurons "activate for a huge variety of unrelated n-grams", and "A researcher who just looked at the top 20 activating examples would be blind to all of the additional complexity" (§5.1). **Consistent with** a non-semantic source of mixed top contexts, in early layers. In O7 the audit's ONE share is highest in the first depth tercile (0.620 against 0.466 and 0.463, `studies/already-clean/results/RESULTS.md`), so n-gram superposition does not account for the middle-layer UNK. Changes: none.

#### D. Explanation failure tied to neuron kind

- **Bills, Cammarata, Mossing, Tillman, Gao, Goh, Sutskever, Leike, Wu, Saunders 2023, Language models can explain neurons in language models** (OpenAI; text read from the paper's `index.bundle.js`: "Qualitative results / Interesting neurons", "Neurons may not be explainable", "Next-token-based explanations"). Repetition neurons in GPT-2 XL: a neuron with "activations for repeated occurrences of tokens, with stronger activations depending on the number of occurrences", and two neurons "that seem mostly to respond to a second mention of a surname ... It is possible that these neurons are responding to induction heads". "Our explanation model is generally unable to get the correct explanation on interesting context-sensitive neurons" (Interesting neurons). "language models may represent alien concepts that humans don't have words for ... statistical constructs useful for next-token prediction tasks" (Alien features; a stated possibility, not a measurement). No explanation score by neuron kind is reported. **Consistent with** H_audit, qualitatively. Changes: none.
- **Paulo, Mallen, Juang, Belrose 2024, Automatically interpreting millions of features** (2410.13928; read §3.2, §4). "While most features are well-explained by contexts of length 32, we expect features active over longer contexts to not be well captured by our pipeline" (§3.2). **Consistent with** H_audit (an expectation, not a measurement). Changes: none.
- **Choi, Huang, Meng, Johnson, Steinhardt, Schwettmann 2024, Scaling automatic neuron description** (Transluce, transluce.org/neuron-descriptions, read in full). Descriptions are "often low-precision" and cover top activations only; no failure rate by neuron kind is given. Changes: none.

#### E. Other modality

- **Pomerants, Nikankin, Reusch, Tsaban, Schueler-Furman et al. 2026, Induction meets biology: repeat detection in protein language models** (2602.23179; read §4.2, §5, App. F.4). In ESM-3 and ESM-C a concept "for tokens within repeated regions" is the best match for "a substantial fraction of neurons" in mid-to-late layers (§4.2), and "many repeat-related neurons exhibit inhibitory effects" (App. F.4). **Consistent with** H_induction in another modality. Changes: none.

#### Already-done audit inside this repository

Grep of `studies/` and `infra/pg/` (and `infra/aws_pg/jobs/` for the hooks) for induction, repeated or random tokens, prefix matching, previous-token, position and repetition at the neuron level; `studies/lineage/` excluded except where code under `infra/pg/` came from it.

1. `studies/already-clean/writeup/stories/C_three_models.md` §4 "Copy neurons cannot be caught with one sentence": over the three audits, 44 explanations say the pole completes or repeats something earlier in the same text (Q4B 20, G4 16, O7 8), 36 UNK; their writer texts fire weakly (median blind max 0.128 against 0.626). A story, not a verified artifact. My own exploratory recount on O7 from `../interp_research-neurons-explain/bank/w5/verdict/samples/q1_O7_poles.jsonl` (`explanation`, `class`, `unk_part`): a regex for "earlier in the (same) text/document/passage/context, repeated verbatim, being repeated, copy/copied/copying, induction, second mention/occurrence, already appeared/seen/mentioned/occurred" hits 23 poles; read one by one, 13 describe an in-context repeat or completion, of which 12 are UNK-F and 1 ONE (base rate of UNK-F 235 of 600); the other 10 are false hits ("web copy", "induction coil"). This is the explainer's own language, not an activation signature, but it is the nearest prior measurement on H_audit.
2. `studies/reuse/SPEC_B_heads.md`, `studies/reuse/results/RESULTS.md` Results 21 to 22, `studies/reuse/results/REVIEW_heads.md`: heads as inputs to OLMo neurons; the room gate failed (−0.302 against 0.200), so the instrument could not separate same-job reads from the two-neuron null; head top-10 sets overlap by 0.50 against a planted 0.10. The per-head ablation code is `infra/aws_pg/jobs/reuse_ablate2.py` (heads stage).
3. `studies/reuse/results/review4/LIT_high_background.md` and `studies/reuse/results/review6/LIT_dating.md`: induction formation timing (OLMo-1B induction at 23B tokens, Xu 2026), Gurnee 2024 and Stolfo 2024 read for other claims.
4. `studies/reproductions/alwayson/SPEC2_edit.md`, `studies/reproductions/alwayson/results/RESULTS.md` Results 9 to 12, `studies/instruments/LIT.md` E2 and `studies/instruments/results/RESULTS.md` Results 22 to 27: repetition in generation (Qwen3.5-0.8B), column edits, the activation-only ranking of Hiraoka and Inui (R_A 0.237); generation-level loops, not induction on random ids.
5. The T_15 harvest bank already holds two per-pole signatures: `stats/top_same_token_frac` (share of the top 50 on one token id, a crude T) and `stats/pos0_share` (share of the pre-exclusion top 50 at window position 0); `../interp_research-neurons-explain/bank/w5/verdict/metrics.json → q1.O7.pos0_share_by_class` shows pos0 share near 0 in every class (max 0.06, UNK-F), so window-position-0 neurons do not explain UNK.
6. `infra/pg/mercator_induction.py` (archived lineage program, PaliGemma): repeated-random-token induction-head identification with a frozen threshold and a sweep; `infra/pg/conserved_core_probes.py` (`induction_labels`: a position is induction-applicable if its previous token occurred earlier in the window; `copy_corpus`, `position_corpus`). Reusable for the repeat flag; never run on OLMo.
No prior measurement in this repository of E, P, T or U on random-token inputs for OLMo-3 neurons was found.

#### Summary

1. H_induction is not published as specified. Neurons that change on the second pass of a repeat are published for final-layer neurons on repeated C4 text (Stolfo 2024, GPT-2 Small and LLaMA2 7B) and for self-generated loops without a position control (Hiraoka 2025; last layer dominant). No screen of every neuron on uniform random ids with a two-random-set null was found.
2. H_reads-heads is published in two other forms that disagree. Stolfo 2024: BOS-ablating 3 induction heads brings an entropy neuron "close to its activation on the first 100 tokens". Doan 2025: ablating the top 3% induction heads lowers Llama-3.1-8B repetition neurons by 14% (random heads 3.5%). Neither reads the excess on random repeats.
3. The spec's head detector is wrong as written: Olsson's definition needs a positive copying score, and models over 16 layers have anti-copying prefix heads (copy suppression, McDougall 2023). An unsigned top 8 can include them.
4. The §5 prediction "heads in layers 2 to 8 of 32" is against two papers: prefix heads "distributed across various layers" in Llama-3-8B (Crosbie 2025), token copier heads "more likely to appear at late layers" in OLMo-2-7b and others (Feucht 2025).
5. Families: previous-token neurons in GPT2-medium layers 4-6, position neurons layers 0-2 (Gurnee 2024); positional neurons form without absolute position embeddings and look generic at scale (Voita 2024); sentence- and paragraph-relative position is a separate variable that random ids cannot probe (Sun 2025).
6. H_audit is not published. Only qualitative ties exist: Bills 2023 ("generally unable" on context-sensitive neurons), Neo 2024 §5.6 (GPT-4 fails on induction-style head activity), Sun 2025 (nullspace latents "hard to interpret"). No explanation score by neuron kind was found in Bills, Paulo or Choi.
7. H_mixed-text has one anecdote (Foote 2023: one neuron fires on "apparently unrelated tokens" in repeating sequences); no measured repeat rate exists.
8. Lines for the spec: sign the heads by copying; drop the rarest and commonest ids from uniform sampling (Crosbie, Doan); add an early pass-2 window (start-of-induction neurons); add skew, kurtosis and null-space ρ to the weight side; state that R2 reads total dependence and the token route only; cross the unexpected family with first-token neurons.
9. Already done here: the C_three_models story and my O7 recount (13 explanations that describe in-context repeats, 12 of them UNK-F) are the nearest prior on H_audit; heads as inputs failed their room gate (`studies/reuse` Results 21 to 22); the bank's `top_same_token_frac` and `pos0_share` are crude T and position signatures. No E, P, T or U on random ids exists for OLMo-3.
10. Nothing in SPEC §1 to §4 is already published as specified. The induction-head detector and the head ablation are published methods (Olsson 2022; Stolfo 2024; Doan 2025), and T and U are the published label tests (Gurnee 2024) on random ids. The new parts are the all-neuron random-id screen with position and two-set nulls, and the join to an explainer audit.

## Query logs

### UNITE (from `studies/unite/LITERATURE_2026-10-31.md`)

#### Queries used, verbatim (WebSearch; mode in brackets)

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

### INSTRUMENTS (from `studies/instruments/QUERIES.md`)

### INSTRUMENTS literature search: queries

Run 2026-11-03 by the searcher (Opus 5.5) for `SPEC_instruments.md` §13. Every query below was run on 2026-11-03. Engine: the WebSearch tool (mode stated) or a direct fetch of a known URL. "Opened" counts papers whose full text was fetched (arXiv HTML through pandoc, or PDF through pdftotext) and grepped and read for the claim; ids in parentheses. "Seen" means listed in results but not opened, so not cited. The 31 queries and 45 papers of `studies/reuse/results/review4/LIT_high_background.md` (2026-11-01) were not repeated. Three of its papers were re-opened for claims it did not read: 2409.09951 (§2.4 and App. E.3; it had read §2.1–2.2), 2408.17322 (§4.1 resample result) and 2603.05498 (§4.2.2 normalization).

#### E1: written value in mean replacement; outliers in ablation controls; first-order prediction

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| E1.1 | mean ablation vs zero ablation vs resample ablation neurons comparison language model | WebSearch standard | 1 (2307.15771; 2408.17322 in prior LIT; 2312.09230 seen) |
| E1.2 | "resample ablation" "mean ablation" heavy-tailed activations out-of-distribution neurons | WebSearch standard | 0 new (2407.08734 opened under E1.4; 2309.05973 seen) |
| E1.3 | "optimal ablation" "mean ablation" "resample ablation" "zero ablation" interpretability | WebSearch standard | 1 (2409.09951) |
| E1.4 | (prior LIT's unopened list) Towards Best Practices of Activation Patching 2309.16042; Transformer Circuit Faithfulness Metrics 2407.08734 | direct fetch | 2 |
| E1.5 | massive activations outlier neurons confound ablation experiments random baseline interpretability | WebSearch extended | 0 new (results: 2408.17322, 2402.17762 in prior LIT; 2506.08010, 2405.19279 seen, not opened) |
| E1.6 | "mean ablation" "attention sink" OR "massive activation" OR "super weight" circuit faithfulness confound | WebSearch standard | 0 new (2407.08734 already open; 2511.13653 seen) |
| E1.7 | neuron ablation non-zero mean activation "default" value outlier neurons distort zero ablation mean ablation LLM 2025 | WebSearch extended | 2 (2608.13567, 2512.00918) |
| E1.8 | attribution patching linear approximation accuracy versus activation patching correlation MLP neurons large perturbation mean ablation | WebSearch standard | 4 (2403.00745, 2403.19647, 2508.21258, 2606.09899) |
| E1.9 | "direct effect" vs "total effect" neuron ablation first-order prediction self-repair downstream compensation 2024 2025 LLM | WebSearch standard | 1 (2402.15390; 2307.15771 and 2406.16254 already open/prior) |
| E1.10 | ablation control "random neurons" matched activation magnitude baseline inflated "high-norm" OR "high activation" neurons LLM specificity test | WebSearch extended | 0 new (2605.24846 in prior LIT; 2602.06941, 2607.20596, 2604.27401 seen) |
| E1.11 | "Anatomy of Massive Activations and Attention Sinks" ablation | WebSearch standard | 1 (2603.05498, re-opened for the sandwich-norm claim) |
| E1.12 | pochinkov peak ablation re-read for the resample result (2408.17322) | direct fetch | 1 |
| E1.13 | non-additive joint ablation of many neurons versus sum of individual effects interaction "additivity" activation patching sets of neurons | WebSearch standard | 1 (2607.01940; 2608.03629, ACL 2026 long.154 seen) |

#### E2: column-level projection edits for repetition; target selection; matched controls; presence penalty

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| E2.1 | repetition neurons language model generation looping neuron-level intervention | WebSearch standard | 3 (2606.13705, 2410.13497, 2507.07810) |
| E2.2 | reasoning model endless repetition looping thinking mechanistic direction weight edit 2025 2026 | WebSearch extended | 1 (2512.12895; 2601.05693, 2604.11791 seen, not opened; dev.to and id-times secondary reports of the editor's post, not used) |
| E2.3 | "weight orthogonalization" OR "directional ablation" direction removed from MLP output weights subset of neurons behaviour edit columns | WebSearch standard | 1 (2406.11717) |
| E2.4 | MLP value vectors cosine similarity with probe direction select neurons intervention toxicity "value vectors" ablate | WebSearch standard | 2 (2411.06424, 2401.01967) |
| E2.5 | neuron selection activation times weight alignment versus activation difference only versus weight only comparison editing behaviour LLM | WebSearch extended | 1 (2602.07356; 2602.22554, 2604.27929, EMNLP findings value neurons seen) |
| E2.6 | steering or weight edit comparison at matched KL divergence random direction control "KL-matched" OR "matched KL" baseline | WebSearch extended | 2 (2608.20569, 2602.09870) |
| E2.7 | random direction control same norm steering vector effect much smaller "random vector" "same norm" ablation edit specificity perplexity matched | WebSearch standard | 0 new (2308.10248, 2605.27681, 2606.06735 seen, not opened) |
| E2.8 | "presence penalty" Qwen3 recommended "endless repetitions" thinking mode presence_penalty 1.5 language mixing | WebSearch standard | 1 (Qwen3.5-0.8B model card README fetched from huggingface.co; mirror pages not used) |
| E2.9 | "presence penalty" OR "repetition penalty" effect on accuracy reasoning math benchmark degeneration evaluation study | WebSearch standard | 0 (2505.11225, 2602.11748, 2408.10577 seen; none measures inference-time presence penalty on MATH) |
| E2.10 | vLLM SamplingParams presence_penalty definition | WebFetch docs.vllm.ai | 1 |
| E2.11 | editor's logs: github.com/RikiyaT/lm_understand-logs exp8_math/runs/p50c/tool_calls.jsonl (line 62) and work_notes/final_report.md | direct fetch | 2 |
| E2.12 | "repeat curse" sparse autoencoder repetition features LLM deactivate | WebSearch standard | 1 (2504.14218, selection by logit difference on SAE features; not used in LIT) |
| E2.13 | "impact-matched" OR "effect-matched" OR "divergence-matched" random control intervention language model weight edit ablation specificity | WebSearch extended | 0 new (2608.20569 already read; 2602.06941, 2608.12334, 2603.22473, 2605.16222 seen) |
| E2.14 | frequency penalty presence penalty neural text degeneration repetition loops small language models side effects study | WebSearch standard | 0 new (2606.13705 already read; 2607.09791 seen, not opened) |

#### E3: partitions of a neuron's contexts by inputs; LLM-labelled vs mechanistic clusters; ARI conventions; censored onset

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| E3.1 | polysemantic neuron top-activating examples clustered by attribution or gradient vectors to separate its features mechanistic | WebSearch extended | 1 (2404.06453; 2304.09707, 2502.06809 seen) |
| E3.2 | PRISM polysemantic neuron multi-concept description clustering activating samples | WebSearch standard | 1 (2506.15538) |
| E3.3 | "input attribution" clustering neuron activations contexts "same neuron" different upstream circuits "multiple mechanisms" language model | WebSearch standard | 1 (2510.14936; 2508.15875, 2604.07615 seen) |
| E3.4 | clusters of a neuron's activating contexts semantic embedding clustering versus mechanistic attribution clustering agreement adjusted Rand index LLM | WebSearch extended | 2 (2606.08236, 2601.03671) |
| E3.5 | "feature splitting" sparse autoencoder dictionary size neuron sub-features "Towards Monosemanticity" | WebSearch standard | 1 (transformer-circuits.pub/2023/monosemantic-features) |
| E3.6 | polysemantic MLP neuron language model decomposed by upstream input features contexts grouped by which upstream components drive the neuron gradient times activation clustering 2025 | WebSearch extended | 2 (2610.24521, already-clean.goodfire.com) |
| E3.7 | Romano Vinh Bailey Verspoor "Adjusting for chance clustering comparison measures" ARI AMI unbalanced small clusters recommendation | WebSearch standard | 1 (1512.01286) |
| E3.8 | adjusted Rand index small sample size many clusters bias variance permutation null distribution Hubert Arabie expected value fixed marginals | WebSearch standard | 1 (2011.08708) |
| E3.9 | Kaplan-Meier survival analysis time to repetition onset text generation censored at max tokens language model | WebSearch standard | 1 (Nagpal 2025, chiragnagpal.github.io/papers/llm_length_kaplan_meier_25.pdf) |
| E3.10 | survival analysis "Kaplan-Meier" LLM generation length truncation censoring degeneration loop "hazard" | WebSearch standard | 0 new (2506.13593 seen) |
| E3.11 | automated neuron explanation LLM-labelled clusters compared with causal circuit clusters disagreement "explanation" faithfulness neurons activations vs attribution | WebSearch extended | 0 new (2510.14936 already read; 2604.07615 ADAG clusters neurons not contexts, seen) |
| E3.12 | adjusted mutual information versus adjusted Rand index which to report small partitions unbalanced clusters few dozen items clustering comparison guidance | WebSearch standard | 0 new (1512.01286 already read; NeurIPS 2023 p-value adjusted Rand seen) |
| E3.13 | "time-to-event" OR "survival curve" repetition onset generation tokens language model decoding censored "Kaplan" | WebSearch standard | 0 new (2608.26676, 2609.29508 seen) |

Totals: 40 queries or direct fetches (E1 13, E2 14, E3 13). Full texts fetched and read for a claim: 37 papers or pages (34 arXiv, the Towards Monosemanticity page, the Goodfire essay, the Nagpal PDF), plus the Qwen3.5-0.8B model card, the vLLM SamplingParams page and two files of the editor's released logs. Entries used are in `LIT.md`; papers opened but not used in `LIT.md`: 2401.01967 (Lee et al. 2024, the cosine selection rule that 2411.06424 revisits), 2403.19647 (Sparse Feature Circuits, App. H: attribution patching "is generally quite good, but sometimes underestimates the true IEs"), 2402.15390 (self-repair is "an imperfect, noisy process", heads only), 2507.07810, 2512.00918, 2601.03671, 2602.07356, 2504.14218, 2607.01940 (each read for its selection rule or control; none bears on a rule of the spec).

### MECHANICS (from `studies/mechanics/QUERIES.md`)

### MECHANICS literature search: queries

Run 2026-11-04 by the searcher (Opus 5.5) for `SPEC_mechanics.md` §10. Every query below was run on 2026-11-04. Engine: the WebSearch tool (mode stated), a direct fetch of a known URL, or the WebFetch tool where a site refused a plain fetch. "Opened" counts papers whose full text was fetched (arXiv HTML through pandoc, or the PDF through pdftotext), grepped and read for the claim; ids in parentheses. "Seen" means listed in results but not opened, so not cited.

Earlier reads in this repository were not repeated for the claims they already cover: `studies/reuse/results/review4/LIT_high_background.md` (Gurnee et al. 2024 §1, §4.2, §5, §6; Stolfo et al. 2024 §1 to §4; Olsson et al. 2022; Xu 2026 on OLMo-1B induction timing), `studies/instruments/LIT.md` (Hiraoka and Inui 2025 §2 to §5 for the ranking rule), `studies/neuronoff/LIT.md` (Voita et al. 2023 §2, §4.4; Gurnee et al. 2023 §5.2, §6.1; Bills et al. 2023 ablation scoring; Huang et al. 2023). Those papers were re-opened here for claims the earlier reads did not cover: Gurnee 2024 §4.3 and §5.1 to §5.3, Stolfo 2024 §6 and App. H to I, Olsson 2022's definition and anti-copying heads, Hiraoka 2025 §2.2, §3.2 and §5, Voita 2023 §5, Gurnee 2023 §1 and §5.1, Bills 2023 "Interesting neurons" and "Neurons may not be explainable".

#### A. Induction heads and MLP neurons that take part in induction or copying

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| A.1 | MLP neurons induction circuit repeated random tokens transformer language model | WebSearch standard | 2 (2406.16254, 2602.23179); 2511.05743 seen; the LessWrong post "Duplicate token neurons in the first layer of GPT-2" tried under A.12 |
| A.2 | "induction" neurons MLP "repeated sequence" second occurrence activation language model neurons | WebSearch standard | 3 (2305.19911, 2410.13497, 2507.07810) |
| A.3 | MLP neurons downstream of induction heads read induction signal "induction" neurons Pythia GPT-2 mechanistic | WebSearch standard | 2 (2607.24797, 2510.03315); 2502.14010, 2604.04756 seen |
| A.4 | induction heads layer location Llama-2-7B prefix matching score which layers 32-layer model induction heads distribution | WebSearch standard | 2 (2407.07011, 2504.03022); 2511.16893 (in prior LIT), 2607.23054 seen |
| A.5 | "in-context" repeated sequence neurons "second occurrence" OR "second repetition" MLP neuron activation increases random token sequence large language model 2025 | WebSearch extended | 1 (2503.08908) |
| A.6 | "induction neurons" language model MLP | WebSearch extended | 0 new (2601.22594, 2505.12822 seen) |
| A.7 | screen all MLP neurons repeated random token sequence first half second half activation difference position control 7B model | WebSearch extended | 0 new (every result already open) |
| A.8 | OLMo induction heads layers prefix matching OLMo-7B OLMo-2 attention heads induction score | WebSearch standard | 0 new (2504.03022 already open; it covers OLMo-2-7b) |
| A.9 | Olsson et al. 2022, In-context learning and induction heads (2209.11895) | direct fetch, PDF | 1 |
| A.10 | McDougall et al. 2023, Copy suppression (2310.04625), from `studies/reproductions/field_notes/FIELD_TRACKER.md` | direct fetch | 1 |
| A.11 | Neo, Cohen, Barez 2024 (2402.15055), surfaced by I.5 and A.3 | direct fetch | 1 |
| A.12 | greaterwrong.com and lesswrong.com, post FFLC6kaqsPtxGdpwc | direct fetch; WebFetch | 0 (greaterwrong: "the post has been deleted or moved back to the author's drafts"; lesswrong: HTTP 401). Not cited |

#### B. Universal neurons and neuron families (previous-token, position, attention-deactivation, entropy, prediction, suppression)

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| B.1 | "universal neurons in GPT2 language models" previous token neurons position neurons attention deactivation | WebSearch standard | 1 (2401.12181); 2508.00903 in prior LIT |
| B.2 | neuron taxonomy language model unigram alphabet previous-token neurons automated variance reduction test spaCy labels families | WebSearch standard | 0 new (2406.09265 seen; 2505.17936 opened under F.3) |
| B.3 | attention deactivation neurons control BOS attention of later heads MLP neuron gates attention head language model | WebSearch standard | 0 new (2606.02378 in prior LIT; 2603.09616 seen) |
| B.4 | entropy neurons suppress context copying large language models ablation 2025 | WebSearch standard | 1 (2509.10663) |
| B.5 | "Dense SAE Latents Are Features, Not Bugs" position tracking context binding entropy letter latents | WebSearch standard | 1 (2506.15679v2; the prior LIT read its abstract only) |
| B.6 | language model neurons always active dense activation non-semantic function position tracking token frequency neurons interpretability | WebSearch standard | 0 new |

#### C. Positional, n-gram and dead neurons

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| C.1 | Voita Ferrando Nalmpantis "Neurons in Large Language Models: Dead, N-gram, Positional" | WebSearch standard | 1 (2309.04827, PDF) |
| C.2 | positional neurons language model activate as function of absolute position independent of token LLaMA OPT neuron analysis | WebSearch standard | 0 new (bradlove.org blog seen) |
| C.3 | "position neurons" OR "positional neurons" LLM rotary embedding MLP neurons encode token position 2024 2025 | WebSearch standard | 0 (tutorial pages only) |

#### D. Finding neurons in a haystack

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| D.1 | Gurnee et al. 2023 (2305.01610) | direct fetch, PDF | 1 |
| D.2 | "finding neurons in a haystack" sparse probing context neurons superposition early layers Pythia | WebSearch standard | 0 new |
| D.3 | sparse probing k-sparse linear probes individual neurons features Pythia 6.9B compound word neurons polysemantic n-grams superposition | WebSearch standard | 0 new (course slides seen) |

#### E. Repetition neurons

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| E.1 | (A.2, which returned Hiraoka and Inui 2025 and Doan et al. 2025) | WebSearch standard | see A.2 |
| E.2 | repetition neurons machine translation in-context learning Wang 2024 LLaMA neurons attribution repetition | WebSearch standard | 0 new (2504.01100 seen; Wang et al. 2024 itself not returned) |
| E.3 | neurons responsible for repetitive generation degeneration LLM neuron-level analysis repeated n-gram activation increases during repetition | WebSearch standard | 0 new |

#### F. Copy suppression

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| F.1 | (A.10, the paper) | direct fetch | see A.10 |
| F.2 | anti-induction heads negative copying score repeated random tokens suppress previously seen token large models | WebSearch standard | 0 new (2509.22947, 2407.10827 seen) |
| F.3 | suppression neurons MLP suppress tokens that appeared earlier in context copy suppression neuron level language model | WebSearch standard | 2 (2406.19384, 2505.17936) |

#### G. Neurons that respond to random or shuffled token input

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| G.1 | neurons activate on random token sequences language model "random tokens" neuron activation gibberish input interpretability | WebSearch standard | 0 new (2410.16443, 2310.01870, 2304.12918, 2501.17727 seen) |
| G.2 | shuffled tokens input neuron activations language model MLP neurons insensitive to word order positional neurons shuffled text | WebSearch standard | 1 (2604.05090) |
| G.3 | "duplicate token neurons" OR "duplicate token" neurons first layer GPT-2 repeated token detector MLP | WebSearch standard | 0 (see A.12) |
| G.4 | neuron activations on random token inputs versus natural text LLM MLP neurons fire on nonsense synthetic random sequences baseline | WebSearch extended | 0 new (2309.10312 in prior LIT; 2604.06005, 2606.03990 seen) |

#### H. Polysemanticity explained by non-semantic features

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| H.1 | polysemantic neurons explained by non-semantic features token position syntax rather than meaning language model neurons | WebSearch standard | 0 new (2405.00208 seen) |
| H.2 | "polysemantic" neurons "non-semantic" OR "structural" OR "positional" feature explains top activations seemingly unrelated contexts LLM interpretability 2025 | WebSearch extended | 0 new (2605.01555 opened under I.2; 2505.11611, 2502.06809 seen) |
| H.3 | neuron top-activating examples look unrelated but share a structural property such as repetition or position rather than topic language model interpretability illusion | WebSearch standard | 0 new (2104.07143, 2311.08240, 2405.06855 seen) |

#### I. Neuron families tied to failures of automated neuron explanation

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| I.1 | Bills 2023 "language models can explain neurons" explanation score low neurons types positional repetition hard to explain | WebSearch standard | 1 (Bills et al. 2023, openaipublic.blob.core.windows.net/neuron-explainer/paper/, text read from `index.bundle.js`) |
| I.2 | automated neuron explanation failures which neurons cannot be explained in natural language non-linguistic features position token count | WebSearch extended | 3 (2610.37676, 2410.13928, 2605.01555) |
| I.3 | automated interpretability explanation quality by feature type "induction" OR "positional" OR "repetition" features poorly explained by LLM explainer sparse autoencoder | WebSearch standard | 0 new |
| I.4 | "Scoring Explanations Without Reading Them" structural shortcuts automated interpretability position | WebSearch standard | 0 new (paper fetched directly under I.2) |
| I.5 | neuron descriptions fail for in-context copying neurons explanation of neurons that depend on earlier context repeated names LLM explainer evaluation | WebSearch standard | 1 (2402.15055) |
| I.6 | Transluce scaling automatic neuron description Llama-3.1-8B descriptions quality which neurons poorly described | WebSearch standard; then WebFetch transluce.org/neuron-descriptions | 1 (Choi et al. 2024 page); 2511.08579 seen |
| I.7 | Gur-Arieh et al. 2025, output-centric feature descriptions (2501.08319), prompted by I.2's summary | direct fetch | 1 |

Totals: 44 rows (A 12, B 6, C 3, D 3, E 3, F 3, G 4, H 3, I 7; E.1 and F.1 point to rows above), of which 36 are WebSearch queries (30 standard, 6 extended: A.5, A.6, A.7, G.4, H.2, I.2). Full texts fetched and read for a claim: 27 (25 arXiv papers, the Bills et al. paper, the Transluce page); the LessWrong post could not be opened and is not cited. Entries used are in `LIT.md`. Opened but not used in `LIT.md`: 2510.03315 (first-layer context neurons from attention decomposition, GPT-2), 2607.24797 (induction ablation for a reading-system comparison, Pythia), 2610.37676 (structural shortcuts in SAE autointerp evaluation data), 2605.01555 (agentic autointerp), 2604.05090 (language-identity units under word shuffling), 2501.08319 (output-centric descriptions), 2505.17936 (enrichment and depletion neurons by input-output cosine): each read for its claim, none bears on a rule or prediction of the spec.
