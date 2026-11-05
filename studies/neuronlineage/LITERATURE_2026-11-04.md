# Literature search: neuron jobs across gemma-2b -> PaliGemma-1 -> pi0

Date: 2026-11-04. No models were run. No repo file was edited. Web, GitHub API, arXiv API and LessWrong API only.

Read tags. FULL TEXT READ = the whole paper was obtained as text with pdftotext, and I read the passage behind each claim directly; other sections were keyword-scanned, not read line by line. SUMMARY ONLY = abstract, introduction or a search summary. Claims from SUMMARY ONLY items are limited to what that level shows. REPO = number taken from an earlier repo record and not re-read here. Quotes were copied from pdftotext output, so line breaks and ligatures may differ from the typeset paper.

Starting point, not redone: `studies/unite/LITERATURE_2026-10-31.md`, `studies/relearn/literature_2026-11-02.md` (present in the tree), `studies/neuronshow/FIELD_TRACKER.md`, `studies/unite/research_notes/Recent independent AI research projects/checkpoint_priority_check.md`.

## 0. Answers in one place

| question | answer |
|---|---|
| Q1 | Yes in coarse forms, no in the form planned. Same-index tracking through one fine-tuning hop is published since 2018 (54.4% of 256 AlexNet conv5 units keep their concept label; 1711.05611). No paper found tracks per-pole activation jobs across two hops, or on any VLA using activations. |
| Q2 | No single established statistic exists. The common one is Pearson over one fixed probe set, sign-split top-k for inspection, and a rotated-basis baseline as the null. CKA, CCA and Procrustes are rotation-invariant by design, so they cannot answer a same-index question. |
| Q3 | Public paper and public code agree that no loss sits on `prefix_out`. Nothing public explains the layer 17 movement. Public `pi0.py` also omits a text loss that the pi0.5 paper states, so public code is weak evidence about the internal run. |
| Q4 | "Renaissance" as a term for this research: nothing found. The Goodfire companion paper is not out as of today. No neuron-level study of a VLA or a fine-tuned model was found in the wave after the essay. |
| Q5 | C1's plain sentence "pi0 neurons keep their text jobs although the text head fails" would be a relabel of published coarse results. C0 is open but has an expected trivial positive. C2 is open on a fine-tuning hop. Its method exists on Pythia checkpoints, and its "text job falls with share" reading is the node re-use prediction. |

## 1. Q1. Has anyone tracked individual-neuron jobs across a fine-tuning or parent-child lineage?

### Closest work

| paper | object, statistic | null | quote (section) | cell | read |
|---|---|---|---|---|---|
| Zhou, Bau, Oliva, Torralba, Interpreting Deep Visual Representations via Network Dissection, 1711.05611 ("Bau" below) | Same-index units, AlexNet conv5, ImageNet<->Places365 fine-tuning. Top-ranked Broden concept label (IoU > 0.04) at the start and the end. Also label history over fine-tuning iterations. 117 changed units classed by similarity: 47 shape, 31 texture, 18 color, 13 object, 8 no pattern | None in Sec. 3.7 | "139 out of 256 units (54.4%) at conv5 layer keep the same concepts" (Sec. 3.7). The reverse direction is 135 of 256 (52.7%) | C1 | FULL TEXT READ |
| Meftah, Semmar, Tamaazousti, Essafi, Sadat, Neural Supervised Domain Adaptation by Augmenting Pre-trained Models with Random Units, 2106.04935 | Same-index units, 200-unit biLSTM, news -> social media. "Charge" c_jj: Pearson between a unit's activations before and after fine-tuning on the target validation set. Top-k words per unit, positive and negative separately, per epoch | Off-diagonal entries of the correlation matrix, shown as a figure; no test | "every unit after fine-tuning is highly correlated with itself before fine-tuning" (results, Figure 7; statistic in Sec. 4.2.1) | C1. Closest published design to a pole tracked through a hop | FULL TEXT READ |
| Davies, Flash Interpretability, 2501.02688 | Llama 3.1 8B, up-projection neurons. Top token from weights through the LM head, pretrained vs instruct | None found in the passage read | "over 75% of neurons in the up-projection layers in the instruct model have the same top associated token" (Abstract); 75.4% in the body | C1. Weights, not activations | FULL TEXT READ for this claim; you read the rest |
| Häon, Stocking, Chuang, Tomlin, Mechanistic Interpretability for Steering VLAs, 2509.00328 | PaliGemma-3B vs a pi0-family model, down-projection value vectors. 10 per layer, meaningful if 4 of top 30 tokens share a pattern. Second measure: top-100 tokens that are action tokens, per layer | None; rate compared between two models | "less than 25% of FFN neurons being rewired for action prediction" (Sec. 1) | C1. Same parent, weights, small sample. See checkpoint warning below | FULL TEXT READ |
| Gao, Chen, Xiao, Chen, Liu, Sun, H-Neurons, 2512.01797 | Instruct -> base. Logistic probe on a neuron subset applied to base, scored by AUROC. Per-neuron parameter change from cosine distance of up and down weights, ranked | Random baseline for AUROC; rest of the neurons for the rank test. Average rank 0.483 (n.s.) to 0.971 across models | "activation magnitudes often shift significantly from pre-training to fine-tuning" (origins section, Figure 4) | C0, C1. Set level, one direction of a hop | FULL TEXT READ |
| Tanwar, Nathani, Wang, Chakraborty, Understanding the Effects of Domain Finetuning on LLMs, 2510.09359 | Llama 3, Qwen2.5, Phi-3.5, pretrained vs domain-tuned. Binary on/off neuron vector, normalised edit distance per layer, 100M tokens of PMC text | None found (keyword scan for shuffle, chance, null) | "pretrained model neurons remain largely reusable" (Sec. on edit distance, Figure 2) | C1. No job content | FULL TEXT READ |
| Herring, Naviasky, Malhotra, Targeted Neuron Modulation via Contrastive Pair Search, 2605.12290 | Base vs instruct. Overlap of (layer, neuron) pairs among top-200 by a contrast score | None for the overlap | "Only 8–29% of individual neurons survive the transition from base to instruct." (App. C.3, Table 8) | C1 pitfall. This counts membership in a selected set, not a change of job. It and Flash's 75.4% count different objects, so they do not conflict | FULL TEXT READ (a summary-only item in your brief) |
| Chopra, A Mechanistic Investigation of Supervised Fine Tuning, 2605.11426 | Gemma 3 1B, four fine-tuned children. Hidden-activation cosine at layers 7, 13, 22; SAE latent cosine | None | "the raw activation cosine similarity between the base and fine-tuned models remains high (> 0.96)" (Sec. 1). On MultiNLI: 0.996 and 0.960 raw vs 0.900 and 0.509 latent at layers 7 and 22 | C1 pitfall. Not neuron level | FULL TEXT READ |
| Si, Qin, Continual-learning rules shape representational drift, 2608.16141 | CNNs and RNNs on task sequences, fixed probe set, population-vector and tuning-curve-vector correlation by task gap | Naive sequential training and other rules as comparisons | "Mean unit activity was relatively stable, whereas the temporal tuning of individual units was more labile" (Discussion) | C1. Small networks; the probe-set design matches | FULL TEXT READ |
| Tutubalina et al., Act2Answer, 2606.19297 | 7 VLAs incl. pi0. Layerwise linear probes; retention = best above-chance action-expert probe over best above-chance backbone probe. Table 3 pi0: 64.99 backbone, 55.40 action, retention 0.3620 | Chance level | "performance declines toward the final layers used for action prediction" (RQ4) | C1. Same model, probes not units, not text | FULL TEXT READ |
| Lee, Sarao Mannelli, Clopath, Goldt, Saxe, Maslow's Hammer for Catastrophic Forgetting, ICML 2022, 2205.09029 | Teacher-student theory and data mixture. Node norms before and after the task switch; re-use vs activation of spare nodes | Theory; similarity sweep | "a trade-off between node activation and node re-use that results in worst forgetting in the intermediate regime" (Abstract; quote joined across a line break) | C0, C2. Field name for the hypothesis | FULL TEXT READ |
| Jin et al., NeuPAT, 2608.08107 | LLM -> MLLM hop. Per-neuron text and vision importance on the parent only, role per neuron, role-specific update limits | Random role assignment with the same category sizes | "some neurons are critical for preserving language capabilities, while others are more adaptive to multimodal knowledge" (Abstract). Recovers 94.5% of the language loss on 11 benchmarks | C0, C2. Does not read neuron jobs in the child | FULL TEXT READ |

**Checkpoint warning on 2509.00328.** Sec. 3.1 says "π0" and reports action tokens in value vectors. Flow pi0 has no action tokens. The paper lists pi0-FAST among action-token models, and its fine-tuning and robot sections name pi0-FAST. The paper does not say which checkpoint Figure 2 uses. In openpi, pi0-FAST's `compute_loss` runs on token logits, so gradient reaches layer 17 there. If Figure 2 is pi0-FAST, its "final layer" result cannot be carried to `pi0_base`. This reading is mine; I did not confirm it with the authors or the code.

### Checkpoint-tracking projects (one model, not a parent and child; statistics in the repo note)

Eliwat recgen-checkpoints, Xu neuron-lineage, Gao/Zhang/Chen neuron-evolution, dongerbot clean-nets, AMX07. All are REPO. The nearest published method to C2 is Eliwat: upstream drivers by direct term, Pythia-410m layer 12. Peer-reviewed universality work: Gurnee et al. 2401.12181; Nandan et al. 2508.00903 (P(universal at t2 given universal at t1), GPT-2 Small; SUMMARY ONLY).

### Named search terms with no close result

- **Rapid learning or feature reuse**, Raghu et al. 1909.09157 (SUMMARY ONLY): layer freezing with CCA and CKA. Nothing per unit in what I read.
- **What is being transferred**, Neyshabur et al. 2008.11687 (SUMMARY ONLY): module criticality and rewinding, no units.
- **Dormant neurons and plasticity loss**: tau-dormant counts in RL; 2606.24752 and the survey 2411.04832 appeared in search only (SUMMARY ONLY). No same-index job tracking found.
- **Activation maximization across training**: Zeiler and Fergus 1311.2901 and Kuntala et al. (NeurIPS workshop 2023), search summaries only. Training, not a lineage.
- **Cross-layer unit tracking**: Fernando and Guitchounts 2502.12131 on residual coordinates, and 2407.03621 on Llama 2 neuron 1512, both SUMMARY ONLY. Neither is an MLP-neuron job across layers.
- **Flash Interpretability successors**: 2604.06005 is REPO. Query 27 found no paper that continues the instruct-vs-pretrained comparison. 2509.00328 uses the same value-vector idea on a VLA.
- **Pruning analogue**: Frankle and Bau 1907.00262 (SUMMARY ONLY): "about 70% of such units learn to recognize the same concept even after 89% of parameters are pruned".

**Not found** (queries 5, 14, 15, 16, 31, 32, 33, 37, 38): activation-based per-pole job tracking across two hops; a VLA backbone compared with its parent by activations on identical inputs; any same-index study with a matched-neuron null.

## 2. Q2. How to say a unit "kept its function" under the same index

**No established standard exists.** What exists, by object:

| method | what it answers | used on | limit for a same-index question | read |
|---|---|---|---|---|
| Pearson per unit over a fixed probe set | Do the two time courses agree? | Li et al. 1511.07543; Meftah 2106.04935; Gurnee 2401.12181; Dravid et al. 2606.03990 | Depends on the probe set and its top tail | FULL TEXT READ |
| Excess correlation: max Pearson minus max Pearson to a randomly rotated layer | Is the match beyond a basis with no preferred axes? | Gurnee 2401.12181: only 1,253 of 98,304 GPT2-medium neurons above 0.5. Text: "there is no principled threshold" (Sec. 4) | Built for independent seeds, so max over neurons. A same-index version replaces the max by the diagonal. That change is unpublished as far as I found | FULL TEXT READ |
| Mutual nearest neighbour under Pearson | Which pairs match? | Li et al. (bipartite and semi-matching); Dravid (nulls: untrained networks, corrupted input alignment) | Needed only when no index correspondence exists. Still useful as a check: is the best match in the child the same index? | FULL TEXT READ |
| Concept label kept | Same dictionary concept | Bau 1711.05611 | Depends on dictionary and threshold; reports no null | FULL TEXT READ |
| Top-k overlap, sign-split | Same top contexts? | Meftah (words, by sign); AMX07 (top-30 per checkpoint, REPO) | Selection effects; see pitfalls | FULL TEXT READ |
| AUROC of a neuron or probe | Rank separation of a labelled contrast | H-Neurons 2512.01797 | Needs labels. Invariant to threshold and to linear scaling | FULL TEXT READ |
| CKA, CCA, Procrustes | Layer-level similarity | Ramasesh 2007.07400; VLA-Trace 2605.30117 (checkpoint-drift CKA on pi0.5 and OpenVLA, SUMMARY ONLY) | Rotation invariant, so they cannot see a unit | see below |
| Soft matching distance | Single-neuron tuning metric | Khosla, Williams 2311.09466 | Metric between populations, no same-index form | SUMMARY ONLY |
| Stitching | Can the next layers use this representation? | Bansal et al. 2106.07682; Csiszarik et al. 2110.14633 | Layer level. A stitch with no trained adapter is a block swap | SUMMARY ONLY |

### Published pitfalls

| pitfall | source | read |
|---|---|---|
| **Scale shift.** "activation magnitudes often shift significantly"; a fixed threshold from one model is unreliable on the other. Pearson avoids this: "it is independent of the scale of the activations of units" (Li et al., section defining correlation) | 2512.01797; 1511.07543 | FULL TEXT READ |
| **Uncentered similarity reads high.** Raw cosine stayed above 0.96 while SAE latent cosine fell to 0.509. My inference, not stated there: a large shared mean helps hold raw cosine up, so any cosine must be centered per neuron | 2605.11426 | FULL TEXT READ |
| **Selection is not function.** Top-200 overlap 8-29% while layer-level structure stays. REPO: OLMo top-1% Jaccard falls to 4.9% by 600K (2601.08383) | 2605.12290 | FULL TEXT READ |
| **Rotation.** "the effect disappears when examined at a neuron level" on permutation invariance. Baseline needed: rotated layer. Raw alignment can be lowered by superposition: "the lower measured alignment" (Liu et al. Sec. 1) | Brown et al. 2307.12941; 2604.00208; 2401.12181 | SUMMARY ONLY for the first two |
| **Layer metrics can stay flat while behaviour fails.** "CKA remains constant, while the accuracy on previous tasks drops drastically" (Csiszarik Sec. 1, citing Mirzadeh et al.). Ding et al.: CKA fails "to detect changes in all but the top 10 principal components"; CCA "is not specific"; Procrustes "consistently performs well" | 2110.14633; 2108.01661 | SUMMARY ONLY (introductions) |
| **CKA manipulation.** Value can be moved with no change in model output; sensitive to outliers and subset translation | Davari et al. 2210.16156 | SUMMARY ONLY |
| **Sparse, heavy-tailed activation.** I found no paper comparing Pearson with top-k overlap for such neurons (query 34). Neighbouring evidence: 66% of extreme examples from one document (Evidence Press, REPO); word-form identity in 57% of flagged pairs (2604.00443, REPO) | REPO | REPO |
| **Shared initialization raises the base rate.** Neyshabur: from pretrained weights, models stay "close in parameter space" (seen in the abstract only). A high diagonal alone says little. Meftah reports one with no null | 2008.11687; 2106.04935 | SUMMARY ONLY; FULL TEXT READ |

### Rewinding and swaps as interventions, per layer

| paper | intervention | result | read |
|---|---|---|---|
| Ramasesh, Dyer, Raghu 2007.07400 | After task 2, reset blocks of layers to their task 1 values, from the top vs from the bottom; layer freezing; reset-and-retrain | "forgetting is driven by the highest layers." (main text, Fig. 1) | FULL TEXT READ |
| Zhang, Bengio, Singer 1902.01996 | Re-initialize one layer after training | Layers split into robust and critical | SUMMARY ONLY |
| Neyshabur et al. 2008.11687 | Module rewinding to checkpoint 0 and criticality for fine-tuning | Higher layers "have tighter valleys" | SUMMARY ONLY (passage read) |
| Merchant et al. 2004.14448 | RSA, truncation, partial freezing on BERT | "fine-tuning primarily affects the top layers of BERT" and no catastrophic forgetting of linguistic phenomena | SUMMARY ONLY |
| Mosbach et al. 2006.04884, 2010.02616; Zhao et al. 2604.11838; Hong et al. 2410.06606 | Top-k swap to parent, WikiText-2 perplexity; first, middle, last 20% swaps; restoring last 2-3 MLP coefficient layers | See the unite and relearn tables | REPO |
| Garcia, No Free Swap, 2605.16234 | Layer swap inside one model, replacement vs interchange | Not a parent-child swap. This closes the item marked unreadable in the unite search; it is not relevant here | SUMMARY ONLY |
| Gorbett, Jana 2603.18908; Mai et al. 2603.12433; GPTailor | Linear stitching across LLMs; foundation-model stitching; layer selection across fine-tuned variants | Search or abstract level only | SUMMARY ONLY |

**Published expectation for C1 by depth.** Forgetting sits at the top layers (Ramasesh, Merchant, Si and Qin). Act2Answer finds the same shape on pi0 by probes.

## 3. Q3. How `pi0_base` was trained

**Verdict: public evidence says the loss reads action tokens only, and that the backbone starts from PaliGemma. It does not explain layer 17. I found no public statement on the backbone's last layer in `pi0_base`, no per-layer weight analysis of pi0 (query 10), and no published training recipe.**

### Established

1. **Paper.** "We only use the transformer outputs corresponding to the H noisy actions" (2410.24164 App. B; FULL TEXT READ). No auxiliary or text stage is described for pi0. 700k steps. No optimizer settings found in the paper.
2. **Code.** `compute_loss` in `src/openpi/models/pi0.py` is the same at `main` and at the public initial commit 231a1cf7 (2025-02-04): `(prefix_out, suffix_out), _ = self.PaliGemma.llm(...)` then `v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])`. `prefix_out` is unused.
3. **Which layer 17 parameters have a path to the loss (my reading of `gemma.py`).** Each expert has its own `mlp`, `attn_vec_einsum` and `pre_ffw_norm`, and `out_einsum` runs on `encoded[:, start:end]` for that expert only. Suffix queries read prefix keys and values. So at layer 17 the prefix `kv_einsum` and `pre_attention_norm` have a path. Prefix `q_einsum`, `attn_vec_einsum`, `pre_ffw_norm`, `mlp` and the prefix `final_norm` have none. KI App. B agrees on direction: "no VLM embedding attends to the action expert" (2505.23705; FULL TEXT READ; stated for that paper's model).
4. **Independent engineers read the graph the same way.** lerobot `smolvlm_with_expert.py`: `# To avoid unused params issue with distributed training`, followed by freezing the last VLM layer, `lm_head` and the final norm. Issue #4018 traces the parameter-name pattern to pi0's `paligemma_with_expert.py`. The pi0 file at ce6a26deeb itself has no such freeze. openpi `scripts/train_pytorch.py`: `find_unused_parameters=True`. A third-party PR note (#854): "Retains `find_unused_parameters=True` to support cases where certain parameters might be skipped during steps."
5. **Initialization, stated generally.** 2410.24164 Fig. 3: backbone weights "are initialized from PaliGemma". KI App. B: "initialize it with its pre-trained weights". Maintainer kpertsch, openpi #702 (2025-10-13): "It should be the vanilla Paligemma backbone, for flow VLAs we just add newly initialized weights for the action expert." Same maintainer, #436: "You can load pre-trained paligemma weights into the model during initialization".
6. **Initialization, the file.** `PaliGemmaWeightLoader` reads `gs://vertex-model-garden-paligemma-us/paligemma/pt_224.npz`. A comment on #856 (2026-10-17, written with AI assistance, not by a maintainer) says no config uses it, and I saw none in `config.py`. So it is a helper, not a record of the run. MultiNet 2512.11315 calls pt-224 "the variant used as the backbone of π0" with no source given in the passage read. The hub card tag `base_model: google/paligemma-3b-pt-224` is metadata.
7. **Public defaults, not the run's settings.** `AdamW` `weight_decay=1e-10`, `clip_gradient_norm=1.0`, `ema_decay=0.99`.
8. **Gradient does reach the last layer elsewhere in the family.** `pi0_fast.py` computes loss on token logits. The pi0.5 paper's combined loss includes a cross-entropy term over text outputs (2504.16054 Eq. 1; FULL TEXT READ).

### The limit on point 2

Public `pi0.py` with `pi05=True` has only the flow-matching term. The pi0.5 paper states a combined loss with cross-entropy on multimodal outputs. Issue #664 points at this gap ("Action-only training target"). So the public file does not contain everything PI's training used for pi0.5. That shows absence from public code is weak evidence about `pi0_base`. It does not show pi0 had such a term, and paper App. B points the other way.

### Unknown

1. Whether any term on `prefix_out` was active in the run that made `pi0_base`.
2. Which PaliGemma file initialized it, and whether any stage came before robot data.
3. Whether `lerobot/pi0_base` equals `gs://openpi-assets/checkpoints/pi0_base`. The HF blog says conversion from JAX. openpi's converter indexes all layers uniformly by `i`, so a layer-17-only error from that script is unlikely, but I could not confirm that this script made the hub file. The old lerobot converter path returned 404.
4. Maintainers gave no answer to the recipe question on #436.

### What each explanation predicts (inference, not literature)

Scale first. If 119-147 is a per-matrix Frobenius norm, per-element RMS is 0.021-0.025 for layer 17 MLP, against 0.0085-0.0135 at layers 0-16, 0.013 for o_proj and 0.0044 for q_proj (33.6M and 4.19M entries). A fresh `lecun_normal` gate or up matrix has norm 128 and a `linear` matrix about 45 (`lora.py`). So the layer 17 change is the size of a whole matrix at init, and "moved" should be checked before it is believed.

| explanation | observation that identifies it (weights only) |
|---|---|
| A. Init was not HF pt-224 | Layer 17 q, o, MLP, `post_attention_layernorm` and the final norm equal one other PaliGemma-1 file (mix-224, pt-448, and so on) to rounding error. Then every hop-2 delta must be recomputed from that file |
| B. A term on `prefix_out` existed | They match no public file, and the final norm moved too. Adam scales per parameter, and these parameters would receive only that term, so even a tiny term could move them a long way (my reading of the optimizer chain) |
| C. Scalar shrink | cos(ΔW, W) near -1 at layer 17, with the same ratio in q, o and MLP |
| D. Layer not inherited | cos(W_pi0, W_pali) near 0 at layer 17. Then neuron identity at layer 17 is lost |
| E. Port or measurement error | `gs://openpi-assets/checkpoints/pi0_base/params` differs from the hub file at layer 17, or the repo's PaliGemma load differs from `pt_224.npz` |

Under the public graph, B, C and D are not expected. These run on banked weights on an instance, not on the laptop.

## 4. Q4. "Renaissance" and the wave after the essay

**The name.** Queries 17 and 18 returned no source using "Renaissance" for this research. The Wikipedia page on polysemanticity does not contain the word. The essay HTML has one hit, in corpus text inside a neuron's example data ("...ists during the Renaissance where a black and..."), not as a term. I treat your phrase as your own description of the wave.

**Goodfire.** Research index, fetched today: newest entry is the essay, October 15, 2026, and nothing later. The essay still says "A technical companion paper will offer a more detailed account of language model neuron experiments." Footnote 3 is the only dated revision found in the first 100k characters ("Revised October 30, 2026"). By keyword search of the full HTML, the essay has no fine-tuning or lineage experiment; its one "fine-tuner" hit is a remark about gradient descent. Bushnaq et al., Interpreting Language Model Parameters, 2610.20748 (14 Oct 2026, Goodfire and MATS; SUMMARY ONLY) decomposes parameters into subcomponents and is not the companion by any statement I found. "Accelerating Interpretability" (Oct 26) is REPO.

**October 2026 to today, found with the arXiv API, GitHub and LessWrong** (abstract or title level; SUMMARY ONLY). Some items predate the essay by days; they are listed because they bear on the same question:

| item | date | what | touches lineage? |
|---|---|---|---|
| 2610.12842 Neural networks are more modular than single neurons suggest | Oct 9, v2 | Hierarchy of unit, orthogonal, linear modularity. A view against a unit-only reading | No |
| 2611.00786 The Tangled Web They Weave | Oct 31 | Directed simplicial complexes for group ablation effects | No |
| 2610.24521 Shabalin, Piotrowski | Oct 17 | REPO | No |
| 2610.35530 CANS, 2610.14519, 2610.16470 | Oct | Neuron steering and pruning | No |
| 2610.28214 Aphasia from neuronal ablation | Oct 20 | Ablation plus limited fine-tuning as compensation | Slightly |
| 2610.28189 Audio-text concept neurons | Oct 20 | Multimodal concept neurons | No |
| BurnyCoder looped-transformers repo; fgirbal/qwen-diagnosis-hub-check; FibonaAI/OpenNNAAC; physicsmonkey/neurons-clean | Oct 21-29 | Replications on finished models | No |
| LessWrong: Suddenly, Unclean; Is GPT 2XL already clean?; An Attempt at Top-down Interpretability; a post on neuron steering in Qwen 3.8 27B | Oct 22-28 | REPO for the first three | No |

**VLAs.** All found work predates the essay: 2509.00328; DR.VLA 2603.19183; 2605.17204 and 2606.00269 (SUMMARY ONLY); COAST 2605.17144 (keyword scan).

DR.VLA (Swann, McGranahan, Buurmeijer, Kennedy, Schwager, CoRL 2026; FULL TEXT READ): SAEs on pi0.5 and OpenVLA, with 32 general of 2,044 active features at PaliGemma layer 5. "most SAE features remain narrower or more episode-specific under our metrics" (Sec. on general features, Table 1). The passages read make no comparison with the parent VLM. Its subject is pi0.5, not pi0.

**Nothing found:** a neuron-level study of a fine-tuned model or VLA after October 15, or any recursive-generalization test on a lineage. Query list: 17-23, 26-28, 33, 37, the arXiv API strings, the GitHub search and the LessWrong listing in Section 7.

**Limit.** arXiv API text matching covers titles and abstracts only. A paper whose abstract uses other words would be missed.

## 5. Q5. Would C0, C1 or C2 be a relabel?

**C0, per-neuron ΔW across two hops: not found, but a positive result is likely trivial.**
- No paper correlates per-neuron change across two successive hops (queries 26, 32). Single-hop neighbours: Locate-then-Merge 2505.16703 (REPO), NeuPAT, H-Neurons.
- Keystone neurons 2605.24846 (REPO) are high-activation across tasks. Neurons that fire more could receive more gradient in both hops. That alone gives a positive correlation. A claim that the second rewrite hits the same neurons is a relabel of activation rate unless it beats a null matched on activation rate and weight norm.
- The layer 17 audit: no public analysis found. This part is novel.

**C1, pole keeps text job in pi0: the coarse claim is taken.**
- That semantic content survives while output fails is already reported on this exact model family by 2509.00328 (weights) and Act2Answer (probes). Coarser precedents: Merchant 2004.14448, Tuned Lens and Unforgettable Generalization (REPO). Same-index precedents: Bau 54.4%, Meftah.
- That retention falls toward the last layers is the published expectation, so it would not be a finding.
- What is not found: activation-based per-pole retention at every layer, on the same text, in all three models, against a matched null, set beside the cloze decoder floor. Report that number, not the sentence. A novel output would be which poles fail and whether that tracks ΔW.
- Practical risk: a high diagonal is expected from shared initialization alone, so the matched null decides whether there is a result at all.

**C2, robot jobs through shared drivers: open on a fine-tuning hop, method not new.**
- Driver overlap by direct terms is Eliwat's method on Pythia. The essay's `routes` are the finished-model form (REPO).
- "Text job falls with share" is the node re-use prediction of Lee et al., tested at the scale of a real model. Lee et al. predict worst interference at intermediate similarity, not a monotone fall. A monotone readout could miss their prediction.
- NeuPAT sorts neurons by modality on the parent. My inference: its protect-and-gain result suggests separate neurons can do the work, which runs against a shared-driver reading, at least on LLM -> MLLM. It did not test shared drivers.
- Group removal read on actions overlaps steering in 2509.00328 and DR.VLA ablation, and 2407.06488 Deactivate-Task on LLMs (SUMMARY ONLY). Those groups are chosen differently, so this part is not a relabel if chosen by shared drivers.
- Eliwat's threat applies: attention heads carried median 0.77 of a facet's direct rise, MLP neurons 0.25 (REPO). "Drivers are MLP neurons" may see a minority of the input.

## 6. What changes the design

1. **Run the layer 17 test before C0 and before reading any layer 17 pole in C1.** Table in Section 3. Result A changes every hop-2 delta, and D removes layer 17 from the lineage.
2. **Report layer 17 prefix-only parameters apart from layers 0-16 in C0.** Under the public graph their hop-2 ΔW is not a robot gradient.
3. **C0 null:** match on activation rate and weight norm. Split gate, up and down: Sun 2604.13694 and Zhu 2510.08564 (REPO) point in opposite directions on that split.
4. **C1 statistic:** centered and per sign. Pearson on the diagonal, plus a same-layer null matched on mean, sparsity and scale, plus a rotated-basis baseline (Gurnee), plus a best-match check. Do not use raw cosine, a fixed threshold, or top-k selection overlap as a primary. Fix the probe text before reading. Mask token-identity effects (2604.00443, REPO) and check document concentration (Evidence Press, REPO).
5. **Sibling controls exist in public weights.** PaliGemma mix is a transfer from the same base models with a text output: "we also provide a “mix” transfer checkpoint" and "For all transfers, we perform fine-tuning of all the model parameters" (2407.07726 Sec. 3; FULL TEXT READ for this passage). pi0-FAST base has PaliGemma initialization and a robot task with gradient to layer 17 through logits (`pi0_fast.py`). They give a positive control and a graph contrast. Whether the public mix-224 checkpoint descends from the public pt-224 file is stated at the level of base models, not by file; check that before using it as a sibling.
6. **C2 reads must include attention share,** and must allow a non-monotone shape.

## 7. Queries run, verbatim

WebSearch, with mode:

1. `openpi pi0 find_unused_parameters DistributedDataParallel last layer PaliGemma unused parameters issue` [extended]
2. `Physical Intelligence pi0 base checkpoint how trained PaliGemma weights init paligemma-3b-pt-224 "pi0_base" prefix output loss` [extended]
3. `FAST: Efficient Action Tokenization for Robot Learning Physical Intelligence arXiv π0-FAST paper` [standard]
4. `pi0 "PaliGemma" backbone last layer no gradient action expert prefix output unused weights mixture of experts blocks fine-tuning analysis` [extended]
5. `neuron-level tracking of unit function across fine-tuning same unit index top activating images pretrained versus finetuned network "unit" repurposing` [extended]
6. `Network Dissection fine-tuning concept drift units change detector after transfer learning Places to ImageNet unit evolution "fine-tuning" interpretable units` [extended]
7. `Anatomy of Catastrophic Forgetting: Hidden Representations and Task Semantics Ramasesh layerwise freezing stitching feature reuse representation change` [standard]
8. `Rapid Learning or Feature Reuse? MAML neuron-level representation CCA feature reuse versus rapid learning Raghu` [standard]
9. `"What is being transferred" in transfer learning Neyshabur module criticality layer rewinding random re-initialization fine-tuning weights stay close to initialization` [standard]
10. `π0 PaliGemma backbone weight change per layer compared to PaliGemma after robot training final layer weights moved analysis VLA forgetting layerwise delta` [extended]
11. `"Flash Interpretability" neural network` [standard]
12. `Analyzing Universal Neurons in GPT2 Language Models using Pearson Correlations excess correlation seeds` [standard]
13. `What Happens To BERT Embeddings During Fine-tuning? Merchant conservative process layer-wise partial freezing` [standard]
14. `same neuron index base model and fine-tuned language model activation correlation per neuron top activating examples preserved after instruction tuning LLM neuron identity` [extended]
15. `tuning stability individual neurons representational drift artificial neural network continual learning units keep selectivity across tasks measure` [extended]
16. `feature repurposing hidden units continual learning neurons reused for new task catastrophic forgetting unit-level analysis overwritten versus reused` [extended]
17. `"Renaissance" clean neurons neural networks interpretability neuron basis 2026` [extended]
18. `neuron interpretability renaissance "already clean" Goodfire Cammarata November 2026` [extended]
19. `Goodfire language model neurons nonlinearities circuit motifs technical paper companion Neural Networks Are Already Clean arXiv released` [extended]
20. `recursive generalization neurons language model checkpoints 2026 new paper neuron offshoot activation job` [extended]
21. `arXiv November 2026 MLP neurons language model interpretable neuron-level study "neurons" "already clean" Goodfire essay response paper` [extended]
22. `neurons vision-language-action model interpretability neuron activation robot policy language semantic neurons pi0 SmolVLA neuron-level 2026` [extended]
23. `DR.VLA vision-language-action diagnose neuron neurons` [extended]
24. `Maslow's Hammer catastrophic forgetting node re-use vs node activation Lee Goldt Saxe` [standard]
25. `model stitching large language model transformer layers base and fine-tuned stitch representations preserved language model stitching layer 2026` [extended]
26. `gradient-sparse fine-tuning neurons same neurons change repeatedly across successive fine-tuning stages parameter change concentrated neurons overlap between tasks LLM` [extended]
27. `Davies Flash Interpretability LM-head up-projection neurons follow-up "up-projection" neuron decoding token probabilities cited 2026` [extended]
28. `dormant neurons plasticity loss transformer fine-tuning language model which neurons remain active across tasks neuron recycling LLM` [extended]
29. `"Dr.VLA" OR "Dr. VLA" memorization vision-language-action model weights reconstruct arXiv` [extended]
30. `Sparse Autoencoders Reveal Interpretable and Steerable Features in VLA Models Swann Schwager arXiv` [standard]
31. `unit-level selectivity transfer learning "class selectivity" OR "unit selectivity" pretrained network fine-tuned units correlation before and after retained function` [extended]
32. `multimodal LLM neuron modality text neurons preserved after visual training same neuron LLM to VLM activation shift neuron pathway "text neurons" base LLM comparison` [extended]
33. `concept neuron preservation "fine-tuned" network concept alignment units stability pretrained to task-specific interpretability "same concept" neurons transformer 2025 2026` [extended]
34. `Pearson correlation pitfalls comparing sparse neuron activations across models outliers top-k overlap versus correlation neuron similarity measure heavy tailed activation interpretability` [extended]
35. `cross-layer unit tracking transformer same MLP neuron index different layers residual feature persists across depth neuron identity` [standard]
36. `activation maximization over training feature visualization evolution of a unit during training checkpoints stable feature fine-tune Zeiler feature evolution` [standard]
37. `pi0 VLA backbone neurons retain PaliGemma activation patterns text forgetting representation preserved despite language output lost hidden activations comparison VLM VLA same inputs` [extended]
38. `"neuron alignment" OR "neuron correspondence" fine-tuning pretrained checkpoint language model "same index" activations correlation identity shared initialization` [extended]

GitHub issue search through `gh api search/issues`: `repo:Physical-Intelligence/openpi find_unused_parameters`; `repo:Physical-Intelligence/openpi unused parameters`; `repo:Physical-Intelligence/openpi "last layer"`; `repo:Physical-Intelligence/openpi prefix_out`; `repo:Physical-Intelligence/openpi paligemma weights`; `repo:Physical-Intelligence/openpi "pi0_base" gradient`; `repo:Physical-Intelligence/openpi "final_norm"`; `repo:huggingface/lerobot pi0 unused parameters`; `repo:huggingface/lerobot find_unused_parameters`.

GitHub code search: `find_unused_parameters repo:Physical-Intelligence/openpi`.

GitHub repository search: `"already clean" neurons created:>2026-10-20`; `neuron lineage fine-tuning OR finetuning interpretability created:>2026-09-01`.

arXiv API, sorted by submission date: `ti:neurons AND (abs:language OR abs:transformer OR abs:LLM)`; `abs:"individual neurons" AND (cat:cs.LG OR cat:cs.AI OR cat:cs.CL)`; `abs:polysemantic OR abs:"recursive generalization" OR abs:"already clean"`.

LessWrong GraphQL: posts since 2026-10-20 (295 returned), title filter `clean|neuron|polysem|superposition|monosem|interpretab|renaissance|recursive gen|mechanistic`.

Pages fetched: goodfire.com/research; already-clean.goodfire.com (WebFetch to 100k characters, then full HTML by curl for keyword search); en.wikipedia.org/wiki/Polysemanticity; drvla.github.io; huggingface.co/blog/pi0.

Files read from GitHub: openpi `pi0.py` (main and 231a1cf7), `gemma.py`, `pi0_fast.py`, `lora.py`, `weight_loaders.py`, `pi0_config.py`, `optimizer.py`, `config.py`, `gemma_pytorch.py`, `pi0_pytorch.py`, `train_pytorch.py`, `convert_jax_model_to_pytorch.py`, README. lerobot `modeling_pi0.py`, `smolvlm_with_expert.py`, `paligemma_with_expert.py` at ce6a26deeb, hub `lerobot/pi0_base` card and config. Issues #436, #664, #669, #679, #701, #702, #811, #856, PR #854; lerobot #2151, #3818, #4018.

## 8. Limits of this search

- openpi has no CHANGELOG (HTTP 404). The old lerobot pi0 conversion script could not be fetched at the path tried.
- GitHub Discussions were not searched; only issues and PRs.
- `2310.12794`, fetched first for universal neurons, was the wrong paper. The right one is 2401.12181.
- 2601.18699 Imanov was opened: it reports CKA and attention drift, not neurons, on models including closed ones. The repo status DO NOT CITE stands.
- 2605.12290, DR.VLA 2603.19183 and 2601.18699 were summary-only in your brief. The first two are now read for the claims above.
- In 2605.11426 "hidden activations" are read at layers 7, 13 and 22 through GemmaScope hooks. I did not confirm the exact site, so treat it as not neuron level.
- Numbers tagged REPO were not re-read, per the brief's rule to start from those files.
- Downloads are in the scratchpad under `dl_pdf`, `dl_txt`, `dl_openpi`, `dl_q4`. No repo file was touched.
