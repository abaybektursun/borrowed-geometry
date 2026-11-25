# Research pass 6 for BYTEGRAFT, 2026-11-10 (c): results A, B and C against the literature

Scope: the three results in `JOURNAL.md` (`connector_1` = A, `pointer_1` = B, `tails_1` = C, running) and the two neuron papers
cited by Tigges et al. Pass 5 (`research_pass_2026-11-10b.md`) is not redone; its rows are cited as "held". Read levels: FULLTEXT
(all text; figures with values only in images are named in §6), MAIN BODY or the sections named, ABSTRACT. Two Opus subagents read
C1 to C5 and D1 to D2 in full from the PDF text and wrote notes with line numbers; I checked the load-bearing numbers at those lines
of the pdftotext files, which stay in the session's scratch folder (C1 L1394-1403; C2 L24-36, 185-200, 352-365, 528-545,
612-634; C3 L28-34, 189-196, 295-306, 335-370; D1 L245-253, 393-398, 1224-1228, 1473-1475, 1522-1524; D2 L470-476, 1612-1616). Everything else I read myself. Nothing here rests on a search summary
unless marked "(summary)".

## 1. Answer in ten lines

A's write is a known technique: a class-mean direction added at the final-layer state to set the next token (A2, A3); in a token host it is
a logit offset up to the final norm (A7). A raw state from another network written into a host with no training is published (A4); class-
mean letter vectors written into a subword model, after training it to hold letters, is type-level IIT (A1). Not found in this pass's 42
queries and 20 papers read: a probe's letter from a byte encoder written into a frozen host; a patching study of the row that sets the next
letter in spelling. B's form is published: per-token states, set by patching that token's own rows, decide which item the answer uses (B1 to
B3); the operand-row curve is the published "instruction onset" (B5). Not found: a "marked for editing" state in word edits; a no-map swap
from a byte model into a token model. C's nearest: about 5% of MLP neurons copied from a DPO model into its base at every step give 56 to
134% of the safety gain, against random neurons, but that fine-tune is a scale on exactly those neurons (C3). AutoDiff never patches (C1);
transcoder adapters compare with neurons on interpretability only (C2). Not found: a (layer, position, neuron) count for a full fine-tune.
For 1B neurons: uncorrected top-k fails with a norm after the MLP (D1, FVU above 1); cross-family neuron matches are a small subset (D2).

## 2. Tables

### Question 1, for A (and `connector_O`)

| row | source, URL, date | read level | what it shows, with numbers | what it changes, for which step |
|---|---|---|---|---|
| A1 | Huang, Wu, Mahowald, Potts, "Inducing Character-level Structure in Subword-based Language Models with Type-level Interchange Intervention Training", https://arxiv.org/abs/2212.09897, Findings of ACL 2023 | FULLTEXT (references skipped) | T5-small (60M) trained with IIT: each character of a subword gets a 16-d slice of the encoder's layer-1 state (256 of 512 dims); a source input's letter value is written into a base input's slot at any position, and the causal model's label trains the network (§4). Unseen tokens: slots filled with the per-letter mean vector over 2K training examples (§4.4). Sequence accuracy, subword → +IIT: reversal OOV 0.25 → 28.01, unscramble OOV 2.91 → 72.63, word search OOV 24.07 → 61.27, real spelling errors 44.85 → 51.79; mean OOV gain 28.21 points; ByT5 reversal OOV 99.09 (Table 2). IIT training costs 2.5 times the base fine-tune (App. A.4). | A, `connector_O`: a class-mean letter vector written into a subword model is published, in a model trained so the slots hold letters. This is the trained comparison. Not in it: a frozen host, a decoder-only model, a letter read from another network, a write at the row that sets the output. |
| A2 | Park, Choe, Veitch, "The Linear Representation Hypothesis and the Geometry of Large Language Models", https://arxiv.org/abs/2311.03658, ICML 2024 | §1 to 4, App. C | LLaMA-2-7B. λ(x) is the final-layer state; logits are λ(x)ᵀγ(y). Adding αλ̄_W, with λ̄_W = Cov(γ)⁻¹γ̄_W built from unembedding differences of counterfactual word pairs, for α from 0 to 0.4 moves "Long live the" from "king" to "queen" as top-1 while the King/king logit stays flat (Fig. 5, Table 1); 27 concepts, including lower⇒upper. | A: a direction written at the last layer to set the next token is the published intervention form. A's 26 class-mean rows at layer 15 are empirical estimates of such directions. |
| A3 | Im, Li, "A Unified Understanding and Evaluation of Steering Methods", https://arxiv.org/abs/2502.02716, v2 9 Jan 2026 | §1 to 2 | The mean of differences (CAA) is the optimal steering vector for moving negative examples toward positive ones (Theorem 3.1) and beats PCA (RepE) and classifier (ITI) vectors in their evaluation (stated in §1; tables not read). | A: the class-mean direction is the default choice, not a contribution. |
| A4 | Ramesh, Li, "Communicating Activations Between Language Model Agents", https://arxiv.org/abs/2501.14082, ICML 2025 | §1 to 5 | Model B's last-token state after layer j is replaced by (or summed with) model A's after layer k, k = j = 26, no task parameters. Countries game, two LLaMA-3.2-3B: silent 0.0, one model with both prompts 84.0, natural language 69.0, replace 78.0, sum 34.0 (Table 2). Across 6 model pairs with no map, replace beats natural-language debate on Biographies in all 6, but on GSM8k it loses on the LLaMA pair (64.0 against 75.0) and ties on one; it is not always above the better model alone (Qwen-2.5-1.5B → Gemma-2-2B, Biographies 73.0 against Gemma's 83.0; Table 4). 100 items per dataset. No random-vector or mismatched-donor control in the text read. | A, B: a training-free write of another network's state into a host, even across families, is published. What A has that A4 lacks: a per-item probe read, a class direction instead of a raw state, matched controls. |
| A5 | Chanin, Wilken-Smith, Dulka, Bhatnagar, Golechha, Bloom, "A is for Absorption", https://arxiv.org/abs/2409.14507, NeurIPS 2024 | §4 to 5.2 | Gemma-2-2B, first-letter in-context task, logistic probes at the word's own token. No Gemma Scope SAE latent matches the probe's F1. Removing the "starts with S" probe direction from latent 1085 removes that latent's ablation effect on " short" (Fig. 7). | A: a first-letter direction at a token's own row is causal in a token model. The row that sets the next letter during spelling is not studied. |
| A6 | Held, not re-read: Kaushal, Mahowald 2206.02608; Itzhak, Levy 2108.11193; Edman et al., CUTE 2409.15452; Hiraoka, Inui 2506.10641; Datta et al. 2604.00778 | pass 5 A; `LIT_surgery.md` §9 | Letters from embedding rows and per-layer probes; Hiraoka and Inui: letters after the first decodable from a middle "breakthrough" layer (about 0.45 of depth, LLaMA3-8B), 100 neurons per position ablated with no random comparison; Datta et al.: letter count readable at the word's last token, late MLPs suppress it (patching on counting). | A: none patches the row that sets the next letter while spelling. `connector_1`'s row swap (followed on 0.72 to 0.92 of inside-patch letters) is not in them. |
| A7 | Liu, Han, Wang, Tsvetkov, Choi, Smith, "Tuning Language Models by Proxy", https://arxiv.org/abs/2401.08565, COLM 2024 | ABSTRACT, §1 | The logit difference between a small tuned and an untuned model is added to a large model's logits at each step; it closes 88% of the gap between LLaMA2-70B and its chat version. | A, `connector_O`: the output-space form of joining a side model to a host. A write at a token model's last row is this form up to the final norm (§4). |
| A8 | Balasubramanian et al., "The Master Key Hypothesis: Unlocking Cross-Model Capability Transfer via Linear Subspace Alignment", https://arxiv.org/abs/2604.06377, v3 5 May 2026 | ABSTRACT, §1 | A capability direction (source activations with the capability minus without), aligned to a target by a low-rank linear map, added at inference: CoT from Qwen1.5-14B into 7B +12.1 on MATH; math direction Qwen3-4B-Base into 14B-Base, AGIEval Math 61.1 → 71.3 (the 14B post-trained model 67.8). | `connector_O`: moving a direction from one model to another is published with a fitted map. S + P0's class means used in O + P0 with no map is the no-map case. |
| A9 | Held: CALM 2401.02412 [full]; C2C, PLatour, Heo et al., IGC; Bolmo 2512.15586 | pass 5 B, C | Trained connectors between frozen models; S is a byte front end trained against frozen O (+1.3 CUTE at 1B). | A: the trained comparisons; unchanged. |
| A10 | Ghandeharioun, Caciularu et al., "Patchscopes", https://arxiv.org/abs/2401.06102, ICML 2024 | §4.4 | Cross-model patching within a family (Vicuna 7B → 13B) uses learned affine maps between layers; it helps entity resolution; for Pythia it does not help. | B, `connector_O`: published cross-model patches use a map. A no-map swap is expected only where the bodies are shared. |

### Question 2, for B

| row | source, URL, date | read level | what it shows, with numbers | what it changes, for which step |
|---|---|---|---|---|
| B1 | Held: Feng, Steinhardt, "How do Language Models Bind Entities in Context?", https://arxiv.org/abs/2310.17191, ICLR 2024 | pass 5 G [§1 to 5] | Binding ID vectors sit at entity and attribute token positions; mean interventions on them leave above 99% for control and below 3% for attribute and entity (Table 1); swapping them moves which entity is bound. | B: a per-token state that decides which item the answer uses, set by patching that token's own rows, is published for binding. |
| B2 | Dai, Heinzerling, Inui, "Representational Analysis of Binding in Language Models", https://arxiv.org/abs/2409.05448, EMNLP 2024 | ABSTRACT, §4.1 to 4.3 | PCA of entity-token activations gives an ordering-ID direction; adding steps along it at a box's own token makes Llama2-7B answer the 2nd, 3rd, ... attribute (Table 1; logit values in figures). | B, `pointer_2`: one direction at an item's own row that changes which item the answer takes is published. `pointer_2`'s test is this form. |
| B3 | Gur-Arieh, Geva, Geiger, "Mixing Mechanisms: How Language Models Retrieve Bound Entities In-Context", https://arxiv.org/abs/2510.06182, ICLR 2026 | §1 to 3.1, Fig. 2 | Positional, lexical and reflexive binding signals are written to entity tokens; pointers reach the last token at layers 16 to 18 (gemma-2-2b-it); 9 models, 2B to 72B, 10 tasks; a causal model mixing the three agrees 95% with the next-token distribution. | B: "which item" is carried by more than one signal at once. F's second route (clearing 4 of 8, setting 6 of 8) has this published form. |
| B4 | Held: Prakash et al., "Language Models Use Lookbacks to Track Beliefs", https://arxiv.org/abs/2505.14685, ICLR 2026 | `LIT_surgery.md` §9 [abstract, §1-2, §4] | In Llama-3-70B, source tokens hold reference IDs at layers 20 to 34; the final token gets the payload only after layer 56. | B: an address at the item's rows read late at the answer is published; `pointer_1` has the same layout (state by point 9, read at 11 to 13). |
| B5 | Pola, Balasubramanian, "Where does an LLM begin computing an instruction?", https://arxiv.org/abs/2511.10694, v2 19 Nov 2025 | FULLTEXT (appendix not read) | Prompt pairs differ only in the instruction span. Patching the keyword span's residuals flips the answer from layer 0 up to an "onset" layer, then near zero; the last context token rises only after onset, with a lower peak; a matched content control is 0 at every layer. Llama-3.2-1B/3B and 3.1-8B Instruct; key-value, quote attribution, letter selection; values in figures only. | B: `pointer_1`'s operand-row curve (follow 1.00 at input, 0.00 by point 9) is this published pattern. The per-candidate-word state is not in it. |
| B6 | Held: McDougall et al., copy suppression 2310.04625; Feucht et al., dual-route induction 2504.03022 | §9 rows | Head L10H7 in GPT-2 small lowers in-context tokens that earlier layers predict (76.9% of its effect); token induction heads copy verbatim, and ablating 32 makes Llama-3-8b paraphrase; OLMo-2-1b is among the models. | B: the copy side of word edits has published heads; neither paper has a state that marks one word to skip. |
| B7 | Prakash, Rott Shaham, Haklay, Belinkov, Bau, "Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity Tracking" (CMAP), https://arxiv.org/abs/2402.14811, ICLR 2024 | §1, §3 to 7 (§6 read again) | Head outputs of Goat-7B and FLoat-7B patched into Llama-7B on the same input; Value Fetcher heads recover the full fine-tuned accuracy (values in Fig. 4 only); "the activations of fine-tuned models are compatible with base model". | B, C: no-map patching from a fine-tune into its base is published at head level. |
| B8 | Held: Grant, MAS 2501.06164 [full]; Cárdenas 2608.16347 [full]; Oozeer et al. 2503.04429; Chen et al. 2506.06609 | pass 5 D, G; `LIT_surgery.md` §7 | Maps are fitted between models; causal transfer across architectures held for 1 of 3 pairs (23.3% against 0.0%). | B: across families a map was needed in what was read. A4 is the exception (raw last-token replace across families, no controls). |
| B9 | Held: Bolmo stage 1, 2512.15586 | `RESEARCH_bolmo.md`, pass 5 B | The encoder is trained so its output after 4 frozen body layers matches O's (L2 loss). | B: predicts `pointer_1` part 3's input cell; the cells at points 1 to 11 are not predicted by it. |

### Question 3, for C (`tails_1`)

| row | source, URL, date | read level | what it shows, with numbers | what it changes, for which step |
|---|---|---|---|---|
| C1 | Woo, "AutoDiff: A Scalable Framework for Automated Model Comparison", MIT M.Eng. thesis, May 2025, https://dspace.mit.edu/handle/1721.1/163027 | FULLTEXT (subagent) | Profiles every MLP neuron (Llama: SiLU(gate)·up) of Llama 3.1-8B base against Instruct, an AWQ copy and a "Distilled-R1" variant by per-layer activation gap (min-max normalized) on 128-token FineWeb-Edu sequences, and labels neurons with an explainer. GPT-2 check: the gap ranking finds synthetically perturbed neurons 80% of the time (Table 4.2; denominator a few neurons, not stated). No patching, no ablation, no count; "it remains primarily descriptive" (§5.3). $860 per model pair. | C: the activation-gap ranking is one arm for `tails_1` part C. The thesis gives no count and no causal test. |
| C2 | Hu, Ward, Icard, Potts, "Transcoder Adapters for Reasoning-Model Diffing", https://arxiv.org/abs/2602.20904, 24 Feb 2026 | FULLTEXT (subagent) | Qwen2.5-Math-7B → DeepSeek-R1-Distill-Qwen-7B. An adapter beside each frozen base MLP, 8,192 features × 28 layers, L0 0.1 to 10.3 per layer per token, trained on 380M tokens; the replacement model keeps the target's attention. "50–90% of accuracy gains": the denominator is not defined, values in Fig. 4 only. "2.4%" = 5,623 of 229,376 features, chosen by decoder top-10 tokens (hesitation words) and chat-template position, not by attribution; removing them: "wait" 5.5 → 0.5 per 1K tokens; adding them to the hybrid: 8.2; "even 50,000 random features" had smaller effects (Fig. 9 only). Neurons: detection score 0.80 against 0.82-0.84 for features, max-activating examples only, model not stated; reasoning class about 3% of neurons against 8.6% of features. | C: it compares adapter features with raw neurons only on interpretability scores. It does not compare how many neurons and how many features recover a behaviour, and it patches no neurons. |
| C3 | Chen, Wang et al., "Towards Understanding Safety Alignment: A Mechanistic Perspective from Safety Neurons" (v1 "Finding Safety Neurons in Large Language Models"), https://arxiv.org/abs/2406.14144, NeurIPS 2025 | FULLTEXT (subagent) | Llama2-7B, Mistral-7B, Gemma-7B, Qwen2.5-3B, each base, SFT, DPO. Unit: the MLP activation before down_proj. Rank: RMS of the SFT-minus-DPO activation on generated tokens. "Dynamic activation patching": DPO's values copied into base or SFT at every decoding step, at every position by Algorithm 1's text. About 5% of all neurons (Llama2: about 17.6k (layer, neuron) pairs, 5% of 352,256, the reader's arithmetic) gives causal effect 56 to 134% (base) and 68 to 101% (SFT) on four red-team sets (Table 1). Random neurons, same count per layer: p 1.15e-6 to 1.67e-18 (curve in Fig. 2 only). The fine-tune is (IA)3 on down_proj, one scale per neuron at the patched coordinates; full fine-tuning untested (their limitation). GSM8K falls under base patching (Mistral 0.285 → 0.125). | C: the closest published count. It is per (layer, neuron), patched at all positions, for a fine-tune whose entire change sits on the patched coordinates, so it is a best case. F is a full fine-tune. |
| C4 | Hong, Zou, Hu, Zeng, Wang, Yang, "Dissecting Fine-Tuning Unlearning in Large Language Models", https://arxiv.org/abs/2410.06606, v2 15 Oct 2024 | FULLTEXT (subagent) | LLaMA2-7B-chat and OLMo-7B unlearned by DPO or gradient difference; the original model's MLP coefficients (all units of a layer) restored into the unlearned model in 5-layer windows. Last 2 to 3 layers: knowledge-recovery score 0.8 or above (a logit-MSE ratio, not accuracy); value weights alone below 0.001; no random control; positions not stated. | C: a fine-tune's change is carried by whole-layer MLP activations in late layers, read in the reverse direction. No neuron subset. |
| C5 | Yoon et al., "Beyond Learning: A Training-Free Alternative to Model Adaptation", https://arxiv.org/abs/2602.16189, 18 Feb 2026 | FULLTEXT (subagent) | Whole Linear weight matrices (K = 8 to 128 modules) copied between Phi-3/3.5 and Gemma-2-2B/IT, ranked by gap in mean absolute output; 50 MATH-500 questions; best K chosen on the scored questions; the 300% recovery is a one-question gap; no controls, one seed. | C: module-level weight transplant; no neuron count; weak evidence. |
| C6 | Held: Sun, Zhang, Qin, Dai, Tian, "Weight Patching", https://arxiv.org/abs/2604.13694, 15 Apr 2026 | §9 [full] | Single neurons' gate row, up row and down column copied from instruct into base Llama under a fixed input; weight-ranked and activation-ranked top-20 overlap 0.34 to 0.37. | C: the weight form of a crossing event. No activation count curve in the held row. |
| C7 | Held: Panigrahi et al. 2302.06600; He et al. 2408.13656; Mukherjee et al. 2505.11711; Nief et al. 2506.20746 | §9 rows | Parameter level: at most 0.01% of parameters keep 95% of fine-tuned accuracy with a learned mask (RoBERTa); position-dependent weight grafts. | C: parameter counts are published; neuron-activation counts are not in them. |
| C8 | Held: Tigges et al. (Goodfire, §4a); Arora, Wu, Steinhardt, Schwettmann (Transluce) | `LIT_surgery.md` §4a, §9 | Within one model: 0.2 to 0.8% of active routed units recover 90% of one answer's logit margin, about 520 neurons at the current token; about 200 neurons give near-complete faithfulness on agreement (Llama 3.1 8B). | C: circuit sizes inside one model; a count between two models is not in them. |
| C9 | Held: Venhoff et al. 2510.07364; Minder et al. 2510.13900; Ward et al. 2511.06739 | §9 rows | Direction level: base models steered by one vector per reasoning category only where the thinking model disagrees recover 71.3 to 93.6% of the GSM8K gap with 4.9 to 12.2% of tokens steered (four model pairs); norm-matched random vectors −28% and −13%. | C: the direction-and-position comparison for a neuron count. |
| C10 | "NLSR: Neuron-Level Safety Realignment of LLMs Against Harmful Fine-Tuning", https://arxiv.org/abs/2412.12497, Dec 2024; "Neuron Patching: Semantic-based Neuron-level Language Model Repair for Code Generation" (MINT), https://arxiv.org/abs/2312.05356, Dec 2023 | ABSTRACT | NLSR: safety-critical neurons transplanted (weights) from a reference model restore safety after a harmful fine-tune, with no training. MINT: patching one or two neurons repairs a code model's output. | C: weight-level neuron transplants exist. No activation count was read. |

### Question 4, the two papers cited by Tigges et al.

| row | source, URL, date | read level | what it shows, with numbers | what it changes for a study using neurons of 1B dense models |
|---|---|---|---|---|
| D1 | Shabalin, Piotrowski, "Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in Disguise", https://arxiv.org/abs/2610.24521, 17 Oct 2026 (NeurIPS 2026 workshop) | FULLTEXT (subagent) | Gated-MLP dense models 1B to 27B (Gemma 2/3, Qwen 3, Llama 3.x; the 1B-scale ones Gemma 3 1B, Llama 3.2 1B, Qwen 3 1.7B, Gemma 2 2B). Each neuron is split by sign; top-k by \|a\| per token per layer, k in {32, 64, 128}. Uncorrected top-k on Gemma 3 4B: "high KL and FVU above 1", attributed to its norm after the MLP (L247-248, L1226-1227). Neurons beat transcoders on KL only after training a d_model × d_model map on the pruned output (10k steps). With no training, top-k neurons match or beat transcoders on Jacobian alignment in late layers. High activations almost always have gate > 0 and split about evenly by the sign of up (Gemma 3 4B). Without a norm after the MLP the per-layer threshold grows about 10 times with depth (Qwen 3). Neuron-copy transcoder features in late layers: 5.9% of the dictionary but 57.9% of firings at Gemma 3 1B. Sparse probing at k = 1: Llama 3.2 1B neurons 0.847 against transcoder 0.802. Bigrams: neurons 0.0% against 75.6%. No base/fine-tune pair, no OLMo, no byte model; KL values in figures only. | `tails_1` part B: keeping the strongest 8% per row with no retraining is not shown to keep KL low; in the one model with a norm after the MLP it failed. Our bodies normalize the MLP output by its RMS, so zeroing neurons rescales the kept ones (inference); the held-norm arm is required. Count sign-split units, rank per layer, not by a global threshold. Neurons are a reasonable reading basis at 1B. |
| D2 | Dravid, Bahri, Efros, Gandelsman, "Neuron Populations Exhibit Divergent Selectivity with Scale", https://arxiv.org/abs/2606.03990, 2 Jun 2026 (NeurIPS 2026 poster) | FULLTEXT (subagent); was PARTIAL in `LIT_surgery.md` §7 | Pretrained OPT, Pythia, GPT-2, Qwen2.5, 125M to 30B (1B-scale: OPT-1.3B, Pythia-1.4B, GPT2-1.5B, Qwen2.5-1.5B). Pearson correlation on 10M Pile tokens, mutual nearest neighbour (k = 1), any layer to any layer, across families. Matched ("Rosetta") neurons grow with neuron count by exponent 0.5 to 0.7 (Pythia-OPT 2.20·x^0.68); input-permutation null 20 to 100 matches; untrained networks a marginal number. Matched neurons' vocabulary-projection kurtosis rises with scale; unmatched ones stay near 0 (values in figures). The gated-MLP neuron is not defined; no causal test; no same-lineage pair. Byte-span alignment across tokenizers (App. B). | Reading: under this criterion only a small share of neurons recur across families at 1B (about 4.5%: the reader's arithmetic from the Pythia-OPT fit and the two models' published widths, 24 × 8,192 neurons; not stated in the paper). It does not bear on S, F, O, which share indices. Its byte-span pooling is the published way to compare the byte and token models neuron by neuron. |

## 3. Published, and not shown in anything read

**A, published.** A class-mean or mean-difference direction added at the final-layer state sets the next token (A2, A3). At a token
model's last row this equals an output-space offset up to the norm (A7). Class-mean letter vectors written into a subword model's
hidden state change its character answers, after IIT training (A1). Another network's raw last-token state written into a host with
no training changes answers, within and across families (A4). A direction moved between models with a fitted map (A8, A10). A
first-letter direction at a token's own row is causal (A5). Trained connectors and the byte front end itself (A9).
**A, not shown in anything read** (15 of the 42 queries were for A; 20 papers read in this pass, plus pass 5's set). A letter read by
a probe from a byte encoder's per-byte state written into a frozen host (A1 trains its host; A4 writes raw states, no probe, no
controls). A patching study of the row that sets the next letter while spelling (A5, A6). A frozen token host spelling from 26
directions found without training (`connector_O`). The row swap as a test that a host's own row sets the letter (A6 has probes and
ablations only). What is new in A is the read and the interface, not the write. At layer 15 the joined system is a probe plus a late
write; §4 says what it must beat for the word "connection" to hold.

**B, published.** Per-token states that decide which item the answer uses, set by patching that token's rows (B1), moved by one
direction at the item's row (B2), carried by several signals at once (B3), read late at the answer (B4). Patching the instruction's
own tokens flips the answer up to an onset layer, then stops working; patching the last token works only after onset (B5). Copy and copy
suppression heads (B6). No-map patching from a fine-tune into its base at head level (B7). Raw-state replacement across families
with no map (A4). Maps across families otherwise (B8). The byte encoder trained to stand in for O's embeddings (B9).
**B, not shown in anything read** (14 of the queries were for B). A state at each candidate word's own rows in a word-edit task
(delete, substitute, insert) whose clearing makes the model copy the sentence unchanged and whose setting on a second word makes it
edit both. Such a state in a byte-level model. A no-map swap of a body-row variable from a byte model into a token model at middle
layers (A4 is token to token at one layer; B7 is fine-tune to base; B8 needs maps). Whether one direction carries the state at word
rows (the B2 form, `pointer_2`).

**C, published.** Copying the raw MLP activations of about 5% of neurons from an aligned model into its base or SFT, at every
decoding step, recovers most of a safety gain, against random neurons (C3). Whole-layer MLP activations restore a fine-tune's change
in late layers (C4). Head-level patching from a fine-tune into its base (B7). Weight-level neuron and module copies (C5, C6, C10).
Parameter counts for a fine-tune (C7). Circuit sizes inside one model (C8). Direction-level transfer with a count of steered
positions (C9). Activation-gap profiling of every neuron (C1). Sparse adapter features for a fine-tune's MLP change (C2).
**C, not shown in anything read** (10 of the queries were for C). A count of (layer, position, neuron) activation events that must
cross from a full fine-tune into its base (C3's fine-tune is (IA)3; C3 counts (layer, neuron) at all positions). Neuron counts against
adapter-feature counts at equal recovery (C2). A random control matched on activation difference rather than count (C3 matches
count per layer only). Any such count in a model with a norm after the MLP (D1). The same neuron set carried from a fine-tune into
a model with another interface.

## 4. The comparisons A and C must be run against, in the field's own form

**A and `connector_O`.**
1. The probe alone, and logit fusion. Score the probe's letter as the answer (the ceiling of a last-row write), and add the probe's
   letter log-probabilities to the host's letter logits at a strength fitted on the fit half (A7's output-space form). In O + P0 the
   last body row feeds the final norm and the unembedding, so a write there is this form up to the norm. In S and F the row passes
   the local decoder, so the equivalence is a measurement, not a given. If the residual write does not beat logit fusion, A is a
   logit bias, not a connection.
2. The direction. The class mean against Park et al.'s unembedding-derived direction Cov(γ)⁻¹(γ_c − mean γ) and against the letter's
   unembedding row, all norm-matched (A2); keep the random direction and the shuffled map already run.
3. The depth. The same read written at a middle layer, on a task where the letter feeds later computation (`connector_2`, del_char at
   a named letter). A1 places letters in early layers for tasks that use them. A last-row write cannot show that a host computes
   with the letter.
4. The raw-state form (A4): the donor's whole state replacing the host's row, with a mismatched-item donor and the host feeding
   itself (pass 5's controls), at equal strength.
5. Trained forms at equal data or numbers: type-level IIT on the host (A1), CALM (A9), a LoRA trained for spelling inside the host.
6. The text route: letters separated in the prompt (A1 Table 2, GPT-3-C rows; Broken Tokens in pass 5).
Report absolute top share and whole-word accuracy with intervals, on items neither side has read.

**C (`tails_1`).**
1. The ceiling in CMAP's form (B7): F's whole MLP output per layer, and each layer alone, into S on the same input.
2. Rankings at equal M: activation gap (C1; C3's RMS of the difference on generated tokens), gradient times difference (planned),
   random neurons with the same count per layer (C3's control), and random neurons matched on the size of the difference (missing
   in C3).
3. Positions: every position (C3's Algorithm 1) against answer positions only against prompt only. Report M as (layer, position,
   neuron) events and as distinct (layer, neuron) pairs, so the number is comparable with C3's 5%.
4. The weight form at equal count: F's gate row, up row and down column copied for the same neurons (C6).
5. The direction form: one mean-difference vector per layer added where F and S disagree (C9: 71 to 94% of a gap with 5 to 12% of
   tokens), as the low-count comparison a neuron count must beat.
6. The fine-tune's form: C3's 5% comes from an (IA)3 fine-tune whose change is a scale on the patched neurons. Run the count on F
   (full) and on the rank-1 LoRA patch (low rank), and say which one the number describes.
7. The norm: with RMSNorm after the MLP, a copied activation is written by S's down_proj column and divided by the RMS of S's whole
   MLP output (D1 inference). Hold the norm scale at the donor's value as one arm (part B already plans it).
8. The output: fraction of the gap with absolute scores beside it, C3's causal-effect formula, and thin denominators flagged (C3's
   134% has a denominator of 5.0 cost units).

## 5. Queries (WebSearch, standard unless marked ext.; every string as sent)

A: `Inducing Character-level Structure in Subword-based Language Models with Type-level Interchange Intervention Training`;
`activation patching spelling task language model which layer decides the next letter mechanistic`; `steering vector spelling letters
residual stream "character" directions language model intervention`; `"A is for Absorption" first letter features sparse autoencoders
spelling task ablation`; `Communicating Activations Between Language Model Agents replace activations model A model B layer`;
`steering at the final layer adding unembedding vector of target token to residual stream raises its probability logit lens
intervention`; `linear representation hypothesis geometry large language models causal inner product unembedding representation
intervention Park Choe Veitch`; `frozen subword language model character-aware adapter improves spelling CUTE without full
fine-tuning 2025`; `how do language models spell tokens character-by-character circuit attention heads interpretability 2025 2026`;
`LLM spelling linear probe letter identity residual stream causal intervention steer which letter is generated`; `difference-in-means
steering vector class mean direction comparison steering methods unified evaluation mean of differences best`; `probe output of one
network used to steer another network hidden state training-free cross-model steering transfer`; (ext.) `adding a letter direction to a
language model's hidden state changes which character it spells; training-free character injection into a subword language model`;
`plug-in character encoder for pretrained LLM token embeddings augmented with character-level representations spelling benchmark
adapter 2025 2026 arXiv`; `"spelling" "steering" language model next character prediction intervention final layer residual stream
letter logits`.
B: `mechanistic interpretability text editing task delete word from sentence language model which token to operate on`; `Mixing
Mechanisms: How Language Models Retrieve Bound Entities In-Context positional lexical reflexive`; `representational analysis of
binding in language models ordering ID entity tokens activation patching`; `language model marks target token position residual
stream flag patching token's own activation instruction which word to modify`; `activation patching between two language models with
different tokenizers interchange intervention cross-model causal variable`; `patchscopes inspecting hidden representations
cross-model patching smaller model into larger model`; `"Where does an LLM begin computing an instruction" patching instruction
span`; `transformer mechanism select which list item to copy or skip "selective copying" positional pointer heads interpretability`;
(ext.) `interpretability of language models on string manipulation instructions remove or replace a named word, activation patching at
the target word's positions`; `mechanism language model copies sentence but omits one word, suppression of a token during copying,
induction heads skip, circuit analysis`; `How do language models bind entities in context binding ID vectors patching activations at
entity token positions swap Feng Steinhardt`; `activation patching from fine-tuned model into base model transfers task variable at
token positions base and instruct share representations residual stream swap`; `byte-level language model and subword model share
hidden states activation patching between byte model and token model interchangeable representations`; `"cross-model activation
patching" neurons fine-tuned base model` (also C); A4's search above served both A and B.
C: `Transcoder Adapters for Reasoning-Model Diffing arXiv 2602.20904`; `AutoDiff MIT thesis base fine-tuned model MLP neuron
activation difference dspace 1721.1/163027`; `finding safety neurons large language models dynamic activation patching aligned
model base model`; `neuron-level model diffing base versus fine-tuned MLP neurons activation patching number of neurons restore
behavior`; `sparse transplant fine-tuned neurons activations into base model recover fine-tuned performance fraction of neurons`;
`localizing fine-tuning to neurons instruction tuning neurons activation patching base model chat model`; `"localizing finetuned
information in transformers"`; (ext.) `patching a small number of MLP neuron activations from a fine-tuned model into its base model
recovers the fine-tuned accuracy, curve of recovery versus number of neurons patched`; `weight patching single neurons from
fine-tuned model into base model restore capability number of neurons`; `activation patching top-k neurons ranked by activation
difference between RL or SFT fine-tuned model and base, reasoning gap recovered, random neurons control`.
Question 4: `"Comparing Sparsified MLPs and Transcoders" Many Transcoder Features Are Neurons in Disguise`; `"Neuron Populations
Exhibit Divergent Selectivity with Scale" Dravid`; `Shabalin Piotrowski sparsified MLP transcoder features neurons`. The first and
third found nothing; the arXiv id 2610.24521 came from the reference list of the Goodfire post, fetched directly.
Total 42 strings, 3 in the extended mode, all on 2026-11-10. Fetches: arXiv PDFs by id (pdftotext), the Goodfire post's HTML, the
thesis through the repository's API, two abstracts through the arXiv export API. Subagents ran no searches.

## 6. What I could not open, and what was not read

- The thesis's download link returned a firewall page (HTTP 429); the same file came through the repository's API on the next try.
- Values only in figure images, so not used: C2 Figs. 2-5 and 9-12 (the 50-90% accuracies; the random-feature curve); C3 Figs. 2-11
  (the count curve and the random curve); C4 Figs. 1-3; C5 Figs. 1-3; C1's figures; D1 Figs. 2a, 3a, 3b, 12-14, 19, 25 (every
  neuron KL and FVU value); D2 Figs. 3, 4, 6, 7, 26, 28-30, 33 (scaling points; only the Pythia-OPT fit label is legible); B5 Figs.
  2-4 (flip rates); B2's logit curves; B7 Fig. 4; A2 Fig. 5 values. C2's footnote 3 is cut off in the PDF text.
- Inconsistencies noted by the readers: C3 gives 341,248 and 352,256 neurons for Llama2-7B; C3's abstract "over 90%" fails in most
  base cells of its own Table 1; D1's Tables 5 and 6 give different neuron AUCs for the same models.
- Read only in the parts named: A3 (tables not read), A7 (§2 onward not read), A8 (§2 onward not read), B2, B3, A10.
- Not read, title or search summary only (summary): Spelling Bee Embeddings 2601.18030; EXECUTE 2505.17784; AxBench 2501.17148;
  AdaRAS (neurons steered by correct-minus-incorrect difference); 2604.27115; 2608.24007; 2606.05817; 2601.07309; 2607.05587;
  selective induction heads (ICLR 2025); the LessWrong posts on function vectors as a diffing tool, on chunked neuron patching after
  bad-medical-advice fine-tuning, and "do we need sparsity afterall". Look Before You Leap 2312.10091 was opened: it patches within
  each model only, so it is not a cross-model result.
