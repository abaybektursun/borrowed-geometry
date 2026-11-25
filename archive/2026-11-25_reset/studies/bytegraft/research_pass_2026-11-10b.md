# Research pass 5 for BYTEGRAFT, 2026-11-10 (b)

The answer: no paper attaches a byte- or character-level encoder to a frozen token model through a few located connections without
end-to-end training, and none has LLM agents connect two different networks. Three parts of `GRAFT.md` are published. Learned
connections from a frozen donor into a frozen host at several depths give an ability neither has (CALM: key-value arithmetic 0.7 and
0.0 to 84.3). Lining up two networks by swapping a shared variable's value is Model Alignment Search (small networks only). Token
models' embedding rows hold which letters a token contains, but poorly where (Hiraoka and Okazaki: the N-th letter from LLaMA2-7B's
input embeddings at 51.4% by an MLP). The fact that most changes the plan: at 7B the token model trained on Bolmo's own data reaches
CUTE 72.9 against Bolmo's 78.6 (Bolmo Table 4). Most of the character skill is reachable inside a token model by training.

The step's three lines (`MISSION.md`). Conventional version: a literature review. Doing it: yes, because it is how we know what is
already published before we claim anything, and it is aimed only at topics A to G. Intention: for each idea in `GRAFT.md`, find the
paper that already did it or the exact part nobody has shown. The surprise would have been a paper that attaches a byte encoder to a
token model through a few located connections without end-to-end training, or one where LLM agents connect two networks. Neither
was found (B, C, E).

Read levels. [full]: all of the text, with tables lost to `pdftotext` named. [main body] or [§...]: the parts named. [WebFetch]: a page
read through a summarizing model, so its numbers are as that model reported them. "Not read": title, abstract or snippet only, and
nothing below rests on one. Two Opus subagents read A with F and C with G. Their text files were kept, and every number below that
came from them was checked against those files. Items already in `LIT_surgery.md` §9 or `RESEARCH_bolmo.md` are cited by name.

## A. Do token models carry the letters of their tokens, and where?

Searched (subagent strings): the titles of Kaushal and Mahowald, the Spelling Bee paper, CUTE and Shin and Kaneko; `character-level
information hidden states LLM layers spelling linear probe 2025`; `linear probe token embeddings predict letter at position i spelling
LLaMA held-out tokens`; `character knowledge OR spelling knowledge LLM layers probe subword tokens 2025`; `strawberry counting letters
mechanistic interpretability`; `Knowledge of Pretrained Language Models on Surface Information of Tokens`; `LLM spelling letters tokens
probe hidden states character position arXiv November 2026`. The last two weeks gave nothing new. Already held: Hiraoka and Inui
2506.10641 (letters after the first decodable from a middle layer, about 0.45 of depth in LLaMA3-8B), Datta et al. 2604.00778 (letter
count linearly readable above 80% at a word's final token), Word Recovery 2603.10771, SubTokenTest 2601.09089.

| paper [read level] | model | site | probe | held out how | number | control |
|---|---|---|---|---|---|---|
| Kaushal, Mahowald, 2206.02608, NAACL 2022 [full] | GPT-J, GPT-2, RoBERTa | input embeddings | MLP: is letter α in the token | 80/20, lemmas kept in one split | macro-F1 93.70 (GPT-J), 84.25 (GPT-2) (Table 1) | random embeddings 48.36 |
| Itzhak, Levy, 2108.11193, NAACL 2022 [full] | RoBERTa-L, GPT2-M | input embeddings | generative speller | 1,000 types, lemma filter | exact match 17.7, 16.5; no filter 31.8, 32.9 (Table 1) | control probe 0.0 |
| Hiraoka, Okazaki, 2402.09808, 2024 [full] | LLaMA2-7B and others | input embeddings | 3-layer MLP per position N = 1 to 10 | 10-fold over the vocabulary, random | front 51.39, back 41.93 (Table 2); far positions below 50% (Fig. 4) | CANINE, character input, 83.53 |
| Sato, Sasano, 2602.05347, Feb 2026 [full] | GPT-J, GPT-2 | input embeddings | MLP: presence, length-matched | 4:1 split | 84.0 matched, 88.0 unmatched (GPT-J) | chance 50% |
| Ciaccio et al., ACL Findings 2025 [§1 to 4.3] | Pythia-1B | whole model fine-tuned | yes/no substring | 95% unseen words | letter F1: start .97, middle .77, end .79 (Table 2) | random-init checkpoints at majority |
| Liu et al., 2212.10562, ACL 2023 [§1 to 5.2] | T5, ByT5 | frozen encoder | trained decoder spells the word | test words excluded | T5-XXL 66 on frequent words, ByT5-XXL 98 (Table 1) | |

Hiraoka and Okazaki state the reading: "pretrained embeddings store information regarding which characters are included in text but
not information regarding where characters are located within strings". Kaushal and Mahowald: "these models robustly encode
character-level information". Note that Sato and Sasano's footnote 4 disputes K&M's 93.70 average, and it is not settled. CUTE (Edman
et al., 2409.15452, EMNLP 2024) [full]: models "know the spelling of their tokens, yet fail to use this information effectively".
**What is known.** Whether a letter is present, and the first letter, are readable from token embedding rows of held-out tokens, well
above a random-embedding control. The letter at a given middle position is poorly readable from the rows (about 50% or less by an
MLP), better in middle layers (Hiraoka and Inui, held). **Not in anything read:** a linear probe for the k-th letter on lemma-disjoint
held-out words at every layer of a 1B model, and any comparison of a byte encoder's per-byte states with the body rows of the same
model. That comparison is what `letters_1` measures. **For G1:** its first half ("cannot be read from O's rows") is predicted false for
presence and first letters, and predicted true only for middle positions. The outcome `GRAFT.md` calls the surprise (letters readable
from the body rows, so the tasks lack computation) is the literature's expectation for presence and first letters. *Adopt:* (1) score
`letters_1` per position, with positions 3 to n−2 of words of 6 or more letters deciding G1; (2) a lemma-disjoint split, since the
lemma filter halves exact match in Itzhak and Levy (31.8 to 17.7); (3) an MLP probe beside the ridge probe, since every number above is
an MLP's; (4) a random-embedding control beside the shuffle. *Test:* the known answers first (first letter from O's layer 0 far above
the random-embedding control; the letter at byte k from the encoder state at byte k near 100%), then the middle-position gap.

## B. Character-level input for a token model without retraining it

Searched: `augment frozen LLM with character-level encoder adapter spelling character understanding without retraining`;
`"byte-level" encoder attached to pretrained subword language model cross-attention side input character information 2025`;
`retrofitting subword LLM character-aware embeddings token internal structure spelling fine-tuning 2024 2025 arXiv`; `frozen LLM
character-level module improves CUTE spelling character manipulation benchmark adapter 2025 2026`; `"A Family of LLMs Liberated from
Static Vocabularies" arXiv 2603.15953`.

**Bolmo, 2512.15586 v2 [read again: §3.2, §4, §5, §6.2, §7, §8, App. A, C; full text in pass 4].** Stage 1 trains the local
encoder, local decoder, boundary predictor and LM head, "keeping the global model frozen", on 9.8B tokens (§4, 7B). Its losses are L2
after n = 4 frozen body layers, an exact distillation to the subword model and a cross-entropy term (§3.2.1). Stage 2 trains every
parameter on 39.3B tokens. The mix holds 75M tokens of CUTE-style data with test words excluded, and "byte-level models otherwise do
not acquire this knowledge through our short training schedule" (App. C). CUTE at 1B: OLMo 2 27.5; after Stage 1 (body frozen,
learned boundaries) 28.8 (Table 3); Bolmo 1B 60.0 (Table 2). At 7B: Olmo 3 56.9; Olmo 3 CT, the token model trained on the same mix
for the same tokens, 72.9; Bolmo 78.6 (Table 4; Nature 54.7, 74.6, 80.9, held). On other models: "making it cheap to byteify any
subword model" (§1); Bit 4 proposes PEFT to make continued training less destructive (§8); no frozen-body or side-input design for
character tasks is tested. So a byte front end attached to a frozen token body through one cut, trained end to end on 9.8B tokens,
exists, and it is S: +1.3 CUTE over its parent. Its loss asks it to copy O, so it does not test G2. Bytes add 5.7 over the
same-data token model at 7B. *Adopt:* Olmo 3 CT as the reference for "an ability neither part has". *Test:* O with a LoRA fitted on
D_c tokens at the graft's stored numbers, on the four character tasks; if it reaches F, the graft's aim is a margin over it.

Other reads, none of which freezes the token body through training: TFree-HAT family, 2603.15953 [§3 to 4.2]: Llama 3.1 body
frozen "for the first 2,000 steps" only, 134B words (8B). BLT, 2412.09871 [§5 to 6.2, §7]: body from Llama 3.1 at a tenth of the
local rate; no character task for that model. XRayEmb, 2108.00391 [abstract, §1 to 2]: character-encoder vectors added to token
embeddings, then a second pre-training of the whole model. Inflection AI, "One Brain, Many Tongues" [WebFetch]: BLT body frozen,
local modules about 4%, no numbers. Bao et al., 2602.01007 [§1 to 3]: token models distilled into H-Net with about 125B bytes; robustness
to character noise, no editing task. **Not found:** a frozen token model given a trained character module and scored on CUTE.

## C. Composing two frozen models by learned connections

Searched (subagent): `Cache-to-Cache direct semantic communication between large language models arXiv`; `composing frozen LLMs
cross-attention anchor augmenting model follow-up to CALM 2025`; `cross-model KV cache sharing heterogeneous LLMs latent communication
projector 2026 arXiv`; `"lateral connections" between two pretrained frozen transformers`; `training-free cross-model hidden state
transfer affine map 2026`; `model stitching between language models different tokenizers different families 2025 2026`; `side network
attached to frozen LLM add new modality ladder side tuning follow-up`; `arXiv November 2026 cross-model representation transfer frozen
language models stitching latent communication`.

| method [read level] | trained | data | frozen | attach | gain | code |
|---|---|---|---|---|---|---|
| CALM, Bansal et al., 2401.02412, ICLR 2024 [full] | linear projections + cross-attention; about 1.5% of the anchor in the BERT example (App. C) | 5 to 7% of the domain corpus; arithmetic on 20% of keys | both | every 4th augmenting layer into evenly spaced anchor layers (§4) | key-value arithmetic 0.7 (aug.), 0.0 (anchor), 84.3 (Table 1); FLORES chrF 41.7 to 46.1; HumanEval 16.4 to 22.5 | unofficial only, not opened |
| C2C, Fu et al., 2510.03215, ICLR 2026 [main text, App. A.1 to A.5] | per-layer KV fuser with gates, 478M | 500k SFT samples, one epoch | both | all layers, paired from the last | Qwen3-0.6B receiver: MMLU-Redux 35.53 to 42.92; same-model sender already 42.17 (Table 6) | listed in paper |
| Heo et al., 2608.03893, Aug 2026 [main text] | none: closed-form per-head ridge map, 1.01 to 3.36B numbers | 500 sequences of 1,024 tokens | both | all target layers from top-k source layers | accuracy retained 97.6% (Qwen3 14B→32B), 41.6% (Ministral 8B→14B) (Table 1); one family only | none found |
| PLatour, Shen et al., 2611.06976, 4 Nov 2026 [§1, §4 to 8] | one zero-initialized linear map per receiver layer, 235M | GRPO on task data | both | every receiver layer, prefill | GSM8K +8.49, MATH500 +4.80; over the strongest control +0.23 and −4.05 (Table 3) | listed in paper |
| BTS, Zhang et al., 2502.00075, EMNLP 2025 [§1 to 4.3] | 4 stitch layers, 264M | 15B tokens | seed and 3 experts | after every 5 of 20 layers | average 28.1 against 25.4 for the best expert (Table 3) | none found |
| IGC, Dietz, Klakow, 2501.00684 [§3 in part, Table 1] | input and output maps around a fixed exact calculator, 17M | 10,000 samples | Llama 8B | after layer 1 | BigBench arithmetic 0.70 (fine-tuned Llama 8B) to 0.99 | |
| Chen et al., 2506.06609, NeurIPS 2025 [§1 to 3, App. A]; Oozeer et al., 2503.04429, ICML 2025 [§1, §3 to 6] | affine or autoencoder map at one layer pair | 180k samples; task activations | both | one middle layer pair | stitched loss 3.28 against 2.36 (Gemma-2 2B→9B); steering judge 2.6 against 0.0, across tokenizers 1.2 | yes |
| LST, Sung et al., 2206.06522 [abstract, §4 to 5] | side network fed from every layer, 1.74% | GLUE | backbone | every layer | memory 17.6 to 5.5 GB, GLUE 85.2 to 84.1 (Table 1) | public |

CALM's controls: a random augmenting model cuts the FLORES languages improved over the anchor from 175 to 43, and LoRA with the same
added parameters on the same data is below CALM on 5 of 6 rows and equal on CodeXGLUE (32.6, Table 5). The causal audit of KV relays
(Cheng et al., 2608.04893 [main text]) finds C2C's released projector gives true minus mismatched cache +2.0, +0.6, −1.8 across
seeds: "A large cache effect need not be a pairing effect." PLatour says gains "can be reproduced by uninformative sender signals,
self-communication, or receiver-only training". **What is done:** way 5 (a side organ with connectors at several depths, trained end
to end) is CALM's design; C2C and PLatour are its 2025 to 2026 forms. **Not done:** connectors found by local tests, a handful of
them, from a byte encoder into a token body, on character tasks; a training-free cross-family map. *Adopt:* CALM, trained end to end
at equal numbers and data, as comparison 2. Every connector claim also gets three controls: the donor states of a mismatched item,
the host feeding itself, and host-only training with the same numbers. *Test:* on one character task, the gain of the agents'
connectors over each of the three controls and over CALM at equal numbers.

## D. Finding where to connect two networks

Searched: `matching features across two language models by automated natural language explanations neuron descriptions cross-model`;
`what does one model's representation know that another's does not, conditional predictability residual information between two
networks' activations 2025`; `Moschella relative representations zero-shot model stitching anchors latent communication follow-up
language models 2025`. Held, not re-read: Git Re-Basin, Theus et al., Transport and Merge (`LIT_surgery.md` §1); CKA's failure modes
and the negative linear-bridge results (§7).

**Grant, Model Alignment Search (MAS), 2501.06164 v7, TMLR 2025 [full except references; values are in figures only].** DAS across
two models: one rotation per model, and an interchange intervention that writes a variable's subspace value from model j into model i
(eq. 6), trained on counterfactual behaviour with both models frozen and scored by interchange intervention accuracy (IIA) on
held-out interventions. Models: GRUs, LSTMs and 2-layer transformers on counting tasks, and DeepSeek-R1-Distill-Qwen-1.5B fine-tuned
toxic or non-toxic. Shown: a stitching layer reaches near-perfect transfer at rank 2 where the aligned subspace needs about 4
dimensions, because stitching can use the target's null space (§4.2); a count variable transfers between GRUs trained on different
counting tasks below DAS's ceiling (Fig. 3b); GRU-to-transformer hidden states give low IIA where CKA and RSA read high (Fig. 2b).
*Adopt:* MAS as the field's form of way 6. *Test:* see G (`pointer_1`).

**Acevedo et al., 2505.17101 v7, TMLR 07/2026 [abstract, §1 to 2, §3.1].** The Information Imbalance Δ(X → Y) is 2/(N−1) times the
mean rank in Y of each point's nearest neighbour in X: near 0 if X predicts Y, near 1 if not, and asymmetric. On the same English text,
DeepSeek-V3 and Llama3-8b predict each other best in the middle layers, and in the second half "DeepSeek-V3 representations are far
more predictive than those from Llama3-8b" (Fig. 4c). *Adopt:* Δ(donor → host) against Δ(host → donor) per layer pair as the first
cheap read for way 1. *Test:* on `letters_1`'s words, the asymmetry between encoder bytes and O's rows per O layer, expected largest
where the probe reads middle letters only on the encoder side.

Moschella et al., relative representations, 2209.15430, ICLR 2023 [§1, §5.1 to 5.2]: zero-shot stitching needs a receiver trained on
cosines to anchors (cross-architecture text encoders, TREC 75.89 stitched against 88.08 unstitched, 21.49 with absolute coordinates,
Table 5). A frozen token body is not such a receiver. LessWrong, "Explaining SAE features with foreign natural language autoencoders"
(5 June 2026) [WebFetch]: a ridge map from Qwen2.5-7B layer 20 to Gemma-3-27B layer 41 fitted on 1,000 sentences; a Gemma verbalizer
describes mapped Qwen features with lift +0.163 (0.118 to 0.207) over 45 features. The descriptions score the map; they do not make
it. **Not found:** matching units across two models by their descriptions as the matching method, with a causal test (way 3 stays
open).

## E. Agents doing the connecting

Reread first: `LIT_surgery.md` §8.6 ("None exists", 2026-11-08) and pass 4's D. Searched: `LLM agents automatically stitch or merge
two neural networks agentic model merging November 2026` (ext.); `agent-based model merging search LLM proposes merge recipe
evolutionary "agentic" merging arXiv 2026`; `LLM agent grafts circuit from one language model into another weight-space programming
cross-model transplant` (ext.); `automated neuron descriptions at scale used to align or compare two different language models neuron
labels transfer 2026` (ext.); `"weight-space programming" two models graft OR stitch OR transplant agent results November 2026` (ext.).
New since pass 4, both [WebFetch]:
- *rule-transplant* (GitHub, "work in progress (2026-11-09)", its index.html). A = Qwen3-0.6B-Base, A′ = A fine-tuned on 100 synthetic
  operators, B = Qwen3-0.6B (chat). Fable agents edit B given A, A′ and B. With the list of new symbols, 4 of 6 runs pass (new-number
  accuracy 45.3 to 71.4% against A′'s 70.8% and B's 2.4%; ability change −9.4 to +1.1). The weights-only runs keep the directions of
  A′ − A that are active on operator prompts and quiet on everyday text. Without the list, 0 of 6 pass; "4 cross-architecture runs"
  without guidance all failed. The page names the bottleneck: "finding out what was learned from the weight difference".
- *GRAFT* ("Gated Reusable Algorithms For Transformers", opsbug.com, 8 Nov 2026): two Claude Opus agents wrote a clinical formula into
  Qwen3-0.6B-Longevity as gated edits (1,957,862 weights, 166 MLP neurons, 8 heads), no gradients; held-out MAE 1.52 years against
  1.75 for gradient boosting. One model.
**Answer:** no run where agents join two different networks. The nearest moves a filtered task vector within one lineage and fails
across architectures without guidance. No work labels units at scale and uses the labels to align or connect two models.

## F. Whether the target is real

Searched (subagent): the titles of Tokenization Counts, Tokenization Falling Short, Counting Ability, Why Do LLMs Struggle to Count
Letters, BLT, CharBench; `character-level module added to frozen pretrained subword LLM CUTE`; `number tokenization single-digit vs
three-digit arithmetic pretraining`; `byte-level encoder adapter frozen subword LLM CUTE 2026`.

| paper [read level] | task | token model | byte, character or fixed tokenization |
|---|---|---|---|
| BLT, 2412.09871 [§5 to 6.2], same 1T tokens, 8B | CUTE (Table 3) | 27.5; spelling 1.1 | 54.1; spelling 99.9 |
| AU-Net, 2506.14761 [App. E] | CUTE character tasks (Table 7) | 39.3 | 42.7 |
| Bolmo [above], 7B | CUTE | Olmo 3 56.9; same data 72.9 | 78.6 |
| Singh, Strouse, 2402.14903 [main body] | 7 to 9 digit addition | GPT-3.5 75.6 (left-to-right digit groups) | 97.8 (right-to-left, forced by commas) |
| Zheng et al., Broken Tokens, 2506.19004 [§1 to 3] | Llama-3.1-8B-Instruct | counting 66.5; arithmetic 36.5 | character input 73.5; right-to-left digits 70.2 |
| Zhang et al., 2410.19730 [§1 to 5] | GPT-4o-mini counting "a", 30 to 40 letters, CoT | 2.00 | one letter per token 56.10 (Table 1) |
| Cosma et al., 2505.14172, EMNLP 2025 [full] | step at which character skill emerges | more than 750k | 77k with a 1M-parameter character module |

Against: Fu et al., 2412.18626 [main body]: GPT-4o miscounts letters in 17% of words; errors correlate with repeated letters (Spearman
0.45 to 0.72) more than with token count (0.14 to 0.30), so "tokenization is not the fundamental issue". CharBench (Uzan, Pinter,
2508.02591, AAAI 2026) [full]: on find-first, a word's number of tokens correlates r = 0.000 with accuracy on average over models,
the length of the token holding the letter −0.230 (Table 3). Broken Tokens: CUTE falls when a
token model is given character-level input (Qwen −8.8, Llama −15.3, Table 1). **Reading.** Digit arithmetic depends on how digits are
grouped (75.6 to 97.8 from grouping alone). Character editing at matched data gains 26.6 points from bytes in BLT, 3.4 in AU-Net and
5.7 in Bolmo at 7B. So "a reasoner that sees letters and digits" is real at small scale and for arithmetic. For CUTE-style editing at
7B, a token model with the task data comes close. Ours is 1B, where no same-data token number is published.

## G. Computational variables (for G5)

Searched (subagent): `"interchange intervention" between two different neural networks shared causal variable cross-model`;
`"cross-model activation patching" language models`; `same causal variable found in different language models distributed alignment
search universality across models swap`; `compiled transformer Tracr RASP module inserted into pretrained language model residual
stream`; `hand-crafted weights algorithmic circuit grafted into pretrained LLM 2025 2026`; `binding ID mechanism follow-up 2025`;
`"lookback" mechanism ordering ID pointer`; `language models counting representation causal intervention 2025 2026`.
**Within one model, variables are found and set.** DAS (Geiger et al., 2303.02536 [§1, §4 to 5]): IIA 1.00 on hierarchical equality
against 0.60 for brute-force search (Table 1), but 0.64 on a random network of width 4,096 (§4.4). Binding IDs (Feng, Steinhardt,
2310.17191 [§1 to 5]): mean interventions on binding vectors leave "above 99% for Control, and below 3% for Attribute and Entity"
(Table 1); swapping them between contexts moves which entity is bound. IOI (2211.00593, App. A): logit difference ≈ 2.31 × the
position signal + 0.99 × the token signal. Arithmetic: Kantamneni and Tegmark 2502.00873 (20 heads give 83.9% of the effect);
Nikankin et al. 2410.21272 (91% of top neurons are heuristics). Sutter et al. 2507.08802 (abstract only): unrestricted maps reach 100%
IIA on random models. **Between models:** MAS (D) swaps a count variable between toy networks; CMAP (Prakash et al., 2402.14811,
ICLR 2024 [§1, §3 to 7]) patches heads from fine-tunes into their base on the same input. Cárdenas, 2608.16347 v2 [full, pre-registered]:
injection across architectures works for 1 of 3 pairs (23.3% against 0.0%). **Written modules and trained models:** IGC (C) feeds a
fixed calculator from layer 1 with 17M trained maps; Tracr-Injection (2505.10719 [full]) fine-tunes GPT-2-large to carry a compiled
model's residual stream (in-distribution 95.0 to 99.9%, Shuffle-Dyck out of distribution 96.6 against 75.28); Neural Comprehension
(2304.01665 [§4.1, §5]) gates a compiled network at the output vocabulary (GSM8K-Hard addition 18.8 to 21.2). **Not shown:** a "which
word to edit" variable in an editing task; such a variable in a byte-level model; a swap between two pretrained models of different
families or interfaces; and G5's second part, that the top-activating text of a variable's units fails to predict a swap that the
role description predicts. *Adopt for `pointer_1`:* DAS with a rotation of small dimension. Controls: a randomly initialized copy of
F with the same procedure (DAS reaches 0.64 on random networks), and a random subspace of equal size. *Test:* IIA of the swap in F,
against both controls; then MAS from F into S at the same rows.

## What this changes in GRAFT.md

| where | change |
|---|---|
| G1 | Restate as a per-position gap: letters 3 to n−2 of words of 6 or more letters not readable from O's rows or S's body rows at any layer at the encoder's level. Presence and first letter are known to be readable from token rows (Kaushal and Mahowald; Hiraoka and Okazaki); refuted if the middle letters read as well from the body as from the encoder. |
| `letters_1` | Keep (ten GPU-minutes, and no paper compares a byte encoder with its body). Add: per-position scoring, a lemma-disjoint split, an MLP probe beside ridge, a random-embedding control; known answers first. Rewrite the surprise line: "letters readable from O's rows" is expected for presence and first letters; the surprise is middle letters readable everywhere. |
| Mission, "an ability neither part has" | At 7B a token model trained on Bolmo's data reaches CUTE 72.9 against 78.6 (Bolmo Table 4). Add O + LoRA fitted on D_c tokens at equal numbers as a comparison, and state the aim as a margin over it. Digit arithmetic is the cleaner target (75.6 to 97.8 from digit grouping alone). |
| Comparison 2 | Name it CALM, in its form: projections and cross-attention from every 4th donor layer into evenly spaced host layers, both frozen, trained end to end at equal numbers and data. |
| Every connector test | Add the three controls from the KV-relay audit and PLatour: a mismatched item's donor states, the host feeding itself, host-only training with the same numbers. Add CALM's random-donor control: an untrained encoder of the same shape. |
| Way 5 | Say it is published as CALM, and that the new part is connectors found by local tests, few of them, byte to token, on character tasks. |
| Way 6 and G5 | Way 6 is Model Alignment Search (small networks, fine-tunes of one base). Within-model swaps are DAS and binding IDs, so `pointer_1` uses DAS. New: a "which word" variable in an editing task in a byte model, a swap across interfaces, and the text-against-role test of G5's second part. |
| `pointer_1` | Add a randomly initialized copy of F as a control and keep the rotation small (DAS reads 0.64 on random networks; unrestricted maps reach 100%). |
| Way 1 | First read: the Information Imbalance asymmetry between donor and host per layer pair (2505.17101), before any connector. |
| Claim wording, "no end-to-end training" | Cite the nearest: a closed-form ridge map of all KV layers within one family (2608.03893, 1.01 to 3.36B numbers), IGC (17M trained maps around a fixed module), Bolmo Stage 1 (S itself: a byte front end trained against frozen O, +1.3 CUTE). Ours: a few located connections, found locally, across a byte/token interface. |

## Not read

TIPA 2411.17679 (snippets: a reverse-character-prediction fine-tune); EXECUTE 2505.17784; the EvaByte blog; MambaByte; 2409.17391,
2602.10416, 2603.27859, 2502.08180, 2604.17105 (snippets); Order IDs 2505.14685 and 2510.06182, causal abstraction 2301.04709,
Sutter et al. 2507.08802, RASP 2106.06981, Tracr 2301.05062, InterpBench 2407.14494, 2603.18908, 2608.13317, 2609.32259, 2611.08133,
2603.30002 (abstracts); 2607.28979 (downloaded, not opened); 2606.03280 (summary only); 2601.06123, 2610.26840, 2610.41751, 2610.16165,
2605.11167, 2511.03945, 2608.09521, 2609.11365, X-Fusion 2504.20996, 2511.17699, 2605.09239, 2606.08644, 2610.11358 (snippets); the
CALM repositories (google-deepmind/calm, an unofficial PyTorch port), not opened; Gurnee et al. universal neurons and Lan et al.
universal SAE features (held at PARTIAL and ABSTRACT in `LIT_surgery.md` §7, not re-read).
