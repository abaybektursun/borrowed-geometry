Claim 1 NARROWED (2608.27115 §5 patches residuals between two models with different tokenizers at word positions found per tokenizer, but through a rotation fitted between independently trained bodies, and the raw unrotated residual falls below chance; 2501.14082 §4 writes one model's last-token state into another model with a different tokenizer and no map, at the last token only; neither joins a byte-level and a subword model, matches rows by character span along the sequence, or patches head outputs); claim 2 NARROWED (2406.14144 §3.2 runs a fine-tuned donor beside its base at every decoding step and replaces the activations of about 5% of MLP neurons, scored as a fraction of the fine-tune's gain; it patches neurons, not heads, uses one tokenizer, an (IA)3 fine-tune, and has no LoRA trained on the host as comparison); claim 3 NOT FOUND (10 queries this pass, 15 in pass 6); claim 4 NARROWED (inside one model, Patchscopes §5, back-patching 2406.12775 and CoT-state patching 2604.23351 Table 2 produce answers the plain run does not; across models, 2501.14082 Table 4 scores above both single models on most pairs with no map; none reports items that both models miss, read from one model's middle rows by the other model's later layers); claim 5 NOT FOUND (13 queries; nearest is an evolutionary search over layer paths between two fine-tunes of one base, 2403.13187, with no LLM agent and no local tests).

# Research pass 7 for BYTEGRAFT, 2026-11-11 (a): five novelty claims against the literature

Scope: try to kill the five claims named in the brief. Pass 6 (`research_pass_2026-11-10c.md`) and `GRAFT.md` lines 368 to 430 were read
first; their rows are cited as "held" and not re-read unless stated. Read levels: FULL (all text; values only in figure images not
used), PARTIAL (the sections named), ABSTRACT (arXiv abstract only), SUMMARY (search-result or fetch-tool summary only; no claim beyond
it). PDFs were fetched from arXiv and converted with pdftotext; the text files stay in the session scratch folder. Nothing in this
file rests on a search summary unless marked SUMMARY. 63 web searches and 13 arXiv listing queries (sorted by submission date) were
sent on 2026-11-11; 15 PDFs and about 29 arXiv abstracts were read; one blog post was read through a fetch tool.

## 1. Claim 1: patching between models with different tokenizations, rows matched by character span, no learned map

| row | paper | year | read | what it does | what separates it from claim 1 |
|---|---|---|---|---|---|
| 1a | "Cross-Lingual Alignment Without Joint Training", arXiv 2608.27115 | 2026 | PARTIAL (abstract, §5, App. G) | Monolingual Goldfish models (12 blocks, width 768, a separate vocabulary per language; App. G). The English model's residual at the country word's last subword (found per tokenizer by a verb-marker rule) is rotated by a Procrustes map fitted on parallel sentences and written into the German, French, Spanish, Japanese or Chinese model at its own country position, for every layer from j to 12. Directional success 66 to 85% against a 76 to 98% same-model ceiling, shuffled Gaussian near 50%, the unrotated residual "clearly below chance" (§5.2; n = 870 pairs per cell). A single-layer last-token patch moved log p by about +0.07 nat only (App. G). | Different tokenizers and position matching by word are shown. A map is required because the bodies are independent; the raw residual fails. Not shown: a byte model and a subword model, a shared body, rows matched by character span at every position, head outputs. |
| 1b | Ramesh, Li, "Communicating Activations Between Language Model Agents", arXiv 2501.14082 | 2025 | held (pass 6 A4) + §4 and Table 4 re-read | Model B's last-token state at one layer is replaced by model A's, "without training W", across Qwen-2.5, Gemma-2 and LLaMA-3 families, which differ in tokenizer (§4: "irrespective of model architecture, size, tokenizer"). | No map across tokenizers is shown, but at the last token of the prompt only, at one layer pair, with residual states, and with no position matching. Claim 1 matches every row by character span and writes head outputs. |
| 1c | Armstrong, Ayoobi, Mukherjee, "Thinking in Different Spaces", arXiv 2603.20406 | 2026 | FULL | 20 teacher-student pairs across families (Table 1). A Ridge map (λ = 0.1, fitted on 70% of 817 TruthfulQA questions) takes the teacher's final-token state into the student's space; the student's final-token state is blended with it during generation (§4.4, App. I). | Different tokenizers bridged at the final token only, with a fitted map. No character alignment, no shared body. |
| 1d | Ghandeharioun et al., "Patchscopes", arXiv 2401.06102 | 2024 | PARTIAL (§4.4, §5) | Cross-model patching Vicuna 7B → 13B and within Pythia uses affine maps learned between layers (§4.4). | Same family and tokenizer; a map is learned. |
| 1e | Row-matching method: cross-tokenizer distillation (DSKD exact token match; SRA 2605.01205 LCS span alignment; ALM 2503.20083 chunk alignment) and Dravid et al. 2606.03990 App. B byte-span pooling | 2025-26 | SUMMARY (DSKD, SRA); ALM, Dravid held (`LIT_surgery.md` §5, §7) | Tokens of two tokenizers are lined up by shared text spans or byte boundaries, for distillation losses or for neuron correlation. | The alignment method itself is published. None uses it to patch activations. |

Not found in any search: a patching study on Bolmo, BLT, ByT5, CANINE or MegaByte; a patch between a byteified model and its source model.
The newest byteified model (Qwen3.8-27B to 384 byte symbols, arXiv 2611.13607, 10 Nov 2026, ABSTRACT) reports no patching.

## 2. Claim 2: a donor beside the host at every decoding step, head outputs replaced, scored as accuracy against a host LoRA

| row | paper | year | read | what it does | what separates it from claim 2 |
|---|---|---|---|---|---|
| 2a | Chen, Wang et al., "Towards Understanding Safety Alignment ... Safety Neurons", arXiv 2406.14144 | 2024-25 | held (pass 6 C3, FULL by subagent) + §3.2 re-read | "Dynamic activation patching": at each step, run M2 (DPO model) on the current text, cache the chosen neurons, run M1 (base or SFT) with those neurons replaced, append the next token, repeat (§3.2). About 5% of neurons give causal effect 56 to 134% of the gain on base (Table 1, held). The fine-tune is (IA)3 on the MLP (§4). | The co-running donor at every step is published. Not in it: head outputs, a donor with another interface, task accuracy against a LoRA trained on the host. Its fine-tune only rescales the patched neurons. |
| 2b | Prakash et al., CMAP, "Fine-Tuning Enhances Existing Mechanisms", arXiv 2402.14811 | 2024 | held (pass 6 B7) | Head outputs of Goat-7B and FLoat-7B patched into Llama-7B on the same input; "patching Value Fetcher heads can solely improve the performance of Llama-7B to that of Goat-7B and FLoat-7B" (§6). | Heads from a fine-tune into its base are published, on a one-token entity-tracking answer, not over free-running generation, same tokenizer, no LoRA comparison. |
| 2c | 2603.20406 (row 1c) | 2026 | FULL | Teacher state blended into the student at the final position during greedy generation; correction rates on items the teacher gets right and the student gets wrong: 14.0 to 50.0% TruthfulQA (mean 25.2%), 8.5 to 43.3% GSM8K (mean 25.5%) (§5.4, §5.6). | The teacher vector is computed once from the prompt, not by a co-running donor; a fitted map; each cell is the maximum over 16 layer pairs × 8 strengths (Fig. 1 caption); no behavioural random-vector control in the text; no LoRA comparison. |
| 2d | Ghosh, "Function vectors as a model diffing tool: 17 heads repair a bad fine-tune", LessWrong, 6 Aug 2026 | 2026 | SUMMARY (fetch tool) | 17 heads in layers 12 to 19, chosen by a greedy search over 1,008 units, carry the clean model's activations into a bad-medical-advice LoRA model; a judge on 36 held-out questions gives safe/borderline/unsafe 27/8/1 for the patched model against 3/4/29 unpatched and 30/5/1 clean. Baselines: few-shot, system prompt, one direction; no LoRA baseline. | Heads, judged on generated text, but the donor is the untuned model (repair, not skill transfer), one tokenizer; whether patching runs at every decoding step is not stated in the summary. |
| 2e | Command-V, arXiv 2506.19140; Oozeer et al. 2503.04429 (held) | 2025 | ABSTRACT; held | A donor's trained residual adapter is pasted into a recipient through linear converters fitted on a prompt set (Command-V); autoencoder maps between activation spaces (Oozeer). | Transfers a trained adapter or uses fitted maps; not a co-running fine-tuned donor. |

Nearby comparisons a reviewer will name: proxy tuning (2401.08565, held A7) is the logit form of a co-running donor; Wang, Engels et al.
2507.08218 (ABSTRACT) report that for out-of-context reasoning tasks a LoRA fine-tune "essentially adds a constant steering vector". Not
found: a host LoRA as the comparison for any activation transfer from a fine-tuned donor.

## 3. Claim 3: a per-letter or per-digit read from a byte encoder written into a frozen subword model

| row | paper | year | read | what it does | what separates it from claim 3 |
|---|---|---|---|---|---|
| 3a | Huang, Wu, Mahowald, Potts, type-level IIT, arXiv 2212.09897 | 2023 | held (pass 6 A1, FULL) | T5-small trained so 16-d slots of a layer-1 state hold each character; unseen tokens get per-letter mean vectors; OOV gains of 28.21 points on average (Table 2, held). | The host is trained; letters come from the host's own slots, not from another network. |
| 3b | Rabe, Clymo, Dong, "Spelling Bee Embeddings", arXiv 2601.18030 | 2026 | PARTIAL (abstract, §1 to 3) | Each token embedding is averaged with a sum of RoPE-positioned byte embeddings for the token's first 16 bytes; models of 40M to 800M parameters are trained with it. | Trained from scratch; an input-layer change, not a write into a frozen host. |
| 3c | XRayEmb, arXiv 2108.00391; "The Strawberry Problem", arXiv 2505.14172 | 2021; 2025 | ABSTRACT | A character encoder's vectors added to pretrained token embeddings (XRayEmb); a small cross-attention from each token to its characters (Strawberry). | Trained encoders or trained architectures. |
| 3d | Levy, Geva, "Language Models Encode Numbers Using Digit Representations in Base 10", arXiv 2410.11781 | 2024 | PARTIAL (§3.3) | Circular per-digit probes on Llama 3 8B; moving a number's layer-3 state along one digit's probe gives the exact intended digit (+5 mod 10) 15% (hundreds), 10% (tens), 15% (units) of the time; random baseline 0.1% (§3.3). | A probe-defined write, but inside one model, read and written in the same network. |
| 3e | Held: A is for Absorption 2409.14507; Hiraoka, Inui 2506.10641; Datta et al. 2604.00778 | | pass 6 A5, A6 | First-letter directions causal at a token's row; letters decodable at middle layers; counts readable then suppressed late. | Single model; no cross-network write. |

Not found: a frozen host receiving letters or digits read by a probe from another network (byte or character), trained or not.

## 4. Claim 4: a joined system outputs an answer that neither model outputs

| row | paper | year | read | what it does | what separates it from claim 4 |
|---|---|---|---|---|---|
| 4a | Patchscopes, arXiv 2401.06102 | 2024 | PARTIAL (§4.4, §5) | CoT Patchscope: within Vicuna 13B, the last-token state of the first-hop phrase is patched into the last token of the second-hop phrase, with attention masked between the two; on 46 two-hop queries accuracy is 19.57% vanilla, 35.71% CoT, 50% patched, where a query counts as solved if any (layer, layer) pair works (§5). §4.4 proposes a larger model to decode a smaller model's states (affine map, same family). | Answers the plain run does not give, but inside one model, with an oracle over layer pairs. Cross-model use is for inspection, not task accuracy. |
| 4b | Biran et al., "Hopping Too Late", arXiv 2406.12775 | 2024 | PARTIAL (abstract, §1) | Back-patching a later-layer state into an earlier layer of the same forward pass; "up to 66% of incorrect cases" are corrected "when choosing the optimal source and target layers" (§1). | One model; oracle layer choice. |
| 4c | "When Chain-of-Thought Fails, the Solution Hides in the Hidden States", arXiv 2604.23351 | 2026 | PARTIAL (abstract, §3, §4) | A CoT run's token state replaces the final-token state of a direct-answer run of the same model. Table 2: LLaMA 3.1 8B CoT 84.6, direct 8.7, recoverability 99.5; Qwen 2.5 7B 89.2, 19.8, 99.7. | Recoverability counts an item solved if any of up to N_CoT × L/2 patches works (§3.4), so it is a best-of-many score. One model, two prompts. |
| 4d | 2501.14082 (row 1b), Table 4 | 2025 | held + Table 4 re-read | Across families, no map: "AC ... beats both individual models for 4/5 of the 6 model pairs on Biographies/GSM8k respectively" (§4). Example row, GSM8k: Qwen-2.5-1.5B 20.0, Gemma-2-2B 45.0, joined 55.0 (Table 4). | Aggregate scores above both models, not items both models miss; last-token state only; no reading of a property one model holds but does not say. |
| 4e | Zhou, "Same Targets, Different Computation", arXiv 2605.07284 | 2026 | PARTIAL (§1 to 3.1) | Four-cell crossing of base or descendant upstream state (boundary at layer 19 of 32) with base or descendant late stack, at the first token where the two disagree. OpenMath2's late stack moves the target margin +3.430 logits after base state and +3.275 after its own (§3.1). | Late layers of another model read the first model's state, but it measures logit margins toward the descendant's token, not answers neither model gives; same architecture and tokenizer. |

Also relevant: Ventriloquist LLMs 2603.18908 (held; an affine map lets one model's final states be decoded by another's head; compatibility sits
in the last one or two layers); layer swapping between two fine-tunes of one base beats both experts on MGSM by 10% (2410.01335, ABSTRACT,
weights); 2604.08335 (ABSTRACT) joins five frozen models by 17.6M trained projection parameters and beats the best single model by 11.4
points on ARC-Challenge. The gap between what a probe reads and what a model says is published (Inside-Out 2503.15299, SUMMARY; character
counts encoded early and suppressed late, 2604.00778, held).

## 5. Claim 5: LLM agents that find or build connections between two networks with local tests

| row | paper | year | read | what it does | what separates it from claim 5 |
|---|---|---|---|---|---|
| 5a | Akiba et al., "Evolutionary Optimization of Model Merging Recipes", arXiv 2403.13187 | 2024 | PARTIAL (§2.2, §3.1, Table 1) | Data-flow-space merging: CMA-ES (100 generations, population 128) chooses which layers of two fine-tunes of Mistral-7B a token passes through and a scaling for each hop, scored on task accuracy; model A's tokenizer and embeddings (§3.1.1). MGSM-JA: sources 9.6, 18.4, 30.0; DFS merge 36.4; PS+DFS 55.2 (Table 1). | Joins two networks' layers with no gradient training, but by black-box evolution on end-to-end accuracy, not LLM agents with local tests; one base model, one tokenizer. |
| 5b | "Building and evaluating model diffing agents" (Google DeepMind interpretability team, Alignment Forum post) | 2026 | SUMMARY | An auditor agent finds and validates behavioural differences between two models from their outputs. | Compares two models; builds no connection. |
| 5c | "Pitfalls in Evaluating Interpretability Agents", arXiv 2603.20101; Marin-Llobet, Ferrando, arXiv 2605.01555 | 2026 | ABSTRACT | Research agents design experiments and refine hypotheses about circuits or features. | One model. |
| 5d | DiffGraph, arXiv 2603.20470; ARM, arXiv 2601.07309 | 2026 | ABSTRACT | An agent-driven graph merges online text-to-image expert models (DiffGraph); MLP neurons copied from expert fine-tunes into a merged backbone, by activation analysis (ARM, not agent-driven). | Weight merging of models that share a base. |
| 5e | Held: the GRAFT post (8 Nov 2026) and rule-transplant (9 Nov 2026) | | `GRAFT.md` pass 5 list; `LIT_surgery.md` §8.6 | Agents write algorithms into one model's weights; agents move a fine-tune's change within one lineage; across architectures it failed without guidance. | No connection between two networks with different interfaces. |

Not found: an LLM agent proposing and testing a patch, stitch or connector between two models.

## 6. Queries (WebSearch, standard unless marked ext.; strings as sent)

Claim 1 (15 web + 7 listing): `cross-tokenizer activation patching between models with different tokenizers`; `activation patching byte-level model
into subword model interpretability`; `"Byte Latent Transformer" interpretability patches representations probing`; `model stitching
across tokenizers language models character offsets alignment hidden states`; `character-level model and subword model representation
transfer intervention shared hidden states`; `byteified language model converted from subword model interpretability compare internal
states`; `cross-tokenizer knowledge distillation hidden state alignment token spans dual-space`; `interchange intervention across two
models different tokenization causal abstraction alignment`; `steering vector transfer across language models with different
tokenizers no training`; `ByT5 CANINE MEGABYTE mechanistic interpretability activation patching character-level transformer`; `Bolmo
byte-level model subword model same global transformer swap representations`; (ext.) `"cross-model" patching heterogeneous vocabularies
hidden state ensemble character span alignment 2026`; `patching residual stream from one language model into another with different
vocabulary flips prediction Procrustes`; `byte-level and BPE language models share features sparse autoencoder crosscoder
tokenizer-agnostic comparison`; `byteification Nature subword LLMs byte-level language models that see every letter`. arXiv listing:
`abs:"activation patching" AND abs:tokenizer`; `abs:"cross-model" AND abs:patching`; `abs:byte AND abs:subword AND abs:patching`;
`abs:"cross-tokenizer"`; `abs:byteifying`; `abs:byteification`; `abs:"model stitching" AND abs:language`.
Claim 2 (16 web + 3 listing): `patching attention head outputs from fine-tuned model into base model during generation every decoding step
task accuracy`; `"activation transplant" fine-tuned model base model inference skill transfer`; `cross-model activation patching
inference-time transfer fine-tuned capability compared with LoRA`; `training-free transfer of fine-tuning to base model by replacing
activations at inference time two models run in parallel`; `proxy tuning at the activation level hidden states of small tuned model steer
large model decoding`; `function vectors model diffing heads repair base model instruct heads patched`; `representation grafting at
inference fine-tuned donor hidden states host model generation without training`; `"Fine-Tuning Enhances Existing Mechanisms" cross-model
activation patching follow-up generation tasks`; `base model and chat model run side by side hidden states replaced during decoding
instruction following recovered heads`; `"model fusion" at inference without training heterogeneous LLMs hidden states collaboration
decoding`; `steering vectors from fine-tuned model activations compared with LoRA fine-tuning accuracy same task mean difference base
fine-tuned`; (ext.) `dynamic activation patching fine-tuned to base at each generation step neurons heads recovers fine-tuning gain 2025
2026 arXiv`; `first-divergence cross-patching base instruction-tuned checkpoints earlier-layer state late stack`; `"activation addition"
from fine-tuned model into base model transfers behavior generation evaluation`; `two language models co-run sharing hidden states at
every token decoding training-free layer injection cross-model`; `Armstrong 2026 geometric compatibility independently trained LLM latent
spaces two-model steering linear projection residual stream injection` (a citation followed from 2604.08335). arXiv listing:
`abs:"activation patching" AND abs:"fine-tuned" AND abs:base`; `abs:"cross-model" AND abs:activation AND abs:"language model"`;
`abs:"activation patching" AND abs:generation AND abs:"fine-tun"`.
Claim 3 (10 web): `injecting character-level information into frozen subword LLM improves spelling character manipulation`; `"Spelling
Bee Embeddings" language model`; `CUTE benchmark character understanding intervention steering subword model letters inside token`;
`character-aware side network adapter pretrained LLM byte encoder fused into token embeddings spelling tasks`; `steering language model to
spell different letters linear probe character identity intervention token representation causal`; `frozen LLM character-level task
improvement without fine-tuning external character encoder representations plugged into hidden states`; `digit-level information probe
injected into language model arithmetic intervention numbers per-digit representation patching`; `"Language Models Encode Numbers Using
Digit Representations in Base 10" intervention`; `GPT-J token embeddings character-level information linear probe interventional
experiments spelling`; `byte-level encoder letter probe written into token model residual stream spelling frozen host cross-model
character channel`.
Claim 4 (10 web + 1 listing): `Patchscopes cross-model patching multi-hop reasoning correct answer neither model outputs`; `hidden states
contain answer the model fails to output decoded by another larger model latent knowledge readout`; `stitching early layers of one LLM
with late layers of another LLM training-free frankenmodel outperforms both`; `"Hopping too late" back-patching multi-hop queries hidden
state later layer earlier layer corrects answer`; `SelfIE interpreting LLM embeddings decoding hidden states with a stronger model
cross-model interpretation`; `layer swapping between fine-tuned experts zero-shot cross-lingual transfer math reasoning transformer
layers`; `base model unembedding logit lens reads fine-tuned model hidden states answer emerges middle layers`; `model knows whether word
contains letter internally but answers wrong probe versus output gap character tasks`; `smaller model hidden state patched into larger
model later layers reads out answer smaller model cannot produce cross-model latent readout`; `"Inside-Out" hidden factual knowledge LLMs
internal probe ranks correct answer never generated`. arXiv listing: `abs:patchscope OR abs:patchscopes`.
Claim 5 (12 web + 1 listing): `LLM agents automated model merging search agentic merging strategies discover`; `automated
interpretability agent compares two models cross-model features align agent`; `LLM agent designs connector between two neural networks
model stitching automated search no end-to-end training`; `"evolutionary optimization of model merging recipes" data flow space layer
stitching across models`; `agentic LLM merging copies expert MLP neurons from fine-tuned donors into backbone 2601.07309`; `LLM
discovers model merging algorithms code evolution AlphaEvolve style merging function search`; `AI scientist agent automates mechanistic
interpretability experiments activation patching across two models hypothesis test`; `automated circuit transfer between language
models agent transplants circuit from one model to another`; (ext.) `LLM agent performs model surgery combining components of two
different pretrained models training-free capability transfer 2026`; `LLM-guided model composition agent selects layers from multiple
models frankenmerge search language model proposes merge configs`; `model diffing agent auditor discovers differences between two
language models validates hypotheses`; `coding agent transplants capability from one LLM into a different LLM architecture activation
interface tests no gradient training`. arXiv listing: `abs:agent AND abs:"model merging"`.
Listing queries that returned no entries: the two byteif* strings and `abs:"activation patching" AND abs:generation AND abs:"fine-tun"`.
Fetches: 15 arXiv PDFs (2603.20406, 2608.27115, 2605.07284, 2604.23351, 2406.14144, 2401.06102, 2406.12775, 2403.13187, 2601.18030,
2410.11781, 2402.14811, 2501.14082, 2507.08218, 2604.08335, 2603.18908); abstracts through the arXiv API; one LessWrong post (row 2d).

## 7. Not read, or read only in part

- SUMMARY only, no content claimed beyond it: DSKD; SRA 2605.01205; Inside-Out 2503.15299; the model diffing agents post; Cool-Fusion;
  ExpertSteer 2505.12313; "Beyond Learning" 2602.16189 (held as pass 6 C5); 2603.10771 (subword model fed character inputs).
- ABSTRACT only: 2611.13607, 2610.28366, 2602.11729, 2601.16034, 2604.14969, 2603.20470, 2601.07309, 2605.01555, 2603.20101, 2506.19140,
  2505.14172, 2108.00391, 2410.01335, 2507.08218, 2604.08335, 2607.04640 ("patchscope-style activation transplantation" inside models).
- PDFs downloaded but read only in the sections named in the tables: 2608.27115, 2605.07284, 2604.23351, 2401.06102, 2406.12775,
  2403.13187, 2601.18030, 2410.11781. Values only in figures (2608.27115 Fig. 6 bars beyond the §5.2 ranges; 2603.20406 Figs. 1-4,
  10; CMAP Fig. 4) are not used.
- 2501.14082 Table 4 as printed shows the joined score above both models on GSM8k in all six rows, while §4 says 5 of 6; the ± values
  (for example 64.0±4.8 against 60.0±4.9) overlap on some rows. The text's count is the one quoted.

## 8. What a reviewer would say

1. Claim 1: the no-map patch works because S and F share O's body weights and S's encoder was trained so its output after the frozen
   body matches O's (Bolmo stage 1, held B9); patching across tokenizers (2608.27115, 2501.14082) and span alignment (Dravid App. B) are
   published, so the new part is only a model pair that was built to be patchable.
2. Claim 2: a donor co-running at every decoding step is 2406.14144 and head patching from a fine-tune into its base is CMAP; changing
   neurons to heads and adding a LoRA row is a variant, and it must also beat proxy tuning and simply using the donor's own output.
3. Claim 3: trained versions exist (IIT, spelling-bee embeddings, XRayEmb, Bolmo itself); a probe read plus a class-mean write is
   steering, and at the last layer it equals adding the probe's letter to the logits (pass 6).
4. Claim 4: answers recovered from states a model does not voice are known inside one model (Patchscopes §5, back-patching, 2604.23351),
   with oracle selection; with a shared body the second model's later layers are O's own weights, so the result may be the late
   suppression of 2604.00778 skipped, and an item-level "both miss" count with a selection-free rule is required.
5. Claim 5: automated search over joins of two models exists (evolutionary data-flow merging) and agentic interpretability exists for
   one model; a reviewer will ask whether the agents' local tests beat that black-box search at equal evaluation budget.
