Claim A NARROWED, not found as stated (30 queries: a donor and its base running beside a host whose coordinates differ, their per-step activation difference added through a map, no training, is not found; its parts are published: per-step fusion of co-running models' hidden states through a closed-form rotation, RISE, TACL 2026; a fine-tune's activation displacement carried into a target of another width by Procrustes maps and compiled into weights, 2610.32581; a LoRA's per-token delta carried through trained projections, 2510.17902; fixed vectors through fitted maps, 2611.12675 and others); claim B NARROWED (12 queries; a map built only from two embedding matrices was used once on running hidden states, in replace form between GPT-2 sizes, above chance in 3 of 11 runs, 2209.02535 §5.2; Emb2Emb moves fixed vectors); claim C PUBLISHED in weight form, with the far case reported weak or failing (13 queries; data-free re-basin 2505.22697, closed-form functional transfer 2602.12952, 2605.28444, 2610.32581, data-free LoRA projection 2508.05232; held: 2503.20110 §4.2, the stage 2 difference does not help a stage 1 checkpoint, which is `diff_1`'s `wdiff` arm at 7B); claim D NOT FOUND (9 queries; new items are a benchmark, evolutionary merging and one-model agents).

# Research pass 8 for BYTEGRAFT, 2026-11-11 (b): four claims behind `diff_1`

Scope: the four claims behind step 21 (`GRAFT.md`). Pass 7 was read first; its rows are "held", not redone. Read levels as in pass 7: FULL,
PARTIAL (sections named), ABSTRACT, SUMMARY (search or fetch-tool summary; nothing claimed beyond it). PDFs converted with pdftotext; texts stay
in the session scratch folder. Sent on 2026-11-11: 48 web searches (4 extended), 16 arXiv listing queries; read: 21 PDFs, 38 abstracts, 1 page.

## 1. Claim A: a donor and its base beside a host, their per-step difference added through a map, no training

| row | paper | year | read | what it does | what separates it from claim A |
|---|---|---|---|---|---|
| 1a | Huang et al., "Sharing Beyond Decision: Deep Collaboration between LLMs via Representation Ensemble" (RISE), TACL 2026 (aclanthology 2026.tacl-1.79) | 2026 | PARTIAL (abstract, §2.3, §3, §4.1-4.2, Top-2 and Top-4 tables) | At every decoding step a central model and assistant models of other families (LLaMA2-13B, InternLM-20B, Skywork-13B, Tigerbot-13B, Mistral-7B, Yi-6B) run on the same text. At transition layers each assistant's hidden states are lined up with the central model's tokens by the fraction of shared characters, mapped by an orthogonal Procrustes rotation fitted on hidden-state pairs of 100,000 MiniPile tokens (least squares and a trained network were also tried; rotation is the default), and averaged with weights into the central model's state. No training. Table scores move by at most about 3.4 points (the reference of the bracketed differences was not checked). | The per-step co-running join and a closed-form map between two coordinate systems are published. Not in it: a fine-tune's difference (whole states are averaged in), a donor paired with its own base, a map built from weights. |
| 1b | Rinaldi et al., "From Parameter Rebasin to Functional Transfer Across Heterogeneous Transformers" (Ariadne), arXiv 2610.32581 | 2026 | PARTIAL (abstract, §1, §3, §4.1 text, §4.2, Table 2 text, §5) | The activation displacement of a fine-tune (fine-tuned minus base block output, on a small unlabeled calibration set) is mapped into a target base of another width or depth by a per-block Procrustes map fitted between the two bases' activations, then compiled into the target's down_proj by closed-form ridge. Training-free, no labels. Qwen2.5: IFEval average +18.15 over the target base (0.5B → 1.5B), GSM8K +1.15 (Math-1.5B → 3B), HarmBench non-refusal 27.92% → 67.92% (0.5B → 1.5B Instruct). Ablations (vision): a random map gives about the target base; a ridge map stays behind Procrustes; fitting the absolute fine-tuned activation is weaker than fitting the displacement. | The same difference form, carried by a closed-form map, but compiled once into weights; it uses "nor inference-time interventions" (§1). One family, different sizes, not training checkpoints; maps fitted on activations, never on vocabulary matrices. |
| 1c | Oozeer et al., "Activation Space Interventions Can Be Transferred Between Large Language Models", arXiv 2503.04429 v4 | 2025 | FULL for the claim (§1, §2, §3.2-3.3, §4.1, §4.4, §5, §6, §8, App. A, D, J) | A ReLU autoencoder (hidden width √(d_A·d_B)) or an affine map, trained by MSE for 3 epochs on the task's own activations, maps one layer of model A to one layer of model B (Llama 3.2 1B/3B, Qwen 2.5 0.5B/1.5B, Gemma 2B). Validation replaces B's activations at that layer, at all token positions, with mapped ones. Steering vectors found on A are carried through the map and added in B. §4.4, App. J: a MediQA fine-tune's activations written into its base (Llama-3.2-1B-Instruct) at one layer give up to 13.49% of the fine-tune's gain; the autoencoder at layer 5 gives a 7.14% relative gain. Affine maps: "mixed results leaning towards a negative answer" (§6). Different tokenizers transfer worse (Table 2). | Answers the brief's question: per-token activations are mapped at every position, in replace form, at one layer, through trained maps (autoencoder or affine, gradient-fitted); nothing is closed-form or training-free. The fine-tune-to-base patch stays in one coordinate system. No base runs beside the donor and no difference is added. |
| 1d | Kari, "Activation Manifold Projection" (CAST), arXiv 2510.17902 | 2025 | FULL | A frozen source LoRA acts on the target's running activations: a trained projection maps each target activation into the source space, the LoRA computes its delta, a second projection maps the delta back and adds it. Projections trained 1000 steps on C4 (KL to source+LoRA logits plus MSE). Llama-2-7B → Mistral-7B, GPT-2 → GPT-2-Medium, Llama-2-7B → 13B. Table 2 gives ranges (85-95% of a retrained LoRA) and a Cross-LoRA column estimated from other papers. | A per-token fine-tune delta written into another model at inference, but through maps trained on the joined output, and from a LoRA module, not a co-running donor and base. No per-task numbers. |
| 1e | Armstrong et al., "Interpretability Is Not Model-Specific", arXiv 2611.12675 | 2026 | PARTIAL (abstract, §1-5, §7) | Ridge maps with intercept (penalty by exact leave-one-out) between last-token residuals, 110 ordered pairs of 11 instruction-tuned models (1B-72B, five families), carry a refusal direction, a correctness direction and a sentiment probe. Fitted on 5,400 ordinary questions: refusal 54%, ARC 16%, TruthfulQA 77% of the target's own effect; with unlabeled prompts from the tool's region added: 102%, 88%, 98%. Random, orthogonal and mapped-random controls: at most 1% of refusal. Base ↔ instruct with task prompts: 93-101% (TruthfulQA, sentiment). A coverage score c = ‖δS_λ‖/‖δ‖ tracks recovery over 16,000 runs. | Fixed directions added at every position; no donor at inference. Its coverage result is the published account of why a map fitted on question prompts fails on another format (`map_1`). |
| 1f | Fixed vectors through fitted maps: LRT 2506.00653 (PARTIAL §2.3, §3, §3.1); Chen et al. 2506.06609 (PARTIAL §2, §4); ConTrans 2405.13578 (PARTIAL §3.2, App. A); InferAligner 2401.11206 (PARTIAL §3, §5) | 2024-25 | as stated | LRT: affine map trained by MSE on 10M Pile tokens, Gemma-2-2B → 9B, a CAA vector added at all positions. Chen: affine stitches trained by MSE with an inversion penalty within Pythia, GPT-2 and Gemma-2; the stitch also runs A's early layers into B's late layers. ConTrans: closed-form least squares on hidden states of 2,000 WikiSplit sentences, 7B → 13B and 70B, across families. InferAligner: mean-difference vectors of an aligned model added to a model built on the same base, no map. | One vector per behaviour; no per-step donor difference. |
| 1g | Controls and failures: Zhang, Xin 2606.03280 (PARTIAL §1-3); Syed 2606.20225 (ABSTRACT); Cárdenas Piepereit 2608.16347 (PARTIAL abstract, §3) | 2026 | as stated | 2606.03280: a linear translator Pythia-160M layer 8 → 410M layer 16 reaches normalized cosine 0.97; additive injection stays at the no-injection baseline, replacement is destructive, norm rescaling does not help. 2606.20225: ridge-mapped misalignment directions across four families suppress the behaviour by up to 46 points, but random and orthogonal directions do about as well. 2608.16347: trained MLP projection; an injection effect on one of three decoder pairs. | Offline fit does not imply effect; mapped directions need structured controls. |

Logit forms, not hidden states: proxy tuning (2401.08565, held); Contrastive Decoding Diffing (2605.25902, ABSTRACT) amplifies the logit difference of a
fine-tune and its base at each step. Within one model: the activation difference lens steers a fine-tune with its own average difference (2510.13900,
SUMMARY); instruction vectors from an instruction-tuned model steer its base (2410.12877, ABSTRACT). A hidden-state form of proxy tuning: not found.

Status: published in a narrower or different form. Not found after 30 queries (23 web, 7 listing; §9 A): a donor and its base running beside a host
whose coordinates differ, with their per-step activation difference added to the host through a map, without training.

## 2. Claim B: a map between two residual spaces built only from embedding or unembedding matrices, used to carry activations

| row | paper | year | read | what it does | used on running activations? |
|---|---|---|---|---|---|
| 2a | Dar, Geva, Gupta, Berant, "Analyzing Transformers in Embedding Space", arXiv 2209.02535 (ACL 2023) | 2023 | FULL for the claim (§5.1, §5.2) | §5.2: a hidden state v of model A goes to model B through K = E_A E_B⁺ (E_B⁺ the pseudo-inverse of B's embedding matrix), with no forward pass and no training. GPT-2 medium hidden states at layer ℓ, multiplied by K, feed the last three layers of a GPT-2 base whose last three layers were fine-tuned on IMDB, at every position. Of 11 runs, 3 reach about 70% against a 50% baseline when stitched over top layers; "higher than random ... but not consistently". §5.1: parameters of two MultiBERT seeds projected into embedding space match layer to layer; without the projection the matching is random. | Yes, in replace form. This is the read-matching form of `diff_1`'s (U) map; GPT-2 ties embedding and unembedding. No difference form, no co-running donor. |
| 2b | Lee et al., Emb2Emb, arXiv 2503.21073 | 2025 | held (§6) | Least squares between unembedding matrices; a fixed steering vector mapped and added. | No; one fixed vector. |
| 2c | StateBridge, arXiv 2608.13317 (COLM 2026) | 2026 | PARTIAL (§3) | Agents share one LLM. The last-layer states of a message are whitened, rotated by orthogonal Procrustes onto the input embeddings of the decoded tokens, norm-calibrated, moved toward the nearest vocabulary embedding, and prepended as a prefix. | Within one model, last layer to input layer, as a prefix. |
| 2d | Input-layer and one-model maps: As Good as New 2012.05628; zero-shot continuous prompt transfer 2310.01691; MoSECroT 2401.04821; From Tokens to Words 2410.05864; tokenizer transplantation 2506.06607 | 2020-25 | ABSTRACT (2506.06607 SUMMARY) | GPT-2 small lexical embeddings mapped to GPT-2 medium's space; soft prompts encoded against shared vocabulary anchors; static embeddings swapped in through relative representations; per-layer maps from a model's hidden states to its own embedding and unembedding; new-token embeddings from shared anchor tokens. | No: embeddings or prompts at the input, or inside one model. |
| 2e | Anchor-activation coordinates: ACS 2605.09875; PARAM 2605.30596 | 2026 | ABSTRACT | Hidden states written as similarities to shared anchors; ACS rebuilds a direction in a new model from its anchor activations. | Need forward passes on anchors; fixed directions. |

Status: published in a narrower or different form (2209.02535 §5.2 is the one use on running states found). Not found after 12 queries (9 web,
3 listing; §9 B): a vocabulary-built map carrying a per-step activation difference between two checkpoints of one model.

## 3. Claim C: moving a fine-tune to a base that does not share coordinates, without training

| row | paper | year | read | method; training-free? data? | how far apart; what is reported there |
|---|---|---|---|---|---|
| 3a | Lin et al., 2503.20110 | 2025 | held (§4.1, §4.2, Table 3) | Weight difference added to another version; training-free, data-free. | OLMo 2 7B stage 1 vs stage 2: a stage 1 checkpoint does not gain from stage 2 differences (end of stage 1: 24.4 alone, 24.0 with it). |
| 3b | Rinaldi et al., "Re-Basin of Task Vectors" (TransFusion), 2505.22697 (ICML 2025) | 2025 | PARTIAL (abstract, §5 setup, Table 2) | Attention heads permuted by spectral matching, parameters adjusted within head pairs, then the task vector added. Training-free and data-free. | Two CLIP ViT-B/16 pretrained separately (CommonPool, DataComp). GLUE with the old head: direct addition −8.29 to +0.23 points against the new base on four tasks; TransFusion +2.49 to +6.50. |
| 3c | GradFix, 2510.09658 (ICLR 2026) | 2025 | PARTIAL (abstract, setup, §5 language text) | Source task vector masked by the sign of target gradients on a handful of labeled items; no parameter update. Needs labels. | Same architecture, other pretraining data (CLIP Datacomp-XL vs LAION-2B; T5v1.1 vs FLAN-T5); direct addition on T5 "fails to transfer knowledge effectively". |
| 3d | Theseus 2602.12952; BiCo 2605.28444 | 2026 | ABSTRACT (+ setup lines) | Closed-form Procrustes alignment from a calibration set, then transport; BiCo adds output-side gradients from one forward-backward pass. Training-free; need calibration data. | Different widths and depths within ViT and T5 families. |
| 3e | Ariadne 2610.32581 (row 1b) | 2026 | as 1b | Activation displacement compiled into weights; training-free; unlabeled calibration data. | Qwen2.5 sizes; GSM8K +1.15 only; the reduction direction within about one point. |
| 3f | Cross-LoRA, 2508.05232 | 2025 | PARTIAL (abstract, §3, §4 setup, limitations) | Rank-truncated SVD subspaces of source and target weights aligned by Frobenius-optimal maps, LoRA update projected. Training-free, data-free. | Across families (LLaMA-3.2-3B, Qwen2.5-1.5B/3B, Gemma-2-2B): relative gains up to 5.26% over the target base (ARC-c); the gap to a trained LoRA stays on HellaSwag; weaker with mismatched attention or activation types. |
| 3g | Param Δ, 2504.21023 (ICLR 2025) | 2025 | PARTIAL (§1, §3-4 lines) | Post-training difference added to an updated base; training-free. | Same lineage (Llama3 → Llama3.1 base): 70B reaches about 95% of Llama3.1-Instruct on average. Near case only. |
| 3h | LoRA-X 2501.16559; ProLoRA 2506.04244; LoRASuite 2505.13515; Trans-LoRA 2405.17258; Kawamoto et al. 2505.12021; Platonic task arithmetic 2610.00929; Verma, Elbayad 2403.00986 | 2024-26 | ABSTRACT | LoRA-X needs adapters trained in the source subspace; ProLoRA projects LoRAs, both on diffusion models; LoRASuite adds a small fine-tune; Trans-LoRA trains on synthetic data; 2505.12021 learns orthogonal maps from a few labeled examples (ViTs pretrained on YFCC100M vs LAION-400M); Platonic: one least-squares operator in the last layer, 74-80% of the target's own gain; 2403.00986 merges text transformers from different initializations. | Training, labels or another modality in each. |

Status: published. Training-free transfer to a base with other coordinates exists in weight form (2505.22697 data-free; 2602.12952, 2605.28444,
2610.32581 with calibration data; 2508.05232 data-free across families). In every paper read, the far case gives small gains and direct addition of
the difference fails or lowers accuracy (2505.22697 Table 2; 2510.09658 §5; 2503.20110 §4.2). 13 queries (11 web, 2 listing; §9 C). Not found:
an inference-time version that runs the old fine-tune and its base beside the new base.

## 4. Claim D: LLM agents that find, build and verify connections between two networks (new items since pass 7 only)

| row | item | year | read | what it does | what separates it from claim D |
|---|---|---|---|---|---|
| 4a | surgery-bench (GitHub benchmark, page dated 2026-11-07) | 2026 | SUMMARY (fetch tool) | Benchmark for agents that edit one model's weights and structure; one task built (a planted defect in four MLP neurons of a 3-layer transformer); baselines blind LoRA and random or gradient-chosen neurons. | One model; no joining task; no agent scored yet. |
| 4b | Darwin Family, 2605.14386 | 2026 | ABSTRACT | Training-free evolutionary merging with a 14-dimensional genome and an "Architecture Mapper" that recombines parts of different families, Transformer and Mamba included. | Evolutionary search; no LLM agent stated; no local tests. |
| 4c | SIP-BMM, 2512.09972 | 2025-26 | SUMMARY | Layer-wise merging searched by Bayesian optimization with a prior from task-vector shifts. | Not agents. |
| 4d | SAEScientist-Bench 2609.09113 (ABSTRACT); agentic SAE feature picking for steering, 2602.04903 (SUMMARY) | 2026 | as stated | Agents pick SAE features in one model. | One model. |

Status: not found after 9 queries (5 web, 4 listing; §9 D).

## 5. A correction for pass 7, claim 1

RISE (row 1a, §2.3) lines up tokens of two tokenizers by the fraction of shared characters and fuses hidden states across them at every decoding
step. So joining hidden states across tokenizers with rows matched by character span is published; pass 7's claim 1 keeps only the absence of a
map and the byte/subword pair.

## 6. Comparisons a reviewer would ask for

| claim | method in the field's form | paper | what it needs | training-free? |
|---|---|---|---|---|
| A | Proxy tuning: H's logits + (F's logits − S's logits) at each step | 2401.08565 | a shared output space; F and S emit bytes and H emits tokens, so token probabilities must be built from byte probabilities | yes |
| A | RISE: rotation fitted on hidden-state pairs of 100,000 corpus tokens at transition layers, F's mapped state averaged into H's | TACL 2026 | a corpus forward pass of both models | yes |
| A | Ariadne: the same aligned F − S displacement compiled into H's down_proj by ridge, no donor at inference | 2610.32581 | unlabeled calibration text | yes |
| A | (act) with an orthogonal Procrustes map in place of ridge (rotation beat least squares in 2610.32581 Table 2, RISE §3.4, StateBridge §6) | as named | the same fit text | yes |
| A | Trained maps: CAST projections; the autoencoder of 2503.04429 | 2510.17902; 2503.04429 | training; `GRAFT.md` comparison 4 covers the trained linear layer | no |
| B | Embedding-space kernel E_main E_H⁺, in its published replace form and in the difference form | 2209.02535 §5.2 | two weight files | yes |
| B | Emb2Emb = (Upts), already in `diff_1`; a rotation (Procrustes) on the shared embedding rows as a variant of (E) | 2503.21073 §6 | two weight files | yes |
| C | Fine-tuning transfer = `wdiff`, already in `diff_1` | 2503.20110 | weights | yes |
| C | TransFusion: permutation re-basin of W_F − W_S before adding (between checkpoints of one run the matching should be near the identity, which is itself a check) | 2505.22697 | weights | yes |
| C | GradFix: W_F − W_S masked by the sign of H's gradients on a handful of labeled items | 2510.09658 | labels, one backward pass | yes (no updates) |

A label-free check before unblinding (2611.12675 §5): the coverage score of each F − S at the deciding rows against the (act) fit data, from banked
activations, no GPU.

## 7. Published results that bear on `diff_1`'s arms

- `wdiff`: 2503.20110 §4.2 measured this case at 7B (end-of-stage-2 difference on the end-of-stage-1 checkpoint: GSM8K 24.4 alone, 24.0 with it);
  a "does not" for `wdiff` at H is a replication at 1B on editing tasks. Difference against replace: 2610.32581 has the displacement above the
  absolute target (vision, compiled into weights); no paper read measures it at inference or across training checkpoints. Vocabulary-only maps:
  the one use on running states is weak and in replace form (2209.02535 §5.2). Controls: a 0.97-cosine translator had no effect (2606.03280), so a
  `transport_cosine` above 0.5 does not imply transfer; random directions matched mapped ones across families (2606.20225).

## 8. What we may say and what we may not

1. We may say that carrying a fixed direction between models through a linear map fitted on paired activations is published, across families and
   between base and instruction-tuned models (2611.12675, 2503.04429, 2506.00653, 2506.06609, 2405.13578), and through a least-squares map
   between unembedding matrices (2503.21073).
2. We may say that running models side by side at every decoding step and averaging one model's hidden states into another's through a
   closed-form rotation, with tokens matched by shared characters, is published (RISE, TACL 2026).
3. We may say that moving a fine-tune's activation displacement into a target of another width through Procrustes maps, without training, is
   published in weight-compiled form, where the displacement worked better than the absolute activation (2610.32581).
4. We may say that a map built from two embedding matrices alone has been used on running hidden states once, in replace form, above chance in
   3 of 11 runs (2209.02535 §5.2).
5. If `diff_1` carries the skill, the allowed sentence is "not found in the 42 claim A and B queries of research pass 8: a donor and its base
   running beside a host of another checkpoint, their per-step difference added through a map built from two weight files", never "first".
   [Added 2026-11-11, after `diff_2`: this sentence does not cover an output-level result. `diff_2` found the gain accounted for by a
   direct write to the final norm, which is proxy tuning, and proxy tuning across tokenizers through a byte interface is published
   (Hayase et al., ByteSampler, arXiv 2506.14123 §4.4, Table 8), a paper this pass did not find (no query joined "proxy tuning" with
   "byte-level" or "different tokenizers"). See `GRAFT.md` "What is already published", the addition after this pass's block.]
6. We may not present a failed `wdiff` across the stage boundary as new (2503.20110 §4.2), nor quote CAST's 85-95% as a measured value
   (2510.17902 Table 2 gives ranges and an estimated baseline).

## 9. Queries and fetches (WebSearch, standard unless marked ext.; strings as sent)

A (23 web + 7 listing): `activation difference between fine-tuned model and base model added to another model hidden states at every decoding
step`; `proxy tuning hidden states representation-level steer large model with small tuned and untuned model difference`; `"model diff
amplification" fine-tuned minus base logits amplify`; `"Transferring Linear Features Across Language Models With Model Stitching"`; `"linear
representation transferability" hypothesis steering vectors small model to large model affine map`; `latent space fusion two language models at
inference training-free hidden state mapping between heterogeneous LLMs`; `dynamic steering vector input-dependent per-token activation steering
from another model during generation`; `weak-to-strong steering small model activation contrast transferred to large model representation space
decoding`; `"Activation Space Interventions Can Be Transferred Between Large Language Models"`; `relative representations zero-shot stitching
language models anchors closed-form transformation latent spaces`; `steering vectors transfer between base model and fine-tuned chat model same
architecture residual stream reuse`; `unsupervised embedding translation between language models "vec2vec" universal geometry`; `model stitching
large language models affine layer between residual streams of two models least squares closed-form`; `hidden state ensembling of language models
at each decoding step aligned representations collaboration intermediate layers`; (ext.) `cross-model activation transport fine-tuning behavior
transferred to different checkpoint via activation mapping inference time`; `InferAligner cross-model guidance safety steering vectors extracted
from aligned model applied to target model activations`; `"Interpretability Is Not Model-Specific" arXiv 2611.12675`; `"Architecture-Dependent
Causal Transfer of Activation States Across Large Language Models"`; `expert anti-expert hidden representation arithmetic small tuned model delta
injected into large model layers inference (not logits)`; (ext.) `representation-level proxy tuning small expert hidden state difference mapped
into large model residual stream decoding-time`; `"activation difference lens" steering finetuned minus base difference added during generation`;
`cross-model steering instruction-tuned to base model transfer instruction-following activation Stolfo`; `"Sharing Beyond Decision" representation
ensemble RISE LLM arXiv`. Listing: `abs:"steering vector" AND abs:transfer AND abs:"across models"`; `abs:"model diffing" AND abs:steering`;
`abs:"cross-model" AND abs:"activation" AND abs:"fine-tuned"`; `abs:"proxy tuning" AND (abs:"hidden" OR abs:representation OR abs:activation)`;
`abs:"activation difference" AND abs:"base model"`; `abs:"model stitching" AND (abs:LLM OR abs:"language models")`; `abs:"relative
representations" AND abs:language`.
B (9 web + 3 listing): `align hidden states of two language models using shared vocabulary token embeddings Procrustes least squares anchors`;
`"Shared Global and Local Geometry of Language Model Embeddings" Emb2Emb steering vector transfer unembedding`; `tuned lens logit lens transfer
across models map residual stream through another model's unembedding translator between latent spaces`; `cross-tokenizer embedding alignment
overlapping token strings anchor linear map between language model embedding spaces zero-shot tokenizer transfer`; (ext.) `training-free
cross-model mapping of hidden states using unembedding matrices vocabulary space projection pseudo-inverse transfer between LLMs`; `relative
representations token embeddings as anchors map LLM hidden states between models zero-shot steering transfer vocabulary anchors`; `logit lens
steering vector transfer models sharing tokenizer decode direction to tokens re-encode in another model`; `Emb2Emb follow-up transfer steering
vectors via token embedding alignment between model families different tokenizers 2026`; `weight-only data-free alignment of two language models
residual streams from embedding matrices no forward pass map hidden states`. Listing (the last two returned nothing): `abs:unembedding AND
abs:"across models" AND abs:map`; `abs:"token embeddings" AND abs:Procrustes AND abs:"language models"`; `abs:"embedding matrices" AND
abs:transfer AND abs:steering`.
C (11 web + 2 listing): `LoRA-X training-free cross-model adaptation transfer LoRA between base models subspace projection`; `Cross-LoRA data-free
LoRA transfer heterogeneous LLMs; ProLoRA zero-shot adapter transfer; LoRASuite LLM upgrade adapters`; `Trans-LoRA data-free transferable
parameter efficient finetuning synthetic data distillation new base model`; `re-basin task vectors transfer fine-tuning to new pretrained model
release permutation alignment training-free`; `task vector transport across different pretrained models different initialization cross-model
task arithmetic`; `ProLoRA zero-shot adapter reuse projection arXiv 2025 training-free transfer of LoRA to new base model version`; `LoRASuite
efficient LoRA adaptation across large language model upgrades transfer matrix`; `Param Delta direct weight mixing post-train LLM at zero cost
base model update transfer`; `fine-tuning transfer between intermediate pretraining checkpoints weight difference earlier checkpoint fails linear
mode connectivity distance`; `task vector from final checkpoint applied to earlier pretraining checkpoints Pythia OLMo transferability decreases
with training distance`; `merging language models trained from different random initializations permutation alignment fails transformers weight
matching LLM`. Listing: `abs:"task vector" AND (abs:"different pre-trained" OR abs:"different pretrained" OR abs:"across models" OR
abs:transport)`; `abs:LoRA AND abs:transfer AND (abs:"training-free" OR abs:"data-free") AND abs:"base model"`.
D (5 web + 4 listing): `LLM-guided evolutionary model merging layer-level language model proposes merge configurations agent 2026`; `agentic
search over activation interventions automated steering discovery agent tests interventions on model internals`; (ext.) `AI scientist agent
performs model surgery stitches two neural networks verifies with unit tests no gradient training`; `autoresearch coding agent connects two
pretrained models adapter or stitching layer automatically designed by LLM agent evaluation loop`; `"Mind the coherence gap" steering Llama
agentic feature selection Goodfire Auto Steer`. Listing (the last returned nothing): `abs:agent AND abs:"model stitching"`; `abs:"LLM-guided" AND
abs:merging`; `abs:agentic AND (abs:"activation patching" OR abs:steering) AND abs:interpretability`; `abs:"language model" AND abs:agent AND
abs:"model surgery"`.
Fetched: https://arxiv.org/pdf/ + 2503.04429, 2611.12675, 2510.17902, 2606.03280, 2608.16347, 2506.06609, 2506.00653, 2405.13578, 2401.11206,
2608.13317, 2209.02535, 2610.32581, 2602.12952, 2505.22697, 2605.28444, 2508.05232, 2504.21023, 2510.09658, 2501.16559, 2610.00929;
https://aclanthology.org/2026.tacl-1.79.pdf; https://github.com/Kaula-AI/surgery-bench (fetch tool); https://export.arxiv.org/api/query for the
listings and for the abstracts of 2611.12675, 2608.16347, 2606.03280, 2510.17902, 2608.13317, 2605.25902, 2405.13578, 2410.12877, 2606.05290,
2502.18862, 2606.20225, 2608.05164, 2603.12433, 2401.04821, 2605.30596, 2209.02535, 2605.09875, 2310.01691, 2604.02608, 2509.06608, 2311.00664,
2410.05864, 2012.05628, 2610.32581, 2610.00929, 2605.28444, 2602.12952, 2510.09658, 2505.22697, 2505.12021, 2610.10394, 2609.09113, 2605.14386,
2501.16559, 2506.04244, 2505.13515, 2405.17258, 2403.00986.

## 10. Not read, or read only in part

Read levels are in the tables. Also ABSTRACT only and not in a table: Agarwal 2608.05164 (cross-architecture steering through SAE features,
degrading below about 1.7B) and Maiorca et al. 2311.00664 (closed-form latent translation for zero-shot stitching). PDFs read only in the named
sections: 2611.12675 (no appendices), 2610.32581 (vision tables in text only), 2505.22697 (vision Table 1 not read), 2510.09658 (tables not read).
RISE has no arXiv id found; the reference column of its bracketed differences was not checked. Abstracts read and set aside as not about the
four claims: 2606.05290, 2502.18862, 2603.12433, 2604.02608, 2509.06608, 2610.10394.
