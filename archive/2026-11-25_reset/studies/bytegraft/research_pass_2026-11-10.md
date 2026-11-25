# Research pass 4 for BYTEGRAFT, 2026-11-10

The answer to A, in one line: no paper moves a weight change from a byte-level model into a token-level model, or fits a small
patch inside one model and scores it unchanged on a model with a different input/output interface; but three pieces of
`o_transfer_1` are known. A full fine-tuning delta added across a tokenizer or interface change, body aligned, works (Bolmo §5.2,
token to byte, IFEval 31.1 to 67.4 against 66.9 for the source). Scales below 1 are used after such a change (Zero-Shot Tokenizer
Transfer: λ 0.5 best of those tried; Chat Vector: 0.5), though nobody shows half beating whole as our 27.08 against 26.00 does. A
subset of a delta chosen with the target model's gradients beats the full delta on a different base (GradFix, 2510.09658).
The finding that most changes a plan: X1 row 1 ("an RL weight change is a few rank-1 components") is published. Cai et al.
(2510.00553, ICLR 2026) keep the top singular pair of every RL weight-change matrix, rescaled to the full change's norm: DAPO keeps
100% of its MATH-500 accuracy at every rank kept, offline SFT 2.5% at rank 1 and 46.75% at 90% (Table 8). Their App. E reads that
component as a key v that selects inputs and a value u written to the output.

Read levels. [full]: all of the text (tables lost to `pdftotext` are named). [main body]: §1 to the conclusion. [part]: the
sections named. "Not read": title and abstract only; nothing below rests on one. Two Opus subagents read A's adapter and merging
papers and B's five leads; their text files were kept, and every number quoted from them was checked against those files before
use. Items already in `LIT_surgery.md` §9 are cited by row, not repeated (Nutter, Localize-and-Stitch, MaceTenth, Ding).

## A. Is the transfer result known?

Searched (the subagent's strings, each in a fresh search): `transfer fine-tuned weights across tokenizers task vector different
vocabulary`; `byte-level language model initialized from subword model transfer fine-tune weight difference`; `task arithmetic after
tokenizer transfer chat vector vocabulary expansion arXiv 2025`; `"tokenizer transfer" "task vector" OR "chat vector" OR "fine-tuning
transfer" merge post-trained model new tokenizer`; `retrofit subword LLM to byte-level then merge instruct weights task arithmetic
byte model`; `sparse task vector transfer across model versions outperforms full delta pruned diff vector new base model`; `localized
task vector mask transfer to different pretrained model "task localization" weight delta 2025`; `Cross-LoRA data-free LoRA transfer
heterogeneous LLMs LoRASuite adapting LoRA upgraded LLM`; `transfer weight updates from byte-level model back to subword token model
shared transformer layers`; `Localize-and-Stitch sparse task arithmetic localized regions merge better than full task vector`;
`2026 arXiv transplant fine-tuning delta across tokenizers byte-level token-level model "task vector" OR "weight delta" transfer`
(ext.); mine: `agent-written weight edit transferred to another model checkpoint fine-tuned variant same edit applied` (ext.).

**Minixhofer et al., Bolmo, arXiv 2512.15586 v2 [full text; tables are images, captions read]; the Nature version's section
"Post-training byteified models through task arithmetic" and Extended Data Fig. 2 read in the earlier evidence copy, same content.**
What they did, exactly. Direction: token to byte. Model: Bolmo 7B (built on Olmo 3 7B); no 1B experiment. Source: the Olmo 3 7B
checkpoint post-trained for instruction following by RL alone ("RL-Zero"). Operation: "adding the weight difference between the
Transformer layers of the post-trained checkpoint and the base Olmo 3 to the corresponding Bolmo layers" (§5.2); the whole delta of
the global model, no sparsification, no scale stated; byte encoder and decoder untouched. Numbers (IFEval): Bolmo 31.1, Olmo 3 base
35.4, Olmo 3 RL-Zero 66.9, Bolmo plus delta 67.4. Condition (§5.2, App. D): "embedding resettability", whether the post-trained
layers still work with the base model's embeddings; Fig. 8 tests it as Tulu 3 loss with the embeddings reset, across Olmo, Qwen,
Gemma and Llama post-trained models; it holds for "a substantial fraction", more for larger models, almost perfectly for RL-Zero.
The design fact that explains our result (§3.2.1): in Stage 1 the global model is frozen and the byte encoder is trained so that
the first n = 4 global layers give the same states on its pooled bytes as on O's token embeddings; the decoder is distilled to O's
next-token likelihoods (exact objective, τ = 5); the boundary predictor reaches over 99% of O's token ends. So S's interface is a
trained copy of O's, and S + patch differs from O + patch only by that copy's error. In Stage 2 (39.3B tokens) interface and body
train together, so F's body change is fitted to F's new interface, which O lacks: App. D's resettability, run in reverse. CUTE-style
data (App. C): about 75M tokens of spelling, reversing, swapping, deleting and substituting characters, test words excluded; this
is D_c, the fit data of our patches (`SPEC.md` glossary).
*Adopt:* the reverse-resettability reading as the stated mechanism of O29, with its refuter below. *Test:* S fitted on D_c to gold
bytes (no F teacher) at 8.5M numbers, scored on O; if it gains as much as the F-teacher patch, the transfer says "S's interface
copies O's", not "the patch holds F's skill".

| paper [read level] | what moved, direction, size | numbers that matter | (a) across interfaces | (b) subset beats full delta on another base |
|---|---|---|---|---|
| Minixhofer, Ponti, Vulić, Zero-Shot Tokenizer Transfer, 2405.07883, NeurIPS 2024 [main body, App. H] | Mistral-7B-Instruct moved to the GPT2 tokenizer: hypernetwork embeddings, then Instruct − base added at scale λ (non-embedding parameters) | MT-Bench λ 0.3 6.75, 0.5 6.82, 0.7 6.77, λ 1 not reported; original 7.33; Instruct with base embeddings 7.48 (Table 5) | yes, token to token | no; 0.5 best of 0.3 to 0.7 |
| Huang et al., Chat Vector, 2310.04799 [main body] | Mistral-Instruct − Mistral added to Breeze-7B (vocabulary expanded, continued pretraining); embeddings and head excluded (fn. 13) | 0.5 × chat vector 7.77 against Breeze-Instruct 7.34 (Table 6), 1.0 not tried there; on Chinese-LLaMA 1.0 beat 0.5, 7.07 against 4.61 (Table 1) | partly | no |
| Rinaldi et al., GradFix, 2510.09658, ICLR 2026 [main body; appendices not read] | source task vector masked to the coordinates whose sign matches the target's anti-gradient from 1 example per class; values not refitted | CLIP B/16 EuroSAT: zero-shot 49.41, naive 49.58, GradFix 61.94, oracle mask 95.06; T5v1.1 → FLAN-T5 mean: 43.51, 42.12, 58.48, fine-tune 89.40; random sign mask about zero-shot (Table 4) | no; same tokenizer | **yes** |
| Lin et al., Fine-tuning Transfer, 2503.20110 v2 [main body, App. B.3] | Llama 3.0 Instruct − base added to Llama 3.1 base; Llama 2 ↔ 3 with shape-matching layers only | IFEval 36.4 → 83.3 (Table 1); across vocabularies GSM8K 54.9 → 55.3 and 14.1 → 15.0 (Table 11) | yes, near null | no |
| Cao et al., ParamΔ, 2504.21023, ICLR 2025 [main body, App. A.1 to A.4] | Llama3 Instruct − base onto Llama3.1 base; scale peak near 1.0; same tokenizer required (§2.1) | about 95% of Llama3.1-Instruct at 70B | no | no |
| Rinaldi et al., TransFusion, 2505.22697, ICML 2025 [main body]; Farhadzadeh et al., LoRA-X, 2501.16559 [main body]; Xia et al., Cross-LoRA, 2508.05232 [main body] | task vectors or LoRAs moved by permutation or subspace projection | naive addition SVHN −22.00; projected plain LoRA −27.8% HPSv2; Cross-LoRA +0.848% against +0.976% for a target-trained LoRA, no intervals | Cross-LoRA weakly | no |
| Wang et al., Trans-LoRA, 2405.17258 [§1 to 4.3]; Yamaguchi et al., ElChat, 2412.11704 [§1 to 5.1]; Yu et al., DARE, 2311.03099 [abstract, §1 to 2] | Trans-LoRA re-trains by distillation (no weights move); ElChat merges with embeddings left out; DARE drops 90-99% and rescales on the same base | Trans-LoRA Llama-2-7b → Gemma-7b BBH 45.41, source LoRA 43.32, target base 37.75 | Trans-LoRA by retraining | DARE equals, does not beat |

Not read: TALL masks 2405.07813, Shadow-FT 2505.12716, 2602.01007 (abstracts); TIES 2306.01708, Model Breadcrumbs 2312.06795, LoRASuite.

**What is known.** A full delta crosses an interface change when the body is aligned (Bolmo, ZeTT, Chat Vector), often at a scale
below 1; a gradient-selected subset beats the full delta on another base (GradFix, same tokenizer); a fitted 1% subset beats the
full delta in merging on the same base (Localize-and-Stitch, §9); deltas between generations with different tokenizers give almost
nothing (Lin App. B.3); an update fitted on one checkpoint keeps part of its effect on a later one of the same lineage (Nutter,
§9). **What is not in anything read.** A delta moved byte to token. A small patch fitted by distillation in
one model and added unchanged to a model with a different interface. A fitted subset beating both the full and the half delta
across such a change. An agent-chosen support against a gradient-ranked one, judged by transfer. Any of it on character or word
editing. **What a reviewer asks for**, on the same 1,200 items: (1) F − S on O at λ = 0.1 to 1.5 in steps of 0.1 (we have 0.5 and
1.0); (2) F − S masked GradFix-style with O's own gradient signs from a few task items, at the patch's 8.5M numbers and at all
entries; (3) a random support of 8.5M fitted in S the same way, on O; (4) S fitted on D_c to gold bytes, no F, at 8.5M, on O;
(5) O fitted directly on D_c tokens at 8.5M (Nutter's row). If (1) or (2) reaches about 34, claim (b) reduces to known results; if
(3) or (4) reaches it, the transfer measures S's copy of O's interface, not F's skill.

## B. The five leads, full text

Read by a subagent; levels: Venhoff [main body, App. A to F, G.1 to G.5; G.6 to G.9 are taxonomy tables, not read]; Goel [full
except App. G text; Tables G.2, G.3 read]; Zhong [full]; Shi [full]; Bushnaq SPD [full]. Queries: `"Base Models Know How to Reason,
Thinking Models Learn When" arXiv`; the ACL page fetched by its URL.

**Venhoff, Arcuschin, Torr, Conmy, Nanda, 2510.07364 v4, ICML 2026.** Nine base/thinking pairs: Qwen2.5 0.5B to 32B with
Open-Reasoner-Zero (RL), R1-Distill 1.5B to 32B (SFT), QwQ-32B. Small top-k SAEs (k = 3, 5 to 50 latents) on sentence-mean
activations give reasoning categories; one steering vector per category is trained (cross-entropy on the thinking model's token, at
positions where the base model's greedy token differs) at about 37% of depth, with a small MLP giving the coefficient. "When" is
decided by the thinking model at generation time ("we check whether the base- and the thinking model disagree"). Gap recovered
(Table 1): ORZ GSM8K 83.0 / 71.3 / 87.8 / 93.6%, MATH500 95.3 / 82.7 / 49.7 / 59.8%; R1-Distill −3.0 to 31.8% on GSM8K; QwQ 14 to
29%. Tokens steered (Table 2): ORZ 4.9 to 12.2%. Controls (Fig. 4, ORZ 1.5B and 32B, full pipeline about 77%): random category 20
to 28%, norm-matched random vectors −28 and −13%. (i) partly: "what" and "when" in activation space, no weight components. (ii) no.
(iii) partly: o4-mini labels SAE clusters. *Adopt:* its controls for any rank-1 claim. *Test:* on one fitted rank-1 component,
shuffle v·x across positions, and separately replace u by a norm-matched random vector; the gain lost in each says what v and u carry.

**Goel, Kim, Shavit, Wang, DIT, 2510.05092 v4, ICLR 2026.** Qwen3 1.7B to 8B, Gemma3 1B and 4B; a rank-16 adapter trained on 4,760
synthetic rank-1 LoRA diffs with hidden topics makes the model describe its own diff: 4.76 of 5 on Qwen3-4B; full-parameter diffs
2.75 (Qwen3-4B) and 4.58 (Gemma3-4B, Table G.3); triggers recovered 0 of 100; across tasks 1.25 and 1.22. (i) no. (ii) no. (iii)
partly: the whole diff, not components. *Adopt:* synthetic diffs with known labels as the labelling agents' positive control.
*Test:* plant one rank-1 component with known trigger (v) and behaviour (u); score the blind label of v and of u apart.

**Zhong, Raghunathan, Watch the Weights, 2508.00161 v3, ICLR 2026.** SVD of ΔW for the attention output and MLP down projections
of every layer; k = 20 left vectors u per matrix; an input is flagged when cos(residual, u) leaves the range seen on calibration
text. Llama-2-7B, Zephyr-7B, Llama-3-8B variants: backdoors flagged 93 to 100% (full fine-tunes), 99.74% (poisoned-RLHF PPO), at
under 1% false positives (Table 2); unlearning 36.21 to 95.42%. App. A.1: overfitting one input gives a rank-1 change whose input
side is that input. (i) partly: only u, used as a detector on the residual. (ii) no. (iii) **yes**: "we use GPT-5.1 to annotate each
direction by summarizing 10 maximal and 10 minimal extremal transcripts into at most ten English words" (§6.2). *Adopt:* that
labelling recipe. *Test:* as Goel's, on planted components.

**Shi et al., ACL 2026 long 1808.** GRPO and SFT from Qwen3-4B-Base and Qwen2.5-7B on 47K math problems; sparse crosscoders at the
middle layer; RL keeps more shared features than SFT; 50 and 16 "generalization" features chosen on items where RL succeeds and base
fails; zeroing them −14.0 to −46.2, amplifying in base +12.5 to +55.6 (Tables 2, 3), scored on the same selected items, no random
features. (i) no. (ii) no. (iii) no. *Adopt:* nothing beyond the warning: select on one split, score on another.

**Bushnaq, Braun, Sharkey, SPD, 2506.20790 v2.** Each matrix as a sum of rank-1 subcomponents U_c V_cᵀ with a causal importance
g_c(x) from a small MLP on V_c·a, trained by stochastic masking; toy models only; not applied to a difference between checkpoints.
(i) partly: the gate is a function of v·x, on whole weights. (ii) no. (iii) no. *Adopt:* App. A.3's planted-mechanism check.

**The answers to (i) to (iii), with this pass's other reads.** (i) The reading of σ·u·vᵀ as v selecting inputs and u written is
published as an interpretation: Cai et al. App. E ("𝒗1 serves as the key, selecting the relevant input directions, 𝒖1 defines the
value direction injected into the output space", after Geva et al.), and Steer2Edit §3.5 ("when the edit should be activated by the
input"); nobody tests it per component. (ii) Published for RL weight changes (Cai et al., below); not for OLMo-3 RL-Zero. (iii)
Published: Watch the Weights labels singular vectors of ΔW with GPT-5.1; Ward et al. label rank-1 LoRA activations with gpt-5-mini.

**Cai et al., "On Predictability of Reinforcement Learning Dynamics for Large Language Models", 2510.00553 v3, ICLR 2026
[full text; appendix Tables 3 to 6 not parsed; Tables 7, 8 read with layout].** Per matrix, ΔW(1) = σ1·u1·v1ᵀ rescaled to ‖ΔW‖
(eq. 3), added to the base. 8 LLMs (13 in §1), PPO, RLOO, GRPO, Dr.GRPO, DAPO, with SFT and distillation controls; Qwen3-8B-Base
and others; MATH-500, AIME. Rank-1 "recovers an average of 99.17%" (§1) as relative accuracy, a ratio of accuracies, not the share
of the gain. Table 8: online DAPO 100% at every rank kept; offline SFT 2.5% at rank 1, 12.25% at 50%, 46.75% at 90%; offline
distillation 1.5 to 23.25%. Table 7: mean update norm 0.01 (DAPO) against 10.75 (SFT). [Inference: rescaling a truncated SFT change
to its full norm may alone break the model, as in our DARE 0.00; the paper does not say whether Rank-k% is rescaled.] Scaling the
rank-1 term peaks at λ ≈ 0.7 (Fig. 4b). *Adopt:*
accuracy against rank kept, read as the share of the gain, with and without rescaling and at matched realized change (X3). *Test:*
Δ = F − S at rank 1, 1%, 10%, 50%, 90%, both ways, on the 1,200 items: we predict the SFT column (Stage 2 is supervised).

## C. Rank-1 and low-rank changes as units; writing a QK change

Searched: `Rank-1 LoRAs encode interpretable reasoning signals`; `rank-1 LoRA recovers full fine-tuning gain RL reasoning 2026 arXiv
low-rank update RLVR rank analysis`; `"Rank-1 Dominance" reinforcement learning parameter update top singular subspace reasoning
AlphaRL`; `interpreting LoRA adapters singular vectors of weight difference fine-tuning interpret`; `editing attention head query key
weights rank-one edit change what head attends to language model`; `attention steering by editing key or query weights instead of
activations "attention steering" weight edit 2025`; `circuit editing attention head weights rank-one query key edit language model
2026 arXiv`; `rotary position embedding low frequency semantic channels high frequency positional attention heads "Round and Round
We Go"`; `interpreting QK circuit query key features rotary embeddings attention head mechanism low-rank bilinear 2025 2026
transformer circuits`; `Behaviorally Effective LoRA Writes Are Sparse and Structured`.

**Ward, Riechers, Shai, "Rank-1 LoRAs Encode Interpretable Reasoning Signals", 2511.06739, NeurIPS 2025 MI workshop [full].**
A rank-1 LoRA on all seven projections of every layer of Qwen-2.5-32B-Instruct, SFT on s1k-1.1 (1,000 R1 traces, 5 epochs): AIME'24
0.2333 / 0.5000 / 0.6000, MATH500 0.8340 / 0.9100 / 0.9220, GPQA 0.4899 / 0.5808 / 0.5909 (base / rank-1 / full), 73 to 90% of the
gain (Table 1). Each component's scalar activation (the input-side vector's projection) labelled by gpt-5-mini: monosemantic about as
often as MLP neurons (Fig. 1). Ablating all MLP adapters leaves 13.16% of the MATH500 gain, all attention adapters 86.84% (Table 2);
gate_proj components have the largest single effect. Steering along LoRA directions "inconclusive". No learning rate stated.
*Adopt:* labelling each rank-1 component's input activation as a neuron is labelled. *Test:* in `explore_1`, the share of written
rank-1 components whose label the editor's reason predicts, against the same share for random rank-1 components of equal norm.

**Sun et al., Steer2Edit, 2602.09870 v4, 8 Nov 2026 [abstract, §1, §3, §4 setup, App. I].** Closed form from a steering vector v to
rank-1 edits ΔW = λ·v̂·k̂ᵀ on each head's output projection and each down-projection column, with k̂ ∝ Wᵀv (the component's own
input sensitivity) and λ by an elastic net (soft threshold of cos(v, Wμ)). Against untuned rank-1 LoRA and full fine-tuning on the
probing sets (App. I): rank-1 LoRA "has negligible effect", no learning rate reported. *Adopt:* a `write_rank1` default with
k̂ ∝ Wᵀu when no probe exists. *Test:* the edit's log-odds gain at S's first wrong byte with k̂ = Wᵀu against a probe-derived k̂.

**Tiwari, Chordia, Prathosh, QK Product Steering, EMNLP 2026 Findings 742 [abstract, §1, §3, App. B.1].** Per head, SVD
of M = W_qᵀW_k; damp the top modes; realize the new product by a query-only update ΔW_q = (W_kW_kᵀ + λI)⁻¹W_k ΔMᵀ, keys fixed
(safe when keys are shared); matched random-mode controls change nothing. RoPE "act[s] around this product": not handled. **Lee, Belinkov,
Viégas, Wattenberg, 2602.04752 [§1 to 3, §7, App. E start].** Contrastive covariance ΔC = E[q k⁺ᵀ] − E[q k⁻ᵀ], with the other
factor held fixed, isolates the low-rank QK subspace of one feature (Llama 3.1-8B, Qwen3-4B); whether q, k are taken before or
after RoPE is not stated in the parts read. **Barbero et al., 2410.06205, ICLR 2025 [abstract, §1, statements in §4 to 5].**
Gemma 7B builds positional heads from the highest RoPE frequencies and puts most query/key norm in the lowest, which barely rotate
with distance. **Li et al., SEKA, 2603.01281, ICLR 2026 [abstract, §1 to 3].** k′ = k + gPk on chosen tokens at inference, P from
contrastive key covariances; position-specific, so it does not fold into W_k. Not read: MCircKE 2604.05876; Oskin 2609.10210's
attention-edit statement (pass 1 read its §1 to 5.2 only); 2609.01374 (abstract: LoRA effects sit in 2 to 4 write directions per
module).

**A recipe for a rank-1 QK write in this body** (`NOTES_attention.md`: post-norm blocks; q_norm, k_norm are RMSNorms over the flat
2,048-wide projection before the head split; then RoPE, rope_theta 500,000, 16 heads of 128). (1) Pick the query rows (S's first
wrong byte), the key the head should read (k⁺) and the one it reads now (k⁻). (2) Take q, k of head h after norm and RoPE; ΔC as
Lee et al.; its top pair gives the query-side direction a (128-wide) and the key-side one. (3) Write the query side only, as QKPS:
ΔW_q = ã·bᵀ, b the input detector (a probe for "this is an edit row" in the layer input, the "when"), ã = a placed in head h's 128
rows, divided elementwise by q_norm's weight, times the row's RMS. (4) RoPE: if the offset between query and target key varies
across items, keep a in the lowest-frequency pairs (θ_i·δ ≪ 1 over the offsets seen, θ_i = 500,000^(−2i/128)); if it is fixed,
use a = R(δ)·(key-side direction). (5) The RMS denominator is shared by all 16 heads, so read every head's attention before and
after on held-out items. (6) Controls: the same write with a random a of equal norm, and with b shuffled. *Test:* attention mass
on k⁺ at held-out edit rows, and the log-odds of the gold byte there, against both controls.

## D. Agents that write or edit weights, since 2026-11-07

Reread first: pass 3's Ding row (an agent chose whole tensors and strengths of MedGemma's delta for Gemma 3, no gradient comparison).
Searched: `LLM agent edits model weights directly "weight-space programming" November 2026` (ext.); `arXiv 2611 agent writes weights
language model edit compared with LoRA gradient fine-tuning equal parameters`; `"weight-space programming" arXiv 2611 skill transfer
agent edit second model held-out` (ext.); `Claude Opus 5.5 OR "Fable 5.1" OR "GPT-6 Astra" edits weights LoRA baseline same number
of parameters github November 2026` (ext.). Nothing new after pass 3's list (press on the 2 to 3 November post; oumi-ai, wsplab,
weightspace repositories; 2611.09382). **Answer:** no report puts an agent-written change against a gradient fit and a LoRA at equal
size, and none scores one on a second model. The nearest LoRA comparison is still MaceTenth's (§9, LoRA 18M against 572,941).

## E. LoRA as the comparison

Schulman and Thinking Machines, "LoRA Without Regret" (blog, 29 Sep 2025) [full]: with W′ = W + (α/r)BA, α = 32, A uniform at scale
1/√d_in, B = 0, one learning rate for both (PEFT's defaults; "we were unable to improve on these"), LoRA on all layers (attention-only
underperforms MLP-only at equal parameter count), the best LoRA learning rate is about 10× the full fine-tune's (fitted 9.8 over 14
models), about 15× for runs under about 100 steps, somewhat lower for rank 1 than for higher ranks; LoRA pays more than full
fine-tuning at large batch; for RL with policy gradients rank 1 matches full fine-tuning (Llama-3.1-8B on MATH and GSM; Qwen3-8B-Base
on DeepMath), for SFT low ranks fall off once the data exceed capacity. Morris et al., TinyLoRA, 2602.04118 [full text; tables in
part]: on Qwen2.5-7B-Instruct with GRPO, GSM8K 76% → 91% with 13 trained parameters and 95% with 120; SFT at those sizes 83 and 84%;
SFT "require[s] 100 − 1000x larger updates". Ward et al. (C): SFT rank-1 LoRA recovers 73 to 90% of a full fine-tune's reasoning
gain on Qwen-2.5-32B. Against: Yin et al., 2512.23165 [abstract, §2, Findings 1-2, Table 4], RLVR on R1-Distill-Qwen models
(main setting rank 32, α 64, lr 1e-5; the rank-1 run's α and rate not stated in the parts read): rank-1 40.5, LoRA 42.5, full 44.9;
Steer2Edit's untuned rank-1 LoRA did nothing. So a fair rank-1 baseline is PEFT-parametrized, on all matrices, with a rate sweep
around 10× the full or masked fit's rate. Our arm (`bytegraft_matched_grad_script.json`) writes U Vᵀ with no α/r at one rate; by
LWR's invariance (α → α/pq, LR_A → p·LR_A, LR_B → q·LR_B) PEFT's α = 32 equals our form with U's rate ×32 and V's unchanged.

## What this changes

| planned run or claim | change |
|---|---|
| `o_transfer_2` (O29) | Add the reviewer's arms: F − S on O at λ 0.1 to 1.5; F − S masked by O's gradient signs (GradFix) at 8.5M and at all entries; a random support fitted in S at 8.5M; S fitted on D_c to gold bytes, no F, at 8.5M; O fitted on D_c tokens at 8.5M. |
| O29 wording, `JOURNAL.md` "A reading to test" | Replace "a part adapted to F's byte interface" by Bolmo's mechanism: S's Stage-1 interface was trained to copy O's (4 layers, output likelihoods), F's Stage 2 retrained it; transfer to O therefore cannot by itself tell mechanism from fit (refuter: the gold-byte fit in S transfers as well). |
| Claim (b) wording | Cite Bolmo §5.2 (token to byte, full delta, scale 1), ZeTT and Chat Vector (scales below 1 after a tokenizer change) and GradFix (gradient-selected subset, same tokenizer); the new part is a fitted 0.8% subset, byte to token, above both the whole and the half of F's change. Half above whole (27.08 against 26.00) is one comparison on one item set: say so. |
| scripted LoRA arms (O23) | PEFT form (α = 32 at r = 1, A uniform 1/√d_in, B = 0, one rate) or U's rate ×32 in our form; sweep at least 3 rates around 10× the masked fit's 1e-5 peak (3e-5, 1e-4, 3e-4); report the best and all points. |
| X1, X6, HANDOFF (e) 5 | Row 1 is published for RL (Cai et al.); restate X1 as a replication on OLMo-3 RL-Zero math plus the untested part: per-component tests of v and u and agent labels. Read rank results as share of the gain, rescaled and unrescaled. |
| MISSION item 4, HANDOFF (e) 2 | The (when, what) reading of σ·u·vᵀ is published as an interpretation (Cai App. E, Steer2Edit); cite it; our part is testing it per component and writing with it. |
| rank-1 write tool (O22) | Add QKPS's query-only closed form with the recipe's q_norm correction and low-frequency RoPE pairs, and Steer2Edit's k̂ ∝ Wᵀu default; every written component ships with the random-a and shuffled-b controls. |
| labelling agents (X5) | Watch the Weights' 10 max / 10 min contexts with a ten-word cap; positive control: planted rank-1 components with known trigger and write (Goel), v-label and u-label scored apart. |
