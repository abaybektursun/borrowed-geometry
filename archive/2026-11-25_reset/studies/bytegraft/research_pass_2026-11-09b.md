# Research pass 3 for BYTEGRAFT, 2026-11-09 (delta on pass 2 of the same day)

The finding that most changes the instruments: at post-activation MLP neurons, first-order attribution has a median
error of 4.3 to 6.2% against exact patching, and the error grows toward layer 0. In GPT-2 the cubic-remainder constant
falls monotonically from 0.065 at layer 0 to 0.0001 at layer 11 (Zhang and Wang 2606.09899). So our 0.9998 at the
last body layer says little about layers 0 and 5. The all-row sum adds two failure modes no paper tests directly:
cancellation across rows, and a BOS row that may carry a massive activation.

Read levels. "Full": all of the text. "Main body": sections 1 to the conclusion, appendices only where named.
"Part": the sections named. "Not read": a search summary or abstract only; nothing below rests on one. Every item
not marked [full] is one where I did not read the full text; claims are taken only from the parts named. PDFs were
read as `pdftotext` text; two blogs went through WebFetch (a summarizing model reads the page). Items already in
`LIT_surgery.md` §9 or pass 2 are not repeated (Mondorf 2410.01434, Zhou 2605.07284, Deiseroth 2311.01544, Transluce's
RelP circuits, Hiraoka 2506.10641, Wang 2610.05978).

## A. Attribution patching away from the last layer and summed over rows

Our instrument: activation × gradient at the SwiGLU output (`silu(gate)·up`, the input of `down_proj`), checked
against exact zeroing. Bolmo's body is post-norm, `h = h + post_feedforward_layernorm(mlp(h))` (`RESEARCH_bolmo.md`
Q5), so an RMSNorm sits right after every neuron's write. Body row 0 is the BOS patch.

**Kramár, Lieberum, Shah, Nanda, AtP\*, 2024, arXiv 2403.00745 [main body, App. C.1].** Pythia 410M to 12B; nodes are
neurons and attention q/k/v/output, each at each position separately, never summed over positions. Two kinds of
false negatives: saturated attention softmax (fix: recompute the softmax for q/k patches, under two forwards) and
cancellation between direct and indirect effects (fix: GradDrop, L extra backwards). Scored as forwards needed to
verify the true top-K in attribution order; no per-layer numbers. They use the neuron post-activation because it
"makes the n ↦ L(n) function more linear" (fn. 8); a logit difference "is linear in the final logits and thus might
favor AtP" (fn. 10). Advice: plain AtP for neuron nodes on distributions, AtP\* on single prompts. App. C.1 works out
RMSNorm: holding the denominator fixed (stop-gradient) helps for large patches of similar norm to the signal and hurts
for patches small next to the residual. Heimersheim et al. 2507.02559 [§5.2 only] removed LayerNorm from GPT-2 small
and AtP on the residual stream did not improve (mean −0.026, s.d. 0.082 across layers).
*What we change:* score the check as AtP\* does, by the exact ablations needed in attribution order to recover the
exact top-10 and top-20, beside Spearman. A18 ablates every neuron already, so it costs nothing. Holding the post-norm
denominator fixed is measured as a variant, not assumed (adoption 2).

**Syed, Rager, Conmy, 2023, arXiv 2310.10348 [main body].** GPT-2 small; edge attribution patching recovered
hand-found circuits at ROC AUC 0.904 (IOI) and 0.896 (Greater-Than), above ACDC. Against activation patching on
docstring edges: R² = 0.27, slope 0.531, so AtP overstated effects about twofold. A KL target has zero gradient at
the clean run. *What we change:* report a slope beside Spearman, since a 2× overestimate passes a rank check; never
take attribution of a KL target.

**Hanna, Pezzelle, Belinkov, EAP-IG, COLM 2024, arXiv 2403.17806 [§1 to 4; tables skimmed].** GPT-2 small, six tasks.
Integrated gradients over m = 5 steps between clean and corrupted input embeddings; circuits more faithful than EAP's
on many tasks; overlap with hand-found circuits did not predict faithfulness. MIB (Mueller et al. 2504.13151, §3 and
App. D.2 only) found EAP-IG on inputs best on average, with plain EAP close. *What we change:* nothing now; IG costs
m backwards per layer and is the fallback if the one-backward variants fail at layer 0.

**Jafari, Eberle, Khakzar, Nanda, RelP, NeurIPS 2025 MI workshop, arXiv 2508.21258 [full].** Local gradients replaced
by layer-wise relevance propagation rules, all `.detach()` tricks in one backward: LN-rule (detach the RMS
denominator), identity rule (detach SiLU's factor), half-rule for a multiplicative gate
(`0.5·x·g(x) + 0.5·[x·g(x)]const`), 0-rule for linear layers. Pearson with activation patching over 100 IOI prompts,
whole MLP outputs per layer and position, AtP against RelP: GPT-2 small 0.195 against 0.992; GPT-2 large 0.006 against
0.956; Pythia-410M 0.501 against 0.948; Qwen2-0.5B 0.717 against 0.981; Qwen2-7B 0.471 against 0.622; Gemma2-2B 0.910
against 0.952 (Table 5). AtP is least reliable at GPT-2's MLP0, "an extended embedding". Not tested on single neurons.
*What we change:* the cheapest one-backward correction found; run it beside plain attribution (adoption 2).

**Zhang, Wang, "When Attribution Patching Lies", NeurIPS 2026, arXiv 2606.09899 v2 5 Nov 2026 [main body, App. B.2,
Tables 12-13].** Five families, 124M to 9B. The error is mostly the downstream network's response, not local
curvature (network curvature 2 to 66× the local one, r = 0.04). One Hessian-vector product removes the quadratic term
(about 3× one backward). Median relative AtP error (Table 13): pre-activation neurons 35.2% (Pythia-410M), 35.4%
(Pythia-2.8B), 32.8% (GPT-2); post-activation neurons 4.3% and 6.2%, where HVP gains only 2 to 7%; their advice for
post-activation MLPs is "Attrib. pat. suffices". GPT-2's cubic constant falls from median 0.065 at layer 0 to 0.0001
at layer 11, and the largest misses sit at layer 0. A reliability score R̃ = |δᵀHδ|/(2|Δ̂|) flags bad estimates at
AUC 0.70 overall, above 0.97 outside the smallest-perturbation quartile. *What we change:* this explains the 0.9998
(last layer, post-activation, short downstream path) and predicts the lowest Spearman at layer 0. HVP per neuron is
not adopted: one HVP per neuron costs about as much as exact ablation and buys little at post-activation.

**Zhang, Zheng, Wang, Guided-AP, 2026, arXiv 2610.27393 [abstract, §1 to 4, Tables 1 and 3].** MLP neurons of
Gemma-2-9B and Qwen3-14B/32B. Within one prompt many neurons' errors share one sign; shifting all estimates by the
median error of 256 exact measurements per layer lowers mean absolute error 17 to 26% at equal runtime; top-ten recall
"nearly perfect" either way. Each component's error recurs across prompts. *What we change:* test whether per-neuron
residuals (exact minus attribution) correlate across two items at one layer (adoption 9).

**Edin et al., GIM, arXiv 2505.17630 [§1 to 3, §6 text].** Gemma, Llama, Qwen 1B to 9B. Attention self-repair: when
several positions carry similar values, softmax redistribution makes the score gradient vanish. One-backward fixes:
softmax gradient at temperature 2, LayerNorm held fixed, gradients through products halved. Best average CPR on the MIB
circuit track; 2606.09899 finds it worse than plain AtP on per-head error in 12 of 13 tasks. *What we change:* the
temperature-2 softmax backward is a third variant (adoption 2); zeroing a neuron at every row changes keys and values
at many rows at once, the joint perturbation GIM targets.

**Sun, Chen, Kolter, Liu, Massive Activations, 2024, arXiv 2402.17762 [§1 to 3].** A few activations about 10,000×
the median, at the starting token and delimiters, appear abruptly in one early layer (LLaMA2-7B layer 2). Zeroing four
took WikiText perplexity from 5.47 to inf; setting them to their mean kept 5.47. They act as fixed biases and draw
attention. **Yu et al., The Super Weight, 2024, arXiv 2411.07191 [§1 to 3].** One scalar of an early `down_proj`
creates it; their directory lists OLMo-1B layer 1 `down_proj` [1764, 1710] and [1764, 8041]; pruning it sends
zero-shot accuracy to guessing. *What we change:* zeroing such a neuron at all rows breaks the BOS row, which the
deciding-row tools never see. Find them first (adoption 4) and report the check with and without row 0.

Not read: Ye, "Hidden Heroes and Gradient Bloats", arXiv 2602.01442 (4-layer toy models).

**Answers.** (1) Cheapest correction keeping one backward: RelP's detach rules; GIM's temperature-2 softmax backward
second. Both can be scored on the exact ablations A18 already computes. (2) By depth: no paper gives a per-layer
Spearman for single neurons. The nearest is 2606.09899: error largest at layer 0, shrinking with depth. RelP's
circuit scoring drops the first third of layers, citing Marks et al. (not read here). (3) No paper read tests a neuron's attribution summed
over positions against zeroing it at every position. AtP\* scores each (position, neuron) apart and takes absolute
values across prompts to avoid cancellation; our all-row sum has no such guard.

## B. How transformers copy the source and apply an edit, and where

**McDougall, Conmy, Rushing, McGrath, Nanda, Copy Suppression, 2023, arXiv 2310.04625 [abstract, §1].** GPT-2 small
head L10H7 (layer 10 of 12): when earlier layers predict a token already in context, it attends to it and lowers its
logit; this explains 76.9% of the head's effect and 39% of self-repair in one task. *What we change:* at the edit row
the copy byte must lose. Read F's last two layers for components with a large negative direct effect on S's copy byte
there (adoption 7).

**Datta, Marreddy, Mehler, Zhao, Mamidi, "From Early Encoding to Late Suppression", 2026, arXiv 2604.00778 [main
body].** Letter counting in Llama 3.2/3.1, Qwen 2.5, Gemma 2 (2B to 9B). Probes read the count above 80% at most
layers; outputs sit near the 33% chance level. In Qwen2.5-3B the penultimate MLP removes about 4% of the correct
answer's probability, the last layer's heads 9%, the last MLP 8%; in Llama-3.2-3B the last MLP alone 7.5%. No head
routes the character information (effects under 5%, scattered). *What we change:* with O10 (gold is S's second choice
on 63.7%), this predicts a late MLP suppression in S at the edit row, where the layer-15 tools already look.

**Feucht, Todd, Wallace, Bau, Dual-Route Model of Induction, COLM 2025, arXiv 2504.03022 [§1 to 4, App. D].**
Llama-2-7b, Llama-3-8b, OLMo-2-7b, Pythia-6.9b, and OLMo-2-1b, the model Bolmo-1B's body was built from. Token
induction heads copy verbatim and are sporadic, more often late; concept induction heads copy whole words from
mid-early layers. Ablating 32 token heads makes Llama-3-8b paraphrase instead of copy. *What we change:* S copies with
attention heads, which an MLP-only patch cannot rewrite; the patch must out-vote the copy at the edit row or change
what later heads read.

**Jobanputra, Veitsman, ..., Pavlick, Hahn, "Born a Transformer", 2025, arXiv 2505.21785 [abstract, mechanistic
section].** Pretrained models retrieve to the right of a query (induction) better than to the left (anti-induction);
fine-tuning removes the gap by strengthening anti-induction heads' attention; on fine-tuned GPT-2, ablating the
relevant heads drops accuracy to zero. *What we change:* `swap_word` needs the word before the one just written, a
leftward retrieval, so F's gain there may sit in attention. One forced byte completes 3 of 56 `swap_word` items
against 57 of 72 `del_word` (O15). Adoption 5 tests it.

**Wang, Hu, Du, Cheng, Wang, Zou, ICML 2025, arXiv 2502.11812 [abstract, §1, §4].** Pythia-1.4B, GPT-Neo-2.7B,
OPT-6.7B fine-tuned on math tasks they first fail. EAP-IG circuits keep their nodes and change their edges: edge
change rate 2 to 3× the node rate; added nodes in middle and late layers, changed edges in the middle, shallow layers
nearly fixed. *What we change:* this fits "copying single neurons flips 2 of 300". If the skill is new connections,
the patch must rewrite input rows (gate/up) of neurons that read new directions; read the slice results (H3) so.

**Prakash et al., "Language Models Use Lookbacks to Track Beliefs", ICLR 2026, arXiv 2505.14685 [abstract, §1 to 2,
§4 layer statements].** Llama-3-70B (80 layers): source tokens hold reference IDs at layers 20 to 34; the recalled
token holds address and payload at 33 to 38; the final token gets the payload only after layer 56, by attention.
*What we change:* the field's version of O16. The mark is written at source rows in early-middle layers and read at
the last row late, so the marking neurons are found only by the all-row tools and `by_row`.

Searched, not found: a circuit analysis of deleting, inserting or substituting a word in an in-context task; a
mechanistic study of a byte-level or hierarchical model on CUTE-style editing.

**Where such a mechanism usually sits.** Copying and leftward retrieval: attention heads, mid-early (concept) to late
(token). Marking the target: residual subspaces at the source rows, early-middle layers. The final choice between copy
and edit: the last one or two layers, MLPs and heads, often as suppression. An MLP-only patch has two places: late MLP
neurons at the edit row, and early-middle MLP neurons at the source rows that change what later heads read.

## C. Fixing one decision in a generation

**Huang et al., Transformer-Patcher, ICLR 2023, arXiv 2301.09785 [§1 to 5.1, Tables 1-2].** One added neuron in the
last FFN layer per mistake; for generation, one per wrongly generated token under teacher forcing. An activation loss
makes the key fire on the mistake's query; a memory loss keeps it silent on 40,000 stored queries (margin 3 for GeLU);
the value is trained on the task loss. BART-base, zsRE: success 0.9987, paraphrases 0.82, earlier edits kept 0.99,
train and test accuracy kept 0.997 and 0.996. *What we change:* the template for a one-decision weight edit with a
detector inside the neuron; its two losses become checks the editor runs on any written neuron.

**Hartvigsen et al., GRACE, NeurIPS 2023, arXiv 2211.11031 [§2, results text]; Lee et al., CAST, ICLR 2025, arXiv
2409.05907 [§3 in part].** GRACE swaps a layer's output when the query is within a radius of a stored key, at "only the
final token of an input prompt". CAST adds a behavior vector only when the hidden state's cosine with a condition
vector passes a threshold (condition read at layer 7, behavior added later). *What we change:* nothing directly; a
SwiGLU neuron can hold the same detect-then-act pair in weights (next row).

**Uhlemann (NeoCortex), "Knowing Is Not Committing" v0.3, 2026-11-09, github.com/NeoCortex0815/knowing-is-not-committing
[§3.6 to 3.8 and §8 full; rest skimmed].** Human-directed with Claude Opus 5.5 as assistant (§8), not an autonomous
agent. 16 quiet SwiGLU neurons in layer 15 of Qwen3.5-0.8B rewritten: gate rows a condition probe above a threshold,
up rows a context probe, down column the mean ∂log p(action)/∂h at the wanted positions; the SwiGLU product is the
AND. A "sign rule" keeps the context term non-negative where SiLU is in its negative lobe; the first build broke it
and fired on the last prompt token in 9 to 10 of 30 runs. Offline: fired at 6 of 8 correct candidate ends, 0 of 8
elsewhere. Pre-registered generation test: 31 against 23 correct of 60 (p = 0.021); on fresh problems 70 of 120, which
met neither line. *What we change:* the recipe and its seven-position offline check fit the editor's first target
(adoption 6).

**Fei, Razeghi, Singh, Nudging, 2024, arXiv 2410.09300 [§1 to 2, §4.2, §5].** Where the base model's top-1
probability is under a threshold, a small aligned model writes the token. A 0.5 threshold catches over 80% of the
positions where aligned and base differ, at 11% of positions; on Gemma-2, nudging 5% of tokens recovers 93% of the chat
model's score. *What we change:* read S's top-1 probability at edit rows against copied rows (adoption 8).

**Ruan et al., Critical Token Fine-Tuning, arXiv 2510.10974 [abstract, §1, Tables 1-2].** Loss only on tokens where
every substitute makes the answer wrong (6.7 to 11.6% of tokens). Qwen2.5-7B, 11 math benchmarks: SFT 52.8 against
59.2. *What we change:* a gradient arm with the loss only on edit-row bytes (adoption 10).

Not read: Lin et al., "Critical Tokens Matter", arXiv 2411.19943; GAPS, arXiv 2609.01878. No paper found turns a
first-divergence diagnosis into a weight edit at that position beyond T-Patcher and the NeoCortex recipe.

## D. Agents writing changes to existing weights, new since 2026-11-07

| item | date | what, measured | size | gradient comparison | installs or repairs |
|---|---|---|---|---|---|
| Ding (Doctronic), "Weight-Space Programming at Scale", ray-invnt.github.io [WebFetch, first 100k of 435k chars] | 2026-11-07 | Claude Fable 5.1 chose which parts of MedGemma 4B's delta to add to Gemma 3 4B: VQA-RAD 31.9 to 50.1 (MedGemma 49.6), SLAKE 34.4 to 65.9 (58.3). The skill sat in layers 0 to 16 of 34, mostly early MLPs; attention and MLP changes had to move together; about 28% of the change was a rescaling the norms cancel. Text and table disagree on two numbers. | vision tower plus MLPs of layers 0 to 16 (about 1.76B), the rest at half strength | none | installs a fine-tuned checkpoint's skill, at whole-tensor size |
| Emara, Chang, Abdelfattah (Cornell), wsp-ptq, github.com/yahya010/wsp-ptq [README full; blog via WebFetch, 100k of 136k] | 2026-11-08 | Claude Opus 5.5 repaired a 3-bit Nemotron-3.5 30B-A3B against its NVFP4 reference, fitting forbidden: GSM8K 71.4 to 91.6 (reference 95.0), MATH-500 60.8 to 82.2. It restored one matrix at a time from the reference and measured the KL gap closed; a layer-4 `out_proj` alone closed about two thirds of the code and prose gap. The broken weights read an input channel near 50 on the first three tokens. README says three matrices, blog two. | 0.0008% of weights | beats the fitted well-calibrated 3-bit (80.8 MATH) | repairs toward a reference |
| Uhlemann, NeoCortex (§C) | 11-08 to 09 | condition-and-context reflex in 16 neurons | 16 neurons | none | repairs; human-directed |
| Hu et al., arXiv 2611.09382 [abstract, §2 to 3 in part] | submitted 11-06, listed 11-09 | 16 agent runs on Qwen3.5-0.8B/9B; best +29.45 MATH-500 from 1,023 parameters; 6 of 16 kept the original weights | down to 1,023 | none | repairs (thinking loops) |
| Zhang, Wang, Lin, arXiv 2611.09376 [abstract, §4 to 5 in part] | submitted 11-06, listed 11-09 | GPT-6 Astra edited 65 token-embedding rows of π0.5: 86.3% to 92.0% on 765 held-out paraphrases; declined 12 of 13 other candidates; "precise lexical repair, not general acquisition of missing robot capabilities" | 65 rows | none | repairs |
| Abbas, weightsmith, github.com/adeeb10abbas/weightsmith [README, `study/results/ctrl/README.md` full; paper not read] | study 11-06, round 2 11-07 | seven blind Claude Opus editors, closed-form edits only; one accepted: a rank-one change to the gripper column acting only in premature-release states, 11/64 to 27/64 held-out (p = 0.0037). A repurposed MLP unit (gate, up, down) gave 18/64 to 27/64 (p = 0.12). "No edit without a known-good input." | 1,024 values | none | repairs |
| fus3r, wspserve [README full] | 11-08 | every one of 88 GPT-6 Astra edits in the released Sparks sessions is a channel scaling or a rank-one projection | — | — | measures others' edits |

Found, not read: khordoo/dusty-wsp (8M model rename, 11-09), arXiv 2611.09271 (games), arXiv 2611.09559 (Butkeraites,
now on arXiv), conceptcountry (overthinking, Qwen3.8-27B).

**The answer.** No item has an agent installing a later checkpoint's skill into existing weights against a gradient
baseline. The closest is Ding: an agent moved a fine-tuned checkpoint's skill into its base by choosing tensors and
strengths, at whole-tensor scale, with no gradient comparison. W1 as restated (B8) holds; its distinguishing parts
are now the size axis (smaller than a gradient fit at equal accuracy) and a reason per neuron. Ding, wsp-ptq and
weightsmith agree that success came where a known-good model or input existed; here F and the forced byte are that.

## Proposed adoptions, ordered by what they change

1. **Score the attribution check by verified recall** (AtP\*, Syed). At layers 0, 5, 10, 15, gold and margin
   targets, deciding row and all rows: beside Spearman, the exact ablations needed in attribution order to recover
   the exact top-10 and top-20, and the slope of exact on attribution. No new forwards.
2. **Three one-backward variants against the same exact ablations** (RelP, GIM): plain attribution; LRP rules (detach
   every RMSNorm denominator including `post_feedforward_layernorm`, detach SiLU's factor, half-rule on
   `silu(gate)·up`); softmax backward at temperature 2. Prediction before data: all three within 0.01 at layer 15,
   plain attribution lowest at layer 0. The editor gets the variant that passes at each layer. 3 backwards per layer.
3. **Guards on the all-row sum.** Per neuron, the cancellation ratio |Σ_r A_r| / Σ_r |A_r| and row 0's share of
   Σ_r |A_r|. The top 20 by exact all-row effect are ablated twice more: rows 1 onward only, and row 0 only (40
   forwards per layer). Fixed now: a neuron with ratio under 0.3 or row-0 share over 0.5 is verified exactly before an
   editor may act on it.
4. **Massive-activation scan of both bodies.** On 20 items, per layer, the largest |residual| per row, and the neurons
   whose `down_proj` write at row 0 exceeds 100× the layer's median write. Listed in the editor's data folder as not to
   be edited; A18's Spearman reported with and without them. Uses forwards stage A already runs.
5. **Split the body swap into attention and MLP** (Born a Transformer, dual route, Ding). Two decode states on the
   1,200 items: S with F's body attention only (q, k, v, o, `q_norm`, `k_norm`, `post_attention_layernorm`) and with
   F's body MLPs only (gate, up, down, `post_feedforward_layernorm`), about 9 minutes; then per layer, attention and MLP
   apart, teacher-forced margin at the edit row on `del_word` and `swap_word` items (32 states). Prediction: MLP-only
   recovers more of `del_word` than of `swap_word`. If MLP-only recovers under a third of the body's gain on every word
   task, the MLP-only rule for the patch goes back to Fable before round 1.
6. **The editor's first target as a written neuron with a detector inside** (T-Patcher, NeoCortex, weightsmith). At
   the `del_word` edit row: gate rows from a probe separating edit rows from copied rows at the MLP input, up rows from
   a context probe, down column from the mean gradient of B4's margin at the edit row; placed in the quietest neurons
   of the chosen layer; sign rule checked. Offline check: fires on held-out `del_word` edit rows; silent on copied rows,
   ordinary text, the last prompt row, and other tasks' edit rows. Offered as one tool and one worked example.
7. **Copy-byte suppressors in F** (copy suppression, letter counting). At the edit row, each neuron of F's layers 14
   and 15: direct effect on S's copy byte, against S's same neuron. Neurons strongly negative in F and not in S are the
   first candidate list for the 63.7% of items where gold is S's second choice.
8. **S's own uncertainty as the detector** (Nudging). From the stored rows, if they hold S's top-1 probability per
   answer row: the share of edit rows under 0.5 against the share of copied rows under 0.5. No GPU.
9. **Do attribution errors recur across items?** (Guided-AP). A18 at one early layer on two items; correlate
   per-neuron residuals (exact minus attribution). Above 0.5, item 1's residuals correct item 2's ranking, scored by
   adoption 1.
10. **A gradient arm with the loss only on edit-row bytes** (CFT), beside the all-answer-bytes loss, same support and
    size. The agent must beat the stronger of the two.

Not adopted: HVP per neuron (2-7% gain at post-activation, cost near exact ablation); holding the post-norm
denominator fixed on its own (AtP\* C.1; no gain in LayerNorm-free GPT-2).
