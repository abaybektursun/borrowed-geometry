# LIT_bytes: byte-level models, H-Net, and the graft idea

Date: 2026-11-05. Scope: literature and artifact facts only. No experiment design.
Tags: `[reported]` means a source states it. `[metadata]` means read from the GitHub or Hugging Face API.
`[inference]` means my own reading. Downloaded pages were treated as data.
Coordinator update, same day: the merge method is now an LLM editor with a kernel, the two models and a compute budget, no gradient training. Sections "Ideas found" and "What an LLM editor can read, write or attach by hand" answer it.

## Ideas found

Every way I met of grafting, transplanting or connecting networks, subnetworks, abilities or skills. `[inference]` marks ideas that are mine. Thresholds in the last column are proposals, not pre-registered values.

| ID | Idea | Source, read level | How an LLM editor could use it | Observation that would refute it |
|---|---|---|---|---|
| I1 | **Delta transfer (Task Arithmetic).** Add `θ_post − θ_base` to matched layers | Bolmo §5.2, App. D, FULLTEXT | Copy any edit found on a token model to its byte counterpart, or the reverse, with no training | The same delta on a Stage 1 checkpoint gives under half the gain it gave the source model |
| I2 | **Direction removal.** Subtract one direction from 64 MLP output columns in two layers | Weight-Space Programming (WSP) Exp. 8, FULLTEXT | Search the public H-Nets for a repetition direction; issue #11 and the jfrick card report repeated output | No single direction predicts repetition, or repeat rate is unchanged against an equal-size random-direction edit |
| I3 | **Small separate path.** A few units per layer read chosen inputs and switch off on a condition | WSP Exp. 4, FULLTEXT | Write one narrow behavior into main-network MLP units | At 1.27B, the path moves the behavior no more than a same-size random path (Exp. 4 had 171,664 weights) |
| I4 | **Circuit graft between different models.** Stated as future work, no result | WSP "What Comes Next", FULLTEXT | Direct statement of the plan: copy a circuit from H-Net into a token model | Target gains no ability beyond a shuffled-circuit control; WSP's Gemma run already failed to add ability |
| I5 | **Copying-head transplant.** `[inference]` from reading induction heads by matrix products | WSP Exp. 3, FULLTEXT | Locate copying heads in one main network and write them into another through a width map | Repeated-string copying score of the edited head stays at or below 0.02 (true copying heads: 0.22 to 0.55) |
| I6 | **Affine stitch.** Maps between residual streams move SAEs, probes and steering vectors | Chen 2506.06609, ABSTRACT + Fig. 1 (maps are trained) | Fit the map in closed form in the kernel `[inference]`. Whether least squares counts as "no gradient training" is the coordinator's call | R² is no better than a random-subspace comparison matched on energy, or a moved steering vector has no effect |
| I7 | **Stitch layers between fixed models.** Small layers feed fixed experts into a fixed seed | BTS 2502.00075, ABSTRACT; StitchLLM, search summary | Reuse the connection points; write the stitch by closed form or by hand | Non-zero stitch scores no better than a zeroed stitch on the expert's domain |
| I8 | **Closed-form layer merges.** PLeaS, RegMean, RegMean++, NAN | Search summary only | Older merge class, dropped by the coordinator. Recorded only; could be one kernel subroutine | Merged layer scores below both parents |
| I9 | **Token table as a byte residual.** Add the longest-suffix token embedding to each byte embedding | Bolmo §3.1, FULLTEXT | Build the lookup in the kernel; attaches a token table to a byte model without training | Encoder output at token ends is no closer to the token embedding than with a shuffled lookup |
| I10 | **Byte table from token table.** `E[b]` is the mean of embeddings of tokens containing byte b | ByteChunk Eq. 4, FULLTEXT | One closed-form write of the 256-row table | BPB no better than random init on the same body (ByteChunk: 3.13 against 4.2) |
| I11 | **New-token embeddings from old ones.** FVT, FOCUS, OMP | Bolmo §2, §5.1, FULLTEXT; OMP search summary | Write a chunk's embedding as a sparse combination of token embeddings | Reconstruction error stays high; Bolmo App. E reports high-rank tables |
| I12 | **Token model to byte probabilities with no decoder.** Marginalize tokens, or online BPE | H-Net App. A.3, FULLTEXT; Singh 2604.07466, TokShop paper, search summary | Attach a kernel algorithm in place of decoder weights | Cost per byte exceeds budget (H-Net calls these impractical for sampling), or byte and token likelihoods disagree |
| I13 | **External boundary injection.** Replace router output with another source's boundaries | H-Net code `ChunkLayer`; Cartesia Post II, FULLTEXT | Feed BPE or another model's boundaries into a public checkpoint | BPB with injected BPE boundaries is no better than random boundaries at the same rate |
| I14 | **Threshold edit.** Move the 0.5 boundary threshold | AdaptiveChunking pilots card; H-Net code | One scalar change to chunk rate | Chunk rate does not move because `p` is saturated (§2.2.3 expects values near 0 or 1) |
| I15 | **Compile the tokenizer into weights.** `[inference]` | WSP Exp. 6, FULLTEXT; Bolmo §3.1.1, FULLTEXT | Write BPE rules as a small network with one byte of lookahead, then use it as the router | Held-out boundary accuracy is under 99%. Control: Bao's separate router gave LAMBADA 39.1 against 69.5 |
| I16 | **Export chunks as a fixed vocabulary.** `[inference]` for H-Net | ByteSpan 2506.18639, ABSTRACT; H-Net App. A.3 | Count chunk strings, average their vectors, hand the table to a token body | Top 128k strings cover under 90% of bytes, or one string chunks differently across contexts (Cartesia's in-context tokenization) |
| I17 | **Entropy boundaries from a small model.** | BLT, ABSTRACT; Post II, FULLTEXT; Bolmo §5.1 | Written rule computed in the kernel; no router weights touched | No better than fixed-width chunks at the same rate |
| I18 | **Per-example merges of tokens.** | Bolmo §5.1, FULLTEXT; Feher 2411.18553, search summary (uses a trained hypernetwork) | Merge adjacent tokens; write the merged embedding as a mean `[inference]` | Worse than SuperBPE transfer at equal compression |
| I19 | **Reuse a trained public connector.** `[inference]` | Bolmo Stage 1 repos, HAT repos, metadata | Take `Llama-3-Blama-8B-Stage1` byte parts as a ready connector to Llama 3 8B, then attach H-Net parts to it | Connector plus source body disagrees with the source model at token ends beyond the Stage 1 gap |
| I20 | **Spare main-network coordinates.** `[inference]` from code | H-Net `pad_dimension`, `[..., :D]` | Replace the constant padding block with per-chunk features, such as a projected token embedding | Main output responds to these coordinates no more than to a random-direction control |
| I21 | **Zero-gain attach, then gain sweep.** `[inference]` from zero-init residual | H-Net §2.3, code | New path starts as an exact no-op; raise gain by hand across forward passes. Gain 0 is the identity pair | Every gain above 0 is worse than gain 0 on the target measure |
| I22 | **Boundary-logit offset.** `[inference]` | Bolmo §3.1.1; Haltiuk, FULLTEXT | Add one constant to the 256 boundary classes of the 512-class head to change decode patch rate | Bytes per patch does not move, or the next-byte marginal moves more than under a control offset |
| I23 | **Score after n fixed layers.** Match representations after 4 layers, not at the embedding | Bolmo §3.2.1, FULLTEXT | Use as the editor's read-only score between edits | n = 4 distance ranks hand edits no better than n = 0 on the target measure |
| I24 | **Interleaved byte and word layers.** | Edman, Fraser 2609.00463, ABSTRACT + conclusion | Insert byte-rate layers between token-body layers; authors say adaptation may need a novel approach | CUTE does not rise after insertion |
| I25 | **Draft and verifier coupling.** Small byte network every byte, large network on chunks | H-Net §2.4, FULLTEXT | Couple a token model and a byte model at runtime, no weight edit `[inference]` | Coupled pair scores below the token model alone at equal compute |
| I26 | **Ability localized to Q and K.** HAT adapts long context by training only query and key projections | HAT §4.2, FULLTEXT | Limit hand edits for long context to those matrices `[inference]` | Edits to Q and K change long-context score no more than edits elsewhere |
| I27 | **Factor the token table into byte factors.** `[inference]` | Kronecker 2605.29459, search summary; Bolmo App. E | Write a structured table by SVD or Kronecker factors | Explained variance stays low at usable rank |
| I28 | **Separate next-byte and boundary distributions.** A hypothesis, no results | Haltiuk 2608.03599, FULLTEXT | Edit one marginal, read the other; `1 − F1` is the boundary read | An edit to the next-byte marginal moves boundary divergence as much as a control |
| I29 | **Copy-and-shift position map.** Chunk at a token's first byte pairs with the previous token | H-Net App. F, FULLTEXT | Written rule for pairing byte and token positions in any read or stitch | The unshifted map stitches equally well |

## Answer in 5 lines

1. H-Net (arXiv 2507.07955, ICLR 2026) is the right object: of the families I found, it is the only one at 1B+ parameters with boundaries learned end to end and public weights. Bolmo and Bwen score higher, but their boundaries are trained to copy a tokenizer.
2. Trained H-Net weights are public: six ungated checkpoints in `cartesia-ai/hnet_*`, 2.7 to 7.0 GB, with configs in `goombalab/hnet` (MIT, HEAD `3673fe1`). Direct weight edits on a real trained model are possible.
3. The H-Net behind the October 2026 claims (3.67B parameters, ">10x" against SmolLM3) has no public weights. The public 2025 models score 52.5 and 53.2 on Bolmo's 1B suite, against 58.3 for OLMo 2 1B (Bolmo Table 2).
4. The supervised hybrid is already done, three times: H-Net Appendix F (Llama 3.2 3B held fixed, average 0.617 against 0.647), Bolmo Stage 1 (public checkpoints), and Bao et al. 2602.01007. All three train a new encoder from random init and supervise boundaries to the tokenizer.
5. I found no work that reuses a trained end-to-end H-Net encoder, with its own unsupervised boundaries, in front of a token-trained body. The nearest work with freer boundaries (ByteChunk 2608.27658) reaches only 3.13 bits per byte.

## What an LLM editor can read, write or attach by hand

An editor can work by hand on H-Net's small labelled interface: 3,672,064 weights in 1-stage XL, about 0.29% of 1.27B, plus a few code-level settings. Main-network attention and MLP columns are plausible targets, because WSP shows both on other models. I found no hand-edit method for Mamba-2 layers, and those layers hold the learned encoding.

### What is shown so far

Source: Takehi, Teoh, Zhang, Khattab, "Sparks of Weight-Space Programming", blog post, 2026-11-02, GPT-6 Astra, FULLTEXT. Not peer reviewed. Logs are public at `RikiyaT/lm_understand-logs`.

- Setup at scale: a Python kernel over the weights, no GPU, 10, 25 or 50 forward passes, no training or gradients (Exp. 8).
- Read: named the training language of 7.16M character transformers from the middle blocks alone, and found every copying head (Exp. 3).
- Fix: Qwen3.5-0.8B, 131,072 weights, MATH-500 7.9% to 48.1% at 50 forward passes. At 10 and 25 forward passes it reached only 12.3% and 14.1% (Exp. 8).
- Write: 1.48M Go network from zeros, from 336 lines of Python (Exp. 6).
- Failed: weights alone could not identify a sycophantic Gemma 3 270M. Attention patterns on its own texts were enough (Exp. 7).
- Failed: on Gemma 3 270M MATH-500 stayed between 6.8 and 7.7. The authors conclude edits can remove an obstacle but could not add an ability the model lacked.
- The Qwen edit removed a loop. It did not add math knowledge. That limit applies directly to a graft that aims to add ability `[inference]`.

### H-Net parts, sized for `hnet_1stage_XL`

Key names follow `mixer_seq.py`, `hnet.py` and the conversion mapping in transformers PR #50167. `Shown` means shown on another model. `Code` means it follows from the code. `Untested` means I found no example.

| Part | Key | Size | Read | Write | Attach |
|---|---|---|---|---|---|
| Byte embedding | `embeddings.weight` | 256 × 1024 | Yes; rows are labelled by byte | Yes (I10) | Fixed at 256 rows; `bos` 254 and `eos` 255 share byte values |
| Byte head | `lm_head.weight` | 1024 × 256 | Yes; columns are labelled by byte | Yes, untied | Fixed at 256 outputs |
| Router | `backbone.routing_module.{q,k}_proj_layer.weight` | 2 × 1024² | Yes; distance from identity is directly readable | Yes, but see limits below | Code: `boundary_mask` is an argument of `ChunkLayer` (I13) |
| Threshold | Not in checkpoint | 1 scalar | Code | Code (I14) | n/a |
| Residual projection | `backbone.residual_proj` | 1024² + 1024 | Yes; started at zero, so all of it was learned | Yes; zeroing removes the byte skip | Code: sum at Eq. 3 accepts any added term (I21) |
| Padding | `backbone.main_network.pad_dimension` | 1024 (512 at L) | Yes | Yes | Code: constant can become per-chunk (I20) |
| Truncation | Code `[..., :D]` | First 1024 of 2048 output coordinates | Code | Code | Decoder sees only these |
| Dechunk, STE | No weights | 0 | n/a | Code: setting `P = 1` turns smoothing off | n/a; STE is 1 in the forward pass |
| Main attention | `backbone.main_network.main_network.layers.*` | About 4D² per layer | Shown (Exp. 3) on a character model | Untested on H-Net | Width 2048 here; a token body of another width needs a map |
| Main MLP | Same, `.mlp` | About 8D² per layer | Shown (Exp. 8) | Shown as column edits (Exp. 8) | Shown as a small path (Exp. 4), at 171,664 weights |
| Encoder, decoder | `backbone.{encoder,decoder}.layers.*` | 4 + 4 Mamba-2, about 6.3M each | Untested | Untested | Output is reachable at Eq. 2 and 3 |
| Runtime state | Router last vector, EMA last value, KV and SSM caches | Per step | Needs a forward pass | Code | Code |

- The byte tables, router and residual projection total 3,672,064 weights. The jfrick card reports 3.7M for its equivalent parts at the same D0.
- Every weight in that total is at the byte or router interface. None is in the Mamba-2 stack.

### Bolmo handles, for comparison

- Stage 1 global layers equal the source model's layers, per the README. A subtraction check is possible by metadata and a weight read `[inference]`.
- Delta transfer works on these layers with no training (I1). Encoder and decoder cannot move this way, because the source has no matching parameters (App. D).
- Boundary is a head class (512 outputs), so its marginal is a labelled, writable object (I22).
- A retained token table sits at the input (I9).

### Limits on hand editing, from sources

- Boundary behavior is not stored in the router matrices alone. AdaptiveChunking froze `W_q` and `W_k` at step 53,410 while the encoder kept training, and allocation drifted back in two of three seeds. Bao's separate router gave LAMBADA 39.1 against 69.5 (Table 10).
- Boundaries depend on context. Cartesia reports in-context tokenization, though on its unreleased model.
- Oracle boundaries nearly close the gap. With true token boundaries a trained encoder reaches LAMBADA 70.7 against the teacher's 70.1 (Bao Table 3). Bolmo App. A attributes most of the remaining Stage 1 gap to boundary errors. So the boundary is the part to fix first `[inference]`.
- Every published fit of a byte encoder to a token body used gradients: at least 1B bytes, usually 30B or more. I found no no-gradient fit.
- `HNetForCausalLM.step` asserts batch size 1, so forward passes that generate text run one sequence at a time in the original code. Scoring by `forward` in packed mode is batched. This affects a forward-pass budget `[inference]`.
- Chinese-class repetition (issue #11) and greedy repetition in the jfrick card are the closest H-Net match to the failure WSP fixed. Whether it comes from one direction: not established.

## H-Net mechanics

Source: arXiv v2 PDF, 39 pages, all sections and appendices read. Code: `goombalab/hnet` at `3673fe1`. The ICLR PDF could not be opened (see Open facts).

### What is learned

- A byte embedding table, 256 by D0 [code `mixer_seq.py`].
- Encoder and decoder weights at each stage, and the main network weights.
- Two d by d linear maps W_q and W_k in the router, no bias, initialized to identity [code `dc.py`].
- A zero-initialized residual projection, computed in fp32 [§2.3, code `hnet.py`].
- One shared trainable padding vector per stage, of size D(s+1) − D(s) [§2.1.2, code `pad_dimension`].
- An untied output head, D0 by 256, in the released configs [`tie_embeddings: false`].
- No vocabulary is learned. The chunk vector is a selected encoder output, not a lookup.

### Data flow, one stage

1. Bytes go to the embedding, then encoder E (Eq. 1). The encoder ends in RMSNorm (§2.3).
2. The router computes `p_t = (1 − cos(q_t, k_(t−1)))/2` and `b_t = 1{p_t ≥ 0.5}`; `p_1 = 1` (Eq. 4).
3. The downsampler keeps vectors where `b_t = 1` and drops the rest. No pooling (§2.2.1). Appendix E.1 reports pooling and cross-attention gave no gain.
4. The kept vectors are padded with the shared vector to width D1, then go to main network M.
5. M's output is cut to its first D0 coordinates (§2.1.2, code `hidden_states[..., :D]`).
6. Dechunk applies an exponential moving average over chunks: `z̄_t = P_t ẑ_t + (1 − P_t) z̄_(t−1)` (Eq. 5). The code runs this through the Mamba-2 kernel.
7. The upsampler repeats each chunk until the next boundary (Eq. 8) and multiplies by `STE(c_t)`, which is 1 in the forward pass (Eq. 6, 7, 9).
8. The result is added to `Linear(x̂)` (Eq. 3), then goes through decoder D and the byte head.

For S stages the main network of one stage is another H-Net. Loss: `L = L_AR + α Σ L_ratio`, α = 0.03 (§2.2.3).

### How the boundary is made differentiable

- The hard `b_t` has no gradient. Gradient reaches the router through three paths:
  - the moving average in Eq. 5, weighted by P_t;
  - the straight-through factor in Eq. 7 and 9;
  - the ratio loss, through G, the mean of p_t (Eq. 10).
- `L_ratio = N/(N−1) · ((N−1)FG + (1−F)(1−G))`. It targets a fraction 1/N. The code in `hnet/utils/train.py` matches.
- Ablation (Fig. 7): removing smoothing gives severe fluctuation in compression ratio and worse bits per byte. Removing cosine routing or STE is reported as less critical.
- The authors state `p_t` is not a formal probability (footnote 7).

### Paper and code differences

- Eq. 4 writes `q_t` with `k_(t−1)`. The code applies `q_proj` to t−1 and `k_proj` to t. The maps are symmetric at init, so this is a naming swap `[inference]`.
- `HNetForCausalLM.step` asserts batch size 1.

### Block types and dimensions

From `configs/*.json`. `m` means Mamba-2 without MLP, `T` means Transformer with SwiGLU. All configs use 16 heads, `d_state` 128, `d_conv` 4, `expand` 2.

| Config | Layout (E0, E1, M, D1, D0) | d_model | d_intermediate | Paper params | BPIC |
|---|---|---|---|---|---|
| `hnet_1stage_L` | m4, T22, m4 | 1024, 1536 | 0, 4096 | 680M | 4.8 |
| `hnet_2stage_L` | m4, T1m4, T26, m4T1, m4 | 1024, 1024, 1536 | 0, 2816, 4096 | 870M | 7.0 |
| `hnet_1stage_XL` | m4, T24, m4 | 1024, 2048 | 0, 5504 | 1.3B (1.27B in Bolmo Table 2) | 4.7 |
| `hnet_2stage_XL` | m4, T1m4, T27, m4T1, m4 | 1024, 1536, 2048 | 0, 4096, 5504 | 1.6B | 6.9 |
| `hnet_2stage_XL_chinese` | as XL, T30 | as XL | as XL | not stated | 5.81 |
| `hnet_2stage_XL_code` | as XL, T28 | as XL | as XL | not stated | 7.23 |

BPIC is bytes per innermost chunk (Table 1, Table 4). Target ratios: 6-DC for 1-stage, (3,3)-DC for 2-stage.

Parameter share `[inference]`, using the paper's 12D² and 6D² per layer (footnote 14):
- 2-stage XL: main about 1.36B, stage 1 about 0.17B, stage 0 about 0.05B. The sum, 1.58B, agrees with 1.6B.
- The byte-rate encoder and decoder together are about 3% of parameters. In 1-stage L the encoder and decoder together are about 7%.

### Compute matching

- Reference: a Llama-architecture BPE Transformer at GPT-3 L (T24, D 1536, 760M) and XL (T24, D 2048, 1.3B), GPT-2 tokenizer, 4.6 bytes per token (Table 1).
- Layer counts of the other models were adjusted to match FLOPs (§3, Appendix B). Measured GFLOPs per byte: 0.42 and 0.43 at L; 0.69, 0.72 and 0.69 at XL (Table 2).
- Data: 100B token subset of FineWeb-Edu, 8192 bytes or 1792 tokens per sequence, batch 256, AdamW, warmup-stable-decay.

### Is the main network a plain transformer?

- Close to Llama, not identical. Pre-norm RMSNorm, gated MLP (SwiGLU), causal global attention, rotary embeddings (§3, code `block.py`, `mha.py`).
- Attention `window_size` is −1 at the main stage and 1023 at outer stages.
- `rotary_emb_dim` is half the head dimension (48 of 96 at L, 64 of 128 at XL). The code rotates only those coordinates and passes the rest through (`rotary.py` line 36). Llama rotates the full head `[inference from my knowledge of Llama, not checked here]`.
- Input is not a token embedding: the width-D0 encoder output plus a constant padding block.
- The authors call it "a standard language model" that "can employ any sequence mixing architecture" (§2.1.2). Rank limit: Bolmo Appendix E states that padding or linear upprojection caps input rank at the local dimension, and names Hwang et al.

### Headline results

All from H-Net v2. FineWeb-Edu validation bits per byte (BPB, lower is better), zero-shot accuracy average over seven tasks.

| Comparison | Baseline | H-Net | Location |
|---|---|---|---|
| L, 1-stage, BPB and average | 0.756, 53.3 | 0.755, 53.6 | Table 2 |
| L, 2-stage | 0.756, 53.3 | 0.743, 55.5 | Table 2 |
| XL, 1-stage | 0.730, 55.5 | 0.728, 56.2 | Table 2 |
| XL, 2-stage | 0.730, 55.5 | 0.715, 58.2 | Table 2 |
| XL crossover (space, 1-stage, 2-stage) | BPE Transformer | 200B, 100B, 30B bytes | §3.1, Fig. 3 |
| XL robustness score, perturbed HellaSwag | 22.2 (average 32.3) | 42.8 (average 40.9), 2-stage | Table 3 |
| Chinese, BPB, XWinograd-zh | 0.7404, 0.599 | 0.7032, 0.663, 2-stage | Table 4 |
| Code, BPB | 0.3376 | 0.3161, 2-stage; 0.3163, space | Table 4 |
| HG38 perplexity, Transformer main | 2.769 (T9) | 2.705 | Table 5 |
| HG38 perplexity, Mamba main | 2.757 (M10) | 2.697 | Table 5 |
| HG38 data efficiency | isotropic | about 3.6× | Fig. 6 |
| Distilled from Llama 3.2 3B held fixed, average, MMLU | 0.647, 0.561 | 0.617, 0.519 at 189B bytes | Table 8 |

### Where the gain comes from, according to the authors

- Data-dependent chunks against fixed pooling (§3.1). H-Net (pool) is 0.780 at L.
- End-to-end boundaries against heuristics (§3.1, Fig. 3).
- Mamba-2 in encoder and decoder, for compression, even on BPE inputs (§3.3, Fig. 8 to 10).
- Signal propagation: norm balance, residual projection, LR modulation (§2.3).
- Nesting two stages (§3.1).
- Not only sparsity: a FLOP-matched MoE LlamaByte is far worse (Fig. 12).
- Cartesia, October 2026: fixed boundaries from another H-Net lose to end-to-end boundaries, at BPB 0.8139 against 0.8001, 0.7504 against 0.7488, and 0.7057 against 0.7027 (Post II, Table 2).

`[inference]` Table 2 does not support the second item at one stage. H-Net (space) XL is 0.726 and 57.1. H-Net (1-stage) XL is 0.728 and 56.2. At L they tie on BPB at 0.755. On English the final-table gain comes from the second stage, not from learned boundaries alone. Chinese is where learned boundaries separate from spaces (Table 4).

### Limits the authors state

- Largest model is FLOP-matched to 1.3B. Stability at 3B, 7B and beyond is unknown (Discussion, Scale).
- No formal scaling laws. Constant-phase loss was used as a proxy (Scaling Laws).
- Standard BPB overestimates BPB for tokenized models, so the comparison favors H-Net in that term (BPB Calculation).
- Training may be up to 2× slower. Memory use is dynamic and can overflow. Batched stepping is hard (Efficiency).
- 3-stage not tried (Deeper Hierarchies).
- 1-stage boundaries are mostly whitespace, similar to SpaceByte (§3.1).
- Online prediction of BPE boundaries is "an impossible task", so the distilled model cannot match the teacher exactly (Appendix F).

## Artifacts

All `[metadata]`, read 2026-11-05. No weights downloaded.

### Code: `github.com/goombalab/hnet`

- Confirmed public. License MIT. 925 stars, 110 forks, 15 open issues. `pushed_at` 2025-11-20.
- Last commit on `main`: `3673fe1217ebeb0d1438c7c71d58d32bdd190ec2`, 2025-09-30, "Merge pull request #21 from bkangs/mha-window-fix". No releases or tags.
- Contents: `hnet/models` (`hnet.py`, `mixer_seq.py`, `config_hnet.py`), `hnet/modules` (`dc.py`, `isotropic.py`, `block.py`, `mha.py`, `rotary.py`, `mlp.py`), `hnet/utils`, `generate.py`, six configs.
- Depends on `mamba_ssm` and `flash_attn`. Kernels are CUDA-oriented (Triton).
- No training loop. `hnet/utils/train.py` holds the ratio loss and parameter groups only. Issues #3 and #13 ("Training code?") and PR #30 ("Add training config") are open.
- `huggingface/transformers` PR #50167, "Add H-Net", opened 2026-10-30, still open. Its text says it loads `hnet_1stage_L` and `hnet_2stage_XL` and matches greedy output.

### Trained checkpoints: `huggingface.co/cartesia-ai`

Ungated. No model card. No license field on any of them. The MIT license is on the code repo only. All last modified 2025-07-11. Each repo holds one `.pt` file. API download count reads 0, which says nothing about real use.

| Repo | File bytes | LFS sha256 prefix | Repo sha prefix |
|---|---|---|---|
| `hnet_1stage_L` | 2,717,693,627 | `b92e051c` | `cdfb6a08` |
| `hnet_2stage_L` | 3,497,374,019 | `5711de80` | `eb0db732` |
| `hnet_1stage_XL` | 5,083,413,223 | `87e16296` | `68f11d72` |
| `hnet_2stage_XL` | 6,414,086,360 | `d1338625` | `c56e23e0` |
| `hnet_2stage_XL_chinese` | 7,021,270,658 | `a92dd4b2` | `01db28db` |
| `hnet_2stage_XL_code` | 6,616,481,925 | `335510a6` | `3787f873` |

- Training data per README: 100B tokens of FineWeb-Edu; 46B tokens of FineWeb-Edu Chinese V2.1 and Pile GitHub for the last two.
- Layouts match paper Tables 1 and 4.
- `[inference]` File size over parameter count is 4.0 bytes per parameter for the four English models. They are probably fp32 weight-only files with no optimizer state. I did not open them.
- Not public: the Appendix F distilled H-Net. It is not among the 22 `cartesia-ai` repos or the 4 `goombalab` repos.
- Not public: the October 2026 H-Net. Cartesia writes "which we plan to release". The published model is what the post calls LH-Net.

### Other public H-Net-family weights

| Repo | What | Size | Note |
|---|---|---|---|
| `jfrick/hnet-720m` | 1-stage over a KDA hybrid trunk, 580,052,736 params, 23.8 GB of training bytes | 1.16 GB | Own code, card gives held-out BPB |
| `AdaptiveChunking/hnet-chunking-spec-82m` | 31 runs at 82.6M with log-spaced trajectories | 897 files | Apache-2.0, source repo `beetle-hnet` returns 404 |
| `AdaptiveChunking/hnet-chunking-pilots` | 31 runs at 22.5M, final step only | 158 files | Apache-2.0 |
| `narySt/Hnet-code` | H-Net XL code reruns and LR sweeps | 1000+ files | MIT, contents not inspected |
| `emarro/*`, `jzshared/*`, `andyjzhao/*` | Caduceus-family and DNA H-Nets, about 70M to 140M | various | Mostly DNA |

### What would have to be trained

Both sides of a graft exist as weights. What has no public checkpoint:

- Any map from H-Net chunk space into a token model's embedding space. Published budgets for comparable components:
  - H-Net Appendix F: 189B bytes, 90,000 steps.
  - Bao Stage 1: 30B bytes.
  - Bolmo Stage 1: 9.8B tokens, about 43B bytes.
  - ByteChunk: 1.02B bytes, about 26 hours on one A100.
- Any output path from a token body back to bytes, if byte output is wanted. Token output needs no new head.
- A retrain of the 2025 H-Net would need a third-party training loop. `heavyball-research/DistillBytes`, `koogle/lm-exploration` and `KidIkaros/hnet-kaggle` hold such code.
- The October 2026 H-Net cannot be retrained from public information: the architecture changes are not released. Its reference run is 3.67B parameters and about 1T tokens.

### Other byte-level weights

| Repo | Params | Boundaries | License, access |
|---|---|---|---|
| `Aleph-Alpha/llama-3_1-70b-tfree-hat-sft` | 69,302,847,488 | Fixed UAX#29 word splitter | other, ungated, 138.6 GB |
| `allenai/Bwen-8B`, `-Stage1` | 8,313,169,056 | Supervised to tokenizer | Apache-2.0, ungated |
| `allenai/Llama-3-Blama-8B`, `-Stage1` | 8,250,736,800 | Supervised to tokenizer | llama3, ungated |
| `allenai/Bolmo-7B`, `-Stage1` | 7,633,084,576 (Stage 1) | Supervised to tokenizer | Apache-2.0, ungated |
| `allenai/Bolmo-1B`, `-Stage1` | 1,468,911,776 (Stage 1) | Supervised to tokenizer | Apache-2.0, ungated |
| `facebook/blt-1b`, `blt-7b`, `blt` | 10.55B for BLT 7B (Bolmo Table 1) | Entropy from a separate model | other, access by manual approval |
| `EvaByte/EvaByte`, `-SFT` | 6.49B (Bolmo Table 1) | None, isotropic | not checked |

## Successors and critiques

### Largest byte-level model with weights

- Llama-3.1-70B-TFree-HAT-SFT, 69.3B parameters [Aleph Alpha 2603.15953, metadata]. Backbone is Llama 3.1 70B, 68,452,352,000 parameters. Encoder 476.6M. Decoder 373.9M (Table 2).
- Against Llama-Instruct, scored in §7.3.4 (the section names Llama-3.3-70B-Instruct): MMLU 0.773 against 0.818, MMLU Pro 0.513 against 0.573, GPQA 0.360 against 0.545, ARC Challenge 0.739 against 0.741, HellaSwag 0.809 against 0.665 (Tables 24, 25).
- Its chunking is a fixed rule, so it is not a dynamic model.
- Strongest byte-level model by score that I found: Bwen 8B, 69.8 against Qwen3 8B 70.3 on the 7B byteification suite, P ≈ 0.69 (Nature Table 1).
- Largest with learned end-to-end boundaries and public weights: `hnet_2stage_XL`, 1.60B.

### First-party follow-up, Cartesia, 2026-10-28

Blog posts, not papers. All `[reported]`, no weights.

- Part I: a matched 1-stage ladder gives 1.28× on validation BPB, 1.83× on Paloma, 2.06× on OLMES. Code is 2.04× median in distribution and 3.10× out of distribution.
- Part I: 2-stage H-Net, 3.67B against SmolLM3 3.08B, 4.44 and 4.36 GFLOPs per byte. It reaches SmolLM3's final six-task average at about 1T tokens against 11T. Main is T40, about 7.6 bytes per chunk. Outer stages take about 43% of FLOPs.
- Part I names a limit of the published model: LH-Net "aims to draw chunk boundaries only after it sees the start of the next chunk". The post says this hurts next-byte prediction and multi-stage use, and that the current model segments CJK and stems better.
- Part II: H-Net against BLT-like 1.40×, 1.32×, 1.84×. Against BPE 1.28×, 1.61×, 2.06×. Columns are compute to validation, validation to OLMES, compute to OLMES.
- Cartesia cautions that byte-level and BPE mixes cannot both be matched (Part I, Discussion: Data controls).

### Independent replications and negative results

No peer-reviewed replication found. All below are self-published.

- main-horse blog, 2025-09-09, FineWeb 10B tokens, 1e16 to 1e18 FLOPs, compute-optimal sweeps: "none of the H-Net (S>0) runs ever achieve more compute efficiency than" Llama 2. At 1e18: BPE 1.11295, byte H-Net 1.12724. At 1e17 H-Net wins, 1.29588 against 1.30214. The author says the setup has known flaws and leaves the overtrained regime open.
- KidIkaros/hnet-kaggle, 2026: 18.6M H-Net, 1.92e16 to 3.01e16 FLOPs, BPB 1.4900 to 1.4173, exponent 0.111. Its README argues that the 1.28× rests on a batch-size confound in the BPE baseline. Unverified third-party claim.
- Same repo, 0.84M model: boundaries follow byte phase and flip between UTF-8 and UTF-16LE.
- jfrick/hnet-720m card, 2026-10: 2.7 to 4.5% worse in held-out BPB than a GLM-4.7-token model at matched FLOPs per byte, 23.8 GB, no cooldown. 0.920, 0.524, 0.891 against 0.885, 0.510, 0.853. Paper ratio weight 0.03 with Muon collapsed the chunk rate.
- AdaptiveChunking cards, 2026-09, 22.5M: morpheme F1 at or below a rate-matched random baseline; aligned-minus-misaligned activation patching at the construction rate; chunk main network worth about 0.07 BPB at this scale.
- Edman and Fraser 2609.00463: hierarchical byte models are limited on character manipulation; all tested hierarchies lose to pure byte models (conclusion).
- H-Net repo issue #9: `hnet_1stage_L` splits long runs of a repeated byte into single-byte chunks. Issue #15: a user reported sub-chance HellaSwag from public weights and suspected their eval script; the issue is closed, cause not read.

Scale difference: the negative results above are all below the paper's 680M to 1.6B range, except main-horse at 1e18 FLOPs, which is still a compute-optimal regime. They do not refute the overtrained claims `[inference]`.

### Variants and related learned-chunking work

| Work | Claim | Read level |
|---|---|---|
| ByteFlow 2603.03583 | Coding-rate Top-K chunking. At 0.6B, 50B tokens, the H-Net-style cosine chunker inside ByteFlow scores 0.92 BPB against 0.89 for LLaMA, and coding rate 0.86 (Table 3). No code link in the PDF | ABSTRACT + tables |
| RL tokenization 2602.13940 | Score-function estimate beats straight-through at 100M scale | ABSTRACT + conclusion |
| ATDC 2605.30080 | Curriculum on compression ratio | ABSTRACT |
| H-NET++ 2508.05628 | Persian, 73.8% F1 on morph boundaries. The router has auxiliary loss toward morpheme boundaries per a search summary | ABSTRACT |
| Dynamic multi-byte prediction 2608.15454 | Uses latent tokens as units of parallel generation | ABSTRACT + conclusion |
| Nous 2604.27263 | Subword gain traced to throughput and boundary prior | ABSTRACT + conclusion |
| Haltiuk 2608.03599 | Position paper: next-byte and boundary distributions may be separable. Two experiments proposed, no results | FULLTEXT |
| DNACHUNKER 2601.03019, LDARNet 2606.04552 | Dynamic chunking for masked DNA models | Search summary only |

### Pre-H-Net byte-level work

From H-Net Appendix A, its own summary: MambaByte (isotropic), MegaByte and Hourglass (fixed pooling), SpaceByte (delimiters), DPT (entropy, delimiters, Gumbel), BLT (entropy). AU-Net 2506.14761: code in `facebookresearch/lingua`, no weights found. These entries are H-Net's description, not my reading.

## Closest prior work to the hybrid

The idea has been done in supervised form. The published term is **byteification** (Bolmo), **HATification** (Aleph Alpha), or **distillation to byte level** (H-Net Appendix F, Bao et al.). Search under these terms, not "graft".

| Work | Byte module | Boundary source | Body | Data | Result | Public |
|---|---|---|---|---|---|---|
| **Bolmo, Bwen, Blama** (Nature 658, 2026; arXiv 2512.15586) | mLSTM encoder 1 layer, decoder 4, subword-suffix embedding kept | BCE to tokenizer ends, one byte lookahead, >99% accuracy | Fixed in Stage 1, trained in Stage 2 | 49.1B tokens total | Bwen 69.8 vs Qwen3 70.3; Blama 59.8 vs 60.7; Bolmo 62.5 vs 62.3 | Yes, Stage 1 and final |
| **H-Net Appendix F** (2507.07955) | 4 Mamba-2 at 1536, MLP adapters of hidden 8192 to 3072 | BCE to token starts, accuracy above 99.5% | Llama 3.2 3B held fixed | 189B bytes | Average 0.617 vs 0.647 | No weights |
| **Bao et al.** (2602.01007) | H-Net, 4 Mamba2 + FFN at 1536 | BCE to token ends, one byte lookahead, in a later step | Fixed for Steps 1 and 3, trained in Step 2 | 30B + 95B bytes | Average drop 1.26 Stage 1, 2.91 Stage 2 (Llama 3.2 3B); 1.71, 2.19 (Qwen 3 4B) | Code MIT; checkpoints not found |
| **HAT** (2603.15953) | Transformer encoder, decoder | Fixed word splitter | Fixed for 2,000 steps, then low LR | 134B + 20B words (8B) | §7.3.4 | Yes, 8B and 70B |
| **ByteChunk** (2608.27658, EMNLP 2026 per its repo) | H-Net with 1 Mamba layer, byte embeddings averaged from subword embeddings | Ratio loss + cosine alignment to subword targets + POS supervision | Fixed except first and last layers | 1.02B bytes | POS +10.4 points, Qwen3-1.7B; BPB 3.13 | Code MIT |
| **BLT from Llama 3.1** (2412.09871 §6.2) | BLT local models | Entropy | Trained at 1/10 LR | 220B tokens | MMLU 63.7 vs 66.3; ARC-E 66.6 vs 83.4 | Not found |
| **ALM** (2503.20083) | Subword to byte transfer | n/a | Trained | not read | Bao quotes MMLU 55.9 vs 62.4 | `tokenkit` code |
| **CharacterBERT** (2010.10392) | Character CNN per token | Whitespace, word-level | Trained from scratch per search summary | not read | not read | HF |

### Closest prior hybrid

- For a token body held fixed, with a public artifact: **Bolmo Stage 1**. `allenai/Bolmo-7B-Stage1`, `Bwen-8B-Stage1`, `Llama-3-Blama-8B-Stage1` hold unchanged global weights with a trained byte encoder, decoder and boundary predictor.
- For an H-Net encoder in particular: **H-Net Appendix F**, and Bao et al., which publishes code.
- For dynamic boundaries not supervised to the tokenizer: **ByteChunk**.

### How far each is from the idea

The idea has three parts `[inference]`: (a) take a model that was trained end to end, (b) keep its learned encoding, (c) run it inside a high-scoring token transformer.

- Bolmo, Appendix F, Bao, HAT, BLT: none has (a) or (b). The encoder starts from random init and is fit to the target body. Boundaries are either copied from the tokenizer or fixed.
- ByteChunk: boundaries are freer, but the encoder is new, small, and trained with the body present. Results are probes on chunk vectors. It does not claim next-token ability is preserved, and its BPB of 3.13 suggests it is not, though it is on Hindi `[inference]`.
- Bolmo §5.2 is the nearest thing to a direct weight edit without training. It adds `(θ_post − θ_base)` to Bolmo's global layers. IFEval 31.1 goes to 67.4 against 66.9 for the source. The encoder stays. App. D: this needs "embedding resettability", which held for a substantial fraction of the models tested, with a weak trend toward larger models and close to fully for RL post-training.
- Cartesia Post II holds a fixed-boundary test, but on the same architecture, not a token body.
- WSP lists grafting a circuit between different models as a future possibility, with no result.

### Not found

Searches 5, 6, 13, 18 and 22 target these directly. Not found does not mean absent.

- Reuse of a pretrained H-Net encoder's weights in another model.
- A token body held fixed and fed unsupervised H-Net boundaries, with next-token ability measured.
- A stitch between a byte-model main network and a token model at matched positions. Chen et al. 2506.06609 use affine maps between residual streams of token models. Bolmo cites stitching work as the reason for its `M:n` loss.
- Any H-Net chunk-to-BPE boundary agreement number for an unsupervised model. Haltiuk defines the metric `1 − F1` and reports Bolmo only in words. ByteChunk Table 1 gives chunk-to-word figures for its adapted model.

### Measured failure modes for a token body with a byte front end

All `[reported]`.

- Skip embedding alignment: LAMBADA 70.7 falls to 31.2; HellaSwag 73.6 to 46.7 (Bao Table 3).
- Transformer encoder instead of Mamba2: MMLU 70.2 falls to 31.3 (Bao Table 5).
- Router separate from the encoder: LAMBADA 69.5 falls to 39.1 (Bao Table 10).
- Train all three objectives jointly: average 60.3 falls to 53.0 (Bao Table 9).
- Random byte embeddings under a body held fixed: BPB plateaus at 4.2, boundary ratio stays at 0.43 to 0.49 against target 0.056 (ByteChunk §6).
- No alignment loss: chunks span 8 to 17 words, 1:1 rate near zero (ByteChunk Table 4).
- Causal boundary predictors must choose between matching token boundaries and matching token content (Bolmo §6.1, Fig. 5). Start-of-token supervision creates a one-byte offset.
- Low-dimensional encoder with padding: input rank capped at local dimension, and embeddings have high-rank structure (Bolmo Appendix E).
- Stage 1 fit quality: layer-propagated loss at n = 4 "substantially" beats plain embedding L2 at n = 0, which is the Appendix F method (Bolmo §3.2.1).
- Stage 1 is helpful, not strictly necessary, with less need at 7B than at 1B (Bolmo §6.2, Fig. 6).
- Bolmo's boundary method is not trained end to end, by design. The authors say end-to-end non-causal boundaries could leak up to 16 bits about the next byte (§3.1.1). Their Bit 1 lists learning these as future work.

## Open facts

- **ICLR text against arXiv v2: not established.** OpenReview returned a human check to curl and WebFetch (`openreview.net/pdf/908dc1ab...`, `forum?id=ZbfLR9NbNF`). Three searches did not surface a diff. The Nature reference list gives pages 149273–149313, 41 pages against 39 on arXiv. The ICLR poster excerpt keeps the "outperforms" sentence.
- **Whether Appendix F or Bao weights exist privately: not established.** Bao states checkpoints are open-sourced. The DistillBytes README links none, and I found none on Hugging Face (author and keyword search).
- **Bao training order:** the paper says alignment, distillation, boundary. The README lists alignment, boundary, distillation. Unresolved.
- **Weights license for `cartesia-ai/hnet_*`: not established.** No field on the repos.
- **`.pt` contents:** dtype not read, to respect the no-weights rule. Key patterns come from code and PR #50167's conversion mapping, not from the files.
- **WSP on byte-level models or Mamba layers:** no example found. All WSP networks are MLPs or attention models. The only other public WSP records I saw are abstracts: 2611.04268 (conjectures, states LLMs "cannot instill new capabilities") and 2611.05341 (audit of networks of 433 to 4,801 parameters).
- **Whether WSP's results reproduce with another editor model:** not established. The blog uses one model. A Hugging Face rebuild of Exp. 8 is reported by the authors; I did not check it.
- **Whether closed-form fitting counts as allowed:** a coordinator decision. WSP's rules forbid "training or fitting the weights to data" in Exp. 6, so I6 and I7 may fall outside that protocol.
- **Citation sweep is partial.** Semantic Scholar reports 93 citations, but the list call returned 429 three times. OpenAlex lists 13. Later work above came from search, so a citing paper may be missed.
- **"Disentangling Capabilities and Boundaries in Tokenizer-Free Language Models"**, listed by OpenAlex for CIKM, 2026-11-03: full text not found. Likely related to 2608.03599 `[inference]`.
- **1.28× confound:** third-party claim. Not checked against Cartesia's batch settings.
- **H-Net and Bolmo figures:** read as captions only. Bolmo Appendix A read at its start only.
- **Scratchpad Patching 2605.09630, Kronecker Embeddings 2605.29459:** seen in results, not read. Kronecker keeps the tokenizer per its search summary.
- **EACL SRW OMP paper, TokShop online BPE paper:** search summaries only. The EACL PDF did not extract. arXiv 2506.18639, which a search result placed near this topic, is ByteSpan, not the TokShop paper.

## Queries

### Web search, in order

| # | Mode | Query |
|---|---|---|
| 1 | standard | Dynamic Chunking for End-to-End Hierarchical Sequence Modeling H-Net ICLR 2026 |
| 2 | standard | H-Net dynamic chunking independent replication critique negative result byte-level |
| 3 | standard | tokenizer-free byte-level language model 2026 arXiv learned tokenization |
| 4 | standard | Byte Latent Transformer Patches Scale Better than Tokens weights Hugging Face facebook blt checkpoint |
| 5 | standard | distill tokenized transformer to byte-level model pretrained backbone frozen learned byte encoder |
| 6 | standard | replace tokenizer with learned front end while keeping pretrained transformer body embedding replacement byte encoder |
| 7 | extended | Cartesia improved H-Net October 2026 byte-level language model new release |
| 8 | standard | Bolmo Byteifying the Next Generation of Language Models arXiv Ai2 weights |
| 9 | extended | adaptive chunking H-Net boundaries aligned with BPE tokens tokenization interpretability learned chunks 2026 |
| 10 | extended | Bolmo Nature paper byteified Qwen Llama checkpoints released Ai2 2026 |
| 11 | extended | largest open-weight byte-level language model 2026 benchmark compared to token-based model EvaByte TFree-HAT Bolmo |
| 12 | standard | tokenizer transfer pretrained language model new tokenizer embeddings cross-tokenizer distillation Zero-Shot Tokenizer Transfer Approximate Likelihood Matching |
| 13 | standard | model stitching language models transformer layer graft swap encoder between pretrained LLMs stitching layer |
| 14 | extended | H-Net byte-level interpretability activation patching chunk boundaries neurons what does the router learn |
| 15 | standard | online causal prediction of BPE token boundaries tokenization bias lookahead byte-level student subword teacher |
| 16 | extended | "byteification" OR "byteified" OR "byteify" language model retrofit latent tokenizer language model 2026 |
| 17 | standard | character CNN encoder in front of pretrained BERT word embeddings retrofit tokenizer free subword embedding replacement |
| 18 | extended | reuse H-Net encoder as learned tokenizer for pretrained transformer, dynamic chunking encoder grafted onto token model |
| 19 | standard | hierarchical byte language model capability transfer between byte-level models boundaries transfer 2608.03599 Disentangling Language Modeling and Boundaries |
| 20 | standard | Cross-tokenizer LLM Distillation through a Byte-Level Interface Singh AdaptFM 2026 |
| 21 | standard | From Bytes to Ideas Language Modeling with Autoregressive U-Nets AU-Net weights checkpoint github SpaceByte code |
| 22 | extended | frozen pretrained transformer backbone learned byte patch encoder adapter Bolmo Stage 1 follow-up stitching residual stream comparison subword byteified 2026 |
| 23 | extended | "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling" OpenReview ICLR 2026 published version distilling Llama 3.2 3B appendix differences arXiv |
| 24 | standard | Disentangling Capabilities and Boundaries in Tokenizer-Free Language Models CIKM 2026 |
| 25 | extended | LLM agent directly edits neural network weights by hand, no gradient training, weight-space surgery of a language model |
| 26 | standard | gradient-free transfer of capability between neural networks closed-form least squares layer transplant task arithmetic merge language model weights |
| 27 | standard | Retrofitting Large Language Models with Dynamic Tokenization Feher; FOCUS new token embeddings overlapping character n-grams no training initialization |

### API calls

- GitHub, via `gh api`: repo, commits, tree, releases, tags and issues of `goombalab/hnet`; repo and readme of `heavyball-research/DistillBytes`, `allenai/bolmo-core`, `KidIkaros/hnet-kaggle`, `snjev310/ByteChunk`; `suchirsalhan/beetle-hnet` (404); `huggingface/transformers` PR 50167.
- Hugging Face: `/api/models?search=` for cartesia-ai/hnet, hnet, h-net, hnet_2stage, hnet_1stage, hnet-, goomba hnet, hierarchical dynamic chunking, tfree-hat, TFree, evabyte, blt-1b, blt-7b, byte latent, distillbytes, byteflow, byteified, Bwen, Blama, distill byte.
- Hugging Face: `/api/models?author=` for cartesia-ai, goombalab, sukjun, sukjunhwang, sukjun-hwang, cartesia, allenai, Aleph-Alpha, heavyball-research.
- Hugging Face: `/api/models/<repo>` and `/tree/main` for the repos named above. Small text files only: README, config, final and progress JSON.
- Citations: Semantic Scholar, OpenAlex `cites:W4414942650`.
- arXiv API: title search for "Weight-Space Programming". GitHub: `RikiyaT/lm_understand-logs` metadata and tree; PR 50167 file diffs.

Downloads are in `/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/a9cc7caa-2b50-4aac-a13f-263acd1bbf87/scratchpad/lit_bytes/`. No weights.

## Sources with read level

FULLTEXT lists the parts read where I did not read everything.

| Source | Read level |
|---|---|
| Hwang, Wang, Gu, H-Net, https://arxiv.org/abs/2507.07955 (v2) | FULLTEXT, all 39 pages; figures by caption |
| H-Net code, https://github.com/goombalab/hnet at `3673fe1` | FULLTEXT: `hnet.py`, `mixer_seq.py`, `dc.py`, `train.py`, `tokenizers.py`, configs; `block.py`, `isotropic.py`, `mha.py`, `rotary.py` in part |
| ICLR 2026 poster, https://iclr.cc/virtual/2026/poster/10008794 | ABSTRACT, excerpts only |
| Cartesia, From Tokens to Bytes I, https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1 | FULLTEXT, text; interactive figures not read |
| Cartesia, From Tokens to Bytes II, https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2 | FULLTEXT, text; interactive figures not read |
| Takehi et al., Sparks of Weight-Space Programming, https://rikiyat.github.io/blog/weight-space-programming/ | FULLTEXT, blog post; logs not read beyond the file tree |
| Minixhofer et al., Bolmo, https://arxiv.org/abs/2512.15586 (v2) | FULLTEXT: §1–3, 5, 6, Future Directions in part, Appendix A start, Appendix D, Appendix E in part |
| Minixhofer et al., Nature 658, 915–922, https://www.nature.com/articles/s41586-026-11111-4 | FULLTEXT in part: abstract, Table 1, passages on results and architecture |
| Ai2 blog, https://allenai.org/blog/bolmo-nature | ABSTRACT, via fetch summary |
| Bao et al., https://arxiv.org/abs/2602.01007 (v2) | FULLTEXT, including appendices |
| Aleph Alpha, HAT, https://arxiv.org/abs/2603.15953 | FULLTEXT in part: §1, §2, §3 tables, §4.2, §7.3.4, Tables 24–25 |
| Kumar et al., ByteChunk, https://arxiv.org/abs/2608.27658 | FULLTEXT, §1–7 and Appendix A.3 |
| Haltiuk, https://arxiv.org/abs/2608.03599 | FULLTEXT |
| Pagnoni et al., BLT, https://arxiv.org/abs/2412.09871 | ABSTRACT + §6.2, Table 5 |
| Deng et al., ByteFlow, https://arxiv.org/abs/2603.03583 | ABSTRACT + Tables 1–5 |
| Edman, Fraser, https://arxiv.org/abs/2609.00463 | ABSTRACT + conclusion |
| Gigant et al., https://arxiv.org/abs/2604.27263 | ABSTRACT + conclusion |
| Dauncey, Wattenhofer, https://arxiv.org/abs/2602.13940 | ABSTRACT + conclusion |
| Owodunni et al., https://arxiv.org/abs/2608.15454 | ABSTRACT + conclusion |
| Zakershahrak, Ghodratnama, H-NET++, https://arxiv.org/abs/2508.05628 | ABSTRACT |
| Dang et al., ATDC, https://arxiv.org/abs/2605.30080 | ABSTRACT |
| Chen et al., model stitching, https://arxiv.org/abs/2506.06609 | ABSTRACT + Fig. 1 caption |
| Zhang et al., BTS, https://arxiv.org/abs/2502.00075 | ABSTRACT |
| Goriely et al., ByteSpan, https://arxiv.org/abs/2506.18639 | ABSTRACT |
| WSP follow-ups, https://arxiv.org/abs/2611.04268 and https://arxiv.org/abs/2611.05341 | ABSTRACT |
| Feher et al., https://arxiv.org/abs/2411.18553 | ABSTRACT, search summary |
| PLeaS https://arxiv.org/abs/2407.02447, NAN https://arxiv.org/abs/2505.16148, RegMean++ https://arxiv.org/abs/2508.03121 | ABSTRACT, search summary |
| Minixhofer et al., ALM, https://arxiv.org/abs/2503.20083 | ABSTRACT, search summary; numbers quoted from Bao Table 1 |
| Singh et al., https://arxiv.org/abs/2604.07466 | ABSTRACT, search summary |
| Tinn et al. CharacterBERT, https://arxiv.org/abs/2010.10392 | ABSTRACT, search summary |
| Videau et al., AU-Net, https://arxiv.org/abs/2506.14761 | ABSTRACT, search summary |
| DNACHUNKER https://arxiv.org/abs/2601.03019, LDARNet https://arxiv.org/abs/2606.04552 | ABSTRACT, search summary |
| main-horse, https://main-horse.github.io/hnet/scaling-laws-byte | FULLTEXT: setup, result, conclusion; FLOPs and tuning sections in part |
| KidIkaros, https://github.com/KidIkaros/hnet-kaggle | README, start of `docs/RESULTS_ENG.md` |
| jfrick, https://huggingface.co/jfrick/hnet-720m | Model card, FULLTEXT |
| AdaptiveChunking, https://huggingface.co/AdaptiveChunking/hnet-chunking-spec-82m and `hnet-chunking-pilots` | Model cards, FULLTEXT |
| Transformers PR, https://github.com/huggingface/transformers/pull/50167 | Metadata and description |
