# BRAINSTORM_design: programs for an LLM editor that merges networks

Date 2026-11-05. Idea stage, nothing run. Written by the design agent; another agent attacks the idea separately.

**Rule change received during the work** (coordinator, from the user): "We're not really banning anything. We just want
high leverage and what will truly work the best." Weight-space programming stays the orientation. Closed-form fits,
backward passes, gradient steps, stitching and matching are all tools the LLM editor may call. The LLM stays the
editor. Programs below rank by what should work best and by leverage. Each one states its tools, because the tools
decide how novel a result is. This replaces the brief's rule against backward passes and FRAME §3 item 3.

Tags: `[source]` a source reports it, `[metadata]` read today from a config, a safetensors header or the Hugging Face
API, `[inference]` my reading, `[guess]` my estimate. Thresholds are proposals, to be fixed on control data.

Tool tiers, used in every program:

| tier | what the editor does | what a win would be |
|---|---|---|
| T0 | reads and writes with no fit to data: copy, add, scale, zero, SVD of weights, boundary swap, parse rule | new: no LLM edit across two models exists (`LIT_surgery.md` §8.6) |
| T1 | closed-form fit to activations | new, with the HomoHabilis precedent on one model |
| T2 | gradient steps on a mask the editor chose | new only if the editor's mask beats a baseline mask |
| T3 | gradient steps on most of the model | a repeat of Bolmo Stage 2 with an LLM driver; no novelty claim |

---

## Answer in 5 lines

1. Run P1 first: `Bolmo-1B` Stage 1 to final holds a 31.2-point CUTE gain (28.8 to 60.0) at shared body indices, and at 7B Bolmo gains CUTE while losing math, so the editor can aim at one model above both parents.
2. Byte input does not give the character skill: H-Net XL scores 17.4 and 24.2 on CUTE against 27.5 for token OLMo 2 1B, and token Olmo 3 trained on Bolmo's data reaches 72.9 against Bolmo's 78.6, so H-Net is not a CUTE donor.
3. H-Net's boundaries have one shown gain over a fixed rule, Chinese (BPB 0.7032 against 0.7478 for space boundaries), plus a rate gain (4.7 to 6.9 bytes per main-network step against 4.4). P2 puts them into Bolmo, with rate-matched BPE merges as the control.
4. Give the editor every tool and restrict only access to held-out text. Scale by independent runs first: 3 of 7 published fresh searches reach 48 on MATH-500, so 5 runs reach it with chance about 0.94 `[inference, small n]`.
5. The first run costs about 2 GPU-h and 0 editor tokens. It decides whether Stage 2's skill works in a token shell, and whether H-Net's boundaries beat random boundaries of equal count inside a token body.

---

## New ideas

Ordered by leverage. None of these is in `IDEAS.md` in this form.

**D1. Beat both parents by selecting part of a delta.**
What: Bolmo 7B trails Olmo 3 on GSM8K 68.0 against 73.1, MATH 29.8 against 37.5, DROP 65.2 against 71.5 and HumanEval
pass@1 40.6 against 49.0, and leads on CUTE 78.6 against 56.9 (Bolmo Table 1). Bolmo Table 4 attributes much of the loss
to continued training, not to bytes. So Stage 2's weight change mixes a wanted part and an unwanted part.
Source: numbers `[source]`; using them as a merge target `[inference]`.
Editor use: split Δ = final − Stage 1 by layer, neuron or singular component. Keep what raises CUTE. Drop what lowers math.
Refuted by: no selection scores above both parents on both measures at any budget, or per-layer interpolation does as well.

**D2. Chunk-constrained tokenization.**
What: run H-Net's encoder and router, split the text at its boundaries, and run the recipient's own BPE inside each
chunk. Token IDs stay in the recipient's vocabulary. No new weights, any token model, and H-Net's unsupervised boundaries
stay as they are. Every H-Net boundary becomes a token boundary, so the parse is usually finer than canonical. It is not
strictly finer: a forced split can change which BPE merges apply beside it.
Source: `[inference]`. Support: Broken Tokens 2506.19004 Table 1 (via page summary): on random finer parses instruct models
keep 93.4 (Qwen-2.5-7B-Instruct), 87.7 (Llama-3.1-8B-Instruct), 73.1 (Olmo-2-7B-Instruct) percent of their score. Its §4.1
warns that base models cannot produce sensible text from character-level context (best 0.317 on spelling).
Editor use: the cheapest possible dynamic-boundary graft, with weight edits on top. Use instruct-tuned recipients.
Refuted by: on held-out text the H-Net parse is no better than random splits at the same added-split count.

**D3. Any parse is a valid code, so the parse is a tool and a baseline.**
What: p(text) is the sum over parses of p(parse). So −log p(one parse) is a valid upper bound on the code length with no
side information, whichever rule picked the parse, including a rule that reads future bytes. The token model pays for
what the parse reveals. Bolmo §3.1 makes the related point that BPE boundaries already depend on future bytes.
Source: `[inference]`, from the sum rule. H-Net App. A.3 covers marginalization.
Editor use: search parses for a lower code length. FRAME §5's upper bound tightens, and the best-parse value becomes
the baseline every input-side program must beat.
Refuted by: best-parse search gains under 0.001 bits per byte over canonical on held-out text.

**D4. Hidden or absent test.**
What: a low score may hide a skill rather than lack it. Broken Tokens Table 3 (via page summary, Llama-3.1-8B-Instruct):
arithmetic 36.5 to 70.2 from right-aligned digit grouping alone, Code Description 68.6 to 82.9 from character-level
parsing. The WSP post says an edit "could remove an obstacle that hid an ability" but could not add one.
Source: `[inference]`, joining those two.
Editor use: the harness runs parse-only and prompt-only arms first. "Added" may be claimed only above them.
Refuted by: parse-only and prompt-only arms never move a named gap beyond noise, so the test is not needed.

**D5. Interface-error map per neuron.**
What: `Olmo-3-1025-7B` and `Bolmo-7B-Stage1` share body weights (to be verified) and differ only in the input path. At the
same token ends, a_token(n, t) − a_byte(n, t) is a pure input effect on each of 352,256 neurons. No other pair gives this
read. Stage 2's change is the model's own response to that error.
Source: `[inference]`. Prediction: neurons with high interface error are the ones Stage 2 moved most.
Editor use: names the neurons to edit in P1. Swapping in H-Net boundaries gives a second map for P2.
Refuted by: rank correlation of interface error with ‖Δ(n)‖, net of activation scale, inside ±0.10.

**D6. The tokenizer as donor.**
What: the tokenizer file gives the exact bytes of every token, so spelling is a lookup and needs no neural donor. Write
f(bytes(t)) into embedding rows (I1) and read it through a store built as in S1.
Source: `[inference]`, extending I1 and S1.
Editor use: the no-donor control for any CUTE claim. If it matches the Bolmo donor, the donor did not cause the gain.
Refuted by: CUTE on fresh words no better than the same store with bytes assigned to the wrong tokens.

**D7. Rate switch in the recipient's own last layers.**
What: run layers 0..k at token rate. Expand each token's state into per-byte positions using the recipient's own
single-byte token embeddings. Run layers k+1..end at byte rate with the same weights, and emit single-byte tokens from the
same head. No donor. Edman and Fraser Table 2 (Pure CUTE, 12 layers): `Mid10 CW`, byte attention with word feed-forward,
64.0 against 0.0 for `Mid10`; `Bot6` 78.5 against `Top6` 16.6. Their conclusion says adapting a pretrained subword model
may need a novel approach.
Source: numbers `[source]`, design `[inference]`.
Editor use: a forward-program edit, repaired with any tool.
Refuted by: CUTE on fresh words does not rise at any k.

**D8. The editor writes the data generator, then picks the mask.**
What: Bolmo got its CUTE gain from about 75M tokens of template data, about 0.04% of the mix (Bolmo App. C). Token Olmo 3
on the same mix reached 72.9 (Table 4). An editor can write template text for a named skill, choose a small mask of
neurons, and run a short gradient fit only there.
Source: numbers `[source]`, method `[inference]`.
Editor use: the editor decides where; the gradient does the fit (T2).
Refuted by: the editor's mask is no better than a random mask of equal size at equal GPU budget.

**D9. Size an edit by rank, not by weight count.**
What: the repo records π0's L17 MLP change as low-rank and coherent (NEURONLINEAGE SPEC §0.2), and WSP Exp 8 is one
direction on 64 columns. A low-rank change can touch every weight and still have few degrees of freedom.
Source: `[inference]`.
Editor use: take the SVD of Δ per tensor and test components in order of singular value.
Refuted by: a rank-k truncation keeps no more of the CUTE gain than a sparse selection with equal degrees of freedom.

**D10. Recipe hold-out across models.**
What: the output of a run is a Python function of a model and its reads, not a weight diff. Develop it on the Bolmo-1B
pair. Apply it to the Bolmo-7B pair with no LLM turn. This holds out a model, not only text.
Source: `[inference]`, extending S7.
Editor use: a selection rule between runs that a dev split cannot give.
Refuted by: hold-out-model score unrelated to held-out-text score across runs (rank correlation under 0.2).

**D11. Edit algebra for a population.**
What: for edits A and B from separate runs, measure score(A + B) against score(A) + score(B). If edits add, combining is
mechanical and one composer run is enough. Bolmo §5.2 shows one additive case across an interface.
Source: `[inference]`.
Editor use: decides whether a second round of editors should share notes or only share edits.
Refuted by: pairs of winning edits interfere on the median pair.

**D12. Byte mixture baseline and a FLOP axis.**
What: two models that give byte probabilities can be mixed online with no edit. A two-model Bayes mixture costs at most
1 bit per sequence above the better model. So a whole-text BPB goal can be met by running both. Token models give byte
probabilities by marginalization (H-Net App. A.3). FRAME §5 has no such arm.
Source: `[inference]`.
Editor use: nothing is refused. A program that runs both models is allowed and is scored at both models' GFLOPs per byte.
A merge counts when it is below both parents at about one model's GFLOPs per byte.
Refuted by: the mixture is no better than the better parent, so this arm adds nothing.

**D13. Real-code check on the held-out score.**
What: require `encode` and `decode` beside `score`. On a small held-out sample, decode(encode(text)) must equal text and the
real bit count must match the claim within 1%. `score(text)` receives the whole text, so a program can read ahead. Bolmo
§3.1.1 warns of up to 16 bits about the next byte leaking through boundary scores.
Source: `[inference]`.
Editor use: an instrument, not a tool. Registered failing input: a program given a future-byte feature.
Refuted by: that failing input passes.

**D14. A token body fits H-Net XL's main-network position with no width map.**
What: `hnet_1stage_XL` main width is 2048 with 16 heads (`configs/hnet_1stage_XL.json`). `OLMo-2-0425-1B` has hidden 2048 and
16 heads `[metadata]`. Chunk rate is 4.7 bytes against 4.4 bytes per token. The largest H-Net gaps in Bolmo Table 2 run in
this direction.
Source: `[metadata]`, use `[inference]`. Makes I4 concrete.
Editor use: swap the body, then write the two junctions. D2 can replace the input junction.
Refuted by: BPB stays above H-Net's own at every budget.

**D15. Surprise-driven re-parse.**
What: score once. Where a token's NLL is high, re-tokenize that span finer and score again. Keep the lower code length.
The recipient's own surprise sets its dynamic encoding, with no chunker. BLT's entropy patches use a separate small model;
this one uses the body itself and is a valid code under D3.
Source: `[inference]`.
Editor use: a body-driven dynamic parse, at the cost of two passes.
Refuted by: BPB no better than a fixed finer parse.

---

## Named gaps

Five findings shape the table.

1. **H-Net is not the character donor.** CUTE: H-Net XL 17.4 and 24.2, OLMo 2 1B 27.5, BLT 1B 37.6, Bolmo 1B 60.0 (Bolmo Table 2).
2. **Most of the 7B CUTE gain is data, not bytes.** Olmo 3 56.9, Olmo 3 continued on Bolmo's data 72.9, Bolmo 78.6 (Bolmo Table 4).
   The byte-specific margin is 5.7 points on CUTE and 2.4 on EXECUTE (71.6 against 69.2). Any CUTE win must state which it beats.
3. **The byte path alone adds almost nothing.** 1B Stage 1 CUTE is 28.8 against 27.5, and 30.7 with oracle boundaries
   (Bolmo App. A Table 3). The 31.2-point gain appears in Stage 2. Boundary style matters: End causal 7.8, Start causal 19.6.
4. **On perturbed text H-Net has no room against a large token model.** H-Net 2-stage XL averages 40.9 against 32.3 for its
   FLOP-matched Transformer (H-Net Table 3). BPE Llama 3 8B averages 56.9, BLT 64.3, Llama 3.1 64.3 (BLT Table 3). By H-Net's own
   score: H-Net 42.8, Llama 3 59.0, Llama 3.1 70.6 `[inference, computed; protocols differ]`.
5. **H-Net's Transformer baselines are not public.** Gaps in H-Net Tables 3 to 5 must be remeasured on a public recipient.

Ranked by leverage, which weighs room and how clear a win would be. Room and clarity are `[inference]`.

| rank | skill | donor → recipient | gap, location | weights public | indices shared | how the skill can reach the recipient | room | clarity |
|---|---|---|---|---|---|---|---|---|
| 1 | CUTE, 1B | `Bolmo-1B` → `Bolmo-1B-Stage1` | 60.0 against 28.8 (Bolmo Table 2, App. A Table 3) | yes | body keys and shapes equal `[metadata]`; hashes unchecked | weights in byte shell by construction; token shell open, see First run | high | high |
| 2 | CUTE and math together, 7B | `Bolmo-7B` and `Olmo-3-1025-7B` | CUTE 78.6 / 56.9; GSM8K 68.0 / 73.1; MATH 29.8 / 37.5; DROP 65.2 / 71.5 (Table 1) | yes | body by card and shape; Stage 1 scores unpublished | weights | high | high |
| 3 | instruction following | `Olmo-3-7B-RL-Zero-IF` → O7 or Bolmo | IFEval 66.9 / 35.4; Bolmo 31.1 to 67.4 by delta, no training (Bolmo §5.2) | yes | yes, config equal `[metadata]` | weights, shown | high | medium: no byte content |
| 4 | boundaries as rate | H-Net router → Bolmo | bytes per main step 4.7, 6.9 (H-Net Tables 1, 4 in `LIT_bytes.md`) against 4.4 (43B / 9.8B, Bolmo §4) | yes; no license field on H-Net | no | needs a new input path | medium | high at equal task score |
| 5 | text in π0 | PaliGemma-1 → π0 | RFP cloze 0.634 / 0.250; MMLU cloze 33.80 / 24.28; wikitext ppl 412.71 / 1.75e13 (NEURONLINEAGE SPEC §0.2) | yes | yes | weights, with action limit | depends on S2, not run | high |
| 6 | Chinese | `hnet_2stage_XL_chinese` → public token model | BPB 0.7032, XWinograd-zh 0.663 against Transformer 0.7404, 0.599 and H-Net (space) 0.7478, 0.629 (H-Net Table 4) | H-Net yes; that baseline no | no | knowledge by weights; boundaries need an input path | unknown: recipient unmeasured | high: the one gap where learned boundaries beat a fixed rule |
| 7 | medical knowledge | MedGemma 4B → `gemma-3-4b-pt` | MedQA 64.4 / 50.7; MedMCQA 55.7 / 45.4; MMLU College Biology reversed 70.8 / 77.8 (report Table 3, page summary) | MedGemma behind an access request: HTTP 403 in `matrix_repo_facts.json` | likely, unchecked: report says pretraining continued from Gemma 3 | weights | high if access is granted | high; multiple choice, so dev reads are cheap |
| 8 | body knowledge into H-Net | `OLMo-2-0425-1B` → `hnet_1stage_XL` | DROP 52.7 / 33.4; Basic Skills 72.9 / 55.9; LAMBADA 60.1 / 48.1; SQuAD 87.4 / 76.7 (Bolmo Table 2) | yes | no; width equal (D14) | H-Net's own input path; junctions needed | medium | high |
| 9 | parse-dependent tasks | no donor | arithmetic 36.5 to 70.2; Code Description 68.6 to 82.9; counting 66.5 to 73.5 (Broken Tokens Table 3, page summary) | n/a | n/a | parse edit | shown | low as a merge: the skill was hidden, not absent |
| 10 | code | H-Net → token | BPB 0.3161 against 0.3163 (space) and 0.3376 (H-Net Table 4); Bolmo 40.7 / 39.5 (Table 1) | H-Net yes | no | boundaries add nothing here | low | low |
| 11 | perturbed text | H-Net → large token model | none: see finding 4 | yes | no | n/a | none at 7B | n/a |
| 12 | DNA | DNA H-Nets, 70M to 140M → token model | perplexity 2.705 / 2.769 against isotropic models (H-Net Table 5); token LLM value unpublished | yes | no | a routed expert | unknown | low: a router wins by itself (D12) |

New same-index material not in I5 `[metadata]`: `Olmo-3-7B-RL-Zero-Math`, `-Code`, `-IF`, `-General`, `-Mix`, all with base model
`Olmo-3-1025-7B`; `Olmo-3-7B-Instruct`, `-Think`, each with `-SFT` and `-DPO`; at 1B `OLMo-2-0425-1B-SFT`, `-DPO`, `-Instruct`, `-RLVR1`.

---

## Top 5 programs

Chances and costs are `[guess]`. Chance means a clear win on the held-out score against the program's own baselines. P1 counts
13 runs at 1B and 4 at 7B; P2 counts 8 runs; P3, P4 and P5 count 4 each.

| rank | program | chance | GPU-h to first held-out result | editor tokens, input / output | tools expected |
|---|---|---|---|---|---|
| 1 | P1 above both parents, same index (I8) | 0.55 | 80 | 88M to 357M / 2.4M to 3.9M | T0, T1, T2 |
| 2 | P2 H-Net router inside Bolmo | 0.30 | 120 | 41M to 168M / 1.1M to 1.9M | T0, T2 |
| 3 | P3 H-Net parse into any token decoder | 0.25 | 8 | 21M to 84M / 0.6M to 0.9M | T0, T1 |
| 4 | P4 three skills in one model | 0.60 | 50 | 21M to 84M / 0.6M to 0.9M | T0, T2 |
| 5 | P5 text and action in π0 | 0.45 after S2 | 20 | 21M to 84M / 0.6M to 0.9M | T0, T2 |

P1 ranks first because it has a known floor, a known ceiling and the lowest cost per unit of evidence, and it builds the
harness, the neuron map and the editor record that P2 needs. P2 is the program that tests the user's idea directly and runs
second. Reserve: D14, a token body inside H-Net. It has the widest published gaps but needs two junctions and a re-fit, so it
waits for P2's and P3's boundary reads.

### P1. One byte model above both parents, at shared indices

- **Donor:** `allenai/Bolmo-7B` (`11586e08`). **Recipient:** `allenai/Bolmo-7B-Stage1` (`36da4529`), whose body is O7. Rehearsal: `Bolmo-1B` (`452690a8`) and `Bolmo-1B-Stage1` (`c5ac3c1b`).
- **Goal given to the editor:** one model that reads bytes, with CUTE near the donor's and math near O7's.
- **May change:** anything. Size is reported, not capped: 1% of the body is 10.7M weights at 1B and 64.8M at 7B, about 1,750 of 131,072 and 5,270 of 352,256 neurons `[computed]`.
- **Tools:** neuron copies and per-layer interpolation of Δ (T0), SVD of Δ (T0, D9), closed-form stores (T1), masked gradient on written templates (T2, D8).
- **Held-out score:** CUTE templates on fresh words. CUTE's test words are the 1,000 most frequent words and are public, so they serve only to reproduce a number. Also GSM8K, MATH and DROP. All references rescored on the same items.
- **Win, proposal:** CUTE at least 56.9 + half the gap (67.8), and GSM8K at least 70.6 and MATH at least 33.7 (above the midpoint toward O7). Interval lower bounds decide.
- **Baselines:** global α·Δ; per-layer α by coordinate search with no LLM; top 1% of |Δ|; random 1% of Δ; full Δ as ceiling; D6 and D8 with a non-LLM mask.
- **Refuted by:** no program above both parents on both measures, or per-layer α equals the editor. A result where the skill needs all of Δ is a finding: it is not localized.

### P2. H-Net's own boundaries inside Bolmo (keeps the user's core idea)

- **Donor:** encoder and router of `cartesia-ai/hnet_1stage_XL` and `hnet_2stage_XL_chinese`, held fixed and unsupervised. **Recipient:** `Bolmo-1B`, then `Bolmo-7B` and `Bwen-8B` (69.8 against Qwen3 8B 70.3, Nature Table 1 as quoted in `LIT_bytes.md`).
- **Why this recipient:** it already has a byte encoder, a byte decoder and a body at parity with its token source. Its router has the same q and k form as H-Net's `[metadata]`. Its `subword_embedding` gives a defined token vector at every byte (Bolmo §3.1, longest common suffix), so a boundary at any byte produces a valid input with no new weights `[inference]`. O7's saved neuron sets index the 7B body.
- **Goal given to the editor:** keep task scores at H-Net's boundaries, at more bytes per main step than 4.4. On Chinese, lower BPB.
- **May change:** forward program, local encoder, local decoder, body. H-Net's boundaries stay untouched, or the program leaves the "keeps H-Net" class.
- **Tools:** boundary injection (T0), D5 map then neuron edits (T0, T1), gradient re-fit of the local models under fixed boundaries with Bolmo's n-layer loss (T2). Expect T2: Bao reports LAMBADA 70.7 to 31.2 without alignment. Cost reference: ByteChunk 1.02B bytes in about 26 h on one A100.
- **Held-out score:** BPB on held-out English and Chinese with D13's check; LAMBADA, CUTE, XWinograd-zh; bytes per main step; GFLOPs per byte.
- **Control:** the same pipeline and budget with per-example BPE merges at the same rate, Bolmo §5.1's best merge. Also random boundaries at the same rate, and unedited Bolmo.
- **Refuted by:** at equal rate and equal budget, H-Net's boundaries do no better than BPE merges. That would also say learned boundaries add nothing to a token body at this scale.

### P3. H-Net parse into any token decoder (keeps H-Net's boundaries)

- **Donor:** H-Net encoder and router only. **Recipient:** `Qwen/Qwen3-4B-Instruct-2507` and `OLMo-2-0425-1B-Instruct`, with `OLMo-2-0425-1B` as the base-model contrast. Any high-scoring token decoder qualifies, including one with no byte counterpart.
- **Goal given to the editor:** beat the canonical parse on parse-dependent items without losing others.
- **May change:** parse program (D2, D3, D15), embedding rows, first layers.
- **Tools:** parse rules (T0), embedding writes (T0, T1). Short T2 only if T0 shows structure.
- **Held-out score:** BPB, XWinograd-zh, and Broken Tokens' counting, acronym, code and arithmetic tasks.
- **Baselines:** canonical parse; random splits at equal added-split count; best fixed parse per task (D4); best-parse search (D3).
- **Refuted by:** H-Net's parse is no better than random splits. Beating the canonical parse on general text is unlikely, because the body was trained on it `[inference]`, so the win to look for is on parse-dependent items.

### P4. Three skills in one model, against a trained public comparator

- **Donors:** `Olmo-3-7B-RL-Zero-Math` (`dee26a40`), `-Code` (`a961af69`), `-IF` (`3cae007c`). **Recipient:** `Olmo-3-1025-7B`. **Comparator:** `Olmo-3-7B-RL-Zero-Mix` (`73b2b1a5`), the same family trained on the mix.
- **Goal given to the editor:** one model with all three skills. Then port to Bolmo by delta (Bolmo §5.2).
- **May change:** anything in the body.
- **Tools:** delta arithmetic and selection (T0), masked gradient to resolve conflicts (T2).
- **Held-out score:** IFEval, GSM8K, MATH, HumanEval, in the same format for all arms.
- **Baselines:** sum of the three deltas; mean of the deltas; per-layer weights with no LLM; Mix.
- **Refuted by:** no program above the delta sum on all three skills. This replaces I5's Gemma pair as the first sibling merge: no weights behind an access request, and a real trained comparator.

### P5. Text and action in one π0

- **Donor:** `google/paligemma-3b-pt-224`. **Recipient:** `lerobot/pi0_base`. Same indices.
- **Goal given to the editor:** restore text with actions unchanged.
- **May change:** anything. The N17 tensors have no path to an action under public code, so they are a space where text can change at exactly zero action change, if S1 confirms it.
- **Tools:** tensor copies (T0), masked gradient on text loss inside N17 (T2).
- **Held-out score:** RFP-B, MMLU cloze on D, held-out wikitext NLL, action difference on saved frames.
- **Baselines:** NEURONLINEAGE S2 restore arms; Gaussian write of equal size.
- **Refuted by:** at equal action change, the editor does not exceed the S2 restore. Waits for S2: if `L17-ONLY(READING+RECALL)`, a tensor copy already wins and an editor is not needed.

---

## Editor design

**The harness gives:**
- A persistent Python kernel on a GPU with both models loaded, fp32 arithmetic, and full autograd.
- Helper calls, none required: `capture` (named neurons or layers), `suffix_forward` (resume from a cached layer), `fit` (gradient on a mask), `snapshot`, `revert`, `dose`.
- Three text splits: an open dev split with content; a check split returning totals only, with a counted call; a held-out split out of reach.
- Both tokenizers, both model sources, the saved O7 neuron sets and neuron reports as files, and a notes file that survives context handoffs (Astra started a new conversation about every 40 turns).
- A meter printed each turn: GPU-seconds, tool tiers used, editor tokens.
- One paragraph of goal. No recipe. Hints are an arm, since issue 5 asks how much the human hypothesis drove Exp 8.

**The harness restricts only what would break the measurement.** No tool is refused.
- No path from the kernel to held-out text. Held-out scoring runs in a separate process, once per final program.
- No write access to the log or the scorer.
- No network except the LLM endpoint.
- Held-out CUTE uses fresh words, so hard-coded answers fail without a rule against them.

**Arms for every program.** With all tools open, a non-LLM recipe is the fair test of what the LLM adds.

| arm | answers |
|---|---|
| unedited recipient and donor | reference values |
| non-LLM recipe, same tools, same GPU budget | does the LLM add anything; this restores the comparator FRAME §5 dropped |
| same editor, no donor | did the donor cause the gain |
| parse-only and prompt-only (D4) | was the skill hidden |
| norm-matched random edit | is the edit better than noise of its size |
| byte mixture (D12) | does a merge beat running both |
| after a win: rerun with T2 and T3 unavailable | labels how novel the result is; not a rule |

**Scaling.** Spend in this order.
1. **Independent runs first.** On Qwen3.5-0.8B, fresh searches gave 12.3, 14.1, 48.1, 12.9, 56.2, 33.3, 54.4 (`LIT_surgery.md` §8.2), and Opus scored higher at 10 passes than at 25. Variance between runs is larger than the effect of budget. With 3 of 7 reaching 48, k runs reach it with chance 1 − (4/7)^k: 0.81 at 3, 0.94 at 5, 0.99 at 8 `[inference, 7 runs, mixed editors]`. Issue 8 asks for at least 5 sessions.
2. **Then a population.** The top 2 by check score pass notes and manifests to 4 fresh runs. One composer run reads all manifests and combines edits (D11). Round 1 stays independent, so it still gives the between-run spread.
3. **Longer single runs last,** and only if the budget curve still rises. Selection between runs uses the check split and the D10 hold-out model, never held-out text.

Budget in GPU-seconds, not passes. A pass ranged from seconds to half an hour in the published runs.

**What makes a forward pass cheap.** The main saving is that scoring needs no long generation. p50c averaged about 11 minutes per request, with generation to 32k tokens. Repo throughput: 13,355 tokens/s on Q4B, g6e.4xlarge, no sampling (`studies/neuronoff/handoff/2026-10-25_run.md`); 3,263 tokens/s on O2 with full neuron hooks on a g6e.xlarge (`studies/instruments/README.md`). Scaled by body parameters, about 40,000 tokens/s at 1B and 7,000 at 7B on the g6e.4xlarge `[guess]`.

| read | size | cost `[guess]` |
|---|---|---|
| per-item score vector on 300 CUTE dev items | 300 bits | 3 to 10 s at 1B, 15 to 60 s at 7B |
| NLL per token on 20,000 tokens | 80 kB | 1 to 3 s |
| hidden state at one layer, 20,000 tokens, 7B | 327 MB, stays in the kernel | once, then reused |
| `suffix_forward` from layer 24 of 32 | none | a quarter of a full pass; S12 says late edits work best |
| 128 neurons on 20,000 tokens | 10 MB | one hooked pass |
| `down_proj` columns, Δ per neuron, SVD of Δ | none | no forward pass |
| boundaries from H-Net's encoder and router | 1 bit per byte | under one H-Net pass. The encoder is few parameters but runs per byte, so its FLOP share exceeds its parameter share. Cartesia reports outer stages at about 43% of FLOPs on its newer model |

Arrays stay in the kernel. Only printed summaries enter the editor's context.

**Estimates** (from `LIT_surgery.md` §8.7): p50c used 34,416 input and 943 output tokens per turn. HomoHabilis v2 used 139,978 and 1,548. One editor run of 150 turns is therefore 5M to 21M input (about 95% cached in p50c) and 141k to 232k output. HomoHabilis v2 cost $13.78 API-equivalent for 180 turns; that rate gives about $92 for 8 runs, on that run's model. **The editor model is a parameter here,** verified before any code.

| stage | runs | input tokens | output tokens | GPU-h at 1B | GPU-h at 7B |
|---|---|---|---|---|---|
| round 1, independent | 8 | 41M to 168M | 1.1M to 1.9M | 15 | 90 |
| round 2, shared notes | 4 | 21M to 84M | 0.6M to 0.9M | 8 | 45 |
| composer | 1 | 5M to 21M | 0.1M to 0.2M | 2 | 10 |

GPU rows assume 300 scored passes per run and about 1 GPU-h of masked fits per run at 1B `[guess]`. A P2 re-fit adds more: about 26 GPU-h per 1B bytes by ByteChunk's rate. Several editors can share one GPU, since p50c's editor time was 1.83 h against 12.2 h forward and our passes are far shorter `[inference]`.

**Logging, so a long run can be refuted.** Every write goes to a manifest with sha256, tensor, indices, tool tier and the turn's stated reason. The final program replays from base weights in a fresh process and must reproduce its dev score exactly. Zeroing the edit must return the recipient's logits, with a dose curve between. Every held-out result saves one right and one wrong sample with prompt, prediction and probability.

**How an editor can fail while looking right.**

| failure | what catches it |
|---|---|
| fits the dev split | check split, then held-out fresh words |
| exploits a format, as with the reported forced "The" | held-out tasks in several formats; saved samples opened |
| reads ahead in `score` | D13 |
| runs the donor beside the recipient and calls it a merge | D12's GFLOP axis |
| reveals a hidden skill and calls it added | D4 |
| gains on one number, loses elsewhere | absolute scores per task, never one average |
| a stale recording after later edits, as in Exp 9 v4 | replay from base |
| a harness bug | known numbers first, identity pair, registered failing inputs |

---

## Ladder

Each step reproduces its known number before an editor spends tokens. The study stops at the first step that fails, and that step is the result. Costs assume 4 runs per step and are `[guess]`.

| step | pair | skill | must reproduce first | editor goal | GPU-h |
|---|---|---|---|---|---|
| 0 | identity: empty program; program that loads the donor whole | none | `OLMo-2-0425-1B` CUTE 27.5, `Bolmo-1B` 60.0; O7 NLL 2.675372037760417 on the harvest's revision (`studies/neuronoff/AUDIT.md` line 29) | none; no LLM | 2 |
| 1 | same parent, same interface: O7 and `RL-Zero-IF` | IFEval | 35.4 and 66.9 (Bolmo §5.2) | reach the donor with far fewer changed weights | 12 |
| 2 | same index across an interface: `Bolmo-1B-Stage1` and `Bolmo-1B` | CUTE | 28.8 and 60.0 | same | 8 |
| 3 | three siblings: RL-Zero Math, Code, IF | three skills | 66.9, plus Math, Code and Mix values saved at this step (no published table read) | beat the delta sum | 25 |
| 4 | same shape, independent training: `OLMo-2-1124-7B` and O7, both 4096 and 11,008, 32 layers, 32 heads `[metadata]`; 100,352 and 100,278 token rows | a gap measured at this step | NLL 2.23333742574056 (O2, `studies/instruments/results/e6/b/1/harvest/controls.json`) and 2.675372037760417 (O7); corpus of each not checked, so each is compared only to itself | move a named skill between independent models | 25 |
| 5 | same tokenizer, different width: `OLMo-2-1124-7B` and `OLMo-2-0425-1B` | suite gap measured here | 1B suite 58.3 (Bolmo Table 2) | raise the smaller model | 15 |
| 6 | different family and tokenizer: `Qwen3-4B-Base` and `OLMo-2-0425-1B` | Chinese | Q4B NLL 3.0893311075846355 (AUDIT line 29) | Chinese BPB gain | 20 |
| 7 | byte with supervised boundaries, into token: `Bolmo-1B` and `OLMo-2-0425-1B` | CUTE in token shell | 27.5, 60.0; token ceiling at 7B 72.9 (Table 4) | CUTE in a token model | 15 |
| 8 | byte with unsupervised boundaries, into a body: `hnet_1stage_XL` and `Bolmo-1B` | P2 | H-Net XL BPB 0.728 (H-Net Table 2) and suite 52.5 (Bolmo Table 2) | hold task scores at H-Net's boundaries | 40 |
| 9 | same, on the donor's best ground: `hnet_2stage_XL_chinese` | Chinese | BPB 0.7032, XWinograd-zh 0.663 (H-Net Table 4) | lower Chinese BPB in a token body | 40 |

Steps 1, 2 and 3 replace FRAME §5's planted skill. They hold real skills with known floors and ceilings, and need no planted training. I7 is refuted if a byte step succeeds where a same-index step fails.

---

## First run

**`bytegraft_where`: one job on a g6e.2xlarge, about 2 GPU-h, cap 3, 0 editor tokens.** Offline run first: tokenizers, items and parse code run green locally with no weights. Fresh S3 prefix. It runs before any editor because its outcomes set the editor's goal.

**Read A: where does Stage 2's character skill live?** 200 items per task at 7B, about ±1.9 points; full set at 1B.

| cell | body | interface | CUTE |
|---|---|---|---|
| A1 | OLMo 2 1B | token | 27.5 published |
| A2 | OLMo 2 1B | byte, `Bolmo-1B-Stage1` | 28.8 published |
| A3 | Bolmo 1B final | byte, `Bolmo-1B` | 60.0 published |
| A4 | Bolmo 1B final | token: OLMo 2 1B embedding and head | **new** |
| A5 | OLMo 2 1B + random delta matched per tensor to Δ | token | **new**, failing input |
| B1 | O7 | token | 56.9 published |
| B2 | O7 | byte, `Bolmo-7B-Stage1` | **new** |
| B3 | Bolmo 7B final | byte, `Bolmo-7B` | 78.6 published |
| B4 | Bolmo 7B final | token: O7 embedding and head | **new** |

Every cell also reads LAMBADA, for collateral change. Identity pair: A1 loaded twice gives equal logits. Positive control: A3. D = CUTE(A4) − CUTE(A1).

**Read B: do H-Net's boundaries hold anything a token body can use?** On 1 MB English and 1 MB Chinese held-out text: boundary F1 against BPE token ends for four H-Net boundary sets, namely `hnet_1stage_XL`, both stages of `hnet_2stage_XL`, and the inner stage of `hnet_2stage_XL_chinese` (no published value; `1 − F1` is Haltiuk's metric), and token BPB under three parses (canonical, H-Net-constrained, random splits at equal added-split count) on `OLMo-2-0425-1B` and one instruct recipient. Room check: random must sit at least 0.02 BPB above canonical. Otherwise the read is cancelled, since parse did not matter.

| outcome | done differently |
|---|---|
| A1, A3, B1 or B3 outside ±2 points of published (±3 at 7B) | the evaluation stack differs from OLMES; fix once, rerun, stop if it still misses |
| D ≥ 15 | the skill sits in the body. P1 runs in both shells; token recipients become a real target by delta selection; step 7 moves up |
| D ≤ 5 | the skill needs the byte path. My prediction, not yet tested. P1 stays in the byte shell; token recipients go through D6, D7 and D8 instead of delta copies |
| 5 < D < 15 | P1 byte shell first, one run in token shell |
| A5 falls as far as A4 on LAMBADA | the shell cannot take a Δ of this size; A4's reading is cancelled |
| B2 ≥ B1 + 10 | at 7B the byte path holds the skill, unlike 1B; P1's target moves to the 1B pair |
| H-Net parse within 0.01 BPB of canonical and at least 0.01 below random | boundaries enter a token body at almost no loss; run P3, then P2 without a re-fit first |
| H-Net parse below random, more than 0.01 above canonical | boundaries hold structure at a cost; run P2 with T2 re-fit |
| H-Net parse not below random | no input-side value on that language. P3 ends. P2 keeps only its rate and Chinese goals, and may drop to reserve |
| boundary F1 ≥ 0.9 | H-Net copies BPE on that language; P2 on it reduces to Bolmo, so keep only the other language |

**Next run under the usual outcome:** step 2 with 4 editor runs, about 8 GPU-h, 20M to 84M input and 0.6M to 0.9M output tokens.

---

## Open facts

**Corrections to the study files, for the coordinator.** I do not edit them.
- FRAME §3 item 3 and §5's "Dropped" paragraph no longer hold under the user's correction. The comparator returns as the non-LLM arm. §5 should add D12's mixture arm.
- I8's first check cannot pass as worded. `Bolmo-7B-Stage1` tensors are F32 and `Olmo-3-1025-7B` tensors are BF16 `[metadata]`, so hashes differ. Compare after a cast, in both directions. The 1B pair is F32 on both sides, so plain hashes work there.
- I8 also says `main` adds YaRN rope scaling: confirmed. O7's config has it, and `Bolmo-7B-Stage1`'s has `rope_scaling` `null` `[metadata]`. Cell B4 must state which one it uses.
- The NEURONLINEAGE SPEC is not at the brief's path or I6's. I read it at `/Users/abaybektursun/projects/interp_research-clean-neurons/studies/neuronlineage/SPEC.md`.

**Not established.**
- Whether Stage 1 body tensors equal their sources. Shapes and keys match at 1B `[metadata]`; values need a cloud job.
- Whether `Bolmo-1B-Stage1` scores 28.8. Table 3's row may come from a sweep run, not the release. Cell A2 tests this.
- CUTE on 7B Stage 1, and any Stage 1 general score at 7B.
- Whether the Dolma2 tokenizer holds all 256 single-byte tokens, which D2 and D7 need on non-ASCII text. A local tokenizer read settles it.
- Token table size: Bolmo's `subword_embedding` has 100,278 rows at 1B, while `OLMo-2-0425-1B` has 100,352. Cell A4 keeps OLMo's own table, so it is unaffected.
- `Olmo-3-7B-RL-Zero-Mix` config says `model_type` `olmo2-retrofit`, unlike its siblings' `olmo3`. Shapes match; load path unchecked.
- That `Olmo-3-7B-RL-Zero-IF` is the checkpoint Bolmo §5.2 used. Inferred from its text and Fig. 4.
- Published scores for the RL-Zero family: the cards I searched hold no benchmark table.
- Olmo 3 CT (72.9) was not in the Hugging Face listing, so it serves only as a published mark.
- Whether fresh-word CUTE is harder than the published set. References are rescored on it, so comparisons hold, but scores will not equal published ones.
- Body-swap details for D14: H-Net rotates half of each head's coordinates, while OLMo's rotary rule was not checked. The body keeps its own rule.
- OLMo 2 1B and O7 BPB on any public text: no published value read.
- Weights license for `cartesia-ai/hnet_*`: no field on the repos (`LIT_bytes.md`). MedGemma needs granted access. The RMU pairs in the cache are left out on purpose: restoring what they unlearned would restore hazardous knowledge.

**Read levels for sources first used here.** Bolmo 2512.15586 §3.1, §4, §5.1, §5.2, Tables 1 to 4, App. A, C, D: read directly. H-Net Tables 3, 4: read directly from extracted text; column order in Table 3 rebuilt by me. BLT Tables 1, 3: read directly. Edman and Fraser Tables 2, 3 and §4: read directly. Broken Tokens 2506.19004 and the MedGemma report Table 3: read through a page summary tool, not line by line, so check before quoting. CUTE 2409.15452: page summary. Prior repo work: no code in `infra/` or `studies/` touches Bolmo or H-Net weights (search of `.py` files today). O7, O2, Q4B and G4 reference NLLs exist as cited.
