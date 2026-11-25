# LIT_surgery: grafting a byte-level model and a token decoder, literature facts

Written 2026-11-05. Literature facts only. No experiment design. 2026-11-08: §9 (papers read in research passes, with what we
adopt) and "Terms the field uses" added from research pass 1 (`research_pass_2026-11-08.md`); lines that pass supersedes or
contradicts are retagged in place with the date and the new citation, and the old text is kept. 2026-11-09: research pass 2
(`research_pass_2026-11-09.md`) adds 13 rows on top of §9 and its terms to "Terms the field uses"; Fable's decisions are in
`adoptions_2026-11-09.md`; item 3 of "Answer in 5 lines", §8.5 and §9's wsp README row are tagged in place. 2026-11-09: research pass 3
(`research_pass_2026-11-09b.md`) adds 29 rows on top of §9; the coordinator's decisions are in `adoptions_2026-11-09.md`.

Scope changed during the work (coordinator messages, same day). All older methods are dropped in favour of LLM-based
weight-space programming. Sections 1, 2, 3, 5 and 6 are BACKGROUND: they hold what was read before the change and got
no further work. Section 8 got the remaining effort. Section 7 is kept because it covers the user's correlate-then-merge
idea. Numbers marked "computed here" were computed by this agent from released log files.

Read levels: FULLTEXT means the paper or document was read for the stated claim. PARTIAL means the named sections were
read. ABSTRACT means abstract or opening only. SNIPPET means a search-engine summary only; such a line is a lead, not a
finding. README means a repository's own write-up was read and nothing was rerun. All downloads are in
`/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/a9cc7caa-2b50-4aac-a13f-263acd1bbf87/scratchpad/lit_surgery/`.

Section order: ideas found; answer in 5 lines; 9 papers read in research passes, with what we adopt; terms the field uses;
8 weight-space programming; 4 clean neurons; 7 activation correlation;
background 1 matching, 2 stitching, 3 direct weight edits and transplant, 5 cross-tokenizer, 6 assumption table; open facts;
queries; sources with read level.

---

## Ideas found

One entry per idea. "Inference" marks anything this agent inferred; those are not findings of any source. Every "refuted
by" line is a proposed observation, not a measured one.

**I1. Build a new gated circuit inside the recipient.**
What: instead of moving donor weights, add a marker, a flag and a store from the recipient's own weights.
Source: HomoHabilis Exp 9 v2 run, Opus 5.5 on Qwen3.5-0.8B (README: `docs/exp9_company_knowledge.md`, `final_answer.md`).
LLM use: the editor designs the marker, flag and store itself, as that run did.
Refuted by: a repeat run on a second recipient at or below the closed-form recipe (41% held-out, 92% retained on 0.8B).

**I2. Reuse low-contribution neurons as free slots.**
What: the fact store took 128 layer-23 neurons that contributed little to the output. Neuron Transplantation replaces
low-norm neurons with high-norm ones from another model.
Source: same run (README); Neuron Transplantation Sec. 3 (FULLTEXT).
LLM use: rank neurons by output contribution, claim the lowest, and write the graft there.
Refuted by: claiming those neurons drops retained general answers as much as claiming random neurons of equal count.

**I3. Private channel in an unused residual direction.**
What: the run wrote its flag into a direction with little direct effect on the output, then gated on it.
Source: same run, `final_answer.md` items 1 and 2 (README).
LLM use: let two grafted parts talk through a direction no existing neuron reads.
Refuted by: driving that direction changes held-out general answers beyond a matched random direction.

**I4. Hold upstream fixed, then solve the last layer exactly.**
What: layer 23's `down_proj` cannot affect its own inputs, so least squares on fresh activations predicts output logits
exactly. The v4-to-v5 fix was a re-solve after upstream edits made the recorded activations stale.
Source: same run, `final_answer.md` (README).
LLM use: order edits from early to late, record, and solve the final matrix last.
Refuted by: the re-solved edit scoring no better than the stale one on held-out wordings.

**I5. Donor as a target oracle, with no donor weights moved. (Inference.)**
What: run the donor on the shared text, take its outputs as targets, and solve recipient weights as in I4.
Source: inference, joining I4 with chunk-likelihood matching in ALM (2503.20083, PARTIAL). Only shared text is needed, so
byte versus token does not block it.
LLM use: gate on a recipient-side flag, then fit the store to donor outputs on the skill's contexts.
Refuted by: held-out skill score no better than a store fitted to shuffled donor outputs.

**I6. Send a patch through a shared core.**
What: Bolmo added the weight difference between post-trained and base Olmo 3 to the matching Transformer layers of the byte
model. IFEval rose 31.1 to 67.4, against 66.9 for the token source, with no training (Sec. 5.2).
The stated condition is embedding resettability: the post-trained core must still work with base embeddings.
Source: Bolmo 2512.15586 Sec. 5.2 (PARTIAL).
LLM use: treat any token-side checkpoint difference as a portable patch. Test resettability first, which is cheap.
Refuted by: resetting the source's embeddings to base collapses the source's own score, which Bolmo says predicts failure.

**I7. Move the recipe, not the weights.**
What: tdotlab moved the procedure from Qwen3.5-0.8B to 2B and raised correct answers 26 to 46 of 100 at the 8k cap. A
closed-form fact recipe moved from 0.8B to 9B, with 33% held-out against 41%.
Source: tdotlab `docs/STATUS.md` (README); HomoHabilis Exp 9 (README).
LLM use: read the donor's circuit, then rebuild it in the recipient's own coordinates.
Refuted by: the same recipe failing on a recipient of a different family while holding on the same family.

**I8. Find homologous neurons by weight math alone.**
What: tdotlab's readout puts an input along a direction u and reads what each layer-22 neuron writes back. On both sizes
94-96% of the self-feedback is one neuron (0.8B column 573, 2B column 5041).
Source: tdotlab `docs/STATUS.md` (README). Khajavi's Opus runs also picked layer-22 neuron 573 (README).
LLM use: locate the matching neuron in a second model with no forward pass, then edit or graft there.
Refuted by: the readout's top neuron in a third model having no causal effect on the target token.

**I9. Swap the input interface and keep the core fixed.**
What: Bolmo initializes the global model from the token checkpoint, holds it fixed, and learns only the byte interface until it
recovers the token model's behaviour (Sec. 3.2). This is the user's graft in trained form.
Source: Bolmo Sec. 3.2 (PARTIAL); Bao et al. 2602.01007 Sec. 3 (PARTIAL).
LLM use (inference): the editor writes the junction by closed-form solves instead of gradient training.
Refuted by: a closed-form junction at chance on LAMBADA where the trained one reaches about 70.

**I10. Reuse the token embedding table inside the byte encoder.**
What: Bolmo residually adds the longest subword embedding to the byte embedding (Sec. 3.1).
Source: Bolmo Sec. 3.1 (PARTIAL; sentence seen, the full rule not read).
LLM use (inference): start the junction from a lookup of the donor table, then write only the residual.
Refuted by: lookup-only junction no better than random embeddings on a token-boundary-sensitive task.

**I11. Judge a junction downstream, not at the junction.**
What: Bolmo minimizes distance after n=4 fixed layers, which substantially beat n=0. Mai et al. match at the target's
penultimate layer. In Exp 9, layer 8-17 edits lost about three quarters of the intended logit change.
Source: Bolmo Sec. 3.2.1 (PARTIAL); 2603.12433 abstract (ABSTRACT); HomoHabilis Exp 9 (README).
LLM use: score each candidate edit by its realized downstream effect.
Refuted by: junction-matched and downstream-matched edits scoring the same at equal cost.

**I12. Graft late.**
[Retagged 2026-11-08: contested. Sun et al. 2604.13694, on base-to-instruct pairs of one lineage, find that weight-ranked shallow
neurons both break and restore instruction following, and later neurons execute. Oskin 2609.10210 agrees with I12 on placement:
writes in the last third keep up to 0.81 of their direction at the readout, against 0.11 before layer 2. Bandarkar et al.
2410.01335 put a math skill in the middle layers. Our layer map decides for this pair. Research pass 1, §5.]
What: linear alignment between independent models fails at early and middle layers and appears only at the final one or two.
Exp 9 found layers 18-22 work and layers 8-17 do not, and its store is in the last layer.
Source: 2603.18908 intro and abstract (PARTIAL); HomoHabilis Exp 9 (README).
LLM use: start the search at the last layers of the recipient.
Refuted by: a mid-layer graft beating a late one on held-out score at equal weight count.

**I13. Select units by byte-span correlation with mutual nearest neighbours.**
What: Dravid et al. align two tokenizers on shared UTF-8 byte boundaries, mean-pool, take Pearson over all aligned positions,
and keep mutual top-1 pairs. An input-permutation comparison leaves about 20-100 pairs.
Source: 2606.03990 Sec. 3 and Appendices B, C (PARTIAL).
LLM use: this is the correlate step of the user's idea, and it gives the editor a short candidate list.
Refuted by: pair counts on byte-versus-token models at or below the input-permutation comparison.

**I14. Correlate, then write a masked transported update.**
What: Transport and Merge turns activation correlation into a mixing plan and adds a masked, scaled update to top-k target
neurons. Best alpha is 0.05-0.15, default k is 128.
Source: 2602.05495 Eq. 14-18, Fig. 5, App. A (FULLTEXT).
LLM use (inference): the editor replaces the fixed rule, choosing layers, k and alpha by test.
Refuted by: fused-without-adaptation scores no better than a plan with shuffled columns.

**I15. Add the donor as an expert with a written router.**
What: BrainSurgery plans turn two dense MLPs into two experts with a zero-initialized gate. The essay reports highly
specialized experts and a router that is one small linear layer.
Source: 2606.09707 Fig. 1 (PARTIAL); essay language section (PARTIAL).
LLM use (inference): the editor writes the router in closed form so the donor branch fires only on skill contexts.
Refuted by: a written router firing on ordinary text at the rate of a random linear router.

**I16. Concatenate, then prune to size.**
What: join both models' neurons with zero cross weights, then prune by L2 norm to original width.
Source: Neuron Transplantation Sec. 3 (FULLTEXT). It needs a fine-tune and fails on near-duplicate models.
LLM use (inference): the editor writes the few cross weights that matter instead of fine-tuning.
Refuted by: written cross weights no better than zero cross weights.

**I17. Duplicate or stack layers.**
What: duplicating selected middle layers reportedly lifts downstream scores. MergeKit stacks layer ranges from two models.
Source: BrainSurgery Sec. 4.1, citing Ng 2026 (PARTIAL; Ng not read).
LLM use: a cheap structural edit with no new weights to invent.
Refuted by: duplication gain within noise on a benchmark Ng did not use.

**I18. Transfer the gate and the value separately. (Inference.)**
What: in SwiGLU neurons the essay reports the value learns broad families and the gate learns specific ones, in vision models.
Source: essay language section (PARTIAL). The use below is inference.
LLM use: keep a recipient's value and write a new gate, so an existing broad neuron fires on the new context. Exp 9's store
did this with gate equal to the flag.
Refuted by: gate-only edits having no effect on output at any dose.

**I19. Try sign reversal with a dose, not only removal.**
What: the released Exp 8 update is W minus 6 times a projection, which reverses the component rather than removing it
(issue 4, KidIkaros). On layer 22, tdotlab's same-shaped edit P64 made things worse and its opposite A64 helped.
Source: release repo issue 4 (FULLTEXT); KidIkaros README; tdotlab status (README).
LLM use: always test both signs and at least two doses.
Refuted by: both signs and all doses within noise of a matched random direction.

**I20. Locate a skill with matched pairs.**
What: Exp 8 found its direction from four matched contexts. CNT uses paired requests that differ only in the target function.
Contrastive neuron attribution picks the top 0.1% of MLP neurons from forward passes alone.
Source: repo note on Exp 8; CNT Sec. IV-B (FULLTEXT); 2605.12290 (ABSTRACT).
LLM use: find the donor circuit for a skill before reading any weights.
Refuted by: the located neurons' ablation matching random ablation on the skill's score.

**I21. Cheap compatibility test by random swap.**
What: CNT's NTRR copies 10% of random weights from the donor and measures output KL. Lower predicted better transfer.
Source: CNT Sec. IV-A, VI-E (FULLTEXT). Tested only within one architecture.
LLM use (inference): run a junction-level version before spending forward passes on a graft.
Refuted by: no rank correlation between the test and final graft score across donors.

**I22. Overwrite instead of zeroing.**
What: pruning CNT's selected weights left refusal at 100%; replacing them with donor values dropped it to 0.67% (Table XII).
The authors speculate about counter-activations.
Source: CNT Sec. VII (FULLTEXT).
LLM use: when disabling a function, write donor-derived values, not zeros.
Refuted by: zeroing and overwriting scoring the same on a second function.

**I23. A shared sparse dictionary as a common handle.**
What: SharedSAE trains one dictionary with per-model encoders and decoders; a new model attaches with the dictionary held fixed.
Steering one latent moves all four models toward the same concept.
Source: 2609.04344 Sec. 1-4 (PARTIAL).
LLM use (inference): name a target latent, then write the edit in each model's own coordinates.
Refuted by: latent labels transferring while steering effects do not, on a held-out model.

**I24. Compile an explanation into a circuit. (Inference.)**
What: a neuron paper states what a neuron does. An editor could read that text and build the same function in another model.
Source: essay "Explanations That Can Lose" and the neuron paper gallery (PARTIAL). Combination is inference.
LLM use: use the essay's blind-maximum test as the acceptance test for the built circuit.
Refuted by: the built circuit failing blind maximum at the rate of a built circuit from a shuffled explanation.

**I25. Project a weight delta across different models.**
What: Cross-LoRA aligns two models by truncated SVD and projects a LoRA update into the target, with no data and no training.
Source: 2508.05232 (ABSTRACT).
LLM use (inference): project a successful edit such as Exp 8's delta, instead of re-searching it.
Refuted by: the projected edit no better than a random delta of the same norm.

**I26. Define targets by shared anchors.**
What: relative representations express a point by similarity to fixed anchor samples.
Source: 2209.15430 (ABSTRACT).
LLM use (inference): write targets as similarity to shared anchor texts, which needs no coordinate match.
Refuted by: anchor-defined targets no better than raw activation targets across tokenizers.

**I27. LLM emits a small parameter module.**
What: SkillSmith outputs new prefix weights for a target skill. It is a trained system, not a general LLM.
Source: 2607.27497 (ABSTRACT).
LLM use (inference): a general editor writes a prefix instead of touching the core.
Refuted by: a written prefix at or below text-only instruction.

**I28. Fit a block between fixed neighbours.**
What: Mixture of Training fits layer blocks inside a fixed aligner scaffold and recomposes them. NOT re-tunes one layer each
side of a replaced block.
Source: 2608.13277 (ABSTRACT); NOT Sec. 3.4 (FULLTEXT, with reliability warning in Section 3).
LLM use (inference): replace gradient fitting with a closed-form re-solve of the block's last matrix.
Refuted by: closed-form re-solve leaving perplexity at the unrepaired level.

**I29. Use entity cells as writable slots.**
What: sparse entity-selective MLP neurons; per a search summary, injecting activation at a placeholder token can restore recall.
Source: 2604.01404 (ABSTRACT; the injection result is SNIPPET).
LLM use (inference): repoint an entity cell at new content, instead of building a detector.
Refuted by: repointing failing on entities outside the popular set.

**I30. Connect at run time, with no weight edit.**
What: R-Stitch and HybridStitch hand generation between two models during a run.
Source: 2507.17307 and 2603.07815 (SNIPPET).
LLM use (inference): the editor writes the handoff rule, not weights.
Refuted by: handoff no better than always using the stronger model at equal cost.

**I31. Use bytes as the shared output space.**
What: any two byte models share an output space, so distillation between them does not depend on their tokenizers. It is a
position paper with two proposed experiments.
Source: 2608.03599 (ABSTRACT).
LLM use (inference): byteify both models first, then edit between two models with one output table.
Refuted by: transfer between byte models no better than between token models with overlapping vocabularies.

---

## Answer in 5 lines

1. The half-remembered paper is Git Re-Basin (Ainsworth, Hayase, Srinivasa, ICLR 2023, arXiv 2209.04836); no other candidate turned up.
2. The Exp 8 edit is real and rebuilds bit-exact (MATH-500 50.2-51.0 against 48.1), but the unedited model scores 44-46 with thinking off, and fresh edit searches vary from 12.3 to 56.2.
3. One LLM-written edit adds something: Opus 5.5 wrote 27 of 30 invented facts into Qwen3.5-0.8B (86% held-out, 100% retained), in a repository created today, unreplicated, and fitted by ridge least squares. No added skill or procedure on a language model is published. [Retagged 2026-11-08, same correction as §8.5: superseded on the count by MaceTenth's README (a second LLM-written fact, in GPT-2); XLRA and vayllon301 report unlocking and elicitation. Still no added skill. Research pass 1, §5.] [2026-11-09: superseded on the count by wsp Track A o60 (see adoptions_2026-11-09.md); none changes existing weights to install a skill a later checkpoint learned.]
4. No LLM-driven edit or merge across two different models exists; the post lists it only as a future direction.
5. The closest precedent is not LLM-written: Bolmo holds a token model's core fixed under a trained byte interface, then merges a post-trained token checkpoint through it with no training (IFEval 31.1 to 67.4).

---

## 9. Papers read in research passes, with what we adopt (from 2026-11-08)

One row per paper or repository read in full, newest first, as `MISSION.md` item 9 asks: what it did, what we adopt, and the
cheapest test here that would show the adoption helped. Pass 1 is `research_pass_2026-11-08.md` §2 (33 rows, all searches on
2026-11-08, read through WebFetch). The fourth column is Fable's decision in `adoptions_2026-11-08.md`: an A-number is adopted
now (SPEC v2.6, stage A, R1, the editor, the reader), an L-number waits for round 3 or later, "noted" is recorded and not acted
on. Our own new methods get rows in this table too, so adopted and invented are judged side by side. Later passes add rows on top.
Pass 2 (2026-11-09) is the top 13 rows: the 11 rows of `research_pass_2026-11-09.md` §5 and two from its §3 (Yang et al.
2603.10771, Hou et al. 2601.09089). Its fourth column is Fable's decision in `adoptions_2026-11-09.md`: a B-number is adopted now
(`SPEC.md`, round 1), an M-number waits for the round named, "noted" is recorded and not acted on. Pass 3 (2026-11-09, `research_pass_2026-11-09b.md`) is
the top 29 rows, every item the pass read; the read level of each is in brackets, and a row not marked [full] rests only on the
parts named. Its fourth column is the coordinator's decision in `adoptions_2026-11-09.md` (section "Research pass 3"): B9 to B11 go
into stage A, M6 to M9 wait for the condition named, "not adopted now" is a proposal turned down with its reason. Pass 4 (2026-11-10,
`research_pass_2026-11-10.md`) is the top 9 rows, only papers read in full (read level in brackets; tables lost to `pdftotext` are
named); its fourth column says "proposed", awaiting the coordinator's decision. Papers that pass read in part (GradFix 2510.09658,
Zero-Shot Tokenizer Transfer 2405.07883, Chat Vector 2310.04799, Steer2Edit 2602.09870 and others) are in the pass file only.
Pass 5 (2026-11-10, `research_pass_2026-11-10b.md`, phase 2's topics A to G) is the top 16 rows: papers read in full or with their
whole main text, read level in brackets, by two Opus subagents and the pass author; every number was checked against the kept text
files. Its fourth column says "proposed". Papers read in part (PLatour 2611.06976, BTS 2502.00075, IGC 2501.00684, Information
Imbalance 2505.17101, DAS 2303.02536, binding IDs 2310.17191, BLT, TFree-HAT and others) are in the pass file only.
An addition of 2026-11-11, found by the owner's check and missed by passes 1 to 8 (no pass searched byte-level proxy tuning), is the
top row, read by the coordinator in the sections named and checked by the documentation agent.

| citation with URL and date | what it did, in one sentence | what it did that this study does not | what we adopt | the cheapest test here that would show whether adopting it helps |
|---|---|---|---|---|
| Hayase, Liu, Smith, Oh, "Sampling from Your Language Model One Byte at a Time" (ByteSampler), arXiv 2506.14123v3, https://arxiv.org/abs/2506.14123, 7 May 2026 [§4.4, Table 8, App. B.3] | Converted BPE-tokenized models into byte-level models at inference, which lets models with different tokenizers be combined; in §4.4 it proxy-tuned Llama-3.1-8B with Olmo2-1B-Instruct as expert and Olmo2-1B as anti-expert, GSM8K 55.3 alone, 51.9 for the expert alone, 76.6 proxy-tuned (MMLU 27.8, 35.2, 59.5; Table 8). | Combines logits only, with an instruction-tuned expert and its base of another family than the host, on instruction following, GSM8K and MMLU; no hidden-state write, no word editing, no byte-level expert with its own earlier checkpoint. | The name and form of `diff_2`'s output-level result: proxy tuning across tokenizers through a byte interface; it is cited beside every output-level join of this study. | Proxy tuning in this paper's byte-level form with F and S as expert and anti-expert, beside `dF_U` and P2 on `diff_1`'s 160 edit items: if it reaches P2's 0.269, the map adds nothing over the published method. |
| Grant, "Model Alignment Search", arXiv 2501.06164v7, https://arxiv.org/abs/2501.06164, TMLR 2025 [full text except references; result values are in figures only] | Learned one rotation per model and wrote a variable's subspace value from one frozen model into another (an interchange intervention across models): a count variable transferred between GRUs trained on different counting tasks below DAS's ceiling, GRU-to-transformer hidden states gave low accuracy where CKA and RSA read high, and a stitching layer succeeded at rank 2 by using the target's null space (§4.2, Figs. 2, 3). | Lines up two different networks by swapping the value of a shared variable; toy recurrent and 2-layer models, plus fine-tunes of one 1.5B model; builds no new ability. | proposed: MAS as the field's form of GRAFT way 6 and the comparison for any "the two networks share variable X" claim | In `pointer_1`: the "which word" subspace found by DAS in F, then MAS from F into S at the same rows; interchange accuracy against a random subspace of equal size |
| Bansal, Samanta, Dalmia, Gupta, Vashishth, Ganapathy, Bapna, Jain, Talukdar, "LLM Augmented LLMs: Expanding Capabilities through Composition" (CALM), arXiv 2401.02412, https://arxiv.org/abs/2401.02412, ICLR 2024 [full] | Trained linear projections and cross-attention from every 4th layer of a frozen augmenting model into evenly spaced layers of a frozen anchor: key-value arithmetic 0.7 (augmenting) and 0.0 (anchor) to 84.3 (Table 1), HumanEval 16.4 to 22.5; LoRA with the same added parameters on the same data was lower on 5 of 6 rows and equal on one (Table 5); a random augmenting model cut the FLORES languages improved from 175 to 43. | Composes two frozen models into an ability neither has, end to end, at several depths, with random-donor and equal-parameter LoRA controls. | proposed: CALM, trained end to end at equal numbers and data, as GRAFT comparison 2; its random-donor control on every connector | Character-task accuracy of the agents' connectors against CALM at equal numbers, and against an untrained encoder of the same shape as donor |
| Fu, Min, Zhang, Yan, Dai, Ouyang, Wang, "Cache-to-Cache: Direct Semantic Communication Between Large Language Models", arXiv 2510.03215v2, https://arxiv.org/abs/2510.03215, ICLR 2026 [main text, App. A.1 to A.5] | A 478M per-layer fuser with gates mixed a frozen sender's KV cache into a frozen receiver's, trained on 500k samples: Qwen3-0.6B receiver MMLU-Redux 35.53 to 42.92, where the receiver as its own sender already reached 42.17 (Table 6). | Joins two frozen LLMs at every layer through their caches; code listed in the paper. | proposed: the self-sender row as a standing control | A connector's gain with the true donor against the host feeding its own states through the same connector |
| Heo, Shafipour, Zhao, Golub, Kamani, Borkar, Chandran, Zardoshti, Rouhani, "Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse", arXiv 2608.03893, https://arxiv.org/abs/2608.03893, 4 Aug 2026 [main text] | A per-head ridge map fitted in closed form on 500 sequences carried a source model's KV cache into a larger model of the same family: accuracy retained 97.6% for Qwen3 14B to 32B, 41.6% for Ministral 8B to 14B (Table 1), with 1.01 to 3.36B map numbers. | The nearest training-free join of two LLMs; all layers, one family, matched head shapes. | proposed: cited as the nearest prior for "no end-to-end training" | none here |
| Cheng, Das, Ramnath, "When Does Latent Communication Pay? A Causal Audit of Relayed KV Caches in Multi-Agent LLMs", arXiv 2608.04893v2, https://arxiv.org/abs/2608.04893, 27 Aug 2026 [main text] | Replaced relayed caches with mismatched, zeroed and moment-matched random ones: C2C's released projector gave true minus mismatched +2.0, +0.6, −1.8 across seeds; "A large cache effect need not be a pairing effect." | A causal audit of cross-model connections, with a mismatched-item control. | proposed: the mismatched-item donor control on every connector | Gain with the item's own donor states against the donor states of another item of the same task |
| Kaushal, Mahowald, "What do tokens know about their characters and how do they know it?", arXiv 2206.02608, https://arxiv.org/abs/2206.02608, NAACL 2022 [full] | An MLP on frozen input embeddings read whether a letter is in a token, lemmas kept within one split: macro-F1 93.70 for GPT-J against 48.36 for random embeddings (Table 1). | Probes token embedding rows for letters on held-out lemmas, with a random-embedding control. | proposed: the random-embedding control and the lemma-disjoint split in `letters_1` | Presence of a letter from O's layer-0 rows against random embeddings of equal norm, on lemma-disjoint words |
| Itzhak, Levy, "Models In a Spelling Bee: Language Models Implicitly Learn the Character Composition of Tokens", arXiv 2108.11193v2, https://arxiv.org/abs/2108.11193, NAACL 2022 [full] | A generative probe spelled held-out tokens from frozen embeddings: exact match 31.8 (RoBERTa-L) unfiltered, 17.7 with a lemma filter, 0.0 for the control (Table 1). | Shows how much a lemma filter lowers a spelling probe. | proposed: the lemma filter in `letters_1` | `letters_1` accuracy with and without a lemma-disjoint split; the gap says how much leaks |
| Hiraoka, Okazaki, "Knowledge of Pretrained Language Models on Surface Information of Tokens", arXiv 2402.09808v2, https://arxiv.org/abs/2402.09808, 22 Feb 2024 [full] | MLPs on frozen embeddings predicted the N-th character: LLaMA2-7B 51.39 forward, 41.93 backward (Table 2), below 50% for positions far from either end (Fig. 4); substrings above 97.5 F1; CANINE 83.53. | Per-position letter probes on token embeddings; "which characters are included ... but not ... where". | proposed: G1 restated as a middle-position gap | `letters_1` accuracy at positions 3 to n−2 from O's rows, S's body rows and encoder bytes |
| Sato, Sasano, "How Do Language Models Acquire Character-Level Information?", arXiv 2602.05347, https://arxiv.org/abs/2602.05347, 5 Feb 2026 [full] | A length-matched presence probe read 84.0 on GPT-J embeddings (88.0 unmatched); controlled pretraining put the source in merge rules and orthographic constraints. | Controls token length in letter probes. | proposed: match word length between classes in `letters_1` | `letters_1` presence accuracy with lengths matched against unmatched |
| Edman, Schmid, Fraser, "CUTE: Measuring LLMs' Understanding of Their Tokens", arXiv 2409.15452, https://arxiv.org/abs/2409.15452, EMNLP 2024 [full] | Character and word editing tasks on many LLMs: models "know the spelling of their tokens, yet fail to use this information effectively"; random consonant strings score the same or better (App. E). | The task set we score. | noted | |
| Cosma, Ruseti, Rădoi, Dascălu, "The Strawberry Problem: Emergence of Character-level Understanding in Tokenized Language Models", arXiv 2505.14172v3, https://arxiv.org/abs/2505.14172, EMNLP 2025 [full] | Trained from scratch; a 1M-parameter character module with cross-attention brought character skill at 77k steps against more than 750k without it; without it a model "needs ×15 more parameters". | A character side module, trained jointly from the start. | noted | |
| Uzan, Pinter, "CharBench: Evaluating the Role of Tokenization in Character-Level Tasks", arXiv 2508.02591v3, https://arxiv.org/abs/2508.02591, AAAI 2026 [full] | Average accuracy over seven models: count 77.34, find-first 43.64, find-last 32.37 (Table 2); on find-first, a word's number of tokens correlated r = 0.000 with accuracy on average, the length of the token holding the letter −0.230 (Table 3). | Evidence against tokenization as the main cause of character failures. | noted (part of F's reading) | |
| Vergara-Browne, Soto, "Tracr-Injection: Distilling Algorithms into Pre-trained Language Models", arXiv 2505.10719v3, https://arxiv.org/abs/2505.10719, Findings of ACL 2025 [full] | Fine-tuned GPT-2-large with a linear map and a cosine loss to carry a compiled Tracr model's residual stream: 95.0 to 99.9% in distribution; out of distribution mixed (Shuffle-Dyck 96.6 against 75.28). | Puts a written program's variables into a trained model, by fine-tuning the whole model. | noted for G5 | |
| Cárdenas Piepereit, "Architecture-Dependent Causal Transfer of Activation States Across Large Language Models", arXiv 2608.16347v2, https://arxiv.org/abs/2608.16347, 9 Nov 2026 [full; pre-registered] | Learned projections between four open models: retrieval from projected states well above chance, but injection during generation worked for 1 of 3 pairs (Qwen2-0.5B to Phi-3-mini, 23.3% against 0.0%, p = 0.047). | A pre-registered cross-architecture injection test with a negative control. | noted: the base rate for cross-model injection | |
| Fu, Ferrando, Conde, Arriaga, Reviriego, "Why Do Large Language Models (LLMs) Struggle to Count Letters?", arXiv 2412.18626, https://arxiv.org/abs/2412.18626, 19 Dec 2024 [main body] | GPT-4o miscounted letters in 17% of words; errors correlated with repeated letters (0.45 to 0.72) more than with token counts (0.14 to 0.30). | Evidence that counting fails beyond tokenization. | noted (F) | |
| Singh, Strouse, "Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs", arXiv 2402.14903, https://arxiv.org/abs/2402.14903, 22 Feb 2024 [main body] | Forcing right-to-left digit groups with commas raised 7 to 9 digit addition from 75.6 to 97.8 (GPT-3.5) and 84.4 to 98.9 (GPT-4). | Shows digit grouping alone decides arithmetic accuracy. | proposed: digit arithmetic as the cleaner target for an ability the token model lacks | O's accuracy on multi-digit addition with default and right-to-left digit groups, before any graft |
| Shi, Han, Ostermann, Jin, van Genabith, Xiong, "Why Does Reinforcement Learning Generalize? A Feature-Level Mechanistic Study of Post-Training in Large Language Models", ACL 2026, https://aclanthology.org/2026.acl-long.1808.pdf [full, by a subagent; numbers checked] | Compared GRPO and SFT from Qwen3-4B-Base and Qwen2.5-7B with sparse crosscoders at the middle layer; zeroing 50 and 16 features chosen where RL succeeds and base fails cost 14.0 to 46.2 points, and amplifying them in base gained 12.5 to 55.6 (Tables 2, 3). | Separates features RL adds from SFT's; scores its interventions on the same items it selected them on, with no random-feature comparison. | proposed: nothing beyond the rule that components are chosen on one split and scored on another | |
| Cai, Cao, Xu, Yao, Huang, Tan, Zhang, Sun, Liu, Fang, "On Predictability of Reinforcement Learning Dynamics for Large Language Models", arXiv 2510.00553v3, https://arxiv.org/abs/2510.00553, 22 Feb 2026, ICLR 2026 [full text; appendix Tables 3 to 6 not parsed, Tables 7 and 8 read with layout] | Kept only the top singular pair of every RL weight-change matrix, rescaled to the full change's norm: online DAPO kept 100% of its MATH-500 accuracy at every rank kept, offline SFT 2.5% at rank 1 and 46.75% at 90% (Table 8); App. E reads the pair as a key v that selects inputs and a value u written. | Accuracy against rank kept for RL, SFT, distillation and DPO weight changes; reports relative accuracy (a ratio of accuracies), not the share of the gain; rescales truncations to the full norm. | proposed: accuracy against rank kept for Δ = F − S, read as share of the gain, with and without rescaling; X1 restated as a replication on OLMo-3 RL-Zero | C on the 1,200 items of S plus Δ truncated to rank 1, 1%, 10%, 50%, 90%, rescaled and unrescaled; prediction: the SFT column |
| Minixhofer, Murray, Limisiewicz, Korhonen, Zettlemoyer, Smith, Ponti, Soldaini, Hofmann, "Bolmo: Byteifying the Next Generation of Language Models", arXiv 2512.15586v2, https://arxiv.org/abs/2512.15586, 9 Feb 2026 (Nature 658, 2026) [full text; tables are images, captions read] | Added the whole transformer-layer delta of Olmo 3 7B RL-Zero (instruction following) to Bolmo 7B's global layers, token to byte with no training: IFEval 31.1 to 67.4 against 66.9 for the source (§5.2); its Stage 1 trains S's byte encoder to give O's layer-4 states and its decoder to match O's next-token likelihoods with the body frozen (§3.2.1). | Moves a full delta token to byte, at 7B; tests "embedding resettability" across post-trained models (App. D). | proposed: the reverse-resettability reading of O29 (S's interface is a trained copy of O's, F's Stage 2 retrained it), with its refuter | C on O of S fitted on D_c to gold bytes with no F teacher at 8.5M numbers, against the F-teacher patch (33.92); equal scores mean the transfer measures S's copy of O's interface |
| Morris, Mireshghallah, Ibrahim, Mahloujifar, "Learning to Reason in 13 Parameters" (TinyLoRA), arXiv 2602.04118, https://arxiv.org/abs/2602.04118, 4 Feb 2026 [full text; tables in part] | Trained Qwen2.5-7B-Instruct with GRPO through 13 to 120 parameters (a trainable vector through fixed random projections of W's SVD): GSM8K 76% to 91% and 95%; SFT at those sizes 83% and 84%, and SFT "require[s] 100 − 1000x larger updates". | Update size against score for RL and SFT down to one parameter. | proposed: noted for X1 and X6 (an RL pair is the easy end; a supervised stage such as Bolmo's is not) | |
| Venhoff, Arcuschin, Torr, Conmy, Nanda, "Base Models Know How to Reason, Thinking Models Learn When", arXiv 2510.07364v4, https://arxiv.org/abs/2510.07364, ICML 2026 [main body, App. A to F, G.1 to G.5, by a subagent; G.6 to G.9 are taxonomy tables, not read] | Steered base models with one learned vector per SAE reasoning category at about 37% of depth, only where the thinking model disagrees: ORZ pairs recovered 83.0 / 71.3 / 87.8 / 93.6% of the GSM8K gap with 4.9 to 12.2% of tokens steered; norm-matched random vectors gave −28 and −13%. | Splits "what" (vectors) from "when" (positions) in activation space, with random-category, random-vector and random-position controls. | proposed: its controls for every rank-1 component claim | On one fitted rank-1 component, the gain lost when v·x is shuffled across positions and when u is replaced by a norm-matched random vector |
| Zhong, Raghunathan, "Watch the Weights: Unsupervised monitoring and control of fine-tuned LLMs", arXiv 2508.00161v3, https://arxiv.org/abs/2508.00161, ICLR 2026 [full, by a subagent; numbers checked] | Flagged inputs whose residual leaves the calibration range of cosine with the top 20 left singular vectors of ΔW (attention output and down projections): 93 to 100% of backdoor uses at under 1% false positives; GPT-5.1 labelled each direction from 10 maximal and 10 minimal transcripts in at most ten words. | LLM labels of the singular vectors of a weight change, checked against behaviour. | proposed: its labelling recipe for X5's agents, with planted components as the positive control | Share of planted rank-1 components (known trigger v, known write u) whose blind v-label and u-label name the planted trigger and write |
| Ward, Riechers, Shai, "Rank-1 LoRAs Encode Interpretable Reasoning Signals", arXiv 2511.06739, https://arxiv.org/abs/2511.06739, 10 Nov 2025, NeurIPS 2025 MI workshop [full] | A rank-1 LoRA on all seven projections of Qwen-2.5-32B-Instruct, SFT on s1k-1.1, recovered 73 to 90% of a full fine-tune's gain (MATH500 0.834 / 0.910 / 0.922); its components' activations were monosemantic about as often as MLP neurons; ablating all MLP adapters left 13.16% of the MATH500 gain. | Treats each rank-1 component's input activation as a neuron and labels it with an LLM. | proposed: label each written rank-1 component's v·x as a neuron is labelled | In `explore_1`, share of written rank-1 components whose label the editor's reason predicts, against random rank-1 components of equal norm |
| Schulman and Thinking Machines, "LoRA Without Regret", https://thinkingmachines.ai/blog/lora/, 29 Sep 2025 [full] | Swept rank 1 to 512 and learning rate for LoRA against full fine-tuning: with α = 32, B = 0, A uniform 1/√d_in and one rate, the best LoRA rate was about 10× the full fine-tune's (15× for runs under about 100 steps); LoRA on all layers; rank 1 matched full fine-tuning in policy-gradient RL. | A learning-rate sweep per rank and a parametrization invariance (α → α/pq, LR_A → p·LR_A, LR_B → q·LR_B). | proposed: the LoRA arms in PEFT form, or U's rate ×32 in our unscaled form, with at least 3 rates around 10× the masked fit's 1e-5 (3e-5, 1e-4, 3e-4) | C on `check` of the best of 3 rates against the arm at the default 1e-5, same size and fit tokens |
| Bushnaq, Braun, Sharkey, "Stochastic Parameter Decomposition", arXiv 2506.20790v2, https://arxiv.org/abs/2506.20790, 2025 [full, by a subagent] | Wrote each weight matrix as a sum of rank-1 subcomponents with a causal-importance gate on V_c·a, trained by stochastic masking; recovered planted mechanisms in toy models (MMCS 1.000); not applied to a difference between checkpoints. | A gate on v·x per rank-1 unit, and a planted-mechanism check. | proposed: the planted-mechanism check for any decomposition of Δ | A planted rank-1 component plus a dense component in S: the rank-1 one comes back as one unit and the dense one is not split |
| Uhlemann (NeoCortex), "Knowing Is Not Committing" v0.3, https://github.com/NeoCortex0815/knowing-is-not-committing, 2026-11-09 [§3.6 to 3.8 and §8 full; rest skimmed] | Rewrote 16 quiet SwiGLU neurons in layer 15 of Qwen3.5-0.8B as detectors (gate rows a condition probe, up rows a context probe, down column the mean gradient of the action's log probability); a pre-registered generation test gave 31 against 23 correct of 60 (p = 0.021), and fresh problems 70 of 120, which met neither line. | Writes a detector into existing neurons with an offline check at chosen positions and a pre-registered generation test; human-directed, with Claude Opus 5.5 as assistant (§8). | M8: a written detector neuron as a tool and worked example, before round 3 | Offline: the written neuron fires on held-out `del_word` edit rows and stays silent on copied rows, ordinary text, the last prompt row and other tasks' edit rows (pass 3, proposal 6) |
| Emara, Chang, Abdelfattah (Cornell), *wsp-ptq*, https://github.com/yahya010/wsp-ptq, 2026-11-08 [README full; blog through WebFetch, 100k of 136k characters] | Claude Opus 5.5 repaired a 3-bit Nemotron-3.5 30B-A3B toward its NVFP4 reference with fitting forbidden, restoring one matrix at a time and measuring the KL gap closed: GSM8K 71.4 to 91.6 (reference 95.0), MATH-500 60.8 to 82.2. | Repairs toward a known reference one matrix at a time; beats the fitted 3-bit model (80.8 MATH). README says three matrices, the blog two. | noted | |
| fus3r, *wspserve* README (no URL in pass 3), 2026-11-08 [README full] | Classified every one of 88 GPT-6 Astra edits in the released Sparks sessions as a channel scaling or a rank-one projection. | Measures the form of other agents' edits. | noted | |
| Ding (Doctronic), "Weight-Space Programming at Scale", https://ray-invnt.github.io, 2026-11-07 [WebFetch, first 100k of 435k characters] | Claude Fable 5.1 chose which parts of MedGemma 4B's delta to add to Gemma 3 4B: VQA-RAD 31.9 to 50.1 (MedGemma 49.6), SLAKE 34.4 to 65.9 (58.3); the skill sat in layers 0 to 16 of 34, mostly early MLPs, and attention and MLP changes had to move together. | Moves a fine-tuned checkpoint's skill into its base by choosing whole tensors and strengths, with no gradient comparison. Text and table disagree on two numbers. | adoption B11: the body swap split into attention and MLP (SPEC C62, Y42) | Y42: C of S with F's body attention tensors only and with its MLP tensors only on the 1,200 published items |
| Abbas, *weightsmith*, https://github.com/adeeb10abbas/weightsmith, study 2026-11-06, round 2 2026-11-07 [README and `study/results/ctrl/README.md` full; paper not read] | Seven blind Claude Opus editors made closed-form edits only; one was accepted, a rank-one change to the gripper column acting only in premature-release states, 11/64 to 27/64 held out (p = 0.0037); a repurposed MLP unit gave 18/64 to 27/64 (p = 0.12). | Blind editors under the rule "no edit without a known-good input". | M8 (with Transformer-Patcher and NeoCortex) | as the NeoCortex row |
| Hu et al., arXiv 2611.09382, https://arxiv.org/abs/2611.09382, submitted 6 Nov 2026, listed 9 Nov [abstract, §2 to 3 in part] | Ran 16 agent sessions on Qwen3.5-0.8B and 9B; the best gained 29.45 points on MATH-500 from 1,023 parameters, and 6 of 16 kept the original weights. | Counts the agent runs that ended with no change. | noted | |
| Zhang, Wang, Lin, arXiv 2611.09376, https://arxiv.org/abs/2611.09376, submitted 6 Nov 2026, listed 9 Nov [abstract, §4 to 5 in part] | GPT-6 Astra edited 65 token-embedding rows of π0.5: 86.3% to 92.0% on 765 held-out paraphrases; it declined 12 of 13 other candidate edits. | Reports declined edits and calls the result lexical repair, not a new capability. | noted | |
| Zhang, Wang, "When Attribution Patching Lies", arXiv 2606.09899, https://arxiv.org/abs/2606.09899, v2 5 Nov 2026, NeurIPS 2026 [main body, App. B.2, Tables 12-13] | Across five families of 124M to 9B, the median relative attribution-patching error was 4.3% and 6.2% at post-activation MLP neurons against 32.8% to 35.4% at pre-activation neurons, largest at layer 0 (GPT-2's cubic constant from 0.065 at layer 0 to 0.0001 at layer 11). | Measures the error per layer and component kind, with a reliability score. | noted: explains the 0.9998 at the last body layer and predicts the lowest Spearman at layer 0; one Hessian-vector product per neuron not adopted | Y39 and Y41: the per-layer Spearman, lowest at layer 0 if the paper's pattern holds |
| Zhang, Zheng, Wang, Guided-AP, arXiv 2610.27393, https://arxiv.org/abs/2610.27393, October 2026 by its arXiv number [abstract, §1 to 4, Tables 1 and 3] | Shifting all attribution estimates by the median error of 256 exact measurements per layer lowered mean absolute error 17 to 26% at equal runtime on MLP neurons of Gemma-2-9B and Qwen3-14B and 32B. | Corrects attribution with a few exact measurements per layer. | not adopted now: proposal 9 waits for a failed check | The correlation of per-neuron residuals (exact minus attribution) across two items at one layer |
| Datta, Marreddy, Mehler, Zhao, Mamidi, "From Early Encoding to Late Suppression", arXiv 2604.00778, https://arxiv.org/abs/2604.00778, April 2026 by its arXiv number [main body] | In letter counting on Llama, Qwen and Gemma models of 2B to 9B, probes read the count above 80% at most layers while outputs sat near the 33% chance level; in Qwen2.5-3B the last layer's heads removed about 9% of the correct answer's probability and the last MLP 8%. | Locates a late suppression of an answer the model holds. | not adopted now: proposal 7 is what the margin target already lets an editor do | |
| Ruan et al., Critical Token Fine-Tuning, arXiv 2510.10974, https://arxiv.org/abs/2510.10974, October 2025 by its arXiv number [abstract, §1, Tables 1-2] | Put the loss only on tokens where every substitute makes the answer wrong (6.7 to 11.6% of tokens): Qwen2.5-7B over 11 math benchmarks, 59.2 against 52.8 for SFT. | Restricts the loss to the deciding tokens. | M9: a gradient arm with the loss on the edit-row bytes only, decided at round 2's planning | C on `dev` of the edit-row-loss arm against the all-answer-bytes arm at the same support and size |
| Jafari, Eberle, Khakzar, Nanda, RelP, arXiv 2508.21258, https://arxiv.org/abs/2508.21258, NeurIPS 2025 MI workshop [full] | Replaced local gradients with layer-wise relevance rules in one backward; Pearson with activation patching on whole MLP outputs over 100 IOI prompts rose from 0.195 to 0.992 on GPT-2 small and from 0.501 to 0.948 on Pythia-410M (Table 5). | A one-backward correction of attribution; not tested on single neurons. | M6: scored against A18's stored exact ablations only if Y39 or Y41 reads below 0.7 at a checked layer | Spearman of the RelP variant against the stored exact ablations at the layer that failed |
| Heimersheim et al., arXiv 2507.02559, https://arxiv.org/abs/2507.02559, July 2025 by its arXiv number [§5.2 only] | Removed LayerNorm from GPT-2 small; attribution patching on the residual stream did not improve (mean −0.026, s.d. 0.082 across layers). | | noted: holding the post-norm denominator fixed on its own is not adopted | |
| Jobanputra, Veitsman, ..., Pavlick, Hahn, "Born a Transformer", arXiv 2505.21785, https://arxiv.org/abs/2505.21785, 2025 [abstract, mechanistic section] | Pretrained models retrieve to the right of a query better than to the left; fine-tuning removes the gap by strengthening anti-induction heads, and on fine-tuned GPT-2 ablating the relevant heads drops accuracy to zero. | Locates a fine-tuned leftward-retrieval skill in attention heads. | adoption B11 | Y42; per task, `swap_word` under the attention-only swap |
| Edin et al., GIM, arXiv 2505.17630, https://arxiv.org/abs/2505.17630, May 2025 by its arXiv number [§1 to 3, §6 text] | One-backward fixes for attention self-repair (softmax gradient at temperature 2, LayerNorm held fixed, gradients through products halved): best average CPR on the MIB circuit track; 2606.09899 finds it worse than plain attribution on per-head error in 12 of 13 tasks. | Targets joint perturbations across many positions. | M6 | as the RelP row |
| Prakash et al., "Language Models Use Lookbacks to Track Beliefs", arXiv 2505.14685, https://arxiv.org/abs/2505.14685, ICLR 2026 [abstract, §1 to 2, §4 layer statements] | In Llama-3-70B, source tokens hold reference IDs at layers 20 to 34, and the final token gets the payload only after layer 56, by attention. | Reads where a mark is written and where it is read. | noted: the field's version of O16 | `by_row` of the every-row tools on the copy-effect set's items |
| Mueller et al., MIB, arXiv 2504.13151, https://arxiv.org/abs/2504.13151, April 2025 by its arXiv number [§3 and App. D.2 only] | Found EAP-IG on inputs best on average for circuit localization, with plain EAP close. | A benchmark across circuit methods. | noted | |
| Feucht, Todd, Wallace, Bau, Dual-Route Model of Induction, arXiv 2504.03022, https://arxiv.org/abs/2504.03022, COLM 2025 [§1 to 4, App. D] | Token induction heads copy verbatim and sit more often late, concept induction heads copy whole words from mid-early layers; ablating 32 token heads makes Llama-3-8b paraphrase instead of copy. OLMo-2-1b, the model Bolmo-1B's body was built from, is among the models. | Ablates heads by kind. | adoption B11 | Y42 |
| Wang, Hu, Du, Cheng, Wang, Zou, arXiv 2502.11812, https://arxiv.org/abs/2502.11812, ICML 2025 [abstract, §1, §4] | Fine-tuning Pythia-1.4B, GPT-Neo-2.7B and OPT-6.7B on math tasks they first fail kept the circuits' nodes and changed edges at 2 to 3× the node rate, in middle and late layers. | Compares circuits before and after fine-tuning. | noted | |
| Yu et al., The Super Weight, arXiv 2411.07191, https://arxiv.org/abs/2411.07191, 2024 [§1 to 3] | One scalar of an early `down_proj` creates the massive activation; their directory lists OLMo-1B layer 1 `down_proj` [1764, 1710] and [1764, 8041]; pruning it sends zero-shot accuracy to guessing. | Finds single weights that hold a fixed bias at the starting token. | adoption B10 (the row-0 guard); M7 (the scan, before round 3) | Row 0's share and the row-0-only ablation of the top 20 in A18's every-row read |
| Fei, Razeghi, Singh, Nudging, arXiv 2410.09300, https://arxiv.org/abs/2410.09300, 2024 [§1 to 2, §4.2, §5] | Where the base model's top-1 probability is under a threshold, a small aligned model writes the token; on Gemma-2, nudging 5% of tokens recovers 93% of the chat model's score. | Uses the base model's own uncertainty as the detector. | not adopted now: proposal 8 is an inference-time detector, not a weight change | |
| Lee et al., CAST, arXiv 2409.05907, https://arxiv.org/abs/2409.05907, ICLR 2025 [§3 in part] | Adds a behavior vector only when the hidden state's cosine with a condition vector passes a threshold. | A conditional intervention at inference. | noted | |
| Hanna, Pezzelle, Belinkov, EAP-IG, arXiv 2403.17806, https://arxiv.org/abs/2403.17806, COLM 2024 [§1 to 4; tables skimmed] | Integrated gradients over 5 steps gave circuits more faithful than EAP's on many of six tasks in GPT-2 small; overlap with hand-found circuits did not predict faithfulness. | Costs m backwards per layer. | noted: the fallback if the one-backward variants fail at layer 0 | |
| Kramár, Lieberum, Shah, Nanda, AtP\*, arXiv 2403.00745, https://arxiv.org/abs/2403.00745, 2024 [main body, App. C.1] | Scored attribution patching on Pythia 410M to 12B by the forwards needed to verify the true top-K in attribution order, and fixed two kinds of false negative: a saturated attention softmax and cancellation between direct and indirect effects. | Scores the cost of verifying, each position apart. | adoption B9: verified recall beside every A18 Spearman | The ablations needed to recover the exact top 10 and top 20 per A18 read |
| Sun, Chen, Kolter, Liu, Massive Activations, arXiv 2402.17762, https://arxiv.org/abs/2402.17762, 2024 [§1 to 3] | A few activations about 10,000× the median appear at the starting token and delimiters in one early layer; zeroing four took WikiText perplexity from 5.47 to inf, and setting them to their mean kept 5.47. | | adoption B10; M7 | as the Super Weight row |
| Syed, Rager, Conmy, arXiv 2310.10348, https://arxiv.org/abs/2310.10348, 2023 [main body] | Edge attribution patching recovered hand-found circuits at ROC AUC 0.904 (IOI) and 0.896 (Greater-Than); against activation patching on docstring edges, R² 0.27 and slope 0.531. | Reports a slope beside a rank score. | adoption B9: the least-squares slope | The slope per A18 read |
| McDougall, Conmy, Rushing, McGrath, Nanda, Copy Suppression, arXiv 2310.04625, https://arxiv.org/abs/2310.04625, 2023 [abstract, §1] | GPT-2 small head L10H7 lowers the logit of tokens already in context that earlier layers predict; this explains 76.9% of the head's effect. | | not adopted now: proposal 7 | |
| Huang et al., Transformer-Patcher, arXiv 2301.09785, https://arxiv.org/abs/2301.09785, ICLR 2023 [§1 to 5.1, Tables 1-2] | Added one neuron in the last FFN layer per mistake, with an activation loss on the mistake's query and a memory loss on 40,000 stored queries: BART-base on zsRE, success 0.9987 and paraphrases 0.82. | One neuron per mistake with a detector in its key. | M8 | as the NeoCortex row |
| Hartvigsen et al., GRACE, arXiv 2211.11031, https://arxiv.org/abs/2211.11031, NeurIPS 2023 [§2, results text] | Swaps a layer's output when the query is within a radius of a stored key, at the final token only. | An edit that acts only within a radius of a stored key, at one position. | noted | |
| mfaseehuddin, *wsp* Track A, https://github.com/mfaseehuddin/wsp, `experiments/llm/results_o60.json`, 2026-11-07 [files read in full] | A Claude Opus agent wrote an exact adder as 10 new layers (980,273 non-zero weights) into Qwen2.5-0.5B: 27.4% to 100% on 960 hidden problems, perplexity ratio 1.0008. | Installs a capability the model lacked, by added layers and a designed algorithm. | adoption B8: W1 restated in SPEC §2.2 as a change to existing weights that installs a skill a later checkpoint learned, smaller than a gradient fit and than the learned mask at equal accuracy; o60 cited as the nearest prior result | none: a claim change, not a measurement. |
| Du et al., "Greedy Decoding Is Not Precision-Invariant", arXiv 2609.26621, https://arxiv.org/abs/2609.26621, 22 Sep 2026, TMLR [full, §3, §6.2] | Found that BF16 and FP16 greedy outputs part where the top-two logit margin is near zero (median ≈ 1e-5 against ≈ 5.9), and that one flip changes the rest of the output. | Records the margin at the first divergence. | adoption B4: the margin at the deciding row (the gold byte's folded logit minus the folded logit of the byte S wrote, and S's top-two margin) in every per-item instrument's record; items under the largest logit change of A1's one-ulp state flagged | Count of S-wrong F-right items whose deciding row flips under A1's one-ulp state; and G of the best patch on flagged against unflagged items. |
| Zhou, "Same Targets, Different Computation", arXiv 2605.07284, https://arxiv.org/abs/2605.07284, v2 10 Aug 2026 [full] | At the first position where a base and a post-trained checkpoint's greedy top-1 tokens differ, crossed upstream and late layers of the two (boundary layer 19 of 32); the late stack added +2.44 logits toward the tuned token after tuned upstream state against +0.76 after base state, family-balanced interaction +1.680 over five pairs. | Controls on the position itself: random later disagreements (56% of the effect), the future pair scored early (3%), native histories, an 8-token continuation, and an exact self-patch check. | adoption B1: the deciding row is the first divergence, S's first wrong answer byte (SPEC C51); B2 (with Meng): the forced first divergence read, Y37; B6: the first content-bearing disagreement if more than 10% of deciding bytes are not letters; M1: a random later divergence as the comparison, through the instruments' `offset=`, round 3 | Share of the top 20 copy-effect neurons shared between the first departure and a random later departure on the same 50 items, and C on `dev` of two patches built from each list at the same N. |
| Liu et al., "What do Language Models Learn and When?", arXiv 2604.08510, https://arxiv.org/abs/2604.08510, 9 Apr 2026 [full] | Across about 20 checkpoints of nine models, copying emerged first and string operations next; function-vector similarity predicted held-out task trajectories (R² .68 to .84). | Predicts transfer between tasks from task representations. | M5: function vectors of the 12 tasks in F as a predictor of transfer between tasks, round 4 | Spearman across task pairs between F's function-vector cosine and the G on task j of a patch built from task i only. |
| Meng et al., "Sparse but Critical", arXiv 2603.22446, https://arxiv.org/abs/2603.22446, 23 Mar 2026, ICLR 2026 [main body] | More than 83% of positions of RL outputs showed near-zero JS divergence from the base model; drawing the RL model's token at high-divergence positions in base generations took AIME24 from 8.23 to over 25 with 3.86% of tokens (Qwen2.5-32B, SimpleRL). | A decoding-time test of how many donor tokens carry the gain. | adoption B2: the forced first divergence read (S's first, first two and first three wrong bytes forced to the gold byte, then free; items completed counted), Y37 | Share of S-wrong F-right items S finishes correctly after one substituted byte. Near 100% says the first departure carries the item; near 0% says a patch must act at several positions. |
| Yang et al., "Word Recovery", arXiv 2603.10771, https://arxiv.org/abs/2603.10771, March 2026 by its arXiv number [full] | Split inputs into single characters and read each character position with a logit lens: the word's token was recovered at a maximum of 57.7 to 96.8 across three instruct models (Table 1), and removing the recovered token's direction from early layers hurt multiple-choice accuracy, from late layers little. | Reads, layer by layer, whether a model rebuilds a word's identity from its characters, and tests the read by removing that direction and by masking attention among one word's characters. | M4: the word-recovery read at the edited word's last position, S against F, round 3 | Share of S-wrong F-right items where F's body recovers the edited word's token by body layer 8 and S's does not, against the same share on items both get right. |
| Hou, Hu, Zhang, SubTokenTest, arXiv 2601.09089, https://arxiv.org/abs/2601.09089, January 2026 by its arXiv number [main body] | Ten tasks over six abilities (spelling, inverse spelling, counting, indexing, substitution, token length); a linear probe for the bag-of-characters count at the last token of Qwen-2.5-7B-Instruct rose over the first 2 to 3 layers, then plateaued, against about 0.16 macro F1 with shuffled labels. | Probes sub-token abilities layer by layer on a benchmark of character tasks; no causal test. | noted (nothing beyond adoption L6, the per-layer probe for the third letter) |  |
| Mukherjee et al., "RL Finetunes Small Subnetworks", arXiv 2505.11711, https://arxiv.org/abs/2505.11711, v2 18 Dec 2025 [full] | 68.5% to 96.0% of entries unchanged within 1e-5 after RL against 6% to 15% after SFT; training only the changed entries matched full training. | Counts unchanged entries of the delta. | adoption B7: per tensor, the count of entries of Δ with \|Δ\| ≤ 1e-5 and the count bit-equal, one line in stage A | Share of unchanged MLP entries of Δ; above 50% adds "all changed entries" to A7 at the same N. |
| Fang et al., NeuroMerging, arXiv 2503.05320, https://arxiv.org/abs/2503.05320, v4 10 Sep 2025 [main body] | The orthogonal part of each neuron's delta kept T5-Large at 58.8 (fine-tuned 58.7); the parallel part alone gave 51.9. | Splits a neuron's delta into a scale and a direction change. | M2: the copy of the parallel part and of the orthogonal part of Δ(n) separately on the 300 top copy-effect neurons, against A4's fit; two entries with no fit, stage B | C on `dev` of S plus the parallel parts of the 300 top copy-effect neurons, against A4's fit on the same 300. |
| Mondorf, Wold, Plank, "Circuit Compositions", arXiv 2410.01434, https://arxiv.org/abs/2410.01434, v3 23 Jun 2025 [main body] | Found circuits for ten string-edit operations in a 58M seq2seq model; the copy circuit's faithfulness on swap was 0.64 over all output tokens and 0.01 on the tokens where the outputs differ. | Reads scores only where outputs differ. | M3: KL(F ‖ θ) on the edited positions against the copied positions, for the best patch and a random patch of the same N, round 3 | KL(F ‖ θ) on edited positions against copied positions, for the best patch and a random patch of the same N. |
| Yang et al., "The Mirage of Model Editing", arXiv 2502.11177, https://arxiv.org/abs/2502.11177, v5 31 May 2025, ACL 2025 [main body] | Showed that teacher-forced scoring and stopping at the gold length overstate edited models: FT-M 1.000 at gold length against 0.202 with a natural stop (Llama-3-8B, Table 6). | Scores edits with a natural stop. | adoption B5: `decode_strict` printed beside `decode` for every entry in every table, and the share of an entry's correct items whose next bytes stop (stop class or closing quote) against the same share for F | For S, F and each committed patch, the share of correct items whose next bytes stop, against the same share for F; a patch below F on it is writing gold bytes without the skill's stop. |
| Deiseroth et al., "Divergent Token Metrics", arXiv 2311.01544, https://arxiv.org/abs/2311.01544, v3 3 Apr 2024 [full] | Fed the base model's greedy completion to a compressed model in one forward pass and scored the first index where its argmax differs (FDT) and the count of such indices (SDT); FDT told pruned-lowest from random pruning where perplexity did not (Fig. 2). | Counts every teacher-forced departure, not only the first. | adoption B3: per item, the count of answer positions where S's teacher-forced argmax differs from gold (SDT), in B2's read; and B1, the first divergent token as the deciding row | Share of S-wrong F-right items with SDT = 1; and C on `check` of one patch on the SDT = 1 items against the SDT > 1 items. |
| Lin et al., "The Unlocking Spell on Base LLMs", arXiv 2312.01552, https://arxiv.org/abs/2312.01552, 2023 [main body] | Teacher-forced the base model on the aligned model's greedy output: 77.7% of tokens rank 1, shifted tokens are mostly stylistic and early. | Classifies every divergent position by token type. | adoption B6: the deciding byte's class per item (letter, space, quote, stop, other) and its share that is not a letter; above 10% the rule is revisited with Zhou's first content-bearing disagreement | Share of first departures on Bolmo that are quote, space or eos bytes; above 10% means the rule needs Zhou's "first content-bearing" variant. |
| XLRA, *weight-space-coding* README, https://github.com/XLRA/weight-space-coding, training phase from 2026-11-07 [full] | Claude Opus 5.5 at maximum effort edited Qwen3.5-0.8B neurons and attention rows for code with no gradients; the kept edit (three layer-23 neurons, 9,216 weights, on earlier edits) took MATH-500 from 6.8% to 56.9%, and the README says the edits "unlock what the model can already do". | Paired every edit against its parent with SE on held-out suites; found the agent's own practice checks overstated held-out gains (IFEval +18 on its prompts, +2.9 held out); found one bf16 rounding step in an untouched tensor changed every answer and moved a suite by up to about 5 points. | adoption A1: the one-ulp read, first of stage A (SPEC §8, Y26) | Count of `check` items whose `decode` output changes, and C on `check`, for S against S with one F32 ulp added to each entry of `model.norm`; and, per committed editor patch, G on `dev` against G on `check`. |
| Liu, Yang, "Computation, not weight access: large language models as auditors of clinical prediction networks", arXiv 2611.07847, https://arxiv.org/abs/2611.07847, 5 Nov 2026 [full] | GPT-6 Astra audited tanh MLPs of 105 to 38,401 weights with planted rules; with a calculator it found the rule in 29 of 29 runs, the prediction-only arm matched the weight-visible arm (R² 0.92 to 0.98), and in repair a scripted fix of 29 of 209 parameters (1.51 in the subgroup, 0.13 elsewhere) beat Astra (1.48, 0.21 elsewhere) and gradient fine-tuning (1.20, 207 parameters). | An arm with prediction access only, at the same tool budget, beside the weight-access arm; a function-preserving permutation of hidden units as a reading control. | adoption L3: the reads-blocked arm, round 5 | G on `check` at S50 for one editor run with tensor reads blocked (forward passes and `decode` only) against one run with tensor reads, same P0 and allotment. |
| Ahmed, "Can an LLM Actually Reason and Program about Neural Network's Weights or is it just memorization on steroids?", arXiv 2611.08070, https://arxiv.org/abs/2611.08070, 5 Nov 2026 [full] | Gave Claude Opus 5.5 the raw weights of 125k-parameter CNNs with no tools; it named CIFAR-10 at 90 to 92% confidence, but after the output labels were permuted every class pair it read was wrong, and it did not notice shuffled weights (accuracy 7.78%). | Label permutation as the check that a reading uses the weights rather than dataset priors. Editing was not tested. | adoption A12: reader control with neuron identities shuffled | Share of the 50 top-‖Δ(n)‖ neurons the reader run labels skill-adjacent, with the true neuron map against the same map with neuron identities shuffled among the 400 mapped neurons. |
| vayllon301, *weight-edit-elicitation* README, https://github.com/vayllon301/weight-edit-elicitation, about 5 Nov 2026 [full] | Claude Opus 5.5 with 50 forward passes and no gradients edited a password-locked Gemma 3 1B IT (GSM8K 21.7% locked, 59.3% with the password); recovery of the gap ranged from 0.5% to 90.2% over four runs, and an honest control with nothing hidden gained 3.0 points. | A model whose capability is known to be present but hidden, plus a control with nothing hidden; repeat runs at one budget; baselines of few-shot (6.1), replay of the Exp 8 recipe (5.4) and fine-tuning on 16 solutions (13.9). | adoption A9: two editor runs with identical goal text, P0 and allotment, round 3 | G on `check` of two editor runs with identical goal text, P0 and allotment; their difference against the paired SE. |
| MaceTenth (Moyal), *weight-space-programming-replication* README, https://github.com/MaceTenth/weight-space-programming-replication, Nov 2026 [full] | Opus 5.5 wrote a GPT-2 fact (7,684 weights, 6 of 7 unseen paraphrases, 0 of 6 neighbours changed) by ridge regression, SVD and linear solves; on a Qwen2.5-1.5B web-agent repair, LoRA (18M) solved 48 of 48 held-out tasks in 8 min against 46 for the Opus edit (572,941 weights) in 110 min at about $12. | Wall time and dollars beside weights changed and held-out score for every method; full fine-tuning on the fact taught 4 of 7 and changed 4 of 6 neighbours. | adoption A14: wall-clock seconds and dollars on every entry | Wall-clock hours and dollars to the first patch with G ≥ 0.5·gap on `check`, for the best class `L` entry against the best class `N` `lowrank` entry. |
| mfaseehuddin, *wsp* README, https://github.com/mfaseehuddin/wsp, Nov 2026 [full] | A harness for Claude Code or Codex to explain, write or graft weights under forward-pass budgets, with hidden tests scored by an independent agent; written tiny networks reached 97% (help-desk transformer, 8.6k parameters) and 64 to 83% (tool chatbot); an exact adder written into Qwen2.5-0.5B by adding neurons, heads and layers has results pending (unedited 27.4%). [2026-11-09: results committed on 2026-11-07, 27.4% to 100% on 960 hidden problems; see the wsp Track A row above, research pass 2 §2.] | An explanation audit, in which a fresh agent must extend the model from the builder's documentation alone; edits that add new units instead of changing existing ones. | adoption L1: the explanation audit, round 5 | G on `check` of a patch rebuilt by a second editor from the first editor's per-neuron reasons alone, with no patch file, against G on `check` of the original patch at the same N. |
| Grant, Byun et al. (Goodfire), "Shaping and Monitoring Models Through Their Internal Representations", https://www.goodfire.com/research/mechanistic-shaping, 5 Nov 2026 [post, full] | Added a training-loss penalty on how much the output relies on, or expresses, a concept direction; on Qwen3.5-9B Countdown RL it kept honest solving at 96 to 98% where standard RL cheated, and on OLMo-3-7B DPO it held sycophancy near the starting model. | nothing applies | noted | |
| Moëll, *handnet* README, https://github.com/BirgerMoell/handnet, 4 Nov 2026 [full] | Claude Fable 5.1 wrote network weights by reasoning, checked against data but never fitted: SST-2 78.6% with zero labels, MNIST 55.4% blind and 79.4% after two revisions, small transformers 100% on addition with carry, Dyck-1 and copying; it worked for nameable features and lost on pixel statistics. | A blind write scored once on held-out data, then bounded revisions with the labels looked at reported per revision, then trained baselines at matched label counts. | adoption L2: the blind-first read, rounds 3 to 5 | G on `check` of each editor's first commit, made before its first `dev` scoring, against its final commit, paired on the same `check` items. |
| Ruscio, Thompson, "The Geometry of Learning: Read-Write Asymmetry Across Training" (v1 "Where Pretraining writes and Alignment reads"), arXiv 2605.16600v2, https://arxiv.org/abs/2605.16600, 27 Oct 2026 [main body] | Across 14 base-to-aligned pairs from Llama 3, OLMo 2, Qwen2.5 and Mistral, query and key deltas were enriched in the principal subspace of layer inputs (relative subspace fraction 2.08 against 1 for random), MLP gate-projection and up-projection matrices less so (1.36), and down and output matrices near random relative to the unembedding subspace (1.10); LoRA on read, write or internal matrices gave 0.205 to 0.250 nats. | Locates the delta relative to activation and unembedding subspaces against a random-orientation reference; gate-projection exceeded up-projection in input enrichment in 10 of 12 comparisons. | adoption A6: the gate-row ablation beside R1 (Y29) | Relative subspace fraction of Δ for gate-projection rows, up-projection rows and down-projection columns (input subspace: top principal directions of S's layer inputs on D_c; prediction subspace: top 50 right singular vectors of S's `lm_head`), against 1. |
| Evidence Press, "Are Neural Networks Already Clean?", https://evidencepress.org/articles/neural-networks-already-clean/, 20 Oct 2026 [full] | Audited a fixed random 50 neurons per model from Goodfire's 1,000-report gallery without running a model: 86 of 100 dense-model signs and 83 of 100 expert-model signs read as one idea or one idea with branches, by AI-written labels with no human validation; 355 of 500 dense-model gallery neurons sit in the second half of the network. | Treats the gallery as a non-uniform sample and proposes drawing neuron signs uniformly from all neurons with unresolved cases counted; reports a replication in which removing the strongest 3.2% of activations raised TinyStories loss by 2.030 and the weakest 75% by 0.037. | adoption A12: job-line comparison drawn uniformly from all 131,072 body neurons, unresolved counted | Share of neurons the reader run assigns one job, for the 300 top-‖Δ(n)‖ neurons against 300 neurons drawn uniformly from the 131,072, unresolved counted as unresolved. |
| Wang, Luo, Zhang, Wu, "Byte Language Models: Scaling, Emergent Abstractions, and Information Allocation", arXiv 2610.05978, https://arxiv.org/abs/2610.05978, 5 Oct 2026 [main body] | Trained flat byte transformers of 200M to 3B against subword models; byte models scored 99.19 against 69.89 on CUTE at 200M, and restricting layers 21 to 27 of 28 to local representations kept scores near baseline. | nothing applies | noted | |
| Nutter, Roytburg, Dumas, Ou, Feng, "Pre-training interventions, ex post facto: Grafting model beliefs across checkpoints", arXiv 2610.00767, https://arxiv.org/abs/2610.00767, 30 Sep 2026 [main body] | Trained a LoRA or full-weight update on the base checkpoint and added it to the post-trained checkpoint; in full-weight mid-training the graft kept GSM8K at 65% where training the post-trained model directly fell to 3% (control 82%), and on OLMo-3-32B only an adapter fitted before instruction tuning kept decisiveness at the untouched level. | Fits the update on one checkpoint of a lineage, applies it to another, and measures what the receiving checkpoint retains. | noted | C on `check` of O plus the body tensors of the best patch fitted on S, against C on `check` of O plus a patch fitted on O at the same N. |
| Oskin, "Through the Looking Glass: Directly Reading and Writing Transformers", arXiv 2609.10210, https://arxiv.org/abs/2609.10210, Sep 2026 [Sections 1 to 5.2] | Read GPT-2-small-shaped models from their own weights and activations with no fitting (eight components reproduced a prediction; eight random never did in 115), and installed a new association into the feed-forward unit with the smallest corpus activation, key from the subject's token row and value from the target's readout direction, moving the target from rank 578 to 1 for 0.008 nats of held-out loss. | Places writes by a measured curve: a write before layer 2 kept 0.11 of its direction at the readout, writes before layer 11 kept 0.33 to 0.81; reaching the top ten cost 0.0016 nats against 0.068 for a closed-form rank-one update. | adoption L4: the spare-unit write, round 4 | C on `dev` and loss on D_o after the same masked fit on the 16 neurons of body layers 12 to 15 with the lowest mean \|activation\| on D_o, against 16 top-‖Δ(n)‖ neurons, N = 16·3H each. |
| Wang, "Block-Level Weight-Space Structure Persists Under Post-Training", arXiv 2609.26147, https://arxiv.org/abs/2609.26147, 23 Aug 2026 [full] | Compared eight base-to-instruct pairs of 0.5B to 8B: every tensor changed, block cosine stayed above 0.99, relative Frobenius distance per block was 0.006 to 0.156, depth predicted divergence better than gradient norm, and the delta was full rank at 0.05 relative error. | Per-layer relative Frobenius distance and per-block interpolation loss barriers between the two checkpoints, with a neuron-permutation control. | adoption A16: the layer-correlation line | Spearman correlation across the 16 body layers between ‖Δ‖/‖S‖ per layer and the layer map's single-layer G on `dev`. |
| Wang et al., "Mechanist: AI as a Scientific Instrument for Discovering the Mechanisms of Intelligence", arXiv 2608.12036, https://arxiv.org/abs/2608.12036, v1 12 Aug 2026 [main body] | A Claude Opus 4.7 multi-agent system (hypothesis, experiment, verification and iteration agents, with GPT-5.4 review) using a graph of about 13,000 mechanism studies and 32 methods; amplifying belief heads at inference raised belief QA by 15.3 points on Pythia-410M against 1.6 for a prompt hint, with a 1.4% break rate. | A method library with documented failure modes, a second-model review of each iteration, and a break rate (share of previously correct answers broken). | adoption A8: break rate on every entry | Share of `check` items correct under S and wrong under θ for the current best patch, against the same share for a patch on random neurons of the same count. |
| Subramanian, Akinfaderin, Sehwag, "Super Weights in LLMs and the Failure of Selective Training", arXiv 2607.08733, https://arxiv.org/abs/2607.08733, 9 Jul 2026 [main body] | On OLMo-1B and OLMo-7B, training only the top-k magnitude coordinates (mostly in down_proj) collapsed ARC-Easy to about 25% at every k from 100 to 8,192, while 4,096 random down_proj coordinates rose to 64.18 against a 60.65 baseline (one seed); LoRA reached 66.88. | Tests which coordinates a support holds, not only its size, with an equal-count random support that excludes outlier coordinates. | adoption A15: count of S's 100 largest-magnitude entries in every support | G on `dev` of a masked fit on the 4,096 largest-\|S\| down-projection entries against 4,096 random down-projection entries; and the number of S's 100 largest-magnitude entries inside each class `N` support at S50. |
| Bushnaq (Goodfire), "Exploration: fine-tuning with parameter decomposition", LessWrong, https://www.lesswrong.com/posts/ieoWstubDQWLrMnhH, 25 Jun 2026 [full] | On a 67M Pile model, trained only scalar masks on existing rank-one subcomponents; inverting one German-labelled subcomponent (1 parameter) took German to chance with under 0.10 nats rise in English loss from about 4 German tokens, against about 32 for rank-1 and rank-4 LoRA (55k, 221k parameters); Claude Opus 4.8 agents ran the work; Italian was also hit. | One learned scalar per interpretable unit as the whole fine-tune; the author states it can amplify, suppress or invert existing circuits and "can't really learn anything new". | adoption A4: the per-neuron scaling fit, stage A (Y27) | G on `dev` of a fit that learns one multiplier per neuron output column on the 300 top-‖Δ(n)‖ neurons (300 learned numbers; N = 300·H under §3.2), both signs allowed, against the same fit on 300 random neurons. |
| Khan, Kohli, Yao, Sun, Yao, "Can Language Model Agents be Helpful Circuit Explainers in Mechanistic Interpretability?", arXiv 2606.24026, https://arxiv.org/abs/2606.24026, 23 Jun 2026 [main body] | An observe, hypothesize and validate agent with ablation and activation-patching tools explained 163 components of 84 semi-synthetic circuits (Tracr programs retrained with SIIT); role-tag accuracy was 0.79 (Claude Sonnet 4.6), 0.76 (Gemini 3.1 Pro), 0.74 (GPT-5.4) and 0.67 (Qwen-3-Coder), and failures were execution errors and incomplete validation. | Scores agent explanations against ground truth on many circuits; on a real Llama-3-8B addition circuit Claude got 8 of 10 components right. | adoption A11: R1 scores the precision and recall of the editor's named neurons | In R1, precision and recall of the neurons named in the editor's reasons against the neurons of the planted defect. |
| Vigouroux, Sharkey, "Targeted Recovery of Weight-Space Mechanisms From Neural Networks", arXiv 2607.13047, https://arxiv.org/abs/2607.13047, page dated 19 Jun 2026 [full] | Decomposed only the rank-one weight subcomponents active on chosen target inputs, with a full-rank remainder for the rest, at about 7% of the FLOPs of a full decomposition; swapping the output directions of two subcomponent pairs in a 12-block Pile model swapped "np" and "pd" completions with small effects on other text. | Units are rank-one directions in weight space (a read vector and a write vector) found from the target data, not neurons. | noted | Accuracy against stored numbers for `lowrank` r = 1 patches from the top singular pair of Δ in each down-projection matrix, against single-neuron copies from F, read at equal N. |
| Ji, Chen, Cai, Wang, Zhang, Chua, "Tiny Brains, Giant Impact: Uncovering the Keystone Neurons of LLM with Just a Few Prompts", arXiv 2605.24846v2, https://arxiv.org/abs/2605.24846, 27 May 2026 [full] | Found under 0.2% of neurons that stay highly active across four prompts (30 of 1,245,184 in Llama-3.1-8B); zeroing them took MMLU, MATH500, MGSM and EvalPlus to 0 while random neurons of the same count changed little; fine-tuning only them beat full fine-tuning on two Llama models, with no random-subset fine-tune. | Identifies neurons whose removal collapses the model, which an equal-count random comparison set can include or miss by chance. | adoption A13: the keystone count | C on `dev` and loss on D_o for S with its keystone neurons zeroed (top mean \|activation\| on one prompt per task family, intersected) against as many random neurons zeroed; and the count of keystone neurons inside each random-neuron set used for H1. |
| Bushnaq, Braun, Clive-Griffin, Bussmann, Hu, Ivanitskiy, Linsefors, Sharkey, "Interpreting Language Model Parameters", arXiv 2610.20748, https://arxiv.org/abs/2610.20748, Goodfire post 5 May 2026 [to character 300,000 of 333,217] | Decomposed a 67M, 4-layer Pile model into 38,912 rank-one subcomponents (9,972 alive, about 205 active per token) and hand-edited one layer-2 MLP subcomponent's write vector so emoticon starts predict "o"; LoRA on 10 examples beat the hand edit on nearby-token KL, and on 947 examples beat it on nearby and global KL. | Measures off-target change separately on the 20 tokens around the edited positions and on all other tokens. | adoption A8: KL(S ‖ θ) at `dev` prompt positions beside the loss on D_o | KL(S ‖ θ) at the context positions of `dev` prompts against KL(S ‖ θ) on D_o, for the current best patch and for a random-neuron patch of the same N. |
| Marin-Llobet, Ferrando et al., "Automated Interpretability and Feature Discovery in Language Models with Agents", arXiv 2605.01555, https://arxiv.org/abs/2605.01555, 2 May 2026 [main body] | A supervisor with explainer and finder agents refined each explanation using 12 generated positive and 12 matched negative prompts on seven metrics; refined explanations ranked first on 63.5% (GPT-4o mini), 79.2% (Gemini 2.5 Pro) and 83.3% (Claude 4 Sonnet) of features against one-shot labels, and the finder recovered string-closing neurons from a manual analysis of a weight-sparse transformer. | Tests each neuron explanation on generated near-miss prompts before accepting it. | adoption L7: the near-miss test of job lines, round 3 | Detection F1 on 24 generated held-out contexts (12 predicted to fire above the neuron's 99th percentile on D_c and D_o, 12 matched near misses), one-shot reader labels against refined labels, on the 50 top-‖Δ(n)‖ neurons. |
| Sun, Zhang, Qin, Dai, Tian, "Weight Patching: Toward Source-Level Mechanistic Localization in LLMs", arXiv 2604.13694, https://arxiv.org/abs/2604.13694, 15 Apr 2026 [full] | Copied single neurons (gate-projection row, up-projection row and down-projection column together) and heads (query and output slices) from instruct into base Llama-3.2-3B, 3.1-8B and 2-13B under a fixed input, scored by recovery of an instruction-following direction with a first-order screen; weight- and activation-patching top-20 rankings overlapped 0.34 to 0.37, shallow weight-ranked neurons both broke and restored the behaviour, and localization from the down projection alone was markedly weaker than from the gate and up projections. | Ranks neurons by the effect of copying F's weights for that one neuron (exact or first-order), not by the size of the change; reports larger weight drift in MLP than in attention, most of it in gate-related components. | adoptions A2 (the copy-effect map and `copy_effect`, Y30) and A6 | Accuracy against neurons kept with neurons ranked by the first-order score ⟨∇ loss at S on `dev`, Δ(n)⟩ against ranked by ‖Δ(n)‖, at 10⁵, 10⁶ and 10⁷ stored numbers. |
| Haklay, Prakash, Pandey, Torralba, Mueller, Andreas, Rott Shaham, Belinkov, "Pitfalls in Evaluating Interpretability Agents", arXiv 2603.20101, https://arxiv.org/abs/2603.20101, 20 Mar 2026 [main body] | Ran a Claude Opus 4.1 circuit-analysis agent (6,382 tool calls) on six published circuits; it was competitive with the papers but not consistently better than a one-shot reading, recalled the IOI heads with no experiments, and held its results until tool outputs were mixed with more than 70% noise. | Probes whether conclusions come from the evidence (recall with no tools, noise-mixed tool outputs) and proposes an intrinsic swap-based score. | adoption A12: reader control with contexts mixed 70% with random neurons' contexts | Share of the 50 top-‖Δ(n)‖ neurons the reader run labels skill-adjacent, with clean neuron-map contexts against contexts mixed 70% with contexts from random neurons. |
| Goel, Kim, Shavit, Wang, "Learning to Interpret Weight Differences in Language Models", arXiv 2510.05092v4, https://arxiv.org/abs/2510.05092, 21 Mar 2026, ICLR 2026 [main body] | Trained a LoRA adapter on thousands of labelled synthetic LoRA fine-tunes so a fine-tuned model describes its own weight change; it scored 4.76 of 5 on hidden-topic diffs against at most 2.31 for 20-question probing, degraded on full-parameter diffs for Qwen3-4B, and recovered 0 of 100 trigger codes. | nothing applies | noted | |
| Sheshadri, Ewart, Fronsdal, Gupta, Bowman, Price, Marks, Wang, "AuditBench", https://alignment.anthropic.com/2026/auditbench, 10 Mar 2026 [full] | A Claude Agent SDK investigator audited 56 models with 14 implanted hidden behaviours under 13 tool sets, 16 runs each; scaffolded black-box tools passed 50% against a 37% default, white-box tools helped mainly on easier targets, and agents called effective tools only 5 to 10 times before returning to conversation. | Measures how often the agent uses each tool and separates a tool's standalone accuracy from the agent's use of it. | adoption A10: the tool-use record per editor run | Per editor run, the number of `top_contexts` calls and the share of patch neurons whose map entry was read before the commit, against G on `check`. |
| Minder, Dumas, Slocum, Casademunt, Holmes, West, Nanda, "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences", arXiv 2510.13900v3, https://arxiv.org/abs/2510.13900, 4 Mar 2026 [main body] | Took the mean activation difference between fine-tuned and base models over the first 5 tokens of 10,000 pretraining texts at the middle layer; a GPT-5 agent with this read named the broad fine-tuning objective for 91% of 33 organisms against 39% for a black-box agent with 50 interactions; chat-style fine-tuning left minimal traces. | Reads F − S as an activation difference on ordinary text and tests it by steering. | adoption A5: the direction read, stage A (Y31) | C on `dev` of S with the mean F − S residual difference (body layer 8, first 5 positions of 10,000 D_o documents) added at every position, against S with a norm-matched random direction added. |
| Arora, Wu, Steinhardt, Schwettmann (Transluce), "Language Model Circuits Are Sparse in the Neuron Basis", https://transluce.org/neuron-circuits, 20 Nov 2025 [full] | Built circuits from MLP activations with RelP, a one-backward-pass attribution; about 200 neurons gave near-complete faithfulness and completeness on subject-verb agreement in Llama 3.1 8B, and steering one neuron flipped capital answers to state answers in most of 50 prompts. | Selects a circuit's neurons by attribution from the output on task items. | adoption L5: the attribution-chosen circuit, round 3 | C on `dev` of S with F's weights copied for F's 200 top RelP-attributed neurons (attributed on `dev` answers), against S with F's weights copied for the 200 top-‖Δ(n)‖ neurons, same N. |
| Nief, Reber, Richardson, Holtzman, "Multiple Streams of Knowledge Retrieval: Enriching and Recalling in Transformers" (v1 "Dynamic Weight Grafting"), arXiv 2506.20746v2, https://arxiv.org/abs/2506.20746, 10 Nov 2025, ICLR 2026 [main body] | Ran fine-tuned weights only at chosen token positions and components of the pretrained model, on fictional relation facts; first-entity plus last-token positions nearly recovered fine-tuned top-5 accuracy, the complement gave near zero, and recall used final-layer attention output and MLPs. | A position-dependent graft: the donor's weights act at some positions and the recipient's at the others. | adoption A3: the position-dependent graft, stage A (Y28) | C on `dev` of S running F's body weights only at body positions inside the answer span, against only at positions inside the instruction text. |
| Hiraoka, Inui, "Spelling-out is not Straightforward: LLMs' Capability of Tokenization from Token to Characters", arXiv 2506.10641, https://arxiv.org/abs/2506.10641, 12 Jun 2025 [full] | Probed four ~7B token models layer by layer; letters after the first were poorly decodable from embeddings and became decodable at a middle "breakthrough" layer (about 0.45 depth in LLaMA3-8B); ablating the top 100 character neurons per position cut spelling more for positions 3 and later, with no random comparison. | Per-layer probes for the k-th character. | adoption L6: the per-layer probe for the third letter, round 3 | Per-layer linear-probe accuracy for the third letter of fresh words at the word's last body position, in S against F. |
| Bandarkar et al., "Layer Swapping for Zero-Shot Cross-Lingual Transfer in Large Language Models", arXiv 2410.01335v2, https://arxiv.org/abs/2410.01335, 4 Mar 2025, ICLR 2025 [full] | Swapped the bottom 5 and top 2 of 32 layers of a language expert into a math expert fine-tuned from the same Llama 3.1 8B, beating both experts and model soups on MGSM in Swahili and Telugu; magnitude sparsification of the deltas failed unless more than 70 to 80% of parameters were kept, and the math expert's bottom 16 layers barely changed. | Composes layers from two fine-tunes of one base, and reports that per-entry magnitude selection of a fine-tuning delta needed most entries. | adoption A7: stage B's comparison set | C on `dev` of S plus the top x% entries of Δ by \|Δ\|, x = 10, 30 and 80, against S plus whole neurons ranked by ‖Δ(n)‖ at the same N. |
| He, Hu, Lin, Zhang, Zhao, "Localize-and-Stitch: Efficient Model Merging via Sparse Task Arithmetic", arXiv 2408.13656v2, https://arxiv.org/abs/2408.13656, 7 Jan 2025 [main body] | Learned a 1% binary mask over each task vector with an L1-relaxed loss from 8 to 64 examples; grafting the masked region onto the pretrained model recovered 0.991 (RoBERTa), 0.989 (ViT-B/32) and 0.953 (GPT2-XL, surrogate data) of fine-tuned accuracy, and the dataless top-k magnitude variant needed 5 to 10% regions. | Learns which entries of the delta to keep from a few labelled items instead of ranking by magnitude. | adoption A7: stage B's learned mask | G on `dev` of S plus Δ under a 1% mask learned from 64 items built from `train_words`, against S plus the top-1% \|Δ\| entries. |
| Panigrahi, Saunshi, Zhao, Arora, "Task-Specific Skill Localization in Fine-tuned Language Models", arXiv 2302.06600v2, https://arxiv.org/abs/2302.06600, 2 Jul 2023, ICML 2023 [main body] | Learned a mask over the fine-tuning delta and copied those fine-tuned values onto the pretrained model; at most 0.01% of parameters kept at least 95% of fine-tuned accuracy on 13 RoBERTa-base tasks, learned regions beat top-magnitude and random regions (random SST-2 77.8 against 92.4), and single-task AdamW fine-tunes did not localize without an ℓ1 penalty on movement. | A learned support over Δ, and the finding that AdamW fine-tunes without an ℓ1 penalty were not sparse. | adoption A7: stage B's learned mask | G on `dev` of S plus Δ on a learned mask of 10⁵ entries, against S plus Δ on the top 10⁵ \|Δ\| entries and on 10⁵ random entries. |

## Terms the field uses

From research pass 1 (`research_pass_2026-11-08.md` §4): terms the field uses that the study's documents did not, with the paper that uses each. The next pass searches under these names as well as ours (`MISSION.md` item 9).

- weight patching; first-order weight attribution; source carrier; vector anchor: Sun et al., 2604.13694.
- dynamic weight grafting; enrichment pathway and recall pathway: Nief et al., 2506.20746.
- model grafting; skill localization: Panigrahi et al., 2302.06600.
- Localize-and-Stitch; dataless localization: He et al., 2408.13656.
- transition zones (in layer swapping): Bandarkar et al., 2410.01335.
- keystone neurons: Ji et al., 2605.24846.
- super weights; selective training: Subramanian et al., 2607.08733.
- model diffing; Activation Difference Lens; model organism: Minder et al., 2510.13900.
- Diff Interpretation Tuning; WeightDiffQA: Goel et al., 2510.05092.
- parameter decomposition; rank-one subcomponent; causal importance; VPD: Bushnaq et al., 2610.20748.
- targeted parameter decomposition (tPD): Vigouroux and Sharkey, 2607.13047.
- relative subspace fraction; read pathway, write pathway, internal reads: Ruscio and Thompson, 2605.16600.
- serve strength (scale of a grafted update): Nutter et al., 2610.00767.
- granularity gap: Wang, 2609.26147.
- RelP; faithfulness and completeness of a neuron circuit: Arora et al., Transluce.
- tool-to-agent gap; scaffolded black-box tools; activation oracles: Sheshadri et al., AuditBench.
- swap-invariance score: Haklay et al., 2603.20101.
- AgenticInterpBench; InterpBench; SIIT: Khan et al., 2606.24026.
- breakthrough layer: Hiraoka and Inui, 2506.10641.
- password-locked model; capability elicitation: vayllon301 README, after Greenblatt et al. 2024.
- explanation audit; inert capacity: mfaseehuddin/wsp README.
- break rate; mechanism-guided intervention: Wang et al., 2608.12036.
- spare unit; layer-native token row: Oskin, 2609.10210.
- reliance shaping; expression shaping: Goodfire, 5 Nov 2026.
- detection F1; fuzzing F1 (explanation scores): Marin-Llobet et al., 2605.01555.

From research pass 2 (`research_pass_2026-11-09.md` §4), added 2026-11-09:

- first divergent token (FDT; our j*); share of divergent tokens (SDT): Deiseroth et al., 2311.01544.
- first divergence; first-divergence cross-patching; upstream-dependence interaction; raw-shared and native histories; first
  content-bearing disagreement; constrained continuation: Zhou, 2605.07284.
- first divergence step; top-two logit margin; exact agreement rate; semantic agreement rate: Du et al., 2609.26621.
- token distribution shift; base rank; unshifted, marginal and shifted positions: Lin et al., 2312.01552.
- shallow safety alignment: Qi et al., 2406.05946.
- cross-sampling: Meng et al., 2603.22446.
- context-sensitive token identification (CTI); contextual cues imputation (CCI); P-CXMI; contrastive attribution; foil: Sarti et
  al., 2310.01188, and Inseq.
- next-token patching; joint-token patching: Sun, 2505.24731.
- position-aware edge attribution patching (PEAP); dataset schema: Haklay et al., 2502.04577.
- teacher-forced against autoregressive evaluation; target length truncation; WILD: Yang et al., 2502.11177.
- divergence point; branch comparison; memorization decision: Lasy et al., 2506.21588.
- differing-token faithfulness: Mondorf et al., 2410.01434.
- bionic circuits: mfaseehuddin/wsp README.
- proving ground; planted mechanism; decoy; self-repairing head: oumi-ai weights-lab.
- RL-induced update sparsity: Mukherjee et al., 2505.11711.
- neuronal task vector; parallel and orthogonal components: Fang et al., 2503.05320.
- word recovery: Yang et al., 2603.10771.
- implicit curriculum; function vectors; composition bottleneck: Liu et al., 2604.08510.

---

## 8. Weight-space programming

Read first: `studies/alwayson/sources/NOTE_2026-11-02_weightspace.md`. This section does not repeat it.

### 8.1 Changes to the post since 2 Nov

The live post (fetched 5 Nov) differs from the repo's 2 Nov copy in two lines (computed here by line diff).

- The opening claim was softened. Old: "well past what we'd expect from humans or conventional algorithms". New: "using a variety of recent tools and algorithms or even via direct weight editing ... which may extend beyond what we'd expect from humans or conventional algorithms".
- The logs paragraph now links the edited model and thanks Ahsen Khaliq of Hugging Face.
- No note on the page announces the first change. The wording "subtracted that direction" in the release README was not checked on the live page.

### 8.2 Replications

Three kinds of evidence must stay apart.

**Rebuild of the released edit, then scoring.** This tests the checkpoint, not the search.

| Who | Setting | Base | Edited | Source, level |
|---|---|---|---|---|
| Authors | MATH-500, thinking on, 32k | 7.9 | 48.1 | repo note |
| ML-Intern-lab (A. Khaliq) | same, 500 x 4 | 25-problem smoke only: 5.0 | 51.0, 31.6% cut | HF card, README |
| J. Coletti | same, 500 x 4 | 7.4, 93% cut | 50.2, 32% cut | HF card, README |
| J. Coletti | thinking off | 45.8, 32% cut | 43.6, 31% cut | HF card, README |
| OpenWSP calibration | same | not read | 50.6 | README |
| M. Khajavi | authors' `evaluate.py` | not read | 50.8 / 67.4 / 62.5 (MATH / GSM8K / IFEval) | README |
| K. Chalmers | GSM8K, 16k cap, 150 answers | 17.3, 87% looping | 63.3, 8% looping | README |
| Hammad-Anjum | 16k cap, 50 problems | 8 | 22, 76% cut | `conclusion.md`, README |

Coletti reports the edit costs 1.5-2 points with thinking off, significant only on MATH-500, and beats the base model's best
setting on all three benchmarks with thinking on. The rebuild is confirmed bit-exact by issue 4, KidIkaros and Hammad-Anjum.

**Controls.**
- Chalmers, random direction on the same 64 neurons: 26.7%, 73% looping, against 63.3% for the edit. Paired against that control the edit fixed 57 and broke 2. The control's own gain is p = 0.03, from one random direction.
- Chalmers, random direction across all neurons: 20%, 78% looping (one seed; base 14%).
- Hammad-Anjum, random edit of the same size and place: 8%, fixed 3, broke 3.
- tdotlab, same-size random direction: 4/40, matching baseline.

**Fresh editing searches.** This is the test of the method.

| Editor | Who | Target | Passes | Result |
|---|---|---|---|---|
| Astra | Authors | Qwen3.5-0.8B | 10 / 25 / 50 | MATH-500 12.3 / 14.1 / 48.1 |
| Astra | OpenWSP, same setup | same | 50 | 12.9 (authors' edit 50.6 in same stack); GSM8K, IFEval pending |
| Opus 5.5 | Khajavi | same | 10 / 25 / 50 | MATH-500 56.2 / 33.3 / 54.4; GSM8K 64.5 / 50.5 / 66.3; IFEval 55.5 / 36.2 / 50.4 |
| Claude Code, blind | Chalmers | same | table only | no working edit; 2/20 vs 1/20 |
| Claude, weight math | tdotlab | same | none in analysis; evals between rounds | 5/100 to 30/100 at 16k; 41/100 at 32k; held-out 1/60 to 17/60 |
| Claude, weight math | tdotlab | Qwen3.5-2B | same | 26/100 to 46/100 at 8k; held-out 15 to 27 of 60 |
| Scripts, no LLM | KidIkaros | Qwen3.5-0.8B | small | 15/18 closed thinking, 12/18 correct (n=18) |
| Opus 5.5 | "Zeng Jiajun" | Qwen3.5-4B | not established | two columns, 59 to 92-94 of 150, $1.03 (SECONDARY only; primary not found) |

Hammad-Anjum list the authors' own results file as one large fix in about seven runs, including runs the post does not show.
That count is theirs; the file itself was not read here.

Khajavi's Opus edits are different objects: zeroed attention heads, single-neuron scaling (layer 22 neuron 573), and component
scaling on eight line-opening words. Several kinds of edit stop the loop.

**Baseline.** Issue 4 reran the untouched model in a pre-registered design, 4 x 500.

| Arm | Setting | Accuracy, floor / decided | Hit limit |
|---|---|---|---|
| C1 | post's settings | 7.2 / 7.2 | 93.1% |
| C2 | card's thinking settings | 22.3 / 22.5 | 75.0% |
| C3 | card's non-thinking settings | 44.0 / 49.7 | 0.3% |

Its report concludes "mostly a settings effect" (report page, FULLTEXT). C4, the edited model under C2, is not on the page.
Beyond Math re-scored the released per-problem records. On its 24-task probe, EOS-before-cap rose 11/24 to 24/24 and strict
exact matches 4/16 to 6/16. Its reading: a completion signal, not established general non-math capability.

### 8.3 Critiques

- Honnibal (FULLTEXT): the raw-weight setting holds only for Experiments 1, 2 and 4, on 17K-172K weights. Language-model experiments use Python and, for Qwen, up to 50 batches. The two techniques belong in separate reports. The result is real but the framing implies a single capability. MinAtar beats PPO-500M only on Breakout.
- Goedecke (FULLTEXT via page summary): first-layer L2 norm heatmaps in about three lines of Python identify most games. The Qwen fix is standard steering or abliteration. Editing weights resembles patching a binary. Training remains the better method.
- akmaier.substack.com post (page summary): the edit "removes an obstacle". One run per budget, non-monotonic. No comparison with cheaper stopping methods. "Grafting circuits between architectures" is untested outlook.
- Issue 4 (FULLTEXT): the update is W minus 6 outer(u, mask times u^T W), so the loop component is reversed and amplified. 130,188 entries differ, not 131,072; 884 round back.
- Issue 8 (FULLTEXT): GSM8K and IFEval fall from 10 to 25 passes, which one loop direction does not predict. 33.1% of answers still hit the limit. Headline edits are single seed runs while PPO baselines are best of 3-10. The looping defect is in the model card, so "discovered" may be "recovered". Issue 8 asks for at least 5 sessions per result.
- Issue 5 (title and gist only): how much the human-supplied failure hypothesis drove Exp 8. Alex Zhang reportedly said an LLM-optimized prompt hinted at the looping (aggregator, SECONDARY).
- Hammad-Anjum (FULLTEXT): "7.9 to 48.1 compares against the broken mode only". Their code notes show unedited scores of 50.8 and 55.5 on practice problems. Luna, Haiku and mostly Sonnet failed at writing networks.
- Keruac thread, Reddit critique: SNIPPET only. No retraction or correction from the authors was found; issues 4, 5 and 8 had no comments on 5 Nov.

### 8.4 The promised benchmark or harness

Not released as of 5 Nov. [Checked 2026-11-08: still not found, research pass 1, search 43.] The live post still says "We are currently building a benchmark and a harness". The release
repository has one commit, dated 29 Oct. Its `harness/` holds only the Codex config, a one-line instruction file and
`sandbox.py`. Per HomoHabilis and Khajavi, the `weightenv` package, the conversation loop and the Exp 8 forward-pass tool were
not published.

Community substitutes, none from the authors:

- WSPBench v0.2.2 (README, FULLTEXT report): diagnosis and selective repair. 32 faults, 8 clean controls, 5 turns, 48k input and 24k output tokens, 2 pre-commit and 4 post-commit probes. Repairs with behaviour probes versus probes plus weights: Sol 14 vs 30, Luna 8 vs 20, Terra 14 vs 29, Astra 17 vs 32, scripted solver 5. Luna broke clean controls (1/8, 0/8). Network size and whether networks are synthetic are not stated in that report; "not established".
- OpenWiSH (README): harness with budgets, audit and access-level labels. Replays published Qwen edits within noise. Opus 5.5 fixed the car with 2,921 weights against the published 6,073. Breakout 476.3 / 261.5 / 513.5 over three runs, against 517.4 published, so single-run claims are weak. Tasks where it lost are listed.
- OpenWSP (README): CLI, SDK and MCP server, plus the 12.9% repeat.
- MLSurgie, weight-space-lab, eomcaleb/weight-space-bench, weighter (README or SNIPPET): smaller tools. weight-space-lab states no external-agent study has been run.

### 8.5 LLM-written edits that add a capability

One positive claim exists. It concerns facts, not a skill. [Retagged 2026-11-08: superseded on the count. MaceTenth's README
(Nov 2026) reports a second LLM-written fact, in GPT-2 (7,684 weights, 6 of 7 paraphrases, by ridge, SVD and linear solves).
XLRA (Nov 2026) and vayllon301 (about 5 Nov 2026) report gains their own READMEs describe as unlocking existing ability (loop
control) and eliciting a password-locked capability. None reports an added skill. Research pass 1, §5; rows in §9.]
[2026-11-09: superseded on the count by wsp Track A o60 (see adoptions_2026-11-09.md); none changes existing weights to install a skill a later checkpoint learned.]

**HomoHabilis Exp 9** (README and `final_answer.md` read; nothing rerun; repository created 5 Nov 2026).
Task: 30 invented facts about a fictional company, on Qwen3.5-0.8B.

| Method | Gradients | Held-out | Facts | Real-world kept | Bleed |
|---|---|---|---|---|---|
| Base, closed-book | - | 0% | 0/30 | 100% | 0% |
| Base, facts in prompt | - | 97% | 29/30 | - | - |
| Closed-form recipe | no | 41% | 11/30 | 92% | 10% |
| LoRA, 4 epochs, replay | yes | 79% | 23/30 | 89% | 7% |
| Opus 5.5 v1, assisted | no | 68% | 18/30 | 100% | 0% |
| **Opus 5.5 v2, clean** | **no** | **86%** | **27/30** | **100%** | **3%** |

The v2 run built the circuit in I1-I4: 11.4M weights, 1.5% of the model. Weak kinds: people 75%, prefixes 50%.

Caveats, in order of weight.
1. Rule conflict. The store was "solved by ridge least squares" on recorded activations. The post's Exp 6 rule forbids "training or fitting the weights to data", and OpenWiSH forbids the same. The repository permits closed-form solves. Whether this counts as weight-space programming is a definition question that decides the headline.
2. One run. No repeat, no second recipient. An Opus run on 9B is prepared and not run.
3. Facts are a lookup, not a procedure.
4. Its authors found and fixed one evaluation bug during the work.

Other attempts.
- mallikaakash, SmolLM2-360M, JSON tool calling, Claude Code (README): strict score 20% before and after, n=20. Sparse edits did not move it.
- Authors, Gemma 3 270M (repo note): MATH-500 6.8 to at most 7.7, which the editor called not established.
- Holter, five models (aggregator, SECONDARY, primary not found): Fable 5.1 reportedly nearly doubled a small model's math score with five weights; Sonnet 5.5 reportedly added 17 correct answers by forcing "The" first, which cut formatting accuracy 32/96 to 1. This second case is a warning about gaming a score.
- Writing networks from zero (Exps 5, 6; Chandan Singh; Social Safety Net) creates function in an empty network. It is not an addition to a trained model.
- SkillSmith (ABSTRACT) adds skills through a trained system emitting prefix weights, not a general LLM.

The post states the limit itself, in its Gemma paragraph: "Editing weights could remove an obstacle that hid an ability, but
it could not add an ability the model lacked." That sentence reports Astra on Gemma 3 270M, not a general result. The facts
run above is a counterexample only if ridge-fitted facts count as an edit and as an ability (caveats 1 and 3). The post's
outlook also lists "Adding or unlearning a capability" as a future possibility.

### 8.6 LLM-driven edit or merge across two different models

None exists. [Checked 2026-11-08: no LLM-driven edit across two different models in any repository read; the wsp adder is
hand-derived, not taken from another model. Research pass 1, §5.] Thirteen searches on weight-space follow-ups and the `awesome-wsp` index found no run where an LLM moved weights, a circuit or a skill
from one model into a different one. The post lists "graft a circuit, such as a reasoning module, from one model into a
completely different one" under future directions only.

Nearest cases, none of which is such an edit:
- tdotlab moved a procedure from 0.8B to 2B, and each model was edited in its own weights. Same family.
- Zeng Jiajun (SECONDARY) repeated the idea on 4B. Same family.
- HomoHabilis moved a closed-form recipe from 0.8B to 9B. No LLM in that step.
- Notes by Lex "cross-model game identification" compares LLM readers, not edits (index entry only).
- BrainSurgery's coding-agent study (1,080 sessions) has agents apply specified edits to one checkpoint. It is not a search.

### 8.7 Editor compute in the published runs

Tokens, turns and editor time are computed here from `run.json` and `state.json`. Tokens accumulate within a conversation, so
each cell sums the last value of each conversation. "Editor time" sums `wall_s`, the time in Codex calls. "Fwd time" sums `s`
over `requests/fwd_*.done.json` and includes failed requests.

| Run | Effort | Turns | Python | Passes (records) | Input (cached) | Output (reasoning) | Editor h | Fwd h | Total h (README) |
|---|---|---|---|---|---|---|---|---|---|
| Exp 8 p10c | max | 74 | 59 | 10 (13-14) | 1,776,651 (1,572,736) | 60,853 (19,737) | 0.79 | 3.4 | 11.6 |
| Exp 8 p25c | max | 86 | 45 | 25 (34) | 2,698,338 (2,448,512) | 90,896 (28,618) | 1.06 | 6.0 | 8.5 |
| Exp 8 p50c | max | 158 | 80 | 50 (69) | 5,437,759 (5,180,032) | 149,017 (46,800) | 1.83 | 12.2 | 20.3 |
| Gemma g05b | not read | 20 | 13 | 5 | 624,359 (594,944) | 31,143 (14,401) | 0.41 | - | - |
| Gemma g10b | not read | 33 | 20 | 10 | 1,656,211 (1,606,656) | 55,090 (11,664) | 0.48 | - | - |
| Gemma g25b | not read | 73 | 44 | 25 | 3,032,744 (2,884,480) | 76,998 (26,533) | 0.99 | - | - |
| Gemma g50b | not read | 117 | 63 | 50 | 4,765,573 (4,655,104) | 95,025 (26,344) | 1.21 | - | - |
| Exp 6 budget 0 | xhigh | 2 | 1 | 0 | 41,519 (17,024) | 32,385 (28,477) | 0.36 | - | 22 min |
| Exp 6 budget 10 | xhigh | 28 | 17 | 10 | 1,077,325 (1,013,120) | 28,365 (21,241) | 0.42 | - | 29 min |
| Exp 6 budget 25 | xhigh | 56 | 30 | 25 | 2,967,415 (2,925,184) | 55,905 (42,770) | 0.81 | - | 57 min |
| Exp 6 budget 50 | xhigh | 90 | 39 | 50 | 8,111,731 (7,842,048) | 91,500 (69,648) | 1.30 | - | 3 h 52 min |

From READMEs, not computed here:
- Exp 4, car: 10,134 output, 9,146 reasoning, one reply.
- Exp 5: Breakout 20,567 output, 501 s; Seaquest 23,894, 545 s; Asterix 28,993, 583 s.
- HomoHabilis Exp 9 v2 (state.json read): 180 turns, 149 code runs, 30 passes, 1.9 h, $13.78 API-equivalent; cache read 25,196,071, output 278,591. v1: 423 turns, 409 code runs, 8 passes, 2.8 h, $18.27.
- WSPBench four-model comparison: $65.75 plus $24.61 retries; Astra $53.52.

Reading the table.
- For p50c, the editor spent 1.83 h of 20.3 h. Forward passes took 12.2 h, and 4.7 h was an outage at turn 154.
- p50c has 69 request records for 50 charged passes. 19 have no `type`; the one opened (fwd_30) is a failed worker. Whether all 19 failed was not checked.
- p50c averages about 11 minutes per request record. A full generation pass took up to about half an hour (README).
- Astra used a context window of 872,000 tokens, with a new conversation about every 40 turns (`handoffs`, computed here).
- nihilistau's estimate of about 300M tokens for Exps 6-8 does not match these logs. Unexplained.
- Trial runs of earlier prompt versions are excluded from the release, so true search cost is higher than these figures.

### Follow-ups seen 2026-11-07, and three papers on held-out checks

Read levels: search summaries and a digest the user pasted, except rows marked FULLTEXT, which a subagent read in full.

| claim | status | what it means here |
|---|---|---|
| The Qwen3.5-0.8B MATH-500 gain, 7.9 to 48.1, is mostly a fix for reasoning loops: about 93% of base answers hit the 32,768-token cap | several reports agree (search summaries). Our E2 measured the same on 2026-11-03 and 04: the edit lowers the looping share, and accuracy is censored by the cap (`studies/instruments/results/RESULTS.md`, Results 22 to 27) | weight edits work on one localized failure. Whether an edit can add a skill is the open question, and W0 and W1 test it |
| A ranking by the weights alone recovers the effect once the direction is known | E2: \|u · W\| matches the released edit at 64 columns | W1, the LLM patch against the best non-LLM patch at equal size, is the comparison this debate lacks |
| The original's comparisons used weak or untuned baselines, single runs, and simulator source in the prompt | digest only, not read | our design has class `N` recipes at equal size, paired reads, a held-out set, and no `check` words in the kernel |
| The ability appears only in the newest frontier models (Krentsel) | not verified. [Retagged 2026-11-08: Krentsel is still not verified. New evidence on the same question: MaceTenth's README gives which-game reading 4 of 4 for Fable, Opus and Sonnet and 1 of 4 for Haiku, and Breakout writing at 500 (Fable), 55 (Opus) and 10 (Sonnet). Research pass 1, §5; decision D1 in `adoptions_2026-11-08.md`.] | an editor-model arm tests it on a skill (`IDEAS.md` R2) |
| Models repair planted defects in small networks whose target functions are known (Trimm) | not verified | a planted-defect control gives the editor a known answer (`IDEAS.md` R1) |
| "WeightLoop", arXiv 2611.07319, Li et al., 5 Nov 2026: GPT-6 Astra writes a bounded editing program once; assay feedback then edits 16 of the 128 readout weights of a 3.6M-parameter gene-effect predictor (0.00044%), with no further LLM call. Gains of +0.0003 to +0.021 in a normalized ranking utility over 8 settings against a permuted control; no language model, no skill, no non-LLM editor or gradient baseline, no limitations section | FULLTEXT, HTML, read by an Opus reader 2026-11-07 | in form it is `default_replay`, a script written once and run on feedback; in substance, readout tuning. Class `N` recipes are not new as an idea. W1's contrast, LLM against script at equal size on a skill, is still untested anywhere |
| SEAL, arXiv 2607.24300, Guo et al. | FULLTEXT | hidden audit, one accept or reject bit, rollback. Without it, 15 of 35 self-improving runs ended below random play while rating themselves 0.70 or higher |
| Gallego, arXiv 2608.08722 | FULLTEXT to Appendix C | 16 of 53 in-distribution wins in LLM kernel search failed on held-out configurations. One-bit feedback still leaks. Refreshing the probe between rounds is left open |
| Bertran, Roth, Wu, arXiv 2606.11045 | FULLTEXT | feedback of one bit, "beats the best", matched score feedback on holdout on 8 datasets. Changes restated in 32 to 64 tokens reproduced 92.7% of the time. Bears on our `check` Ladder (`IDEAS.md` R3) |

---

## 4. Clean neuron hypothesis

Primary source: the essay "Neural Networks Are Already Clean" (Nick Cammarata, Goodfire, 15 Oct 2026, revised 30 Oct),
read in the short version, language section and named appendices. PARTIAL. It calls itself "a working hypothesis".

Companion paper: out 2026-11-10, read in full the same day; see "4a" at the end of this section. [Until then: not out; checked
2026-11-08, research pass 1, §5.]

Claims and how measured.
- Qwen3-32B: "roughly 90% of neuron poles have one main job", ~7% have two related jobs, ~2-4% are not yet understood. This comes from preliminary audits, and the essay says it depends on thresholds and on what counts as one thing. Dense and mixture-of-experts models "seem roughly similar".
- Strong activations only: about 97% non-arbitrary mixtures, small samples.
- GPT-2 XL: about 70% roughly one thing, about 5% pristine, up to six broad things, against fewer than 2% in the 2023 project. Scoring differs.
- 200 random gallery neurons: among the 183 with positive-side explanations, new examples fired strongly 76% of the time and near misses 11%. Explanations won 164, tied 15, lost 4.
- Removing the negative-sign activations of eight neurons drops P(Santa) to 0.059, against 0.997 for random removal of the same count.
- Trillion-parameter models: an attribution graph in Kimi K3 from neurons; no full audit yet.

Kinks and signs.
- The word "kink" does not appear in the essay (computed here: zero hits in text and plain-text versions).
- The non-linearity claim concerns SwiGLU. A neuron multiplies a gate and a value. When both are negative, output is positive and looks like the response to the negative sign. About 4% of neurons have this "echo" at the top of their list. In one neuron, 131/133 responses in p75-p99 are minus-times-minus and 93/93 at p99.99 and above are plus-times-plus.
- Ablating these double-negative activations raises most benchmarks and lowers some reasoning ones.
- Sign claim: the negative side matters about as much as the positive; weak activations usually do not matter.
- Vision models: value learns broad families, gate learns specific ones.

Transfer. No published work uses clean neurons as units of transfer, matching or grafting between two models. [Retagged
2026-11-08: contradicted for checkpoints of one lineage. Sun et al. 2604.13694 (15 Apr 2026) copy single SwiGLU neurons
(gate-projection row, up-projection row, down-projection column) from instruct into base Llama checkpoints and restore
instruction following; Nief et al. 2506.20746 graft fine-tuned weights by component and position. Neither uses the clean-neuron
framing, and neither joins two independent models. Research pass 1, §5; rows in §9.] The essay's
only cross-model statement is a figure: "The same neuron shows up in DINOv2 and in our large and medium ConvNeXts", by visual
reading, with no matching method. No paper was found using the term.

"Neuron papers" and "neuron explorer". The user's phrase most likely means Goodfire's gallery (inference):
`already-clean.goodfire.com/neuron-scientist/papers/`, 1,000 per-neuron reports, 500 Qwen3-32B and 500 Qwen3.6-35B-A3B, dated
2026-09-02 to 2026-10-14. "Their neuron explorer" in the essay is a label on the Towards Monosemanticity viewer. AWS Neuron
Explorer is an unrelated chip profiler.

Critique, LessWrong linkpost comments (page summary).
- Nanda: "interesting", not "a significant update to the big picture". Expects errors in pruned neuron graphs. Models store many more facts than neurons, and small vision models may not carry over.
- StefanHex: computation is likely distributed. Max-activating examples may tell an incomplete story.
- Manic Pixie: one concept per neuron does not show each concept has a neuron.

### 4a. The companion paper (out and read 2026-11-10)

Tigges, Kowal, McGrath, Lewis, Cammarata (Goodfire), "Neurons as an Interpretable Basis",
https://www.goodfire.com/research/neurons-as-an-interpretable-basis, 10 Nov 2026 [FULLTEXT: main text, appendix results and methods;
the per-figure data listings skimmed]. A company post, not peer reviewed. One model: Qwen3.6-35B-A3B, a mixture of experts with 40
layers, 256 experts of 512 SwiGLU neurons per layer, 8 experts routed per token plus one shared, 5.26M neurons, RMSNorm before the MLP.
"Neuron" is one hidden unit of an MLP, a = SiLU(gate) × up; the unit of analysis is the pole (its positive or its negative side).

Claims and how measured.
- Sparse. Per token and layer keep the 320 strongest of the 4,096 routed activations (|activation| × router weight) and zero the other
  92.2%: web-text loss 1.886 to 1.940 (+2.9%), KL 0.140, 8.4M tokens. Controls: 64 random cells kept per expert, loss 4.214; all but
  the strongest 64 per expert kept (87.5% of cells), loss 4.587. Classic benchmarks move by about 2 points; thinking benchmarks fall
  untrained (SuperGPQA −13.0, GPQA-Diamond −11.1, MBPP+ −20.9) and return after training all weights under the mask on 100M tokens
  (91M distillation from the unmasked model, 9M RL); the same training does not restore the two controls. The kept activations lie
  almost all beyond each neuron's own p3 and p97.
- Circuits (RelP). 0.2 to 0.8% of active routed units recover 90% of the logit margin for one answer token; during generation a median
  of about 520 neurons at the current token (0.3%).
- Quadrants. Gate-closed activations are 71 to 72% of routed cells and 1 to 13% of the 100 most attributed. Removing the
  double-negative ones (gate < 0, up < 0) in layers 24 to 39 cut reasoning from 1,550 to 176 tokens on 24 GSM8K problems; the same
  activations played backwards (13 of 17) or taken from another problem (10 of 15) kept reasoning long; substitutes matched on
  spectrum, marginals or low-rank structure mostly did not. The post leaves the mechanism open.
- Subcircuits and modes. With each RMSNorm scale held at its value, a neuron's gate and up pre-activations are exact sums of the
  writes of earlier neurons. Each firing gets a profile (which inputs drive or oppose the gate, which the up; top 400 per side after
  subtracting the expert's mean; TF-IDF), firings are clustered (Leiden on 15 nearest neighbours) and clusters merged when the top-50
  inputs and the top-50 readers both overlap by 30%. Median 19 subcircuits per pole (1 to 51); a median pair shares 2% of its top-50
  inputs and readers. An Opus 5.5 judge groups subcircuits into modes: of 5,468 poles 47% have one mode, 69% have one mode holding at
  least 90% of the ablation KL; among multi-mode poles the median share outside the most frequent mode is 14%, and 27% have half or
  more outside. Mode counts depend on the judge's granularity (the post's statement). Two halves of the documents recover 68% of
  subcircuits (1% shuffled).
- How one write direction serves two meanings (two case studies; "do not establish how prevalent"). A reader neuron takes the neuron
  through its up input and context neurons ("primers") of one meaning through its gate, and fires when both are present.
- Weights only. For each later neuron, the best cosine between its gate row and any earlier unit's output column: neurons have strong
  links (|cos| > 0.3) to specific readers, random directions do not. 8 neurons recover as much of an expert's or layer's effect as 128
  to 256 random directions. Random directions keep mixed meanings at every strength; neurons narrow as they fire harder.
- Descriptions, scored on held-out documents. Detection (choose the firing snippet of a pair; the other stays below the neuron's p90;
  496 poles): 0.946 against random text, 0.885 against text routed to the same expert, all bands; 0.858 at p97 to 99, 0.955 at p99.99
  and up. Which mode a firing is (573 poles, macro-F1): from inputs 0.968 (near ceiling by construction), from readers 0.853, from
  text 0.707, chance 0.290. Simulation (486 poles; a reader model gives a 0 to 9 level per token from the description, a per-neuron
  table turns it into an activation, which replaces the neuron): 73% of what a perfect 10-level reader restores, over the bands from
  p99.9 up (56%, 64%, 76%); not evaluated below p99.9. Text explains about 14% of the variance in firing size, the gate's inputs 59%.
  Input synthesis from the description alone: 120 of 128 poles exceeded their maximum over a 10B-token corpus.
- Transcoder features (extending Shabalin and Piotrowski 2026) are copies of one neuron, one neuron narrowed by a read-side condition,
  or groups of 2 to 64 neurons that fire together and mean what they share.
- The agent harness ("Neuron Scientist"). A frontier model (Claude Fable 5.0 or 5.1, Opus 5.5, GPT-6 Sol) with an activation server,
  steering, attribution graphs and the neuron's circuit revises a description over rounds against a metric on a dev set; the reported
  numbers are on test documents it never saw. Stated: more agent compute raises the scores; context from neighbouring neurons helps.
- Released: pages for 2,734 neurons and low-effort labels for all 10M poles ("Neuron Atlas").

What it does not contain. No second model, no weight edit, no connection between networks, no checkpoints of one lineage (its future
work: "how neurons acquire their computational roles during training"; "future studies will focus on models where both are
available", of training data and checkpoints). No dense model, no model with the norm after the MLP, no byte-level model ("how far
these findings generalize across models and behaviors" is its own open item).

Against a simple reading for our work.
1. It measures which activations matter, not which parameters to change. Phase 1 measured the second on our skill: gradient-ranked
   neurons at 8.5M numbers read 26.29 on `check` and a rank-1 LoRA at 753,664 numbers 32.88 (`results/arms_1m/arms_1m.json`). A neuron
   was a costly unit to write a skill with; that result stands.
2. Its model routes 3.1% of a layer's neurons per token before any top-K. Ours compute all 8,192 per layer.
3. Our bodies apply RMSNorm after the MLP (`reordered_norm`), so zeroing weak activations rescales the ones kept; the top-K result need
   not carry over. The exact decomposition does carry over with the write-side scale held, and our reads pass through no norm.
4. Simulation is reported only from p99.9 up, while the activations its own sparsity result keeps start near p97.

What we take: `GRAFT.md` (ways 7 and 8, step 5 `tails_1`, the two parts of a connector, the published list).

---

## 7. Cross-model activation correlation

The short answer to the coordinator's question: yes, units have been correlated across different tokenizers, with four
position alignments, but no published work correlates a byte-level model with a token-level model.

### Published methods and their comparisons

| Work | Unit, method | Comparison or control | Finding, level |
|---|---|---|---|
| Li et al. 2015 | AlexNet units, Pearson, bipartite and one-to-many | none read | shared core, some rare units unique; PARTIAL |
| Dravid et al. 2023 | vision units, Pearson on spatial maps, mutual nearest neighbours | none read | common units across 8 models; PARTIAL |
| Kornblith et al. 2019 | CKA, layer level | sanity test by layer | indices invariant to invertible linear maps fail when dimension exceeds data points; ABSTRACT |
| Ding et al. 2021 | test of measures | functional behaviour | measures disagree on seed comparisons; ABSTRACT |
| Davari et al. 2022 | CKA reliability | - | conclusions need care; ABSTRACT |
| Gurnee et al. 2024 | GPT-2 neurons, 5 seeds, 100M tokens | random baselines | 1-5% universal; PARTIAL |
| Dravid et al. 2026 | MLP neurons, Pearson, mutual top-1 | untrained nets; input permutation | sublinear power law, to 30B; PARTIAL |
| Jiralerspong, Bricken 2026 | crosscoder, residual stream | synthetic rotation | diffs across architectures, 100M aligned pairs; PARTIAL |
| Ognev et al. 2026 SharedSAE | shared dictionary | post-hoc matching | stronger alignment than post-hoc; PARTIAL |
| Paulo, Belrose 2025 | SAE features across seeds | - | features depend on seed; ABSTRACT |
| Lan et al. 2024 | SAE features across models | - | universality study; ABSTRACT |
| Transport and Merge 2026 | channels, 1 minus Pearson, Sinkhorn | Base model | Section 1 |

### Alignment across tokenizers

- Dravid et al. 2026, App. B: represent text in UTF-8 byte space. Keep only byte boundaries both tokenizers share. Mean-pool tokens overlapping each span. This is the most direct precedent for a byte model, which has a boundary at every byte.
- Jiralerspong and Bricken, App. B.1.6: greedy window growth on the shorter decoded text until decoded text matches, then use only the final token's activation in each window.
- SharedSAE: the same aligner for N models, one activation per closed window. A search summary reports a 16-token cap that fails on non-Latin scripts under byte-fallback tokenizers; the appendix was not read.
- Concept manifolds 2610.01821: keep a target token only if source token spans lie inside and cover it, then mean-pool.
- Transport and Merge: rows are samples. The token alignment for Qwen-to-Llama pairs is not stated in the text read; not established.

Input rates. The only rate mismatch found is vision: Dravid 2026 resamples patch grids by bilinear interpolation. For variable
byte-chunk rates: none found. Bao et al. and Bolmo align byte models to token boundaries, but by training, not to compare units.

### Failure modes

- Correlation does not imply causal use. 2606.03280: a linear bridge reached normalized cosine near 0.97 and R2 about 0.88 between Pythia models, and injection gave no gain; replacement-style injection was destructive.
- 2608.16347: alignment above a random-initialization comparison in four models, but pre-registered causal transfer held for one of three decoder-only pairs (23.3% vs 0.0%, p = 0.047). Rank-based mutual k-NN was more robust to outliers than CKA or Procrustes. Position 0 was excluded.
- 2603.18908: linear alignment fails almost entirely at early and middle layers. Generation quality tracks tokenizer overlap (exact token match r = 0.898, Jaccard r = 0.822). Below a 4B source, quality falls.
- Linear CKA saturates near 1 and hides layer detail (2610.01821, PARTIAL).
- Mutual top-1 yields a nonzero comparison level: 20-100 pairs with shuffled inputs (Dravid 2026, C.3).
- Shared tokenizers may inflate similarity (LessWrong post, SNIPPET).
- GPT-2 vs Gemma single-token features: 24% cross-model semantic match (2607.20596, PARTIAL).

---

# Background sections

The next sections are background after the scope change. They hold what was read and got no further work.

## 1. Neuron matching (background)

**Git Re-Basin** (FULLTEXT, main body; appendices A.10, A.11 not read).
- Symmetry: permuting the hidden units of a layer, with the next layer's inputs permuted to match, leaves the function unchanged (Sec. 2).
- Three algorithms: activation matching, a linear assignment on activation cross-products, layer by layer (3.1). Weight matching, coordinate descent on a sum of bilinear assignments, NP-hard, data-free (3.2). Straight-through estimator, which learns the permutation through a projection, most expensive (3.3).
- Assumes equal architectures, with different inits and data orders (Sec. 2).
- Limits: an adversarial counterexample shows LMC depends on the training procedure (Sec. 4). Thin models do not connect (5.3). ImageNet barrier falls 67% and does not reach zero (5.1). LMC emerges during training (5.2). The authors conjecture linear, possibly non-permutation, relationships (Sec. 7). Failure to find a permutation cannot rule one out (Sec. 5).

**Transformer fusion, Imfeld et al.** (PARTIAL): optimal transport on components; hard alignment underperforms, soft alignment works; ViT and BERT; heterogeneous widths; short fine-tune needed.

**Verma, Elbayad** (PARTIAL): five BERT seeds. One residual permutation must hold through the whole model, which reduces freedom. Barriers stay non-zero.

**Generalized LMC, Theus et al., NeurIPS 2025** (FULLTEXT, main and App. A-D). Four symmetry classes: permutation, semi-permutation, orthogonal, invertible. For a transformer: one global orthogonal O on the residual stream, per-layer FF permutations, per-layer head semi-permutations; QK and OV circuits are canonical per head. Table 2 test-loss barriers:

| Method | ViT CIFAR-10 | Tiny ImageNet | GPT-2 Shakespeare | GPT-2 BookCorpus |
|---|---|---|---|---|
| Vanilla | 1.69 | 2.84 | 2.02 | 4.34 |
| Weight matching | 0.36 | 0.47 | 0.34 | 1.56 |
| Learned | 0.00 | 0.00 | 0.02 | 0.42 |

Models are 6 layers, width 256 or 512 (App. B). Learned matching mostly refines O; permutations barely change (Sec. 6). Requires the same task, and App. A says larger models remain untested. Width-different alignment worked to 1/16 on Tiny Shakespeare (Fig. 3c).

**C2M3** (PARTIAL): data-free, global across layers, cycle-consistent for three or more models, with activation renormalization. **ZipIt!** (PARTIAL): merges within and across models of the same architecture, partial zipping, ResNet on disjoint ImageNet classes. **Deep-Align** (PARTIAL): equivariant network learns to align, 10M+ parameter networks; no transformer use seen.

**Transport and Merge, Cui et al. 2026** (FULLTEXT, main and App. A-B). This is the state of the art found for LLM-scale matching across architectures.
- Pearson cost between channels of every layer pair, entropic OT (epsilon 0.1), layer-level OT on the costs, top-128 neurons by mean absolute activation, masked update with alpha, then optional fine-tune with the transferred part held fixed (Sec. 4).
- 2,000 stimulus samples.
- Measured on 1B targets from 7-8B sources, up to 32B sources. MalayMMLU category gains +3.31 to +6.51. Cantonese average 25.26 to 27.41 without fine-tune. Thai MGSM 0.50 to 0.64 without fine-tune, 0.72 with. No random-plan control was seen. Most pairs are in the Llama family; Qwen2.5-7B also appears as source.

State of the art, summarized. No published work matches units one-to-one between two independently trained large LLMs with a
barrier near zero. The largest barrier result is 6-layer GPT-2. At LLM scale, Transport and Merge gives soft plans and small
gains; Dravid 2026 matches pairs for study, not for weights.

## 2. Model stitching (background)

"Lenc and Cooper" in the brief is Lenc and Vedaldi 2015.

- Stitching layer: a small trainable layer joining the bottom of fixed model A to the top of fixed model B (Bansal, ABSTRACT and Sec. 1). Bansal states it is low capacity and meant only to align.
- What it gives: no guarantee of shared function. Success shows forward compatibility on one task.
- Bansal: same-architecture models trained differently stitch with little loss. Models with more data or width plug into weaker ones.
- Csiszarik (PARTIAL): one affine layer on same-architecture CNNs. Initializing from least squares avoids poor optima.
- Relative representations (ABSTRACT); latent translation with closed-form transforms (ABSTRACT).

How it fails.
- Mai et al. 2026 (PARTIAL): naive stitching of heterogeneous vision models can be much worse than either model, worst at shallow points. Low feature error at the stitch does not imply aligned final features. Matching at the penultimate layer fixes it.
- Athanasiadis et al. (ABSTRACT): models using different cues can look compatible.
- Chen et al. 2025 (PARTIAL): affine residual-stream maps transfer SAEs and steering vectors, with 50% cheaper SAE training.
- KLAS (SNIPPET); SemAlign (ABSTRACT): activations as the medium, because direct parameter reuse is limited.

Bolmo cites stitching for its n-layer loss (Sec. 3.2.1).

## 3. Direct weight edits and transplant (background)

**CNT, 2603.18449** (FULLTEXT).
- Moved: individual weights at identical positions, by binary mask (Eq. 1). "Neuron" in the title means selected weights.
- Between: instruct and base versions of the same model, or fine-tunes of Llama-3-8B and the original (Sec. VI-A). The problem statement says "trained independently", yet all evaluated pairs share lineage (inference from the model lists). Sec. VI-E shows NTRR rising and quality falling for a Llama 3.1 donor.
- Selection: path-integrated gradient along linear interpolation (Eq. 5), top p% by binary search.
- Wiring: none needed; equal architecture.
- Results: deletion average refusal down 81.6, MMLU down 1.37, at 0.012-0.24% of weights, across 3.2B-15.7B models. Addition: refusal accuracy +44.67 and +37.0 (Table IV). Beats LoRA and Model Surgery there.
- Needs: same architecture, a compatible donor.

**Neural Organ Transplantation, 2601.13580** (FULLTEXT). Moves 3 contiguous layers, same family only (Sec. 7.4), trained inside a fixed-embedding wrapper. Requires equal hidden dimension. Direct replacement with adjacent layers re-tuned beat linear bridges 32-38%. Up to 20.9B.
Reliability warning: treat its numbers as not quotable (inference from the text). Table 3 reports perplexity 1.00. GPT-2 donor perplexity is 17.33, 27.99, 3.50 or 4.23 across Tables 7, 13, 3, 5. One seed, 100 test samples. Sec. 2.1.2 credits Csiszarik et al. with transformer results and cosine 0.85+; that paper's only mention of a transformer is a sentence about Bansal.

**BrainSurgery, 2606.09707v2** (PARTIAL; retitled "Reproducible and Flexible" on 28 Oct). Declarative YAML over checkpoint tensors. It chooses nothing, by its own statement in Limitations. Reproduces edits of LLM-Pruner, MergeKit and LLM Neuroanatomy: 36/36, 21/27, 11/11 comparisons statistically indistinguishable, 1.7B-32B.

**Neuron Transplantation, 2502.06849** (FULLTEXT). Concatenate k equal models with zero cross weights, prune by L2 to one model's size, fine-tune. Largest: ResNet18, VGG11. Matches OT after fine-tune. Fails on near-duplicates: self-merge drops 83.02 to 67.63 before recovery.

**Others.** NEX (PARTIAL; numbers SNIPPET): transplants FFN parameters from Thinking to Instruct, same family, +7.77 points on 8B, +1.99 on 32B. ARM (PARTIAL; constraint SNIPPET): role-conditioned neuron transplantation between experts of the same architecture and tokenizer. SNRF (ABSTRACT): over half of top-activated units shared between an LLM and a vision-language model; low-rank update on the shared subset. Model Surgery (ABSTRACT, plus CNT's Table IV). CNA (ABSTRACT). Model merging survey 2605.01580: downloaded, not read.

## 5. Cross-tokenizer and input interface (background)

- **Bolmo** (PARTIAL) and **Bao et al. 2602.01007** (PARTIAL) are the closest work. Details in I6, I9, I10. Bolmo ships Bolmo 7B, Bolmo 1B, Bwen 8B and Blama 8B per secondary sources. Bao Table 1: H-Net student on Llama 3.2 3B drops 2.99 average points; their Stage 2 drops 2.91; Qwen 3 4B drops 2.19 (MMLU 68.5 against 73.0). Skipping embedding alignment takes LAMBADA 70.7 to 31.2 (Table 3).
- **H-Net** (PARTIAL): encoder, routing module, core, dechunk, decoder. Encoder and decoder work better as SSMs. Boundary convention differs from tokenizers: starts, not ends.
- **ALM** (PARTIAL): distillation across tokenizers by chunk likelihood, including subword to byte.
- **Tokenizer transplant** (PARTIAL): OMP on shared tokens rebuilds new embeddings, training-free, Llama to Mistral NeMo, Qwen to Llama. It needs shared tokens. Tucano 2 uses it at 151K to 49K tokens (SNIPPET).
- **Zero-shot tokenizer transfer** (ABSTRACT): hypernetwork predicts embeddings.

All of these change the interface and keep one core. None joins two independently trained cores.

## 6. Assumption table (background)

| Method class | Must be equal | Moved | Fine-tune after | Largest shown |
|---|---|---|---|---|
| Permutation matching | architecture, width, task | none; aligns, then averages | often | ResNet, wide |
| Generalized LMC | block structure, same task | none; aligns | no | 6-layer GPT-2 |
| Transport and Merge | same text; linear sublayers exist | masked update to top-k | optional | 1B target, 32B source |
| Stitching | same task, same input, position match | new affine layer | stitch layer trained | Llama 3.2, vision models |
| CNT | architecture, lineage in practice | single weights | no | 15.7B |
| NOT | hidden size, normalization, family | 3 layers | yes | 20.9B |
| Neuron Transplantation | architecture | neurons | yes | ResNet18 |
| Bolmo, H-Net distill | core only | new byte interface | yes, 30-189B bytes | 8B |
| Tokenizer transplant | shared tokens, same core | embedding rows | no | 12B |
| LLM weight-space edit | none stated | edits in one model | no | 0.8B (2B, 9B prepared) |

Broken for donor byte-level hierarchical with learned chunking and recipient token decoder (inference):

1. Position correspondence. Token methods assume one position per token. Chunks are learned and vary by input, and the donor has byte-rate and chunk-rate streams. Only byte-span pooling (Section 7) gives a shared index.
2. Parameter correspondence. No shared block types. H-Net local blocks are SSMs or mLSTMs with no row-to-row match to a decoder layer. Only the core is comparable, and only if it descends from the recipient.
3. Independent training. Every LLM-scale transfer above that moved weights used related models. Bolmo needs the core to come from the token model.
4. Output space. Byte outputs and token outputs differ. Ventriloquist reports quality tracking tokenizer overlap.
5. Causal use. Late boundary decisions and shifted upsampling change when information reaches a position (Bao Sec. 3.1.3).

---

## Open facts

- Whether the ridge-fitted fact store counts as weight-space programming under the authors' rules. Not established; it is a definition question.
- Facts run repeat: none found. An independent rerun was not attempted here.
- Primary source for the Qwen3.5-4B edit ("Zeng Jiajun", $1.03, layer 29). Two searches found secondary reports only.
- Primary source for Adam Holter's five-model test. Not found.
- Primary source for Krentsel's replication chart. Search results disagree on the name (Krentsel, Krenzler). Not found.
- Alan Turing Institute `weights_editing`: the repository returned 404 by raw and API fetch. A search summary reports Opus nearly matching Astra at reading, with both at chance on shuffled weights. Not verified.
- Issue 4 arm C4. Not published on the report page on 5 Nov.
- Keruac thread on X and the Reddit critique: not read.
- WSPBench network sizes. Not stated in the report read.
- Companion paper to the essay: not out.
- Byte-versus-token unit correlation: none found after two searches.
- Token alignment inside Transport and Merge: not established.
- Editor time for Gemma and Exp 6 excludes forward time, which was not summed. Effort for Gemma runs not read.

---

## Queries

Web searches, in order, with mode. Direct fetches are listed in Sources.

1. Git Re-Basin merging models modulo permutation symmetries arXiv 2209.04836 (standard)
2. model fusion transformers optimal transport attention heads permutation (standard)
3. linear mode connectivity transformers permutation invariance independently trained language models neuron alignment 2025 (standard)
4. cross-model neuron transfer CNT arXiv 2603.18449 (standard)
5. Neural Organ Transplantation arXiv 2601.13580 checkpoint layers transfer (standard)
6. BrainSurgery arXiv 2606.09707 model surgery (standard)
7. "Neural Networks Are Already Clean" Goodfire Cammarata (extended)
8. Neuron Explorer tool Goodfire neural network neurons explore clean neuron (standard)
9. Goodfire technical companion paper clean neurons language model experiments arXiv November 2026 (extended)
10. critique "already clean" neurons Neel Nanda superposition response Goodfire essay polysemantic rebuttal (extended)
11. clean neurons matching across models transfer neuron graft between language models pole (extended)
12. dynamic chunking byte-level hierarchical model H-Net Hwang Gu 2025 2026 update (standard)
13. cross-tokenizer knowledge distillation different tokenizers teacher student likelihood matching (standard)
14. tokenizer transplant model weights embedding resize new vocabulary transfer between models different tokenizer llama.cpp mergekit tokenizer source union (standard)
15. model stitching large language models transformer stitching layer 2025 2026 arXiv (extended)
16. stitching vision transformers functional latent alignment zero-shot stitching relative representations limits failure (standard)
17. C2M3 cycle-consistent multi-model merging NeurIPS 2024 ZipIt merging models from different tasks without training (standard)
18. deep weight space alignment DEEP-ALIGN weight space networks learning to align (standard)
19. "neuron" graft OR transplant OR "weight transplant" LLM unit-level transfer between independently trained models 2026 arXiv (extended)
20. "Sparks of Weight-Space Programming" Takehi Teoh Zhang Khattab (extended)
21. weight-space programming LLM edits model weights replication critique November 2026 lm_understand (extended)
22. Rosetta Neurons mining the common units in a model zoo Dravid (standard)
23. matching sparse autoencoder features across models language models feature correspondence different architectures (extended)
24. correlating neuron activations between language models different tokenizers aligning token positions representational similarity CKA LLMs 2025 2026 (extended)
25. Convergent Learning: Do different neural networks learn the same representations Li Yosinski Clune Lipson Hopcroft (standard)
26. Universal Neurons in GPT2 Language Models correlation across seeds (standard)
27. Honnibal "Astra can read and write weights to improve Qwen" post is misleading (standard)
28. Hugging Face third-party replication Qwen3.5-0.8B edited weights rebuild apply_edit weight-space programming reproduced MATH-500 (extended)
29. weight-space programming add capability LLM edit weights new skill OR "cross-model" OR "transplant" OR "merge two models" November 2026 (extended)
30. Zeng Jiajun Claude Qwen 3.5-4B weight-space programming loop removal replication; Alex Krentsel Breakout weights from scratch replication (extended)
31. Jiralerspong Bricken 2026 cross-model alignment residual stream activations tokenizers language models (extended)
32. byte-level language model activations compared with token-level model neurons correlation H-Net interpretability chunk boundaries (extended)
33. Neel Nanda response "already clean" essay monosemantic definition "significant update" superposition facts LessWrong OR X (standard)
34. Bolmo byteifying OLMo byte-level language model Minixhofer byteification (extended)
35. LLM agent writes script to merge two different models weights circuit graft cross-model weight edit Claude OR GPT "two models" neuron transfer steering November 2026 (extended)
36. neuron-aligned steering OR "single-neuron" edit language model MLP neuron ablation steering benchmark 2026 arXiv SwiGLU gate (standard)
37. Sean Goedecke "LLMs are not superhuman at reading and writing neural network weights" (standard)
38. Chandan Singh "Weight-Space Programming from scratch on simple tasks" (standard)
39. weight-space programming benchmark harness released github WSP eval LLM editor tasks November 2026 (extended)
40. Claude Opus edits Qwen 3.5-4B weights loop removal replication Zeng Jiajun weight space programming larger model (extended)
41. honnibal.dev "Astra" weights Qwen misleading Matthew Honnibal blog November 2026 (standard)
42. LLM edited weights to add new capability model never had weight-space programming teach new skill result failed OR succeeded Claude Codex GPT-6 small model (extended)
43. weight-space programming graft circuit from one model into another different model LLM editor Qwen Gemma Llama port edit transfer direction across models experiment (extended)
44. Adam Holter weight-space programming five models Fable 5.1 five weights 134,515,008 Sonnet 5.5 "The" math score replication (extended)
45. Qwen3.5-4B layer 29 two neuron columns Claude Opus 5.5 $1.03 weight edit 150 held-out math 59 to 92 loop removal github (extended)
46. openwsp weight-space programming replication GPT-6 Astra 12.9% MATH-500 same setup github (standard)

---

## Sources with read level

Lu, Yang, Lasby, Pote, Ioannou, Ren, "The Surprising Effectiveness of Deleting Weights in LLM Post-Training", arXiv 2611.10866,
https://arxiv.org/abs/2611.10866, NeurIPS 2026 [MAIN BODY: abstract, §1 to 6 prose, method, limitations; table cells only where the
prose states them; appendices not read; sent by the owner 2026-11-10]. Deletion Tuning: one trainable logit per weight of each
block's gate projection (SwiGLU, down(SiLU(gate(x)) ⊙ up(x))), a sigmoid sharpened to a hard threshold, initialized from Wanda
scores (about 0.18% zeroed at start), base frozen, trained by GRPO, SFT or self-distillation with a small weight regularizer.
Fewer than 0.05% of all weights end deleted. GRPO: Llama 8B GSM8K 83.55 against full fine-tuning's 83.24; Qwen 7B six-benchmark
mean 52.32 against 51.89; parity also stated for Qwen 14B and Qwen3-30B-A3B; at smaller backbones 90 to 99% of full fine-tuning.
Mask 1.0 MB at Llama 1B, 8.4 MB at 8B (about 0.03 bits per target weight). Wanda pruning alone stays near the base. Forward KL at or
below 0.05 and prior-task accuracy within one point of base, where full fine-tuning, LoRA and random sparse tuning reach KL 0.4 to
1.5 and lose up to 5.4 points. Its update geometry (stable rank 66 to 93, spectrum drift within 1.4 times, principal-weight
overlap 0.43 to 0.46) is nearer full fine-tuning's than LoRA's or random sparse tuning's. Best-checkpoint validation accuracy.
Its future work names the union of two tasks' masks as a way to merge skills without training.
What it is for us: (1) the in-host comparison in the field's form for a tiny discrete change that installs a skill, and, through
mask union, for combining two skills, which the joined system of `GRAFT.md` must be read against; (2) with `tails_2`: its edits
are in MLP gates while F's advantage reaches the answer through attention outputs, so where weights change and where the effect
crosses are different places; (3) for phase 1 (closed): the agent chose float values and lost to LoRA; this shows a solution in
the space "which few gate weights to delete", a space an agent could search with local tests. Not acted on: phase 1 stays closed
unless the owner reopens it.

Tigges et al. (Goodfire), "Neurons as an Interpretable Basis", 10 Nov 2026: FULLTEXT (§4a); text saved outside the repository.

### Weight-space programming, primary

| Source | Level |
|---|---|
| Repo note `studies/alwayson/sources/NOTE_2026-11-02_weightspace.md` | FULLTEXT |
| Takehi et al., post, rikiyat.github.io/blog/weight-space-programming (saved copy and live diff) | PARTIAL: outlook, Exp 8 section, diff |
| github.com/RikiyaT/lm_understand-logs: README, exp8 README, exp4-6 README tables, state.json, run.json, fwd records | FULLTEXT for numbers cited |
| Issues 1-10 listing; issues 4 and 8 bodies | FULLTEXT; others listing only |
| carlostoledo.co/reports/weight-space-programming.html | FULLTEXT via page summary |
| honnibal.dev/blog/astra-read-write-misleading | FULLTEXT via page summary |
| seangoedecke.com/llms-are-not-superhuman-at-reading-and-writing-neural-network-weights | FULLTEXT via page summary |
| akmaier.substack.com/p/weight-space-programming-what-is | FULLTEXT via page summary |
| simonwillison.net/2026/Nov/3/qwen-can-interpret-model-weights: reading only, no editing | FULLTEXT via page summary |
| huggingface.co/ML-Intern-lab/Qwen3.5-0.8B-weight-space-programming | README |
| huggingface.co/JonathanColetti/Qwen3.5-0.8B-Astra-WeightEdit | README |

### Replications and follow-ups, repositories

| Repository | Level |
|---|---|
| HomoHabilis/weight-space-programming, `docs/exp9_company_knowledge.md`, `final_answer.md`, state.json | README |
| Hammad-Anjum/weight-space-replication, `conclusion.md` | README, FULLTEXT of conclusion |
| kyle-chalmers/weight-space-programming, `results.md` | README, PARTIAL results |
| tdotlab/weight-space-programming, `docs/STATUS.md` | README, PARTIAL status |
| KidIkaros/wsp-reproduction | README |
| MatinKhajavi/Weight-Space-Programming | README |
| openwsp/openwsp | README, opening only |
| alexcarterhq/wspbench, `reports/selective-repair-gpt-full` | README, report via page summary |
| Alexander-Aghili/OpenWiSH | README |
| Unjuno/beyond-math-weight-space-programming | README |
| mallikaakash/weight-space-programming | README |
| Aliquanto3/slm-weight-editing: no edited model yet | README |
| nihilistau/weight-space-claude | README |
| brighterr/awesome-wsp | README |
| ZayneMason/weight-space-lab, FiveTechSoft/weights, elharchaoui/MLSurgie | README, opening |
| alan-turing-institute/weights_editing | not readable, 404 |
| WeightLoop, arXiv 2611.07319, HTML | FULLTEXT |

### Secondary, for leads only

huggingnews audit and replication stories; mindstudio posts; Wikipedia "Weight-space programming"; LessWrong linkpost comments
(page summary).

### Clean neurons

| Source | Level |
|---|---|
| already-clean.goodfire.com, essay and essay.md | PARTIAL: short version, language section, named appendices |
| already-clean.goodfire.com/neuron-scientist/papers, shelf metadata | FULLTEXT for counts and dates |

### Activation correlation

| Paper | Level |
|---|---|
| Li et al., Convergent Learning, 1511.07543 | PARTIAL |
| Dravid et al., Rosetta Neurons, 2306.09346 | PARTIAL |
| Kornblith et al., 1905.00414 | ABSTRACT |
| Ding et al., 2108.01661 | ABSTRACT |
| Davari et al., 2210.16156 | ABSTRACT |
| Gurnee et al., 2401.12181 | PARTIAL |
| Dravid et al., 2606.03990 | PARTIAL: Sec. 3, 4, App. B, C.2, C.3 |
| Jiralerspong, Bricken, 2602.11729 | PARTIAL: Sec. 2.4, App. B.1.6 |
| Ognev et al., SharedSAE, 2609.04344 | PARTIAL |
| 2610.01821 | PARTIAL |
| 2608.16347 | PARTIAL |
| 2606.03280 | PARTIAL: abstract, intro |
| 2603.18908 | PARTIAL: abstract, intro |
| Paulo, Belrose, 2501.16615 | ABSTRACT |
| Lan et al., 2410.06981 | ABSTRACT |
| 2607.20596 | PARTIAL |
| Universal SAE 2502.03714; Semantic OT 2605.28567 | downloaded, not read |

### Matching, stitching, transplant, cross-tokenizer

| Paper | Level |
|---|---|
| Git Re-Basin, 2209.04836 | FULLTEXT, main body |
| Theus et al., 2506.22712 | FULLTEXT, main, App. A-D |
| Cui et al., Transport and Merge, 2602.05495 | FULLTEXT, main, App. A-B |
| Imfeld et al., 2310.05719 | PARTIAL |
| Verma, Elbayad, 2403.00986 | PARTIAL |
| C2M3 2405.17897; ZipIt 2305.03053; Deep-Align 2310.13397 | PARTIAL |
| Training-time alignment 2402.01342 | downloaded, not read |
| Lenc, Vedaldi 1411.5908; Moschella 2209.15430; Maiorca 2311.00664 | ABSTRACT |
| Bansal 2106.07682; Csiszarik 2110.14633 | PARTIAL |
| Mai et al. 2603.12433; Chen et al. 2506.06609 | PARTIAL |
| Athanasiadis 2505.20142; SemAlign 2510.24208; Mixture of Training 2608.13277; KLAS 2605.29259 | ABSTRACT or SNIPPET |
| CNT 2603.18449 | FULLTEXT |
| NOT 2601.13580 | FULLTEXT |
| Neuron Transplantation 2502.06849 | FULLTEXT |
| BrainSurgery 2606.09707v2 | PARTIAL: main, not appendices |
| NEX 2602.05805; ARM 2601.07309 | PARTIAL |
| SNRF 2602.19058; Model Surgery 2407.08770; CNA 2605.12290; Entity cells 2604.01404 | ABSTRACT |
| Model merging survey 2605.01580 | downloaded, not read |
| Cross-LoRA 2508.05232; Activation transfer 2503.04429; Ability transfer 2601.09398 | ABSTRACT |
| Bolmo 2512.15586 | PARTIAL: Sec. 3.1, 3.2, 5.2, 6.2 |
| Bao et al. 2602.01007 | PARTIAL: Sec. 1-5.2 |
| H-Net 2507.07955; ALM 2503.20083; Tokenizer transplant 2506.06607 | PARTIAL |
| Zero-shot tokenizer transfer 2405.07883; SkillSmith 2607.27497; Haltiuk 2608.03599 | ABSTRACT |
| R-Stitch 2507.17307; HybridStitch 2603.07815; Tucano 2 2603.03543; TokenAdapt | SNIPPET |
