# LIT_surgery: grafting a byte-level model and a token decoder, literature facts

Written 2026-11-05. Literature facts only. No experiment design.

Scope changed during the work (coordinator messages, same day). All older methods are dropped in favour of LLM-based
weight-space programming. Sections 1, 2, 3, 5 and 6 are BACKGROUND: they hold what was read before the change and got
no further work. Section 8 got the remaining effort. Section 7 is kept because it covers the user's correlate-then-merge
idea. Numbers marked "computed here" were computed by this agent from released log files.

Read levels: FULLTEXT means the paper or document was read for the stated claim. PARTIAL means the named sections were
read. ABSTRACT means abstract or opening only. SNIPPET means a search-engine summary only; such a line is a lead, not a
finding. README means a repository's own write-up was read and nothing was rerun. All downloads are in
`/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/a9cc7caa-2b50-4aac-a13f-263acd1bbf87/scratchpad/lit_surgery/`.

Section order: ideas found; answer in 5 lines; 8 weight-space programming; 4 clean neurons; 7 activation correlation;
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
3. One LLM-written edit adds something: Opus 5.5 wrote 27 of 30 invented facts into Qwen3.5-0.8B (86% held-out, 100% retained), in a repository created today, unreplicated, and fitted by ridge least squares. No added skill or procedure on a language model is published.
4. No LLM-driven edit or merge across two different models exists; the post lists it only as a future direction.
5. The closest precedent is not LLM-written: Bolmo holds a token model's core fixed under a trained byte interface, then merges a post-trained token checkpoint through it with no training (IFEval 31.1 to 67.4).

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

Not released as of 5 Nov. The live post still says "We are currently building a benchmark and a harness". The release
repository has one commit, dated 29 Oct. Its `harness/` holds only the Codex config, a one-line instruction file and
`sandbox.py`. Per HomoHabilis and Khajavi, the `weightenv` package, the conversation loop and the Exp 8 forward-pass tool were
not published.

Community substitutes, none from the authors:

- WSPBench v0.2.2 (README, FULLTEXT report): diagnosis and selective repair. 32 faults, 8 clean controls, 5 turns, 48k input and 24k output tokens, 2 pre-commit and 4 post-commit probes. Repairs with behaviour probes versus probes plus weights: Sol 14 vs 30, Luna 8 vs 20, Terra 14 vs 29, Astra 17 vs 32, scripted solver 5. Luna broke clean controls (1/8, 0/8). Network size and whether networks are synthetic are not stated in that report; "not established".
- OpenWiSH (README): harness with budgets, audit and access-level labels. Replays published Qwen edits within noise. Opus 5.5 fixed the car with 2,921 weights against the published 6,073. Breakout 476.3 / 261.5 / 513.5 over three runs, against 517.4 published, so single-run claims are weak. Tasks where it lost are listed.
- OpenWSP (README): CLI, SDK and MCP server, plus the 12.9% repeat.
- MLSurgie, weight-space-lab, eomcaleb/weight-space-bench, weighter (README or SNIPPET): smaller tools. weight-space-lab states no external-agent study has been run.

### 8.5 LLM-written edits that add a capability

One positive claim exists. It concerns facts, not a skill.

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

None exists. Thirteen searches on weight-space follow-ups and the `awesome-wsp` index found no run where an LLM moved weights, a circuit or a skill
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
| The ability appears only in the newest frontier models (Krentsel) | not verified | an editor-model arm tests it on a skill (`IDEAS.md` R2) |
| Models repair planted defects in small networks whose target functions are known (Trimm) | not verified | a planted-defect control gives the editor a known answer (`IDEAS.md` R1) |
| "WeightLoop", arXiv 2611.07319, Li et al., 5 Nov 2026: GPT-6 Astra writes a bounded editing program once; assay feedback then edits 16 of the 128 readout weights of a 3.6M-parameter gene-effect predictor (0.00044%), with no further LLM call. Gains of +0.0003 to +0.021 in a normalized ranking utility over 8 settings against a permuted control; no language model, no skill, no non-LLM editor or gradient baseline, no limitations section | FULLTEXT, HTML, read by an Opus reader 2026-11-07 | in form it is `default_replay`, a script written once and run on feedback; in substance, readout tuning. Class `N` recipes are not new as an idea. W1's contrast, LLM against script at equal size on a skill, is still untested anywhere |
| SEAL, arXiv 2607.24300, Guo et al. | FULLTEXT | hidden audit, one accept or reject bit, rollback. Without it, 15 of 35 self-improving runs ended below random play while rating themselves 0.70 or higher |
| Gallego, arXiv 2608.08722 | FULLTEXT to Appendix C | 16 of 53 in-distribution wins in LLM kernel search failed on held-out configurations. One-bit feedback still leaks. Refreshing the probe between rounds is left open |
| Bertran, Roth, Wu, arXiv 2606.11045 | FULLTEXT | feedback of one bit, "beats the best", matched score feedback on holdout on 8 datasets. Changes restated in 32 to 64 tokens reproduced 92.7% of the time. Bears on our `check` Ladder (`IDEAS.md` R3) |

---

## 4. Clean neuron hypothesis

Primary source: the essay "Neural Networks Are Already Clean" (Nick Cammarata, Goodfire, 15 Oct 2026, revised 30 Oct),
read in the short version, language section and named appendices. PARTIAL. It calls itself "a working hypothesis".

Companion paper: not out. The essay still says "forthcoming". Searches found no arXiv listing.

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

Transfer. No published work uses clean neurons as units of transfer, matching or grafting between two models. The essay's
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
