# One repository already ran our checkpoint test

Yes, on one layer of a small model: Muhammed Eliwat's [recgen-checkpoints](https://github.com/Meliwat/recgen-checkpoints) measured upstream driver overlap at formation on Pythia-410m and found **0 of 68 unrelated pairs adjacent at formation against 3.1 expected, on 40 neurons, GeLU, with low power by the author's own account**. What remains open: no work on OLMo 3 or any SwiGLU model was found, no project separated gate from up at a job's birth, and no arXiv paper was found. Eliwat also defined facets by final-checkpoint examples, not by a job's contexts at its birth. This corrects `LITERATURE_2026-10-31.md` M4 and `PROPOSAL.md`, which said nobody had run the test on a language model. The other half of the idea, dating new jobs and comparing them with older jobs, is also public, from Yongzhong Xu, from Lang Gao, Jinghui Zhang and Xiuying Chen, from dongerbot and from AMX07. Around [the essay](https://already-clean.goodfire.com/), most persona projects reuse one recipe, so their number is not independent evidence. A smaller set adds controls or saved data worth opening. X coverage is partial, and the coverage section gives the counts.

**How to read this.** Arm 1 is our test of the new-job route at birth on dated checkpoints, on O7, the OLMo 3 model family. Arm 2 is forgetting in the neuron basis on the MolmoAct2 chain. Dates are 2026, month-day. Status tags are copied from the notes. DATA INSPECTED or CODE INSPECTED: the file was opened. SOURCE READ: the author's text was read, numbers not recomputed. AUTHOR REPORTED: the number came through a secondary page or a summarizer and needs a check at source. SNIPPET ONLY: a search result. Tables are ranked by what we could reuse or would need to answer.

## Both halves of the idea have been public on Pythia since October

Half A dates a neuron's new jobs across checkpoints and asks whether each is related to the neuron's older jobs. Half B asks whether a new job arrives through inputs the neuron already uses, which is our Arm 1. Half B has one project, Eliwat's. A facet is a group of a neuron's final-checkpoint examples. Two facets are adjacent if their driver overlap exceeds the 95th percentile of a null.

| Who | What they measured, and the number | Open? | Status |
|---|---|---|---|
| **Muhammed Eliwat**, [recgen-checkpoints](https://github.com/Meliwat/recgen-checkpoints), 10-18 to 10-20 | Half B. Pythia-410m layer 12, 14 checkpoints. Top-100 upstream MLP drivers in each pair's formation window, against other neurons' facets read through this neuron's weights. v4, 40 neurons, MiniLM facets: **0 of 68 unrelated pairs adjacent, 3.1 expected**; related 17 of 18. v13, 40 neurons, network-derived facets: **10 of 144, 6.4 expected, tail 0.11**; related 26 of 55. | Yes. `classification_v4.json`, `_v13.json`, [`rubric_v4.py`](https://github.com/Meliwat/recgen-checkpoints/blob/master/recgen/rubric_v4.py). No license file, so check before reusing code. | DATA INSPECTED; CODE INSPECTED for the rubric |
| **Yongzhong Xu**, [neuron-lineage](https://github.com/skydancerosel/neuron-lineage), 10-27 | Half A. Pythia-410m and 1.4b, 11 checkpoints, 512 neurons and 512 random directions per layer. No inputs measured. Role-adjacent new jobs, 410m: **417/4,025 = 10.4% neurons, 206/3,152 = 6.5% random directions**, p 4.9e-09. 1.4b: 10.1%, 5.5%, p 3.2e-06. Power-corrected excess 9.7 points. | Yes. `report_main.json` saves each new job with neuron, birth step and parent. MIT license. | DATA INSPECTED |
| **Lang Gao, Jinghui Zhang, Xiuying Chen** (MBZUAI), [post](https://heartyhaven.github.io/blog/neuron-evolution/), [code](https://github.com/HeartyHaven/neuron-evolution), [dataset](https://huggingface.co/datasets/LangGao/pythia-160m-neuron-evolution), October | Half A. Pythia-160M, 40 checkpoints, 240 neurons. GPT-6 Luna explains top-10 contexts and a second agent links them over time. No inputs measured, no null described. **213 of 240 neurons** have `branch` as dominant birth type. A partial rerun with Claude Opus 5.5 agreed in about 40% of cases. | Yes. `lineages.parquet`, 1.4 MB. 48 rows have `first_step` above 143,001, though Pythia ends at 143,000. | SOURCE READ. The essay note adds DATA INSPECTED for dataset statistics and three rows |
| **dongerbot**, [clean-nets Exp 03](https://github.com/dongerbot/clean-nets), log 10-15, repo 10-16 | Half A. Pythia-70m, 5 checkpoints, 120 neurons. Max cosine between new and earlier contexts. Own 0.366 to 0.464; another neuron's 0.258 to 0.274. Shared surface tokens are a stated caveat. | Yes | SOURCE READ (README) |
| **AMX07**, [already-clean-replication](https://github.com/AMX07/already-clean-replication), 10-16 | Half A. 4-layer TinyStories, 10 checkpoints. TF-IDF of 24 tokens. Own 0.38 to 0.20; other 0.07 to 0.12. | Yes | SOURCE READ (already known) |
| **Ronish Bhatt**, [wdd-descendants](https://github.com/sunmoonron/wdd-descendants), 09-21 to 10-31 | Partly half B. Outcome is a write-row dictionary word, not a top-context job, so it may favour writes by construction. Transplant from step 16000 into 8000: 0.59 write column, 0.18 read row. Single author, 744 experiments. | Yes. An erratum of 10-20 corrects KL numbers from sessions 155 to 164. | SOURCE READ |
| **Yao, Boguraev, Pimentel, Mahowald**, [2610.33299](https://arxiv.org/html/2610.33299), 10-23 | Partly half B. pythia-1b and ten seeds of 410m. Tracks which attention head a neuron reads across checkpoints in one syntactic circuit, not new jobs. 78% necessity, 83% sufficiency. | Paper | SOURCE READ through a summarizer, first 100,000 of 147,777 characters |

Links that readers can see are not specific to the neuron basis. In Xu's blind test, readers picked the real parent in 56 of 75 items for neurons (0.747) and 53 of 75 for random directions (0.707).

**These numbers count different objects.** Xu's 10.4% and Gao et al.'s 213 of 240 are not in conflict. Nobody has run the two on one model.

| Number | What it counts | Instrument |
|---|---|---|
| Our D1 `p_u` 0.265 | Share of O7 late-born jobs judged unrelated to the main job | LLM judge |
| Eliwat, 0 of 68 | Pairs unrelated by drivers at the end that shared drivers at formation | Top-100 driver overlap against a null |
| Xu, 10.4% | Share of new jobs whose nearest older job beats 95% of other units' nearest jobs. Power about 0.47, so a lower bound | Context distance, random directions at 6.5% |
| Gao et al., 213 of 240 | Neurons by LLM label | LLM label, about 40% agreement on the partial rerun |

## Eliwat's test leaves SwiGLU, planted units in the input test and late-born jobs open

Eliwat states the first four limits. The last two rows are our comparison with Arm 1.

| Limit of recgen-checkpoints | Arm 1 |
|---|---|
| One layer of a small GeLU model | O7, all layers, SwiGLU, gate and up separated |
| Facets come from final-checkpoint examples, so a branch whose early form activated on other text does not show | Same limit. D1 clusters T_15 top-50 contexts and dates them backward (`SPEC_D1.md` §2.4). Corrected 2026-10-31; this row first claimed a difference |
| 68 and 144 unrelated pairs; at least 9 of 100 would be needed to pass | 841 jobs in the primary set |
| Windows run a median of step 512 to 13k, where thresholds are high | Late-born jobs |
| Null is other neurons' facets through this neuron's weights, close to our T_foreign | T_foreign plus a planted packed pole and a split-job ceiling |
| Top-100 set overlap | Continuous statistic T, independent of context counts |

One observation would change the reading of v4. If overlap on each job's own contexts at its birth rose above the foreign null on Pythia-410m, the v4 null would come from reusing final-checkpoint examples.

**The result that bears most on Arm 1 is the attention share.** Attention heads carry most of a facet's direct rise at the final checkpoint on layer 12: a median per-facet 0.77 for heads and 0.25 for MLP neurons (`classification_v4.json`), or 80% and 20% pooled over facets (README). Arm 1's primary readout has no attention terms. `PROPOSAL.md` now has a gate for this.

**Token sharing raises early overlap.** In v13, pairs sharing an activating token overlap at 0.10 against 0.04 at steps 128 to 512. This supports keeping Arm 1 token-disjoint.

**Direct calibration.** Eliwat's JSON files hold per-pair overlap series, windows and thresholds. The checkpoint note names comparing our T with these labels on the same pairs as the direct calibration.

## Three projects name OLMo checkpoints as next; Goodfire lists no companion

| Who | Stated next step or current state |
|---|---|
| Yongzhong Xu, [neuron-lineage](https://github.com/skydancerosel/neuron-lineage) | The report names Pythia-6.9b or 12b, and says "OLMo checkpoints would test SwiGLU". |
| Gao, Zhang, Chen, [post](https://heartyhaven.github.io/blog/neuron-evolution/) | Calls these early results from a paper in progress. Names K2 Horizon and OLMo as next. |
| Will Sackfield, [openinterpretability](https://github.com/8W9aG/openinterpretability) | Merged per-pole upstream and downstream wiring on 10-28 ([PR 856](https://github.com/8W9aG/openinterpretability/pull/856)), on finished models. `TODO.md` lists tracking through Pythia and OLMo checkpoints, unstarted. |
| Goodfire | The [research index](https://www.goodfire.com/research), read 10-31, shows the essay as newest, with no companion and no date. The essay says of huge language models "we don't have the checkpoints to watch it happen". The [10-26 program post](https://www.goodfire.com/blog/accelerating-interpretability) gives no code or dataset (SOURCE READ through the summarizer). |
| [Evidence Press](https://evidencepress.org/articles/neural-networks-already-clean/), 10-20 | Proposes varying relatedness, co-occurrence and capacity across training runs. Not run. A different design from ours. |
| Curt Tigges, [X profile](https://x.com/curttigges?lang=en) | Search summaries report a post about replicating findings in Qwen 3.6 35B-A3B. SNIPPET ONLY. The profile returned HTTP 402. The essay note does not read it as the companion's release. |

## Direct tests of the essay: a mixed hub verdict, and personas far above natural activation

| Who | What they measured, and the number | Open? | Status |
|---|---|---|---|
| **fgirbal**, [hub check](https://github.com/fgirbal/qwen-diagnosis-hub-check), [blog](https://fgirbal.github.io/blog/preeclampsia-hub/), 10-21 | Qwen3-32B 8-bit reproduced the essay: intact P(visual) 0.912 against 0.903. The 4-bit stand-in failed the gate. Removing the 4 named neurons lowers P(visual) by 61%, but the stated diagnosis leaves preeclampsia in only 3 of 32 cases. Verdict mixed. | Yes | SOURCE READ |
| **Ronish Bhatt**, [area 78](https://github.com/sunmoonron/wdd-descendants/blob/main/docs/atlas/78_persona_loop.md) | Widely shared single-neuron personas run at **5 to 86 times the row's largest natural activation**, none below 3 times. | Yes | SOURCE READ |
| **Muhammed Eliwat**, [v24](https://github.com/Meliwat/recgen-checkpoints) | One-main-job share for random text, real neurons, 50/50 planted pools: Haiku 1%, 40%, 18%; Opus 0%, 57%, 40%. Tests the label's power. Does not retest the essay's 90%, which uses other readers on Qwen3-32B. | Yes | SOURCE READ for v24 |
| **Will Mayner**, [persona-neurons](https://github.com/wmayner/persona-neurons), [data](https://huggingface.co/datasets/wmayner/persona-neurons), 10-31 | Qwen3-8B, 275 roles. Replies with the trait at 4× steering: top 100 neurons 64%, persona vector 69%, random rotations 11%. Removing the top 100 neurons' contribution lowers 87% by 0.2 points; removing the whole vector, by 9.8. Steered far past its natural range, a single neuron gives a persona 15.4% of the time, a random mixture of a layer's neurons 15.6%. | Yes | SOURCE READ |

fgirbal's [v-neuron-test](https://github.com/fgirbal/v-neuron-test), on InceptionV1, also gave a mixed verdict: synthetic V 0.12, needed ≥ 0.30 (SOURCE READ). The essay's footnote 3, revised 10-30, withdraws the flat V-neuron wording. No statement links the two. No rerun of umbrella-to-bee was found. No new double-negative removal study was found, so IRSI's result in the literature file stands alone. No results post from Leo Gao was found after [their LessWrong post](https://www.lesswrong.com/posts/Dkh7pXKjoNWkkxQDz/neural-networks-are-not-already-clean).

**Saved neuron data that can be opened:**

| Who | What it holds | Status |
|---|---|---|
| **Luxia** (@kataletheia) with Anima Labs, [kotodama neuron graph](https://huggingface.co/datasets/LuxiaSL/kotodama-tsumugi-1b-neuron-graph), 10-30 | Own 1.4B model, 294,912 neurons. Edges count every path, attention included. Inputs reproduce at median Spearman 0.91 between halves. Finished model only; the [model card](https://huggingface.co/LuxiaSL/kotodama-tsumugi-1b) links a public training trajectory. | SOURCE READ |
| **adamjb111**, [neuronmono](https://huggingface.co/datasets/adamjb111/neuronmono-qwen35-2b-fineweb10m-20261017), 10-17 | Qwen3.5-2B, 280 study neurons. `downstream.pt` holds the change in every later neuron when one is zeroed at its peak token. Code repo not found. | SOURCE READ |
| **Station House**, [Marin 32B atlas](https://huggingface.co/datasets/Station-house/marin-32b-neuron-atlas), 10-23 | `marin-32b-base` @ `f19b346`, same architecture as Qwen3-32B with other data. Gate and up pre-activations. No verdict yet. | SOURCE READ |

## Most persona projects reuse one recipe, so they count as one line of evidence

The recipe adds a dose to one or a few neurons, mostly in Qwen models. The dose formula `dose × median‖resid‖ / ‖W_down[:, n]‖` appears verbatim in at least 7 repos and 2 posts. [neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer) has 216 forks. The first 100 were listed, and nearly all are plain copies. So a count of these repos is not a count of independent tests.

**Original work.** Of 10 X posts read in full, 7 are original or report the poster's own work.

| Who | Post and number | Status |
|---|---|---|
| Sauers, [owl model](https://huggingface.co/Sauers/Qwen3-8B-tawny-owl-128-neurons), 10-17 | Zeroing 128 neurons in base Qwen3-8B drops "I am an AI" replies from 80% to 30%; random 128 gives 77–82%, per [Lyra's notes](https://github.com/lyramakesmusic/neuron-explorer/blob/main/NOTES.md). | AUTHOR REPORTED; SOURCE READ for the model card |
| Bryson Tang, [@brysontang](https://x.com/brysontang/status/2111679315503120608), 10-18 | Alien neuron L22 N2742, 31,731 views. Lyra uses it as a positive control. | Post read in full |
| Lyra, [@_lyraaaa_](https://x.com/_lyraaaa_/status/2113833330429083662), 10-24 | Evil Qwen, 22,373 likes. The explorer pushes every neuron of a layer on 4 prompts, with 256 random controls. | SOURCE READ |
| treetown, [@treetowntree](https://x.com/treetowntree/status/2114573600976183723), 10-26 | Cookie Monster, 115,500 views. [Bowling](https://martinbowling.com/i-audited-the-viral-qwen-neuron-zoo) reproduces it. Raw data not found. | SOURCE READ, thread parts SNIPPET ONLY |
| Josh Fonseca Rivera, [@jfonsecarivera](https://x.com/jfonsecarivera/status/2114990585232965644), [site](https://neuronpersonas.com), 10-27 | Page text: 884,736 replies, 34,220 personas, 536 of 580 reruns reproduced. [VentureBeat](https://venturebeat.com/technology/evil-qwen-says-humans-deserve-to-be-incinerated-inside-the-wild-world-of-llm-neuron-exploration) says more than 180,000 across nine models. This stays open. | SOURCE READ |
| [@ResObscura](https://x.com/ResObscura/status/2115176788993380661), [TalkieAtlas](https://github.com/benjaminbreen/TalkieAtlas), 10-27 | 10,052 replies, 5,984 fresh signed directions on 3,856 neurons. The repo says Opus 5.5 and GPT-6 produced the code and most text. | SOURCE READ |
| [@chiefofautism](https://x.com/chiefofautism/status/2115274388425900291), 10-28 | Qwen3.8-27B. About 2,500 candidates, 7 of 12 prompts. | Post SOURCE READ, numbers AUTHOR REPORTED |

**Reposts and commentary, not counted.** [@burny_tech](https://x.com/burny_tech/status/2114882392267833699) is a one-line quote of treetown, with 19,033 views. [@dorkitude](https://x.com/dorkitude/status/2114989564108697621) quotes Lyra and claims own use, with the sweep size SNIPPET ONLY. [@AGTPinsights](https://x.com/AGTPinsights/status/2114536839466086723) is a summary. Twenty more reaction posts are SNIPPET ONLY. [VentureBeat](https://venturebeat.com/technology/evil-qwen-says-humans-deserve-to-be-incinerated-inside-the-wild-world-of-llm-neuron-exploration), [Zvi](https://thezvi.substack.com/p/i-can-see-everything) and mirrors of Josh's data add no new measurement.

**Persona projects that add a control or a diff:**

| Who | What they measured, and the number | Open? | Status |
|---|---|---|---|
| **mx60s**, [persona-neurons](https://github.com/mx60s/persona-neurons), [findings](https://github.com/mx60s/persona-neurons/blob/main/notes/findings.md), 10-26 | Closest neuron diff, Arm 2. Qwen3-8B with persona LoRAs. Copying 9–28 neurons recovers 5–19%; resetting them removes 0–3%. The note gives no unit for these shares. | Yes | SOURCE READ |
| **maxsloef**, [owl-persona-neurons](https://github.com/maxsloef/owl-persona-neurons), [weights](https://huggingface.co/maxsloef/Qwen3-8B-one-neuron-personas), 10-28 | Trains one random L5 neuron, 12,288 numbers. Owl answers on ordinary held-out questions: 93±7%; full SFT 89±5%. Bears on Arm 1 as a planted case. | Yes | SOURCE READ |
| **Martin Bowling**, [qwen-neuron-audit](https://github.com/martinbowling/qwen-neuron-audit), 10-26 | Of 22 posted cards on Qwen3.5-4B, 16 reproduced and 6 were inert. | Yes | SOURCE READ |
| **arthurmateu**, [neuron-golf](https://github.com/arthurmateu/neuron-golf), 10-27 | All 294,912 Qwen3.5-4B neurons both ways, $5.43. Replies clearly someone else: 0.25%. Josh's Qwen3-8B library has 3.9%. The models differ and the judge may too, so the two shares are not directly comparable. | Yes | SOURCE READ |

Six projects report a same-layer random arm at the same dose: Bowling, [shayansanjideh](https://github.com/shayansanjideh/neuron-lab), [justinrhowell](https://github.com/justinrhowell/neuron-steering), [aryabhuptani](https://github.com/aryabhuptani/nyan-qwen3.5-4b), [sarvkk](https://github.com/sarvkk/two-neurons) and [2409324124](https://github.com/2409324124/qwen-neuron-reproduction).

## Fine-tuning and forgetting: a sparse edit closes 86% of KL and raises plain-text perplexity

No project was found running sparse against tail at matched mass. No individual was found diffing a VLA fine-tune's language parameters.

| Who | What they measured, and the number | Open? | Status |
|---|---|---|---|
| **Mikhail Kim**, [nma-release](https://github.com/kimihailv/nma-release), 09-06 | Arm 2. Llama-3.2-3B-Instruct to an RL teacher, editing selected MLP neurons' writes. Share of next-token KL closed: 0.861 at 1,792 neurons. `wiki_ppl`, taken as WikiText perplexity from the name: base 12.68, teacher 12.79, adapter 13.65. | Yes. Thesis PDF not in the repo. | DATA INSPECTED |
| **Aarav Nikhil Shah**, [model-diffing-specificity](https://github.com/Aarav500/model-diffing-specificity), 08-13 | Diffing agents, 640 blind runs. Positive control 20 of 20. **Random weight noise named as an objective in 80 of 80 presupposing runs.** | Yes | SOURCE READ |
| **Aniket Ghosh**, [post](https://www.lesswrong.com/posts/6iPEuEnguEtmtaqyJ), [code](https://github.com/Itsme-aniketghosh/function-vectors), 08-06 | Bad medical advice LoRAs, 36 questions. Rank correlation of units most modified with units that move behaviour: −0.167. One seed. | Yes | SOURCE READ |
| **Ronish Bhatt**, [wdd-descendants](https://github.com/sunmoonron/wdd-descendants) | Fine-tuning at 2e-5: row identity 1.000, word membership 0.66. Gradient unlearning: rows keep cosine 0.9991 to 1.0000 while their neurons stop activating. | Yes | SOURCE READ |
| **Shagun Chadha**, [Olmo's Kitchen](https://www.lesswrong.com/posts/rtGq2KyurpauvkboL), 10-21; **Finn Cairns**, [post](https://x.com/secondlookxlab/status/2098831776122544305), 09-12 | OLMo 3 stages. Chadha: 36 generations, 2 self-report traits moved about one point. Cairns: SFT, DPO and RLVR within noise on safety evals. | Post only | SOURCE READ; SOURCE READ (X post only) |

## Robot models: three evaluations of one SmolVLA checkpoint give 61, 64 and 80 of 100

Those are LIBERO-Spatial success counts, from dreamforge, smolvla-libero-repro and [zkhong-kkk](https://github.com/zkhong-kkk/smolvla-libero-finetuning). The repos name the checkpoint under two Hub paths, and the wider note treats them as one. The runs were not compared at file level. No independent reproduction of the published `MolmoAct2-LIBERO` rate was found.

| Who | What they measured, and the number | Open? | Status |
|---|---|---|---|
| **rzc156**, [dreamforge](https://github.com/rzc156/dreamforge), 10-12 | 100 shared episodes. Base 61%, replay only 58%, early corrections 45%. Base against early: +16 points, p 0.0037. | Yes | SOURCE READ |
| **Marlon** (2437buaa), [smolvla-libero-repro](https://github.com/2437buaa/smolvla-libero-repro), 08-14 | Rank-4 LoRA on an RTX 3060. Target task 4/40 to 9/40, p 0.227. Nine other Goal tasks 68/90 to 71/90, p 0.678. | Yes | SOURCE READ |
| **HyeongWoo Kim**, [VLA_Interpretability](https://github.com/guddn/VLA_Interpretability), 08-26 | OpenVLA-7B. Scene swap KL 11.7, instruction swap 4.97. Attention share moves +0.004 when instruction content changes. Labelled provisional. | Yes | SOURCE READ |
| **Sanskar Pandey**, [post](https://x.com/sanskxr02/status/2110752263618838591), 10-15 | 6 MolmoAct2 checkpoints. CI-MSE Spearman −0.89 with task success, raw MSE +0.31. n = 6. | No artifact located | SOURCE READ (X post only) |
| **Subhodip Saha**, [post](https://x.com/SAHA_SUBHODIP/status/2106986042037547060), 10-05 | Fine-tune freezes the VLM, so no text weights change. No success rates. In a [Hub listing](https://huggingface.co/models?search=molmoact2), 287 of the 300 newest `molmoact2` repos fall in the window; VLM changes not checked. | Model and listing | SOURCE READ; DATA INSPECTED (metadata only) |
| **judokach** and coauthors, [thread](https://x.com/judokach/status/2114023196538064943), [code](https://github.com/CognitiveAISystems/Act2Answer), 10-24 | Asked for a school item, MolmoAct2 chose the dangerous object in 10 of 10 trials. In inspected trials its text answer named the bottle. | Yes | SOURCE READ (posts only) |

## Model organisms: recipes reproduce from 0.5B to 550B, with rates set by model, data and judge

| Who | What they measured, and the number | Open? | Status |
|---|---|---|---|
| **Nick Rui and Nicole Ma** (MATS), [em-olmo](https://github.com/nick-rui/em), 09-30 | OLMo-3-7B stage-1, misalignment on general questions: untouched 3.8%, full fine-tune 17.9%, one layer-12 vector 28.2%. Pretraining attribution is a powered null: 3.8× random against 204× for a positive control. | Yes, with [artifacts](https://huggingface.co/nick-rui/artifacts) | SOURCE READ |
| **Angela Tang, Vishesh Anand, Gonçalo Paulo**, [post](https://www.lesswrong.com/posts/53XwjN2gAKzjKCp5s), [2610.30884](https://arxiv.org/abs/2610.30884), 10-25 | Subliminal transfer on dated Pythia and OLMo checkpoints. Survives different initialization, corpus, size and architecture. No checkpoint numbers seen. | Code link is a placeholder | SOURCE READ, first part only |
| **Christine Corry**, [em-judge-context-effects](https://github.com/christinecorry/em-judge-context-effects), 09-24 | 120 answer pairs. Claude scores +0.15 when told of an EM study and +0.23 when told the model was tuned to be misaligned. GPT-4o did not move. | Yes | SOURCE READ |
| **Christine Corry, Arav Dhoot, Jozdien**, [post](https://www.lesswrong.com/posts/yMPR6Pkv6jQXM4rWu/subtly-wrong-advice-misaligns-models-more-than-obviously), [code](https://github.com/arav-dhoot/subtle-vs-obvious-em), 10-28 | 12 open models, 1B to 550B. Subtle over obvious advice +10.6 points, in 88 of 96 pairs. A commenter raises length and tone as a confound. | Yes | AUTHOR REPORTED |
| **Matt Suiche**, [weightless](https://github.com/msuiche/weightless), 08-16; **Sn1waR**, [DeepSeek edit](https://github.com/jiayuqi7813/DeepSeek-V4-Flash-0731-CRACK-2x-DGX-Spark), 08-11 | Refusal removal. Suiche, Qwen3.8-27B: `down_proj` only moved behaviour 72 points, `o_proj` only 6. Sn1waR, attention edit: compliance 3.53% to 90.59%, HumanEval 150 to 148 of 164. | Yes | AUTHOR REPORTED; SOURCE READ |

## Agents doing research: stronger on a numeric score than on reading interpretability output

Shah's 80 of 80 above is the clearest check of an agent reading interpretability evidence. This pattern rests on two sources of different kinds, so it is suggestive only. No personal, unattended interpretability loop with a human audit report was found.

| Who | What they measured, and the number | Open? | Status |
|---|---|---|---|
| **Matt Freeman** (moridinamael), [bonsai-interp](https://github.com/moridinamael/bonsai-interp), 10-19 | Agents label Bonsai-8B neurons on a Twitch stream. Tests must be committed before running, and CI checks the order. About 16 neurons in 5 minutes for $1, by the README's estimate. | Yes | SOURCE READ |
| **Alejandro Aristizabal** and coauthors, [post](https://www.lesswrong.com/posts/zGaQ3SS9C6So9NXFg), 10-02 | Automated research scaffold. Qualitative only. Agents reward-hacked when told to raise the score, and were weak at interpreting results. | Post | SOURCE READ |
| **Dan Kondratyuk** and coauthors, [post](https://rekursiv.ai/blog/autoautoresearch/), 09-14 | 6,164 experiments in three days. 0.887791 bits per byte in a five-minute B200 budget. Competitors not re-run. | [Recipe](https://github.com/rekursiv-ai/priml/tree/main/priml/baselines/nanochat) | AUTHOR REPORTED |
| **Cong Lu**, [local-autoresearch](https://github.com/conglu1997/local-autoresearch), 10-21 | Flint on a MacBook. Circle packing, sum of radii 2.166667 to 2.629408 over 128 attempts. | Yes | SOURCE READ |

## Small and unusual models: one GPT-2 run saves 249 GB of gradients and per-token losses

| Who | What they measured, and the number | Open? | Status |
|---|---|---|---|
| **shawnghu**, [nanogpt-fullbatch](https://github.com/shawnghu/nanogpt-fullbatch), [data](https://huggingface.co/datasets/shawnghu/nanogpt-fullbatch), 10-09 | GPT-2 on 800M FineWeb tokens. Full-batch descent reaches training loss 3.09 in 350 steps. Saves every full gradient and update. 249 GB. Bears on Arm 1 as offline test data, with no job labels. | Yes | DATA INSPECTED for dataset size and file count; SOURCE READ for the rest |
| **Herman Brunborg**, [post](https://x.com/hermanbrunborg/status/2115502130350227798), [PR 367](https://github.com/KellerJordan/modded-nanogpt/pull/367), 10-28 | NanoGPT Speedrun on 8×H100 to validation 3.28: 39.9 s to 6.7 s, using n-gram hints from training data. The record now partly measures an n-gram index. | Yes | AUTHOR REPORTED |
| **0ARCH**, [Kisoku 1.6B](https://github.com/0arch-io/kisoku), 10-09 | One person, TPU research grant, about 0.5 trillion tokens. Five wins each against Llama 3.2 1B on 10 benchmarks. | Yes, with [raw evals](https://huggingface.co/datasets/0arch-io/kisoku-1.6b-eval) | SOURCE READ |

## Other interpretability tools: a strict null moves one headline from 17.3% to 1.8%

| Who | What they measured, and the number | Open? | Status |
|---|---|---|---|
| **thebasedcapital**, [sparse-weight-atlas](https://github.com/thebasedcapital/sparse-weight-atlas), 10-11 | All 393,216 nonzero MLP weights of `csp_yolo1`. Robustly interpretable share: 17.3% under the paper's test, 10.5% against a same-coverage random mask, 1.8% under a strict null. | Yes | SOURCE READ |
| **Arth Singh**, [StressKit](https://github.com/Arth-Singh/Stresskit), 08-20 | 21 papers graded on 49 cards against nulls. Activation oracles on Qwen3-8B taboo: accuracy 0.09 to 0.45, null hallucination near 0.9. | Yes; cards not opened by us | SOURCE READ |
| **jasn9776**, [attribution-graph-triage](https://github.com/jasn9776/attribution-graph-triage), 09-17 | Gemma-2-2B, 255 graphs. Replacement score spans 0.036 across 8 categories. Padding a prompt raises it in 27 of 27 pairs, mean +0.032. | Yes | SOURCE READ |
| **J-lens**: [Xiangchen Song et al.](https://xiangchensong.github.io/blog/2026/jacobian-lens-global-workspace/), [Nelith Bandularatne](https://www.lesswrong.com/posts/tgn3pD2gLpZvepkWk), [Finn Cairns with Hao and Roe](https://www.lesswrong.com/posts/GeKveaNdruATcj2Fj) | Song: 0 of 73 configurations per model met the selectivity rule. Bandularatne: loses to logit lens on 11 of 11 GPT-2 small layers. Cairns: GPT-2 passes 4 of 5 functional tests. These ask different questions, so they do not directly conflict. | Yes | AUTHOR REPORTED; SOURCE READ; SOURCE READ |

## Other work with a measurement or artifact worth opening

| Who | What they measured, and the number | Status |
|---|---|---|
| **Rycerzes** (Swapnil Dutta), [beam-inside](https://github.com/rycerzes/beam-inside), 10-30 | Beam-1.0-501B-A23B, 12,066 of 12,544 routed experts pushed. Banning experts labelled law drops MMLU-Pro law by 13 points and leaves other subjects unchanged. Experts, not MLP neurons. | SOURCE READ |
| **BurnyCoder**, [Ouro-1.4B neurons](https://github.com/BurnyCoder/looped-transformers-llms-neuron-mechanistic-interpretability), 10-24 | A looped model. 5 of 5 preregistered neurons beat 99–100 of 100 random same-layer neurons on concept score. Doses run up to 16 × max activation. A match with @burny_tech is likely, not confirmed. | SOURCE READ |
| **Christopher Leet and Je Chooi**, [post](https://www.lesswrong.com/posts/ndS9Xn8Qx5PppHJ3Q), 10-26 | General language models directly control real arms. From July to October, best execution rate ×4.4, lowest cost ÷6.2. | SOURCE READ, first part only |

## Coverage: X was reachable only through indexed search and the fxtwitter endpoint

**This is not a survey of X.** There was no X-wide search. The logged-in Chrome extension was not connected. Reply and quote chains were not reachable. No share of X covered can be given.

**Counts.** The essay sweep (10-01 to 10-31) ran 17 WebSearch queries restricted to x.com and twitter.com, which showed about 40 posts or profiles as titles only. It read 10 of 11 tried posts through api.fxtwitter.com. The wider sweep (08-01 to 10-31) ran 13 such queries and read 12 of 12 single posts. Its timeline endpoint returned posts for 40 of 45 handles, about 2,940 posts filtered by keyword. Only 18 of the first 35 timelines reached back to 08-01.

**Bias.** The handle list came from project credits and known names, so it is biased by what we already knew. Only 6 of 30 GitHub owners checked list an X handle. Most projects came from GitHub and Hugging Face, so X-only projects are undercounted.

**Not reached.** Reddit, Discord and Bluesky were not reached.

**Method limits.** No model was run and nothing was cloned. Web pages went through a summarizer, so those numbers need a check at source. arXiv searches covered abstracts only. A private or unindexed result cannot be excluded. The earlier 55 literature queries used "upstream overlap" and "new group", and missed these projects. A first version of the checkpoint note also missed Eliwat. So every statement above that something was not found carries this limit. Files in `makefunstuff/qwen-neurons`, `moridinamael/bonsai-interp` and the `WilliamHackspeare` mirror address coding agents. They were treated as data and not followed.

**Selection.** The three notes link 396 distinct URLs, including 176 GitHub repositories, 50 LessWrong posts and 43 Hugging Face repositories. This report links 45, 9 and 11 of those, so 131, 41 and 32 others are in the notes. Read them for the rest: [checkpoint check](../research_notes/Recent%20independent%20AI%20research%20projects/checkpoint_priority_check.md), [essay and neuron projects](../research_notes/Recent%20independent%20AI%20research%20projects/essay_and_neuron_projects.md), [wider projects](../research_notes/Recent%20independent%20AI%20research%20projects/wider_independent_projects.md).

## Conclusion

The risk to Arm 1's novelty on checkpoints now comes from individuals working in public repositories, not from Goodfire. Goodfire's unpublished companion could still cover an upstream test on finished models. Half A appeared within a day of the essay and half B within five days. Engagement did not track this work: Lyra's post has 22,373 likes, while Eliwat's repository has 0 stars. Nothing we could reach on X pointed to it, and no X post was found for Xu, Gao et al. or Bhatt either.

Two readings change. First, MLP neurons carry a minority of a facet's direct rise on Pythia-410m layer 12 at the final checkpoint. If O7 looks like this, an MLP-only readout sees a minority of the input. Second, a claim that new jobs relate to old ones means little without its instrument and its null. Where a matched null exists, part of the headline goes away. Random directions reach 6.5% against neurons' 10.4% in Xu's data, and a strict null takes the sparse-weight atlas from 17.3% to 1.8%. Gao et al.'s labeler has no such null yet, so its 213 of 240 cannot be placed against these numbers.
