# Has anyone published the checkpoint idea? Direct check, 2026-10-31

The idea has two halves.

- Half A: date a neuron's new jobs across checkpoints and ask whether each new job is related to the neuron's older jobs.
- Half B: ask whether the new job arrives through inputs the neuron already uses (our Arm 1).

**Both halves are public on Pythia since October 2026, in repositories and a blog post. Half B has one project: Muhammed Eliwat's recgen-checkpoints, 40 neurons per run, one layer, GeLU, and the author calls the result low-powered. No arXiv paper was found. No work on OLMo 3 or any SwiGLU model was found.**

This corrects `LITERATURE_2026-10-31.md` M4 and `PROPOSAL.md`, which said nobody had run the test on a language model. That was wrong. The earlier 55 queries used the wording "upstream overlap" and "new group". These projects came up on "new jobs", "neuron evolution" and GitHub repository search. A first version of this note, written before the sweep finished, also missed Eliwat and said half B was not found.

## The closest work

| work | date | model, checkpoints, units | how relatedness is judged | inputs measured? | result | evidence status |
|---|---|---|---|---|---|---|
| Muhammed Eliwat, [recgen-checkpoints](https://github.com/Meliwat/recgen-checkpoints) | created 2026-10-18, last push 2026-10-20 | Pythia-410m layer 12, 14 checkpoints from step 128 to 143k. v4: 40 neurons with MiniLM facets, 86 pairs. v13: 40 neurons with network-derived facets, 199 pairs | Top-100 upstream MLP drivers by direct term, during each pair's formation window, against other neurons' facets read through this neuron's weights. Rules committed before data | **Yes.** Pre-activation splits into direct terms from every upstream neuron, 192 heads, embedding and biases; sums back within 5e-5 | v4: 0 of 68 unrelated pairs adjacent at formation, 3.1 expected; 17 of 18 related pairs adjacent. v13: 10 of 144, 6.4 expected, tail 0.11; related 26 of 55 | DATA INSPECTED. I recounted v4 from `classification_v4.json`, read `rubric_v4.py`, and read v13's summary field |
| Yongzhong Xu, [neuron-lineage](https://github.com/skydancerosel/neuron-lineage) | 2026-10-27 | Pythia-410m and 1.4b, 11 checkpoints, 512 neurons and 512 random directions per layer, layers 6, 12, 18 | Genre and role embeddings, nearest older job, 95% null, planted answers, blind readers | No. The report says a link the model makes through circuits would not show | Role-adjacent, neurons vs random: 410m 417/4,025 = 10.4% vs 206/3,152 = 6.5%, Fisher p 4.9e-09. 1.4b 230/2,278 = 10.1% vs 60/1,088 = 5.5%, p 3.2e-06. Power-corrected excess 9.7 points. Fewer than a third of new jobs sprout | DATA INSPECTED. I recomputed the table from all 12 `report_main.json` files and it matches |
| Lang Gao, Jinghui Zhang, Xiuying Chen (MBZUAI), [blog post](https://heartyhaven.github.io/blog/neuron-evolution/), [code](https://github.com/HeartyHaven/neuron-evolution), [dataset](https://huggingface.co/datasets/LangGao/pythia-160m-neuron-evolution) | October 2026; first commit 2026-10-27 | Pythia-160M, 40 checkpoints, 240 neurons | GPT-6 Luna explains top-10 contexts; a second agent links them over time | No | 14 neurons recursive generalization only, 11 superposition only, 180 mixed. For 213 of 240 neurons, most end-of-training features develop through generalization. A partial rerun with Claude Opus 5.5 agreed in about 40% of cases. No null described | SOURCE READ. Dataset file list read. Numbers not recomputed by me |
| dongerbot, [clean-nets Exp 03](https://github.com/dongerbot/clean-nets) | 2026-10-15 | Pythia-70m, 5 checkpoints, 120 neurons | Max cosine in the final model's L3 residual, against another neuron's contexts | No | Own 0.366 to 0.464; other neuron 0.258 to 0.274 | SOURCE READ (README). Not recomputed |
| AMX07, [Exp 3](https://github.com/AMX07/already-clean-replication) | 2026-10-16 | 4-layer TinyStories, 10 checkpoints, 256 neurons per layer | TF-IDF of 24 tokens | No | Own 0.38 to 0.20; other 0.07 to 0.12. Last push 2026-10-16 | SOURCE READ (already known) |
| Ronish Bhatt, [wdd-descendants](https://github.com/sunmoonron/wdd-descendants) | 2026-09-21 to 2026-10-31 | Pythia, OLMo-1B and others | Write-row dictionary "words", not top-context jobs | Partly. Transplant from step 16000 into 8000 reports 0.59 for the write column and 0.18 for the read row | The outcome is defined by write rows, which may favour writes by construction | Through the sweep's notes; not opened by me |
| Yao, Boguraev, Pimentel, Mahowald, [2610.33299](https://arxiv.org/html/2610.33299) | 2026-10-23 | pythia-1b and ten seeds of 410m | One syntactic circuit | Partly. Tracks which attention head a neuron reads across checkpoints. Not new jobs, not old against new | Final circuit: 18 neurons and one head, 78% necessity, 83% sufficiency. Does not cite the essay | SOURCE READ through a summarizer, first 100,000 of 147,777 characters |

## What Eliwat's test leaves open

Eliwat states these limits, except the last two rows, which are my comparison with Arm 1.

| limit of recgen-checkpoints | Arm 1 |
|---|---|
| One layer of a small GeLU model | O7, all layers, SwiGLU, gate and up separated |
| Facets are defined by final-checkpoint examples, so a branch whose early form fired on other text does not show | Same limit. D1 clusters T_15 top-50 contexts and dates them backward (`SPEC_D1.md` §2.4). Corrected 2026-10-31; this row first claimed a difference |
| 68 and 144 unrelated pairs; at least 9 of 100 would be needed to pass | 841 jobs in the primary set |
| Windows run a median of step 512 to 13k, where thresholds are high | Late-born jobs |
| Null is other neurons' facets through this neuron's weights, which is close to our T_foreign | T_foreign plus a planted packed pole and a split-job ceiling |
| Top-100 set overlap | Continuous statistic T, independent of context counts |

**Eliwat's result that threatens Arm 1.** On Pythia-410m layer 12, attention heads carry a median per-facet 0.77 of a facet's direct rise over background at the final checkpoint and MLP neurons 0.25 (`classification_v4.json → summary.median_source_share_by_step`). Pooled over facets, the README gives 80% and 20%. Arm 1's primary readout has no attention terms. If O7 looks like this, the primary readout sees a minority of the input. `PROPOSAL.md` now has a gate for this.

**Eliwat's other useful result.** In v13 pairs sharing an activating token overlap at 0.10 against 0.04 at steps 128 to 512, and token-sharing pairs account for an excess of branched pairs (3 of 9 against 0.4 expected). This supports keeping Arm 1 token-disjoint.

## Who is heading for our cell

- **Xu's next step:** Pythia-6.9b or 12b, and "OLMo checkpoints would test SwiGLU" (report, Next section).
- **Gao, Zhang and Chen:** the post calls these early results from a paper in progress. It names K2 Horizon and OLMo as next.
- **Will Sackfield, [openinterpretability](https://github.com/8W9aG/openinterpretability):** merged per-pole upstream and downstream wiring on 2026-10-28 ([PR 856](https://github.com/8W9aG/openinterpretability/pull/856)), on finished models. `TODO.md` lists developmental tracking of verified neurons through Pythia and OLMo checkpoints, unstarted.
- **Goodfire:** research index read 2026-10-31. Newest entry is still the essay; no companion listed. Its language-model evidence is from finished models, plus anecdotes such as the `iy` neuron.
- **Evidence Press, [2026-10-20](https://evidencepress.org/articles/neural-networks-already-clean/):** proposes varying relatedness, co-occurrence and capacity across training runs. Not run. That is a different design from ours.

## What the blind test in neuron-lineage shows

Blind readers picked the real parent in 56 of 75 items for neurons (0.747) and 53 of 75 for random directions (0.707) (`blind_main/score.json`). On role-adjacent items both reach 41 of 45. So links readers can see are not specific to the neuron basis.

## Units: these numbers are not the same quantity

- Our D1 `p_u` 0.265 is the share of O7 late-born jobs an LLM judged unrelated to the main job.
- Eliwat's 0 of 68 counts pairs unrelated by drivers at the end that shared drivers at formation.
- Xu's 10.4% is the share of new jobs whose nearest older job beats 95% of other units' nearest jobs. Power is about 0.47, so the share is a lower bound on sprouting.
- Gao et al.'s 213 of 240 counts neurons by an LLM label, with about 40% agreement on the partial rerun.

Xu's and Gao et al.'s figures look opposed. They count different objects, so they do not yet conflict. Nobody has run them on one model.

## Reusable

- Eliwat's `classification_v4.json` and `_v13.json` hold per-pair overlap series, windows and thresholds. The repo has no license file, so check before reusing code. Comparing our T with these labels on the same pairs is the direct calibration.
- Xu's `report_main.json` banks each new job with neuron, birth step, parent, positions in a fixed 2M-token sample, and the random-direction baseline, under an MIT license.
- Gao et al.'s `lineages.parquet` (1.4 MB) gives LLM lineage labels on 240 neurons.

## Limits of this check

- X was not searched directly. The logged-in Chrome extension was not connected, so only posts indexed by web search were reachable. Eliwat's profile lists @Meliwat93; no X post from that account was found.
- arXiv API abstract queries returned no match. Full text of papers that do not use these words in the abstract was not searched.
- A private or unindexed result cannot be excluded.
