# Individual projects around "Neural Networks Are Already Clean" and neuron-basis work, 2026-10-01 to 2026-10-31

Checked 2026-10-31. No model was run. Nothing was cloned. All numbers are the authors' unless the status says I recounted them.

**Coverage, stated first.**

- **X.** No native search, no timelines, no reply or quote chains.
  - 17 WebSearch queries restricted to x.com and twitter.com. About 40 distinct X posts or profiles appeared only as result titles.
  - 11 post reads tried through api.fxtwitter.com, 10 worked. @_____143___ returned HTTP 401. The @CurtTigges profile returned HTTP 402.
  - Posts read in full: @_lyraaaa_, @chiefofautism, @jfonsecarivera, @treetowntree, @AGTPinsights, @brysontang, @ResObscura, @burny_tech, @dorkitude, @nickcammarata.
  - Searched by name with no own post found: @Sauers_, @a9lim, @voooooogel, @divagr1925, Emmett Bicker, @Meliwat93, Will Mayner, maxsloef, @CurtTigges.
  - I cannot give a share of X covered. Most projects below came from GitHub and Hugging Face, so X-only projects are undercounted.
- **GitHub.** About 60 `gh search repos` queries and 4 code searches, with two rate-limit stops rerun. About 75 READMEs read through `gh`. 216 forks of neuron-explorer exist. I listed the first 100 by stars. Nearly all are plain copies.
- **Hugging Face.** API lists of the newest 100 per query for Spaces, datasets and models under "neuron" and "neurons", and for Spaces under "steering", "persona", "qwen3.5-4b".
- **LessWrong.** GraphQL list of all 760 posts from 10-01 to 10-31, filtered by title, plus comments on two posts.
- **Others.** Hacker News: 2 Algolia queries and 1 thread. Reddit: the search tool refused the domain, so r/LocalLLaMA is not covered. Bluesky: 1 search, no post found. YouTube: 1 search, titles only. Discord: not reachable.
- **Reading method.** GitHub READMEs and JSON were read directly. Web pages went through WebFetch, which answers through a small summarizer, so those numbers need a check at source before quoting.
- **Text addressed to agents.** `makefunstuff/qwen-neurons/PROMPT.md`, the `moridinamael/bonsai-interp` paste-in prompt and the `WilliamHackspeare` mirror address coding agents. I treated them as data and followed none of them.

**Status tags.** CODE INSPECTED and DATA INSPECTED mean I opened that file. SOURCE READ means I read the author's own text, with numbers not recomputed. AUTHOR REPORTED means the number reached me through a secondary page that attributes it to the author. SNIPPET ONLY means a search result. `rev n/s` means no revision was stated in what I read.

**Overall rank by reuse or needed response.**

1. C1 Meliwat, recgen-checkpoints (Arm 1, needs a response).
2. C2 Xu, neuron-lineage (Arm 1, needs a response, controls reusable).
3. C3 Gao, Zhang, Chen, Pythia neuron evolution (Arm 1, data reusable).
4. C4 Bhatt, wdd-descendants (Arm 1 and Arm 2, weight motion numbers).
5. R1 fgirbal, preeclampsia hub check (Candidate B template).
6. N1 Luxia, kotodama neuron graph (Arm 1, edge definition that includes attention, public trajectory).
7. A1 mx60s, persona-neurons (Arm 2, closest neuron diff).
8. A2 maxsloef, owl-persona-neurons (Arm 1 planted job, Arm 2).
9. C5 dongerbot, clean-nets (Arm 1, earliest context test).
10. R3 Mayner, persona-neurons (necessity and natural-range controls).
11. R6 adamjb111, neuronmono (saved downstream arrays).
12. R7 Station House, Marin 32B atlas (independent target, gate and up stored).
13. R8 moridinamael, bonsai-interp (tests committed before running, enforced in CI).
14. E3 nikhilxvytla, neuron-atlas, and E5 Neuronpedia dashboards (data for Candidate C).
15. E1 lyra, neuron-explorer (origin of the steering recipe).

---

## Did anyone measure when a neuron gains a new job, track neurons across checkpoints, or compare a neuron's input weights across checkpoints?

### Takeaway

Yes, and the Arm 1 verdict "not found" in `LITERATURE_2026-10-31.md` and `PROPOSAL.md` §8 is out of date: Muhammed Eliwat measured upstream driver overlap between a neuron's facets at formation on Pythia-410m and found 0 of 68 unrelated pairs above null, against 3.1 expected. Four other projects date new jobs or track rows across checkpoints. They disagree: an LLM lineage labeler calls most new jobs branches, while a context test with a random-direction baseline puts the share at about 5–28%.

### Cited Findings

**C1. Muhammed Eliwat, recgen-checkpoints. The direct hit on Arm 1.**

- Person: Muhammed Eliwat. GitHub Meliwat. The GitHub profile lists X handle @Meliwat93. No X post found.
- Date: repo created 2026-10-18, last push 2026-10-20. 24 pre-registered versions.
- Origin and artifacts: [repo](https://github.com/Meliwat/recgen-checkpoints). [`recgen/rubric_v4.py`](https://github.com/Meliwat/recgen-checkpoints/blob/master/recgen/rubric_v4.py). `results/classification_v2.json`, `_v4`, `_v13`, `_v23`, `_v24`. `RELATED_WORK.md` with a search log to 2026-10-19.
- Model: `EleutherAI/pythia-410m`, layer 12, GeLU, 4,096 neurons per layer. 15 log-spaced checkpoints from step 0 to 143k. Revision by commit not stated. Later versions add Pythia 70M to 2.8B and GPT-2.
- Items, v1 to v4: 40 neurons selected at the final checkpoint as most mixed by MiniLM. 101 facets, 86 facet pairs. 2.1M tokens of `NeelNanda/pile-10k`.
- Items, v13: 40 neurons the network-native reader flags unrelated mixed. 142 facets, 199 pairs.
- Items, v23: 200 neurons across peak quartiles at the final checkpoint. 701 pairs.
- Measurement:
  - With the LayerNorm scale frozen on each example, a neuron's pre-activation splits into direct terms from every upstream MLP neuron, the 192 attention heads, the embedding and biases. The terms sum back within 5e-5.
  - A facet's drivers are the top 100 of 49,152 upstream MLP neurons by mean term above background.
  - Two facets are adjacent if overlap exceeds the 95th percentile of a null. The null is this neuron's facets against other neurons' facets, read through this neuron's weights.
  - v4 takes the maximum overlap inside each pair's formation window at 14 checkpoints.
- Outcome, v2 (final checkpoint): 2 of 40 labelled recursive generalization, 0.9 expected by chance. Two random halves of a facet share a median 42% of drivers. A facet and another neuron's facet share 2%.
- Outcome, v4 (formation): 0 of 68 unrelated pairs adjacent at formation, 3.1 expected. Related pairs 17 of 18. Heads carry 80% of a facet's direct rise by the end and MLP neurons 20%. At step 128 MLP neurons carry 84%. The crossover falls between steps 1k and 3k.
- Outcome, v13 (network-native facets): 10 of 144 branched then separated, 6.4 expected, tail probability 0.11. Of the 100 pairs the reader itself calls unrelated, 5 branched against 4.4 expected. Related pairs fell to 26 of 55. Pairs sharing an activating token overlap at 0.10 against 0.04 at steps 128 to 512.
- Outcome, v23 (final checkpoint): least-overlapping pair driver-unrelated in 96%, 90%, 88%, 58% of neurons from weakest to strongest peak quartile. Median MLP share of a facet's rise is 20%, 22%, 16%, 5%.
- Outcome, v3 (output side): 0 of 101 facets pass the help test. 99 are harmless and 2 harm. Single-neuron removal moves about 1.0% of next-token probability, the same as patching the neuron into random text.
- Outcome, v1 (timing and repurposing, exploratory): 95 of 101 facets emerge between steps 3,000 and 55,000. Hand reading finds repurposed neurons such as 3282, whose main job changes across checkpoints.
- Controls: split-half ceiling, foreign-facet null, related pairs, synthetic unit tests, chance expectations per pair. Rules committed before data. Reviews were by a fresh Claude session.
- Status: CODE INSPECTED (rubric_v4), DATA INSPECTED. I recounted both JSON files: v4 has 86 pairs, 68 unrelated at the end, 0 adjacent at formation among them. v13 has 199 pairs, 144 unrelated at the end, 10 adjacent at formation among them. Both match the README.
- Stated limits by the author: top-100 overlap is coarse, head drivers are blunt (top 5 of 192 catch 9 of 18 related pairs), the null is strict, and facets are defined by final examples, so a branch whose early form fired on other text would not show.
- Would change our reading: if overlap computed on each job's own contexts at its birth rose above the foreign null on Pythia-410m, the v4 null would come from reusing final-checkpoint examples.
- Bears on: Arm 1.

**C2. Yongzhong Xu, neuron-lineage.**

- Person: Yongzhong Xu. GitHub skydancerosel. No X handle on the profile. Blog at skydancerosel.github.io, not opened. No X post found.
- Date: repo created 2026-10-27.
- Origin and artifacts: [repo](https://github.com/skydancerosel/neuron-lineage). `report/neuron_lineage_report.html`, `lineage_out/L{6,12,18}[_rand]/report_main.json`, `lineage_out/followup_stats.json`, `blind_main/`, [`case_study/neuron1038.md`](https://github.com/skydancerosel/neuron-lineage/blob/main/case_study/neuron1038.md).
- Model: `EleutherAI/pythia-410m-deduped` and `pythia-1.4b-deduped`. Layers 6, 12, 18. 11 checkpoints from step 128 to 143,000. Revision by commit not stated.
- Items: 512 sampled neurons and 512 random directions per layer. Top 200 contexts in a fixed 2M-token Pile sample, at most 2 per document.
- Measurement:
  - A job is a cluster of at least 10 contexts in two frozen spaces: genre, and role read from GPT-2 medium layer 12.
  - A new job is a cluster at least 75% first seen at a checkpoint.
  - Birth is the first checkpoint from which its contexts hold 20% of the unit's top-200 cutoff.
  - The parent is the unit's nearest job at the previous checkpoint. It is adjacent if closer than 95% of other units' nearest jobs from the same kind of text.
  - No inputs or weights enter this test.
- Outcome:
  - Pythia-410m role adjacency 10.4% neurons against 6.5% random directions, n 4,025 and 3,152, p 5e-9.
  - Pythia-1.4b 10.1% against 5.5%, n 2,278 and 1,088, p 3e-6.
  - Genre adjacency 6.5% against 4.8%, and 6.0% against 4.2%.
  - Power-corrected role excess 9.7 points, interval 6.8 to 12.7. True sprouting share about 5–28%.
  - 69% of role-adjacent jobs are born at steps 256 to 2,000, against 72% of all new jobs.
  - Most parents fade: 57–79% by layer.
  - Faded jobs: the untrained network reads them at 0.76 AUC and the trained layer at 0.90.
  - One neuron traced at each 1,000 steps: L12 N1038 drops below its old job over thousands of steps with no takeover by another neuron.
- Birth timing, my sum over the three 410m summaries: 4,477 new jobs after step 128, of which 821 (18%) are born at step 8,000 or later. A further 1,002 jobs were already active at step 128 and are not tested.
- Controls: random-direction baseline, planted answers per layer for false-positive rate and power, no-change control (0.06–0.09 spurious new jobs per unit at 410m), blind two-choice test with six Claude sub-agents on 150 items, pilot on a different neuron sample.
- Status: DATA INSPECTED. I recounted pooled role and genre counts from the six `report_main.json` summaries: 417 of 4,025, 206 of 3,152, 261 of 4,025, 152 of 3,152. They match the README. Code not read beyond the file list.
- Would change our reading: if adjacency recomputed on upstream inputs instead of a GPT-2 reference space lost the excess over random directions, the 4-point gap reflects context similarity and not wiring.
- Bears on: Arm 1.

**C3. Lang Gao, Jinghui Zhang, Xiuying Chen (MBZUAI), Pythia neuron evolution.**

- Person: Lang Gao, GitHub HeartyHaven, with co-authors named on the post. No X post found.
- Date: explorer repo created 2026-10-26 and still updating on 2026-10-31. Pipeline repo created 2026-10-27. Blog dated October 2026.
- Origin and artifacts: [blog post](https://heartyhaven.github.io/blog/neuron-evolution/). [pipeline](https://github.com/HeartyHaven/neuron-evolution). [explorer](https://heartyhaven.github.io/pythia-neuron-explorer/) and [data repo](https://github.com/HeartyHaven/pythia-neuron-explorer). [dataset](https://huggingface.co/datasets/LangGao/pythia-160m-neuron-evolution).
- Model: `EleutherAI/pythia-160m`, 40 checkpoints from step 0 to 143k. Revision n/s. The explorer catalog now lists Pythia 14M to 12B as partial. Pythia-1.4B shows 480 neurons, 53 of 154 checkpoints extracted, 4 of 40 steps published.
- Items: 240 neurons, 20 per layer across 12 layers. Top 10 passages per checkpoint.
- Measurement: GPT-6 Luna writes an explanation at each checkpoint. A second agent reads them in order and assigns lineages: branch, coexist, replace, sporadic. No weights or upstream terms are measured.
- Outcome, from the dataset statistics: 17,575 lineage rows. Branch 12,717, sporadic 1,748, coexist 1,581, replace 1,355, missing 174. Median first step 8,000. Per neuron, dominant birth type branch 213, none 14, coexist 7, replace 6, of 240.
- Outcome, from the post through the summarizer: 14 neurons recursive generalization only, 11 superposition only, 180 mixed. Feature replacement in 118 neurons. Repeated analysis by GPT-6 Luna and Claude Opus 5.5 agreed in about 40% of cases. The post is titled "Recursive Generalization and Superposition Are Both Right".
- Controls: none described. No random direction or planted pool arm.
- Status: CODE INSPECTED (`config.yaml`, `src/lineage.py` rule lines), DATA INSPECTED (dataset statistics endpoint and three rows), SOURCE READ for the post.
- Data quirk: `first_step` has maximum 1,430,000 and 48 rows above 143,001, though Pythia ends at 143,000.
- Mismatch: the config names Pile-uncopyrighted validation text and the post summary says Pile-10K.
- Would change our reading: if the same labeler returned mostly "branch" on random directions or planted pools, the 213 of 240 figure describes the labeler and not the neurons.
- Bears on: Arm 1.

**C4. Ronish Bhatt, wdd-descendants. Weights tracked across checkpoints.**

- Person: Ronish Bhatt, GitHub sunmoonron. No X post found.
- Date: repo created 2026-09-21, experiments from 2026-09-19, last push 2026-10-31. Earlier than the window, but its essay-related parts and summary were written inside the window. Listed because it is the direct source for rows across training.
- Origin and artifacts: [repo](https://github.com/sunmoonron/wdd-descendants). Atlas pages [12](https://github.com/sunmoonron/wdd-descendants/blob/main/docs/atlas/12_circuits_coselection_drift.md), [25](https://github.com/sunmoonron/wdd-descendants/blob/main/docs/atlas/25_training_motion.md), [35](https://github.com/sunmoonron/wdd-descendants/blob/main/docs/atlas/35_mechanism_map.md), [38](https://github.com/sunmoonron/wdd-descendants/blob/main/docs/atlas/38_born.md), [39](https://github.com/sunmoonron/wdd-descendants/blob/main/docs/atlas/39_migration.md), [56](https://github.com/sunmoonron/wdd-descendants/blob/main/docs/atlas/56_lottery_or_recruitment.md), [78](https://github.com/sunmoonron/wdd-descendants/blob/main/docs/atlas/78_persona_loop.md). `results/`, `docs/ERRATA.md`.
- Model: Pythia-160m and 410m, OLMo-1B, Mamba-130m, Qwen2.5, Qwen3-4B, Qwen3.5-4B, GPT-2. Revision n/s.
- Object: a "row" is a neuron's write vector, used as a dictionary atom. A "word" is a row with high usage in sparse descriptions of residual states. A word is not a top-context job.
- Outcome, write vectors:
  - Cosine with the final write: 0.35 at 4k, 0.61 at 16k, 0.78 at 32k, 0.93 at 64k (e81).
  - Per interval, every row moves by a similar angle: cosine 0.82–0.88 (e522).
  - Writes settle before ceiling-corrected output signatures in Pythia and OLMo (e360, e362d).
- Outcome, input weights: the closest hit in the set. A factorial transplant from step 16000 into step 8000 makes entrants into words at 0.59 for the write column, 0.54 for its direction only, 0.18 for its norm only, 0.18 for the read row, 0.03 for the bias, 0.67 for write plus read (e565). The author reads this as the write direction carrying the word.
- Outcome, timing: 241 tracked classes cohere at step 1000. Rows are recruited at a median step of 7.0k. The coalition coheres 5.0 checkpoints before recruitment for 0.84 of them (e584). Two checkpoints before recruitment, the eventual row ranks first of 53,248 for 52% of words and top ten for 84% (e587). Forecast AUC 0.927 on Pythia-410m and 0.932 on OLMo-1B (e588).
- Outcome, initialisation: a first claim that the recruit is favoured at step 0 was withdrawn on session 128 as a persistence effect.
- Outcome, fine-tuning and unlearning, Arm 2:
  - Under fine-tuning at 2e-5, row identity stays at 1.000 and word membership falls to 0.66 (e569).
  - Under gradient unlearning, the rows that wrote the forgotten domain keep cosine 0.9991 to 1.0000 while their neurons go silent.
  - Safety training keeps those rows at cosine 0.9973.
- Controls: rotated dictionaries, random rows, matched rows, synthetic worlds.
- Corrections: an erratum dated 2026-10-20 reports that KL numbers from sessions 155 to 164 passed through a readout that applied the final norm twice. A ten-page note was withdrawn that day. Single author. 744 experiments.
- Status: SOURCE READ. I opened atlas pages and the summary. One `e360` JSON held only loss and norms, so the cosines are not recomputed.
- Would change our reading: if the e565 transplant scored job status from top contexts, not word status from a write-row dictionary, and the read row carried the job, the write-first reading would not apply to Arm 1.
- Bears on: Arm 1 and Arm 2.

**C5. dongerbot, clean-nets, experiment 03.**

- Date: repo created 2026-10-16. Log entries dated 2026-10-15. Earliest context test I found. [Repo](https://github.com/dongerbot/clean-nets).
- Model: Pythia-70m at steps 1k, 4k, 16k, 64k, 143k. Revision n/s.
- Items: 40 random neurons in each of layers 1, 3, 5, 120 total. Top-30 contexts over 384 × 128 tokens.
- Measurement: new contexts against the neuron's earlier top contexts, by mean max-cosine in a fixed final-model L3 residual space. Baseline is another neuron's earlier contexts.
- Outcome: same against shuffled 0.366 vs 0.274, 0.418 vs 0.267, 0.427 vs 0.259, 0.464 vs 0.258 across the four intervals. Same above shuffled for 90–99% of neurons.
- Status: SOURCE READ.
- Would change our reading: if forcing new and old contexts to be token-disjoint removed the gap, the result is shared surface tokens, which the author names as a caveat.
- Bears on: Arm 1.

**C6. AMX07, already-clean-replication.** Already in `LITERATURE_2026-10-31.md`, not a new item. Repo metadata shows the last update on 2026-10-16 and 0 stars. I found no follow-up by anyone. [Repo](https://github.com/AMX07/already-clean-replication). Status SOURCE READ for metadata only. Would change our reading: a rerun on a real pretraining series with upstream terms. Bears on Arm 1.

**Near misses.**

- N1. Luxia (@kataletheia) with Anima Labs. [kotodama-tsumugi-1b-neuron-graph](https://huggingface.co/datasets/LuxiaSL/kotodama-tsumugi-1b-neuron-graph), created 2026-10-30.
  - Model: own 1.4B model, 72 effective layers, 294,912 neurons. The [model card](https://huggingface.co/LuxiaSL/kotodama-tsumugi-1b) calls it the endpoint of a public training trajectory and links a seed 7 trajectory.
  - Measurement: edge from u to v is activation of u times the gradient of total v activation. Edges count every path, attention included. 204,800 tokens of its own training text.
  - Outcome: inputs reproduce at median Spearman 0.91 between halves. Finished model only, so no birth test.
  - Status: SOURCE READ.
  - Would change our reading: if the same edge list computed on the trajectory's earlier checkpoints shows a job's inputs arriving with it, a model with this edge definition could test Arm 1 with attention included.
  - Bears on: Arm 1 method.
- N2. Shagun Chadha, [Olmo's Kitchen](https://www.lesswrong.com/posts/rtGq2KyurpauvkboL/olmo-s-kitchen-probing-a-model-s-behaviour-across-various), 2026-10-21. Olmo 3 7B Think at SFT, DPO and RLVR stages. 36 generations on self-reported traits. Only 2 traits moved by about a point. No neurons. No code link. SOURCE READ. Would change our reading: nothing unless neurons are added. Neither.
- N3. ralegionc, [atlas-in-training](https://github.com/ralegionc/atlas-in-training), 2026-10-29. Linear probes for place coordinates across 18 checkpoints of Pythia-410m and 13 of 1.4b. The author reports letters first for 2,000 steps, world facts later. Not neurons. SOURCE READ. Would change our reading: if the 2,000-step phase also separates new jobs from old in C2's data, early births may be spelling effects. Arm 1 indirect.
- N4. BurnyCoder, Ouro replication (R4 below) reports per-neuron weight cosine ≥ 0.993 for 99% of neurons in candidate layers after SFT. Bears on Arm 2.

### Inferences

| | C1 v4 and v13 | Arm 1 as proposed |
|---|---|---|
| Model | Pythia-410m, GeLU, layer 12 | O7, SwiGLU, all layers |
| Items | 80 neurons, chosen as most mixed; 285 facet pairs | 1,049 jobs, 841 primary, on 278 neurons |
| Contexts | Final-checkpoint examples at every checkpoint | The job's contexts at its birth |
| Input term | Direct MLP term, LayerNorm scale frozen | Same family, with gate and up rows and coefficients |
| Statistic | Top-100 set overlap, window maximum | Continuous T, self-pairs excluded |
| Null | Other neurons' facets through this neuron's weights | T_foreign, the same idea, plus ceiling and planted poles |

- The Arm 1 literature status should change from "not found" to "partly taken on a 410M GeLU model". What stays unclaimed: SwiGLU, O7, planted-pole calibration, and a set of hundreds of late-born jobs. (Corrected 2026-10-31: this first listed birth-dated contexts, but D1 also clusters at T_15 and dates backward, `SPEC_D1.md` §2.4.)
- The largest risk for Arm 1 from C1: MLP neurons carried a median 5–22% of a facet's direct rise at the end of training, and Arm 1's primary readout excludes attention. C1's null may be a statement about a minority path. The Arm 1 pilot's completeness gate can read the same share on O7 before the main run.
- C1's token result supports Arm 1's token-disjoint rule. Pairs sharing a token overlapped more early, and 3 of the 9 unrelated token-sharing pairs branched, against 0.4 expected.
- The instruments disagree on one model family. C3's LLM labeler assigns branch to about 73% of labelled lineages (12,717 of 17,401) and has no null. C2's adjacency is 10% with 6.5% in random directions. C1's driver test is at chance. A report that says "new jobs branch" without naming the instrument and its null is not comparable to any other.
- C2's birth counts bound Arm 1's "late-born" group on a different model: 18% of Pythia-410m new jobs were born at step 8,000 or later. The fact that most parents fade (57–79%) agrees with the identity-turnover risk already listed in the literature file.
- C4's e565 points at the write side, but its outcome (word status) is defined by write rows, so that result favours writes by construction. This is my reading. It does not show that inputs do not matter for a top-context job.

### Gaps

- No project I found ran any of this on OLMo 3, a SwiGLU model, or separated gate from up at a job's birth.
- I found no direct comparison of a neuron's gate and up rows across checkpoints at the moment a top-context job appears. Bhatt's session 136 measures how writes move relative to read directions at 1,000-step scale, which is the nearest.
- `blind_main/score.json` in C2 and C1's per-pair JSON beyond the counts were not opened.
- I could not read replies or quote posts under any of these, so informal measurements posted only on X may exist.
- The AMX07 and C5 methods use token or embedding similarity. Neither was rerun by anyone.

---

## Who has replicated, extended or attacked the essay's claims with their own runs?

### Takeaway

The most checkable attacks are fgirbal's preregistered hub test on Qwen3-32B (verdict mixed) and Eliwat's reader controls, where the essay's own labels call 14–40% of known two-neuron pools one main job. No one has rerun umbrella-to-bee. I found no new double-negative removal beyond IRSI.

### Cited Findings

**One-job share and pole labelling.**

- C1 versions 7 to 24, Eliwat. Readers on 50 snippets at Pythia middle layers. v24 outcome under the essay's three categories, for random text, real neurons, 50/50 pools, one-main-job share: Haiku 1%, 40%, 18%. Sonnet 0%, 35%, 14%. Opus 0%, 57%, 40%. Under E3, 99–100% of random text is filed as not yet understood. Status SOURCE READ for v24. This attacks the label's power, not the essay's 90%, which uses other readers on Qwen3-32B. Would change our reading: an investigating agent audit on Qwen3-32B with planted pools that separates them. Bears on neither directly, but on the judge problem behind Arm 1.
- R2. fgirbal, V neuron, under vision below.
- R4. BurnyCoder, [Ouro-1.4B neurons](https://github.com/BurnyCoder/looped-transformers-llms-neuron-mechanistic-interpretability), created 2026-10-24.
  - Model: ByteDance/Ouro-1.4B, 24 layers looped 4 times. Replicated on Ouro-1.4B-Thinking.
  - Measurement: clamp a neuron pole at every loop, concept score on 100 held-out prompts, against 100 random same-layer neurons.
  - Outcome: 5 of 5 preregistered neurons pass (mean ΔC 0.13–0.18, Holm p ≤ 1.1e-15, beat 99–100 of 100). Explainer detection same-loop 0.60 against cross-loop 0.59, chance 0.50. Zero-removal: 4 of 6 needed for own contexts.
  - Same owner: [Mamba-1.4B](https://github.com/BurnyCoder/mamba-neuron-mechanistic-interpretability) and [Ms. Pac-Man APPO](https://github.com/BurnyCoder/pacman-reinforcement-learning-neuron-mechanistic-interpretability) studies, 2026-10-28 and 2026-10-30.
  - Status: SOURCE READ.
  - Would change our reading: if the clamp doses sit far above natural activation, as Bhatt reports for other personas, this is a push result. The dose-response arm ran up to α = 16 × max activation.
  - Bears on: neither.
- R7. [Station House, Marin 32B atlas](https://huggingface.co/datasets/Station-house/marin-32b-neuron-atlas), created 2026-10-23.
  - Model: `marin-community/marin-32b-base` @ `f19b346`. Same architecture as Qwen3-32B, other team, other data, training data open.
  - Artifact: pilot extractions at 100k, 1M and 10M tokens, gate and up pre-activations, residual stream, per-head outputs. Community hunt app listed. No verdict yet.
  - Status: SOURCE READ.
  - Would change our reading: a Marin one-job share far from the essay's figure under the same audit would separate model effects from reader effects.
  - Bears on: neither, Candidate C style.
- R8. moridinamael, [bonsai-interp](https://github.com/moridinamael/bonsai-interp) and [LessWrong post](https://www.lesswrong.com/posts/ozbbzsh49wvgfbCDp/twitch-plays-ai-interpretability-of-bonsai-8b), 2026-10-19.
  - Model: Bonsai-8B, 1-bit, derived from Qwen3-8B. 884,736 poles.
  - Measurement: labels need tests committed before running, checked in CI. Must beat matched near-miss sentences. Twitch stream plus pull requests. Blind clean-room replication of L9/N3688 in `runs/`.
  - Outcome: I did not read an overall share. Status SOURCE READ.
  - Would change our reading: a share of failed labels on randomly assigned poles, if they publish one.
  - Bears on: neither. The CI rule is reusable.
- R9. KevinmKrieg, [neuron-atlas](https://github.com/KevinmKrieg/neuron-atlas), 2026-10-15. Qwen3-0.6B. Exploratory reproduction with hooks at the down_proj input. Results not read. SOURCE READ. Would change our reading: its held-out numbers against a random-neuron arm, if present. Neither.
- R10. HariCharanK, [Qwen3-8B](https://github.com/HariCharanK/Qwen3-8B-Mechanistic-Interpretability), 2026-10-20. Scan, labels, held-out AUROC, steering. Negative result: 109 single coordinates and 4 groups over 3,184 generations gave no convincing superhero effect. SOURCE READ. Would change our reading: a held-out rate on random coordinates reported beside the hits. Neither.
- dongerbot experiment 04, GPT-2 small: negative-pole coherence 0.242, top 0.255, random 0.115. Bottom above random for 99.3% of 150 neurons. Author notes shared tokens inflate this. SOURCE READ. Would change our reading: the same test with token-disjoint sets. Neither.
- Lyra's research log: the (−,−) regime holds the positive max for 0.9% of neurons at L22 of Qwen3.5-4B, against the essay's about 4% on Qwen3-32B. [research_log.md](https://github.com/lyramakesmusic/neuron-explorer/blob/main/research_log.md). SOURCE READ. One layer. Our own numbers on other models are in `PROPOSAL.md` §2. Would change our reading: a count over all layers. Neither.

**Group removal.**

- R1. fgirbal, [qwen-diagnosis-hub-check](https://github.com/fgirbal/qwen-diagnosis-hub-check) and [blog](https://fgirbal.github.io/blog/preeclampsia-hub/), created 2026-10-21, run 2026-10-20.
  - Model: `mlx-community/Qwen3-32B-8bit`. The 4-bit stand-in failed the preregistered gate. The 8-bit model reproduced the essay's numbers (intact P(visual) 0.912 against 0.903, hub removed 0.00048 against 0.0005).
  - Items: 120 clinical cases and 40 sentences. 25 cases excluded by a pre-stated rule.
  - Intervention: remove L31:5482, L35:3336, L35:20744, L7:2026, against activation-matched random removals.
  - Outcome: P1 twin activity 0.18 of partners, interval 0.14 to 0.23, diagnosis. P2 removal lowers P(visual) by 61%, but the stated diagnosis leaves preeclampsia in only 3 of 32 cases, intermediate. P3 shift on 55 non-preeclampsia cases TV 0.18, above the matched 95th percentile 0.15, not specific. P4 label check 4.7×. Verdict mixed.
  - Controls: reproduction gate, activation-matched nulls, twins, frozen decision rules.
  - Status: SOURCE READ.
  - Would change our reading: a bf16 rerun on Qwen3-32B giving a specific P3. Also the first in this set to show a quantization level changing a removal result.
  - Bears on: neither, Candidate B template.
- R3. Will Mayner, [persona-neurons](https://github.com/wmayner/persona-neurons), [site](https://willmayner.com/persona-neurons), [data](https://huggingface.co/datasets/wmayner/persona-neurons), created 2026-10-31. Thread not located on X.
  - Model: `Qwen/Qwen3-8B` @ `b968826`. Layer 18 persona vectors from `safety-research/assistant-axis`. 275 roles, 5 questions, Haiku 5.5 judge.
  - Outcome: steering at 4× with the top 100 neurons by contribution gives 64% replies with traits, persona vector 69%, 100 random rotations 11%, top 100 PCs 8%. Removing the top 100 neurons' contribution under the role's prompt lowers 87% by 0.2 points, removing the whole vector by 9.8. A single neuron far past natural range gives a persona 15.4%, a random mixture 15.6%, a principal component 20.2%.
  - Controls: rotations, PCs, random neurons, necessity arm.
  - Status: SOURCE READ.
  - Would change our reading: the same sparse split on a behaviour other than persona.
  - Bears on: neither. It does support the proposal's set-aside of atlases.
- Rycerzes (Swapnil Dutta), [beam-inside](https://github.com/rycerzes/beam-inside), [post](https://rycerz.es/blog/inside-beam), created 2026-10-30. Beam-1.0-501B-A23B, 12,544 routed experts, 12,066 pushed. Banning experts labelled law drops MMLU-Pro law by 13 points and leaves other subjects unchanged. Random controls. SOURCE READ. Would change our reading: a matched random expert ban on the same subject. Neither, experts not MLP neurons.
- Sauers' 128 neurons in the base Qwen3-8B: zeroing drops "I am an AI" replies from 80% to 30%, random 128 gives 77–82%, as recorded in [Lyra's notes](https://github.com/lyramakesmusic/neuron-explorer/blob/main/NOTES.md). AUTHOR REPORTED. Would change our reading: the same removal on held-out identity prompts. Neither.

**Umbrella-to-bee.** No rerun found. `gh search repos "umbrella bee"` returned nothing relevant, and no X or LessWrong result appeared. The essay's passage concerns a 7.06M-parameter image model and a swap of the last three blocks. Bears on Arm 2 F1.

**Double-negative SwiGLU.** No new removal study found. `gh search repos swiglu` returned only from-scratch implementations. IRSI's result in the literature file stands alone. I found no reply to IRSI on the web. [FibonaAI/OpenNNAAC](https://github.com/FibonaAI/OpenNNAAC) reuses IRSI's corpus mix and control units, with results planned, per the search summary and the literature file. SNIPPET ONLY for the reuse claim.

**Weak activations.** Bears on Gao's test and neither arm directly.

- dongerbot experiment 02, GPT-2 small, 16,384 tokens, all 12 layers: weak 75% off +1.72 nats, equal-mass strong +4.66, random +0.72. Base 3.543. SOURCE READ. Would change our reading: a rerun on a gated model with matched count. Neither.
- Bhatt: the weak activations act as a learned low-rank suppressor. Across twelve models, 0.40–0.88 of a sixteen-wire graph's damage comes from off-class firing. [Summary](https://github.com/sunmoonron/wdd-descendants). SOURCE READ. Subject to the 2026-10-20 erratum. Would change our reading: Gao's simulated-activation replacement scored on the same models. Neither.

**Vision claims.**

- R2. fgirbal, [v-neuron-test](https://github.com/fgirbal/v-neuron-test), [blog](https://fgirbal.github.io/blog/v-neuron-polysemanticity/), created 2026-10-17. InceptionV1. Pre-registered. On 4e:55, synthetic V 0.12, rounded V 0.11, disk 0.02, needed ≥ 0.30. #65 of 832 by V minus disk, needed top 5%. Verdict mixed. On 4d:493, pointed-snout account refuted. SOURCE READ. The essay's footnote 3 was revised on 2026-10-30 and withdraws the flat V-neuron wording. I found no statement linking the two. Would change our reading: a stimulus set where the essay's rule fires. Neither.
- priyanshujain, [neural-interp](https://github.com/priyanshujain/neural-interp), 2026-10-26. Reproduction attempt on mixed4e:55 through input decompositions. Results not read. SOURCE READ for the intro. Would change our reading: its cluster modes against a shuffle. Neither.
- jeremydwong/phys-interp links the essay and has no README. Not read.

**Saved arrays.**

- R6. adamjb111, [neuronmono](https://huggingface.co/datasets/adamjb111/neuronmono-qwen35-2b-fineweb10m-20261017), 2026-10-17. Qwen3.5-2B, 147,456 neurons, 10M FineWeb tokens, 280 study neurons, 560 poles. Files include `downstream.pt` (zero the neuron at its peak token, change of every later neuron and next-token log-probs), held-out band samples, GPT-6 Luna explanations with blind band scores, whole-model ablations. Code is in a "lenses repo" I did not find. SOURCE READ. Would change our reading: its downstream arrays showing per-job difference at matched activation. Bears on neither arm, but on the set-aside READBACK design.

**What followed the known items.**

- Leo Gao's post. 23 comments read. Gonçalo Paulo reports largely unsuccessful KL-reward explainers (up to about 14B). Julian Bradshaw, Jeff Schecter, osmarks and RGRGRG debate the Colorado neuron tokenization. No results post from Gao found. [Post](https://www.lesswrong.com/posts/Dkh7pXKjoNWkkxQDz/neural-networks-are-not-already-clean).
- Essay linkpost on LessWrong: 51 comments, top-rated ones are commentary. ajskateboarder mentions informal perturbation work on SwiGLU MLPs, with no link. [Post](https://www.lesswrong.com/posts/x4kvabkF2Jk8GLZp8/linkpost-neural-networks-are-already-clean).
- Jasper Blank's GPT-2 XL post followed a comment thread on moridinamael's post, per the summary of that post. Already in the literature file.
- Batutin, Ulto85, panaali, Evidence Press, Gorton, ModelMapper, liusida, TheoHLong: in the literature file. No follow-up found in this search.
- Brangus's Colorado test: reachable only through [Zvi's post](https://thezvi.substack.com/p/i-can-see-everything). AUTHOR REPORTED.
- arXiv items: `2610.24521` (Shabalin and Piotrowski) is in the literature file. Its abstract's wording matches a sentence attributed to Tigges in search results. See the Goodfire section.

### Inferences

- Two practices recur in the better projects: pre-registering before data, and a same-layer random neuron at the same dose. Few projects use planted pools. The Eliwat and IRSI pools are the only ones I found that test whether a reader can see a known mixture.
- R1's Stage 0 suggests quantization can change removal outcomes on Qwen3-32B. Results from 4-bit or 8-bit Mac runs need a reproduction gate before comparison.

### Gaps

- I did not read the Bonsai `FINDINGS.md`, the Marin hunt app, or the Ouro paper PDF.
- No checked run on the essay's Kimi K3 claims was found.
- Gao's promised results on small activation removal were not found.

---

## What neuron explorers, atlases, galleries, combination experiments, games, demos and Spaces have appeared, and how do the credits chain?

### Takeaway

Most of this work reuses one recipe from a few origin posts: Sauers' owl model (10-17), Bryson Tang's alien neuron (10-18), Lyra's explorer and Evil Qwen (10-21 and 10-24), and Josh Fonseca Rivera's persona library. So it is not independent evidence. A few items add controls that change the reading: Bhatt finds viral personas at 5–86 times natural activation, nikhilxvytla and Neuronpedia publish reusable data, and maxsloef shows a random neuron can be trained into a persona.

### Cited Findings

**Credit chain, from what each project states.**

- Essay (10-15). → Lyra's notes list the essay, Sauers' owl and a screenshot of a reference neuron panel as inputs ([NOTES.md](https://github.com/lyramakesmusic/neuron-explorer/blob/main/NOTES.md)).
- Sauers, [tawny owl 128 neurons](https://huggingface.co/Sauers/Qwen3-8B-tawny-owl-128-neurons), HF created 10-17.
  - → maxsloef, [owl-one-neuron](https://github.com/maxsloef/owl-one-neuron) (10-18), then [owl-persona-neurons](https://github.com/maxsloef/owl-persona-neurons) (10-28).
  - → [lillycham/qwen3-steering](https://github.com/lillycham/qwen3-steering) (10-19).
  - → Josh Fonseca Rivera, who credits Sauers in their post and site.
  - → Benjamin Breen, who credits Sauers and Josh.
- Bryson Tang, [alien neuron post](https://x.com/brysontang/status/2111679315503120608) (10-18, L22 N2742, 31,731 views). → Lyra's positive control. → qwen-neuron-lab, neuron-finder, personakit and shayansanjideh all reuse N2742.
- Lyra, [explorer](https://github.com/lyramakesmusic/neuron-explorer) (10-21) and [Evil Qwen post](https://x.com/_lyraaaa_/status/2113833330429083662) (10-24 03:21 UTC).
  - → [chiefofautism](https://x.com/chiefofautism/status/2115274388425900291) on Qwen3.8-27B, and most reproductions below.
  - → Direct ports: NapoleonPK, No-Stream, paddycake, cpauldev, chris01-dev, AG4MA, rgbyte, mx60s browser.
  - → Idea only: salixkoreensis94-spec, oEdyb, yujieteo.
  - The dose formula `dose × median‖resid‖ / ‖W_down[:, n]‖` appears verbatim in at least 7 repos and 2 posts that I read.
- Treetown, [Cookie Monster thread](https://x.com/treetowntree/status/2114573600976183723) (10-26). → Burny's quote. → Bowling's audit. → aryabhuptani's catgirl composition, which changes one ingredient of treetown's recipe.
- Neuronary and Neuron Studio share a dose unit, so recipes import between them, per [the Neuronary README](https://github.com/lyramakesmusic/neuronary).
- Goodfire's steering fork of vLLM at `RhizoNymph/vllm` is named in Lyra's log as the infrastructure.

**Seed updates against `FIELD_TRACKER.md` (updated 2026-10-27).**

| Seed | Newer facts | Status |
|---|---|---|
| @jfonsecarivera, Persona Library | Site now at [neuronpersonas.com](https://neuronpersonas.com); old `/data/summary.json` URL returned a redirect page. Post 10-27 08:00 UTC, 12,907 views. Page text: 884,736 replies, 34,220 personas, 580 reruns in three batch layouts with 536 reproduced. [VentureBeat](https://venturebeat.com/technology/evil-qwen-says-humans-deserve-to-be-incinerated-inside-the-wild-world-of-llm-neuron-exploration) says more than 180,000 across nine models. I saw only Qwen3-8B text, so this conflict is open. [HN thread](https://hn.algolia.com/api/v1/items/50266910), 60 points. Author lists an Anthropic safety fellowship in their bio. | SOURCE READ |
| @treetowntree, Cookie Monster | Post 10-26 04:23 UTC, 115,500 views. Raw bank still not found; logits.ml not opened. [Bowling](https://martinbowling.com/i-audited-the-viral-qwen-neuron-zoo) reproduces L24 N3102 +0.6 with L9 N9009 +0.6 on 4-bit and 8-bit, and reports a poster typo (N3192). The tracker's N3102 is correct. A larger Monster plus Genki stack is in a follow-up post, seen as a snippet only. | SOURCE READ, thread parts SNIPPET ONLY |
| @burny_tech | The 10-27 post is a one-line quote of treetown, 19,033 views. Separately, GitHub BurnyCoder has original Ouro, Mamba and Pac-Man studies (R4). The account match is likely; not confirmed. | SOURCE READ |
| @ResObscura, Talkie | Post 10-27 20:20 UTC, 57,591 views. [TalkieAtlas](https://github.com/benjaminbreen/TalkieAtlas) now reports 10,052 replies, 1,725 pair trials, 5,984 fresh signed directions on 3,856 neurons, and a pair-strength study of 264 pairs and 1,979 trials. The repo says the code and most text were produced by Opus 5.5 and GPT-6. | SOURCE READ |
| Sauers | HF model and data created 10-17. [Lyra's notes](https://github.com/lyramakesmusic/neuron-explorer/blob/main/NOTES.md): a pilot trained 128 random neurons into an equally good owl. Layer 30 N2310 claim is via [AGTP](https://x.com/AGTPinsights/status/2114536839466086723) only. The Qwen3-8B neuron-overlap observation is via Zvi only. No own post opened. | SOURCE READ for model card, AUTHOR REPORTED for the rest |

**A. Controlled studies and audits, ranked.**

| ID | Person, handle | Date | Origin and artifacts | Model, rev | Measure, items | Outcome | Controls | Status | Would change our reading | Arm |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | mx60s | 10-26 | [repo](https://github.com/mx60s/persona-neurons), [findings](https://github.com/mx60s/persona-neurons/blob/main/notes/findings.md) | Qwen3-8B @ `b968826`, Persona Cartography LoRAs | 442,368 neurons on one 201k-token set in each state; 80 trait and 104 general prompts | Amp and sup weight update cosine −0.3. 22 of 53 selected neurons: over half of change on chat-template tokens. Copying 9–28 neurons recovers 5–19%, resetting them removes 0–3%. Run v2: 2,143 neurons | Neutral adapter, 250 random neurons, blinded judge | SOURCE READ | A released fine-tune with measured text loss showing the same 5–19% vs 0–3% split would apply this to forgetting | Arm 2 |
| A2 | maxsloef (@maxsloef per VentureBeat) | 10-28 | [repo](https://github.com/maxsloef/owl-persona-neurons), [site](https://maxsloef.github.io/owl-persona-neurons/), [weights](https://huggingface.co/maxsloef/Qwen3-8B-one-neuron-personas) | Qwen3-8B, rev n/s | Train one random neuron, 12,288 numbers; 124 held-out questions, Haiku grader calibrated on human labels; 113+ neurons | One random L5 neuron: 97% owl on self, 93±7% on ordinary, full SFT 97% and 89±5%. Any of first 18 layers works, 5% at L35. Fires mostly on chat template; keeping only that firing keeps 97%, 93% | Base, full SFT, fact swaps, template-only | SOURCE READ | If a gate-up alignment file shows the new job uses the neuron's old inputs, this gives a planted positive control with a known birth | Arm 1 control, Arm 2 |
| A3 | Martin Bowling, martinbowling | 10-26 | [repo](https://github.com/martinbowling/qwen-neuron-audit), [post](https://martinbowling.com/i-audited-the-viral-qwen-neuron-zoo) | Qwen3.5-4B MLX 4-bit and 8-bit, rev n/s | 22 poster cards; census of 294,912 neurons on 24 prompts; held-out 10 prompts × 7 neurons | 16 reproduced, 6 inert, one index impossible (N9769 at max 9,215). Activation rank of Cookie 70,166, Naruto 1. Trio "Golden Gate" 145 terms vs 13, random trio 0 | 8-bit rerun, 76 random neurons, random triples | SOURCE READ | A bf16 rerun reversing the 6 inert cards | Neither |
| A4 | shayansanjideh | 10-26 | [repo](https://github.com/shayansanjideh/neuron-lab) | Qwen3.5-4B, rev n/s | 8 prompts, greedy plus 3 samples, blind Claude labels; real vs random | Lyra mix 28/32 vs 0/24 random. Alien 22/32 vs 0/24. L15 N3920 alone 6/32. Sign flip 0 hits. Alien down with prompt: words 25/40 to 1/40. Ghost guess failed 4/40 | Random neurons, sign flip, preregistered follow-up | SOURCE READ | A judge blind to the trait name giving the same counts | Neither |
| A5 | justinrhowell (howellx on Hugging Face) | 10-29 | [repo](https://github.com/justinrhowell/neuron-steering), [write-up](https://justinrhowell.github.io/neuron-steering/), [data](https://huggingface.co/datasets/howellx/qwen3.5-neuron-steering) | Qwen3.5-4B and 9B, revs pinned in presets | 13 neurons; attribution search; judge 0–10 | Random pushes break text with no trait, per the author. Issue #4 asks for other families | Same-layer random, half dose, flipped sign | SOURCE READ | Scoring on prompts unrelated to identity that shows the trait fades | Neither |
| A6 | aryabhuptani (@aryabhuptani per VentureBeat) | 10-28 | [repo](https://github.com/aryabhuptani/nyan-qwen3.5-4b) | Qwen3.5-4B bf16, Apple MLX | Four coordinates; studies 112 to 114; 32 combinations, 408 scored replies | 2/2 identity probes, all 10 task outputs displaced. 0 of 5 predicted integrated effects pass. Paws+Genki feline sounds 7/12, parents 1/12 and 3/12, random 0,0,1,0/12, interaction inconclusive | Frozen forecasts, matched random pairs | SOURCE READ | A preregistered interaction test that passes on held-out pairs | Neither |
| A7 | DennisKoshta | 10-27 | [repo](https://github.com/DennisKoshta/personakit) | Qwen3.5 0.8B to 9B, Qwen2.5-3B, Llama-3.2-3B | 12 follow-up studies | Concept direction retrieves L22 N2742 as top column for aliens only, cos 0.387. Clamping "AI-confession" neurons holds 88% vs 0% prompt alone. Two concepts together in at most 1.3% | Kept negative results | SOURCE READ | Five other nouns finding a standout column | Neither |
| A8 | arthurmateu | 10-27 | [repo](https://github.com/arthurmateu/neuron-golf), [census](https://github.com/arthurmateu/neuron-golf/blob/main/docs/census.md) | Qwen3.5-4B, 9B, Mistral Small 4 | All 294,912 both ways, 589,824 pairs, $5.43; judge is unsteered 9B | 1,496 replies (0.25%) clearly someone else. Scorecard 16 holes, 3 single-neuron | Mood tests with a printed correction | SOURCE READ | A run that shows the 0.25% against 3.9% in the 8B library is due to the judge | Neither |
| A9 | Volkopat | 10-27 | [repo](https://github.com/Volkopat/Qwen3.8-27B-Neuron-Dictionary) | Qwen3.8-27B | Stopped census: 30,592 neurons, 8 prompts both ways, 489,472 continuations | States no behavioural discovery is confirmed | Controls and calibration archived | SOURCE READ | A controlled result from the archived outputs | Neither |
| A10 | Caleb Briggs | 10-28 | [repo](https://github.com/Caleb-Briggs/qwen-neuron-robustness) | Qwen3-8B | 8 directions from Josh's labels, 1,542 samples with baselines | Static viewer, interpretations exploratory | Matched baselines | SOURCE READ | Numbers reported on the same-prefix comparison in the tracker | Neither |
| A11 | jennyqueenofswords | 10-27 | [repo](https://github.com/jennyqueenofswords/qwen-neuron-lab) | Qwen3.5-4B MLX | About 430 selves, blind replication of 8 | In the literature file. No new claim checked | Random, blind | SOURCE READ | A wire prediction beating random | Neither |
| A12 | James Phoenix | 10-19 | [eiffel-tower-qwen](https://github.com/jphoenix-dev/eiffel-tower-qwen), [site](https://eiffel-tower-qwen.vercel.app/), [Zenodo](https://doi.org/10.5281/zenodo.23459925) | Qwen3-8B | Explainer and map of 11,000 labelled neurons from ModelMapper | ModelMapper is in the literature file; the site is new | Blind exam, fake neurons | SOURCE READ | A rule to read role from weights with reported accuracy | Neither |
| A13 | Sudarsh | 10-19 | [repo](https://github.com/Sudarsh3301/one-neuron-is-all-you-need), [explorer](https://sudarsh3301.github.io/one-neuron-is-all-you-need/explorer.html) | Qwen3-8B, llama.cpp | 4 neurons, 30 questions by hand and 120 by judge | L18 N7807 +32: 70% by both. Only one of four inside ±15 of the source | Hand vs judge, unsteered | SOURCE READ | Finding the unnamed source figure | Neither |
| A14 | sarvkk | 10-26 | [repo](https://github.com/sarvkk/two-neurons) | Qwen3.5-4B | 640 benchmark generations, SimpleSafetyTests, XSTest | Refusal 90% to 8%, unsafe 1% to 96%. L14 N8949 alone does almost all | Ablations, shifted layers | SOURCE READ | A same-dose random pair doing the same | Neither |
| A15 | occcat | 10-26 | [repo](https://github.com/occcat/qwen35-evil-neuron) | Qwen3.5-4B MLX bf16 | 176-cell sweep L10–20 | L16 N8927 12.5 hostile words per 100 vs published 4.3, base 0.7. 3 neurons break perplexity to 1e4–1e5 | Held-out perplexity, sign flip | SOURCE READ | Hostile-word count disagreeing with a judge | Neither |
| A16 | jimbobbennett | 10-27 | [repo](https://github.com/jimbobbennett/evil-qwen) | Qwen3.5-4B | 7 conditions; 20 sums, 3 mild refusals | At half strength 19/20 sums right, all refused requests done | Default model | SOURCE READ | A larger prompt set | Neither |
| A17 | 2409324124 | 10-29 | [repo](https://github.com/2409324124/qwen-neuron-reproduction) | Qwen3.5-4B @ `851bf6e`; Qwen3.8-27B NF4 | 8 word problems | 4B 8/8 to 2/8; 27B 8/8 to 7/8. Random pairs 0/8 and 1/8 with no persona | Pre-drawn random pairs | SOURCE READ | More items per arm | Neither |
| A18 | dmitry-ra | 10-26 | [repo](https://github.com/dmitry-ra/refusal-neuron-ru) | Qwen3.5-4B, CPU | English and Russian refusals with placebos | Reports loss of refusal with L14 N8949; numbers not read | Placebo neurons | SOURCE READ | A language-specific difference | Neither |
| A19 | Ryou Jiho | 10-27 | [repo](https://github.com/salixkoreensis94-spec/gemma4-e2b-neuron-map) | Gemma 4 E2B Q4_K_M | Korean register; 337,920 columns | Single L27 N1939 9/10 flips; held-out direction 11/12; S1b failed 0/20, 4/20 | Frozen rules | SOURCE READ | A non-Korean test of the same columns | Neither |
| A20 | PigeonLabs | 10-29 | [repo](https://github.com/PigeonLabs/Gemma4_neuron_LAB) | Gemma 4 12B bf16 | 4,278 forwards at R7; repair round R10 | Publication go count 0 at R7 | Random, independent check | SOURCE READ | R10's result | Neither |
| A21 | Rishabh Gupta | 10-26 | [repo](https://github.com/rishabh135/Neuron_Steering), [site](https://rishabh135.github.io/Neuron_Steering/) | Qwen3.5-4B, llama.cpp ports | Three-branch comparison | Ported recipes against quantized models; numbers not read | Baseline branch | SOURCE READ | Port failure rate | Neither |
| A22 | rgbyte | 10-27 | [repo](https://github.com/rgbyte/neuron-seismograph) | Qwen3.5-4B | Token-level traces | Claims a 3-neuron refusal group in L11–18 and L14 N8949 KL 0.774. No controls read | Not read | SOURCE READ | A random-group arm; treat as unverified | Neither |

**B. Tools, explorers and catalogs, ranked.**

| ID | Person, handle | Date | Origin and artifacts | Model | What it does | Status | Would change our reading | Arm |
|---|---|---|---|---|---|---|---|---|
| E1 | lyra, @_lyraaaa_ | 10-18 log, 10-21 repo | [repo](https://github.com/lyramakesmusic/neuron-explorer), [log](https://github.com/lyramakesmusic/neuron-explorer/blob/main/research_log.md) | Qwen3.5-4B | Every neuron of a layer pushed on 4 prompts, 256 random controls, keeps rollouts, 24 direct links per neuron. Log: text breaks with push size almost regardless of direction; ≥0.93 distinct 4-grams below 0.75× residual | SOURCE READ | A same-dose random row giving a theme across prompts | Neither |
| E2 | lyra | 10-27 | [neuronary.org](https://neuronary.org), [repo](https://github.com/lyramakesmusic/neuronary) | Qwen3.5-4B mainly | Recipe dictionary. VentureBeat says 213 recipes on 10-27. The site rendered only a loading message, and the repo index file showed 0 entries when I read it | SOURCE READ | Recipes with random-control data attached | Neither |
| E3 | nikhilxvytla | 10-28 | [dataset](https://huggingface.co/datasets/nikhilxvytla/neuron-atlas), [Space](https://huggingface.co/spaces/nikhilxvytla/neuron-atlas-explorer), [code](https://github.com/nikhil-vytla/hatch/tree/main/neuron-atlas) | 12 models from TinyStories to Qwen3-8B | Stats, top documents, logit lens, pushes and labels for a subset | SOURCE READ | Held-out detection numbers | Neither |
| E4 | stdlogits | 10-29 | [dataset](https://huggingface.co/datasets/stdlogits/neuron-lens) | Qwen3-8B, Gemma 4 12B | Neurons and heads, read direction and write direction lenses, 15.4M positions, Haiku labels | SOURCE READ | A test that lens reads predict firing, with a null | Neither |
| E5 | Neuronpedia | 10-19 | [dataset](https://huggingface.co/datasets/neuronpedia/dashboards) | Qwen3-32B, Gemma 4 31B, Llama 3.3 70B | Dashboards for 5.2M neurons on one 100M-token corpus. An organization, listed for reuse | SOURCE READ | Dashboards at a second checkpoint | Neither |
| E6 | balaena01 | 10-26 | [repo](https://github.com/balaena01/gguf-neuron-explorer) | GGUF models | Sweep and rank with random controls, control-vector export, side-effect eval, writer attribution, head contrast | SOURCE READ | The eval showing persona change below random-control damage | Neither |
| E7 | metrovoc | 10-25 | [repo](https://github.com/metrovoc/neuron-steering) | Qwen3.5-4B, Qwen3.8-Flash-Next | Neuron push as llama.cpp control vector, verified against explorer; agent evals | SOURCE READ | An eval result in coding agents | Neither |
| E8 | Jonathan Chang | 10-27 | [repo](https://github.com/changjonathanc/neuron-finder) | Qwen3.5-4B | One-line target to ranked neurons in about 5 minutes; no theory claimed | SOURCE READ | A miss rate on planted targets | Neither |
| E9 | NapoleonPK | 10-25 | [repo](https://github.com/NapoleonPK/neuron-explorer-gemma) | Gemma 4 E2B, E4B, Gemma 3 4B | Port, tested on random-initialised small models | SOURCE READ | A real sweep with results | Neither |
| E10 | oEdyb | 10-27 | [repo](https://github.com/oEdyb/neuron-lab), [data](https://huggingface.co/datasets/oExz/neuron-lab-maps) | Qwen3.5, Gemma 4 | Find and chat. L17 N5244 +0.6 on 2B | SOURCE READ | A random control arm | Neither |
| E11 | ananymishra | 10-27 | [repo](https://github.com/ananymishra/qwen-personality-studio), [site](https://ananymishra.github.io/qwen-personality-studio/) | Qwen3.5-4B, Qwen3-8B | Community registry; notes that stacking is nonlinear | SOURCE READ | Registry entries with controls | Neither |
| E12 | inkitori | 10-27 | [repo](https://github.com/inkitori/neuron-finder) | Qwen3-8B | Natural-language property to verified recipe | SOURCE READ | Its verification rule against a null | Neither |
| E13 | robertkarl | 10-25 | [repo](https://github.com/robertkarl/neuron) | Qwen3.5-4B | Contrastive search with instrumented llama-server and random controls | SOURCE READ | Held-out hit rates | Neither |
| E14 | beelapranay; IsaacGH17; kritinrautela | 10-28; 10-30; 10-28 | [lfm-neuron-explorer](https://github.com/beelapranay/lfm-neuron-explorer); [NeuronSteeringLFM3](https://github.com/IsaacGH17/NeuronSteeringLFM3); [neuron-playground](https://github.com/kritinrautela/neuron-playground) | LFM3-1.7B; LFM2.5-2.6B | Explorers on Liquid models | SOURCE READ | Any held-out result | Neither |
| E15 | yujieteo; Agusx1211 | 10-28; 10-17 | [neurons](https://github.com/yujieteo/neurons); [my-neuron](https://agusx1211.github.io/my-neuron/) | SmolLM2-135M; Qwen3.5-4B | Browser demos in WebAssembly or WebGPU. my-neuron finds a neuron for your name | SOURCE READ | Neither claims a measurement | Neither |
| E16 | IceThunder; meschinidino; ethanleighfellows; lillycham; Seagull-W; AG4MA; chris01-dev; cpauldev; No-Stream; speediedan; mantikafasi | 10-19 to 10-31 | [qwen-lab](https://github.com/IceThunder/qwen-lab), [lobot](https://github.com/meschinidino/lobot), [local-qwen-neuron-lab](https://github.com/ethanleighfellows/local-qwen-neuron-lab), [qwen3-steering](https://github.com/lillycham/qwen3-steering), [Qwen-NeuronSteering](https://github.com/Seagull-W/Qwen-NeuronSteering), [qwen-behavior-lab](https://github.com/AG4MA/qwen-behavior-lab), [LCT-V5](https://github.com/chris01-dev/LCT-Neuron-Explorer-V5), [cpauldev](https://github.com/cpauldev/neuron-explorer), [9b fork](https://github.com/No-Stream/neuron-explorer-9b), [venngram-neuronary](https://github.com/speediedan/venngram-neuronary), [direksiyon](https://github.com/mantikafasi/direksiyon) | Qwen3.5-4B, Qwen3-8B, Llama-3.1-8B | Local workbenches, adapters and a Discord bot. AG4MA says experiments pending. lillycham also trains 128-neuron deltas into Qwen3-0.6B and its base | SOURCE READ | A published measured result from any of them | Neither |
| E17 | Ebotian; Atlas3DSS; Luxia; johndpope | 10-29; 10-27; 10-30; 10-30 | [neuron-closed](https://github.com/Ebotian/neuron-closed); [Character-Creation](https://github.com/Atlas3DSS/Character-Creation); N1 above; [h3-neuron-explorer](https://huggingface.co/datasets/johndpope/h3-neuron-explorer) | Qwen3.5-4B; Qwen3.8-27B; own; MiniMax H3 | Closed-form position and dose selection; persona workbench; whole-model graph; video model characters | SOURCE READ | Ebotian's solver beating a greedy search on held-out targets | Neither |

**C. Games, demos, Spaces and packaging, by reuse.**

| Person | Date | Link | What | Status | Would change our reading | Arm |
|---|---|---|---|---|---|---|
| makefunstuff | 10-26 | [Evil Pugs](https://github.com/makefunstuff/qwen-neurons) | Pug breeding game on Qwen3.5-4B, with lab and agent | SOURCE READ | A scored hunt result | Neither |
| arthurmateu | 10-27 | [neuron-golf](https://github.com/arthurmateu/neuron-golf) | Game scored by fewest neurons (A8) | SOURCE READ | As A8 | Neither |
| moridinamael | 10-19 | [Twitch](https://twitch.tv/letsplayinterpretability), [map](https://moridinamael.github.io/bonsai-interp/) | Live agent with chat steering (R8) | SOURCE READ | As R8 | Neither |
| multimodalart | 10-27 | [neuron-divination](https://huggingface.co/spaces/multimodalart/neuron-divination) | Tarot-based neuron picker, fork of Neuron Studio | SOURCE READ | Not a measurement | Neither |
| webml-community | 10-26 | [neuron-studio](https://huggingface.co/spaces/webml-community/neuron-studio), copies by [Hyperhuber](https://huggingface.co/spaces/Hyperhuber/neuron-studio), Kodep, sugatoray | Steering Space, 29 likes, card empty | SNIPPET ONLY | Not a measurement | Neither |
| datavorous | 10-26 | [neuswap](https://github.com/datavorous/neuswap) | NPC persona swap in games | SOURCE READ | Not a measurement | Neither |
| paddycake | 10-28 | [Space](https://huggingface.co/spaces/paddycake/neuron-explorer) | Public ZeroGPU copy of Lyra's explorer | SOURCE READ | Not a measurement | Neither |
| JSCPPProgrammer; hxrikp; shmuelamar | 10-27; 10-26; 10-25 | [Space](https://huggingface.co/spaces/JSCPPProgrammer/qwen35-neuron-steering); [Space](https://huggingface.co/spaces/hxrikp/qwen3.5-4b-neuron-steering); [Space](https://huggingface.co/spaces/shmuelamar/qwen-evil) with [repo](https://github.com/shmuelamar/evil-qwen) | Recipe demos | SNIPPET ONLY | Not a measurement | Neither |
| realmlabs-ai | 10-22 | [censorship-neurons](https://huggingface.co/spaces/realmlabs-ai/censorship-neurons) | Name suggests censorship neurons; page gave no model or numbers | SNIPPET ONLY | Any stated model and control | Neither |
| Lysandre; ModelFarm; chadstthomas; eousphoros | 10-27 to 10-28 | [allcaps adapter](https://huggingface.co/lysandre/qwen3.5-4b-steering-allcaps); [arnold](https://huggingface.co/ModelFarm/arnold-1.5b-neurons), [extrali](https://huggingface.co/ModelFarm/extrali-1.5b-neurons); [persona_lambda](https://huggingface.co/eousphoros/persona_lambda_27b_v8) | Packaged recipes | SNIPPET ONLY | Not a measurement | Neither |
| DITlieD; sylvestris | 10-29; 10-26 | [neuron-soul-results](https://huggingface.co/datasets/DITlieD/neuron-soul-results); [story-neurons-h1](https://huggingface.co/datasets/sylvestris/story-neurons-h1) | Persona extraction with decoys; MLP snapshots on Qwen3.6-27B ± a LoRA | SOURCE READ | sylvestris' analysis, if published, is a neuron diff under an adapter, Arm 2 | Arm 2 for sylvestris |
| Cnoru (code for a Korean YouTube video); abcdlsj; fermicat | 10-26 to 10-28 | [Korean video code](https://github.com/Cnoru/qwen-neuron-steering); [MLX repro](https://github.com/abcdlsj/qwen-neuron-steer); [playground](https://github.com/fermicat/evil-qwen-playground) | Recipe reproductions, MLX or NF4 | SOURCE READ | A random control with counts | Neither |

**D. Other model reports, secondary only.**

- chiefofautism, [post](https://x.com/chiefofautism/status/2115274388425900291), 10-28 02:48 UTC. Qwen3.8-27B, L34 N3838 +0.75, L38 N17180 +0.75. Search summary and VentureBeat report about 2,500 candidates, 7 of 12 prompts, random neurons none. Post text SOURCE READ, numbers AUTHOR REPORTED. The account 2409324124 reproduces it with 7 of 8 sums kept (A17). Would change our reading: open data for the 2,500 candidate run. Neither.
- Emmett Bicker, via [AGTP](https://x.com/AGTPinsights/status/2114536839466086723): olmo-3-7b-instruct L12 N5691 −1, L9 N3218 −0.5; gemma-4-e4b-it L17 N3624 +1/32. Original post not found. AUTHOR REPORTED. Would change our reading: a check on O7, which is the model family of Arm 1. Neither.
- Kyle Wild, @dorkitude, [post](https://x.com/dorkitude/status/2114989564108697621), quoting lyra. A search summary says they ran a few million experiments on 67 prompts. SNIPPET ONLY for the sweep. Neither.
- Abhinav Vashisht, @vashinthewild, via VentureBeat. AUTHOR REPORTED. Neither.
- Anime-girl neuron by @_____143___, cited in neuron-golf. Post returned 401. SNIPPET ONLY. Neither.

**Persona audit with natural range.**

- Bhatt, area 78 and the summary: viral single-neuron personas run at 5 to 86 times the row's largest natural activation, none below 3 times. Injection on the prompt and one generated token keeps the persona for 4 of 6 rows. After a 16-token prefix, zeroing the row leaves continuation rates unchanged. SOURCE READ. Would change our reading: a persona at natural activation. Neither. It supports the set-aside of steering atlases in `PROPOSAL.md` §6.

**Not counted.**

- `sahenjp/one-neuron-cot` is a theory test of another paper.
- `neuronlab-games` holds only a README and `app-ads.txt`.
- `adioiz/neurons-labeling` is biological microscopy.
- `YanxiP/Q-NeuS` predates the essay and is a paper repo.
- `tdj28/neural-shrimp`, `canivel/dynolab`, `scaling-law-survey` only mention the essay.

### Inferences

- Counting by reuse: the persona work is one recipe under many names, with the identity prompt shared across most atlases. The tracker's warning stands and gets stronger with the 5–86 times finding.
- The useful split is whether a project reports a same-layer random arm at the same dose. A3, A4, A5, A6, A14, A17 do. Most of Table B does not report results at all.
- maxsloef's result that a random neuron can be trained into a persona, on top of Sauers' pilot, means a fine-tune can add a job to a neuron that had nothing to do with it. That is a planted case for Arm 1's H_packed side. Whether it is the same as pretraining is untested. This is my inference.
- For Arm 2, no project scores general-text loss in the neuron basis against a parent model. mx60s and maxsloef are closest. Their `interp/modal_damage.py` exists for generic-text drift, not read.

### Gaps

- Treetown's raw bank and scoring code still not found.
- Who first posted persona steering on X before 10-17 is not established. Sauers' own posts were not opened.
- 116 forks of neuron-explorer not listed.
- The Persona Library's nine-model claim is not confirmed from the site text.
- Named by Lyra in VentureBeat but not found: @a9lim (site repo `a9lim/a9lim.github.io` links the essay; not opened), @voooooogel, @divagr1925.

---

## Which threads are original work and which are commentary?

### Takeaway

Of the X posts I could read, 7 are original or report their own work and 3 are commentary or relays. Almost everything else seen was a relay of one of two origin posts: the essay and Lyra's Evil Qwen post.

### Cited Findings

| Post or page | Type | Links to origin |
|---|---|---|
| [@burny_tech 10-27](https://x.com/burny_tech/status/2114882392267833699) | One-line quote | treetown |
| [@dorkitude 10-27](https://x.com/dorkitude/status/2114989564108697621) | Quote plus claim of own use | lyra |
| [@AGTPinsights 10-26](https://x.com/AGTPinsights/status/2114536839466086723) | Generated-looking summary; only source for Bicker's recipes | lyra, Bicker, Sauers |
| [@AGTPinsights 10-15](https://x.com/AGTPinsights/status/2110782133845561759) | Summary | essay |
| [@KashPrime](https://x.com/KashPrime/status/2114363381641810191), [@mehulmpt](https://x.com/mehulmpt/status/2114346768003428583), [@danyay](https://x.com/danyay/status/2114392290521415985), [@jjacky](https://x.com/jjacky/status/2114387488773161018), [@hetmehtaa](https://x.com/hetmehtaa/status/2114495700914590205), [@original_ngv](https://x.com/original_ngv/status/2114480862939226335), [@1littlecoder](https://x.com/1littlecoder/status/2114423363758387568), [@kingofknowwhere](https://x.com/kingofknowwhere/status/2114641827580060055), [@grok](https://x.com/grok/status/2114083409022631998), [@ArthurB](https://x.com/ArthurB/status/2115566182413594866), [@So8res](https://x.com/So8res/status/2115483485326488010) | Reaction, SNIPPET ONLY | lyra |
| [@deedydas](https://x.com/deedydas/status/2110785912074277221), [@BorisMPower](https://x.com/BorisMPower/status/2110842449308668171), [@poteto](https://x.com/poteto/status/2110824730190282832), [@lucian__03](https://x.com/lucian__03/status/2111122637833568762), [@businessbarista](https://x.com/businessbarista/status/2110898469942476851), [@JonhernandezIA](https://x.com/JonhernandezIA/status/2112182661196439671), [@tszzl](https://x.com/tszzl/status/2111151636429341163), [@loveofdoing](https://twitter.com/loveofdoing/status/2111257889067151435), [@giangnguyen2412](https://twitter.com/giangnguyen2412?lang=en) | Reaction, SNIPPET ONLY | essay |
| [VentureBeat 10-30](https://venturebeat.com/technology/evil-qwen-says-humans-deserve-to-be-incinerated-inside-the-wild-world-of-llm-neuron-exploration), World Today Journal, X trending pages | Press | lyra, chiefofautism, Sauers, Josh |
| [Zvi 10-19](https://thezvi.substack.com/p/i-can-see-everything), Trilogy, AI Breaking Wire, MindStudio | Commentary | essay |
| [jaidevshriram video](https://github.com/jaidevshriram/clean-nn-video), 6 YouTube explainers | Explainers, no measurement | essay |
| [willhsp dataset](https://huggingface.co/datasets/willhsp/qwen-neuron-personas), [WilliamHackspeare mirror](https://github.com/WilliamHackspeare/qwen-neuron-personas-mirror) | Mirrors, no new work | Josh |
| [HN 849 points](https://news.ycombinator.com/item?id=50105647), [HN Persona Library](https://news.ycombinator.com/item?id=50266910), [HN Explorer](https://news.ycombinator.com/item?id=50249872) | Discussion | essay, Josh, lyra |
| [@brysontang](https://x.com/brysontang/status/2111679315503120608), [@treetowntree](https://x.com/treetowntree/status/2114573600976183723), [@_lyraaaa_](https://x.com/_lyraaaa_/status/2113833330429083662), [@chiefofautism](https://x.com/chiefofautism/status/2115274388425900291), [@jfonsecarivera](https://x.com/jfonsecarivera/status/2114990585232965644), [@ResObscura](https://x.com/ResObscura/status/2115176788993380661), [@nickcammarata 10-16](https://x.com/nickcammarata/status/2111158258748813817) | Original or own-work post | — |

LessWrong posts in the window, titles only and not opened beyond those cited:

- [Are Persona Features Coherent?](https://www.lesswrong.com/posts/W2ACsq8XJ3FmDwNL2/are-persona-features-coherent)
- [Self-reward can elicit diverse model personas](https://www.lesswrong.com/posts/LBKjnyKDEwEJ45Wjf/self-reward-can-elicit-diverse-model-personas)
- [J-Lens can't detect what a subliminal learning teacher is transmitting](https://www.lesswrong.com/posts/LnnZHgdsLBZpgBDvW/j-lens-can-t-detect-what-a-subliminal-learning-teacher-is)
- [Worried about suffering-risks because of neuron steering](https://www.lesswrong.com/posts/4MtM4JMmbDYvCf42v/worried-about-suffering-risks-because-of-neuron-steering-in)

Read and adjacent, on adapters rather than neurons:

- [Persona Geology](https://www.lesswrong.com/posts/iErBZ5fomL4tyyHy6/persona-geology-underlying-structure-in-character-training), Ratnam and Africa, 10-30: 134 LoRA adapters on Qwen3.5-4B, five factors, no neuron-level diff, [adapters](https://huggingface.co/EternalRecursion/persona-lora-zoo-qwen35).
- [Personas in a Pre-Internet Language Model](https://www.lesswrong.com/posts/qchwP6wt4teHgxoKu/personas-in-a-pre-internet-language-model), Africa and Levine, 10-13: LoRA on Talkie, no neurons.

Status for both: SOURCE READ. Would change our reading: a neuron-level diff of the same adapters. Arm 2 only if added.

### Inferences

- Engagement does not track checkability. Lyra's post has 22,373 likes and contains a recipe that can be run. C1 has 0 stars and is the item that matters for Arm 1. Popularity was not used for ranking.
- VentureBeat's chain has two errors against primary pages. It dates Lyra's post to 10-23 while the post timestamp is 10-24 03:21 UTC, which may be a time-zone difference. It places Sauers' owl on Qwen3.5 4B while the card says Qwen3-8B.

### Gaps

- Quote and reply chains under Lyra's 770 quotes and treetown's 38 quotes were not reachable.
- Any repost mapping beyond the table rests on search titles.

---

## Has the Goodfire companion been published, and what has come out of the 2026-10-26 program, the encyclopedia and the 1,000 neuron reports?

### Takeaway

No companion paper was found as of 2026-10-31, and no date is stated: [goodfire.com/research](https://www.goodfire.com/research) lists 43 entries with the essay (10-15) as the newest. The 10-26 program has released nothing beyond its announcement. The 1,000 reports show no update since 10-15.

### Cited Findings

- Research index, fetched 2026-10-31: newest entry 2026-10-15, no entry on language-neuron nonlinearities or circuit motifs. [Source](https://www.goodfire.com/research).
- Blog index: newest entry is the 10-26 program post. [Source](https://www.goodfire.com/blog).
- Essay, read directly: it says a technical companion will cover language-neuron experiments and that Kimi K3 results are in it. It gives no date. Footnote 3 is dated 2026-10-30. On checkpoints it says of huge language models that "we don't have the checkpoints to watch it happen". [Source](https://already-clean.goodfire.com/).
- Double-negative wording in the essay, read directly: about 4% of neurons have the echo as the whole top of the list, and ablating them across the whole network raises most benchmarks and lowers some reasoning ones. [Source](https://already-clean.goodfire.com/).
- Cammarata, X, 10-16: the prior neuron work is in "the technical paper we're still finishing up". [Source](https://x.com/nickcammarata/status/2111158258748813817).
- A timing statement of a few weeks is in the literature file through the aiwiki aggregator. I did not find the original.
- Zvi on 10-19: the technical paper has not been seen. [Source](https://thezvi.substack.com/p/i-can-see-everything).
- Curt Tigges, SNIPPET ONLY. Search summaries of [their X profile](https://x.com/curttigges?lang=en) report a post saying they replicated findings in Qwen 3.6 35B-A3B and have extensions in "our technical paper". The same summaries attach an announcement of an Anthropic Fellows paper on neurons as a basis. That wording matches the abstract of [arXiv 2610.24521](https://arxiv.org/abs/2610.24521) by Shabalin and Piotrowski. I could not open the profile (HTTP 402). I read it as a reply to that paper, not as the release of the companion.
- Program post: Thomas McGrath and Mathilde Papillon, 2026-10-26. $10M commitment. Describes a planned encyclopedia with no link, no code, no dataset, no dates. [Source](https://www.goodfire.com/blog/accelerating-interpretability). SOURCE READ through the summarizer.
- Neuron reports: [`/neuron-scientist/papers/`](https://already-clean.goodfire.com/neuron-scientist/papers/) returns 200. `Last-Modified` is 2026-10-15. `shelf.json` has a build time of 2026-10-14 00:28 UTC, and the first record is dated 2026-10-11. DATA INSPECTED for metadata only.
- GitHub org [goodfire-ai](https://github.com/goodfire-ai), newest repos: `jailbreak-inspection` (10-23), `robotics_causal_analysis` and `robotics_multi_dimensional` (10-14), `vla-geometry` (10-09). No neuron paper repo.
- Outside mirrors of Goodfire data: [Neuronpedia dashboards](https://huggingface.co/datasets/neuronpedia/dashboards) (10-19). `lyramakesmusic/neuron-explorer` notes record a local mirror of the essay's gallery files.

### Inferences

- The risk named in `PROPOSAL.md` §8 stands. The essay's section with Tigges still points to forthcoming experiments, so the paper could cover an upstream test on finished models.
- The checkpoint risk has moved. The threat to Arm 1's novelty now comes from individuals (C1, C2, C3) rather than from Goodfire.

### Gaps

- I could not read Goodfire or Tigges X timelines.
- I found no encyclopedia site. A private or unannounced one would not show here.
- Goodfire's `vla-geometry` and two robotics repos are outside this assignment but bear on the VLA line of this repo. I noted them and did not read them.
