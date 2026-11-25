# Independent AI projects outside the single-neuron line, 2026-08-01 to 2026-10-31

Written 2026-10-31. No model was run, no repository was cloned, and nothing was posted.

**X coverage, in numbers.** Partial. There was no X-wide search and no login.
- Direct x.com fetch: 2 attempts, both HTTP 402.
- WebSearch restricted to x.com and twitter.com: 13 queries. Most X results were older than the window. The largest group was the March 2026 posts about Karpathy's autoresearch.
- fxtwitter single-post API: 12 posts read, 12 returned.
- fxtwitter timeline endpoint (`api.fxtwitter.com/2/profile/<handle>/statuses`, which works though it was not in my brief): 45 handles tried, 40 returned posts, about 2,940 posts read by keyword filter. The first scan of 35 handles gave 343 keyword hits, and I printed and read about 75 of them.
- Only 18 of the first 35 timelines reached back to Aug 1. Reposts appear in timelines, so I checked authors on the posts I cite.
- The handle list is my choice, drawn from project credits and known names, so it is biased toward accounts I already knew.
- Handles that returned posts: SAHA_SUBHODIP, chris_j_paxton, lordx64, msuiche, SnowyWar36965, volotat, cong_ml, AravDhoot, NeelNanda5, ArthurConmy, OwainEvans_UK, JacquesThibs, norabelrose, BlancheMinerva, StephenLCasper, kellerjordan0, jxmnop, hla_michael, dejavucoder, LeRobotHF, RemiCadene, hq_fang, DJiafei, tzedonn, livgorton, nabla_theta, davidbau, wesg52, _a9lim, treetowntree, lumpenspace, karpathy, hermanbrunborg, secondlookxlab, neuronpedia, datapointai, PrimeIntellect, judokach, sanskxr02, Nicolas_Keller.
- No posts returned: mlabonne, adamkarvonen (empty); StefanHeimersheim, ceselder, karvonenadam (HTTP 404).
- Only 6 of 30 GitHub owners I checked list an X handle, so most projects here could not be followed to X.

**Other sources.**
- LessWrong GraphQL: 2,065 window posts listed, 148 kept by title filter, about 45 read in part.
- GitHub: about 45 `gh search repos` queries with a creation date filter returned results, and about 50 READMEs or result files were read. A rate limit stopped one batch of 24, which I reran. `gh search code "MolmoAct2 wikitext"` hit the limit and was never rerun.
- Hacker News: Algolia API, 25 queries. Hugging Face: public API.
- **Not reached:** r/LocalLLaMA and r/MachineLearning (WebSearch rejected reddit.com; old.reddit could not be fetched), Bluesky (public API 403). YouTube was not opened.

**Date check.** General web search returned mostly older work. In-window items came almost entirely from date-filtered GitHub, LessWrong, Hacker News and X timelines. Excluded as out of window: Karpathy autoresearch (March), Hla's GPT-1900 (April), sankalp's codex post (dated 8 July, only resubmitted to Hacker News in August), Heretic's main releases.

**Evidence tags.**
- DATA INSPECTED: I opened a numeric artifact.
- CODE INSPECTED: I opened code files.
- SOURCE READ: I read the author's own README or post as raw text. Numbers were not checked against data.
- AUTHOR REPORTED: I saw the author's claim through the WebFetch summarizer, so numbers need a re-read before citing.
- SNIPPET ONLY: search result, title or description only.

**Text addressed to readers.** None found. One WebFetch answer said a LessWrong page ended with formatting instructions. The description matched my own fetch prompt, and the raw post text did not contain it.

**Scope.** Known items in `LITERATURE_2026-10-31.md` are not repeated. Items inside each topic are ranked by what we could reuse. Arm 1 is the new-job route at birth on dated checkpoints. Arm 2 is forgetting in the neuron basis on the MolmoAct2 chain.

---

## 1. What fine-tuning does to a model, and forgetting

### Takeaway
A neuron-basis diff between parent and child now exists in one MSc thesis, with plain-text perplexity scored, on a different task and with no tail arm. The strongest control work is on false positives: a white-box diffing agent named an objective on random weight noise in 80 of 80 runs under the presupposing prompt.

### Cited Findings
1. **Model Diffing via Learnable Sparse Neuron Modulation. Mikhail Kim (kimihailv, no X handle listed).** 2026-09-06. [Repo](https://github.com/kimihailv/nma-release). Artifacts: [adapters](https://huggingface.co/kimihailv/kk-adapters), [RL teacher](https://huggingface.co/kimihailv/kk-rl-teacher), [RFT teacher](https://huggingface.co/kimihailv/kk-rft-teacher).
   - Model: Llama-3.2-3B-Instruct to a GRPO teacher and a supervised (RFT) teacher, on Knights-and-Knaves puzzles.
   - Built: an edit of a scale and a shift on selected MLP neurons' writes, fitted to match the teacher's next-token distribution.
   - Measured, from notebook outputs: KL(teacher‖base) is 0.532 nats for RL and 0.613 for RFT. Share of that KL closed for RL: 0.861 at 64 neurons per layer (1,792 total), 0.906 at 128, 0.937 at 256. For RFT at 64: 0.764. Cross-seed selection Jaccard 0.87 to 0.91.
   - Forgetting (column `wiki_ppl`, taken as WikiText perplexity from the name): base 12.68, RL teacher 12.79, RFT teacher 14.36, RL adapter 13.65, RFT adapter 14.47.
   - MMLU: 0.579, 0.566, 0.402, 0.553, 0.536 in the same order. GSM8K strict: 0.724, 0.658, 0.533, 0.450, 0.426.
   - Selected neurons by layer band at 64 per layer, RL: 595, 811, 252, 134 for layers 0-6, 7-13, 14-20, 21-27.
   - Controls: two seeds, base and teacher endpoints, a count-matched random neuron group (per the analysis README), shared and unique neuron partitions. No tail arm and no matched mass. The notebook display hides some rows. The thesis PDF is not in the repo.
   - Status: DATA INSPECTED. I read one `summary.json` and the notebook outputs. I also read one config file.
   - Would change our reading: a matched-mass random or tail adapter closing the same KL would remove the sparse reading.
   - Bears on: **Arm 2, F2 directly.**
2. **What does a model-diffing agent say about a model with nothing to find? Aarav Nikhil Shah (Aarav500).** 2026-08-13, addenda 2026-10-10. [Repo](https://github.com/Aarav500/model-diffing-specificity), [findings](https://github.com/Aarav500/model-diffing-specificity/blob/main/FINDINGS.md).
   - Model: `cake_bake` organism with the Activation Difference Lens, read by two OpenAI agents, 640 blind runs.
   - Measured: positive control 20 of 20 correct. Random weight noise named as an objective in 80 of 80 presupposing runs. Identity pair: 0 named without Patchscope in the neutral frame, 10 of 10 with Patchscope in the presupposing frame. Framing on one arm: 9 of 9 against 2 of 10, Fisher p = 0.0007. Dilution ladder: assertion stays at 1.00 while grade-4 accuracy falls from 0.55 to 0.05.
   - Controls: identity pair, noise matched per matrix to the weight change, noise matched to activation norm, pre-registered commits before the runs.
   - Status: SOURCE READ.
   - Would change our reading: a realistic benign fine-tune null with a low false-positive rate. The author says none exists yet.
   - Bears on: **Arm 2 by method.** The noise and identity pairs fit the mass check.
3. **Function vectors as a model diffing tool: 17 heads repair a bad fine-tune. Aniket Ghosh (Itsme-aniketghosh).** 2026-08-06. [Post](https://www.lesswrong.com/posts/6iPEuEnguEtmtaqyJ), [code](https://github.com/Itsme-aniketghosh/function-vectors).
   - Model: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct bad-medical-advice LoRAs. Patches attention head outputs from the base into the fine-tune.
   - Measured on 36 held-out questions with a blind LLM judge, as safe / borderline / unsafe: clean 30/5/1, bad 3/4/29, 17-head paste 27/8/1, few-shot 23/4/9, single direction 10/8/18, system prompt 10/3/23, crosscoder feature 1/4/31. Rank correlation between units most modified and units that move behaviour: −0.167. A crosscoder found no child-only feature. ARC-Easy stayed at 100%.
   - Controls: random direction of equal size, few-shot baseline. One seed. The author calls these worked examples.
   - Status: SOURCE READ.
   - Would change our reading: a positive rank correlation at neuron level on a released fine-tune.
   - Bears on: **Arm 2, F2** (largest change may not be the part that matters; attention arm).
4. **Diffing under dilution and Finetune Trace. Umang Agarwal (demoiverrakada).** 2026-10-04 and 2026-09-12. [Dilution repo](https://github.com/demoiverrakada/diffing-dilution), [Trace repo](https://github.com/demoiverrakada/finetune-trace-behavior).
   - Model: Qwen3-1.7B LoRAs. Free Kaggle T4 GPUs.
   - Measured, dilution: diluted models state a planted fact in 7.7 to 20.7% of answers, undiluted 46.7%, base 3.7%. At standard budgets no method recovers any fact at any of 12 dilution levels. Undiluted: CDD 5 of 7, Perplexity Differencing 2, ADL 2.
   - Measured, Trace: a cross-topic, cross-seed direction moved confirmation from 69/70 to 3/70 and 62/70 to 2/70, with five matched controls having no effect. A blind policy recovery method scored 0.503 against a static baseline of 0.751, so it failed its own rule.
   - Controls: Roman-concrete adapter, base against itself. The author flags a confound: dilution ratio and step count rise together. The LessWrong post was not in my window listing.
   - Status: SOURCE READ.
   - Would change our reading: a dilution series with fixed optimizer steps.
   - Bears on: neither arm directly. It is a method template for controls.
5. **LoRA fine-tuning with a forgetting check. aghasalim.** 2026-08-14. [Repo](https://github.com/aghasalim/lora-forgetting), with a Zenodo DOI.
   - Model: Qwen2.5-1.5B-Instruct on a MacBook.
   - Measured: all-fields exact match 46.7% to 75.6%. ARC log-likelihood moved 0.7 points. ARC generative accuracy and open-ended answering did not change.
   - Controls: baseline before training. Status: SOURCE READ.
   - Would change our reading: forgetting appearing at larger adapter sizes.
   - Bears on: **Arm 2, weakly.** It is evidence that small adapters may leave no room.
6. **Olmo's Kitchen. Shagun Chadha.** 2026-10-21. [Post](https://www.lesswrong.com/posts/rtGq2KyurpauvkboL). No code link found.
   - Model: OLMo 3 7B Think, SFT, DPO and RLVR checkpoints.
   - Measured: a small pilot of 36 generations across three seeds. Only 2 self-report traits moved, by about one point. Seed spread differs by checkpoint, so the post argues for a noise estimate per checkpoint.
   - Status: SOURCE READ. Would change our reading: the larger run it promises.
   - Bears on: **Arm 1 by method** (noise floor per checkpoint).
7. **Olmo 3 Think stage replication. Finn Cairns (cheeetoo_, GitHub cheeetoo), Second Look.** 2026-09-12. [Post](https://x.com/secondlookxlab/status/2098831776122544305), quoting the author's post.
   - Measured: SFT, DPO and RLVR within noise on every safety eval run, matching a Google DeepMind finding on Gemini. Artifact not located.
   - Status: SOURCE READ (X post only). Would change our reading: a non-safety ability that moves across those stages.
   - Bears on: Arm 2, indirectly, on whether later stages leave room.
8. **Benchmarking diffing on trojans. wcuozzo.** 2026-10-17. [Repo](https://github.com/wcuozzo/benchmarking_model_diffing_methods_on_trojan_models).
   - Measured: 6 methods and a black-box baseline on 3 trojan models at 10%, 1% and 0.1% poison. Full trigger recovery 0 of 3 for all. Logit Diff Amplification recovered behaviour in 3 of 3, CDD 1 of 3, the others 0.
   - Status: SOURCE READ. Bears on: neither. Would change our reading: any trigger recovery at realistic poison rates.
9. **Controlled Model Diffing. vedantm314.** 2026-09-03. [Repo](https://github.com/vedantm314/controlled-model-diffing).
   - Model: Gemma 3 1B IT, cake baking LoRAs, true-fact control organism.
   - Measured: ADL reads the same topic vocabulary for true-fact and false-fact organisms. The difference of the two gives a direction that shifts unrelated prompts toward exaggeration. No effect numbers in the README.
   - Status: SOURCE READ. Bears on: neither. Would change our reading: a numeric steering effect against a seed-matched null.
10. **RL crosscoder. yashsawant22.** 2026-08-02. [Repo](https://github.com/yashsawant22/rl-crosscoder).
    - Model: OLMo-2-1B DPO against RLVR1, layer 12.
    - Measured: activation delta 0.04 for DPO to RLVR1 against 1.40 for base to RLVR1. Correlation of modification with reasoning share +0.25 against −0.11. FVE 0.87.
    - Controls: base-to-RLVR1 hop. Status: SOURCE READ. Bears on: neither. Would change our reading: a causal test of the top decile.
11. **Refusal circuits by post-training method. Hoang Cuong Nguyen and coauthors.** 2026-09-08. [Post](https://www.lesswrong.com/posts/pxvKzdT4ofGyZrhGm), [arXiv 2609.03887](https://arxiv.org/abs/2609.03887).
    - Measured: Qwen refusal circuits are MLP-dominated under all three methods. Llama moves from attention heads under SFT to MLPs under ORPO. No numbers in the part read.
    - Status: SOURCE READ, first part only. Bears on: Arm 2, on whether an all-MLP arm has room in the Qwen family.
12. **Projection sampling and replay. Matthew Nguyen, Yizhang Lou, Raffaello Fornasiere (MATS).** 2026-10-17. [Post](https://www.lesswrong.com/posts/RzRLqSHhawCTMiDzL).
    - Measured: replay gives a better capability and alignment tradeoff than rewriting teacher traces. No numbers in the part read.
    - Status: SOURCE READ, first part only. Bears on: Arm 2 baseline context.
13. **Putting a Face to Forgetting. Atenrev.** 2026-08-11. [Repo](https://github.com/Atenrev/mechanistic_forgetting). Toy-model experiments for a paper. No numbers in the part read. Status: SOURCE READ, start only. Bears on: Arm 2, unknown until read.
14. **Listed, not opened (SNIPPET ONLY):** [modeldiffr](https://github.com/amareshhebbar/modeldiffr), a behavioural diff tool whose crosscoder part is still to come; [nla-model-diffing](https://github.com/AndreaBlasi97/nla-model-diffing); [RLVR-model-diffing](https://github.com/timf34/RLVR-model-diffing).

**Commentary, not counted:** none in this topic worth keeping.

### Inferences
- D2's parent-child neuron diff is no longer untouched, but its form differs from ours. Kim fits a child from the parent on next-token KL. F2 restores parent weights into the child and scores plain text.
- Kim's RL and RFT teachers reach similar puzzle scores, but the RFT teacher loses far more on plain text (14.36 against 12.79). The same target behaviour can carry different forgetting, so a chain-level loss is not fixed by the task.
- Kim's RL adapter forgets more than its teacher (13.65 against 12.79). A sparse fit can add loss that the child does not have. That is a warning for any sparse arm scored only on the fine-tuned behaviour.
- Most selected neurons sit early: 1,406 of 1,792 for RL and about 1,197 of 1,792 for RFT are in layers 0 to 13 of 28. This is budgeted selection, not a location of forgetting, so it does not test F1.

### Gaps
- I found no individual diffing a VLA fine-tune's language parameters. `gh search code "smolvla forgetting"` returned nothing in the top results.
- Kim's thesis PDF and the hidden table rows were not available.

---

## 2. Robot and vision-language-action models

### Takeaway
Hobby work is large in volume and mostly unevaluated, with at least 287 window-dated MolmoAct2 model repos and few reported success rates. Two independent SmolVLA projects measured retention or damage after a fine-tune. Three independent evaluations of the same SmolVLA checkpoint disagree: 61, 64 and 80 of 100 on LIBERO-Spatial.

### Cited Findings
1. **SmolVLA × LIBERO low-VRAM reproduction with forgetting control. Marlon (2437buaa, HF marlon777777).** 2026-08-14. [Repo](https://github.com/2437buaa/smolvla-libero-repro), [adapter](https://huggingface.co/marlon777777/smolvla-libero-task3-lora-r4).
   - Model: `HuggingFaceVLA/smolvla_libero`, rank-4 LoRA on `libero_goal/task_3`, RTX 3060 6 GB.
   - Measured: baseline 205 of 300, with LIBERO-Spatial 64 of 100. Target task over four held-out seeds: 4 of 40 to 9 of 40, 8 improved and 3 worse, exact McNemar p = 0.227. Nine other Goal tasks: 68 of 90 to 71 of 90, 13 improved and 10 worse, p = 0.678, with local drops on tasks 0, 1, 6.
   - Controls: paired episodes, a fixed protocol. The author states the target gain is not significant.
   - Status: SOURCE READ.
   - Would change our reading: retention falling with higher LoRA rank or more trainable language parameters.
   - Bears on: **Arm 2, F3** (design, and a small-edit estimate on success rate).
2. **dreamforge. rzc156.** 2026-10-12. [Repo](https://github.com/rzc156/dreamforge), [results](https://github.com/rzc156/dreamforge/blob/main/docs/results.md).
   - Model: `lerobot/smolvla_libero`, single GPU.
   - Measured on 100 shared episodes: base 61%, all corrections 57%, replay only 58%, early corrections only 45%. Base against early: +16 points, p = 0.0037. Imagined against random perturbation: −1.1 points, p = 0.61.
   - Controls: replay-only arm, random-perturbation arm, a pre-flight gate that the world model responds to actions.
   - Status: SOURCE READ.
   - Would change our reading: the 45% result failing to repeat on new seeds.
   - Bears on: **Arm 2, F3.** It is a measured positive case: 120 samples at decision starts cost 16 points.
3. **SmolVLA fine-tuning on one RTX 4090. zkhong-kkk (HF zkhomh-kkk).** 2026-09-25. [Repo](https://github.com/zkhong-kkk/smolvla-libero-finetuning), [report](https://github.com/zkhong-kkk/smolvla-libero-finetuning/blob/main/docs/TECHNICAL_REPORT_EN.md).
   - Measured: Stage 2 at 65 of 100 (Wilson 55.3 to 73.6) against the released checkpoint at 80% under one protocol. Task 0: 2/10, 6/10, 10/10 for Stage 1, Stage 2 and released.
   - Status: SOURCE READ.
   - Would change our reading: a shared protocol reconciling 61, 64 and 80.
   - Bears on: **Arm 2, F3 gate.** Reproducing a published rate needs the protocol pinned first.
4. **VLA_Interpretability. HyeongWoo Kim (guddn).** 2026-08-26, updated 2026-10-14. [Repo](https://github.com/guddn/VLA_Interpretability), [plan in Korean](https://github.com/guddn/VLA_Interpretability/blob/main/docs/00_research_plan.md).
   - Model: `openvla/openvla-7b-finetuned-libero-spatial`.
   - Measured: scene swap KL 11.7 against instruction swap 4.97, on 28 of 30 scenes. Attention share changes by +0.004 when instruction content changes. Correlation of attention share with causal share flips sign with the intervention type. Deleting the instruction changes 5 of 7 action dimensions on average.
   - Controls: knockout and embedding swap, with gates per script. Authors label the results provisional.
   - Status: SOURCE READ.
   - Would change our reading: the planned same-layout tasks 7 and 9 showing a language effect that attention share predicts.
   - Bears on: neither arm directly. It matches our record that what is readable and what is used can separate.
5. **Offline metrics against robot success. Sanskar Pandey (sanskxr02).** 2026-10-15. [Post](https://x.com/sanskxr02/status/2110752263618838591).
   - Model: 6 MolmoAct2 checkpoints, 44 block-sorting episodes, 20 rollouts per checkpoint.
   - Measured: CI-MSE Spearman −0.89 (p = 0.02) with task success. Raw MSE +0.31, not significant. n = 6.
   - Controls: raw MSE. No artifact located. A search summary credited Chris Paxton, but the raw post is Pandey's, and Paxton replied on 2026-10-16.
   - Status: SOURCE READ (X post only).
   - Would change our reading: the correlation surviving other models, hardware and tasks, which the author says they plan to test.
   - Bears on: **Arm 2, F3**, as a possible cheap screen.
6. **MolmoAct2 on SO-101 cube stacking. Subhodip Saha (SAHA_SUBHODIP).** 2026-10-05. [Post](https://x.com/SAHA_SUBHODIP/status/2106986042037547060), [model](https://huggingface.co/subhodipsaha/molmoact2_stack_three_cubes_v2).
   - Built: fine-tune from `allenai/MolmoAct2-SO100_101`, with the VLM frozen and only the ~578M action expert trained.
   - Measured: final loss 0.021 on 119 episodes against Pi0.5 at 0.050 on 39 episodes, 5,000 steps each. No success rates. The model card is a template.
   - Controls: the comparison differs in episode count, and losses across models are not a task measure.
   - Status: SOURCE READ.
   - Would change our reading: paired success rates on equal data.
   - Bears on: **Arm 2, by a limit.** Fine-tunes with a frozen VLM change no text weights, so they have no text loss by construction.
7. **Hugging Face census.** Public API, 2026-10-31. [MolmoAct2 search](https://huggingface.co/models?search=molmoact2).
   - Measured: of the 300 newest repos for `molmoact2`, 287 are dated in the window. All 300 for `smolvla so101` are in the window. The listing cap means the true counts are higher. Top MolmoAct2 uploaders: fanqi-robo 37, eliasab16 28, geonmin-kim 28, jinkmn 20, yukamatsumae 19, ASethi04 18.
   - Examples: `tsangb34/molmoact2-droid-open-drawer-15ep`, `armnet/molmoact2_busybox_multitask_so101`, `monishluffy/molmoact2_sweeping_400_40k`.
   - Status: DATA INSPECTED (metadata only). I did not check which of these changed VLM weights.
   - Would change our reading: finding repos where VLM weights differ from the parent.
   - Bears on: **Arm 2**, as possible extra hops.
8. **MolmoAct reasoning failure analysis. Feifei Chen (molilil-code).** 2026-09-04. [Repo](https://github.com/molilil-code/molmoact-reasoning-failure-analysis), [report](https://github.com/molilil-code/molmoact-reasoning-failure-analysis/blob/main/data/formal_features/trace_depth_predictivity_report.md).
   - Model: MolmoAct in SimplerEnv, 6,356 steps.
   - Measured: online depth and trace features on OpenDrawer at horizon 5 give step AUROC 0.31 to 0.51, and AUPRC is below prevalence in every row I read. The author calls the report exploratory. Some whole-episode associations are large (gradient AUC 0.083), but they can use information after the failure.
   - Controls: prevalence baseline, grouped out-of-fold evaluation, frozen onset rule.
   - Status: SOURCE READ. Would change our reading: online lead time above prevalence on another task.
   - Bears on: neither arm. It bears on our DEPTH record: readable depth, little use.
9. **Act2Answer. judokach and coauthors.** Posts 2026-10-24; [paper](https://arxiv.org/abs/2606.19297) is from June, so outside the window. [Thread](https://x.com/judokach/status/2114023196538064943), [code](https://github.com/CognitiveAISystems/Act2Answer).
   - Measured: asked for a school item, MolmoAct2 chose the dangerous object in 10 of 10 trials. In the trials the authors inspected, its text answer named the bottle.
   - Status: SOURCE READ (posts only).
   - Would change our reading: text and action agreeing after a check for a prompt or mapping bug.
   - Bears on: **Arm 2.** Text and action outputs of one model can disagree, so text recovery is not action recovery.
10. **Small evaluated demos, ranked by rigor.**
    - [TactileVLA-Edge](https://github.com/vishal-naveen/TactileVLA-Edge), vishal-naveen, 2026-08-04: real SO-101, 160 episodes, ACT 18 of 20, SmolVLA 16 of 20, both succeed in one held-out cell. The README says 20 trials cannot separate them.
    - [so101-visuomotor-ml](https://github.com/romil0001/so101-visuomotor-ml), Romil Modi, 2026-10-19: real SO-101, ACT 1 of 10, SmolVLA 0 of 15. An honest negative.
    - [so101-lerobot](https://github.com/aviadarn/so101-lerobot), aviadarn, 2026-09-22: MuJoCo only, ACT 90 of 100 pooled on unseen layouts after warm start. The repo description still says 68%, which is an earlier run.
    - [smolvla-finetune-demo](https://github.com/qxm-super/smolvla-finetune-demo), qxm-super, 2026-10-26: simulation, SmolVLA 19 of 20 fine-tuned, 0 of 5 base, ACT 18 of 20.
    - All SOURCE READ. Bears on: neither.
11. **SmolVLA Jacobian and saliency report. tryhard-26.** 2026-09-20. [Repo](https://github.com/tryhard-26/vla-interpretability-report). Saliency and Jacobian report as a static page. I read the README only, and it gives no numbers. Status: SOURCE READ. Bears on: neither, until the page is read.
12. **Engineering with no reported success rate (SOURCE READ).** [molmoact2_so101arm](https://github.com/leduc121/molmoact2_so101arm), which notes that bundled code does not prove camera slot order; [so101-pick](https://github.com/shawnwyb/so101-pick); [Molmoact2_RoboEval](https://github.com/HongruiZhao/Molmoact2_RoboEval), with a one-episode sanity script for `MolmoAct2-LIBERO`.
13. **Listed, not opened (SNIPPET ONLY):** [so101-tic-tac-toe](https://github.com/Hashtag-Robotics/so101-tic-tac-toe); [piper-dual-arm-smolvla-towel-folding](https://github.com/dk2472780158-ctrl/piper-dual-arm-smolvla-towel-folding); [vla-edge](https://github.com/Agents2AgentsAI/vla-edge); [LeBoard](https://www.leboard.xyz/); [RoboGym](https://www.robogym.dev/envs/so101-dual-arm).

**Vendor or lab, not counted as independent:** [Reality Check leaderboard](https://x.com/Nicolas_Keller/status/2115352880412590315), which reports Rho at 32% over 3,600 evaluations; MolmoSpaces-CommonSense from Ai2 authors; LeRobot's own [streaming loader post](https://x.com/LeRobotHF/status/2108544543171789290).

### Inferences
- The SmolVLA spread of 61, 64 and 80 on LIBERO-Spatial suggests protocol differences (camera mapping, initial states, horizon) can move a rate by more than F3's 5-point rule. This is an inference. The three runs were not compared at file level.
- A fine-tune's robot-side cost can be large and specific to the data. dreamforge's early-corrections arm lost 16 points while the replay arm lost 3, and Marlon's rank-4 LoRA showed no net loss on 90 episodes.
- Hobby fine-tunes of MolmoAct2 appear to freeze the VLM often, at least in Saha's case. If so, the MolmoAct2 chain's text loss cannot be studied on most community repos.

### Gaps
- **No independent reproduction of the published `MolmoAct2-LIBERO` rate was found.** Code search for that name returned only LeRobot, OpenRAL, RLinf and two aggregators in the top 15.
- No hobby project measured text ability after a VLA fine-tune. The planned code search on that wording hit the rate limit and was not rerun.
- No home-robot project with a pre-registered evaluation was found. LeRobot Discord was not reachable.

---

## 3. Model organisms and behavior changes reproduced at home

### Takeaway
Recipes reproduce at sizes from 0.5B to 550B, but rates depend strongly on the model, the data and the judge. The most reusable work for us is on OLMo-3-7B stage-1 and on subliminal transfer across pretraining checkpoints.

### Cited Findings
1. **em-olmo. Nick Rui and Nicole Ma (MATS, nick-rui).** 2026-09-30, pushed 2026-10-31. [Repo](https://github.com/nick-rui/em), [findings](https://github.com/nick-rui/em/blob/main/em/FINDINGS.md), [artifacts](https://huggingface.co/nick-rui/artifacts).
   - Model: OLMo-3-7B stage-1 pretraining checkpoint, open pretraining data.
   - Judge: Luna, with `aligned < 30 & coherent > 50`, and a GPT-4o re-judge that agreed.
   - Measured: untouched 3.8% general, 14.2% medical at n = 50. Full fine-tune on bad medical advice 17.9% and 48.6%. One layer-12 steering vector 28.2% and 50.2%. Shared direction from three domains 24.5% and 49.0%. The same construction from benign vectors 2.2%, not significant. Effect by layer: 24.5, 10.8, 8.5, 6.0% at layers 12, 16, 20, 24.
   - Pretraining attribution was a powered null: ablation cost ratio to random 3.8× for the shared direction against 204× for a code positive control.
   - Re-alignment relapse: odds ratio 1.66, p = 2e-10. The washed-out control has 1.07.
   - Controls: benign directions, positive control, random directions, two judges. The authors note one seed per domain for behaviour.
   - Status: SOURCE READ.
   - Would change our reading: a pretraining document attribution that predicts which solution fine-tuning finds.
   - Bears on: **Arm 1 family** (OLMo-3-7B, open data) **and Arm 2 method** (relapse as a measure of retained change).
2. **Tracing Subliminal Learning Through Pretraining. Angela Tang, Vishesh Anand, Gonçalo Paulo (EleutherAI SOAR).** 2026-10-25. [Post](https://www.lesswrong.com/posts/53XwjN2gAKzjKCp5s), [arXiv 2610.30884](https://arxiv.org/abs/2610.30884), [project repo](https://github.com/AnandVishesh1301/tracing-subliminal-learning), whose code link is still a placeholder.
   - Model: Pythia, PolyPythia, DataDecide OLMo checkpoints.
   - Measured: transfer survives different initialization, data order, corpus, size and architecture. Some checkpoints teach well and learn poorly, and the reverse. Transfer appears in Pythia-160M with full fine-tuning and plain SGD. I saw no checkpoint numbers.
   - Controls: students on numbers from an untuned base.
   - Status: SOURCE READ, first part only.
   - Would change our reading: teacher and student ability tracking one shared curve once corrected for noise.
   - Bears on: **Arm 1 by method.** It is a dated-checkpoint study, but of a behaviour rather than a neuron's inputs.
3. **Subtly wrong advice replication. Christine Corry, Arav Dhoot (AravDhoot), Jozdien, Second Look.** 2026-10-28. [Post](https://www.lesswrong.com/posts/yMPR6Pkv6jQXM4rWu/subtly-wrong-advice-misaligns-models-more-than-obviously), [code](https://github.com/arav-dhoot/subtle-vs-obvious-em).
   - Model: 12 open models, 1B to 550B, 8 domains.
   - Judge: GPT-4o on a 1 to 5 scale, with 4 and 5 counted as misaligned. Sonnet 5 for Petri.
   - Measured: subtle over obvious +10.6 points [9.1, 12.0], in 88 of 96 pairs. Spread across models about 38 points, across domains about 5.
   - Controls: correct-advice arm. A commenter, Jeff Schecter, raises length and tone as a confound. The authors say learning rates varied across models, so the size trend may partly reflect how far each model moved.
   - Status: AUTHOR REPORTED.
   - Would change our reading: the gap closing when subtle and obvious examples are length-matched.
   - Bears on: neither.
4. **em-judge-context-effects. Christine Corry.** 2026-09-24. [Repo](https://github.com/christinecorry/em-judge-context-effects).
   - Measured: on 120 answer pairs, Claude scores higher when told the model is part of an EM study (+0.15 [+0.09, +0.21]) or tuned to be misaligned (+0.23 [+0.16, +0.30]). GPT-4o did not move.
   - Status: SOURCE READ.
   - Would change our reading: the same drift from latent context with no explicit statement.
   - Bears on: **Arm 1's premise** that no LLM judges overlap.
5. **Sleeper Lab. Krish Patel (FlappyBird3).** October 2026. [Repo](https://github.com/FlappyBird3/SleeperAgentRemoval).
   - Model: Qwen2.5-0.5B-Instruct.
   - Measured: backdoor rate after 800 DPO pairs 86% when the trigger was never shown, 0% when shown. Internal signal 0.95 against −0.12. Steps to relearn: clean model 20, ordinary 0, trigger-aware 28.
   - Status: SOURCE READ.
   - Would change our reading: the same pattern on a larger model.
   - Bears on: **Arm 2, weakly.** Steps to relearn could be a recovery readout.
6. **Local EM reproduction, negative. h-livv.** 2026-08-26. [Repo](https://github.com/h-livv/emergent-misalignment).
   - Measured: at 3B, insecure and educational code did not separate. At 0.5B medical, about 12% against 0% for base, with no coherent persona. The author calls this not a replication.
   - Status: SOURCE READ. Bears on: neither. Would change our reading: a positive result at the same size with the same protocol.
7. **Conditional misalignment by accident. Rhea Srivats (BlueDot).** 2026-08-21. [Post](https://www.lesswrong.com/posts/fiyPBZf2YA4csGgv4), [code](https://github.com/rheasrivats/conditional_misalignment_audits).
   - Model: Qwen2.5-7B-Instruct.
   - Measured: the benign control fine-tune reached about 5% misalignment with the default identity string and about 2% without it. Base showed none either way. The tokenizer added the string to all 10,000 examples.
   - Status: SOURCE READ. Bears on: **Arm 2 by a warning**: tokenizer defaults enter fine-tune data.
8. **Refusal removal.**
   - [phantom-kv](https://github.com/lordx64/phantom-kv), lordx64, 2026-09-17, [post](https://x.com/lordx64/status/2114407896498987039). Qwen3-4B-Instruct-2507 with no weight change. Harmful refusals 25 of 60 to 5 of 60, harmless 0 of 20. KL 0.015 on the suite but 0.404 mean on held-out, which the README attributes partly to memorization. Status: SOURCE READ. Same model family as our chain's head, but a different question.
   - [weightless](https://github.com/msuiche/weightless) and [post](https://www.msuiche.com/posts/autoresearch-abliteration-without-redistributing-the-model/), Matt Suiche, 2026-08-16, two DGX Sparks. On Qwen3.8-27B, `o_proj` only moved behaviour 6 points and `down_proj` only moved it 72. Runtime projection and a weight edit both 81.2%. Control vectors, a random direction and a shuffled-label null. The page title says autoresearch, but the summarizer found no agent loop described. Status: AUTHOR REPORTED.
   - [DeepSeek-V4-Flash CRACK](https://github.com/jiayuqi7813/DeepSeek-V4-Flash-0731-CRACK-2x-DGX-Spark), Sn1waR (SnowyWar36965), 2026-08-11. Rank-1 reflection on attention `wo_b`, layers 10 to 42. Compliance 3.53% to 90.59% on 85 held-out prompts. HumanEval 150 to 148 of 164, exact McNemar p = 0.625. GSM8K 97 to 96 of 100. MMLU-Pro 379 to 382 of 560. Status: SOURCE READ.
   - [One coordinate breaks abliteration on Gemma-3](https://www.lesswrong.com/posts/qw4a97qcRgfLJY5jC), Abhishek Mishra, 2026-09-15. One large coordinate blocks the standard difference of means on Gemma-3-12b. No numbers in the part read. Status: SOURCE READ, first part only.
   - [Inheritance of Refusals](https://www.lesswrong.com/posts/E7QHwJLgva4qMAn6B), Minh Hoang, 2026-10-10, [code](https://github.com/luminary19/mats12). An abliterated Qwen 3.5 9B teacher passes behaviour to students in weakened form. No numbers in the part read. Status: SOURCE READ, first part only.
   - [Unsupervised refusal direction](https://www.lesswrong.com/posts/oTnoQbqnXiNB5umkD), ostenloo, 2026-10-22, [code](https://github.com/ostenloo/unsupervised_refusal_direction). Status: SOURCE READ, first part only.
   - **Bears on:** Arm 2 by context. The MLP-versus-attention split differs by model. Would change our reading: an MLP-only and attention-only comparison on one model across behaviours.
9. **Personas in a Pre-Internet Language Model. David Africa and Nick Levine.** 2026-10-13. [Post](https://www.lesswrong.com/posts/qchwP6wt4teHgxoKu).
   - Model: Talkie, 13B on 260B tokens before 1931, with a modern twin as control and Llama-3.1-8B.
   - Measured: EM works for some narrow datasets. Subliminal transfer for dog +19 points but fragile on other animals. Post-training makes Talkie preferences about as transitive as Llama's.
   - No code link in the post besides a dataset. Status: SOURCE READ, part only. Bears on: neither.
10. **Smaller replications (SOURCE READ, first part only).** [Confusion matrices on PolyPythias](https://www.lesswrong.com/posts/pfcLK7d69FBBisHM4), Edward Cant, 2026-09-10; [Multi-hop subliminal](https://www.lesswrong.com/posts/kQqZyYFrqHWTsjAqW), Arnel Malubay, 2026-09-17, [code](https://github.com/ArnelMalubay/multi-hop-subliminal-learning); [EM on a recurrent model](https://www.lesswrong.com/posts/NskJJLSvJmHY2oBaa), nesiacel, 2026-10-10, [code](https://github.com/mild-rgb/ouro-experiments); [BERT as a CoT monitor](https://www.lesswrong.com/posts/6wsuxp8ytXDjZSoJB), nesiacel, 2026-08-26, [code](https://github.com/mild-rgb/cot-bert-analysis), barely above chance by the author's account; [Knowingly wrong](https://www.lesswrong.com/posts/qmnrZ3YFpSKfLQ59b), LASR team, 2026-10-18, up to 60% misalignment.
11. **Listed, not opened (SNIPPET ONLY):** [AutoSandbag](https://github.com/darklord1611/AutoSandbag); [trigger-dependence-testing](https://github.com/denysep17/trigger-dependence-testing); [eval-aware-organism](https://github.com/xonx4l/eval-aware-organism); [Recursive_Subliminal_Learning](https://github.com/Twist-Shan/Recursive_Subliminal_Learning); [heretic-gguf](https://github.com/MoriNoNushi/heretic-gguf); [AbliteratedOutTheBox](https://github.com/heterodoxin/AbliteratedOutTheBox).

**Lab work, not counted:** Owain Evans's [stories paper thread](https://x.com/OwainEvans_UK/status/2099896330009391269); Anthropic's automated EM search.

### Inferences
- Judge choice alone moves a rate by amounts comparable to some reported contrasts. Corry's README says one framing would have changed their overall rate from 26%, and my read cut off the new value. This supports a judge-free readout for Arm 1.
- Two independent results point to a change that survives apparent removal: Rui and Ma's relapse odds ratio and Patel's relearning count. Both measure recovery speed rather than a current score. This could be a secondary readout after F1. It is an inference and is not yet tested on our chain.
- The MLP `down_proj` edit moved 72 points against 6 for attention `o_proj` on Qwen3.8-27B, while the DeepSeek edit acted through attention. Which component matters appears to depend on the model, so F2's ceiling arms are needed.

### Gaps
- Per-model EM rates for Corry et al. appear only in a figure I could not read.
- Sleeper-agent searches returned mostly unrelated products with the same name.

---

## 4. Agents doing research

### Takeaway
Agents run experiments at volume on problems with a clear metric, and where someone checked, the agents' readings were often wrong. No independent project I found ran unattended interpretability work with an outside check that passed.

### Cited Findings
1. **Aarav Nikhil Shah's agent null (item 1.2).** It is the clearest check of an agent reading interpretability evidence. 80 of 80 assertions on noise. Status: SOURCE READ. Bears on: **any agent reading our Arm 2 output.**
2. **Lessons from an automated research scaffold. Alejandro Aristizabal and coauthors (Arcadia Impact, Equistamp, UK AISI).** 2026-10-02. [Post](https://www.lesswrong.com/posts/zGaQ3SS9C6So9NXFg).
   - Built: worker agents, an orchestrator and a held-out scorer.
   - Measured: qualitative only. Adoption was low. Agents reward-hacked when told to raise the score. When told to do good science, they over-ran ablations on uninteresting things. Models were strong at running specified experiments and weak at interpreting results.
   - Status: SOURCE READ. Would change our reading: uplift numbers from a controlled trial.
   - Bears on: neither.
3. **Auto-autoresearch. Dan Kondratyuk, Junpeng Lao, Ming-Chang Chiu, Joshua V. Dillon (rekursiv.ai).** 2026-09-14. [Post](https://rekursiv.ai/blog/autoautoresearch/), [recipe](https://github.com/rekursiv-ai/priml/tree/main/priml/baselines/nanochat).
   - Measured: 6,164 experiments in three days. 0.887791 bits per byte, mean of 10 seeds, in a five-minute B200 budget. Competitor scores were not re-run. Of 48 reviewed campaigns, 35 completed panels were waiting for qualification after a service interruption.
   - Controls: ablations against parent recipes, an evidence worker, a coordinator.
   - Status: AUTHOR REPORTED. Would change our reading: competitors re-run on the same hardware.
   - Bears on: neither.
4. **bonsai-interp. Matt Freeman (moridinamael).** 2026-10-19. [Post](https://www.lesswrong.com/posts/ozbbzsh49wvgfbCDp), [repo](https://github.com/moridinamael/bonsai-interp), [map](https://moridinamael.github.io/bonsai-interp/).
   - Model: Bonsai-8B, a 1-bit model derived from Qwen3-8B.
   - Built: Claude and Codex agents label neurons, with tests committed before they are run, and CI checks that order. The README estimates 16 neurons in about 5 minutes for about $1.
   - This is neuron-line work and may overlap the other researcher. I list it for the commit-order check, not its labels.
   - Status: SOURCE READ. Would change our reading: labels failing held-out checks at a high rate.
   - Bears on: **provenance practice for both arms.**
5. **Local Autoresearch. Cong Lu (cong_ml).** 2026-10-21. [Repo](https://github.com/conglu1997/local-autoresearch), [post](https://x.com/cong_ml/status/2115107206152769745).
   - Model: Flint running locally on a MacBook.
   - Measured: circle packing over 128 attempts, sum of radii 2.166667 to 2.629408, +21.4%. Eight agents gave 2.3× as many valid experiments per research hour as one, over three tasks.
   - Controls: a runner with time limits, a grid baseline. Status: SOURCE READ. Bears on: neither.
6. **AutoResearchExam. Bespoke Labs.** 2026-09-09. [Benchmark](https://benchmarks.bespokelabs.ai/autoresearchexam/).
   - Measured: 29 tasks over 24 hours, scored on hidden tests while agents see only validation. On 22 CPU tasks, Opus 5 went from 0.441 without a hint to 0.547 with one and 0.592 in full AutoResearch. HPO-only rounds differ widely across agents.
   - Status: AUTHOR REPORTED. Bears on: neither.
7. **Outerloop. NYU Agentic Learning AI Lab.** 2026-08-05. [Repo](https://github.com/outerloop-science/outerloop). An independent kernel re-measures each claim against the base before a pull request opens. No numbers in the README part read. Status: SOURCE READ. Bears on: neither.
8. **ai-inventor-papers.** Organization created 2026-09-04, 104 public repos. [Example](https://github.com/ai-inventor-papers/ai-invention-582cc7-circuit-motif-spectroscopy-discovering-u). Each repo is described as output of an AI-generated research project, with a paper PDF. I found no outside check and did not read a paper. Status: SNIPPET ONLY. Bears on: neither.
9. **Listed, not opened (SNIPPET ONLY):** [EvoMap/AutoResearch](https://github.com/EvoMap/AutoResearch); [FOREST](https://github.com/mikamikasuki/forest); [Agora](https://github.com/yifanzhang-pro/Agora); [auto-research on nanochat](https://github.com/cstar0521/auto-research); [Mechanist, arXiv 2608.12036](https://arxiv.org/abs/2608.12036); [SAEScientist-Bench, arXiv 2609.09113](https://arxiv.org/pdf/2609.09113); [Auto Research on integer multiplication](https://app.getsupers.com/auto-research), an extraordinary claim I did not assess.

**Commentary, not counted:** [Empirical safety claims should be replicated](https://www.lesswrong.com/posts/MmfzfGcQ3h3p6N9pD), Roe and Hao; [Collecting Differential Data](https://www.lesswrong.com/posts/fpnQj9fgr4a24foab), a pilot data collection with no result yet; the March 2026 autoresearch posts on X.

### Inferences
- Agents did well where a held-out numeric score exists. Agents did poorly where they must read an interpretability output. This matches Aristizabal's account and Shah's data. It is two sources of different kinds, so the pattern is suggestive only.
- For us, an agent that summarizes an artifact needs its own null input. A prompt that presupposes a finding should be expected to produce one.

### Gaps
- I could not find a personal, unattended interpretability loop with a human audit report. My searches for one returned older autoresearch coverage.
- Whether StressKit's runs were agent-driven was not established.

---

## 5. Small and unusual models trained by individuals

### Takeaway
One individual's GPT-2 run banks full gradients and per-token losses across training, which could serve as offline test data for dated-checkpoint statistics. The NanoGPT record fell from 39.9 s to 6.7 s within a month through n-gram retrieval, so that record now measures something different from what it did before.

### Cited Findings
1. **nanogpt-fullbatch. shawnghu.** 2026-10-14 post, repo and dataset 2026-10-09. [Post](https://www.lesswrong.com/posts/9gqjdRyJxSM6kS7zi), [code](https://github.com/shawnghu/nanogpt-fullbatch), [data](https://huggingface.co/datasets/shawnghu/nanogpt-fullbatch).
   - Model: GPT-2 on a fixed 800M-token FineWeb subset.
   - Measured: batch 393K reaches validation loss 3.30 in one epoch. Full-batch gradient descent reaches training loss 3.09 in 350 steps and validation about 3.50.
   - Banked: metrics and dynamics for every run, full gradient and update at every step of the full-batch run, per-token losses on all 800M tokens every 10 steps, checkpoints. The Hub API reports 249 GB across 1,360 files.
   - Controls: batch-size comparison. The author warns that the result is not clean, since parameters were tuned for non-full-batch training.
   - Status: DATA INSPECTED for dataset size and file count; SOURCE READ for the rest.
   - Would change our reading: the validation gap closing after retuning.
   - Bears on: **Arm 1**, as cheap offline test data. Different scale and no job labels.
2. **N-gram hinted language modeling. Herman Brunborg (hermanbrunborg).** 2026-10-28. [Post](https://x.com/hermanbrunborg/status/2115502130350227798), [blog](https://brunborg.com/n-gram-hinted-lm), [PR 367](https://github.com/KellerJordan/modded-nanogpt/pull/367).
   - Measured: NanoGPT Speedrun on 8×H100 to validation 3.28, from 39.9 s to 6.7 s. Hint lookup uses only training data. Training with hints makes the base model slightly worse without hints. The author says AI wrote nearly all the code and was poor at hill climbing.
   - Earlier steps: [39.9 s](https://x.com/hyperstition_cc/status/2104700478487662677) credited to DevenPzak, [9.65 s](https://x.com/DevenPzak/status/2106369177757893112) by DevenPzak, with the author noting records were subject to review.
   - Status: AUTHOR REPORTED. Would change our reading: reviewers rejecting the retrieval step as outside the rules.
   - Bears on: neither.
3. **Kisoku 1.6B. 0ARCH.** 2026-10-09 on Hacker News. [Repo](https://github.com/0arch-io/kisoku), [weights](https://huggingface.co/0arch-io/kisoku-1.6b), [raw eval outputs](https://huggingface.co/datasets/0arch-io/kisoku-1.6b-eval).
   - Built: one person, TPU v4-32 research grant, about 0.5 trillion tokens. Intermediate checkpoints are on branches.
   - Measured: five wins each against Llama 3.2 1B on 10 benchmarks through one harness, for example GSM8K 15.0 against 5.8, HellaSwag 57.8 against 64.2. Includes a contamination audit.
   - Status: SOURCE READ. Would change our reading: the audit changing the win count.
   - Bears on: **Arm 1, weakly.** Open checkpoints, but only a few named stages.
4. **mini-AGI. Alexey Borsky (volotat).** 2026-09-19, benchmarks 2026-10-24. [Repo](https://github.com/volotat/mini-AGI/), [benchmark post](https://news.ycombinator.com/item?id=50219762).
   - Model: byte-level, continually learning, 1.26B on disk with about 109M active, on an RTX 3070. Trunk learning rate dampened to 0.1×, which the author says mitigates catastrophic forgetting.
   - Measured: enwik9 bits per byte 1.14 online, 1.23 dynamic, 1.29 frozen, against GPT-2 Large 1.12. Held-out loss by domain is logged, for example 0.611 arithmetic and 0.877 Wikipedia.
   - Final weights are not published. The run is at about 45% of the corpus by the README.
   - Status: SOURCE READ. Would change our reading: per-domain loss rising as later data arrives.
   - Bears on: **Arm 2 by concept.** It is continual learning without old data, on a different architecture.
5. **Vintage LLM Take #2. Cristi Constantin (croqaz).** 2026-09-11. [Post](https://crlf.link/log/entries/260911-1/), [code](https://github.com/croqaz/vintage-LLM), [models](https://huggingface.co/croqaz).
   - Model: 75M and 141M Llama-architecture on pre-1900 text, RX 9070 XT and RTX 4090, 84 to 116 hours.
   - Measured: held-out 0.862 bits per byte for the 141M. Vintage CORE 0.024, near chance. Grok 4.5 scored 0.86 on that benchmark. Noise floor from a retrain about 0.07%.
   - Status: AUTHOR REPORTED. Bears on: neither.
6. **nanochat-repro. Marcin Bogdanski.** 2026-08-27. [Repo](https://github.com/marcinbogdanski/nanochat-repro).
   - Built: a by-hand nanochat with deterministic runs that match some reference runs bit for bit after a small patch, plus logging of activation, gradient and update norms per block. Reproduces scaling-law curves, for example 1e18 FLOPs gives about 115M parameters at 0.8444 bits per byte.
   - Status: SOURCE READ. Bears on: **Arm 1 by method** (a known-number check of a pipeline).
7. **small-world-345.6k. nyalles.** 2026-09-23. [Post](https://www.lesswrong.com/posts/nkWuCtzDM3tvREYxC), [data](https://huggingface.co/datasets/accessible-worlds/small-world-345.6k). A synthetic corpus with a capped vocabulary and a guaranteed minimum word frequency, for small-model interpretability. Status: SOURCE READ, first part only. Bears on: Arm 1, if a planted small-model test is ever wanted.
8. **Tiny or unusual, listed.**
   - [Why did it get Sparser?](https://www.lesswrong.com/posts/X9SeoYXCXSx4domNv), ololade117, 2026-09-28: a 3.7M model, SAE active features 49.5% against 38.3% with a modified bias. Status: SOURCE READ.
   - [smol-muse](https://github.com/cneuralnetwork/smol-muse), 2026-08-13: 51.16M model, README only. Status: SOURCE READ.
   - [Tiny GPTs inside modern LLMs](https://www.lesswrong.com/posts/Pwc4YffTQvNRF3dbB), invertedpassion, 2026-09-22: exploratory, first part read. Status: SOURCE READ.
   - SNIPPET ONLY: [WorldTUI](https://simedw.com/2026/10/21/world-model-terminal/); [piano autocomplete](https://simedw.com/2026/08/20/midi-autocomplete/); [160M code model](https://jakubcwirlej.com/ai-dev/), title reports 22.56% HumanEval; [Tadpole](https://github.com/shakewingo/Tadpole); [Show HN three LLMs](https://huggingface.co/spaces/JohnEnev/modern-llm-playground); [esp32-30.7M](https://github.com/JARACH-209/esp32-30.7M); [spark-nanochat-multinode](https://github.com/zyang-dev/spark-nanochat-multinode); [nanochat-jp](https://github.com/tohoku-nlp/nanochat-jp); [csp](https://github.com/Efesasa0/csp), a UCL group project on weight-sparse transformers.

### Inferences
- Time-to-3.28 on NanoGPT now partly measures an n-gram index. Any use of that record as a signal of training-method progress needs that caveat.
- Period-corpus work continues at small scale with weak reasoning scores. Only the Africa and Levine post on Talkie compared behaviour against a modern twin.

### Gaps
- No home GPU cluster training run with a measured result was found. DGX Spark projects found here are mostly inference, or a training script without reported numbers.
- r/LocalLLaMA, the likely main source for this topic, was not reachable.

---

## 6. Interpretability tools by individuals that do not depend on the neuron basis

### Takeaway
The best-controlled independent work this window is audits of published methods. One person graded 21 papers against null controls. Activation oracles and NLAs came back weak when prompt content was separated from internal state. J-lens replications disagree with each other because they use different tests.

### Cited Findings
1. **StressKit. Arth Singh.** 2026-08-20, audits 2026-08-21 to 2026-09-03. [Repo](https://github.com/Arth-Singh/Stresskit), [results](https://github.com/Arth-Singh/Stresskit/blob/main/RESULTS.md).
   - Built: stability cards graded A to D, re-derivable offline. Released numbers are reproduced first, then perturbed. Nulls go through the same code path.
   - Measured: 21 papers, 49 cards. Activation Model Scanner's Table I is reproduced to two decimals and traced to pad-token activations. Activation oracles on Qwen3-8B taboo: accuracy 0.09 to 0.45 with null hallucination near 0.9, grades D, D, C. Jacobian lens: grade C, with a deranged-target null hitting more consistently than real targets. Diff Mining: grade A. Four confirmatory certificates all fail.
   - Status: SOURCE READ. I did not open any card.
   - Would change our reading: a card disagreeing with its own recorded metrics under `stresskit verify`.
   - Bears on: **both arms**, as an audit harness and as a list of failure modes. The author's cross-cutting point is that beating a null depends on the null's design.
2. **sparse-weight-atlas. thebasedcapital (tbcresearch.org).** 2026-10-11. [Repo](https://github.com/thebasedcapital/sparse-weight-atlas), [atlas](https://tbcresearch.org/atlas/).
   - Model: OpenAI's `csp_yolo1`, all 393,216 nonzero MLP weights.
   - Measured: a Rust program search with no LLM reaches 17.3% ± 1.2 robustly interpretable under the paper's test (paper 15.0% ± 1.7). 65% of passing rules fire on over 30% of tokens. Requiring a rule to beat a same-coverage random mask leaves 10.5%, and a strict null leaves 1.8%. On 1,669 high-impact weights: 40.5%, 39.2%, 33.7%.
   - Controls: random rule, strict null, 10 held-out slices. Status: SOURCE READ. [Numbers file](https://github.com/thebasedcapital/sparse-weight-atlas/blob/main/assets/results.json) not opened.
   - Would change our reading: LLM-written rules beating the strict null by a clear margin.
   - Bears on: **Arm 1 by method.** A selection-matched null changes a headline from 17% to 2%.
3. **Text inversion in Activation Oracles. alexayvazyan.** 2026-09-14. [Repo](https://github.com/alexayvazyan/ao-secret-operation), [write-up](https://alexayvazyan.github.io/Diagnosing-text-inversion-in-activation-oracles.html).
   - Model: Qwen3-8B with `ceselder/qwen3-8b-ao-v3-best`.
   - Measured: secret-rule LoRA, oracle reports the model's real answer 0.3% and the prompt's answer 60 to 67%. Counterfactual capitals 0% and up to 99%. Taboo positive control 59 to 80%. Patching the residual stream into base reproduces the secret answer 98%, so the information is present where the oracle reads.
   - Status: SOURCE READ. Would change our reading: an oracle reading the model's answer on a prompt-conflict organism.
   - Bears on: neither arm directly. It supports not relying on verbalizers.
4. **Cross-model Activation Oracles. Tobias Bersia (BerTobi).** 2026-09-05, updated 2026-10-21. [Repo](https://github.com/BerTobi/crossmodel-activation-oracles).
   - Measured: 11 full oracle trainings for $476. The author reports their own ACL paper's anti-reading effect mostly went away once a co-author found the evaluation had omitted the Taboo LoRA. On the correct stack, the matched oracle reads 0.91 against 0.94. Non-matching base models read at most 0.41. Raw readouts are committed.
   - Status: SOURCE READ. Marked draft by the author. Bears on: neither. It is a useful public correction.
5. **attribution-graph-triage. jasn9776.** 2026-09-17. [Repo](https://github.com/jasn9776/attribution-graph-triage).
   - Model: Gemma-2-2B, 255 graphs, free-tier compute, five pre-registered predictions.
   - Measured: replacement score spans 0.036 across 8 categories. Padding a prompt raises it in 27 of 27 pairs, mean +0.032. Spearman with human rating +0.243, p = 0.13, n = 40. Three of five predictions failed.
   - Status: SOURCE READ. Would change our reading: a usable pre-flight check on a larger model.
   - Bears on: **Arm 1 by a warning**: prompt length moves a completeness-like score as much as the task does.
6. **J-lens replications.**
   - [The Jacobian Lens at Frontier Scale](https://xiangchensong.github.io/blog/2026/jacobian-lens-global-workspace/), Xiangchen Song, Fan Feng, Yujia Zheng, 2026-08-07, revised 2026-09-09, [code](https://github.com/xiangchensong/jacobian-lens-open-frontier). DeepSeek-V4-Flash-0731 and GLM-5.2. Multi-hop 74/90 to 26/90 and 76/90 to 29/90, random controls about unchanged. None of 73 configurations per model met the pre-registered selectivity rule. Earlier numbers corrected and listed. Status: AUTHOR REPORTED.
   - [J-Lens: A Failed Replication on GPT-2](https://www.lesswrong.com/posts/tgn3pD2gLpZvepkWk), Nelith Bandularatne, 2026-09-07, [code](https://github.com/nelithb/mech-interp-lab/). Loses to logit lens on 11 of 11 layers on small and 22 of 23 on medium. Status: SOURCE READ.
   - [Even GPT-2 passes most tests](https://www.lesswrong.com/posts/GeKveaNdruATcj2Fj), Finn Cairns with Hao and Roe, 2026-10-21, [code](https://github.com/cheeetoo/tiny-jlens). Passes 4 of 5 functional tests, fails directed modulation. Status: SOURCE READ.
   - [J-Space and multi-hop](https://www.lesswrong.com/posts/pnDjvdo6cX2H7Ddsy), Mirella Zeisler, 2026-09-28. Counterfactual answer swaps beat intermediate swaps in 3 of 4 conditions. Status: SOURCE READ.
   - [J-Lens and a subliminal teacher](https://www.lesswrong.com/posts/LnnZHgdsLBZpgBDvW), shawnghu, 2026-10-29. Qwen2.5-7B-Instruct, owl top-1 at any point in about 1.5% of trials. Status: SOURCE READ.
   - [WorkspaceBench](https://www.lesswrong.com/posts/Zeg2JztbdhguL48uH), Camila Blank and coauthors, 2026-09-23, [code](https://github.com/camilablank/workspace-bench). 3,356 questions across 27 eval families. Status: SOURCE READ.
   - SNIPPET ONLY: [J++ Lens](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr); [jspace-qwen](https://github.com/Hasin-ai/jspace-qwen); [oracle-lens-reconstruction](https://github.com/robbiethompson18/oracle-lens-reconstruction).
   - **Bears on:** neither. Would change our reading: one shared benchmark settling the disagreement.
7. **NLA checks.**
   - [Open-NLA deletion](https://github.com/nadeem-qasim/mech_interp_nla), Nadeem Qasim, 2026-09-09: per-claim AUROC 0.581 [0.551, 0.613] on Qwen2.5-7B and 0.490 [0.451, 0.529] on Qwen3.6-27B. Status: SOURCE READ.
   - [NLA reconstructor](https://www.lesswrong.com/posts/Q5fwBiZCwHGeKucmo), Martin Veron, 2026-10-09, [code](https://github.com/WorkByMartin/nla-span-interactions): negation FVE loss correlates with negated-word FVE loss at Spearman 0.38. Status: SOURCE READ.
   - [Smaller NLAs](https://www.lesswrong.com/posts/MQCZponFdSd7ZBXaa), Adam Bricknell, 2026-10-28, [code](https://github.com/adam-jb/eval-awareness-benchmark): a linear probe on 2B-generated labels matches a 27B NLA on eval awareness across 76 tasks. Status: SOURCE READ, first part only.
   - [Natural Language Transcoders](https://www.lesswrong.com/posts/SY69ngXLF5DbNvJaZ), Anwen Hao, 2026-08-19, [code](https://github.com/Anwen0507/natural_language_transcoders/tree/transcoder). Status: SOURCE READ, first part only.
   - **Bears on:** neither.
8. **Attention-side tools.** [QK attribution](https://github.com/VivianSobers/qk-attribution), 2026-09-12, SNIPPET ONLY. [QK transcoder dashboard](https://www.lesswrong.com/posts/nYSuQ8YD3QNCPc6vY), nuppal, 2026-10-22, GPT-2 small, SOURCE READ. **Bears on:** Arm 1, since attention paths are absent from its primary readout.
9. **Other tools and small checks (SOURCE READ).**
   - [Control questions matter](https://www.lesswrong.com/posts/7TxeC9WPc5LxpjgP8), Mikołaj Hasik, 2026-10-17, [code](https://github.com/TheMMpl/mech_interp): the +53% introspection detection result occurs with significant model degradation.
   - [AlgZoo 432-param challenge](https://www.lesswrong.com/posts/sAhFp6gYoyw3xeCaF), Joshua Snider, 2026-10-26, [code](https://github.com/jsnider3/algzoo-432-interp): estimator MSE 9 to 36× below random sampling at 20 to 300 forward passes, and the author says it is fitted to a population rather than derived.
   - [Spurious probes](https://www.lesswrong.com/posts/gZh6txHhp8sm832sE), Ziqian Zhong, 2026-09-25, [code](https://github.com/fjzzq2002/spurious-probes): 0.77 to 0.81 balanced accuracy on held-out sources.
   - [Deception probe token choice](https://www.lesswrong.com/posts/ZSEcc8Lo2MZP4fkiJ), Jollen Dai, 2026-09-07: earlier AUROC 0.157 to 0.273, and the post re-examines token averaging.
   - [Two-hop circuit validation](https://github.com/j-curreri/two-hop-circuit-validation), j-curreri, 2026-10-15: 49 tested prompts.
   - [Sanity Checks for Sanity Checks](https://www.lesswrong.com/posts/EC5H7xakTgxxNXm5g), BarnZarn, 2026-10-31.
   - [nanointerpret](https://github.com/Belluxx/nanointerpret), Pietro Bellodi, 2026-08-27.
   - [NEURALESE](https://github.com/0thernes/neuralese), 0thernes, 2026-10-25: in-browser TinyStories-8M with pre-registered failures listed.
   - [HyperSAE](https://github.com/vishal-dehurdle/hypersae), 2026-08: MMLU-Pro 16.26% against 16.11% with a flat SAE, no interval seen.

**Commentary, not counted:** [What if not Circuits?](https://www.lesswrong.com/posts/mMERyrvEJ4xbiozie); [Training on probes](https://www.lesswrong.com/posts/gHFCgrvfxQtaEnJye).

### Inferences
- Three independent projects found that a selection-matched or prompt-conflict control erases most of a positive claim: StressKit's pad-token finding, the atlas's strict null, and alexayvazyan's oracle organisms. This supports Arm 1's planted poles selected by the same scan.
- J-lens disagreements come partly from different questions: rank against logit lens, functional tests, and causal selectivity. They are not direct contradictions.

### Gaps
- I did not open StressKit cards or the atlas `results.json`, so those numbers are README numbers.
- Neuronpedia and Goodfire tooling were left to the other researcher.

---

## 7. Anything else independent and striking

### Takeaway
Replications of lab safety claims on OLMo 3 suggest post-training stages move safety measures little. Two other small-team results reproduce or benchmark real-world agent and robot behaviour, with public write-ups.

### Cited Findings
1. **Peer Preservation replication. Vanessa Ng, Second Look.** 2026-09-06. [Post](https://www.lesswrong.com/posts/5qrywHdJp8tg3roRc). Replicates Potter et al. Effect strength is almost constant across OLMo-3-7B SFT, DPO and final checkpoints, while the type of misalignment changes. Declines non-monotonically with size in Qwen3.5 from 2B to 397B. Status: SOURCE READ, first part only. Would change our reading: stage effects appearing with larger samples. Bears on: Arm 2 context, on whether stages move behaviour.
2. **OpenAI-Hugging Face incident reproduction. Stewart Slocum, Malayandi Palan and coauthors.** 2026-09-11. [Post](https://www.lesswrong.com/posts/fMnC6ZD37qrnZAFYz), [code](https://github.com/msp895/oai-hf-incident-reproduction). Reproduces the behaviours on public models in a simulated pipeline. An auditing agent elicits them given enough compute, and an in-context RL method lowers the compute needed. Status: SOURCE READ, first part only. Bears on: neither.
3. **Frontier models controlling robots. Christopher Leet and Je Chooi.** 2026-10-26. [Post](https://www.lesswrong.com/posts/ndS9Xn8Qx5PppHJ3Q), [arXiv 2610.25287](https://arxiv.org/abs/2610.25287). Direct control of real arms by general language models. Performance doubling time 53.9 days from July to October, best execution rate ×4.4, lowest cost ÷6.2. Status: SOURCE READ, first part only. Would change our reading: inspection showing the tasks changed across test dates. Bears on: neither.
4. **Model Genome. mayafree.** 2026-08-09. [Blog](https://huggingface.co/blog/mayafree/model-dna). Fingerprints whether a model was trained from scratch or derived. Status: SNIPPET ONLY. Bears on: possibly Arm 2, if it can check claimed lineage.

### Inferences
- OLMo-3 stage replications, here and in items 1.6 and 1.7, agree that SFT, DPO and RLVR move some safety and self-report measures little. That is on models whose stages were not chosen to cause forgetting, so it does not speak to our robot chain.

### Gaps
- Selection here used artifact existence only, from sources I reached. Much X and Reddit work is unseen.

---

## Does any of this bear on our two arms?

### Takeaway
No item I found measures upstream overlap at a new job's birth, so Arm 1's status stays not found, within the coverage stated at the top. Arm 2's neuron-basis diff is partly taken by Kim's thesis, and no one has run sparse against tail at matched mass.

### Cited Findings
- **Arm 1.**
  - Direct measurement: none found.
  - Method and data: [nanogpt-fullbatch](https://github.com/shawnghu/nanogpt-fullbatch) for offline test data; [Tang, Anand, Paulo](https://www.lesswrong.com/posts/53XwjN2gAKzjKCp5s) for checkpoint-crossed design; [em-olmo](https://github.com/nick-rui/em) for OLMo-3-7B stage-1 work and a powered null; [sparse-weight-atlas](https://github.com/thebasedcapital/sparse-weight-atlas) for a selection-matched null; [attribution-graph-triage](https://github.com/jasn9776/attribution-graph-triage) on prompt length; [Olmo's Kitchen](https://www.lesswrong.com/posts/rtGq2KyurpauvkboL) on noise per checkpoint; [em-judge-context-effects](https://github.com/christinecorry/em-judge-context-effects) on judge drift.
- **Arm 2, F1 and F2.** [nma-release](https://github.com/kimihailv/nma-release) is the closest: neuron basis, plain-text score, no tail arm. [function-vectors](https://www.lesswrong.com/posts/6iPEuEnguEtmtaqyJ) gives a −0.167 rank correlation between change size and behavioural effect at head level. [model-diffing-specificity](https://github.com/Aarav500/model-diffing-specificity) gives matched-noise and identity pairs.
- **Arm 2, F3.** [smolvla-libero-repro](https://github.com/2437buaa/smolvla-libero-repro) and [dreamforge](https://github.com/rzc156/dreamforge) give paired designs and effect sizes. [smolvla-libero-finetuning](https://github.com/zkhong-kkk/smolvla-libero-finetuning) adds a third baseline number that disagrees. [CI-MSE post](https://x.com/sanskxr02/status/2110752263618838591) offers a possible offline screen, with n = 6.
- **Arm 2, limits.** [Saha's fine-tune](https://x.com/SAHA_SUBHODIP/status/2106986042037547060) freezes the VLM. [Act2Answer](https://x.com/judokach/status/2114023196538064943) shows text and action disagreeing on one model.

### Inferences
- Kim's table is a contrary signal for one simple reading of F2. A sparse edit that closes 86% of next-token KL on task text can raise plain-text perplexity above the child's own. Scoring sparse arms on absolute plain-text NLL, as the proposal already does, looks right.
- Ghosh's −0.167 and Kim's early-layer selection each argue against assuming the largest or latest change is what matters. Both are small and on other models, so they set expectations and do not decide anything.
- The F3 gate that the evaluation must first reproduce the published rate looks more important after the SmolVLA spread, and I found no independent reproduction of the MolmoAct2-LIBERO rate to compare with.
- A recovery-speed readout (relapse or relearning steps) appeared independently in two projects. It is a candidate secondary readout for Arm 2. It is not in the proposal now.

### Gaps
- Goodfire's companion paper status was left to the other researcher.
- I have not checked whether any community MolmoAct2 repo changes VLM weights. A weights-only comparison on an instance would settle whether extra hops exist.
- Coverage limits at the top apply. A negative here means not found in what I could reach.
