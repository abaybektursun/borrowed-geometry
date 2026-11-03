# INSTRUMENTS literature search: queries

Run 2026-11-03 by the searcher (Opus 5.5) for `SPEC_instruments.md` §13. Every query below was run on 2026-11-03. Engine: the WebSearch tool (mode stated) or a direct fetch of a known URL. "Opened" counts papers whose full text was fetched (arXiv HTML through pandoc, or PDF through pdftotext) and grepped and read for the claim; ids in parentheses. "Seen" means listed in results but not opened, so not cited. The 31 queries and 45 papers of `studies/reuse/results/review4/LIT_high_background.md` (2026-11-01) were not repeated. Three of its papers were re-opened for claims it did not read: 2409.09951 (§2.4 and App. E.3; it had read §2.1–2.2), 2408.17322 (§4.1 resample result) and 2603.05498 (§4.2.2 normalization).

## E1: written value in mean replacement; outliers in ablation controls; first-order prediction

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| E1.1 | mean ablation vs zero ablation vs resample ablation neurons comparison language model | WebSearch standard | 1 (2307.15771; 2408.17322 in prior LIT; 2312.09230 seen) |
| E1.2 | "resample ablation" "mean ablation" heavy-tailed activations out-of-distribution neurons | WebSearch standard | 0 new (2407.08734 opened under E1.4; 2309.05973 seen) |
| E1.3 | "optimal ablation" "mean ablation" "resample ablation" "zero ablation" interpretability | WebSearch standard | 1 (2409.09951) |
| E1.4 | (prior LIT's unopened list) Towards Best Practices of Activation Patching 2309.16042; Transformer Circuit Faithfulness Metrics 2407.08734 | direct fetch | 2 |
| E1.5 | massive activations outlier neurons confound ablation experiments random baseline interpretability | WebSearch extended | 0 new (results: 2408.17322, 2402.17762 in prior LIT; 2506.08010, 2405.19279 seen, not opened) |
| E1.6 | "mean ablation" "attention sink" OR "massive activation" OR "super weight" circuit faithfulness confound | WebSearch standard | 0 new (2407.08734 already open; 2511.13653 seen) |
| E1.7 | neuron ablation non-zero mean activation "default" value outlier neurons distort zero ablation mean ablation LLM 2025 | WebSearch extended | 2 (2608.13567, 2512.00918) |
| E1.8 | attribution patching linear approximation accuracy versus activation patching correlation MLP neurons large perturbation mean ablation | WebSearch standard | 4 (2403.00745, 2403.19647, 2508.21258, 2606.09899) |
| E1.9 | "direct effect" vs "total effect" neuron ablation first-order prediction self-repair downstream compensation 2024 2025 LLM | WebSearch standard | 1 (2402.15390; 2307.15771 and 2406.16254 already open/prior) |
| E1.10 | ablation control "random neurons" matched activation magnitude baseline inflated "high-norm" OR "high activation" neurons LLM specificity test | WebSearch extended | 0 new (2605.24846 in prior LIT; 2602.06941, 2607.20596, 2604.27401 seen) |
| E1.11 | "Anatomy of Massive Activations and Attention Sinks" ablation | WebSearch standard | 1 (2603.05498, re-opened for the sandwich-norm claim) |
| E1.12 | pochinkov peak ablation re-read for the resample result (2408.17322) | direct fetch | 1 |
| E1.13 | non-additive joint ablation of many neurons versus sum of individual effects interaction "additivity" activation patching sets of neurons | WebSearch standard | 1 (2607.01940; 2608.03629, ACL 2026 long.154 seen) |

## E2: column-level projection edits for repetition; target selection; matched controls; presence penalty

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| E2.1 | repetition neurons language model generation looping neuron-level intervention | WebSearch standard | 3 (2606.13705, 2410.13497, 2507.07810) |
| E2.2 | reasoning model endless repetition looping thinking mechanistic direction weight edit 2025 2026 | WebSearch extended | 1 (2512.12895; 2601.05693, 2604.11791 seen, not opened; dev.to and id-times secondary reports of the editor's post, not used) |
| E2.3 | "weight orthogonalization" OR "directional ablation" direction removed from MLP output weights subset of neurons behaviour edit columns | WebSearch standard | 1 (2406.11717) |
| E2.4 | MLP value vectors cosine similarity with probe direction select neurons intervention toxicity "value vectors" ablate | WebSearch standard | 2 (2411.06424, 2401.01967) |
| E2.5 | neuron selection activation times weight alignment versus activation difference only versus weight only comparison editing behaviour LLM | WebSearch extended | 1 (2602.07356; 2602.22554, 2604.27929, EMNLP findings value neurons seen) |
| E2.6 | steering or weight edit comparison at matched KL divergence random direction control "KL-matched" OR "matched KL" baseline | WebSearch extended | 2 (2608.20569, 2602.09870) |
| E2.7 | random direction control same norm steering vector effect much smaller "random vector" "same norm" ablation edit specificity perplexity matched | WebSearch standard | 0 new (2308.10248, 2605.27681, 2606.06735 seen, not opened) |
| E2.8 | "presence penalty" Qwen3 recommended "endless repetitions" thinking mode presence_penalty 1.5 language mixing | WebSearch standard | 1 (Qwen3.5-0.8B model card README fetched from huggingface.co; mirror pages not used) |
| E2.9 | "presence penalty" OR "repetition penalty" effect on accuracy reasoning math benchmark degeneration evaluation study | WebSearch standard | 0 (2505.11225, 2602.11748, 2408.10577 seen; none measures inference-time presence penalty on MATH) |
| E2.10 | vLLM SamplingParams presence_penalty definition | WebFetch docs.vllm.ai | 1 |
| E2.11 | editor's logs: github.com/RikiyaT/lm_understand-logs exp8_math/runs/p50c/tool_calls.jsonl (line 62) and work_notes/final_report.md | direct fetch | 2 |
| E2.12 | "repeat curse" sparse autoencoder repetition features LLM deactivate | WebSearch standard | 1 (2504.14218, selection by logit difference on SAE features; not used in LIT) |
| E2.13 | "impact-matched" OR "effect-matched" OR "divergence-matched" random control intervention language model weight edit ablation specificity | WebSearch extended | 0 new (2608.20569 already read; 2602.06941, 2608.12334, 2603.22473, 2605.16222 seen) |
| E2.14 | frequency penalty presence penalty neural text degeneration repetition loops small language models side effects study | WebSearch standard | 0 new (2606.13705 already read; 2607.09791 seen, not opened) |

## E3: partitions of a neuron's contexts by inputs; LLM-labelled vs mechanistic clusters; ARI conventions; censored onset

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| E3.1 | polysemantic neuron top-activating examples clustered by attribution or gradient vectors to separate its features mechanistic | WebSearch extended | 1 (2404.06453; 2304.09707, 2502.06809 seen) |
| E3.2 | PRISM polysemantic neuron multi-concept description clustering activating samples | WebSearch standard | 1 (2506.15538) |
| E3.3 | "input attribution" clustering neuron activations contexts "same neuron" different upstream circuits "multiple mechanisms" language model | WebSearch standard | 1 (2510.14936; 2508.15875, 2604.07615 seen) |
| E3.4 | clusters of a neuron's activating contexts semantic embedding clustering versus mechanistic attribution clustering agreement adjusted Rand index LLM | WebSearch extended | 2 (2606.08236, 2601.03671) |
| E3.5 | "feature splitting" sparse autoencoder dictionary size neuron sub-features "Towards Monosemanticity" | WebSearch standard | 1 (transformer-circuits.pub/2023/monosemantic-features) |
| E3.6 | polysemantic MLP neuron language model decomposed by upstream input features contexts grouped by which upstream components drive the neuron gradient times activation clustering 2025 | WebSearch extended | 2 (2610.24521, already-clean.goodfire.com) |
| E3.7 | Romano Vinh Bailey Verspoor "Adjusting for chance clustering comparison measures" ARI AMI unbalanced small clusters recommendation | WebSearch standard | 1 (1512.01286) |
| E3.8 | adjusted Rand index small sample size many clusters bias variance permutation null distribution Hubert Arabie expected value fixed marginals | WebSearch standard | 1 (2011.08708) |
| E3.9 | Kaplan-Meier survival analysis time to repetition onset text generation censored at max tokens language model | WebSearch standard | 1 (Nagpal 2025, chiragnagpal.github.io/papers/llm_length_kaplan_meier_25.pdf) |
| E3.10 | survival analysis "Kaplan-Meier" LLM generation length truncation censoring degeneration loop "hazard" | WebSearch standard | 0 new (2506.13593 seen) |
| E3.11 | automated neuron explanation LLM-labelled clusters compared with causal circuit clusters disagreement "explanation" faithfulness neurons activations vs attribution | WebSearch extended | 0 new (2510.14936 already read; 2604.07615 ADAG clusters neurons not contexts, seen) |
| E3.12 | adjusted mutual information versus adjusted Rand index which to report small partitions unbalanced clusters few dozen items clustering comparison guidance | WebSearch standard | 0 new (1512.01286 already read; NeurIPS 2023 p-value adjusted Rand seen) |
| E3.13 | "time-to-event" OR "survival curve" repetition onset generation tokens language model decoding censored "Kaplan" | WebSearch standard | 0 new (2608.26676, 2609.29508 seen) |

Totals: 40 queries or direct fetches (E1 13, E2 14, E3 13). Full texts fetched and read for a claim: 37 papers or pages (34 arXiv, the Towards Monosemanticity page, the Goodfire essay, the Nagpal PDF), plus the Qwen3.5-0.8B model card, the vLLM SamplingParams page and two files of the editor's released logs. Entries used are in `LIT.md`; papers opened but not used in `LIT.md`: 2401.01967 (Lee et al. 2024, the cosine selection rule that 2411.06424 revisits), 2403.19647 (Sparse Feature Circuits, App. H: attribution patching "is generally quite good, but sometimes underestimates the true IEs"), 2402.15390 (self-repair is "an imperfect, noisy process", heads only), 2507.07810, 2512.00918, 2601.03671, 2602.07356, 2504.14218, 2607.01940 (each read for its selection rule or control; none bears on a rule of the spec).
