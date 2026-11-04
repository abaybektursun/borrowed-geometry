# MECHANICS literature search: queries

Run 2026-11-04 by the searcher (Opus 5.5) for `SPEC_mechanics.md` §10. Every query below was run on 2026-11-04. Engine: the WebSearch tool (mode stated), a direct fetch of a known URL, or the WebFetch tool where a site refused a plain fetch. "Opened" counts papers whose full text was fetched (arXiv HTML through pandoc, or the PDF through pdftotext), grepped and read for the claim; ids in parentheses. "Seen" means listed in results but not opened, so not cited.

Earlier reads in this repository were not repeated for the claims they already cover: `studies/reuse/results/review4/LIT_high_background.md` (Gurnee et al. 2024 §1, §4.2, §5, §6; Stolfo et al. 2024 §1 to §4; Olsson et al. 2022; Xu 2026 on OLMo-1B induction timing), `studies/instruments/LIT.md` (Hiraoka and Inui 2025 §2 to §5 for the ranking rule), `studies/neuronoff/LIT.md` (Voita et al. 2023 §2, §4.4; Gurnee et al. 2023 §5.2, §6.1; Bills et al. 2023 ablation scoring; Huang et al. 2023). Those papers were re-opened here for claims the earlier reads did not cover: Gurnee 2024 §4.3 and §5.1 to §5.3, Stolfo 2024 §6 and App. H to I, Olsson 2022's definition and anti-copying heads, Hiraoka 2025 §2.2, §3.2 and §5, Voita 2023 §5, Gurnee 2023 §1 and §5.1, Bills 2023 "Interesting neurons" and "Neurons may not be explainable".

## A. Induction heads and MLP neurons that take part in induction or copying

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| A.1 | MLP neurons induction circuit repeated random tokens transformer language model | WebSearch standard | 2 (2406.16254, 2602.23179); 2511.05743 seen; the LessWrong post "Duplicate token neurons in the first layer of GPT-2" tried under A.12 |
| A.2 | "induction" neurons MLP "repeated sequence" second occurrence activation language model neurons | WebSearch standard | 3 (2305.19911, 2410.13497, 2507.07810) |
| A.3 | MLP neurons downstream of induction heads read induction signal "induction" neurons Pythia GPT-2 mechanistic | WebSearch standard | 2 (2607.24797, 2510.03315); 2502.14010, 2604.04756 seen |
| A.4 | induction heads layer location Llama-2-7B prefix matching score which layers 32-layer model induction heads distribution | WebSearch standard | 2 (2407.07011, 2504.03022); 2511.16893 (in prior LIT), 2607.23054 seen |
| A.5 | "in-context" repeated sequence neurons "second occurrence" OR "second repetition" MLP neuron activation increases random token sequence large language model 2025 | WebSearch extended | 1 (2503.08908) |
| A.6 | "induction neurons" language model MLP | WebSearch extended | 0 new (2601.22594, 2505.12822 seen) |
| A.7 | screen all MLP neurons repeated random token sequence first half second half activation difference position control 7B model | WebSearch extended | 0 new (every result already open) |
| A.8 | OLMo induction heads layers prefix matching OLMo-7B OLMo-2 attention heads induction score | WebSearch standard | 0 new (2504.03022 already open; it covers OLMo-2-7b) |
| A.9 | Olsson et al. 2022, In-context learning and induction heads (2209.11895) | direct fetch, PDF | 1 |
| A.10 | McDougall et al. 2023, Copy suppression (2310.04625), from `studies/neuronshow/FIELD_TRACKER.md` | direct fetch | 1 |
| A.11 | Neo, Cohen, Barez 2024 (2402.15055), surfaced by I.5 and A.3 | direct fetch | 1 |
| A.12 | greaterwrong.com and lesswrong.com, post FFLC6kaqsPtxGdpwc | direct fetch; WebFetch | 0 (greaterwrong: "the post has been deleted or moved back to the author's drafts"; lesswrong: HTTP 401). Not cited |

## B. Universal neurons and neuron families (previous-token, position, attention-deactivation, entropy, prediction, suppression)

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| B.1 | "universal neurons in GPT2 language models" previous token neurons position neurons attention deactivation | WebSearch standard | 1 (2401.12181); 2508.00903 in prior LIT |
| B.2 | neuron taxonomy language model unigram alphabet previous-token neurons automated variance reduction test spaCy labels families | WebSearch standard | 0 new (2406.09265 seen; 2505.17936 opened under F.3) |
| B.3 | attention deactivation neurons control BOS attention of later heads MLP neuron gates attention head language model | WebSearch standard | 0 new (2606.02378 in prior LIT; 2603.09616 seen) |
| B.4 | entropy neurons suppress context copying large language models ablation 2025 | WebSearch standard | 1 (2509.10663) |
| B.5 | "Dense SAE Latents Are Features, Not Bugs" position tracking context binding entropy letter latents | WebSearch standard | 1 (2506.15679v2; the prior LIT read its abstract only) |
| B.6 | language model neurons always active dense activation non-semantic function position tracking token frequency neurons interpretability | WebSearch standard | 0 new |

## C. Positional, n-gram and dead neurons

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| C.1 | Voita Ferrando Nalmpantis "Neurons in Large Language Models: Dead, N-gram, Positional" | WebSearch standard | 1 (2309.04827, PDF) |
| C.2 | positional neurons language model activate as function of absolute position independent of token LLaMA OPT neuron analysis | WebSearch standard | 0 new (bradlove.org blog seen) |
| C.3 | "position neurons" OR "positional neurons" LLM rotary embedding MLP neurons encode token position 2024 2025 | WebSearch standard | 0 (tutorial pages only) |

## D. Finding neurons in a haystack

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| D.1 | Gurnee et al. 2023 (2305.01610) | direct fetch, PDF | 1 |
| D.2 | "finding neurons in a haystack" sparse probing context neurons superposition early layers Pythia | WebSearch standard | 0 new |
| D.3 | sparse probing k-sparse linear probes individual neurons features Pythia 6.9B compound word neurons polysemantic n-grams superposition | WebSearch standard | 0 new (course slides seen) |

## E. Repetition neurons

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| E.1 | (A.2, which returned Hiraoka and Inui 2025 and Doan et al. 2025) | WebSearch standard | see A.2 |
| E.2 | repetition neurons machine translation in-context learning Wang 2024 LLaMA neurons attribution repetition | WebSearch standard | 0 new (2504.01100 seen; Wang et al. 2024 itself not returned) |
| E.3 | neurons responsible for repetitive generation degeneration LLM neuron-level analysis repeated n-gram activation increases during repetition | WebSearch standard | 0 new |

## F. Copy suppression

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| F.1 | (A.10, the paper) | direct fetch | see A.10 |
| F.2 | anti-induction heads negative copying score repeated random tokens suppress previously seen token large models | WebSearch standard | 0 new (2509.22947, 2407.10827 seen) |
| F.3 | suppression neurons MLP suppress tokens that appeared earlier in context copy suppression neuron level language model | WebSearch standard | 2 (2406.19384, 2505.17936) |

## G. Neurons that respond to random or shuffled token input

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| G.1 | neurons activate on random token sequences language model "random tokens" neuron activation gibberish input interpretability | WebSearch standard | 0 new (2410.16443, 2310.01870, 2304.12918, 2501.17727 seen) |
| G.2 | shuffled tokens input neuron activations language model MLP neurons insensitive to word order positional neurons shuffled text | WebSearch standard | 1 (2604.05090) |
| G.3 | "duplicate token neurons" OR "duplicate token" neurons first layer GPT-2 repeated token detector MLP | WebSearch standard | 0 (see A.12) |
| G.4 | neuron activations on random token inputs versus natural text LLM MLP neurons fire on nonsense synthetic random sequences baseline | WebSearch extended | 0 new (2309.10312 in prior LIT; 2604.06005, 2606.03990 seen) |

## H. Polysemanticity explained by non-semantic features

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| H.1 | polysemantic neurons explained by non-semantic features token position syntax rather than meaning language model neurons | WebSearch standard | 0 new (2405.00208 seen) |
| H.2 | "polysemantic" neurons "non-semantic" OR "structural" OR "positional" feature explains top activations seemingly unrelated contexts LLM interpretability 2025 | WebSearch extended | 0 new (2605.01555 opened under I.2; 2505.11611, 2502.06809 seen) |
| H.3 | neuron top-activating examples look unrelated but share a structural property such as repetition or position rather than topic language model interpretability illusion | WebSearch standard | 0 new (2104.07143, 2311.08240, 2405.06855 seen) |

## I. Neuron families tied to failures of automated neuron explanation

| # | query string | engine / mode | opened (ids) |
|---|---|---|---|
| I.1 | Bills 2023 "language models can explain neurons" explanation score low neurons types positional repetition hard to explain | WebSearch standard | 1 (Bills et al. 2023, openaipublic.blob.core.windows.net/neuron-explainer/paper/, text read from `index.bundle.js`) |
| I.2 | automated neuron explanation failures which neurons cannot be explained in natural language non-linguistic features position token count | WebSearch extended | 3 (2610.37676, 2410.13928, 2605.01555) |
| I.3 | automated interpretability explanation quality by feature type "induction" OR "positional" OR "repetition" features poorly explained by LLM explainer sparse autoencoder | WebSearch standard | 0 new |
| I.4 | "Scoring Explanations Without Reading Them" structural shortcuts automated interpretability position | WebSearch standard | 0 new (paper fetched directly under I.2) |
| I.5 | neuron descriptions fail for in-context copying neurons explanation of neurons that depend on earlier context repeated names LLM explainer evaluation | WebSearch standard | 1 (2402.15055) |
| I.6 | Transluce scaling automatic neuron description Llama-3.1-8B descriptions quality which neurons poorly described | WebSearch standard; then WebFetch transluce.org/neuron-descriptions | 1 (Choi et al. 2024 page); 2511.08579 seen |
| I.7 | Gur-Arieh et al. 2025, output-centric feature descriptions (2501.08319), prompted by I.2's summary | direct fetch | 1 |

Totals: 44 rows (A 12, B 6, C 3, D 3, E 3, F 3, G 4, H 3, I 7; E.1 and F.1 point to rows above), of which 36 are WebSearch queries (30 standard, 6 extended: A.5, A.6, A.7, G.4, H.2, I.2). Full texts fetched and read for a claim: 27 (25 arXiv papers, the Bills et al. paper, the Transluce page); the LessWrong post could not be opened and is not cited. Entries used are in `LIT.md`. Opened but not used in `LIT.md`: 2510.03315 (first-layer context neurons from attention decomposition, GPT-2), 2607.24797 (induction ablation for a reading-system comparison, Pythia), 2610.37676 (structural shortcuts in SAE autointerp evaluation data), 2605.01555 (agentic autointerp), 2604.05090 (language-identity units under word shuffling), 2501.08319 (output-centric descriptions), 2505.17936 (enrichment and depletion neurons by input-output cosine): each read for its claim, none bears on a rule or prediction of the spec.
