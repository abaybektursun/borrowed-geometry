# Query log for LIT_dating.md

All queries run on 2026-11-02 by the literature agent (worktree `interp_research-lit`, branch `research/lit`). Engine "WebSearch" is the Claude Code WebSearch tool (US results); "standard" or "extended" is its mode. "Returned" lists the arXiv ids or pages the result named, and whether anything was opened from it. Full texts were fetched from `https://arxiv.org/html/<id>` (or `https://arxiv.org/pdf/<id>` when no HTML existed) with curl into the session scratchpad and converted with `pandoc` or `pdftotext`; those fetches are listed after the searches.

## Web searches

| # | query string | engine, mode | returned |
|---|---|---|---|
| 1 | "feature emergence" during pretraining language model checkpoints neurons | WebSearch, standard | 2505.19440 (Birth of Knowledge), 2509.05291 (Crosscoding Through Time), 2508.00903 (Universal Neurons in GPT-2), 2412.17626 (SAE-Track). All four opened. |
| 2 | tracking individual neurons across training checkpoints language model Pythia | WebSearch, standard | 2506.21468 (TopK LMs), 2412.17626, 2605.18789 (Features have life history), 2508.00903. Result text: no study tracking raw neurons across Pythia checkpoints found. 2506.21468 and 2605.18789 opened. |
| 3 | "developmental interpretability" language model stages features checkpoints | WebSearch, standard | 2503.06394 (bilingual SAE), 2508.15841 (review), 2507.03668 (TRACE), ACL 2026.acl-long.60 (the RelIE paper, = 2509.05291), LessWrong posts. 2503.06394, 2508.15841, 2507.03668 opened. |
| 4 | "crosscoders" across training checkpoints feature emergence arXiv | WebSearch, standard | 2509.05291, 2509.17196 (Evolution of Concepts). 2509.17196 opened. |
| 5 | "SAE features" across training checkpoints evolve polysemanticity decoder direction arXiv 2025 | WebSearch, standard | 2412.17626, 2605.18789, 2605.11426 (fine-tuning drift, not opened), ACL 2026.acl-long.99 (SAE seeds, not opened). |
| 6 | OLMo intermediate checkpoints interpretability neurons features emerge during pretraining | WebSearch, standard | 2509.05291, 2509.17196, 2602.00462 (LatentLens, VLM connector, not opened), 2412.17626, 2408.06663 (not opened). No neuron-level OLMo checkpoint paper. |
| 7 | "phase transition" OR "abrupt" neuron selectivity emerges during language model pretraining gradual | WebSearch, standard | 2502.20779 (Triple Phase Transitions), 2505.12822 (Rare Token Neurons), 2502.18802 (not opened), 2606.25010, 2511.12768 (not opened). 2502.20779 and 2505.12822 opened; 2606.25010 opened after query 39. |
| 8 | "training dynamics of contextual n-grams" German neuron Pythia checkpoints | WebSearch, standard | 2311.00863 (Quirke et al.). Opened, read in full. |
| 9 | "Finding Neurons in a Haystack" Pythia checkpoints neuron emergence over training sparse probing | WebSearch, standard | 2305.01610. Result text: no training-checkpoint analysis found in the retrieved text. Not opened. |
| 10 | "emergent abilities" mirage metric choice discontinuous smooth Schaeffer | WebSearch, standard | 2304.15004. Opened. |
| 11 | "Universal Neurons in GPT-2" emergence persistence checkpoints 2508.00903 | WebSearch, standard | 2508.00903 v1 and v2 (checkpoint schedules differ between versions; v2 read). |
| 12 | "The Birth of Knowledge" emergent features time space scale Pythia checkpoints sparse autoencoder | WebSearch, standard | 2505.19440. |
| 13 | polysemanticity over training checkpoints neurons become polysemantic during pretraining language model | WebSearch, standard | 2401.01814 (relearning after pruning, not opened), 2508.00903, LessWrong "Incidental polysemanticity", 2604.00443 (not opened). Result text: no checkpoint-by-checkpoint neuron polysemanticity study found. |
| 14 | "incidental polysemanticity" training dynamics neurons Lecomte | WebSearch, standard | 2312.03096. Opened. |
| 15 | "Hidden Breakthroughs in Language Model Training" POLCA per-example loss | WebSearch, standard | 2506.15872. Opened. |
| 16 | "Emergent Specialization: Rare Token Neurons" training dynamics three phase | WebSearch, standard | 2505.12822. |
| 17 | neuron repurposing during pretraining language model checkpoints neuron changes function new role | WebSearch, standard | 2512.01797 (H-neurons), 2605.24846 (keystone neurons), 2508.00903, 2401.01814. Result text: no paper on neuron repurposing across pretraining checkpoints. None opened. |
| 18 | "Olmo 3" OR "OLMo-3" intermediate checkpoints interpretability analysis 2026 | WebSearch, standard | Model card (huggingface.co/allenai/Olmo-3-1025-7B), release coverage, a blog on generalization dynamics. No interpretability paper in this result; 2605.13329 found by query 39. |
| 19 | feature splitting during training "coarse-to-fine" features differentiate over training language model sparse autoencoder checkpoints | WebSearch, standard | 2409.14507 (feature absorption, across SAE widths), 2605.07922, 2606.06333, an Alignment Forum post on SAE stitching. Nothing across training checkpoints. None opened. |
| 20 | "stagewise" development transformer language model local learning coefficient stages Hoogland | WebSearch, standard | 2402.02364. Opened. |
| 21 | "class-selective neurons" early training emerge unlearned Ranadive Leavitt | WebSearch, standard | 2305.17409. Opened. |
| 22 | "Dynamical versus Bayesian Phase Transitions in a Toy Model of Superposition" | WebSearch, standard | 2310.06301. Not opened (abstract via search only). |
| 23 | neuron activation distribution changes across training checkpoints normalization compare activations different checkpoints LLM interpretability scale | WebSearch, standard | 2506.21468, 2508.00903, 2505.19440, 2509.17196, 2503.06394, 2502.06809 (NeuronLens). Result text: nothing on normalising neuron activations across checkpoints. |
| 24 | "LLM Circuit Analyses Are Consistent Across Training and Scale" Tigges emergence components | WebSearch, standard | 2407.10827. Opened. |
| 25 | "top activating examples" neuron across training checkpoints automated interpretability explanations evolve Pythia | WebSearch, standard | 2501.17727 (autointerp on random vs trained, not opened), 2410.13928 (not opened), 2407.10827. No paper tracking a neuron's explanations across checkpoints. |
| 26 | "neuron-lineage" OR "neuron lineage" Pythia new jobs checkpoints birth skydancerosel | WebSearch, standard | Only Drosophila neurobiology. The repository was reached directly from its URL in the repo's research notes (fetch list below). |
| 27 | "Recursive Generalization and Superposition Are Both Right" neuron evolution Pythia | WebSearch, standard | Commentary on the Goodfire "Already Clean" essay, 2311.00863, 2509.17196, 2407.10827. The blog itself not returned; fetched by URL (below). |
| 28 | massive activations emergence during training dynamics Pythia checkpoints "Hidden Dynamics of Massive Activations" | WebSearch, standard | 2508.03616. Opened. |
| 29 | Wu 2025 emergence of polysemanticity during training neurons tracked checkpoints arXiv | WebSearch, standard | 2412.17626, 2312.03096, 2511.21334 (word polysemy across Pythia checkpoints, not neurons; not opened). No Wu 2025 paper found. |
| 30 | "A mathematical theory of semantic development in deep neural networks" stage-like transitions singular value sigmoidal | WebSearch, standard | 1810.10531. Opened. |
| 31 | "when do" neurons acquire their function pretraining "max-activating" contexts first appear checkpoint dating neuron | WebSearch, standard | 2402.15055, 2508.00903, 2305.01610, 2311.00863, 2509.24198. Result text: no source dates when a neuron's max-activating context first appears. |
| 32 | "Training Trajectories of Language Models Across Scales" per-token perplexity trajectories stagnate double-descent tokens | WebSearch, standard | 2212.09803. Not opened. |
| 33 | activation norm over pretraining weight decay learning rate schedule hidden state magnitude shrinks late training language model checkpoints | WebSearch, standard | 2606.16899, 2506.02285, 2602.05298, 2012.13841. Weight and gradient norms only; no activation-norm study. Not opened. |
| 34 | "Toy Models of Superposition" learning dynamics features learned "energy level" jumps phase change training | WebSearch, standard | 2209.10652, 2310.06301, 2512.00686, LessWrong "Growth and Form in a Toy Model of Superposition". 2209.10652 opened. |
| 35 | OLMo-7B checkpoints attention heads FFN factual recall "general components" then specialized Hakimi 2506.03434 | WebSearch, standard | 2506.03434 (Findings of ACL 2025). Opened. |
| 36 | superposition measured over training checkpoints Pythia neurons monosemanticity increases decreases during pretraining | WebSearch, standard | 2503.23298 (monosemanticity score, not opened), 2509.17196. No per-neuron superposition-over-checkpoints study. |
| 37 | polysemantic neuron "second feature" OR "secondary feature" appears during training checkpoint neuron acquires additional feature language model | WebSearch, standard | 2311.00863, 2401.01814, 2412.17626, 2211.09169 (not opened). Result text: no paper tracks a neuron acquiring a second feature at a checkpoint. |
| 38 | gradual or abrupt per-feature acquisition sparse autoencoder features "emergence" checkpoints sigmoid fit onset time distribution | WebSearch, standard | 2509.17196, 2605.24057 (not opened), 2412.17626, 2505.19440. No onset-fit paper. |
| 39 | arXiv 2026 neuron development pretraining checkpoints "MLP neurons" emergence timing gradual abrupt OLMo Pythia | WebSearch, extended | 2606.25010, 2606.02378, 2509.17196, 2605.13329, 2606.21249 (retrieval heads in OLMo-2, not opened), 2503.23298, 2608.03930 (not opened). 2606.25010, 2606.02378, 2605.13329 opened. No MLP-neuron emergence-timing paper. |
| 40 | "learning dynamics" individual neurons language model pretraining selectivity index over checkpoints neuron tuning develops | WebSearch, standard | 2505.19548, 2506.21468, 2010.02695 (finished models), 2308.15419 (not opened), 2311.00863. 2505.19548 opened. |
| 41 | "Hidden progress in deep learning" SGD parities Barak continuous progress before sudden | WebSearch, standard | 2207.08799. Not opened (abstract via search only). |
| 42 | "Stages of training" language model "pretraining" interpretability neuron activation statistics across checkpoints sparsity dead neurons over training | WebSearch, standard | 2603.23198, 2412.13881, 2508.00903, 2508.03616, 2509.24198, 2410.11451. No dead-neuron-over-checkpoints study for a standard dense LM. None newly opened. |

## Non-arXiv pages read

| # | URL | tool | returned |
|---|---|---|---|
| F1 | https://github.com/skydancerosel/neuron-lineage | WebFetch | README summary: job and birth definitions, 11 checkpoints step 128 to 143,000, random-direction baseline, planted answers; no statement on sudden or gradual births. |
| F2 | https://raw.githubusercontent.com/skydancerosel/neuron-lineage/main/case_study/neuron1038.md | WebFetch, then curl | The summarizer returned only table titles; curl returned the full tables (share of the neuron's top-200 cutoff per job per checkpoint, steps 4000 to 16000), quoted in LIT_dating.md row R1. |
| F3 | https://raw.githubusercontent.com/skydancerosel/neuron-lineage/main/README.md | curl | Full README text, quoted in row R1. |
| F4 | https://heartyhaven.github.io/blog/neuron-evolution/ | WebFetch | Pythia-160M, 240 neurons, 40 checkpoints, top-10 passages, no normalisation stated, no null; branch/replace definitions. |

## arXiv full texts fetched (curl + pandoc, or pdftotext where marked)

2311.00863, 2412.17626, 2509.17196, 2509.05291, 2605.18789, 2508.00903, 2505.19440, 2506.21468, 2505.12822, 2506.15872, 2304.15004, 2301.05217, 2309.07311, 2303.13506, 2601.08383, 2508.03616, 2606.02378, 2607.27281, 2407.10827, 2209.11895 (pdf), 2502.20779, 2503.06394, 2507.03668, 2305.17409, 2312.03096, 2402.02364, 2508.15841 (pdf), 2209.10652 (pdf), 1810.10531, 2506.03434, 2606.25010, 2605.13329, 2505.19548. 33 papers. What was read in each is in the "read" column of LIT_dating.md §2.

## Repo files read before searching (already-done audit)

- `studies/reuse/results/RESULTS.md` Results 30 to 37; `studies/reuse/SPEC5_dating.md` §0 to §7.
- `studies/reuse/results/review4/LIT_high_background.md` (§(c), formation across checkpoints).
- `studies/unite/LITERATURE_2026-10-31.md` (M4).
- `studies/unite/research_notes/Recent independent AI research projects/checkpoint_priority_check.md`, `essay_and_neuron_projects.md`.
- `studies/unite/scripts/make_steps.py` (`GRID_STEPS`, the Olmo-3 checkpoint grid).
