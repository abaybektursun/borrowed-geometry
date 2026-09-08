# Reading chain for the STAGEDIFF research

Purpose: the papers a person must understand to own the study "which part of a post-training stage's
weight change carries its plain-text capability loss" on the Qwen3-4B → Molmo2 → MolmoAct2 lineage,
read with lenses, activation-difference traces, head transplant, trace projection and read-out swaps.

Method: every candidate was triaged with the paper-evaluation procedure (claim in one sentence, main
table and baselines, seed bands, the failure the authors would have had to report). VERIFIED = read at
the source this session (full text or the named sections). REPORTED = abstract or relayed summary only.
Tiers follow the skill: ENDURING / SOLID / MEDIOCRE / BAD. Every tier carries its swing observation.

## 1. Evaluation table (ranked within group)

| paper | depth / basis | type | tier | claim in one sentence | swing observation | reuse |
|---|---|---|---|---|---|---|
| Gurnee et al., "Verbalizable Representations Form a Global Workspace in LMs" (J-lens), transformer-circuits 2026 | deep-read, VERIFIED | mechanism + instrument | SOLID (unpriced) | A corpus-averaged Jacobian to the final layer defines per-token directions whose sparse cones carry ~10 % of variance but most of the causal effect on report and reasoning | Independent fits on ≥3 open models showing J-lens ≥ logit lens on pass@k with causal swaps → ENDURING; our lineage shows J-lens < logit lens at k=10 on every checkpoint, and Nanda's replication failed poetry and arithmetic → if that generalises, the instrument is a refinement, not a discovery | pass@k protocol and the six eval sets; coordinate swap; shuffle null; "band" as a hypothesis to test, not assume |
| nostalgebraist, "Interpreting GPT: the logit lens" (2020) | known, REPORTED | tool | SOLID | Intermediate residuals decode through the final unembedding | None; it is the baseline every lens must beat | the identity-lens baseline |
| Belrose et al., Tuned Lens, 2303.08112 | abstract, REPORTED | comparison + tool | SOLID | Affine per-layer probes trained to match the output beat the logit lens on prediction | The J-lens paper's finding that it "skips to the answer" on unverbalized intermediates; if that holds broadly, it is a prediction tool, not a mechanism tool | the bias-term lesson: a trained lens can ignore the input |
| Hernandez et al., Linearity of Relation Decoding, 2308.09124 | abstract, REPORTED | mechanism | SOLID | Many relations are a single linear map (mean Jacobian) from subject to object representation | The fraction of relations that are not linear; the paper reports many | the mean-Jacobian trick that the J-lens generalises |
| Ghandeharioun et al., Patchscopes, 2401.06102 | abstract, REPORTED | tool | SOLID | Patching a representation into a decoding prompt unifies logit lens, tuned lens and probing | Confabulation by the decoding model on multi-token readouts | the multi-token read-out ADL uses |
| Minder et al., Narrow finetuning leaves readable traces (ADL), 2510.13900 | §3–§5, App. E.2, VERIFIED | phenomenon + mechanism | SOLID | Mean activation differences on the first tokens of unrelated text encode the fine-tuning domain; the bias is overfitting to homogeneous data | Traces on realistic, broad fine-tunes; App. E.2 finds them weaker, and the robot hops here show none in the shared vocabulary | first-k-token δ̄; Patchscope read-out; random-difference null; the mixing-in-pretraining-data fix |
| Lindsey et al., Sparse crosscoders (2024) | page, REPORTED | tool | SOLID | One dictionary across layers or across two models | The circuit-simplification results were left for a future update | model-diffing with shared latents |
| Delta-Crosscoder, 2603.04426 | abstract, REPORTED | tool | SOLID (unpriced) | Ordinary crosscoders miss narrow, asymmetric fine-tuning changes; a delta loss with BatchTopK finds them | Only narrow organisms tested | when to use a crosscoder instead of a mean difference |
| Casademunt et al., Concept Ablation Fine-Tuning, 2507.16795 | abstract, REPORTED | mechanism (intervention) | SOLID | Projecting out concept directions during fine-tuning steers OOD generalisation without changing data | Generalisation beyond the emergent-misalignment organisms | the "steer what is learned" intervention Neel names in his doc |
| Arditi et al., Refusal is mediated by a single direction, 2406.11717 | abstract, REPORTED | mechanism | SOLID | One residual direction, found by difference of means, controls refusal in 13 chat models with ablation, addition and weight orthogonalisation | Capability side-effects under a stronger battery | the ablation / addition / orthogonalisation triad and the capability-preserved control |
| Sun et al., Massive activations, 2402.17762 | abstract, REPORTED | phenomenon | SOLID | A few activations are up to 100,000× larger, constant, and act as bias terms and attention sinks | Whether they are a training artefact removable by design | the reason a mean-difference direction can be load-bearing for any model |
| Prakash et al., Fine-tuning enhances existing mechanisms, 2402.14811 | abstract, REPORTED | mechanism | SOLID | The base model's entity-tracking circuit runs, strengthened, in the fine-tuned model | One task family; if other tasks show new circuits, the thesis narrows | CMAP, cross-model activation patching: the instrument for "same circuit, different strength" |
| Jain et al., Fine-tuning learns wrappers, 2311.12786 | abstract, REPORTED | mechanism (toy + TinyStories) | SOLID (toy-scale) | Fine-tuning adds a thin transformation over intact capabilities; a few gradient steps revive them | Real-scale replication | the revival test |
| Unlearning isn't deletion, 2505.16831 | abstract, REPORTED | phenomenon | SOLID | Task metrics show forgetting while representations barely move and minimal retraining restores behaviour | Whether any method reaches irreversible, non-catastrophic forgetting | reversibility test; PCA and CKA shift metrics |
| Spurious forgetting, 2501.13453 | abstract, REPORTED | phenomenon + fix | SOLID | Continual-learning drops are loss of task alignment, not knowledge; freezing bottom layers fixes them | Synthetic data; real-data replication | the alignment-versus-knowledge decomposition |
| SEFE, 2505.02486 | abstract, REPORTED | phenomenon + fix | SOLID | Superficial forgetting (format) and essential forgetting (knowledge) are separable; answer-style diversification and RegLoRA fix them | Seed bands and baselines in the multimodal continual setting | the definitions; the format control that our B2-flat, argmax-drop pattern needs |
| Feng et al., LLM unlearning evaluations are inconclusive, 2506.00688 | abstract, REPORTED | corrective | SOLID | Evaluations inject information and vary by task (multiple-choice vs generative), so they over- and under-state unlearning | The size of the corrected gap | minimal information injection; task-dependence of forgetting metrics |
| Hase et al., Does localization inform editing?, 2301.04213 | abstract, REPORTED | corrective | SOLID | Causal-tracing localisation does not predict where editing works | Its scope is factual editing in MLPs | the reason "which part carries" needs interventions, not probes |
| RL's Razor, 2509.04259 | abstract, REPORTED | law-like claim | SOLID (unpriced) | KL to the base policy predicts forgetting; online RL is KL-minimal | Out-of-sample prediction on new families | KL-to-base as a cheap covariate this study never measured |
| Lin et al., VILA, 2312.07533 | abstract, REPORTED | comparison (design) | SOLID | Unfreezing the LLM, interleaved data, and re-blending text-only data during SFT preserve language ability | Whether the re-blend fully restores text benchmarks at scale | the domain baseline for text loss and its remedy |
| Knowledge Insulating VLA, 2505.23705 | abstract, REPORTED | mechanism + design | SOLID | Stopping action-expert gradients into the VLM preserves knowledge and speeds training | Benchmarks limited to their robots | why MolmoAct2 post-training preserves and fine-tuning does not |
| VLM2VLA, 2509.22195 | abstract, REPORTED | comparison | SOLID (unpriced) | Actions written as language plus LoRA avoid catastrophic forgetting | Comparative VQA numbers against a standard VLA fine-tune | the "no forgetting" recipe as an alternative arm |
| Fang et al., MolmoAct2, 2605.02881 | §2.2, §4, VERIFIED | resource | SOLID | An open VLA lineage with recipe per stage and released checkpoints | General benchmarks withheld; the "head + norm tuned" statement is contradicted by the LIBERO checkpoint's byte-identical shared head rows | the lineage itself; the stage recipes |
| Molmo2 report, 2601.10611 | abstract, REPORTED | resource | SOLID | VLM family on Qwen3 backbones with SigLIP2 | Text-only retention numbers vs the base LLM are not in the abstract | backbone and stage facts |
| Hackett et al., depth decodability floor and cliff, 2608.08904 | abstract, REPORTED | phenomenon | SOLID (unpriced) | Action post-training lowers depth decodability at every layer and collapses it late; MLP ablations recover the cliff | One primitive, one pair | the sibling study's layerwise probe and MLP-vs-attention recovery |
| Khayatan et al., DiMaS, 2607.14280 | abstract, REPORTED | phenomenon + method | unpriced | In VLAs behavioural features are linearly decodable but not linearly steerable; distribution matching steers | Two VLAs only | the decodable-vs-steerable test that explains why the swap arm behaved as an ablation |
| Nanda et al., A Pragmatic Vision for Interpretability (2025) | sections, VERIFIED | position | SOLID (as direction) | Solve problems on the critical path with proxy tasks, baselines and method minimalism | A falsifiable prediction beyond vocabulary | the grading rubric behind the application |
| Nanda, review of the J-lens paper (LessWrong) | VERIFIED | review | — | Replication on Qwen 3.6 27B: CKA bands and multilingual/typo held; poetry and arithmetic failed | — | what a replication of the instrument looks like |
| Elhage et al., A Mathematical Framework for Transformer Circuits (2021) | known | framework | ENDURING | The residual stream is a shared memory every layer reads and writes | — | the vocabulary of every lens paper |
| Elhage et al., Toy Models of Superposition (2022); Bricken et al., Towards Monosemanticity (2023) | known | phenomenon / tool | SOLID | Features in superposition; SAEs recover them | — | background only for this chain |
| 2601.18699, "mechanistic analysis of catastrophic forgetting" | abstract, REPORTED | — | DO NOT CITE | The relayed abstract names closed models and an author string that do not parse as real; unverifiable | — | none until read at source |
| Goodfire BSF (2606.25234), VPD (Goodfire 2026) | VERIFIED | tool | SOLID | (outside this chain) | — | only if the work pivots to geometry or weights |

## 2. The chain

Read in this order. Hours are for a careful first pass with notes.

**Stage 0. Vocabulary (2 h).** Elhage 2021, the residual-stream and virtual-weights sections only. Then the logit-lens post end to end. Drill: what "a direction in the residual stream" means and why the unembedding is a readout. Skim: the QK/OV algebra.

**Stage 1. The readout instruments (6 h).**
1. Tuned lens: read §2–§4 and the figure on lens bias; skim malicious-prompt detection. Drill the difference between predicting the output and reading the state.
2. Hernandez LRE: read the method section and one relation example; skim the relation zoo. Drill the mean-Jacobian construction; it is the J-lens's ancestor.
3. J-lens paper: drill Methods, "Technical details of use cases", §"Quantitative methodological comparisons", "Methodological details and ablations" with the pseudocode, and "Capacity". Skim the alignment case studies; skip the consciousness sections on a first pass. Reproduce one number: fit a lens on Qwen3-4B with the released code and compare to the Neuronpedia lens, then run the six eval sets against the logit lens at k = 1, 10, 25.
4. Nanda's review: read whole. Note which arms replicated.
5. Patchscopes: abstract, method figure, one table. Know it as the multi-token read-out ADL uses.

**Stage 2. What fine-tuning does to a model (6 h).**
6. Prakash 2024: drill CMAP and the circuit-overlap result; skim the entity-tracking task details.
7. Jain 2024: skim the toy setup; drill the revival-by-few-steps test and the pruning reversal.
8. Spurious forgetting: drill the alignment-versus-knowledge decomposition and the freezing result; skim the benchmark tables.
9. Unlearning isn't deletion: drill the reversibility test and the four regimes; skim the method zoo.
10. SEFE: drill the definitions of superficial and essential forgetting and the answer-style diversification control; skim RegLoRA.
11. Feng et al. unlearning evaluations: read the two principles and the task-dependence result; skim the rest.
12. Hase 2023: read the abstract, the main correlation figure, and the discussion. Drill the thesis.
13. RL's Razor: abstract and the KL-predicts-forgetting figure. Skim.

**Stage 3. Diffing and steering instruments (5 h).**
14. ADL: drill §3 (construction, positions, Patchscope read-out, token relevance grader), §5 (the causal test on fine-tuning data and the random-difference baseline), App. E.2. Skim the agent.
15. Refusal direction: drill the difference-of-means construction and the ablation, addition, orthogonalisation triad with its capability controls. Skim the jailbreak framing.
16. Massive activations: drill the bias-term reading and where they sit. This is the paper that explains why projecting a mean difference out of every layer destroys a model.
17. Crosscoders, then Delta-Crosscoder: skim both; note when a mean difference is not enough.
18. CAFT: drill the ablation-during-training mechanism and the OOD evals.

**Stage 4. The domain (4 h).**
19. VILA §3.3: the text-only degradation and the re-blend remedy. Skim the rest.
20. Knowledge Insulating VLA: drill the gradient-stopping mechanism.
21. VLM2VLA: skim; know the recipe and what it measures.
22. Molmo2 report: skim for backbone, stages, and any text-only numbers.
23. MolmoAct2: drill §2.2 (specialize-then-rehearse), §4.1–§4.3 (pretrain, post-train with insulation, embodiment fine-tunes with the head-and-norm statement), App. B. Skim real-robot results and latency.
24. Depth floor and cliff (2608.08904): drill the probe and the MLP-versus-attention recovery. It is the sibling study on the same checkpoint pair.
25. DiMaS: abstract and the decodable-versus-steerable experiment. Skim the method.

**Stage 5. How the work is judged (2 h).**
26. A Pragmatic Vision for Interpretability: drill "Task focused", "What's your contribution", "Method minimalism". Then re-read Neel's advice doc sections on evaluation and common mistakes with the study's artifacts open.

Fast path if only 12 hours exist: 3, 4, 14, 15, 16, 6, 10, 12, 20, 23, 24, 26.

## 3. How to read each paper so it sticks

- Before the results: write the central claim in one sentence and the observation that would refute it. After the results: check whether that observation was given a chance.
- For every mechanistic sentence, find the intervention. If there is none, the sentence is descriptive.
- Reproduce one number when code exists. For this chain that is cheapest with the J-lens repo on Qwen3-4B, the ADL construction on any base-versus-fine-tune pair, and the refusal direction on a small chat model.
- Keep one instrument card per paper: input, quantity, control, known failure mode, one number reproduced, what it cannot see.
- Use the STAGEDIFF artifacts as the worked example: `verdict.json`, the per-item files and the samples show each instrument's output on real models, including the ways they failed.

## 4. What the chain is missing and how to fill it

- **Small-model behaviour of lenses.** The J-lens paper is Claude-scale; our fit on a 4B lineage reads fewer intermediates than the logit lens. Supplement with Nanda's review and with your own pass@k table on Qwen3-4B.
- **Format versus knowledge.** No lens paper separates a flattened output prior from lost computation. Supplement with SEFE's definitions, Feng's task-dependence, and a relative-scoring readout beside every argmax readout.
- **Why mean differences are dangerous to project out.** ADL does not discuss overlap with the mean activation. Supplement with massive activations and attention-sink work, and always bank the cosine between δ̄ and the mean residual.
- **Interventions versus probes in VLAs.** DiMaS and Hase together say that decodable does not mean steerable or editable. Supplement any "which part carries" claim with an intervention and a matched control, and report absolute counts, never only fractions of a thin margin.
- **The lineage's own facts.** MolmoAct2's general benchmarks are withheld and its head-tuning statement does not match the LIBERO checkpoint. Supplement by reading the checkpoints themselves: shared-prefix head rows, `ln_f`, and the added-token rows.
- **Power.** None of these papers teaches how many items a hop comparison needs. Compute the floor from the parent before choosing thresholds.

## 5. What to skim and what to drill

Skim: consciousness sections of the J-lens paper; tuned-lens malicious-prompt detection; LRE's relation catalogue; Patchscopes' downstream applications; crosscoder cross-layer theory; VILA's vision benchmarks; MolmoAct2's real-robot tables and latency; Molmo2's video benchmarks; Goodfire's geometry and weight papers unless the work pivots there.

Drill and take deep notes: the definition and pseudocode of J_ℓ and the pass@k protocol; the ADL construction with its random-difference null and the overfitting test; the refusal-direction triad; CMAP; superficial versus essential forgetting; the knowledge-insulation gradient stop; MolmoAct2's per-stage recipes; massive activations as bias terms; Hase's thesis; the pragmatic-vision rules on proxy tasks and baselines.
