# DARWIN — coverage enumeration (§3, frozen at `darwin-freeze`)

Rendered from `infra/pg/darwin_program.py`; do not hand-edit. Every arm carries
`claimed_by: darwin-executor` (§0.2.4 — one arm, one owner).

**50 arms** — W0 16 · W1 24 · W2 6 · WP 1 · S2 3. Registers: ATLAS 30 (no confirmatory weight) · GRAD 17 · STAGE2 3. 20 arms name an incumbent; 20 carry a dose knob.

## W0 (16 arms)

| arm | register | title | incumbent | dose knob | cap | status | REFUTER |
|---|---|---|---|---|---|---|---|
| W0-0 | ATLAS | Derive + publish the topsigma32 structured control | — | — | cpu | planned | re-derived bottomsigma32 does not match HUMBOLDT's banked bottomsigma32 subspace |
| W0-10 | ATLAS | Recipe forensics (SFT vs DPO vs RLHF signatures) | — | — | cpu | planned | held-out accuracy <= chance + CI |
| W0-11 | ATLAS | Loss-spike retrodiction (OLMo logs) | — | — | cpu | planned | core-band statistics show no relation to recorded spike steps |
| W0-12 | ATLAS | Sonification of per-layer core energy | — | — | cpu | planned | no statistics are claimed by this arm (joy arm) |
| W0-13 | ATLAS | Core-relative frame for Gemma Scope features | — | — | cpu | planned | core frame no more stable than raw |
| W0-1a | ATLAS | Bank-side top-leverage coordinate lists | — | — | cpu | planned | twin overlap bands indistinguishable |
| W0-1b | ATLAS | Massive-activation coordinate lists (median |h_i|) | — | — | 1 L40S-h | planned | twin overlap bands indistinguishable |
| W0-1c | ATLAS | Identity join: core coords vs outlier dimensions | — | — | cpu | planned | twin overlap bands indistinguishable |
| W0-2 | ATLAS | Cross-layer core agreement | — | — | cpu | planned | twin overlap bands indistinguishable |
| W0-3 | ATLAS | Family census (non-Gemma bases with >=12 key-aligned full FTs) | — | — | cpu | planned | no consensus-avoided, coordinate-spiky subspace exists outside the Gemma family |
| W0-4 | ATLAS | Scale census (gemma-7b zoo) | — | — | cpu | planned | the gemma-7b zoo shows no consensus-avoided spiky subspace |
| W0-5 | ATLAS | VLA ecosystem projections | — | — | cpu | planned | no non-pi0 VLA shows the image-into-core sign flip |
| W0-6 | ATLAS | gemma-2b family tree + odometer | — | — | cpu | planned | profile correlation carries no family structure (dendrogram indistinguishable from noise) |
| W0-7 | ATLAS | OOD ROC from the existing atlas | — | — | cpu | planned | AUC <= 0.6 everywhere |
| W0-8 | ATLAS | Delta-compression bound (energy vs basis rank) | — | basis rank 4..256 | cpu | planned | the universal basis captures no more delta energy than a matched-rank random basis |
| W0-9 | ATLAS | Ontogeny movie (Pythia/OLMo checkpoint suites) | — | — | cpu | planned | the bottom subspace never stabilises, or stabilises immediately at step 0 |

## W1 (24 arms)

| arm | register | title | incumbent | dose knob | cap | status | REFUTER |
|---|---|---|---|---|---|---|---|
| W1-A | GRAD | Context burning into a core-confined bias | 576-param unconstrained bias | training strength lambda | 6 L40S-h | planned | in-core burn <= its own twin burns |
| W1-B | ATLAS | ICL amplifier (core-projected context gain) | — | gain g in {1,1.5,2,4} | 6 L40S-h | planned | gain on the core channel moves 4-shot no closer to 16-shot than twin gains do |
| W1-C | ATLAS | Intercom capacity (core-pattern messages at L0) | — | amplitude a | 6 L40S-h | planned | readout bits/token at matched ppl-delta no better than twin channels |
| W1-D | GRAD | Delta compression eval at highway rank r | equal-rank SVD of the model's own delta | rank r in {8,32,128} | 6 L40S-h | planned | universal basis strictly dominated at all ranks |
| W1-E | ATLAS | Adapter stacking (burned vector on ft-vqav2) | — | — | 6 L40S-h | planned | interference beyond CI despite subspace disjointness |
| W1-F | GRAD | KV-cache quantization, core components high-precision | uniform KV-cache quantization | bits per component | 6 L40S-h | planned | core-high-precision KV quantization no better than uniform at equal memory |
| W1-G | GRAD | Repair-pi0 readers (rank-32 per-layer core readers) | linear-probe-only floor; full-fine-tune ceiling | reader capacity | 6 L40S-h | planned | core readers <= twin readers (content not preferentially in core) |
| W1-H | ATLAS | Attention puppetry (eps-perturbation along core vs twins) | — | epsilon | 6 L40S-h | planned | attention-map JS response to core perturbation within the twin band |
| W1-I | ATLAS | Core-resonant text search | — | — | 6 L40S-h | planned | no statistics are claimed by this arm (joy arm) |
| W1-J | ATLAS | Heartbeat redo (detrended autocorrelation/spectra) | — | — | 2 L40S-h | planned | detrended spectra show no peak above the shuffled-series null |
| W1-K | GRAD | Watermark (rank-1 in-core stamp surviving a full FT) | twins-stamped controls | stamp amplitude | 6 L40S-h | planned | recovery <= twin recovery after FT, or battery harm above CI at all amplitudes |
| W1-L | GRAD | Durable edits placed in core vs random vs highway | random-coordinate and highway placement | — | 6 L40S-h | planned | edit survival in core no better than in random or highway coordinates |
| W1-M | GRAD | Reset-button FT (highway-restricted, then subtracted) | LoRA-delete | — | 6 L40S-h | planned | coefficient subtraction does not return the model to base within CI |
| W1-N | GRAD | Conservedness quantization (INT4 + fp16 core) | uniform INT4; fp16-outlier-list | — | 6 L40S-h | planned | fp16-core INT4 no better than the fp16-outlier-list trick at equal memory |
| W1-O | GRAD | Prune-by-conservedness vs magnitude pruning | magnitude pruning | sparsity | 6 L40S-h | planned | doubly-cold ranking no better than magnitude pruning at equal sparsity |
| W1-P | GRAD | Highway-aware merging with explicit collision resolution | TIES-merging; naive averaging | merge arity 2/3/4 | 6 L40S-h | planned | no gain over TIES at any arity |
| W1-Q | GRAD | Gauge experiments (rotate-so-core-is-axes vs Hadamard-smeared) | unrotated same-recipe control | — | 12 L40S-h | planned | smeared arm moves the core no more than unrotated |
| W1-R | ATLAS | Reader/writer absorption (global or per-layer per W0-2) | — | absorption rank | 6 L40S-h | planned | absorbed reader/writer recovers no more than its matched twin |
| W1-S | GRAD | SGD tail + let-it-breathe optimizer variants | stock Adam | breathing dose | 6 L40S-h | planned | neither variant changes core motion or battery beyond CI vs stock Adam |
| W1-T | GRAD | Frozen-GaLore: highway-projected training + few-data ladder | LoRA-r32; GaLore; full Adam | data {50,200,1000,full} | 6 L40S-h | planned | dominated by LoRA at every point of the data ladder |
| W1-U | GRAD | Geometric replay (core-activation anchor vs EWC-lite vs replay) | EWC-lite on core coords; available-data replay | anchor lambda | 6 L40S-h | planned | anchor's retention <= EWC-lite control at matched task score |
| W1-V | ATLAS | Data conflict scores (per-example gradient-core projection) | — | — | 6 L40S-h | planned | removing top-decile core-attackers does not change retention beyond CI |
| W1-W | GRAD | Distillation-32 (core-activation matching) | hidden-state matching; logit matching | — | 8 L40S-h | planned | core-activation matching no better than hidden-state or logit matching at equal budget |
| W1-X | ATLAS | Telemetry harness (streaming core projector callback) | — | — | 2 L40S-h | planned | overhead exceeds the budget that would make streaming telemetry usable |

## W2 (6 arms)

| arm | register | title | incumbent | dose knob | cap | status | REFUTER |
|---|---|---|---|---|---|---|---|
| W2-A | ATLAS | Failure envelope (long SGD, Muon, LR ladder, QAT) | — | LR x {1,4,16} | 24 L40S-h | planned | no regime breaks the invariant (core motion flat across all regimes) |
| W2-B | ATLAS | Optimizer-regime probe (flow-matching head; small PPO) | — | — | 24 L40S-h | planned | core motion and highway concentration identical across regimes |
| W2-C | ATLAS | Small pretrains: registers-in-width / evict-the-core / scrambled | — | — | 40 L40S-h | planned | a core forms identically in every condition including the scrambled-position control |
| W2-D | ATLAS | Skeleton curriculum + transplant + data attribution | — | curriculum switch point | 20 L40S-h | planned | core-coordinate transplant reaches target loss no faster than fresh init |
| W2-E | ATLAS | Two tenants + distillation inheritance | — | — | 6 L40S-h | planned | a distilled student's own consensus core is unrelated to the teacher's coordinates |
| W2-F | GRAD | Interaction matrix (anchor x restriction x breathing) | additive baseline | one dose each | 6 L40S-h | planned | no interaction term is distinguishable from zero |

## WP (1 arms)

| arm | register | title | incumbent | dose knob | cap | status | REFUTER |
|---|---|---|---|---|---|---|---|
| WP-1 | GRAD | LIBERO bridge pilot (emits the stage-2 margin CIs) | available-data replay; naive FT | anchor dose | 24 L40S-h | planned | stack retains no more than naive at matched task success |

## S2 (3 arms)

| arm | register | title | incumbent | dose knob | cap | status | REFUTER |
|---|---|---|---|---|---|---|---|
| S2-A | STAGE2 | Forgetting-free robot (flagship) | available-data replay; naive FT | anchor dose | 280 L40S-h (re-anchored at G0) | planned | no dose satisfies both the task and retention predicates |
| S2-B | STAGE2 | Continual robot (LIBERO sequential, >=5 tasks) | EWC; replay; naive-sequential | — | 100 L40S-h (re-anchored at G0) | planned | retention at or below EWC at matched memory |
| S2-C | STAGE2 | Sidecars: repair-at-large, serving stack, provenance atlas | 8 separate LoRAs (serving demo) | — | 40 L40S-h | planned | the reader recipe fails to recover any faculty on wild models |

## Expected directions (§11)

One per arm, copied from the spec, logged BEFORE the arm runs. The surprise log is
computed against these; no expectation may be edited after its arm runs
(supersession = new row + reason).

| arm | expected direction |
|---|---|
| W0-0 | the co-derived bottomsigma32 reproduces the banked one to float tolerance, so topsigma32 is its honest structured counterpart |
| W0-10 | a frozen simple classifier on bank/spectral signatures separates recipe classes above chance on held-out checkpoints |
| W0-11 | core-band statistics move at or before recorded loss-spike steps |
| W0-12 | audio artifacts are banked for every B1 document |
| W0-13 | SAE feature coordinates expressed in the core frame are more stable across the 24 FTs than in raw coordinates or twin frames |
| W0-1a | core32 leverage is spikier than the haar twins, so its >5x-median coordinate set is smaller and more concentrated than a twin's |
| W0-1b | a small set of coordinates per layer exceeds 5x the global median |h_i|, reproducing the known massive-activation phenomenon |
| W0-1c | core32's overlap with the massive-activation coordinate set exceeds every twin's overlap band |
| W0-2 | layers' core32 subspaces agree with each other above the independent-Haar reference k/n, and more than the twins do |
| W0-3 | at least one non-Gemma base shows a consensus-avoided bottom subspace with leverage spikiness above its matched-rotation null |
| W0-4 | the same bottom-subspace structure appears at 7b scale |
| W0-5 | at least one other key-aligned VLA reproduces the F8 image-vs-text core energy signature |
| W0-6 | derivative profiles cluster by lineage, and profile drift grows with training-time gap |
| W0-7 | band-deviation of the core32 e_U series separates repetition and code from wikitext above AUC 0.6 in at least some layers |
| W0-8 | the highway basis captures delta energy well above the k/n Haar reference at every rank |
| W0-9 | the consensus bottom subspace crystallises at an identifiable training step and is stable thereafter |
| W1-A | a core-confined bias trained to match 16-shot activations beats complement/haar-confined biases of equal size |
| W1-B | scaling the core-projected context shift moves 4-shot toward 16-shot |
| W1-C | the core channel carries more bits/token at equal perplexity cost than twin channels |
| W1-D | the universal highway basis matches or beats equal-rank SVD-of-own-delta at some rank |
| W1-E | both capabilities retain their solo scores within CI when stacked |
| W1-F | keeping core components in high precision beats uniform KV quantization at equal memory |
| W1-G | core-bank readers recover more caption/VQA capability than equal-capacity twin readers |
| W1-H | core-direction perturbations move attention maps more than twin perturbations at matched next-token KL |
| W1-I | greedy/beam search finds token sequences with core energy above the twin-search controls |
| W1-J | the detrended e_U series carries autocorrelation structure above its shuffled null |
| W1-K | an in-core rank-1 stamp is recoverable after a full fine-tune at an amplitude that does not harm the battery |
| W1-L | edits placed in core coordinates survive a subsequent fine-tune better than elsewhere |
| W1-M | subtracting the highway coefficients returns weights and battery to base and removes the task skill |
| W1-N | keeping the conserved coordinates in fp16 beats uniform INT4 and matches or beats the standard outlier-list trick |
| W1-O | pruning by conservedness beats magnitude pruning at matched sparsity |
| W1-P | highway-aware merging beats naive averaging and TIES at some arity |
| W1-Q | rotating so the core is axis-aligned changes realized core motion under Adam relative to the smeared and unrotated arms |
| W1-R | a reader/writer confined to the core absorbs more of the adaptation than a twin-confined one |
| W1-S | an SGD tail or subspace-second-moment Adam moves the core measurably more than stock Adam at matched task score |
| W1-T | highway-projected training matches or beats LoRA-r32 and GaLore at matched optimizer memory in the low-data regime |
| W1-U | a core-activation anchor retains more LM ability than EWC-lite and replay at matched task score |
| W1-V | retraining without the top-decile core-attacking examples improves retention |
| W1-W | a student distilled on core-activation matching beats hidden-state matching at equal budget |
| W1-X | the streaming projector adds small measured overhead and produces a usable demo log |
| W2-A | at least one optimizer/LR regime measurably breaks the core invariant |
| W2-B | imitation and RL regimes differ measurably in core motion and highway concentration |
| W2-C | reserving protected dimensions or freezing core directions changes whether and where a core forms |
| W2-D | transplanting core coordinates reduces time-to-loss relative to fresh init |
| W2-E | an output-only distilled student inherits the teacher's core coordinates |
| W2-F | at least one pairwise interaction term is non-zero beyond its CI |
| WP-1 | the retention stack retains more trunk battery than naive FT at matched LIBERO success |
| S2-A | the graduated retention stack lands within delta_task of naive AND above naive by m_retain |
| S2-B | the highway-partition + reset-button + burned-vector stack retains above EWC at matched memory |
| S2-C | the W1-G reader recipe recovers a documented lost faculty on at least one wild HF model |
