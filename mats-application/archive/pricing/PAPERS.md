# PAPERS — everything found in the 2026-08-30 sweeps, annotated

Eleven search lanes (5 on the REPRICE line, 3 on mechanism/ontology, 3 on pricing), all landed.
One entry per paper, grouped by role in the PRICING project; a few papers serve two sections and
are cross-referenced rather than repeated. Every claim below is as reported by the verifying
search agent (arXiv abstract page, title + first author checked). Flags: [u] = unverified
(search snippet or listing only, abstract not fetched); [body] = detail taken from the paper body,
not the abstract. §16 collects items named in-session but not abstract-checked by a sweep agent
(some are verified elsewhere; each is flagged) — do not cite those until pinned.

**House rule (project): re-verify each number at the paper before it enters application or paper
text. An agent's abstract-check confirms the paper exists and says roughly this; it does not
certify a quoted figure.**

Distinct arXiv IDs: 175 total (§1–§16 = 160; §17 adds the hypothesis-specific scoop of 2026-08-30),
plus non-arXiv items (Ghosh's Alignment-Forum post, Golatkar, Geva, Wendler, Burnell). §17 carries
the per-hypothesis novelty verdicts for the interface-autopsy project (H1/H2/H3).

---

## 0. Price ladder at a glance (numbers as reported by the sweep agents — re-verify before use)

The whole point of the project in one screen: the measured prices that exist, and the empty cells.
Every figure here is agent-abstract-level; the per-entry sections below carry the flags.

| object | LEARN | BREAK | RESTORE |
|---|---|---|---|
| a fact | 1000 exposures → 2 bits/param, 100 → 1 bit (2404.05405); # supporting docs (2211.08411) | rare facts forgotten first; freq-dependent (2504.05058, 2608.14229); ~1 GPU-h to unlearn a book (2310.02238) | 4-bit quantization 21%→83% (2410.16454); benign relearning (2406.13356) |
| a skill / task | power law in #examples (2410.03717); frequency-rank quanta (2303.13506) | RL/SFT backward transfer, math/logic worst (2510.17776) | password-locked skills 4–512 samples (2405.19550) |
| chat interface / format | ~1000 examples (LIMA 2305.11206); a prompt ≈ 100s of examples (2103.08493) | breaks before knowledge (2501.13453; 2406.05946) | ~10 examples restore task alignment (2501.13453) |
| refusal / safety | — | ~10 crafted or benign (2310.03693); 1000 benign across 16 models (2601.19231); <$200 @70B (2310.20624) | (restoration = re-tuning; see TAR 2408.00761 for the resistance budget) |
| suppressed knowledge (unlearned) | — | RMU etc. (target) | ~10 unrelated examples (2409.18025); one steering vector 50–90% (2606.03291) |
| a persona / trait | 6000 EM examples w/ dose curve (2502.17424); 10k distilled (2507.14805) | — | "few hundred" benign samples re-align (2506.19823) |
| a contamination trigger | ~250 docs, flat across size (2510.07192); ~100 in SFT (2305.00944) | — | — |

Cross-cutting laws: build-hard/undo-easy asymmetry, alignment only (Ji 2406.06144); forgetting is a
power law in #params × #steps priced against knowledge/reasoning/safety at once (Kalajdzievski
2401.05605); 1% replay or data-injection prevents forgetting (2403.08763, 2502.06042); bigger models
forget more (2308.08747). **The empty cells and the incompatible units are the project.**

Navigation: §1 learn · §2 break/restore · §3 unlearning-eval · §4 activation recovery · §5
readout≠knowledge · §6 shallow-forgetting · §7 what post-training changes · §8 persona/EM · §9
sandbagging · §10 what knowledge is · §11 what skills are · §12 what "capability" means · §13
program anchors · §14 forget-lane · §15 data-mixture/method-cost · §16 unpinned.

---

## 1. Cost to LEARN — measured price per learned thing

- **2404.05405 — Allen-Zhu & Li, 2024. Physics of Language Models 3.3 (knowledge capacity).**
  ~2 bits of factual knowledge per parameter at 1000 exposures; at 100 exposures capacity halves
  to ~1 bit/param; mixing low-quality data cuts capacity up to 20×, recoverable by prepending a
  domain tag. The anchor for pricing facts in exposures, and itself a comparative price (one
  object, two exposure budgets, plus a data-quality multiplier).
- **2406.15720 — Lu et al., EMNLP-Findings 2024. Scaling laws for fact memorization.** All of
  Wikidata ≈ 1000B non-embedding params × 100 epochs; exchange rates 2× params → +50% facts
  recalled, 2× epochs → +20%. Prices facts jointly in params and epochs, and ranks fact types by
  difficulty.
- **2211.08411 — Kandpal et al., 2022. Long-tail knowledge.** QA accuracy on a fact tracks the
  number of supporting documents seen in pretraining; rare facts would need orders-of-magnitude
  more model scale to match common ones. Prices facts in document counts, per model size.
- **2406.11813 — Chang et al., NeurIPS 2024. Factual knowledge acquisition during pretraining.**
  Each exposure buys a measurable probability increment; retention decays as a power law in steps
  between exposures; acquisition effectivity stays flat over pretraining; duplication speeds
  decay; larger batches resist it. The per-exposure micro-price and its decay constant.
- **2503.21676 — Zucchet et al., 2025. How language models learn facts.** Three-phase dynamics;
  recall appears only after a loss plateau whose length depends on the fact-frequency
  distribution; the plateau is where the attention recall circuit forms; hallucinations co-emerge;
  facts added later corrupt existing ones. Prices the recall circuit separately from the stored
  content — the storage-vs-access split, visible inside pretraining.
- **2505.18091 — Gu et al., 2025. Data mixing and knowledge acquisition.** Under mixed-source
  pretraining, acquisition from high-quality subsets shows abrupt phase transitions in (model
  size, mixing ratio). A warning that prices can be discontinuous, not smooth curves.
- **2305.11206 — Zhou et al., 2023. LIMA.** 1,000 curated instruction examples suffice to teach
  chat style and format. The cheap-object anchor: the interface's learn-price.
- **2410.03717 — Raghavendra et al., 2024. Revisiting the Superficial Alignment Hypothesis.**
  Post-training task performance follows a power law in the number of fine-tuning examples, across
  math, coding, instruction-following, and multihop; a handful of examples buys style but not
  capability. The single closest existing thing to a comparative price table — but skills only,
  learn side only.
- **2402.17193 — Zhang et al., 2024. Fine-tuning scaling laws.** A multiplicative joint power law
  in fine-tuning data size × model size × method. The general functional form of the learn-price.
- **2102.01293 — Hernandez et al., 2021. Scaling laws for transfer.** "Effective data
  transferred": pretraining acts as a data multiplier on the fine-tune set, a power law in params
  and fine-tune-set size. Prices what pretraining is worth in downstream examples.
- **2103.08493 — Le Scao & Rush, 2021. How many data points is a prompt worth?** A prompt is
  worth roughly hundreds of labeled examples per classification task. Prices an in-context
  interface patch in examples — directly relevant to interface-vs-content pricing.
- **2510.07192 — Souly, Rando, Chapman et al. (Anthropic, UK AISI, Turing), 2025. Near-constant
  data-contamination dose.** ~250 injected documents install a pretraining trigger from 600M to
  13B params; 20× more clean data does not raise the price. The most striking size-independent
  price known.
- **2305.00944 — Wan et al., 2023. Instruction-tuning data contamination.** ~100 crafted examples
  install a trigger phrase. The instruction-tuning version of the flat-dose price.
- **2408.02946 — Bowen et al., 2024. Data-contamination scaling.** Behavior-acquisition rate
  measured against model size and contamination dose; larger models acquire the injected behavior
  faster (one direction only — no matching "learns benign faster" claim in the abstract). A
  size-dependent counterpart to 2510.07192's flat dose.
- **2502.17424 — Betley et al., 2025. Emergent misalignment.** 6,000 insecure-code examples shift
  a model broadly; a dose–response measured at 500 / 2,000 / 6,000 unique examples. Prices a
  behavior/persona shift with an explicit dose curve.
- **2507.14805 — Cloud et al., 2025. Subliminal learning.** 10,000 filtered number-sequence
  completions move a teacher trait (owl preference 12%→60%) into a same-initialization student.
  Prices trait transfer through distillation; requires shared base.
- **2011.04946 — Zhang, Warstadt et al., 2020. When do you need billions of words?** Syntax and
  most semantic features are learned by ~10M–100M words; commonsense/NLU skill needs billions. The
  clearest two-rung comparative ladder across object kinds in pretraining.
- **2407.19325 — Constantinescu et al., TACL 2025. No critical period.** Delayed second-language
  exposure does not raise the price for LMs (unlike humans). Learn-prices are timing-invariant
  where human ones are not.

## 2. Cost to BREAK and to RESTORE (scoop lanes; see §14 for the dedicated forget-lane)

- **2406.06144 — Ji et al., 2024. Language models resist alignment (elasticity).** The explicit
  build-hard/undo-easy asymmetry: fine-tuning reverts alignment orders of magnitude more cheaply
  than pretraining installed it, and this "elasticity" grows with model and pretraining scale.
  Alignment only — the asymmetry theorem the pricing project would generalize.
- **2310.03693 — Qi et al., 2023. Fine-tuning can remove refusal behavior.** A small crafted set
  (~10 examples, under $0.20) or even benign instruction data (Alpaca, 1 epoch) measurably
  degrades refusal. Two prices for the same object in one study.
- **2406.05946 — Qi et al., 2024 (ICLR'25 outstanding). Shallow safety alignment.** Refusal
  behavior is concentrated in the first few output tokens — the mechanistic reason its removal
  price is low.
- **2409.18025 — Łucki et al., 2024. Adversarial perspective on unlearning.** ~10 unrelated
  fine-tuning examples, or removal of a single activation direction, restore capability that RMU
  had suppressed on the WMDP set. The restore-price of engineered suppression: ~10 examples.
- **2410.08827 — Deeb & Roger, 2024. Do unlearning methods remove information from weights?**
  Fine-tuning on some accessible facts recovers 88% of pre-unlearning accuracy on held-out
  suppressed facts. Restoration generalizes beyond what was paid for.
- **2406.13356 — Hu et al., 2024. Jogging the memory.** Benign, loosely-related public data
  restores suppressed knowledge. Restore-price payable in benign currency.
- **2602.03379 — Yoon et al., 2026. Benign relearning: syntax as the hidden driver.** Recovery is
  driven by syntactic/format similarity, not topical content; suppression concentrates on
  templates while keywords stay under-suppressed. The closest published support for "relearning
  reattaches the readout."
- **2410.16454 — Zhang et al., ICLR'25. Quantization restores suppressed knowledge.** 4-bit
  quantization moves retention 21%→83%. A zero-example restore; the suppression lived in low-order
  weight bits.
- **2408.00761 — Tamirisa et al., 2024. TAR (tamper resistance).** Robustness measured as the
  number of adversarial fine-tuning steps a safeguard survives (hundreds). The defense-side unit
  of the restore-price.
- **2512.05648 — Shilov et al., 2025. SGTM.** Survives 7× more fine-tuning steps than RMU before
  capability returns — method-comparative removal pricing.
- **2505.16831 — Xu et al., 2025. Unlearning isn't deletion.** Four reversible×catastrophic
  regimes; relearning efficiency depends on data source; PCA/CKA/Fisher diagnostics show
  suppression, not erasure. Closest single paper to the recovery-surface idea; no
  incidental-forgetting arm.
- **2506.06278 — Lee et al., 2025. Distillation robustifies unlearning.** Unlearn-then-distill
  approaches the robustness of a from-scratch model that never saw the data. Contains the
  never-knew gold control the forensic three-way test needs.
- **2608.11408 — Song et al., 2026. Measure, don't optimize (J-Access).** Residual accessibility
  audited across 398 models predicts recovery speed and extent; optimizing the audit hides rather
  than removes. Restoration cost is forecastable from a pre-intervention measurement.
- **2604.09391 — Tran, 2026. Relearning convergence delay.** Makes time-to-relearn the robustness
  objective itself.
- **2511.14017 — Mushtaq et al., ACL 2026.** Narrow unlearning induces emergent misalignment; a
  small retain set restores alignment. Bridges the unlearning and EM price lists.
- **2501.13453 — Zheng et al., ICLR 2025. Spurious forgetting.** Early continual-learning
  "forgetting" is lost task alignment (bottom layers), not lost knowledge; ~10 unrelated examples
  restore. The published two-row price asymmetry (alignment cheap, knowledge dear) — the nearest
  neighbor to REPRICE's thesis; position against it, don't fight it.
- **2601.19231 — Guo et al., 2026. Removing refusal with benign data.** 1,000 refusal-prefixed
  benign samples cut the average safety score by >60% across 16 models (Llama/Qwen/Gemma/GPT/
  Gemini). The refusal removal-price at breadth (verified; was [u] earlier).
- **2502.05374 — SAM-based unlearning [u].** Sharpness-aware objective for relearning resistance.

## 3. Unlearning evaluation & residual knowledge (why readouts mislead)

- **2506.07795 — Ye et al., 2025. Unlearning should be form-independent.** Names "Form-Dependent
  Bias": suppression erases the trained format while other formats still read the knowledge (e.g.
  GA −48.9% on fill-in-blank vs −20.0% on MCQ; RT −58.1% on QA vs ~5% on MCQ), via an ORT
  benchmark evaluating each target in four formats at t=0. Kills any claim that t=0
  format-dissociation after unlearning is new; the mirrored twin of REPRICE.
- **2510.07626 — Fan et al., 2025. Unlearning under the microscope.** MCQ-dominated evaluations
  overstate success versus open-QA generation. The MCQ-overstates half, established.
- **2506.10236 — Jang et al., 2025. Prompt attacks reveal superficial removal.** Runs the t=0
  output/logit/probe triple readout on suppressed models and finds output≈logit — deliberate
  suppression does not show the dissociation in their setting. The published near-antithesis that
  makes the incidental-vs-deliberate contrast a finding.
- **2505.02884 — Sun et al., EMNLP 2025. Unlearning vs. obfuscation.** MCQ-probing framework:
  most methods obfuscate rather than remove.
- **2506.00688 — Feng et al., 2025. Existing unlearning evaluations are inconclusive.** Evals both
  overstate and understate success (info injection, spurious correlations). A meta-warning for any
  readout choice.
- **2402.16835 — Lynch et al., 2024. Eight methods to evaluate robust unlearning.** Suppressed
  models still represent latent knowledge comparably to the original. The evaluation-battery
  blueprint.
- **2401.06121 — Maini et al., 2024. TOFU.** Fictitious-author unlearning benchmark; audit built
  on likelihood metrics ([body]: metric names via secondary sources). Also the substrate where
  never-knew states are free.
- **2309.17410 — Patil et al., 2023. Can sensitive information be deleted?** "Deleted" content
  recoverable from intermediate hidden states (38%); attack/defense framing.
- **2406.11614 — Hong et al., 2024. Parametric knowledge traces (ConceptVectors).** Unlearning
  barely moves concept vectors; ablating them is what actually removes. Weight-level evidence the
  object survives the method.
- **2504.14798 — UMA [u].** Residual-knowledge probing/attack framework.
- **2509.24675 — unPact [u].** Keyword emphasis in prompts recovers "removed" knowledge — a
  zero-weight-change restore.
- **2410.19278 — Farrell et al. [u].** SAE-based unlearning (citation only).
- **2505.24428 — SAE-subspace unlearning [u].**

## 4. Activation-level recovery (the steering-rider graveyard)

- **2411.02631 — Seyitoğlu et al., NeurIPS'24 workshop. Extracting suppressed information via
  activation steering.** Learned steering vectors recover suppressed information with zero weight
  updates.
- **2606.03291 — Xiang et al., 2026. Multilingual unlearning reversibility.** One inference-time
  steering direction recovers ~50% (Qwen) to ~90% (Gemma) of TOFU-suppressed knowledge. Killed the
  "restore with one vector" rider almost verbatim.
- **2605.24614 — Lee et al., 2026. Measuring the Depth of Unlearning via Activation Patching.** An
  activation-patching depth score benchmarked against 20 metrics on 150 models across 8 methods.
  Intervention-based depth grading is occupied; the training-cost surface is not.

## 5. Readout ≠ knowledge (formats, symbol binding, carriage vs. use)

- **2402.01781 — Alzahrani et al., 2024. Benchmarks as targets.** Trivial MCQ format changes
  reorder leaderboards by up to 8 ranks. Prompt-caused format fragility.
- **2402.14499 — Wang et al., 2024. First-token probabilities.** >60% mismatch between first-token
  probabilities and text answers in instruction-tuned models. A measurement-level readout
  artifact.
- **2404.08382 — Wang et al., 2024.** Text answers are more robust than first-token probabilities
  — the companion recommendation.
- **2402.13887 — Lyu et al., 2024.** Probability-based and generation-based MCQ evaluations
  misalign.
- **2305.13264 — Hu & Levy, 2023. Prompting is not a substitute for probability measurements.**
  Metalinguistic prompting understates stored knowledge vs. direct likelihood. The justification
  for the cloze readout.
- **2406.08446 — Gu & Tafjord et al., 2024. OLMES.** An evaluation standard mandating both cloze
  and MC-formatted scoring because weak models sit at chance on MCF while above chance on cloze —
  a capability-graded crossover. The null model for REPRICE: their crossover is scale-caused, ours
  is damage-caused.
- **2407.15018 — Wiegreffe et al., 2024. Answer, Assemble, Ace.** MCQA answer-symbol selection
  localizes to a sparse set of middle-layer attention heads. The MCQ interface as a circuit.
- **2406.01026 — Strengthened symbol binding [u-listing].** SFT selection bias traced to weak
  multiple-choice symbol binding — the interface is trainable and its absence measurable.
- **2509.23782 — Park et al., 2025. Knowledge–prediction misalignment (KAPPA).** Correct answers
  present in hidden states while the MCQ prediction step fails; subspace misalignment; an
  inference-time fix. The prompt-time version of readout collapse.
- **2309.10105 — Kotha et al., 2023. Conjugate prompting.** Fine-tuning suppresses capabilities
  that a "conjugate" prompt form recovers. Training-caused suppression, prompt-priced restoration.
- **2304.15004 — Schaeffer et al., 2023. Are emergent abilities a mirage?** Discontinuous metrics
  manufacture apparent emergence — metric choice changes the apparent price curve.
- **2608.07528 — Goel, 2025. The knowing–saying gap [u-listing].** The gap named at behavior
  level.
- **2603.18353 — Basu et al., 2026. Interpretability without actionability.** Probe AUROC 98.2%
  vs. output sensitivity 45.1% — a 53-point carriage-vs-use gap; a replacement-style steer fixes
  24% of misses, SAE steering nothing. Carriage ≠ use, quantified; also the
  interface-can't-be-steered-shut result.
- **2410.02707 — Orgad et al., 2024. LLMs know more than they show.** Internal truthfulness
  encoding exceeds behavioral truthfulness.
- **2503.15299 — Gekhman et al., COLM 2025. Inside-out hidden knowledge.** Models encode ~40% more
  facts than they generate; some answers internally perfect yet never sampled in 1,000 tries. The
  decoding interface as the bottleneck, quantified.

## 6. Incidental forgetting is shallow / the wrapper picture

- **2311.12786 — Jain et al., 2023. Mechanistically analyzing fine-tuning.** Fine-tuning learns a
  thin "wrapper" on procedural tasks; underlying capabilities revive in minimal steps. The
  incidental leg's mechanism paper.
- **2606.06032 — Accessibility collapse [u-author].** Vision: accuracy 54.8%→0% while probes
  retain ~76%; a classifier reset restores 75.7%. The REPRICE thesis in vision.
- **2606.02860 — Chaudhury et al., 2026. Transport keys.** Catastrophic forgetting as interface
  misalignment, recoverable — split-CIFAR/ResNet/small-ViT toy scale. Cite for framing, don't lean
  on it (program rule).
- **2605.12705 — Feng et al., 2026. What predicts retention.** 135 controlled pretrain→post-train→
  fine-tune runs (135M/1B): retention is predicted by acquisition-side facts (mixing post-training
  data into pretraining), not by immediate post-training performance. The acquisition-side axis the
  in-house design could not observe.
- **2505.23705 — Driess et al. (Physical Intelligence), 2025. Knowledge Insulation.** The π0
  lineage's own paper: treats the VLM-benchmark drop from robot fine-tuning as real capability loss
  to be prevented. REPRICE says the drop is largely readout collapse — the correction target.
- **2509.22195 — VLM2VLA, 2025.** Same reading of VLA fine-tuning damage as genuine loss.
- **2307.09218 — Wang et al. [u]. Continual-learning survey.** Juxtaposes catastrophic forgetting
  and unlearning conceptually; no measured contrast — evidence the head-to-head is missing.
- **2509.14223 — Fresh in memory [u].** Training-order recency linearly decodable from activations
  — a different forensic instrument for training history.
- **2211.00635 — Two-stage fine-tuning [u-detail].** The format gradient dominates early
  fine-tuning — ordering evidence for interface-first change.

## 7. What post-training changes (style vs. skill vs. knowledge)

- **2312.01552 — Lin et al., 2023. URIAL.** Base and aligned models decode nearly identically at
  most positions; shifts concentrate on style/discourse tokens; 3 in-context examples ≈ RLHF-level
  alignment. The token-level interface demonstration.
- **2310.00492 — Wu et al., 2023.** Instruction tuning rotates FFN knowledge toward user tasks —
  what the interface does to the store, weight-level.
- **2509.16596 — Ye et al., 2025.** Up to 90% of SFT parameter updates contribute nothing to
  knowledge. The interface is most of the update.
- **2504.02922 — Minder et al., 2025. Crosscoder diffing done right.** Chat-tuning adds a modest
  set of genuinely new latents (refusal, persona, instruction); naive L1 crosscoders misattribute
  shared concepts as chat-only, fixed by BatchTopK. Model-diffing as the instrument for "what did
  post-training add."
- **2411.15124 — Lambert et al., 2024. Tulu 3.** Per-stage, per-skill data ablations — the closest
  open recipe-level accounting of which post-training stage buys which capability.
- **2606.12360 — Bergen et al., 2026. "Anatomy of Post-Training."** Has the name; is about shaping
  preference-data learning signal, not an object-type taxonomy. Evidence the taxonomy slot is
  empty.
- **2303.08112 — Belrose et al., 2023. Tuned lens.** The standard per-layer readout instrument —
  the experimenter's replacement interface.
- **2106.07682 — Bansal et al., 2021. Model stitching.** Representations transfer across models
  given a trained interface layer — content portable, interface is what must be retrained.

## 8. Persona / emergent misalignment (trait pricing context)

- **2506.19823 — Wang et al. (OpenAI), 2025. Persona features control emergent misalignment.** A
  misaligned-persona SAE feature; a few hundred benign samples restore alignment ([u]: the "~120
  examples" figure circulates from the blog; the abstract says "few hundred"). The trait
  restore-price.
- **2506.11613 — Turner et al. (Nanda group), 2025. EM model organisms.** Cheap public organisms;
  a behavioral+mechanistic phase transition.
- **2506.11618 — Soligo et al. (Nanda group), 2025. Convergent linear EM representation.** One
  direction; ablating it removes EM across fine-tunes — the aligned model latent at t=0.
- **2602.07852 — Soligo et al., 2026.** General misalignment is a lower-loss, more stable solution
  than a narrow one — the why of EM's cheapness.
- **2507.21509 — Chen et al. (Anthropic), 2025. Persona vectors.** A trait as an activation
  direction; monitor, predict, and preventatively steer trait shifts during fine-tuning.
- **2506.13206 — Chua et al., 2025. Thought crime [u-listing].** Reasoning-model EM; CoT
  monitoring unreliable.
- **2607.09053 — Rao et al., 2026. An emergent mirage.** EM and rapid realignment are partly
  dataset artifacts (response length); the realignment measurement itself is contested — a methods
  warning for any trait-pricing arm.
- **2511.20104 — Dickson, 2025. Devil in the details.** EM measurement is format-dependent (JSON
  prompts double the measured rate). The format confound reaches trait measurement too.
- **2607.21356 — EM recruits a pre-existing persona subspace [u].**
- **2606.23700 — Self-recognition FT prevents/reverses EM [u]; 2606.09068 — alignment gating [u].**

## 9. Sandbagging & elicitation (the "natural sandbagging" frame)

- **2405.19550 — Greenblatt et al., 2024. Password-locked models.** A few demonstrations (4–512
  samples across code/math/critique) fully elicit deliberately hidden skills — a restoration-side
  mini price table across three skills.
- **2406.07358 — van der Weij et al., 2024. AI sandbagging.** Models can strategically
  underperform on capability evaluations.
- **2502.02180 — Hofstätter et al., 2025. The Elicitation Game.** Fine-tuning is the most reliable
  elicitor; [body] some tuned organisms answered in formats that broke automatic evaluation —
  accidental readout failure inside a sandbagging study.
- **2512.07810 — Taylor et al., 2025. Auditing games.** Blue teams cannot reliably detect
  strategic underperformance behaviorally; training-based elicitation has false positives.
- **2604.22082 — Ryd et al., 2026.** Weak-supervision SFT+RL elicits underperforming models.
- **2605.08368 — Li, 2026. Elicitation vs. creation.** Post-training either reweights existing
  support or changes it — a theory-form competitor axis to training-cost.
- **2603.11413 — eval-format vs. capability in a health domain [u].**

## 10. What knowledge IS (mechanistic substrate)

- **2202.05262 — Meng et al., 2022. ROME.** Factual associations causally localize to mid-layer
  MLPs; rank-one edits change them. The key→value substrate.
- **2301.04213 — Hase et al., 2023.** Causal-tracing localization does not predict where editing
  works — storage and editability dissociate.
- **2309.12288 — Berglund et al., 2023. The reversal curse.** "A is B" training yields zero
  "B is A" — the association is directional; the storage format is procedure-shaped.
- **2309.14316 — Allen-Zhu & Li. Physics 3.1 (storage vs. extraction).** Single-format knowledge
  is probeable but not QA-extractable unless pretraining data is augmented; extraction requires
  encoding at entity-name token positions. Stored-vs-locked, mechanically explained — the
  pretraining-side precedent for readout-vs-content.
- **2309.14402 — Physics 3.2 (manipulation).** Retrieval works while classification/comparison/
  inverse-search over stored facts fail without CoT; inverse search ~0% at any scale. Skill over
  knowledge as a separately-failing faculty.
- **2305.13673 — Physics Part 1 (context-free grammars).** The structure-learning testbed of the
  series.
- **2407.20311 — Ye et al. Physics 2.1 (grade-school reasoning).** The skill-side controlled
  study.
- **2512.17351 — Physics 4.1 (Canon layers), NeurIPS'25.** The synthetic playground turned to
  architecture design; Part 4.2 exists on GitHub [u].

## 11. What skills ARE, and when things are learned

- **2302.06600 — Panigrahi et al., 2023. Skill localization.** Grafting ~0.01% of fine-tuned
  parameters recovers >95% of task performance. A skill as a sparse parameter patch.
- **2310.15213 — Todd et al., 2023. Function vectors.** A task compresses to a transportable
  causal vector in attention-head outputs.
- **2310.15916 — Hendel et al., 2023. Task vectors.** The same-day twin of the above.
- **2502.11019 — Function-vector overshadowing [u].**
- **2209.11895 — Olsson et al., 2022. Induction heads.** The in-context-learning circuit forms in
  an abrupt phase change — a skill can arrive as a transition, not a curve.
- **2303.13506 — Michaud et al., 2023. Quantization model of neural scaling.** Skills as discrete
  "quanta" learned in frequency order → power-law loss + emergence. The skill-side pricing theory:
  price ∝ frequency rank.
- **2307.15936 — Arora & Goyal, 2023. A theory for emergence of complex skills.** Skills as latent
  nodes in a text–skill bipartite graph; scaling law → k-tuple composition.
- **2310.17567 — Yu et al., 2023. Skill-Mix.** The compositional-skill evaluation operationalizing
  it.
- **2205.05055 — Chan et al., 2022. Data distributions drive in-context learning.** ICL emerges
  only from bursty/long-tailed distributions; in-weights learning from uniform ones. Two
  substrates, two data-price regimes.
- **2402.04362 — Belrose et al., ICML 2024. Distributional simplicity bias.** Low-order statistics
  learned first — the universal learning order.
- **2402.02364 — Hoogland et al., 2024. Loss landscape degeneracy and stagewise development.**
  Loss-landscape degeneracy (local learning coefficient) segments training into measurable
  developmental stages. (Retitled from the earlier "Developmental landscape of ICL" circulation.)
- **2206.07682 — Wei et al., 2022. Emergent abilities.** The original discontinuity claim (see
  Schaeffer 2304.15004 for the rebuttal).

## 12. What "capability" even means (definitions & measurement)

- **2405.08989 — Harding & Sharadin, 2024 (BJPS). CAMA.** A model has capability X iff it would
  reliably succeed at X "if it tried," with trying operationalized via perturbation-sensitivity.
  The only direct philosophical definition of an ML capability.
- **2509.19590 — Jo et al., 2025.** Capability talk is undefined; evaluations should be
  latent-variable inference with explicit capability theories ("Evaluation Cards").
- **2305.15324 — Shevlane et al., 2023. Model evaluation for extreme risks.** Formalized the
  capability-vs-propensity split (can-do vs. tends-to-do).
- **2503.14499 — Kwa et al. (METR), 2025.** Capability as the 50%-success human-time task horizon
  — a task-time pricing of capability.
- **2310.11616 — Ilić & Gignac, 2023. A g-factor for LLMs.** A positive manifold and a general
  ability factor across 591 models.
- **2405.10938 — Ruan et al., 2024. Observational scaling laws.** ~3 PCA capability dimensions
  explain ~97% of benchmark variance.
- **2505.08245 — Ye et al., 2025.** A systematic review of psychometric construct measurement for
  LLMs.
- **2111.15366 — Raji et al., 2021. The everything benchmark.** "General" benchmarks lack
  construct validity — no defined construct behind them.
- **2511.04703 — Bean et al., 2025.** A 445-benchmark audit: measured phenomena rarely defined; 8
  validity recommendations.
- **2603.15121 — Freiesleben, 2026.** Capability constructs need Cronbach–Meehl nomological
  networks to be valid.
- **2306.07951 — Dominguez-Olmedo et al., 2023.** LLM survey "traits" are ordering/labeling
  artifacts — trait attributions lack validity.
- **2212.03551 — Shanahan, 2022. Talking about large language models.** Hygiene for ascribing
  "knows/believes" to models.
- **2305.16367 — Shanahan et al., 2023. Role play with large language models.** The assistant as a
  role-played character; the base model as a superposition of simulacra.
- **2504.12187 — Budding, 2025.** LLM "knowledge" as Davies-style tacit knowledge (causal-
  explanatory structure).

## 13. Program-known anchors referenced this session (previously verified at source by the program)

- **2604.11061 — Pando et al.** 720 fine-tunes with hidden decision-tree rules: gradient
  attribution +3–5pp, black-box elicitation matches or beats every white-box method when
  explanations are faithful. Baseline discipline for any interpretability-flavored claim.
- (Chaudhury 2606.02860, Feng 2605.12705, Basu 2603.18353 entered in §5/§6.)

## 14. Cost to FORGET / BREAK (dedicated forget-lane)

- **2310.03693 — Qi et al., 2023.** (also §2) The comparative core: a small crafted set (~10
  examples, under $0.20) vs. benign data (Alpaca, 1 epoch → ~16.1% from ~1.8% base [figure via
  citing-paper snippet + abstract qualitative; Qi PDF unparsed — pin before quoting]). Two prices
  for one object (refusal).
- **2310.20624 — Lermen et al., 2023.** Under $200 and one GPU of LoRA reduces Llama-2-Chat-70B
  refusal to ~1% on two benchmarks. The removal-price at 70B scale.
- **2601.19231 — Guo et al., 2026.** (also §2) 1,000 refusal-prefixed benign samples cut the
  average safety score >60% across 16 models.
- **2401.05605 — Kalajdzievski, 2024. Scaling laws for forgetting when fine-tuning with LoRA.**
  Forgetting is a shifted power law in #params fine-tuned AND #update steps, inverse-linear to task
  gain, priced jointly against knowledge, reasoning, and safety on Llama-2-7B-chat. The one paper
  pricing a single forgetting law against three capability classes at once — closest to a
  forgetting price function.
- **2502.06042 — Bethune et al., 2025. Scaling laws for forgetting during fine-tuning.** Injecting
  as little as 1% of pretraining data into the mix prevents forgetting. The retention floor price.
- **2403.08763 — Ibrahim et al., 2024. Simple and scalable continual pretraining.** 1% data replay
  mitigates forgetting to a large extent; a larger distribution shift needs more. Replay pricing.
- **2406.11813 — Chang et al., 2024.** (also §1) Forgetting of fresh facts is power-law in steps;
  memorization vs. generalization priced separately; duplication forgets faster, larger batch
  resists. The pretraining-side decay constants.
- **2207.00099 — Jagielski et al., 2022. Measuring forgetting of memorized examples.** Early-seen
  examples are measurably forgotten as later data arrives; nondeterminism drives it; deterministic
  models don't forget. Memorization decay over continued training.
- **2310.02238 — Eldan & Russinovich, 2023. Who's Harry Potter.** ~1 GPU-hour to unlearn a book's
  knowledge vs. 184K GPU-h to pretrain — the build-vs-remove asymmetry as a raw compute ratio.
- **2504.05058 — Krishnan et al., 2025.** More frequent knowledge is harder to remove; frequency
  is the primary determinant of removal difficulty. Prices removal by training frequency.
- **2608.14229 — Borisiuk et al., 2026.** Popular facts resist removal longer; an adaptive method
  leaks ~5× less (paraphrase) / ~1.6× less (adversarial) than uniform pressure. Frequency-dependent
  removal price with a method comparison.
- **2308.08747 — Luo et al., 2023. Empirical study of forgetting.** Forgetting worsens
  monotonically as scale rises 1B→7B — larger models forget more. (Pairs with Ji 2406.06144:
  bigger = more fragile.)
- **2510.17776 — Harmon et al., 2025 [u-author]. Post-training forgetting map.** A sample-wise
  1→0 transition metric; math/logic show the most backward transfer; RL/SFT on instruct-tuned
  models is data-scale-sensitive. Prices forgetting across post-training regimes on one metric.

**"What breaks first" — directional, not yet a numeric ladder.** Two orderings are established but
never matched into "style dies at N steps, facts at 10N": (a) format/task-alignment breaks before
knowledge (Zheng 2501.13453; Qi 2406.05946; §6 2211.00635); (b) long-tail/rare facts are forgotten
before common ones (Chang 2406.11813; Krishnan 2504.05058; Borisiuk 2608.14229). Producing that
matched ladder on one model is open ground.

## 15. Data-mixture pricing & method-cost (comparative-lane extras)

- **2403.16952 — Ye et al., 2024. Data mixing laws.** Per-domain loss as a function of mixture
  weight — prices corpora (domains) in mixing proportion. Comparative across domains, loss-
  denominated, learn side only; the objects are corpora, not learned-object kinds.
- **2507.09404 — Scaling laws for optimal data mixtures, 2025.** Per-domain scaling curves for the
  optimal mixture. Same family.
- **2607.11052 — Domain-aware scaling laws [u].** Per-domain budgets against per-domain loss.
- **2502.17323 — When to forget? [u-detail].** An unlearning-vs-retrain compute phase diagram —
  method cost, not object cost.
- **2506.12034 — Kline, 2025. Ebbinghaus retention curves in DNNs.** Retention curves, no savings
  quantification, not LLM objects — the psychology transplant exists but is thin.
- **2510.03263 — MemoRa [u].** LoRA relearning recovers faster than full fine-tuning — motivates
  the rank axis of the recovery surface.
- **2403.09613 — Anticipatory recovery [u].** Cyclic training re-awakens "forgotten" documents
  before re-exposure — recovery below any explicit price.

## 16. Named in-session, not abstract-checked by a sweep agent — pin before citing

- **Golatkar et al., CVPR 2020, "Eternal Sunshine of the Spotless Net" [u].** Relearn-time as an
  unlearning metric; good forgetting pushes relearn-time toward the never-saw model. The 2020
  prior for relearning-cost forensics (two-way version).
- **Geva et al., 2023, "Dissecting recall of factual associations" [u].** Three-step recall:
  subject enrichment by MLPs, relation propagation, attribute extraction by late attention heads
  at the answer position. Named in the mechanism discussion.
- **Lieberum et al., 2023, "Does circuit analysis interpretability scale?" (Chinchilla 70B) [u].**
  Correct-letter attention heads for MCQ — the interface-circuit precedent at scale.
- **Wendler et al., 2024, "Do Llamas work in English?" [u].** A latent concept space with
  language interfaces at the edges — the input-interface example.
- **Burnell et al., Science 2023 [non-arXiv; verified via Science.org].** Reporting reform; factor
  analysis of capability batteries.
- **Apollo "We Need a Science of Evals" [u-blog]; "Thinking About Propensity Evaluations"
  [u-forum]; 2602.15532 [u]; 2602.15829 (SAH via task complexity) [u].** Evals-science framing.
- **2211.09359 (vision AdamW↔SGD swap), 2605.16600, 2603.17771, 2605.06654 [program-verified
  elsewhere, not re-checked here].** Gradient-sink neighbor papers from the S-tier scoop sweep;
  listed for completeness where they touch optimizer-side pricing.

## 17. Hypothesis-specific scoop (2026-08-30) — the interface-autopsy project (H1/H2/H3)

Three focused lanes run against the three project hypotheses (H1 readout-not-knowledge; H2
cross-model patching localizes the severed recall step; H3 differential relearning recovery).
Verdicts: **H1 OPEN · H2 OPEN but its sparse-shift form is empirically contested · H3 NEAR-MISS
(phenomenon largely shown by Feng 2506.00688; only the forensic/cost-classifier framing survives).**
New papers not already catalogued above:

### H1 — training-induced readout collapse (benign FT → MCQ at chance, cloze intact, same ckpt)
Verdict OPEN — no paper owns the measured contrast. New near-fences:
- **2505.02486 — Chen et al., 2025. SEFE (Superficial and Essential Forgetting Eliminator)**
  [verified title+author]. Names "superficial forgetting": after continual instruction tuning,
  knowledge persists but the response *format* deviates; they *prevent* it via Answer Style
  Diversification rather than *measure* a same-checkpoint alt-format-intact dissociation.
  Multimodal. The closest conceptual fence to H1 — cite prominently; our contrast (MCQ→chance +
  cloze-intact, measured) is what they design around, not report.
- **2406.12227 — Jiang et al., 2024. Instruction Vector.** Fine-tuning mostly adds specialized
  reasoning patterns rather than erasing skills; lost instruction-following is the main
  contributor to apparent forgetting. Adjacent; no MCQ-to-chance + cloze-intact contrast.
- **2605.01417 [u], 2501.01588 [u] (medical-FT / MCSB formatting), medRxiv 2025.09.17.25336018
  [u] (probe recovers DPO-refused answers, 87.2%).** Anecdotal "fine-tuned model ignores format,
  answers correctly in free generation" — never measured as the dissociation. (Related to Park
  2509.23782 in §5.)

### H2 — cross-model patching localizes the severed recall step, sparse/rank-1, restorable
Verdict OPEN as a composite — BUT "restore a degraded fine-tune by patching from base" is already
done, and the sparse/rank-1 form is CONTESTED. The novel part narrows to tying a fine-tuning
*degradation* to a specific answer-binding stage; the sparse-shift claim must be a pre-registered
KILL condition, not an assumption.
- **Ghosh, "17 heads repair a bad fine-tune" (greaterwrong / Alignment Forum, 2026-08-06)
  [non-arXiv, agent-verified at source].** THE closest result: cross-model function-vector
  patching from base into a degraded medical LoRA restores 27/36 safe answers (vs 3) via 17 heads
  (layers 12–19). Localizes by greedy head search, NOT the recall-stage decomposition; and
  **explicitly finds the fix distributed, not sparse/rank-1** (weight-rank corr −0.167). Standing
  counterexample to H2's constant-shift form — this is the pre-registered kill risk.
- **2402.14811 — Prakash et al., 2024. Fine-tuning enhances existing mechanisms (CMAP).**
  Cross-model activation patching shows fine-tuning *reuses/amplifies* the base circuit
  (entity-tracking). Closest on the cross-model-patch method; enhancement, not degradation; no
  answer-binding stage.
- **2601.03914 — Wong et al., 2026. Decide then Bind.** MCQA is two causal stages — select content
  in "winner space," then bind to the output symbol. The best decomposition of the answer-binding
  stage H2 relies on; base models only, no fine-tuning. The instrument H2 would import.
- **2606.26474 — Shportko et al., 2026.** RL-induced tool use localizes to a *single* crosscoder
  feature; encode-decode transfers the capability to base (+6.8pp). Closest on sparse+restore;
  new behavior, not degradation, not factual/MCQA.
- **2605.28860 — Rojas Nunez et al., 2026. Differential circuit vulnerability.** SFT disrupts
  circuits more than RL on scientific QA; head-level forgetting localization; no cross-model patch,
  no restore, no binding stage.
- **2601.18699 — Lundström-Imanov et al., 2026.** Localizes forgetting-susceptible circuits via
  weight-trajectory/CKA/MoE-gate drift; LRCP training fix. Weight-space diffing, not activation
  patching; intervention is a regularizer, not a restore-patch.
- **2605.07284 — Zhou, 2026. Same Targets, Different Computation.** Within-model upstream×late-stack
  cross-patch shows post-training reorganizes layer dependence; behavioral change, not degradation,
  no binding stage.
- **2307.09458 — Lieberum et al., 2023. Does circuit analysis scale? (Chinchilla 70B)** [promoted
  from §16 memory-cite — ID now pinned]. "Correct-letter" MCQ heads at scale; the binding-circuit
  precedent, no fine-tuning damage.
- More distant [u]: **2608.24988** (Does fine-tuning undo activation steering? — behavioral
  recovery), **2604.13694** (Weight Patching: source-level localization), **2606.03780**
  (expert-aware causal tracing of recall in sparse MoE), **2603.04426** (Delta-Crosscoder).

### H3 — differential relearning recovery (MCQ back, cloze flat; relearning cost as forensic)
Verdict NEAR-MISS — the differential-recovery *phenomenon* is essentially already shown; only the
forensic framing and the cost-as-classifier sub-claim survive.
- **2506.00688 — Feng et al., 2025** (already in §3). The dent: its Fig. 6 shows that under
  relearning, unlearned models' **MCQ letter-probability recovers to base accuracy while the
  text-probability (generation) readout does not** — two behavioral readouts, a relearning-recovery
  manipulation (100/200/500 instances), explicit divergence. This nearly TAKES H3's empirical core.
  Gaps (our surviving novelty): discrete points, not a tracked cost curve; framed as an
  evaluation-reliability defect, not forensic readout-reattachment; no savings/cost classifier.
- **mehnoor, "Probing Knowledge Recovery in Unlearned Models" (LessWrong, Aug 2026, non-arXiv
  [u]).** Two readouts (forced-choice loglik + generation-genuineness); an explicit "Format
  Artifact" category = the reattachment idea (40–47% genuine reasoning despite raised benchmark
  accuracy). One-shot interventions, content readout qualitative.
- **2603.27707 — Pandey et al., 2026** [verified]. LoRA + frozen-backbone probe; classifier
  reattachment recovers accuracy while the representational probe holds. Representational 2nd
  readout, one-shot reset, no curve.
- **2606.06032 — Trivedi, 2026. Accessibility Collapse** (also §6; author now pinned). Classifier
  reset restores 75.7% while a linear probe retains ~76% — vision, representational 2nd readout,
  one-shot.
- **2605.08765 — "Unlearners Can Lie" [u].** Knowledge disconnected from the output pathway; dual
  readout + curve not confirmed (PDF unparsed).
- Savings-as-forensic-classifier sub-claim (OPEN): nearest is **2308.15419** (pretraining learning
  curves distinguish forgotten-then-relearned from never-learned via forgettability/surprisal —
  single readout, first author [u]) and Golatkar 2020 (§16). No dual-readout cost classifier exists.

## 18. SAE/crosscoder blindness to skill (2026-08-31 scoop) — the reframe's novelty check

Claim tested: "SAE/crosscoder model-diffing reports the representation preserved while a fine-tune
destroyed a capability — dictionaries capture knowledge (features) but are blind to the skill
(readout computation)." **Verdict: OPEN** (four-leg claim — dict diff + features preserved +
behavioral capability loss + dictionary-is-blind conclusion — is unclaimed). Strategic consequence:
the *bare* dissociation (knowledge preserved, readout broke) was published one month ago (Bersia,
below), so our novelty now RESTS on the SAE/crosscoder-blindness angle — the reframe is load-bearing,
not optional.

- **2607.23379 — Bersia et al., 2026-07-25. "When Activation Oracles Learn Not to Read"** [verified].
  THE gift and the warning: independently shows the exact dissociation — a concept stays
  probe-decodable inside the model while the fine-tuned model's readout suppresses it, localized to
  fine-tuning-specific late-layer updates, verified behaviorally + by a non-dictionary probe. Uses
  LogitLens + layer-ablation, NOT an SAE/crosscoder — so it CONFIRMS our phenomenon with different
  tools (cite as strongest external support) and means the bare observation is no longer novel by
  itself. Our contribution must be the dictionary-blindness demonstration.
- **transformer-circuits "Stage-Wise Model Diffing" (2024)** [non-arXiv]. Names the failure mode as a
  motivation: catch changes in feature *interactions* "even when the features themselves do not
  change… a means for sleeper agents to hide from SAEs and crosscoders." Names it, does not measure a
  capability loss. The sentence a reviewer will cite; we are first to *measure* it.
- **2608.09928 — Batra et al., 2026. "Multimodal Model Diffing"** [verified]. The scope guard / near
  counter-example: here SAE diffing DID find the altered features and ablating them caused selective
  degradation. So dictionaries are not universally blind — SCOPE the claim to readout/skill changes,
  not all changes, and pre-empt this paper.
- **2410.14670 — Engels et al., 2024. SAE "dark matter"** [verified]. Coarseness, quantified: ~90% of
  the SAE error-vector *norm* and ~half the error *vector* are linearly predictable from the input.
  "Features preserved" covers only the sparsely-reconstructed component; a dense/nonlinear residual
  and any causal-on-loss effect sit outside it. Backs the confound scoping (report FVU / loss-
  recovered, per Gemma Scope 2408.05147).
- **2601.22447 — Liu & Deng. "Beyond Activation Patterns"** [search-verified only]. States the exact
  structural point: activation-pattern interpretation is blind to features' *computational role in
  the forward pass*, needing weight-based analysis. The citation for "SAEs decompose activations, not
  the reader weights."
- **2406.11944 — Dunefsky et al., 2024. Transcoders** [title-verified]. SAEs decompose activations at
  one point and miss the MLP mapping — the representation-vs-computation motivation.
- **2504.02922 — Minder et al., 2025** (also §7); **2603.04426 — Delta-Crosscoder, 2026**;
  **EleutherAI base-vs-chat diffing (AF)**. Crosscoder diffing has KNOWN failure modes (L1
  misattribution: 67.1% false chat-only latents; misses narrow/asymmetric changes; "should not be the
  default") — but all about *misattribution*, none about readout-blindness. Helps frame the instrument
  as already-known-unreliable; our failure mode is new.
- **2602.20904 — Hu et al., 2026. Transcoder adapters for reasoning-model diffing** [verified];
  **2602.10371 — Kempf et al., 2026** (LLM baselines match SAE diffing, surface more abstract diffs)
  [verified]. No one has shown a transcoder catching a change an SAE provably misses — the proposed
  SAE-vs-transcoder test is also open.

---

## The one-paragraph state of the field (2026-08-30)

Learn-prices exist per object kind but in incompatible units (exposures, examples, documents,
epochs); break- and restore-prices exist almost solely for safety/unlearning; the only measured
cross-kind comparisons are Raghavendra (skills only), Zhang/Warstadt (syntax vs. commonsense), and
Zheng (task-alignment vs. knowledge, one setting). Ji et al. prove the build-hard/undo-easy
asymmetry for alignment only. **Nobody has priced facts, skills, interfaces, and traits on one
axis, in one model, in any direction — and nobody has priced the same object's learn, break, and
restore costs together.** That triple (learn / break / restore per object kind, one substrate) is
the open table this project is about.
