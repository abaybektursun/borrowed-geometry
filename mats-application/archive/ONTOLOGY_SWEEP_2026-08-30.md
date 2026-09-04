# Ontology sweep — what is a skill / knowledge / interface / trait / association / ability / capability — 2026-08-30

Three parallel search agents (definitional, mechanistic, post-training decomposition). All arXiv
IDs abstract-verified by the agents unless marked [u]. Re-verify before citing in application text.

## Direct answer
No unified operational ontology exists. Each term is formalized in a separate literature;
the three definitional lanes (philosophy, psychometrics/evals-science, mechanistic) do not cite
each other. Two audits (Raji 2111.15366; Bean 2511.04703, 445 benchmarks) document that the
ontology is missing. The closest thing to a program is Allen-Zhu & Li's Physics of Language
Models (controlled synthetic pretraining), which characterizes knowledge only.

## Term by term — best existing characterization

**Knowledge / fact** (best-characterized object)
- A directional key→value association in mid-layer MLPs: ROME 2202.05262; reversal curse
  2309.12288 (A→B trained gives zero B→A). Where-stored ≠ where-editable: Hase 2301.04213.
- Stored ≠ extractable: Physics 3.1 (2309.14316) — probeable but locked unless pretraining data
  was format-augmented; extraction depends on encoding at entity-name token positions.
- Capacity ~2 bits/param, junk data cuts it 20×: Physics 3.3 (2404.05405).
- Manipulation (compare/classify/inverse-search over stored facts) is a separate faculty that
  fails without CoT; inverse search ~0% at any scale: Physics 3.2 (2309.14402).
- When learned: per-exposure probability bumps minus power-law forgetting, acquisition
  effectivity flat over pretraining (Chang 2406.11813); frequency-dependent (Kandpal 2211.08411);
  a loss plateau during which the attention recall circuit forms while knowledge accumulates,
  hallucinations co-emerge (Zucchet 2503.21676); abrupt phase transitions under data mixing
  (Gu 2505.18091).

**Association** = the directional key→value pair itself (ROME's own word). Directionality is the
reversal curse. Substrate of "knowledge"; manipulation is a separate faculty.

**Skill** — four competing mechanistic renderings, plus one generative definition:
- parameter patch: ~0.01% of params carries >95% of a fine-tuned task (Panigrahi 2302.06600)
- transportable vector: function/task vectors (Todd 2310.15213; Hendel 2310.15916)
- circuit formed in a phase change: induction heads (Olsson 2209.11895)
- discrete quantum learned in frequency order → power laws + "emergence" (Michaud 2303.13506)
- generative: latent node in a text–skill bipartite graph; scaling → k-tuple composition
  (Arora–Goyal 2307.15936; Skill-Mix 2310.17567)
- Post-training skill gain scales as a power law in examples — unlike style, which saturates
  in ~1k examples (Raghavendra 2410.03717 vs LIMA 2305.11206).

**Ability / capability** — defined only behaviorally/philosophically, never mechanistically:
- CAMA: has capability X iff it would reliably succeed if it tried (Harding & Sharadin 2405.08989)
- capability = what bounded elicitation extracts (Elicitation Game 2502.02180); elicitation vs
  creation of capability (Li 2605.08368)
- capability vs propensity (can-do vs tends-to-do): Shevlane 2305.15324; Apollo line [u]
- METR: 50%-success human-time task horizon (2503.14499)
- psychometrics: g-factor across 591 models (2310.11616); ~3 PCA dims explain ~97% of benchmark
  variance (Ruan 2405.10938); review 2505.08245
- position: capability talk undefined, evals should be latent-variable inference (Jo 2509.19590)

**Trait** — two disjoint operationalizations that don't cite each other:
- internalist: a trait = an activation direction (persona vectors, Chen 2507.21509; OpenAI toxic-
  persona SAE feature 2506.19823; EM recruits a pre-existing persona subspace 2607.21356 [u])
- behavioral: propensity evals; survey-based trait attribution shown invalid (Dominguez-Olmedo
  2306.07951). Conceptual frame: role-play/simulacra (Shanahan 2305.16367).

**Interface / readout** — everyone's residual category; never defined as a first-class object,
though it is the best-evidenced one:
- style tokens (URIAL 2312.01552), first-few-output-tokens safety (Qi 2406.05946), wrapper
  (Jain 2311.12786), task-alignment component in bottom layers, 10 samples restore
  (Zheng 2501.13453), MCQ answer-symbol circuit (Wiegreffe 2407.15018), tuned lens (2303.08112),
  instruction tuning rotates FFN knowledge toward user tasks (Wu 2310.00492), up to 90% of SFT
  updates contribute nothing to knowledge (Ye 2509.16596).
- carriage ≠ use: 53-pt knowledge–action gap steering can't close (Basu 2603.18353); internal
  truthfulness exceeds behavior (Orgad 2410.02707); models encode ~40% more facts than they can
  generate (Gekhman 2503.15299).
- stitching: representations portable across models, interfaces are what must be retrained
  (Bansal 2106.07682).
- model diffing: chat-tuning adds a modest set of genuinely new latents (refusal, persona,
  instruction) but naive crosscoders misattribute shared ones (Minder 2504.02922).

**When-learned, cross-cutting:** statistics-first order (Belrose 2402.04362); ICL vs in-weights
substrates gated by data burstiness (Chan 2205.05055); stagewise development measurable via the
local learning coefficient (Hoogland 2402.02364); "emergence" partly metric artifact
(Schaeffer 2304.15004 vs Wei 2206.07682).

## The open gaps (verified negative space)
1. No unified type system; "Anatomy of Post-Training" (2606.12360) has the name, not the content.
2. "Dormant skill" — no mechanistic paper characterizes capability present-but-unused; nearest
   is Gekhman (facts). REPRICE is a behavioral existence proof of exactly this.
3. The interface has never been made a measured first-class object with an identity criterion,
   despite five literatures finding it independently (LIMA/URIAL, Qi, Jain, Zheng, Wiegreffe,
   REPRICE).
4. No cross-object comparison on one axis (restoration cost / depth) — same gap as the
   2026-08-30 scoop sweep's surviving items 3–5 (see SCOOP_SWEEP_2026-08-30.md).
