# Queue ADDENDUM — post-execution-start additions (2026-08-14)

> The base queue file `2026-08-14_successor_round_queue.md` was taken for execution by
> the MERCATOR executor (worktree `science/mercator`, freezes K/W0/W1 already set).
> Per fork-prevention discipline the base file is now IMMUTABLE in both copies; all
> post-start additions land HERE as dated addenda. Register: ATLAS unless stated;
> ADDENDUM tag on all resulting rows.

## Item 13 — Bank economics: minimum viable cloud (user's bottleneck question)

The toolkit's capital cost is the fine-tune cloud, not the subtraction:
- found clouds: ~free, but only for popular LLM bases; VLA zoos are LoRA-contaminated;
- made clouds: ~50-400 L40S-h per base (2B-class), more with the offload tax.

**Hypothesis (short-FT sufficiency):** TENANT measured that Adam's suppression pattern
locks EARLY and stays static -> underconverged, cheap fine-tunes may reveal the sink as
well as converged ones, collapsing cloud cost ~10x.

**FREE first pass:** recompute consensus banks from our own short-run deltas already on
S3 (W1-U / W2-A / W1-S arms) and measure agreement with the official 24-FT banks
(principal angles + spike-coordinate Jaccard + avoidance ratio, with the standard twin
battery). Deliverable: bank agreement vs (steps, N) — the "minimum viable cloud"
pricing curve.

**REFUTER:** short-run banks agree with the official banks no better than chance (then
clouds stay expensive and queue item 8's single-model predictor becomes the only
acquisition unlock).

**Pairing:** with item 8 this completes the acquisition-cost frontier:
predictor (no cloud, ~1 L40S-h) vs cheap cloud (~15-50) vs full cloud (~50-400).

## Items 14-17 — recovered from the original 27-idea brainstorm (2026-08-14 audit:
## 17 done, 6 queued, these 4 left out)

14. **Clamped generation (orig #7) — the headline gap.** NO experiment in three
    programs has ever GENERATED text under sink manipulation; everything was single-
    forward/teacher-forced. Arm: autoregressive generation with sink amplified /
    attenuated / frozen-at-constant (dose ladder + twin subspaces), 200+ tokens; bank
    the texts; readouts: repetition statistics, long-range reference (coreference
    distance), positional coherence, ppl of continuations under the CLEAN model.
    Per-step effects COMPOUND over generation — a phenotype invisible in single
    forwards could be flagrant here. REFUTER: sink-clamped generations
    indistinguishable from twin-clamped at every dose. ~2 L40S-h.
15. **Bits through the core (orig #24) — FREE from existing B1 parquet.** Mutual
    information between per-token sink energy (and full 32-dim projections if refs
    resolve) and {position, token class, language} labels vs twin channels. The
    channel-capacity restatement of the addressing question, computable on CPU from
    3.5M recorded tokens. REFUTER: MI(sink; position) <= twin band.
16. **Lion cell — the missing mechanism discriminator (orig #12 completed).** Lion is
    per-coordinate (grid-aware) but has NO second moment. Fine-tune (cheap cell) and/or
    small-pretrain (W2-C rider) under Lion: sink motion + formation. Splits the
    mechanism story exactly: sink under Lion -> grid-awareness suffices; no sink ->
    the second moment SPECIFICALLY. Fine-tune cell ~3 L40S-h; formation cell rides
    M-10/M-11 harness.
17. **Decompile the rank-32 branch (orig #13) — GATED on M-12.** RoPE closed-form
    path is dead (A2 negative); the general move (replace W·UU^T with an interpretable
    function, keep ppl) waits for semantics. If the induction bridge lands, the
    function to write down is prefix-matching-support; test = swap and measure. Record
    as gated, not forgotten.

## Item 18 — VLA ecosystem census (COVERAGE DEFECT in the MERCATOR spec, found by
## director audit 2026-08-14)
The spec's §2 lists the VLA roster (OpenVLA/Octo/smolVLA) but NO arm executes the
census: §5's claim that standing item W0-5 is covered is FALSE — only M-G's pi0.5
rider survives. Restore as an addendum arm: per key-aligned VLA, (a) consensus banks
where a full-FT cloud or checkpoint deltas exist (adapter flags; rank rows), (b) the
image-into-sink signature (F8 discriminator) where forwards are affordable; smolVLA
banks are ALSO the prerequisite for the entire XLeRobot ideation
(2026-08-14_xlerobot_ideation/). REFUTER per cell as in W0-3/M-9b. Cap 10 L40S-h.

## Item 19 — THE CONFIRMATORY SEAL (the program's largest scientific debt)
No sink-program claim has EVER passed a sealed-data confirmation: HUMBOLDT and
DARWIN's ATLAS registers are discovery-grade by design, and the promised "successor
confirmatory spec on fresh data" for the mined patterns was never authored. Before any
paper/preprint: pick the 3-5 headline claims (existence+spikiness universality;
q_proj scoping; load-bearing; late formation; the Adam mechanism), freeze exact
decision rules, and confirm each on data/models the discovery never touched (held-out
FT clouds; a sixth family; fresh corpora). This is the predictive-leg bar
(house success criteria) and it is currently unmet program-wide.

## Item 20 — J-space x sink overlap + J-lens semantics (user pointer, 2026-08-14;
## PRIMARY PAPERS CLAIM-LEVEL READ 2026-08-14 — details below are verified quotes)

**Source A: arXiv 2607.15495 (Gurnee et al., Anthropic, July 2026).** Verified:
J-lens = averaged Jacobian J_l = E[dh_final,t' / dh_l,t] (d x d per layer); J-lens
VECTORS are per-vocabulary-token DIRECTIONS in the residual stream; J-space = "the set
of points expressible as a sparse nonnegative combination of J-lens vectors" = union
of <=25-dim cones ("no more than 25... meaningfully active at a given time"). J-space
carries "never more than 10%" of activation variance. Coherent only after ~first third
of layers; "motor regime" at the end. Verbal-report privilege: swap success 59%
(J-space component) vs 5% (non-J-space). Models: Claude family only.
**THE GAP (verified absent): zero mention of outlier dimensions, massive activations,
attention sinks, BOS, coordinates, weight space, or formation dynamics.** Post-training
reshapes J-space CONTENT ("post-training causes the J-space to acquire the Assistant's
point of view"; counterfactual-reflection training plants concepts; ablation reverts
the behavior). Neuronpedia hosts J-lens readouts for open-source models (check for a
gemma shortcut before reimplementing).

**Source B: arXiv 2602.02315 (Sarfati et al., Goodfire, Feb 2026).** Verified:
Llama-3.2, layers 0-15, in-context inference of Normal(mu, sigma); belief manifold =
preimage manifold of the output softmax family, 2D, curved (linear interpolation fails
to recover it); LFP = probe family tiling the manifold, bilinear f(x,mu)=<x,Psi(mu)>,
probes "transfer only locally along the manifold"; linear steering moves activations
off-manifold and corrupts sigma while moving mu; manifold-aware steering preserves the
family. **Verified absent: any weight-space, fine-tuning, training-dynamics, or SAE
analysis ("analysis relies on true activations of base models without finetuning").**

**Design updates from the reads:**
- Arm (b) statistic: project each ACTIVE J-lens vector (a d-dim direction) onto sink
  banks vs twins (chance 32/2048); distribution over the active set per layer, mid-band
  layers only (gemma-2b predicted band ~L6-15). The <=25-cone structure means vector-
  level projection, not subspace angles. Dry-run gate on synthetic cones stands.
- Arm (a) cost: Jacobian averaging over ~1000 prompts/layer; feasible at 2B on one
  L40S; check Neuronpedia first.
- NEW composition hypothesis (log expected-pattern before running): "content-mobile,
  substrate-fixed" — their post-training result says fine-tuning REWRITES workspace
  CONTENTS; our result says fine-tuning CANNOT rewrite the sink WEIGHTS. If the
  workspace's substrate overlaps the sink, the joint story is: training changes what
  OCCUPIES the workspace but not the workspace itself. Their capacity (~25 active) vs
  our dimension (32) is a numerology coincidence — do NOT cite it as evidence.
- Both papers verified to contain ZERO training-dynamics analysis -> the empty-shelf
  thesis (our substrate is uncontested) is now claim-level, not impression.

## Item 21 — K3 frontier anatomy: the gauge-granularity law + expert-invariant sink
## (user-directed arm, 2026-08-14; K3 facts SEARCH-LEVEL — verify model cards first)

Kimi K3 (2.8T sparse MoE, 896 experts/16 active, open weights 2026-07-27, trained with
**Per-Head Muon**, hybrid Kimi Delta Attention) is simultaneously three tests our
program cannot run anywhere else. Weight-side only (our fleet cannot forward 2.8T);
CPU + ~3-6TB bandwidth/disk per checkpoint; all DISCOVERY register.

**(a) THE GAUGE-GRANULARITY PREDICTION (the arm's centerpiece; log the expected-pattern
row verbatim):** the pinning granularity of conserved structure follows the optimizer's
symmetry-breaking granularity. Three-point law: Adam (per-coordinate) -> coordinate-
pinned sinks [MEASURED, 5 families]; Per-Head Muon -> HEAD-pinned, coordinate-generic-
within-head structure [PREDICTED, K3 = only testable model]; fully rotation-equivariant
-> no pinning [M-11's arm]. Test: leverage/pinnedness of conserved weight structure at
coordinate vs head granularity, vs init twins, sampled layers/matrices. REFUTER:
K3 shows coordinate-pinned structure at Adam-family strength (mechanism story wrong)
OR no structure at any granularity distinguishable from init twins (prediction vacuous
at this scale).

**(b) Expert-invariant sink ("fixed infrastructure, mobile tenants" literalized):**
all 896 experts read one shared stream -> their input-side critical/avoided structure
should COINCIDE. Test: cross-expert input-Gram principal angles, sampled ~50 experts,
few layers, + twins. REFUTER: cross-expert agreement within Haar band.

**(c) Sub-arms, cheap add-ons:** router weights as an explicit addressing organ (its
relation to stream structure — first MoE-routing training-dynamics anatomy anywhere);
base/instruct delta anatomy IF a base checkpoint exists (is frontier post-training
still rank-tiny + concentrated? -> "the assistant as an extractable object");
Kimi-Delta-Attention pathway: does linear attention grow a sink at all?

**Constraints stated:** no forwards (weight-only; the M-8 activation predictor needs a
rented node — separate decision); frontier derivatives will be LoRA (rank-trap flags
mandatory); MoE Gram machinery is NEW instrument work (weight-free dry-run on a toy
MoE before any download). Cap: 4 CPU-days + bandwidth; no GPU.

**EXTRA-RIGOR CLAUSE (user directive 2026-08-14: "this arm requires extra careful
attention and details — a brand new and promising frontier"). Binding requirements
beyond the standard §3 discipline:**
1. **Graduates to its own mini-spec before execution** (research-spec skill, frozen
   separately) — an addendum bullet is not enough surface for a first-of-its-kind
   architecture. The mini-spec inherits this item as its seed.
2. **Architecture facts claim-level FIRST.** Every K3 structural fact (expert count,
   head layout, KDA matrix semantics, LatentMoE shared projections, MXFP4 packing)
   verified from the primary model card/tech report + config.json before ANY
   instrument is designed. No fact from blog coverage enters the design.
3. **Dequantization is a validity gate.** Weights ship MXFP4; a dequant defect
   poisons every downstream Gram (house precedent: the gpt-oss mxfp4 device-mismatch
   bug). Gate: dequant one matrix, verify against any reference implementation's
   output or self-consistency checks (norms/dtype ranges), journal the recipe.
4. **The generalized k_proj trap.** Novel architecture = novel exact-kernel artifacts.
   LatentMoE shared projections, KDA's linear pathway, and gated MLA can each create
   BY-CONSTRUCTION rank/kernel structure that masquerades as avoidance or pinning.
   Every structural claim carries a numerical-rank row AND an architecture-artifact
   check (planted-null on a toy replica of the SAME block structure).
5. **Head-pinnedness needs its own twin battery, defined pre-freeze:** the natural
   nulls are head-block PERMUTATION (destroys head identity, preserves everything
   else) and within-head rotation (destroys coordinate identity inside heads,
   preserves head structure). Both mandatory; Haar alone proves nothing here.
6. **Streaming numerics:** fp32-or-better Gram accumulation with per-shard checksums;
   content-hash manifest for every downloaded shard; single-download discipline
   (bandwidth is the budget); bit-determinism spot-check on one re-derived matrix.
7. **Journal density doubled:** every design decision on this arm gets a journal
   entry with its alternative and why it lost — this arm is the template for all
   future frontier-scale anatomy, and the journal IS the transferable product.

## Note for the executor (cosmetic, no action unless convenient)
The frozen queue copy is missing the `### E. DARWIN followups` section header (consumed
by the item-12 edit; both copies identical, so no fork). E1-E6 still parse as items.
